//! The `Model` class: a compiled model without a problem. Simulations (constants and timed changes per call, a start
//! state `y0`) and evaluations at one point (rates, values, the state Jacobian, the start state). The numbers are
//! [`Compiled`]'s own, bit for bit; only the state order of the arrays is the model's `state_order` when it has one.

use crate::common::{exceptions, matrix, py_err, Cancelled, Control, Real1, Real2, SimArgs};
use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pkt_sbml::json::{dumps, J};
use pktcore::steady::{RestLimits, RestStatus};
use pktcore::{Compiled, CoreError, Model, SimOptions, StepControl, Y0Mode};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The constants and states of one point, one lane.
type Point = (Option<Vec<[f64; 1]>>, Vec<[f64; 1]>);

/// A compiled model and the order of the states its arrays use.
#[derive(Debug)]
pub(crate) struct Loaded {
    pub(crate) compiled: Compiled,
    /// the model document (the `json` property, pickling)
    source: String,
    /// per position of a state array here: the state's index in `compiled`
    pub(crate) order: Vec<usize>,
    /// constant id -> index
    pub(crate) constants: HashMap<String, usize>,
}

pub(crate) fn input(msg: String) -> CoreError {
    CoreError::Input(msg)
}

impl Loaded {
    fn new(source: String) -> Result<Loaded, CoreError> {
        let model = Model::from_json(&source)?;
        let compiled = Compiled::new(&model)?;
        let order = match &model.state_order {
            None => (0..compiled.n_states()).collect(),
            Some(names) => {
                let index: HashMap<&str, usize> =
                    compiled.state_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
                let mut seen = vec![false; compiled.n_states()];
                let order: Vec<usize> = names
                    .iter()
                    .filter_map(|n| index.get(n.as_str()).copied())
                    .filter(|&i| !std::mem::replace(&mut seen[i], true))
                    .collect();
                if order.len() != names.len() || order.len() != compiled.n_states() {
                    return Err(CoreError::Invalid(format!(
                        "state_order must name each of the {} states once",
                        compiled.n_states()
                    )));
                }
                order
            }
        };
        let constants = compiled.const_ids.iter().enumerate().map(|(i, s)| (s.clone(), i)).collect();
        Ok(Loaded { compiled, source, order, constants })
    }

    /// The core model of an SBML document with the plan's state order and drive breakpoints, as the Python
    /// exporter's `from_sbml(text, extras=...)` makes it.
    fn from_sbml(text: &str, state_order: Option<Vec<String>>, breakpoints: &[f64]) -> Result<Loaded, CoreError> {
        let sbml_error = |e: pkt_sbml::Error| match e {
            pkt_sbml::Error::Unsupported { feature, at } => CoreError::unsupported(&feature, &at),
            pkt_sbml::Error::Invalid(m) => CoreError::Invalid(m),
            e @ pkt_sbml::Error::NotValid { .. } => CoreError::Invalid(e.to_string()),
        };
        let mut doc = pkt_sbml::from_sbml(text).map_err(sbml_error)?;
        if let Some((i, v)) = breakpoints.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(input(format!("breakpoints[{i}] = {v} is not finite")));
        }
        if !breakpoints.is_empty() {
            let mut all: Vec<f64> = doc.get("breakpoints").and_then(J::as_arr).into_iter().flatten().filter_map(J::as_f64).collect();
            all.extend_from_slice(breakpoints);
            // as Python's sorted(set(...)): of equal values (0.0 and -0.0) the first is kept
            all.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            all.dedup_by(|a, b| a == b);
            doc.set("breakpoints", J::Arr(all.into_iter().map(J::Float).collect()));
        }
        if let Some(order) = state_order {
            doc.set("state_order", J::Arr(order.iter().map(|s| J::s(s)).collect()));
        }
        Loaded::new(dumps(&doc))
    }

    pub(crate) fn state_ids(&self) -> Vec<String> {
        self.order.iter().map(|&i| self.compiled.state_ids[i].clone()).collect()
    }

    /// A state array in this object's order, as the core's (`what` names it in errors).
    pub(crate) fn states_in(&self, y: &[f64], what: &str) -> Result<Vec<f64>, CoreError> {
        let ns = self.compiled.n_states();
        if y.len() != ns {
            return Err(input(format!("{what} has {} values, the model has {ns} states", y.len())));
        }
        if let Some((i, v)) = y.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(input(format!("{what}[{i}] = {v} is not finite")));
        }
        let mut core = vec![0.0; ns];
        for (&i, &v) in self.order.iter().zip(y) {
            core[i] = v;
        }
        Ok(core)
    }

    fn states_out(&self, core: &[[f64; 1]]) -> Vec<f64> {
        self.order.iter().map(|&i| core[i][0]).collect()
    }

    fn constant(&self, name: &str, v: f64) -> Result<(usize, [f64; 1]), CoreError> {
        let i = *self.constants.get(name).ok_or_else(|| input(format!("unknown constant '{name}'")))?;
        if !v.is_finite() {
            return Err(input(format!("constant '{name}' = {v} is not finite")));
        }
        Ok((i, [v]))
    }

    /// The constants of a call (None: the model's).
    pub(crate) fn consts(&self, given: Option<&[(String, f64)]>) -> Result<Option<Vec<[f64; 1]>>, CoreError> {
        let Some(given) = given else { return Ok(None) };
        let mut c: Vec<[f64; 1]> = self.compiled.const_default.iter().map(|&v| [v]).collect();
        for (name, v) in given {
            let (i, v) = self.constant(name, *v)?;
            c[i] = v;
        }
        Ok(Some(c))
    }

    /// The checked options, selection registers of a simulation (`simulate` and `simulate_batch`).
    pub(crate) fn run_settings(&self, args: &SimArgs, t0: f64, step_control: StepControl, times: &[f64], sel: &[String])
                    -> Result<(SimOptions, Vec<u32>), CoreError> {
        if let Some((i, v)) = times.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(input(format!("output time times[{i}] = {v} is not finite")));
        }
        let o = args.over(SimOptions { t0: finite(t0, "t0")?, step_control, ..SimOptions::default() })?;
        // `Model.simulate` does not offer the states' rates as selections (`rhs` gives them)
        if let Some(n) = sel.iter().find(|n| n.starts_with("__d_")) {
            return Err(input(format!("unknown selection '{n}': a simulation does not give rates (use rhs)")));
        }
        Ok((o, self.registers(sel)?))
    }

    /// Timed changes as constant indices and values, sorted by index within a change.
    pub(crate) fn changes(&self, changes: &[(f64, Vec<(String, f64)>)]) -> Result<Changes, CoreError> {
        changes
            .iter()
            .map(|(t, list)| {
                let t = finite(*t, "change time")?;
                let mut set = list.iter().map(|(n, v)| self.constant(n, *v)).collect::<Result<Vec<_>, _>>()?;
                set.sort_by_key(|p| p.0);
                Ok((t, set.into_iter().map(|(i, v)| (i, v[0])).collect()))
            })
            .collect()
    }

    /// Every set's constants (`const_ids` order).
    fn set_constants(&self, sets: ConstantSets) -> Result<Vec<Vec<f64>>, CoreError> {
        let default = &self.compiled.const_default;
        match sets {
            ConstantSets::Maps(maps) => maps
                .into_iter()
                .map(|m| {
                    let c = self.consts(Some(&m))?;
                    Ok(c.unwrap_or_default().into_iter().map(|v| v[0]).collect())
                })
                .collect(),
            ConstantSets::Array(rows) => {
                for (k, row) in rows.iter().enumerate() {
                    if row.len() != default.len() {
                        return Err(input(format!(
                            "constant_sets has {} columns, the model has {} constants",
                            row.len(),
                            default.len()
                        )));
                    }
                    // NaN stands where an initial assignment gives the value (as in `constants`)
                    if let Some(i) = (0..row.len()).find(|&i| !row[i].is_finite() && !default[i].is_nan()) {
                        return Err(input(format!(
                            "constant_sets[{k}]: constant '{}' = {} is not finite",
                            self.compiled.const_ids[i], row[i]
                        )));
                    }
                }
                Ok(rows)
            }
        }
    }

    /// The constants and states of a point evaluation at time `t`.
    fn point(&self, t: f64, y: &[f64], constants: Option<&[(String, f64)]>) -> Result<Point, CoreError> {
        finite(t, "t")?;
        let y = self.states_in(y, "y")?.into_iter().map(|v| [v]).collect();
        Ok((self.consts(constants)?, y))
    }

    /// One set alone (one lane), as `simulate` runs it: the values (times x selections, row-major); a solve
    /// failure without its lane.
    pub(crate) fn run_one(&self, c: Option<&[[f64; 1]]>, changes: &Changes, y0: Option<&[f64]>, times: &[f64], reg: &[u32],
                          o: &SimOptions) -> Result<Vec<f64>, CoreError> {
        let ch: LaneChanges<1> =
            changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v])).collect())).collect();
        let r = match y0 {
            None => self.compiled.simulate_changes::<1>(c, &ch, times, reg, o),
            Some(y) => {
                let y = self.states_in(y, "y0")?;
                self.compiled.simulate_from(c, &ch, &y, times, reg, o)
            }
        };
        let r = r.map_err(without_lane)?;
        Ok(r.values.iter().flat_map(|row| row.iter().map(|v| v[0])).collect())
    }

    pub(crate) fn registers(&self, names: &[String]) -> Result<Vec<u32>, CoreError> {
        names
            .iter()
            .map(|n| {
                self.compiled
                    .reg_of(n)
                    // the compiler's tangent and adjoint registers are not values of the model
                    .filter(|_| !(n.starts_with("__tan") || n.starts_with("__adj")))
                    .ok_or_else(|| input(format!("unknown selection '{n}' (a state, constant, assignment or reaction id)")))
            })
            .collect()
    }
}

/// `(id, value)` pairs of a mapping.
pub(crate) struct Values(pub(crate) Vec<(String, f64)>);

impl<'a, 'py> FromPyObject<'a, 'py> for Values {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let items = obj.getattr("items").map_err(|_| PyTypeError::new_err("a mapping of constant ids to values is expected"))?;
        let mut out = Vec::new();
        for pair in items.call0()?.try_iter()? {
            out.push(pair?.extract::<(String, f64)>()?);
        }
        Ok(Values(out))
    }
}

/// One timed change: a pair `(time, {id: value})` (a tuple or a list).
pub(crate) struct Change(pub(crate) f64, pub(crate) Values);

impl<'a, 'py> FromPyObject<'a, 'py> for Change {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let pair: Vec<Bound<'py, PyAny>> = obj.try_iter()?.collect::<PyResult<_>>()?;
        match pair.as_slice() {
            [t, v] => Ok(Change(t.extract()?, v.extract()?)),
            _ => Err(PyTypeError::new_err("a change is a pair (time, {constant id: value})")),
        }
    }
}

pub(crate) fn finite(v: f64, what: &str) -> Result<f64, CoreError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(input(format!("{what} = {v} is not finite")))
    }
}

pub(crate) fn y0_mode_of(name: &str) -> PyResult<Y0Mode> {
    Y0Mode::from_name(name)
        .ok_or_else(|| PyValueError::new_err(format!("unknown y0_mode '{name}' (one of state, initial)")))
}

pub(crate) fn step_control_of(name: &str) -> PyResult<StepControl> {
    StepControl::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = StepControl::ALL.iter().map(|s| s.name()).collect();
        PyValueError::new_err(format!("unknown step_control '{name}' (one of {})", names.join(", ")))
    })
}

/// A solve failure of one set, without its lane (a set's lane says nothing about it).
pub(crate) fn without_lane(e: CoreError) -> CoreError {
    match e {
        CoreError::SolveFailed { reason, time, .. } => CoreError::SolveFailed { lane: None, reason, time },
        e => e,
    }
}

/// Constant sets as given: mappings, or rows in `const_ids` order.
enum ConstantSets {
    Maps(Vec<Vec<(String, f64)>>),
    Array(Vec<Vec<f64>>),
}

impl<'a, 'py> FromPyObject<'a, 'py> for ConstantSets {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if obj.hasattr("items")? {
            return Err(PyTypeError::new_err("constant_sets is a sequence of mappings or a 2-dimensional array"));
        }
        let first = obj.try_iter()?.next().transpose()?;
        match first {
            None => Ok(ConstantSets::Maps(Vec::new())),
            Some(f) if f.hasattr("items")? => {
                let mut out = Vec::new();
                for set in obj.try_iter()? {
                    out.push(set?.extract::<Values>()?.0);
                }
                Ok(ConstantSets::Maps(out))
            }
            Some(_) => Ok(ConstantSets::Array(obj.extract::<Real2>()?.0)),
        }
    }
}

/// Timed changes on `W` lanes: `(time, [(constant index, value per lane)])`.
pub(crate) type LaneChanges<const W: usize> = Vec<(f64, Vec<(usize, [f64; W])>)>;

/// Timed changes: `(time, [(constant index, value)])`.
pub(crate) type Changes = Vec<(f64, Vec<(usize, f64)>)>;

/// The checked inputs of `simulate_batch`: per set its constants and start states (core order), the rest common.
struct Job<'a> {
    constants: Vec<Vec<f64>>,
    y0: Option<Vec<Vec<f64>>>,
    changes: Changes,
    times: &'a [f64],
    reg: Vec<u32>,
    o: SimOptions,
}

/// Per set of a batch: its values (times x selections, row-major) or why it failed.
type SetResults = Vec<Result<Vec<f64>, String>>;

/// The sets `first..first + n` (n <= W) as one batch of W lanes: a lane past the last set repeats the batch's
/// first one (as `pktcore-run` pads), its result is dropped.
fn run_lanes<const W: usize>(c: &Compiled, job: &Job, first: usize, n: usize) -> Result<SetResults, CoreError> {
    let set = |q: usize| first + if q < n { q } else { 0 };
    let consts: Vec<[f64; W]> =
        (0..c.const_ids.len()).map(|i| std::array::from_fn(|q| job.constants[set(q)][i])).collect();
    let y0: Option<Vec<[f64; W]>> =
        job.y0.as_ref().map(|y| (0..c.n_states()).map(|i| std::array::from_fn(|q| y[set(q)][i])).collect());
    let changes: Vec<(f64, Vec<(usize, [f64; W])>)> =
        job.changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v; W])).collect())).collect();
    let alone = job.o.step_control == StepControl::PerLane;
    match c.simulate_changes_from::<W>(Some(&consts), &changes, y0.as_deref(), job.times, &job.reg, &job.o) {
        Ok(r) => Ok((0..n)
            .map(|q| match &r.lane_errors[q] {
                Some(e) => Err(e.clone()),
                None => Ok(r.values.iter().flat_map(|row| row.iter().map(move |v| v[q])).collect()),
            })
            .collect()),
        // per lane, a batch whose every lane failed reports one of them: each set alone for its own error
        Err(CoreError::SolveFailed { .. }) if alone && W > 1 => {
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                out.extend(run_lanes::<1>(c, job, first + k, 1)?);
            }
            Ok(out)
        }
        Err(e @ CoreError::SolveFailed { .. }) => {
            let text = if alone { without_lane(e) } else { e }.to_string();
            Ok((0..n).map(|_| Err(text.clone())).collect())
        }
        Err(e) => Err(e),
    }
}

/// Every set of `job` in batches of `lanes`, on `threads` threads (0: all available): the values of all sets
/// (NaN for a failed one) and each set's error. The batches, and so the results, do not depend on `threads`.
fn run_sets(c: &Compiled, job: &Job, lanes: usize, threads: usize) -> Result<(Vec<f64>, Vec<Option<String>>), CoreError> {
    let run = match lanes {
        1 => run_lanes::<1>,
        2 => run_lanes::<2>,
        4 => run_lanes::<4>,
        8 => run_lanes::<8>,
        _ => return Err(input(format!("lanes must be 1, 2, 4 or 8, got {lanes}"))),
    };
    let n = job.constants.len();
    let batches = n.div_ceil(lanes);
    let batch = |b: usize| run(c, job, b * lanes, lanes.min(n - b * lanes));
    let threads = match threads {
        0 => std::thread::available_parallelism().map_or(1, |v| v.get()),
        t => t,
    }
    .min(batches);
    let next = AtomicUsize::new(0);
    // each thread takes the next batch until none is left
    let done: Vec<(usize, Result<SetResults, CoreError>)> = std::thread::scope(|s| {
        let work = || {
            let mut mine = Vec::new();
            loop {
                let b = next.fetch_add(1, Ordering::Relaxed);
                if b >= batches {
                    return mine;
                }
                mine.push((b, batch(b)));
            }
        };
        let others: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
        let mut all = work();
        for h in others {
            all.extend(h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)));
        }
        all
    });
    let mut done = done;
    done.sort_by_key(|d| d.0);
    let width = job.times.len() * job.reg.len();
    let mut values = Vec::with_capacity(n * width);
    let mut errors = Vec::with_capacity(n);
    for (_, batch) in done {
        for set in batch? {
            match set {
                Ok(v) => {
                    values.extend(v);
                    errors.push(None);
                }
                Err(e) => {
                    values.resize(values.len() + width, f64::NAN);
                    errors.push(Some(e));
                }
            }
        }
    }
    Ok((values, errors))
}

/// A compiled model (`phoskintime-core-model/1`). Immutable and safe to share between threads; constants are given
/// per call. State arrays (`y`, `y0`, the Jacobian, the default selections) are in the order of `state_ids`: the
/// model's `state_order` when it has one, else its states as listed.
#[pyclass(frozen, name = "Model", module = "phoskintime_core._core")]
pub struct PyModel {
    pub(crate) loaded: Loaded,
}

#[pymethods]
impl PyModel {
    /// Compile a model from its JSON text.
    #[staticmethod]
    fn from_json(py: Python<'_>, text: String) -> PyResult<Self> {
        let loaded = py.detach(|| Loaded::new(text)).map_err(py_err)?;
        Ok(PyModel { loaded })
    }

    /// Compile an SBML Level 3 document's text (the native reader, no libsbml). `state_order`: every state once, the
    /// order of this object's state arrays. `breakpoints`: times the integration stops at, besides those the
    /// formulas imply (a plan's drive knots).
    #[staticmethod]
    #[pyo3(signature = (text, *, state_order=None, breakpoints=None))]
    fn from_sbml(py: Python<'_>, text: String, state_order: Option<Vec<String>>, breakpoints: Option<Real1>) -> PyResult<Self> {
        let knots = breakpoints.map(|v| v.0).unwrap_or_default();
        let loaded = py.detach(|| Loaded::from_sbml(&text, state_order, &knots)).map_err(py_err)?;
        Ok(PyModel { loaded })
    }

    /// Pickle as the model document.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        Ok((slf.get_type().getattr("from_json")?, (slf.get().loaded.source.clone(),)))
    }

    /// The model document's JSON text.
    #[getter]
    fn json(&self) -> &str {
        &self.loaded.source
    }

    fn __repr__(&self) -> String {
        let c = &self.loaded.compiled;
        format!(
            "Model(states={}, constants={}, reactions={})",
            c.n_states(),
            c.const_ids.len(),
            c.reaction_ids.len()
        )
    }

    /// Every symbol the `outputs` (selections) can depend on structurally, outputs included, sorted
    /// (`Model::dependencies`): a constant not in it has a derivative of exactly zero in all of them.
    fn dependencies(&self, outputs: Vec<String>) -> PyResult<Vec<String>> {
        let model = Model::from_json(&self.loaded.source).map_err(py_err)?;
        let outputs: Vec<&str> = outputs.iter().map(String::as_str).collect();
        Ok(model.dependencies(&outputs).into_iter().collect())
    }

    /// Ids of the states, in the order of every state array.
    #[getter]
    fn state_ids(&self) -> Vec<String> {
        self.loaded.state_ids()
    }

    /// Ids of the constants.
    #[getter]
    fn constant_ids(&self) -> Vec<String> {
        self.loaded.compiled.const_ids.clone()
    }

    /// Ids of the reactions (selections and `values` give a reaction's rate as written).
    #[getter]
    fn reaction_ids(&self) -> Vec<String> {
        self.loaded.compiled.reaction_ids.clone()
    }

    /// The model's constants as a new dict; NaN where only an initial assignment gives the value.
    #[getter]
    fn constants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let c = &self.loaded.compiled;
        for (id, v) in c.const_ids.iter().zip(&c.const_default) {
            d.set_item(id, *v)?;
        }
        Ok(d)
    }

    /// The selections at `times` (sorted, not before `t0`), `(len(times), len(selections))`; selections default to
    /// the states (also constants, assignments, reactions, `time`; rates come from `rhs`).
    ///
    /// `constants` replace the model's for this call (one set by an initial assignment is overwritten by it);
    /// `changes` are `(time, {id: value})`, sorted, after `t0`. `y0` is the state at `t0`: it replaces the initial
    /// values and the states' initial assignments, the other initial assignments are evaluated from it, and a
    /// steady-state start of the model is not run. That is `y0_mode="state"`, the default.
    ///
    /// `y0_mode="initial"`: `y0` sets the states' initial values (the amounts, for amount species) and every initial
    /// assignment is then evaluated as at the model's own start, at this call's constants and at `t0`, in dependency
    /// order with the assignment rules: an assignment that reads an overridden state reads `y0`'s value, one that
    /// reads a state with an assignment of its own reads that assignment's value. A state with its own initial
    /// assignment (species or rate-rule variable) starts at the assignment's value; its entry of `y0` must be finite
    /// and is not used. This is PhosKinTime's `SbmlModel.start` (docs/INTEGRATION.md). A steady-state start is not
    /// run. `rtol`, `atol`, `method`, `max_steps` default to the core's
    /// simulation defaults (`SimOptions`: SDIRK4, rtol 1e-8, atol 1e-10), not to the fit's as `Problem` does.
    /// `step_control` (`per_lane` or `shared`) is how a batch of sets shares steps in the core; this call runs one
    /// set, for which both give the same bits.
    #[pyo3(signature = (times, *, constants=None, changes=Vec::new(), y0=None, selections=None, t0=0.0, rtol=None,
                        atol=None, method=None, max_steps=None, step_control="shared", y0_mode="state"))]
    #[allow(clippy::too_many_arguments)]
    fn simulate<'py>(
        &self,
        py: Python<'py>,
        times: Real1,
        constants: Option<Values>,
        changes: Vec<Change>,
        y0: Option<Real1>,
        selections: Option<Vec<String>>,
        t0: f64,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        step_control: &str,
        y0_mode: &str,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let step_control = step_control_of(step_control)?;
        let y0_mode = y0_mode_of(y0_mode)?;
        let m = &self.loaded;
        let times = times.0;
        let sel = selections.unwrap_or_else(|| m.state_ids());
        let constants = constants.map(|v| v.0);
        let changes: Vec<(f64, Vec<(String, f64)>)> = changes.into_iter().map(|Change(t, v)| (t, v.0)).collect();
        let y0 = y0.map(|v| v.0);
        let args = SimArgs { rtol, atol, method, max_steps, newton_tol: None };
        let values = py
            .detach(|| {
                let (mut o, reg) = m.run_settings(&args, t0, step_control, &times, &sel)?;
                o.y0_mode = y0_mode;
                let c = m.consts(constants.as_deref())?;
                m.run_one(c.as_deref(), &m.changes(&changes)?, y0.as_deref(), &times, &reg, &o)
            })
            .map_err(py_err)?;
        matrix(py, times.len(), sel.len(), values)
    }

    /// `simulate` of many sets (`y0_mode` as there, for the rows of `y0s`): `(values, errors)`, values `(n_sets, len(times), len(selections))` and per set
    /// None or why its solve failed (its values NaN).
    ///
    /// `constant_sets`: a sequence of mappings `{id: value}` (each over the model's constants) or an
    /// `(n_sets, n_constants)` array in `constant_ids` order; `y0s`: None or `(n_sets, n_states)`; `changes`,
    /// `selections`, `t0` and the solver settings are common to all sets and as in `simulate`. The sets run in
    /// batches of `lanes` (1, 2, 4 or 8), consecutive sets together (a short last batch is filled with its first
    /// set), on `threads` threads (0: all available); the results do not depend on `threads`. With `step_control`
    /// `shared` (the default) the sets of a batch share their step sizes; with `per_lane` every set's values and
    /// error are those of `simulate` of it alone, bit for bit.
    #[pyo3(signature = (times, constant_sets, *, changes=Vec::new(), y0s=None, selections=None, t0=0.0, lanes=4,
                        step_control="shared", threads=0, rtol=None, atol=None, method=None, max_steps=None,
                        y0_mode="state"))]
    #[allow(clippy::too_many_arguments)]
    fn simulate_batch<'py>(
        &self,
        py: Python<'py>,
        times: Real1,
        constant_sets: ConstantSets,
        changes: Vec<Change>,
        y0s: Option<Real2>,
        selections: Option<Vec<String>>,
        t0: f64,
        lanes: usize,
        step_control: &str,
        threads: usize,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        y0_mode: &str,
    ) -> PyResult<(Bound<'py, PyArray3<f64>>, Vec<Option<String>>)> {
        let step_control = step_control_of(step_control)?;
        let y0_mode = y0_mode_of(y0_mode)?;
        let m = &self.loaded;
        let times = times.0;
        let sel = selections.unwrap_or_else(|| m.state_ids());
        let changes: Vec<(f64, Vec<(String, f64)>)> = changes.into_iter().map(|Change(t, v)| (t, v.0)).collect();
        let y0s = y0s.map(|v| v.0);
        let args = SimArgs { rtol, atol, method, max_steps, newton_tol: None };
        let (n_sets, values, errors) = py
            .detach(|| {
                let (mut o, reg) = m.run_settings(&args, t0, step_control, &times, &sel)?;
                o.y0_mode = y0_mode;
                let constants = m.set_constants(constant_sets)?;
                let n = constants.len();
                let y0 = match &y0s {
                    None => None,
                    Some(rows) => {
                        if rows.len() != n {
                            return Err(input(format!("y0s has {} rows for {n} sets", rows.len())));
                        }
                        Some(rows.iter().map(|y| m.states_in(y, "y0s row")).collect::<Result<Vec<_>, _>>()?)
                    }
                };
                let job = Job { constants, y0, changes: m.changes(&changes)?, times: &times, reg, o };
                let (values, errors) = run_sets(&m.compiled, &job, lanes, threads)?;
                Ok((n, values, errors))
            })
            .map_err(py_err)?;
        let shape = (n_sets, times.len(), sel.len());
        let values = Array3::from_shape_vec(shape, values)
            .map_err(|e| exceptions::InputError::new_err(format!("internal: values of shape {shape:?}: {e}")))?;
        Ok((values.into_pyarray(py), errors))
    }

    /// dy/dt at `(t, y)`, in state order.
    #[pyo3(signature = (t, y, *, constants=None))]
    fn rhs<'py>(&self, py: Python<'py>, t: f64, y: Real1, constants: Option<Values>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (m, y, constants) = (&self.loaded, y.0, constants.map(|v| v.0));
        let f = py
            .detach(|| {
                let (c, y) = m.point(t, &y, constants.as_deref())?;
                Ok(m.states_out(&m.compiled.rhs::<1>(c.as_deref(), 0.0, t, &y)?))
            })
            .map_err(py_err)?;
        Ok(f.into_pyarray(py))
    }

    /// The values of `ids` (states, constants, assignments, reactions, `time`, `__d_<state>`) at `(t, y)`.
    #[pyo3(signature = (t, y, ids, *, constants=None))]
    fn values<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: Real1,
        ids: Vec<String>,
        constants: Option<Values>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (m, y, constants) = (&self.loaded, y.0, constants.map(|v| v.0));
        let v = py
            .detach(|| {
                let reg = m.registers(&ids)?;
                let (c, y) = m.point(t, &y, constants.as_deref())?;
                let v = m.compiled.values_at::<1>(c.as_deref(), 0.0, t, &y, &reg)?;
                Ok(v.iter().map(|v| v[0]).collect::<Vec<f64>>())
            })
            .map_err(py_err)?;
        Ok(v.into_pyarray(py))
    }

    /// df_i/dy_j at `(t, y)`, `(n_states, n_states)`, rows and columns in state order.
    #[pyo3(signature = (t, y, *, constants=None))]
    fn state_jacobian<'py>(
        &self,
        py: Python<'py>,
        t: f64,
        y: Real1,
        constants: Option<Values>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (m, y, constants) = (&self.loaded, y.0, constants.map(|v| v.0));
        let j = py
            .detach(|| {
                let (c, y) = m.point(t, &y, constants.as_deref())?;
                let j = m.compiled.state_jacobian::<1>(c.as_deref(), 0.0, t, &y)?;
                Ok(m.order.iter().flat_map(|&a| m.order.iter().map(move |&b| (a, b))).map(|(a, b)| j[a][b][0]).collect())
            })
            .map_err(py_err)?;
        let n = m.order.len();
        matrix(py, n, n, j)
    }

    /// The rest state under the model held at `t0`, from `guess` (default: the initial values and initial
    /// assignments), with the constants of `constants`; initial assignments that set constants are settled as at a
    /// steady-state start. Returns a dict: `y` (None unless accepted), `accepted`, `status` (`converged`,
    /// `max_time`, `wall_time`, `failed`), `max_abs_rate`, `min_state`, `max_real_eigenvalue` (None: not computed),
    /// `stability_checked`, `rounding_floor`, `reason` (None for a plain acceptance), `wall_time_s`, `tolerance`,
    /// `time_reached`, `steps`, `conservation_laws`.
    ///
    /// Accepted: every rate within `max(tol, rounding floor)`, no state below `-tol`, every eigenvalue of the
    /// conservation-reduced Jacobian negative. `max_time` limits the search's accepted pseudo-time (not a simulated
    /// time), `wall_time` its seconds; both are tested between iterations. `cancel()` returning true raises
    /// `Cancelled`.
    #[pyo3(signature = (t0, guess=None, *, constants=None, tol=1e-8, max_time=None, wall_time=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn steady_state<'py>(
        &self,
        py: Python<'py>,
        t0: f64,
        guess: Option<Real1>,
        constants: Option<Values>,
        tol: f64,
        max_time: Option<f64>,
        wall_time: Option<f64>,
        cancel: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let control = Control::new(py, None, cancel)?;
        let (m, guess, constants) = (&self.loaded, guess.map(|v| v.0), constants.map(|v| v.0));
        // the first exception of `cancel`
        let raised: Mutex<Option<PyErr>> = Mutex::new(None);
        let (out, y, laws, seconds) = py
            .detach(|| {
                let start = std::time::Instant::now();
                let t0 = finite(t0, "t0")?;
                let c = m.consts(constants.as_deref())?;
                let guess: Option<Vec<[f64; 1]>> =
                    guess.as_deref().map(|g| Ok::<_, CoreError>(m.states_in(g, "guess")?.into_iter().map(|v| [v]).collect())).transpose()?;
                let stop = || match control.check() {
                    Ok(()) => false,
                    Err(e) => {
                        raised.lock().unwrap().get_or_insert(e);
                        true
                    }
                };
                let limits = RestLimits { max_time, wall_time, cancel: Some(&stop) };
                let out = m.compiled.steady_state_at::<1>(c.as_deref(), t0, guess.as_deref(), tol, &limits)?;
                let y = m.states_out(&out.y);
                let laws = m.compiled.conservation_laws().len();
                Ok((out, y, laws, start.elapsed().as_secs_f64()))
            })
            .map_err(py_err)?;
        if let Some(e) = raised.into_inner().unwrap() {
            return Err(e);
        }
        if out.cancelled {
            return Err(Cancelled::new_err("cancelled"));
        }
        let (info, status) = (&out.info, out.status[0]);
        let accepted = info.accepted[0];
        let mut reason = info.reason[0].clone();
        if let RestStatus::MaxTime | RestStatus::WallTime = status {
            let why = reason.map_or_else(String::new, |r| format!(": {r}"));
            reason = Some(format!("stopped at the {} limit{why}", status.name()));
        } else if accepted && !info.stability_checked {
            reason = Some("stability not checked (a large block, or past the wall-time limit)".into());
        }
        let d = PyDict::new(py);
        d.set_item("y", if accepted { Some(y.into_pyarray(py)) } else { None })?;
        d.set_item("accepted", accepted)?;
        d.set_item("status", status.name())?;
        d.set_item("max_abs_rate", info.max_abs_rate[0])?;
        d.set_item("min_state", info.min_state[0])?;
        let lam = info.max_real_eigenvalue[0];
        d.set_item("max_real_eigenvalue", (info.stability_checked && !lam.is_nan()).then_some(lam))?;
        d.set_item("stability_checked", info.stability_checked)?;
        d.set_item("rounding_floor", info.rounding_floor[0])?;
        d.set_item("reason", reason)?;
        d.set_item("wall_time_s", seconds)?;
        d.set_item("tolerance", tol)?;
        d.set_item("time_reached", out.time[0])?;
        d.set_item("steps", info.iterations)?;
        d.set_item("conservation_laws", laws)?;
        Ok(d)
    }

    /// How close `y` is to rest at time `t`: a dict with `max_abs_rate`, `min_state`, `max_real_eigenvalue`
    /// (conservation-reduced; None where not computed) and `eigenvalues` (of which system, or why skipped).
    /// Initial assignments that set constants are evaluated from `y`.
    #[pyo3(signature = (t, y, *, constants=None))]
    fn rest_report<'py>(&self, py: Python<'py>, t: f64, y: Real1, constants: Option<Values>) -> PyResult<Bound<'py, PyDict>> {
        let (m, y, constants) = (&self.loaded, y.0, constants.map(|v| v.0));
        let r = py
            .detach(|| {
                let (c, y) = m.point(t, &y, constants.as_deref())?;
                m.compiled.rest_report::<1>(c.as_deref(), 0.0, t, &y)
            })
            .map_err(py_err)?;
        let of = match (&r.skipped[0], r.conservation_laws) {
            (Some(why), _) => format!("skipped: {why}"),
            (None, 0) => "full system".to_string(),
            (None, n) => format!("conservation-reduced system ({n} laws)"),
        };
        let d = PyDict::new(py);
        d.set_item("max_abs_rate", r.max_abs_rate[0])?;
        d.set_item("min_state", r.min_state[0])?;
        d.set_item("max_real_eigenvalue", r.max_real_eigenvalue[0])?;
        d.set_item("eigenvalues", of)?;
        Ok(d)
    }

    /// The states at `t0` before any integration: initial values and initial assignments (with a steady-state
    /// start, the guess its rest state is computed from). `y0`: these initial values of the states, the initial
    /// assignments evaluated from them (as `simulate(..., y0=y0, y0_mode="initial")` starts, before events).
    #[pyo3(signature = (t0, *, constants=None, y0=None))]
    fn initial_state<'py>(
        &self,
        py: Python<'py>,
        t0: f64,
        constants: Option<Values>,
        y0: Option<Real1>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (m, constants, y0) = (&self.loaded, constants.map(|v| v.0), y0.map(|v| v.0));
        let y = py
            .detach(|| {
                let t0 = finite(t0, "t0")?;
                let c = m.consts(constants.as_deref())?;
                let y0 = y0.as_deref().map(|y| m.states_in(y, "y0")).transpose()?;
                let y0: Option<Vec<[f64; 1]>> = y0.map(|y| y.into_iter().map(|v| [v]).collect());
                Ok(m.states_out(&m.compiled.initial_state_from::<1>(c.as_deref(), t0, y0.as_deref())?))
            })
            .map_err(py_err)?;
        Ok(y.into_pyarray(py))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()
}
