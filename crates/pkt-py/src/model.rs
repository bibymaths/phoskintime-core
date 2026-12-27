//! The `Model` class: a compiled model without a problem. Simulations (constants and timed changes per call, a start
//! state `y0`) and evaluations at one point (rates, values, the state Jacobian, the start state). The numbers are
//! [`Compiled`]'s own, bit for bit; only the state order of the arrays is the model's `state_order` when it has one.

use crate::common::{matrix, py_err, Real1, SimArgs};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pkt_sbml::json::{dumps, J};
use pktcore::{Compiled, CoreError, Model, SimOptions, StepControl};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

/// The constants and states of one point, one lane.
type Point = (Option<Vec<[f64; 1]>>, Vec<[f64; 1]>);

/// A compiled model and the order of the states its arrays use.
#[derive(Debug)]
struct Loaded {
    compiled: Compiled,
    /// the model document (the `json` property, pickling)
    source: String,
    /// per position of a state array here: the state's index in `compiled`
    order: Vec<usize>,
    /// constant id -> index
    constants: HashMap<String, usize>,
}

fn input(msg: String) -> CoreError {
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

    fn state_ids(&self) -> Vec<String> {
        self.order.iter().map(|&i| self.compiled.state_ids[i].clone()).collect()
    }

    /// A state array in this object's order, as the core's (`what` names it in errors).
    fn states_in(&self, y: &[f64], what: &str) -> Result<Vec<f64>, CoreError> {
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
    fn consts(&self, given: Option<&[(String, f64)]>) -> Result<Option<Vec<[f64; 1]>>, CoreError> {
        let Some(given) = given else { return Ok(None) };
        let mut c: Vec<[f64; 1]> = self.compiled.const_default.iter().map(|&v| [v]).collect();
        for (name, v) in given {
            let (i, v) = self.constant(name, *v)?;
            c[i] = v;
        }
        Ok(Some(c))
    }

    /// The constants and states of a point evaluation at time `t`.
    fn point(&self, t: f64, y: &[f64], constants: Option<&[(String, f64)]>) -> Result<Point, CoreError> {
        finite(t, "t")?;
        let y = self.states_in(y, "y")?.into_iter().map(|v| [v]).collect();
        Ok((self.consts(constants)?, y))
    }

    fn registers(&self, names: &[String]) -> Result<Vec<u32>, CoreError> {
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
struct Values(Vec<(String, f64)>);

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
struct Change(f64, Values);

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

fn finite(v: f64, what: &str) -> Result<f64, CoreError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(input(format!("{what} = {v} is not finite")))
    }
}

/// A compiled model (`phoskintime-core-model/1`). Immutable and safe to share between threads; constants are given
/// per call. State arrays (`y`, `y0`, the Jacobian, the default selections) are in the order of `state_ids`: the
/// model's `state_order` when it has one, else its states as listed.
#[pyclass(frozen, name = "Model", module = "phoskintime_core._core")]
pub struct PyModel {
    loaded: Loaded,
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
    /// steady-state start of the model is not run. `rtol`, `atol`, `method`, `max_steps` default to the core's
    /// simulation defaults (`SimOptions`: SDIRK4, rtol 1e-8, atol 1e-10), not to the fit's as `Problem` does.
    /// `step_control` (`per_lane` or `shared`) is how a batch of sets shares steps in the core; this call runs one
    /// set, for which both give the same bits.
    #[pyo3(signature = (times, *, constants=None, changes=Vec::new(), y0=None, selections=None, t0=0.0, rtol=None,
                        atol=None, method=None, max_steps=None, step_control="per_lane"))]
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
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let step_control = StepControl::from_name(step_control).ok_or_else(|| {
            let names: Vec<&str> = StepControl::ALL.iter().map(|s| s.name()).collect();
            PyValueError::new_err(format!("unknown step_control '{step_control}' (one of {})", names.join(", ")))
        })?;
        let m = &self.loaded;
        let times = times.0;
        let sel = selections.unwrap_or_else(|| m.state_ids());
        let constants = constants.map(|v| v.0);
        let changes: Vec<(f64, Vec<(String, f64)>)> = changes.into_iter().map(|Change(t, v)| (t, v.0)).collect();
        let y0 = y0.map(|v| v.0);
        let args = SimArgs { rtol, atol, method, max_steps, newton_tol: None };
        let values = py
            .detach(|| {
                if let Some((i, v)) = times.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                    return Err(input(format!("output time times[{i}] = {v} is not finite")));
                }
                let o = args.over(SimOptions { t0: finite(t0, "t0")?, step_control, ..SimOptions::default() })?;
                // a run does not record the rates' registers: at an output time they are not the rates there
                if let Some(n) = sel.iter().find(|n| n.starts_with("__d_")) {
                    return Err(input(format!("unknown selection '{n}': a simulation does not give rates (use rhs)")));
                }
                let reg = m.registers(&sel)?;
                let c = m.consts(constants.as_deref())?;
                let mut ch = Vec::with_capacity(changes.len());
                for (t, list) in &changes {
                    let t = finite(*t, "change time")?;
                    let mut set = list.iter().map(|(n, v)| m.constant(n, *v)).collect::<Result<Vec<_>, _>>()?;
                    set.sort_by_key(|p| p.0);
                    ch.push((t, set));
                }
                let r = match &y0 {
                    None => m.compiled.simulate_changes::<1>(c.as_deref(), &ch, &times, &reg, &o)?,
                    Some(y) => {
                        let y = m.states_in(y, "y0")?;
                        m.compiled.simulate_from(c.as_deref(), &ch, &y, &times, &reg, &o)?
                    }
                };
                Ok(r.values.iter().flat_map(|row| row.iter().map(|v| v[0])).collect::<Vec<f64>>())
            })
            .map_err(py_err)?;
        matrix(py, times.len(), sel.len(), values)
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

    /// The states at `t0` before any integration: initial values and initial assignments (with a steady-state
    /// start, the guess its rest state is computed from).
    #[pyo3(signature = (t0, *, constants=None))]
    fn initial_state<'py>(&self, py: Python<'py>, t0: f64, constants: Option<Values>) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let (m, constants) = (&self.loaded, constants.map(|v| v.0));
        let y = py
            .detach(|| {
                let t0 = finite(t0, "t0")?;
                let c = m.consts(constants.as_deref())?;
                Ok(m.states_out(&m.compiled.initial_state::<1>(c.as_deref(), t0)?))
            })
            .map_err(py_err)?;
        Ok(y.into_pyarray(py))
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyModel>()
}
