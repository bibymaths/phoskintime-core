//! The model handle and its calls (`Model` of the Python module): the
//! checks and the numbers are the same, bit for bit.

use crate::common::{finite, unknown, SimArgs};
use crate::control::Control;
use crate::value::{as_changes, as_rows, as_values, Args, Dict, Named, Value};
use crate::{guard, input, slice, Failure, PktStatus};
use pkt_sbml::json::{dumps, J};
use pktcore::steady::{RestLimits, RestStatus};
use pktcore::{Compiled, CoreError, Model, OutputMode, SimOptions, StepControl, Y0Mode};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The constants and states of one point, one lane.
type Point = (Option<Vec<[f64; 1]>>, Vec<[f64; 1]>);

/// A compiled model and the order of the states its arrays use.
#[derive(Debug)]
pub struct PktModel {
    pub(crate) compiled: Compiled,
    /// the model document (the `json` property, pickling)
    pub(crate) source: String,
    /// per position of a state array here: the state's index in `compiled`
    pub(crate) order: Vec<usize>,
    /// constant id -> index
    pub(crate) constants: HashMap<String, usize>,
}

pub(crate) fn sbml_error(e: pkt_sbml::Error) -> CoreError {
    match e {
        pkt_sbml::Error::Unsupported { feature, at } => CoreError::unsupported(&feature, &at),
        pkt_sbml::Error::Invalid(m) => CoreError::Invalid(m),
        e @ pkt_sbml::Error::NotValid { .. } => CoreError::Invalid(e.to_string()),
    }
}

fn core_input(msg: String) -> CoreError {
    CoreError::Input(msg)
}

impl PktModel {
    pub(crate) fn new(source: String) -> Result<PktModel, CoreError> {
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
        Ok(PktModel { compiled, source, order, constants })
    }

    /// The core model of an SBML document with the plan's state order and drive breakpoints, as the Python
    /// exporter's `from_sbml(text, extras=...)` makes it.
    pub(crate) fn from_sbml(text: &str, state_order: Option<Vec<String>>, breakpoints: &[f64]) -> Result<PktModel, CoreError> {
        let mut doc = pkt_sbml::from_sbml(text).map_err(sbml_error)?;
        if let Some((i, v)) = breakpoints.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(core_input(format!("breakpoints[{i}] = {v} is not finite")));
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
        PktModel::new(dumps(&doc))
    }

    pub(crate) fn state_ids(&self) -> Vec<String> {
        self.order.iter().map(|&i| self.compiled.state_ids[i].clone()).collect()
    }

    /// A state array in this object's order, as the core's (`what` names it in errors).
    pub(crate) fn states_in(&self, y: &[f64], what: &str) -> Result<Vec<f64>, CoreError> {
        let ns = self.compiled.n_states();
        if y.len() != ns {
            return Err(core_input(format!("{what} has {} values, the model has {ns} states", y.len())));
        }
        if let Some((i, v)) = y.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(core_input(format!("{what}[{i}] = {v} is not finite")));
        }
        let mut core = vec![0.0; ns];
        for (&i, &v) in self.order.iter().zip(y) {
            core[i] = v;
        }
        Ok(core)
    }

    pub(crate) fn states_out(&self, core: &[[f64; 1]]) -> Vec<f64> {
        self.order.iter().map(|&i| core[i][0]).collect()
    }

    pub(crate) fn constant(&self, name: &str, v: f64) -> Result<(usize, [f64; 1]), CoreError> {
        let i = *self.constants.get(name).ok_or_else(|| core_input(format!("unknown constant '{name}'")))?;
        if !v.is_finite() {
            return Err(core_input(format!("constant '{name}' = {v} is not finite")));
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
            return Err(core_input(format!("output time times[{i}] = {v} is not finite")));
        }
        let o = args.over(SimOptions { t0: finite(t0, "t0")?, step_control, ..SimOptions::default() })?;
        // `Model.simulate` does not offer the states' rates as selections (`rhs` gives them)
        if let Some(n) = sel.iter().find(|n| n.starts_with("__d_")) {
            return Err(core_input(format!("unknown selection '{n}': a simulation does not give rates (use rhs)")));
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
    pub(crate) fn set_constants(&self, sets: ConstantSets) -> Result<Vec<Vec<f64>>, CoreError> {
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
                        return Err(core_input(format!(
                            "constant_sets has {} columns, the model has {} constants",
                            row.len(),
                            default.len()
                        )));
                    }
                    // NaN stands where an initial assignment gives the value (as in `constants`)
                    if let Some(i) = (0..row.len()).find(|&i| !row[i].is_finite() && !default[i].is_nan()) {
                        return Err(core_input(format!(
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
    pub(crate) fn point(&self, t: f64, y: &[f64], constants: Option<&[(String, f64)]>) -> Result<Point, CoreError> {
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
                    .ok_or_else(|| core_input(format!("unknown selection '{n}' (a state, constant, assignment or reaction id)")))
            })
            .collect()
    }
}


/// Constant sets as given: mappings, or rows in `const_ids` order.
pub(crate) enum ConstantSets {
    Maps(Vec<Vec<(String, f64)>>),
    Array(Vec<Vec<f64>>),
}

/// A solve failure of one set, without its lane (a set's lane says nothing about it).
pub(crate) fn without_lane(e: CoreError) -> CoreError {
    match e {
        CoreError::SolveFailed { reason, time, .. } => CoreError::SolveFailed { lane: None, reason, time },
        e => e,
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
    let changes: LaneChanges<W> =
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
        _ => return Err(core_input(format!("lanes must be 1, 2, 4 or 8, got {lanes}"))),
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


pub(crate) fn step_control_of(name: &str) -> Result<StepControl, Failure> {
    StepControl::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = StepControl::ALL.iter().map(|s| s.name()).collect();
        Failure(PktStatus::PKT_VALUE_ERROR, format!("unknown step_control '{name}' (one of {})", names.join(", ")))
    })
}

/// The `outputs` argument of `simulate` and `simulate_batch` (absent: `stop`); see [`OutputMode`].
fn outputs_arg(a: &Args) -> Result<OutputMode, Failure> {
    match a.opt("outputs", |v| crate::value::as_str(v))?.unwrap_or("stop") {
        "stop" => Ok(OutputMode::Stop),
        "step" => Ok(OutputMode::Step),
        "dense" => Ok(OutputMode::Dense),
        n => Err(Failure(PktStatus::PKT_VALUE_ERROR, format!("unknown outputs '{n}' (one of stop, step, dense)"))),
    }
}

/// The opt-in solver options of `simulate` and `simulate_batch` (SOLVER_GAPS): `factor_precision` (`double`, the
/// default, or `single`: [`pktcore::solver::FactorPrecision`]), `event_isolation`, `delay_history_control`
/// and `neutral_sets` (bools, default false).
fn sim_extras(a: &Args, o: &mut SimOptions) -> Result<(), Failure> {
    use pktcore::solver::FactorPrecision;
    o.factor_precision = match a.opt("factor_precision", |v| crate::value::as_str(v))?.unwrap_or("double") {
        "double" => FactorPrecision::Double,
        "single" => FactorPrecision::Single,
        n => return Err(Failure(PktStatus::PKT_VALUE_ERROR, format!("unknown factor_precision '{n}' (one of double, single)"))),
    };
    if let Some(b) = a.opt_bool("event_isolation")? {
        o.event_isolation = b;
    }
    if let Some(b) = a.opt_bool("delay_history_control")? {
        o.delay_history_control = b;
    }
    if let Some(b) = a.opt_bool("neutral_sets")? {
        o.neutral_sets = b;
    }
    Ok(())
}

/// The `y0_mode` argument (absent: `state`).
fn y0_mode_arg(a: &Args) -> Result<Y0Mode, Failure> {
    let name = a.opt("y0_mode", |v| crate::value::as_str(v))?.unwrap_or("state");
    Y0Mode::from_name(name).ok_or_else(|| {
        Failure(PktStatus::PKT_VALUE_ERROR, format!("unknown y0_mode '{name}' (one of state, initial)"))
    })
}

/// The `y0` (in core state order) and `y0_mode` arguments of `rhs`, `values` and `rest_report`.
fn point_start(m: &PktModel, a: &Args) -> Result<(Option<Vec<[f64; 1]>>, Y0Mode), Failure> {
    let mode = y0_mode_arg(a)?;
    let y0 = a.opt_vec("y0")?.map(|y| m.states_in(&y, "y0")).transpose()?;
    Ok((y0.map(|y| y.into_iter().map(|v| [v]).collect()), mode))
}

/// The `changes` argument (absent: none).
pub(crate) fn changes_arg(a: &Args, name: &str) -> Result<Named, Failure> {
    Ok(a.opt(name, as_changes)?.unwrap_or_default())
}

/// The `constants` argument.
pub(crate) fn constants_arg(a: &Args) -> Result<Option<Vec<(String, f64)>>, Failure> {
    a.opt("constants", as_values)
}

/// Every method and property of `Model` but `sensitivities`, `design_rows` and `scan`.
pub(crate) fn call(m: &PktModel, method: &str, a: &Args, control: &Control) -> Result<Value, Failure> {
    let c = &m.compiled;
    Ok(match method {
        "json" => Value::str(m.source.clone()),
        "repr" => Value::str(format!(
            "Model(states={}, constants={}, reactions={})",
            c.n_states(),
            c.const_ids.len(),
            c.reaction_ids.len()
        )),
        "state_ids" => Value::strs(&m.state_ids()),
        "constant_ids" => Value::strs(&c.const_ids),
        "reaction_ids" => Value::strs(&c.reaction_ids),
        "constants" => Value::Dict(
            c.const_ids.iter().zip(&c.const_default).map(|(id, v)| (Value::str(id.as_str()), Value::float(*v))).collect(),
        ),
        "dependencies" => {
            let outputs = a.strs("outputs")?;
            let outputs: Vec<&str> = outputs.iter().map(String::as_str).collect();
            let deps: Vec<String> = Model::from_json(&m.source)?.dependencies(&outputs).into_iter().collect();
            Value::strs(&deps)
        }
        "simulate" => simulate(m, a)?,
        "simulate_batch" => simulate_batch(m, a)?,
        "rhs" => {
            let (t, y, constants) = (a.f64("t")?, a.vec("y")?, constants_arg(a)?);
            let (co, y) = m.point(t, &y, constants.as_deref())?;
            let (y0, mode) = point_start(m, a)?;
            let start = y0.as_deref().map(|y0| (y0, mode));
            Value::vec_f64(m.states_out(&c.rhs_from::<1>(co.as_deref(), 0.0, t, &y, start)?))
        }
        "values" => {
            let (t, y, constants, ids) = (a.f64("t")?, a.vec("y")?, constants_arg(a)?, a.strs("ids")?);
            let reg = m.registers(&ids)?;
            let (co, y) = m.point(t, &y, constants.as_deref())?;
            let (y0, mode) = point_start(m, a)?;
            let v = c.values_from::<1>(co.as_deref(), 0.0, t, &y, &reg, y0.as_deref().map(|y0| (y0, mode)))?;
            Value::vec_f64(v.iter().map(|v| v[0]).collect())
        }
        "state_jacobian" => {
            let (t, y, constants) = (a.f64("t")?, a.vec("y")?, constants_arg(a)?);
            let (co, y) = m.point(t, &y, constants.as_deref())?;
            let j = c.state_jacobian::<1>(co.as_deref(), 0.0, t, &y)?;
            let v = m.order.iter().flat_map(|&a| m.order.iter().map(move |&b| (a, b))).map(|(a, b)| j[a][b][0]).collect();
            let n = m.order.len();
            Value::matrix(n, n, v)?
        }
        "steady_state" => steady_state(m, a, control)?,
        "rest_report" => {
            let (t, y, constants) = (a.f64("t")?, a.vec("y")?, constants_arg(a)?);
            let (co, y) = m.point(t, &y, constants.as_deref())?;
            let (y0, mode) = point_start(m, a)?;
            let r = c.rest_report_from::<1>(co.as_deref(), 0.0, t, &y, y0.as_deref().map(|y0| (y0, mode)))?;
            let of = match (&r.skipped[0], r.conservation_laws) {
                (Some(why), _) => format!("skipped: {why}"),
                (None, 0) => "full system".to_string(),
                (None, n) => format!("conservation-reduced system ({n} laws)"),
            };
            let mut d = Dict::new();
            d.set("max_abs_rate", Value::float(r.max_abs_rate[0]));
            d.set("min_state", Value::float(r.min_state[0]));
            d.set("max_real_eigenvalue", Value::opt(r.max_real_eigenvalue[0], Value::Float));
            d.set("eigenvalues", Value::str(of));
            d.value()
        }
        "initial_state" => {
            let t0 = finite(a.f64("t0")?, "t0")?;
            let co = m.consts(constants_arg(a)?.as_deref())?;
            let y0 = a.opt_vec("y0")?.map(|y| m.states_in(&y, "y0")).transpose()?;
            let y0: Option<Vec<[f64; 1]>> = y0.map(|y| y.into_iter().map(|v| [v]).collect());
            Value::vec_f64(m.states_out(&c.initial_state_from::<1>(co.as_deref(), t0, y0.as_deref())?))
        }
        n => return Err(unknown(n)),
    })
}

fn simulate(m: &PktModel, a: &Args) -> Result<Value, Failure> {
    let step_control = step_control_of(a.str("step_control")?)?;
    let times = a.vec("times")?;
    let sel = a.opt_strs("selections")?.unwrap_or_else(|| m.state_ids());
    let constants = constants_arg(a)?;
    let changes = changes_arg(a, "changes")?;
    let y0 = a.opt_vec("y0")?;
    let args = SimArgs::of(a)?;
    let (mut o, reg) = m.run_settings(&args, a.f64("t0")?, step_control, &times, &sel)?;
    o.y0_mode = y0_mode_arg(a)?;
    o.outputs = outputs_arg(a)?;
    sim_extras(a, &mut o)?;
    let c = m.consts(constants.as_deref())?;
    let values = m.run_one(c.as_deref(), &m.changes(&changes)?, y0.as_deref(), &times, &reg, &o)?;
    Value::matrix(times.len(), sel.len(), values)
}

/// `constant_sets`: a list of mappings, or a 2-D array.
fn constant_sets(v: &Value) -> Option<ConstantSets> {
    match v {
        Value::List(l) => Some(ConstantSets::Maps(l.iter().map(as_values).collect::<Option<_>>()?)),
        v => as_rows(v).map(ConstantSets::Array),
    }
}

fn simulate_batch(m: &PktModel, a: &Args) -> Result<Value, Failure> {
    let step_control = step_control_of(a.str("step_control")?)?;
    let times = a.vec("times")?;
    let sets = a.need("constant_sets", constant_sets)?;
    let sel = a.opt_strs("selections")?.unwrap_or_else(|| m.state_ids());
    let changes = changes_arg(a, "changes")?;
    let y0s = a.opt_rows("y0s")?;
    let args = SimArgs::of(a)?;
    let (mut o, reg) = m.run_settings(&args, a.f64("t0")?, step_control, &times, &sel)?;
    o.y0_mode = y0_mode_arg(a)?;
    o.outputs = outputs_arg(a)?;
    sim_extras(a, &mut o)?;
    let constants = m.set_constants(sets)?;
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
    let (values, errors) = run_sets(&m.compiled, &job, a.usize("lanes")?, a.usize("threads")?)?;
    let values = Value::array3_of(vec![n, times.len(), sel.len()], values)?;
    let errors = Value::List(errors.into_iter().map(|e| Value::opt(e, Value::Str)).collect());
    Ok(Value::Tuple(vec![values, errors]))
}

fn steady_state(m: &PktModel, a: &Args, control: &Control) -> Result<Value, Failure> {
    let guess = a.opt_vec("guess")?;
    let constants = constants_arg(a)?;
    let tol = a.f64("tol")?;
    let (max_time, wall_time) = (a.opt_f64("max_time")?, a.opt_f64("wall_time")?);
    let max_simulated_time = a.opt_f64("max_simulated_time")?;
    let start = std::time::Instant::now();
    let t0 = finite(a.f64("t0")?, "t0")?;
    let c = m.consts(constants.as_deref())?;
    let guess: Option<Vec<[f64; 1]>> = guess
        .as_deref()
        .map(|g| Ok::<_, CoreError>(m.states_in(g, "guess")?.into_iter().map(|v| [v]).collect()))
        .transpose()?;
    let stop = || !control.go_on();
    let limits = RestLimits { max_time, wall_time, max_simulated_time, cancel: Some(&stop) };
    let out = m.compiled.steady_state_at::<1>(c.as_deref(), t0, guess.as_deref(), tol, &limits)?;
    let y = m.states_out(&out.y);
    let laws = m.compiled.conservation_laws().len();
    let seconds = start.elapsed().as_secs_f64();
    control.raised()?;
    if out.cancelled {
        return Err(control.failure());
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
    let mut d = Dict::new();
    d.set("y", if accepted { Value::vec_f64(y) } else { Value::None });
    d.set("accepted", Value::Bool(accepted));
    d.set("status", Value::str(status.name()));
    d.set("max_abs_rate", Value::float(info.max_abs_rate[0]));
    d.set("min_state", Value::float(info.min_state[0]));
    let lam = info.max_real_eigenvalue[0];
    d.set("max_real_eigenvalue", Value::opt((info.stability_checked && !lam.is_nan()).then_some(lam), Value::Float));
    d.set("stability_checked", Value::Bool(info.stability_checked));
    d.set("rounding_floor", Value::Bool(info.rounding_floor[0]));
    d.set("reason", Value::opt(reason, Value::str));
    d.set("wall_time_s", Value::float(seconds));
    d.set("tolerance", Value::float(tol));
    d.set("time_reached", Value::float(out.time[0]));
    d.set("steps", Value::UInt(info.iterations as u64));
    d.set("conservation_laws", Value::uint(laws));
    Ok(d.value())
}

// ---- handles ----

fn load(out: *mut *mut PktModel, make: impl FnOnce() -> Result<PktModel, Failure>) -> PktStatus {
    guard(|| {
        if out.is_null() {
            return Err(input("out is null"));
        }
        unsafe { *out = std::ptr::null_mut() };
        let m = make()?;
        unsafe { *out = Box::into_raw(Box::new(m)) };
        Ok(())
    })
}

/// # Safety
/// `p` points to `len` bytes, or `len` is 0.
unsafe fn utf8<'a>(p: *const u8, len: usize, what: &str) -> Result<&'a str, Failure> {
    std::str::from_utf8(slice(p, len, what)?).map_err(|_| input(format!("{what} is not UTF-8")))
}

/// Compile a `phoskintime-core-model/1` document of `len` bytes (UTF-8). `*out` is the new handle, null on failure.
///
/// # Safety
/// `json` points to `len` bytes; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_from_json(json: *const u8, len: usize, out: *mut *mut PktModel) -> PktStatus {
    load(out, || Ok(PktModel::new(utf8(json, len, "json")?.to_string())?))
}

/// The model of an SBML document (`Model.from_sbml`). `args`: `state_order` (None or ids), `breakpoints` (None or a
/// 1-D array).
///
/// # Safety
/// `text` points to `len` bytes; `args` is a live dict; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_from_sbml(
    text: *const u8,
    len: usize,
    args: *const crate::PktValue,
    out: *mut *mut PktModel,
) -> PktStatus {
    let entries: &[(Value, Value)] = match args.as_ref() {
        Some(crate::PktValue(Value::Dict(d))) => d,
        _ => &[],
    };
    let a = Args(entries);
    load(out, || {
        let order = a.opt_strs("state_order")?;
        let knots = a.opt_vec("breakpoints")?.unwrap_or_default();
        Ok(PktModel::from_sbml(utf8(text, len, "text")?, order, &knots)?)
    })
}

/// Free a model; null is allowed.
///
/// # Safety
/// `model` is null or a handle not freed before, with no call on it running.
#[no_mangle]
pub unsafe extern "C" fn pkt_model_free(model: *mut PktModel) {
    if !model.is_null() {
        drop(Box::from_raw(model));
    }
}

#[cfg(test)]
mod extras_tests {
    use super::*;
    use crate::value::Value;

    #[test]
    fn factor_precision_and_event_isolation() {
        let mut o = SimOptions::default();
        let pairs = [(Value::Str("factor_precision".into()), Value::Str("single".into())), (Value::Str("event_isolation".into()), Value::Bool(true)), (Value::Str("delay_history_control".into()), Value::Bool(true)), (Value::Str("neutral_sets".into()), Value::Bool(true))];
        sim_extras(&Args(&pairs), &mut o).unwrap();
        assert_eq!(o.factor_precision, pktcore::solver::FactorPrecision::Single);
        assert!(o.event_isolation);
        assert!(o.delay_history_control);
        assert!(o.neutral_sets);
        let mut d = SimOptions::default();
        sim_extras(&Args(&[]), &mut d).unwrap();
        assert_eq!(d.factor_precision, pktcore::solver::FactorPrecision::Double);
        assert!(!d.event_isolation);
        let bad = [(Value::Str("factor_precision".into()), Value::Str("half".into()))];
        assert!(sim_extras(&Args(&bad), &mut d).is_err());
    }
}
