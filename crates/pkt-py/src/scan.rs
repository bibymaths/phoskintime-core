//! Batched simulation (B3): `Model.scan` (a sample matrix of one model on the lanes and threads,
//! [`pktcore::scan`]: draws, designs, scenario values, with common and per-sample timed changes, reductions,
//! pooled values, quantiles and kept selections) and `run_scenarios` (many single simulations, of any models,
//! times and changes, on threads). Progress and cancel per batch (per job); a cancelled call raises
//! `phoskintime_core.Cancelled` and returns nothing.

use crate::common::{exceptions, py_err, Cancelled, Control, Real1, Real2, SimArgs};
use crate::model::{finite, input, step_control_of, Change, Changes, Loaded, PyModel, Values};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray2};
use pktcore::scan::{Pool, Reduce, ScanHook, ScanOptions, ScanResult};
use pktcore::{CoreError, SimOptions};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The callbacks on a [`Control`]: the first exception of a callable (or [`Cancelled`]) is kept and ends the call.
struct Hook {
    control: Control,
    error: Mutex<Option<PyErr>>,
}

impl Hook {
    fn new(control: Control) -> Self {
        Hook { control, error: Mutex::new(None) }
    }

    /// Whether the call goes on after `call`.
    fn run(&self, call: impl FnOnce(&Control) -> PyResult<()>) -> bool {
        if self.error.lock().unwrap().is_some() {
            return false;
        }
        // not under the lock: the callable takes the GIL
        match call(&self.control) {
            Ok(()) => true,
            Err(e) => {
                self.error.lock().unwrap().get_or_insert(e);
                false
            }
        }
    }

    /// The kept exception, or `Cancelled` when the call ended without one.
    fn ended(self) -> PyErr {
        self.error.into_inner().unwrap().unwrap_or_else(|| Cancelled::new_err("cancelled"))
    }
}

impl ScanHook for Hook {
    fn cancelled(&self) -> bool {
        !self.run(Control::check)
    }

    fn samples_done(&self, done: usize, total: usize) -> bool {
        self.run(|c| c.progress(done, total))
    }
}

fn reduce_of(name: &str) -> Result<Reduce, CoreError> {
    Ok(match name {
        "mean" => Reduce::Mean,
        "max" => Reduce::Max,
        "min" => Reduce::Min,
        "last" => Reduce::Last,
        "integral" => Reduce::Integral,
        _ => return Err(input(format!("unknown reduction '{name}' (one of mean, max, min, last, integral)"))),
    })
}

fn pool_of(name: &str) -> Result<Pool, CoreError> {
    Ok(match name {
        "total" => Pool::Total,
        "abs_total" => Pool::AbsTotal,
        "mean" => Pool::Mean,
        "abs_mean" => Pool::AbsMean,
        "variance" => Pool::Variance,
        "l2" => Pool::L2,
        "max_abs" => Pool::MaxAbs,
        _ => {
            return Err(input(format!(
                "unknown pooled value '{name}' (one of total, abs_total, mean, abs_mean, variance, l2, max_abs)"
            )))
        }
    })
}

/// timed changes by constant id: `(time, [(id, value)])`
type Named = Vec<(f64, Vec<(String, f64)>)>;
/// a job's values (times x selections, row-major) or why its solve failed
type JobOut = Result<Vec<f64>, String>;

/// Per sample its own timed changes: a sequence of change lists (None: none).
struct SampleChanges(Vec<Vec<Change>>);

impl<'a, 'py> FromPyObject<'a, 'py> for SampleChanges {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let mut out = Vec::new();
        for item in obj.try_iter()? {
            let item = item?;
            out.push(if item.is_none() { Vec::new() } else { item.extract::<Vec<Change>>()? });
        }
        Ok(SampleChanges(out))
    }
}

/// The scan's checked inputs, all in core terms.
struct ScanJob {
    base: Option<Vec<f64>>,
    which: Vec<usize>,
    samples: Vec<Vec<f64>>,
    changes: Changes,
    own: Option<Vec<Changes>>,
    reg: Vec<u32>,
    o: ScanOptions,
}

fn run_scan(m: &Loaded, job: &ScanJob, times: &[f64], lanes: usize, hook: &Hook) -> Result<Option<ScanResult>, CoreError> {
    let c = &m.compiled;
    macro_rules! go {
        ($w:literal) => {
            c.scan_with::<$w>(job.base.as_deref(), &job.which, &job.samples, &job.changes, job.own.as_deref(), times,
                              &job.reg, &job.o, hook)
        };
    }
    match lanes {
        1 => go!(1),
        2 => go!(2),
        4 => go!(4),
        8 => go!(8),
        _ => Err(input(format!("lanes must be 1, 2, 4 or 8 (or 0: 4), got {lanes}"))),
    }
}

fn threads_of(threads: usize) -> usize {
    match threads {
        0 => std::thread::available_parallelism().map_or(1, |v| v.get()),
        t => t,
    }
}

fn array3(rows: Vec<Vec<Vec<f64>>>, nt: usize, nk: usize) -> PyResult<Array3<f64>> {
    let n = rows.len();
    let flat: Vec<f64> = rows.into_iter().flatten().flatten().collect();
    Array3::from_shape_vec((n, nt, nk), flat)
        .map_err(|e| exceptions::InputError::new_err(format!("internal: values of shape {:?}: {e}", (n, nt, nk))))
}

#[pymethods]
impl PyModel {
    /// Simulate many samples of this model: a dict with `values` (`(n_samples, len(times), len(keep))`, None when
    /// `keep_trajectories` is false), `reduced` (`{name: (n_samples, len(selections))}`), `pooled`
    /// (`{name: (n_samples,)}`), `quantiles` (`(len(quantiles), len(times), len(keep))` or None), `failed` (per
    /// sample None or why its solve failed; its values and reductions NaN), `times`, `selections` and `keep`.
    ///
    /// `samples` is `(n_samples, len(names))`: row s sets the constants `names` on top of `constants` (the model's
    /// constants where None). `changes` (`(time, {id: value})`, sorted, after `t0`) are common to every sample;
    /// `sample_changes` gives each sample its own (a sequence of n_samples change lists, None for none), merged
    /// with the common ones by time (at a time both give, the sample's value of a constant wins). `selections`
    /// default to the states; `keep` (a subset of the selections, default all) are the selections whose
    /// trajectories are returned and banded, reductions and pooled values are over every selection: the memory is
    /// n_samples × len(times) × len(keep) (none without trajectories and quantiles). `reductions` over the output
    /// times: mean, max, min, last, integral; `pooled` over every selection and time (finite values): total,
    /// abs_total, mean, abs_mean, variance, l2, max_abs. `quantiles` (in [0, 1]) over the samples that did not
    /// fail (NaN values left out; linear between order statistics).
    ///
    /// Samples run in batches of `lanes` (1, 2, 4, 8; 0: 4), in their order, samples with the same change schedule
    /// together; batches on `threads` threads (0: every core). With `step_control="per_lane"` (the default) every
    /// sample's values and error are those of `Model.simulate` of it alone (its constants, its merged changes),
    /// bit for bit, for any lanes and threads; `"shared"` gives a batch one step size. `progress(done, total)`
    /// is called after each batch (one call at a time, `done` increasing to n_samples), `cancel()` before each:
    /// a true value raises `phoskintime_core.Cancelled` and nothing is returned; an exception of either is
    /// raised. Solver settings default as in `simulate`. The GIL is released meanwhile.
    #[pyo3(signature = (samples, names, times, *, constants=None, changes=Vec::new(), sample_changes=None,
                        selections=None, keep=None, t0=0.0, lanes=0, threads=0, reductions=Vec::new(),
                        pooled=Vec::new(), keep_trajectories=true, quantiles=None, step_control="per_lane",
                        rtol=None, atol=None, method=None, max_steps=None, progress=None, cancel=None))]
    #[allow(clippy::too_many_arguments)]
    fn scan<'py>(
        &self,
        py: Python<'py>,
        samples: Real2,
        names: Vec<String>,
        times: Real1,
        constants: Option<Values>,
        changes: Vec<Change>,
        sample_changes: Option<SampleChanges>,
        selections: Option<Vec<String>>,
        keep: Option<Vec<String>>,
        t0: f64,
        lanes: usize,
        threads: usize,
        reductions: Vec<String>,
        pooled: Vec<String>,
        keep_trajectories: bool,
        quantiles: Option<Vec<f64>>,
        step_control: &str,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        progress: Option<Py<PyAny>>,
        cancel: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let step_control = step_control_of(step_control)?;
        let hook = Hook::new(Control::new(py, progress, cancel)?);
        let m = &self.loaded;
        let times = times.0;
        let samples = samples.0;
        let sel = selections.unwrap_or_else(|| m.state_ids());
        let keep_names = keep.unwrap_or_else(|| sel.clone());
        let constants = constants.map(|v| v.0);
        let flat = |ch: Vec<Change>| -> Named { ch.into_iter().map(|Change(t, v)| (t, v.0)).collect() };
        let changes = flat(changes);
        let own: Option<Vec<Named>> = sample_changes.map(|s| s.0.into_iter().map(flat).collect());
        let qs = quantiles.unwrap_or_default();
        let args = SimArgs { rtol, atol, method, max_steps, newton_tol: None };
        let lanes = if lanes == 0 { 4 } else { lanes };
        let r = py
            .detach(|| {
                let (sim, reg) = m.run_settings(&args, t0, step_control, &times, &sel)?;
                let base = m.consts(constants.as_deref())?.map(|c| c.into_iter().map(|v| v[0]).collect());
                let which = names
                    .iter()
                    .map(|n| m.constants.get(n).copied().ok_or_else(|| input(format!("unknown constant '{n}'"))))
                    .collect::<Result<Vec<_>, _>>()?;
                for (k, row) in samples.iter().enumerate() {
                    if let Some(j) = (0..row.len()).find(|&j| !row[j].is_finite()) {
                        return Err(input(format!("samples[{k}]: constant '{}' = {} is not finite", names[j], row[j])));
                    }
                }
                let keep = keep_names
                    .iter()
                    .map(|n| {
                        sel.iter().position(|s| s == n).ok_or_else(|| input(format!("keep: '{n}' is not one of the selections")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let own = match &own {
                    None => None,
                    Some(lists) => Some(lists.iter().map(|l| m.changes(l)).collect::<Result<Vec<_>, _>>()?),
                };
                let o = ScanOptions {
                    sim,
                    threads: threads_of(threads),
                    keep_trajectories,
                    reductions: reductions.iter().map(|n| reduce_of(n)).collect::<Result<_, _>>()?,
                    pooled: pooled.iter().map(|n| pool_of(n)).collect::<Result<_, _>>()?,
                    keep: (keep.len() != sel.len() || keep.iter().enumerate().any(|(i, &k)| i != k)).then_some(keep),
                    quantiles: qs.clone(),
                };
                let job = ScanJob { base, which, samples, changes: m.changes(&changes)?, own, reg, o };
                run_scan(m, &job, &times, lanes, &hook)
            })
            .map_err(py_err)?;
        let Some(r) = r else { return Err(hook.ended()) };
        // an exception of a callable after the last batch (none is asked then): nothing to keep
        let (nt, nk, n) = (times.len(), keep_names.len(), r.failed.len());
        let d = PyDict::new(py);
        match r.trajectories {
            Some(t) => d.set_item("values", array3(t, nt, nk)?.into_pyarray(py))?,
            None => d.set_item("values", py.None())?,
        }
        let red = PyDict::new(py);
        for (name, v) in reductions.iter().zip(r.reduced) {
            let flat: Vec<f64> = v.into_iter().flatten().collect();
            let a = Array2::from_shape_vec((n, sel.len()), flat)
                .map_err(|e| exceptions::InputError::new_err(format!("internal: reductions: {e}")))?;
            red.set_item(name, a.into_pyarray(py))?;
        }
        d.set_item("reduced", red)?;
        let pl = PyDict::new(py);
        for (name, v) in pooled.iter().zip(r.pooled) {
            pl.set_item(name, Array1::from_vec(v).into_pyarray(py))?;
        }
        d.set_item("pooled", pl)?;
        if qs.is_empty() {
            d.set_item("quantiles", py.None())?;
        } else {
            d.set_item("quantiles", array3(r.bands, nt, nk)?.into_pyarray(py))?;
        }
        d.set_item("failed", r.failed)?;
        d.set_item("times", Array1::from_vec(r.times).into_pyarray(py))?;
        d.set_item("selections", sel)?;
        d.set_item("keep", keep_names)?;
        Ok(d)
    }
}

/// One job of `run_scenarios`, as given.
struct ScenarioIn {
    model: Py<PyModel>,
    constants: Option<Vec<(String, f64)>>,
    changes: Vec<(f64, Vec<(String, f64)>)>,
    times: Vec<f64>,
    selections: Option<Vec<String>>,
    y0: Option<Vec<f64>>,
    t0: f64,
}

const SCENARIO_KEYS: [&str; 7] = ["model", "constants", "changes", "times", "selections", "y0", "t0"];

fn scenario_of(k: usize, job: &Bound<'_, PyAny>) -> PyResult<ScenarioIn> {
    let d = job.cast::<PyDict>().map_err(|_| PyTypeError::new_err(format!("jobs[{k}] is not a dict")))?;
    for key in d.keys() {
        let key: String = key.extract()?;
        if !SCENARIO_KEYS.contains(&key.as_str()) {
            return Err(PyTypeError::new_err(format!("jobs[{k}]: unknown key '{key}' (one of {})", SCENARIO_KEYS.join(", "))));
        }
    }
    let get = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> { Ok(d.get_item(key)?.filter(|v| !v.is_none())) };
    let model = get("model")?
        .ok_or_else(|| PyTypeError::new_err(format!("jobs[{k}] has no model")))?
        .extract::<Py<PyModel>>()
        .map_err(|_| PyTypeError::new_err(format!("jobs[{k}]: model is not a phoskintime_core.Model")))?;
    let times = get("times")?.ok_or_else(|| PyTypeError::new_err(format!("jobs[{k}] has no times")))?.extract::<Real1>()?.0;
    Ok(ScenarioIn {
        model,
        constants: get("constants")?.map(|v| v.extract::<Values>().map(|v| v.0)).transpose()?,
        changes: get("changes")?
            .map(|v| v.extract::<Vec<Change>>())
            .transpose()?
            .unwrap_or_default()
            .into_iter()
            .map(|Change(t, v)| (t, v.0))
            .collect(),
        times,
        selections: get("selections")?.map(|v| v.extract()).transpose()?,
        y0: get("y0")?.map(|v| v.extract::<Real1>().map(|v| v.0)).transpose()?,
        t0: get("t0")?.map(|v| v.extract()).transpose()?.unwrap_or(0.0),
    })
}

/// A checked job: its model, inputs in core terms.
struct Scenario<'a> {
    m: &'a Loaded,
    consts: Option<Vec<[f64; 1]>>,
    changes: Changes,
    times: &'a [f64],
    reg: Vec<u32>,
    y0: Option<&'a [f64]>,
    o: SimOptions,
}

/// Simulate every job of `jobs` alone (one simulation each, as `Model.simulate`): a list of dicts with `values`
/// (`(len(times), len(selections))`, NaN when the solve failed), `error` (None or why it failed), `times` and
/// `selections`, in the order of the jobs.
///
/// A job is a dict: `model` (a `Model`), `times`, and optionally `constants` (`{id: value}`), `changes`
/// (`(time, {id: value})`), `selections` (default: the model's states), `y0` and `t0` (as in `Model.simulate`).
/// Jobs may use different models, times, selections and changes. An input error of any job (an unknown id,
/// unsorted times) raises before any simulation. Each job's result is `Model.simulate` of it, bit for bit, for any
/// number of `threads` (0: every core; one job per thread at a time). The solver settings are common to all jobs
/// and default as in `Model.simulate`. `progress(done, total)` is called after each job (one call at a time,
/// `done` increasing), `cancel()` before each: a true value raises `phoskintime_core.Cancelled` and nothing is
/// returned; an exception of either is raised. The GIL is released meanwhile.
#[pyfunction]
#[pyo3(signature = (jobs, *, threads=0, rtol=None, atol=None, method=None, max_steps=None, progress=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn run_scenarios<'py>(
    py: Python<'py>,
    jobs: Bound<'py, PyAny>,
    threads: usize,
    rtol: Option<f64>,
    atol: Option<f64>,
    method: Option<String>,
    max_steps: Option<usize>,
    progress: Option<Py<PyAny>>,
    cancel: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let hook = Hook::new(Control::new(py, progress, cancel)?);
    let given: Vec<ScenarioIn> =
        jobs.try_iter()?.enumerate().map(|(k, j)| scenario_of(k, &j?)).collect::<PyResult<_>>()?;
    let models: Vec<Bound<'py, PyModel>> = given.iter().map(|g| g.model.bind(py).clone()).collect();
    let loaded: Vec<&Loaded> = models.iter().map(|b| &b.get().loaded).collect();
    let given_ref = &given;
    let args = SimArgs { rtol, atol, method, max_steps, newton_tol: None };
    let total = given.len();
    let out = py
        .detach(|| -> Result<Option<Vec<JobOut>>, CoreError> {
            // every job checked before any runs
            let mut jobs = Vec::with_capacity(total);
            for (k, (g, &m)) in given_ref.iter().zip(&loaded).enumerate() {
                let at = |e: CoreError| match e {
                    CoreError::Input(msg) => CoreError::Input(format!("jobs[{k}]: {msg}")),
                    e => e,
                };
                let sel = g.selections.clone().unwrap_or_else(|| m.state_ids());
                let (o, reg) = m.run_settings(&args, finite(g.t0, "t0").map_err(at)?, Default::default(), &g.times, &sel).map_err(at)?;
                let consts = m.consts(g.constants.as_deref()).map_err(at)?;
                let changes = m.changes(&g.changes).map_err(at)?;
                if let Some(y) = &g.y0 {
                    m.states_in(y, "y0").map_err(at)?;
                }
                jobs.push(Scenario { m, consts, changes, times: &g.times, reg, y0: g.y0.as_deref(), o });
            }
            let one = |j: &Scenario| -> Result<JobOut, CoreError> {
                match j.m.run_one(j.consts.as_deref(), &j.changes, j.y0, j.times, &j.reg, &j.o) {
                    Ok(v) => Ok(Ok(v)),
                    Err(e @ CoreError::SolveFailed { .. }) => Ok(Err(e.to_string())),
                    Err(e) => Err(e),
                }
            };
            let threads = threads_of(threads).min(total.max(1));
            let next = AtomicUsize::new(0);
            let stop = std::sync::atomic::AtomicBool::new(false);
            let ended = std::sync::atomic::AtomicBool::new(false);
            let done = Mutex::new(0usize);
            let slots: Mutex<Vec<Option<Result<JobOut, CoreError>>>> =
                Mutex::new((0..total).map(|_| None).collect());
            let work = || loop {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let k = next.fetch_add(1, Ordering::SeqCst);
                if k >= total {
                    break;
                }
                if hook.cancelled() {
                    ended.store(true, Ordering::SeqCst);
                    stop.store(true, Ordering::SeqCst);
                    break;
                }
                let r = one(&jobs[k]);
                let bad = r.is_err();
                slots.lock().unwrap()[k] = Some(r);
                if bad {
                    stop.store(true, Ordering::SeqCst);
                    continue;
                }
                let mut d = done.lock().unwrap();
                *d += 1;
                if !hook.samples_done(*d, total) {
                    ended.store(true, Ordering::SeqCst);
                    stop.store(true, Ordering::SeqCst);
                }
            };
            if threads <= 1 {
                work();
            } else {
                std::thread::scope(|s| {
                    for _ in 0..threads {
                        s.spawn(work);
                    }
                });
            }
            if ended.load(Ordering::SeqCst) {
                return Ok(None);
            }
            let mut out = Vec::with_capacity(total);
            for (k, s) in slots.into_inner().unwrap().into_iter().enumerate() {
                match s {
                    Some(r) => out.push(r?),
                    None => return Err(input(format!("internal: job {k} did not run"))),
                }
            }
            Ok(Some(out))
        })
        .map_err(py_err)?;
    let Some(out) = out else { return Err(hook.ended()) };
    let list = PyList::empty(py);
    for (g, (r, model)) in given.iter().zip(out.into_iter().zip(&models)) {
        let sel = g.selections.clone().unwrap_or_else(|| model.get().loaded.state_ids());
        let (nt, ns) = (g.times.len(), sel.len());
        let d = PyDict::new(py);
        let (values, error) = match r {
            Ok(v) => (v, None),
            Err(e) => (vec![f64::NAN; nt * ns], Some(e)),
        };
        let a: Bound<'py, PyArray2<f64>> = crate::common::matrix(py, nt, ns, values)?;
        d.set_item("values", a)?;
        d.set_item("error", error)?;
        d.set_item("times", Array1::from_vec(g.times.clone()).into_pyarray(py))?;
        d.set_item("selections", sel)?;
        list.append(d)?;
    }
    Ok(list)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_scenarios, m)?)
}
