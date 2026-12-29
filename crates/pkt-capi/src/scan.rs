//! Batched simulation (`Model.scan`, `run_scenarios`), moved from `crates/pkt-py/src/scan.rs`.

use crate::common::{finite, threads_of, SimArgs};
use crate::control::Control;
use crate::model::{changes_arg, constants_arg, step_control_of, Changes, PktModel};
use crate::value::{as_changes, as_list, as_values, as_vec, Args, Dict, Value};
use crate::{input, Failure};
use pktcore::scan::{Pool, Reduce, ScanHook, ScanOptions, ScanResult};
use pktcore::{CoreError, SimOptions};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn core_input(msg: String) -> CoreError {
    CoreError::Input(msg)
}

struct Hook<'a>(&'a Control);

impl ScanHook for Hook<'_> {
    fn cancelled(&self) -> bool {
        !self.0.go_on()
    }

    fn samples_done(&self, done: usize, total: usize) -> bool {
        self.0.progress(done, total)
    }
}

fn reduce_of(name: &str) -> Result<Reduce, CoreError> {
    Ok(match name {
        "mean" => Reduce::Mean,
        "max" => Reduce::Max,
        "min" => Reduce::Min,
        "last" => Reduce::Last,
        "integral" => Reduce::Integral,
        _ => return Err(core_input(format!("unknown reduction '{name}' (one of mean, max, min, last, integral)"))),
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
            return Err(core_input(format!(
                "unknown pooled value '{name}' (one of total, abs_total, mean, abs_mean, variance, l2, max_abs)"
            )))
        }
    })
}

/// timed changes by constant id: `(time, [(id, value)])`
type Named = Vec<(f64, Vec<(String, f64)>)>;
/// a job's values (times x selections, row-major) or why its solve failed
type JobOut = Result<Vec<f64>, String>;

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

fn run_scan(m: &PktModel, job: &ScanJob, times: &[f64], lanes: usize, hook: &Hook) -> Result<Option<ScanResult>, CoreError> {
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
        _ => Err(core_input(format!("lanes must be 1, 2, 4 or 8 (or 0: 4), got {lanes}"))),
    }
}

/// `n` arrays of shape `(nt, nk)` as one array.
fn array3(rows: Vec<Vec<Vec<f64>>>, nt: usize, nk: usize) -> Result<Value, Failure> {
    let n = rows.len();
    let flat: Vec<f64> = rows.into_iter().flatten().flatten().collect();
    Value::array3_of(vec![n, nt, nk], flat)
}

/// Per sample its own change lists (an item None: none).
fn sample_changes_of(v: &Value) -> Option<Vec<Named>> {
    as_list(v)?.iter().map(as_changes).collect()
}

pub(crate) fn scan(m: &PktModel, a: &Args, control: &Control) -> Result<Value, Failure> {
    let step_control = step_control_of(a.str("step_control")?)?;
    let hook = Hook(control);
    let times = a.vec("times")?;
    let samples = a.rows("samples")?;
    let names = a.strs("names")?;
    let sel = a.opt_strs("selections")?.unwrap_or_else(|| m.state_ids());
    let keep_names = a.opt_strs("keep")?.unwrap_or_else(|| sel.clone());
    let constants = constants_arg(a)?;
    let changes = changes_arg(a, "changes")?;
    let own = a.opt("sample_changes", sample_changes_of)?;
    let qs = a.opt_vec("quantiles")?.unwrap_or_default();
    let reductions = a.strs("reductions")?;
    let pooled = a.strs("pooled")?;
    let keep_trajectories = a.bool("keep_trajectories")?;
    let threads = a.usize("threads")?;
    let args = SimArgs::of(a)?;
    let lanes = a.usize("lanes")?;
    let lanes = if lanes == 0 { 4 } else { lanes };
    let (sim, reg) = m.run_settings(&args, a.f64("t0")?, step_control, &times, &sel)?;
    let base = m.consts(constants.as_deref())?.map(|c| c.into_iter().map(|v| v[0]).collect());
    let which = names
        .iter()
        .map(|n| m.constants.get(n).copied().ok_or_else(|| core_input(format!("unknown constant '{n}'"))))
        .collect::<Result<Vec<_>, _>>()?;
    for (k, row) in samples.iter().enumerate() {
        if let Some(j) = (0..row.len()).find(|&j| !row[j].is_finite()) {
            return Err(input(format!("samples[{k}]: constant '{}' = {} is not finite", names[j], row[j])));
        }
    }
    let keep = keep_names
        .iter()
        .map(|n| sel.iter().position(|s| s == n).ok_or_else(|| core_input(format!("keep: '{n}' is not one of the selections"))))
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
    let r = run_scan(m, &job, &times, lanes, &hook)?;
    let Some(r) = r else { return Err(control.failure()) };
    // an exception of a callable after the last batch (none is asked then): nothing to keep
    let (nt, nk, n) = (times.len(), keep_names.len(), r.failed.len());
    let mut d = Dict::new();
    let values = match r.trajectories {
        Some(t) => array3(t, nt, nk)?,
        None => Value::None,
    };
    d.set("values", values);
    let mut red = Dict::new();
    for (name, v) in reductions.iter().zip(r.reduced) {
        let flat: Vec<f64> = v.into_iter().flatten().collect();
        red.set(name, Value::matrix(n, sel.len(), flat)?);
    }
    d.set("reduced", red.value());
    let mut pl = Dict::new();
    for (name, v) in pooled.iter().zip(r.pooled) {
        pl.set(name, Value::vec_f64(v));
    }
    d.set("pooled", pl.value());
    d.set("quantiles", if qs.is_empty() { Value::None } else { array3(r.bands, nt, nk)? });
    d.set("failed", Value::List(r.failed.into_iter().map(|e| Value::opt(e, Value::Str)).collect()));
    d.set("times", Value::vec_f64(r.times));
    d.set("selections", Value::strs(&sel));
    d.set("keep", Value::strs(&keep_names));
    Ok(d.value())
}

/// One job of `run_scenarios`, as given (the C++ side has checked the dict's keys and types).
struct ScenarioIn<'a> {
    m: &'a PktModel,
    constants: Option<Vec<(String, f64)>>,
    changes: Named,
    times: Vec<f64>,
    selections: Option<Vec<String>>,
    y0: Option<Vec<f64>>,
    t0: f64,
}

fn scenario_of(v: &Value) -> Result<ScenarioIn<'_>, Failure> {
    let bad = || input("internal: a job of the wrong shape");
    let Value::Dict(d) = v else { return Err(bad()) };
    let a = Args(d);
    let m = match a.get("model") {
        // the caller keeps every model alive for the call
        Value::Model(p) => unsafe { p.as_ref() }.ok_or_else(bad)?,
        _ => return Err(bad()),
    };
    Ok(ScenarioIn {
        m,
        constants: a.opt("constants", as_values)?,
        changes: changes_arg(&a, "changes")?,
        times: a.need("times", as_vec)?,
        selections: a.opt_strs("selections")?,
        y0: a.opt_vec("y0")?,
        t0: a.opt_f64("t0")?.unwrap_or(0.0),
    })
}

/// A checked job: its model, inputs in core terms.
struct Scenario<'a> {
    m: &'a PktModel,
    consts: Option<Vec<[f64; 1]>>,
    changes: Changes,
    times: &'a [f64],
    reg: Vec<u32>,
    y0: Option<&'a [f64]>,
    o: SimOptions,
}

pub(crate) fn run_scenarios(a: &Args, control: &Control) -> Result<Value, Failure> {
    let hook = Hook(control);
    let given: Vec<ScenarioIn> = a.list("jobs")?.iter().map(scenario_of).collect::<Result<_, _>>()?;
    let threads = a.usize("threads")?;
    let args = SimArgs::of(a)?;
    let total = given.len();
    // every job checked before any runs
    let mut jobs = Vec::with_capacity(total);
    for (k, g) in given.iter().enumerate() {
        let m = g.m;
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
        return Err(control.failure());
    }
    let mut list = Vec::with_capacity(total);
    for (k, (g, s)) in given.iter().zip(slots.into_inner().unwrap()).enumerate() {
        let r = match s {
            Some(r) => r?,
            None => return Err(input(format!("internal: job {k} did not run"))),
        };
        let sel = g.selections.clone().unwrap_or_else(|| g.m.state_ids());
        let (nt, ns) = (g.times.len(), sel.len());
        let (values, error) = match r {
            Ok(v) => (v, None),
            Err(e) => (vec![f64::NAN; nt * ns], Some(e)),
        };
        let mut d = Dict::new();
        d.set("values", Value::matrix(nt, ns, values)?);
        d.set("error", Value::opt(error, Value::Str));
        d.set("times", Value::vec_f64(g.times.clone()));
        d.set("selections", Value::strs(&sel));
        list.push(d.value());
    }
    Ok(Value::List(list))
}
