//! The problem handle and its calls (`Problem` of the Python module).

use crate::common::{check_x, unknown, SimArgs};
use crate::value::{Args, Dict, Value};
use crate::{guard, input, slice, Failure, PktStatus};
use pktcore::problem::{Problem, Scale};
use pktcore::{CoreError, SimOptions};
use std::path::{Component, Path, PathBuf};

/// The scale name of a parameter: `lin`, `log` (natural) or `log10`.
pub fn scale_name(s: Scale) -> &'static str {
    match s {
        Scale::Lin => "lin",
        Scale::Log => "log",
        Scale::Log10 => "log10",
    }
}

/// Per estimated parameter (x order), its `lower`, `upper` and `nominal` as the problem document `text` gives them
/// (linear values). `p` must be the problem loaded from `text`.
pub fn linear_table(p: &Problem, text: &str) -> Result<Vec<[f64; 3]>, CoreError> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| CoreError::Invalid(format!("problem JSON: {e}")))?;
    let rows = v["parameters"].as_array().ok_or_else(|| CoreError::Invalid("problem JSON: no parameters".into()))?;
    if rows.len() != p.params.len() {
        return Err(CoreError::Invalid("problem JSON: the parameter table changed".into()));
    }
    p.est
        .iter()
        .map(|&i| {
            let f = |k: &str| {
                rows[i][k].as_f64().ok_or_else(|| CoreError::Invalid(format!("parameter '{}': {k} is not a number", p.params[i].id)))
            };
            Ok([f("lower")?, f("upper")?, f("nominal")?])
        })
        .collect()
}

/// The registers of output names: a symbol of the model (state, constant, discrete variable, assignment, reaction,
/// `__d_<state>`) or, when no symbol has the name, an observable id of the problem.
pub fn selection_registers(p: &Problem, names: &[String]) -> Result<Vec<u32>, CoreError> {
    names
        .iter()
        .map(|n| {
            if let Some(r) = p.compiled.reg_of(n) {
                return Ok(r);
            }
            if let Some(i) = p.observable_ids().iter().position(|o| o == n) {
                if let Some(r) = p.compiled.reg_of(&format!("__obs{i}")) {
                    return Ok(r);
                }
            }
            Err(CoreError::Input(format!(
                "unknown selection '{n}' (a state, constant, assignment, reaction or observable id)"
            )))
        })
        .collect()
}

/// The trajectories of one experiment.
#[derive(Debug, Clone)]
pub struct Trajectory {
    /// index into [`Problem::experiments`]
    pub experiment: usize,
    /// its simulation condition (None without conditions)
    pub condition: Option<String>,
    /// its pre-equilibration condition
    pub preequilibration_condition: Option<String>,
    /// output times
    pub times: Vec<f64>,
    /// row-major `times.len() x selections`: `values[t * k + j]` is selection `j` at time `t`
    pub values: Vec<f64>,
}

/// Simulate experiments of `p` at x (one lane each): the selections at `times` (None: the experiment's own
/// times, its measurement times and t0), each experiment with its condition's constants and pre-equilibration,
/// as [`Problem::evaluate`] runs it. `experiments` None: all, in order.
pub fn simulate(
    p: &Problem,
    x: &[f64],
    selections: &[String],
    times: Option<&[f64]>,
    experiments: Option<&[usize]>,
    o: &SimOptions,
) -> Result<Vec<Trajectory>, CoreError> {
    check_x(p, x, "x")?;
    if let Some(t) = times {
        // the solver's own check (sorted, not before t0) lets NaN and infinities through
        if let Some((i, v)) = t.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(CoreError::Input(format!("output time times[{i}] = {v:?} is not finite")));
        }
    }
    let sel = selection_registers(p, selections)?;
    let all: Vec<usize> = (0..p.experiments.len()).collect();
    let which = experiments.unwrap_or(&all);
    if let Some(&e) = which.iter().find(|&&e| e >= p.experiments.len()) {
        return Err(CoreError::Input(format!("experiment {e} does not exist (the problem has {})", p.experiments.len())));
    }
    let mut out = Vec::with_capacity(which.len());
    for &e in which {
        let ex = &p.experiments[e];
        let t: Vec<f64> = times.map(<[f64]>::to_vec).unwrap_or_else(|| ex.times.clone());
        let c: Vec<[f64; 1]> = p.experiment_constants(e, x).iter().map(|&v| [v]).collect();
        // the options `Problem::evaluate` gives experiment e: the problem's t0 and the experiment's pre-equilibration
        let eo = SimOptions { t0: p.t0, preequilibration: ex.preequilibration.clone(), ..o.clone() };
        let r = p.compiled.simulate::<1>(Some(&c), &t, &sel, &eo)?;
        if let Some(err) = &r.lane_errors[0] {
            // as `Problem::evaluate` reports a failed lane (one lane: the solver returns its error instead)
            return Err(CoreError::SolveFailed { lane: Some(0), reason: err.clone(), time: 0.0 });
        }
        let values = r.values.iter().flat_map(|row| row.iter().map(|v| v[0])).collect();
        out.push(Trajectory {
            experiment: e,
            condition: ex.condition.clone(),
            preequilibration_condition: ex.preequilibration_condition.clone(),
            times: t,
            values,
        });
    }
    Ok(out)
}

/// The folder of a PEtab v1 problem given as its `problem.yaml` or as the folder itself, written as Python's
/// `str(Path(folder))` writes it (the document records it): no `.` components, no repeated or trailing separators.
fn petab_dir(path: &Path) -> Result<String, Failure> {
    let dir = if path.is_dir() {
        path
    } else {
        if !path.is_file() {
            return Err(Failure(PktStatus::PKT_NOT_FOUND, format!("{}: no such PEtab problem", path.display())));
        }
        if path.file_name().is_none_or(|n| n != "problem.yaml") {
            return Err(input(format!(
                "a PEtab v1 problem is its problem.yaml or the folder that holds it, not {}",
                path.display()
            )));
        }
        path.parent().unwrap_or(Path::new(""))
    };
    let clean: PathBuf = dir.components().filter(|c| *c != Component::CurDir).collect();
    match clean.to_str() {
        Some("") => Ok(".".into()),
        Some(s) => Ok(s.into()),
        None => Err(input("the path is not valid UTF-8")),
    }
}

/// A loaded estimation problem (`phoskintime-core-problem/1`). Immutable after loading.
pub struct PktProblem {
    pub(crate) problem: Problem,
    /// the problem document (pickling)
    pub(crate) source: String,
    /// per estimated parameter (x order): lower, upper and nominal as the document gives them (linear values)
    pub(crate) linear: Vec<[f64; 3]>,
}

impl PktProblem {
    fn new(text: String) -> Result<Self, CoreError> {
        let problem = Problem::from_json(&text)?;
        let linear = linear_table(&problem, &text)?;
        Ok(PktProblem { problem, source: text, linear })
    }

    fn x_from(&self, a: &Args, name: &str, what: &str) -> Result<Vec<f64>, Failure> {
        let v = a.vec(name)?;
        if v.len() != self.problem.n_x() {
            return Err(input(format!("{what} has {} values, the problem estimates {}", v.len(), self.problem.n_x())));
        }
        Ok(v)
    }
}

/// The values of a simulation: one dict per trajectory.
fn trajectories(p: &Problem, a: &Args) -> Result<Value, Failure> {
    let x = a.opt_vec("x")?.unwrap_or_else(|| p.x_nominal());
    let sel = a.opt_strs("selections")?.unwrap_or_else(|| p.compiled.state_ids.clone());
    let times = a.opt_vec("times")?;
    let experiments = a.opt_usizes("experiments")?;
    let o = SimArgs::of(a)?.options()?;
    let trajs = simulate(p, &x, &sel, times.as_deref(), experiments.as_deref(), &o)?;
    let mut out = Vec::with_capacity(trajs.len());
    for t in trajs {
        let mut d = Dict::new();
        d.set("experiment", Value::uint(t.experiment));
        d.set("condition", Value::opt(t.condition, Value::Str));
        d.set("preequilibration_condition", Value::opt(t.preequilibration_condition, Value::Str));
        let n = t.times.len();
        d.set("times", Value::vec_f64(t.times));
        d.set("selections", Value::strs(&sel));
        d.set("values", Value::matrix(n, sel.len(), t.values)?);
        out.push(d.value());
    }
    Ok(Value::List(out))
}

fn residuals_and_jacobian(p: &Problem, a: &Args) -> Result<(Value, Value), Failure> {
    let x = a.vec("x")?;
    let o = SimArgs::of(a)?.options()?;
    check_x(p, &x, "x")?;
    let (e, j) = p.jacobian_auto(&x, &o)?;
    let m = e.residuals.len();
    Ok((Value::vec_f64(e.residuals), Value::matrix(m, p.n_x(), j)?))
}

/// Every method and property of `Problem` but those of fits, Laplace and profiles.
pub(crate) fn call(h: &PktProblem, method: &str, a: &Args) -> Result<Value, Failure> {
    let p = &h.problem;
    let linear = |k: usize| Value::vec_f64(h.linear.iter().map(|v| v[k]).collect());
    let ids = |f: &dyn Fn(usize) -> Value| Value::List(p.est.iter().map(|&i| f(i)).collect());
    Ok(match method {
        "json" => Value::str(h.source.clone()),
        "repr" => Value::str(format!(
            "Problem(n_x={}, n_residuals={}, n_measurements={}, experiments={}, states={})",
            p.n_x(),
            p.n_residuals(),
            p.n_measurements(),
            p.experiments.len(),
            p.compiled.n_states()
        )),
        "n_x" => Value::uint(p.n_x()),
        "n_residuals" => Value::uint(p.n_residuals()),
        "n_scale_rows" => Value::uint(p.n_scale_rows()),
        "scale_row_measurements" => Value::uints(&p.scale_row_measurements().collect::<Vec<_>>()),
        "n_measurements" => Value::uint(p.n_measurements()),
        "parameter_ids" => ids(&|i| Value::str(p.params[i].id.clone())),
        "parameter_scales" => ids(&|i| Value::str(scale_name(p.params[i].scale))),
        "table_ids" => Value::List(p.params.iter().map(|q| Value::str(q.id.clone())).collect()),
        "x_nominal" => Value::vec_f64(p.x_nominal()),
        "bounds" => {
            let (lo, hi) = p.bounds();
            Value::Tuple(vec![Value::vec_f64(lo), Value::vec_f64(hi)])
        }
        "bounds_linear" => Value::Tuple(vec![linear(0), linear(1)]),
        "nominal_linear" => linear(2),
        "to_scale" => {
            let v = h.x_from(a, "values", "values")?;
            Value::vec_f64(p.est.iter().zip(&v).map(|(&i, &a)| p.params[i].scale.apply(a)).collect())
        }
        "from_scale" => {
            let v = h.x_from(a, "x", "x")?;
            Value::vec_f64(p.est.iter().zip(&v).map(|(&i, &a)| p.params[i].scale.unscale(a)).collect())
        }
        "observable_ids" => Value::strs(p.observable_ids()),
        "state_ids" => Value::strs(&p.compiled.state_ids),
        "t0" => Value::float(p.t0),
        "experiments" => Value::List(
            p.experiments
                .iter()
                .map(|ex| {
                    let mut d = Dict::new();
                    d.set("condition", Value::opt(ex.condition.clone(), Value::Str));
                    d.set("preequilibration_condition", Value::opt(ex.preequilibration_condition.clone(), Value::Str));
                    d.set("times", Value::vec_f64(ex.times.clone()));
                    d.set("steady_state", Value::Bool(ex.steady_state));
                    d.value()
                })
                .collect(),
        ),
        // JSON text (C++ parses it with Python's json), None when absent
        "reference" => Value::opt(p.reference.as_ref(), |v| Value::Str(v.to_string())),
        "residuals" => {
            let x = a.vec("x")?;
            let o = SimArgs::of(a)?.options()?;
            check_x(p, &x, "x")?;
            Value::vec_f64(p.evaluate(&x, &o)?.residuals)
        }
        "evaluate" => {
            let x = a.vec("x")?;
            let o = SimArgs::of(a)?.options()?;
            check_x(p, &x, "x")?;
            let e = p.evaluate(&x, &o)?;
            let mut d = Dict::new();
            d.set("data_cost", Value::float(e.data_cost));
            d.set("prior_cost", Value::float(e.prior_cost));
            d.set("scale_cost", Value::float(e.scale_cost));
            d.set("cost", Value::float(e.cost()));
            d.set("nll", Value::float(e.nll));
            d.set("cost_constant", Value::float(p.cost_constant(&e)));
            let by = p.observable_ids().iter().zip(&e.data_by_obs).map(|(k, v)| (Value::str(k.as_str()), Value::float(*v)));
            d.set("data_by_observable", Value::Dict(by.collect()));
            d.set("residuals", Value::vec_f64(e.residuals));
            d.set("sigma", Value::vec_f64(e.sigma));
            d.value()
        }
        "jacobian" => residuals_and_jacobian(p, a)?.1,
        "residuals_and_jacobian" => {
            let (r, j) = residuals_and_jacobian(p, a)?;
            Value::Tuple(vec![r, j])
        }
        "simulate" => trajectories(p, a)?,
        n => return Err(unknown(n)),
    })
}

// ---- handles ----

fn load(out: *mut *mut PktProblem, make: impl FnOnce() -> Result<PktProblem, Failure>) -> PktStatus {
    guard(|| {
        if out.is_null() {
            return Err(input("out is null"));
        }
        unsafe { *out = std::ptr::null_mut() };
        let p = make()?;
        unsafe { *out = Box::into_raw(Box::new(p)) };
        Ok(())
    })
}

/// # Safety
/// `p` points to `len` bytes, or `len` is 0.
unsafe fn utf8<'a>(p: *const u8, len: usize, what: &str) -> Result<&'a str, Failure> {
    std::str::from_utf8(slice(p, len, what)?).map_err(|_| input(format!("{what} is not UTF-8")))
}

/// Load a problem from its JSON text. `*out` is the new handle, null on failure.
///
/// # Safety
/// `json` points to `len` bytes; `out` is writable.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_from_json(json: *const u8, len: usize, out: *mut *mut PktProblem) -> PktStatus {
    load(out, || Ok(PktProblem::new(utf8(json, len, "json")?.to_string())?))
}

/// Load a problem from a JSON file (path of `len` bytes, the file system encoding's).
///
/// # Safety
/// As `pkt_problem_from_json`.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_from_file(path: *const u8, len: usize, out: *mut *mut PktProblem) -> PktStatus {
    load(out, || {
        let path = os_path(slice(path, len, "path")?);
        let text = std::fs::read_to_string(&path).map_err(|e| {
            let status = match e.kind() {
                std::io::ErrorKind::NotFound => PktStatus::PKT_NOT_FOUND,
                std::io::ErrorKind::PermissionDenied => PktStatus::PKT_PERMISSION,
                _ => PktStatus::PKT_OS_ERROR,
            };
            Failure(status, format!("{}: {e}", path.display()))
        })?;
        Ok(PktProblem::new(text)?)
    })
}

/// Load a PEtab v1 problem (`problem.yaml` or its folder) with the native reader.
///
/// # Safety
/// As `pkt_problem_from_json`.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_from_petab(path: *const u8, len: usize, out: *mut *mut PktProblem) -> PktStatus {
    load(out, || {
        let dir = petab_dir(&os_path(slice(path, len, "path")?))?;
        let text = pkt_sbml::petab_json(&dir).map_err(|e| {
            let status = match e {
                pkt_sbml::Error::Unsupported { .. } => PktStatus::PKT_UNSUPPORTED,
                pkt_sbml::Error::Invalid(_) | pkt_sbml::Error::NotValid { .. } => PktStatus::PKT_INVALID,
            };
            Failure(status, e.to_string())
        })?;
        Ok(PktProblem::new(text)?)
    })
}

#[cfg(unix)]
fn os_path(bytes: &[u8]) -> PathBuf {
    use std::os::unix::ffi::OsStrExt;
    PathBuf::from(std::ffi::OsStr::from_bytes(bytes))
}

#[cfg(not(unix))]
fn os_path(bytes: &[u8]) -> PathBuf {
    PathBuf::from(String::from_utf8_lossy(bytes).into_owned())
}

/// Free a problem; null is allowed.
///
/// # Safety
/// `problem` is null or a handle not freed before, with no call on it running.
#[no_mangle]
pub unsafe extern "C" fn pkt_problem_free(problem: *mut PktProblem) {
    if !problem.is_null() {
        drop(Box::from_raw(problem));
    }
}
