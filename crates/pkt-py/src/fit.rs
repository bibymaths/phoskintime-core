//! Fits: multistart and one fit with held parameters (methods of `Problem`), and their plain-Rust part.

use crate::common::{check_x, matrix, optimizer_names, py_err, Real1, Real2, SimArgs};
use crate::problem::PyProblem;
use numpy::{IntoPyArray, PyArray2};
use pktcore::fit::{fit_start_held, fit_starts, FitOptions, LossKind, Optimizer, PtrfStructure, PtrfTrSolver, StartResult};
use pktcore::starts::{design, start_values, Sampling};
use pktcore::optima::{distinct_optima, Optima, OptimaSettings};
use pktcore::problem::Problem;
use pktcore::CoreError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Settings of a fit; `None` keeps [`FitOptions::default`] (ptrf, structure auto, ftol = xtol = gtol = 1e-8,
/// max_nfev 0 = 100 per free parameter, max_iter 100000).
#[derive(Debug, Clone, Default)]
pub struct FitArgs {
    /// `trf`, `ptrf`, `blm`, `lbfgsb` or `tnc` ([`Optimizer::from_name`])
    pub optimizer: Option<String>,
    /// `auto`, `dense`, `forced` or `sparse` ([`PtrfStructure::from_name`]; `ptrf` only)
    pub ptrf_structure: Option<String>,
    /// secant updates in a row between exact Jacobians (`ptrf` only; 0: none)
    pub ptrf_secant: Option<usize>,
    /// `exact` or `lsmr` ([`PtrfTrSolver::from_name`]; `ptrf` only)
    pub ptrf_tr_solver: Option<String>,
    /// relative cost-change tolerance
    pub ftol: Option<f64>,
    /// relative step tolerance
    pub xtol: Option<f64>,
    /// gradient tolerance
    pub gtol: Option<f64>,
    /// `linear` (the default), `soft_l1`, `huber`, `cauchy` or `arctan` ([`LossKind::from_name`]; `ptrf` only)
    pub loss: Option<String>,
    /// SciPy's `f_scale` of a robust loss
    pub loss_scale: Option<f64>,
    /// residual evaluations; 0: 100 per free parameter
    pub max_nfev: Option<u64>,
    /// optimizer iterations
    pub max_iter: Option<u64>,
    /// the simulations of every evaluation
    pub sim: SimArgs,
}

impl FitArgs {
    /// The [`FitOptions`] of these settings. Errors: an unknown optimizer, structure or loss name, a tolerance that
    /// is negative or NaN, a loss scale that is not finite and positive, a robust loss with another optimizer than
    /// `ptrf` or with secant updates ([`CoreError::Input`]).
    pub fn options(&self) -> Result<FitOptions, CoreError> {
        let mut o = FitOptions { sim: self.sim.options()?, ..FitOptions::default() };
        if let Some(name) = &self.optimizer {
            o.optimizer = Optimizer::from_name(name).ok_or_else(|| {
                CoreError::Input(format!("unknown optimizer '{name}' (one of {})", optimizer_names().join(", ")))
            })?;
        }
        if let Some(name) = &self.ptrf_structure {
            o.ptrf_structure = PtrfStructure::from_name(name)
                .ok_or_else(|| CoreError::Input(format!("unknown ptrf_structure '{name}' (one of auto, dense, forced, sparse)")))?;
        }
        if let Some(name) = &self.ptrf_tr_solver {
            o.ptrf_tr_solver = PtrfTrSolver::from_name(name)
                .ok_or_else(|| CoreError::Input(format!("unknown ptrf_tr_solver '{name}' (one of exact, lsmr)")))?;
        }
        for (k, v, slot) in [("ftol", self.ftol, &mut o.ftol), ("xtol", self.xtol, &mut o.xtol), ("gtol", self.gtol, &mut o.gtol)] {
            if let Some(v) = v {
                if v.is_nan() || v < 0.0 {
                    return Err(CoreError::Input(format!("{k} must be >= 0, got {v}")));
                }
                *slot = v;
            }
        }
        if let Some(n) = self.ptrf_secant {
            o.ptrf_secant = n;
        }
        if let Some(n) = self.max_nfev {
            o.max_nfev = n;
        }
        if let Some(n) = self.max_iter {
            o.max_iter = n;
        }
        if let Some(name) = self.loss.as_deref().filter(|&n| n != "linear") {
            o.loss = Some(LossKind::from_name(name).ok_or_else(|| {
                CoreError::Input(format!("unknown loss '{name}' (one of linear, soft_l1, huber, cauchy, arctan)"))
            })?);
        }
        if let Some(v) = self.loss_scale {
            if !(v.is_finite() && v > 0.0) {
                return Err(CoreError::Input(format!("loss_scale must be finite and > 0, got {v}")));
            }
            o.f_scale = v;
        }
        if o.loss.is_some() && (o.optimizer != Optimizer::Ptrf || o.ptrf_secant > 0) {
            return Err(CoreError::Input("a robust loss needs optimizer ptrf without secant updates".into()));
        }
        Ok(o)
    }
}

/// A multistart fit: every start's result (in start order) and the distinct optima the converged ones reached
/// ([`distinct_optima`] with its default tolerances, as `pktcore fit` reports them).
#[derive(Debug, Clone)]
pub struct MultiFit {
    /// one per start, in the order of the starts
    pub results: Vec<StartResult>,
    /// the distinct optima
    pub optima: Optima,
    /// the options the fits ran with
    pub options: FitOptions,
    /// threads used
    pub threads: usize,
}

/// The number of threads of a multistart: `threads`, or every available core for 0; at most one per start.
pub fn thread_count(threads: usize, starts: usize) -> usize {
    let t = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
    t.clamp(1, starts.max(1))
}

/// Fits from every start ([`fit_starts`]; each fit on one thread, `threads` at a time).
pub fn fit_multistart(p: &Problem, starts: &[Vec<f64>], o: &FitOptions, threads: usize) -> Result<MultiFit, CoreError> {
    if starts.is_empty() {
        return Err(CoreError::Input("no starts".into()));
    }
    for (k, s) in starts.iter().enumerate() {
        check_x(p, s, &format!("start {k}"))?;
    }
    let threads = thread_count(threads, starts.len());
    let results = fit_starts(p, starts, o, threads);
    let optima = distinct_optima(p, &results, &OptimaSettings::default())?;
    Ok(MultiFit { results, optima, options: o.clone(), threads })
}

/// One fit from x0 with the parameters `held` (indices into x) kept at their x0 values ([`fit_start_held`]; a
/// profile refit). Errors: x0 of the wrong length or not finite, a held index outside x or given twice.
pub fn fit_one(p: &Problem, x0: &[f64], held: &[usize], o: &FitOptions) -> Result<StartResult, CoreError> {
    check_x(p, x0, "x0")?;
    if let Some(&i) = held.iter().find(|&&i| i >= p.n_x()) {
        return Err(CoreError::Input(format!("held index {i} is outside x (n = {})", p.n_x())));
    }
    let mut seen = held.to_vec();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        return Err(CoreError::Input("a held index is given twice".into()));
    }
    Ok(fit_start_held(p, x0, held, o))
}

fn start_dict<'py>(py: Python<'py>, k: usize, r: &StartResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("start", k)?;
    d.set_item("x0", r.x0.clone().into_pyarray(py))?;
    d.set_item("x", r.x.clone().into_pyarray(py))?;
    d.set_item("cost", r.cost)?;
    d.set_item("data_cost", r.data_cost)?;
    d.set_item("prior_cost", r.prior_cost)?;
    d.set_item("nll", r.nll)?;
    d.set_item("termination", &r.termination)?;
    d.set_item("status", r.status)?;
    d.set_item("converged", r.converged)?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("residual_evals", r.residual_evals)?;
    d.set_item("jacobian_evals", r.jacobian_evals)?;
    d.set_item("failed_simulations", r.failed_simulations)?;
    d.set_item("seconds", r.seconds)?;
    Ok(d)
}

pub(crate) fn options_dict<'py>(py: Python<'py>, o: &pktcore::fit::FitOptions) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("optimizer", o.optimizer.name())?;
    d.set_item("ptrf_structure", o.ptrf_structure.name())?;
    d.set_item("ptrf_secant", o.ptrf_secant)?;
    d.set_item("ptrf_tr_solver", o.ptrf_tr_solver.name())?;
    d.set_item("ftol", o.ftol)?;
    d.set_item("xtol", o.xtol)?;
    d.set_item("gtol", o.gtol)?;
    d.set_item("max_nfev", o.max_nfev)?;
    d.set_item("max_iter", o.max_iter)?;
    d.set_item("loss", o.loss.map_or("linear", LossKind::name))?;
    d.set_item("loss_scale", o.f_scale)?;
    d.set_item("method", o.sim.method.name())?;
    d.set_item("rtol", o.sim.rtol)?;
    d.set_item("atol", o.sim.atol)?;
    d.set_item("max_steps", o.sim.max_steps)?;
    d.set_item("newton_tol", o.sim.newton_tol)?;
    Ok(d)
}

#[pymethods]
impl PyProblem {
    /// A multistart least-squares fit from every row of `starts` (`(k, n_x)`, on the parameter scales), each start
    /// on one of `threads` threads (0: every core; at most one per start). Options as `FitOptions` (None: its
    /// default): `optimizer` (`ptrf`, `trf`, `blm`, `lbfgsb`, `tnc`), `ptrf_structure` (`auto`, `dense`,
    /// `forced`, `sparse`), `ptrf_tr_solver` (`exact`, the default, or `lsmr`), `ftol`, `xtol`, `gtol`, `max_nfev` (0: 100 per parameter), `max_iter`, and the simulation's
    /// `rtol`, `atol`, `method`, `max_steps`; `loss` (`linear`, the default, `soft_l1`, `huber`, `cauchy`, `arctan`,
    /// SciPy's definitions) with `loss_scale` (SciPy's `f_scale`, default 1) on the residuals of the measurements
    /// (`ptrf` only; `cost` and `data_cost` are then the loss's, `nll` stays the likelihood). Returns a dict: `starts` (per start: `start`, `x0`, `x`, `cost`,
    /// `data_cost`, `prior_cost`, `nll`, `termination`, `status`, `converged`, `iterations`, `residual_evals`,
    /// `jacobian_evals`, `failed_simulations`, `seconds`), `optima` (the distinct optima: `rank`, `cost`,
    /// `cost_gap`, `representative`, `starts`, `spread`, `same_cost_as`), `unconverged_starts`, `options`, `threads`
    /// and `wall_seconds`.
    #[pyo3(signature = (starts, *, threads=1, optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None,
                        max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None,
                        loss=None, loss_scale=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        &self,
        py: Python<'py>,
        starts: Real2,
        threads: usize,
        optimizer: Option<String>,
        ptrf_structure: Option<String>,
        ptrf_secant: Option<usize>,
        ptrf_tr_solver: Option<String>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_nfev: Option<u64>,
        max_iter: Option<u64>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
        loss: Option<String>,
        loss_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let starts = starts.0;
        let args = FitArgs {
            optimizer, ptrf_structure, ptrf_secant, ptrf_tr_solver, ftol, xtol, gtol, max_nfev, max_iter, loss, loss_scale, sim: SimArgs { rtol, atol, method, max_steps, newton_tol },
        };
        let o = args.options().map_err(py_err)?;
        let p = &self.problem;
        let t = std::time::Instant::now();
        let mf = py.detach(|| fit_multistart(p, &starts, &o, threads)).map_err(py_err)?;
        let wall = t.elapsed().as_secs_f64();
        let d = PyDict::new(py);
        let rows = PyList::empty(py);
        for (k, r) in mf.results.iter().enumerate() {
            rows.append(start_dict(py, k, r)?)?;
        }
        d.set_item("starts", rows)?;
        let optima = PyList::empty(py);
        for opt in &mf.optima.optima {
            let od = PyDict::new(py);
            od.set_item("rank", opt.rank)?;
            od.set_item("cost", opt.cost)?;
            od.set_item("cost_gap", opt.cost_gap)?;
            od.set_item("representative", opt.representative)?;
            od.set_item("starts", opt.members.clone())?;
            od.set_item("spread", opt.spread)?;
            od.set_item("same_cost_as", opt.same_cost_as)?;
            optima.append(od)?;
        }
        d.set_item("optima", optima)?;
        d.set_item("unconverged_starts", mf.optima.unconverged.clone())?;
        d.set_item("options", options_dict(py, &mf.options)?)?;
        d.set_item("threads", mf.threads)?;
        d.set_item("wall_seconds", wall)?;
        Ok(d)
    }

    /// One fit from x0 with the parameters `held` (indices into x) kept at their x0 values (a profile refit); the
    /// options as in `fit`. Returns the per-start dict of `fit` (`start` 0); `x` and `x0` are full vectors.
    #[pyo3(signature = (x0, *, held=Vec::new(), optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None,
                        max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None,
                        loss=None, loss_scale=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit_start<'py>(
        &self,
        py: Python<'py>,
        x0: Real1,
        held: Vec<usize>,
        optimizer: Option<String>,
        ptrf_structure: Option<String>,
        ptrf_secant: Option<usize>,
        ptrf_tr_solver: Option<String>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_nfev: Option<u64>,
        max_iter: Option<u64>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
        loss: Option<String>,
        loss_scale: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x0 = x0.0;
        let args = FitArgs {
            optimizer, ptrf_structure, ptrf_secant, ptrf_tr_solver, ftol, xtol, gtol, max_nfev, max_iter, loss, loss_scale, sim: SimArgs { rtol, atol, method, max_steps, newton_tol },
        };
        let o = args.options().map_err(py_err)?;
        let p = &self.problem;
        let r = py.detach(|| fit_one(p, &x0, &held, &o)).map_err(py_err)?;
        start_dict(py, 0, &r)
    }
}

fn sampling_of(name: &str) -> PyResult<Sampling> {
    Sampling::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = Sampling::ALL.iter().map(|s| s.name()).collect();
        py_err(CoreError::Input(format!("unknown sampling '{name}' (one of {})", names.join(", "))))
    })
}

#[pymethods]
impl PyProblem {
    /// `n` starts of a fit, `(n, n_x)` on the parameter scales, inside the bounds: rows for `fit`. `sampling`:
    /// `loguniform_lhs` (default), `loguniform`, `uniform`, `uniform_lhs` (sbmlsim's names and rules: the
    /// `loguniform` designs are log-uniform in every parameter with a logarithmic scale and uniform in the others) or
    /// `start` (the nominal x). Drawn from the core's own streams: the same seed gives the same bits, and not
    /// sbmlsim's points.
    #[pyo3(signature = (n, *, sampling="loguniform_lhs", seed=0))]
    fn start_values<'py>(&self, py: Python<'py>, n: usize, sampling: &str, seed: u64) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let s = sampling_of(sampling)?;
        let p = &self.problem;
        let rows = py.detach(|| start_values(p, n, s, seed)).map_err(py_err)?;
        matrix(py, n, p.n_x(), rows.into_iter().flatten().collect())
    }
}

/// The start design of `Problem.start_values` on given bounds and start values (linear values), `log[j]`: parameter
/// `j` has a logarithmic scale (the backend's `start_values`, whose values are in the model's units).
#[pyfunction]
#[pyo3(signature = (lower, upper, start, log, n, *, sampling="loguniform_lhs", seed=0))]
#[allow(clippy::too_many_arguments)]
fn start_design<'py>(
    py: Python<'py>,
    lower: Real1,
    upper: Real1,
    start: Real1,
    log: Vec<bool>,
    n: usize,
    sampling: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let s = sampling_of(sampling)?;
    let rows = design(&lower.0, &upper.0, &start.0, &log, n, s, seed).map_err(py_err)?;
    matrix(py, n, lower.0.len(), rows.into_iter().flatten().collect())
}

/// The methods above are part of `Problem`; the module gets `start_design`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(start_design, m)?)
}
