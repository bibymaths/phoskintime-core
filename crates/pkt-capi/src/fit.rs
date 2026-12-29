//! Fits of `Problem` and the start designs.

use crate::common::{check_x, optimizer_names, SimArgs};
use crate::problem::PktProblem;
use crate::value::{Args, Dict, Value};
use crate::{input, Failure};
use pktcore::fit::{fit_start_held, fit_starts, FitOptions, LossKind, Optimizer, PtrfStructure, PtrfTrSolver, StartResult};
use pktcore::optima::{distinct_optima, Optima, OptimaSettings};
use pktcore::problem::Problem;
use pktcore::starts::{design, start_values, Sampling};
use pktcore::CoreError;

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
    /// wall-clock seconds of each start (sbmlsim's `timeout`; [`FitOptions::max_seconds`])
    pub max_seconds: Option<f64>,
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
        if let Some(v) = self.max_seconds {
            if v.is_nan() || v < 0.0 {
                return Err(CoreError::Input(format!("max_seconds must be >= 0, got {v}")));
            }
            o.max_seconds = Some(v);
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

impl FitArgs {
    /// The arguments of `fit`, `fit_start` and `profile`.
    pub(crate) fn of(a: &Args) -> Result<FitArgs, Failure> {
        let max_nfev = a.opt_u64("max_nfev")?;
        Ok(FitArgs {
            optimizer: a.opt_str("optimizer")?,
            ptrf_structure: a.opt_str("ptrf_structure")?,
            ptrf_secant: a.opt_usize("ptrf_secant")?,
            ptrf_tr_solver: a.opt_str("ptrf_tr_solver")?,
            ftol: a.opt_f64("ftol")?,
            xtol: a.opt_f64("xtol")?,
            gtol: a.opt_f64("gtol")?,
            max_nfev,
            max_iter: a.opt_u64("max_iter")?,
            max_seconds: a.opt_f64("max_seconds")?,
            // `profile` has no loss arguments: absent, so None
            loss: a.opt_str("loss")?,
            loss_scale: a.opt_f64("loss_scale")?,
            sim: SimArgs::of(a)?,
        })
    }
}

fn start_dict(k: usize, r: &StartResult) -> Value {
    let mut d = Dict::new();
    d.set("start", Value::uint(k));
    d.set("x0", Value::vec_f64(r.x0.clone()));
    d.set("x", Value::vec_f64(r.x.clone()));
    d.set("cost", Value::float(r.cost));
    d.set("data_cost", Value::float(r.data_cost));
    d.set("prior_cost", Value::float(r.prior_cost));
    d.set("nll", Value::float(r.nll));
    d.set("termination", Value::str(r.termination.clone()));
    d.set("status", Value::str(r.status));
    d.set("converged", Value::Bool(r.converged));
    d.set("iterations", Value::UInt(r.iterations));
    d.set("residual_evals", Value::UInt(r.residual_evals));
    d.set("jacobian_evals", Value::UInt(r.jacobian_evals));
    d.set("failed_simulations", Value::UInt(r.failed_simulations));
    d.set("seconds", Value::float(r.seconds));
    d.value()
}

pub(crate) fn options_dict(o: &FitOptions) -> Value {
    let mut d = Dict::new();
    d.set("optimizer", Value::str(o.optimizer.name()));
    d.set("ptrf_structure", Value::str(o.ptrf_structure.name()));
    d.set("ptrf_secant", Value::uint(o.ptrf_secant));
    d.set("ptrf_tr_solver", Value::str(o.ptrf_tr_solver.name()));
    d.set("ftol", Value::float(o.ftol));
    d.set("xtol", Value::float(o.xtol));
    d.set("gtol", Value::float(o.gtol));
    d.set("max_nfev", Value::UInt(o.max_nfev));
    d.set("max_iter", Value::UInt(o.max_iter));
    // only when set, so that the options of a fit without one are as before
    if let Some(v) = o.max_seconds {
        d.set("max_seconds", Value::float(v));
    }
    d.set("loss", Value::str(o.loss.map_or("linear", LossKind::name)));
    d.set("loss_scale", Value::float(o.f_scale));
    d.set("method", Value::str(o.sim.method.name()));
    d.set("rtol", Value::float(o.sim.rtol));
    d.set("atol", Value::float(o.sim.atol));
    d.set("max_steps", Value::uint(o.sim.max_steps));
    d.set("newton_tol", Value::float(o.sim.newton_tol));
    d.value()
}

pub(crate) fn fit(h: &PktProblem, a: &Args) -> Result<Value, Failure> {
    let starts = a.rows("starts")?;
    let args = FitArgs::of(a)?;
    let threads = a.usize("threads")?;
    let o = args.options()?;
    let p = &h.problem;
    let t = std::time::Instant::now();
    let mf = fit_multistart(p, &starts, &o, threads)?;
    let wall = t.elapsed().as_secs_f64();
    let mut d = Dict::new();
    d.set("starts", Value::List(mf.results.iter().enumerate().map(|(k, r)| start_dict(k, r)).collect()));
    let optima = mf.optima.optima.iter().map(|opt| {
        let mut od = Dict::new();
        od.set("rank", Value::uint(opt.rank));
        od.set("cost", Value::float(opt.cost));
        od.set("cost_gap", Value::float(opt.cost_gap));
        od.set("representative", Value::uint(opt.representative));
        od.set("starts", Value::uints(&opt.members));
        od.set("spread", Value::float(opt.spread));
        od.set("same_cost_as", Value::opt(opt.same_cost_as, Value::uint));
        od.value()
    });
    d.set("optima", Value::List(optima.collect()));
    d.set("unconverged_starts", Value::uints(&mf.optima.unconverged));
    d.set("options", options_dict(&mf.options));
    d.set("threads", Value::uint(mf.threads));
    d.set("wall_seconds", Value::float(wall));
    Ok(d.value())
}

pub(crate) fn fit_start(h: &PktProblem, a: &Args) -> Result<Value, Failure> {
    let x0 = a.vec("x0")?;
    let held = a.usizes("held")?;
    let o = FitArgs::of(a)?.options()?;
    let r = fit_one(&h.problem, &x0, &held, &o)?;
    Ok(start_dict(0, &r))
}

fn sampling_of(name: &str) -> Result<Sampling, Failure> {
    Sampling::from_name(name).ok_or_else(|| {
        let names: Vec<&str> = Sampling::ALL.iter().map(|s| s.name()).collect();
        input(format!("unknown sampling '{name}' (one of {})", names.join(", ")))
    })
}

pub(crate) fn start_values_of(h: &PktProblem, a: &Args) -> Result<Value, Failure> {
    let s = sampling_of(a.str("sampling")?)?;
    let (n, seed) = (a.usize("n")?, a.u64("seed")?);
    let p = &h.problem;
    let rows = start_values(p, n, s, seed)?;
    Value::matrix(n, p.n_x(), rows.into_iter().flatten().collect())
}

/// The module function `start_design`.
pub(crate) fn start_design(a: &Args) -> Result<Value, Failure> {
    let s = sampling_of(a.str("sampling")?)?;
    let (lower, upper, start) = (a.vec("lower")?, a.vec("upper")?, a.vec("start")?);
    let log = a.list("log")?.iter().map(|v| matches!(v, Value::Bool(true))).collect::<Vec<_>>();
    let (n, seed) = (a.usize("n")?, a.u64("seed")?);
    let rows = design(&lower, &upper, &start, &log, n, s, seed)?;
    Value::matrix(n, lower.len(), rows.into_iter().flatten().collect())
}
