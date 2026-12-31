//! Fits of `Problem` and the start designs.

use crate::common::{check_x, optimizer_names, SimArgs};
use crate::control::{Control, PktFitEvent, PktFitEventKind};
use crate::problem::PktProblem;
use crate::value::{Args, Dict, Value};
use crate::{input, Failure};
#[cfg(test)]
use pktcore::fit::fit_start_held;
use pktcore::fit::{fit_start_with, fit_starts_with, FitEvent, FitHook, FitOptions, LossKind, Optimizer, PtrfStructure, PtrfTrSolver, StartResult};
use pktcore::optima::{distinct_optima, Optima, OptimaSettings};
use pktcore::problem::Problem;
use pktcore::starts::{design, start_values, Sampling};
use pktcore::CoreError;

/// Settings of a fit; `None` keeps [`FitOptions::default`] (ptrf, structure auto, ftol = xtol = gtol = 1e-8,
/// max_nfev 0 = 100 per free parameter, max_iter 100000).
#[derive(Debug, Clone, Default)]
pub struct FitArgs {
    /// `trf`, `ptrf`, `blm`, `lbfgsb`, `tnc` or `de` ([`Optimizer::from_name`])
    pub optimizer: Option<String>,
    /// `auto`, `dense`, `forced` or `sparse` ([`PtrfStructure::from_name`]; `ptrf` only)
    pub ptrf_structure: Option<String>,
    /// secant updates in a row between exact Jacobians (`ptrf` only; 0: none)
    pub ptrf_secant: Option<usize>,
    /// geodesic acceleration of the trust-region steps (`ptrf` only; default off)
    pub ptrf_geodesic: Option<bool>,
    /// hierarchical optimisation: ids of the scaling, offset and noise parameters solved in closed form (`ptrf`
    /// only; absent or empty: off)
    pub inner: Option<Vec<String>>,
    /// `lbfgsb` / `tnc`: their gradient by an adjoint, `discrete`, `interpolated` or `backsolve` (absent: forward)
    pub adjoint: Option<String>,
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
    /// `de` only: the seed of the fit ([`pktcore::fit::de::DeOptions::seed`])
    pub de_seed: Option<u64>,
    /// `de` only: the run of the first start (start `k` is run `de_run + k`)
    pub de_run: Option<u64>,
    /// `de` only: members per estimated parameter (5)
    pub de_popsize: Option<usize>,
    /// `de` only: recombination probability (0.7)
    pub de_cr: Option<f64>,
    /// `de` only: `[min, max]` of the mutation scale's dither (0.5, 1)
    pub de_dither: Option<Vec<f64>>,
    /// `de` only: relative tolerance of the stopping rule (0.01)
    pub de_tol: Option<f64>,
    /// `de` only: absolute tolerance of the stopping rule (0)
    pub de_atol: Option<f64>,
    /// `de` only: cap on the generations (1000)
    pub de_max_generations: Option<u64>,
    /// `de` only: polish the best member with ptrf (true)
    pub de_polish: Option<bool>,
    pub de_lanes: Option<usize>,
    /// `de` only: `DeOptions::threads` (0: the multistart's spare threads)
    pub de_threads: Option<usize>,
    /// `ess` only: seed, run, diverse-set and reference-set sizes, iterations, local-search spacing, stuck
    /// iterations and distinct distance (`pkt_fit::ess::EssOptions`; absent: its defaults)
    pub ess_seed: Option<u64>,
    /// `ess` only: the run of the first start
    pub ess_run: Option<u64>,
    /// `ess` only: diverse-set size (0: 10 n)
    pub ess_diverse: Option<usize>,
    /// `ess` only: reference-set size (0: 10)
    pub ess_refset: Option<usize>,
    /// `ess` only: cap on the iterations
    pub ess_max_iterations: Option<u64>,
    /// `ess` only: iterations at least between two local searches
    pub ess_local_every: Option<u64>,
    /// `ess` only: iterations without improvement before a member is replaced
    pub ess_stuck: Option<u64>,
    /// `ess` only: unit-cube distance below which a local solution is a member already there
    pub ess_distinct: Option<f64>,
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
        if let Some(b) = self.ptrf_geodesic {
            o.ptrf_geodesic = b;
        }
        if let Some(v) = &self.inner {
            o.inner = v.clone();
        }
        if let Some(name) = &self.adjoint {
            use pktcore::adjoint::{Adjoint, Checkpoint};
            o.adjoint = Some(match name.as_str() {
                "discrete" => Adjoint::Discrete(Checkpoint::All),
                "interpolated" => Adjoint::Interpolated,
                "backsolve" => Adjoint::Backsolve,
                other => return Err(CoreError::Input(format!("adjoint must be 'discrete', 'interpolated' or 'backsolve', got '{other}'"))),
            });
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
        let de_given = self.de_seed.is_some() || self.de_run.is_some() || self.de_popsize.is_some() || self.de_cr.is_some()
            || self.de_dither.is_some() || self.de_tol.is_some() || self.de_atol.is_some() || self.de_max_generations.is_some()
            || self.de_polish.is_some()
            || self.de_lanes.is_some() || self.de_threads.is_some();
        if de_given && o.optimizer != Optimizer::De {
            return Err(CoreError::Input("the de_ settings need optimizer de".into()));
        }
        let d = &mut o.de;
        d.seed = self.de_seed.unwrap_or(d.seed);
        d.run = self.de_run.unwrap_or(d.run);
        d.popsize = self.de_popsize.unwrap_or(d.popsize);
        d.cr = self.de_cr.unwrap_or(d.cr);
        d.tol = self.de_tol.unwrap_or(d.tol);
        d.atol = self.de_atol.unwrap_or(d.atol);
        d.max_generations = self.de_max_generations.unwrap_or(d.max_generations);
        d.polish = self.de_polish.unwrap_or(d.polish);
        d.lanes = self.de_lanes.unwrap_or(d.lanes);
        d.threads = self.de_threads.unwrap_or(d.threads);
        if let Some(v) = &self.de_dither {
            let &[a, b] = v.as_slice() else {
                return Err(CoreError::Input(format!("de_dither must be [min, max], got {} values", v.len())));
            };
            d.dither = (a, b);
        }
        if !(d.cr >= 0.0 && d.cr <= 1.0) {
            return Err(CoreError::Input(format!("de_cr must be in [0, 1], got {}", d.cr)));
        }
        if !(d.dither.0 > 0.0 && d.dither.1.is_finite() && d.dither.0 < d.dither.1) {
            return Err(CoreError::Input(format!("de_dither must be 0 < min < max, got {:?}", d.dither)));
        }
        if !(d.tol >= 0.0 && d.atol >= 0.0) || d.popsize == 0 {
            return Err(CoreError::Input("de_tol and de_atol must be >= 0, de_popsize >= 1".into()));
        }
        let ess_given = self.ess_seed.is_some() || self.ess_run.is_some() || self.ess_diverse.is_some()
            || self.ess_refset.is_some() || self.ess_max_iterations.is_some() || self.ess_local_every.is_some()
            || self.ess_stuck.is_some() || self.ess_distinct.is_some();
        if ess_given && o.optimizer != Optimizer::Ess {
            return Err(CoreError::Input("the ess_ settings need optimizer ess".into()));
        }
        let e = &mut o.ess;
        e.seed = self.ess_seed.unwrap_or(e.seed);
        e.run = self.ess_run.unwrap_or(e.run);
        e.diverse = self.ess_diverse.unwrap_or(e.diverse);
        e.refset = self.ess_refset.unwrap_or(e.refset);
        e.max_iterations = self.ess_max_iterations.unwrap_or(e.max_iterations);
        e.local_every = self.ess_local_every.unwrap_or(e.local_every);
        e.stuck = self.ess_stuck.unwrap_or(e.stuck);
        e.distinct = self.ess_distinct.unwrap_or(e.distinct);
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

#[cfg(test)]
/// Fits from every start ([`fit_starts_with`]; each fit on one thread, `threads` at a time).
pub fn fit_multistart(p: &Problem, starts: &[Vec<f64>], o: &FitOptions, threads: usize) -> Result<MultiFit, CoreError> {
    Ok(multistart(p, starts, o, threads, &())?.expect("a fit without callbacks is not cancelled"))
}

/// [`fit_multistart`] with callbacks: None when cancelled.
fn multistart(
    p: &Problem,
    starts: &[Vec<f64>],
    o: &FitOptions,
    threads: usize,
    hook: &dyn FitHook,
) -> Result<Option<MultiFit>, CoreError> {
    if starts.is_empty() {
        return Err(CoreError::Input("no starts".into()));
    }
    for (k, s) in starts.iter().enumerate() {
        check_x(p, s, &format!("start {k}"))?;
    }
    let asked = thread_count(threads, usize::MAX);
    let threads = thread_count(threads, starts.len());
    let Some(results) = fit_starts_with(p, starts, o, asked, hook) else {
        return Ok(None);
    };
    let optima = distinct_optima(p, &results, &OptimaSettings::default())?;
    Ok(Some(MultiFit { results, optima, options: o.clone(), threads }))
}

#[cfg(test)]
/// One fit from x0 with the parameters `held` (indices into x) kept at their x0 values ([`fit_start_held`]; a
/// profile refit). Errors: x0 of the wrong length or not finite, a held index outside x or given twice.
pub fn fit_one(p: &Problem, x0: &[f64], held: &[usize], o: &FitOptions) -> Result<StartResult, CoreError> {
    check_one(p, x0, held)?;
    Ok(fit_start_held(p, x0, held, o))
}

fn check_one(p: &Problem, x0: &[f64], held: &[usize]) -> Result<(), CoreError> {
    check_x(p, x0, "x0")?;
    if let Some(&i) = held.iter().find(|&&i| i >= p.n_x()) {
        return Err(CoreError::Input(format!("held index {i} is outside x (n = {})", p.n_x())));
    }
    let mut seen = held.to_vec();
    seen.sort_unstable();
    if seen.windows(2).any(|w| w[0] == w[1]) {
        return Err(CoreError::Input("a held index is given twice".into()));
    }
    Ok(())
}

impl FitArgs {
    /// The arguments of `fit`, `fit_start` and `profile`.
    pub(crate) fn of(a: &Args) -> Result<FitArgs, Failure> {
        let max_nfev = a.opt_u64("max_nfev")?;
        Ok(FitArgs {
            optimizer: a.opt_str("optimizer")?,
            ptrf_structure: a.opt_str("ptrf_structure")?,
            ptrf_secant: a.opt_usize("ptrf_secant")?,
            ptrf_geodesic: a.opt_bool("ptrf_geodesic")?,
            inner: a.opt_strs("inner")?,
            adjoint: a.opt_str("adjoint")?,
            ptrf_tr_solver: a.opt_str("ptrf_tr_solver")?,
            ftol: a.opt_f64("ftol")?,
            xtol: a.opt_f64("xtol")?,
            gtol: a.opt_f64("gtol")?,
            max_nfev,
            max_iter: a.opt_u64("max_iter")?,
            max_seconds: a.opt_f64("max_seconds")?,
            de_seed: a.opt_u64("de_seed")?,
            de_run: a.opt_u64("de_run")?,
            de_popsize: a.opt_usize("de_popsize")?,
            de_cr: a.opt_f64("de_cr")?,
            de_dither: a.opt_vec("de_dither")?,
            de_tol: a.opt_f64("de_tol")?,
            de_atol: a.opt_f64("de_atol")?,
            de_max_generations: a.opt_u64("de_max_generations")?,
            de_polish: a.opt_bool("de_polish")?,
            de_lanes: a.opt_usize("de_lanes")?,
            de_threads: a.opt_usize("de_threads")?,
            ess_seed: a.opt_u64("ess_seed")?,
            ess_run: a.opt_u64("ess_run")?,
            ess_diverse: a.opt_usize("ess_diverse")?,
            ess_refset: a.opt_usize("ess_refset")?,
            ess_max_iterations: a.opt_u64("ess_max_iterations")?,
            ess_local_every: a.opt_u64("ess_local_every")?,
            ess_stuck: a.opt_u64("ess_stuck")?,
            ess_distinct: a.opt_f64("ess_distinct")?,
            // `profile` has no loss arguments: absent, so None
            loss: a.opt_str("loss")?,
            loss_scale: a.opt_f64("loss_scale")?,
            sim: SimArgs::of(a)?,
        })
    }
}

/// The C callbacks of a fit.
struct Hook<'a>(&'a Control);

impl FitHook for Hook<'_> {
    fn cancelled(&self) -> bool {
        !self.0.go_on()
    }

    fn event(&self, event: FitEvent<'_>) -> bool {
        let e = match event {
            FitEvent::Begun { index, done, total } => PktFitEvent {
                kind: PktFitEventKind::PKT_FIT_START_BEGUN,
                index,
                done,
                total,
                cost: f64::NAN,
                status: std::ptr::null(),
                converged: false,
                residual_evals: 0,
                jacobian_evals: 0,
            },
            FitEvent::Done { index, done, total, result: r } => PktFitEvent {
                kind: PktFitEventKind::PKT_FIT_START_DONE,
                index,
                done,
                total,
                cost: r.cost,
                status: status_name(r.status).as_ptr(),
                converged: r.converged,
                residual_evals: r.residual_evals,
                jacobian_evals: r.jacobian_evals,
            },
        };
        self.0.fit_event(&e)
    }
}

/// A [`StartResult::status`] as a C string.
fn status_name(status: &str) -> &'static std::ffi::CStr {
    match status {
        "converged" => c"converged",
        "xtol" => c"xtol",
        "limit" => c"limit",
        "max_time" => c"max_time",
        "stalled" => c"stalled",
        _ => c"failed",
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
    d.set("ptrf_geodesic", Value::Bool(o.ptrf_geodesic));
    // only when set, so that the options of a fit without one are as before
    if !o.inner.is_empty() {
        d.set("inner", Value::strs(&o.inner));
    }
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
    if o.optimizer == Optimizer::De {
        d.set("de_seed", Value::UInt(o.de.seed));
        d.set("de_run", Value::UInt(o.de.run));
        d.set("de_popsize", Value::uint(o.de.popsize));
        d.set("de_cr", Value::float(o.de.cr));
        d.set("de_dither", Value::vec_f64(vec![o.de.dither.0, o.de.dither.1]));
        d.set("de_tol", Value::float(o.de.tol));
        d.set("de_atol", Value::float(o.de.atol));
        d.set("de_max_generations", Value::UInt(o.de.max_generations));
        d.set("de_polish", Value::Bool(o.de.polish));
        d.set("de_lanes", Value::uint(o.de.lanes));
        d.set("de_threads", Value::uint(o.de.threads));
    }
    if o.optimizer == Optimizer::Ess {
        d.set("ess_seed", Value::UInt(o.ess.seed));
        d.set("ess_run", Value::UInt(o.ess.run));
        d.set("ess_diverse", Value::uint(o.ess.diverse));
        d.set("ess_refset", Value::uint(o.ess.refset));
        d.set("ess_max_iterations", Value::UInt(o.ess.max_iterations));
        d.set("ess_local_every", Value::UInt(o.ess.local_every));
        d.set("ess_stuck", Value::UInt(o.ess.stuck));
        d.set("ess_distinct", Value::float(o.ess.distinct));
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

pub(crate) fn fit(h: &PktProblem, a: &Args, control: &Control) -> Result<Value, Failure> {
    let starts = a.rows("starts")?;
    let args = FitArgs::of(a)?;
    let threads = a.usize("threads")?;
    let o = args.options()?;
    let p = &h.problem;
    let t = std::time::Instant::now();
    let mf = multistart(p, &starts, &o, threads, &Hook(control))?;
    control.raised()?;
    let mf = mf.ok_or_else(|| control.failure())?;
    let wall = t.elapsed().as_secs_f64();
    let mut d = Dict::new();
    d.set("starts", Value::List(mf.results.iter().enumerate().map(|(k, r)| start_dict(k, r)).collect()));
    // one value of the problem (`Problem::cost_constant`), read at the first start with a cost; NaN without one
    let constant = mf.results.iter().filter(|r| r.cost.is_finite()).find_map(|r| p.evaluate(&r.x, &o.sim).ok());
    d.set("cost_constant", Value::float(constant.map_or(f64::NAN, |e| p.cost_constant(&e))));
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

pub(crate) fn fit_start(h: &PktProblem, a: &Args, control: &Control) -> Result<Value, Failure> {
    let x0 = a.vec("x0")?;
    let held = a.usizes("held")?;
    let o = FitArgs::of(a)?.options()?;
    check_one(&h.problem, &x0, &held)?;
    let r = fit_start_with(&h.problem, &x0, &held, &o, &Hook(control));
    control.raised()?;
    let r = r.ok_or_else(|| control.failure())?;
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
