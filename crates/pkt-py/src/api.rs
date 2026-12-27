//! What the bindings do, in plain Rust (no Python types), so that `cargo test` in `crates/pkt-py` checks it without an
//! interpreter: options from the keyword arguments, input checks, simulations per experiment, fits.
//!
//! Every call here is a call of the core's public API ([`pktcore::problem::Problem`], [`pktcore::fit`],
//! [`pktcore::optima`], [`pktcore::laplace`]) with the options the caller gave; nothing is recomputed, so the bindings
//! give the bits the Rust API (and the CLI, `pktcore eval | fit`) gives for the same options.

use pktcore::fit::{fit_start_held, fit_starts, FitOptions, Optimizer, PtrfStructure, PtrfTrSolver, StartResult};
use pktcore::optima::{distinct_optima, Optima, OptimaSettings};
use pktcore::problem::{Problem, Scale};
use pktcore::rk::Method;
use pktcore::{CoreError, SimOptions};

/// Simulation settings of an evaluation; `None` keeps the fit default (`FitOptions::default().sim`: KenCarp5,
/// rtol 1e-8, atol 1e-10, Newton tolerance 1e-3, the other [`SimOptions`] defaults), so that an evaluation and a fit
/// with the same arguments simulate alike.
#[derive(Debug, Clone, Default)]
pub struct SimArgs {
    /// relative tolerance
    pub rtol: Option<f64>,
    /// absolute tolerance
    pub atol: Option<f64>,
    /// integration method by name ([`Method::from_name`])
    pub method: Option<String>,
    /// step attempts before a run fails
    pub max_steps: Option<usize>,
    /// the implicit stages' Newton tolerance (`SimOptions::newton_tol`)
    pub newton_tol: Option<f64>,
}

/// The names [`Method::from_name`] reads, as [`Method::name`] gives them.
pub fn method_names() -> Vec<&'static str> {
    Method::ALL.iter().map(|m| m.name()).collect()
}

/// The names of the fit optimizers ([`Optimizer::name`]).
pub fn optimizer_names() -> Vec<&'static str> {
    Optimizer::ALL.iter().map(|o| o.name()).collect()
}

impl SimArgs {
    /// The [`SimOptions`] of these settings. Errors: an unknown method name ([`CoreError::Input`]). Tolerances are
    /// checked by the solver when it runs.
    pub fn options(&self) -> Result<SimOptions, CoreError> {
        let mut o = FitOptions::default().sim;
        if let Some(v) = self.rtol {
            o.rtol = v;
        }
        if let Some(v) = self.atol {
            o.atol = v;
        }
        if let Some(m) = &self.method {
            o.method = Method::from_name(m).ok_or_else(|| {
                CoreError::Input(format!("unknown integration method '{m}' (one of {})", method_names().join(", ")))
            })?;
        }
        if let Some(n) = self.max_steps {
            o.max_steps = n;
        }
        if let Some(v) = self.newton_tol {
            if v.is_nan() || v <= 0.0 {
                return Err(CoreError::Input(format!("newton_tol must be > 0, got {v}")));
            }
            o.newton_tol = v;
        }
        Ok(o)
    }
}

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
    /// residual evaluations; 0: 100 per free parameter
    pub max_nfev: Option<u64>,
    /// optimizer iterations
    pub max_iter: Option<u64>,
    /// the simulations of every evaluation
    pub sim: SimArgs,
}

impl FitArgs {
    /// The [`FitOptions`] of these settings. Errors: an unknown optimizer or structure name, a tolerance that is
    /// negative or NaN ([`CoreError::Input`]).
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
        Ok(o)
    }
}

/// x must have one finite value per estimated parameter.
pub fn check_x(p: &Problem, x: &[f64], what: &str) -> Result<(), CoreError> {
    if x.len() != p.n_x() {
        return Err(CoreError::Input(format!("{what} has {} values, the problem estimates {}", x.len(), p.n_x())));
    }
    if let Some(k) = x.iter().position(|v| !v.is_finite()) {
        return Err(CoreError::Input(format!("{what}[{k}] = {} is not finite", x[k])));
    }
    Ok(())
}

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
