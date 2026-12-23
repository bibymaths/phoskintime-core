//! Least-squares fits of a [`Problem`] with basin's trust-region-reflective solver (Coleman–Li, SciPy's dense
//! TRF variant; owner decision 2026-12-23: the optimizer is basin's). Residuals and the Jacobian are the core's:
//! the Jacobian from forward sensitivities with W directions on the lanes per sweep.
//!
//! Tolerances map to SciPy's `least_squares` (as sbmlsim passes them): `gtol` the scaled-gradient test,
//! `ftol` the relative cost change, `xtol` the relative step; `max_nfev` the residual evaluations.
//! A failed simulation gives non-finite residuals (the trial is rejected and the radius shrinks).
//!
//! Status (`StartResult::status`): `converged` (a basin convergence test passed); `xtol` (basin stopped because a
//! contracted trial changes no parameter in floating point: SciPy's `xtol` test `‖dx‖ < xtol (xtol + ‖x‖)`, which
//! SciPy applies to trial steps, holds for such a step at any xtol >= 1e-15, so SciPy reports success there; basin
//! applies its step test to accepted iterates only and calls it a stall); `limit` (evaluation or iteration
//! budget); `failed` (anything else). `success` = converged or xtol, as SciPy's statuses 1-4.
//!
//! Other basin optimizers on the same bounded problem ([`Optimizer`], for benchmarks): bounded Levenberg–Marquardt
//! (residuals and Jacobian; `gtol` its scaled-gradient test), and L-BFGS-B and TNC on the cost ½Σr² with gradient
//! Jᵀr from the same Jacobian (`gtol` the projected-gradient test, `ftol` L-BFGS-B's relative cost reduction).
//! The budget `max_nfev` counts residual (or cost) evaluations for all four. Their `Stalled` stops are `stalled`.

use crate::problem::Problem;
use crate::solver::SimOptions;
use basin::{
    BoundedLevenbergMarquardt, BoxBounds, Constrained, ConstraintSet, CostFunction, DenseMatrix, EvaluationKind,
    Executor, Gradient, Jacobian, Lbfgsb, Residual, Tnc, TrustRegionReflective,
};
use std::convert::Infallible;
use std::time::Instant;

/// The optimizer of a fit (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Optimizer {
    /// trust-region-reflective (SciPy's `least_squares(method="trf")`; the default)
    Trf,
    /// bounded Levenberg–Marquardt
    Blm,
    /// L-BFGS-B on ½Σr²
    Lbfgsb,
    /// truncated Newton (TNC) on ½Σr²
    Tnc,
}

impl Optimizer {
    pub const ALL: [Optimizer; 4] = [Optimizer::Trf, Optimizer::Blm, Optimizer::Lbfgsb, Optimizer::Tnc];
    pub fn name(self) -> &'static str {
        match self {
            Optimizer::Trf => "trf",
            Optimizer::Blm => "blm",
            Optimizer::Lbfgsb => "lbfgsb",
            Optimizer::Tnc => "tnc",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

#[derive(Debug, Clone)]
pub struct FitOptions {
    pub optimizer: Optimizer,
    pub sim: SimOptions,
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    /// residual evaluations; 0: 100 per estimated parameter (sbmlsim's rule)
    pub max_nfev: u64,
    pub max_iter: u64,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions { optimizer: Optimizer::Trf, sim: SimOptions::default(), ftol: 1e-8, xtol: 1e-8, gtol: 1e-8, max_nfev: 0, max_iter: 100_000 }
    }
}

#[derive(Debug, Clone)]
pub struct StartResult {
    pub x0: Vec<f64>,
    pub x: Vec<f64>,
    /// ½ Σ r² at x (data + prior)
    pub cost: f64,
    pub data_cost: f64,
    pub prior_cost: f64,
    pub nll: f64,
    pub termination: String,
    /// converged | xtol | limit | failed (see the module docs)
    pub status: &'static str,
    /// converged or xtol (SciPy's success)
    pub converged: bool,
    pub iterations: u64,
    pub residual_evals: u64,
    pub jacobian_evals: u64,
    pub failed_simulations: u64,
    pub seconds: f64,
}

struct Fit<'a> {
    p: &'a Problem,
    o: &'a SimOptions,
    failed: &'a std::cell::Cell<u64>,
}

impl Fit<'_> {
    fn nan(&self) -> Vec<f64> {
        self.failed.set(self.failed.get() + 1);
        vec![f64::NAN; self.p.n_residuals()]
    }
}

impl Residual for Fit<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = Infallible;
    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(match self.p.evaluate(x, self.o) {
            Ok(e) => e.residuals,
            Err(_) => self.nan(),
        })
    }
}

impl Jacobian for Fit<'_> {
    type Jacobian = DenseMatrix;
    fn jacobian(&self, x: &Vec<f64>) -> Result<DenseMatrix, Infallible> {
        Ok(self.residual_and_jacobian(x)?.1)
    }
    fn residual_and_jacobian(&self, x: &Vec<f64>) -> Result<(Vec<f64>, DenseMatrix), Infallible> {
        let n = self.p.n_x();
        let m = self.p.n_residuals();
        Ok(match self.p.jacobian::<16>(x, self.o) {
            Ok((e, j)) => (e.residuals, DenseMatrix::from_row_slice(m, n, &j)),
            Err(_) => (self.nan(), DenseMatrix::from_row_slice(m, n, &vec![f64::NAN; m * n])),
        })
    }
}

impl CostFunction for Fit<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(match self.p.evaluate(x, self.o) {
            Ok(e) => 0.5 * e.residuals.iter().map(|r| r * r).sum::<f64>(),
            Err(_) => {
                self.failed.set(self.failed.get() + 1);
                f64::NAN
            }
        })
    }
}

impl Gradient for Fit<'_> {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(self.cost_and_gradient(x)?.1)
    }
    fn cost_and_gradient(&self, x: &Vec<f64>) -> Result<(f64, Vec<f64>), Infallible> {
        let n = self.p.n_x();
        Ok(match self.p.jacobian::<16>(x, self.o) {
            Ok((e, j)) => {
                let r = &e.residuals;
                let mut g = vec![0.0; n];
                for (i, ri) in r.iter().enumerate() {
                    for k in 0..n {
                        g[k] += j[i * n + k] * ri;
                    }
                }
                (0.5 * r.iter().map(|v| v * v).sum::<f64>(), g)
            }
            Err(_) => {
                self.failed.set(self.failed.get() + 1);
                (f64::NAN, vec![f64::NAN; n])
            }
        })
    }
}

/// One least-squares fit from x0 (on the parameter scale, inside the bounds).
pub fn fit_start(p: &Problem, x0: &[f64], o: &FitOptions) -> StartResult {
    let t = Instant::now();
    let (lo, hi) = p.bounds();
    let max_nfev = if o.max_nfev > 0 { o.max_nfev } else { 100 * p.n_x() as u64 };
    let failed = std::cell::Cell::new(0u64);
    let fit = Fit { p, o: &o.sim, failed: &failed };
    let problem = Constrained::new(fit, ConstraintSet::new().with_bounds(BoxBounds::new(Some(lo), Some(hi))));
    // (x, termination, iterations, evaluations, gradient/Jacobian evaluations) or an error
    let res: Result<(Vec<f64>, basin::Termination<f64>, u64, u64, u64), String> = match o.optimizer {
        Optimizer::Trf => {
            let solver = TrustRegionReflective::new()
                .with_absolute_scaled_gradient_tolerance(o.gtol)
                .with_relative_iterate_change_tolerance::<Vec<f64>, f64>(o.xtol)
                .with_relative_cost_change_tolerance(o.ftol);
            Executor::from_start(problem, solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_evaluations(EvaluationKind::Residual, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.residual_evals, r.counts.jacobian_evals))
                .map_err(|e| format!("{e:?}"))
        }
        Optimizer::Blm => {
            let solver = BoundedLevenbergMarquardt::new().with_absolute_scaled_gradient_tolerance(o.gtol);
            Executor::from_start(problem, solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_evaluations(EvaluationKind::Residual, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.residual_evals, r.counts.jacobian_evals))
                .map_err(|e| format!("{e:?}"))
        }
        Optimizer::Lbfgsb => {
            let solver = Lbfgsb::new()
                .with_absolute_projected_gradient_tolerance(o.gtol)
                .with_relative_cost_reduction_tolerance(o.ftol);
            Executor::from_start(problem, solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_evaluations(EvaluationKind::Cost, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.cost_evals, r.counts.gradient_evals))
                .map_err(|e| format!("{e:?}"))
        }
        Optimizer::Tnc => {
            let solver = Tnc::new().with_absolute_projected_gradient_tolerance(o.gtol);
            Executor::from_start(problem, solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_evaluations(EvaluationKind::Cost, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.cost_evals, r.counts.gradient_evals))
                .map_err(|e| format!("{e:?}"))
        }
    };
    let secs = t.elapsed().as_secs_f64();
    match res {
        Ok((x, termination, iterations, nfev, njev)) => {
            let term = format!("{termination:?}");
            let status = match &termination {
                basin::Termination::Converged(_) => "converged",
                basin::Termination::Stalled(basin::Stall::Numerical { message, .. })
                    if o.optimizer == Optimizer::Trf && message.contains("changes no parameter") =>
                {
                    "xtol"
                }
                basin::Termination::Stalled(_) if o.optimizer != Optimizer::Trf => "stalled",
                basin::Termination::Limit(_) => "limit",
                _ => "failed",
            };
            let converged = status == "converged" || status == "xtol";
            let ev = p.evaluate(&x, &o.sim).ok();
            StartResult {
                x0: x0.to_vec(),
                cost: ev.as_ref().map(|e| e.cost()).unwrap_or(f64::NAN),
                data_cost: ev.as_ref().map(|e| e.data_cost).unwrap_or(f64::NAN),
                prior_cost: ev.as_ref().map(|e| e.prior_cost).unwrap_or(f64::NAN),
                nll: ev.as_ref().map(|e| e.nll).unwrap_or(f64::NAN),
                x,
                termination: term,
                status,
                converged,
                iterations,
                residual_evals: nfev,
                jacobian_evals: njev,
                failed_simulations: failed.get(),
                seconds: secs,
            }
        }
        Err(e) => StartResult {
            x0: x0.to_vec(),
            x: x0.to_vec(),
            cost: f64::NAN,
            data_cost: f64::NAN,
            prior_cost: f64::NAN,
            nll: f64::NAN,
            termination: format!("error: {e:?}"),
            status: "failed",
            converged: false,
            iterations: 0,
            residual_evals: 0,
            jacobian_evals: 0,
            failed_simulations: failed.get(),
            seconds: secs,
        },
    }
}

/// Fits from every start on `threads` threads (each fit runs on one thread; the lanes carry its Jacobian).
pub fn fit_starts(p: &Problem, starts: &[Vec<f64>], o: &FitOptions, threads: usize) -> Vec<StartResult> {
    let threads = threads.max(1).min(starts.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out: std::sync::Mutex<Vec<Option<StartResult>>> = std::sync::Mutex::new(vec![None; starts.len()]);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= starts.len() {
                    break;
                }
                let r = fit_start(p, &starts[k], o);
                out.lock().unwrap()[k] = Some(r);
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|r| r.unwrap()).collect()
}
