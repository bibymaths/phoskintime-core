//! Least-squares fits of a [`Problem`] with a trust-region-reflective solver (the algorithm of SciPy's dense
//! `least_squares(method="trf")`): by default phoskintime-core's own, `ptrf` (crate `pkt-trf`; owner decision
//! 2026-12-25, for its speed), or basin's (`trf`; the default before, owner decision 2026-12-23), or another of
//! basin's optimizers ([`FitOptions::optimizer`]). Residuals and the Jacobian are the core's:
//! the Jacobian from forward sensitivities with W directions on the lanes per sweep. basin's TRF sees the problem with
//! faer vectors and matrices (basin's `faer` backend), so that it factors its trust-region model with faer's thin
//! SVD; the other optimizers see `Vec` and basin's dense matrix. The Jacobian at an accepted point starts from the
//! forward runs its residual evaluation recorded.
//!
//! Tolerances map to SciPy's `least_squares` (as sbmlsim passes them): `gtol` the scaled-gradient test,
//! `ftol` the relative cost change, `xtol` the relative step; `max_nfev` the residual evaluations.
//! The defaults (1e-8, 100 per parameter) are SciPy's, which sbmlsim 0.84.0 (MIT) `sbmlsim/fit/optimization.py`
//! uses too (`LEAST_SQUARES_TOLERANCE`, `OptimizationProblem.optimizer_metadata`); no code taken.
//! A failed simulation gives non-finite residuals (the trial is rejected and the radius shrinks).
//!
//! Status (`StartResult::status`): `converged` (a basin convergence test passed); `xtol` (basin stopped because a
//! contracted trial changes no parameter in floating point: SciPy's `xtol` test `‖dx‖ < xtol (xtol + ‖x‖)`, which
//! SciPy applies to trial steps, holds for such a step at any xtol >= 1e-15, so SciPy reports success there; basin
//! applies its step test to accepted iterates only and calls it a stall); `limit` (evaluation or iteration
//! budget); `max_time` ([`FitOptions::max_seconds`] used up, sbmlsim's `MaxTime`); `failed` (anything else, and every start whose final point cannot be evaluated or has a non-finite
//! cost, whatever the optimizer reported: BLM ended a start whose first simulation fails as converged, G5).
//! `success` = converged or xtol, as SciPy's statuses 1-4. basin reaches the
//! same condition on a second path: a trial model whose step, rounded to the coordinates, is zero
//! (`invalid_trial_model`, then no step published); read from the TRF diagnostics, that is `xtol` too.
//!
//! `ptrf` ([`Optimizer::Ptrf`], the default): phoskintime-core's own port of the same SciPy algorithm (crate
//! `pkt-trf`: a staircase QR of the augmented Jacobian, then the SVD of the small triangle; AVX2 kernels). Same
//! problem, tolerances, budget and forward-run reuse; a failed simulation is a failed evaluation (non-finite residuals
//! for SciPy). Its statuses: SciPy's 1 (gtol), 2 (ftol), 4 (ftol and xtol) are `converged`, 3 (xtol) is `xtol`, 0
//! (evaluation budget) and the iteration cap are `limit`, a failed Jacobian or factorisation is `failed`. Its G3:
//! 7 of 8 data sets, basin's TRF 8 of 8 (`GATES.md`); the owner chose it as the default with that result.
//! [`FitOptions::ptrf_structure`] chooses its factorisation of the trust-region model: `auto` (default) factors
//! from 256 parameters with the sparse QR below (owner 2026-12-27), else a block-angular Jacobian (per-protein blocks of local parameters plus a few shared ones) on its structure, with the
//! same subproblem solutions up to rounding, and the dense QR + SVD otherwise; `dense` always the latter; `sparse`
//! faer's sparse QR of the whole scaled Jacobian (SciPy's subproblem on its `R`, up to rounding; for large sparse
//! problems). Its termination string ends with the counts of the factorisations (sparse ones when any).
//!
//! Other basin optimizers on the same bounded problem ([`Optimizer`], for benchmarks): bounded Levenberg–Marquardt
//! (residuals and Jacobian; `gtol` its scaled-gradient test), and L-BFGS-B and TNC on the cost ½Σr² with gradient
//! Jᵀr from the same Jacobian (`gtol` the projected-gradient test, `ftol` L-BFGS-B's relative cost reduction).
//! The budget `max_nfev` counts residual (or cost) evaluations for all four. Their `Stalled` stops are `stalled`.
//!
//! `de` ([`Optimizer::De`], opt-in) is the global fit, sbmlsim-core's differential evolution on basin's `De` with a
//! `ptrf` polish ([`crate::de`]); its `max_nfev` is the polish's budget.

use pkt_problem::problem::Problem;
use pkt_sim::solver::SimOptions;
use crate::de::{population_converged, DeOptions};
use basin::core::parallel::CostBatch;
use pkt_sim::solver::StepControl;
use basin::{
    ApplicationStop, BoundedLevenbergMarquardt, BoxBounds, Constrained, ConstraintDescription, ConstraintSet, Constraints,
    CostFunction, De, DeCrossover, DeMutation, DenseMatrix, EvaluationKind, Executor, Gradient, Jacobian, Lbfgsb,
    PopulationProgress, Residual, Tnc, TrustRegionReflective,
};
use std::convert::Infallible;
// std::time::Instant panics on wasm32-unknown-unknown; web-time is std's Instant natively and performance.now()
// in a browser (basin already depends on it).
use web_time::Instant;

pub use pkt_trf::Structure as PtrfStructure;
pub use pkt_trf::TrSolver as PtrfTrSolver;
pub use pkt_trf::{Loss, LossKind};

/// The optimizer of a fit (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Optimizer {
    /// basin's trust-region-reflective (SciPy's `least_squares(method="trf")`)
    Trf,
    /// phoskintime-core's port of SciPy's TRF (crate `pkt-trf`; the default)
    Ptrf,
    /// bounded Levenberg–Marquardt
    Blm,
    /// L-BFGS-B on ½Σr²
    Lbfgsb,
    /// truncated Newton (TNC) on ½Σr²
    Tnc,
    /// differential evolution on ½Σr², then a `ptrf` polish (global, opt-in; [`crate::de`])
    De,
    /// enhanced scatter search with `ptrf` local searches (global-local hybrid, opt-in; [`crate::ess`])
    Ess,
}

impl Optimizer {
    /// Every optimizer.
    pub const ALL: [Optimizer; 7] =
        [Optimizer::Trf, Optimizer::Ptrf, Optimizer::Blm, Optimizer::Lbfgsb, Optimizer::Tnc, Optimizer::De, Optimizer::Ess];
    /// Short lower-case name: `trf`, `ptrf`, `blm`, `lbfgsb`, `tnc`, `de` or `ess`.
    pub fn name(self) -> &'static str {
        match self {
            Optimizer::Trf => "trf",
            Optimizer::Ptrf => "ptrf",
            Optimizer::Blm => "blm",
            Optimizer::Lbfgsb => "lbfgsb",
            Optimizer::Tnc => "tnc",
            Optimizer::De => "de",
            Optimizer::Ess => "ess",
        }
    }
    /// The optimizer with the [`Optimizer::name`] `s`.
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|o| o.name() == s)
    }
}

/// Settings of a fit. Defaults: `ptrf` (structure `auto`), KenCarp5 with the other [`SimOptions`] defaults,
/// `ftol` = `xtol` = `gtol` = 1e-8, `max_nfev` 0 (per parameter), `max_iter` 100000.
#[derive(Debug, Clone)]
pub struct FitOptions {
    /// the optimizer
    pub optimizer: Optimizer,
    /// simulation settings of every residual and Jacobian evaluation
    pub sim: SimOptions,
    /// relative cost-change tolerance (used by TRF and L-BFGS-B)
    pub ftol: f64,
    /// relative step tolerance (used by TRF)
    pub xtol: f64,
    /// gradient tolerance: scaled gradient (TRF, bounded LM) or projected gradient (L-BFGS-B, TNC)
    pub gtol: f64,
    /// residual evaluations; 0: 100 per estimated parameter (SciPy's TRF default; also sbmlsim's rule, see above)
    pub max_nfev: u64,
    /// cap on the optimizer's iterations
    pub max_iter: u64,
    /// `ptrf` only: its factorisation of the trust-region model (see the module docs)
    pub ptrf_structure: PtrfStructure,
    /// pkt-trf's secant updates in a row ([`pkt_trf::Options::secant`]; default 0, off, owner 2026-12-27)
    pub ptrf_secant: usize,
    /// `ptrf` only: its trust-region subproblem ([`pkt_trf::Options::tr_solver`]): `exact` (default, the
    /// factorisation of [`FitOptions::ptrf_structure`]) or `lsmr` (SciPy's iterative subproblem, for large problems;
    /// owner 2026-12-27: an option, the dense solve stays the default)
    pub ptrf_tr_solver: PtrfTrSolver,
    /// `ptrf` only: a robust loss (SciPy's `loss`; `None`, the default: `linear`). It applies to the residuals of the
    /// measurements (the data rows), as sbmlsim's loss does; the scale rows of an estimated noise and the prior rows
    /// keep the linear loss. [`StartResult::cost`] and [`StartResult::data_cost`] are then the loss's;
    /// [`StartResult::nll`] stays the problem's likelihood. Needs `ptrf_secant` 0.
    pub loss: Option<LossKind>,
    /// SciPy's `f_scale`: the residual at which [`FitOptions::loss`] departs from the square (default 1; not read
    /// without a loss)
    pub f_scale: f64,
    /// wall-clock limit of each start in seconds, sbmlsim's `timeout` of a repeat (sbmlsim-core's `max_seconds`);
    /// `None` (default) and infinity: none. A start out of time keeps the point it reached and has the status
    /// `max_time` (sbmlsim's `MaxTime`: not converged). It is checked between iterations (and, with `ptrf`, trial
    /// steps), so one evaluation can run past it; a limit of 0 stops after the start's evaluation.
    pub max_seconds: Option<f64>,
    /// `ptrf` only: geodesic acceleration of its trust-region steps ([`pkt_trf::Options::geodesic`] with its
    /// defaults; default false, off; SOLVER_GAPS G-05). Applied on the dense factorisation (set
    /// `ptrf_structure` dense to have it everywhere); refused with a loss or secant updates.
    pub ptrf_geodesic: bool,
    /// `de` only: its settings (sbmlsim's defaults)
    pub de: DeOptions,
    /// `ess` only: its settings ([`crate::ess`])
    pub ess: crate::ess::EssOptions,
    /// Hierarchical optimisation (SOLVER_GAPS G-07; empty, the default: off): the ids of scaling, offset and noise
    /// parameters solved in closed form inside every evaluation
    /// ([`pkt_problem::problem::hierarchical`], where the conditions under which that is exact are derived and
    /// checked); the optimizer sees the other parameters. `ptrf` only, without a loss.
    pub inner: Vec<String>,
    /// `lbfgsb` and `tnc`: their gradient by this adjoint ([`pkt_problem::problem::Problem::gradient_adjoint`]: one
    /// forward and one backward pass per evaluation, no residual Jacobian; SOLVER_GAPS G-08) instead of `Jᵀ r` from
    /// forward sensitivities; `None` (the default): forward. Refused with the least-squares optimizers (they need the
    /// Jacobian).
    pub adjoint: Option<pkt_sim::adjoint::Adjoint>,
}

impl FitOptions {
    /// The loss on the data rows of `p`, and whether the options can use it: an error names why not.
    fn data_loss(&self, p: &Problem) -> Result<Option<Loss>, String> {
        let Some(kind) = self.loss else { return Ok(None) };
        if self.optimizer != Optimizer::Ptrf {
            return Err(format!("loss {} needs optimizer ptrf, not {}", kind.name(), self.optimizer.name()));
        }
        Ok(Some(Loss { kind, f_scale: self.f_scale, rows: Some(p.n_measurements()) }))
    }
}

impl Default for FitOptions {
    fn default() -> Self {
        // owner decisions: KenCarp5 (2026-12-24, fit benchmark on k1s10, bench/fit_matrix.sh), pkt-trf
        // (2026-12-25, faster than basin's TRF; its G3 7 of 8), and (2026-12-27, ACCEPTANCE.md) the implicit stages'
        // Newton tolerance SimOptions' 1e-3 (3e-2 an option: G3 failed on one set with it) and secant updates off
        // (an option)
        FitOptions {
            optimizer: Optimizer::Ptrf,
            sim: SimOptions { method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() },
            ftol: 1e-8, xtol: 1e-8, gtol: 1e-8, max_nfev: 0, max_iter: 100_000, ptrf_structure: PtrfStructure::Auto, ptrf_secant: 0,
            ptrf_tr_solver: PtrfTrSolver::Exact, loss: None, f_scale: 1.0, max_seconds: None, ptrf_geodesic: false,
            de: DeOptions::default(), ess: crate::ess::EssOptions::default(), inner: Vec::new(), adjoint: None }
    }
}

/// Outcome of one fit from one start. Parameter vectors are on the parameter scale and include held parameters.
#[derive(Debug, Clone)]
pub struct StartResult {
    /// the start
    pub x0: Vec<f64>,
    /// the point the optimizer returned (the start when the fit ended in an error)
    pub x: Vec<f64>,
    /// ½ Σ r² at x (data + prior)
    pub cost: f64,
    /// the data part of `cost`
    pub data_cost: f64,
    /// the prior part of `cost`
    pub prior_cost: f64,
    /// negative log-likelihood at x, priors included (the problem's `nll`)
    pub nll: f64,
    /// basin's termination in debug format, `error: ...`, or `every parameter held`
    pub termination: String,
    /// converged | xtol | limit | max_time | stalled | failed (see the module docs; `stalled` from the optimizers
    /// other than TRF, `max_time` from [`FitOptions::max_seconds`])
    pub status: &'static str,
    /// converged or xtol (SciPy's success)
    pub converged: bool,
    /// optimizer iterations
    pub iterations: u64,
    /// residual evaluations (TRF, bounded LM) or cost evaluations (L-BFGS-B, TNC)
    pub residual_evals: u64,
    /// Jacobian evaluations (TRF, bounded LM) or gradient evaluations (L-BFGS-B, TNC)
    pub jacobian_evals: u64,
    /// evaluations whose simulation failed
    pub failed_simulations: u64,
    /// wall time of the fit in seconds
    pub seconds: f64,
}

struct Fit<'a> {
    /// true once the fit is cancelled: further evaluations fail without simulating, and the result is discarded
    stop: &'a (dyn Fn() -> bool + Sync),
    p: &'a Problem,
    o: &'a SimOptions,
    failed: &'a std::cell::Cell<u64>,
    /// held parameters: the free coordinates of x (the optimizer sees only those) and the full x the held ones
    /// keep their values in; None: every parameter is free (x is the optimizer's vector itself)
    hold: Option<(Vec<usize>, Vec<f64>)>,
    /// the gradient of the gradient-based optimizers by this adjoint instead of `Jᵀ r` ([`FitOptions::adjoint`])
    adjoint: Option<pkt_sim::adjoint::Adjoint>,
    /// the forward runs of the last residual or cost evaluation, with the bits of its full x: the Jacobian or
    /// gradient at that x (the optimizers ask for it after accepting the point) starts from them. The previous set
    /// is dropped once the next is made (dropping it first measured no faster); each set holds at most
    /// `FORWARD_RECORD_LIMIT` numbers (32 MiB), so the records add at most 64 MiB per fit thread
    last: std::cell::RefCell<Option<(Vec<u64>, Vec<pkt_sim::sens::Forward1>)>>,
}

impl Fit<'_> {
    fn check_stop(&self) -> Result<(), pkt_model::error::CoreError> {
        if (self.stop)() {
            return Err(pkt_model::error::CoreError::Input("cancelled".into()));
        }
        Ok(())
    }

    /// Residuals at the full x, keeping the forward runs for a Jacobian at the same x.
    fn evaluate_keep(&self, full: &[f64]) -> Result<pkt_problem::problem::Eval, pkt_model::error::CoreError> {
        self.check_stop()?;
        let (e, fwd) = self.p.evaluate_recorded(full, self.o)?;
        *self.last.borrow_mut() = Some((full.iter().map(|v| v.to_bits()).collect(), fwd));
        Ok(e)
    }

    /// Residuals and Jacobian at the full x, from the kept forward runs when they are this x's.
    fn jacobian_kept(&self, full: &[f64]) -> Result<(pkt_problem::problem::Eval, Vec<f64>), pkt_model::error::CoreError> {
        self.check_stop()?;
        let kept = self.last.borrow_mut().take();
        let fwd = match kept {
            Some((bits, fwd)) if bits.len() == full.len() && bits.iter().zip(full).all(|(&b, v)| b == v.to_bits()) => fwd,
            _ => Vec::new(),
        };
        self.p.jacobian_auto_from(full, self.o, fwd)
    }

    fn nan(&self) -> Vec<f64> {
        self.failed.set(self.failed.get() + 1);
        vec![f64::NAN; self.p.n_residuals()]
    }

    /// The problem's x for the optimizer's vector z.
    fn full<'z>(&self, z: &'z [f64]) -> std::borrow::Cow<'z, [f64]> {
        match &self.hold {
            None => std::borrow::Cow::Borrowed(z),
            Some((free, base)) => {
                let mut x = base.clone();
                for (k, &i) in free.iter().enumerate() {
                    x[i] = z[k];
                }
                std::borrow::Cow::Owned(x)
            }
        }
    }

    /// The columns of the free coordinates of a row-major Jacobian over every parameter.
    fn free_columns(&self, j: Vec<f64>, n: usize) -> Vec<f64> {
        match &self.hold {
            None => j,
            Some((free, _)) => j.chunks(n).flat_map(|row| free.iter().map(move |&i| row[i])).collect(),
        }
    }

    fn n_free(&self) -> usize {
        self.hold.as_ref().map_or(self.p.n_x(), |(f, _)| f.len())
    }
}

impl Residual for Fit<'_> {
    type Param = Vec<f64>;
    type Output = Vec<f64>;
    type Error = Infallible;
    fn residual(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(match self.evaluate_keep(&self.full(x)) {
            Ok(e) => {
                if std::env::var_os("PKTCORE_TRACE_NONFINITE").is_some() {
                    let bad: Vec<usize> = (0..e.residuals.len()).filter(|&i| !e.residuals[i].is_finite()).collect();
                    let c = 0.5 * e.residuals.iter().map(|r| r * r).sum::<f64>();
                    eprintln!("residual: cost {c:.6e}, {} non-finite (first rows {:?})", bad.len(), &bad[..bad.len().min(8)]);
                }
                e.residuals
            }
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
        let (r, j) = self.rows(x);
        Ok((r, DenseMatrix::from_row_slice(self.p.n_residuals(), self.n_free(), &j)))
    }
}

/// The fit as basin sees it with faer vectors and matrices (TRF): basin's TRF then factors its model with faer's
/// thin SVD instead of its portable one-sided Jacobi (k1s10 starts 0 + 13: 5.6 -> 4.6 s).
struct FaerFit<'a>(Fit<'a>);

impl Residual for FaerFit<'_> {
    type Param = faer::Col<f64>;
    type Output = faer::Col<f64>;
    type Error = Infallible;
    fn residual(&self, x: &faer::Col<f64>) -> Result<faer::Col<f64>, Infallible> {
        let r = self.0.residual(&x.iter().copied().collect())?;
        Ok(faer::Col::from_fn(r.len(), |i| r[i]))
    }
}

impl Jacobian for FaerFit<'_> {
    type Jacobian = faer::Mat<f64>;
    fn jacobian(&self, x: &faer::Col<f64>) -> Result<faer::Mat<f64>, Infallible> {
        Ok(self.residual_and_jacobian(x)?.1)
    }
    fn residual_and_jacobian(&self, x: &faer::Col<f64>) -> Result<(faer::Col<f64>, faer::Mat<f64>), Infallible> {
        let (r, j) = self.0.rows(&x.iter().copied().collect::<Vec<f64>>());
        let (m, n) = (self.0.p.n_residuals(), self.0.n_free());
        Ok((faer::Col::from_fn(m, |i| r[i]), faer::Mat::from_fn(m, n, |i, k| j[i * n + k])))
    }
}

/// The fit as pkt-trf sees it: a failed simulation is a failed evaluation (counted in `failed`).
struct PtrfFit<'a>(Fit<'a>);

impl pkt_trf::Problem for PtrfFit<'_> {
    fn m(&self) -> usize {
        self.0.p.n_residuals()
    }
    fn n(&self) -> usize {
        self.0.n_free()
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        match self.0.evaluate_keep(&self.0.full(x)) {
            Ok(e) => {
                r.copy_from_slice(&e.residuals);
                true
            }
            Err(_) => {
                self.0.failed.set(self.0.failed.get() + 1);
                false
            }
        }
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool {
        match self.0.jacobian_kept(&self.0.full(x)) {
            Ok((_, jac)) => {
                j.copy_from_slice(&self.0.free_columns(jac, self.0.p.n_x()));
                true
            }
            Err(_) => {
                self.0.failed.set(self.0.failed.get() + 1);
                false
            }
        }
    }
}

/// The profiled problem of a hierarchical fit ([`FitOptions::inner`]): the outer parameters for ptrf, the inner ones
/// solved in each evaluation. Its Jacobian is the outer columns at the profiled point with the columns of the inner
/// scalings and offsets that are inside their bounds projected out (Kaufman's variable projection): the gradient
/// `Jᵀ r` of the profiled cost exactly (the inner gradient is zero there, and an inner parameter at a bound does
/// not move with x), and a Gauss-Newton matrix of the profiled residuals to first order.
struct HierFit<'a> {
    fit: Fit<'a>,
    h: &'a pkt_problem::problem::hierarchical::Hierarchy,
    /// the last residual evaluation: its z bits and its profiled x
    last: std::cell::RefCell<Option<(Vec<u64>, Vec<f64>)>>,
}

impl pkt_trf::Problem for HierFit<'_> {
    fn m(&self) -> usize {
        self.fit.p.n_residuals()
    }
    fn n(&self) -> usize {
        self.fit.n_free()
    }
    fn residual(&mut self, z: &[f64], r: &mut [f64]) -> bool {
        if self.fit.check_stop().is_err() {
            return false;
        }
        match self.fit.p.evaluate_profiled(self.h, &self.fit.full(z), self.fit.o) {
            Ok((e, xs)) if e.residuals.iter().all(|v| v.is_finite()) => {
                r.copy_from_slice(&e.residuals);
                *self.last.borrow_mut() = Some((z.iter().map(|v| v.to_bits()).collect(), xs));
                true
            }
            _ => {
                self.fit.failed.set(self.fit.failed.get() + 1);
                false
            }
        }
    }
    fn jacobian(&mut self, z: &[f64], j: &mut [f64]) -> bool {
        if self.fit.check_stop().is_err() {
            return false;
        }
        let kept = self.last.borrow_mut().take();
        let xs = match kept {
            Some((bits, xs)) if bits.len() == z.len() && bits.iter().zip(z).all(|(&b, v)| b == v.to_bits()) => xs,
            _ => match self.fit.p.evaluate_profiled(self.h, &self.fit.full(z), self.fit.o) {
                Ok((_, xs)) => xs,
                Err(_) => {
                    self.fit.failed.set(self.fit.failed.get() + 1);
                    return false;
                }
            },
        };
        let nx = self.fit.p.n_x();
        let Ok((_, jac)) = self.fit.p.jacobian_auto(&xs, self.fit.o) else {
            self.fit.failed.set(self.fit.failed.get() + 1);
            return false;
        };
        let m = self.m();
        let (lo, hi) = self.fit.p.bounds();
        use pkt_problem::problem::hierarchical::InnerKind;
        let lin: Vec<usize> = self
            .h
            .inner
            .iter()
            .filter(|q| q.kind != InnerKind::Sigma && xs[q.col] > lo[q.col] && xs[q.col] < hi[q.col])
            .map(|q| q.col)
            .collect();
        let mut out = self.fit.free_columns(jac.clone(), nx);
        let n = self.n();
        if !lin.is_empty() {
            // Gram matrix of the inner columns and its Cholesky factor (k <= a few)
            let k = lin.len();
            let col = |c: usize, r: usize| jac[r * nx + c];
            let mut g = vec![0.0; k * k];
            for a in 0..k {
                for b in 0..k {
                    g[a * k + b] = (0..m).map(|r| col(lin[a], r) * col(lin[b], r)).sum();
                }
            }
            if let Some(l) = cholesky(&g, k) {
                for c in 0..n {
                    // t = (Jθᵀ Jθ)⁻¹ Jθᵀ J_c; J_c -= Jθ t
                    let mut t: Vec<f64> = lin.iter().map(|&a| (0..m).map(|r| col(a, r) * out[r * n + c]).sum()).collect();
                    chol_solve(&l, k, &mut t);
                    for r in 0..m {
                        let d: f64 = lin.iter().zip(&t).map(|(&a, tv)| col(a, r) * tv).sum();
                        out[r * n + c] -= d;
                    }
                }
            }
        }
        j.copy_from_slice(&out);
        j.iter().all(|v| v.is_finite())
    }
}

/// Lower Cholesky factor of the `k x k` matrix `a` (row-major); None when it is not positive definite.
fn cholesky(a: &[f64], k: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let s = a[i * k + j] - (0..j).map(|q| l[i * k + q] * l[j * k + q]).sum::<f64>();
            if i == j {
                if !(s > 0.0) {
                    return None;
                }
                l[i * k + i] = s.sqrt();
            } else {
                l[i * k + j] = s / l[j * k + j];
            }
        }
    }
    Some(l)
}

/// Solve `L Lᵀ t = b` in place.
fn chol_solve(l: &[f64], k: usize, b: &mut [f64]) {
    for i in 0..k {
        b[i] = (b[i] - (0..i).map(|q| l[i * k + q] * b[q]).sum::<f64>()) / l[i * k + i];
    }
    for i in (0..k).rev() {
        b[i] = (b[i] - (i + 1..k).map(|q| l[q * k + i] * b[q]).sum::<f64>()) / l[i * k + i];
    }
}

impl Fit<'_> {
    /// Residuals and the Jacobian of the free coordinates (row-major) at the optimizer's z; NaN when the
    /// simulation fails.
    fn rows(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (nx, n) = (self.p.n_x(), self.n_free());
        let m = self.p.n_residuals();
        match self.jacobian_kept(&self.full(x)) {
            Ok((e, j)) => {
                let j = self.free_columns(j, nx);
                if std::env::var_os("PKTCORE_TRACE_NONFINITE").is_some() {
                    trace_nonfinite(x, &e.residuals, &j, n);
                    let mx = j.iter().fold(0.0f64, |a, v| a.max(v.abs()));
                    let g: f64 = (0..n)
                        .map(|k| e.residuals.iter().enumerate().map(|(i, r)| j[i * n + k] * r).sum::<f64>().powi(2))
                        .sum::<f64>()
                        .sqrt();
                    let c = 0.5 * e.residuals.iter().map(|r| r * r).sum::<f64>();
                    eprintln!("jacobian: cost {c:.6e} max|J| {mx:.3e} |J^T r| {g:.3e}");
                }
                (e.residuals, j)
            }
            Err(_) => (self.nan(), vec![f64::NAN; m * n]),
        }
    }
}

impl CostFunction for Fit<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(match self.evaluate_keep(&self.full(x)) {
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
        let (nx, n) = (self.p.n_x(), self.n_free());
        if let Some(m) = self.adjoint {
            let ok = self.check_stop().and_then(|_| self.p.gradient_adjoint(&self.full(x), self.o, m));
            return Ok(match ok {
                Ok((e, g)) => {
                    let g = self.free_columns(g, nx);
                    (0.5 * e.residuals.iter().map(|v| v * v).sum::<f64>(), g)
                }
                Err(_) => {
                    self.failed.set(self.failed.get() + 1);
                    (f64::NAN, vec![f64::NAN; n])
                }
            });
        }
        Ok(match self.jacobian_kept(&self.full(x)) {
            Ok((e, j)) => {
                let j = self.free_columns(j, nx);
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

/// Diagnosis (env `PKTCORE_TRACE_NONFINITE`): report a Jacobian with non-finite entries (rows, columns, the
/// residuals there) on stderr.
fn trace_nonfinite(x: &[f64], r: &[f64], j: &[f64], n: usize) {
    let bad: Vec<(usize, usize, f64)> =
        j.iter().enumerate().filter(|(_, v)| !v.is_finite()).map(|(k, &v)| (k / n, k % n, v)).collect();
    if !bad.is_empty() {
        let rows: std::collections::BTreeSet<usize> = bad.iter().map(|b| b.0).collect();
        let cols: std::collections::BTreeSet<usize> = bad.iter().map(|b| b.1).collect();
        let rv: Vec<f64> = rows.iter().take(8).map(|&i| r[i]).collect();
        eprintln!(
            "nonfinite jacobian: {} entries, rows {:?}, cols {:?}, residuals there {:?}, max|x| {:.3}",
            bad.len(), rows.iter().take(8).collect::<Vec<_>>(), cols.iter().take(8).collect::<Vec<_>>(), rv,
            x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
        );
    }
}

/// (cost, data cost) of an evaluation: `½ Σ r²`, or with a loss its cost on the data rows (the leading ones).
fn costs(e: &pkt_problem::problem::Eval, loss: Option<Loss>) -> (f64, f64) {
    match loss {
        None => (e.cost(), e.data_cost),
        Some(l) => {
            let data = Loss { rows: None, ..l }.cost(&e.residuals[..l.rows.unwrap_or(e.residuals.len())]);
            (data + e.prior_cost + e.scale_cost, data)
        }
    }
}

/// The status of a start from the optimizer's and the evaluation of its final point: a point that cannot be
/// evaluated, or whose cost is not finite, is `failed` whatever the optimizer reported (the reason added to the
/// termination); otherwise the optimizer's status and termination as they are.
fn evaluated_status(status: &'static str, term: String, ev: &Result<pkt_problem::problem::Eval, pkt_model::error::CoreError>) -> (&'static str, String) {
    match ev {
        Err(e) => ("failed", format!("{term}; the final point cannot be evaluated: {e}")),
        Ok(e) if !e.cost().is_finite() => ("failed", format!("{term}; the final point's cost is {}", e.cost())),
        Ok(_) => (status, term),
    }
}

/// basin's time limit: [`FitOptions::max_seconds`], or the largest one (none).
fn time_limit(max_seconds: Option<f64>) -> web_time::Duration {
    max_seconds.and_then(|s| web_time::Duration::try_from_secs_f64(s).ok()).unwrap_or(web_time::Duration::MAX)
}

/// One least-squares fit from x0 (on the parameter scale, inside the bounds).
pub fn fit_start(p: &Problem, x0: &[f64], o: &FitOptions) -> StartResult {
    fit_start_held(p, x0, &[], o)
}

/// [`fit_start`] with the parameters `held` (indices into x) kept at their values in `x0`: the optimizer moves
/// the others only (a profile likelihood's refit). The result's `x` and `x0` are full vectors; its
/// `max_nfev` default is 100 × the number of free parameters. With `held` empty this is `fit_start`.
pub fn fit_start_held(p: &Problem, x0: &[f64], held: &[usize], o: &FitOptions) -> StartResult {
    start_held(p, x0, held, o, &|| false)
}

/// [`fit_start_held`]; once `stop` is true the evaluations fail, so that the fit ends soon (its result is not one).
fn start_held(p: &Problem, x0: &[f64], held: &[usize], o: &FitOptions, stop: &(dyn Fn() -> bool + Sync)) -> StartResult {
    let t = Instant::now();
    let refuse = |why: String| StartResult {
        x0: x0.to_vec(), x: x0.to_vec(), cost: f64::NAN, data_cost: f64::NAN, prior_cost: f64::NAN, nll: f64::NAN,
        termination: format!("error: {why}"), status: "failed", converged: false, iterations: 0, residual_evals: 0,
        jacobian_evals: 0, failed_simulations: 0, seconds: t.elapsed().as_secs_f64(),
    };
    if x0.len() != p.n_x() {
        return refuse(format!("x0 has {} values, the problem estimates {}", x0.len(), p.n_x()));
    }
    if let Some(&i) = held.iter().find(|&&i| i >= p.n_x()) {
        return refuse(format!("held index {i} is outside x (n = {})", p.n_x()));
    }
    if !held.is_empty() && (0..p.n_x()).all(|i| held.contains(&i)) {
        // nothing to optimize: the point itself
        let loss = match o.data_loss(p) {
            Ok(l) => l,
            Err(why) => return refuse(why),
        };
        let ev = p.evaluate(x0, &o.sim);
        return match ev {
            Ok(e) => StartResult {
                x0: x0.to_vec(), x: x0.to_vec(), cost: costs(&e, loss).0, data_cost: costs(&e, loss).1, prior_cost: e.prior_cost,
                nll: e.nll, termination: "every parameter held".into(), status: "converged", converged: true,
                iterations: 0, residual_evals: 1, jacobian_evals: 0, failed_simulations: 0,
                seconds: t.elapsed().as_secs_f64(),
            },
            Err(e) => refuse(format!("{e}")),
        };
    }
    let loss = match o.data_loss(p) {
        Ok(l) => l,
        Err(why) => return refuse(why),
    };
    if o.adjoint.is_some() && !matches!(o.optimizer, Optimizer::Lbfgsb | Optimizer::Tnc) {
        return refuse(format!("an adjoint gradient needs optimizer lbfgsb or tnc, not {}", o.optimizer.name()));
    }
    // hierarchical: the inner parameters are held for the optimizer and solved in every evaluation
    let hier = if o.inner.is_empty() {
        None
    } else {
        if o.optimizer != Optimizer::Ptrf || loss.is_some() {
            return refuse(format!("inner parameters need optimizer ptrf without a loss, not {}", o.optimizer.name()));
        }
        let ids: Vec<&str> = o.inner.iter().map(String::as_str).collect();
        match p.hierarchy(&ids) {
            Ok(h) => Some(h),
            Err(e) => return refuse(format!("{e}")),
        }
    };
    let held: Vec<usize> = match &hier {
        None => held.to_vec(),
        Some(h) => {
            let mut v = held.to_vec();
            v.extend(h.columns().into_iter().filter(|c| !held.contains(c)));
            v
        }
    };
    let held = &held[..];
    if (0..p.n_x()).all(|i| held.contains(&i)) {
        return refuse("every parameter is held or inner".into());
    }
    let (lo_all, hi_all) = p.bounds();
    let hold = if held.is_empty() {
        None
    } else {
        Some(((0..p.n_x()).filter(|i| !held.contains(i)).collect::<Vec<usize>>(), x0.to_vec()))
    };
    let pick = |v: &[f64]| match &hold {
        None => v.to_vec(),
        Some((free, _)) => free.iter().map(|&i| v[i]).collect(),
    };
    let (lo, hi, z0) = (pick(&lo_all), pick(&hi_all), pick(x0));
    let n_free = lo.len();
    let max_nfev = if o.max_nfev > 0 { o.max_nfev } else { 100 * n_free as u64 };
    let failed = std::cell::Cell::new(0u64);
    let fit = || Fit { stop, p, o: &o.sim, failed: &failed, hold: hold.clone(), last: Default::default(), adjoint: o.adjoint };
    let x0_full = x0;
    let x0: &[f64] = &z0;
    let problem = || Constrained::new(fit(), ConstraintSet::new().with_bounds(BoxBounds::new(Some(lo.clone()), Some(hi.clone()))));
    if o.optimizer == Optimizer::Ess {
        return fit_ess(p, x0_full, &lo, &hi, &hold, o, &failed, stop, t);
    }
    if o.optimizer == Optimizer::De {
        return fit_de(p, x0_full, &lo, &hi, &hold, o, max_nfev, &failed, fit(), t);
    }
    if let Some(h) = &hier {
        let prof = HierFit { fit: fit(), h, last: Default::default() };
        let finish = |x: Vec<f64>| p.evaluate_profiled(h, &x, &o.sim).map(|(_, xs)| xs).unwrap_or(x);
        return fit_ptrf(p, x0_full, x0, &lo, &hi, &hold, o, None, max_nfev, &failed, prof, t, &finish);
    }
    if o.optimizer == Optimizer::Ptrf {
        return fit_ptrf(p, x0_full, x0, &lo, &hi, &hold, o, loss, max_nfev, &failed, PtrfFit(fit()), t, &|x| x);
    }
    // (x, termination, iterations, evaluations, gradient/Jacobian evaluations) or an error
    // (x, termination, iterations, evaluations, gradient/Jacobian evaluations, TRF stopped on a step that changes
    // no coordinate) or an error
    let res: Result<(Vec<f64>, basin::Termination<f64>, u64, u64, u64, bool), String> = match o.optimizer {
        Optimizer::Trf => {
            let trace = std::env::var_os("PKTCORE_TRACE_NONFINITE").is_some();
            // diagnostics always on (allocations only, no evaluations): they tell a roundoff stop from a failure
            let solver = TrustRegionReflective::new()
                .with_trial_diagnostics(true)
                .with_absolute_scaled_gradient_tolerance(o.gtol)
                .with_relative_iterate_change_tolerance::<faer::Col<f64>, f64>(o.xtol)
                .with_relative_cost_change_tolerance(o.ftol);
            let col = |v: &[f64]| faer::Col::from_fn(v.len(), |i| v[i]);
            let bounds = BoxBounds::new(Some(col(&lo)), Some(col(&hi)));
            Executor::from_start(Constrained::new(FaerFit(fit()), ConstraintSet::new().with_bounds(bounds)), solver, col(x0))
                .max_iter(o.max_iter)
                .max_time(time_limit(o.max_seconds))
                .max_evaluations(EvaluationKind::Residual, max_nfev)
                .run_with_solver()
                .map(|r| {
                    use basin::solver::least_squares_diagnostics::LeastSquaresDiagnostics;
                    let obs = r.solver.solver().least_squares_observations();
                    // the last trial model was invalid because its step, rounded to the coordinates, is zero
                    let roundoff = obs.iter().rev().find(|ob| ob.event == "selection").is_some_and(|ob| {
                        ob.outcome == Some("invalid_trial_model")
                            && ob.step_norm == Some(0.0)
                            && ob.arithmetic.iter().any(|(k, _)| *k == "coordinate_roundoff")
                    }) && obs.last().is_some_and(|ob| ob.outcome == Some("no_step_published"));
                    if trace {
                        for ob in obs {
                            let gn = ob.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
                            let sc = ob.coordinate_scale.iter().fold(f64::INFINITY, |m: f64, &v| m.min(v));
                            eprintln!(
                                "trf: {} {:?} base {:.6e} trial {:?} step {:?} ratio {:?} radius {:?} -> {:?} |g| {gn:.3e} min scale {sc:.3e} {:?}",
                                ob.event, ob.outcome, ob.base_cost, ob.trial_cost, ob.step_norm, ob.gain_ratio,
                                ob.radius_before, ob.radius_after, ob.arithmetic
                            );
                        }
                    }
                    (basin::State::param(&r.state).iter().copied().collect(), r.report.termination.clone(), r.report.iteration, r.counts.residual_evals, r.counts.jacobian_evals, roundoff)
                })
                .map_err(|e| format!("{e:?}"))
        }
        Optimizer::Ptrf | Optimizer::De | Optimizer::Ess => unreachable!("handled above"),
        Optimizer::Blm => {
            let solver = BoundedLevenbergMarquardt::new().with_absolute_scaled_gradient_tolerance(o.gtol);
            Executor::from_start(problem(), solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_time(time_limit(o.max_seconds))
                .max_evaluations(EvaluationKind::Residual, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.residual_evals, r.counts.jacobian_evals, false))
                .map_err(|e| format!("{e:?}"))
        }
        Optimizer::Lbfgsb => {
            let solver = Lbfgsb::new()
                .with_absolute_projected_gradient_tolerance(o.gtol)
                .with_relative_cost_reduction_tolerance(o.ftol);
            Executor::from_start(problem(), solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_time(time_limit(o.max_seconds))
                .max_evaluations(EvaluationKind::Cost, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.cost_evals, r.counts.gradient_evals, false))
                .map_err(|e| format!("{e:?}"))
        }
        Optimizer::Tnc => {
            let solver = Tnc::new().with_absolute_projected_gradient_tolerance(o.gtol);
            Executor::from_start(problem(), solver, x0.to_vec())
                .max_iter(o.max_iter)
                .max_time(time_limit(o.max_seconds))
                .max_evaluations(EvaluationKind::Cost, max_nfev)
                .run()
                .map(|r| (r.param().clone(), r.report.termination.clone(), r.report.iteration, r.counts.cost_evals, r.counts.gradient_evals, false))
                .map_err(|e| format!("{e:?}"))
        }
    };
    let secs = t.elapsed().as_secs_f64();
    let full = |z: &[f64]| -> Vec<f64> {
        match &hold {
            None => z.to_vec(),
            Some((free, base)) => {
                let mut x = base.clone();
                for (k, &i) in free.iter().enumerate() {
                    x[i] = z[k];
                }
                x
            }
        }
    };
    match res {
        Ok((x, termination, iterations, nfev, njev, roundoff)) => {
            let x = full(&x);
            let term = format!("{termination:?}");
            let status = match &termination {
                basin::Termination::Converged(_) => "converged",
                basin::Termination::Stalled(basin::Stall::Numerical { message, .. })
                    if o.optimizer == Optimizer::Trf && message.contains("changes no parameter") =>
                {
                    "xtol"
                }
                basin::Termination::Failed(_) if roundoff => "xtol",
                basin::Termination::Stalled(_) if o.optimizer != Optimizer::Trf => "stalled",
                basin::Termination::Limit(limits) if matches!(limits.first(), Some(basin::ExecutionLimit::Time { .. })) => "max_time",
                basin::Termination::Limit(_) => "limit",
                _ => "failed",
            };
            let ev = p.evaluate(&x, &o.sim);
            let (status, term) = evaluated_status(status, term, &ev);
            let ev = ev.ok();
            let converged = status == "converged" || status == "xtol";
            StartResult {
                x0: x0_full.to_vec(),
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
            x0: x0_full.to_vec(),
            x: x0_full.to_vec(),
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

/// The `ptrf` fit of [`fit_start_held`] (see the module docs for its statuses).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn fit_ptrf<P: pkt_trf::Problem>(
    p: &Problem,
    x0_full: &[f64],
    z0: &[f64],
    lo: &[f64],
    hi: &[f64],
    hold: &Option<(Vec<usize>, Vec<f64>)>,
    o: &FitOptions,
    loss: Option<Loss>,
    max_nfev: u64,
    failed: &std::cell::Cell<u64>,
    mut prob: P,
    t: Instant,
    finish: &dyn Fn(Vec<f64>) -> Vec<f64>,
) -> StartResult {
    let opts = pkt_trf::Options {
        ftol: o.ftol,
        xtol: o.xtol,
        gtol: o.gtol,
        max_nfev: Some(usize::try_from(max_nfev).unwrap_or(usize::MAX)),
        max_iter: usize::try_from(o.max_iter).unwrap_or(usize::MAX),
        x_scale: None,
        structure: o.ptrf_structure,
        secant: o.ptrf_secant,
        tr_solver: o.ptrf_tr_solver.clone(),
        loss,
        max_seconds: o.max_seconds,
        geodesic: o.ptrf_geodesic.then(pkt_trf::Geodesic::default),
    };
    let res = pkt_trf::least_squares(&mut prob, z0, lo, hi, &opts);
    let secs = t.elapsed().as_secs_f64();
    let full = |z: &[f64]| -> Vec<f64> {
        match hold {
            None => z.to_vec(),
            Some((free, base)) => {
                let mut x = base.clone();
                for (k, &i) in free.iter().enumerate() {
                    x[i] = z[k];
                }
                x
            }
        }
    };
    match res {
        Ok(sol) => {
            use pkt_trf::Status;
            let status = match sol.status {
                Status::Gtol | Status::Ftol | Status::FtolXtol => "converged",
                Status::Xtol => "xtol",
                Status::MaxNfev | Status::MaxIter => "limit",
                Status::MaxTime => "max_time",
                Status::Callback | Status::JacobianFailed | Status::LinAlg(_) => "failed",
            };
            let x = finish(full(&sol.x));
            let ev = p.evaluate(&x, &o.sim);
            let (status, termination) = evaluated_status(
                status,
                format!(
                    "ptrf status {}: {} (factorisations: {} structured, {} dense{})",
                    sol.status.code(),
                    sol.message,
                    sol.structured_factorizations,
                    sol.dense_factorizations,
                    if sol.sparse_factorizations > 0 { format!("; sparse {}", sol.sparse_factorizations) } else { String::new() }
                        + &if o.ptrf_secant > 0 { format!("; secant updates {}", sol.secant_updates) } else { String::new() }
                        + &if sol.lsmr_solves > 0 {
                            format!("; lsmr solves {}, iterations {}", sol.lsmr_solves, sol.lsmr_iterations)
                        } else {
                            String::new()
                        }
                ),
                &ev,
            );
            let ev = ev.ok();
            StartResult {
                x0: x0_full.to_vec(),
                cost: ev.as_ref().map(|e| costs(e, loss).0).unwrap_or(f64::NAN),
                data_cost: ev.as_ref().map(|e| costs(e, loss).1).unwrap_or(f64::NAN),
                prior_cost: ev.as_ref().map(|e| e.prior_cost).unwrap_or(f64::NAN),
                nll: ev.as_ref().map(|e| e.nll).unwrap_or(f64::NAN),
                x,
                termination,
                status,
                converged: status == "converged" || status == "xtol",
                iterations: sol.iterations as u64,
                residual_evals: sol.nfev as u64,
                jacobian_evals: sol.njev as u64,
                failed_simulations: failed.get(),
                seconds: secs,
            }
        }
        Err(e) => StartResult {
            x0: x0_full.to_vec(),
            x: x0_full.to_vec(),
            cost: f64::NAN,
            data_cost: f64::NAN,
            prior_cost: f64::NAN,
            nll: f64::NAN,
            termination: format!("error: {e:?}"),
            status: "failed",
            converged: false,
            iterations: 0,
            // the start's residuals (and its Jacobian) are evaluated before these two are refused
            residual_evals: u64::from(matches!(e, pkt_trf::InputError::StartResiduals | pkt_trf::InputError::StartJacobian)),
            jacobian_evals: u64::from(matches!(e, pkt_trf::InputError::StartJacobian)),
            failed_simulations: failed.get(),
            seconds: secs,
        },
    }
}

/// The cost the differential evolution minimizes: ½Σr², infinite when the simulation fails.
struct DeCost<'a> {
    fit: Fit<'a>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    evals: &'a std::cell::Cell<u64>,
    lanes: usize,
    /// set once the fit is cancelled, for the population's stopping rule (which must own what it reads)
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// threads of a generation's evaluation ([`DeOptions::threads`])
    threads: usize,
}

impl DeCost<'_> {
    /// Whether the fit is cancelled: the members left get an infinite cost without a simulation.
    fn stopped(&self) -> bool {
        let stopped = (self.fit.stop)();
        if stopped {
            self.cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        stopped
    }

    /// The cost at one member.
    fn one(&self, x: &[f64]) -> f64 {
        match self.fit.p.evaluate(&self.fit.full(x), self.fit.o) {
            Ok(e) if e.cost().is_finite() => e.cost(),
            Ok(_) => f64::INFINITY,
            Err(_) => {
                self.fit.failed.set(self.fit.failed.get() + 1);
                f64::INFINITY
            }
        }
    }

    /// The costs of `W` members in one batch of independent lanes: the bits of [`DeCost::one`] of each. A lane
    /// without a result (and every lane of a batch without one) is run alone, which counts its failure.
    fn batch<const W: usize>(&self, xs: &[Vec<f64>], out: &mut Vec<f64>) {
        let full: [_; W] = std::array::from_fn(|q| self.fit.full(&xs[q]));
        let cols: Vec<[f64; W]> = (0..self.fit.p.n_x()).map(|k| std::array::from_fn(|q| full[q][k])).collect();
        let o = SimOptions { step_control: StepControl::PerLane, ..self.fit.o.clone() };
        let evs = self.fit.p.evaluate_lanes::<W>(&cols, &o).unwrap_or_default();
        for (q, x) in xs.iter().enumerate() {
            out.push(match evs.get(q).and_then(Option::as_ref) {
                Some(e) if e.cost().is_finite() => e.cost(),
                Some(_) => f64::INFINITY,
                None => self.one(x),
            });
        }
    }

    /// The costs of the members of a population, across `threads` threads.
    fn costs(&self, xs: &[Vec<f64>]) -> Vec<f64> {
        self.evals.set(self.evals.get() + xs.len() as u64);
        let threads = self.threads.min(xs.len().div_ceil(self.lanes));
        // wasm32 has no threads in std
        if cfg!(target_arch = "wasm32") || threads <= 1 {
            return self.costs_here(xs);
        }
        // the fit's callbacks are asked here only, by the calling thread, once per generation
        if self.stopped() {
            return vec![f64::INFINITY; xs.len()];
        }
        // Each thread takes the next chunk (a lane batch, or the rest) and keeps its own failure count; the costs
        // go back to their members' places and the counts are added, so neither depends on who ran what.
        let chunks: Vec<&[Vec<f64>]> = xs.chunks(self.lanes).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (p, o, hold, lanes) = (self.fit.p, self.fit.o, &self.fit.hold, self.lanes);
        let cancelled = &self.cancelled;
        let work = || {
            let (failed, evals) = (std::cell::Cell::new(0u64), std::cell::Cell::new(0u64));
            let local = DeCost { fit: Fit { stop: &|| false, p, o, failed: &failed, hold: hold.clone(), last: Default::default(), adjoint: None },
                lower: Vec::new(), upper: Vec::new(), evals: &evals, lanes, threads: 1, cancelled: cancelled.clone() };
            let mut done = Vec::new();
            loop {
                let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(chunk) = chunks.get(k) else { break };
                done.push((k, local.costs_here(chunk)));
            }
            (done, failed.get())
        };
        let mut out = vec![0.0; xs.len()];
        std::thread::scope(|s| {
            let others: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
            let mine = work();
            for (done, failed) in others.into_iter().map(|h| h.join().expect("a thread of the population")).chain([mine]) {
                self.fit.failed.set(self.fit.failed.get() + failed);
                for (k, costs) in done {
                    out[k * lanes..][..costs.len()].copy_from_slice(&costs);
                }
            }
        });
        out
    }

    /// The costs on the calling thread: full batches of lanes, the rest one by one (a padded batch costs about as
    /// much as a full one).
    fn costs_here(&self, xs: &[Vec<f64>]) -> Vec<f64> {
        let mut out = Vec::with_capacity(xs.len());
        let mut chunks = xs.chunks_exact(self.lanes);
        for c in &mut chunks {
            if self.stopped() {
                return vec![f64::INFINITY; xs.len()];
            }
            match self.lanes {
                2 => self.batch::<2>(c, &mut out),
                4 => self.batch::<4>(c, &mut out),
                8 => self.batch::<8>(c, &mut out),
                _ => out.push(self.one(&c[0])),
            }
        }
        out.extend(chunks.remainder().iter().map(|x| if self.stopped() { f64::INFINITY } else { self.one(x) }));
        out
    }
}

impl CostFunction for DeCost<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        if self.stopped() {
            return Ok(f64::INFINITY);
        }
        self.evals.set(self.evals.get() + 1);
        Ok(self.one(x))
    }
}

/// basin's evaluation of a generation's members together ([`DeCost::costs`]).
struct Batched;

impl<'a> CostBatch<DeCost<'a>> for Batched {
    fn evaluate(problem: &mut basin::Problem<DeCost<'a>>, params: &[Vec<f64>]) -> Result<Vec<f64>, Infallible> {
        Ok(problem.inner().costs(params))
    }
}

/// basin's `De` with [`Batched`] evaluation. basin builds another evaluation than its own two only by
/// deserialization; the solver's state before its first generation is the seed and integer defaults, which come
/// through unchanged.
fn batched_de(seed: u64) -> De<f64, Batched> {
    serde_json::to_value(De::<f64>::new(seed)).and_then(serde_json::from_value).expect("basin's De round-trips")
}

impl Constraints for DeCost<'_> {
    type Set = ConstraintSet<BoxBounds<Vec<f64>>>;
    fn constraints(&self) -> <Self::Set as ConstraintDescription>::Borrowed<'_> {
        ConstraintSet::new().with_bounds(BoxBounds::new(Some(&self.lower), Some(&self.upper)))
    }
}

/// The `de` fit of [`fit_start_held`] (see [`crate::de`]): the population's run, then the `ptrf` polish of its best
/// member. The status is the population's (`converged`, `limit` at the generations' cap, `max_time`), as sbmlsim
/// reports it; the polish's status is in the termination.
#[allow(clippy::too_many_arguments)]
fn fit_de(
    p: &Problem,
    x0_full: &[f64],
    lo: &[f64],
    hi: &[f64],
    hold: &Option<(Vec<usize>, Vec<f64>)>,
    o: &FitOptions,
    max_nfev: u64,
    failed: &std::cell::Cell<u64>,
    fit: Fit<'_>,
    t: Instant,
) -> StartResult {
    let refused = |why: String, evals: u64| StartResult {
        x0: x0_full.to_vec(), x: x0_full.to_vec(), cost: f64::NAN, data_cost: f64::NAN, prior_cost: f64::NAN, nll: f64::NAN,
        termination: format!("error: {why}"), status: "failed", converged: false, iterations: 0, residual_evals: evals,
        jacobian_evals: 0, failed_simulations: failed.get(), seconds: t.elapsed().as_secs_f64(),
    };
    if let Err(why) = o.de.check(lo, hi) {
        return refused(why, 0);
    }
    let (seed, population) = o.de.draw(lo, hi);
    let fit_stop = fit.stop;
    let evals = std::cell::Cell::new(0u64);
    let solver = batched_de(seed)
        .with_mutation(DeMutation::Best1)
        .with_crossover(DeCrossover::Binomial)
        .with_dither(o.de.dither.0, o.de.dither.1)
        .with_cr(o.de.cr)
        .with_pop_size(population.len());
    let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let problem = DeCost { fit, lower: lo.to_vec(), upper: hi.to_vec(), evals: &evals,
        lanes: o.de.lanes, threads: o.de.threads.max(1), cancelled: cancelled.clone() };
    let (tol, atol) = (o.de.tol, o.de.atol);
    let mut boundary = 0u64;
    let res = Executor::new(problem, solver, PopulationProgress::from_population(population))
        .max_iter(o.de.max_generations)
        .max_time(time_limit(o.max_seconds))
        .stop_when(move |s: &PopulationProgress<Vec<f64>, f64>| {
            // SciPy tests after a generation, not the first population
            boundary += 1;
            if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                return Some(ApplicationStop::new("cancelled"));
            }
            (boundary > 1 && population_converged(s.costs(), tol, atol))
                .then(|| ApplicationStop::new("population_converged"))
        })
        .run();
    let res = match res {
        Ok(r) => r,
        Err(e) => return refused(format!("{e:?}"), evals.get()),
    };
    let (Some(member), Some(&best)) = (res.state.candidates().first(), res.state.costs().first()) else {
        return refused("no population".into(), evals.get());
    };
    let status = match &res.report.termination {
        basin::Termination::Application(_) => "converged",
        basin::Termination::Limit(limits) if matches!(limits.first(), Some(basin::ExecutionLimit::Time { .. })) => "max_time",
        basin::Termination::Limit(_) => "limit",
        _ => "failed",
    };
    let mut termination = format!("de: {:?} after {} generations", res.report.termination, res.report.iteration);
    let mut z = member.clone();
    let (mut nfev, mut njev) = (evals.get(), 0);
    let left = o.max_seconds.map(|s| (s - t.elapsed().as_secs_f64()).max(0.0));
    // a run out of time is not polished, as sbmlsim's
    if o.de.polish && best.is_finite() && status != "max_time" && !fit_stop() {
        let po = FitOptions { max_seconds: left, loss: None, ..o.clone() };
        let polish = fit_ptrf(p, x0_full, member, lo, hi, hold, &po, None, max_nfev, failed, PtrfFit(Fit {
            stop: fit_stop, p, o: &o.sim, failed, hold: hold.clone(), last: Default::default(), adjoint: None,
        }), Instant::now(), &|x| x);
        nfev += polish.residual_evals;
        njev = polish.jacobian_evals;
        termination = format!("{termination}; polish: {} ({})", polish.status, polish.termination);
        if polish.cost < best {
            z = match hold {
                None => polish.x,
                Some((free, _)) => free.iter().map(|&i| polish.x[i]).collect(),
            };
        }
    }
    let x = match hold {
        None => z,
        Some((free, base)) => {
            let mut x = base.clone();
            for (k, &i) in free.iter().enumerate() {
                x[i] = z[k];
            }
            x
        }
    };
    let ev = p.evaluate(&x, &o.sim);
    let (status, termination) = evaluated_status(status, termination, &ev);
    let ev = ev.ok();
    StartResult {
        x0: x0_full.to_vec(),
        cost: ev.as_ref().map(|e| e.cost()).unwrap_or(f64::NAN),
        data_cost: ev.as_ref().map(|e| e.data_cost).unwrap_or(f64::NAN),
        prior_cost: ev.as_ref().map(|e| e.prior_cost).unwrap_or(f64::NAN),
        nll: ev.as_ref().map(|e| e.nll).unwrap_or(f64::NAN),
        x,
        termination,
        status,
        converged: status == "converged",
        iterations: res.report.iteration,
        residual_evals: nfev,
        jacobian_evals: njev,
        failed_simulations: failed.get(),
        seconds: t.elapsed().as_secs_f64(),
    }
}

/// [`Optimizer::Ess`]: the scatter search of [`crate::ess`] on the free parameters, `ptrf` local searches.
#[allow(clippy::too_many_arguments)]
fn fit_ess(
    p: &Problem,
    x0_full: &[f64],
    lo: &[f64],
    hi: &[f64],
    hold: &Option<(Vec<usize>, Vec<f64>)>,
    o: &FitOptions,
    failed: &std::cell::Cell<u64>,
    stop: &(dyn Fn() -> bool + Sync),
    t: Instant,
) -> StartResult {
    use crate::ess::{child, hypercube, initial_refset, unit_dist};
    let refused = |why: String, evals: u64| StartResult {
        x0: x0_full.to_vec(), x: x0_full.to_vec(), cost: f64::NAN, data_cost: f64::NAN, prior_cost: f64::NAN, nll: f64::NAN,
        termination: format!("error: {why}"), status: "failed", converged: false, iterations: 0, residual_evals: evals,
        jacobian_evals: 0, failed_simulations: failed.get(), seconds: t.elapsed().as_secs_f64(),
    };
    let e = &o.ess;
    if let Err(why) = e.check(lo, hi) {
        return refused(why, 0);
    }
    let n = lo.len();
    let budget = if o.max_nfev > 0 { o.max_nfev } else { 1000 * n as u64 };
    let full = |z: &[f64]| -> Vec<f64> {
        match hold {
            None => z.to_vec(),
            Some((free, base)) => {
                let mut x = base.clone();
                for (k, &i) in free.iter().enumerate() {
                    x[i] = z[k];
                }
                x
            }
        }
    };
    let pick = |x: &[f64]| -> Vec<f64> {
        match hold {
            None => x.to_vec(),
            Some((free, _)) => free.iter().map(|&i| x[i]).collect(),
        }
    };
    let (mut nfev, mut njev) = (0u64, 0u64);
    let out_of_time = || o.max_seconds.is_some_and(|s| t.elapsed().as_secs_f64() >= s);
    let cost_of = |z: &[f64], nfev: &mut u64| -> f64 {
        *nfev += 1;
        if stop() {
            return f64::INFINITY;
        }
        match p.evaluate(&full(z), &o.sim) {
            Ok(ev) if ev.cost().is_finite() => ev.cost(),
            _ => {
                failed.set(failed.get() + 1);
                f64::INFINITY
            }
        }
    };
    let local = |z: &[f64], left: u64| -> StartResult {
        let lo_ = FitOptions {
            optimizer: Optimizer::Ptrf,
            max_seconds: o.max_seconds.map(|s| (s - t.elapsed().as_secs_f64()).max(0.0)),
            loss: None,
            ..o.clone()
        };
        let cap = left.min(100 * n as u64).max(1);
        fit_ptrf(p, x0_full, z, lo, hi, hold, &lo_, None, cap, failed, PtrfFit(Fit {
            stop, p, o: &o.sim, failed, hold: hold.clone(), last: Default::default(), adjoint: None,
        }), Instant::now(), &|x| x)
    };
    let (dsize, b) = e.sizes(n);
    let mut rng = e.rng();
    let mut pts = hypercube(&mut rng, lo, hi, dsize);
    // the start's point is one of the diverse set (held parameters keep its values)
    pts[0] = pick(x0_full);
    // in order, the start first; a run out of time leaves the rest unevaluated (infinite)
    let costs: Vec<f64> = pts
        .iter()
        .enumerate()
        .map(|(k, z)| if k > 0 && out_of_time() { f64::INFINITY } else { cost_of(z, &mut nfev) })
        .collect();
    let idx = initial_refset(&pts, &costs, b, lo, hi);
    let mut set: Vec<(Vec<f64>, f64, u64)> = idx.iter().map(|&i| (pts[i].clone(), costs[i], 0)).collect();
    let sort = |set: &mut Vec<(Vec<f64>, f64, u64)>| set.sort_by(|a, b| a.1.total_cmp(&b.1));
    sort(&mut set);
    let mut best_local: Option<StartResult> = None;
    let mut last_local = 0u64;
    let mut iterations = 0u64;
    let mut why = "max_iterations";
    let insert_local = |set: &mut Vec<(Vec<f64>, f64, u64)>, r: &StartResult, best_local: &mut Option<StartResult>| {
        if !r.cost.is_finite() {
            return;
        }
        let z = pick(&r.x);
        if !set.iter().any(|m| unit_dist(&m.0, &z, lo, hi) <= e.distinct) {
            let last = set.len() - 1;
            if r.cost < set[last].1 {
                set[last] = (z, r.cost, 0);
            }
        }
        if best_local.as_ref().is_none_or(|b| r.cost < b.cost) {
            *best_local = Some(r.clone());
        }
    };
    while iterations < e.max_iterations {
        if nfev >= budget {
            why = "max_nfev";
            break;
        }
        if out_of_time() {
            why = "max_time";
            break;
        }
        if stop() {
            why = "cancelled";
            break;
        }
        iterations += 1;
        let bs = set.len();
        let mut best_child: Option<(Vec<f64>, f64)> = None;
        let mut replace: Vec<Option<(Vec<f64>, f64)>> = vec![None; bs];
        // every pair (i, j), i ranked better: a child around each of them
        for i in 0..bs {
            for j in i + 1..bs {
                if nfev >= budget {
                    continue;
                }
                for (centre, far) in [(i, j), (j, i)] {
                    let z = child(&mut rng, &set[centre].0, &set[far].0, centre, far, bs, lo, hi);
                    let f = cost_of(&z, &mut nfev);
                    if replace[centre].as_ref().is_none_or(|r| f < r.1) {
                        replace[centre] = Some((z.clone(), f));
                    }
                    if best_child.as_ref().is_none_or(|r| f < r.1) {
                        best_child = Some((z, f));
                    }
                }
            }
        }
        for (k, r) in replace.into_iter().enumerate() {
            match r {
                Some((z, f)) if f < set[k].1 => set[k] = (z, f, 0),
                _ => set[k].2 += 1,
            }
        }
        // stuck members: new random points
        for k in 1..bs {
            if set[k].2 >= e.stuck && nfev < budget {
                let z = hypercube(&mut rng, lo, hi, 1).pop().expect("one point");
                let f = cost_of(&z, &mut nfev);
                set[k] = (z, f, 0);
            }
        }
        sort(&mut set);
        if let Some((z, f)) = best_child {
            let improves = best_local.as_ref().is_none_or(|b| f < b.cost);
            if improves && iterations - last_local >= e.local_every && nfev < budget && f.is_finite() {
                let r = local(&z, budget - nfev);
                nfev += r.residual_evals;
                njev += r.jacobian_evals;
                last_local = iterations;
                insert_local(&mut set, &r, &mut best_local);
                sort(&mut set);
            }
        }
    }
    // a last local search from the best member unless it is a local solution already
    let from_best = best_local.as_ref().is_none_or(|b| set[0].1 < b.cost);
    if from_best && set[0].1.is_finite() && why != "max_time" && why != "cancelled" {
        let r = local(&set[0].0.clone(), budget.saturating_sub(nfev).max(1));
        nfev += r.residual_evals;
        njev += r.jacobian_evals;
        insert_local(&mut set, &r, &mut best_local);
    }
    let (x, status, local_term) = match &best_local {
        Some(b) if b.cost <= set[0].1 || !set[0].1.is_finite() => (b.x.clone(), b.status, b.termination.clone()),
        _ => (full(&set[0].0), "limit", "no local search reached the best member".into()),
    };
    let status = match why {
        "max_time" => "max_time",
        "cancelled" => "failed",
        _ => status,
    };
    let termination = format!("ess: {why} after {iterations} iterations; local: {local_term}");
    let ev = p.evaluate(&x, &o.sim);
    let (status, termination) = evaluated_status(status, termination, &ev);
    let ev = ev.ok();
    StartResult {
        x0: x0_full.to_vec(),
        cost: ev.as_ref().map(|e| e.cost()).unwrap_or(f64::NAN),
        data_cost: ev.as_ref().map(|e| e.data_cost).unwrap_or(f64::NAN),
        prior_cost: ev.as_ref().map(|e| e.prior_cost).unwrap_or(f64::NAN),
        nll: ev.as_ref().map(|e| e.nll).unwrap_or(f64::NAN),
        x,
        termination,
        status,
        converged: status == "converged",
        iterations,
        residual_evals: nfev,
        jacobian_evals: njev,
        failed_simulations: failed.get(),
        seconds: t.elapsed().as_secs_f64(),
    }
}

/// The options of start `k` of a multistart: its own run of the differential evolution.
fn run_of(o: &FitOptions, k: usize) -> std::borrow::Cow<'_, FitOptions> {
    if o.optimizer != Optimizer::De && o.optimizer != Optimizer::Ess {
        return std::borrow::Cow::Borrowed(o);
    }
    let mut o = o.clone();
    o.de.run = o.de.run.wrapping_add(k as u64);
    o.ess.run = o.ess.run.wrapping_add(k as u64);
    std::borrow::Cow::Owned(o)
}

/// An event of a fit with a [`FitHook`]. `done` starts have finished out of `total`; a start's events come from its
/// thread, `Begun` before `Done`, and the events of all starts are delivered one at a time.
#[derive(Debug, Clone, Copy)]
pub enum FitEvent<'a> {
    /// the start `index` begins
    Begun {
        /// the start
        index: usize,
        /// starts finished so far
        done: usize,
        /// starts of the call
        total: usize,
    },
    /// the start `index` has finished with `result`
    Done {
        /// the start
        index: usize,
        /// starts finished, this one included: increasing by one up to `total`
        done: usize,
        /// starts of the call
        total: usize,
        /// its cost, status and evaluation counts
        result: &'a StartResult,
    },
}

/// The callbacks of a fit, called from any of its threads. They change no result.
pub trait FitHook: Sync {
    /// Asked before a start and before every evaluation; true ends the fit (no result).
    fn cancelled(&self) -> bool {
        false
    }
    /// The next event; false ends the fit like [`FitHook::cancelled`].
    fn event(&self, _event: FitEvent<'_>) -> bool {
        true
    }
}

impl FitHook for () {}

/// Fits from every start on `threads` threads (each fit runs on one thread, the lanes carry its Jacobian; a
/// differential evolution with fewer starts than threads evaluates its generations across the spare ones,
/// [`DeOptions::threads`]). On
/// wasm32 the starts run one after another on the calling thread.
pub fn fit_starts(p: &Problem, starts: &[Vec<f64>], o: &FitOptions, threads: usize) -> Vec<StartResult> {
    fit_starts_with(p, starts, o, threads, &()).expect("a fit without callbacks is not cancelled")
}

/// [`fit_starts`] with callbacks: None when cancelled.
pub fn fit_starts_with(
    p: &Problem,
    starts: &[Vec<f64>],
    o: &FitOptions,
    threads: usize,
    hook: &dyn FitHook,
) -> Option<Vec<StartResult>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let total = starts.len();
    let used = threads.max(1).min(total.max(1));
    // the differential evolution gives the threads the starts leave over to its generations
    let mut o = std::borrow::Cow::Borrowed(o);
    if o.optimizer == Optimizer::De && o.de.threads == 0 {
        o.to_mut().de.threads = (threads / used).max(1);
    }
    let o = &*o;
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    // starts finished; held while an event is delivered
    let done = std::sync::Mutex::new(0usize);
    let out: std::sync::Mutex<Vec<Option<StartResult>>> = std::sync::Mutex::new(vec![None; total]);
    let stop = || {
        if stopped.load(Ordering::SeqCst) {
            return true;
        }
        let cancelled = hook.cancelled();
        if cancelled {
            stopped.store(true, Ordering::SeqCst);
        }
        cancelled
    };
    let work = || loop {
        if stop() {
            break;
        }
        let k = next.fetch_add(1, Ordering::Relaxed);
        if k >= total {
            break;
        }
        {
            let d = done.lock().unwrap();
            if stopped.load(Ordering::SeqCst) || !hook.event(FitEvent::Begun { index: k, done: *d, total }) {
                stopped.store(true, Ordering::SeqCst);
                break;
            }
        }
        let r = start_held(p, &starts[k], &[], &run_of(o, k), &stop);
        {
            let mut d = done.lock().unwrap();
            if stopped.load(Ordering::SeqCst) {
                break;
            }
            *d += 1;
            if !hook.event(FitEvent::Done { index: k, done: *d, total, result: &r }) {
                stopped.store(true, Ordering::SeqCst);
            }
        }
        out.lock().unwrap()[k] = Some(r);
    };
    // wasm32 has no threads in std: one start after another (a browser can run starts in parallel workers)
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        work();
    }
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::scope(|s| {
        for _ in 0..used {
            s.spawn(work);
        }
    });
    if stopped.load(Ordering::SeqCst) {
        return None;
    }
    Some(out.into_inner().unwrap().into_iter().map(|r| r.expect("every start ran")).collect())
}

/// [`fit_start_held`] with callbacks (the events of a call of one start): None when cancelled.
pub fn fit_start_with(p: &Problem, x0: &[f64], held: &[usize], o: &FitOptions, hook: &dyn FitHook) -> Option<StartResult> {
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let stop = || {
        use std::sync::atomic::Ordering::SeqCst;
        if !cancelled.load(SeqCst) && hook.cancelled() {
            cancelled.store(true, SeqCst);
        }
        cancelled.load(SeqCst)
    };
    if stop() || !hook.event(FitEvent::Begun { index: 0, done: 0, total: 1 }) {
        return None;
    }
    let r = start_held(p, x0, held, o, &stop);
    if cancelled.load(std::sync::atomic::Ordering::SeqCst) || !hook.event(FitEvent::Done { index: 0, done: 1, total: 1, result: &r }) {
        return None;
    }
    Some(r)
}
