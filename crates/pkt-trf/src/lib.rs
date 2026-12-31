//! Trust-region-reflective least squares: a port of SciPy 1.18.1's
//! `least_squares(method="trf", tr_solver="exact")` (bounded `trf_bounds` and unbounded
//! `trf_no_bounds`, with `x_scale` an array, ones by default as in SciPy), with its own linear algebra.
//! SciPy's BSD-3-Clause licence notice is in `LICENSE-SciPy` in this crate.
//!
//! SciPy factors the augmented, scaled Jacobian `J_aug` with a dense SVD once per outer iteration and keeps
//! `s`, `V` and `uf = Uᵀ f_aug` for the inner radius loop. Here ([`factor`]) the rows of `J_aug` are sorted into a
//! staircase by their first nonzero column, a Householder QR runs over the staircase applying each reflector to
//! `f_aug` as it is made (no `Q`, no `U`), and the `n x n` triangle `R` is decomposed with a Jacobi SVD of fixed order:
//! `s`, `V = V_R`, `uf = U_Rᵀ (Qᵀ f_aug)[..n]`. The hot vector kernels ([`kernels`]) use AVX2 + FMA when the CPU
//! has them, else a portable version (wasm32 included) with the same order of operations and the same bits.
//!
//! A block-angular `J` (blocks of local parameters linked by a few global ones, as in a fit whose proteins share a
//! few parameters) is factored on its structure instead when [`Options::structure`] is [`Structure::Auto`] (the
//! default) and that is worth it ([`block`]): the blocks and the global columns from the exact zeros of `J`, a
//! Householder QR per block and of the global rows, a one-sided Jacobi SVD of each block's triangle four blocks at a
//! time on the SIMD lanes ([`jacobi`]), and SciPy's subproblem solved on that structure (a small Schur complement of
//! the global parameters per `alpha`), with SciPy's control flow unchanged. The factorisation's cost drops from the
//! dense SVD of `R` (about `20 n³`) to the blocks' small factorisations plus one pass over the dense `J` to find
//! the structure (`O(m n)`); measured times in `PROGRESS.md` (not linear in `n`). It is used only when full rank is certain from
//! rigorous bounds on the singular values, so SciPy's rank decision is never taken differently; otherwise (and for
//! [`Structure::Dense`]) the iteration uses the dense factorisation above, bit for bit as before. Both give the same
//! steps up to rounding (`tests/structured.rs`, `tests/structured_fuzz.rs`).
//!
//! Same decisions in the same order as SciPy; the differences, all on purpose:
//!
//! - Linear algebra: the factorisations above instead of LAPACK's `gesdd` on `J_aug`; the quadratic models
//!   (`evaluate_quadratic`, `build_quadratic_1d`) as `‖R p‖²` instead of `‖J_h p‖² + pᵀ diag(diag_h) p`; dot
//!   products and norms in this crate's order. All of these change rounding only: the iterates agree with
//!   SciPy's to rounding where the problem is well conditioned (see `tests/scipy.rs`).
//! - A residual evaluation can fail ([`Problem::residual`] returns `false`): handled as SciPy handles non-finite
//!   residuals (the trial is rejected, the radius becomes a quarter of the step).
//! - A Jacobian evaluation can fail (`false` or a non-finite entry): SciPy raises; here the run stops with
//!   [`Status::JacobianFailed`] at the accepted point. A failed factorisation (SciPy raises `LinAlgError`) or
//!   `intersect_trust_region`'s `ValueError` stop the run with [`Status::LinAlg`].
//! - [`Options::max_iter`] caps the outer iterations ([`Status::MaxIter`]; SciPy's TRF has no such cap; the default
//!   is unlimited).
//! - Invalid input (SciPy's `ValueError`s before the first iteration) is an [`InputError`]; SciPy's warnings
//!   (a tolerance below machine epsilon) are not reported.
//! - SciPy's last update of `alpha` in `solve_lsq_trust_region` is not safeguarded and can end slightly below zero
//!   (its step `suf / (s² + alpha)` is still defined); the structured path takes that step by a fixed-point
//!   iteration from the Gauss-Newton step, and hands any `alpha` it cannot take to the dense path.
//! - Not ported: callable losses, `x_scale='jac'`, finite-difference Jacobians, `verbose`.
//!
//! The robust losses (`soft_l1`, `huber`, `cauchy`, `arctan` with `f_scale`) are ported ([`loss`],
//! [`Options::loss`]); without one the path is the linear one, bit for bit as before.
//!
//! [`Options::tr_solver`] = [`TrSolver::Lsmr`] takes SciPy's `tr_solver = "lsmr"` path instead ([`lsmr`]): the
//! Gauss-Newton step by LSMR and the trust-region problem on the plane of it and the gradient, with no
//! factorisation of `J` (each LSMR iteration is one product with `J` and one with `Jᵀ`). The dense solve stays the
//! default. It needs `n >= 2` (SciPy's 2-D subspace; SciPy fails on `n = 1`).
//!
//! The algorithm is SciPy's (BSD-3-Clause, notice in `LICENSE-SciPy`).
//!
//! Entry points: [`least_squares`] and [`least_squares_with_callback`] solve a [`Problem`] with [`Options`] and return
//! a [`Solution`] (or an [`InputError`] for invalid input).
//!
//! # In the workspace
//!
//! Uses `faer` only. Used by `pkt-fit`, whose fits run this solver (`pkt_trf::Structure` and `pkt_trf::TrSolver` are
//! re-exported there). The facade `phoskintime-core` does not re-export it.

#![deny(missing_docs)]

pub mod block;
pub mod common;
pub mod factor;
pub mod jacobi;
pub mod kernels;
pub mod loss;
pub mod lsmr;
pub mod sparse;
mod trf;

pub use loss::{Loss, LossKind};
pub use trf::StepKind;

/// A least-squares problem `min ½ ‖f(x)‖²` with `m` residuals and `n` parameters.
pub trait Problem {
    /// Number of residuals.
    fn m(&self) -> usize;
    /// Number of parameters.
    fn n(&self) -> usize;
    /// Residuals at `x` into `r` (length `m`); `false`: the evaluation failed (treated as non-finite residuals).
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool;
    /// Jacobian at `x` into `j` (row-major `m x n`); `false`: the evaluation failed. The solver asks for it only at
    /// a point whose residuals it has just evaluated (the start or an accepted trial), and with
    /// [`Options::secant`] also at the current point after a rejected trial.
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool;
}

/// Settings (SciPy's defaults: `ftol = xtol = gtol = 1e-8`, `max_nfev = 100 n`, `x_scale = 1`).
#[derive(Debug, Clone)]
pub struct Options {
    /// relative cost-change tolerance (`dF < ftol F` with a gain ratio above 0.25)
    pub ftol: f64,
    /// relative step tolerance (`‖dx‖ < xtol (xtol + ‖x‖)`)
    pub xtol: f64,
    /// scaled-gradient tolerance (`‖g v‖_∞ < gtol`)
    pub gtol: f64,
    /// residual evaluations, the start's included; `None`: `100 n`
    pub max_nfev: Option<usize>,
    /// cap on the outer iterations (not in SciPy; default `usize::MAX`)
    pub max_iter: usize,
    /// characteristic scale per parameter (`None`: ones)
    pub x_scale: Option<Vec<f64>>,
    /// factorisation of the trust-region model (not in SciPy; default [`Structure::Auto`])
    pub structure: Structure,
    /// Secant updates (not in SciPy; default 0, off here; off in pkt-fit's fits by default): with bounds, after an accepted step
    /// whose gain ratio is at least 0.25, up to this many Jacobians in a row are Schubert's sparse secant update of
    /// the last one (per row, on the nonzero pattern of the exact Jacobians so far:
    /// `J_i += (df_i - J_i s) s_i / (s_i . s_i)`) instead of an evaluation; an exact Jacobian follows a rejected or failed trial on an updated one, an update that is not finite,
    /// does not factor or gives no step, and every stop test
    /// (`gtol`, `ftol`, `xtol`) is decided on an exact one: met on an updated Jacobian, it takes an exact one at the
    /// point (after the step, for `ftol` / `xtol`) and goes on.
    pub secant: usize,
    /// the trust-region subproblem: SciPy's `tr_solver` (default [`TrSolver::Exact`])
    pub tr_solver: TrSolver,
    /// SciPy's `loss` and `f_scale` ([`loss`]); `None` (default): `linear`. With a loss, [`Solution::cost`] is the
    /// loss's cost, [`Solution::fun`] stays the plain residuals, and [`Options::secant`] must be 0.
    pub loss: Option<Loss>,
    /// Wall-clock limit of the run in seconds (not in SciPy; sbmlsim's `timeout` of a repeat), from the entry of the
    /// solver; `None` (default) and infinity: none. It is checked before every iteration and every trial step: a run
    /// out of time keeps the point it reached and ends with [`Status::MaxTime`]. A convergence test that holds there
    /// wins.
    pub max_seconds: Option<f64>,
    /// Geodesic acceleration (not in SciPy; default `None`, off; SOLVER_GAPS G-05): a second-order correction of
    /// the trust-region step ([`Geodesic`]). With it the iterates are no longer SciPy's.
    pub geodesic: Option<Geodesic>,
}

/// Geodesic acceleration of the Levenberg-Marquardt / trust-region step ("Improvements to the Levenberg-Marquardt
/// algorithm for nonlinear least-squares minimization", arXiv:1201.5885; "Geodesic acceleration and the
/// small-curvature approximation for nonlinear least squares", arXiv:1207.4999). With `v` the trust-region step
/// and `α` its damping, the acceleration `a` solves the same damped problem with the residuals' second directional
/// derivative `r_vv` in place of the residuals: `(J_augᵀ J_aug + α I) a_h = -D Jᵀ r_vv` (scaled variables, by the
/// factorisation's `s` and `V`); `r_vv ≈ (2/h) ((r(x + h v) - r(x)) / h - J v)`, one more residual evaluation per
/// trial (counted in `nfev`). The trial is `v + a/2` when `2 ‖a_h‖ / ‖v_h‖ <= ratio_max` and it stays inside the
/// trust region (and, with bounds, strictly inside them); else `v`. Applied on the dense factorisation and to
/// trust-region steps only (a structured, sparse or LSMR subproblem, a reflected or a Cauchy step: none); refused
/// with a robust loss or secant updates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geodesic {
    /// finite-difference step along `v`, as a fraction of it (default 0.1, the papers')
    pub h: f64,
    /// largest `2 ‖a‖ / ‖v‖` taken (default 0.75)
    pub ratio_max: f64,
}

impl Default for Geodesic {
    fn default() -> Self {
        Geodesic { h: 0.1, ratio_max: 0.75 }
    }
}

/// SciPy's `tr_solver`: how each outer iteration's trust-region subproblem is solved.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum TrSolver {
    /// `"exact"`: the factorisation of `J_aug` ([`Options::structure`]) and SciPy's `solve_lsq_trust_region`
    #[default]
    Exact,
    /// `"lsmr"` with these `tr_options` ([`lsmr`])
    Lsmr(lsmr::LsmrOptions),
}

impl TrSolver {
    /// `exact` or `lsmr`.
    pub fn name(&self) -> &'static str {
        match self {
            TrSolver::Exact => "exact",
            TrSolver::Lsmr(_) => "lsmr",
        }
    }
    /// The solver with the [`TrSolver::name`] `s`, LSMR with SciPy's default options.
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "exact" => Some(TrSolver::Exact),
            "lsmr" => Some(TrSolver::Lsmr(lsmr::LsmrOptions::default())),
            _ => None,
        }
    }
}

impl Default for Options {
    fn default() -> Self {
        Options {
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: None,
            max_iter: usize::MAX,
            x_scale: None,
            structure: Structure::Auto,
            secant: 0,
            tr_solver: TrSolver::Exact,
            loss: None,
            max_seconds: None,
            geodesic: None,
        }
    }
}

/// How the trust-region model is factored each outer iteration ([`factor`], [`block`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Structure {
    /// from [`sparse::SPARSE_MIN_N`] parameters on the sparse QR when full rank is certain ([`Structure::Sparse`];
    /// owner 2026-12-27); otherwise on the block-angular structure of `J`'s exact zeros when it is worth it (at
    /// least [`block::AUTO_MIN_N`] parameters, two blocks, a flop estimate below a quarter of the dense one) and
    /// full rank is certain; else dense
    #[default]
    Auto,
    /// always dense (the QR of `J_aug` and the SVD of `R`)
    Dense,
    /// on any block structure found whenever full rank is certain, worth it or not (tests and benchmarks)
    Forced,
    /// on faer's sparse QR of `J_aug` ([`sparse`]) whenever full rank is certain, else dense: SciPy's subproblem
    /// and control flow, its arithmetic not bit for bit (for large sparse Jacobians)
    Sparse,
}

impl Structure {
    /// `auto`, `dense`, `forced` or `sparse`.
    pub fn name(self) -> &'static str {
        match self {
            Structure::Auto => "auto",
            Structure::Dense => "dense",
            Structure::Forced => "forced",
            Structure::Sparse => "sparse",
        }
    }
    /// The structure choice with the [`Structure::name`] `s`.
    pub fn from_name(s: &str) -> Option<Self> {
        [Structure::Auto, Structure::Dense, Structure::Forced, Structure::Sparse].into_iter().find(|c| c.name() == s)
    }
}

/// How a run ended. [`Status::code`] is SciPy's `status` where SciPy has one.
#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    /// 0: the evaluation budget `max_nfev` is used up
    MaxNfev,
    /// 1: `gtol` test
    Gtol,
    /// 2: `ftol` test
    Ftol,
    /// 3: `xtol` test
    Xtol,
    /// 4: `ftol` and `xtol` tests
    FtolXtol,
    /// -2: the callback asked to stop
    Callback,
    /// -3 (not SciPy): [`Options::max_iter`] reached
    MaxIter,
    /// -4 (not SciPy, where it raises): the Jacobian at an accepted point failed or is not finite
    JacobianFailed,
    /// -5 (not SciPy, where it raises): the factorisation failed or `intersect_trust_region` was called outside its
    /// domain
    LinAlg(String),
    /// -6 (not SciPy): [`Options::max_seconds`] is used up
    MaxTime,
}

impl Status {
    /// SciPy's status code (negative codes below -2 are this crate's).
    pub fn code(&self) -> i32 {
        match self {
            Status::MaxNfev => 0,
            Status::Gtol => 1,
            Status::Ftol => 2,
            Status::Xtol => 3,
            Status::FtolXtol => 4,
            Status::Callback => -2,
            Status::MaxIter => -3,
            Status::JacobianFailed => -4,
            Status::LinAlg(_) => -5,
            Status::MaxTime => -6,
        }
    }
    /// SciPy's `success` (`status > 0`).
    pub fn success(&self) -> bool {
        self.code() > 0
    }
    /// SciPy's message where SciPy has one.
    pub fn message(&self) -> String {
        match self {
            Status::MaxNfev => "The maximum number of function evaluations is exceeded.".into(),
            Status::Gtol => "`gtol` termination condition is satisfied.".into(),
            Status::Ftol => "`ftol` termination condition is satisfied.".into(),
            Status::Xtol => "`xtol` termination condition is satisfied.".into(),
            Status::FtolXtol => "Both `ftol` and `xtol` termination conditions are satisfied.".into(),
            Status::Callback => "Stopped because `callback` function raised `StopIteration` or returned `True`".into(),
            Status::MaxIter => "The maximum number of iterations is exceeded.".into(),
            Status::JacobianFailed => "The Jacobian evaluation failed at an accepted point.".into(),
            Status::LinAlg(e) => format!("Linear algebra failed: {e}"),
            Status::MaxTime => "The time limit (max_seconds) is reached.".into(),
        }
    }
}

/// The result (SciPy's `OptimizeResult` fields where they exist).
#[derive(Debug, Clone)]
pub struct Solution {
    /// the solution
    pub x: Vec<f64>,
    /// `½ ‖f(x)‖²`
    pub cost: f64,
    /// residuals at `x`
    pub fun: Vec<f64>,
    /// `Jᵀ f` at `x` (after [`Status::JacobianFailed`]: at the last point whose Jacobian was evaluated)
    pub grad: Vec<f64>,
    /// first-order optimality (`‖g v‖_∞` with bounds, `‖g‖_∞` without; after [`Status::JacobianFailed`]: of `grad`)
    pub optimality: f64,
    /// -1 / 0 / 1: lower bound active, free, upper bound active (relative tolerance `xtol`)
    pub active_mask: Vec<i8>,
    /// how the run ended
    pub status: Status,
    /// SciPy's message
    pub message: String,
    /// residual evaluations (the start's included)
    pub nfev: usize,
    /// Jacobian evaluations (the start's included)
    pub njev: usize,
    /// outer iterations
    pub iterations: usize,
    /// trial steps by kind: trust-region, reflected, Cauchy (diagnostics)
    pub step_kinds: [usize; 3],
    /// factorisations on the block structure (diagnostics; [`Options::structure`])
    pub structured_factorizations: usize,
    /// dense factorisations, those after a structured or sparse subproblem solve gave up included (diagnostics)
    pub dense_factorizations: usize,
    /// factorisations on the sparse QR (diagnostics; [`Structure::Sparse`])
    pub sparse_factorizations: usize,
    /// Jacobians that were secant updates ([`Options::secant`]), not evaluations (not in `njev`)
    pub secant_updates: usize,
    /// trials that took the geodesic acceleration ([`Options::geodesic`])
    pub geodesic_steps: usize,
    /// LSMR solves, one per outer iteration ([`TrSolver::Lsmr`]; diagnostics)
    pub lsmr_solves: usize,
    /// LSMR iterations over all solves (diagnostics)
    pub lsmr_iterations: usize,
}

/// The state after an outer iteration (SciPy's `callback` receives `x`, `cost`, `nit`, `nfev`).
pub struct Iterate<'a> {
    /// iterations done
    pub iteration: usize,
    /// residual evaluations so far
    pub nfev: usize,
    /// Jacobian evaluations so far
    pub njev: usize,
    /// current point
    pub x: &'a [f64],
    /// cost at `x`
    pub cost: f64,
}

/// Refused input (SciPy raises `ValueError` before the first iteration).
#[derive(Debug, Clone, PartialEq)]
pub enum InputError {
    /// shapes of `x0`, bounds, `x_scale` or the problem disagree
    Shape(String),
    /// a lower bound is not strictly below its upper bound
    Bounds,
    /// `x0` is outside the bounds (or not a number)
    Infeasible,
    /// `max_nfev` is zero
    MaxNfev,
    /// every tolerance is below machine epsilon
    Tolerances,
    /// `x_scale` has a non-positive or non-finite entry
    XScale,
    /// [`Options::loss`]: `f_scale` not finite and positive, `rows` above the residual count, or secant updates
    Loss(String),
    /// the residuals at the start failed or are not finite
    StartResiduals,
    /// the Jacobian at the start failed or is not finite
    StartJacobian,
}

/// [`least_squares_with_callback`] without a callback.
pub fn least_squares<P: Problem + ?Sized>(
    prob: &mut P,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    o: &Options,
) -> Result<Solution, InputError> {
    least_squares_with_callback(prob, x0, lb, ub, o, &mut |_| false)
}

/// `least_squares(fun, x0, jac, bounds=(lb, ub), method="trf", ftol, xtol, gtol, x_scale, max_nfev,
/// callback)`: checks the input as SciPy does, moves `x0` strictly inside the bounds (`make_strictly_feasible`
/// with `rstep = 1e-10`), evaluates the residuals and the Jacobian there, and runs `trf_no_bounds` if every bound
/// is infinite, else `trf_bounds`. The callback runs after every outer iteration; returning `true` stops the run
/// ([`Status::Callback`]).
pub fn least_squares_with_callback<P: Problem + ?Sized>(
    prob: &mut P,
    x0: &[f64],
    lb: &[f64],
    ub: &[f64],
    o: &Options,
    callback: &mut dyn FnMut(&Iterate) -> bool,
) -> Result<Solution, InputError> {
    let (m, n) = (prob.m(), prob.n());
    if x0.len() != n || lb.len() != n || ub.len() != n {
        return Err(InputError::Shape(format!(
            "x0 {}, lb {}, ub {}, problem n {}",
            x0.len(),
            lb.len(),
            ub.len(),
            n
        )));
    }
    if o.max_nfev == Some(0) {
        return Err(InputError::MaxNfev);
    }
    // not `l >= u`: a NaN bound is refused too
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    let bad = lb.iter().zip(ub).any(|(l, u)| !(l < u));
    if bad {
        return Err(InputError::Bounds);
    }
    if !common::in_bounds(x0, lb, ub) {
        return Err(InputError::Infeasible);
    }
    let scale = match &o.x_scale {
        None => vec![1.0; n],
        Some(s) => {
            if s.len() != n {
                return Err(InputError::Shape(format!("x_scale {} for n {}", s.len(), n)));
            }
            if !s.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(InputError::XScale);
            }
            s.clone()
        }
    };
    if matches!(o.tr_solver, TrSolver::Lsmr(_)) && n < 2 {
        return Err(InputError::Shape(format!("tr_solver lsmr needs n >= 2 (a 2-D subspace), n = {n}")));
    }
    if let Some(l) = &o.loss {
        if !(l.f_scale.is_finite() && l.f_scale > 0.0) {
            return Err(InputError::Loss(format!("f_scale must be finite and > 0, got {}", l.f_scale)));
        }
        if l.rows.is_some_and(|k| k > m) {
            return Err(InputError::Loss(format!("loss rows {} for m {m}", l.rows.unwrap_or(0))));
        }
        if o.secant > 0 {
            return Err(InputError::Loss("secant updates with a robust loss".into()));
        }
    }
    if let Some(gd) = &o.geodesic {
        if o.loss.is_some() || o.secant > 0 {
            return Err(InputError::Loss("geodesic acceleration with a robust loss or secant updates".into()));
        }
        if !(gd.h > 0.0 && gd.h.is_finite() && gd.ratio_max > 0.0 && gd.ratio_max.is_finite()) {
            return Err(InputError::Shape(format!("geodesic h {} and ratio_max {} must be > 0", gd.h, gd.ratio_max)));
        }
    }
    let eps = common::EPS;
    if o.ftol < eps && o.xtol < eps && o.gtol < eps {
        return Err(InputError::Tolerances);
    }
    let mut x0 = x0.to_vec();
    let mut active = vec![0i8; n];
    common::make_strictly_feasible(&mut x0, lb, ub, 1e-10, &mut active);
    let deadline = trf::Deadline::new(o.max_seconds);
    let mut f0 = vec![0.0; m];
    if !prob.residual(&x0, &mut f0) || !f0.iter().all(|v| v.is_finite()) {
        return Err(InputError::StartResiduals);
    }
    let mut j0 = vec![0.0; m * n];
    let okj = prob.jacobian(&x0, &mut j0);
    if !okj || !j0.iter().all(|v| v.is_finite()) {
        return Err(InputError::StartJacobian);
    }
    let st = trf::Start { x0, f0, j0, deadline };
    let unbounded = lb.iter().all(|&l| l == f64::NEG_INFINITY) && ub.iter().all(|&u| u == f64::INFINITY);
    Ok(if unbounded {
        trf::trf_no_bounds(prob, st, &scale, o, callback)
    } else {
        trf::trf_bounds(prob, st, lb, ub, &scale, o, callback)
    })
}
