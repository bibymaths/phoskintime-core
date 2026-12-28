//! Pseudo-arclength continuation (specification §4, §5).
//!
//! The engine is written once against [`DefiningSystem`] and knows nothing
//! about what it is continuing: an equilibrium branch, and later fold, Hopf
//! and periodic-orbit curves, all arrive as the same abstraction.
//!
//! **An iterator, not a loop** (§4.2): [`ContinuationEngine::step`] advances by
//! one point and returns, so a GUI can draw the branch as it grows and stop it
//! at any time — essential in the browser, which has no threads — and the
//! automatic diagram of §8 can suspend one branch while it explores another.
//!
//! Two deviations from the specification's interface, as in the Delphi
//! version: the test functions and `process_singularity` take the tangent as
//! well as x (the fold test function *is* the tangent's parameter component,
//! and the branch-point one is a determinant bordered by it), and
//! `active_parameter_index` names the component of x carrying the parameter,
//! which the engine needs for the requested direction and the bounds.

use std::cell::Cell;

use crate::condensation::{BlockShape, Factorization};
use crate::linalg::{Lu, null_vector, svd_full};
use crate::matrix::{Matrix, dot, norm2, norm_inf};
use crate::newton::{NewtonOptions, NewtonSolver, NonlinearSystem};
use crate::types::*;

// ---- Options (§4.3) -------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct ContinuationOptions {
    /// Step sizes, in arclength.
    pub initial_step: f64,
    pub min_step: f64,
    pub max_step: f64,
    pub step_increase_factor: f64,
    pub step_decrease_factor: f64,
    /// 4 rather than 3: finite-difference Jacobians cost Newton its quadratic
    /// rate but not its accuracy (§3.1).
    pub target_newton_iterations: usize,

    pub max_newton_iterations: usize,
    pub tol_residual: f64,
    pub tol_step: f64,
    pub use_line_search: bool,

    pub max_points: usize,
    pub parameter_min: f64,
    pub parameter_max: f64,
    /// Stop if any component of x exceeds this in magnitude (a blow-up).
    pub state_bound_max: f64,

    pub detect_bifurcations: bool,
    pub bisection_tolerance: f64,
    pub max_bisections: usize,
    pub eigenvalue_zero_tol: f64,
    /// Compute normal-form coefficients at each located bifurcation (§6.4).
    /// Carried for the `bifurcata/1` options record; the coefficients
    /// themselves are milestone M3.
    pub compute_normal_forms: bool,

    /// The angle criterion of §5.1: reject a step whose tangent turns by more
    /// than this, which catches a corrector that has landed on a neighbouring
    /// branch — something the iteration count alone will not reveal.
    pub max_tangent_angle_deg: f64,

    /// Re-mesh every this many accepted points, for a defining system that
    /// has a mesh (a cycle branch; section 7.3); 0 switches it off. Default 3,
    /// AUTO's NADAPT. Other systems ignore it.
    pub adapt_mesh_every: usize,

    /// Factor a collocation Jacobian by condensation (section 7.4): exact,
    /// falling back to the dense LU by itself when a block goes singular. On
    /// by default; the switch exists so the two can be compared.
    pub use_condensation: bool,

    pub predictor: PredictorKind,
    pub corrector: CorrectorKind,
}

impl Default for ContinuationOptions {
    fn default() -> Self {
        Self {
            initial_step: 0.01,
            min_step: 1e-6,
            max_step: 0.1,
            step_increase_factor: 1.3,
            step_decrease_factor: 0.5,
            target_newton_iterations: 4,
            max_newton_iterations: 10,
            tol_residual: 1e-10,
            tol_step: 1e-10,
            use_line_search: true,
            max_points: 1000,
            parameter_min: -1e300,
            parameter_max: 1e300,
            state_bound_max: 1e12,
            detect_bifurcations: true,
            bisection_tolerance: 1e-8,
            max_bisections: 40,
            eigenvalue_zero_tol: 1e-8,
            compute_normal_forms: true,
            max_tangent_angle_deg: 30.0,
            adapt_mesh_every: 3,
            use_condensation: true,
            predictor: PredictorKind::Tangent,
            corrector: CorrectorKind::Palc,
        }
    }
}

// ---- The curve abstraction (§4.1) -------------------------------------------------

/// A continuable object, as a defining system `G(x) = 0` with `G: ℝᴺ → ℝᴺ⁻¹`,
/// so that its solution set is generically a curve. The engine appends the
/// arclength condition.
pub trait DefiningSystem {
    /// N = dim(x).
    fn system_dim(&self) -> usize;

    /// The index within x of the primary continuation parameter.
    fn active_parameter_index(&self) -> usize;

    /// `G(x)`, of length N − 1.
    fn residual(&self, x: &[f64], g: &mut [f64]);

    /// `DG(x)`, resized to (N − 1) × N.
    fn jacobian(&self, x: &[f64], dg: &mut Matrix);

    fn test_function_count(&self) -> usize;

    /// The test functions at x with tangent `tau`; `psi` has
    /// [`test_function_count`](DefiningSystem::test_function_count) entries.
    fn test_functions(&self, x: &[f64], tau: &[f64], psi: &mut [f64]);

    fn test_function_kind(&self, i: usize) -> BifurcationKind;

    /// Called once a zero of test function `i` has been located. `Err` declines
    /// the candidate, with the reason — normal and often right (a cycle
    /// shrinking back onto its equilibrium, a tangent component passing through
    /// zero without the Jacobian becoming singular).
    fn process_singularity(&self, i: usize, x: &[f64], tau: &[f64]) -> Result<BifurcationInfo, String>;

    /// Unpack x for reporting.
    fn decode(&self, x: &[f64]) -> CurvePoint;

    /// Called once per recorded point (the start, then each accepted step),
    /// after it is decoded and before detection runs: never inside a
    /// corrector or a bisection. A system whose residual depends on internal
    /// state that should follow the curve - the borders of a codimension-2
    /// functional - updates it here. Default: nothing.
    fn point_accepted(&self, _x: &[f64]) {}

    /// Re-represent the accepted point on a better discretisation (a cycle
    /// branch re-meshing its orbit, section 7.3): the new x and a reference
    /// tangent interpolated onto it, or `Err(reason)` to leave everything as
    /// it is. The engine then drops the secant, recomputes the tangent from
    /// the reference and re-evaluates the test functions, so the next sign
    /// comparison has both sides in one representation. Called every
    /// `adapt_mesh_every` accepted points, after detection. Default: no mesh.
    fn adapt(&self, _x: &[f64], _tau: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        Err(String::new())
    }

    /// Whether the engine may apply its branch-point tangent rule
    /// (`tangent_through_branch_point`) to this system. Default false: the
    /// rule is for equilibrium branches crossing at simple branch points,
    /// where it was designed and tested. On a cycle branch near its Hopf
    /// point the small orbit sits beside the family of constant solutions,
    /// DG has a second small singular value and the early tangents turn
    /// sharply, so the rule fired with no branch being crossed and sent the
    /// corrector the wrong way (Tyson's cycles stalled after 14 points; with
    /// the rule off they run 150 at two Newton iterations a step, as in
    /// Delphi). Found in M6 step 6.
    fn branch_point_tangent_rule(&self) -> bool {
        false
    }

    /// The block shape of the PALC-augmented Jacobian [DG; tau^T], for a
    /// collocation system (two border columns: period and parameter; the
    /// arclength row last). `None` (the default) factors densely.
    fn block_shape(&self) -> Option<BlockShape> {
        None
    }

    /// pkt-bif: the exact second derivative of the defining system, `D²G(x)[p, q]` (length N − 1), returning
    /// true; false (the default) when the system has none, and branch switching falls back to upstream's stencil.
    fn second_derivative(&self, _x: &[f64], _p: &[f64], _q: &[f64], _out: &mut [f64]) -> bool {
        false
    }
}

impl<T: DefiningSystem + ?Sized> DefiningSystem for &T {
    fn system_dim(&self) -> usize {
        (**self).system_dim()
    }
    fn active_parameter_index(&self) -> usize {
        (**self).active_parameter_index()
    }
    fn residual(&self, x: &[f64], g: &mut [f64]) {
        (**self).residual(x, g)
    }
    fn jacobian(&self, x: &[f64], dg: &mut Matrix) {
        (**self).jacobian(x, dg)
    }
    fn test_function_count(&self) -> usize {
        (**self).test_function_count()
    }
    fn test_functions(&self, x: &[f64], tau: &[f64], psi: &mut [f64]) {
        (**self).test_functions(x, tau, psi)
    }
    fn test_function_kind(&self, i: usize) -> BifurcationKind {
        (**self).test_function_kind(i)
    }
    fn process_singularity(&self, i: usize, x: &[f64], tau: &[f64]) -> Result<BifurcationInfo, String> {
        (**self).process_singularity(i, x, tau)
    }
    fn decode(&self, x: &[f64]) -> CurvePoint {
        (**self).decode(x)
    }
    fn point_accepted(&self, x: &[f64]) {
        (**self).point_accepted(x)
    }
    fn adapt(&self, x: &[f64], tau: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        (**self).adapt(x, tau)
    }
    fn block_shape(&self) -> Option<BlockShape> {
        (**self).block_shape()
    }
    fn branch_point_tangent_rule(&self) -> bool {
        (**self).branch_point_tangent_rule()
    }
    fn second_derivative(&self, x: &[f64], p: &[f64], q: &[f64], out: &mut [f64]) -> bool {
        (**self).second_derivative(x, p, q, out)
    }
}

/// A shared system is a system: an automatic diagram's engines share one
/// equilibrium curve and own their cycle systems across calls (M8). Every
/// method forwards, overrides included.
impl<T: DefiningSystem + ?Sized> DefiningSystem for std::rc::Rc<T> {
    fn system_dim(&self) -> usize {
        (**self).system_dim()
    }
    fn active_parameter_index(&self) -> usize {
        (**self).active_parameter_index()
    }
    fn residual(&self, x: &[f64], g: &mut [f64]) {
        (**self).residual(x, g)
    }
    fn jacobian(&self, x: &[f64], dg: &mut Matrix) {
        (**self).jacobian(x, dg)
    }
    fn test_function_count(&self) -> usize {
        (**self).test_function_count()
    }
    fn test_functions(&self, x: &[f64], tau: &[f64], psi: &mut [f64]) {
        (**self).test_functions(x, tau, psi)
    }
    fn test_function_kind(&self, i: usize) -> BifurcationKind {
        (**self).test_function_kind(i)
    }
    fn process_singularity(&self, i: usize, x: &[f64], tau: &[f64]) -> Result<BifurcationInfo, String> {
        (**self).process_singularity(i, x, tau)
    }
    fn decode(&self, x: &[f64]) -> CurvePoint {
        (**self).decode(x)
    }
    fn point_accepted(&self, x: &[f64]) {
        (**self).point_accepted(x)
    }
    fn adapt(&self, x: &[f64], tau: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        (**self).adapt(x, tau)
    }
    fn block_shape(&self) -> Option<BlockShape> {
        (**self).block_shape()
    }
    fn branch_point_tangent_rule(&self) -> bool {
        (**self).branch_point_tangent_rule()
    }
    fn second_derivative(&self, x: &[f64], p: &[f64], q: &[f64], out: &mut [f64]) -> bool {
        (**self).second_derivative(x, p, q, out)
    }
}

// ---- The augmented system -----------------------------------------------------------

/// The system the corrector actually solves (§5.1):
///
/// ```text
/// G(x) = 0
/// τᵀ(x − x_prev) − Δs = 0
/// ```
///
/// expressed as a [`NonlinearSystem`] so that it goes through the same Newton
/// as everything else (§2.1).
pub struct PalcSystem<'a> {
    pub system: &'a dyn DefiningSystem,
    pub x_prev: &'a [f64],
    pub tau: &'a [f64],
    pub ds: f64,
}

impl NonlinearSystem for PalcSystem<'_> {
    fn dim(&self) -> usize {
        self.system.system_dim()
    }

    fn residual(&self, x: &[f64], r: &mut [f64]) {
        let n = self.dim();
        self.system.residual(x, &mut r[..n - 1]);
        r[n - 1] = (0..n).map(|i| self.tau[i] * (x[i] - self.x_prev[i])).sum::<f64>() - self.ds;
    }

    fn jacobian(&self, x: &[f64], j: &mut Matrix) {
        *j = bordered_jacobian(self.system, x, self.tau);
    }

    fn block_shape(&self) -> Option<BlockShape> {
        self.system.block_shape()
    }
}

/// `[DG(x); borderᵀ]`, N × N. The bordering row keeps it nonsingular at a
/// fold — the whole reason pseudo-arclength is used rather than natural
/// parameter continuation (§5.1).
/// Below this reciprocal condition of [DG; tau^T], check for a branch point.
const BRANCH_POINT_RCOND: f64 = 1e-4;
/// DG's smallest singular value below this fraction of its largest (with two
/// or more rows): a two-dimensional null space, so a branch point.
const BRANCH_POINT_SIGMA: f64 = 1e-4;
/// ... and below this fraction of its value at the previous point: it has
/// collapsed there, which a badly scaled model's never does.
const BRANCH_POINT_COLLAPSE: f64 = 1e-2;
/// The tangent must have turned by more than this (degrees) for the
/// branch-point rule to replace it.
const BRANCH_POINT_TURN_DEG: f64 = 1.0;

fn bordered_jacobian(system: &dyn DefiningSystem, x: &[f64], border: &[f64]) -> Matrix {
    let n = system.system_dim();
    let mut dg = Matrix::zeros(n - 1, n);
    system.jacobian(x, &mut dg);
    Matrix::from_fn(n, n, |i, j| if i < n - 1 { dg[(i, j)] } else { border[j] })
}

// ---- Events --------------------------------------------------------------------------

/// One corrector attempt, rejected ones included: §10.4's trace wants exactly
/// this, because a baseline mismatch is usually explained by the step-size
/// history in the few points before it was noticed.
#[derive(Clone, Debug, PartialEq)]
pub struct Attempt {
    pub point_index: usize,
    pub attempt: usize,
    pub step_size: f64,
    pub iterations: usize,
    pub residual_norm: f64,
    pub accepted: bool,
    pub tangent_angle_deg: f64,
    pub detail: String,
}

/// A test function changed sign, its zero was located, and the defining system
/// declined to call it a bifurcation. Without this, a genuine detection lost to
/// an over-strict guard is indistinguishable from a test function that never
/// fired at all.
#[derive(Clone, Debug, PartialEq)]
pub struct Declined {
    pub index: usize,
    /// The kind the test function would have reported.
    pub kind: BifurcationKind,
    /// The active parameter at the located point.
    pub parameter: f64,
    pub detail: String,
}

type PointCallback = Box<dyn FnMut(&CurvePoint) -> bool>;
type AttemptCallback = Box<dyn FnMut(&Attempt)>;
type DeclinedCallback = Box<dyn FnMut(&Declined)>;

// ---- The engine (§4.2) -----------------------------------------------------------------

pub struct ContinuationEngine<S: DefiningSystem> {
    system: S,
    options: ContinuationOptions,
    newton: NewtonSolver,
    branch: Branch,
    n: usize,

    x: Vec<f64>,
    tau: Vec<f64>,
    secant: Option<Vec<f64>>,
    ds: f64,
    s: f64,
    psi: Vec<f64>,

    initialised: bool,
    terminated: bool,
    last_status: SolveStatus,
    next_bifurcation_id: usize,
    since_mesh_adapt: usize,
    mesh_adaptations: usize,
    last_mesh_detail: String,
    last_predictor: Cell<PredictorKind>,
    last_corrector: Cell<CorrectorKind>,

    on_point: Option<PointCallback>,
    on_attempt: Option<AttemptCallback>,
    on_declined: Option<DeclinedCallback>,
}

/// The sign as −1, 0 or +1 (Delphi's `Sign`, which `f64::signum` is not: it
/// gives ±1 for ±0).
fn sign(v: f64) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn normalise(v: &mut [f64]) -> f64 {
    let norm = norm2(v);
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    norm
}

impl<S: DefiningSystem> ContinuationEngine<S> {
    /// An engine for `system`, recording into a new branch with id 0.
    pub fn new(system: S, options: ContinuationOptions) -> Self {
        Self::with_branch(system, options, Branch::new(0))
    }

    /// An engine recording into `branch` (whose id, parent and origin the
    /// caller has set).
    pub fn with_branch(system: S, options: ContinuationOptions, branch: Branch) -> Self {
        let n = system.system_dim();
        let newton = NewtonSolver::new(NewtonOptions {
            max_iterations: options.max_newton_iterations,
            tol_residual: options.tol_residual,
            tol_step: options.tol_step,
            use_line_search: options.use_line_search,
            use_condensation: options.use_condensation,
            ..NewtonOptions::default()
        });
        let ds = options.initial_step;
        Self {
            system,
            options,
            newton,
            branch,
            n,
            x: Vec::new(),
            tau: Vec::new(),
            secant: None,
            ds,
            s: 0.0,
            psi: Vec::new(),
            initialised: false,
            terminated: false,
            last_status: SolveStatus::ok(),
            next_bifurcation_id: 0,
            since_mesh_adapt: 0,
            mesh_adaptations: 0,
            last_mesh_detail: String::new(),
            last_predictor: Cell::new(PredictorKind::Tangent),
            last_corrector: Cell::new(CorrectorKind::Palc),
            on_point: None,
            on_attempt: None,
            on_declined: None,
        }
    }

    pub fn system(&self) -> &S {
        &self.system
    }

    pub fn options(&self) -> &ContinuationOptions {
        &self.options
    }

    pub fn branch(&self) -> &Branch {
        &self.branch
    }

    pub fn into_branch(self) -> Branch {
        self.branch
    }

    pub fn last_status(&self) -> &SolveStatus {
        &self.last_status
    }

    pub fn current_step_size(&self) -> f64 {
        self.ds
    }

    pub fn arclength(&self) -> f64 {
        self.s
    }

    /// The full unknown vector at the current point.
    pub fn current_x(&self) -> &[f64] {
        &self.x
    }

    /// The unit tangent at the current point.
    pub fn current_tangent(&self) -> &[f64] {
        &self.tau
    }

    /// Which predictor actually ran on the last step: a secant predictor has no
    /// history on the first step and falls back to the tangent.
    pub fn last_predictor_used(&self) -> PredictorKind {
        self.last_predictor.get()
    }

    pub fn last_corrector_used(&self) -> CorrectorKind {
        self.last_corrector.get()
    }

    /// Bifurcation ids are allocated per engine; a caller building a tree of
    /// branches seeds this with a running total to keep them unique.
    /// How many times the system re-meshed during this run.
    pub fn mesh_adaptations(&self) -> usize {
        self.mesh_adaptations
    }

    /// Why the last re-mesh happened or was declined.
    pub fn last_mesh_detail(&self) -> &str {
        &self.last_mesh_detail
    }

    /// Every `adapt_mesh_every` accepted points, offer the system a re-mesh.
    /// The point is recorded and searched for bifurcations by now, so the old
    /// representation has done all it is needed for. What cannot cross a
    /// change of mesh is discarded, not reinterpreted: the secant is dropped,
    /// the tangent recomputed (from the interpolated reference, which keeps
    /// the direction of travel), and the test functions re-evaluated.
    fn maybe_adapt_mesh(&mut self) {
        let every = self.options.adapt_mesh_every;
        if every == 0 {
            return;
        }
        self.since_mesh_adapt += 1;
        if self.since_mesh_adapt < every {
            return;
        }
        self.since_mesh_adapt = 0;
        match self.system.adapt(&self.x, &self.tau) {
            Err(detail) => self.last_mesh_detail = detail,
            Ok((x, tau_ref)) => {
                self.x = x;
                self.secant = None;
                // A failed solve keeps the interpolated tangent: a worse
                // tangent, but a real direction; the next corrector fixes the
                // point regardless.
                self.tau = self.compute_tangent(&self.x, &tau_ref).unwrap_or(tau_ref);
                if self.options.detect_bifurcations {
                    self.system.test_functions(&self.x, &self.tau, &mut self.psi);
                }
                self.mesh_adaptations += 1;
                self.last_mesh_detail = "re-meshed".to_owned();
            }
        }
    }

    pub fn next_bifurcation_id(&self) -> usize {
        self.next_bifurcation_id
    }

    pub fn set_next_bifurcation_id(&mut self, id: usize) {
        self.next_bifurcation_id = id;
    }

    /// Called with every recorded point; returning true aborts the run.
    pub fn on_point(&mut self, f: impl FnMut(&CurvePoint) -> bool + 'static) {
        self.on_point = Some(Box::new(f));
    }

    pub fn on_attempt(&mut self, f: impl FnMut(&Attempt) + 'static) {
        self.on_attempt = Some(Box::new(f));
    }

    pub fn on_declined(&mut self, f: impl FnMut(&Declined) + 'static) {
        self.on_declined = Some(Box::new(f));
    }

    fn sys(&self) -> &dyn DefiningSystem {
        &self.system
    }

    // ---- Tangents ----

    /// Solve `[DG(x); τ_refᵀ] τ = e_N` and normalise. Bordering with the
    /// previous tangent both fixes the scale and selects the direction of
    /// travel, which prevents the reversal that plagues naive implementations
    /// at folds (§5.1).
    fn compute_tangent(&self, x: &[f64], tau_ref: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.compute_tangent_with(x, tau_ref, true)
    }

    /// `through_branch_points`: whether the branch-point rule below may
    /// replace the solve's tangent. Not in location trials: there the
    /// solve's own tangent turning is what reveals a trial that converged
    /// onto the crossing branch (`correct_on_branch`), and the rule's
    /// tangent continuity would hide it (an M8 follow-up: with the rule
    /// firing there, PP2's branch point at 0.6 was located 7.5e-8 off).
    fn compute_tangent_with(&self, x: &[f64], tau_ref: &[f64], through_branch_points: bool) -> Result<Vec<f64>, SolveStatus> {
        let m = bordered_jacobian(self.sys(), x, tau_ref);
        let shape = if self.options.use_condensation { self.system.block_shape() } else { None };
        let (lu, _declined) = Factorization::new(&m, shape);
        if lu.singular() {
            return Err(SolveStatus::fail(SolveCode::SingularJacobian, "the tangent system is singular"));
        }
        let mut e = vec![0.0; self.n];
        e[self.n - 1] = 1.0;
        let mut tau = lu.solve(&e)?;
        if normalise(&mut tau) == 0.0 {
            return Err(SolveStatus::fail(SolveCode::SingularJacobian, "the tangent computation produced a zero vector"));
        }
        // Near a branch point the solve's tangent can swing towards the
        // crossing branch. Step in when the solve is ill-conditioned, the
        // tangent turned, AND DG has a two-dimensional near-null space (see
        // `tangent_through_branch_point`, which is what keeps badly scaled
        // models out: Morris-Lecar and Tyson 2001 are routinely
        // ill-conditioned). At PP2's crossing the turn was 29.6 degrees, just
        // inside the 30-degree acceptance limit. The turn bar was a third of
        // that limit until an M8 follow-up: at a crossing of angle theta the
        // swing towards the other branch is at most about theta, so below 10
        // degrees the rule could never fire while the limit let the swing
        // through (u = 0.1 lambda against u = 0: 182 of 480 starts ended on
        // the wrong branch; with a 1-degree bar, none).
        let turn = dot(&tau, tau_ref).clamp(-1.0, 1.0).acos().to_degrees();
        if through_branch_points
            && self.system.branch_point_tangent_rule()
            && lu.reciprocal_condition() < BRANCH_POINT_RCOND
            && turn > BRANCH_POINT_TURN_DEG
            && let Some(through) = self.tangent_through_branch_point(&m, tau_ref)
        {
            return Ok(through);
        }
        Ok(tau)
    }

    /// At (or within rounding of) a simple branch point DG has a TWO-
    /// dimensional null space, the bordered matrix [DG; tau_ref^T] is
    /// singular, and the solve's tangent is whatever rounding makes it -
    /// often the crossing branch's. Tangent continuity is the remedy: the
    /// previous tangent projected onto that null space, so the curve goes
    /// straight through on the branch it was on. Applied only when DG's
    /// smallest singular value (its (N-1)-th) is tiny AND has collapsed
    /// against its value one step back, so a fold (one-dimensional null
    /// space) or a merely badly scaled problem is left to the ordinary solve.
    ///
    /// Found in M4: a child branch started `initial_step` from its branch
    /// point and stepping back by `initial_step` lands ON the point, and
    /// PP2's fish-only branch then left along the trivial one - the jump the
    /// Delphi baseline `ant_pp2_switch` records. A step that lands within
    /// about a hundredth of a step of the branch point is then accepted
    /// there, a point that satisfies the equations to tolerance (the residual
    /// is quadratic at a crossing) without lying on either curve to more
    /// than that distance.
    fn tangent_through_branch_point(&self, m: &Matrix, tau_ref: &[f64]) -> Option<Vec<f64>> {
        let n = self.n;
        if n < 2 {
            return None;
        }
        let dg = Matrix::from_fn(n - 1, n, |i, j| m[(i, j)]);
        let (_, s, vt) = svd_full(&dg).ok()?;
        if s.len() < n - 1 {
            return None;
        }
        // A two-dimensional null space, by two tests. (1) DG's smallest
        // singular value has COLLAPSED against its value at the point the
        // step came from: a badly scaled model (Morris-Lecar's voltage ~60
        // against a gating variable ~0.01) has a small one all along the
        // branch, with no branch point anywhere, which (2) alone let through
        // once the turn threshold was lowered. The collapse scales as the
        // landing's distance from the branch point over the step (PP2's
        // crossing: 7.1e-6 against 0.049, 1.5e-4), so its bar is looser.
        // (2) M4's: tiny against DG's largest at x. With ONE row (a
        // one-state problem) DG has a single singular value, and (2) compared
        // it with itself and never fired (an M8 follow-up found a
        // transcritical-type child jumping branches): there (1) decides.
        // Equilibrating DG instead of (1) hides a branch point: there a ROW
        // of DG vanishes, and row scaling restores it.
        let mut prev = Matrix::zeros(n - 1, n);
        self.system.jacobian(&self.x, &mut prev);
        let (_, sp, _) = svd_full(&prev).ok()?;
        let collapsed = sp.len() >= n - 1 && s[n - 2] <= BRANCH_POINT_COLLAPSE * sp[n - 2];
        let tiny = n - 1 < 2 || s[n - 2] <= BRANCH_POINT_SIGMA * s[0];
        let two_dimensional = collapsed && tiny;
        if !two_dimensional {
            return None;
        }
        // Rows n-2 and n-1 of V^T span the near-null space.
        let (a, b) = (vt.row(n - 2), vt.row(n - 1));
        let (ca, cb) = (dot(&a, tau_ref), dot(&b, tau_ref));
        let mut tau: Vec<f64> = (0..n).map(|k| ca * a[k] + cb * b[k]).collect();
        (normalise(&mut tau) > 0.0).then_some(tau)
    }

    /// With no previous tangent to border with: the null vector of the
    /// (N − 1) × N Jacobian (§6.1), oriented by the requested direction.
    fn initial_tangent(&self, x: &[f64], direction: i32) -> Result<Vec<f64>, SolveStatus> {
        let mut dg = Matrix::zeros(self.n - 1, self.n);
        self.system.jacobian(x, &mut dg);
        let (mut tau, _) = null_vector(&dg).map_err(|e| SolveStatus::fail(SolveCode::LinAlgError, format!("initial tangent: {}", e.detail)))?;
        let k = self.system.active_parameter_index();
        // If the parameter component is numerically zero the start is already
        // at a fold and the direction is ambiguous: orient by the largest
        // component, so at least the choice is deterministic.
        let k = if tau[k].abs() > 1e-12 {
            k
        } else {
            let largest = norm_inf(&tau);
            tau.iter().position(|v| v.abs() == largest).unwrap_or(k)
        };
        if sign(tau[k]) != sign(direction as f64) {
            tau.iter_mut().for_each(|v| *v = -*v);
        }
        Ok(tau)
    }

    // ---- Prediction and correction ----

    /// The predictor supplies only the initial guess; both kinds hand it to the
    /// same corrector, whose border is always the tangent (§4.3 lists them as
    /// independent settings).
    fn predict(&self, x_prev: &[f64], tau: &[f64], ds: f64) -> Vec<f64> {
        let direction = match (&self.options.predictor, &self.secant) {
            (PredictorKind::Secant, Some(secant)) => {
                self.last_predictor.set(PredictorKind::Secant);
                secant
            }
            _ => {
                self.last_predictor.set(PredictorKind::Tangent);
                tau
            }
        };
        x_prev.iter().zip(direction).map(|(x, d)| x + ds * d).collect()
    }

    /// The PALC corrector: Newton on the augmented system. Returns the point
    /// and the iterations it took.
    fn correct_palc(&self, x_prev: &[f64], tau: &[f64], ds: f64) -> Result<(Vec<f64>, usize), SolveStatus> {
        let mut x = self.predict(x_prev, tau, ds);
        let palc = PalcSystem { system: self.sys(), x_prev, tau, ds };
        let report = self.newton.solve(&palc, &mut x)?;
        Ok((x, report.iterations))
    }

    /// The Moore–Penrose corrector (§5.2): each iteration borders with the
    /// current iterate's tangent and moves orthogonally to it — a Gauss–Newton
    /// step on the underdetermined G(x) = 0, converging to the nearest point on
    /// the curve rather than to a prescribed arclength (Allgower & Georg;
    /// MatCont's default).
    ///
    /// Deliberately not routed through [`NewtonSolver`]: §2.1 objects to two
    /// Newtons solving the same problem, and this one solves a different one,
    /// with a border that moves between iterations. It shares the tolerances
    /// and iteration budget so the two correctors stay comparable.
    fn correct_moore_penrose(&self, x_prev: &[f64], tau: &[f64], ds: f64) -> Result<(Vec<f64>, Vec<f64>, usize), SolveStatus> {
        let n = self.n;
        let o = &self.options;
        let mut x = self.predict(x_prev, tau, ds);
        let mut v = tau.to_vec();
        let mut g = vec![0.0; n - 1];
        let mut iterations = 0;
        let residual = |x: &[f64], g: &mut [f64]| {
            self.system.residual(x, g);
            norm_inf(g)
        };

        for k in 1..=o.max_newton_iterations {
            let residual_norm = residual(&x, &mut g);
            if residual_norm <= o.tol_residual {
                return Ok((x, v, iterations));
            }
            let lu = Lu::new(&bordered_jacobian(self.sys(), &x, &v)).map_err(|e| SolveStatus {
                detail: format!("Moore–Penrose: the bordered system is singular at iteration {k} ({})", e.detail),
                iterations,
                residual_norm,
                ..e
            })?;
            // [DG; vᵀ] δ = [−G; 0]: the zero makes the correction orthogonal to v.
            let mut rhs: Vec<f64> = g.iter().map(|v| -v).collect();
            rhs.push(0.0);
            let delta = lu.solve(&rhs)?;
            let step_norm = norm_inf(&delta);
            x.iter_mut().zip(&delta).for_each(|(x, d)| *x += d);
            iterations += 1;

            // Refresh the tangent from the same factorisation, keeping its orientation.
            let mut e = vec![0.0; n];
            e[n - 1] = 1.0;
            if let Ok(mut t) = lu.solve(&e)
                && normalise(&mut t) > 0.0
            {
                if dot(&t, &v) < 0.0 {
                    t.iter_mut().for_each(|c| *c = -*c);
                }
                v = t;
            }

            if step_norm <= o.tol_step {
                let residual_norm = residual(&x, &mut g);
                if residual_norm <= o.tol_residual.sqrt() {
                    return Ok((x, v, iterations));
                }
                return Err(SolveStatus {
                    code: SolveCode::NotConverged,
                    detail: format!("Moore–Penrose: the step collapsed to {step_norm:.3e} but the residual is still {residual_norm:.3e}"),
                    iterations,
                    residual_norm,
                });
            }
        }
        let residual_norm = residual(&x, &mut g);
        Err(SolveStatus {
            code: SolveCode::MaxIterations,
            detail: format!(
                "Moore–Penrose: {} iterations exhausted, residual {residual_norm:.3e} (tolerance {:.3e})",
                o.max_newton_iterations, o.tol_residual
            ),
            iterations: o.max_newton_iterations,
            residual_norm,
        })
    }

    /// One entry point for both correctors: the new point, its tangent, and the
    /// iterations taken.
    fn correct_and_tangent(&self, x_prev: &[f64], tau: &[f64], ds: f64) -> Result<(Vec<f64>, Vec<f64>, usize), SolveStatus> {
        match self.options.corrector {
            CorrectorKind::MoorePenrose => {
                self.last_corrector.set(CorrectorKind::MoorePenrose);
                self.correct_moore_penrose(x_prev, tau, ds)
            }
            CorrectorKind::Palc => {
                self.last_corrector.set(CorrectorKind::Palc);
                let (x, iterations) = self.correct_palc(x_prev, tau, ds)?;
                let tau_new = self.compute_tangent(&x, tau).map_err(|e| SolveStatus { iterations, ..e })?;
                Ok((x, tau_new, iterations))
            }
        }
    }

    // ---- Scaling ----

    /// Scale the corrector by the row norms of DG (§6.1). Not by the residual:
    /// the starting point is on the curve and G is already zero there. Row
    /// equilibration makes each equation's sensitivity comparable, which is
    /// what the convergence test needs — without it a model whose rate laws
    /// differ by orders of magnitude is judged by its largest one alone, and
    /// driving that to an absolute 1e-10 can demand more digits than the
    /// arithmetic has.
    fn set_typical_from_jacobian(&mut self, x: &[f64]) {
        let n = self.n;
        let mut dg = Matrix::zeros(n - 1, n);
        self.system.jacobian(x, &mut dg);
        let mut typical: Vec<f64> = (0..n - 1).map(|row| (0..n).fold(0.0f64, |m, col| m.max(dg[(row, col)].abs()))).collect();
        let biggest = typical.iter().fold(0.0f64, |m, v| m.max(*v));
        if biggest <= 0.0 {
            return; // a zero Jacobian says nothing; leave the defaults
        }
        // A numerically empty row must not become a near-zero divisor.
        typical.iter_mut().for_each(|v| *v = v.max(biggest * 1e-10));
        // The arclength row is already O(1) in the units of the step; scaling it
        // by a Jacobian row norm would compare an arclength with a reaction rate.
        typical.push(1.0);
        self.newton.set_typical_f(typical);
    }

    // ---- Initialise and step ----

    /// Correct `x0` onto the curve, compute the initial tangent and record the
    /// first point. `direction` is +1 or −1: the sign of the tangent's
    /// parameter component.
    pub fn initialise(&mut self, x0: &[f64], direction: i32) -> Result<(), SolveStatus> {
        if x0.len() != self.n {
            let status = SolveStatus::fail(SolveCode::InvalidInput, format!("initialise: x0 has length {}, the system dimension is {}", x0.len(), self.n));
            self.last_status = status.clone();
            return Err(status);
        }
        let mut x = x0.to_vec();
        // Correct onto the curve with the arclength row disabled (a zero border
        // and step): the augmented matrix is then singular, and the
        // Levenberg–Marquardt fallback solves G = 0 in the least-squares sense.
        // In practice x0 comes from a steady-state solve and is already on the
        // curve; this is a safety net. If x is still well off the curve there
        // is nothing to continue: an error, not a branch of one point that is
        // not a solution (which this once started, judging the start by its
        // tangent alone; M8 found a diagram calling that "complete"). "Well
        // off" is the looser acceptance the corrector uses when its step
        // collapses, sqrt(tol_residual) scaled, so only a start clearly off
        // the curve is refused. Unscaled, the two cycle-curve baselines'
        // starts (located points handed on) read 4e-10 and 8e-6 against
        // 1e-10 and needed it; scaled, both now pass the full tolerance and
        // no test here needs the margin. Kept as a guard for a start that is
        // close but not correctable to the full tolerance by the
        // least-squares fallback in the iterations allowed.
        // Scaled as every later step is (by DG's row norms): unscaled, a start
        // on the curve to rounding in a model with rates of 1e12 reads 4e-4.
        self.set_typical_from_jacobian(x0);
        let zero = vec![0.0; self.n];
        if let Err(e) = self.newton.solve(&PalcSystem { system: self.sys(), x_prev: x0, tau: &zero, ds: 0.0 }, &mut x)
            && !(e.residual_norm.is_finite() && e.residual_norm <= self.options.tol_residual.sqrt())
        {
            let status = SolveStatus { detail: format!("the starting point could not be corrected onto the curve: {}", e.detail), ..e };
            self.last_status = status.clone();
            return Err(status);
        }

        let tau = match self.initial_tangent(&x, direction) {
            Ok(t) => t,
            Err(e) => {
                self.last_status = e.clone();
                return Err(e);
            }
        };
        self.start_at(x, tau);
        Ok(())
    }

    /// Start at `x0`, which must already lie on the curve, with a KNOWN
    /// tangent `tau0` (normalised here): no correction and no null-vector
    /// tangent. For a start where both of those are unreliable. A cycle branch
    /// grown from a Hopf point is the case: there a small cycle sits beside
    /// the family of constant orbits, DG has two small singular values, the
    /// null-vector tangent can be the constant family's (pure period), and the
    /// least-squares correction of a predicted circle can land beside it -
    /// the catalytic oscillator's branch then never left its first point.
    /// Started AT the Hopf point (the constant orbit, exactly on the curve)
    /// with the predicted orbit's shape as the tangent, the first arclength
    /// hyperplane excludes every constant orbit (AUTO's start).
    pub fn initialise_with_tangent(&mut self, x0: &[f64], tau0: &[f64]) -> Result<(), SolveStatus> {
        if x0.len() != self.n || tau0.len() != self.n {
            let status = SolveStatus::fail(SolveCode::InvalidInput, format!("initialise: x0 and tau0 have lengths {} and {}, the system dimension is {}", x0.len(), tau0.len(), self.n));
            self.last_status = status.clone();
            return Err(status);
        }
        let mut tau = tau0.to_vec();
        if normalise(&mut tau) == 0.0 {
            let status = SolveStatus::fail(SolveCode::InvalidInput, "initialise: the given tangent is zero");
            self.last_status = status.clone();
            return Err(status);
        }
        self.start_at(x0.to_vec(), tau);
        Ok(())
    }

    /// Adopt a starting point and tangent: scaling, step, test functions and
    /// the first recorded point.
    fn start_at(&mut self, x: Vec<f64>, tau: Vec<f64>) {
        self.set_typical_from_jacobian(&x);

        self.x = x;
        self.tau = tau;
        self.s = 0.0;
        self.ds = self.options.initial_step;
        // No previous point: a secant predictor falls back to the tangent.
        self.secant = None;
        self.psi = vec![0.0; self.system.test_function_count()];
        if self.options.detect_bifurcations {
            self.system.test_functions(&self.x, &self.tau, &mut self.psi);
        }
        self.initialised = true;
        self.terminated = false;
        self.last_status = SolveStatus::ok();
        // An abort requested on the very first point takes effect at the first step.
        if self.record_point(0.0, 0) {
            self.terminate(TerminationReason::UserAborted, "");
        }
    }

    fn terminate(&mut self, reason: TerminationReason, detail: &str) {
        self.branch.termination = reason;
        self.branch.termination_detail = detail.to_owned();
        self.terminated = true;
    }

    /// Advance by one point.
    pub fn step(&mut self) -> StepResult {
        if !self.initialised {
            self.last_status = SolveStatus::fail(SolveCode::InvalidInput, "step: the engine has not been initialised");
            return StepResult::Failed;
        }
        if self.terminated {
            return StepResult::Converged;
        }
        if self.branch.points.len() >= self.options.max_points {
            self.terminate(TerminationReason::MaxPoints, "");
            return StepResult::Converged;
        }

        let min_cos = self.options.max_tangent_angle_deg.to_radians().cos();
        let mut attempt = 0;
        let (x_new, tau_new, iterations) = loop {
            attempt += 1;
            let mut angle = 0.0;
            let outcome = self.correct_and_tangent(&self.x, &self.tau, self.ds).and_then(|(x, t, it)| {
                // A corrector that converged onto a DIFFERENT branch usually does
                // so in a normal number of iterations; only the tangent turning
                // reveals it.
                let cos = dot(&self.tau, &t);
                angle = cos.clamp(-1.0, 1.0).acos().to_degrees();
                if cos >= min_cos {
                    Ok((x, t, it))
                } else {
                    Err(SolveStatus {
                        code: SolveCode::NotConverged,
                        detail: format!("the tangent turned by {angle:.1} degrees, limit {:.1}", self.options.max_tangent_angle_deg),
                        iterations: it,
                        residual_norm: 0.0,
                    })
                }
            });
            if let Some(f) = self.on_attempt.as_mut() {
                let (iterations, residual_norm, detail) = match &outcome {
                    Ok((_, _, it)) => (*it, 0.0, String::new()),
                    Err(e) => (e.iterations, e.residual_norm, e.detail.clone()),
                };
                f(&Attempt {
                    point_index: self.branch.points.len(),
                    attempt,
                    step_size: self.ds,
                    iterations,
                    residual_norm,
                    accepted: outcome.is_ok(),
                    tangent_angle_deg: angle,
                    detail,
                });
            }
            match outcome {
                Ok(accepted) => break accepted,
                Err(status) => {
                    // Halve and retry from the same point (§5.1).
                    self.ds *= self.options.step_decrease_factor;
                    if self.ds.abs() < self.options.min_step {
                        self.terminate(TerminationReason::StepTooSmall, &status.detail);
                        self.last_status = status;
                        return StepResult::Failed;
                    }
                }
            }
        };

        // Accepted.
        let x_prev = std::mem::replace(&mut self.x, x_new);
        let tau_prev = std::mem::replace(&mut self.tau, tau_new);
        let mut secant: Vec<f64> = self.x.iter().zip(&x_prev).map(|(a, b)| a - b).collect();
        self.secant = (normalise(&mut secant) > 0.0).then_some(secant);
        let s_prev = self.s;
        self.s += self.ds.abs();

        let psi_prev = self.psi.clone();
        if self.options.detect_bifurcations {
            self.system.test_functions(&self.x, &self.tau, &mut self.psi);
        }
        let abort = self.record_point(self.ds, iterations);
        if self.options.detect_bifurcations {
            let psi = self.psi.clone();
            self.detect_and_locate(&x_prev, &tau_prev, &psi_prev, &psi, self.ds, s_prev);
        }

        if abort {
            self.terminate(TerminationReason::UserAborted, "");
            return StepResult::Converged;
        }
        if let Some(reason) = self.out_of_bounds() {
            self.terminate(reason, "");
            return StepResult::Boundary;
        }

        self.maybe_adapt_mesh();

        // Step adaptation (§5.1).
        if iterations <= self.options.target_newton_iterations {
            self.ds = (self.ds.abs() * self.options.step_increase_factor).min(self.options.max_step) * self.ds.signum();
        }
        StepResult::Ok
    }

    /// Step until the branch ends; returns the last result.
    pub fn run(&mut self) -> StepResult {
        loop {
            let result = self.step();
            if result != StepResult::Ok {
                return result;
            }
        }
    }

    fn out_of_bounds(&self) -> Option<TerminationReason> {
        let p = self.x[self.system.active_parameter_index()];
        if p < self.options.parameter_min || p > self.options.parameter_max {
            return Some(TerminationReason::ParameterBound);
        }
        if self.x.iter().any(|v| v.is_nan() || v.abs() > self.options.state_bound_max) {
            return Some(TerminationReason::StateBound);
        }
        None
    }

    /// Record the current point; true if the callback asked to abort.
    fn record_point(&mut self, ds: f64, iterations: usize) -> bool {
        let mut p = self.system.decode(&self.x);
        p.s = self.s;
        p.step_size = ds;
        p.newton_iterations = iterations;
        if self.options.detect_bifurcations {
            p.test_functions = self.psi.clone();
        }
        let abort = self.on_point.as_mut().is_some_and(|f| f(&p));
        self.branch.add_point(p);
        self.system.point_accepted(&self.x);
        abort
    }

    // ---- Detection and location (§6.3) ----

    fn detect_and_locate(&mut self, x_a: &[f64], tau_a: &[f64], psi_a: &[f64], psi_b: &[f64], ds: f64, s_a: f64) {
        for i in 0..psi_a.len() {
            // Exact zeros at an endpoint are skipped deliberately: they recur at
            // the next step and would be reported twice.
            if psi_a[i] == 0.0 || psi_b[i] == 0.0 {
                continue;
            }
            if sign(psi_a[i]) != sign(psi_b[i]) {
                self.refine_and_locate(i, x_a, tau_a, psi_a[i], psi_b[i], ds, s_a);
            }
        }
    }

    /// Walk the bracket again in short genuine continuation steps before
    /// bisecting.
    ///
    /// Bisection predicts from one end along a fixed tangent and corrects. Near
    /// a branch point the corrector fails on exactly the trials closest to the
    /// zero, so bisection falls back to the nearest trial that did correct —
    /// and how near that is scales with the bracket it started from. Every test
    /// function is built on the tangent, too, so a zero found at the maximum
    /// step inherits that step's error. Each level here shortens the bracket
    /// eightfold with real steps, each with its own tangent: on MatCont's Lab 2
    /// this took the branch point from 1.2% out to nine figures.
    #[allow(clippy::too_many_arguments)]
    fn refine_and_locate(&mut self, index: usize, x_a: &[f64], tau_a: &[f64], psi_lo: f64, mut psi_hi: f64, ds_hi: f64, s_a: f64) {
        const SUBDIVISIONS: usize = 8;
        const MAX_LEVELS: usize = 3;
        let mut anchor = x_a.to_vec();
        let mut anchor_tau = tau_a.to_vec();
        let mut anchor_s = s_a;
        let mut psi_anchor = psi_lo;
        let mut length = ds_hi;
        let mut psi = vec![0.0; self.system.test_function_count()];

        for _ in 0..MAX_LEVELS {
            // Below the corrector's own step tolerance there is nothing to gain.
            if length.abs() <= 8.0 * self.options.min_step {
                break;
            }
            let sub = length / SUBDIVISIONS as f64;
            let mut found = false;
            for _ in 0..SUBDIVISIONS {
                // A corrector failure inside the bracket is itself the sign that
                // the zero is near: stop and bisect what has been narrowed.
                let Some((x, tau)) = self.correct_on_branch(&anchor, &anchor_tau, sub) else {
                    break;
                };
                self.system.test_functions(&x, &tau, &mut psi);
                let next = psi[index];
                if next != 0.0 && psi_anchor != 0.0 && sign(next) != sign(psi_anchor) {
                    psi_hi = next;
                    length = sub;
                    found = true;
                    break;
                }
                anchor = x;
                anchor_tau = tau;
                anchor_s += sub.abs();
                psi_anchor = next;
            }
            if !found {
                break;
            }
        }
        self.locate_by_bisection(index, &anchor, &anchor_tau, psi_anchor, psi_hi, length, anchor_s);
    }

    /// A PALC correction and its tangent for a location trial, or `None` if the
    /// corrector fails or the tangent turns by more than the step's angle limit.
    ///
    /// The angle test is the one each step already applies (§5.1), and a
    /// location needs it more: near a branch point both crossing branches meet
    /// the arclength hyperplane, and a trial that converges onto the other one
    /// sits at a small |ψ| and wins the bisection. A safeguard the Delphi
    /// version lacks: on PP2's fish-only branch, where it crosses the trivial
    /// one at p1 = 0.6, a corrector without its row scaling did exactly this
    /// and reported the branch point at 0.5961 — a point on the trivial branch.
    fn correct_on_branch(&self, x_a: &[f64], tau_a: &[f64], ds: f64) -> Option<(Vec<f64>, Vec<f64>)> {
        let (x, _) = self.correct_palc(x_a, tau_a, ds).ok()?;
        let tau = self.compute_tangent_with(&x, tau_a, false).ok()?;
        (dot(&tau, tau_a) >= self.options.max_tangent_angle_deg.to_radians().cos()).then_some((x, tau))
    }

    #[allow(clippy::too_many_arguments)]
    fn locate_by_bisection(&mut self, index: usize, x_a: &[f64], tau_a: &[f64], mut psi_lo: f64, _psi_hi: f64, ds_hi: f64, s_a: f64) {
        let (mut lo, mut hi) = (0.0, ds_hi);
        let mut psi = vec![0.0; self.system.test_function_count()];
        // Track the best point actually reached rather than trusting the last
        // midpoint: near a branch point the corrector fails on exactly the
        // trials closest to the zero.
        let mut best_x = x_a.to_vec();
        let mut best_tau = tau_a.to_vec();
        let mut best_abs = psi_lo.abs();
        let mut best_s = 0.0;
        let mut have_best = false;

        for _ in 0..self.options.max_bisections {
            let mid = 0.5 * (lo + hi);
            let Some((x_mid, tau_mid)) = self.correct_on_branch(x_a, tau_a, mid) else {
                // Cannot correct here, or landed on another branch: narrow
                // towards the side we came from.
                hi = mid;
                continue;
            };
            self.system.test_functions(&x_mid, &tau_mid, &mut psi);
            let at_mid = psi[index];
            if !have_best || at_mid.abs() < best_abs {
                best_x = x_mid;
                best_tau = tau_mid;
                best_abs = at_mid.abs();
                best_s = mid;
                have_best = true;
            }
            if at_mid.abs() < self.options.bisection_tolerance {
                break;
            }
            if sign(at_mid) == sign(psi_lo) {
                lo = mid;
                psi_lo = at_mid;
            } else {
                hi = mid;
            }
            if hi - lo < self.options.bisection_tolerance * ds_hi.max(1.0) {
                break;
            }
        }

        match self.system.process_singularity(index, &best_x, &best_tau) {
            Ok(mut info) => {
                // The tangent we arrived on: at a branch point two curves cross,
                // and which one to switch onto is defined by which one we came
                // in along. Only the engine knows it. The trials' tangents are
                // the plain solve's (see `compute_tangent_with`), which AT a
                // branch point is whatever rounding makes it: the arrival is
                // recorded through the branch-point rule (tangent continuity),
                // so the switcher and the diagram's retrace check read the
                // branch's own direction.
                info.point.tangent = self.compute_tangent(&best_x, tau_a).unwrap_or(best_tau);
                info.point.raw_x = best_x;
                info.id = self.next_bifurcation_id;
                self.next_bifurcation_id += 1;
                info.branch_id = self.branch.id;
                info.point.s = s_a + best_s.abs();
                // Test functions are built on the tangent, so a point located
                // at the maximum step is only as accurate as that step.
                info.point.step_size = ds_hi.abs();
                if ds_hi.abs() >= 0.99 * self.options.max_step {
                    info.detail.push_str(&format!(
                        "  [located while stepping at the maximum step size ({:.3}), so its position is only as accurate as that step; \
                         re-run with a smaller maxStep to sharpen it]",
                        ds_hi.abs()
                    ));
                }
                self.branch.add_bifurcation(info);
            }
            Err(detail) => {
                if let Some(f) = self.on_declined.as_mut() {
                    f(&Declined {
                        index,
                        kind: self.system.test_function_kind(index),
                        parameter: best_x[self.system.active_parameter_index()],
                        detail,
                    });
                }
            }
        }
    }
}
