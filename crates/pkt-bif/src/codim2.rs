//! Codimension-2 continuation (specification section 6.6, milestone M4).
//!
//! This module starts with the piece everything else stands on: the scalar
//! functional g whose vanishing marks a fold, obtained from a bordered solve
//! rather than from a determinant.
//!
//! **Why a bordered functional.** A fold is where F_u is singular. det(F_u)
//! scales like the product of the eigenvalues, so it underflows for a stiff
//! model and its size says nothing about how near the fold is. The minimally
//! augmented alternative solves
//!
//! ```text
//! [ A   w ] [ phi ]   [ 0 ]
//! [ v'  0 ] [  g  ] = [ 1 ],     A = F_u,
//! ```
//!
//! with fixed borders v, w. The bordered matrix stays nonsingular where A goes
//! singular, so g is smooth through the fold and zero there. A fold curve is
//! then F = 0, g = 0: dimension n+2, against 2n+2 for the standard augmented
//! system.
//!
//! **The gradient** (Kuznetsov section 10.4.2, the specification's "single
//! most error-prone derivation in the library"). Differentiating the bordered
//! system with v and w fixed, and pairing with (psi, .), the solution of the
//! TRANSPOSED bordered system with the same right-hand side (0, 1):
//!
//! ```text
//! dg/dx_j = -psi' (dA/dx_j) phi
//! ```
//!
//! For a state component (dA/du_j) phi = B(e_j, phi), so
//! `(g_u)_j = -<psi, B(e_j, phi)>`: n B-form evaluations. For a parameter the
//! mixed derivative (dA/dlambda_m) phi is taken by central differences of the
//! problem's own Jacobian, two evaluations per parameter.
//!
//! Both gradients also exist by central differences of g itself
//! ([`BorderedFunctional::gradient_u_by_fd`],
//! [`BorderedFunctional::gradient_lambda_by_fd`]): slower, less accurate, and
//! a structurally different computation, so the tests can hold the closed
//! forms against them.
//!
//! **The borders are part of g.** Change them and g changes. A continuation
//! re-borders on the current phi and psi as it goes (Govaerts: the null
//! vectors are the borders that keep the bordered matrix best conditioned),
//! and must never mix values or gradients computed under different borders.

use std::cell::{Cell, RefCell};

use crate::bialternate::{bialternate, bialternate_dim, hopf_test_function, is_hopf_spectrum, is_neutral_saddle_spectrum};
use crate::bordered::{BorderedSolver, DirectBordered};
use crate::continuation::{ContinuationOptions, DefiningSystem};
use crate::derivatives::FdDirectional;
use crate::complex::Complex;
use crate::linalg::{eigenvalues, normalised_determinant, null_vector, unstable_dimension};
use crate::normal_forms::{HopfCoefficients, NormalFormCalculator};
use crate::matrix::{Matrix, dot, norm2};
use crate::problem::BifurcationProblem;
use crate::types::{BifurcationInfo, BifurcationKind, Confidence, CurvePoint, SolveCode, SolveStatus};

/// Relative step for the finite-difference paths: the parameter derivative of
/// the Jacobian and the reference gradients of g. Absolute below magnitude 1.
pub const DEFAULT_REL_STEP: f64 = 1e-6;

fn step_for(value: f64, relative_step: f64) -> f64 {
    relative_step * value.abs().max(1.0)
}

fn normalised(v: &[f64]) -> Option<Vec<f64>> {
    let norm = norm2(v);
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    Some(v.iter().map(|x| x / norm).collect())
}

/// The primal and transposed bordered solves with right-hand side (0, 1):
/// `[M w; v' 0] (phi, g) = (0, 1)` and `[M' v; w' 0] (psi, g') = (0, 1)`.
/// Returns (phi, psi, g, g'); g = g' in exact arithmetic.
fn bordered_pair(solver: &mut DirectBordered, m: &Matrix, v: &[f64], w: &[f64]) -> Result<(Vec<f64>, Vec<f64>, f64, f64), SolveStatus> {
    let zero = vec![0.0; m.rows()];
    let primal = solver.solve(m, w, v, 0.0, &zero, 1.0).map_err(|e| {
        SolveStatus::fail(e.code, format!("the bordered system is singular with these borders: {}. Re-border on the current null vectors.", e.detail))
    })?;
    let dual = solver
        .solve(&m.transpose(), v, w, 0.0, &zero, 1.0)
        .map_err(|e| SolveStatus::fail(e.code, format!("the transposed bordered system is singular with these borders: {}", e.detail)))?;
    Ok((primal.x, dual.x, primal.y, dual.y))
}

/// The bordered functional g of section 6.6, with its gradients.
///
/// One instance is bound to one problem and carries its own borders.
pub struct BorderedFunctional<P: BifurcationProblem> {
    problem: P,
    n: usize,
    solver: DirectBordered,
    v: Vec<f64>,
    w: Vec<f64>,
    phi: Vec<f64>,
    psi: Vec<f64>,
    g: f64,
    dual_g: f64,
    have_last: bool,
    /// Relative step for the finite-difference paths.
    pub relative_step: f64,
    /// Relative step of the five-point stencil behind the B-form.
    pub derivative_step: f64,
}

impl<P: BifurcationProblem> BorderedFunctional<P> {
    /// Borders default to e_0 for both: legal, and deliberately not clever. A
    /// continuation should set them from the null vectors.
    pub fn new(problem: P) -> Result<Self, SolveStatus> {
        let n = problem.state_dim();
        if n == 0 {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, "bordered functional: the state dimension is zero"));
        }
        let mut e0 = vec![0.0; n];
        e0[0] = 1.0;
        Ok(Self {
            problem,
            n,
            solver: DirectBordered::new(),
            v: e0.clone(),
            w: e0,
            phi: Vec::new(),
            psi: Vec::new(),
            g: 0.0,
            dual_g: 0.0,
            have_last: false,
            relative_step: DEFAULT_REL_STEP,
            derivative_step: crate::derivatives::DEFAULT_RELATIVE_STEP,
        })
    }

    pub fn problem(&self) -> &P {
        &self.problem
    }

    pub fn state_dim(&self) -> usize {
        self.n
    }

    /// Set the borders: v borders the primal system (it must not be orthogonal
    /// to phi), w the transposed one (not orthogonal to psi).
    pub fn set_borders(&mut self, v: &[f64], w: &[f64]) -> Result<(), SolveStatus> {
        if v.len() != self.n || w.len() != self.n {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("bordered functional: expected two borders of length {}, got {} and {}", self.n, v.len(), w.len()),
            ));
        }
        self.v = v.to_vec();
        self.w = w.to_vec();
        self.have_last = false;
        Ok(())
    }

    /// Borders from a right null vector q and a left null vector p, normalised.
    pub fn set_borders_from_null_vectors(&mut self, q: &[f64], p: &[f64]) -> Result<(), SolveStatus> {
        let v = normalised(q).ok_or_else(|| SolveStatus::fail(SolveCode::InvalidInput, "bordered functional: the null vector q is zero"))?;
        let w = normalised(p).ok_or_else(|| SolveStatus::fail(SolveCode::InvalidInput, "bordered functional: the adjoint vector p is zero"))?;
        self.set_borders(&v, &w)
    }

    /// g at (u, lambda), with phi and psi kept for [`phi`](Self::phi),
    /// [`psi`](Self::psi) and the gradients. An error means the bordered
    /// matrix itself is singular: the borders are a bad choice here, not
    /// that anything is wrong with u.
    pub fn evaluate(&mut self, u: &[f64], lambda: &[f64]) -> Result<f64, SolveStatus> {
        self.have_last = false;
        let mut a = Matrix::zeros(self.n, self.n);
        self.problem.jacobian(u, lambda, &mut a);
        let (phi, psi, g, dual_g) = bordered_pair(&mut self.solver, &a, &self.v, &self.w)?;
        self.phi = phi;
        self.psi = psi;
        self.g = g;
        self.dual_g = dual_g;
        self.have_last = true;
        Ok(self.g)
    }

    /// dg/du in closed form, `(g_u)_j = -<psi, B(e_j, phi)>`. Evaluates g at
    /// (u, lambda) first rather than trusting an earlier call.
    pub fn gradient_u(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.evaluate(u, lambda)?;
        let mut fd = FdDirectional::new(&self.problem);
        fd.relative_step = self.derivative_step;
        let mut e = vec![0.0; self.n];
        let mut gu = vec![0.0; self.n];
        for j in 0..self.n {
            e[j] = 1.0;
            gu[j] = -dot(&self.psi, &fd.b(u, lambda, &e, &self.phi));
            e[j] = 0.0;
        }
        Ok(gu)
    }

    /// dg/dlambda, `-psi' (dA/dlambda_m) phi`, with dA/dlambda_m by central
    /// differences of the problem's Jacobian. One entry per parameter.
    pub fn gradient_lambda(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.evaluate(u, lambda)?;
        let mut a = Matrix::zeros(self.n, self.n);
        let mut gl = vec![0.0; lambda.len()];
        // pkt-bif: dA/dlambda_m exact where the problem's is.
        if self.problem.exact_derivatives() {
            for m in 0..lambda.len() {
                self.problem.jacobian_parameter_derivative(u, lambda, m, &mut a);
                gl[m] = -dot(&self.psi, &a.mul_vec(&self.phi));
            }
            return Ok(gl);
        }
        let mut l = lambda.to_vec();
        for m in 0..lambda.len() {
            let h = step_for(lambda[m], self.relative_step);
            l[m] = lambda[m] + h;
            self.problem.jacobian(u, &l, &mut a);
            let plus = a.mul_vec(&self.phi);
            l[m] = lambda[m] - h;
            self.problem.jacobian(u, &l, &mut a);
            let minus = a.mul_vec(&self.phi);
            l[m] = lambda[m];
            let da_phi: Vec<f64> = plus.iter().zip(&minus).map(|(p, q)| (p - q) / (2.0 * h)).collect();
            gl[m] = -dot(&self.psi, &da_phi);
        }
        Ok(gl)
    }

    /// dg/du by central differences of g: the independent reference for
    /// [`gradient_u`](Self::gradient_u). Leaves phi and psi from the last
    /// shifted evaluation.
    pub fn gradient_u_by_fd(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        let mut x = u.to_vec();
        let mut gu = vec![0.0; self.n];
        for j in 0..self.n {
            let h = step_for(u[j], self.relative_step);
            x[j] = u[j] + h;
            let gp = self.evaluate(&x, lambda)?;
            x[j] = u[j] - h;
            let gm = self.evaluate(&x, lambda)?;
            x[j] = u[j];
            gu[j] = (gp - gm) / (2.0 * h);
        }
        Ok(gu)
    }

    /// dg/dlambda by central differences of g.
    pub fn gradient_lambda_by_fd(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        let mut l = lambda.to_vec();
        let mut gl = vec![0.0; lambda.len()];
        for m in 0..lambda.len() {
            let h = step_for(lambda[m], self.relative_step);
            l[m] = lambda[m] + h;
            let gp = self.evaluate(u, &l)?;
            l[m] = lambda[m] - h;
            let gm = self.evaluate(u, &l)?;
            l[m] = lambda[m];
            gl[m] = (gp - gm) / (2.0 * h);
        }
        Ok(gl)
    }

    /// Borders from the SVD null vectors of F_u: v the right one, w the left
    /// one, so the bordered matrix is nonsingular by construction at a fold.
    /// A bootstrap solve with the default e_0 borders is NOT a substitute:
    /// where e_0 is orthogonal to the null vector the solve is nearly
    /// singular yet still returns numbers, and re-bordering on them gives
    /// g = 1 at a genuine fold (found in M4: Delphi bootstraps the fold).
    pub fn seed_from_null_space(&mut self, u: &[f64], lambda: &[f64]) -> Result<(), SolveStatus> {
        let mut a = Matrix::zeros(self.n, self.n);
        self.problem.jacobian(u, lambda, &mut a);
        let (right, _) = null_vector(&a)?;
        let (left, _) = null_vector(&a.transpose())?;
        self.set_borders_from_null_vectors(&right, &left)
    }

    /// Re-border on phi and psi from the last successful evaluation.
    pub fn reborder_from_last(&mut self) -> Result<(), SolveStatus> {
        if !self.have_last {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, "no successful evaluation to re-border from"));
        }
        let (phi, psi) = (self.phi.clone(), self.psi.clone());
        self.set_borders_from_null_vectors(&phi, &psi)
            .map_err(|_| SolveStatus::fail(SolveCode::InvalidInput, "the bordered solve returned a zero vector"))
    }

    /// The right vector from the last evaluation (pinned by v'phi = 1).
    pub fn phi(&self) -> &[f64] {
        &self.phi
    }

    /// The left vector from the last evaluation (pinned by w'psi = 1).
    pub fn psi(&self) -> &[f64] {
        &self.psi
    }

    /// g from the last evaluation.
    pub fn g(&self) -> f64 {
        self.g
    }

    /// g from the transposed solve. Equal to g in exact arithmetic; their
    /// difference is a free conditioning diagnostic.
    pub fn dual_g(&self) -> f64 {
        self.dual_g
    }

    pub fn border_v(&self) -> &[f64] {
        &self.v
    }

    pub fn border_w(&self) -> &[f64] {
        &self.w
    }
}

/// What a two-parameter curve system needs besides its functional: the full
/// parameter vector, which two slots are continued, and the state dimension.
/// x = (u, lambda_p, lambda_q).
struct CurveFrame {
    /// The full parameter vector; slots p and q are overwritten from x.
    lambda: Vec<f64>,
    p: usize,
    q: usize,
    n: usize,
    eigenvalue_zero_tol: f64,
}

impl CurveFrame {
    fn new<P: BifurcationProblem>(what: &str, problem: &P, lambda0: &[f64], p: usize, q: usize, options: &ContinuationOptions) -> Result<Self, SolveStatus> {
        if p == q {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("{what}: the two parameters must differ (both are {p}); a codimension-2 curve needs two independent parameters to unfold in"),
            ));
        }
        if lambda0.len() != problem.parameter_count() {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("{what}: lambda has {} entries, the problem has {} parameters", lambda0.len(), problem.parameter_count()),
            ));
        }
        if p >= lambda0.len() || q >= lambda0.len() {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("{what}: parameter index out of range ({p}, {q}; {} parameters)", lambda0.len()),
            ));
        }
        Ok(Self { lambda: lambda0.to_vec(), p, q, n: problem.state_dim(), eigenvalue_zero_tol: options.eigenvalue_zero_tol })
    }

    fn pack(&self, u: &[f64], value_p: f64, value_q: f64) -> Vec<f64> {
        let mut x = u.to_vec();
        x.push(value_p);
        x.push(value_q);
        x
    }

    fn lambda_at(&self, x: &[f64]) -> Vec<f64> {
        let mut l = self.lambda.clone();
        l[self.p] = x[self.n];
        l[self.q] = x[self.n + 1];
        l
    }

    fn state_jacobian<P: BifurcationProblem>(&self, problem: &P, x: &[f64]) -> Matrix {
        let mut a = Matrix::zeros(self.n, self.n);
        problem.jacobian(&x[..self.n], &self.lambda_at(x), &mut a);
        a
    }

    /// Rows 0..n of the defining system's Jacobian: [F_u | dF/dp | dF/dq].
    fn equilibrium_rows<P: BifurcationProblem>(&self, problem: &P, x: &[f64], dg: &mut Matrix) {
        let n = self.n;
        let (u, lambda) = (&x[..n], self.lambda_at(x));
        dg.resize_zeroed(n + 1, n + 2);
        let a = self.state_jacobian(problem, x);
        for j in 0..n {
            for i in 0..n {
                dg[(i, j)] = a[(i, j)];
            }
        }
        let mut col = vec![0.0; n];
        for (k, param) in [(n, self.p), (n + 1, self.q)] {
            problem.parameter_derivative(u, &lambda, param, &mut col);
            for i in 0..n {
                dg[(i, k)] = col[i];
            }
        }
    }

    fn decode<P: BifurcationProblem>(&self, problem: &P, x: &[f64]) -> CurvePoint {
        let mut p = CurvePoint { u: x[..self.n].to_vec(), lambda: self.lambda_at(x), ..Default::default() };
        if let Ok(values) = eigenvalues(&self.state_jacobian(problem, x)) {
            // With a tolerance: the critical eigenvalues sit ON the axis by
            // construction (a zero for a fold, a pair for a Hopf), and counting
            // them against zero makes round-off flicker into the unstable
            // dimension. The count is of the directions unstable BESIDES them.
            p.unstable_dim = unstable_dimension(&values, self.eigenvalue_zero_tol.sqrt());
            p.eigenvalues = values;
        }
        p
    }
}

// ---- The fold curve (section 6.6) ------------------------------------------------

/// A curve of folds in two parameters, by the minimally augmented system
///
/// ```text
/// F(u, lambda) = 0     n equations
/// g(u, lambda) = 0     1 equation
/// ```
///
/// in x = (u, lambda_p, lambda_q), so N = n+2: exactly the shape
/// [`DefiningSystem`] wants, and the PALC engine continues it unchanged.
/// lambda_p is the primary parameter (`active_parameter_index`), the one the
/// engine's parameter bounds apply to.
///
/// **The borders are state.** g is defined relative to its borders, so the
/// system re-borders on the current phi and psi at each recorded point
/// ([`DefiningSystem::point_accepted`]), keeping the bordered matrix well
/// conditioned as the null direction rotates. Never inside a corrector:
/// Newton would chase a moving target. The functional sits in a `RefCell`
/// because evaluating g updates phi and psi even from `&self` methods.
pub struct FoldCurveSystem<P: BifurcationProblem> {
    functional: RefCell<BorderedFunctional<P>>,
    frame: CurveFrame,
    auto_reborder: Cell<bool>,
}

impl<P: BifurcationProblem> FoldCurveSystem<P> {
    /// Continue folds of `problem` in parameters `p` (primary) and `q`, the
    /// others held at `lambda0`.
    pub fn new(problem: P, lambda0: &[f64], p: usize, q: usize, options: &ContinuationOptions) -> Result<Self, SolveStatus> {
        let frame = CurveFrame::new("fold curve", &problem, lambda0, p, q, options)?;
        Ok(Self { functional: RefCell::new(BorderedFunctional::new(problem)?), frame, auto_reborder: Cell::new(true) })
    }

    pub fn state_dim(&self) -> usize {
        self.frame.n
    }

    pub fn parameter_p(&self) -> usize {
        self.frame.p
    }

    pub fn parameter_q(&self) -> usize {
        self.frame.q
    }

    /// x from a state and the values of parameters p and q.
    pub fn pack(&self, u: &[f64], value_p: f64, value_q: f64) -> Vec<f64> {
        self.frame.pack(u, value_p, value_q)
    }

    /// The full parameter vector at x.
    pub fn lambda_at(&self, x: &[f64]) -> Vec<f64> {
        self.frame.lambda_at(x)
    }

    /// Set the borders for a start at x: from the null space of F_u, falling
    /// back to a bootstrap solve (re-bordering on its phi and psi) when that
    /// gives no usable system. Call before starting a curve: the default
    /// borders e_0 fail whenever the null direction is orthogonal to the
    /// first coordinate, and so does a bootstrap from them.
    pub fn seed_borders(&self, x: &[f64]) -> Result<(), SolveStatus> {
        let (u, lambda) = (&x[..self.frame.n], self.lambda_at(x));
        let mut bf = self.functional.borrow_mut();
        if bf.seed_from_null_space(u, &lambda).is_ok() && bf.evaluate(u, &lambda).is_ok() {
            return Ok(());
        }
        bf.evaluate(u, &lambda)?;
        bf.reborder_from_last()
    }

    /// Set the borders explicitly (v for the primal solve, w for the dual).
    pub fn set_borders(&self, v: &[f64], w: &[f64]) -> Result<(), SolveStatus> {
        self.functional.borrow_mut().set_borders(v, w)
    }

    /// Re-border at each recorded point (on by default). Off holds g fixed,
    /// which tests use when they need g to be one function, not a family.
    pub fn set_auto_reborder(&self, on: bool) {
        self.auto_reborder.set(on);
    }

    /// The functional, for inspection (phi, psi, borders).
    pub fn functional(&self) -> std::cell::Ref<'_, BorderedFunctional<P>> {
        self.functional.borrow()
    }

    fn state_jacobian(&self, x: &[f64]) -> Matrix {
        self.frame.state_jacobian(self.functional.borrow().problem(), x)
    }

    /// phi and psi from a bordered solve at x, as unit vectors, with their
    /// inner product. Their signs are not the eigensolver's lottery: phi is
    /// pinned by v'phi = 1 and psi by w'psi = 1 with borders carried along the
    /// curve, so both vary continuously, which is what lets quantities built
    /// on them serve as test functions at all.
    fn null_vectors_at(&self, x: &[f64]) -> Option<NullVectors> {
        let mut bf = self.functional.borrow_mut();
        bf.evaluate(&x[..self.frame.n], &self.lambda_at(x)).ok()?;
        let q = normalised(bf.phi())?;
        let p = normalised(bf.psi())?;
        let inner = dot(&p, &q);
        Some(NullVectors { q, p, inner })
    }
}

/// The cusp coefficient c into a located cusp's normal form. A failure
/// leaves the point reported (the location rests on the fold coefficient and
/// the spectrum) with the reason in its detail.
fn add_cusp_coefficient<P: BifurcationProblem>(problem: &P, u: &[f64], lambda: &[f64], info: &mut BifurcationInfo) {
    match NormalFormCalculator::new(problem).cusp(u, lambda) {
        Ok(cp) => {
            info.normal_form.set("c", cp.c);
            info.detail.push_str(&format!("; cusp coefficient c = {:.6}", cp.c));
        }
        Err(e) => info.detail.push_str(&format!("; the cusp coefficient could not be computed ({e})")),
    }
}

/// The Bogdanov-Takens coefficients (a, b) into a located BT's normal form,
/// with the same treatment of a failure. The confidence rises to a
/// coefficient when they are found.
fn add_bt_coefficients<P: BifurcationProblem>(problem: &P, u: &[f64], lambda: &[f64], info: &mut BifurcationInfo) {
    match NormalFormCalculator::new(problem).bogdanov_takens(u, lambda) {
        Ok(bt) => {
            info.normal_form.set("a", bt.a);
            info.normal_form.set("b", bt.b);
            info.confidence = Confidence::Coefficient;
            info.detail.push_str(&format!("; normal form (a, b) = ({:.6}, {:.6})", bt.a, bt.b));
        }
        Err(e) => info.detail.push_str(&format!("; the normal form could not be computed ({e})")),
    }
}

/// Test-function slots on a fold curve.
const TF_CUSP: usize = 0;
const TF_BT: usize = 1;
const TF_ZH: usize = 2;

/// A cusp has a = 0; a sign change with |a| above this is a's pole at a BT.
const CUSP_A_TOL: f64 = 1e-3;

/// Unit right and left null vectors (q, p) and <p, q>.
struct NullVectors {
    q: Vec<f64>,
    p: Vec<f64>,
    inner: f64,
}

impl NullVectors {
    /// a = 1/2 <p, B(q,q)> / <p, q>: the fold coefficient with p scaled so
    /// that <p, q> = 1. At a BT, <p, q> -> 0 and a has a POLE, not a zero;
    /// rescaling does not help (a <p,q> vanishes there too), so the
    /// ambiguity is resolved in process_singularity by the size of a.
    fn fold_coefficient<P: BifurcationProblem>(&self, sys: &FoldCurveSystem<P>, x: &[f64]) -> Option<f64> {
        if self.inner == 0.0 {
            return None;
        }
        let bf = sys.functional.borrow();
        let mut fd = FdDirectional::new(bf.problem());
        fd.relative_step = bf.derivative_step;
        let bqq = fd.d2(&x[..sys.frame.n], &sys.lambda_at(x), &self.q);
        Some(0.5 * dot(&self.p, &bqq) / self.inner)
    }
}

impl<P: BifurcationProblem> DefiningSystem for FoldCurveSystem<P> {
    fn system_dim(&self) -> usize {
        self.frame.n + 2
    }

    fn active_parameter_index(&self) -> usize {
        self.frame.n
    }

    fn residual(&self, x: &[f64], g: &mut [f64]) {
        let (u, lambda) = (&x[..self.frame.n], self.lambda_at(x));
        let mut bf = self.functional.borrow_mut();
        bf.problem().residual(u, &lambda, &mut g[..self.frame.n]);
        // A failed bordered solve is not a zero residual: something large and
        // finite makes the corrector reject the step and the engine cut it.
        g[self.frame.n] = bf.evaluate(u, &lambda).unwrap_or(1e30);
    }

    fn jacobian(&self, x: &[f64], dg: &mut Matrix) {
        let n = self.frame.n;
        let (u, lambda) = (&x[..n], self.lambda_at(x));
        let mut bf = self.functional.borrow_mut();
        // Rows 0..n: the equilibrium condition [F_u | dF/dp | dF/dq].
        self.frame.equilibrium_rows(bf.problem(), x, dg);

        // Row n: the fold condition [g_u | g_p | g_q]; zero if it fails.
        if let Ok(gu) = bf.gradient_u(u, &lambda) {
            for j in 0..n {
                dg[(n, j)] = gu[j];
            }
            if let Ok(gl) = bf.gradient_lambda(u, &lambda) {
                dg[(n, n)] = gl[self.frame.p];
                dg[(n, n + 1)] = gl[self.frame.q];
            }
        }
    }

    fn test_function_count(&self) -> usize {
        3
    }

    fn test_functions(&self, x: &[f64], _tau: &[f64], psi: &mut [f64]) {
        psi.iter_mut().for_each(|v| *v = 0.0);
        let Some(nv) = self.null_vectors_at(x) else {
            return;
        };
        // CP: the fold coefficient, zero where the fold degenerates into a cusp.
        psi[TF_CUSP] = nv.fold_coefficient(self, x).unwrap_or(0.0);
        // BT: <psi^, phi^>. Where the right and left null vectors go
        // orthogonal the zero eigenvalue is no longer simple (a 2x2 Jordan
        // block). Both are unit vectors, so this stays in [-1, 1].
        psi[TF_BT] = nv.inner;
        // ZH: the normalised bialternate determinant of F_u. It also vanishes
        // at a BT (the double zero is a pair summing to zero) and for a real
        // pair mu, -mu: process_singularity sorts these apart.
        psi[TF_ZH] = hopf_test_function(&self.state_jacobian(x));
    }

    fn test_function_kind(&self, i: usize) -> BifurcationKind {
        match i {
            TF_CUSP => BifurcationKind::Cusp,
            TF_BT => BifurcationKind::BogdanovTakens,
            TF_ZH => BifurcationKind::ZeroHopf,
            _ => BifurcationKind::None,
        }
    }

    fn process_singularity(&self, i: usize, x: &[f64], _tau: &[f64]) -> Result<BifurcationInfo, String> {
        let values = eigenvalues(&self.state_jacobian(x)).map_err(|e| format!("the eigenvalue computation failed at the located point: {}", e.detail))?;
        // The two eigenvalues nearest zero separate the three kinds.
        let mut moduli: Vec<f64> = values.iter().map(|z| z.modulus()).collect();
        moduli.sort_by(f64::total_cmp);
        let smallest = moduli.first().copied().unwrap_or(f64::INFINITY);
        let second = moduli.get(1).copied().unwrap_or(f64::INFINITY);
        let tol = self.frame.eigenvalue_zero_tol.sqrt();
        if smallest > tol {
            return Err(format!("this is meant to be a fold curve, but the smallest eigenvalue modulus here is {smallest:.3e}, so F_u is not singular"));
        }

        let mut info = BifurcationInfo { point: self.decode(x), confidence: Confidence::Spectrum, ..Default::default() };
        let nv = self.null_vectors_at(x).ok_or("the bordered solve failed at the located point")?;

        match i {
            TF_CUSP => {
                // a changes sign at a genuine cusp and ALSO through its pole at
                // a BT, where <psi, phi> -> 0. Only the first has a small |a|.
                let a = nv.fold_coefficient(self, x).ok_or("the fold coefficient could not be formed here")?;
                if a.abs() > CUSP_A_TOL {
                    return Err(format!(
                        "the fold coefficient changed sign through its pole rather than through zero (a = {a:.3e}, inner product = {:.3e}): a Bogdanov-Takens point is being passed, not a cusp",
                        nv.inner
                    ));
                }
                info.kind = BifurcationKind::Cusp;
                info.normal_form.set("a", a);
                info.confidence = Confidence::Coefficient;
                info.detail = format!("cusp: the fold coefficient a = {a:.3e} vanishes, so the two folds meeting here annihilate");
                add_cusp_coefficient(self.functional.borrow().problem(), &x[..self.frame.n], &self.lambda_at(x), &mut info);
            }
            TF_BT => {
                // A genuine BT has a DOUBLE zero; otherwise the null vectors
                // went orthogonal for some other reason.
                if second > tol {
                    return Err(format!(
                        "the null vectors became orthogonal but the second smallest eigenvalue modulus is {second:.3e}, so the zero eigenvalue is still simple and this is not a Bogdanov-Takens point"
                    ));
                }
                info.kind = BifurcationKind::BogdanovTakens;
                info.normal_form.set("innerProduct", nv.inner);
                info.detail = format!(
                    "Bogdanov-Takens: a double zero eigenvalue (moduli {smallest:.3e} and {second:.3e}), with the null vectors orthogonal to {:.3e}",
                    nv.inner
                );
                add_bt_coefficients(self.functional.borrow().problem(), &x[..self.frame.n], &self.lambda_at(x), &mut info);
            }
            TF_ZH => {
                // Three possible causes of a bialternate zero, in turn.
                if second <= tol {
                    return Err(format!(
                        "the bialternate determinant vanished because the zero eigenvalue is double (moduli {smallest:.3e} and {second:.3e}), which is a Bogdanov-Takens point and is reported by its own test function"
                    ));
                }
                if let Some(omega) = is_hopf_spectrum(&values, self.frame.eigenvalue_zero_tol) {
                    info.kind = BifurcationKind::ZeroHopf;
                    info.normal_form.set("omega", omega);
                    info.detail = format!("zero-Hopf: a zero eigenvalue coexists with an imaginary pair, omega = {omega:.6}");
                } else if is_neutral_saddle_spectrum(&values, self.frame.eigenvalue_zero_tol) {
                    info.kind = BifurcationKind::NeutralSaddle;
                    info.detail = "neutral saddle on the fold curve: two real eigenvalues sum to zero, which is not a bifurcation".to_owned();
                } else {
                    return Err("the bialternate determinant vanished but the spectrum is neither an imaginary pair nor a real pair summing to zero".to_owned());
                }
            }
            _ => return Err(format!("fold curve: unknown test function {i}")),
        }
        Ok(info)
    }

    fn decode(&self, x: &[f64]) -> CurvePoint {
        self.frame.decode(self.functional.borrow().problem(), x)
    }

    fn point_accepted(&self, x: &[f64]) {
        if self.auto_reborder.get() {
            let mut bf = self.functional.borrow_mut();
            if bf.evaluate(&x[..self.frame.n], &self.lambda_at(x)).is_ok() {
                let _ = bf.reborder_from_last();
            }
        }
    }
}

// ---- The bialternate functional (Hopf curves) ----------------------------------

/// The bordered functional on the bialternate product, for Hopf curves:
/// the same construction as [`BorderedFunctional`] applied to
///
/// ```text
/// M(u, lambda) = 2 F_u (.) I,
/// ```
///
/// whose eigenvalues are the pairwise sums of those of F_u. M is singular
/// where a pair sums to zero: a Hopf point when the pair is +/- i omega, a
/// neutral saddle when it is mu, -mu. So F = 0, h = 0 is a curve of Hopf
/// points and neutral saddles together, of dimension n+2; which is which is
/// read off the spectrum.
///
/// **Why this and not F_u^2 + omega^2 I** (the specification offers both): it
/// is better conditioned, and omega is not an unknown, so the system stays at
/// n+2 rather than n+3; omega is recovered from the spectrum. Delphi's choice.
///
/// **The price is dimension**: m = n(n-1)/2, so a solve is O(n^6) at worst;
/// at the n <= 30 of section 1.3, tolerable.
///
/// **Gradients.** The same identity, `(h_x)_j = -psi^T (dM/dx_j) phi`, and M
/// is LINEAR in A (every entry is an entry of A or a sum of two), so
/// dM/dx_j = 2 (dA/dx_j) (.) I. dA/dx_j comes from central differences of the
/// problem's Jacobian, two calls per component, rather than from the full
/// second-derivative tensor (n(n+1)/2 B-forms per Jacobian). The identity is
/// exact; only dA/dx carries finite-difference error. The reference gradients
/// (two bordered solves per component) are a structurally different
/// computation, so the tests' comparison remains a real one.
pub struct BialternateFunctional<P: BifurcationProblem> {
    problem: P,
    n: usize,
    m: usize,
    solver: DirectBordered,
    v: Vec<f64>,
    w: Vec<f64>,
    phi: Vec<f64>,
    psi: Vec<f64>,
    h: f64,
    dual_h: f64,
    have_last: bool,
    /// Relative step for the finite-difference paths.
    pub relative_step: f64,
}

impl<P: BifurcationProblem> BialternateFunctional<P> {
    /// Needs n >= 2: at n = 1 the bialternate product is empty and no Hopf
    /// point can exist.
    pub fn new(problem: P) -> Result<Self, SolveStatus> {
        let n = problem.state_dim();
        let m = bialternate_dim(n);
        if m == 0 {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("bialternate functional: the bialternate product of a {n}x{n} matrix is empty, so no Hopf point can exist; at least two state variables are needed"),
            ));
        }
        let mut e0 = vec![0.0; m];
        e0[0] = 1.0;
        Ok(Self {
            problem,
            n,
            m,
            solver: DirectBordered::new(),
            v: e0.clone(),
            w: e0,
            phi: Vec::new(),
            psi: Vec::new(),
            h: 0.0,
            dual_h: 0.0,
            have_last: false,
            relative_step: DEFAULT_REL_STEP,
        })
    }

    pub fn problem(&self) -> &P {
        &self.problem
    }

    /// m = n(n-1)/2.
    pub fn bialternate_dim(&self) -> usize {
        self.m
    }

    fn product_at(&self, u: &[f64], lambda: &[f64]) -> Matrix {
        let mut a = Matrix::zeros(self.n, self.n);
        self.problem.jacobian(u, lambda, &mut a);
        bialternate(&a)
    }

    pub fn set_borders(&mut self, v: &[f64], w: &[f64]) -> Result<(), SolveStatus> {
        if v.len() != self.m || w.len() != self.m {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("bialternate functional: expected two borders of length {}, got {} and {}", self.m, v.len(), w.len()),
            ));
        }
        self.v = v.to_vec();
        self.w = w.to_vec();
        self.have_last = false;
        Ok(())
    }

    /// h at (u, lambda), keeping phi and psi.
    pub fn evaluate(&mut self, u: &[f64], lambda: &[f64]) -> Result<f64, SolveStatus> {
        self.have_last = false;
        let mm = self.product_at(u, lambda);
        let (phi, psi, h, dual_h) = bordered_pair(&mut self.solver, &mm, &self.v, &self.w)
            .map_err(|e| SolveStatus::fail(e.code, format!("on the bialternate product: {}", e.detail)))?;
        self.phi = phi;
        self.psi = psi;
        self.h = h;
        self.dual_h = dual_h;
        self.have_last = true;
        Ok(h)
    }

    /// -psi^T (dM/dx) phi with dM/dx = 2 (dA/dx) (.) I, dA/dx by central
    /// differences of the Jacobians `a_plus` and `a_minus`, 2h apart.
    fn contracted(&self, a_plus: &Matrix, a_minus: &Matrix, h: f64) -> f64 {
        let da = Matrix::from_fn(self.n, self.n, |i, j| (a_plus[(i, j)] - a_minus[(i, j)]) / (2.0 * h));
        -dot(&self.psi, &bialternate(&da).mul_vec(&self.phi))
    }

    /// pkt-bif: -psi^T (dM/dx) phi from an exact dA/dx.
    fn contracted_exact(&self, da: &Matrix) -> f64 {
        -dot(&self.psi, &bialternate(da).mul_vec(&self.phi))
    }

    /// dh/du by the identity.
    pub fn gradient_u(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.evaluate(u, lambda)?;
        // pkt-bif: dA/du_j = D(F_u)[e_j] exact where the problem's is.
        if self.problem.exact_derivatives() {
            let mut da = Matrix::zeros(self.n, self.n);
            let mut e = vec![0.0; self.n];
            let mut hu = vec![0.0; self.n];
            for j in 0..self.n {
                e[j] = 1.0;
                self.problem.jacobian_directional_derivative(u, lambda, &e, &mut da);
                e[j] = 0.0;
                hu[j] = self.contracted_exact(&da);
            }
            return Ok(hu);
        }
        let (mut ap, mut am) = (Matrix::zeros(self.n, self.n), Matrix::zeros(self.n, self.n));
        let mut x = u.to_vec();
        let mut hu = vec![0.0; self.n];
        for j in 0..self.n {
            let h = step_for(u[j], self.relative_step);
            x[j] = u[j] + h;
            self.problem.jacobian(&x, lambda, &mut ap);
            x[j] = u[j] - h;
            self.problem.jacobian(&x, lambda, &mut am);
            x[j] = u[j];
            hu[j] = self.contracted(&ap, &am, h);
        }
        Ok(hu)
    }

    /// dh/dlambda by the identity.
    pub fn gradient_lambda(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.evaluate(u, lambda)?;
        // pkt-bif: dA/dlambda_k exact where the problem's is.
        if self.problem.exact_derivatives() {
            let mut da = Matrix::zeros(self.n, self.n);
            let mut hl = vec![0.0; lambda.len()];
            for k in 0..lambda.len() {
                self.problem.jacobian_parameter_derivative(u, lambda, k, &mut da);
                hl[k] = self.contracted_exact(&da);
            }
            return Ok(hl);
        }
        let (mut ap, mut am) = (Matrix::zeros(self.n, self.n), Matrix::zeros(self.n, self.n));
        let mut l = lambda.to_vec();
        let mut hl = vec![0.0; lambda.len()];
        for k in 0..lambda.len() {
            let h = step_for(lambda[k], self.relative_step);
            l[k] = lambda[k] + h;
            self.problem.jacobian(u, &l, &mut ap);
            l[k] = lambda[k] - h;
            self.problem.jacobian(u, &l, &mut am);
            l[k] = lambda[k];
            hl[k] = self.contracted(&ap, &am, h);
        }
        Ok(hl)
    }

    /// dh/du by central differences of h: the independent reference.
    pub fn gradient_u_by_fd(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        let mut x = u.to_vec();
        let mut hu = vec![0.0; self.n];
        for j in 0..self.n {
            let h = step_for(u[j], self.relative_step);
            x[j] = u[j] + h;
            let hp = self.evaluate(&x, lambda)?;
            x[j] = u[j] - h;
            let hm = self.evaluate(&x, lambda)?;
            x[j] = u[j];
            hu[j] = (hp - hm) / (2.0 * h);
        }
        Ok(hu)
    }

    /// dh/dlambda by central differences of h.
    pub fn gradient_lambda_by_fd(&mut self, u: &[f64], lambda: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        let mut l = lambda.to_vec();
        let mut hl = vec![0.0; lambda.len()];
        for k in 0..lambda.len() {
            let h = step_for(lambda[k], self.relative_step);
            l[k] = lambda[k] + h;
            let hp = self.evaluate(u, &l)?;
            l[k] = lambda[k] - h;
            let hm = self.evaluate(u, &l)?;
            l[k] = lambda[k];
            hl[k] = (hp - hm) / (2.0 * h);
        }
        Ok(hl)
    }

    /// Borders from the SVD null vectors of M, not bootstrapped from a solve.
    /// Needed where M is singular and the current borders fit badly - exactly
    /// a codim-2 point, where the bootstrap solve is ill-conditioned and the
    /// vectors it returns are not the null vectors at all. v = the right null
    /// vector is not orthogonal to ker M and w = the left one is not in
    /// range M, so the bordered matrix is nonsingular by construction.
    pub fn seed_from_null_space(&mut self, u: &[f64], lambda: &[f64]) -> Result<(), SolveStatus> {
        let mm = self.product_at(u, lambda);
        let (right, _) = null_vector(&mm)?;
        let (left, _) = null_vector(&mm.transpose())?;
        let v = normalised(&right).ok_or_else(|| SolveStatus::fail(SolveCode::LinAlgError, "the right null vector is zero"))?;
        let w = normalised(&left).ok_or_else(|| SolveStatus::fail(SolveCode::LinAlgError, "the left null vector is zero"))?;
        self.set_borders(&v, &w)
    }

    /// Re-border on phi and psi from the last successful evaluation.
    pub fn reborder_from_last(&mut self) -> Result<(), SolveStatus> {
        if !self.have_last {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, "no successful evaluation to re-border from"));
        }
        let zero = || SolveStatus::fail(SolveCode::InvalidInput, "the bordered solve returned a zero vector");
        let v = normalised(&self.phi).ok_or_else(zero)?;
        let w = normalised(&self.psi).ok_or_else(zero)?;
        self.set_borders(&v, &w)
    }

    pub fn phi(&self) -> &[f64] {
        &self.phi
    }

    pub fn psi(&self) -> &[f64] {
        &self.psi
    }

    pub fn h(&self) -> f64 {
        self.h
    }

    /// h from the transposed solve; equal to h in exact arithmetic.
    pub fn dual_h(&self) -> f64 {
        self.dual_h
    }

    pub fn border_v(&self) -> &[f64] {
        &self.v
    }

    pub fn border_w(&self) -> &[f64] {
        &self.w
    }
}

// ---- The Hopf curve (section 6.6)-------------------------------------------------

/// A curve of Hopf points (and neutral saddles) in two parameters: F = 0,
/// h = 0 in x = (u, lambda_p, lambda_q), structurally the fold curve with h
/// in place of g, continued by the same engine. Re-borders at each recorded
/// point like the fold curve.
pub struct HopfCurveSystem<P: BifurcationProblem> {
    functional: RefCell<BialternateFunctional<P>>,
    frame: CurveFrame,
    auto_reborder: Cell<bool>,
}

impl<P: BifurcationProblem> HopfCurveSystem<P> {
    /// Continue Hopf points of `problem` in parameters `p` (primary) and `q`.
    pub fn new(problem: P, lambda0: &[f64], p: usize, q: usize, options: &ContinuationOptions) -> Result<Self, SolveStatus> {
        let frame = CurveFrame::new("Hopf curve", &problem, lambda0, p, q, options)?;
        Ok(Self { functional: RefCell::new(BialternateFunctional::new(problem)?), frame, auto_reborder: Cell::new(true) })
    }

    pub fn state_dim(&self) -> usize {
        self.frame.n
    }

    pub fn pack(&self, u: &[f64], value_p: f64, value_q: f64) -> Vec<f64> {
        self.frame.pack(u, value_p, value_q)
    }

    pub fn lambda_at(&self, x: &[f64]) -> Vec<f64> {
        self.frame.lambda_at(x)
    }

    /// Borders from the null space of M at x, falling back to a bootstrap
    /// solve when that gives no usable system. The null space comes first:
    /// at a codim-2 point M is singular, the default e_0 border leaves the
    /// system ill-conditioned, and re-bordering on what comes back gives h of
    /// order 1e9 instead of zero (Delphi).
    pub fn seed_borders(&self, x: &[f64]) -> Result<(), SolveStatus> {
        let (u, lambda) = (&x[..self.frame.n], self.lambda_at(x));
        let mut bf = self.functional.borrow_mut();
        if bf.seed_from_null_space(u, &lambda).is_ok() && bf.evaluate(u, &lambda).is_ok() {
            return Ok(());
        }
        bf.evaluate(u, &lambda)?;
        bf.reborder_from_last()
    }

    pub fn set_auto_reborder(&self, on: bool) {
        self.auto_reborder.set(on);
    }

    pub fn functional(&self) -> std::cell::Ref<'_, BialternateFunctional<P>> {
        self.functional.borrow()
    }

    /// omega at x from the spectrum; `None` where the pair making M singular
    /// is real (a neutral saddle) or there is no pair on the axis.
    pub fn omega_at(&self, x: &[f64]) -> Option<f64> {
        let values = eigenvalues(&self.state_jacobian(x)).ok()?;
        is_hopf_spectrum(&values, self.frame.eigenvalue_zero_tol)
    }

    fn state_jacobian(&self, x: &[f64]) -> Matrix {
        self.frame.state_jacobian(self.functional.borrow().problem(), x)
    }

    fn hopf_coefficients(&self, x: &[f64]) -> Result<HopfCoefficients, String> {
        let bf = self.functional.borrow();
        NormalFormCalculator::new(bf.problem()).hopf(&x[..self.frame.n], &self.lambda_at(x))
    }
}

/// Test-function slots on a Hopf curve.
const TFH_BAUTIN: usize = 0;
const TFH_BT: usize = 1;
const TFH_ZH: usize = 2;
const TFH_HH: usize = 3;

/// A Bautin point has l1 = 0. Bisection gets it to a few times the accuracy
/// of the finite-differenced third derivatives behind l1, so this is generous:
/// it exists to reject pole crossings, where l1 is in the hundreds, not to
/// judge how well a genuine zero converged.
const BAUTIN_L1_TOL: f64 = 1.0;

/// The pair of eigenvalues whose sum is nearest zero: the pair making the
/// bialternate product singular, so the pair the curve follows.
#[derive(Clone, Copy)]
struct CriticalPair {
    a: usize,
    b: usize,
    /// Re(mu_a mu_b): omega^2 > 0 for a pair +/- i omega, -mu^2 < 0 for a real
    /// pair mu, -mu, and zero exactly where they meet - the BT. A proper
    /// sign-changing test function, where omega is not: omega simply ceases
    /// to exist on the neutral-saddle side.
    product: f64,
}

fn critical_pair(values: &[Complex]) -> Option<CriticalPair> {
    let mut best: Option<(f64, usize, usize)> = None;
    for i in 0..values.len() {
        for j in i + 1..values.len() {
            let s = (values[i].re + values[j].re).abs() + (values[i].im + values[j].im).abs();
            if best.is_none_or(|(b, _, _)| s < b) {
                best = Some((s, i, j));
            }
        }
    }
    let (_, a, b) = best?;
    // The real part of the product; for a conjugate pair the imaginary part is 0.
    let product = values[a].re * values[b].re - values[a].im * values[b].im;
    Some(CriticalPair { a, b, product })
}

/// The real part of the complex eigenvalue, outside the critical pair,
/// nearest the imaginary axis. Its sign change is a second pair crossing:
/// Hopf-Hopf. Deliberately the weakest test: which eigenvalue is "the second
/// pair" can change between points, and then this jumps rather than crosses,
/// so it can miss an HH or offer a false one. Section 6.6 asks only that HH
/// be DETECTED, and process_singularity confirms against the spectrum.
fn second_pair_real_part(values: &[Complex], pair: CriticalPair, tol: f64) -> Option<f64> {
    values
        .iter()
        .enumerate()
        .filter(|&(k, z)| k != pair.a && k != pair.b && z.im.abs() >= tol)
        .min_by(|(_, x), (_, y)| x.re.abs().total_cmp(&y.re.abs()))
        .map(|(_, z)| z.re)
}

impl<P: BifurcationProblem> DefiningSystem for HopfCurveSystem<P> {
    fn system_dim(&self) -> usize {
        self.frame.n + 2
    }

    fn active_parameter_index(&self) -> usize {
        self.frame.n
    }

    fn residual(&self, x: &[f64], g: &mut [f64]) {
        let n = self.frame.n;
        let (u, lambda) = (&x[..n], self.lambda_at(x));
        let mut bf = self.functional.borrow_mut();
        bf.problem().residual(u, &lambda, &mut g[..n]);
        g[n] = bf.evaluate(u, &lambda).unwrap_or(1e30);
    }

    fn jacobian(&self, x: &[f64], dg: &mut Matrix) {
        let n = self.frame.n;
        let (u, lambda) = (&x[..n], self.lambda_at(x));
        let mut bf = self.functional.borrow_mut();
        self.frame.equilibrium_rows(bf.problem(), x, dg);
        // Row n: the Hopf condition [h_u | h_p | h_q]; zero if it fails.
        if let Ok(hu) = bf.gradient_u(u, &lambda) {
            for j in 0..n {
                dg[(n, j)] = hu[j];
            }
            if let Ok(hl) = bf.gradient_lambda(u, &lambda) {
                dg[(n, n)] = hl[self.frame.p];
                dg[(n, n + 1)] = hl[self.frame.q];
            }
        }
    }

    fn test_function_count(&self) -> usize {
        4
    }

    fn test_functions(&self, x: &[f64], _tau: &[f64], psi: &mut [f64]) {
        psi.iter_mut().for_each(|v| *v = 0.0);
        let a = self.state_jacobian(x);
        let Ok(values) = eigenvalues(&a) else {
            return;
        };
        // GH: l1, zero where the Hopf turns from super- to subcritical.
        if let Ok(h) = self.hopf_coefficients(x) {
            psi[TFH_BAUTIN] = h.l1;
        }
        // BT: the product of the critical pair (see `critical_pair`).
        if let Some(pair) = critical_pair(&values) {
            psi[TFH_BT] = pair.product;
            // HH: a second pair crossing the axis.
            if let Some(re2) = second_pair_real_part(&values, pair, self.frame.eigenvalue_zero_tol) {
                psi[TFH_HH] = re2;
            }
        }
        // ZH: a real eigenvalue joining the pair, so F_u itself is singular.
        psi[TFH_ZH] = normalised_determinant(&a);
    }

    fn test_function_kind(&self, i: usize) -> BifurcationKind {
        match i {
            TFH_BAUTIN => BifurcationKind::Bautin,
            TFH_BT => BifurcationKind::BogdanovTakens,
            TFH_ZH => BifurcationKind::ZeroHopf,
            TFH_HH => BifurcationKind::HopfHopf,
            _ => BifurcationKind::None,
        }
    }

    fn process_singularity(&self, i: usize, x: &[f64], _tau: &[f64]) -> Result<BifurcationInfo, String> {
        let values = eigenvalues(&self.state_jacobian(x)).map_err(|e| format!("the eigenvalue computation failed at the located point: {}", e.detail))?;
        let eig_tol = self.frame.eigenvalue_zero_tol;
        let tol = eig_tol.sqrt();
        let mut info = BifurcationInfo { point: self.decode(x), confidence: Confidence::Spectrum, ..Default::default() };
        let pair = critical_pair(&values).ok_or("no eigenvalue pair could be identified here")?;
        let hopf_omega = is_hopf_spectrum(&values, eig_tol);
        let smallest = values.iter().map(|z| z.modulus()).fold(f64::INFINITY, f64::min);

        match i {
            TFH_BAUTIN => {
                // Only meaningful where the pair is imaginary: l1 crossing zero
                // on the neutral-saddle part of the curve is nothing.
                let omega = hopf_omega.ok_or("the first Lyapunov coefficient changed sign where the critical pair is not imaginary, so this is not a Bautin point")?;
                let h = self.hopf_coefficients(x).map_err(|e| format!("the first Lyapunov coefficient could not be computed here: {e}"))?;
                // l1 has a POLE at a zero-Hopf: its formula contains
                // A^-1 B(q, qbar), and A is singular exactly there. Two guards,
                // since either alone lets something through: F_u must not be
                // near singular, and |l1| must actually be small. Without them
                // the Lorenz-84 Hopf curve reports a "Bautin" with l1 = 691 a
                // few thousandths from each of its zero-Hopf points (Delphi).
                if smallest <= tol {
                    return Err(format!(
                        "the first Lyapunov coefficient changed sign through its pole at a zero-Hopf point (smallest eigenvalue modulus {smallest:.3e}, l1 = {:.3e}), not through zero, so this is not a Bautin point",
                        h.l1
                    ));
                }
                if h.l1.abs() > BAUTIN_L1_TOL {
                    return Err(format!("l1 = {:.3e} is too large to be a Bautin point; the sign change is a pole, not a zero", h.l1));
                }
                info.kind = BifurcationKind::Bautin;
                info.normal_form.set("l1", h.l1);
                info.normal_form.set("omega", omega);
                info.confidence = Confidence::Coefficient;
                info.detail = format!("Bautin (generalised Hopf): l1 = {:.3e} vanishes at omega = {omega:.6}, so the Hopf changes between supercritical and subcritical here", h.l1);
            }
            TFH_BT => {
                // The pair product through zero: the pair itself at the origin.
                if smallest > tol {
                    return Err(format!("the critical pair product vanished but the smallest eigenvalue modulus is {smallest:.3e}, so there is no double zero here"));
                }
                info.kind = BifurcationKind::BogdanovTakens;
                info.normal_form.set("pairProduct", pair.product);
                info.detail = format!(
                    "Bogdanov-Takens: the imaginary pair has collapsed to a double zero (pair product = {:.3e}, smallest modulus = {smallest:.3e}). Beyond this point the curve carries neutral saddles rather than Hopf points.",
                    pair.product
                );
                add_bt_coefficients(self.functional.borrow().problem(), &x[..self.frame.n], &self.lambda_at(x), &mut info);
            }
            TFH_ZH => {
                // det F_u = 0: a zero-Hopf if the imaginary pair is still there,
                // a BT if the "zero" is the pair itself.
                let Some(omega) = hopf_omega else {
                    return Err(format!(
                        "the determinant vanished but there is no imaginary pair here (critical pair product = {:.3e}), so this is the Bogdanov-Takens point, reported by its own test function",
                        pair.product
                    ));
                };
                if pair.product.abs() <= tol {
                    return Err("the determinant vanished because the critical pair is itself at zero, which is a Bogdanov-Takens point".to_owned());
                }
                info.kind = BifurcationKind::ZeroHopf;
                info.normal_form.set("omega", omega);
                info.detail = format!("zero-Hopf: a real eigenvalue reached zero alongside the imaginary pair, omega = {omega:.6}");
            }
            TFH_HH => {
                // Count the pairs on the axis rather than trusting the test
                // function, the least reliable of the four.
                let on_axis = values.iter().filter(|z| z.im > eig_tol && z.re.abs() <= tol).count();
                if on_axis < 2 {
                    return Err(format!("the second pair's real part changed sign but only {on_axis} imaginary pair(s) are on the axis here, so this is not a Hopf-Hopf point"));
                }
                info.kind = BifurcationKind::HopfHopf;
                if let Some(re2) = second_pair_real_part(&values, pair, eig_tol) {
                    info.normal_form.set("secondPairRealPart", re2);
                }
                if let Some(omega) = hopf_omega {
                    info.normal_form.set("omega", omega);
                }
                // Detected, not computed (section 6.6): the confidence stays
                // at the spectrum.
                info.detail = format!("Hopf-Hopf: {on_axis} imaginary pairs on the axis at once. Its normal form is not computed in this revision.");
            }
            _ => return Err(format!("Hopf curve: unknown test function {i}")),
        }
        Ok(info)
    }

    fn decode(&self, x: &[f64]) -> CurvePoint {
        self.frame.decode(self.functional.borrow().problem(), x)
    }

    fn point_accepted(&self, x: &[f64]) {
        if self.auto_reborder.get() {
            let mut bf = self.functional.borrow_mut();
            if bf.evaluate(&x[..self.frame.n], &self.lambda_at(x)).is_ok() {
                let _ = bf.reborder_from_last();
            }
        }
    }
}

// ---- Switching at a codimension-2 point (section 6.6) -----------------------------
//
// At a codim-2 point two curves meet; switching means starting the other one.
// With minimally augmented systems no normal-form predictor is needed, though
// the specification anticipated one (Kuznetsov section 10.5):
//
// * **Zero-Hopf.** The spectrum (0, +/- i omega, ...) satisfies BOTH systems
//   exactly: F_u is singular (g = 0) and the imaginary pair sums to zero
//   (h = 0). The fold and Hopf curves genuinely cross, so the located point is
//   already on the other curve, to the accuracy it was located.
// * **Bogdanov-Takens.** The double zero again gives g = 0 and h = 0. The
//   h = 0 locus runs smoothly through the BT: Hopf points on one side,
//   neutral saddles on the other (the BT test function's pair product tells
//   which).
//
// A predictor WOULD be needed for the homoclinic curve from a BT and the
// Neimark-Sacker curve from a ZH: periodic-orbit objects, not attempted here.
//
// Whatever the kind, the switch is only as good as the located point, so
// both starts CHECK the point against the target system's residual rather
// than assume it.

/// Residual bound for accepting a switch: generous, since the corrector need
/// only reach the curve from here; a point genuinely on it lands many orders
/// of magnitude below.
pub const SWITCH_RESIDUAL_TOL: f64 = 1e-4;

/// True for the kinds at which a curve of the other type can be started:
/// zero-Hopf and Bogdanov-Takens. Not a Bautin, whose only new curve is a
/// fold of cycles.
pub fn can_switch_at(kind: BifurcationKind) -> bool {
    matches!(kind, BifurcationKind::ZeroHopf | BifurcationKind::BogdanovTakens)
}

fn check_on_curve(sys: &dyn DefiningSystem, x0: &[f64], what: &str) -> Result<f64, SolveStatus> {
    let mut g = vec![0.0; sys.system_dim() - 1];
    sys.residual(x0, &mut g);
    let worst = if g.iter().all(|v| v.is_finite()) { g.iter().fold(0.0f64, |m, v| m.max(v.abs())) } else { f64::INFINITY };
    if worst < SWITCH_RESIDUAL_TOL {
        Ok(worst)
    } else {
        Err(SolveStatus::fail(
            SolveCode::InvalidInput,
            format!("this point does not satisfy the {what}'s defining system (worst residual {worst:.3e}), so there is no {what} through it to switch to"),
        ))
    }
}

/// Start a fold curve at an already-located point (a fold, or a codim-2
/// point on a fold curve) in parameters `p` (primary) and `q`: build the
/// system, seed its borders, and check the point satisfies it. Returns the
/// system and its starting x.
pub fn start_fold_curve_at<P: BifurcationProblem>(
    problem: P,
    point: &CurvePoint,
    p: usize,
    q: usize,
    options: &ContinuationOptions,
) -> Result<(FoldCurveSystem<P>, Vec<f64>), SolveStatus> {
    let sys = FoldCurveSystem::new(problem, &point.lambda, p, q, options)?;
    let x0 = sys.pack(&point.u, point.lambda[p], point.lambda[q]);
    sys.seed_borders(&x0)
        .map_err(|e| SolveStatus::fail(e.code, format!("the fold functional could not be bordered at this point: {}", e.detail)))?;
    check_on_curve(&sys, &x0, "fold curve")?;
    Ok((sys, x0))
}

/// The same for a Hopf (or neutral-saddle) curve.
pub fn start_hopf_curve_at<P: BifurcationProblem>(
    problem: P,
    point: &CurvePoint,
    p: usize,
    q: usize,
    options: &ContinuationOptions,
) -> Result<(HopfCurveSystem<P>, Vec<f64>), SolveStatus> {
    let sys = HopfCurveSystem::new(problem, &point.lambda, p, q, options)?;
    let x0 = sys.pack(&point.u, point.lambda[p], point.lambda[q]);
    sys.seed_borders(&x0)
        .map_err(|e| SolveStatus::fail(e.code, format!("the bialternate functional could not be bordered at this point: {}", e.detail)))?;
    check_on_curve(&sys, &x0, "Hopf curve")?;
    Ok((sys, x0))
}
