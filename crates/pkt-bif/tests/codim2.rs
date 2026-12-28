//! Codimension-2 continuation (specification section 6.6), ported check by
//! check from the Delphi `Bifurcata.Tests.Codim2`.
//!
//! The specification calls the gradient of the bordered functional g "the
//! single most error-prone derivation in the library" and asks for it to be
//! tested against finite differences of g itself. The problems are chosen so
//! the checks are independent of each other:
//!
//! * `CuspNF`, u' = l1 + l2 u - u^3: one variable, so g is known by hand
//!   (g = 3u^2 - l2 with borders 1) - the only closed-form value of g.
//! * `Coupled2`: non-diagonal Jacobian, non-symmetric second derivatives, both
//!   parameters inside A, so a transposed index or swapped phi/psi shows.
//! * Goodwin(4): a real model at n = 4 with no special structure.
//! * The Brusselator, kept for the opposite reason: its g is identically 1
//!   with borders e_0, so its gradient proves nothing, and the test says so.

use pkt_bif::bialternate::bialternate;
use pkt_bif::codim2::{BialternateFunctional, BorderedFunctional, FoldCurveSystem, HopfCurveSystem, can_switch_at, start_fold_curve_at, start_hopf_curve_at};
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions, DefiningSystem};
use pkt_bif::matrix::{Matrix, norm_inf};
use pkt_bif::types::{BifurcationKind, Branch, CurvePoint};
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::test_problems::{Brusselator, GoodwinProblem};

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!((actual - expected).abs() <= tol, "{what}: got {actual}, expected {expected} (tolerance {tol:e})");
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

/// du/dt = l1 + l2 u - u^3. Parameters [l1, l2].
struct CuspNF;

impl BifurcationProblem for CuspNF {
    fn state_dim(&self) -> usize {
        1
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] + lambda[1] * u[0] - u[0] * u[0] * u[0];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(1, 1, &[lambda[1] - 3.0 * u[0] * u[0]]);
    }
}

/// du/dt = l1 u v - u^2 + 3uv,  dv/dt = l2 u - v + 2v^2.
///
/// A = [[l1 v - 2u + 3v, l1 u + 3u], [l2, -1 + 4v]]: not symmetric, not
/// diagonal, and both parameters appear in A, so both components of g_lambda
/// are non-trivial (an earlier Delphi version had l1 additive, making g_l1
/// identically zero and half the check vacuous).
struct Coupled2;

impl BifurcationProblem for Coupled2 {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] * u[0] * u[1] - u[0] * u[0] + 3.0 * u[0] * u[1];
        r[1] = lambda[1] * u[0] - u[1] + 2.0 * u[1] * u[1];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(
            2,
            2,
            &[lambda[0] * u[1] - 2.0 * u[0] + 3.0 * u[1], lambda[0] * u[0] + 3.0 * u[0], lambda[1], -1.0 + 4.0 * u[1]],
        );
    }
}

/// The cusp normal form with a slaved second variable, dv/dt = -v. The fold
/// curve is the same cusp, but n = 2 exercises the block copy of F_u into DG,
/// the n-fold B contraction in g_u and the transpose behind psi; at n = 1 all
/// three are scalars and a mistake in any of them can hide.
struct CuspPlusSlave;

impl BifurcationProblem for CuspPlusSlave {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] + lambda[1] * u[0] - u[0] * u[0] * u[0];
        r[1] = -u[1];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[lambda[1] - 3.0 * u[0] * u[0], 0.0, 0.0, -1.0]);
    }
}

/// The Bogdanov-Takens normal form: dx/dt = y, dy/dt = b1 + b2 x + x^2 + x y.
/// Parameters [b1, b2].
///
/// On equilibria A = [[0, 1], [b2 + 2x, x]], so folds have b2 = -2x and
/// b1 = x^2: the parabola b1 = b2^2/4. There A = [[0,1],[0,x]] with
/// eigenvalues 0 and x, so the zero is double at x = 0: the BT at (0, 0).
/// <p, q> = -x vanishes linearly there, and the fold coefficient, carrying
/// 1/<p,q>, has a pole: the trap the cusp test must not fall into.
struct BogdanovTakensNF;

impl BifurcationProblem for BogdanovTakensNF {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = u[1];
        r[1] = lambda[0] + lambda[1] * u[0] + u[0] * u[0] + u[0] * u[1];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[0.0, 1.0, lambda[1] + 2.0 * u[0] + u[1], u[0]]);
    }
}

/// Zero-Hopf by construction: the cusp normal form in x, plus a decoupled
/// (y, z) block with eigenvalues (l2 - c) +/- i w. On the fold curve at
/// l2 = c a zero coexists with +/- i w: a ZH placed where it is wanted, at
/// l2 = 1.5 with omega = 2. The null vectors stay (1, 0, 0), so the BT test
/// is 1 and the fold coefficient is -3x: only the ZH branch is exercised.
struct ZeroHopfModel;

const ZH_C: f64 = 1.5;
const ZH_W: f64 = 2.0;

impl BifurcationProblem for ZeroHopfModel {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let mu = lambda[1] - ZH_C;
        r[0] = lambda[0] + lambda[1] * u[0] - u[0] * u[0] * u[0];
        r[1] = mu * u[1] - ZH_W * u[2];
        r[2] = ZH_W * u[1] + mu * u[2];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let mu = lambda[1] - ZH_C;
        *j = Matrix::from_row_major(3, 3, &[lambda[1] - 3.0 * u[0] * u[0], 0.0, 0.0, 0.0, mu, -ZH_W, 0.0, ZH_W, mu]);
    }
}

/// The closed-form gradients against finite differences of g, under whatever
/// borders the functional carries. `require_non_trivial` guards against two
/// zeros agreeing.
fn check_gradients_agree<P: BifurcationProblem>(bf: &mut BorderedFunctional<P>, u: &[f64], lambda: &[f64], what: &str, tol: f64, require_non_trivial: bool) {
    let g = bf.evaluate(u, lambda).unwrap_or_else(|e| panic!("{what}: g evaluates ({e})"));
    close(bf.dual_g(), g, 1e-9, &format!("{what}: the primal and transposed solves agree on g"));

    let gu = bf.gradient_u(u, lambda).unwrap_or_else(|e| panic!("{what}: g_u closed form ({e})"));
    let gu_fd = bf.gradient_u_by_fd(u, lambda).unwrap_or_else(|e| panic!("{what}: g_u by finite differences ({e})"));
    let d = max_abs_diff(&gu, &gu_fd);
    assert!(d < tol, "{what}: g_u closed form {gu:?} matches finite differences {gu_fd:?} (max |diff| = {d:.3e} < {tol:e})");
    if require_non_trivial {
        assert!(norm_inf(&gu) > 1e-3, "{what}: g_u is not identically zero (|g_u|_inf = {:.3e}), so that comparison is not two zeros agreeing", norm_inf(&gu));
    }

    let gl = bf.gradient_lambda(u, lambda).unwrap_or_else(|e| panic!("{what}: g_lambda ({e})"));
    let gl_fd = bf.gradient_lambda_by_fd(u, lambda).unwrap_or_else(|e| panic!("{what}: g_lambda by finite differences ({e})"));
    let d = max_abs_diff(&gl, &gl_fd);
    assert!(d < tol, "{what}: g_lambda {gl:?} matches finite differences {gl_fd:?} (max |diff| = {d:.3e} < {tol:e})");
}

// ---- Codim-2: the bordered functional on a known case ----

#[test]
fn bordered_functional_on_the_cusp_normal_form() {
    let mut bf = BorderedFunctional::new(CuspNF).unwrap();

    // Away from the fold: A = l2 - 3u^2 = 0.25, so g = -0.25.
    let (u, lambda) = ([0.5], [0.0, 1.0]);
    let g = bf.evaluate(&u, &lambda).expect("cusp: g evaluates");
    close(g, 3.0 * 0.25 - 1.0, 1e-12, "cusp: g = 3u^2 - l2, by hand from the 2x2 bordered system");

    let gu = bf.gradient_u(&u, &lambda).expect("cusp: g_u computed");
    close(gu[0], 6.0 * 0.5, 1e-6, "cusp: g_u = 6u = 3, the hand-computed value");

    let gl = bf.gradient_lambda(&u, &lambda).expect("cusp: g_lambda computed");
    close(gl[0], 0.0, 1e-6, "cusp: g_l1 = 0 - the fold condition does not see l1");
    close(gl[1], -1.0, 1e-6, "cusp: g_l2 = -1, the hand-computed value");

    // AT the fold A = 0; the bordered solve is perfectly ordinary there.
    let u = [(1.0f64 / 3.0).sqrt()];
    let g = bf.evaluate(&u, &lambda).expect("cusp: the bordered solve succeeds AT the fold, where A is singular");
    close(g, 0.0, 1e-12, "cusp: g = 0 at the fold, which makes it the fold test function");

    check_gradients_agree(&mut bf, &u, &lambda, "cusp at the fold", 1e-6, true);
}

// ---- Codim-2: gradients against finite differences of g ----

#[test]
fn gradients_against_finite_differences_of_g() {
    let mut bf = BorderedFunctional::new(Coupled2).unwrap();
    let (u, lambda) = ([0.7, -0.4], [0.3, 1.5]);
    check_gradients_agree(&mut bf, &u, &lambda, "coupled, default borders", 1e-6, true);

    // The borders define g; after re-bordering g and its gradients change
    // together and must stay consistent.
    let v_before = bf.border_v().to_vec();
    bf.reborder_from_last().expect("coupled: re-bordering on phi and psi");
    assert!(max_abs_diff(&v_before, bf.border_v()) > 1e-3, "coupled: re-bordering actually changed the borders");
    check_gradients_agree(&mut bf, &u, &lambda, "coupled, adaptive borders", 1e-6, true);

    // A different point, to be sure nothing was memoised.
    check_gradients_agree(&mut bf, &[-1.1, 0.9], &[-0.2, 0.6], "coupled, second point", 1e-6, true);
}

// ---- A real model, and a documented degenerate one ----

#[test]
fn gradients_on_goodwin() {
    // Goodwin(4), dimension 4, no special structure at this point. (The
    // Delphi test passes lambda = (1, 6); Goodwin reads only lambda[0], so
    // the second gradient entry is zero both ways.)
    let mut bf = BorderedFunctional::new(GoodwinProblem::new(4)).unwrap();
    check_gradients_agree(&mut bf, &[0.6, 0.7, 0.8, 0.9], &[1.0, 6.0], "Goodwin(4)", 1e-5, true);
}

#[test]
fn brusselator_g_is_identically_one() {
    // A = [[a, b], [-a-1, -b]]: with borders e_0 the solve gives
    // g = -(a + b phi_1) = 1 whatever u, A and B are, so g_u = 0 exactly and
    // comparing it against finite differences proves nothing. Asserted so
    // that nobody reads a passing Brusselator line as evidence.
    let mut bf = BorderedFunctional::new(Brusselator).unwrap();
    let u = Brusselator::equilibrium(1.0, 2.0);
    let lambda = [1.0, 2.0];
    let g = bf.evaluate(&u, &lambda).expect("Brusselator: g evaluates");
    close(g, 1.0, 1e-12, "Brusselator: g = 1 identically with borders e_0, NOT evidence about the gradient");
    let gu = bf.gradient_u(&u, &lambda).expect("Brusselator: g_u computed");
    close(norm_inf(&gu), 0.0, 1e-8, "Brusselator: g_u is exactly zero, so this model cannot test the gradient");
}

// ---- Codim-2: borders orthogonal to the null vector ----

#[test]
fn bad_borders_are_reported() {
    // For n = 1 the only degenerate border is the zero vector, which
    // set_borders accepts but the solve cannot use.
    let mut bf = BorderedFunctional::new(CuspNF).unwrap();
    bf.set_borders(&[0.0], &[0.0]).unwrap();
    let e = bf.evaluate(&[0.5], &[0.0, 1.0]).expect_err("a zero border makes the bordered matrix singular and the failure is reported");
    assert!(e.detail.contains("border"), "the message points at the borders rather than at the model: {}", e.detail);
}

// ---- Codim-2: continuing a fold curve ----
//
// The cusp normal form has its fold curve in closed form: F = 0 and
// F_u = l2 - 3u^2 = 0 give u = +/- sqrt(l2/3) and l1 = -2u^3, so
//
//     l1 = -2 (l2/3)^(3/2) on u = +sqrt(l2/3),   l1 = +2 (l2/3)^(3/2) on u < 0,
//
// meeting at the origin. Every accepted point must land on it: an external
// check that nothing in the library knows.

/// The defining system's Jacobian against central differences of its own
/// residual. The curve tests do NOT cover it: Newton converges with a wrong
/// Jacobian, only more slowly (Delphi zeroed the fold row's parameter columns
/// and every curve check still passed; only the point count moved, 33 to 49).
fn check_defining_jacobian(sys: &dyn DefiningSystem, x: &[f64], what: &str, tol: f64) {
    let n = sys.system_dim();
    let mut dg = Matrix::zeros(n - 1, n);
    sys.jacobian(x, &mut dg);
    let (mut worst, mut at) = (0.0, (0, 0));
    for col in 0..n {
        let h = 1e-6 * x[col].abs().max(1.0);
        let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
        xp[col] += h;
        xm[col] -= h;
        let (mut rp, mut rm) = (vec![0.0; n - 1], vec![0.0; n - 1]);
        sys.residual(&xp, &mut rp);
        sys.residual(&xm, &mut rm);
        for row in 0..n - 1 {
            let d = (dg[(row, col)] - (rp[row] - rm[row]) / (2.0 * h)).abs();
            if d > worst {
                worst = d;
                at = (row, col);
            }
        }
    }
    assert!(
        worst < tol,
        "{what}: the defining-system Jacobian matches central differences of its residual (worst |diff| = {worst:.3e} at row {}, column {}; tol {tol:e})",
        at.0,
        at.1
    );
}

fn cusp_options() -> ContinuationOptions {
    ContinuationOptions { parameter_min: 0.05, parameter_max: 3.0, max_points: 400, ..ContinuationOptions::default() }
}

/// Trace a fold curve of a cusp-type problem from (u0, l2 = 1) with x =
/// (u, l2, l1): parameter p = 1 (l2) primary, q = 0 (l1).
fn trace_cusp<P: BifurcationProblem>(problem: P, u0: &[f64], direction: i32, check_jacobian: bool, what: &str) -> Branch {
    let opts = cusp_options();
    let sys = FoldCurveSystem::new(problem, &[0.0, 1.0], 1, 0, &opts).unwrap();
    let x0 = sys.pack(u0, 1.0, -2.0 * u0[0].powi(3));
    sys.seed_borders(&x0).unwrap_or_else(|e| panic!("{what}: borders seeded from the null vector at the start ({e})"));
    if check_jacobian {
        check_defining_jacobian(&sys, &x0, what, 1e-6);
    }
    let mut engine = ContinuationEngine::new(sys, opts);
    engine.initialise(&x0, direction).unwrap_or_else(|e| panic!("{what}: the starting point corrects onto the curve ({e})"));
    engine.run();
    engine.into_branch()
}

/// Worst deviations from the closed form on the half of sign `half`:
/// (|u - u*| and any slaved variable, |l1 - l1*|), skipping l2 < 0.
fn worst_against_cusp(branch: &Branch, half: f64) -> (f64, f64) {
    let (mut wu, mut wl) = (0.0f64, 0.0f64);
    for p in &branch.points {
        let (l1, l2) = (p.lambda[0], p.lambda[1]);
        if l2 < 0.0 {
            continue;
        }
        let u_star = half * (l2 / 3.0).sqrt();
        wu = wu.max((p.u[0] - u_star).abs());
        for v in &p.u[1..] {
            wu = wu.max(v.abs());
        }
        wl = wl.max((l1 + 2.0 * u_star.powi(3)).abs());
    }
    (wu, wl)
}

fn span_l2(branch: &Branch) -> (f64, f64) {
    branch.points.iter().map(|p| p.lambda[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)))
}

#[test]
fn fold_curve_of_the_cusp_against_its_closed_form() {
    let branch = trace_cusp(CuspNF, &[(1.0f64 / 3.0).sqrt()], 1, true, "fold curve at the start");
    assert!(branch.points.len() > 20, "fold curve: the curve was traced ({} points)", branch.points.len());
    let (lo, hi) = span_l2(&branch);
    assert!(hi - lo > 1.0, "fold curve: it covered a real span of l2 ({lo:.4} to {hi:.4}), so the check is not about one point");
    let (wu, wl) = worst_against_cusp(&branch, 1.0);
    assert!(wu < 1e-8, "fold curve: u = sqrt(l2/3) at every point (worst |diff| = {wu:.3e})");
    assert!(wl < 1e-8, "fold curve: l1 = -2 (l2/3)^(3/2) at every point (worst |diff| = {wl:.3e})");
}

#[test]
fn fold_curve_from_the_other_side_finds_the_other_half() {
    // If the sign of the null vector or of g leaked into the answer, both
    // starts would converge onto the same half.
    let branch = trace_cusp(CuspNF, &[-(1.0f64 / 3.0).sqrt()], 1, false, "fold curve (lower half)");
    assert!(branch.points.len() > 20, "fold curve (lower half): traced ({} points)", branch.points.len());
    let (_, wl) = worst_against_cusp(&branch, -1.0);
    assert!(wl < 1e-8, "fold curve: the u < 0 start traces the OTHER half, l1 = +2 (l2/3)^(3/2) (worst |diff| = {wl:.3e})");
}

#[test]
fn fold_curve_toward_the_cusp() {
    // The demanding direction: as l2 -> 0 the two fold branches merge and the
    // curve's own tangent turns.
    let branch = trace_cusp(CuspNF, &[(1.0f64 / 3.0).sqrt()], -1, false, "toward the cusp");
    let (lo, _) = span_l2(&branch);
    assert!(lo < 0.2, "toward the cusp: it got close to l2 = 0 (reached {lo:.4}), where the two fold branches merge");
    let (_, wl) = worst_against_cusp(&branch, 1.0);
    assert!(wl < 1e-8, "toward the cusp: still on l1 = -2 (l2/3)^(3/2) (worst |diff| = {wl:.3e})");
}

#[test]
fn fold_curve_in_two_variables() {
    let branch = trace_cusp(CuspPlusSlave, &[(1.0f64 / 3.0).sqrt(), 0.0], 1, true, "cusp in 2 variables");
    let (_, hi) = span_l2(&branch);
    assert!(hi > 2.0, "cusp in 2 variables: traced out to l2 = {hi:.4}");
    let (wu, wl) = worst_against_cusp(&branch, 1.0);
    assert!(wu < 1e-8, "cusp in 2 variables: u = sqrt(l2/3) and v = 0 throughout (worst |diff| = {wu:.3e})");
    assert!(wl < 1e-8, "cusp in 2 variables: l1 matches the closed form (worst |diff| = {wl:.3e}), so the n>1 indexing in DG and the n-fold B contraction are right");
}

#[test]
fn fold_curve_jacobian_on_a_non_symmetric_problem() {
    // Not in Delphi's suite. Every cusp problem above has a symmetric F_u
    // (1x1, or diagonal), so a transposed F_u block in DG passed all of them;
    // found by mutation. Coupled2's Jacobian is neither symmetric nor
    // diagonal. The point need not be on a fold: the identity holds anywhere.
    let sys = FoldCurveSystem::new(Coupled2, &[0.3, 1.5], 0, 1, &ContinuationOptions::default()).unwrap();
    let x = sys.pack(&[0.7, -0.4], 0.3, 1.5);
    sys.seed_borders(&x).unwrap();
    check_defining_jacobian(&sys, &x, "Coupled2 fold system", 1e-6);
    // And with the parameters the other way round, x = (u, l2, l1).
    let sys = FoldCurveSystem::new(Coupled2, &[0.3, 1.5], 1, 0, &ContinuationOptions::default()).unwrap();
    let x = sys.pack(&[-1.1, 0.9], 0.6, -0.2);
    sys.seed_borders(&x).unwrap();
    check_defining_jacobian(&sys, &x, "Coupled2 fold system, parameters swapped", 1e-6);
}

// ---- Codim-2: cusp, Bogdanov-Takens and zero-Hopf detection ----

fn run_fold_curve<P: BifurcationProblem>(problem: P, lambda0: &[f64], u0: &[f64], (value_p, value_q): (f64, f64), direction: i32, opts: ContinuationOptions, what: &str) -> Branch {
    let sys = FoldCurveSystem::new(problem, lambda0, 1, 0, &opts).unwrap();
    let x0 = sys.pack(u0, value_p, value_q);
    sys.seed_borders(&x0).unwrap_or_else(|e| panic!("{what}: borders seeded ({e})"));
    let mut engine = ContinuationEngine::new(sys, opts);
    engine.initialise(&x0, direction).unwrap_or_else(|e| panic!("{what}: initialised ({e})"));
    engine.run();
    engine.into_branch()
}

fn count(branch: &Branch, kind: BifurcationKind) -> usize {
    branch.bifurcations.iter().filter(|b| b.kind == kind).count()
}

#[test]
fn cusp_detected_on_the_cusp_normal_form() {
    // Parametrised by u the fold curve is l2 = 3u^2, l1 = -2u^3: smooth
    // through the origin, so continuation runs straight through the cusp and
    // a = -3u changes sign there.
    let opts = ContinuationOptions { parameter_min: -0.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    let u_star = (1.0f64 / 3.0).sqrt();
    let branch = run_fold_curve(CuspNF, &[0.0, 1.0], &[u_star], (1.0, -2.0 * u_star.powi(3)), -1, opts, "cusp detection");
    let cusps: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::Cusp).collect();
    assert!(!cusps.is_empty(), "cusp detection: a cusp was found ({} bifurcations in all)", branch.bifurcations.len());
    let best = cusps.iter().map(|b| b.point.lambda[1].abs()).fold(f64::INFINITY, f64::min);
    assert!(best < 1e-4, "cusp detection: it sits at l2 = 0, the analytic cusp point (|l2| = {best:.3e})");
}

#[test]
fn bogdanov_takens_detected_and_not_mistaken_for_a_cusp() {
    // Through (b1, b2) = (0, 0) the fold coefficient changes sign through its
    // POLE: a BT must be reported and a cusp must not.
    let opts = ContinuationOptions { parameter_min: -1.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    // x = 0.5 gives b2 = -1, b1 = 0.25, y = 0.
    let branch = run_fold_curve(BogdanovTakensNF, &[0.25, -1.0], &[0.5, 0.0], (-1.0, 0.25), 1, opts, "BT detection");

    let worst = branch.points.iter().map(|p| (p.lambda[0] - p.lambda[1] * p.lambda[1] / 4.0).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-8, "BT detection: the curve is the parabola b1 = b2^2/4 (worst |diff| = {worst:.3e})");

    let bts: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::BogdanovTakens).collect();
    assert!(!bts.is_empty(), "BT detection: a Bogdanov-Takens point was found");
    let best = bts.iter().map(|b| b.point.lambda[1].abs()).fold(f64::INFINITY, f64::min);
    assert!(best < 1e-4, "BT detection: it sits at b2 = 0, the analytic BT point (|b2| = {best:.3e})");
    assert_eq!(count(&branch, BifurcationKind::Cusp), 0, "BT detection: NO cusp reported - the fold coefficient changes sign through its pole, not through zero");
    assert_eq!(count(&branch, BifurcationKind::ZeroHopf), 0, "BT detection: no zero-Hopf either - the bialternate determinant vanishes at a double zero too");
    // The bialternate zero at the double eigenvalue would otherwise come out
    // as a neutral saddle (two real eigenvalues, both 0, summing to zero).
    // Counting everything is what makes its suppression visible.
    let kinds: Vec<_> = branch.bifurcations.iter().map(|b| b.kind).collect();
    assert_eq!(branch.bifurcations.len(), 1, "BT detection: exactly one bifurcation on the whole curve, the bialternate zero suppressed rather than relabelled: {kinds:?}");
}

#[test]
fn bogdanov_takens_declines_name_their_reasons() {
    // Not in Delphi's suite. At the BT both the cusp and the ZH test
    // functions change sign too; each must be declined for the RIGHT reason.
    // (Without the ZH double-zero guard the later spectrum checks still
    // decline it, so the count above cannot tell; found by mutation.)
    let opts = ContinuationOptions { parameter_min: -1.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    let sys = FoldCurveSystem::new(BogdanovTakensNF, &[0.25, -1.0], 1, 0, &opts).unwrap();
    let x0 = sys.pack(&[0.5, 0.0], -1.0, 0.25);
    sys.seed_borders(&x0).unwrap();
    let mut engine = ContinuationEngine::new(sys, opts);
    let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink = declined.clone();
    engine.on_declined(move |d| sink.borrow_mut().push((d.kind, d.detail.clone())));
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    let declined = declined.borrow();
    let cusp = declined.iter().find(|(k, _)| *k == BifurcationKind::Cusp).expect("the cusp test's sign change at the BT was declined");
    assert!(cusp.1.contains("pole"), "the cusp candidate is declined as a's pole: {}", cusp.1);
    let zh = declined.iter().find(|(k, _)| *k == BifurcationKind::ZeroHopf).expect("the ZH test's sign change at the BT was declined");
    assert!(zh.1.contains("double"), "the ZH candidate is declined because the zero is double: {}", zh.1);
}

#[test]
fn fold_coefficient_along_the_bogdanov_takens_curve() {
    // Not in Delphi's suite: the VALUE of the cusp test function, which no
    // detection test reads (dropping the division by <p,q>, or forming
    // B(p,p) for B(q,q), passed them all; found by mutation). On the BT
    // normal form's fold curve q = (1,0), p ~ (-x, 1), B(q,q) = (0, 2), so
    // a = 1/2 <p,B(q,q)> / <p,q> = -1/x: |a| = 1/|x| whatever the signs of p
    // and q. <p,q> != 1 here, unlike the cusp normal form's.
    let opts = ContinuationOptions { parameter_min: -1.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    let branch = run_fold_curve(BogdanovTakensNF, &[0.25, -1.0], &[0.5, 0.0], (-1.0, 0.25), 1, opts, "fold coefficient");
    let mut checked = 0;
    for p in branch.points.iter().filter(|p| p.u[0].abs() > 0.1) {
        let a = p.test_functions[0];
        let expected = 1.0 / p.u[0].abs();
        assert!((a.abs() - expected).abs() < 1e-5 * expected, "fold coefficient at x = {:.4}: |a| = {:.8}, closed form 1/|x| = {expected:.8}", p.u[0], a.abs());
        checked += 1;
    }
    assert!(checked > 10, "fold coefficient: checked at {checked} points");
}

#[test]
fn zero_hopf_detected_where_it_was_built() {
    let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: 2.5, max_points: 600, ..ContinuationOptions::default() };
    let u_star = (1.0f64 / 3.0).sqrt();
    let branch = run_fold_curve(ZeroHopfModel, &[0.0, 1.0], &[u_star, 0.0, 0.0], (1.0, -2.0 * u_star.powi(3)), 1, opts, "ZH detection");
    let zhs: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::ZeroHopf).collect();
    assert!(!zhs.is_empty(), "ZH detection: a zero-Hopf point was found");
    let best_l = zhs.iter().map(|b| (b.point.lambda[1] - ZH_C).abs()).fold(f64::INFINITY, f64::min);
    let best_w = zhs.iter().map(|b| (b.normal_form.get_or("omega", 0.0) - ZH_W).abs()).fold(f64::INFINITY, f64::min);
    assert!(best_l < 1e-5, "ZH detection: at l2 = {ZH_C}, where the pair becomes imaginary by construction (|diff| = {best_l:.3e})");
    assert!(best_w < 1e-5, "ZH detection: with omega = {ZH_W}, the frequency the model was built with (|diff| = {best_w:.3e})");
    assert_eq!(count(&branch, BifurcationKind::BogdanovTakens), 0, "ZH detection: not mistaken for a BT - the zero eigenvalue here is simple");
}

#[test]
fn fold_curve_reborders_at_each_point() {
    // Not in Delphi's suite: the hook itself. From deliberately skewed
    // borders (0.8, 0.6), re-bordering brings v back to the null direction
    // (1, 0) of CuspPlusSlave; with it off, v stays put.
    let opts = cusp_options();
    let u_star = (1.0f64 / 3.0).sqrt();
    for on in [true, false] {
        let sys = FoldCurveSystem::new(CuspPlusSlave, &[0.0, 1.0], 1, 0, &opts).unwrap();
        let x0 = sys.pack(&[u_star, 0.0], 1.0, -2.0 * u_star.powi(3));
        sys.set_borders(&[0.8, 0.6], &[0.8, 0.6]).unwrap();
        sys.set_auto_reborder(on);
        let mut engine = ContinuationEngine::new(&sys, opts.clone());
        engine.initialise(&x0, 1).unwrap();
        for _ in 0..5 {
            engine.step();
        }
        let v = sys.functional().border_v().to_vec();
        if on {
            assert!((v[0] - 1.0).abs() < 1e-9 && v[1].abs() < 1e-9, "re-bordering on: v follows the null vector (1, 0): {v:?}");
        } else {
            assert!(v == [0.8, 0.6], "re-bordering off: v stays where it was put: {v:?}");
        }
    }
}

// ---- Codim-2: the bialternate functional ----

/// The Brusselator with a third, slaved variable dz/dt = -z. The Hopf locus
/// is unchanged (B = 1 + A^2, omega = A at (A, B/A, 0)), but at n = 3 the
/// bialternate product is 3x3 instead of the 1x1 trace it is at n = 2, so the
/// pair enumeration and the assembly of dM/dx are genuinely exercised.
struct Brusselator3;

impl BifurcationProblem for Brusselator3 {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let (a, b) = (lambda[0], lambda[1]);
        r[0] = a - (b + 1.0) * u[0] + u[0] * u[0] * u[1];
        r[1] = b * u[0] - u[0] * u[0] * u[1];
        r[2] = -u[2];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let b = lambda[1];
        *j = Matrix::from_row_major(
            3,
            3,
            &[-(b + 1.0) + 2.0 * u[0] * u[1], u[0] * u[0], 0.0, b - 2.0 * u[0] * u[1], -u[0] * u[0], 0.0, 0.0, 0.0, -1.0],
        );
    }
}

/// h's gradients against finite differences of h.
fn check_h_gradients<P: BifurcationProblem>(bf: &mut BialternateFunctional<P>, u: &[f64], lambda: &[f64], what: &str, tol: f64) {
    let h = bf.evaluate(u, lambda).unwrap_or_else(|e| panic!("{what}: h evaluates ({e})"));
    close(bf.dual_h(), h, 1e-9, &format!("{what}: the primal and transposed solves agree on h"));
    let hu = bf.gradient_u(u, lambda).unwrap();
    let hu_fd = bf.gradient_u_by_fd(u, lambda).unwrap();
    let d = max_abs_diff(&hu, &hu_fd);
    assert!(d < tol, "{what}: h_u {hu:?} matches finite differences {hu_fd:?} (max |diff| = {d:.3e})");
    assert!(norm_inf(&hu) > 1e-3, "{what}: h_u is not identically zero (|h_u|_inf = {:.3e})", norm_inf(&hu));
    let hl = bf.gradient_lambda(u, lambda).unwrap();
    let hl_fd = bf.gradient_lambda_by_fd(u, lambda).unwrap();
    let d = max_abs_diff(&hl, &hl_fd);
    assert!(d < tol, "{what}: h_lambda {hl:?} matches finite differences {hl_fd:?} (max |diff| = {d:.3e})");
}

#[test]
fn the_bialternate_product_is_linear_in_a() {
    // What makes dM/dx = 2 (dA/dx) (.) I exact. Asserted, not assumed: a
    // constant term or a nonlinearity would quietly break the whole gradient.
    let a = Matrix::from_fn(3, 3, |k, j| 1.0 + (k * 3 + j) as f64);
    let b = Matrix::from_fn(3, 3, |k, j| 0.5 - 0.25 * k as f64 + 0.7 * j as f64);
    let sum = Matrix::from_fn(3, 3, |k, j| a[(k, j)] + 2.5 * b[(k, j)]);
    let (ba, bb, bs) = (bialternate(&a), bialternate(&b), bialternate(&sum));
    let mut d = 0.0f64;
    for k in 0..ba.rows() {
        for j in 0..ba.cols() {
            d = d.max((bs[(k, j)] - (ba[(k, j)] + 2.5 * bb[(k, j)])).abs());
        }
    }
    close(d, 0.0, 1e-12, "the bialternate product is linear in A");
}

#[test]
fn bialternate_gradients_on_the_brusselator() {
    // At n = 2 the product is 1x1 (the trace): nearly trivial, kept as Delphi
    // has it. The n = 3 and Goodwin cases below carry the weight.
    let mut bf = BialternateFunctional::new(Brusselator).unwrap();
    let u = Brusselator::equilibrium(1.0, 1.6);
    check_h_gradients(&mut bf, &u, &[1.0, 1.6], "bialternate", 1e-5);
}

#[test]
fn bialternate_gradients_at_n_3() {
    let mut bf = BialternateFunctional::new(Brusselator3).unwrap();
    assert_eq!(bf.bialternate_dim(), 3, "bialternate at n = 3: the product is 3x3, a real bordered solve");
    check_h_gradients(&mut bf, &[1.0, 1.6, 0.3], &[1.0, 1.6], "bialternate at n = 3", 1e-5);
}

#[test]
fn bialternate_gradients_on_a_non_symmetric_product() {
    // Both Brusselators have a symmetric M, so phi = psi and swapping them
    // in the gradient changed nothing (Delphi verified). Goodwin's cyclic
    // chain has no such symmetry. (lambda = (1, 6) as in Delphi; Goodwin
    // reads only lambda[0].)
    let mut bf = BialternateFunctional::new(GoodwinProblem::new(3)).unwrap();
    let (u, lambda) = ([0.6, 0.7, 0.8], [1.0, 6.0]);
    bf.evaluate(&u, &lambda).unwrap();
    let d = max_abs_diff(bf.phi(), bf.psi());
    assert!(d > 1e-3, "non-symmetric: phi and psi genuinely differ here (max |phi - psi| = {d:.3e})");
    check_h_gradients(&mut bf, &u, &lambda, "bialternate, non-symmetric", 1e-4);
}

// ---- Codim-2: continuing a Hopf curve ----
//
// The Brusselator's Hopf locus in (A, B) is B = 1 + A^2 with omega = A at
// the equilibrium (A, B/A). Nothing in the library knows either fact.

fn trace_brusselator_hopf<P: BifurcationProblem>(problem: P, u0: &[f64], what: &str) -> (Branch, Vec<Option<f64>>) {
    let opts = ContinuationOptions { parameter_min: 0.4, parameter_max: 2.5, max_points: 600, ..ContinuationOptions::default() };
    let sys = HopfCurveSystem::new(problem, &[1.0, 2.0], 0, 1, &opts).unwrap();
    let x0 = sys.pack(u0, 1.0, 2.0);
    sys.seed_borders(&x0).unwrap_or_else(|e| panic!("{what}: borders seeded ({e})"));
    sys.set_auto_reborder(false);
    check_defining_jacobian(&sys, &x0, what, 1e-5);
    sys.set_auto_reborder(true);
    let mut engine = ContinuationEngine::new(&sys, opts);
    engine.initialise(&x0, 1).unwrap_or_else(|e| panic!("{what}: the starting point corrects onto the curve ({e})"));
    engine.run();
    let branch = engine.into_branch();
    let omegas = branch.points.iter().map(|p| sys.omega_at(&sys.pack(&p.u, p.lambda[0], p.lambda[1]))).collect();
    (branch, omegas)
}

fn check_omega_is_a(branch: &Branch, omegas: &[Option<f64>], what: &str) {
    // The check that says the curve is Hopf points, not neutral saddles: the
    // bialternate functional cannot tell them apart by itself.
    let with_pair = omegas.iter().filter(|w| w.is_some()).count();
    assert_eq!(with_pair, branch.points.len(), "{what}: every point carries an imaginary pair, so none is a neutral saddle");
    let worst = branch.points.iter().zip(omegas).map(|(p, w)| (w.unwrap() - p.lambda[0]).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-7, "{what}: omega = A along it, the closed-form frequency (worst |diff| = {worst:.3e})");
}

#[test]
fn hopf_curve_of_the_brusselator() {
    let (branch, omegas) = trace_brusselator_hopf(Brusselator, &Brusselator::equilibrium(1.0, 2.0), "Hopf curve");
    assert!(branch.points.len() > 20, "Hopf curve: traced ({} points)", branch.points.len());
    let (lo, hi) = branch.points.iter().map(|p| p.lambda[0]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    assert!(hi - lo > 0.5, "Hopf curve: it covered a real span of A ({lo:.4} to {hi:.4})");
    let (mut wl, mut wu) = (0.0f64, 0.0f64);
    for p in &branch.points {
        let (a, b) = (p.lambda[0], p.lambda[1]);
        wl = wl.max((b - (1.0 + a * a)).abs());
        wu = wu.max((p.u[0] - a).abs()).max((p.u[1] - b / a).abs());
    }
    assert!(wl < 1e-8, "Hopf curve: B = 1 + A^2 at every point (worst |diff| = {wl:.3e})");
    assert!(wu < 1e-8, "Hopf curve: the state is the equilibrium (A, B/A) throughout (worst |diff| = {wu:.3e})");
    check_omega_is_a(&branch, &omegas, "Hopf curve");
}

#[test]
fn hopf_curve_at_n_3() {
    let (branch, omegas) = trace_brusselator_hopf(Brusselator3, &[1.0, 2.0, 0.0], "Hopf curve at n = 3");
    let hi = branch.points.iter().map(|p| p.lambda[0]).fold(f64::NEG_INFINITY, f64::max);
    assert!(hi > 2.0, "Hopf curve at n = 3: traced out to A = {hi:.4}");
    let (mut wl, mut wz) = (0.0f64, 0.0f64);
    for p in &branch.points {
        wl = wl.max((p.lambda[1] - (1.0 + p.lambda[0] * p.lambda[0])).abs());
        wz = wz.max(p.u[2].abs());
    }
    assert!(wl < 1e-8, "Hopf curve at n = 3: B = 1 + A^2 throughout (worst |diff| = {wl:.3e}), so the 3x3 assembly and its gradient are right");
    assert!(wz < 1e-8, "Hopf curve at n = 3: z stays at zero (worst |diff| = {wz:.3e})");
    check_omega_is_a(&branch, &omegas, "Hopf curve at n = 3");
}

/// The Brusselator with its decoupled variable FIRST: u = (z, x, y). The
/// bialternate pairs are ordered (x,z), (y,z), (y,x), so M's null vector at a
/// Hopf point is e_2 - orthogonal to the default border e_0, which makes the
/// bordered matrix singular until the borders are taken from the null space.
struct BrusselatorZFirst;

impl BifurcationProblem for BrusselatorZFirst {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let (a, b, x, y) = (lambda[0], lambda[1], u[1], u[2]);
        r[0] = -u[0];
        r[1] = a - (b + 1.0) * x + x * x * y;
        r[2] = b * x - x * x * y;
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let (b, x, y) = (lambda[1], u[1], u[2]);
        *j = Matrix::from_row_major(3, 3, &[-1.0, 0.0, 0.0, 0.0, -(b + 1.0) + 2.0 * x * y, x * x, 0.0, b - 2.0 * x * y, -x * x]);
    }
}

/// The Brusselator driving a third variable: dz/dt = x - A - z. z = 0 at the
/// equilibrium and F_u is block triangular, so the Hopf locus is still
/// B = 1 + A^2 with omega = A; but z now appears in the eigenvectors, so M's
/// null vector rotates along the curve and re-bordering has work to do.
struct BrusselatorDriven;

impl BifurcationProblem for BrusselatorDriven {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let (a, b) = (lambda[0], lambda[1]);
        r[0] = a - (b + 1.0) * u[0] + u[0] * u[0] * u[1];
        r[1] = b * u[0] - u[0] * u[0] * u[1];
        r[2] = u[0] - a - u[2];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let b = lambda[1];
        *j = Matrix::from_row_major(
            3,
            3,
            &[-(b + 1.0) + 2.0 * u[0] * u[1], u[0] * u[0], 0.0, b - 2.0 * u[0] * u[1], -u[0] * u[0], 0.0, 1.0, 0.0, -1.0],
        );
    }
}

#[test]
fn hopf_seed_takes_borders_from_the_null_space() {
    // Not in Delphi's suite (found by mutation: skipping the null space
    // passed everything, because in every other model here M's null vector
    // is e_0 itself). With z first the bootstrap from e_0 borders cannot
    // work: the bordered matrix is singular.
    let opts = ContinuationOptions { parameter_min: 0.4, parameter_max: 2.5, max_points: 600, ..ContinuationOptions::default() };
    let sys = HopfCurveSystem::new(BrusselatorZFirst, &[1.0, 2.0], 0, 1, &opts).unwrap();
    let x0 = sys.pack(&[0.0, 1.0, 2.0], 1.0, 2.0);
    sys.seed_borders(&x0).expect("z first: borders seeded from the null space of M");
    let v = sys.functional().border_v().to_vec();
    assert!(v[0].abs() < 1e-8 && (v[2].abs() - 1.0).abs() < 1e-8, "z first: the border is M's null vector e_2: {v:?}");
    let mut engine = ContinuationEngine::new(&sys, opts);
    engine.initialise(&x0, 1).expect("z first: initialised");
    engine.run();
    let branch = engine.into_branch();
    let worst = branch.points.iter().map(|p| (p.lambda[1] - (1.0 + p.lambda[0] * p.lambda[0])).abs()).fold(0.0, f64::max);
    assert!(branch.points.len() > 20 && worst < 1e-8, "z first: B = 1 + A^2 along {} points (worst |diff| = {worst:.3e})", branch.points.len());
}

#[test]
fn hopf_curve_reborders_as_its_null_vector_rotates() {
    // Not in Delphi's suite (found by mutation). With z driven by x, M's null
    // vector turns along the curve; re-bordering keeps v on it, so v moves.
    let opts = ContinuationOptions { parameter_min: 0.4, parameter_max: 2.5, max_points: 600, ..ContinuationOptions::default() };
    let mut moved = Vec::new();
    for on in [true, false] {
        let sys = HopfCurveSystem::new(BrusselatorDriven, &[1.0, 2.0], 0, 1, &opts).unwrap();
        let x0 = sys.pack(&[1.0, 2.0, 0.0], 1.0, 2.0);
        sys.seed_borders(&x0).unwrap();
        // The seed is M's right and left null vectors: M v = 0, M^T w = 0.
        // Here M is not symmetric, so taking one for the other shows (found
        // by mutation: a wrong but valid complement passes every curve test).
        let mut j = Matrix::zeros(3, 3);
        BrusselatorDriven.jacobian(&[1.0, 2.0, 0.0], &[1.0, 2.0], &mut j);
        let m = bialternate(&j);
        let (v, w) = (sys.functional().border_v().to_vec(), sys.functional().border_w().to_vec());
        assert!(norm_inf(&m.mul_vec(&v)) < 1e-8, "seed: M v = 0 for the border v = {v:?}");
        assert!(norm_inf(&m.mul_transpose_vec(&w)) < 1e-8, "seed: M^T w = 0 for the border w = {w:?}");
        sys.set_auto_reborder(on);
        let seeded = sys.functional().border_v().to_vec();
        let mut engine = ContinuationEngine::new(&sys, opts.clone());
        engine.initialise(&x0, 1).unwrap();
        engine.run();
        let branch = engine.into_branch();
        let worst = branch.points.iter().map(|p| (p.lambda[1] - (1.0 + p.lambda[0] * p.lambda[0])).abs()).fold(0.0, f64::max);
        assert!(branch.points.len() > 20 && worst < 1e-8, "driven z (re-border {on}): B = 1 + A^2 along {} points (worst |diff| = {worst:.3e})", branch.points.len());
        moved.push(max_abs_diff(&seeded, sys.functional().border_v()));
    }
    assert!(moved[0] > 1e-2, "re-bordering on: v followed the rotating null vector (moved {:.3e})", moved[0]);
    assert!(moved[1] == 0.0, "re-bordering off: v stayed where it was seeded (moved {:.3e})", moved[1]);
}

// ---- Codim-2: Bautin, BT and Hopf-Hopf on a Hopf curve ----

/// The Bautin normal form, dr/dt = r (m1 + m2 r^2 - r^4), rotating at w = 1.
/// Parameters [m1, m2]. At the origin A = [[m1, -w], [w, m1]]: the Hopf curve
/// is the LINE m1 = 0 with omega = w, and l1 = 2 m2 / omega (the normal-form
/// identity pinned in tests/normal_forms.rs) vanishes at m2 = 0, the Bautin
/// point. m1 never varies along the curve, so m2 is the primary parameter.
struct BautinNF;

const GH_W: f64 = 1.0;

impl BifurcationProblem for BautinNF {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let rr = u[0] * u[0] + u[1] * u[1];
        let g = lambda[0] + lambda[1] * rr - rr * rr;
        r[0] = g * u[0] - GH_W * u[1];
        r[1] = GH_W * u[0] + g * u[1];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let rr = u[0] * u[0] + u[1] * u[1];
        let g = lambda[0] + lambda[1] * rr - rr * rr;
        // dg/d(r^2) = m2 - 2 r^2; d(r^2)/dx = 2x, d(r^2)/dy = 2y.
        let (gx, gy) = ((lambda[1] - 2.0 * rr) * 2.0 * u[0], (lambda[1] - 2.0 * rr) * 2.0 * u[1]);
        *j = Matrix::from_row_major(2, 2, &[g + gx * u[0], gy * u[0] - GH_W, GH_W + gx * u[1], g + gy * u[1]]);
    }
}

/// Two independent oscillators, eigenvalues m1 +/- i w1 and a +/- i w2 at the
/// origin. Parameters [m1, a]. Following the first block's Hopf curve
/// (m1 = 0) in a, the second pair reaches the axis at a = 0: a Hopf-Hopf
/// point, non-resonant with w1 = 1, w2 = 2.
struct TwoOscillators;

const HH_W1: f64 = 1.0;
const HH_W2: f64 = 2.0;

impl BifurcationProblem for TwoOscillators {
    fn state_dim(&self) -> usize {
        4
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let r1 = u[0] * u[0] + u[1] * u[1];
        let r2 = u[2] * u[2] + u[3] * u[3];
        r[0] = lambda[0] * u[0] - HH_W1 * u[1] - u[0] * r1;
        r[1] = HH_W1 * u[0] + lambda[0] * u[1] - u[1] * r1;
        r[2] = lambda[1] * u[2] - HH_W2 * u[3] - u[2] * r2;
        r[3] = HH_W2 * u[2] + lambda[1] * u[3] - u[3] * r2;
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let r1 = u[0] * u[0] + u[1] * u[1];
        let r2 = u[2] * u[2] + u[3] * u[3];
        *j = Matrix::zeros(4, 4);
        j[(0, 0)] = lambda[0] - r1 - 2.0 * u[0] * u[0];
        j[(0, 1)] = -HH_W1 - 2.0 * u[0] * u[1];
        j[(1, 0)] = HH_W1 - 2.0 * u[1] * u[0];
        j[(1, 1)] = lambda[0] - r1 - 2.0 * u[1] * u[1];
        j[(2, 2)] = lambda[1] - r2 - 2.0 * u[2] * u[2];
        j[(2, 3)] = -HH_W2 - 2.0 * u[2] * u[3];
        j[(3, 2)] = HH_W2 - 2.0 * u[3] * u[2];
        j[(3, 3)] = lambda[1] - r2 - 2.0 * u[3] * u[3];
    }
}

/// Run a Hopf curve from x0 in `direction`; returns the branch and the
/// declined candidates as (kind, reason).
fn run_hopf_curve_declines<P: BifurcationProblem>(sys: &HopfCurveSystem<P>, x0: &[f64], direction: i32, opts: ContinuationOptions, what: &str) -> (Branch, Vec<(BifurcationKind, String)>) {
    sys.seed_borders(x0).unwrap_or_else(|e| panic!("{what}: borders seeded ({e})"));
    let mut engine = ContinuationEngine::new(sys, opts);
    let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let sink = declined.clone();
    engine.on_declined(move |d| sink.borrow_mut().push((d.kind, d.detail.clone())));
    engine.initialise(x0, direction).unwrap_or_else(|e| panic!("{what}: initialised ({e})"));
    engine.run();
    let declined = declined.borrow().clone();
    (engine.into_branch(), declined)
}

fn run_hopf_curve<P: BifurcationProblem>(sys: &HopfCurveSystem<P>, x0: &[f64], opts: ContinuationOptions, what: &str) -> Branch {
    run_hopf_curve_declines(sys, x0, 1, opts, what).0
}

/// The reason a candidate of `kind` was declined; panics if none was.
fn declined_reason(declined: &[(BifurcationKind, String)], kind: BifurcationKind, what: &str) -> String {
    declined.iter().find(|(k, _)| *k == kind).map(|(_, r)| r.clone()).unwrap_or_else(|| panic!("{what}: a {kind:?} candidate was declined; declines: {declined:?}"))
}

#[test]
fn bautin_detected_on_its_normal_form() {
    let opts = ContinuationOptions { parameter_min: -0.8, parameter_max: 0.8, max_points: 600, ..ContinuationOptions::default() };
    let sys = HopfCurveSystem::new(BautinNF, &[0.0, -0.5], 1, 0, &opts).unwrap();
    let branch = run_hopf_curve(&sys, &sys.pack(&[0.0, 0.0], -0.5, 0.0), opts, "Bautin");
    let worst = branch.points.iter().map(|p| p.lambda[0].abs().max(p.u[0].abs()).max(p.u[1].abs())).fold(0.0, f64::max);
    assert!(worst < 1e-8, "Bautin: the Hopf curve is m1 = 0 at the origin (worst |diff| = {worst:.3e})");
    let ghs: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::Bautin).collect();
    assert!(!ghs.is_empty(), "Bautin: a generalised Hopf point was found (out of {} bifurcations)", branch.bifurcations.len());
    let best = ghs.iter().map(|b| b.point.lambda[1].abs()).fold(f64::INFINITY, f64::min);
    assert!(best < 1e-4, "Bautin: it sits at m2 = 0, where l1 = 2 m2 / omega vanishes (|m2| = {best:.3e})");
}

#[test]
fn bogdanov_takens_from_the_hopf_side() {
    // The BT normal form's Hopf branch: x = 0, b1 = 0, b2 < 0, omega =
    // sqrt(-b2), the pair collapsing onto the origin at b2 = 0 - the same BT
    // the fold curve reaches. There the pair product and det F_u are the
    // same quantity, -b2, so ZH must decline to claim the point.
    let opts = ContinuationOptions { parameter_min: -1.2, parameter_max: 0.4, max_points: 600, ..ContinuationOptions::default() };
    let sys = HopfCurveSystem::new(BogdanovTakensNF, &[0.0, -1.0], 1, 0, &opts).unwrap();
    let (branch, declined) = run_hopf_curve_declines(&sys, &sys.pack(&[0.0, 0.0], -1.0, 0.0), 1, opts, "BT from the Hopf side");
    // Declined as the BT it is (not in Delphi's suite). The located point is
    // just on the Hopf side, with a tiny imaginary pair still present, so it
    // is the pair-at-zero guard that declines it, not the imaginary-pair one.
    let reason = declined_reason(&declined, BifurcationKind::ZeroHopf, "BT from the Hopf side");
    assert!(reason.contains("Bogdanov-Takens"), "BT from the Hopf side: the ZH candidate is declined as the BT: {reason}");

    let mut with_pair = 0;
    let mut worst = 0.0f64;
    for p in branch.points.iter().filter(|p| p.lambda[1] < -1e-6) {
        if let Some(omega) = sys.omega_at(&sys.pack(&p.u, p.lambda[1], p.lambda[0])) {
            with_pair += 1;
            worst = worst.max((omega - (-p.lambda[1]).sqrt()).abs());
        }
    }
    assert!(with_pair > 10, "BT from the Hopf side: {with_pair} points carry an imaginary pair");
    assert!(worst < 1e-7, "BT from the Hopf side: omega = sqrt(-b2) along the curve (worst |diff| = {worst:.3e})");

    let bts: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::BogdanovTakens).collect();
    assert!(!bts.is_empty(), "BT from the Hopf side: found");
    let best = bts.iter().map(|b| b.point.lambda[1].abs()).fold(f64::INFINITY, f64::min);
    assert!(best < 1e-4, "BT from the Hopf side: at b2 = 0 (|b2| = {best:.3e})");
    assert_eq!(count(&branch, BifurcationKind::ZeroHopf), 0, "BT from the Hopf side: NOT reported as a zero-Hopf - the discrimination has to come from the spectrum");
}

#[test]
fn hopf_hopf_detected_on_two_oscillators() {
    let opts = ContinuationOptions { parameter_min: -0.6, parameter_max: 0.6, max_points: 800, ..ContinuationOptions::default() };
    let sys = HopfCurveSystem::new(TwoOscillators, &[0.0, -0.4], 1, 0, &opts).unwrap();
    let branch = run_hopf_curve(&sys, &sys.pack(&[0.0; 4], -0.4, 0.0), opts, "Hopf-Hopf");
    let (lo, hi) = branch.points.iter().map(|p| p.lambda[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    // M is rank-2 deficient at the HH and a rank-1 border cannot repair
    // that, so getting through at all is worth asserting.
    assert!(lo < -0.35 && hi > 0.35, "Hopf-Hopf: the curve traced THROUGH the point where both pairs are on the axis, a in [{lo:.4}, {hi:.4}]");
    let hhs: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::HopfHopf).collect();
    let kinds: Vec<_> = branch.bifurcations.iter().map(|b| b.kind).collect();
    assert_eq!(hhs.len(), 1, "Hopf-Hopf: exactly one reported: {kinds:?}");
    // Looser than the others: the HH test function is the least well behaved.
    let a = hhs[0].point.lambda[1].abs();
    assert!(a < 1e-3, "Hopf-Hopf: at a = 0, where the second pair reaches the axis (|a| = {a:.3e})");
}

/// Lorenz-84 (websim's `lorenz84.ant`), alpha = 0.25, beta = 4. Parameters
/// [F, G].
struct Lorenz84;

const L84_ALPHA: f64 = 0.25;
const L84_BETA: f64 = 4.0;

impl BifurcationProblem for Lorenz84 {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let (x, y, z, f, g) = (u[0], u[1], u[2], lambda[0], lambda[1]);
        r[0] = -y * y - z * z - L84_ALPHA * (x - f);
        r[1] = x * y - L84_BETA * x * z - y + g;
        r[2] = L84_BETA * x * y + x * z - z;
    }
    fn jacobian(&self, u: &[f64], _lambda: &[f64], j: &mut Matrix) {
        let (x, y, z) = (u[0], u[1], u[2]);
        *j = Matrix::from_row_major(
            3,
            3,
            &[-L84_ALPHA, -2.0 * y, -2.0 * z, y - L84_BETA * z, x - 1.0, -L84_BETA * x, L84_BETA * y + z, L84_BETA * x, x - 1.0],
        );
    }
}

#[test]
fn lorenz84_hopf_curve_zero_hopf_is_not_a_bautin() {
    // Not in Delphi's unit suite; Delphi met it on this model. l1 has a POLE
    // at a zero-Hopf (A^-1 B(q, qbar) with A singular), so l1 changes sign
    // there and, without the guards in process_singularity, a "Bautin" with
    // l1 in the hundreds is reported beside each zero-Hopf. The start is the
    // first point of the Delphi baseline `lorenz84_hopf.json` (a Hopf point
    // found by continuation in F at G = 1), and the options are that run's;
    // the zero-Hopf values are the baseline's.
    let opts = ContinuationOptions {
        initial_step: 0.002,
        min_step: 2e-7,
        max_step: 0.02,
        max_points: 4000,
        parameter_min: 1.0,
        parameter_max: 2.2,
        ..ContinuationOptions::default()
    };
    let x0 = [1.0538897751650063, -0.003031970987419463, 0.23717769929027657, 1.2789395907463115, 1.0000000009506005];
    let mut zero_hopfs = Vec::new();
    for direction in [1, -1] {
        let sys = HopfCurveSystem::new(Lorenz84, &[2.0, 1.0], 0, 1, &opts).unwrap();
        let (branch, declined) = run_hopf_curve_declines(&sys, &x0, direction, opts.clone(), "Lorenz-84");
        let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda.clone())).collect();
        assert_eq!(count(&branch, BifurcationKind::Bautin), 0, "Lorenz-84 (direction {direction}): no Bautin point - l1 crosses zero only through its pole at the zero-Hopf: {kinds:?}");
        // Declined by the pole guard, not merely by the |l1| bound: each guard
        // alone keeps the count at zero here (found by mutation).
        let reason = declined_reason(&declined, BifurcationKind::Bautin, "Lorenz-84");
        assert!(reason.contains("pole at a zero-Hopf"), "Lorenz-84 (direction {direction}): the Bautin candidate is declined as l1's pole at the zero-Hopf: {reason}");
        zero_hopfs.extend(branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::ZeroHopf).cloned());
    }
    assert_eq!(zero_hopfs.len(), 2, "Lorenz-84: two zero-Hopf points, one each way");
    for zh in &zero_hopfs {
        let (f, g, omega) = (zh.point.lambda[0], zh.point.lambda[1], zh.normal_form.get_or("omega", 0.0));
        close(f, 1.68405172, 1e-6, "Lorenz-84 zero-Hopf: F as in the Delphi baseline");
        close(g.abs(), 1.68296855, 1e-6, "Lorenz-84 zero-Hopf: |G| as in the Delphi baseline");
        close(omega, 4.52577627, 1e-6, "Lorenz-84 zero-Hopf: omega as in the Delphi baseline");
    }
}

// ---- Codim-2: switching to the other curve ----

/// Both directions from x0; the points of both branches.
fn trace_both_ways(sys: &dyn DefiningSystem, x0: &[f64], opts: &ContinuationOptions) -> Vec<CurvePoint> {
    let mut points = Vec::new();
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(sys, opts.clone());
        if engine.initialise(x0, direction).is_ok() {
            engine.run();
            points.extend(engine.into_branch().points);
        }
    }
    points
}

/// The first located bifurcation of `kind` on a fold curve.
fn located_on_fold_curve<P: BifurcationProblem>(problem: P, lambda0: &[f64], x0_u: &[f64], start: (f64, f64), opts: &ContinuationOptions, kind: BifurcationKind) -> CurvePoint {
    let branch = run_fold_curve(problem, lambda0, x0_u, start, 1, opts.clone(), "switching source");
    branch.bifurcations.iter().find(|b| b.kind == kind).unwrap_or_else(|| panic!("switching: a {kind:?} was located on the fold curve")).point.clone()
}

#[test]
fn switching_at_a_zero_hopf_from_the_fold_curve() {
    // ZeroHopfModel's Hopf locus is l2 = 1.5 exactly (the (y, z) block is
    // decoupled), so the switched curve must hold l2 = 1.5 throughout: a fact
    // about the model that nothing in the library knows.
    let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: 2.5, max_points: 600, ..ContinuationOptions::default() };
    let u_star = (1.0f64 / 3.0).sqrt();
    let zh = located_on_fold_curve(ZeroHopfModel, &[0.0, 1.0], &[u_star, 0.0, 0.0], (1.0, -2.0 * u_star.powi(3)), &opts, BifurcationKind::ZeroHopf);
    assert!(can_switch_at(BifurcationKind::ZeroHopf), "switching: a zero-Hopf is a point this revision can switch at");

    // No predictor: the located point already satisfies the Hopf system.
    let (sys, x0) = start_hopf_curve_at(ZeroHopfModel, &zh, 1, 0, &opts).unwrap_or_else(|e| panic!("switching: start_hopf_curve_at refused - {e}"));
    let points = trace_both_ways(&sys, &x0, &opts);
    assert!(points.len() > 20, "switching: the Hopf curve was traced from the zero-Hopf ({} points)", points.len());
    let worst = points.iter().map(|p| (p.lambda[1] - ZH_C).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-7, "switching: the Hopf curve holds l2 = {ZH_C} throughout, where this model puts its Hopf locus (worst |diff| = {worst:.3e})");
}

#[test]
fn switching_at_a_bogdanov_takens_from_the_fold_curve() {
    // Through the BT at the origin of the BT normal form runs the h = 0
    // locus, whose b2 < 0 half is the Hopf curve b1 = 0: a different curve
    // from the parabola b1 = b2^2/4 it came from.
    let opts = ContinuationOptions { parameter_min: -1.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    let bt = located_on_fold_curve(BogdanovTakensNF, &[0.25, -1.0], &[0.5, 0.0], (-1.0, 0.25), &opts, BifurcationKind::BogdanovTakens);
    let (sys, x0) = start_hopf_curve_at(BogdanovTakensNF, &bt, 1, 0, &opts).unwrap_or_else(|e| panic!("switching at BT: start_hopf_curve_at refused - {e}"));
    let points = trace_both_ways(&sys, &x0, &opts);
    assert!(points.len() > 20, "switching at BT: the h = 0 curve was traced ({} points)", points.len());
    let on_b1 = points.iter().map(|p| p.lambda[0].abs()).fold(0.0, f64::max);
    let off_parabola = points.iter().map(|p| (p.lambda[0] - p.lambda[1] * p.lambda[1] / 4.0).abs()).fold(0.0, f64::max);
    assert!(on_b1 < 1e-7, "switching at BT: it sits on b1 = 0, the Hopf locus of this model (worst |diff| = {on_b1:.3e})");
    assert!(off_parabola > 0.05, "switching at BT: it genuinely LEFT the fold parabola it came from (greatest departure {off_parabola:.3e})");
}

#[test]
fn switching_at_a_zero_hopf_from_the_hopf_curve() {
    // Not in Delphi's unit suite: the other direction, as the harness's
    // `curve --switch` does it (baseline `lorenz84_hopf_switch`). From each
    // zero-Hopf on Lorenz-84's Hopf curve, a fold curve: every point on it
    // must have a zero eigenvalue (an independent check: the spectrum, not
    // g), and it must pass through the zero-Hopf it started from.
    let opts = ContinuationOptions {
        initial_step: 0.002,
        min_step: 2e-7,
        max_step: 0.02,
        max_points: 4000,
        parameter_min: 1.0,
        parameter_max: 2.2,
        ..ContinuationOptions::default()
    };
    let x0 = [1.0538897751650063, -0.003031970987419463, 0.23717769929027657, 1.2789395907463115, 1.0000000009506005];
    let hopf = HopfCurveSystem::new(Lorenz84, &[2.0, 1.0], 0, 1, &opts).unwrap();
    hopf.seed_borders(&x0).unwrap();
    let mut engine = ContinuationEngine::new(&hopf, opts.clone());
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    let zh = engine.into_branch().bifurcations.into_iter().find(|b| b.kind == BifurcationKind::ZeroHopf).expect("Lorenz-84: a zero-Hopf on the Hopf curve");

    let (fold, fx0) = start_fold_curve_at(Lorenz84, &zh.point, 0, 1, &opts).unwrap_or_else(|e| panic!("Lorenz-84: start_fold_curve_at refused - {e}"));
    let points = trace_both_ways(&fold, &fx0, &opts);
    assert!(points.len() > 20, "Lorenz-84: the fold curve was traced from the zero-Hopf ({} points)", points.len());
    let worst = points.iter().map(|p| p.eigenvalues.iter().map(|z| z.modulus()).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
    assert!(worst < 1e-6, "Lorenz-84: every point of the switched curve has a zero eigenvalue (worst smallest |eigenvalue| = {worst:.3e})");
    let nearest = points.iter().map(|p| (p.lambda[0] - zh.point.lambda[0]).hypot(p.lambda[1] - zh.point.lambda[1])).fold(f64::INFINITY, f64::min);
    assert!(nearest < 0.03, "Lorenz-84: the fold curve passes through the zero-Hopf it started from (nearest point {nearest:.3e} away in (F, G))");
}

#[test]
fn switching_refuses_a_point_off_the_target_curve() {
    // An ordinary Hopf point of the Brusselator is not on any fold curve:
    // F_u is nonsingular there, so g is far from zero and the start must be
    // refused, not begun from somewhere that is not on the curve.
    let opts = ContinuationOptions::default();
    let mut hopf = CurvePoint { u: Brusselator::equilibrium(1.0, 2.0).to_vec(), lambda: vec![1.0, 2.0], ..Default::default() };
    let e = start_fold_curve_at(Brusselator, &hopf, 0, 1, &opts).err().expect("a Hopf point that is not a fold is refused");
    assert!(e.detail.contains("does not satisfy"), "and the reason says why: {}", e.detail);
    // Nor is a point off the equilibrium manifold accepted as a Hopf start.
    hopf.u[0] += 0.01;
    assert!(start_hopf_curve_at(Brusselator, &hopf, 0, 1, &opts).is_err(), "a point off the equilibrium is refused");
    assert!(!can_switch_at(BifurcationKind::Bautin) && !can_switch_at(BifurcationKind::Cusp), "a Bautin or cusp offers no curve of the other type here");
}

/// The cusp with its slaved variable FIRST: u = (v, x). The fold's null
/// vector is e_1, orthogonal to the default border e_0, so the bordered
/// matrix is singular until the borders are seeded.
struct SlaveFirstCusp;

impl BifurcationProblem for SlaveFirstCusp {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = -u[0];
        r[1] = lambda[0] + lambda[1] * u[1] - u[1] * u[1] * u[1];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[-1.0, 0.0, 0.0, lambda[1] - 3.0 * u[1] * u[1]]);
    }
}

#[test]
fn starting_a_fold_curve_seeds_its_borders() {
    // Not in Delphi's suite (found by mutation: a start that skipped seeding
    // passed everything, the default border e_0 serving on every other fold
    // here). Starting at a fold whose null vector is orthogonal to e_0 only
    // works if the start seeds the borders.
    let opts = ContinuationOptions { parameter_min: 0.05, parameter_max: 3.0, max_points: 400, ..ContinuationOptions::default() };
    let x = (1.0f64 / 3.0).sqrt();
    let fold = CurvePoint { u: vec![0.0, x], lambda: vec![-2.0 * x.powi(3), 1.0], ..Default::default() };
    let (sys, x0) = start_fold_curve_at(SlaveFirstCusp, &fold, 1, 0, &opts).unwrap_or_else(|e| panic!("slave first: the fold curve starts - {e}"));
    let points = trace_both_ways(&sys, &x0, &opts);
    let worst = points.iter().filter(|p| p.lambda[1] >= 0.0).map(|p| (p.lambda[0] + 2.0 * (p.lambda[1] / 3.0).powf(1.5)).abs()).fold(0.0, f64::max);
    assert!(points.len() > 20 && worst < 1e-8, "slave first: the cusp's fold curve l1 = -2 (l2/3)^(3/2) along {} points (worst |diff| = {worst:.3e})", points.len());

    // The seed is F_u's right and left null vectors: A v = 0, A^T w = 0. At
    // the BT normal form's fold x = 0.5, A = [[0, 1], [0, 0.5]] is not
    // symmetric (right (1, 0), left ~ (-0.5, 1)), so taking one for the
    // other shows (found by mutation).
    let sys = FoldCurveSystem::new(BogdanovTakensNF, &[0.25, -1.0], 1, 0, &opts).unwrap();
    sys.seed_borders(&sys.pack(&[0.5, 0.0], -1.0, 0.25)).unwrap();
    let a = Matrix::from_row_major(2, 2, &[0.0, 1.0, 0.0, 0.5]);
    let (v, w) = (sys.functional().border_v().to_vec(), sys.functional().border_w().to_vec());
    assert!(norm_inf(&a.mul_vec(&v)) < 1e-12, "fold seed: A v = 0 for the border v = {v:?}");
    assert!(norm_inf(&a.mul_transpose_vec(&w)) < 1e-12, "fold seed: A^T w = 0 for the border w = {w:?}");
}

// ---- The run, as the harness's `curve` does it ----

#[test]
fn curve_run_seeds_from_the_equilibrium_branch_and_traces_the_curve() {
    // CurveRun on the Brusselator: from (A, B) = (1, 1.5), continue in B to
    // the Hopf at B = 1 + A^2 = 2, then the Hopf curve in (B, A) both ways.
    // Every point must lie on B = 1 + A^2, and the run carries both
    // parameters as active (what marks a codim-2 file).
    use pkt_bif::run::{CurveKind, CurveRun, EXIT_BOUND};
    let options = ContinuationOptions { parameter_min: 1.2, parameter_max: 4.0, max_points: 400, ..ContinuationOptions::default() };
    let run = CurveRun {
        problem: &Brusselator,
        model_name: "brusselator".into(),
        model_source: "builtin:brusselator".into(),
        lambda0: vec![1.0, 1.5],
        active: 1,
        second: 0,
        u0: Brusselator::equilibrium(1.0, 1.5).to_vec(),
        direction: 0,
        kind: CurveKind::Hopf,
        switch: false,
        options,
    };
    let seed = run.find_seed().expect("a Hopf point on the equilibrium branch in B");
    close(seed.point.lambda[1], 2.0, 1e-7, "the seed: the Brusselator's Hopf at B = 1 + A^2 = 2");
    let result = run.run().expect("the Hopf curve runs");
    assert_eq!(result.meta.active_parameter_indices, vec![1, 0], "both parameters are active, the first one first");
    assert_eq!(result.branches.len(), 2, "one branch each way");
    assert_eq!(result.meta.exit_code, EXIT_BOUND, "both ways end at the bounds on B: {}", result.meta.message);
    let points: Vec<_> = result.branches.iter().flat_map(|b| &b.points).collect();
    let worst = points.iter().map(|p| (p.lambda[1] - (1.0 + p.lambda[0] * p.lambda[0])).abs()).fold(0.0, f64::max);
    let (lo, hi) = points.iter().map(|p| p.lambda[1]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    assert!(worst < 1e-8, "every point on B = 1 + A^2 (worst |diff| = {worst:.3e})");
    assert!(lo < 1.25 && hi > 3.95, "traced across the range of B both ways ({lo:.4} to {hi:.4})");

    // And a run that cannot seed says so: no fold on this branch.
    let fold = CurveRun { kind: CurveKind::Fold, ..run };
    let e = fold.run().err().expect("no fold on the Brusselator's branch");
    assert!(e.detail.contains("no Fold was found"), "the failure names what was missing: {}", e.detail);
}

// ---- Codim-2 normal forms (M4 step 9) ----

/// x' = l1 + l2 x - x^3 + x y,  y' = -y + 3 x^2. At the origin with l1 = l2 = 0
/// this is a cusp: A = diag(0, -1), q = p = (1, 0), B(q,q) = (0, 6), so
/// <p, B(q,q)> = 0. The centre manifold is y = 3 x^2 + ..., on which
/// x' = -x^3 + 3 x^3 = 2 x^3: c = 2 exactly. The B(q, h2) term carries the +3;
/// without it c would come out -1, so the term is tested by sign as well as
/// by size.
struct CuspWithSlave;

impl BifurcationProblem for CuspWithSlave {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let (x, y) = (u[0], u[1]);
        r[0] = lambda[0] + lambda[1] * x - x * x * x + x * y;
        r[1] = -y + 3.0 * x * x;
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let (x, y) = (u[0], u[1]);
        *j = Matrix::from_row_major(2, 2, &[lambda[1] - 3.0 * x * x + y, x, 6.0 * x, -1.0]);
    }
}

#[test]
fn cusp_coefficient_in_closed_form() {
    use pkt_bif::normal_forms::NormalFormCalculator;
    // The cusp normal form itself: c = C(q,q,q)/6 = -6/6 = -1.
    let c = NormalFormCalculator::new(&CuspNF).cusp(&[0.0], &[0.0, 0.0]).expect("cusp NF: c computed").c;
    close(c, -1.0, 1e-6, "cusp normal form: c = -1");
    // And with a slaved variable whose quadratic coupling feeds back: c = 2.
    let c = NormalFormCalculator::new(&CuspWithSlave).cusp(&[0.0, 0.0], &[0.0, 0.0]).expect("cusp with slave: c computed").c;
    close(c, 2.0, 1e-6, "cusp with a slaved variable: c = 3 - 1 = 2, the centre-manifold reduction");
}

#[test]
fn bogdanov_takens_coefficients_in_closed_form() {
    use pkt_bif::normal_forms::NormalFormCalculator;
    // x' = y, y' = b1 + b2 x + x^2 + x y at the origin: the normal form with
    // a = 1 (the x^2 coefficient) and b = 1 (the x y coefficient). q0 = (1,0),
    // q1 = (0,1), p1 = (0,1), p0 = (1,0): B(q0,q0) = (0,2), B(q0,q1) = (0,1).
    let bt = NormalFormCalculator::new(&BogdanovTakensNF).bogdanov_takens(&[0.0, 0.0], &[0.0, 0.0]).expect("BT NF: (a, b) computed");
    close(bt.a, 1.0, 1e-6, "BT normal form: a = 1");
    close(bt.b, 1.0, 1e-6, "BT normal form: b = 1");
    assert!((bt.q0[0] - 1.0).abs() < 1e-12 && bt.q0[1].abs() < 1e-12, "q0 = (1, 0), oriented: {:?}", bt.q0);
}

#[test]
fn codim2_points_carry_their_normal_forms() {
    // The located points on the curves carry the coefficients: the BT normal
    // form's fold curve meets its BT at the origin with (a, b) = (1, 1), and
    // the cusp normal form's fold curve its cusp with c = -1.
    let opts = ContinuationOptions { parameter_min: -1.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    let branch = run_fold_curve(BogdanovTakensNF, &[0.25, -1.0], &[0.5, 0.0], (-1.0, 0.25), 1, opts, "BT normal form");
    let bt = branch.bifurcations.iter().find(|b| b.kind == BifurcationKind::BogdanovTakens).expect("the BT");
    close(bt.normal_form.get_or("a", 0.0), 1.0, 1e-4, "the located BT: a = 1");
    close(bt.normal_form.get_or("b", 0.0), 1.0, 1e-4, "the located BT: b = 1");
    let opts = ContinuationOptions { parameter_min: -0.5, parameter_max: 1.5, max_points: 600, ..ContinuationOptions::default() };
    let u_star = (1.0f64 / 3.0).sqrt();
    let branch = run_fold_curve(CuspNF, &[0.0, 1.0], &[u_star], (1.0, -2.0 * u_star.powi(3)), -1, opts, "cusp normal form");
    let cp = branch.bifurcations.iter().find(|b| b.kind == BifurcationKind::Cusp).expect("the cusp");
    close(cp.normal_form.get_or("c", 0.0), -1.0, 1e-4, "the located cusp: c = -1");
}
