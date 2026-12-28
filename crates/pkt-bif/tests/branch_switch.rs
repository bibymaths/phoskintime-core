//! The algebraic branching equation and branch switching (specification §6.4,
//! §6.5), ported check by check from the Delphi `Bifurcata.Tests.BranchSwitch`.
//!
//! Both cases have tangents known in closed form, in x = (u, λ):
//!
//! * **transcritical** `λu − u²`: branches u = 0, tangent (0, 1), and u = λ,
//!   tangent (1, 1)/√2;
//! * **pitchfork** `λu − u³`: branches u = 0 and λ = u², tangents (0, 1) and
//!   (1, 0). Here c₁₁ = c₂₂ = 0 exactly, so a solver that divides by c₁₁ fails
//!   on the commonest symmetric branch point there is.

use pkt_bif::branch_switch::BranchSwitcher;
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions};
use pkt_bif::equilibrium::EquilibriumCurve;
use pkt_bif::matrix::{Matrix, dot};
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::test_problems::TranscriticalProblem;

/// du/dt = λu − u³
struct Pitchfork;

impl BifurcationProblem for Pitchfork {
    fn state_dim(&self) -> usize {
        1
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] * u[0] - u[0].powi(3);
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        j.resize_zeroed(1, 1);
        j[(0, 0)] = lambda[0] - 3.0 * u[0] * u[0];
    }
    fn parameter_derivative(&self, u: &[f64], _lambda: &[f64], _k: usize, out: &mut [f64]) {
        out[0] = u[0];
    }
}

/// The same direction up to sign.
fn same_direction(a: &[f64], b: &[f64], tol: f64) -> bool {
    (dot(a, b).abs() - 1.0).abs() < tol
}

const ORIGIN: [f64; 2] = [0.0, 0.0];
const ALONG_U0: [f64; 2] = [0.0, 1.0];

#[test]
fn transcritical() {
    let options = ContinuationOptions::default();
    let curve = EquilibriumCurve::new(TranscriticalProblem, &[0.0], 0, &options).unwrap();
    let switcher = BranchSwitcher::new(&curve, &options);

    let t = switcher.tangents(&ORIGIN).expect("the branching equation was solved");
    // The coefficients depend on the SVD's basis; the roots do not.
    assert!(t.discriminant.abs() > 1e-12, "the roots are distinct (discriminant {:.4})", t.discriminant);
    let diagonal = [1.0 / 2f64.sqrt(), 1.0 / 2f64.sqrt()];
    let found = |e: &[f64]| same_direction(&t.t1, e, 1e-4) || same_direction(&t.t2, e, 1e-4);
    assert!(found(&ALONG_U0), "one tangent is (0,1), the u = 0 branch [got {:?} and {:?}]", t.t1, t.t2);
    assert!(found(&diagonal), "the other is (1,1)/√2, the u = λ branch");

    // Arriving along u = 0, the switch picks the OTHER branch.
    let v = switcher.secondary_tangent(&ORIGIN, &ALONG_U0).unwrap();
    assert!(same_direction(&v, &diagonal, 1e-4), "arriving on u = 0, the switch picks u = λ: {v:?}");

    let x = switcher.switch_from(&ORIGIN, &ALONG_U0, 0.1).expect("the switch corrected onto the new branch");
    assert!((x[0] - x[1]).abs() < 1e-7, "the new point satisfies u = λ (u = {:.6}, λ = {:.6})", x[0], x[1]);
    assert!(x[0].abs() > 1e-3, "and genuinely left the origin");
}

#[test]
fn pitchfork() {
    let options = ContinuationOptions::default();
    let curve = EquilibriumCurve::new(Pitchfork, &[0.0], 0, &options).unwrap();
    let switcher = BranchSwitcher::new(&curve, &options);

    let t = switcher.tangents(&ORIGIN).expect("the branching equation was solved despite c11 = c22 = 0");
    let found = |e: &[f64]| same_direction(&t.t1, e, 1e-4) || same_direction(&t.t2, e, 1e-4);
    assert!(found(&ALONG_U0), "one tangent is (0,1) [got {:?} and {:?}]", t.t1, t.t2);
    assert!(found(&[1.0, 0.0]), "the other is (1,0)");

    let v = switcher.secondary_tangent(&ORIGIN, &ALONG_U0).unwrap();
    assert!(same_direction(&v, &[1.0, 0.0], 1e-4), "arriving on u = 0, the switch picks the parabola: {v:?}");

    let x = switcher.switch_from(&ORIGIN, &ALONG_U0, 0.15).expect("the switch corrected onto the new branch");
    assert!((x[1] - x[0] * x[0]).abs() < 1e-7, "the new point satisfies λ = u² (u = {:.6}, λ = {:.6})", x[0], x[1]);
    assert!(x[0].abs() > 1e-3, "and genuinely left the origin");
}

#[test]
fn refused_where_there_is_no_second_branch() {
    // On u = 0 at λ = 1, far from the crossing, DG has full rank.
    let options = ContinuationOptions::default();
    let curve = EquilibriumCurve::new(TranscriticalProblem, &[1.0], 0, &options).unwrap();
    let switcher = BranchSwitcher::new(&curve, &options);
    let refusal = switcher.switch_from(&[0.0, 1.0], &ALONG_U0, 0.1).expect_err("a switch is refused where there is no second branch");
    assert!(!refusal.is_empty(), "and the refusal carries a diagnostic");
}

#[test]
fn the_new_branch_continues() {
    let options = ContinuationOptions {
        initial_step: 0.05,
        max_step: 0.1,
        max_points: 100,
        parameter_min: -0.5,
        parameter_max: 1.5,
        detect_bifurcations: false,
        ..Default::default()
    };
    let curve = EquilibriumCurve::new(TranscriticalProblem, &[0.0], 0, &options).unwrap();
    let x_new = BranchSwitcher::new(&curve, &options).switch_from(&ORIGIN, &ALONG_U0, 0.1).expect("switched");

    let mut engine = ContinuationEngine::new(&curve, options);
    engine.initialise(&x_new, 1).expect("the switched point initialises a new branch");
    engine.run();
    let branch = engine.branch();
    assert!(branch.points.len() > 5, "the new branch continued ({} points)", branch.points.len());
    let worst = branch.points.iter().map(|p| (p.u[0] - p.lambda[0]).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-7, "every point on the new branch satisfies u = λ (worst {worst:.3e})");
    assert!(branch.last_point().unwrap().u[0].abs() > 0.1, "and the branch is genuinely away from u = 0");
}

/// du/dt = λu − u², dv/dt = 3(u − 2v): the transcritical with a coupled second
/// state, so G has two equations and its left null vector ψ is a genuine
/// choice among the left singular vectors (with one equation every choice is
/// the same, and a wrong one passes unnoticed). Branches, in (u, v, λ):
/// u = v = 0, tangent (0, 0, 1); and u = λ, v = λ/2, tangent (1, ½, 1)/1.5.
struct TwoStateTranscritical;

impl BifurcationProblem for TwoStateTranscritical {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] * u[0] - u[0] * u[0];
        r[1] = 3.0 * (u[0] - 2.0 * u[1]);
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[lambda[0] - 2.0 * u[0], 0.0, 3.0, -6.0]);
    }
}

#[test]
fn transcritical_with_a_second_state() {
    let options = ContinuationOptions::default();
    let curve = EquilibriumCurve::new(TwoStateTranscritical, &[0.0], 0, &options).unwrap();
    let switcher = BranchSwitcher::new(&curve, &options);
    let origin = [0.0, 0.0, 0.0];
    let incoming = [0.0, 0.0, 1.0];
    let other = [1.0 / 1.5, 0.5 / 1.5, 1.0 / 1.5];

    let t = switcher.tangents(&origin).expect("the branching equation was solved");
    let found = |e: &[f64]| same_direction(&t.t1, e, 1e-4) || same_direction(&t.t2, e, 1e-4);
    assert!(found(&incoming) && found(&other), "the tangents are (0,0,1) and (1,½,1)/1.5 [got {:?} and {:?}]", t.t1, t.t2);

    let x = switcher.switch_from(&origin, &incoming, 0.1).expect("switched");
    assert!((x[0] - x[2]).abs() < 1e-7 && (x[1] - x[2] / 2.0).abs() < 1e-7, "the new point has u = λ and v = λ/2: {x:?}");
}
