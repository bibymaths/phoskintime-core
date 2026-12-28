//! Periodic orbits by collocation (specification section 7), ported check by
//! check from the Delphi `Bifurcata.Tests.Collocation`.
//!
//! The load-bearing check is an orbit whose shape, radius and period are all
//! known in closed form. The Hopf normal form
//!
//! ```text
//! x' = mu x - w y - x (x^2 + y^2)
//! y' = w x + mu y - y (x^2 + y^2)
//! ```
//!
//! has, for mu > 0, the exact solution x = sqrt(mu) cos(w t),
//! y = sqrt(mu) sin(w t): a circle of radius sqrt(mu) with period 2 pi / w.
//! Nothing there is approximate, so the solve is checked against it outright.
//! The other checks are of the pieces the assembly rests on: the Gauss rule
//! must integrate exactly to its order, because an error there gives a solve
//! that converges neatly to slightly the wrong answer.

use pkt_bif::collocation::{
    GaussRule, LagrangeBasis, PeriodicOrbitCurve, PeriodicOrbitSystem, floquet_multipliers, multiplier_test_functions, seed_cycle_from_trajectory, start_cycle_at_hopf,
    start_cycle_branch_at_hopf,
};
use pkt_bif::complex::cx;
use pkt_bif::condensation::{BlockShape, CondensedLu, Factorization};
use pkt_bif::linalg::Lu;
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions, DefiningSystem};
use pkt_bif::matrix::Matrix;
use pkt_bif::test_problems::Brusselator;
use pkt_bif::types::{BifurcationKind, CurvePoint, StepResult};
use pkt_bif::newton::{NewtonOptions, NewtonSolver, NonlinearSystem};
use pkt_bif::problem::BifurcationProblem;

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!((actual - expected).abs() <= tol, "{what}: got {actual}, expected {expected} (tolerance {tol:e})");
}

/// The Hopf normal form. Parameters [mu, omega].
struct HopfCircle;

impl BifurcationProblem for HopfCircle {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let rr = u[0] * u[0] + u[1] * u[1];
        r[0] = l[0] * u[0] - l[1] * u[1] - u[0] * rr;
        r[1] = l[1] * u[0] + l[0] * u[1] - u[1] * rr;
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let rr = u[0] * u[0] + u[1] * u[1];
        *j = Matrix::from_row_major(
            2,
            2,
            &[l[0] - rr - 2.0 * u[0] * u[0], -l[1] - 2.0 * u[0] * u[1], l[1] - 2.0 * u[1] * u[0], l[0] - rr - 2.0 * u[1] * u[1]],
        );
    }
}

/// The analytic Jacobian against central differences of the residual.
fn check_jacobian(sys: &dyn NonlinearSystem, x: &[f64], what: &str) {
    let n = sys.dim();
    let mut j = Matrix::zeros(n, n);
    sys.jacobian(x, &mut j);
    let (mut worst, mut at) = (0.0, (0, 0));
    let (mut rp, mut rm) = (vec![0.0; n], vec![0.0; n]);
    for col in 0..n {
        let h = 1e-7 * x[col].abs().max(1.0);
        let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
        xp[col] += h;
        xm[col] -= h;
        sys.residual(&xp, &mut rp);
        sys.residual(&xm, &mut rm);
        for row in 0..n {
            let d = (j[(row, col)] - (rp[row] - rm[row]) / (2.0 * h)).abs();
            if d > worst {
                worst = d;
                at = (row, col);
            }
        }
    }
    assert!(worst < 1e-5, "{what}: the collocation Jacobian matches central differences of its residual (worst |diff| = {worst:.3e} at row {}, column {})", at.0, at.1);
}

fn solve(sys: &dyn NonlinearSystem, x: &mut [f64]) -> Result<(), String> {
    NewtonSolver::new(NewtonOptions::default()).solve(sys, x).map(|_| ()).map_err(|e| e.detail)
}

// ---- Collocation: the Gauss-Legendre rule ----

#[test]
fn the_gauss_legendre_rule() {
    for k in 1..=6 {
        let g = GaussRule::new(k).unwrap();
        assert_eq!(g.len(), k, "{k}-point rule built");
        // A k-point rule integrates degree 2k-1 exactly; one degree more
        // would fail, which is what pins the order.
        let worst = (0..2 * k as i32).map(|deg| (g.nodes.iter().zip(&g.weights).map(|(z, w)| w * z.powi(deg)).sum::<f64>() - 1.0 / (deg + 1) as f64).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-13, "the {k}-point rule integrates every polynomial up to degree {} exactly (worst error {worst:.3e})", 2 * k - 1);
        let beyond = (g.nodes.iter().zip(&g.weights).map(|(z, w)| w * z.powi(2 * k as i32)).sum::<f64>() - 1.0 / (2 * k + 1) as f64).abs();
        // The error one degree past is small for larger k (9e-8 at k = 6),
        // but well clear of round-off, which is the distinction.
        assert!(beyond > 1e-11, "and NOT degree {} (error {beyond:.3e}): the order is exactly what it claims", 2 * k);
        close(g.weights.iter().sum(), 1.0, 1e-13, &format!("the {k}-point weights sum to 1 over [0,1]"));
        assert!(g.nodes.iter().all(|&z| z > 0.0 && z < 1.0) && g.nodes.windows(2).all(|w| w[0] < w[1]), "the {k} nodes are interior and increasing: {:?}", g.nodes);
    }
    assert!(GaussRule::new(0).is_err() && GaussRule::new(13).is_err(), "outside 1..12 is refused");
}

#[test]
fn the_lagrange_basis() {
    // Not in Delphi's suite as such, but the header names it: the basis must
    // sum to one (a partition of unity) and its derivatives to zero, at every
    // collocation point; and it must reproduce t^m exactly.
    for m in 1..=6 {
        let g = GaussRule::new(m).unwrap();
        let b = LagrangeBasis::new(m, &g);
        for (c, &z) in g.nodes.iter().enumerate() {
            close(b.value[c].iter().sum(), 1.0, 1e-12, &format!("m = {m}: the basis sums to 1 at point {c}"));
            close(b.deriv[c].iter().sum(), 0.0, 1e-10, &format!("m = {m}: its derivatives sum to 0 at point {c}"));
            let tm: f64 = (0..=m).map(|k| b.value[c][k] * (k as f64 / m as f64).powi(m as i32)).sum();
            let dtm: f64 = (0..=m).map(|k| b.deriv[c][k] * (k as f64 / m as f64).powi(m as i32)).sum();
            close(tm, z.powi(m as i32), 1e-12, &format!("m = {m}: it reproduces t^m"));
            close(dtm, m as f64 * z.powi(m as i32 - 1), 1e-10, &format!("m = {m}: and its derivative"));
        }
    }
}

// ---- Collocation: an orbit known in closed form ----

const MU: f64 = 0.64;
const OMEGA: f64 = 1.7;

#[test]
fn an_orbit_known_in_closed_form() {
    let (exact_r, exact_t) = (MU.sqrt(), 2.0 * std::f64::consts::PI / OMEGA);
    let mut sys = PeriodicOrbitSystem::new(HopfCircle, &[MU, OMEGA], 20, 4).unwrap();
    // q = (1, -i), the eigenvector for +i omega; the guess 5% off in radius
    // and 2% in period, so the solve has work to do.
    let mut x = sys.guess_from_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], 0.95 * exact_r, 1.02 * exact_t);
    check_jacobian(&sys, &x, "at the initial guess");
    solve(&sys, &mut x).expect("the collocation system converged");
    // On the SIGNED period: the conjugate eigenvector would give -T.
    close(sys.period_of(&x), exact_t, 1e-8, "the period is 2 pi / omega");
    close(sys.max_radius(&x, &[0.0, 0.0]), exact_r, 1e-8, "the orbit radius is sqrt(mu)");
    // A solve that got the period right but distorted the shape would pass
    // both checks above and fail this one.
    close(sys.max_radius(&x, &[0.0, 0.0]) - sys.min_radius(&x, &[0.0, 0.0]), 0.0, 1e-8, "and it is a circle: max radius - min radius");
    check_jacobian(&sys, &x, "at the solution");
}

#[test]
fn the_conjugate_direction_gives_the_negative_period() {
    // Not in Delphi's suite: the trap the predictor sets, shown springing.
    // With q's conjugate the guess circles the other way and the solve finds
    // the same circle with T < 0, a valid solution of the boundary value
    // problem.
    let exact_t = 2.0 * std::f64::consts::PI / OMEGA;
    let mut sys = PeriodicOrbitSystem::new(HopfCircle, &[MU, OMEGA], 20, 4).unwrap();
    let mut x = sys.guess_from_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, 1.0], 0.95 * MU.sqrt(), -1.02 * exact_t);
    solve(&sys, &mut x).expect("converged");
    close(sys.period_of(&x), -exact_t, 1e-8, "the reversed circle has period -2 pi / omega");
}

#[test]
fn the_phase_reference_derivative() {
    // Not in Delphi's suite (found by mutation: a wrong reference derivative
    // still pins the phase, so the orbit tests cannot see it). On the circle
    // r (cos 2 pi t, sin 2 pi t) sampled at the nodes, the stored derivative
    // must be 2 pi r (-sin 2 pi t, cos 2 pi t) to the interpolation error of
    // a degree-4 polynomial on 20 intervals (h^4 ~ 6e-6 relative).
    let mut sys = PeriodicOrbitSystem::new(HopfCircle, &[MU, OMEGA], 20, 4).unwrap();
    let r = MU.sqrt();
    let x = sys.guess_from_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], r, 1.0);
    let d = sys.reference_derivative().expect("a reference is set").to_vec();
    let tau = 2.0 * std::f64::consts::PI;
    let mut worst = 0.0f64;
    for node in 0..sys.node_count() {
        let t = tau * sys.node_time(node);
        worst = worst.max((d[2 * node] + tau * r * t.sin()).abs()).max((d[2 * node + 1] - tau * r * t.cos()).abs());
    }
    assert!(worst < 1e-4 * tau * r, "the reference derivative at every node matches the circle's (worst |diff| = {worst:.3e})");
    assert!(x.len() == sys.dim(), "the guess is a full unknown vector");
}

// ---- Collocation: refinement improves the answer ----

#[test]
fn refinement_improves_the_answer() {
    // Collocation at m Gauss points is superconvergent at the mesh points, at
    // order 2m = 8, against m + 1 = 5 for a plain degree-m interpolant. The
    // order from the coarsest and finest meshes is asserted loosely (round-
    // off floors the error, and the period is one functional of the
    // solution): anything above 6 rules out the h^5 behaviour.
    let exact_t = 2.0 * std::f64::consts::PI / OMEGA;
    let mut errors = Vec::new();
    for nint in 5..=8 {
        let mut sys = PeriodicOrbitSystem::new(HopfCircle, &[MU, OMEGA], nint, 4).unwrap();
        let mut x = sys.guess_from_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], 0.9 * MU.sqrt(), 1.05 * exact_t);
        solve(&sys, &mut x).unwrap_or_else(|e| panic!("NInt = {nint}: did not converge ({e})"));
        let err = (sys.period_of(&x) - exact_t).abs();
        assert!(err < 1e-6, "NInt = {nint}: the period is right to {err:.3e}");
        if let Some(&(_, prev)) = errors.last() {
            assert!(err <= prev * 1.5, "NInt = {nint}: refining did not make it worse (error {err:.3e}, previous {prev:.3e})");
        }
        errors.push((nint, err));
    }
    let ((n0, e0), (n1, e1)) = (errors[0], errors[errors.len() - 1]);
    let order = (e0 / e1).ln() / (n1 as f64 / n0 as f64).ln();
    assert!(order > 6.0, "the observed order of convergence is {order:.2}: the 2m = 8 superconvergence of collocation at Gauss points, not the m + 1 = 5 of a degree-m interpolant");
}

// ---- Collocation: continuing a periodic orbit ----

/// The defining system's Jacobian against central differences of its own
/// residual: the corrector converges with a wrong Jacobian, so a branch that
/// looks right proves nothing until the derivative is known to be right.
fn check_def_jacobian(sys: &dyn DefiningSystem, x: &[f64], what: &str) {
    let n = sys.system_dim();
    let mut dg = Matrix::zeros(n - 1, n);
    sys.jacobian(x, &mut dg);
    let (mut worst, mut at) = (0.0, (0, 0));
    let (mut rp, mut rm) = (vec![0.0; n - 1], vec![0.0; n - 1]);
    for col in 0..n {
        let h = 1e-7 * x[col].abs().max(1.0);
        let (mut xp, mut xm) = (x.to_vec(), x.to_vec());
        xp[col] += h;
        xm[col] -= h;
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
    assert!(worst < 1e-5, "{what}: the defining-system Jacobian matches central differences of its residual (worst |diff| = {worst:.3e} at row {}, column {})", at.0, at.1);
}

#[test]
fn continuing_a_periodic_orbit() {
    // The Hopf normal form's whole cycle BRANCH is closed form: for every
    // mu > 0 a circle of radius sqrt(mu), period 2 pi / omega independent of
    // mu. Every accepted point has an exact target, so a drifting branch, or
    // one collapsing onto the trivial constant solution, shows at once.
    let exact_t = 2.0 * std::f64::consts::PI / OMEGA;
    let opts = ContinuationOptions { parameter_min: 0.01, parameter_max: 1.0, max_points: 400, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(HopfCircle, &[0.04, OMEGA], 0, 20, 4).unwrap();
    // Start at mu = 0.04, where the exact radius is 0.2.
    let x0 = curve.predict_from_hopf(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], OMEGA, 0.2, 0.04);
    curve.set_auto_phase(false);
    check_def_jacobian(&curve, &x0, "periodic orbit");
    curve.set_auto_phase(true);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).expect("the cycle branch initialised from the small-amplitude predictor");
    engine.run();
    let branch = engine.into_branch();
    assert!(branch.points.len() > 20, "the cycle branch was continued ({} points)", branch.points.len());
    let (lo, hi) = branch.points.iter().map(|p| p.lambda[0]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    assert!(hi - lo > 0.5, "over a real span of mu ({lo:.4} to {hi:.4})");
    let (mut wr, mut wt, mut smallest) = (0.0f64, 0.0f64, f64::INFINITY);
    for p in branch.points.iter().filter(|p| p.lambda[0] > 0.0) {
        // u is the orbit at t = 0, so its distance from the origin is the radius.
        let r = (p.u[0] * p.u[0] + p.u[1] * p.u[1]).sqrt();
        wr = wr.max((r - p.lambda[0].sqrt()).abs());
        wt = wt.max((p.period - exact_t).abs());
        smallest = smallest.min(r);
        // The orbit's range is the circle's, to the node spacing.
        for i in 0..2 {
            let ok = (p.u_max[i] - p.lambda[0].sqrt()).abs() < 1e-3 && (p.u_min[i] + p.lambda[0].sqrt()).abs() < 1e-3;
            assert!(ok, "the range of u[{i}] is +/- sqrt(mu): {:?} {:?} at mu = {}", p.u_min, p.u_max, p.lambda[0]);
        }
    }
    assert!(wr < 1e-7, "the orbit radius is sqrt(mu) at every point (worst |diff| = {wr:.3e})");
    assert!(wt < 1e-7, "and the period stays at 2 pi / omega throughout (worst |diff| = {wt:.3e})");
    assert!(smallest > 0.05, "and no point collapsed onto the trivial constant solution (smallest radius {smallest:.3e})");
}

// ---- Collocation: a cycle branch from a located Hopf point ----

#[test]
fn a_cycle_branch_from_a_located_hopf_point() {
    // The Brusselator's Hopf is at B = 1 + A^2 with omega = A at (A, B/A).
    // The cycle has no closed form, so the checks are what must hold for any
    // branch from a supercritical Hopf: the period at onset is 2 pi / omega,
    // and the amplitude grows like sqrt(B - B_Hopf), a statement about the
    // branch SHAPE that a mis-scaled period or a wrong phase condition does
    // not reproduce.
    let (a, b_hopf, omega) = (1.0, 2.0, 1.0);
    let opts = ContinuationOptions { parameter_min: b_hopf - 0.05, parameter_max: b_hopf + 1.2, max_points: 400, ..ContinuationOptions::default() };
    let hopf = CurvePoint { u: Brusselator::equilibrium(a, b_hopf).to_vec(), lambda: vec![a, b_hopf], ..Default::default() };
    let (curve, x0) = start_cycle_at_hopf(Brusselator, &hopf, 1, 0.05, 20, 4).expect("the cycle predicted at the Hopf point");
    close(curve.start_amplitude(), 0.1, 1e-12, "the predictor peak-to-peak amplitude is twice the radius asked for");
    // The phase reference follows the branch: after a run it is the last
    // accepted orbit (a stale one still pins the phase on a branch this tame,
    // so nothing else here notices; found by mutation). Checked on a short
    // run without re-meshing, which deliberately leaves the reference at the
    // interpolated orbit.
    {
        let (short, x0) = start_cycle_at_hopf(Brusselator, &hopf, 1, 0.05, 20, 4).unwrap();
        let mut engine = ContinuationEngine::new(&short, ContinuationOptions { max_points: 10, adapt_mesh_every: 0, ..opts.clone() });
        engine.initialise(&x0, 1).unwrap();
        engine.run();
        let last = engine.current_x().to_vec();
        let mut fresh = PeriodicOrbitSystem::new(Brusselator, &[a, last[last.len() - 1]], 20, 4).unwrap();
        fresh.set_reference(&last[..last.len() - 1]);
        let (held, expected) = (short.orbit().reference_derivative().unwrap().to_vec(), fresh.reference_derivative().unwrap().to_vec());
        let d = held.iter().zip(&expected).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
        assert!(d < 1e-12, "the phase reference is the last accepted orbit (max |diff| = {d:.3e})");
    }
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).expect("the cycle branch started");
    engine.run();
    let branch = engine.into_branch();
    assert!(branch.points.len() > 20, "{} cycle points", branch.points.len());
    close(branch.points[0].period, 2.0 * std::f64::consts::PI / omega, 2e-2, "the period at onset is 2 pi / omega");
    let amp = |p: &CurvePoint| ((p.u[0] - a).powi(2) + (p.u[1] - b_hopf / a).powi(2)).sqrt();
    let first_past = |d: f64| branch.points.iter().find(|p| p.lambda[1] - b_hopf > d).map(|p| (amp(p), p.lambda[1] - b_hopf));
    let ((a1, d1), (a2, d2)) = (first_past(0.10).expect("reached B - Bh = 0.1"), first_past(0.40).expect("reached B - Bh = 0.4"));
    let ratio = (a2 / a1) / (d2 / d1).sqrt();
    assert!((ratio - 1.0).abs() < 0.15, "the amplitude grows like sqrt(B - B_Hopf): ratio {ratio:.4} (amplitudes {a1:.4}, {a2:.4} at {d1:.4}, {d2:.4})");
    let largest = branch.points.iter().map(amp).fold(0.0, f64::max);
    assert!(largest > 0.3, "the cycle grows to a real amplitude ({largest:.4}), so the branch is not the equilibrium in disguise");
    assert!(curve.largest_amplitude_seen() > 0.3, "and the curve kept track of the largest it saw");
    // The branch starts AT a Hopf point, where every test function fires
    // (the multipliers are all at 1 and the branch turns): none of that may
    // be reported as a bifurcation of cycles, and there is none on this
    // supercritical branch.
    let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda[1])).collect();
    assert!(kinds.is_empty(), "nothing is reported on the Brusselator cycle branch, its Hopf origin included: {kinds:?}");
}

#[test]
fn cycle_points_in_the_output_schema() {
    // Not in the Delphi suite: a cycle point serialises as Delphi writes one
    // (its period, its range, and an unstable dimension of -1, "not known")
    // and loads back with period and range intact.
    use pkt_bif::serialise::{RunMetadata, SerialiseOptions, load_run, run_to_json_string};
    let opts = ContinuationOptions { parameter_min: 0.01, parameter_max: 0.2, max_points: 5, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(HopfCircle, &[0.04, OMEGA], 0, 20, 4).unwrap();
    let x0 = curve.predict_from_hopf(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], OMEGA, 0.2, 0.04);
    let mut engine = ContinuationEngine::new(&curve, opts.clone());
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    let branch = engine.into_branch();
    let meta = RunMetadata {
        model_name: "hopf".into(),
        state_names: vec!["x".into(), "y".into()],
        independent_count: 2,
        active_parameter_names: vec!["mu".into()],
        active_parameter_indices: vec![0],
        ..Default::default()
    };
    let text = run_to_json_string(std::slice::from_ref(&branch), &meta, &opts, &SerialiseOptions::default());
    let json: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(json["branches"][0]["points"][2]["unstableDim"], -1, "a cycle unstable dimension is written as -1");
    let loaded = load_run(&text).unwrap();
    let (a, b) = (&branch.points[2], &loaded.branches[0].points[2]);
    assert_eq!(a.period, b.period, "the period round-trips");
    assert_eq!((&a.u_min, &a.u_max), (&b.u_min, &b.u_max), "and the range");
}

// ---- Collocation: Floquet multipliers ----

#[test]
fn floquet_multipliers_of_the_normal_form() {
    // In polar form the normal form is r' = r (mu - r^2), so the radial
    // variational equation at r = sqrt(mu) is d(dr)/dt = -2 mu dr, and over a
    // period T = 2 pi / omega the nontrivial multiplier is exactly
    // exp(-2 mu T), the other exactly 1. Sweeping mu walks it from 0.5 down to
    // 1e-8, which is where the straightforward monodromy assembly starts to
    // lose digits; the tolerance is loose for that reason.
    let exact_t = 2.0 * std::f64::consts::PI / OMEGA;
    for mu in [0.10, 0.64, 1.50, 2.50] {
        let mut sys = PeriodicOrbitSystem::new(HopfCircle, &[mu, OMEGA], 30, 4).unwrap();
        let mut x = sys.guess_from_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], mu.sqrt(), exact_t);
        solve(&sys, &mut x).unwrap_or_else(|e| panic!("mu = {mu}: the orbit did not converge ({e})"));
        let (mult, trivial_error) = floquet_multipliers(&sys, &x).unwrap_or_else(|e| panic!("mu = {mu}: multipliers failed - {e}"));
        assert_eq!(mult.len(), 2, "mu = {mu}: two multipliers");
        assert!(trivial_error < 1e-8, "mu = {mu}: the trivial multiplier is 1 to {trivial_error:.3e}");
        let other = mult.iter().find(|z| (z.re - 1.0).abs() > 0.5).expect("a nontrivial multiplier");
        assert!(other.im.abs() < 1e-10, "mu = {mu}: the nontrivial multiplier is real (|Im| = {:.3e})", other.im.abs());
        let expected = (-2.0 * mu * exact_t).exp();
        let rel = (other.re - expected).abs() / expected;
        assert!(rel < 0.05, "mu = {mu}: the nontrivial multiplier is exp(-2 mu T) = {expected:.6e}, got {:.6e} (relative error {rel:.2e})", other.re);
    }
}

// ---- Collocation: cycle test functions ----

#[test]
fn cycle_test_functions() {
    // The algebra on multiplier sets whose answers are obvious, which
    // separates a mistake in the test functions from one in the orbit.
    let (pd, _, bpc) = multiplier_test_functions(&[cx(1.0, 0.0), cx(0.3, 0.0)]);
    assert!(pd.abs() > 1e-6 && bpc.abs() > 1e-6, "an ordinary stable cycle trips nothing (PD = {pd:.4}, BPC = {bpc:.4})");
    let (pd, _, bpc) = multiplier_test_functions(&[cx(1.0, 0.0), cx(-1.0, 0.0)]);
    close(pd, 0.0, 1e-12, "a multiplier at -1 makes the period-doubling function zero");
    assert!(bpc.abs() > 1e-6, "and does not trip the branch-point function ({bpc:.4})");
    // The trivial multiplier removed ONCE, or a second +1 is invisible.
    let (pd, _, bpc) = multiplier_test_functions(&[cx(1.0, 0.0), cx(1.0, 0.0)]);
    close(bpc, 0.0, 1e-12, "a SECOND multiplier at +1 makes the branch-point function zero, which needs the trivial one removed exactly once");
    assert!(pd.abs() > 1e-6, "and does not trip the period-doubling function ({pd:.4})");
    let (c, s) = (0.7f64.cos(), 0.7f64.sin());
    let (pd, ns, bpc) = multiplier_test_functions(&[cx(1.0, 0.0), cx(c, s), cx(c, -s)]);
    close(ns, 0.0, 1e-12, "a complex pair on the unit circle makes the Neimark-Sacker function zero");
    assert!(pd.abs() > 1e-6 && bpc.abs() > 1e-6, "and trips neither of the others (PD = {pd:.4}, BPC = {bpc:.4})");
    // A REAL pair mu, 1/mu vanishes too: the test function cannot tell a
    // Neimark-Sacker from a cycle neutral saddle, so the classifier must.
    let (_, ns, _) = multiplier_test_functions(&[cx(1.0, 0.0), cx(2.5, 0.0), cx(0.4, 0.0)]);
    close(ns, 0.0, 1e-12, "a REAL pair mu, 1/mu makes it vanish too");
    // Not in the Delphi suite: the signs carry the crossings. A multiplier
    // moving from -0.9 to -1.1 flips PD; from 0.9 to 1.1 flips BPC; a pair
    // from modulus 0.9 to 1.1 flips NS.
    let flip = |f: &dyn Fn(f64) -> f64| f(0.9).signum() != f(1.1).signum();
    assert!(flip(&|r| multiplier_test_functions(&[cx(1.0, 0.0), cx(-r, 0.0)]).0), "PD changes sign as a multiplier passes -1");
    assert!(flip(&|r| multiplier_test_functions(&[cx(1.0, 0.0), cx(r, 0.0)]).2), "BPC changes sign as a second multiplier passes +1");
    assert!(flip(&|r| multiplier_test_functions(&[cx(1.0, 0.0), cx(r * c, r * s), cx(r * c, -r * s)]).1), "NS changes sign as a pair crosses the unit circle");
}

// ---- Collocation: a fold of cycles ----

/// The Bautin normal form: r' = r (m1 + m2 r^2 - r^4), theta' = w, with
/// m2 = 1, w = 1.3. Parameter [m1]. Cycles have r^4 - m2 r^2 - m1 = 0, so two
/// exist where m2^2 + 4 m1 > 0 and they merge at m1 = -m2^2/4 = -0.25 with
/// r = sqrt(m2/2): a FOLD OF CYCLES in closed form, parameter and amplitude.
struct BautinCycles;

const BC_W: f64 = 1.3;
const BC_M2: f64 = 1.0;

impl BifurcationProblem for BautinCycles {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let rr = u[0] * u[0] + u[1] * u[1];
        let g = l[0] + BC_M2 * rr - rr * rr;
        r[0] = g * u[0] - BC_W * u[1];
        r[1] = BC_W * u[0] + g * u[1];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let rr = u[0] * u[0] + u[1] * u[1];
        let g = l[0] + BC_M2 * rr - rr * rr;
        let dg = BC_M2 - 2.0 * rr; // dg/d(r^2)
        *j = Matrix::from_row_major(
            2,
            2,
            &[g + dg * 2.0 * u[0] * u[0], dg * 2.0 * u[1] * u[0] - BC_W, BC_W + dg * 2.0 * u[0] * u[1], g + dg * 2.0 * u[1] * u[1]],
        );
    }
}

#[test]
fn a_fold_of_cycles() {
    let (exact_m1, exact_r) = (-BC_M2 * BC_M2 / 4.0, (BC_M2 / 2.0).sqrt());
    let opts = ContinuationOptions { parameter_min: exact_m1 - 0.05, parameter_max: 1.0, max_points: 300, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(BautinCycles, &[0.5], 0, 25, 4).unwrap();
    // Start on the OUTER cycle at m1 = 0.5, where r^2 = (1 + sqrt 3)/2.
    let r2 = (BC_M2 + (BC_M2 * BC_M2 + 4.0 * 0.5).sqrt()) / 2.0;
    let x0 = curve.predict_from_hopf(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], BC_W, r2.sqrt(), 0.5);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, -1).expect("the outer cycle branch started at m1 = 0.5");
    engine.run();
    let branch = engine.into_branch();
    assert!(branch.points.len() > 20, "continued towards the fold ({} points)", branch.points.len());
    let worst = branch.points.iter().map(|p| {
        let r2 = p.u[0] * p.u[0] + p.u[1] * p.u[1];
        (r2 * r2 - BC_M2 * r2 - p.lambda[0]).abs()
    }).fold(0.0, f64::max);
    assert!(worst < 1e-8, "every cycle on the branch satisfies r^4 - m2 r^2 - m1 = 0 (worst {worst:.3e})");
    let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda[0])).collect();
    let folds: Vec<_> = branch.bifurcations.iter().filter(|b| b.kind == BifurcationKind::FoldCycle).collect();
    // The branch can cross the fold more than once; what must NOT appear is
    // anything else: a branch point of cycles (a multiplier is at +1 at a fold
    // too) or anything where the cycle shrinks onto the equilibrium.
    assert_eq!(folds.len(), branch.bifurcations.len(), "every reported bifurcation is a fold of cycles: {kinds:?}");
    assert!(!folds.is_empty(), "a fold of cycles was detected");
    let dm = folds.iter().map(|b| (b.point.lambda[0] - exact_m1).abs()).fold(f64::INFINITY, f64::min);
    let dr = folds.iter().map(|b| ((b.point.u[0].powi(2) + b.point.u[1].powi(2)).sqrt() - exact_r).abs()).fold(f64::INFINITY, f64::min);
    assert!(dm < 1e-6, "at m1 = -m2^2/4 = {exact_m1} (|diff| = {dm:.3e})");
    assert!(dr < 1e-5, "with amplitude r = sqrt(m2/2) = {exact_r:.8} (|diff| = {dr:.3e})");
}

#[test]
fn a_branch_through_zero_amplitude_reports_nothing_there() {
    // Not in the Delphi suite (found by mutation: on the branches above, the
    // two guards below are never needed). The Hopf normal form's cycle family
    // runs straight through mu = 0, where the amplitude is zero, the branch
    // turns in mu and every multiplier is at 1, so every test function fires.
    // None of it is a bifurcation of cycles.
    let hopf = CurvePoint { u: vec![0.0, 0.0], lambda: vec![0.0, OMEGA], ..Default::default() };
    let opts = ContinuationOptions { parameter_min: -0.5, parameter_max: 0.5, max_points: 200, ..ContinuationOptions::default() };
    // 1. Started AT the Hopf point (tiny amplitude), both ways: only the
    //    origin guard knows that this is where the branch begins.
    for direction in [1, -1] {
        let (curve, x0) = start_cycle_at_hopf(HopfCircle, &hopf, 0, 0.01, 20, 4).unwrap();
        let mut engine = ContinuationEngine::new(&curve, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        let branch = engine.into_branch();
        let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda[0])).collect();
        assert!(kinds.is_empty(), "started at the Hopf point (direction {direction}): nothing reported at its origin: {kinds:?}");
    }
    // 2. Started LARGE at mu = 0.4 and run down to zero amplitude: no origin
    //    is known, so only the shrinking-orbit guard can see the branch end.
    let curve = PeriodicOrbitCurve::new(HopfCircle, &[0.4, OMEGA], 0, 20, 4).unwrap();
    let x0 = curve.predict_from_hopf(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], OMEGA, 0.4f64.sqrt(), 0.4);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, -1).unwrap();
    engine.run();
    let branch = engine.into_branch();
    let smallest = branch.points.iter().map(|p| (p.u[0] * p.u[0] + p.u[1] * p.u[1]).sqrt()).fold(f64::INFINITY, f64::min);
    assert!(smallest < 0.01, "the branch did shrink onto the equilibrium (smallest radius {smallest:.3e})");
    let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda[0])).collect();
    assert!(kinds.is_empty(), "shrinking onto the equilibrium is the end of the branch, not a bifurcation on it: {kinds:?}");
}

// ---- Collocation: mesh adaptation ----

fn monitor_ratio(phi: &[f64]) -> f64 {
    let (lo, hi) = phi.iter().fold((f64::INFINITY, 0.0f64), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    hi / lo
}

#[test]
fn mesh_adaptation() {
    // Two orbits of the same model: the Brusselator cycle is a small ellipse
    // just past its Hopf and a large, strongly non-uniform loop further on.
    // That contrast is what the monitor function has to see.
    let (a, b_hopf) = (1.0, 2.0);
    let opts = ContinuationOptions { parameter_min: b_hopf - 0.05, parameter_max: 3.2, max_points: 400, ..ContinuationOptions::default() };
    let hopf = CurvePoint { u: Brusselator::equilibrium(a, b_hopf).to_vec(), lambda: vec![a, b_hopf], ..Default::default() };
    let (curve, x0) = start_cycle_at_hopf(Brusselator, &hopf, 1, 0.05, 30, 4).unwrap();
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).expect("the Brusselator cycle branch started");
    for _ in 0..5 {
        engine.step();
    }
    let inner = |x: &[f64]| x[..x.len() - 1].to_vec();
    let small_ratio = monitor_ratio(&curve.orbit().monitor_function(&inner(engine.current_x())));
    while engine.step() == StepResult::Ok && curve.amplitude_of(engine.current_x()) <= 2.0 {}
    let big = engine.current_x().to_vec();
    assert!(curve.amplitude_of(&big) > 2.0, "the branch reached a large orbit (amplitude {:.4})", curve.amplitude_of(&big));
    let mut x = inner(&big);
    let big_ratio = monitor_ratio(&curve.orbit().monitor_function(&x));
    assert!(big_ratio > small_ratio, "the monitor says the large orbit is the less uniform one ({big_ratio:.2} against {small_ratio:.2})");

    // Re-mesh it on a standalone copy of the orbit system (the curve's own
    // mesh may already have moved in the loop; this copies it).
    let mut sys = PeriodicOrbitSystem::new(Brusselator, &[a, big[big.len() - 1]], 30, 4).unwrap();
    sys.adopt_mesh(curve.orbit().mesh());
    let period = x[x.len() - 1];
    let uniform = 1.0 / 30.0;
    sys.adapt_mesh(&mut x).expect("the large orbit re-meshes");
    let mesh = sys.mesh().to_vec();
    assert!(sys.smallest_interval() < uniform, "the mesh concentrated: smallest interval {:.4e} against {uniform:.4e}", sys.smallest_interval());
    assert!(mesh.windows(2).all(|w| w[1] > w[0]), "strictly increasing");
    assert!(mesh[0] == 0.0 && mesh[30] == 1.0, "from 0 to 1");
    assert_eq!(x[x.len() - 1], period, "the period is untouched by re-meshing");
    sys.set_reference(&x);
    solve(&sys, &mut x).expect("the orbit re-solves on the adapted mesh");
    let solved = x[x.len() - 1];
    assert!((solved - period).abs() < 0.05 * period, "to the same orbit: period {solved:.8} against {period:.8}");
}

// ---- Collocation: a relaxation oscillator ----

/// Van der Pol: x' = y, y' = mu (1 - x^2) y - x. Parameter [mu].
struct VanDerPol;

impl BifurcationProblem for VanDerPol {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = u[1];
        r[1] = l[0] * (1.0 - u[0] * u[0]) * u[1] - u[0];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[0.0, 1.0, -2.0 * l[0] * u[0] * u[1] - 1.0, l[0] * (1.0 - u[0] * u[0])]);
    }
}

/// Van der Pol's cycle at mu = 1, seeded from a trajectory and solved onto
/// the collocation equations, packed with mu for a curve.
fn van_der_pol_start(curve: &PeriodicOrbitCurve<VanDerPol>) -> Vec<f64> {
    let (mut x, _) = seed_cycle_from_trajectory(&mut curve.orbit_mut(), &[1.0], &[2.0, 0.0], 200.0, 40.0, 1e-3).expect("the trajectory seed");
    solve(&*curve.orbit(), &mut x).expect("the seed solves onto the collocation equations");
    x.push(1.0);
    x
}

#[test]
fn a_relaxation_oscillator() {
    // Van der Pol at mu = 0 is a centre, so the Hopf predictor cannot start
    // it; a trajectory can. External checks: the published periods 6.6633 at
    // mu = 1 and 11.6 at mu = 5. This suite is about adapting BETWEEN runs,
    // so the branch is traced without in-loop adaptation (with it, mu = 5
    // would arrive already re-meshed and leave the adaptation below nothing
    // to do).
    let mut sys = PeriodicOrbitSystem::new(VanDerPol, &[1.0], 20, 4).unwrap();
    let (mut x, seed_period) = seed_cycle_from_trajectory(&mut sys, &[1.0], &[2.0, 0.0], 200.0, 40.0, 1e-3).expect("van der Pol: the trajectory seed");
    assert!((seed_period - 6.6633).abs() < 0.05, "the trajectory measured a period near 6.66 ({seed_period:.4})");
    solve(&sys, &mut x).expect("the collocation solve converged from that seed");
    close(x[x.len() - 1], 6.6633, 1e-3, "the period of van der Pol at mu = 1 is 6.6633, a published value");
    let (lo, hi) = (0..sys.node_count()).map(|k| x[2 * k]).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
    assert!(hi > 1.9 && lo < -1.9, "on the real orbit, x over [{lo:.6}, {hi:.6}]: the cycle of radius about 2, not the trivial solution");

    let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: 5.0, max_points: 1000, adapt_mesh_every: 0, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(VanDerPol, &[1.0], 0, 20, 4).unwrap();
    let x0 = van_der_pol_start(&curve);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).expect("the van der Pol branch started");
    while engine.step() == StepResult::Ok && engine.branch().last_point().unwrap().lambda[0] < 5.0 {}
    let last = engine.branch().last_point().unwrap().clone();
    assert!(last.lambda[0] >= 4.9, "the branch continued to mu = {:.4}", last.lambda[0]);
    close(last.period, 11.6, 0.2, "with period near the published 11.6 at mu = 5");

    // This is the orbit mesh adaptation exists for.
    let end = engine.current_x().to_vec();
    let mut x = end[..end.len() - 1].to_vec();
    let mut sys = PeriodicOrbitSystem::new(VanDerPol, &[end[end.len() - 1]], 20, 4).unwrap();
    let ratio = monitor_ratio(&sys.monitor_function(&x));
    // Delphi measured 6.3; 4 separates "substantially non-uniform" from the
    // 1.5 of a nearly harmonic cycle without pretending to more precision.
    assert!(ratio > 4.0, "the relaxation orbit at mu = 5 has a monitor varying by a factor of {ratio:.1}");
    let period = x[x.len() - 1];
    sys.adapt_mesh(&mut x).expect("it re-meshes");
    assert!(sys.smallest_interval() < 0.4 / 20.0, "concentrating hard where it is needed: smallest interval {:.4e}", sys.smallest_interval());
    assert_eq!(x[x.len() - 1], period, "and leaves the period untouched");
    sys.set_reference(&x);
    solve(&sys, &mut x).expect("the orbit re-solves on the adapted mesh");
    assert!((x[x.len() - 1] - 11.6).abs() < (period - 11.6).abs() + 1e-9, "no worse against the published period: {:.6} after adapting, {period:.6} before", x[x.len() - 1]);
}

// ---- Collocation: re-meshing inside the continuation ----

/// Van der Pol continued from mu = 1 to `target`, on `nint` intervals,
/// re-meshing every `every` points: the period interpolated to `target`
/// (comparing LAST points would be vacuous: runs stop at different mu, and
/// dT/dmu ~ 1.2 swamps the accuracy difference), the number of re-meshes and
/// the smallest interval at the end.
fn van_der_pol_period_at(nint: usize, every: usize, target: f64) -> (f64, usize, f64) {
    let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: target + 0.5, max_points: 2000, adapt_mesh_every: every, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(VanDerPol, &[1.0], 0, nint, 4).unwrap();
    let x0 = van_der_pol_start(&curve);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).expect("the branch started");
    while engine.step() == StepResult::Ok && engine.branch().last_point().unwrap().lambda[0] < target {}
    let pts = &engine.branch().points;
    assert!(pts.last().unwrap().lambda[0] >= target, "nint = {nint}: the branch reached mu = {target}");
    let k = (1..pts.len()).rev().find(|&k| pts[k - 1].lambda[0] <= target && target <= pts[k].lambda[0]).unwrap();
    let f = (target - pts[k - 1].lambda[0]) / (pts[k].lambda[0] - pts[k - 1].lambda[0]);
    let period = pts[k - 1].period + f * (pts[k].period - pts[k - 1].period);
    (period, engine.mesh_adaptations(), curve.orbit().smallest_interval())
}

#[test]
fn re_meshing_inside_the_continuation() {
    // The orbit changes along the branch: a rounded loop at mu = 1, a
    // relaxation orbit by mu = 4. The reference is the same branch at three
    // times the resolution (van der Pol's period has no closed form at finite
    // mu, and the published 11.6 at mu = 5 is too coarse to tell two meshes
    // apart).
    let (reference, _, _) = van_der_pol_period_at(48, 0, 4.0);
    let (uniform, adapts_uniform, finest_uniform) = van_der_pol_period_at(16, 0, 4.0);
    let (adaptive, adapts, finest) = van_der_pol_period_at(16, 3, 4.0);
    assert_eq!(adapts_uniform, 0, "with adapt_mesh_every = 0 nothing is re-meshed");
    close(finest_uniform, 1.0 / 16.0, 1e-12, "and the mesh stays exactly uniform");
    assert!(adapts > 0, "with it on, the engine re-meshed {adapts} times");
    assert!(finest < 0.7 * finest_uniform, "and the mesh it ended on is concentrated: smallest interval {finest:.4e} against {finest_uniform:.4e}");
    let (eu, ea) = ((uniform - reference).abs(), (adaptive - reference).abs());
    assert!(ea < 0.4 * eu, "the period at mu = 4 is closer for it: adapted out by {ea:.3e}, uniform by {eu:.3e} (a factor of {:.1})", eu / ea);
}

#[test]
fn the_re_solve_puts_the_orbit_back_on_the_curve() {
    // Interpolation alone leaves the orbit near the curve, not on it (Delphi:
    // collocation residual ~6e+1), worst where the adaptation was needed; the
    // in-loop re-mesh therefore re-solves at the fixed parameter. Checked on
    // the residual block by block: collocation and periodicity say whether
    // the orbit is right; the phase row only where t = 0 sits.
    let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: 4.5, max_points: 2000, adapt_mesh_every: 0, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(VanDerPol, &[1.0], 0, 16, 4).unwrap();
    let x0 = van_der_pol_start(&curve);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).unwrap();
    while engine.step() == StepResult::Ok && engine.branch().last_point().unwrap().lambda[0] < 4.0 {}
    let x = engine.current_x().to_vec();
    assert!(x[x.len() - 1] >= 4.0, "a relaxation orbit was reached on a uniform mesh");
    let split = |g: &[f64]| {
        let ncoll = 2 * 16 * 4;
        let m = |r: &[f64]| r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        (m(&g[..ncoll]), m(&g[ncoll..ncoll + 2]), m(&g[ncoll + 2..]))
    };
    let mut g = vec![0.0; curve.system_dim() - 1];
    curve.residual(&x, &mut g);
    let (c, p, _) = split(&g);
    assert!(c < 1e-8 && p < 1e-8, "it sits on the curve to begin with: collocation {c:.3e}, periodicity {p:.3e}");
    let tau = vec![0.0; x.len()];
    let (x2, _) = curve.adapt(&x, &tau).expect("the orbit re-meshes");
    curve.residual(&x2, &mut g);
    let (c, p, phase) = split(&g);
    assert!(c < 1e-8 && p < 1e-8, "and comes back ON the curve, not merely near it: collocation {c:.3e}, periodicity {p:.3e}");
    assert!(phase < 1e-8, "with the phase row satisfied too ({phase:.3e}): the reference it was solved against is left in place");
}

#[test]
fn interpolation_onto_a_new_mesh() {
    // Not in the Delphi suite (found by mutation: the re-solve after a
    // re-mesh repairs a mis-timed interpolation, so no branch result moves).
    // The circle sampled on a uniform mesh, interpolated onto a non-uniform
    // one, must be the circle at the NEW node times, to degree-4
    // interpolation accuracy.
    let mut sys = PeriodicOrbitSystem::new(HopfCircle, &[MU, OMEGA], 20, 4).unwrap();
    let r = MU.sqrt();
    let x = sys.guess_from_circle(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], r, 3.0);
    let new_mesh: Vec<f64> = (0..=20).map(|j| { let s = j as f64 / 20.0; s + 0.1 * (2.0 * std::f64::consts::PI * s).sin() / (2.0 * std::f64::consts::PI) }).collect();
    let y = sys.interpolate_onto(&new_mesh, &x);
    assert_eq!(y[y.len() - 1], 3.0, "the trailing entry (the period) is carried over");
    sys.adopt_mesh(&new_mesh);
    assert!(!sys.has_reference(), "adopting a mesh drops the reference, which referred to the old one");
    let tau = 2.0 * std::f64::consts::PI;
    let worst = (0..sys.node_count()).map(|k| {
        let t = tau * sys.node_time(k);
        (y[2 * k] - r * t.cos()).abs().max((y[2 * k + 1] - r * t.sin()).abs())
    }).fold(0.0, f64::max);
    assert!(worst < 1e-5, "the interpolated orbit is the circle at the new node times (worst |diff| = {worst:.3e})");
    // And evaluate_at reproduces the nodes exactly.
    let v = sys.evaluate_at(&y, sys.node_time(7));
    assert!((v[0] - y[14]).abs() < 1e-12 && (v[1] - y[15]).abs() < 1e-12, "evaluate_at at a node time is the node value");
}

#[test]
fn after_a_re_mesh_the_engine_has_a_true_tangent() {
    // Not in the Delphi suite (found by mutation: the engine copes with the
    // interpolated tangent, so the branch results do not show it). After a
    // re-mesh the engine recomputes the tangent on the new mesh, so it is a
    // genuine null vector of DG there; the interpolated reference is not.
    // Re-meshing at every point makes the run's last action a re-mesh.
    let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: 4.5, max_points: 40, adapt_mesh_every: 1, ..ContinuationOptions::default() };
    let curve = PeriodicOrbitCurve::new(VanDerPol, &[1.0], 0, 16, 4).unwrap();
    curve.set_adapt_ratio(1.0);
    let x0 = van_der_pol_start(&curve);
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    assert!(engine.mesh_adaptations() > 10, "the mesh was adapted at nearly every point ({})", engine.mesh_adaptations());
    assert_eq!(engine.last_mesh_detail(), "re-meshed", "and the last thing the run did was re-mesh");
    let (x, tau) = (engine.current_x().to_vec(), engine.current_tangent().to_vec());
    let n = curve.system_dim();
    let mut dg = Matrix::zeros(n - 1, n);
    curve.jacobian(&x, &mut dg);
    let residual = dg.mul_vec(&tau).iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(residual < 1e-8, "DG tau = 0 on the new mesh (max |DG tau| = {residual:.3e})");
}

// ---- Collocation: the structured factorisation ----

/// Deterministic pseudo-random values in [-1, 1].
fn pseudo_random(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Factor `a` densely and condensed, solve with `b`: (largest difference,
/// condensed residual against the ORIGINAL matrix, size of the solution).
/// The residual matters as well as the agreement: two solvers wrong the same
/// way would agree, and both routes share the reduced LU.
fn compare_factorisations(a: &Matrix, shape: BlockShape, b: &[f64]) -> (f64, f64, f64) {
    let dense = Lu::new(a).expect("the dense LU").solve(b).unwrap();
    let cond = CondensedLu::factor(a, shape).expect("the condensed factorisation");
    let x = cond.solve(b).unwrap();
    let agree = dense.iter().zip(&x).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    let ax = a.mul_vec(&x);
    let resid = ax.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    (agree, resid, x.iter().fold(0.0f64, |m, v| m.max(v.abs())))
}

/// A solved van der Pol orbit at mu = 1 on 12 intervals, and its system.
fn van_der_pol_orbit() -> (PeriodicOrbitSystem<VanDerPol>, Vec<f64>) {
    let mut sys = PeriodicOrbitSystem::new(VanDerPol, &[1.0], 12, 4).unwrap();
    let (mut x, _) = seed_cycle_from_trajectory(&mut sys, &[1.0], &[2.0, 0.0], 200.0, 40.0, 1e-3).unwrap();
    solve(&sys, &mut x).expect("an orbit to take a Jacobian from");
    (sys, x)
}

#[test]
fn the_structured_factorisation() {
    // The claim is narrow and absolute: condensing and solving the reduced
    // system gives the SAME answer as a dense factorisation, differing only
    // in the order of the arithmetic. Tested on a real Jacobian with a random
    // right-hand side (one zero on the interior nodes would hide a wrong
    // interior back-substitution).
    let (sys, x) = van_der_pol_orbit();
    // The square system: one border column, the period.
    let shape = sys.block_shape().expect("the orbit system reports a shape");
    assert_eq!(shape.dim(), sys.dim(), "the shape matches the matrix it builds");
    assert_eq!(shape.border_cols, 1, "one border column, the period");
    assert_eq!(shape.reduced_dim(), 13 * 2 + 1, "the reduced system is (nint + 1) n + 1");
    let mut a = Matrix::zeros(sys.dim(), sys.dim());
    sys.jacobian(&x, &mut a);
    let (agree, resid, size) = compare_factorisations(&a, shape, &pseudo_random(sys.dim(), 20250822));
    assert!(agree < 1e-10 * size.max(1.0), "the square system: the same answer both ways (differ by {agree:.3e} on a solution of size {size:.3e})");
    assert!(resid < 1e-9, "and the structured answer satisfies the ORIGINAL matrix to {resid:.3e}");

    // The variational system: NO border column, so every border loop in the
    // condensation is empty - an edge that works by accident or not at all.
    let shape0 = sys.shape(0);
    assert_eq!(shape0.dim(), sys.dim() - 1, "the variational shape is one smaller than the orbit system");
    let ncoll = 2 * 12 * 4;
    let mut v = Matrix::zeros(shape0.dim(), shape0.dim());
    for c in 0..shape0.dim() {
        for r in 0..ncoll {
            v[(r, c)] = a[(r, c)];
        }
    }
    v[(ncoll, 0)] = 1.0;
    v[(ncoll + 1, 1)] = 1.0;
    let (agree, resid, size) = compare_factorisations(&v, shape0, &pseudo_random(shape0.dim(), 987654321));
    assert!(agree < 1e-10 * size.max(1.0), "the variational system: the same answer with no border column (differ by {agree:.3e})");
    assert!(resid < 1e-9, "satisfying the original matrix to {resid:.3e}");
}

#[test]
fn the_continuation_shape_and_a_branch_both_ways() {
    // Not in the Delphi suite: the continuation's shape (two border columns,
    // period and parameter; arclength the last row), on the engine's own
    // augmented matrix [DG; tau^T]; and a whole branch run condensed and
    // dense, which must agree point for point.
    let curve = PeriodicOrbitCurve::new(VanDerPol, &[1.0], 0, 12, 4).unwrap();
    let x0 = van_der_pol_start(&curve);
    let shape = curve.block_shape().expect("the curve reports a shape");
    assert_eq!((shape.border_cols, shape.dim()), (2, curve.system_dim()), "two border columns, the system dimension");
    let n = curve.system_dim();
    let mut dg = Matrix::zeros(n - 1, n);
    curve.jacobian(&x0, &mut dg);
    let tau = pseudo_random(n, 7);
    let a = Matrix::from_fn(n, n, |i, j| if i < n - 1 { dg[(i, j)] } else { tau[j] });
    let (agree, resid, size) = compare_factorisations(&a, shape, &pseudo_random(n, 11));
    assert!(agree < 1e-10 * size.max(1.0), "the augmented matrix: the same answer both ways (differ by {agree:.3e})");
    assert!(resid < 1e-9, "satisfying it to {resid:.3e}");

    let run = |condensed: bool| {
        let curve = PeriodicOrbitCurve::new(VanDerPol, &[1.0], 0, 12, 4).unwrap();
        let x0 = van_der_pol_start(&curve);
        let opts = ContinuationOptions { parameter_min: 0.5, parameter_max: 3.0, max_points: 60, use_condensation: condensed, ..ContinuationOptions::default() };
        let mut engine = ContinuationEngine::new(&curve, opts);
        engine.initialise(&x0, 1).unwrap();
        engine.run();
        engine.into_branch()
    };
    let (c, d) = (run(true), run(false));
    assert_eq!(c.points.len(), d.points.len(), "the same number of points condensed and dense");
    let worst = c.points.iter().zip(&d.points).map(|(p, q)| (p.period - q.period).abs().max((p.lambda[0] - q.lambda[0]).abs())).fold(0.0, f64::max);
    assert!(worst < 1e-9, "and the same points (worst difference {worst:.3e})");
}

#[test]
fn a_singular_block_declines_to_the_dense_lu() {
    // Not in the Delphi suite: a block whose interior columns are all zero
    // has no pivot, so condensation declines and the dense LU takes over.
    let (sys, x) = van_der_pol_orbit();
    let mut a = Matrix::zeros(sys.dim(), sys.dim());
    sys.jacobian(&x, &mut a);
    for r in 0..8 {
        for c in 2..8 {
            a[(r, c)] = 0.0; // interval 0's rows, its interior node columns
        }
    }
    let e = CondensedLu::factor(&a, sys.shape(1)).expect_err("a singular block is refused");
    assert!(e.detail.contains("interval 0"), "and the reason names the interval: {}", e.detail);
    let (f, declined) = Factorization::new(&a, Some(sys.shape(1)));
    assert!(declined && !f.is_condensed(), "Factorization falls back to the dense LU and says it declined");
}

// ---- Starting at the Hopf point itself (M6 step 6) ----

/// The largest departure of a branch from the normal form's cycle family:
/// |x^2 + y^2 - mu| at the first node, and |period - 2 pi / omega|.
fn off_the_normal_form(branch: &pkt_bif::types::Branch) -> (f64, f64) {
    let t = 2.0 * std::f64::consts::PI / OMEGA;
    let (mut radius, mut period) = (0.0f64, 0.0f64);
    for p in &branch.points {
        radius = radius.max((p.u[0] * p.u[0] + p.u[1] * p.u[1] - p.lambda[0]).abs());
        period = period.max((p.period - t).abs());
    }
    (radius, period)
}

#[test]
fn a_cycle_branch_started_at_its_hopf_point() {
    // AUTO's start: the constant orbit AT the Hopf point (it satisfies the
    // equations exactly), with the predicted circle's shape as the tangent.
    // On the normal form every cycle is known (r^2 = mu, T = 2 pi / omega),
    // so the whole branch is checked, and its first point must be the Hopf.
    let hopf = CurvePoint { u: vec![0.0, 0.0], lambda: vec![0.0, OMEGA], ..Default::default() };
    let opts = ContinuationOptions { parameter_min: -0.5, parameter_max: 0.5, max_points: 80, ..ContinuationOptions::default() };
    for sign in [1.0, -1.0] {
        let (curve, x0, tau) = start_cycle_branch_at_hopf(HopfCircle, &hopf, 0, 20, 4).unwrap();
        let nodes = curve.orbit().node_count();
        assert!(x0[..2 * nodes].iter().all(|v| *v == 0.0), "x0 is the constant orbit at the equilibrium");
        close(x0[2 * nodes], 2.0 * std::f64::consts::PI / OMEGA, 1e-12, "x0's period is 2 pi / omega");
        close(x0[2 * nodes + 1], 0.0, 0.0, "x0's parameter is the Hopf's");
        assert!(tau[2 * nodes] == 0.0 && tau[2 * nodes + 1] == 0.0, "the tangent is pure shape: no period or parameter component");
        let shape = tau[..2 * nodes].iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(shape > 1.0, "and the shape is the circle's ({shape:.3e})");
        let tau: Vec<f64> = tau.iter().map(|v| sign * v).collect();
        let mut engine = ContinuationEngine::new(&curve, opts.clone());
        engine.initialise_with_tangent(&x0, &tau).expect("started at the Hopf point");
        engine.run();
        let branch = engine.into_branch();
        let what = format!("tangent orientation {sign}");
        assert!(branch.points.len() >= 40, "{what}: {} points, {:?}", branch.points.len(), branch.termination);
        close(branch.points[0].lambda[0], 0.0, 0.0, &format!("{what}: the first point is the Hopf point"));
        // Either orientation grows the same cycles (half a period apart), into
        // mu > 0, where they exist; none after the first is a constant orbit.
        assert!(branch.points[1..].iter().all(|p| p.lambda[0] > 0.0), "{what}: the branch heads into mu > 0");
        let last = branch.points.last().unwrap();
        assert!(last.lambda[0] > 0.2, "{what}: and gets somewhere (mu = {})", last.lambda[0]);
        let (radius, period) = off_the_normal_form(&branch);
        assert!(radius < 1e-8, "{what}: every point has r^2 = mu (worst {radius:.3e})");
        assert!(period < 1e-8, "{what}: and period 2 pi / omega (worst {period:.3e})");
        let iterations = branch.points[1..].iter().map(|p| p.newton_iterations).max().unwrap();
        assert!(iterations <= 3, "{what}: the corrector converges at once from this start ({iterations} iterations)");
        let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda[0])).collect();
        assert!(kinds.is_empty(), "{what}: nothing reported at the Hopf origin: {kinds:?}");
    }
}

#[test]
fn initialise_with_tangent_checks_its_input() {
    let hopf = CurvePoint { u: vec![0.0, 0.0], lambda: vec![0.0, OMEGA], ..Default::default() };
    let (curve, x0, tau) = start_cycle_branch_at_hopf(HopfCircle, &hopf, 0, 10, 3).unwrap();
    let mut engine = ContinuationEngine::new(&curve, ContinuationOptions::default());
    assert!(engine.initialise_with_tangent(&x0[1..], &tau).is_err(), "x0 of the wrong length");
    assert!(engine.initialise_with_tangent(&x0, &tau[1..]).is_err(), "a tangent of the wrong length");
    assert!(engine.initialise_with_tangent(&x0, &vec![0.0; tau.len()]).is_err(), "a zero tangent");
    engine.initialise_with_tangent(&x0, &tau).expect("the right input");
    let t = engine.current_tangent();
    close(t.iter().map(|v| v * v).sum::<f64>().sqrt(), 1.0, 1e-14, "the tangent is normalised");
    assert_eq!(engine.current_x(), x0.as_slice(), "and the start is x0 as given, uncorrected");
}

#[test]
fn a_cycle_run_by_both_routes() {
    use pkt_bif::run::{CycleRun, CycleSeed};
    // The harness's cycle run on the normal form, where every cycle is known.
    let problem = HopfCircle;
    let options = ContinuationOptions { parameter_min: -0.5, parameter_max: 0.5, max_points: 300, ..ContinuationOptions::default() };
    let run = |direction: i32, seed: CycleSeed| {
        CycleRun {
            problem: &problem,
            model_name: "hopf".into(),
            model_source: "test".into(),
            lambda0: vec![-0.3, OMEGA],
            active: 0,
            u0: vec![0.0, 0.0],
            direction,
            seed,
            intervals: 20,
            coll_points: 4,
            options: options.clone(),
            cycle_max_points: Some(60),
        }
        .run()
        .unwrap()
    };
    // 1. From the Hopf point on the equilibrium branch through the origin at
    //    mu = -0.3: one branch, starting at mu = 0, into mu > 0.
    let r = run(0, CycleSeed::Hopf);
    assert_eq!(r.branches.len(), 1, "a Hopf point is the END of a cycle branch: traced one way");
    let b = &r.branches[0];
    assert_eq!(b.points.len(), 60, "cycle_max_points bounds the cycle branch ({:?})", b.termination);
    assert!(b.points[0].lambda[0].abs() < 1e-6, "it starts at the Hopf point (mu = {:.3e})", b.points[0].lambda[0]);
    assert!(b.points.last().unwrap().lambda[0] > 0.1, "and grows into mu > 0");
    let (radius, period) = off_the_normal_form(b);
    assert!(radius < 1e-6 && period < 1e-8, "on the normal form's cycles (r^2 - mu {radius:.3e}, period {period:.3e})");
    assert_eq!(b.state_names, vec!["u0".to_owned(), "u1".to_owned()]);
    assert_eq!(r.meta.active_parameter_names, vec!["p0".to_owned()]);
    // 2. From a trajectory at mu = 0.25 (an attracting circle of radius 0.5),
    //    started off it: the seed is mid-branch, so both ways by default.
    let seed = CycleSeed::Trajectory { at: Some(0.25), start: Some(vec![0.1, 0.0]), settle: 40.0, search: 10.0, step: 1e-3 };
    let r = run(0, seed.clone());
    assert_eq!(r.branches.len(), 2, "a trajectory seed is traced both ways");
    let ends: Vec<f64> = r.branches.iter().map(|b| b.points.last().unwrap().lambda[0]).collect();
    assert!((ends[0] - 0.25) * (ends[1] - 0.25) < 0.0, "one each way from mu = 0.25: {ends:?}");
    for b in &r.branches {
        close(b.points[0].lambda[0], 0.25, 1e-12, "each starts at the seed's parameter");
        let (radius, period) = off_the_normal_form(b);
        assert!(radius < 1e-6 && period < 1e-8, "on the normal form's cycles (r^2 - mu {radius:.3e}, period {period:.3e})");
    }
    let one_way = run(-1, seed);
    assert_eq!(one_way.branches.len(), 1, "a direction given is honoured");
    assert!(one_way.branches[0].points.last().unwrap().lambda[0] < 0.25, "the - direction lowers mu");
}
