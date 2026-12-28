//! Bifurcations of cycles in two parameters (specification section 7.5,
//! Stage 5; M7), ported check by check from the Delphi
//! `Bifurcata.Tests.CycleCodim2`, with additions where a check could not
//! see what it claimed to.
//!
//! The fold of cycles has a closed form, and an unusually complete one: the
//! Bautin normal form's cycles merge on m1 = -m2^2/4 with r^2 = m2/2, and the
//! null vector is known too, the family being parameterised by its radius.
//! **Delphi's version has h = 0** (its period does not depend on the radius),
//! so it cannot tell whether h is wired into the system at all. Here the
//! rotation speeds up with the radius, omega + b r^2, which changes the
//! period along the family and makes h = dT/dr nonzero, still exactly known.

use pkt_bif::collocation::PeriodicOrbitCurve;
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions, DefiningSystem};
use pkt_bif::cycle_codim2::{CycleCurveKind, CycleCurveSystem, start_cycle_curve};
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::{BifurcationProblem, fd_jacobian_directional_derivative};
use pkt_bif::types::{BifurcationKind, Branch, CurvePoint};
use std::f64::consts::PI;

const OMEGA: f64 = 1.3;

/// The Bautin normal form in the plane with a radius-dependent rotation,
/// r' = r (m1 + m2 r^2 - r^4), theta' = omega + b r^2. Parameters [m1, m2].
/// b = 0 is Delphi's `TBautinPlane`.
struct BautinPlane {
    b: f64,
}

impl BifurcationProblem for BautinPlane {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let rr = u[0] * u[0] + u[1] * u[1];
        let g = l[0] + l[1] * rr - rr * rr;
        let om = OMEGA + self.b * rr;
        r[0] = g * u[0] - om * u[1];
        r[1] = om * u[0] + g * u[1];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let (x, y) = (u[0], u[1]);
        let rr = x * x + y * y;
        let g = l[0] + l[1] * rr - rr * rr;
        let dg = l[1] - 2.0 * rr;
        let (om, b) = (OMEGA + self.b * rr, self.b);
        *j = Matrix::from_row_major(
            2,
            2,
            &[
                g + 2.0 * x * x * dg - 2.0 * b * x * y,
                2.0 * x * y * dg - om - 2.0 * b * y * y,
                2.0 * x * y * dg + om + 2.0 * b * x * x,
                g + 2.0 * y * y * dg + 2.0 * b * x * y,
            ],
        );
    }
}

/// The exact fold of cycles at m2: (orbit, period, v, h) on a uniform mesh of
/// `nint` intervals of 4 points. The orbit r (cos 2 pi t, sin 2 pi t) with
/// r^2 = m2/2 and T = 2 pi / (omega + b r^2); the null vector is the family's
/// derivative in r, (cos, sin) with h = dT/dr = -4 pi b r / (omega + b r^2)^2,
/// scaled so that int |v|^2 + h^2 = 1 (int |(cos, sin)|^2 = 1 over [0, 1]).
fn exact_fold(b: f64, m2: f64, nint: usize) -> (Vec<f64>, f64, Vec<f64>, f64) {
    let r = (m2 / 2.0).sqrt();
    let om = OMEGA + b * r * r;
    let period = 2.0 * PI / om;
    let h0 = -4.0 * PI * b * r / (om * om);
    let scale = (1.0 + h0 * h0).sqrt();
    let nodes = nint * 4 + 1;
    let (mut orbit, mut v) = (vec![0.0; 2 * nodes], vec![0.0; 2 * nodes]);
    for k in 0..nodes {
        let t = 2.0 * PI * k as f64 / (nint * 4) as f64;
        orbit[2 * k] = r * t.cos();
        orbit[2 * k + 1] = r * t.sin();
        v[2 * k] = t.cos() / scale;
        v[2 * k + 1] = t.sin() / scale;
    }
    (orbit, period, v, h0 / scale)
}

fn fold_system(b: f64, m2: f64, nint: usize) -> CycleCurveSystem<BautinPlane> {
    CycleCurveSystem::new(CycleCurveKind::FoldCycle, BautinPlane { b }, &[-m2 * m2 / 4.0, m2], 0, 1, nint, 4).unwrap()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |m, x| m.max(x.abs()))
}

/// The extended residual at the exact fold, the first parameter displaced
/// by dm1.
fn exact_fold_residual(b: f64, nint: usize, dm1: f64) -> f64 {
    let m2 = 1.0;
    let sys = fold_system(b, m2, nint);
    let (orbit, period, v, h) = exact_fold(b, m2, nint);
    let x = sys.pack(&orbit, period, &v, h, -m2 * m2 / 4.0 + dm1, m2);
    let mut g = vec![0.0; sys.system_dim() - 1];
    sys.residual(&x, &mut g);
    max_abs(&g)
}

#[test]
fn the_fold_of_cycles_system_against_a_closed_form() {
    // No solve: orbit, period, null vector and h are written down, and the
    // only question is whether the extended system says they satisfy it. (A
    // converged solve would not test this: Newton converges as neatly to the
    // root of a wrong system.) Both with h = 0 (Delphi's case) and with h
    // nonzero.
    for b in [0.0, 0.4] {
        let at = exact_fold_residual(b, 20, 0.0);
        assert!(at < 1e-4, "b = {b}: at the exact fold the residual is {at:.3e}");
        let off = exact_fold_residual(b, 20, 0.05);
        assert!(off > 1e-2, "b = {b}: 0.05 away in m1 it is {off:.3e}, so the first number means something");
        // The orbit is SAMPLED, so this is interpolation error, and the
        // collocation row holds x': the derivative of a degree-m interpolant
        // converges at h^m, order 4.
        let (e1, e2, e4) = (exact_fold_residual(b, 10, 0.0), exact_fold_residual(b, 20, 0.0), exact_fold_residual(b, 40, 0.0));
        for (coarse, fine, what) in [(e1, e2, "10 to 20"), (e2, e4, "20 to 40")] {
            let order = (coarse / fine).ln() / 2f64.ln();
            assert!((order - 4.0).abs() < 0.2, "b = {b}: order {order:.2} from {what} intervals ({coarse:.3e} to {fine:.3e})");
        }
    }
    // h is wired in: with b nonzero, h = 0 is NOT a solution.
    let m2 = 1.0;
    let sys = fold_system(0.4, m2, 20);
    let (orbit, period, v, h) = exact_fold(0.4, m2, 20);
    assert!(h.abs() > 0.1, "the twisted form's h is far from zero ({h:.4})");
    let x = sys.pack(&orbit, period, &v, 0.0, -m2 * m2 / 4.0, m2);
    let mut g = vec![0.0; sys.system_dim() - 1];
    sys.residual(&x, &mut g);
    assert!(max_abs(&g) > 1e-2, "dropping h breaks the null-vector equation ({:.3e})", max_abs(&g));
}

/// The analytic Jacobian against central differences of the residual, at a
/// point off the curve (so no term vanishes by luck) with h nonzero.
#[test]
fn the_jacobian_against_central_differences() {
    let m2 = 1.3;
    let sys = fold_system(0.4, m2, 6);
    sys.set_auto_phase(false);
    let (orbit, period, v, h) = exact_fold(0.4, m2, 6);
    // Distort everything: the orbit, v, h, T and both parameters.
    let distorted_orbit: Vec<f64> = orbit.iter().enumerate().map(|(k, o)| o * (1.0 + 0.1 * ((k as f64) * 0.7).sin())).collect();
    let distorted_v: Vec<f64> = v.iter().enumerate().map(|(k, o)| o + 0.2 * ((k as f64) * 1.3).cos()).collect();
    let x = sys.pack(&distorted_orbit, period * 1.05, &distorted_v, h + 0.3, -0.3, m2 + 0.1);
    let dim = sys.system_dim();
    let mut analytic = Matrix::zeros(dim - 1, dim);
    sys.jacobian(&x, &mut analytic);
    let (mut gp, mut gm) = (vec![0.0; dim - 1], vec![0.0; dim - 1]);
    let mut worst: f64 = 0.0;
    for col in 0..dim {
        let step = 1e-6 * x[col].abs().max(1.0);
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[col] += step;
        xm[col] -= step;
        sys.residual(&xp, &mut gp);
        sys.residual(&xm, &mut gm);
        for row in 0..dim - 1 {
            let fd = (gp[row] - gm[row]) / (2.0 * step);
            worst = worst.max((analytic[(row, col)] - fd).abs() / fd.abs().max(1.0));
        }
    }
    assert!(worst < 1e-6, "every entry agrees with central differences (worst {worst:.3e})");
}

/// The default `jacobian_directional_derivative` (a difference of exact
/// Jacobians) against the second derivative written down: for the Bautin
/// plane, d/ds J(u + s v) at s = 0.
#[test]
fn the_directional_derivative_of_the_jacobian() {
    let p = BautinPlane { b: 0.4 };
    let (u, l, v) = ([0.3, -0.7], [-0.2, 1.1], [0.9, 0.4]);
    let mut fd = Matrix::zeros(2, 2);
    fd_jacobian_directional_derivative(&p, &u, &l, &v, &mut fd);
    // Richardson on the analytic Jacobian with a much smaller step as the
    // reference: accurate to ~1e-10.
    let reference = |s: f64| {
        let (mut jp, mut jm) = (Matrix::zeros(2, 2), Matrix::zeros(2, 2));
        p.jacobian(&[u[0] + s * v[0], u[1] + s * v[1]], &l, &mut jp);
        p.jacobian(&[u[0] - s * v[0], u[1] - s * v[1]], &l, &mut jm);
        [(jp[(0, 0)] - jm[(0, 0)]) / (2.0 * s), (jp[(0, 1)] - jm[(0, 1)]) / (2.0 * s), (jp[(1, 0)] - jm[(1, 0)]) / (2.0 * s), (jp[(1, 1)] - jm[(1, 1)]) / (2.0 * s)]
    };
    let (r1, r2) = (reference(1e-3), reference(5e-4));
    for (k, (i, j)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
        let exact = (4.0 * r2[k] - r1[k]) / 3.0;
        assert!((fd[(i, j)] - exact).abs() < 1e-8, "entry ({i},{j}): {} against {exact}", fd[(i, j)]);
    }
    // A zero direction gives zero, not a division by zero.
    fd_jacobian_directional_derivative(&p, &u, &l, &[0.0, 0.0], &mut fd);
    assert!(fd[(0, 0)] == 0.0 && fd[(1, 1)] == 0.0);
}

fn continue_fold_curve(b: f64, condensed: bool) -> Branch {
    // The first parameter is m1, the curve m1 = -m2^2/4: bounding m1 to
    // [-2.25, -0.0625] keeps m2 in [0.5, 3]. The lower end matters: as m2 -> 0
    // the fold runs into the Bautin point, where the cycle shrinks to nothing
    // and the construction degenerates (Delphi: half a percent out at
    // m2 = 0.023, the degeneracy, not a defect).
    let opts = ContinuationOptions {
        parameter_min: -2.25,
        parameter_max: -0.0625,
        initial_step: 0.05,
        max_step: 0.2,
        max_points: 41,
        detect_bifurcations: false,
        use_condensation: condensed,
        ..ContinuationOptions::default()
    };
    let m2 = 1.0;
    let sys = fold_system(b, m2, 20);
    let (orbit, period, v, h) = exact_fold(b, m2, 20);
    let x0 = sys.pack(&orbit, period, &v, h, -m2 * m2 / 4.0, m2);
    let mut engine = ContinuationEngine::new(&sys, opts);
    engine.initialise(&x0, 1).expect("the fold-of-cycles curve starts from the exact point");
    engine.run();
    engine.into_branch()
}

/// Every point of a fold-of-cycles curve against the closed form.
fn worst_against_closed_form(b: f64, branch: &Branch) -> (f64, f64, f64) {
    let (mut wm1, mut wr, mut wt) = (0.0f64, 0.0f64, 0.0f64);
    for p in &branch.points {
        let m2 = p.lambda[1];
        let r = (m2 / 2.0).sqrt();
        wm1 = wm1.max((p.lambda[0] + m2 * m2 / 4.0).abs());
        wr = wr.max((0.5 * (p.u_max[0] - p.u_min[0]) - r).abs());
        wt = wt.max((p.period - 2.0 * PI / (OMEGA + b * r * r)).abs());
    }
    (wm1, wr, wt)
}

#[test]
fn continuing_a_fold_of_cycles_curve() {
    for b in [0.0, 0.4] {
        let branch = continue_fold_curve(b, true);
        let (first, last) = (branch.points[0].lambda[1], branch.points.last().unwrap().lambda[1]);
        assert!(branch.points.len() > 10, "b = {b}: {} points, m2 from {first:.4} to {last:.4}", branch.points.len());
        assert!((last - first).abs() > 0.5, "b = {b}: the curve gets somewhere in m2 ({first:.4} to {last:.4})");
        let (wm1, wr, wt) = worst_against_closed_form(b, &branch);
        assert!(wm1 < 1e-8, "b = {b}: every point satisfies m1 = -m2^2/4 to {wm1:.3e}");
        // The parameter relation alone would not catch a curve of the right
        // shape carrying the wrong orbit.
        assert!(wr < 1e-7, "b = {b}: with amplitude sqrt(m2/2) to {wr:.3e}");
        assert!(wt < 1e-6, "b = {b}: and period 2 pi / (omega + b r^2) to {wt:.3e}");
        let iterations = branch.points[1..].iter().map(|p| p.newton_iterations).max().unwrap();
        assert!(iterations <= 4, "b = {b}: the corrector converges quickly ({iterations} iterations at most)");
    }
}

#[test]
fn the_condensed_and_dense_solves_agree() {
    // The block shape (2n per node, four border columns) is what condensation
    // relies on: if it were wrong the condensed solve would decline or differ.
    let (condensed, dense) = (continue_fold_curve(0.4, true), continue_fold_curve(0.4, false));
    assert_eq!(condensed.points.len(), dense.points.len());
    let worst = condensed
        .points
        .iter()
        .zip(&dense.points)
        .map(|(a, b)| (a.lambda[0] - b.lambda[0]).abs().max((a.lambda[1] - b.lambda[1]).abs()).max((a.period - b.period).abs()))
        .fold(0.0, f64::max);
    assert!(worst < 1e-9, "the same curve either way (worst difference {worst:.3e})");
}

#[test]
fn a_fold_curve_from_a_fold_located_on_a_cycle_branch() {
    // The whole route: a cycle branch in m1 at m2 = 1.2 from the outer cycle,
    // the fold of cycles located on it, the curve started there (no re-solve:
    // at a fold the square system is singular) and continued in (m1, m2).
    let (b, m2) = (0.4, 1.2);
    let branch_opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, max_points: 300, ..ContinuationOptions::default() };
    let cycles = PeriodicOrbitCurve::new(BautinPlane { b }, &[0.5, m2], 0, 20, 4).unwrap();
    // The outer cycle at m1 = 0.5: r^2 = (m2 + sqrt(m2^2 + 2))/2.
    let r = ((m2 + (m2 * m2 + 2.0f64).sqrt()) / 2.0).sqrt();
    let x0 = cycles.predict_from_hopf(&[0.0, 0.0], &[1.0, 0.0], &[0.0, -1.0], OMEGA + b * r * r, r, 0.5);
    let mut engine = ContinuationEngine::new(&cycles, branch_opts);
    engine.initialise(&x0, -1).unwrap();
    engine.run();
    let located = engine.into_branch();
    let lpc: &CurvePoint = &located.bifurcations.iter().find(|i| i.kind == BifurcationKind::FoldCycle).expect("a fold of cycles on the branch").point;
    assert_eq!(lpc.mesh.len(), 21, "the located point carries its mesh");
    assert!((lpc.lambda[0] + m2 * m2 / 4.0).abs() < 1e-6, "located at m1 = -m2^2/4 ({})", lpc.lambda[0]);

    let (curve, x0, sigma) = start_cycle_curve(CycleCurveKind::FoldCycle, BautinPlane { b }, lpc, 0, 1, 4).unwrap();
    assert!(sigma < 1e-6, "the orbit Jacobian is singular there (smallest singular value {sigma:.3e})");
    let (_, _, h) = curve.unpack(&x0);
    let r_fold = (m2 / 2.0).sqrt();
    let om = OMEGA + b * r_fold * r_fold;
    let h0 = -4.0 * PI * b * r_fold / (om * om);
    let h_exact = h0 / (1.0 + h0 * h0).sqrt();
    assert!((h.abs() - h_exact.abs()).abs() < 1e-4, "the seeded h is the family's dT/dr, normalised ({h:.6} against +-{h_exact:.6})");
    let mut g = vec![0.0; curve.system_dim() - 1];
    curve.residual(&x0, &mut g);
    assert!(max_abs(&g) < 1e-6, "the start satisfies the extended system already ({:.3e})", max_abs(&g));

    let opts = ContinuationOptions { parameter_min: -2.25, parameter_max: -0.0625, initial_step: 0.05, max_step: 0.2, max_points: 30, detect_bifurcations: false, ..ContinuationOptions::default() };
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&curve, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        let branch = engine.into_branch();
        assert!(branch.points.len() > 10, "direction {direction}: {} points", branch.points.len());
        let (wm1, wr, wt) = worst_against_closed_form(b, &branch);
        assert!(wm1 < 1e-8 && wr < 1e-7 && wt < 1e-6, "direction {direction}: on the closed form (m1 {wm1:.3e}, r {wr:.3e}, T {wt:.3e})");
    }
}

#[test]
fn the_block_shape_condenses_the_augmented_jacobian() {
    // Directly, because the engine falls back to the dense LU silently when
    // condensation declines, so an agreeing curve alone does not show the
    // shape is right: the arclength-augmented matrix [DG; tau] must condense
    // with the system's own block shape, and solve as the dense LU does.
    let m2 = 1.0;
    let sys = fold_system(0.4, m2, 8);
    let (orbit, period, v, h) = exact_fold(0.4, m2, 8);
    let x = sys.pack(&orbit, period, &v, h, -m2 * m2 / 4.0, m2);
    let dim = sys.system_dim();
    let mut dg = Matrix::zeros(dim - 1, dim);
    sys.jacobian(&x, &mut dg);
    let mut a = Matrix::zeros(dim, dim);
    for i in 0..dim - 1 {
        for j in 0..dim {
            a[(i, j)] = dg[(i, j)];
        }
    }
    for j in 0..dim {
        a[(dim - 1, j)] = 1.0 / (1.0 + j as f64);
    }
    let shape = sys.block_shape().expect("a block shape");
    assert_eq!(shape.dim(), dim, "the shape's dimension is the augmented matrix's");
    let condensed = pkt_bif::condensation::CondensedLu::factor(&a, shape).expect("condensation accepts the shape");
    let dense = pkt_bif::linalg::Lu::new(&a).unwrap();
    let rhs: Vec<f64> = (0..dim).map(|k| ((k as f64) * 0.37).sin()).collect();
    let (xc, xd) = (condensed.solve(&rhs).unwrap(), dense.solve(&rhs).unwrap());
    let scale = max_abs(&xd);
    let worst = xc.iter().zip(&xd).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / scale;
    assert!(worst < 1e-9, "the condensed solve agrees with the dense one (relative {worst:.3e})");
}

#[test]
fn a_start_on_a_non_uniform_mesh_keeps_its_mesh() {
    // A cycle branch's mesh adapts, so a located point's node values are
    // only meaningful on ITS mesh. On the Bautin circles the monitor function
    // is constant and the mesh stays uniform, which hides a starter that
    // ignores it; so here the exact fold is sampled on a deliberately
    // non-uniform mesh, t = s + 0.5 sin(2 pi s) / (2 pi).
    let (b, m2, nint, m) = (0.4, 1.0, 20, 4);
    let mesh: Vec<f64> = (0..=nint).map(|j| {
        let s = j as f64 / nint as f64;
        s + 0.5 * (2.0 * PI * s).sin() / (2.0 * PI)
    }).collect();
    let r = (m2 / 2.0f64).sqrt();
    let period = 2.0 * PI / (OMEGA + b * r * r);
    let mut raw_x = Vec::new();
    for node in 0..nint * m + 1 {
        let (j, k) = if node == nint * m { (nint - 1, m) } else { (node / m, node % m) };
        let t = mesh[j] + (k as f64 / m as f64) * (mesh[j + 1] - mesh[j]);
        raw_x.extend_from_slice(&[r * (2.0 * PI * t).cos(), r * (2.0 * PI * t).sin()]);
    }
    raw_x.extend_from_slice(&[period, -m2 * m2 / 4.0]);
    let lpc = CurvePoint { raw_x, mesh: mesh.clone(), lambda: vec![-m2 * m2 / 4.0, m2], ..Default::default() };
    let (curve, x0, _) = start_cycle_curve(CycleCurveKind::FoldCycle, BautinPlane { b }, &lpc, 0, 1, m).unwrap();
    assert_eq!(curve.orbit().mesh(), mesh.as_slice(), "the curve adopts the located point's mesh");
    let mut g = vec![0.0; curve.system_dim() - 1];
    curve.residual(&x0, &mut g);
    assert!(max_abs(&g) < 1e-3, "and the start satisfies the extended system on it ({:.3e})", max_abs(&g));
}

#[test]
fn the_phase_reference_follows_the_curve() {
    // After a run the phase reference is the last accepted orbit. A stale one
    // still pins the phase on the Bautin circles, so nothing else notices
    // (found by mutation, as on a cycle branch in M6).
    let m2 = 1.0;
    let sys = fold_system(0.4, m2, 10);
    let (orbit, period, v, h) = exact_fold(0.4, m2, 10);
    let x0 = sys.pack(&orbit, period, &v, h, -m2 * m2 / 4.0, m2);
    let opts = ContinuationOptions { parameter_min: -2.25, parameter_max: -0.0625, max_points: 8, detect_bifurcations: false, ..ContinuationOptions::default() };
    let mut engine = ContinuationEngine::new(&sys, opts);
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    let last = engine.current_x().to_vec();
    let (inner, _, _) = sys.unpack(&last);
    let mut fresh = pkt_bif::collocation::PeriodicOrbitSystem::new(BautinPlane { b: 0.4 }, &[last[sys.index_p()], last[sys.index_q()]], 10, 4).unwrap();
    fresh.set_reference(&inner);
    let held = sys.orbit().reference_derivative().unwrap().to_vec();
    let d = held.iter().zip(fresh.reference_derivative().unwrap()).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max);
    assert!(d < 1e-12, "the phase reference is the last accepted orbit (max |diff| = {d:.3e})");
}

// ---- Period doubling ----

/// Rossler, parameters [c, a, b] (Delphi's `TRossler`).
struct Rossler;

impl BifurcationProblem for Rossler {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        3
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = -u[1] - u[2];
        r[1] = u[0] + l[1] * u[1];
        r[2] = l[2] + u[2] * (u[0] - l[0]);
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(3, 3, &[0.0, -1.0, -1.0, 1.0, l[1], 0.0, u[2], 0.0, u[0] - l[0]]);
    }
}

/// Rossler's first period doubling, located on the period-1 cycle branch
/// from a trajectory at c = 2.5 (a = b = 0.2), as Delphi's suite does.
fn rossler_period_doubling() -> CurvePoint {
    use pkt_bif::run::{CycleRun, CycleSeed};
    let run = CycleRun {
        problem: &Rossler,
        model_name: "rossler".into(),
        model_source: "test".into(),
        lambda0: vec![2.5, 0.2, 0.2],
        active: 0,
        u0: vec![1.0, 1.0, 1.0],
        direction: 1,
        seed: CycleSeed::Trajectory { at: None, start: Some(vec![1.0, 1.0, 1.0]), settle: 400.0, search: 60.0, step: 1e-3 },
        intervals: 20,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: 2.0, parameter_max: 4.0, max_step: 0.03, max_points: 400, ..ContinuationOptions::default() },
        cycle_max_points: None,
    }
    .run()
    .unwrap();
    let pd = run.branches[0].bifurcations.iter().find(|i| i.kind == BifurcationKind::PeriodDoubling).expect("a period doubling on Rossler's cycle branch");
    pd.point.clone()
}

#[test]
fn a_period_doubling_located_and_then_followed() {
    let pd = rossler_period_doubling();
    // The published value (Delphi located 2.8324453540).
    assert!((pd.lambda[0] - 2.8324).abs() < 1e-3, "located at c = {:.10}, against the published 2.8324", pd.lambda[0]);

    let (curve, x0, sigma) = start_cycle_curve(CycleCurveKind::PeriodDoubling, Rossler, &pd, 0, 1, 4).unwrap();
    // The antiperiodic operator is singular HERE (and its smallest singular
    // vector is a null vector, not just the least regular direction).
    assert!(sigma < 1e-6, "the antiperiodic operator is singular at the PD (smallest singular value {sigma:.3e})");
    assert_eq!(curve.system_dim(), 6 * curve.orbit().node_count() + 3, "x and v per node, then T, c, a: no h");
    // The residual BY BLOCK: the phase row carries the reference's own
    // error (its derivative jumps at mesh points), so lumping it in sets the
    // check to the loosest thing in it (Delphi: 5e-13 against 1.7e-5).
    let mut g = vec![0.0; curve.system_dim() - 1];
    curve.residual(&x0, &mut g);
    let nodes = curve.orbit().node_count();
    let coll_rows = 6 * (nodes - 1);
    let orbit_part = (0..coll_rows).filter(|r| r % 6 < 3).map(|r| g[r].abs()).fold(0.0, f64::max);
    let null_part = (0..coll_rows).filter(|r| r % 6 >= 3).map(|r| g[r].abs()).fold(0.0, f64::max);
    let boundary = g[coll_rows..coll_rows + 6].iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let norm = g[g.len() - 1].abs();
    // The orbit is the located point as the engine's corrector left it (to
    // its scaled tolerance; measured 9.6e-9), not re-solved as Delphi did
    // (5e-13): the curve's first correction finishes the job.
    assert!(orbit_part < 1e-7, "the orbit solves its own collocation there ({orbit_part:.3e})");
    assert!(null_part < 1e-10, "and the null vector its antiperiodic problem ({null_part:.3e}): which is what says this is a period doubling at all");
    assert!(boundary < 1e-9 && norm < 1e-12, "periodic x, antiperiodic v, unit v ({boundary:.3e}, {norm:.3e})");

    let opts = ContinuationOptions { parameter_min: 1.0, parameter_max: 6.0, initial_step: 0.01, max_step: 0.05, max_points: 26, detect_bifurcations: false, ..ContinuationOptions::default() };
    let mut engine = ContinuationEngine::new(&curve, opts);
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    let last_x = engine.current_x().to_vec();
    let branch = engine.into_branch();
    let (first, last) = (&branch.points[0], branch.points.last().unwrap());
    assert!(branch.points.len() > 10, "{} points, c {:.5} -> {:.5}, a {:.5} -> {:.5}", branch.points.len(), first.lambda[0], last.lambda[0], first.lambda[1], last.lambda[1]);
    // Both parameters move (measured: c 2.8324 -> 2.9256, a 0.2 -> 0.1940 in
    // 25 steps, the direction of Delphi's baseline curve, c up and a down).
    assert!(last.lambda[0] - first.lambda[0] > 0.05 && first.lambda[1] - last.lambda[1] > 1e-3, "c rises and a falls along the curve (c {:.5} -> {:.5}, a {:.5} -> {:.5})", first.lambda[0], last.lambda[0], first.lambda[1], last.lambda[1]);

    // THE INDEPENDENT CHECK. The curve is an antiperiodic null vector in an
    // extended BVP; the multipliers come from the variational system with
    // Phi(0) = I, eigen-decomposed. At the far end of the curve a multiplier
    // computed that way sits at -1.
    let (inner, _, _) = curve.unpack(&last_x);
    let mut orbit = pkt_bif::collocation::PeriodicOrbitSystem::new(Rossler, &[last.lambda[0], last.lambda[1], 0.2], 20, 4).unwrap();
    orbit.adopt_mesh(curve.orbit().mesh());
    orbit.set_reference(&inner);
    let (mult, trivial) = pkt_bif::collocation::floquet_multipliers(&orbit, &inner).unwrap();
    let nearest = mult.iter().map(|z| ((z.re + 1.0).powi(2) + z.im * z.im).sqrt()).fold(f64::INFINITY, f64::min);
    assert!(nearest < 1e-8, "at the far end an independently computed multiplier sits at -1 to {nearest:.3e}");
    assert!(trivial < 1e-6, "with the trivial multiplier off by {trivial:.3e}, so the orbit is well resolved and that is worth reading");
}

#[test]
fn the_period_doubling_jacobian_and_shape() {
    // Central differences and a direct condensation, for the PD layout (no h,
    // three border columns, the antiperiodic row).
    let pd = rossler_period_doubling();
    let (curve, x0, _) = start_cycle_curve(CycleCurveKind::PeriodDoubling, Rossler, &pd, 0, 1, 4).unwrap();
    curve.set_auto_phase(false);
    let x: Vec<f64> = x0.iter().enumerate().map(|(k, v)| v * (1.0 + 0.05 * ((k as f64) * 0.9).sin())).collect();
    let dim = curve.system_dim();
    let mut analytic = Matrix::zeros(dim - 1, dim);
    curve.jacobian(&x, &mut analytic);
    let (mut gp, mut gm) = (vec![0.0; dim - 1], vec![0.0; dim - 1]);
    let mut worst: f64 = 0.0;
    for col in 0..dim {
        let step = 1e-6 * x[col].abs().max(1.0);
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[col] += step;
        xm[col] -= step;
        curve.residual(&xp, &mut gp);
        curve.residual(&xm, &mut gm);
        for row in 0..dim - 1 {
            let fd = (gp[row] - gm[row]) / (2.0 * step);
            worst = worst.max((analytic[(row, col)] - fd).abs() / fd.abs().max(1.0));
        }
    }
    assert!(worst < 1e-6, "every entry agrees with central differences (worst {worst:.3e})");
    let mut a = Matrix::zeros(dim, dim);
    for i in 0..dim - 1 {
        for j in 0..dim {
            a[(i, j)] = analytic[(i, j)];
        }
    }
    for j in 0..dim {
        a[(dim - 1, j)] = 1.0 / (1.0 + j as f64);
    }
    let shape = curve.block_shape().unwrap();
    assert_eq!((shape.border_cols, shape.dim()), (3, dim));
    let condensed = pkt_bif::condensation::CondensedLu::factor(&a, shape).expect("condensation accepts the PD shape");
    let rhs: Vec<f64> = (0..dim).map(|k| ((k as f64) * 0.37).sin()).collect();
    let (xc, xd) = (condensed.solve(&rhs).unwrap(), pkt_bif::linalg::Lu::new(&a).unwrap().solve(&rhs).unwrap());
    let rel = xc.iter().zip(&xd).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / max_abs(&xd);
    assert!(rel < 1e-9, "the condensed solve agrees with the dense one ({rel:.3e})");
}

// ---- Neimark-Sacker ----

/// Delphi's `TNSExact`: the unit circle (period 2 pi) with a transverse block
/// u' = a u - W v, v' = W u + a v, constant along it. Multipliers 1, the
/// radial exp(-2T), and the transverse pair exp(aT) exp(+-i W T): the NS locus
/// is exactly a = 0 and the angle exactly theta = 2 pi W. Parameters [a, W].
/// The transverse block is DECOUPLED from the cycle, so this exercises the
/// complex boundary rows, the free angle, the phase row and the
/// continuation, not a complex null vector coupled to the orbit (the
/// electronic circuit in matcont_cycles.rs does that).
struct NsExact;

impl BifurcationProblem for NsExact {
    fn state_dim(&self) -> usize {
        4
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let rr = u[0] * u[0] + u[1] * u[1];
        r[0] = u[0] - u[1] - u[0] * rr;
        r[1] = u[0] + u[1] - u[1] * rr;
        r[2] = l[0] * u[2] - l[1] * u[3];
        r[3] = l[1] * u[2] + l[0] * u[3];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(
            4,
            4,
            &[
                1.0 - (3.0 * u[0] * u[0] + u[1] * u[1]),
                -1.0 - 2.0 * u[0] * u[1],
                0.0,
                0.0,
                1.0 - 2.0 * u[0] * u[1],
                1.0 - (u[0] * u[0] + 3.0 * u[1] * u[1]),
                0.0,
                0.0,
                0.0,
                0.0,
                l[0],
                -l[1],
                0.0,
                0.0,
                l[1],
                l[0],
            ],
        );
    }
}

/// The exact Neimark-Sacker point at rotation rate w, packed, the growth rate
/// displaced by da: orbit (cos, sin, 0, 0), T = 2 pi, theta = 2 pi w, and the
/// null vector s exp(i phi) (0, 0, 1, -i) with phi = theta t and s = 1/sqrt 2
/// (int |v|^2 = 1). `theta_sign` -1 packs the REVERSED rotation.
fn exact_ns(sys: &CycleCurveSystem<NsExact>, nint: usize, w: f64, da: f64, theta_sign: f64) -> Vec<f64> {
    let nodes = nint * 4 + 1;
    let theta = 2.0 * PI * w;
    let s = 1.0 / 2f64.sqrt();
    let (mut orbit, mut vre, mut vim) = (vec![0.0; 4 * nodes], vec![0.0; 4 * nodes], vec![0.0; 4 * nodes]);
    for k in 0..nodes {
        let t = k as f64 / (nint * 4) as f64;
        let phi = theta * t;
        orbit[4 * k] = (2.0 * PI * t).cos();
        orbit[4 * k + 1] = (2.0 * PI * t).sin();
        vre[4 * k + 2] = s * phi.cos();
        vre[4 * k + 3] = s * phi.sin();
        vim[4 * k + 2] = s * phi.sin();
        vim[4 * k + 3] = -s * phi.cos();
    }
    sys.pack_complex(&orbit, 2.0 * PI, &vre, &vim, theta_sign * theta, (da, w))
}

fn ns_system(nint: usize) -> CycleCurveSystem<NsExact> {
    CycleCurveSystem::new(CycleCurveKind::NeimarkSacker, NsExact, &[0.0, 0.3], 0, 1, nint, 4).unwrap()
}

fn exact_ns_residual(nint: usize, da: f64, theta_sign: f64) -> f64 {
    let sys = ns_system(nint);
    let x = exact_ns(&sys, nint, 0.3, da, theta_sign);
    let mut g = vec![0.0; sys.system_dim() - 1];
    sys.residual(&x, &mut g);
    max_abs(&g)
}

#[test]
fn the_neimark_sacker_system_against_a_closed_form() {
    // Orbit, period, complex null vector and theta all written down; W = 0.3
    // puts theta at 0.6 pi, clear of 0 and pi.
    let at = exact_ns_residual(20, 0.0, 1.0);
    assert!(at < 1e-4, "at the exact Neimark-Sacker the residual is {at:.3e}");
    let off = exact_ns_residual(20, 0.05, 1.0);
    assert!(off > 1e-2, "with the transverse growth at 0.05 instead of 0 it is {off:.3e}");
    let (e1, e2) = (exact_ns_residual(10, 0.0, 1.0), exact_ns_residual(20, 0.0, 1.0));
    let order = (e1 / e2).ln() / 2f64.ln();
    assert!((order - 4.0).abs() < 0.2, "falling at order {order:.2} ({e1:.3e} to {e2:.3e}), as the fold's does");
    // A sign error in the rotation hides at theta = pi (sin theta = 0, the
    // period doubling's condition) and Delphi found it only away from pi:
    // here, the reversed rotation must not satisfy the system.
    let reversed = exact_ns_residual(20, 0.0, -1.0);
    assert!(reversed > 1e-1, "the reversed rotation does not satisfy it ({reversed:.3e})");
}

#[test]
fn continuing_a_neimark_sacker_curve() {
    let opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, initial_step: 0.02, max_step: 0.05, max_points: 31, detect_bifurcations: false, ..ContinuationOptions::default() };
    let sys = ns_system(20);
    let x0 = exact_ns(&sys, 20, 0.3, 0.0, 1.0);
    let mut engine = ContinuationEngine::new(&sys, opts);
    engine.initialise(&x0, 1).expect("the Neimark-Sacker curve starts from the exact point");
    engine.run();
    let last_x = engine.current_x().to_vec();
    let branch = engine.into_branch();
    let (first_w, last_w) = (branch.points[0].lambda[1], branch.points.last().unwrap().lambda[1]);
    assert!(branch.points.len() > 15, "{} points, W from {first_w:.5} to {last_w:.5}", branch.points.len());
    assert!((last_w - first_w).abs() > 0.05, "W moves ({first_w:.5} -> {last_w:.5})");
    let worst_a = branch.points.iter().map(|p| p.lambda[0].abs()).fold(0.0, f64::max);
    let worst_t = branch.points.iter().map(|p| (p.period - 2.0 * PI).abs()).fold(0.0, f64::max);
    assert!(worst_a < 1e-12, "every point sits on a = 0 to {worst_a:.3e}");
    assert!(worst_t < 1e-8, "with period 2 pi to {worst_t:.3e}");
    // The complex null vector's phase reference follows the curve too: after
    // the run it is the last accepted null vector (a stale one still pins the
    // phase here, so nothing else notices; found by mutation).
    let parts = sys.parts(&last_x);
    let (re, im) = sys.null_reference().expect("a reference");
    let d = re.iter().zip(&parts.v).chain(im.iter().zip(&parts.v_im)).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(d == 0.0, "the null vector's reference is the last accepted one (max |diff| = {d:.3e})");
    // theta is an UNKNOWN here, solved for rather than supplied.
    let theta = sys.parts(&last_x).theta;
    assert!((theta - 2.0 * PI * last_w).abs() < 1e-9, "and the angle it carries is 2 pi W ({theta:.10} against {:.10})", 2.0 * PI * last_w);
}

#[test]
fn the_neimark_sacker_jacobian_and_shape() {
    let sys = ns_system(6);
    let x0 = exact_ns(&sys, 6, 0.3, 0.0, 1.0);
    sys.set_auto_phase(false);
    let x: Vec<f64> = x0.iter().enumerate().map(|(k, v)| v * (1.0 + 0.05 * ((k as f64) * 0.9).sin()) + 0.01 * ((k as f64) * 0.31).cos()).collect();
    let dim = sys.system_dim();
    let mut analytic = Matrix::zeros(dim - 1, dim);
    sys.jacobian(&x, &mut analytic);
    let (mut gp, mut gm) = (vec![0.0; dim - 1], vec![0.0; dim - 1]);
    let mut worst: f64 = 0.0;
    for col in 0..dim {
        let step = 1e-6 * x[col].abs().max(1.0);
        let (mut xp, mut xm) = (x.clone(), x.clone());
        xp[col] += step;
        xm[col] -= step;
        sys.residual(&xp, &mut gp);
        sys.residual(&xm, &mut gm);
        for row in 0..dim - 1 {
            let fd = (gp[row] - gm[row]) / (2.0 * step);
            worst = worst.max((analytic[(row, col)] - fd).abs() / fd.abs().max(1.0));
        }
    }
    assert!(worst < 1e-6, "every entry agrees with central differences (worst {worst:.3e})");
    let mut a = Matrix::zeros(dim, dim);
    for i in 0..dim - 1 {
        for j in 0..dim {
            a[(i, j)] = analytic[(i, j)];
        }
    }
    for j in 0..dim {
        a[(dim - 1, j)] = 1.0 / (1.0 + j as f64);
    }
    let shape = sys.block_shape().unwrap();
    assert_eq!((shape.state_dim, shape.border_cols, shape.dim()), (12, 4, dim), "3n per node; T, theta and both parameters");
    let condensed = pkt_bif::condensation::CondensedLu::factor(&a, shape).expect("condensation accepts the NS shape");
    let rhs: Vec<f64> = (0..dim).map(|k| ((k as f64) * 0.37).sin()).collect();
    let (xc, xd) = (condensed.solve(&rhs).unwrap(), pkt_bif::linalg::Lu::new(&a).unwrap().solve(&rhs).unwrap());
    let rel = xc.iter().zip(&xd).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / max_abs(&xd);
    assert!(rel < 1e-9, "the condensed solve agrees with the dense one ({rel:.3e})");
}

#[test]
fn a_neimark_sacker_curve_from_one_located_on_a_cycle_branch() {
    // The whole route: the unit circle continued in a from a = -0.3 (W =
    // 0.3), the Neimark-Sacker located at a = 0, theta read from the
    // multipliers, the complex null vector seeded, and the curve continued.
    let w = 0.3;
    let cycles = PeriodicOrbitCurve::new(NsExact, &[-0.3, w], 0, 20, 4).unwrap();
    let x0 = cycles.predict_from_hopf(&[0.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], &[0.0, -1.0, 0.0, 0.0], 1.0, 1.0, -0.3);
    let mut engine = ContinuationEngine::new(&cycles, ContinuationOptions { parameter_min: -0.5, parameter_max: 0.5, max_points: 100, ..ContinuationOptions::default() });
    engine.initialise(&x0, 1).unwrap();
    engine.run();
    let branch = engine.into_branch();
    let ns = &branch.bifurcations.iter().find(|i| i.kind == BifurcationKind::NeimarkSacker).expect("a Neimark-Sacker on the branch").point;
    assert!(ns.lambda[0].abs() < 1e-8, "located at a = 0 ({:.3e})", ns.lambda[0]);

    let (curve, x0, sigma) = start_cycle_curve(CycleCurveKind::NeimarkSacker, NsExact, ns, 0, 1, 4).unwrap();
    assert!(sigma < 1e-8, "the rotated operator is singular there ({sigma:.3e})");
    let theta = curve.parts(&x0).theta;
    assert!((theta - 2.0 * PI * w).abs() < 1e-9, "theta from the multipliers is 2 pi W ({theta:.10})");
    let mut g = vec![0.0; curve.system_dim() - 1];
    curve.residual(&x0, &mut g);
    // Block by block: the orbit's phase row is measured against the orbit
    // itself, whose derivative jumps at mesh points, so it is not zero even
    // for an exact solution (M6; here 8.4e-7 with everything else below
    // 1e-8). Lumping it in would set the check to the loosest thing in it.
    let phase_row = g.len() - 3;
    let rest = g.iter().enumerate().filter(|(i, _)| *i != phase_row).map(|(_, v)| v.abs()).fold(0.0, f64::max);
    assert!(rest < 1e-7, "the start satisfies the extended system ({rest:.3e}, the orbit's phase row aside)");
    assert!(g[phase_row].abs() < 1e-5, "and the orbit's phase row is the reference's own jump error ({:.3e})", g[phase_row]);

    let opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, initial_step: 0.02, max_step: 0.05, max_points: 20, detect_bifurcations: false, ..ContinuationOptions::default() };
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&curve, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        let last_x = engine.current_x().to_vec();
        let branch = engine.into_branch();
        let last = branch.points.last().unwrap();
        assert!(branch.points.len() > 10, "direction {direction}: {} points", branch.points.len());
        assert!((last.lambda[1] - w).abs() > 0.02, "direction {direction}: W moves ({:.5})", last.lambda[1]);
        let worst_a = branch.points.iter().map(|p| p.lambda[0].abs()).fold(0.0, f64::max);
        assert!(worst_a < 1e-10, "direction {direction}: on a = 0 to {worst_a:.3e}");
        let theta = curve.parts(&last_x).theta;
        assert!((theta - 2.0 * PI * last.lambda[1]).abs() < 1e-8, "direction {direction}: theta = 2 pi W ({theta:.10})");
    }
}

// ---- Codimension-2 points on the curves ----

/// `NsExact` plus two more decoupled transverse blocks whose growth is tied
/// to W, so that along the Neimark-Sacker curve (a = 0, theta = 2 pi W) a
/// second multiplier event happens at an EXACT place: a scalar z' = (W -
/// 0.4) z (multiplier exp(2 pi (W - 0.4)), at +1 when W = 0.4: LPNS), and a
/// pair (p, q)' = (W - 0.2)(p, q) + 0.7 J (p, q) (on the unit circle when
/// W = 0.2, at angle 1.4 pi, clear of the critical pair: NSNS). Delphi's
/// suite has no positive case of any collision: only the resonances and
/// the absence of false positives.
struct NsExactPlus;

impl BifurcationProblem for NsExactPlus {
    fn state_dim(&self) -> usize {
        7
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        NsExact.residual(&u[..4], l, &mut r[..4]);
        let w = l[1];
        r[4] = (w - 0.4) * u[4];
        r[5] = (w - 0.2) * u[5] - 0.7 * u[6];
        r[6] = 0.7 * u[5] + (w - 0.2) * u[6];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let mut inner = Matrix::zeros(4, 4);
        NsExact.jacobian(&u[..4], l, &mut inner);
        *j = Matrix::zeros(7, 7);
        for a in 0..4 {
            for b in 0..4 {
                j[(a, b)] = inner[(a, b)];
            }
        }
        let w = l[1];
        j[(4, 4)] = w - 0.4;
        j[(5, 5)] = w - 0.2;
        j[(5, 6)] = -0.7;
        j[(6, 5)] = 0.7;
        j[(6, 6)] = w - 0.2;
    }
}

/// The exact Neimark-Sacker point of `NsExactPlus` at W = 0.3 (the extra
/// blocks are zero on the orbit and in the null vector).
fn exact_ns_plus(sys: &CycleCurveSystem<NsExactPlus>, nint: usize) -> Vec<f64> {
    let nodes = nint * 4 + 1;
    let (w, s) = (0.3, 1.0 / 2f64.sqrt());
    let theta = 2.0 * PI * w;
    let (mut orbit, mut vre, mut vim) = (vec![0.0; 7 * nodes], vec![0.0; 7 * nodes], vec![0.0; 7 * nodes]);
    for k in 0..nodes {
        let t = k as f64 / (nint * 4) as f64;
        let phi = theta * t;
        orbit[7 * k] = (2.0 * PI * t).cos();
        orbit[7 * k + 1] = (2.0 * PI * t).sin();
        vre[7 * k + 2] = s * phi.cos();
        vre[7 * k + 3] = s * phi.sin();
        vim[7 * k + 2] = s * phi.sin();
        vim[7 * k + 3] = -s * phi.cos();
    }
    sys.pack_complex(&orbit, 2.0 * PI, &vre, &vim, theta, (0.0, w))
}

#[test]
fn codimension_two_points_on_a_neimark_sacker_curve() {
    // The resonances have exact locations (theta = 2 pi W): R4 at W = 1/4,
    // R3 at 1/3, R2 at 1/2; and the built-in collisions LPNS at 0.4 and NSNS
    // at 0.2. Which are crossed depends on the direction, so the test runs
    // both ways and asks that each one reported is where it must be, that
    // the ones in reach are all reported, and that nothing else is.
    // Ten intervals: 21 unknowns per node make this the costliest system in
    // the suite (37 ms a Newton iteration at twenty), and the exact locations
    // depend on theta, not on the mesh.
    let sys = CycleCurveSystem::new(CycleCurveKind::NeimarkSacker, NsExactPlus, &[0.0, 0.3], 0, 1, 10, 4).unwrap();
    assert_eq!(sys.test_function_count(), 8, "four strong resonances, three collisions and the Chenciner point");
    let opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, initial_step: 0.02, max_step: 0.1, max_points: 30, ..ContinuationOptions::default() };
    let mut seen = Vec::new();
    for direction in [1, -1] {
        let x0 = exact_ns_plus(&sys, 10);
        let mut engine = ContinuationEngine::new(&sys, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        let branch = engine.into_branch();
        for b in &branch.bifurcations {
            seen.push((b.kind, b.point.lambda[1]));
        }
    }
    let exact = |k: BifurcationKind| match k {
        BifurcationKind::Resonance14 => Some(0.25),
        BifurcationKind::Resonance13 => Some(1.0 / 3.0),
        BifurcationKind::Resonance12 => Some(0.5),
        BifurcationKind::FoldNeimarkSacker => Some(0.4),
        BifurcationKind::DoubleNeimarkSacker => Some(0.2),
        _ => None,
    };
    for (kind, w) in &seen {
        let target = exact(*kind).unwrap_or_else(|| panic!("nothing else is reported, but {kind:?} at W = {w}: {seen:?}"));
        assert!((w - target).abs() < 1e-6, "{kind:?} at W = {w:.10}, exactly {target:.10}");
    }
    for kind in [BifurcationKind::Resonance14, BifurcationKind::Resonance13, BifurcationKind::FoldNeimarkSacker, BifurcationKind::DoubleNeimarkSacker] {
        assert!(seen.iter().any(|(k, _)| *k == kind), "{kind:?} is reported: {seen:?}");
    }
}

/// The twisted Bautin form plus a decoupled rotating pair whose growth is
/// tied to m2: (u, v)' = (m2 - 1.5)(u, v) + 0.9 J (u, v). Along the fold of
/// cycles (m1 = -m2^2/4) the pair is on the unit circle at m2 = 1.5 exactly:
/// a fold-Neimark-Sacker point (LPNS) at (m1, m2) = (-0.5625, 1.5). And a
/// saddle block (r, s)' = ((m2 - 1.2) + 0.5 r, (m2 - 1.2) - 0.5 s): a REAL
/// pair whose product passes through 1 at m2 = 1.2 with neither multiplier
/// near the circle, which zeroes the same test function and must be
/// declined (the cycle analogue of a neutral saddle).
struct BautinWithPair;

impl BifurcationProblem for BautinWithPair {
    fn state_dim(&self) -> usize {
        6
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        BautinPlane { b: 0.4 }.residual(&u[..2], l, &mut r[..2]);
        r[2] = (l[1] - 1.5) * u[2] - 0.9 * u[3];
        r[3] = 0.9 * u[2] + (l[1] - 1.5) * u[3];
        r[4] = (l[1] - 1.2 + 0.5) * u[4];
        r[5] = (l[1] - 1.2 - 0.5) * u[5];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let mut inner = Matrix::zeros(2, 2);
        BautinPlane { b: 0.4 }.jacobian(&u[..2], l, &mut inner);
        *j = Matrix::zeros(6, 6);
        for a in 0..2 {
            for b in 0..2 {
                j[(a, b)] = inner[(a, b)];
            }
        }
        j[(2, 2)] = l[1] - 1.5;
        j[(2, 3)] = -0.9;
        j[(3, 2)] = 0.9;
        j[(3, 3)] = l[1] - 1.5;
        j[(4, 4)] = l[1] - 1.2 + 0.5;
        j[(5, 5)] = l[1] - 1.2 - 0.5;
    }
}

#[test]
fn a_fold_neimark_sacker_point_on_a_fold_of_cycles_curve() {
    let (b, m2, nint) = (0.4, 1.0, 20);
    let sys = CycleCurveSystem::new(CycleCurveKind::FoldCycle, BautinWithPair, &[-m2 * m2 / 4.0, m2], 0, 1, nint, 4).unwrap();
    assert_eq!(sys.test_function_count(), 3, "LPPD, LPNS and the cusp of cycles");
    let (orbit2, period, v2, h) = exact_fold(b, m2, nint);
    let nodes = nint * 4 + 1;
    let (mut orbit, mut v) = (vec![0.0; 6 * nodes], vec![0.0; 6 * nodes]);
    for k in 0..nodes {
        orbit[6 * k..6 * k + 2].copy_from_slice(&orbit2[2 * k..2 * k + 2]);
        v[6 * k..6 * k + 2].copy_from_slice(&v2[2 * k..2 * k + 2]);
    }
    let x0 = sys.pack(&orbit, period, &v, h, -m2 * m2 / 4.0, m2);
    // m1 falls as m2 rises: direction -1 in m1 heads towards m2 = 1.5.
    let opts = ContinuationOptions { parameter_min: -2.25, parameter_max: -0.0625, initial_step: 0.05, max_step: 0.1, max_points: 40, ..ContinuationOptions::default() };
    let (mut found, declined) = (Vec::new(), std::rc::Rc::new(std::cell::RefCell::new(Vec::new())));
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&sys, opts.clone());
        let sink = std::rc::Rc::clone(&declined);
        engine.on_declined(move |d| sink.borrow_mut().push((d.kind, d.detail.clone())));
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        found.extend(engine.into_branch().bifurcations.into_iter().map(|i| (i.kind, i.point.lambda[0], i.point.lambda[1], i.detail)));
    }
    let declined = declined.borrow();
    assert!(
        declined.iter().any(|(k, d)| *k == BifurcationKind::FoldNeimarkSacker && d.contains("real pair")),
        "the real pair's product passing through 1 is declined: {declined:?}"
    );
    assert_eq!(found.len(), 1, "one codimension-2 point on the curve: {found:?}");
    let (kind, m1, m2, detail) = &found[0];
    assert_eq!(*kind, BifurcationKind::FoldNeimarkSacker, "{detail}");
    assert!((m2 - 1.5).abs() < 1e-6 && (m1 + 0.5625).abs() < 1e-6, "at (m1, m2) = (-0.5625, 1.5) exactly: ({m1:.10}, {m2:.10})");
}

// ---- Normal-form coefficients (step 5) ----

/// Delphi's coefficient a at the exact Bautin fold on `nint` intervals of `m`
/// points, with v = dx/dr pointing outwards.
fn bautin_fold_coefficient(b: f64, m2: f64, nint: usize, m: usize) -> f64 {
    let sys = CycleCurveSystem::new(CycleCurveKind::FoldCycle, BautinPlane { b }, &[-m2 * m2 / 4.0, m2], 0, 1, nint, m).unwrap();
    let r = (m2 / 2.0).sqrt();
    let nodes = nint * m + 1;
    let (mut orbit, mut v) = (vec![0.0; 2 * nodes], vec![0.0; 2 * nodes]);
    for k in 0..nodes {
        let t = sys.orbit().node_time(k);
        let (c, s) = ((2.0 * PI * t).cos(), (2.0 * PI * t).sin());
        orbit[2 * k] = r * c;
        orbit[2 * k + 1] = r * s;
        v[2 * k] = c;
        v[2 * k + 1] = s;
    }
    let x = sys.pack(&orbit, 2.0 * PI / (OMEGA + b * r * r), &v, 0.0, -m2 * m2 / 4.0, m2);
    sys.fold_cycle_coefficient(&x).unwrap().value
}

#[test]
fn the_fold_of_cycles_coefficient_in_closed_form() {
    // Delphi's suite. In polar form r' = R(r) = m1 r + m2 r^3 - r^5; at the
    // fold r0 = sqrt(m2/2), (1/2) R''(r0) = -sqrt(2) m2^(3/2), and the orbit
    // residual is x' - T f, so a carries -T: a = sqrt(2) T m2^(3/2), T =
    // 2 pi / omega. (h = 0 here: the period does not change along the family,
    // so Kuznetsov's b = -a/h is not defined and a is the quantity tested.)
    let predicted = 2f64.sqrt() * 2.0 * PI / OMEGA;
    let a20 = bautin_fold_coefficient(0.0, 1.0, 20, 4);
    assert!((a20 / predicted - 1.0).abs() < 1e-6, "at m2 = 1, a = {a20:.10} against sqrt(2) T = {predicted:.10}");
    // MESH INDEPENDENCE, the load-bearing check: pairing the left null
    // vector (residual rows, quadrature weights) with node values made
    // Delphi's first version proportional to NInt^2.
    for (nint, m, tol) in [(10, 4, 1e-5), (40, 4, 1e-6), (20, 5, 1e-5)] {
        let a = bautin_fold_coefficient(0.0, 1.0, nint, m);
        assert!((a / a20 - 1.0).abs() < tol, "and on {nint} intervals of {m} points it is {a:.10}");
    }
    // The exponent, which is what makes it a cusp detector (a coefficient
    // proportional to m2 would also vanish at the Bautin point).
    let worst = (1..=4)
        .map(|k| {
            let m2 = 1.0 / k as f64;
            (bautin_fold_coefficient(0.0, m2, 20, 4) / (predicted * m2.powf(1.5)) - 1.0).abs()
        })
        .fold(0.0, f64::max);
    assert!(worst < 1e-5, "it follows sqrt(2) T m2^(3/2) over m2 in [1/4, 1] to {worst:.3e}");
}

/// Delphi's `TCuspCycles`: r' = r [-(r^2 - 1)^3 + al (r^2 - 1) + be],
/// theta' = omega. With s = r^2 - 1 the cycles are g(s) = -s^3 + al s + be =
/// 0, the folds g' = 0 (al = 3 s^2, be = -2 s^3, so the LPC curve is exactly
/// 4 al^3 = 27 be^2) and the cusp g'' = 0 too: s = 0, al = be = 0, on the
/// orbit of radius exactly 1. The fold coefficient goes like g''(s) = -6s,
/// changing sign through the cusp. (The Bautin form cannot test this: its
/// coefficient vanishes only where the cycle does.) Parameters [al, be].
struct CuspCycles;

impl BifurcationProblem for CuspCycles {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let ss = u[0] * u[0] + u[1] * u[1] - 1.0;
        let g = -ss * ss * ss + l[0] * ss + l[1];
        r[0] = g * u[0] - OMEGA * u[1];
        r[1] = OMEGA * u[0] + g * u[1];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let ss = u[0] * u[0] + u[1] * u[1] - 1.0;
        let g = -ss * ss * ss + l[0] * ss + l[1];
        let dg = -3.0 * ss * ss + l[0];
        *j = Matrix::from_row_major(
            2,
            2,
            &[g + 2.0 * dg * u[0] * u[0], 2.0 * dg * u[0] * u[1] - OMEGA, OMEGA + 2.0 * dg * u[0] * u[1], g + 2.0 * dg * u[1] * u[1]],
        );
    }
}

#[test]
fn a_cusp_of_cycles_on_a_fold_of_cycles_curve() {
    // The first (bounded) parameter is be, the second al, as in Delphi.
    let sys = CycleCurveSystem::new(CycleCurveKind::FoldCycle, CuspCycles, &[0.0, 0.0], 1, 0, 20, 4).unwrap();
    assert_eq!(sys.test_function_count(), 3, "two multiplier collisions and the cusp");
    // Start away from the cusp, at s = -0.3, and head towards it.
    let s0: f64 = -0.3;
    let r = (1.0 + s0).sqrt();
    let nodes = sys.orbit().node_count();
    let (mut orbit, mut v) = (vec![0.0; 2 * nodes], vec![0.0; 2 * nodes]);
    for k in 0..nodes {
        let t = sys.orbit().node_time(k);
        let (c, s) = ((2.0 * PI * t).cos(), (2.0 * PI * t).sin());
        orbit[2 * k] = r * c;
        orbit[2 * k + 1] = r * s;
        v[2 * k] = c;
        v[2 * k + 1] = s;
    }
    let x0 = sys.pack(&orbit, 2.0 * PI / OMEGA, &v, 0.0, -2.0 * s0.powi(3), 3.0 * s0 * s0);
    assert!(sys.fold_cycle_coefficient(&x0).is_ok(), "the coefficient is computable at s = -0.3");
    // Fewer, longer steps: the coefficient costs an SVD and a pass of second
    // derivatives at every point and bisection trial.
    let opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, initial_step: 0.04, max_step: 0.08, max_points: 61, ..ContinuationOptions::default() };
    let mut engine = ContinuationEngine::new(&sys, opts);
    engine.initialise(&x0, -1).unwrap();
    engine.run();
    let branch = engine.into_branch();
    // al = lambda[0], be = lambda[1].
    let worst = branch.points.iter().map(|p| (4.0 * p.lambda[0].powi(3) - 27.0 * p.lambda[1].powi(2)).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-7, "{} points, every one on 4 al^3 = 27 be^2 to {worst:.3e}", branch.points.len());
    let kinds: Vec<_> = branch.bifurcations.iter().map(|b| (b.kind, b.point.lambda[1], b.point.lambda[0])).collect();
    let cusp = branch.bifurcations.iter().find(|b| b.kind == BifurcationKind::CuspCycle).unwrap_or_else(|| panic!("a cusp of cycles is detected: {kinds:?}"));
    assert_eq!(kinds.len(), 1, "and nothing else: {kinds:?}");
    let p = &cusp.point;
    assert!(p.lambda[1].abs() < 1e-6, "at be = {:.3e} (exactly 0)", p.lambda[1]);
    assert!(p.lambda[0].abs() < 1e-4, "and al = {:.3e}", p.lambda[0]);
    let radius = 0.5 * (p.u_max[0] - p.u_min[0]);
    assert!((radius - 1.0).abs() < 1e-4, "on an orbit of radius {radius:.8}: an ISOLATED cusp, not the Bautin point where the cycle vanishes too");
    assert!(cusp.normal_form.get("a").is_some(), "the coefficient is reported with it");
    assert_eq!(cusp.classification, pkt_bif::types::Classification::Degenerate);
}

// ---- The library entry point (step 7) ----

#[test]
fn a_cycle_curve_run_from_a_hopf_point() {
    // CycleCurveRun's whole route on a closed form: the twisted Bautin form's
    // equilibrium branch in m1 (the origin, m2 = 1) has a SUBCRITICAL Hopf
    // point at m1 = 0, so its cycle branch grows back into m1 < 0 and turns at
    // the fold of cycles m1 = -m2^2/4; that fold, followed in (m1, m2), is the
    // curve m1 = -m2^2/4 with r^2 = m2/2 everywhere.
    use pkt_bif::run::{CycleCurveRun, CycleRun, CycleSeed};
    let problem = BautinPlane { b: 0.4 };
    let cycles = CycleRun {
        problem: &problem,
        model_name: "bautin".into(),
        model_source: "test".into(),
        lambda0: vec![0.3, 1.0],
        active: 0,
        u0: vec![0.0, 0.0],
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: 20,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, ..ContinuationOptions::default() },
        cycle_max_points: Some(200),
    };
    let options = ContinuationOptions { parameter_min: -2.25, parameter_max: -0.0625, initial_step: 0.05, max_step: 0.2, max_points: 25, ..ContinuationOptions::default() };
    let run = CycleCurveRun { cycles, second: 1, kind: CycleCurveKind::FoldCycle, direction: 0, options };
    let seed = run.find_seed().expect("a fold of cycles on the branch");
    assert_eq!(seed.kind, BifurcationKind::FoldCycle);
    assert!((seed.point.lambda[0] + 0.25).abs() < 1e-6, "the fold is located at m1 = -1/4 ({})", seed.point.lambda[0]);
    let result = run.run_from(&seed).unwrap();
    assert_eq!(result.branches.len(), 2, "both directions");
    assert_eq!(result.meta.active_parameter_indices, vec![0, 1], "two active parameters, the first bounded");
    assert_eq!(result.meta.active_parameter_names, vec!["p0".to_owned(), "p1".to_owned()]);
    for b in &result.branches {
        assert!(b.points.len() > 10, "{} points", b.points.len());
        let (wm1, wr, wt) = worst_against_closed_form(0.4, b);
        assert!(wm1 < 1e-8 && wr < 1e-7 && wt < 1e-6, "on the closed form (m1 {wm1:.3e}, r {wr:.3e}, T {wt:.3e})");
        assert_eq!(b.state_names, vec!["u0".to_owned(), "u1".to_owned()]);
    }
    let (m2_lo, m2_hi) = result.branches.iter().flat_map(|b| b.points.iter()).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p.lambda[1]), hi.max(p.lambda[1])));
    assert!(m2_lo < 0.9 && m2_hi > 1.1, "the two directions run both ways in m2 ({m2_lo:.3}, {m2_hi:.3})");
    // No period doubling on this branch: said so, not a panic or a curve.
    let pd = CycleCurveRun { kind: CycleCurveKind::PeriodDoubling, ..run };
    let err = pd.find_seed().unwrap_err();
    assert!(err.detail.contains("no PeriodDoubling was found on the cycle branch"), "{}", err.detail);
}

/// A Neimark-Sacker with a known coefficient, quadratic path included. In
/// polar form for the cycle: r' = r (1 - r^2) + p |z|^2 r, phase' = 1 (the
/// unit circle, period 2 pi), and transversally z = u + i v:
/// z' = (a + i W) z - kappa |z|^2 z + q (r^2 - 1) z. At a = 0 the pair is on
/// the circle at theta = 2 pi W. On the centre manifold r - 1 is slaved,
/// r - 1 ~ (p/2)|z|^2, so the effective cubic term is (-kappa + q p)|z|^2 z
/// and, with the eigenfunction normalised as Kuznetsov's (int_0^T |v|^2 = 1,
/// so |z|^2 = 2 |xi|^2 / T), d = 2 (q p - kappa) / T, real. q = 0 leaves
/// only the C term (Delphi's decoupled case); q, p nonzero exercise h11, a
/// and B(h11, w) too. Parameters [a, W]; p, q, kappa fixed.
#[derive(Clone, Copy)]
struct NsCoupled {
    p: f64,
    q: f64,
    kappa: f64,
    /// Radial forcing by Re(z^2) = u^2 - v^2, and a transverse term
    /// s (r^2 - 1) conj(z): together they make B(w, w) nonzero, so h20 and
    /// B(h20, conj w) contribute (see `ns_coupled_exact`).
    p2: f64,
    s: f64,
    /// kappa grows with W at this rate (kappa + kappa_w W), to put a
    /// Chenciner point on the curve at an exact place.
    kappa_w: f64,
    /// The cycle's phase speed 1 + e |z|^2: makes Kuznetsov's a = 2e/T
    /// nonzero without changing d (the transverse dynamics are untouched),
    /// so the terms -a <u, f_x w> and i a theta / T must cancel exactly.
    e: f64,
}

impl NsCoupled {
    fn new(p: f64, q: f64, kappa: f64, p2: f64, s: f64) -> Self {
        Self { p, q, kappa, p2, s, kappa_w: 0.0, e: 0.0 }
    }
}

/// The exact d of `NsCoupled` at rotation rate w (T = 2 pi): on the centre
/// manifold r - 1 is slaved, r - 1 ~ (p/2)|z|^2 + Re(p2 z^2 / (2 + 2 i w))
/// (z turns at rate w), so the resonant cubic coefficient is
/// c3 = -kappa + q p + s p2 / (2 (1 + i w)), and with Kuznetsov's
/// normalisation (|z|^2 = 2 |xi|^2 / T) d = 2 c3 / T = c3 / pi.
fn ns_coupled_exact(c: &NsCoupled, w: f64) -> (f64, f64) {
    let den = 2.0 * (1.0 + w * w);
    let kappa = c.kappa + c.kappa_w * w;
    ((-kappa + c.q * c.p + c.s * c.p2 / den) / PI, (-c.s * c.p2 * w / den) / PI)
}

impl BifurcationProblem for NsCoupled {
    fn state_dim(&self) -> usize {
        4
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, s: &[f64], l: &[f64], r: &mut [f64]) {
        let (x, y, u, v) = (s[0], s[1], s[2], s[3]);
        let (r2, z2) = (x * x + y * y, u * u + v * v);
        let g = self.q * (r2 - 1.0) - (self.kappa + self.kappa_w * l[1]) * z2;
        let forcing = self.p * z2 + self.p2 * (u * u - v * v);
        let sz = self.s * (r2 - 1.0);
        let speed = 1.0 + self.e * z2;
        r[0] = x * (1.0 - r2) - speed * y + forcing * x;
        r[1] = y * (1.0 - r2) + speed * x + forcing * y;
        r[2] = l[0] * u - l[1] * v + (g + sz) * u;
        r[3] = l[1] * u + l[0] * v + (g - sz) * v;
    }
    fn jacobian(&self, s: &[f64], l: &[f64], j: &mut Matrix) {
        let (x, y, u, v) = (s[0], s[1], s[2], s[3]);
        let (r2, z2) = (x * x + y * y, u * u + v * v);
        let (p, q, k, p2, sc) = (self.p, self.q, self.kappa + self.kappa_w * l[1], self.p2, self.s);
        let g = q * (r2 - 1.0) - k * z2;
        let forcing = p * z2 + p2 * (u * u - v * v);
        let sz = sc * (r2 - 1.0);
        let (fu, fv) = (2.0 * (p + p2) * u, 2.0 * (p - p2) * v);
        let (e, speed) = (self.e, 1.0 + self.e * z2);
        *j = Matrix::from_row_major(
            4,
            4,
            &[
                1.0 - r2 - 2.0 * x * x + forcing,
                -2.0 * x * y - speed,
                fu * x - 2.0 * e * u * y,
                fv * x - 2.0 * e * v * y,
                -2.0 * x * y + speed,
                1.0 - r2 - 2.0 * y * y + forcing,
                fu * y + 2.0 * e * u * x,
                fv * y + 2.0 * e * v * x,
                2.0 * (q + sc) * x * u,
                2.0 * (q + sc) * y * u,
                l[0] + g + sz - 2.0 * k * u * u,
                -l[1] - 2.0 * k * u * v,
                2.0 * (q - sc) * x * v,
                2.0 * (q - sc) * y * v,
                l[1] - 2.0 * k * u * v,
                l[0] + g - sz - 2.0 * k * v * v,
            ],
        );
    }
}

fn ns_coupled_coefficient(problem: NsCoupled, w: f64, nint: usize) -> pkt_bif::complex::Complex {
    let sys = CycleCurveSystem::new(CycleCurveKind::NeimarkSacker, problem, &[0.0, w], 0, 1, nint, 4).unwrap();
    let nodes = nint * 4 + 1;
    let theta = 2.0 * PI * w;
    let (mut orbit, mut vre, mut vim) = (vec![0.0; 4 * nodes], vec![0.0; 4 * nodes], vec![0.0; 4 * nodes]);
    for k in 0..nodes {
        let t = sys.orbit().node_time(k);
        let phi = theta * t;
        orbit[4 * k] = (2.0 * PI * t).cos();
        orbit[4 * k + 1] = (2.0 * PI * t).sin();
        vre[4 * k + 2] = phi.cos();
        vre[4 * k + 3] = phi.sin();
        vim[4 * k + 2] = phi.sin();
        vim[4 * k + 3] = -phi.cos();
    }
    let x = sys.pack_complex(&orbit, 2.0 * PI, &vre, &vim, theta, (0.0, w));
    let parts = sys.parts(&x);
    pkt_bif::cycle_codim2::neimark_sacker_coefficient(&sys.orbit(), &parts.orbit, &parts.v, &parts.v_im, parts.theta).unwrap().0
}

#[test]
fn the_neimark_sacker_coefficient_in_closed_form() {
    // Kuznetsov's d (step 8) against a coefficient known exactly, every path
    // of the formula in turn: the cubic term alone (Delphi's decoupled case),
    // h11 and B(h11, w) through the radial coupling, and h20 and B(h20, conj
    // w) through the Re(z^2) forcing, which also makes d complex.
    let w = 0.3;
    for c in [
        NsCoupled::new(0.0, 0.0, 0.4, 0.0, 0.0),
        NsCoupled::new(0.7, 0.9, 0.4, 0.0, 0.0),
        NsCoupled::new(0.7, -0.9, 0.4, 0.0, 0.0),
        NsCoupled::new(0.0, 0.0, 0.4, 0.8, 0.6),
        NsCoupled::new(0.7, 0.9, 0.4, 0.8, 0.6),
        NsCoupled { e: 0.5, ..NsCoupled::new(0.0, 0.0, 0.4, 0.0, 0.0) },
        NsCoupled { e: -0.7, ..NsCoupled::new(0.7, 0.9, 0.4, 0.8, 0.6) },
    ] {
        let d = ns_coupled_coefficient(c, w, 20);
        let (er, ei) = ns_coupled_exact(&c, w);
        assert!((d.re - er).abs() < 1e-8 && (d.im - ei).abs() < 1e-8, "p {} q {} p2 {} s {} e {}: d = ({:.12}, {:.12}) against the exact ({er:.12}, {ei:.12})", c.p, c.q, c.p2, c.s, c.e, d.re, d.im);
    }
    // A property of the orbit, not the mesh: the discretisation error falls
    // with the mesh (5e-8 at 10 intervals, 1e-9 at 20; a coefficient paired
    // wrongly would GROW with it, as Delphi's first fold coefficient did).
    let c = NsCoupled::new(0.7, 0.9, 0.4, 0.8, 0.6);
    let (er, ei) = ns_coupled_exact(&c, w);
    let err = |d: pkt_bif::complex::Complex| (d.re - er).abs().max((d.im - ei).abs());
    let (e10, e20) = (err(ns_coupled_coefficient(c, w, 10)), err(ns_coupled_coefficient(c, w, 20)));
    assert!(e10 < 1e-6 && e20 < e10 / 8.0, "the error falls with the mesh: {e10:.3e} at 10 intervals, {e20:.3e} at 20");
}

#[test]
fn a_neimark_sacker_coefficient_that_vanishes_identically_is_degenerate() {
    // Delphi's `TNSExact` has no cubic term and a decoupled transverse block:
    // every term of d is zero, so its sign is round-off, and as a test
    // function it reported CH all along the curve. Refused instead.
    let sys = ns_system(20);
    let x = exact_ns(&sys, 20, 0.3, 0.0, 1.0);
    let parts = sys.parts(&x);
    let err = pkt_bif::cycle_codim2::neimark_sacker_coefficient(&sys.orbit(), &parts.orbit, &parts.v, &parts.v_im, parts.theta).unwrap_err();
    assert!(err.contains("vanishes"), "{err}");
}

#[test]
fn a_chenciner_point_on_a_neimark_sacker_curve() {
    // kappa = W - 0.35: along the curve (a = 0, theta = 2 pi W) Re d =
    // -(W - 0.35)/pi, so the Neimark-Sacker turns from sub- to supercritical
    // at exactly W = 0.35 (with R3 at W = 1/3 on the way).
    let c = NsCoupled { kappa: -0.35, kappa_w: 1.0, ..NsCoupled::new(0.0, 0.0, 0.0, 0.0, 0.0) };
    let sys = CycleCurveSystem::new(CycleCurveKind::NeimarkSacker, c, &[0.0, 0.3], 0, 1, 10, 4).unwrap();
    let nodes = sys.orbit().node_count();
    let theta = 2.0 * PI * 0.3;
    let (mut orbit, mut vre, mut vim) = (vec![0.0; 4 * nodes], vec![0.0; 4 * nodes], vec![0.0; 4 * nodes]);
    for k in 0..nodes {
        let t = sys.orbit().node_time(k);
        orbit[4 * k] = (2.0 * PI * t).cos();
        orbit[4 * k + 1] = (2.0 * PI * t).sin();
        vre[4 * k + 2] = (theta * t).cos();
        vre[4 * k + 3] = (theta * t).sin();
        vim[4 * k + 2] = (theta * t).sin();
        vim[4 * k + 3] = -(theta * t).cos();
    }
    let x0 = sys.pack_complex(&orbit, 2.0 * PI, &vre, &vim, theta, (0.0, 0.3));
    let opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, initial_step: 0.02, max_step: 0.05, max_points: 20, ..ContinuationOptions::default() };
    let mut found = Vec::new();
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&sys, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        found.extend(engine.into_branch().bifurcations.into_iter().map(|b| (b.kind, b.point.lambda[1], b.normal_form.get("d"), b.classification)));
    }
    let ch: Vec<_> = found.iter().filter(|f| f.0 == BifurcationKind::Chenciner).collect();
    assert_eq!(ch.len(), 1, "one Chenciner point: {found:?}");
    assert!((ch[0].1 - 0.35).abs() < 1e-6, "at W = 0.35 exactly ({:.10})", ch[0].1);
    assert!(ch[0].2.is_some_and(|d| d.abs() < 1e-6), "with d near zero there: {:?}", ch[0].2);
    assert_eq!(ch[0].3, pkt_bif::types::Classification::Degenerate);
    assert!(found.iter().any(|f| f.0 == BifurcationKind::Resonance13 && (f.1 - 1.0 / 3.0).abs() < 1e-6), "and R3 at 1/3: {found:?}");
}

#[test]
fn no_chenciner_point_at_a_strong_resonance() {
    // Through theta = pi (W = 0.5, a 1:2 resonance) the h20 operator is
    // singular and Re d passes through a pole when B(w, w) is not zero (the
    // p2, s couplings): that sign change is R2's, not a Chenciner point.
    let c = NsCoupled::new(0.0, 0.0, 0.4, 0.8, 0.6);
    let sys = CycleCurveSystem::new(CycleCurveKind::NeimarkSacker, c, &[0.0, 0.45], 0, 1, 10, 4).unwrap();
    let nodes = sys.orbit().node_count();
    let theta = 2.0 * PI * 0.45;
    let (mut orbit, mut vre, mut vim) = (vec![0.0; 4 * nodes], vec![0.0; 4 * nodes], vec![0.0; 4 * nodes]);
    for k in 0..nodes {
        let t = sys.orbit().node_time(k);
        orbit[4 * k] = (2.0 * PI * t).cos();
        orbit[4 * k + 1] = (2.0 * PI * t).sin();
        vre[4 * k + 2] = (theta * t).cos();
        vre[4 * k + 3] = (theta * t).sin();
        vim[4 * k + 2] = (theta * t).sin();
        vim[4 * k + 3] = -(theta * t).cos();
    }
    let x0 = sys.pack_complex(&orbit, 2.0 * PI, &vre, &vim, theta, (0.0, 0.45));
    let opts = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, initial_step: 0.02, max_step: 0.1, max_points: 30, ..ContinuationOptions::default() };
    let mut found = Vec::new();
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&sys, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        engine.run();
        found.extend(engine.into_branch().bifurcations.into_iter().map(|b| (b.kind, b.point.lambda[1])));
    }
    assert!(found.iter().any(|f| f.0 == BifurcationKind::Resonance12 && (f.1 - 0.5).abs() < 1e-6), "R2 at W = 0.5: {found:?}");
    assert!(found.iter().all(|f| f.0 != BifurcationKind::Chenciner), "and no Chenciner point there: {found:?}");
}
