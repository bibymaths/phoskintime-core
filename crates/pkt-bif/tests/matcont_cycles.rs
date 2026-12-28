//! MatCont's own printed results for periodic orbits (manual, August 2019,
//! for MatCont 7.1; Govaerts, Kuznetsov, Meijer et al.,
//! https://webspace.science.uu.nl/~kouzn101/NBA/ManualMatcontAug2019.pdf):
//!
//! - section 7.7 "Adaptive control example", pages 60-62, and section 8.3.5,
//!   pages 80-81 (the same run printed again): the cycle branch from the Hopf
//!   point of
//!
//!       x' = y,  y' = z,  z' = -alpha z - beta y - x + x^2
//!
//!   in alpha at beta = 1;
//! - section 8.4.4 "the fast Morris-Lecar equations", pages 85-88: the
//!   equilibrium branch in y at z = 0.1, and the cycle branch from its first
//!   Hopf point (N = 30 intervals, m = 4 collocation points);
//! - section 8.5.4 "an autonomous electronic circuit" (`torBPC`), pages
//!   92-97: the Hopf point and the cycle branch from it, which carries a
//!   fold of cycles, a Neimark-Sacker and a period doubling (M7 step 0).
//!
//! Independent targets: another tool, its own collocation and mesh. The
//! manual prints seven significant figures for cycle bifurcations.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::{CycleRun, CycleSeed, EquilibriumRun, RunResult};
use pkt_bif::types::{BifurcationInfo, BifurcationKind};

/// MatCont's `adaptx`. Parameters [alpha, beta].
#[derive(Clone, Copy)]
struct AdaptiveControl;

impl BifurcationProblem for AdaptiveControl {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        r[0] = u[1];
        r[1] = u[2];
        r[2] = -p[0] * u[2] - p[1] * u[1] - u[0] + u[0] * u[0];
    }
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(3, 3, &[0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0 + 2.0 * u[0], -p[1], -p[0]]);
    }
    fn state_name(&self, i: usize) -> String {
        ["x", "y", "z"][i].to_owned()
    }
    fn parameter_name(&self, k: usize) -> String {
        ["alpha", "beta"][k].to_owned()
    }
}

/// MatCont's `MLfast`. States [v, w], parameters [y, z].
#[derive(Clone, Copy)]
struct MorrisLecarFast;

impl BifurcationProblem for MorrisLecarFast {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        let (v, w, y, z) = (u[0], u[1], p[0], p[1]);
        let m_inf = (1.0 + ((v + 0.01) / 0.15).tanh()) / 2.0;
        let w_inf = (1.0 + ((v - z) / 0.145).tanh()) / 2.0;
        let tau = ((v - 0.1) / 0.29).cosh();
        r[0] = y - 0.5 * (v + 0.5) - 2.0 * w * (v + 0.7) - m_inf * (v - 1.0);
        r[1] = 1.15 * (w_inf - w) * tau;
    }
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        let (v, w, z) = (u[0], u[1], p[1]);
        let tm = ((v + 0.01) / 0.15).tanh();
        let tw = ((v - z) / 0.145).tanh();
        let (m_inf, dm) = ((1.0 + tm) / 2.0, (1.0 - tm * tm) / (2.0 * 0.15));
        let (w_inf, dw) = ((1.0 + tw) / 2.0, (1.0 - tw * tw) / (2.0 * 0.145));
        let (tau, dtau) = (((v - 0.1) / 0.29).cosh(), ((v - 0.1) / 0.29).sinh() / 0.29);
        *j = Matrix::from_row_major(
            2,
            2,
            &[-0.5 - 2.0 * w - dm * (v - 1.0) - m_inf, -2.0 * (v + 0.7), 1.15 * (dw * tau + (w_inf - w) * dtau), -1.15 * tau],
        );
    }
    fn state_name(&self, i: usize) -> String {
        ["v", "w"][i].to_owned()
    }
    fn parameter_name(&self, k: usize) -> String {
        ["y", "z"][k].to_owned()
    }
}


fn found(result: &RunResult) -> Vec<&BifurcationInfo> {
    result.branches.iter().flat_map(|b| b.bifurcations.iter()).collect()
}

/// The one bifurcation of `kind` nearest `at` in the active parameter.
fn nearest<'a>(result: &'a RunResult, kind: BifurcationKind, at: f64, active: usize, what: &str) -> &'a BifurcationInfo {
    found(result)
        .into_iter()
        .filter(|b| b.kind == kind)
        .min_by(|a, b| (a.point.lambda[active] - at).abs().total_cmp(&(b.point.lambda[active] - at).abs()))
        .unwrap_or_else(|| panic!("{what}: no {kind:?} was found"))
}

/// Agreement to MatCont's last printed digit: `tol` absolute.
fn printed(got: f64, matcont: f64, tol: f64, what: &str) {
    assert!((got - matcont).abs() <= tol, "{what}: {got:.10} against MatCont's {matcont} (tolerance {tol:e})");
}

fn relative(got: f64, matcont: f64, tol: f64, what: &str) {
    assert!(((got - matcont) / matcont).abs() <= tol, "{what}: {got:.8e} against MatCont's {matcont:e} (relative tolerance {tol:e})");
}

fn adaptive_control(seed: CycleSeed) -> CycleRun<'static> {
    // MatCont starts the equilibrium at the origin, alpha = -10, beta = 1.
    CycleRun {
        problem: &AdaptiveControl,
        model_name: "adaptx".into(),
        model_source: "MatCont manual 7.7".into(),
        lambda0: vec![-10.0, 1.0],
        active: 0,
        u0: vec![0.0, 0.0, 0.0],
        direction: 0,
        seed,
        intervals: 20,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: -12.0, parameter_max: 1.5, ..ContinuationOptions::default() },
        // MatCont's MaxNumPoints for this run.
        cycle_max_points: Some(200),
    }
}

#[test]
fn the_adaptive_control_cycles_match_matcont() {
    let run = adaptive_control(CycleSeed::Hopf);
    // The Hopf point the branch grows from (page 60): at the origin, alpha =
    // 1.000002 as printed (the exact value is 1), l1 = -0.3 (omega = 1, so
    // both normalisations agree).
    let equilibria = EquilibriumRun {
        problem: run.problem,
        model_name: run.model_name.clone(),
        model_source: run.model_source.clone(),
        lambda0: run.lambda0.clone(),
        active: 0,
        u0: run.u0.clone(),
        direction: 1,
        options: run.options.clone(),
    }
    .run()
    .unwrap();
    let hopf = nearest(&equilibria, BifurcationKind::Hopf, 1.0, 0, "adaptive control equilibria");
    printed(hopf.point.lambda[0], 1.0, 1e-6, "the Hopf point's alpha");
    relative(hopf.normal_form.get("l1MatCont").unwrap(), -0.3000001, 1e-5, "the first Lyapunov coefficient");

    // The cycle branch (pages 61 and 81): period doubling at alpha =
    // +-0.6303020, both with period 6.364071 (the system is reversible:
    // alpha -> -alpha with time reversed), and nothing else. MatCont also
    // prints a "Limit point cycle" and a "Branch Point cycle" at alpha = 1,
    // which the manual says "reduce to the Hopf point itself", and a
    // "Neimark-Sacker" at alpha = 1.9e-8 that "is, in reality, a Neutral
    // Saddle" (two real multipliers with product 1). Ours reports none of
    // those three.
    let cycles = run.run().unwrap();
    let kinds: Vec<_> = found(&cycles).iter().map(|b| (b.kind, b.point.lambda[0])).collect();
    assert_eq!(kinds.len(), 2, "two period doublings and nothing else: {kinds:?}");
    for at in [0.6303020, -0.6303020] {
        let pd = nearest(&cycles, BifurcationKind::PeriodDoubling, at, 0, "adaptive control cycles");
        printed(pd.point.lambda[0], at, 1e-7, "a period doubling's alpha");
        relative(pd.point.period, 6.364071, 1e-6, "its period");
        relative(pd.normal_form.get("period").unwrap(), 6.364071, 1e-6, "its period, as recorded");
    }
    // The neutral saddle is declined, and found where MatCont prints it.
    let ns: Vec<_> = cycles.declined.iter().filter(|d| d.kind == BifurcationKind::NeimarkSacker).collect();
    assert_eq!(ns.len(), 1, "the neutral saddle near alpha = 0 is declined: {:?}", cycles.declined);
    printed(ns[0].parameter, 1.895460e-8, 1e-7, "the neutral saddle's alpha");
    assert!(ns[0].detail.contains("real pair"), "declined as a real pair: {}", ns[0].detail);
    // Its period, MatCont's 6.433818, read off the branch either side of it.
    let b = &cycles.branches[0];
    let k = b.points.windows(2).position(|w| w[0].lambda[0] * w[1].lambda[0] <= 0.0).expect("the branch crosses alpha = 0");
    let (p, q) = (&b.points[k], &b.points[k + 1]);
    let f = p.lambda[0] / (p.lambda[0] - q.lambda[0]);
    relative(p.period + f * (q.period - p.period), 6.433818, 1e-5, "the period at alpha = 0");
}

#[test]
fn the_fast_morris_lecar_equilibria_match_matcont() {
    // Page 85, from MatCont's start (found by time integration), y going down.
    let equilibria = EquilibriumRun {
        problem: &MorrisLecarFast,
        model_name: "MLfast".into(),
        model_source: "MatCont manual 8.4.4".into(),
        lambda0: vec![0.11047, 0.1],
        active: 0,
        u0: vec![0.047222, 0.32564],
        direction: -1,
        options: ContinuationOptions { parameter_min: -0.1, parameter_max: 0.15, max_step: 0.01, ..ContinuationOptions::default() },
    }
    .run()
    .unwrap();
    let kinds: Vec<_> = found(&equilibria).iter().map(|b| (b.kind, b.point.lambda[0])).collect();
    assert_eq!(kinds.len(), 4, "H, LP, the neutral saddle and LP: {kinds:?}");
    // MatCont prints (v, w, y) to six decimals.
    let check = |kind, x: [f64; 3], what: &str| {
        let b = nearest(&equilibria, kind, x[2], 0, what);
        let got = [b.point.u[0], b.point.u[1], b.point.lambda[0]];
        for (c, (g, m)) in got.iter().zip(&x).enumerate() {
            printed(*g, *m, 2e-6, &format!("{what}, component {c}"));
        }
        b
    };
    let h = check(BifurcationKind::Hopf, [0.036756, 0.294770, 0.075658], "the Hopf point");
    // "First Lyapunov coefficient = 8.238955": subcritical (cycles born unstable).
    relative(h.normal_form.get("l1MatCont").unwrap(), 8.238955, 1e-4, "the first Lyapunov coefficient");
    // The folds; MatCont's a has the opposite sign (its null vector is
    // oriented the other way; see the catalytic oscillator in matcont.rs).
    let lp1 = check(BifurcationKind::Fold, [-0.033738, 0.136501, -0.020727], "the first fold");
    relative(lp1.normal_form.get("a").unwrap(), 10.36700, 1e-5, "the first fold's |a|");
    check(BifurcationKind::NeutralSaddle, [-0.119894, 0.045956, 0.033207], "the neutral saddle");
    let lp2 = check(BifurcationKind::Fold, [-0.244914, 0.008514, 0.083257], "the second fold");
    relative(lp2.normal_form.get("a").unwrap(), 2.697425, 1e-5, "the second fold's |a|");
}

#[test]
fn the_fast_morris_lecar_cycles_match_matcont() {
    // Pages 86-87: the cycle branch from that first Hopf point on N = 30
    // intervals with m = 4, to MatCont's MaxNumPoints of 50 and beyond: a
    // fold of cycles at y = 8.456948e-2 with period 4.222012, where the
    // unstable cycles gain stability; then the period grows towards a
    // homoclinic orbit.
    let run = CycleRun {
        problem: &MorrisLecarFast,
        model_name: "MLfast".into(),
        model_source: "MatCont manual 8.4.4".into(),
        lambda0: vec![0.11047, 0.1],
        active: 0,
        u0: vec![0.047222, 0.32564],
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: 30,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: -0.1, parameter_max: 0.15, ..ContinuationOptions::default() },
        cycle_max_points: Some(200),
    };
    let cycles = run.run().unwrap();
    let kinds: Vec<_> = found(&cycles).iter().map(|b| (b.kind, b.point.lambda[0])).collect();
    assert_eq!(kinds.len(), 1, "one fold of cycles and nothing else: {kinds:?}");
    let lpc = nearest(&cycles, BifurcationKind::FoldCycle, 0.08456948, 0, "fast Morris-Lecar cycles");
    // Half a unit in the last printed digit (8.456948e-02).
    printed(lpc.point.lambda[0], 0.08456948, 5e-9, "the fold of cycles' y");
    relative(lpc.point.period, 4.222012, 1e-6, "its period");
    // The branch's shape (page 87, Figure 21): it starts at the Hopf point
    // and the cycles, born unstable (l1 > 0), first exist for y > 0.075658;
    // the fold is the largest y on the branch; past it the period grows
    // without bound towards a homoclinic orbit (here near y = 0.0729, below
    // the Hopf point: the branch turns back across it).
    let b = &cycles.branches[0];
    printed(b.points[0].lambda[0], 0.075658, 2e-6, "the branch starts at the Hopf point");
    assert!(b.points[1].lambda[0] > b.points[0].lambda[0], "the cycles are born on the y > y_Hopf side");
    let top = b.points.iter().map(|p| p.lambda[0]).fold(f64::NEG_INFINITY, f64::max);
    let fold = lpc.point.lambda[0];
    assert!(top <= fold + 1e-12 && top > fold - 1e-4, "the fold is the branch's largest y: no point beyond {fold}, the nearest at {top}");
    assert!(b.points.windows(2).all(|w| w[1].period > w[0].period), "the period grows along the whole branch");
    let last = b.points.last().unwrap();
    assert!(last.period > 4.0 * lpc.point.period && last.lambda[0] < 0.0735, "towards the homoclinic orbit (period {}, y = {})", last.period, last.lambda[0]);
}

/// MatCont's `torBPC` (manual section 8.5.4, equation (80) with z' = y +
/// epsilon): an autonomous electronic circuit. Parameters [beta, gamma, r,
/// a3, b3, nu, epsilon].
#[derive(Clone, Copy)]
struct ElectronicCircuit;

const NU: usize = 5;
const EPSILON: usize = 6;
const CIRCUIT_P0: [f64; 7] = [0.5, -0.6, 0.6, 0.32858, 0.93358, -0.9, 0.001];

impl BifurcationProblem for ElectronicCircuit {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        7
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        let (x, y, z) = (u[0], u[1], u[2]);
        let (beta, gamma, rr, a3, b3, nu, eps) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let d3 = b3 * (y - x).powi(3);
        r[0] = (-(beta + nu) * x + beta * y - a3 * x.powi(3) + d3) / rr;
        r[1] = beta * x - (beta + gamma) * y - z - d3;
        r[2] = y + eps;
    }
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        let (x, y) = (u[0], u[1]);
        let (beta, gamma, rr, a3, b3, nu) = (p[0], p[1], p[2], p[3], p[4], p[5]);
        let dd = 3.0 * b3 * (y - x).powi(2);
        *j = Matrix::from_row_major(
            3,
            3,
            &[(-(beta + nu) - 3.0 * a3 * x * x - dd) / rr, (beta + dd) / rr, 0.0, beta + dd, -(beta + gamma) - dd, -1.0, 0.0, 1.0, 0.0],
        );
    }
    fn state_name(&self, i: usize) -> String {
        ["x", "y", "z"][i].to_owned()
    }
    fn parameter_name(&self, k: usize) -> String {
        ["beta", "gamma", "r", "a3", "b3", "nu", "epsilon"][k].to_owned()
    }
}


#[test]
fn the_electronic_circuit_matches_matcont() {
    // Section 8.5.4, pages 92-97: the equilibrium branch in nu from MatCont's
    // start, then the cycle branch from its Hopf point on N = 25 intervals
    // with m = 4. MatCont prints this run twice (testtorBPC1, page 93, and
    // testtorBPC2, page 95), and its own printings differ in the last digits
    // (the NS at -5.957506e-1 and -5.957504e-1, the LPC's period 8.411855
    // and 8.411870); ours are checked against the first.
    let options = ContinuationOptions { parameter_min: -0.9, parameter_max: -0.5, ..ContinuationOptions::default() };
    let u0 = vec![0.00125, -0.001, 0.00052502];
    let equilibria = EquilibriumRun {
        problem: &ElectronicCircuit,
        model_name: "torBPC".into(),
        model_source: "MatCont manual 8.5.4".into(),
        lambda0: CIRCUIT_P0.to_vec(),
        active: NU,
        u0: u0.clone(),
        direction: 1,
        options: options.clone(),
    }
    .run()
    .unwrap();
    // "label = H, x = (0.005604 -0.001000 0.002702 -0.589286)",
    // "First Lyapunov coefficient = -4.548985e-001".
    let h = nearest(&equilibria, BifurcationKind::Hopf, -0.589286, NU, "the circuit's equilibria");
    for (c, (g, m)) in [h.point.u[0], h.point.u[1], h.point.u[2], h.point.lambda[NU]].iter().zip([0.005604, -0.001, 0.002702, -0.589286]).enumerate() {
        printed(*g, m, 1e-6, &format!("the Hopf point, component {c}"));
    }
    relative(h.normal_form.get("l1MatCont").unwrap(), -0.4548985, 1e-5, "the first Lyapunov coefficient");

    let cycles = CycleRun {
        problem: &ElectronicCircuit,
        model_name: "torBPC".into(),
        model_source: "MatCont manual 8.5.4".into(),
        lambda0: CIRCUIT_P0.to_vec(),
        active: NU,
        u0,
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: 25,
        coll_points: 4,
        options,
        cycle_max_points: Some(200),
    }
    .run()
    .unwrap();
    // MatCont's 50 points end just past the period doubling; ours run on to
    // nu ~ -0.76, where orbits on 25 intervals are poorly resolved and more
    // folds and period doublings follow that MatCont did not reach. The
    // printed part of the branch is nu > -0.65: there, exactly these three,
    // in this order along the branch.
    let b = &cycles.branches[0];
    let printed_part: Vec<_> = b.bifurcations.iter().filter(|i| i.point.lambda[NU] > -0.65).collect();
    let kinds: Vec<_> = printed_part.iter().map(|i| (i.kind, i.point.lambda[NU])).collect();
    assert_eq!(
        printed_part.iter().map(|i| i.kind).collect::<Vec<_>>(),
        vec![BifurcationKind::FoldCycle, BifurcationKind::NeimarkSacker, BifurcationKind::PeriodDoubling],
        "LPC, NS, PD along the branch: {kinds:?}"
    );
    // "Limit point cycle (period = 8.411855e+000, parameter = -5.844928e-001)"
    // "Neimark-Sacker (period = 8.861103e+000, parameter = -5.957506e-001)"
    // "Period Doubling (period = 9.256846e+000, parameter = -6.146817e-001)"
    for (info, (nu, period)) in printed_part.iter().zip([(-0.5844928, 8.411855), (-0.5957506, 8.861103), (-0.6146817, 9.256846)]) {
        let what = format!("the {:?}", info.kind);
        printed(info.point.lambda[NU], nu, 5e-8, &format!("{what}'s nu"));
        relative(info.point.period, period, 1e-6, &format!("{what}'s period"));
    }
    // Our first Neimark-Sacker on a model rather than a closed form: a
    // complex pair, and nothing declined near it.
    assert!(printed_part[1].detail.contains("complex pair"), "{}", printed_part[1].detail);
    assert!(
        cycles.declined.iter().all(|d| (d.parameter - (-0.5957506)).abs() > 1e-3),
        "nothing declined at the Neimark-Sacker: {:?}",
        cycles.declined
    );
}

/// Solve a curve's system with one more equation, x[index] = value, by
/// Newton from `guess`: the point where the curve crosses a parameter value
/// exactly (the engine stops past a bound, not on it).
fn pin_on_curve(sys: &dyn pkt_bif::continuation::DefiningSystem, guess: &[f64], index: usize, value: f64) -> Vec<f64> {
    let dim = sys.system_dim();
    let mut x = guess.to_vec();
    let (mut g, mut dg) = (vec![0.0; dim - 1], Matrix::zeros(dim - 1, dim));
    for _ in 0..30 {
        sys.residual(&x, &mut g);
        sys.jacobian(&x, &mut dg);
        let mut a = Matrix::zeros(dim, dim);
        let mut rhs = vec![0.0; dim];
        for i in 0..dim - 1 {
            for j in 0..dim {
                a[(i, j)] = dg[(i, j)];
            }
            rhs[i] = -g[i];
        }
        a[(dim - 1, index)] = 1.0;
        rhs[dim - 1] = value - x[index];
        let dx = pkt_bif::linalg::Lu::new(&a).unwrap().solve(&rhs).unwrap();
        x.iter_mut().zip(&dx).for_each(|(p, d)| *p += d);
        if dx.iter().fold(0.0f64, |m, d| m.max(d.abs())) < 1e-13 {
            return x;
        }
    }
    panic!("pinning the curve at x[{index}] = {value} did not converge");
}

#[test]
fn the_adaptive_control_period_doubling_curve_matches_matcont() {
    use pkt_bif::continuation::{ContinuationEngine, DefiningSystem};
    use pkt_bif::cycle_codim2::{CycleCurveKind, start_cycle_curve};
    use pkt_bif::types::StepResult;
    // Page 81: from the period doubling at alpha = 0.6303020 the PD curve in
    // (alpha, beta), on N = 20, m = 4, is a closed loop (Figure 19) crossing
    // alpha = 0 at two 1:2 resonances, printed as
    //   "Resonance 1:2 (period = 4.841835e+00, parameters = 5.317604e-09, 1.698711e+00)"
    //   "Resonance 1:2 (period = 9.058318e+00, parameters = -3.045539e-07, 6.782783e-01)"
    // Those are points ON the curve whatever detects them: both crossings
    // of alpha = 0 are checked here (the system is reversible, alpha -> -alpha
    // with time reversed, so the loop is symmetric and MatCont's alpha of 5e-9
    // and 3e-7 are 0 to its location accuracy).
    let cycles = adaptive_control(CycleSeed::Hopf).run().unwrap();
    let pd = nearest(&cycles, BifurcationKind::PeriodDoubling, 0.6303020, 0, "adaptive control cycles");
    let (curve, x0, sigma) = start_cycle_curve(CycleCurveKind::PeriodDoubling, AdaptiveControl, &pd.point, 0, 1, 4).unwrap();
    assert!(sigma < 1e-6, "a genuine period doubling ({sigma:.3e})");
    // Detection on: each crossing must also be REPORTED as a 1:2 resonance
    // (M7 step 4: a second multiplier joining the critical one at -1; this
    // system has three, so the remaining one is exactly -exp(-alpha T) and
    // crosses -1 at alpha = 0), and nothing else is.
    let opts = ContinuationOptions { parameter_min: -1.5, parameter_max: 1.5, max_points: 400, ..ContinuationOptions::default() };
    let mut crossings = Vec::new();
    let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&curve, opts.clone());
        let sink = std::rc::Rc::clone(&declined);
        engine.on_declined(move |d| sink.borrow_mut().push((d.kind, d.parameter, d.detail.clone())));
        engine.initialise(&x0, direction).unwrap();
        let mut prev = engine.current_x().to_vec();
        loop {
            if engine.step() != StepResult::Ok {
                panic!("direction {direction}: the curve ended before crossing alpha = 0 ({:?})", engine.branch().termination);
            }
            let now = engine.current_x().to_vec();
            let ip = curve.active_parameter_index();
            if prev[ip] * now[ip] <= 0.0 {
                let f = prev[ip] / (prev[ip] - now[ip]);
                let guess: Vec<f64> = prev.iter().zip(&now).map(|(a, b)| a + f * (b - a)).collect();
                let x = pin_on_curve(&curve, &guess, ip, 0.0);
                crossings.push((x[curve.index_q()], x[curve.index_t()]));
                let reported: Vec<_> = engine.branch().bifurcations.iter().map(|b| (b.kind, b.point.lambda[0], b.point.lambda[1])).collect();
                assert_eq!(reported.len(), 1, "direction {direction}: one codimension-2 point up to alpha = 0: {reported:?}");
                let (kind, alpha, beta) = reported[0];
                assert_eq!(kind, BifurcationKind::Resonance12, "direction {direction}: a 1:2 resonance");
                assert!(alpha.abs() < 1e-7 && (beta - x[curve.index_q()]).abs() < 1e-6, "direction {direction}: located at alpha = 0 ({alpha:.3e}), beta {beta:.8} (pinned {:.8})", x[curve.index_q()]);
                break;
            }
            prev = now;
        }
    }
    // At a 1:2 resonance the period doubling's critical multiplier becomes
    // double, the adjoint loses its overlap with the null vector, and the
    // coefficient c passes through a POLE (it has opposite signs on the two
    // sides of alpha = 0, as MatCont's do): that sign change is declined, not
    // reported as a generalised period doubling (M7 step 5).
    let declined = declined.borrow();
    assert!(
        declined.iter().any(|(k, alpha, d)| *k == BifurcationKind::GeneralisedFlip && alpha.abs() < 1e-3 && d.contains("pole")),
        "the coefficient's sign change at the resonance is declined as a pole: {declined:?}"
    );
    crossings.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (top, bottom) = (crossings[0], crossings[1]);
    printed(top.0, 1.698711, 1e-6, "the upper 1:2 resonance's beta");
    relative(top.1, 4.841835, 1e-6, "its period");
    printed(bottom.0, 0.6782783, 1e-7, "the lower 1:2 resonance's beta");
    relative(bottom.1, 9.058318, 1e-6, "its period");
}

#[test]
fn the_electronic_circuit_neimark_sacker_curve_matches_matcont() {
    use pkt_bif::continuation::ContinuationEngine;
    use pkt_bif::cycle_codim2::{CycleCurveKind, start_cycle_curve};
    use pkt_bif::types::StepResult;
    // Pages 93-95: the Neimark-Sacker on the cycle branch (epsilon = 0.001,
    // N = 25, m = 4) continued in (nu, epsilon) until epsilon = 0 (MatCont's
    // user function), which is the torus bifurcation of the UNPERTURBED
    // circuit, printed as
    //   "label = E0, x = ( ... 8.793572 -0.591612 -0.000006 0.822406 )"
    // (period, nu, epsilon, and kappa = cos theta). MatCont's E0 is at
    // epsilon = -6e-6, not 0 (it ran this curve with VarTolerance and
    // FunTolerance at 1e-4), and the curve is steep in epsilon there: from
    // -6e-6 to 0, kappa moves by 2.2e-3 and nu by 3.8e-5 (ours at epsilon = 0:
    // nu -0.5916502, period 8.7941516, kappa 0.8201775). So the comparison is
    // at MatCont's own epsilon.
    let options = ContinuationOptions { parameter_min: -0.9, parameter_max: -0.5, ..ContinuationOptions::default() };
    let cycles = CycleRun {
        problem: &ElectronicCircuit,
        model_name: "torBPC".into(),
        model_source: "MatCont manual 8.5.4".into(),
        lambda0: CIRCUIT_P0.to_vec(),
        active: NU,
        u0: vec![0.00125, -0.001, 0.00052502],
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: 25,
        coll_points: 4,
        options: options.clone(),
        cycle_max_points: Some(200),
    }
    .run()
    .unwrap();
    let ns = nearest(&cycles, BifurcationKind::NeimarkSacker, -0.5957506, NU, "the circuit's cycles");
    let (curve, x0, sigma) = start_cycle_curve(CycleCurveKind::NeimarkSacker, ElectronicCircuit, &ns.point, NU, EPSILON, 4).unwrap();
    assert!(sigma < 1e-6, "a genuine Neimark-Sacker ({sigma:.3e})");
    let opts = ContinuationOptions { parameter_min: -0.9, parameter_max: -0.5, max_points: 200, detect_bifurcations: false, ..ContinuationOptions::default() };
    let mut found = None;
    for direction in [1, -1] {
        let mut engine = ContinuationEngine::new(&curve, opts.clone());
        engine.initialise(&x0, direction).unwrap();
        let mut prev = engine.current_x().to_vec();
        let iq = curve.index_q();
        while engine.step() == StepResult::Ok {
            let now = engine.current_x().to_vec();
            let target = -0.000006;
            if (prev[iq] - target) * (now[iq] - target) <= 0.0 {
                let f = (prev[iq] - target) / (prev[iq] - now[iq]);
                let guess: Vec<f64> = prev.iter().zip(&now).map(|(a, b)| a + f * (b - a)).collect();
                found = Some(pin_on_curve(&curve, &guess, iq, -0.000006));
                break;
            }
            prev = now;
        }
        if found.is_some() {
            break;
        }
    }
    let x = found.expect("the Neimark-Sacker curve reaches epsilon = -6e-6");
    let parts = curve.parts(&x);
    let (nu, period, kappa) = (x[curve.index_p()], x[curve.index_t()], parts.theta.cos());
    // Measured: nu -0.5916122804, period 8.7935725, kappa 0.8224046.
    printed(nu, -0.591612, 1e-6, "E0's nu");
    relative(period, 8.793572, 1e-6, "E0's period");
    printed(kappa, 0.822406, 2e-6, "E0's kappa = cos theta");
}

// ---- Normal-form coefficients of cycle bifurcations (M7 step 5) ----

fn fast_morris_lecar_cycles(nint: usize) -> RunResult {
    CycleRun {
        problem: &MorrisLecarFast,
        model_name: "MLfast".into(),
        model_source: "MatCont manual 8.4.4".into(),
        lambda0: vec![0.11047, 0.1],
        active: 0,
        u0: vec![0.047222, 0.32564],
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: nint,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: -0.1, parameter_max: 0.15, ..ContinuationOptions::default() },
        cycle_max_points: Some(60),
    }
    .run()
    .unwrap()
}

fn circuit_cycles() -> RunResult {
    CycleRun {
        problem: &ElectronicCircuit,
        model_name: "torBPC".into(),
        model_source: "MatCont manual 8.5.4".into(),
        lambda0: CIRCUIT_P0.to_vec(),
        active: NU,
        u0: vec![0.00125, -0.001, 0.00052502],
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: 25,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: -0.9, parameter_max: -0.5, ..ContinuationOptions::default() },
        cycle_max_points: Some(120),
    }
    .run()
    .unwrap()
}

#[test]
fn the_fold_of_cycles_coefficient_matches_matcont() {
    // MatCont prints b, Kuznetsov's coefficient (d xi/dt = b xi^2, the
    // generalised eigenfunction v' - f_x v = f), at the folds of cycles it
    // locates: -2.334578e-1 on the fast Morris-Lecar (page 87) and 1.788080e-1
    // on the electronic circuit (page 93; 1.788366e-1 in the reprint on page
    // 95, MatCont's own spread). Ours is b = -a/h from the extended system's
    // null vector, recorded on the fold located on the cycle branch.
    let ml = fast_morris_lecar_cycles(30);
    let lpc = nearest(&ml, BifurcationKind::FoldCycle, 0.08456948, 0, "fast Morris-Lecar");
    relative(lpc.normal_form.get("b").expect("b is recorded"), -0.2334578, 1e-5, "the fast Morris-Lecar's b");
    let circuit = circuit_cycles();
    let lpc = nearest(&circuit, BifurcationKind::FoldCycle, -0.5844928, NU, "the circuit");
    relative(lpc.normal_form.get("b").expect("b is recorded"), 0.1788080, 1e-5, "the circuit's b");
    // A property of the orbit, not the mesh (Delphi's first version was
    // proportional to NInt^2): twice the intervals, the same b.
    let fine = fast_morris_lecar_cycles(60);
    let b60 = nearest(&fine, BifurcationKind::FoldCycle, 0.08456948, 0, "fast Morris-Lecar, 60").normal_form.get("b").unwrap();
    let b30 = nearest(&ml, BifurcationKind::FoldCycle, 0.08456948, 0, "fast Morris-Lecar").normal_form.get("b").unwrap();
    relative(b60, b30, 1e-6, "b on 60 intervals against 30");
}

/// Our period-doubling coefficient (s in [0, 1], int_0^1 |v|^2 = 1) against
/// the doubled orbit itself: at alpha0 + dalpha with dalpha = -eps^2 c /
/// (d sigma/d alpha), sigma = ln(-mu) of the critical multiplier along the
/// branch, the period-2 orbit's antiperiodic part has amplitude eps (1 +
/// O(eps^2)). Returns c and measured/predicted amplitude at each eps.
fn doubled_orbit_ratios<P: BifurcationProblem + Copy>(problem: P, pd: &pkt_bif::types::CurvePoint, active: usize, other: usize, epsilons: &[f64]) -> (f64, Vec<f64>) {
    use pkt_bif::collocation::{PeriodicOrbitSystem, floquet_multipliers};
    use pkt_bif::cycle_codim2::{CycleCurveKind, start_cycle_curve};
    use pkt_bif::newton::{NewtonOptions, NewtonSolver};
    let (curve, x0, _) = start_cycle_curve(CycleCurveKind::PeriodDoubling, problem, pd, active, other, 4).unwrap();
    let c = curve.period_doubling_coefficient(&x0).unwrap().value;
    let parts = curve.parts(&x0);
    let (inner, v) = (parts.orbit.clone(), parts.v.clone());
    let n = problem.state_dim();
    let t0 = inner[inner.len() - 1];
    let a0 = pd.lambda[active];
    let lam = |alpha: f64| {
        let mut l = pd.lambda.clone();
        l[active] = alpha;
        l
    };
    let sigma_at = |alpha: f64| {
        let mut orbit = PeriodicOrbitSystem::new(problem, &lam(alpha), curve.orbit().intervals(), 4).unwrap();
        orbit.adopt_mesh(curve.orbit().mesh());
        orbit.set_reference(&inner);
        let mut x = inner.clone();
        NewtonSolver::new(NewtonOptions::default()).solve(&orbit, &mut x).unwrap();
        let (mult, _) = floquet_multipliers(&orbit, &x).unwrap();
        let mu = mult.iter().min_by(|a, b| ((a.re + 1.0).abs() + a.im.abs()).total_cmp(&((b.re + 1.0).abs() + b.im.abs()))).unwrap();
        (-mu.re).ln()
    };
    let delta = 1e-5;
    let dsigma = (sigma_at(a0 + delta) - sigma_at(a0 - delta)) / (2.0 * delta);
    let mut vx = v.clone();
    vx.push(t0);
    // The doubled orbit's guess: x then x again, with eps v then -eps v.
    let tilde = |s: f64| -> (Vec<f64>, Vec<f64>) {
        let sig = 2.0 * s;
        if sig <= 1.0 {
            (curve.orbit().evaluate_at(&inner, sig), curve.orbit().evaluate_at(&vx, sig))
        } else {
            let vv: Vec<f64> = curve.orbit().evaluate_at(&vx, sig - 1.0).iter().map(|z| -z).collect();
            (curve.orbit().evaluate_at(&inner, sig - 1.0), vv)
        }
    };
    let mut ratios = Vec::new();
    for &eps in epsilons {
        let dalpha = -eps * eps * c / dsigma;
        let mut dbl = PeriodicOrbitSystem::new(problem, &lam(a0 + dalpha), 2 * curve.orbit().intervals(), 4).unwrap();
        let nodes2 = dbl.node_count();
        let mut y = vec![0.0; n * nodes2 + 1];
        for k in 0..nodes2 {
            let (xv, vv) = tilde(dbl.node_time(k));
            for i in 0..n {
                y[k * n + i] = xv[i] + eps * vv[i];
            }
        }
        y[n * nodes2] = 2.0 * t0;
        dbl.set_reference(&y);
        NewtonSolver::new(NewtonOptions::default()).solve(&dbl, &mut y).unwrap();
        // The antiperiodic part (y(s) - y(s + 1/2))/2 projected on v~(2s),
        // over s in [0, 1/2] (where int |v~(2s)|^2 ds = 1/2).
        let (mut num, m) = (0.0, 800);
        for q in 0..m {
            let s = (q as f64 + 0.5) / m as f64 * 0.5;
            let (ya, yb) = (dbl.evaluate_at(&y, s), dbl.evaluate_at(&y, s + 0.5));
            let (_, vv) = tilde(s);
            for i in 0..n {
                num += 0.5 * (ya[i] - yb[i]) * vv[i] * (0.5 / m as f64);
            }
        }
        ratios.push(num / (0.5 * eps));
    }
    (c, ratios)
}

#[test]
fn the_period_doubling_coefficient_predicts_the_doubled_orbit() {
    // The coefficient is tested against what it PREDICTS, not against
    // another program's number: the amplitude of the period-2 orbit at a
    // parameter offset. MatCont's printed values (adaptive control
    // -4.267675e-2 and +4.268472e-2, the circuit -6.068982e-3) do not match
    // ours in Kuznetsov's convention (c / T^2: -0.30513 and -8.1471) by any
    // one factor (7.2 and 1342), so they are not used; this is.
    // The adaptive control is quadratic (C = 0); the circuit is cubic, so it
    // exercises the third-derivative term too.
    let cycles = adaptive_control(CycleSeed::Hopf).run().unwrap();
    let pd = nearest(&cycles, BifurcationKind::PeriodDoubling, 0.6303020, 0, "adaptive control").point.clone();
    let (c, ratios) = doubled_orbit_ratios(AdaptiveControl, &pd, 0, 1, &[0.04, 0.02, 0.01]);
    let errors: Vec<f64> = ratios.iter().map(|r| (r - 1.0).abs()).collect();
    assert!(errors[0] < 2e-3 && errors[2] < 2e-4, "the adaptive control's doubled orbit has the predicted amplitude ({ratios:?}, c = {c})");
    assert!(errors[1] < errors[0] / 3.0 && errors[2] < errors[1] / 3.0, "and the error falls like eps^2 ({errors:?})");
    let circuit = circuit_cycles();
    let pd = nearest(&circuit, BifurcationKind::PeriodDoubling, -0.6146817, NU, "the circuit").point.clone();
    let (c, ratios) = doubled_orbit_ratios(ElectronicCircuit, &pd, NU, EPSILON, &[0.004, 0.002]);
    assert!(ratios.iter().all(|r| (r - 1.0).abs() < 5e-4), "the circuit's doubled orbit has the predicted amplitude ({ratios:?}, c = {c})");
}

#[test]
fn the_period_doubling_coefficient_is_recorded_and_classified() {
    // On the cycle branch, in Kuznetsov's convention (c / T^2), with the
    // classification: the adaptive control's two period doublings are each
    // other's mirror image (alpha -> -alpha with time reversed), so c flips
    // sign between them, as MatCont's signs do; negative is supercritical.
    let cycles = adaptive_control(CycleSeed::Hopf).run().unwrap();
    let (plus, minus) = (
        nearest(&cycles, BifurcationKind::PeriodDoubling, 0.6303020, 0, "adaptive control"),
        nearest(&cycles, BifurcationKind::PeriodDoubling, -0.6303020, 0, "adaptive control"),
    );
    let (cp, cm) = (plus.normal_form.get("c").expect("c is recorded"), minus.normal_form.get("c").expect("c is recorded"));
    let t = plus.point.period;
    relative(cp, -12.358115 / (t * t), 1e-5, "c at alpha = 0.63, Kuznetsov's convention");
    relative(cm, -cp, 1e-4, "and the mirror image at -0.63");
    assert_eq!(plus.classification, pkt_bif::types::Classification::Supercritical);
    assert_eq!(minus.classification, pkt_bif::types::Classification::Subcritical);
    // A property of the orbit: 10, 20 and 40 intervals give the same c.
    let at = |nint: usize| {
        let mut run = adaptive_control(CycleSeed::Hopf);
        run.intervals = nint;
        let r = run.run().unwrap();
        nearest(&r, BifurcationKind::PeriodDoubling, 0.6303020, 0, "adaptive control").normal_form.get("c").unwrap()
    };
    let (c10, c40) = (at(10), at(40));
    relative(c10, cp, 1e-6, "c on 10 intervals against 20");
    relative(c40, cp, 1e-6, "c on 40 intervals against 20");
}

#[test]
fn the_neimark_sacker_coefficient_on_the_circuit() {
    // The circuit's Neimark-Sacker on its cycle branch carries Kuznetsov's d
    // (M7 step 8). MatCont prints "Normal form coefficient = 2.674115e-03"
    // for it (pages 93 and 95); ours is Re d = 0.2224755, 83 times larger,
    // with the same sign (subcritical). As for the period-doubling
    // coefficient, MatCont's printed value matches no convention we can
    // derive, and ours is checked instead against closed forms that
    // exercise every path of the formula (tests/cycle_codim2.rs), so this
    // is a REGRESSION value, plus mesh independence.
    let at = |nint: usize| {
        let r = CycleRun {
            problem: &ElectronicCircuit,
            model_name: "torBPC".into(),
            model_source: "MatCont manual 8.5.4".into(),
            lambda0: CIRCUIT_P0.to_vec(),
            active: NU,
            u0: vec![0.00125, -0.001, 0.00052502],
            direction: 0,
            seed: CycleSeed::Hopf,
            intervals: nint,
            coll_points: 4,
            options: ContinuationOptions { parameter_min: -0.9, parameter_max: -0.5, ..ContinuationOptions::default() },
            cycle_max_points: Some(120),
        }
        .run()
        .unwrap();
        let ns = nearest(&r, BifurcationKind::NeimarkSacker, -0.5957506, NU, "the circuit");
        (ns.normal_form.get("d").expect("d is recorded"), ns.normal_form.get("dImaginary").expect("and its imaginary part"), ns.classification)
    };
    let (d25, i25, class) = at(25);
    relative(d25, 0.2224755184, 1e-7, "Re d on 25 intervals (regression)");
    relative(i25, -0.8611267980, 1e-7, "Im d on 25 intervals (regression)");
    assert_eq!(class, pkt_bif::types::Classification::Subcritical, "Re d > 0: subcritical, as MatCont's sign says");
    let (d50, i50, _) = at(50);
    relative(d50, d25, 1e-7, "Re d on 50 intervals against 25");
    relative(i50, i25, 1e-7, "Im d on 50 intervals against 25");
}
