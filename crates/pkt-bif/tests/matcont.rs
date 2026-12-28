//! MatCont's own printed results for its catalytic oscillator (manual,
//! August 2019, for MatCont 7.1: section 8.1.5 "Example: a catalytic
//! oscillator", pages 70-72, and section 8.2.5, pages 75-77; Govaerts,
//! Kuznetsov, Meijer et al.,
//! https://webspace.science.uu.nl/~kouzn101/NBA/ManualMatcontAug2019.pdf).
//!
//! An independent target: another tool, another method (MatCont's Hopf curve
//! uses F_u^2 + k I with k = omega^2; ours the bialternate product). The
//! manual prints six decimals, so agreement is judged to the last printed
//! digit plus MatCont's own location accuracy.
//!
//!     x' = 2 q1 z^2 - 2 q5 x^2 - q3 x y
//!     y' = q2 z - q6 y - q3 x y            z = 1 - x - y - s
//!     s' = q4 z - k q4 s
//!
//! p = [2.5; 2.204678; 10; 0.0675; 1; 0.1; 0.4], parameters in that order
//! (q1, q2, q3, q4, q5, q6, k). The equilibrium run is in q2, starting from
//! (0.001137, 0.891483, 0.062345); the fold and Hopf curves in (q2, k).

use pkt_bif::codim2::FoldCurveSystem;
use pkt_bif::continuation::{ContinuationOptions, DefiningSystem};
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::{CurveKind, CurveRun, EquilibriumRun};
use pkt_bif::types::{BifurcationInfo, BifurcationKind, Branch};

struct CatalyticOscillator;

const Q2: usize = 1;
const K: usize = 6;
const P0: [f64; 7] = [2.5, 2.204678, 10.0, 0.0675, 1.0, 0.1, 0.4];
const U0: [f64; 3] = [0.001137, 0.891483, 0.062345];

impl BifurcationProblem for CatalyticOscillator {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        7
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        let (x, y, s) = (u[0], u[1], u[2]);
        let (q1, q2, q3, q4, q5, q6, k) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let z = 1.0 - x - y - s;
        r[0] = 2.0 * q1 * z * z - 2.0 * q5 * x * x - q3 * x * y;
        r[1] = q2 * z - q6 * y - q3 * x * y;
        r[2] = q4 * z - k * q4 * s;
    }
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        let (x, y, s) = (u[0], u[1], u[2]);
        let (q1, q2, q3, q4, q5, q6, k) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let z = 1.0 - x - y - s;
        // dz/dx = dz/dy = dz/ds = -1.
        let dz = -4.0 * q1 * z;
        *j = Matrix::from_row_major(
            3,
            3,
            &[dz - 4.0 * q5 * x - q3 * y, dz - q3 * x, dz, -q2 - q3 * y, -q2 - q6 - q3 * x, -q2, -q4, -q4, -q4 - k * q4],
        );
    }
    fn parameter_name(&self, k: usize) -> String {
        ["q1", "q2", "q3", "q4", "q5", "q6", "k"][k].to_owned()
    }
}

fn options() -> ContinuationOptions {
    ContinuationOptions { parameter_min: 0.8, parameter_max: 2.3, max_step: 0.025, max_points: 2000, ..ContinuationOptions::default() }
}

fn curve(kind: CurveKind, options: ContinuationOptions) -> CurveRun<'static> {
    CurveRun {
        problem: &CatalyticOscillator,
        model_name: "catalytic oscillator".into(),
        model_source: "MatCont manual 8.1.5".into(),
        lambda0: P0.to_vec(),
        active: Q2,
        second: K,
        u0: U0.to_vec(),
        direction: 0,
        kind,
        switch: false,
        options,
    }
}

fn all(branches: &[Branch]) -> Vec<&BifurcationInfo> {
    branches.iter().flat_map(|b| &b.bifurcations).collect()
}

/// A point MatCont prints: label, x = (x, y, s, q2, k) to six decimals.
struct Printed {
    kind: BifurcationKind,
    x: [f64; 5],
}

/// Locations to the last printed digit (5e-7) plus MatCont's own location
/// accuracy (its default tolerances are 1e-6).
const LOCATION_TOL: f64 = 2e-6;

/// The point of the printed kind nearest the printed (q2, k), checked in
/// every component.
fn matches<'a>(ours: &[&'a BifurcationInfo], printed: &Printed, what: &str) -> &'a BifurcationInfo {
    matches_within(ours, printed, LOCATION_TOL, what)
}

/// At a fold the STATE is the poorly determined direction: the parameter
/// varies only quadratically along it, so a location tolerance of ~1e-11 in
/// q2 leaves ~3e-6 in u. MatCont's first LP is 3e-6 from ours in y while q2
/// agrees to 5e-7; ours is checked against the fold system itself instead.
const FOLD_STATE_TOL: f64 = 5e-6;

/// As `matches`, with its own tolerance for the state components.
fn matches_within<'a>(ours: &[&'a BifurcationInfo], printed: &Printed, state_tol: f64, what: &str) -> &'a BifurcationInfo {
    let candidates: Vec<_> = ours.iter().filter(|b| b.kind == printed.kind).collect();
    let nearest = candidates
        .iter()
        .min_by(|a, b| {
            let d = |i: &BifurcationInfo| (i.point.lambda[Q2] - printed.x[3]).abs() + (i.point.lambda[K] - printed.x[4]).abs();
            d(a).total_cmp(&d(b))
        })
        .unwrap_or_else(|| panic!("{what}: a {:?} was found", printed.kind));
    let p = &nearest.point;
    let got = [p.u[0], p.u[1], p.u[2], p.lambda[Q2], p.lambda[K]];
    for (c, (g, m)) in got.iter().zip(&printed.x).enumerate() {
        let tol = if c < 3 { state_tol } else { LOCATION_TOL };
        assert!((g - m).abs() <= tol, "{what}: component {c} is {g:.7}, MatCont prints {m:.6}; ours {got:?}");
    }
    nearest
}

fn relative(got: f64, printed: f64, tol: f64, what: &str) {
    assert!(((got - printed) / printed).abs() <= tol, "{what}: {got:.7e} against MatCont's {printed:.6e} (relative tolerance {tol:e})");
}

#[test]
fn the_equilibrium_run_matches_matcont() {
    // Section 8.1.5, page 71. MatCont's fold coefficient has the opposite
    // sign to ours (and Delphi's): the null vector is oriented the other way.
    // l1 is printed in MatCont's normalisation (l1 omega). Both come from
    // finite-differenced third derivatives here, good to about 1e-4.
    let run = EquilibriumRun {
        problem: &CatalyticOscillator,
        model_name: "catalytic oscillator".into(),
        model_source: "MatCont manual 8.1.5".into(),
        lambda0: P0.to_vec(),
        active: Q2,
        u0: U0.to_vec(),
        direction: -1,
        options: options(),
    }
    .run()
    .unwrap();
    let ours = all(&run.branches);
    let kinds: Vec<_> = ours.iter().map(|b| b.kind.abbreviation()).collect();
    assert_eq!(kinds, ["H", "LP", "LP", "H"], "MatCont's order: H, LP, LP, H");
    let h1 = matches(&ours, &Printed { kind: BifurcationKind::Hopf, x: [0.016357, 0.523973, 0.328336, 1.051558, 0.4] }, "first H");
    relative(h1.normal_form.get_or("l1MatCont", 0.0), 1.070259e+01, 1e-3, "first H: first Lyapunov coefficient");
    let lp1 = matches_within(&ours, &Printed { kind: BifurcationKind::Fold, x: [0.024717, 0.450257, 0.375018, 1.042049, 0.4] }, FOLD_STATE_TOL, "first LP");
    relative(-lp1.normal_form.get_or("a", 0.0), -1.166509e-01, 1e-3, "first LP: a (MatCont's sign)");
    let lp2 = matches_within(&ours, &Printed { kind: BifurcationKind::Fold, x: [0.054030, 0.302241, 0.459807, 1.052200, 0.4] }, FOLD_STATE_TOL, "second LP");
    relative(-lp2.normal_form.get_or("a", 0.0), 1.346534e-01, 1e-3, "second LP: a (MatCont's sign)");
    let h2 = matches(&ours, &Printed { kind: BifurcationKind::Hopf, x: [0.077929, 0.233063, 0.492149, 1.040991, 0.4] }, "second H");
    relative(h2.normal_form.get_or("l1MatCont", 0.0), 4.332247e+00, 1e-3, "second H: first Lyapunov coefficient");

    // Our folds are folds to Newton's accuracy: each satisfies the fold
    // curve's defining system (F = 0, g = 0) where it was located.
    for lp in [lp1, lp2] {
        let sys = FoldCurveSystem::new(CatalyticOscillator, &lp.point.lambda, Q2, K, &options()).unwrap();
        let x = sys.pack(&lp.point.u, lp.point.lambda[Q2], lp.point.lambda[K]);
        sys.seed_borders(&x).unwrap();
        let mut g = vec![0.0; 4];
        sys.residual(&x, &mut g);
        let worst = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(worst < 1e-8, "the LP at q2 = {:.7} satisfies F = 0, g = 0 (worst residual {worst:.3e})", lp.point.lambda[Q2]);
    }
}

#[test]
fn the_fold_curve_matches_matcont() {
    // Section 8.1.5, page 72: the fold curve through the first LP, forward
    // (CP, BT) and backward (BT). Both branches run off to k -> infinity
    // with q2 levelling out, so no bound on q2 ends them; capped instead
    // (CurveRun bounds only its first parameter).
    let run = curve(CurveKind::Fold, ContinuationOptions { max_points: 300, ..options() }).run().unwrap();
    let ours = all(&run.branches);
    let kinds: Vec<_> = ours.iter().map(|b| b.kind.abbreviation()).collect();
    assert_eq!(ours.len(), 3, "a cusp and two Bogdanov-Takens points, nothing else: {kinds:?}");
    let cp = matches(&ours, &Printed { kind: BifurcationKind::Cusp, x: [0.035941, 0.352004, 0.451371, 1.006408, 0.355991] }, "CP");
    let bt1 = matches(&ours, &Printed { kind: BifurcationKind::BogdanovTakens, x: [0.115909, 0.315467, 0.288437, 1.417627, 0.971397] }, "first BT");
    let bt2 = matches(&ours, &Printed { kind: BifurcationKind::BogdanovTakens, x: [0.016337, 0.638410, 0.200456, 1.161199, 0.722340] }, "second BT");
    // The codim-2 normal forms (M4 step 9), against MatCont's printed c and
    // (a, b). Signs included: our q0 orientation (largest component
    // positive) gives MatCont's here; the convention-free content is a b > 0.
    relative(cp.normal_form.get_or("c", 0.0), 3.627908e-01, 1e-4, "CP: c");
    relative(bt1.normal_form.get_or("a", 0.0), 8.378438e-02, 1e-4, "first BT: a");
    relative(bt1.normal_form.get_or("b", 0.0), 2.136279e+00, 1e-4, "first BT: b");
    relative(bt2.normal_form.get_or("a", 0.0), -4.822577e-02, 1e-4, "second BT: a");
    relative(bt2.normal_form.get_or("b", 0.0), -1.937637e+00, 1e-4, "second BT: b");
}

#[test]
fn the_hopf_curve_matches_matcont() {
    // Section 8.2.5, pages 76-77: the Hopf curve through the first H, with
    // MatCont's 'MaxStepsize' 0.1. Two Bautin points (MatCont: GH, printed
    // with k = omega^2 as a sixth component) and the same two BT points the
    // fold curve has (printed there to one more digit's difference: k =
    // 0.971396 and 0.722339 on this curve).
    let run = curve(CurveKind::Hopf, ContinuationOptions { max_step: 0.1, max_points: 400, ..options() }).run().unwrap();
    let ours = all(&run.branches);
    let kinds: Vec<_> = ours.iter().map(|b| b.kind.abbreviation()).collect();
    assert_eq!(ours.len(), 4, "two GH and two BT, nothing else: {kinds:?}");
    for (x, omega2) in [([0.018022, 0.368238, 0.497968, 0.891319, 0.232487], 0.003324), ([0.064311, 0.211095, 0.554870, 0.924255, 0.305879], 0.003512)] {
        let gh = matches(&ours, &Printed { kind: BifurcationKind::Bautin, x }, "GH");
        let omega = gh.normal_form.get_or("omega", 0.0);
        assert!((omega * omega - omega2).abs() <= 5e-7, "GH at q2 = {}: omega^2 = {:.7}, MatCont prints {omega2}", x[3], omega * omega);
    }
    let h1 = matches(&ours, &Printed { kind: BifurcationKind::BogdanovTakens, x: [0.115909, 0.315467, 0.288437, 1.417627, 0.971396] }, "first BT, Hopf side");
    let h2 = matches(&ours, &Printed { kind: BifurcationKind::BogdanovTakens, x: [0.016337, 0.638410, 0.200456, 1.161199, 0.722339] }, "second BT, Hopf side");
    // The same BT normal forms from the Hopf side (MatCont prints them again,
    // with last-digit differences of its own).
    relative(h1.normal_form.get_or("a", 0.0), 8.378437e-02, 1e-4, "first BT, Hopf side: a");
    relative(h1.normal_form.get_or("b", 0.0), 2.136280e+00, 1e-4, "first BT, Hopf side: b");
    relative(h2.normal_form.get_or("a", 0.0), -4.822564e-02, 1e-4, "second BT, Hopf side: a");
    relative(h2.normal_form.get_or("b", 0.0), -1.937633e+00, 1e-4, "second BT, Hopf side: b");
}
