//! Fisher information and the Laplace approximation (`pkt_fit::laplace`) on an invented problem:
//! - the prior Hessian against second differences of the prior cost, for every prior kind (normal on the linear
//!   value of lin / ln / log10 parameters, normal on the scaled value, uniform, a fixed parameter's prior, which
//!   does not count, listed before the estimated ones);
//! - the precision against the exact Hessian of the cost where the data residuals are zero (there the two are
//!   equal), entry by entry, tight enough that Fisher alone fails;
//! - the covariance as the inverse at full rank, and the same relative sd in any parameter units;
//! - undetermined parameters (no data and no prior; a product of two parameters at very different units),
//!   negative curvature, bounds, and the refusals (non-finite residual, x outside its bounds);
//! - correlated priors: the cost against ½ z' R⁻¹ z (the fixed member conditioned on, at its prior's mean here, and
//!   the change-of-variables shift of w's prior), the nll's ln det L, the Jacobian and the prior Hessian against
//!   differences, zero correlation, and the refused correlations.
use pkt_fit::laplace::{laplace, DEFAULT_RANK_TOLERANCE};
use pkt_problem::problem::Problem;
use pkt_sim::solver::{Compiled, SimOptions};
use serde_json::{json, Value};

fn model() -> Value {
    json!({"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.8},{"id":"k2","value":0.3},{"id":"s0","value":2.0},{"id":"z","value":1.0},
                     {"id":"q","value":0.5},{"id":"w","value":1.0}],
        "discrete":[],
        "states":[{"id":"A","initial":null},{"id":"B","initial":0.1}],
        "assignments":[],
        "initial_assignments":[{"target":"A","math":"s0"}],
        "reactions":[{"id":"r1","rate":["/",["*","k1","A"],["+",1,"A"]],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]},
                     {"id":"r3","rate":["*",["*","q","w"],"B"],"stoichiometry":[["B",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"oa","math":["/","A","s0"],"transformation":"lin","noise":0.05,"distribution":"normal"},
                       {"id":"ob","math":"B","transformation":"log","noise":0.1,"distribution":"normal"}],
        "breakpoints":[]})
}

const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0];

fn opts() -> SimOptions {
    SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() }
}

/// The constants' values (model order k1, k2, s0, z, q, w) the measurements are simulated from; `noise`: add a
/// small deterministic perturbation (else the data are the model's values, so the data residuals are zero there).
fn measurements(c: &[f64; 6], noise: bool) -> Vec<Value> {
    let comp = Compiled::from_json(&model().to_string()).unwrap();
    let sel = [comp.reg_of("A").unwrap(), comp.reg_of("B").unwrap()];
    let cc: Vec<[f64; 1]> = c.iter().map(|&v| [v]).collect();
    let r = comp.simulate::<1>(Some(&cc), &TIMES, &sel, &opts()).unwrap();
    let mut meas = vec![];
    for (i, &t) in TIMES.iter().enumerate() {
        let e = if noise { 0.01 * ((i as f64 * 1.7).sin()) } else { 0.0 };
        meas.push(json!({"observable":"oa","time":t,"value":r.values[i][0][0] / c[2] + e}));
        meas.push(json!({"observable":"ob","time":t,"value":r.values[i][1][0] * (1.0 + 2.0 * e)}));
    }
    meas
}

fn par(id: &str, scale: &str, lo: f64, hi: f64, nominal: f64, est: bool, prior: Option<(&str, f64, f64)>) -> Value {
    json!({"id":id,"scale":scale,"lower":lo,"upper":hi,"nominal":nominal,"estimate":est,
           "prior":prior.map(|(k, a, b)| json!({"type":k,"parameters":[a, b]})),"init_prior":null})
}

fn problem(params: Vec<Value>, meas: Vec<Value>) -> Problem {
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model(),"parameters":params,
        "measurements":meas,"t0":0.0});
    Problem::from_json(&p.to_string()).unwrap()
}

/// Every prior kind; s0 (fixed, with a normal prior) comes first, so the prior rows of the estimated ones follow
/// a fixed one's row. x order: k1 (ln, normal on the linear value), k2 (lin, normal), q (log10, normal on the
/// linear value), w (ln, normal on the scaled value), z (ln, uniform; reaches no observable).
fn all_priors(meas: Vec<Value>) -> Problem {
    problem(
        vec![
            par("s0", "lin", 0.1, 10.0, 2.0, false, Some(("normal", 2.0, 0.5))),
            par("k1", "log", 1e-3, 1e2, 0.8, true, Some(("normal", 0.9, 0.4))),
            par("k2", "lin", 0.01, 5.0, 0.3, true, Some(("normal", 0.25, 1.0))),
            par("q", "log10", 1e-3, 1e2, 0.5, true, Some(("normal", 0.7, 0.3))),
            par("w", "log", 1e-2, 1e2, 1.0, true, Some(("parameterScaleNormal", 0.2, 0.5))),
            par("z", "log", 1e-2, 1e2, 1.0, true, Some(("uniform", 0.01, 100.0))),
        ],
        meas,
    )
}

const TRUE: [f64; 6] = [0.8, 0.3, 2.0, 1.0, 0.5, 1.0];

fn x_true() -> Vec<f64> {
    vec![0.8f64.ln(), 0.3, 0.5f64.log10(), 0.0, 0.0]
}

#[test]
fn prior_hessian_of_every_prior_kind() {
    let p = all_priors(measurements(&TRUE, true));
    // q at u = 0.5 > μ/2: its prior Hessian u(2u - μ)/sd² ln²10 + ... stays positive (see the negative-curvature test)
    let x = vec![0.6f64.ln(), 0.4, 0.5f64.log10(), 0.1, -0.2];
    let l = laplace(&p, &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    let n = x.len();
    let pc = |x: &[f64]| p.evaluate(x, &opts()).unwrap().prior_cost;
    let h = 1e-4;
    let mut worst = 0.0f64;
    for a in 0..n {
        for b in 0..n {
            let e = |da: f64, db: f64| {
                let mut y = x.clone();
                y[a] += da;
                y[b] += db;
                pc(&y)
            };
            let fd = (e(h, h) - e(h, -h) - e(-h, h) + e(-h, -h)) / (4.0 * h * h);
            let got = l.precision[a * n + b] - l.fisher[a * n + b];
            worst = worst.max((got - fd).abs() / fd.abs().max(1.0));
        }
    }
    eprintln!("prior Hessian vs second differences: worst {worst:.1e}");
    assert!(worst < 1e-6, "{worst:e}");
    // the r r'' terms, by hand: k1 (u = e^x), q (u = 10^x, u'' = u ln²10); w on its scale and z uniform: none
    let (u1, uq) = (0.6f64, 0.5f64);
    let ln10 = std::f64::consts::LN_10;
    let hk1 = (u1 / 0.4).powi(2) + (u1 - 0.9) / 0.4 * u1 / 0.4;
    let hq = (uq * ln10 / 0.3).powi(2) + (uq - 0.7) / 0.3 * uq * ln10 * ln10 / 0.3;
    assert!(((l.precision[0] - l.fisher[0]) - hk1).abs() < 1e-12 * hk1.abs().max(1.0));
    assert!(((l.precision[2 * n + 2] - l.fisher[2 * n + 2]) - hq).abs() < 1e-12 * hq.abs().max(1.0));
    assert!(((l.precision[3 * n + 3] - l.fisher[3 * n + 3]) - 1.0 / 0.25).abs() < 1e-12);
    assert_eq!(l.precision[4 * n + 4], 0.0);
    // z: no data, uniform prior: undetermined; q and w enter only as q w: the product is determined, each alone not
    assert_eq!(l.undetermined, vec![false, false, false, false, true]);
    assert!(l.sd[4].is_infinite() && l.sd[..4].iter().all(|s| s.is_finite()), "{:?} {:?}", l.sd, l.negative_curvature);
}

#[test]
fn precision_is_the_cost_hessian_where_the_data_residuals_vanish() {
    // data = the model at the true values: there the data residuals are zero, the cost's Hessian is exactly
    // Fisher + the prior Hessian, and only the finite differences' error separates the two
    let p = all_priors(measurements(&TRUE, false));
    let x = x_true();
    let n = x.len();
    let ev = p.evaluate(&x, &opts()).unwrap();
    let data_r = ev.residuals[..p.n_measurements()].iter().map(|v| v.abs()).fold(0.0, f64::max);
    assert!(data_r < 1e-10, "{data_r:e}");
    let l = laplace(&p, &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    let grad = |x: &[f64]| {
        let (ev, j) = p.jacobian::<16>(x, &opts()).unwrap();
        (0..n).map(|k| (0..ev.residuals.len()).map(|i| j[i * n + k] * ev.residuals[i]).sum::<f64>()).collect::<Vec<f64>>()
    };
    let h = 1e-5;
    let (mut worst, mut worst_fisher) = (0.0f64, 0.0f64);
    for b in 0..n {
        let (mut xa, mut xb) = (x.clone(), x.clone());
        xa[b] += h;
        xb[b] -= h;
        let (ga, gb) = (grad(&xa), grad(&xb));
        for a in 0..n {
            let fd = (ga[a] - gb[a]) / (2.0 * h);
            let s = fd.abs().max(1.0);
            worst = worst.max((l.precision[a * n + b] - fd).abs() / s);
            worst_fisher = worst_fisher.max((l.fisher[a * n + b] - fd).abs() / s);
        }
    }
    eprintln!("precision vs cost Hessian (zero data residuals): worst {worst:.1e}; Fisher alone {worst_fisher:.1e}");
    assert!(worst < 1e-6, "{worst:e}");
    assert!(worst_fisher > 1e-2, "the check cannot see a missing prior Hessian: {worst_fisher:e}");
}

#[test]
fn full_rank_inverse_and_units() {
    // k1, s0 and q (lin) estimated; k2 and w fixed (k2 and q w enter only as their sum): at full rank C P = I
    let make = |q0: f64, w: f64, lo: f64, hi: f64| {
        problem(
            vec![
                par("k1", "log", 1e-3, 1e2, 0.8, true, None),
                par("s0", "lin", 0.1, 10.0, 2.0, true, None),
                par("q", "lin", lo, hi, q0, true, None),
                par("k2", "lin", 0.01, 5.0, 0.3, false, None),
                par("w", "lin", 1e-12, 1e2, w, false, None),
            ],
            measurements(&TRUE, true),
        )
    };
    let p = make(0.5, 1.0, 0.0, 1e9);
    let x = vec![0.8f64.ln(), 2.0, 0.5];
    let l = laplace(&p, &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    assert_eq!((l.rank, l.n_negative), (3, 0));
    let n = 3;
    for a in 0..n {
        for b in 0..n {
            let v: f64 = (0..n).map(|k| l.covariance[a * n + k] * l.precision[k * n + b]).sum();
            assert!((v - if a == b { 1.0 } else { 0.0 }).abs() < 1e-9, "CP[{a}][{b}] = {v}");
        }
    }
    // q in other units: q' = 1e7 q with w' = 1e-7 w; the same fit, sd(q') = 1e7 sd(q), nothing else changes
    let p2 = make(0.5e7, 1e-7, 0.0, 1e16);
    let l2 = laplace(&p2, &[0.8f64.ln(), 2.0, 0.5e7], &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    assert_eq!(l2.rank, 3);
    assert!(l2.undetermined.iter().all(|&u| !u));
    assert!((l2.sd[2] / (1e7 * l.sd[2]) - 1.0).abs() < 1e-6, "{} vs {}", l2.sd[2], 1e7 * l.sd[2]);
    assert!((l2.sd[0] / l.sd[0] - 1.0).abs() < 1e-6);
    // a bound far away is not near: [0, 1e9] at 0.5, [0, 1e16] at 5e6
    assert!(l.at_bound.iter().chain(&l2.at_bound).all(|&b| !b));
}

#[test]
fn a_product_of_two_parameters_is_undetermined_in_any_units() {
    for (q, w) in [(0.5, 1.0), (50.0, 0.01), (5000.0, 1e-4)] {
        let p = problem(
            vec![
                par("k1", "log", 1e-3, 1e2, 0.8, true, None),
                par("q", "lin", 1e-9, 1e9, q, true, None),
                par("w", "lin", 1e-9, 1e9, w, true, None),
                par("k2", "lin", 0.01, 5.0, 0.3, false, None),
            ],
            measurements(&TRUE, true),
        );
        let l = laplace(&p, &[0.8f64.ln(), q, w], &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
        assert_eq!(l.rank, 2, "q {q} w {w}: eigenvalues {:?}", l.eigenvalues);
        assert_eq!(l.undetermined, vec![false, true, true], "q {q} w {w}");
        assert!(l.sd[0].is_finite() && l.sd[1].is_infinite() && l.sd[2].is_infinite());
    }
}

#[test]
fn negative_curvature_bounds_and_refusals() {
    // a strong prior on the linear value of a ln parameter, far above it: u (2u - μ) / sd² < 0 dominates
    let p = problem(
        vec![
            par("k1", "log", 0.0, 1e2, 0.8, true, Some(("normal", 10.0, 0.01))),
            par("k2", "lin", 0.01, 5.0, 0.3, true, None),
        ],
        measurements(&TRUE, true),
    );
    let x = vec![0.1f64.ln(), 0.3];
    let l = laplace(&p, &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    assert!(l.n_negative >= 1);
    assert!(l.negative_curvature[0] && l.sd[0].is_nan());
    // lower bound 0 of a ln parameter is -inf on its scale: never near
    assert!(!l.at_bound[0]);
    // at a bound
    let l = laplace(&p, &[0.1f64.ln(), 5.0], &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    assert!(l.at_bound[1] && !l.at_bound[0]);
    // refused: outside the bounds, not finite, a bad rank tolerance
    assert!(laplace(&p, &[0.1f64.ln(), 5.1], &opts(), DEFAULT_RANK_TOLERANCE).is_err());
    assert!(laplace(&p, &[f64::NAN, 0.3], &opts(), DEFAULT_RANK_TOLERANCE).is_err());
    assert!(laplace(&p, &x, &opts(), 1.5).is_err());
    assert!(laplace(&p, &x[..1], &opts(), DEFAULT_RANK_TOLERANCE).is_err());
    // a measurement at or below 0 under a log transformation: a non-finite residual, refused (not "determined")
    let mut meas = measurements(&TRUE, true);
    meas[1]["value"] = json!(-1.0);
    let p = problem(vec![par("k1", "log", 1e-3, 1e2, 0.8, true, None)], meas);
    let e = laplace(&p, &[0.8f64.ln()], &opts(), DEFAULT_RANK_TOLERANCE).unwrap_err();
    assert!(format!("{e}").contains("not finite"), "{e}");
}

/// `all_priors` with a correlation of s0 (fixed), k1 (normal on the linear value of a ln parameter), q (the same,
/// log10) and w (normal on the scaled value); k2 stays independent, z uniform.
fn correlated(meas: Vec<Value>, pairs: Value) -> Result<Problem, String> {
    let params = vec![
        par("s0", "lin", 0.1, 10.0, 2.0, false, Some(("normal", 2.0, 0.5))),
        par("k1", "log", 1e-3, 1e2, 0.8, true, Some(("normal", 0.9, 0.4))),
        par("k2", "lin", 0.01, 5.0, 0.3, true, Some(("normal", 0.25, 1.0))),
        par("q", "log10", 1e-3, 1e2, 0.5, true, Some(("normal", 0.7, 0.3))),
        par("w", "log", 1e-2, 1e2, 1.0, true, Some(("parameterScaleNormal", 0.2, 0.5))),
        par("z", "log", 1e-2, 1e2, 1.0, true, Some(("uniform", 0.01, 100.0))),
    ];
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model(),"parameters":params,
        "measurements":meas,"t0":0.0,"prior_correlation":pairs});
    Problem::from_json(&p.to_string()).map_err(|e| format!("{e}"))
}

/// Solve R y = b and ln det R by Gaussian elimination (R symmetric positive definite, small).
fn solve(r: &[[f64; 4]; 4], b: &[f64; 4]) -> ([f64; 4], f64) {
    let (mut a, mut y, mut ld) = (*r, *b, 0.0);
    for c in 0..4 {
        ld += a[c][c].ln();
        for i in c + 1..4 {
            let f = a[i][c] / a[c][c];
            for j in c..4 {
                a[i][j] -= f * a[c][j];
            }
            y[i] -= f * y[c];
        }
    }
    for c in (0..4).rev() {
        for j in c + 1..4 {
            y[c] -= a[c][j] * y[j];
        }
        y[c] /= a[c][c];
    }
    (y, ld)
}

#[test]
fn correlated_priors_closed_form_jacobian_hessian_refusals() {
    let pairs = json!([["k1", "q", 0.6], ["w", "q", -0.3], ["s0", "k1", 0.2]]);
    let meas = measurements(&TRUE, true);
    let p = correlated(meas.clone(), pairs.clone()).unwrap();
    let ind = all_priors(meas);
    assert_eq!(p.n_residuals(), ind.n_residuals());
    let x = vec![0.6f64.ln(), 0.4, 0.5f64.log10(), 0.1, -0.2];
    let (e, ei) = (p.evaluate(&x, &opts()).unwrap(), ind.evaluate(&x, &opts()).unwrap());
    // members in table order s0, k1, q, w
    let z = [0.0, (0.6 - 0.9) / 0.4, (0.5 - 0.7) / 0.3, (0.1 - 0.2) / 0.5];
    let mut r = [[0.0; 4]; 4];
    for (i, row) in r.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    r[1][2] = 0.6;
    r[2][1] = 0.6;
    r[3][2] = -0.3;
    r[2][3] = -0.3;
    r[0][1] = 0.2;
    r[1][0] = 0.2;
    let (y, ln_det_r) = solve(&r, &z);
    let quad: f64 = z.iter().zip(&y).map(|(a, b)| a * b).sum();
    let k2 = 0.5 * (0.4f64 - 0.25).powi(2);
    // w's parameterScaleNormal of a ln parameter is the density of w itself (pkt_problem::prior): its Jacobian
    // term θ_w = mu + sd z_w moves the rows by h = L_EEᵀ g, g = sd e_w, so ½ |w + h|² = ½ z' R⁻¹ z + gᵀ z + ½ gᵀ S g
    // with S the conditional correlation given s0 (z_s0 = 0, so the conditional's quadratic form is R's); S_ww = 1
    // (w is not correlated with s0)
    let want = 0.5 * quad + 0.5 * z[3] + 0.5 * 0.25 + k2;
    eprintln!("correlated prior cost {} vs closed form {want}", e.prior_cost);
    assert!((e.prior_cost - want).abs() < 1e-14 * want, "{} {want}", e.prior_cost);
    assert_eq!(e.data_cost, ei.data_cost);
    // nll: the same normalizers of the marginals, plus ½ ln det R = ln det L
    let zz: f64 = z.iter().map(|v| v * v).sum();
    let dn = (e.nll - ei.nll) - (0.5 * quad - 0.5 * zz + 0.5 * ln_det_r);
    assert!(dn.abs() < 1e-12, "{dn:e}");
    // Jacobian rows (data and prior) against central differences of the residuals
    let (_, jac) = p.jacobian::<4>(&x, &opts()).unwrap();
    let (m, n) = (e.residuals.len(), x.len());
    let mut worst = 0.0f64;
    for k in 0..n {
        let h = 1e-6;
        let (mut a, mut b) = (x.clone(), x.clone());
        a[k] += h;
        b[k] -= h;
        let (ra, rb) = (p.evaluate(&a, &opts()).unwrap().residuals, p.evaluate(&b, &opts()).unwrap().residuals);
        for i in m - 4..m {
            let fd = (ra[i] - rb[i]) / (2.0 * h);
            worst = worst.max((jac[i * n + k] - fd).abs() / fd.abs().max(1.0));
        }
    }
    eprintln!("correlated prior rows vs central differences: {worst:.1e}");
    assert!(worst < 1e-8, "{worst:e}");
    // the prior Hessian against second differences of the prior cost
    let l = laplace(&p, &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    let pc = |x: &[f64]| p.evaluate(x, &opts()).unwrap().prior_cost;
    let h = 1e-4;
    let mut worst = 0.0f64;
    for a in 0..n {
        for b in 0..n {
            let ev = |da: f64, db: f64| {
                let mut y = x.clone();
                y[a] += da;
                y[b] += db;
                pc(&y)
            };
            let fd = (ev(h, h) - ev(h, -h) - ev(-h, h) + ev(-h, -h)) / (4.0 * h * h);
            let got = l.precision[a * n + b] - l.fisher[a * n + b];
            worst = worst.max((got - fd).abs() / fd.abs().max(1.0));
        }
    }
    eprintln!("correlated prior Hessian vs second differences: {worst:.1e}");
    assert!(worst < 1e-6, "{worst:e}");
    // zero correlation: the independent cost and nll
    let p0 = correlated(vec![], json!([["k1", "q", 0.0], ["w", "s0", 0.0]])).unwrap();
    let (a, b) = (p0.evaluate(&x, &opts()).unwrap(), all_priors(vec![]).evaluate(&x, &opts()).unwrap());
    assert!((a.prior_cost - b.prior_cost).abs() <= 1e-15 * b.prior_cost && (a.nll - b.nll).abs() < 1e-14 * b.nll.abs().max(1.0));
    // refusals
    for (bad, why) in [
        (json!([["k1", "nope", 0.1]]), "not a parameter"),
        (json!([["k1", "z", 0.1]]), "no normal prior"),
        (json!([["k1", "k1", 0.1]]), "itself"),
        (json!([["k1", "q", 0.1], ["q", "k1", 0.1]]), "twice"),
        (json!([["k1", "q", 1.0]]), "(-1, 1)"),
        (json!([["k1", "q", 0.9], ["q", "w", 0.9], ["k1", "w", -0.9]]), "positive definite"),
    ] {
        let Err(e) = correlated(vec![], bad) else { panic!("accepted: {why}") };
        assert!(e.contains(why), "{e}");
    }
}

#[test]
fn correlated_sets_interleaved_and_a_large_pool() {
    // two disjoint pairs interleaved in table order (s0–q, k1–w): the dense closed form
    let p = correlated(vec![], json!([["s0", "q", 0.5], ["k1", "w", -0.4]])).unwrap();
    let x = vec![0.6f64.ln(), 0.4, 0.5f64.log10(), 0.1, -0.2];
    let z = [0.0, (0.6 - 0.9) / 0.4, (0.5 - 0.7) / 0.3, (0.1 - 0.2) / 0.5]; // s0, k1, q, w
    let mut r = [[0.0; 4]; 4];
    for (i, row) in r.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    (r[0][2], r[2][0], r[1][3], r[3][1]) = (0.5, 0.5, -0.4, -0.4);
    let (y, _) = solve(&r, &z);
    // + the shift of w's rows (see the test above; R_ww = 1)
    let want = 0.5 * z.iter().zip(&y).map(|(a, b)| a * b).sum::<f64>() + 0.5 * z[3] + 0.5 * 0.25 + 0.5 * (0.4f64 - 0.25).powi(2);
    let got = p.evaluate(&x, &opts()).unwrap().prior_cost;
    assert!((got - want).abs() < 1e-14 * want, "{got} {want}");
    // a pool of 400 lin parameters, every pair at rho = 0.3: loads quickly; the cost is the closed form of the
    // equicorrelation, R⁻¹ = (I − ρ / (1 + (K − 1) ρ) 1 1') / (1 − ρ)
    let k = 400;
    let rho = 0.3;
    let consts: Vec<Value> = (0..k).map(|i| json!({"id": format!("p{i}"), "value": 1.0})).collect();
    let model = json!({"format":"phoskintime-core-model/1","id":"pool","source":{"sbml_sha256":"0"},
        "constants":consts,"discrete":[],"states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*",0.0,"X"],"stoichiometry":[["X",-1]]}],"rate_rules":[],"events":[],
        "observables":[],"breakpoints":[]});
    let params: Vec<Value> = (0..k).map(|i| par(&format!("p{i}"), "lin", -10.0, 10.0, 1.0, true, Some(("normal", 0.0, 2.0)))).collect();
    let mut pairs = vec![];
    for a in 0..k {
        for b in a + 1..k {
            pairs.push(json!([format!("p{a}"), format!("p{b}"), rho]));
        }
    }
    let pj = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,"parameters":params,
        "measurements":[],"t0":0.0,"prior_correlation":pairs});
    let t = std::time::Instant::now();
    let p = Problem::from_json(&pj.to_string()).unwrap();
    let secs = t.elapsed().as_secs_f64();
    eprintln!("400-member pool ({} pairs): loaded in {secs:.2} s", pairs.len());
    assert!(secs < 30.0);
    let x: Vec<f64> = (0..k).map(|i| ((i as f64) * 0.37).sin()).collect();
    let z: Vec<f64> = x.iter().map(|v| v / 2.0).collect();
    let (s1, s2): (f64, f64) = (z.iter().sum(), z.iter().map(|v| v * v).sum());
    let want = 0.5 * (s2 - rho / (1.0 + (k as f64 - 1.0) * rho) * s1 * s1) / (1.0 - rho);
    let got = p.evaluate(&x, &opts()).unwrap().prior_cost;
    assert!((got - want).abs() < 1e-11 * want, "{got} {want}");
}

#[test]
fn the_free_block_holds_the_parameters_at_a_bound() {
    // q and w enter only as q w: with both free, both are undetermined; with w at its upper bound the free block
    // (k1, q) is determined, while the full analysis still reports q and w undetermined
    let make = |w_hi: f64| {
        problem(
            vec![
                par("k1", "log", 1e-3, 1e2, 0.8, true, None),
                par("q", "lin", 1e-9, 1e9, 0.5, true, None),
                par("w", "lin", 1e-9, w_hi, 1.0, true, None),
                par("k2", "lin", 0.01, 5.0, 0.3, false, None),
            ],
            measurements(&TRUE, true),
        )
    };
    let x = [0.8f64.ln(), 0.5, 1.0];
    let both = laplace(&make(1e9), &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    assert_eq!(both.free, vec![0, 1, 2]);
    assert_eq!((both.rank, both.free_rank), (2, 2));
    assert_eq!(both.free_eigenvalues, both.eigenvalues);
    assert_eq!(both.free_undetermined, vec![false, true, true]);
    assert!(!both.free_determined());
    let held = laplace(&make(1.0), &x, &opts(), DEFAULT_RANK_TOLERANCE).unwrap();
    assert_eq!(held.at_bound, vec![false, false, true]);
    assert_eq!(held.undetermined, vec![false, true, true]);
    assert_eq!(held.free, vec![0, 1]);
    assert_eq!((held.free_rank, held.free_negative), (2, 0));
    assert_eq!(held.free_undetermined, vec![false, false, false]);
    assert!(held.free_determined());
    // the free block is the precision's (k1, q) block: its eigenvalues are those of D P D restricted to it
    let d: Vec<f64> = (0..2).map(|j| 1.0 / held.precision[j * 3 + j].sqrt()).collect();
    let (a, b, c) = (held.precision[0] * d[0] * d[0], held.precision[1] * d[0] * d[1], held.precision[4] * d[1] * d[1]);
    let (m, r) = ((a + c) / 2.0, (((a - c) / 2.0).powi(2) + b * b).sqrt());
    assert!((held.free_eigenvalues[0] - (m - r)).abs() < 1e-12 && (held.free_eigenvalues[1] - (m + r)).abs() < 1e-12);
}
