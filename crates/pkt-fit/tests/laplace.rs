//! Fisher information and the Laplace approximation (`pkt_fit::laplace`) on an invented problem:
//! - the prior Hessian against second differences of the prior cost, for every prior kind (normal on the linear
//!   value of lin / ln / log10 parameters, normal on the scaled value, uniform, a fixed parameter's prior listed
//!   before the estimated ones);
//! - the precision against the exact Hessian of the cost where the data residuals are zero (there the two are
//!   equal), entry by entry, tight enough that Fisher alone fails;
//! - the covariance as the inverse at full rank, and the same relative sd in any parameter units;
//! - undetermined parameters (no data and no prior; a product of two parameters at very different units),
//!   negative curvature, bounds, and the refusals (non-finite residual, x outside its bounds).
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
