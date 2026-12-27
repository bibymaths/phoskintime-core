//! The objective priors of a problem (ACCEPTANCE.md "Priors, one method"; `pkt_problem::prior`): only estimated
//! parameters count, the least-squares cost is the negative log-likelihood plus a constant with `Jᵀ r` its gradient,
//! `Jᵀ J + prior_curvature` its exact Hessian, a density 0 outside the bounds, and the correlated block conditioned
//! on its fixed members. Invented problems without measurements (the prior part alone).
use pkt_problem::problem::{Problem, RowKind};
use pkt_sim::solver::SimOptions;
use serde_json::{json, Value};

/// A problem without measurements: one constant per parameter (`[id, scale, lower, upper, nominal, estimate,
/// prior]`), and `prior_correlation` pairs.
fn doc(params: &[(&str, &str, f64, f64, f64, bool, Value)], corr: Value) -> String {
    let consts: Vec<Value> = params.iter().map(|p| json!({"id": p.0, "value": p.4})).collect();
    let rate = params.iter().fold(json!("X"), |acc, p| json!(["*", p.0, acc]));
    let ps: Vec<Value> = params
        .iter()
        .map(|p| json!({"id": p.0, "scale": p.1, "lower": p.2, "upper": p.3, "nominal": p.4, "estimate": p.5,
                        "prior": p.6, "init_prior": null}))
        .collect();
    json!({"format": "phoskintime-core-problem/1", "source": {},
        "model": {"format": "phoskintime-core-model/1", "id": "m", "source": {"sbml_sha256": "0"},
          "constants": consts, "discrete": [], "states": [{"id": "X", "initial": 1.0}], "assignments": [],
          "initial_assignments": [], "reactions": [{"id": "r", "rate": ["*", -1e-3, rate], "stoichiometry": [["X", 1]]}],
          "rate_rules": [], "events": [], "observables": [], "breakpoints": []},
        "parameters": ps, "measurements": [], "t0": 0.0, "prior_correlation": corr})
    .to_string()
}

fn pr(kind: &str, p: &[f64]) -> Value {
    json!({"type": kind, "parameters": p})
}

fn phi(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

const LN2PI: f64 = 1.8378770664093453;

/// Every type on every scale with finite bounds, all estimated.
fn every_type() -> Problem {
    Problem::from_json(&doc(
        &[
            ("a", "lin", 0.05, 6.0, 1.0, true, pr("normal", &[1.3, 0.8])),
            ("b", "log", 0.01, 50.0, 1.0, true, pr("laplace", &[1.3, 0.8])),
            ("c", "log10", 0.01, 50.0, 1.0, true, pr("logNormal", &[0.2, 0.9])),
            ("d", "lin", 0.05, 6.0, 1.0, true, pr("logLaplace", &[0.2, 0.9])),
            ("e", "log", 0.01, 50.0, 1.0, true, pr("uniform", &[0.5, 4.0])),
            ("f", "log10", 0.01, 50.0, 1.0, true, pr("parameterScaleNormal", &[0.1, 0.5])),
            ("g", "log", 0.01, 50.0, 1.0, true, pr("parameterScaleLaplace", &[0.2, 0.9])),
            ("h", "log10", 0.01, 50.0, 1.0, true, pr("parameterScaleUniform", &[-0.5, 1.2])),
            ("i", "log", 0.01, 50.0, 1.0, true, pr("parameterScaleUniform", &[])),
        ],
        json!([]),
    ))
    .unwrap()
}

fn x_inside() -> Vec<f64> {
    vec![0.9, 1.1f64.ln(), 2.5f64.log10(), 1.7, 2.0f64.ln(), 0.3, 0.4, 0.2, -1.0]
}

fn grad(p: &Problem, x: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
    let (e, j) = p.jacobian::<8>(x, &SimOptions::default()).unwrap();
    let n = x.len();
    let g = (0..n).map(|k| e.residuals.iter().enumerate().map(|(i, r)| j[i * n + k] * r).sum()).collect();
    (g, j, e.nll)
}

#[test]
fn cost_is_nll_plus_a_constant_and_jtr_its_gradient() {
    let p = every_type();
    let o = SimOptions::default();
    // rows: square a, offset b, square c, offset d, (e: uniform of the linear value, no row), square f, offset g,
    // offset h, offset i
    let kinds: Vec<RowKind> = p.prior_rows().iter().map(|r| r.kind).collect();
    use RowKind::*;
    assert_eq!(kinds, vec![Square, Offset, Square, Offset, Square, Offset, Offset, Offset]);
    let x0 = x_inside();
    let e0 = p.evaluate(&x0, &o).unwrap();
    let shift = e0.cost() - e0.nll;
    for d in [-0.05, 0.03, 0.08] {
        let x: Vec<f64> = x0.iter().map(|v| v + d).collect();
        let e = p.evaluate(&x, &o).unwrap();
        assert!(((e.cost() - e.nll) - shift).abs() <= 1e-13 * e.nll.abs().max(1.0), "{d}: {} {}", e.cost() - e.nll, shift);
        // Jᵀ r against central differences of nll (smooth here: no point at a kink or a bound)
        let (g, _, _) = grad(&p, &x);
        for k in 0..x.len() {
            let h = 1e-6;
            let mut a = x.clone();
            let mut b = x.clone();
            a[k] += h;
            b[k] -= h;
            let fd = (p.evaluate(&a, &o).unwrap().nll - p.evaluate(&b, &o).unwrap().nll) / (2.0 * h);
            assert!((g[k] - fd).abs() <= 1e-7 * fd.abs().max(1.0), "{d} {k}: {} {}", g[k], fd);
        }
    }
}

#[test]
fn jtj_plus_curvature_is_the_exact_hessian() {
    let p = every_type();
    let o = SimOptions::default();
    let x = x_inside();
    let (_, j, _) = grad(&p, &x);
    let e = p.evaluate(&x, &o).unwrap();
    let curv = p.prior_curvature(&x, &e.residuals[p.first_prior_row()..]);
    let n = x.len();
    for k in 0..n {
        let jtj: f64 = (0..e.residuals.len()).map(|i| j[i * n + k] * j[i * n + k]).sum();
        let h = 1e-4;
        let f = |d: f64| {
            let mut y = x.clone();
            y[k] += d;
            p.evaluate(&y, &o).unwrap().nll
        };
        let fd = (f(h) - 2.0 * f(0.0) + f(-h)) / (h * h);
        assert!((jtj + curv[k] - fd).abs() <= 1e-5 * fd.abs().max(1.0), "{k}: {} + {} vs {}", jtj, curv[k], fd);
    }
}

#[test]
fn phoskintime_rows_unchanged_and_nll_moves_by_ln_z() {
    // normal on lin (and uniform on lin containing the bounds): the residual is (v - mu) / sd, its Jacobian 1 / sd,
    // and nll gains ln Z only
    let p = Problem::from_json(&doc(
        &[("a", "lin", -12.2, 0.87, 0.0, true, pr("normal", &[-5.67, 207.1])),
          ("u", "lin", -0.69, 1.6, 0.0, true, pr("uniform", &[-0.69, 1.6]))],
        json!([]),
    ))
    .unwrap();
    let x = [-3.25, 0.4];
    let (e, j) = p.jacobian::<8>(&x, &SimOptions::default()).unwrap();
    assert_eq!(e.residuals, vec![(-3.25 - -5.67) / 207.1]);
    assert_eq!(j, vec![1.0 / 207.1, 0.0]);
    let r: f64 = (-3.25 - -5.67) / 207.1;
    let ln_z = libm::log(phi((0.87 - -5.67) / 207.1) - phi((-12.2 - -5.67) / 207.1));
    let want = 0.5 * r * r + libm::log(207.1) + 0.5 * LN2PI + ln_z + libm::log(1.6 - -0.69);
    assert!((e.nll - want).abs() <= 1e-14 * want.abs(), "{} {}", e.nll, want);
}

#[test]
fn only_estimated_parameters_have_priors() {
    let p = Problem::from_json(&doc(
        &[("a", "lin", 0.0, 5.0, 1.0, true, pr("normal", &[1.0, 2.0])),
          ("b", "lin", 0.0, 5.0, 3.0, false, pr("normal", &[1.0, 2.0])),
          ("c", "log", 0.1, 5.0, 3.0, false, pr("laplace", &[1.0, 0.0]))], // invalid, but fixed: not read
        json!([]),
    ))
    .unwrap();
    assert_eq!(p.n_residuals(), 1);
    assert!(p.params[1].prior.is_none() && p.params[2].prior.is_none());
    let one = Problem::from_json(&doc(&[("a", "lin", 0.0, 5.0, 1.0, true, pr("normal", &[1.0, 2.0]))], json!([]))).unwrap();
    let o = SimOptions::default();
    assert_eq!(p.evaluate(&[1.4], &o).unwrap().nll, one.evaluate(&[1.4], &o).unwrap().nll);
}

#[test]
fn density_zero_outside_the_bounds_and_the_uniform_interval() {
    let p = Problem::from_json(&doc(
        &[("a", "lin", 0.0, 5.0, 1.0, true, pr("normal", &[1.0, 2.0])),
          ("u", "log", 0.01, 10.0, 1.0, true, pr("uniform", &[0.5, 4.0]))],
        json!([]),
    ))
    .unwrap();
    let o = SimOptions::default();
    assert!(p.evaluate(&[2.0, 1.0f64.ln()], &o).unwrap().nll.is_finite());
    assert_eq!(p.evaluate(&[5.5, 1.0f64.ln()], &o).unwrap().nll, f64::INFINITY);
    assert_eq!(p.evaluate(&[2.0, 4.5f64.ln()], &o).unwrap().nll, f64::INFINITY);
    assert_eq!(p.evaluate(&[2.0, 0.3f64.ln()], &o).unwrap().nll, f64::INFINITY);
    // on a bound itself: inside
    assert!(p.evaluate(&[5.0, 1.0f64.ln()], &o).unwrap().nll.is_finite());
}

/// -ln of the bivariate normal density of (z1, z2) with correlation rho, without the sds
fn bvn(z1: f64, z2: f64, rho: f64) -> f64 {
    let d = 1.0 - rho * rho;
    (z1 * z1 - 2.0 * rho * z1 * z2 + z2 * z2) / (2.0 * d) + LN2PI + 0.5 * libm::log(d)
}

#[test]
fn correlated_block_conditions_on_fixed_members_and_carries_the_jacobian() {
    let o = SimOptions::default();
    // a (lin, estimated), b (log, parameterScaleNormal: u = ln x, estimated), f (lin, fixed); bounds so wide (JSON has no infinity)
    // so that Z = 1
    let mk = |f_est: bool| {
        Problem::from_json(&doc(
            &[("a", "lin", -1e300, 1e300, 0.3, true, pr("normal", &[0.5, 1.5])),
              ("b", "log", 0.0, 1e300, 2.0, true, pr("parameterScaleNormal", &[0.2, 0.7])),
              ("f", "lin", -1e300, 1e300, 1.1, f_est, pr("normal", &[-0.4, 0.9]))],
            json!([["a", "b", 0.4], ["b", "f", -0.3]]),
        ))
        .unwrap()
    };
    let p = mk(false);
    assert_eq!(p.n_residuals(), 2);
    let x = [0.9, 0.6];
    let e = p.evaluate(&x, &o).unwrap();
    // the joint of (a, b, f) as estimated, at f = 1.1, minus the marginal of f: the conditional
    let all = mk(true);
    let joint = all.evaluate(&[0.9, 0.6, 1.1], &o).unwrap().nll;
    let zf: f64 = (1.1 - -0.4) / 0.9;
    let marginal = 0.5 * zf * zf + libm::log(0.9) + 0.5 * LN2PI;
    assert!((e.nll - (joint - marginal)).abs() <= 1e-13 * e.nll.abs().max(1.0), "{} {}", e.nll, joint - marginal);
    // the joint by hand: the trivariate normal of the scores, the sds and ln x of b (its Jacobian)
    let z = [(0.9 - 0.5) / 1.5, (0.6 - 0.2) / 0.7, zf];
    let r = [[1.0, 0.4, 0.0], [0.4, 1.0, -0.3], [0.0, -0.3, 1.0]];
    // R⁻¹ and det R of the 3x3 by cofactors
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    let cof = |i: usize, j: usize| {
        let (a, b) = ([0, 1, 2].iter().filter(|&&v| v != j).copied().collect::<Vec<_>>(), [0, 1, 2].iter().filter(|&&v| v != i).copied().collect::<Vec<_>>());
        let m = r[a[0]][b[0]] * r[a[1]][b[1]] - r[a[0]][b[1]] * r[a[1]][b[0]];
        if (i + j) % 2 == 0 { m / det } else { -m / det }
    };
    let mut q = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            q += z[i] * cof(i, j) * z[j];
        }
    }
    let by_hand = 0.5 * q + 1.5 * LN2PI + 0.5 * libm::log(det) + libm::log(1.5 * 0.7 * 0.9) + 0.6;
    assert!((joint - by_hand).abs() <= 1e-13 * by_hand.abs(), "{joint} {by_hand}");
    // two members only (no fixed one): the bivariate closed form
    let two = Problem::from_json(&doc(
        &[("a", "lin", -1e300, 1e300, 0.3, true, pr("normal", &[0.5, 1.5])),
          ("b", "log", 0.0, 1e300, 2.0, true, pr("parameterScaleNormal", &[0.2, 0.7]))],
        json!([["a", "b", 0.4]]),
    ))
    .unwrap();
    let got = two.evaluate(&x, &o).unwrap().nll;
    let want = bvn(z[0], z[1], 0.4) + libm::log(1.5 * 0.7) + 0.6;
    assert!((got - want).abs() <= 1e-13 * want.abs(), "{got} {want}");
}
