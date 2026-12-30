//! Time-resolved network weights (issue #12) in a problem: the Jacobian against converged central differences,
//! and static weights written as `piecewise` against constants (residuals, Jacobian, fit).
#[path = "../../pkt-sim/tests/common/time_weights.rs"]
mod tw;

use pkt_fit::fit::{fit_start, FitOptions};
use pkt_problem::problem::Problem;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};
use serde_json::json;
use tw::*;

const TIMES: [f64; 6] = [1.0, 4.0, 8.0, 15.0, 30.0, 45.0];
/// c1, c2 (log), kd (linear): the x the Jacobians are taken at
const X: [f64; 3] = [-0.35, 0.2, 0.6];

/// Data from the model at its nominal constants, with a fixed invented perturbation.
fn problem(w: Weights, drives: &[f64; 6]) -> Problem {
    let m = model(w, drives, &union_knots(drives));
    let c = Compiled::from_json(&m.to_string()).unwrap();
    let sel: Vec<u32> = ["PS1", "PS2", "RB", "PB"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let o = SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() };
    let r = c.simulate::<1>(None, &TIMES, &sel, &o).unwrap();
    let mut meas = vec![];
    for (i, &t) in TIMES.iter().enumerate() {
        for (j, id) in ["o1", "o2", "o3", "o4"].iter().enumerate() {
            let e = 0.01 * ((i as f64 * 1.7 + j as f64).sin());
            meas.push(json!({"observable": id, "time": t, "value": r.values[i][j][0] + e}));
        }
    }
    let par = |id: &str, scale: &str, nominal: f64| {
        json!({"id": id, "scale": scale, "lower": 0.01, "upper": 100.0, "nominal": nominal, "estimate": true,
               "prior": null, "init_prior": null})
    };
    let p = json!({"format": "phoskintime-core-problem/1", "source": {}, "model": m,
        "parameters": [par("c1", "log", 0.8), par("c2", "log", 1.3), par("kd", "lin", 0.5)],
        "measurements": meas, "t0": 0.0});
    Problem::from_json(&p.to_string()).unwrap()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// ACCEPTANCE's rule: J_fd the central difference with h halved from 1e-3 max(|x|, 1e-3) until two successive
/// columns agree; each column of J within 1e-5 of it (relative, floor 1e-12). Solves at rtol 1e-13, atol 1e-16.
#[test]
fn jacobian_against_converged_central_differences() {
    let p = problem(Weights::Varying, &OTHER_KNOTS);
    let tight = SimOptions { method: Method::Radau5, rtol: 1e-13, atol: 1e-16, ..Default::default() };
    let res = |x: &[f64]| p.evaluate(x, &tight).unwrap().residuals;
    let columns: Vec<Vec<f64>> = (0..p.n_x())
        .map(|j| {
            let diff = |h: f64| -> Vec<f64> {
                let (mut a, mut b) = (X, X);
                a[j] += h;
                b[j] -= h;
                res(&a).iter().zip(res(&b)).map(|(a, b)| (a - b) / (2.0 * h)).collect()
            };
            let mut h = 1e-3 * X[j].abs().max(1e-3);
            let mut last = diff(h);
            for _ in 0..12 {
                h *= 0.5;
                let next = diff(h);
                let d: Vec<f64> = next.iter().zip(&last).map(|(a, b)| a - b).collect();
                if norm(&d) <= 1e-5 * norm(&next).max(1e-12) {
                    return next;
                }
                last = next;
            }
            panic!("column {j}: the central differences do not converge");
        })
        .collect();
    for m in [Method::KenCarp5, Method::Tsit5, Method::Sdirk4, Method::Kvaerno5, Method::Bdf, Method::Lsoda] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, newton_tol: 1e-4, ..Default::default() };
        let (e, jac) = p.jacobian::<8>(&X, &o).unwrap();
        for (j, fd) in columns.iter().enumerate() {
            let col: Vec<f64> = (0..e.residuals.len()).map(|i| jac[i * p.n_x() + j]).collect();
            let d: Vec<f64> = col.iter().zip(fd).map(|(a, b)| a - b).collect();
            let err = norm(&d) / norm(fd).max(1e-12);
            eprintln!("{m:?} column {j}: {err:.1e}");
            assert!(err <= 1e-5, "{m:?} column {j}: {err:e}");
        }
    }
}

#[test]
fn static_weights_as_piecewise_give_the_constants_residuals_jacobian_and_fit() {
    for drives in [WEIGHT_KNOTS, OTHER_KNOTS] {
        let (flat, constant) = (problem(Weights::Flat, &drives), problem(Weights::Constant, &drives));
        for m in [Method::KenCarp5, Method::Tsit5, Method::Sdirk4, Method::Kvaerno5, Method::Bdf, Method::Lsoda] {
            let o = SimOptions { method: m, rtol: 1e-8, atol: 1e-10, ..Default::default() };
            let (a, ja) = flat.jacobian::<8>(&X, &o).unwrap();
            let (b, jb) = constant.jacobian::<8>(&X, &o).unwrap();
            assert_eq!(bits(&a.residuals), bits(&b.residuals), "{m:?}: residuals");
            assert_eq!(bits(&ja), bits(&jb), "{m:?}: Jacobian");
            let (a, b) = (flat.evaluate(&X, &o).unwrap(), constant.evaluate(&X, &o).unwrap());
            assert_eq!(bits(&a.residuals), bits(&b.residuals), "{m:?}: residuals alone");
        }
        let x0 = [0.3, -0.2, 1.1];
        let a = fit_start(&flat, &x0, &FitOptions::default());
        let b = fit_start(&constant, &x0, &FitOptions::default());
        assert_eq!(bits(&a.x), bits(&b.x), "fit: x");
        assert_eq!(a.cost.to_bits(), b.cost.to_bits(), "fit: cost");
        assert_eq!((a.residual_evals, a.jacobian_evals), (b.residual_evals, b.jacobian_evals), "fit: evaluations");
    }
}
