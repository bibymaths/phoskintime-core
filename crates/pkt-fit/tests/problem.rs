//! `phoskintime-core-problem/1` on an invented problem: objective terms by hand, Jacobian against central
//! differences, batch evaluation, and a basin TRF fit from a perturbed start back to the generating parameters.
use pkt_fit::fit::{fit_start, FitOptions};
use pkt_problem::problem::Problem;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};
use serde_json::{json, Value};

fn model() -> Value {
    json!({"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":1.0},{"id":"k2","value":1.0},{"id":"s0","value":2.0}],
        "discrete":[],
        "states":[{"id":"A","initial":null},{"id":"B","initial":0.1}],
        "assignments":[],
        "initial_assignments":[{"target":"A","math":"s0"}],
        "reactions":[{"id":"r1","rate":["/",["*","k1","A"],["+",1,"A"]],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"oa","math":["/","A","s0"],"transformation":"lin","noise":0.05,"distribution":"normal"},
                       {"id":"ob","math":"B","transformation":"log","noise":0.1,"distribution":"normal"}],
        "breakpoints":[]})
}

const TRUE: [f64; 2] = [0.8, 0.3]; // k1, k2 (linear)
const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0];

fn problem() -> (Problem, Value) {
    // data from the true parameters, with a fixed invented perturbation
    let c = Compiled::from_json(&model().to_string()).unwrap();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap()];
    let consts = [[TRUE[0]], [TRUE[1]], [2.0]];
    let o = SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() };
    let r = c.simulate::<1>(Some(&consts), &TIMES, &sel, &o).unwrap();
    let mut meas = vec![];
    for (i, &t) in TIMES.iter().enumerate() {
        let a = r.values[i][0][0] / 2.0;
        let b = r.values[i][1][0];
        let e = 0.01 * ((i as f64 * 1.7).sin());
        meas.push(json!({"observable":"oa","time":t,"value":a + e}));
        meas.push(json!({"observable":"ob","time":t,"value":b * (1.0 + 2.0 * e)}));
    }
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model(),
        "parameters":[
            {"id":"k1","scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,
             "prior":{"type":"parameterScaleNormal","parameters":[-0.2, 2.0]},"init_prior":null},
            {"id":"k2","scale":"lin","lower":0.01,"upper":5.0,"nominal":0.5,"estimate":true,
             "prior":{"type":"normal","parameters":[0.25, 1.0]},"init_prior":null},
            {"id":"s0","scale":"lin","lower":0.1,"upper":10.0,"nominal":2.0,"estimate":false,"prior":null,"init_prior":null}],
        "measurements":meas,"t0":0.0});
    (Problem::from_json(&p.to_string()).unwrap(), p)
}

#[test]
fn objective_terms_by_hand() {
    let (p, pj) = problem();
    let x = vec![(0.6f64).ln(), 0.4];
    let o = SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() };
    let e = p.evaluate(&x, &o).unwrap();
    // by hand
    let c = Compiled::from_json(&model().to_string()).unwrap();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap()];
    let r = c.simulate::<1>(Some(&[[0.6], [0.4], [2.0]]), &TIMES, &sel, &o).unwrap();
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let (mut data, mut nll) = (0.0, 0.0);
    for m in pj["measurements"].as_array().unwrap() {
        let i = TIMES.iter().position(|&t| t == m["time"].as_f64().unwrap()).unwrap();
        let y = m["value"].as_f64().unwrap();
        let (ri, s, logy) = if m["observable"] == "oa" {
            ((y - r.values[i][0][0] / 2.0) / 0.05, 0.05f64, 0.0)
        } else {
            ((y.ln() - r.values[i][1][0].ln()) / 0.1, 0.1f64, y.ln())
        };
        data += 0.5 * ri * ri;
        nll += 0.5 * ri * ri + s.ln() + 0.5 * ln2pi + logy;
    }
    // the priors as petab 0.11 defines them (pkt_problem::prior): k1's parameterScaleNormal of a log parameter is
    // the density of k1 itself, ½((θ - μ)/σ)² + θ (its Jacobian) = ½((θ - (μ - σ²))/σ)² + μ - σ²/2, truncated to
    // the bounds (ln Z); k2's normal truncated to [0.01, 5]
    let phi = |z: f64| 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2);
    let r1 = (x[0] - (-0.2 - 4.0)) / 2.0;
    let r2 = (x[1] - 0.25) / 1.0;
    let prior = 0.5 * (r1 * r1 + r2 * r2);
    let z1 = (phi(((1e2f64).ln() - -0.2) / 2.0) - phi(((1e-3f64).ln() - -0.2) / 2.0)).ln();
    let z2 = (phi((5.0 - 0.25) / 1.0) - phi((0.01 - 0.25) / 1.0)).ln();
    nll += prior + (2.0f64).ln() + 0.5 * ln2pi + z1 + (-0.2 - 2.0) + (1.0f64).ln() + 0.5 * ln2pi + z2;
    assert!((e.data_cost - data).abs() <= 1e-12 * data, "{} {}", e.data_cost, data);
    assert!((e.prior_cost - prior).abs() <= 1e-15, "{} {}", e.prior_cost, prior);
    assert!((e.nll - nll).abs() <= 1e-12 * nll.abs(), "{} {}", e.nll, nll);
    assert_eq!(e.residuals.len(), p.n_residuals());
    // the batch gives every lane's terms
    let xs = [[x[0], 0.0, x[0], -0.5], [x[1], 0.3, x[1], 1.0]];
    let b = p.evaluate_lanes::<4>(&xs, &o).unwrap();
    // lanes with the same x in one batch are identical; against the single evaluation within the solve's
    // accuracy (the batch shares the worst lane's step sizes)
    let e0 = b[0].as_ref().unwrap();
    assert_eq!(b[0].as_ref().unwrap().residuals, b[2].as_ref().unwrap().residuals);
    assert!((e0.cost() - e.cost()).abs() <= 1e-8 * e.cost(), "{} {}", e0.cost(), e.cost());
    let same = [[x[0]; 4], [x[1]; 4]];
    let bs = p.evaluate_lanes::<4>(&same, &o).unwrap();
    assert_eq!(bs[3].as_ref().unwrap().residuals, e.residuals);
}

#[test]
fn recorded_evaluations_and_the_jacobian_from_them() {
    // evaluate_recorded gives evaluate's residuals; jacobian_from those records gives jacobian's bits
    let (p, _) = problem();
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for x in [vec![(0.6f64).ln(), 0.4], vec![(1.3f64).ln(), 0.2]] {
        for m in [Method::KenCarp5, Method::Tsit5, Method::Sdirk4, Method::Bdf] {
            let o = SimOptions { method: m, rtol: 1e-8, atol: 1e-10, ..Default::default() };
            let plain = p.evaluate(&x, &o).unwrap();
            let (rec, fwd) = p.evaluate_recorded(&x, &o).unwrap();
            assert_eq!(bits(&plain.residuals), bits(&rec.residuals), "{m:?}: residuals");
            let (e1, j1) = p.jacobian::<8>(&x, &o).unwrap();
            let used = pkt_sim::sens::forward_records_used();
            let (e2, j2) = p.jacobian_from::<8>(&x, &o, fwd).unwrap();
            assert_eq!((bits(&e1.residuals), bits(&j1)), (bits(&e2.residuals), bits(&j2)), "{m:?}: Jacobian");
            assert!(pkt_sim::sens::forward_records_used() > used, "{m:?}: the records were not used");
        }
        // methods without forward sensitivities keep no records and give evaluate's residuals
        for m in [Method::Lsoda, Method::Radau5] {
            let o = SimOptions { method: m, rtol: 1e-8, atol: 1e-10, ..Default::default() };
            let (rec, fwd) = p.evaluate_recorded(&x, &o).unwrap();
            assert!(fwd.is_empty(), "{m:?}");
            assert_eq!(bits(&p.evaluate(&x, &o).unwrap().residuals), bits(&rec.residuals), "{m:?}: residuals");
        }
    }
}

#[test]
fn jacobian_against_fd() {
    let (p, _) = problem();
    let x = vec![(0.6f64).ln(), 0.4];
    for m in [Method::Sdirk4, Method::Kvaerno5, Method::Tsit5, Method::Bdf] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, newton_tol: 1e-4, ..Default::default() };
        let (e, j) = p.jacobian::<8>(&x, &o).unwrap();
        let tight = SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() };
        let n = p.n_x();
        let mres = e.residuals.len();
        for k in 0..n {
            let h = 1e-5;
            let mut a = x.clone();
            let mut b = x.clone();
            a[k] += h;
            b[k] -= h;
            let ra = p.evaluate(&a, &tight).unwrap().residuals;
            let rb = p.evaluate(&b, &tight).unwrap().residuals;
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for i in 0..mres {
                let f = (ra[i] - rb[i]) / (2.0 * h);
                num += (j[i * n + k] - f).powi(2);
                den += f * f;
            }
            let rel = (num / den).sqrt();
            eprintln!("{} column {k}: rel {rel:.1e}", m.name());
            assert!(rel < 1e-6, "{} column {k}: {rel:e}", m.name());
        }
    }
}

#[test]
fn trf_fit_recovers() {
    let (p, _) = problem();
    // basin's TRF, named (the fit default became pkt-trf on 2026-12-25)
    let o = FitOptions {
        optimizer: pkt_fit::fit::Optimizer::Trf,
        sim: SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() },
        ftol: 1e-12,
        xtol: 1e-12,
        gtol: 1e-10,
        ..Default::default()
    };
    let r = fit_start(&p, &[(3.0f64).ln(), 2.0], &o);
    eprintln!("{} cost {:.12e} x {:?} it {} nfev {} njev {}", r.termination, r.cost, r.x, r.iterations, r.residual_evals, r.jacobian_evals);
    assert!(r.converged, "{}", r.termination);
    // near the generating parameters (the data carry a small invented perturbation and a weak prior)
    assert!((r.x[0].exp() - TRUE[0]).abs() < 0.05 * TRUE[0], "{:?}", r.x);
    assert!((r.x[1] - TRUE[1]).abs() < 0.05 * TRUE[1], "{:?}", r.x);
    // a stationary point: the gradient J^T r is ~0
    let (e, j) = p.jacobian::<8>(&r.x, &o.sim).unwrap();
    let n = p.n_x();
    for k in 0..n {
        let g: f64 = (0..e.residuals.len()).map(|i| j[i * n + k] * e.residuals[i]).sum();
        assert!(g.abs() < 1e-6, "gradient {k}: {g:e}");
    }
    // another start reaches the same cost
    let r2 = fit_start(&p, &[(0.01f64).ln(), 0.05], &o);
    eprintln!("second start: {} ({})", r2.status, r2.termination);
    assert!(r2.converged && (r2.cost - r.cost).abs() <= 1e-8 * r.cost, "{} {} {}", r2.termination, r2.cost, r.cost);
}

#[test]
fn ptrf_fit_recovers_the_trf_optimum() {
    // pkt-trf (`--optimizer ptrf`) on the problem of `trf_fit_recovers`: converged, the same optimum as basin's TRF
    // from both starts, a stationary point, held parameters respected
    let (p, _) = problem();
    // basin's TRF, named (the fit default became pkt-trf on 2026-12-25)
    let base = FitOptions {
        optimizer: pkt_fit::fit::Optimizer::Trf,
        sim: SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() },
        ftol: 1e-12,
        xtol: 1e-12,
        gtol: 1e-10,
        ..Default::default()
    };
    // pkt-trf as the fit default (secant updates off: with them on, this stationarity bound is not met, |g| 2e-6 to
    // 3.5e-6 at the same cost; owner decision 2026-12-27, ACCEPTANCE.md)
    assert_eq!(FitOptions::default().ptrf_secant, 0);
    let o = FitOptions { optimizer: pkt_fit::fit::Optimizer::Ptrf, ..base.clone() };
    assert_eq!(pkt_fit::fit::Optimizer::from_name("ptrf"), Some(pkt_fit::fit::Optimizer::Ptrf));
    for x0 in [[(3.0f64).ln(), 2.0], [(0.01f64).ln(), 0.05]] {
        let r = fit_start(&p, &x0, &o);
        let rb = fit_start(&p, &x0, &base);
        eprintln!(
            "ptrf: {} {} cost {:.15e} it {} nfev {} njev {} | trf: {} cost {:.15e} it {} nfev {} njev {}",
            r.status, r.termination, r.cost, r.iterations, r.residual_evals, r.jacobian_evals, rb.status, rb.cost,
            rb.iterations, rb.residual_evals, rb.jacobian_evals
        );
        assert!(r.converged, "{}", r.termination);
        assert!((r.cost - rb.cost).abs() <= 1e-8 * rb.cost, "{} vs {}", r.cost, rb.cost);
        let (e, j) = p.jacobian::<8>(&r.x, &o.sim).unwrap();
        let n = p.n_x();
        for k in 0..n {
            let g: f64 = (0..e.residuals.len()).map(|i| j[i * n + k] * e.residuals[i]).sum();
            assert!(g.abs() < 1e-6, "gradient {k}: {g:e}");
        }
    }
    let h = pkt_fit::fit::fit_start_held(&p, &[(3.0f64).ln(), 2.0], &[1], &o);
    assert!(h.converged, "{}", h.termination);
    assert_eq!(h.x[1], 2.0, "held parameter moved");
}
