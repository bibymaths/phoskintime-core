//! Noise that varies with x (an estimated noise parameter, a noise formula of a state), on an invented problem:
//! the scale rows (`crates/pkt-problem/src/problem.rs`, module docs) by hand, `½ Σ r² - nll` a constant of the
//! problem, the Jacobian of every row against central differences, a fit that ends at a stationary point of `nll`,
//! and the Laplace approximation refused by name.
use pkt_fit::fit::{fit_start, FitOptions, Optimizer};
use pkt_problem::problem::{Problem, SCALE_ROW_OFFSET};
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};
use serde_json::{json, Value};

const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
const LN2PI: f64 = 1.8378770664093453; // ln 2π

/// oa: lin, σ = exp(ls) (ls estimated); ob: log, σ = sb (estimated on its log scale); oc: lin, σ = 0.02 + 0.1 B (a
/// state); od: lin, σ = 0.05 (fixed: no scale row)
fn model() -> Value {
    json!({"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":1.0},{"id":"k2","value":1.0},{"id":"ls","value":-3.0},{"id":"sb","value":0.1}],
        "discrete":[],
        "states":[{"id":"A","initial":2.0},{"id":"B","initial":0.1}],
        "assignments":[{"target":"sc","math":["+",0.02,["*",0.1,"B"]]}],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["/",["*","k1","A"],["+",1,"A"]],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[
            {"id":"oa","math":["/","A",2],"transformation":"lin","noise":["exp","ls"],"distribution":"normal"},
            {"id":"ob","math":"B","transformation":"log","noise":"sb","distribution":"normal"},
            {"id":"oc","math":"B","transformation":"lin","noise":"sc","distribution":"normal"},
            {"id":"od","math":"A","transformation":"lin","noise":0.05,"distribution":"normal"}],
        "breakpoints":[]})
}

/// (A, B) at TIMES
fn states(k1: f64, k2: f64) -> Vec<(f64, f64)> {
    let c = Compiled::from_json(&model().to_string()).unwrap();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap()];
    let consts = [[k1], [k2], [-3.0], [0.1]];
    let o = SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() };
    let r = c.simulate::<1>(Some(&consts), &TIMES, &sel, &o).unwrap();
    (0..TIMES.len()).map(|i| (r.values[i][0][0], r.values[i][1][0])).collect()
}

fn document() -> Value {
    let mut meas = vec![];
    for (i, (a, b)) in states(0.8, 0.3).into_iter().enumerate() {
        let e = 0.03 * ((i as f64 * 1.7).sin());
        let t = TIMES[i];
        meas.push(json!({"observable":"oa","time":t,"value":a / 2.0 + e}));
        meas.push(json!({"observable":"ob","time":t,"value":b * (1.0 + 3.0 * e)}));
        meas.push(json!({"observable":"oc","time":t,"value":b - 0.5 * e}));
        meas.push(json!({"observable":"od","time":t,"value":a + 0.2 * e}));
    }
    json!({"format":"phoskintime-core-problem/1","source":{},"model":model(),
        "parameters":[
            {"id":"k1","scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,"prior":null,"init_prior":null},
            {"id":"k2","scale":"lin","lower":0.01,"upper":5.0,"nominal":0.5,"estimate":true,"prior":null,"init_prior":null},
            {"id":"ls","scale":"lin","lower":-8.0,"upper":1.0,"nominal":-3.0,"estimate":true,
             "prior":{"type":"normal","parameters":[-3.0, 2.0]},"init_prior":null},
            {"id":"sb","scale":"log","lower":1e-3,"upper":10.0,"nominal":0.1,"estimate":true,"prior":null,"init_prior":null}],
        "measurements":meas,"t0":0.0})
}

fn problem() -> Problem {
    Problem::from_json(&document().to_string()).unwrap()
}

fn tight() -> SimOptions {
    SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() }
}

#[test]
fn scale_rows_by_hand() {
    let p = problem();
    let doc = document();
    let meas = doc["measurements"].as_array().unwrap();
    // oa, ob and oc vary with x (an estimated parameter; a state through an assignment), od does not
    assert_eq!(p.n_scale_rows(), 3 * TIMES.len());
    assert_eq!(p.n_residuals(), meas.len() + 3 * TIMES.len() + 1);
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    let e = p.evaluate(&x, &tight()).unwrap();
    assert_eq!(e.residuals.len(), p.n_residuals());
    let st = states(0.6, 0.4);
    let (mut data, mut scale, mut nll) = (0.0, 0.0, 0.0);
    let mut rows = vec![];
    for (k, m) in meas.iter().enumerate() {
        let i = TIMES.iter().position(|&t| t == m["time"].as_f64().unwrap()).unwrap();
        let (a, b) = st[i];
        let y = m["value"].as_f64().unwrap();
        let (r, s, jac, varies) = match m["observable"].as_str().unwrap() {
            "oa" => ((y - a / 2.0) / (-2.5f64).exp(), (-2.5f64).exp(), 0.0, true),
            "ob" => ((y.ln() - b.ln()) / 0.2, 0.2, y.ln(), true),
            "oc" => ((y - b) / (0.02 + 0.1 * b), 0.02 + 0.1 * b, 0.0, true),
            _ => ((y - a) / 0.05, 0.05, 0.0, false),
        };
        assert!((e.residuals[k] - r).abs() <= 1e-9 * r.abs().max(1.0), "row {k}: {} vs {r}", e.residuals[k]);
        assert!((e.sigma[k] - s).abs() <= 1e-9 * s, "sigma {k}: {} vs {s}", e.sigma[k]);
        data += 0.5 * r * r;
        let t = s.ln() + 0.5 * LN2PI + jac;
        nll += 0.5 * r * r + t;
        if varies {
            // sbmlsim's offset: 100, and -2 ln y for a log distribution with y < 1
            let c = SCALE_ROW_OFFSET + if m["observable"] == "ob" { (-2.0 * y.ln()).max(0.0) } else { 0.0 };
            let sr = (2.0 * t + c).sqrt();
            rows.push(sr);
            scale += 0.5 * sr * sr;
        }
    }
    let n = meas.len();
    for (j, &sr) in rows.iter().enumerate() {
        assert!((e.residuals[n + j] - sr).abs() <= 1e-12 * sr, "scale row {j}: {} vs {sr}", e.residuals[n + j]);
    }
    let z = (-2.5 - -3.0) / 2.0;
    let prior = 0.5 * z * z;
    assert!((e.residuals[n + rows.len()] - z).abs() <= 1e-15);
    nll += prior + (2.0f64).ln() + 0.5 * LN2PI + ln_z_ls();
    assert!((e.data_cost - data).abs() <= 1e-9 * data, "{} {}", e.data_cost, data);
    assert!((e.scale_cost - scale).abs() <= 1e-12 * scale, "{} {}", e.scale_cost, scale);
    assert!((e.prior_cost - prior).abs() <= 1e-15);
    assert!((e.nll - nll).abs() <= 1e-9 * nll.abs(), "{} {}", e.nll, nll);
    let sum: f64 = 0.5 * e.residuals.iter().map(|r| r * r).sum::<f64>();
    assert!((e.cost() - sum).abs() <= 1e-12 * sum, "{} {}", e.cost(), sum);
}

/// ln Z of ls's normal(-3, 2) prior truncated to its bounds [-8, 1] (`pkt_problem::prior`): Φ(2) - Φ(-2.5).
fn ln_z_ls() -> f64 {
    let phi = |z: f64| 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2);
    (phi((1.0 - -3.0) / 2.0) - phi((-8.0 - -3.0) / 2.0)).ln()
}

#[test]
fn least_squares_cost_is_nll_plus_a_constant() {
    // ½ Σ r² - nll at two points: the offsets and the normalising constants of the rows without a scale row
    let p = problem();
    let doc = document();
    let o = tight();
    let mut want = 0.0;
    for m in doc["measurements"].as_array().unwrap() {
        let y = m["value"].as_f64().unwrap();
        match m["observable"].as_str().unwrap() {
            "ob" => want += 0.5 * (SCALE_ROW_OFFSET + (-2.0 * y.ln()).max(0.0)),
            "od" => want -= (0.05f64).ln() + 0.5 * LN2PI,
            _ => want += 0.5 * SCALE_ROW_OFFSET,
        }
    }
    want -= (2.0f64).ln() + 0.5 * LN2PI + ln_z_ls(); // the normal prior's normalising constant, truncated
    for x in [vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()], vec![(1.4f64).ln(), 0.1, -4.0, (0.05f64).ln()]] {
        let e = p.evaluate(&x, &o).unwrap();
        let got = e.cost() - e.nll;
        assert!((got - want).abs() <= 1e-10 * want.abs(), "{got} vs {want}");
    }
}

#[test]
fn every_row_against_central_differences() {
    let p = problem();
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Bdf] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, newton_tol: 1e-4, ..Default::default() };
        for (label, (e, j)) in [("8", p.jacobian::<8>(&x, &o).unwrap()), ("auto", p.jacobian_auto(&x, &o).unwrap())] {
            let n = p.n_x();
            let rows = e.residuals.len();
            assert_eq!(j.len(), rows * n);
            for k in 0..n {
                let h = 1e-5;
                let (mut a, mut b) = (x.clone(), x.clone());
                a[k] += h;
                b[k] -= h;
                let ra = p.evaluate(&a, &tight()).unwrap().residuals;
                let rb = p.evaluate(&b, &tight()).unwrap().residuals;
                // each block of rows on its own: data, scale, prior
                let nm = p.n_measurements();
                for (block, range) in [("data", 0..nm), ("scale", nm..nm + p.n_scale_rows()), ("prior", nm + p.n_scale_rows()..rows)] {
                    let (mut num, mut den) = (0.0f64, 0.0f64);
                    for i in range {
                        let f = (ra[i] - rb[i]) / (2.0 * h);
                        num += (j[i * n + k] - f).powi(2);
                        den += f * f;
                    }
                    if den == 0.0 {
                        assert!(num == 0.0, "{} {label} {block} column {k}: FD 0, Jacobian {num:e}", m.name());
                        continue;
                    }
                    let rel = (num / den).sqrt();
                    assert!(rel < 1e-6, "{} {label} {block} column {k}: {rel:e}", m.name());
                }
            }
        }
    }
}

/// central-difference gradient of nll at x
fn nll_gradient(p: &Problem, x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|k| {
            let h = 1e-5;
            let (mut a, mut b) = (x.to_vec(), x.to_vec());
            a[k] += h;
            b[k] -= h;
            (p.evaluate(&a, &tight()).unwrap().nll - p.evaluate(&b, &tight()).unwrap().nll) / (2.0 * h)
        })
        .collect()
}

#[test]
fn fits_end_at_a_stationary_point_of_nll() {
    let p = problem();
    // tight tolerances: the cost carries the offsets ½ Σ c (900 here), so a relative ftol stops earlier than on nll
    let base = FitOptions {
        sim: SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() },
        ftol: 1e-14,
        xtol: 1e-14,
        gtol: 1e-12,
        ..Default::default()
    };
    let x0 = [(3.0f64).ln(), 2.0, -1.0, (0.5f64).ln()];
    let mut costs = vec![];
    for opt in [Optimizer::Ptrf, Optimizer::Trf] {
        let o = FitOptions { optimizer: opt, ..base.clone() };
        let r = fit_start(&p, &x0, &o);
        eprintln!("{opt:?}: {} cost {:.15e} nll {:.15e} x {:?}", r.termination, r.cost, r.nll, r.x);
        assert!(r.converged, "{opt:?}: {}", r.termination);
        let g = nll_gradient(&p, &r.x);
        let scale = p.evaluate(&r.x, &tight()).unwrap().nll.abs().max(1.0);
        for (k, gk) in g.iter().enumerate() {
            assert!(gk.abs() <= 1e-5 * scale, "{opt:?}: d nll / d x{k} = {gk:e}");
        }
        // the noise moved off its start: the fit estimates it
        assert!((r.x[2] - x0[2]).abs() > 0.5, "{:?}", r.x);
        costs.push((r.cost, r.nll));
    }
    let ((c0, n0), (c1, n1)) = (costs[0], costs[1]);
    assert!((c0 - c1).abs() <= 1e-8 * c0 && (n0 - n1).abs() <= 1e-8 * n0.abs(), "{costs:?}");
}

#[test]
fn laplace_refuses_noise_that_varies() {
    let p = problem();
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    let err = pkt_fit::laplace::laplace(&p, &x, &tight(), pkt_fit::laplace::DEFAULT_RANK_TOLERANCE).unwrap_err();
    assert!(err.to_string().contains("unsupported") && err.to_string().contains("noise depends on"), "{err}");
}

#[test]
fn fixed_noise_has_no_scale_rows() {
    // every noise a number or a fixed parameter: no scale row, the residual count of before
    let mut doc = document();
    for (i, o) in doc["model"]["observables"].as_array_mut().unwrap().iter_mut().enumerate() {
        o["noise"] = if i == 1 { json!("sb") } else { json!(0.07) };
    }
    doc["parameters"][3]["estimate"] = json!(false);
    let p = Problem::from_json(&doc.to_string()).unwrap();
    assert_eq!(p.n_scale_rows(), 0);
    assert_eq!(p.n_residuals(), p.n_measurements() + 1);
    let e = p.evaluate(&[(0.6f64).ln(), 0.4, -2.5], &tight()).unwrap();
    assert_eq!(e.scale_cost, 0.0);
    assert_eq!(e.cost().to_bits(), (e.data_cost + e.prior_cost).to_bits());
}
