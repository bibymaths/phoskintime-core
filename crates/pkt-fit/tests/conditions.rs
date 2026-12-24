//! Several conditions and pre-equilibration in a problem (`conditions`, a measurement's `condition` and
//! `preequilibration`), on an invented model with closed forms: A' = kin u − k A, A(0) = 0.3, observable A.
//! Experiments: c1 (u = 2) pre-equilibrated in c_pre (u = 1), A = (kin/k)(2 − e^{−kt}); c2 (u = 3) after c_pre,
//! A = (kin/k)(3 − 2 e^{−kt}); c1 without pre-equilibration, A = 2kin/k + (0.3 − 2kin/k) e^{−kt}. Measurements of
//! the three are interleaved. Checks: residuals in measurement order against the closed forms, the Jacobian
//! against the analytic derivatives, a fit back to the truth, lanes, one condition without values equal to no
//! conditions, and the refusals.
use pkt_fit::fit::{fit_start, FitOptions};
use pkt_problem::problem::Problem;
use pkt_sim::solver::SimOptions;
use serde_json::{json, Value};

const KIN: f64 = 0.6;
const K: f64 = 0.4;

fn model() -> Value {
    json!({"format":"phoskintime-core-model/1","id":"cd","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.5},{"id":"k","value":0.5},{"id":"u","value":2.0}],"discrete":[],
        "states":[{"id":"A","initial":0.3}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r_in","rate":["*","kin","u"],"stoichiometry":[["A",1]]},
                     {"id":"r_out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"oA","math":"A","transformation":"lin","noise":0.1,"distribution":"normal"}],
        "breakpoints":[]})
}

/// the closed form of experiment `e` (0: c1 after c_pre, 1: c2 after c_pre, 2: c1 from A(0)) and its derivatives
/// in ln kin, ln k
fn exact(e: usize, kin: f64, k: f64, t: f64) -> (f64, f64, f64) {
    let x = (-k * t).exp();
    let (a, b) = match e {
        0 => (2.0, -1.0),
        1 => (3.0, -2.0),
        _ => (2.0, 0.0),
    };
    // A = (kin/k)(a + b x) + c x with c = 0.3 for experiment 2 (b = −a there, written out below)
    if e == 2 {
        let v = a * kin / k + (0.3 - a * kin / k) * x;
        let dkin = a * kin / k * (1.0 - x); // d/d ln kin
        let dk = -a * kin / k * (1.0 - x) - (0.3 - a * kin / k) * x * k * t; // d/d ln k
        return (v, dkin, dk);
    }
    let v = kin / k * (a + b * x);
    let dkin = v;
    let dk = -v + kin / k * (-b * x * k * t);
    (v, dkin, dk)
}

/// (experiment, time) of each measurement, interleaved
fn rows() -> Vec<(usize, f64)> {
    let mut r = vec![];
    for &t in &[0.0, 0.5, 1.0, 2.0, 4.0, 8.0] {
        for e in [1, 2, 0] {
            r.push((e, t));
        }
    }
    r
}

fn problem(data: bool, conds: Value, meas_of: &dyn Fn(usize) -> Value) -> Result<Problem, String> {
    let meas: Vec<Value> = rows()
        .iter()
        .map(|&(e, t)| {
            let y = if data { exact(e, KIN, K, t).0 * (1.0 + 0.01 * (t + e as f64).sin()) } else { exact(e, KIN, K, t).0 };
            let mut m = json!({"observable":"oA","time":t,"value":y});
            for (k, v) in meas_of(e).as_object().unwrap() {
                m[k] = v.clone();
            }
            m
        })
        .collect();
    let par = |id: &str| json!({"id":id,"scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,"prior":null,"init_prior":null});
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model(),"parameters":[par("kin"), par("k")],
        "measurements":meas,"t0":0.0,"conditions":conds,"preequilibration_tol":1e-12});
    Problem::from_json(&p.to_string()).map_err(|e| format!("{e}"))
}

fn conds() -> Value {
    json!([{"id":"c_pre","constants":{"u":1.0}},{"id":"c1","constants":{"u":2.0}},{"id":"c2","constants":{"u":3.0}}])
}

fn meas_of(e: usize) -> Value {
    match e {
        0 => json!({"condition":"c1","preequilibration":"c_pre"}),
        1 => json!({"condition":"c2","preequilibration":"c_pre"}),
        _ => json!({"condition":"c1"}),
    }
}

fn opts() -> SimOptions {
    SimOptions { rtol: 1e-11, atol: 1e-13, method: pkt_sim::rk::Method::KenCarp5, ..Default::default() }
}

#[test]
fn residuals_jacobian_and_a_fit() {
    let p = problem(false, conds(), &meas_of).unwrap();
    assert_eq!(p.experiments.len(), 3);
    // first appearance: c2 after c_pre, c1 from A(0), c1 after c_pre
    assert_eq!(p.experiments[0].condition.as_deref(), Some("c2"));
    assert!(p.experiments[1].preequilibration.is_none());
    let x = vec![KIN.ln(), K.ln()];
    let ev = p.evaluate(&x, &opts()).unwrap();
    let (_, jac) = p.jacobian::<2>(&x, &opts()).unwrap();
    let (mut wr, mut wj) = (0.0f64, 0.0f64);
    for (row, &(e, t)) in rows().iter().enumerate() {
        let (v, dkin, dk) = exact(e, KIN, K, t);
        // r = (y − h)/σ with y = h: 0; the Jacobian −dh/σ
        wr = wr.max(ev.residuals[row].abs() * 0.1 / v);
        wj = wj.max((jac[row * 2] + dkin / 0.1).abs() / (dkin / 0.1).abs().max(1.0));
        wj = wj.max((jac[row * 2 + 1] + dk / 0.1).abs() / (dk / 0.1).abs().max(1.0));
    }
    eprintln!("conditions: residuals {wr:.1e}, Jacobian {wj:.1e}");
    assert!(wr < 1e-8 && wj < 1e-7, "{wr:e} {wj:e}");
    // lanes: evaluate_lanes::<1> is evaluate
    let l = p.evaluate_lanes::<1>(&[[x[0]], [x[1]]], &opts()).unwrap();
    assert_eq!(l[0].as_ref().unwrap().residuals, ev.residuals);
    // a fit from elsewhere to the truth (noise-free data: cost 0)
    let fo = FitOptions { sim: opts(), ftol: 1e-12, xtol: 1e-12, gtol: 1e-12, ..FitOptions::default() };
    let r = fit_start(&p, &[0.3f64.ln(), 1.0f64.ln()], &fo);
    eprintln!("fit: {:?} cost {:e} ({})", r.x.iter().map(|v| v.exp()).collect::<Vec<_>>(), r.cost, r.termination);
    assert!(r.converged && (r.x[0].exp() - KIN).abs() < 1e-6 && (r.x[1].exp() - K).abs() < 1e-6);
    // with perturbed data the fit's cost is the closed-form least squares (finite and below the start's)
    let pd = problem(true, conds(), &meas_of).unwrap();
    let rd = fit_start(&pd, &[0.3f64.ln(), 1.0f64.ln()], &fo);
    assert!(rd.converged && rd.cost < pd.evaluate(&rd.x0, &opts()).unwrap().cost());
}

#[test]
fn one_condition_without_values_is_no_conditions() {
    // no conditions, one condition without values (named by the measurements or not): the same problem
    let a = problem(true, json!([]), &|_| json!({})).unwrap();
    let b = problem(true, json!([{"id":"c0","constants":{}}]), &|_| json!({})).unwrap();
    let c = problem(true, json!([{"id":"c0","constants":{}}]), &|_| json!({"condition":"c0"})).unwrap();
    let x = vec![KIN.ln(), K.ln()];
    let bits = |p: &Problem| p.evaluate(&x, &opts()).unwrap().residuals.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(bits(&a), bits(&c));
    let (_, ja) = a.jacobian::<2>(&x, &opts()).unwrap();
    let (_, jb) = b.jacobian::<2>(&x, &opts()).unwrap();
    assert_eq!(ja, jb);
}

#[test]
fn refusals() {
    let bad = |c: Value, m: &dyn Fn(usize) -> Value, why: &str| {
        let Err(e) = problem(false, c, m) else { panic!("accepted: {why}") };
        assert!(e.contains(why), "{e}");
    };
    bad(json!([{"id":"c1","constants":{"kin":1.0}}]), &|_| json!({"condition":"c1"}), "parameter of the table");
    bad(json!([{"id":"c1","constants":{"nope":1.0}}]), &|_| json!({"condition":"c1"}), "not a constant");
    bad(json!([{"id":"c1","constants":{}},{"id":"c1","constants":{}}]), &|_| json!({"condition":"c1"}), "twice");
    bad(conds(), &|_| json!({}), "names no condition");
    bad(conds(), &|_| json!({"condition":"c9"}), "not in the conditions");
    bad(conds(), &|_| json!({"condition":"c1","preequilibration":"c9"}), "not in the conditions");
    bad(json!([]), &|_| json!({"condition":"c1"}), "no conditions");
}

#[test]
fn conditions_and_initial_assignments_to_constants() {
    // u := 7 by an initial assignment: a condition setting u would be overwritten at the start (refused); with
    // v := u, a pre-equilibration changing u would leave v at its pre value (refused at the first simulation)
    let with_ia = |ia: Value, conds: Value, m: Value| {
        let mut md = model();
        md["constants"].as_array_mut().unwrap().push(json!({"id":"v","value":0.0}));
        md["initial_assignments"] = ia;
        let meas = vec![json!({"observable":"oA","time":1.0,"value":1.0,"condition":m["c"],"preequilibration":m["p"]})];
        let par = |id: &str| json!({"id":id,"scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,"prior":null,"init_prior":null});
        let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":md,"parameters":[par("kin"), par("k")],
            "measurements":meas,"t0":0.0,"conditions":conds});
        Problem::from_json(&p.to_string()).map_err(|e| format!("{e}"))
    };
    let Err(e) = with_ia(json!([{"target":"u","math":7.0}]), json!([{"id":"c1","constants":{"u":5.0}}]), json!({"c":"c1","p":null}))
    else {
        panic!("accepted a condition on a constant an initial assignment sets")
    };
    assert!(e.contains("initial assignment"), "{e}");
    let p = with_ia(
        json!([{"target":"v","math":"u"}]),
        json!([{"id":"c_pre","constants":{"u":1.0}},{"id":"c1","constants":{"u":3.0}}]),
        json!({"c":"c1","p":"c_pre"}),
    )
    .unwrap();
    let Err(e) = p.evaluate(&[0.5f64.ln(), 0.5f64.ln()], &opts()) else { panic!("evaluated") };
    assert!(format!("{e}").contains("initial assignment"), "{e}");
}
