//! Hierarchical fits (`FitOptions::inner`, G-07) on the invented problem of `pkt-problem/tests/hierarchical.rs`:
//! the profiled fit reaches the joint fit's optimum, with fewer optimizer parameters.
use pkt_fit::fit::{fit_start, FitOptions};
use pkt_problem::problem::Problem;
use pkt_sim::solver::SimOptions;

fn doc(extra_use: bool, prior_on_s: bool, log_offset: bool) -> String {
    let meas: Vec<String> = (1..=8)
        .flat_map(|t| {
            let t = f64::from(t) * 0.5;
            let a = (-0.6 * t).exp();
            [
                format!(r#"{{"observable":"o1","time":{t},"value":{}}}"#, 2.0 * a + 0.3 + 0.02 * (5.0 * t).sin()),
                format!(r#"{{"observable":"o2","time":{t},"value":{}}}"#, 0.7 * a * (1.0 + 0.03 * (3.0 * t).cos())),
            ]
        })
        .collect();
    let rate = if extra_use { r#"["*","k","A","s"]"# } else { r#"["*","k","A"]"# };
    let o2 = if log_offset { r#"["+",["*","c","A"],"b"]"# } else { r#"["*","c","A"]"# };
    let prior = if prior_on_s { r#"{"type":"normal","parameters":[1.0,1.0]}"# } else { "null" };
    let par = |id: &str, scale: &str, lo: f64, hi: f64, nom: f64, prior: &str| {
        format!(r#"{{"id":"{id}","scale":"{scale}","lower":{lo},"upper":{hi},"nominal":{nom},"estimate":true,"prior":{prior},"init_prior":null}}"#)
    };
    format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"h","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k","value":1.0}},{{"id":"s","value":1.0}},{{"id":"b","value":0.0}},{{"id":"sigma","value":1.0}},{{"id":"c","value":1.0}}],
  "discrete":[],"states":[{{"id":"A","initial":1.0}}],"assignments":[],"initial_assignments":[],
  "reactions":[{{"id":"r","rate":{rate},"stoichiometry":[["A",-1]]}}],"rate_rules":[],"events":[],
  "observables":[{{"id":"o1","math":["+",["*","s","A"],"b"],"transformation":"lin","noise":"sigma","distribution":"normal"}},
    {{"id":"o2","math":{o2},"transformation":"log","noise":0.05,"distribution":"normal"}}],"breakpoints":[]}},
"measurements":[{}],
"parameters":[{},{},{},{},{}]}}"#,
        meas.join(","),
        par("k", "log10", 0.001, 100.0, 0.0, "null"),
        par("s", "log10", 0.001, 100.0, 0.0, prior),
        par("b", "lin", -5.0, 5.0, 0.0, "null"),
        par("sigma", "log10", 0.0001, 10.0, 0.0, "null"),
        par("c", "log10", 0.001, 100.0, 0.0, "null")
    )
}

#[test]
fn profiled_fit_reaches_the_joint_optimum() {
    let p = Problem::from_json(&doc(false, false, false)).unwrap();
    let sim = SimOptions { rtol: 1e-10, atol: 1e-12, method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() };
    let base = FitOptions { sim, ftol: 1e-12, xtol: 1e-12, gtol: 1e-10, ..FitOptions::default() };
    let hier = FitOptions { inner: ["s", "b", "sigma", "c"].map(String::from).to_vec(), ..base.clone() };
    let x0 = [0.5, 0.5, 1.0, -0.5, 0.3];
    let joint = fit_start(&p, &x0, &base);
    let prof = fit_start(&p, &x0, &hier);
    eprintln!("joint: {} cost {} nfev {} njev {} x {:?}", joint.status, joint.cost, joint.residual_evals, joint.jacobian_evals, joint.x);
    eprintln!("prof:  {} cost {} nfev {} njev {} x {:?}", prof.status, prof.cost, prof.residual_evals, prof.jacobian_evals, prof.x);
    assert!(prof.converged, "{}", prof.termination);
    assert!(prof.cost <= joint.cost + 1e-8 * joint.cost.abs(), "{} vs {}", prof.cost, joint.cost);
    for (a, b) in prof.x.iter().zip(&joint.x) {
        assert!((a - b).abs() < 1e-4, "{:?} vs {:?}", prof.x, joint.x);
    }
    // refused with another optimizer
    let r = fit_start(&p, &x0, &FitOptions { optimizer: pkt_fit::fit::Optimizer::Trf, ..hier.clone() });
    assert_eq!(r.status, "failed");
}
