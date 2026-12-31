//! `Problem::gradient_adjoint` (G-08) against `Jᵀ r` of the forward-sensitivity Jacobian, on the invented problem of
//! `tests/hierarchical.rs` (an estimated noise: scale rows; a normal prior on s), with the three adjoints.
use pkt_problem::problem::Problem;
use pkt_sim::adjoint::{Adjoint, Checkpoint};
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
fn adjoint_gradient_is_jt_r() {
    let p = Problem::from_json(&doc(false, true, false)).unwrap();
    let o = SimOptions { rtol: 1e-11, atol: 1e-13, method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() };
    let x = [-0.2, 0.25, 0.3, -1.5, -0.1];
    let (e, j) = p.jacobian_auto(&x, &o).unwrap();
    let n = x.len();
    let jtr: Vec<f64> = (0..n).map(|k| e.residuals.iter().enumerate().map(|(i, r)| j[i * n + k] * r).sum()).collect();
    let scale = jtr.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    for m in [Adjoint::Discrete(Checkpoint::All), Adjoint::Discrete(Checkpoint::Bisection), Adjoint::Interpolated] {
        let (ea, g) = p.gradient_adjoint(&x, &o, m).unwrap();
        assert_eq!(ea.cost().to_bits(), e.cost().to_bits(), "{m:?}");
        let err = g.iter().zip(&jtr).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / scale;
        eprintln!("{m:?}: max rel err {err:.2e}");
        assert!(err < 1e-6, "{m:?}: {g:?} vs {jtr:?}");
    }
}
