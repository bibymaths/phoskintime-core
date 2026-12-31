//! Fits with an adjoint gradient (`FitOptions::adjoint`, G-08) on the invented problem of `tests/de.rs`: L-BFGS-B and
//! TNC reach the optimum of their forward-gradient fits; refused with the least-squares optimizers.
use pkt_fit::fit::{fit_start, FitOptions, Optimizer};
use pkt_problem::problem::Problem;
use pkt_sim::adjoint::{Adjoint, Checkpoint};

fn problem() -> Problem {
    let meas: Vec<String> = (1..=6)
        .flat_map(|t| {
            let t = f64::from(t);
            let a = (-0.7 * t).exp();
            let b = 0.7 / (0.3 - 0.7) * ((-0.7 * t).exp() - (-0.3 * t).exp());
            [("oa", a), ("ob", b)].map(|(o, v)| format!(r#"{{"observable":"{o}","time":{t},"value":{}}}"#, v + 0.01 * (7.0 * t).sin()))
        })
        .collect();
    let par = |id: &str| format!(r#"{{"id":"{id}","scale":"log10","lower":0.001,"upper":100.0,"nominal":1.0,"estimate":true,"prior":null,"init_prior":null}}"#);
    let obs = |id: &str, x: &str| format!(r#"{{"id":"{id}","math":"{x}","transformation":"lin","noise":0.01,"distribution":"normal"}}"#);
    let p = format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"chain2","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k1","value":1.0}},{{"id":"k2","value":1.0}}],"discrete":[],
  "states":[{{"id":"A","initial":1.0}},{{"id":"B","initial":0.0}}],"assignments":[],"initial_assignments":[],
  "reactions":[{{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]}},
    {{"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}}],
  "rate_rules":[],"events":[],"observables":[{},{}],"breakpoints":[]}},
"measurements":[{}],"parameters":[{},{}]}}"#,
        obs("oa", "A"), obs("ob", "B"), meas.join(","), par("k1"), par("k2")
    );
    Problem::from_json(&p).unwrap()
}

#[test]
fn adjoint_fits_reach_the_forward_optimum() {
    let p = problem();
    let best = fit_start(&p, &[-0.15, -0.52], &FitOptions::default());
    for opt in [Optimizer::Lbfgsb, Optimizer::Tnc] {
        let base = FitOptions { optimizer: opt, ..FitOptions::default() };
        let fwd = fit_start(&p, &[0.3, 0.2], &base);
        for m in [Adjoint::Discrete(Checkpoint::All), Adjoint::Interpolated] {
            let adj = fit_start(&p, &[0.3, 0.2], &FitOptions { adjoint: Some(m), ..base.clone() });
            eprintln!("{} {m:?}: {} cost {} (forward {} {}, best {}) evals {}", opt.name(), adj.status, adj.cost, fwd.status, fwd.cost, best.cost, adj.residual_evals);
            assert!(adj.cost <= best.cost * (1.0 + 1e-6), "{} {m:?}: {} vs {}", opt.name(), adj.cost, best.cost);
        }
    }
    let r = fit_start(&p, &[0.3, 0.2], &FitOptions { adjoint: Some(Adjoint::Interpolated), ..FitOptions::default() });
    assert_eq!(r.status, "failed");
}
