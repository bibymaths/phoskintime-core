//! [`Optimizer::Ess`]: the scatter search finds the optimum of the invented two-parameter problem of `tests/de.rs`
//! from a poor start, is deterministic in (seed, run), gives each start of a multistart its own run, holds
//! parameters and keeps to its evaluation budget.
use pkt_fit::fit::{fit_start, fit_start_held, fit_starts, FitOptions, Optimizer};
use pkt_problem::problem::Problem;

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
fn ess_finds_the_optimum_and_is_deterministic() {
    let p = problem();
    let mut o = FitOptions { optimizer: Optimizer::Ess, ..FitOptions::default() };
    o.ess.seed = 5;
    o.ess.max_iterations = 20;
    let best = fit_start(&p, &[-0.15, -0.52], &FitOptions::default());
    let starts = vec![vec![1.9, -2.9]; 3];
    let key = |r: &pkt_fit::fit::StartResult| (r.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), r.cost.to_bits(), r.residual_evals);
    let one = fit_starts(&p, &starts, &o, 1);
    for r in &one {
        eprintln!("ess: {} {} cost {} nfev {}", r.status, r.termination, r.cost, r.residual_evals);
        assert!(r.converged, "{}: {}", r.status, r.termination);
        assert!(r.cost <= best.cost * (1.0 + 1e-6), "{} vs {}", r.cost, best.cost);
    }
    assert_eq!(one.iter().map(key).collect::<Vec<_>>(), fit_starts(&p, &starts, &o, 3).iter().map(key).collect::<Vec<_>>());
    let mut third = o.clone();
    third.ess.run = 2;
    assert_eq!(key(&fit_start(&p, &starts[0], &third)), key(&one[2]));
}

#[test]
fn ess_holds_parameters_and_keeps_its_budget() {
    let p = problem();
    let mut o = FitOptions { optimizer: Optimizer::Ess, max_nfev: 150, ..FitOptions::default() };
    o.ess.max_iterations = 1000;
    let r = fit_start(&p, &[0.0, 0.0], &o);
    // the budget is checked between iterations and gives each local search what is left: at most one iteration
    // (b (b - 1) children) and one local search past it
    assert!(r.residual_evals <= 150 + 90 + 200, "{}", r.residual_evals);
    let h = fit_start_held(&p, &[0.3, -0.52], &[0], &FitOptions { max_nfev: 0, ..o.clone() });
    assert_eq!(h.x[0], 0.3);
    assert!(h.cost.is_finite(), "{}", h.termination);
}
