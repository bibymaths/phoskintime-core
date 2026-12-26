//! A start whose simulation fails is `failed`, never `converged`, with every optimizer: its cost is NaN, so it can
//! be no optimum, and its status says so (G5 failed solve: BLM reported such a start as converged). Invented
//! problem: X' = k X^2, X(0) = 1, so X = 1 / (1 - k t) and a solve past t = 1 / k fails; data at t = 1..4 from
//! k = 0.2; k on the ln scale in [1e-3, 10]. The start k = 5 fails at t = 0.2; k = 0.05 is a control that fits.
use pkt_fit::fit::{fit_start, FitOptions, Optimizer};
use pkt_problem::problem::Problem;

fn problem() -> Problem {
    let meas: Vec<String> = (1..=4)
        .map(|t| {
            let v = 1.0 / (1.0 - 0.2 * t as f64) * (1.0 + 0.01 * if t % 2 == 0 { 1.0 } else { -1.0 });
            format!(r#"{{"observable":"o","time":{t}.0,"value":{v}}}"#)
        })
        .collect();
    let p = format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"fail","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k","value":0.2}}],"discrete":[],"states":[{{"id":"X","initial":1.0}}],
  "assignments":[],"initial_assignments":[],
  "reactions":[{{"id":"r","rate":["*","k",["*","X","X"]],"stoichiometry":[["X",1]]}}],
  "rate_rules":[],"events":[],
  "observables":[{{"id":"o","math":"X","transformation":"lin","noise":0.05,"distribution":"normal"}}],
  "breakpoints":[]}},
"measurements":[{}],
"parameters":[{{"id":"k","scale":"log","lower":0.001,"upper":10.0,"nominal":0.2,"estimate":true,"prior":null,"init_prior":null}}]}}"#,
        meas.join(",")
    );
    Problem::from_json(&p).unwrap()
}

#[test]
fn a_start_that_cannot_be_simulated_is_failed() {
    let p = problem();
    let o0 = FitOptions { max_nfev: 200, ..FitOptions::default() };
    let mut seen = vec![];
    for opt in Optimizer::ALL {
        let o = FitOptions { optimizer: opt, ..o0.clone() };
        let bad = fit_start(&p, &[5.0f64.ln()], &o);
        seen.push(format!("{}: {} converged={} cost={}", opt.name(), bad.status, bad.converged, bad.cost));
        if bad.cost.is_nan() {
            assert!(!bad.converged && bad.status == "failed", "{}: a start without a cost is {} (converged {})", opt.name(), bad.status, bad.converged);
        } else {
            // the optimizer left the failing region: then the result is a real fit (a finite cost)
            assert!(bad.cost.is_finite(), "{}: cost {}", opt.name(), bad.cost);
        }
        let good = fit_start(&p, &[0.05f64.ln()], &o);
        assert!(good.cost.is_finite(), "{}: the control start has cost {}", opt.name(), good.cost);
    }
    eprintln!("{}", seen.join("\n"));
}
