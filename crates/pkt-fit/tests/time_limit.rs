//! [`FitOptions::max_seconds`], sbmlsim's `timeout` of a repeat (sbmlsim-core's `max_seconds`): a start out of time
//! keeps the point it reached and has the status `max_time`, not converged; 0 stops after the start's evaluation
//! (sbmlsim 0.84.0 reports such a run as `MaxTime`, `success` false, one evaluation, x = x0); no limit and an
//! infinite one are the fit without it, bit for bit. Invented problem: X' = k X^2.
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
fn a_start_out_of_time_is_max_time_and_keeps_its_point() {
    let p = problem();
    let x0 = [0.17f64.ln()];
    // (de does not start from x0: tests/de.rs)
    for opt in Optimizer::ALL.into_iter().filter(|&o| o != Optimizer::De) {
        let base = FitOptions { optimizer: opt, ..FitOptions::default() };
        let free = fit_start(&p, &x0, &base);
        // (L-BFGS-B's line search fails on this problem with or without a limit)
        assert!(free.converged || !matches!(opt, Optimizer::Ptrf | Optimizer::Trf), "{}: {} {}", opt.name(), free.status, free.termination);
        for limit in [f64::INFINITY, 1e9] {
            let r = fit_start(&p, &x0, &FitOptions { max_seconds: Some(limit), ..base.clone() });
            assert_eq!((r.status, r.x[0].to_bits(), r.cost.to_bits()), (free.status, free.x[0].to_bits(), free.cost.to_bits()), "{}", opt.name());
        }
        let out = fit_start(&p, &x0, &FitOptions { max_seconds: Some(0.0), ..base });
        assert_eq!(out.status, "max_time", "{}: {}", opt.name(), out.termination);
        assert!(!out.converged && out.cost.is_finite(), "{}: cost {}", opt.name(), out.cost);
        assert!(!free.converged || out.cost > free.cost, "{}: cost {} {}", opt.name(), out.cost, free.cost);
        assert_eq!(out.x, x0, "{}", opt.name());
        assert_eq!(out.residual_evals, 1, "{}", opt.name());
    }
}
