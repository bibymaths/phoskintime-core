//! [`Optimizer::De`]: finds the optimum of an invented problem with two local parameters, is the same for any number
//! of threads, gives each start of a multistart its own run, and respects held parameters.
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
fn de_finds_the_optimum_for_any_number_of_threads() {
    let p = problem();
    let mut o = FitOptions { optimizer: Optimizer::De, ..FitOptions::default() };
    o.de.seed = 3;
    let best = fit_start(&p, &[-0.15, -0.52], &FitOptions::default());
    let starts = vec![vec![0.0, 0.0]; 8];
    let key = |r: &pkt_fit::fit::StartResult| {
        (r.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), r.cost.to_bits(), r.residual_evals, r.jacobian_evals, r.status)
    };
    let one: Vec<_> = fit_starts(&p, &starts, &o, 1);
    for r in &one {
        assert!(r.converged, "{}: {}", r.status, r.termination);
        assert!(r.cost <= best.cost * (1.0 + 1e-6), "{} vs {}: {}", r.cost, best.cost, r.termination);
    }
    for threads in [3, 8] {
        let other = fit_starts(&p, &starts, &o, threads);
        assert_eq!(one.iter().map(key).collect::<Vec<_>>(), other.iter().map(key).collect::<Vec<_>>());
    }
    // start k of the multistart is run k; runs differ
    let mut third = o.clone();
    third.de.run = 2;
    assert_eq!(key(&fit_start(&p, &starts[0], &third)), key(&one[2]));
    assert_ne!(key(&one[0]), key(&one[1]));
}

#[test]
fn de_holds_parameters_and_stops_at_its_caps() {
    let p = problem();
    let mut o = FitOptions { optimizer: Optimizer::De, ..FitOptions::default() };
    let held = fit_start_held(&p, &[0.0, -0.5], &[1], &o);
    assert_eq!(held.x[1].to_bits(), (-0.5f64).to_bits(), "{}", held.termination);
    assert!(held.converged);

    o.de.max_generations = 1;
    o.de.polish = false;
    let capped = fit_start(&p, &[0.0, 0.0], &o);
    // the first population and one generation, 5 members per parameter
    assert_eq!((capped.status, capped.residual_evals, capped.jacobian_evals), ("limit", 20, 0), "{}", capped.termination);
    o.max_seconds = Some(0.0);
    let late = fit_start(&p, &[0.0, 0.0], &o);
    assert_eq!((late.status, late.converged), ("max_time", false), "{}", late.termination);
    // no polish out of time: the first population only
    o.de.polish = true;
    let late = fit_start(&p, &[0.0, 0.0], &o);
    assert_eq!((late.residual_evals, late.jacobian_evals), (10, 0), "{}", late.termination);

    o.de.cr = 2.0;
    assert_eq!(fit_start(&p, &[0.0, 0.0], &o).status, "failed");
}

/// A generation's members simulated together in lanes give the bits of one at a time: the fit's point, cost, counts
/// and termination, with failed simulations among the members too.
#[test]
fn de_lanes_change_no_bit() {
    let p = problem();
    let mut o = FitOptions { optimizer: Optimizer::De, ..FitOptions::default() };
    o.de.seed = 3;
    o.de.popsize = 13; // 26 members: three batches of 8 and two alone
    let key = |r: &pkt_fit::fit::StartResult| {
        (r.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), r.cost.to_bits(), r.residual_evals, r.jacobian_evals,
         r.failed_simulations, r.iterations, r.termination.clone())
    };
    let starts = vec![vec![0.0, 0.0]; 3];
    // the default, then a step cap which the fast members pass
    for max_steps in [o.sim.max_steps, 60] {
        o.sim.max_steps = max_steps;
        o.de.lanes = 1;
        let alone: Vec<_> = fit_starts(&p, &starts, &o, 1).iter().map(key).collect();
        assert_eq!(max_steps == 60, alone.iter().any(|k| k.4 > 0), "failed simulations at {max_steps} steps");
        for lanes in [2, 4, 8] {
            o.de.lanes = lanes;
            for threads in [1, 3] {
                let got: Vec<_> = fit_starts(&p, &starts, &o, threads).iter().map(key).collect();
                assert_eq!(alone, got, "lanes {lanes}, {threads} threads, {max_steps} steps");
            }
        }
    }
    o.de.lanes = 3;
    assert_eq!(fit_start(&p, &[0.0, 0.0], &o).status, "failed");
}

/// A generation evaluated across threads gives the same trajectory: point, cost, counts, failures and termination,
/// for one fit with its own threads and for a multistart's spare ones.
#[test]
fn de_threads_change_no_bit() {
    let p = problem();
    let mut o = FitOptions { optimizer: Optimizer::De, ..FitOptions::default() };
    o.de.seed = 3;
    o.de.popsize = 13;
    let key = |r: &pkt_fit::fit::StartResult| {
        (r.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), r.cost.to_bits(), r.residual_evals, r.jacobian_evals,
         r.failed_simulations, r.iterations, r.termination.clone())
    };
    let starts = vec![vec![0.0, 0.0]; 2];
    for (max_steps, lanes) in [(o.sim.max_steps, 1), (60, 1), (60, 4)] {
        o.sim.max_steps = max_steps;
        o.de.lanes = lanes;
        o.de.threads = 1;
        let alone = key(&fit_start(&p, &starts[0], &o));
        assert_eq!(max_steps == 60, alone.4 > 0, "failed simulations at {max_steps} steps");
        for threads in [4, 8, 16] {
            o.de.threads = threads;
            assert_eq!(alone, key(&fit_start(&p, &starts[0], &o)), "{threads} threads, lanes {lanes}");
        }
        o.de.threads = 0;
        let few: Vec<_> = fit_starts(&p, &starts, &o, 1).iter().map(key).collect();
        for threads in [4, 8, 16] {
            let got: Vec<_> = fit_starts(&p, &starts, &o, threads).iter().map(key).collect();
            assert_eq!(few, got, "{threads} threads over 2 starts, lanes {lanes}");
        }
    }
}
