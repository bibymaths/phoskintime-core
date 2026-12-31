//! Linearly implicit Euler extrapolation (`Compiled::simulate_extrapolated`, G-16) on invented models: accurate
//! against a tight KenCarp5 reference on Robertson's stiff problem and on a chain of blocks, the same bits for any
//! number of threads, fewer steps with more rows at a tight tolerance, and the refusals.
use pkt_sim::extrapolation::ExtrapolationOptions;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn robertson() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"rob","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.04},{"id":"k2","value":3e7},{"id":"k3","value":1e4}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1],["C",1]]},
                     {"id":"r3","rate":["*","k3","B","C"],"stoichiometry":[["B",-1],["C",-1],["A",1],["C",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

/// A -> B -> C -> D, each its own block, with a time-dependent source of A
fn chain() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"ch","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":2.0},{"id":"vm","value":1.5},{"id":"km","value":0.3},{"id":"k3","value":40.0}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0},{"id":"D","initial":0.0}],
        "assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r0","rate":["*",0.5,["exp",["neg","time"]]],"stoichiometry":[["A",1]]},
                     {"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["/",["*","vm","B"],["+","km","B"]],"stoichiometry":[["B",-1],["C",1]]},
                     {"id":"r3","rate":["*","k3","C"],"stoichiometry":[["C",-1],["D",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

fn max_err(a: &[Vec<f64>], b: &[Vec<[f64; 1]>]) -> f64 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q[0]).abs())).fold(0.0, f64::max)
}

#[test]
fn extrapolation_is_accurate_on_stiff_and_blocked_models() {
    for (name, c, names, times) in [
        ("robertson", robertson(), vec!["A", "B", "C"], vec![0.0, 0.4, 4.0, 40.0, 400.0]),
        ("chain", chain(), vec!["A", "B", "C", "D"], vec![0.0, 0.5, 1.0, 3.0, 10.0]),
    ] {
        let sel: Vec<u32> = names.iter().map(|s| c.reg_of(s).unwrap()).collect();
        let rf = c.simulate::<1>(None, &times, &sel, &SimOptions { method: Method::KenCarp5, rtol: 1e-12, atol: 1e-14, ..Default::default() }).unwrap();
        for rtol in [1e-5, 1e-8] {
            let o = SimOptions { rtol, atol: rtol * 1e-4, max_steps: 1_000_000, ..Default::default() };
            let r = c.simulate_extrapolated(None, &times, &sel, &o, ExtrapolationOptions::default()).unwrap();
            let err = max_err(&r.values, &rf.values);
            eprintln!("{name} rtol {rtol:e}: max err {err:.2e} steps {} rejected {}", r.steps, r.rejected);
            assert!(err < 100.0 * rtol, "{name} rtol {rtol}: {err}");
        }
    }
}

#[test]
fn threads_give_the_same_bits() {
    let c = chain();
    let sel: Vec<u32> = ["A", "B", "C", "D"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let times = [0.0, 1.0, 10.0];
    let o = SimOptions { rtol: 1e-8, atol: 1e-12, ..Default::default() };
    let one = c.simulate_extrapolated(None, &times, &sel, &o, ExtrapolationOptions { order: 7, threads: 1 }).unwrap();
    for th in [2, 3, 0] {
        let r = c.simulate_extrapolated(None, &times, &sel, &o, ExtrapolationOptions { order: 7, threads: th }).unwrap();
        assert_eq!(r.steps, one.steps);
        for (a, b) in r.values.iter().flatten().zip(one.values.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits(), "threads {th}");
        }
    }
}

#[test]
fn more_rows_take_fewer_steps_at_a_tight_tolerance() {
    let c = robertson();
    let sel = [c.reg_of("A").unwrap()];
    let times = [0.0, 40.0];
    let o = SimOptions { rtol: 1e-10, atol: 1e-14, max_steps: 10_000_000, ..Default::default() };
    let steps: Vec<usize> = [2, 4, 8]
        .iter()
        .map(|&k| c.simulate_extrapolated(None, &times, &sel, &o, ExtrapolationOptions { order: k, threads: 1 }).unwrap().steps)
        .collect();
    eprintln!("steps for 2, 4, 8 rows: {steps:?}");
    assert!(steps[0] > steps[1] && steps[1] > steps[2], "{steps:?}");
}

#[test]
fn refusals() {
    let c = robertson();
    let sel = [c.reg_of("A").unwrap()];
    assert!(c.simulate_extrapolated(None, &[0.0, 1.0], &sel, &SimOptions::default(), ExtrapolationOptions { order: 1, threads: 1 }).is_err());
    let ev = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"e","source":{"sbml_sha256":"0"},"constants":[],"discrete":[],
        "states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{"target":"X","math":["neg","X"]}],
        "events":[{"id":"e","trigger":["lt","X",0.5],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,"assignments":[{"target":"X","math":1}]}],
        "observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    assert!(ev.simulate_extrapolated(None, &[0.0, 1.0], &[ev.reg_of("X").unwrap()], &SimOptions::default(), ExtrapolationOptions::default()).is_err());
}
