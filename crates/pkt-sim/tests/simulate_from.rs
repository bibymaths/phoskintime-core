//! `Compiled::simulate_from` (a start state given by the caller) on an invented model: the default start gives the
//! bits of `simulate`, initial assignments of constants read the given states (reaction rates too), a state's own
//! initial assignment and a steady-state start are replaced, and the input checks.
use pkt_sim::solver::{Compiled, SimOptions};

/// A -> B ->; A(0) = a0 by an initial assignment, tot = A(0) + B(0) by another one.
fn model(extra: &str) -> Compiled {
    let text = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"y0","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k1","value":0.7}},{{"id":"k2","value":0.2}},{{"id":"a0","value":2.0}},{{"id":"tot","value":null}}],
        "discrete":[],"states":[{{"id":"A","initial":null}},{{"id":"B","initial":0.1}}],
        "assignments":[{{"target":"total","math":["+","A","B"]}}],
        "initial_assignments":[{{"target":"A","math":"a0"}},{{"target":"tot","math":["+","A","B"]}}],
        "reactions":[{{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]}},
                     {{"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]{extra}}}"#
    );
    Compiled::from_json(&text).unwrap()
}

const TIMES: [f64; 4] = [0.0, 0.5, 2.0, 6.0];

fn bits(v: &[Vec<[f64; 1]>]) -> Vec<u64> {
    v.iter().flatten().map(|x| x[0].to_bits()).collect()
}

fn regs(c: &Compiled, names: &[&str]) -> Vec<u32> {
    names.iter().map(|n| c.reg_of(n).unwrap()).collect()
}

#[test]
fn the_default_start_gives_the_bits_of_simulate() {
    let c = model("");
    let o = SimOptions::default();
    for names in [["A", "B", "tot"], ["A", "r1", "total"]] {
        let sel = regs(&c, &names);
        let a = c.simulate::<1>(None, &TIMES, &sel, &o).unwrap();
        let b = c.simulate_from(None, &[], &[2.0, 0.1], &TIMES, &sel, &o).unwrap();
        assert_eq!(bits(&a.values), bits(&b.values), "{names:?}");
    }
}

#[test]
fn the_given_states_are_the_start() {
    let c = model("");
    let o = SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() };
    let sel = regs(&c, &["A", "B", "tot", "total", "r1"]);
    let r = c.simulate_from(None, &[], &[0.5, 1.5], &TIMES, &sel, &o).unwrap();
    assert_eq!(r.values[0].iter().map(|v| v[0]).collect::<Vec<_>>(), [0.5, 1.5, 2.0, 2.0, 0.7 * 0.5]);
    for (row, &t) in r.values.iter().zip(&TIMES) {
        let a = 0.5 * (-0.7 * t).exp();
        assert!((row[0][0] - a).abs() < 1e-8, "A({t})");
        assert!((row[4][0] - 0.7 * a).abs() < 1e-8, "r1({t})");
    }
}

#[test]
fn a_steady_state_start_is_not_run() {
    let c = model(r#","steady_state":{"t_hold":0.0,"tol":1e-10}"#);
    let sel = regs(&c, &["A", "B"]);
    let r = c.simulate_from(None, &[], &[5.0, 6.0], &[0.0], &sel, &SimOptions::default()).unwrap();
    assert_eq!(r.values[0].iter().map(|v| v[0]).collect::<Vec<_>>(), [5.0, 6.0]);
}

#[test]
fn input_checks() {
    let c = model("");
    let sel = regs(&c, &["A"]);
    let o = SimOptions::default();
    for y0 in [vec![1.0], vec![1.0, f64::NAN], vec![1.0, 2.0, 3.0]] {
        assert!(c.simulate_from(None, &[], &y0, &TIMES, &sel, &o).is_err(), "{y0:?}");
    }
    let pre = SimOptions {
        preequilibration: Some(pkt_sim::solver::PreEquilibration { constants: vec![(0, 1.0)], tol: 1e-8 }),
        ..Default::default()
    };
    assert!(c.simulate_from(None, &[], &[1.0, 1.0], &TIMES, &sel, &pre).is_err());
}
