//! A state's rate `__d_<state>` as an output of `simulate` is the rate at the output time's own states and constants,
//! at t0 too: not a value left over from before the initial assignments, the steady-state start or the
//! pre-equilibration, or from the last solver stage. Invented models.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

/// -> A -> B ->; A(0) = a0 by an initial assignment, a = kin u a constant assignment.
fn model(extra: &str) -> Compiled {
    let text = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"rates","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k1","value":0.7}},{{"id":"k2","value":0.2}},{{"id":"u","value":2.0}},{{"id":"a0","value":2.0}}],
        "discrete":[],"states":[{{"id":"A","initial":null}},{{"id":"B","initial":0.1}}],
        "assignments":[{{"target":"drive","math":["*","kin","u"]}}],
        "initial_assignments":[{{"target":"A","math":"a0"}}],
        "reactions":[{{"id":"r0","rate":"drive","stoichiometry":[["A",1]]}},
                     {{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]}},
                     {{"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]{extra}}}"#
    );
    Compiled::from_json(&text).unwrap()
}

const TIMES: [f64; 5] = [0.0, 0.3, 1.0, 2.5, 6.0];
const SEL: [&str; 4] = ["A", "B", "__d_A", "__d_B"];

/// Every output row's rates are those of its own states under the constants then in force.
fn check<const W: usize>(c: &Compiled, o: &SimOptions, changes: &[(f64, Vec<(usize, [f64; W])>)], what: &str) {
    let sel: Vec<u32> = SEL.iter().map(|n| c.reg_of(n).unwrap()).collect();
    let cid = |n: &str| c.const_ids.iter().position(|s| s == n).unwrap();
    // lanes differ in k1
    let mut consts: Vec<[f64; W]> = [0.6, 0.7, 0.2, 2.0, 2.0].iter().map(|&v| [v; W]).collect();
    consts[cid("k1")] = std::array::from_fn(|q| 0.7 + 0.1 * q as f64);
    let r = c.simulate_changes::<W>(Some(&consts), changes, &TIMES, &sel, o).unwrap();
    for (row, &t) in r.values.iter().zip(&TIMES) {
        let mut now = consts.clone();
        for (tc, list) in changes {
            if *tc <= t {
                for &(i, v) in list {
                    now[i] = v;
                }
            }
        }
        let f = c.rhs::<W>(Some(&now), o.t0, t, &row[..2]).unwrap();
        for i in 0..2 {
            for q in 0..W {
                assert_eq!(row[2 + i][q].to_bits(), f[i][q].to_bits(), "{what}: __d_{} at t = {t}, lane {q}: {} != {}",
                           SEL[i], row[2 + i][q], f[i][q]);
            }
        }
    }
}

#[test]
fn rates_at_every_output_are_those_of_the_states_there() {
    let steady = r#","steady_state":{"t_hold":0.0,"tol":1e-10}"#;
    for m in [Method::Sdirk4, Method::KenCarp5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        let o = SimOptions { method: m, ..Default::default() };
        let pre = SimOptions { preequilibration: Some(PreEquilibration { constants: vec![(3, 1.0)], tol: 1e-10 }), ..o.clone() };
        let changes = [(1.0, vec![(1usize, [0.05; 4])])];
        check::<1>(&model(""), &o, &[], &format!("{m:?} initial assignment"));
        check::<4>(&model(""), &o, &changes, &format!("{m:?} initial assignment, timed change"));
        check::<4>(&model(steady), &o, &[], &format!("{m:?} steady-state start"));
        check::<4>(&model(""), &pre, &changes, &format!("{m:?} pre-equilibration"));
    }
}

/// A rate output does not change the trajectory, and a set given as `y0` has its rates at y0.
#[test]
fn rate_outputs_leave_the_run_unchanged_and_follow_y0() {
    let c = model("");
    let o = SimOptions::default();
    let reg = |n: &str| c.reg_of(n).unwrap();
    let a = c.simulate::<1>(None, &TIMES, &[reg("A"), reg("B")], &o).unwrap();
    let b = c.simulate::<1>(None, &TIMES, &[reg("A"), reg("B"), reg("__d_B"), reg("r1")], &o).unwrap();
    for (x, y) in a.values.iter().zip(&b.values) {
        assert_eq!([x[0][0].to_bits(), x[1][0].to_bits()], [y[0][0].to_bits(), y[1][0].to_bits()]);
    }
    let r = c.simulate_from(None, &[], &[3.0, 5.0], &[0.0], &[reg("__d_A"), reg("__d_B")], &o).unwrap();
    assert_eq!([r.values[0][0][0], r.values[0][1][0]], [0.6 * 2.0 - 0.7 * 3.0, 0.7 * 3.0 - 0.2 * 5.0]);
}

/// Derivatives of a rate are not built (the run records no rate registers): refused, as for reaction rates.
#[test]
fn derivatives_of_a_rate_are_refused() {
    let c = model("");
    let sel = [c.reg_of("__d_A").unwrap()];
    let e = c.jacobian_lanes::<2>(&[0.6, 0.7, 0.2, 2.0, 2.0], &[1], &TIMES, &sel, &SimOptions::default()).unwrap_err();
    assert!(e.to_string().contains("state rate"), "{e}");
}
