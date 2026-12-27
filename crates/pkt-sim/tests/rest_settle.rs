//! `rest_settle` (ACCEPTANCE.md, 2026-12-27 G1 steady_state_all, owner approval): how the rest state of a model
//! whose initial assignments set constants is settled. Invented models.
//!
//! - `slow`: x0 := A, A' = kin − k A (A/x0)^p: the fixed point iteration contracts by p / (p + 1) per solve
//!   (A_{n+1}^{p+1} = (kin/k) A_n^p); the rest state is A = kin/k. p = 19: 0.95 per round.
//! - `coupled`: two such pairs feeding each other, in two blocks; a conserved cycle with x0 := S0; the random models
//!   of `common`.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};
use pkt_sim::steady::{RestSettle, SteadyInfo};

mod common;

const NEW: [RestSettle; 2] = [RestSettle::Anderson, RestSettle::Newton];
const TOL: f64 = 1e-8;

/// kin, k, x0, p are constants 0..4; A starts at `a0`; B' = A − B.
fn slow(a0: f64, p: f64) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"slow","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"x0","value":0.0}},{{"id":"p","value":{p}}}],
        "discrete":[],"states":[{{"id":"A","initial":{a0}}},{{"id":"B","initial":0.1}}],"assignments":[],
        "initial_assignments":[{{"target":"x0","math":"A"}}],
        "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","x0"],"p"]]],"stoichiometry":[["A",-1]]}},
                     {{"id":"r_b","rate":["-","A","B"],"stoichiometry":[["B",1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{{"t_hold":0.0,"tol":{TOL}}}}}"#
    ))
    .unwrap()
}

/// Two assignments, x0 := A and z0 := C + A (through an assignment), C's inflow read from A: two blocks, a coupled
/// fixed point.
fn coupled(a0: f64) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"cpl","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"x0","value":0.0}},{{"id":"z0","value":0.0}}],
        "discrete":[],"states":[{{"id":"A","initial":{a0}}},{{"id":"C","initial":0.2}}],
        "assignments":[{{"target":"u","math":["/","x0",["+",1.0,"x0"]]}}],
        "initial_assignments":[{{"target":"x0","math":"A"}},{{"target":"z0","math":["+","C",["*",0.5,"A"]]}}],
        "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","x0"],4.0]]],"stoichiometry":[["A",-1]]}},
                     {{"id":"c_in","rate":["*","u","A"],"stoichiometry":[["C",1]]}},
                     {{"id":"c_out","rate":["*","C",["pow",["/","C","z0"],3.0]],"stoichiometry":[["C",-1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{{"t_hold":0.0,"tol":{TOL}}}}}"#
    ))
    .unwrap()
}

/// S0 <-> S1 <-> S2 <-> S0 (a conserved total), x0 := S0 read by the first forward rate k0 S0 (S0 / x0)^p. At the
/// self-consistent rest S0 = a, S1 = k0 a / (kb + k1) = 2a, S2 = k1 S1 / kb = 14a/3: a = 2.4 / (1 + 2 + 14/3).
fn cycle(p: f64) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"cyc","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"x0","value":0.0}},{{"id":"k0","value":2.0}},{{"id":"kb","value":0.3}},{{"id":"k1","value":0.7}}],
        "discrete":[],
        "states":[{{"id":"S0","initial":2.0}},{{"id":"S1","initial":0.1}},{{"id":"S2","initial":0.3}}],"assignments":[],
        "initial_assignments":[{{"target":"x0","math":"S0"}}],
        "reactions":[
          {{"id":"f0","rate":["*","k0",["*","S0",["pow",["/","S0","x0"],{p}]]],"stoichiometry":[["S0",-1],["S1",1]]}},
          {{"id":"b0","rate":["*","kb","S1"],"stoichiometry":[["S1",-1],["S0",1]]}},
          {{"id":"f1","rate":["*","k1","S1"],"stoichiometry":[["S1",-1],["S2",1]]}},
          {{"id":"f2","rate":["*","kb","S2"],"stoichiometry":[["S2",-1],["S0",1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{{"t_hold":0.0,"tol":{TOL}}}}}"#
    ))
    .unwrap()
}

fn rest<const W: usize>(c: &Compiled, cs: Option<&[[f64; W]]>, s: RestSettle) -> (Vec<[f64; W]>, SteadyInfo<W>) {
    c.rest_state_with::<W>(cs, 0.0, s).unwrap()
}

#[test]
fn a_slow_fixed_point_does_not_settle_and_the_new_methods_do() {
    for a0 in [20.0, 0.05] {
        let c = slow(a0, 19.0);
        let (_, info) = rest::<1>(&c, None, RestSettle::FixedPoint);
        assert!(!info.accepted[0]);
        assert!(info.reason[0].as_ref().unwrap().contains("did not settle in 50 solves"), "{:?}", info.reason);
        for s in NEW {
            let (y, info) = rest::<1>(&c, None, s);
            assert!(info.accepted[0], "{s:?} a0 {a0}: {:?}", info.reason);
            // the acceptance: the residual at its own initial assignments (x0 = A), the states, stability
            assert!((0.6 - 0.4 * y[0][0]).abs() <= TOL && (y[0][0] - y[1][0]).abs() <= TOL, "{s:?}: {y:?}");
            assert!(info.min_state[0] >= -TOL && info.max_real_eigenvalue[0] < 0.0, "{s:?}");
            // a change at the rest state's precision leaves an error of at most 1 / (1 - 0.95) of it
            assert!((y[0][0] - 1.5).abs() <= 20.0 * (1e-4 * TOL + 1e-12 * 1.5), "{s:?}: {:e}", y[0][0] - 1.5);
            // the run from it and the sensitivities of the settled state: dA/dkin = 1/k, dA/dk = -kin/k^2
            let o = SimOptions { rtol: 1e-10, atol: 1e-12, method: Method::KenCarp5, rest_settle: s, ..Default::default() };
            let a = c.reg_of("A").unwrap();
            let (out, d) = c.jacobian_lanes::<2>(&[0.6, 0.4, 0.0, 19.0], &[0, 1], &[0.0, 2.0], &[a], &o).unwrap();
            for i in 0..2 {
                assert!((out[i][0] - 1.5).abs() < 1e-9, "{s:?}");
                assert!((d[i][0][0] - 2.5).abs() < 1e-6 && (d[i][0][1] + 3.75).abs() < 1e-6, "{s:?}: {:?}", d[i][0]);
            }
        }
    }
}

#[test]
fn where_the_fixed_point_settles_the_new_methods_reach_its_state() {
    let mut models = vec![("cycle".to_string(), cycle(2.0))];
    for (a0, p) in [(20.0, 1.0), (0.05, 3.0), (5.0, 6.0)] {
        models.push((format!("slow {a0} {p}"), slow(a0, p)));
    }
    for a0 in [0.05, 1.0, 9.0] {
        models.push((format!("coupled {a0}"), coupled(a0)));
    }
    for seed in 0..300u64 {
        let (json, _) = common::model(seed, true);
        if !json.contains(r#""initial_assignments":[{"#) {
            continue;
        }
        let json = json.strip_suffix('}').unwrap().to_string() + r#","steady_state":{"t_hold":0.0,"tol":1e-8}}"#;
        models.push((format!("random {seed}"), Compiled::from_json(&json).unwrap()));
    }
    let (mut settled, mut random) = (0, 0);
    let mut apart = vec![];
    for (name, c) in &models {
        let (y0, i0) = rest::<1>(c, None, RestSettle::FixedPoint);
        if !i0.accepted[0] {
            continue;
        }
        settled += 1;
        random += usize::from(name.starts_with("random"));
        for s in NEW {
            let (y, info) = rest::<1>(c, None, s);
            assert!(info.accepted[0], "{name} {s:?}: {:?}", info.reason);
            // in units of the rest state's precision, 1e-4 tol + 1e-12 |y|
            let worst = y0
                .iter()
                .zip(&y)
                .map(|(x, y)| (x[0] - y[0]).abs() / (1e-4 * TOL + 1e-12 * x[0].abs()))
                .fold(0.0f64, f64::max);
            if !(worst <= 1.0) {
                eprintln!("apart: {name} {s:?}: {worst:.1} x the precision");
                apart.push(name.clone());
                // still within 1e-6, the G1 rule's relative tolerance
                assert!(y0.iter().zip(&y).all(|(x, y)| (x[0] - y[0]).abs() <= 1e-6), "{name} {s:?}");
            }
        }
    }
    apart.dedup();
    eprintln!("{settled} of {} models settle by the fixed point ({random} random)", models.len());
    assert!(settled >= 40 && random >= 30, "{settled} {random}");
    // ACCEPTANCE's clause (within 1e-4 tol + 1e-12 |y| of the fixed point's state) is NOT met on these, where the
    // fixed point's own state is not determined that finely:
    // - cycle: its 50 rounds end at a change of 4e-11, within tol but above the precision; the state is 7e-11 from
    //   the closed form, the new methods' states are on it (checked below);
    // - random 73, 106, 147, 166: a state rests at a double root (0); the fixed point's residual test stops at about
    //   2e-7, newton goes on to 1e-12;
    // - the others: 1 to 4 times the precision; a residual within 1e-4 tol places a state of a mode lambda only to
    //   1e-4 tol / |lambda|, |lambda| about 0.1 to 0.5 here.
    let recorded = ["cycle", "random 6", "random 40", "random 58", "random 73", "random 93", "random 106",
                    "random 123", "random 147", "random 166", "random 191", "random 210"];
    assert_eq!(apart, recorded);
    let a = 2.4 / (1.0 + 2.0 + 14.0 / 3.0);
    for s in NEW {
        let (y, _) = rest::<1>(&cycle(2.0), None, s);
        assert!((y[0][0] - a).abs() <= 1e-4 * TOL + 1e-12 * a, "{s:?}: {:e}", y[0][0] - a);
    }
}

#[test]
fn a_slow_conserved_cycle_keeps_its_total() {
    // contraction about 0.945 per round: the fixed point does not settle; the new methods keep S0 + S1 + S2 = 2.4
    let c = cycle(19.0);
    assert!(!rest::<1>(&c, None, RestSettle::FixedPoint).1.accepted[0]);
    let a = 2.4 / (1.0 + 2.0 + 14.0 / 3.0);
    for s in NEW {
        let (y, info) = rest::<1>(&c, None, s);
        assert!(info.accepted[0], "{s:?}: {:?}", info.reason);
        assert!((y.iter().map(|v| v[0]).sum::<f64>() - 2.4).abs() <= 1e-12, "{s:?}: {y:?}");
        assert!((y[0][0] - a).abs() <= 20.0 * (1e-4 * TOL + 1e-12 * a), "{s:?}: {:e}", y[0][0] - a);
    }
}

#[test]
fn initial_assignments_to_discrete_variables() {
    // d := A (a discrete variable), A' = kin - k A (A / d)^19: A = kin / k
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"disc","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4}],"discrete":[{"id":"d","value":0.0}],
        "states":[{"id":"A","initial":20.0}],"assignments":[],
        "initial_assignments":[{"target":"d","math":"A"}],
        "reactions":[{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]},
                     {"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","d"],19.0]]],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-8}}"#,
    )
    .unwrap();
    assert!(!rest::<1>(&c, None, RestSettle::FixedPoint).1.accepted[0]);
    for s in NEW {
        let (y, info) = rest::<1>(&c, None, s);
        assert!(info.accepted[0] && (y[0][0] - 1.5).abs() <= 1e-9, "{s:?}: {y:?} {:?}", info.reason);
    }
}

#[test]
fn every_lane_is_its_set_alone() {
    // lanes that settle at different rounds, one that the fixed point cannot settle (p = 19), one that never needs a
    // second method (p = 0: x0 is not felt)
    let c = slow(20.0, 1.0);
    let cs: Vec<[f64; 4]> = vec![[0.6, 0.9, 1.3, 0.2], [0.4, 0.7, 0.25, 1.1], [0.0; 4], [19.0, 3.0, 0.0, 60.0]];
    let m = coupled(3.0);
    let ms: Vec<[f64; 4]> = vec![[0.6, 0.9, 1.3, 0.2], [0.4, 0.7, 0.25, 1.1], [0.0; 4], [0.0; 4]];
    for s in RestSettle::ALL {
        for (c, cs) in [(&c, &cs), (&m, &ms)] {
            let (y4, i4) = rest::<4>(c, Some(cs), s);
            for q in 0..4 {
                let c1: Vec<[f64; 1]> = cs.iter().map(|v| [v[q]]).collect();
                let (y1, i1) = rest::<1>(c, Some(&c1), s);
                assert_eq!(i4.accepted[q], i1.accepted[0], "{s:?} lane {q}");
                assert_eq!(i4.reason[q], i1.reason[0], "{s:?} lane {q}");
                for (i, (u, v)) in y4.iter().zip(&y1).enumerate() {
                    assert_eq!(u[q].to_bits(), v[0].to_bits(), "{s:?} lane {q} state {i}: {:e} {:e}", u[q], v[0]);
                }
            }
        }
    }
}

#[test]
fn names() {
    for s in RestSettle::ALL {
        assert_eq!(RestSettle::from_name(s.name()), Some(s));
    }
    assert_eq!(RestSettle::from_name("secant"), None);
    assert_eq!(SimOptions::default().rest_settle, RestSettle::FixedPoint);
}
