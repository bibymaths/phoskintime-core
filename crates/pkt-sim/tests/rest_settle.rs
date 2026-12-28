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
#[path = "common/dd.rs"]
mod dd;
use dd::Dd;

const NEW: [RestSettle; 2] = [RestSettle::Anderson, RestSettle::Newton];
const TOL: f64 = 1e-8;

/// kin, k, x0, p are constants 0..4; A starts at `a0`; B' = A − B.
fn slow(a0: f64, p: f64) -> Compiled {
    Compiled::from_json(&slow_json(a0, p)).unwrap()
}

fn slow_json(a0: f64, p: f64) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"slow","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"x0","value":0.0}},{{"id":"p","value":{p}}}],
        "discrete":[],"states":[{{"id":"A","initial":{a0}}},{{"id":"B","initial":0.1}}],"assignments":[],
        "initial_assignments":[{{"target":"x0","math":"A"}}],
        "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","x0"],"p"]]],"stoichiometry":[["A",-1]]}},
                     {{"id":"r_b","rate":["-","A","B"],"stoichiometry":[["B",1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{{"t_hold":0.0,"tol":{TOL}}}}}"#
    )
}

/// Two assignments, x0 := A and z0 := C + A (through an assignment), C's inflow read from A: two blocks, a coupled
/// fixed point.
fn coupled(a0: f64) -> Compiled {
    Compiled::from_json(&coupled_json(a0)).unwrap()
}

fn coupled_json(a0: f64) -> String {
    format!(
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
    )
}

/// S0 <-> S1 <-> S2 <-> S0 (a conserved total), x0 := S0 read by the first forward rate k0 S0 (S0 / x0)^p. At the
/// self-consistent rest S0 = a, S1 = k0 a / (kb + k1) = 2a, S2 = k1 S1 / kb = 14a/3: a = 2.4 / (1 + 2 + 14/3).
fn cycle(p: f64) -> Compiled {
    Compiled::from_json(&cycle_json(p)).unwrap()
}

fn cycle_json(p: f64) -> String {
    format!(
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
    )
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

/// The invented models with initial assignments that the clause of 2026-12-27 was run on: the hand-written ones
/// with a moderate contraction, then the random ones.
fn invented_models() -> Vec<(String, String)> {
    let mut models = vec![("cycle 2".to_string(), cycle_json(2.0))];
    for (a0, p) in [(20.0, 1.0), (0.05, 3.0), (5.0, 6.0)] {
        models.push((format!("slow {a0} {p}"), slow_json(a0, p)));
    }
    for a0 in [0.05, 1.0, 9.0] {
        models.push((format!("coupled {a0}"), coupled_json(a0)));
    }
    for seed in 0..300u64 {
        let (json, _) = common::model(seed, true);
        if !json.contains(r#""initial_assignments":[{"#) {
            continue;
        }
        let json = json.strip_suffix('}').unwrap().to_string() + r#","steady_state":{"t_hold":0.0,"tol":1e-8}}"#;
        models.push((format!("random {seed}"), json));
    }
    models
}

/// max over the states of |a - reference| in units of the rest state's precision, 1e-4 tol + 1e-12 |reference|
fn distance(a: &[[f64; 1]], reference: &[Dd]) -> f64 {
    assert_eq!(a.len(), reference.len());
    a.iter()
        .zip(reference)
        .map(|(a, &r)| (Dd::of(a[0]) - r).abs().0 / (1e-4 * TOL + 1e-12 * r.abs().0))
        .fold(0.0f64, |m, v| if v.is_nan() { f64::INFINITY } else { m.max(v) })
}

/// The closed-form rest state of a hand-written model, from the same f64 constants.
fn closed_form(name: &str) -> Option<Vec<Dd>> {
    let d = Dd::of;
    let slow = d(0.6) / d(0.4);
    if name.starts_with("slow") {
        Some(vec![slow, slow])
    } else if name.starts_with("cycle") {
        // S1 = r1 S0, S2 = r2 S0, the conserved total that of the initial states
        let (k0, kb, k1) = (d(2.0), d(0.3), d(0.7));
        let r1 = k0 / (kb + k1);
        let r2 = k1 * r1 / kb;
        let a = (d(2.0) + d(0.1) + d(0.3)) / (d(1.0) + r1 + r2);
        Some(vec![a, r1 * a, r2 * a])
    } else {
        (name == "discrete").then(|| vec![slow])
    }
}

/// A method is farther from the reference than `fixed_point` when its distance exceeds that of `fixed_point` by more
/// than this part of the bound (ACCEPTANCE 2026-12-28, rest_settle: below it is rounding noise).
const FARTHER: f64 = 0.01;

/// ACCEPTANCE (2026-12-28, rest_settle, owner decision): each method against an independent reference rest state,
/// the closed form where the model has one, else Newton on f(y; c(y)) = 0 in double-double arithmetic
/// (`common/dd.rs`). A method passes on a model if it is within 1e-4 tol + 1e-12 |y| of the reference and, where
/// `fixed_point` settles, no farther from it than `fixed_point` is (by more than `FARTHER` of the bound). The Newton iteration starts at the state of the
/// first method that accepts one (the fixed point's first); every other accepted state must lead to the same root.
/// A model on which no method accepts a state has nothing to judge; it is printed.
#[test]
fn every_method_against_an_independent_reference() {
    let mut models = invented_models();
    for a0 in [20.0, 0.05] {
        models.push((format!("slow {a0} 19"), slow_json(a0, 19.0)));
    }
    models.push(("cycle 19".into(), cycle_json(19.0)));
    models.push(("discrete".into(), DISCRETE.into()));

    #[derive(Default)]
    struct Row {
        accepted: usize,
        within: usize,
        pass: usize,
        worst: f64,
        worst_model: String,
        failing: Vec<String>,
    }
    let mut table: [Row; 3] = Default::default();
    let (mut closed, mut solved, mut fp_settles, mut bad, mut unjudged) = (0, 0, 0, vec![], vec![]);
    for (name, json) in &models {
        let c = Compiled::from_json(json).unwrap();
        let runs: Vec<_> = RestSettle::ALL.iter().map(|&s| rest::<1>(&c, None, s)).collect();
        let states = |k: usize| -> Vec<f64> { runs[k].0.iter().map(|v| v[0]).collect() };
        let reference = match closed_form(name) {
            Some(r) => {
                closed += 1;
                r
            }
            None => {
                let m = pkt_model::Model::from_json(json).unwrap();
                let Some(k) = (0..3).find(|&k| runs[k].1.accepted[0]) else {
                    // no state to judge (reported)
                    unjudged.push(name.clone());
                    continue;
                };
                // the evaluator is the core's model: an accepted state has a small residual in it
                let at: Vec<Dd> = states(k).iter().map(|&y| Dd::of(y)).collect();
                let worst = dd::rates(&m, &at).iter().fold(0.0f64, |w, f| w.max(f.0.abs()));
                assert!(worst <= 2.0 * TOL, "{name}: residual {worst:e} in the reference's evaluator");
                let Some(r) = dd::solve(&m, &states(k)) else {
                    bad.push(format!("{name}: the reference's Newton did not converge"));
                    continue;
                };
                solved += 1;
                for j in (k + 1..3).filter(|&j| runs[j].1.accepted[0]) {
                    let same = dd::solve(&m, &states(j)).is_some_and(|o| {
                        o.iter().zip(&r).all(|(&o, &r)| (o - r).abs().0 <= 1e-4 * TOL + 1e-12 * r.abs().0)
                    });
                    if !same {
                        bad.push(format!("{name}: another root from {}'s state", RestSettle::ALL[j].name()));
                    }
                }
                r
            }
        };
        let fixed = runs[0].1.accepted[0].then(|| distance(&runs[0].0, &reference));
        fp_settles += usize::from(fixed.is_some());
        for (k, row) in table.iter_mut().enumerate() {
            if !runs[k].1.accepted[0] {
                // fixed_point need not settle; a new method must
                if k > 0 {
                    row.failing.push(format!("{name}: not accepted"));
                }
                continue;
            }
            let d = distance(&runs[k].0, &reference);
            let within = d <= 1.0;
            let no_farther = fixed.map_or(true, |f| d - f <= FARTHER);
            row.accepted += 1;
            row.within += usize::from(within);
            row.pass += usize::from(within && no_farther);
            if d > row.worst {
                (row.worst, row.worst_model) = (d, name.clone());
            }
            if !(within && no_farther) {
                let f = fixed.map_or("not settled".into(), |f| format!("{f:.3e}"));
                let why = match (within, no_farther) {
                    (false, false) => "beyond the bound and farther",
                    (false, true) => "beyond the bound",
                    _ => "farther",
                };
                row.failing.push(format!("{name}: {d:.3e} (fixed_point {f}): {why}"));
            }
        }
    }
    eprintln!("{} models: {closed} closed forms, {solved} double-double Newton; fixed_point settles {fp_settles}", models.len());
    eprintln!("without one reference: {bad:?}");
    eprintln!("no method accepts a state (not judged): {unjudged:?}");
    for (s, row) in RestSettle::ALL.iter().zip(&table) {
        eprintln!("{} fails on {} (distances in units of 1e-4 tol + 1e-12 |y|):", s.name(), row.failing.len());
        row.failing.iter().for_each(|f| eprintln!("  {f}"));
    }
    eprintln!("| method | accepted | within the bound | passing both | worst | worst model |");
    for (s, r) in RestSettle::ALL.iter().zip(&table) {
        eprintln!("| {} | {} | {} | {} | {:.3e} | {} |", s.name(), r.accepted, r.within, r.pass, r.worst, r.worst_model);
    }
    assert!(bad.is_empty(), "no single reference for some models");
    let failing: Vec<_> = RestSettle::ALL.iter().zip(&table).map(|(s, r)| (s.name(), r.failing.len())).collect();
    assert!(table.iter().all(|r| r.failing.is_empty()), "failing models per method: {failing:?}");
}

/// The clause of 2026-12-27 (replaced 2026-12-28; recorded as fail): on every invented model where `fixed_point`
/// settles, the new methods reach a state within `1e-4 tol + 1e-12 |y|` of its state.
#[test]
#[ignore = "gate: the replaced clause of 2026-12-27 against fixed_point, recorded as fail; run explicitly"]
fn where_the_fixed_point_settles_the_new_methods_reach_its_state() {
    let (mut settled, mut failing) = (0, vec![]);
    let models = invented_models();
    for (name, json) in &models {
        let c = Compiled::from_json(json).unwrap();
        let (y0, i0) = rest::<1>(&c, None, RestSettle::FixedPoint);
        if !i0.accepted[0] {
            continue;
        }
        settled += 1;
        let y0: Vec<Dd> = y0.iter().map(|v| Dd::of(v[0])).collect();
        for s in NEW {
            let (y, info) = rest::<1>(&c, None, s);
            assert!(info.accepted[0], "{name} {s:?}: {:?}", info.reason);
            let d = distance(&y, &y0);
            if !(d <= 1.0) {
                failing.push(format!("{name} {s:?}: {d:.1}"));
            }
        }
    }
    eprintln!("{settled} of {} models settle by the fixed point", models.len());
    eprintln!("beyond the bound (model, method, distance in units of 1e-4 tol + 1e-12 |y|):");
    failing.iter().for_each(|f| eprintln!("  {f}"));
    assert!(failing.is_empty(), "{} model-method pairs beyond the bound", failing.len());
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

const DISCRETE: &str = r#"{"format":"phoskintime-core-model/1","id":"disc","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4}],"discrete":[{"id":"d","value":0.0}],
        "states":[{"id":"A","initial":20.0}],"assignments":[],
        "initial_assignments":[{"target":"d","math":"A"}],
        "reactions":[{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]},
                     {"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","d"],19.0]]],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-8}}"#;

#[test]
fn initial_assignments_to_discrete_variables() {
    // d := A (a discrete variable), A' = kin - k A (A / d)^19: A = kin / k
    let c = Compiled::from_json(DISCRETE).unwrap();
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
