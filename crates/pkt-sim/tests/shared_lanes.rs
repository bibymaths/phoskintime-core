//! Lane sharing in `jacobian_lanes` (`Compiled::direction_colours`): constants whose sensitivity directions never
//! meet share a lane, and each output goes to the one constant whose structural support holds it. The derivatives
//! must be the same bits as with a lane per constant (`share_lanes(false)`; ±0 count as equal). Random invented
//! models made of several submodels (blocks, constant, time-varying and state-reading assignments, events on states
//! and discrete variables, initial assignments, some steady starts), sometimes linked (a submodel reads another's
//! state or constant), so that some constants share lanes and some do not; some submodels are one block of 18
//! states (sparse LU), some outputs are constants or assignments whose derivatives overflow (non-finite derivatives:
//! a shared lane then gives way to a lane per constant), some events fall; W = 1, 4 and 16, a `which` with
//! duplicates, a recorded forward run, a pre-equilibration; KenCarp5 and Tsit5.
use pkt_sim::integrate::rk::Method;
use pkt_sim::sens::share_lanes;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

mod common;
use common::*;

/// Shared lanes (the default) against a lane per constant.
fn both(f: impl Fn() -> Lanes) -> (Lanes, Lanes) {
    share_lanes(true);
    let s = f();
    share_lanes(false);
    let u = f();
    share_lanes(true);
    (s, u)
}

#[test]
fn shared_lanes_give_the_same_derivatives() {
    let (mut solved, mut shared_cases, mut steady_ia, mut nonfin, mut chains, mut preeq, mut recorded) = (0, 0, 0, 0, 0, 0, 0);
    for seed in 0..160u64 {
        let (json, p) = model(seed, false);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).rev().collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let colours = c.direction_colours(&which);
        let ncol = colours.iter().max().map_or(0, |&m| m + 1);
        if ncol < which.len() {
            shared_cases += 1;
        }
        if json.contains("steady_state") && p.ia.iter().any(|a| a.contains("_S")) {
            steady_ia += 1;
        }
        let mut dup = which.clone();
        dup.extend(which.iter().step_by(3).copied());
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, ..Default::default() };
            let ctx = |what: &str| format!("seed {seed} {meth:?} {what} ({ncol} colours for {} constants)", which.len());
            let runs: [(&str, (Lanes, Lanes)); 4] = [
                ("W=1", both(|| jac::<1>(&c, &cv, &which, &sel, &o))),
                ("W=4", both(|| jac::<4>(&c, &cv, &which, &sel, &o))),
                ("W=16", both(|| jac::<16>(&c, &cv, &which, &sel, &o))),
                ("duplicates", both(|| jac::<4>(&c, &cv, &dup, &sel, &o))),
            ];
            for (what, (s, u)) in &runs {
                assert!(same(s, u), "{}: shared and separate lanes differ", ctx(what));
            }
            let (s, u) = &runs[0].1;
            if s.is_ok() {
                solved += 1;
                chains += usize::from(p.chain);
            }
            nonfin += usize::from(nonfinite(u));
            // a recorded forward run
            let (s, u) = both(|| {
                let rec = c.forward_recorded(&cv, &TIMES, &sel, &o).map_err(|e| format!("{e}"))?;
                c.jacobian_lanes_from::<4>(&cv, &which, &TIMES, &sel, &o, Some(rec)).map_err(|e| format!("{e}"))
            });
            assert!(same(&s, &runs[1].1 .1), "{}: recorded, shared vs separate without a record", ctx("record"));
            assert!(same(&s, &u), "{}: recorded, shared vs separate", ctx("record"));
            recorded += usize::from(s.is_ok());
            // a pre-equilibration with a changed constant

        }
    }
    // pre-equilibrations: models that can come to rest, a constant no initial assignment touches changed
    for seed in 0..80u64 {
        let (json, p) = model(seed, true);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).rev().collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let Some(id) = p.cids.iter().find(|id| !p.ia.iter().any(|a| a.contains(&format!("\"{id}\"")))) else { continue };
        let i = c.const_ids.iter().position(|x| x == id).unwrap();
        // the overridden constant is not differentiated
        let which: Vec<usize> = which.into_iter().filter(|&k| k != i).collect();
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let pre = PreEquilibration { constants: vec![(i, cv[i] * 1.5)], tol: 1e-10 };
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, preequilibration: Some(pre), ..Default::default() };
            let (s, u) = both(|| jac::<4>(&c, &cv, &which, &sel, &o));
            assert!(same(&s, &u), "seed {seed} {meth:?} pre-equilibration: shared and separate lanes differ");
            preeq += usize::from(s.is_ok());
        }
    }
    eprintln!(
        "{solved} solved runs, lanes shared in {shared_cases} models, {steady_ia} steady starts with a constant set \
         from a state, {nonfin} with non-finite derivatives, {chains} with an 18-state block, {preeq} \
         pre-equilibrations, {recorded} recorded"
    );
    assert!(solved >= 200, "only {solved} solved runs");
    assert!(shared_cases >= 120, "lanes shared in only {shared_cases} models");
    assert!(steady_ia >= 10, "only {steady_ia} steady starts with a constant set from a state");
    assert!(nonfin >= 20, "only {nonfin} runs with non-finite derivatives");
    assert!(chains >= 20, "only {chains} solved runs with an 18-state block");
    assert!(preeq >= 20, "only {preeq} solved pre-equilibrations");
    assert!(recorded >= 200, "only {recorded} recorded runs");
}

/// The two cases of non-finite derivatives a shared lane cannot give exactly: a constant's own derivative made NaN
/// by another constant's inf in a block solve (steady start, initial assignments), and an inf of one constant
/// that a lane of its own turns into NaN for the others (an output that overflows).
#[test]
fn non_finite_derivatives_fall_back_to_a_lane_per_constant() {
    let steady = r#"{"format":"phoskintime-core-model/1","id":"f","source":{"sbml_sha256":"0"},"constants":[{"id":"ka","value":1.0},{"id":"cA","value":1.0},{"id":"z","value":0.0},{"id":"cB","value":1.0}],"discrete":[],"states":[{"id":"A","initial":0.5},{"id":"B","initial":0.5}],"assignments":[],"initial_assignments":[{"target":"cA","math":["+",0.5,["*",0.5,"ka"]]},{"target":"cB","math":["+",1.0,["sqrt","z"]]}],"reactions":[{"id":"ra","rate":["-","cA","A"],"stoichiometry":[["A",1]]},{"id":"rb","rate":["-","cB","B"],"stoichiometry":[["B",1]]}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-10}}"#;
    let overflow = r#"{"format":"phoskintime-core-model/1","id":"f","source":{"sbml_sha256":"0"},"constants":[{"id":"ka","value":1.0},{"id":"n","value":2.0}],"discrete":[],"states":[{"id":"A","initial":0.5}],"assignments":[{"target":"u","math":["exp",["*",1000.0,"n"]]}],"initial_assignments":[],"reactions":[{"id":"ra","rate":["-","ka","A"],"stoichiometry":[["A",1]]}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    for (json, consts, outs) in [(steady, &["ka", "z"][..], &["A", "B"][..]), (overflow, &["ka", "n"][..], &["A", "u"][..])] {
        let c = Compiled::from_json(json).unwrap();
        let cv: Vec<f64> = c.const_default.clone();
        let which: Vec<usize> = consts.iter().map(|k| c.const_ids.iter().position(|x| x == k).unwrap()).collect();
        let sel: Vec<u32> = outs.iter().map(|o| c.reg_of(o).unwrap()).collect();
        assert_eq!(c.direction_colours(&which), vec![0, 0], "the two constants share a lane");
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { method: meth, ..Default::default() };
            let (s, u) = both(|| jac::<4>(&c, &cv, &which, &sel, &o));
            assert!(nonfinite(&u), "{meth:?}: a non-finite derivative");
            assert!(same(&s, &u), "{meth:?}: shared {s:?} separate {u:?}");
        }
    }
}
