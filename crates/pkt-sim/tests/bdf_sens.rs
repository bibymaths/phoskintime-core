//! Forward sensitivities of BDF runs (the sweep replays the run's operations on the tangents of its differences,
//! `MsOp`), on invented models. BDF has no constant-step mode and its step sizes follow the parameters, so the
//! derivatives of the run's discrete map (its decisions held) agree with the true ones to about the tolerance: at
//! rtol 1e-10 they are checked against central differences of a tight KenCarp5 solve (relative 1e-6, fixed from
//! that budget before running: the BDF error near 1e-8, the differences' truncation and noise near 1e-8) and
//! against the closed form of a linear chain. Exact: one-lane and all-lane sweeps, lane widths 1, 4 and 8 and a
//! recorded forward run give the same bits, also on the random models of `shared_lanes.rs` (events, steady starts,
//! 18-state blocks).
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

mod common;
use common::*;

fn bdf() -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: Method::Bdf, max_steps: 200_000, ..Default::default() }
}

fn tight() -> SimOptions {
    SimOptions { rtol: 1e-13, atol: 1e-15, method: Method::KenCarp5, max_steps: 2_000_000, ..Default::default() }
}

/// max |sens - central difference| / max |central difference| over times, outputs and constants `which`, the
/// differences of `tight()` runs at relative step 1e-4
fn vs_differences(c: &Compiled, p: &[f64], which: &[usize], ts: &[f64], sl: &[u32]) -> f64 {
    let (_, d) = c.jacobian_lanes::<4>(p, which, ts, sl, &bdf()).unwrap();
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    for (k, &i) in which.iter().enumerate() {
        let h = 1e-4 * p[i];
        let at = |x: f64| {
            let mut v: Vec<[f64; 1]> = p.iter().map(|&z| [z]).collect();
            v[i] = [x];
            c.simulate::<1>(Some(&v), ts, sl, &tight()).unwrap()
        };
        let (a, b) = (at(p[i] + h), at(p[i] - h));
        for t in 0..ts.len() {
            for j in 0..sl.len() {
                let f = (a.values[t][j][0] - b.values[t][j][0]) / (2.0 * h);
                worst = worst.max((d[t][j][k] - f).abs());
                scale = scale.max(f.abs());
            }
        }
    }
    worst / scale
}

/// A time event at t = 2 that assigns a state from a constant and a state and a discrete variable, an event at t0
/// assigning a discrete variable, an initial assignment, a breakpoint (the model of `adjoints.rs`'s
/// `forward_sensitivities_with_events`)
const EVENTS: &str = r#"{"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
    "constants":[{"id":"k","value":0.7},{"id":"a","value":1.3},{"id":"b","value":0.4}],
    "discrete":[{"id":"R4","value":1.0},{"id":"g","value":1.0}],
    "states":[{"id":"R","initial":null},{"id":"X","initial":0.5}],
    "assignments":[{"target":"fc","math":["/","R","R4"]}],
    "initial_assignments":[{"target":"R","math":["*","a","b"]}],
    "reactions":[{"id":"r1","rate":["*","k","R"],"stoichiometry":[["R",-1]]},
                 {"id":"r2","rate":["*","g","b","R"],"stoichiometry":[["X",1]]},
                 {"id":"r3","rate":["*","k","X","X"],"stoichiometry":[["X",-1]]}],
    "rate_rules":[],
    "events":[{"id":"ref","trigger":["geq","time",0.0],"persistent":true,"initial_value":false,
               "use_values_from_trigger_time":true,"assignments":[{"target":"R4","math":"R"}]},
              {"id":"kick","trigger":["geq","time",2.0],"persistent":true,"initial_value":true,
               "use_values_from_trigger_time":true,
               "assignments":[{"target":"X","math":["+","X",["*","a","R"]]},{"target":"g","math":["*","a","a"]}]}],
    "observables":[],"breakpoints":[2.0]}"#;

/// A stiff nonlinear model: a two-state cycle A <-> B (one block, fast), B feeding C (slow), C inhibiting A -> B
const STIFF: &str = r#"{"format":"phoskintime-core-model/1","id":"s","source":{"sbml_sha256":"0"},
    "constants":[{"id":"kf","value":40.0},{"id":"kr","value":25.0},{"id":"kc","value":0.3},{"id":"kd","value":0.2},
                 {"id":"ki","value":2.0}],
    "discrete":[],
    "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.1}],
    "assignments":[],"initial_assignments":[],
    "reactions":[{"id":"f","rate":["/",["*","kf","A"],["+",1.0,["*","ki","C"]]],"stoichiometry":[["A",-1],["B",1]]},
                 {"id":"r","rate":["*","kr","B","B"],"stoichiometry":[["B",-1],["A",1]]},
                 {"id":"c","rate":["*","kc","B"],"stoichiometry":[["C",1]]},
                 {"id":"d","rate":["*","kd","C"],"stoichiometry":[["C",-1]]}],
    "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

#[test]
fn bdf_sensitivities_against_differences() {
    let ts = [0.0, 0.5, 1.0, 2.0, 2.5, 4.0];
    let c = Compiled::from_json(EVENTS).unwrap();
    let sl: Vec<u32> = ["R", "X", "fc"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let rel = vs_differences(&c, &[0.7, 1.3, 0.4], &[0, 1, 2], &ts, &sl);
    eprintln!("events: BDF sens vs differences rel {rel:.1e}");
    assert!(rel < 1e-6, "events: {rel:e}");
    let c = Compiled::from_json(STIFF).unwrap();
    let sl: Vec<u32> = ["A", "B", "C"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let ts = [0.0, 0.01, 0.1, 1.0, 3.0, 10.0];
    let rel = vs_differences(&c, &[40.0, 25.0, 0.3, 0.2, 2.0], &[0, 1, 2, 3, 4], &ts, &sl);
    eprintln!("stiff: BDF sens vs differences rel {rel:.1e}");
    assert!(rel < 1e-6, "stiff: {rel:e}");
}

/// X' = -k1 X, Y' = k1 X - k2 Y from X = 1, Y = 0: Y = k1 / (k2 - k1) (e^{-k1 t} - e^{-k2 t}), derivatives in closed form
#[test]
fn bdf_sensitivities_of_a_linear_chain() {
    let m = r#"{"format":"phoskintime-core-model/1","id":"l","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.8},{"id":"k2","value":2.5}],"discrete":[],
        "states":[{"id":"X","initial":1.0},{"id":"Y","initial":0.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"a","rate":["*","k1","X"],"stoichiometry":[["X",-1],["Y",1]]},
                     {"id":"b","rate":["*","k2","Y"],"stoichiometry":[["Y",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    let c = Compiled::from_json(m).unwrap();
    let sl: Vec<u32> = ["X", "Y"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let ts = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0];
    let (k1, k2) = (0.8f64, 2.5f64);
    let (_, d) = c.jacobian_lanes::<2>(&[k1, k2], &[0, 1], &ts, &sl, &bdf()).unwrap();
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    for (n, &t) in ts.iter().enumerate() {
        let (e1, e2) = ((-k1 * t).exp(), (-k2 * t).exp());
        let dk = k2 - k1;
        // dX/dk1, dX/dk2; dY/dk1, dY/dk2
        let want = [
            [-t * e1, 0.0],
            [k2 / (dk * dk) * (e1 - e2) - k1 / dk * t * e1, -k1 / (dk * dk) * (e1 - e2) + k1 / dk * t * e2],
        ];
        for j in 0..2 {
            for i in 0..2 {
                worst = worst.max((d[n][j][i] - want[j][i]).abs());
                scale = scale.max(want[j][i].abs());
            }
        }
    }
    eprintln!("linear chain: BDF sens vs closed form rel {:.1e}", worst / scale);
    assert!(worst / scale < 1e-6, "{:e}", worst / scale);
}

/// The lane paths give the same bits: one-lane forward run (W = 1, 4, 8, recorded or not) and the all-lane run of
/// equal parameter sets, on the hand-made and the random models
#[test]
fn bdf_sensitivities_same_bits_on_every_path() {
    let eq = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x == 0.0 && y == 0.0) || (x.is_nan() && y.is_nan());
    let mut cases: Vec<(String, Vec<f64>, Vec<usize>, Vec<u32>)> = Vec::new();
    for (m, outs) in [(EVENTS, &["R", "X", "fc"][..]), (STIFF, &["A", "B", "C"][..])] {
        let c = Compiled::from_json(m).unwrap();
        let cv = c.const_default.clone();
        let which: Vec<usize> = (0..cv.len()).collect();
        let sel: Vec<u32> = outs.iter().map(|s| c.reg_of(s).unwrap()).collect();
        cases.push((m.to_string(), cv, which, sel));
    }
    for seed in 0..60u64 {
        let (json, p) = model(seed, false);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        cases.push((json, cv, which, sel));
    }
    let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: Method::Bdf, max_steps: 20_000, ..Default::default() };
    let (mut solved, mut events, mut steady) = (0, 0, 0);
    for (n, (json, cv, which, sel)) in cases.iter().enumerate() {
        let c = Compiled::from_json(json).unwrap();
        let w1 = jac::<1>(&c, cv, which, sel, &o);
        for (what, other) in [
            ("W=4", jac::<4>(&c, cv, which, sel, &o)),
            ("W=8", jac::<8>(&c, cv, which, sel, &o)),
            ("recorded", {
                c.forward_recorded(cv, &TIMES, sel, &o)
                    .and_then(|rec| c.jacobian_lanes_from::<4>(cv, which, &TIMES, sel, &o, Some(rec)))
                    .map_err(|e| format!("{e}"))
            }),
        ] {
            assert!(same(&w1, &other), "case {n} {what}: not the bits of W = 1 ({:?} vs {:?})", w1.as_ref().err(), other.as_ref().err());
        }
        let Ok((_, d1)) = &w1 else { continue };
        solved += 1;
        events += usize::from(json.contains("\"trigger\""));
        steady += usize::from(json.contains("steady_state"));
        // the all-lane sweep: the same parameter set on 2 lanes, every constant a direction
        let p2: Vec<[f64; 2]> = cv.iter().map(|&v| [v; 2]).collect();
        let sv = c.sensitivities::<2>(Some(&p2), &TIMES, sel, &o).unwrap();
        for t in 0..TIMES.len() {
            for j in 0..sel.len() {
                for (k, &i) in which.iter().enumerate() {
                    for q in 0..2 {
                        let (a, b) = (d1[t][j][k], sv.dvalues[t][j][i][q]);
                        assert!(eq(a, b), "case {n}: t {t} output {j} constant {i} lane {q}: one-lane {a:e} all-lane {b:e}");
                    }
                }
            }
        }
    }
    eprintln!("{solved} solved, {events} with events, {steady} steady starts");
    assert!(solved >= 40 && events >= 10 && steady >= 5, "{solved} solved, {events} with events, {steady} steady starts");
}
