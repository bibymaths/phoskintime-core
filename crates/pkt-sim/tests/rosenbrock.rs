//! Rosenbrock-Wanner methods (Rodas4P, Rodas5P) on invented models: a non-autonomous problem (the f_t term), a
//! multi-block cascade (the off-block Jacobian products), batches, output modes and the refusals.
use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, OutputMode, SimOptions, StepControl};

fn model(states: &str, constants: &str, reactions: &str, rate_rules: &str, breakpoints: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},"constants":[{constants}],
        "discrete":[],"states":[{states}],"assignments":[],"initial_assignments":[],"reactions":[{reactions}],
        "rate_rules":[{rate_rules}],"events":[],"observables":[],"breakpoints":[{breakpoints}]}}"#
    )
}

/// y' = -k (y - sin t) + cos t, y(0) = 0: y = sin t for every k (stiff for k = 1e4). Rates read time.
fn forced() -> Compiled {
    let m = model(
        r#"{"id":"y","initial":0.0}"#,
        r#"{"id":"k","value":1e4}"#,
        "",
        r#"{"target":"y","math":["+",["*",["neg","k"],["-","y",["sin","time"]]],["cos","time"]]}"#,
        "",
    );
    Compiled::from_json(&m).unwrap()
}

/// A stiff three-state phosphorylation cycle with Michaelis-Menten rates and a knot at t = 3; a downstream
/// read-out R driven by PP (its own block).
fn cascade() -> Compiled {
    let m = model(
        r#"{"id":"S","initial":1.0},{"id":"P","initial":0.0},{"id":"PP","initial":0.0},{"id":"R","initial":0.0}"#,
        r#"{"id":"k1","value":40.0},{"id":"k2","value":3.0},{"id":"km","value":0.05},{"id":"d","value":0.7},{"id":"kr","value":50.0}"#,
        r#"{"id":"r1","rate":["/",["*","k1","S"],["+","km","S"]],"stoichiometry":[["S",-1],["P",1]]},
           {"id":"r2","rate":["*","k2","P"],"stoichiometry":[["P",-1],["PP",1]]},
           {"id":"r3","rate":["*","d","PP",["piecewise",1,["gt","time",3],0]],"stoichiometry":[["PP",-1],["S",1]]},
           {"id":"r4","rate":["*","kr",["-",["*","PP","PP"],"R"]],"stoichiometry":[["R",1]]}"#,
        "",
        "3",
    );
    Compiled::from_json(&m).unwrap()
}

#[test]
fn time_derivative_term_gives_the_order() {
    // a non-autonomous stiff problem with constant steps (k h = 500): within 1e-8 of sin t only with the f_t term
    // (without it, 1.6e-4 for Rodas4P at h = 0.05, measured 2026-12-31); the observed order is the stiff one (~3)
    let c = forced();
    let sel = [c.reg_of("y").unwrap()];
    let times: Vec<f64> = (0..=4).map(|i| i as f64 * 0.5).collect();
    for m in [Method::Rodas4P, Method::Rodas5P] {
        let err = |h: f64| {
            let o = SimOptions { method: m, controller: Controller::constant(h), rtol: 1e-12, atol: 1e-14, ..Default::default() };
            let r = c.simulate::<1>(None, &times, &sel, &o).unwrap();
            times.iter().enumerate().map(|(i, &t)| (r.values[i][0][0] - t.sin()).abs()).fold(0.0, f64::max)
        };
        let (e1, e2) = (err(0.05), err(0.025));
        eprintln!("{m:?}: errors {e1:.3e} {e2:.3e}, observed {:.2}", (e1 / e2).log2());
        assert!(e1 < 1e-8 && e2 < 1e-8, "{m:?}: {e1:e} {e2:e}");
    }
}

#[test]
fn cascade_matches_a_tight_reference() {
    let c = cascade();
    let sel: Vec<u32> = ["S", "P", "PP", "R"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let times: Vec<f64> = (0..=40).map(|i| i as f64 * 0.2).collect();
    let tight = SimOptions { rtol: 1e-12, atol: 1e-14, method: Method::KenCarp5, ..Default::default() };
    let r = c.simulate::<1>(None, &times, &sel, &tight).unwrap();
    for m in [Method::Rodas4P, Method::Rodas5P] {
        for outputs in [OutputMode::Stop, OutputMode::Step, OutputMode::Dense] {
            let o = SimOptions { method: m, rtol: 1e-8, atol: 1e-10, outputs, ..Default::default() };
            let g = c.simulate::<1>(None, &times, &sel, &o).unwrap();
            let mut e = 0.0f64;
            for i in 0..times.len() {
                for k in 0..4 {
                    e = e.max((g.values[i][k][0] - r.values[i][k][0]).abs());
                }
            }
            eprintln!("{m:?} {outputs:?}: steps {} rejected {} max abs error {e:.3e}", g.steps, g.rejected);
            assert!(e < 1e-6, "{m:?} {outputs:?}: {e:e}");
        }
    }
}

#[test]
fn batches_are_their_sets_alone_with_one_lane_steps() {
    // 4 lanes with shared step control against each set run alone at the batch's steps: close (one step size)
    let c = cascade();
    let sel: Vec<u32> = ["S", "P", "PP", "R"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let times = [0.0, 1.0, 4.0, 8.0];
    let ks = [[40.0, 10.0, 80.0, 25.0], [3.0; 4], [0.05; 4], [0.7; 4], [50.0, 5.0, 500.0, 50.0]];
    let o = SimOptions { method: Method::Rodas5P, rtol: 1e-8, atol: 1e-10, ..Default::default() };
    let b = c.simulate::<4>(Some(&ks), &times, &sel, &o).unwrap();
    for q in 0..4 {
        let one: Vec<[f64; 1]> = ks.iter().map(|k| [k[q]]).collect();
        let a = c.simulate::<1>(Some(&one), &times, &sel, &o).unwrap();
        for i in 0..times.len() {
            for k in 0..4 {
                let (x, y) = (a.values[i][k][0], b.values[i][k][q]);
                assert!((x - y).abs() < 1e-6, "lane {q} t={} state {k}: {x} vs {y}", times[i]);
            }
        }
    }
}

#[test]
fn refusals_name_the_method() {
    let c = cascade();
    let sel = [c.reg_of("S").unwrap()];
    let ks = [[40.0; 4], [3.0; 4], [0.05; 4], [0.7; 4], [50.0; 4]];
    // per-lane step control: each lane alone, bit for bit its set's one-lane run
    let o = SimOptions { method: Method::Rodas5P, step_control: StepControl::PerLane, ..Default::default() };
    let b = c.simulate::<4>(Some(&ks), &[0.0, 1.0], &sel, &o).unwrap();
    let one: Vec<[f64; 1]> = ks.iter().map(|k| [k[2]]).collect();
    let a = c.simulate::<1>(Some(&one), &[0.0, 1.0], &sel, &o).unwrap();
    assert_eq!(a.values[1][0][0].to_bits(), b.values[1][0][2].to_bits());
    let o = SimOptions { method: Method::Rodas4P, record_stages: true, ..Default::default() };
    let e = c.simulate::<1>(None, &[0.0, 1.0], &sel, &o).unwrap_err();
    assert!(format!("{e}").contains("rodas4p"), "{e}");
    assert!(!Method::Rodas4P.has_forward_sensitivities() && !Method::Rodas5P.has_forward_sensitivities());
    assert_eq!(Method::from_name("Rodas5P"), Some(Method::Rodas5P));
}
