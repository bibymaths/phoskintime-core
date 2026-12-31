//! The positivity-preserving Patankar pair (`Compiled::simulate_patankar`, G-15) on invented models: accurate
//! against a tight KenCarp5 reference, second order, nonnegative at loose tolerances on Robertson's problem, and
//! refused where its form does not exist.
use pkt_sim::patankar::PatankarForm;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn robertson() -> Compiled {
    let m = r#"{"format":"phoskintime-core-model/1","id":"rob","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.04},{"id":"k2","value":3e7},{"id":"k3","value":1e4}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1],["C",1]]},
                     {"id":"r3","rate":["*","k3","B","C"],"stoichiometry":[["B",-1],["C",-1],["A",1],["C",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    Compiled::from_json(m).unwrap()
}

/// A -> B -> C with a Michaelis-Menten second step and a production of A from a constant source.
fn chain(rate_rule: bool) -> Compiled {
    let rr = if rate_rule { r#"[{"target":"D","math":["*",0.1,"A"]}]"# } else { "[]" };
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"ch","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k1","value":2.0}},{{"id":"vm","value":1.5}},{{"id":"km","value":0.3}},{{"id":"s","value":0.2}}],"discrete":[],
        "states":[{{"id":"A","initial":1.0}},{{"id":"B","initial":0.0}},{{"id":"C","initial":0.0}},{{"id":"D","initial":0.0}}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]}},
                     {{"id":"r2","rate":["/",["*","vm","B"],["+","km","B"]],"stoichiometry":[["B",-1],["C",2]]}},
                     {{"id":"r0","rate":"s","stoichiometry":[["A",1]]}}],
        "rate_rules":{rr},"events":[],"observables":[],"breakpoints":[]}}"#
    );
    Compiled::from_json(&m).unwrap()
}

#[test]
fn patankar_is_accurate_and_second_order() {
    let c = chain(false);
    let sel: Vec<u32> = ["A", "B", "C", "r2"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let times = [0.0, 0.5, 1.0, 2.0, 5.0];
    let rf = c.simulate::<1>(None, &times, &sel, &SimOptions { method: Method::KenCarp5, rtol: 1e-12, atol: 1e-14, ..Default::default() }).unwrap();
    for form in [PatankarForm::Positive, PatankarForm::Conservative] {
    let mut prev: Option<(f64, usize)> = None;
    for rtol in [1e-4, 1e-6, 1e-8] {
        let o = SimOptions { rtol, atol: rtol * 1e-2, max_steps: 10_000_000, ..Default::default() };
        let r = c.simulate_patankar(None, &times, &sel, &o, form).unwrap();
        let err = r.values.iter().zip(&rf.values).flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y[0]).abs())).fold(0.0, f64::max);
        eprintln!("{form:?} rtol {rtol:e}: max err {err:.2e} steps {} rejected {}", r.steps, r.rejected);
        assert!(err < 50.0 * rtol, "rtol {rtol}: {err}");
        // second order: steps grow about as rtol^(-1/2) (x 10 per factor 100)
        if let Some((_, s0)) = prev {
            let ratio = r.steps as f64 / s0 as f64;
            assert!((5.0..20.0).contains(&ratio), "steps ratio {ratio}");
        }
        prev = Some((err, r.steps));
    }
    }
}

/// Nonnegative at every tolerance in both forms. The mass A + B + C (conserved by the model): the positive form's
/// drifts by its error and falls with the tolerance; the conservative form keeps it to rounding.
#[test]
fn patankar_stays_nonnegative_on_robertson() {
    let c = robertson();
    let sel: Vec<u32> = ["A", "B", "C"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let times = [0.0, 0.4, 4.0, 40.0, 400.0];
    for form in [PatankarForm::Positive, PatankarForm::Conservative] {
        let mut last_drift = f64::INFINITY;
        for rtol in [1e-1, 1e-2, 1e-3, 1e-4, 1e-6] {
            let o = SimOptions { rtol, atol: 1e-8, max_steps: 10_000_000, ..Default::default() };
            let r = c.simulate_patankar(None, &times, &sel, &o, form).unwrap();
            let mut drift = 0.0f64;
            for row in &r.values {
                assert!(row.iter().all(|&v| v >= 0.0), "{form:?} rtol {rtol}: {row:?}");
                drift = drift.max((row.iter().sum::<f64>() - 1.0).abs());
            }
            eprintln!("robertson {form:?} rtol {rtol:e}: steps {} rejected {} mass drift {drift:.2e}", r.steps, r.rejected);
            match form {
                PatankarForm::Positive => {
                    assert!(drift < last_drift, "rtol {rtol}: drift {drift} not below {last_drift}");
                    last_drift = drift;
                }
                PatankarForm::Conservative => assert!(drift < 1e-13, "rtol {rtol}: drift {drift}"),
            }
        }
    }
}

#[test]
fn patankar_refuses_rate_rules() {
    let c = chain(true);
    let sel = [c.reg_of("A").unwrap()];
    assert!(c.simulate_patankar(None, &[0.0, 1.0], &sel, &SimOptions::default(), PatankarForm::Positive).is_err());
}
