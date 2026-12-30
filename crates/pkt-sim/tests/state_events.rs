//! State events (triggers on states, ACCEPTANCE.md "State events"): located switches against closed forms, SBML's
//! firing rules, lanes against sets alone, and the refusals.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions, StepControl};

/// A' = -k A, A(0) = 1; events as given; constants k, x, y; discrete none.
fn model(events: &str) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"se","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k","value":1.0}}],"discrete":[{{"id":"x","value":0.0}},{{"id":"y","value":0.0}}],
        "states":[{{"id":"A","initial":1.0}}],"assignments":[],"initial_assignments":[],
        "reactions":[{{"id":"d","rate":["*","k","A"],"stoichiometry":[["A",-1]]}}],"rate_rules":[],
        "events":[{events}],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

fn event(id: &str, trigger: &str, flags: (bool, bool, bool), assignments: &str) -> String {
    let (persistent, initial, at_trigger) = flags;
    format!(
        r#"{{"id":"{id}","trigger":{trigger},"persistent":{persistent},"initial_value":{initial},
           "use_values_from_trigger_time":{at_trigger},"assignments":[{assignments}]}}"#
    )
}

const DEFAULT: (bool, bool, bool) = (true, true, true);
const METHODS: [Method; 4] = [Method::Sdirk4, Method::KenCarp5, Method::Tsit5, Method::Bdf];

fn run(c: &Compiled, m: Method, times: &[f64], names: &[&str]) -> Vec<Vec<f64>> {
    let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, ..Default::default() };
    let sel: Vec<u32> = names.iter().map(|n| c.reg_of(n).unwrap()).collect();
    let r = c.simulate::<1>(None, times, &sel, &o).unwrap();
    r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect()
}

/// A falls to 1/2 at ln 2 and is set back to 1, again and again: A(t) = exp(-(t mod ln 2)).
#[test]
fn a_repeated_state_event_against_the_closed_form() {
    let c = model(&event("e", r#"["lt","A",0.5]"#, DEFAULT, r#"{"target":"A","math":1.0},{"target":"x","math":["+","x",1.0]},{"target":"y","math":"time"}"#));
    assert!(c.has_state_events());
    let times: Vec<f64> = (0..=40).map(|k| 0.1 * k as f64).collect();
    let ln2 = std::f64::consts::LN_2;
    for m in METHODS {
        let v = run(&c, m, &times, &["A", "x", "y"]);
        for (t, row) in times.iter().zip(&v) {
            let n = (t / ln2).floor();
            assert!((row[0] - (-(t - n * ln2)).exp()).abs() < 1e-7, "{}: A({t}) = {}", m.name(), row[0]);
            assert_eq!(row[1], n, "{}: events by {t}", m.name());
            assert!((row[2] - n * ln2).abs() < 1e-7, "{}: last event at {} by {t}", m.name(), row[2]);
        }
    }
}

#[test]
fn initial_value_at_t0() {
    for (initial, x) in [(false, 1.0), (true, 0.0)] {
        let c = model(&event("e", r#"["gt","A",0.5]"#, (true, initial, true), r#"{"target":"x","math":["+","x",1.0]}"#));
        for m in METHODS {
            assert_eq!(run(&c, m, &[0.0, 2.0], &["x"])[1][0], x, "{} initialValue {initial}", m.name());
        }
    }
}

/// Two events at one instant: the second's values from the trigger time or after the first ran.
#[test]
fn simultaneous_events_and_values_from_the_trigger_time() {
    for trigger in [r#"["lt","A",0.5]"#, r#"["geq","time",1.0]"#] {
        for (at_trigger, y) in [(true, 0.0), (false, 5.0)] {
            let e1 = event("e1", trigger, DEFAULT, r#"{"target":"x","math":5.0}"#);
            let e2 = event("e2", trigger, (true, true, at_trigger), r#"{"target":"y","math":"x"}"#);
            let c = model(&format!("{e1},{e2}"));
            for m in METHODS {
                assert_eq!(run(&c, m, &[0.0, 2.0], &["y"])[1][0], y, "{} {trigger} {at_trigger}", m.name());
            }
        }
    }
}

/// The first event's assignment makes the second's trigger false: a non-persistent one does not run.
#[test]
fn a_non_persistent_event_is_dropped() {
    for (persistent, y) in [(true, 1.0), (false, 0.0)] {
        let e1 = event("e1", r#"["lt","A",0.5]"#, DEFAULT, r#"{"target":"A","math":1.0}"#);
        let e2 = event("e2", r#"["lt","A",0.5]"#, (persistent, true, true), r#"{"target":"y","math":1.0}"#);
        let c = model(&format!("{e1},{e2}"));
        for m in METHODS {
            assert_eq!(run(&c, m, &[0.0, 1.0], &["y"])[1][0], y, "{} persistent {persistent}", m.name());
        }
    }
}

/// An event that makes another's trigger true runs it in the same instant.
#[test]
fn a_cascade_runs_at_one_instant() {
    let e1 = event("e1", r#"["lt","A",0.5]"#, DEFAULT, r#"{"target":"x","math":1.0}"#);
    let e2 = event("e2", r#"["gt","x",0.5]"#, (true, false, true), r#"{"target":"y","math":"time"}"#);
    let c = model(&format!("{e1},{e2}"));
    for m in METHODS {
        let v = run(&c, m, &[0.0, 1.0], &["y"]);
        assert!((v[1][0] - std::f64::consts::LN_2).abs() < 1e-7, "{}: {}", m.name(), v[1][0]);
    }
}

#[test]
fn every_lane_is_its_set_alone() {
    let c = model(&event("e", r#"["lt","A",0.5]"#, DEFAULT, r#"{"target":"A","math":1.0}"#));
    let a = c.reg_of("A").unwrap();
    let times = [0.0, 0.7, 1.9, 3.0];
    let k = [0.4, 1.0, 2.5, 7.0];
    for step_control in [StepControl::Shared, StepControl::PerLane] {
        for m in METHODS {
            let o = SimOptions { method: m, step_control, ..Default::default() };
            let batch = c.simulate::<4>(Some(&[k]), &times, &[a], &o).unwrap();
            for q in 0..4 {
                let alone = c.simulate::<1>(Some(&[[k[q]]]), &times, &[a], &o).unwrap();
                for t in 0..times.len() {
                    assert_eq!(batch.values[t][0][q].to_bits(), alone.values[t][0][0].to_bits(), "{} lane {q}", m.name());
                }
            }
        }
    }
}

#[test]
fn what_is_refused() {
    let c = model(&event("e", r#"["lt","A",0.5]"#, DEFAULT, r#"{"target":"A","math":1.0}"#));
    let a = c.reg_of("A").unwrap();
    for m in [Method::Radau5, Method::Lsoda] {
        let o = SimOptions { method: m, ..Default::default() };
        let e = c.simulate::<1>(None, &[0.0, 1.0], &[a], &o).unwrap_err();
        assert!(format!("{e:?}").contains("state events"), "{e:?}");
    }
    let e = c.jacobian_lanes::<2>(&[1.0], &[0], &[0.0, 1.0], &[a], &SimOptions::default()).unwrap_err();
    assert!(format!("{e:?}").contains("state events"), "{e:?}");
}

/// `eq` on a state is true at one instant: the crossing is located. A = exp(-t) equals 1/2 at ln 2, again and again
/// where the event sets it back to 1; `neq` fires as the sides part again.
#[test]
fn equality_triggers_fire_at_the_crossing() {
    let ln2 = std::f64::consts::LN_2;
    let times: Vec<f64> = (0..=40).map(|k| 0.1 * k as f64).collect();
    let c = model(&event("e", r#"["eq","A",0.5]"#, DEFAULT, r#"{"target":"A","math":1.0},{"target":"x","math":["+","x",1.0]},{"target":"y","math":"time"}"#));
    for m in METHODS {
        let v = run(&c, m, &times, &["x", "y"]);
        for (t, row) in times.iter().zip(&v) {
            let n = (t / ln2).floor();
            assert_eq!(row[0], n, "{}: events by {t}", m.name());
            assert!((row[1] - n * ln2).abs() < 1e-7, "{}: last event at {} by {t}", m.name(), row[1]);
        }
    }
    let at = |trigger: &str| {
        let c = model(&event("e", trigger, DEFAULT, r#"{"target":"x","math":["+","x",1.0]},{"target":"y","math":"time"}"#));
        METHODS.map(|m| {
            let v = run(&c, m, &[0.0, 3.0], &["x", "y"]);
            (v[1][0], v[1][1], m.name())
        })
    };
    // a `neq` event: once, after the instant of equality; an `eq` beside a true condition; of the time
    for (trigger, t) in [
        (r#"["neq","A",0.5]"#, ln2),
        (r#"["and",["eq",0.5,"A"],["gt","k",0.0]]"#, ln2),
        (r#"["eq","time",1.25]"#, 1.25),
        (r#"["eq",["*","A","A"],0.25]"#, ln2),
    ] {
        for (x, y, m) in at(trigger) {
            assert_eq!(x, 1.0, "{m} {trigger}");
            assert!((y - t).abs() < 1e-7, "{m} {trigger}: at {y}");
        }
    }
    // never: the other condition false; a jump over the value
    for trigger in [
        r#"["and",["eq","A",0.5],["lt","k",0.0]]"#,
        r#"["eq",["piecewise",0.0,["lt","A",0.5],2.0],1.0]"#,
    ] {
        for (x, _, m) in at(trigger) {
            assert_eq!(x, 0.0, "{m} {trigger}");
        }
    }
}
