//! Event delays, priorities and `delay()` (ACCEPTANCE.md, "Event delays, priorities and `delay()`"): SBML's rules
//! against closed forms, reproducibility and the refusals.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

/// A' = -k A, A(0) = 1; `x`, `y`, `z` set by events.
fn model(assignments: &str, events: &[String]) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"eq","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k","value":1.0}}],
        "discrete":[{{"id":"x","value":0.0}},{{"id":"y","value":0.0}},{{"id":"z","value":0.0}}],
        "states":[{{"id":"A","initial":1.0}}],"assignments":[{assignments}],"initial_assignments":[],
        "reactions":[{{"id":"d","rate":["*","k","A"],"stoichiometry":[["A",-1]]}}],"rate_rules":[],
        "events":[{}],"observables":[],"breakpoints":[]}}"#,
        events.join(",")
    ))
    .unwrap()
}

/// `extra`: the event's `delay`, `priority` and flags as JSON members.
fn event(id: &str, trigger: &str, extra: &str, assignments: &str) -> String {
    let persistent = !extra.contains("\"persistent\"");
    let at = !extra.contains("\"use_values_from_trigger_time\"");
    let mut s = format!(r#"{{"id":"{id}","trigger":{trigger},"initial_value":true,"assignments":[{assignments}]"#);
    if persistent {
        s.push_str(r#","persistent":true"#);
    }
    if at {
        s.push_str(r#","use_values_from_trigger_time":true"#);
    }
    if !extra.is_empty() {
        s.push(',');
        s.push_str(extra);
    }
    s.push('}');
    s
}

const METHODS: [Method; 3] = [Method::Sdirk4, Method::KenCarp5, Method::Tsit5];

fn options(m: Method) -> SimOptions {
    SimOptions { method: m, rtol: 1e-10, atol: 1e-12, ..Default::default() }
}

fn run(c: &Compiled, m: Method, times: &[f64], names: &[&str]) -> Vec<Vec<f64>> {
    let sel: Vec<u32> = names.iter().map(|n| c.reg_of(n).unwrap()).collect();
    let r = c.simulate::<1>(None, times, &sel, &options(m)).unwrap();
    r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect()
}

const HALF: &str = r#"["lt","A",0.5]"#;

/// A falls to 1/2 at ln 2; the event runs 1.0 later, with the values of the trigger or of the execution.
#[test]
fn a_delayed_event_takes_values_from_the_trigger_or_the_execution() {
    let ln2 = std::f64::consts::LN_2;
    for (extra, at, y) in [
        ("\"delay\":1.0", ln2, 0.5),
        ("\"delay\":1.0,\"use_values_from_trigger_time\":false", ln2 + 1.0, (-(ln2 + 1.0)).exp()),
    ] {
        let c = model("", &[event("e", HALF, extra, r#"{"target":"y","math":"A"},{"target":"x","math":"time"}"#)]);
        for m in METHODS {
            let v = run(&c, m, &[0.0, 1.0, 3.0], &["x", "y"]);
            assert_eq!(v[1], vec![0.0, 0.0], "{}: not before", m.name());
            assert!((v[2][0] - at).abs() < 1e-7, "{}: {extra}: time {}", m.name(), v[2][0]);
            assert!((v[2][1] - y).abs() < 1e-7, "{}: {extra}: y = {}", m.name(), v[2][1]);
        }
    }
}

/// A trigger false again before the delay is over: only a persistent event runs.
#[test]
fn a_non_persistent_delayed_event_is_cancelled() {
    for (extra, y) in [("\"delay\":1.0", 1.0), ("\"delay\":1.0,\"persistent\":false", 0.0)] {
        let trigger = r#"["and",["geq","time",1.0],["lt","time",1.5]]"#;
        let c = model("", &[event("e", trigger, extra, r#"{"target":"y","math":1.0}"#)]);
        for m in METHODS {
            assert_eq!(run(&c, m, &[0.0, 3.0], &["y"])[1][0], y, "{} {extra}", m.name());
        }
    }
}

/// The higher priority runs first, whatever the declaration order; the last one's value stands.
#[test]
fn priority_orders_one_instant() {
    for (p1, p2, x) in [(2.0, 1.0, 2.0), (1.0, 2.0, 1.0)] {
        let e1 = event("e1", r#"["geq","time",1.0]"#, &format!("\"priority\":{p1}"), r#"{"target":"x","math":1.0}"#);
        let e2 = event("e2", r#"["geq","time",1.0]"#, &format!("\"priority\":{p2}"), r#"{"target":"x","math":2.0}"#);
        let c = model("", &[e1, e2]);
        for m in METHODS {
            assert_eq!(run(&c, m, &[0.0, 2.0], &["x"])[1][0], x, "{} {p1} {p2}", m.name());
        }
    }
}

/// Equal priorities are drawn: over many instants both orders happen, and a run repeats exactly.
#[test]
fn equal_priorities_are_drawn_and_reproducible() {
    // every 0.1 (a clock reset by either event), one of the two non-persistent events runs and stops the other
    let trigger = r#"["geq",["-","time","z"],0.1]"#;
    let e = |id: &str, target: &str| {
        event(id, trigger, "\"priority\":1.0,\"persistent\":false",
            &format!(r#"{{"target":"z","math":"time"}},{{"target":"{target}","math":["+","{target}",1.0]}}"#))
    };
    let c = model("", &[e("a", "x"), e("b", "y")]);
    for m in METHODS {
        let v = run(&c, m, &[0.0, 5.05], &["x", "y"]);
        assert_eq!(v[1][0] + v[1][1], 50.0, "{}: one execution per tick: {:?}", m.name(), v[1]);
        assert!(v[1][0] > 10.0 && v[1][1] > 10.0, "{}: {:?}", m.name(), v[1]);
        assert_eq!(v, run(&c, m, &[0.0, 5.05], &["x", "y"]));
    }
}

/// `y = delay(A, 0.5)`: the history of a state, constant before t0.
#[test]
fn delay_of_a_state_against_the_closed_form() {
    let c = model(r#"{"target":"w","math":["delay","A",0.5]}"#, &[]);
    assert!(c.has_state_events());
    let times: Vec<f64> = (0..=30).map(|k| 0.1 * k as f64).collect();
    for m in METHODS {
        for (t, row) in times.iter().zip(run(&c, m, &times, &["w"])) {
            let want = (-(t - 0.5_f64).max(0.0)).exp();
            assert!((row[0] - want).abs() < 1e-7, "{}: w({t}) = {} not {want}", m.name(), row[0]);
        }
    }
}

/// A delay() in a rate: A' = -delay(A, 1) from a constant history, A = 1 - t on [0, 1], then
/// A = 1 - t + (t - 1)^2 / 2 on [1, 2].
#[test]
fn a_delay_differential_equation_by_steps() {
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"dde","source":{"sbml_sha256":"0"},"constants":[],"discrete":[],
        "states":[{"id":"A","initial":1.0}],"assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{"target":"A","math":["neg",["delay","A",1.0]]}],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    for m in METHODS {
        for (t, row) in [0.5, 1.0, 1.5, 2.0].iter().zip(run(&c, m, &[0.5, 1.0, 1.5, 2.0], &["A"])) {
            let want = if *t <= 1.0 { 1.0 - t } else { 1.0 - t + (t - 1.0) * (t - 1.0) / 2.0 };
            assert!((row[0] - want).abs() < 1e-7, "{}: A({t}) = {} not {want}", m.name(), row[0]);
        }
    }
}

/// A `delay` of time alone is the expression at `t - d`, before t0 too.
#[test]
fn delay_of_time_alone_is_the_expression() {
    let c = model(r#"{"target":"w","math":["delay",["*","time",2.0],0.5]}"#, &[]);
    for m in METHODS {
        for (t, row) in [0.0, 1.0].iter().zip(run(&c, m, &[0.0, 1.0], &["w"])) {
            assert!((row[0] - 2.0 * (t - 0.5)).abs() < 1e-12, "{}: w({t}) = {}", m.name(), row[0]);
        }
    }
}

#[test]
fn refusals() {
    let c = model("", &[event("e", HALF, "\"delay\":1.0", r#"{"target":"y","math":1.0}"#)]);
    let sel = vec![c.reg_of("y").unwrap()];
    let e = c.simulate::<1>(None, &[0.0, 1.0], &sel, &options(Method::Bdf)).unwrap_err();
    assert!(e.to_string().contains("bdf"), "{e}");
    let c = model("", &[event("e", HALF, "\"delay\":-1.0", r#"{"target":"y","math":1.0}"#)]);
    let e = c.simulate::<1>(None, &[0.0, 2.0], &sel, &options(Method::KenCarp5)).unwrap_err();
    assert!(e.to_string().contains("delay of -1"), "{e}");
}

/// History before t0 is the start evaluated at `t - d`: a state started by an initial assignment of time continues
/// that expression backwards (Test Suite cases 00938-00943); and a `delay` in the delay argument.
#[test]
fn history_before_t0_and_a_delayed_delay_argument() {
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"h","source":{"sbml_sha256":"0"},"constants":[],"discrete":[],
        "states":[{"id":"x","initial":null}],
        "assignments":[{"target":"w","math":["delay","x",0.5]},{"target":"z","math":["delay","x",["delay",0.25,1.0]]}],
        "initial_assignments":[{"target":"x","math":["*",3.0,"time"]}],"reactions":[],
        "rate_rules":[{"target":"x","math":1.0}],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    for m in METHODS {
        for (t, row) in [0.0, 0.2, 1.0].iter().zip(run(&c, m, &[0.0, 0.2, 1.0], &["w", "z"])) {
            let w = if *t < 0.5 { 3.0 * (t - 0.5) } else { t - 0.5 };
            let z = if *t < 0.25 { 3.0 * (t - 0.25) } else { t - 0.25 };
            assert!((row[0] - w).abs() < 1e-7 && (row[1] - z).abs() < 1e-7, "{}: at {t}: {row:?}", m.name());
        }
    }
}

/// Without a priority SBML leaves the order open: declaration order unless `event_seed` is given, then a draw per
/// instant, the same for the same seed.
#[test]
fn an_event_seed_draws_the_order_of_events_without_priority() {
    // two events at every whole time; x takes the value of the one that ran last, y counts x = 1
    let events: Vec<String> = (1..=40)
        .map(|k| {
            let ev = |id: &str, v: f64| {
                format!(r#"{{"id":"{id}{k}","trigger":["geq","time",{k}.0],"persistent":true,"initial_value":true,
                    "use_values_from_trigger_time":true,"assignments":[{{"target":"x","math":{v:?}}}]}}"#)
            };
            format!("{},{}", ev("a", 1.0), ev("b", 2.0))
        })
        .collect();
    let c = Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"o","source":{{"sbml_sha256":"0"}},
        "constants":[],"discrete":[{{"id":"x","value":0.0}}],"states":[{{"id":"A","initial":1.0}}],"assignments":[],
        "initial_assignments":[],"reactions":[{{"id":"d","rate":"A","stoichiometry":[["A",-1]]}}],"rate_rules":[],
        "events":[{}],"observables":[],"breakpoints":[]}}"#,
        events.join(",")
    ))
    .unwrap();
    let times: Vec<f64> = (1..=40).map(|k| k as f64 + 0.5).collect();
    let x = c.reg_of("x").unwrap();
    let run = |event_seed| {
        let o = SimOptions { method: Method::KenCarp5, event_seed, ..Default::default() };
        let r = c.simulate::<1>(None, &times, &[x], &o).unwrap();
        r.values.iter().map(|row| row[0][0]).collect::<Vec<f64>>()
    };
    assert!(run(None).iter().all(|&v| v == 2.0));
    let drawn = run(Some(1));
    assert_eq!(drawn, run(Some(1)));
    assert_ne!(drawn, run(Some(2)));
    let ones = drawn.iter().filter(|&&v| v == 1.0).count();
    assert!((8..=32).contains(&ones), "{ones} of 40");
}
