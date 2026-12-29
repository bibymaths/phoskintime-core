//! Event triggers `and(<comparison of time>, <conditions of constants>)` (PhosKinTime's steady export:
//! `and(geq(time, t_rna), lt(preeq_flag, 0.5))`): the conditions gate the event time. Model: A' = kin u − k A,
//! R' = preeq_flag (A − R) (PhosKinTime's reference state: follows A in the rest phase, frozen in the run), an event at t ≥ t_rna (gated by preeq_flag < 0.5) setting R := A. Checks against the closed form with and
//! without pre-equilibration (preeq_flag 1 in the rest phase, 0 in the run), a gate that is false (no event), a
//! falling trigger, lanes with different gates, sensitivities, and the refusals.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions, StepControl};

fn model(trigger: &str) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"ct","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"u","value":2.0}},
                     {{"id":"t_rna","value":1.5}},{{"id":"preeq_flag","value":0.0}}],"discrete":[],
        "states":[{{"id":"A","initial":0.3}},{{"id":"R","initial":0.5}}],"assignments":[],"initial_assignments":[],
        "reactions":[{{"id":"r_in","rate":["*","kin","u"],"stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}}],
        "rate_rules":[{{"target":"R","math":["*","preeq_flag",["-","A","R"]]}}],
        "events":[{{"id":"ev","trigger":{trigger},"persistent":true,"initial_value":true,"use_values_from_trigger_time":true,
                    "assignments":[{{"target":"R","math":"A"}}]}}],
        "observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

const GATED: &str = r#"["and",["geq","time","t_rna"],["lt","preeq_flag",0.5]]"#;

fn opts(m: Method) -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: m, ..Default::default() }
}

fn ci(c: &Compiled, n: &str) -> usize {
    c.const_ids.iter().position(|x| x == n).unwrap()
}

#[test]
fn gated_event_with_and_without_preequilibration() {
    let c = model(GATED);
    let (a, r) = (c.reg_of("A").unwrap(), c.reg_of("R").unwrap());
    let times = [0.0, 1.0, 1.5, 2.0, 4.0];
    let (kin, k, u) = (0.6f64, 0.4f64, 2.0f64);
    let a_free = |t: f64| kin * u / k + (0.3 - kin * u / k) * (-k * t).exp();
    // pre-equilibration in u = 1 with preeq_flag = 1: A(0) = kin/k; then A = (kin/k)(2 − e^{−kt})
    let a_pre = |t: f64| kin / k * (2.0 - (-k * t).exp());
    let pre = Some(PreEquilibration { constants: vec![(ci(&c, "u"), 1.0), (ci(&c, "preeq_flag"), 1.0)], tol: 1e-12 });
    for m in [Method::KenCarp5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        for (p, af) in [(None, &a_free as &dyn Fn(f64) -> f64), (pre.clone(), &a_pre)] {
            let o = SimOptions { preequilibration: p.clone(), ..opts(m) };
            let res = c.simulate::<2>(None, &times, &[a, r], &o).unwrap();
            for (i, &t) in times.iter().enumerate() {
                let before = if p.is_some() { kin / k } else { 0.5 };
                let want_r = if t >= 1.5 { af(1.5) } else { before };
                for q in 0..2 {
                    assert!((res.values[i][0][q] - af(t)).abs() < 1e-7, "{m:?} {p:?} A({t})");
                    assert!((res.values[i][1][q] - want_r).abs() < 1e-7, "{m:?} pre {} R({t}) = {}", p.is_some(), res.values[i][1][q]);
                }
            }
        }
    }
    // the flag set in the run (a lane each): no event in the lane with preeq_flag = 1
    let mut consts: Vec<[f64; 2]> = c.const_default.iter().map(|&v| [v, v]).collect();
    consts[ci(&c, "preeq_flag")] = [0.0, 1.0];
    let res = c.simulate::<2>(Some(&consts), &times, &[r], &opts(Method::KenCarp5)).unwrap();
    assert!((res.values[4][0][0] - a_free(1.5)).abs() < 1e-7);
    // lane 1 is the model whose event never fires (R follows A by its rate rule)
    let never = model(r#"["and",["geq","time","t_rna"],["lt","preeq_flag",-1.0]]"#);
    let alone = never.simulate::<2>(Some(&consts), &times, &[r], &opts(Method::KenCarp5)).unwrap();
    for i in 0..times.len() {
        assert!((res.values[i][0][1] - alone.values[i][0][1]).abs() < 1e-12, "{i}");
    }
    assert!((res.values[4][0][1] - a_free(1.5)).abs() > 1e-3);
}

#[test]
fn gated_falling_trigger_and_several_conditions() {
    // R := A while time < t_rna (initial value false: fires at t0) and both conditions hold
    let c = model(r#"["and",["lt","time","t_rna"],["lt","preeq_flag",0.5],["gt","u",1.0]]"#);
    let r = c.reg_of("R").unwrap();
    let mut consts: Vec<[f64; 2]> = c.const_default.iter().map(|&v| [v, v]).collect();
    consts[ci(&c, "u")] = [2.0, 0.5];
    // initial_value true in the model: a trigger true at t0 does not fire; make one with initial_value false
    let c0 = Compiled::from_json(
        &model_initial_false(r#"["and",["lt","time","t_rna"],["lt","preeq_flag",0.5],["gt","u",1.0]]"#),
    )
    .unwrap();
    let res = c0.simulate::<2>(Some(&consts), &[0.0, 1.0], &[r], &opts(Method::KenCarp5)).unwrap();
    assert_eq!(res.values[0][0][0], 0.3, "fires at t0 where both conditions hold");
    assert_eq!(res.values[0][0][1], 0.5, "u = 0.5: the gate is false");
    let res = c.simulate::<2>(Some(&consts), &[0.0, 1.0], &[r], &opts(Method::KenCarp5)).unwrap();
    assert_eq!(res.values[1][0], [0.5, 0.5], "initial value true: no event");
}

/// the model with initial_value false
fn model_initial_false(trigger: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"ct","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"u","value":2.0}},
                     {{"id":"t_rna","value":1.5}},{{"id":"preeq_flag","value":0.0}}],"discrete":[],
        "states":[{{"id":"A","initial":0.3}},{{"id":"R","initial":0.5}}],"assignments":[],"initial_assignments":[],
        "reactions":[{{"id":"r_in","rate":["*","kin","u"],"stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}}],
        "rate_rules":[{{"target":"R","math":["*","preeq_flag",["-","A","R"]]}}],
        "events":[{{"id":"ev","trigger":{trigger},"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,
                    "assignments":[{{"target":"R","math":"A"}}]}}],
        "observables":[],"breakpoints":[]}}"#
    )
}

#[test]
fn gated_event_sensitivities() {
    // dR(t ≥ 1.5)/dkin, dk = those of A(1.5): A = kin u/k + (0.3 − kin u/k) e^{−kt}
    let c = model(GATED);
    let r = c.reg_of("R").unwrap();
    let (kin, k, u, t) = (0.6f64, 0.4f64, 2.0f64, 1.5f64);
    let x = (-k * t).exp();
    let d_kin = u / k * (1.0 - x);
    let d_k = -kin * u / (k * k) * (1.0 - x) - (0.3 - kin * u / k) * t * x;
    for m in [Method::KenCarp5, Method::Tsit5] {
        let (_, d) = c.jacobian_lanes::<2>(&[kin, k, u, 1.5, 0.0], &[0, 1], &[0.0, 3.0], &[r], &opts(m)).unwrap();
        assert!((d[1][0][0] - d_kin).abs() < 1e-7 && (d[1][0][1] - d_k).abs() < 1e-7, "{m:?}: {:?}", d[1][0]);
        assert_eq!((d[0][0][0], d[0][0][1]), (0.0, 0.0));
    }
}

#[test]
fn refusals() {
    // every other form is a state event, located during the run (tests/state_events.rs)
    for t in [
        r#"["and",["geq","time",1.0],["lt","time",2.0]]"#,
        r#"["and",["gt","A",1.0],["lt","preeq_flag",0.5]]"#,
        r#"["and",["geq","time",1.0],["gt","A",0.5]]"#,
    ] {
        assert!(Compiled::from_json(&model_initial_false(t)).unwrap().has_state_events(), "{t}");
    }
    let e = Compiled::from_json(&model_initial_false(r#"["eq","A",1.0]"#)).err().expect("accepted an eq trigger");
    assert!(format!("{e:?}").contains("eq, neq"), "{e:?}");
    // a timed change of a constant the gate (or the time) reads
    let c = model(GATED);
    for n in ["preeq_flag", "t_rna"] {
        let e = c
            .simulate_changes::<1>(None, &[(0.5, vec![(ci(&c, n), [1.0])])], &[0.0, 2.0], &[], &opts(Method::KenCarp5))
            .unwrap_err();
        assert!(format!("{e:?}").contains("which the time or trigger of event 'ev' reads"), "{e:?}");
    }
    // other constants still change
    c.simulate_changes::<1>(None, &[(0.5, vec![(ci(&c, "u"), [1.0])])], &[0.0, 2.0], &[], &opts(Method::KenCarp5)).unwrap();
}

/// a model with assignments, discrete variables and several events (JSON fragments)
fn custom(assignments: &str, discrete: &str, events: &str) -> Result<Compiled, String> {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"cu","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k","value":0.4}},{{"id":"t_rna","value":1.5}},{{"id":"flag","value":0.0}}],
        "discrete":[{discrete}],
        "states":[{{"id":"A","initial":0.0}},{{"id":"R","initial":0.5}}],"assignments":[{assignments}],
        "initial_assignments":[],
        "reactions":[{{"id":"r_in","rate":1.0,"stoichiometry":[["A",1]]}}],"rate_rules":[],
        "events":[{events}],"observables":[],"breakpoints":[]}}"#
    ))
    .map_err(|e| format!("{e:?}"))
}

fn ev(id: &str, trigger: &str, target: &str, math: &str) -> String {
    format!(
        r#"{{"id":"{id}","trigger":{trigger},"persistent":true,"initial_value":true,"use_values_from_trigger_time":true,
           "assignments":[{{"target":"{target}","math":{math}}}]}}"#
    )
}

#[test]
fn what_varies_cannot_gate_or_time_an_event() {
    // such a trigger is not a time event (with an exact stop) but a state event
    let state = |r: Result<Compiled, String>| assert!(r.unwrap().has_state_events());
    // an assignment of time in the gate, or in the time
    state(custom(r#"{"target":"a","math":"time"}"#, "", &ev("e", r#"["and",["geq","time",2.0],["lt","a",1.0]]"#, "R", r#""A""#)));
    state(custom(r#"{"target":"a","math":["+","time",1.0]}"#, "", &ev("e", r#"["geq","time","a"]"#, "R", r#""A""#)));
    // a variable another event assigns, discrete or constant, directly or through an assignment
    let e1 = ev("e1", r#"["geq","time",1.0]"#, "d", "1.0");
    let e2 = ev("e2", r#"["and",["geq","time",2.0],["lt","d",0.5]]"#, "R", r#""A""#);
    state(custom("", r#"{"id":"d","value":0.0}"#, &format!("{e1},{e2}")));
    let e1c = ev("e1", r#"["geq","time",1.0]"#, "flag", "1.0");
    let e2c = ev("e2", r#"["and",["geq","time",2.0],["lt","g",0.5]]"#, "R", r#""A""#);
    state(custom(r#"{"target":"g","math":["*",2.0,"flag"]}"#, "", &format!("{e1c},{e2c}")));
    // an assignment of constants only is fine, and a timed change through it is refused
    let c = custom(
        r#"{"target":"g","math":["*",2.0,"flag"]},{"target":"b","math":["*",3.75,"k"]}"#,
        "",
        &ev("e", r#"["and",["gt","time","b"],["lt","g",0.5]]"#, "R", r#""A""#),
    )
    .unwrap();
    let o = opts(Method::KenCarp5);
    let r = c.simulate::<1>(None, &[0.0, 3.0], &[c.reg_of("R").unwrap()], &o).unwrap();
    assert!((r.values[1][0][0] - 1.5).abs() < 1e-9, "R = A(1.5) = 1.5: {}", r.values[1][0][0]);
    for n in ["flag", "k"] {
        let e = c.simulate_changes::<1>(None, &[(0.5, vec![(ci(&c, n), [1.0])])], &[0.0, 3.0], &[], &o).unwrap_err();
        assert!(format!("{e:?}").contains("which the time or trigger of event 'e' reads"), "{e:?}");
    }
    // forward sensitivities refuse a differentiated constant the event time reads through an assignment
    let e = c.jacobian_lanes::<2>(&[0.4, 1.5, 0.0], &[0], &[0.0, 3.0], &[c.reg_of("R").unwrap()], &o).unwrap_err();
    assert!(format!("{e:?}").contains("event time that depends on a differentiated constant"), "{e:?}");
}

#[test]
fn reversed_and_strict_comparisons_with_a_gate() {
    // ["lt", "t_rna", "time"] is time > t_rna; R := A at 1.5 (A = t)
    for trig in [r#"["and",["lt","t_rna","time"],["lt","flag",0.5]]"#, r#"["and",["lt","flag",0.5],["gt","time","t_rna"]]"#] {
        let c = custom("", "", &ev("e", trig, "R", r#""A""#)).unwrap();
        for m in [Method::KenCarp5, Method::Radau5, Method::Bdf, Method::Lsoda] {
            let r = c.simulate::<1>(None, &[0.0, 1.0, 3.0], &[c.reg_of("R").unwrap()], &opts(m)).unwrap();
            assert_eq!(r.values[1][0][0], 0.5, "{m:?} {trig}");
            assert!((r.values[2][0][0] - 1.5).abs() < 1e-8, "{m:?} {trig}: {}", r.values[2][0][0]);
        }
    }
}

#[test]
fn a_trigger_that_holds_during_preequilibration_is_refused() {
    // t_rna = 0 = t0 and the gate u < 1.5: it holds in the rest phase (u = 1) and not in the run (u = 2) — refused;
    // PhosKinTime's export (the gate false in the rest phase, true in the run) fires at t0 after the switch
    let t0 = |trig: &str| {
        Compiled::from_json(&model_initial_false(trig).replace(r#"{"id":"t_rna","value":1.5}"#, r#"{"id":"t_rna","value":0.0}"#))
            .unwrap()
    };
    let c = t0(r#"["and",["geq","time","t_rna"],["lt","u",1.5]]"#);
    let (u, flag, a, r) = (ci(&c, "u"), ci(&c, "preeq_flag"), c.reg_of("A").unwrap(), c.reg_of("R").unwrap());
    let pre = SimOptions {
        preequilibration: Some(PreEquilibration { constants: vec![(u, 1.0), (flag, 1.0)], tol: 1e-12 }),
        ..opts(Method::KenCarp5)
    };
    let e = c.simulate::<1>(None, &[0.0, 1.0], &[r], &pre).unwrap_err();
    assert!(format!("{e:?}").contains("whose trigger holds during pre-equilibration"), "{e:?}");
    let pk = t0(GATED);
    let res = pk.simulate::<1>(None, &[0.0, 1.0], &[a, r], &pre).unwrap();
    assert!((res.values[0][1][0] - 1.5).abs() < 1e-9 && (res.values[0][0][0] - 1.5).abs() < 1e-9, "R := A* at t0: {:?}", res.values[0]);
}

/// Per-lane step control (a batch of independent sets): a lane whose pre-equilibration fails reports that, as its set
/// alone does, even when its own trigger holds in the rest phase; the trigger check takes only the other lanes, which
/// run as their sets alone.
#[test]
fn a_lane_that_fails_preequilibration_is_not_refused_for_its_trigger() {
    let c = Compiled::from_json(
        &model_initial_false(r#"["and",["geq","time","t_rna"],["lt","k",0.0]]"#)
            .replace(r#"{"id":"t_rna","value":1.5}"#, r#"{"id":"t_rna","value":0.0}"#),
    )
    .unwrap();
    let (u, flag, k) = (ci(&c, "u"), ci(&c, "preeq_flag"), ci(&c, "k"));
    let sel = [c.reg_of("A").unwrap(), c.reg_of("R").unwrap()];
    let o = SimOptions {
        preequilibration: Some(PreEquilibration { constants: vec![(u, 1.0), (flag, 1.0)], tol: 1e-12 }),
        step_control: StepControl::PerLane,
        ..opts(Method::KenCarp5)
    };
    let times = [0.0, 0.5, 2.0];
    // lane 2: k < 0, no stable rest state, and its gate k < 0 holds at t0
    let ks = [0.4, 0.7, -0.3, 0.25];
    let set = |q: usize| -> Vec<f64> {
        let mut v = c.const_default.clone();
        v[k] = ks[q];
        v
    };
    let consts: Vec<[f64; 4]> = (0..c.const_default.len()).map(|i| std::array::from_fn(|q| set(q)[i])).collect();
    let r = c.simulate::<4>(Some(&consts), &times, &sel, &o).expect("the other lanes run");
    for q in 0..4 {
        let one: Vec<[f64; 1]> = set(q).iter().map(|&v| [v]).collect();
        match c.simulate::<1>(Some(&one), &times, &sel, &o) {
            Ok(a) => {
                assert!(r.lane_errors[q].is_none(), "lane {q}: {:?}", r.lane_errors[q]);
                for (ra, rb) in a.values.iter().zip(&r.values) {
                    for (x, y) in ra.iter().zip(rb) {
                        assert_eq!(x[0].to_bits(), y[q].to_bits(), "lane {q}");
                    }
                }
            }
            Err(pkt_model::error::CoreError::SolveFailed { reason, time, .. }) => {
                assert_eq!(q, 2);
                assert_eq!(r.lane_errors[q].as_deref(), Some(format!("solve failed at t = {time}: {reason}").as_str()));
            }
            Err(e) => panic!("lane {q} alone: {e:?}"),
        }
    }
    assert!(r.lane_errors[2].as_deref().is_some_and(|e| e.contains("pre-equilibration")), "{:?}", r.lane_errors[2]);
}
