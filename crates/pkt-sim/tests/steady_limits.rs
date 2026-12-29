//! `Compiled::steady_state_at` (the rest state from a guess, with limits) and `Compiled::rest_report`, on invented
//! models with closed forms.
use pkt_sim::solver::Compiled;
use pkt_sim::steady::{RestLimits, RestStatus};

/// Reactions `(id, rate, stoichiometry)` over states `(id, initial)`; `extra`: more top-level fields.
fn model(constants: &str, states: &str, reactions: &str, extra: &str) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"m","source":{{"sbml_sha256":"0"}},
        "constants":[{constants}],"discrete":[],"states":[{states}],"assignments":[],{extra}
        "reactions":[{reactions}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

/// A' = kin - k A: rest kin / k, eigenvalue -k.
fn decay(kin: f64, k: f64, extra: &str) -> Compiled {
    model(
        &format!(r#"{{"id":"kin","value":{kin}}},{{"id":"k","value":{k}}}"#),
        r#"{"id":"A","initial":0.0}"#,
        r#"{"id":"in","rate":"kin","stoichiometry":[["A",1]]},
           {"id":"out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}"#,
        &format!(r#""initial_assignments":[],{extra}"#),
    )
}

/// A <-> B (k1 = 2, k2 = 3): one conservation law, A* = 0.6 (A + B), eigenvalue -5.
fn pair() -> Compiled {
    model(
        r#"{"id":"k1","value":2.0},{"id":"k2","value":3.0}"#,
        r#"{"id":"A","initial":1.0},{"id":"B","initial":0.0}"#,
        r#"{"id":"f","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
           {"id":"r","rate":["*","k2","B"],"stoichiometry":[["B",-1],["A",1]]}"#,
        r#""initial_assignments":[],"#,
    )
}

fn limits<'a>() -> RestLimits<'a> {
    RestLimits::default()
}

#[test]
fn converges_from_a_guess_and_keeps_conserved_totals() {
    let c = decay(1.5, 0.5, "");
    let o = c.steady_state_at::<1>(None, 0.0, Some(&[[7.0]]), 1e-8, &limits()).unwrap();
    assert_eq!(o.status, [RestStatus::Converged]);
    assert!(o.info.accepted[0] && !o.cancelled);
    assert!((o.y[0][0] - 3.0).abs() < 1e-9);
    assert!(o.time[0] > 0.0);
    assert!((o.info.max_real_eigenvalue[0] + 0.5).abs() < 1e-12);

    let c = pair();
    let o = c.steady_state_at::<1>(None, 0.0, Some(&[[1.0], [4.0]]), 1e-8, &limits()).unwrap();
    assert!(o.info.accepted[0]);
    assert!((o.y[0][0] - 3.0).abs() < 1e-9 && (o.y[1][0] - 2.0).abs() < 1e-9, "{:?}", o.y);
}

#[test]
fn without_a_guess_the_bits_are_the_steady_start_s() {
    let c = decay(1.5, 0.5, r#""steady_state":{"t_hold":0.0,"tol":1e-8},"#);
    let (y, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
    for l in [limits(), RestLimits { max_time: Some(1e300), wall_time: Some(1e6), cancel: Some(&|| false), ..limits() }] {
        let o = c.steady_state_at::<1>(None, 0.0, None, 1e-8, &l).unwrap();
        assert_eq!(o.y[0][0].to_bits(), y[0][0].to_bits());
        assert_eq!(o.info.max_abs_rate[0].to_bits(), info.max_abs_rate[0].to_bits());
    }
}

#[test]
fn limits_give_their_status() {
    let slow = decay(1.0, 1e-3, "");
    let o = slow.steady_state_at::<1>(None, 0.0, None, 1e-8, &RestLimits { max_time: Some(1e-3), ..limits() }).unwrap();
    assert_eq!(o.status, [RestStatus::MaxTime]);
    assert!(!o.info.accepted[0] && o.time[0] >= 1e-3 && o.time[0] < 1.0, "{}", o.time[0]);

    let o = slow.steady_state_at::<1>(None, 0.0, None, 1e-8, &RestLimits { wall_time: Some(1e-12), ..limits() }).unwrap();
    assert_eq!(o.status, [RestStatus::WallTime]);
    assert!(!o.info.accepted[0] && !o.info.stability_checked);

    // a limit reached after convergence changes nothing
    let o = slow.steady_state_at::<1>(None, 0.0, Some(&[[1000.0]]), 1e-8, &RestLimits { max_time: Some(1e-3), ..limits() });
    let o = o.unwrap();
    assert_eq!(o.status, [RestStatus::Converged]);
    assert!(o.info.accepted[0]);
}

#[test]
fn cancel_stops_the_search() {
    let slow = decay(1.0, 1e-3, "");
    let o = slow.steady_state_at::<1>(None, 0.0, None, 1e-8, &RestLimits { cancel: Some(&|| true), ..limits() }).unwrap();
    assert!(o.cancelled);
    assert_eq!(o.time, [0.0]);
}

#[test]
fn failed_and_unstable() {
    let grows = model(
        "",
        r#"{"id":"A","initial":0.0}"#,
        r#"{"id":"in","rate":1.0,"stoichiometry":[["A",1]]}"#,
        r#""initial_assignments":[],"#,
    );
    let o = grows.steady_state_at::<1>(None, 0.0, None, 1e-8, &limits()).unwrap();
    assert_eq!(o.status, [RestStatus::Failed]);
    assert!(!o.info.accepted[0] && o.info.reason[0].is_some());

    // A' = A - 1 at its rest state 1: converged, refused (eigenvalue +1)
    let unstable = model(
        "",
        r#"{"id":"A","initial":1.0}"#,
        r#"{"id":"g","rate":["-","A",1.0],"stoichiometry":[["A",1]]}"#,
        r#""initial_assignments":[],"#,
    );
    let o = unstable.steady_state_at::<1>(None, 0.0, None, 1e-8, &limits()).unwrap();
    assert_eq!(o.status, [RestStatus::Converged]);
    assert!(!o.info.accepted[0]);
    assert!((o.info.max_real_eigenvalue[0] - 1.0).abs() < 1e-12);
}

#[test]
fn bad_arguments() {
    let c = decay(1.0, 1.0, "");
    assert!(c.steady_state_at::<1>(None, 0.0, None, 0.0, &limits()).is_err());
    assert!(c.steady_state_at::<1>(None, 0.0, Some(&[[1.0], [2.0]]), 1e-8, &limits()).is_err());
    for l in [RestLimits { max_time: Some(0.0), ..limits() }, RestLimits { wall_time: Some(f64::NAN), ..limits() }] {
        assert!(c.steady_state_at::<1>(None, 0.0, None, 1e-8, &l).is_err());
    }
    assert!(c.rest_report::<1>(None, 0.0, 0.0, &[]).is_err());
}

#[test]
fn rest_report_values() {
    let c = decay(1.5, 0.5, "");
    let r = c.rest_report::<1>(None, 0.0, 0.0, &[[1.0]]).unwrap();
    assert_eq!(r.max_abs_rate, [1.0]);
    assert_eq!(r.min_state, [1.0]);
    assert_eq!(r.max_real_eigenvalue, [Some(-0.5)]);
    assert_eq!(r.conservation_laws, 0);

    let r = pair().rest_report::<1>(None, 0.0, 0.0, &[[1.0], [4.0]]).unwrap();
    assert_eq!(r.max_abs_rate, [10.0]);
    assert_eq!(r.min_state, [1.0]);
    assert!((r.max_real_eigenvalue[0].unwrap() + 5.0).abs() < 1e-12);
    assert_eq!(r.conservation_laws, 1);
}

#[test]
fn a_simulated_time_limit_refuses_a_state_not_reached_in_time() {
    // A' = 1 - 1e-3 A from 0: max |dy/dt| = exp(-1e-3 t) <= 1e-8 from t = 1e3 ln 1e8 = 18420.7
    let slow = decay(1.0, 1e-3, "");
    let plain = slow.steady_state_at::<1>(None, 0.0, None, 1e-8, &limits()).unwrap();
    let within = |t: f64| {
        let l = RestLimits { max_simulated_time: Some(t), ..limits() };
        slow.steady_state_at::<1>(None, 0.0, None, 1e-8, &l).unwrap()
    };
    let o = within(1e4);
    assert_eq!(o.status, [RestStatus::MaxTime]);
    assert!(!o.info.accepted[0] && o.time[0] == 1e4, "{}", o.time[0]);
    assert!((o.info.max_abs_rate[0] / (-10.0f64).exp() - 1.0).abs() < 1e-3, "{}", o.info.max_abs_rate[0]);
    assert!(o.info.reason[0].as_ref().unwrap().contains("simulated-time limit of 10000"));
    // within the limit: the search's own states and record, the time the simulated one
    let o = within(1e7);
    assert_eq!(o.status, [RestStatus::Converged]);
    assert!(o.info.accepted[0] && o.time[0] > 18420.0 && o.time[0] < 1e7, "{}", o.time[0]);
    assert_eq!(o.y[0][0].to_bits(), plain.y[0][0].to_bits());
    assert_eq!(o.info.max_abs_rate[0].to_bits(), plain.info.max_abs_rate[0].to_bits());
    // a start at rest needs no time, and input errors
    let l = RestLimits { max_simulated_time: Some(1e-30), ..limits() };
    let o = slow.steady_state_at::<1>(None, 0.0, Some(&[[1000.0]]), 1e-8, &l).unwrap();
    assert!(o.info.accepted[0] && o.time[0] == 0.0);
    for t in [0.0, f64::NAN] {
        let l = RestLimits { max_simulated_time: Some(t), ..limits() };
        assert!(slow.steady_state_at::<1>(None, 0.0, None, 1e-8, &l).is_err());
    }
    // time held at t0: a drive of time does not move
    let c = model(
        r#"{"id":"k","value":1.0}"#,
        r#"{"id":"A","initial":0.0}"#,
        r#"{"id":"in","rate":["+",1.0,"time"],"stoichiometry":[["A",1]]},
           {"id":"out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}"#,
        r#""initial_assignments":[],"#,
    );
    let l = RestLimits { max_simulated_time: Some(100.0), ..limits() };
    let o = c.steady_state_at::<1>(None, 2.0, None, 1e-8, &l).unwrap();
    assert!(o.info.accepted[0] && (o.y[0][0] - 3.0).abs() < 1e-9, "{:?}", o.status);
}
