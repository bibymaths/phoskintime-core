//! A failed solve in `Problem::evaluate` / `evaluate_recorded` is reported with the lane and the model time the
//! solver failed at. Invented model: y' = k y^2, y(0) = 1, which blows up at t = 1/k.
use pkt_model::error::CoreError;
use pkt_problem::problem::Problem;
use pkt_sim::rk::Method;
use pkt_sim::solver::SimOptions;

fn problem() -> Problem {
    Problem::from_json(
        r#"{"format":"phoskintime-core-problem/1","source":{},
        "model":{"format":"phoskintime-core-model/1","id":"b","source":{"sbml_sha256":"0"},
          "constants":[{"id":"k","value":0.1}],"discrete":[],"states":[{"id":"y","initial":1.0}],"assignments":[],
          "initial_assignments":[],"reactions":[{"id":"r","rate":["*","k",["*","y","y"]],"stoichiometry":[["y",1]]}],
          "rate_rules":[],"events":[],"observables":[{"id":"o","math":"y","noise":1.0}],"breakpoints":[]},
        "parameters":[{"id":"k","scale":"lin","lower":0.01,"upper":5.0,"nominal":0.1,"estimate":true}],
        "measurements":[{"observable":"o","time":0.25,"value":1.0},{"observable":"o","time":1.0,"value":1.1}],
        "t0":0.0}"#,
    )
    .unwrap()
}

/// (lane, time, reason) of the error
fn failed<T>(r: Result<T, CoreError>) -> (Option<usize>, f64, String) {
    match r {
        Err(CoreError::SolveFailed { lane, reason, time }) => (lane, time, reason),
        Err(e) => panic!("another error: {e}"),
        Ok(_) => panic!("solved"),
    }
}

#[test]
fn a_failed_solve_carries_its_lane_and_time() {
    let p = problem();
    // k = 2: the solution blows up at t = 0.5, between the two measurements
    for m in [Method::Sdirk4, Method::KenCarp5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        let o = SimOptions { method: m, ..Default::default() };
        let (lane, time, reason) = failed(p.evaluate(&[2.0], &o));
        assert_eq!(lane, Some(0), "{m:?}: {reason}");
        assert!((time - 0.5).abs() < 0.01, "{m:?}: t = {time}: {reason}");
        let (lane_r, time_r, reason_r) = failed(p.evaluate_recorded(&[2.0], &o));
        assert_eq!((lane_r, time_r.to_bits(), reason_r), (lane, time.to_bits(), reason), "{m:?}");
        assert!(p.evaluate(&[0.1], &o).is_ok(), "{m:?}");
    }
}

#[test]
fn a_refused_controller_setting_is_an_input_error() {
    let p = problem();
    let mut o = SimOptions { method: Method::Bdf, ..Default::default() };
    o.controller.safety = 0.8;
    for r in [p.evaluate(&[0.1], &o).map(|_| ()), p.evaluate_recorded(&[0.1], &o).map(|_| ())] {
        match r {
            Err(CoreError::Input(m)) => assert!(m.contains("safety") && m.contains("bdf"), "{m}"),
            other => panic!("{other:?}"),
        }
    }
}
