//! Switch times that are expressions of constants: the solver stops around them, for each parameter vector.

use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions, StepControl};

/// x' = 0 until `on + 1`, then r: written both as `time < on + 1` and as `time - on > 1`; x(t) = r max(0, t - on - 1).
fn model() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"m","source":null,
        "constants":[{"id":"on","value":2.0},{"id":"r","value":1.0}],"discrete":[],
        "states":[{"id":"x","initial":0.0},{"id":"y","initial":0.0}],
        "assignments":[{"target":"u","math":["piecewise",0.0,["lt","time",["+","on",1.0]],"r"]},
                       {"target":"v","math":["piecewise","r",["gt",["-","time","on"],1.0],0.0]}],
        "initial_assignments":[],"reactions":[],"rate_rules":[{"target":"x","math":"u"},{"target":"y","math":"v"}],
        "events":[],"observables":[],"breakpoints":[]}"#,
    )
    .expect("model")
}

const METHODS: [Method; 5] = [Method::Tsit5, Method::Kvaerno5, Method::KenCarp5, Method::Bdf, Method::Radau5];

fn options(method: Method) -> SimOptions {
    SimOptions { rtol: 1e-8, atol: 1e-8, method, ..SimOptions::default() }
}

#[test]
fn a_parameter_valued_switch_time_is_a_stop_of_each_run() {
    let c = model();
    assert!(!c.assign_ids.iter().any(|i| i.starts_with("__switch")));
    let sel: Vec<u32> = ["x", "y"].iter().map(|n| c.reg_of(n).unwrap()).collect();
    for m in METHODS.into_iter().chain([SimOptions::default().method]) {
        for on in [2.0, 0.37, 7.77] {
            let r = c.simulate::<1>(Some(&[[on], [1.0]]), &[0.0, 20.0], &sel, &options(m)).expect("simulate");
            for q in &r.values[1] {
                assert!((q[0] - (20.0 - on - 1.0)).abs() < 1e-12, "{m:?} {on}: {:e}", q[0] - (20.0 - on - 1.0));
            }
        }
    }
    for step_control in [StepControl::Shared, StepControl::PerLane] {
        let o = SimOptions { step_control, ..options(Method::KenCarp5) };
        // an output at a switch time itself, too
        let r = c.simulate::<2>(Some(&[[2.0, 0.37], [1.0, 1.0]]), &[0.0, 3.0, 20.0], &sel, &o).expect("lanes");
        for q in &r.values[2] {
            assert!((q[0] - 17.0).abs() < 1e-12 && (q[1] - 18.63).abs() < 1e-12, "{step_control:?} {q:?}");
        }
        for q in &r.values[1] {
            assert!(q[0].abs() < 1e-12 && (q[1] - 1.63).abs() < 1e-12, "{step_control:?} at 3: {q:?}");
        }
    }
}

/// The derivative with respect to the rate (the switch time's own carries no jump term: not tested).
#[test]
fn sensitivities_follow_the_stops_of_a_switch_time() {
    let c = model();
    let sel = [c.reg_of("x").unwrap()];
    for m in [Method::Tsit5, Method::KenCarp5, Method::Bdf] {
        let j = c.jacobian_flat_from::<8>(&[2.0, 1.5], &[1], &[0.0, 20.0], &sel, &options(m), None).expect("jacobian");
        let d = j.row(1, 0)[0];
        assert!((d - 17.0).abs() < 1e-10, "{m:?}: {d}");
    }
}

#[test]
fn adjoint_gradients_follow_the_stops_of_a_switch_time() {
    use pkt_sim::adjoint::{Adjoint, Checkpoint};
    let c = model();
    let sel = [c.reg_of("x").unwrap()];
    for m in [Method::Tsit5, Method::Kvaerno5, Method::KenCarp5] {
        for how in [Adjoint::Discrete(Checkpoint::All), Adjoint::Interpolated, Adjoint::Backsolve] {
            let loss = |_: &[Vec<[f64; 1]>]| ([0.0], vec![vec![[0.0]], vec![[1.0]]]);
            let g = c.gradient::<1>(Some(&[[2.0], [1.5]]), &[0.0, 20.0], &sel, &options(m), how, &loss).expect("adjoint");
            assert!((g.grad[1][0] - 17.0).abs() < 1e-7, "{m:?} {how:?}: {}", g.grad[1][0]);
        }
    }
}

#[test]
fn a_switch_time_at_the_start_is_solvable() {
    let c = model();
    let sel = [c.reg_of("x").unwrap()];
    for m in METHODS {
        // on = -1: the switch is at t0 = 0
        let r = c.simulate::<1>(Some(&[[-1.0], [1.0]]), &[0.0, 20.0], &sel, &options(m)).expect("simulate");
        assert!((r.values[1][0][0] - 20.0).abs() < 1e-12, "{m:?}: {}", r.values[1][0][0]);
    }
}
