//! A rate that jumps in the state (invented): an implicit stage has no solution across the jump until the step is
//! shorter than the jump's size allows at the tolerances, far below `1e-13` of the time at tight ones.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions, StepControl};

/// `x' = -ceil(5 x)! / 11`, `x(0) = 1`: the rate is -ceil(5 x)!/11, constant between the multiples of 1/5.
fn model(events: &str) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":null,"constants":[],"discrete":[],
        "states":[{{"id":"x","initial":1.0}}],"assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{{"target":"x","math":["/",["*",-1.0,["factorial",["ceil",["*",5.0,"x"]]]],11.0]}}],
        "events":[{events}],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

/// Piece by piece from x = 1: level `n` runs from n/5 down to (n-1)/5 at rate n!/11.
fn exact(t: f64) -> f64 {
    let (mut x, mut at) = (1.0, 0.0);
    for n in (1..=5u32).rev() {
        let rate = f64::from((1..=n).product::<u32>()) / 11.0;
        let dt = 0.2 / rate;
        if t <= at + dt {
            return x - rate * (t - at);
        }
        (x, at) = (x - 0.2, at + dt);
    }
    x - (t - at) / 11.0
}

fn check<const W: usize>(c: &Compiled, o: &SimOptions) {
    let times: Vec<f64> = (0..=8).map(|i| i as f64 * 0.25).collect();
    let r = c.simulate::<W>(None, &times, &[c.reg_of("x").unwrap()], o).unwrap();
    for (i, &t) in times.iter().enumerate() {
        for q in 0..W {
            let got = r.values[i][0][q];
            assert!((got - exact(t)).abs() < 1e-9, "{:?} W={W} t={t}: {got} vs {}", o.step_control, exact(t));
        }
    }
}

fn tight(step_control: StepControl) -> SimOptions {
    SimOptions { rtol: 1e-12, atol: 1e-16, method: Method::KenCarp5, step_control, ..Default::default() }
}

#[test]
fn an_implicit_method_passes_a_jump_in_the_rate() {
    let c = model("");
    check::<1>(&c, &tight(StepControl::Shared));
    check::<4>(&c, &tight(StepControl::Shared));
    check::<4>(&c, &tight(StepControl::PerLane));
}

#[test]
fn and_with_a_state_event_in_the_model() {
    // never fires: the run takes the state-event path
    let c = model(
        r#"{"id":"e","trigger":["lt","x",-5.0],"persistent":true,"initial_value":true,
            "use_values_from_trigger_time":true,"assignments":[{"target":"x","math":1.0}]}"#,
    );
    check::<1>(&c, &tight(StepControl::Shared));
}
