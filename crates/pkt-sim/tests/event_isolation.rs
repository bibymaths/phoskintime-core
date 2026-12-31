//! Event isolation (`SimOptions::event_isolation`, G-12) on an invented model whose state is a parabola in time,
//! X(t) = c + ε - k (t - 0.6)², integrated exactly by the Runge-Kutta steps and their cubic Hermite interpolant.
//! With one step over [0, 1], X > c only on (0.55, 0.65), between the samples at 0.5 and 0.75: the four samples
//! miss the switch, isolation (the margin's critical point 0.6 added) finds it.
use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions};

fn model() -> Compiled {
    let (c, eps, k, tp) = (1.0, 0.0025, 1.0, 0.6);
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"iso","source":{{"sbml_sha256":"0"}},
        "constants":[],"discrete":[{{"id":"n","value":0.0}}],
        "states":[{{"id":"X","initial":{x0}}},{{"id":"V","initial":{v0}}}],"assignments":[],"initial_assignments":[],
        "reactions":[],"rate_rules":[{{"target":"X","math":"V"}},{{"target":"V","math":{a}}}],
        "events":[{{"id":"up","trigger":["gt","X",{c}],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,
                    "assignments":[{{"target":"n","math":["+","n",1]}}]}}],
        "observables":[],"breakpoints":[]}}"#,
        x0 = c + eps - k * tp * tp,
        v0 = 2.0 * k * tp,
        a = -2.0 * k,
    );
    Compiled::from_json(&m).unwrap()
}

#[test]
fn isolation_finds_the_switch_the_samples_miss() {
    let c = model();
    let sel = [c.reg_of("n").unwrap(), c.reg_of("X").unwrap()];
    for m in [Method::Tsit5, Method::Kvaerno5, Method::KenCarp5] {
        let base = SimOptions { method: m, controller: Controller::constant(1.0), rtol: 1e-12, atol: 1e-12, ..Default::default() };
        let plain = c.simulate::<1>(None, &[0.0, 1.0], &sel, &base).unwrap();
        let iso = c.simulate::<1>(None, &[0.0, 1.0], &sel, &SimOptions { event_isolation: true, ..base.clone() }).unwrap();
        eprintln!("{}: fired plain {} isolation {}", m.name(), plain.values[1][0][0], iso.values[1][0][0]);
        assert_eq!(plain.values[1][0][0], 0.0, "{}: the samples should miss it", m.name());
        assert_eq!(iso.values[1][0][0], 1.0, "{}", m.name());
    }
}
