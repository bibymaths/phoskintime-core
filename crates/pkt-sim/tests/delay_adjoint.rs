//! The interpolated adjoint through `delay()` (G-11): gradients of a loss on the outputs of invented delay
//! equations against central differences, for the constants: the delays among them, and the start values (set by
//! constants through initial assignments, so the history before t0, which is the start, moves with them). Also the
//! general forms: a delayed expression of states and time, a delay that is an expression of constants, and an output
//! (an assignment) that reads a delayed value.
use pkt_sim::adjoint::Adjoint;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model(two: bool) -> Compiled {
    let (states, rules) = if two {
        (
            r#"[{"id":"X","initial":1.0},{"id":"Y","initial":0.3}]"#,
            r#"[{"target":"X","math":["-",["*","b",["delay","Y","tau"]],["*","k","X"]]},
               {"target":"Y","math":["-",["/","X",["+",1,["delay","X","tau2"]]],["*","c","Y"]]}]"#,
        )
    } else {
        (r#"[{"id":"X","initial":1.0}]"#, r#"[{"target":"X","math":["neg",["*","k",["delay","X","tau"]]]}]"#)
    };
    let ias = if two {
        r#"[{"target":"X","math":"x0"},{"target":"Y","math":"y0"}]"#
    } else {
        r#"[{"target":"X","math":"x0"}]"#
    };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"d","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k","value":0.9}},{{"id":"tau","value":0.7}},{{"id":"b","value":0.6}},{{"id":"c","value":0.5}},{{"id":"tau2","value":0.45}},
          {{"id":"x0","value":1.0}},{{"id":"y0","value":0.3}}],
        "discrete":[],"states":{states},"assignments":[],"initial_assignments":{ias},"reactions":[],
        "rate_rules":{rules},"events":[],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

#[test]
fn delay_adjoint_matches_differences() {
    for two in [false, true] {
        let c = model(two);
        let names: &[&str] = if two { &["X", "Y"] } else { &["X"] };
        let sel: Vec<u32> = names.iter().map(|n| c.reg_of(n).unwrap()).collect();
        let times = [0.5, 1.3, 2.2, 3.0, 4.1, 5.0];
        let o = SimOptions { method: Method::KenCarp5, rtol: 1e-10, atol: 1e-12, delay_history_control: true, ..Default::default() };
        let target = |t: f64| 0.4 * (-0.3 * t).exp();
        let loss = |v: &[Vec<[f64; 1]>]| -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
            let mut l = 0.0;
            let seeds = v
                .iter()
                .zip(&times)
                .map(|(row, &t)| {
                    row.iter()
                        .map(|x| {
                            let r = x[0] - target(t);
                            l += 0.5 * r * r;
                            [r]
                        })
                        .collect()
                })
                .collect();
            ([l], seeds)
        };
        let p0 = [0.9, 0.7, 0.6, 0.5, 0.45, 1.0, 0.3];
        let lanes = |p: &[f64]| -> Vec<[f64; 1]> { p.iter().map(|&v| [v]).collect() };
        for how in [Adjoint::Interpolated, Adjoint::Discrete(pkt_sim::adjoint::Checkpoint::All)] {
        let g = c.gradient::<1>(Some(&lanes(&p0)), &times, &sel, &o, how, &loss).unwrap();
        let cost = |p: &[f64]| loss(&c.simulate::<1>(Some(&lanes(p)), &times, &sel, &o).unwrap().values).0[0];
        let h = 1e-6;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for k in 0..p0.len() {
            let (mut a, mut b) = (p0, p0);
            a[k] += h;
            b[k] -= h;
            let fd = (cost(&a) - cost(&b)) / (2.0 * h);
            eprintln!("two {two} constant {k}: adjoint {:.10e} fd {fd:.10e}", g.grad[k][0]);
            scale = scale.max(fd.abs());
            worst = worst.max((g.grad[k][0] - fd).abs());
        }
        eprintln!("two {two} {how:?}: worst {worst:.2e} of {scale:.2e}");
        assert!(worst <= 1e-6 * scale, "{how:?} {worst}");
        }
    }
}

#[test]
fn other_adjoints_and_forms_are_refused() {
    let c = model(false);
    let sel = [c.reg_of("X").unwrap()];
    let o = SimOptions { method: Method::KenCarp5, ..Default::default() };
    let loss = |v: &[Vec<[f64; 1]>]| ([0.0], v.iter().map(|r| r.iter().map(|_| [1.0]).collect()).collect());
    assert!(c.gradient::<1>(None, &[1.0], &sel, &o, Adjoint::Discrete(pkt_sim::adjoint::Checkpoint::Every(2)), &loss).is_err());
    assert!(c.gradient::<1>(None, &[1.0], &sel, &o, Adjoint::Backsolve, &loss).is_err());
}

fn general() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"g","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.9},{"id":"tau","value":0.35},{"id":"b","value":0.6},{"id":"c","value":0.5},
          {"id":"tau2","value":0.45},{"id":"x0","value":1.0},{"id":"y0","value":0.3},{"id":"s","value":1.7},{"id":"tau3","value":0.8}],
        "discrete":[],"states":[{"id":"X","initial":1.0},{"id":"Y","initial":0.3}],
        "assignments":[{"target":"obs","math":["*","s",["delay","X","tau3"]]}],
        "initial_assignments":[{"target":"X","math":"x0"},{"target":"Y","math":"y0"}],"reactions":[],
        "rate_rules":[{"target":"X","math":["+",["neg",["*","k","X"]],["*","b",["delay",["*","Y",["+",1,["*",0.2,"time"]]],["*",2,"tau"]]]]},
                      {"target":"Y","math":["-",["/","X",["+",1,["delay",["*","X","Y"],"tau2"]]],["*","c","Y"]]}],
        "events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

#[test]
fn general_delay_forms_and_delayed_outputs() {
    let c = general();
    let sel: Vec<u32> = ["X", "Y", "obs"].iter().map(|n| c.reg_of(n).unwrap()).collect();
    let times = [0.5, 1.3, 2.2, 3.0, 4.1, 5.0];
    let o = SimOptions { method: Method::KenCarp5, rtol: 1e-10, atol: 1e-12, delay_history_control: true, ..Default::default() };
    let target = |t: f64| 0.4 * (-0.3 * t).exp();
    let loss = |v: &[Vec<[f64; 1]>]| -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
        let mut l = 0.0;
        let seeds = v
            .iter()
            .zip(&times)
            .map(|(row, &t)| {
                row.iter()
                    .map(|x| {
                        let r = x[0] - target(t);
                        l += 0.5 * r * r;
                        [r]
                    })
                    .collect()
            })
            .collect();
        ([l], seeds)
    };
    let p0 = [0.9, 0.35, 0.6, 0.5, 0.45, 1.0, 0.3, 1.7, 0.8];
    let lanes = |p: &[f64]| -> Vec<[f64; 1]> { p.iter().map(|&v| [v]).collect() };
    for how in [Adjoint::Interpolated, Adjoint::Discrete(pkt_sim::adjoint::Checkpoint::All)] {
    let g = c.gradient::<1>(Some(&lanes(&p0)), &times, &sel, &o, how, &loss).unwrap();
    let cost = |p: &[f64]| loss(&c.simulate::<1>(Some(&lanes(p)), &times, &sel, &o).unwrap().values).0[0];
    let h = 1e-6;
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    for k in 0..p0.len() {
        let (mut a, mut b) = (p0, p0);
        a[k] += h;
        b[k] -= h;
        let fd = (cost(&a) - cost(&b)) / (2.0 * h);
        eprintln!("constant {k}: adjoint {:.10e} fd {fd:.10e}", g.grad[k][0]);
        scale = scale.max(fd.abs());
        worst = worst.max((g.grad[k][0] - fd).abs());
    }
    eprintln!("general {how:?}: worst {worst:.2e} of {scale:.2e}");
    assert!(worst <= 1e-6 * scale, "{how:?} {worst}");
    }
}

/// A delay equation with a time event at a constant's time and a state event: the discrete adjoint across both.
fn with_events() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"ev","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.9},{"id":"tau","value":0.6},{"id":"b","value":0.4},{"id":"c","value":0.5},
          {"id":"te","value":1.25},{"id":"dose","value":0.7},{"id":"thr","value":0.45},{"id":"x0","value":1.0}],
        "discrete":[],"states":[{"id":"X","initial":1.0},{"id":"Y","initial":0.3}],"assignments":[],
        "initial_assignments":[{"target":"X","math":"x0"}],"reactions":[],
        "rate_rules":[{"target":"X","math":["+",["neg",["*","k",["delay","X","tau"]]],["*","b","Y"]]},
                      {"target":"Y","math":["neg",["*","c","Y"]]}],
        "events":[{"id":"d","trigger":["geq","time","te"],"initial_value":true,"persistent":true,"use_values_from_trigger_time":true,
                   "assignments":[{"target":"X","math":["+","X","dose"]}]},
                  {"id":"s","trigger":["lt","X","thr"],"initial_value":true,"persistent":true,"use_values_from_trigger_time":true,
                   "assignments":[{"target":"Y","math":["+","Y",0.5]}]}],
        "observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

#[test]
fn discrete_delay_adjoint_across_events() {
    let c = with_events();
    let sel: Vec<u32> = ["X", "Y"].iter().map(|n| c.reg_of(n).unwrap()).collect();
    let times = [0.5, 1.0, 1.6, 2.4, 3.3, 4.5, 6.0];
    let o = SimOptions { method: Method::KenCarp5, rtol: 1e-10, atol: 1e-12, delay_history_control: true, ..Default::default() };
    let target = |t: f64| 0.4 * (-0.3 * t).exp();
    let loss = |v: &[Vec<[f64; 1]>]| -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
        let mut l = 0.0;
        let seeds = v
            .iter()
            .zip(&times)
            .map(|(row, &t)| {
                row.iter()
                    .map(|x| {
                        let r = x[0] - target(t);
                        l += 0.5 * r * r;
                        [r]
                    })
                    .collect()
            })
            .collect();
        ([l], seeds)
    };
    let p0 = [0.9, 0.6, 0.4, 0.5, 1.25, 0.7, 0.45, 1.0];
    let lanes = |p: &[f64]| -> Vec<[f64; 1]> { p.iter().map(|&v| [v]).collect() };
    // the state event fires (X falls below thr) after the time event
    let r = c.simulate::<1>(Some(&lanes(&p0)), &times, &sel, &SimOptions { record_steps: true, ..o.clone() }).unwrap();
    eprintln!("X {:?}", r.values.iter().map(|row| row[0][0]).collect::<Vec<_>>());
    assert!(c.gradient::<1>(Some(&lanes(&p0)), &times, &sel, &o, Adjoint::Interpolated, &loss).is_err());
    let g = c.gradient::<1>(Some(&lanes(&p0)), &times, &sel, &o, Adjoint::Discrete(pkt_sim::adjoint::Checkpoint::All), &loss).unwrap();
    let cost = |p: &[f64]| loss(&c.simulate::<1>(Some(&lanes(p)), &times, &sel, &o).unwrap().values).0[0];
    let h = 1e-6;
    let (mut worst, mut scale) = (0.0f64, 0.0f64);
    for k in 0..p0.len() {
        let (mut a, mut b) = (p0, p0);
        a[k] += h;
        b[k] -= h;
        let fd = (cost(&a) - cost(&b)) / (2.0 * h);
        eprintln!("constant {k}: adjoint {:.10e} fd {fd:.10e}", g.grad[k][0]);
        scale = scale.max(fd.abs());
        worst = worst.max((g.grad[k][0] - fd).abs());
    }
    eprintln!("events: worst {worst:.2e} of {scale:.2e}");
    assert!(worst <= 1e-6 * scale, "{worst}");
}
