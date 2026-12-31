//! Per-lane step control in the cases that ran every lane alone (G-04): outputs that are not stops
//! (`OutputMode::Step`, `OutputMode::Dense`), a multistep method, a model with a state event, the Rosenbrock
//! methods (in the SIMD loop since 2026-12-31; also on a model whose rates read time and switch). Each lane of a
//! batch of four is the same bits as its set run alone.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, OutputMode, SimOptions, StepControl};

fn model(event: bool) -> Compiled {
    model_with(event, r#"["*","k1","A"]"#)
}

/// `r1`'s rate given.
fn model_with(event: bool, r1: &str) -> Compiled {
    let ev = if event {
        r#"[{"id":"e","trigger":["lt","A",0.3],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,"assignments":[{"target":"A","math":["+","A",0.5]}]}]"#
    } else {
        "[]"
    };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"p","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k1","value":2.0}},{{"id":"vm","value":1.5}},{{"id":"km","value":0.3}}],"discrete":[],
        "states":[{{"id":"A","initial":1.0}},{{"id":"B","initial":0.0}},{{"id":"C","initial":0.0}}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{{"id":"r1","rate":{r1},"stoichiometry":[["A",-1],["B",1]]}},
                     {{"id":"r2","rate":["/",["*","vm","B"],["+","km","B"]],"stoichiometry":[["B",-1],["C",1]]}}],
        "rate_rules":[],"events":{ev},"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

#[test]
fn every_lane_is_its_set_alone() {
    let sets = [[2.0, 1.5, 0.3], [0.5, 3.0, 0.1], [8.0, 0.7, 1.0], [1.0, 1.0, 1.0]];
    let c4: Vec<[f64; 4]> = (0..3).map(|j| std::array::from_fn(|q| sets[q][j])).collect();
    let times = [0.0, 0.37, 1.1, 2.9, 6.0];
    for (event, method, outputs) in [
        (false, Method::KenCarp5, OutputMode::Dense),
        (false, Method::KenCarp5, OutputMode::Step),
        (false, Method::Tsit5, OutputMode::Dense),
        (false, Method::Bdf, OutputMode::Stop),
        (true, Method::KenCarp5, OutputMode::Stop),
        (false, Method::Rodas5P, OutputMode::Stop),
        (false, Method::Rodas4P, OutputMode::Step),
    ] {
        let c = model(event);
        let sel: Vec<u32> = ["A", "B", "C"].iter().map(|s| c.reg_of(s).unwrap()).collect();
        let o = SimOptions { method, outputs, step_control: StepControl::PerLane, rtol: 1e-7, atol: 1e-10, ..Default::default() };
        let batch = c.simulate::<4>(Some(&c4), &times, &sel, &o).unwrap();
        for (q, set) in sets.iter().enumerate() {
            let c1: Vec<[f64; 1]> = set.iter().map(|&v| [v]).collect();
            let alone = c.simulate::<1>(Some(&c1), &times, &sel, &o).unwrap();
            for (rb, ra) in batch.values.iter().zip(&alone.values) {
                for (b, a) in rb.iter().zip(ra) {
                    assert_eq!(b[q].to_bits(), a[0].to_bits(), "{method:?} {outputs:?} event {event} lane {q}");
                }
            }
        }
    }
}

#[test]
fn rosenbrock_lanes_with_time_in_the_rates() {
    // r1 reads time (f_t of the Rosenbrock step) and switches at t = 1.1 (a stop of every lane)
    let r1 = r#"["*","k1","A",["+",1.0,["*",0.3,["sin","time"]]],["piecewise",2.0,["gt","time",1.1],1.0]]"#;
    let sets = [[2.0, 1.5, 0.3], [0.5, 3.0, 0.1], [8.0, 0.7, 1.0], [1.0, 1.0, 1.0]];
    let c4: Vec<[f64; 4]> = (0..3).map(|j| std::array::from_fn(|q| sets[q][j])).collect();
    let times = [0.0, 0.37, 1.1, 2.9, 6.0];
    let c = model_with(false, r1);
    let sel: Vec<u32> = ["A", "B", "C"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    for method in [Method::Rodas5P, Method::Rodas4P] {
        let o = SimOptions { method, step_control: StepControl::PerLane, rtol: 1e-7, atol: 1e-10, ..Default::default() };
        let batch = c.simulate::<4>(Some(&c4), &times, &sel, &o).unwrap();
        for (q, set) in sets.iter().enumerate() {
            let c1: Vec<[f64; 1]> = set.iter().map(|&v| [v]).collect();
            let alone = c.simulate::<1>(Some(&c1), &times, &sel, &o).unwrap();
            for (rb, ra) in batch.values.iter().zip(&alone.values) {
                for (b, a) in rb.iter().zip(ra) {
                    assert_eq!(b[q].to_bits(), a[0].to_bits(), "{method:?} lane {q}");
                }
            }
        }
    }
}
