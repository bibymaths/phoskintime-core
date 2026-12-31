//! `OutputMode::Step`: the step sequence of a Runge-Kutta run does not depend on its output times (invented models).
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, OutputMode, SimOptions};

fn model(states: &str, constants: &str, reactions: &str, breakpoints: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},"constants":[{constants}],
        "discrete":[],"states":[{states}],"assignments":[],"initial_assignments":[],"reactions":[{reactions}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[{breakpoints}]}}"#
    )
}

/// A stiff three-state phosphorylation cycle with Michaelis-Menten rates and a knot at t = 3 (a rate switches on).
fn cycle() -> Compiled {
    let m = model(
        r#"{"id":"S","initial":1.0},{"id":"P","initial":0.0},{"id":"PP","initial":0.0}"#,
        r#"{"id":"k1","value":40.0},{"id":"k2","value":3.0},{"id":"km","value":0.05},{"id":"d","value":0.7}"#,
        r#"{"id":"r1","rate":["/",["*","k1","S"],["+","km","S"]],"stoichiometry":[["S",-1],["P",1]]},
           {"id":"r2","rate":["*","k2","P"],"stoichiometry":[["P",-1],["PP",1]]},
           {"id":"r3","rate":["*","d","PP",["piecewise",1,["gt","time",3],0]],"stoichiometry":[["PP",-1],["S",1]]}"#,
        "3",
    );
    Compiled::from_json(&m).unwrap()
}

fn opts(mode: OutputMode, method: Method) -> SimOptions {
    SimOptions { rtol: 1e-8, atol: 1e-10, method, outputs: mode, ..Default::default() }
}

fn sel(c: &Compiled) -> Vec<u32> {
    ["S", "P", "PP"].iter().map(|s| c.reg_of(s).unwrap()).collect()
}

#[test]
fn shared_times_get_the_same_bits_on_any_grid() {
    let c = cycle();
    let sel = sel(&c);
    let coarse = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
    let fine: Vec<f64> = (0..=160).map(|i| i as f64 * 0.05).collect(); // contains every coarse time
    for method in [Method::KenCarp5, Method::Sdirk4] {
        let a = c.simulate::<1>(None, &coarse, &sel, &opts(OutputMode::Step, method)).unwrap();
        let b = c.simulate::<1>(None, &fine, &sel, &opts(OutputMode::Step, method)).unwrap();
        for (i, &t) in coarse.iter().enumerate() {
            let j = fine.iter().position(|&u| u == t).unwrap();
            assert_eq!(a.values[i], b.values[j], "{method:?} t={t}");
        }
        // the step sequences are the same: the fine grid takes no more main steps
        assert_eq!(a.steps, b.steps, "{method:?}");
        // with stops, the same times differ between the grids (what the mode removes)
        let a = c.simulate::<1>(None, &coarse, &sel, &opts(OutputMode::Stop, method)).unwrap();
        let b = c.simulate::<1>(None, &fine, &sel, &opts(OutputMode::Stop, method)).unwrap();
        let differ = coarse.iter().enumerate().any(|(i, &t)| a.values[i] != b.values[fine.iter().position(|&u| u == t).unwrap()]);
        assert!(differ, "{method:?}: stops gave the same bits on both grids");
    }
}

#[test]
fn only_the_end_as_output_is_the_stop_mode_bit_for_bit() {
    let c = cycle();
    let sel = sel(&c);
    let times = [0.0, 8.0];
    let a = c.simulate::<1>(None, &times, &sel, &opts(OutputMode::Step, Method::KenCarp5)).unwrap();
    let b = c.simulate::<1>(None, &times, &sel, &opts(OutputMode::Stop, Method::KenCarp5)).unwrap();
    assert_eq!(a.values, b.values);
    assert_eq!(a.steps, b.steps);
}

#[test]
fn side_step_outputs_are_as_accurate_as_stops() {
    // against a tight reference (KenCarp5 at rtol 1e-12, stops): both modes at rtol 1e-8 within 1e-6 of the largest
    // state, and Step no worse than 10 x Stop
    let c = cycle();
    let sel = sel(&c);
    let times: Vec<f64> = (0..=80).map(|i| i as f64 * 0.1).collect();
    let tight = SimOptions { rtol: 1e-12, atol: 1e-14, method: Method::KenCarp5, ..Default::default() };
    let r = c.simulate::<1>(None, &times, &sel, &tight).unwrap();
    let err = |mode| {
        let g = c.simulate::<1>(None, &times, &sel, &opts(mode, Method::KenCarp5)).unwrap();
        let mut e = 0.0f64;
        for i in 0..times.len() {
            for k in 0..3 {
                e = e.max((g.values[i][k][0] - r.values[i][k][0]).abs());
            }
        }
        e
    };
    let (es, ec) = (err(OutputMode::Step), err(OutputMode::Stop));
    eprintln!("max abs error vs rtol 1e-12: step {es:.3e}, stop {ec:.3e}");
    assert!(es < 1e-6 && ec < 1e-6, "step {es:e} stop {ec:e}");
    assert!(es <= 10.0 * ec.max(1e-12), "step {es:e} stop {ec:e}");
}

#[test]
fn lanes_get_the_same_bits_as_one_lane_runs_of_the_same_batch_steps() {
    // shared step control over 4 lanes: a shared time gets the same bits on two grids
    let c = cycle();
    let sel = sel(&c);
    let ks = [[40.0, 10.0, 80.0, 25.0], [3.0; 4], [0.05; 4], [0.7; 4]];
    let coarse = [0.0, 1.0, 4.0, 8.0];
    let fine: Vec<f64> = (0..=32).map(|i| i as f64 * 0.25).collect();
    let o = opts(OutputMode::Step, Method::KenCarp5);
    let a = c.simulate::<4>(Some(&ks), &coarse, &sel, &o).unwrap();
    let b = c.simulate::<4>(Some(&ks), &fine, &sel, &o).unwrap();
    for (i, &t) in coarse.iter().enumerate() {
        let j = fine.iter().position(|&u| u == t).unwrap();
        assert_eq!(a.values[i], b.values[j], "t={t}");
    }
}

#[test]
fn recorded_runs_are_refused_by_name() {
    let c = cycle();
    let sel = sel(&c);
    let o = SimOptions { record_states: 1, ..opts(OutputMode::Step, Method::KenCarp5) };
    let e = c.simulate::<1>(None, &[0.0, 1.0], &sel, &o).unwrap_err();
    assert!(format!("{e}").contains("OutputMode::Step"), "{e}");
}

#[test]
fn multistep_methods_ignore_the_option() {
    let c = cycle();
    let sel = sel(&c);
    let times = [0.0, 0.5, 2.0, 8.0];
    let a = c.simulate::<1>(None, &times, &sel, &opts(OutputMode::Step, Method::Bdf)).unwrap();
    let b = c.simulate::<1>(None, &times, &sel, &opts(OutputMode::Stop, Method::Bdf)).unwrap();
    assert_eq!(a.values, b.values);
}

/// `OutputMode::Dense`: the same step sequence as `Step` (outputs are not stops), every output from the step's
/// continuous extension, and a shared time gets the same bits on two grids. The interpolant's error is not
/// controlled: against a tight reference (rtol 1e-12) at rtol 1e-8 on this model, KenCarp3/4 are within 4e-8 and
/// KenCarp5, whose steps are the longest, at 2.9e-6 with its published third-order extension (3.3e-6 with the cubic
/// Hermite interpolant instead, measured 2026-12-31); the bound asserted is 1e-5.
#[test]
fn dense_outputs_follow_the_steps_and_stay_accurate() {
    let c = cycle();
    let sel = sel(&c);
    let times: Vec<f64> = (0..=80).map(|i| i as f64 * 0.1).collect();
    let tight = SimOptions { rtol: 1e-12, atol: 1e-14, method: Method::KenCarp5, ..Default::default() };
    let r = c.simulate::<1>(None, &times, &sel, &tight).unwrap();
    for method in [Method::KenCarp3, Method::KenCarp4, Method::KenCarp5, Method::Kvaerno5, Method::Sdirk4, Method::Tsit5] {
        let d = c.simulate::<1>(None, &times, &sel, &opts(OutputMode::Dense, method)).unwrap();
        let s = c.simulate::<1>(None, &times, &sel, &opts(OutputMode::Step, method)).unwrap();
        assert_eq!(d.steps, s.steps, "{method:?}: dense output changed the step sequence");
        let mut e = 0.0f64;
        for i in 0..times.len() {
            for k in 0..3 {
                e = e.max((d.values[i][k][0] - r.values[i][k][0]).abs());
            }
        }
        eprintln!("{method:?}: dense max abs error vs rtol 1e-12 {e:.3e}");
        assert!(e < 1e-5, "{method:?}: {e:e}");
        // the end (a stop) is the step's own value, bit for bit as in Step mode
        assert_eq!(d.values.last(), s.values.last(), "{method:?}");
        let coarse = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
        let a = c.simulate::<1>(None, &coarse, &sel, &opts(OutputMode::Dense, method)).unwrap();
        for (i, &t) in coarse.iter().enumerate() {
            let j = times.iter().position(|&u| (u - t).abs() < 1e-12).unwrap();
            if times[j] == t {
                assert_eq!(a.values[i], d.values[j], "{method:?} t={t}");
            }
        }
    }
}

#[test]
fn dense_continuous_extensions_end_at_the_step_weights() {
    // b*_j(1) = b_j for every published extension: the interpolant meets the step's own new state
    for m in [Method::KenCarp3, Method::KenCarp4, Method::KenCarp5] {
        let t = m.tableau().unwrap();
        assert_eq!(t.dense.len(), t.s, "{m:?}");
        for (j, row) in t.dense.iter().enumerate() {
            let b1: f64 = row.iter().sum();
            assert!((b1 - t.b[j]).abs() < 1e-12, "{m:?} stage {j}: {b1} vs {}", t.b[j]);
        }
    }
}

#[test]
fn dense_mode_is_refused_with_recorded_runs() {
    let c = cycle();
    let sel = sel(&c);
    let o = SimOptions { record_states: 1, ..opts(OutputMode::Dense, Method::KenCarp5) };
    let e = c.simulate::<1>(None, &[0.0, 1.0], &sel, &o).unwrap_err();
    assert!(format!("{e}").contains("OutputMode::Dense"), "{e}");
}
