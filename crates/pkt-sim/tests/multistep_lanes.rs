//! A failing lane of a multistep method (Radau5, BDF, LSODA) is named, so the batch is solved again without it:
//! the other lanes' results are bit-identical to the batch with the failing set replaced by a good one (ACCEPTANCE
//! G5, a failed lane does not change the others). Invented model: y' = k y^2, y(0) = 1, which blows up at t = 1/k.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn blowup() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"b","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.1}],"discrete":[],"states":[{"id":"y","initial":1.0}],"assignments":[],
        "initial_assignments":[],"reactions":[{"id":"r","rate":["*","k",["*","y","y"]],"stoichiometry":[["y",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

#[test]
fn a_failing_lane_is_named_and_the_others_are_unchanged() {
    let c = blowup();
    let y = c.reg_of("y").unwrap();
    let times = [0.0, 0.25, 0.5, 1.0];
    for m in [Method::Radau5, Method::Bdf, Method::Lsoda] {
        let o = SimOptions { method: m, ..Default::default() };
        // lane 2 blows up at t = 0.5 (k = 2); the others stay finite to t = 1
        let bad = [[0.1, 0.3, 2.0, 0.2]];
        let r = c.simulate_changes::<4>(Some(&bad), &[], &times, &[y], &o).unwrap_or_else(|e| panic!("{m:?}: {e:?}"));
        assert!(r.lane_errors[2].is_some(), "{m:?}: {:?}", r.lane_errors);
        for q in [0, 1, 3] {
            assert!(r.lane_errors[q].is_none(), "{m:?} lane {q}: {:?}", r.lane_errors[q]);
        }
        assert!(r.values.iter().all(|v| v[0][2].is_nan()), "{m:?}: the failed lane is NaN");
        // the batch with lane 2 replaced by a copy of lane 0 (what the retry does): the same bits
        let good = [[0.1, 0.3, 0.1, 0.2]];
        let g = c.simulate_changes::<4>(Some(&good), &[], &times, &[y], &o).unwrap();
        for (a, b) in r.values.iter().zip(&g.values) {
            for q in [0, 1, 3] {
                assert_eq!(a[0][q].to_bits(), b[0][q].to_bits(), "{m:?} lane {q}");
            }
        }
        // and a lane alone gives the same values within tolerance (y = 1 / (1 - k t))
        for (i, &t) in times.iter().enumerate() {
            for q in [0, 1, 3] {
                let k = bad[0][q];
                assert!((r.values[i][0][q] - 1.0 / (1.0 - k * t)).abs() <= 1e-5, "{m:?} lane {q} t {t}");
            }
        }
    }
}

/// y' = -k y^2 with y := y + 1 at t = te (a constant per lane)
fn with_event() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"e","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.1},{"id":"te","value":0.3}],"discrete":[],
        "states":[{"id":"y","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*","k",["*","y","y"]],"stoichiometry":[["y",-1]]}],"rate_rules":[],
        "events":[{"id":"bump","trigger":["geq","time","te"],"persistent":true,"initial_value":false,
                   "use_values_from_trigger_time":true,"assignments":[{"target":"y","math":["+","y",1.0]}]}],
        "observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

#[test]
fn stops_one_ulp_apart_are_not_failures() {
    // per-lane event times one ulp apart (0.3 and 0.1 + 0.2), and an output time one ulp from an event time: every
    // set is solved, as alone (the gap below the smallest step is moved onto the stop)
    let c = with_event();
    let y = c.reg_of("y").unwrap();
    let cases: [([f64; 4], [f64; 4], Vec<f64>); 2] = [
        ([0.1, 0.2, 0.3, 0.4], [0.3, 0.3, 0.3, 0.1 + 0.2], vec![0.0, 1.0]),
        ([0.1, 0.2, 0.3, 0.4], [0.7, 0.7, 0.3, 0.7], vec![0.0, 0.1 + 0.2, 1.0]),
    ];
    for m in [Method::Radau5, Method::Bdf, Method::Lsoda, Method::KenCarp5] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, ..Default::default() };
        for (k, te, times) in &cases {
            let r = c.simulate_changes::<4>(Some(&[*k, *te]), &[], times, &[y], &o).unwrap_or_else(|e| panic!("{m:?}: {e:?}"));
            assert!(r.lane_errors.iter().all(|e| e.is_none()), "{m:?} te {te:?}: {:?}", r.lane_errors);
            for q in 0..4 {
                let one = c.simulate_changes::<1>(Some(&[[k[q]], [te[q]]]), &[], times, &[y], &o).unwrap();
                for (a, b) in r.values.iter().zip(&one.values) {
                    assert!((a[0][q] - b[0][0]).abs() <= 1e-8 * b[0][0].abs(), "{m:?} lane {q}: {} vs {}", a[0][q], b[0][0]);
                }
            }
        }
    }
}

/// x' = k y, y' = -k x, x(0) = 1, y(0) = 0: x = cos(k t). A lane with a large k needs many steps. Plus `decays`
/// blocks z' = 1 - z, the same in every lane (their Newton iterations must not outvote the lane that is hard).
fn oscillator(decays: usize) -> Compiled {
    let mut st = String::from(r#"{"id":"x","initial":1.0},{"id":"y","initial":0.0}"#);
    let mut rx = String::from(
        r#"{"id":"r1","rate":["*","k","y"],"stoichiometry":[["x",1]]},{"id":"r2","rate":["*","k","x"],"stoichiometry":[["y",-1]]}"#,
    );
    for i in 0..decays {
        st += &format!(r#",{{"id":"z{i}","initial":0.0}}"#);
        rx += &format!(r#",{{"id":"d{i}","rate":["+",1.0,["*",-1.0,"z{i}"]],"stoichiometry":[["z{i}",1]]}}"#);
    }
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"o","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k","value":1.0}}],"discrete":[],"states":[{st}],"assignments":[],"initial_assignments":[],
        "reactions":[{rx}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

#[test]
fn too_many_steps_names_the_lane_the_steps_were_spent_on() {
    // lanes share one step size: lane 2 (k = 3000) limits nearly every step and exhausts max_steps; it is named,
    // so the batch is solved again without it and the other lanes finish (RK and multistep alike)
    // with 10 and 40 blocks whose lanes are identical (each an attempt's Newton iterations name a lane by a tie)
    let times = [0.0, 2.5, 5.0, 10.0];
    for (decays, m) in [0, 10, 40].into_iter().flat_map(|d| {
        [Method::Tsit5, Method::Sdirk4, Method::KenCarp5, Method::Radau5, Method::Bdf, Method::Lsoda].map(move |m| (d, m))
    }) {
        let c = oscillator(decays);
        let x = c.reg_of("x").unwrap();
        let o = SimOptions { method: m, max_steps: 20_000, ..Default::default() };
        let bad = [[1.0, 1.5, 3000.0, 2.0]];
        let r = c.simulate_changes::<4>(Some(&bad), &[], &times, &[x], &o).unwrap_or_else(|e| panic!("{m:?} decays {decays}: {e:?}"));
        assert!(r.lane_errors[2].as_deref().is_some_and(|e| e.contains("too many steps")), "{m:?} decays {decays}: {:?}", r.lane_errors);
        for q in [0, 1, 3] {
            assert!(r.lane_errors[q].is_none(), "{m:?} decays {decays} lane {q}: {:?}", r.lane_errors[q]);
        }
        assert!(r.values.iter().skip(1).all(|v| v[0][2].is_nan()), "{m:?}: the failed lane is NaN");
        // the batch with lane 2 replaced by a copy of lane 0 (what the retry does): the same bits
        let good = [[1.0, 1.5, 1.0, 2.0]];
        let g = c.simulate_changes::<4>(Some(&good), &[], &times, &[x], &o).unwrap();
        for (a, b) in r.values.iter().zip(&g.values) {
            for q in [0, 1, 3] {
                assert_eq!(a[0][q].to_bits(), b[0][q].to_bits(), "{m:?} lane {q}");
            }
        }
        for (i, &t) in times.iter().enumerate() {
            for q in [0, 1, 3] {
                let k: f64 = bad[0][q];
                assert!((r.values[i][0][q] - (k * t).cos()).abs() <= 1e-5, "{m:?} lane {q} t {t}: {}", r.values[i][0][q]);
            }
        }
    }
}
