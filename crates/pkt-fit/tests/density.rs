//! The batched log density (`pkt_fit::density`) on invented problems: every point the bits of `Problem::evaluate`
//! of that point alone (ACCEPTANCE.md B7 E), for lane widths 1, 2, 4, 8, thread counts 1..4, point counts that are
//! not a multiple of the width, the automatic width (lanes 0), several experiments with pre-equilibration, and failing points (-inf, the others
//! unaffected); outside the bounds and non-finite points -inf; the value `cost`; shared step control as an option;
//! progress and cancellation.
//!
//! Problems: `blowup` (A' = k1 u A², A(0) = 1, blows up at t = 1 / (k1 u); conditions c_ok u = 0.01 and c_bad u = 1,
//! data to t = 2, so c_bad fails for k1 > 0.5) and `pre` (A' = kin u - k A; c1 and c2 pre-equilibrated in c_pre, c1
//! from A(0) as well).
use pkt_fit::density::{log_density, log_density_with, DensityHook, DensityOptions, DensityValue};
use pkt_problem::problem::Problem;
use pkt_sim::rk::Method;
use pkt_sim::solver::{SimOptions, StepControl};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn blowup() -> Problem {
    let model = json!({"format":"phoskintime-core-model/1","id":"blowup","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.1},{"id":"u","value":1.0},{"id":"off","value":0.0}],
        "discrete":[],"states":[{"id":"A","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*","k1","u","A","A"],"stoichiometry":[["A",1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"obsA","math":["+","A","off"],"transformation":"lin","noise":0.1,"distribution":"normal"}],
        "breakpoints":[]});
    let data = [("c_ok", 0.5, 1.01), ("c_bad", 0.5, 1.06), ("c_ok", 1.0, 1.02), ("c_bad", 1.0, 1.10), ("c_bad", 2.0, 1.27)];
    let meas: Vec<_> = data.iter().map(|(c, t, y)| json!({"observable":"obsA","time":t,"value":y,"condition":c})).collect();
    let doc = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,
        "parameters":[
            {"id":"k1","scale":"lin","lower":0.01,"upper":10.0,"nominal":0.1,"estimate":true,
             "prior":{"type":"normal","parameters":[0.1, 1.0]},"init_prior":null},
            {"id":"off","scale":"lin","lower":-1.0,"upper":1.0,"nominal":0.0,"estimate":true,"prior":null,"init_prior":null}],
        "measurements":meas,"t0":0.0,
        "conditions":[{"id":"c_ok","constants":{"u":0.01}},{"id":"c_bad","constants":{"u":1.0}}]});
    Problem::from_json(&doc.to_string()).unwrap()
}

fn pre() -> Problem {
    let model = json!({"format":"phoskintime-core-model/1","id":"cd","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.5},{"id":"k","value":0.5},{"id":"u","value":2.0}],"discrete":[],
        "states":[{"id":"A","initial":0.3}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r_in","rate":["*","kin","u"],"stoichiometry":[["A",1]]},
                     {"id":"r_out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"oA","math":"A","transformation":"log","noise":0.1,"distribution":"normal"}],
        "breakpoints":[]});
    let mut meas = vec![];
    for (i, &t) in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0].iter().enumerate() {
        let y = 1.0 + 0.1 * (i as f64).sin();
        meas.push(json!({"observable":"oA","time":t,"value":y * 1.5,"condition":"c1","preequilibration":"c_pre"}));
        meas.push(json!({"observable":"oA","time":t,"value":y * 2.0,"condition":"c2","preequilibration":"c_pre"}));
        meas.push(json!({"observable":"oA","time":t,"value":y,"condition":"c1"}));
    }
    let par = |id: &str, prior: serde_json::Value| {
        json!({"id":id,"scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,"prior":prior,"init_prior":null})
    };
    let doc = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,
        "parameters":[par("kin", json!({"type":"normal","parameters":[0.5, 0.3]})), par("k", json!({"type":"uniform","parameters":[1e-3, 1e2]}))],
        "measurements":meas,"t0":0.0,"preequilibration_tol":1e-12,
        "conditions":[{"id":"c_pre","constants":{"u":1.0}},{"id":"c1","constants":{"u":2.0}},{"id":"c2","constants":{"u":3.0}}]});
    Problem::from_json(&doc.to_string()).unwrap()
}

/// `n` points spread over a box inside the bounds (a deterministic sequence)
fn points(lo: &[f64], hi: &[f64], n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| {
            lo.iter()
                .zip(hi)
                .enumerate()
                .map(|(k, (a, b))| {
                    let u = ((i as f64 + 0.5) * (0.618_033_988_749_895 + 0.29 * k as f64)).fract();
                    a + u * (b - a)
                })
                .collect()
        })
        .collect()
}

/// -nll of `Problem::evaluate` of x alone; -inf where it fails
fn alone(p: &Problem, x: &[f64], o: &SimOptions, cost: bool) -> f64 {
    match p.evaluate(x, o) {
        Ok(e) => {
            let v = if cost { -e.cost() } else { -e.nll };
            if v.is_finite() { v } else { f64::NEG_INFINITY }
        }
        Err(pkt_model::error::CoreError::SolveFailed { .. }) => f64::NEG_INFINITY,
        Err(e) => panic!("{e}"),
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn check_every_width_and_thread_count(p: &Problem, xs: &[Vec<f64>], sim: &SimOptions) -> usize {
    let want: Vec<f64> = xs.iter().map(|x| alone(p, x, sim, false)).collect();
    for lanes in [0, 1, 2, 4, 8] {
        for threads in [1, 2, 3, 4] {
            let o = DensityOptions { sim: sim.clone(), lanes, threads, ..Default::default() };
            let got = log_density(p, xs, &o).unwrap();
            assert_eq!(bits(&got), bits(&want), "lanes {lanes} threads {threads}");
        }
    }
    want.iter().filter(|v| **v == f64::NEG_INFINITY).count()
}

/// The fit's simulation with per-lane step control (an option), under which a value is its point's alone.
fn per_lane() -> SimOptions {
    SimOptions { step_control: StepControl::PerLane, ..pkt_fit::fit::FitOptions::default().sim }
}

#[test]
fn every_point_is_its_evaluation_alone() {
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5, Method::Bdf] {
        let sim = SimOptions { method: m, rtol: 1e-8, atol: 1e-10, step_control: StepControl::PerLane, ..Default::default() };
        let p = pre();
        let (lo, hi) = p.bounds();
        // a box well inside the bounds (ln 0.05 .. ln 5): every point simulates
        let lo2: Vec<f64> = lo.iter().map(|_| 0.05f64.ln()).collect();
        let hi2: Vec<f64> = hi.iter().map(|_| 5.0f64.ln()).collect();
        // 33: the automatic width takes batches of 8 for up to 4 threads, the 1 left alone
        for n in [1, 7, 13, 33] {
            let failed = check_every_width_and_thread_count(&p, &points(&lo2, &hi2, n), &sim);
            assert_eq!(failed, 0, "{}", m.name());
        }
    }
}

#[test]
fn a_failing_point_is_minus_infinity_and_leaves_the_others() {
    let sim = SimOptions { max_steps: 20_000, ..per_lane() };
    let p = blowup();
    // k1 in [0.05, 1.2]: c_bad fails above 0.5
    let xs = points(&[0.05, -0.5], &[1.2, 0.5], 11);
    let failed = check_every_width_and_thread_count(&p, &xs, &sim);
    assert!((3..=8).contains(&failed), "{failed} of 11 failed");
    // a batch whose every point fails: all -inf
    let bad: Vec<Vec<f64>> = (0..5).map(|i| vec![2.0 + 0.3 * i as f64, 0.1]).collect();
    for lanes in [1, 4, 8] {
        let o = DensityOptions { sim: sim.clone(), lanes, threads: 2, ..Default::default() };
        assert!(log_density(&p, &bad, &o).unwrap().iter().all(|v| *v == f64::NEG_INFINITY));
    }
}

#[test]
fn outside_the_bounds_and_not_finite_are_minus_infinity() {
    let p = blowup();
    let sim = per_lane();
    let xs = vec![vec![0.2, 0.0], vec![0.0, 0.0], vec![0.2, 1.5], vec![f64::NAN, 0.0], vec![0.2, f64::INFINITY], vec![0.3, -0.1]];
    for lanes in [1, 2, 4] {
        let o = DensityOptions { sim: sim.clone(), lanes, threads: 2, ..Default::default() };
        let got = log_density(&p, &xs, &o).unwrap();
        assert_eq!(got[0].to_bits(), alone(&p, &xs[0], &sim, false).to_bits());
        assert_eq!(got[5].to_bits(), alone(&p, &xs[5], &sim, false).to_bits());
        assert!(got[1..5].iter().all(|v| *v == f64::NEG_INFINITY), "{got:?}");
        // without the bounds the points outside are evaluated (k1 = 0 simulates: A stays 1); non-finite stay -inf
        let o = DensityOptions { bounds: false, ..o };
        let got = log_density(&p, &xs, &o).unwrap();
        assert_eq!(got[1].to_bits(), alone(&p, &xs[1], &sim, false).to_bits());
        assert_eq!(got[2].to_bits(), alone(&p, &xs[2], &sim, false).to_bits());
        assert!(got[3] == f64::NEG_INFINITY && got[4] == f64::NEG_INFINITY);
    }
    // a point of the wrong length is an input error; no points: an empty result
    let o = DensityOptions::default();
    assert!(log_density(&p, &[vec![0.2]], &o).is_err());
    assert!(log_density(&p, &[], &o).unwrap().is_empty());
    for lanes in [3, 16] {
        let o = DensityOptions { lanes, ..Default::default() };
        let e = log_density(&p, &[vec![0.2, 0.0]], &o).unwrap_err().to_string();
        assert!(e.contains("lanes"), "{e}");
    }
}

#[test]
fn the_value_cost_is_minus_the_least_squares_cost() {
    let p = pre();
    let sim = per_lane();
    let xs = points(&[0.1f64.ln(), 0.1f64.ln()], &[3.0f64.ln(), 3.0f64.ln()], 6);
    let o = DensityOptions { sim: sim.clone(), lanes: 4, threads: 2, value: DensityValue::Cost, ..Default::default() };
    let got = log_density(&p, &xs, &o).unwrap();
    let want: Vec<f64> = xs.iter().map(|x| alone(&p, x, &sim, true)).collect();
    assert_eq!(bits(&got), bits(&want));
    assert_eq!(DensityValue::from_name("nll"), Some(DensityValue::Nll));
    assert_eq!(DensityValue::from_name("cost"), Some(DensityValue::Cost));
    assert_eq!(DensityValue::from_name("posterior"), None);
}

#[test]
fn shared_step_control_is_deterministic_and_close() {
    let p = pre();
    let sim = SimOptions { step_control: StepControl::Shared, ..pkt_fit::fit::FitOptions::default().sim };
    let xs = points(&[0.1f64.ln(), 0.1f64.ln()], &[3.0f64.ln(), 3.0f64.ln()], 9);
    let one = log_density(&p, &xs, &DensityOptions { sim: sim.clone(), lanes: 4, threads: 1, ..Default::default() }).unwrap();
    for threads in [2, 3] {
        let o = DensityOptions { sim: sim.clone(), lanes: 4, threads, ..Default::default() };
        assert_eq!(bits(&log_density(&p, &xs, &o).unwrap()), bits(&one));
    }
    for (x, v) in xs.iter().zip(&one) {
        let a = alone(&p, x, &sim, false);
        assert!((v - a).abs() <= 1e-6 * a.abs().max(1.0), "{v} vs {a}");
    }
}

struct Seen {
    calls: Mutex<Vec<(usize, usize)>>,
    stop_after: usize,
    asked: AtomicUsize,
}

impl DensityHook for Seen {
    fn cancelled(&self) -> bool {
        self.asked.fetch_add(1, Ordering::SeqCst) >= self.stop_after
    }

    fn points_done(&self, done: usize, total: usize) -> bool {
        self.calls.lock().unwrap().push((done, total));
        true
    }
}

#[test]
fn progress_counts_up_and_cancel_returns_nothing() {
    let p = pre();
    let sim = per_lane();
    let xs = points(&[0.1f64.ln(), 0.1f64.ln()], &[3.0f64.ln(), 3.0f64.ln()], 10);
    for threads in [1, 3] {
        let hook = Seen { calls: Mutex::new(vec![]), stop_after: usize::MAX, asked: AtomicUsize::new(0) };
        let o = DensityOptions { sim: sim.clone(), lanes: 4, threads, ..Default::default() };
        let got = log_density_with(&p, &xs, &o, &hook).unwrap().unwrap();
        assert_eq!(bits(&got), bits(&log_density(&p, &xs, &o).unwrap()));
        let calls = hook.calls.into_inner().unwrap();
        // one call per batch of 4 (3 batches), counts in points, strictly increasing to the total
        assert_eq!(calls.len(), 3, "{calls:?}");
        assert!(calls.windows(2).all(|w| w[0].0 < w[1].0), "{calls:?}");
        assert_eq!(*calls.last().unwrap(), (10, 10));
        let stop = Seen { calls: Mutex::new(vec![]), stop_after: 1, asked: AtomicUsize::new(0) };
        assert!(log_density_with(&p, &xs, &o, &stop).unwrap().is_none());
    }
}
