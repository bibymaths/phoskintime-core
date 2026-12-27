//! Profile likelihoods (`pkt_fit::profile`) on an invented problem with an exact profile: observables a + b and
//! a − b (n measurements each, noise σ): with b refitted, cost(a) − cost(â) = (n/σ²)(a − â)², and the refitted
//! b is (ȳ₁ − ȳ₂)/2 at every a. Also: threads do not change the result, a bound ends a side, a reference that is
//! not the minimum is reported, a parameter that only appears in a product stays below the threshold, and the
//! held fit keeps the held value.
use pkt_fit::fit::{fit_start, fit_start_held, FitOptions};
use pkt_fit::profile::{profile, ProfileSettings, Side, Stop};
use pkt_problem::problem::Problem;
use serde_json::Value;
use serde_json::json;

const N: usize = 5;
const SIGMA: f64 = 0.1;

fn ys() -> (Vec<f64>, Vec<f64>) {
    let y1: Vec<f64> = (0..N).map(|i| 1.3 + 0.05 * ((i as f64) * 1.3).sin()).collect();
    let y2: Vec<f64> = (0..N).map(|i| 0.4 + 0.07 * ((i as f64) * 0.7).cos()).collect();
    (y1, y2)
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// a, b (lin) always estimated; c and d (ln, entering only as their product c d) estimated when `with_c`; one
/// inert state
fn problem(lo_a: f64, with_c: bool) -> Problem {
    let model = json!({"format":"phoskintime-core-model/1","id":"pl","source":{"sbml_sha256":"0"},
        "constants":[{"id":"a","value":1.0},{"id":"b","value":0.0},{"id":"c","value":1.0},{"id":"d","value":1.0}],
        "discrete":[],"states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*",0.0,"X"],"stoichiometry":[["X",-1]]}],"rate_rules":[],"events":[],
        "observables":[{"id":"o1","math":["+",["+","a","b"],["*",0.0,"X"]],"transformation":"lin","noise":SIGMA,"distribution":"normal"},
                       {"id":"o2","math":["-","a","b"],"transformation":"lin","noise":SIGMA,"distribution":"normal"},
                       {"id":"o3","math":["*","c","d"],"transformation":"lin","noise":SIGMA,"distribution":"normal"}],
        "breakpoints":[]});
    let (y1, y2) = ys();
    let mut meas = vec![];
    for i in 0..N {
        let t = 1.0 + i as f64;
        meas.push(json!({"observable":"o1","time":t,"value":y1[i]}));
        meas.push(json!({"observable":"o2","time":t,"value":y2[i]}));
        meas.push(json!({"observable":"o3","time":t,"value":2.0}));
    }
    let par = |id: &str, scale: &str, lo: f64, hi: f64, nom: f64, est: bool| {
        json!({"id":id,"scale":scale,"lower":lo,"upper":hi,"nominal":nom,"estimate":est,"prior":null,"init_prior":null})
    };
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,"measurements":meas,"t0":0.0,
        "parameters":[par("a","lin",lo_a,10.0,1.0,true), par("b","lin",-10.0,10.0,0.0,true),
                      par("c","log",1e-3,1e3,1.0,with_c), par("d","log",1e-3,1e3,1.0,with_c)]});
    Problem::from_json(&p.to_string()).unwrap()
}

fn fitopts() -> FitOptions {
    FitOptions { ftol: 1e-12, xtol: 1e-12, gtol: 1e-12, max_nfev: 200, ..FitOptions::default() }
}

fn reference(p: &Problem) -> (Vec<f64>, f64) {
    let x0 = p.x_nominal();
    let r = fit_start(p, &x0, &fitopts());
    assert!(r.converged, "{}", r.termination);
    (r.x, r.cost)
}

#[test]
fn exact_parabola_and_interval() {
    let p = problem(-10.0, false);
    let (x, c0) = reference(&p);
    let (y1, y2) = ys();
    let (ahat, bhat) = ((mean(&y1) + mean(&y2)) / 2.0, (mean(&y1) - mean(&y2)) / 2.0);
    assert!((x[0] - ahat).abs() < 1e-9 && (x[1] - bhat).abs() < 1e-9);
    let threshold = 3.841458820694124 / 2.0;
    let s = ProfileSettings { fit: fitopts(), restarts: 2, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, threshold, 1.0, Some(1e-6), &s).unwrap();
    assert!(r.beat.is_none());
    assert_eq!(r.stopped.len(), 2);
    assert!(r.stopped.iter().all(|&(i, _, why)| i == 0 && why == Stop::Crossed), "{:?}", r.stopped);
    let k = N as f64 / (SIGMA * SIGMA);
    let mut worst = 0.0f64;
    for pt in &r.points {
        assert!(pt.ok);
        let exact = k * (pt.value - ahat).powi(2);
        worst = worst.max((pt.delta - exact).abs() / exact.max(1e-3));
        assert!((pt.x[1] - bhat).abs() < 1e-8, "b refitted to {} at a = {}", pt.x[1], pt.value);
        assert_eq!(pt.x[0], pt.value);
        // each side moves away from the reference
        assert!(if pt.side == Side::Below { pt.value < ahat } else { pt.value > ahat });
    }
    eprintln!("profile vs exact parabola: {} points, worst {worst:.1e}", r.points.len());
    assert!(worst < 1e-8, "{worst:e}");
    // the interval: linear between the points around the crossing, the exact one is â ± sqrt(T / k)
    let (lo, hi) = r.interval(0, x[0], threshold);
    let half = (threshold / k).sqrt();
    let (lo, hi) = (lo.unwrap(), hi.unwrap());
    eprintln!("interval [{lo:.6}, {hi:.6}], exact [{:.6}, {:.6}]", ahat - half, ahat + half);
    // a chord of a parabola lies above it: the linear crossing is inside the exact interval, by at most the
    // chord's sag over the last step
    assert!(lo >= ahat - half - 1e-12 && hi <= ahat + half + 1e-12);
    assert!((lo - (ahat - half)).abs() < 0.05 * half && (hi - (ahat + half)).abs() < 0.05 * half);
}

#[test]
fn threads_do_not_change_the_result() {
    let p = problem(-10.0, true);
    let (x, c0) = reference(&p);
    let run = |threads| {
        let s = ProfileSettings { fit: fitopts(), restarts: 3, threads, seed: 7, ..ProfileSettings::default() };
        profile(&p, &x, &[0, 2], c0, 1.92, 1.0, None, &s).unwrap()
    };
    let (a, b) = (run(1), run(4));
    assert_eq!(a.points.len(), b.points.len());
    assert_eq!(a.n_refits, b.n_refits);
    for (p, q) in a.points.iter().zip(&b.points) {
        assert_eq!((p.index, p.side, p.step_number, p.best_restart), (q.index, q.side, q.step_number, q.best_restart));
        assert_eq!(p.delta.to_bits(), q.delta.to_bits());
        assert!(p.x.iter().zip(&q.x).all(|(u, v)| u.to_bits() == v.to_bits()));
    }
    assert_eq!(a.stopped, b.stopped);
    // c enters only as c d = 2 (d free too, in [1e-3, 1e3]): flat while d can compensate, i.e. up to c's upper
    // bound and down to c = 2e-3; below that d sits at its bound and the profile rises
    assert!(a.stopped.contains(&(2, Side::Above, Stop::Bound)), "{:?}", a.stopped);
    assert!(a.stopped.contains(&(2, Side::Below, Stop::Crossed)), "{:?}", a.stopped);
    let flat = |p: &&pkt_fit::profile::ProfilePoint| p.index == 2 && p.value > (2.0e-3f64 * 1.01).ln();
    assert!(a.points.iter().filter(flat).all(|p| p.delta.abs() < 1e-6));
    let (lo, hi) = a.interval(2, x[2], 1.92);
    assert!(hi.is_none() && lo.is_some_and(|v| v < 2.0e-3f64.ln() && v > 1e-3f64.ln()), "{lo:?} {hi:?}");
}

#[test]
fn bounds_and_a_reference_that_is_not_the_minimum() {
    // the lower bound of a just below â: that side ends at the bound
    let (y1, y2) = ys();
    let ahat = (mean(&y1) + mean(&y2)) / 2.0;
    let p = problem(ahat - 0.05, false);
    let (x, c0) = reference(&p);
    let s = ProfileSettings { fit: fitopts(), restarts: 0, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, 1.92, 1.0, None, &s).unwrap();
    assert!(r.stopped.contains(&(0, Side::Below, Stop::Bound)), "{:?}", r.stopped);
    assert!(r.stopped.contains(&(0, Side::Above, Stop::Crossed)));
    let below: Vec<_> = r.points.iter().filter(|p| p.side == Side::Below).collect();
    assert_eq!(below.last().unwrap().value, ahat - 0.05);
    // a reference away from the minimum (a moved, b refitted): walking towards â goes below it
    let mut xr = x.clone();
    xr[0] = ahat + 0.3;
    let r0 = fit_start_held(&p, &xr, &[0], &fitopts());
    assert_eq!(r0.x[0], ahat + 0.3);
    let r = profile(&p, &r0.x, &[0], r0.cost, 1.92, 1.0, Some(1e-6), &s).unwrap();
    let beat = r.beat.expect("a point below the reference");
    assert!(beat.delta < 0.0 && beat.side == Side::Below);
    assert!(r.stopped.iter().any(|s| s.2 == Stop::BelowReference));
    // refused inputs
    assert!(profile(&p, &x, &[5], c0, 1.92, 1.0, None, &s).is_err());
    assert!(profile(&p, &x, &[0], c0, 0.0, 1.0, None, &s).is_err());
    let bad = ProfileSettings { min_step: 0.5, ..s.clone() };
    assert!(profile(&p, &x, &[0], c0, 1.92, 1.0, None, &bad).is_err());
    for bad in [ProfileSettings { agree_fraction: f64::NAN, ..s.clone() }, ProfileSettings { jump_tolerance: -1.0, ..s.clone() }] {
        assert!(profile(&p, &x, &[0], c0, 1.92, 1.0, None, &bad).is_err());
    }
}


/// Two valleys in b: o1 = b² (data 4), o2 = a + b (data −1), o3 = a (data 1), σ = 1. At a = 1 the minimum
/// b = −2 fits exactly; a local minimum near b = 1.7 has cost ≈ 7.4.
fn two_valleys(n_a_est: bool) -> Problem {
    let model = json!({"format":"phoskintime-core-model/1","id":"tv","source":{"sbml_sha256":"0"},
        "constants":[{"id":"a","value":1.0},{"id":"b","value":2.0}],
        "discrete":[],"states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*",0.0,"X"],"stoichiometry":[["X",-1]]}],"rate_rules":[],"events":[],
        "observables":[{"id":"o1","math":["*","b","b"],"transformation":"lin","noise":1.0,"distribution":"normal"},
                       {"id":"o2","math":["+","a","b"],"transformation":"lin","noise":1.0,"distribution":"normal"},
                       {"id":"o3","math":["+","a",["*",0.0,"X"]],"transformation":"lin","noise":1.0,"distribution":"normal"}],
        "breakpoints":[]});
    let meas: Vec<Value> = vec![
        json!({"observable":"o1","time":1.0,"value":4.0}),
        json!({"observable":"o2","time":1.0,"value":-1.0}),
        json!({"observable":"o3","time":1.0,"value":1.0}),
    ];
    let par = |id: &str, nom: f64, est: bool| {
        json!({"id":id,"scale":"lin","lower":-10.0,"upper":10.0,"nominal":nom,"estimate":est,"prior":null,"init_prior":null})
    };
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,"measurements":meas,"t0":0.0,
        "parameters":[par("a", 1.0, n_a_est), par("b", 2.0, true)]});
    Problem::from_json(&p.to_string()).unwrap()
}

#[test]
fn restarts_leave_a_valley_that_restart_zero_cannot() {
    let p = two_valleys(true);
    // the reference in the upper valley (fitted from b = 2)
    let (x, c0) = reference(&p);
    assert!(x[1] > 1.0 && c0 > 1.0, "{x:?} {c0}");
    // restart 0 only: the walk stays in the valley, nothing below the reference
    let s0 = ProfileSettings { fit: fitopts(), restarts: 0, ..ProfileSettings::default() };
    let r0 = profile(&p, &x, &[0], c0, 1.92, 1.0, Some(1e-6), &s0).unwrap();
    assert!(r0.beat.is_none(), "{:?}", r0.beat);
    assert!(r0.points.iter().all(|q| q.x[1] > 0.0 && q.best_restart == Some(0)));
    // with restarts: a jittered start reaches b < 0, far below the reference: reported, the walk ends
    let s = ProfileSettings { fit: fitopts(), restarts: 8, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0, 1], c0, 1.92, 1.0, Some(1e-6), &s).unwrap();
    let beat = r.beat.as_ref().expect("a point below the reference");
    assert!(beat.best_restart.is_some_and(|k| k > 0) && beat.x[1] < 0.0 && beat.delta < -0.1, "{beat:?}");
    assert_eq!(r.stopped.len(), 4);
    assert!(r.stopped.iter().any(|s| s.2 == Stop::BelowReference));
    assert!(r.stopped.iter().all(|s| matches!(s.2, Stop::BelowReference | Stop::StoppedElsewhere | Stop::Bound)), "{:?}", r.stopped);
}

#[test]
fn every_way_a_side_ends_and_the_step_units() {
    let p = problem(-10.0, true);
    let (x, c0) = reference(&p);
    // max_points: a threshold out of reach
    let s = ProfileSettings { fit: fitopts(), restarts: 0, max_points: 2, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, 1e9, 1.0, None, &s).unwrap();
    assert_eq!(r.stopped, vec![(0, Side::Below, Stop::MaxPoints), (0, Side::Above, Stop::MaxPoints)]);
    // failed: every refit stops at its evaluation limit, at the smallest step
    let bad = FitOptions { max_nfev: 1, ..fitopts() };
    let s = ProfileSettings { fit: bad, restarts: 1, initial_step: 0.01, min_step: 0.01, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, 1.92, 1.0, None, &s).unwrap();
    assert!(r.stopped.iter().all(|s| s.2 == Stop::Failed), "{:?}", r.stopped);
    assert!(r.points.iter().all(|q| !q.ok && q.best_restart.is_none() && q.n_failed == 2));
    // step units: the flat c (ln) moves 0.1 decade = 0.1 ln 10 first; lin a moves 0.1 of its own units (the
    // threshold out of reach, so the rise limit max_cost_fraction × threshold does not halve the first step)
    let s = ProfileSettings { fit: fitopts(), restarts: 0, max_points: 1, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0, 2], c0, 1e9, 1.0, None, &s).unwrap();
    let first = |i: usize, side: Side| r.points.iter().find(|q| q.index == i && q.side == side).unwrap().value;
    assert!((first(2, Side::Above) - (x[2] + 0.1 * std::f64::consts::LN_10)).abs() < 1e-15);
    assert!((first(0, Side::Below) - (x[0] - 0.1)).abs() < 1e-15);
    // duplicated index, x_ref outside the bounds: refused
    assert!(profile(&p, &x, &[0, 0], c0, 1.92, 1.0, None, &s).is_err());
    let mut out = x.clone();
    out[0] = 20.0;
    assert!(profile(&p, &out, &[0], c0, 1.92, 1.0, None, &s).is_err());
}

#[test]
fn one_estimated_parameter() {
    // b fixed: holding a leaves nothing to refit; the profile is the cost itself, (n/σ²)... of o1, o2 only
    let p = two_valleys(false);
    let (x, c0) = reference(&p);
    let r = fit_start_held(&p, &x, &[0], &fitopts());
    assert!(r.converged && r.x == x && r.cost == c0);
    let s = ProfileSettings { fit: fitopts(), restarts: 2, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, 1.92, 1.0, None, &s).unwrap();
    assert!(r.points.iter().all(|q| q.ok));
    for q in &r.points {
        let e = p.evaluate(&q.x, &fitopts().sim).unwrap();
        assert_eq!(q.cost, e.cost());
    }
    assert!(r.stopped.iter().all(|s| s.2 == Stop::Crossed), "{:?}", r.stopped);
}

#[test]
fn diagnostics_on_the_exact_parabola_and_the_predictor() {
    let p = problem(-10.0, false);
    let (x, c0) = reference(&p);
    let threshold = 3.841458820694124 / 2.0;
    let s = ProfileSettings { fit: fitopts(), restarts: 2, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, threshold, 1.0, Some(1e-6), &s).unwrap();
    // b is refitted to the same value at every a: no jump, no prediction error, every refit agrees
    for (k, pt) in r.points.iter().enumerate() {
        assert!(pt.jump < 1e-8, "{k}: jump {}", pt.jump);
        let first = !r.points[..k].iter().any(|q| q.side == pt.side); // no branch jumps here
        assert_eq!(pt.predictor_error.is_nan(), first, "{k}");
        assert!(first || pt.predictor_error < 1e-8, "{k}: {}", pt.predictor_error);
        assert!(!pt.branch_jump && pt.n_agree == 3, "{k}: {pt:?}");
    }
    assert!(r.unresolved.is_empty() && r.branch_jumps.is_empty());
    // the predictor start: one more refit per step that has two earlier points, the same profile
    let sp = ProfileSettings { predictor: true, ..s.clone() };
    let q = profile(&p, &x, &[0], c0, threshold, 1.0, Some(1e-6), &sp).unwrap();
    assert_eq!(q.points.len(), r.points.len());
    let with_prediction = q.points.iter().filter(|pt| !pt.predictor_error.is_nan()).count();
    assert!(with_prediction > 0);
    // a prediction per step attempt (rejected ones too) from the second point of a side on
    let attempts: usize = [Side::Below, Side::Above]
        .iter()
        .map(|&sd| q.points.iter().filter(|pt| pt.side == sd).map(|pt| pt.step_number).max().unwrap_or(0))
        .sum();
    assert!(q.n_refits > r.n_refits && q.n_refits - r.n_refits < attempts, "{} {} {attempts}", q.n_refits, r.n_refits);
    for (a, b) in r.points.iter().zip(&q.points) {
        assert_eq!(a.value, b.value);
        assert!((a.delta - b.delta).abs() < 1e-9 * a.delta.abs().max(1.0), "{} {}", a.delta, b.delta);
        assert!(b.n_agree >= 3 && b.n_agree <= 4);
    }
    // off by default (PhosKinTime's walk has no predictor start); the walk is deterministic
    let again = profile(&p, &x, &[0], c0, threshold, 1.0, Some(1e-6), &s).unwrap();
    assert_eq!(again.n_refits, r.n_refits);
    assert!(again.points.iter().zip(&r.points).all(|(a, b)| a.delta.to_bits() == b.delta.to_bits()));
}

/// c (ln) has two valleys, c = e and c = 1/e (o1 = (c − e)(c − 1/e), data 0, σ = 0.01); o2 = c − a (data 0, σ = 1)
/// tilts them: c = 1/e is the lower one while a < (e + 1/e) / 2 ≈ 1.54, c = e above; o3 = a (data 0.4, σ = 1).
fn switching_valleys() -> Problem {
    let e = std::f64::consts::E;
    let model = json!({"format":"phoskintime-core-model/1","id":"sv","source":{"sbml_sha256":"0"},
        "constants":[{"id":"a","value":0.4},{"id":"c","value":0.37}],
        "discrete":[],"states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*",0.0,"X"],"stoichiometry":[["X",-1]]}],"rate_rules":[],"events":[],
        "observables":[{"id":"o1","math":["*",["-","c",e],["-","c",1.0 / e]],"transformation":"lin","noise":0.01,"distribution":"normal"},
                       {"id":"o2","math":["-","c","a"],"transformation":"lin","noise":1.0,"distribution":"normal"},
                       {"id":"o3","math":["+","a",["*",0.0,"X"]],"transformation":"lin","noise":1.0,"distribution":"normal"}],
        "breakpoints":[]});
    let meas: Vec<Value> = vec![
        json!({"observable":"o1","time":1.0,"value":0.0}),
        json!({"observable":"o2","time":1.0,"value":0.0}),
        json!({"observable":"o3","time":1.0,"value":0.4}),
    ];
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,"measurements":meas,"t0":0.0,
        "parameters":[
            {"id":"a","scale":"lin","lower":0.0,"upper":10.0,"nominal":0.4,"estimate":true,"prior":null,"init_prior":null},
            {"id":"c","scale":"log","lower":1e-3,"upper":1e3,"nominal":0.37,"estimate":true,"prior":null,"init_prior":null}]});
    Problem::from_json(&p.to_string()).unwrap()
}

#[test]
fn a_switch_of_valley_is_a_branch_jump() {
    let p = switching_valleys();
    let (x, c0) = reference(&p);
    assert!((x[1] + 1.0).abs() < 0.05, "{x:?}"); // ln c ≈ −1
    let s = ProfileSettings { fit: fitopts(), restarts: 8, ..ProfileSettings::default() };
    let r = profile(&p, &x, &[0], c0, 1.92, 1.0, None, &s).unwrap();
    assert!(r.beat.is_none());
    let above: Vec<&pkt_fit::profile::ProfilePoint> = r.points.iter().filter(|q| q.side == Side::Above && q.ok).collect();
    // the walk follows c = 1/e, then the refits move to c = e: one branch jump, at the switch, of about 2 e-folds
    let k = above.iter().position(|q| q.x[1] > 0.0).expect("the walk reaches the other valley");
    assert!(k >= 2, "{k}");
    assert!(above[..k].iter().all(|q| !q.branch_jump && q.x[1] < 0.0));
    assert!(above[k].branch_jump && above[k].jump > 1.5 && above[k].predictor_error > 1.5, "{:?}", above[k]);
    assert!(above[k + 1..].iter().all(|q| !q.branch_jump && q.x[1] > 0.0));
    // the jump point starts a new branch: no prediction across it for the next point
    assert!(above[k + 1].predictor_error.is_nan());
    assert_eq!(r.branch_jumps.len(), 1);
    assert!(std::ptr::eq(&r.points[r.branch_jumps[0]], above[k]));
    eprintln!("switch at a = {:.3}, jump {:.3}, agree {}, unresolved {:?}", above[k].value, above[k].jump, above[k].n_agree, r.unresolved);
}

#[test]
fn a_jump_on_the_first_point_is_tested_by_its_distance() {
    // one step from the reference past the switch (rises up to the threshold accepted; restarts uniform in the
    // box, so both valleys are tried): the first point, which has no prediction, is already in the other valley
    let p = switching_valleys();
    let (x, c0) = reference(&p);
    let s = ProfileSettings {
        fit: fitopts(), restarts: 8, jitter: vec![f64::INFINITY], initial_step: 1.5, max_step: 2.0, max_cost_fraction: 1.0,
        ..ProfileSettings::default()
    };
    let r = profile(&p, &x, &[0], c0, 1.92, 1.0, None, &s).unwrap();
    let first = r.points.iter().find(|q| q.side == Side::Above).unwrap();
    assert!(first.x[1] > 0.0 && first.predictor_error.is_nan(), "{first:?}");
    assert!(first.branch_jump && first.jump > 1.5, "{first:?}");
    assert!(r.branch_jumps.contains(&r.points.iter().position(|q| std::ptr::eq(q, first)).unwrap()));
}

/// Counts the callbacks; ends the walk at the `refits`th question or the `done`th report.
struct Stopping {
    asked: std::sync::atomic::AtomicUsize,
    stop_at: usize,
    stop_done: usize,
    seen: std::sync::Mutex<Vec<(usize, usize)>>,
}

impl pkt_fit::profile::ProfileHook for Stopping {
    fn cancelled(&self) -> bool {
        self.asked.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1 >= self.stop_at
    }

    fn parameters_done(&self, done: usize, total: usize) -> bool {
        self.seen.lock().unwrap().push((done, total));
        done < self.stop_done
    }
}

#[test]
fn a_hook_sees_the_parameters_finish_and_can_end_the_walk() {
    use pkt_fit::profile::profile_with;
    let p = problem(-10.0, true);
    let (x, c0) = reference(&p);
    for threads in [1, 4] {
        let s = ProfileSettings { fit: fitopts(), restarts: 1, threads, ..ProfileSettings::default() };
        let plain = profile(&p, &x, &[0, 2], c0, 1.92, 1.0, None, &s).unwrap();
        let run = |stop_at: usize, stop_done: usize| {
            let h = Stopping { asked: Default::default(), stop_at, stop_done, seen: Default::default() };
            let r = profile_with(&p, &x, &[0, 2], c0, 1.92, 1.0, None, &s, &h).unwrap();
            (r, h.seen.into_inner().unwrap(), h.asked.into_inner())
        };
        let (r, seen, asked) = run(usize::MAX, usize::MAX);
        let r = r.unwrap();
        assert_eq!(r.points.len(), plain.points.len());
        assert!(r.points.iter().zip(&plain.points).all(|(a, b)| a.delta.to_bits() == b.delta.to_bits()));
        assert_eq!(seen, [(1, 2), (2, 2)]);
        // once per refit and once after the last round
        assert_eq!(asked, r.n_refits + 1);
        assert!(run(1, usize::MAX).0.is_none());
        assert!(run(5, usize::MAX).0.is_none());
        assert!(run(asked, usize::MAX).0.is_none());
        let (r, seen, _) = run(usize::MAX, 1);
        assert!(r.is_none() && seen == [(1, 2)]);
        assert!(run(usize::MAX, 2).0.is_none());
    }
}
