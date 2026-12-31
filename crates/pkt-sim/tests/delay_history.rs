//! `delay()`'s history error (SimOptions::delay_history_control): `dX/dt = -k X(t - tau)`, `X = 1` before 0, has
//! an exact solution by the method of steps (a polynomial on each `[j tau, (j + 1) tau]`). Without the control the
//! cubic history is never measured and the error past `4 tau` stays near 1e-7..1e-6 whatever rtol; with it the
//! error is of the order of rtol.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

const K: f64 = 0.9;
const TAU: f64 = 0.7;

/// The exact solution at `t` (method of steps; local variable `s = t - j tau`).
fn exact(t: f64) -> f64 {
    let mut piece = vec![1.0]; // X on [-tau, 0], coefficients in s
    let mut x0 = 1.0;
    for j in 0.. {
        // X_j(s) = x0 - k * integral_0^s X_{j-1}(u) du
        let mut next = vec![x0];
        for (p, c) in piece.iter().enumerate() {
            next.push(-K * c / (p + 1) as f64);
        }
        let eval = |s: f64| next.iter().rev().fold(0.0, |a, c| a * s + c);
        if t <= (j + 1) as f64 * TAU {
            return eval(t - j as f64 * TAU);
        }
        x0 = eval(TAU);
        piece = next;
    }
    unreachable!()
}

fn model() -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"d","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"k","value":{K}}},{{"id":"tau","value":{TAU}}}],"discrete":[],
        "states":[{{"id":"X","initial":1.0}}],"assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{{"target":"X","math":["neg",["*","k",["delay","X","tau"]]]}}],"events":[],"observables":[],
        "breakpoints":[]}}"#
    ))
    .unwrap()
}

fn max_error(c: &Compiled, o: &SimOptions, times: &[f64]) -> f64 {
    let r = c.simulate::<1>(None, times, &[c.reg_of("X").unwrap()], o).unwrap();
    times.iter().zip(&r.values).map(|(&t, v)| (v[0][0] - exact(t)).abs()).fold(0.0, f64::max)
}

#[test]
fn history_error_is_controlled() {
    let c = model();
    let times: Vec<f64> = (0..=24).map(|i| 0.25 * i as f64).collect(); // to 6 (8.6 tau)
    for method in [Method::KenCarp5, Method::Tsit5] {
        let mut free = vec![];
        for rtol in [1e-8, 1e-10, 1e-12] {
            let o = SimOptions { method, rtol, atol: rtol * 1e-2, ..Default::default() };
            let off = max_error(&c, &o, &times);
            let on = max_error(&c, &SimOptions { delay_history_control: true, ..o.clone() }, &times);
            eprintln!("{method:?} rtol {rtol:e}: without control {off:.2e}, with {on:.2e}");
            assert!(on < 100.0 * rtol, "{method:?} rtol {rtol:e}: {on:e}");
            free.push(off);
        }
        // without the control the error does not fall with rtol: the history defect
        assert!(free[2] > 1e3 * 1e-12, "{method:?}: {free:?}");
    }
}

#[test]
fn off_by_default() {
    assert!(!SimOptions::default().delay_history_control);
}

#[test]
fn refused_without_a_tableau() {
    let c = model();
    let o = SimOptions { method: Method::Bdf, delay_history_control: true, ..Default::default() };
    assert!(c.simulate::<1>(None, &[0.0, 1.0], &[c.reg_of("X").unwrap()], &o).is_err());
}
