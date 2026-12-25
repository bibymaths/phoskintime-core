//! `SimOptions::controller` with the methods that have their own step control (Radau5, BDF, LSODA): `dtmax` is
//! honoured, every other setting that differs from the default is refused. And LSODA at tight tolerances. Invented
//! models.
mod common;
use pkt_model::error::CoreError;
use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions};

const OWN: [Method; 3] = [Method::Radau5, Method::Bdf, Method::Lsoda];

/// a <-> b fast (both rates 1e4), b -> c slow: stiff
fn stiff() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"s","source":{"sbml_sha256":"0"},"constants":[],"discrete":[],
        "states":[{"id":"a","initial":1.0},{"id":"b","initial":0.0},{"id":"c","initial":0.0}],"assignments":[],
        "initial_assignments":[],"reactions":[
          {"id":"f","rate":["*",1e4,"a"],"stoichiometry":[["a",-1],["b",1]]},
          {"id":"r","rate":["*",1e4,"b"],"stoichiometry":[["b",-1],["a",1]]},
          {"id":"s","rate":["*",1.0,"b"],"stoichiometry":[["b",-1],["c",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

const TIMES: [f64; 4] = [0.0, 0.1, 1.0, 10.0];

#[test]
fn settings_of_the_rk_controller_are_refused() {
    let c = stiff();
    let sel = [c.reg_of("c").unwrap()];
    let d = Controller::default();
    let cases = [
        ("pcoeff", Controller { pcoeff: 0.3, ..d }),
        ("icoeff", Controller { icoeff: 0.7, ..d }),
        ("dcoeff", Controller { dcoeff: 0.1, ..d }),
        ("safety", Controller { safety: 0.8, ..d }),
        ("factormin", Controller { factormin: 0.1, ..d }),
        ("factormax", Controller { factormax: 10.0, ..d }),
        ("no_shrink_on_accept", Controller { no_shrink_on_accept: true, ..d }),
        ("constant", Controller { constant: Some(0.01), ..d }),
    ];
    for m in OWN {
        for (name, controller) in cases {
            // dtmax beside a refused setting does not make it acceptable
            for dtmax in [None, Some(0.5)] {
                let o = SimOptions { method: m, controller: Controller { dtmax, ..controller }, ..Default::default() };
                match c.simulate::<1>(None, &TIMES, &sel, &o) {
                    Err(CoreError::Input(msg)) => assert!(
                        msg.contains(&format!("controller.{name}")) && msg.contains(m.name()),
                        "{m:?} {name}: {msg}"
                    ),
                    other => panic!("{m:?} {name}: {:?}", other.map(|r| r.steps)),
                }
            }
        }
        // several: each is named
        let o = SimOptions { method: m, controller: Controller::pid(0.3, 0.7, 0.0), ..Default::default() };
        let msg = c.simulate::<1>(None, &TIMES, &sel, &o).unwrap_err().to_string();
        for name in ["pcoeff", "icoeff", "factormax", "no_shrink_on_accept"] {
            assert!(msg.contains(&format!("controller.{name}")), "{m:?} {name}: {msg}");
        }
        for h in [0.0, -1.0, f64::NAN] {
            let o = SimOptions { method: m, controller: Controller { dtmax: Some(h), ..d }, ..Default::default() };
            let msg = c.simulate::<1>(None, &TIMES, &sel, &o).unwrap_err().to_string();
            assert!(msg.contains("controller.dtmax"), "{m:?} {h}: {msg}");
        }
    }
}

#[test]
fn no_step_is_larger_than_dtmax() {
    let c = stiff();
    let sel = [c.reg_of("c").unwrap()];
    for m in OWN {
        let base = SimOptions { method: m, record_steps: true, ..Default::default() };
        let free = c.simulate::<1>(None, &TIMES, &sel, &base).unwrap();
        // the initial step too (h0 above dtmax)
        for (dtmax, h0) in [(0.03, None), (0.013, None), (1e-3, Some(0.5))] {
            let o = SimOptions { controller: Controller { dtmax: Some(dtmax), ..Default::default() }, h0, ..base.clone() };
            let largest_free = free.step_log.iter().fold(0.0f64, |a, s| a.max(s.1));
            assert!(largest_free > 2.0 * dtmax, "{m:?}: the limit must bite ({largest_free})");
            let r = c.simulate::<1>(None, &TIMES, &sel, &o).unwrap();
            assert!(!r.step_log.is_empty() && r.step_log.len() == r.steps, "{m:?}");
            for &(t, h) in &r.step_log {
                // 1e-12: a step onto a stop is stop - t, rounded
                assert!(h <= dtmax * (1.0 + 1e-12), "{m:?} dtmax {dtmax}: step {h} at {t}");
            }
            assert!(r.steps as f64 >= 10.0 / dtmax - 1.0, "{m:?}: {} steps", r.steps);
            // LSODA's order selection must go on under the limit: not many more steps than the limit asks for
            assert!((r.steps as f64) < 10.0 / dtmax + 3.0 * free.steps as f64, "{m:?} dtmax {dtmax}: {} steps", r.steps);
            for (a, b) in r.values.iter().zip(&free.values) {
                assert!((a[0][0] - b[0][0]).abs() < 1e-6, "{m:?} dtmax {dtmax}: {} {}", a[0][0], b[0][0]);
            }
        }
    }
}

#[test]
fn an_inactive_dtmax_changes_no_bits() {
    let mut compared = 0;
    for seed in 0..12u64 {
        let (json, p) = common::model(seed, false);
        let c = Compiled::from_json(&json).unwrap();
        let sel: Vec<u32> = p.outs.iter().filter_map(|n| c.reg_of(n)).collect();
        for m in OWN {
            let run = |dtmax: Option<f64>| {
                let o = SimOptions {
                    method: m,
                    controller: Controller { dtmax, ..Default::default() },
                    max_steps: 100_000,
                    ..Default::default()
                };
                c.simulate::<1>(None, &common::TIMES, &sel, &o).map(|r| {
                    let bits: Vec<u64> = r.values.iter().flatten().flatten().map(|x| x.to_bits()).collect();
                    (bits, r.steps, r.rejected, r.newton_iters)
                })
            };
            let free = run(None);
            compared += usize::from(free.is_ok());
            for dtmax in [f64::INFINITY, 1e9] {
                assert_eq!(run(Some(dtmax)), free, "{m:?} seed {seed} dtmax {dtmax}");
            }
        }
    }
    assert!(compared > 20, "{compared}");
}

#[test]
fn lsoda_solves_a_stiff_model_at_tight_tolerances() {
    // LSODA's Adams corrector tests against newton_tol without the Runge-Kutta methods' floor of 10 eps / rtol.
    // No floor is applied: it fixed none of the failures seen, and with it this model fails at rtol 1e-13
    let c = stiff();
    let sel = [c.reg_of("c").unwrap()];
    let reference = {
        let o = SimOptions { method: Method::Radau5, rtol: 1e-12, atol: 1e-14, ..Default::default() };
        c.simulate::<1>(None, &TIMES, &sel, &o).unwrap()
    };
    for rtol in [1e-12, 1e-13] {
        let o = SimOptions { method: Method::Lsoda, rtol, atol: rtol * 1e-2, ..Default::default() };
        let r = c.simulate::<1>(None, &TIMES, &sel, &o).unwrap();
        assert!(r.steps + r.rejected < 3000, "rtol {rtol:e}: {} + {}", r.steps, r.rejected);
        for (a, b) in r.values.iter().zip(&reference.values) {
            assert!((a[0][0] - b[0][0]).abs() < 1e-9, "rtol {rtol:e}: {} {}", a[0][0], b[0][0]);
        }
    }
}
