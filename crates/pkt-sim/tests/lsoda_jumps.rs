//! LSODA at tight tolerances through jumps in the rates that no stop announces (an invented model): a periodic
//! stimulus written as `piecewise` on time.
//!
//! Such a jump is passed only by a step h with h J about the tolerance, and the high-order history must be dropped
//! there: both a minimum step of 1e-13 |t| and a step-size cut at unchanged order stop with "step size below its
//! minimum".
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

const PERIOD: f64 = 14.0;
const ON: f64 = 1.0;
const AMPLITUDE: f64 = 100.0;
const RATE: f64 = 0.3;

/// a' = s(t) - 0.3 a, s = 100 while t mod 14 < 1, else 0; b' = 0.05 (a - b).
fn model() -> Compiled {
    let phase = format!(r#"["-","time",["*",["floor",["/","time",{PERIOD}]],{PERIOD}]]"#);
    let s = format!(r#"["piecewise",{AMPLITUDE},["lt",{phase},{ON}],0]"#);
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},"constants":[],
        "discrete":[],"states":[{{"id":"a","initial":0.0}},{{"id":"b","initial":0.0}}],"assignments":[],
        "initial_assignments":[],"reactions":[],
        "rate_rules":[{{"target":"a","math":["-",{s},["*",{RATE},"a"]]}},
                      {{"target":"b","math":["*",0.05,["-","a","b"]]}}],
        "events":[],"observables":[],"breakpoints":[]}}"#
    );
    Compiled::from_json(&m).unwrap()
}

/// a(t): exponential towards s / RATE on each stretch of constant s.
fn exact(t: f64) -> f64 {
    let (mut a, mut at) = (0.0, 0.0);
    let mut k = 0.0;
    loop {
        for (end, s) in [(k * PERIOD + ON, AMPLITUDE), ((k + 1.0) * PERIOD, 0.0)] {
            let to = end.min(t);
            a = s / RATE + (a - s / RATE) * (-RATE * (to - at)).exp();
            at = to;
            if t <= end {
                return a;
            }
        }
        k += 1.0;
    }
}

#[test]
fn lsoda_passes_unannounced_jumps_at_tight_tolerances() {
    let c = model();
    let o = SimOptions { method: Method::Lsoda, rtol: 1e-12, atol: 1e-14, max_steps: 1_000_000, ..SimOptions::default() };
    let times: Vec<f64> = (0..=80).map(f64::from).collect();
    let r = c.simulate::<1>(None, &times, &[c.reg_of("a").unwrap()], &o).unwrap();
    assert_eq!(r.lane_errors[0], None);
    for (i, &t) in times.iter().enumerate() {
        let (got, want) = (r.values[i][0][0], exact(t));
        // the global error of a few thousand steps at rtol 1e-12
        assert!((got - want).abs() <= 1e-8 * want.abs() + 1e-10, "t = {t}: {got} against {want}");
    }
}
