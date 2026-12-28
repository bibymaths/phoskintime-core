//! Pre-equilibration of a model with a state that no state's rate reads and whose own rate is identically zero
//! while the drug is absent (an accumulator: a zero eigenvalue that is not a conservation law). Invented model with
//! a closed form: X' = kin - kx X, M' = u X - d M, S' = kb X M, S(t0) = 0.5. Pre-equilibrated at u = 0:
//! X = kin/kx, M = 0, S = 0.5. Run at u: M(t) = X u/d (1 - e^{-d t}), S(t) = 0.5 + kb X^2 u/d (t - (1 - e^{-d t})/d).
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

const KIN: f64 = 0.6;
const KX: f64 = 0.4;
const D: f64 = 0.7;
const KB: f64 = 1.3;
const S0: f64 = 0.5;
const TIMES: [f64; 4] = [0.0, 0.5, 2.0, 6.0];

/// `extra`: the rate of a fourth state `Y` (initial `y0`), and `feed`, the rate of `S`.
fn model(u: f64, feed: &str, extra: Option<(f64, &str)>) -> Compiled {
    let (st, rx) = match extra {
        Some((y0, rate)) => (
            format!(r#",{{"id":"Y","initial":{y0:?}}}"#),
            format!(r#",{{"id":"r_y","rate":{rate},"stoichiometry":[["Y",1]]}}"#),
        ),
        None => (String::new(), String::new()),
    };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"acc","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":{KIN}}},{{"id":"kx","value":{KX}}},{{"id":"d","value":{D}}},
                     {{"id":"kb","value":{KB}}},{{"id":"u","value":{u:?}}}],"discrete":[],
        "states":[{{"id":"X","initial":1.0}},{{"id":"M","initial":0.0}},{{"id":"S","initial":{S0}}}{st}],
        "assignments":[],"initial_assignments":[],
        "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["X",1]]}},
                     {{"id":"r_out","rate":["*","kx","X"],"stoichiometry":[["X",-1]]}},
                     {{"id":"r_on","rate":["*","u","X"],"stoichiometry":[["M",1]]}},
                     {{"id":"r_off","rate":["*","d","M"],"stoichiometry":[["M",-1]]}},
                     {{"id":"r_s","rate":{feed},"stoichiometry":[["S",1]]}}{rx}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

const FEED: &str = r#"["*","kb","X","M"]"#;

fn opts(m: Method, pre_u: Option<f64>) -> SimOptions {
    let constants = pre_u.map(|v| vec![(4, v)]).unwrap_or_default();
    SimOptions { rtol: 1e-10, atol: 1e-12, method: m, preequilibration: Some(PreEquilibration { constants, tol: 1e-12 }), ..Default::default() }
}

fn exact(kin: f64, kb: f64, t: f64) -> f64 {
    let x = kin / KX;
    S0 + kb * x * x / D * (t - (1.0 - (-D * t).exp()) / D)
}

#[test]
fn accumulator_is_accepted_with_the_closed_form() {
    let c = model(1.0, FEED, None);
    let s = c.reg_of("S").unwrap();
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Bdf] {
        let r = c.simulate::<1>(None, &TIMES, &[s], &opts(m, Some(0.0))).unwrap();
        for (i, &t) in TIMES.iter().enumerate() {
            let want = exact(KIN, KB, t);
            assert!((r.values[i][0][0] - want).abs() < 1e-7 * want, "{m:?} t={t}: {} {want}", r.values[i][0][0]);
        }
        assert!(r.steady.as_ref().is_some_and(|s| s.accepted[0]));
    }
}

#[test]
fn accumulator_sensitivities() {
    let c = model(1.0, FEED, None);
    let s = c.reg_of("S").unwrap();
    for m in [Method::KenCarp5, Method::Sdirk4] {
        let (_, d) = c.jacobian_lanes::<2>(&[KIN, KX, D, KB, 1.0], &[0, 3], &TIMES, &[s], &opts(m, Some(0.0))).unwrap();
        for (i, &t) in TIMES.iter().enumerate().skip(1) {
            let grow = exact(KIN, KB, t) - S0;
            for (j, want) in [(0, 2.0 * grow / KIN), (1, grow / KB)] {
                assert!((d[i][0][j] - want).abs() < 1e-6 * want, "{m:?} t={t} {j}: {} {want}", d[i][0][j]);
            }
        }
    }
}

/// An accumulator whose input is non-zero on the way to rest: its rest value depends on the path, which the rest
/// search does not give. Still refused.
#[test]
fn accumulator_fed_by_a_transient_is_refused() {
    let c = model(1.0, FEED, Some((1.0, r#"["*",-1.0,"Y"]"#)));
    assert!(c.simulate::<1>(None, &TIMES, &[c.reg_of("S").unwrap()], &opts(Method::KenCarp5, Some(0.0))).is_ok());
    let c = model(1.0, r#""Y""#, Some((1.0, r#"["*",-1.0,"Y"]"#)));
    let e = c.simulate::<1>(None, &TIMES, &[c.reg_of("S").unwrap()], &opts(Method::KenCarp5, Some(0.0)));
    assert!(e.is_err_and(|e| e.to_string().contains("eigenvalue")));
}

/// A state that reads itself (Y' = d Y, Y = 0) is not neutral: an unstable rest state stays refused.
#[test]
fn unstable_state_at_zero_is_refused() {
    let c = model(1.0, FEED, Some((0.0, r#"["*","d","Y"]"#)));
    let e = c.simulate::<1>(None, &TIMES, &[c.reg_of("S").unwrap()], &opts(Method::KenCarp5, Some(0.0)));
    assert!(e.is_err_and(|e| e.to_string().contains("eigenvalue")));
}

/// The accumulator is neutral only because u = 0. Differentiating u there, the pre-equilibration's accumulation has
/// no finite derivative: refused. (u is not overridden: its value 0 is the run's own.)
#[test]
fn sensitivity_to_the_zero_that_makes_it_neutral_is_refused() {
    let c = model(0.0, FEED, None);
    let s = c.reg_of("S").unwrap();
    assert!(c.simulate::<1>(None, &TIMES, &[s], &opts(Method::KenCarp5, None)).is_ok());
    let e = c.jacobian_lanes::<2>(&[KIN, KX, D, KB, 0.0], &[4, 0], &TIMES, &[s], &opts(Method::KenCarp5, None));
    assert!(e.is_err_and(|e| e.to_string().contains("singular")));
}
