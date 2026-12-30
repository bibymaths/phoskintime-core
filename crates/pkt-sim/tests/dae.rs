//! Models with algebraic rules (index-1 DAEs) against closed-form solutions (invented).
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model(states: &str, rules: &str, rate_rules: &str, events: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":null,"constants":[{{"id":"k","value":1.0}},{{"id":"T","value":3.0}}],
        "discrete":[],"states":[{states}],"assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{rate_rules}],"algebraic_rules":[{rules}],"events":[{events}],"observables":[],"breakpoints":[]}}"#
    )
}

/// x' = -k z, 0 = x + z - T (so z = T - x), 0 = w^3 - z (nonlinear, its own block).
fn chain() -> Compiled {
    Compiled::from_json(&model(
        r#"{"id":"x","initial":1.0},{"id":"z","initial":0.0},{"id":"w","initial":1.0}"#,
        r#"{"target":"z","math":["-",["+","x","z"],"T"]},{"target":"w","math":["-",["*","w",["*","w","w"]],"z"]}"#,
        r#"{"target":"x","math":["*","k","z"]}"#,
        "",
    ))
    .unwrap()
}

fn options(method: Method) -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method, ..Default::default() }
}

#[test]
fn radau_and_bdf_give_the_closed_form() {
    let c = chain();
    let sel = [c.reg_of("x").unwrap(), c.reg_of("z").unwrap(), c.reg_of("w").unwrap()];
    let times: Vec<f64> = (0..=8).map(|i| i as f64 * 0.25).collect();
    for method in [Method::Radau5, Method::Bdf] {
        // x' = k (T - x), x(0) = 1
        let r = c.simulate::<4>(None, &times, &sel, &options(method)).unwrap();
        for (i, &t) in times.iter().enumerate() {
            let x = 3.0 - 2.0 * (-t).exp();
            let exact = [x, 3.0 - x, (3.0 - x).cbrt()];
            for (j, e) in exact.iter().enumerate() {
                let got = r.values[i][j][0];
                assert!((got - e).abs() < 1e-7, "{method:?} t={t} {j}: {got} vs {e}");
                assert_eq!(r.values[i][j], [got; 4]);
            }
        }
    }
}

#[test]
fn a_time_event_keeps_the_rules() {
    // at t = 1 the event sets x to 0: z jumps to T
    let c = Compiled::from_json(&model(
        r#"{"id":"x","initial":1.0},{"id":"z","initial":0.0}"#,
        r#"{"target":"z","math":["-",["+","x","z"],"T"]}"#,
        r#"{"target":"x","math":["*","k","z"]}"#,
        r#"{"id":"e","trigger":["geq","time",1.0],"persistent":true,"initial_value":true,"use_values_from_trigger_time":true,
            "assignments":[{"target":"x","math":0.0}]}"#,
    ))
    .unwrap();
    let sel = [c.reg_of("x").unwrap(), c.reg_of("z").unwrap()];
    for method in [Method::Radau5, Method::Bdf] {
        let r = c.simulate::<1>(None, &[1.0, 2.0], &sel, &options(method)).unwrap();
        assert!((r.values[0][1][0] - 3.0).abs() < 1e-9, "{method:?}");
        let x = 3.0 - 3.0 * (-1.0f64).exp();
        assert!((r.values[1][0][0] - x).abs() < 1e-7, "{method:?}: {}", r.values[1][0][0]);
        assert!((r.values[1][1][0] - (3.0 - x)).abs() < 1e-7, "{method:?}");
    }
}

#[test]
fn a_state_event_on_an_algebraic_variable() {
    // z = T - x falls through 1 at t = ln 2: x is set back to 1
    let c = Compiled::from_json(&model(
        r#"{"id":"x","initial":1.0},{"id":"z","initial":0.0}"#,
        r#"{"target":"z","math":["-",["+","x","z"],"T"]}"#,
        r#"{"target":"x","math":["*","k","z"]}"#,
        r#"{"id":"e","trigger":["lt","z",1.0],"persistent":true,"initial_value":true,"use_values_from_trigger_time":true,
            "assignments":[{"target":"x","math":1.0}]}"#,
    ))
    .unwrap();
    let sel = [c.reg_of("x").unwrap()];
    let t = 1.0;
    let r = c.simulate::<1>(None, &[t], &sel, &options(Method::Bdf)).unwrap();
    let exact = 3.0 - 2.0 * (-(t - std::f64::consts::LN_2)).exp();
    assert!((r.values[0][0][0] - exact).abs() < 1e-6, "{} vs {exact}", r.values[0][0][0]);
}

#[test]
fn refusals_name_the_construct() {
    let c = chain();
    let sel = [c.reg_of("x").unwrap()];
    for method in [Method::Sdirk4, Method::KenCarp5, Method::Tsit5, Method::Lsoda] {
        let e = c.simulate::<1>(None, &[1.0], &sel, &options(method)).unwrap_err().to_string();
        assert!(e.contains("algebraic rules"), "{method:?}: {e}");
    }
    let o = options(Method::Bdf);
    let e = c.sensitivities::<1>(None, &[], &[1.0], &sel, &[0], &o).map(|_| ()).unwrap_err().to_string();
    assert!(e.contains("algebraic rules"), "{e}");
    let e = c.rhs::<1>(None, 0.0, 0.0, &[[1.0], [2.0], [1.0]]).unwrap_err().to_string();
    assert!(e.contains("algebraic rules"), "{e}");
}

#[test]
fn a_rule_that_cannot_be_solved_fails_at_the_start() {
    // 0 = z^2 + 1 has no real solution; 0 = x - 1 does not hold z at all (index 2): singular
    for math in [r#"["+",["*","z","z"],1.0]"#, r#"["-","x",1.0]"#] {
        let c = Compiled::from_json(&model(
            r#"{"id":"x","initial":1.0},{"id":"z","initial":2.0}"#,
            &format!(r#"{{"target":"z","math":{math}}}"#),
            r#"{"target":"x","math":"z"}"#,
            "",
        ))
        .unwrap();
        let sel = [c.reg_of("x").unwrap()];
        let e = c.simulate::<1>(None, &[1.0], &sel, &options(Method::Radau5)).unwrap_err().to_string();
        assert!(e.contains("algebraic rules"), "{e}");
    }
}
