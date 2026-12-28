//! Branch switching with the exact second derivative of core models (pkt-bif), on the transcritical and pitchfork
//! closed forms: D²G against its closed form, the branch tangents to rounding, and the switched branch on its
//! closed-form curve. Upstream's stencil stays available (`BranchSwitcher::exact = false`).

use pkt_bif::branch_switch::BranchSwitcher;
use pkt_bif::continuation::{ContinuationOptions, DefiningSystem};
use pkt_bif::core_model::{CoreModel, CoreModelOptions};
use pkt_bif::equilibrium::EquilibriumCurve;
use pkt_bif::matrix::dot;
use pkt_bif::run::EquilibriumRun;

fn model(rate: &str) -> CoreModel {
    let json = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"bp","source":{{}},
        "constants":[{{"id":"lam","value":-0.5}}],"discrete":[],
        "states":[{{"id":"u","initial":0.0}}],"assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{{"target":"u","math":{rate}}}],"events":[],"observables":[],"breakpoints":[]}}"#
    );
    CoreModel::from_json(&json, CoreModelOptions::default()).unwrap()
}

const TRANSCRITICAL: &str = r#"["-",["*","lam","u"],["*","u","u"]]"#;
const PITCHFORK: &str = r#"["-",["*","lam","u"],["*","u","u","u"]]"#;

fn same_direction(a: &[f64], b: &[f64]) -> f64 {
    (dot(a, b).abs() - 1.0).abs()
}

#[test]
fn second_derivative_of_the_defining_system_is_exact() {
    let options = ContinuationOptions::default();
    let (p, q) = ([0.3, -0.7], [1.1, 0.4]);
    for (rate, (u, lam), want) in [
        // λu − u²: D²G[p, q] = p_λ q_u + p_u q_λ − 2 p_u q_u
        (TRANSCRITICAL, (0.25, 0.1), p[1] * q[0] + p[0] * q[1] - 2.0 * p[0] * q[0]),
        // λu − u³: D²G[p, q] = p_λ q_u + p_u q_λ − 6 u p_u q_u
        (PITCHFORK, (0.25, 0.1), p[1] * q[0] + p[0] * q[1] - 6.0 * 0.25 * p[0] * q[0]),
    ] {
        let m = model(rate);
        let curve = EquilibriumCurve::new(&m, &[lam], 0, &options).unwrap();
        let mut out = [0.0];
        assert!(curve.second_derivative(&[u, lam], &p, &q, &mut out), "exact D²G available");
        assert!((out[0] - want).abs() <= 1e-15, "D²G {} vs {want}", out[0]);
    }
}

#[test]
fn branch_tangents_to_rounding() {
    let options = ContinuationOptions::default();
    let diag = [1.0 / 2f64.sqrt(), 1.0 / 2f64.sqrt()];
    for (rate, second) in [(TRANSCRITICAL, diag), (PITCHFORK, [1.0, 0.0])] {
        let m = model(rate);
        let curve = EquilibriumCurve::new(&m, &[0.0], 0, &options).unwrap();
        let sw = BranchSwitcher::new(&curve, &options);
        let t = sw.tangents(&[0.0, 0.0]).unwrap();
        let err = |e: &[f64]| same_direction(&t.t1, e).min(same_direction(&t.t2, e));
        assert!(err(&[0.0, 1.0]) <= 1e-12, "u = 0 branch tangent: {:?} {:?}", t.t1, t.t2);
        assert!(err(&second) <= 1e-12, "second branch tangent: {:?} {:?}", t.t1, t.t2);
        // the stencil option still works (upstream's tolerance)
        let mut fd = BranchSwitcher::new(&curve, &options);
        fd.exact = false;
        let t = fd.tangents(&[0.0, 0.0]).unwrap();
        let err = |e: &[f64]| same_direction(&t.t1, e).min(same_direction(&t.t2, e));
        assert!(err(&[0.0, 1.0]) <= 1e-4 && err(&second) <= 1e-4, "stencil tangents");
    }
}

#[test]
fn switched_transcritical_branch_lies_on_u_equals_lambda() {
    let m = model(TRANSCRITICAL);
    let options = ContinuationOptions { parameter_min: -0.5, parameter_max: 0.5, max_step: 0.05, ..Default::default() };
    let run = EquilibriumRun {
        problem: &m,
        model_name: "tc".into(),
        model_source: "core".into(),
        lambda0: vec![-0.5],
        active: 0,
        u0: vec![0.0],
        direction: 1,
        options,
    };
    let res = run.run_switching().unwrap();
    let other = res.branches.iter().find(|b| b.points.iter().any(|p| p.u[0].abs() > 1e-3)).expect("a switched branch off u = 0");
    let worst = other.points.iter().map(|p| (p.u[0] - p.lambda[0]).abs()).fold(0.0f64, f64::max);
    assert!(worst <= 1e-10, "switched branch on u = λ: worst {worst:e}");
}
