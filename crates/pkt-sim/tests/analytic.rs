//! Integrator against closed-form solutions (invented models).
use pkt_sim::solver::{Compiled, SimOptions};

fn model(states: &str, constants: &str, reactions: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},"constants":[{constants}],
        "discrete":[],"states":[{states}],"assignments":[],"initial_assignments":[],"reactions":[{reactions}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}}"#
    )
}

#[test]
fn decay_and_cycle() {
    // A -> B (k1), B -> A (k2): linear 2-state block; A(t) closed form
    let m = model(
        r#"{"id":"A","initial":1.0},{"id":"B","initial":0.0}"#,
        r#"{"id":"k1","value":2.0},{"id":"k2","value":0.5}"#,
        r#"{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
           {"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1],["A",1]]}"#,
    );
    let c = Compiled::from_json(&m).unwrap();
    assert_eq!(c.structure_summary(), (1, 2, 0));
    let times: Vec<f64> = (0..=10).map(|i| i as f64 * 0.5).collect();
    let sel = [c.reg_of("A").unwrap()];
    let o = SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() };
    let r = c.simulate::<4>(None, &times, &sel, &o).unwrap();
    for (i, &t) in times.iter().enumerate() {
        let exact = (0.5 + 2.0 * (-2.5f64 * t).exp()) / 2.5;
        let got = r.values[i][0][0];
        assert!((got - exact).abs() < 1e-8, "t={t}: {got} vs {exact}");
        assert_eq!(r.values[i][0], [got; 4]);
    }
}

#[test]
fn logistic_nonlinear_lanes() {
    // dX/dt = k X (1 - X): one nonlinear block, a different k per lane
    let m = model(
        r#"{"id":"X","initial":0.01}"#,
        r#"{"id":"k","value":1.0}"#,
        r#"{"id":"g","rate":["*","k","X",["-",1,"X"]],"stoichiometry":[["X",1]]}"#,
    );
    let c = Compiled::from_json(&m).unwrap();
    assert_eq!(c.structure_summary(), (1, 1, 1));
    let ks = [[0.5, 1.0, 3.0, 10.0]];
    let times = [0.0, 1.0, 2.0, 5.0, 20.0];
    let sel = [c.reg_of("X").unwrap()];
    let o = SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() };
    let r = c.simulate::<4>(Some(&ks), &times, &sel, &o).unwrap();
    for (i, &t) in times.iter().enumerate() {
        for l in 0..4 {
            let k = ks[0][l];
            let exact = 1.0 / (1.0 + 99.0 * (-k * t).exp());
            let got = r.values[i][0][l];
            assert!((got - exact).abs() < 1e-8, "k={k} t={t}: {got} vs {exact}");
        }
    }
    // a lane's result does not depend on the scalar/SIMD build: W=1 gives the same lane-0 result within 1e-9
    // (SDIRK4, named since the default became KenCarp5: with shared step control the 4-lane run takes the worst
    // lane's steps, and KenCarp5's two step sequences differ by more than 1e-9 here)
    let o = SimOptions { method: pkt_sim::rk::Method::Sdirk4, ..o };
    let r = c.simulate::<4>(Some(&ks), &times, &sel, &o).unwrap();
    let r1 = c.simulate::<1>(Some(&[[0.5]]), &times, &sel, &o).unwrap();
    for i in 0..times.len() {
        assert!((r1.values[i][0][0] - r.values[i][0][0]).abs() < 1e-9);
    }
}

/// Very tight tolerances (rtol 1e-13, atol 1e-16, as the G2 finite-difference reference uses) on one-state nonlinear
/// blocks with states just above 1: a Newton correction of ~1e-16 cannot change such a state (below half an ulp), so
/// the scaled correction stays at ~1.02e-3 against newton_tol 1e-3 and the step fails at every size, unless the test
/// is floored at 10 eps / rtol (`rk::newton_tol`). Without the floor KenCarp5 fails here ("too many steps"), KenCarp3,
/// Kvaerno4 and SDIRK4 take 10^4..4*10^4 Newton failures, KenCarp4 and Kvaerno5 are unaffected; with it none fails.
#[test]
fn implicit_methods_at_very_tight_tolerances() {
    use pkt_sim::rk::Method;
    let n = 12;
    let states: Vec<String> = (0..n).map(|i| format!(r#"{{"id":"X{i}","initial":1.0}}"#)).collect();
    let mut consts: Vec<String> = (0..n).map(|i| format!(r#"{{"id":"a{i}","value":{}}}"#, 0.3 + 0.17 * i as f64)).collect();
    consts.push(r#"{"id":"K","value":1.0000005}"#.into());
    let reactions: Vec<String> = (0..n)
        .map(|i| format!(r#"{{"id":"r{i}","rate":["*","a{i}",["*","X{i}",["-",1,["/","X{i}","K"]]]],"stoichiometry":[["X{i}",1]]}}"#))
        .collect();
    let c = Compiled::from_json(&model(&states.join(","), &consts.join(","), &reactions.join(","))).unwrap();
    let times = [0.01, 0.1, 1.0, 10.0];
    let sel: Vec<u32> = (0..n).map(|i| c.reg_of(&format!("X{i}")).unwrap()).collect();
    for meth in [Method::KenCarp5, Method::KenCarp4, Method::KenCarp3, Method::Kvaerno5, Method::Kvaerno4, Method::Sdirk4] {
        let o = SimOptions { rtol: 1e-13, atol: 1e-16, method: meth, ..Default::default() };
        let r = c.simulate::<1>(None, &times, &sel, &o).unwrap_or_else(|e| panic!("{}: {e:?}", meth.name()));
        let mut worst = 0.0f64;
        for (ti, &t) in times.iter().enumerate() {
            for i in 0..n {
                let (a, k) = (0.3 + 0.17 * i as f64, 1.0000005f64);
                let exact = k / (1.0 + (k - 1.0) * (-a * t).exp());
                worst = worst.max(((r.values[ti][i][0] - exact) / exact).abs());
            }
        }
        eprintln!("{}: worst rel {worst:.1e}", meth.name());
        assert_eq!(r.newton_failures, 0, "{}: Newton failures", meth.name());
        assert!(worst < 1e-11, "{}: {worst:e}", meth.name()); // global error, 100 x the local rtol
    }
}
