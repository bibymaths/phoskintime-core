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
    let r1 = c.simulate::<1>(Some(&[[0.5]]), &times, &sel, &o).unwrap();
    for i in 0..times.len() {
        assert!((r1.values[i][0][0] - r.values[i][0][0]).abs() < 1e-9);
    }
}
