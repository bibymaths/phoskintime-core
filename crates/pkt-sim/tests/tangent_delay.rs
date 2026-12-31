//! The tangent model through `delay()` (G-11, forward mode): for invented delay equations the tangent states
//! equal central differences of the simulated states along a direction in the constants, including the delay
//! itself (whose term reads the state's rate at the delayed time).
use pkt_model::tangent::tangent_model;
use pkt_model::Model;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn doc(rate: &str, extra_states: &str, extra_rules: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"d","source":{{"sbml_sha256":"0"}},
    "constants":[{{"id":"k","value":0.9}},{{"id":"tau","value":0.7}},{{"id":"c","value":0.4}}],"discrete":[],
    "states":[{{"id":"X","initial":1.0}}{extra_states}],"assignments":[{{"target":"lag","math":["delay","X","tau"]}}],
    "initial_assignments":[],"reactions":[],
    "rate_rules":[{{"target":"X","math":{rate}}}{extra_rules}],"events":[],"observables":[],"breakpoints":[]}}"#
    )
}

fn check(text: &str, names: &[&str]) {
    let model = Model::from_json(text).unwrap();
    let c = Compiled::new(&model).unwrap();
    let ct = Compiled::new(&tangent_model(&model, "tan__").unwrap()).unwrap();
    let p = [0.9, 0.7, 0.4];
    let v = [0.5, -0.8, 0.3];
    let times = [0.0, 0.5, 1.0, 1.6, 2.5, 4.0];
    let o = SimOptions { method: Method::KenCarp5, rtol: 1e-11, atol: 1e-13, delay_history_control: true, ..Default::default() };
    let sel: Vec<u32> = names.iter().map(|n| c.reg_of(n).unwrap()).collect();
    let tsel: Vec<u32> = names.iter().map(|n| ct.reg_of(&format!("tan__{n}")).unwrap()).collect();
    let mut pt: Vec<[f64; 1]> = p.iter().map(|&x| [x]).collect();
    pt.extend(v.iter().map(|&x| [x]));
    pt.push([0.0]); // tan__t0: the run's t0
    let tan = ct.simulate::<1>(Some(&pt), &times, &tsel, &o).unwrap();
    let h = 1e-5;
    let run = |s: f64| {
        let q: Vec<[f64; 1]> = p.iter().zip(&v).map(|(a, b)| [a + s * b]).collect();
        c.simulate::<1>(Some(&q), &times, &sel, &o).unwrap()
    };
    let (a, b) = (run(h), run(-h));
    let mut err = 0.0f64;
    let mut scale = 0.0f64;
    for t in 0..times.len() {
        for j in 0..names.len() {
            let fd = (a.values[t][j][0] - b.values[t][j][0]) / (2.0 * h);
            scale = scale.max(fd.abs());
            err = err.max((tan.values[t][j][0] - fd).abs());
        }
    }
    eprintln!("{names:?}: |tangent - fd| {err:.2e} (scale {scale:.2e})");
    assert!(err < 1e-6 * scale.max(1.0), "{err}");
}

#[test]
fn delay_tangent_matches_differences() {
    // dX/dt = -k X(t - tau)
    check(&doc(r#"["neg",["*","k",["delay","X","tau"]]]"#, "", ""), &["X", "lag"]);
    // a second state driven by X's delayed value through an assignment, and a delay of c + tau
    check(
        &doc(
            r#"["-",["*",0.5,["delay","Y",["+","c","tau"]]],["*","k","lag"]]"#,
            r#",{"id":"Y","initial":0.2}"#,
            r#",{"target":"Y","math":["-","lag",["*","c","Y"]]}"#,
        ),
        &["X", "Y", "lag"],
    );
}
