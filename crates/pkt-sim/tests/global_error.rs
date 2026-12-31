//! Global error estimate and control (`Compiled::simulate_global`) on an invented model with a closed form.
use pkt_sim::grad::global_error::GlobalError;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

/// x' = -y + x (1 - r^2), y' = x + y (1 - r^2) (r^2 = x^2 + y^2): r(t) = 1 / sqrt(1 + (1/r0^2 - 1) e^{-2t}).
fn cycle() -> Compiled {
    let r2 = r#"["+",["*","x","x"],["*","y","y"]]"#;
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},"constants":[],
        "discrete":[],"states":[{{"id":"x","initial":0.2}},{{"id":"y","initial":0.0}}],"assignments":[],
        "initial_assignments":[],"reactions":[],
        "rate_rules":[{{"target":"x","math":["+",["neg","y"],["*","x",["-",1,{r2}]]]}},
                      {{"target":"y","math":["+","x",["*","y",["-",1,{r2}]]]}}],
        "events":[],"observables":[],"breakpoints":[]}}"#
    );
    Compiled::from_json(&m).unwrap()
}

fn exact(t: f64) -> (f64, f64) {
    let r0: f64 = 0.2;
    let r = 1.0 / (1.0 + (1.0 / (r0 * r0) - 1.0) * (-2.0 * t).exp()).sqrt();
    (r * t.cos(), r * t.sin())
}

#[test]
fn estimate_tracks_the_true_error_and_control_meets_the_target() {
    let c = cycle();
    let sel = [c.reg_of("x").unwrap(), c.reg_of("y").unwrap()];
    let times: Vec<f64> = (0..=40).map(|i| i as f64 * 0.5).collect();
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5, Method::Rodas5P] {
        // loose start: the first pass misses the target, the control tightens until it is met
        let o = SimOptions { method: m, rtol: 1e-5, atol: 1e-7, ..Default::default() };
        let ge = GlobalError { rel: 1e-8, abs: 1e-12, ..Default::default() };
        let g = c.simulate_global::<1>(None, &[], None, &times, &sel, &o, &ge).unwrap();
        assert!(g.met, "{m:?}: {:?}", g.passes);
        assert!(g.passes.len() >= 2, "{m:?}: the loose start met the target: {:?}", g.passes);
        let mut true_worst = 0.0f64;
        let mut ratio_worst = 0.0f64;
        for (i, &t) in times.iter().enumerate() {
            let (ex, ey) = exact(t);
            for (k, e) in [ex, ey].into_iter().enumerate() {
                let err = (g.result.values[i][k][0] - e).abs();
                true_worst = true_worst.max(err);
                // the estimate is within a factor 3 of the true error where the error is above roundoff
                if err > 1e-12 {
                    ratio_worst = ratio_worst.max((g.estimate[i][k][0] / err).max(err / g.estimate[i][k][0]));
                }
            }
        }
        eprintln!("{m:?}: passes {:?}, true worst {true_worst:.3e}, estimate/true within x{ratio_worst:.2}", g.passes);
        assert!(true_worst <= 1e-8 + 1e-12, "{m:?}: true error {true_worst:e}");
        assert!(ratio_worst < 3.0, "{m:?}: estimate off by x{ratio_worst}");
    }
}

#[test]
fn one_pass_is_an_estimate_only() {
    let c = cycle();
    let sel = [c.reg_of("x").unwrap()];
    let times = [0.0, 1.0, 2.0];
    let o = SimOptions { method: Method::KenCarp5, ..Default::default() };
    let ge = GlobalError { max_passes: 1, ..Default::default() };
    let g = c.simulate_global::<1>(None, &[], None, &times, &sel, &o, &ge).unwrap();
    assert_eq!(g.passes.len(), 1);
    assert_eq!(g.passes[0].0, o.rtol);
    let plain = c.simulate::<1>(None, &times, &sel, &o).unwrap();
    assert_eq!(plain.values, g.result.values, "the first pass is the plain run");
    assert!(c.simulate_global::<1>(None, &[], None, &times, &sel, &o, &GlobalError { refine: 1.0, ..ge }).is_err());
}
