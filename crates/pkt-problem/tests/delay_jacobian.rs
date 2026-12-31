//! The Jacobian of a problem whose model has `delay()` (G-11): by the tangent model, one run per estimated
//! parameter, against central differences of the residuals (an invented delay equation `dA/dt = -k A(t - tau)` with
//! the delay estimated, log10 scales, an estimated noise with scale rows).
use pkt_problem::problem::Problem;
use pkt_sim::solver::SimOptions;

fn doc() -> String {
    let meas: Vec<String> = (1..=10)
        .flat_map(|t| {
            let t = f64::from(t) * 0.5;
            let a = (-0.5 * t).exp() * (1.0 + 0.1 * (2.0 * t).cos());
            [
                format!(r#"{{"observable":"o1","time":{t},"value":{}}}"#, 2.0 * a + 0.3),
                format!(r#"{{"observable":"o2","time":{t},"value":{}}}"#, 0.7 * a + 0.05),
            ]
        })
        .collect();
    let par = |id: &str, scale: &str, lo: f64, hi: f64| {
        format!(r#"{{"id":"{id}","scale":"{scale}","lower":{lo},"upper":{hi},"nominal":0.0,"estimate":true,"prior":null,"init_prior":null}}"#)
    };
    format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"d","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k","value":1.0}},{{"id":"tau","value":0.7}},{{"id":"s","value":1.0}},{{"id":"sigma","value":1.0}},{{"id":"c","value":1.0}}],
  "discrete":[],"states":[{{"id":"A","initial":1.0}}],"assignments":[],"initial_assignments":[],"reactions":[],
  "rate_rules":[{{"target":"A","math":["neg",["*","k",["delay","A","tau"]]]}}],"events":[],
  "observables":[{{"id":"o1","math":["*","s","A"],"transformation":"lin","noise":"sigma","distribution":"normal"}},
    {{"id":"o2","math":["+",["*","c","A"],0.2],"transformation":"log","noise":0.05,"distribution":"normal"}}],"breakpoints":[]}},
"measurements":[{}],
"parameters":[{},{},{},{},{}]}}"#,
        meas.join(","),
        par("k", "log10", 0.001, 100.0),
        par("tau", "log10", 0.01, 10.0),
        par("s", "log10", 0.001, 100.0),
        par("sigma", "log10", 0.0001, 10.0),
        par("c", "log10", 0.001, 100.0)
    )
}

#[test]
fn delay_jacobian_matches_differences() {
    let p = Problem::from_json(&doc()).unwrap();
    let o = SimOptions { rtol: 1e-11, atol: 1e-13, method: pkt_sim::rk::Method::KenCarp5, delay_history_control: true, ..SimOptions::default() };
    let x = [-0.3, -0.15, 0.3, -0.5, -0.1];
    let (e, j) = p.jacobian_auto(&x, &o).unwrap();
    let e0 = p.evaluate(&x, &o).unwrap();
    assert_eq!(e.residuals, e0.residuals, "the values are the plain run's");
    let n = x.len();
    let m = e.residuals.len();
    let h = 1e-5;
    let mut err = 0.0f64;
    let mut scale = 0.0f64;
    for k in 0..n {
        let mut xp = x;
        let mut xm = x;
        xp[k] += h;
        xm[k] -= h;
        let (rp, rm) = (p.evaluate(&xp, &o).unwrap().residuals, p.evaluate(&xm, &o).unwrap().residuals);
        for i in 0..m {
            let fd = (rp[i] - rm[i]) / (2.0 * h);
            scale = scale.max(fd.abs());
            err = err.max((j[i * n + k] - fd).abs());
        }
    }
    eprintln!("|J - fd| {err:.2e} (max {scale:.2e})");
    assert!(err <= 1e-6 * scale, "{err}");
}

#[test]
fn delay_adjoint_gradient_is_jtr() {
    let p = Problem::from_json(&doc()).unwrap();
    let o = SimOptions { rtol: 1e-11, atol: 1e-13, method: pkt_sim::rk::Method::KenCarp5, delay_history_control: true, ..SimOptions::default() };
    let x = [-0.3, -0.15, 0.3, -0.5, -0.1];
    let (e, j) = p.jacobian_auto(&x, &o).unwrap();
    let n = x.len();
    let jtr: Vec<f64> = (0..n).map(|k| e.residuals.iter().enumerate().map(|(i, r)| j[i * n + k] * r).sum()).collect();
    let (ea, g) = p.gradient_adjoint(&x, &o, pkt_sim::adjoint::Adjoint::Interpolated).unwrap();
    assert!((ea.cost() - e.cost()).abs() <= 1e-12 * e.cost());
    let scale = jtr.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    let err = g.iter().zip(&jtr).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    eprintln!("|g - Jtr| {err:.2e} (max {scale:.2e})");
    assert!(err <= 1e-6 * scale, "{g:?} vs {jtr:?}");
}
