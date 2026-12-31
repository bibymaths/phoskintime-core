//! `Problem::hessian_vector` (G-10) against central differences of `Jᵀ r` along v, on the invented problem of
//! `tests/gradient_adjoint.rs` (log10 scales, a log transformation, an estimated noise with scale rows, a normal
//! prior on s).
use pkt_problem::problem::Problem;
use pkt_sim::solver::SimOptions;

fn doc(extra_use: bool, prior_on_s: bool, log_offset: bool) -> String {
    let meas: Vec<String> = (1..=8)
        .flat_map(|t| {
            let t = f64::from(t) * 0.5;
            let a = (-0.6 * t).exp();
            [
                format!(r#"{{"observable":"o1","time":{t},"value":{}}}"#, 2.0 * a + 0.3 + 0.02 * (5.0 * t).sin()),
                format!(r#"{{"observable":"o2","time":{t},"value":{}}}"#, 0.7 * a * (1.0 + 0.03 * (3.0 * t).cos())),
            ]
        })
        .collect();
    let rate = if extra_use { r#"["*","k","A","s"]"# } else { r#"["*","k","A"]"# };
    let o2 = if log_offset { r#"["+",["*","c","A"],"b"]"# } else { r#"["*","c","A"]"# };
    let prior = if prior_on_s { r#"{"type":"normal","parameters":[1.0,1.0]}"# } else { "null" };
    let par = |id: &str, scale: &str, lo: f64, hi: f64, nom: f64, prior: &str| {
        format!(r#"{{"id":"{id}","scale":"{scale}","lower":{lo},"upper":{hi},"nominal":{nom},"estimate":true,"prior":{prior},"init_prior":null}}"#)
    };
    format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"h","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k","value":1.0}},{{"id":"s","value":1.0}},{{"id":"b","value":0.0}},{{"id":"sigma","value":1.0}},{{"id":"c","value":1.0}}],
  "discrete":[],"states":[{{"id":"A","initial":1.0}}],"assignments":[],"initial_assignments":[],
  "reactions":[{{"id":"r","rate":{rate},"stoichiometry":[["A",-1]]}}],"rate_rules":[],"events":[],
  "observables":[{{"id":"o1","math":["+",["*","s","A"],"b"],"transformation":"lin","noise":"sigma","distribution":"normal"}},
    {{"id":"o2","math":{o2},"transformation":"log","noise":0.05,"distribution":"normal"}}],"breakpoints":[]}},
"measurements":[{}],
"parameters":[{},{},{},{},{}]}}"#,
        meas.join(","),
        par("k", "log10", 0.001, 100.0, 0.0, "null"),
        par("s", "log10", 0.001, 100.0, 0.0, prior),
        par("b", "lin", -5.0, 5.0, 0.0, "null"),
        par("sigma", "log10", 0.0001, 10.0, 0.0, "null"),
        par("c", "log10", 0.001, 100.0, 0.0, "null")
    )
}

fn jtr(p: &Problem, x: &[f64], o: &SimOptions) -> Vec<f64> {
    let (e, j) = p.jacobian_auto(x, o).unwrap();
    let n = x.len();
    (0..n).map(|k| e.residuals.iter().enumerate().map(|(i, r)| j[i * n + k] * r).sum()).collect()
}

#[test]
fn hessian_vector_matches_differences_of_the_gradient() {
    for (extra, log_offset) in [(false, false), (true, true)] {
        let p = Problem::from_json(&doc(extra, true, log_offset)).unwrap();
        let o = SimOptions { rtol: 1e-12, atol: 1e-14, method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() };
        let x = [-0.2, 0.25, 0.3, -1.5, -0.1];
        let v = [0.4, -0.3, 0.8, 0.5, -0.6];
        let t = p.tangent().unwrap();
        let (e, g, hv) = p.hessian_vector(&t, &x, &v, &o).unwrap();
        let g0 = jtr(&p, &x, &o);
        let gs = g0.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let eg = g.iter().zip(&g0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        // (the tangent states are under error control as well: other steps, not the same bits)
        let c0 = p.evaluate(&x, &o).unwrap().cost();
        assert!((e.cost() - c0).abs() <= 1e-9 * c0, "{} vs {c0}", e.cost());
        let h = 1e-4;
        let xp: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a + h * b).collect();
        let xm: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - h * b).collect();
        let (gp, gm) = (jtr(&p, &xp, &o), jtr(&p, &xm, &o));
        let fd: Vec<f64> = gp.iter().zip(&gm).map(|(a, b)| (a - b) / (2.0 * h)).collect();
        let hs = fd.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let eh = hv.iter().zip(&fd).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        eprintln!("extra {extra} log_offset {log_offset}: |g - Jtr|/max {:.2e}, |Hv - fd|/max {:.2e} (max {hs:.2e})", eg / gs, eh / hs);
        assert!(eg <= 1e-9 * gs, "{g:?} vs {g0:?}");
        assert!(eh <= 1e-6 * hs, "{hv:?} vs {fd:?}");
    }
}

#[test]
fn second_order_adjoint_equals_the_forward_product() {
    use pkt_sim::adjoint::{Adjoint, Checkpoint};
    for (extra, log_offset) in [(false, false), (true, true)] {
        let p = Problem::from_json(&doc(extra, true, log_offset)).unwrap();
        let o = SimOptions { rtol: 1e-12, atol: 1e-14, method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() };
        let x = [-0.2, 0.25, 0.3, -1.5, -0.1];
        let v = [0.4, -0.3, 0.8, 0.5, -0.6];
        let t = p.tangent().unwrap();
        let (_, g0, h0) = p.hessian_vector(&t, &x, &v, &o).unwrap();
        let hs = h0.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        let gs = g0.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        for m in [Adjoint::Discrete(Checkpoint::All), Adjoint::Discrete(Checkpoint::Bisection), Adjoint::Interpolated] {
            let (_, g, h) = p.hessian_vector_adjoint(&t, &x, &v, &o, m).unwrap();
            let eh = h.iter().zip(&h0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / hs;
            let eg = g.iter().zip(&g0).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) / gs;
            eprintln!("{m:?}: |Hv - forward|/max {eh:.2e}, |g - forward|/max {eg:.2e}");
            assert!(eh < 1e-6 && eg < 1e-6, "{m:?}: {h:?} vs {h0:?}");
        }
    }
}
