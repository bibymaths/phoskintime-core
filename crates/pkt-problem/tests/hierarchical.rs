//! Hierarchical optimisation (`Problem::hierarchy`, `Problem::evaluate_profiled`, G-07) on an invented problem:
//! A' = -k A, observed as `s A + b` (lin, noise σ estimated) and `c A` (log, fixed noise). The profiled point is the
//! evaluation at its x, and no change of an inner parameter there lowers the cost; refusals where the closed forms
//! are not exact.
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

#[test]
fn profiled_point_is_the_evaluation_and_a_minimum_over_the_inner_parameters() {
    let p = Problem::from_json(&doc(false, false, false)).unwrap();
    let h = p.hierarchy(&["s", "b", "sigma", "c"]).unwrap();
    let o = SimOptions { rtol: 1e-10, atol: 1e-12, ..SimOptions::default() };
    for k in [-0.4, -0.22, 0.1] {
        let x = [k, 0.0, 0.0, 0.0, 0.0];
        let (e, xs) = p.evaluate_profiled(&h, &x, &o).unwrap();
        assert_eq!(xs[0], k);
        let direct = p.evaluate(&xs, &o).unwrap();
        assert!((e.cost() - direct.cost()).abs() <= 1e-12 * direct.cost().abs(), "{} vs {}", e.cost(), direct.cost());
        for col in 1..5 {
            for d in [1e-4, -1e-4, 1e-2, -1e-2] {
                let mut y = xs.clone();
                y[col] += d;
                let c = p.evaluate(&y, &o).unwrap().cost();
                assert!(c >= direct.cost() - 1e-10 * direct.cost().abs(), "k {k}: column {col} {d}: {c} < {}", direct.cost());
            }
        }
    }
}

#[test]
fn refused_where_the_closed_forms_are_not_exact() {
    let msg = |d: String, ids: &[&str]| format!("{:?}", Problem::from_json(&d).unwrap().hierarchy(ids).unwrap_err());
    let m = msg(doc(true, false, false), &["s", "b"]);
    assert!(m.contains("occurs in the model"), "{m}");
    assert!(msg(doc(false, true, false), &["s", "b"]).contains("prior"));
    // a scaling under an offset that is not inner: g is not read alone, refused
    assert!(msg(doc(false, false, false), &["s"]).contains("no scaling"));
    assert!(msg(doc(false, false, true), &["b"]).contains("offset needs lin"));
    assert!(msg(doc(false, false, false), &["k"]).contains("no scaling"));
}
