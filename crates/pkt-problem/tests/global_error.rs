//! The global error of a problem's simulations (G-01, `Problem::evaluate_global`) on an invented problem with a
//! closed form: dA/dt = -k A, A(0) = 1, observable s A at ten times; the true error of each output is known.
use pkt_problem::problem::Problem;
use pkt_sim::grad::global_error::GlobalError;
use pkt_sim::solver::SimOptions;

const K: f64 = 1.3;
const S: f64 = 2.0;

fn doc() -> String {
    let meas: Vec<String> = (1..=10).map(|t| format!(r#"{{"observable":"o1","time":{},"value":1.0}}"#, f64::from(t) * 0.6)).collect();
    format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"g","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k","value":{K}}},{{"id":"s","value":{S}}}],
  "discrete":[],"states":[{{"id":"A","initial":1.0}}],"assignments":[],"initial_assignments":[],
  "reactions":[{{"id":"r","rate":["*","k","A"],"stoichiometry":[["A",-1]]}}],"rate_rules":[],"events":[],
  "observables":[{{"id":"o1","math":["*","s","A"],"transformation":"lin","noise":0.1,"distribution":"normal"}}],"breakpoints":[]}},
"measurements":[{}],
"parameters":[{{"id":"k","scale":"lin","lower":0.01,"upper":10.0,"nominal":{K},"estimate":true,"prior":null,"init_prior":null}}]}}"#,
        meas.join(",")
    )
}

fn true_error(p: &Problem, x: &[f64], o: &SimOptions) -> f64 {
    let sims = p.simulate_x(x, o).unwrap();
    // the run's output times: the measurement times, with t0 first when the run adds it
    let mut times: Vec<f64> = (1..=10).map(|t| f64::from(t) * 0.6).collect();
    if sims[0].values.len() == times.len() + 1 {
        times.insert(0, 0.0);
    }
    assert_eq!(sims[0].values.len(), times.len());
    let mut worst = 0.0f64;
    for (i, row) in sims[0].values.iter().enumerate() {
        worst = worst.max((row[0][0] - S * libm::exp(-K * times[i])).abs());
    }
    worst
}

#[test]
fn estimate_tracks_the_true_error() {
    let p = Problem::from_json(&doc()).unwrap();
    let x = [K];
    for m in [pkt_sim::rk::Method::Tsit5, pkt_sim::rk::Method::KenCarp5] {
        let o = SimOptions { rtol: 1e-5, atol: 1e-8, method: m, ..SimOptions::default() };
        let r = p.evaluate_global(&x, &o, &GlobalError { max_passes: 1, ..Default::default() }).unwrap();
        let est = r.estimate[0].iter().map(|row| row[0]).fold(0.0f64, f64::max);
        let truth = true_error(&p, &x, &o);
        assert!(truth > 0.0 && est / truth > 0.5 && est / truth < 2.0, "{m:?}: estimate {est:e}, true {truth:e}");
        assert_eq!(r.passes.len(), 1);
        assert_eq!(r.eval.residuals, p.evaluate(&x, &o).unwrap().residuals, "{m:?}: the evaluation at the tolerances");
    }
}

#[test]
fn control_meets_the_target() {
    let p = Problem::from_json(&doc()).unwrap();
    let x = [K];
    let o = SimOptions { rtol: 1e-4, atol: 1e-7, method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() };
    let ge = GlobalError { rel: 1e-8, abs: 1e-12, ..Default::default() };
    let r = p.evaluate_global(&x, &o, &ge).unwrap();
    assert!(r.met, "{:?}", r.passes);
    assert!(r.passes.len() > 1, "{:?}", r.passes);
    let &(rtol, atol, _) = r.passes.last().unwrap();
    let at = SimOptions { rtol, atol, ..o.clone() };
    assert_eq!(r.eval.residuals, p.evaluate(&x, &at).unwrap().residuals);
    let truth = true_error(&p, &x, &at);
    assert!(truth <= ge.rel * S + ge.abs, "true error {truth:e} above the target; passes {:?}", r.passes);
    assert!(GlobalError { refine: 1.0, ..ge } != ge);
    assert!(p.evaluate_global(&x, &o, &GlobalError { refine: 1.0, ..ge }).is_err());
}
