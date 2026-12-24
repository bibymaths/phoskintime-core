//! Bands (`pkt_fit::bands`): the normal quantile, `percentile_band` and `delta_band` against PhosKinTime's own
//! functions and SciPy on invented inputs (the numbers below were computed with the reference environment's
//! `phoskintime.networkmodel.sim.bands` and `scipy.stats.norm.ppf`); Laplace draws on a problem whose posterior is
//! known exactly (correlated normal priors on the scaled values, no data: the covariance is D R D), their mean and
//! covariance, determinism, an undetermined parameter, bounds; and draws through `Compiled::scan` to a band.
use pkt_fit::bands::{delta_band, laplace_draws, normal_quantile, percentile_band, scan_samples, z_for, LEVEL};
use pkt_fit::laplace::{laplace, DEFAULT_RANK_TOLERANCE};
use pkt_problem::problem::Problem;
use pkt_sim::scan::ScanOptions;
use pkt_sim::solver::SimOptions;
use serde_json::{json, Value};

#[test]
fn normal_quantile_against_scipy() {
    let want = [
        (0.5, 0.0),
        (0.95, 1.6448536269514722),
        (0.975, 1.959963984540054),
        (0.999, 3.090232306167813),
        (1e-10, -6.361340902404056),
        (0.3, -0.5244005127080409),
        (0.02425, -1.972961051311885),
        (0.97575, 1.972961051311885),
        (0.999999999999, 7.0344869100478356),
    ];
    for (p, z) in want {
        let got = normal_quantile(p);
        assert!((got - z).abs() <= 2e-15 * z.abs().max(1.0), "{p}: {got} vs {z}");
    }
    assert!((z_for(0.9).unwrap() - 1.6448536269514722).abs() < 1e-15);
    // a level next to 1 stays finite ((1 + level) / 2 rounds to 1)
    let z = z_for(0.9999999999999999).unwrap();
    assert!(z.is_finite() && z > 8.0, "{z}");
    assert!(z_for(1.0).is_err() && z_for(0.0).is_err());
}

fn close(a: &[f64], b: &[Option<f64>], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        match y {
            None => assert!(x.is_nan(), "{x} vs NaN"),
            Some(y) => assert!((x - y).abs() <= tol * y.abs().max(1.0), "{x} vs {y}"),
        }
    }
}

#[test]
fn percentile_and_delta_bands_against_phoskintime() {
    let n = f64::NAN;
    let curves = vec![
        vec![1.0, 2.0, n, 0.5],
        vec![1.5, 2.5, 3.0, f64::INFINITY],
        vec![0.7, 1.9, n, 0.6],
        vec![1.1, 2.2, n, 0.55],
        vec![0.9, 3.1, n, -0.2],
    ];
    let (lo, mid, hi) = percentile_band(&curves, 0.8).unwrap();
    close(&lo, &[Some(0.78), Some(1.94), None, Some(0.009999999999999926)], 1e-14);
    close(&mid, &[Some(1.0), Some(2.2), None, Some(0.525)], 1e-14);
    close(&hi, &[Some(1.34), Some(2.8600000000000003), None, Some(0.585)], 1e-14);
    assert!(percentile_band(&curves[..1], 0.8).is_err());
    let y = [1.0, 0.5, -0.3, 2.0, n];
    let jac = vec![vec![0.2, -0.1, 0.05], vec![0.0, 0.3, 0.1], vec![0.1, 0.1, 0.1], vec![n, 0.0, 0.0], vec![0.1, 0.0, 0.0]];
    let cov = [0.04, 0.01, 0.0, 0.01, 0.09, -0.02, 0.0, -0.02, 0.16];
    let (lo, _, hi) = delta_band(&y, &jac, &cov, 0.9, true).unwrap();
    close(&lo, &[Some(0.9180815098777397), Some(0.3691902432824127), Some(-0.3854691015868168), None, None], 1e-14);
    close(&hi, &[Some(1.0892279054102387), Some(0.6771576566522699), Some(-0.21453089841318318), None, None], 1e-14);
    let (lo, _, hi) = delta_band(&y, &jac, &cov, 0.9, false).unwrap();
    close(&lo, &[Some(0.9145308984131832), Some(0.3483519886058146), Some(-0.3854691015868168), None, None], 1e-14);
    close(&hi, &[Some(1.0854691015868168), Some(0.6516480113941854), Some(-0.21453089841318318), None, None], 1e-14);
    assert!(delta_band(&y, &jac, &cov[..4], 0.9, true).is_err());
}

/// a, b, c on the ln scale with parameterScaleNormal priors (sd 0.3, 0.5, 0.2) correlated (a, b: 0.6; b, c: −0.4)
/// and d (lin) with no prior; one inert observable (no measurements of it: no data)
fn prior_only(with_d: bool) -> Problem {
    let mut consts = vec![json!({"id":"a","value":1.0}), json!({"id":"b","value":1.0}), json!({"id":"c","value":1.0})];
    consts.push(json!({"id":"d","value":1.0}));
    let model = json!({"format":"phoskintime-core-model/1","id":"po","source":{"sbml_sha256":"0"},
        "constants":consts,"discrete":[],"states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*",["*","a",["*","b",["*","c","d"]]],"X"],"stoichiometry":[["X",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"oX","math":"X","transformation":"lin","noise":1.0,"distribution":"normal"}],
        "breakpoints":[]});
    let par = |id: &str, sd: f64| json!({"id":id,"scale":"log","lower":1e-6,"upper":1e6,"nominal":1.0,"estimate":true,
        "prior":{"type":"parameterScaleNormal","parameters":[0.1, sd]},"init_prior":null});
    let mut params: Vec<Value> = vec![par("a", 0.3), par("b", 0.5), par("c", 0.2)];
    if with_d {
        params.push(json!({"id":"d","scale":"lin","lower":0.0,"upper":10.0,"nominal":1.0,"estimate":true,"prior":null,"init_prior":null}));
    }
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,"parameters":params,
        "measurements":[],"t0":0.0,"prior_correlation":[["a","b",0.6],["b","c",-0.4]]});
    Problem::from_json(&p.to_string()).unwrap()
}

fn sim() -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: pkt_sim::rk::Method::KenCarp5, ..Default::default() }
}

#[test]
fn laplace_draws_have_the_posterior_mean_and_covariance() {
    let p = prior_only(false);
    let x = vec![0.1, 0.1, 0.1]; // the MAP: the priors' means
    let l = laplace(&p, &x, &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let sd = [0.3, 0.5, 0.2];
    let rho = [[1.0, 0.6, 0.0], [0.6, 1.0, -0.4], [0.0, -0.4, 1.0]];
    // F F' = C = D R D
    let r = l.rank;
    for a in 0..3 {
        for b in 0..3 {
            let ff: f64 = (0..r).map(|j| l.factor[a * r + j] * l.factor[b * r + j]).sum();
            let want = sd[a] * sd[b] * rho[a][b];
            assert!((ff - want).abs() < 1e-12 && (l.covariance[a * 3 + b] - want).abs() < 1e-12, "{a} {b}: {ff} {want}");
        }
    }
    let n = 40_000;
    let d = laplace_draws(&l, n, 7, None).unwrap();
    assert_eq!((d.x.len(), d.tried), (n, n));
    assert_eq!(d.x[..5], laplace_draws(&l, 5, 7, None).unwrap().x[..]);
    assert_ne!(d.x[0], laplace_draws(&l, 1, 8, None).unwrap().x[0]);
    let mean: Vec<f64> = (0..3).map(|a| d.x.iter().map(|v| v[a]).sum::<f64>() / n as f64).collect();
    let mut worst = 0.0f64;
    for a in 0..3 {
        // the sample mean within 5 standard errors
        assert!((mean[a] - 0.1).abs() < 5.0 * sd[a] / (n as f64).sqrt(), "mean {a}: {}", mean[a]);
        for b in 0..3 {
            let c: f64 = d.x.iter().map(|v| (v[a] - mean[a]) * (v[b] - mean[b])).sum::<f64>() / (n - 1) as f64;
            // standard error of a sample covariance: sqrt((C_aa C_bb + C_ab²) / n)
            let want = sd[a] * sd[b] * rho[a][b];
            let se = ((sd[a] * sd[a] * sd[b] * sd[b] + want * want) / n as f64).sqrt();
            worst = worst.max((c - want).abs() / se);
        }
    }
    eprintln!("draws: sample covariance within {worst:.1} standard errors");
    assert!(worst < 5.0);
    // bounds: a narrow box keeps only the draws inside it
    let lo = [0.0, -0.2, 0.0];
    let hi = [0.3, 0.5, 0.25];
    let db = laplace_draws(&l, 200, 3, Some((&lo, &hi))).unwrap();
    assert!(db.tried > 200 && db.x.iter().all(|v| (0..3).all(|a| v[a] >= lo[a] && v[a] <= hi[a])));
    assert!(laplace_draws(&l, 10, 3, Some((&[5.0; 3], &[6.0; 3]))).is_err());
}

#[test]
fn an_undetermined_parameter_is_reported_and_not_moved() {
    // d reaches only an observable without data and has no prior
    let p = prior_only(true);
    let x = vec![0.1, 0.1, 0.1, 1.0];
    let l = laplace(&p, &x, &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let d = laplace_draws(&l, 50, 1, None).unwrap();
    assert_eq!(d.undetermined, vec![3]);
    assert!(d.x.iter().all(|v| (v[3] - 1.0).abs() < 1e-12));
    let mut neg = l.clone();
    neg.n_negative = 1;
    assert!(laplace_draws(&neg, 5, 1, None).is_err());
}

#[test]
fn draws_through_a_scan_to_a_band() {
    // X' = −a b c X: a band of X(t) from the draws; its median follows the curve at the MAP
    let p = prior_only(false);
    let x = vec![0.1, 0.1, 0.1];
    let l = laplace(&p, &x, &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let d = laplace_draws(&l, 400, 11, None).unwrap();
    let ss = scan_samples(&p, &d.x).unwrap();
    let (base, which, samples) = (ss.base, ss.which, ss.samples);
    let times = [0.0, 0.5, 1.0, 2.0];
    let xr = p.compiled.reg_of("X").unwrap();
    let o = ScanOptions { sim: SimOptions { t0: ss.t0, ..sim() }, threads: 2, ..ScanOptions::default() };
    let r = p.compiled.scan::<4>(Some(&base), &which, &samples, &[], &times, &[xr], &o).unwrap();
    let curves: Vec<Vec<f64>> = r.trajectories.unwrap().iter().map(|t| t.iter().map(|v| v[0]).collect()).collect();
    let (lo, mid, hi) = percentile_band(&curves, LEVEL).unwrap();
    // L = ln(a b c) ~ N(0.3, s²), s² = Σ C (the sum of the covariance's entries), and X(t) = exp(−e^L t) falls in
    // L: the band's quantiles are those of L mapped through X; compared in L, each within 4 standard errors of a
    // sample quantile, sqrt(q (1 − q)) / (φ(z_q) sqrt(n)) s
    let s: f64 = l.covariance.iter().sum::<f64>().sqrt();
    let n = 400.0f64;
    for (i, &t) in times.iter().enumerate().skip(1) {
        for (band, q) in [(&hi, 0.05), (&mid, 0.5), (&lo, 0.95)] {
            let lq = (-band[i].ln() / t).ln();
            let z = normal_quantile(q);
            let want = 0.3 + s * z;
            let phi = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
            let se = (q * (1.0 - q)).sqrt() / (phi * n.sqrt()) * s;
            assert!((lq - want).abs() < 4.0 * se, "t {t} q {q}: L {lq} vs {want} (se {se})");
        }
        assert!(lo[i] <= mid[i] && mid[i] <= hi[i]);
    }
    assert!(hi[3] > lo[3] * 1.5);
}

#[test]
fn posterior_json_as_sbmlsim_writes_it() {
    use pkt_fit::bands::{contraction, posterior_json};
    let p = prior_only(false);
    let x = vec![0.1, 0.1, 0.1];
    let l = laplace(&p, &x, &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let j = posterior_json(&p, &l, "po", "map").unwrap();
    assert_eq!(j["pids"], json!(["a", "b", "c"]));
    assert_eq!(j["scales"], json!(["LOG", "LOG", "LOG"]));
    assert_eq!(j["objective"], "posterior");
    assert!((j["values"][0].as_f64().unwrap() - 0.1f64.exp()).abs() < 1e-15);
    assert!((j["lower_bounds"][0].as_f64().unwrap() - 1e-6).abs() < 1e-18);
    assert!((j["covariance"][0][1].as_f64().unwrap() - 0.3 * 0.5 * 0.6).abs() < 1e-12);
    assert_eq!(j["problems"], json!([]));
    // no data: the posterior is the prior, nothing contracts
    for c in contraction(&p, &l) {
        assert!(c.unwrap().abs() < 1e-12);
    }
    if let Ok(dir) = std::env::var("PKT_POSTERIOR_OUT") {
        std::fs::write(format!("{dir}/posterior.json"), serde_json::to_string_pretty(&j).unwrap()).unwrap();
    }
    // an undetermined parameter is refused by name, as sbmlsim does
    let p4 = prior_only(true);
    let l4 = laplace(&p4, &[0.1, 0.1, 0.1, 1.0], &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let e = posterior_json(&p4, &l4, "po", "map").unwrap_err();
    assert!(format!("{e}").contains("determine a direction of d"), "{e}");
    assert_eq!(contraction(&p4, &l4)[3], None);
}

/// k (lin, bounds [0, 2], normal prior on the value 0.5 ± 0.2) and the start x0 = 1 (fixed) of X' = −k X, data X(t)
/// at t0 = −1 .. 2 (t0 = −1)
fn decay(k_hat: f64) -> Problem {
    let model = json!({"format":"phoskintime-core-model/1","id":"dc","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.5},{"id":"x0","value":1.0}],"discrete":[],
        "states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[{"target":"X","math":"x0"}],
        "reactions":[{"id":"r","rate":["*","k","X"],"stoichiometry":[["X",-1]]}],"rate_rules":[],"events":[],
        "observables":[{"id":"oX","math":"X","transformation":"lin","noise":0.05,"distribution":"normal"}],
        "breakpoints":[]});
    let meas: Vec<Value> = [-0.5, 0.0, 0.5, 1.0, 2.0]
        .iter()
        .map(|&t: &f64| json!({"observable":"oX","time":t,"value":(-k_hat * (t + 1.0)).exp()}))
        .collect();
    let p = json!({"format":"phoskintime-core-problem/1","source":{},"model":model,
        "parameters":[{"id":"k","scale":"lin","lower":0.0,"upper":2.0,"nominal":0.5,"estimate":true,
                       "prior":{"type":"normal","parameters":[0.5, 0.2]},"init_prior":null},
                      {"id":"x0","scale":"lin","lower":0.0,"upper":5.0,"nominal":1.0,"estimate":false,"prior":null,"init_prior":null}],
        "measurements":meas,"t0":-1.0});
    Problem::from_json(&p.to_string()).unwrap()
}

#[test]
fn contraction_export_on_a_linear_scale_and_scan_inputs() {
    use pkt_fit::bands::{contraction, posterior_json};
    let p = decay(0.5);
    let l = laplace(&p, &[0.5], &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    // posterior variance 1 / (F + 1 / 0.2²) with F = Σ (dX/dk)² / σ² = Σ ((t + 1) e^{−k(t + 1)})² / 0.05²
    let f: f64 = [-0.5f64, 0.0, 0.5, 1.0, 2.0].iter().map(|&t| ((t + 1.0) * (-0.5 * (t + 1.0)).exp() / 0.05).powi(2)).sum();
    let var = 1.0 / (f + 25.0);
    assert!((l.covariance[0] - var).abs() < 1e-6 * var, "{} vs {var}", l.covariance[0]);
    let c = contraction(&p, &l)[0].unwrap();
    assert!((c - (1.0 - var / 0.04)).abs() < 1e-6 && c > 0.9, "{c}");
    let j = posterior_json(&p, &l, "dc", "map").unwrap();
    assert_eq!((j["scales"].clone(), j["objective"].clone(), j["n"].clone()), (json!(["LINEAR"]), json!("posterior"), json!(5)));
    assert_eq!(j["targets"], json!(["k"]));
    assert_eq!(j["problems"], json!([]));
    // at a bound, and with an interval past a bound
    let at = laplace(&decay(0.0), &[0.0], &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let ja = posterior_json(&decay(0.0), &at, "dc", "map").unwrap();
    assert!(ja["problems"][0].as_str().unwrap().contains("is at a bound"), "{}", ja["problems"]);
    let near = laplace(&decay(0.01), &[0.01], &sim(), DEFAULT_RANK_TOLERANCE).unwrap();
    let jn = posterior_json(&decay(0.01), &near, "dc", "map").unwrap();
    assert!(jn["problems"][0].as_str().unwrap().contains("reaches past a bound"), "{}", jn["problems"]);
    // scan inputs: the fixed start at its nominal value in the base, the problem's t0; the scan from them gives
    // the problem's own curve
    let ss = scan_samples(&p, &[vec![0.7]]).unwrap();
    assert_eq!(ss.t0, -1.0);
    assert_eq!(ss.which, vec![p.compiled.const_ids.iter().position(|c| c == "k").unwrap()]);
    assert_eq!(ss.samples, vec![vec![0.7]]);
    let xr = p.compiled.reg_of("X").unwrap();
    let o = ScanOptions { sim: SimOptions { t0: ss.t0, ..sim() }, threads: 1, ..ScanOptions::default() };
    let r = p.compiled.scan::<4>(Some(&ss.base), &ss.which, &ss.samples, &[], &[0.0, 1.0], &[xr], &o).unwrap();
    let tr = &r.trajectories.unwrap()[0];
    for (i, t) in [0.0f64, 1.0].iter().enumerate() {
        assert!((tr[i][0] - (-0.7 * (t + 1.0)).exp()).abs() < 1e-8, "{t}: {}", tr[i][0]);
    }
    assert!(laplace_draws(&l, 3, 1, Some((&[f64::NAN], &[1.0]))).is_err());
    // empty curves
    assert_eq!(delta_band(&[], &[], &[1.0], 0.9, true).unwrap().0.len(), 0);
}
