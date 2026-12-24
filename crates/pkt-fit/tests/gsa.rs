//! Global sensitivity analysis (`pkt_fit::gsa`) against sbmlsim-core (`sbmlsim_core.sensitivity`, SALib's
//! definitions in Rust) on invented inputs: `tests/fixtures/gsa_reference.json`, written by
//! `tools/gsa_reference.py`. The Sobol' sequence and the Saltelli design without scrambling bit for bit; the Sobol
//! indices and Morris effects of the same values with the same resamples to 1e-12; and properties of what cannot
//! match (scrambling and Morris designs from this crate's own random stream): net property, grid, one move per
//! step, determinism; the indices of the Ishigami function converge to their closed forms.
use pkt_fit::gsa::{morris_effects, morris_sample, saltelli, sobol_indices, sobol_sequence, Resamples};
use serde_json::Value;

fn reference() -> Value {
    serde_json::from_str(include_str!("fixtures/gsa_reference.json")).unwrap()
}

fn flat(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(flat).collect(),
        Value::Null => vec![f64::NAN],
        x => vec![x.as_f64().unwrap()],
    }
}

fn flat_usize(v: &Value) -> Vec<usize> {
    flat(v).into_iter().map(|x| x as usize).collect()
}

fn close(name: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{name}: lengths");
    let mut worst = 0.0f64;
    for (g, w) in got.iter().zip(want) {
        if w.is_nan() {
            assert!(g.is_nan(), "{name}: {g} vs NaN");
            continue;
        }
        worst = worst.max((g - w).abs() / w.abs().max(1.0));
    }
    eprintln!("{name}: worst {worst:.1e}");
    assert!(worst <= tol, "{name}: worst {worst:e}");
}

#[test]
fn sequence_and_saltelli_bit_for_bit() {
    let r = reference();
    let s = &r["sequence"];
    let got = sobol_sequence(7, 40, None, 3).unwrap();
    assert_eq!(got, flat(&s["points"]));
    // from the start too: the first point is the origin
    let all = sobol_sequence(7, 43, None, 0).unwrap();
    assert_eq!(&all[3 * 7..], &got[..]);
    assert!(all[..7].iter().all(|&v| v == 0.0));
    for case in r["saltelli"].as_array().unwrap() {
        let so = case["second_order"].as_bool().unwrap();
        assert_eq!(saltelli(3, 8, None, so, 0).unwrap(), flat(&case["points"]), "second order {so}");
    }
    assert!(sobol_sequence(0, 4, None, 0).is_err() && sobol_sequence(2049, 4, None, 0).is_err());
    assert!(saltelli(1025, 4, None, false, 0).is_err());
}

#[test]
fn scrambled_sequence_keeps_the_net_property() {
    let (d, m) = (5usize, 8u32);
    let n = 1usize << m;
    let x = sobol_sequence(d, n, Some(11), 0).unwrap();
    assert_eq!(x, sobol_sequence(d, n, Some(11), 0).unwrap());
    assert_ne!(x, sobol_sequence(d, n, Some(12), 0).unwrap());
    assert_ne!(x, sobol_sequence(d, n, None, 0).unwrap());
    // every dimension: each of the 2^k intervals holds n / 2^k points (k ≤ m)
    for j in 0..d {
        for k in [1u32, 3, m] {
            let mut count = vec![0usize; 1 << k];
            for i in 0..n {
                let v = x[i * d + j];
                assert!((0.0..1.0).contains(&v));
                count[(v * (1u64 << k) as f64) as usize] += 1;
            }
            assert!(count.iter().all(|&c| c == n >> k), "dim {j}, 2^{k}: {count:?}");
        }
        // two dimensions: the first 2^m points are a (0, m, 2)-net in base 2 for dims 0, 1 (elementary intervals 2^a × 2^b, a + b = m)
    }
    for a in 0..=m {
        let b = m - a;
        let mut count = vec![0usize; 1 << m];
        for i in 0..n {
            let u = (x[i * d] * (1u64 << a) as f64) as usize;
            let v = (x[i * d + 1] * (1u64 << b) as f64) as usize;
            count[(u << b) | v] += 1;
        }
        assert!(count.iter().all(|&c| c == 1), "2^{a} × 2^{b}");
    }
    // skip continues the same scrambled sequence
    assert_eq!(&x[10 * d..20 * d], &sobol_sequence(d, 10, Some(11), 10).unwrap()[..]);
}

#[test]
fn sobol_indices_against_sbmlsim_core() {
    let r = reference();
    for so in [0, 1] {
        let c = &r[format!("sobol_{so}")];
        let y = flat(&c["y"]);
        let res = flat_usize(&c["resamples"]);
        let k = c["resamples"].as_array().unwrap().len();
        let got = sobol_indices(&y, 3, 3, so == 1, 0.95, Resamples::Given(&res, k)).unwrap();
        close("S1", &got.s1, &flat(&c["S1"]), 1e-12);
        close("ST", &got.st, &flat(&c["ST"]), 1e-12);
        close("S1_conf", &got.s1_conf, &flat(&c["S1_conf"]), 1e-12);
        close("ST_conf", &got.st_conf, &flat(&c["ST_conf"]), 1e-12);
        if so == 1 {
            close("S2", got.s2.as_ref().unwrap(), &flat(&c["S2"]), 1e-12);
            close("S2_conf", got.s2_conf.as_ref().unwrap(), &flat(&c["S2_conf"]), 1e-12);
        }
    }
}

#[test]
fn morris_effects_against_sbmlsim_core() {
    let r = reference();
    let c = &r["morris"];
    let cube = flat(&c["cube"]);
    let y = flat(&c["y"]);
    let res = flat_usize(&c["resamples"]);
    let got = morris_effects(&cube, 4, &y, 2, 4, 0.9, Resamples::Given(&res, 15)).unwrap();
    close("mu", &got.mu, &flat(&c["mu"]), 1e-12);
    close("mu_star", &got.mu_star, &flat(&c["mu_star"]), 1e-12);
    close("sigma", &got.sigma, &flat(&c["sigma"]), 1e-12);
    close("mu_star_conf", &got.mu_star_conf, &flat(&c["mu_star_conf"]), 1e-12);
}

#[test]
fn morris_design_properties() {
    let (d, nt, levels) = (6usize, 20usize, 4usize);
    let x = morris_sample(d, nt, levels, 5).unwrap();
    assert_eq!(x, morris_sample(d, nt, levels, 5).unwrap());
    assert_eq!(x.len(), nt * (d + 1) * d);
    let delta = 4.0 / 6.0;
    for t in 0..nt {
        let mut moved = vec![false; d];
        for s in 0..=d {
            let row = &x[(t * (d + 1) + s) * d..(t * (d + 1) + s + 1) * d];
            // on the grid {0, 1/3, 2/3, 1}
            assert!(row.iter().all(|&v| ((v * 3.0) - (v * 3.0).round()).abs() < 1e-12 && (0.0..=1.0).contains(&v)));
            if s > 0 {
                let prev = &x[(t * (d + 1) + s - 1) * d..(t * (d + 1) + s) * d];
                let ch: Vec<usize> = (0..d).filter(|&j| row[j] != prev[j]).collect();
                assert_eq!(ch.len(), 1);
                assert!(!moved[ch[0]] && ((row[ch[0]] - prev[ch[0]]).abs() - delta).abs() < 1e-12);
                moved[ch[0]] = true;
            }
        }
    }
    // the effects of a linear function are its slopes over Δ-steps exactly, sigma 0
    let w = [1.0, -2.0, 0.5, 0.0, 3.0, -0.25];
    let y: Vec<f64> = (0..nt * (d + 1)).map(|i| (0..d).map(|j| w[j] * x[i * d + j]).sum()).collect();
    let e = morris_effects(&x, d, &y, 1, levels, 0.95, Resamples::Seed(1, 50)).unwrap();
    for j in 0..d {
        assert!((e.mu[j] - w[j]).abs() < 1e-12 && (e.mu_star[j] - w[j].abs()).abs() < 1e-12 && e.sigma[j] < 1e-12);
        assert!(e.mu_star_conf[j] < 1e-12);
    }
    let mut bad = x.clone();
    bad[d] += 0.1; // the second point of the first trajectory: two parameters move
    assert!(morris_effects(&bad, d, &y, 1, levels, 0.95, Resamples::Seed(1, 5)).is_err());
    assert!(morris_sample(d, nt, 3, 5).is_err());
}

#[test]
fn ishigami_indices_converge() {
    // Ishigami (a = 7, b = 0.1) on [−π, π]³: S1 = (0.3139, 0.4424, 0), ST = (0.5576, 0.4424, 0.2437)
    let (a, b) = (7.0f64, 0.1f64);
    let pi = std::f64::consts::PI;
    let v = a * a / 8.0 + b * pi.powi(4) / 5.0 + b * b * pi.powi(8) / 18.0 + 0.5;
    let v1 = 0.5 * (1.0 + b * pi.powi(4) / 5.0).powi(2);
    let v2 = a * a / 8.0;
    let v13 = b * b * pi.powi(8) * (1.0 / 18.0 - 1.0 / 50.0);
    let (s1, st) = ([v1 / v, v2 / v, 0.0], [(v1 + v13) / v, v2 / v, v13 / v]);
    let n = 1 << 13;
    let x = saltelli(3, n, Some(3), false, 0).unwrap();
    let y: Vec<f64> = x
        .chunks(3)
        .map(|p| {
            let t: Vec<f64> = p.iter().map(|&u| (2.0 * u - 1.0) * pi).collect();
            t[0].sin() + a * t[1].sin().powi(2) + b * t[2].powi(4) * t[0].sin()
        })
        .collect();
    let got = sobol_indices(&y, 1, 3, false, 0.95, Resamples::Seed(2, 100)).unwrap();
    for j in 0..3 {
        eprintln!("S1 {j}: {:.4} ± {:.4} (exact {:.4}); ST {:.4} ± {:.4} (exact {:.4})", got.s1[j], got.s1_conf[j], s1[j], got.st[j], got.st_conf[j], st[j]);
        assert!((got.s1[j] - s1[j]).abs() < 0.02 && (got.st[j] - st[j]).abs() < 0.02);
        assert!(got.s1_conf[j] > 0.0 && got.s1_conf[j] < 0.05);
    }
}

#[test]
fn morris_through_a_scan() {
    // X' = −k X, X(0) = x0: X(1) = x0 e^{−k}; parameters ln k ∈ [ln 0.5, ln 2], x0 ∈ [1, 3] (linear); the
    // effects from a scan equal those of the closed form on the same design
    use pkt_fit::gsa::{morris_delta, unit_to_box};
    use pkt_sim::scan::ScanOptions;
    use pkt_sim::solver::{Compiled, SimOptions};
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"m","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":1.0},{"id":"x0","value":1.0}],"discrete":[],
        "states":[{"id":"X","initial":1.0}],"assignments":[],"initial_assignments":[{"target":"X","math":"x0"}],
        "reactions":[{"id":"r","rate":["*","k","X"],"stoichiometry":[["X",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    let (d, nt) = (2usize, 12usize);
    let cube = morris_sample(d, nt, 4, 9).unwrap();
    let boxed = unit_to_box(&cube, &[0.5f64.ln(), 1.0], &[2.0f64.ln(), 3.0]).unwrap();
    let samples: Vec<Vec<f64>> = boxed.iter().map(|p| vec![p[0].exp(), p[1]]).collect();
    let xr = c.reg_of("X").unwrap();
    let o = ScanOptions {
        sim: SimOptions { rtol: 1e-11, atol: 1e-13, method: pkt_sim::rk::Method::KenCarp5, ..Default::default() },
        threads: 2,
        ..ScanOptions::default()
    };
    let r = c.scan::<4>(None, &[0, 1], &samples, &[], &[0.0, 1.0], &[xr], &o).unwrap();
    let y: Vec<f64> = r.trajectories.unwrap().iter().map(|t| t[1][0]).collect();
    let exact: Vec<f64> = samples.iter().map(|p| p[1] * (-p[0]).exp()).collect();
    let e = morris_effects(&cube, d, &y, 1, 4, 0.95, Resamples::Seed(4, 30)).unwrap();
    let w = morris_effects(&cube, d, &exact, 1, 4, 0.95, Resamples::Seed(4, 30)).unwrap();
    close("mu (scan vs closed form)", &e.mu, &w.mu, 1e-8);
    close("mu_star (scan vs closed form)", &e.mu_star, &w.mu_star, 1e-8);
    // X(1) falls in k and rises in x0
    assert!(e.mu[0] < 0.0 && e.mu[1] > 0.0);
    let _ = morris_delta(4);
}
