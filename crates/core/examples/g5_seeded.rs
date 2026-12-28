//! G5 (threads and seed): the seeded and threaded library functions on one problem, every result written out bit
//! for bit (each f64 as the hex of its bits), so that runs at other thread counts and seeds can be compared.
//!
//! `cargo run --release --features jit --example g5_seeded -- <problem.json> --x <x.json> --threads n --seed s
//! --out <file> [--parts profile,sobol,morris,bands]`
//!
//! - `profile`: [`profile`] of two parameters (x indices 0 and n/2; one when n = 1) from x, 2 jittered restarts per step, at most 4
//!   points per side, threshold 1.92, `ProfileSettings::seed` = s, `threads` = n;
//! - `sobol`: the scrambled Saltelli design ([`saltelli`], seed s, 4 base points, first order) over the bounds, a scan
//!   of it (4 lanes, n threads; trajectories and the pooled L2 norm), [`sobol_indices`] of the L2 norm with 50
//!   bootstrap resamples from seed s;
//! - `morris`: [`morris_sample`] (seed s, 4 trajectories, 4 levels), its scan, [`morris_effects`] (50 resamples, seed s);
//! - `bands`: the [`laplace`] approximation at x, 32 [`laplace_draws`] (seed s, not kept inside the bounds), their scan and the
//!   percentile band of the first observable.
//!
//! Simulations: KenCarp5 at rtol = atol = 1e-8 (the fit default). Errors are written as strings (deterministic too).
use pktcore::bands::{laplace_draws, percentile_band, scan_samples};
use pktcore::fit::FitOptions;
use pktcore::gsa::{morris_effects, morris_sample, saltelli, sobol_indices, unit_to_box, Resamples};
use pktcore::laplace::{laplace, DEFAULT_RANK_TOLERANCE};
use pktcore::problem::Problem;
use pktcore::profile::{profile, ProfileSettings, Side};
use pktcore::rk::Method;
use pktcore::scan::{Pool, ScanOptions, ScanResult};
use pktcore::SimOptions;
use serde_json::{json, Value};

fn arg<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn b(v: f64) -> Value {
    Value::String(format!("{:016x}", v.to_bits()))
}

fn bv(v: &[f64]) -> Value {
    Value::Array(v.iter().map(|&x| b(x)).collect())
}

fn scan_json(r: &ScanResult) -> Value {
    json!({
        "trajectories": r.trajectories.as_ref().map(|t| t.iter().map(|s| s.iter().map(|row| bv(row)).collect::<Vec<_>>()).collect::<Vec<_>>()),
        "pooled": r.pooled.iter().map(|p| bv(p)).collect::<Vec<_>>(),
        "failed": r.failed,
        "steps": r.steps,
        "n_failed": r.failed.iter().filter(|f| f.is_some()).count(),
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: g5_seeded <problem.json> --x <x.json> --threads n --seed s --out <file>");
    let p = Problem::from_json(&std::fs::read_to_string(path).expect("read problem")).expect("problem");
    let x: Vec<f64> = match arg(&args, "--x") {
        Some(f) => serde_json::from_str(&std::fs::read_to_string(f).expect("read --x")).expect("--x: a JSON list"),
        None => p.x_nominal(),
    };
    assert_eq!(x.len(), p.n_x(), "--x has {} values, the problem estimates {}", x.len(), p.n_x());
    let threads: usize = arg(&args, "--threads").map(|s| s.parse().unwrap()).unwrap_or(1);
    let seed: u64 = arg(&args, "--seed").map(|s| s.parse().unwrap()).unwrap_or(1);
    let out = arg(&args, "--out").expect("--out <file>");
    let parts: Vec<&str> = arg(&args, "--parts").unwrap_or("profile,sobol,morris,bands").split(',').collect();
    let sim = SimOptions { rtol: 1e-8, atol: 1e-8, method: Method::KenCarp5, ..Default::default() };
    let (lo, hi) = p.bounds();
    let d = p.n_x();
    let times = p.experiments[0].times.clone();
    // the observables compile as assignments `__obs<i>` of the problem's model (pkt-problem)
    let sels: Vec<u32> =
        (0..p.observable_ids().len()).map(|i| p.compiled.reg_of(&format!("__obs{i}")).expect("observable register")).collect();
    let scan_opts = ScanOptions { sim: SimOptions { t0: p.t0, ..sim.clone() }, threads, keep_trajectories: true, reductions: vec![], pooled: vec![Pool::L2], ..ScanOptions::default() };
    let scan_xs = |xs: &[Vec<f64>]| -> Result<ScanResult, String> {
        let s = scan_samples(&p, xs).map_err(|e| e.to_string())?;
        p.compiled.scan::<4>(Some(&s.base), &s.which, &s.samples, &[], &times, &sels, &scan_opts).map_err(|e| e.to_string())
    };
    let mut res = serde_json::Map::new();
    let t_all = std::time::Instant::now();
    let mut secs = serde_json::Map::new();

    if parts.contains(&"profile") {
        let t = std::time::Instant::now();
        let cost_ref = p.evaluate(&x, &sim).expect("evaluate at x").cost();
        let s = ProfileSettings {
            restarts: 2,
            max_points: 4,
            seed,
            threads,
            fit: FitOptions { sim: sim.clone(), ftol: 1e-8, xtol: 1e-8, gtol: 1e-8, max_nfev: 100, ..FitOptions::default() },
            ..ProfileSettings::default()
        };
        let mut idx = vec![0, d / 2];
        idx.dedup();
        let v = match profile(&p, &x, &idx, cost_ref, 1.92, 1.0, None, &s) {
            Ok(r) => json!({
                "points": r.points.iter().map(|q| json!({"index": q.index, "side": matches!(q.side, Side::Above),
                    "value": b(q.value), "x": bv(&q.x), "cost": b(q.cost), "delta": b(q.delta), "ok": q.ok,
                    "step_number": q.step_number, "best_restart": q.best_restart, "n_failed": q.n_failed,
                    "n_agree": q.n_agree, "jump": b(q.jump), "predictor_error": b(q.predictor_error),
                    "branch_jump": q.branch_jump})).collect::<Vec<_>>(),
                "stopped": r.stopped.iter().map(|(i, sd, st)| json!([i, matches!(sd, Side::Above), format!("{st:?}")])).collect::<Vec<_>>(),
                "n_refits": r.n_refits, "unresolved": r.unresolved, "branch_jumps": r.branch_jumps,
                "beat": r.beat.as_ref().map(|q| bv(&q.x)),
            }),
            Err(e) => json!({"error": e.to_string()}),
        };
        res.insert("profile".into(), v);
        secs.insert("profile".into(), json!(t.elapsed().as_secs_f64()));
    }
    if parts.contains(&"sobol") {
        let t = std::time::Instant::now();
        let v = (|| -> Result<Value, String> {
            let cube = saltelli(d, 4, Some(seed), false, 0).map_err(|e| e.to_string())?;
            let xs = unit_to_box(&cube, &lo, &hi).map_err(|e| e.to_string())?;
            let r = scan_xs(&xs)?;
            let y = r.pooled[0].clone();
            let ind = sobol_indices(&y, 1, d, false, 0.95, Resamples::Seed(seed, 50)).map_err(|e| e.to_string());
            Ok(json!({"design": bv(&cube), "scan": scan_json(&r),
                      "indices": match ind { Ok(i) => json!({"s1": bv(&i.s1), "s1_conf": bv(&i.s1_conf), "st": bv(&i.st), "st_conf": bv(&i.st_conf)}),
                                             Err(e) => json!({"error": e}) }}))
        })()
        .unwrap_or_else(|e| json!({"error": e}));
        res.insert("sobol".into(), v);
        secs.insert("sobol".into(), json!(t.elapsed().as_secs_f64()));
    }
    if parts.contains(&"morris") {
        let t = std::time::Instant::now();
        let v = (|| -> Result<Value, String> {
            let cube = morris_sample(d, 4, 4, seed).map_err(|e| e.to_string())?;
            let xs = unit_to_box(&cube, &lo, &hi).map_err(|e| e.to_string())?;
            let r = scan_xs(&xs)?;
            let y = r.pooled[0].clone();
            let eff = morris_effects(&cube, d, &y, 1, 4, 0.95, Resamples::Seed(seed, 50)).map_err(|e| e.to_string());
            Ok(json!({"design": bv(&cube), "scan": scan_json(&r),
                      "effects": match eff { Ok(m) => json!({"mu": bv(&m.mu), "mu_star": bv(&m.mu_star), "sigma": bv(&m.sigma), "mu_star_conf": bv(&m.mu_star_conf)}),
                                             Err(e) => json!({"error": e}) }}))
        })()
        .unwrap_or_else(|e| json!({"error": e}));
        res.insert("morris".into(), v);
        secs.insert("morris".into(), json!(t.elapsed().as_secs_f64()));
    }
    if parts.contains(&"bands") {
        let t = std::time::Instant::now();
        let v = (|| -> Result<Value, String> {
            let l = laplace(&p, &x, &sim, DEFAULT_RANK_TOLERANCE).map_err(|e| e.to_string())?;
            // unbounded: at a fit with parameters at their bounds every bounded draw is rejected (k1s10: 0 of 4200)
            let draws = laplace_draws(&l, 32, seed, None).map_err(|e| e.to_string())?;
            let r = scan_xs(&draws.x)?;
            let curves: Vec<Vec<f64>> = r.trajectories.as_ref().unwrap().iter().map(|s| s.iter().map(|row| row[0]).collect()).collect();
            let band = percentile_band(&curves, 0.9).map_err(|e| e.to_string());
            Ok(json!({"laplace_sd": bv(&l.sd), "draws": draws.x.iter().map(|v| bv(v)).collect::<Vec<_>>(), "tried": draws.tried,
                      "scan": scan_json(&r),
                      "band": match band { Ok((a, m, c)) => json!([bv(&a), bv(&m), bv(&c)]), Err(e) => json!({"error": e}) }}))
        })()
        .unwrap_or_else(|e| json!({"error": e}));
        res.insert("bands".into(), v);
        secs.insert("bands".into(), json!(t.elapsed().as_secs_f64()));
    }
    let doc = json!({"threads": threads, "seed": seed, "isa": pktcore::lanes::isa_name(4), "portable": pktcore::lanes::portable_forced(),
                     "jit": pktcore::jit::enabled(), "parts": res, "seconds": secs, "wall_seconds": t_all.elapsed().as_secs_f64()});
    std::fs::write(out, serde_json::to_string(&doc).unwrap()).expect("write --out");
}
