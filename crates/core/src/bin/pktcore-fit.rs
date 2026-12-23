//! Objective and fit of a `phoskintime-core-problem/1` (see `pktcore::problem`).
//!
//! `pktcore-fit eval <problem.json> [--x <json list> | --sbmlsim-run <run.json>] [--rtol f --atol f --method m]`:
//! the objective terms at x (default: the nominal values; `--sbmlsim-run`: the fitted x of an sbmlsim run file,
//! by parameter id). Output (stdout): `{"x": [...], "data_cost", "prior_cost", "cost", "nll", "n_residuals"}`.
//!
//! `pktcore-fit fit <problem.json> --sbmlsim-runs <dir> [--threads n] [--ftol f --xtol f --gtol f --max-nfev n]
//! [--only k,k,..]`: a least-squares fit (basin TRF) from the start x0 of every sbmlsim run file
//! (`*_run_<k>.json`, by parameter id): the same starts as the reference. Output (stdout): per start x0, x, cost
//! terms, termination, evaluations, seconds.
//!
//! `pktcore-fit jaccheck <problem.json> [x options]`: the Jacobian against central differences of the residuals
//! (step 1e-6 on the parameter scale, at rtol 1e-12), worst column relative error.
use pktcore::fit::{fit_starts, FitOptions};
use pktcore::problem::Problem;
use pktcore::rk::Method;
use pktcore::SimOptions;
use serde_json::{json, Value};

fn arg<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn x_of(p: &Problem, args: &[String]) -> Vec<f64> {
    if let Some(s) = arg(args, "--x") {
        return serde_json::from_str(s).expect("--x: a JSON list");
    }
    if let Some(f) = arg(args, "--sbmlsim-run") {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(f).expect("read run")).expect("run JSON");
        let pids: Vec<&str> = v["parameters"].as_array().unwrap().iter().map(|q| q["pid"].as_str().unwrap()).collect();
        let xs: Vec<f64> = v["fits"][0]["x"].as_array().unwrap().iter().map(|q| q.as_f64().unwrap()).collect();
        return p
            .est
            .iter()
            .map(|&i| {
                let id = &p.params[i].id;
                let k = pids.iter().position(|q| q == id).unwrap_or_else(|| panic!("run has no parameter {id}"));
                xs[k]
            })
            .collect();
    }
    p.x_nominal()
}

fn run_x(p: &Problem, f: &std::path::Path, key: &str) -> Vec<f64> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(f).expect("read run")).expect("run JSON");
    let pids: Vec<&str> = v["parameters"].as_array().unwrap().iter().map(|q| q["pid"].as_str().unwrap()).collect();
    let xs: Vec<f64> = v["fits"][0][key].as_array().unwrap().iter().map(|q| q.as_f64().unwrap()).collect();
    p.est
        .iter()
        .map(|&i| {
            let id = &p.params[i].id;
            xs[pids.iter().position(|q| q == id).unwrap_or_else(|| panic!("run has no parameter {id}"))]
        })
        .collect()
}

fn options(args: &[String]) -> SimOptions {
    let f = |k: &str, d: f64| arg(args, k).map(|s| s.parse().unwrap()).unwrap_or(d);
    SimOptions {
        rtol: f("--rtol", 1e-8),
        atol: f("--atol", 1e-8),
        method: arg(args, "--method").map(|m| Method::from_name(m).expect("method")).unwrap_or(Method::Sdirk4),
        ..Default::default()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let path = args.get(2).expect("usage: pktcore-fit eval|jaccheck <problem.json> ...");
    let p = Problem::from_json(&std::fs::read_to_string(path).expect("read problem")).expect("problem");
    let x = x_of(&p, &args);
    let o = options(&args);
    match mode {
        "eval" => {
            let t = std::time::Instant::now();
            let e = p.evaluate(&x, &o).expect("evaluate");
            let secs = t.elapsed().as_secs_f64();
            println!(
                "{}",
                json!({"x": x, "data_cost": e.data_cost, "prior_cost": e.prior_cost, "cost": e.cost(), "nll": e.nll,
                       "n_residuals": e.residuals.len(), "seconds": secs, "rtol": o.rtol, "atol": o.atol,
                       "method": o.method.name(), "reference": p.reference})
            );
        }
        "fit" => {
            let dir = arg(&args, "--sbmlsim-runs").expect("--sbmlsim-runs <dir>");
            let mut runs: Vec<(usize, std::path::PathBuf)> = std::fs::read_dir(dir)
                .expect("runs dir")
                .filter_map(|e| {
                    let path = e.ok()?.path();
                    let name = path.file_name()?.to_str()?.to_string();
                    let k: usize = name.strip_suffix(".json")?.rsplit("_run_").next()?.parse().ok()?;
                    Some((k, path))
                })
                .collect();
            runs.sort();
            if let Some(only) = arg(&args, "--only") {
                let keep: Vec<usize> = only.split(',').map(|k| k.parse().unwrap()).collect();
                runs.retain(|(k, _)| keep.contains(k));
            }
            let starts: Vec<Vec<f64>> = runs.iter().map(|(_, f)| run_x(&p, f, "x0")).collect();
            let f = |k: &str, d: f64| arg(&args, k).map(|s| s.parse().unwrap()).unwrap_or(d);
            let fo = FitOptions {
                sim: o.clone(),
                ftol: f("--ftol", 1e-12),
                xtol: f("--xtol", 1e-12),
                gtol: f("--gtol", 1e-12),
                max_nfev: f("--max-nfev", 0.0) as u64,
                ..Default::default()
            };
            let threads = f("--threads", 4.0) as usize;
            let t = std::time::Instant::now();
            let res = fit_starts(&p, &starts, &fo, threads);
            let wall = t.elapsed().as_secs_f64();
            let rows: Vec<Value> = runs
                .iter()
                .zip(&res)
                .map(|((k, _), r)| {
                    json!({"start": k, "x0": r.x0, "x": r.x, "cost": r.cost, "data_cost": r.data_cost,
                           "prior_cost": r.prior_cost, "nll": r.nll, "termination": r.termination,
                           "status": r.status, "converged": r.converged, "iterations": r.iterations, "residual_evals": r.residual_evals,
                           "jacobian_evals": r.jacobian_evals, "failed_simulations": r.failed_simulations,
                           "seconds": r.seconds})
                })
                .collect();
            println!(
                "{}",
                json!({"starts": rows, "wall_seconds": wall, "threads": threads, "rtol": o.rtol, "atol": o.atol,
                       "method": o.method.name(), "ftol": fo.ftol, "xtol": fo.xtol, "gtol": fo.gtol,
                       "max_nfev": if fo.max_nfev > 0 { fo.max_nfev } else { 100 * p.n_x() as u64 },
                       "ids": p.est.iter().map(|&i| p.params[i].id.clone()).collect::<Vec<_>>()})
            );
        }
        "jaccheck" => {
            let t = std::time::Instant::now();
            let (e, j) = p.jacobian::<16>(&x, &o).expect("jacobian");
            let secs = t.elapsed().as_secs_f64();
            let n = p.n_x();
            let m = e.residuals.len();
            let tight = SimOptions { rtol: 1e-12, atol: 1e-14, ..o.clone() };
            let mut worst = 0.0f64;
            let mut worst_col = 0;
            for k in 0..n {
                let h = 1e-6;
                let mut a = x.clone();
                let mut b = x.clone();
                a[k] += h;
                b[k] -= h;
                let ra = p.evaluate(&a, &tight).unwrap().residuals;
                let rb = p.evaluate(&b, &tight).unwrap().residuals;
                let col: Vec<f64> = (0..m).map(|i| (ra[i] - rb[i]) / (2.0 * h)).collect();
                let scale = col.iter().fold(0.0f64, |s, v| s.max(v.abs()));
                let err = (0..m).fold(0.0f64, |s, i| s.max((j[i * n + k] - col[i]).abs()));
                let rel = if scale > 0.0 { err / scale } else { err };
                if rel > worst {
                    worst = rel;
                    worst_col = k;
                }
            }
            println!(
                "{}",
                json!({"worst_column_rel": worst, "worst_column": p.params[p.est[worst_col]].id, "n_x": n,
                       "n_residuals": m, "jacobian_seconds": secs, "rtol": o.rtol, "atol": o.atol,
                       "method": o.method.name()})
            );
        }
        _ => panic!("mode: eval | jaccheck"),
    }
}
