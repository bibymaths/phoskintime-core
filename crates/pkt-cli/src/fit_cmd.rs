//! Objective and fit of a `phoskintime-core-problem/1` (see `pktcore::problem`).
//!
//! `pktcore-fit eval <problem.json> [--x <json list> | --sbmlsim-run <run.json>] [--rtol f --atol f --method m]`:
//! the objective terms at x (default: the nominal values; `--sbmlsim-run`: the fitted x of an sbmlsim run file,
//! by parameter id). `--simulations <out.json>` also writes, per measurement in document order, the observable's
//! simulated value and noise: `[{"observable", "condition", "preequilibration", "time", "simulation", "sigma"}]`.
//! `--gradient` prints a further line `{"ids", "gradient", "nll", "held_scale_rows", "gradient_seconds"}`: the
//! gradient of `nll` on the parameter scales, `Jᵀr` of the forward-sensitivity Jacobian (the least-squares cost is
//! `nll` plus a constant; `held_scale_rows`: scale rows held at 0, whose `d ln sigma` is then missing), and the wall
//! time of that one objective-and-gradient evaluation. The run-file layout (`parameters[].pid`, `fits[0].x0` / `x`) is that of sbmlsim 0.84.0 (MIT)
//! fit results; it is read here, no code taken. Output (stdout): `{"x": [...], "data_cost", "prior_cost", "cost", "nll", "n_residuals"}`.
//!
//! `pktcore-fit fit <problem.json> --sbmlsim-runs <dir> [--threads n] [--ftol f --xtol f --gtol f --max-nfev n]
//! [--only k,k,..] [--optimizer trf|ptrf|blm|lbfgsb|tnc] [--ptrf-structure auto|dense|forced|sparse]
//! [--ptrf-tr-solver exact|lsmr]`: a least-squares fit
//! (pkt-trf, `ptrf`, by default; `trf` is basin's) from the start x0 of every sbmlsim run file
//! (`*_run_<k>.json`, by parameter id): the same starts as the reference. Output (stdout): per start x0, x, cost
//! terms, termination, evaluations, seconds.
//!
//! `pktcore-fit jaccheck <problem.json> [x options] [--fd-rtol f --fd-atol f --fd-newton-tol f]`: the Jacobian (at --rtol/--atol)
//! against converged central differences of the residuals (ACCEPTANCE.md G2): per column, h halved from
//! h0 = 1e-3 max(|x_j|, 1e-3) until two successive columns agree to 1e-7 relative (2-norm), at most 20 halvings;
//! then ||J_j - J_fd,j||_2 <= 1e-5 max(||J_fd,j||_2, 1e-12). Output: per column the error, the step, convergence.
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
    if let Some(f) = arg(args, "--x-named") {
        // a JSON object {parameter id: value on its scale}, every estimated parameter named
        let v: Value = serde_json::from_str(&std::fs::read_to_string(f).expect("read --x-named")).expect("JSON");
        return p
            .est
            .iter()
            .map(|&i| v[&p.params[i].id].as_f64().unwrap_or_else(|| panic!("--x-named: no {}", p.params[i].id)))
            .collect();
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
        method: arg(args, "--method").map(|m| Method::from_name(m).expect("method")).unwrap_or(Method::KenCarp5), // fit default (owner, 2026-12-24)
        // the implicit stages' Newton test on the scaled correction: the fit default (1e-3; --newton-tol 3e-2 an option)
        newton_tol: f("--newton-tol", pktcore::fit::FitOptions::default().sim.newton_tol),
        // SOLVER_GAPS G-09 (opt-in): the pre-equilibration's stability check sets aside every block's neutral states
        neutral_sets: args.iter().any(|a| a == "--neutral-sets"),
        ..Default::default()
    }
}

/// Per measurement of the problem document `text`, in document order: the simulated observable and noise at x, the
/// values [`Problem::evaluate`] scores.
fn simulations(p: &Problem, text: &str, x: &[f64], o: &SimOptions) -> Result<Vec<Value>, String> {
    let doc: Value = pkt_model::pyjson::from_str(text).map_err(|e| e.to_string())?;
    let conds = doc["conditions"].as_array();
    // a measurement without a condition takes the problem's only one
    let only = conds.filter(|c| c.len() == 1).and_then(|c| c[0]["id"].as_str());
    let res = p.simulate_x(x, o).map_err(|e| e.to_string())?;
    let ids = p.observable_ids();
    let mut out = vec![];
    for m in doc["measurements"].as_array().ok_or("no measurements")? {
        let obs = m["observable"].as_str().ok_or("a measurement without observable")?;
        let k = ids.iter().position(|i| i == obs).ok_or("unknown observable")?;
        // serde_json's Value holds no infinity: null is one
        let time = if m["time"].is_null() { f64::INFINITY } else { m["time"].as_f64().ok_or("a measurement without time")? };
        let cond = m["condition"].as_str().or(only);
        let pre = m["preequilibration"].as_str();
        let e = p
            .experiments
            .iter()
            .position(|e| {
                e.condition.as_deref() == cond
                    && e.preequilibration_condition.as_deref() == pre
                    && e.steady_state == time.is_infinite()
            })
            .ok_or("a measurement without experiment")?;
        let at = if time.is_finite() { time } else { p.t0 };
        let t = p.experiments[e].times.iter().position(|&t| t == at).ok_or("a measurement time not simulated")?;
        if let Some(err) = &res[e].lane_errors[0] {
            return Err(err.clone());
        }
        let row = &res[e].values[t];
        out.push(json!({"observable": obs, "condition": cond, "preequilibration": pre, "time": time,
                        "simulation": row[k][0], "sigma": row[ids.len() + k][0]}));
    }
    Ok(out)
}

/// The gradient of `nll` in x: `Jᵀr` over every row of the forward-sensitivity Jacobian; also `nll` of that run and
/// the number of scale rows held at 0 (module docs).
fn gradient(p: &Problem, x: &[f64], o: &SimOptions) -> Result<(Vec<f64>, f64, usize), String> {
    let (e, j) = p.jacobian_auto(x, o).map_err(|e| e.to_string())?;
    let n = p.n_x();
    let mut g = vec![0.0; n];
    for (i, &r) in e.residuals.iter().enumerate() {
        for (gk, &jk) in g.iter_mut().zip(&j[i * n..(i + 1) * n]) {
            *gk += r * jk;
        }
    }
    let first = p.n_measurements();
    let held = e.residuals[first..first + p.n_scale_rows()].iter().filter(|&&s| s == 0.0).count();
    Ok((g, e.nll, held))
}

fn fail(msg: &str) -> ! {
    eprintln!("pktcore-fit: {msg}");
    std::process::exit(2)
}

/// `args[0]` the program name, `args[1]` the mode (`eval`, `fit`, `jaccheck`, ...).
pub fn main(args: Vec<String>) {
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("");
    let path = args.get(2).unwrap_or_else(|| fail("usage: pktcore eval|fit|timing|jaccheck|import <problem.json | PEtab v1 directory> ..."));
    if mode == "import" {
        // the native PEtab v1 import: the Python exporter's problem file, byte for byte (pkt-sbml)
        let out = args.get(3).unwrap_or_else(|| fail("usage: pktcore import <PEtab v1 directory> <problem.json>"));
        let prob = pkt_sbml::from_petab(path).unwrap_or_else(|e| fail(&e.to_string()));
        if let Some(parent) = std::path::Path::new(out).parent() {
            std::fs::create_dir_all(parent).expect("create the output folder");
        }
        std::fs::write(out, pkt_sbml::json::dumps(&prob)).expect("write the problem");
        let model = prob.get("model").expect("model");
        let len = |j: Option<&pkt_sbml::json::J>| j.and_then(|v| v.as_arr()).map_or(0, |v| v.len());
        let est = prob.get("parameters").and_then(|v| v.as_arr()).into_iter().flatten()
            .filter(|p| p.get("estimate") == Some(&pkt_sbml::json::J::Bool(true))).count();
        println!("{out}: {} states, {est} estimated parameters, {} observables, {} measurements",
            len(model.get("states")), len(model.get("observables")), len(prob.get("measurements")));
        return;
    }
    // a PEtab v1 directory is imported in-process (the same text as `pktcore-fit import` writes)
    let text = if std::path::Path::new(path).is_dir() {
        pkt_sbml::petab_json(path).unwrap_or_else(|e| fail(&e.to_string()))
    } else {
        std::fs::read_to_string(path).expect("read problem")
    };
    let p = Problem::from_json(&text).expect("problem");
    let x = x_of(&p, &args);
    let o = options(&args);
    match mode {
        "eval" => {
            let t = std::time::Instant::now();
            let e = p.evaluate(&x, &o).expect("evaluate");
            let secs = t.elapsed().as_secs_f64();
            let by_obs: serde_json::Map<String, Value> =
                p.observable_ids().iter().zip(&e.data_by_obs).map(|(k, v)| (k.clone(), json!(v))).collect();
            println!(
                "{}",
                json!({"x": x, "data_cost": e.data_cost, "prior_cost": e.prior_cost, "cost": e.cost(), "nll": e.nll,
                       "n_residuals": e.residuals.len(), "seconds": secs, "data_by_observable": by_obs, "rtol": o.rtol, "atol": o.atol,
                       "method": o.method.name(), "reference": p.reference})
            );
            if let Some(out) = arg(&args, "--simulations") {
                let sims = simulations(&p, &text, &x, &o).unwrap_or_else(|e| fail(&e));
                std::fs::write(out, Value::Array(sims).to_string()).expect("write --simulations");
            }
            if args.iter().any(|a| a == "--global-error") {
                // SOLVER_GAPS G-01 (opt-in): the reintegration estimate of the outputs' global error; with
                // --ge-passes > 1 the tolerances are rescaled until it meets rel max|y| + abs per output
                let f = |k: &str, d: f64| arg(&args, k).map(|s| s.parse().unwrap()).unwrap_or(d);
                let d = pktcore::global_error::GlobalError::default();
                let ge = pktcore::global_error::GlobalError {
                    rel: f("--ge-rel", d.rel),
                    abs: f("--ge-abs", d.abs),
                    refine: f("--ge-refine", d.refine),
                    max_passes: f("--ge-passes", 1.0) as usize,
                    safety: d.safety,
                };
                let r = p.evaluate_global(&x, &o, &ge).unwrap_or_else(|e| fail(&e.to_string()));
                let worst = r.estimate.iter().flatten().flatten().copied().filter(|v| v.is_finite()).fold(0.0f64, f64::max);
                println!("{}", json!({"global_error": {"passes": r.passes, "met": r.met, "worst_estimate": worst,
                    "nll": r.eval.nll, "nll_change": r.nll_change, "rel": ge.rel, "abs": ge.abs, "refine": ge.refine}}));
            }
            if args.iter().any(|a| a == "--gradient") {
                let t = std::time::Instant::now();
                let (g, nll, held) = gradient(&p, &x, &o).unwrap_or_else(|e| fail(&e));
                let secs = t.elapsed().as_secs_f64();
                let ids: Vec<&str> = p.est.iter().map(|&i| p.params[i].id.as_str()).collect();
                println!("{}", json!({"ids": ids, "gradient": g, "nll": nll, "held_scale_rows": held, "gradient_seconds": secs}));
            }
            if args.iter().any(|a| a == "--jacobian") {
                // diagnosis: non-finite residuals / Jacobian entries (per column) and the largest |entry|
                let (e2, j) = p.jacobian_auto(&x, &o).expect("jacobian");
                let n = p.n_x();
                let bad_r = e2.residuals.iter().filter(|v| !v.is_finite()).count();
                let bad_cols: Vec<(usize, usize)> = (0..n)
                    .map(|k| (k, (0..e2.residuals.len()).filter(|&i| !j[i * n + k].is_finite()).count()))
                    .filter(|&(_, c)| c > 0)
                    .collect();
                let max = j.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
                println!("{}", json!({"nonfinite_residuals": bad_r, "nonfinite_jacobian_columns": bad_cols, "max_abs_jacobian": max}));
            }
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
                optimizer: arg(&args, "--optimizer")
                    .map(|m| pktcore::fit::Optimizer::from_name(m).expect("optimizer: trf | ptrf | blm | lbfgsb | tnc"))
                    .unwrap_or(FitOptions::default().optimizer),
                sim: o.clone(),
                ftol: f("--ftol", 1e-12),
                xtol: f("--xtol", 1e-12),
                gtol: f("--gtol", 1e-12),
                max_nfev: f("--max-nfev", 0.0) as u64,
                ptrf_structure: arg(&args, "--ptrf-structure")
                    .map(|v| pktcore::fit::PtrfStructure::from_name(v).expect("--ptrf-structure: auto | dense | forced | sparse"))
                    .unwrap_or_default(),
                // pkt-trf's secant updates (off by default, owner 2026-12-27; 0: off)
                ptrf_secant: f("--ptrf-secant", FitOptions::default().ptrf_secant as f64) as usize,
                // pkt-trf's trust-region subproblem (exact, the default; lsmr an option, owner 2026-12-27)
                ptrf_tr_solver: arg(&args, "--ptrf-tr-solver")
                    .map(|v| pktcore::fit::PtrfTrSolver::from_name(v).expect("--ptrf-tr-solver: exact | lsmr"))
                    .unwrap_or_default(),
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
            // the distinct optima the converged starts reached (pktcore::optima), with the starts' ids
            let id = |i: usize| runs[i].0;
            let opt = pktcore::optima::distinct_optima(&p, &res, &pktcore::optima::OptimaSettings::default())
                .expect("the default tolerances are valid");
            let optima: Vec<Value> = opt
                .optima
                .iter()
                .map(|o| {
                    json!({"rank": o.rank, "cost": o.cost, "cost_gap": o.cost_gap, "representative": id(o.representative),
                           "starts": o.members.iter().map(|&i| id(i)).collect::<Vec<_>>(), "spread": o.spread,
                           "same_cost_as": o.same_cost_as})
                })
                .collect();
            let unconverged: Vec<usize> = opt.unconverged.iter().map(|&i| id(i)).collect();
            println!(
                "{}",
                json!({"starts": rows, "optima": optima, "unconverged_starts": unconverged, "wall_seconds": wall, "threads": threads, "rtol": o.rtol, "atol": o.atol,
                       "method": o.method.name(), "optimizer": fo.optimizer.name(), "ptrf_structure": fo.ptrf_structure.name(), "jit": pktcore::jit::enabled(), "portable": pktcore::lanes::portable_forced(),
                       "ftol": fo.ftol, "xtol": fo.xtol, "gtol": fo.gtol, "newton_tol": o.newton_tol, "ptrf_secant": fo.ptrf_secant, "ptrf_tr_solver": fo.ptrf_tr_solver.name(),
                       "max_nfev": if fo.max_nfev > 0 { fo.max_nfev } else { 100 * p.n_x() as u64 },
                       "ids": p.est.iter().map(|&i| p.params[i].id.clone()).collect::<Vec<_>>()})
            );
        }
        "timing" => {
            // per method: one evaluation (W = 1) and the Jacobian at W = 1, 4, 8, 16, 32 lanes; median of --reps
            let reps: usize = arg(&args, "--reps").map(|s| s.parse().unwrap()).unwrap_or(5);
            let methods: Vec<String> = arg(&args, "--methods")
                .unwrap_or("sdirk4,kvaerno5,kencarp4,tsit5,dopri5,dop853,radau,bdf,lsoda")
                .split(',')
                .map(String::from)
                .collect();
            let widths: Vec<usize> = arg(&args, "--widths")
                .unwrap_or("1,4,8,16,32")
                .split(',')
                .map(|s| s.parse().unwrap())
                .collect();
            let med = |mut v: Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                (v[v.len() / 2], v[0], v[v.len() - 1])
            };
            let mut rows = vec![];
            for m in &methods {
                let mo = SimOptions { method: Method::from_name(m).expect("method"), ..o.clone() };
                let mut ts = vec![];
                let mut stats = Value::Null;
                for _ in 0..reps {
                    let t = std::time::Instant::now();
                    let r = p.simulate_x(&x, &mo);
                    ts.push(t.elapsed().as_secs_f64());
                    stats = match r {
                        // summed over the experiments
                        Ok(rs) => json!({"steps": rs.iter().map(|r| r.steps).sum::<usize>(),
                                         "rejected": rs.iter().map(|r| r.rejected).sum::<usize>(),
                                         "newton_iters": rs.iter().map(|r| r.newton_iters).sum::<usize>(),
                                         "jac_evals": rs.iter().map(|r| r.jac_evals).sum::<usize>(),
                                         "factor_secs": rs.iter().map(|r| r.factor_secs).sum::<f64>(),
                                         "error": rs.iter().find_map(|r| r.lane_errors[0].clone())}),
                        Err(e) => json!({"error": format!("{e:?}")}),
                    };
                }
                let (e_med, e_min, e_max) = med(ts);
                let cost = p.evaluate(&x, &mo).map(|e| e.cost()).ok();
                let mut jac = serde_json::Map::new();
                for &wd in &widths {
                    let mut ts = vec![];
                    let mut err = None;
                    for _ in 0..reps.min(3) {
                        let t = std::time::Instant::now();
                        let r = match wd {
                            1 => p.jacobian::<1>(&x, &mo).map(|_| ()),
                            4 => p.jacobian::<4>(&x, &mo).map(|_| ()),
                            8 => p.jacobian::<8>(&x, &mo).map(|_| ()),
                            16 => p.jacobian::<16>(&x, &mo).map(|_| ()),
                            32 => p.jacobian::<32>(&x, &mo).map(|_| ()),
                            _ => panic!("width"),
                        };
                        ts.push(t.elapsed().as_secs_f64());
                        if let Err(e) = r {
                            err = Some(format!("{e:?}"));
                            break;
                        }
                    }
                    let (j_med, j_min, j_max) = med(ts);
                    jac.insert(wd.to_string(), json!({"median": j_med, "min": j_min, "max": j_max, "error": err}));
                }
                eprintln!("{m}: eval {e_med:.4} s, jacobian {:?}", jac.iter().map(|(k, v)| (k.clone(), v["median"].as_f64().unwrap())).collect::<Vec<_>>());
                rows.push(json!({"method": m, "eval": {"median": e_med, "min": e_min, "max": e_max, "stats": stats,
                                 "cost": cost}, "jacobian": jac}));
            }
            println!("{}", json!({"rtol": o.rtol, "atol": o.atol, "reps": reps, "n_x": p.n_x(), "isa": pktcore::lanes::isa_name(16), "portable": pktcore::lanes::portable_forced(),
                                  "rows": rows}));
        }
        "jaccheck" => {
            let t = std::time::Instant::now();
            let (e, j) = p.jacobian_auto(&x, &o).expect("jacobian");
            let secs = t.elapsed().as_secs_f64();
            let n = p.n_x();
            let m = e.residuals.len();
            let f = |k: &str, d: f64| arg(&args, k).map(|s| s.parse().unwrap()).unwrap_or(d);
            // the reference's Newton tolerance: SimOptions' (1e-3), whatever --newton-tol the core is evaluated at
            let fdo = SimOptions {
                rtol: f("--fd-rtol", 1e-12),
                atol: f("--fd-atol", 1e-14),
                newton_tol: f("--fd-newton-tol", SimOptions::default().newton_tol),
                ..o.clone()
            };
            let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
            let mut cols = vec![];
            let mut all_pass = true;
            let only: Option<Vec<String>> = arg(&args, "--cols").map(|c| c.split(',').map(String::from).collect());
            for k in 0..n {
                if only.as_ref().is_some_and(|o| !o.contains(&p.params[p.est[k]].id)) {
                    continue;
                }
                let cd = |h: f64| -> Vec<f64> {
                    let mut a = x.clone();
                    let mut b = x.clone();
                    a[k] += h;
                    b[k] -= h;
                    let ra = p.evaluate(&a, &fdo).unwrap().residuals;
                    let rb = p.evaluate(&b, &fdo).unwrap().residuals;
                    (0..m).map(|i| (ra[i] - rb[i]) / (2.0 * h)).collect()
                };
                let jc: Vec<f64> = (0..m).map(|i| j[i * n + k]).collect();
                let core_rel = |fd: &[f64]| {
                    let d: Vec<f64> = jc.iter().zip(fd).map(|(a, b)| a - b).collect();
                    norm(&d) / norm(fd).max(1e-12)
                };
                let mut h = 1e-3 * x[k].abs().max(1e-3);
                let mut prev = cd(h);
                let mut converged = false;
                let mut halvings = 0;
                // owner, 2026-12-23: FD noise allowed; without agreement to 1e-7 the column at the smallest
                // successive change is taken if that change is <= 1e-6 (ACCEPTANCE.md)
                let mut floor: Option<(f64, Vec<f64>, f64)> = None;
                // (h, relative change from the previous h, core vs this column)
                let mut trace: Vec<(f64, f64, f64)> = vec![(h, f64::NAN, core_rel(&prev))];
                while halvings < 20 {
                    h *= 0.5;
                    halvings += 1;
                    let cur = cd(h);
                    let diff: Vec<f64> = cur.iter().zip(&prev).map(|(a, b)| a - b).collect();
                    let change = norm(&diff) / norm(&cur).max(1e-300);
                    trace.push((h, change, core_rel(&cur)));
                    let agree = change <= 1e-7;
                    if floor.as_ref().is_none_or(|f| change < f.0) {
                        floor = Some((change, cur.clone(), h));
                    }
                    prev = cur;
                    if agree {
                        converged = true;
                        break;
                    }
                }
                let mut noise_floor = None;
                if !converged {
                    if let Some((c, col, hf)) = floor.filter(|f| f.0 <= 1e-6) {
                        noise_floor = Some((c, hf));
                        prev = col;
                        converged = true;
                    }
                }
                let diff: Vec<f64> = jc.iter().zip(&prev).map(|(a, b)| a - b).collect();
                let err = norm(&diff);
                let bound = 1e-5 * norm(&prev).max(1e-12);
                let pass = converged && err <= bound;
                all_pass &= pass;
                cols.push(json!({"id": p.params[p.est[k]].id, "error": err, "fd_norm": norm(&prev),
                                 "rel": err / norm(&prev).max(1e-12), "h": h, "halvings": halvings,
                                 "fd_converged": converged, "pass": pass,
                                 "fd_noise_floor": noise_floor.map(|(c, hf)| json!({"change": c, "h": hf})), "trace_h_change": trace}));
            }
            let worst = cols.iter().map(|c| c["rel"].as_f64().unwrap()).fold(0.0f64, f64::max);
            println!(
                "{}",
                json!({"pass": all_pass, "worst_rel": worst, "columns": cols, "n_x": n, "n_residuals": m,
                       "jacobian_seconds": secs, "rtol": o.rtol, "atol": o.atol, "fd_rtol": fdo.rtol, "newton_tol": o.newton_tol, "fd_newton_tol": fdo.newton_tol,
                       "fd_atol": fdo.atol, "method": o.method.name()})
            );
        }
        _ => fail("mode: eval | fit | timing | jaccheck | import"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// invented: A' = -k A, A(0) = u (a condition's value), observables A (lin, σ estimated) and A (log), one normal
    /// prior on ln k
    fn document() -> String {
        let meas: Vec<Value> = [(0.5, "c1"), (1.0, "c2"), (2.0, "c1"), (3.0, "c2")]
            .iter()
            .flat_map(|&(t, c)| {
                [
                    json!({"observable": "a", "time": t, "value": 1.1, "condition": c}),
                    json!({"observable": "b", "time": t, "value": 0.7, "condition": c}),
                ]
            })
            .collect();
        json!({"format": "phoskintime-core-problem/1", "source": {},
            "model": {"format": "phoskintime-core-model/1", "id": "d", "source": {"sbml_sha256": "0"},
                "constants": [{"id": "k", "value": 1.0}, {"id": "s", "value": 0.1}, {"id": "u", "value": 2.0}],
                "discrete": [], "states": [{"id": "A", "initial": 0.0}], "assignments": [], "initial_assignments": [{"target": "A", "math": "u"}],
                "reactions": [{"id": "r", "rate": ["*", "k", "A"], "stoichiometry": [["A", -1]]}],
                "rate_rules": [], "events": [],
                "observables": [
                    {"id": "a", "math": "A", "transformation": "lin", "noise": "s", "distribution": "normal"},
                    {"id": "b", "math": "A", "transformation": "log", "noise": 0.2, "distribution": "normal"}],
                "breakpoints": []},
            "parameters": [
                {"id": "k", "scale": "log", "lower": 0.01, "upper": 10.0, "nominal": 0.5, "estimate": true,
                 "prior": {"type": "parameterScaleNormal", "parameters": [0.0, 1.0]}, "init_prior": null},
                {"id": "s", "scale": "log10", "lower": 0.001, "upper": 10.0, "nominal": 0.3, "estimate": true,
                 "prior": null, "init_prior": null}],
            "conditions": [{"id": "c1", "constants": {"u": 2.0}}, {"id": "c2", "constants": {"u": 1.0}}],
            "measurements": meas, "t0": 0.0})
        .to_string()
    }

    fn tight() -> SimOptions {
        SimOptions { rtol: 1e-11, atol: 1e-13, method: Method::KenCarp5, ..Default::default() }
    }

    #[test]
    fn simulations_are_the_closed_form_in_measurement_order() {
        let text = document();
        let p = Problem::from_json(&text).unwrap();
        let x = p.x_nominal();
        let s = simulations(&p, &text, &x, &tight()).unwrap();
        assert_eq!(s.len(), 8);
        for (i, m) in s.iter().enumerate() {
            let (t, c) = [(0.5, "c1"), (1.0, "c2"), (2.0, "c1"), (3.0, "c2")][i / 2];
            let u = if c == "c1" { 2.0 } else { 1.0 };
            assert_eq!(m["condition"], c);
            assert_eq!(m["time"].as_f64(), Some(t));
            assert_eq!(m["observable"], ["a", "b"][i % 2]);
            let want = u * (-0.5_f64 * t).exp();
            assert!((m["simulation"].as_f64().unwrap() - want).abs() < 1e-8);
            let sigma = [0.3, 0.2][i % 2];
            assert!((m["sigma"].as_f64().unwrap() - sigma).abs() < 1e-12);
        }
    }

    #[test]
    fn gradient_is_that_of_nll() {
        let p = Problem::from_json(&document()).unwrap();
        let x = vec![(0.7f64).ln(), (0.4f64).log10()];
        let (g, nll, held) = gradient(&p, &x, &tight()).unwrap();
        assert_eq!(held, 0);
        assert!((nll - p.evaluate(&x, &tight()).unwrap().nll).abs() < 1e-7 * nll.abs());
        for k in 0..p.n_x() {
            let h = 1e-5;
            let at = |d: f64| {
                let mut y = x.clone();
                y[k] += d;
                p.evaluate(&y, &tight()).unwrap().nll
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            assert!((g[k] - fd).abs() <= 1e-5 * fd.abs().max(1.0), "{k}: {} against {fd}", g[k]);
        }
    }
}
