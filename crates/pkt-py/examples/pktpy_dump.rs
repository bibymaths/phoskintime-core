//! The residuals and the Jacobian of a problem at x from the Rust API, called as `pktcore eval` calls it
//! (`Problem::from_json`, `Problem::evaluate`, `Problem::jacobian_auto`; the options of `pktcore eval`: rtol 1e-8,
//! atol 1e-8, KenCarp5 unless given), printed as JSON. `pktcore eval` prints the objective terms only; the Python
//! tests (`python/tests`) compare the bindings' residuals and Jacobian with this, bit for bit (serde_json prints
//! every f64 so that it parses back to the same bits).
//!
//! `cargo build --release --example pktpy_dump` in `crates/pkt-py` (a workspace of its own; `PYO3_PYTHON` names a
//! Python >= 3.11), then
//! `crates/pkt-py/target/release/examples/pktpy_dump <problem.json> --x '[...]' [--rtol f] [--atol f] [--method name]`.
//! `pktpy_dump <problem.json> --profile '{"x_ref": [...], "indices": [...], "cost_ref": f, "threshold": f, "factor": f,
//! ...settings}'` runs `pktcore::profile::profile` instead (settings left out: `ProfileSettings::default()`); floats
//! are printed as the hex of their bits (NaN included), and `intervals` is `ProfileResult::interval` per index.
//!
//! Output: `{"residuals": [...], "jacobian": [[...] per residual], "data_cost", "prior_cost", "cost", "nll"}`.
use pktcore::problem::Problem;
use pktcore::rk::Method;
use pktcore::SimOptions;
use serde_json::json;

fn arg<'a>(args: &'a [String], k: &str) -> Option<&'a str> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).map(String::as_str)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: pktpy_dump <problem.json> --x '[...]'");
    let p = Problem::from_json(&std::fs::read_to_string(path).expect("read problem")).expect("problem");
    if let Some(s) = arg(&args, "--profile") {
        return profile_dump(&p, s);
    }
    let x: Vec<f64> = match arg(&args, "--x") {
        Some(s) => serde_json::from_str(s).expect("--x: a JSON list"),
        None => p.x_nominal(),
    };
    let f = |k: &str, d: f64| arg(&args, k).map(|s| s.parse().expect("a number")).unwrap_or(d);
    let o = SimOptions {
        rtol: f("--rtol", 1e-8),
        atol: f("--atol", 1e-8),
        method: arg(&args, "--method").map(|m| Method::from_name(m).expect("method")).unwrap_or(Method::KenCarp5),
        // the fit default, as `pktcore eval` and the bindings take it (1e-3)
        newton_tol: f("--newton-tol", pktcore::fit::FitOptions::default().sim.newton_tol),
        ..Default::default()
    };
    let e = p.evaluate(&x, &o).expect("evaluate");
    let (_, j) = p.jacobian_auto(&x, &o).expect("jacobian");
    let n = p.n_x();
    let rows: Vec<&[f64]> = if n == 0 { vec![] } else { j.chunks(n).collect() };
    println!(
        "{}",
        json!({"residuals": e.residuals, "jacobian": rows, "data_cost": e.data_cost, "prior_cost": e.prior_cost,
               "cost": e.cost(), "nll": e.nll})
    );
}

/// `--profile`: the Rust profile walk with the given settings, every float as the hex of its bits.
fn profile_dump(p: &Problem, spec: &str) {
    use pktcore::profile::{profile, ProfilePoint, ProfileSettings};
    let v: serde_json::Value = serde_json::from_str(spec).expect("--profile: a JSON object");
    let floats = |k: &str| -> Vec<f64> { v[k].as_array().expect(k).iter().map(|a| a.as_f64().expect(k)).collect() };
    let num = |k: &str| v[k].as_f64().expect(k);
    let mut s = ProfileSettings::default();
    let get = |k: &str, d: f64| v.get(k).map_or(d, |a| a.as_f64().expect("a number"));
    let count = |k: &str, d: usize| v.get(k).map_or(d, |a| a.as_u64().expect("a count") as usize);
    s.restarts = count("restarts", s.restarts);
    if v.get("jitter").is_some() {
        s.jitter = floats("jitter");
    }
    s.initial_step = get("initial_step", s.initial_step);
    s.min_step = get("min_step", s.min_step);
    s.max_step = get("max_step", s.max_step);
    s.step_factor = get("step_factor", s.step_factor);
    s.max_cost_fraction = get("max_cost_fraction", s.max_cost_fraction);
    s.max_points = count("max_points", s.max_points);
    s.seed = count("seed", s.seed as usize) as u64;
    s.predictor = v.get("predictor").map_or(s.predictor, |a| a.as_bool().expect("predictor"));
    s.agree_fraction = get("agree_fraction", s.agree_fraction);
    s.jump_tolerance = get("jump_tolerance", s.jump_tolerance);
    s.threads = count("threads", s.threads);
    let x_ref = floats("x_ref");
    let indices: Vec<usize> = floats("indices").iter().map(|&i| i as usize).collect();
    let abort_below = v.get("abort_below").and_then(serde_json::Value::as_f64);
    let threshold = num("threshold");
    let r = profile(p, &x_ref, &indices, num("cost_ref"), threshold, num("factor"), abort_below, &s).expect("profile");
    let h = |f: f64| format!("{:016x}", f.to_bits());
    let point = |q: &ProfilePoint| {
        json!({"index": q.index, "side": format!("{:?}", q.side), "value": h(q.value),
               "x": q.x.iter().map(|&a| h(a)).collect::<Vec<_>>(), "cost": h(q.cost), "delta": h(q.delta), "ok": q.ok,
               "step_number": q.step_number, "best_restart": q.best_restart, "n_failed": q.n_failed,
               "n_agree": q.n_agree, "jump": h(q.jump), "predictor_error": h(q.predictor_error),
               "branch_jump": q.branch_jump})
    };
    let intervals: Vec<_> = indices
        .iter()
        .map(|&i| {
            let (lo, hi) = r.interval(i, x_ref[i], threshold);
            json!([i, lo.map(h), hi.map(h)])
        })
        .collect();
    println!(
        "{}",
        json!({"points": r.points.iter().map(point).collect::<Vec<_>>(),
               "stops": r.stopped.iter().map(|&(i, side, why)| json!([i, format!("{side:?}"), format!("{why:?}")])).collect::<Vec<_>>(),
               "beat": r.beat.as_ref().map(point), "n_refits": r.n_refits, "unresolved": r.unresolved,
               "branch_jumps": r.branch_jumps, "intervals": intervals})
    );
}
