//! The residuals and the Jacobian of a problem at x from the Rust API, called as `pktcore eval` calls it
//! (`Problem::from_json`, `Problem::evaluate`, `Problem::jacobian_auto`; the options of `pktcore eval`: rtol 1e-8,
//! atol 1e-8, KenCarp5 unless given), printed as JSON. `pktcore eval` prints the objective terms only; the Python
//! tests (`python/tests`) compare the bindings' residuals and Jacobian with this, bit for bit (serde_json prints
//! every f64 so that it parses back to the same bits).
//!
//! `cargo build --release --example pktpy_dump` in `crates/pkt-py` (a workspace of its own; `PYO3_PYTHON` names a
//! Python >= 3.11), then
//! `crates/pkt-py/target/release/examples/pktpy_dump <problem.json> --x '[...]' [--rtol f] [--atol f] [--method name]`.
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
    let x: Vec<f64> = match arg(&args, "--x") {
        Some(s) => serde_json::from_str(s).expect("--x: a JSON list"),
        None => p.x_nominal(),
    };
    let f = |k: &str, d: f64| arg(&args, k).map(|s| s.parse().expect("a number")).unwrap_or(d);
    let o = SimOptions {
        rtol: f("--rtol", 1e-8),
        atol: f("--atol", 1e-8),
        method: arg(&args, "--method").map(|m| Method::from_name(m).expect("method")).unwrap_or(Method::KenCarp5),
        // the fit default, as `pktcore eval` and the bindings take it (3e-2 since 2026-12-27)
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
