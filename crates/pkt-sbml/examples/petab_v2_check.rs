//! The v2 import against the v1 import of the same problem (ACCEPTANCE.md, "PEtab v2 import", N): the negative
//! log-likelihood and the gradient at the nominal parameters, the gradient as one column mapped to the v1
//! parameter scales. A v2 parameter `log10_<id>` / `log_<id>` is the v1 parameter `<id>`.
//!
//!     cargo run --release -p pkt-sbml --example petab_v2_check -- <v1 directory> <v2 directory>
//!
//! One line: PASS / FAIL with the deviations, or REFUSED / ERROR with the reason. With one directory: its negative
//! log-likelihood.

use pkt_problem::problem::{Problem, Scale};
use pkt_sbml::json::dumps;
use pkt_sim::solver::SimOptions;

fn load(dir: &str) -> Result<Problem, String> {
    let doc = pkt_sbml::from_petab(dir).map_err(|e| format!("import: {e}"))?;
    Problem::from_json(&dumps(&doc)).map_err(|e| format!("load: {e}"))
}

fn options() -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-10, method: pkt_sim::rk::Method::KenCarp5, ..SimOptions::default() }
}

/// nll and the gradient of the least-squares cost at the nominal parameters, on the problem's own scales.
fn eval(p: &Problem) -> Result<(f64, Vec<f64>), String> {
    let o = options();
    let (e, j) = p.jacobian_auto(&p.x_nominal(), &o).map_err(|e| format!("evaluate: {e}"))?;
    let n = p.n_x();
    Ok((e.nll, (0..n).map(|k| e.residuals.iter().enumerate().map(|(i, r)| j[i * n + k] * r).sum()).collect()))
}

fn run(d1: &str, d2: &str) -> Result<String, String> {
    let (p1, p2) = (load(d1).map_err(|e| format!("v1 {e}"))?, load(d2).map_err(|e| format!("v2 {e}"))?);
    let (n1, g1) = eval(&p1).map_err(|e| format!("v1 {e}"))?;
    let (n2, g2) = eval(&p2).map_err(|e| format!("v2 {e}"))?;
    if p1.n_x() != p2.n_x() {
        return Err(format!("{} v1 and {} v2 estimated parameters", p1.n_x(), p2.n_x()));
    }
    let (x1, x2) = (p1.x_nominal(), p2.x_nominal());
    let mut mapped = vec![0.0; p1.n_x()];
    for (k1, &i) in p1.est.iter().enumerate() {
        let q = &p1.params[i];
        let theta = q.scale.unscale(x1[k1]);
        let (k2, dx2) = p2
            .est
            .iter()
            .enumerate()
            .find_map(|(k2, &j)| {
                let id = &p2.params[j].id;
                // d x2 / d theta
                if *id == q.id {
                    assert!(p2.params[j].scale == Scale::Lin);
                    Some((k2, 1.0))
                } else if *id == format!("log10_{}", q.id) {
                    Some((k2, 1.0 / (theta * std::f64::consts::LN_10)))
                } else if *id == format!("log_{}", q.id) {
                    Some((k2, 1.0 / theta))
                } else {
                    None
                }
            })
            .ok_or_else(|| format!("no v2 parameter for {}", q.id))?;
        if x2[k2] != x1[k1] && dx2 == 1.0 && (x2[k2] - theta).abs() > 1e-12 * theta.abs() {
            return Err(format!("{}: nominal {} (v2) and {theta} (v1)", q.id, x2[k2]));
        }
        mapped[k1] = g2[k2] * dx2 * q.scale.dunscale(x1[k1]);
    }
    let dn = (n2 - n1).abs() / n1.abs().max(1e-300);
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|a| a * a).sum::<f64>().sqrt();
    let num = norm(&mut mapped.iter().zip(&g1).map(|(a, b)| a - b));
    let dg = num / norm(&mut g1.iter().copied()).max(1e-12);
    let ok = dn <= 1e-6 && dg <= 1e-5;
    Ok(format!("{} nll_v1={n1:.12e} nll_rel={dn:.2e} grad_rel={dg:.2e} n_x={}", if ok { "PASS" } else { "FAIL" }, p1.n_x()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if let [_, d] = a.as_slice() {
        // one directory: its objective at the nominal parameters
        match load(d).and_then(|p| p.evaluate(&p.x_nominal(), &options()).map_err(|e| format!("evaluate: {e}"))) {
            Ok(e) => println!("nll={:.12e}", e.nll),
            Err(e) => println!("REFUSED_OR_ERROR {e}"),
        }
        return;
    }
    let [_, d1, d2] = a.as_slice() else { panic!("usage: petab_v2_check <v1 directory> [<v2 directory>]") };
    match run(d1, d2) {
        Ok(line) => println!("{line}"),
        Err(e) => println!("REFUSED_OR_ERROR {e}"),
    }
}
