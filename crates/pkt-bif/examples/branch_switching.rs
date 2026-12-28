//! Switching branches at a branch point, on your own equations.
//!
//! PP2, AUTO's predator-prey demo (also `models/pp2.ant`), hand-coded here
//! as a `BifurcationProblem`:
//!
//! ```text
//! fish'   = p2 fish (1 - fish) - fish sharks - p1 (1 - exp(-p3 fish))
//! sharks' = -sharks + p4 fish sharks           p2 = 3, p3 = 5, p4 = 3
//! ```
//!
//! The origin is an equilibrium for every p1 (the trivial branch). At
//! p1 = p2/p3 = 0.6 the fish-only branch (sharks = 0) crosses it: a branch
//! point. `run_switching` continues the trivial branch both ways, then
//! switches at each branch point onto the other branch and follows that
//! both ways too. The fish-only branch carries a fold at p1 = 0.8329293 and
//! a second branch point at p1 = (2/3)/(1 - exp(-5/3)) = 0.8219043, where
//! the coexistence branch leaves (see the `diagram` example for following
//! that one too).
//!
//! Run with `cargo run --example branch_switching`.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::EquilibriumRun;

struct Pp2;

const P2: f64 = 3.0;
const P3: f64 = 5.0;
const P4: f64 = 3.0;

impl BifurcationProblem for Pp2 {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        let (fish, sharks, p1) = (u[0], u[1], p[0]);
        r[0] = P2 * fish * (1.0 - fish) - fish * sharks - p1 * (1.0 - (-P3 * fish).exp());
        r[1] = -sharks + P4 * fish * sharks;
    }
    // The Jacobian is optional in spirit (finite differences would do), but
    // an exact one is cheap here and makes everything downstream sharper.
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        let (fish, sharks, p1) = (u[0], u[1], p[0]);
        *j = Matrix::from_row_major(
            2,
            2,
            &[P2 * (1.0 - 2.0 * fish) - sharks - p1 * P3 * (-P3 * fish).exp(), -fish, P4 * sharks, -1.0 + P4 * fish],
        );
    }
    fn state_name(&self, i: usize) -> String {
        ["fish", "sharks"][i].to_owned()
    }
    fn parameter_name(&self, _k: usize) -> String {
        "p1".to_owned()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let run = EquilibriumRun {
        problem: &Pp2,
        model_name: "pp2".into(),
        model_source: "examples/branch_switching.rs".into(),
        lambda0: vec![0.0],
        active: 0,
        u0: vec![0.0, 0.0], // the origin: the trivial branch
        direction: 0,       // both ways
        options: ContinuationOptions { parameter_min: 0.0, parameter_max: 1.0, initial_step: 0.01, max_step: 0.02, max_points: 600, ..Default::default() },
    }
    .run_switching()?;

    for b in &run.branches {
        let origin = match b.parent_id {
            Some(parent) => format!("from the branch point on branch {parent}"),
            None => "a root".to_owned(),
        };
        let (first, last) = (&b.points[0], b.points.last().unwrap());
        println!(
            "branch {} ({origin}): {} points, p1 {:.4} -> {:.4}, fish {:.4} -> {:.4}",
            b.id,
            b.points.len(),
            first.lambda[0],
            last.lambda[0],
            first.u[0],
            last.u[0]
        );
        for i in &b.bifurcations {
            println!("    {:<4} p1 = {:.10}   fish = {:+.6}", i.kind.abbreviation(), i.point.lambda[0], i.point.u[0]);
        }
    }
    println!("\nclosed forms: BP 0.6 (trivial, fish-only), NS0 0.4 (a neutral saddle, not a Hopf),");
    println!("              BP {:.10} and LP 0.8329293222 (fish-only)", (2.0 / 3.0) / (1.0 - (-5.0f64 / 3.0).exp()));
    println!("{}", run.meta.message);
    Ok(())
}
