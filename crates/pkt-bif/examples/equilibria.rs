//! A branch of equilibria, stepped one point at a time, with its stability
//! and the Hopf point on it: what a front end does to draw a branch as it
//! grows.
//!
//! The Brusselator (`test_problems::Brusselator`, parameters [A, B]):
//!
//! ```text
//! dX/dt = A - (B + 1) X + X^2 Y
//! dY/dt = B X - X^2 Y
//! ```
//!
//! Its equilibrium is (A, B/A) for every B, it loses stability at a Hopf
//! point at B = 1 + A^2 with frequency omega = A, and the first Lyapunov
//! coefficient there is l1 = -1/2: supercritical, a stable limit cycle is
//! born. All of that is known exactly, so the output can be checked by eye.
//!
//! Run with `cargo run --example equilibria`.

use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions};
use pkt_bif::equilibrium::EquilibriumCurve;
use pkt_bif::test_problems::Brusselator;
use pkt_bif::types::{BifurcationKind, StepResult};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (a, b0) = (1.0, 1.0);
    // Continue in B (parameter index 1) from 1 to 3.
    let options = ContinuationOptions { parameter_min: 1.0, parameter_max: 3.0, max_step: 0.05, ..Default::default() };
    let curve = EquilibriumCurve::new(Brusselator, &[a, b0], 1, &options)?;
    let x0 = curve.pack(&Brusselator::equilibrium(a, b0), b0);
    let mut engine = ContinuationEngine::new(curve, options);
    engine.initialise(&x0, 1)?; // +1: increasing B

    // One point per step: a user interface would draw each as it arrives,
    // and could stop at any time.
    println!("{:>8} {:>10} {:>10}  unstable", "B", "X", "Y");
    let mut last_unstable = None;
    while engine.step() == StepResult::Ok {
        let p = engine.branch().points.last().unwrap();
        if last_unstable != Some(p.unstable_dim) || engine.branch().points.len() % 8 == 0 {
            println!("{:8.4} {:10.6} {:10.6}  {}", p.lambda[1], p.u[0], p.u[1], p.unstable_dim);
            last_unstable = Some(p.unstable_dim);
        }
    }
    let branch = engine.branch();
    println!("{} points, ended by {}", branch.points.len(), branch.termination.as_str());

    // The bifurcations found along the way, located by bisection, with their
    // normal-form coefficients and classification.
    for b in &branch.bifurcations {
        println!("\n{} at B = {:.10}: {}", b.kind.abbreviation(), b.point.lambda[1], b.detail);
        println!("  classified {} (confidence: {})", b.classification.as_str(), b.confidence.as_str());
        for (name, value) in b.normal_form.iter() {
            println!("  {name:>12} = {value:.8}");
        }
        if b.kind == BifurcationKind::Hopf {
            println!(
                "  known exactly: B = 1 + A^2 = {}, omega = A = {}, l1 = -1/2",
                Brusselator::hopf_b(a),
                Brusselator::hopf_omega(a)
            );
        }
    }
    Ok(())
}
