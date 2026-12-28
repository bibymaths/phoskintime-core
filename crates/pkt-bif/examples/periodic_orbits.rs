//! Branches of periodic orbits (limit cycles), by orthogonal collocation:
//! grown from a Hopf point, stepped one orbit at a time with their Floquet
//! multipliers, and reached instead from a simulated trajectory.
//!
//! The Brusselator (see the `equilibria` example) has a supercritical Hopf
//! point at B = 1 + A^2 = 2 with omega = A = 1: a stable cycle of period
//! 2 pi / omega = 6.2832 is born there and grows as B increases. A stable
//! cycle has one Floquet multiplier exactly 1 (the trivial one, along the
//! orbit) and the rest inside the unit circle.
//!
//! Run with `cargo run --example periodic_orbits`.

use pkt_bif::collocation::start_cycle_branch_at_hopf;
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions};
use pkt_bif::run::{CycleRun, CycleSeed, EquilibriumRun};
use pkt_bif::test_problems::Brusselator;
use pkt_bif::types::{BifurcationKind, StepResult};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a = 1.0;
    let options = ContinuationOptions { parameter_min: 1.0, parameter_max: 3.0, ..Default::default() };

    // 1. Find the Hopf point on the equilibrium branch.
    let equilibria = EquilibriumRun {
        problem: &Brusselator,
        model_name: "brusselator".into(),
        model_source: "test_problems::Brusselator".into(),
        lambda0: vec![a, 1.5],
        active: 1,
        u0: Brusselator::equilibrium(a, 1.5).to_vec(),
        direction: 1,
        options: options.clone(),
    }
    .run()?;
    let hopf = equilibria.branches.iter().flat_map(|b| &b.bifurcations).find(|b| b.kind == BifurcationKind::Hopf).ok_or("no Hopf point")?;
    println!("Hopf point at B = {:.8}, omega = {:.8}", hopf.point.lambda[1], hopf.normal_form.get_or("omega", 0.0));

    // 2. Grow the cycles out of it, one orbit per step: 20 mesh intervals,
    // 4 collocation points each. The branch starts AT the Hopf point (the
    // orbit of zero amplitude) with the predicted orbit's shape as its
    // tangent; a Hopf point is the end of a cycle branch, so there is one.
    let (curve, x0, tangent) = start_cycle_branch_at_hopf(&Brusselator, &hopf.point, 1, 20, 4)?;
    let mut engine = ContinuationEngine::new(&curve, ContinuationOptions { max_points: 40, ..options.clone() });
    engine.initialise_with_tangent(&x0, &tangent)?;
    println!("\n{:>8} {:>9} {:>10}   Floquet multipliers |mu|", "B", "period", "X range");
    while engine.step() == StepResult::Ok {
        let p = engine.branch().points.last().unwrap();
        if engine.branch().points.len() % 5 != 0 {
            continue;
        }
        let (multipliers, _) = curve.multipliers_at(engine.current_x())?;
        let moduli: Vec<String> = multipliers.iter().map(|m| format!("{:.6}", m.modulus())).collect();
        println!("{:8.4} {:9.5} {:10.5}   {}", p.lambda[1], p.period, p.u_max[0] - p.u_min[0], moduli.join("  "));
    }
    println!("(the period starts at 2 pi / omega = {:.5})", 2.0 * std::f64::consts::PI);

    // 3. The same cycles reached from a simulated trajectory instead: no Hopf
    // point needed. Integrate at B = 2.5 from near the equilibrium onto the
    // attracting cycle, then continue that orbit both ways.
    let from_trajectory = CycleRun {
        problem: &Brusselator,
        model_name: "brusselator".into(),
        model_source: "test_problems::Brusselator".into(),
        lambda0: vec![a, 2.5],
        active: 1,
        u0: vec![1.2, 2.5],
        direction: 0,
        seed: CycleSeed::Trajectory { at: None, start: None, settle: 200.0, search: 30.0, step: 1e-3 },
        intervals: 20,
        coll_points: 4,
        options: options.clone(),
        cycle_max_points: Some(40),
    }
    .run()?;
    println!("\nfrom a trajectory at B = 2.5:");
    for b in &from_trajectory.branches {
        let (first, last) = (&b.points[0], b.points.last().unwrap());
        println!(
            "  branch {}: {} orbits, B {:.4} -> {:.4}, period {:.5} -> {:.5}",
            b.id,
            b.points.len(),
            first.lambda[1],
            last.lambda[1],
            first.period,
            last.period
        );
    }
    Ok(())
}
