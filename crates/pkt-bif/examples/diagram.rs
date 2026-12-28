//! The automatic bifurcation diagram: every branch through every branch
//! point to a chosen depth, with the periodic orbits from each Hopf point,
//! stepped the way a front end would step it (drawing as it grows, able to
//! stop at any time), then written as `bifurcata/1` JSON.
//!
//! PP2 (see the `branch_switching` example, and `models/pp2.ant`): the
//! trivial branch sheds the fish-only branch at p1 = 0.6, which sheds the
//! coexistence branch at p1 = 0.8219, which carries a supercritical Hopf
//! point at p1 = 0.6716 with its cycles. Three levels deep, six branches of
//! equilibria plus one of cycles. The diagram recognises a branch point it
//! has already explored (the fish-only branch finds the one at 0.6 again
//! from the other side) and closes.
//!
//! Run with `cargo run --example diagram`.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::diagram::{DiagramOptions, DiagramStatus};
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::DiagramRun;
use pkt_bif::serialise::{SerialiseOptions, run_to_json_string};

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
    let options = ContinuationOptions { parameter_min: 0.0, parameter_max: 1.0, initial_step: 0.01, max_step: 0.02, max_points: 600, ..Default::default() };
    let run = DiagramRun {
        problem: &Pp2,
        model_name: "pp2".into(),
        model_source: "examples/diagram.rs".into(),
        lambda0: vec![0.0],
        active: 0,
        u0: vec![0.0, 0.0],
        options: options.clone(),
        // Delphi's defaults: depth 3, at most 32 branches and 20000 points;
        // cycles from Hopf points on their own budgets.
        diagram: DiagramOptions { max_depth: 3, follow_cycles: true, ..Default::default() },
    };

    // Step it: one continuation step per call. A front end would draw
    // `current_branch()`'s newest point here, and could call `interrupt()`
    // (keeping the branch being traced) when its user, or its clock, says so.
    let mut diagram = run.start()?;
    let mut steps = 0;
    let mut announced = None;
    while diagram.step() == DiagramStatus::Running {
        steps += 1;
        if let Some(branch) = diagram.current_branch()
            && announced != Some(branch.id)
        {
            let what = if diagram.current_is_cycle() { "periodic orbits" } else { "equilibria" };
            println!("tracing branch {} ({what}), {} queued", branch.id, diagram.queued());
            announced = Some(branch.id);
        }
    }
    println!("{steps} steps: {} ({})\n", diagram.status().as_str(), diagram.detail());

    // `finish` packages it like every other run: owned branches and metadata.
    let cycle_ids = diagram.cycle_branch_ids().to_vec();
    let result = run.finish(diagram)?;
    for b in &result.branches {
        let from = match (b.parent_id, b.origin_bifurcation_id) {
            (Some(parent), Some(origin)) => {
                let at = result.branches[parent].bifurcations.iter().find(|i| i.id == origin).unwrap();
                format!("from the {} at p1 = {:.4} on branch {parent}", at.kind.abbreviation(), at.point.lambda[0])
            }
            _ => "a root".to_owned(),
        };
        let what = if cycle_ids.contains(&b.id) { "cycles" } else { "equilibria" };
        let found: Vec<String> = b.bifurcations.iter().map(|i| format!("{} {:.6}", i.kind.abbreviation(), i.point.lambda[0])).collect();
        println!("branch {} ({what}, {from}): {} points  [{}]", b.id, b.points.len(), found.join(", "));
    }

    let json = run_to_json_string(&result.branches, &result.meta, &options, &SerialiseOptions::default());
    let path = std::env::temp_dir().join("pp2_diagram.json");
    std::fs::write(&path, json)?;
    println!("\nwritten to {} (exit code {}: {})", path.display(), result.meta.exit_code, result.meta.message);
    Ok(())
}
