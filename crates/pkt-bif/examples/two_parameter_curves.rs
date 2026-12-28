//! Folds and Hopf points followed in two parameters, and the
//! codimension-2 points on them.
//!
//! MatCont's catalytic oscillator (MatCont manual, August 2019, sections
//! 8.1.5 and 8.2.5), hand-coded:
//!
//! ```text
//! x' = 2 q1 z^2 - 2 q5 x^2 - q3 x y
//! y' = q2 z - q6 y - q3 x y            z = 1 - x - y - s
//! s' = q4 z - k q4 s
//! ```
//!
//! `CurveRun` continues the equilibrium branch in q2 until a fold (or a Hopf
//! point) turns up, then follows that point in (q2, k) both ways. Along the
//! fold curve it finds a cusp (CP) and two Bogdanov-Takens points (BT);
//! along the Hopf curve two generalised Hopf points (GH) and the same two BT.
//! MatCont prints CP at (q2, k) = (1.006408, 0.355991), BT at
//! (1.417627, 0.971397) and (1.161199, 0.722340), GH at (0.891319, 0.232487)
//! and (0.924255, 0.305879); this library agrees to all six printed decimals
//! (`tests/matcont.rs`).
//!
//! Run with `cargo run --example two_parameter_curves`.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::{CurveKind, CurveRun};

struct CatalyticOscillator;

const Q2: usize = 1;
const K: usize = 6;

impl BifurcationProblem for CatalyticOscillator {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        7
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        let (x, y, s) = (u[0], u[1], u[2]);
        let (q1, q2, q3, q4, q5, q6, k) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let z = 1.0 - x - y - s;
        r[0] = 2.0 * q1 * z * z - 2.0 * q5 * x * x - q3 * x * y;
        r[1] = q2 * z - q6 * y - q3 * x * y;
        r[2] = q4 * z - k * q4 * s;
    }
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        let (x, y, s) = (u[0], u[1], u[2]);
        let (q1, q2, q3, q4, q5, q6, k) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
        let z = 1.0 - x - y - s;
        let dz = -4.0 * q1 * z; // z depends on x, y and s, each with slope -1
        *j = Matrix::from_row_major(
            3,
            3,
            &[dz - 4.0 * q5 * x - q3 * y, dz - q3 * x, dz, -q2 - q3 * y, -q2 - q6 - q3 * x, -q2, -q4, -q4, -q4 - k * q4],
        );
    }
    fn state_name(&self, i: usize) -> String {
        ["x", "y", "s"][i].to_owned()
    }
    fn parameter_name(&self, k: usize) -> String {
        ["q1", "q2", "q3", "q4", "q5", "q6", "k"][k].to_owned()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = ContinuationOptions { parameter_min: 0.8, parameter_max: 2.3, max_step: 0.025, ..Default::default() };
    for (kind, options) in [
        // Bounded in q2 only: the fold curve runs off to large k, so it is
        // capped by its point count.
        (CurveKind::Fold, ContinuationOptions { max_points: 300, ..base.clone() }),
        (CurveKind::Hopf, ContinuationOptions { max_step: 0.1, max_points: 400, ..base.clone() }),
    ] {
        let run = CurveRun {
            problem: &CatalyticOscillator,
            model_name: "catalytic oscillator".into(),
            model_source: "examples/two_parameter_curves.rs".into(),
            lambda0: vec![2.5, 2.204678, 10.0, 0.0675, 1.0, 0.1, 0.4],
            active: Q2,
            second: K,
            u0: vec![0.001137, 0.891483, 0.062345],
            direction: 0,
            kind,
            switch: false,
            options,
        };
        // The search and the curve can be done in two steps, so a front end
        // can let the user pick the starting point instead.
        let seed = run.find_seed()?;
        println!("{} curve, seeded from the {} at q2 = {:.6}", kind.as_str(), seed.kind.abbreviation(), seed.point.lambda[Q2]);
        let result = run.run_from(&seed)?;
        for b in &result.branches {
            println!("  direction {}: {} points", b.id, b.points.len());
            for i in &b.bifurcations {
                let coefficients: Vec<String> = i.normal_form.iter().map(|(n, v)| format!("{n} = {v:.6}")).collect();
                println!("    {:<3} q2 = {:.6}, k = {:.6}   {}", i.kind.abbreviation(), i.point.lambda[Q2], i.point.lambda[K], coefficients.join(", "));
            }
        }
    }
    Ok(())
}
