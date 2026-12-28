//! A bifurcation of cycles followed in two parameters: the fold of cycles
//! (LPC) of the fast Morris-Lecar equations (MatCont manual, August 2019,
//! section 8.4.4, `MLfast`), hand-coded.
//!
//! `CycleCurveRun` grows the cycle branch from the Hopf point (as the
//! `periodic_orbits` example does), takes the first fold of cycles on it,
//! and follows it in (y, z) both ways, by an extended system that carries
//! the null vector along the orbit. MatCont locates that fold at
//! y = 8.456948e-2 with period 4.222012 and normal-form coefficient
//! b = -0.2334578; this library agrees to the printed digits
//! (`tests/matcont_cycles.rs`). `CycleCurveKind::PeriodDoubling` and
//! `NeimarkSacker` follow the other two bifurcations of cycles the same way.
//!
//! Run with `cargo run --example cycle_curves` (a few seconds).

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::cycle_codim2::CycleCurveKind;
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::{CycleCurveRun, CycleRun, CycleSeed};

/// States [v, w], parameters [y, z].
struct MorrisLecarFast;

impl BifurcationProblem for MorrisLecarFast {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], p: &[f64], r: &mut [f64]) {
        let (v, w, y, z) = (u[0], u[1], p[0], p[1]);
        let m_inf = (1.0 + ((v + 0.01) / 0.15).tanh()) / 2.0;
        let w_inf = (1.0 + ((v - z) / 0.145).tanh()) / 2.0;
        let tau = ((v - 0.1) / 0.29).cosh();
        r[0] = y - 0.5 * (v + 0.5) - 2.0 * w * (v + 0.7) - m_inf * (v - 1.0);
        r[1] = 1.15 * (w_inf - w) * tau;
    }
    fn jacobian(&self, u: &[f64], p: &[f64], j: &mut Matrix) {
        let (v, w, z) = (u[0], u[1], p[1]);
        let tm = ((v + 0.01) / 0.15).tanh();
        let tw = ((v - z) / 0.145).tanh();
        let (m_inf, dm) = ((1.0 + tm) / 2.0, (1.0 - tm * tm) / (2.0 * 0.15));
        let (w_inf, dw) = ((1.0 + tw) / 2.0, (1.0 - tw * tw) / (2.0 * 0.145));
        let (tau, dtau) = (((v - 0.1) / 0.29).cosh(), ((v - 0.1) / 0.29).sinh() / 0.29);
        *j = Matrix::from_row_major(
            2,
            2,
            &[-0.5 - 2.0 * w - dm * (v - 1.0) - m_inf, -2.0 * (v + 0.7), 1.15 * (dw * tau + (w_inf - w) * dtau), -1.15 * tau],
        );
    }
    fn state_name(&self, i: usize) -> String {
        ["v", "w"][i].to_owned()
    }
    fn parameter_name(&self, k: usize) -> String {
        ["y", "z"][k].to_owned()
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cycles = CycleRun {
        problem: &MorrisLecarFast,
        model_name: "MLfast".into(),
        model_source: "examples/cycle_curves.rs".into(),
        lambda0: vec![0.11047, 0.1],
        active: 0,
        u0: vec![0.047222, 0.32564], // the equilibrium at y = 0.11047
        direction: 0,
        seed: CycleSeed::Hopf,
        intervals: 30,
        coll_points: 4,
        options: ContinuationOptions { parameter_min: -0.1, parameter_max: 0.15, ..Default::default() },
        cycle_max_points: Some(60),
    };
    let run = CycleCurveRun {
        cycles,
        second: 1, // z
        kind: CycleCurveKind::FoldCycle,
        direction: 0,
        options: ContinuationOptions { parameter_min: -0.1, parameter_max: 0.15, max_points: 30, ..Default::default() },
    };
    // As with `CurveRun`, the seed can be found first and the curve run
    // from it.
    let seed = run.find_seed()?;
    println!(
        "fold of cycles on the cycle branch at y = {:.9}, period {:.6}, b = {:.7}",
        seed.point.lambda[0],
        seed.point.period,
        seed.normal_form.get_or("b", f64::NAN)
    );
    println!("(MatCont: y = 8.456948e-2, period 4.222012, b = -0.2334578)\n");
    let result = run.run_from(&seed)?;
    for b in &result.branches {
        println!("direction {}: {} points", b.id, b.points.len());
        for p in b.points.iter().step_by(5) {
            println!("  y = {:+.6}  z = {:.6}  period {:.5}", p.lambda[0], p.lambda[1], p.period);
        }
        for i in &b.bifurcations {
            println!("  {} at y = {:.6}, z = {:.6}: {}", i.kind.abbreviation(), i.point.lambda[0], i.point.lambda[1], i.detail);
        }
    }
    Ok(())
}
