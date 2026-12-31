//! Global error of a problem's simulations (SOLVER_GAPS G-01, opt-in): [`Compiled::simulate_global`]'s
//! reintegration estimate and tolerance control over every experiment of the problem.
//!
//! The outputs [`Problem::evaluate`] scores (observables, then noise, per experiment and time) are computed at the
//! tolerances `o.rtol`, `o.atol` and at tolerances `refine` times tighter; their difference is the estimate of
//! the first run's global error. Per experiment and output it is compared with `rel max_t |y_ref| + abs` (gate
//! G1's form); while the worst ratio exceeds 1 the tolerances are scaled by `(safety / ratio)^((p + 1) / p)` and
//! both runs repeated, at most `max_passes` times (1: estimate only). The evaluation returned is the one at the
//! accepted tolerances, bit for bit [`Problem::evaluate`]'s at those tolerances.

use super::{Eval, Problem};
use pkt_model::error::CoreError;
use pkt_sim::grad::global_error::GlobalError;
use pkt_sim::solver::SimOptions;

/// What [`Problem::evaluate_global`] returns.
#[derive(Debug, Clone)]
pub struct GlobalReport {
    /// the evaluation at the accepted tolerances
    pub eval: Eval,
    /// `estimate[experiment][time][output]`: the estimated global error (absolute) of that evaluation's outputs
    pub estimate: Vec<Vec<Vec<f64>>>,
    /// per pass: (rtol, atol, worst ratio of estimate to target)
    pub passes: Vec<(f64, f64, f64)>,
    /// the last pass's worst ratio is at most 1
    pub met: bool,
    /// `|nll - nll_ref|` of the last pass: the estimate's effect on the objective
    pub nll_change: f64,
}

impl Problem {
    /// [`Problem::evaluate`] with a global error estimate of its outputs and, with `ge.max_passes > 1`, the
    /// tolerances rescaled until the estimate meets `ge`'s target (module documentation). `o.rtol`, `o.atol`: the
    /// first pass's tolerances.
    ///
    /// # Errors
    ///
    /// `ge` out of range ([`CoreError::Input`]); [`Problem::evaluate`]'s, in any pass.
    pub fn evaluate_global(&self, x: &[f64], o: &SimOptions, ge: &GlobalError) -> Result<GlobalReport, CoreError> {
        let ok = |v: f64| v.is_finite() && v > 0.0;
        if !(ok(ge.rel) || ge.rel == 0.0) || !(ge.abs >= 0.0 && ge.abs.is_finite()) || !(ge.rel > 0.0 || ge.abs > 0.0) {
            return Err(CoreError::Input(format!("global error target rel {} abs {}: nonnegative, not both 0", ge.rel, ge.abs)));
        }
        if !(ge.refine > 1.0 && ge.refine.is_finite()) || ge.max_passes == 0 || !(ge.safety > 0.0 && ge.safety <= 1.0) {
            return Err(CoreError::Input(format!(
                "global error control: refine > 1 (got {}), max_passes >= 1 (got {}), 0 < safety <= 1 (got {})",
                ge.refine, ge.max_passes, ge.safety
            )));
        }
        let p = o.method.tableau().map(|t| t.order as f64).unwrap_or(5.0).max(1.0);
        let mut cur = o.clone();
        let mut passes = vec![];
        loop {
            let run = self.outputs(x, &cur)?;
            let fine_o = SimOptions { rtol: cur.rtol / ge.refine, atol: cur.atol / ge.refine, ..cur.clone() };
            let fine = self.outputs(x, &fine_o)?;
            let mut worst = 0.0f64;
            let mut est = Vec::with_capacity(run.len());
            for (re, fe) in run.iter().zip(&fine) {
                let nk = fe.first().map_or(0, Vec::len);
                let mut peak = vec![0.0f64; nk];
                for row in fe {
                    for (k, v) in row.iter().enumerate() {
                        peak[k] = peak[k].max(v.abs());
                    }
                }
                let mut e_exp = Vec::with_capacity(re.len());
                for (rr, fr) in re.iter().zip(fe) {
                    let mut e_row = Vec::with_capacity(nk);
                    for k in 0..nk {
                        let e = (rr[k] - fr[k]).abs();
                        if e.is_finite() {
                            worst = worst.max(e / (ge.rel * peak[k] + ge.abs));
                            e_row.push(e);
                        } else {
                            e_row.push(f64::NAN);
                        }
                    }
                    e_exp.push(e_row);
                }
                est.push(e_exp);
            }
            passes.push((cur.rtol, cur.atol, worst));
            let done = worst <= 1.0 || passes.len() >= ge.max_passes;
            let scale = libm::pow(ge.safety / worst, (p + 1.0) / p).clamp(1e-6, 0.5);
            if done || !(cur.rtol * scale > 1e-15) {
                let eval = self.terms(&run, x);
                let nll_change = (eval.nll - self.terms(&fine, x).nll).abs();
                return Ok(GlobalReport { eval, estimate: est, passes, met: worst <= 1.0, nll_change });
            }
            // tolerance proportionality: global error ~ tol^(p / (p + 1))
            cur.rtol *= scale;
            cur.atol *= scale;
        }
    }
}
