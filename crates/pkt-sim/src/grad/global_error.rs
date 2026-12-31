//! Global error: estimate and control (SOLVER_GAPS G-01, options 2 and 3; opt-in).
//!
//! The step controllers bound a local error estimate per step; a user's accuracy target (and gate G1) bounds the
//! global error of the outputs. [`Compiled::simulate_global`] connects the two:
//!
//! 1. *Estimate* (option 3). The run at the requested tolerances is repeated at tolerances `refine` times tighter;
//!    the difference of the two at every output is the estimate of the first run's global error (reintegration:
//!    for a method with tolerance proportionality, the tighter run's own error is smaller by about
//!    `refine^(p/(p+1))`, so the difference over-estimates the first run's error by at most that relative
//!    amount). This is the classical reintegration estimate; the variational-equation and adjoint estimates of
//!    the literature ("On global error estimation and control for initial value problems", SIAM J. Sci. Comput.
//!    29(4), 2007) are cheaper per pass and not implemented here.
//! 2. *Control* (option 2). The estimate is compared per selection and lane with `rel max_t |y_ref| + abs` (the
//!    form of gate G1's bound); if any output exceeds it, the local tolerances are scaled by
//!    `(safety / ratio)^((p + 1) / p)` (`p` the method's order; the ratio the worst output's estimate over its
//!    bound) and both runs are repeated, at most `max_passes` times. That is the two-pass rescale of the same
//!    paper, with the reintegration estimate in place of the variational one.
//!
//! The result is the run at the accepted tolerances (not the tighter reference run, whose own error is not
//! estimated), its estimate per output, the tolerances it ran at, and whether the target was met.

use crate::solver::{Compiled, SimOptions, SimResult};
use pkt_model::error::CoreError;

/// Options of [`Compiled::simulate_global`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlobalError {
    /// relative part of the target: `rel max_t |y|` per selection and lane (default 1e-6, gate G1's)
    pub rel: f64,
    /// absolute part of the target (default 1e-10)
    pub abs: f64,
    /// the reference run's tolerances are the run's divided by this (default 100)
    pub refine: f64,
    /// most passes (a pass: the run and its reference); 1: estimate only, no control (default 4)
    pub max_passes: usize,
    /// safety factor of the rescale (default 0.5)
    pub safety: f64,
}

impl Default for GlobalError {
    fn default() -> Self {
        GlobalError { rel: 1e-6, abs: 1e-10, refine: 100.0, max_passes: 4, safety: 0.5 }
    }
}

/// What [`Compiled::simulate_global`] returns.
#[derive(Debug, Clone)]
pub struct GlobalResult<const W: usize> {
    /// the run at the accepted tolerances
    pub result: SimResult<W>,
    /// `estimate[t][k][lane]`: the estimated global error of selection `k` at output `t` (absolute)
    pub estimate: Vec<Vec<[f64; W]>>,
    /// per pass: (rtol, atol, worst ratio of estimate to target)
    pub passes: Vec<(f64, f64, f64)>,
    /// the last pass's worst ratio is at most 1
    pub met: bool,
}

impl Compiled {
    /// [`Compiled::simulate_changes_from`] with a global error estimate per output, and with the local tolerances
    /// rescaled until the estimate meets `ge`'s target (see the module documentation). `o.rtol` and `o.atol` are
    /// the first pass's tolerances. A lane that fails in any pass is NaN in the result and in the estimate.
    #[allow(clippy::too_many_arguments)]
    pub fn simulate_global<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        y0: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        ge: &GlobalError,
    ) -> Result<GlobalResult<W>, CoreError> {
        let ok = |x: f64| x.is_finite() && x > 0.0;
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
            let run = self.simulate_changes_from::<W>(consts, changes, y0, times, selections, &cur)?;
            let fine_o = SimOptions { rtol: cur.rtol / ge.refine, atol: cur.atol / ge.refine, ..cur.clone() };
            let fine = self.simulate_changes_from::<W>(consts, changes, y0, times, selections, &fine_o)?;
            let nk = selections.len();
            let mut est = vec![vec![[0.0f64; W]; nk]; times.len()];
            // the target per selection and lane: rel max_t |y_ref| + abs
            let mut peak = vec![[0.0f64; W]; nk];
            for row in &fine.values {
                for (k, v) in row.iter().enumerate() {
                    for q in 0..W {
                        peak[k][q] = peak[k][q].max(v[q].abs());
                    }
                }
            }
            let mut worst = 0.0f64;
            for (i, row) in run.values.iter().enumerate() {
                for k in 0..nk {
                    for q in 0..W {
                        let e = (row[k][q] - fine.values[i][k][q]).abs();
                        est[i][k][q] = if e.is_finite() { e } else { f64::NAN };
                        if e.is_finite() {
                            worst = worst.max(e / (ge.rel * peak[k][q] + ge.abs));
                        }
                    }
                }
            }
            passes.push((cur.rtol, cur.atol, worst));
            if worst <= 1.0 || passes.len() >= ge.max_passes {
                return Ok(GlobalResult { result: run, estimate: est, passes, met: worst <= 1.0 });
            }
            // tolerance proportionality: global error ~ tol^(p / (p + 1))
            let scale = libm::pow(ge.safety / worst, (p + 1.0) / p).clamp(1e-6, 0.5);
            cur.rtol *= scale;
            cur.atol *= scale;
            if !(cur.rtol > 1e-15) {
                return Ok(GlobalResult { result: run, estimate: est, passes, met: false });
            }
        }
    }
}
