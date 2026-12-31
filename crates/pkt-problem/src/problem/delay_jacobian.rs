//! Forward sensitivities of models with `delay()` (SOLVER_GAPS G-11): the core's sensitivity equations refuse
//! `delay()`, so [`Problem::jacobian`] of such a model runs its tangent model ([`pkt_model::tangent::tangent_model`],
//! which differentiates `delay(x, d)` as `x'(t - d) - ẋ(t - d) d'`) once per estimated parameter, the direction that
//! parameter's constant. The values are the plain model's run (the bits of [`Problem::evaluate`]); each column is
//! the tangent run's derivative of the outputs, to the tangent run's tolerance. Experiments with pre-equilibration
//! are refused (as the tangent model refuses steady-state starts), and a delay that varies in time is.

use super::second_order::Tangent;
use super::Problem;
use pkt_model::error::CoreError;
use pkt_sim::sens::FlatJacobian;
use pkt_sim::solver::SimOptions;

impl Problem {
    /// The tangent model of a problem with `delay()`, compiled once.
    fn delay_tangent(&self) -> Result<&Tangent, CoreError> {
        self.delay_tangent.get_or_init(|| self.tangent()).as_ref().map_err(Clone::clone)
    }

    /// Experiment `e`'s outputs and their derivatives along each estimated constant, by the tangent model.
    pub(crate) fn delay_jacobian_flat(&self, e: usize, x: &[f64], o: &SimOptions) -> Result<FlatJacobian, CoreError> {
        let t = self.delay_tangent()?;
        let which: Vec<usize> = self.est.iter().map(|&i| self.params[i].constant).collect();
        let c = self.experiment_constants(e, x);
        let oe = self.experiment_options(e, o);
        let times = &self.experiments[e].times;
        let nsel = self.sel.len();
        let lanes = |v: &[f64]| -> Vec<[f64; 1]> { v.iter().map(|&a| [a]).collect() };
        let plain = self.compiled.simulate::<1>(Some(&lanes(&c)), times, &self.sel, &oe)?;
        let values: Vec<Vec<f64>> = plain.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect();
        let nc = c.len();
        let ntc = t.compiled.const_ids.len();
        // the tangent model's constants: the model's, the direction's, and the run's start time when it has delays
        let mut tc = c.clone();
        tc.resize(2 * nc, 0.0);
        if ntc == 2 * nc + 1 {
            tc.push(oe.t0);
        } else if ntc != 2 * nc {
            return Err(CoreError::Invalid(format!("tangent model has {ntc} constants for {nc}")));
        }
        let n = which.len();
        let mut d = vec![0.0; times.len() * nsel * n];
        for (k, &ci) in which.iter().enumerate() {
            tc[nc + ci] = 1.0;
            let r = t.compiled.simulate::<1>(Some(&lanes(&tc)), times, &t.sel[nsel..], &oe)?;
            tc[nc + ci] = 0.0;
            for (ti, row) in r.values.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    d[(ti * nsel + j) * n + k] = v[0];
                }
            }
        }
        Ok(FlatJacobian { values, d, n_sel: nsel, n_k: n })
    }
}
