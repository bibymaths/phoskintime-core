//! Hessian-vector products of the cost (SOLVER_GAPS G-10, opt-in): `H v` of `½ Σ r²` at x, exact up to the
//! integration tolerance, from one forward-sensitivity run per experiment of the problem's tangent model
//! ([`pkt_model::tangent::tangent_model`]: the states, observables and noises with their derivatives along the
//! direction as extra states and assignments). Its sensitivities with respect to the estimated constants give
//! `∇h`, `∇σ` and `∇²h w`, `∇²σ w` (w the direction in the constants) of every measured quantity `h` and noise σ.
//!
//! With `r = (T(y) - T(h)) / σ` (the data rows), `s = sqrt(2 ln σ + c)` (the scale rows) and the prior rows:
//!
//! `H v = Σ_i ∇r_i (∇r_i · v) + r_i ∇²r_i v`,
//!
//! where on x's scales `∇_x r = D ∇_c r` and `∇²_x r v = D ∇²_c r (D v) + D₂ v ∇_c r` (D, D₂ the first and second
//! derivatives of each parameter's unscaling, diagonal), and on the constants
//! `∇²_c r w = r_h ∇²h w + r_σ ∇²σ w + (r_hh h_w + r_hσ σ_w) ∇h + (r_hσ h_w + r_σσ σ_w) ∇σ`, with
//! `r_h = -T'(h)/σ`, `r_σ = -r/σ`, `r_hh = -T''(h)/σ`, `r_hσ = T'(h)/σ²`, `r_σσ = 2r/σ²`; for a scale row
//! `s_σ = 1/(σ s)`, `s_σσ = -(s² + 1)/(σ² s³)` (0 where the row is held at 0). The priors' part is `Jᵀ J v` of their
//! rows plus [`Problem::prior_curvature`]. The Gauss-Newton part `Jᵀ J v` uses the same Jacobian as
//! [`Problem::jacobian`] (estimated constants, also where an experiment's condition sets them).
//!
//! [`Problem::hessian_vector_adjoint`] is the second-order adjoint (forward over reverse): `H v = ∇(∇C · v)`, the
//! adjoint gradient ([`Compiled::gradient`]) of the directional derivative `Σ r r_v` on the tangent model's outputs,
//! one forward and one backward run per experiment whatever the number of parameters. The same sweep gives the
//! gradient: `∂(Σ r r_v)/∂w = ∇_c C` (the tangent model is linear in the direction's constants). With the discrete
//! adjoint it is the exact derivative of the discretised tangent model.
//!
//! Refused where the tangent model is (events, algebraic rules, steady-state starts), for `delay()` (the tangent
//! model has it, but the sensitivities and adjoints of a model with `delay()` are refused) and for experiments with
//! pre-equilibration.

use super::{output_model, Eval, Problem};
use pkt_model::error::CoreError;
use pkt_sim::solver::{Compiled, SimOptions};

/// The prefix of the tangent model's names.
const PREFIX: &str = "__tan_";

/// The compiled tangent model of a problem ([`Problem::tangent`]), for [`Problem::hessian_vector`].
pub struct Tangent {
    pub(super) compiled: Compiled,
    /// observables, noises, their tangents
    pub(super) sel: Vec<u32>,
}

impl Problem {
    /// Compile the problem's tangent model, for [`Problem::hessian_vector`].
    ///
    /// # Errors
    ///
    /// As [`pkt_model::tangent::tangent_model`] and [`Compiled::new`]; [`CoreError::Unsupported`] for an
    /// experiment with pre-equilibration.
    pub fn tangent(&self) -> Result<Tangent, CoreError> {
        if self.experiments.iter().any(|e| e.preequilibration.is_some()) {
            return Err(CoreError::unsupported("Hessian-vector products with pre-equilibration", "hessian_vector"));
        }
        let m = output_model(&self.model);
        let tm = pkt_model::tangent::tangent_model(&m, PREFIX)?;
        let compiled = Compiled::new(&tm)?;
        let nobs = self.transform.len();
        let mut names: Vec<String> = (0..nobs).map(|i| format!("__obs{i}")).collect();
        names.extend((0..nobs).map(|i| format!("__noise{i}")));
        let tan: Vec<String> = names.iter().map(|n| format!("{PREFIX}{n}")).collect();
        names.extend(tan);
        let sel = names
            .iter()
            .map(|n| compiled.reg_of(n).ok_or_else(|| CoreError::Invalid(format!("tangent model: no register {n}"))))
            .collect::<Result<_, _>>()?;
        Ok(Tangent { compiled, sel })
    }

    /// The evaluation at x, the gradient `Jᵀ r` of the cost and the Hessian-vector product `H v` (module docs).
    ///
    /// # Errors
    ///
    /// As the forward sensitivities of the tangent model.
    pub fn hessian_vector(&self, t: &Tangent, x: &[f64], v: &[f64], o: &SimOptions) -> Result<(Eval, Vec<f64>, Vec<f64>), CoreError> {
        let n = self.est.len();
        assert_eq!(v.len(), n);
        let nobs = self.transform.len();
        let which: Vec<usize> = self.est.iter().map(|&i| self.params[i].constant).collect();
        let dlin: Vec<f64> = self.est.iter().enumerate().map(|(k, &i)| self.params[i].scale.dunscale(x[k])).collect();
        let d2lin: Vec<f64> = self.est.iter().enumerate().map(|(k, &i)| self.params[i].scale.d2unscale(x[k])).collect();
        let nc = self.compiled.const_ids.len();
        let mut wc = vec![0.0; nc];
        for (k, &c) in which.iter().enumerate() {
            wc[c] = dlin[k] * v[k];
        }
        let mut outs = Vec::with_capacity(self.experiments.len());
        let mut ds = Vec::with_capacity(self.experiments.len());
        for e in 0..self.experiments.len() {
            let mut c = self.experiment_constants(e, x);
            c.extend_from_slice(&wc);
            let mut fj = t.compiled.jacobian_flat_from::<1>(&c, &which, &self.experiments[e].times, &t.sel, &self.experiment_options(e, o), None)?;
            let vals = std::mem::take(&mut fj.values);
            outs.push(vals.iter().map(|row| row[..2 * nobs].to_vec()).collect::<Vec<Vec<f64>>>());
            ds.push((vals, fj));
        }
        let ev = self.terms(&outs, x);
        let (mut grad, mut hv) = (vec![0.0; n], vec![0.0; n]);
        // one row: its gradient on the constants and its second derivative along w, to x's scales and summed
        let add = |grad: &mut [f64], hv: &mut [f64], r: f64, gc: &[f64], hc: &[f64]| {
            let gx: Vec<f64> = (0..n).map(|k| dlin[k] * gc[k]).collect();
            let rv: f64 = gx.iter().zip(v).map(|(a, b)| a * b).sum();
            for k in 0..n {
                grad[k] += r * gx[k];
                hv[k] += gx[k] * rv + r * (dlin[k] * hc[k] + d2lin[k] * v[k] * gc[k]);
            }
        };
        for (row, m) in self.meas.iter().enumerate() {
            let (vals, d) = &ds[m.exp];
            let (h, sigma) = (vals[m.time][m.obs], vals[m.time][nobs + m.obs]);
            let (hw, sw) = (vals[m.time][2 * nobs + m.obs], vals[m.time][3 * nobs + m.obs]);
            let (gh, gs) = (d.row(m.time, m.obs), d.row(m.time, nobs + m.obs));
            let (hh, hs) = (d.row(m.time, 2 * nobs + m.obs), d.row(m.time, 3 * nobs + m.obs));
            let tr = self.transform[m.obs];
            let r = ev.residuals[row];
            let (t1, t2) = (tr.dapply(h), tr.d2apply(h));
            let (r_h, r_s) = (-t1 / sigma, -r / sigma);
            let (r_hh, r_hs, r_ss) = (-t2 / sigma, t1 / (sigma * sigma), 2.0 * r / (sigma * sigma));
            let (a, b) = (r_hh * hw + r_hs * sw, r_hs * hw + r_ss * sw);
            let gc: Vec<f64> = (0..n).map(|k| r_h * gh[k] + r_s * gs[k]).collect();
            let hc: Vec<f64> = (0..n).map(|k| r_h * hh[k] + r_s * hs[k] + a * gh[k] + b * gs[k]).collect();
            add(&mut grad, &mut hv, r, &gc, &hc);
        }
        for (j, &(k, _)) in self.scale_rows.iter().enumerate() {
            let m = &self.meas[k];
            let (vals, d) = &ds[m.exp];
            let (sigma, sw) = (vals[m.time][nobs + m.obs], vals[m.time][3 * nobs + m.obs]);
            let (gs, hs) = (d.row(m.time, nobs + m.obs), d.row(m.time, 3 * nobs + m.obs));
            let s = ev.residuals[self.meas.len() + j];
            if s > 0.0 {
                let s1 = 1.0 / (sigma * s);
                let s2 = -(s * s + 1.0) / (sigma * sigma * s * s * s);
                let gc: Vec<f64> = gs.iter().map(|&g| s1 * g).collect();
                let hc: Vec<f64> = gs.iter().zip(hs).map(|(&g, &q)| s1 * q + s2 * sw * g).collect();
                add(&mut grad, &mut hv, s, &gc, &hc);
            } else if s.is_nan() {
                grad.iter_mut().chain(hv.iter_mut()).for_each(|g| *g = f64::NAN);
            }
        }
        self.add_prior_second_order(x, v, &ev, &mut grad, &mut hv);
        Ok((ev, grad, hv))
    }

    /// The priors: gradient `Jᵀ r`, and `Jᵀ J v + curvature v` into `hv`.
    fn add_prior_second_order(&self, x: &[f64], v: &[f64], ev: &Eval, grad: &mut [f64], hv: &mut [f64]) {
        let n = self.est.len();
        let first = self.first_prior_row();
        let np = self.prior_rows().len();
        if np == 0 {
            return;
        }
        let mut jp = vec![0.0; np * n];
        self.add_prior_jacobian(x, &mut jp);
        let rp = &ev.residuals[first..first + np];
        let curv = self.prior_curvature(x, rp);
        for (j, &r) in rp.iter().enumerate() {
            let row = &jp[j * n..(j + 1) * n];
            let rv: f64 = row.iter().zip(v).map(|(a, b)| a * b).sum();
            for k in 0..n {
                grad[k] += r * row[k];
                hv[k] += row[k] * rv;
            }
        }
        for k in 0..n {
            hv[k] += curv[k] * v[k];
        }
    }

    /// [`Problem::hessian_vector`] by the second-order adjoint (module docs): one forward and one backward run of
    /// the tangent model per experiment.
    ///
    /// # Errors
    ///
    /// As [`Compiled::gradient`] on the tangent model.
    pub fn hessian_vector_adjoint(
        &self,
        t: &Tangent,
        x: &[f64],
        v: &[f64],
        o: &SimOptions,
        method: pkt_sim::adjoint::Adjoint,
    ) -> Result<(Eval, Vec<f64>, Vec<f64>), CoreError> {
        let n = self.est.len();
        assert_eq!(v.len(), n);
        let nobs = self.transform.len();
        let nsel = t.sel.len();
        let nc = self.compiled.const_ids.len();
        let dlin: Vec<f64> = self.est.iter().enumerate().map(|(k, &i)| self.params[i].scale.dunscale(x[k])).collect();
        let d2lin: Vec<f64> = self.est.iter().enumerate().map(|(k, &i)| self.params[i].scale.d2unscale(x[k])).collect();
        let mut wc = vec![0.0; nc];
        for (k, &i) in self.est.iter().enumerate() {
            wc[self.params[i].constant] = dlin[k] * v[k];
        }
        let scale_row: std::collections::HashMap<usize, f64> = self.scale_rows.iter().copied().collect();
        // ∇_c (∇_c C · w) and ∇_c C, on all constants
        let (mut hc, mut gc) = (vec![0.0; nc], vec![0.0; nc]);
        let mut outs = Vec::with_capacity(self.experiments.len());
        for e in 0..self.experiments.len() {
            let ms: Vec<(usize, &super::Meas)> = self.meas.iter().enumerate().filter(|(_, m)| m.exp == e).collect();
            let ntimes = self.experiments[e].times.len();
            let loss = |val: &[Vec<[f64; 1]>]| -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
                let mut seeds = vec![vec![[0.0f64; 1]; nsel]; ntimes];
                let mut l = 0.0;
                for &(k, m) in &ms {
                    let at = |j: usize| val[m.time][j * nobs + m.obs][0];
                    let (h, sigma, hw, sw) = (at(0), at(1), at(2), at(3));
                    let tr = self.transform[m.obs];
                    let r = (tr.apply(m.y) - tr.apply(h)) / sigma;
                    let (t1, t2) = (tr.dapply(h), tr.d2apply(h));
                    let (r_h, r_s) = (-t1 / sigma, -r / sigma);
                    let (r_hh, r_hs, r_ss) = (-t2 / sigma, t1 / (sigma * sigma), 2.0 * r / (sigma * sigma));
                    let rv = r_h * hw + r_s * sw;
                    l += r * rv;
                    let sd = &mut seeds[m.time];
                    sd[2 * nobs + m.obs][0] += r * r_h;
                    sd[3 * nobs + m.obs][0] += r * r_s;
                    sd[m.obs][0] += r_h * rv + r * (r_hh * hw + r_hs * sw);
                    sd[nobs + m.obs][0] += r_s * rv + r * (r_hs * hw + r_ss * sw);
                    if let Some(&c) = scale_row.get(&k) {
                        let s = self.scale_row(k, sigma, c);
                        if s > 0.0 {
                            let s1 = 1.0 / (sigma * s);
                            let s2 = -(s * s + 1.0) / (sigma * sigma * s * s * s);
                            let sv = s1 * sw;
                            l += s * sv;
                            sd[3 * nobs + m.obs][0] += s * s1;
                            sd[nobs + m.obs][0] += s1 * sv + s * s2 * sw;
                        } else if s.is_nan() {
                            l = f64::NAN;
                        }
                    }
                }
                ([l], seeds)
            };
            let mut c: Vec<[f64; 1]> = self.experiment_constants(e, x).iter().map(|&v| [v]).collect();
            c.extend(wc.iter().map(|&v| [v]));
            let g = t.compiled.gradient::<1>(Some(&c), &self.experiments[e].times, &t.sel, &self.experiment_options(e, o), method, &loss)?;
            for j in 0..nc {
                hc[j] += g.grad[j][0];
                gc[j] += g.grad[nc + j][0];
            }
            outs.push(g.values.iter().map(|row| row[..2 * nobs].iter().map(|v| v[0]).collect()).collect());
        }
        let ev = self.terms(&outs, x);
        let (mut grad, mut hv) = (vec![0.0; n], vec![0.0; n]);
        for (k, &i) in self.est.iter().enumerate() {
            let c = self.params[i].constant;
            grad[k] = dlin[k] * gc[c];
            hv[k] = dlin[k] * hc[c] + d2lin[k] * v[k] * gc[c];
        }
        self.add_prior_second_order(x, v, &ev, &mut grad, &mut hv);
        Ok((ev, grad, hv))
    }
}
