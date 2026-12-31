//! Positivity-preserving integration (SOLVER_GAPS G-15, opt-in): a Patankar pair on the production-destruction form
//! of the reactions ("Unconditionally positive and conservative third order modified Patankar-Runge-Kutta
//! discretizations of production-destruction systems", BIT 58, 2018, doi:10.1007/s10543-018-0705-1; "A high-order
//! conservative Patankar-type discretisation for stiff systems of production-destruction equations", Appl. Numer.
//! Math. 47, 2003, doi:10.1016/S0168-9274(03)00101-6, for the weighting and the second-order scheme).
//!
//! The rate of state i is `P_i - D_i` with `P_i = Σ_r max(S_ir, 0) v_r` and `D_i = Σ_r max(-S_ir, 0) v_r` (`v_r` the
//! kinetic laws). Patankar's weighting of the destruction by `y_i^{new} / y_i^{old}` makes every stage a diagonal,
//! explicit formula that stays positive for any step:
//!
//! - first order (Patankar-Euler): `y¹_i = (y_i + h P_i) / (1 + h D_i / y_i)`;
//! - second order: `y_i⁺ = (y_i + h/2 (P_i + P¹_i)) / (1 + h/2 (D_i + D¹_i) / y¹_i)` with `P¹, D¹` at `y¹`.
//!
//! The difference of the two is the local error estimate of the first-order one; the step is the second-order one
//! (local extrapolation), controlled with `rtol`, `atol` as the other methods.
//!
//! [`PatankarForm::Positive`] is the diagonal weighting above: positive for every step and every model, of second
//! order, not conservative (a conservation law drifts by the scheme's error, `tests/patankar.rs`).
//! [`PatankarForm::Conservative`] is the modified Patankar-Runge-Kutta pair MPRK22 / modified Patankar-Euler: each
//! reaction's whole rate is weighted by `y_k^{new} / y_k^{old}` of the one state `k` it consumes, so every stage
//! moves along the reactions' stoichiometry and every linear conservation law holds to rounding; each stage is one
//! linear solve (`(I - h Σ_r S_r v_r / y_k e_kᵀ) y^{new} = y`). It needs every reaction to consume at most one state
//! (a net negative coefficient; sources consume none). The solve's matrix is a Z-matrix, positive in its inverse for
//! steps the reactions' mass balance allows; a step whose result is not positive is rejected and shortened, so the
//! result is positive either way.
//!
//! Both need nonnegative kinetic laws at nonnegative states (a negative one is an error) and nonnegative initial
//! states (a zero one stays zero only if it is never destroyed).
//!
//! Refused: rate rules, algebraic rules, events, `delay()`, steady-state starts and pre-equilibration; one lane.

use crate::solver::{Compiled, SimOptions};
use pkt_kernels::lanes;
use pkt_model::error::CoreError;

/// The Patankar weighting (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PatankarForm {
    /// diagonal, positive for every model and step, not conservative
    #[default]
    Positive,
    /// MPRK22: conservative to rounding, for reactions that consume at most one state each
    Conservative,
}

/// Output of [`Compiled::simulate_patankar`].
#[derive(Debug, Clone)]
pub struct PatankarResult {
    /// outputs, one row per time, one entry per selection
    pub values: Vec<Vec<f64>>,
    /// accepted steps
    pub steps: usize,
    /// rejected steps
    pub rejected: usize,
}

impl Compiled {
    /// Simulate with the positivity-preserving Patankar pair (module docs) from the constants `consts` (None: the
    /// defaults), reading `selections` at `times` (sorted, from `o.t0`).
    ///
    /// # Errors
    ///
    /// [`CoreError::Unsupported`] for the refused features, [`CoreError::Input`] for unsorted times, and
    /// [`CoreError::SolveFailed`] for a negative kinetic law, a step below its minimum or `max_steps`.
    pub fn simulate_patankar(
        &self,
        consts: Option<&[f64]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        form: PatankarForm,
    ) -> Result<PatankarResult, CoreError> {
        let what = if self.has_rate_rules {
            Some("rate rules")
        } else if self.algebraic.iter().any(|&a| a) {
            Some("algebraic rules")
        } else if !self.events.is_empty() {
            Some("events")
        } else if !self.delays.is_empty() {
            Some("delay()")
        } else if self.steady.is_some() || o.preequilibration.is_some() {
            Some("a steady-state start or pre-equilibration")
        } else {
            None
        };
        if let Some(what) = what {
            return Err(CoreError::unsupported(format!("the Patankar method with {what}"), "patankar"));
        }
        if times.windows(2).any(|p| p[1] < p[0]) || times.first().is_some_and(|&t| t < o.t0) {
            return Err(CoreError::Input("times must be sorted and not before t0".into()));
        }
        let ns = self.n_states();
        // the consumed state of each reaction (Conservative)
        let consumed: Vec<Option<usize>> = self
            .stoich
            .iter()
            .map(|st| st.iter().find(|e| e.1 < 0.0).map(|e| e.0))
            .collect();
        if form == PatankarForm::Conservative {
            if let Some(r) = self.stoich.iter().position(|st| st.iter().filter(|e| e.1 < 0.0).count() > 1) {
                return Err(CoreError::unsupported(
                    format!("the conservative Patankar method with reaction {}, which consumes more than one state", self.reaction_ids[r]),
                    "patankar",
                ));
            }
        }
        let mut w = self.take_work::<1>();
        let c1: Option<Vec<[f64; 1]>> = consts.map(|c| c.iter().map(|&v| [v]).collect());
        self.start(&mut w, c1.as_deref(), o.t0)?;
        let mut y: Vec<f64> = self.state_regs.iter().map(|&r| w.r[r as usize][0]).collect();
        if let Some(i) = y.iter().position(|&v| !(v >= 0.0)) {
            return Err(CoreError::Input(format!("the Patankar method needs nonnegative initial states: {} is {}", self.state_ids[i], y[i])));
        }
        let mut res = PatankarResult { values: Vec::with_capacity(times.len()), steps: 0, rejected: 0 };
        // production and destruction at y (registers evaluated there)
        let rates = |w: &mut crate::solver::Work<1>, t: f64, y: &[f64]| -> Result<Vec<f64>, CoreError> {
            let yl: Vec<[f64; 1]> = y.iter().map(|&v| [v]).collect();
            self.eval_at(w, t, &yl);
            lanes::run::<1>(&self.flux_tape, &mut w.r);
            (0..self.stoich.len())
                .map(|r| {
                    let v = w.r[self.flux_regs[r] as usize][0];
                    if v >= 0.0 {
                        Ok(v)
                    } else {
                        Err(CoreError::SolveFailed {
                            lane: Some(0),
                            reason: format!("Patankar: reaction {} has the rate {v} (not >= 0)", self.reaction_ids[r]),
                            time: t,
                        })
                    }
                })
                .collect()
        };
        let pd = |v: &[f64]| -> (Vec<f64>, Vec<f64>) {
            let (mut p, mut d) = (vec![0.0; ns], vec![0.0; ns]);
            for (st, &v) in self.stoich.iter().zip(v) {
                for &(i, c) in st {
                    if c > 0.0 {
                        p[i] += c * v;
                    } else {
                        d[i] -= c * v;
                    }
                }
            }
            (p, d)
        };
        // the conservative stage: (I - h Σ_r S_r v_r / y_k e_kᵀ) y_new = y, with y_k at `at`; None: singular or not
        // positive
        let mprk = |y: &[f64], v: &[f64], at: &[f64], h: f64| -> Option<Vec<f64>> {
            let mut m = vec![[0.0f64; 1]; ns * ns];
            for i in 0..ns {
                m[i * ns + i][0] = 1.0;
            }
            let mut rhs: Vec<[f64; 1]> = y.iter().map(|&v| [v]).collect();
            for (r, st) in self.stoich.iter().enumerate() {
                match consumed[r] {
                    Some(k) if at[k] > 0.0 => {
                        let f = h * v[r] / at[k];
                        for &(i, c) in st {
                            m[i * ns + k][0] -= c * f;
                        }
                    }
                    // a state at 0 is not destroyed further: the reaction is off
                    Some(_) => {}
                    None => {
                        for &(i, c) in st {
                            rhs[i][0] += h * c * v[r];
                        }
                    }
                }
            }
            let mut piv = vec![[0.0f64; 1]; ns];
            if !pkt_linalg::linalg::lu_factor_lanes::<1>(ns, &mut m, &mut piv)[0] {
                return None;
            }
            pkt_linalg::linalg::lu_solve_lanes::<1>(ns, &m, &piv, &mut rhs);
            let out: Vec<f64> = rhs.iter().map(|v| v[0]).collect();
            out.iter().all(|&v| v >= 0.0 && v.is_finite()).then_some(out)
        };
        let weigh = |num: f64, dsum: f64, at: f64| -> f64 {
            // Patankar's weight: D y_new / y_at; a state at 0 that is destroyed stays at 0
            if at > 0.0 {
                num / (1.0 + dsum / at)
            } else if dsum > 0.0 {
                0.0
            } else {
                num
            }
        };
        let record = |w: &mut crate::solver::Work<1>, t: f64, y: &[f64], res: &mut PatankarResult| {
            let yl: Vec<[f64; 1]> = y.iter().map(|&v| [v]).collect();
            self.eval_at(w, t, &yl);
            lanes::run::<1>(&self.flux_tape, &mut w.r);
            res.values.push(selections.iter().map(|&s| w.r[s as usize][0]).collect());
        };
        let mut t = o.t0;
        let t_end = times.last().copied().unwrap_or(o.t0);
        let mut next = 0;
        while next < times.len() && times[next] <= t {
            record(&mut w, t, &y, &mut res);
            next += 1;
        }
        let span = (t_end - o.t0).abs().max(1e-300);
        let mut h = o.h0.unwrap_or(1e-3 * span).min(span);
        let hmin = 1e-14 * span.max(1.0);
        while next < times.len() {
            let stop = times[next];
            if res.steps + res.rejected >= o.max_steps {
                return Err(CoreError::SolveFailed { lane: Some(0), reason: "Patankar: max_steps".into(), time: t });
            }
            let last = t + h >= stop;
            let hh = if last { stop - t } else { h };
            let v0 = rates(&mut w, t, &y)?;
            let pair = match form {
                PatankarForm::Positive => {
                    let (p0, d0) = pd(&v0);
                    let y1: Vec<f64> = (0..ns).map(|i| weigh(y[i] + hh * p0[i], hh * d0[i], y[i])).collect();
                    let (p1, d1) = pd(&rates(&mut w, t + hh, &y1)?);
                    let y2: Vec<f64> =
                        (0..ns).map(|i| weigh(y[i] + 0.5 * hh * (p0[i] + p1[i]), 0.5 * hh * (d0[i] + d1[i]), y1[i])).collect();
                    Some((y1, y2))
                }
                PatankarForm::Conservative => match mprk(&y, &v0, &y, hh) {
                    Some(y1) => {
                        let v1 = rates(&mut w, t + hh, &y1)?;
                        let vm: Vec<f64> = v0.iter().zip(&v1).map(|(a, b)| 0.5 * (a + b)).collect();
                        mprk(&y, &vm, &y1, hh).map(|y2| (y1, y2))
                    }
                    None => None,
                },
            };
            let Some((y1, y2)) = pair else {
                // a stage that is not positive: shorter
                res.rejected += 1;
                h = 0.25 * hh;
                if h < hmin {
                    return Err(CoreError::SolveFailed { lane: Some(0), reason: "Patankar: step size below its minimum".into(), time: t });
                }
                continue;
            };
            let err = ((0..ns)
                .map(|i| {
                    let sc = o.atol + o.rtol * y[i].abs().max(y2[i].abs());
                    ((y2[i] - y1[i]) / sc).powi(2)
                })
                .sum::<f64>()
                / ns.max(1) as f64)
                .sqrt();
            let fac = if err > 0.0 { (0.9 * libm::pow(err, -0.5)).clamp(0.2, 5.0) } else { 5.0 };
            if err <= 1.0 {
                t = if last { stop } else { t + hh };
                y = y2;
                res.steps += 1;
                while next < times.len() && times[next] <= t {
                    record(&mut w, t, &y, &mut res);
                    next += 1;
                }
                if !last || fac < 1.0 {
                    h = hh * fac;
                }
            } else {
                res.rejected += 1;
                h = hh * fac;
                if h < hmin {
                    return Err(CoreError::SolveFailed { lane: Some(0), reason: "Patankar: step size below its minimum".into(), time: t });
                }
            }
        }
        Ok(res)
    }
}
