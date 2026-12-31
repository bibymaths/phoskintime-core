//! The continuous adjoint of a model with `delay()` (SOLVER_GAPS G-11, [`Adjoint::Interpolated`] only).
//!
//! For `y' = f(t, y, z)` with delayed values `z_k(t) = y_{s_k}(t - d_k)` (a state delayed by a number or a constant;
//! before t0 the history is the start), the adjoint `λ` in forward time obeys
//!
//! `λ'(t) = -J(t)ᵀ λ(t) - Σ_k e_{s_k} z̄_k(t + d_k)` for `t + d_k <= T`, with `z̄_k(t) = (∂f/∂z_k)(t)ᵀ λ(t)`,
//!
//! the advanced term read from the adjoint already integrated (the backward steps are capped at the shortest delay,
//! so `t + d_k` always lies in a finished step; `λ` is kept as a cubic Hermite per backward step). The gradient
//! gets, besides `∫ f_pᵀ λ`, `∫ z̄_k(t) (-y'_{s_k}(t - d_k)) dt` over `t - d_k > t0` for a delay that is a constant,
//! and the start states `∫_{t0}^{t0 + d_k} z̄_k dt` (the history before t0 is the start). The forward solution and
//! its delayed values come from the cubic Hermite interpolant of the stored steps, as the forward run's history.
//! Refused: other forms of `delay()`, events, outputs that read a delayed value, steady-state starts.

use super::{hermite, Gradient};
use crate::rk::{Method, Tableau};
use crate::solver::{Compiled, SimOptions, Work};
use pkt_kernels::lanes;
use pkt_model::error::CoreError;

/// One delay of the adjoint's form: its register, the delayed state, the delay and the constant it is (if any).
struct Term {
    sym: u32,
    state: usize,
    d: f64,
    constant: Option<usize>,
}

/// The forward solution: the stored states at the steps' ends and the rates there (with their delayed values).
struct Fwd<'a, const W: usize> {
    steps: &'a [(f64, f64)],
    y: Vec<Vec<[f64; W]>>,
    f0: Vec<Vec<[f64; W]>>,
    f1: Vec<Vec<[f64; W]>>,
    t0: f64,
}

impl<const W: usize> Fwd<'_, W> {
    /// The interpolated state at `t`, from the steps before `upto` (the start before t0).
    fn at(&self, t: f64, upto: usize) -> Vec<[f64; W]> {
        let n = upto.min(self.f1.len());
        if t <= self.t0 || n == 0 {
            return self.y[0].clone();
        }
        let k = self.steps[..n].partition_point(|s| s.0 + s.1 < t).min(n - 1);
        let (tk, hk) = self.steps[k];
        let th = ((t - tk) / hk).clamp(0.0, 1.0);
        (0..self.y[0].len()).map(|i| hermite(th, hk, &self.y[k][i], &self.f0[k][i], &self.y[k + 1][i], &self.f1[k][i])).collect()
    }
}

/// The adjoint per finished backward step `(t_lo, t_hi, λ_lo, λ_hi, λ'_lo, λ'_hi)` (forward time), in the order
/// taken (descending).
type LamHist<const W: usize> = Vec<(f64, f64, Vec<[f64; W]>, Vec<[f64; W]>, Vec<[f64; W]>, Vec<[f64; W]>)>;

fn lam_at<const W: usize>(hist: &LamHist<W>, t: f64) -> Option<Vec<[f64; W]>> {
    // the step with t_lo < t <= t_hi: steps are descending, so t_hi decreases
    let i = hist.partition_point(|e| e.0 >= t);
    let e = hist.get(i)?;
    if t > e.1 + 1e-12 * e.1.abs().max(1.0) {
        return None;
    }
    let h = e.1 - e.0;
    let th = ((t - e.0) / h).clamp(0.0, 1.0);
    Some((0..e.2.len()).map(|j| hermite(th, h, &e.2[j], &e.4[j], &e.3[j], &e.5[j])).collect())
}

impl Compiled {
    fn delay_terms<const W: usize>(&self, w: &Work<W>) -> Result<Vec<Term>, CoreError> {
        let mut out = vec![];
        for dl in &self.delays {
            let (Some(state), Some(dc)) = (dl.x_state, dl.d_simple) else {
                return Err(CoreError::unsupported(
                    "gradient (adjoint) of a delay() other than a state delayed by a number or a constant",
                    "delay",
                ));
            };
            let mut r = w.r.clone();
            lanes::run::<W>(&dl.d, &mut r);
            let d = r[dl.d_reg as usize][0];
            if !(d > 0.0 && d.is_finite()) {
                return Err(CoreError::unsupported("gradient (adjoint) of a delay() of zero, negative or NaN time", "delay"));
            }
            out.push(Term { sym: dl.sym, state, d, constant: dc });
        }
        Ok(out)
    }

    /// The registers at (t, y) with the delayed values from the forward interpolant (steps before `upto`).
    fn eval_delayed<const W: usize>(&self, w: &mut Work<W>, t: f64, y: &[[f64; W]], terms: &[Term], fwd: &Fwd<'_, W>, upto: usize) {
        w.r[0] = [t; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
        }
        for tm in terms {
            w.r[tm.sym as usize] = fwd.at(t - tm.d, upto)[tm.state];
        }
        lanes::run::<W>(&self.eval_tape, &mut w.r);
    }

    /// `z̄_k(t)` of every term for the adjoint `lam` at `t` (registers left at t).
    fn zbar<const W: usize>(&self, w: &mut Work<W>, t: f64, lam: &[[f64; W]], terms: &[Term], fwd: &Fwd<'_, W>) -> Vec<[f64; W]> {
        let ns = self.n_states();
        let y = fwd.at(t, usize::MAX);
        self.eval_delayed(w, t, &y, terms, fwd, usize::MAX);
        let (mut yb, mut pb) = (vec![[0.0; W]; ns], vec![[0.0; W]; self.const_regs.len() + self.discrete_regs.len()]);
        self.vjp(w, lam, &mut yb, &mut pb);
        terms.iter().map(|tm| self.adj(w, tm.sym)).collect()
    }

    /// The advanced source `S(t) = Σ_k e_{s_k} z̄_k(t + d_k)` from the adjoint already integrated.
    /// `side`: the time that decides whether `t + d_k` is past the end (the step's midpoint; a point off the steps:
    /// itself), so that a stage on a stop counts with its step.
    #[allow(clippy::too_many_arguments)]
    fn source<const W: usize>(&self, w: &mut Work<W>, t: f64, side: f64, t_end: f64, hist: &LamHist<W>, terms: &[Term], fwd: &Fwd<'_, W>) -> Result<Vec<[f64; W]>, CoreError> {
        let mut s = vec![[0.0; W]; self.n_states()];
        for (k, tm) in terms.iter().enumerate() {
            let ta = t + tm.d;
            if side + tm.d > t_end {
                continue;
            }
            let lam = lam_at(hist, ta.min(t_end))
                .ok_or_else(|| CoreError::Input(format!("internal: adjoint of delay(): no adjoint at {ta}")))?;
            let zb = self.zbar(w, ta.min(t_end), &lam, terms, fwd);
            for q in 0..W {
                s[tm.state][q] += zb[k][q];
            }
        }
        Ok(s)
    }

    /// `dλ/dt = -(Jᵀλ + S)` at t.
    #[allow(clippy::too_many_arguments)]
    fn lam_rate<const W: usize>(&self, w: &mut Work<W>, t: f64, side: f64, lam: &[[f64; W]], t_end: f64, hist: &LamHist<W>, terms: &[Term], fwd: &Fwd<'_, W>) -> Result<Vec<[f64; W]>, CoreError> {
        let s = self.source(w, t, side, t_end, hist, terms, fwd)?;
        let ns = self.n_states();
        let y = fwd.at(t, usize::MAX);
        self.eval_delayed(w, t, &y, terms, fwd, usize::MAX);
        let (mut rb, mut pb) = (vec![[0.0; W]; ns], vec![[0.0; W]; self.const_regs.len() + self.discrete_regs.len()]);
        self.vjp(w, lam, &mut rb, &mut pb);
        Ok((0..ns).map(|i| std::array::from_fn(|q| -(rb[i][q] + s[i][q]))).collect())
    }

    /// The output seeds at `t` into λ and the constants, with the delayed values; outputs that read one refused.
    #[allow(clippy::too_many_arguments)]
    fn delay_out_seeds<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        y: &[[f64; W]],
        times: &[f64],
        sel: &[u32],
        seeds: &[Vec<[f64; W]>],
        terms: &[Term],
        fwd: &Fwd<'_, W>,
        lam: &mut [[f64; W]],
        pbar: &mut [[f64; W]],
    ) -> Result<(), CoreError> {
        for k in (0..times.len()).filter(|&k| times[k] == t) {
            self.eval_delayed(w, t, y, terms, fwd, usize::MAX);
            self.out_adj(w, sel, &seeds[k], lam, pbar);
            if terms.iter().any(|tm| self.adj(w, tm.sym).iter().any(|&v| v != 0.0)) {
                return Err(CoreError::unsupported("gradient (adjoint) of outputs that read a delay()", "delay"));
            }
        }
        Ok(())
    }

    /// [`Adjoint::Interpolated`](super::Adjoint::Interpolated) of a model with `delay()` (module docs); returns
    /// `λ(t0)` with the start's share of the delays.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn interpolated_delay<const W: usize>(
        &self,
        w: &mut Work<W>,
        tab_fwd: &Tableau,
        steps: &[(f64, f64)],
        stored: &std::collections::HashMap<usize, Vec<[f64; W]>>,
        times: &[f64],
        sel: &[u32],
        seeds: &[Vec<[f64; W]>],
        o: &SimOptions,
        t_end: f64,
        g: &mut Gradient<W>,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        let tab = if tab_fwd.diag.iter().any(|&d| d > 0.0) && !tab_fwd.err.is_empty() { tab_fwd.clone() } else { Method::Sdirk4.tableau().unwrap() };
        let ns = self.n_states();
        let np = self.const_regs.len() + self.discrete_regs.len();
        let n = steps.len();
        w.hist = None;
        let terms = self.delay_terms(w)?;
        let dmin = terms.iter().map(|t| t.d).fold(f64::INFINITY, f64::min);
        // the forward solution: rates at the steps' ends, in order (each reads the steps before it)
        let y: Vec<Vec<[f64; W]>> = (0..=n)
            .map(|k| stored.get(&k).cloned().ok_or_else(|| CoreError::Input("internal: step state not recorded".into())))
            .collect::<Result<_, _>>()?;
        let mut fwd = Fwd { steps, y, f0: Vec::with_capacity(n), f1: Vec::with_capacity(n), t0: o.t0 };
        for k in 0..n {
            let (tk, hk) = steps[k];
            let mut f = vec![[0.0; W]; ns];
            let yk = fwd.y[k].clone();
            self.eval_delayed(w, tk, &yk, &terms, &fwd, k);
            self.rates_now(w, &mut f);
            fwd.f0.push(f.clone());
            let yk1 = fwd.y[k + 1].clone();
            self.eval_delayed(w, tk + hk, &yk1, &terms, &fwd, k);
            self.rates_now(w, &mut f);
            fwd.f1.push(f);
        }
        let mut tb = self.tblocks::<W>()?;
        let mut lam = vec![[0.0f64; W]; ns];
        let mut mu = vec![[0.0f64; W]; np];
        let mut y0x = vec![[0.0f64; W]; ns];
        let yend = fwd.y[n].clone();
        self.delay_out_seeds(w, t_end, &yend, times, sel, seeds, &terms, &fwd, &mut lam, &mut mu)?;
        // the stops: outputs, knots, t0, and where the delays carry a jump or a switch
        let mut stops = self.back_stops(&w.r, times, &[], o.t0, t_end);
        for tm in &terms {
            stops.extend((1..=4).map(|j| o.t0 + j as f64 * tm.d));
            stops.extend(times.iter().map(|&t| t - tm.d));
        }
        stops.retain(|&s| s >= o.t0 && s < t_end);
        stops.sort_by(|a, b| b.partial_cmp(a).unwrap());
        stops.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(1.0));
        let mut hist: LamHist<W> = Vec::new();
        let mut t = t_end;
        // (below the shortest delay: the advanced adjoint lies in a finished step)
        let cap = 0.999 * dmin;
        let mut h = ((t_end - o.t0).abs().max(1e-12) * 1e-3).min(cap);
        let mut kst: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; ns]; tab.s];
        let mut kp: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; np]; tab.s];
        let mut ky0: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; ns]; tab.s];
        let mut nu = vec![[0.0f64; W]; ns];
        let mut rb = vec![[0.0f64; W]; ns];
        let ctl = crate::rk::Controller::default();
        // (the rates at a step's ends: as seen from inside the step below them)
        let mut dl_hi = self.lam_rate(w, t, t - 1e-9 * dmin, &lam, t_end, &hist, &terms, &fwd)?;
        for stop in stops {
            while t > stop {
                if g.backward_steps > o.max_steps {
                    return Err(CoreError::SolveFailed { lane: None, reason: "adjoint: too many steps".into(), time: t });
                }
                let mut hh = h.min(cap);
                let mut last = false;
                if t - hh <= stop {
                    hh = t - stop;
                    last = true;
                }
                // one DIRK step in reversed time: dλ/dτ = Jᵀλ + S, dμ/dτ = f_pᵀλ (+ the delays' shares)
                for s in 0..tab.s {
                    let ts = t - tab.c[s] * hh;
                    let mid = t - 0.5 * hh;
                    let src = self.source(w, ts, mid, t_end, &hist, &terms, &fwd)?;
                    let ys = fwd.at(ts, usize::MAX);
                    self.eval_delayed(w, ts, &ys, &terms, &fwd, usize::MAX);
                    let r: Vec<[f64; W]> = (0..ns)
                        .map(|i| {
                            let mut acc = lam[i];
                            for l in 0..s {
                                let a = hh * tab.a[s][l];
                                for q in 0..W {
                                    acc[q] += a * kst[l][i][q];
                                }
                            }
                            acc
                        })
                        .collect();
                    let mut pb = vec![[0.0; W]; np];
                    let lam_s: Vec<[f64; W]> = if tab.diag[s] == 0.0 {
                        for v in rb.iter_mut() {
                            *v = [0.0; W];
                        }
                        self.vjp(w, &r, &mut rb, &mut pb);
                        r.clone()
                    } else {
                        let gg = hh * tab.diag[s];
                        let rr: Vec<[f64; W]> = (0..ns).map(|i| std::array::from_fn(|q| r[i][q] + gg * src[i][q])).collect();
                        self.tsolve(w, &mut tb, gg, &rr, &mut nu, &mut rb, &mut pb)?;
                        nu.clone()
                    };
                    for i in 0..ns {
                        for q in 0..W {
                            kst[s][i][q] = rb[i][q] + src[i][q];
                        }
                    }
                    // the delays' shares at ts: z̄_k(ts) from the stage's adjoint
                    let zb = self.zbar(w, ts, &lam_s, &terms, &fwd);
                    for v in ky0[s].iter_mut() {
                        *v = [0.0; W];
                    }
                    for (k, tm) in terms.iter().enumerate() {
                        let ta = ts - tm.d;
                        if mid - tm.d <= o.t0 {
                            for q in 0..W {
                                ky0[s][tm.state][q] += zb[k][q];
                            }
                        } else if let Some(c) = tm.constant {
                            let ya = fwd.at(ta, usize::MAX);
                            self.eval_delayed(w, ta, &ya, &terms, &fwd, usize::MAX);
                            let mut f = vec![[0.0; W]; ns];
                            self.rates_now(w, &mut f);
                            for q in 0..W {
                                pb[c][q] -= zb[k][q] * f[tm.state][q];
                            }

                        }
                    }
                    kp[s] = pb;
                }
                let mut lnew = lam.clone();
                for s in 0..tab.s {
                    for i in 0..ns {
                        for q in 0..W {
                            lnew[i][q] += hh * tab.b[s] * kst[s][i][q];
                        }
                    }
                }
                let mut em = 0.0f64;
                for q in 0..W {
                    let lmax = lam.iter().chain(&lnew).map(|v| v[q].abs()).fold(0.0f64, f64::max);
                    let mut e2 = 0.0;
                    for i in 0..ns {
                        let mut e = 0.0;
                        for s in 0..tab.s.min(tab.err.len()) {
                            e += tab.err[s] * kst[s][i][q];
                        }
                        e *= hh;
                        let sc = o.rtol * lam[i][q].abs().max(lnew[i][q].abs()) + o.atol.max(o.rtol * 1e-3 * lmax) + 1e-300;
                        e2 += (e / sc).powi(2);
                    }
                    let v = if ns > 0 { (e2 / ns as f64).sqrt() } else { 0.0 };
                    em = em.max(if v.is_nan() { f64::INFINITY } else { v });
                }
                let fac = ctl.factor(em, [1.0, 1.0], em <= 1.0, false, tab.err_order);
                if em <= 1.0 {
                    for s in 0..tab.s {
                        for c in 0..np {
                            for q in 0..W {
                                mu[c][q] += hh * tab.b[s] * kp[s][c][q];
                            }
                        }
                        for i in 0..ns {
                            for q in 0..W {
                                y0x[i][q] += hh * tab.b[s] * ky0[s][i][q];
                            }
                        }
                    }
                    let t_lo = if last { stop } else { t - hh };
                    let dl_lo = self.lam_rate(w, t_lo, t_lo + 1e-9 * dmin, &lnew, t_end, &hist, &terms, &fwd)?;
                    hist.push((t_lo, t, lnew.clone(), lam.clone(), dl_lo.clone(), dl_hi.clone()));
                    // at a stop the source may jump: the next step's end rate from below it
                    dl_hi = if last { self.lam_rate(w, t_lo, t_lo - 1e-9 * dmin, &lnew, t_end, &hist, &terms, &fwd)? } else { dl_lo };
                    lam = lnew;
                    t = t_lo;
                    g.backward_steps += 1;
                    h = if last { h.max(hh * fac) } else { hh * fac };
                } else {
                    h = hh * fac;
                    if h < 1e-14 * t.abs().max(1.0) {
                        return Err(CoreError::SolveFailed { lane: None, reason: "adjoint: step size below its minimum".into(), time: t });
                    }
                }
            }
            if stop > o.t0 && times.iter().any(|&tt| tt == stop) {
                let ys = fwd.at(stop, usize::MAX);
                self.delay_out_seeds(w, stop, &ys, times, sel, seeds, &terms, &fwd, &mut lam, &mut mu)?;
                dl_hi = self.lam_rate(w, stop, stop - 1e-9 * dmin, &lam, t_end, &hist, &terms, &fwd)?;
            }
        }
        let y0 = fwd.y[0].clone();
        self.delay_out_seeds(w, o.t0, &y0, times, sel, seeds, &terms, &fwd, &mut lam, &mut mu)?;
        for c in 0..np {
            for q in 0..W {
                g.grad[c][q] += mu[c][q];
            }
        }
        Ok((0..ns).map(|i| std::array::from_fn(|q| lam[i][q] + y0x[i][q])).collect())
    }
}
