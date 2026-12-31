//! The continuous adjoint of a model with `delay()` (SOLVER_GAPS G-11, [`Adjoint::Interpolated`] only).
//!
//! For `y' = f(t, y, z)` with delayed values `z_k(t) = X_k(t - d_k, y(t - d_k), p)` (`delay(X_k, d_k)`: any expression
//! of time, states, constants and discrete variables, delayed by `d_k = D_k(p)`, a number or an expression of
//! constants; before t0 the history is the start), the adjoint `λ` in forward time obeys
//!
//! `λ'(t) = -J(t)ᵀ λ(t) - Σ_k (∂X_k/∂y)(t)ᵀ z̄_k(t + d_k)` for `t + d_k <= T`, with `z̄_k(t) = (∂f/∂z_k)(t)ᵀ λ(t)`,
//!
//! the advanced term read from the adjoint already integrated (the backward steps are capped at the shortest delay,
//! so `t + d_k` always lies in a finished step; `λ` is kept as a cubic Hermite per backward step). The gradient
//! gets, besides `∫ f_pᵀ λ`, `∫ z̄_k(t) (∂X_k/∂p)(t - d_k) dt`, the delay's share `-∫ z̄_k(t) Ẋ_k(t - d_k) dt ∂D_k/∂p`
//! (`Ẋ = ∂X/∂t + (∂X/∂y) y'`, only `∂X/∂t` before t0, where the history does not move), and the start states
//! `∫_{t0}^{t0 + d_k} (∂X_k/∂y)ᵀ z̄_k dt` (the history before t0 is the start). An output that reads `z_k` at `t_i`
//! with adjoint seed `a` adds the same terms at the single time `t_i - d_k`: a jump `(∂X_k/∂y)ᵀ a` of `λ` there
//! (or into the start), `(∂X_k/∂p)ᵀ a` and `-a Ẋ_k ∂D_k/∂p`. `∂X/∂·` and `∂D/∂p` come from each delay's reverse
//! tapes. The forward solution and its delayed values come from the cubic Hermite interpolant of the stored steps,
//! as the forward run's history. Refused: a `d` that changes in time, an `X` that reads an assignment, events (the
//! discrete adjoint below takes them), steady-state starts.

use super::{hermite, Gradient};
use crate::rk::{Method, Tableau};
use crate::solver::{Compiled, SimOptions, Work};
use pkt_kernels::lanes;
use pkt_model::error::CoreError;

/// One delay: its index in `Compiled::delays`, its register, its value `d` and `∂d/∂c` per constant (lane 0, as `d`).
struct Term {
    k: usize,
    sym: u32,
    d: f64,
    dgrad: Vec<(usize, f64)>,
}

/// `(∂X/∂t, ∂X/∂y, ∂X/∂p)` times a seed (`p`: constants, then discrete variables).
type XGrad<const W: usize> = ([f64; W], Vec<[f64; W]>, Vec<[f64; W]>);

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
        for (k, dl) in self.delays.iter().enumerate() {
            if !dl.constant_d {
                return Err(CoreError::unsupported("gradient (adjoint) of a delay() whose delay changes in time", "delay"));
            }
            if !dl.x_plain {
                return Err(CoreError::unsupported(
                    "gradient (adjoint) of a delay() whose value reads an assignment (write it in states and constants)",
                    "delay",
                ));
            }
            let mut r = w.r.clone();
            lanes::run::<W>(&dl.d, &mut r);
            let d = r[dl.d_reg as usize][0];
            if !(d > 0.0 && d.is_finite()) {
                return Err(CoreError::unsupported("gradient (adjoint) of a delay() of zero, negative or NaN time", "delay"));
            }
            for &a in &self.adj_regs {
                r[a as usize] = [0.0; W];
            }
            r[dl.d_seed as usize] = [1.0; W];
            lanes::run::<W>(&dl.d_adj, &mut r);
            let dgrad: Vec<(usize, f64)> = self
                .const_regs
                .iter()
                .enumerate()
                .map(|(c, reg)| (c, r[self.adj_of[reg] as usize][0]))
                .filter(|&(_, v)| v != 0.0)
                .collect();
            out.push(Term { k, sym: dl.sym, d, dgrad });
        }
        Ok(out)
    }

    /// `X_k` at time `ta` and states `y` (the registers left at that point).
    fn x_value<const W: usize>(&self, w: &mut Work<W>, k: usize, ta: f64, y: &[[f64; W]]) -> [f64; W] {
        let dl = &self.delays[k];
        w.r[0] = [ta; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
        }
        lanes::run::<W>(&dl.x, &mut w.r);
        w.r[dl.x_reg as usize]
    }

    /// `seed (∂X_k/∂t, ∂X_k/∂y, ∂X_k/∂p)` at time `ta` and states `y` (the registers left at that point).
    fn x_vjp<const W: usize>(&self, w: &mut Work<W>, k: usize, ta: f64, y: &[[f64; W]], seed: [f64; W]) -> XGrad<W> {
        let dl = &self.delays[k];
        self.x_value(w, k, ta, y);
        self.zero_adj(w);
        w.r[dl.t_adj as usize] = [0.0; W];
        w.r[dl.x_seed as usize] = seed;
        lanes::run::<W>(&dl.x_adj, &mut w.r);
        let ay = self.state_regs.iter().map(|r| self.adj(w, *r)).collect();
        let ap = self.const_regs.iter().chain(&self.discrete_regs).map(|r| self.adj(w, *r)).collect();
        (w.r[dl.t_adj as usize], ay, ap)
    }

    /// The registers at (t, y) with the delayed values from the forward interpolant (steps before `upto`).
    fn eval_delayed<const W: usize>(&self, w: &mut Work<W>, t: f64, y: &[[f64; W]], terms: &[Term], fwd: &Fwd<'_, W>, upto: usize) {
        let z: Vec<[f64; W]> = terms.iter().map(|tm| self.x_value(w, tm.k, t - tm.d, &fwd.at(t - tm.d, upto))).collect();
        w.r[0] = [t; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
        }
        for (tm, v) in terms.iter().zip(z) {
            w.r[tm.sym as usize] = v;
        }
        lanes::run::<W>(&self.eval_tape, &mut w.r);
    }

    /// A delayed value's adjoint `a` (of `z_k` at `ta + d_k`) taken at `ta`: into the constants (`∂X/∂p`, the
    /// delay's share), and `(∂X/∂y)ᵀ a` returned (for `λ` after t0, for the start before it).
    #[allow(clippy::too_many_arguments)]
    fn delayed_share<const W: usize>(
        &self,
        w: &mut Work<W>,
        tm: &Term,
        ta: f64,
        before: bool,
        a: [f64; W],
        fwd: &Fwd<'_, W>,
        terms: &[Term],
        pb: &mut [[f64; W]],
    ) -> Vec<[f64; W]> {
        let ya = fwd.at(ta, usize::MAX);
        let (at, ay, ap) = self.x_vjp(w, tm.k, ta, &ya, a);
        for (p, v) in pb.iter_mut().zip(&ap) {
            for q in 0..W {
                p[q] += v[q];
            }
        }
        if !tm.dgrad.is_empty() {
            let mut xdot = at;
            if !before {
                self.eval_delayed(w, ta, &ya, terms, fwd, usize::MAX);
                let mut f = vec![[0.0; W]; self.n_states()];
                self.rates_now(w, &mut f);
                for (i, fi) in f.iter().enumerate() {
                    for q in 0..W {
                        xdot[q] += ay[i][q] * fi[q];
                    }
                }
            }
            for &(c, g) in &tm.dgrad {
                for q in 0..W {
                    pb[c][q] -= xdot[q] * g;
                }
            }
        }
        ay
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
            let yt = fwd.at(t, usize::MAX);
            let (_, ay, _) = self.x_vjp(w, tm.k, t, &yt, zb[k]);
            for (si, ai) in s.iter_mut().zip(&ay) {
                for q in 0..W {
                    si[q] += ai[q];
                }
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

    /// The output seeds at `t` into λ and the constants, with the delayed values; the seeds of the delayed values
    /// an output reads go to `pending` as `(t - d_k, k, seed)` (applied there: `delayed_share`).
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
        pending: &mut Vec<(f64, usize, [f64; W])>,
    ) -> Result<(), CoreError> {
        for k in (0..times.len()).filter(|&k| times[k] == t) {
            self.eval_delayed(w, t, y, terms, fwd, usize::MAX);
            self.out_adj(w, sel, &seeds[k], lam, pbar);
            for (j, tm) in terms.iter().enumerate() {
                let a = self.adj(w, tm.sym);
                if a.iter().any(|&v| v != 0.0) {
                    pending.push((t - tm.d, j, a));
                }
            }
        }
        Ok(())
    }

    /// Applies the pending delayed seeds at `at` (within rounding; at or before t0 when `start`): `λ` gets the
    /// jumps after t0, `y0x` those at or before it.
    #[allow(clippy::too_many_arguments)]
    fn apply_pending<const W: usize>(
        &self,
        w: &mut Work<W>,
        at: f64,
        start: bool,
        t0: f64,
        pending: &mut Vec<(f64, usize, [f64; W])>,
        terms: &[Term],
        fwd: &Fwd<'_, W>,
        lam: &mut [[f64; W]],
        y0x: &mut [[f64; W]],
        mu: &mut [[f64; W]],
    ) -> bool {
        let tol = 1e-12 * at.abs().max(1.0);
        let mut any = false;
        let mut rest = vec![];
        for (ta, j, a) in std::mem::take(pending) {
            let here = if start { ta <= t0 + tol } else { (ta - at).abs() <= tol };
            if !here {
                rest.push((ta, j, a));
                continue;
            }
            let before = ta <= t0 + tol;
            let ay = self.delayed_share(w, &terms[j], ta, before, a, fwd, terms, mu);
            let into = if before { &mut *y0x } else { &mut *lam };
            for (x, v) in into.iter_mut().zip(&ay) {
                for q in 0..W {
                    x[q] += v[q];
                }
            }
            any = true;
        }
        *pending = rest;
        any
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
        let mut pending: Vec<(f64, usize, [f64; W])> = vec![];
        let yend = fwd.y[n].clone();
        self.delay_out_seeds(w, t_end, &yend, times, sel, seeds, &terms, &fwd, &mut lam, &mut mu, &mut pending)?;
        self.apply_pending(w, 0.0, true, o.t0, &mut pending, &terms, &fwd, &mut lam, &mut y0x, &mut mu);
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
                    // the delays' shares at ts: z̄_k(ts) from the stage's adjoint, taken at ts - d_k
                    let zb = self.zbar(w, ts, &lam_s, &terms, &fwd);
                    for v in ky0[s].iter_mut() {
                        *v = [0.0; W];
                    }
                    for (k, tm) in terms.iter().enumerate() {
                        let before = mid - tm.d <= o.t0;
                        let ay = self.delayed_share(w, tm, ts - tm.d, before, zb[k], &fwd, &terms, &mut pb);
                        if before {
                            for (x, v) in ky0[s].iter_mut().zip(&ay) {
                                for q in 0..W {
                                    x[q] += v[q];
                                }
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
            let mut jumped = false;
            if stop > o.t0 && times.iter().any(|&tt| tt == stop) {
                let ys = fwd.at(stop, usize::MAX);
                self.delay_out_seeds(w, stop, &ys, times, sel, seeds, &terms, &fwd, &mut lam, &mut mu, &mut pending)?;
                self.apply_pending(w, 0.0, true, o.t0, &mut pending, &terms, &fwd, &mut lam, &mut y0x, &mut mu);
                jumped = true;
            }
            if stop > o.t0 && self.apply_pending(w, stop, false, o.t0, &mut pending, &terms, &fwd, &mut lam, &mut y0x, &mut mu) {
                jumped = true;
            }
            if jumped {
                dl_hi = self.lam_rate(w, stop, stop - 1e-9 * dmin, &lam, t_end, &hist, &terms, &fwd)?;
            }
        }
        let y0 = fwd.y[0].clone();
        self.delay_out_seeds(w, o.t0, &y0, times, sel, seeds, &terms, &fwd, &mut lam, &mut mu, &mut pending)?;
        self.apply_pending(w, 0.0, true, o.t0, &mut pending, &terms, &fwd, &mut lam, &mut y0x, &mut mu);
        if !pending.is_empty() {
            return Err(CoreError::Input("internal: adjoint of delay(): a delayed output seed was not applied".into()));
        }
        for c in 0..np {
            for q in 0..W {
                g.grad[c][q] += mu[c][q];
            }
        }
        Ok((0..ns).map(|i| std::array::from_fn(|q| lam[i][q] + y0x[i][q])).collect())
    }
}

/// The discrete adjoint's pending adjoints of the history: per step end, of its state and of its rate (the Hermite
/// nodes the delayed values are read from; at an event, `y`/`f` after it and `y_end`/`f_end` before it), and of the
/// start (the history before t0).
struct Nodes<const W: usize> {
    y: Vec<Vec<[f64; W]>>,
    f: Vec<Vec<[f64; W]>>,
    y_end: Vec<Vec<[f64; W]>>,
    f_end: Vec<Vec<[f64; W]>>,
    start: Vec<[f64; W]>,
    /// how each step end's time is set
    time: Vec<NodeTime>,
    /// per event node, dL/dτ of what moves with the instant (the delays' stops it placed)
    tau_ev: Vec<[f64; W]>,
}

/// How a step end's time is set: by a fixed stop; by a delay's stop `a + j d_m` (`a` t0, a knot, or the event at
/// node `base`); by an event (whose time the jump conditions differentiate); or by the step before it (its time plus
/// the step size the controller chose).
#[derive(Clone, Copy, PartialEq)]
enum NodeTime {
    Fixed,
    Delay(usize, f64, Option<usize>),
    Event,
    Free,
}

/// Which of a node's two sides: after its events (or the only one) or before them.
#[derive(Clone, Copy, PartialEq)]
enum Side {
    After,
    Before,
}

impl Compiled {
    /// The discrete adjoint of a run with delay() (every step stored): the forward map differentiated with its
    /// history, the cubic Hermite of the steps' end states and rates. A stage or output that reads `z_k` at `t`
    /// gives its adjoint `a` to `X_k` at `t - d_k`: `(∂X/∂y)ᵀ a` into the nodes of the step read there (or the
    /// start before t0), `(∂X/∂p)ᵀ a`, and `-a Ẋ ∂d_k/∂p` (`Ẋ = ∂X/∂t + ∂X/∂y H'`) into the constants. A node's
    /// state adjoint joins the sweep's when it reaches the node; its rate adjoint goes through the rates there (the
    /// node's rate reads delayed values in turn). The steps' times move with the delays' stops (`a + j d`, a = t0,
    /// a knot or an event), so each step end's time has an adjoint too: from the steps beside it (stage times, step
    /// length), the history reads (the Hermite's ends) and the read times; a stop's goes to the constants as
    /// `j ∂d/∂p` (and to its event's time), a free end's to the end before it (the controller's step sizes are not
    /// differentiated, as everywhere). At an event the history has two sides (before and after the jump); the jump
    /// conditions (`events.rs`) take the instant's time, with what its stops add to dL/dτ (the delayed
    /// discontinuities `τ + j d` moving with it), while the mesh's own share at the instant is the jump conditions'
    /// `λ⁻·f⁻ - λ⁺·f⁺` and not counted again. On return `ybar` is dL/dy before the events at t0.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn discrete_delay<const W: usize>(
        &self,
        w: &mut Work<W>,
        tb: &mut super::TBlocks<W>,
        d: &mut super::Disc<W>,
        stored: &std::collections::HashMap<usize, Vec<[f64; W]>>,
        times: &[f64],
        ybar: &mut [[f64; W]],
        g: &mut Gradient<W>,
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        let n = d.steps.len();
        let terms = self.delay_terms(w)?;
        let y: Vec<Vec<[f64; W]>> = (0..=n)
            .map(|k| stored.get(&k).cloned().ok_or_else(|| CoreError::Input("internal: step state not recorded".into())))
            .collect::<Result<_, _>>()?;
        if w.hist.is_none() {
            return Err(CoreError::Input("internal: discrete adjoint of delay(): no history".into()));
        }
        let t0 = d.o.t0;
        let node_t = |k: usize| if k == 0 { t0 } else { d.steps[k - 1].0 + d.steps[k - 1].1 };
        // the state before a node's events
        let before = |k: usize| d.jumps.at(k).first().map(|j| j.snaps[0].clone());
        // how the step ends' times are set (as the forward run places its stops)
        let knots: Vec<f64> = self.knots(&w.r).collect();
        let same = |a: f64, b: f64| (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0);
        let events: Vec<(f64, usize)> =
            (1..=n).filter(|&k| !d.jumps.at(k).is_empty()).map(|k| (node_t(k), k)).collect();
        let mut time = vec![NodeTime::Fixed; n + 1];
        for k in 1..=n {
            let tk = node_t(k);
            if !d.jumps.at(k).is_empty() {
                time[k] = NodeTime::Event;
                continue;
            }
            if k == n || times.iter().any(|&t| same(t, tk)) || knots.iter().any(|&b| same(b, tk)) {
                continue;
            }
            let mut c = NodeTime::Free;
            let bases = std::iter::once((t0, None)).chain(knots.iter().map(|&b| (b, None))).chain(
                events.iter().filter(|e| e.1 < k).map(|&(te, e)| (te, Some(e))),
            );
            'find: for (a, base) in bases {
                for (m, tm) in terms.iter().enumerate() {
                    for j in 1..=4 {
                        if same(a + j as f64 * tm.d, tk) {
                            c = NodeTime::Delay(m, j as f64, base);
                            break 'find;
                        }
                    }
                }
            }
            time[k] = c;
        }
        // the forward history rebuilt: rates at both ends of every step (the end before its events), each reading the
        // steps before it, under the step's discrete variables
        w.hist.as_mut().unwrap().seg.clear();
        let mut f = vec![[0.0; W]; ns];
        for k in 0..n {
            let (tk, hk) = d.steps[k];
            self.set_discrete(w, d.jumps.d_for(k));
            w.hist.as_mut().unwrap().step_t = tk;
            self.eval_at(w, tk, &y[k]);
            self.rates_now(w, &mut f);
            let f0 = f.clone();
            let y1 = before(k + 1).map_or_else(|| y[k + 1].clone(), |s| s.0);
            self.eval_at(w, tk + hk, &y1);
            self.rates_now(w, &mut f);
            let held = self.held_now(w);
            w.hist.as_mut().unwrap().seg.push(crate::solver::Segment { t: tk, h: hk, y0: y[k].clone(), f0, y1, f1: f.clone(), held });
        }
        let zero = || vec![vec![[0.0; W]; ns]; n + 1];
        let mut nodes = Nodes {
            y: zero(),
            f: zero(),
            y_end: zero(),
            f_end: zero(),
            start: vec![[0.0; W]; ns],
            time,
            tau_ev: vec![[0.0; W]; n + 1],
        };
        d.dseeds = Some(std::cell::RefCell::new(super::DelayAcc { seeds: vec![], tau: vec![[0.0; W]; n + 1] }));
        self.add_outputs(w, d, n, &y[n], ybar, &mut g.grad);
        let mut m = n;
        loop {
            self.set_discrete(w, d.jumps.d_for(m));
            self.node_back(w, d, m, node_t(m), &y[m], Side::After, &terms, &mut nodes, ybar, &mut g.grad)?;
            let jumps = d.jumps.at(m);
            if !jumps.is_empty() {
                let mut extra = std::mem::replace(&mut nodes.tau_ev[m], [0.0; W]);
                for j in jumps.iter().rev() {
                    self.jump_back_with(w, j, j.t > t0, ybar, &mut g.grad, extra)?;
                    extra = [0.0; W];
                }
                if m > 0 {
                    let (yb4, d4) = before(m).expect("an event");
                    self.set_discrete(w, &d4);
                    self.node_back(w, d, m, node_t(m), &yb4, Side::Before, &terms, &mut nodes, ybar, &mut g.grad)?;
                }
            } else if m > 0 {
                // the end rate of the step before (read from the left: a jump of the history comes back through the
                // delays as a jump of the rates here)
                self.node_back(w, d, m, node_t(m), &y[m], Side::Before, &terms, &mut nodes, ybar, &mut g.grad)?;
            }
            if m == 0 {
                break;
            }
            self.back_step(w, tb, d, m - 1, &y[m - 1], ybar, g)?;
            if m == 1 {
                self.add_outputs(w, d, 0, &y[0], ybar, &mut g.grad);
            }
            self.drain_seeds(w, d, &terms, &mut nodes, &mut g.grad);
            // node m's time adjoint is complete: the steps beside it are swept
            let mut acc = d.dseeds.as_ref().unwrap().borrow_mut();
            let tb_m = std::mem::replace(&mut acc.tau[m], [0.0; W]);
            match nodes.time[m] {
                NodeTime::Fixed | NodeTime::Event => {}
                NodeTime::Free => {
                    for q in 0..W {
                        acc.tau[m - 1][q] += tb_m[q];
                    }
                }
                NodeTime::Delay(k, j, base) => {
                    for &(c, gc) in &terms[k].dgrad {
                        for q in 0..W {
                            g.grad[c][q] += j * tb_m[q] * gc;
                        }
                    }
                    if let Some(e) = base {
                        for q in 0..W {
                            nodes.tau_ev[e][q] += tb_m[q];
                        }
                    }
                }
            }
            drop(acc);
            m -= 1;
        }
        // the history before t0 is the start before its events
        for (a, b) in ybar.iter_mut().zip(&nodes.start) {
            for q in 0..W {
                a[q] += b[q];
            }
        }
        d.dseeds = None;
        Ok(())
    }

    /// The delayed seeds queued so far into the nodes, then one side of node `k` into the sweep: its state's
    /// adjoint into `ybar`, its rate's through the rates at the node, state `yk` (whose own delayed seeds go to
    /// earlier nodes). The discrete registers hold the side's values.
    #[allow(clippy::too_many_arguments)]
    fn node_back<const W: usize>(
        &self,
        w: &mut Work<W>,
        d: &super::Disc<W>,
        k: usize,
        tk: f64,
        yk: &[[f64; W]],
        side: Side,
        terms: &[Term],
        nodes: &mut Nodes<W>,
        ybar: &mut [[f64; W]],
        pb: &mut [[f64; W]],
    ) -> Result<(), CoreError> {
        for _round in 0..4 {
            self.drain_seeds(w, d, terms, nodes, pb);
            let (ny, nf) = match side {
                Side::After => (&mut nodes.y[k], &mut nodes.f[k]),
                Side::Before => (&mut nodes.y_end[k], &mut nodes.f_end[k]),
            };
            for (a, b) in ybar.iter_mut().zip(ny.iter_mut()) {
                for q in 0..W {
                    a[q] += b[q];
                }
                *b = [0.0; W];
            }
            if nf.iter().all(|v| v.iter().all(|&x| x == 0.0)) {
                return Ok(());
            }
            let fb = std::mem::replace(nf, vec![[0.0; W]; yk.len()]);
            // the history read from the right after the node, from the left before it
            w.hist.as_mut().unwrap().step_t = match side {
                Side::After => tk,
                Side::Before => d.steps[k - 1].0,
            };
            self.eval_at(w, tk, yk);
            let mut yb = vec![[0.0; W]; yk.len()];
            self.vjp(w, &fb, &mut yb, pb);
            let zs = self.delays.iter().map(|dl| self.adj(w, dl.sym)).collect();
            let ta = self.adj(w, 0);
            let mut acc = d.dseeds.as_ref().unwrap().borrow_mut();
            for q in 0..W {
                acc.tau[k][q] += ta[q];
            }
            acc.seeds.push((tk, side == Side::Before, zs, Some((k, 0.0))));
            drop(acc);
            for (a, b) in ybar.iter_mut().zip(&yb) {
                for q in 0..W {
                    a[q] += b[q];
                }
            }
        }
        Err(CoreError::Input(format!("internal: discrete adjoint of delay(): the node at {tk} does not settle")))
    }

    /// Each queued delayed seed `a` (of `z_k` read at `t`) into `X_k` at `t - d_k`, read as the forward history
    /// reads it (`set_delays`).
    fn drain_seeds<const W: usize>(&self, w: &mut Work<W>, d: &super::Disc<W>, terms: &[Term], nodes: &mut Nodes<W>, pb: &mut [[f64; W]]) {
        let queued = std::mem::take(&mut d.dseeds.as_ref().unwrap().borrow_mut().seeds);
        let t0 = d.o.t0;
        for (t, left, zs, route) in queued {
            for (tm, a) in terms.iter().zip(&zs) {
                if a.iter().all(|&v| v == 0.0) {
                    continue;
                }
                let ta = t - tm.d;
                let tol = 1e-12 * ta.abs().max(1.0);
                let pure = self.delays[tm.k].pure;
                // the step read: (index, θ, h, its ends), none before t0 or for an X of time and constants only
                let read = {
                    let h = w.hist.as_ref().unwrap();
                    if pure || (ta <= t0 + tol && (ta < t0 - tol || h.seg.is_empty())) {
                        None
                    } else {
                        let m = h.seg.partition_point(|s| if left { s.t < ta - tol } else { s.t <= ta + tol });
                        let j = m.saturating_sub(1);
                        h.seg.get(j).map(|s| {
                            // a read at a step's end within rounding is at it (no weight on the far end)
                            let x = (ta - s.t) / s.h;
                            let x = if x.abs() <= 1e-12 { 0.0 } else if (x - 1.0).abs() <= 1e-12 { 1.0 } else { x };
                            (j, x, s.h, s.y0.clone(), s.f0.clone(), s.y1.clone(), s.f1.clone())
                        })
                    }
                };
                let ya = match &read {
                    Some((_, x, hh, y0, f0, y1, f1)) => {
                        (0..y0.len()).map(|i| hermite(*x, *hh, &y0[i], &f0[i], &y1[i], &f1[i])).collect()
                    }
                    None => w.hist.as_ref().unwrap().seg.first().map_or_else(|| w.y.clone(), |s| s.y0.clone()),
                };
                let (at, ay, ap) = self.x_vjp(w, tm.k, ta, &ya, *a);
                for (p, v) in pb.iter_mut().zip(&ap) {
                    for q in 0..W {
                        p[q] += v[q];
                    }
                }
                let mut xdot = at;
                let mut acc = d.dseeds.as_ref().unwrap().borrow_mut();
                match read {
                    None if !pure => {
                        for (s, v) in nodes.start.iter_mut().zip(&ay) {
                            for q in 0..W {
                                s[q] += v[q];
                            }
                        }
                    }
                    None => {}
                    Some((j, x, hh, y0, f0, y1, f1)) => {
                        let (x2, x3) = (x * x, x * x * x);
                        let (ca, cb, cc, ce) = (2.0 * x3 - 3.0 * x2 + 1.0, x3 - 2.0 * x2 + x, -2.0 * x3 + 3.0 * x2, x3 - x2);
                        let (da, db, dc, de) = (6.0 * x2 - 6.0 * x, 3.0 * x2 - 4.0 * x + 1.0, -6.0 * x2 + 6.0 * x, 3.0 * x2 - 2.0 * x);
                        // the step's far end: its state before the events there, its rate the step's own end rate
                        let end_ev = nodes.time[j + 1] == NodeTime::Event;
                        for i in 0..ay.len() {
                            for q in 0..W {
                                let v = ay[i][q];
                                nodes.y[j][i][q] += ca * v;
                                nodes.f[j][i][q] += hh * cb * v;
                                if end_ev {
                                    nodes.y_end[j + 1][i][q] += cc * v;
                                } else {
                                    nodes.y[j + 1][i][q] += cc * v;
                                }
                                nodes.f_end[j + 1][i][q] += hh * ce * v;
                                // H' (in time) and the Hermite's dependence on its ends' times
                                let hp = da * y0[i][q] / hh + db * f0[i][q] + dc * y1[i][q] / hh + de * f1[i][q];
                                let gh = cb * f0[i][q] + ce * f1[i][q];
                                xdot[q] += v * hp;
                                acc.tau[j][q] += v * ((x - 1.0) * hp - gh);
                                acc.tau[j + 1][q] += v * (-x * hp + gh);
                            }
                        }
                    }
                }
                for &(c, gc) in &tm.dgrad {
                    for q in 0..W {
                        pb[c][q] -= xdot[q] * gc;
                    }
                }
                if let Some((k, c)) = route {
                    for q in 0..W {
                        acc.tau[k][q] += (1.0 - c) * xdot[q];
                        if c != 0.0 {
                            acc.tau[k + 1][q] += c * xdot[q];
                        }
                    }
                }
            }
        }
    }
}
