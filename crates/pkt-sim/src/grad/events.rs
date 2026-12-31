//! The adjoint across events (`adjoint.rs`): the jump conditions of the sensitivity "saltation" formula, as in the
//! adjoint event handling of CVODES-based tools (AMICI; Hiskens and Pai, "Trajectory sensitivity analysis of hybrid
//! systems", IEEE Trans. Circuits Syst. I 47, 2000).
//!
//! At an event instant τ the state x = (y, d) (states, discrete variables) jumps to x⁺ = G(x⁻, τ, p). With a = dL/dx⁺
//! (and dL/dp so far), backward:
//!
//! - the transposed Jacobian of G: a⁻ = G_x^T a, dL/dp += G_p^T a, one execution at a time in reverse (an execution
//!   overwrites its targets by the values of the snapshot it took them from);
//! - where τ moves with p (it is the root of g(τ, x(τ), p) = 0: g = time - T(p) for a time event, the trigger's margin
//!   for a state event): c = dL/dτ = a⁻·f⁻ + G_τ^T a - a·f⁺ (f the rates, zero for discrete variables), and with
//!   dτ/dθ = -(g_x s + g_θ)/ġ, ġ = g_t + g_x f⁻:  a⁻ -= c g_x/ġ,  dL/dp -= c g_p/ġ.

use crate::solver::{Compiled, Jump, TriggerKind, Work};
use pkt_kernels::lanes;
use pkt_model::error::CoreError;

/// The events of a recorded run, placed among its steps.
pub(crate) struct Jumps<const W: usize> {
    pub(crate) list: Vec<Jump<W>>,
    /// per jump, the number of accepted steps before it
    pub(crate) idx: Vec<usize>,
    /// the discrete variables before the first
    pub(crate) d0: Vec<[f64; W]>,
}

impl<const W: usize> Jumps<W> {
    pub(crate) fn new(list: Vec<Jump<W>>, steps: &[(f64, f64)], d_start: Vec<[f64; W]>) -> Self {
        let idx = list.iter().map(|j| steps.partition_point(|s| s.0 < j.t)).collect();
        let d0 = list.first().map_or(d_start, |j| j.snaps[0].1.clone());
        Jumps { list, idx, d0 }
    }

    /// The discrete variables from boundary `k` (after its jumps) to the next jump.
    pub(crate) fn d_for(&self, k: usize) -> &[[f64; W]] {
        let n = self.idx.partition_point(|&i| i <= k);
        if n == 0 {
            &self.d0
        } else {
            &self.list[n - 1].snaps.last().expect("a snapshot").1
        }
    }

    /// The jumps at boundary `k`.
    pub(crate) fn at(&self, k: usize) -> &[Jump<W>] {
        &self.list[self.idx.partition_point(|&i| i < k)..self.idx.partition_point(|&i| i <= k)]
    }
}

fn dot<const W: usize>(a: &[[f64; W]], b: &[[f64; W]]) -> [f64; W] {
    let mut s = [0.0; W];
    for (x, y) in a.iter().zip(b) {
        for q in 0..W {
            s[q] += x[q] * y[q];
        }
    }
    s
}

impl Compiled {
    pub(crate) fn set_discrete<const W: usize>(&self, w: &mut Work<W>, d: &[[f64; W]]) {
        for (&r, v) in self.discrete_regs.iter().zip(d) {
            w.r[r as usize] = *v;
        }
    }

    /// What the adjoint cannot differentiate, refused by name.
    pub(crate) fn refuse_adjoint_events(&self) -> Result<(), CoreError> {
        const WHAT: &str = "gradient (adjoint)";
        for ev in &self.events {
            let why = if ev.delay.is_some() {
                "an event with a delay"
            } else if ev.kind == TriggerKind::State && ev.state.margin_reg.is_none() {
                "a state event whose trigger is not one comparison (>, >=, <, <=)"
            } else if ev.assign.iter().any(|&(t, _)| self.const_regs.contains(&t)) {
                "an event that assigns a constant"
            } else {
                continue;
            };
            return Err(CoreError::unsupported(format!("{WHAT} of {why}"), &ev.id));
        }
        Ok(())
    }

    /// The registers at snapshot (y, d) of time `t`.
    fn at_snapshot<const W: usize>(&self, w: &mut Work<W>, t: f64, snap: &(Vec<[f64; W]>, Vec<[f64; W]>)) {
        self.set_discrete(w, &snap.1);
        self.eval_at(w, t, &snap.0);
    }

    fn rates_at<const W: usize>(&self, w: &mut Work<W>, t: f64, snap: &(Vec<[f64; W]>, Vec<[f64; W]>)) -> Vec<[f64; W]> {
        self.at_snapshot(w, t, snap);
        let mut f = vec![[0.0; W]; self.n_states()];
        for blk in &self.blocks {
            for (k, &s) in blk.states.iter().enumerate() {
                f[s] = w.r[blk.freg[k] as usize];
            }
        }
        f
    }

    /// Backward across one event instant. `lam`: the adjoint of the states; `pbar`: dL/dp (constants, then the
    /// discrete variables' adjoints). `moving`: false at t0, where the instant does not depend on p. Leaves the
    /// discrete registers at their values before the instant.
    pub(crate) fn jump_back<const W: usize>(
        &self,
        w: &mut Work<W>,
        j: &Jump<W>,
        moving: bool,
        lam: &mut [[f64; W]],
        pbar: &mut [[f64; W]],
    ) -> Result<(), CoreError> {
        self.jump_back_with(w, j, moving, lam, pbar, [0.0; W])
    }

    /// [`Compiled::jump_back`] with `dtau` added to dL/dτ (what else moves with the instant: with delay(), the
    /// stops `τ + j d` it places).
    pub(crate) fn jump_back_with<const W: usize>(
        &self,
        w: &mut Work<W>,
        j: &Jump<W>,
        moving: bool,
        lam: &mut [[f64; W]],
        pbar: &mut [[f64; W]],
        dtau: [f64; W],
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        let np = self.const_regs.len();
        let nd = self.discrete_regs.len();
        // where a register sits in the adjoint of x = (states, discrete variables)
        let slot = |r: u32| {
            self.state_regs
                .iter()
                .position(|&s| s == r)
                .or_else(|| self.discrete_regs.iter().position(|&d| d == r).map(|j| ns + j))
        };
        let eadj = |r: u32| self.event_adj.iter().find(|e| e.0 == r).map(|e| e.1).expect("an input's adjoint register");
        let time_adj = eadj(0) as usize;
        let x_adj: Vec<usize> =
            self.state_regs.iter().chain(&self.discrete_regs).map(|&r| eadj(r) as usize).collect();
        let p_adj: Vec<usize> = self.const_regs.iter().map(|&r| eadj(r) as usize).collect();
        let zero = |w: &mut Work<W>| {
            for &(_, a) in &self.event_adj {
                w.r[a as usize] = [0.0; W];
            }
        };

        let mut after: Vec<[f64; W]> = lam.iter().chain(&pbar[np..]).copied().collect();
        let out: Vec<[f64; W]> = after[..ns].to_vec();
        let mut extra = vec![vec![[0.0f64; W]; ns + nd]; j.ops.len() + 1];
        let mut tbar = [0.0f64; W];
        for (k, op) in j.ops.iter().enumerate().rev() {
            let ev = &self.events[op.event];
            // the targets' values were replaced: their adjoint goes to what the values read
            let mut seed: Vec<[f64; W]> = vec![];
            for &(target, _) in &ev.assign {
                let i = slot(target).ok_or_else(|| {
                    CoreError::unsupported("gradient (adjoint) of an event that assigns a constant", &ev.id)
                })?;
                let mut v = [0.0; W];
                for q in 0..W {
                    if op.mask[q] {
                        v[q] = after[i][q];
                        after[i][q] = 0.0;
                    }
                }
                seed.push(v);
            }
            let mut done: Vec<usize> = vec![];
            for q0 in 0..W {
                let s = op.src[q0];
                if !op.mask[q0] || done.contains(&s) {
                    continue;
                }
                done.push(s);
                self.at_snapshot(w, j.t, &j.snaps[s]);
                lanes::run::<W>(&ev.value_tape, &mut w.r);
                zero(w);
                for (&r, v) in ev.adj_value_seeds.iter().zip(&seed) {
                    w.r[r as usize] = std::array::from_fn(|q| if op.mask[q] && op.src[q] == s { v[q] } else { 0.0 });
                }
                lanes::run::<W>(&ev.adj_value, &mut w.r);
                let into = if s == k { &mut after } else { &mut extra[s] };
                for (i, &a) in x_adj.iter().enumerate() {
                    for q in 0..W {
                        into[i][q] += w.r[a][q];
                    }
                }
                for (c, &a) in p_adj.iter().enumerate() {
                    for q in 0..W {
                        pbar[c][q] += w.r[a][q];
                    }
                }
                for q in 0..W {
                    tbar[q] += w.r[time_adj][q];
                }
            }
            for (a, e) in after.iter_mut().zip(&extra[k]) {
                for q in 0..W {
                    a[q] += e[q];
                }
            }
        }

        if moving && !j.roots.is_empty() {
            let f_plus = self.rates_at(w, j.t, j.snaps.last().expect("a snapshot"));
            let f_minus = self.rates_at(w, j.t, &j.snaps[0]);
            let (before, later) = (dot(&after[..ns], &f_minus), dot(&out, &f_plus));
            let c: [f64; W] = std::array::from_fn(|q| before[q] + tbar[q] - later[q] + dtau[q]);
            // per root, (g_x, g_p) / ġ; every root of the instant must move it alike
            let mut first: Vec<Option<Vec<f64>>> = vec![None; W];
            let mut vx = vec![[0.0f64; W]; ns + nd];
            let mut vp = vec![[0.0f64; W]; np];
            for &(e, mask) in &j.roots {
                let ev = &self.events[e];
                let state = ev.kind == TriggerKind::State;
                self.at_snapshot(w, j.t, &j.snaps[0]);
                let margin = if state {
                    lanes::run::<W>(&ev.state.tape, &mut w.r);
                    w.r[ev.state.margin_reg.expect("checked") as usize]
                } else {
                    lanes::run::<W>(&ev.time_tape, &mut w.r);
                    [0.0; W]
                };
                zero(w);
                w.r[ev.adj_trig_seed as usize] = [1.0; W];
                lanes::run::<W>(&ev.adj_trig, &mut w.r);
                // a time event's g = time - T(p): the tape gives T's derivatives
                let sign = if state { 1.0 } else { -1.0 };
                for q in (0..W).filter(|&q| mask[q]) {
                    let gx: Vec<f64> = x_adj.iter().map(|&a| sign * w.r[a][q]).collect();
                    let gdot = if state { w.r[time_adj][q] } else { 1.0 - w.r[time_adj][q] }
                        + gx.iter().zip(&f_minus).map(|(g, f)| g * f[q]).sum::<f64>();
                    if !(gdot.is_finite() && gdot != 0.0) {
                        return Err(CoreError::unsupported(
                            format!("gradient (adjoint) of a trigger that only touches its threshold (t = {})", j.t),
                            &ev.id,
                        ));
                    }
                    // a located root: within a time of 1e-6 max(1, |t|) by Newton's estimate
                    if (margin[q] / gdot).abs() > 1e-6 * j.t.abs().max(1.0) {
                        return Err(CoreError::unsupported(
                            format!("gradient (adjoint) of a trigger that switches by a jump, not a crossing (t = {})", j.t),
                            &ev.id,
                        ));
                    }
                    let v: Vec<f64> = gx.iter().copied().chain(p_adj.iter().map(|&a| sign * w.r[a][q])).map(|g| g / gdot).collect();
                    match &first[q] {
                        None => {
                            for i in 0..ns + nd {
                                vx[i][q] = v[i];
                            }
                            for c in 0..np {
                                vp[c][q] = v[ns + nd + c];
                            }
                            first[q] = Some(v);
                        }
                        Some(u) => {
                            let scale = u.iter().chain(&v).fold(0.0f64, |m, x| m.max(x.abs()));
                            if u.iter().zip(&v).any(|(a, b)| (a - b).abs() > 1e-10 * scale) {
                                return Err(CoreError::unsupported(
                                    format!(
                                        "gradient (adjoint) of events at one instant whose trigger times move \
                                         differently (t = {})",
                                        j.t
                                    ),
                                    &ev.id,
                                ));
                            }
                        }
                    }
                }
            }
            for (a, v) in after.iter_mut().zip(&vx) {
                for q in 0..W {
                    a[q] -= c[q] * v[q];
                }
            }
            for (p, v) in pbar[..np].iter_mut().zip(&vp) {
                for q in 0..W {
                    p[q] -= c[q] * v[q];
                }
            }
        }
        lam.copy_from_slice(&after[..ns]);
        pbar[np..].copy_from_slice(&after[ns..]);
        self.set_discrete(w, &j.snaps[0].1);
        Ok(())
    }
}
