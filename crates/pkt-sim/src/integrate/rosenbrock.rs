//! Rosenbrock-Wanner methods (Rodas4P, Rodas5P; SOLVER_GAPS G-02), on the core's block structure.
//!
//! A Rosenbrock step solves linear systems with one matrix per step, `W = I/(hγ) - J` (J and f_t at the step's
//! start), instead of Newton iterations: per stage i
//!
//! ```text
//!     W k_i = f(t + c_i h, y + Σ_{j<i} A_ij k_j) + h d_i f_t + Σ_{j<i} (C_ij / h) k_j
//! ```
//!
//! and `y_new = y + Σ_j A_end,j k_j` with the stiffly accurate last stage, `k_s` the error estimate (the generic
//! form of OrdinaryDiffEqRosenbrock's `RosenbrockCache`; coefficients in `rodas_coeffs.rs`).
//!
//! J is block lower triangular (the blocks in topological order). Each stage is solved block by block: block b's
//! system is `(I - g J_bb) k_b = g (R_b + J_b,up k_up)`, g = hγ, with the block's own factors of `I - g J_bb` (the
//! ESDIRK machinery's, made at the step's start) and the product of the off-block Jacobian with the earlier blocks'
//! increments from the blocks' forward-mode tapes (`val_jvp`, `post_jvp`: the forward sensitivities' tapes), at the
//! step's start. No dense state Jacobian is formed. `f_t` (models whose rates read time between stops) is a
//! second-order one-sided difference `(-3 f(t) + 4 f(t + δ) - f(t + 2δ)) / 2δ`, δ = min(ε^(1/3) max(|t|, |h|, 1),
//! h/2) (one-sided and within the step: a switch or knot at either end is never crossed); models that do not read time skip it.
//!
//! Every lane does the same work per step: no Newton iteration, no per-lane convergence. Opt-in methods; refused
//! with algebraic rules, `delay()`, forward sensitivities, adjoints and recorded stages. Per-lane step control runs
//! the same step per lane in the SIMD loop (`perlane.rs`).

use crate::integrate::rodas_coeffs::RodasTab;
use crate::solver::{Compiled, SimOptions, Work};
use pkt_kernels::lanes;

impl Compiled {
    /// Whether any rate or assignment between stops reads time (register 0): then a Rosenbrock step needs f_t.
    /// Conservative (an operand slot an operation ignores may hold 0).
    pub(crate) fn reads_time(&self) -> bool {
        let reads0 = |t: &pkt_kernels::tape::Tape| t.iter().any(|i| i.a == 0 || i.b == 0 || i.c == 0);
        !self.time_tape.is_empty() || self.blocks.iter().any(|b| reads0(&b.inner_val) || reads0(&b.post))
    }

    /// One Rosenbrock step from `t` (states `w.y`) of size `h`: as [`Compiled::try_step_rk`], on return the state
    /// registers hold the new states with every assignment at `t + h`; the scaled error per lane (RMS norm, scale
    /// atol + rtol max(|y|, |y_new|)), or Err(lanes) where a factorisation failed or a value went non-finite.
    pub(crate) fn try_step_ros<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        o: &SimOptions,
        rt: &RodasTab,
        reads_time: bool,
    ) -> Result<[f64; W], [bool; W]> {
        let ns = self.n_states();
        let s = rt.c.len();
        // stage increments k_1..k_s in slots 0..s, f of a stage in slot s, f_t in slot s + 1, difference scratch
        // in slots s + 2, s + 3
        if w.k.len() < (s + 4) * ns {
            w.k.resize((s + 4) * ns, [0.0; W]);
        }
        if w.rr.len() < ns {
            w.rr.resize(ns, [0.0; W]);
        }
        let g = h * rt.gamma;
        if !self.switch_regs.is_empty() {
            // the registers hold the run's constants: the switch times (as `try_step_rk`)
            w.cap = std::array::from_fn(|q| self.switch_cap(&w.r, t, f64::INFINITY, q));
        }
        let out = self.ros_stages(w, t, h, o, rt, reads_time, g);
        w.cap = [f64::INFINITY; W];
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn ros_stages<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        o: &SimOptions,
        rt: &RodasTab,
        reads_time: bool,
        g: f64,
    ) -> Result<[f64; W], [bool; W]> {
        let ns = self.n_states();
        let s = rt.c.len();
        let fsl = s;
        let ftl = s + 1;
        // f_t at (t, y)
        if reads_time && w.hold.is_none() {
            // within the step (its end is a stop: no knot or switch inside); below h/2 the difference's roundoff,
            // ε |f| / δ, enters the step multiplied by h d_i, so it stays at the roundoff of the step
            let dt = (libm::cbrt(f64::EPSILON) * t.abs().max(h.abs()).max(1.0)).min(0.5 * h);
            self.rhs_at(w, t + dt, false, s + 2);
            self.rhs_at(w, t + 2.0 * dt, false, s + 3);
            self.rhs_at(w, t, false, fsl);
            let inv = 1.0 / (2.0 * dt);
            for i in 0..ns {
                let (f0, f1, f2) = (w.k[fsl * ns + i], w.k[(s + 2) * ns + i], w.k[(s + 3) * ns + i]);
                w.k[ftl * ns + i] = std::array::from_fn(|q| (-3.0 * f0[q] + 4.0 * f1[q] - f2[q]) * inv);
            }
        } else {
            self.rhs_at(w, t, false, fsl);
            for i in 0..ns {
                w.k[ftl * ns + i] = [0.0; W];
            }
        }
        // the registers hold (t, y) with every assignment: J's point. Factors of I - g J_bb per block (kept only
        // where they are exact: a linear block with a constant Jacobian at the same g)
        for bi in 0..self.blocks.len() {
            let blk = &self.blocks[bi];
            let keep = w.have[bi] && blk.linear && blk.jac_const && w.g_fact[bi] == g;
            if !keep {
                self.factor(w, bi, g)?;
            }
        }
        let mut snap = std::mem::take(&mut w.rsnap);
        snap.clear();
        snap.extend_from_slice(&w.r);
        let ih = 1.0 / h;
        for st in 0..s {
            if st > 0 {
                // the stage's point: rr = y + Σ_{j<st} A_st,j k_j; f there in slot fsl
                {
                    let (rr, k) = (&mut w.rr[..ns], &w.k);
                    rr.copy_from_slice(&w.y[..ns]);
                    for (j, &a) in rt.a[st].iter().enumerate() {
                        if a == 0.0 {
                            continue;
                        }
                        for (x, kj) in rr.iter_mut().zip(&k[j * ns..][..ns]) {
                            for q in 0..W {
                                x[q] += a * kj[q];
                            }
                        }
                    }
                }
                self.rhs_at(w, t + rt.c[st] * h, true, fsl);
            }
            // the linear solve at (t, y): the snapshot's registers, the tangents of the earlier blocks' increments
            std::mem::swap(&mut w.r, &mut snap);
            for &a in &self.tan_regs {
                w.r[a as usize] = [0.0; W];
            }
            lanes::run::<W>(&self.time_jvp, &mut w.r);
            let hd = h * rt.d[st];
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<W>(&blk.val_jvp, &mut w.r);
                let n = blk.states.len();
                for k in 0..n {
                    let i = blk.states[k];
                    let jv = w.r[self.tan[blk.freg[k] as usize] as usize];
                    let (f, ft) = (w.k[fsl * ns + i], w.k[ftl * ns + i]);
                    let mut v: [f64; W] = std::array::from_fn(|q| f[q] + hd * ft[q] + jv[q]);
                    for (j, &cij) in rt.c_mat[st].iter().enumerate() {
                        if cij == 0.0 {
                            continue;
                        }
                        let kj = w.k[j * ns + i];
                        let c = cij * ih;
                        for q in 0..W {
                            v[q] += c * kj[q];
                        }
                    }
                    w.rhs[k] = std::array::from_fn(|q| g * v[q]);
                }
                self.solve_block(w, bi);
                let mut bad = [false; W];
                for k in 0..n {
                    let i = blk.states[k];
                    let x = w.rhs[k];
                    for q in 0..W {
                        if !x[q].is_finite() {
                            bad[q] = true;
                        }
                    }
                    w.k[st * ns + i] = x;
                    w.r[self.tan[blk.sreg[k] as usize] as usize] = x;
                }
                if bad.iter().any(|&b| b) {
                    std::mem::swap(&mut w.r, &mut snap);
                    w.rsnap = snap;
                    return Err(bad);
                }
                lanes::run::<W>(&blk.post_jvp, &mut w.r);
            }
            std::mem::swap(&mut w.r, &mut snap);
        }
        w.rsnap = snap;
        // the new states: y + Σ_j A_end,j k_j, every assignment at t + h
        {
            let (rr, k) = (&mut w.rr[..ns], &w.k);
            rr.copy_from_slice(&w.y[..ns]);
            for (j, &a) in rt.a[s].iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                for (x, kj) in rr.iter_mut().zip(&k[j * ns..][..ns]) {
                    for q in 0..W {
                        x[q] += a * kj[q];
                    }
                }
            }
        }
        w.r[0] = [w.hold.unwrap_or(t + h); W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = w.rr[i];
        }
        self.set_delays(w);
        lanes::run::<W>(&self.all_tape, &mut w.r);
        // error estimate: k_s
        let mut e2 = [0.0f64; W];
        let mut bad = [false; W];
        for i in 0..ns {
            let yn = w.rr[i];
            let ks = w.k[(s - 1) * ns + i];
            for q in 0..W {
                let sc = o.atol + o.rtol * w.y[i][q].abs().max(yn[q].abs());
                let x = ks[q] / sc;
                e2[q] += x * x;
                if !yn[q].is_finite() {
                    bad[q] = true;
                }
            }
        }
        if bad.iter().any(|&b| b) {
            return Err(bad);
        }
        let mut err = [0.0f64; W];
        if ns > 0 {
            for q in 0..W {
                err[q] = (e2[q] / ns as f64).sqrt();
                if !err[q].is_finite() {
                    err[q] = f64::INFINITY;
                }
            }
        }
        Ok(err)
    }
}
