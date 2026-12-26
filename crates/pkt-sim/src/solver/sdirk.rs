//! The default method: the 5-stage, order-4, L-stable SDIRK (γ = 1/4) of #110's prototype.

use super::*;

// SDIRK4 (5 stages, γ = 1/4), as in #110's prototype
pub(super) const NS: usize = 5;
const GAMMA: f64 = 0.25;
const C: [f64; NS] = [0.25, 0.75, 11.0 / 20.0, 0.5, 1.0];
const A: [[f64; NS]; NS] = [
    [0.25, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.25, 0.0, 0.0, 0.0],
    [17.0 / 50.0, -1.0 / 25.0, 0.25, 0.0, 0.0],
    [371.0 / 1360.0, -137.0 / 2720.0, 15.0 / 544.0, 0.25, 0.0],
    [25.0 / 24.0, -49.0 / 48.0, 125.0 / 16.0, -85.0 / 12.0, 0.25],
];
const BH: [f64; NS] = [59.0 / 48.0, -17.0 / 96.0, 225.0 / 32.0, -85.0 / 12.0, 0.0];

impl Compiled {
    /// One SDIRK step from `t` (states `w.y`) with step `h`. On return the state registers hold the new states
    /// and every assignment is evaluated at `t + h`; returns the error per lane (in units of the tolerance), or
    /// Err(lanes) where Newton failed.
    pub(crate) fn try_step<const W: usize>(&self, w: &mut Work<W>, t: f64, h: f64, o: &SimOptions) -> Result<[f64; W], [bool; W]> {
        // factors are kept across steps (as CVODE does) while g = h gamma stays within 30 % of the value they were
        // made at and for at most 20 steps; Newton makes new ones when it converges slowly
        let g = h * GAMMA;
        for bi in 0..self.blocks.len() {
            if w.have[bi] {
                let blk = &self.blocks[bi];
                let exact_kept = blk.linear && blk.jac_const && g == w.g_fact[bi];
                if !exact_kept && ((g / w.g_fact[bi] - 1.0).abs() > 0.3 || w.age[bi] >= 20) {
                    w.have[bi] = false;
                }
                w.age[bi] += 1;
            }
        }
        let ns = self.n_states();
        let gl = splat::<W>(g);
        for s in 0..NS {
            let ts = t + C[s] * h;
            w.r[0] = splat(ts);
            lanes::run::<W>(&self.time_tape, &mut w.r);
            for i in 0..ns {
                let mut acc = w.y[i];
                for l in 0..s {
                    let a = h * A[s][l];
                    let kl = w.k[l * ns + i];
                    for q in 0..W {
                        acc[q] += a * kl[q];
                    }
                }
                w.rr[i] = acc;
            }
            for (bi, blk) in self.blocks.iter().enumerate() {
                let n = blk.states.len();
                // start of Newton: the explicit predictor r + g k_{s-1}
                for (k, &st) in blk.states.iter().enumerate() {
                    let mut y0 = w.rr[st];
                    if s > 0 {
                        let kp = w.k[(s - 1) * ns + st];
                        for q in 0..W {
                            y0[q] += g * kp[q];
                        }
                    }
                    w.yb[k] = y0;
                    w.r[blk.sreg[k] as usize] = y0;
                }
                // simplified Newton: the factors of I - g J are made once per step and kept for every stage; they are
                // made again at the current iterate when Newton converges slowly
                let mut fresh = false;
                if !w.have[bi] {
                    self.factor(w, bi, g)?;
                    fresh = true;
                }
                let mut iter = 0;
                let mut prev = f64::INFINITY;
                loop {
                    w.newton_iters += 1;
                    lanes::run::<W>(&blk.inner_val, &mut w.r);
                    for i in 0..n {
                        let f = w.r[blk.freg[i] as usize];
                        let st = blk.states[i];
                        let mut res = [0.0; W];
                        for q in 0..W {
                            res[q] = -(w.yb[i][q] - w.rr[st][q] - gl[q] * f[q]);
                        }
                        w.rhs[i] = res;
                    }
                    self.solve_block(w, bi);
                    let mut bad = [false; W];
                    let mut norm = [0.0f64; W];
                    for i in 0..n {
                        let d = w.rhs[i];
                        for q in 0..W {
                            let ynew = w.yb[i][q] + d[q];
                            w.yb[i][q] = ynew;
                            let sc = o.atol + o.rtol * ynew.abs();
                            norm[q] += (d[q] / sc) * (d[q] / sc);
                            if !ynew.is_finite() {
                                bad[q] = true;
                            }
                        }
                    }
                    for (k, &reg) in blk.sreg.iter().enumerate() {
                        w.r[reg as usize] = w.yb[k];
                    }
                    let worst = norm.iter().map(|x| (x / n as f64).sqrt()).fold(0.0f64, f64::max);
                    let exact = blk.linear && blk.jac_const && w.g_fact[bi] == g;
                    if bad.iter().any(|&b| b) {
                        if fresh {
                            return Err(bad);
                        }
                    } else if exact || worst <= o.newton_tol {
                        break;
                    } else if iter >= 1 && prev.is_finite() && worst < prev {
                        // the iteration contracts at rate theta: the error left in the iterate is at most
                        // theta / (1 - theta) times the last correction (the simplified-Newton stopping test)
                        let theta = worst / prev;
                        if theta < 0.9 && theta / (1.0 - theta) * worst <= o.newton_tol {
                            break;
                        }
                    }
                    iter += 1;
                    let slow = bad.iter().any(|&b| b)
                        || iter >= o.newton_max
                        || (iter >= 2 && worst > 0.9 * prev)
                        || !worst.is_finite();
                    prev = worst;
                    if slow {
                        if fresh {
                            let mut lanes_bad = [false; W];
                            for q in 0..W {
                                lanes_bad[q] = bad[q] || !((norm[q] / n as f64).sqrt() <= o.newton_tol);
                            }
                            return Err(lanes_bad);
                        }
                        // new factors at the current iterate (or at the predictor if the iterate is not finite)
                        if bad.iter().any(|&b| b) {
                            for (k, &st) in blk.states.iter().enumerate() {
                                w.yb[k] = w.rr[st];
                                w.r[blk.sreg[k] as usize] = w.rr[st];
                            }
                        }
                        self.factor(w, bi, g)?;
                        fresh = true;
                        iter = 0;
                        prev = f64::INFINITY;
                    }
                }
                lanes::run::<W>(&blk.post, &mut w.r);
            }
            let ig = 1.0 / g;
            for i in 0..ns {
                let yv = w.r[self.state_regs[i] as usize];
                let rv = w.rr[i];
                let mut kk = [0.0; W];
                for q in 0..W {
                    kk[q] = (yv[q] - rv[q]) * ig;
                }
                w.k[s * ns + i] = kk;
            }
        }
        // error estimate
        let mut e2 = [0.0f64; W];
        for i in 0..ns {
            let yn = w.r[self.state_regs[i] as usize];
            for q in 0..W {
                let mut e = 0.0;
                for s in 0..NS {
                    e += (A[NS - 1][s] - BH[s]) * w.k[s * ns + i][q];
                }
                e *= h;
                let sc = o.atol + o.rtol * w.y[i][q].abs().max(yn[q].abs());
                let x = e / sc;
                e2[q] += x * x;
            }
        }
        let mut err = [0.0; W];
        for q in 0..W {
            err[q] = if ns > 0 { (e2[q] / ns as f64).sqrt() } else { 0.0 };
            if !err[q].is_finite() {
                err[q] = f64::INFINITY;
            }
        }
        Ok(err)
    }

}
