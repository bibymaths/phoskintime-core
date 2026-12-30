//! Semi-explicit index-1 DAEs: models with algebraic rules `0 = g(t, y, z)`. An algebraic variable `z` is a state
//! whose "rate" register holds the rule's residual (`Compiled::algebraic`); Radau5 and BDF solve it in their
//! Newton iterations (a zero in the mass matrix) and leave it out of the error test. Everywhere the variables must
//! satisfy the rules outside a step (the start, events, timed changes, interpolated outputs) they are solved for
//! here, block by block in dependency order, by damped Newton from the current values.

use super::*;

/// Newton iterations of one block's solve.
const ITERATIONS: usize = 100;
/// The solve has converged when every correction is below `RTOL |z| + ATOL`.
const RTOL: f64 = 1e-12;
const ATOL: f64 = 1e-15;

impl Compiled {
    /// Whether the model has algebraic rules (a DAE).
    pub fn has_algebraic_rules(&self) -> bool {
        self.algebraic.iter().any(|&a| a)
    }

    /// Refuse a DAE where only ODEs are handled.
    pub(crate) fn refuse_dae(&self, what: &str) -> Result<(), CoreError> {
        if !self.has_algebraic_rules() {
            return Ok(());
        }
        Err(CoreError::unsupported(&format!("{what} of a model with algebraic rules"), "algebraic rules"))
    }

    /// Solve the rules for the algebraic variables in the registers `r` (time, the other states, constants and
    /// discrete variables set), from the values there; every assignment is evaluated afterwards. Each lane has its
    /// own convergence and damping.
    pub(crate) fn solve_algebraic<const W: usize>(&self, r: &mut [[f64; W]]) -> Result<(), (usize, String)> {
        lanes::run::<W>(&self.time_tape, r);
        for blk in &self.blocks {
            let vars: Vec<usize> = (0..blk.states.len()).filter(|&k| self.algebraic[blk.states[k]]).collect();
            if vars.is_empty() {
                lanes::run::<W>(&blk.inner_val, r);
                lanes::run::<W>(&blk.post, r);
                continue;
            }
            let m = vars.len();
            let mut pos = vec![usize::MAX; blk.states.len()];
            for (a, &k) in vars.iter().enumerate() {
                pos[k] = a;
            }
            let mut jac = vec![[0.0; W]; m * m];
            let mut piv = vec![[0.0; W]; m];
            let mut dz = vec![[0.0; W]; m];
            let mut z0 = vec![[0.0; W]; m];
            let mut done = [false; W];
            // the residual's largest magnitude per lane at the values in the registers
            let norm = |r: &[[f64; W]]| -> [f64; W] {
                std::array::from_fn(|q| {
                    vars.iter().map(|&k| r[blk.freg[k] as usize][q].abs()).fold(0.0, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) })
                })
            };
            for _ in 0..ITERATIONS {
                lanes::run::<W>(&blk.inner_jac, r);
                let before = norm(r);
                jac.iter_mut().for_each(|v| *v = [0.0; W]);
                for (e, &(i, j)) in blk.jent.iter().enumerate() {
                    let (i, j) = (pos[i as usize], pos[j as usize]);
                    if i != usize::MAX && j != usize::MAX {
                        jac[i * m + j] = r[blk.jreg[e] as usize];
                    }
                }
                for (a, &k) in vars.iter().enumerate() {
                    dz[a] = r[blk.freg[k] as usize].map(|x| -x);
                    z0[a] = r[blk.sreg[k] as usize];
                }
                let ok = lanes::factor::<W>(m, &mut jac, &mut piv);
                if let Some(q) = (0..W).find(|&q| !done[q] && !ok[q]) {
                    return Err((q, "the rules' Jacobian is singular (index above 1, or no unique solution)".into()));
                }
                lanes::lu_solve::<W>(m, &jac, &piv, &mut dz);
                // damping: halve a lane's step while it makes its residual larger or not finite
                let mut lambda: [f64; W] = std::array::from_fn(|q| if done[q] { 0.0 } else { 1.0 });
                let mut worse = [false; W];
                for half in 0..40 {
                    for (a, &k) in vars.iter().enumerate() {
                        r[blk.sreg[k] as usize] =
                            std::array::from_fn(|q| if lambda[q] == 0.0 { z0[a][q] } else { z0[a][q] + lambda[q] * dz[a][q] });
                    }
                    lanes::run::<W>(&blk.inner_val, r);
                    let after = norm(r);
                    worse = std::array::from_fn(|q| lambda[q] > 0.0 && !(after[q] <= before[q]) );
                    if !worse.contains(&true) || half == 39 {
                        break;
                    }
                    for q in 0..W {
                        if worse[q] {
                            lambda[q] *= 0.5;
                        }
                    }
                }
                for q in 0..W {
                    if done[q] {
                        continue;
                    }
                    // the full correction: within the tolerance, or at the residual's rounding floor
                    let size = |rtol: f64, atol: f64| (0..m).all(|a| dz[a][q].abs() <= rtol * z0[a][q].abs() + atol);
                    if size(RTOL, ATOL) || (worse[q] && size(1e-8, 1e-12)) {
                        done[q] = true;
                    }
                    if worse[q] {
                        for (a, &k) in vars.iter().enumerate() {
                            r[blk.sreg[k] as usize][q] = z0[a][q];
                        }
                    }
                }
                if done.iter().all(|&d| d) {
                    break;
                }
            }
            if let Some(q) = (0..W).find(|&q| !done[q]) {
                return Err((q, "Newton did not converge on the rules".into()));
            }
            lanes::run::<W>(&blk.inner_val, r);
            lanes::run::<W>(&blk.post, r);
        }
        lanes::run::<W>(&self.all_tape, r);
        lanes::run::<W>(&self.const_tape, r);
        Ok(())
    }

    /// The algebraic variables of the states `y` at `t` solved for (the registers `base` for the rest); `y` keeps
    /// its values where that fails.
    pub(crate) fn solve_at<const W: usize>(&self, base: &[[f64; W]], t: f64, y: &mut [[f64; W]]) {
        let mut r = base.to_vec();
        r[0] = [t; W];
        for (&reg, v) in self.state_regs.iter().zip(y.iter()) {
            r[reg as usize] = *v;
        }
        if self.solve_algebraic(&mut r).is_ok() {
            for (&reg, v) in self.state_regs.iter().zip(y.iter_mut()) {
                *v = r[reg as usize];
            }
        }
    }

    /// [`Compiled::solve_algebraic`] on a run's registers, the states `w.y` of the algebraic variables with them. A
    /// failure is kept in `w.dae_error` for [`Compiled::dae_check`].
    pub(crate) fn consistent<const W: usize>(&self, w: &mut Work<W>) {
        match self.solve_algebraic(&mut w.r) {
            Ok(()) => {
                for (i, &reg) in self.state_regs.iter().enumerate() {
                    if self.algebraic[i] {
                        w.y[i] = w.r[reg as usize];
                    }
                }
            }
            Err(e) => w.dae_error = Some(e),
        }
    }

    /// The failure of a [`Compiled::consistent`] since the last check, as the run's error at `t`.
    pub(crate) fn dae_check<const W: usize>(&self, w: &mut Work<W>, t: f64) -> Result<(), CoreError> {
        match w.dae_error.take() {
            None => Ok(()),
            Some((q, why)) => Err(dae_failed(q, &why, t)),
        }
    }

    /// At a stop: solve the rules again; whether an algebraic variable moved (a discontinuity), or `stop` is a
    /// breakpoint of a DAE (a rule may jump there).
    pub(crate) fn dae_stop<const W: usize>(&self, w: &mut Work<W>, stop: f64) -> bool {
        if !self.has_algebraic_rules() {
            return false;
        }
        let vars: Vec<usize> = (0..self.n_states()).filter(|&i| self.algebraic[i]).collect();
        let old: Vec<[f64; W]> = vars.iter().map(|&i| w.r[self.state_regs[i] as usize]).collect();
        self.refresh(w);
        self.knots(&w.r).any(|t| t == stop)
            || vars.iter().zip(&old).any(|(&i, o)| {
                (0..W).any(|q| (w.r[self.state_regs[i] as usize][q] - o[q]).abs() > 1e-7 * o[q].abs() + 1e-12)
            })
    }

    /// The consistent start: the rules solved at the start values, with the initial assignments that read the
    /// algebraic variables evaluated again until nothing moves.
    pub(crate) fn dae_start<const W: usize>(&self, w: &mut Work<W>, t0: f64) -> Result<(), CoreError> {
        let regs: Vec<usize> = (0..self.n_states()).map(|i| self.state_regs[i] as usize).collect();
        // variables without a start value (NaN): first from 0, then from 1
        let unset: Vec<usize> = (0..self.n_states()).filter(|&i| self.algebraic[i] && w.r[regs[i]].iter().any(|v| v.is_nan())).collect();
        let base = w.r.clone();
        let mut result = Ok(());
        for guess in [0.0, 1.0] {
            w.r.copy_from_slice(&base);
            for &i in &unset {
                w.r[regs[i]] = w.r[regs[i]].map(|v| if v.is_nan() { guess } else { v });
            }
            result = self.solve_algebraic(&mut w.r);
            let mut again = 0;
            while result.is_ok() {
                let before: Vec<[f64; W]> = regs.iter().map(|&r| w.r[r]).collect();
                lanes::run::<W>(&self.init_tape, &mut w.r);
                lanes::run::<W>(&self.const_tape, &mut w.r);
                result = self.solve_algebraic(&mut w.r);
                let moved = regs.iter().zip(&before).any(|(&r, o)| {
                    (0..W).any(|q| (w.r[r][q] - o[q]).abs() > RTOL * 1e2 * o[q].abs() + ATOL * 1e2)
                });
                if !moved {
                    break;
                }
                again += 1;
                if again > 50 {
                    return Err(dae_failed(0, "initial assignments and algebraic rules do not settle", t0));
                }
            }
            if result.is_ok() || unset.is_empty() {
                break;
            }
        }
        result.map_err(|(q, why)| dae_failed(q, &why, t0))
    }
}

fn dae_failed(lane: usize, why: &str, time: f64) -> CoreError {
    CoreError::SolveFailed { lane: Some(lane), reason: format!("algebraic rules: {why}"), time }
}
