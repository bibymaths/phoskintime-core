//! The model at one point, outside an integration: the start state, the rest state, the rates `f(t, y)`, any
//! registers (states, assignments) and the state Jacobian `∂f/∂y`, per lane. These are the calls a host makes
//! between simulations (PhosKinTime's `rates`, `values`, `initial_state`, `steady_state` and the stability
//! check).
//!
//! `consts`: the constants per lane in `const_ids` order (None: the model's values). `t0`: the start time of the
//! simulation the point belongs to (`SimOptions::t0`): initial assignments, of constants and discrete variables
//! too, are evaluated there, as `simulate` does, and the point's own `t` only enters the time-dependent
//! assignments and rates. Discrete variables take their initial values; events are not fired, not even those due
//! at `t0` (a point evaluation has no history).

use super::*;
use crate::steady::SteadyInfo;

impl Compiled {
    /// A register with a name (model symbols, time, the rates `__d_<state>`, observables), not one of the
    /// compiler's tangent or adjoint registers.
    fn is_named_reg(&self, r: u32) -> bool {
        self.regs.names.iter().any(|(k, &v)| v == r && !(k.starts_with("__tan") || k.starts_with("__adj")))
    }

    /// A work buffer at `t` with the constants set and every assignment evaluated at the states `y`.
    fn at_point<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
    ) -> Result<Work<W>, CoreError> {
        let ns = self.n_states();
        if y.len() != ns {
            return Err(CoreError::Input(format!("{} states given, the model has {ns}", y.len())));
        }
        let mut w = self.work::<W>();
        self.start(&mut w, consts, t0)?;
        self.eval_at(&mut w, t, y);
        Ok(w)
    }

    /// The states at `t0` before any integration: the initial values and initial assignments (with a steady-state
    /// start, the guess the rest state is computed from; see [`Compiled::rest_state_at`]). Events due at `t0` are
    /// not applied.
    pub fn initial_state<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        let mut w = self.work::<W>();
        self.start(&mut w, consts, t0)?;
        Ok(self.state_regs.iter().map(|&r| w.r[r as usize]).collect())
    }

    /// The rest state of the model's steady-state start (`steady_state` in the model), per lane, and the acceptance
    /// report, as `simulate` computes it before integrating from `t0`. Lanes without an accepted rest state are
    /// reported in `SteadyInfo::accepted`, not as an error; their states are where the search stopped, clamped at
    /// 0 like the accepted ones.
    pub fn rest_state_at<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
    ) -> Result<(Vec<[f64; W]>, SteadyInfo<W>), CoreError> {
        let spec = self
            .steady
            .as_ref()
            .ok_or_else(|| CoreError::Input("the model has no steady_state start".into()))?;
        let mut w = self.work::<W>();
        self.start(&mut w, consts, t0)?;
        let info = self.rest_state(&mut w, spec.t_hold, spec.tol);
        Ok((self.state_regs.iter().map(|&r| w.r[r as usize]).collect(), info))
    }

    /// The rates `dy/dt = f(t, y)` per state (state order), per lane.
    pub fn rhs<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
    ) -> Result<Vec<[f64; W]>, CoreError> {
        let w = self.at_point(consts, t0, t, y)?;
        let mut f = vec![[0.0; W]; self.n_states()];
        for blk in &self.blocks {
            for (k, &s) in blk.states.iter().enumerate() {
                f[s] = w.r[blk.freg[k] as usize];
            }
        }
        Ok(f)
    }

    /// The values of named registers (from [`Compiled::reg_of`]: states, assignments, constants, discrete
    /// variables, time) at `(t, y)`. Other registers (temporaries, tangents, adjoints) are refused.
    pub fn values_at<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
        regs: &[u32],
    ) -> Result<Vec<[f64; W]>, CoreError> {
        if let Some(&r) = regs.iter().find(|&&r| !self.is_named_reg(r)) {
            return Err(CoreError::Input(format!("register {r} is not a named register of the model")));
        }
        let w = self.at_point(consts, t0, t, y)?;
        Ok(regs.iter().map(|&r| w.r[r as usize]).collect())
    }

    /// The state Jacobian `J[i][j] = ∂f_i/∂y_j` at `(t, y)` (dense, state order: `ns × ns` per lane), by forward
    /// mode with one unit state direction per column: exact where the rates are differentiable (a column is
    /// non-finite only where its own derivative is, e.g. `sqrt` of a state at 0). Within a block the block Jacobian's own entries; across blocks the
    /// blocks' forward-mode tapes (the same tapes the forward sensitivities use).
    pub fn state_jacobian<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
    ) -> Result<Vec<Vec<[f64; W]>>, CoreError> {
        let ns = self.n_states();
        let mut w = self.at_point(consts, t0, t, y)?;
        // the blocks' own Jacobians at this point
        let mut jb: Vec<Vec<[f64; W]>> = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            lanes::eval::<W>(&blk.inner_jac, &mut w.r);
            jb.push(blk.jreg.iter().map(|&r| w.r[r as usize]).collect());
        }
        let mut jac = vec![vec![[0.0; W]; ns]; ns];
        for j in 0..ns {
            for &a in &self.tan_regs {
                w.r[a as usize] = [0.0; W];
            }
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.r[self.tan[reg as usize] as usize] = [if i == j { 1.0 } else { 0.0 }; W];
            }
            lanes::eval::<W>(&self.time_jvp, &mut w.r);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::eval::<W>(&blk.val_jvp, &mut w.r);
                for (k, &st) in blk.states.iter().enumerate() {
                    jac[st][j] = w.r[self.tan[blk.freg[k] as usize] as usize];
                }
                for (e, &(a, b)) in blk.jent.iter().enumerate() {
                    if blk.states[b as usize] == j {
                        let row = blk.states[a as usize];
                        for q in 0..W {
                            jac[row][j][q] += jb[bi][e][q];
                        }
                    }
                }
                lanes::eval::<W>(&blk.post_jvp, &mut w.r);
            }
        }
        Ok(jac)
    }
}
