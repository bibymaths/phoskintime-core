//! The model at one point, outside an integration: the start state, the rest state, the rates `f(t, y)`, any
//! registers (states, assignments) and the state Jacobian `∂f/∂y`, per lane. These are the calls a host makes
//! between simulations (PhosKinTime's `rates`, `values`, `initial_state`, `steady_state` and the stability
//! check).
//!
//! `consts`: the constants per lane in `const_ids` order (None: the model's values). `t0`: the start time of the
//! simulation the point belongs to (`SimOptions::t0`): initial assignments, of constants and discrete variables
//! too, are evaluated there, as `simulate` does, and the point's own `t` only enters the time-dependent
//! assignments and rates. Reaction rates (registers named by the reaction ids, [`Compiled::flux_regs`]) are
//! outputs here and in `simulate`. So are the states' rates (`__d_<state>`): at every output time, t0 too, they are
//! those of the states and constants there. Discrete variables take their initial values; events are not fired, not even those due
//! at `t0` (a point evaluation has no history). [`Compiled::rhs_from`] and [`Compiled::values_from`] take the run's
//! start state (`y0` and its [`Y0Mode`], as `simulate` does): what the initial assignments give is evaluated from it.

use crate::steady::RestSettle;
use super::*;
use crate::steady::SteadyInfo;

impl Compiled {
    /// The register is a reaction rate (computed on request, not during a step).
    pub fn is_flux(&self, r: u32) -> bool {
        match (self.flux_regs.first(), self.flux_regs.last()) {
            (Some(&a), Some(&b)) => (a..=b).contains(&r),
            _ => false,
        }
    }

    /// The state whose rate register `r` is.
    pub(crate) fn state_rate_of(&self, r: u32) -> Option<usize> {
        self.blocks.iter().find_map(|b| b.freg.iter().position(|&f| f == r).map(|k| b.states[k]))
    }

    /// The register is a state's rate (`__d_<state>`), whose value is the last evaluation's, not the output time's.
    fn is_state_rate(&self, r: u32) -> bool {
        self.blocks.iter().any(|b| b.freg.contains(&r))
    }

    /// The selection is computed from the recorded states at each output time (a reaction rate or a state's rate),
    /// not read from the run's registers.
    pub(crate) fn is_derived(&self, r: u32) -> bool {
        self.is_flux(r) || self.is_state_rate(r)
    }

    /// The reaction rates and state rates among `selections`: the run records the states, discrete variables and constants (after
    /// timed changes and events, as at every output) besides the other selections, and the rates are evaluated from
    /// them at each output time. The run itself is the one without rate outputs. Memory:
    /// `(n_states + n_discrete + n_constants) × times × W` values on top of the selections. `run`: the simulation
    /// (at the output `times`) of the selections it is given.
    pub(crate) fn fluxes_of<const W: usize>(
        &self,
        times: &[f64],
        selections: &[u32],
        run: impl FnOnce(&[u32]) -> Result<SimResult<W>, CoreError>,
    ) -> Result<SimResult<W>, CoreError> {
        let (ns, nd) = (self.state_regs.len(), self.discrete_regs.len());
        let mut inner: Vec<u32> =
            self.state_regs.iter().chain(&self.discrete_regs).chain(&self.const_regs).copied().collect();
        let pos: Vec<Option<usize>> = selections
            .iter()
            .map(|&r| {
                (!self.is_derived(r)).then(|| {
                    inner.push(r);
                    inner.len() - 1
                })
            })
            .collect();
        let mut res = run(&inner)?;
        let mut w = self.take_work::<W>();
        for (k, row) in res.values.iter_mut().enumerate() {
            for (i, &reg) in self.discrete_regs.iter().enumerate() {
                w.r[reg as usize] = row[ns + i];
            }
            for (i, &reg) in self.const_regs.iter().enumerate() {
                w.r[reg as usize] = row[ns + nd + i];
            }
            lanes::run::<W>(&self.const_tape, &mut w.r);
            self.eval_at(&mut w, times[k], &row[..ns]);
            lanes::run::<W>(&self.flux_tape, &mut w.r);
            *row = selections.iter().zip(&pos).map(|(&r, p)| p.map_or(w.r[r as usize], |j| row[j])).collect();
            // a failed lane's values are NaN, its rates too (a rate need not read a NaN input)
            for (q, e) in res.lane_errors.iter().enumerate() {
                if e.is_some() {
                    for v in row.iter_mut() {
                        v[q] = f64::NAN;
                    }
                }
            }
        }
        Ok(res)
    }

    /// Refuse reaction-rate and state-rate selections where derivatives are asked for (their tangents and adjoints
    /// are not built).
    pub(crate) fn refuse_rate_derivatives(&self, selections: &[u32], what: &str) -> Result<(), CoreError> {
        match selections.iter().position(|&r| self.is_derived(r)) {
            Some(j) => {
                let kind = if self.is_flux(selections[j]) { "reaction rate" } else { "state rate" };
                Err(CoreError::unsupported(&format!("{what} of a {kind}"), &format!("selection {j}")))
            }
            None => Ok(()),
        }
    }

    /// A register with a name (model symbols, time, the rates `__d_<state>`, observables), not one of the
    /// compiler's tangent or adjoint registers.
    fn is_named_reg(&self, r: u32) -> bool {
        self.regs.names.iter().any(|(k, &v)| v == r && !(k.starts_with("__tan") || k.starts_with("__adj")))
    }

    /// A work buffer at `t` with the constants set and every assignment evaluated at the states `y`; `start`: the
    /// start state of the run the point belongs to (None: the model's).
    fn at_point<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
        start: Option<(&[[f64; W]], Y0Mode)>,
    ) -> Result<Work<W>, CoreError> {
        let ns = self.n_states();
        if y.len() != ns {
            return Err(CoreError::Input(format!("{} states given, the model has {ns}", y.len())));
        }
        if !self.delays.is_empty() {
            return Err(CoreError::unsupported("a point evaluation of a model with delay() (it has no history)", "delay"));
        }
        let mut w = self.work::<W>();
        match start {
            None => self.start(&mut w, consts, t0)?,
            Some((y0, mode)) => {
                self.check_start_state(y0)?;
                self.start_from(&mut w, consts, t0, Some(y0), mode)?;
            }
        }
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
        self.initial_state_from::<W>(consts, t0, None)
    }

    /// [`Compiled::initial_state`] with, when `y0` is given, those states' initial values (per state, state order;
    /// [`Y0Mode::Initial`]): the states a simulation from them in that mode starts at, before events at `t0`.
    pub fn initial_state_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        y0: Option<&[[f64; W]]>,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        if let Some(y) = y0 {
            self.check_start_state(y)?;
        }
        let mut w = self.take_work::<W>();
        self.start_with(&mut w, consts, t0, y0)?;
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
        self.rest_state_with(consts, t0, RestSettle::default())
    }

    /// [`Compiled::rest_state_at`] with the initial assignments settled by `settle` (`SimOptions::rest_settle`).
    pub fn rest_state_with<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        settle: RestSettle,
    ) -> Result<(Vec<[f64; W]>, SteadyInfo<W>), CoreError> {
        self.refuse_dae("a rest state")?;
        let spec = self
            .steady
            .as_ref()
            .ok_or_else(|| CoreError::Input("the model has no steady_state start".into()))?;
        let mut w = self.take_work::<W>();
        self.start(&mut w, consts, t0)?;
        let info = self.rest_state_settled(&mut w, spec.t_hold, spec.tol, t0, settle, &mut crate::steady::Budget::none());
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
        self.rhs_from::<W>(consts, t0, t, y, None)
    }

    /// [`Compiled::rhs`] within a run from `start = (y0, mode)`.
    pub fn rhs_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
        start: Option<(&[[f64; W]], Y0Mode)>,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        self.refuse_dae("the rates")?;
        let w = self.at_point(consts, t0, t, y, start)?;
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
        self.values_from::<W>(consts, t0, t, y, regs, None)
    }

    /// [`Compiled::values_at`] within a run from `start = (y0, mode)`.
    pub fn values_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        t: f64,
        y: &[[f64; W]],
        regs: &[u32],
        start: Option<(&[[f64; W]], Y0Mode)>,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        if let Some(&r) = regs.iter().find(|&&r| !self.is_named_reg(r)) {
            return Err(CoreError::Input(format!("register {r} is not a named register of the model")));
        }
        let mut w = self.at_point(consts, t0, t, y, start)?;
        if regs.iter().any(|&r| self.is_flux(r)) {
            lanes::run::<W>(&self.flux_tape, &mut w.r);
        }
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
        self.refuse_dae("the state Jacobian")?;
        let ns = self.n_states();
        let mut w = self.at_point(consts, t0, t, y, None)?;
        // the blocks' own Jacobians at this point
        let mut jb: Vec<Vec<[f64; W]>> = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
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
            lanes::run::<W>(&self.time_jvp, &mut w.r);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<W>(&blk.val_jvp, &mut w.r);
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
                lanes::run::<W>(&blk.post_jvp, &mut w.r);
            }
        }
        Ok(jac)
    }

    /// The instructions of a one-lane evaluation of the model at a state, for derivative tapes built outside this
    /// crate (pkt-bif nests [`pkt_kernels::tape::Builder::tangent`] over them for exact second and third
    /// derivatives). Registers are those of [`Compiled::regs`] (time is register 0, literals in `regs.literals`).
    /// The order [`Compiled::rhs`] runs them in: constants, discrete variables and states at their values, then
    /// `init`, then `consts`, then the states set to the point, then `eval`; the rates are then in `rate_regs`.
    pub fn eval_instructions(&self) -> EvalInstructions<'_> {
        let mut rate_regs = vec![0u32; self.n_states()];
        for blk in &self.blocks {
            for (k, &s) in blk.states.iter().enumerate() {
                rate_regs[s] = blk.freg[k];
            }
        }
        EvalInstructions {
            init: self.init_tape.ins(),
            consts: self.const_tape.ins(),
            eval: self.eval_tape.ins(),
            rate_regs,
            discrete_regs: &self.discrete_regs,
            discrete_default: &self.discrete_default,
        }
    }

    /// The conservation laws of the compiled stoichiometry: per law a vector `w` over all states (state order) with
    /// `wᵀ y` constant along the dynamics; the laws of each block are an orthonormal basis of the complement of its
    /// stoichiometry's range (the ones the rest state uses), in block order.
    pub fn conservation_laws(&self) -> Vec<Vec<f64>> {
        let ns = self.n_states();
        let mut out = Vec::new();
        for blk in &self.blocks {
            let n = blk.states.len();
            let m = n - blk.range_rank;
            for k in 0..m {
                let mut w = vec![0.0; ns];
                for (i, &s) in blk.states.iter().enumerate() {
                    w[s] = blk.null_basis[k * n + i];
                }
                out.push(w);
            }
        }
        out
    }
}
