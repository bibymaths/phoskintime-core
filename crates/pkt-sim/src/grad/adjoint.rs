//! Gradients of a loss on the outputs with respect to the constants (parameters) and the initial states.
//!
//! - [`Adjoint::Discrete`]: the exact adjoint of the Runge-Kutta discretisation (discretise-then-optimise, as
//!   diffrax's `RecursiveCheckpointAdjoint`): backward through every step and stage. Implicit stages need
//!   `(I - g J)^T ν = k̄`, solved block by block in reverse topological order (transposed block factors, off-
//!   diagonal couplings by the blocks' reverse-mode tapes); `J^T ν` then is `(ν - k̄) / g`. Checkpoints
//!   ([`Checkpoint`]): every step stored, every K-th step stored (segments recomputed), or recursive bisection
//!   (O(log N) stored states, O(N log N) recomputed steps).
//! - [`Adjoint::Interpolated`]: the continuous adjoint `λ' = -J^T λ`, `μ' = -f_p^T λ` solved backward with an
//!   implicit DIRK on the transposed block solves (stiff-capable), the forward solution from cubic Hermite
//!   interpolation of the stored steps (as CVODES).
//! - [`Adjoint::Backsolve`]: diffrax's `BacksolveAdjoint`: y, λ and μ integrated backward together with an
//!   explicit method (no stored trajectory; unreliable for stiff or dissipative systems, as diffrax warns).
//!
//! Vector-Jacobian products run on the reverse-mode tapes over the lanes: every parameter set of the batch gets
//! its gradient in the same sweep. Step sizes are not differentiated (as diffrax). Events (`events.rs`): the jump
//! conditions, with the trigger time's sensitivity where it depends on the parameters. `delay()`: the interpolated
//! adjoint of `delay(X, d)` with d constant in time, and the discrete adjoint with every step stored (through the
//! history's Hermite nodes and the stops' times, across events: the jump conditions with the delayed discontinuities
//! the instant places), the interpolated one without events (`delay_adjoint.rs`); backsolve refused by design (a
//! delay equation is not integrated backward). Not yet: event delays, events that read a delayed value (refused by
//! name); timed changes with the discrete adjoint ([`Compiled::gradient_changes`]). A steady-state or pre-equilibrated start's rest state
//! is differentiated by the implicit function theorem, one transposed solve on the conservation-reduced blocks
//! (as AMICI's steady-state adjoint).

use super::events::Jumps;
#[path = "delay_adjoint.rs"]
mod delay_adjoint;
use pkt_model::error::CoreError;
use pkt_kernels::lanes;
use crate::multistep::ShiftLu;
use crate::grad::sens::Seeds;
use crate::rk::{Method, Tableau};
use crate::solver::{Compiled, SimOptions, Work};

/// Which forward states the discrete adjoint keeps for its backward sweep.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Checkpoint {
    /// the state at the start of every step
    All,
    /// every K-th step; the steps between are recomputed once
    Every(usize),
    /// only the start: recursive bisection
    Bisection,
    /// at most this many states held besides the start, placed by the binomial rule of "Algorithm 799: revolve"
    /// (ACM TOMS 26, 2000, doi:10.1145/347837.347846): the fewest recomputed steps for that memory (SOLVER_GAPS
    /// G-14, opt-in). The number of steps is known when the backward sweep starts (the forward run is done), so the
    /// offline schedule is the optimal one; 0 states recomputes every step from the start.
    Binomial(usize),
}

/// How [`Compiled::gradient`] computes the gradient; see the module documentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Adjoint {
    /// Exact adjoint of the Runge-Kutta steps with the given checkpoint schedule; needs a Runge-Kutta forward method.
    Discrete(Checkpoint),
    /// Continuous adjoint solved backward by an implicit DIRK, the forward states interpolated (cubic Hermite) between
    /// the stored steps.
    Interpolated,
    /// States, adjoints and parameter integrals integrated backward together with Tsit5; no stored trajectory.
    Backsolve,
}

/// Result of [`Compiled::gradient`]: outputs, loss and gradients of a batch of `W` lanes.
pub struct Gradient<const W: usize> {
    /// forward outputs (times x selections)
    pub values: Vec<Vec<[f64; W]>>,
    /// the loss of each lane, as returned by the loss function
    pub loss: [f64; W],
    /// dL / d constant, in `const_ids` order
    pub grad: Vec<[f64; W]>,
    /// dL / d y0 (the states after the initial assignments)
    pub grad_y0: Vec<[f64; W]>,
    /// accepted steps of the forward run
    pub forward_steps: usize,
    /// steps of the backward sweep (discrete: forward steps reversed; otherwise accepted backward steps)
    pub backward_steps: usize,
    /// forward steps recomputed by the checkpoint schedule (stage recomputation of each backward step excluded)
    pub recomputed_steps: usize,
    /// largest number of states held at once by the checkpoint schedule
    pub stored_states: usize,
}

/// Per-block transposed factors for the backward implicit solves.
struct TBlocks<const W: usize> {
    lu: Vec<ShiftLu<W>>,
    tent: Vec<Vec<(u32, u32)>>,
    vals: Vec<Vec<[f64; W]>>,
    scratch: Vec<f64>,
    col: Vec<f64>,
}

/// The loss: outputs (times x selections) -> (loss per lane, dL/d output).
pub type Loss<'a, const W: usize> = &'a dyn Fn(&[Vec<[f64; W]>]) -> ([f64; W], Vec<Vec<[f64; W]>>);

impl Compiled {
    /// Registers at (t, y): states, every assignment, every rate (in the rate registers).
    pub(crate) fn eval_at<const W: usize>(&self, w: &mut Work<W>, t: f64, y: &[[f64; W]]) {
        w.r[0] = [t; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
        }
        // the time tape, then every block's value and post tapes, in one tape
        self.set_delays(w);
        lanes::run::<W>(&self.eval_tape, &mut w.r);
    }

    fn rates_now<const W: usize>(&self, w: &Work<W>, f: &mut [[f64; W]]) {
        for blk in &self.blocks {
            for (k, &s) in blk.states.iter().enumerate() {
                f[s] = w.r[blk.freg[k] as usize];
            }
        }
    }

    fn zero_adj<const W: usize>(&self, w: &mut Work<W>) {
        for &a in &self.adj_regs {
            w.r[a as usize] = [0.0; W];
        }
    }

    fn adj<const W: usize>(&self, w: &Work<W>, reg: u32) -> [f64; W] {
        w.r[self.adj_of[&reg] as usize]
    }

    fn collect<const W: usize>(&self, w: &Work<W>, ybar: Option<&mut [[f64; W]]>, pbar: &mut [[f64; W]]) {
        if let Some(yb) = ybar {
            for (i, &reg) in self.state_regs.iter().enumerate() {
                let a = self.adj(w, reg);
                for q in 0..W {
                    yb[i][q] += a[q];
                }
            }
        }
        for (c, &reg) in self.const_regs.iter().enumerate() {
            let a = self.adj(w, reg);
            for q in 0..W {
                pbar[c][q] += a[q];
            }
        }
        // the discrete variables' adjoints follow the constants' where the caller keeps them (models with events)
        for (p, &reg) in pbar[self.const_regs.len()..].iter_mut().zip(&self.discrete_regs) {
            let a = self.adj(w, reg);
            for q in 0..W {
                p[q] += a[q];
            }
        }
    }

    /// ybar += J^T λ, pbar += f_p^T λ at the current registers (see `eval_at`).
    pub(crate) fn vjp<const W: usize>(&self, w: &mut Work<W>, lam: &[[f64; W]], ybar: &mut [[f64; W]], pbar: &mut [[f64; W]]) {
        self.zero_adj(w);
        for blk in &self.blocks {
            for (k, &s) in blk.states.iter().enumerate() {
                w.r[self.adj_of[&blk.freg[k]] as usize] = lam[s];
            }
        }
        for blk in self.blocks.iter().rev() {
            lanes::run::<W>(&blk.post_adj, &mut w.r);
            lanes::run::<W>(&blk.val_adj, &mut w.r);
            // the block's own part: J_bb^T λ_b
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            for (e, &(i, j)) in blk.jent.iter().enumerate() {
                let jv = w.r[blk.jreg[e] as usize];
                let li = lam[blk.states[i as usize]];
                let a = self.adj_of[&blk.sreg[j as usize]] as usize;
                for q in 0..W {
                    w.r[a][q] += jv[q] * li[q];
                }
            }
        }
        lanes::run::<W>(&self.time_adj, &mut w.r);
        self.collect(w, Some(ybar), pbar);
    }

    /// Adjoint of the outputs at the current registers: ybar += d(seed . selections)/dy, pbar += .../dp.
    fn out_adj<const W: usize>(&self, w: &mut Work<W>, sel: &[u32], seed: &[[f64; W]], ybar: &mut [[f64; W]], pbar: &mut [[f64; W]]) {
        self.zero_adj(w);
        let mut direct_p: Vec<(usize, [f64; W])> = vec![];
        for (j, &reg) in sel.iter().enumerate() {
            if let Some(c) = self.const_regs.iter().position(|&r| r == reg) {
                direct_p.push((c, seed[j]));
                continue;
            }
            if let Some(&a) = self.adj_of.get(&reg) {
                for q in 0..W {
                    w.r[a as usize][q] += seed[j][q];
                }
            }
        }
        // constants selected directly are not propagated twice
        for &(c, _) in &direct_p {
            w.r[self.adj_of[&self.const_regs[c]] as usize] = [0.0; W];
        }
        for blk in self.blocks.iter().rev() {
            lanes::run::<W>(&blk.post_adj, &mut w.r);
        }
        lanes::run::<W>(&self.time_adj, &mut w.r);
        self.collect(w, Some(ybar), pbar);
        for (c, v) in direct_p {
            for q in 0..W {
                pbar[c][q] += v[q];
            }
        }
    }

    fn tblocks<const W: usize>(&self) -> Result<TBlocks<W>, CoreError> {
        let mut lu = vec![];
        let mut tent = vec![];
        let mut vals = vec![];
        for blk in &self.blocks {
            let t: Vec<(u32, u32)> = blk.jent.iter().map(|&(i, j)| (j, i)).collect();
            let n = blk.states.len();
            lu.push(ShiftLu::new(n, &t, n <= crate::solver::DENSE_MAX)?);
            vals.push(vec![[0.0; W]; t.len()]);
            tent.push(t);
        }
        Ok(TBlocks { lu, tent, vals, scratch: vec![], col: vec![] })
    }

    /// Solve (I - g J)^T ν = k̄ at the current registers; rbar = J^T ν = (ν - k̄) / g; pbar += f_p^T ν.
    fn tsolve<const W: usize>(
        &self,
        w: &mut Work<W>,
        tb: &mut TBlocks<W>,
        g: f64,
        kbar: &[[f64; W]],
        nu: &mut [[f64; W]],
        rbar: &mut [[f64; W]],
        pbar: &mut [[f64; W]],
    ) -> Result<(), CoreError> {
        self.zero_adj(w);
        for (bi, blk) in self.blocks.iter().enumerate().rev() {
            let n = blk.states.len();
            lanes::run::<W>(&blk.post_adj, &mut w.r);
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            for e in 0..blk.jent.len() {
                let jv = w.r[blk.jreg[e] as usize];
                tb.vals[bi][e] = jv.map(|x| -g * x);
            }
            let ones = vec![1.0; n];
            let ok = tb.lu[bi].factor(&tb.tent[bi], &ones, &tb.vals[bi], &mut tb.scratch);
            if let Some(q) = ok.iter().position(|&o| !o) {
                return Err(CoreError::SolveFailed { lane: Some(q), reason: "adjoint: singular I - gJ".into(), time: w.r[0][0] });
            }
            let mut rhs: Vec<[f64; W]> = blk
                .states
                .iter()
                .enumerate()
                .map(|(k, &s)| {
                    let a = w.r[self.adj_of[&blk.sreg[k]] as usize];
                    std::array::from_fn(|q| kbar[s][q] + g * a[q])
                })
                .collect();
            tb.lu[bi].solve(&mut rhs, &mut tb.col);
            for (k, &s) in blk.states.iter().enumerate() {
                nu[s] = rhs[k];
                w.r[self.adj_of[&blk.freg[k]] as usize] = rhs[k];
            }
            // J_bb^T ν_b into the block's own states, then ν through the rates to everything else they read
            for (e, &(i, j)) in blk.jent.iter().enumerate() {
                let jv = w.r[blk.jreg[e] as usize];
                let ni = rhs[i as usize];
                let a = self.adj_of[&blk.sreg[j as usize]] as usize;
                for q in 0..W {
                    w.r[a][q] += jv[q] * ni[q];
                }
            }
            lanes::run::<W>(&blk.val_adj, &mut w.r);
        }
        lanes::run::<W>(&self.time_adj, &mut w.r);
        self.collect(w, None, pbar);
        // rbar = J^T ν (= (ν - k̄) / g, without the cancellation)
        for (i, &reg) in self.state_regs.iter().enumerate() {
            rbar[i] = self.adj(w, reg);
        }
        Ok(())
    }

    /// dL/dp of the initial values: pbar += (dy0/dp)^T ȳ0, and the adjoint of each constant an initial assignment
    /// sets (pbar of it, what the run read) carried to the constants its value reads. The given value of such a
    /// constant is overwritten at the start: its own entry becomes 0 (as its forward tangent).
    fn init_adj_into<const W: usize>(&self, w: &mut Work<W>, consts: &[[f64; W]], ybar0: &[[f64; W]], pbar: &mut [[f64; W]], t0: f64) -> Result<(), CoreError> {
        self.start(w, Some(consts), t0)?;
        self.zero_adj(w);
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[self.adj_of[&reg] as usize] = ybar0[i];
        }
        let ia: Vec<usize> = self
            .ia_const_regs
            .iter()
            .map(|r| self.const_regs.iter().position(|c| c == r).expect("an initial assignment's constant"))
            .collect();
        for (&c, &reg) in ia.iter().zip(&self.ia_const_regs) {
            w.r[self.adj_of[&reg] as usize] = pbar[c];
        }
        lanes::run::<W>(&self.init_adj, &mut w.r);
        for (c, &reg) in self.const_regs.iter().enumerate() {
            if ia.contains(&c) {
                pbar[c] = [0.0; W];
                continue;
            }
            let a = self.adj(w, reg);
            for q in 0..W {
                pbar[c][q] += a[q];
            }
        }
        Ok(())
    }

    /// Gradient of `loss(outputs)` with respect to the constants and the initial states.
    pub fn gradient<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        method: Adjoint,
        loss: Loss<'_, W>,
    ) -> Result<Gradient<W>, CoreError> {
        self.gradient_changes(consts, &[], times, selections, o, method, loss)
    }

    /// [`Compiled::gradient`] of a run with timed changes of constants (as [`Compiled::simulate_changes`];
    /// SOLVER_GAPS G-11, opt-in). The states are continuous at a change and its time is fixed, so the adjoint jump is
    /// the identity: the backward sweep takes, per step, the constants of its segment, and a changed constant's
    /// adjoint collected after its change (where it holds the given value, not the parameter) is dropped when the
    /// sweep crosses the change. The gradient of a changed constant is then that of its value before the first
    /// change. With changes: [`Adjoint::Discrete`] only, and no events.
    #[allow(clippy::too_many_arguments)]
    pub fn gradient_changes<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        method: Adjoint,
        loss: Loss<'_, W>,
    ) -> Result<Gradient<W>, CoreError> {
        if o.factor_precision != crate::solver::FactorPrecision::Double {
            return Err(CoreError::unsupported("adjoints with single-precision factors", "factor_precision"));
        }
        if !changes.is_empty() {
            if !matches!(method, Adjoint::Discrete(_)) {
                return Err(CoreError::unsupported("gradient (adjoint) with timed changes, other than discrete", "adjoint"));
            }
            if !self.events.is_empty() {
                return Err(CoreError::unsupported("gradient (adjoint) with timed changes of a model with events", "events"));
            }
        }
        self.refuse_dae("an adjoint gradient")?;
        self.refuse_rate_derivatives(selections, "gradient (adjoint)")?;
        self.refuse_adjoint_events()?;
        if let Some(&r) = self.ia_target_regs.iter().find(|r| !self.ia_const_regs.contains(r)) {
            // a discrete variable has no adjoint register: its initial assignment's derivative would be lost
            let j = self.discrete_regs.iter().position(|&d| d == r).unwrap_or(0);
            return Err(CoreError::unsupported(
                "gradient (adjoint) of a model with an initial assignment to a discrete variable",
                self.discrete_ids.get(j).map(|s| s.as_str()).unwrap_or("discrete"),
            ));
        }
        // the rest phase of a steady-state or pre-equilibrated start (`(t_hold, tol)`)
        let rest = self.rest_phase(o)?;
        let c: Vec<[f64; W]> = match consts {
            Some(c) => c.to_vec(),
            None => self.const_default.iter().map(|&v| [v; W]).collect(),
        };
        if o.method.rosenbrock() {
            return Err(CoreError::Input(format!(
                "adjoints are not available with the Rosenbrock method {} (use a Runge-Kutta method, BDF or LSODA)",
                o.method.name()
            )));
        }
        let tab = match method {
            Adjoint::Discrete(_) => Some(o.method.tableau().ok_or_else(|| {
                CoreError::Input(format!(
                    "the discrete adjoint needs a Runge-Kutta method, not {} (use the interpolated adjoint)",
                    o.method.name()
                ))
            })?),
            // the forward method may be any (Radau, BDF, LSODA too); the backward DIRK is its own if implicit
            _ => o.method.tableau(),
        };
        let stride = match method {
            Adjoint::Discrete(Checkpoint::All) | Adjoint::Interpolated => 1,
            Adjoint::Discrete(Checkpoint::Every(k)) => k.max(1),
            Adjoint::Discrete(Checkpoint::Bisection) | Adjoint::Discrete(Checkpoint::Binomial(_)) => usize::MAX,
            Adjoint::Backsolve => usize::MAX,
        };
        if !self.delays.is_empty() {
            let why = if matches!(method, Adjoint::Discrete(cp) if cp != Checkpoint::All) {
                // the history reads every stored step: checkpoints would store them all anyway
                Some("discrete adjoint of a model with delay() with checkpoints (the history needs every step: use Checkpoint::All)")
            } else if method == Adjoint::Backsolve {
                // by design: integrating the state backward from T needs y(t - d), an earlier state not yet
                // recomputed; with the forward run stored it is the interpolated adjoint
                Some("backsolve adjoint of a model with delay(): the delay equation cannot be integrated backward \
                      (it reads the earlier state y(t - d)); use Adjoint::Interpolated, which reads the stored forward run")
            } else if !self.events.is_empty() && method == Adjoint::Interpolated {
                Some("interpolated adjoint of a model with delay() and events (the discrete adjoint takes them)")
            } else if self.events.iter().any(|e| e.reads_delay) {
                Some("gradient (adjoint) of an event whose trigger or values read a delayed value")
            } else if !self.events.is_empty() && self.delays.iter().any(|dl| dl.x_reads_discrete) {
                Some("gradient (adjoint) of a delay() of a discrete variable in a model with events")
            } else if rest.is_some() {
                Some("gradient (adjoint) of a model with delay() and a steady-state start")
            } else if !changes.is_empty() {
                Some("gradient (adjoint) of a model with delay() and timed changes")
            } else {
                None
            };
            if let Some(why) = why {
                return Err(CoreError::unsupported(why, "delay"));
            }
        }
        // a model with state events (or delay()) runs every lane alone, so does its gradient
        if W > 1 && (self.has_state_events() || !self.delays.is_empty()) {
            return self.gradient_each::<W>(&c, times, selections, o, method, loss);
        }
        let fo = SimOptions { record_steps: true, record_states: stride, ..o.clone() };
        let fwd = self.simulate_changes::<W>(Some(&c), changes, times, selections, &fo)?;
        if let Some(q) = fwd.lane_errors.iter().position(|e| e.is_some()) {
            return Err(CoreError::SolveFailed { lane: Some(q), reason: fwd.lane_errors[q].clone().unwrap(), time: 0.0 });
        }
        let (lval, seeds) = loss(&fwd.values);
        if seeds.len() != times.len() || seeds.iter().any(|s| s.len() != selections.len()) {
            return Err(CoreError::Input("loss gradient must have one row per time and one entry per selection".into()));
        }
        let ns = self.n_states();
        let np = self.const_regs.len();
        let nd = self.discrete_regs.len();
        let mut g = Gradient {
            values: fwd.values.clone(),
            loss: lval,
            // (the discrete variables' adjoints after the constants', dropped at the end)
            grad: vec![[0.0; W]; np + nd],
            grad_y0: vec![[0.0; W]; ns],
            forward_steps: fwd.steps,
            backward_steps: 0,
            recomputed_steps: 0,
            stored_states: fwd.step_y.len(),
        };
        let mut w = self.take_work::<W>();
        self.start(&mut w, Some(&c), o.t0)?;
        // the rest state itself (before the events at t0); a model's own steady-state start with initial assignments
        // to constants reads those of the rest state
        let y_rest = fwd.start_y.clone();
        let settle = rest.is_some() && o.preequilibration.is_none() && !self.rest_ia_tape.is_empty();
        if rest.is_some() && y_rest.len() != ns {
            return Err(CoreError::Input("internal: rest state not recorded".into()));
        }
        if settle {
            self.set_rest_constants(&mut w, o.t0, &y_rest);
        }
        let steps: Vec<(f64, f64)> = fwd.step_log.clone();
        let n = steps.len();
        let d_start = self.discrete_regs.iter().map(|&r| w.r[r as usize]).collect();
        let jumps = Jumps::new(fwd.jumps.clone(), &steps, d_start);
        let t_end = match times.last() {
            // the end of a run with events: the last output time itself, not the sum of the last step
            Some(&t) if !jumps.list.is_empty() && n > 0 => t,
            _ => steps.last().map(|s| s.0 + s.1).unwrap_or(o.t0),
        };
        // outputs per step end (index of the step ending there; n_steps for none: before the first step = t0)
        let mut outs_at: Vec<Vec<usize>> = vec![vec![]; n + 1];
        for (k, &t) in times.iter().enumerate() {
            if t <= o.t0 {
                outs_at[0].push(k);
            } else {
                let tl = t - 1e-14 * t.abs();
                let idx = steps.partition_point(|s| s.0 + s.1 < tl);
                outs_at[(idx + 1).min(n)].push(k);
            }
        }
        let mut stored: std::collections::HashMap<usize, Vec<[f64; W]>> = fwd.step_y.iter().cloned().collect();
        // at an event's boundary the stored state is the one after it (BDF, Radau5 and LSODA store it before)
        for (j, &k) in jumps.list.iter().zip(&jumps.idx) {
            if let Some(y) = stored.get_mut(&k) {
                y.copy_from_slice(&j.snaps.last().expect("a snapshot").0);
            }
        }
        let mut ybar = vec![[0.0f64; W]; ns];
        match method {
            Adjoint::Discrete(cp) => {
                let tab = tab.unwrap();
                let mut tb = self.tblocks::<W>()?;
                let mut ctx =
                    Disc { tab: &tab, steps: &steps, o, outs_at: &outs_at, seeds: &seeds, sel: selections, jumps: &jumps,
                        changes, base: &c, seg: std::cell::Cell::new(0), swept: changes.partition_point(|ch| ch.0 <= t_end), dseeds: None };
                if !self.delays.is_empty() {
                    self.discrete_delay(&mut w, &mut tb, &mut ctx, &stored, times, &mut ybar, &mut g)?;
                    g.grad.truncate(np);
                    g.grad_y0 = ybar.clone();
                    self.init_adj_into(&mut w, &c, &ybar, &mut g.grad, o.t0)?;
                    return Ok(g);
                }
                let yn = stored.get(&n).cloned().ok_or_else(|| CoreError::Input("internal: final state not recorded".into()))?;
                self.add_outputs(&mut w, &ctx, n, &yn, &mut ybar, &mut g.grad);
                let y0 = stored[&0].clone();
                match cp {
                    Checkpoint::All => {
                        for k in (0..n).rev() {
                            self.back_step(&mut w, &mut tb, &mut ctx, k, &stored[&k], &mut ybar, &mut g)?;
                        }
                    }
                    Checkpoint::Every(kk) => {
                        let kk = kk.max(1);
                        let mut seg_end = n;
                        let mut start = ((n - usize::from(n > 0)) / kk) * kk;
                        loop {
                            // states of [start, seg_end) from the checkpoint at start
                            let mut seg = vec![stored[&start].clone()];
                            for k in start..seg_end.saturating_sub(1) {
                                let y = self.advance(&mut w, &ctx, k, seg.last().unwrap())?;
                                g.recomputed_steps += 1;
                                seg.push(y);
                            }
                            g.stored_states = g.stored_states.max(stored.len() + seg.len());
                            for k in (start..seg_end).rev() {
                                self.back_step(&mut w, &mut tb, &mut ctx, k, &seg[k - start], &mut ybar, &mut g)?;
                            }
                            if start == 0 {
                                break;
                            }
                            seg_end = start;
                            start -= kk;
                        }
                    }
                    Checkpoint::Binomial(c) => {
                        let mut held = 0usize;
                        self.revolve(&mut w, &mut tb, &mut ctx, 0, n, y0.clone(), c, &mut ybar, &mut g, 0, &mut held)?;
                        g.stored_states = held + 1;
                    }
                    Checkpoint::Bisection => {
                        let mut depth = 0usize;
                        self.bisect(&mut w, &mut tb, &mut ctx, 0, n, y0.clone(), &mut ybar, &mut g, 1, &mut depth)?;
                        g.stored_states = depth + 1;
                    }
                }
                if n > 0 {
                    self.add_outputs(&mut w, &ctx, 0, &y0, &mut ybar, &mut g.grad);
                }
                for j in jumps.at(0).iter().rev() {
                    self.jump_back(&mut w, j, j.t > o.t0, &mut ybar, &mut g.grad)?;
                }
            }
            Adjoint::Interpolated => {
                let tab = tab.unwrap_or_else(|| Method::Sdirk4.tableau().unwrap());
                ybar = if self.delays.is_empty() {
                    self.interpolated(&mut w, &tab, &steps, &stored, &jumps, times, selections, &seeds, o, t_end, &mut g)?
                } else {
                    self.interpolated_delay(&mut w, &tab, &steps, &stored, times, selections, &seeds, o, t_end, &mut g)?
                };
            }
            Adjoint::Backsolve => {
                let yn = stored.get(&n).cloned().ok_or_else(|| CoreError::Input("internal: final state not recorded".into()))?;
                ybar = self.backsolve(&mut w, &yn, &jumps, times, selections, &seeds, o, t_end, &mut g)?;
            }
        }
        g.grad.truncate(np);
        let Some((t_hold, _)) = rest else {
            g.grad_y0 = ybar.clone();
            self.init_adj_into(&mut w, &c, &ybar, &mut g.grad, o.t0)?;
            return Ok(g);
        };
        // the start is the rest state y*(p): through it to the guess and the constants, then the guess's initial
        // values (under the pre-equilibration's constants; what it overrides is not the run's constant)
        let start_c = match &o.preequilibration {
            Some(pre) => self.pre_consts(&c, pre),
            None => c.clone(),
        };
        let mut pstart = self.rest_adjoint(&mut w, &start_c, o, t_hold, &y_rest, settle, &mut ybar, &mut g.grad)?;
        g.grad_y0 = ybar.clone();
        self.init_adj_into(&mut w, &start_c, &ybar, &mut pstart, o.t0)?;
        if let Some(pre) = &o.preequilibration {
            for &(i, _) in &pre.constants {
                pstart[i] = [0.0; W];
            }
        }
        for (a, b) in g.grad.iter_mut().zip(&pstart) {
            for q in 0..W {
                a[q] += b[q];
            }
        }
        Ok(g)
    }

    /// The constants the initial assignments set, at the rest state `y` (as the forward run evaluates them), and what
    /// reads them.
    fn set_rest_constants<const W: usize>(&self, w: &mut Work<W>, t0: f64, y: &[[f64; W]]) {
        w.r[0] = [t0; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
        }
        lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
        lanes::run::<W>(&self.const_tape, &mut w.r);
    }

    /// The adjoint of the rest state y*(p) (implicit function theorem on the conservation-reduced blocks, as
    /// `steady_tan`): `ybar` is dL/dy* on entry and dL/dy0 (the guess of the rest search) on return, and the
    /// result is the constants' part through the rest equations, evaluated under `start_c`. `pbar` is the run's
    /// adjoint of the constants: with `settle` (initial assignments to constants read at the rest state) the
    /// entries of those constants are taken out of it, through c = C(y*, θ) and into θ and y*.
    #[allow(clippy::too_many_arguments)]
    fn rest_adjoint<const W: usize>(
        &self,
        w: &mut Work<W>,
        start_c: &[[f64; W]],
        o: &SimOptions,
        t_hold: f64,
        y: &[[f64; W]],
        settle: bool,
        ybar: &mut Vec<[f64; W]>,
        pbar: &mut [[f64; W]],
    ) -> Result<Vec<[f64; W]>, CoreError> {
        let np = self.const_regs.len();
        let ns = self.n_states();
        let mut guess = None;
        self.start(w, Some(start_c), o.t0)?;
        if o.preequilibration.is_some() {
            guess = Some(w.y.clone());
        }
        if settle {
            self.set_rest_constants(w, o.t0, y);
        }
        self.eval_at(w, t_hold, y);
        // per block: the reduced matrix (Zᵀ J Z)ᵀ, factored (None per lane: a neutral state, no sensitivity)
        let mut red = Vec::with_capacity(self.blocks.len());
        for (bi, blk) in self.blocks.iter().enumerate() {
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            let jv: Vec<[f64; W]> = blk.jreg.iter().map(|&r| w.r[r as usize]).collect();
            let r = blk.range_rank;
            let mut per_lane = Vec::with_capacity(W);
            for q in 0..W {
                let m = self.rest_reduced(bi, &jv, q);
                let mut t = vec![[0.0f64; 1]; r * r];
                for i in 0..r {
                    for j in 0..r {
                        t[i * r + j] = m[j * r + i];
                    }
                }
                let mut piv = vec![[0.0f64; 1]; r];
                if pkt_linalg::linalg::lu_factor_lanes::<1>(r, &mut t, &mut piv)[0] {
                    per_lane.push(Some((t, piv)));
                } else if blk.states.len() == 1 && self.neutral_adjoint(w, q, blk.states[0], start_c, o, guess.as_deref())? {
                    per_lane.push(None);
                } else {
                    return Err(CoreError::SolveFailed {
                        lane: Some(q),
                        reason: format!(
                            "steady-state gradient (adjoint): singular reduced Jacobian in block {bi} ({}): the rest \
                             state is not isolated, its derivative is not defined",
                            self.block_names(bi)
                        ),
                        time: t_hold,
                    });
                }
            }
            red.push(per_lane);
        }
        // neutral_adjoint ran the initial tapes: the registers again
        self.eval_at(w, t_hold, y);
        let run_ybar = ybar.clone();
        if !settle {
            let (y0bar, mut p) = self.rest_pass_adj(w, y, &red, &run_ybar);
            *ybar = y0bar;
            // the constants an initial assignment sets keep their start values: the run's adjoint of them goes
            // to the initial tapes with the rest equations' (`init_adj_into`)
            for &reg in &self.ia_const_regs {
                let i = self.const_regs.iter().position(|&r| r == reg).expect("an initial assignment's constant");
                for q in 0..W {
                    p[i][q] += pbar[i][q];
                }
                pbar[i] = [0.0; W];
            }
            return Ok(p);
        }
        // settle: c = C(y*, θ). The targets' adjoint c̄ solves (I - H) c̄ = c̄_run + R(ȳ) with R the rest pass's
        // adjoint of the targets and H = R C_yᵀ
        let ia: Vec<usize> = self
            .ia_const_regs
            .iter()
            .map(|r| self.const_regs.iter().position(|c| c == r).expect("an initial assignment's constant"))
            .collect();
        if ia.len() != self.ia_target_regs.len() {
            return Err(CoreError::unsupported("gradient (adjoint) of an initial assignment to a discrete variable", "discrete"));
        }
        let m = ia.len();
        let none: Seeds<W> = std::array::from_fn(|_| vec![]);
        let zero_sd = vec![[0.0; W]; self.discrete_regs.len() + self.ia_const_regs.len()];
        // C_y (targets x states) and C_θ (targets x constants), a column per tangent pass
        let slot_of: Vec<usize> = self
            .ia_const_regs
            .iter()
            .map(|r| self.ia_target_regs.iter().position(|t| t == r).expect("a constant target"))
            .collect();
        let mut cy: Vec<Vec<[f64; W]>> = Vec::with_capacity(ns);
        for i in 0..ns {
            let mut s = vec![[0.0; W]; ns];
            s[i] = [1.0; W];
            self.seed_tan(w, &none, &zero_sd);
            let t = self.ia_tangents(w, o.t0, t_hold, y, &s);
            cy.push(slot_of.iter().map(|&k| t[k]).collect());
        }
        let mut cth: Vec<Vec<[f64; W]>> = Vec::with_capacity(np);
        for k in 0..np {
            if ia.contains(&k) {
                cth.push(vec![[0.0; W]; m]);
                continue;
            }
            let dir: Seeds<W> = std::array::from_fn(|_| vec![k]);
            self.seed_tan(w, &dir, &zero_sd);
            let s = vec![[0.0; W]; ns];
            let t = self.ia_tangents(w, o.t0, t_hold, y, &s);
            cth.push(slot_of.iter().map(|&k| t[k]).collect());
        }
        let cyt = |v: &[[f64; W]]| -> Vec<[f64; W]> {
            (0..ns).map(|i| std::array::from_fn(|q| (0..m).map(|j| cy[i][j][q] * v[j][q]).sum())).collect()
        };
        let mut h = Vec::with_capacity(m);
        for j in 0..m {
            let mut e = vec![[0.0; W]; m];
            e[j] = [1.0; W];
            let (_, p) = self.rest_pass_adj(w, y, &red, &cyt(&e));
            h.push(ia.iter().map(|&c| p[c]).collect::<Vec<_>>());
        }
        let (_, p) = self.rest_pass_adj(w, y, &red, &run_ybar);
        let mut cbar = vec![[0.0f64; W]; m];
        for q in 0..W {
            let mut a = vec![[0.0f64; 1]; m * m];
            for i in 0..m {
                for (j, col) in h.iter().enumerate() {
                    a[i * m + j] = [f64::from(u8::from(i == j)) - col[i][q]];
                }
            }
            let mut piv = vec![[0.0f64; 1]; m];
            if !pkt_linalg::linalg::lu_factor_lanes::<1>(m, &mut a, &mut piv)[0] {
                return Err(CoreError::SolveFailed {
                    lane: Some(q),
                    reason: "steady-state gradient (adjoint): the rest state and its initial assignments are singular \
                             (I - dC/dc)"
                        .into(),
                    time: t_hold,
                });
            }
            let mut v: Vec<[f64; 1]> = ia.iter().map(|&c| [pbar[c][q] + p[c][q]]).collect();
            pkt_linalg::linalg::lu_solve_lanes::<1>(m, &a, &piv, &mut v);
            for (c, v) in cbar.iter_mut().zip(&v) {
                c[q] = v[0];
            }
        }
        let total: Vec<[f64; W]> =
            run_ybar.iter().zip(cyt(&cbar)).map(|(a, b)| std::array::from_fn(|q| a[q] + b[q])).collect();
        let (y0bar, mut p) = self.rest_pass_adj(w, y, &red, &total);
        *ybar = y0bar;
        for &c in &ia {
            p[c] = [0.0; W];
            pbar[c] = [0.0; W];
        }
        for (k, col) in cth.iter().enumerate() {
            for q in 0..W {
                p[k][q] += (0..m).map(|j| col[j][q] * cbar[j][q]).sum::<f64>();
            }
        }
        Ok(p)
    }

    /// Whether the singular one-state block of state `s` is a pre-equilibration's neutral state with every constant
    /// free (`neutral_state`; its initial value, zero, must not depend on a constant).
    fn neutral_adjoint<const W: usize>(
        &self,
        w: &mut Work<W>,
        q: usize,
        s: usize,
        start_c: &[[f64; W]],
        o: &SimOptions,
        guess: Option<&[[f64; W]]>,
    ) -> Result<bool, CoreError> {
        let Some(y0) = guess else { return Ok(false) };
        let overridden: Vec<usize> = o.preequilibration.iter().flat_map(|p| p.constants.iter().map(|&(i, _)| i)).collect();
        // the states whose initial values depend on a constant
        let mut depends = vec![false; self.n_states()];
        let zero_sd = vec![[0.0; W]; self.discrete_regs.len() + self.ia_const_regs.len()];
        let mut scratch = self.take_work::<W>();
        self.start(&mut scratch, Some(start_c), o.t0)?;
        for k in (0..self.const_regs.len()).filter(|k| !overridden.contains(k)) {
            let dir: Seeds<W> = std::array::from_fn(|_| vec![k]);
            self.seed_tan(&mut scratch, &dir, &zero_sd);
            lanes::run::<W>(&self.init_jvp, &mut scratch.r);
            for (i, &reg) in self.state_regs.iter().enumerate() {
                depends[i] |= scratch.r[self.tan[reg as usize] as usize][q] != 0.0;
            }
        }
        let free: Vec<u32> =
            (0..self.const_regs.len()).filter(|k| !overridden.contains(k)).map(|k| self.const_regs[k]).collect();
        Ok(self.neutral_state(w, q, s, |i| y0[i][q] == 0.0 && !depends[i], &free))
    }

    /// One transposed pass of the rest state's implicit derivative: from `ybar` (dL/dy*), blocks in reverse order,
    /// (Zᵀ J_bb Z)ᵀ μ = Zᵀ (ȳ_b + what later blocks give), ν_b = -Z μ on the block's rates; returns
    /// (dL/dy0 = ȳ + J^T ν, f_θ^T ν). A state at 0 (clamped by the rest start) has no derivative.
    fn rest_pass_adj<const W: usize>(
        &self,
        w: &mut Work<W>,
        y: &[[f64; W]],
        red: &[Vec<Option<(Vec<[f64; 1]>, Vec<[f64; 1]>)>>],
        ybar: &[[f64; W]],
    ) -> (Vec<[f64; W]>, Vec<[f64; W]>) {
        let mut ybar: Vec<[f64; W]> =
            ybar.iter().zip(y).map(|(a, y)| std::array::from_fn(|q| if y[q] == 0.0 { 0.0 } else { a[q] })).collect();
        self.zero_adj(w);
        for (bi, blk) in self.blocks.iter().enumerate().rev() {
            let (n, r) = (blk.states.len(), blk.range_rank);
            lanes::run::<W>(&blk.post_adj, &mut w.r);
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            let a: Vec<[f64; W]> = blk
                .states
                .iter()
                .enumerate()
                .map(|(k, &s)| {
                    let a = w.r[self.adj_of[&blk.sreg[k]] as usize];
                    std::array::from_fn(|q| if y[s][q] == 0.0 { 0.0 } else { ybar[s][q] + a[q] })
                })
                .collect();
            let z = &blk.range_basis;
            let mut nu = vec![[0.0f64; W]; n];
            for q in 0..W {
                let Some((m, piv)) = &red[bi][q] else { continue };
                let mut v: Vec<[f64; 1]> = (0..r).map(|c| [(0..n).map(|k| z[c * n + k] * a[k][q]).sum::<f64>()]).collect();
                pkt_linalg::linalg::lu_solve_lanes::<1>(r, m, piv, &mut v);
                for (k, nu) in nu.iter_mut().enumerate() {
                    nu[q] = -(0..r).map(|c| z[c * n + k] * v[c][0]).sum::<f64>();
                }
            }
            for (k, &f) in blk.freg.iter().enumerate() {
                w.r[self.adj_of[&f] as usize] = nu[k];
            }
            for (e, &(i, j)) in blk.jent.iter().enumerate() {
                let jv = w.r[blk.jreg[e] as usize];
                let ni = nu[i as usize];
                let a = self.adj_of[&blk.sreg[j as usize]] as usize;
                for q in 0..W {
                    w.r[a][q] += jv[q] * ni[q];
                }
            }
            lanes::run::<W>(&blk.val_adj, &mut w.r);
        }
        lanes::run::<W>(&self.time_adj, &mut w.r);
        let mut pbar = vec![[0.0; W]; self.const_regs.len() + self.discrete_regs.len()];
        self.collect(w, None, &mut pbar);
        pbar.truncate(self.const_regs.len());
        for (i, &reg) in self.state_regs.iter().enumerate() {
            let a = self.adj(w, reg);
            for q in 0..W {
                ybar[i][q] += a[q];
            }
        }
        (ybar, pbar)
    }

    /// [`Compiled::gradient`] lane by lane (state events): the forward run of the batch and its loss, then each set
    /// alone with its lane of the loss's gradient.
    fn gradient_each<const W: usize>(
        &self,
        c: &[[f64; W]],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        method: Adjoint,
        loss: Loss<'_, W>,
    ) -> Result<Gradient<W>, CoreError> {
        let values = self.simulate_changes::<W>(Some(c), &[], times, selections, o)?;
        if let Some(q) = values.lane_errors.iter().position(|e| e.is_some()) {
            return Err(CoreError::SolveFailed { lane: Some(q), reason: values.lane_errors[q].clone().unwrap(), time: 0.0 });
        }
        let (lval, seeds) = loss(&values.values);
        if seeds.len() != times.len() || seeds.iter().any(|s| s.len() != selections.len()) {
            return Err(CoreError::Input("loss gradient must have one row per time and one entry per selection".into()));
        }
        let mut out = Gradient {
            values: values.values,
            loss: lval,
            grad: vec![[0.0; W]; self.const_regs.len()],
            grad_y0: vec![[0.0; W]; self.n_states()],
            forward_steps: 0,
            backward_steps: 0,
            recomputed_steps: 0,
            stored_states: 0,
        };
        for q in 0..W {
            let one: Vec<[f64; 1]> = c.iter().map(|v| [v[q]]).collect();
            let seed: Vec<Vec<[f64; 1]>> = seeds.iter().map(|r| r.iter().map(|v| [v[q]]).collect()).collect();
            let g = self
                .gradient::<1>(Some(&one), times, selections, o, method, &|_| ([lval[q]], seed.clone()))
                .map_err(|e| match e {
                    CoreError::SolveFailed { reason, time, .. } => CoreError::SolveFailed { lane: Some(q), reason, time },
                    e => e,
                })?;
            for (a, b) in out.grad.iter_mut().zip(&g.grad).chain(out.grad_y0.iter_mut().zip(&g.grad_y0)) {
                a[q] = b[0];
            }
            out.forward_steps = out.forward_steps.max(g.forward_steps);
            out.backward_steps = out.backward_steps.max(g.backward_steps);
            out.recomputed_steps = out.recomputed_steps.max(g.recomputed_steps);
            out.stored_states = out.stored_states.max(g.stored_states);
        }
        Ok(out)
    }

    fn add_outputs<const W: usize>(&self, w: &mut Work<W>, d: &Disc<W>, at: usize, y: &[[f64; W]], ybar: &mut [[f64; W]], pbar: &mut [[f64; W]]) {
        if d.outs_at[at].is_empty() {
            return;
        }
        let t = match d.jumps.at(at).last() {
            Some(j) => j.t,
            None if at == 0 => d.o.t0,
            None => d.steps[at - 1].0 + d.steps[at - 1].1,
        };
        self.set_segment(w, d, d.segment(t));
        self.set_discrete(w, d.jumps.d_for(at));
        if let Some(h) = w.hist.as_mut() {
            // the history read from the right at an output, as the forward run reads it
            h.step_t = t;
        }
        self.eval_at(w, t, y);
        for &k in &d.outs_at[at] {
            self.out_adj(w, d.sel, &d.seeds[k], ybar, pbar);
            if let Some(q) = &d.dseeds {
                q.borrow_mut().seeds.push((t, false, self.delays.iter().map(|dl| self.adj(w, dl.sym)).collect(), None));
            }
        }
    }

    /// The constants of segment `seg` of `d` into the registers (and what reads them), when they are not there.
    fn set_segment<const W: usize>(&self, w: &mut Work<W>, d: &Disc<W>, seg: usize) {
        if d.changes.is_empty() || d.seg.get() == seg {
            return;
        }
        for (i, &reg) in self.const_regs.iter().enumerate() {
            w.r[reg as usize] = d.base[i];
        }
        for ch in &d.changes[..seg] {
            for &(i, v) in &ch.1 {
                w.r[self.const_regs[i] as usize] = v;
            }
        }
        self.refresh(w);
        d.seg.set(seg);
    }

    /// The state after step k from its start y (the step recomputed with the forward step size, fresh factors).
    fn advance<const W: usize>(&self, w: &mut Work<W>, d: &Disc<W>, k: usize, y: &[[f64; W]]) -> Result<Vec<[f64; W]>, CoreError> {
        let (t, h) = d.steps[k];
        self.set_segment(w, d, d.segment(t));
        self.set_discrete(w, d.jumps.d_for(k));
        self.eval_at(w, t, y);
        w.y.copy_from_slice(y);
        w.have.iter_mut().for_each(|v| *v = false);
        w.stage_save = None;
        self.try_step_rk(w, t, h, d.o, d.tab)
            .map_err(|_| CoreError::SolveFailed { lane: None, reason: "adjoint: recomputed step failed".into(), time: t })?;
        Ok(match d.jumps.at(k + 1).last() {
            Some(j) => j.snaps.last().expect("a snapshot").0.clone(),
            None => self.state_regs.iter().map(|&r| w.r[r as usize]).collect(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn bisect<const W: usize>(
        &self,
        w: &mut Work<W>,
        tb: &mut TBlocks<W>,
        d: &mut Disc<W>,
        a: usize,
        b: usize,
        ya: Vec<[f64; W]>,
        ybar: &mut [[f64; W]],
        g: &mut Gradient<W>,
        level: usize,
        depth: &mut usize,
    ) -> Result<(), CoreError> {
        *depth = (*depth).max(level);
        if b <= a {
            return Ok(());
        }
        if b - a == 1 {
            return self.back_step(w, tb, d, a, &ya, ybar, g);
        }
        let m = (a + b) / 2;
        let mut y = ya.clone();
        for k in a..m {
            y = self.advance(w, d, k, &y)?;
            g.recomputed_steps += 1;
        }
        self.bisect(w, tb, d, m, b, y, ybar, g, level + 1, depth)?;
        self.bisect(w, tb, d, a, m, ya, ybar, g, level + 1, depth)
    }

    /// The binomial schedule on steps [a, b) from the state `ya` at a, with `c` more states allowed (`in_use` held
    /// now, `peak` the most held at once): the state at a + [`revolve_advance`] is stored, the right part reversed
    /// with c - 1 more states, then the left with c.
    #[allow(clippy::too_many_arguments)]
    fn revolve<const W: usize>(
        &self,
        w: &mut Work<W>,
        tb: &mut TBlocks<W>,
        d: &mut Disc<W>,
        a: usize,
        b: usize,
        ya: Vec<[f64; W]>,
        c: usize,
        ybar: &mut [[f64; W]],
        g: &mut Gradient<W>,
        in_use: usize,
        peak: &mut usize,
    ) -> Result<(), CoreError> {
        *peak = (*peak).max(in_use);
        if b <= a {
            return Ok(());
        }
        let len = b - a;
        if len == 1 {
            return self.back_step(w, tb, d, a, &ya, ybar, g);
        }
        if c == 0 {
            // no state to spare: each step from a again
            for k in (a..b).rev() {
                let mut y = ya.clone();
                for j in a..k {
                    y = self.advance(w, d, j, &y)?;
                    g.recomputed_steps += 1;
                }
                self.back_step(w, tb, d, k, &y, ybar, g)?;
            }
            return Ok(());
        }
        let m = a + revolve_advance(len, c + 1);
        let mut y = ya.clone();
        for k in a..m {
            y = self.advance(w, d, k, &y)?;
            g.recomputed_steps += 1;
        }
        self.revolve(w, tb, d, m, b, y, c - 1, ybar, g, in_use + 1, peak)?;
        self.revolve(w, tb, d, a, m, ya, c, ybar, g, in_use, peak)
    }

    /// Backward through step k (from y_k): ybar (adjoint of y_{k+1}) becomes the adjoint of y_k; the outputs at
    /// y_k (the step's start) are added.
    #[allow(clippy::too_many_arguments)]
    fn back_step<const W: usize>(
        &self,
        w: &mut Work<W>,
        tb: &mut TBlocks<W>,
        d: &mut Disc<W>,
        k: usize,
        yk: &[[f64; W]],
        ybar: &mut [[f64; W]],
        g: &mut Gradient<W>,
    ) -> Result<(), CoreError> {
        let tab = d.tab;
        let (t, h) = d.steps[k];
        let ns = self.n_states();
        // crossing changes backward: what a changed constant collected after its change was its given value's
        let seg = d.segment(t);
        if seg < d.swept {
            for ch in &d.changes[seg..d.swept] {
                for &(i, _) in &ch.1 {
                    g.grad[i] = [0.0; W];
                }
            }
            d.swept = seg;
        }
        self.set_segment(w, d, seg);
        // the events at the step's end: ybar becomes the adjoint of the state before them (with delay(): done by
        // the delay part, `discrete_delay`)
        for j in d.jumps.at(k + 1).iter().rev().filter(|_| d.dseeds.is_none()) {
            self.jump_back(w, j, j.t > d.o.t0, ybar, &mut g.grad)?;
        }
        // recompute the stages
        self.set_discrete(w, d.jumps.d_for(k));
        if let Some(hi) = w.hist.as_mut() {
            hi.step_t = t;
        }
        self.eval_at(w, t, yk);
        w.y.copy_from_slice(yk);
        w.have.iter_mut().for_each(|v| *v = false);
        w.stage_save = Some(vec![vec![[0.0; W]; ns]; tab.s]);
        let r = self.try_step_rk(w, t, h, d.o, tab);
        let stages = w.stage_save.take().unwrap();
        r.map_err(|_| CoreError::SolveFailed { lane: None, reason: "adjoint: recomputed step failed".into(), time: t })?;
        // with delay(): the step's times, t_k and t_k + h, have adjoints (the stages' times and the step's length)
        let timed = d.dseeds.is_some();
        let (ybar1, y1): (Vec<[f64; W]>, Vec<[f64; W]>) = if timed {
            (ybar.to_vec(), self.state_regs.iter().map(|&r| w.r[r as usize]).collect())
        } else {
            (vec![], vec![])
        };
        let (mut t_lo, mut t_hi, mut h_bar) = ([0.0f64; W], [0.0f64; W], [0.0f64; W]);
        let mut kbar: Vec<Vec<[f64; W]>> = (0..tab.s).map(|s| ybar.iter().map(|v| v.map(|x| h * tab.b[s] * x)).collect()).collect();
        let mut rbar = vec![[0.0f64; W]; ns];
        let mut nu = vec![[0.0f64; W]; ns];
        for s in (0..tab.s).rev() {
            let ts = self.switch_cap(&w.r, t, t + tab.c[s] * h, 0);
            self.eval_at(w, ts, &stages[s]);
            for v in rbar.iter_mut() {
                *v = [0.0; W];
            }
            if tab.diag[s] == 0.0 {
                let ks = kbar[s].clone();
                self.vjp(w, &ks, &mut rbar, &mut g.grad);
            } else {
                let gg = h * tab.diag[s];
                let ks = kbar[s].clone();
                self.tsolve(w, tb, gg, &ks, &mut nu, &mut rbar, &mut g.grad)?;
            }
            if let Some(q) = &d.dseeds {
                let ta = self.adj(w, 0);
                for q in 0..W {
                    t_lo[q] += (1.0 - tab.c[s]) * ta[q];
                    t_hi[q] += tab.c[s] * ta[q];
                    for i in 0..ns {
                        h_bar[q] += rbar[i][q] * (stages[s][i][q] - yk[i][q]);
                    }
                }
                let zs = self.delays.iter().map(|dl| self.adj(w, dl.sym)).collect();
                q.borrow_mut().seeds.push((ts, ts > t, zs, Some((k, tab.c[s]))));
            }
            for i in 0..ns {
                for q in 0..W {
                    ybar[i][q] += rbar[i][q];
                }
            }
            for l in 0..s {
                let a = tab.a[s][l];
                if a == 0.0 {
                    continue;
                }
                for i in 0..ns {
                    for q in 0..W {
                        kbar[l][i][q] += h * a * rbar[i][q];
                    }
                }
            }
        }
        if timed {
            let mut acc = d.dseeds.as_ref().unwrap().borrow_mut();
            for q in 0..W {
                let mut hb = h_bar[q];
                for i in 0..ns {
                    hb += ybar1[i][q] * (y1[i][q] - yk[i][q]);
                }
                acc.tau[k][q] += t_lo[q] - hb / h;
                acc.tau[k + 1][q] += t_hi[q] + hb / h;
            }
        }
        g.backward_steps += 1;
        if k > 0 {
            self.add_outputs(w, d, k, yk, ybar, &mut g.grad);
        }
        Ok(())
    }
}

struct Disc<'a, const W: usize> {
    tab: &'a Tableau,
    steps: &'a [(f64, f64)],
    o: &'a SimOptions,
    outs_at: &'a [Vec<usize>],
    seeds: &'a [Vec<[f64; W]>],
    sel: &'a [u32],
    jumps: &'a Jumps<W>,
    /// the run's timed changes and its constants: the registers hold those of segment `seg` (the changes before it
    /// applied)
    changes: &'a [(f64, Vec<(usize, [f64; W])>)],
    base: &'a [[f64; W]],
    seg: std::cell::Cell<usize>,
    /// the segment of the last step swept backward (its changed constants' adjoints are dropped when it falls)
    swept: usize,
    /// with delay(): the delayed values' adjoints of the stages and outputs swept, `(time, read from the left,
    /// one per delay)`, taken into the history's nodes by the delay part (`delay_adjoint.rs`)
    dseeds: Option<std::cell::RefCell<DelayAcc<W>>>,
}

/// A delayed values' adjoint: the time read at, whether the history is read from the left there, one per delay,
/// and where the read time sits: `(k, c)` for `t_k + c h_k` (a stage, or a step end with c = 0), none for a fixed
/// time (an output).
type DelaySeed<const W: usize> = (f64, bool, Vec<[f64; W]>, Option<(usize, f64)>);

/// The discrete adjoint's delay part, filled by the sweep: the delayed seeds queued, and the adjoints of the steps'
/// end times (which move with the delays' stops).
struct DelayAcc<const W: usize> {
    seeds: Vec<DelaySeed<W>>,
    tau: Vec<[f64; W]>,
}

impl<const W: usize> Disc<'_, W> {
    /// The segment of time t: the changes at or before it applied (a change's time is a stop: the step from it and
    /// the outputs at it see the new value).
    fn segment(&self, t: f64) -> usize {
        self.changes.partition_point(|c| c.0 <= t)
    }
}

/// How far revolve advances from the start of `steps` steps with `snaps` states (the start's included, at least 2)
/// before storing the next: revolve's own rule (Algorithm 799, `revolve`'s `capo` update). With r the repetitions for
/// which β(s, r - 1) < steps <= β(s, r) = C(s + r, s), every split in its range reverses with the fewest
/// recomputed steps, and the rule takes the one that also keeps the later parts cheapest.
fn revolve_advance(steps: usize, snaps: usize) -> usize {
    let (steps_u, s) = (steps as u128, snaps as u128);
    let (mut reps, mut range) = (0u128, 1u128);
    while range < steps_u {
        reps += 1;
        range = range * (reps + s) / reps;
    }
    let bino1 = range * reps / (s + reps);
    let bino2 = if s > 1 { bino1 * s / (s + reps - 1) } else { 1 };
    let bino3 = if s == 1 { 0 } else if s > 2 { bino2 * (s - 1) / (s + reps - 2) } else { 1 };
    let bino4 = bino2 * (reps - 1) / s;
    let bino5 = if s < 3 { 0 } else if s > 3 { bino3 * (s - 2) / reps } else { 1 };
    let adv = if steps_u <= bino1 + bino3 {
        bino4
    } else if steps_u >= range - bino5 {
        bino1
    } else {
        steps_u - bino2 - bino3
    };
    (adv as usize).clamp(1, steps - 1)
}

/// cubic Hermite on [t0, t0 + h]
fn hermite<const W: usize>(th: f64, h: f64, y0: &[f64; W], f0: &[f64; W], y1: &[f64; W], f1: &[f64; W]) -> [f64; W] {
    let (t2, t3) = (th * th, th * th * th);
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + th;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    std::array::from_fn(|q| h00 * y0[q] + h10 * h * f0[q] + h01 * y1[q] + h11 * h * f1[q])
}

impl Compiled {
    /// Backward stops: outputs, knots, t0 (descending, from t_end).
    fn back_stops<const W: usize>(&self, r: &[[f64; W]], times: &[f64], jumps: &[f64], t0: f64, t_end: f64) -> Vec<f64> {
        let mut s: Vec<f64> = times.iter().copied().filter(|&t| t > t0 && t < t_end).collect();
        s.extend(self.knots_in(r, t0, t_end));
        s.extend(jumps.iter().copied().filter(|&t| t > t0 && t < t_end));
        s.push(t0);
        s.sort_by(|a, b| b.partial_cmp(a).unwrap());
        s.dedup();
        s
    }

    fn out_seeds_at<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        y: &[[f64; W]],
        times: &[f64],
        sel: &[u32],
        seeds: &[Vec<[f64; W]>],
        lam: &mut [[f64; W]],
        pbar: &mut [[f64; W]],
    ) {
        let ks: Vec<usize> = (0..times.len()).filter(|&k| times[k] == t).collect();
        if ks.is_empty() {
            return;
        }
        self.eval_at(w, t, y);
        for k in ks {
            self.out_adj(w, sel, &seeds[k], lam, pbar);
        }
    }

    /// Continuous adjoint with the forward solution interpolated (cubic Hermite on the stored steps), λ by an
    /// implicit DIRK (the forward method's tableau if it is implicit, else SDIRK4) with error control.
    #[allow(clippy::too_many_arguments)]
    fn interpolated<const W: usize>(
        &self,
        w: &mut Work<W>,
        tab_fwd: &Tableau,
        steps: &[(f64, f64)],
        stored: &std::collections::HashMap<usize, Vec<[f64; W]>>,
        jumps: &Jumps<W>,
        times: &[f64],
        sel: &[u32],
        seeds: &[Vec<[f64; W]>],
        o: &SimOptions,
        t_end: f64,
        g: &mut Gradient<W>,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        let tab = if tab_fwd.diag.iter().any(|&d| d > 0.0) && !tab_fwd.err.is_empty() { tab_fwd.clone() } else { Method::Sdirk4.tableau().unwrap() };
        let ns = self.n_states();
        let np = self.const_regs.len();
        let n = steps.len();
        let mut tb = self.tblocks::<W>()?;
        // per step: the rates at its ends and the state at its end (before the events there)
        type End<const W: usize> = (Vec<[f64; W]>, Vec<[f64; W]>, Vec<[f64; W]>);
        let mut fcache: std::collections::HashMap<usize, End<W>> = Default::default();
        // `seg`: the boundaries of the events around the piece being integrated (its steps and discrete values)
        let mut y_at = |c: &Compiled, w: &mut Work<W>, t: f64, seg: (usize, usize)| -> Vec<[f64; W]> {
            if n == 0 {
                return stored[&0].clone();
            }
            let k = steps.partition_point(|s| s.0 + s.1 < t).min(seg.1.saturating_sub(1)).max(seg.0).min(n - 1);
            let (tk, hk) = steps[k];
            if !fcache.contains_key(&k) {
                let y1 = jumps.at(k + 1).first().map_or_else(|| stored[&(k + 1)].clone(), |j| j.snaps[0].0.clone());
                c.set_discrete(w, jumps.d_for(k));
                let mut f0 = vec![[0.0; W]; ns];
                c.eval_at(w, tk, &stored[&k]);
                c.rates_now(w, &mut f0);
                let mut f1 = vec![[0.0; W]; ns];
                c.eval_at(w, tk + hk, &y1);
                c.rates_now(w, &mut f1);
                fcache.insert(k, (f0, f1, y1));
            }
            c.set_discrete(w, jumps.d_for(seg.0));
            let th = ((t - tk) / hk).clamp(0.0, 1.0);
            let (y0, (f0, f1, y1)) = (&stored[&k], &fcache[&k]);
            (0..ns).map(|i| hermite(th, hk, &y0[i], &f0[i], &y1[i], &f1[i])).collect()
        };
        // the events not yet passed, and the boundaries around the current piece
        let mut left = jumps.list.len();
        let mut hi = n;
        let lo = |left: usize| if left == 0 { 0 } else { jumps.idx[left - 1] };
        let jump_times: Vec<f64> = jumps.list.iter().map(|j| j.t).collect();
        let mut lam = vec![[0.0f64; W]; ns];
        let mut mu = vec![[0.0f64; W]; np + jumps.d0.len()];
        let yend = stored[&n].clone();
        self.set_discrete(w, jumps.d_for(n));
        self.out_seeds_at(w, t_end, &yend, times, sel, seeds, &mut lam, &mut mu);
        while left > 0 && jumps.list[left - 1].t >= t_end && t_end > o.t0 {
            left -= 1;
            hi = jumps.idx[left];
            self.jump_back(w, &jumps.list[left], true, &mut lam, &mut mu)?;
        }
        let mut t = t_end;
        let mut h = (t_end - o.t0).abs().max(1e-12) * 1e-3;
        let mut kst: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; ns]; tab.s];
        let mut kp: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; np + jumps.d0.len()]; tab.s];
        let mut nu = vec![[0.0f64; W]; ns];
        let mut rb = vec![[0.0f64; W]; ns];
        let ctl = crate::rk::Controller::default();
        for stop in self.back_stops(&w.r, times, &jump_times, o.t0, t_end) {
            while t > stop {
                if g.backward_steps > o.max_steps {
                    return Err(CoreError::SolveFailed { lane: None, reason: "adjoint: too many steps".into(), time: t });
                }
                let mut hh = h;
                let mut last = false;
                if t - hh <= stop {
                    hh = t - stop;
                    last = true;
                }
                // one DIRK step in reversed time: dλ/dτ = J^T λ, dμ/dτ = f_p^T λ
                for s in 0..tab.s {
                    let ts = self.switch_cap(&w.r, t, t - tab.c[s] * hh, 0);
                    let ys = y_at(self, w, ts, (lo(left), hi));
                    self.eval_at(w, ts, &ys);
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
                    for v in kp[s].iter_mut() {
                        *v = [0.0; W];
                    }
                    if tab.diag[s] == 0.0 {
                        for v in rb.iter_mut() {
                            *v = [0.0; W];
                        }
                        let mut pb = vec![[0.0; W]; mu.len()];
                        self.vjp(w, &r, &mut rb, &mut pb);
                        kst[s].copy_from_slice(&rb);
                        kp[s] = pb;
                    } else {
                        let gg = hh * tab.diag[s];
                        let mut pb = vec![[0.0; W]; mu.len()];
                        self.tsolve(w, &mut tb, gg, &r, &mut nu, &mut rb, &mut pb)?;
                        // Λ_s = ν, K_s = (Λ_s - r) / g = J^T ν
                        kst[s].copy_from_slice(&rb);
                        kp[s] = pb;
                    }
                }
                let mut lnew = lam.clone();
                for s in 0..tab.s {
                    for i in 0..ns {
                        for q in 0..W {
                            lnew[i][q] += hh * tab.b[s] * kst[s][i][q];
                        }
                    }
                }
                // error on λ, scale-free: atol relative to the largest |λ|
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
                        for c in 0..mu.len() {
                            for q in 0..W {
                                mu[c][q] += hh * tab.b[s] * kp[s][c][q];
                            }
                        }
                    }
                    lam = lnew;
                    t = if last { stop } else { t - hh };
                    g.backward_steps += 1;
                    h = if last { h.max(hh * fac) } else { hh * fac };
                } else {
                    h = hh * fac;
                    if h < 1e-14 * t.abs().max(1.0) {
                        return Err(CoreError::SolveFailed { lane: None, reason: "adjoint: step size below its minimum".into(), time: t });
                    }
                }
            }
            if stop > o.t0 {
                // at an event: the outputs show the state after it
                let here = left > 0 && jumps.list[left - 1].t == stop;
                let ys = if here { stored[&jumps.idx[left - 1]].clone() } else { y_at(self, w, stop, (lo(left), hi)) };
                self.out_seeds_at(w, stop, &ys, times, sel, seeds, &mut lam, &mut mu);
                while left > 0 && jumps.list[left - 1].t == stop {
                    left -= 1;
                    hi = jumps.idx[left];
                    self.jump_back(w, &jumps.list[left], true, &mut lam, &mut mu)?;
                }
            }
        }
        let y0 = stored[&0].clone();
        self.set_discrete(w, jumps.d_for(0));
        self.out_seeds_at(w, o.t0, &y0, times, sel, seeds, &mut lam, &mut mu);
        for j in jumps.list[..left].iter().rev() {
            self.jump_back(w, j, false, &mut lam, &mut mu)?;
        }
        for c in 0..mu.len() {
            for q in 0..W {
                g.grad[c][q] += mu[c][q];
            }
        }
        Ok(lam)
    }

    /// diffrax BacksolveAdjoint: (y, λ, μ) backward together with Tsit5 (explicit), error on y and λ.
    #[allow(clippy::too_many_arguments)]
    fn backsolve<const W: usize>(
        &self,
        w: &mut Work<W>,
        yend: &[[f64; W]],
        jumps: &Jumps<W>,
        times: &[f64],
        sel: &[u32],
        seeds: &[Vec<[f64; W]>],
        o: &SimOptions,
        t_end: f64,
        g: &mut Gradient<W>,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        let tab = Method::Tsit5.tableau().unwrap();
        let ns = self.n_states();
        let np = self.const_regs.len();
        let mut y = yend.to_vec();
        let mut lam = vec![[0.0f64; W]; ns];
        let mut mu = vec![[0.0f64; W]; np + jumps.d0.len()];
        self.set_discrete(w, jumps.d_for(usize::MAX));
        self.out_seeds_at(w, t_end, &y, times, sel, seeds, &mut lam, &mut mu);
        // the events not yet passed; across one the state is the recorded one before it
        let mut left = jumps.list.len();
        while left > 0 && jumps.list[left - 1].t >= t_end && t_end > o.t0 {
            left -= 1;
            self.jump_back(w, &jumps.list[left], true, &mut lam, &mut mu)?;
            y.copy_from_slice(&jumps.list[left].snaps[0].0);
        }
        let jump_times: Vec<f64> = jumps.list.iter().map(|j| j.t).collect();
        let mut t = t_end;
        let mut h = (t_end - o.t0).abs().max(1e-12) * 1e-4;
        let ctl = crate::rk::Controller::default();
        let mut ky = vec![vec![[0.0f64; W]; ns]; tab.s];
        let mut kl = vec![vec![[0.0f64; W]; ns]; tab.s];
        let mut kp = vec![vec![[0.0f64; W]; mu.len()]; tab.s];
        let mut f = vec![[0.0f64; W]; ns];
        for stop in self.back_stops(&w.r, times, &jump_times, o.t0, t_end) {
            while t > stop {
                if g.backward_steps > o.max_steps {
                    return Err(CoreError::SolveFailed { lane: None, reason: "backsolve: too many steps".into(), time: t });
                }
                let mut hh = h;
                let mut last = false;
                if t - hh <= stop {
                    hh = t - stop;
                    last = true;
                }
                for s in 0..tab.s {
                    let ts = self.switch_cap(&w.r, t, t - tab.c[s] * hh, 0);
                    let mut ys = y.clone();
                    let mut ls = lam.clone();
                    for l in 0..s {
                        let a = hh * tab.a[s][l];
                        if a == 0.0 {
                            continue;
                        }
                        for i in 0..ns {
                            for q in 0..W {
                                ys[i][q] += a * ky[l][i][q];
                                ls[i][q] += a * kl[l][i][q];
                            }
                        }
                    }
                    self.eval_at(w, ts, &ys);
                    self.rates_now(w, &mut f);
                    for i in 0..ns {
                        ky[s][i] = f[i].map(|x| -x);
                    }
                    let mut rb = vec![[0.0; W]; ns];
                    let mut pb = vec![[0.0; W]; mu.len()];
                    self.vjp(w, &ls, &mut rb, &mut pb);
                    kl[s] = rb;
                    kp[s] = pb;
                }
                let mut ynew = y.clone();
                let mut lnew = lam.clone();
                for s in 0..tab.s {
                    let b = hh * tab.b[s];
                    for i in 0..ns {
                        for q in 0..W {
                            ynew[i][q] += b * ky[s][i][q];
                            lnew[i][q] += b * kl[s][i][q];
                        }
                    }
                }
                let mut em = 0.0f64;
                for q in 0..W {
                    let lmax = lam.iter().chain(&lnew).map(|v| v[q].abs()).fold(0.0f64, f64::max);
                    let mut e2 = 0.0;
                    for i in 0..ns {
                        let (mut ey, mut el) = (0.0, 0.0);
                        for s in 0..tab.err.len().min(tab.s) {
                            ey += tab.err[s] * ky[s][i][q];
                            el += tab.err[s] * kl[s][i][q];
                        }
                        let scy = o.atol + o.rtol * y[i][q].abs().max(ynew[i][q].abs());
                        let scl = o.rtol * lam[i][q].abs().max(lnew[i][q].abs()) + o.atol.max(o.rtol * 1e-3 * lmax) + 1e-300;
                        e2 += (hh * ey / scy).powi(2) + (hh * el / scl).powi(2);
                    }
                    let v = if ns > 0 { (e2 / (2 * ns) as f64).sqrt() } else { 0.0 };
                    em = em.max(if v.is_nan() { f64::INFINITY } else { v });
                }
                let fac = ctl.factor(em, [1.0, 1.0], em <= 1.0, false, tab.err_order);
                if em <= 1.0 {
                    for s in 0..tab.s {
                        let b = hh * tab.b[s];
                        for c in 0..mu.len() {
                            for q in 0..W {
                                mu[c][q] += b * kp[s][c][q];
                            }
                        }
                    }
                    y = ynew;
                    lam = lnew;
                    t = if last { stop } else { t - hh };
                    g.backward_steps += 1;
                    h = if last { h.max(hh * fac) } else { hh * fac };
                } else {
                    h = hh * fac;
                    if h < 1e-14 * t.abs().max(1.0) {
                        return Err(CoreError::SolveFailed { lane: None, reason: "backsolve: step size below its minimum".into(), time: t });
                    }
                }
            }
            if stop > o.t0 {
                let yc = y.clone();
                self.out_seeds_at(w, stop, &yc, times, sel, seeds, &mut lam, &mut mu);
                while left > 0 && jumps.list[left - 1].t == stop {
                    left -= 1;
                    self.jump_back(w, &jumps.list[left], true, &mut lam, &mut mu)?;
                    y.copy_from_slice(&jumps.list[left].snaps[0].0);
                }
            }
        }
        let yc = y.clone();
        self.out_seeds_at(w, o.t0, &yc, times, sel, seeds, &mut lam, &mut mu);
        for j in jumps.list[..left].iter().rev() {
            self.jump_back(w, j, false, &mut lam, &mut mu)?;
        }
        for c in 0..mu.len() {
            for q in 0..W {
                g.grad[c][q] += mu[c][q];
            }
        }
        Ok(lam)
    }
}

#[cfg(test)]
mod revolve_tests {
    use super::revolve_advance;

    /// Recomputed steps of the schedule against the optimum of every split (dynamic programming), up to 80 steps and
    /// 6 states besides the start.
    #[test]
    fn revolve_split_is_optimal() {
        const L: usize = 80;
        const C: usize = 6;
        let mut opt = vec![vec![0usize; C + 1]; L + 1];
        let mut ours = vec![vec![0usize; C + 1]; L + 1];
        for len in 1..=L {
            opt[len][0] = len * (len - 1) / 2;
            ours[len][0] = opt[len][0];
        }
        for c in 1..=C {
            for len in 2..=L {
                opt[len][c] = (1..len).map(|m| m + opt[len - m][c - 1] + opt[m][c]).min().unwrap();
                let m = revolve_advance(len, c + 1);
                ours[len][c] = m + ours[len - m][c - 1] + ours[m][c];
                assert_eq!(ours[len][c], opt[len][c], "{len} steps, {c} states");
            }
        }
    }
}
