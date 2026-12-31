//! Compilation of a model and its integration: blocks in topological order, an L-stable SDIRK method with error
//! control over the worst lane, stops at outputs, breakpoints and event times.
//!
//! The method is the 5-stage, order-4 SDIRK (γ = 1/4,
//! L-stable, stiffly accurate, embedded order 3), the one #110's prototype used. A stage `Y = r + g f(t_s, Y)`
//! (g = hγ) is solved block by block: each block is the set of states of one strongly connected component, with the
//! states of earlier blocks already known. Newton with the exact block Jacobian `M = I - g J`; a block that is
//! linear in its own states converges in exactly one iteration, which is the direct solve.
//!
//! Layout: `compile` (a model to blocks and tapes), `work` (the work buffers and the block solves), `sdirk` (the
//! default SDIRK4 step), `run` (the simulation loop: stops, events, timed changes, outputs), `eval` (the model at one point: rates,
//! values, state Jacobian, initial and rest state).

use pkt_model::error::CoreError;
use pkt_model::expr::{Expr, Op};
use pkt_kernels::lanes;
use pkt_model::model::Model;
use crate::structure::sccs;
use pkt_kernels::tape::{degrees, Builder, Ins, Regs, Tape};
use std::collections::{HashMap, HashSet};

mod compile;
mod dae;
mod delay;
pub(crate) use delay::Segment;
mod eval;
mod perlane;
pub(crate) mod splu;
pub use splu::batched_sparse_lu;
mod run;
mod sdirk;
mod stevent;
mod switches;
pub(crate) use stevent::EventRun;
pub(crate) use stevent::EVENT_TOL;
mod work;

pub(crate) use work::{splat, Work, WorkPool};
pub use work::poison_work;
use sdirk::NS;

/// Options of a run: tolerances, step limits, method and what to record. Times are in the model's time unit.
#[derive(Debug, Clone, PartialEq)]
pub struct SimOptions {
    /// relative error tolerance, the same for every state; must be > 0 (default 1e-8)
    pub rtol: f64,
    /// absolute error tolerance, the same for every state; must be >= 0 (default 1e-10)
    pub atol: f64,
    /// First step; None: chosen from the rates at the start.
    pub h0: Option<f64>,
    /// a run fails once its step attempts (accepted and rejected) exceed this (default 2 000 000)
    pub max_steps: usize,
    /// Newton iterations on one set of factors before new factors or a failed step (default 12; the SDIRK and
    /// ESDIRK stages, also LSODA's stiff corrector; Radau5 and BDF use their own limits)
    pub newton_max: usize,
    /// Newton converged when the scaled correction is below this (in units of the error tolerance); the RK
    /// methods floor it at 10 eps / rtol (`rk::newton_tol`).
    pub newton_tol: f64,
    /// start time of the run (default 0)
    pub t0: f64,
    /// Record the accepted steps (for a replay on the same discretisation).
    pub record_steps: bool,
    /// Record states (for the adjoints); 0: none. Runge-Kutta methods: at the start of every `record_states`-th
    /// accepted step and at the end. Radau5, BDF and LSODA: after every accepted step, whatever the value.
    pub record_states: usize,
    /// Record the stage values of every accepted step (RK methods), or the run's operations on its history (BDF):
    /// the forward sensitivities read them instead of recomputing the steps.
    pub record_stages: bool,
    /// Simultaneous events whose order SBML leaves open (no priority, or equal priorities) run in a pseudo-random
    /// order from this seed, reproducible bit for bit. Default (None): events without a priority in declaration
    /// order, equal priorities drawn from seed 0.
    pub event_seed: Option<u64>,
    /// Runge-Kutta methods and BDF: once the recorded states and stages (BDF: states and operations' states)
    /// exceed this many numbers, recording stops, what was recorded is dropped and the result is marked
    /// `record_truncated`; 0: no limit
    pub record_limit: usize,
    /// integration method (default [`crate::rk::Method::Sdirk4`]; the fits' default is KenCarp5. Owner decision 54
    /// kept SDIRK4 for simulations in 0.1.0: KenCarp5 at the default tolerances fails gate G1, its per-step errors adding
    /// up past the bound on small states, while SDIRK4's cautious error estimate takes ~12x more steps and passes)
    pub method: crate::rk::Method,
    /// step-size control. The Runge-Kutta methods use all of it; Radau5, BDF and LSODA take only `dtmax` (no step
    /// larger than it) and refuse any other non-default setting
    pub controller: crate::rk::Controller,
    /// use the pre-generalisation SDIRK4 step (kept for the bit-identity test only; it has no Newton floor, so it is
    /// bit-identical to `Method::Sdirk4` only while the floor is inactive, rtol >= 10 eps / newton_tol)
    #[doc(hidden)]
    pub legacy_sdirk4: bool,
    /// Start from a pre-equilibrated state (PEtab's `preequilibrationConditionId`); see [`PreEquilibration`].
    pub preequilibration: Option<PreEquilibration>,
    /// Step control of a batch of independent sets (W > 1, no step recording): one step size for all lanes (default;
    /// the batch's worst lane) or each lane its own (an option; every lane is bit for bit its set alone). One-lane
    /// runs and recorded runs are the same either way.
    pub step_control: StepControl,
    /// How a steady-state start whose initial assignments set constants is settled (default: the fixed point
    /// iteration; see [`crate::steady::RestSettle`]).
    pub rest_settle: crate::steady::RestSettle,
    /// What the start states `y0` of a simulation are ([`Compiled::simulate_changes_from`]); ignored without `y0`.
    pub y0_mode: Y0Mode,
    /// How a Runge-Kutta method reaches the output times (default [`OutputMode::Stop`]); see [`OutputMode`].
    pub outputs: OutputMode,
    /// When the implicit Runge-Kutta stages make new block factors and Jacobians (default: the core's rule, which
    /// keeps the bits); see [`FactorReuse`].
    pub reuse: FactorReuse,
    /// The precision of the dense block factors of the implicit Runge-Kutta methods' Newton iterations (SOLVER_GAPS
    /// G-18, opt-in; default [`FactorPrecision::Double`]); see [`FactorPrecision`].
    pub factor_precision: FactorPrecision,
    /// State events with a Runge-Kutta method (SOLVER_GAPS G-12, opt-in; default false): a trigger that is one
    /// comparison whose margin is affine in the states and time is a cubic along each step's cubic Hermite
    /// interpolant; its critical points in the step are added to the samples, so between two samples it is
    /// monotone and no two switches of it are missed (guaranteed with respect to the interpolant, up to rounding).
    /// Other triggers keep the four samples. More samples change the bits of a run with such triggers.
    pub event_isolation: bool,
    /// Error control of `delay()`'s history (opt-in; default false). A step's cubic Hermite interpolant, which a
    /// delay reads later, is checked against a half step taken from the step's start: the step is accepted only
    /// if, besides its own error test, `|y(t + h/2) - cubic(1/2)| <= atol + rtol max(|y0|, |y1|)` in every state;
    /// else it is shrunk by the cubic's order. Without it the history error is not measured: with steps capped at
    /// the delay, a method that integrates the interpolated past exactly sees no error, and a run's error can stay
    /// far above `rtol` whatever `rtol` is (an invented `dX/dt = -k X(t - tau)` off by 1e-6 at `t = 5.7 tau`). One
    /// more half step per accepted step; Runge-Kutta methods, models with `delay()`. Changes the bits of such runs.
    pub delay_history_control: bool,
    /// Pre-equilibration (SOLVER_GAPS G-09, opt-in; default false): the stability check of the rest state sets
    /// aside the neutral states of every block, not only of one-state blocks: states whose rates are identically
    /// zero on the trajectory (e.g. a phosphorylated form whose kinase and phosphatase rates are fixed at 0) keep
    /// their start values, and the Jacobian is block triangular with them, so their exact zero eigenvalues are not
    /// judged; the rest is judged on the other states, conservation-reduced. Changes which lanes are accepted, never
    /// a state value.
    pub neutral_sets: bool,
}

/// The precision of the block factors `I - g J_bb` of the Newton iterations of the implicit Runge-Kutta methods
/// (ESDIRK, SDIRK).
///
/// `Single` forms and applies the dense factors in `f32` (partial pivoting, the same operations as the `f64` ones;
/// IEEE single precision without fused operations, so the bits are the same on every target): mixed precision, the
/// Newton residuals, the iterates and the error control stay in `f64`, so the solution meets the same tolerances
/// and the factors' rounding only slows Newton's contraction (a simplified Newton iteration with an approximate
/// matrix). The run's bits differ from `Double`'s. The storage stays `f64` on the CPU path: no speed is claimed (no
/// measurement); it is the numerical basis of a single-precision SIMD or GPU path. Sparse blocks keep `f64`.
/// Refused with the Rosenbrock methods (their factors are the step's linear solve), with explicit methods and BDF or
/// LSODA (no such factors), and with forward sensitivities and adjoints (their tangent solves need the exact factors).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FactorPrecision {
    /// `f64` factors (the default)
    #[default]
    Double,
    /// `f32` factors, `f64` Newton (mixed precision)
    Single,
}

/// When the implicit Runge-Kutta stages (SDIRK, ESDIRK) make new factors of `I - g J` and new Jacobians
/// ([`SimOptions::reuse`]). The default is the core's rule: factors are kept while `g` stays within `gamma_tol`
/// of the value they were made at and for fewer than `max_age` steps, and every new factorisation evaluates the
/// Jacobian. [`FactorReuse::cvode`] is CVODE's published rule (CVODE documentation, "Mathematical
/// Considerations": matrix update after 20 steps or a change of γ by more than 30 %, Jacobian after 50 steps or a
/// convergence failure): the same matrix rule with Jacobians reused across factorisations for up to
/// `jac_max_age` steps. A Newton failure and a stop that changes the model (timed changes, events, switches)
/// always evaluate a fresh Jacobian. Ignored by Radau5, BDF, LSODA and the Rosenbrock methods (their own rules);
/// refused with per-lane step control unless default. Opt-in (SOLVER_GAPS G-13).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactorReuse {
    /// new factors when |g / g_factored - 1| exceeds this (default 0.3)
    pub gamma_tol: f64,
    /// new factors after this many steps on one set (default 20)
    pub max_age: usize,
    /// a new factorisation reuses the block's last Jacobian while it is younger than this many steps; 0: a fresh
    /// Jacobian with every factorisation (default)
    pub jac_max_age: usize,
}

impl Default for FactorReuse {
    fn default() -> Self {
        FactorReuse { gamma_tol: 0.3, max_age: 20, jac_max_age: 0 }
    }
}

impl FactorReuse {
    /// CVODE's rule: factors after 20 steps or |γ/γ̄ - 1| > 0.3, Jacobians after 50 steps.
    pub fn cvode() -> FactorReuse {
        FactorReuse { gamma_tol: 0.3, max_age: 20, jac_max_age: 50 }
    }
}

/// How a Runge-Kutta method (SDIRK4, KenCarp5, ...) reaches the output times; see [`SimOptions::outputs`]. Radau5,
/// BDF and LSODA always step past the output times and take them from their interpolants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputMode {
    /// Every output time is a stop: the steps end on it (default; the step sequence depends on the output times).
    #[default]
    Stop,
    /// The steps do not depend on the output times (only on knots, events, timed changes and the end): an output
    /// inside a step comes from a separate step of the same method from that step's start, with fresh factors, that
    /// changes nothing of the run. A time shared by two runs over different output times then gets the same bits in
    /// both. Each output inside a step costs one step with a Jacobian and factorisation. Not with state events,
    /// delays, the legacy SDIRK4, or recorded steps, states or stages (the sensitivities and adjoints read outputs at
    /// step ends). With per-lane step control every lane of a batch runs alone.
    Step,
    /// As [`OutputMode::Step`], the steps do not depend on the output times, but an output inside a step comes from
    /// the step's continuous extension instead of a side step: the published dense output of the KenCarp pairs
    /// (third order for KenCarp5, as diffrax's), otherwise the cubic Hermite interpolant of the step's end values
    /// and derivatives. No extra Newton solves; at most two right-hand-side evaluations per step with an output in
    /// it. The interpolant's error is not controlled (it is of the extension's order, not the method's). The same
    /// exclusions as [`OutputMode::Step`]. Opt-in (SOLVER_GAPS G-03).
    Dense,
}

/// How the lanes of a batch share step control; see [`SimOptions::step_control`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StepControl {
    /// Each lane has its own time, step size, error test, step history, stops, Newton convergence and factors.
    PerLane,
    /// One step size for the batch, chosen by its worst lane: a set's error depends on its companions (the default,
    /// owner decision 2026-12-28).
    #[default]
    Shared,
}

impl StepControl {
    /// Every value, in the order of [`StepControl::name`].
    pub const ALL: [StepControl; 2] = [StepControl::PerLane, StepControl::Shared];

    /// The value's name: `per_lane` or `shared`.
    pub fn name(self) -> &'static str {
        match self {
            StepControl::PerLane => "per_lane",
            StepControl::Shared => "shared",
        }
    }

    /// The value of a name given by [`StepControl::name`].
    pub fn from_name(name: &str) -> Option<StepControl> {
        StepControl::ALL.into_iter().find(|s| s.name() == name)
    }
}

/// Pre-equilibration: the run starts at the rest state of the model with `constants` overridden (constant index,
/// value; the same in every lane), its initial assignments evaluated under the overrides, the rest state computed
/// at `t0` with time held there and accepted at `tol` as the model's steady-state start is ([`crate::steady`]:
/// max |dy/dt| <= tol, states >= -tol, a stable Jacobian; states clamped at 0). Then the overridden constants take
/// the run's values and the states keep the rest state. Not with a model that has its own `steady_state` start.
/// Forward sensitivities take it (the rest state's tangents by the implicit function theorem, under the
/// overrides); forward sensitivities of an overridden constant are refused, adjoints give its run-phase derivative.
#[derive(Debug, Clone, PartialEq)]
pub struct PreEquilibration {
    /// `(index into const_ids, value)` of every overridden constant
    pub constants: Vec<(usize, f64)>,
    /// residual tolerance of the rest state; must be > 0
    pub tol: f64,
}

impl Default for SimOptions {
    fn default() -> Self {
        SimOptions {
            rtol: 1e-8,
            atol: 1e-10,
            h0: None,
            max_steps: 2_000_000,
            newton_max: 12,
            newton_tol: 1e-3,
            t0: 0.0,
            record_steps: false,
            record_states: 0,
            record_stages: false,
            event_seed: None,
            record_limit: 0,
            method: crate::rk::Method::Sdirk4,
            controller: crate::rk::Controller::default(),
            legacy_sdirk4: false,
            preequilibration: None,
            step_control: StepControl::Shared,
            rest_settle: crate::steady::RestSettle::Newton,
            y0_mode: Y0Mode::State,
            outputs: OutputMode::Stop,
            reuse: FactorReuse::default(),
            factor_precision: FactorPrecision::Double,
            event_isolation: false,
            delay_history_control: false,
            neutral_sets: false,
        }
    }
}

/// What a caller's start states `y0` are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Y0Mode {
    /// The states at `t0`: they replace the initial values and the initial assignments of states; the other initial
    /// assignments are evaluated again from them.
    #[default]
    State,
    /// The initial values: `y0` stands where the model's initial values stand, and every initial assignment is then
    /// evaluated as at the model's own start (in dependency order, together with the assignment rules they read),
    /// at the call's constants. A state with its own initial assignment (a species, or a rate-rule variable) takes
    /// the assignment's value, its entry of `y0` unused. A steady-state start of the model is not run.
    Initial,
}

impl Y0Mode {
    pub fn name(self) -> &'static str {
        match self {
            Y0Mode::State => "state",
            Y0Mode::Initial => "initial",
        }
    }

    pub fn from_name(name: &str) -> Option<Y0Mode> {
        [Y0Mode::State, Y0Mode::Initial].into_iter().find(|m| m.name() == name)
    }
}

/// One block of a compiled model: the states of a strongly connected component of the dependency graph, solved
/// together in implicit stages.
#[derive(Debug, Clone)]
pub struct Block {
    /// state indices (into `state_ids`) of the block
    pub states: Vec<usize>,
    /// every rate of the block is at most linear in the block's own states
    pub linear: bool,
    /// the block Jacobian depends on constants only (not on time, states or assignments)
    pub jac_const: bool,
    pub(crate) sreg: Vec<u32>,
    pub(crate) freg: Vec<u32>,
    /// structurally non-zero Jacobian entries (row, column) within the block, and their registers
    pub(crate) jent: Vec<(u32, u32)>,
    pub(crate) jreg: Vec<u32>,
    pub(crate) inner_jac: Tape,
    pub(crate) inner_val: Tape,
    pub(crate) post: Tape,
    pub(crate) sparse: Option<SparseBlock>,
    /// orthonormal basis (n x r, column-major) of the range of the block's stoichiometry: the subspace the
    /// block's states can move in (r < n: the block has n - r conservation laws)
    pub(crate) range_basis: Vec<f64>,
    pub(crate) range_rank: usize,
    /// orthonormal basis (n x (n - r), column-major) of the orthogonal complement of the range: the block's
    /// conservation laws (W^T y is constant along the block's own dynamics); empty when r = n
    pub(crate) null_basis: Vec<f64>,
    /// a sparse block with conservation laws: the pattern of the rest search's bordered matrix (see `steady.rs`)
    pub(crate) bordered: Option<SparseBlock>,
    /// reverse mode: λ (in the adjoint registers of the block's rates) through the rates to everything they read
    /// except the block's own states (whose part is the block Jacobian, J_bb^T λ)
    pub(crate) val_adj: Tape,
    /// reverse mode: the adjoints of the assignments homed in the block to everything they read
    pub(crate) post_adj: Tape,
    /// forward mode: the rates' tangents from the tangents of everything they read except the block's own states
    pub(crate) val_jvp: Tape,
    /// forward mode: the tangents of the assignments homed in the block
    pub(crate) post_jvp: Tape,
}

/// Blocks above this size are factored with a sparse LU: where faer's analysis picks its simplicial factorisation,
/// the lane-batched one ([`splu`]: one recorded factorisation replayed across lanes and steps, faer's bits), else
/// faer's supernodal one lane at a time (steady-state solves always use faer's). Smaller blocks use the dense
/// lane-wise LU.
pub const DENSE_MAX: usize = 16;

/// Symbolic structure of a block's matrix for sparse LU (blocks above [`DENSE_MAX`] states), shared by all lanes.
#[derive(Debug, Clone)]
pub struct SparseBlock {
    pub(crate) pattern: faer::sparse::SymbolicSparseColMat<usize>,
    pub(crate) symbolic: faer::sparse::linalg::solvers::SymbolicLu<usize>,
    pub(crate) diag_slot: Vec<usize>,
    pub(crate) ent_slot: Vec<usize>,
    /// faer's simplicial structure of the pattern ([`splu`]: the integration's factors and solves); None when faer
    /// picks the supernodal factorisation (then `symbolic` with faer's `solvers::Lu`)
    pub(crate) simplicial: Option<splu::SpSym>,
}

impl SparseBlock {
    pub(crate) fn new(n: usize, jent: &[(u32, u32)]) -> Result<SparseBlock, CoreError> {
        // pattern: the Jacobian entries and the diagonal, column-major with sorted rows
        let mut cols: Vec<Vec<usize>> = vec![vec![]; n];
        for &(i, j) in jent {
            cols[j as usize].push(i as usize);
        }
        for (j, c) in cols.iter_mut().enumerate() {
            c.push(j);
            c.sort_unstable();
            c.dedup();
        }
        let mut col_ptr = vec![0usize];
        let mut row_idx = vec![];
        for c in &cols {
            row_idx.extend_from_slice(c);
            col_ptr.push(row_idx.len());
        }
        let slot = |i: usize, j: usize| -> usize { col_ptr[j] + cols[j].binary_search(&i).unwrap() };
        let diag_slot = (0..n).map(|i| slot(i, i)).collect();
        let ent_slot = jent.iter().map(|&(i, j)| slot(i as usize, j as usize)).collect();
        let pattern = faer::sparse::SymbolicSparseColMat::new_checked(n, n, col_ptr, None, row_idx);
        let symbolic = faer::sparse::linalg::solvers::SymbolicLu::try_new(pattern.as_ref())
            .map_err(|e| CoreError::Invalid(format!("sparse LU analysis: {e:?}")))?;
        let simplicial = splu::SpSym::new(pattern.as_ref());
        Ok(SparseBlock { pattern, symbolic, diag_slot, ent_slot, simplicial })
    }

    /// The bordered matrix `[A W; W^T 0]` of a block with `m` conservation laws (`A` with the pattern of `jent` and
    /// the diagonal, `W` dense n x m): size n + m; `ent_slot` holds the slots of `jent`, then of W's entries
    /// (column n + k, rows 0..n, k = 0..m), then of W^T's (row n + k, columns 0..n); `diag_slot` covers every
    /// diagonal, the border's (structurally zero) included.
    pub(crate) fn bordered(n: usize, m: usize, jent: &[(u32, u32)]) -> Result<SparseBlock, CoreError> {
        let mut ent: Vec<(u32, u32)> = jent.to_vec();
        for k in 0..m {
            for i in 0..n {
                ent.push((i as u32, (n + k) as u32));
            }
        }
        for k in 0..m {
            for i in 0..n {
                ent.push(((n + k) as u32, i as u32));
            }
        }
        SparseBlock::new(n + m, &ent)
    }
}

impl Block {
    /// Rank of the block's stoichiometry: the dimension of the subspace its states can move in.
    pub fn range_rank(&self) -> usize {
        self.range_rank
    }
    /// Number of instructions of the tape that evaluates the block's rates and Jacobian.
    pub fn jac_len(&self) -> usize {
        self.inner_jac.len()
    }
    /// Number of instructions of the tape that evaluates the block's rates.
    pub fn val_len(&self) -> usize {
        self.inner_val.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum TriggerKind {
    /// becomes true when time reaches T (time >= T, time > T)
    Rising,
    /// true until T (time < T, time <= T): never becomes true again after the start
    Falling,
    /// any other trigger (a function of the states, of what events assign, or a general function of time): located
    /// during the run (`stevent`)
    State,
}

/// The trigger of a state event, and the event's SBML attributes that only matter for these.
#[derive(Debug, Clone, Default)]
pub(crate) struct StateTrigger {
    /// writes the trigger's value (nonzero: true) to `reg`; with `margin`, also a signed distance to the switch
    /// (positive on the true side) to `margin_reg`
    pub(crate) tape: Tape,
    pub(crate) reg: u32,
    /// Some when the trigger is one relational comparison
    pub(crate) margin_reg: Option<u32>,
    /// the margin is affine in the states and time (constants and discrete variables as coefficients): along a
    /// cubic Hermite step it is a cubic ([`SimOptions::event_isolation`])
    pub(crate) margin_affine: bool,
    pub(crate) persistent: bool,
    pub(crate) use_values_at_trigger: bool,
    /// the trigger's `eq` and `neq` comparisons
    pub(crate) equalities: Vec<Equality>,
}

/// An `eq` or `neq` comparison of a state trigger: `tape` also writes `lhs - rhs` to `margin`, whose change of sign
/// is located (`stevent`). While `forced` is nonzero the comparison is taken at its instant: `eq` true, `neq` false.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Equality {
    pub(crate) margin: u32,
    pub(crate) forced: u32,
    pub(crate) neq: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct TimeEvent {
    pub(crate) id: String,
    pub(crate) kind: TriggerKind,
    pub(crate) time_tape: Tape,
    pub(crate) time_reg: u32,
    pub(crate) initial_value: bool,
    pub(crate) value_tape: Tape,
    /// (target register, value register)
    pub(crate) assign: Vec<(u32, u32)>,
    /// forward mode: the values' tangents (into `tan_of[value register]`)
    pub(crate) value_jvp: Tape,
    /// the constants the event time reads (its trigger's conditions included): computed once per run, so a timed
    /// change of one of them is refused
    pub(crate) consts: Vec<usize>,
    /// of a `TriggerKind::State` event (else unused)
    pub(crate) state: StateTrigger,
    /// reverse mode of `value_tape` through every assignment (the seeds in `adj_value_seeds`, one per assignment)
    /// into the registers of `Compiled::event_adj`
    pub(crate) adj_value: Tape,
    pub(crate) adj_value_seeds: Vec<u32>,
    /// reverse mode of the trigger (a time event: of `time_tape`'s event time; a state event: of the margin) from
    /// the seed `adj_trig_seed`
    pub(crate) adj_trig: Tape,
    pub(crate) adj_trig_seed: u32,
    /// the trigger or a value reads a delayed value (through the assignments): the adjoint refuses it
    pub(crate) reads_delay: bool,
    /// writes the delay to the register (`delay`), and the priority (`priority`)
    pub(crate) delay: Option<(Tape, u32)>,
    pub(crate) priority: Option<(Tape, u32)>,
}

/// The events that ran at one instant, as a recorded run (`record_states`) keeps them for the adjoint.
#[derive(Debug, Clone)]
pub(crate) struct Jump<const W: usize> {
    pub(crate) t: f64,
    /// the states and discrete variables before each execution, and after the last (`ops.len() + 1` entries)
    pub(crate) snaps: Vec<(Vec<[f64; W]>, Vec<[f64; W]>)>,
    pub(crate) ops: Vec<JumpOp<W>>,
    /// the events whose trigger's switch sets the instant (not those made true by another event's assignments),
    /// per lane
    pub(crate) roots: Vec<(usize, [bool; W])>,
}

/// One execution of an event: in the lanes of `mask`, the targets of `event` take its values at snapshot `src`.
#[derive(Debug, Clone)]
pub(crate) struct JumpOp<const W: usize> {
    pub(crate) event: usize,
    pub(crate) src: [usize; W],
    pub(crate) mask: [bool; W],
}

/// No tangent register (in `Compiled::tan`).
pub(crate) const NO_TAN: u32 = u32::MAX;

/// The lane colourings ([`Compiled::direction_colours`] with lanes shared, keyed by `which`) and, per constant of a
/// shared lane, the outputs it does not own (keyed by `which`, the colouring and the selections) that this model
/// computed, the
/// last few of each: a fit asks for the same ones at every Jacobian. Values of pure functions of the model and the
/// key, so a cached one is the one computed afresh. A clone of the model starts with none.
#[derive(Debug, Default)]
pub(crate) struct LanePlans {
    colours: std::sync::Mutex<Vec<(Vec<usize>, Colours)>>,
    not_own: std::sync::Mutex<Vec<(NotOwnKey, NotOwn)>>,
}

/// the colour of each entry of `which` (keyed by `which`)
type Colours = std::sync::Arc<Vec<usize>>;

/// `which`, the colouring and the selections
type NotOwnKey = (Vec<usize>, Vec<usize>, Vec<u32>);
/// per constant of a shared lane (index into `which`): for each selection, whether it is not the constant's
pub(crate) type NotOwn = std::sync::Arc<Vec<(usize, Vec<bool>)>>;

impl Clone for LanePlans {
    fn clone(&self) -> Self {
        LanePlans::default()
    }
}

/// How many keys of each kind are kept (the oldest goes first).
const LANE_PLANS_KEPT: usize = 8;

impl LanePlans {
    pub(crate) fn colours(&self, which: &[usize], compute: impl FnOnce() -> Vec<usize>) -> Vec<usize> {
        let mut c = self.colours.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) = c.iter().find(|(k, _)| k.as_slice() == which) {
            return v.as_ref().clone();
        }
        let v = compute();
        if c.len() == LANE_PLANS_KEPT {
            c.remove(0);
        }
        c.push((which.to_vec(), std::sync::Arc::new(v.clone())));
        v
    }

    pub(crate) fn not_own(
        &self,
        which: &[usize],
        colour: &[usize],
        selections: &[u32],
        compute: impl FnOnce() -> Vec<(usize, Vec<bool>)>,
    ) -> NotOwn {
        let mut c = self.not_own.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, v)) =
            c.iter().find(|((w, col, sel), _)| w.as_slice() == which && col.as_slice() == colour && sel.as_slice() == selections)
        {
            return v.clone();
        }
        let v = std::sync::Arc::new(compute());
        if c.len() == LANE_PLANS_KEPT {
            c.remove(0);
        }
        c.push(((which.to_vec(), colour.to_vec(), selections.to_vec()), v.clone()));
        v
    }
}

/// The instructions of a one-lane evaluation ([`Compiled::eval_instructions`]).
#[derive(Debug, Clone)]
pub struct EvalInstructions<'a> {
    /// the initial values and initial assignments (they write states, constants and discrete variables)
    pub init: &'a [Ins],
    /// the constant assignments
    pub consts: &'a [Ins],
    /// the time-varying assignments, then every block's rates and post assignments in block order
    pub eval: &'a [Ins],
    /// per state (state order), the register of its rate
    pub rate_regs: Vec<u32>,
    /// the discrete variables' registers and model values, in `discrete_ids` order
    pub discrete_regs: &'a [u32],
    pub discrete_default: &'a [f64],
}

/// A compiled model: registers, instruction tapes and blocks in topological order.
#[derive(Debug, Clone)]
pub struct Compiled {
    /// whether a rule or rate has an operator that can jump (`floor`, `ceil`, `piecewise`): see [`Compiled::hmin`]
    pub(crate) rate_jumps: bool,
    /// per state: determined by an algebraic rule (`dae`); its rate register holds the rule's residual
    pub(crate) algebraic: Vec<bool>,
    /// unique per compilation (a clone keeps it): which model a recorded forward run (`sens::Forward1`) was made by
    pub(crate) id: u64,
    /// the structural supports of the constants' sensitivity directions (`sens::direction_supports`), on first use
    pub(crate) supports: std::sync::OnceLock<Vec<Option<Vec<u32>>>>,
    /// the lane colourings and output masks of the Jacobians asked for (`sens`), pure functions of the model
    pub(crate) lane_plans: LanePlans,
    /// work buffers of finished runs, taken again by the next ([`Compiled::take_work`]); a clone starts empty
    pub(crate) pool: WorkPool,
    /// the register file layout: named symbols and literals
    pub regs: Regs,
    /// constant (parameter) ids in model order; the index used for constant values and overrides
    pub const_ids: Vec<String>,
    /// register of each constant, in `const_ids` order
    pub const_regs: Vec<u32>,
    /// the model's value of each constant; NaN where only an initial assignment gives it
    pub const_default: Vec<f64>,
    /// ids of the discrete variables (changed by events), in model order
    pub discrete_ids: Vec<String>,
    pub(crate) discrete_regs: Vec<u32>,
    pub(crate) discrete_default: Vec<f64>,
    /// state ids in model order; the state index used throughout
    pub state_ids: Vec<String>,
    /// register of each state, in `state_ids` order
    pub state_regs: Vec<u32>,
    state_default: Vec<f64>,
    /// ids of the assignment rules' targets, in model order
    pub assign_ids: Vec<String>,
    /// register of each assignment target, in `assign_ids` order
    pub assign_regs: Vec<u32>,
    init_tape: Tape,
    /// constants set by an initial assignment (they overwrite a given value at the start) and the constants their
    /// values read, the target included; see [`Compiled::initial_assignment_constants`]
    pub(crate) ia_const_deps: Vec<(usize, Vec<usize>)>,
    /// constant assignments (run at the start and at every refresh)
    pub(crate) const_tape: Tape,
    pub(crate) time_tape: Tape,
    pub(crate) all_tape: Tape,
    /// `time_tape`, then every block's `inner_val` and `post` in block order: the same instructions in the same
    /// order as running them one by one (`Compiled::eval_at`), one call
    pub(crate) eval_tape: Tape,
    /// reaction ids (model order) and their rate registers: outputs only (`reg_of(id)`), see `flux_tape`
    pub reaction_ids: Vec<String>,
    /// register of each reaction's rate, in `reaction_ids` order (consecutive registers)
    pub flux_regs: Vec<u32>,
    /// the reaction rates from the states, assignments and constants in the registers (run on request only)
    pub(crate) flux_tape: Tape,
    /// per reaction (model order): its (state index, stoichiometric coefficient) pairs (the Patankar methods)
    pub(crate) stoich: Vec<Vec<(usize, f64)>>,
    /// whether a state has a rate rule (its rate is no sum of reactions)
    pub(crate) has_rate_rules: bool,
    /// start from the rest state (model "steady_state")
    pub steady: Option<pkt_model::model::SteadyStateSpec>,
    /// adjoint register of a state, assignment, constant or rate register
    pub(crate) adj_of: HashMap<u32, u32>,
    /// every adjoint register (zeroed before a sweep)
    pub(crate) adj_regs: Vec<u32>,
    /// reverse mode of the time tape (drive assignments -> constants) and of the initial values (-> constants)
    pub(crate) time_adj: Tape,
    pub(crate) init_adj: Tape,
    /// tangent register of a state, assignment, constant or rate register (forward sensitivities)
    /// the tangent register of each register, as a table over all registers (`NO_TAN` where a register has no tangent)
    pub(crate) tan: Vec<u32>,
    pub(crate) tan_regs: Vec<u32>,
    pub(crate) time_jvp: Tape,
    /// `time_jvp` in two parts: the constant assignments' tangents (`const_jvp`, into `const_tan_regs`) and the
    /// time-varying assignments' with those as inputs (`time_var_jvp`)
    pub(crate) const_jvp: Tape,
    pub(crate) time_var_jvp: Tape,
    pub(crate) const_tan_regs: Vec<u32>,
    /// the tangent registers a stage of the forward sensitivities reads before writing them, apart from
    /// `stage_const_tan` (zeroed per stage)
    pub(crate) stage_tan_zero: Vec<u32>,
    /// the constant assignments' tangent registers a stage reads before writing them (of `const_tan_regs`), restored
    /// per stage from the per-direction cache
    pub(crate) stage_const_tan: Vec<u32>,
    /// the primal registers the tangent tapes read (copied from the one-lane run in the broadcast sensitivities),
    /// computed once at compile time
    pub(crate) tangent_reads: Vec<u32>,
    /// the part of `tangent_reads` a stage can change (`sens::tangent_reads_stage`), refreshed per stage
    pub(crate) tangent_reads_stage: Vec<u32>,
    /// the registers the step loop can change that the stage's tangent sequence writes before reading them or does
    /// not read (not copied per stage; `sens::tangent_reads_stage`), sorted
    pub(crate) stage_tan_not_copied: Vec<u32>,
    pub(crate) init_jvp: Tape,
    /// the registers of the constants an initial assignment sets (in the start's order); their tangents follow the
    /// discrete variables' in the forward sensitivities
    pub(crate) ia_const_regs: Vec<u32>,
    /// the registers of every target of an initial assignment that is not a state (constants and discrete
    /// variables, the start's order): what the rest iteration evaluates again (`rest_ia_tape`, `rest_ia_jvp`)
    pub(crate) ia_target_regs: Vec<u32>,
    /// those initial assignments (and the rules they read) evaluated again from the current states, and its tangent
    /// tape (the targets' tangents from the states' tangents): the rest iteration of a steady-state start
    pub(crate) rest_ia_tape: Tape,
    pub(crate) rest_ia_jvp: Tape,
    /// the blocks, each after the blocks it depends on
    pub blocks: Vec<Block>,
    pub(crate) events: Vec<TimeEvent>,
    /// (input register, its adjoint register) of the events' reverse tapes: time, states, constants, discrete
    /// variables (empty without events)
    pub(crate) event_adj: Vec<(u32, u32)>,
    /// the `delay()` calls of the model, and the registers events set (held in their history)
    pub(crate) delays: Vec<delay::DelaySpec>,
    pub(crate) held_regs: Vec<u32>,
    /// model times the integration stops at exactly (sorted, no duplicates)
    pub breakpoints: Vec<f64>,
    /// registers of the switch times that are expressions of constants ([`switches`]): more stops, per run and lane
    pub(crate) switch_regs: Vec<u32>,
    pub(crate) max_block: usize,
    /// a rate or assignment between stops reads time ([`Compiled::reads_time`]): a Rosenbrock step needs f_t
    pub(crate) time_in_rates: bool,
    /// per state: the index (into `blocks`) of the block that holds it
    pub block_of_state: Vec<usize>,
    /// per constant: the indices of the blocks whose rates read it, directly or through assignments
    pub const_reads_blocks: Vec<Vec<usize>>,
    /// per constant: read by an initial assignment (directly or through assignments) or directly by an event
    pub const_reads_init: Vec<bool>,
    /// what compiling the one-lane tapes to native code did (`jit_compile`); None: not attempted (the JIT is not
    /// built in, or was off when the model was compiled)
    pub(crate) jit: Option<Result<pkt_kernels::jit::Stats, String>>,
    /// what compiling every tape to AVX2 code for 8 and 16 lanes did (None: not attempted)
    pub(crate) jit_wide: Option<Result<pkt_kernels::jit::Stats, String>>,
}

impl Compiled {
    /// The breakpoints a run from `t0` to `tend` stops at. One within the solver's smallest step after `t0`
    /// (1e-13 max(|t0|, 1)) is `t0`: a step to it cannot be solved (issue #12, ACCEPTANCE.md).
    pub(crate) fn breakpoints_in(&self, t0: f64, tend: f64) -> impl Iterator<Item = f64> + '_ {
        let min = 1e-13 * t0.abs().max(1.0);
        self.breakpoints.iter().copied().filter(move |&t| t - t0 > min && t < tend)
    }

    /// The stops of a run from `t0` to `tend` at model times: [`Compiled::breakpoints_in`] and the numbers next to
    /// each switch time of the constants in the registers `r` (of every lane) inside (t0, tend) ([`Compiled::knots`]).
    pub(crate) fn knots_in<'a, const W: usize>(
        &'a self,
        r: &'a [[f64; W]],
        t0: f64,
        tend: f64,
    ) -> impl Iterator<Item = f64> + 'a {
        let switched = self.switch_regs.iter().flat_map(|&g| r[g as usize]).filter(|t| t.is_finite()).flat_map(switches::around);
        self.breakpoints_in(t0, tend).chain(switched.filter(move |&t| t > t0 && t < tend))
    }

    /// Compile the tapes that run on one lane in a simulation and in the broadcast sensitivities' primal work (the
    /// start, constant, time, all-assignment and flux tapes, the rest iteration's, every block's value, Jacobian and
    /// post tapes, every event's time and value tapes) to native code with the JIT ([`pkt_kernels::jit`]; the same
    /// bits as the interpreter). [`Compiled::new`] does this when [`pkt_kernels::jit::enabled`]; calling it again
    /// recompiles. Every tape (the tangent and adjoint tapes, and the primal ones of runs on several lanes) also gets
    /// AVX2 code for 8 and 16 lanes ([`pkt_kernels::jit::compile_wide`], the same bits as the AVX2 interpreter;
    /// reported by [`Compiled::jit_wide_stats`], not by the result here). Errors: the JIT is not built in, or a
    /// compile error (then no tape has one-lane code).
    pub fn jit_compile(&mut self) -> Result<pkt_kernels::jit::Stats, String> {
        let mut tapes: Vec<&mut Tape> = vec![
            &mut self.init_tape,
            &mut self.const_tape,
            &mut self.time_tape,
            &mut self.all_tape,
            &mut self.eval_tape,
            &mut self.flux_tape,
            &mut self.rest_ia_tape,
        ];
        for b in &mut self.blocks {
            tapes.extend([&mut b.inner_val, &mut b.inner_jac, &mut b.post]);
        }
        for e in &mut self.events {
            tapes.extend([&mut e.time_tape, &mut e.value_tape, &mut e.state.tape]);
        }
        let r = pkt_kernels::jit::compile(&mut tapes);
        self.jit = Some(r.clone());
        let mut all: Vec<&mut Tape> = vec![
            &mut self.init_tape,
            &mut self.const_tape,
            &mut self.time_tape,
            &mut self.all_tape,
            &mut self.eval_tape,
            &mut self.flux_tape,
            &mut self.rest_ia_tape,
            &mut self.time_adj,
            &mut self.init_adj,
            &mut self.time_jvp,
            &mut self.const_jvp,
            &mut self.time_var_jvp,
            &mut self.init_jvp,
            &mut self.rest_ia_jvp,
        ];
        for b in &mut self.blocks {
            all.extend([
                &mut b.inner_val,
                &mut b.inner_jac,
                &mut b.post,
                &mut b.val_adj,
                &mut b.post_adj,
                &mut b.val_jvp,
                &mut b.post_jvp,
            ]);
        }
        for e in &mut self.events {
            all.extend([&mut e.time_tape, &mut e.value_tape, &mut e.value_jvp, &mut e.state.tape, &mut e.adj_value, &mut e.adj_trig]);
        }
        // a private temporary (`Tape::with_private`) is one register of one tape: one another tape reads or writes
        // is not private (none is, by construction: a guard)
        let mut users: HashMap<u32, usize> = HashMap::new();
        for t in all.iter() {
            let mut regs: Vec<u32> = t.iter().flat_map(|i| [i.a, i.b, i.c, i.d]).collect();
            regs.sort_unstable();
            regs.dedup();
            for r in regs {
                *users.entry(r).or_default() += 1;
            }
        }
        for t in all.iter_mut() {
            t.retain_private(|r| users.get(&r) == Some(&1));
        }
        self.jit_wide = Some(pkt_kernels::jit::compile_wide(&mut all));
        r
    }

    /// What compiling the tapes to AVX2 code for 8 and 16 lanes did (with [`Compiled::jit_compile`]); None: not
    /// attempted.
    pub fn jit_wide_stats(&self) -> Option<&Result<pkt_kernels::jit::Stats, String>> {
        self.jit_wide.as_ref()
    }

    /// What compiling the tapes to native code did when the model was compiled (or at the last
    /// [`Compiled::jit_compile`]); None: not attempted.
    pub fn jit_stats(&self) -> Option<&Result<pkt_kernels::jit::Stats, String>> {
        self.jit.as_ref()
    }

    /// Parse a model from its JSON and compile it; errors as from [`Model::from_json`] and [`Compiled::new`].
    pub fn from_json(text: &str) -> Result<Compiled, CoreError> {
        Compiled::new(&Model::from_json(text)?)
    }

    /// The register of a named symbol: a state, constant, discrete variable, assignment, `time`, an observable
    /// (`__obs<i>`, `__noise<i>`), a state's rate (`__d_<state>`), or a reaction id. A reaction's register holds its
    /// kinetic law (the rate as written, without stoichiometry or compartment factors); it and a state's rate are
    /// outputs of `simulate` and `values_at`, without derivatives (sensitivities and gradients refuse them).
    pub fn reg_of(&self, name: &str) -> Option<u32> {
        self.regs.get(name)
    }

    /// Number of events.
    pub fn n_events(&self) -> usize {
        self.events.len()
    }

    /// Number of states.
    pub fn n_states(&self) -> usize {
        self.state_ids.len()
    }

    /// The number of states of each block, in solve order.
    pub fn block_sizes(&self) -> Vec<usize> {
        self.blocks.iter().map(|b| b.states.len()).collect()
    }

    /// Summary of the structure: (blocks, largest block, nonlinear blocks).
    pub fn structure_summary(&self) -> (usize, usize, usize) {
        (
            self.blocks.len(),
            self.blocks.iter().map(|b| b.states.len()).max().unwrap_or(0),
            self.blocks.iter().filter(|b| !b.linear).count(),
        )
    }

    /// Operations per tape kind, as counted over the time tape, every block's value tape and post tape (what one
    /// Newton iteration and one stage run).
    pub fn op_histogram(&self) -> Vec<(String, usize, usize)> {
        let mut m: HashMap<String, (usize, usize)> = HashMap::new();
        for i in &self.time_tape {
            m.entry(format!("{:?}", i.op)).or_default().0 += 1;
        }
        for b in &self.blocks {
            for i in b.inner_val.iter().chain(&b.post) {
                m.entry(format!("{:?}", i.op)).or_default().1 += 1;
            }
        }
        let mut v: Vec<_> = m.into_iter().map(|(k, (a, b))| (k, a, b)).collect();
        v.sort_by(|x, y| (y.1 + y.2).cmp(&(x.1 + x.2)));
        v
    }

    /// Instruction counts by tape group, plus the number of tangent registers (`tangent_registers`) and of all
    /// registers (`registers`).
    pub fn tape_sizes(&self) -> HashMap<&'static str, usize> {
        let mut m = HashMap::new();
        m.insert("time", self.time_tape.len());
        m.insert("all", self.all_tape.len());
        m.insert("init", self.init_tape.len());
        m.insert("blocks_jac", self.blocks.iter().map(|b| b.inner_jac.len()).sum());
        m.insert("blocks_post", self.blocks.iter().map(|b| b.post.len()).sum());
        m.insert("const", self.const_tape.len());
        m.insert("time_jvp", self.time_jvp.len());
        m.insert("blocks_val_jvp", self.blocks.iter().map(|b| b.val_jvp.len()).sum());
        m.insert("blocks_post_jvp", self.blocks.iter().map(|b| b.post_jvp.len()).sum());
        m.insert("tangent_registers", self.tan_regs.len());
        m.insert("stage_tan_zero", self.stage_tan_zero.len());
        m.insert("stage_const_tan", self.stage_const_tan.len());
        m.insert("const_tan", self.const_tan_regs.len());
        let mut stage: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for t in std::iter::once(&self.time_var_jvp).chain(self.blocks.iter().flat_map(|b| [&b.val_jvp, &b.post_jvp])) {
            for i in t {
                stage.extend([i.a, i.b, i.c, i.d]);
            }
        }
        m.insert("stage_registers", stage.len());
        let ins: usize = std::iter::once(&self.time_var_jvp).chain(self.blocks.iter().flat_map(|b| [&b.val_jvp, &b.post_jvp])).map(|t| t.len()).sum();
        m.insert("stage_instructions", ins);
        m.insert("registers", self.regs.n as usize);
        m
    }
}

/// The result of one batch of `W` lanes: `values[t][k]` the selection `k` at output time `t`, per lane.
#[derive(Debug, Clone)]
pub struct SimResult<const W: usize> {
    /// the requested output times
    pub times: Vec<f64>,
    /// `values[t][k][lane]`: selection `k` at output time `t`
    pub values: Vec<Vec<[f64; W]>>,
    /// accepted steps (shared by the lanes)
    pub steps: usize,
    /// step attempts not accepted: failed error tests and failed Newton iterations (Radau5: also a failed
    /// factorisation; not a Newton failure retried with a fresh Jacobian at the same step size)
    pub rejected: usize,
    /// Newton iterations that did not converge (Radau5: also those retried with a fresh Jacobian at the same step
    /// size; a failed factorisation is not counted here)
    pub newton_failures: usize,
    /// block factorisations (Jacobian evaluations)
    pub jac_evals: usize,
    /// Newton iterations (block solves) and the time spent making factors (native builds)
    pub newton_iters: usize,
    /// seconds spent making block factors; not measured on wasm32
    pub factor_secs: f64,
    /// per lane: why its solve failed (its values are NaN), None for a lane that was solved
    pub lane_errors: Vec<Option<String>>,
    /// the rest state's record when the model starts from it
    pub steady: Option<crate::steady::SteadyInfo<W>>,
    /// accepted steps (t, h) when recorded
    pub step_log: Vec<(f64, f64)>,
    /// recorded states `(accepted steps so far, states)` (see [`SimOptions::record_states`] for when)
    pub step_y: Vec<(usize, Vec<[f64; W]>)>,
    /// the events that ran, in order (recorded runs of models with events)
    pub(crate) jumps: Vec<Jump<W>>,
    /// when recorded (`record_stages`), for every accepted step in turn: its stage values, then its end state
    /// (before events), `n_states` entries each: `(stages + 1) * n_states` entries a step, the stages of the run's
    /// tableau
    pub step_stages: Vec<[f64; W]>,
    /// BDF's recorded operations on its differences and the states they carry (`SimOptions::record_stages`;
    /// None for every other method, and when not recording): the forward sensitivities replay them. Boxed: a
    /// result of any other method carries one pointer for it
    pub ms: Option<Box<crate::multistep::MsRecord<W>>>,
    /// the recording passed `SimOptions::record_limit` and was dropped (`step_y`, `step_log`, `step_stages` empty)
    pub record_truncated: bool,
    /// the start state before the events at t0 (the rest state of a steady-state start), when states are recorded
    pub start_y: Vec<[f64; W]>,
}

