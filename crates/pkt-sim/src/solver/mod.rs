//! Compilation of a model and its integration: blocks in topological order, an L-stable SDIRK method with error
//! control over the worst lane, stops at outputs, breakpoints and event times.
//!
//! The method is the 5-stage, order-4 SDIRK of Hairer and Wanner (Solving ODEs II, Table 6.5; γ = 1/4,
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
use pkt_kernels::tape::{degrees, Builder, Ins, Regs};
use std::collections::{HashMap, HashSet};

mod compile;
mod eval;
mod run;
mod sdirk;
mod work;

pub(crate) use work::{splat, Work};
use sdirk::NS;

#[derive(Debug, Clone)]
pub struct SimOptions {
    pub rtol: f64,
    pub atol: f64,
    /// First step; None: chosen from the rates at the start.
    pub h0: Option<f64>,
    pub max_steps: usize,
    pub newton_max: usize,
    /// Newton converged when the scaled correction is below this (in units of the error tolerance); the RK
    /// methods floor it at 10 eps / rtol (`rk::newton_tol`).
    pub newton_tol: f64,
    pub t0: f64,
    /// Record the accepted steps (for a replay on the same discretisation).
    pub record_steps: bool,
    /// Record the states at the start of every `record_states`-th accepted step and at the end (RK methods; for
    /// the adjoints); 0: none.
    pub record_states: usize,
    /// Record the stage values of every accepted step (RK methods; the forward sensitivities read them instead of
    /// recomputing the steps).
    pub record_stages: bool,
    pub method: crate::rk::Method,
    pub controller: crate::rk::Controller,
    /// use the pre-generalisation SDIRK4 step (kept for the bit-identity test only; it has no Newton floor, so it is
    /// bit-identical to `Method::Sdirk4` only while the floor is inactive, rtol >= 10 eps / newton_tol)
    #[doc(hidden)]
    pub legacy_sdirk4: bool,
    /// Start from a pre-equilibrated state (PEtab's `preequilibrationConditionId`); see [`PreEquilibration`].
    pub preequilibration: Option<PreEquilibration>,
}

/// Pre-equilibration: the run starts at the rest state of the model with `constants` overridden (constant index,
/// value; the same in every lane), its initial assignments evaluated under the overrides, the rest state computed
/// at `t0` with time held there and accepted at `tol` as the model's steady-state start is ([`crate::steady`]:
/// max |dy/dt| <= tol, states >= -tol, a stable Jacobian; states clamped at 0). Then the overridden constants take
/// the run's values and the states keep the rest state. Not with a model that has its own `steady_state` start.
/// Forward sensitivities take it (the rest state's tangents by the implicit function theorem, under the
/// overrides); an overridden constant cannot be differentiated; adjoints refuse it.
#[derive(Debug, Clone, PartialEq)]
pub struct PreEquilibration {
    pub constants: Vec<(usize, f64)>,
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
            method: crate::rk::Method::Sdirk4,
            controller: crate::rk::Controller::default(),
            legacy_sdirk4: false,
            preequilibration: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Block {
    pub states: Vec<usize>,
    pub linear: bool,
    /// the block Jacobian depends on constants only (not on time, states or assignments)
    pub jac_const: bool,
    pub(crate) sreg: Vec<u32>,
    pub(crate) freg: Vec<u32>,
    /// structurally non-zero Jacobian entries (row, column) within the block, and their registers
    pub(crate) jent: Vec<(u32, u32)>,
    pub(crate) jreg: Vec<u32>,
    pub(crate) inner_jac: Vec<Ins>,
    pub(crate) inner_val: Vec<Ins>,
    pub(crate) post: Vec<Ins>,
    pub(crate) sparse: Option<SparseBlock>,
    /// orthonormal basis (n x r, column-major) of the range of the block's stoichiometry: the subspace the
    /// block's states can move in (r < n: the block has n - r conservation laws)
    pub(crate) range_basis: Vec<f64>,
    pub(crate) range_rank: usize,
    /// reverse mode: λ (in the adjoint registers of the block's rates) through the rates to everything they read
    /// except the block's own states (whose part is the block Jacobian, J_bb^T λ)
    pub(crate) val_adj: Vec<Ins>,
    /// reverse mode: the adjoints of the assignments homed in the block to everything they read
    pub(crate) post_adj: Vec<Ins>,
    /// forward mode: the rates' tangents from the tangents of everything they read except the block's own states
    pub(crate) val_jvp: Vec<Ins>,
    /// forward mode: the tangents of the assignments homed in the block
    pub(crate) post_jvp: Vec<Ins>,
}

/// Blocks above this size are factored with faer's sparse LU, one lane at a time; smaller ones with the dense
/// lane-wise LU.
pub const DENSE_MAX: usize = 16;

#[derive(Debug, Clone)]
pub struct SparseBlock {
    pub(crate) pattern: faer::sparse::SymbolicSparseColMat<usize>,
    pub(crate) symbolic: faer::sparse::linalg::solvers::SymbolicLu<usize>,
    pub(crate) diag_slot: Vec<usize>,
    pub(crate) ent_slot: Vec<usize>,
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
        Ok(SparseBlock { pattern, symbolic, diag_slot, ent_slot })
    }
}

impl Block {
    pub fn range_rank(&self) -> usize {
        self.range_rank
    }
    pub fn jac_len(&self) -> usize {
        self.inner_jac.len()
    }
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
}

#[derive(Debug, Clone)]
pub(crate) struct TimeEvent {
    pub(crate) id: String,
    pub(crate) kind: TriggerKind,
    pub(crate) time_tape: Vec<Ins>,
    pub(crate) time_reg: u32,
    pub(crate) initial_value: bool,
    pub(crate) value_tape: Vec<Ins>,
    /// (target register, value register)
    pub(crate) assign: Vec<(u32, u32)>,
    /// forward mode: the values' tangents (into `tan_of[value register]`)
    pub(crate) value_jvp: Vec<Ins>,
    /// the constants the event time reads (its trigger's conditions included): computed once per run, so a timed
    /// change of one of them is refused
    pub(crate) consts: Vec<usize>,
}

/// A compiled model: registers, tapes, blocks.
/// No tangent register (in `Compiled::tan`).
pub(crate) const NO_TAN: u32 = u32::MAX;

#[derive(Debug, Clone)]
pub struct Compiled {
    pub regs: Regs,
    pub const_ids: Vec<String>,
    pub const_regs: Vec<u32>,
    pub const_default: Vec<f64>,
    pub discrete_ids: Vec<String>,
    pub(crate) discrete_regs: Vec<u32>,
    pub(crate) discrete_default: Vec<f64>,
    pub state_ids: Vec<String>,
    pub state_regs: Vec<u32>,
    state_default: Vec<f64>,
    pub assign_ids: Vec<String>,
    pub assign_regs: Vec<u32>,
    init_tape: Vec<Ins>,
    /// constants set by an initial assignment (they overwrite a given value at the start) and the constants their
    /// values read, the target included; see [`Compiled::initial_assignment_constants`]
    pub(crate) ia_const_deps: Vec<(usize, Vec<usize>)>,
    /// constant assignments (run at the start and at every refresh)
    pub(crate) const_tape: Vec<Ins>,
    pub(crate) time_tape: Vec<Ins>,
    pub(crate) all_tape: Vec<Ins>,
    /// reaction ids (model order) and their rate registers: outputs only (`reg_of(id)`), see `flux_tape`
    pub reaction_ids: Vec<String>,
    pub flux_regs: Vec<u32>,
    /// the reaction rates from the states, assignments and constants in the registers (run on request only)
    pub(crate) flux_tape: Vec<Ins>,
    /// start from the rest state (model "steady_state")
    pub steady: Option<pkt_model::model::SteadyStateSpec>,
    /// adjoint register of a state, assignment, constant or rate register
    pub(crate) adj_of: HashMap<u32, u32>,
    /// every adjoint register (zeroed before a sweep)
    pub(crate) adj_regs: Vec<u32>,
    /// reverse mode of the time tape (drive assignments -> constants) and of the initial values (-> constants)
    pub(crate) time_adj: Vec<Ins>,
    pub(crate) init_adj: Vec<Ins>,
    /// tangent register of a state, assignment, constant or rate register (forward sensitivities)
    /// the tangent register of each register, as a table over all registers (`NO_TAN` where a register has no tangent)
    pub(crate) tan: Vec<u32>,
    pub(crate) tan_regs: Vec<u32>,
    pub(crate) time_jvp: Vec<Ins>,
    /// `time_jvp` in two parts: the constant assignments' tangents (`const_jvp`, into `const_tan_regs`) and the
    /// time-varying assignments' with those as inputs (`time_var_jvp`)
    pub(crate) const_jvp: Vec<Ins>,
    pub(crate) time_var_jvp: Vec<Ins>,
    pub(crate) const_tan_regs: Vec<u32>,
    pub(crate) init_jvp: Vec<Ins>,
    /// the registers of the constants an initial assignment sets (in the start's order); their tangents follow the
    /// discrete variables' in the forward sensitivities
    pub(crate) ia_const_regs: Vec<u32>,
    /// the registers of every target of an initial assignment that is not a state (constants and discrete
    /// variables, the start's order): what the rest iteration evaluates again (`rest_ia_tape`, `rest_ia_jvp`)
    pub(crate) ia_target_regs: Vec<u32>,
    /// those initial assignments (and the rules they read) evaluated again from the current states, and its tangent
    /// tape (the targets' tangents from the states' tangents): the rest iteration of a steady-state start
    pub(crate) rest_ia_tape: Vec<Ins>,
    pub(crate) rest_ia_jvp: Vec<Ins>,
    pub blocks: Vec<Block>,
    pub(crate) events: Vec<TimeEvent>,
    pub breakpoints: Vec<f64>,
    pub(crate) max_block: usize,
    /// states each constant's value reaches through the rates, initial assignments included (for the Jacobian)
    pub block_of_state: Vec<usize>,
    pub const_reads_blocks: Vec<Vec<usize>>,
    pub const_reads_init: Vec<bool>,
}

impl Compiled {
    pub fn from_json(text: &str) -> Result<Compiled, CoreError> {
        Compiled::new(&Model::from_json(text)?)
    }

    /// Register of a symbol (state, assignment, constant, discrete variable, or "time").
    /// The register of a named symbol: a state, constant, discrete variable, assignment, `time`, an observable
    /// (`__obs<i>`, `__noise<i>`), a state's rate (`__d_<state>`), or a reaction id. A reaction's register holds its
    /// kinetic law (the rate as written, without stoichiometry or compartment factors); it is an output of
    /// `simulate` and `values_at`, without derivatives (sensitivities and gradients refuse it).
    pub fn reg_of(&self, name: &str) -> Option<u32> {
        self.regs.get(name)
    }

    pub fn n_events(&self) -> usize {
        self.events.len()
    }

    pub fn n_states(&self) -> usize {
        self.state_ids.len()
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
        m.insert("registers", self.regs.n as usize);
        m
    }
}

/// The result of one batch of `W` lanes: `values[t][k]` the selection `k` at output time `t`, per lane.
#[derive(Debug, Clone)]
pub struct SimResult<const W: usize> {
    pub times: Vec<f64>,
    pub values: Vec<Vec<[f64; W]>>,
    pub steps: usize,
    pub rejected: usize,
    pub newton_failures: usize,
    /// block factorisations (Jacobian evaluations)
    pub jac_evals: usize,
    /// Newton iterations (block solves) and the time spent making factors (native builds)
    pub newton_iters: usize,
    pub factor_secs: f64,
    /// per lane: why its solve failed (its values are NaN), None for a lane that was solved
    pub lane_errors: Vec<Option<String>>,
    /// the rest state's record when the model starts from it
    pub steady: Option<crate::steady::SteadyInfo<W>>,
    /// accepted steps (t, h) when recorded
    pub step_log: Vec<(f64, f64)>,
    /// the states at the start of every accepted step, when recorded (RK methods)
    pub step_y: Vec<(usize, Vec<[f64; W]>)>,
    /// the stage values of every accepted step and, last, its end state (before events), when recorded
    /// (`record_stages`)
    pub step_stages: Vec<Vec<Vec<[f64; W]>>>,
    /// the start state before the events at t0 (the rest state of a steady-state start), when states are recorded
    pub start_y: Vec<[f64; W]>,
}

