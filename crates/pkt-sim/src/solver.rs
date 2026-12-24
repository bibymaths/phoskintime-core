//! Compilation of a model and its integration: blocks in topological order, an L-stable SDIRK method with error
//! control over the worst lane, stops at outputs, breakpoints and event times.
//!
//! The method is the 5-stage, order-4 SDIRK of Hairer and Wanner (Solving ODEs II, Table 6.5; γ = 1/4,
//! L-stable, stiffly accurate, embedded order 3), the one #110's prototype used. A stage `Y = r + g f(t_s, Y)`
//! (g = hγ) is solved block by block: each block is the set of states of one strongly connected component, with the
//! states of earlier blocks already known. Newton with the exact block Jacobian `M = I - g J`; a block that is
//! linear in its own states converges in exactly one iteration, which is the direct solve.

use pkt_model::error::CoreError;
use pkt_model::expr::{Expr, Op};
use pkt_kernels::lanes;
use pkt_model::model::Model;
use crate::structure::sccs;
use pkt_kernels::tape::{degrees, Builder, Ins, Regs};
use std::collections::{HashMap, HashSet};

// Hairer-Wanner SDIRK4 (5 stages), as in #110's prototype
const NS: usize = 5;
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

#[derive(Debug, Clone)]
pub struct SimOptions {
    pub rtol: f64,
    pub atol: f64,
    /// First step; None: chosen from the rates at the start.
    pub h0: Option<f64>,
    pub max_steps: usize,
    pub newton_max: usize,
    /// Newton converged when the scaled correction is below this (in units of the error tolerance).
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
    /// use the pre-generalisation SDIRK4 step (kept for the bit-identity test only)
    #[doc(hidden)]
    pub legacy_sdirk4: bool,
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

/// Orthonormal basis of the range of the block's stoichiometry (rows: the block's states, columns: every reaction or
/// rate rule that changes one of them), column-major n x r, and its rank r.
fn range_of(cols: &[Vec<(usize, f64)>], comp: &[usize]) -> (Vec<f64>, usize) {
    let n = comp.len();
    let pos: HashMap<usize, usize> = comp.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let local: Vec<Vec<(usize, f64)>> = cols
        .iter()
        .map(|c| c.iter().filter_map(|&(s, v)| pos.get(&s).map(|&i| (i, v))).collect::<Vec<_>>())
        .filter(|c: &Vec<(usize, f64)>| !c.is_empty())
        .collect();
    if local.is_empty() {
        return (vec![], 0);
    }
    let m = local.len();
    let mut a = faer::Mat::<f64>::zeros(n, m);
    for (j, c) in local.iter().enumerate() {
        for &(i, v) in c {
            a[(i, j)] += v;
        }
    }
    let svd = match a.thin_svd() {
        Ok(s) => s,
        Err(_) => return (identity(n), n),
    };
    let sv = svd.S().column_vector();
    let smax = (0..sv.nrows()).map(|i| sv[i]).fold(0.0f64, f64::max);
    let tol = smax * (n.max(m) as f64) * f64::EPSILON * 16.0;
    let r = (0..sv.nrows()).filter(|&i| sv[i] > tol).count();
    if r == n {
        return (identity(n), n);
    }
    let u = svd.U();
    let mut basis = vec![0.0; n * r];
    for j in 0..r {
        for i in 0..n {
            basis[j * n + i] = u[(i, j)];
        }
    }
    (basis, r)
}

fn identity(n: usize) -> Vec<f64> {
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        b[i * n + i] = 1.0;
    }
    b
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
    /// constant assignments (run at the start and at every refresh)
    const_tape: Vec<Ins>,
    pub(crate) time_tape: Vec<Ins>,
    pub(crate) all_tape: Vec<Ins>,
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
    pub(crate) init_jvp: Vec<Ins>,
    pub blocks: Vec<Block>,
    pub(crate) events: Vec<TimeEvent>,
    pub breakpoints: Vec<f64>,
    pub(crate) max_block: usize,
    /// states each constant's value reaches through the rates, initial assignments included (for the Jacobian)
    pub block_of_state: Vec<usize>,
    pub const_reads_blocks: Vec<Vec<usize>>,
    pub const_reads_init: Vec<bool>,
}

fn reads(e: &Expr) -> Vec<String> {
    let mut v = Vec::new();
    e.symbols(&mut v);
    v.into_iter().map(|s| s.to_string()).collect()
}

/// Topological order of named items by the names they read (only names in `items` count). Err: a cycle.
fn topo(items: &[(String, Vec<String>)]) -> Result<Vec<usize>, String> {
    let idx: HashMap<&str, usize> = items.iter().enumerate().map(|(i, (n, _))| (n.as_str(), i)).collect();
    let mut state = vec![0u8; items.len()];
    let mut order = Vec::with_capacity(items.len());
    for start in 0..items.len() {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some(&mut (v, ref mut pos)) = stack.last_mut() {
            let deps = &items[v].1;
            if *pos < deps.len() {
                let d = &deps[*pos];
                *pos += 1;
                if let Some(&w) = idx.get(d.as_str()) {
                    if w == v {
                        return Err(items[v].0.clone());
                    }
                    match state[w] {
                        0 => {
                            state[w] = 1;
                            stack.push((w, 0));
                        }
                        1 => return Err(format!("{} -> {}", items[v].0, items[w].0)),
                        _ => {}
                    }
                }
            } else {
                state[v] = 2;
                order.push(v);
                stack.pop();
            }
        }
    }
    Ok(order)
}

/// Is `e` free of `time` and of every name in `banned`?
fn free_of(e: &Expr, banned: &HashSet<&str>) -> bool {
    reads(e).iter().all(|s| s != "time" && !banned.contains(s.as_str()))
}

impl Compiled {
    pub fn new(model: &Model) -> Result<Compiled, CoreError> {
        // faer runs sequentially inside a solve: parallelism is across batches, so results do not depend on threads
        faer::set_global_parallelism(faer::Par::Seq);
        let mut regs = Regs::default();
        let time = regs.named("time");
        debug_assert_eq!(time, 0);
        let mut defined: HashSet<String> = HashSet::new();
        let mut def = |n: &str, what: &str| -> Result<(), CoreError> {
            if n == "time" || !defined.insert(n.to_string()) {
                return Err(CoreError::Invalid(format!("{what} '{n}' defined twice or reserved")));
            }
            Ok(())
        };
        let ia_targets: HashSet<&str> = model.initial_assignments.iter().map(|a| a.target.as_str()).collect();
        let val = |v: Option<f64>, id: &str| -> Result<f64, CoreError> {
            match v {
                Some(x) => Ok(x),
                None if ia_targets.contains(id) => Ok(f64::NAN),
                None => Err(CoreError::unsupported("value not set and no initial assignment", id)),
            }
        };
        let mut const_ids = vec![];
        let mut const_regs = vec![];
        let mut const_default = vec![];
        for c in &model.constants {
            def(&c.id, "constant")?;
            const_ids.push(c.id.clone());
            const_regs.push(regs.named(&c.id));
            const_default.push(val(c.value, &c.id)?);
        }
        let (mut discrete_ids, mut discrete_regs, mut discrete_default) = (vec![], vec![], vec![]);
        for c in &model.discrete {
            def(&c.id, "discrete")?;
            discrete_ids.push(c.id.clone());
            discrete_regs.push(regs.named(&c.id));
            discrete_default.push(val(c.value, &c.id)?);
        }
        let (mut state_ids, mut state_regs, mut state_default) = (vec![], vec![], vec![]);
        for s in &model.states {
            def(&s.id, "state")?;
            state_ids.push(s.id.clone());
            state_regs.push(regs.named(&s.id));
            state_default.push(val(s.initial, &s.id)?);
        }
        let ns = state_ids.len();
        let state_index: HashMap<&str, usize> = state_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        for a in &model.assignments {
            def(&a.target, "assignment")?;
            regs.named(&a.target);
        }
        let assign_ids: Vec<String> = model.assignments.iter().map(|a| a.target.clone()).collect();
        let assign_regs: Vec<u32> = assign_ids.iter().map(|a| regs.get(a).unwrap()).collect();
        // every symbol read must be defined
        let names: HashSet<String> = regs.names.keys().cloned().collect();
        let known = |s: &str| names.contains(s);
        let check = |e: &Expr, at: &str| -> Result<(), CoreError> {
            for s in reads(e) {
                if !known(&s) {
                    return Err(CoreError::Invalid(format!("{at}: unknown symbol '{s}'")));
                }
            }
            Ok(())
        };
        for a in &model.assignments {
            check(&a.math, &format!("assignment {}", a.target))?;
        }

        // assignments in dependency order
        let a_items: Vec<(String, Vec<String>)> =
            model.assignments.iter().map(|a| (a.target.clone(), reads(&a.math))).collect();
        let a_order = topo(&a_items).map_err(|c| CoreError::unsupported("cycle of assignment rules", c))?;
        let a_index: HashMap<&str, usize> = assign_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        // states each assignment reads (transitively)
        let mut a_states: Vec<Vec<usize>> = vec![vec![]; assign_ids.len()];
        for &i in &a_order {
            let mut set: Vec<usize> = Vec::new();
            for s in &a_items[i].1 {
                if let Some(&j) = state_index.get(s.as_str()) {
                    set.push(j);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_states[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            a_states[i] = set;
        }

        // the rate of every state
        let mut terms: Vec<Vec<Expr>> = vec![vec![]; ns];
        for r in &model.reactions {
            check(&r.rate, &format!("reaction {}", r.id))?;
            for (sp, st) in &r.stoichiometry {
                let &j = state_index
                    .get(sp.as_str())
                    .ok_or_else(|| CoreError::Invalid(format!("reaction {}: '{sp}' is no state", r.id)))?;
                if *st == 0.0 {
                    continue;
                }
                let term = if *st == 1.0 {
                    r.rate.clone()
                } else if *st == -1.0 {
                    Expr::Op(Op::Neg, vec![r.rate.clone()])
                } else {
                    Expr::Op(Op::Mul, vec![Expr::Num(*st), r.rate.clone()])
                };
                terms[j].push(term);
            }
        }
        let mut rate_rule_of: Vec<bool> = vec![false; ns];
        for rr in &model.rate_rules {
            check(&rr.math, &format!("rate rule {}", rr.target))?;
            let &j = state_index
                .get(rr.target.as_str())
                .ok_or_else(|| CoreError::Invalid(format!("rate rule of '{}', which is no state", rr.target)))?;
            if rate_rule_of[j] || !terms[j].is_empty() {
                return Err(CoreError::unsupported("state with a rate rule and reactions or two rate rules", &rr.target));
            }
            rate_rule_of[j] = true;
            terms[j].push(rr.math.clone());
        }
        // stoichiometry columns: one per reaction (its coefficients per state), one per rate rule (a unit column)
        let mut stoich_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        for r in &model.reactions {
            let col: Vec<(usize, f64)> = r
                .stoichiometry
                .iter()
                .filter(|(_, st)| *st != 0.0)
                .filter_map(|(sp, st)| state_index.get(sp.as_str()).map(|&j| (j, *st)))
                .collect();
            if !col.is_empty() {
                stoich_cols.push(col);
            }
        }
        for (j, &rr) in rate_rule_of.iter().enumerate() {
            if rr {
                stoich_cols.push(vec![(j, 1.0)]);
            }
        }
        let rhs: Vec<Expr> = terms
            .into_iter()
            .map(|t| match t.len() {
                0 => Expr::Num(0.0),
                1 => t.into_iter().next().unwrap(),
                _ => Expr::Op(Op::Add, t),
            })
            .collect();
        // state dependency graph
        let mut adj: Vec<Vec<usize>> = vec![vec![]; ns];
        for (i, e) in rhs.iter().enumerate() {
            let mut set = Vec::new();
            for s in reads(e) {
                if let Some(&j) = state_index.get(s.as_str()) {
                    set.push(j);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_states[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            adj[i] = set;
        }
        let comps = sccs(&adj);
        let mut block_of_state = vec![0usize; ns];
        for (b, comp) in comps.iter().enumerate() {
            for &s in comp {
                block_of_state[s] = b;
            }
        }
        // home block of an assignment: the last block among the states it reads (None: no state)
        let home: Vec<Option<usize>> =
            a_states.iter().map(|st| st.iter().map(|&s| block_of_state[s]).max()).collect();

        // constant assignments: read only constants (transitively through other constant assignments), no state, no
        // time, no discrete variable. Their values are set by the init tape at the start and by `refresh` after timed
        // changes and events (the only ways a constant changes), so the per-step time tape leaves them out; the same
        // operations on the same inputs: the same bits.
        let const_names: HashSet<&str> = const_ids.iter().map(|s| s.as_str()).collect();
        let mut const_assign = vec![false; model.assignments.len()];
        for &i in &a_order {
            const_assign[i] = home[i].is_none()
                && reads(&model.assignments[i].math).iter().all(|s| {
                    const_names.contains(s.as_str()) || a_index.get(s.as_str()).is_some_and(|&k| const_assign[k])
                });
        }
        // time tape: assignments that read no state; `time_tape` per step (without the constant ones), `time_tape_full`
        // for the derivative tapes (their tangents and adjoints are built from all of them)
        // `const_tape`: the constant assignments alone, run at the start and at every refresh (its temporaries are
        // read by the tangent tapes, which do not recompute the primal values)
        let mut time_tape = vec![];
        let mut time_tape_full = vec![];
        let mut const_tape = vec![];
        for (kind, tape) in [(0, &mut time_tape), (1, &mut time_tape_full), (2, &mut const_tape)] {
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                let take = match kind {
                    0 => home[i].is_none() && !const_assign[i],
                    1 => home[i].is_none(),
                    _ => const_assign[i],
                };
                if take {
                    let r = b.expr(&model.assignments[i].math, &format!("assignment {}", assign_ids[i]))?;
                    b.store(assign_regs[i], r);
                }
            }
            *tape = b.finish();
        }

        // all assignments (outputs, after events)
        let mut b = Builder::new(&mut regs);
        for &i in &a_order {
            let r = b.expr(&model.assignments[i].math, &format!("assignment {}", assign_ids[i]))?;
            b.store(assign_regs[i], r);
        }
        let all_tape = b.finish();

        // derivative registers
        let freg: Vec<u32> = (0..ns).map(|i| regs.named(&format!("__d_{}", state_ids[i]))).collect();

        let mut blocks = Vec::with_capacity(comps.len());
        let mut max_block = 1;
        for (bp, comp) in comps.iter().enumerate() {
            let n = comp.len();
            max_block = max_block.max(n);
            // assignments the block's rates need (transitively) whose home is this block
            let mut need: HashSet<usize> = HashSet::new();
            let mut stack: Vec<usize> = vec![];
            for &s in comp {
                for sym in reads(&rhs[s]) {
                    if let Some(&k) = a_index.get(sym.as_str()) {
                        stack.push(k);
                    }
                }
            }
            while let Some(k) = stack.pop() {
                if home[k] == Some(bp) && need.insert(k) {
                    for sym in &a_items[k].1 {
                        if let Some(&k2) = a_index.get(sym.as_str()) {
                            stack.push(k2);
                        }
                    }
                }
            }
            let sreg: Vec<u32> = comp.iter().map(|&s| state_regs[s]).collect();
            let bfreg: Vec<u32> = comp.iter().map(|&s| freg[s]).collect();
            // values
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                if need.contains(&i) {
                    let r = b.expr(&model.assignments[i].math, &assign_ids[i])?;
                    b.store(assign_regs[i], r);
                }
            }
            for (k, &s) in comp.iter().enumerate() {
                let r = b.expr(&rhs[s], &format!("rate of {}", state_ids[s]))?;
                b.store(bfreg[k], r);
            }
            let inner_val = b.finish();
            let deg = degrees(&inner_val, &sreg, &regs);
            let linear = bfreg.iter().all(|r| deg.get(r).copied().unwrap_or(0) <= 1);
            // values and the exact block Jacobian
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                if need.contains(&i) {
                    let r = b.expr(&model.assignments[i].math, &assign_ids[i])?;
                    b.store(assign_regs[i], r);
                }
            }
            for (k, &s) in comp.iter().enumerate() {
                let r = b.expr(&rhs[s], &format!("rate of {}", state_ids[s]))?;
                b.store(bfreg[k], r);
            }
            let primal_end = b.ins.len();
            let one = b.lit(1.0);
            let mut jent: Vec<(u32, u32)> = Vec::new();
            let mut jreg: Vec<u32> = Vec::new();
            for (j, &sj) in sreg.iter().enumerate() {
                let seed: HashMap<u32, u32> = [(sj, one)].into_iter().collect();
                let t = b.tangent(0..primal_end, &seed);
                for (i, &fi) in bfreg.iter().enumerate() {
                    if let Some(&src) = t.get(&fi) {
                        // an entry that folded to the literal 0 is structurally zero
                        if b.regs.literal_value(src) == Some(0.0) {
                            continue;
                        }
                        let dst = b.regs.alloc();
                        b.store(dst, src);
                        jent.push((i as u32, j as u32));
                        jreg.push(dst);
                    }
                }
            }
            let inner_jac = b.finish();
            let mut vars: Vec<u32> = vec![0];
            vars.extend_from_slice(&state_regs);
            vars.extend_from_slice(&assign_regs);
            let jdeg = degrees(&inner_jac, &vars, &regs);
            let jac_const = jreg.iter().all(|r| jdeg.get(r).copied().unwrap_or(0) == 0);
            let sparse = if n > DENSE_MAX { Some(SparseBlock::new(n, &jent)?) } else { None };
            let (range_basis, range_rank) = range_of(&stoich_cols, comp);
            // post: every assignment whose home is this block, at the block's final values
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                if home[i] == Some(bp) {
                    let r = b.expr(&model.assignments[i].math, &assign_ids[i])?;
                    b.store(assign_regs[i], r);
                }
            }
            let post = b.finish();
            blocks.push(Block {
                states: comp.clone(),
                linear,
                jac_const,
                sreg,
                freg: bfreg,
                jent,
                jreg,
                inner_jac,
                inner_val,
                post,
                sparse,
                range_basis,
                range_rank,
                val_adj: vec![],
                post_adj: vec![],
                val_jvp: vec![],
                post_jvp: vec![],
            });
        }

        // initial values: initial assignments and assignment rules at t0, in their joint dependency order
        let mut items: Vec<(String, Vec<String>)> = Vec::new();
        let mut item_expr: Vec<(u32, Expr)> = Vec::new();
        let mut ia_seen = HashSet::new();
        for ia in &model.initial_assignments {
            check(&ia.math, &format!("initial assignment {}", ia.target))?;
            let reg = regs
                .get(&ia.target)
                .filter(|_| !a_index.contains_key(ia.target.as_str()))
                .ok_or_else(|| CoreError::Invalid(format!("initial assignment to '{}'", ia.target)))?;
            if !ia_seen.insert(ia.target.clone()) {
                return Err(CoreError::Invalid(format!("two initial assignments to '{}'", ia.target)));
            }
            items.push((ia.target.clone(), reads(&ia.math)));
            item_expr.push((reg, ia.math.clone()));
        }
        for (i, a) in model.assignments.iter().enumerate() {
            items.push((a.target.clone(), a_items[i].1.clone()));
            item_expr.push((assign_regs[i], a.math.clone()));
        }
        let order = topo(&items).map_err(|c| CoreError::unsupported("cycle of initial assignments and rules", c))?;
        let mut b = Builder::new(&mut regs);
        for &k in &order {
            let (reg, e) = &item_expr[k];
            let r = b.expr(e, &items[k].0)?;
            b.store(*reg, r);
        }
        let init_tape = b.finish();

        // events: triggers that compare time with an expression of constants (time events)
        let state_names: HashSet<&str> = state_ids.iter().map(|s| s.as_str()).collect();
        let mut banned: HashSet<&str> = state_names.clone();
        for (i, a) in assign_ids.iter().enumerate() {
            if !a_states[i].is_empty() {
                banned.insert(a.as_str());
            }
        }
        let mut events = Vec::new();
        for ev in &model.events {
            check(&ev.trigger, &format!("event {}", ev.id))?;
            let (kind, texpr) = match &ev.trigger {
                Expr::Op(op @ (Op::Geq | Op::Gt | Op::Lt | Op::Leq), args) if args.len() == 2 => {
                    let (l, r) = (&args[0], &args[1]);
                    let lt = matches!(l, Expr::Sym(s) if s == "time");
                    let rt = matches!(r, Expr::Sym(s) if s == "time");
                    match (lt, rt, op) {
                        (true, false, Op::Geq | Op::Gt) => (TriggerKind::Rising, r.clone()),
                        (true, false, Op::Lt | Op::Leq) => (TriggerKind::Falling, r.clone()),
                        (false, true, Op::Leq | Op::Lt) => (TriggerKind::Rising, l.clone()),
                        (false, true, Op::Geq | Op::Gt) => (TriggerKind::Falling, l.clone()),
                        _ => {
                            return Err(CoreError::unsupported(
                                "event trigger other than a comparison of time with a constant expression",
                                &ev.id,
                            ))
                        }
                    }
                }
                _ => {
                    return Err(CoreError::unsupported(
                        "event trigger other than a comparison of time with a constant expression",
                        &ev.id,
                    ))
                }
            };
            if !free_of(&texpr, &banned) {
                return Err(CoreError::unsupported("event trigger time that depends on states or time", &ev.id));
            }
            if !ev.use_values_from_trigger_time {
                // without a delay the trigger time and the execution time are the same: no difference
            }
            let mut b = Builder::new(&mut regs);
            let tr = b.expr(&texpr, &ev.id)?;
            let time_reg = b.regs.alloc();
            b.store(time_reg, tr);
            let time_tape = b.finish();
            let mut b = Builder::new(&mut regs);
            let mut assign = Vec::new();
            for a in &ev.assignments {
                check(&a.math, &format!("event {}", ev.id))?;
                let target = b
                    .regs
                    .get(&a.target)
                    .filter(|_| !a_index.contains_key(a.target.as_str()))
                    .ok_or_else(|| CoreError::Invalid(format!("event {} assigns '{}'", ev.id, a.target)))?;
                let v = b.expr(&a.math, &ev.id)?;
                let keep = b.regs.alloc();
                b.store(keep, v);
                assign.push((target, keep));
            }
            let value_tape = b.finish();
            events.push(TimeEvent {
                id: ev.id.clone(),
                kind,
                time_tape,
                time_reg,
                initial_value: ev.initial_value,
                value_tape,
                assign,
                value_jvp: vec![],
            });
        }

        // which blocks a constant reaches (it is read by the rates of a block, or by an assignment they read), and
        // whether it changes the initial values
        let nc = const_ids.len();
        let const_index: HashMap<&str, usize> = const_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let mut a_consts: Vec<Vec<usize>> = vec![vec![]; assign_ids.len()];
        for &i in &a_order {
            let mut set = Vec::new();
            for s in &a_items[i].1 {
                if let Some(&c) = const_index.get(s.as_str()) {
                    set.push(c);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_consts[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            a_consts[i] = set;
        }
        let mut const_reads_blocks: Vec<Vec<usize>> = vec![vec![]; nc];
        for (bp, blk) in blocks.iter().enumerate() {
            let mut set: HashSet<usize> = HashSet::new();
            for &s in &blk.states {
                for sym in reads(&rhs[s]) {
                    if let Some(&c) = const_index.get(sym.as_str()) {
                        set.insert(c);
                    } else if let Some(&k) = a_index.get(sym.as_str()) {
                        set.extend(a_consts[k].iter().copied());
                    }
                }
            }
            for c in set {
                const_reads_blocks[c].push(bp);
            }
        }
        let mut const_reads_init = vec![false; nc];
        for ia in &model.initial_assignments {
            for sym in reads(&ia.math) {
                if let Some(&c) = const_index.get(sym.as_str()) {
                    const_reads_init[c] = true;
                } else if let Some(&k) = a_index.get(sym.as_str()) {
                    for &c in &a_consts[k] {
                        const_reads_init[c] = true;
                    }
                }
            }
        }
        for ev in &model.events {
            for e in std::iter::once(&ev.trigger).chain(ev.assignments.iter().map(|a| &a.math)) {
                for sym in reads(e) {
                    if let Some(&c) = const_index.get(sym.as_str()) {
                        const_reads_init[c] = true; // conservative: an event's constants change the run from t0
                    }
                }
            }
        }

        // reverse-mode tapes (vector-Jacobian products over the blocks, for the adjoints)
        let mut adj_of: HashMap<u32, u32> = HashMap::new();
        let mut adj_regs = vec![];
        for &r in state_regs.iter().chain(&assign_regs).chain(&const_regs).chain(&freg) {
            let a = regs.named(&format!("__adj{r}"));
            adj_of.insert(r, a);
            adj_regs.push(a);
        }
        let const_set: HashSet<u32> = const_regs.iter().copied().collect();
        let time_assign: Vec<u32> = a_order.iter().filter(|&&i| home[i].is_none()).map(|&i| assign_regs[i]).collect();
        for (bp, blk) in blocks.iter_mut().enumerate() {
            let own: HashSet<u32> = blk.sreg.iter().copied().collect();
            let mut b = Builder::new(&mut regs);
            b.ins = blk.inner_val.clone();
            let n = b.ins.len();
            let seeds: Vec<(u32, u32)> = blk.freg.iter().map(|&f| (f, adj_of[&f])).collect();
            b.adjoint(0..n, &seeds, &|r| if own.contains(&r) { None } else { adj_of.get(&r).copied() });
            blk.val_adj = b.finish();
            let mut b = Builder::new(&mut regs);
            b.ins = blk.post.clone();
            let n = b.ins.len();
            let seeds: Vec<(u32, u32)> = a_order
                .iter()
                .filter(|&&i| home[i] == Some(bp))
                .map(|&i| (assign_regs[i], adj_of[&assign_regs[i]]))
                .collect();
            b.adjoint(0..n, &seeds, &|r| adj_of.get(&r).copied());
            blk.post_adj = b.finish();
        }
        let mut b = Builder::new(&mut regs);
        b.ins = time_tape_full.clone();
        let n = b.ins.len();
        let seeds: Vec<(u32, u32)> = time_assign.iter().map(|&r| (r, adj_of[&r])).collect();
        b.adjoint(0..n, &seeds, &|r| adj_of.get(&r).copied());
        let time_adj = b.finish();
        let mut b = Builder::new(&mut regs);
        b.ins = init_tape.clone();
        let n = b.ins.len();
        let seeds: Vec<(u32, u32)> = state_regs.iter().map(|&r| (r, adj_of[&r])).collect();
        b.adjoint(0..n, &seeds, &|r| if const_set.contains(&r) { adj_of.get(&r).copied() } else { None });
        let init_adj = b.finish();

        // forward-mode tapes (Jacobian-vector products, for the forward sensitivities)
        let mut tan_of: HashMap<u32, u32> = HashMap::new();
        let mut tan_regs = vec![];
        let event_values: Vec<u32> = events.iter().flat_map(|e| e.assign.iter().map(|&(_, v)| v)).collect();
        for &r in state_regs.iter().chain(&assign_regs).chain(&const_regs).chain(&freg).chain(&discrete_regs).chain(&event_values) {
            let a = regs.named(&format!("__tan{r}"));
            tan_of.insert(r, a);
            tan_regs.push(a);
        }
        let inputs: Vec<u32> =
            state_regs.iter().chain(&assign_regs).chain(&const_regs).chain(&discrete_regs).copied().collect();
        // forward-mode tapes: the tangent instructions only (the primal tape they differentiate is not repeated: every
        // caller has evaluated it at the same registers first, see `sens.rs`)
        let jvp = |regs: &mut Regs, tape: &[Ins], skip: &HashSet<u32>, outs: &[u32]| -> Vec<Ins> {
            let mut b = Builder::new(regs);
            b.ins = tape.to_vec();
            let n = b.ins.len();
            let seed: HashMap<u32, u32> =
                inputs.iter().filter(|r| !skip.contains(r)).map(|&r| (r, tan_of[&r])).collect();
            let t = b.tangent(0..n, &seed);
            let zero = b.lit(0.0);
            for &o in outs {
                let src = t.get(&o).copied().unwrap_or(zero);
                b.store(tan_of[&o], src);
            }
            b.ins.drain(0..n);
            b.finish()
        };
        for (bp, blk) in blocks.iter_mut().enumerate() {
            let own: HashSet<u32> = blk.sreg.iter().copied().collect();
            blk.val_jvp = jvp(&mut regs, &blk.inner_val, &own, &blk.freg);
            let homed: Vec<u32> = a_order.iter().filter(|&&i| home[i] == Some(bp)).map(|&i| assign_regs[i]).collect();
            blk.post_jvp = jvp(&mut regs, &blk.post, &HashSet::new(), &homed);
        }
        let time_primal: Vec<Ins> = const_tape.iter().chain(&time_tape).copied().collect();
        let time_jvp = jvp(&mut regs, &time_primal, &HashSet::new(), &time_assign);
        for ev in events.iter_mut() {
            let outs: Vec<u32> = ev.assign.iter().map(|&(_, v)| v).collect();
            ev.value_jvp = jvp(&mut regs, &ev.value_tape, &HashSet::new(), &outs);
        }
        // initial values: only the constants carry tangents (states and rules read here are the t0 values)
        let not_const: HashSet<u32> = state_regs.iter().chain(&assign_regs).chain(&discrete_regs).copied().collect();
        let ia_states: Vec<u32> = {
            let written: HashSet<u32> = init_tape.iter().map(|i| i.d).collect();
            state_regs.iter().copied().filter(|r| written.contains(r)).collect()
        };
        let init_jvp = jvp(&mut regs, &init_tape, &not_const, &ia_states);

        // every register index of every tape is inside the register file (the lane kernels rely on it)
        let nreg = regs.n;
        let mut tan = vec![NO_TAN; regs.n as usize];
        for (&r, &a) in &tan_of {
            tan[r as usize] = a;
        }
        let tapes_ok = [&init_tape, &const_tape, &time_tape, &all_tape].iter().all(|t| lanes::check_tape(t, nreg))
            && blocks.iter().all(|b| {
                lanes::check_tape(&b.inner_jac, nreg)
                    && lanes::check_tape(&b.inner_val, nreg)
                    && lanes::check_tape(&b.post, nreg)
                    && lanes::check_tape(&b.val_adj, nreg)
                    && lanes::check_tape(&b.post_adj, nreg)
                    && lanes::check_tape(&b.val_jvp, nreg)
                    && lanes::check_tape(&b.post_jvp, nreg)
            })
            && lanes::check_tape(&time_jvp, nreg)
            && events.iter().all(|e| lanes::check_tape(&e.value_jvp, nreg))
            && lanes::check_tape(&init_jvp, nreg)
            && lanes::check_tape(&time_adj, nreg)
            && lanes::check_tape(&init_adj, nreg)
            && events.iter().all(|e| lanes::check_tape(&e.time_tape, nreg) && lanes::check_tape(&e.value_tape, nreg));
        if !tapes_ok {
            return Err(CoreError::Invalid("internal: a tape register is outside the register file".into()));
        }
        let mut breakpoints = model.breakpoints.clone();
        breakpoints.sort_by(|a, b| a.partial_cmp(b).unwrap());
        breakpoints.dedup();
        Ok(Compiled {
            regs,
            const_ids,
            const_regs,
            const_default,
            discrete_ids,
            discrete_regs,
            discrete_default,
            state_ids,
            state_regs,
            state_default,
            assign_ids,
            assign_regs,
            init_tape,
            const_tape,
            time_tape,
            all_tape,
            blocks,
            events,
            breakpoints,
            steady: model.steady_state.clone(),
            adj_of,
            adj_regs,
            time_adj,
            init_adj,
            tan,
            tan_regs,
            time_jvp,
            init_jvp,
            max_block,
            block_of_state,
            const_reads_blocks,
            const_reads_init,
        })
    }

    pub fn from_json(text: &str) -> Result<Compiled, CoreError> {
        Compiled::new(&Model::from_json(text)?)
    }

    /// Register of a symbol (state, assignment, constant, discrete variable, or "time").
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
}

pub(crate) struct Work<const W: usize> {
    pub(crate) r: Vec<[f64; W]>,
    pub(crate) y: Vec<[f64; W]>,
    pub(crate) k: Vec<Vec<[f64; W]>>,
    pub(crate) rr: Vec<[f64; W]>,
    pub(crate) rhs: Vec<[f64; W]>,
    pub(crate) yb: Vec<[f64; W]>,
    /// per block: dense factors and pivots (dense blocks), or one sparse factorisation per lane
    pub(crate) lu: Vec<Vec<[f64; W]>>,
    pub(crate) piv: Vec<Vec<[f64; W]>>,
    pub(crate) splu: Vec<Vec<Option<faer::sparse::linalg::solvers::Lu<usize, f64>>>>,
    /// the block has factors, made at `g_fact` and used for `age` steps since
    pub(crate) have: Vec<bool>,
    pub(crate) g_fact: Vec<f64>,
    pub(crate) age: Vec<usize>,
    pub(crate) jac_evals: usize,
    pub(crate) newton_iters: usize,
    pub(crate) factor_secs: f64,
    pub(crate) col: Vec<f64>,
    pub(crate) vals: Vec<f64>,
    /// when Some: the stage values Y_s of the last RK step (for the discrete adjoint)
    pub(crate) stage_save: Option<Vec<Vec<[f64; W]>>>,
}

#[inline]
fn splat<const W: usize>(v: f64) -> [f64; W] {
    [v; W]
}

impl Compiled {
    pub(crate) fn work<const W: usize>(&self) -> Work<W> {
        let mut r = vec![[0.0; W]; self.regs.n as usize];
        for &(reg, v) in &self.regs.literals {
            r[reg as usize] = splat(v);
        }
        let ns = self.n_states();
        let nb = self.max_block;
        Work {
            r,
            y: vec![[0.0; W]; ns],
            k: vec![vec![[0.0; W]; ns]; NS],
            rr: vec![[0.0; W]; ns],
            rhs: vec![[0.0; W]; nb],
            yb: vec![[0.0; W]; nb],
            lu: self
                .blocks
                .iter()
                .map(|b| if b.sparse.is_none() { vec![[0.0; W]; b.states.len().pow(2)] } else { vec![] })
                .collect(),
            piv: self
                .blocks
                .iter()
                .map(|b| if b.sparse.is_none() { vec![[0.0; W]; b.states.len()] } else { vec![] })
                .collect(),
            splu: self.blocks.iter().map(|_| (0..W).map(|_| None).collect()).collect(),
            have: vec![false; self.blocks.len()],
            g_fact: vec![0.0; self.blocks.len()],
            age: vec![0; self.blocks.len()],
            jac_evals: 0,
            newton_iters: 0,
            factor_secs: 0.0,
            col: vec![0.0; nb],
            vals: vec![0.0; self.blocks.iter().filter_map(|b| b.sparse.as_ref()).map(|s| s.pattern.row_idx().len()).max().unwrap_or(0)],
            stage_save: None,
        }
    }

    /// Set the start: constants (per lane, in `const_ids` order; `None`: the model's values), the initial
    /// assignments and rules at `t0`.
    pub(crate) fn start<const W: usize>(&self, w: &mut Work<W>, consts: Option<&[[f64; W]]>, t0: f64) -> Result<(), CoreError> {
        w.r[0] = splat(t0);
        match consts {
            Some(c) => {
                if c.len() != self.const_regs.len() {
                    return Err(CoreError::Input(format!(
                        "{} constants given, the model has {}",
                        c.len(),
                        self.const_regs.len()
                    )));
                }
                for (i, &reg) in self.const_regs.iter().enumerate() {
                    w.r[reg as usize] = c[i];
                }
            }
            None => {
                for (i, &reg) in self.const_regs.iter().enumerate() {
                    w.r[reg as usize] = splat(self.const_default[i]);
                }
            }
        }
        for (i, &reg) in self.discrete_regs.iter().enumerate() {
            w.r[reg as usize] = splat(self.discrete_default[i]);
        }
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = splat(self.state_default[i]);
        }
        lanes::eval::<W>(&self.init_tape, &mut w.r);
        lanes::eval::<W>(&self.const_tape, &mut w.r);
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.y[i] = w.r[reg as usize];
        }
        Ok(())
    }

    /// All assignments at the current time and states (after the start or an event).
    pub(crate) fn refresh<const W: usize>(&self, w: &mut Work<W>) {
        lanes::eval::<W>(&self.all_tape, &mut w.r);
        lanes::eval::<W>(&self.const_tape, &mut w.r);
    }

    /// Rates of every state at the current registers (for the first step size).
    pub(crate) fn rates<const W: usize>(&self, w: &mut Work<W>) -> Vec<[f64; W]> {
        lanes::eval::<W>(&self.time_tape, &mut w.r);
        let mut f = vec![[0.0; W]; self.n_states()];
        for blk in &self.blocks {
            lanes::eval::<W>(&blk.inner_val, &mut w.r);
            for (k, &s) in blk.states.iter().enumerate() {
                f[s] = w.r[blk.freg[k] as usize];
            }
            lanes::eval::<W>(&blk.post, &mut w.r);
        }
        f
    }

    /// One SDIRK step from `t` (states `w.y`) with step `h`. On return the state registers hold the new states
    /// and every assignment is evaluated at `t + h`; returns the error per lane (in units of the tolerance), or
    /// Err(lanes) where Newton failed.
    /// Evaluate block `bi`'s Jacobian at the current registers and factor `I - g J` per lane.
    pub(crate) fn factor<const W: usize>(&self, w: &mut Work<W>, bi: usize, g: f64) -> Result<(), [bool; W]> {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        let r = self.factor_inner(w, bi, g);
        #[cfg(not(target_arch = "wasm32"))]
        {
            w.factor_secs += t0.elapsed().as_secs_f64();
        }
        r
    }

    fn factor_inner<const W: usize>(&self, w: &mut Work<W>, bi: usize, g: f64) -> Result<(), [bool; W]> {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        lanes::eval::<W>(&blk.inner_jac, &mut w.r);
        w.jac_evals += 1;
        w.have[bi] = true;
        w.g_fact[bi] = g;
        w.age[bi] = 0;
        match &blk.sparse {
            None => {
                let m = &mut w.lu[bi];
                for v in m.iter_mut() {
                    *v = [0.0; W];
                }
                for i in 0..n {
                    m[i * n + i] = [1.0; W];
                }
                for (e, &(i, j)) in blk.jent.iter().enumerate() {
                    let jv = w.r[blk.jreg[e] as usize];
                    let x = &mut m[i as usize * n + j as usize];
                    for q in 0..W {
                        x[q] -= g * jv[q];
                    }
                }
                let ok = lanes::factor::<W>(n, m, &mut w.piv[bi]);
                if ok.iter().all(|&o| o) {
                    Ok(())
                } else {
                    Err(ok.map(|o| !o))
                }
            }
            Some(sp) => {
                let nnz = sp.pattern.row_idx().len();
                let mut bad = [false; W];
                for q in 0..W {
                    let vals = &mut w.vals[..nnz];
                    vals.fill(0.0);
                    for &d in &sp.diag_slot {
                        vals[d] = 1.0;
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        vals[slot] -= g * w.r[blk.jreg[e] as usize][q];
                    }
                    let mat = faer::sparse::SparseColMatRef::new(sp.pattern.as_ref(), vals);
                    match faer::sparse::linalg::solvers::Lu::try_new_with_symbolic(sp.symbolic.clone(), mat) {
                        Ok(lu) => w.splu[bi][q] = Some(lu),
                        Err(_) => {
                            w.splu[bi][q] = None;
                            bad[q] = true;
                        }
                    }
                }
                if bad.iter().any(|&b| b) {
                    Err(bad)
                } else {
                    Ok(())
                }
            }
        }
    }

    /// Solve with block `bi`'s factors; `w.rhs[..n]` becomes the solution.
    pub(crate) fn solve_block<const W: usize>(&self, w: &mut Work<W>, bi: usize) {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        match &blk.sparse {
            None => lanes::lu_solve::<W>(n, &w.lu[bi], &w.piv[bi], &mut w.rhs[..n]),
            Some(_) => {
                use faer::linalg::solvers::Solve;
                for q in 0..W {
                    for i in 0..n {
                        w.col[i] = w.rhs[i][q];
                    }
                    let lu = w.splu[bi][q].as_ref().expect("factored");
                    lu.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut w.col[..n], n, 1));
                    for i in 0..n {
                        w.rhs[i][q] = w.col[i];
                    }
                }
            }
        }
    }

    fn try_step<const W: usize>(&self, w: &mut Work<W>, t: f64, h: f64, o: &SimOptions) -> Result<[f64; W], [bool; W]> {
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
            lanes::eval::<W>(&self.time_tape, &mut w.r);
            for i in 0..ns {
                let mut acc = w.y[i];
                for l in 0..s {
                    let a = h * A[s][l];
                    let kl = w.k[l][i];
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
                        let kp = w.k[s - 1][st];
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
                    lanes::eval::<W>(&blk.inner_val, &mut w.r);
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
                        // theta / (1 - theta) times the last correction (Hairer & Wanner, IV.8)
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
                lanes::eval::<W>(&blk.post, &mut w.r);
            }
            let ig = 1.0 / g;
            for i in 0..ns {
                let yv = w.r[self.state_regs[i] as usize];
                let rv = w.rr[i];
                let mut kk = [0.0; W];
                for q in 0..W {
                    kk[q] = (yv[q] - rv[q]) * ig;
                }
                w.k[s][i] = kk;
            }
        }
        // error estimate
        let mut e2 = [0.0f64; W];
        for i in 0..ns {
            let yn = w.r[self.state_regs[i] as usize];
            for q in 0..W {
                let mut e = 0.0;
                for s in 0..NS {
                    e += (A[NS - 1][s] - BH[s]) * w.k[s][i][q];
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

    /// Simulate `W` parameter sets (one per lane) and return the selections at the output `times` (sorted, at or
    /// after `opts.t0`). `consts`: the constants per lane in `const_ids` order (None: the model's values).
    pub fn simulate<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        self.simulate_changes::<W>(consts, &[], times, selections, o)
    }

    /// [`Compiled::simulate`] with timed changes of constants: `changes[k] = (time, [(constant index, value per
    /// lane)])`, sorted by time, after `opts.t0`. At a change the integration stops, the constants take their new
    /// values, every assignment is evaluated again, and the outputs at that time show the new values (as a
    /// segment-wise run of an SBML engine does).
    ///
    /// A lane whose solve fails is reported in `lane_errors` and the batch is solved again with that lane replaced
    /// by a copy of a lane that has not failed; a copy does not change the shared step control, so the other lanes'
    /// results are those of the batch without the failed set. The failed lane's values are NaN. Err only when every
    /// lane fails or the input is invalid.
    pub fn simulate_changes<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        let mut c: Vec<[f64; W]> = match consts {
            Some(c) => c.to_vec(),
            None => self.const_default.iter().map(|&v| [v; W]).collect(),
        };
        let mut ch: Vec<(f64, Vec<(usize, [f64; W])>)> = changes.to_vec();
        let mut errors: Vec<Option<String>> = vec![None; W];
        loop {
            match self.simulate_batch::<W>(Some(&c), &ch, times, selections, o) {
                Ok(mut r) => {
                    for (q, e) in errors.iter().enumerate() {
                        if e.is_some() {
                            for row in r.values.iter_mut() {
                                for v in row.iter_mut() {
                                    v[q] = f64::NAN;
                                }
                            }
                        }
                    }
                    r.lane_errors = errors;
                    return Ok(r);
                }
                Err(CoreError::SolveFailed { lane: Some(q), reason, time }) if W > 1 && errors[q].is_none() => {
                    errors[q] = Some(format!("solve failed at t = {time}: {reason}"));
                    let Some(good) = (0..W).find(|&k| errors[k].is_none()) else {
                        return Err(CoreError::SolveFailed { lane: Some(q), reason, time });
                    };
                    for v in c.iter_mut() {
                        v[q] = v[good];
                    }
                    for (_, list) in ch.iter_mut() {
                        for (_, v) in list.iter_mut() {
                            v[q] = v[good];
                        }
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn simulate_batch<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        if changes.windows(2).any(|p| p[1].0 < p[0].0) || changes.iter().any(|c| !(c.0 > o.t0)) {
            return Err(CoreError::Input("timed changes must be sorted and after t0".into()));
        }
        if changes.iter().flat_map(|c| &c.1).any(|&(i, _)| i >= self.const_regs.len()) {
            return Err(CoreError::Input("timed change of an unknown constant".into()));
        }
        let mut w = self.work::<W>();
        let t0 = o.t0;
        if times.windows(2).any(|p| p[1] < p[0]) || times.first().is_some_and(|&t| t < t0) {
            return Err(CoreError::Input("output times must be sorted and not before t0".into()));
        }
        self.start(&mut w, consts, t0)?;
        let mut steady_info = None;
        if let Some(spec) = &self.steady {
            let info = self.rest_state(&mut w, spec.t_hold, spec.tol);
            if let Some(q) = info.accepted.iter().position(|&a| !a) {
                return Err(CoreError::SolveFailed {
                    lane: Some(q),
                    reason: format!(
                        "no accepted steady state (initial_condition_policy steady_state_all): {}",
                        info.reason[q].clone().unwrap_or_default()
                    ),
                    time: spec.t_hold,
                });
            }
            steady_info = Some(info);
        }
        // event times per lane
        let mut ev_time: Vec<[f64; W]> = Vec::with_capacity(self.events.len());
        for ev in &self.events {
            lanes::eval::<W>(&ev.time_tape, &mut w.r);
            ev_time.push(w.r[ev.time_reg as usize]);
        }
        let tend = times.last().copied().unwrap_or(t0);
        let mut stops: Vec<f64> = times.iter().copied().filter(|&t| t > t0).collect();
        stops.extend(self.breakpoints.iter().copied().filter(|&t| t > t0 && t < tend));
        for (e, ev) in self.events.iter().enumerate() {
            if ev.kind == TriggerKind::Rising {
                for q in 0..W {
                    let te = ev_time[e][q];
                    if te.is_finite() && te > t0 && te <= tend {
                        stops.push(te);
                    }
                }
            }
        }
        stops.extend(changes.iter().map(|c| c.0).filter(|&t| t <= tend));
        stops.sort_by(|a, b| a.partial_cmp(b).unwrap());
        stops.dedup();
        let mut next_change = 0;

        let mut res = SimResult { times: times.to_vec(), values: Vec::with_capacity(times.len()), steps: 0,
            rejected: 0, newton_failures: 0, jac_evals: 0, newton_iters: 0, factor_secs: 0.0, steady: steady_info.clone(), lane_errors: vec![None; W], step_log: Vec::new(), step_y: Vec::new(), step_stages: Vec::new() };
        let mut fired = vec![[false; W]; self.events.len()];
        // events at t0: a trigger true at t0 fires only when its initial value is false
        self.events_at(&mut w, t0, &ev_time, &mut fired, true);
        let mut next_out = 0;
        let record = |w: &Work<W>, res: &mut SimResult<W>| {
            res.values.push(selections.iter().map(|&reg| w.r[reg as usize]).collect());
        };
        while next_out < times.len() && times[next_out] <= t0 {
            record(&w, &mut res);
            next_out += 1;
        }
        if next_out == times.len() {
            return Ok(res);
        }
        // first step
        let mut h = match o.h0 {
            Some(h) => h,
            None => {
                let f = self.rates(&mut w);
                let ns = self.n_states().max(1);
                let (mut d0, mut d1) = (0.0f64, 0.0f64);
                for i in 0..self.n_states() {
                    for q in 0..W {
                        let sc = o.atol + o.rtol * w.y[i][q].abs();
                        d0 = d0.max((w.y[i][q] / sc).abs());
                        d1 = d1.max((f[i][q] / sc).abs());
                    }
                }
                let _ = ns;
                if d0 < 1e-5 || d1 < 1e-5 || !d1.is_finite() {
                    1e-6
                } else {
                    (0.01 * d0 / d1).clamp(1e-10, 1.0)
                }
            }
        };
        let tab = o.method.tableau();
        crate::rk::check(o.method, tab.as_ref(), &o.controller)?;
        let Some(tab) = tab else {
            // hard stops: knots, events, changes and the end (outputs come from the method's interpolant if it has one)
            let mut hard: Vec<f64> = self.breakpoints.iter().copied().filter(|&t| t > t0 && t < tend).collect();
            for (e, ev) in self.events.iter().enumerate() {
                if ev.kind == TriggerKind::Rising {
                    for q in 0..W {
                        let te = ev_time[e][q];
                        if te.is_finite() && te > t0 && te <= tend {
                            hard.push(te);
                        }
                    }
                }
            }
            hard.extend(changes.iter().map(|c| c.0).filter(|&t| t <= tend));
            hard.push(tend);
            hard.sort_by(|a, b| a.partial_cmp(b).unwrap());
            hard.dedup();
            if o.record_states > 0 {
                res.step_y.push((0, w.y.clone()));
            }
            let mut ctx = crate::multistep::Ctx {
                times,
                selections,
                stops: &stops,
                hard,
                changes,
                ev_time: &ev_time,
                fired: &mut fired,
                next_out,
                h0: h,
                next_change: 0,
            };
            match o.method {
                crate::rk::Method::Radau5 => self.integrate_radau(&mut w, o, &mut ctx, &mut res)?,
                crate::rk::Method::Bdf => self.integrate_bdf(&mut w, o, &mut ctx, &mut res)?,
                crate::rk::Method::Lsoda => self.integrate_lsoda(&mut w, o, &mut ctx, &mut res)?,
                _ => unreachable!(),
            }
            res.jac_evals = w.jac_evals;
            res.newton_iters = w.newton_iters;
            res.factor_secs = w.factor_secs;
            return Ok(res);
        };
        let ctl = o.controller;
        if let Some(hc) = ctl.constant {
            h = hc;
        }
        if let Some(dm) = ctl.dtmax {
            h = h.min(dm);
        }
        let mut prev_err = [1.0f64; 2];
        let mut t = t0;
        let mut last_rejected = false;
        for &stop in &stops {
            while t < stop {
                let hmin = 1e-13 * t.abs().max(1.0);
                let mut hh = h;
                let mut last = false;
                if t + hh >= stop * (1.0 - 1e-14) || t + hh >= stop {
                    hh = stop - t;
                    last = true;
                } else if t + 2.0 * hh > stop {
                    hh = (stop - t) / 2.0;
                }
                if res.steps + res.rejected > o.max_steps {
                    return Err(CoreError::SolveFailed { lane: None, reason: "too many steps".into(), time: t });
                }
                if o.record_stages && !o.legacy_sdirk4 && w.stage_save.is_none() {
                    w.stage_save = Some(vec![vec![[0.0; W]; self.n_states()]; tab.s]);
                }
                let step = if o.legacy_sdirk4 { self.try_step(&mut w, t, hh, o) } else { self.try_step_rk(&mut w, t, hh, o, &tab) };
                match step {
                    Err(bad) => {
                        res.newton_failures += 1;
                        res.rejected += 1;
                        h = hh * 0.25;
                        last_rejected = true;
                        if h < hmin || ctl.constant.is_some() {
                            let lane = bad.iter().position(|&b| b);
                            return Err(CoreError::SolveFailed {
                                lane,
                                reason: "Newton failed at the smallest step".into(),
                                time: t,
                            });
                        }
                    }
                    Ok(err) => {
                        let em = if ctl.constant.is_some() { 0.0 } else { err.iter().copied().fold(0.0f64, f64::max) };
                        let accept = em <= 1.0;
                        let mut fac = if ctl.constant.is_some() {
                            1.0
                        } else {
                            ctl.factor(em, prev_err, accept, last_rejected, tab.err_order)
                        };
                        if accept {
                            if o.record_states > 0 && res.steps % o.record_states == 0 {
                                res.step_y.push((res.steps, w.y.clone()));
                            }
                            for i in 0..self.n_states() {
                                w.y[i] = w.r[self.state_regs[i] as usize];
                            }
                            if o.record_steps {
                                res.step_log.push((t, hh));
                            }
                            if let Some(sv) = w.stage_save.as_ref().filter(|_| o.record_stages) {
                                // the stages, then the step's end state (before any event at the step's end)
                                let mut st = sv.clone();
                                st.push(w.y.clone());
                                res.step_stages.push(st);
                            }
                            t = if last { stop } else { t + hh };
                            res.steps += 1;
                            if ctl.constant.is_none() {
                                prev_err = [if em > 0.0 && em.is_finite() { em } else { 1.0 }, prev_err[0]];
                            }
                            let _ = &mut fac;
                            last_rejected = false;
                            h = if let Some(hc) = ctl.constant {
                                hc
                            } else if last && fac >= 1.0 {
                                h.max(hh * fac)
                            } else {
                                hh * fac
                            };
                            if let Some(dm) = ctl.dtmax {
                                h = h.min(dm);
                            }
                        } else {
                            res.rejected += 1;
                            h = hh * fac;
                            last_rejected = true;
                            if h < hmin {
                                let lane = err.iter().position(|&e| e > 1.0);
                                return Err(CoreError::SolveFailed {
                                    lane,
                                    reason: "step size below its minimum (error test)".into(),
                                    time: t,
                                });
                            }
                        }
                    }
                }
            }
            self.at_stop(&mut w, stop, changes, &mut next_change, &ev_time, &mut fired);
            while next_out < times.len() && times[next_out] <= stop {
                record(&w, &mut res);
                next_out += 1;
            }
        }
        if o.record_states > 0 {
            res.step_y.push((res.steps, w.y.clone()));
        }
        res.jac_evals = w.jac_evals;
        res.newton_iters = w.newton_iters;
        res.factor_secs = w.factor_secs;
        Ok(res)
    }

    /// At a stop (the registers hold the states at `stop` with their assignments): apply the timed changes due and
    /// fire the events due. Returns whether anything changed (a discontinuity: factors are dropped, `w.y` updated).
    pub(crate) fn at_stop<const W: usize>(
        &self,
        w: &mut Work<W>,
        stop: f64,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        next_change: &mut usize,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
    ) -> bool {
        w.r[0] = splat(stop);
        let mut changed = false;
        while *next_change < changes.len() && changes[*next_change].0 <= stop {
            for &(i, v) in &changes[*next_change].1 {
                w.r[self.const_regs[i] as usize] = v;
            }
            *next_change += 1;
            changed = true;
        }
        if changed {
            self.refresh(w);
            w.have.iter_mut().for_each(|v| *v = false);
        }
        if self.events_at(w, stop, ev_time, fired, false) {
            w.have.iter_mut().for_each(|v| *v = false);
            for i in 0..self.n_states() {
                w.y[i] = w.r[self.state_regs[i] as usize];
            }
            changed = true;
        }
        changed
    }

    /// Fire the events due at `t` (per lane); returns whether any fired. The registers then hold the new values
    /// with every assignment re-evaluated.
    fn events_at<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        at_start: bool,
    ) -> bool {
        if self.events.is_empty() {
            return false;
        }
        let mut any = false;
        let mut due: Vec<[bool; W]> = vec![[false; W]; self.events.len()];
        for (e, ev) in self.events.iter().enumerate() {
            for q in 0..W {
                let te = ev_time[e][q];
                let fire = if at_start {
                    let true_now = match ev.kind {
                        TriggerKind::Rising => te <= t,
                        TriggerKind::Falling => t < te,
                    };
                    true_now && !ev.initial_value
                } else {
                    ev.kind == TriggerKind::Rising && te == t
                };
                if fire && !fired[e][q] {
                    due[e][q] = true;
                    fired[e][q] = true;
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        // values of every due event from the state before any of them (use values from trigger time)
        let mut vals: Vec<Vec<[f64; W]>> = Vec::new();
        for ev in &self.events {
            lanes::eval::<W>(&ev.value_tape, &mut w.r);
            vals.push(ev.assign.iter().map(|&(_, v)| w.r[v as usize]).collect());
        }
        for (e, ev) in self.events.iter().enumerate() {
            for (k, &(target, _)) in ev.assign.iter().enumerate() {
                let mut cur = w.r[target as usize];
                for q in 0..W {
                    if due[e][q] {
                        cur[q] = vals[e][k][q];
                    }
                }
                w.r[target as usize] = cur;
            }
        }
        self.refresh(w);
        let _ = &self.events.iter().map(|e| &e.id).count();
        true
    }
}
