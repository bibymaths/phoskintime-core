//! Radau IIA (order 5) and the variable-order BDF/NDF method, after SciPy's `solve_ivp` (`radau.py`, `bdf.py`:
//! same constants, Newton tests and step/order control), on the core's lanes and blocks.
//!
//! Lanes share the step size (and BDF's order): every test takes the worst lane. Nonlinear systems are solved block
//! by block in topological order with the exact block Jacobians: Radau keeps one register file per stage, so a
//! block's stage equations see the earlier blocks' stage values; BDF's corrector `y = psi + c f(y)` is the same
//! block Newton as the SDIRK stages (factors of `I - c J`).
//!
//! Step-size control: of `SimOptions::controller` these two methods (and LSODA) take `dtmax` only (SciPy's
//! `max_step`); any other setting that differs from the default is refused (`check_controller`).
//!
//! Differences from SciPy, by design: the Jacobian is exact (no finite differences); Radau's error estimate solves
//! with the block-diagonal part of `MU_REAL / h - J` (each block's own Jacobian); the collocation Newton starts at
//! zero increments (SciPy: the previous step's collocation polynomial).

use pkt_model::error::CoreError;
use pkt_kernels::lanes;
use crate::rk::{Controller, Method};
use crate::solver::{Compiled, SimOptions, SimResult, SparseBlock, Work};
use crate::solver::EVENT_TOL;

/// SciPy radau.py
const C: [f64; 3] = [0.15505102572168222, 0.6449489742783178, 1.0];
const E: [f64; 3] = [-10.048809399827414, 1.382142733160748, -0.3333333333333333];
const MU_REAL: f64 = 3.637834252744496;
const MU_CRE: f64 = 2.6810828736277523;
const MU_CIM: f64 = -3.050430199247411;
const T: [[f64; 3]; 3] = [
    [0.09443876248897524, -0.1412552950209542, 0.03002919410514742],
    [0.2502131229653333, 0.20412935229379994, -0.3829421127572619],
    [1.0, 1.0, 0.0],
];
const TI: [[f64; 3]; 3] = [
    [4.178718591551904, 0.32768282076106237, 0.5233764454994495],
    [-4.178718591551904, -0.32768282076106237, 0.47662355450055044],
    [0.5028726349457868, -2.571926949855605, 0.5960392048282249],
];
const RADAU_NEWTON_MAXITER: usize = 6;
const BDF_NEWTON_MAXITER: usize = 4;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;
const MAX_ORDER: usize = 5;
/// SciPy bdf.py's kappa (NDF)
const KAPPA: [f64; MAX_ORDER + 1] = [0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0];

/// BDF's gamma_k = sum_{i <= k} 1 / i and alpha_k = (1 - kappa_k) gamma_k (SciPy bdf.py), shared by the run and
/// its forward sensitivities
pub(crate) fn bdf_gamma_alpha() -> ([f64; MAX_ORDER + 1], [f64; MAX_ORDER + 1]) {
    let mut gamma = [0.0f64; MAX_ORDER + 1];
    for i in 1..=MAX_ORDER {
        gamma[i] = gamma[i - 1] + 1.0 / i as f64;
    }
    let alpha = std::array::from_fn(|i| (1.0 - KAPPA[i]) * gamma[i]);
    (gamma, alpha)
}

/// One operation of a BDF run on its differences `D`, recorded for the forward sensitivities
/// (`SimOptions::record_stages`, into [`MsRecord::ops`] of [`SimResult::ms`]). An operation that carries a state
/// takes the next `n_states` entries of [`MsRecord::states`]. The sensitivities apply the same operations in the same order
/// to the tangents of `D`: the tangent of the run's discrete map with its step and order decisions held.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MsOp {
    /// `D[0] = y`, `D[1] = h f(t, y)` at the state it carries: the start, and a restart after a stop that changed
    /// the state
    Restart {
        /// the time of the restart
        t: f64,
        /// the step the restart starts with
        h: f64,
    },
    /// `D[..=order]` rescaled to a step `factor` times the current one (SciPy's `change_D`)
    Rescale {
        /// the highest difference rescaled
        order: usize,
        /// the new step over the current one
        factor: f64,
    },
    /// an accepted step to `t`: the corrector `y - c f(t, y) = ypred - psi` of `order`, carrying the new state
    Accept {
        /// the end of the step
        t: f64,
        /// the corrector's coefficient of f
        c: f64,
        /// the step's order
        order: usize,
    },
    /// an output at `to` from the interpolant of the step that ended at `t` (step `h`, `order`), carrying the
    /// interpolated state
    Interp {
        /// the output time
        to: f64,
        /// the end of the step whose interpolant is used
        t: f64,
        /// that step
        h: f64,
        /// its order
        order: usize,
    },
    /// LSODA: `z[0] = y`, `z[1] = h f(t, y)` at the state it carries, the higher rows zero: the start, and a
    /// restart after a stop that changed the state
    NordsieckRestart {
        /// the time of the restart
        t: f64,
        /// the step the restart starts with
        h: f64,
    },
    /// LSODA: `z[j] *= factor^j` for `j` in `1..=order` (a change of the step)
    NordsieckScale {
        /// the method's order
        order: usize,
        /// the new step over the current one
        factor: f64,
    },
    /// LSODA: an accepted step to `t`: predict by the Pascal matrix, correct `Y - h l0 f(t, Y) = ypred - l0 z1pred`
    /// (`l` of `order` in the Adams or BDF family), `z = zpred + l (Y - ypred) / l0`, carrying the new state
    NordsieckAccept {
        /// the end of the step
        t: f64,
        /// the step
        h: f64,
        /// the step's order
        order: usize,
        /// the BDF family (else Adams)
        bdf: bool,
    },
    /// LSODA: the order after an accepted step of `from`: one higher takes `z[from + 1] = l_from e / (from + 1)`
    /// from the step's correction `e`, one lower zeroes `z[from]`
    NordsieckOrder {
        /// the order of the step
        from: usize,
        /// the order from here on
        to: usize,
        /// the BDF family (else Adams) of the step
        bdf: bool,
    },
    /// LSODA: an output at `to` from the Nordsieck polynomial of the step that ended at `t`, carrying the value
    NordsieckInterp {
        /// the output time
        to: f64,
        /// the end of the step
        t: f64,
        /// its step
        h: f64,
        /// its order
        order: usize,
    },
    /// an output at `t` from the current state, carrying it
    At {
        /// the output time
        t: f64,
    },
    /// the run at a stop (events and changes at `t` follow), carrying the state before them
    Stop {
        /// the time of the stop
        t: f64,
    },
}

/// A BDF run's record ([`SimResult::ms`]): its operations on its differences, in order, and the states they carry
/// (`n_states` entries for each operation that carries one, in the operations' order)
#[derive(Clone, Debug, Default)]
pub struct MsRecord<const W: usize> {
    /// the operations, in run order
    pub ops: Vec<MsOp>,
    /// the states the operations carry, `n_states` entries each, in the operations' order
    pub states: Vec<[f64; W]>,
}

/// Whether the run records its operations now: asked for (`record_stages`) and not dropped
pub(crate) fn logs<const W: usize>(res: &SimResult<W>, o: &SimOptions) -> bool {
    o.record_stages && !res.record_truncated
}

/// Record an operation and the state it carries (when the run records them). Past `record_limit` numbers (with the
/// recorded states) the recording is dropped and the result marked `record_truncated`.
pub(crate) fn log_op<const W: usize>(res: &mut SimResult<W>, o: &SimOptions, op: MsOp, y: &[[f64; W]]) {
    if !logs(res, o) {
        return;
    }
    let rec = res.ms.get_or_insert_with(Default::default);
    rec.ops.push(op);
    rec.states.extend_from_slice(y);
    if o.record_limit > 0 && (rec.states.len() + res.step_y.len() * y.len()) * W > o.record_limit {
        res.record_truncated = true;
        res.ms = None;
        res.step_y = Vec::new();
        res.step_log = Vec::new();
    }
}

/// [`change_d`], recorded ([`MsOp::Rescale`]) when the run records its operations
fn rescale<const W: usize>(d: &mut [Vec<[f64; W]>], order: usize, factor: f64, res: &mut SimResult<W>, o: &SimOptions) {
    change_d(d, order, factor);
    if logs(res, o) {
        res.ms.get_or_insert_with(Default::default).ops.push(MsOp::Rescale { order, factor });
    }
}

/// The controller of Radau5, BDF and LSODA: `dtmax` (positive; infinity is no limit) is honoured; every other
/// setting that differs from [`Controller::default`] belongs to the Runge-Kutta controller and is refused.
pub(crate) fn check_controller(method: Method, c: &Controller) -> Result<(), CoreError> {
    let d = Controller::default();
    let refused: Vec<&str> = [
        ("pcoeff", c.pcoeff != d.pcoeff),
        ("icoeff", c.icoeff != d.icoeff),
        ("dcoeff", c.dcoeff != d.dcoeff),
        ("safety", c.safety != d.safety),
        ("factormin", c.factormin != d.factormin),
        ("factormax", c.factormax != d.factormax),
        ("no_shrink_on_accept", c.no_shrink_on_accept != d.no_shrink_on_accept),
        ("constant", c.constant.is_some()),
    ]
    .iter()
    .filter(|s| s.1)
    .map(|s| s.0)
    .collect();
    if !refused.is_empty() {
        return Err(CoreError::Input(format!(
            "method {} does not take controller.{}: only controller.dtmax applies to it",
            method.name(),
            refused.join(", controller.")
        )));
    }
    if let Some(h) = c.dtmax {
        if h.is_nan() || h <= 0.0 {
            return Err(CoreError::Input(format!("controller.dtmax {h} must be positive (method {})", method.name())));
        }
    }
    Ok(())
}

/// What the integrators share with the driver.
pub(crate) struct Ctx<'a, const W: usize> {
    pub times: &'a [f64],
    pub selections: &'a [u32],
    /// every stop (outputs, knots, events, changes)
    pub stops: &'a [f64],
    /// stops where the solution may not be smooth (knots, events, changes) and the end
    pub hard: Vec<f64>,
    pub changes: &'a [(f64, Vec<(usize, [f64; W])>)],
    pub ev_time: &'a [[f64; W]],
    pub fired: &'a mut [[bool; W]],
    /// the state events' truths (empty without state events; BDF only)
    pub(crate) events: &'a mut crate::solver::EventRun<W>,
    pub next_out: usize,
    pub h0: f64,
    pub next_change: usize,
}

/// The lane with the largest value (a NaN counts as the largest): the lane that forced a rejection, reported when
/// the step size falls below its minimum, so that `simulate_changes` solves the batch again without it.
pub(crate) fn worst_lane<const W: usize>(v: &[f64; W]) -> usize {
    let key = |x: f64| if x.is_nan() { f64::INFINITY } else { x };
    (0..W).fold(0, |b, q| if key(v[q]) > key(v[b]) { q } else { b })
}

fn newton_tol(rtol: f64) -> f64 {
    (10.0 * f64::EPSILON / rtol).max(0.03f64.min(rtol.sqrt()))
}

/// Record the lane that limited a step at its error test (a rejection's cause, or the largest error of an accepted
/// step): named for the current stop interval (`culprit`) and counted over the run (`limits`), once per attempt.
#[inline]
pub(crate) fn limited_by<const W: usize>(culprit: &mut Option<usize>, limits: &mut [usize; W], lane: Option<usize>) {
    *culprit = lane;
    if let Some(q) = lane {
        limits[q] += 1;
    }
}

/// Count one failed attempt (a factorization or Newton failure) for the lane named last in it: the Newton loops
/// only name their worst lane, an attempt adds one count however many blocks and iterations it ran (a block whose
/// lanes are identical would otherwise outvote the lane the steps are spent on).
#[inline]
pub(crate) fn count_attempt<const W: usize>(limits: &mut [usize; W], culprit: Option<usize>) {
    if let Some(q) = culprit {
        limits[q] += 1;
    }
}

/// The lane that limited the most steps (the lowest such lane on a tie; None if no step was limited by a lane):
/// the lanes share one step size, so it is the one the run's steps were spent on. Named when the run exceeds
/// `max_steps`, so that `simulate_changes` solves the batch again without it.
pub(crate) fn most_limiting<const W: usize>(limits: &[usize; W]) -> Option<usize> {
    let q = (0..W).fold(0, |b, q| if limits[q] > limits[b] { q } else { b });
    (W > 0 && limits[q] > 0).then_some(q)
}

pub(crate) fn too_many<const W: usize>(res: &SimResult<W>, o: &SimOptions, t: f64, limits: &[usize; W]) -> Result<(), CoreError> {
    if res.steps + res.rejected > o.max_steps {
        return Err(CoreError::SolveFailed { lane: most_limiting(limits), reason: "too many steps".into(), time: t });
    }
    Ok(())
}

/// Per-lane LU of a shifted block matrix: dense (lane-wise kernels) or one faer sparse LU per lane.
pub(crate) struct ShiftLu<const W: usize> {
    n: usize,
    lu: Vec<[f64; W]>,
    piv: Vec<[f64; W]>,
    sp: Option<SparseBlock>,
    splu: Vec<Option<faer::sparse::linalg::solvers::Lu<usize, f64>>>,
    /// a simplicial sparse block's lane factors, with their matrix values and scratch
    batch: crate::solver::splu::SpLanes<W>,
    vals: Vec<[f64; W]>,
    mem: Option<faer::dyn_stack::MemBuffer>,
}

impl<const W: usize> ShiftLu<W> {
    /// `entries`: (row, col) of the matrix's structural non-zeros other than the diagonal
    pub(crate) fn new(n: usize, entries: &[(u32, u32)], dense: bool) -> Result<Self, CoreError> {
        Ok(ShiftLu {
            n,
            lu: if dense { vec![[0.0; W]; n * n] } else { vec![] },
            piv: if dense { vec![[0.0; W]; n] } else { vec![] },
            sp: if dense { None } else { Some(SparseBlock::new(n, entries)?) },
            splu: (0..W).map(|_| None).collect(),
            batch: Default::default(),
            vals: vec![],
            mem: None,
        })
    }

    /// Factor the matrix with diagonal `diag[i]` (same for all lanes) plus `vals[e]` at `entries[e]`. Always inline:
    /// the sensitivity sweep calls it per block and stage from its AVX2 instance, where an out-of-line call ran
    /// the 1- and 2-state factorisations as SSE2 code behind a call (the same operations either way).
    #[inline(always)]
    pub(crate) fn factor(&mut self, entries: &[(u32, u32)], diag: &[f64], vals: &[[f64; W]], scratch: &mut Vec<f64>) -> [bool; W] {
        // the dense path inline, with n a constant for the common block sizes (the same operations in the same
        // order: the same bits); the sparse one out of line
        match (&self.sp, self.n) {
            (None, 1) => self.factor_dense::<1>(entries, diag, vals),
            (None, 2) => self.factor_dense::<2>(entries, diag, vals),
            (None, _) => self.factor_dense::<0>(entries, diag, vals),
            (Some(_), _) => self.factor_sparse(entries, diag, vals, scratch),
        }
    }

    /// The dense path of [`Self::factor`]; `N` the size when known (else 0).
    #[inline(always)]
    fn factor_dense<const N: usize>(&mut self, entries: &[(u32, u32)], diag: &[f64], vals: &[[f64; W]]) -> [bool; W] {
        let n = if N > 0 { N } else { self.n };
        let lu = &mut self.lu[..n * n];
        for v in lu.iter_mut() {
            *v = [0.0; W];
        }
        for i in 0..n {
            lu[i * n + i] = [diag[i]; W];
        }
        debug_assert_eq!(entries.len(), vals.len(), "one value per entry");
        for (&(i, j), v) in entries.iter().zip(vals) {
            let x = &mut lu[i as usize * n + j as usize];
            for q in 0..W {
                x[q] += v[q];
            }
        }
        lanes::factor::<W>(n, lu, &mut self.piv[..n])
    }

    /// The sparse path of [`Self::factor`].
    #[inline(never)]
    fn factor_sparse(&mut self, entries: &[(u32, u32)], diag: &[f64], vals: &[[f64; W]], scratch: &mut Vec<f64>) -> [bool; W] {
        let _ = entries;
        match &self.sp {
            None => unreachable!("factor_sparse on a dense block"),
            Some(sp) => {
                let nnz = sp.pattern.row_idx().len();
                if let Some(ss) = &sp.simplicial {
                    self.vals.clear();
                    self.vals.resize(nnz, [0.0; W]);
                    for (i, &d) in sp.diag_slot.iter().enumerate() {
                        for x in &mut self.vals[d] {
                            *x += diag[i];
                        }
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        let x = &mut self.vals[slot];
                        for q in 0..W {
                            x[q] += vals[e][q];
                        }
                    }
                    let mem = self.mem.get_or_insert_with(|| faer::dyn_stack::MemBuffer::new(ss.scratch()));
                    let bad = self.batch.factor(ss, sp.pattern.as_ref(), &self.vals, [true; W], mem);
                    return bad.map(|b| !b);
                }
                scratch.resize(nnz.max(scratch.len()), 0.0);
                let mut ok = [true; W];
                for q in 0..W {
                    let v = &mut scratch[..nnz];
                    v.fill(0.0);
                    for (i, &d) in sp.diag_slot.iter().enumerate() {
                        v[d] += diag[i];
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        v[slot] += vals[e][q];
                    }
                    let mat = faer::sparse::SparseColMatRef::new(sp.pattern.as_ref(), v);
                    match faer::sparse::linalg::solvers::Lu::try_new_with_symbolic(sp.symbolic.clone(), mat) {
                        Ok(lu) => self.splu[q] = Some(lu),
                        Err(_) => {
                            self.splu[q] = None;
                            ok[q] = false;
                        }
                    }
                }
                ok
            }
        }
    }

    pub(crate) fn solve(&mut self, rhs: &mut [[f64; W]], col: &mut Vec<f64>) {
        let n = self.n;
        match &self.sp {
            None => lanes::lu_solve::<W>(n, &self.lu, &self.piv, &mut rhs[..n]),
            Some(sp) => {
                use faer::linalg::solvers::Solve;
                if let Some(ss) = &sp.simplicial {
                    for q in (0..W).filter(|&q| !self.batch.has(q)) {
                        for r in rhs.iter_mut().take(n) {
                            r[q] = f64::NAN;
                        }
                    }
                    self.batch.solve(ss, &mut rhs[..n]);
                    return;
                }
                col.resize(n.max(col.len()), 0.0);
                for q in 0..W {
                    let Some(lu) = self.splu[q].as_ref() else {
                        for r in rhs.iter_mut().take(n) {
                            r[q] = f64::NAN;
                        }
                        continue;
                    };
                    for i in 0..n {
                        col[i] = rhs[i][q];
                    }
                    lu.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut col[..n], n, 1));
                    for i in 0..n {
                        rhs[i][q] = col[i];
                    }
                }
            }
        }
    }
}

impl ShiftLu<1> {
    /// Solve with this one factorisation for V right-hand sides on the lanes (bit-identical to a `ShiftLu<V>`
    /// whose lanes all hold the same matrix). Always inline, into the sweep's AVX2 instance (see `factor`).
    #[inline(always)]
    pub(crate) fn solve_bcast<const V: usize>(&self, rhs: &mut [[f64; V]], col: &mut Vec<f64>) {
        match &self.sp {
            // inline (lu_solve_bcast unrolls the common sizes)
            None => pkt_linalg::linalg::lu_solve_bcast::<V>(self.n, &self.lu, &self.piv, &mut rhs[..self.n]),
            Some(_) => self.solve_bcast_sparse(rhs, col),
        }
    }

    #[inline(never)]
    fn solve_bcast_sparse<const V: usize>(&self, rhs: &mut [[f64; V]], col: &mut Vec<f64>) {
        let n = self.n;
        match &self.sp {
            None => unreachable!("solve_bcast_sparse on a dense block"),
            Some(sp) => {
                use faer::linalg::solvers::Solve;
                if let Some(ss) = &sp.simplicial {
                    if !self.batch.solve_bcast::<V>(ss, &mut rhs[..n], col) {
                        for r in rhs.iter_mut().take(n) {
                            *r = [f64::NAN; V];
                        }
                    }
                    return;
                }
                col.resize(n.max(col.len()), 0.0);
                for q in 0..V {
                    let Some(lu) = self.splu[0].as_ref() else {
                        for r in rhs.iter_mut().take(n) {
                            r[q] = f64::NAN;
                        }
                        continue;
                    };
                    for i in 0..n {
                        col[i] = rhs[i][q];
                    }
                    lu.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut col[..n], n, 1));
                    for i in 0..n {
                        rhs[i][q] = col[i];
                    }
                }
            }
        }
    }
}

struct RadauBlock<const W: usize> {
    /// -J entries (the block's Jacobian, negated) at the last Jacobian evaluation
    neg_j: Vec<[f64; W]>,
    real: ShiftLu<W>,
    cplx: ShiftLu<W>,
    /// entries of the 2n x 2n real form of the complex matrix
    cent: Vec<(u32, u32)>,
    cvals: Vec<[f64; W]>,
}

impl Compiled {
    fn record_now<const W: usize>(&self, w: &Work<W>, ctx: &Ctx<W>, res: &mut SimResult<W>) {
        res.values.push(ctx.selections.iter().map(|&reg| w.r[reg as usize]).collect());
    }

    fn hard_stop_at<const W: usize>(&self, w: &mut Work<W>, ctx: &mut Ctx<W>, stop: f64) -> bool {
        self.at_stop(w, stop, ctx.changes, &mut ctx.next_change, ctx.ev_time, ctx.fired)
    }

    fn radau_blocks<const W: usize>(&self) -> Result<Vec<RadauBlock<W>>, CoreError> {
        self.blocks
            .iter()
            .map(|blk| {
                let n = blk.states.len();
                let dense = n <= crate::solver::DENSE_MAX;
                let n32 = n as u32;
                let mut cent: Vec<(u32, u32)> = blk.jent.clone();
                cent.extend(blk.jent.iter().map(|&(i, j)| (i + n32, j + n32)));
                cent.extend((0..n32).map(|i| (i, i + n32)));
                cent.extend((0..n32).map(|i| (i + n32, i)));
                Ok(RadauBlock {
                    neg_j: vec![[0.0; W]; blk.jent.len()],
                    real: ShiftLu::new(n, &blk.jent, dense)?,
                    cplx: ShiftLu::new(2 * n, &cent, 2 * n <= 2 * crate::solver::DENSE_MAX)?,
                    cvals: vec![[0.0; W]; cent.len()],
                    cent,
                })
            })
            .collect()
    }

    /// Radau IIA (5), SciPy's algorithm.
    pub(crate) fn integrate_radau<const W: usize>(
        &self,
        w: &mut Work<W>,
        o: &SimOptions,
        ctx: &mut Ctx<W>,
        res: &mut SimResult<W>,
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        // the differential variables, which the error test is over
        let nd = ns - self.algebraic.iter().filter(|&&a| a).count();
        let mut rb = self.radau_blocks::<W>()?;
        let nb = self.max_block;
        let tol = newton_tol(o.rtol);
        let mut r3: [Vec<[f64; W]>; 3] = [w.r.clone(), w.r.clone(), w.r.clone()];
        let mut z = vec![[[0.0f64; W]; 3]; ns]; // increments Z_i of every state
        let mut wv = vec![[[0.0f64; W]; 3]; nb]; // transformed W of the current block
        let mut f = [vec![[0.0f64; W]; nb], vec![[0.0f64; W]; nb], vec![[0.0f64; W]; nb]];
        let mut rre = vec![[0.0f64; W]; 2 * nb];
        let mut rr1 = vec![[0.0f64; W]; nb];
        let mut scratch = vec![];
        let mut col = vec![];
        let dtmax = o.controller.dtmax.unwrap_or(f64::INFINITY);
        let mut h_abs = ctx.h0;
        let mut h_old: Option<f64> = None;
        let mut err_old: Option<f64> = None;
        let mut jac_current;
        let mut lu_h = f64::NAN;
        let mut t = o.t0;
        let stops: Vec<f64> = ctx.stops.to_vec();
        // the block Jacobians at the current registers
        let eval_jac = |c: &Compiled, w: &mut Work<W>, rb: &mut Vec<RadauBlock<W>>| {
            for (bi, blk) in c.blocks.iter().enumerate() {
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
                for (e, &reg) in blk.jreg.iter().enumerate() {
                    let v = w.r[reg as usize];
                    rb[bi].neg_j[e] = v.map(|x| -x);
                }
            }
            w.jac_evals += 1;
        };
        eval_jac(self, w, &mut rb);
        jac_current = true;
        // the lane that limited the step size last in this stop interval (a rejection's cause, or the largest error
        // of an accepted step): named when the step size falls below its minimum
        let mut culprit: Option<usize>;
        let mut limits = [0usize; W];
        for &stop in &stops {
            // a lane named for this interval only (never one from an earlier interval)
            culprit = None;
            while t < stop {
                too_many(res, o, t, &limits)?;
                if stop - t <= 1e-13 * t.abs().max(1.0) {
                    // a gap below the smallest step (stops one ulp apart, e.g. per-lane event times): moved onto the
                    // stop; the state would change by about f * gap, below any tolerance. Not a failed solve
                    t = stop;
                    break;
                }
                let hmin = 1e-13 * t.abs().max(1.0);
                // SciPy's max_step: a clamped step also forgets the step-size predictor's history
                if h_abs > dtmax {
                    h_abs = dtmax;
                    h_old = None;
                    err_old = None;
                }
                let mut h = h_abs;
                let mut last = false;
                if t + h >= stop * (1.0 - 1e-14) || t + h >= stop {
                    h = stop - t;
                    last = true;
                } else if t + 2.0 * h > stop {
                    h = (stop - t) / 2.0;
                }
                // f(t, y) for the error estimate (registers at t, y)
                let f0 = self.rates(w);
                let mut rejected = false;
                let (err, n_iter, rate) = loop {
                    if h < hmin {
                        return Err(CoreError::SolveFailed {
                            lane: culprit,
                            reason: "Radau: step size below its minimum".into(),
                            time: t,
                        });
                    }
                    if lu_h != h {
                        #[cfg(not(target_arch = "wasm32"))]
                        let t0 = std::time::Instant::now();
                        let mut ok = true;
                        for (bi, blk) in self.blocks.iter().enumerate() {
                            let n = blk.states.len();
                            let b = &mut rb[bi];
                            // (an algebraic row has no identity part)
                            let dae = |i: usize, x: f64| if self.algebraic[blk.states[i % n]] { 0.0 } else { x };
                            let ar: Vec<f64> = (0..n).map(|i| dae(i, MU_REAL / h)).collect();
                            let fr = b.real.factor(&blk.jent, &ar, &b.neg_j, &mut scratch);
                            if let Some(q) = fr.iter().position(|&x| !x) {
                                culprit = Some(q);
                            }
                            ok &= fr.iter().all(|&x| x);
                            let ne = blk.jent.len();
                            for e in 0..ne {
                                b.cvals[e] = b.neg_j[e];
                                b.cvals[ne + e] = b.neg_j[e];
                            }
                            for i in 0..n {
                                b.cvals[2 * ne + i] = [dae(i, -MU_CIM / h); W];
                                b.cvals[2 * ne + n + i] = [dae(i, MU_CIM / h); W];
                            }
                            let ac: Vec<f64> = (0..2 * n).map(|i| dae(i, MU_CRE / h)).collect();
                            let fc = b.cplx.factor(&b.cent, &ac, &b.cvals, &mut scratch);
                            if let Some(q) = fc.iter().position(|&x| !x) {
                                culprit = Some(q);
                            }
                            ok &= fc.iter().all(|&x| x);
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            w.factor_secs += t0.elapsed().as_secs_f64();
                        }
                        lu_h = h;
                        if !ok {
                            count_attempt(&mut limits, culprit);
                            lu_h = f64::NAN;
                            h *= 0.5;
                            res.rejected += 1;
                            last = false;
                            continue;
                        }
                    }
                    // the collocation system, block by block
                    for i in 0..3 {
                        r3[i].copy_from_slice(&w.r);
                        r3[i][0] = [t + C[i] * h; W];
                        lanes::run::<W>(&self.time_tape, &mut r3[i]);
                    }
                    for zz in z.iter_mut() {
                        *zz = [[0.0; W]; 3];
                    }
                    let mut converged = true;
                    let mut n_iter_max = 0;
                    let mut rate_max = 0.0f64;
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        let n = blk.states.len();
                        for k in 0..n {
                            wv[k] = [[0.0; W]; 3];
                        }
                        // a rule's residual is rounding noise once solved: the corrections then stop shrinking
                        let rules = blk.states.iter().any(|&st| self.algebraic[st]);
                        let mut old: Option<f64> = None;
                        let mut ok_block = false;
                        let mut rate = 0.0;
                        let mut k_it = 0;
                        for k in 0..RADAU_NEWTON_MAXITER {
                            k_it = k + 1;
                            w.newton_iters += 1;
                            let mut fin = [true; W];
                            for i in 0..3 {
                                for (kk, &st) in blk.states.iter().enumerate() {
                                    let y = w.y[st];
                                    let zi = z[st][i];
                                    r3[i][blk.sreg[kk] as usize] = std::array::from_fn(|q| y[q] + zi[q]);
                                }
                                lanes::run::<W>(&blk.inner_val, &mut r3[i]);
                                for kk in 0..n {
                                    f[i][kk] = r3[i][blk.freg[kk] as usize];
                                    for q in 0..W {
                                        fin[q] &= f[i][kk][q].is_finite();
                                    }
                                }
                            }
                            if let Some(q) = fin.iter().position(|&x| !x) {
                                culprit = Some(q);
                                break;
                            }
                            for kk in 0..n {
                                // the mass matrix's entry of this row
                                let mass = if self.algebraic[blk.states[kk]] { 0.0 } else { 1.0 };
                                let mut a = [0.0; W];
                                let mut cr = [0.0; W];
                                let mut ci = [0.0; W];
                                for q in 0..W {
                                    let (f0q, f1q, f2q) = (f[0][kk][q], f[1][kk][q], f[2][kk][q]);
                                    a[q] = TI[0][0] * f0q + TI[0][1] * f1q + TI[0][2] * f2q - mass * (MU_REAL / h) * wv[kk][0][q];
                                    let gr = TI[1][0] * f0q + TI[1][1] * f1q + TI[1][2] * f2q;
                                    let gi = TI[2][0] * f0q + TI[2][1] * f1q + TI[2][2] * f2q;
                                    // (MU_CRE + i MU_CIM)/h (W1 + i W2)
                                    let (w1, w2) = (mass * wv[kk][1][q], mass * wv[kk][2][q]);
                                    cr[q] = gr - (MU_CRE * w1 - MU_CIM * w2) / h;
                                    ci[q] = gi - (MU_CRE * w2 + MU_CIM * w1) / h;
                                }
                                rr1[kk] = a;
                                rre[kk] = cr;
                                rre[n + kk] = ci;
                            }
                            rb[bi].real.solve(&mut rr1[..n], &mut col);
                            rb[bi].cplx.solve(&mut rre[..2 * n], &mut col);
                            // dW norm (worst lane), scaled by atol + |y| rtol
                            let mut nrm = [0.0f64; W];
                            for (kk, &st) in blk.states.iter().enumerate() {
                                for q in 0..W {
                                    let sc = o.atol + w.y[st][q].abs() * o.rtol;
                                    for d in [rr1[kk][q], rre[kk][q], rre[n + kk][q]] {
                                        nrm[q] += (d / sc) * (d / sc);
                                    }
                                }
                            }
                            let dwn = nrm.iter().map(|x| (x / (3 * n) as f64).sqrt()).fold(0.0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
                            culprit = Some(worst_lane(&nrm));
                            if let Some(od) = old {
                                rate = dwn / od;
                            }
                            let solved = rules && dwn <= tol;
                            if old.is_some()
                                && !solved
                                && (rate >= 1.0
                                    || rate.powi((RADAU_NEWTON_MAXITER - k) as i32) / (1.0 - rate) * dwn > tol)
                            {
                                break;
                            }
                            for (kk, &st) in blk.states.iter().enumerate() {
                                for q in 0..W {
                                    wv[kk][0][q] += rr1[kk][q];
                                    wv[kk][1][q] += rre[kk][q];
                                    wv[kk][2][q] += rre[n + kk][q];
                                }
                                for i in 0..3 {
                                    for q in 0..W {
                                        z[st][i][q] = T[i][0] * wv[kk][0][q] + T[i][1] * wv[kk][1][q] + T[i][2] * wv[kk][2][q];
                                    }
                                }
                            }
                            if dwn == 0.0 || solved || (old.is_some() && rate / (1.0 - rate) * dwn < tol) {
                                ok_block = true;
                                break;
                            }
                            old = Some(dwn);
                        }
                        n_iter_max = n_iter_max.max(k_it);
                        rate_max = rate_max.max(rate);
                        if !ok_block {
                            converged = false;
                            break;
                        }
                        for i in 0..3 {
                            for (kk, &st) in blk.states.iter().enumerate() {
                                let y = w.y[st];
                                let zi = z[st][i];
                                r3[i][blk.sreg[kk] as usize] = std::array::from_fn(|q| y[q] + zi[q]);
                            }
                            lanes::run::<W>(&blk.post, &mut r3[i]);
                        }
                    }
                    if !converged {
                        count_attempt(&mut limits, culprit);
                        res.newton_failures += 1;
                        if !jac_current {
                            eval_jac(self, w, &mut rb);
                            jac_current = true;
                            lu_h = f64::NAN;
                            continue;
                        }
                        h *= 0.5;
                        res.rejected += 1;
                        rejected = true;
                        last = false;
                        continue;
                    }
                    // error: (MU_REAL/h - J_block)^-1 (f0 + Z E / h), block-diagonal
                    let mut e2 = [0.0f64; W];
                    let mut err_v = vec![[0.0f64; W]; ns];
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        let n = blk.states.len();
                        for (kk, &st) in blk.states.iter().enumerate() {
                            rr1[kk] = std::array::from_fn(|q| {
                                let mass = if self.algebraic[st] { 0.0 } else { 1.0 };
                                f0[st][q] + mass * (E[0] * z[st][0][q] + E[1] * z[st][1][q] + E[2] * z[st][2][q]) / h
                            });
                        }
                        rb[bi].real.solve(&mut rr1[..n], &mut col);
                        for (kk, &st) in blk.states.iter().enumerate() {
                            err_v[st] = rr1[kk];
                        }
                    }
                    let mut norm_of = |err_v: &[[f64; W]]| {
                        let mut m = 0.0f64;
                        e2 = [0.0; W];
                        for st in (0..ns).filter(|&st| !self.algebraic[st]) {
                            for q in 0..W {
                                let ynew = w.y[st][q] + z[st][2][q];
                                let sc = o.atol + w.y[st][q].abs().max(ynew.abs()) * o.rtol;
                                e2[q] += (err_v[st][q] / sc).powi(2);
                            }
                        }
                        for q in 0..W {
                            let v = if nd > 0 { (e2[q] / nd as f64).sqrt() } else { 0.0 };
                            m = m.max(if v.is_nan() { f64::INFINITY } else { v });
                        }
                        m
                    };
                    let mut en = norm_of(&err_v);
                    if rejected && en > 1.0 {
                        // SciPy: once more with f(t, y + error)
                        r3[0].copy_from_slice(&w.r);
                        for st in 0..ns {
                            let y = w.y[st];
                            let e = err_v[st];
                            r3[0][self.state_regs[st] as usize] = std::array::from_fn(|q| y[q] + e[q]);
                        }
                        lanes::run::<W>(&self.time_tape, &mut r3[0]);
                        let mut f1 = vec![[0.0f64; W]; ns];
                        for blk in &self.blocks {
                            lanes::run::<W>(&blk.inner_val, &mut r3[0]);
                            for (kk, &st) in blk.states.iter().enumerate() {
                                f1[st] = r3[0][blk.freg[kk] as usize];
                            }
                            lanes::run::<W>(&blk.post, &mut r3[0]);
                        }
                        for (bi, blk) in self.blocks.iter().enumerate() {
                            let n = blk.states.len();
                            for (kk, &st) in blk.states.iter().enumerate() {
                                rr1[kk] = std::array::from_fn(|q| {
                                    let mass = if self.algebraic[st] { 0.0 } else { 1.0 };
                                    f1[st][q] + mass * (E[0] * z[st][0][q] + E[1] * z[st][1][q] + E[2] * z[st][2][q]) / h
                                });
                            }
                            rb[bi].real.solve(&mut rr1[..n], &mut col);
                            for (kk, &st) in blk.states.iter().enumerate() {
                                err_v[st] = rr1[kk];
                            }
                        }
                        en = norm_of(&err_v);
                        // the stage register file 0 was used as scratch: the step is redone if rejected anyway
                    }
                    let safety = 0.9 * (2 * RADAU_NEWTON_MAXITER + 1) as f64 / (2 * RADAU_NEWTON_MAXITER + n_iter_max) as f64;
                    if en > 1.0 {
                        limited_by(&mut culprit, &mut limits, Some(worst_lane(&e2)));
                        let fac = predict_factor(h, h_old, en, err_old);
                        h *= MIN_FACTOR.max(safety * fac);
                        lu_h = f64::NAN;
                        res.rejected += 1;
                        rejected = true;
                        last = false;
                        continue;
                    }
                    limited_by(&mut culprit, &mut limits, Some(worst_lane(&e2)));
                    break (en, n_iter_max, rate_max);
                };
                // accept: the registers at t + h are those of the last stage (c = 1)
                w.r.copy_from_slice(&r3[2]);
                for st in 0..ns {
                    w.y[st] = w.r[self.state_regs[st] as usize];
                }
                if o.record_steps {
                    res.step_log.push((t, h));
                }
                t = if last { stop } else { t + h };
                res.steps += 1;
                if o.record_states > 0 {
                    res.step_y.push((res.steps, w.y.clone()));
                }
                let recompute_jac = n_iter > 2 && rate > 1e-3;
                let safety = 0.9 * (2 * RADAU_NEWTON_MAXITER + 1) as f64 / (2 * RADAU_NEWTON_MAXITER + n_iter) as f64;
                let mut fac = MAX_FACTOR.min(safety * predict_factor(h, h_old, err, err_old));
                if !recompute_jac && fac < 1.2 {
                    fac = 1.0;
                }
                h_old = Some(h);
                err_old = Some(err);
                h_abs = if last && fac >= 1.0 { h_abs.max(h * fac) } else { h * fac };
                if recompute_jac {
                    eval_jac(self, w, &mut rb);
                    jac_current = true;
                    lu_h = f64::NAN;
                } else {
                    jac_current = false;
                }
            }
            let changed = if self.event_path(o) {
                let c = self.state_stop(w, stop, ctx.changes, &mut ctx.next_change, ctx.ev_time, ctx.fired, ctx.events)?;
                c
            } else {
                self.hard_stop_at(w, ctx, stop)
            };
            self.dae_check(w, stop)?;
            if changed {
                eval_jac(self, w, &mut rb);
                jac_current = true;
                lu_h = f64::NAN;
                h_old = None;
                err_old = None;
            }
            while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] <= stop {
                self.record_now(w, ctx, res);
                ctx.next_out += 1;
            }
        }
        let _ = jac_current;
        Ok(())
    }
}

fn predict_factor(h: f64, h_old: Option<f64>, en: f64, en_old: Option<f64>) -> f64 {
    let multiplier = match (h_old, en_old) {
        (Some(ho), Some(eo)) if en != 0.0 => h / ho * libm::pow(eo / en, 0.25),
        _ => 1.0,
    };
    if en == 0.0 {
        return f64::INFINITY;
    }
    multiplier.min(1.0) * libm::pow(en, -0.25)
}

/// SciPy bdf.py compute_R: (order+1) x (order+1), row-major
fn compute_r(order: usize, factor: f64) -> Vec<f64> {
    let m = order + 1;
    let mut a = vec![0.0; m * m];
    for j in 0..m {
        a[j] = 1.0;
    }
    for i in 1..m {
        for j in 1..m {
            a[i * m + j] = (i as f64 - 1.0 - factor * j as f64) / i as f64;
        }
    }
    for i in 1..m {
        for j in 0..m {
            a[i * m + j] *= a[(i - 1) * m + j];
        }
    }
    a
}

/// D[:order+1] = (R U)^T D[:order+1]
pub(crate) fn change_d<const W: usize>(d: &mut [Vec<[f64; W]>], order: usize, factor: f64) {
    let m = order + 1;
    let r = compute_r(order, factor);
    let u = compute_r(order, 1.0);
    let mut ru = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut s = 0.0;
            for k in 0..m {
                s += r[i * m + k] * u[k * m + j];
            }
            ru[i * m + j] = s;
        }
    }
    let n = d[0].len();
    let old: Vec<Vec<[f64; W]>> = d[..m].to_vec();
    for j in 0..m {
        for x in 0..n {
            let mut acc = [0.0f64; W];
            for i in 0..m {
                let c = ru[i * m + j];
                for q in 0..W {
                    acc[q] += c * old[i][x][q];
                }
            }
            d[j][x] = acc;
        }
    }
}

/// The BDF interpolant's states at `to` (differences `d`, step `h` ending at `t`).
fn interp_at<const W: usize>(d: &[Vec<[f64; W]>], order: usize, h: f64, t: f64, to: f64, ns: usize) -> Vec<[f64; W]> {
    let mut p = vec![0.0f64; order];
    let mut acc = 1.0;
    for j in 0..order {
        acc *= (to - (t - h * j as f64)) / (h * (1 + j) as f64);
        p[j] = acc;
    }
    (0..ns)
        .map(|i| {
            let mut y = d[0][i];
            for j in 0..order {
                for q in 0..W {
                    y[q] += d[j + 1][i][q] * p[j];
                }
            }
            y
        })
        .collect()
}

impl Compiled {
    /// SciPy's BDF (NDF, orders 1-5, quasi-constant steps), outputs from its interpolant.
    pub(crate) fn integrate_bdf<const W: usize>(
        &self,
        w: &mut Work<W>,
        o: &SimOptions,
        ctx: &mut Ctx<W>,
        res: &mut SimResult<W>,
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        // the differential variables, which the error test and the order selection are over
        let diff: Vec<usize> = (0..ns).filter(|&i| !self.algebraic[i]).collect();
        let nd = diff.len();
        let (gamma, alpha) = bdf_gamma_alpha();
        let error_const: Vec<f64> = (0..=MAX_ORDER).map(|i| KAPPA[i] * gamma[i] + 1.0 / (i + 1) as f64).collect();
        let tol = newton_tol(o.rtol);
        let mut d = vec![vec![[0.0f64; W]; ns]; MAX_ORDER + 3];
        let dtmax = o.controller.dtmax.unwrap_or(f64::INFINITY);
        let mut h_abs = ctx.h0;
        let mut t = o.t0;
        let mut order = 1usize;
        let mut n_equal = 0usize;
        let init = |c: &Compiled, w: &mut Work<W>, d: &mut Vec<Vec<[f64; W]>>, h: f64| {
            let f = c.rates(w);
            for i in 0..ns {
                d[0][i] = w.y[i];
                d[1][i] = f[i].map(|x| x * h);
            }
        };
        init(self, w, &mut d, h_abs);
        log_op(res, o, MsOp::Restart { t, h: h_abs }, &w.y);
        let mut ypred = vec![[0.0f64; W]; ns];
        let mut psi = vec![[0.0f64; W]; ns];
        let mut dd = vec![[0.0f64; W]; ns];
        let mut scratch = w.r.clone();
        let hard = ctx.hard.clone();
        // the lane that limited the step size last in this stop interval (a rejection's cause, or the largest error
        // of an accepted step): named when the step size falls below its minimum
        let mut culprit: Option<usize>;
        let mut limits = [0usize; W];
        for &stop in &hard {
            // a lane named for this interval only (never one from an earlier interval)
            culprit = None;
            while t < stop {
                too_many(res, o, t, &limits)?;
                if stop - t <= 1e-13 * t.abs().max(1.0) {
                    // a gap below the smallest step (stops one ulp apart, e.g. per-lane event times): moved onto the
                    // stop; the state would change by about f * gap, below any tolerance. Not a failed solve
                    t = stop;
                    break;
                }
                let hmin = 1e-13 * t.abs().max(1.0);
                // SciPy's max_step
                if h_abs > dtmax {
                    rescale(&mut d, order, dtmax / h_abs, res, o);
                    n_equal = 0;
                    h_abs = dtmax;
                }
                let t_old = t;
                // one accepted step
                let (safety, t_new, c_acc) = loop {
                    if h_abs < hmin {
                        return Err(CoreError::SolveFailed {
                            lane: culprit,
                            reason: "BDF: step size below its minimum".into(),
                            time: t,
                        });
                    }
                    let mut t_new = t + h_abs;
                    if t_new >= stop * (1.0 - 1e-14) {
                        t_new = stop;
                        rescale(&mut d, order, (stop - t) / h_abs, res, o);
                        n_equal = 0;
                        h_abs = stop - t;
                    }
                    let h = h_abs;
                    for i in 0..ns {
                        let mut acc = [0.0f64; W];
                        for row in d.iter().take(order + 1) {
                            for q in 0..W {
                                acc[q] += row[i][q];
                            }
                        }
                        ypred[i] = acc;
                        let mut p = [0.0f64; W];
                        for j in 1..=order {
                            for q in 0..W {
                                p[q] += d[j][i][q] * gamma[j];
                            }
                        }
                        psi[i] = p.map(|x| x / alpha[order]);
                    }
                    let c = h / alpha[order];
                    // corrector, block by block: y - c f(t_new, y) = ypred - psi, d = y - ypred
                    w.r[0] = [t_new; W];
                    for i in 0..ns {
                        w.r[self.state_regs[i] as usize] = ypred[i];
                        dd[i] = [0.0; W];
                    }
                    lanes::run::<W>(&self.time_tape, &mut w.r);
                    let mut converged = true;
                    let mut n_iter = 0;
                    'blocks: for (bi, blk) in self.blocks.iter().enumerate() {
                        let n = blk.states.len();
                        let rules = blk.states.iter().any(|&st| self.algebraic[st]);
                        let mut fresh = false;
                        if w.have[bi] && w.g_fact[bi] != c {
                            w.have[bi] = false;
                        }
                        loop {
                            if !w.have[bi] {
                                for (k, &st) in blk.states.iter().enumerate() {
                                    w.r[blk.sreg[k] as usize] = ypred[st];
                                    dd[st] = [0.0; W];
                                }
                                if let Err(bad) = self.factor(w, bi, c) {
                                    culprit = bad.iter().position(|&b| b);
                                    converged = false;
                                    break 'blocks;
                                }
                                fresh = true;
                            }
                            let mut old: Option<f64> = None;
                            let mut ok = false;
                            for k in 0..BDF_NEWTON_MAXITER {
                                n_iter = n_iter.max(k + 1);
                                w.newton_iters += 1;
                                lanes::run::<W>(&blk.inner_val, &mut w.r);
                                let mut fin = [true; W];
                                for (kk, &st) in blk.states.iter().enumerate() {
                                    let fv = w.r[blk.freg[kk] as usize];
                                    // (an algebraic row is the rule itself: 0 = g)
                                    w.rhs[kk] = if self.algebraic[st] {
                                        fv
                                    } else {
                                        std::array::from_fn(|q| c * fv[q] - psi[st][q] - dd[st][q])
                                    };
                                    for q in 0..W {
                                        fin[q] &= fv[q].is_finite();
                                    }
                                }
                                if let Some(q) = fin.iter().position(|&x| !x) {
                                    culprit = Some(q);
                                    break;
                                }
                                self.solve_block(w, bi);
                                let mut nrm = [0.0f64; W];
                                for (kk, &st) in blk.states.iter().enumerate() {
                                    for q in 0..W {
                                        let sc = o.atol + o.rtol * ypred[st][q].abs();
                                        nrm[q] += (w.rhs[kk][q] / sc).powi(2);
                                    }
                                }
                                let dyn_ = nrm.iter().map(|x| (x / n as f64).sqrt()).fold(0.0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
                                culprit = Some(worst_lane(&nrm));
                                let rate = old.map(|od| dyn_ / od);
                                let solved = rules && dyn_ <= tol;
                                if let Some(r) = rate.filter(|_| !solved) {
                                    if r >= 1.0 || r.powi((BDF_NEWTON_MAXITER - k) as i32) / (1.0 - r) * dyn_ > tol {
                                        break;
                                    }
                                }
                                for (kk, &st) in blk.states.iter().enumerate() {
                                    let reg = blk.sreg[kk] as usize;
                                    for q in 0..W {
                                        w.r[reg][q] += w.rhs[kk][q];
                                        dd[st][q] += w.rhs[kk][q];
                                    }
                                }
                                if dyn_ == 0.0 || solved || rate.is_some_and(|r| r / (1.0 - r) * dyn_ < tol) {
                                    ok = true;
                                    break;
                                }
                                old = Some(dyn_);
                            }
                            if ok {
                                break;
                            }
                            if fresh {
                                converged = false;
                                break 'blocks;
                            }
                            w.have[bi] = false;
                        }
                        lanes::run::<W>(&blk.post, &mut w.r);
                    }
                    if !converged {
                        count_attempt(&mut limits, culprit);
                        res.newton_failures += 1;
                        res.rejected += 1;
                        h_abs *= 0.5;
                        rescale(&mut d, order, 0.5, res, o);
                        n_equal = 0;
                        w.have.iter_mut().for_each(|v| *v = false);
                        continue;
                    }
                    let safety = 0.9 * (2 * BDF_NEWTON_MAXITER + 1) as f64 / (2 * BDF_NEWTON_MAXITER + n_iter) as f64;
                    let mut e2 = [0.0f64; W];
                    for &i in &diff {
                        let yn = w.r[self.state_regs[i] as usize];
                        for q in 0..W {
                            let sc = o.atol + o.rtol * yn[q].abs();
                            e2[q] += (error_const[order] * dd[i][q] / sc).powi(2);
                        }
                    }
                    let en = e2.iter().map(|x| if nd > 0 { (x / nd as f64).sqrt() } else { 0.0 }).fold(0.0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
                    if en > 1.0 {
                        limited_by(&mut culprit, &mut limits, Some(worst_lane(&e2)));
                        let fac = MIN_FACTOR.max(safety * libm::pow(en, -1.0 / (order as f64 + 1.0)));
                        h_abs *= fac;
                        rescale(&mut d, order, fac, res, o);
                        n_equal = 0;
                        res.rejected += 1;
                        continue;
                    }
                    limited_by(&mut culprit, &mut limits, Some(worst_lane(&e2)));
                    break (safety, t_new, c);
                };
                res.steps += 1;
                if o.record_steps && !res.record_truncated {
                    res.step_log.push((t, t_new - t));
                }
                n_equal += 1;
                t = t_new;
                for i in 0..ns {
                    w.y[i] = w.r[self.state_regs[i] as usize];
                }
                if o.record_states > 0 && !res.record_truncated {
                    res.step_y.push((res.steps, w.y.clone()));
                }
                log_op(res, o, MsOp::Accept { t, c: c_acc, order }, &w.y);
                // differences: D[order+2] = d - D[order+1], D[order+1] = d, D[i] += D[i+1]
                for i in 0..ns {
                    for q in 0..W {
                        d[order + 2][i][q] = dd[i][q] - d[order + 1][i][q];
                        d[order + 1][i][q] = dd[i][q];
                    }
                }
                for j in (0..=order).rev() {
                    for i in 0..ns {
                        for q in 0..W {
                            d[j][i][q] += d[j + 1][i][q];
                        }
                    }
                }
                if n_equal >= order + 1 {
                    let nm = |v: &dyn Fn(usize, usize) -> f64| {
                        let mut m = 0.0f64;
                        for q in 0..W {
                            let mut s = 0.0;
                            for &i in &diff {
                                let sc = o.atol + o.rtol * w.y[i][q].abs();
                                s += (v(i, q) / sc).powi(2);
                            }
                            let x = if nd > 0 { (s / nd as f64).sqrt() } else { 0.0 };
                            m = m.max(if x.is_nan() { f64::INFINITY } else { x });
                        }
                        m
                    };
                    let em = if order > 1 { nm(&|i, q| error_const[order - 1] * d[order][i][q]) } else { f64::INFINITY };
                    let e0 = nm(&|i, q| error_const[order] * dd[i][q]);
                    let ep = if order < MAX_ORDER { nm(&|i, q| error_const[order + 1] * d[order + 2][i][q]) } else { f64::INFINITY };
                    let facs = [libm::pow(em, -1.0 / order as f64), libm::pow(e0, -1.0 / (order as f64 + 1.0)), libm::pow(ep, -1.0 / (order as f64 + 2.0))];
                    let mut best = 0;
                    for k in 1..3 {
                        if facs[k] > facs[best] {
                            best = k;
                        }
                    }
                    order = (order as i64 + best as i64 - 1) as usize;
                    let fac = MAX_FACTOR.min(safety * facs[best]);
                    h_abs *= fac;
                    rescale(&mut d, order, fac, res, o);
                    n_equal = 0;
                }
                // state events: the switch located on the interpolant; the step then ends there
                let mut event = false;
                if self.event_path(o) {
                    let span = t - t_old;
                    let y_end = w.y.clone();
                    let base = self.has_algebraic_rules().then(|| w.r.clone());
                    let interp = |x: f64| {
                        if x == 1.0 {
                            return y_end.clone();
                        }
                        let to = t_old + x * span;
                        let mut y = interp_at(&d, order, h_abs, t, to, ns);
                        if let Some(base) = &base {
                            self.solve_at(base, to, &mut y);
                        }
                        y
                    };
                    let mut exact = |_: &mut Work<W>, x: f64| -> Result<Vec<[f64; W]>, CoreError> { Ok(interp(x)) };
                    let found = self.find_state_event(w, t_old, span, ctx.events, &interp, &mut exact)?;
                    let mut y_new = y_end.clone();
                    if let Some((theta, y, before)) = found {
                        event = true;
                        if theta < 1.0 {
                            let mut to = (t_old + theta * span).max(t_old.next_up());
                            y_new = y;
                            if stop - to <= EVENT_TOL * t_old.abs().max(1.0) {
                                to = stop;
                                y_new = interp_at(&d, order, h_abs, t, stop, ns);
                                if let Some(base) = &base {
                                    self.solve_at(base, stop, &mut y_new);
                                }
                            }
                            t = to;
                        }
                        ctx.events.prev.copy_from_slice(&before);
                    }
                    w.y.copy_from_slice(&y_new);
                    self.eval_at(w, t, &y_new);
                    if event && !res.record_truncated {
                        if o.record_steps {
                            if let Some(s) = res.step_log.last_mut() {
                                *s = (t_old, t - t_old);
                            }
                        }
                        if o.record_states > 0 {
                            if let Some(s) = res.step_y.last_mut() {
                                s.1.copy_from_slice(&w.y);
                            }
                        }
                    }
                }
                // outputs inside (t_old, t]: the interpolant; at t itself: the registers
                while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] < t && ctx.times[ctx.next_out] > t_old {
                    let to = ctx.times[ctx.next_out];
                    scratch.copy_from_slice(&w.r);
                    let mut p = vec![0.0f64; order];
                    let mut acc = 1.0;
                    for j in 0..order {
                        acc *= (to - (t - h_abs * j as f64)) / (h_abs * (1 + j) as f64);
                        p[j] = acc;
                    }
                    for i in 0..ns {
                        let mut y = d[0][i];
                        for j in 0..order {
                            for q in 0..W {
                                y[q] += d[j + 1][i][q] * p[j];
                            }
                        }
                        scratch[self.state_regs[i] as usize] = y;
                    }
                    scratch[0] = [to; W];
                    if self.has_algebraic_rules() {
                        self.solve_algebraic(&mut scratch).map_err(|(q, why)| CoreError::SolveFailed {
                            lane: Some(q),
                            reason: format!("algebraic rules: {why}"),
                            time: to,
                        })?;
                    } else {
                        lanes::run::<W>(&self.all_tape, &mut scratch);
                    }
                    res.values.push(ctx.selections.iter().map(|&reg| scratch[reg as usize]).collect());
                    if logs(res, o) {
                        let yi: Vec<[f64; W]> = self.state_regs.iter().map(|&r| scratch[r as usize]).collect();
                        log_op(res, o, MsOp::Interp { to, t, h: h_abs, order }, &yi);
                    }
                    ctx.next_out += 1;
                }
                if t < stop {
                    if event && self.cascade(w, t, ctx.events, &[])? {
                        w.have.iter_mut().for_each(|v| *v = false);
                    }
                    self.dae_check(w, t)?;
                    if event {
                        // the history belongs to the solution before the switch
                        order = 1;
                        n_equal = 0;
                        init(self, w, &mut d, h_abs);
                    }
                    while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] == t {
                        self.record_now(w, ctx, res);
                        log_op(res, o, MsOp::At { t }, &w.y);
                        ctx.next_out += 1;
                    }
                }
            }
            log_op(res, o, MsOp::Stop { t: stop }, &w.y);
            let changed = if self.event_path(o) {
                let c = self.state_stop(w, stop, ctx.changes, &mut ctx.next_change, ctx.ev_time, ctx.fired, ctx.events)?;
                c
            } else {
                self.hard_stop_at(w, ctx, stop)
            };
            self.dae_check(w, stop)?;
            if changed {
                order = 1;
                n_equal = 0;
                init(self, w, &mut d, h_abs);
                log_op(res, o, MsOp::Restart { t: stop, h: h_abs }, &w.y);
            }
            while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] <= stop {
                self.record_now(w, ctx, res);
                log_op(res, o, MsOp::At { t: stop }, &w.y);
                ctx.next_out += 1;
            }
        }
        Ok(())
    }

    pub(crate) fn integrate_lsoda<const W: usize>(
        &self,
        w: &mut Work<W>,
        o: &SimOptions,
        ctx: &mut Ctx<W>,
        res: &mut SimResult<W>,
    ) -> Result<(), CoreError> {
        self.integrate_lsoda_impl(w, o, ctx, res)
    }
}
