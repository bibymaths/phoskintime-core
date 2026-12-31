//! Forward sensitivities: d(outputs)/d(constants), the exact derivative of the Runge-Kutta discretisation
//! (the tangent of every step, consistent with the discrete adjoint), on the lanes. BDF and LSODA: the tangent of
//! the run's recorded multistep operations, the corrector solved directly for each direction with the exact
//! Jacobian at the accepted state (CVODES's staggered direct method, with step and order decisions held).
//!
//! For each stage, in block order: `(I - g J_bb) dk_b = J_bb dr_b + c_b`, where `c_b` is the rates' tangent from
//! everything except the block's own states (earlier blocks' stage tangents, assignments, constants) by the
//! block's forward-mode tape; `g = 0` for explicit stages. One factor of `I - g J_bb` per stage and block serves
//! every direction. The residual Jacobian for least squares comes out in one forward sweep per direction.
//! The forward-mode tapes hold the tangent instructions only: the primal registers they read are evaluated first
//! (`eval_at`, the start, the value tapes of events).
//! Covered: time-triggered events (times equal in every lane and not depending on a differentiated constant; no event
//! that assigns a constant) and steady-state starts (`steady_tan`, implicit function theorem on the
//! conservation-reduced blocks), timed changes of constants and a given start state
//! ([`Compiled::jacobian_flat_changes`]: a changed constant's direction stops entering the rates at its change).
//! Not yet: events whose time depends on a differentiated constant, Radau5 (use the interpolated adjoint).

use crate::steady::Border;

/// `rest_settle` "newton"'s linear solves (`rest_krylov`): the basis vectors before a restart, the starts, and the
/// forcing term (the residual relative to the first that a lane need not go below) and the floor, in units of the
/// target's precision (that at which `rest_newton` stops), below which the linear error is rounding noise.
const KRYLOV_RESTART: usize = 30;
const KRYLOV_CYCLES: usize = 10;
const KRYLOV_FORCING: f64 = 1e-3;
const KRYLOV_FLOOR: f64 = 1e-2;
use pkt_model::error::CoreError;
use pkt_kernels::lanes;
use crate::multistep::{MsOp, ShiftLu};
use crate::solver::{Compiled, SimOptions, SimResult, Work, Y0Mode, NO_TAN};

/// Outputs and their forward sensitivities for a batch of `W` lanes.
pub struct Sensitivity<const W: usize> {
    /// forward outputs, `values[t][j][lane]`: selection `j` at output time `t`
    pub values: Vec<Vec<[f64; W]>>,
    /// `d values[t][j] / d (direction b)`, stored as `dvalues[t][j][b][lane]`; with [`Compiled::sensitivities`] direction b is
    /// constant b in every lane
    pub dvalues: Vec<Vec<Vec<[f64; W]>>>,
    /// accepted steps of the forward run
    pub forward_steps: usize,
}

static POISON_STAGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static SHARE_LANES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Test hook: with `on` (the default), [`Compiled::jacobian_lanes_from`] lets constants whose sensitivity directions
/// never meet share a lane ([`Compiled::direction_colours`]); off, every constant gets a lane of its own. The
/// derivatives are the same either way (tests compare them). Process-wide.
#[doc(hidden)]
pub fn share_lanes(on: bool) {
    SHARE_LANES.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Test hook: with `on`, every tangent register is NaN at the start of each stage of the forward sensitivities,
/// before the stage zeroes and seeds the ones it reads first, and so is every register the step loop can change that
/// the per-stage copy of the broadcast sensitivities leaves out (`tangent_reads_stage`: the stage writes it before
/// reading it, or does not read it). A register
/// the stage reads without that (the compile-time analyses `stage_tan_zero` / `stage_const_tan` /
/// `tangent_reads_stage` missing it) then shows as NaN in the results, which are otherwise the same bits
/// (`tests/stage_tangents.rs`). Process-wide; off by default.
#[doc(hidden)]
pub fn poison_stage_tangents(on: bool) {
    POISON_STAGE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// A recorded one-lane forward run ([`Compiled::forward_recorded`]): its outputs, as [`Compiled::simulate`] gives
/// them for the same inputs, and what the broadcast sensitivities need of it (every accepted step, its start state,
/// its stages and its end state), with the inputs it was made from. [`Compiled::jacobian_lanes_from`] uses it only
/// for exactly those inputs (the compiled model that made it, the bits of the constants and times, the selections
/// and the options) and otherwise runs the forward run itself: a stale record costs a run, not a wrong result.
/// (A model whose public fields are changed between the record and its use is not detected.) A record holds at
/// most [`FORWARD_RECORD_LIMIT`] numbers (or `SimOptions::record_limit`); a longer run's is dropped and not used.
#[derive(Debug, Clone)]
pub struct Forward1 {
    model: u64,
    consts: Vec<u64>,
    times: Vec<u64>,
    selections: Vec<u32>,
    options: SimOptions,
    res: SimResult<1>,
}

impl Forward1 {
    /// The run (outputs `values[t][k]`, statistics, `lane_errors[0]`).
    pub fn result(&self) -> &SimResult<1> {
        &self.res
    }

    fn matches(&self, model: u64, c1: &[[f64; 1]], times: &[f64], selections: &[u32], fo: &SimOptions) -> bool {
        !self.res.record_truncated
            && self.model == model
            && self.consts.len() == c1.len()
            && self.consts.iter().zip(c1).all(|(&b, v)| b == v[0].to_bits())
            && self.times.len() == times.len()
            && self.times.iter().zip(times).all(|(&b, t)| b == t.to_bits())
            && self.selections == selections
            && self.options == SimOptions { record_limit: 0, ..fo.clone() }
    }
}

/// Outputs and derivatives of [`Compiled::jacobian_lanes`]: `values[t][k]` and `d[t][k][j]` (output k at time t,
/// with respect to constant `which[j]`).
pub type LaneJacobian = (Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>);

/// [`LaneJacobian`] with the derivatives in one buffer ([`Compiled::jacobian_flat_from`]): `values[t][j]` and
/// `d[(t * n_sel + j) * n_k + k]`, the derivative of output j at time t with respect to constant `which[k]`.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatJacobian {
    /// the outputs, `values[t][j]`
    pub values: Vec<Vec<f64>>,
    /// the derivatives, `d[(t * n_sel + j) * n_k + k]`
    pub d: Vec<f64>,
    /// outputs per time
    pub n_sel: usize,
    /// constants (`which.len()`)
    pub n_k: usize,
}

impl FlatJacobian {
    /// The derivatives of output j at time t, one per constant of `which`.
    #[inline]
    pub fn row(&self, t: usize, j: usize) -> &[f64] {
        &self.d[(t * self.n_sel + j) * self.n_k..][..self.n_k]
    }

    /// As [`LaneJacobian`]: `d[t][j][k]`.
    pub fn nested(self) -> LaneJacobian {
        let d = (0..self.values.len())
            .map(|t| (0..self.n_sel).map(|j| self.row(t, j).to_vec()).collect())
            .collect();
        (self.values, d)
    }
}

/// [`Sensitivity`] with the output tangents in one buffer: `d[(t * n_sel + j) * n_dirs + b]`.
pub(crate) struct SensFlat<const W: usize> {
    values: Vec<Vec<[f64; W]>>,
    d: Vec<[f64; W]>,
    n_sel: usize,
    n_dirs: usize,
    forward_steps: usize,
}

impl<const W: usize> SensFlat<W> {
    fn nested(self) -> Sensitivity<W> {
        let (ns, nd) = (self.n_sel, self.n_dirs);
        let dvalues = (0..self.values.len())
            .map(|t| (0..ns).map(|j| self.d[(t * ns + j) * nd..][..nd].to_vec()).collect())
            .collect();
        Sensitivity { values: self.values, dvalues, forward_steps: self.forward_steps }
    }
}

/// The most numbers (states and stages, 8 bytes each: 32 MiB) a [`Forward1`] records unless the options set
/// `record_limit`: a run that needs more (a stiff trial point of a large model) keeps no record.
pub const FORWARD_RECORD_LIMIT: usize = 1 << 22;

static RECORDS_USED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Test hook: how many recorded forward runs the sensitivities have used instead of running them (process-wide).
#[doc(hidden)]
pub fn forward_records_used() -> usize {
    RECORDS_USED.load(std::sync::atomic::Ordering::Relaxed)
}

/// The options of the sensitivities' forward run: `o`, recording every accepted step, its start state and stages.
fn recording(o: &SimOptions) -> SimOptions {
    SimOptions { record_steps: true, record_states: 1, record_stages: true, record_limit: 0, ..o.clone() }
}

/// What a sweep starts from besides the constants: timed changes (as [`Compiled::simulate_changes`]) and start
/// states (as [`Compiled::simulate_changes_from`]); none of either is the plain run.
#[derive(Clone, Copy)]
pub(crate) struct SweepInputs<'a, const W: usize> {
    changes: &'a [(f64, Vec<(usize, [f64; W])>)],
    y0: Option<&'a [[f64; W]]>,
}

impl<const W: usize> SweepInputs<'_, W> {
    const NONE: SweepInputs<'static, W> = SweepInputs { changes: &[], y0: None };

    fn is_plain(&self) -> bool {
        self.changes.is_empty() && self.y0.is_none()
    }
}

/// Directions of one sweep: per lane, the constant whose unit tangent it carries (None: zero direction).
pub type Seeds<const W: usize> = [Vec<usize>; W];

/// A block's reduced matrix Zᵀ J Z of one lane, LU-factored (factors, pivots).
/// `Z'^T J_bb Z'` of lane `q` (row major, r' x r') for a basis `zb` (n x r', column-major).
fn reduced_on<const W: usize>(n: usize, rb: usize, zb: &[f64], blk: &crate::solver::Block, jv: &[[f64; W]], q: usize) -> Vec<[f64; 1]> {
    let mut jz = vec![0.0; n * rb];
    for (e, &(a, b)) in blk.jent.iter().enumerate() {
        for c in 0..rb {
            jz[a as usize * rb + c] += jv[e][q] * zb[c * n + b as usize];
        }
    }
    let mut m = vec![[0.0f64; 1]; rb * rb];
    for i in 0..rb {
        for c in 0..rb {
            m[i * rb + c] = [(0..n).map(|k| zb[i * n + k] * jz[k * rb + c]).sum()];
        }
    }
    m
}

/// A block's reduced matrix of one lane, factored, and its basis when it is not the block's `range_basis`
/// (`SimOptions::neutral_sets`: the neutral states held, `(Z', r')` column-major n x r').
type RedLu = (Vec<[f64; 1]>, Vec<[f64; 1]>, Option<(Vec<f64>, usize)>);

/// A failed sensitivity run whose forward run recorded nothing (a recording dropped, or a method that records none)
fn failed_record() -> CoreError {
    CoreError::SolveFailed { lane: None, reason: "sensitivities: steps not recorded".into(), time: 0.0 }
}

/// The buffers of a sweep's step loop after the common setup (`seeded_body`): the work registers (on all lanes,
/// and on one when `bcast`), the directions and the discrete variables' tangents, the constant assignments'
/// tangents, per block the factors of I - g J_bb, its Jacobian, its tangent registers and its entries
struct SweepBufs<'a, const W: usize> {
    w: &'a mut Work<W>,
    w1: &'a mut Work<1>,
    bcast: bool,
    dirs: std::borrow::Cow<'a, [Seeds<W>]>,
    sd: &'a mut Vec<Vec<[f64; W]>>,
    const_tan: &'a mut [Vec<[f64; W]>],
    lu: &'a mut [ShiftLu<W>],
    vals: &'a mut [Vec<[f64; W]>],
    lu1: &'a mut [ShiftLu<1>],
    vals1: &'a mut [Vec<[f64; 1]>],
    jac: &'a mut [Vec<[f64; W]>],
    ones: &'a [Vec<f64>],
    ftan: &'a [Vec<u32>],
    stan: &'a [Vec<u32>],
    jdr: &'a [Vec<(u32, u32)>],
    rhs_buf: &'a mut [[f64; W]],
    scratch: &'a mut Vec<f64>,
    col: &'a mut Vec<f64>,
}

impl Compiled {
    /// One stage's tangents for every direction: the state Y = dr + g f(t, Y) at the converged `y` (`y1` on one
    /// lane when bcast), per direction d `dk[d]` = the tangent of f(t, Y) = (I - g J)^-1 (J dr[d] + f_θ) block by
    /// block in topological order (g = 0: an explicit stage, no solve) and `dy[d]` = dr[d] + g dk[d]. The same tape
    /// sequence as a Runge-Kutta stage of the sweep (`seeded_body`); in the one-lane case every primal register a
    /// tangent tape reads (`tangent_reads`) is copied to the lanes.
    #[allow(clippy::too_many_arguments)]
    fn ms_stage_tan<const W: usize>(
        &self,
        x: &mut SweepBufs<'_, W>,
        t: f64,
        y: &[[f64; W]],
        y1: &[[f64; 1]],
        g: f64,
        dr: &[Vec<[f64; W]>],
        dk: &mut [Vec<[f64; W]>],
        dy: &mut [Vec<[f64; W]>],
    ) -> Result<(), CoreError> {
        let singular = |lane: usize| CoreError::SolveFailed { lane: Some(lane), reason: "sensitivities: singular I - gJ".into(), time: t };
        if x.bcast {
            self.eval_at(x.w1, t, y1);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<1>(&blk.inner_jac, &mut x.w1.r);
                let jv = &mut x.jac[bi];
                for (v, &r) in jv.iter_mut().zip(&blk.jreg) {
                    *v = [x.w1.r[r as usize][0]; W];
                }
                if g > 0.0 {
                    for (e, v) in jv.iter().enumerate() {
                        x.vals1[bi][e] = [-g * v[0]];
                    }
                    if !x.lu1[bi].factor(&blk.jent, &x.ones[bi], &x.vals1[bi], x.scratch)[0] {
                        return Err(singular(0));
                    }
                }
            }
            lanes::broadcast_regs::<W>(&mut x.w.r, &x.w1.r, &self.tangent_reads);
        } else {
            self.eval_at(x.w, t, y);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<W>(&blk.inner_jac, &mut x.w.r);
                let jv = &mut x.jac[bi];
                for (v, &r) in jv.iter_mut().zip(&blk.jreg) {
                    *v = x.w.r[r as usize];
                }
                if g > 0.0 {
                    for (e, v) in jv.iter().enumerate() {
                        x.vals[bi][e] = v.map(|z| -g * z);
                    }
                    let ok = x.lu[bi].factor(&blk.jent, &x.ones[bi], &x.vals[bi], x.scratch);
                    if let Some(q) = ok.iter().position(|&o| !o) {
                        return Err(singular(q));
                    }
                }
            }
        }
        for d in 0..x.dirs.len() {
            self.seed_tan_stage(x.w, &x.dirs[d], &x.sd[d]);
            for (&r, v) in self.stage_const_tan.iter().zip(&x.const_tan[d]) {
                x.w.r[r as usize] = *v;
            }
            lanes::run::<W>(&self.time_var_jvp, &mut x.w.r);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<W>(&blk.val_jvp, &mut x.w.r);
                let rhs = &mut x.rhs_buf[..blk.freg.len()];
                for (v, &f) in rhs.iter_mut().zip(&x.ftan[bi]) {
                    *v = x.w.r[f as usize];
                }
                for (jv, &(i, sidx)) in x.jac[bi].iter().zip(&x.jdr[bi]) {
                    let z = &dr[d][sidx as usize];
                    let v = &mut rhs[i as usize];
                    *v = std::array::from_fn(|q| v[q] + jv[q] * z[q]);
                }
                if g > 0.0 {
                    if x.bcast {
                        x.lu1[bi].solve_bcast(rhs, x.col);
                    } else {
                        x.lu[bi].solve(rhs, x.col);
                    }
                }
                for ((&sidx, v), &tr) in blk.states.iter().zip(rhs.iter()).zip(&x.stan[bi]) {
                    dk[d][sidx] = *v;
                    let yv: [f64; W] = std::array::from_fn(|q| dr[d][sidx][q] + g * v[q]);
                    x.w.r[tr as usize] = yv;
                    dy[d][sidx] = yv;
                }
                lanes::run::<W>(&blk.post_jvp, &mut x.w.r);
            }
        }
        Ok(())
    }

    /// The timed changes up to `tl` in the sweep: the constants take their values (which depend on no direction: the
    /// constant's seed is dropped from here on, and so is the tangent of a constant an initial assignment set), the
    /// constant assignments are evaluated again and their tangents per direction.
    #[allow(clippy::too_many_arguments)]
    fn change_tan<const W: usize>(
        &self,
        w: &mut Work<W>,
        w1: &mut Work<1>,
        bcast: bool,
        (changes, next_change): (&[(f64, Vec<(usize, [f64; W])>)], &mut usize),
        tl: f64,
        dirs: &mut std::borrow::Cow<'_, [Seeds<W>]>,
        sd: &mut [Vec<[f64; W]>],
        const_tan: &mut [Vec<[f64; W]>],
    ) {
        let nd = self.discrete_regs.len();
        while *next_change < changes.len() && changes[*next_change].0 <= tl {
            for &(i, v) in &changes[*next_change].1 {
                let reg = self.const_regs[i];
                w.r[reg as usize] = v;
                if bcast {
                    w1.r[reg as usize] = [v[0]];
                }
                for dir in dirs.to_mut().iter_mut() {
                    for lane in dir.iter_mut() {
                        lane.retain(|&k| k != i);
                    }
                }
                if let Some(k) = self.ia_const_regs.iter().position(|&r| r == reg) {
                    for sdd in sd.iter_mut() {
                        sdd[nd + k] = [0.0; W];
                    }
                }
            }
            *next_change += 1;
        }
        lanes::run::<W>(&self.const_tape, &mut w.r);
        if bcast {
            lanes::run::<1>(&self.const_tape, &mut w1.r);
            lanes::broadcast_regs::<W>(&mut w.r, &w1.r, &self.tangent_reads);
        }
        for (d, tan) in const_tan.iter_mut().enumerate() {
            self.seed_tan(w, &dirs[d], &sd[d]);
            lanes::run::<W>(&self.const_jvp, &mut w.r);
            *tan = self.stage_const_tan.iter().map(|&r| w.r[r as usize]).collect();
        }
    }

    /// The step loop of the sweep for BDF and LSODA: the run's recorded operations ([`MsOp`], and the states they carry, on
    /// one lane when bcast) applied in order to the tangents of its differences `D` (per direction, the same rows as
    /// the run's): a restart sets D[0] = s, D[1] = h ṡ (the explicit stage tangent at the state); a rescale is
    /// `change_d`; an accepted step solves the corrector's tangent, Y = (ypred - psi) + c f(t, Y) at the new state
    /// ([`Self::ms_stage_tan`]), and updates D as the run does; outputs come from the interpolant's tangent or the
    /// state's; at a stop the rising events due there jump the tangents (`fire_tan`, as in the Runge-Kutta sweep).
    /// LSODA's operations are the same on the Nordsieck array z (the corrector in `Y - h l0 f(Y)` form). Timed
    /// changes apply at the stops. `s` holds the state tangents after the setup (t0) and is kept current.
    #[allow(clippy::too_many_arguments)]
    fn ms_sweep<const W: usize>(
        &self,
        x: &mut SweepBufs<'_, W>,
        o: &SimOptions,
        selections: &[u32],
        (ops, states, states1): (&[MsOp], &[[f64; W]], &[[f64; 1]]),
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        s: &mut [Vec<[f64; W]>],
        ev_t: &[f64],
        fired: &mut [bool],
        dvalues: &mut Vec<[f64; W]>,
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        let np = x.dirs.len();
        let (gamma, alpha) = crate::multistep::bdf_gamma_alpha();
        // the run's D has MAX_ORDER + 3 rows; LSODA's z has its largest Adams order + 2
        let rows = if o.method == crate::rk::Method::Lsoda { 14 } else { gamma.len() + 2 };
        // LSODA: the correction's coefficients per family and order, and the last step's correction tangents
        let ells: [Vec<Vec<f64>>; 2] =
            [false, true].map(|bdf| (0..rows - 1).map(|q| if q == 0 { vec![] } else { crate::lsoda::ell(bdf, q) }).collect());
        let mut next_change = 0usize;
        let zero = || vec![vec![[0.0f64; W]; ns]; np];
        let mut de = zero();
        let mut dd: Vec<Vec<Vec<[f64; W]>>> = vec![vec![vec![[0.0; W]; ns]; rows]; np];
        let (mut dr, mut dk, mut ynew, mut ypred, mut sout) = (zero(), zero(), zero(), zero(), zero());
        let mut yb: Vec<[f64; W]> = vec![[0.0; W]; ns];
        let n_states = if x.bcast { states1.len() } else { states.len() };
        let internal = || CoreError::Input("internal: BDF operations and their states disagree".into());
        let mut at = 0usize;
        for op in ops {
            // the state the operation carries, on the lanes (and on one lane when bcast)
            let carries = !matches!(op, MsOp::Rescale { .. } | MsOp::NordsieckScale { .. } | MsOp::NordsieckOrder { .. });
            let (y, y1): (&[[f64; W]], &[[f64; 1]]) = if !carries {
                (&[], &[])
            } else if x.bcast {
                let y1 = states1.get(at..at + ns).ok_or_else(internal)?;
                for (b, v) in yb.iter_mut().zip(y1) {
                    *b = [v[0]; W];
                }
                at += ns;
                (&yb, y1)
            } else {
                let y = states.get(at..at + ns).ok_or_else(internal)?;
                at += ns;
                (y, &[])
            };
            match *op {
                MsOp::Rescale { order, factor } => {
                    for d_d in dd.iter_mut() {
                        crate::multistep::change_d(d_d, order, factor);
                    }
                }
                MsOp::Restart { t, h } => {
                    for d in 0..np {
                        dr[d].copy_from_slice(&s[d]);
                    }
                    self.ms_stage_tan(x, t, y, y1, 0.0, &dr, &mut dk, &mut ynew)?;
                    for d in 0..np {
                        dd[d][0].copy_from_slice(&s[d]);
                        for (v, k) in dd[d][1].iter_mut().zip(&dk[d]) {
                            *v = k.map(|z| z * h);
                        }
                    }
                }
                MsOp::Accept { t, c, order } => {
                    // ypred = Σ_{j <= order} D[j], psi = Σ_{1 <= j <= order} γ_j D[j] / α_order, as the run
                    for d in 0..np {
                        for i in 0..ns {
                            let mut acc = [0.0f64; W];
                            for row in dd[d].iter().take(order + 1) {
                                for q in 0..W {
                                    acc[q] += row[i][q];
                                }
                            }
                            let mut p = [0.0f64; W];
                            for j in 1..=order {
                                for q in 0..W {
                                    p[q] += dd[d][j][i][q] * gamma[j];
                                }
                            }
                            ypred[d][i] = acc;
                            dr[d][i] = std::array::from_fn(|q| acc[q] - p[q] / alpha[order]);
                        }
                    }
                    self.ms_stage_tan(x, t, y, y1, c, &dr, &mut dk, &mut ynew)?;
                    // D[order + 2] = d - D[order + 1], D[order + 1] = d, D[j] += D[j + 1] (d = y - ypred)
                    for d in 0..np {
                        let dd_d = &mut dd[d];
                        for i in 0..ns {
                            let v: [f64; W] = std::array::from_fn(|q| ynew[d][i][q] - ypred[d][i][q]);
                            for q in 0..W {
                                dd_d[order + 2][i][q] = v[q] - dd_d[order + 1][i][q];
                                dd_d[order + 1][i][q] = v[q];
                            }
                        }
                        for j in (0..=order).rev() {
                            for i in 0..ns {
                                for q in 0..W {
                                    let up = dd_d[j + 1][i][q];
                                    dd_d[j][i][q] += up;
                                }
                            }
                        }
                        s[d].copy_from_slice(&ynew[d]);
                    }
                }
                MsOp::Interp { to, t, h, order } => {
                    let mut p = vec![0.0f64; order];
                    let mut acc = 1.0;
                    for (j, pj) in p.iter_mut().enumerate() {
                        acc *= (to - (t - h * j as f64)) / (h * (1 + j) as f64);
                        *pj = acc;
                    }
                    for d in 0..np {
                        for i in 0..ns {
                            let mut v = dd[d][0][i];
                            for j in 0..order {
                                for q in 0..W {
                                    v[q] += dd[d][j + 1][i][q] * p[j];
                                }
                            }
                            sout[d][i] = v;
                        }
                    }
                    self.out_tan(x.w, to, y, &sout, selections, &x.dirs, x.sd, dvalues);
                }
                MsOp::NordsieckRestart { t, h } => {
                    for d in 0..np {
                        dr[d].copy_from_slice(&s[d]);
                    }
                    self.ms_stage_tan(x, t, y, y1, 0.0, &dr, &mut dk, &mut ynew)?;
                    for d in 0..np {
                        dd[d].iter_mut().for_each(|row| row.fill([0.0; W]));
                        dd[d][0].copy_from_slice(&s[d]);
                        for (v, k) in dd[d][1].iter_mut().zip(&dk[d]) {
                            *v = k.map(|z| z * h);
                        }
                    }
                }
                MsOp::NordsieckScale { order, factor } => {
                    for d_d in dd.iter_mut() {
                        let mut f = 1.0;
                        for row in d_d.iter_mut().take(order + 1).skip(1) {
                            f *= factor;
                            for v in row.iter_mut() {
                                *v = v.map(|z| z * f);
                            }
                        }
                    }
                }
                MsOp::NordsieckAccept { t, h, order, bdf } => {
                    let l = &ells[usize::from(bdf)][order];
                    // z <- z P (Pascal), then dY - h l0 (J dY + f_p) = dypred - l0 dz1pred
                    for d in 0..np {
                        for k in 0..order {
                            for j in (k..order).rev() {
                                for i in 0..ns {
                                    let up = dd[d][j + 1][i];
                                    for q in 0..W {
                                        dd[d][j][i][q] += up[q];
                                    }
                                }
                            }
                        }
                        for i in 0..ns {
                            ypred[d][i] = dd[d][0][i];
                            dr[d][i] = std::array::from_fn(|q| dd[d][0][i][q] - l[0] * dd[d][1][i][q]);
                        }
                    }
                    self.ms_stage_tan(x, t, y, y1, h * l[0], &dr, &mut dk, &mut ynew)?;
                    for d in 0..np {
                        for i in 0..ns {
                            de[d][i] = std::array::from_fn(|q| (ynew[d][i][q] - ypred[d][i][q]) / l[0]);
                        }
                        for j in 0..=order {
                            for i in 0..ns {
                                for q in 0..W {
                                    dd[d][j][i][q] += l[j] * de[d][i][q];
                                }
                            }
                        }
                        s[d].copy_from_slice(&dd[d][0]);
                    }
                }
                MsOp::NordsieckOrder { from, to, bdf } => {
                    let lq = ells[usize::from(bdf)][from][from];
                    for d in 0..np {
                        if to == from + 1 {
                            for i in 0..ns {
                                dd[d][from + 1][i] = de[d][i].map(|v| lq * v / (from + 1) as f64);
                            }
                        } else if to + 1 == from {
                            dd[d][from].fill([0.0; W]);
                        }
                    }
                }
                MsOp::NordsieckInterp { to, t, h, order } => {
                    let u = (to - t) / h;
                    for d in 0..np {
                        for i in 0..ns {
                            let mut v = [0.0f64; W];
                            let mut p = 1.0;
                            for row in dd[d].iter().take(order + 1) {
                                for q in 0..W {
                                    v[q] += row[i][q] * p;
                                }
                                p *= u;
                            }
                            sout[d][i] = v;
                        }
                    }
                    self.out_tan(x.w, to, y, &sout, selections, &x.dirs, x.sd, dvalues);
                }
                MsOp::At { t } => self.out_tan(x.w, t, y, s, selections, &x.dirs, x.sd, dvalues),
                MsOp::Stop { t } => {
                    // rising events due at the stop, as in the Runge-Kutta sweep
                    let tl = t + 1e-14 * t.abs();
                    let due: Vec<usize> = (0..self.events.len())
                        .filter(|&e| {
                            !fired[e] && self.events[e].kind == crate::solver::TriggerKind::Rising && ev_t[e] > o.t0 && ev_t[e] <= tl
                                && ev_t[e] >= t - 1e-14 * t.abs()
                        })
                        .collect();
                    for &e in &due {
                        fired[e] = true;
                    }
                    // timed changes due at the stop, before the events
                    if changes.get(next_change).is_some_and(|c| c.0 <= t) {
                        let ch = (changes, &mut next_change);
                        self.change_tan(x.w, x.w1, x.bcast, ch, t, &mut x.dirs, x.sd, x.const_tan);
                    }
                    self.fire_tan(x.w, t, y, &due, s, x.sd, &x.dirs)?;
                    if x.bcast && !due.is_empty() {
                        for &reg in &self.discrete_regs {
                            x.w1.r[reg as usize] = [x.w.r[reg as usize][0]];
                        }
                    }
                }
            }
        }
        if at != n_states {
            return Err(internal());
        }
        Ok(())
    }

    fn zero_tan<const W: usize>(&self, w: &mut Work<W>) {
        for &a in &self.tan_regs {
            w.r[a as usize] = [0.0; W];
        }
    }

    /// Zero every tangent, then: the unit tangents of the direction's constants, the discrete variables' tangents
    pub(crate) fn seed_tan<const W: usize>(&self, w: &mut Work<W>, dir: &Seeds<W>, sd: &[[f64; W]]) {
        self.zero_tan(w);
        self.seed_only(w, dir, sd);
    }

    /// `seed_tan` for a stage of the forward sensitivities: zeroes only the tangent registers the stage reads before
    /// it writes them (`stage_tan_zero`, from the tapes; the caller then restores the constant assignments' ones it
    /// reads, `stage_const_tan`); every other one the stage writes before reading it, or does not read, so the values
    /// the stage computes are the ones after `seed_tan`. The registers it leaves are not read after the stage without
    /// a `seed_tan` first. With [`poison_stage_tangents`] on, every tangent register is NaN before that (a test).
    fn seed_tan_stage<const W: usize>(&self, w: &mut Work<W>, dir: &Seeds<W>, sd: &[[f64; W]]) {
        if POISON_STAGE.load(std::sync::atomic::Ordering::Relaxed) {
            for &a in self.tan_regs.iter().chain(&self.stage_tan_not_copied) {
                w.r[a as usize] = [f64::NAN; W];
            }
        }
        for &a in &self.stage_tan_zero {
            w.r[a as usize] = [0.0; W];
        }
        self.seed_only(w, dir, sd);
    }

    /// The seeds of `seed_tan`, written over the registers as they are.
    fn seed_only<const W: usize>(&self, w: &mut Work<W>, dir: &Seeds<W>, sd: &[[f64; W]]) {
        for (q, d) in dir.iter().enumerate() {
            for &d in d {
                w.r[self.tan[self.const_regs[d] as usize] as usize][q] = 1.0;
            }
        }
        for (j, &reg) in self.discrete_regs.iter().enumerate() {
            w.r[self.tan[reg as usize] as usize] = sd[j];
        }
        // the constants an initial assignment sets: their tangents follow the discrete variables'
        let nd = self.discrete_regs.len();
        for (k, &reg) in self.ia_const_regs.iter().enumerate() {
            w.r[self.tan[reg as usize] as usize] = sd[nd + k];
        }
    }

    /// What `seed_tan_stage` and the restore of `stage_const_tan` write for one direction of a Runge-Kutta stage,
    /// as the registers to zero and the full registers to copy: the seeded registers a stage reads before it writes
    /// them (`stage_tan_zero`) with their seeds applied in `seed_only`'s order to zeros, then the constant
    /// assignments' tangents (`const_tan`, last as in the caller). A seeded register outside `stage_tan_zero` is
    /// not read by the stage before it is written (or at all), so it is left out. The values do not depend on the
    /// stage: built once per sweep and after each event (which changes `sd`).
    fn stage_seed_image<const W: usize>(
        &self,
        dir: &Seeds<W>,
        sd: &[[f64; W]],
        const_tan: &[[f64; W]],
    ) -> (Vec<u32>, Vec<(u32, [f64; W])>) {
        let z = &self.stage_tan_zero;
        let mut img: Vec<(u32, [f64; W])> = Vec::new();
        let put = |img: &mut Vec<(u32, [f64; W])>, r: u32, q: Option<usize>, v: [f64; W]| {
            if z.binary_search(&r).is_err() {
                return;
            }
            let k = match img.iter().position(|e| e.0 == r) {
                Some(k) => k,
                None => {
                    img.push((r, [0.0; W]));
                    img.len() - 1
                }
            };
            match q {
                Some(q) => img[k].1[q] = v[0],
                None => img[k].1 = v,
            }
        };
        for (q, d) in dir.iter().enumerate() {
            for &d in d {
                put(&mut img, self.tan[self.const_regs[d] as usize], Some(q), [1.0; W]);
            }
        }
        for (j, &reg) in self.discrete_regs.iter().enumerate() {
            put(&mut img, self.tan[reg as usize], None, sd[j]);
        }
        let nd = self.discrete_regs.len();
        for (k, &reg) in self.ia_const_regs.iter().enumerate() {
            put(&mut img, self.tan[reg as usize], None, sd[nd + k]);
        }
        let zero: Vec<u32> = z.iter().copied().filter(|r| !img.iter().any(|e| e.0 == *r)).collect();
        for (&r, v) in self.stage_const_tan.iter().zip(const_tan) {
            match img.iter().position(|e| e.0 == r) {
                Some(k) => img[k].1 = *v,
                None => img.push((r, *v)),
            }
        }
        (zero, img)
    }

    /// A Runge-Kutta stage's seeding of one direction from its `stage_seed_image`: the same register values as
    /// `seed_tan_stage` then the restore of `stage_const_tan`, where the stage reads them.
    fn seed_stage_image<const W: usize>(&self, w: &mut Work<W>, (zero, img): &(Vec<u32>, Vec<(u32, [f64; W])>)) {
        if POISON_STAGE.load(std::sync::atomic::Ordering::Relaxed) {
            for &a in self.tan_regs.iter().chain(&self.stage_tan_not_copied) {
                w.r[a as usize] = [f64::NAN; W];
            }
        }
        for &a in zero {
            w.r[a as usize] = [0.0; W];
        }
        for (r, v) in img {
            w.r[*r as usize] = *v;
        }
    }

    /// Fire the events `due` at t (registers: the states before them, see `eval_at`): the targets' tangents become
    /// the values' tangents (states: `s`, discrete variables: `sd`), then the discrete targets get their values.
    #[allow(clippy::too_many_arguments)]
    fn fire_tan<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        y: &[[f64; W]],
        due: &[usize],
        s: &mut [Vec<[f64; W]>],
        sd: &mut [Vec<[f64; W]>],
        dirs: &[Seeds<W>],
    ) -> Result<(), CoreError> {
        if due.is_empty() {
            return Ok(());
        }
        self.eval_at(w, t, y);
        // the value tapes' primal registers (their tangent tapes read them; the targets are written below)
        for &e in due {
            lanes::run::<W>(&self.events[e].value_tape, &mut w.r);
        }
        for d in 0..dirs.len() {
            self.seed_tan(w, &dirs[d], &sd[d]);
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.r[self.tan[reg as usize] as usize] = s[d][i];
            }
            lanes::run::<W>(&self.time_jvp, &mut w.r);
            for blk in &self.blocks {
                lanes::run::<W>(&blk.post_jvp, &mut w.r);
            }
            let mut new: Vec<(u32, [f64; W])> = vec![];
            for &e in due {
                let ev = &self.events[e];
                lanes::run::<W>(&ev.value_jvp, &mut w.r);
                for &(target, v) in &ev.assign {
                    new.push((target, w.r[self.tan[v as usize] as usize]));
                }
            }
            for (target, tv) in new {
                if let Some(i) = self.state_regs.iter().position(|&r| r == target) {
                    s[d][i] = tv;
                } else if let Some(j) = self.discrete_regs.iter().position(|&r| r == target) {
                    sd[d][j] = tv;
                } else {
                    return Err(CoreError::unsupported("forward sensitivities: an event assigns a constant", "events"));
                }
            }
        }
        // the values (discrete targets persist in the registers; state targets are in the recorded states)
        let mut vals: Vec<(u32, [f64; W])> = vec![];
        for &e in due {
            let ev = &self.events[e];
            lanes::run::<W>(&ev.value_tape, &mut w.r);
            for &(target, v) in &ev.assign {
                vals.push((target, w.r[v as usize]));
            }
        }
        for (target, v) in vals {
            w.r[target as usize] = v;
        }
        Ok(())
    }

    /// Output tangents at the registers of (t, y) for state tangents `s` per direction, appended to `into`
    /// (selections x directions).
    #[allow(clippy::too_many_arguments)]
    fn out_tan<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        y: &[[f64; W]],
        s: &[Vec<[f64; W]>],
        sel: &[u32],
        dirs: &[Seeds<W>],
        sd: &[Vec<[f64; W]>],
        into: &mut Vec<[f64; W]>,
    ) {
        self.eval_at(w, t, y);
        let np = dirs.len();
        let base = into.len();
        into.resize(base + sel.len() * np, [0.0; W]);
        let out = &mut into[base..];
        for d in 0..np {
            self.seed_tan(w, &dirs[d], &sd[d]);
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.r[self.tan[reg as usize] as usize] = s[d][i];
            }
            lanes::run::<W>(&self.time_jvp, &mut w.r);
            for blk in &self.blocks {
                lanes::run::<W>(&blk.post_jvp, &mut w.r);
            }
            for (j, &reg) in sel.iter().enumerate() {
                let tr = self.tan[reg as usize];
                if tr != NO_TAN {
                    out[j * np + d] = w.r[tr as usize];
                }
            }
        }
    }

    /// Outputs and their derivatives with respect to every constant (RK methods); lanes are parameter sets.
    pub fn sensitivities<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<Sensitivity<W>, CoreError> {
        self.refuse_dae("sensitivities")?;
        let dirs: Vec<Seeds<W>> = (0..self.const_regs.len()).map(|d| std::array::from_fn(|_| vec![d])).collect();
        self.sensitivities_seeded(consts, times, selections, o, &dirs)
    }

    /// Derivatives of one parameter set with respect to constants `which`, W directions per sweep: the set is
    /// broadcast to the lanes and lane q of sweep b carries constant `which[b W + q]`. `dvalues[t][j][k]` (lane 0)
    /// is `d values[t][j] / d constant which[k]`.
    pub fn jacobian_lanes<const W: usize>(
        &self,
        consts: &[f64],
        which: &[usize],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<LaneJacobian, CoreError> {
        self.jacobian_lanes_from::<W>(consts, which, times, selections, o, None)
    }

    /// The one-lane forward run [`Compiled::jacobian_lanes_from`] can start from: [`Compiled::simulate`] at
    /// `consts` with the run recorded (at most [`FORWARD_RECORD_LIMIT`] numbers). Its outputs are the same bits as
    /// `simulate`'s. For a method without forward sensitivities (Radau5) the record is never used.
    pub fn forward_recorded(
        &self,
        consts: &[f64],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<Forward1, CoreError> {
        self.refuse_dae("sensitivities")?;
        let c1: Vec<[f64; 1]> = consts.iter().map(|&v| [v]).collect();
        let limit = if o.record_limit > 0 { o.record_limit } else { FORWARD_RECORD_LIMIT };
        let fo = SimOptions { record_limit: limit, ..recording(o) };
        let res = self.simulate_changes::<1>(Some(&c1), &[], times, selections, &fo)?;
        Ok(Forward1 {
            model: self.id,
            consts: consts.iter().map(|v| v.to_bits()).collect(),
            times: times.iter().map(|v| v.to_bits()).collect(),
            selections: selections.to_vec(),
            options: SimOptions { record_limit: 0, ..fo },
            res,
        })
    }

    /// [`Compiled::jacobian_lanes`] starting from a recorded forward run (`fwd`, from [`Compiled::forward_recorded`]
    /// with the same inputs) instead of running it again; the same bits. A record for other inputs is not used.
    pub fn jacobian_lanes_from<const W: usize>(
        &self,
        consts: &[f64],
        which: &[usize],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        fwd: Option<Forward1>,
    ) -> Result<LaneJacobian, CoreError> {
        self.jacobian_flat_from::<W>(consts, which, times, selections, o, fwd).map(FlatJacobian::nested)
    }

    /// [`Compiled::jacobian_lanes_from`] with the derivatives in one buffer; the same bits.
    pub fn jacobian_flat_from<const W: usize>(
        &self,
        consts: &[f64],
        which: &[usize],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        fwd: Option<Forward1>,
    ) -> Result<FlatJacobian, CoreError> {
        self.jacobian_flat_impl::<W>(consts, &[], None, which, times, selections, o, fwd)
    }

    /// [`Compiled::jacobian_flat_from`] with timed changes of constants (`changes[k] = (time, [(constant, value)])`,
    /// as [`Compiled::simulate_changes`]) and, when given, the start states `y0` (state order, as
    /// [`Compiled::simulate_from`]). A change sets a constant to a value that does not depend on the constants
    /// differentiated: from the change on, the constant's own direction no longer enters the rates (its tangent is
    /// zero), the states keep their tangents (states are continuous at a change), and the outputs at the change's time
    /// show the new values, as the forward run's do. With `y0` the states' tangents at `t0` are zero and the initial
    /// assignments evaluated again from them get theirs. Runge-Kutta methods, BDF and LSODA. Without
    /// changes and `y0` this is [`Compiled::jacobian_flat_from`] without a record, the same bits.
    pub fn jacobian_flat_changes<const W: usize>(
        &self,
        consts: &[f64],
        changes: &[(f64, Vec<(usize, f64)>)],
        y0: Option<&[f64]>,
        which: &[usize],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<FlatJacobian, CoreError> {
        self.jacobian_flat_impl::<W>(consts, changes, y0, which, times, selections, o, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn jacobian_flat_impl<const W: usize>(
        &self,
        consts: &[f64],
        changes: &[(f64, Vec<(usize, f64)>)],
        y0: Option<&[f64]>,
        which: &[usize],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        fwd: Option<Forward1>,
    ) -> Result<FlatJacobian, CoreError> {
        self.refuse_dae("sensitivities")?;
        if y0.is_some() && o.y0_mode != Y0Mode::State {
            return Err(CoreError::unsupported("sensitivities from initial values (y0_mode initial)", "y0_mode"));
        }
        let ch: Vec<(f64, Vec<(usize, [f64; W])>)> =
            changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v; W])).collect())).collect();
        let y0w: Option<Vec<[f64; W]>> = y0.map(|y| y.iter().map(|&v| [v; W]).collect());
        let inp = SweepInputs { changes: &ch, y0: y0w.as_deref() };
        let colour = self.direction_colours(which);
        let ncol = colour.iter().max().map_or(0, |&m| m + 1);
        if ncol == which.len() {
            return self.coloured_lanes::<W>(consts, inp, which, &colour, times, selections, o, fwd).map(|(j, _)| j);
        }
        // a shared lane with a non-finite derivative: a lane per constant instead. In a lane of its own a constant's
        // registers outside its support are exact zeros only while every coefficient is finite (0 * inf is NaN), and
        // a block's solve can mix in another constant's inf as 0 * inf; tangents propagate linearly, so a non-finite
        // value in any constant's own lane shows as a non-finite value of the shared lane too
        match self.coloured_lanes::<W>(consts, inp, which, &colour, times, selections, o, fwd) {
            Ok((j, true)) => Ok(j),
            Ok((_, false)) => {
                let own: Vec<usize> = (0..which.len()).collect();
                self.coloured_lanes::<W>(consts, inp, which, &own, times, selections, o, None).map(|(j, _)| j)
            }
            Err(e) => Err(e),
        }
    }

    /// [`Compiled::jacobian_lanes_from`] with the lane colouring `colour` (one entry per constant of `which`: lane
    /// `colour % W` of sweep `colour / W`); also whether every derivative of a shared lane is finite.
    #[allow(clippy::too_many_arguments)]
    fn coloured_lanes<const W: usize>(
        &self,
        consts: &[f64],
        inp: SweepInputs<'_, W>,
        which: &[usize],
        colour: &[usize],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        fwd: Option<Forward1>,
    ) -> Result<(FlatJacobian, bool), CoreError> {
        let c: Vec<[f64; W]> = consts.iter().map(|&v| [v; W]).collect();
        // lanes shared by constants whose directions never meet (`direction_colours`): a lane carries the sum of
        // their directions
        let mut members: Vec<Vec<usize>> = vec![vec![]; colour.iter().max().map_or(0, |&m| m + 1)];
        for (k, &col) in colour.iter().enumerate() {
            members[col].push(which[k]);
        }
        // the colours into sweeps by reach: widest supports first (a colour's constants have disjoint supports, so
        // its reach is their sum; no support: first), so the sweeps of the narrow colours reach few blocks and skip
        // the rest (`unreached_blocks`). Lane position p of the sweeps holds colour order[p]. Each lane's values are
        // its own, whatever lanes share its sweep.
        let sup = self.direction_supports();
        let reach =
            |col: usize| members[col].iter().map(|&k| sup[k].as_ref().map_or(usize::MAX, |v| v.len())).fold(0, usize::saturating_add);
        let mut order: Vec<usize> = (0..members.len()).collect();
        order.sort_by_key(|&col| std::cmp::Reverse(reach(col)));
        let mut pos = vec![0usize; members.len()];
        for (p, &col) in order.iter().enumerate() {
            pos[col] = p;
        }
        let dirs: Vec<Seeds<W>> = order
            .chunks(W)
            .map(|ch| std::array::from_fn(|q| ch.get(q).map(|&col| members[col].clone()).unwrap_or_default()))
            .collect();
        let sv = self.seeded_impl(Some(&c), inp, times, selections, o, &dirs, true, fwd)?;
        let values: Vec<Vec<f64>> = sv.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect();
        // lane q of sweep b is entry b W + q = position pos[colour] of a tangent chunk (one per time and selection)
        let (nsel, np, nk) = (selections.len(), sv.n_dirs, which.len());
        let flat = sv.d.as_flattened();
        let chunk = np * W;
        let shared: Vec<usize> = (0..members.len()).filter(|&col| members[col].len() > 1).collect();
        let finite = flat.chunks_exact(chunk.max(1)).all(|per_b| shared.iter().all(|&col| per_b[pos[col]].is_finite()));
        // which outputs belong to each constant of a shared lane: those whose tangent register is in its support (the
        // other constants of the lane contribute exact zeros to it); a lane of one constant is all its own
        // (a pure function of the model, `which`, `colour` and `selections`: kept for the next Jacobian)
        let not_own = self.lane_plans.not_own(which, colour, selections, || {
            let sup = self.direction_supports();
            (0..nk)
                .filter(|&k| members[colour[k]].len() > 1)
                .map(|k| {
                    let v = sup[which[k]].as_ref().expect("a constant without a support has a lane of its own");
                    (k, selections.iter().map(|&r| v.binary_search(&self.tan[r as usize]).is_err()).collect())
                })
                .collect()
        });
        // the sweep checked: one tangent chunk per output time and selection
        let nt = times.len();
        // every entry written once, in order (no zero fill first: ~205 KB per k1s10 Jacobian)
        let mut d = Vec::with_capacity(nt * nsel * nk);
        for per_b in flat.chunks_exact(chunk.max(1)) {
            d.extend(colour.iter().map(|&col| per_b[pos[col]]));
        }
        assert_eq!(d.len(), nt * nsel * nk, "one tangent chunk per output time and selection");
        for (k, out) in not_own.iter() {
            for (j, _) in out.iter().enumerate().filter(|(_, &o)| o) {
                for t in 0..nt {
                    d[(t * nsel + j) * nk + k] = 0.0;
                }
            }
        }
        Ok((FlatJacobian { values, d, n_sel: nsel, n_k: nk }, finite))
    }

    /// Outputs and their derivatives in the directions `dirs` (one sweep each).
    pub fn sensitivities_seeded<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        dirs: &[Seeds<W>],
    ) -> Result<Sensitivity<W>, CoreError> {
        self.refuse_dae("sensitivities")?;
        self.seeded_impl(consts, SweepInputs::NONE, times, selections, o, dirs, false, None).map(SensFlat::nested)
    }

    /// Tangents of the rest state (steady-state start, `steady.rs`) by the implicit function theorem, block by block
    /// in topological order. The rest-state iteration keeps a block's increment from its start in the range of the
    /// block's stoichiometry (basis Z, rank r), so ẏ*_b = ẏ0_b + Z ȧ with (Zᵀ J_bb Z) ȧ = -Zᵀ ḟ_b, where ḟ_b is the
    /// tangent of the block's rates at the rest state given ẏ0_b and the earlier blocks' ẏ* (time held at
    /// `t_hold`). Zᵀ J_bb Z is the matrix whose eigenvalues the acceptance requires to be stable (non-singular).
    /// A state at 0 (clamped by the rest start) gets tangent 0. `s` holds ẏ0 on entry and ẏ* on return.
    ///
    /// `settle` (`t0`): the rest state of `rest_state_settled`, where the constants and discrete variables an
    /// initial assignment sets are those of the rest state itself: ċ = C(ẏ*, θ̇), their tangents at the rest state
    /// (at `t0`). For a given ċ the pass above is exact and affine in ċ, so ċ solves (I − H) ċ = g, with g the ċ of
    /// one pass at ċ = 0 and H the ċ of one pass per unit ċ (seeds and ẏ0 zero; the same for every direction); one
    /// more pass at that ċ gives ẏ*. Solved per lane (no lane reads another). `sd` holds ċ on return.
    #[allow(clippy::too_many_arguments)]
    fn steady_tan<const W: usize>(
        &self,
        w: &mut Work<W>,
        t_hold: f64,
        y: &[[f64; W]],
        s: &mut [Vec<[f64; W]>],
        sd: &mut [Vec<[f64; W]>],
        dirs: &[Seeds<W>],
        settle: Option<f64>,
        start: Option<&[[f64; W]]>,
        sets: bool,
    ) -> Result<(), CoreError> {
        self.eval_at(w, t_hold, y);
        // per block and lane: the reduced matrix Zᵀ J Z, factored
        let mut red: Vec<Vec<RedLu>> = Vec::with_capacity(self.blocks.len());
        let mut jac: Vec<Vec<[f64; W]>> = Vec::with_capacity(self.blocks.len());
        for (bi, blk) in self.blocks.iter().enumerate() {
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            let jv: Vec<[f64; W]> = blk.jreg.iter().map(|&r| w.r[r as usize]).collect();
            let (n, r) = (blk.states.len(), blk.range_rank);
            let mut per_lane = Vec::with_capacity(W);
            for q in 0..W {
                let mut m = self.rest_reduced(bi, &jv, q);
                let mut piv = vec![[0.0f64; 1]; r];
                let mut good = pkt_linalg::linalg::lu_factor_lanes::<1>(r, &mut m, &mut piv)[0];
                // a pre-equilibration's neutral state (`steady.rs`), neutral too with the differentiated constants
                // free and no tangent on the states it starts at 0: its rate's tangent is 0, its own stays ẏ0
                if !good && n == 1 {
                    if let Some(y0) = start {
                        let free: Vec<u32> = dirs.iter().flat_map(|d| d[q].iter().map(|&c| self.const_regs[c])).collect();
                        let zero = |i: usize| y0[i][q] == 0.0 && s.iter().all(|d| d[i][q] == 0.0);
                        if self.neutral_state(w, q, blk.states[0], zero, &free) {
                            m = vec![[1.0]];
                            good = pkt_linalg::linalg::lu_factor_lanes::<1>(1, &mut m, &mut piv)[0];
                        }
                    }
                }
                let mut basis = None;
                if !good && n > 1 && sets {
                    if let Some(y0) = start {
                        let free: Vec<u32> = dirs.iter().flat_map(|d| d[q].iter().map(|&c| self.const_regs[c])).collect();
                        let zero = |i: usize| y0[i][q] == 0.0 && s.iter().all(|d| d[i][q] == 0.0);
                        if let Some((zb, rb)) = self.neutral_basis(bi, &jv, q, &self.neutral_set(w, q, zero, &free)) {
                            m = reduced_on(n, rb, &zb, blk, &jv, q);
                            piv = vec![[0.0f64; 1]; rb];
                            good = rb == 0 || pkt_linalg::linalg::lu_factor_lanes::<1>(rb, &mut m, &mut piv)[0];
                            basis = Some((zb, rb));
                        }
                    }
                }
                if !good {
                    return Err(CoreError::SolveFailed {
                        lane: Some(q),
                        reason: format!(
                            "steady-state sensitivities: singular reduced Jacobian in block {bi} ({}): the rest state                              is not isolated, its derivative is not defined",
                            self.block_names(bi)
                        ),
                        time: t_hold,
                    });
                }
                per_lane.push((m, piv, basis));
            }
            red.push(per_lane);
            jac.push(jv);
        }
        let Some(t0) = settle else {
            for d in 0..dirs.len() {
                self.steady_pass(w, y, &red, &jac, &mut s[d], &dirs[d], &sd[d]);
            }
            return Ok(());
        };
        let slots = self.ia_slots();
        let m = slots.len();
        let ns = self.n_states();
        let none: Seeds<W> = std::array::from_fn(|_| vec![]);
        // H, column by column: the ċ a pass gives from a unit ċ (no seed, ẏ0 = 0)
        let mut h: Vec<Vec<[f64; W]>> = Vec::with_capacity(m);
        for &slot in &slots {
            let mut sdj = vec![[0.0; W]; sd.first().map_or(0, |v| v.len())];
            sdj[slot] = [1.0; W];
            let mut sj = vec![[0.0; W]; ns];
            self.steady_pass(w, y, &red, &jac, &mut sj, &none, &sdj);
            h.push(self.ia_tangents(w, t0, t_hold, y, &sj));
        }
        // I - H per lane, factored
        let mut lus: Vec<(Vec<[f64; 1]>, Vec<[f64; 1]>)> = Vec::with_capacity(W);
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
                    reason: "steady-state sensitivities: the rest state and its initial assignments are singular \
                             (I - dC/dc)"
                        .into(),
                    time: t_hold,
                });
            }
            lus.push((a, piv));
        }
        for d in 0..dirs.len() {
            let mut sdd = sd[d].clone();
            for &slot in &slots {
                sdd[slot] = [0.0; W];
            }
            let mut sa = s[d].clone();
            self.steady_pass(w, y, &red, &jac, &mut sa, &dirs[d], &sdd);
            let g = self.ia_tangents(w, t0, t_hold, y, &sa);
            for (q, (a, piv)) in lus.iter().enumerate() {
                let mut v: Vec<[f64; 1]> = g.iter().map(|x| [x[q]]).collect();
                pkt_linalg::linalg::lu_solve_lanes::<1>(m, a, piv, &mut v);
                for (i, &slot) in slots.iter().enumerate() {
                    sdd[slot][q] = v[i][0];
                }
            }
            self.steady_pass(w, y, &red, &jac, &mut s[d], &dirs[d], &sdd);
            sd[d] = sdd;
        }
        Ok(())
    }

    /// Block `bi`'s reduced matrix Zᵀ J_bb Z of lane `q` (row major, r x r) from its Jacobian entries `jv`.
    pub(crate) fn rest_reduced<const W: usize>(&self, bi: usize, jv: &[[f64; W]], q: usize) -> Vec<[f64; 1]> {
        let blk = &self.blocks[bi];
        let (n, r) = (blk.states.len(), blk.range_rank);
        let z = &blk.range_basis;
        // J Z (n x r), then Zᵀ (J Z)
        let mut jz = vec![0.0; n * r];
        for (e, &(a, b)) in blk.jent.iter().enumerate() {
            for c in 0..r {
                jz[a as usize * r + c] += jv[e][q] * z[c * n + b as usize];
            }
        }
        let mut m = vec![[0.0f64; 1]; r * r];
        for i in 0..r {
            for c in 0..r {
                let mut acc = 0.0;
                for k in 0..n {
                    acc += z[i * n + k] * jz[k * r + c];
                }
                m[i * r + c] = [acc];
            }
        }
        m
    }

    /// The basis `Z' = Z B` (orthonormal columns, n x r', column-major) of the block's increments that leave its
    /// neutral states (`set`, see `Compiled::neutral_set`) unchanged: `B` spans the null space of `Z_N`, so `Z'` spans
    /// `{v : W^T v = 0, v_N = 0}`, the space the pre-equilibration's stability check judged with
    /// `SimOptions::neutral_sets`. None: the block has no neutral state, or a rate of N depends on a state outside N
    /// here (the structure the check needs).
    pub(crate) fn neutral_basis<const W: usize>(&self, bi: usize, jv: &[[f64; W]], q: usize, set: &[bool]) -> Option<(Vec<f64>, usize)> {
        let blk = &self.blocks[bi];
        let (n, r) = (blk.states.len(), blk.range_rank);
        let is_n: Vec<bool> = blk.states.iter().map(|&g| set[g]).collect();
        if !is_n.iter().any(|&b| b) {
            return None;
        }
        for (e, &(a, b)) in blk.jent.iter().enumerate() {
            if is_n[a as usize] && !is_n[b as usize] && jv[e][q] != 0.0 {
                return None;
            }
        }
        let z = &blk.range_basis;
        // the columns of Z, projected step by step off each neutral row: Gram-Schmidt on the rows Z_N (orthonormal
        // u_k spanning them), then Z (I - sum u_k u_k^T) has zero rows N and spans Z null(Z_N)
        let nn: Vec<usize> = (0..n).filter(|&a| is_n[a]).collect();
        let mut us: Vec<Vec<f64>> = vec![];
        for &a in &nn {
            let mut u: Vec<f64> = (0..r).map(|c| z[c * n + a]).collect();
            for _ in 0..2 {
                for v in &us {
                    let d: f64 = (0..r).map(|c| u[c] * v[c]).sum();
                    for c in 0..r {
                        u[c] -= d * v[c];
                    }
                }
            }
            let norm = u.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-10 {
                us.push(u.into_iter().map(|x| x / norm).collect());
            }
        }
        // B: an orthonormal basis of the complement of span(us) in R^r (Gram-Schmidt over the unit vectors)
        let mut bs: Vec<Vec<f64>> = vec![];
        for e in 0..r {
            if bs.len() + us.len() == r {
                break;
            }
            let mut v = vec![0.0; r];
            v[e] = 1.0;
            for _ in 0..2 {
                for x in us.iter().chain(&bs) {
                    let d: f64 = (0..r).map(|c| v[c] * x[c]).sum();
                    for c in 0..r {
                        v[c] -= d * x[c];
                    }
                }
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-8 {
                bs.push(v.into_iter().map(|x| x / norm).collect());
            }
        }
        let rb = bs.len();
        let mut zb = vec![0.0; n * rb];
        for (c, b) in bs.iter().enumerate() {
            for k in 0..n {
                // exactly 0 on N (the projection leaves rounding there)
                zb[c * n + k] = if is_n[k] { 0.0 } else { (0..r).map(|j| z[j * n + k] * b[j]).sum() };
            }
        }
        Some((zb, rb))
    }

    /// The names of block `bi`'s states, for a refusal.
    pub(crate) fn block_names(&self, bi: usize) -> String {
        self.blocks[bi].states.iter().map(|&s| self.state_ids[s].as_str()).collect::<Vec<_>>().join(", ")
    }

    /// The Newton step of the combined rest-state system `G(y) = f(y, c(y)) = 0` (`c` the initial assignments'
    /// targets, `steady.rs`'s `rest_settle` "newton"), per lane: `d = -(J_y + J_c dc/dy)^{-1} G`, with `d` in the
    /// range of every block's stoichiometry (the conserved totals stay). The registers hold `(t_hold, y, c(y))`;
    /// `f` is `G(y)`. By Sherman-Morrison-Woodbury on the low-rank term: with `J_y` solved block by block in the
    /// topological order (block lower triangular), `u = -J_y^{-1} G`, `V = -J_y^{-1} J_c`, then
    /// `(I - dc/dy V) a = dc/dy u` and `d = u + V a`. No target matrix is formed: the system in `a` is solved by
    /// `rest_krylov` from products `V a` (one solve with the tangent tapes seeded with the target tangent `a`) and
    /// `dc/dy x` (the rest iteration's initial-assignment tangent tape). False: a lane whose matrices could not be
    /// factored or whose step is not finite.
    pub(crate) fn rest_newton_step<const W: usize>(
        &self,
        w: &mut Work<W>,
        t0: f64,
        t_hold: f64,
        y: &[[f64; W]],
        f: &[[f64; W]],
        tol: f64,
    ) -> (Vec<[f64; W]>, [bool; W]) {
        self.eval_at(w, t_hold, y);
        let mut ok = [true; W];
        // -J per block, factored (1/h = 0); with conservation laws, bordered
        let mut borders: Vec<Option<Border<W>>> = Vec::with_capacity(self.blocks.len());
        for (bi, blk) in self.blocks.iter().enumerate() {
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            let h = [f64::INFINITY; W];
            let (border, good) = if blk.range_rank < blk.states.len() {
                let mut b = Border::<W>::new(self, bi);
                let good = self.bordered_factor(w, bi, &h, &mut b);
                (Some(b), good)
            } else {
                (None, self.factor_shifted(w, bi, &h))
            };
            for q in 0..W {
                ok[q] &= good[q];
            }
            borders.push(border);
        }
        let none: Seeds<W> = std::array::from_fn(|_| vec![]);
        let zero_sd = vec![[0.0; W]; self.discrete_regs.len() + self.ia_const_regs.len()];
        // the precision of each target at this point (that of the rest state: `1e-4 tol + 1e-12 |c|`)
        let scale: Vec<[f64; W]> = self
            .ia_target_regs
            .iter()
            .map(|&r| std::array::from_fn(|q| 1e-4 * tol + 1e-12 * w.r[r as usize][q].abs()))
            .collect();
        let u = self.rest_solve(w, &mut borders, &none, &zero_sd, Some(f));
        let du = self.rest_ia_of(w, t0, t_hold, y, &u);
        let d = self.rest_krylov(w, &mut borders, t0, t_hold, y, u, du, &scale, &mut ok);
        (d, ok)
    }

    /// `d = u + V a` with `(I - dc/dy V) a = du` (`rest_newton_step`), per lane, by restarted GMRES
    /// (`KRYLOV_RESTART` vectors, at most `KRYLOV_CYCLES` starts) on the target space, one `rest_solve` per
    /// iteration. Residuals are measured entry by entry in units of the target's precision `scale`; a lane stops at a
    /// 2-norm of at most `max(KRYLOV_FORCING * |du|, KRYLOV_FLOOR)`: at the floor the linear error is far under the
    /// precision the Newton iteration stops at, and far from the root the forcing term keeps the Newton iteration's
    /// linear rate at `KRYLOV_FORCING`. A lane that does not get there keeps its last iterate (the damping of `rest_newton` judges
    /// the step). Lanes share the solves and nothing else.
    #[allow(clippy::too_many_arguments)]
    fn rest_krylov<const W: usize>(
        &self,
        w: &mut Work<W>,
        borders: &mut [Option<Border<W>>],
        t0: f64,
        t_hold: f64,
        y: &[[f64; W]],
        u: Vec<[f64; W]>,
        du: Vec<[f64; W]>,
        scale: &[[f64; W]],
        ok: &mut [bool; W],
    ) -> Vec<[f64; W]> {
        let debug = std::env::var_os("PKTCORE_DEBUG_STEADY").is_some();
        let slots = self.ia_slots();
        let m = slots.len();
        let none: Seeds<W> = std::array::from_fn(|_| vec![]);
        let zero_sd = vec![[0.0; W]; self.discrete_regs.len() + self.ia_const_regs.len()];
        let norm = |v: &[f64]| v.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut d = u.clone();
        let mut a = vec![[0.0f64; W]; m];
        let mut r = du.clone();
        let mut live = *ok;
        let mut want = [0.0f64; W];
        let mut used = [0usize; W];
        for cycle in 0..KRYLOV_CYCLES {
            // per lane: the Arnoldi basis, the rotated Hessenberg matrix by columns, its rotations and right side
            let mut basis: [Vec<Vec<f64>>; W] = std::array::from_fn(|_| vec![]);
            let mut upper: [Vec<Vec<f64>>; W] = std::array::from_fn(|_| vec![]);
            let mut turn: [Vec<(f64, f64)>; W] = std::array::from_fn(|_| vec![]);
            let mut rhs: [Vec<f64>; W] = std::array::from_fn(|_| vec![]);
            let mut active = [false; W];
            for q in 0..W {
                if !live[q] {
                    continue;
                }
                let mut v: Vec<f64> = r.iter().zip(scale).map(|(r, s)| r[q] / s[q]).collect();
                let beta = norm(&v);
                if cycle == 0 {
                    want[q] = (KRYLOV_FORCING * beta).max(KRYLOV_FLOOR);
                }
                if !beta.is_finite() {
                    ok[q] = false;
                    live[q] = false;
                } else if beta <= want[q] {
                    live[q] = false;
                } else {
                    v.iter_mut().for_each(|v| *v /= beta);
                    basis[q].push(v);
                    rhs[q].push(beta);
                    active[q] = true;
                }
            }
            if !active.iter().any(|&a| a) {
                break;
            }
            // z_j = V (scale q_j), the state directions of the basis
            let mut z: Vec<Vec<[f64; W]>> = vec![];
            for j in 0..m.min(KRYLOV_RESTART) {
                if !active.iter().any(|&a| a) {
                    break;
                }
                let mut sd = zero_sd.clone();
                for q in (0..W).filter(|&q| active[q]) {
                    for (i, &slot) in slots.iter().enumerate() {
                        sd[slot][q] = basis[q][j][i] * scale[i][q];
                    }
                }
                let zj = self.rest_solve(w, borders, &none, &sd, None);
                let h = self.rest_ia_of(w, t0, t_hold, y, &zj);
                z.push(zj);
                for q in 0..W {
                    if !active[q] {
                        continue;
                    }
                    used[q] += 1;
                    let mut next: Vec<f64> = (0..m).map(|i| basis[q][j][i] - h[i][q] / scale[i][q]).collect();
                    let mut col = Vec::with_capacity(j + 2);
                    for b in &basis[q] {
                        let c: f64 = b.iter().zip(&next).map(|(b, v)| b * v).sum();
                        for (v, b) in next.iter_mut().zip(b) {
                            *v -= c * b;
                        }
                        col.push(c);
                    }
                    let below = norm(&next);
                    for (i, &(c, s)) in turn[q].iter().enumerate() {
                        (col[i], col[i + 1]) = (c * col[i] + s * col[i + 1], c * col[i + 1] - s * col[i]);
                    }
                    let length = libm::hypot(col[j], below);
                    if !(length > 0.0 && length.is_finite()) {
                        // a singular (or non-finite) column: the step from the columns before it
                        ok[q] &= j > 0 || cycle > 0;
                        active[q] = false;
                        live[q] = false;
                        continue;
                    }
                    let (c, s) = (col[j] / length, below / length);
                    col[j] = length;
                    turn[q].push((c, s));
                    let g = rhs[q][j];
                    rhs[q][j] = c * g;
                    rhs[q].push(-s * g);
                    upper[q].push(col);
                    if (s * g).abs() <= want[q] {
                        active[q] = false;
                        live[q] = false;
                    } else if below > 0.0 {
                        next.iter_mut().for_each(|v| *v /= below);
                        basis[q].push(next);
                    } else {
                        active[q] = false;
                    }
                }
            }
            for q in 0..W {
                let k = upper[q].len();
                if k == 0 {
                    continue;
                }
                let mut x = rhs[q][..k].to_vec();
                for j in (0..k).rev() {
                    x[j] /= upper[q][j][j];
                    for i in 0..j {
                        x[i] -= upper[q][j][i] * x[j];
                    }
                }
                for (j, &x) in x.iter().enumerate() {
                    for (i, a) in a.iter_mut().enumerate() {
                        a[q] += x * basis[q][j][i] * scale[i][q];
                    }
                    for (d, z) in d.iter_mut().zip(&z[j]) {
                        d[q] += x * z[q];
                    }
                }
            }
            if !live.iter().any(|&l| l) {
                break;
            }
            // the residual of the restart: du - a + dc/dy (V a), V a = d - u
            let va: Vec<[f64; W]> = d.iter().zip(&u).map(|(d, u)| std::array::from_fn(|q| d[q] - u[q])).collect();
            let h = self.rest_ia_of(w, t0, t_hold, y, &va);
            for (i, r) in r.iter_mut().enumerate() {
                *r = std::array::from_fn(|q| du[i][q] - a[i][q] + h[i][q]);
            }
        }
        if debug {
            eprintln!("rest krylov: {m} targets, iterations per lane {used:?}");
        }
        d
    }

    /// `x` with `-J_y x = f + (the rates' tangents from the earlier blocks' x and the seeds)`, block by block with the
    /// factors of `rest_newton_step` (`f` None: zero).
    fn rest_solve<const W: usize>(
        &self,
        w: &mut Work<W>,
        borders: &mut [Option<Border<W>>],
        dir: &Seeds<W>,
        sd: &[[f64; W]],
        f: Option<&[[f64; W]]>,
    ) -> Vec<[f64; W]> {
        self.seed_tan(w, dir, sd);
        lanes::run::<W>(&self.time_jvp, &mut w.r);
        let mut x = vec![[0.0; W]; self.n_states()];
        for (bi, blk) in self.blocks.iter().enumerate() {
            lanes::run::<W>(&blk.val_jvp, &mut w.r);
            for (k, &st) in blk.states.iter().enumerate() {
                let tan = w.r[self.tan[blk.freg[k] as usize] as usize];
                w.rhs[k] = std::array::from_fn(|q| tan[q] + f.map_or(0.0, |f| f[st][q]));
            }
            match borders[bi].as_mut() {
                Some(b) => self.bordered_solve(w, bi, b),
                None => self.solve_shifted(w, bi),
            }
            for (k, &st) in blk.states.iter().enumerate() {
                x[st] = w.rhs[k];
                w.r[self.tan[blk.sreg[k] as usize] as usize] = w.rhs[k];
            }
            lanes::run::<W>(&blk.post_jvp, &mut w.r);
        }
        x
    }

    /// `dc/dy x`: the initial assignments' targets' tangents from the states' tangents `x` alone.
    fn rest_ia_of<const W: usize>(&self, w: &mut Work<W>, t0: f64, t_hold: f64, y: &[[f64; W]], x: &[[f64; W]]) -> Vec<[f64; W]> {
        self.zero_tan(w);
        self.ia_tangents(w, t0, t_hold, y, x)
    }

    /// One pass of `steady_tan` for one direction: `s_d` (ẏ0 on entry, ẏ* given the tangents in `sd_d` on return).
    #[allow(clippy::too_many_arguments)]
    fn steady_pass<const W: usize>(
        &self,
        w: &mut Work<W>,
        y: &[[f64; W]],
        red: &[Vec<RedLu>],
        jac: &[Vec<[f64; W]>],
        s_d: &mut [[f64; W]],
        dir: &Seeds<W>,
        sd_d: &[[f64; W]],
    ) {
        self.seed_tan(w, dir, sd_d);
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[self.tan[reg as usize] as usize] = s_d[i];
        }
        lanes::run::<W>(&self.time_jvp, &mut w.r);
        for (bi, blk) in self.blocks.iter().enumerate() {
            lanes::run::<W>(&blk.val_jvp, &mut w.r);
            let (n, r) = (blk.states.len(), blk.range_rank);
            // ḟ_b = tan(f_b) from everything else + J_bb ẏ0_b
            let mut fd: Vec<[f64; W]> = blk.freg.iter().map(|&f| w.r[self.tan[f as usize] as usize]).collect();
            for (e, &(a, b)) in blk.jent.iter().enumerate() {
                let x = s_d[blk.states[b as usize]];
                for q in 0..W {
                    fd[a as usize][q] += jac[bi][e][q] * x[q];
                }
            }
            for q in 0..W {
                let (m, piv, basis) = &red[bi][q];
                let (z, r) = match basis {
                    Some((zb, rb)) => (zb.as_slice(), *rb),
                    None => (blk.range_basis.as_slice(), r),
                };
                let mut v: Vec<[f64; 1]> = (0..r).map(|c| [-(0..n).map(|k| z[c * n + k] * fd[k][q]).sum::<f64>()]).collect();
                pkt_linalg::linalg::lu_solve_lanes::<1>(r, m, piv, &mut v);
                for (k, &st) in blk.states.iter().enumerate() {
                    let dy: f64 = (0..r).map(|c| z[c * n + k] * v[c][0]).sum();
                    s_d[st][q] = if y[st][q] == 0.0 { 0.0 } else { s_d[st][q] + dy };
                }
            }
            for (k, &st) in blk.states.iter().enumerate() {
                w.r[self.tan[blk.sreg[k] as usize] as usize] = s_d[st];
            }
            lanes::run::<W>(&blk.post_jvp, &mut w.r);
        }
    }

    /// The tangents of the initial assignments' targets (constants, discrete variables; `ia_target_regs` order) at
    /// the rest state `y` (time `t0`) from the states' tangents `s_d` and the seeds in the registers; the primal is
    /// then back at `t_hold`.
    pub(crate) fn ia_tangents<const W: usize>(&self, w: &mut Work<W>, t0: f64, t_hold: f64, y: &[[f64; W]], s_d: &[[f64; W]]) -> Vec<[f64; W]> {
        w.r[0] = [t0; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
            w.r[self.tan[reg as usize] as usize] = s_d[i];
        }
        lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
        lanes::run::<W>(&self.rest_ia_jvp, &mut w.r);
        let c: Vec<[f64; W]> = self.ia_target_regs.iter().map(|&r| w.r[self.tan[r as usize] as usize]).collect();
        self.eval_at(w, t_hold, y);
        c
    }

    /// Where each target of `ia_target_regs` keeps its tangent in a direction's `sd`: a discrete variable at its
    /// own index, a constant after the discrete variables (`seed_tan`).
    pub(crate) fn ia_slots(&self) -> Vec<usize> {
        let nd = self.discrete_regs.len();
        self.ia_target_regs
            .iter()
            .map(|r| match self.discrete_regs.iter().position(|d| d == r) {
                Some(j) => j,
                None => nd + self.ia_const_regs.iter().position(|c| c == r).expect("a constant target"),
            })
            .collect()
    }

    /// Per direction of a sweep and per block: whether no constant of the direction's lanes reaches the block, i.e.
    /// no register the block's tangent work writes (its value and post tangent tapes' destinations, its states'
    /// tangents) is in the union of their supports ([`direction_supports`](Self::direction_supports)); with, per
    /// block, the sorted registers of those a skipped block writes zeros to: the ones a later block of the stage reads
    /// (its tangent tapes' operands, its rates' tangents `ftan`). Every other one is not read again before a stage's
    /// seeding (`seed_tan_stage`: a register a block reads before the stage writes it is zeroed there). A constant
    /// without a support reaches every block.
    fn unreached_blocks<const W: usize>(
        &self,
        dirs: &[Seeds<W>],
        stan: &[Vec<u32>],
        ftan: &[Vec<u32>],
    ) -> (Vec<Vec<bool>>, Vec<Vec<u32>>) {
        let nb = self.blocks.len();
        let dests: Vec<Vec<u32>> = self
            .blocks
            .iter()
            .zip(stan)
            .map(|(b, st)| {
                let mut v: Vec<u32> =
                    b.val_jvp.iter().chain(b.post_jvp.iter()).map(|i| i.d).chain(st.iter().copied()).filter(|&r| r != NO_TAN).collect();
                v.sort_unstable();
                v.dedup();
                v
            })
            .collect();
        let sup = self.direction_supports();
        let n = dests.iter().flatten().map(|&r| r as usize + 1).max().unwrap_or(0);
        let mut mark = vec![false; n];
        let skip = dirs
            .iter()
            .map(|dir| {
                mark.fill(false);
                for &k in dir.iter().flatten() {
                    let Some(v) = &sup[k] else { return vec![false; nb] };
                    for &r in v {
                        if let Some(m) = mark.get_mut(r as usize) {
                            *m = true;
                        }
                    }
                }
                dests.iter().map(|ds| !ds.iter().any(|&r| mark[r as usize])).collect()
            })
            .collect();
        // the registers read by the blocks after each block (in stage order), built from the last block back
        let mut later: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut zero: Vec<Vec<u32>> = vec![Vec::new(); nb];
        for bi in (0..nb).rev() {
            zero[bi] = dests[bi].iter().copied().filter(|r| later.contains(r)).collect();
            let b = &self.blocks[bi];
            later.extend(b.val_jvp.iter().chain(b.post_jvp.iter()).flat_map(|i| [i.a, i.b, i.c]));
            later.extend(ftan[bi].iter().copied());
        }
        (skip, zero)
    }

    /// Structural support of each constant's forward-sensitivity direction: the tangent registers that can be
    /// non-zero when the constant alone is seeded, sorted. The closure, over every register a tangent tape reads or
    /// writes, follows each tangent tape's instructions (operands to destination), each block's solve (the block's
    /// rates and states all-to-all: the stage solves, the rest state's), the events' assignments (value to target)
    /// and the initial tapes; it ignores the order of the instructions and every coefficient, so it holds every
    /// register the direction can reach (a temporary shared by unrelated values only joins supports). `None`: an
    /// event's time reads the constant (forward sensitivities refuse it). Computed once per compiled model.
    #[doc(hidden)]
    pub fn direction_supports(&self) -> &[Option<Vec<u32>>] {
        self.supports.get_or_init(|| self.compute_supports())
    }

    fn compute_supports(&self) -> Vec<Option<Vec<u32>>> {
        use std::collections::HashSet;
        let tapes = || {
            [&self.time_jvp, &self.const_jvp, &self.time_var_jvp, &self.init_jvp, &self.rest_ia_jvp]
                .into_iter()
                .chain(self.blocks.iter().flat_map(|b| [&b.val_jvp, &b.post_jvp]))
                .chain(self.events.iter().map(|e| &e.value_jvp))
        };
        let tan = |r: u32| self.tan[r as usize];
        let mut edges: Vec<(u32, u32)> = vec![];
        for t in tapes() {
            for i in t {
                for r in [i.a, i.b, i.c] {
                    if r != i.d {
                        edges.push((r, i.d));
                    }
                }
            }
        }
        for blk in &self.blocks {
            let regs: Vec<u32> = blk.sreg.iter().chain(&blk.freg).map(|&r| tan(r)).filter(|&r| r != NO_TAN).collect();
            for &a in &regs {
                for &b in &regs {
                    if a != b {
                        edges.push((a, b));
                    }
                }
            }
        }
        for ev in &self.events {
            for &(target, value) in &ev.assign {
                let (v, t) = (tan(value), tan(target));
                if v != NO_TAN && t != NO_TAN && v != t {
                    edges.push((v, t));
                }
            }
        }
        // the tangent side: the tangent registers and the registers the tangent tapes write; a primal register a
        // tape reads (a coefficient) is never reached, as no tangent flows into it
        let side: HashSet<u32> =
            self.tan_regs.iter().copied().chain(tapes().flat_map(|t| t.iter().map(|i| i.d))).collect();
        let n = edges.iter().map(|&(a, b)| a.max(b) as usize + 1).chain(side.iter().map(|&r| r as usize + 1)).max().unwrap_or(0);
        let mut start = vec![0usize; n + 1];
        for &(a, b) in &edges {
            if side.contains(&a) && side.contains(&b) {
                start[a as usize + 1] += 1;
            }
        }
        for i in 0..n {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut to = vec![0u32; start[n]];
        for &(a, b) in &edges {
            if side.contains(&a) && side.contains(&b) {
                to[fill[a as usize]] = b;
                fill[a as usize] += 1;
            }
        }
        let timed: HashSet<usize> = self.events.iter().flat_map(|e| e.consts.iter().copied()).collect();
        let mut mark = vec![usize::MAX; n];
        (0..self.const_regs.len())
            .map(|c| {
                if timed.contains(&c) {
                    return None;
                }
                let r0 = tan(self.const_regs[c]);
                let mut out = vec![];
                if r0 == NO_TAN || !side.contains(&r0) {
                    return Some(out);
                }
                let mut stack = vec![r0];
                mark[r0 as usize] = c;
                while let Some(r) = stack.pop() {
                    out.push(r);
                    for &x in &to[start[r as usize]..start[r as usize + 1]] {
                        if mark[x as usize] != c {
                            mark[x as usize] = c;
                            stack.push(x);
                        }
                    }
                }
                out.sort_unstable();
                Some(out)
            })
            .collect()
    }

    /// Lane colouring of the sensitivity directions of the constants `which`: constants of one colour have disjoint
    /// [`direction_supports`](Self::direction_supports), so one lane can carry the sum of their directions and each
    /// register (each output) gets the derivative of at most one of them. Greedy, largest support first; a constant
    /// without a support (`None`) gets a colour of its own. With [`share_lanes`] off, every constant its own colour.
    /// Returns the colour of each entry of `which`; colours are numbered from 0 in order of first use.
    #[doc(hidden)]
    pub fn direction_colours(&self, which: &[usize]) -> Vec<usize> {
        if !SHARE_LANES.load(std::sync::atomic::Ordering::Relaxed) {
            return (0..which.len()).collect();
        }
        // a pure function of the model and `which`: a fit asks for the same colouring at every Jacobian
        self.lane_plans.colours(which, || self.compute_colours(which))
    }

    fn compute_colours(&self, which: &[usize]) -> Vec<usize> {
        let sup = self.direction_supports();
        let words = sup.iter().flatten().flat_map(|v| v.last()).map(|&r| r as usize + 1).max().unwrap_or(0).div_ceil(64);
        let mut order: Vec<usize> = (0..which.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(sup[which[k]].as_ref().map_or(usize::MAX, |v| v.len())));
        // per colour: the registers taken (None: a colour that takes no other constant)
        let mut taken: Vec<Option<Vec<u64>>> = vec![];
        let mut colour = vec![0usize; which.len()];
        for k in order {
            let Some(v) = &sup[which[k]] else {
                colour[k] = taken.len();
                taken.push(None);
                continue;
            };
            let fits = |t: &Vec<u64>| v.iter().all(|&r| t[r as usize / 64] & (1 << (r % 64)) == 0);
            let c = match taken.iter().position(|t| t.as_ref().is_some_and(fits)) {
                Some(c) => c,
                None => {
                    taken.push(Some(vec![0; words]));
                    taken.len() - 1
                }
            };
            let t = taken[c].as_mut().expect("a colour that takes constants");
            for &r in v {
                t[r as usize / 64] |= 1 << (r % 64);
            }
            colour[k] = c;
        }
        // renumber by first use in `which` order
        let mut renum = vec![usize::MAX; taken.len()];
        let mut next = 0;
        for c in colour.iter_mut() {
            if renum[*c] == usize::MAX {
                renum[*c] = next;
                next += 1;
            }
            *c = renum[*c];
        }
        colour
    }

    /// Registers the tangent tapes read that are not tangents (primal values, literals, temporaries).
    pub(crate) fn tangent_reads(&self) -> Vec<u32> {
        let tan: std::collections::HashSet<u32> = self.tan_regs.iter().copied().collect();
        let mut seen = std::collections::HashSet::new();
        let tapes = [&self.time_jvp, &self.const_jvp, &self.time_var_jvp]
            .into_iter()
            .chain(self.blocks.iter().flat_map(|b| [&b.val_jvp, &b.post_jvp]))
            .chain(self.events.iter().map(|e| &e.value_jvp));
        for t in tapes {
            for i in t {
                for r in [i.a, i.b, i.c] {
                    if !tan.contains(&r) {
                        seen.insert(r);
                    }
                }
            }
        }
        let mut v: Vec<u32> = seen.into_iter().collect();
        v.sort_unstable();
        v
    }

    /// The registers of `tangent_reads` that the step loop of the broadcast sensitivities can change: the time, the
    /// states, the discrete variables and every destination of a tape run in that loop, on one lane or on all (a
    /// superset), split in two. The first part is refreshed from the one-lane run at every stage; the others of
    /// `tangent_reads` (constants, constant assignments, literals) keep the values the copy before the loop gives
    /// them, as nothing in the loop writes them. Copied are the run's own values (time, states, discrete variables,
    /// set outside the tapes) and the registers the stage's tangent sequence (`time_var_jvp`, then each block's
    /// `val_jvp` and `post_jvp`, the order of the step loop) reads before it writes them. The second part is the
    /// other registers tapes write: the sequence's temporaries (written before read), and the registers it does
    /// not read at all (at k1s10 323 of 394: temporaries of `const_jvp` and `time_jvp`, which run outside the stage
    /// loop). A copy into one would be overwritten, or not read, before the next copy: the sequence runs after
    /// every copy (once per direction), and the other tapes the loop runs with tangents (`fire_tan`, `out_tan`)
    /// evaluate the primal registers themselves first (`eval_at`). The test hook `poison_stage_tangents` makes the
    /// second part NaN at each stage (`tests/stage_tangents.rs`). Computed once at compile time; both parts sorted.
    pub(crate) fn tangent_reads_stage(&self) -> (Vec<u32>, Vec<u32>) {
        // the run's own values, set outside the tapes: the time, the states, the discrete variables
        let own: std::collections::HashSet<u32> =
            std::iter::once(0).chain(self.state_regs.iter().chain(&self.discrete_regs).copied()).collect();
        let mut written = own.clone();
        let tapes = [&self.time_tape, &self.time_jvp, &self.const_jvp, &self.time_var_jvp]
            .into_iter()
            .chain(self.blocks.iter().flat_map(|b| [&b.inner_val, &b.post, &b.inner_jac, &b.val_jvp, &b.post_jvp]))
            .chain(self.events.iter().flat_map(|e| [&e.value_tape, &e.value_jvp, &e.time_tape]));
        for t in tapes {
            written.extend(t.iter().map(|i| i.d));
        }
        // the stage's tangent sequence in run order; an instruction reads its operands before it writes `d`
        let mut read: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let mut first_written: std::collections::HashSet<u32> = std::collections::HashSet::new();
        let seq = std::iter::once(&self.time_var_jvp).chain(self.blocks.iter().flat_map(|b| [&b.val_jvp, &b.post_jvp]));
        for t in seq {
            for i in t.iter() {
                for r in [i.a, i.b, i.c] {
                    if !first_written.contains(&r) {
                        read.insert(r);
                    }
                }
                if !read.contains(&i.d) {
                    first_written.insert(i.d);
                }
            }
        }
        self.tangent_reads.iter().copied().filter(|r| written.contains(r)).partition(|r| read.contains(r) || own.contains(r))
    }

    /// `bcast`: every lane holds the same parameter set (`jacobian_lanes`). Then the primal work runs once, on one
    /// lane: the forward run, the recomputed steps, the block Jacobians and one factorisation of I - g J_bb per stage
    /// and block for all directions; the tangent tapes run on the W lanes with the primal registers they read copied
    /// in. Bit-identical to the lane version (same operations on the same values).
    #[allow(clippy::too_many_arguments)]
    fn seeded_impl<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        inp: SweepInputs<'_, W>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        dirs: &[Seeds<W>],
        bcast: bool,
        fwd1: Option<Forward1>,
    ) -> Result<SensFlat<W>, CoreError> {
        if o.factor_precision != crate::solver::FactorPrecision::Double {
            return Err(CoreError::unsupported("forward sensitivities with single-precision factors", "factor_precision"));
        }
        // the multistep sweep is its own copy of the body (`MS`): the Runge-Kutta one has none of its code
        if matches!(o.method, crate::rk::Method::Bdf | crate::rk::Method::Lsoda) {
            #[cfg(target_arch = "x86_64")]
            if W > 1 && lanes::has_avx2() {
                // SAFETY: AVX2 was detected at run time
                return unsafe { self.seeded_avx2::<W, true>(consts, inp, times, selections, o, dirs, bcast, fwd1) };
            }
            return self.seeded_body::<W, true>(consts, inp, times, selections, o, dirs, bcast, fwd1);
        }
        #[cfg(target_arch = "x86_64")]
        if W > 1 && lanes::has_avx2() {
            // SAFETY: AVX2 was detected at run time
            return unsafe { self.seeded_avx2::<W, false>(consts, inp, times, selections, o, dirs, bcast, fwd1) };
        }
        self.seeded_body::<W, false>(consts, inp, times, selections, o, dirs, bcast, fwd1)
    }

    /// [`Self::seeded_body`] compiled for AVX2: the lane loops four wide instead of two. The same IEEE operations
    /// in the same order (Rust neither fuses a multiply and an add nor reorders a sum), so the same bits.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn seeded_avx2<const W: usize, const MS: bool>(
        &self,
        consts: Option<&[[f64; W]]>,
        inp: SweepInputs<'_, W>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        dirs: &[Seeds<W>],
        bcast: bool,
        fwd1: Option<Forward1>,
    ) -> Result<SensFlat<W>, CoreError> {
        self.seeded_body::<W, MS>(consts, inp, times, selections, o, dirs, bcast, fwd1)
    }

    /// The sweep: the forward run, the setup (initial tangents, steady start, events at t0, outputs at t0), then
    /// the step loop of the method's family: `MS` BDF and LSODA (`ms_sweep`), otherwise Runge-Kutta.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn seeded_body<const W: usize, const MS: bool>(
        &self,
        consts: Option<&[[f64; W]]>,
        inp: SweepInputs<'_, W>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        dirs: &[Seeds<W>],
        bcast: bool,
        fwd1: Option<Forward1>,
    ) -> Result<SensFlat<W>, CoreError> {
        self.refuse_rate_derivatives(selections, "forward sensitivities")?;
        if !o.method.has_forward_sensitivities() {
            return Err(CoreError::Input(format!(
                "forward sensitivities need a Runge-Kutta method, BDF or LSODA, not {}",
                o.method.name()
            )));
        }
        // None: BDF or LSODA (the sweep replays the run's recorded operations, `ms_sweep`)
        let tab = o.method.tableau();
        if MS != tab.is_none() {
            return Err(CoreError::Input(format!("internal: the sweep for {} taken with the wrong step loop", o.method.name())));
        }
        let c: Vec<[f64; W]> = match consts {
            Some(c) => c.to_vec(),
            None => self.const_default.iter().map(|&v| [v; W]).collect(),
        };
        // the forward run records every accepted step, its start state, its stages and its end state: the tangents
        // are those of the steps the forward run took (no recompute)
        let fo = recording(o);
        let bc = |v: &[[f64; 1]]| -> Vec<[f64; W]> { v.iter().map(|x| [x[0]; W]).collect() };
        // the forward run: on one lane (bcast) or on all
        let c1: Vec<[f64; 1]> = c.iter().map(|v| [v[0]]).collect();
        let mut fwd_stages1: Vec<[f64; 1]> = vec![];
        let mut fwd_stages: Vec<[f64; W]> = vec![];
        // BDF: the run's operations and the states they carry (on one lane or all)
        let mut ms_ops: Vec<MsOp> = vec![];
        let (mut ms_states1, mut ms_states): (Vec<[f64; 1]>, Vec<[f64; W]>) = (vec![], vec![]);
        let (fwd_values, steps, stored, stored1, forward_steps, start_y) = if bcast {
            // a recorded run for exactly these inputs (`forward_recorded`) is that run
            let mut f = match fwd1.filter(|f| inp.is_plain() && f.matches(self.id, &c1, times, selections, &fo)) {
                Some(f) => {
                    RECORDS_USED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    f.res
                }
                None if inp.is_plain() => self.simulate_changes::<1>(Some(&c1), &[], times, selections, &fo)?,
                None => {
                    let ch1: Vec<(f64, Vec<(usize, [f64; 1])>)> =
                        inp.changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v[0]])).collect())).collect();
                    let y01: Option<Vec<[f64; 1]>> = inp.y0.map(|y| y.iter().map(|v| [v[0]]).collect());
                    self.simulate_changes_from::<1>(Some(&c1), &ch1, y01.as_deref(), times, selections, &fo)?
                }
            };
            fwd_stages1 = std::mem::take(&mut f.step_stages);
            if let Some(r) = f.ms.take() {
                (ms_ops, ms_states1) = (r.ops, r.states);
            }
            if let Some(e) = &f.lane_errors[0] {
                return Err(CoreError::SolveFailed { lane: Some(0), reason: e.clone(), time: 0.0 });
            }
            let st: std::collections::HashMap<usize, Vec<[f64; 1]>> = std::mem::take(&mut f.step_y).into_iter().collect();
            let vals: Vec<Vec<[f64; W]>> = f.values.iter().map(|row| bc(row)).collect();
            let sy: Vec<[f64; W]> = bc(&f.start_y);
            (vals, f.step_log, std::collections::HashMap::new(), st, f.steps, sy)
        } else {
            let mut f = if inp.is_plain() {
                self.simulate_changes::<W>(Some(&c), &[], times, selections, &fo)?
            } else {
                self.simulate_changes_from::<W>(Some(&c), inp.changes, inp.y0, times, selections, &fo)?
            };
            fwd_stages = std::mem::take(&mut f.step_stages);
            if let Some(r) = f.ms.take() {
                (ms_ops, ms_states) = (r.ops, r.states);
            }
            if let Some(q) = f.lane_errors.iter().position(|e| e.is_some()) {
                return Err(CoreError::SolveFailed { lane: Some(q), reason: f.lane_errors[q].clone().unwrap(), time: 0.0 });
            }
            let st: std::collections::HashMap<usize, Vec<[f64; W]>> = std::mem::take(&mut f.step_y).into_iter().collect();
            let sy = std::mem::take(&mut f.start_y);
            (f.values, f.step_log, st, std::collections::HashMap::new(), f.steps, sy)
        };
        let state_at = |k: usize| -> Option<Vec<[f64; W]>> {
            if bcast {
                stored1.get(&k).map(|v| bc(v))
            } else {
                stored.get(&k).cloned()
            }
        };
        let ns = self.n_states();
        let np = dirs.len();
        let n = steps.len();
        let mut w = self.take_work::<W>();
        let mut w1 = self.take_work::<1>();
        let reads: &[u32] = if bcast { &self.tangent_reads } else { &[] };
        // the register file the per-stage copy of `tangent_reads_stage` needs, worked out once (not per stage)
        let stage_need = lanes::regs_bound(&self.tangent_reads_stage);
        // initial tangents: through the initial assignments (under a pre-equilibration's overrides)
        // a start state: no steady-state start (as the forward run)
        let rest = if inp.y0.is_some() { None } else { self.rest_phase(o)? };
        if let Some(pre) = &o.preequilibration {
            if let Some(&(i, _)) = pre.constants.iter().find(|&&(i, _)| dirs.iter().any(|d| d.iter().any(|l| l.contains(&i)))) {
                return Err(CoreError::unsupported(
                    "forward sensitivities of a constant the pre-equilibration overrides",
                    &self.const_ids[i],
                ));
            }
            self.start(&mut w, Some(&self.pre_consts(&c, pre)), o.t0)?;
            if bcast {
                self.start(&mut w1, Some(&self.pre_consts(&c1, pre)), o.t0)?;
            }
        } else {
            self.start(&mut w, Some(&c), o.t0)?;
            if bcast {
                self.start(&mut w1, Some(&c1), o.t0)?;
            }
        }
        let nd = self.discrete_regs.len();
        // per direction: the discrete variables' tangents, then those of the constants an initial assignment sets (an
        // initial assignment to a discrete variable: its tangent at its own index)
        let mut sd: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; nd + self.ia_const_regs.len()]; np];
        let mut s: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; ns]; np];
        let ia_slots = self.ia_slots();
        if let Some(y0) = inp.y0 {
            // the states given (tangent zero); the other initial assignments read them, then every assignment (as
            // the forward run's start): their tangents through the same tape's tangent with zero state tangents
            if y0.len() != ns {
                return Err(CoreError::Input(format!("{} start states given, the model has {ns}", y0.len())));
            }
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.y[i] = y0[i];
                w.r[reg as usize] = y0[i];
                if bcast {
                    w1.y[i] = [y0[i][0]];
                    w1.r[reg as usize] = [y0[i][0]];
                }
            }
            lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
            self.refresh(&mut w);
            if bcast {
                lanes::run::<1>(&self.rest_ia_tape, &mut w1.r);
                self.refresh(&mut w1);
            }
            for d in 0..np {
                self.seed_tan(&mut w, &dirs[d], &sd[d]);
                for &reg in &self.state_regs {
                    w.r[self.tan[reg as usize] as usize] = [0.0; W];
                }
                lanes::run::<W>(&self.rest_ia_jvp, &mut w.r);
                for (&reg, &slot) in self.ia_target_regs.iter().zip(&ia_slots) {
                    sd[d][slot] = w.r[self.tan[reg as usize] as usize];
                }
            }
            lanes::run::<W>(&self.const_tape, &mut w.r);
        } else {
            for d in 0..np {
                self.seed_tan(&mut w, &dirs[d], &sd[d]);
                lanes::run::<W>(&self.init_jvp, &mut w.r);
                for (i, &reg) in self.state_regs.iter().enumerate() {
                    s[d][i] = w.r[self.tan[reg as usize] as usize];
                }
                for (&reg, &slot) in self.ia_target_regs.iter().zip(&ia_slots) {
                    sd[d][slot] = w.r[self.tan[reg as usize] as usize];
                }
            }
        }
        // a steady-state start: the tangents of the rest state the forward run started from
        if let Some((t_hold, _)) = rest {
            // the rest state itself: before the events at t0 (state_at(0) is after them)
            let y_rest = start_y.clone();
            if y_rest.len() != ns {
                return Err(CoreError::Input("internal: rest state not recorded".into()));
            }
            // a model's own steady-state start with initial assignments to constants: those of the rest state
            let settle = (o.preequilibration.is_none() && !self.rest_ia_tape.is_empty()).then_some(o.t0);
            if let Some(t0) = settle {
                w.r[0] = [t0; W];
                for (i, &reg) in self.state_regs.iter().enumerate() {
                    w.r[reg as usize] = y_rest[i];
                }
                lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
                lanes::run::<W>(&self.const_tape, &mut w.r);
                if bcast {
                    w1.r[0] = [t0];
                    for (i, &reg) in self.state_regs.iter().enumerate() {
                        w1.r[reg as usize] = [y_rest[i][0]];
                    }
                    lanes::run::<1>(&self.rest_ia_tape, &mut w1.r);
                    lanes::run::<1>(&self.const_tape, &mut w1.r);
                }
            }
            // a pre-equilibration's initial states (the guess of its rest state)
            let guess = match &o.preequilibration {
                Some(pre) => {
                    let mut g = self.take_work::<W>();
                    self.start(&mut g, Some(&self.pre_consts(&c, pre)), o.t0)?;
                    Some(g.y.clone())
                }
                None => None,
            };
            self.steady_tan(&mut w, t_hold, &y_rest, &mut s, &mut sd, dirs, settle, guess.as_deref(), o.neutral_sets)?;
            if let Some(pre) = &o.preequilibration {
                // the run's constants back; the tangents of the constants are the seeds (unchanged)
                for &(i, _) in &pre.constants {
                    w.r[self.const_regs[i] as usize] = c[i];
                    if bcast {
                        w1.r[self.const_regs[i] as usize] = c1[i];
                    }
                }
                lanes::run::<W>(&self.const_tape, &mut w.r);
                if bcast {
                    lanes::run::<1>(&self.const_tape, &mut w1.r);
                }
            }
            self.eval_at(&mut w, o.t0, &y_rest);
            if bcast {
                let y1: Vec<[f64; 1]> = y_rest.iter().map(|v| [v[0]]).collect();
                self.eval_at(&mut w1, o.t0, &y1);
            }
        }
        // events: times the same in every lane, not depending on a differentiated constant
        let dconst: std::collections::HashSet<u32> =
            dirs.iter().flat_map(|d| d.iter().flatten().map(|&c| self.const_regs[c])).collect();
        if self.has_state_events() {
            return Err(CoreError::unsupported("forward sensitivities of a model with state events", "events"));
        }
        let mut ev_t: Vec<f64> = Vec::with_capacity(self.events.len());
        for ev in &self.events {
            // the constants the event time reads, through assignments too
            if ev.consts.iter().any(|&c| dconst.contains(&self.const_regs[c]))
                || ev.time_tape.iter().any(|i| dconst.contains(&i.a) || dconst.contains(&i.b) || dconst.contains(&i.c))
            {
                return Err(CoreError::unsupported(
                    "forward sensitivities: an event time that depends on a differentiated constant",
                    &ev.id,
                ));
            }
            lanes::run::<W>(&ev.time_tape, &mut w.r);
            let te = w.r[ev.time_reg as usize];
            if te.iter().any(|&x| x.to_bits() != te[0].to_bits()) {
                return Err(CoreError::unsupported("forward sensitivities: event times that differ between lanes", &ev.id));
            }
            ev_t.push(te[0]);
        }
        let t0_due: Vec<usize> = (0..self.events.len())
            .filter(|&e| {
                let ev = &self.events[e];
                let true_now = match ev.kind {
                    crate::solver::TriggerKind::Rising => ev_t[e] <= o.t0,
                    crate::solver::TriggerKind::Falling => o.t0 < ev_t[e],
                    crate::solver::TriggerKind::State => false,
                };
                true_now && !ev.initial_value
            })
            .collect();
        let y_start: Vec<[f64; W]> = self.state_regs.iter().map(|&r| w.r[r as usize]).collect();
        self.fire_tan(&mut w, o.t0, &y_start, &t0_due, &mut s, &mut sd, dirs)?;
        if bcast {
            for &reg in &self.discrete_regs {
                w1.r[reg as usize] = [w.r[reg as usize][0]];
            }
        }
        let mut fired: Vec<bool> = (0..self.events.len()).map(|e| t0_due.contains(&e)).collect();
        // per output time: selections x directions
        let per_t = selections.len() * np;
        let mut dvalues: Vec<[f64; W]> = Vec::with_capacity(times.len() * per_t);
        let mut next_out = 0;
        let y0 = state_at(0).ok_or_else(|| CoreError::Input("internal: start not recorded".into()))?;
        while next_out < times.len() && times[next_out] <= o.t0 {
            self.out_tan(&mut w, o.t0, &y0, &s, selections, dirs, &sd, &mut dvalues);
            next_out += 1;
        }
        let mut lu: Vec<ShiftLu<W>> = self
            .blocks
            .iter()
            .map(|b| ShiftLu::new(b.states.len(), &b.jent, b.states.len() <= crate::solver::DENSE_MAX))
            .collect::<Result<_, _>>()?;
        let mut vals: Vec<Vec<[f64; W]>> = self.blocks.iter().map(|b| vec![[0.0; W]; b.jent.len()]).collect();
        let mut lu1: Vec<ShiftLu<1>> = if bcast {
            self.blocks
                .iter()
                .map(|b| ShiftLu::new(b.states.len(), &b.jent, b.states.len() <= crate::solver::DENSE_MAX))
                .collect::<Result<_, _>>()?
        } else {
            vec![]
        };
        let mut vals1: Vec<Vec<[f64; 1]>> = self.blocks.iter().map(|b| vec![[0.0; 1]; b.jent.len()]).collect();
        let (mut scratch, mut col) = (vec![], vec![]);
        let mut rhs_buf: Vec<[f64; W]> = vec![[0.0; W]; self.blocks.iter().map(|b| b.states.len()).max().unwrap_or(0)];
        let ones: Vec<Vec<f64>> = self.blocks.iter().map(|b| vec![1.0; b.states.len()]).collect();
        // the Runge-Kutta buffers, allocated here (the allocation order of the Runge-Kutta sweep before BDF had one,
        // which the recorded runs' record growth is sensitive to); BDF has no stages and allocates none
        let n_stages = tab.as_ref().map_or(0, |t| t.s);
        // the stages' state tangents, flat: stage st, direction d at `(st * np + d) * ns`
        let mut dk: Vec<[f64; W]> = vec![[0.0; W]; n_stages * np * ns];
        let dk_at = |st: usize, d: usize| (st * np + d) * ns;
        // per block: the tangent registers of its rates and states, and its Jacobian entries as (row, state)
        let ftan: Vec<Vec<u32>> = self.blocks.iter().map(|b| b.freg.iter().map(|&f| self.tan[f as usize]).collect()).collect();
        let stan: Vec<Vec<u32>> = self.blocks.iter().map(|b| b.sreg.iter().map(|&r| self.tan[r as usize]).collect()).collect();
        let jdr: Vec<Vec<(u32, u32)>> = self
            .blocks
            .iter()
            .map(|b| b.jent.iter().map(|&(i, j)| (i, b.states[j as usize] as u32)).collect())
            .collect();
        // the nonzero coefficients (stage, h a or h b) of a stage sum, in stage order
        let mut coef: Vec<(usize, f64)> = Vec::with_capacity(n_stages);
        // the same terms as (offset into dk of the direction, coefficient)
        let mut offs: Vec<(usize, f64)> = Vec::with_capacity(n_stages);
        // the block Jacobians at a stage, `jac[bi][e]` per lane (filled at every stage)
        let mut jac: Vec<Vec<[f64; W]>> = self.blocks.iter().map(|b| vec![[0.0; W]; b.jreg.len()]).collect();
        // per direction, the tangents of the constant assignments: they read only constants, which a run does not
        // change (an event assigning a constant is refused in `fire_tan`; no timed changes here), so they are the
        // same at every stage. Computed once (those a stage reads, `stage_const_tan`); restored after each stage's
        // seeding (`time_jvp` = `const_jvp` then `time_var_jvp`, which leaves out the structurally zero ones as
        // `time_jvp` does, see `compile.rs`)
        if bcast {
            lanes::broadcast_regs::<W>(&mut w.r, &w1.r, reads);
        }
        let mut const_tan: Vec<Vec<[f64; W]>> = (0..np)
            .map(|d| {
                self.seed_tan(&mut w, &dirs[d], &sd[d]);
                lanes::run::<W>(&self.const_jvp, &mut w.r);
                self.stage_const_tan.iter().map(|&r| w.r[r as usize]).collect()
            })
            .collect();
        if MS {
            let mut x = SweepBufs {
                w: &mut w,
                w1: &mut w1,
                bcast,
                dirs: std::borrow::Cow::Borrowed(dirs),
                sd: &mut sd,
                const_tan: &mut const_tan,
                lu: &mut lu,
                vals: &mut vals,
                lu1: &mut lu1,
                vals1: &mut vals1,
                jac: &mut jac,
                ones: &ones,
                ftan: &ftan,
                stan: &stan,
                jdr: &jdr,
                rhs_buf: &mut rhs_buf,
                scratch: &mut scratch,
                col: &mut col,
            };
            let record = (ms_ops.as_slice(), ms_states.as_slice(), ms_states1.as_slice());
            self.ms_sweep(&mut x, o, selections, record, inp.changes, &mut s, &ev_t, &mut fired, &mut dvalues)?;
            if dvalues.len() != times.len() * per_t {
                // no operations: the forward run recorded none (its recording dropped); outputs at t0 only need none
                return Err(if ms_ops.is_empty() {
                    failed_record()
                } else {
                    CoreError::Input("internal: sensitivities at fewer times than outputs".into())
                });
            }
            return Ok(SensFlat { values: fwd_values, d: dvalues, n_sel: selections.len(), n_dirs: np, forward_steps });
        }
        let Some(tab) = tab else { unreachable!("checked against MS above") };
        // per direction and block: none of the direction's constants reaches the block's tangent work, so its
        // tangents are exact zeros (finite coefficients) and the stage writes those zeros instead of computing them
        let (unreached, block_zero) = self.unreached_blocks(dirs, &stan, &ftan);
        // per direction, the states of the blocks it reaches (sorted): every other state's S, stage sum and dk stay
        // the zeros they start as (no work of the direction writes them), so the sums and updates skip them
        let reached: Vec<Vec<usize>> = unreached
            .iter()
            .map(|u| {
                let mut v: Vec<usize> =
                    self.blocks.iter().zip(u).filter(|&(_, &un)| !un).flat_map(|(b, _)| b.states.iter().copied()).collect();
                v.sort_unstable();
                v
            })
            .collect();
        // the stage sums per direction, so the skipped states keep their zeros
        let mut drs: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; ns]; np];
        // b is the last row of A, bit for bit: S + h Σ b dk is the last stage's dr + g dk (the same sum, the same
        // order), so the step's new S is taken from the last stage instead of summed again
        let last_is_new = tab.stiffly_accurate
            && (0..tab.s).all(|l| {
                let a = if l + 1 == tab.s { tab.diag[l] } else { tab.a[tab.s - 1][l] };
                a.to_bits() == tab.b[l].to_bits()
            });
        let failed = |t: f64| CoreError::SolveFailed { lane: None, reason: "sensitivities: step not recorded".into(), time: t };
        // a step's record in the forward run's (`SimResult::step_stages`): its stages, then its end state
        let per_step = (tab.s + 1) * ns;
        let have = if bcast { fwd_stages1.len() } else { fwd_stages.len() };
        if have != 0 && have != n * per_step {
            return Err(CoreError::Input(format!("internal: a stage record of {have} entries for {n} steps of {per_step}")));
        }
        // the end state on all lanes when the forward run was on one (bcast) and an event is due
        let mut y_end_b: Vec<[f64; W]> = Vec::new();
        // per direction, the stage seeding (`stage_seed_image`), rebuilt after events
        // the directions as the timed changes leave them (a changed constant's seed dropped)
        let mut dirs_cur: std::borrow::Cow<'_, [Seeds<W>]> = std::borrow::Cow::Borrowed(dirs);
        let mut next_change = 0usize;
        let mut seed_img: Vec<(Vec<u32>, Vec<(u32, [f64; W])>)> =
            (0..np).map(|d| self.stage_seed_image(&dirs[d], &sd[d], &const_tan[d])).collect();
        for k in 0..n {
            let (t, h) = steps[k];
            // the forward run's stages and end state (before events), on one lane or on all
            let range = k * per_step..(k + 1) * per_step;
            let (rec, rec1): (&[[f64; W]], &[[f64; 1]]) = if bcast {
                (&[], fwd_stages1.get(range).ok_or_else(|| failed(t))?)
            } else {
                (fwd_stages.get(range).ok_or_else(|| failed(t))?, &[])
            };
            for st in 0..tab.s {
                let g = h * tab.diag[st];
                // block Jacobians at the stage, and the factors of I - g J_bb
                if bcast {
                    let ts = self.switch_cap(&w1.r, t, t + tab.c[st] * h, 0);
                    self.eval_at(&mut w1, ts, &rec1[st * ns..(st + 1) * ns]);
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        lanes::run::<1>(&blk.inner_jac, &mut w1.r);
                        let jv = &mut jac[bi];
                        for (x, &r) in jv.iter_mut().zip(&blk.jreg) {
                            *x = [w1.r[r as usize][0]; W];
                        }
                        if g > 0.0 {
                            for (e, v) in jv.iter().enumerate() {
                                vals1[bi][e] = [-g * v[0]];
                            }
                            let ok = lu1[bi].factor(&blk.jent, &ones[bi], &vals1[bi], &mut scratch);
                            if !ok[0] {
                                return Err(CoreError::SolveFailed { lane: Some(0), reason: "sensitivities: singular I - gJ".into(), time: t });
                            }
                        }
                    }
                    // the primal registers a stage can change (`tangent_reads_stage`); the rest were copied
                    // before the loop and nothing writes them
                    assert!(w.r.len().min(w1.r.len()) as u64 >= stage_need, "register files shorter than the stage copy needs");
                    // SAFETY: every register of tangent_reads_stage is below stage_need <= both lengths (checked)
                    unsafe { lanes::broadcast_regs_unchecked::<W>(&mut w.r, &w1.r, &self.tangent_reads_stage) };
                    #[cfg(debug_assertions)]
                    for &r in reads {
                        if self.stage_tan_not_copied.binary_search(&r).is_ok() {
                            continue; // written by the stage's tangent sequence before it is read, or not read
                        }
                        let (a, b) = (w.r[r as usize], w1.r[r as usize][0]);
                        debug_assert!(
                            a.iter().all(|x| x.to_bits() == b.to_bits() || (x.is_nan() && b.is_nan())),
                            "register {r} changed in the step loop but is not refreshed per stage"
                        );
                    }
                } else {
                    let ts = self.switch_cap(&w.r, t, t + tab.c[st] * h, 0);
                    self.eval_at(&mut w, ts, &rec[st * ns..(st + 1) * ns]);
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        lanes::run::<W>(&blk.inner_jac, &mut w.r);
                        let jv = &mut jac[bi];
                        for (x, &r) in jv.iter_mut().zip(&blk.jreg) {
                            *x = w.r[r as usize];
                        }
                        if g > 0.0 {
                            for (e, v) in jv.iter().enumerate() {
                                vals[bi][e] = v.map(|x| -g * x);
                            }
                            let ok = lu[bi].factor(&blk.jent, &ones[bi], &vals[bi], &mut scratch);
                            if let Some(q) = ok.iter().position(|&o| !o) {
                                return Err(CoreError::SolveFailed { lane: Some(q), reason: "sensitivities: singular I - gJ".into(), time: t });
                            }
                        }
                    }
                }
                coef.clear();
                coef.extend((0..st).map(|l| (l, h * tab.a[st][l])).filter(|&(_, a)| a != 0.0));
                for d in 0..np {
                    // dr = S + h Σ a dk: per state the terms in stage order, the sum kept in registers
                    offs.clear();
                    offs.extend(coef.iter().map(|&(l, a)| (dk_at(l, d), a)));
                    let dr = &mut drs[d];
                    for &i in &reached[d] {
                        let mut v = s[d][i];
                        for &(o, a) in &offs {
                            let y = dk[o + i];
                            for q in 0..W {
                                v[q] += a * y[q];
                            }
                        }
                        dr[i] = v;
                    }
                    self.seed_stage_image(&mut w, &seed_img[d]);
                    lanes::run::<W>(&self.time_var_jvp, &mut w.r);
                    // this stage's and direction's dk, and whether the stage gives the new S (both per stage)
                    let new_s = last_is_new && st + 1 == tab.s;
                    let dks = &mut dk[dk_at(st, d)..][..ns];
                    for (bi, blk) in self.blocks.iter().enumerate() {
                        if unreached[d][bi] {
                            // what the block's tangent work would write, where a later block reads it: zeros
                            // (other directions share the register file within the stage); dk and S keep their zeros
                            for &r in &block_zero[bi] {
                                w.r[r as usize] = [0.0; W];
                            }
                            continue;
                        }
                        lanes::run::<W>(&blk.val_jvp, &mut w.r);
                        let rhs = &mut rhs_buf[..blk.freg.len()];
                        for (x, &f) in rhs.iter_mut().zip(&ftan[bi]) {
                            *x = w.r[f as usize];
                        }
                        for (jv, &(i, sidx)) in jac[bi].iter().zip(&jdr[bi]) {
                            let x = &dr[sidx as usize];
                            let y = &mut rhs[i as usize];
                            // y + jv x lane by lane, as one array (the per-lane `+=` loop compiled to 8 scalar
                            // multiplies and adds; this is 2 + 2 AVX2 ones at W = 8, the same products and sums)
                            // (a loop into a local, not `from_fn`: at W = 16 `from_fn` was not inlined, a call per
                            // entry, measured on tgfb_net_small_tf)
                            let mut t = [0.0; W];
                            for q in 0..W {
                                t[q] = y[q] + jv[q] * x[q];
                            }
                            *y = t;
                        }
                        if g > 0.0 {
                            if bcast {
                                lu1[bi].solve_bcast(rhs, &mut col);
                            } else {
                                lu[bi].solve(rhs, &mut col);
                            }
                        }
                        for ((&sidx, x), &tr) in blk.states.iter().zip(rhs.iter()).zip(&stan[bi]) {
                            dks[sidx] = *x;
                            let mut dy = [0.0; W];
                            for q in 0..W {
                                dy[q] = dr[sidx][q] + g * x[q];
                            }
                            w.r[tr as usize] = dy;
                            if new_s {
                                // h b_last = g; b_last = 0 adds no term (and dr + 0 dk could flip a -0)
                                s[d][sidx] = if g == 0.0 { dr[sidx] } else { dy };
                            }
                        }
                        lanes::run::<W>(&blk.post_jvp, &mut w.r);
                    }
                }
            }
            coef.clear();
            if !last_is_new {
                coef.extend((0..tab.s).map(|st| (st, h * tab.b[st])).filter(|&(_, b)| b != 0.0));
            }
            for d in 0..np {
                // S += h Σ b dk, the terms in stage order as the stage sums (the reached states: `reached`)
                for &(st, b) in &coef {
                    let y = &dk[dk_at(st, d)..][..ns];
                    for &i in &reached[d] {
                        let x = &mut s[d][i];
                        for q in 0..W {
                            x[q] += b * y[i][q];
                        }
                    }
                }
            }
            let tk = t + h;
            let tl = tk + 1e-14 * tk.abs();
            // rising events due at the step's end (a stop of the forward run)
            let due: Vec<usize> = (0..self.events.len())
                .filter(|&e| {
                    !fired[e] && self.events[e].kind == crate::solver::TriggerKind::Rising && ev_t[e] > o.t0 && ev_t[e] <= tl
                        && ev_t[e] >= tk - 1e-14 * tk.abs()
                })
                .collect();
            for &e in &due {
                fired[e] = true;
            }
            // the step's end state (fire_tan reads it only when an event is due)
            let y_end: &[[f64; W]] = if !bcast {
                &rec[tab.s * ns..]
            } else if due.is_empty() {
                &[]
            } else {
                y_end_b.clear();
                y_end_b.extend(rec1[tab.s * ns..].iter().map(|v| [v[0]; W]));
                &y_end_b
            };
            // timed changes due at the step's end (applied before the events, as the forward run's `at_stop`)
            let changed = inp.changes.get(next_change).is_some_and(|c| c.0 <= tl);
            if changed {
                let ch = (inp.changes, &mut next_change);
                self.change_tan(&mut w, &mut w1, bcast, ch, tl, &mut dirs_cur, &mut sd, &mut const_tan);
            }
            self.fire_tan(&mut w, tk, y_end, &due, &mut s, &mut sd, &dirs_cur)?;
            if !due.is_empty() || changed {
                for d in 0..np {
                    seed_img[d] = self.stage_seed_image(&dirs_cur[d], &sd[d], &const_tan[d]);
                }
            }
            if bcast && !due.is_empty() {
                for &reg in &self.discrete_regs {
                    w1.r[reg as usize] = [w.r[reg as usize][0]];
                }
            }
            if next_out < times.len() && times[next_out] <= tl {
                let y1 = state_at(k + 1).ok_or_else(|| CoreError::Input("internal: state not recorded".into()))?;
                let at = dvalues.len();
                self.out_tan(&mut w, times[next_out], &y1, &s, selections, &dirs_cur, &sd, &mut dvalues);
                next_out += 1;
                while next_out < times.len() && times[next_out] <= tl {
                    dvalues.extend_from_within(at..at + per_t);
                    next_out += 1;
                }
            }
        }
        if dvalues.len() != times.len() * per_t {
            return Err(CoreError::Input("internal: sensitivities at fewer times than outputs".into()));
        }
        Ok(SensFlat { values: fwd_values, d: dvalues, n_sel: selections.len(), n_dirs: np, forward_steps })
    }
}
