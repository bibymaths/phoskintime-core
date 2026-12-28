//! The rest state of a model (PhosKinTime's initial_condition_policy "steady_state_all").
//!
//! Time is held at `t_hold` (every reference to time reads it). The blocks are solved in their topological order:
//! a block's rest state given the rest states of the blocks before it. Each block uses pseudo-transient continuation,
//! `(I/h - J) dy = f(y)` with the exact block Jacobian, and the step `h` grows by switched
//! evolution relaxation (`h <- h * |f_old| / |f_new|`, at least doubled after an accepted step; quartered after a
//! rejected one) until the iteration is Newton's. A step is a linearly implicit Euler step of the block's own
//! dynamics, drawn to a stable rest point, as a simulation to rest is. A block stops when max |f| <= 1e-4 `tol`,
//! after at most `POLISH` further steps that keep it there: the residual alone does not place a state that only
//! decays (y' = -k y stops at y = 1e-4 tol / k; each further step divides it by 1 + h k).
//!
//! - Conservation laws (a block whose stoichiometry has rank r < n; `W`, an orthonormal basis of the laws with
//!   exact supports): each step solves the bordered system `[I/h - J, sW; sW^T, 0]`, whose step lies in the range
//!   of the stoichiometry and is the step of the conservation-reduced block, so the conserved totals of the guess
//!   are kept to rounding. `I/h - J` alone is singular along W as h grows; its steps left the conservation class
//!   (kinase_complex: totals off by up to 0.1), and a projection of them afterwards stalled. The totals are not
//!   re-imposed exactly after a step: that moves their rounding into the stiff tiny states (a free kinase of 5e-10
//!   with a self-rate of 1e10 then holds a residual of 3e-8).
//! - The physical region: a step that takes a state below `-tol` that was not negative at the start is rejected
//!   (as a simulation from the start would not go there); saturating rates allow rest states with negative amounts,
//!   which a large step can jump to (saturating_drive).
//! - Integration: a block whose continuation makes no progress above `tol` (no halving of its best residual in 50
//!   accepted steps, none at Newton's step sizes, or no acceptable step) is integrated in time from where it stands
//!   by ROS2 (two stages, one factorization, its embedded first-order solution for the local error, relative
//!   `INT_RTOL` plus `tol`), until its residual has fallen by 1e3 or its step reached 1e6, then the continuation
//!   resumes; at most `INTEGRATE` times per block and lane (site_weighted_activity, whose residual must grow on the
//!   way to rest: the continuation's step control refuses that).
//!
//! Accepted per lane by PhosKinTime's rule (`System.steady_state_y0` in `model/network.py`): max |dy/dt| <= `tol`,
//! with a rounding floor per state (owner decision 2026-12-27, ACCEPTANCE.md): state i's rate passes at
//! `|f_i| <= max(tol, ROUNDING_FLOOR eps s_i)`, `s_i = sum_j |J_ij| |y_j|` over its block's states (the change of
//! f_i that a few ulps of each state make; where the terms of a rate are far above `tol`, no floating-point state
//! brings it below `tol`); blocks above `EIGEN_MAX_STATES` states keep `tol` alone. The floor only accepts: the
//! iteration and its stop test do not use it, so the rest state is the same bits with or without it. Then
//! every state >= -`tol`, and every eigenvalue of the Jacobian, conservation-reduced, with a negative real part. The
//! Jacobian of the whole system is block triangular in the block order, so its eigenvalues are those of the blocks'
//! Jacobians, which are exact here; above `EIGEN_MAX_STATES` states in one block the check is skipped and reported.
//! The reduction eliminates states (`J_ii - J_ip L`, see `block_max_real_eig`), the reduced Jacobian is balanced,
//! and its small eigenvalues are taken from its inverse (`max_real_eig`): the rotated `Z^T J Z` mixed scales of 1e10
//! into every entry, and its eigenvalues came out 1e-3 off, which made stable rest states look unstable
//! (kinase_complex); the QR algorithm alone places an eigenvalue only to eps |J| absolute. The accepted state
//! is clamped at 0 (as PhosKinTime's `_RestStart` does: an amount cannot be negative).
//!
//! A model whose initial assignments set constants (x0 := X, Ptotal0 := P + ΣX) has the rest state of its own
//! initial assignments (`rest_state_settled`, as PhosKinTime v0.7.4's `SbmlModel._simulate_solve`): the initial
//! assignments are evaluated again from each rest state and the rest state solved again, until a solve changes no
//! state by more than `tol` and the residual at the state's own initial assignments is within `tol`, at most
//! `REST_ITERATIONS` times. A pre-equilibration keeps them from the start (PEtab).
//!
//! That iteration converges linearly, and slowly where the rest state depends strongly on its own initial
//! assignments. `rest_settle` ([`RestSettle`], ACCEPTANCE.md 2026-12-27) changes only where a round starts from;
//! the rounds, the settling rule and the acceptance are the same. `anderson`: Anderson acceleration (memory
//! `ANDERSON_MEMORY`) of the map from a round's start to its rest state. `newton`: damped Newton on
//! f(y; c(y)) = 0 from the last rest state (`rest_newton`; matrix J_y + J_c dc/dy, its low-rank part by GMRES without forming it), then a round from its result.
//! A start that gives no rest state the acceptance would take, or a larger change than the round before, is replaced by the plain step
//! (`next_start`). Where the combined system has several roots, `newton` and `anderson` can reach another one than
//! the fixed point (a root the fixed point moves away from); it passes the same acceptance.

use pkt_kernels::lanes;
use crate::solver::{Compiled, Work};

/// As PhosKinTime's `sim.steady.EIGEN_MAX_STATES`.
pub const EIGEN_MAX_STATES: usize = 1000;
const MAX_ITER: usize = 5000;
const H0: f64 = 1e-2;
const H_MAX: f64 = 1e15;
/// Newton steps after the residual met its stop tolerance (see `rest_state`)
const POLISH: usize = 2;
/// The integration fallback of a block whose continuation makes no progress above the acceptance tolerance (see
/// `rest_state`): at most this many times per block and lane
const INTEGRATE: usize = 4;
/// ROS2's γ (Verwer, Spee, Blom & Hundsdorfer 1999, L-stable), and the relative local error of its steps
const GAMMA: f64 = 1.0 + std::f64::consts::FRAC_1_SQRT_2;
const INT_RTOL: f64 = 1e-3;
/// The rounding floor of the residual test, in units of eps s_i (see the module documentation): the factor of the
/// implicit stages' Newton floor (`rk::newton_tol`, 10 eps / rtol), fixed before any measurement of it.
pub const ROUNDING_FLOOR: f64 = 10.0;
/// As PhosKinTime's `SbmlModel.REST_ITERATIONS`: the rest solves of a model whose initial assignments set constants.
pub const REST_ITERATIONS: usize = 50;

/// How the rest state of a model whose initial assignments set constants is settled (`rest_state_settled`): what the
/// next round starts from. The rounds, the settling rule and the acceptance are the same for every value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RestSettle {
    /// The last round's rest state (PhosKinTime's rule).
    #[default]
    FixedPoint,
    /// Anderson acceleration of the same fixed point.
    Anderson,
    /// Newton on the combined system f(y; c(y)) = 0, `c` the initial assignments evaluated from `y`.
    Newton,
}

impl RestSettle {
    /// Every value, in the order of [`RestSettle::name`].
    pub const ALL: [RestSettle; 3] = [RestSettle::FixedPoint, RestSettle::Anderson, RestSettle::Newton];

    /// The value's name: `fixed_point`, `anderson` or `newton`.
    pub fn name(self) -> &'static str {
        match self {
            RestSettle::FixedPoint => "fixed_point",
            RestSettle::Anderson => "anderson",
            RestSettle::Newton => "newton",
        }
    }

    /// The value of a name ([`RestSettle::name`]).
    pub fn from_name(s: &str) -> Option<RestSettle> {
        RestSettle::ALL.into_iter().find(|v| v.name() == s)
    }
}

/// `rest_settle` "anderson": the differences kept.
const ANDERSON_MEMORY: usize = 3;
/// `rest_settle` "anderson": the longest step from a round's start, in units of that round's plain step, at first;
/// quartered after a rejected start.
const ANDERSON_REACH: f64 = 100.0;
/// `rest_settle` "anderson" and "newton": rejected accelerated starts after which a lane takes plain steps only.
const ANDERSON_REJECTIONS: usize = 8;
const NEWTON_REJECTIONS: usize = 3;
/// `rest_settle` "newton": the trial steps of one solve, and the smallest damping factor.
const NEWTON_TRIALS: usize = 40;
const NEWTON_MIN_DAMPING: f64 = 1.0 / 1024.0;

/// Record of a rest-state computation, per lane; see the module documentation.
#[derive(Debug, Clone)]
pub struct SteadyInfo<const W: usize> {
    /// the lane's rest state met the acceptance rule
    pub accepted: [bool; W],
    /// max |dy/dt| over the states at the final point, before clamping at 0
    pub max_abs_rate: [f64; W],
    /// every state's rate within its bound `max(tol, ROUNDING_FLOOR eps s_i)` (the residual part of the acceptance)
    pub rate_ok: [bool; W],
    /// the residual passed only through the rounding floor (some |f_i| > tol, every one within its bound)
    pub rounding_floor: [bool; W],
    /// per state: the bound of its rate, `max(tol, ROUNDING_FLOOR eps s_i)`
    pub rate_bound: Vec<[f64; W]>,
    /// smallest state at the final point, before clamping at 0
    pub min_state: [f64; W],
    /// largest real part of the eigenvalues (NaN where not checked)
    pub max_real_eigenvalue: [f64; W],
    /// false when a block above [`EIGEN_MAX_STATES`] states left the eigenvalue check out
    pub stability_checked: bool,
    /// continuation iterations, summed over blocks (and over the rounds of initial assignments); shared by the lanes
    pub iterations: usize,
    /// why a lane was not accepted; it can also hold a note from the search (a stalled block) for an accepted lane
    pub reason: Vec<Option<String>>,
}

impl Compiled {
    /// Replace the states in `w` (the guess) by the rest state at `t_hold`, per lane; the registers then hold the
    /// states at the (clamped) rest state with every assignment evaluated at `t_hold`.
    pub(crate) fn rest_state<const W: usize>(&self, w: &mut Work<W>, t_hold: f64, tol: f64) -> SteadyInfo<W> {
        let t_save = w.r[0];
        w.r[0] = [t_hold; W];
        lanes::run::<W>(&self.time_tape, &mut w.r);
        let mut iters = 0;
        let mut eig = [f64::NEG_INFINITY; W];
        let mut checked = true;
        let mut bad: Vec<Option<String>> = vec![None; W];
        let stop_tol = tol * 1e-4;
        let mut scale = vec![[0.0f64; W]; self.n_states()];
        for bi in 0..self.blocks.len() {
            let blk = &self.blocks[bi];
            let n = blk.states.len();
            let mut h = [H0; W];
            let mut done = [false; W];
            let mut stalled = [0usize; W];
            let mut best = [f64::INFINITY; W];
            let mut since_best = [0usize; W];
            let mut fnorm = [f64::INFINITY; W];
            // Newton steps taken after the residual met `stop_tol` (at most `POLISH`)
            let mut polish = [0usize; W];
            let mut border = (blk.range_rank < n).then(|| Border::<W>::new(self, bi));
            // the states not negative at the start: the search keeps them so (see the rejection below)
            let nonneg: Vec<[bool; W]> =
                (0..n).map(|i| std::array::from_fn(|q| w.r[blk.sreg[i] as usize][q] >= -tol)).collect();
            // the integration fallback (see `INTEGRATE`): the lane integrates, its step, the residual it began at,
            // the times it began; the first stage k1
            let mut integ = [false; W];
            let mut hi = [H0; W];
            let mut f_begin = [0.0f64; W];
            let mut n_integ = [0usize; W];
            let mut k1 = vec![[0.0f64; W]; n];
            let mut it = 0;
            loop {
                // f and J at the current states
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
                for q in 0..W {
                    let mut m = 0.0f64;
                    for i in 0..n {
                        m = m.max(w.r[blk.freg[i] as usize][q].abs());
                    }
                    fnorm[q] = if m.is_nan() { f64::INFINITY } else { m };
                    if done[q] {
                        continue;
                    }
                    // back from the integration to the continuation once the residual has fallen by 1e3 or the
                    // step grown to 1e6: near the rest state, where the continuation converges
                    if integ[q] && (fnorm[q] <= 1e-3 * f_begin[q] || hi[q] >= 1e6) {
                        integ[q] = false;
                        h[q] = hi[q].max(H0);
                        (best[q], since_best[q], stalled[q]) = (f64::INFINITY, 0, 0);
                    }
                    // converged: the residual four orders of magnitude below the acceptance tolerance, then up to
                    // `POLISH` more steps. The residual alone does not place every state: one that only decays
                    // (y' = -k y) stops at y = stop_tol / k, not at its rest state 0; each further step divides
                    // it by 1 + h k. A step that would leave the residual above `stop_tol` is undone
                    if !integ[q] && m <= stop_tol {
                        if m == 0.0 || polish[q] >= POLISH {
                            done[q] = true;
                        } else {
                            polish[q] += 1;
                        }
                    }
                }
                if done.iter().all(|&d| d) || it >= MAX_ITER {
                    break;
                }
                it += 1;
                // (I/h - J) x = f per lane; a block with conservation laws: the bordered system (see `Border`), whose
                // step lies in the range of the stoichiometry. The continuation's step is x; an integrating lane's
                // matrix is I/(γ h) - J, and its first stage k1 = x / (γ h)
                for i in 0..n {
                    w.rhs[i] = w.r[blk.freg[i] as usize];
                    w.yb[i] = w.r[blk.sreg[i] as usize];
                }
                let shift: [f64; W] = std::array::from_fn(|q| if integ[q] { GAMMA * hi[q] } else { h[q] });
                let ok = match border.as_mut() {
                    Some(b) => {
                        let ok = self.bordered_factor(w, bi, &shift, b);
                        self.bordered_solve(w, bi, b);
                        ok
                    }
                    None => {
                        let ok = self.factor_shifted(w, bi, &shift);
                        self.solve_shifted(w, bi);
                        ok
                    }
                };
                // trial point (an integrating lane: its second stage's point y + h k1)
                let mut step_rel = [0.0f64; W];
                for i in 0..n {
                    let mut y = w.yb[i];
                    for q in 0..W {
                        let x = if done[q] || !ok[q] { 0.0 } else { w.rhs[i][q] };
                        if integ[q] {
                            k1[i][q] = x / shift[q];
                            y[q] += hi[q] * k1[i][q];
                        } else {
                            y[q] += x;
                            step_rel[q] = step_rel[q].max(x.abs() / (1e-300 + y[q].abs().max(1e-12)));
                        }
                    }
                    w.r[blk.sreg[i] as usize] = y;
                }
                lanes::run::<W>(&blk.inner_val, &mut w.r);
                // the lanes that integrate in this iteration (their first stage formed above with their shift); a
                // lane that switches to integration below starts it in the next iteration, from its accepted point
                let integrating = integ;
                let mut restore = [false; W];
                for q in 0..W {
                    if done[q] || integ[q] {
                        continue;
                    }
                    let mut m = 0.0f64;
                    let mut finite = ok[q];
                    let mut negative = false;
                    for i in 0..n {
                        let v = w.r[blk.freg[i] as usize][q];
                        let y = w.r[blk.sreg[i] as usize][q];
                        m = m.max(v.abs());
                        finite &= v.is_finite() && y.is_finite();
                        negative |= nonneg[i][q] && y < -tol;
                    }
                    if polish[q] > 0 && !(finite && m <= stop_tol) {
                        // a polishing step that lost the residual: undone, and the block is done
                        restore[q] = true;
                        done[q] = true;
                        continue;
                    }
                    // a residual at rounding level is noise: never a reason to reject. A step that takes a state
                    // below -tol that was not negative at the start leaves the physical region: rejected, as a
                    // simulation from the start would not go there (a large step can jump to a rest state with
                    // negative amounts, which saturating rates allow: saturating_drive)
                    let mut stop = false;
                    if !finite || negative || (m > 2.0 * fnorm[q] && m > 100.0 * stop_tol) {
                        // reject: back to the last point, a shorter pseudo-time step
                        restore[q] = true;
                        h[q] *= 0.25;
                        stop = h[q] < 1e-14;
                    } else {
                        // switched evolution relaxation, at least doubling h after an accepted step
                        let ratio = if m > 0.0 { fnorm[q] / m } else { 10.0 };
                        h[q] = (h[q] * ratio.clamp(2.0, 10.0)).min(H_MAX);
                        // converged: Newton (largest h) and the step is at rounding level
                        if h[q] >= H_MAX * 0.999 && step_rel[q] <= 1e-13 {
                            done[q] = true;
                        }
                        // no halving of the best residual in 50 iterations, or none at Newton's step sizes
                        if m < 0.5 * best[q] {
                            best[q] = m;
                            since_best[q] = 0;
                        } else {
                            since_best[q] += 1;
                            stop |= since_best[q] >= 50;
                        }
                        if h[q] >= 1e8 && m >= 0.99 * fnorm[q] {
                            stalled[q] += 1;
                            stop |= stalled[q] >= 30;
                        } else {
                            stalled[q] = 0;
                        }
                    }
                    if stop && !done[q] {
                        // the continuation makes no progress: as close as rounding allows if the residual is within
                        // the tolerance, else the block is integrated in time from where it stands (at most
                        // `INTEGRATE` times)
                        let at = if restore[q] { fnorm[q] } else { m };
                        if at > tol && n_integ[q] < INTEGRATE {
                            integ[q] = true;
                            n_integ[q] += 1;
                            hi[q] = H0;
                            f_begin[q] = at;
                        } else {
                            done[q] = true;
                            if at > tol {
                                bad[q].get_or_insert_with(|| {
                                    format!("block {bi}: continuation stalled at max |f| {at:.3e} ({INTEGRATE} integrations)")
                                });
                            }
                        }
                    }
                }
                // the integrating lanes: the second stage of ROS2, (I/(γh) - J) x = f(y + h k1) - 2 k1, k2 = x/(γh);
                // y + h (3 k1 + k2) / 2, its local error h (k1 + k2) / 2 against `INT_RTOL` |y| + tol
                if (0..W).any(|q| integrating[q] && !done[q]) {
                    for i in 0..n {
                        for q in 0..W {
                            w.rhs[i][q] = if integrating[q] { w.r[blk.freg[i] as usize][q] - 2.0 * k1[i][q] } else { 0.0 };
                        }
                    }
                    match border.as_mut() {
                        Some(b) => self.bordered_solve(w, bi, b),
                        None => self.solve_shifted(w, bi),
                    }
                    let stepping: [bool; W] = std::array::from_fn(|q| integrating[q] && !done[q]);
                    for q in (0..W).filter(|&q| stepping[q]) {
                        let (mut err, mut finite, mut negative) = (0.0f64, ok[q], false);
                        for i in 0..n {
                            let k2 = w.rhs[i][q] / shift[q];
                            let y0 = w.yb[i][q];
                            let y1 = y0 + hi[q] * (1.5 * k1[i][q] + 0.5 * k2);
                            let e = (0.5 * hi[q] * (k1[i][q] + k2)).abs() / (INT_RTOL * y0.abs().max(y1.abs()) + tol);
                            err = err.max(e);
                            finite &= y1.is_finite() && e.is_finite();
                            negative |= nonneg[i][q] && y1 < -tol;
                            w.r[blk.sreg[i] as usize][q] = y1;
                        }
                        if finite && !negative && err <= 1.0 {
                            hi[q] *= (0.9 / err.max(1e-12).sqrt()).clamp(0.2, 5.0);
                        } else {
                            restore[q] = true;
                            hi[q] *= if finite && !negative { (0.9 / err.sqrt()).clamp(0.1, 0.5) } else { 0.25 };
                            if hi[q] < 1e-14 {
                                done[q] = true;
                                bad[q].get_or_insert_with(|| format!("block {bi}: integration to rest stalled"));
                            }
                        }
                    }
                }
                if restore.iter().any(|&r| r) {
                    for i in 0..n {
                        let mut y = w.r[blk.sreg[i] as usize];
                        for q in 0..W {
                            if restore[q] {
                                y[q] = w.yb[i][q];
                            }
                        }
                        w.r[blk.sreg[i] as usize] = y;
                    }
                }
            }
            iters += it;
            if std::env::var_os("PKTCORE_DEBUG_STEADY").is_some() {
                eprintln!(
                    "block {bi} n {n}: {it} iterations, |f| {fnorm:?}, h {h:?}, done {done:?}, integrations {n_integ:?}"
                );
            }
            // stability of the block (exact Jacobian at the final point; conservation-reduced)
            if n > EIGEN_MAX_STATES {
                checked = false;
            } else {
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
                self.add_rounding_scale(w, bi, &mut scale);
                for q in 0..W {
                    match self.block_max_real_eig::<W>(w, bi, q) {
                        Some(l) => eig[q] = eig[q].max(l),
                        None => {
                            eig[q] = f64::NAN;
                            bad[q].get_or_insert_with(|| format!("block {bi}: eigenvalues not computed"));
                        }
                    }
                }
            }
            lanes::run::<W>(&blk.post, &mut w.r);
        }
        self.accept(w, tol, eig, checked, bad, iters, t_save, scale)
    }

    /// Adds `sum_j |J_ij| |y_j|` of block `bi` (its Jacobian registers evaluated at the current states) to `scale`,
    /// per state i of the block: the rounding scale of the residual test.
    fn add_rounding_scale<const W: usize>(&self, w: &Work<W>, bi: usize, scale: &mut [[f64; W]]) {
        let blk = &self.blocks[bi];
        for (e, &(a, b)) in blk.jent.iter().enumerate() {
            let (jv, y) = (w.r[blk.jreg[e] as usize], w.r[blk.sreg[b as usize] as usize]);
            let s = &mut scale[blk.states[a as usize]];
            for q in 0..W {
                s[q] += (jv[q] * y[q]).abs();
            }
        }
    }

    /// Acceptance on the whole system at the current states (time held, the registers as set), the states clamped
    /// at 0, then time back to `t_save` and every assignment refreshed.
    #[allow(clippy::too_many_arguments)]
    fn accept<const W: usize>(
        &self,
        w: &mut Work<W>,
        tol: f64,
        eig: [f64; W],
        checked: bool,
        bad: Vec<Option<String>>,
        iters: usize,
        t_save: [f64; W],
        scale: Vec<[f64; W]>,
    ) -> SteadyInfo<W> {
        let ns = self.n_states();
        let f = self.rates_frozen(w);
        let mut rate_bound = scale;
        for b in rate_bound.iter_mut() {
            for v in b.iter_mut() {
                // NaN scale (a non-finite Jacobian entry): tol alone
                let fl = ROUNDING_FLOOR * f64::EPSILON * *v;
                *v = if fl > tol { fl } else { tol };
            }
        }
        let mut info = SteadyInfo {
            accepted: [false; W],
            max_abs_rate: [0.0; W],
            rate_ok: [true; W],
            rounding_floor: [false; W],
            rate_bound: vec![],
            min_state: [f64::INFINITY; W],
            max_real_eigenvalue: if checked { eig } else { [f64::NAN; W] },
            stability_checked: checked,
            iterations: iters,
            reason: bad,
        };
        info.rate_bound = rate_bound;
        for q in 0..W {
            let mut finite = true;
            for i in 0..ns {
                let y = w.r[self.state_regs[i] as usize][q];
                info.min_state[q] = info.min_state[q].min(y);
                info.max_abs_rate[q] = info.max_abs_rate[q].max(f[i][q].abs());
                info.rate_ok[q] &= f[i][q].abs() <= info.rate_bound[i][q];
                finite &= y.is_finite() && f[i][q].is_finite();
            }
            if ns == 0 {
                info.min_state[q] = 0.0;
            }
            let stable = !checked || eig[q] < 0.0 || eig[q] == f64::NEG_INFINITY;
            info.rate_ok[q] &= finite;
            info.rounding_floor[q] = info.rate_ok[q] && info.max_abs_rate[q] > tol;
            let ok = finite && info.rate_ok[q] && info.min_state[q] >= -tol && stable;
            info.accepted[q] = ok;
            if !ok && info.reason[q].is_none() {
                let mut why = vec![];
                if !finite {
                    why.push("a state is not finite".to_string());
                }
                if finite && !info.rate_ok[q] {
                    let (mut worst, mut at) = (0.0f64, 0);
                    for i in 0..ns {
                        let r = f[i][q].abs() / info.rate_bound[i][q];
                        if r > worst {
                            (worst, at) = (r, i);
                        }
                    }
                    why.push(format!(
                        "max |dy/dt| {:.3e} > {tol:e} (state {at}: |dy/dt| {:.3e} over its bound {:.3e}, the \
                         larger of {tol:e} and the rounding floor)",
                        info.max_abs_rate[q],
                        f[at][q].abs(),
                        info.rate_bound[at][q]
                    ));
                }
                if info.min_state[q] < -tol {
                    why.push(format!("smallest state {:.3e} < -{tol:e}", info.min_state[q]));
                }
                if !stable {
                    why.push(format!("largest real eigenvalue {:.3e} >= 0", eig[q]));
                }
                info.reason[q] = Some(why.join(", "));
            }
        }
        // clamp at zero (an amount cannot be negative), states and the solver's copy
        for i in 0..ns {
            let reg = self.state_regs[i] as usize;
            let mut y = w.r[reg];
            for q in 0..W {
                y[q] = y[q].max(0.0);
            }
            w.r[reg] = y;
            w.y[i] = y;
        }
        w.r[0] = t_save;
        self.refresh(w);
        info
    }

    /// The acceptance of `rest_state` at the current states, which do not move: residual, smallest state and
    /// stability (the eigenvalues block by block), time held at `t_hold`.
    fn rest_check<const W: usize>(&self, w: &mut Work<W>, t_hold: f64, tol: f64) -> SteadyInfo<W> {
        let t_save = w.r[0];
        w.r[0] = [t_hold; W];
        lanes::run::<W>(&self.time_tape, &mut w.r);
        let mut eig = [f64::NEG_INFINITY; W];
        let mut checked = true;
        let mut bad: Vec<Option<String>> = vec![None; W];
        let mut scale = vec![[0.0f64; W]; self.n_states()];
        for (bi, blk) in self.blocks.iter().enumerate() {
            if blk.states.len() > EIGEN_MAX_STATES {
                checked = false;
            } else {
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
                self.add_rounding_scale(w, bi, &mut scale);
                for q in 0..W {
                    match self.block_max_real_eig::<W>(w, bi, q) {
                        Some(l) => eig[q] = eig[q].max(l),
                        None => {
                            eig[q] = f64::NAN;
                            bad[q].get_or_insert_with(|| format!("block {bi}: eigenvalues not computed"));
                        }
                    }
                }
            }
            lanes::run::<W>(&blk.inner_val, &mut w.r);
            lanes::run::<W>(&blk.post, &mut w.r);
        }
        self.accept(w, tol, eig, checked, bad, 0, t_save, scale)
    }

    /// The rest state of a model whose initial assignments set constants (x0 := X, Ptotal0 := P + ΣX, ...), as
    /// PhosKinTime's `SbmlModel._simulate_solve`: the rest state is solved, the initial assignments to constants are
    /// evaluated again from it (the states keep their values: `start(..., keep_state=True)`), and the rest state is
    /// solved again from there, at most `REST_ITERATIONS` times. Each round must reach the residual `tol` (as each
    /// of PhosKinTime's simulations must converge). A lane is settled when a round changes no state by more than
    /// `tol` (PhosKinTime's rule); the iteration goes on to `1e-4 tol + 1e-12 |y|` (the precision of the rest state
    /// itself) while it may; a round that settles is kept only if the residual at its own initial assignments
    /// (evaluated again from it) is within `tol` too, else the rounds go on (a change of 6e-9 in states of 1e4 moved
    /// Ptotal0 enough for a residual of 5e-8). Each lane keeps the round it settled at (lanes stay independent); the
    /// targets are then those of the accepted state's own initial assignments (at `t0`, as at the start), and the
    /// acceptance (residual, smallest state, stability) is that of the accepted state with them, as PhosKinTime
    /// checks it.
    /// Targets: constants and discrete variables. Without such initial assignments: `rest_state`.
    pub(crate) fn rest_state_settled<const W: usize>(
        &self,
        w: &mut Work<W>,
        t_hold: f64,
        tol: f64,
        t0: f64,
        settle: RestSettle,
    ) -> SteadyInfo<W> {
        if self.rest_ia_tape.is_empty() {
            return self.rest_state(w, t_hold, tol);
        }
        let debug = std::env::var_os("PKTCORE_DEBUG_STEADY").is_some();
        let ns = self.n_states();
        let mut kept = w.r.clone();
        let mut frozen = [false; W];
        // settled at the last round (its change within `tol` and at the rest state's precision): accepted when its
        // residual at its own initial assignments (this round's start) is within `tol` too, else on to further rounds
        let mut pending = [false; W];
        // per lane, once frozen: the reason it was not settled (a round's residual, or no settling), None: settled
        let mut failed: Vec<Option<String>> = vec![None; W];
        let mut iters = 0;
        // per state and lane: the residual bound of the lane's last round (tol, or its rounding floor)
        let mut bound = vec![[tol; W]; ns];
        // `rest_settle` other than the fixed point: where the next round starts from
        let mut fast = (settle != RestSettle::FixedPoint).then(|| Fast::<W>::new(settle));
        for k in 0..REST_ITERATIONS {
            let y_prev = w.y.clone();
            if k > 0 {
                let t_save = w.r[0];
                w.r[0] = [t0; W];
                lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
                lanes::run::<W>(&self.const_tape, &mut w.r);
                w.r[0] = t_save;
                self.refresh(w);
                if pending.iter().any(|&p| p) {
                    let t_save = w.r[0];
                    w.r[0] = [t_hold; W];
                    let f = self.rates_frozen(w);
                    w.r[0] = t_save;
                    self.refresh(w);
                    for q in 0..W {
                        if !std::mem::take(&mut pending[q]) {
                            continue;
                        }
                        let r = f.iter().map(|v| v[q].abs()).fold(0.0f64, |a, b| if b.is_nan() { f64::INFINITY } else { a.max(b) });
                        let within = f.iter().zip(&bound).all(|(v, b)| v[q].abs() <= b[q]);
                        if debug {
                            eprintln!("rest round {k} lane {q}: settled, max |dy/dt| {r:.3e} at its own initial assignments");
                        }
                        if within {
                            frozen[q] = true;
                            for (dst, src) in kept.iter_mut().zip(&w.r) {
                                dst[q] = src[q];
                            }
                        }
                    }
                    if frozen.iter().all(|&f| f) {
                        break;
                    }
                }
            }
            let info = self.rest_state(w, t_hold, tol);
            iters += info.iterations;
            // the lanes whose next round may start elsewhere than at this round's rest state
            let mut open = [false; W];
            let mut back = [false; W];
            for q in 0..W {
                if frozen[q] {
                    continue;
                }
                let (mut delta, mut fine) = (0.0f64, true);
                for i in 0..ns {
                    let d = (w.y[i][q] - y_prev[i][q]).abs();
                    delta = delta.max(if d.is_nan() { f64::INFINITY } else { d });
                    fine &= d <= 1e-4 * tol + 1e-12 * w.y[i][q].abs();
                }
                if debug {
                    eprintln!("rest round {k} lane {q}: max change {delta:.3e}, max |dy/dt| {:.3e}", info.max_abs_rate[q]);
                }
                // a round must reach the residual (as each of PhosKinTime's simulations must converge); the smallest
                // state and the stability are judged at the end
                let converged = info.rate_ok[q];
                for (b, rb) in bound.iter_mut().zip(&info.rate_bound) {
                    b[q] = rb[q];
                }
                let last = k + 1 == REST_ITERATIONS;
                if let Some(a) = fast.as_ref() {
                    // no rest state from an accelerated start, or one the acceptance would refuse (another root):
                    // the plain step of the round before it
                    let stable = !info.stability_checked || info.max_real_eigenvalue[q] < 0.0;
                    if a.moved[q] && !(converged && stable && info.min_state[q] >= -tol) && !last {
                        back[q] = true;
                        continue;
                    }
                }
                if converged && !(fine && delta <= tol) && !last {
                    // (the last two rounds are plain, so that the last change is one of the fixed point)
                    open[q] = k + 3 < REST_ITERATIONS;
                    continue;
                }
                if converged && !last {
                    pending[q] = true;
                    continue;
                }
                frozen[q] = true;
                for (dst, src) in kept.iter_mut().zip(&w.r) {
                    dst[q] = src[q];
                }
                if !converged {
                    failed[q] = Some(info.reason[q].clone().unwrap_or_else(|| "no rest state".into()));
                } else if delta > tol {
                    failed[q] = Some(format!(
                        "the initial amounts did not settle in {REST_ITERATIONS} solves (the initial assignments \
                         evaluated again from the rest state; last change {delta:.3e} > {tol:e})"
                    ));
                }
            }
            if frozen.iter().all(|&f| f) {
                break;
            }
            if let Some(a) = fast.as_mut() {
                self.next_start(w, a, &y_prev, open, back, t_hold, tol, t0);
            }
        }
        // every lane at the round it settled; the constants of its own initial assignments; accepted there (as
        // PhosKinTime checks the accepted state at its own initial assignments)
        w.r = kept;
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.y[i] = w.r[reg as usize];
        }
        let t_save = w.r[0];
        w.r[0] = [t0; W];
        lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
        lanes::run::<W>(&self.const_tape, &mut w.r);
        w.r[0] = t_save;
        self.refresh(w);
        let mut o = self.rest_check(w, t_hold, tol);
        o.iterations = iters;
        for q in 0..W {
            if let Some(why) = failed[q].take() {
                o.accepted[q] = false;
                o.reason[q] = Some(why);
            }
        }
        o
    }

    /// `rest_settle` "anderson" or "newton", after a round that started at `x` and reached the rest state in `w`:
    /// put into `w` where the next round starts from, per lane. `open` lanes may be accelerated; `back` lanes (their
    /// accelerated start gave no rest state) take the plain step of the round before; every other lane keeps its
    /// rest state. An accelerated start whose round changes the state more than the round before it did is rejected
    /// the same way; after `REJECTIONS` of them a lane goes on by plain steps.
    #[allow(clippy::too_many_arguments)]
    fn next_start<const W: usize>(
        &self,
        w: &mut Work<W>,
        a: &mut Fast<W>,
        x: &[[f64; W]],
        open: [bool; W],
        back: [bool; W],
        t_hold: f64,
        tol: f64,
        t0: f64,
    ) {
        let ns = self.n_states();
        let g = w.y.clone();
        let mut next = g.clone();
        let mut newton = [false; W];
        let mut write = false;
        for q in 0..W {
            let gq: Vec<f64> = (0..ns).map(|i| g[i][q]).collect();
            let rq: Vec<f64> = (0..ns).map(|i| g[i][q] - x[i][q]).collect();
            let norm = rq.iter().zip(&gq).fold(0.0f64, |m, (r, g)| m.max(r.abs() / (1.0 + g.abs())));
            let moved = std::mem::take(&mut a.moved[q]);
            let lane = &mut a.lane[q];
            if back[q] || (moved && open[q] && !(norm <= lane.norm)) {
                for (i, v) in next.iter_mut().enumerate() {
                    v[q] = lane.plain[i];
                }
                lane.history.clear();
                lane.reach *= 0.25;
                lane.rejections += 1;
                write = true;
                continue;
            }
            lane.plain = gq.clone();
            lane.norm = norm;
            if a.method == RestSettle::Anderson {
                lane.history.push((gq, rq));
                if lane.history.len() > ANDERSON_MEMORY + 1 {
                    lane.history.remove(0);
                }
            }
            let limit = if a.method == RestSettle::Newton { NEWTON_REJECTIONS } else { ANDERSON_REJECTIONS };
            if !open[q] || lane.rejections >= limit {
                continue;
            }
            if a.method == RestSettle::Newton {
                newton[q] = true;
            } else if let Some(c) = anderson(&lane.history).and_then(|c| {
                let (g, r) = lane.history.last().expect("a round");
                reach_of(c, g, r, lane.reach)
            }) {
                // the physical region, as the rest search keeps it
                if c.iter().zip(&lane.plain).all(|(&c, &g)| c.is_finite() && (c >= -tol || g < -tol)) {
                    for (i, v) in next.iter_mut().enumerate() {
                        v[q] = c[i];
                    }
                    a.moved[q] = true;
                    write = true;
                }
            }
        }
        if newton.iter().any(|&n| n) {
            let y = self.rest_newton(w, &g, newton, t_hold, tol, t0);
            for q in 0..W {
                if newton[q] && (0..ns).any(|i| y[i][q] != g[i][q]) {
                    for (v, y) in next.iter_mut().zip(&y) {
                        v[q] = y[q];
                    }
                    a.moved[q] = true;
                }
            }
            // the evaluations moved the states: write them back in every case
            write = true;
        }
        if write {
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.r[reg as usize] = next[i];
                w.y[i] = next[i];
            }
        }
    }

    /// Damped Newton on `f(y; c(y)) = 0` (`c` the initial assignments evaluated from `y`; `rest_newton_step`) from
    /// `g`, per lane in `run`; the other lanes and a lane without progress return `g`. A step is damped until the
    /// Newton step at the new point is shorter (the natural monotonicity test) and no state leaves the physical
    /// region; it stops when the step is at the rest state's precision (`1e-4 tol + 1e-12 |y|`).
    fn rest_newton<const W: usize>(
        &self,
        w: &mut Work<W>,
        g: &[[f64; W]],
        run: [bool; W],
        t_hold: f64,
        tol: f64,
        t0: f64,
    ) -> Vec<[f64; W]> {
        let debug = std::env::var_os("PKTCORE_DEBUG_STEADY").is_some();
        let mut y = g.to_vec();
        let (mut d, ok) = self.rest_newton_at(w, &y, t_hold, t0, tol);
        let norm = |d: &[[f64; W]], y: &[[f64; W]], q: usize| {
            d.iter().zip(y).fold(0.0f64, |m, (d, y)| {
                let v = d[q].abs() / (1.0 + y[q].abs());
                if v.is_nan() { f64::INFINITY } else { m.max(v) }
            })
        };
        let mut done: [bool; W] = std::array::from_fn(|q| !run[q] || !ok[q] || !norm(&d, &y, q).is_finite());
        let mut lambda = [1.0f64; W];
        for it in 0..NEWTON_TRIALS {
            for q in 0..W {
                if !done[q] && d.iter().zip(&y).all(|(d, y)| d[q].abs() <= 1e-4 * tol + 1e-12 * y[q].abs()) {
                    for (y, d) in y.iter_mut().zip(&d) {
                        y[q] += d[q];
                    }
                    done[q] = true;
                }
                if debug && run[q] {
                    eprintln!("rest newton {it} lane {q}: step {:.3e}, damping {}, done {}", norm(&d, &y, q), lambda[q], done[q]);
                }
            }
            if done.iter().all(|&d| d) {
                break;
            }
            let z: Vec<[f64; W]> = y
                .iter()
                .zip(&d)
                .map(|(y, d)| std::array::from_fn(|q| if done[q] { y[q] } else { y[q] + lambda[q] * d[q] }))
                .collect();
            let (dz, okz) = self.rest_newton_at(w, &z, t_hold, t0, tol);
            for q in 0..W {
                if done[q] {
                    continue;
                }
                let inside = z.iter().zip(g).all(|(z, g)| z[q].is_finite() && (z[q] >= -tol || g[q] < -tol));
                if okz[q] && inside && norm(&dz, &z, q) < (1.0 - 0.25 * lambda[q]) * norm(&d, &y, q) {
                    for i in 0..y.len() {
                        y[i][q] = z[i][q];
                        d[i][q] = dz[i][q];
                    }
                    lambda[q] = (2.0 * lambda[q]).min(1.0);
                } else {
                    lambda[q] *= 0.5;
                    done[q] = lambda[q] < NEWTON_MIN_DAMPING;
                }
            }
        }
        y
    }

    /// `rest_newton_step` at `y`, the initial assignments evaluated from it.
    fn rest_newton_at<const W: usize>(&self, w: &mut Work<W>, y: &[[f64; W]], t_hold: f64, t0: f64, tol: f64) -> (Vec<[f64; W]>, [bool; W]) {
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = y[i];
        }
        let t_save = w.r[0];
        w.r[0] = [t0; W];
        lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
        lanes::run::<W>(&self.const_tape, &mut w.r);
        w.r[0] = [t_hold; W];
        let f = self.rates_frozen(w);
        let out = self.rest_newton_step(w, t0, t_hold, y, &f, tol);
        w.r[0] = t_save;
        self.refresh(w);
        out
    }

    /// Rates of every state with time held (the time register as set); block by block.
    fn rates_frozen<const W: usize>(&self, w: &mut Work<W>) -> Vec<[f64; W]> {
        lanes::run::<W>(&self.time_tape, &mut w.r);
        let mut f = vec![[0.0; W]; self.n_states()];
        for blk in &self.blocks {
            lanes::run::<W>(&blk.inner_val, &mut w.r);
            for (k, &s) in blk.states.iter().enumerate() {
                f[s] = w.r[blk.freg[k] as usize];
            }
            lanes::run::<W>(&blk.post, &mut w.r);
        }
        f
    }

    /// Factor `diag(1/h) - J` (the block's Jacobian registers as evaluated) per lane into the work's block factors.
    pub(crate) fn factor_shifted<const W: usize>(&self, w: &mut Work<W>, bi: usize, h: &[f64; W]) -> [bool; W] {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        match &blk.sparse {
            None => {
                let m = &mut w.lu[bi];
                for v in m.iter_mut() {
                    *v = [0.0; W];
                }
                for i in 0..n {
                    m[i * n + i] = std::array::from_fn(|q| 1.0 / h[q]);
                }
                for (e, &(i, j)) in blk.jent.iter().enumerate() {
                    let jv = w.r[blk.jreg[e] as usize];
                    let x = &mut m[i as usize * n + j as usize];
                    for q in 0..W {
                        x[q] -= jv[q];
                    }
                }
                w.have[bi] = false; // the solver's factors (I - gJ) are gone
                lanes::factor::<W>(n, m, &mut w.piv[bi])
            }
            Some(sp) => {
                let nnz = sp.pattern.row_idx().len();
                let mut ok = [true; W];
                for q in 0..W {
                    let vals = &mut w.vals[..nnz];
                    vals.fill(0.0);
                    for &d in &sp.diag_slot {
                        vals[d] = 1.0 / h[q];
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        vals[slot] -= w.r[blk.jreg[e] as usize][q];
                    }
                    let mat = faer::sparse::SparseColMatRef::new(sp.pattern.as_ref(), vals);
                    match faer::sparse::linalg::solvers::Lu::try_new_with_symbolic(sp.symbolic.clone(), mat) {
                        Ok(lu) => w.splu[bi][q] = Some(lu),
                        Err(_) => {
                            w.splu[bi][q] = None;
                            ok[q] = false;
                        }
                    }
                }
                w.have[bi] = false;
                ok
            }
        }
    }

    pub(crate) fn solve_shifted<const W: usize>(&self, w: &mut Work<W>, bi: usize) {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        match &blk.sparse {
            None => lanes::lu_solve::<W>(n, &w.lu[bi], &w.piv[bi], &mut w.rhs[..n]),
            Some(_) => {
                use faer::linalg::solvers::Solve;
                for q in 0..W {
                    let Some(lu) = w.splu[bi][q].as_ref() else {
                        for i in 0..n {
                            w.rhs[i][q] = 0.0;
                        }
                        continue;
                    };
                    for i in 0..n {
                        w.col[i] = w.rhs[i][q];
                    }
                    lu.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut w.col[..n], n, 1));
                    for i in 0..n {
                        w.rhs[i][q] = w.col[i];
                    }
                }
            }
        }
    }

    /// The factorization of a block with conservation laws (`W`, the orthonormal basis of the complement of the
    /// stoichiometry's range) for the rest search: the bordered matrix `[A sW; sW^T 0]`, `A = I/h - J`, whose
    /// solution `[dy; mu]` of `[f; 0]` (`bordered_solve`) has `dy` in the range (W^T dy = 0) with `Z^T A dy = Z^T f`
    /// there: the step of the conservation-reduced block. `I/h - J` alone is singular along W as h grows (W^T J = 0):
    /// its solve amplifies the rounding of f along W by h and, through the factorization's own rounding, spoils the
    /// step in the range as well (a projection of that step afterwards stalls). `s = max(1/h, max |J|)` scales the
    /// border to the matrix. False: the lane's matrix could not be factored.
    pub(crate) fn bordered_factor<const W: usize>(&self, w: &Work<W>, bi: usize, h: &[f64; W], b: &mut Border<W>) -> [bool; W] {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        let m = b.m;
        let nb = n + m;
        let z = &blk.null_basis;
        let mut s = [0.0f64; W];
        for q in 0..W {
            s[q] = 1.0 / h[q];
        }
        for &r in &blk.jreg {
            let jv = w.r[r as usize];
            for q in 0..W {
                s[q] = s[q].max(jv[q].abs());
            }
        }
        match &blk.bordered {
            None => {
                let a = &mut b.dense;
                for v in a.iter_mut() {
                    *v = [0.0; W];
                }
                for i in 0..n {
                    a[i * nb + i] = std::array::from_fn(|q| 1.0 / h[q]);
                }
                for (e, &(i, j)) in blk.jent.iter().enumerate() {
                    let jv = w.r[blk.jreg[e] as usize];
                    let x = &mut a[i as usize * nb + j as usize];
                    for q in 0..W {
                        x[q] -= jv[q];
                    }
                }
                for k in 0..m {
                    for i in 0..n {
                        let v: [f64; W] = std::array::from_fn(|q| s[q] * z[k * n + i]);
                        a[i * nb + n + k] = v;
                        a[(n + k) * nb + i] = v;
                    }
                }
                lanes::factor::<W>(nb, a, &mut b.piv)
            }
            Some(sp) => {
                let nnz = sp.pattern.row_idx().len();
                let nj = blk.jent.len();
                let mut ok = [true; W];
                for q in 0..W {
                    let vals = &mut b.vals[..nnz];
                    vals.fill(0.0);
                    for &d in &sp.diag_slot[..n] {
                        vals[d] = 1.0 / h[q];
                    }
                    for e in 0..nj {
                        vals[sp.ent_slot[e]] -= w.r[blk.jreg[e] as usize][q];
                    }
                    for k in 0..m {
                        for i in 0..n {
                            let v = s[q] * z[k * n + i];
                            vals[sp.ent_slot[nj + k * n + i]] = v;
                            vals[sp.ent_slot[nj + m * n + k * n + i]] = v;
                        }
                    }
                    let mat = faer::sparse::SparseColMatRef::new(sp.pattern.as_ref(), vals);
                    b.lu[q] = faer::sparse::linalg::solvers::Lu::try_new_with_symbolic(sp.symbolic.clone(), mat).ok();
                    ok[q] = b.lu[q].is_some();
                }
                ok
            }
        }
    }

    /// The solve with `bordered_factor`'s factors: `w.rhs[..n]` (in the range) replaced by the step `dy`; 0 in a
    /// lane whose matrix could not be factored.
    pub(crate) fn bordered_solve<const W: usize>(&self, w: &mut Work<W>, bi: usize, b: &mut Border<W>) {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        let nb = n + b.m;
        match &blk.bordered {
            None => {
                for i in 0..n {
                    b.rhs[i] = w.rhs[i];
                }
                for k in 0..b.m {
                    b.rhs[n + k] = [0.0; W];
                }
                lanes::lu_solve::<W>(nb, &b.dense, &b.piv, &mut b.rhs);
                for i in 0..n {
                    w.rhs[i] = b.rhs[i];
                }
            }
            Some(_) => {
                use faer::linalg::solvers::Solve;
                for q in 0..W {
                    let Some(lu) = b.lu[q].as_ref() else {
                        for i in 0..n {
                            w.rhs[i][q] = 0.0;
                        }
                        continue;
                    };
                    for i in 0..n {
                        b.col[i] = w.rhs[i][q];
                    }
                    b.col[n..nb].fill(0.0);
                    lu.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut b.col[..nb], nb, 1));
                    for i in 0..n {
                        w.rhs[i][q] = b.col[i];
                    }
                }
            }
        }
    }

    /// Largest real part of the eigenvalues of the block's Jacobian (registers as evaluated) for lane `q`, on the
    /// block's conservation-reduced system. With conservation laws (`W^T y = c`) the reduced coordinates are the
    /// states other than `m` eliminated ones (`y_p = c' - L y_i`, pivots by complete pivoting on `W^T`), whose Jacobian
    /// is `J_ii - J_ip L`: it keeps the scaling of the states, so that the balancing (a diagonal similarity by powers
    /// of 2, exact) evens out rows and columns as it does on `J` itself. The rotated `Z^T J Z` mixes the scales of
    /// every state into every coordinate: with |J| up to 1e10 its eigenvalues are off by 1e-3, which made stable
    /// rest states look unstable (kinase_complex). Its eigenvalues are those of `Z^T J Z` in exact arithmetic.
    fn block_max_real_eig<const W: usize>(&self, w: &Work<W>, bi: usize, q: usize) -> Option<f64> {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        let r = blk.range_rank;
        if r == 0 {
            return Some(f64::NEG_INFINITY);
        }
        let mut j = vec![0.0f64; n * n];
        for (e, &(a, b)) in blk.jent.iter().enumerate() {
            j[a as usize * n + b as usize] = w.r[blk.jreg[e] as usize][q];
        }
        let mut red = if r == n {
            j
        } else {
            let (keep, l) = reduction(n, n - r, &blk.null_basis);
            let (nr, m) = (keep.len(), n - r);
            let piv: Vec<usize> = (0..n).filter(|i| !keep.contains(i)).collect();
            let mut a = vec![0.0f64; nr * nr];
            for (x, &ix) in keep.iter().enumerate() {
                for (y, &iy) in keep.iter().enumerate() {
                    let mut v = j[ix * n + iy];
                    for k in 0..m {
                        v -= j[ix * n + piv[k]] * l[k * nr + y];
                    }
                    a[x * nr + y] = v;
                }
            }
            a
        };
        let nr = r;
        max_real_eig(nr, &mut red)
    }
}

/// The lanes' record of `rest_settle` "anderson" and "newton" (`Compiled::next_start`).
struct Fast<const W: usize> {
    method: RestSettle,
    /// the lane's last round started at an accelerated point
    moved: [bool; W],
    lane: [FastLane; W],
}

#[derive(Default)]
struct FastLane {
    /// the rest state and the change `|F(x) - x|` (scaled max norm) of the last round not rejected
    plain: Vec<f64>,
    norm: f64,
    /// Anderson: (F(x), F(x) - x) of the last rounds, the oldest first
    history: Vec<(Vec<f64>, Vec<f64>)>,
    /// Anderson: the longest step, in plain steps (`ANDERSON_REACH`)
    reach: f64,
    rejections: usize,
}

impl<const W: usize> Fast<W> {
    fn new(method: RestSettle) -> Fast<W> {
        Fast { method, moved: [false; W], lane: std::array::from_fn(|_| FastLane { reach: ANDERSON_REACH, ..FastLane::default() }) }
    }
}

/// The Anderson point of a history of (g = F(x), r = g - x): `g_k - dG gamma`, `gamma` the least-squares solution
/// of `dR gamma = r_k` (differences of consecutive entries; rows scaled by 1 / (1 + |g_k|); modified Gram-Schmidt,
/// the newest difference first, a column that adds nothing left out). None: nothing to extrapolate from.
fn anderson(history: &[(Vec<f64>, Vec<f64>)]) -> Option<Vec<f64>> {
    let (g, r) = history.last()?;
    let weight: Vec<f64> = g.iter().map(|g| 1.0 / (1.0 + g.abs())).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    // the QR of the scaled residual differences: q, the columns of R, the difference of g of each column
    let mut q: Vec<Vec<f64>> = vec![];
    let mut upper: Vec<Vec<f64>> = vec![];
    let mut dg: Vec<Vec<f64>> = vec![];
    for k in (1..history.len()).rev() {
        let ((g1, r1), (g0, r0)) = (&history[k], &history[k - 1]);
        let mut v: Vec<f64> = (0..g.len()).map(|i| (r1[i] - r0[i]) * weight[i]).collect();
        let before = dot(&v, &v).sqrt();
        let mut col = vec![];
        for qj in &q {
            let c = dot(qj, &v);
            for (v, qj) in v.iter_mut().zip(qj) {
                *v -= c * qj;
            }
            col.push(c);
        }
        let after = dot(&v, &v).sqrt();
        if !(after > 1e-8 * before && after.is_finite()) {
            continue;
        }
        v.iter_mut().for_each(|v| *v /= after);
        col.push(after);
        q.push(v);
        upper.push(col);
        dg.push(g1.iter().zip(g0).map(|(a, b)| a - b).collect());
    }
    if q.is_empty() {
        return None;
    }
    let scaled: Vec<f64> = r.iter().zip(&weight).map(|(r, w)| r * w).collect();
    let mut gamma: Vec<f64> = q.iter().map(|q| dot(q, &scaled)).collect();
    for j in (0..gamma.len()).rev() {
        for k in j + 1..gamma.len() {
            gamma[j] -= upper[k][j] * gamma[k];
        }
        gamma[j] /= upper[j][j];
    }
    Some((0..g.len()).map(|i| g[i] - gamma.iter().zip(&dg).map(|(c, d)| c * d[i]).sum::<f64>()).collect())
}

/// The Anderson point `c` for a round from `x = g - r` to `g`: None where it lies against the plain step (the map
/// expands there and the extrapolation heads for a point it moves away from), else no further from `x` than `reach`
/// plain steps.
fn reach_of(c: Vec<f64>, g: &[f64], r: &[f64], reach: f64) -> Option<Vec<f64>> {
    let (mut along, mut length, mut step) = (0.0f64, 0.0f64, 0.0f64);
    for i in 0..g.len() {
        let w = 1.0 / (1.0 + g[i].abs());
        let (d, r) = ((c[i] - (g[i] - r[i])) * w, r[i] * w);
        along += d * r;
        length += d * d;
        step += r * r;
    }
    if !(along > 0.0) {
        return None;
    }
    let t = (reach * step.sqrt() / length.sqrt()).min(1.0);
    Some(if t < 1.0 { (0..g.len()).map(|i| (g[i] - r[i]) + t * (c[i] - (g[i] - r[i]))).collect() } else { c })
}

/// Largest real part of the eigenvalues of a dense matrix (row-major n x n, balanced in place), accurate for small
/// eigenvalues next to large ones: the QR algorithm places an eigenvalue to about eps |A| (absolute), so beside
/// rates of 1e12 a slow mode of -1e-3 can come out positive (balancing alone does not cure it). The eigenvalues
/// `mu` of `A^{-1}` place the small ones to about eps |A^{-1}| |lambda|^2 instead. Each eigenvalue is taken from the
/// side that places it better: those of `A` with |lambda| >= `tau / 2`, those of `1 / mu` with |1 / mu| < `2 tau`,
/// `tau = sqrt(|A| / |A^{-1}|)` (Frobenius norms; at `tau` both errors are about eps |A|; the bands overlap so that
/// no eigenvalue near `tau` is missed by both). A singular `A` (an eigenvalue 0): the eigenvalues of `A` alone.
fn max_real_eig(n: usize, a: &mut [f64]) -> Option<f64> {
    if n == 0 {
        return Some(f64::NEG_INFINITY);
    }
    balance(n, a);
    let mat = faer::Mat::<f64>::from_fn(n, n, |i, j| a[i * n + j]);
    let ev = mat.eigenvalues().ok()?;
    let direct = || ev.iter().map(|c| c.re).fold(f64::NEG_INFINITY, f64::max);
    let inv = faer::linalg::solvers::DenseSolveCore::inverse(&mat.partial_piv_lu());
    let (na, ni) = (mat.norm_l2(), inv.norm_l2());
    if !(ni.is_finite() && ni > 0.0 && na > 0.0) {
        return Some(direct());
    }
    let Ok(evi) = inv.eigenvalues() else { return Some(direct()) };
    let tau = (na / ni).sqrt();
    let large = ev.iter().filter(|c| c.norm() >= 0.5 * tau).map(|c| c.re);
    // Re(1/mu) = Re(mu) / |mu|^2
    let small = evi.iter().filter(|c| c.norm() > 0.5 / tau).map(|c| c.re / (c.re * c.re + c.im * c.im));
    Some(large.chain(small).fold(f64::NEG_INFINITY, f64::max))
}

/// The rest search on a block with conservation laws (`range_rank < n`): the scratch and the factors of its
/// bordered solve (`Compiled::bordered_factor`).
pub(crate) struct Border<const W: usize> {
    /// conservation laws (n - r)
    m: usize,
    /// dense blocks: the bordered matrix (row-major, (n + m)^2, then its factors), its pivots and right-hand side
    dense: Vec<[f64; W]>,
    piv: Vec<[f64; W]>,
    rhs: Vec<[f64; W]>,
    /// sparse blocks: one lane's matrix values and right-hand side, and each lane's factors
    vals: Vec<f64>,
    col: Vec<f64>,
    lu: Vec<Option<faer::sparse::linalg::solvers::Lu<usize, f64>>>,
}

impl<const W: usize> Border<W> {
    pub(crate) fn new(c: &Compiled, bi: usize) -> Border<W> {
        let blk = &c.blocks[bi];
        let n = blk.states.len();
        let m = n - blk.range_rank;
        let nb = n + m;
        let (dense, piv, rhs, vals, col) = match &blk.bordered {
            None => (vec![[0.0; W]; nb * nb], vec![[0.0; W]; nb], vec![[0.0; W]; nb], vec![], vec![]),
            Some(sp) => (vec![], vec![], vec![], vec![0.0; sp.pattern.row_idx().len()], vec![0.0; nb]),
        };
        Border { m, dense, piv, rhs, vals, col, lu: (0..W).map(|_| None).collect() }
    }
}

/// The conservation reduction of a block with `m` laws `G = W^T` (`w`: n x m column-major): the states kept as
/// coordinates (ascending) and `L` (m x (n - m), row-major) with `y_p = G_p^{-1} c - L y_keep`, `p` the eliminated
/// states (ascending). Pivots by Gauss-Jordan elimination with complete pivoting on `G`.
fn reduction(n: usize, m: usize, w: &[f64]) -> (Vec<usize>, Vec<f64>) {
    // g: m x n row-major
    let mut g: Vec<f64> = (0..m).flat_map(|k| (0..n).map(move |i| (k, i))).map(|(k, i)| w[k * n + i]).collect();
    let mut used_row = vec![false; m];
    let mut pivot_of_row = vec![usize::MAX; m];
    let mut is_piv = vec![false; n];
    for _ in 0..m {
        let (mut best, mut br, mut bc) = (-1.0f64, 0, 0);
        for k in (0..m).filter(|&k| !used_row[k]) {
            for i in (0..n).filter(|&i| !is_piv[i]) {
                if g[k * n + i].abs() > best {
                    (best, br, bc) = (g[k * n + i].abs(), k, i);
                }
            }
        }
        used_row[br] = true;
        is_piv[bc] = true;
        pivot_of_row[br] = bc;
        let p = g[br * n + bc];
        for i in 0..n {
            g[br * n + i] /= p;
        }
        for k in (0..m).filter(|&k| k != br) {
            let f = g[k * n + bc];
            if f != 0.0 {
                for i in 0..n {
                    g[k * n + i] -= f * g[br * n + i];
                }
            }
        }
    }
    let keep: Vec<usize> = (0..n).filter(|&i| !is_piv[i]).collect();
    let piv: Vec<usize> = (0..n).filter(|&i| is_piv[i]).collect();
    let nr = keep.len();
    let mut l = vec![0.0f64; m * nr];
    for (k, &pc) in piv.iter().enumerate() {
        let row = pivot_of_row.iter().position(|&c| c == pc).unwrap();
        for (y, &iy) in keep.iter().enumerate() {
            l[k * nr + y] = g[row * n + iy];
        }
    }
    (keep, l)
}

/// Balancing of a dense matrix (row-major n x n) in place: a diagonal similarity by powers of 2 that evens out the
/// norms of each row and column (off the diagonal), as LAPACK's `gebal` without permutations (Parlett & Reinsch
/// 1969). The eigenvalues are unchanged (the scaling is exact) and computed more accurately.
fn balance(n: usize, a: &mut [f64]) {
    const RADIX: f64 = 2.0;
    for _sweep in 0..100 {
        let mut done = true;
        for i in 0..n {
            let (mut c, mut r) = (0.0f64, 0.0f64);
            for k in (0..n).filter(|&k| k != i) {
                c += a[k * n + i].abs();
                r += a[i * n + k].abs();
            }
            if c == 0.0 || r == 0.0 || !c.is_finite() || !r.is_finite() {
                continue;
            }
            let s = c + r;
            let mut f = 1.0f64;
            let mut g = r / RADIX;
            while c < g {
                f *= RADIX;
                c *= RADIX * RADIX;
            }
            g = r * RADIX;
            while c > g {
                f /= RADIX;
                c /= RADIX * RADIX;
            }
            if (c + r) / f < 0.95 * s {
                done = false;
                for k in 0..n {
                    a[i * n + k] /= f;
                    a[k * n + i] *= f;
                }
            }
        }
        if done {
            break;
        }
    }
}
