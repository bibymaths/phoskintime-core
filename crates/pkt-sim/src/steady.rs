//! The rest state of a model (PhosKinTime's initial_condition_policy "steady_state_all").
//!
//! Time is held at `t_hold` (every reference to time reads it). The blocks are solved in their topological order:
//! a block's rest state given the rest states of the blocks before it. Each block uses pseudo-transient continuation,
//! `(I/h - J) dy = f(y)` with the exact block Jacobian, and the step `h` grows by switched
//! evolution relaxation (`h <- h * |f_old| / |f_new|`, at least doubled after an accepted step; quartered after a
//! rejected one) until the iteration is Newton's. A step is a backward-Euler
//! step of the block's own dynamics, so it keeps every conserved total of the block exactly (the increment lies in
//! the range of the stoichiometry) and it is drawn to a stable rest point, as a simulation to rest is. A block stops
//! when max |f| <= 1e-4 `tol`, after at most `POLISH` further steps that keep it there: the residual alone does not
//! place a state that only decays (y' = -k y stops at y = 1e-4 tol / k; each further step divides it by 1 + h k).
//! The polishing steps are projected onto the range of the stoichiometry (the block's orthonormal basis), so the
//! rounding of f along a conservation law is not multiplied by their large `h`.
//!
//! Accepted per lane by PhosKinTime's rule (`System.steady_state_y0` in `model/network.py`): max |dy/dt| <= `tol`, every state >= -`tol`,
//! and every eigenvalue of the Jacobian, conservation-reduced, with a negative real part. The Jacobian of the whole
//! system is block triangular in the block order, so its eigenvalues are those of the blocks' Jacobians, which are
//! exact here; above `EIGEN_MAX_STATES` states in one block the check is skipped and reported. The accepted state
//! is clamped at 0 (as PhosKinTime's `_RestStart` does: an amount cannot be negative).
//!
//! A model whose initial assignments set constants (x0 := X, Ptotal0 := P + ΣX) has the rest state of its own
//! initial assignments (`rest_state_settled`, as PhosKinTime v0.7.4's `SbmlModel._simulate_solve`): the initial
//! assignments are evaluated again from each rest state and the rest state solved again, until a solve changes no
//! state by more than `tol`, at most `REST_ITERATIONS` times. A pre-equilibration keeps them from the start (PEtab).

use pkt_kernels::lanes;
use crate::solver::{Compiled, Work};

/// As PhosKinTime's `sim.steady.EIGEN_MAX_STATES`.
pub const EIGEN_MAX_STATES: usize = 1000;
const MAX_ITER: usize = 5000;
const H0: f64 = 1e-2;
const H_MAX: f64 = 1e15;
/// Newton steps after the residual met its stop tolerance (see `rest_state`)
const POLISH: usize = 2;
/// As PhosKinTime's `SbmlModel.REST_ITERATIONS`: the rest solves of a model whose initial assignments set constants.
pub const REST_ITERATIONS: usize = 50;

/// Record of a rest-state computation, per lane; see the module documentation.
#[derive(Debug, Clone)]
pub struct SteadyInfo<const W: usize> {
    /// the lane's rest state met the acceptance rule
    pub accepted: [bool; W],
    /// max |dy/dt| over the states at the final point, before clamping at 0
    pub max_abs_rate: [f64; W],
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
            let mut border = (blk.range_rank < n).then(|| Border::<W>::new(self, bi, w));
            // the states not negative at the start: the search keeps them so (see the rejection below)
            let nonneg: Vec<[bool; W]> =
                (0..n).map(|i| std::array::from_fn(|q| w.r[blk.sreg[i] as usize][q] >= -tol)).collect();
            if std::env::var_os("PKTCORE_DEBUG_STEADY_Y").is_some() {
                eprintln!("Y0 block {bi} states {:?} y {:?}", blk.states, (0..n).map(|i| w.r[blk.sreg[i] as usize][0]).collect::<Vec<_>>());
            }
            let mut it = 0;
            loop {
                // f and J at the current states
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
                for q in 0..W {
                    let mut m = 0.0f64;
                    for i in 0..n {
                        m = m.max(w.r[blk.freg[i] as usize][q].abs());
                    }
                    // converged: the residual four orders of magnitude below the acceptance tolerance, then up to
                    // `POLISH` more steps. The residual alone does not place every state: one that only decays
                    // (y' = -k y) stops at y = stop_tol / k, not at its rest state 0; each further step divides
                    // it by 1 + h k. A step that would leave the residual above `stop_tol` is undone
                    if m <= stop_tol && !done[q] {
                        if m == 0.0 || polish[q] >= POLISH {
                            done[q] = true;
                        } else {
                            polish[q] += 1;
                        }
                    }
                    fnorm[q] = if m.is_nan() { f64::INFINITY } else { m };
                }
                if it == 0 && std::env::var_os("PKTCORE_DEBUG_STEADY_Y").is_some() {
                    if let Some(b) = border.as_ref() {
                        for k in 0..b.m {
                            let t: f64 = (0..n).map(|i| blk.null_basis[k * n + i] * w.r[blk.freg[i] as usize][0]).sum();
                            let fm = (0..n).map(|i| w.r[blk.freg[i] as usize][0].abs()).fold(0.0, f64::max);
                            eprintln!("law {k}: W^T f {t:e}, max |f| {fm:e}, w {:?}", &blk.null_basis[k * n..(k + 1) * n]);
                        }
                    }
                }
                if done.iter().all(|&d| d) || it >= MAX_ITER {
                    break;
                }
                it += 1;
                // (I/h - J) dy = f, per lane
                for i in 0..n {
                    w.rhs[i] = w.r[blk.freg[i] as usize];
                    w.yb[i] = w.r[blk.sreg[i] as usize];
                }
                // a block with conservation laws: the bordered system (see `Border`), whose step lies in the range of
                // the stoichiometry; else (I/h - J) dy = f
                let ok = match border.as_mut() {
                    Some(b) => self.bordered_step(w, bi, &h, b),
                    None => {
                        let ok = self.factor_shifted(w, bi, &h);
                        self.solve_shifted(w, bi);
                        ok
                    }
                };
                // trial point
                let mut step_rel = [0.0f64; W];
                for i in 0..n {
                    let mut y = w.yb[i];
                    for q in 0..W {
                        let d = if done[q] || !ok[q] { 0.0 } else { w.rhs[i][q] };
                        y[q] += d;
                        step_rel[q] = step_rel[q].max(d.abs() / (1e-300 + y[q].abs().max(1e-12)));
                    }
                    w.r[blk.sreg[i] as usize] = y;
                }
                lanes::run::<W>(&blk.inner_val, &mut w.r);
                let mut restore = [false; W];
                for q in 0..W {
                    if done[q] {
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
                    if std::env::var_os("PKTCORE_DEBUG_STEADY_IT").is_some() {
                        eprintln!("it {it} lane {q}: |f| {:.3e} -> {m:.3e}, h {:.3e}, step_rel {:.3e}, ok {}", fnorm[q], h[q], step_rel[q], ok[q]);
                    }
                    // a residual at rounding level is noise: never a reason to reject. A step that takes a state
                    // below -tol that was not negative at the start leaves the physical region: rejected, as a
                    // simulation from the start would not go there (a large step can jump to a rest state with
                    // negative amounts, which saturating rates allow: saturating_drive)
                    if !finite || negative || (m > 2.0 * fnorm[q] && m > 100.0 * stop_tol) {
                        // reject: back to the last point, a shorter pseudo-time step
                        restore[q] = true;
                        h[q] *= 0.25;
                        if h[q] < 1e-14 {
                            done[q] = true;
                            bad[q].get_or_insert_with(|| format!("block {bi}: continuation stalled (no finite, non-negative step)"));
                        }
                        continue;
                    }
                    // switched evolution relaxation, at least doubling h after an accepted step
                    let ratio = if m > 0.0 { fnorm[q] / m } else { 10.0 };
                    h[q] = (h[q] * ratio.clamp(2.0, 10.0)).min(H_MAX);
                    // converged: Newton (largest h) and the step is at rounding level, or no progress any more
                    if h[q] >= H_MAX * 0.999 && step_rel[q] <= 1e-13 {
                        done[q] = true;
                    }
                    // no halving of the best residual in 50 iterations: as close as rounding allows
                    if m < 0.5 * best[q] {
                        best[q] = m;
                        since_best[q] = 0;
                    } else {
                        since_best[q] += 1;
                        if since_best[q] >= 50 {
                            done[q] = true;
                        }
                    }
                    if h[q] >= 1e8 && m >= 0.99 * fnorm[q] {
                        stalled[q] += 1;
                        if stalled[q] >= 30 {
                            done[q] = true;
                        }
                    } else {
                        stalled[q] = 0;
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
            if std::env::var_os("PKTCORE_DEBUG_STEADY_Y").is_some() {
                eprintln!("Y1 block {bi} states {:?} y {:?}", blk.states, (0..n).map(|i| w.r[blk.sreg[i] as usize][0]).collect::<Vec<_>>());
            }
            if std::env::var_os("PKTCORE_DEBUG_STEADY").is_some() {
                eprintln!("block {bi} n {n}: {it} iterations, |f| {:?}, h {:?}, done {:?}", fnorm, h, done);
                for q in 0..W {
                    let (mut im, mut fm) = (0, 0.0f64);
                    for i in 0..n {
                        let v = w.r[blk.freg[i] as usize][q].abs();
                        if v > fm {
                            (im, fm) = (i, v);
                        }
                    }
                    eprintln!("block {bi} lane {q}: max |f| {fm:e} at state {} (y {:e})", blk.states[im], w.r[blk.sreg[im] as usize][q]);
                }
                if let Some(b) = border.as_ref() {
                    eprintln!("block {bi}: totals drift {:?} totals {:?}", b.drift(self, bi, w), b.totals);
                }
            }
            // stability of the block (exact Jacobian at the final point; conservation-reduced)
            if n > EIGEN_MAX_STATES {
                checked = false;
            } else {
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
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
        self.accept(w, tol, eig, checked, bad, iters, t_save)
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
    ) -> SteadyInfo<W> {
        let ns = self.n_states();
        let f = self.rates_frozen(w);
        let mut info = SteadyInfo {
            accepted: [false; W],
            max_abs_rate: [0.0; W],
            min_state: [f64::INFINITY; W],
            max_real_eigenvalue: if checked { eig } else { [f64::NAN; W] },
            stability_checked: checked,
            iterations: iters,
            reason: bad,
        };
        for q in 0..W {
            let mut finite = true;
            for i in 0..ns {
                let y = w.r[self.state_regs[i] as usize][q];
                info.min_state[q] = info.min_state[q].min(y);
                info.max_abs_rate[q] = info.max_abs_rate[q].max(f[i][q].abs());
                finite &= y.is_finite() && f[i][q].is_finite();
            }
            if ns == 0 {
                info.min_state[q] = 0.0;
            }
            let stable = !checked || eig[q] < 0.0 || eig[q] == f64::NEG_INFINITY;
            let ok = finite && info.max_abs_rate[q] <= tol && info.min_state[q] >= -tol && stable;
            info.accepted[q] = ok;
            if !ok && info.reason[q].is_none() {
                let mut why = vec![];
                if !finite {
                    why.push("a state is not finite".to_string());
                }
                if info.max_abs_rate[q] > tol {
                    why.push(format!("max |dy/dt| {:.3e} > {tol:e}", info.max_abs_rate[q]));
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
        for (bi, blk) in self.blocks.iter().enumerate() {
            if blk.states.len() > EIGEN_MAX_STATES {
                checked = false;
            } else {
                lanes::run::<W>(&blk.inner_jac, &mut w.r);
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
        self.accept(w, tol, eig, checked, bad, 0, t_save)
    }

    /// The rest state of a model whose initial assignments set constants (x0 := X, Ptotal0 := P + ΣX, ...), as
    /// PhosKinTime's `SbmlModel._simulate_solve`: the rest state is solved, the initial assignments to constants are
    /// evaluated again from it (the states keep their values: `start(..., keep_state=True)`), and the rest state is
    /// solved again from there, at most `REST_ITERATIONS` times. Each round must reach the residual `tol` (as each
    /// of PhosKinTime's simulations must converge). A lane is settled when a round changes no state by more than
    /// `tol` (PhosKinTime's rule); the iteration goes on to `1e-4 tol + 1e-12 |y|` (the precision of the rest state
    /// itself) while it may. Each lane keeps the round it settled at (lanes stay independent); the targets are then
    /// those of the accepted state's own initial assignments (at `t0`, as at the start), and the acceptance
    /// (residual, smallest state, stability) is that of the accepted state with them, as PhosKinTime checks it.
    /// Targets: constants and discrete variables. Without such initial assignments: `rest_state`.
    pub(crate) fn rest_state_settled<const W: usize>(
        &self,
        w: &mut Work<W>,
        t_hold: f64,
        tol: f64,
        t0: f64,
    ) -> SteadyInfo<W> {
        if self.rest_ia_tape.is_empty() {
            return self.rest_state(w, t_hold, tol);
        }
        let debug = std::env::var_os("PKTCORE_DEBUG_STEADY").is_some();
        let ns = self.n_states();
        let mut kept = w.r.clone();
        let mut frozen = [false; W];
        // per lane, once frozen: the reason it was not settled (a round's residual, or no settling), None: settled
        let mut failed: Vec<Option<String>> = vec![None; W];
        let mut iters = 0;
        for k in 0..REST_ITERATIONS {
            let y_prev = w.y.clone();
            if k > 0 {
                let t_save = w.r[0];
                w.r[0] = [t0; W];
                lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
                lanes::run::<W>(&self.const_tape, &mut w.r);
                w.r[0] = t_save;
                self.refresh(w);
            }
            let info = self.rest_state(w, t_hold, tol);
            iters += info.iterations;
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
                let converged = info.max_abs_rate[q] <= tol;
                let last = k + 1 == REST_ITERATIONS;
                if converged && !(fine && delta <= tol) && !last {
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
    fn factor_shifted<const W: usize>(&self, w: &mut Work<W>, bi: usize, h: &[f64; W]) -> [bool; W] {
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

    fn solve_shifted<const W: usize>(&self, w: &mut Work<W>, bi: usize) {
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

    /// One step of the rest search on a block with conservation laws (`W`, the orthonormal basis of the complement
    /// of the stoichiometry's range): the bordered system `[A sW; sW^T 0] [dy; mu] = [f; 0]`, `A = I/h - J`, whose
    /// `dy` lies in the range (W^T dy = 0) and solves `Z^T A dy = Z^T f` on it: the step of the conservation-reduced
    /// block. `I/h - J` alone is singular along W as h grows (W^T J = 0): its solve amplifies the rounding of f along
    /// W by h and, through the factorization's own rounding, spoils the step in the range as well (a projection of
    /// that step afterwards stalls). `s = max(1/h, max |J|)` scales the border to the matrix. `f` in `w.rhs[..n]`,
    /// the step returned there; false: the lane's matrix could not be factored.
    fn bordered_step<const W: usize>(&self, w: &mut Work<W>, bi: usize, h: &[f64; W], b: &mut Border<W>) -> [bool; W] {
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
                let ok = lanes::factor::<W>(nb, a, &mut b.piv);
                for i in 0..n {
                    b.rhs[i] = w.rhs[i];
                }
                for k in 0..m {
                    b.rhs[n + k] = [0.0; W];
                }
                lanes::lu_solve::<W>(nb, &b.dense, &b.piv, &mut b.rhs);
                for i in 0..n {
                    w.rhs[i] = b.rhs[i];
                }
                ok
            }
            Some(sp) => {
                use faer::linalg::solvers::Solve;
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
                    let Ok(lu) = faer::sparse::linalg::solvers::Lu::try_new_with_symbolic(sp.symbolic.clone(), mat)
                    else {
                        ok[q] = false;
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
                ok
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
        balance(nr, &mut red);
        let mat = faer::Mat::<f64>::from_fn(nr, nr, |a, b| red[a * nr + b]);
        let ev = mat.eigenvalues().ok()?;
        Some(ev.iter().map(|c| c.re).fold(f64::NEG_INFINITY, f64::max))
    }
}

/// The rest search on a block with conservation laws (`range_rank < n`): the scratch of its bordered solve
/// (`Compiled::bordered_step`) and the conserved totals `W^T y` of the guess, per lane.
struct Border<const W: usize> {
    /// conservation laws (n - r)
    m: usize,
    /// dense blocks: the bordered matrix (row-major, (n + m)^2), its pivots and right-hand side
    dense: Vec<[f64; W]>,
    piv: Vec<[f64; W]>,
    rhs: Vec<[f64; W]>,
    /// sparse blocks: one lane's matrix values and right-hand side
    vals: Vec<f64>,
    col: Vec<f64>,
    /// W^T y of the guess
    totals: Vec<[f64; W]>,
}

impl<const W: usize> Border<W> {
    fn new(c: &Compiled, bi: usize, w: &Work<W>) -> Border<W> {
        let blk = &c.blocks[bi];
        let n = blk.states.len();
        let m = n - blk.range_rank;
        let nb = n + m;
        let (dense, piv, rhs, vals, col) = match &blk.bordered {
            None => (vec![[0.0; W]; nb * nb], vec![[0.0; W]; nb], vec![[0.0; W]; nb], vec![], vec![]),
            Some(sp) => (vec![], vec![], vec![], vec![0.0; sp.pattern.row_idx().len()], vec![0.0; nb]),
        };
        let z = &blk.null_basis;
        let totals = (0..m)
            .map(|k| {
                let mut t = [0.0f64; W];
                for i in 0..n {
                    let y = w.r[blk.sreg[i] as usize];
                    for q in 0..W {
                        t[q] += z[k * n + i] * y[q];
                    }
                }
                t
            })
            .collect();
        Border { m, dense, piv, rhs, vals, col, totals }
    }

    /// max_k |W_k^T y - totals_k| per lane, at the block's states in the registers
    fn drift(&self, c: &Compiled, bi: usize, w: &Work<W>) -> [f64; W] {
        let blk = &c.blocks[bi];
        let n = blk.states.len();
        let mut out = [0.0f64; W];
        for k in 0..self.m {
            for q in 0..W {
                let t: f64 = (0..n).map(|i| blk.null_basis[k * n + i] * w.r[blk.sreg[i] as usize][q]).sum();
                out[q] = out[q].max((t - self.totals[k][q]).abs());
            }
        }
        out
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
