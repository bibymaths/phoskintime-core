//! Per-lane step control (owner decision 2026-12-27, ACCEPTANCE.md, G5 batch composition). A batch of independent
//! sets (W > 1, no step recording) is integrated with every lane on its own: its own time, step size, error test and
//! step-size history, its own stops (the common output, breakpoint and change times, and its own event times), its
//! own Newton convergence and its own factors (made, kept and aged per lane). The lanes still run their tapes,
//! factorisations and solves together (SIMD). A lane that is not stepping (waiting at a common stop, or failed), or
//! whose Newton iteration of a block has converged while others iterate, takes part in that arithmetic, but its
//! results are not kept: a converged lane's block registers are restored to their values at its convergence, a
//! waiting lane's whole register file to its values on arrival, and its factors are kept (a partial factorisation
//! restores the lanes it does not refactor). So every lane is the same bits as its set run alone (one lane, the
//! shared-control code: for one lane the two are the same): `tests/lane_independence.rs`.
//!
//! One-step methods only: Runge-Kutta and Rosenbrock (`try_step_ros_l`: the shared step's operations per lane, the
//! factors kept per lane where exact). Outputs that are not stops ([`OutputMode::Step`], [`OutputMode::Dense`])
//! come from each lane's own side steps or interpolant, computed on a one-lane work from that lane's step (its start,
//! stages and end), while the lanes keep stepping together (SOLVER_GAPS G-04). The multistep methods and the legacy
//! SDIRK4 path run each lane of such a batch alone ([`Compiled::simulate_lanes`]), as do
//! models with state events or `delay()` (the event path, every lane alone whatever the step control): the same
//! per-lane contract without the lanes' shared arithmetic (SOLVER_GAPS G-04). The general block path serves every block (the dense paths of 1 and 2
//! states do the same operations in the same order: the same bits).

use super::*;
use crate::rk::{newton_tol, Tableau, MAX_PRED};

/// Per block and lane: the factors exist, the `g` they were made at, the steps since (the shared code's
/// `Work::have`, `g_fact` and `age`); scratch of partial factorisations and of converged lanes.
pub(crate) struct Cache<const W: usize> {
    have: Vec<[bool; W]>,
    g: Vec<[f64; W]>,
    age: Vec<[usize; W]>,
    keep_lu: Vec<[f64; W]>,
    keep_piv: Vec<[f64; W]>,
    /// per block: the registers its value tape writes, but its private temporaries (written before they are read,
    /// read by no other tape: `Tape::private`), restored for a lane converged before the others
    writes: Vec<Vec<u32>>,
    saved: Vec<[f64; W]>,
}

impl<const W: usize> Cache<W> {
    fn new(c: &Compiled) -> Self {
        let nb = c.blocks.len();
        let writes: Vec<Vec<u32>> = c
            .blocks
            .iter()
            .map(|b| {
                let private = b.inner_val.private();
                let mut v: Vec<u32> = b.inner_val.ins().iter().map(|i| i.d).collect();
                v.sort_unstable();
                v.dedup();
                v.retain(|r| private.binary_search(r).is_err());
                v
            })
            .collect();
        let most = writes.iter().map(|v| v.len()).max().unwrap_or(0);
        Cache {
            have: vec![[false; W]; nb],
            g: vec![[0.0; W]; nb],
            age: vec![[0; W]; nb],
            keep_lu: vec![],
            keep_piv: vec![],
            writes,
            saved: vec![[0.0; W]; most],
        }
    }

    fn drop_lane(&mut self, q: usize) {
        for h in &mut self.have {
            h[q] = false;
        }
    }

    fn drop_all(&mut self) {
        self.have.fill([false; W]);
    }
}

/// A lane's failure as its set alone reports it: the `SolveFailed` reason and time.
pub(crate) type LaneFail = Option<(String, f64)>;

/// `lane_errors`' text of a failure (the text `SolveFailed` gives).
pub(crate) fn lane_text(reason: &str, time: f64) -> String {
    format!("solve failed at t = {time}: {reason}")
}

fn any<const W: usize>(m: &[bool; W]) -> bool {
    m.iter().any(|&b| b)
}

impl Compiled {
    /// Whether a run of W lanes takes per-lane step control: more than one lane, and no step recording.
    pub(crate) fn per_lane<const W: usize>(o: &SimOptions) -> bool {
        W > 1 && o.step_control == super::StepControl::PerLane && !o.record_steps && o.record_states == 0 && !o.record_stages
    }

    /// A batch of independent sets with per-lane step control (see the module documentation): a failed lane is
    /// reported in `lane_errors` (its values NaN) with the error its set gives alone; Err only for an invalid input,
    /// or when every lane fails.
    pub(crate) fn simulate_lanes<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        // the multistep methods and the legacy SDIRK4 path: each lane run alone (the per-lane contract)
        let (mut r, raw) = if o.method.tableau().is_none() || o.legacy_sdirk4 {
            self.simulate_each::<W>(consts, changes, times, selections, o)?
        } else {
            self.simulate_batch_mode::<W>(consts, changes, times, selections, o, true)?
        };
        if raw.iter().all(|e| e.is_some()) {
            // every lane failed: the first lane's error, as its set alone gives it
            let (reason, time) = raw[0].clone().unwrap_or_default();
            return Err(CoreError::SolveFailed { lane: Some(0), reason, time });
        }
        for (q, e) in r.lane_errors.iter().enumerate() {
            if e.is_some() {
                for row in r.values.iter_mut() {
                    for v in row.iter_mut() {
                        v[q] = f64::NAN;
                    }
                }
            }
        }
        Ok(r)
    }

    /// Each lane run alone (one lane), the results gathered: the multistep methods and the legacy SDIRK4 path.
    pub(crate) fn simulate_each<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<(SimResult<W>, Vec<LaneFail>), CoreError> {
        let mut raw: Vec<LaneFail> = vec![None; W];
        let c: Vec<[f64; W]> = match consts {
            Some(c) => c.to_vec(),
            None => self.const_default.iter().map(|&v| [v; W]).collect(),
        };
        let mut out = SimResult::<W> {
            times: times.to_vec(),
            values: vec![vec![[f64::NAN; W]; selections.len()]; times.len()],
            steps: 0,
            rejected: 0,
            newton_failures: 0,
            jac_evals: 0,
            newton_iters: 0,
            factor_secs: 0.0,
            lane_errors: vec![None; W],
            steady: None,
            step_log: vec![],
            jumps: vec![],
            step_y: vec![],
            step_stages: vec![],
            ms: None,
            record_truncated: false,
            start_y: vec![],
        };
        let mut steady: Vec<Option<crate::steady::SteadyInfo<1>>> = (0..W).map(|_| None).collect();
        for q in 0..W {
            let c1: Vec<[f64; 1]> = c.iter().map(|v| [v[q]]).collect();
            let ch1: Vec<(f64, Vec<(usize, [f64; 1])>)> =
                changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v[q]])).collect())).collect();
            match self.simulate_changes::<1>(Some(&c1), &ch1, times, selections, o) {
                Ok(r) => {
                    for (row, src) in out.values.iter_mut().zip(&r.values) {
                        for (v, s) in row.iter_mut().zip(src) {
                            v[q] = s[0];
                        }
                    }
                    out.steps = out.steps.max(r.steps);
                    out.rejected = out.rejected.max(r.rejected);
                    out.newton_failures = out.newton_failures.max(r.newton_failures);
                    out.jac_evals += r.jac_evals;
                    out.newton_iters += r.newton_iters;
                    out.factor_secs += r.factor_secs;
                    steady[q] = r.steady;
                }
                Err(CoreError::SolveFailed { reason, time, .. }) => {
                    out.lane_errors[q] = Some(lane_text(&reason, time));
                    raw[q] = Some((reason, time));
                }
                Err(e) => return Err(e),
            }
        }
        if steady.iter().any(|s| s.is_some()) {
            let n = self.n_states();
            let mut s = crate::steady::SteadyInfo::<W> {
                accepted: [false; W],
                max_abs_rate: [f64::NAN; W],
                rate_ok: [false; W],
                rounding_floor: [false; W],
                rate_bound: vec![[f64::NAN; W]; n],
                min_state: [f64::NAN; W],
                max_real_eigenvalue: [f64::NAN; W],
                stability_checked: true,
                iterations: 0,
                reason: vec![None; W],
            };
            for (q, info) in steady.iter().enumerate() {
                let Some(i) = info else { continue };
                s.accepted[q] = i.accepted[0];
                s.max_abs_rate[q] = i.max_abs_rate[0];
                s.rate_ok[q] = i.rate_ok[0];
                s.rounding_floor[q] = i.rounding_floor[0];
                for (b, ib) in s.rate_bound.iter_mut().zip(&i.rate_bound) {
                    b[q] = ib[0];
                }
                s.min_state[q] = i.min_state[0];
                s.max_real_eigenvalue[q] = i.max_real_eigenvalue[0];
                s.stability_checked &= i.stability_checked;
                s.iterations = s.iterations.max(i.iterations);
                s.reason[q] = i.reason[0].clone();
            }
            out.steady = Some(s);
        }
        Ok((out, raw))
    }

    /// Evaluate block `bi`'s Jacobian at the current registers and factor `I - g J` for the lanes of `mask`; the
    /// other lanes keep their factors. Returns the lanes of `mask` whose factorisation failed.
    fn factor_l<const W: usize>(&self, w: &mut Work<W>, c: &mut Cache<W>, bi: usize, g: &[f64; W], mask: [bool; W]) -> [bool; W] {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        lanes::run::<W>(&blk.inner_jac, &mut w.r);
        w.jac_evals += 1;
        for q in 0..W {
            if mask[q] {
                c.have[bi][q] = true;
                c.g[bi][q] = g[q];
                c.age[bi][q] = 0;
            }
        }
        let bad = match &blk.sparse {
            None => {
                let all = mask.iter().all(|&m| m);
                if !all {
                    c.keep_lu.clear();
                    c.keep_lu.extend_from_slice(&w.lu[bi]);
                    c.keep_piv.clear();
                    c.keep_piv.extend_from_slice(&w.piv[bi]);
                }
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
                        x[q] -= g[q] * jv[q];
                    }
                }
                let ok = lanes::factor::<W>(n, m, &mut w.piv[bi]);
                if !all {
                    for (x, k) in w.lu[bi].iter_mut().zip(&c.keep_lu) {
                        for q in 0..W {
                            if !mask[q] {
                                x[q] = k[q];
                            }
                        }
                    }
                    for (x, k) in w.piv[bi].iter_mut().zip(&c.keep_piv) {
                        for q in 0..W {
                            if !mask[q] {
                                x[q] = k[q];
                            }
                        }
                    }
                }
                std::array::from_fn(|q| mask[q] && !ok[q])
            }
            Some(sp) => {
                let nnz = sp.pattern.row_idx().len();
                let mut bad = [false; W];
                if let Some(ss) = &sp.simplicial {
                    w.lvals.clear();
                    w.lvals.resize(nnz, [0.0; W]);
                    for &d in &sp.diag_slot {
                        w.lvals[d] = [1.0; W];
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        let jv = w.r[blk.jreg[e] as usize];
                        let v = &mut w.lvals[slot];
                        for q in 0..W {
                            v[q] -= g[q] * jv[q];
                        }
                    }
                    bad = w.spf[bi].factor(ss, sp.pattern.as_ref(), &w.lvals, mask, &mut w.spmem);
                }
                for q in (0..W).filter(|&q| mask[q] && sp.simplicial.is_none()) {
                    let vals = &mut w.vals[..nnz];
                    vals.fill(0.0);
                    for &d in &sp.diag_slot {
                        vals[d] = 1.0;
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        vals[slot] -= g[q] * w.r[blk.jreg[e] as usize][q];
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
                bad
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            w.factor_secs += t0.elapsed().as_secs_f64();
        }
        bad
    }

    /// [`Compiled::solve_block`] for the lanes that have factors (a sparse lane without one is skipped).
    fn solve_block_l<const W: usize>(&self, w: &mut Work<W>, bi: usize) {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        match &blk.sparse {
            None => lanes::lu_solve::<W>(n, &w.lu[bi], &w.piv[bi], &mut w.rhs[..n]),
            Some(sp) => {
                use faer::linalg::solvers::Solve;
                if let Some(ss) = &sp.simplicial {
                    // a lane without factors (failed or never made) is skipped, as without them below
                    w.spf[bi].solve(ss, &mut w.rhs[..n]);
                    return;
                }
                for q in 0..W {
                    let Some(lu) = w.splu[bi][q].as_ref() else { continue };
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

    /// Newton on block `bi` of an implicit stage, per lane (the shared code's `stage_block`, the same operations
    /// for each lane). `live`: the lanes in the step; a lane whose Newton iteration fails here leaves it.
    #[allow(clippy::too_many_arguments)]
    fn stage_block_l<const W: usize>(
        &self,
        w: &mut Work<W>,
        c: &mut Cache<W>,
        bi: usize,
        g: &[f64; W],
        ntol: f64,
        o: &SimOptions,
        live: &mut [bool; W],
    ) {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        let (states, sreg, freg) = (&blk.states[..n], &blk.sreg[..n], &blk.freg[..n]);
        for q in 0..W {
            if live[q] && c.have[bi][q] && c.g[bi][q] != g[q] && (g[q] / c.g[bi][q] - 1.0).abs() > 0.3 {
                c.have[bi][q] = false;
            }
        }
        {
            let Work { r, yp, yb, .. } = &mut *w;
            for ((&st, &reg), yk) in states.iter().zip(sreg).zip(&mut yb[..n]) {
                let y0 = yp[st];
                *yk = y0;
                r[reg as usize] = y0;
            }
        }
        let mut fresh = [false; W];
        let need: [bool; W] = std::array::from_fn(|q| live[q] && !c.have[bi][q]);
        if any(&need) {
            let bad = self.factor_l(w, c, bi, g, need);
            for q in 0..W {
                if bad[q] {
                    live[q] = false;
                } else if need[q] {
                    fresh[q] = true;
                }
            }
        }
        let mut run = *live;
        // converged with its registers saved (another lane iterated after it), to be restored before `post`
        let mut conv = [false; W];
        let mut iter = [0usize; W];
        let mut prev = [f64::INFINITY; W];
        let nw = c.writes[bi].len();
        while any(&run) {
            w.newton_iters += 1;
            lanes::run::<W>(&blk.inner_val, &mut w.r);
            {
                let Work { r, rr, yb, rhs, .. } = &mut *w;
                for (((&fr, &st), y), out) in freg.iter().zip(states).zip(&yb[..n]).zip(&mut rhs[..n]) {
                    let f = r[fr as usize];
                    let rv = rr[st];
                    let mut res = [0.0; W];
                    for q in 0..W {
                        res[q] = -(y[q] - rv[q] - g[q] * f[q]);
                    }
                    *out = res;
                }
            }
            self.solve_block_l(w, bi);
            let mut bad = [false; W];
            let mut norm = [0.0f64; W];
            {
                let Work { r, yb, rhs, .. } = &mut *w;
                // every lane computed, a lane not iterating keeps its values (its norm and flags are not read)
                for ((y, d), &reg) in yb[..n].iter_mut().zip(&rhs[..n]).zip(sreg) {
                    for q in 0..W {
                        let ynew = y[q] + d[q];
                        let sc = o.atol + o.rtol * ynew.abs();
                        norm[q] += (d[q] / sc) * (d[q] / sc);
                        bad[q] |= !ynew.is_finite();
                        y[q] = if run[q] { ynew } else { y[q] };
                    }
                    r[reg as usize] = *y;
                }
            }
            let mut refac = [false; W];
            let mut newly = [false; W];
            for q in 0..W {
                if !run[q] {
                    continue;
                }
                let worst = (norm[q] / n as f64).sqrt();
                let exact = blk.linear && blk.jac_const && c.g[bi][q] == g[q];
                let mut done = false;
                if bad[q] {
                    if fresh[q] {
                        run[q] = false;
                        live[q] = false;
                        continue;
                    }
                } else if exact || worst <= ntol {
                    done = true;
                } else if iter[q] >= 1 && prev[q].is_finite() && worst < prev[q] {
                    let theta = worst / prev[q];
                    if theta < 0.9 && theta / (1.0 - theta) * worst <= ntol {
                        done = true;
                    }
                }
                if done {
                    run[q] = false;
                    newly[q] = true;
                    continue;
                }
                iter[q] += 1;
                let slow = bad[q] || iter[q] >= o.newton_max || (iter[q] >= 2 && worst > 0.9 * prev[q]) || !worst.is_finite();
                prev[q] = worst;
                if slow {
                    if fresh[q] {
                        run[q] = false;
                        live[q] = false;
                        continue;
                    }
                    if bad[q] {
                        for (k, &st) in states.iter().enumerate() {
                            w.yb[k][q] = w.rr[st][q];
                            w.r[sreg[k] as usize][q] = w.rr[st][q];
                        }
                    }
                    refac[q] = true;
                }
            }
            // a lane converged now keeps its registers as they are if no lane evaluates the block's tapes again
            if any(&newly) && any(&run) {
                for (s, &reg) in c.saved[..nw].iter_mut().zip(&c.writes[bi]) {
                    let v = w.r[reg as usize];
                    for q in 0..W {
                        if newly[q] {
                            s[q] = v[q];
                        }
                    }
                }
                for q in 0..W {
                    conv[q] |= newly[q];
                }
            }
            if any(&refac) {
                let badf = self.factor_l(w, c, bi, g, refac);
                for q in 0..W {
                    if !refac[q] {
                        continue;
                    }
                    if badf[q] {
                        run[q] = false;
                        live[q] = false;
                    } else {
                        fresh[q] = true;
                        iter[q] = 0;
                        prev[q] = f64::INFINITY;
                    }
                }
            }
        }
        // each lane converged before the others: its block registers as at its convergence
        if any(&conv) {
            for (s, &reg) in c.saved[..nw].iter().zip(&c.writes[bi]) {
                let v = &mut w.r[reg as usize];
                for q in 0..W {
                    if conv[q] {
                        v[q] = s[q];
                    }
                }
            }
        }
        lanes::run::<W>(&blk.post, &mut w.r);
    }

    /// The right-hand side at per-lane times (the shared code's `rhs_at`).
    fn rhs_at_l<const W: usize>(&self, w: &mut Work<W>, t: &[f64; W], y_is_stage: bool, stage: usize) {
        w.r[0] = *t;
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = if y_is_stage { w.rr[i] } else { w.y[i] };
        }
        lanes::run::<W>(&self.time_tape, &mut w.r);
        let ns = self.n_states();
        for blk in &self.blocks {
            lanes::run::<W>(&blk.inner_val, &mut w.r);
            for (k, &s) in blk.states.iter().enumerate() {
                w.k[stage * ns + s] = w.r[blk.freg[k] as usize];
            }
            lanes::run::<W>(&blk.post, &mut w.r);
        }
    }

    /// Implicit stage `s` per lane (the shared code's `implicit_stage`); `w.rr` holds its start.
    #[allow(clippy::too_many_arguments)]
    fn implicit_stage_l<const W: usize>(
        &self,
        w: &mut Work<W>,
        c: &mut Cache<W>,
        ts: &[f64; W],
        g: &[f64; W],
        s: usize,
        tab: &Tableau,
        o: &SimOptions,
        live: &mut [bool; W],
    ) {
        let ns = self.n_states();
        w.r[0] = *ts;
        lanes::run::<W>(&self.time_tape, &mut w.r);
        // the predictor's terms: (earlier stage, p_l), the factor g p_l per lane (the shared code's `g * pl`)
        let mut pc = [(0usize, 0.0f64); MAX_PRED];
        let mut npc = 0;
        let mut plain = false;
        if s > 0 {
            if tab.pred.is_empty() {
                pc[0] = (s - 1, 1.0);
                npc = 1;
                plain = true;
            } else {
                for (l, &pl) in tab.pred[s].iter().enumerate() {
                    if pl != 0.0 {
                        pc[npc] = (l, pl);
                        npc += 1;
                    }
                }
            }
        }
        {
            let (yp, kst) = (&mut w.yp[..ns], &w.k);
            yp.copy_from_slice(&w.rr[..ns]);
            for &(l, pl) in &pc[..npc] {
                let gp: [f64; W] = std::array::from_fn(|q| if plain { g[q] } else { g[q] * pl });
                for (x, kp) in yp.iter_mut().zip(&kst[l * ns..][..ns]) {
                    for q in 0..W {
                        x[q] += gp[q] * kp[q];
                    }
                }
            }
        }
        let ntol = newton_tol(o);
        for bi in 0..self.blocks.len() {
            if !any(live) {
                return;
            }
            self.stage_block_l(w, c, bi, g, ntol, o, live);
        }
        let ig: [f64; W] = std::array::from_fn(|q| 1.0 / g[q]);
        let (r, rr) = (&w.r, &w.rr[..ns]);
        for ((kk, &reg), rv) in w.k[s * ns..][..ns].iter_mut().zip(&self.state_regs[..ns]).zip(rr) {
            let yv = r[reg as usize];
            *kk = std::array::from_fn(|q| (yv[q] - rv[q]) * ig[q]);
        }
    }

    /// One Runge-Kutta step per lane from `t[q]` of size `h[q]` for the lanes of `live` (the shared code's
    /// `try_step_rk`): the scaled error per lane, and the lanes whose Newton iteration failed.
    #[allow(clippy::too_many_arguments)]
    fn try_step_l<const W: usize>(
        &self,
        w: &mut Work<W>,
        c: &mut Cache<W>,
        t: &[f64; W],
        h: &[f64; W],
        live0: [bool; W],
        o: &SimOptions,
        tab: &Tableau,
    ) -> ([f64; W], [bool; W]) {
        let ns = self.n_states();
        let n_k = tab.s + usize::from(tab.err.len() > tab.s);
        if w.k.len() < n_k * ns {
            w.k.resize(n_k * ns, [0.0; W]);
        }
        let gamma = tab.diag.iter().copied().fold(0.0f64, f64::max);
        if gamma > 0.0 {
            for bi in 0..self.blocks.len() {
                let blk = &self.blocks[bi];
                for q in 0..W {
                    if !live0[q] || !c.have[bi][q] {
                        continue;
                    }
                    let g = h[q] * gamma;
                    let exact_kept = blk.linear && blk.jac_const && g == c.g[bi][q];
                    if !exact_kept && ((g / c.g[bi][q] - 1.0).abs() > 0.3 || c.age[bi][q] >= 20) {
                        c.have[bi][q] = false;
                    }
                    c.age[bi][q] += 1;
                }
            }
        }
        let mut live = live0;
        for s in 0..tab.s {
            let ts: [f64; W] = std::array::from_fn(|q| self.switch_cap(&w.r, t[q], t[q] + tab.c[s] * h[q], q));
            {
                let (rr, k) = (&mut w.rr[..ns], &w.k);
                rr.copy_from_slice(&w.y[..ns]);
                for (l, &al) in tab.a[s][..s].iter().enumerate() {
                    if al == 0.0 {
                        continue;
                    }
                    let a: [f64; W] = std::array::from_fn(|q| h[q] * al);
                    for (x, kl) in rr.iter_mut().zip(&k[l * ns..][..ns]) {
                        for q in 0..W {
                            x[q] += a[q] * kl[q];
                        }
                    }
                }
            }
            if tab.diag[s] == 0.0 {
                self.rhs_at_l(w, &ts, true, s);
                continue;
            }
            let g: [f64; W] = std::array::from_fn(|q| h[q] * tab.diag[s]);
            self.implicit_stage_l(w, c, &ts, &g, s, tab, o, &mut live);
            if !any(&live) {
                break;
            }
        }
        let failed: [bool; W] = std::array::from_fn(|q| live0[q] && !live[q]);
        let mut err = [0.0f64; W];
        if !any(&live) {
            return (err, failed);
        }
        let th: [f64; W] = std::array::from_fn(|q| t[q] + h[q]);
        if !tab.stiffly_accurate {
            {
                let (rr, k) = (&mut w.rr[..ns], &w.k);
                rr.copy_from_slice(&w.y[..ns]);
                for (l, &bl) in tab.b.iter().enumerate() {
                    if bl == 0.0 {
                        continue;
                    }
                    let a: [f64; W] = std::array::from_fn(|q| h[q] * bl);
                    for (x, kl) in rr.iter_mut().zip(&k[l * ns..][..ns]) {
                        for q in 0..W {
                            x[q] += a[q] * kl[q];
                        }
                    }
                }
            }
            if tab.err.len() > tab.s {
                self.rhs_at_l(w, &th, true, tab.s);
            } else {
                w.r[0] = th;
                for (i, &reg) in self.state_regs.iter().enumerate() {
                    w.r[reg as usize] = w.rr[i];
                }
                lanes::run::<W>(&self.all_tape, &mut w.r);
            }
        }
        if tab.err.is_empty() || ns == 0 {
            return (err, failed);
        }
        let mut e2 = [0.0f64; W];
        let mut e3 = [0.0f64; W];
        let (e, f3) = w.ee[..2 * ns].split_at_mut(ns);
        for (sum, coef) in [(&mut *e, &tab.err), (&mut *f3, &tab.err3)] {
            sum.fill([0.0; W]);
            for (l, &el) in coef.iter().enumerate() {
                if el == 0.0 {
                    continue;
                }
                for (x, kl) in sum.iter_mut().zip(&w.k[l * ns..][..ns]) {
                    for q in 0..W {
                        x[q] += el * kl[q];
                    }
                }
            }
        }
        for i in 0..ns {
            let yn = w.r[self.state_regs[i] as usize];
            for q in 0..W {
                let sc = o.atol + o.rtol * w.y[i][q].abs().max(yn[q].abs());
                let x = e[i][q] * h[q] / sc;
                e2[q] += x * x;
                let x3 = f3[i][q] * h[q] / sc;
                e3[q] += x3 * x3;
            }
        }
        for q in 0..W {
            err[q] = if tab.err3.is_empty() {
                (e2[q] / ns as f64).sqrt()
            } else if e2[q] == 0.0 && e3[q] == 0.0 {
                0.0
            } else {
                e2[q] / ((e2[q] + 0.01 * e3[q]) * ns as f64).sqrt()
            };
            if !err[q].is_finite() {
                err[q] = f64::INFINITY;
            }
        }
        (err, failed)
    }

    /// One Rosenbrock step per lane from `t[q]` of size `h[q]` for the lanes of `live0` (the shared code's
    /// `try_step_ros`, the same operations per lane): the scaled error per lane, and the lanes whose factorisation
    /// failed or whose values went non-finite (as the shared code's Err lanes).
    #[allow(clippy::too_many_arguments)]
    fn try_step_ros_l<const W: usize>(
        &self,
        w: &mut Work<W>,
        c: &mut Cache<W>,
        t: &[f64; W],
        h: &[f64; W],
        live0: [bool; W],
        o: &SimOptions,
        rt: &crate::integrate::rodas_coeffs::RodasTab,
    ) -> ([f64; W], [bool; W]) {
        let ns = self.n_states();
        let s = rt.c.len();
        if w.k.len() < (s + 4) * ns {
            w.k.resize((s + 4) * ns, [0.0; W]);
        }
        if w.rr.len() < ns {
            w.rr.resize(ns, [0.0; W]);
        }
        let (fsl, ftl) = (s, s + 1);
        let g: [f64; W] = std::array::from_fn(|q| h[q] * rt.gamma);
        // the switch cap of each lane's step (the shared code's `w.cap`): a stage's time is min(its time, cap)
        let cap: [f64; W] = if self.switch_regs.is_empty() {
            [f64::INFINITY; W]
        } else {
            std::array::from_fn(|q| self.switch_cap(&w.r, t[q], f64::INFINITY, q))
        };
        let at = |x: [f64; W]| -> [f64; W] { std::array::from_fn(|q| x[q].min(cap[q])) };
        let mut failed = [false; W];
        if self.time_in_rates {
            let dt: [f64; W] = std::array::from_fn(|q| (libm::cbrt(f64::EPSILON) * t[q].abs().max(h[q].abs()).max(1.0)).min(0.5 * h[q]));
            self.rhs_at_l(w, &at(std::array::from_fn(|q| t[q] + dt[q])), false, s + 2);
            self.rhs_at_l(w, &at(std::array::from_fn(|q| t[q] + 2.0 * dt[q])), false, s + 3);
            self.rhs_at_l(w, &at(*t), false, fsl);
            for i in 0..ns {
                let (f0, f1, f2) = (w.k[fsl * ns + i], w.k[(s + 2) * ns + i], w.k[(s + 3) * ns + i]);
                w.k[ftl * ns + i] = std::array::from_fn(|q| (-3.0 * f0[q] + 4.0 * f1[q] - f2[q]) * (1.0 / (2.0 * dt[q])));
            }
        } else {
            self.rhs_at_l(w, &at(*t), false, fsl);
            for i in 0..ns {
                w.k[ftl * ns + i] = [0.0; W];
            }
        }
        // factors of I - g J_bb at (t, y), kept per lane only where exact
        for bi in 0..self.blocks.len() {
            let blk = &self.blocks[bi];
            let mask: [bool; W] = std::array::from_fn(|q| {
                live0[q] && !failed[q] && !(c.have[bi][q] && blk.linear && blk.jac_const && c.g[bi][q] == g[q])
            });
            if any(&mask) {
                let bad = self.factor_l(w, c, bi, &g, mask);
                for q in 0..W {
                    if bad[q] {
                        failed[q] = true;
                        c.have[bi][q] = false;
                    }
                }
            }
        }
        let mut snap = std::mem::take(&mut w.rsnap);
        snap.clear();
        snap.extend_from_slice(&w.r);
        let ih: [f64; W] = std::array::from_fn(|q| 1.0 / h[q]);
        for st in 0..s {
            if st > 0 {
                {
                    let (rr, k) = (&mut w.rr[..ns], &w.k);
                    rr.copy_from_slice(&w.y[..ns]);
                    for (j, &a) in rt.a[st].iter().enumerate() {
                        if a == 0.0 {
                            continue;
                        }
                        for (x, kj) in rr.iter_mut().zip(&k[j * ns..][..ns]) {
                            for q in 0..W {
                                x[q] += a * kj[q];
                            }
                        }
                    }
                }
                self.rhs_at_l(w, &at(std::array::from_fn(|q| t[q] + rt.c[st] * h[q])), true, fsl);
            }
            std::mem::swap(&mut w.r, &mut snap);
            for &a in &self.tan_regs {
                w.r[a as usize] = [0.0; W];
            }
            lanes::run::<W>(&self.time_jvp, &mut w.r);
            let hd: [f64; W] = std::array::from_fn(|q| h[q] * rt.d[st]);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<W>(&blk.val_jvp, &mut w.r);
                let n = blk.states.len();
                for k in 0..n {
                    let i = blk.states[k];
                    let jv = w.r[self.tan[blk.freg[k] as usize] as usize];
                    let (f, ft) = (w.k[fsl * ns + i], w.k[ftl * ns + i]);
                    let mut v: [f64; W] = std::array::from_fn(|q| f[q] + hd[q] * ft[q] + jv[q]);
                    for (j, &cij) in rt.c_mat[st].iter().enumerate() {
                        if cij == 0.0 {
                            continue;
                        }
                        let kj = w.k[j * ns + i];
                        for q in 0..W {
                            v[q] += cij * ih[q] * kj[q];
                        }
                    }
                    w.rhs[k] = std::array::from_fn(|q| g[q] * v[q]);
                }
                self.solve_block_l(w, bi);
                for k in 0..n {
                    let i = blk.states[k];
                    let x = w.rhs[k];
                    for q in 0..W {
                        if live0[q] && !x[q].is_finite() {
                            failed[q] = true;
                        }
                    }
                    w.k[st * ns + i] = x;
                    w.r[self.tan[blk.sreg[k] as usize] as usize] = x;
                }
                lanes::run::<W>(&blk.post_jvp, &mut w.r);
            }
            std::mem::swap(&mut w.r, &mut snap);
        }
        w.rsnap = snap;
        {
            let (rr, k) = (&mut w.rr[..ns], &w.k);
            rr.copy_from_slice(&w.y[..ns]);
            for (j, &a) in rt.a[s].iter().enumerate() {
                if a == 0.0 {
                    continue;
                }
                for (x, kj) in rr.iter_mut().zip(&k[j * ns..][..ns]) {
                    for q in 0..W {
                        x[q] += a * kj[q];
                    }
                }
            }
        }
        w.r[0] = std::array::from_fn(|q| t[q] + h[q]);
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.r[reg as usize] = w.rr[i];
        }
        self.set_delays(w);
        lanes::run::<W>(&self.all_tape, &mut w.r);
        let mut e2 = [0.0f64; W];
        for i in 0..ns {
            let yn = w.rr[i];
            let ks = w.k[(s - 1) * ns + i];
            for q in 0..W {
                let sc = o.atol + o.rtol * w.y[i][q].abs().max(yn[q].abs());
                let x = ks[q] / sc;
                e2[q] += x * x;
                if live0[q] && !yn[q].is_finite() {
                    failed[q] = true;
                }
            }
        }
        let mut err = [0.0f64; W];
        if ns > 0 {
            for q in 0..W {
                err[q] = (e2[q] / ns as f64).sqrt();
                if !err[q].is_finite() {
                    err[q] = f64::INFINITY;
                }
            }
        }
        (err, failed)
    }

    /// Events at a stop for the lanes of `mask` (the shared code's `at_stop` without changes): fires those due,
    /// drops their factors and takes their states from the registers; a lane of `mask` for which none fires keeps
    /// its registers as they were (the refresh after another lane's event re-evaluated them).
    #[allow(clippy::too_many_arguments)]
    fn events_l<const W: usize>(
        &self,
        w: &mut Work<W>,
        c: &mut Cache<W>,
        t: f64,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        mask: [bool; W],
        keep: &mut [[f64; W]],
    ) {
        if self.events.is_empty() {
            return;
        }
        for (k, v) in keep.iter_mut().zip(&w.r) {
            *k = *v;
        }
        let f = self.events_at_lanes(w, t, ev_time, fired, false, mask);
        if !any(&f) {
            return;
        }
        for q in 0..W {
            if f[q] {
                c.drop_lane(q);
                for i in 0..self.n_states() {
                    w.y[i][q] = w.r[self.state_regs[i] as usize][q];
                }
            } else {
                for (v, k) in w.r.iter_mut().zip(keep.iter()) {
                    v[q] = k[q];
                }
            }
        }
    }

    /// The step loop with per-lane step control (see the module documentation); from the outputs at `t0` on.
    /// `h0`: each lane's first step. A lane that fails gets its error in `res.lane_errors` (the text its set
    /// gives alone) and takes no further part.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn integrate_lanes<const W: usize>(
        &self,
        w: &mut Work<W>,
        o: &SimOptions,
        tab: &Tableau,
        h0: [f64; W],
        times: &[f64],
        selections: &[u32],
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        res: &mut SimResult<W>,
        raw: &mut [LaneFail],
        next_out: usize,
    ) {
        let t0 = o.t0;
        let ns = self.n_states();
        let tend = times.last().copied().unwrap_or(t0);
        // OutputMode::Step / Dense: the outputs are no stops (only the end is), each lane's come from its own side
        // steps or interpolant, on one-lane works (lane-wise, as its set alone)
        let side = o.outputs != OutputMode::Stop;
        let dense = o.outputs == OutputMode::Dense;
        let mut common: Vec<f64> =
            if side { vec![tend].into_iter().filter(|&t| t > t0).collect() } else { times.iter().copied().filter(|&t| t > t0).collect() };
        common.extend(self.breakpoints_in(t0, tend));
        common.extend(changes.iter().map(|c| c.0).filter(|&t| t <= tend));
        common.sort_by(|a, b| a.partial_cmp(b).unwrap());
        common.dedup();
        // each lane's stops: the common ones and its own event times (as the shared code's `stops` for one lane)
        let lists: Vec<Vec<f64>> = (0..W)
            .map(|q| {
                let mut v = common.clone();
                let switched = self.switch_regs.iter().map(|&g| w.r[g as usize][q]).flat_map(super::switches::around);
                v.extend(switched.filter(|&t| t > t0 && t < tend));
                for (e, ev) in self.events.iter().enumerate() {
                    if ev.kind == TriggerKind::Rising {
                        let te = ev_time[e][q];
                        if te.is_finite() && te > t0 && te <= tend {
                            v.push(te);
                        }
                    }
                }
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                v.dedup();
                v
            })
            .collect();
        let ctl = o.controller;
        let mut h = h0;
        for v in h.iter_mut() {
            if let Some(hc) = ctl.constant {
                *v = hc;
            }
            if let Some(dm) = ctl.dtmax {
                *v = v.min(dm);
            }
        }
        let mut t = [t0; W];
        let mut prev_err = [[1.0f64; 2]; W];
        let mut last_rej = [false; W];
        let (mut steps, mut rejected, mut nfail) = ([0usize; W], [0usize; W], [0usize; W]);
        let mut pos = [0usize; W];
        let mut c = Cache::<W>::new(self);
        let mut snap: Vec<[f64; W]> = vec![[0.0; W]; w.r.len()];
        let mut keep: Vec<[f64; W]> = vec![[0.0; W]; w.r.len()];
        let mut next_change = 0;
        let mut fail = |res: &mut SimResult<W>, q: usize, t: f64, why: &str| {
            res.lane_errors[q] = Some(lane_text(why, t));
            raw[q] = Some((why.to_string(), t));
        };
        // the outputs from `next_out` on, filled lane by lane; per lane the next output and its step's start
        let base = next_out;
        let mut vals: Vec<Vec<[f64; W]>> = vec![vec![[f64::NAN; W]; selections.len()]; times.len() - base];
        let mut op = [next_out; W];
        let mut t_prev = [t0; W];
        let (mut y_prev, mut r_prev) = (w.y.clone(), w.r.clone());
        let mut ws1 = side.then(|| self.take_work::<1>());
        let mut w1 = dense.then(|| self.take_work::<1>());
        let lane1 = |v: &[[f64; W]], q: usize| -> Vec<[f64; 1]> { v.iter().map(|x| [x[q]]).collect() };
        for &s in &common {
            loop {
                let mut live = [false; W];
                let mut hh = h;
                let mut last = [false; W];
                let mut target = [s; W];
                for q in 0..W {
                    if res.lane_errors[q].is_some() {
                        continue;
                    }
                    let stop = lists[q][pos[q]];
                    target[q] = stop;
                    if !(t[q] < stop) {
                        continue;
                    }
                    if steps[q] + rejected[q] > o.max_steps {
                        fail(res, q, t[q], "too many steps");
                        continue;
                    }
                    let mut x = h[q];
                    let mut l = false;
                    if t[q] + x >= stop * (1.0 - 1e-14) || t[q] + x >= stop {
                        x = stop - t[q];
                        l = true;
                    } else if t[q] + 2.0 * x > stop {
                        x = (stop - t[q]) / 2.0;
                    }
                    hh[q] = x;
                    last[q] = l;
                    live[q] = true;
                }
                if !any(&live) {
                    break;
                }
                let (err, nf) = match tab.ros {
                    Some(rt) => self.try_step_ros_l(w, &mut c, &t, &hh, live, o, rt),
                    None => self.try_step_l(w, &mut c, &t, &hh, live, o, tab),
                };
                for q in 0..W {
                    if !live[q] {
                        continue;
                    }
                    let hmin = self.hmin(t[q]);
                    if nf[q] {
                        nfail[q] += 1;
                        rejected[q] += 1;
                        h[q] = hh[q] * 0.25;
                        last_rej[q] = true;
                        if h[q] < hmin || ctl.constant.is_some() {
                            fail(res, q, t[q], "Newton failed at the smallest step");
                        }
                        continue;
                    }
                    let em = if ctl.constant.is_some() { 0.0 } else { err[q] };
                    let accept = em <= 1.0;
                    let fac = if ctl.constant.is_some() {
                        1.0
                    } else {
                        ctl.factor(em, prev_err[q], accept, last_rej[q], tab.err_order)
                    };
                    if accept {
                        for i in 0..ns {
                            w.y[i][q] = w.r[self.state_regs[i] as usize][q];
                        }
                        t[q] = if last[q] { target[q] } else { t[q] + hh[q] };
                        steps[q] += 1;
                        if let Some(ws) = ws1.as_mut() {
                            let (yp, rp) = (lane1(&y_prev, q), lane1(&r_prev, q));
                            let mut ends = false;
                            if let Some(w1) = w1.as_mut() {
                                w1.k = lane1(&w.k, q);
                                w1.y = lane1(&w.y, q);
                            }
                            let mut bad = None;
                            while op[q] < times.len() && times[op[q]] < t[q] {
                                if let Some(w1) = w1.as_ref() {
                                    self.dense_output(w1, ws, &yp, &rp, t_prev[q], t[q], times[op[q]], tab, &mut ends);
                                } else if let Err(e) = self.side_output(ws, &yp, &rp, t_prev[q], times[op[q]], o, tab) {
                                    bad = Some(match e {
                                        CoreError::SolveFailed { reason, .. } => reason,
                                        e => e.to_string(),
                                    });
                                    break;
                                }
                                for (j, &reg) in selections.iter().enumerate() {
                                    vals[op[q] - base][j][q] = ws.r[reg as usize][0];
                                }
                                op[q] += 1;
                            }
                            if let Some(why) = bad {
                                fail(res, q, t_prev[q], &why);
                                continue;
                            }
                            if !last[q] {
                                while op[q] < times.len() && times[op[q]] == t[q] {
                                    for (j, &reg) in selections.iter().enumerate() {
                                        vals[op[q] - base][j][q] = w.r[reg as usize][q];
                                    }
                                    op[q] += 1;
                                }
                            }
                            t_prev[q] = t[q];
                            for (d, v) in y_prev.iter_mut().zip(&w.y) {
                                d[q] = v[q];
                            }
                            for (d, v) in r_prev.iter_mut().zip(&w.r) {
                                d[q] = v[q];
                            }
                        }
                        if ctl.constant.is_none() {
                            prev_err[q] = [if em > 0.0 && em.is_finite() { em } else { 1.0 }, prev_err[q][0]];
                        }
                        last_rej[q] = false;
                        h[q] = if let Some(hc) = ctl.constant {
                            hc
                        } else if last[q] && fac >= 1.0 {
                            h[q].max(hh[q] * fac)
                        } else {
                            hh[q] * fac
                        };
                        if let Some(dm) = ctl.dtmax {
                            h[q] = h[q].min(dm);
                        }
                        if last[q] {
                            if target[q] < s {
                                // its own event time: the stop as the lane alone takes it (no change is due there)
                                let mut m = [false; W];
                                m[q] = true;
                                w.r[0][q] = target[q];
                                self.events_l(w, &mut c, target[q], ev_time, fired, m, &mut keep);
                                pos[q] += 1;
                            } else {
                                for (d, v) in snap.iter_mut().zip(&w.r) {
                                    d[q] = v[q];
                                }
                            }
                        }
                    } else {
                        rejected[q] += 1;
                        h[q] = hh[q] * fac;
                        last_rej[q] = true;
                        if h[q] < hmin {
                            fail(res, q, t[q], "step size below its minimum (error test)");
                        }
                    }
                }
            }
            // every lane at s (or failed): its registers as it left them, then the stop's changes and events
            let alive: [bool; W] = std::array::from_fn(|q| res.lane_errors[q].is_none());
            for q in 0..W {
                if alive[q] {
                    for (v, d) in w.r.iter_mut().zip(&snap) {
                        v[q] = d[q];
                    }
                    pos[q] += 1;
                }
            }
            w.r[0] = splat(s);
            let mut changed = false;
            while next_change < changes.len() && changes[next_change].0 <= s {
                for &(i, v) in &changes[next_change].1 {
                    w.r[self.const_regs[i] as usize] = v;
                }
                next_change += 1;
                changed = true;
            }
            if changed {
                self.refresh(w);
                c.drop_all();
            }
            self.events_l(w, &mut c, s, ev_time, fired, alive, &mut keep);
            for q in 0..W {
                if res.lane_errors[q].is_some() {
                    continue;
                }
                while op[q] < times.len() && times[op[q]] <= s {
                    for (j, &reg) in selections.iter().enumerate() {
                        vals[op[q] - base][j][q] = w.r[reg as usize][q];
                    }
                    op[q] += 1;
                }
                if side {
                    t_prev[q] = s;
                    for (d, v) in y_prev.iter_mut().zip(&w.y) {
                        d[q] = v[q];
                    }
                    for (d, v) in r_prev.iter_mut().zip(&w.r) {
                        d[q] = v[q];
                    }
                }
            }
        }
        res.values.extend(vals);
        if let Some(ws) = ws1.as_ref() {
            w.jac_evals += ws.jac_evals;
            w.newton_iters += ws.newton_iters;
            w.factor_secs += ws.factor_secs;
        }
        res.steps = steps.iter().copied().max().unwrap_or(0);
        res.rejected = rejected.iter().copied().max().unwrap_or(0);
        res.newton_failures = nfail.iter().copied().max().unwrap_or(0);
        res.jac_evals = w.jac_evals;
        res.newton_iters = w.newton_iters;
        res.factor_secs = w.factor_secs;
    }
}
