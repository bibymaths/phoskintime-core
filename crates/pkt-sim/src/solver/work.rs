//! Work buffers of a run and the block factorisations and solves of a stage.

use super::*;

pub(crate) struct Work<const W: usize> {
    pub(crate) r: Vec<[f64; W]>,
    /// the history of a run of a model with `delay()`
    pub(crate) hist: Option<Box<super::delay::History<W>>>,
    pub(crate) y: Vec<[f64; W]>,
    /// stage derivatives, flat: stage l, state i at `l * n_states + i`
    pub(crate) k: Vec<[f64; W]>,
    pub(crate) rr: Vec<[f64; W]>,
    /// the error estimate's sums of a step: state i's at `i` (`err`) and `n_states + i` (`err3`)
    pub(crate) ee: Vec<[f64; W]>,
    pub(crate) rhs: Vec<[f64; W]>,
    pub(crate) yb: Vec<[f64; W]>,
    /// an implicit stage's Newton start per state: the stage's start plus the predictor's terms
    pub(crate) yp: Vec<[f64; W]>,
    /// per block: dense factors and pivots (dense blocks), or one sparse factorisation per lane
    pub(crate) lu: Vec<Vec<[f64; W]>>,
    pub(crate) piv: Vec<Vec<[f64; W]>>,
    pub(crate) splu: Vec<Vec<Option<faer::sparse::linalg::solvers::Lu<usize, f64>>>>,
    /// per block: the lanes' factors of a simplicial sparse block ([`super::splu`]); unused for the other blocks
    pub(crate) spf: Vec<super::splu::SpLanes<W>>,
    /// the lanes' matrix values of a simplicial sparse factorisation
    pub(crate) lvals: Vec<[f64; W]>,
    /// scratch of a simplicial sparse factorisation
    pub(crate) spmem: faer::dyn_stack::MemBuffer,
    /// the block has factors, made at `g_fact` and used for `age` steps since
    pub(crate) have: Vec<bool>,
    pub(crate) g_fact: Vec<f64>,
    pub(crate) age: Vec<usize>,
    pub(crate) jac_evals: usize,
    pub(crate) newton_iters: usize,
    pub(crate) factor_secs: f64,
    pub(crate) col: Vec<f64>,
    /// scratch of a simplicial sparse solve (the permutations)
    pub(crate) col2: Vec<f64>,
    pub(crate) vals: Vec<f64>,
    /// when Some: the stage values Y_s of the last RK step (for the discrete adjoint)
    pub(crate) stage_save: Option<Vec<Vec<[f64; W]>>>,
    /// the record length (`SimResult::step_stages`) of the last run with this work that recorded its stages: the
    /// next one's capacity, so its record is allocated once instead of grown (a hint: no value depends on it)
    pub(crate) rec_cap: usize,
    /// time held for every rate evaluation of a Runge-Kutta step (a simulation to rest, `steady`): `None` outside it
    pub(crate) hold: Option<f64>,
    /// per lane: the latest time a stage of the running step evaluates at ([`Compiled::switch_cap`]); infinite outside
    pub(crate) cap: [f64; W],
    /// when Some: the events of the run, recorded for the adjoint
    pub(crate) jrec: Option<Vec<Jump<W>>>,
    /// a failed solve of the algebraic rules (lane, reason), for `Compiled::dae_check`
    pub(crate) dae_error: Option<(usize, String)>,
    /// per block: its last Jacobian's values (`jreg` order), their age in steps, and whether the next
    /// factorisation may reuse them ([`super::FactorReuse::jac_max_age`]; set only by the matrix-age and γ rules)
    pub(crate) jsave: Vec<Vec<[f64; W]>>,
    pub(crate) jage: Vec<usize>,
    pub(crate) jkeep: Vec<bool>,
    /// the run reuses Jacobians: factorisations save theirs
    pub(crate) jreuse: bool,
    /// the dense block factors in single precision ([`super::FactorPrecision::Single`]): `lu32`, `piv32` (and `lu`,
    /// `piv` hold the same factors widened)
    pub(crate) single: bool,
    pub(crate) lu32: Vec<Vec<[f32; W]>>,
    pub(crate) piv32: Vec<Vec<[f32; W]>>,
    /// a Rosenbrock step's copy of the registers at the step's start (`rosenbrock.rs`); written before it is read
    pub(crate) rsnap: Vec<[f64; W]>,
}

#[inline]
pub(crate) fn splat<const W: usize>(v: f64) -> [f64; W] {
    [v; W]
}

static POISON_WORK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Test hook: with `on`, every buffer of a new or reused work set (the run's registers and buffers, kept by a
/// [`Compiled`] for its next run) is NaN (the literals aside) instead of 0 or what the last run left, so a result
/// that read a buffer entry before writing it would differ (`tests/work_poison.rs`). Reusing the work sets rests on
/// that never happening.
pub fn poison_work(on: bool) {
    POISON_WORK.store(on, std::sync::atomic::Ordering::Relaxed);
}

fn poisoned() -> bool {
    POISON_WORK.load(std::sync::atomic::Ordering::Relaxed)
}

/// The most work buffers a [`WorkPool`] keeps (every lane width together).
const POOL_MAX: usize = 64;

/// The work buffers of finished runs of one [`Compiled`], of every lane width: [`Compiled::take_work`] takes one and
/// gives it back when the run ends, so a run does not allocate and zero its buffers (register file, stages, factors)
/// again. A clone of the model starts with an empty pool.
#[derive(Default)]
pub(crate) struct WorkPool(std::sync::Mutex<Vec<Box<dyn std::any::Any + Send>>>);

impl Clone for WorkPool {
    fn clone(&self) -> Self {
        WorkPool::default()
    }
}

impl std::fmt::Debug for WorkPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WorkPool")
    }
}

/// A [`Work`] of the pool, given back to it when dropped.
pub(crate) struct Pooled<'a, const W: usize> {
    c: &'a Compiled,
    w: std::mem::ManuallyDrop<Work<W>>,
}

impl<const W: usize> std::ops::Deref for Pooled<'_, W> {
    type Target = Work<W>;
    #[inline(always)]
    fn deref(&self) -> &Work<W> {
        &self.w
    }
}

impl<const W: usize> std::ops::DerefMut for Pooled<'_, W> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Work<W> {
        &mut self.w
    }
}

impl<const W: usize> Drop for Pooled<'_, W> {
    fn drop(&mut self) {
        // SAFETY: `w` is taken once, here, and not used after
        let w = unsafe { std::mem::ManuallyDrop::take(&mut self.w) };
        let mut p = self.c.pool.0.lock().unwrap_or_else(|e| e.into_inner());
        if p.len() < POOL_MAX {
            p.push(Box::new(w));
        }
    }
}

impl Compiled {
    /// A [`Work`] for `W` lanes: one an earlier run gave back to the pool, else a new one ([`Compiled::work`]). A
    /// reused one keeps the buffer values that run left (no computation reads a buffer entry before writing it;
    /// [`poison_work`] tests that), with what `work` sets that runs rely on set again: the literals, no factors, the
    /// counts at 0, no saved stages.
    pub(crate) fn take_work<const W: usize>(&self) -> Pooled<'_, W> {
        let got = {
            let mut p = self.pool.0.lock().unwrap_or_else(|e| e.into_inner());
            p.iter().position(|b| b.is::<Work<W>>()).map(|i| p.swap_remove(i))
        };
        let w = match got.and_then(|b| b.downcast::<Work<W>>().ok()) {
            // the model's sizes (a model is not changed after compiling; checked anyway)
            Some(b) if b.r.len() == self.regs.n as usize && b.lu.len() == self.blocks.len() => {
                let mut w = *b;
                self.reset_work(&mut w);
                w
            }
            _ => self.work::<W>(),
        };
        Pooled { c: self, w: std::mem::ManuallyDrop::new(w) }
    }

    /// What `work` sets that a run relies on, for a reused [`Work`] (with [`poison_work`]: every buffer NaN first).
    fn reset_work<const W: usize>(&self, w: &mut Work<W>) {
        w.hold = None;
        w.cap = [f64::INFINITY; W];
        if poisoned() {
            let nan = [f64::NAN; W];
            for v in [&mut w.r, &mut w.y, &mut w.k, &mut w.rr, &mut w.ee, &mut w.rhs, &mut w.yb, &mut w.yp] {
                v.fill(nan);
            }
            for v in w.lu.iter_mut().chain(w.piv.iter_mut()) {
                v.fill(nan);
            }
            w.col.fill(f64::NAN);
            w.col2.fill(f64::NAN);
            w.vals.fill(f64::NAN);
        }
        for &(reg, v) in &self.regs.literals {
            w.r[reg as usize] = splat(v);
        }
        for f in &mut w.splu {
            for l in f.iter_mut() {
                *l = None;
            }
        }
        for f in &mut w.spf {
            f.clear();
        }
        w.have.fill(false);
        w.g_fact.fill(0.0);
        w.age.fill(0);
        w.jac_evals = 0;
        w.newton_iters = 0;
        w.factor_secs = 0.0;
        w.stage_save = None;
        w.hist = None;
        w.jrec = None;
        w.dae_error = None;
        for j in &mut w.jsave {
            j.clear();
        }
        w.jage.fill(usize::MAX);
        w.jkeep.fill(false);
        w.jreuse = false;
        w.single = false;
    }

    pub(crate) fn work<const W: usize>(&self) -> Work<W> {
        let z = if poisoned() { f64::NAN } else { 0.0 };
        let mut r = vec![[z; W]; self.regs.n as usize];
        for &(reg, v) in &self.regs.literals {
            r[reg as usize] = splat(v);
        }
        let ns = self.n_states();
        let nb = self.max_block;
        Work {
            r,
            hist: None,
            y: vec![[z; W]; ns],
            k: vec![[z; W]; NS * ns],
            rr: vec![[z; W]; ns],
            ee: vec![[z; W]; 2 * ns],
            rhs: vec![[z; W]; nb],
            yb: vec![[z; W]; nb],
            yp: vec![[z; W]; ns],
            lu: self
                .blocks
                .iter()
                .map(|b| if b.sparse.is_none() { vec![[z; W]; b.states.len().pow(2)] } else { vec![] })
                .collect(),
            piv: self
                .blocks
                .iter()
                .map(|b| if b.sparse.is_none() { vec![[z; W]; b.states.len()] } else { vec![] })
                .collect(),
            splu: self.blocks.iter().map(|_| (0..W).map(|_| None).collect()).collect(),
            spf: self.blocks.iter().map(|_| Default::default()).collect(),
            lvals: vec![],
            spmem: faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::any_of(
                &self.blocks.iter().filter_map(|b| b.sparse.as_ref()?.simplicial.as_ref().map(|s| s.scratch())).collect::<Vec<_>>(),
            )),
            have: vec![false; self.blocks.len()],
            g_fact: vec![0.0; self.blocks.len()],
            age: vec![0; self.blocks.len()],
            jac_evals: 0,
            newton_iters: 0,
            factor_secs: 0.0,
            col: vec![z; nb],
            col2: vec![z; nb],
            vals: vec![z; self.blocks.iter().filter_map(|b| b.sparse.as_ref()).map(|s| s.pattern.row_idx().len()).max().unwrap_or(0)],
            stage_save: None,
            rec_cap: 0,
            hold: None,
            cap: [f64::INFINITY; W],
            jrec: None,
            dae_error: None,
            rsnap: Vec::new(),
            jsave: self.blocks.iter().map(|_| Vec::new()).collect(),
            jage: vec![usize::MAX; self.blocks.len()],
            jkeep: vec![false; self.blocks.len()],
            jreuse: false,
            single: false,
            lu32: self.blocks.iter().map(|_| vec![]).collect(),
            piv32: self.blocks.iter().map(|_| vec![]).collect(),
        }
    }

    /// Set the start: constants (per lane, in `const_ids` order; `None`: the model's values), the initial
    /// assignments and rules at `t0`.
    pub(crate) fn start<const W: usize>(&self, w: &mut Work<W>, consts: Option<&[[f64; W]]>, t0: f64) -> Result<(), CoreError> {
        self.start_with(w, consts, t0, None)
    }

    /// [`Compiled::start`] with, when `init` is given, its values (per state, state order) as the states' initial
    /// values (`Y0Mode::Initial`).
    pub(crate) fn start_with<const W: usize>(
        &self,
        w: &mut Work<W>,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        init: Option<&[[f64; W]]>,
    ) -> Result<(), CoreError> {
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
            w.r[reg as usize] = init.map_or_else(|| splat(self.state_default[i]), |y| y[i]);
        }
        let r0 = (!self.delays.is_empty()).then(|| w.r.clone());
        lanes::run::<W>(&self.init_tape, &mut w.r);
        if let Some(r0) = r0 {
            // again, with the delayed values of the start
            self.start_history(w, t0, r0);
            self.set_delays(w);
            lanes::run::<W>(&self.init_tape, &mut w.r);
        }
        lanes::run::<W>(&self.const_tape, &mut w.r);
        if self.has_algebraic_rules() {
            self.dae_start(w, t0)?;
        }
        for (i, &reg) in self.state_regs.iter().enumerate() {
            w.y[i] = w.r[reg as usize];
        }
        Ok(())
    }

    /// A given start state: the model's number of states, every value finite.
    pub(crate) fn check_start_state<const W: usize>(&self, y0: &[[f64; W]]) -> Result<(), CoreError> {
        if y0.len() != self.n_states() {
            return Err(CoreError::Input(format!("{} start states given, the model has {}", y0.len(), self.n_states())));
        }
        if y0.iter().flatten().any(|v| !v.is_finite()) {
            return Err(CoreError::Input("a start state is not finite".into()));
        }
        Ok(())
    }

    /// The start of a run from `y0` (checked by [`Compiled::check_start_state`]) as `mode` reads it: the one code
    /// path of simulations and point evaluations. `None` is [`Compiled::start`].
    pub(crate) fn start_from<const W: usize>(
        &self,
        w: &mut Work<W>,
        consts: Option<&[[f64; W]]>,
        t0: f64,
        y0: Option<&[[f64; W]]>,
        mode: Y0Mode,
    ) -> Result<(), CoreError> {
        self.start_with(w, consts, t0, y0.filter(|_| mode == Y0Mode::Initial))?;
        if let Some(y0) = y0.filter(|_| mode == Y0Mode::State) {
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.y[i] = y0[i];
                w.r[reg as usize] = y0[i];
            }
            // the other initial assignments read the given states; then every assignment at them
            lanes::run::<W>(&self.rest_ia_tape, &mut w.r);
            self.refresh(w);
            self.dae_check(w, t0)?;
        }
        Ok(())
    }

    /// All assignments at the current time and states (after the start or an event).
    pub(crate) fn refresh<const W: usize>(&self, w: &mut Work<W>) {
        self.set_delays(w);
        lanes::run::<W>(&self.all_tape, &mut w.r);
        lanes::run::<W>(&self.const_tape, &mut w.r);
        if self.has_algebraic_rules() {
            self.consistent(w);
        }
    }

    /// Rates of every state at the current registers (for the first step size).
    pub(crate) fn rates<const W: usize>(&self, w: &mut Work<W>) -> Vec<[f64; W]> {
        self.set_delays(w);
        lanes::run::<W>(&self.time_tape, &mut w.r);
        let mut f = vec![[0.0; W]; self.n_states()];
        for blk in &self.blocks {
            lanes::run::<W>(&blk.inner_val, &mut w.r);
            for (k, &s) in blk.states.iter().enumerate() {
                f[s] = w.r[blk.freg[k] as usize];
            }
            lanes::run::<W>(&blk.post, &mut w.r);
        }
        // an algebraic variable has no rate (its register holds the rule's residual)
        for (v, _) in f.iter_mut().zip(&self.algebraic).filter(|(_, &a)| a) {
            *v = [0.0; W];
        }
        f
    }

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

    pub(crate) fn factor_inner<const W: usize>(&self, w: &mut Work<W>, bi: usize, g: f64) -> Result<(), [bool; W]> {
        let blk = &self.blocks[bi];
        let n = blk.states.len();
        if std::mem::take(&mut w.jkeep[bi]) && w.jsave[bi].len() == blk.jreg.len() {
            // the block's last Jacobian, still young enough ([`super::FactorReuse::jac_max_age`])
            for (e, &reg) in blk.jreg.iter().enumerate() {
                w.r[reg as usize] = w.jsave[bi][e];
            }
        } else {
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            w.jac_evals += 1;
            if w.jreuse {
                let js = &mut w.jsave[bi];
                js.clear();
                js.extend(blk.jreg.iter().map(|&reg| w.r[reg as usize]));
                w.jage[bi] = 0;
            }
        }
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
                    m[i * n + i] = [if self.algebraic[blk.states[i]] { 0.0 } else { 1.0 }; W];
                }
                for (e, &(i, j)) in blk.jent.iter().enumerate() {
                    let jv = w.r[blk.jreg[e] as usize];
                    // an algebraic row is -∂g/∂y
                    let c = if self.algebraic[blk.states[i as usize]] { 1.0 } else { g };
                    let x = &mut m[i as usize * n + j as usize];
                    for q in 0..W {
                        x[q] -= c * jv[q];
                    }
                }
                let ok = if w.single {
                    // f32 factors; the widened copy in `lu`, `piv` for any f64 solve with them
                    let (l32, p32) = (&mut w.lu32[bi], &mut w.piv32[bi]);
                    l32.clear();
                    l32.extend(m.iter().map(|v| v.map(|x| x as f32)));
                    p32.clear();
                    p32.resize(n, [0.0; W]);
                    let ok = pkt_linalg::linalg::lu_factor_lanes_f32::<W>(n, l32, p32);
                    for (d, s) in m.iter_mut().zip(l32.iter()) {
                        *d = s.map(f64::from);
                    }
                    for (d, s) in w.piv[bi].iter_mut().zip(p32.iter()) {
                        *d = s.map(f64::from);
                    }
                    ok
                } else {
                    lanes::factor::<W>(n, m, &mut w.piv[bi])
                };
                if ok.iter().all(|&o| o) {
                    Ok(())
                } else {
                    Err(ok.map(|o| !o))
                }
            }
            Some(sp) => {
                let nnz = sp.pattern.row_idx().len();
                let mut bad = [false; W];
                if let Some(ss) = &sp.simplicial {
                    w.lvals.clear();
                    w.lvals.resize(nnz, [0.0; W]);
                    for (i, &d) in sp.diag_slot.iter().enumerate() {
                        if !self.algebraic[blk.states[i]] {
                            w.lvals[d] = [1.0; W];
                        }
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        let c = if self.algebraic[blk.states[blk.jent[e].0 as usize]] { 1.0 } else { g };
                        let jv = w.r[blk.jreg[e] as usize];
                        let v = &mut w.lvals[slot];
                        for q in 0..W {
                            v[q] -= c * jv[q];
                        }
                    }
                    bad = w.spf[bi].factor(ss, sp.pattern.as_ref(), &w.lvals, [true; W], &mut w.spmem);
                    return if bad.iter().any(|&b| b) { Err(bad) } else { Ok(()) };
                }
                for q in 0..W {
                    let vals = &mut w.vals[..nnz];
                    vals.fill(0.0);
                    for (i, &d) in sp.diag_slot.iter().enumerate() {
                        if !self.algebraic[blk.states[i]] {
                            vals[d] = 1.0;
                        }
                    }
                    for (e, &slot) in sp.ent_slot.iter().enumerate() {
                        let c = if self.algebraic[blk.states[blk.jent[e].0 as usize]] { 1.0 } else { g };
                        vals[slot] -= c * w.r[blk.jreg[e] as usize][q];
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
            None if w.single && w.lu32[bi].len() == n * n => {
                let mut b: Vec<[f32; W]> = w.rhs[..n].iter().map(|v| v.map(|x| x as f32)).collect();
                pkt_linalg::linalg::lu_solve_lanes_f32::<W>(n, &w.lu32[bi], &w.piv32[bi], &mut b);
                for (d, s) in w.rhs[..n].iter_mut().zip(&b) {
                    *d = s.map(f64::from);
                }
            }
            None => lanes::lu_solve::<W>(n, &w.lu[bi], &w.piv[bi], &mut w.rhs[..n]),
            Some(sp) => {
                use faer::linalg::solvers::Solve;
                if let Some(ss) = &sp.simplicial {
                    assert!((0..W).all(|q| w.spf[bi].has(q)), "factored");
                    w.spf[bi].solve(ss, &mut w.rhs[..n]);
                    return;
                }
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

}
