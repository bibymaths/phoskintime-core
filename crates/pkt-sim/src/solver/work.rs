//! Work buffers of a run and the block factorisations and solves of a stage.

use super::*;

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
pub(crate) fn splat<const W: usize>(v: f64) -> [f64; W] {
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

    pub(crate) fn factor_inner<const W: usize>(&self, w: &mut Work<W>, bi: usize, g: f64) -> Result<(), [bool; W]> {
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

}
