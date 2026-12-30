//! The sparse LU of a block above [`super::DENSE_MAX`] states when faer's symbolic analysis picks its simplicial
//! factorisation (the blocks of the G1 models do): faer's own numeric factorisation
//! (`simplicial::factorize_simplicial_numeric_lu`, the function `solvers::Lu::try_new_with_symbolic` calls for a
//! simplicial structure, with the same arguments), kept per lane and refilled in place (no allocation per
//! factorisation), and a solve that does the operations of faer's `LuRef::solve_in_place_with_conj` for one column
//! in faer's order (the row permutation; the unit lower solve, column by column, the diagonal entry first; the upper
//! solve, columns from the last, the diagonal entry last, times its reciprocal; the inverse column permutation) on
//! the factors' arrays directly: the same bits as faer's solve (`tests::solve_is_faers`), without its per-call
//! scratch allocation and indexing checks. A supernodal structure keeps faer's `solvers::Lu` (`Work::splu`).
//!
//! The integrators and sensitivity sweeps use [`SpLanes`]: the pivot order and the structure of L and U from one
//! factorisation are replayed for every lane and later step with the values interleaved across lanes (checked per
//! lane and column: a lane that would pivot otherwise is factored alone), and one factorisation solves many
//! right-hand sides across the lanes. `batched_sparse_lu(false)` switches it off (same bits).

use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::sparse::linalg::lu::{simplicial, SymbolicLu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};

/// A block's simplicial symbolic structure: faer's symbolic LU (as `solvers::SymbolicLu::try_new` makes it) and the
/// inverse of its column permutation.
#[derive(Debug, Clone)]
pub(crate) struct SpSym {
    sym: SymbolicLu<usize>,
    col_inv: Vec<usize>,
    n: usize,
}

impl SpSym {
    /// The structure of `pattern`, or None when faer picks the supernodal factorisation (or the analysis fails).
    pub(crate) fn new(pattern: SymbolicSparseColMatRef<'_, usize>) -> Option<SpSym> {
        let sym = faer::sparse::linalg::lu::factorize_symbolic_lu(pattern, Default::default()).ok()?;
        // faer 0.24 does not expose which factorisation it picked but in its Debug form (`raw: Simplicial {..}`)
        if !format!("{sym:?}").starts_with("SymbolicLu { raw: Simplicial") {
            return None;
        }
        let (_, inv) = sym.col_perm().arrays();
        Some(SpSym { col_inv: inv.to_vec(), n: pattern.nrows(), sym })
    }

    /// Scratch of one factorisation.
    pub(crate) fn scratch(&self) -> StackReq {
        simplicial::factorize_simplicial_numeric_lu_scratch::<usize, f64>(self.n, self.n)
    }
}

/// One lane's factors of a block: faer's simplicial L and U and the row permutation; `ok` once factored.
#[derive(Debug, Clone, Default)]
pub(crate) struct SpFact {
    row_fwd: Vec<usize>,
    row_inv: Vec<usize>,
    lu: simplicial::SimplicialLu<usize, f64>,
    pub(crate) ok: bool,
}

/// Factor `a` (the pattern of `s`) into `f` as faer's `solvers::Lu::try_new_with_symbolic` does; false (and `f`
/// not usable) where faer fails. `mem` holds at least [`SpSym::scratch`].
pub(crate) fn factor(s: &SpSym, f: &mut SpFact, a: SparseColMatRef<'_, usize, f64>, mem: &mut MemBuffer) -> bool {
    f.ok = false;
    f.row_fwd.resize(s.n, 0);
    f.row_inv.resize(s.n, 0);
    let stack = MemStack::new(mem);
    f.ok = simplicial::factorize_simplicial_numeric_lu(&mut f.row_fwd, &mut f.row_inv, &mut f.lu, a, s.sym.col_perm(), stack)
        .is_ok();
    f.ok
}

/// Solve with `f` in place (`x` of the block's size; `tmp` at least as long): faer's operations in faer's order
/// (see the module documentation).
pub(crate) fn solve(s: &SpSym, f: &SpFact, x: &mut [f64], tmp: &mut [f64]) {
    let n = s.n;
    assert!(f.ok && x.len() == n && tmp.len() >= n && f.row_fwd.len() == n);
    let tmp = &mut tmp[..n];
    let l = f.lu.l_factor_unsorted();
    let u = f.lu.u_factor_unsorted();
    let (lp, li, lv) = (l.col_ptr(), l.row_idx(), l.val());
    let (up, ui, uv) = (u.col_ptr(), u.row_idx(), u.val());
    assert!(lp.len() == n + 1 && up.len() == n + 1 && li.len() >= lp[n] && lv.len() >= lp[n] && ui.len() >= up[n] && uv.len() >= up[n]);
    // x = P_row x: x[i] = x_old[row_fwd[i]]
    tmp.copy_from_slice(x);
    for (xi, &p) in x.iter_mut().zip(&f.row_fwd) {
        *xi = tmp[p];
    }
    // SAFETY: faer's factors are n x n with column pointers ascending within the row-index and value arrays (checked
    // above: n + 1 pointers, arrays at least as long as the last), every row index below n (faer's invariant)
    unsafe {
        // unit lower: per column j, the diagonal entry first (skipped), then x[i] -= l_ij x_j
        for j in 0..n {
            let (a, b) = (*lp.get_unchecked(j), *lp.get_unchecked(j + 1));
            let xj = *x.get_unchecked(j);
            for p in a + 1..b {
                let i = *li.get_unchecked(p);
                debug_assert!(i < n);
                *x.get_unchecked_mut(i) -= *lv.get_unchecked(p) * xj;
            }
        }
        // upper: columns from the last, each from its last entry (the diagonal): x_j = x_j * (1 / u_jj), then
        // x[i] -= u_ij x_j over the others from the end
        for j in (0..n).rev() {
            let (a, b) = (*up.get_unchecked(j), *up.get_unchecked(j + 1));
            debug_assert!(b > a && *ui.get_unchecked(b - 1) == j);
            let d = 1.0 / *uv.get_unchecked(b - 1);
            let xj = *x.get_unchecked(j) * d;
            *x.get_unchecked_mut(j) = xj;
            for p in (a..b - 1).rev() {
                let i = *ui.get_unchecked(p);
                debug_assert!(i < n);
                *x.get_unchecked_mut(i) -= *uv.get_unchecked(p) * xj;
            }
        }
    }
    // x = P_col^-1 x: x[i] = x_old[col_inv[i]]
    tmp.copy_from_slice(x);
    for (xi, &p) in x.iter_mut().zip(&s.col_inv) {
        *xi = tmp[p];
    }
}

/// Off: every lane is factored and solved by the per-lane code above (faer's operations), as before [`SpLanes`];
/// the results have the same bits either way (tests, benchmarks).
static BATCHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Test and benchmark hook for the lane-batched sparse LU (on by default; same bits either way).
pub fn batched_sparse_lu(on: bool) {
    BATCHED.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// What one numeric factorisation of a block's pattern does, recorded from one lane's factors: the pivot order, the
/// structure of L and U (rows by pivot position, U's entries in the order faer updates them, its diagonal last) and
/// where each column's matrix values go. It is made once and replayed for every lane and step.
#[derive(Debug, Clone)]
struct Program {
    row_fwd: Vec<usize>,
    lp: Vec<usize>,
    li: Vec<usize>,
    up: Vec<usize>,
    ui: Vec<usize>,
    /// column `j` of the permuted matrix: `(position of the row, value slot)` in `ap[j]..ap[j + 1]`
    ap: Vec<usize>,
    a: Vec<(usize, usize)>,
}

impl Program {
    fn new(s: &SpSym, f: &SpFact, pattern: SymbolicSparseColMatRef<'_, usize>) -> Program {
        let n = s.n;
        let l = f.lu.l_factor_unsorted();
        let u = f.lu.u_factor_unsorted();
        let (lp, up) = (l.col_ptr().to_vec(), u.col_ptr().to_vec());
        let li = l.row_idx()[..lp[n]].to_vec();
        let ui = u.row_idx()[..up[n]].to_vec();
        let (col_fwd, _) = s.sym.col_perm().arrays();
        let (mut ap, mut a) = (vec![0usize], vec![]);
        for &pj in col_fwd {
            let start = pattern.col_ptr()[pj];
            for (t, &i) in pattern.row_idx_of_col_raw(pj).iter().enumerate() {
                a.push((f.row_inv[i], start + t));
            }
            ap.push(a.len());
        }
        // the replay and the solve index without checks
        assert!(lp.len() == n + 1 && up.len() == n + 1 && li.iter().chain(&ui).all(|&i| i < n));
        assert!(a.iter().all(|&(i, slot)| i < n && slot < pattern.row_idx().len()));
        Program { row_fwd: f.row_fwd.clone(), lp, li, up, ui, ap, a }
    }
}

/// The structure of L and U a solve walks: a [`Program`]'s, or one lane's own factors'.
#[derive(Clone, Copy)]
struct Shape<'a> {
    row_fwd: &'a [usize],
    lp: &'a [usize],
    li: &'a [usize],
    up: &'a [usize],
    ui: &'a [usize],
}

impl Program {
    fn shape(&self) -> Shape<'_> {
        Shape { row_fwd: &self.row_fwd, lp: &self.lp, li: &self.li, up: &self.up, ui: &self.ui }
    }
}

/// Where a lane's factors are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum Lane {
    #[default]
    None,
    /// in the interleaved arrays of [`SpLanes`]
    Batch,
    /// its own [`SpFact`] (a pivot order other than the program's, or the batched code is off)
    Own,
}

/// The factors of one simplicial block for `W` lanes: one [`Program`] (the symbolic factorisation) and the values
/// of L and U interleaved, factored and solved across the lanes. A lane whose partial pivoting would choose another
/// pivot than the program's (checked at every column) is factored on its own by faer's code instead, so every lane
/// has faer's bits.
#[derive(Debug, Clone)]
pub(crate) struct SpLanes<const W: usize> {
    prog: Option<Program>,
    /// most lanes left the program: make a new one at the next factorisation of every lane
    stale: bool,
    lv: Vec<[f64; W]>,
    uv: Vec<[f64; W]>,
    /// scratch of a replay and of a solve
    x: Vec<[f64; W]>,
    state: [Lane; W],
    own: Vec<SpFact>,
    /// scratch of one lane: matrix values and a right-hand side
    one: Vec<f64>,
    tmp: Vec<f64>,
}

impl<const W: usize> Default for SpLanes<W> {
    fn default() -> Self {
        SpLanes {
            prog: None,
            stale: false,
            lv: vec![],
            uv: vec![],
            x: vec![],
            state: [Lane::None; W],
            own: vec![],
            one: vec![],
            tmp: vec![],
        }
    }
}

impl<const W: usize> SpLanes<W> {
    /// No lane has factors (the program, a property of the pattern and pivot order, stays).
    pub(crate) fn clear(&mut self) {
        self.state = [Lane::None; W];
    }

    pub(crate) fn has(&self, q: usize) -> bool {
        self.state[q] != Lane::None
    }

    /// Lane `q` on its own: faer's factorisation of its values.
    fn factor_own(&mut self, s: &SpSym, q: usize, pattern: SymbolicSparseColMatRef<'_, usize>, vals: &[[f64; W]], mem: &mut MemBuffer) -> bool {
        if self.own.len() < W {
            self.own.resize_with(W, SpFact::default);
        }
        self.one.clear();
        self.one.extend(vals.iter().map(|v| v[q]));
        let ok = factor(s, &mut self.own[q], SparseColMatRef::new(pattern, &self.one), mem);
        self.state[q] = if ok { Lane::Own } else { Lane::None };
        ok
    }

    /// Factor the lanes of `mask` of the matrix with `pattern` and lane values `vals` (one per entry of the
    /// pattern); returns per lane whether it failed (as [`factor`]). The other lanes keep their factors.
    pub(crate) fn factor(&mut self, s: &SpSym, pattern: SymbolicSparseColMatRef<'_, usize>, vals: &[[f64; W]], mask: [bool; W], mem: &mut MemBuffer) -> [bool; W] {
        let mut bad = [false; W];
        let Some(first) = (0..W).find(|&q| mask[q]) else { return bad };
        if !BATCHED.load(std::sync::atomic::Ordering::Relaxed) {
            for q in (0..W).filter(|&q| mask[q]) {
                bad[q] = !self.factor_own(s, q, pattern, vals, mem);
            }
            return bad;
        }
        // a new program only when no lane keeps factors of the old one
        if mask == [true; W] && (self.prog.is_none() || self.stale) {
            if self.factor_own(s, first, pattern, vals, mem) {
                self.set_program(Program::new(s, &self.own[first], pattern));
            }
        }
        let Some(prog) = &self.prog else {
            for q in (0..W).filter(|&q| mask[q]) {
                bad[q] = !self.factor_own(s, q, pattern, vals, mem);
            }
            return bad;
        };
        let same = replay_dispatch(prog, vals, &mut self.lv, &mut self.uv, &mut self.x, &mask);
        let mut others = 0;
        for q in (0..W).filter(|&q| mask[q]) {
            if same[q] {
                self.state[q] = Lane::Batch;
            } else {
                others += 1;
                bad[q] = !self.factor_own(s, q, pattern, vals, mem);
            }
        }
        // most lanes pivot otherwise: the program is out of date (it stays while lanes hold factors of it)
        if 2 * others > W {
            self.stale = true;
        }
        bad
    }

    fn set_program(&mut self, p: Program) {
        let n = p.row_fwd.len();
        self.lv.clear();
        self.lv.resize(p.lp[n], [0.0; W]);
        self.uv.clear();
        self.uv.resize(p.up[n], [0.0; W]);
        self.x.clear();
        self.x.resize(n, [0.0; W]);
        self.prog = Some(p);
        self.stale = false;
    }

    /// Solve every lane that has factors in place (`b`: one right-hand side per lane, `b[i][q]`); a lane without
    /// factors is left as `b` had it.
    pub(crate) fn solve(&mut self, s: &SpSym, b: &mut [[f64; W]]) {
        let n = s.n;
        let b = &mut b[..n];
        let batch = self.state.iter().filter(|&&l| l == Lane::Batch).count();
        let mut own = [false; W];
        // the lanes not solved with the others: solved (or kept) aside, written back after
        let mut aside: Vec<(usize, Vec<f64>)> = vec![];
        if batch < W {
            for q in 0..W {
                if self.state[q] == Lane::Batch {
                    continue;
                }
                let mut col: Vec<f64> = b.iter().map(|r| r[q]).collect();
                if self.state[q] == Lane::Own {
                    self.tmp.resize(n, 0.0);
                    solve(s, &self.own[q], &mut col, &mut self.tmp);
                    own[q] = true;
                }
                aside.push((q, col));
            }
        }
        if batch > 0 {
            // a `has_program` holds while a lane is in the batch
            let prog = self.prog.as_ref().expect("a program");
            let (lv, uv) = (&self.lv, &self.uv);
            solve_dispatch::<W, _, _>(prog.shape(), &s.col_inv, |p| lv[p], |p| uv[p], b, &mut self.x);
            // the solve's scratch is the replay's too, which expects zeros
            self.x.fill([0.0; W]);
        }
        for (q, col) in aside {
            for (r, v) in b.iter_mut().zip(col) {
                r[q] = v;
            }
        }
    }
}

impl SpLanes<1> {
    /// Solve V right-hand sides (`b[i][q]`) with the one factorisation; false without factors.
    pub(crate) fn solve_bcast<const V: usize>(&self, s: &SpSym, b: &mut [[f64; V]], scratch: &mut Vec<f64>) -> bool {
        let n = s.n;
        scratch.resize(scratch.len().max(n * V), 0.0);
        let x = &mut scratch.as_chunks_mut::<V>().0[..n];
        let b = &mut b[..n];
        match self.state[0] {
            Lane::None => return false,
            Lane::Batch => {
                let prog = self.prog.as_ref().expect("a program");
                let (lv, uv) = (&self.lv, &self.uv);
                solve_dispatch::<V, _, _>(prog.shape(), &s.col_inv, |p| [lv[p][0]; V], |p| [uv[p][0]; V], b, x);
            }
            Lane::Own => {
                let f = &self.own[0];
                let (l, u) = (f.lu.l_factor_unsorted(), f.lu.u_factor_unsorted());
                let (lp, li, lv) = (l.col_ptr(), l.row_idx(), l.val());
                let (up, ui, uv) = (u.col_ptr(), u.row_idx(), u.val());
                let n1 = s.n + 1;
                assert!(lp.len() == n1 && up.len() == n1);
                let shape = Shape { row_fwd: &f.row_fwd, lp, li, up, ui };
                solve_dispatch::<V, _, _>(shape, &s.col_inv, |p| [lv[p]; V], |p| [uv[p]; V], b, x);
            }
        }
        true
    }
}

/// The program's numeric factorisation of the lanes' values, column by column (left-looking, faer's order of
/// operations). Returns per lane whether partial pivoting chooses the program's pivot in every column: its
/// magnitude strictly the largest (a tie or a NaN counts as no). Only the lanes of `mask` are written.
#[inline(always)]
fn replay<const W: usize>(
    p: &Program,
    vals: &[[f64; W]],
    lv: &mut [[f64; W]],
    uv: &mut [[f64; W]],
    x: &mut [[f64; W]],
    mask: &[bool; W],
) -> [bool; W] {
    let n = p.row_fwd.len();
    assert!(x.len() >= n && lv.len() >= p.lp[n] && uv.len() >= p.up[n]);
    let all = *mask == [true; W];
    let mut same = [true; W];
    let put = |d: &mut [f64; W], v: [f64; W]| {
        if all {
            *d = v;
        } else {
            for q in 0..W {
                if mask[q] {
                    d[q] = v[q];
                }
            }
        }
    };
    // SAFETY: every index is below the lengths asserted above and in `Program::new` (rows below n, value slots
    // below the pattern's size, which `vals` has)
    unsafe {
        for j in 0..n {
            for &(i, slot) in p.a.get_unchecked(*p.ap.get_unchecked(j)..*p.ap.get_unchecked(j + 1)) {
                let v = vals.get_unchecked(slot);
                *x.get_unchecked_mut(i) = std::array::from_fn(|q| 0.0 + v[q]);
            }
            let (ua, ub) = (*p.up.get_unchecked(j), *p.up.get_unchecked(j + 1));
            for t in ua..ub - 1 {
                let k = *p.ui.get_unchecked(t);
                let v = *x.get_unchecked(k);
                for e in *p.lp.get_unchecked(k) + 1..*p.lp.get_unchecked(k + 1) {
                    let l = *lv.get_unchecked(e);
                    let r = x.get_unchecked_mut(*p.li.get_unchecked(e));
                    for q in 0..W {
                        r[q] -= l[q] * v[q];
                    }
                }
            }
            let d = *x.get_unchecked(j);
            let inv: [f64; W] = std::array::from_fn(|q| 1.0 / d[q]);
            for t in ua..ub - 1 {
                let k = *p.ui.get_unchecked(t);
                let v = *x.get_unchecked(k);
                put(uv.get_unchecked_mut(t), v);
                *x.get_unchecked_mut(k) = [0.0; W];
            }
            put(uv.get_unchecked_mut(ub - 1), d);
            *x.get_unchecked_mut(j) = [0.0; W];
            let (la, lb) = (*p.lp.get_unchecked(j), *p.lp.get_unchecked(j + 1));
            put(lv.get_unchecked_mut(la), [1.0; W]);
            for e in la + 1..lb {
                let i = *p.li.get_unchecked(e);
                let v = *x.get_unchecked(i);
                for q in 0..W {
                    same[q] &= d[q].abs() > v[q].abs();
                }
                put(lv.get_unchecked_mut(e), std::array::from_fn(|q| v[q] * inv[q]));
                *x.get_unchecked_mut(i) = [0.0; W];
            }
        }
    }
    same
}

/// faer's solve (see [`solve`]) on `V` right-hand sides at once, with the factors' values from `lv` and `uv`.
#[inline(always)]
fn solve_prog<const V: usize, L: Fn(usize) -> [f64; V], U: Fn(usize) -> [f64; V]>(
    p: Shape<'_>,
    col_inv: &[usize],
    lv: L,
    uv: U,
    b: &mut [[f64; V]],
    x: &mut [[f64; V]],
) {
    let n = p.row_fwd.len();
    assert!(b.len() == n && x.len() >= n && col_inv.len() == n);
    for (xi, &i) in x.iter_mut().zip(p.row_fwd) {
        *xi = b[i];
    }
    // SAFETY: the structure's rows are below n (asserted when it was made, faer's invariant for `Lane::Own`)
    unsafe {
        for j in 0..n {
            let v = *x.get_unchecked(j);
            for e in *p.lp.get_unchecked(j) + 1..*p.lp.get_unchecked(j + 1) {
                let l = lv(e);
                let r = x.get_unchecked_mut(*p.li.get_unchecked(e));
                for q in 0..V {
                    r[q] -= l[q] * v[q];
                }
            }
        }
        for j in (0..n).rev() {
            let (a, e) = (*p.up.get_unchecked(j), *p.up.get_unchecked(j + 1));
            let d = uv(e - 1);
            let r = x.get_unchecked_mut(j);
            for q in 0..V {
                r[q] *= 1.0 / d[q];
            }
            let v = *r;
            for t in (a..e - 1).rev() {
                let l = uv(t);
                let r = x.get_unchecked_mut(*p.ui.get_unchecked(t));
                for q in 0..V {
                    r[q] -= l[q] * v[q];
                }
            }
        }
    }
    for (bi, &i) in b.iter_mut().zip(col_inv) {
        *bi = x[i];
    }
}

// The same code compiled for AVX2 (the lane loops four wide; no fused multiply-add, no reordering, so the same bits).

fn replay_dispatch<const W: usize>(
    p: &Program,
    vals: &[[f64; W]],
    lv: &mut [[f64; W]],
    uv: &mut [[f64; W]],
    x: &mut [[f64; W]],
    mask: &[bool; W],
) -> [bool; W] {
    #[cfg(target_arch = "x86_64")]
    if pkt_kernels::lanes::has_avx2() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<const W: usize>(
            p: &Program,
            vals: &[[f64; W]],
            lv: &mut [[f64; W]],
            uv: &mut [[f64; W]],
            x: &mut [[f64; W]],
            mask: &[bool; W],
        ) -> [bool; W] {
            replay(p, vals, lv, uv, x, mask)
        }
        // SAFETY: AVX2 detected
        return unsafe { avx2(p, vals, lv, uv, x, mask) };
    }
    replay(p, vals, lv, uv, x, mask)
}

fn solve_dispatch<const V: usize, L: Fn(usize) -> [f64; V], U: Fn(usize) -> [f64; V]>(
    p: Shape<'_>,
    col_inv: &[usize],
    lv: L,
    uv: U,
    b: &mut [[f64; V]],
    x: &mut [[f64; V]],
) {
    #[cfg(target_arch = "x86_64")]
    if pkt_kernels::lanes::has_avx2() {
        #[target_feature(enable = "avx2")]
        unsafe fn avx2<const V: usize, L: Fn(usize) -> [f64; V], U: Fn(usize) -> [f64; V]>(
            p: Shape<'_>,
            col_inv: &[usize],
            lv: L,
            uv: U,
            b: &mut [[f64; V]],
            x: &mut [[f64; V]],
        ) {
            solve_prog(p, col_inv, lv, uv, b, x)
        }
        // SAFETY: AVX2 detected
        return unsafe { avx2(p, col_inv, lv, uv, b, x) };
    }
    solve_prog(p, col_inv, lv, uv, b, x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random sparse n x n pattern with the diagonal, column-major with sorted rows, and values.
    fn random(n: usize, per_col: usize, seed: u64) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
        let mut s = seed;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (mut cp, mut ri, mut v) = (vec![0usize], vec![], vec![]);
        for j in 0..n {
            let mut rows: Vec<usize> = (0..per_col).map(|_| (next() % n as u64) as usize).collect();
            rows.push(j);
            rows.sort_unstable();
            rows.dedup();
            for &i in &rows {
                ri.push(i);
                let x = (next() % 2000) as f64 / 1000.0 - 1.0;
                v.push(if i == j { 1.0 + 0.1 * x } else { 0.3 * x });
            }
            cp.push(ri.len());
        }
        (cp, ri, v)
    }

    #[test]
    fn solve_is_faers() {
        use faer::linalg::solvers::Solve;
        let mut simplicial = 0;
        for (n, per_col, seed) in [(20, 2, 1u64), (64, 3, 2), (256, 2, 3), (256, 4, 4), (300, 6, 5), (40, 12, 6)] {
            let (cp, ri, v) = random(n, per_col, seed);
            let pat = faer::sparse::SymbolicSparseColMat::new_checked(n, n, cp, None, ri);
            let Some(ss) = SpSym::new(pat.as_ref()) else { continue };
            simplicial += 1;
            let sym = faer::sparse::linalg::solvers::SymbolicLu::try_new(pat.as_ref()).unwrap();
            let mut mem = MemBuffer::new(ss.scratch());
            let mut f = SpFact::default();
            // refilled in place: a second factorisation of other values into the same factors
            for round in 0..2 {
                let vals: Vec<f64> = v.iter().map(|x| x * (1.0 + 0.25 * round as f64)).collect();
                let a = SparseColMatRef::new(pat.as_ref(), &vals);
                let theirs = faer::sparse::linalg::solvers::Lu::try_new_with_symbolic(sym.clone(), a).unwrap();
                assert!(factor(&ss, &mut f, a, &mut mem));
                for k in 0..3 {
                    let b: Vec<f64> = (0..n).map(|i| ((i * 7 + k * 3) % 11) as f64 - 5.0 + 1e-3 * i as f64).collect();
                    let mut want = b.clone();
                    theirs.solve_in_place(faer::MatMut::from_column_major_slice_mut(&mut want, n, 1));
                    let mut got = b.clone();
                    let mut tmp = vec![f64::NAN; n];
                    solve(&ss, &f, &mut got, &mut tmp);
                    for (g, w) in got.iter().zip(&want) {
                        assert_eq!(g.to_bits(), w.to_bits(), "n {n} seed {seed} round {round}");
                    }
                }
            }
        }
        assert!(simplicial >= 4, "only {simplicial} simplicial cases");
    }

    /// Every lane of [`SpLanes`] has the bits of faer's factorisation and solve of that lane alone: lanes that
    /// pivot as the program does and lanes that do not (large off-diagonals, a NaN), a subset of lanes factored
    /// again, and one factorisation for many right-hand sides.
    fn lanes_are_faers<const W: usize>() -> usize {
        let mut pivots_elsewhere = 0;
        for (n, per_col, seed) in [(20, 2, 1u64), (64, 3, 2), (256, 2, 3), (256, 4, 4), (40, 12, 6)] {
            let (cp, ri, v) = random(n, per_col, seed);
            let pat = faer::sparse::SymbolicSparseColMat::new_checked(n, n, cp, None, ri);
            let Some(ss) = SpSym::new(pat.as_ref()) else { continue };
            let mut mem = MemBuffer::new(ss.scratch());
            let mut batch = SpLanes::<W>::default();
            let mut one = SpLanes::<1>::default();
            let mut held: Vec<Vec<f64>> = vec![vec![]; W];
            for round in 0..5 {
                // lane values: scaled; on some rounds one lane with the diagonal shrunk (pivots move) or a NaN
                let lane = |q: usize| -> Vec<f64> {
                    let mut x: Vec<f64> = v.iter().enumerate().map(|(e, x)| x * (1.0 + 1e-3 * ((q + round) * (e % 7)) as f64)).collect();
                    if (round >= 1 && q == (round % W) && round != 4) || ((round == 2 || round == 3) && q != 1 % W) {
                        for x in x.iter_mut().step_by(3) {
                            *x *= 40.0;
                        }
                    }
                    if round == 3 && q == 0 {
                        let m = x.len() / 2;
                        x[m] = f64::NAN;
                    }
                    x
                };
                let mask: [bool; W] = std::array::from_fn(|q| round != 4 || q % 2 == 1);
                let lanes: Vec<Vec<f64>> = (0..W).map(lane).collect();
                let vals: Vec<[f64; W]> = (0..v.len()).map(|e| std::array::from_fn(|q| lanes[q][e])).collect();
                let bad = batch.factor(&ss, pat.as_ref(), &vals, mask, &mut mem);
                for q in (0..W).filter(|&q| mask[q]) {
                    assert!(!bad[q]);
                    held[q] = lanes[q].clone();
                }
                pivots_elsewhere += batch.state.iter().filter(|&&l| l == Lane::Own).count();
                let rhs: Vec<[f64; W]> = (0..n).map(|i| std::array::from_fn(|q| ((i * 7 + q * 3) % 11) as f64 - 5.0 + 1e-3 * i as f64)).collect();
                let mut got = rhs.clone();
                batch.solve(&ss, &mut got);
                let mut tmp = vec![0.0; n];
                for q in 0..W {
                    let mut f = SpFact::default();
                    assert!(factor(&ss, &mut f, SparseColMatRef::new(pat.as_ref(), &held[q]), &mut mem));
                    let mut want: Vec<f64> = rhs.iter().map(|r| r[q]).collect();
                    solve(&ss, &f, &mut want, &mut tmp);
                    for (g, w) in got.iter().zip(&want) {
                        assert!(g[q].to_bits() == w.to_bits() || (g[q].is_nan() && w.is_nan()), "W {W} n {n} seed {seed} round {round} lane {q}");
                    }
                }
                // one factorisation, W right-hand sides
                let v1: Vec<[f64; 1]> = lanes[0].iter().map(|&x| [x]).collect();
                one.factor(&ss, pat.as_ref(), &v1, [true], &mut mem);
                let mut got = rhs.clone();
                assert!(one.solve_bcast::<W>(&ss, &mut got, &mut Vec::new()));
                let mut f = SpFact::default();
                assert!(factor(&ss, &mut f, SparseColMatRef::new(pat.as_ref(), &lanes[0]), &mut mem));
                for q in 0..W {
                    let mut want: Vec<f64> = rhs.iter().map(|r| r[q]).collect();
                    solve(&ss, &f, &mut want, &mut tmp);
                    for (g, w) in got.iter().zip(&want) {
                        assert!(g[q].to_bits() == w.to_bits() || (g[q].is_nan() && w.is_nan()), "bcast W {W} n {n} seed {seed} round {round}");
                    }
                }
            }
        }
        pivots_elsewhere
    }

    #[test]
    fn batched_lanes_are_faers() {
        lanes_are_faers::<1>();
        assert!(lanes_are_faers::<4>() > 0, "no lane ever left the program");
        assert!(lanes_are_faers::<8>() > 0);
        // and the portable code
        pkt_kernels::lanes::force_portable(true);
        lanes_are_faers::<4>();
        pkt_kernels::lanes::force_portable(false);
    }
}
