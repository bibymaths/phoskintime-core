//! The sparse LU of a block above [`super::DENSE_MAX`] states when faer's symbolic analysis picks its simplicial
//! factorisation (the blocks of the G1 models do): faer's own numeric factorisation
//! (`simplicial::factorize_simplicial_numeric_lu`, the function `solvers::Lu::try_new_with_symbolic` calls for a
//! simplicial structure, with the same arguments), kept per lane and refilled in place (no allocation per
//! factorisation), and a solve that does the operations of faer's `LuRef::solve_in_place_with_conj` for one column
//! in faer's order (the row permutation; the unit lower solve, column by column, the diagonal entry first; the upper
//! solve, columns from the last, the diagonal entry last, times its reciprocal; the inverse column permutation) on
//! the factors' arrays directly: the same bits as faer's solve (`tests::solve_is_faers`), without its per-call
//! scratch allocation and indexing checks. A supernodal structure keeps faer's `solvers::Lu` (`Work::splu`).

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
}
