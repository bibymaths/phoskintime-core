//! The sparse factorisation of `J_aug` and SciPy's exact trust-region subproblem solved on it.
//!
//! # Factorisation
//!
//! `J_aug = [J diag(d); diag(diag_h)^½]` (the bounded TRF; `J diag(d)` without bounds) is put in compressed form from
//! the exact zeros of the dense Jacobian and factored by faer's supernodal sparse QR with a COLAMD column order:
//! `J_aug P = Q R`, `c = (Qᵀ f_aug)[..n]`. The symbolic analysis is kept while the nonzero pattern does not change.
//! `R` (upper triangular, the factor's column order) is kept by rows.
//!
//! # Subproblem
//!
//! SciPy's `solve_lsq_trust_region` reads the SVD only through `p(α) = -(J_augᵀ J_aug + α I)⁻¹ J_augᵀ f_aug`,
//! `‖p(α)‖` and `φ'(α) = -p(α)ᵀ (J_augᵀ J_aug + α I)⁻¹ p(α) / ‖p(α)‖` (its `phi_and_derivative`), the Gauss-Newton step
//! `p(0)` and `‖J_augᵀ f_aug‖` (`norm(s * uf)`). With `R` and `c`: `p(0) = -P R⁻¹ c`, `φ'(0) = -‖R⁻ᵀ Pᵀ p‖² / ‖p‖`,
//! `‖J_augᵀ f_aug‖ = ‖Rᵀ c‖`; for `α > 0` the sparse QR of `[R; √α I]` (natural order, symbolic once per pattern)
//! `= Q_α R_α`, `c_α = (Q_αᵀ [c; 0])[..n]`: `p(α) = -P R_α⁻¹ c_α`, `pᵀ (…)⁻¹ p = ‖R_α⁻ᵀ Pᵀ p‖²`. SciPy's control flow
//! (Gauss-Newton test, `alpha_lower`, `alpha_upper`, the iteration, the final rescale to `Δ`) is kept as it is, as on
//! the block path ([`crate::block`]). SciPy's last update can leave `α <= 0` (its `s² + α` still positive): there
//! `p(α)` comes from refinement on `RᵀR` ([`SparseFactor`] gives up, so the dense path decides, unless it settles).
//! The step is SciPy's up to rounding (no inner tolerance), not bit for bit.
//!
//! # Rank
//!
//! SciPy's `full_rank = s[-1] > EPS * m * s[0]` is decided only when certain, from rigorous bounds as on the block
//! path: `s_max <= min(‖R‖_F, (‖R‖₁ ‖R‖∞)^½)`, `1 / s_min = ‖R⁻¹‖₂ <= min(‖R⁻¹‖_F, (‖R⁻¹‖₁ ‖R⁻¹‖∞)^½)` (the columns of
//! `R⁻¹` computed, `O(n nnz(R))`). The sparse path is used only when `s_min bound > RANK_MARGIN * EPS * m * s_max
//! bound`; otherwise (and for a zero or non-finite pivot, or `m < n`, where SciPy's `full_rank` is false) that
//! iteration is dense, so rank-deficient decisions stay the dense path's (SciPy's).

use crate::block::RANK_MARGIN;
use crate::common::{norm, py_max, EPS};
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::perm::PermRef;
use faer::sparse::linalg::cholesky::supernodal::SupernodalLltRef;
use faer::sparse::linalg::qr::{self as spqr, supernodal};
use faer::sparse::linalg::colamd;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par};
use std::cell::RefCell;

/// Smallest `n` for which [`crate::Structure::Auto`] tries the sparse path first (owner 2026-12-27; the gate problems
/// have 59-132 parameters).
pub const SPARSE_MIN_N: usize = 256;

/// A compressed matrix (both orientations) and its supernodal QR, the symbolic analysis kept per pattern.
struct SpQr {
    nrows: usize,
    ncols: usize,
    ordered: bool,
    // CSC of A (pattern and values) and CSC of Aᵀ (A by rows)
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    t_ptr: Vec<usize>,
    t_idx: Vec<usize>,
    t_val: Vec<f64>,
    // the pattern of the symbolic analysis
    sym_ptr: Vec<usize>,
    sym_idx: Vec<usize>,
    perm_fwd: Vec<usize>,
    perm_inv: Vec<usize>,
    symbolic: Option<supernodal::SymbolicSupernodalQr<usize>>,
    symbolic_runs: usize,
    // numeric
    h_row_idx: Vec<usize>,
    tau_block: Vec<usize>,
    h_nrows: Vec<usize>,
    h_ncols: Vec<usize>,
    r_val: Vec<f64>,
    h_val: Vec<f64>,
    tau_val: Vec<f64>,
    mem: MemBuffer,
    /// R by rows: row `i` is `r_col[r_ptr[i]..r_ptr[i + 1]]` (its diagonal first), values `r_v`
    r_ptr: Vec<usize>,
    r_col: Vec<usize>,
    r_v: Vec<f64>,
}

impl SpQr {
    fn new(ordered: bool) -> Self {
        SpQr {
            nrows: 0,
            ncols: 0,
            ordered,
            col_ptr: vec![],
            row_idx: vec![],
            t_ptr: vec![],
            t_idx: vec![],
            t_val: vec![],
            sym_ptr: vec![],
            sym_idx: vec![],
            perm_fwd: vec![],
            perm_inv: vec![],
            symbolic: None,
            symbolic_runs: 0,
            h_row_idx: vec![],
            tau_block: vec![],
            h_nrows: vec![],
            h_ncols: vec![],
            r_val: vec![],
            h_val: vec![],
            tau_val: vec![],
            mem: MemBuffer::new(StackReq::EMPTY),
            r_ptr: vec![],
            r_col: vec![],
            r_v: vec![],
        }
    }

    /// The CSC pattern from the row-wise one in `t_ptr` / `t_idx` (rows ascending within each column).
    fn transpose_pattern(&mut self) {
        let (m, n) = (self.nrows, self.ncols);
        self.col_ptr.clear();
        self.col_ptr.resize(n + 1, 0);
        for &c in &self.t_idx {
            self.col_ptr[c + 1] += 1;
        }
        for c in 0..n {
            self.col_ptr[c + 1] += self.col_ptr[c];
        }
        self.row_idx.resize(self.t_idx.len(), 0);
        let mut next = self.col_ptr[..n].to_vec();
        for r in 0..m {
            for k in self.t_ptr[r]..self.t_ptr[r + 1] {
                let c = self.t_idx[k];
                self.row_idx[next[c]] = r;
                next[c] += 1;
            }
        }
    }

    /// Factor the matrix set in `t_ptr` / `t_idx` / `t_val` (`nrows x ncols`, by rows, columns ascending in each row).
    /// `false`: faer refused (out of memory) or the matrix has fewer rows than columns.
    fn factor(&mut self) -> bool {
        let (m, n) = (self.nrows, self.ncols);
        if m < n {
            return false;
        }
        self.transpose_pattern();
        if self.symbolic.is_none() || self.sym_ptr != self.col_ptr || self.sym_idx != self.row_idx {
            if !self.analyse() {
                return false;
            }
        }
        let symbolic = self.symbolic.as_ref().expect("symbolic");
        let h = symbolic.householder();
        let lt = symbolic.R_adjoint();
        self.h_row_idx.resize(h.len_householder_row_idx(), 0);
        let nb = h.len_householder_row_idx() + h.n_supernodes();
        self.tau_block.resize(nb, 0);
        self.h_nrows.resize(nb, 0);
        self.h_ncols.resize(nb, 0);
        self.r_val.resize(lt.len_val(), 0.0);
        self.h_val.resize(h.len_householder_val(), 0.0);
        self.tau_val.resize(h.len_tau_val(), 0.0);
        let req = supernodal::factorize_supernodal_numeric_qr_scratch::<usize, f64>(symbolic, Par::Seq, Default::default())
            .or(symbolic.apply_Q_transpose_in_place_scratch::<f64>(1, Par::Seq));
        if self.mem.len() < req.size_bytes() {
            self.mem = MemBuffer::new(req);
        }
        let at = SparseColMatRef::new(
            SymbolicSparseColMatRef::new_checked(n, m, &self.t_ptr, None, &self.t_idx),
            &self.t_val,
        );
        let perm = if self.ordered { Some(PermRef::new_checked(&self.perm_fwd, &self.perm_inv, n)) } else { None };
        supernodal::factorize_supernodal_numeric_qr(
            &mut self.h_row_idx,
            &mut self.tau_block,
            &mut self.h_nrows,
            &mut self.h_ncols,
            &mut self.r_val,
            &mut self.h_val,
            &mut self.tau_val,
            at,
            perm,
            symbolic,
            Par::Seq,
            MemStack::new(&mut self.mem),
            Default::default(),
        );
        // R by rows from Rᵀ's supernodal columns
        let l = SupernodalLltRef::<'_, usize, f64>::new(lt, &self.r_val);
        self.r_ptr.clear();
        self.r_ptr.resize(n + 1, 0);
        self.r_col.clear();
        self.r_v.clear();
        for s in 0..lt.n_supernodes() {
            let sn = l.supernode(s);
            let (start, val, pattern) = (sn.start(), sn.val(), sn.pattern());
            let size = val.ncols();
            for c in 0..size {
                for r in c..size {
                    self.r_col.push(start + r);
                    self.r_v.push(val[(r, c)]);
                }
                for (t, &i) in pattern.iter().enumerate() {
                    self.r_col.push(i);
                    self.r_v.push(val[(size + t, c)]);
                }
                self.r_ptr[start + c + 1] = self.r_col.len();
            }
        }
        true
    }

    /// The symbolic analysis of the current pattern (COLAMD order when `ordered`).
    fn analyse(&mut self) -> bool {
        let (m, n) = (self.nrows, self.ncols);
        let nnz = self.row_idx.len();
        self.symbolic = None;
        let a = SymbolicSparseColMatRef::new_checked(m, n, &self.col_ptr, None, &self.row_idx);
        let at = SymbolicSparseColMatRef::new_checked(n, m, &self.t_ptr, None, &self.t_idx);
        let req = StackReq::any_of(&[
            colamd::order_scratch::<usize>(m, n, nnz),
            spqr::col_etree_scratch::<usize>(m, n),
            spqr::postorder_scratch::<usize>(n),
            spqr::column_counts_aat_scratch::<usize>(m, n),
            supernodal::factorize_supernodal_symbolic_qr_scratch::<usize>(m, n),
        ]);
        let Ok(mut mem) = MemBuffer::try_new(req) else { return false };
        let stack = MemStack::new(&mut mem);
        self.perm_fwd.resize(n, 0);
        self.perm_inv.resize(n, 0);
        if self.ordered {
            if colamd::order(&mut self.perm_fwd, &mut self.perm_inv, a, Default::default(), stack).is_err() {
                return false;
            }
        } else {
            for k in 0..n {
                self.perm_fwd[k] = k;
                self.perm_inv[k] = k;
            }
        }
        let perm = if self.ordered { Some(PermRef::new_checked(&self.perm_fwd, &self.perm_inv, n)) } else { None };
        let mut etree_buf = vec![0usize; n];
        let mut post = vec![0usize; n];
        let mut col_counts = vec![0usize; n];
        let mut min_col = vec![0usize; m];
        let etree = spqr::col_etree::<usize>(a, perm, &mut etree_buf, stack);
        spqr::postorder(&mut post, etree, stack);
        spqr::column_counts_ata(&mut col_counts, &mut min_col, at, perm, etree, &post, stack);
        match supernodal::factorize_supernodal_symbolic_qr::<usize>(a, perm, min_col, etree, &col_counts, stack, Default::default()) {
            Ok(s) => self.symbolic = Some(s),
            Err(_) => return false,
        }
        self.symbolic_runs += 1;
        self.sym_ptr.clone_from(&self.col_ptr);
        self.sym_idx.clone_from(&self.row_idx);
        true
    }

    /// `b <- Qᵀ b` (`b` of length `nrows`).
    fn apply_qt(&mut self, b: &mut [f64]) {
        let symbolic = self.symbolic.as_ref().expect("symbolic");
        let qr = unsafe {
            supernodal::SupernodalQrRef::<'_, usize, f64>::new_unchecked(
                symbolic,
                &self.h_row_idx,
                &self.tau_block,
                &self.h_nrows,
                &self.h_ncols,
                &self.r_val,
                &self.h_val,
                &self.tau_val,
            )
        };
        let rhs = MatMut::from_column_major_slice_mut(b, self.nrows, 1);
        qr.apply_Q_transpose_in_place_with_conj(Conj::No, rhs, Par::Seq, MemStack::new(&mut self.mem));
    }

    /// The diagonal of R: all nonzero and finite.
    fn pivots_ok(&self) -> bool {
        (0..self.ncols).all(|i| {
            let p = self.r_ptr[i];
            p < self.r_ptr[i + 1] && self.r_col[p] == i && self.r_v[p] != 0.0 && self.r_v[p].is_finite()
        }) && self.r_v.iter().all(|v| v.is_finite())
    }

    /// `x <- R⁻¹ x` (rows backwards).
    fn r_solve(&self, x: &mut [f64]) {
        for i in (0..self.ncols).rev() {
            let (a, b) = (self.r_ptr[i], self.r_ptr[i + 1]);
            let mut t = x[i];
            for k in a + 1..b {
                t -= self.r_v[k] * x[self.r_col[k]];
            }
            x[i] = t / self.r_v[a];
        }
    }

    /// `x <- R⁻ᵀ x` (rows forwards, scattering).
    fn rt_solve(&self, x: &mut [f64]) {
        for i in 0..self.ncols {
            let (a, b) = (self.r_ptr[i], self.r_ptr[i + 1]);
            let xi = x[i] / self.r_v[a];
            x[i] = xi;
            for k in a + 1..b {
                x[self.r_col[k]] -= self.r_v[k] * xi;
            }
        }
    }

    /// `y = R x`.
    fn r_mul(&self, x: &[f64], y: &mut [f64]) {
        for i in 0..self.ncols {
            let mut t = 0.0;
            for k in self.r_ptr[i]..self.r_ptr[i + 1] {
                t += self.r_v[k] * x[self.r_col[k]];
            }
            y[i] = t;
        }
    }

    /// `y = Rᵀ x`.
    fn rt_mul(&self, x: &[f64], y: &mut [f64]) {
        y.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..self.ncols {
            for k in self.r_ptr[i]..self.r_ptr[i + 1] {
                y[self.r_col[k]] += self.r_v[k] * x[i];
            }
        }
    }
}

/// Scratch of the subproblem (the `α > 0` factorisations).
struct AlphaWork {
    qr: SpQr,
    b: Vec<f64>,
    x: Vec<f64>,
    pp: Vec<f64>,
    /// the stacked matrix's pattern is set for the current `R` pattern
    pattern_for: Option<(Vec<usize>, Vec<usize>)>,
    factorizations: usize,
}

/// Workspace and result of one sparse factorisation (see the module docs).
pub struct SparseFactor {
    m: usize,
    n: usize,
    augmented: bool,
    qr: SpQr,
    /// `c = (Qᵀ f_aug)[..n]`
    c: Vec<f64>,
    fa: Vec<f64>,
    tmp: Vec<f64>,
    alpha: RefCell<AlphaWork>,
    /// the full-rank certificate's bounds of the last factorisation: `(s_max bound, s_min bound)`
    pub bounds: (f64, f64),
    /// symbolic analyses of `J_aug` so far (benchmarks)
    pub symbolic_runs: usize,
}

/// Outcome of a sparse factorisation attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseOutcome {
    /// factored, full rank certain
    Factored,
    /// fewer rows than columns, or faer refused: dense
    NotPossible,
    /// a zero or non-finite pivot, or full rank not certain: dense
    NotFullRank,
}

impl SparseFactor {
    /// Workspace for an `m x n` Jacobian; `augmented`: with the diagonal block (the bounded TRF).
    pub fn new(m: usize, n: usize, augmented: bool) -> Self {
        SparseFactor {
            m,
            n,
            augmented,
            qr: SpQr::new(true),
            c: vec![0.0; n],
            fa: Vec::new(),
            tmp: vec![0.0; n],
            alpha: RefCell::new(AlphaWork {
                qr: SpQr::new(false),
                b: vec![0.0; 2 * n],
                x: vec![0.0; n],
                pp: vec![0.0; n],
                pattern_for: None,
                factorizations: 0,
            }),
            bounds: (f64::NAN, f64::NAN),
            symbolic_runs: 0,
        }
    }

    /// Factorisations of `[R; √α I]` so far (benchmarks).
    pub fn alpha_factorizations(&self) -> usize {
        self.alpha.borrow().factorizations
    }

    /// Factor `J_aug` for the row-major `m x n` Jacobian `jac` (finite), the scaling `d`, `diag_h` (`Some` exactly
    /// when augmented) and the residuals `f`.
    pub fn factor(&mut self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64]) -> SparseOutcome {
        let (m, n) = (self.m, self.n);
        if m < n {
            // SciPy's `full_rank` is false when the Jacobian has fewer rows than columns (augmented or not)
            return SparseOutcome::NotFullRank;
        }
        let q = &mut self.qr;
        q.t_ptr.clear();
        q.t_idx.clear();
        q.t_val.clear();
        q.t_ptr.push(0);
        self.fa.clear();
        for i in 0..m {
            let row = &jac[i * n..(i + 1) * n];
            for (k, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    q.t_idx.push(k);
                    q.t_val.push(v * d[k]);
                }
            }
            q.t_ptr.push(q.t_idx.len());
            self.fa.push(f[i]);
        }
        if let Some(dh) = diag_h {
            for (k, &v) in dh.iter().enumerate() {
                if v != 0.0 {
                    q.t_idx.push(k);
                    q.t_val.push(v.sqrt());
                    q.t_ptr.push(q.t_idx.len());
                    self.fa.push(0.0);
                }
            }
        }
        q.nrows = self.fa.len();
        q.ncols = n;
        if !q.factor() {
            return SparseOutcome::NotPossible;
        }
        self.symbolic_runs = q.symbolic_runs;
        if !q.pivots_ok() {
            return SparseOutcome::NotFullRank;
        }
        let mut b = std::mem::take(&mut self.fa);
        q.apply_qt(&mut b);
        self.c.copy_from_slice(&b[..n]);
        self.fa = b;
        // the full-rank certificate (module docs)
        let (s_max, s_min) = self.rank_bounds();
        self.bounds = (s_max, s_min);
        let certain = s_min.is_finite() && s_max.is_finite() && s_min > RANK_MARGIN * EPS * m as f64 * s_max;
        if !certain {
            return SparseOutcome::NotFullRank;
        }
        SparseOutcome::Factored
    }

    /// `(upper bound of s_max, lower bound of s_min)` of `R`.
    fn rank_bounds(&mut self) -> (f64, f64) {
        let q = &self.qr;
        let n = self.n;
        let (mut fro, mut one, mut inf) = (0.0f64, vec![0.0f64; n], 0.0f64);
        for i in 0..n {
            let mut row = 0.0;
            for k in q.r_ptr[i]..q.r_ptr[i + 1] {
                let v = q.r_v[k].abs();
                fro += v * v;
                row += v;
                one[q.r_col[k]] += v;
            }
            inf = inf.max(row);
        }
        let one_max = one.iter().cloned().fold(0.0, f64::max);
        let s_max = fro.sqrt().min((one_max * inf).sqrt());
        // R⁻¹ by columns (column j is zero below j)
        let (mut fro_i, mut one_i, mut inf_i) = (0.0f64, 0.0f64, vec![0.0f64; n]);
        let x = &mut self.tmp;
        for j in 0..n {
            x[..=j].iter_mut().for_each(|v| *v = 0.0);
            x[j] = 1.0;
            for i in (0..=j).rev() {
                let (a, b) = (q.r_ptr[i], q.r_ptr[i + 1]);
                let mut t = x[i];
                for k in a + 1..b {
                    let c = q.r_col[k];
                    if c <= j {
                        t -= q.r_v[k] * x[c];
                    }
                }
                x[i] = t / q.r_v[a];
            }
            let mut col = 0.0;
            for i in 0..=j {
                let v = x[i].abs();
                fro_i += v * v;
                col += v;
                inf_i[i] += v;
            }
            one_i = one_i.max(col);
        }
        let inf_i_max = inf_i.iter().cloned().fold(0.0, f64::max);
        let inv = fro_i.sqrt().min((one_i * inf_i_max).sqrt());
        (s_max, 1.0 / inv)
    }

    /// `pp <- Pᵀ p` (the factor's column order) and back.
    fn to_perm(&self, p: &[f64], pp: &mut [f64]) {
        for k in 0..self.n {
            pp[k] = p[self.qr.perm_fwd[k]];
        }
    }
    fn from_perm(&self, pp: &[f64], p: &mut [f64]) {
        for k in 0..self.n {
            p[self.qr.perm_fwd[k]] = pp[k];
        }
    }

    /// The stacked `[R; √α I]` (rows of R, then the diagonal rows) into the `α` workspace; its pattern only when R's
    /// changed.
    fn set_stacked(&self, aw: &mut AlphaWork, alpha: f64) {
        let n = self.n;
        let q = &self.qr;
        let a = &mut aw.qr;
        let same = matches!(&aw.pattern_for, Some((p, c)) if *p == q.r_ptr && *c == q.r_col);
        if !same {
            a.t_ptr.clone_from(&q.r_ptr);
            a.t_idx.clone_from(&q.r_col);
            // rows of R with their columns ascending (the diagonal is first already; the rest sorted)
            for i in 0..n {
                let (s, e) = (a.t_ptr[i], a.t_ptr[i + 1]);
                a.t_idx[s..e].sort_unstable();
            }
            for k in 0..n {
                a.t_idx.push(k);
                a.t_ptr.push(a.t_idx.len());
            }
            a.nrows = 2 * n;
            a.ncols = n;
            aw.pattern_for = Some((q.r_ptr.clone(), q.r_col.clone()));
        }
        // values in the sorted order of each row
        a.t_val.clear();
        let mut row: Vec<(usize, f64)> = Vec::new();
        for i in 0..n {
            row.clear();
            row.extend((q.r_ptr[i]..q.r_ptr[i + 1]).map(|k| (q.r_col[k], q.r_v[k])));
            row.sort_unstable_by_key(|e| e.0);
            a.t_val.extend(row.iter().map(|e| e.1));
        }
        let sa = alpha.sqrt();
        a.t_val.extend(std::iter::repeat(sa).take(n));
    }

    /// `(φ, φ')` at `α > 0` and `p(α)` into `p` (original order).
    fn phi_alpha(&self, alpha: f64, delta: f64, p: &mut [f64]) -> Option<(f64, f64)> {
        let n = self.n;
        let mut aw = self.alpha.borrow_mut();
        let aw = &mut *aw;
        self.set_stacked(aw, alpha);
        if !aw.qr.factor() || !aw.qr.pivots_ok() {
            return None;
        }
        aw.factorizations += 1;
        aw.b[..n].copy_from_slice(&self.c);
        aw.b[n..].iter_mut().for_each(|v| *v = 0.0);
        let mut b = std::mem::take(&mut aw.b);
        aw.qr.apply_qt(&mut b);
        aw.x.copy_from_slice(&b[..n]);
        aw.b = b;
        aw.qr.r_solve(&mut aw.x);
        aw.x.iter_mut().for_each(|v| *v = -*v);
        self.from_perm(&aw.x, p);
        let p_norm = norm(p);
        aw.pp.copy_from_slice(&aw.x);
        aw.qr.rt_solve(&mut aw.pp);
        let t: f64 = aw.pp.iter().map(|v| v * v).sum();
        if !p_norm.is_finite() || !t.is_finite() {
            return None;
        }
        Some((p_norm - delta, -t / p_norm))
    }

    /// `p(α) = -(RᵀR + α I)⁻¹ Rᵀ c` for `α <= 0` (permuted Gauss-Newton step `gn = -R⁻¹ c` given) into `p` (original
    /// order): `p_{k+1} = gn - α (RᵀR)⁻¹ p_k`, contracting by `|α| / s_min²`; `None` unless it settles to rounding
    /// within 100 rounds.
    fn p_nonpositive(&self, alpha: f64, gn: &[f64], p: &mut [f64]) -> Option<()> {
        let q = &self.qr;
        let mut x = gn.to_vec();
        if alpha == 0.0 {
            self.from_perm(&x, p);
            return Some(());
        }
        let mut y = vec![0.0; self.n];
        for _ in 0..100 {
            y.copy_from_slice(&x);
            q.rt_solve(&mut y);
            q.r_solve(&mut y);
            let mut change = 0.0f64;
            for k in 0..self.n {
                let v = gn[k] - alpha * y[k];
                change += (v - x[k]) * (v - x[k]);
                x[k] = v;
            }
            let xn = norm(&x);
            if !xn.is_finite() {
                return None;
            }
            if change.sqrt() <= EPS * xn {
                self.from_perm(&x, p);
                return Some(());
            }
        }
        None
    }

    /// SciPy's `solve_lsq_trust_region` on the factorisation: `p` (original order) and `(alpha, iterations)`;
    /// `None`: a factorisation of the iteration failed (the caller continues densely).
    pub fn solve_lsq_trust_region(&self, delta: f64, initial_alpha: f64, p: &mut [f64]) -> Option<(f64, usize)> {
        let n = self.n;
        let rtol = 0.01;
        let max_iter = 10;
        let q = &self.qr;
        // Gauss-Newton step (full rank is certain)
        let mut x = self.c.clone();
        q.r_solve(&mut x);
        x.iter_mut().for_each(|v| *v = -*v);
        self.from_perm(&x, p);
        let p_norm = norm(p);
        if p_norm <= delta {
            return Some((0.0, 0));
        }
        let mut rtc = vec![0.0; n];
        q.rt_mul(&self.c, &mut rtc);
        let mut alpha_upper = norm(&rtc) / delta;
        let mut alpha_lower = {
            let mut z = x.clone();
            q.rt_solve(&mut z);
            let t: f64 = z.iter().map(|v| v * v).sum();
            let (phi, phi_prime) = (p_norm - delta, -t / p_norm);
            -phi / phi_prime
        };
        let mut alpha = initial_alpha;
        let mut it = 0;
        for it_ in 0..max_iter {
            it = it_;
            if alpha < alpha_lower || alpha > alpha_upper {
                alpha = py_max(0.001 * alpha_upper, (alpha_lower * alpha_upper).sqrt());
            }
            let (phi, phi_prime) = self.phi_alpha(alpha, delta, p)?;
            if phi < 0.0 {
                alpha_upper = alpha;
            }
            let ratio = phi / phi_prime;
            alpha_lower = py_max(alpha_lower, alpha - ratio);
            alpha -= (phi + delta) * ratio / delta;
            if phi.abs() < rtol * delta {
                break;
            }
        }
        if alpha > 0.0 {
            self.phi_alpha(alpha, delta, p)?;
        } else {
            // SciPy's last update can leave `alpha <= 0` (its `s**2 + alpha` stays positive): `p(alpha)` from the
            // Gauss-Newton step `x` by refinement on `RᵀR`
            self.p_nonpositive(alpha, &x, p)?;
        }
        let scale = delta / norm(p);
        p.iter_mut().for_each(|v| *v *= scale);
        Some((alpha, it + 1))
    }

    /// `‖J_aug p‖²` as `‖R Pᵀ p‖²`.
    pub fn model_sq(&self, p: &[f64]) -> f64 {
        let n = self.n;
        let (mut pp, mut y) = (vec![0.0; n], vec![0.0; n]);
        self.to_perm(p, &mut pp);
        self.qr.r_mul(&pp, &mut y);
        y.iter().map(|v| v * v).sum()
    }

    /// `(J_aug p)ᵀ (J_aug q)` as `(R Pᵀ p)ᵀ (R Pᵀ q)`.
    pub fn model_dot(&self, p: &[f64], q: &[f64]) -> f64 {
        let n = self.n;
        let (mut pp, mut y1, mut y2) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        self.to_perm(p, &mut pp);
        self.qr.r_mul(&pp, &mut y1);
        self.to_perm(q, &mut pp);
        self.qr.r_mul(&pp, &mut y2);
        y1.iter().zip(&y2).map(|(a, b)| a * b).sum()
    }

    /// Whether the workspace is augmented.
    pub fn augmented(&self) -> bool {
        self.augmented
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn r_reproduces_normal_matrix() {
        let (m, n) = (9usize, 4usize);
        let mut j = vec![0.0; m * n];
        let mut s = 1u64;
        for i in 0..m {
            for k in 0..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                if (s >> 60) < 9 || k == i % n {
                    j[i * n + k] = ((s >> 11) as f64 / (1u64 << 53) as f64) - 0.3;
                }
            }
        }
        let mut sp = SparseFactor::new(m, n, false);
        let out = sp.factor(&j, &vec![1.0; n], None, &vec![1.0; m]);
        let q = &sp.qr;
        eprintln!("out {out:?} perm {:?} r_ptr {:?} r_col {:?} r_v {:?}", q.perm_fwd, q.r_ptr, q.r_col, q.r_v);
        // R dense
        let mut r = vec![0.0; n * n];
        for i in 0..n {
            for k in q.r_ptr[i]..q.r_ptr[i + 1] {
                r[i * n + q.r_col[k]] = q.r_v[k];
            }
        }
        for a in 0..n {
            for b in 0..n {
                let rtr: f64 = (0..n).map(|i| r[i * n + a] * r[i * n + b]).sum();
                let (ca, cb) = (q.perm_fwd[a], q.perm_fwd[b]);
                let ata: f64 = (0..m).map(|i| j[i * n + ca] * j[i * n + cb]).sum();
                assert!((rtr - ata).abs() < 1e-12, "({a},{b}) {rtr} vs {ata}");
            }
        }
    }
}
