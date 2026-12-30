//! The factorisation of TRF's trust-region model: the singular values `s`, the right singular vectors `V` and
//! `uf = Uᵀ f_aug` of the augmented, scaled Jacobian
//!
//! ```text
//!     J_aug = [ J diag(d)          ]      f_aug = [ f ]
//!             [ diag(diag_h ^ 0.5) ]              [ 0 ]
//! ```
//!
//! (SciPy's `svd(J_augmented, full_matrices=False)` and `U.T.dot(f_augmented)`; without bounds there is no
//! diagonal block and `J_aug = J diag(d)`), without forming `U`:
//!
//! 1. the rows of `J_aug` are sorted by their first nonzero column (a counting sort; zero rows are dropped, they
//!    change neither `R` nor the first `n` entries of `Qᵀ f_aug`), and the diagonal row of column `j` is placed
//!    after the rows that start in column `j`. The matrix is then a staircase: the rows below the last one that
//!    starts in a column `<= k` are zero in column `k`;
//! 2. Householder QR of the sorted matrix (column-major), each reflector applied to `f_aug` as it is made, so
//!    `Qᵀ f_aug` is formed and `Q` is not. Reflector `k` spans rows `k .. e_k` only, where `e_k` is the end of the
//!    rows that can be nonzero in column `k` (the staircase plus the fill of earlier reflectors), and it is applied
//!    only to the columns whose possibly nonzero rows meet that range;
//! 3. the SVD of the `k x n` triangle `R = U_R S V_Rᵀ` ([`pkt_linalg::svd`], fixed order), so `s = S`, `V = V_R`,
//!    `uf = U_Rᵀ (Qᵀ f_aug)[..k]`.
//!
//! With [`Structure::Auto`] (or [`Structure::Forced`]) a block-angular `J_aug` is factored on its structure instead
//! ([`crate::block`]: block QRs and per-block Jacobi SVDs, no SVD of `R`) whenever that is worth it and full rank is
//! certain; otherwise the factorisation is the dense one above, unchanged.
//!
//! The diagonal block is part of the staircase (its row `j` has one nonzero, in column `j`), so it costs each later
//! reflector one row: about `2 n³ / 3` flops for all of them, where folding it into `R` with plane rotations costs
//! about `n³`. `R` is kept: the quadratic model `‖J_aug p‖²` of the trust-region step is `‖R p‖²`
//! (`R_augᵀ R_aug = J_hᵀ J_h + diag(diag_h)`), `O(n²)` instead of `O(m n)`.

use crate::block::{BlockFactor, Outcome};
use crate::sparse::{SparseFactor, SparseOutcome};
use crate::kernels;
use crate::Structure;
use pkt_linalg::svd::jacobi_svd;

/// Largest entry of `R` outside `SVD_MIN..=SVD_MAX` (`2^∓400`): `R` is rescaled for the SVD.
const SVD_MIN: f64 = f64::from_bits((1023 - 400) << 52);
const SVD_MAX: f64 = f64::from_bits((1023 + 400) << 52);

/// Why a factorisation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactorError {
    /// the Jacobian or the scaling has a non-finite entry (SciPy's `svd` refuses such a matrix)
    NonFinite,
    /// the SVD of the triangle did not converge
    NoConvergence,
}

/// Workspace and result of one factorisation (sized once for an `m x n` Jacobian; see the module docs).
pub struct AugFactor {
    m: usize,
    n: usize,
    augmented: bool,
    /// number of singular values: `n` when augmented, else `min(m, n)`
    k: usize,
    // results
    s: Vec<f64>,
    /// `n x k` column-major
    v: Vec<f64>,
    uf: Vec<f64>,
    /// `k x n`, row-major, upper trapezoidal
    r: Vec<f64>,
    // workspace
    a: Vec<f64>,
    qtf: Vec<f64>,
    lead: Vec<usize>,
    pos: Vec<usize>,
    start: Vec<usize>,
    next: Vec<usize>,
    first: Vec<usize>,
    last: Vec<usize>,
    active: Vec<usize>,
    c: Vec<f64>,
    /// the SVD's workspace: `R` column-major, its right singular vectors, their singular values and order
    ua: Vec<f64>,
    vv: Vec<f64>,
    sd: Vec<f64>,
    order: Vec<usize>,
    rows: usize,
    /// multiply-adds of the last QR (reflector applications), for benchmarks
    pub qr_flops: u64,
    // the structured path
    structure: Structure,
    blk: Option<Box<BlockFactor>>,
    structured: bool,
    // the sparse path
    sp: Option<Box<SparseFactor>>,
    sparse: bool,
    outcome: Option<Outcome>,
    dense_ready: bool,
    /// [`Self::sort_rows_by_size`]: the rows' order and their largest scaled entries
    row_sort: bool,
    by_size: Vec<usize>,
    size: Vec<f64>,
}

impl AugFactor {
    /// Workspace for an `m x n` Jacobian; `augmented`: with the diagonal block (the bounded TRF). Always the dense
    /// factorisation ([`Structure::Dense`]).
    pub fn new(m: usize, n: usize, augmented: bool) -> Self {
        Self::with_structure(m, n, augmented, Structure::Dense)
    }

    /// Workspace for an `m x n` Jacobian with the given structure choice. The dense workspace is allocated at the
    /// first dense factorisation (immediately for [`Structure::Dense`]).
    pub fn with_structure(m: usize, n: usize, augmented: bool, structure: Structure) -> Self {
        let k = if augmented { n } else { m.min(n) };
        let mut fac = AugFactor {
            m,
            n,
            augmented,
            k,
            s: Vec::new(),
            v: Vec::new(),
            uf: Vec::new(),
            r: Vec::new(),
            a: Vec::new(),
            qtf: Vec::new(),
            lead: Vec::new(),
            pos: Vec::new(),
            start: Vec::new(),
            next: Vec::new(),
            first: Vec::new(),
            last: Vec::new(),
            active: Vec::new(),
            c: Vec::new(),
            ua: Vec::new(),
            vv: Vec::new(),
            sd: Vec::new(),
            order: Vec::new(),
            rows: 0,
            qr_flops: 0,
            structure,
            blk: None,
            structured: false,
            sp: None,
            sparse: false,
            outcome: None,
            dense_ready: false,
            row_sort: false,
            by_size: Vec::new(),
            size: Vec::new(),
        };
        if structure == Structure::Dense {
            fac.alloc_dense();
        }
        fac
    }

    /// Dense factorisations place `J`'s rows of one leading column by decreasing largest `|J_ij d_j|` (ties in row
    /// order) instead of row order; the diagonal block's row stays after them. Householder QR in row order loses
    /// accuracy where rows differ by many orders of magnitude and `f` is large on the small ones, which is what a
    /// robust loss makes of an outlier (its row is scaled by `sqrt(eps)`, its residual by the inverse). The
    /// least-squares model is the same.
    pub fn sort_rows_by_size(&mut self) {
        self.row_sort = true;
    }

    /// The dense workspace (sized once).
    fn alloc_dense(&mut self) {
        if self.dense_ready {
            return;
        }
        self.dense_ready = true;
        let (m, n, k) = (self.m, self.n, self.k);
        let max_rows = m + if self.augmented { n } else { 0 };
        self.s = vec![0.0; k];
        self.v = vec![0.0; n * k];
        self.uf = vec![0.0; k];
        self.r = vec![0.0; k * n];
        self.a = vec![0.0; max_rows * n];
        self.qtf = vec![0.0; max_rows];
        self.lead = vec![0; m];
        self.pos = vec![0; m];
        self.start = vec![0; n + 2];
        self.next = vec![0; n + 1];
        self.first = vec![0; n];
        self.last = vec![0; n];
        self.active = Vec::with_capacity(n);
        self.c = vec![0.0; k];
        self.ua = vec![0.0; k * n];
        self.vv = vec![0.0; n * n];
        self.sd = vec![0.0; n];
        self.order = (0..n).collect();
    }

    /// The structure choice.
    pub fn structure(&self) -> Structure {
        self.structure
    }
    /// Whether the last factorisation is the structured one ([`crate::block`]); the accessors [`Self::s`],
    /// [`Self::v_col`], [`Self::uf`], [`Self::r_row`] and [`Self::rows`] describe the last dense factorisation.
    pub fn is_structured(&self) -> bool {
        self.structured
    }
    /// Whether the last factorisation is the sparse one ([`crate::sparse`]).
    pub fn is_sparse(&self) -> bool {
        self.sparse
    }
    /// The sparse workspace and result (after a sparse attempt).
    pub fn sparse(&self) -> Option<&SparseFactor> {
        self.sp.as_deref()
    }
    /// The last factorisation's kind: 0 dense, 1 structured, 2 sparse (`Solution`'s counts).
    pub fn path_index(&self) -> usize {
        if self.sparse {
            2
        } else {
            self.structured as usize
        }
    }
    /// The structured workspace and result (after a structured attempt).
    pub fn block(&self) -> Option<&BlockFactor> {
        self.blk.as_deref()
    }
    /// What the last structured attempt gave (`None`: none made, [`Structure::Dense`]).
    pub fn outcome(&self) -> Option<Outcome> {
        self.outcome
    }

    /// Number of singular values (`n` with the diagonal block, else `min(m, n)`).
    pub fn k(&self) -> usize {
        self.k
    }
    /// Singular values, non-increasing.
    pub fn s(&self) -> &[f64] {
        &self.s
    }
    /// Column `i` of `V` (the right singular vector of `s[i]`).
    pub fn v_col(&self, i: usize) -> &[f64] {
        &self.v[i * self.n..(i + 1) * self.n]
    }
    /// `Uᵀ f_aug`.
    pub fn uf(&self) -> &[f64] {
        &self.uf
    }
    /// Row `i` of `R` (all `n` columns; entries left of the diagonal are zero).
    pub fn r_row(&self, i: usize) -> &[f64] {
        &self.r[i * self.n..(i + 1) * self.n]
    }
    /// Rows of the sorted matrix the last QR worked on (zero rows dropped).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// `‖J_aug p‖²` as `‖R p‖²`.
    pub fn model_sq(&self, p: &[f64]) -> f64 {
        if self.structured {
            return self.blk.as_ref().expect("structured").model_sq(p);
        }
        if self.sparse {
            return self.sp.as_ref().expect("sparse").model_sq(p);
        }
        let n = self.n;
        let mut q = 0.0;
        for i in 0..self.k {
            let row = &self.r[i * n + i..(i + 1) * n];
            let t = kernels::dot(row, &p[i..]);
            q += t * t;
        }
        q
    }

    /// `(J_aug p)ᵀ (J_aug q)` as `(R p)ᵀ (R q)`.
    pub fn model_dot(&self, p: &[f64], q: &[f64]) -> f64 {
        if self.structured {
            return self.blk.as_ref().expect("structured").model_dot(p, q);
        }
        if self.sparse {
            return self.sp.as_ref().expect("sparse").model_dot(p, q);
        }
        let n = self.n;
        let mut acc = 0.0;
        for i in 0..self.k {
            let row = &self.r[i * n + i..(i + 1) * n];
            acc += kernels::dot(row, &p[i..]) * kernels::dot(row, &q[i..]);
        }
        acc
    }

    /// Factor `J_aug` for the row-major `m x n` Jacobian `jac`, the column scaling `d`, the diagonal `diag_h`
    /// (`Some` exactly when the workspace is augmented; entries `>= 0`) and the residuals `f`: on the block structure
    /// when the structure choice allows it and the attempt succeeds ([`Self::is_structured`]), else densely.
    pub fn factor(&mut self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64]) -> Result<(), FactorError> {
        if self.structure == Structure::Dense {
            self.check(jac, d, diag_h, f, true)?;
            return self.dense(jac, d, diag_h, f);
        }
        let sparse_first = self.structure == Structure::Sparse
            || self.structure == Structure::Auto && self.n >= crate::sparse::SPARSE_MIN_N;
        if sparse_first {
            self.check(jac, d, diag_h, f, true)?;
            let (m, n, aug) = (self.m, self.n, self.augmented);
            let sp = self.sp.get_or_insert_with(|| Box::new(SparseFactor::new(m, n, aug)));
            if sp.factor(jac, d, diag_h, f) == SparseOutcome::Factored {
                self.structured = false;
                self.sparse = true;
                return Ok(());
            }
            if self.structure == Structure::Sparse {
                return self.dense(jac, d, diag_h, f);
            }
            // `auto`: on to the block structure or the dense path
        }
        if self.structure == Structure::Auto && self.n < crate::block::AUTO_MIN_N {
            // too small to be worth it whatever the structure: skip the detection
            self.check(jac, d, diag_h, f, true)?;
            self.outcome = Some(Outcome::NotWorth);
            return self.dense(jac, d, diag_h, f);
        }
        // the structured attempt checks `jac` while reading it
        self.check(jac, d, diag_h, f, false)?;
        let (m, n, aug) = (self.m, self.n, self.augmented);
        let blk = self.blk.get_or_insert_with(|| Box::new(BlockFactor::new(m, n, aug)));
        let o = blk.factor(jac, d, diag_h, f, self.structure == Structure::Forced);
        self.outcome = Some(o);
        match o {
            Outcome::Structured => {
                self.structured = true;
                self.sparse = false;
                Ok(())
            }
            Outcome::NonFiniteInput => {
                self.structured = false;
                self.sparse = false;
                Err(FactorError::NonFinite)
            }
            _ => self.dense(jac, d, diag_h, f),
        }
    }

    /// [`Self::factor`] with the dense factorisation whatever the structure choice.
    pub fn factor_dense(&mut self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64]) -> Result<(), FactorError> {
        self.check(jac, d, diag_h, f, true)?;
        self.dense(jac, d, diag_h, f)
    }

    /// Shapes, and finite inputs (`jac` only if `with_jac`).
    fn check(&self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64], with_jac: bool) -> Result<(), FactorError> {
        let (m, n) = (self.m, self.n);
        assert_eq!(jac.len(), m * n);
        assert_eq!(d.len(), n);
        assert_eq!(f.len(), m);
        assert_eq!(diag_h.is_some(), self.augmented, "diag_h must be given exactly for an augmented workspace");
        if with_jac && !jac.iter().all(|v| v.is_finite()) || !d.iter().all(|v| v.is_finite()) {
            return Err(FactorError::NonFinite);
        }
        if let Some(dh) = diag_h {
            if !dh.iter().all(|v| v.is_finite()) {
                return Err(FactorError::NonFinite);
            }
        }
        Ok(())
    }

    /// The dense factorisation (module docs), inputs checked.
    fn dense(&mut self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64]) -> Result<(), FactorError> {
        self.structured = false;
        self.sparse = false;
        self.alloc_dense();
        let (m, n) = (self.m, self.n);

        // 1. leading column of each row of J diag(d) (n: zero row), counting sort with the diagonal rows
        let start = &mut self.start;
        start.iter_mut().for_each(|c| *c = 0);
        for i in 0..m {
            let row = &jac[i * n..(i + 1) * n];
            let l = (0..n).find(|&j| row[j] * d[j] != 0.0).unwrap_or(n);
            self.lead[i] = l;
            start[l + 1] += 1;
        }
        if let Some(dh) = diag_h {
            for j in 0..n {
                if dh[j].sqrt() != 0.0 {
                    start[j + 1] += 1;
                }
            }
        }
        // start[l] = first position of the rows that lead in column l
        for l in 0..=n {
            start[l + 1] += start[l];
        }
        let rows = start[n]; // zero rows (lead n) come after and are dropped
        self.rows = rows;
        // positions: J rows in their order, then the diagonal row, per leading column
        let next = &mut self.next;
        next.copy_from_slice(&start[..n + 1]);
        if self.row_sort {
            self.size.clear();
            self.size.extend(jac.chunks_exact(n).map(|row| row.iter().zip(d).fold(0.0f64, |a, (v, d)| a.max((v * d).abs()))));
            self.by_size.clear();
            self.by_size.extend(0..m);
            let size = &self.size;
            self.by_size.sort_unstable_by(|&a, &b| size[b].total_cmp(&size[a]).then(a.cmp(&b)));
        }
        for q in 0..m {
            let i = if self.row_sort { self.by_size[q] } else { q };
            let l = self.lead[i];
            self.pos[i] = if l < n { next[l] } else { usize::MAX };
            if l < n {
                next[l] += 1;
            }
        }

        // 2. fill the column-major sorted matrix and the right-hand side
        let a = &mut self.a[..rows * n];
        a.iter_mut().for_each(|v| *v = 0.0);
        let qtf = &mut self.qtf[..rows];
        self.first.iter_mut().for_each(|v| *v = usize::MAX);
        self.last.iter_mut().for_each(|v| *v = 0);
        for i in 0..m {
            let p = self.pos[i];
            if p == usize::MAX {
                continue;
            }
            qtf[p] = f[i];
            let row = &jac[i * n..(i + 1) * n];
            for j in self.lead[i]..n {
                let val = row[j] * d[j];
                if val != 0.0 {
                    a[j * rows + p] = val;
                    self.first[j] = self.first[j].min(p);
                    self.last[j] = self.last[j].max(p + 1);
                }
            }
        }
        if let Some(dh) = diag_h {
            for j in 0..n {
                let val = dh[j].sqrt();
                if val != 0.0 {
                    let p = next[j];
                    qtf[p] = 0.0;
                    a[j * rows + p] = val;
                    self.first[j] = self.first[j].min(p);
                    self.last[j] = self.last[j].max(p + 1);
                }
            }
        }

        // 3. Householder QR over the staircase
        let kmax = rows.min(n);
        let mut end = 0usize;
        let mut flops = 0u64;
        for k in 0..kmax {
            let e = end.max(self.last[k]).max(k + 1).min(rows);
            end = e;
            let (left, right) = a.split_at_mut((k + 1) * rows);
            let vk = &mut left[k * rows + k..k * rows + e];
            let (beta, tau) = householder(vk);
            if tau != 0.0 {
                vk[0] = 1.0;
                let vk: &[f64] = vk;
                self.active.clear();
                for j in (k + 1)..n {
                    if self.first[j] < e && self.last[j] > k {
                        self.active.push(j);
                    }
                }
                flops += 2 * (self.active.len() as u64 + 1) * (e - k) as u64;
                apply_reflector(vk, tau, right, rows, k, e, &self.active, n - k - 1);
                // right-hand side
                let w = kernels::dot(vk, &qtf[k..e]);
                kernels::axpy(-tau * w, vk, &mut qtf[k..e]);
                for &j in &self.active {
                    self.first[j] = self.first[j].min(k);
                    self.last[j] = self.last[j].max(e);
                }
            }
            left[k * rows + k] = beta;
        }
        self.qr_flops = flops;

        // 4. R (k x n, row-major; zero rows below the rank of the sorted matrix) and the right-hand side
        let kk = self.k;
        self.r.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..kmax.min(kk) {
            for j in i..n {
                self.r[i * n + j] = a[j * rows + i];
            }
        }
        for i in 0..kk {
            self.c[i] = if i < kmax { qtf[i] } else { 0.0 };
        }

        // 5. SVD of R: the one-sided Jacobi of pkt-linalg (the same bits on every target) on R's columns. It squares
        // entries, so an R far from 1 is scaled by a power of two (exact) and the singular values are scaled back
        let mx = self.r.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let exp = if mx > 0.0 && mx.is_finite() && !(SVD_MIN..=SVD_MAX).contains(&mx) {
            (libm::log2(mx).floor() as i32).clamp(-1022, 1022)
        } else {
            0
        };
        let down = 2f64.powi(-exp);
        let up = 2f64.powi(exp);
        // the columns the Jacobi rotates: R's (`n` of length `kk = n`). A wide R (`kk < n`: no bounds and `m < n`)
        // has `n - kk` dependent columns whose rounding noise would stay in the decomposition: there R^T = Q T by
        // Householder (R's rows are R^T's columns), and the columns rotated are those of T^T
        let wide = kk < n;
        let cols = if wide { kk } else { n };
        let (h, taus) = if wide { self.lq(down) } else { (Vec::new(), Vec::new()) };
        for i in 0..kk {
            if wide {
                for j in 0..kk {
                    self.ua[j * kk + i] = if j <= i { h[i * n + j] } else { 0.0 };
                }
            } else {
                for j in 0..n {
                    self.ua[j * kk + i] = self.r[i * n + j] * down;
                }
            }
        }
        let (ua, vv) = (&mut self.ua[..kk * cols], &mut self.vv[..cols * cols]);
        if !jacobi_svd(kk, cols, ua, vv, kernels::dot, kernels::rot) {
            return Err(FactorError::NoConvergence);
        }
        for j in 0..cols {
            self.sd[j] = kernels::nrm2(&ua[j * kk..(j + 1) * kk]);
            self.order[j] = j;
        }
        // decreasing, equal values in column order
        let sd = &self.sd;
        self.order[..cols].sort_by(|&a, &b| sd[b].total_cmp(&sd[a]).then(a.cmp(&b)));
        for i in 0..kk {
            let j = self.order[i];
            let s = self.sd[j];
            self.s[i] = s * up;
            let col = &ua[j * kk..(j + 1) * kk];
            let rot = &vv[j * cols..(j + 1) * cols];
            self.uf[i] = if s > 0.0 { kernels::dot(col, &self.c) / s } else { 0.0 };
            let out = &mut self.v[i * n..(i + 1) * n];
            out.fill(0.0);
            out[..cols].copy_from_slice(rot);
            if wide {
                // T^T = U S V^T, so R = U S (Q V)^T: the right singular vector is Q V_j
                for k in (0..kk).rev() {
                    reflect(&h[k * n + k + 1..(k + 1) * n], taus[k], &mut out[k..]);
                }
            }
        }
        Ok(())
    }

    /// `R^T = Q T` for a wide `R` (`k < n`), scaled by `down`, by Householder: `T`'s column `j` is left in the first
    /// `j + 1` entries of row `j` of the returned `k x n` array, reflector `j`'s `v` after them; and the `tau`s.
    fn lq(&self, down: f64) -> (Vec<f64>, Vec<f64>) {
        let (n, k) = (self.n, self.k);
        let mut h: Vec<f64> = self.r[..k * n].iter().map(|v| v * down).collect();
        let mut taus = Vec::with_capacity(k);
        for j in 0..k {
            let (head, tail) = h.split_at_mut((j + 1) * n);
            let col = &mut head[j * n + j..];
            let (beta, tau) = householder(col);
            for other in tail.chunks_exact_mut(n) {
                reflect(&col[1..], tau, &mut other[j..]);
            }
            col[0] = beta;
            taus.push(tau);
        }
        (h, taus)
    }
}

/// `x <- (I - tau v v^T) x` for `v = [1, tail]`.
fn reflect(tail: &[f64], tau: f64, x: &mut [f64]) {
    let w = tau * (x[0] + kernels::dot(tail, &x[1..]));
    x[0] -= w;
    kernels::axpy(-w, tail, &mut x[1..]);
}

/// A Householder reflector `H = I - tau v vᵀ` with `H x = beta e_1` (LAPACK's `dlarfg`): on return `x[1..]` holds
/// `v[1..]` (`v[0] = 1`); returns `(beta, tau)`. `tau = 0` (H = I) when `x[1..]` is zero.
pub(crate) fn householder(x: &mut [f64]) -> (f64, f64) {
    let alpha = x[0];
    if x.len() == 1 {
        return (alpha, 0.0);
    }
    let xnorm = kernels::nrm2(&x[1..]);
    if xnorm == 0.0 {
        return (alpha, 0.0);
    }
    let mut alpha = alpha;
    let mut beta = -libm::hypot(alpha, xnorm).copysign(alpha);
    let safmin = f64::MIN_POSITIVE / f64::EPSILON;
    let mut knt = 0;
    if beta.abs() < safmin {
        // xnorm and beta may be inaccurate: scale x up (LAPACK's loop)
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            kernels::scal(rsafmn, &mut x[1..]);
            beta *= rsafmn;
            alpha *= rsafmn;
            if beta.abs() >= safmin || knt >= 20 {
                break;
            }
        }
        let xnorm = kernels::nrm2(&x[1..]);
        beta = -libm::hypot(alpha, xnorm).copysign(alpha);
    }
    let tau = (beta - alpha) / beta;
    kernels::scal(1.0 / (alpha - beta), &mut x[1..]);
    for _ in 0..knt {
        beta *= safmin;
    }
    (beta, tau)
}

/// Apply `H = I - tau v vᵀ` (v over rows `k .. e`) to the columns `cols` of the trailing matrix `right` (columns
/// `k + 1 ..`, `rows` per column), four columns per pass over `v`.
#[allow(clippy::too_many_arguments)]
fn apply_reflector(v: &[f64], tau: f64, right: &mut [f64], rows: usize, k: usize, e: usize, cols: &[usize], ntrail: usize) {
    debug_assert_eq!(right.len(), ntrail * rows);
    let base = k + 1;
    let mut q = 0;
    let ptr = right.as_mut_ptr();
    while q + 4 <= cols.len() {
        // SAFETY: the four columns are distinct (cols is strictly increasing) and inside `right`
        let c: [&mut [f64]; 4] = std::array::from_fn(|t| unsafe {
            let j = cols[q + t] - base;
            std::slice::from_raw_parts_mut(ptr.add(j * rows + k), e - k)
        });
        let w = kernels::dot4(v, [&*c[0], &*c[1], &*c[2], &*c[3]]);
        kernels::axpy4([-tau * w[0], -tau * w[1], -tau * w[2], -tau * w[3]], v, c);
        q += 4;
    }
    while q < cols.len() {
        let j = cols[q] - base;
        let col = &mut right[j * rows + k..j * rows + e];
        let w = kernels::dot(v, col);
        kernels::axpy(-tau * w, v, col);
        q += 1;
    }
}
