//! The structured factorisation of a block-angular `J_aug` and SciPy's trust-region subproblem solved on it.
//!
//! # Structure
//!
//! From the exact zeros of `J diag(d)` (per factorisation, `O(m n)` to read the dense Jacobian, then `O(nnz)` per
//! round): columns that share a nonzero row are linked, and the connected components are the blocks. While the
//! largest block has more than [`MAX_BLOCK`] columns, the column with the most nonzeros in it becomes *global*
//! (columns that bridge blocks are the dense ones). The structure is given up (dense path) when the global set
//! exceeds [`MAX_GLOBAL`] or half the columns. A row of `J` belongs to the block of its local nonzeros (all in one
//! block by construction) or, if it has only global nonzeros, to the global part; zero rows are dropped (as in the
//! dense path). The Coleman-Li diagonal row of a column belongs to that column's block, of a global column to the
//! global part. With the columns ordered block by block and the global ones last:
//!
//! ```text
//!     R = [ blockdiag(R_ii)  S    ]      c = [ c_L ]      R_ii = U_i Σ_i V_iᵀ  (b_i x b_i)
//!         [ 0                R_GG ]          [ c_G ]
//! ```
//!
//! 1. per block, a Householder QR of its rows over `[local | global | f]` gives `R_ii`, `S_i`, `c_i` and leftover
//!    rows over `[global | f]`;
//! 2. those leftover rows, the global-only rows and the global diagonal rows are stacked and factored: `R_GG`, `c_G`;
//! 3. each `R_ii` is decomposed by one-sided Jacobi ([`crate::jacobi`]), four blocks per batch (blocks sorted by size);
//!    `W = Uᵀ S`, `h = Uᵀ c_L`.
//!
//! `Rᵀ R = J_augᵀ J_aug` and `Rᵀ c = J_augᵀ f_aug`, the two quantities SciPy's subproblem depends on.
//!
//! # Subproblem
//!
//! SciPy's `solve_lsq_trust_region` needs, for `α >= 0`, `p(α) = -(RᵀR + α I)⁻¹ Rᵀ c`, `φ(α) = ‖p(α)‖ - Δ` and
//! `φ'(α) = -p(α)ᵀ (RᵀR + α I)⁻¹ p(α) / ‖p(α)‖` (what its `phi_and_derivative` computes from the SVD). With
//! `q = Vᵀ p_L` (local SVD coordinates), `p(α)` minimises `‖R p + c‖² + α ‖p‖²`; per local coordinate
//! `(σ_j q_j + e_j)² + α q_j²` with `e = W p_G + h`, minimal at `q_j = -σ_j e_j / (σ_j² + α)` with value
//! `λ_j e_j²`, `λ_j = α / (σ_j² + α)`. So `p_G` solves the small least-squares problem
//!
//! ```text
//!     min ‖ [ Λ^½ W ; R_GG ; √α I ] p_G + [ Λ^½ h ; c_G ; 0 ] ‖²
//! ```
//!
//! (normal matrix `M = Wᵀ Λ W + R_GGᵀ R_GG + α I`, the Schur complement of the local block), solved by a Householder
//! QR `M = Tᵀ T` (never forming `M`), then `q` by the diagonal formula. For `φ'`, `x = (RᵀR + α I)⁻¹ p` is
//! `x_G = M⁻¹ (p_G - Wᵀ Σ (Σ² + α)⁻¹ q)`, `y = (Σ² + α)⁻¹ (q - Σ W x_G)` (`x_L = V y`) and `pᵀ x = qᵀ y + p_Gᵀ x_G`.
//! At `α = 0` (the Gauss-Newton step) `p = -R⁻¹ c`: `p_G = -R_GG⁻¹ c_G`, `q_j = -e_j / σ_j`, and
//! `pᵀ (RᵀR)⁻¹ p = ‖R⁻ᵀ p‖² = ‖Σ⁻¹ q‖² + ‖R_GG⁻ᵀ (p_G - Wᵀ Σ⁻¹ q)‖²`. `‖Rᵀ c‖` (SciPy's `norm(s * uf)`) is
//! `‖[Σ h ; Wᵀ h + R_GGᵀ c_G]‖`. SciPy's control flow (Gauss-Newton test, `alpha_lower`, `alpha_upper`, the initial
//! `alpha`, the iteration, the final rescale to `Δ`) is kept as it is.
//!
//! # Rank
//!
//! SciPy decides `full_rank = s[-1] > EPS * m * s[0]` (`m` the Jacobian's rows; false when `m < n`). The structured
//! path is used only when full rank is certain from rigorous bounds: for block upper-triangular `[[A, B], [0, C]]`
//! the spectral norm is at most that of `[[‖A‖, ‖B‖], [0, ‖C‖]]`; with `‖D‖ = max σ`, `‖D⁻¹‖ = 1 / min σ` (the
//! block SVDs), `‖X‖ <= ‖XᵀX‖_F^½` for `S`, `R_GG`, `R_GG⁻¹` and `X = Σ⁻¹ W R_GG⁻¹` (`D⁻¹ S R_GG⁻¹` in `U`
//! coordinates): `s_max <= ‖[[‖D‖, ‖S‖], [0, ‖R_GG‖]]‖`, `1 / s_min = ‖R⁻¹‖ <= ‖[[‖D⁻¹‖, ‖X‖], [0, ‖R_GG⁻¹‖]]‖`.
//! The structured path requires `s_min bound > RANK_MARGIN * EPS * m * s_max bound` (margin [`RANK_MARGIN`] for the
//! rounding of both factorisations); otherwise that iteration uses the dense path, so rank-deficient decisions are
//! the dense path's (SciPy's).

use crate::common::{norm, py_max, EPS};
use crate::factor::householder;
use crate::jacobi::{self, LANES};
use crate::kernels::{axpy, dot, nrm2};
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Largest block of local columns.
pub const MAX_BLOCK: usize = 64;
/// Largest number of global columns (and at most half the columns).
pub const MAX_GLOBAL: usize = 64;
/// Safety factor of the full-rank certificate over SciPy's threshold `EPS * m * s[0]`.
pub const RANK_MARGIN: f64 = 64.0;
/// Smallest `n` for which [`crate::Structure::Auto`] considers the structured path.
pub const AUTO_MIN_N: usize = 32;

/// Testing hook (0 = off): every k-th structured subproblem solve of the process gives up, so the iteration's
/// fallback to the dense factorisation can be tested (`tests/structured_fallback.rs`). Not for use otherwise.
#[doc(hidden)]
pub static GIVE_UP_EVERY: AtomicUsize = AtomicUsize::new(0);
static SOLVES: AtomicUsize = AtomicUsize::new(0);

const ZERO_ROW: usize = usize::MAX;
const GLOBAL_ROW: usize = usize::MAX - 1;

/// Outcome of a structured factorisation attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    /// factored on the block structure, full rank certain
    Structured,
    /// no structure worth it (or `m < n`): dense
    NotWorth,
    /// a block or the global part has fewer rows than columns, or a zero singular value / pivot: dense
    Singular,
    /// full rank not certain from the bounds: dense
    RankUncertain,
    /// a block's Jacobi SVD did not converge: dense
    NoConvergence,
    /// overflow / underflow risk or a non-finite intermediate: dense
    NonFinite,
    /// the Jacobian has a non-finite entry (the factorisation fails, as the dense one does)
    NonFiniteInput,
}

/// One block: local coordinates `c0 .. c0 + b`, its `b x b` matrices at `roff`, its `J` rows `brows[r0 .. r0 + nr]`
/// and `nd` diagonal rows.
#[derive(Debug, Clone, Copy, Default)]
struct Blk {
    c0: usize,
    b: usize,
    roff: usize,
    r0: usize,
    nr: usize,
    nd: usize,
}

/// Scratch of the subproblem solve.
#[derive(Default)]
struct Scratch {
    q: Vec<f64>,
    pg: Vec<f64>,
    stk: Vec<f64>,
    t: Vec<f64>,
    xg: Vec<f64>,
    tmp: Vec<f64>,
}

/// The pattern of the last detection and the global set chosen for it.
#[derive(Default)]
struct Cache {
    valid: bool,
    cols: Vec<u32>,
    row_ptr: Vec<usize>,
    dh: Vec<bool>,
    global: Vec<usize>,
    est: f64,
}

/// Workspace and result of the structured factorisation (see the module docs).
pub struct BlockFactor {
    m: usize,
    n: usize,
    augmented: bool,
    // CSR of J diag(d)
    row_ptr: Vec<usize>,
    cols: Vec<u32>,
    vals: Vec<f64>,
    colcount: Vec<usize>,
    parent: Vec<usize>,
    size: Vec<usize>,
    is_global: Vec<bool>,
    // structure
    global: Vec<usize>,
    gpos: Vec<usize>,
    blk_of: Vec<usize>,
    blocks: Vec<Blk>,
    lcols: Vec<usize>,
    row_blk: Vec<usize>,
    brows: Vec<usize>,
    grows: Vec<usize>,
    gdiag: Vec<usize>,
    rows_g: usize,
    nl: usize,
    ng: usize,
    // results
    rl: Vec<f64>,
    sl: Vec<f64>,
    cl: Vec<f64>,
    rg: Vec<f64>,
    cg: Vec<f64>,
    sig: Vec<f64>,
    ul: Vec<f64>,
    vl: Vec<f64>,
    w: Vec<f64>,
    h: Vec<f64>,
    suf_norm: f64,
    /// lower bound of the smallest and upper bound of the largest singular value of `R` (last certificate)
    pub bounds: (f64, f64),
    // workspace
    abuf: Vec<f64>,
    gbuf: Vec<f64>,
    jb_a: Vec<f64>,
    jb_v: Vec<f64>,
    order: Vec<usize>,
    gram: Vec<f64>,
    ginv: Vec<f64>,
    sc: RefCell<Scratch>,
    cache: Cache,
}

/// Path-halving find.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Householder QR of the first `kmax` columns of the column-major `rows x nc` matrix `a`, each reflector applied
/// to the later columns (as the dense path: `v[0] = 1` while applying, then `beta` on the diagonal).
fn house_qr(a: &mut [f64], rows: usize, nc: usize, kmax: usize) {
    for k in 0..kmax.min(rows) {
        let (left, right) = a[..rows * nc].split_at_mut((k + 1) * rows);
        let vk = &mut left[k * rows + k..k * rows + rows];
        let (beta, tau) = householder(vk);
        if tau != 0.0 {
            vk[0] = 1.0;
            let vk: &[f64] = vk;
            for c in 0..nc - k - 1 {
                let col = &mut right[c * rows + k..c * rows + rows];
                let w = dot(vk, col);
                axpy(-tau * w, vk, col);
            }
        }
        left[k * rows + k] = beta;
    }
}

/// `x = R⁻¹ x` for the row-major upper triangular `k x k` matrix `r` (false: a zero pivot).
fn back_solve(r: &[f64], k: usize, x: &mut [f64]) -> bool {
    for i in (0..k).rev() {
        let mut s = x[i];
        for j in i + 1..k {
            s -= r[i * k + j] * x[j];
        }
        if r[i * k + i] == 0.0 {
            return false;
        }
        x[i] = s / r[i * k + i];
    }
    true
}

/// `x = R⁻ᵀ x` for the row-major upper triangular `k x k` matrix `r` (false: a zero pivot).
fn forward_solve_t(r: &[f64], k: usize, x: &mut [f64]) -> bool {
    for i in 0..k {
        let mut s = x[i];
        for j in 0..i {
            s -= r[j * k + i] * x[j];
        }
        if r[i * k + i] == 0.0 {
            return false;
        }
        x[i] = s / r[i * k + i];
    }
    true
}

/// `‖XᵀX‖_F^½` (an upper bound of `‖X‖₂`, tight within `k^¼`) for the row-major `rows x k` matrix `x`, with
/// `gram` scratch of `k * k`.
fn norm2_bound(x: &[f64], rows: usize, k: usize, gram: &mut [f64]) -> f64 {
    if k == 0 || rows == 0 {
        return 0.0;
    }
    // scale by the largest entry: no overflow or underflow of the squares
    let mx = x[..rows * k].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if mx == 0.0 || !mx.is_finite() {
        return mx;
    }
    let inv = 1.0 / mx;
    let g = &mut gram[..k * k];
    g.iter_mut().for_each(|v| *v = 0.0);
    for r in 0..rows {
        let row = &x[r * k..(r + 1) * k];
        for a in 0..k {
            let xa = row[a] * inv;
            for b in a..k {
                g[a * k + b] += xa * (row[b] * inv);
            }
        }
    }
    let mut fro = 0.0;
    for a in 0..k {
        for b in a..k {
            let v = g[a * k + b];
            fro += if a == b { v * v } else { 2.0 * v * v };
        }
    }
    mx * fro.sqrt().sqrt()
}

/// Spectral norm of `[[a, b], [0, c]]` (`a, b, c >= 0`).
fn norm2x2(a: f64, b: f64, c: f64) -> f64 {
    let mx = a.max(b).max(c);
    if mx == 0.0 || !mx.is_finite() {
        return mx;
    }
    let (a, b, c) = (a / mx, b / mx, c / mx);
    let t = a * a + b * b + c * c;
    let disc = (t * t - 4.0 * a * a * c * c).max(0.0);
    mx * ((t + disc.sqrt()) / 2.0).sqrt()
}

impl BlockFactor {
    /// Workspace for an `m x n` Jacobian; `augmented`: with the diagonal block.
    pub fn new(m: usize, n: usize, augmented: bool) -> Self {
        BlockFactor {
            m,
            n,
            augmented,
            row_ptr: Vec::with_capacity(m + 1),
            cols: Vec::new(),
            vals: Vec::new(),
            colcount: vec![0; n],
            parent: vec![0; n],
            size: vec![0; n],
            is_global: vec![false; n],
            global: Vec::new(),
            gpos: vec![0; n],
            blk_of: vec![0; n],
            blocks: Vec::new(),
            lcols: Vec::with_capacity(n),
            row_blk: vec![0; m],
            brows: vec![0; m],
            grows: Vec::new(),
            gdiag: Vec::new(),
            rows_g: 0,
            nl: 0,
            ng: 0,
            rl: Vec::new(),
            sl: Vec::new(),
            cl: Vec::new(),
            rg: Vec::new(),
            cg: Vec::new(),
            sig: Vec::new(),
            ul: Vec::new(),
            vl: Vec::new(),
            w: Vec::new(),
            h: Vec::new(),
            suf_norm: 0.0,
            bounds: (0.0, 0.0),
            abuf: Vec::new(),
            gbuf: Vec::new(),
            jb_a: Vec::new(),
            jb_v: Vec::new(),
            order: Vec::new(),
            gram: Vec::new(),
            ginv: Vec::new(),
            sc: RefCell::new(Scratch::default()),
            cache: Cache::default(),
        }
    }

    /// Blocks, global columns and the largest block of the last detected structure.
    pub fn summary(&self) -> (usize, usize, usize) {
        (self.blocks.len(), self.ng, self.blocks.iter().map(|b| b.b).max().unwrap_or(0))
    }

    /// The global columns of the last detected structure (increasing).
    pub fn global_columns(&self) -> &[usize] {
        &self.global
    }

    /// The local columns of block `i` of the last detected structure (increasing).
    pub fn block_columns(&self, i: usize) -> &[usize] {
        let b = &self.blocks[i];
        &self.lcols[b.c0..b.c0 + b.b]
    }

    /// The local singular values of the last structured factorisation (block by block, not sorted).
    pub fn local_singular_values(&self) -> &[f64] {
        &self.sig[..self.nl]
    }

    /// Factor `J_aug` on its block structure (inputs as [`crate::factor::AugFactor::factor`]; `d` and `diag_h`
    /// checked finite, `jac` checked here: [`Outcome::NonFiniteInput`]). `forced`: use any structure found, worth
    /// it or not.
    pub fn factor(&mut self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64], forced: bool) -> Outcome {
        assert_eq!(diag_h.is_some(), self.augmented, "diag_h must be given exactly for an augmented workspace");
        if self.m < self.n {
            return if jac.iter().all(|v| v.is_finite()) { Outcome::NotWorth } else { Outcome::NonFiniteInput };
        }
        if let Err(o) = self.detect(jac, d, diag_h, forced) {
            return o;
        }
        if let Err(o) = self.qr(diag_h, f) {
            return o;
        }
        if let Err(o) = self.svd() {
            return o;
        }
        if let Err(o) = self.products() {
            return o;
        }
        self.certify()
    }

    /// The structure from the exact zeros (module docs).
    fn detect(&mut self, jac: &[f64], d: &[f64], diag_h: Option<&[f64]>, forced: bool) -> Result<(), Outcome> {
        let (m, n) = (self.m, self.n);
        // CSR of J diag(d), with the products the dense path forms (a zero of J gives a zero product: d is finite);
        // in chunks of four, skipping chunks of zeros, and checking that J is finite on the way
        const EXP: u64 = 0x7FF0_0000_0000_0000;
        self.row_ptr.clear();
        self.cols.clear();
        self.vals.clear();
        self.row_ptr.push(0);
        self.colcount.iter_mut().for_each(|c| *c = 0);
        let n4 = n & !3;
        for i in 0..m {
            let row = &jac[i * n..(i + 1) * n];
            for (c, (ch, dc)) in row[..n4].as_chunks::<4>().0.iter().zip(d[..n4].as_chunks::<4>().0).enumerate() {
                let b = [ch[0].to_bits(), ch[1].to_bits(), ch[2].to_bits(), ch[3].to_bits()];
                // four ±0 (most chunks of a sparse Jacobian): finite, and no product to keep
                if (b[0] | b[1] | b[2] | b[3]) << 1 == 0 {
                    continue;
                }
                let e = (b[0] & EXP).max(b[1] & EXP).max(b[2] & EXP).max(b[3] & EXP);
                if e == EXP {
                    return Err(Outcome::NonFiniteInput);
                }
                let j = 4 * c;
                for (t, (&x, &dt)) in ch.iter().zip(dc).enumerate() {
                    let v = x * dt;
                    if v != 0.0 {
                        self.cols.push((j + t) as u32);
                        self.vals.push(v);
                        self.colcount[j + t] += 1;
                    }
                }
            }
            for t in n4..n {
                if !row[t].is_finite() {
                    return Err(Outcome::NonFiniteInput);
                }
                let v = row[t] * d[t];
                if v != 0.0 {
                    self.cols.push(t as u32);
                    self.vals.push(v);
                    self.colcount[t] += 1;
                }
            }
            self.row_ptr.push(self.cols.len());
        }
        // global columns: greedily the column with the most nonzeros in the largest block; of the configurations
        // passed (no global column, one, two, ...) the one with the smallest flop estimate is kept
        let dh_nz = |j: usize| diag_h.is_some_and(|dh| dh[j].sqrt() != 0.0);
        self.is_global.iter_mut().for_each(|g| *g = false);
        self.global.clear();
        // the same pattern as the last detection (J's zeros and the diagonal's): the same global set
        let same = self.cache.valid
            && self.cache.cols == self.cols
            && self.cache.row_ptr == self.row_ptr
            && (0..n).all(|j| self.cache.dh[j] == dh_nz(j));
        let est = if same {
            for &c in &self.cache.global {
                self.is_global[c] = true;
            }
            self.global.extend_from_slice(&self.cache.global);
            self.union_find();
            self.cache.est
        } else {
            let e = self.select_global(&dh_nz);
            self.cache.valid = true;
            self.cache.cols.clone_from(&self.cols);
            self.cache.row_ptr.clone_from(&self.row_ptr);
            self.cache.dh.clear();
            self.cache.dh.extend((0..n).map(&dh_nz));
            self.cache.global.clone_from(&self.global);
            self.cache.est = e;
            e
        };
        if !est.is_finite() {
            return Err(Outcome::NotWorth);
        }
        self.global.sort_unstable();
        let ng = self.global.len();
        self.ng = ng;
        for (g, &c) in self.global.iter().enumerate() {
            self.gpos[c] = g;
            self.blk_of[c] = usize::MAX;
        }
        self.build_blocks(diag_h, forced, est)
    }

    /// The global set (module docs): greedily the column with the most nonzeros in the largest block; of the
    /// configurations passed (no global column, one, two, ...; up to 8 past the best feasible one) the one with the smallest
    /// flop estimate is kept (returned; infinite: none has every block within [`MAX_BLOCK`]). Leaves the union-find
    /// of that configuration.
    fn select_global(&mut self, dh_nz: &dyn Fn(usize) -> bool) -> f64 {
        let n = self.n;
        let limit = MAX_GLOBAL.min(n / 2);
        let mut best = (f64::INFINITY, 0usize);
        loop {
            let (cost, big_root) = self.config_cost(&dh_nz);
            if cost < best.0 {
                best = (cost, self.global.len());
            }
            let ng = self.global.len();
            if big_root == usize::MAX || ng >= limit || best.0.is_finite() && ng >= best.1 + 8 {
                break;
            }
            let mut pick = usize::MAX;
            for j in 0..n {
                if !self.is_global[j]
                    && find(&mut self.parent, j) == big_root
                    && (pick == usize::MAX || self.colcount[j] > self.colcount[pick])
                {
                    pick = j;
                }
            }
            self.is_global[pick] = true;
            self.global.push(pick);
        }
        for &c in &self.global[best.1..] {
            self.is_global[c] = false;
        }
        self.global.truncate(best.1);
        self.union_find();
        best.0
    }

    /// Blocks, rows and the structural checks for the global set chosen (its union-find done).
    fn build_blocks(&mut self, diag_h: Option<&[f64]>, forced: bool, est: f64) -> Result<(), Outcome> {
        let (m, n, ng) = (self.m, self.n, self.ng);
        // blocks in the order of their smallest column; `size` is reused as root -> block
        self.size.iter_mut().for_each(|s| *s = usize::MAX);
        self.blocks.clear();
        for j in 0..n {
            if self.is_global[j] {
                continue;
            }
            let r = find(&mut self.parent, j);
            if self.size[r] == usize::MAX {
                self.size[r] = self.blocks.len();
                self.blocks.push(Blk::default());
            }
            let bi = self.size[r];
            self.blk_of[j] = bi;
            self.gpos[j] = self.blocks[bi].b;
            self.blocks[bi].b += 1;
        }
        let nb = self.blocks.len();
        let mut c0 = 0;
        let mut roff = 0;
        for b in &mut self.blocks {
            b.c0 = c0;
            b.roff = roff;
            c0 += b.b;
            roff += b.b * b.b;
        }
        self.nl = c0;
        self.lcols.clear();
        self.lcols.resize(c0, 0);
        for j in 0..n {
            if !self.is_global[j] {
                let b = &self.blocks[self.blk_of[j]];
                self.lcols[b.c0 + self.gpos[j]] = j;
            }
        }
        // rows
        self.grows.clear();
        for i in 0..m {
            let cs = &self.cols[self.row_ptr[i]..self.row_ptr[i + 1]];
            self.row_blk[i] = if cs.is_empty() {
                ZERO_ROW
            } else {
                match cs.iter().find(|&&c| !self.is_global[c as usize]) {
                    Some(&c) => self.blk_of[c as usize],
                    None => GLOBAL_ROW,
                }
            };
            match self.row_blk[i] {
                ZERO_ROW => {}
                GLOBAL_ROW => self.grows.push(i),
                b => self.blocks[b].nr += 1,
            }
        }
        let mut r0 = 0;
        for b in &mut self.blocks {
            b.r0 = r0;
            r0 += b.nr;
            b.nr = 0;
        }
        for i in 0..m {
            let bi = self.row_blk[i];
            if bi < nb {
                let b = &mut self.blocks[bi];
                self.brows[b.r0 + b.nr] = i;
                b.nr += 1;
            }
        }
        self.gdiag.clear();
        if let Some(dh) = diag_h {
            for j in 0..n {
                if dh[j].sqrt() != 0.0 {
                    if self.is_global[j] {
                        self.gdiag.push(j);
                    } else {
                        self.blocks[self.blk_of[j]].nd += 1;
                    }
                }
            }
        }
        let mut rows_g = self.grows.len() + self.gdiag.len();
        for b in &self.blocks {
            if b.nr + b.nd < b.b {
                return Err(Outcome::Singular);
            }
            rows_g += b.nr + b.nd - b.b;
        }
        if ng > 0 && rows_g < ng {
            return Err(Outcome::Singular);
        }
        self.rows_g = rows_g;
        if nb == 0 {
            return Err(Outcome::NotWorth);
        }
        if !forced {
            let nf = n as f64;
            if n < AUTO_MIN_N || nb < 2 || 4.0 * est > 20.0 * nf * nf * nf {
                return Err(Outcome::NotWorth);
            }
        }
        Ok(())
    }

    /// Union-find of the non-global columns linked by rows (roots: the smallest column of each component).
    fn union_find(&mut self) {
        for j in 0..self.n {
            self.parent[j] = j;
        }
        for i in 0..self.m {
            let mut first = usize::MAX;
            for &c in &self.cols[self.row_ptr[i]..self.row_ptr[i + 1]] {
                let c = c as usize;
                if self.is_global[c] {
                    continue;
                }
                if first == usize::MAX {
                    first = c;
                } else {
                    let (a, b) = (find(&mut self.parent, first), find(&mut self.parent, c));
                    if a != b {
                        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                        self.parent[hi] = lo;
                    }
                }
            }
        }
    }

    /// The flop estimate of the structure with the current global set (infinite if a block exceeds
    /// [`MAX_BLOCK`]) and the root of the largest block (`usize::MAX`: every block has one column). A rough model
    /// per outer iteration: per block the QR (`2 r b (b + n_g + 1)`) and the Jacobi sweeps (`60 b³`), the global QR
    /// (`2 r_G n_g (n_g + 1)`), two dozen stacked QRs of the subproblem (`48 (n_L + 2 n_g) (n_g + 1)²`); the dense
    /// path's SVD of `R` is about `20 n³`.
    fn config_cost(&mut self, dh_nz: &dyn Fn(usize) -> bool) -> (f64, usize) {
        let (m, n) = (self.m, self.n);
        self.union_find();
        // columns per root in `size`, rows per root in `gpos` (scratch until the structure is built)
        self.size.iter_mut().for_each(|s| *s = 0);
        let mut nl = 0usize;
        for j in 0..n {
            if !self.is_global[j] {
                let r = find(&mut self.parent, j);
                self.size[r] += 1;
                nl += 1;
            }
        }
        let ng = n - nl;
        let mut rows_g = 0usize;
        let rr = &mut self.gpos;
        rr.iter_mut().for_each(|v| *v = 0);
        for j in 0..n {
            if dh_nz(j) {
                if self.is_global[j] {
                    rows_g += 1;
                } else {
                    let r = find(&mut self.parent, j);
                    rr[r] += 1;
                }
            }
        }
        for i in 0..m {
            let cs = &self.cols[self.row_ptr[i]..self.row_ptr[i + 1]];
            if cs.is_empty() {
                continue;
            }
            match cs.iter().find(|&&c| !self.is_global[c as usize]) {
                Some(&c) => {
                    let r = find(&mut self.parent, c as usize);
                    rr[r] += 1;
                }
                None => rows_g += 1,
            }
        }
        let gf = ng as f64;
        let mut est = 0.0;
        let (mut big, mut big_root) = (1usize, usize::MAX);
        for j in 0..n {
            let b = self.size[j];
            if b == 0 {
                continue;
            }
            if b > MAX_BLOCK {
                est = f64::INFINITY;
            }
            if b > big {
                big = b;
                big_root = j;
            }
            let (bf, r) = (b as f64, rr[j]);
            rows_g += r.saturating_sub(b);
            est += 2.0 * r as f64 * bf * (bf + gf + 1.0) + 60.0 * bf * bf * bf;
        }
        est += 2.0 * rows_g as f64 * gf * (gf + 1.0) + 48.0 * (nl as f64 + 2.0 * gf) * (gf + 1.0) * (gf + 1.0);
        (est, big_root)
    }

    /// Block QRs and the global QR.
    fn qr(&mut self, diag_h: Option<&[f64]>, f: &[f64]) -> Result<(), Outcome> {
        let (nl, ng) = (self.nl, self.ng);
        let nb = self.blocks.len();
        let total: usize = self.blocks.iter().map(|b| b.b * b.b).sum();
        self.rl.clear();
        self.rl.resize(total, 0.0);
        self.sl.clear();
        self.sl.resize(nl * ng, 0.0);
        self.cl.clear();
        self.cl.resize(nl, 0.0);
        let rows_g = self.rows_g;
        let gnc = ng + 1;
        self.gbuf.clear();
        self.gbuf.resize(rows_g * gnc, 0.0);
        let mut gr = 0usize; // next row of the global stack
        for bi in 0..nb {
            let bk = self.blocks[bi];
            let (b, rows) = (bk.b, bk.nr + bk.nd);
            let nc = b + ng + 1;
            if self.abuf.len() < rows * nc {
                self.abuf.resize(rows * nc, 0.0);
            }
            let a = &mut self.abuf[..rows * nc];
            a.iter_mut().for_each(|v| *v = 0.0);
            for k in 0..bk.nr {
                let i = self.brows[bk.r0 + k];
                for t in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let c = self.cols[t] as usize;
                    let col = if self.is_global[c] { b + self.gpos[c] } else { self.gpos[c] };
                    a[col * rows + k] = self.vals[t];
                }
                a[(b + ng) * rows + k] = f[i];
            }
            if let Some(dh) = diag_h {
                let mut k = bk.nr;
                for &j in &self.lcols[bk.c0..bk.c0 + b] {
                    let v = dh[j].sqrt();
                    if v != 0.0 {
                        a[self.gpos[j] * rows + k] = v;
                        k += 1;
                    }
                }
            }
            house_qr(a, rows, nc, b);
            for r in 0..b {
                for c in r..b {
                    self.rl[bk.roff + r * b + c] = a[c * rows + r];
                }
                for g in 0..ng {
                    self.sl[(bk.c0 + r) * ng + g] = a[(b + g) * rows + r];
                }
                self.cl[bk.c0 + r] = a[(b + ng) * rows + r];
            }
            if ng > 0 {
                for r in b..rows {
                    for g in 0..gnc {
                        self.gbuf[g * rows_g + gr] = a[(b + g) * rows + r];
                    }
                    gr += 1;
                }
            }
        }
        if ng > 0 {
            for &i in &self.grows {
                for t in self.row_ptr[i]..self.row_ptr[i + 1] {
                    let c = self.cols[t] as usize;
                    self.gbuf[self.gpos[c] * rows_g + gr] = self.vals[t];
                }
                self.gbuf[ng * rows_g + gr] = f[i];
                gr += 1;
            }
            if let Some(dh) = diag_h {
                for &j in &self.gdiag {
                    self.gbuf[self.gpos[j] * rows_g + gr] = dh[j].sqrt();
                    gr += 1;
                }
            }
            debug_assert_eq!(gr, rows_g);
            house_qr(&mut self.gbuf, rows_g, gnc, ng);
        }
        self.rg.clear();
        self.rg.resize(ng * ng, 0.0);
        self.cg.clear();
        self.cg.resize(ng, 0.0);
        for r in 0..ng {
            for c in r..ng {
                self.rg[r * ng + c] = self.gbuf[c * rows_g + r];
            }
            self.cg[r] = self.gbuf[ng * rows_g + r];
            if self.rg[r * ng + r] == 0.0 {
                return Err(Outcome::Singular);
            }
        }
        Ok(())
    }

    /// The Jacobi SVDs of the blocks, four per batch, blocks sorted by size.
    fn svd(&mut self) -> Result<(), Outcome> {
        let nb = self.blocks.len();
        let total: usize = self.blocks.iter().map(|b| b.b * b.b).sum();
        self.sig.clear();
        self.sig.resize(self.nl, 0.0);
        self.ul.clear();
        self.ul.resize(total, 0.0);
        self.vl.clear();
        self.vl.resize(total, 0.0);
        self.order.clear();
        self.order.extend(0..nb);
        let blocks = &self.blocks;
        self.order.sort_by_key(|&i| (blocks[i].b, i));
        let bmax = self.blocks.iter().map(|b| b.b).max().unwrap_or(0);
        let need = bmax * bmax * LANES;
        if self.jb_a.len() < need {
            self.jb_a.resize(need, 0.0);
            self.jb_v.resize(need, 0.0);
        }
        for ch in 0..nb.div_ceil(LANES) {
            let chunk = &self.order[ch * LANES..((ch + 1) * LANES).min(nb)];
            let bm = chunk.iter().map(|&i| self.blocks[i].b).max().unwrap();
            let rl = &self.rl;
            jacobi::pack(
                chunk.iter().map(|&i| {
                    let b = &blocks[i];
                    (&rl[b.roff..b.roff + b.b * b.b], b.b)
                }),
                bm,
                &mut self.jb_a,
                &mut self.jb_v,
            );
            let conv = jacobi::sweeps(bm, &mut self.jb_a, &mut self.jb_v);
            for (l, &i) in chunk.iter().enumerate() {
                if conv[l] == 0 {
                    return Err(Outcome::NoConvergence);
                }
                let b = blocks[i];
                jacobi::unpack(
                    bm,
                    l,
                    b.b,
                    &self.jb_a,
                    &self.jb_v,
                    &mut self.sig[b.c0..b.c0 + b.b],
                    &mut self.ul[b.roff..b.roff + b.b * b.b],
                    &mut self.vl[b.roff..b.roff + b.b * b.b],
                );
            }
        }
        // the column sums of squares must stay in the normal range for the rotations to be accurate
        for &s in &self.sig[..self.nl] {
            if s == 0.0 {
                return Err(Outcome::Singular);
            }
            let s2 = s * s;
            if !s2.is_finite() || s2 < 1e-290 || s2 > 1e290 {
                return Err(Outcome::NonFinite);
            }
        }
        Ok(())
    }

    /// `W = Uᵀ S`, `h = Uᵀ c_L`, `‖Rᵀ c‖`.
    fn products(&mut self) -> Result<(), Outcome> {
        let (nl, ng) = (self.nl, self.ng);
        self.w.clear();
        self.w.resize(nl * ng, 0.0);
        self.h.clear();
        self.h.resize(nl, 0.0);
        for bk in &self.blocks {
            let b = bk.b;
            for j in 0..b {
                let u = &self.ul[bk.roff + j * b..bk.roff + (j + 1) * b];
                let mut hj = 0.0;
                for r in 0..b {
                    hj += u[r] * self.cl[bk.c0 + r];
                }
                self.h[bk.c0 + j] = hj;
                for g in 0..ng {
                    let mut s = 0.0;
                    for r in 0..b {
                        s += u[r] * self.sl[(bk.c0 + r) * ng + g];
                    }
                    self.w[(bk.c0 + j) * ng + g] = s;
                }
            }
        }
        // ‖Rᵀ c‖ = ‖[Σ h ; Wᵀ h + R_GGᵀ c_G]‖
        let mut sc = self.sc.borrow_mut();
        let tmp = &mut sc.tmp;
        tmp.clear();
        tmp.resize(nl + ng, 0.0);
        for j in 0..nl {
            tmp[j] = self.sig[j] * self.h[j];
        }
        for g in 0..ng {
            let mut s = 0.0;
            for j in 0..nl {
                s += self.w[j * ng + g] * self.h[j];
            }
            for r in 0..=g {
                s += self.rg[r * ng + g] * self.cg[r];
            }
            tmp[nl + g] = s;
        }
        self.suf_norm = nrm2(tmp);
        if !self.suf_norm.is_finite() || !self.w.iter().all(|v| v.is_finite()) || !self.h.iter().all(|v| v.is_finite()) {
            return Err(Outcome::NonFinite);
        }
        Ok(())
    }

    /// The full-rank certificate (module docs).
    fn certify(&mut self) -> Outcome {
        let (nl, ng, m) = (self.nl, self.ng, self.m);
        let s = &self.sig[..nl];
        let smax_d = s.iter().fold(0.0f64, |a, &v| a.max(v));
        let smin_d = s.iter().fold(f64::INFINITY, |a, &v| a.min(v));
        self.gram.resize(ng * ng.max(1), 0.0);
        let ns = norm2_bound(&self.sl, nl, ng, &mut self.gram);
        let ngg = norm2_bound(&self.rg, ng, ng, &mut self.gram);
        // R_GG⁻¹ (row-major, upper) column by column
        self.ginv.clear();
        self.ginv.resize(ng * ng, 0.0);
        let mut col = vec![0.0; ng];
        for c in 0..ng {
            col.iter_mut().for_each(|v| *v = 0.0);
            col[c] = 1.0;
            if !back_solve(&self.rg, ng, &mut col) {
                return Outcome::Singular;
            }
            for r in 0..ng {
                self.ginv[r * ng + c] = col[r];
            }
        }
        let ngi = norm2_bound(&self.ginv, ng, ng, &mut self.gram);
        // X = Σ⁻¹ W R_GG⁻¹ (n_L x n_g)
        let mut x = vec![0.0; nl * ng];
        for j in 0..nl {
            for c in 0..ng {
                let mut v = 0.0;
                for g in 0..=c {
                    v += self.w[j * ng + g] * self.ginv[g * ng + c];
                }
                x[j * ng + c] = v / s[j];
            }
        }
        let nx = norm2_bound(&x, nl, ng, &mut self.gram);
        let smax_up = norm2x2(smax_d, ns, ngg);
        let rinv_up = norm2x2(1.0 / smin_d, nx, ngi);
        let smin_low = 1.0 / rinv_up;
        self.bounds = (smin_low, smax_up);
        if !(smax_up.is_finite() && rinv_up.is_finite()) {
            return Outcome::NonFinite;
        }
        if smin_low > RANK_MARGIN * EPS * m as f64 * smax_up {
            Outcome::Structured
        } else {
            Outcome::RankUncertain
        }
    }

    /// `p` in the original coordinates from `q` (local SVD coordinates) and `p_G`.
    fn assemble(&self, q: &[f64], pg: &[f64], p: &mut [f64]) {
        for bk in &self.blocks {
            let b = bk.b;
            let v = &self.vl[bk.roff..bk.roff + b * b];
            for c in 0..b {
                let mut s = 0.0;
                for j in 0..b {
                    s += v[j * b + c] * q[bk.c0 + j];
                }
                p[self.lcols[bk.c0 + c]] = s;
            }
        }
        for (g, &c) in self.global.iter().enumerate() {
            p[c] = pg[g];
        }
    }

    /// The Gauss-Newton step `p = -R⁻¹ c` into `sc.q`, `sc.pg`, and `pᵀ (RᵀR)⁻¹ p` (false: a zero pivot).
    fn gauss_newton(&self, sc: &mut Scratch) -> Option<f64> {
        let (nl, ng) = (self.nl, self.ng);
        sc.pg.clear();
        sc.pg.extend(self.cg.iter().map(|v| -v));
        if !back_solve(&self.rg, ng, &mut sc.pg) {
            return None;
        }
        sc.q.clear();
        sc.q.resize(nl, 0.0);
        for j in 0..nl {
            let mut e = self.h[j];
            for g in 0..ng {
                e += self.w[j * ng + g] * sc.pg[g];
            }
            sc.q[j] = -e / self.sig[j];
        }
        // ‖R⁻ᵀ p‖² = ‖Σ⁻¹ q‖² + ‖R_GG⁻ᵀ (p_G - Wᵀ Σ⁻¹ q)‖²
        let mut t = 0.0;
        sc.tmp.clear();
        sc.tmp.extend_from_slice(&sc.pg);
        for j in 0..nl {
            let zj = sc.q[j] / self.sig[j];
            t += zj * zj;
            for g in 0..ng {
                sc.tmp[g] -= self.w[j * ng + g] * zj;
            }
        }
        if !forward_solve_t(&self.rg, ng, &mut sc.tmp) {
            return None;
        }
        for &z in &sc.tmp[..ng] {
            t += z * z;
        }
        Some(t)
    }

    /// `p(α)` (`α > 0`) into `sc.q`, `sc.pg`, with `T` (`M = Tᵀ T`) in `sc.t`.
    fn shifted(&self, alpha: f64, sc: &mut Scratch) -> bool {
        let (nl, ng) = (self.nl, self.ng);
        sc.pg.clear();
        sc.pg.resize(ng, 0.0);
        if ng > 0 {
            let rows = nl + 2 * ng;
            let nc = ng + 1;
            sc.stk.clear();
            sc.stk.resize(rows * nc, 0.0);
            let a = &mut sc.stk;
            for j in 0..nl {
                let s2 = self.sig[j] * self.sig[j];
                let lam = (alpha / (s2 + alpha)).sqrt();
                for g in 0..ng {
                    a[g * rows + j] = lam * self.w[j * ng + g];
                }
                a[ng * rows + j] = -(lam * self.h[j]);
            }
            for r in 0..ng {
                for g in r..ng {
                    a[g * rows + nl + r] = self.rg[r * ng + g];
                }
                a[ng * rows + nl + r] = -self.cg[r];
            }
            let sa = alpha.sqrt();
            for r in 0..ng {
                a[r * rows + nl + ng + r] = sa;
            }
            house_qr(a, rows, nc, ng);
            sc.t.clear();
            sc.t.resize(ng * ng, 0.0);
            for r in 0..ng {
                for c in r..ng {
                    sc.t[r * ng + c] = a[c * rows + r];
                }
                sc.pg[r] = a[ng * rows + r];
            }
            if !back_solve(&sc.t, ng, &mut sc.pg) {
                return false;
            }
        }
        sc.q.clear();
        sc.q.resize(nl, 0.0);
        for j in 0..nl {
            let mut e = self.h[j];
            for g in 0..ng {
                e += self.w[j * ng + g] * sc.pg[g];
            }
            let s = self.sig[j];
            sc.q[j] = -(s * e) / (s * s + alpha);
        }
        true
    }

    /// `p(α)` for `α <= 0` (SciPy's last update of `alpha` is not safeguarded and can end slightly below zero; its
    /// step `suf / (s² + α)` is then still defined): from the Gauss-Newton step `p0` by the fixed point
    /// `p = p0 - α (RᵀR)⁻¹ p` (rate `|α| / s_min²`), `(RᵀR)⁻¹` by the structured triangular solves. False if it
    /// does not converge.
    fn nonpositive_shift(&self, alpha: f64, sc: &mut Scratch) -> bool {
        let (nl, ng) = (self.nl, self.ng);
        if self.gauss_newton(sc).is_none() {
            return false;
        }
        if alpha == 0.0 {
            return true;
        }
        let (q0, pg0) = (sc.q.clone(), sc.pg.clone());
        let mut y = vec![0.0; nl];
        let mut prev = f64::INFINITY;
        for _ in 0..200 {
            // (y, x_G) = (RᵀR)⁻¹ (q, p_G): ζ = Σ⁻¹ q, z_G = R_GG⁻ᵀ (p_G - Wᵀ ζ), x_G = R_GG⁻¹ z_G, y = Σ⁻¹ (ζ - W x_G)
            sc.xg.clear();
            sc.xg.extend_from_slice(&sc.pg);
            for j in 0..nl {
                let zj = sc.q[j] / self.sig[j];
                y[j] = zj;
                for g in 0..ng {
                    sc.xg[g] -= self.w[j * ng + g] * zj;
                }
            }
            if !forward_solve_t(&self.rg, ng, &mut sc.xg) || !back_solve(&self.rg, ng, &mut sc.xg) {
                return false;
            }
            let mut diff = 0.0f64;
            let mut size = 0.0f64;
            for j in 0..nl {
                let mut wx = 0.0;
                for g in 0..ng {
                    wx += self.w[j * ng + g] * sc.xg[g];
                }
                let new = q0[j] - alpha * ((y[j] - wx) / self.sig[j]);
                diff = diff.max((new - sc.q[j]).abs());
                size = size.max(new.abs());
                sc.q[j] = new;
            }
            for g in 0..ng {
                let new = pg0[g] - alpha * sc.xg[g];
                diff = diff.max((new - sc.pg[g]).abs());
                size = size.max(new.abs());
                sc.pg[g] = new;
            }
            if !(diff.is_finite() && size.is_finite()) {
                return false;
            }
            if diff <= EPS * size {
                return true;
            }
            if diff > 0.5 * prev {
                return false; // not contracting fast enough
            }
            prev = diff;
        }
        false
    }

    /// `(φ(α), φ'(α))` of SciPy's `phi_and_derivative` (`None` for an `α` the structured solve does not take).
    fn phi_and_derivative(&self, alpha: f64, delta: f64, sc: &mut Scratch) -> Option<(f64, f64)> {
        if !(alpha > 0.0 && alpha.is_finite()) || !self.shifted(alpha, sc) {
            return None;
        }
        let (nl, ng) = (self.nl, self.ng);
        let p_norm = libm::hypot(nrm2(&sc.q), nrm2(&sc.pg));
        // x_G = M⁻¹ (p_G - Wᵀ Σ (Σ² + α)⁻¹ q), y = (Σ² + α)⁻¹ (q - Σ W x_G), pᵀ x = qᵀ y + p_Gᵀ x_G
        sc.xg.clear();
        sc.xg.extend_from_slice(&sc.pg);
        for j in 0..nl {
            let s = self.sig[j];
            let k = s / (s * s + alpha) * sc.q[j];
            for g in 0..ng {
                sc.xg[g] -= self.w[j * ng + g] * k;
            }
        }
        if !forward_solve_t(&sc.t, ng, &mut sc.xg) || !back_solve(&sc.t, ng, &mut sc.xg) {
            return None;
        }
        let mut t = 0.0;
        for j in 0..nl {
            let s = self.sig[j];
            let mut wx = 0.0;
            for g in 0..ng {
                wx += self.w[j * ng + g] * sc.xg[g];
            }
            let y = (sc.q[j] - s * wx) / (s * s + alpha);
            t += sc.q[j] * y;
        }
        for g in 0..ng {
            t += sc.pg[g] * sc.xg[g];
        }
        let r = (p_norm - delta, -t / p_norm);
        if r.0.is_finite() && r.1.is_finite() {
            Some(r)
        } else {
            None
        }
    }

    /// SciPy's `solve_lsq_trust_region` on the structured factorisation (see [`crate::common::solve_lsq_trust_region`];
    /// full rank is certain). `None`: an intermediate the structured solve does not take (a non-positive or
    /// non-finite `alpha`, a non-finite step); the caller then solves on the dense factorisation.
    pub fn solve_lsq_trust_region(&self, delta: f64, initial_alpha: f64, p: &mut [f64]) -> Option<(f64, usize)> {
        let every = GIVE_UP_EVERY.load(Ordering::Relaxed);
        if every > 0 && SOLVES.fetch_add(1, Ordering::Relaxed) % every == every - 1 {
            return None;
        }
        let mut sc = self.sc.borrow_mut();
        let sc = &mut *sc;
        let rtol = 0.01;
        let max_iter = 10;
        // full_rank: certain (the certificate of the factorisation)
        let t0 = self.gauss_newton(sc)?;
        self.assemble(&sc.q, &sc.pg, p);
        if !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        if norm(p) <= delta {
            return Some((0.0, 0));
        }
        let mut alpha_upper = self.suf_norm / delta;
        let p_norm0 = libm::hypot(nrm2(&sc.q), nrm2(&sc.pg));
        let (phi0, phi_prime0) = (p_norm0 - delta, -t0 / p_norm0);
        let mut alpha_lower = -phi0 / phi_prime0;
        let mut alpha = initial_alpha;
        let mut it = 0;
        for it_ in 0..max_iter {
            it = it_;
            if alpha < alpha_lower || alpha > alpha_upper {
                alpha = py_max(0.001 * alpha_upper, (alpha_lower * alpha_upper).sqrt());
            }
            let (phi, phi_prime) = self.phi_and_derivative(alpha, delta, sc)?;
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
        let ok = if alpha > 0.0 && alpha.is_finite() {
            self.shifted(alpha, sc)
        } else {
            alpha <= 0.0 && self.nonpositive_shift(alpha, sc)
        };
        if !ok {
            return None;
        }
        self.assemble(&sc.q, &sc.pg, p);
        let scale = delta / norm(p);
        p.iter_mut().for_each(|v| *v *= scale);
        if !p.iter().all(|v| v.is_finite()) {
            return None;
        }
        Some((alpha, it + 1))
    }

    /// `‖R p‖²` on the structure.
    pub fn model_sq(&self, p: &[f64]) -> f64 {
        let ng = self.ng;
        let mut acc = 0.0;
        for bk in &self.blocks {
            let b = bk.b;
            let cols = &self.lcols[bk.c0..bk.c0 + b];
            for r in 0..b {
                let mut t = 0.0;
                for c in r..b {
                    t += self.rl[bk.roff + r * b + c] * p[cols[c]];
                }
                for g in 0..ng {
                    t += self.sl[(bk.c0 + r) * ng + g] * p[self.global[g]];
                }
                acc += t * t;
            }
        }
        for r in 0..ng {
            let mut t = 0.0;
            for g in r..ng {
                t += self.rg[r * ng + g] * p[self.global[g]];
            }
            acc += t * t;
        }
        acc
    }

    /// `(R p)ᵀ (R q)` on the structure.
    pub fn model_dot(&self, p: &[f64], q: &[f64]) -> f64 {
        let ng = self.ng;
        let mut acc = 0.0;
        for bk in &self.blocks {
            let b = bk.b;
            let cols = &self.lcols[bk.c0..bk.c0 + b];
            for r in 0..b {
                let (mut tp, mut tq) = (0.0, 0.0);
                for c in r..b {
                    let v = self.rl[bk.roff + r * b + c];
                    tp += v * p[cols[c]];
                    tq += v * q[cols[c]];
                }
                for g in 0..ng {
                    let v = self.sl[(bk.c0 + r) * ng + g];
                    tp += v * p[self.global[g]];
                    tq += v * q[self.global[g]];
                }
                acc += tp * tq;
            }
        }
        for r in 0..ng {
            let (mut tp, mut tq) = (0.0, 0.0);
            for g in r..ng {
                let v = self.rg[r * ng + g];
                tp += v * p[self.global[g]];
                tq += v * q[self.global[g]];
            }
            acc += tp * tq;
        }
        acc
    }
}
