//! Linear algebra (specification §3A.2): LU with a condition estimate and a
//! signed log-determinant, the eigendecomposition with left and right
//! eigenvectors, null vectors and the SVD.
//!
//! The Delphi version called LAPACK; this one is pure Rust (faer for the
//! eigendecomposition and SVD, our own LU), so that it runs in the browser.

use crate::complex::{self, Complex, ONE, cx};
use crate::matrix::Matrix;
use crate::types::{SolveCode, SolveStatus};

// ---- LU ------------------------------------------------------------------------------

/// An LU factorisation with partial pivoting, `P A = L U`.
///
/// Like LAPACK's `dgetrf`, factoring **completes even when A is singular**:
/// [`Lu::singular`] says so, the solves refuse, and [`Lu::signed_log_det`]
/// reports sign 0 — which matters because a singular matrix is precisely what
/// a test function is looking for. [`Lu::new`] is the convenience that treats
/// singularity as an error.
///
/// The factorisation is a copy; the caller's matrix is untouched and the
/// factors can be reused for several solves, as the PALC step reuses the final
/// Newton factorisation for the new tangent (§5.1).
#[derive(Clone, Debug)]
pub struct Lu {
    /// L (unit, below the diagonal) and U, column-major: entry (i, j) is
    /// `lu[j * n + i]`.
    lu: Vec<f64>,
    n: usize,
    /// `perm[i]` is the row of A that ended up in row i.
    perm: Vec<usize>,
    /// +1 or −1: the parity of the row interchanges.
    parity: i32,
    /// The 1-norm of the original matrix, for the condition estimate.
    norm_one: f64,
    /// The first column with an exactly zero pivot, if any.
    zero_pivot: Option<usize>,
}

impl Lu {
    /// Factor a square matrix; never fails (see [`Lu::singular`]).
    pub fn factor(a: &Matrix) -> Lu {
        assert!(a.is_square(), "LU of a {}×{} matrix", a.rows(), a.cols());
        let n = a.rows();
        // Column-major, on a plain buffer: the elimination updates whole
        // columns at a time (contiguous), where indexing the matrix element by
        // element strided across it with a bounds check each time. Each entry
        // still receives the same subtractions, with the same factors, in the
        // same order of k, so the factors are bit for bit the same; a dense
        // 1290 x 1290 matrix went from 5 s to a fraction of that (M6).
        let mut lu: Vec<f64> = (0..n * n).map(|t| a[(t % n, t / n)]).collect();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut parity = 1;
        let mut zero_pivot = None;
        let mut nonzero: Vec<usize> = Vec::with_capacity(n);
        for k in 0..n {
            let col = &lu[k * n..(k + 1) * n];
            let p = (k..n).max_by(|&i, &j| col[i].abs().total_cmp(&col[j].abs())).unwrap();
            if p != k {
                for j in 0..n {
                    lu.swap(j * n + k, j * n + p);
                }
                perm.swap(k, p);
                parity = -parity;
            }
            let pivot = lu[k * n + k];
            if pivot == 0.0 {
                // Nothing to eliminate with; carry on, as dgetrf does.
                zero_pivot.get_or_insert(k);
                continue;
            }
            // The multipliers, and which of them are nonzero (rows with a zero
            // multiplier are left untouched, as they always were).
            nonzero.clear();
            for i in k + 1..n {
                let f = lu[k * n + i] / pivot;
                lu[k * n + i] = f;
                if f != 0.0 {
                    nonzero.push(i);
                }
            }
            if nonzero.is_empty() {
                continue;
            }
            let (left, right) = lu.split_at_mut((k + 1) * n);
            let lcol = &left[k * n..];
            for col in right.chunks_exact_mut(n) {
                let akj = col[k];
                for &i in &nonzero {
                    col[i] -= lcol[i] * akj;
                }
            }
        }
        Lu { lu, n, perm, parity, norm_one: a.norm_one(), zero_pivot }
    }

    /// Factor, treating an exactly singular matrix as an error.
    pub fn new(a: &Matrix) -> Result<Lu, SolveStatus> {
        if !a.is_square() {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("LU of a {}×{} matrix", a.rows(), a.cols())));
        }
        let lu = Lu::factor(a);
        match lu.zero_pivot {
            Some(k) => Err(SolveStatus::fail(SolveCode::SingularJacobian, format!("the matrix is singular (zero pivot in column {k})"))),
            None => Ok(lu),
        }
    }

    pub fn n(&self) -> usize {
        self.perm.len()
    }

    /// True if a pivot was exactly zero.
    pub fn singular(&self) -> bool {
        self.zero_pivot.is_some()
    }

    fn check(&self, b: &[f64]) -> Result<(), SolveStatus> {
        if b.len() != self.n() {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("right-hand side of length {}, matrix of order {}", b.len(), self.n())));
        }
        if let Some(k) = self.zero_pivot {
            return Err(SolveStatus::fail(SolveCode::SingularJacobian, format!("cannot solve: the matrix is singular (zero pivot in column {k})")));
        }
        Ok(())
    }

    /// Solve `A x = b`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.check(b)?;
        let n = self.n();
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        for i in 0..n {
            for j in 0..i {
                x[i] -= self.lu[j * self.n + i] * x[j];
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                x[i] -= self.lu[j * self.n + i] * x[j];
            }
            x[i] /= self.lu[i * self.n + i];
        }
        Ok(x)
    }

    /// Solve `Aᵀ x = b`.
    pub fn solve_transpose(&self, b: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        self.check(b)?;
        let n = self.n();
        // Aᵀ = Uᵀ Lᵀ P: solve Uᵀ z = b, then Lᵀ w = z, then x = Pᵀ w.
        let mut z = b.to_vec();
        for i in 0..n {
            for j in 0..i {
                z[i] -= self.lu[i * self.n + j] * z[j];
            }
            z[i] /= self.lu[i * self.n + i];
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                z[i] -= self.lu[i * self.n + j] * z[j];
            }
        }
        let mut x = vec![0.0; n];
        for (i, &p) in self.perm.iter().enumerate() {
            x[p] = z[i];
        }
        Ok(x)
    }

    /// The determinant as (sign, log|det|), never as one number: the
    /// bialternate product of a 30-state model is 435×435, and the raw product
    /// of its pivots overflows or underflows long before it says anything
    /// useful (§6.3). Sign 0 and log −∞ for a singular matrix.
    pub fn signed_log_det(&self) -> (i32, f64) {
        let mut sign = self.parity;
        let mut log_abs = 0.0;
        for k in 0..self.n() {
            let p = self.lu[k * self.n + k];
            if p == 0.0 {
                return (0, f64::NEG_INFINITY);
            }
            if p < 0.0 {
                sign = -sign;
            }
            log_abs += p.abs().ln();
        }
        (sign, log_abs)
    }

    /// The determinant itself — for small matrices only.
    pub fn determinant(&self) -> f64 {
        let (sign, log_abs) = self.signed_log_det();
        if sign == 0 { 0.0 } else { sign as f64 * log_abs.exp() }
    }

    /// An estimate of the reciprocal condition number in the 1-norm,
    /// `1 / (‖A‖₁ ‖A⁻¹‖₁)`, as LAPACK's `dgecon` gives; 0 for a singular
    /// matrix. ‖A⁻¹‖₁ is estimated by Hager's method (Higham, *Accuracy and
    /// Stability of Numerical Algorithms*, §15.3), with a few solves.
    pub fn reciprocal_condition(&self) -> f64 {
        let n = self.n();
        if n == 0 || self.singular() || self.norm_one == 0.0 {
            return 0.0;
        }
        let mut x = vec![1.0 / n as f64; n];
        let mut estimate = 0.0;
        for _ in 0..5 {
            let y = self.solve(&x).expect("checked nonsingular");
            let y_norm: f64 = y.iter().map(|v| v.abs()).sum();
            if y_norm <= estimate {
                break;
            }
            estimate = y_norm;
            let sign: Vec<f64> = y.iter().map(|v| if *v >= 0.0 { 1.0 } else { -1.0 }).collect();
            let z = self.solve_transpose(&sign).expect("checked nonsingular");
            let (j, z_max) = z
                .iter()
                .enumerate()
                .map(|(j, v)| (j, v.abs()))
                .fold((0, 0.0), |best, c| if c.1 > best.1 { c } else { best });
            let zx: f64 = z.iter().zip(&x).map(|(a, b)| a * b).sum();
            if z_max <= zx {
                break;
            }
            x = vec![0.0; n];
            x[j] = 1.0;
        }
        if !estimate.is_finite() || estimate == 0.0 {
            return 0.0;
        }
        1.0 / (self.norm_one * estimate)
    }
}

/// The determinant as a signed geometric mean, `sign(det) · |det|^(1/n)`.
///
/// §6.3 forbids a raw determinant as a test function: entries carrying a
/// relative error around 1e-8, accumulated over a few hundred pivots, give a
/// magnitude that can drift or overflow even where the sign is right. This
/// form cannot overflow, is smooth enough for bisection, and crosses zero
/// exactly where the determinant does. Exactly 0 for a singular matrix.
pub fn normalised_determinant(a: &Matrix) -> f64 {
    let n = a.rows();
    if n == 0 {
        return 1.0;
    }
    let (sign, log_abs) = Lu::factor(a).signed_log_det();
    if sign == 0 { 0.0 } else { sign as f64 * (log_abs / n as f64).exp() }
}

// ---- Eigenvalues ------------------------------------------------------------------------

/// The eigenvalues of a real matrix, with right and optionally left eigenvectors.
///
/// Conventions, chosen to match LAPACK's `dgeev` so that nothing downstream
/// depends on which library computed them:
///
/// * a complex conjugate pair is adjacent, **positive imaginary part first**;
/// * the second member of a pair has exactly the conjugate eigenvectors of the
///   first;
/// * each eigenvector has unit 2-norm, and its largest-modulus component is
///   real and positive.
///
/// Right eigenvectors satisfy `A v = μ v`. Left eigenvectors are LAPACK's:
/// `uᴴ A = μ uᴴ`, i.e. `Aᵀ u = conj(μ) u` for real A — the adjoint vector `p`
/// of the normal-form formulas (§6.4). Eigenvector signs (phases) are otherwise
/// arbitrary, in any library: a quantity that depends on one needs a convention.
#[derive(Clone, Debug)]
pub struct Eigen {
    pub values: Vec<Complex>,
    /// `right[j]` belongs to `values[j]`; empty unless requested.
    pub right: Vec<Vec<Complex>>,
    /// `left[j]` belongs to `values[j]`; empty unless requested.
    pub left: Vec<Vec<Complex>>,
}

/// Eigenvalues only, in the order of [`eigen`].
pub fn eigenvalues(a: &Matrix) -> Result<Vec<Complex>, SolveStatus> {
    Ok(eigen(a, false, false)?.values)
}

pub fn eigen(a: &Matrix, want_left: bool, want_right: bool) -> Result<Eigen, SolveStatus> {
    if !a.is_square() {
        return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("eigenvalues of a {}×{} matrix", a.rows(), a.cols())));
    }
    let n = a.rows();
    if n == 0 {
        return Ok(Eigen { values: Vec::new(), right: Vec::new(), left: Vec::new() });
    }
    // No thread pool: these matrices are small (the Delphi version measured
    // OpenBLAS threading costing more than it saved), and the browser has none.
    // pkt-bif: passed to faer locally ([`PAR`]) instead of
    // `faer::set_global_parallelism`, which changed the whole process.
    let (raw_values, raw_right) = evd_real(a.faer(), PAR)
        .map_err(|e| SolveStatus::fail(SolveCode::LinAlgError, format!("eigendecomposition failed: {e:?}")))?;

    // Order conjugate pairs adjacently, +Im first, as dgeev does.
    let order = pair_order(&raw_values);
    let values: Vec<Complex> = order.iter().map(|&j| raw_values[j]).collect();

    let right = if want_right { conventional_vectors(&values, order.iter().map(|&j| raw_right[j].clone()).collect()) } else { Vec::new() };

    let left = if want_left {
        // Eigenvectors of Aᵀ, matched to conj(μ) for each μ.
        let (t_values, t_vectors) = evd_real(a.transpose().faer(), PAR).map_err(|e| SolveStatus::fail(SolveCode::LinAlgError, format!("eigendecomposition of Aᵀ failed: {e:?}")))?;
        let mut used = vec![false; n];
        let mut vectors = Vec::with_capacity(n);
        for mu in &values {
            let target = mu.conjugate();
            let k = (0..n)
                .filter(|&k| !used[k])
                .min_by(|&i, &j| (t_values[i] - target).modulus().total_cmp(&(t_values[j] - target).modulus()))
                .unwrap();
            used[k] = true;
            vectors.push(t_vectors[k].clone());
        }
        conventional_vectors(&values, vectors)
    } else {
        Vec::new()
    };

    Ok(Eigen { values, right, left })
}

/// pkt-bif: the parallelism every faer routine of this crate is given. Passed
/// to faer's low-level routines call by call; upstream set it process-wide
/// (`faer::set_global_parallelism(Par::Seq)`), which changed every other faer
/// user in the process. Sequential: faer is built without rayon in the core
/// (so `Par::Seq` is its only value), and these matrices are small.
pub const PAR: faer::Par = faer::Par::Seq;

/// The eigendecomposition of a real square matrix, as faer's `Mat::eigen`
/// computes it (`evd_real` with right eigenvectors, conjugate pairs unpacked
/// the same way), but with the parallelism passed in. Returns the eigenvalues
/// and, per eigenvalue, its right eigenvector.
fn evd_real(a: faer::MatRef<'_, f64>, par: faer::Par) -> Result<(Vec<Complex>, Vec<Vec<Complex>>), faer::linalg::evd::EvdError> {
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd;
    let n = a.nrows();
    let mut u = faer::Mat::<f64>::zeros(n, n);
    let mut s_re = faer::diag::Diag::<f64>::zeros(n);
    let mut s_im = faer::diag::Diag::<f64>::zeros(n);
    let scratch = evd::evd_scratch::<f64>(n, evd::ComputeEigenvectors::No, evd::ComputeEigenvectors::Yes, par, Default::default());
    evd::evd_real(a, s_re.as_mut(), s_im.as_mut(), None, Some(u.as_mut()), par, MemStack::new(&mut MemBuffer::new(scratch)), Default::default())?;
    let mut values = Vec::with_capacity(n);
    let mut vectors = Vec::with_capacity(n);
    let mut j = 0;
    while j < n {
        if s_im[j] == 0.0 {
            values.push(cx(s_re[j], 0.0));
            vectors.push((0..n).map(|i| cx(u[(i, j)], 0.0)).collect());
            j += 1;
        } else {
            values.push(cx(s_re[j], s_im[j]));
            values.push(cx(s_re[j], -s_im[j]));
            vectors.push((0..n).map(|i| cx(u[(i, j)], u[(i, j + 1)])).collect());
            vectors.push((0..n).map(|i| cx(u[(i, j)], -u[(i, j + 1)])).collect());
            j += 2;
        }
    }
    Ok((values, vectors))
}

/// An order putting each conjugate pair together, positive imaginary part first.
fn pair_order(values: &[Complex]) -> Vec<usize> {
    let n = values.len();
    let mut used = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for j in 0..n {
        if used[j] {
            continue;
        }
        let v = values[j];
        if v.im == 0.0 {
            used[j] = true;
            order.push(j);
            continue;
        }
        // The partner: the unused value closest to the conjugate.
        let partner = (0..n)
            .filter(|&k| k != j && !used[k] && values[k].im != 0.0 && values[k].im.signum() != v.im.signum())
            .min_by(|&a, &b| (values[a] - v.conjugate()).modulus().total_cmp(&(values[b] - v.conjugate()).modulus()));
        used[j] = true;
        match partner {
            Some(k) => {
                used[k] = true;
                let (first, second) = if v.im > 0.0 { (j, k) } else { (k, j) };
                order.push(first);
                order.push(second);
            }
            None => order.push(j),
        }
    }
    order
}

/// Apply the conventions: unit norm, largest component real and positive, and
/// the second member of each conjugate pair exactly conjugate to the first.
fn conventional_vectors(values: &[Complex], mut vectors: Vec<Vec<Complex>>) -> Vec<Vec<Complex>> {
    for v in vectors.iter_mut() {
        normalise_phase(v);
    }
    for j in 1..values.len() {
        if values[j].im < 0.0 && values[j - 1].im > 0.0 && (values[j] - values[j - 1].conjugate()).modulus() <= 1e-12 * values[j].modulus().max(1.0) {
            vectors[j] = vectors[j - 1].iter().map(|z| z.conjugate()).collect();
        }
    }
    vectors
}

/// Unit 2-norm, with the largest-modulus component real and positive (the
/// lowest index wins a tie).
fn normalise_phase(v: &mut [Complex]) {
    let norm = complex::norm2(v);
    if norm == 0.0 {
        return;
    }
    let (k, _) = v.iter().enumerate().fold((0, -1.0f64), |best, (i, z)| if z.modulus() > best.1 + 1e-14 * best.1.abs() { (i, z.modulus()) } else { best });
    let phase = v[k] / cx(v[k].modulus(), 0.0);
    let factor = ONE / (phase * cx(norm, 0.0));
    complex::scale(v, factor);
    v[k].im = 0.0;
}

/// The number of eigenvalues with Re μ > `tol` (§6.2).
pub fn unstable_dimension(values: &[Complex], tol: f64) -> usize {
    values.iter().filter(|z| z.re > tol).count()
}

/// Scale `p` so that `⟨p, q⟩ = 1` (Hermitian, conjugate-linear in `p`).
/// Returns false if `⟨p, q⟩` is numerically zero.
pub fn normalise_adjoint(p: &mut [Complex], q: &[Complex]) -> bool {
    let ip = complex::dot(p, q);
    if ip.modulus() < 1e-300 {
        return false;
    }
    // ⟨p, q⟩ is conjugate-linear in p, so dividing p by conj(⟨p, q⟩) makes it exactly 1.
    complex::scale(p, ONE / ip.conjugate());
    true
}

/// Solve `A x = b` for a symmetric positive definite A by faer's (blocked)
/// Cholesky factorisation, falling back to the LU when A is not numerically
/// positive definite. For the Levenberg-Marquardt normal equations, which are
/// dense even when J is sparse: our LU took 5 s on a 1290 x 1290 one (a
/// cycle branch's start), and the correction can take ten of them.
pub fn solve_spd(a: &Matrix, b: &[f64]) -> Result<Vec<f64>, SolveStatus> {
    // pkt-bif: faer's low-level Cholesky with the parallelism passed in (was
    // `set_global_parallelism` plus `Mat::llt`, which factors the same way).
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::cholesky::llt;
    let n = a.rows();
    if !a.is_square() || b.len() != n {
        return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("solve_spd: a {}x{} matrix and a right-hand side of length {}", a.rows(), a.cols(), b.len())));
    }
    let mut l = faer::Mat::<f64>::zeros(n, n);
    for j in 0..n {
        for i in j..n {
            l[(i, j)] = a[(i, j)];
        }
    }
    let scratch = llt::factor::cholesky_in_place_scratch::<f64>(n, PAR, Default::default());
    let factored = llt::factor::cholesky_in_place(l.as_mut(), Default::default(), PAR, MemStack::new(&mut MemBuffer::new(scratch)), Default::default());
    match factored {
        Ok(_) => {
            let mut x = faer::Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
            let scratch = llt::solve::solve_in_place_scratch::<f64>(n, 1, PAR);
            llt::solve::solve_in_place_with_conj(l.as_ref(), faer::Conj::No, x.as_mut(), PAR, MemStack::new(&mut MemBuffer::new(scratch)));
            let x: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
            if x.iter().all(|v| v.is_finite()) {
                return Ok(x);
            }
            Lu::new(a)?.solve(b)
        }
        Err(_) => Lu::new(a)?.solve(b),
    }
}

// ---- SVD and null vectors ---------------------------------------------------------------

/// The full SVD `A = U · diag(s) · Vᵀ`, with U (m×m) and Vᵀ (n×n), singular
/// values in decreasing order. Needed where both null spaces matter: the
/// algebraic branching equation (§6.4) spans tangents with the right null
/// space and projects with the left one.
pub fn svd_full(a: &Matrix) -> Result<(Matrix, Vec<f64>, Matrix), SolveStatus> {
    // pkt-bif: faer's low-level SVD (full U and V, as `Mat::svd`) with the
    // parallelism passed in, instead of `set_global_parallelism`.
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::svd::{self as fsvd, ComputeSvdVectors};
    let (m, n) = (a.rows(), a.cols());
    let k = m.min(n);
    let (mut su, mut sv, mut sd) = (faer::Mat::<f64>::zeros(m, m), faer::Mat::<f64>::zeros(n, n), faer::diag::Diag::<f64>::zeros(k));
    let scratch = fsvd::svd_scratch::<f64>(m, n, ComputeSvdVectors::Full, ComputeSvdVectors::Full, PAR, Default::default());
    fsvd::svd(a.faer(), sd.as_mut(), Some(su.as_mut()), Some(sv.as_mut()), PAR, MemStack::new(&mut MemBuffer::new(scratch)), Default::default())
        .map_err(|e| SolveStatus::fail(SolveCode::LinAlgError, format!("SVD failed: {e:?}")))?;
    struct Svd {
        u: faer::Mat<f64>,
        v: faer::Mat<f64>,
        s: faer::diag::Diag<f64>,
    }
    #[allow(non_snake_case)]
    impl Svd {
        fn U(&self) -> faer::MatRef<'_, f64> {
            self.u.as_ref()
        }
        fn V(&self) -> faer::MatRef<'_, f64> {
            self.v.as_ref()
        }
        fn S(&self) -> faer::diag::DiagRef<'_, f64> {
            self.s.as_ref()
        }
    }
    let svd = Svd { u: su, v: sv, s: sd };
    let mut s: Vec<(usize, f64)> = (0..k).map(|i| (i, svd.S()[i])).collect();
    // Decreasing order, whatever order faer returns them in.
    s.sort_by(|a, b| b.1.total_cmp(&a.1));
    let order: Vec<usize> = s.iter().map(|(i, _)| *i).chain(k..n.max(m)).collect();
    let u = Matrix::from_fn(m, m, |i, j| svd.U()[(i, if j < k { order[j] } else { j })]);
    let vt = Matrix::from_fn(n, n, |i, j| svd.V()[(j, if i < k { order[i] } else { i })]);
    Ok((u, s.iter().map(|(_, v)| *v).collect(), vt))
}

/// The right null vector of an m×n matrix (m < n expected): the right singular
/// vector of the smallest singular value, normalised. Used for the initial
/// tangent (§6.1). Returns the vector and the smallest singular value (0 when
/// m < n, where the null space exists by construction).
pub fn null_vector(a: &Matrix) -> Result<(Vec<f64>, f64), SolveStatus> {
    let (m, n) = (a.rows(), a.cols());
    if m == 0 || n == 0 {
        return Err(SolveStatus::fail(SolveCode::InvalidInput, "null vector of an empty matrix"));
    }
    let (_, s, vt) = svd_full(a)?;
    let v = vt.row(n - 1);
    let smallest = if m >= n { s[n - 1] } else { 0.0 };
    Ok((v, smallest))
}
