//! SciPy's iterative trust-region subproblem of TRF (`tr_solver = "lsmr"`): ports of
//! `scipy.sparse.linalg.lsmr` (SciPy 1.18.1, `_isolve/lsmr.py`, with `_sym_ortho` of `lsqr.py`), of
//! `solve_trust_region_2d`, `right_multiplied_operator` and `regularized_lsq_operator` (`optimize/_lsq/common.py`),
//! and of the 2-D subspace model TRF builds from them (`optimize/_lsq/trf.py`).
//!
//! Per outer iteration: the Gauss-Newton step `gn_h` of the scaled Jacobian `J_h = J diag(d)` (bounded: of
//! `[J_h; diag((diag_h + reg)^½)]` against `[f; 0]`) by LSMR, the plane `S` spanned by `g_h` and `gn_h`
//! (orthonormalised by a Householder QR, as LAPACK's `geqrf` / `orgqr` do), and the 2 x 2 model
//! `B_S = (J_h S)ᵀ (J_h S) + Sᵀ diag(diag_h) S`, `g_S = Sᵀ g_h`. Per trial the step is `S p_S`, `p_S` the solution
//! of the 2-D trust-region problem (a Cholesky step when it is inside the radius, else a root of SciPy's quartic,
//! from the eigenvalues of its companion matrix, as `numpy.roots` finds them).
//!
//! The arithmetic is SciPy's in SciPy's order; the sums of products (`dot`, `norm`, `J v`) are this crate's
//! kernels instead of BLAS, so the iterates agree with SciPy's to rounding. The elementwise updates of LSMR are
//! written as separate multiplies and adds (NumPy's `x += c * h` rounds twice), not fused.

use crate::common::{minimize_quadratic_1d, norm};
use crate::kernels::dot;

/// Settings of LSMR and of TRF's use of it (SciPy's `tr_options` for `tr_solver = "lsmr"`; SciPy's defaults).
#[derive(Debug, Clone, PartialEq)]
pub struct LsmrOptions {
    /// `regularize` (TRF): add `reg = -ag_value / Δ²` to the damping, from the Cauchy step's model value
    pub regularize: bool,
    /// LSMR's `damp` (added to the regularisation in TRF without bounds: `(damp² + reg)^½`)
    pub damp: f64,
    /// LSMR's `atol`
    pub atol: f64,
    /// LSMR's `btol`
    pub btol: f64,
    /// LSMR's `conlim`
    pub conlim: f64,
    /// LSMR's `maxiter` (`None`: the operator's smaller dimension, SciPy's default)
    pub maxiter: Option<usize>,
}

impl Default for LsmrOptions {
    fn default() -> Self {
        LsmrOptions { regularize: true, damp: 0.0, atol: 1e-6, btol: 1e-6, conlim: 1e8, maxiter: None }
    }
}

/// `J_h = J diag(d)` (row-major `m x n` `J`), with an optional regularising diagonal block below it
/// (`regularized_lsq_operator(J_h, reg)`: `[J_h; diag(reg)]`).
pub struct ScaledOp<'a> {
    j: &'a [f64],
    d: &'a [f64],
    reg: Option<&'a [f64]>,
    m: usize,
    n: usize,
}

impl<'a> ScaledOp<'a> {
    /// `right_multiplied_operator(J, d)`.
    pub fn new(j: &'a [f64], d: &'a [f64], m: usize, n: usize) -> Self {
        ScaledOp { j, d, reg: None, m, n }
    }
    /// `regularized_lsq_operator(J_h, reg)`.
    pub fn with_reg(mut self, reg: &'a [f64]) -> Self {
        self.reg = Some(reg);
        self
    }
    /// Rows of the operator (`m`, or `m + n` with the regularising block).
    pub fn rows(&self) -> usize {
        self.m + if self.reg.is_some() { self.n } else { 0 }
    }
    /// `J_h x` into `out[..m]` (`J.matvec(x * d)`), then `reg * x` into `out[m..]` with the regularising block.
    pub fn matvec(&self, x: &[f64], out: &mut [f64], tmp: &mut [f64]) {
        let n = self.n;
        for k in 0..n {
            tmp[k] = x[k] * self.d[k];
        }
        for (o, row) in out[..self.m].iter_mut().zip(self.j.chunks_exact(n)) {
            *o = dot(row, &tmp[..n]);
        }
        if let Some(reg) = self.reg {
            for k in 0..n {
                out[self.m + k] = reg[k] * x[k];
            }
        }
    }
    /// `d * (Jᵀ y[..m])`, plus `reg * y[m..]` with the regularising block, into `out`.
    pub fn rmatvec(&self, y: &[f64], out: &mut [f64]) {
        let n = self.n;
        out.iter_mut().for_each(|v| *v = 0.0);
        // Jᵀ y as a sum of rows in order (no fused multiply-add)
        for (row, &yi) in self.j.chunks_exact(n).zip(&y[..self.m]) {
            for k in 0..n {
                out[k] += yi * row[k];
            }
        }
        for k in 0..n {
            out[k] *= self.d[k];
        }
        if let Some(reg) = self.reg {
            for k in 0..n {
                out[k] += reg[k] * y[self.m + k];
            }
        }
    }
}

fn sign(a: f64) -> f64 {
    if a.is_nan() {
        f64::NAN
    } else if a > 0.0 {
        1.0
    } else if a < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `_sym_ortho(a, b)` of `lsqr.py`: a stable Givens rotation `(c, s, r)`.
fn sym_ortho(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (sign(a), 0.0, a.abs())
    } else if a == 0.0 {
        (0.0, sign(b), b.abs())
    } else if b.abs() > a.abs() {
        let tau = a / b;
        let s = sign(b) / (1.0 + tau * tau).sqrt();
        let c = s * tau;
        (c, s, b / s)
    } else {
        let tau = b / a;
        let c = sign(a) / (1.0 + tau * tau).sqrt();
        let s = c * tau;
        (c, s, a / c)
    }
}

fn scale_by(v: &mut [f64], c: f64) {
    for x in v {
        *x *= c;
    }
}

/// `lsmr(A, b, damp, atol, btol, conlim, maxiter)[0]` with `x0 = None`, into `x`; returns `(istop, itn)`.
pub fn lsmr(op: &ScaledOp, b: &[f64], damp: f64, o: &LsmrOptions, x: &mut [f64]) -> (u32, usize) {
    let (m, n) = (op.rows(), op.n);
    debug_assert_eq!(b.len(), m);
    let maxiter = o.maxiter.unwrap_or(m.min(n));
    let mut tmp = vec![0.0; n];
    let mut av = vec![0.0; m];
    let mut atu = vec![0.0; n];
    let mut u = b.to_vec();
    let normb = norm(b);
    x.iter_mut().for_each(|v| *v = 0.0);
    let mut beta = normb;
    let mut v = vec![0.0; n];
    let mut alpha;
    if beta > 0.0 {
        scale_by(&mut u, 1.0 / beta);
        op.rmatvec(&u, &mut v);
        alpha = norm(&v);
    } else {
        alpha = 0.0;
    }
    if alpha > 0.0 {
        scale_by(&mut v, 1.0 / alpha);
    }
    let mut itn = 0usize;
    let mut zetabar = alpha * beta;
    let mut alphabar = alpha;
    let mut rho = 1.0f64;
    let mut rhobar = 1.0f64;
    let mut cbar = 1.0f64;
    let mut sbar = 0.0f64;
    let mut h = v.clone();
    let mut hbar = vec![0.0; n];
    let mut betadd = beta;
    let mut betad = 0.0f64;
    let mut rhodold = 1.0f64;
    let mut tautildeold = 0.0f64;
    let mut thetatilde = 0.0f64;
    let mut zeta = 0.0f64;
    let mut dsum = 0.0f64;
    let mut norm_a2 = alpha * alpha;
    let mut maxrbar = 0.0f64;
    let mut minrbar = 1e100f64;
    let ctol = if o.conlim > 0.0 { 1.0 / o.conlim } else { 0.0 };
    let mut istop = 0u32;
    let normar = alpha * beta;
    if normar == 0.0 || normb == 0.0 {
        return (istop, itn);
    }
    while itn < maxiter {
        itn += 1;
        // beta u = A v - alpha u; alpha v = Aᵀ u - beta v
        op.matvec(&v, &mut av, &mut tmp);
        for i in 0..m {
            u[i] *= -alpha;
            u[i] += av[i];
        }
        beta = norm(&u);
        if beta > 0.0 {
            scale_by(&mut u, 1.0 / beta);
            op.rmatvec(&u, &mut atu);
            for k in 0..n {
                v[k] *= -beta;
                v[k] += atu[k];
            }
            alpha = norm(&v);
            if alpha > 0.0 {
                scale_by(&mut v, 1.0 / alpha);
            }
        }
        let (chat, shat, alphahat) = sym_ortho(alphabar, damp);
        let rhoold = rho;
        let (c, s, rho_new) = sym_ortho(alphahat, beta);
        rho = rho_new;
        let thetanew = s * alpha;
        alphabar = c * alpha;
        let rhobarold = rhobar;
        let zetaold = zeta;
        let thetabar = sbar * rho;
        let rhotemp = cbar * rho;
        let (cb, sb, rb) = sym_ortho(cbar * rho, thetanew);
        cbar = cb;
        sbar = sb;
        rhobar = rb;
        zeta = cbar * zetabar;
        zetabar = -sbar * zetabar;
        let ch = -(thetabar * rho / (rhoold * rhobarold));
        let cx = zeta / (rho * rhobar);
        let chh = -(thetanew / rho);
        for k in 0..n {
            hbar[k] *= ch;
            hbar[k] += h[k];
            x[k] += cx * hbar[k];
            h[k] *= chh;
            h[k] += v[k];
        }
        // estimate of ||r||
        let betaacute = chat * betadd;
        let betacheck = -shat * betadd;
        let betahat = c * betaacute;
        betadd = -s * betaacute;
        let thetatildeold = thetatilde;
        let (ctildeold, stildeold, rhotildeold) = sym_ortho(rhodold, thetabar);
        thetatilde = stildeold * rhobar;
        rhodold = ctildeold * rhobar;
        betad = -stildeold * betad + ctildeold * betahat;
        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold;
        let taud = (zeta - thetatilde * tautildeold) / rhodold;
        dsum += betacheck * betacheck;
        let normr = (dsum + (betad - taud) * (betad - taud) + betadd * betadd).sqrt();
        // estimate ||A|| and cond(A)
        norm_a2 += beta * beta;
        let norm_a = norm_a2.sqrt();
        norm_a2 += alpha * alpha;
        maxrbar = maxrbar.max(rhobarold);
        if itn > 1 {
            minrbar = minrbar.min(rhobarold);
        }
        let cond_a = maxrbar.max(rhotemp) / minrbar.min(rhotemp);
        // convergence tests
        let normar = zetabar.abs();
        let normx = norm(x);
        let test1 = normr / normb;
        let test2 = if norm_a * normr != 0.0 { normar / (norm_a * normr) } else { f64::INFINITY };
        let test3 = 1.0 / cond_a;
        let t1 = test1 / (1.0 + norm_a * normx / normb);
        let rtol = o.btol + o.atol * norm_a * normx / normb;
        if itn >= maxiter {
            istop = 7;
        }
        if 1.0 + test3 <= 1.0 {
            istop = 6;
        }
        if 1.0 + test2 <= 1.0 {
            istop = 5;
        }
        if 1.0 + t1 <= 1.0 {
            istop = 4;
        }
        if test3 <= ctol {
            istop = 3;
        }
        if test2 <= o.atol {
            istop = 2;
        }
        if test1 <= rtol {
            istop = 1;
        }
        if istop > 0 {
            break;
        }
    }
    (istop, itn)
}

/// `S, _ = qr(np.vstack((a, b)).T, mode="economic")`: the `n x 2` orthonormal factor, columns into `q0`, `q1`, as
/// LAPACK's `dgeqr2` (Householder reflectors from `dlarfg`) and `dorg2r` form it. `n >= 2`.
pub fn qr2(a: &[f64], b: &[f64], q0: &mut [f64], q1: &mut [f64]) {
    let n = a.len();
    debug_assert!(n >= 2);
    let mut c0 = a.to_vec();
    let mut c1 = b.to_vec();
    // dlarfg on c0[0], c0[1..]
    let tau0 = larfg(&mut c0);
    // apply H0 = I - tau0 v vᵀ (v = [1; c0[1..]]) to c1 from the left
    if tau0 != 0.0 {
        let mut w = c1[0];
        for i in 1..n {
            w += c0[i] * c1[i];
        }
        let tw = tau0 * w;
        c1[0] -= tw;
        for i in 1..n {
            c1[i] -= tw * c0[i];
        }
    }
    // dlarfg on c1[1], c1[2..]
    let tau1 = larfg(&mut c1[1..]);
    // dorg2r, i = 1: column 1 of Q is H1 e1 (rows 1..)
    q1[0] = 0.0;
    q1[1] = 1.0 - tau1;
    for i in 2..n {
        q1[i] = -tau1 * c1[i];
    }
    // i = 0: apply H0 to column 1, then form column 0
    {
        let mut w = q1[0];
        for i in 1..n {
            w += c0[i] * q1[i];
        }
        if tau0 != 0.0 {
            let tw = tau0 * w;
            q1[0] -= tw;
            for i in 1..n {
                q1[i] -= tw * c0[i];
            }
        }
    }
    q0[0] = 1.0 - tau0;
    for i in 1..n {
        q0[i] = -tau0 * c0[i];
    }
}

/// LAPACK's `dlarfg` on `x = [alpha; rest]`: overwrites `x[0]` with `beta`, `x[1..]` with the reflector's tail;
/// returns `tau` (0: `H = I`).
fn larfg(x: &mut [f64]) -> f64 {
    let alpha = x[0];
    let xnorm = norm(&x[1..]);
    if xnorm == 0.0 {
        return 0.0;
    }
    let beta = -libm::hypot(alpha, xnorm).copysign(alpha);
    let tau = (beta - alpha) / beta;
    let sc = 1.0 / (alpha - beta);
    for v in &mut x[1..] {
        *v *= sc;
    }
    x[0] = beta;
    tau
}

/// Why the 2-D subproblem has no answer (SciPy raises).
#[derive(Debug, Clone, PartialEq)]
pub enum TwoDError {
    /// the quartic's coefficients are not finite (`numpy.linalg.eigvals` raises `LinAlgError`)
    NonFinite,
    /// the eigenvalue solver failed
    Eigen,
    /// no real root (`np.argmin` of an empty array raises `ValueError`)
    NoRealRoot,
}

/// `np.roots(c)`: the roots of `c[0] x^k + ... + c[k]`, leading zeros dropped, trailing zeros roots at 0; the real
/// ones (imaginary part exactly 0, `np.isreal`) in the order `eigvals` returns them.
fn real_roots(c: &[f64; 5]) -> Result<Vec<f64>, TwoDError> {
    let nz: Vec<usize> = (0..5).filter(|&i| c[i] != 0.0).collect();
    if nz.is_empty() {
        return Ok(Vec::new());
    }
    let (first, last) = (nz[0], *nz.last().unwrap());
    let trailing = 4 - last;
    let p = &c[first..=last];
    let deg = p.len() - 1;
    let mut out = Vec::new();
    if deg > 0 {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(TwoDError::NonFinite);
        }
        let mut a = faer::Mat::<f64>::zeros(deg, deg);
        for i in 1..deg {
            a[(i, i - 1)] = 1.0;
        }
        for k in 0..deg {
            a[(0, k)] = -p[k + 1] / p[0];
        }
        if !(0..deg).all(|k| a[(0, k)].is_finite()) {
            return Err(TwoDError::NonFinite);
        }
        let ev = a.eigenvalues().map_err(|_| TwoDError::Eigen)?;
        out.extend(ev.iter().filter(|z| z.im == 0.0).map(|z| z.re));
    }
    out.extend(std::iter::repeat_n(0.0, trailing));
    Ok(out)
}

/// `solve_trust_region_2d(B, g, Delta)` -> `(p, newton_step)`.
pub fn solve_trust_region_2d(b: &[[f64; 2]; 2], g: &[f64; 2], delta: f64) -> Result<([f64; 2], bool), TwoDError> {
    // cho_factor and cho_solve check their input (`ValueError` on a non-finite entry)
    if !(b.iter().flatten().all(|v| v.is_finite()) && g.iter().all(|v| v.is_finite())) {
        return Err(TwoDError::NonFinite);
    }
    // cho_factor (upper, LAPACK dpotrf) and cho_solve
    let r00 = b[0][0];
    if r00 > 0.0 {
        let r00 = r00.sqrt();
        let r01 = b[0][1] / r00;
        let t = b[1][1] - r01 * r01;
        if t > 0.0 {
            let r11 = t.sqrt();
            // Rᵀ y = g, R p = y
            let y0 = g[0] / r00;
            let y1 = (g[1] - r01 * y0) / r11;
            let p1 = y1 / r11;
            let p0 = (y0 - r01 * p1) / r00;
            let p = [-p0, -p1];
            if p[0] * p[0] + p[1] * p[1] <= delta * delta {
                return Ok((p, true));
            }
        }
    }
    let d2 = delta * delta;
    let a = b[0][0] * d2;
    let bb = b[0][1] * d2;
    let c = b[1][1] * d2;
    let d = g[0] * delta;
    let f = g[1] * delta;
    let coeffs = [-bb + d, 2.0 * (a - c + f), 6.0 * bb, 2.0 * (-a + c + f), -bb - d];
    let t = real_roots(&coeffs)?;
    if t.is_empty() {
        return Err(TwoDError::NoRealRoot);
    }
    let mut best: Option<(f64, [f64; 2])> = None;
    for &ti in &t {
        let den = 1.0 + ti * ti;
        let p = [delta * (2.0 * ti / den), delta * ((1.0 - ti * ti) / den)];
        let bp = [b[0][0] * p[0] + b[0][1] * p[1], b[1][0] * p[0] + b[1][1] * p[1]];
        let value = 0.5 * (p[0] * bp[0] + p[1] * bp[1]) + (g[0] * p[0] + g[1] * p[1]);
        // np.argmin: the first NaN, else the first minimum
        match best {
            Some((bv, _)) if bv.is_nan() => {}
            Some((bv, _)) if !(value < bv) && !value.is_nan() => {}
            _ => best = Some((value, p)),
        }
    }
    Ok((best.unwrap().1, false))
}

/// The 2-D subspace model of one outer iteration and the scaled Jacobian's quadratics (SciPy's
/// `evaluate_quadratic` and `build_quadratic_1d` on `J_h` and `diag_h`, in SciPy's order).
pub struct Subspace {
    m: usize,
    n: usize,
    s0: Vec<f64>,
    s1: Vec<f64>,
    b: [[f64; 2]; 2],
    g: [f64; 2],
    /// `diag_h` (bounded), else empty
    diag: Vec<f64>,
    /// `d` of `J_h = J diag(d)`
    d: Vec<f64>,
    /// a copy of `J` (row-major), for the quadratics of `select_step`
    j: Vec<f64>,
    /// LSMR iterations, summed over the outer iterations (diagnostics)
    pub lsmr_iterations: usize,
    /// LSMR solves (diagnostics)
    pub lsmr_solves: usize,
}

impl Subspace {
    /// An empty model for `m x n` Jacobians.
    pub fn new(m: usize, n: usize) -> Self {
        Subspace {
            m,
            n,
            s0: vec![0.0; n],
            s1: vec![0.0; n],
            b: [[0.0; 2]; 2],
            g: [0.0; 2],
            diag: Vec::new(),
            d: vec![0.0; n],
            j: vec![0.0; m * n],
            lsmr_iterations: 0,
            lsmr_solves: 0,
        }
    }

    fn op(&self) -> ScaledOp<'_> {
        ScaledOp::new(&self.j, &self.d, self.m, self.n)
    }

    fn jh(&self, s: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.m];
        let mut tmp = vec![0.0; self.n];
        self.op().matvec(s, &mut out, &mut tmp);
        out
    }

    fn diag_dot(&self, a: &[f64], b: &[f64]) -> f64 {
        // np.dot(a * diag, b)
        let t: Vec<f64> = a.iter().zip(&self.diag).map(|(x, d)| x * d).collect();
        dot(&t, b)
    }

    /// `evaluate_quadratic(J_h, g, s, diag=diag_h)`.
    pub fn evaluate(&self, g: &[f64], s: &[f64]) -> f64 {
        let js = self.jh(s);
        let mut q = dot(&js, &js);
        if !self.diag.is_empty() {
            q += self.diag_dot(s, s);
        }
        let l = dot(s, g);
        0.5 * q + l
    }

    /// `build_quadratic_1d(J_h, g, s, diag=diag_h)`.
    pub fn quad_1d(&self, g: &[f64], s: &[f64]) -> (f64, f64) {
        let v = self.jh(s);
        let mut a = dot(&v, &v);
        if !self.diag.is_empty() {
            a += self.diag_dot(s, s);
        }
        a *= 0.5;
        (a, dot(g, s))
    }

    /// `build_quadratic_1d(J_h, g, s, diag=diag_h, s0=s0)`.
    pub fn quad_1d_s0(&self, g: &[f64], s: &[f64], s0: &[f64]) -> (f64, f64, f64) {
        let v = self.jh(s);
        let mut a = dot(&v, &v);
        if !self.diag.is_empty() {
            a += self.diag_dot(s, s);
        }
        a *= 0.5;
        let mut b = dot(g, s);
        let u = self.jh(s0);
        b += dot(&u, &v);
        let mut c = 0.5 * dot(&u, &u) + dot(g, s0);
        if !self.diag.is_empty() {
            b += self.diag_dot(s0, s);
            c += 0.5 * self.diag_dot(s0, s0);
        }
        (a, b, c)
    }

    /// The model of TRF's outer iteration: `J`, `d`, `diag_h` (`None` without bounds), `f`, `g_h = d g`, `Δ`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(&mut self, j: &[f64], d: &[f64], diag_h: Option<&[f64]>, f: &[f64], g_h: &[f64], delta: f64, o: &LsmrOptions) {
        let (m, n) = (self.m, self.n);
        self.j.copy_from_slice(j);
        self.d.copy_from_slice(d);
        self.diag.clear();
        if let Some(dh) = diag_h {
            self.diag.extend_from_slice(dh);
        }
        let mut reg_term = 0.0;
        if o.regularize {
            let ng: Vec<f64> = g_h.iter().map(|v| -v).collect();
            let (a, b) = self.quad_1d(g_h, &ng);
            let to_tr = delta / norm(g_h);
            let ag_value = minimize_quadratic_1d(a, b, 0.0, to_tr, 0.0).1;
            reg_term = -ag_value / (delta * delta);
        }
        let mut gn_h = vec![0.0; n];
        let (_, itn) = if let Some(dh) = diag_h {
            let reg: Vec<f64> = dh.iter().map(|v| (v + reg_term).sqrt()).collect();
            let op = ScaledOp::new(&self.j, &self.d, m, n).with_reg(&reg);
            let mut fa = vec![0.0; m + n];
            fa[..m].copy_from_slice(f);
            lsmr(&op, &fa, o.damp, o, &mut gn_h)
        } else {
            let damp_full = (o.damp * o.damp + reg_term).sqrt();
            lsmr(&self.op(), f, damp_full, o, &mut gn_h)
        };
        self.lsmr_iterations += itn;
        self.lsmr_solves += 1;
        let (mut s0, mut s1) = (std::mem::take(&mut self.s0), std::mem::take(&mut self.s1));
        qr2(g_h, &gn_h, &mut s0, &mut s1);
        let js0 = self.jh(&s0);
        let js1 = self.jh(&s1);
        let cols = [&s0, &s1];
        let js = [&js0, &js1];
        for a in 0..2 {
            for b in 0..2 {
                let mut v = dot(js[a], js[b]);
                if !self.diag.is_empty() {
                    v += self.diag_dot(cols[a], cols[b]);
                }
                self.b[a][b] = v;
            }
        }
        self.g = [dot(&s0, g_h), dot(&s1, g_h)];
        self.s0 = s0;
        self.s1 = s1;
    }

    /// `p_S, _ = solve_trust_region_2d(B_S, g_S, Δ); p_h = S p_S`, into `p_h`.
    pub fn step(&self, delta: f64, p_h: &mut [f64]) -> Result<(), TwoDError> {
        let (p, _) = solve_trust_region_2d(&self.b, &self.g, delta)?;
        for k in 0..self.n {
            p_h[k] = self.s0[k] * p[0] + self.s1[k] * p[1];
        }
        Ok(())
    }
}
