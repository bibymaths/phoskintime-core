//! Normal-form coefficients at a located codimension-1 bifurcation
//! (specification §6.4; Kuznetsov, *Elements of Applied Bifurcation Theory*,
//! ch. 5 and §10.2). These turn "a Hopf is here" into "a supercritical Hopf is
//! here": whether a stable limit cycle emerges or an unstable one collapses.
//!
//! **Fold.** With `A q = 0`, `Aᵀ p = 0`, `⟨p, q⟩ = 1`:
//! `a = ½ ⟨p, B(q, q)⟩`. Non-degenerate when a ≠ 0; a = 0 signals a cusp.
//!
//! The sign of a is a convention, not a fact: q → −q leaves B(q,q) alone but
//! forces p → −p, so a → −a. q is therefore fixed with its largest-magnitude
//! component positive (lowest index on a tie). That makes the sign
//! reproducible, not basis-independent; the invariant content is a ≠ 0.
//!
//! **Hopf.** With `A q = iω q`, `Aᵀ p = −iω p`, `⟨q, q⟩ = 1`, `⟨p, q⟩ = 1`,
//! the first Lyapunov coefficient
//!
//! ```text
//! l1 = 1/(2ω) Re[ ⟨p, C(q,q,q̄)⟩ − 2⟨p, B(q, A⁻¹B(q,q̄))⟩ + ⟨p, B(q̄, (2iωI − A)⁻¹B(q,q))⟩ ]
//! ```
//!
//! l1 < 0: supercritical (a stable cycle emerges); l1 > 0: subcritical (an
//! unstable cycle, hysteresis); l1 ≈ 0: a Bautin point. MatCont reports l1·ω —
//! the same sign under a different normalisation — so both are recorded; the
//! two coincide when ω = 1, which is why the Brusselator never shows it.
//!
//! The inner product is Hermitian, conjugate-linear in its first argument.
//! LAPACK's (and [`crate::linalg::eigen`]'s) left eigenvectors satisfy
//! `Aᵀ p = conj(μ) p`, which for μ = iω is exactly the p wanted. The complex
//! solve is done as the real 2n × 2n system
//! `[−A −2ωI; 2ωI −A][x; y] = [b_re; b_im]`.

use crate::complex::{self, Complex, cx};
use crate::derivatives::FdDirectional;
use crate::bordered::{BorderedSolver, DirectBordered};
use crate::linalg::{Lu, eigen, normalise_adjoint, null_vector};
use crate::matrix::{Matrix, dot, norm_inf, norm2};
use crate::problem::BifurcationProblem;

/// Below this fraction of the size of the terms that form it, a coefficient is
/// reported as degenerate rather than given a confident sign: the third
/// derivative is good to about 1e-4 relative (§3.3).
pub const DEFAULT_DEGENERATE_TOL: f64 = 1e-4;

#[derive(Clone, Debug, PartialEq)]
pub struct FoldCoefficients {
    pub a: f64,
    /// The null vector, unit length, its largest-magnitude component positive.
    pub q: Vec<f64>,
    /// |μ| of the critical eigenvalue.
    pub smallest_eigenvalue: f64,
    /// a is near zero relative to the terms forming it: a cusp is suspected.
    pub degenerate: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HopfCoefficients {
    /// Kuznetsov's normalisation; MatCont's is `l1 * omega`.
    pub l1: f64,
    pub omega: f64,
    /// How close the critical pair sits to the imaginary axis.
    pub critical_real_part: f64,
    /// l1 is near zero relative to the terms forming it: a Bautin point is suspected.
    pub degenerate: bool,
    pub detail: String,
}

impl HopfCoefficients {
    /// The first Lyapunov coefficient as MatCont reports it.
    pub fn l1_matcont(&self) -> f64 {
        self.l1 * self.omega
    }
}

pub struct NormalFormCalculator<'a, P: BifurcationProblem + ?Sized> {
    problem: &'a P,
    pub derivatives: FdDirectional<'a, P>,
    pub degenerate_tol: f64,
}

impl<'a, P: BifurcationProblem + ?Sized> NormalFormCalculator<'a, P> {
    pub fn new(problem: &'a P) -> Self {
        Self { problem, derivatives: FdDirectional::new(problem), degenerate_tol: DEFAULT_DEGENERATE_TOL }
    }

    fn jacobian(&self, u: &[f64], lambda: &[f64]) -> Matrix {
        let n = self.problem.state_dim();
        let mut j = Matrix::zeros(n, n);
        self.problem.jacobian(u, lambda, &mut j);
        j
    }

    /// The fold coefficient at (u, λ). `Err` when the point is not a fold:
    /// the eigenvalue nearest zero is complex, or the eigenvectors are unusable.
    pub fn fold(&self, u: &[f64], lambda: &[f64]) -> Result<FoldCoefficients, String> {
        let n = self.problem.state_dim();
        let j = self.jacobian(u, lambda);
        let e = eigen(&j, true, true).map_err(|s| format!("the eigenvalue computation failed: {}", s.detail))?;
        let critical = (0..e.values.len()).min_by(|&a, &b| e.values[a].modulus().total_cmp(&e.values[b].modulus())).ok_or("no eigenvalues")?;
        let mu = e.values[critical];
        if mu.im.abs() > 1e-6 {
            return Err(format!("the eigenvalue nearest zero is complex ({:.4} {:+.4}i); this is not a fold", mu.re, mu.im));
        }
        // Both vectors are real, up to round-off, at a real eigenvalue.
        let mut q: Vec<f64> = e.right[critical].iter().map(|z| z.re).collect();
        let mut p: Vec<f64> = e.left[critical].iter().map(|z| z.re).collect();
        let norm = norm2(&q);
        if norm == 0.0 {
            return Err("the null eigenvector is zero".to_owned());
        }
        q.iter_mut().for_each(|v| *v /= norm);
        // The sign convention (see the module note): the largest-magnitude
        // component positive, the lowest index on a tie.
        let largest = (1..n).fold(0, |best, k| if q[k].abs() > q[best].abs() { k } else { best });
        if q[largest] < 0.0 {
            q.iter_mut().for_each(|v| *v = -*v);
        }
        let ip = dot(&p, &q);
        if ip.abs() < 1e-12 {
            return Err(format!(
                "the adjoint vector is nearly orthogonal to the null vector (<p,q> = {ip:.3e}); the fold is degenerate or the eigenvectors are unreliable"
            ));
        }
        p.iter_mut().for_each(|v| *v /= ip);

        let bqq = self.derivatives.b(u, lambda, &q, &q);
        let a = 0.5 * dot(&p, &bqq);
        // Judged against the size of the terms, not an absolute threshold: a
        // model in µM has small numbers everywhere.
        let scale = (norm_inf(&bqq) * norm_inf(&p)).max(1e-30);
        let degenerate = a.abs() < self.degenerate_tol * scale;
        let detail = if degenerate {
            format!("fold coefficient a = {a:.6} is near zero relative to the terms forming it; a cusp is suspected")
        } else {
            format!("fold: a = {a:.6}")
        };
        Ok(FoldCoefficients { a, q, smallest_eigenvalue: mu.modulus(), degenerate, detail })
    }

    /// The first Lyapunov coefficient at (u, λ), for the complex pair nearest
    /// the imaginary axis. `Err` when there is no such pair or a solve fails.
    pub fn hopf(&self, u: &[f64], lambda: &[f64]) -> Result<HopfCoefficients, String> {
        let j = self.jacobian(u, lambda);
        let e = eigen(&j, true, true).map_err(|s| format!("the eigenvalue computation failed: {}", s.detail))?;
        let critical = (0..e.values.len())
            .filter(|&k| e.values[k].im > 1e-10)
            .min_by(|&a, &b| e.values[a].re.abs().total_cmp(&e.values[b].re.abs()))
            .ok_or("no complex pair; this is not a Hopf point")?;
        let omega = e.values[critical].im;

        // ⟨q, q⟩ = 1 (the eigenvectors are unit already, but be explicit), ⟨p, q⟩ = 1.
        let mut q = e.right[critical].clone();
        let norm = complex::norm2(&q);
        if norm == 0.0 {
            return Err("the critical eigenvector is zero".to_owned());
        }
        complex::scale(&mut q, cx(1.0 / norm, 0.0));
        let mut p = e.left[critical].clone();
        if !normalise_adjoint(&mut p, &q) {
            return Err("the adjoint vector is orthogonal to the critical eigenvector; the eigenvectors are unreliable here".to_owned());
        }
        let qbar: Vec<Complex> = q.iter().map(|z| z.conjugate()).collect();
        let d = &self.derivatives;

        // h11 = B(q, q̄) is real in exact arithmetic; the imaginary part is round-off.
        let h11: Vec<f64> = d.b_complex(u, lambda, &q, &qbar).iter().map(|z| z.re).collect();
        // A is nonsingular at a Hopf point: its spectrum holds ±iω, not 0.
        let x11 = Lu::new(&j).and_then(|lu| lu.solve(&h11)).map_err(|_| {
            "the Jacobian is singular at the Hopf point: a zero eigenvalue beside the imaginary pair means a zero-Hopf point, not a Hopf".to_owned()
        })?;
        let x11c: Vec<Complex> = x11.iter().map(|v| cx(*v, 0.0)).collect();

        // h20 = B(q, q); x20 = (2iωI − A)⁻¹ h20.
        let h20 = d.b_complex(u, lambda, &q, &q);
        let x20 = solve_shifted(&j, omega, &h20)
            .ok_or_else(|| format!("(2i·{omega:.6} I − A) is singular; an eigenvalue at 2iω means a 1:2 resonance, not a simple Hopf"))?;

        let t3 = complex::dot(&p, &d.c_complex(u, lambda, &q, &q, &qbar));
        let t1 = complex::dot(&p, &d.b_complex(u, lambda, &q, &x11c));
        let t2 = complex::dot(&p, &d.b_complex(u, lambda, &qbar, &x20));
        let total = t3 - t1.scale(2.0) + t2;
        let l1 = total.re / (2.0 * omega);

        // The size of the largest contributing term, so a model in µM is not
        // called degenerate merely for being small.
        let scale = (t3.re.abs().max(2.0 * t1.re.abs()).max(t2.re.abs()) / (2.0 * omega)).max(1e-30);
        let degenerate = l1.abs() < self.degenerate_tol * scale;
        let detail = if degenerate {
            format!("l1 = {l1:.6} is near zero relative to the terms forming it; a Bautin (generalised Hopf) point is suspected")
        } else if l1 < 0.0 {
            format!("supercritical Hopf: l1 = {l1:.6} (MatCont normalisation {:.6}), omega = {omega:.6} (a stable limit cycle emerges)", l1 * omega)
        } else {
            format!("subcritical Hopf: l1 = {l1:.6} (MatCont normalisation {:.6}), omega = {omega:.6} (an unstable cycle; expect hysteresis)", l1 * omega)
        };
        Ok(HopfCoefficients { l1, omega, critical_real_part: e.values[critical].re, degenerate, detail })
    }
}

/// Solve `(2iωI − A) x = b` as the real 2n × 2n system
/// `[−A  −2ωI; 2ωI  −A] [x_re; x_im] = [b_re; b_im]`.
fn solve_shifted(a: &Matrix, omega: f64, b: &[Complex]) -> Option<Vec<Complex>> {
    let n = a.rows();
    let m = Matrix::from_fn(2 * n, 2 * n, |i, j| {
        let (bi, bj) = (i / n, j / n);
        let (ii, jj) = (i % n, j % n);
        match (bi, bj) {
            (0, 0) | (1, 1) => -a[(ii, jj)],
            (0, 1) if ii == jj => -2.0 * omega,
            (1, 0) if ii == jj => 2.0 * omega,
            _ => 0.0,
        }
    });
    let rhs: Vec<f64> = b.iter().map(|z| z.re).chain(b.iter().map(|z| z.im)).collect();
    let x = Lu::new(&m).ok()?.solve(&rhs).ok()?;
    Some((0..n).map(|i| cx(x[i], x[n + i])).collect())
}

// ---- Codimension-2 normal forms (M4; Kuznetsov, Elements, section 8.7) -------------

/// The cusp coefficient at a located cusp.
#[derive(Clone, Debug, PartialEq)]
pub struct CuspCoefficients {
    /// c in the normal form w' = c w^3 (with |q| = 1, <p,q> = 1). Its sign
    /// does not depend on the null vector's orientation (cubic in q, linear
    /// in p). c != 0: a non-degenerate cusp; c < 0 and c > 0 differ in which
    /// side of the wedge is bistable.
    pub c: f64,
    /// The null vector, unit length, its largest-magnitude component positive.
    pub q: Vec<f64>,
    pub detail: String,
}

/// The Bogdanov-Takens coefficients at a located BT point.
#[derive(Clone, Debug, PartialEq)]
pub struct BogdanovTakensCoefficients {
    /// The normal form w0' = w1, w1' = a w0^2 + b w0 w1 (Kuznetsov 8.7.2,
    /// MatCont's (a,b)). Both scale with |q0| (taken as 1) and both flip sign
    /// with q0's orientation (fixed by the usual convention, its largest
    /// component positive); a b, and so the picture, does not.
    pub a: f64,
    pub b: f64,
    /// The generalised null vectors: A q0 = 0, A q1 = q0, |q0| = 1, <q0,q1> = 0.
    pub q0: Vec<f64>,
    pub q1: Vec<f64>,
    pub detail: String,
}

/// Unit, with the largest-magnitude component positive (lowest index on a tie).
fn oriented_unit(v: &[f64]) -> Option<Vec<f64>> {
    let norm = norm2(v);
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let mut q: Vec<f64> = v.iter().map(|x| x / norm).collect();
    let largest = (1..q.len()).fold(0, |best, k| if q[k].abs() > q[best].abs() { k } else { best });
    if q[largest] < 0.0 {
        q.iter_mut().for_each(|x| *x = -*x);
    }
    Some(q)
}

/// Solve [M b; c^T 0] (x, s) = (f, 0) and return x.
fn bordered_solve(m: &Matrix, b: &[f64], c: &[f64], f: &[f64]) -> Result<Vec<f64>, String> {
    DirectBordered::new().solve(m, b, c, 0.0, f, 0.0).map(|r| r.x).map_err(|e| format!("a bordered solve failed: {}", e.detail))
}

impl<'a, P: BifurcationProblem + ?Sized> NormalFormCalculator<'a, P> {
    /// The null vectors of A and A^T from the SVD (robust at a double zero,
    /// where eigenvectors are not): q unit and oriented, p as computed.
    fn null_pair(&self, a: &Matrix) -> Result<(Vec<f64>, Vec<f64>), String> {
        let (q, _) = null_vector(a).map_err(|e| format!("the null vector: {}", e.detail))?;
        let (p, _) = null_vector(&a.transpose()).map_err(|e| format!("the adjoint null vector: {}", e.detail))?;
        Ok((oriented_unit(&q).ok_or("the null vector is zero")?, p))
    }

    /// The cusp coefficient (Kuznetsov 8.7.1):
    ///
    /// ```text
    /// c = 1/6 <p, C(q,q,q) + 3 B(q, h2)>,   A h2 = -B(q,q) + <p,B(q,q)> q,  <p, h2> = 0
    /// ```
    ///
    /// with A q = 0, A^T p = 0, |q| = 1, <p,q> = 1. At a cusp <p,B(q,q)> = 2a
    /// is zero, so the projection only removes what location error leaves.
    pub fn cusp(&self, u: &[f64], lambda: &[f64]) -> Result<CuspCoefficients, String> {
        let a = self.jacobian(u, lambda);
        let (q, mut p) = self.null_pair(&a)?;
        let ip = dot(&p, &q);
        if ip.abs() < 1e-12 {
            return Err(format!("the adjoint vector is orthogonal to the null vector (<p,q> = {ip:.3e}): a Bogdanov-Takens point, not a cusp"));
        }
        p.iter_mut().for_each(|v| *v /= ip);
        let bqq = self.derivatives.b(u, lambda, &q, &q);
        // h2 from [A q; p^T 0](h2, s) = (-B(q,q), 0): A h2 + s q = -B(q,q)
        // with <p, h2> = 0, so s = -<p, B(q,q)> takes out the q component.
        let rhs: Vec<f64> = bqq.iter().map(|v| -v).collect();
        let h2 = bordered_solve(&a, &q, &p, &rhs)?;
        let cqqq = self.derivatives.d3(u, lambda, &q);
        let bqh = self.derivatives.b(u, lambda, &q, &h2);
        let c = (dot(&p, &cqqq) + 3.0 * dot(&p, &bqh)) / 6.0;
        Ok(CuspCoefficients { c, q, detail: format!("cusp: c = {c:.6}") })
    }

    /// The Bogdanov-Takens coefficients (Kuznetsov 8.7.2):
    ///
    /// ```text
    /// a = 1/2 <p1, B(q0,q0)>,    b = <p0, B(q0,q0)> + <p1, B(q0,q1)>
    /// ```
    ///
    /// with A q0 = 0, A q1 = q0, A^T p1 = 0, A^T p0 = p1, |q0| = 1,
    /// <q0,q1> = 0, and <p0,q0> = <p1,q1> = 1, <p0,q1> = <p1,q0> = 0. The
    /// Jordan chain comes from bordered solves, not eigenvectors (which are
    /// ill-conditioned at a double zero). Adding t q0 to q1 forces p0 -> p0 -
    /// t p1 and leaves a and b alone, so <q0,q1> = 0 is only a tidy choice;
    /// the scale |q0| = 1 is the real normalisation (a, b scale with it).
    pub fn bogdanov_takens(&self, u: &[f64], lambda: &[f64]) -> Result<BogdanovTakensCoefficients, String> {
        let a = self.jacobian(u, lambda);
        let (q0, p1) = self.null_pair(&a)?;
        // A q1 = q0 (consistent at a BT, where q0 is in the range of A),
        // <q0, q1> = 0; bordered by p1, the left null vector.
        let q1 = bordered_solve(&a, &p1, &q0, &q0)?;
        // A^T p0 = p1, <p1, p0> = 0; bordered by q0.
        let mut p0 = bordered_solve(&a.transpose(), &q0, &p1, &p1)?;
        let mut p1 = p1;
        // <p1, q1> = <A^T p0, q1> = <p0, A q1> = <p0, q0>: one factor sets both
        // to 1 and keeps A^T p0 = p1.
        let s = dot(&p1, &q1);
        if s.abs() < 1e-12 {
            return Err(format!("<p1, q1> = {s:.3e}: the zero eigenvalue is not a 2x2 Jordan block here"));
        }
        p1.iter_mut().for_each(|v| *v /= s);
        p0.iter_mut().for_each(|v| *v /= s);
        // <p0, q1> = 0 by p0 -> p0 - <p0,q1> p1 (A^T p1 = 0 keeps A^T p0 = p1).
        let t = dot(&p0, &q1);
        p0.iter_mut().zip(&p1).for_each(|(x, y)| *x -= t * y);

        let b00 = self.derivatives.b(u, lambda, &q0, &q0);
        let b01 = self.derivatives.b(u, lambda, &q0, &q1);
        let a_coef = 0.5 * dot(&p1, &b00);
        let b_coef = dot(&p0, &b00) + dot(&p1, &b01);
        Ok(BogdanovTakensCoefficients {
            a: a_coef,
            b: b_coef,
            q0,
            q1,
            detail: format!("Bogdanov-Takens: (a, b) = ({a_coef:.6}, {b_coef:.6})"),
        })
    }
}
