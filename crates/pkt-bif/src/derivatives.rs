//! Directional derivatives of F and the multilinear forms built from them
//! (specification §3.3).
//!
//! The library **never forms derivative tensors**. Normal-form coefficients
//! need only multilinear forms contracted against particular vectors, and those
//! come from derivatives of `g(h) = F(u + h q)` — a function of one variable
//! whatever n is, evaluated by calling the model's own residual. Nothing is
//! asked of the model but F.
//!
//! **The stencil.** Five-point central differences give both derivatives from
//! the same five residuals:
//!
//! ```text
//! g''(0)  ≈ [−g(2h) + 16g(h) − 30g(0) + 16g(−h) − g(−2h)] / 12h²
//! g'''(0) ≈ [ g(2h) −  2g(h)          +  2g(−h) − g(−2h)] / 2h³
//! ```
//!
//! with h ≈ ε^(1/5) ≈ 1e-3 scaled by the size of u. The third derivative is good
//! to about 1e-4 relative: enough, because these coefficients decide a *sign*
//! (super- or subcritical) and scale a predictor that Newton then corrects.
//!
//! **Scaling.** The direction is normalised for the stencil and the result
//! scaled back by |q|² or |q|³: the forms are multilinear, and polarisation
//! evaluates at q + r and q − r, of different lengths, so a stencil that did not
//! scale back would evaluate a different form at each point.
//!
//! **Convention.** `B` and `C` are the raw contractions (Kuznetsov, *Elements*
//! §5.4: F(x) = Ax + ½B(x,x) + ⅙C(x,x,x) + …, the factorials belonging to the
//! Taylor series), so `D2(v) = B(v,v)` and `D3(v) = C(v,v,v)` exactly. A ½
//! hidden in B would leave the sign of l1 — and so the classification — alone
//! while silently scaling its magnitude.
//!
//! **Polarisation.**
//!
//! ```text
//! B(x,y)   = ¼  [D2(x+y) − D2(x−y)]
//! C(x,y,z) = 1/24 [D3(x+y+z) − D3(x+y−z) − D3(x−y+z) + D3(x−y−z)]
//! ```
//!
//! Complex arguments are split into real and imaginary parts, B and C being real
//! multilinear maps.

use crate::complex::{Complex, cx};
use crate::linalg::null_vector;
use crate::matrix::{Matrix, norm_inf, norm2};
use crate::problem::BifurcationProblem;

/// ε^(1/5) for doubles is about 7.4e-4.
pub const DEFAULT_RELATIVE_STEP: f64 = 1e-3;

/// Finite-difference directional derivatives of a problem's F in the state,
/// at fixed parameters.
pub struct FdDirectional<'a, P: BifurcationProblem + ?Sized> {
    problem: &'a P,
    /// The stencil's relative step. A model whose rate laws are themselves
    /// numerically differentiated may want it larger.
    pub relative_step: f64,
    /// pkt-bif: use the problem's exact second and third derivatives where it
    /// provides them ([`BifurcationProblem::second_derivative`]); default true.
    /// False: upstream's finite differences always.
    pub exact: bool,
}

/// The five-point stencil along a direction, applied to any vector function:
/// the second and third derivatives of `f(x + h q)` at h = 0. Shared with the
/// branching equation, which differentiates the defining system itself.
pub(crate) fn stencil(f: &dyn Fn(&[f64], &mut [f64]), m: usize, x: &[f64], q: &[f64], relative_step: f64) -> (Vec<f64>, Vec<f64>) {
    let norm = norm2(q);
    if norm == 0.0 {
        // The zero direction gives zero forms: the right multilinear answer.
        return (vec![0.0; m], vec![0.0; m]);
    }
    let n = x.len();
    let h = relative_step * (norm2(x) / (n.max(1) as f64).sqrt()).max(1.0);
    let at = |t: f64| -> Vec<f64> {
        let point: Vec<f64> = x.iter().zip(q).map(|(xi, qi)| xi + t * h * qi / norm).collect();
        let mut g = vec![0.0; m];
        f(&point, &mut g);
        g
    };
    let (gp2, gp1, g0, gm1, gm2) = (at(2.0), at(1.0), at(0.0), at(-1.0), at(-2.0));
    let s2 = norm * norm / (12.0 * h * h);
    let s3 = norm * norm * norm / (2.0 * h * h * h);
    let d2 = (0..m).map(|i| (-gp2[i] + 16.0 * gp1[i] - 30.0 * g0[i] + 16.0 * gm1[i] - gm2[i]) * s2).collect();
    let d3 = (0..m).map(|i| (gp2[i] - 2.0 * gp1[i] + 2.0 * gm1[i] - gm2[i]) * s3).collect();
    (d2, d3)
}

fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

fn sub(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn re(v: &[Complex]) -> Vec<f64> {
    v.iter().map(|z| z.re).collect()
}

fn im(v: &[Complex]) -> Vec<f64> {
    v.iter().map(|z| z.im).collect()
}

impl<'a, P: BifurcationProblem + ?Sized> FdDirectional<'a, P> {
    pub fn new(problem: &'a P) -> Self {
        Self { problem, relative_step: DEFAULT_RELATIVE_STEP, exact: true }
    }

    /// pkt-bif: the problem's exact `B(x, y)`, if it has one and `exact` is on.
    fn exact_b(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64]) -> Option<Vec<f64>> {
        if !self.exact {
            return None;
        }
        let mut out = vec![0.0; self.problem.state_dim()];
        self.problem.second_derivative(u, lambda, x, y, &mut out).then_some(out)
    }

    /// pkt-bif: the problem's exact `C(x, y, z)`, if it has one and `exact` is on.
    fn exact_c(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], z: &[f64]) -> Option<Vec<f64>> {
        if !self.exact {
            return None;
        }
        let mut out = vec![0.0; self.problem.state_dim()];
        self.problem.third_derivative(u, lambda, x, y, z, &mut out).then_some(out)
    }

    /// `(D2(q), D3(q))` from one set of five residuals. Multilinear in q:
    /// passing 2q scales them by 4 and 8. pkt-bif: exact where the problem
    /// provides both derivatives (and `exact` is on).
    pub fn d2_d3(&self, u: &[f64], lambda: &[f64], q: &[f64]) -> (Vec<f64>, Vec<f64>) {
        if let (Some(b), Some(c)) = (self.exact_b(u, lambda, q, q), self.exact_c(u, lambda, q, q, q)) {
            return (b, c);
        }
        let n = self.problem.state_dim();
        stencil(&|x, r| self.problem.residual(x, lambda, r), n, u, q, self.relative_step)
    }

    pub fn d2(&self, u: &[f64], lambda: &[f64], q: &[f64]) -> Vec<f64> {
        if let Some(b) = self.exact_b(u, lambda, q, q) {
            return b;
        }
        self.d2_d3(u, lambda, q).0
    }

    pub fn d3(&self, u: &[f64], lambda: &[f64], q: &[f64]) -> Vec<f64> {
        if let Some(c) = self.exact_c(u, lambda, q, q, q) {
            return c;
        }
        self.d2_d3(u, lambda, q).1
    }

    /// `B(x, y)` by polarisation. With x = y = q the bracket is
    /// D2(2q) − D2(0) = 4 D2(q), so B(q,q) = D2(q). pkt-bif: the problem's
    /// exact form where it has one.
    pub fn b(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
        if let Some(b) = self.exact_b(u, lambda, x, y) {
            return b;
        }
        let (plus, minus) = (self.d2(u, lambda, &add(x, y)), self.d2(u, lambda, &sub(x, y)));
        plus.iter().zip(&minus).map(|(p, m)| 0.25 * (p - m)).collect()
    }

    /// `C(x, y, z)` by polarisation. With x = y = z = q the bracket is
    /// D3(3q) − 2 D3(q) + D3(−q) = 24 D3(q), so C(q,q,q) = D3(q). pkt-bif: the
    /// problem's exact form where it has one.
    pub fn c(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], z: &[f64]) -> Vec<f64> {
        if let Some(c) = self.exact_c(u, lambda, x, y, z) {
            return c;
        }
        let xy = add(x, y);
        let x_y = sub(x, y);
        let f1 = self.d3(u, lambda, &add(&xy, z));
        let f2 = self.d3(u, lambda, &sub(&xy, z));
        let f3 = self.d3(u, lambda, &add(&x_y, z));
        let f4 = self.d3(u, lambda, &sub(&x_y, z));
        (0..f1.len()).map(|i| (f1[i] - f2[i] - f3[i] + f4[i]) / 24.0).collect()
    }

    /// `B(a + ib, c + id) = B(a,c) − B(b,d) + i[B(a,d) + B(b,c)]`.
    pub fn b_complex(&self, u: &[f64], lambda: &[f64], x: &[Complex], y: &[Complex]) -> Vec<Complex> {
        let (a, b, c, d) = (re(x), im(x), re(y), im(y));
        let ac = self.b(u, lambda, &a, &c);
        let bd = self.b(u, lambda, &b, &d);
        let ad = self.b(u, lambda, &a, &d);
        let bc = self.b(u, lambda, &b, &c);
        (0..ac.len()).map(|i| cx(ac[i] - bd[i], ad[i] + bc[i])).collect()
    }

    /// `C(a + ib, c + id, e + if)`: eight real terms, those with an even
    /// number of imaginary factors in the real part and an odd number in the
    /// imaginary part:
    ///
    /// ```text
    /// Re = C(a,c,e) − C(a,d,f) − C(b,c,f) − C(b,d,e)
    /// Im = C(a,c,f) + C(a,d,e) + C(b,c,e) − C(b,d,f)
    /// ```
    pub fn c_complex(&self, u: &[f64], lambda: &[f64], x: &[Complex], y: &[Complex], z: &[Complex]) -> Vec<Complex> {
        let (a, b, c, d, e, f) = (re(x), im(x), re(y), im(y), re(z), im(z));
        let cf = |p: &[f64], q: &[f64], r: &[f64]| self.c(u, lambda, p, q, r);
        let (ace, adf, bcf, bde) = (cf(&a, &c, &e), cf(&a, &d, &f), cf(&b, &c, &f), cf(&b, &d, &e));
        let (acf, ade, bce, bdf) = (cf(&a, &c, &f), cf(&a, &d, &e), cf(&b, &c, &e), cf(&b, &d, &f));
        (0..ace.len()).map(|i| cx(ace[i] - adf[i] - bcf[i] - bde[i], acf[i] + ade[i] + bce[i] - bdf[i])).collect()
    }
}

/// A conserved combination of the state variables that the stoichiometry does
/// not express, which makes the Jacobian singular **everywhere** rather than
/// only at a fold. Returns the combination `c` (`cᵀF ≡ 0`) if there is one.
///
/// A model written as one source reaction per variable (`-> A; f(x)`) has the
/// identity as its stoichiometry, so conservation analysis rightly finds
/// nothing — yet if the ODEs conserve something, the corrector fails at once
/// with a bare "matrix is singular". If `cᵀF ≡ 0` then `cᵀJ = 0` at every
/// point, so c is in the left null space of J everywhere: sampling J at a few
/// unrelated states and looking for a common left null vector separates a
/// conservation law, which persists, from a fold, singular at one point only.
///
/// It uses the problem's Jacobian, which for an Antimony model is the
/// **reduced** one, and that is deliberate: the full Jacobian of a model with a
/// properly handled moiety (Edelstein) is singular everywhere too, and checking
/// it would flag a model that is fine.
pub fn find_hidden_conservation<P: BifurcationProblem + ?Sized>(problem: &P, u: &[f64], lambda: &[f64]) -> Option<Vec<f64>> {
    const SAMPLES: usize = 3;
    // Relative to the largest entry: a genuine law sits at round-off.
    const TOL: f64 = 1e-9;
    let n = problem.state_dim();
    if n < 2 {
        return None; // nothing to conserve in one variable
    }
    let scale = norm_inf(u).max(1.0);
    let mut stack = Matrix::zeros(SAMPLES * n, n);
    let mut j = Matrix::zeros(n, n);
    for k in 0..SAMPLES {
        // States unlike each other and unlike u, so that a common null vector
        // is common because the model conserves it.
        let spread = 0.37 + 0.51 * k as f64;
        let uk: Vec<f64> = (0..n).map(|i| u[i] + scale * spread * (0.5 + 0.25 * ((i + k) % 4) as f64)).collect();
        problem.jacobian(&uk, lambda, &mut j);
        for row in 0..n {
            for col in 0..n {
                let v = j[(row, col)];
                if !v.is_finite() {
                    return None; // a sample that cannot be evaluated is no evidence
                }
                // Row col of Jᵀ is column col of J.
                stack[(k * n + col, row)] = v;
            }
        }
    }
    let largest = stack.norm_max();
    if largest <= 0.0 {
        return None;
    }
    // Taller than wide, so null_vector reports the smallest singular value.
    let (c, smallest) = null_vector(&stack).ok()?;
    (smallest <= TOL * largest).then_some(c)
}
