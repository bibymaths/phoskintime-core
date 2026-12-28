//! Directional derivatives (specification §3.3, §11.1), ported check by check
//! from the Delphi `Bifurcata.Tests.Derivatives`.
//!
//! §11.1 asks for "a polynomial F with exact known derivatives": a cubic in
//! three variables whose forms are written down by hand, so the stencil and the
//! polarisation identities are checked against mathematics, not against a
//! finer stencil.

use pkt_bif::complex::{Complex, cx};
use pkt_bif::derivatives::{FdDirectional, find_hidden_conservation};
use pkt_bif::matrix::{Matrix, norm_inf};
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::test_problems::{Brusselator, FoldProblem};

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!((actual - expected).abs() <= tol, "{what}: got {actual}, expected {expected} (tolerance {tol:e})");
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

fn scaled(v: &[f64], s: f64) -> Vec<f64> {
    v.iter().map(|x| x * s).collect()
}

/// A cubic with every kind of term, so no derivative is accidentally zero:
///
/// ```text
/// F0 = u0³ + 2 u0 u1² + 5 u2
/// F1 = u0² u2 + 3 u1³
/// F2 = u0 u1 u2 + 7 u1²
/// ```
struct CubicSystem;

impl BifurcationProblem for CubicSystem {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], _lambda: &[f64], r: &mut [f64]) {
        r[0] = u[0].powi(3) + 2.0 * u[0] * u[1] * u[1] + 5.0 * u[2];
        r[1] = u[0] * u[0] * u[2] + 3.0 * u[1].powi(3);
        r[2] = u[0] * u[1] * u[2] + 7.0 * u[1] * u[1];
    }
    fn jacobian(&self, u: &[f64], _lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(
            3,
            3,
            &[
                3.0 * u[0] * u[0] + 2.0 * u[1] * u[1],
                4.0 * u[0] * u[1],
                5.0,
                2.0 * u[0] * u[2],
                9.0 * u[1] * u[1],
                u[0] * u[0],
                u[1] * u[2],
                u[0] * u[2] + 14.0 * u[1],
                u[0] * u[1],
            ],
        );
    }
}

/// The raw second-derivative contraction of the cubic (no factorial divisor).
fn exact_b(u: &[f64], x: &[f64], y: &[f64]) -> Vec<f64> {
    vec![
        6.0 * u[0] * x[0] * y[0] + 4.0 * u[0] * x[1] * y[1] + 4.0 * u[1] * (x[0] * y[1] + x[1] * y[0]),
        2.0 * u[2] * x[0] * y[0] + 18.0 * u[1] * x[1] * y[1] + 2.0 * u[0] * (x[0] * y[2] + x[2] * y[0]),
        14.0 * x[1] * y[1] + u[2] * (x[0] * y[1] + x[1] * y[0]) + u[1] * (x[0] * y[2] + x[2] * y[0]) + u[0] * (x[1] * y[2] + x[2] * y[1]),
    ]
}

/// The raw third-derivative contraction: constant for a cubic.
fn exact_c(x: &[f64], y: &[f64], z: &[f64]) -> Vec<f64> {
    vec![
        6.0 * x[0] * y[0] * z[0] + 4.0 * (x[0] * y[1] * z[1] + x[1] * y[0] * z[1] + x[1] * y[1] * z[0]),
        2.0 * (x[0] * y[0] * z[2] + x[0] * y[2] * z[0] + x[2] * y[0] * z[0]) + 18.0 * x[1] * y[1] * z[1],
        x[0] * y[1] * z[2] + x[0] * y[2] * z[1] + x[1] * y[0] * z[2] + x[1] * y[2] * z[0] + x[2] * y[0] * z[1] + x[2] * y[1] * z[0],
    ]
}

const U: [f64; 3] = [0.7, -1.3, 2.1];
const LAMBDA: [f64; 1] = [0.0];
const Q: [f64; 3] = [0.4, 0.9, -0.6];
const R: [f64; 3] = [-1.1, 0.5, 0.3];
const S: [f64; 3] = [0.2, -0.8, 1.4];

#[test]
fn stencil_against_the_exact_polynomial() {
    let fd = FdDirectional::new(&CubicSystem);
    let (d2, d3) = fd.d2_d3(&U, &LAMBDA, &Q);
    // D2(q) = B(q,q) and D3(q) = C(q,q,q): Kuznetsov's convention.
    close(max_diff(&d2, &exact_b(&U, &Q, &Q)), 0.0, 1e-6, "D2 matches the exact second derivative");
    close(max_diff(&d3, &exact_c(&Q, &Q, &Q)), 0.0, 1e-4, "D3 matches the exact third derivative (1e-4 is the stencil's accuracy, §3.3)");
    close(max_diff(&fd.d2(&U, &LAMBDA, &Q), &d2), 0.0, 1e-12, "d2 agrees with d2_d3");
    close(max_diff(&fd.d3(&U, &LAMBDA, &Q), &d3), 0.0, 1e-12, "d3 agrees with d2_d3");

    // Multilinearity: the stencil normalises the direction, so it must scale
    // back, or polarisation (at x+y and x−y) would be silently wrong.
    let q3 = scaled(&Q, 3.0);
    let want = scaled(&d2, 9.0);
    close(max_diff(&fd.d2(&U, &LAMBDA, &q3), &want) / norm_inf(&want).max(1.0), 0.0, 1e-8, "D2(3q) = 9 D2(q)");
    let want = scaled(&d3, 27.0);
    close(max_diff(&fd.d3(&U, &LAMBDA, &q3), &want) / norm_inf(&want).max(1.0), 0.0, 1e-6, "D3(3q) = 27 D3(q)");
    assert_eq!(norm_inf(&fd.d2(&U, &LAMBDA, &[0.0; 3])), 0.0, "D2 of the zero direction is zero");
}

#[test]
fn polarisation() {
    let fd = FdDirectional::new(&CubicSystem);
    let (d2, d3) = fd.d2_d3(&U, &LAMBDA, &Q);

    let bqr = fd.b(&U, &LAMBDA, &Q, &R);
    close(max_diff(&bqr, &exact_b(&U, &Q, &R)), 0.0, 1e-6, "B(q,r) by polarisation matches the exact bilinear form");
    // Symmetry compares the two COMPUTED orderings: comparing B(r,q) with the
    // exact value again could not detect an asymmetry. They differ only by the
    // order of the stencil's sum, so the noise floor is ~1e-9.
    close(max_diff(&fd.b(&U, &LAMBDA, &R, &Q), &bqr), 0.0, 1e-8, "B is symmetric to the stencil's noise floor");
    close(max_diff(&fd.b(&U, &LAMBDA, &Q, &Q), &d2), 0.0, 1e-8, "B(q,q) = D2(q): no factorial factor");

    let cqrs = fd.c(&U, &LAMBDA, &Q, &R, &S);
    close(max_diff(&cqrs, &exact_c(&Q, &R, &S)), 0.0, 1e-4, "C(q,r,s) by polarisation matches the exact trilinear form");
    close(max_diff(&fd.c(&U, &LAMBDA, &S, &Q, &R), &cqrs), 0.0, 1e-9, "C is symmetric under permutation");
    close(max_diff(&fd.c(&U, &LAMBDA, &Q, &Q, &Q), &d3), 0.0, 1e-6, "C(q,q,q) = D3(q)");
}

fn complex_vec(re: &[f64], im: &[f64]) -> Vec<Complex> {
    re.iter().zip(im).map(|(a, b)| cx(*a, *b)).collect()
}

fn worst(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x - *y).modulus()).fold(0.0, f64::max)
}

#[test]
fn complex_recombination() {
    let fd = FdDirectional::new(&CubicSystem);
    let qc = complex_vec(&Q, &S); // q + i s
    let rc = complex_vec(&R, &Q); // r + i q

    // B(a+ib, c+id) = B(a,c) − B(b,d) + i[B(a,d) + B(b,c)], exactly.
    let (bac, bbd, bad, bbc) = (exact_b(&U, &Q, &R), exact_b(&U, &S, &Q), exact_b(&U, &Q, &Q), exact_b(&U, &S, &R));
    let want: Vec<Complex> = (0..3).map(|i| cx(bac[i] - bbd[i], bad[i] + bbc[i])).collect();
    close(worst(&fd.b_complex(&U, &LAMBDA, &qc, &rc), &want), 0.0, 1e-6, "b_complex recombines the real forms correctly");

    // The case the Hopf coefficient needs: B(q, q̄) is real.
    let qbar: Vec<Complex> = qc.iter().map(|z| z.conjugate()).collect();
    let imag = fd.b_complex(&U, &LAMBDA, &qc, &qbar).iter().map(|z| z.im.abs()).fold(0.0, f64::max);
    close(imag, 0.0, 1e-8, "B(q, q̄) is real, as the Hopf formula requires");

    // C(q, q, q̄): Re = C(a,a,a) + C(a,b,b), Im = C(a,a,b) + C(b,b,b).
    let (caaa, cabb, caab, cbbb) = (exact_c(&Q, &Q, &Q), exact_c(&Q, &S, &S), exact_c(&Q, &Q, &S), exact_c(&S, &S, &S));
    let want: Vec<Complex> = (0..3).map(|i| cx(caaa[i] + cabb[i], caab[i] + cbbb[i])).collect();
    close(worst(&fd.c_complex(&U, &LAMBDA, &qc, &qc, &qbar), &want), 0.0, 1e-4, "C(q, q, q̄) matches its exact expansion");
}

/// dE/dt = −kE + C, dC/dt = kE − C: E + C is conserved, so the Jacobian is
/// singular everywhere.
struct ConservedPair;

impl BifurcationProblem for ConservedPair {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = -lambda[0] * u[0] + u[1];
        r[1] = lambda[0] * u[0] - u[1];
    }
    fn jacobian(&self, _u: &[f64], lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[-lambda[0], 1.0, lambda[0], -1.0]);
    }
}

#[test]
fn undeclared_conservation_laws() {
    let c = find_hidden_conservation(&ConservedPair, &[0.7, 0.3], &[2.0]).expect("a conserved pair is detected");
    close(c[0].abs() - c[1].abs(), 0.0, 1e-8, &format!("the combination found is E + C, equal weights ({:.6}, {:.6})", c[0], c[1]));
    assert!(c[0] * c[1] > 0.0, "with the same sign");

    assert!(
        find_hidden_conservation(&Brusselator, &Brusselator::equilibrium(1.0, 2.0), &[1.0, 2.0]).is_none(),
        "the Brusselator is not flagged: it conserves nothing"
    );
    // Singular AT the fold only: sampling several states is the whole point.
    // (One state returns early, so the one-variable fold alone would be vacuous.)
    assert!(find_hidden_conservation(&FoldProblem, &[0.0], &[0.0]).is_none(), "a one-variable fold is not reported");
    let mut j = Matrix::zeros(2, 2);
    TwoStateFold.jacobian(&[0.0, 0.0], &[0.0], &mut j);
    assert_eq!(pkt_bif::linalg::Lu::factor(&j).determinant(), 0.0, "the two-state fold's Jacobian is singular at the test point");
    assert!(find_hidden_conservation(&TwoStateFold, &[0.0, 0.0], &[0.0]).is_none(), "a two-state fold point is not reported as a conservation law");
}

/// du/dt = λ − u² + 0.7v, dv/dt = −v: a fold at the origin, with a second state.
struct TwoStateFold;

impl BifurcationProblem for TwoStateFold {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] - u[0] * u[0] + 0.7 * u[1];
        r[1] = -u[1];
    }
    fn jacobian(&self, u: &[f64], _lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[-2.0 * u[0], 0.7, 0.0, -1.0]);
    }
}
