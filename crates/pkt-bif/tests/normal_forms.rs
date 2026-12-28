//! Normal-form coefficients (specification §6.4, §11.2), ported check by check
//! from the Delphi `Bifurcata.Tests.NormalForms`.
//!
//! The load-bearing check is the Brusselator's first Lyapunov coefficient at
//! A = 1, B = 2: l1 = −1/2 under Kuznetsov's normalisation (hand-derived, and
//! confirmed by BifurcationKit 0.8.2, which reports b = −0.5 + 0.0556i with
//! l1 = Re(b)/ω). The convention itself is pinned by the Hopf normal form, where
//! l1 = 2L/ω exactly; the fold sign convention by a system whose null vector
//! comes back from the eigensolver pointing the wrong way.

use pkt_bif::matrix::Matrix;
use pkt_bif::normal_forms::NormalFormCalculator;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::test_problems::{Brusselator, Selkov};

fn close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!((actual - expected).abs() <= tol, "{what}: got {actual}, expected {expected} (tolerance {tol:e})");
}

/// The Hopf normal form, dx/dt = −ωy + L(x²+y²)x, dy/dt = ωx + L(x²+y²)y.
/// At the origin there are no quadratic terms, so only ⟨p, C(q,q,q̄)⟩ = 4L
/// survives, and with ⟨q,q⟩ = 1 the coefficient is l1 = 4L/(2ω) = 2L/ω — not
/// L: the normalisation of q scales the cubic term by 2. Parameters [ω, L].
struct HopfNormalForm;

impl BifurcationProblem for HopfNormalForm {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        2
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let (w, l, r2) = (lambda[0], lambda[1], u[0] * u[0] + u[1] * u[1]);
        r[0] = -w * u[1] + l * r2 * u[0];
        r[1] = w * u[0] + l * r2 * u[1];
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let (w, l, x, y) = (lambda[0], lambda[1], u[0], u[1]);
        *j = Matrix::from_row_major(2, 2, &[l * (3.0 * x * x + y * y), -w + 2.0 * l * x * y, w + 2.0 * l * x * y, l * (x * x + 3.0 * y * y)]);
    }
}

#[test]
fn hopf_against_the_normal_form_itself() {
    let nf = NormalFormCalculator::new(&HopfNormalForm);
    let origin = [0.0, 0.0];

    let h = nf.hopf(&origin, &[1.0, -1.0]).expect("normal form (ω = 1, L = −1): computed");
    close(h.omega, 1.0, 1e-9, "normal form: ω = 1");
    close(h.l1, -2.0, 1e-4, "normal form: l1 = 2L/ω = −2");
    assert!(h.l1 < 0.0, "L < 0 gives a supercritical Hopf");

    let h = nf.hopf(&origin, &[1.0, 0.5]).expect("normal form (ω = 1, L = 0.5): computed");
    close(h.l1, 1.0, 1e-4, "normal form: l1 = 2L/ω = 1");
    assert!(h.detail.contains("subcritical"), "L > 0 is subcritical and the diagnostic says so: {}", h.detail);

    // ω ≠ 1 pins the 1/(2ω) scaling.
    let h = nf.hopf(&origin, &[2.5, -0.4]).expect("normal form (ω = 2.5, L = −0.4): computed");
    close(h.omega, 2.5, 1e-9, "normal form: ω = 2.5");
    close(h.l1, -0.32, 1e-4, "normal form: l1 = 2L/ω = −0.32");
    close(h.l1_matcont(), -0.8, 1e-4, "MatCont's normalisation is l1·ω");
}

#[test]
fn brusselator_first_lyapunov_coefficient() {
    let nf = NormalFormCalculator::new(&Brusselator);
    // A = 1, B = 2: the Hopf at (1, 2) with ω = 1. With q = (1, −1+i)/√3,
    // B(q,q̄) = 0, Re⟨p, C(q,q,q̄)⟩ = −1 and the last term vanishes, so l1 = −1/2.
    let h = nf.hopf(&Brusselator::equilibrium(1.0, 2.0), &[1.0, 2.0]).expect("Brusselator: computed");
    close(h.omega, 1.0, 1e-9, "Brusselator: ω = 1 = A");
    close(h.critical_real_part, 0.0, 1e-9, "Brusselator: the pair sits on the imaginary axis");
    close(h.l1, -0.5, 1e-4, "Brusselator: l1 = −1/2 (Kuznetsov; NOT the −0.0625 once printed in the spec)");
    assert!(!h.degenerate, "Brusselator: not degenerate");
    assert!(h.detail.contains("supercritical"), "the diagnostic says supercritical: {}", h.detail);

    // Off the axis (B = 1.2 < 2) it still computes, and says how far off.
    let h = nf.hopf(&Brusselator::equilibrium(1.0, 1.2), &[1.0, 1.2]).expect("computable off the axis");
    assert!(h.critical_real_part.abs() > 1e-3, "the real part is reported as nonzero ({:.4})", h.critical_real_part);
}

#[test]
fn selkov_hopf() {
    let nf = NormalFormCalculator::new(&Selkov);
    let k: f64 = 0.6;
    let v0 = k.powf(1.5);
    let h = nf.hopf(&Selkov::equilibrium(v0, k), &[v0, k]).expect("Selkov: computed");
    close(h.omega, k, 1e-6, "Selkov: ω = k");
    close(h.critical_real_part, 0.0, 1e-8, "Selkov: on the axis");
    assert!(h.l1.abs() > 1e-6 && !h.degenerate, "Selkov: l1 = {} is definite", h.l1);
    // Independently: the Delphi baseline (libRoadRunner elasticities) has −0.27777774.
    close(h.l1, -0.2777777, 1e-5, "Selkov: l1 agrees with the Delphi run");
}

/// du/dt = λ − u² + cv, dv/dt = −v. At the origin q = (1, 0), p = (1, c),
/// B(q,q) = (−2, 0), so a = −1 whatever c is.
struct FoldNf;

const FOLD_C: f64 = 0.7;

impl BifurcationProblem for FoldNf {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] - u[0] * u[0] + FOLD_C * u[1];
        r[1] = -u[1];
    }
    fn jacobian(&self, u: &[f64], _lambda: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[-2.0 * u[0], FOLD_C, 0.0, -1.0]);
    }
}

/// du/dt = λ − (u + 2v)², dv/dt = 2u + v. A = [[0,0],[2,1]] at the origin:
/// the eigensolver returns q = (1, −2)/√5, whose largest component is
/// negative, so the convention must flip it. Then q = (−1, 2)/√5,
/// p = (−√5, 0), B(q,q) = (−3.6, 0) and a = +1.8√5 = +4.0249224. Without the
/// convention a = −4.0249224.
struct FoldOffAxis;

const FOLD_OFF_AXIS_A: f64 = 4.024_922_359_499_621; // 1.8 √5

impl BifurcationProblem for FoldOffAxis {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        let w = u[0] + 2.0 * u[1];
        r[0] = lambda[0] - w * w;
        r[1] = 2.0 * u[0] + u[1];
    }
    fn jacobian(&self, u: &[f64], _lambda: &[f64], j: &mut Matrix) {
        let w = u[0] + 2.0 * u[1];
        *j = Matrix::from_row_major(2, 2, &[-2.0 * w, -4.0 * w, 2.0, 1.0]);
    }
}

#[test]
fn fold_coefficient() {
    let f = NormalFormCalculator::new(&FoldNf).fold(&[0.0, 0.0], &[0.0]).expect("the fold coefficient was computed");
    close(f.smallest_eigenvalue, 0.0, 1e-9, "the critical eigenvalue is zero");
    close(f.a, -1.0, 1e-5, "a = −1, the hand-computed value");
    assert!(!f.degenerate, "non-degenerate");

    let f = NormalFormCalculator::new(&FoldOffAxis).fold(&[0.0, 0.0], &[0.0]).expect("off-axis fold: computed");
    close(f.smallest_eigenvalue, 0.0, 1e-9, "off-axis fold: the critical eigenvalue is zero");
    close(f.a, FOLD_OFF_AXIS_A, 1e-6, "off-axis fold: a = +1.8√5 — the sign convention makes it positive");
    // The convention as a property. (faer happens to return this null vector
    // already oriented, unlike dgeev, so a = +4.02 alone cannot show that a
    // convention is applied; the reported q can.)
    close(f.q[0], -1.0 / 5f64.sqrt(), 1e-9, "off-axis fold: q = (−1, 2)/√5");
    close(f.q[1], 2.0 / 5f64.sqrt(), 1e-9, "with its largest component positive");
    assert!(!f.degenerate, "off-axis fold: non-degenerate");

    // The Brusselator has no fold: refused, with the reason.
    let refusal = NormalFormCalculator::new(&Brusselator).fold(&Brusselator::equilibrium(1.0, 2.0), &[1.0, 2.0]).expect_err("refused at a complex pair");
    assert!(refusal.contains("complex"), "and the refusal says why: {refusal}");
}
