//! The model contract (specification §3.1).
//!
//! Everything the library needs from an ODE system `du/dt = F(u, λ)`,
//! `u ∈ ℝⁿ`, `λ ∈ ℝᵖ`, is expressed by [`BifurcationProblem`]. The Antimony
//! models of websim implement it (behind the `antimony` feature, milestone M2);
//! tests supply hand-written ones ([`crate::test_problems`]).
//!
//! The state `u` is the **reduced** state — independent species only (§3.2).
//! For a network with conserved moieties the full Jacobian is structurally
//! singular, so this is a hard requirement, not an optimisation.

use crate::matrix::Matrix;

pub trait BifurcationProblem {
    /// n: the number of (independent) states.
    fn state_dim(&self) -> usize;

    /// p: the number of parameters.
    fn parameter_count(&self) -> usize;

    /// `r = F(u, λ)`; `r` has length n.
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]);

    /// `J = ∂F/∂u`, n×n. Required, not optional (§3.1).
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix);

    /// `∂F/∂λ_k` as a column of length n. Finite differences by default: it
    /// appears once per continuation step, in the tangent, where a relative
    /// error of 1e-8 is immaterial (§3.1). Override when an analytic form is
    /// available and cheap.
    fn parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut [f64]) {
        fd_parameter_derivative(self, u, lambda, k, out);
    }

    /// The derivative of the Jacobian along a state direction v,
    /// `D(F_u)[v]`: entry (i, p) is the sum over k of d2F_i/du_p du_k v_k,
    /// which (the second derivative being symmetric) is also d/du_p of
    /// (F_u v)_i. The cycle codimension-2 systems need it at every
    /// collocation point (M7). Default: ONE central difference of
    /// [`jacobian`](BifurcationProblem::jacobian) along v, accurate to the
    /// square of the step on an exact Jacobian. Override with a real second
    /// derivative where one is available.
    fn jacobian_directional_derivative(&self, u: &[f64], lambda: &[f64], v: &[f64], out: &mut Matrix) {
        fd_jacobian_directional_derivative(self, u, lambda, v, out);
    }

    /// `d(F_u)/d lambda_k`. Default: a central difference of
    /// [`jacobian`](BifurcationProblem::jacobian) in lambda_k.
    fn jacobian_parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut Matrix) {
        fd_jacobian_parameter_derivative(self, u, lambda, k, out);
    }

    /// pkt-bif: true when the overrides of
    /// [`parameter_derivative`](BifurcationProblem::parameter_derivative),
    /// [`jacobian_directional_derivative`](BifurcationProblem::jacobian_directional_derivative) and
    /// [`jacobian_parameter_derivative`](BifurcationProblem::jacobian_parameter_derivative) are exact (the core's
    /// models: nested tangents of their tapes). The defining systems of the fold and Hopf curves then take
    /// `dJ/du` and `dJ/dλ` from them instead of central differences of the Jacobian. Default false: the upstream
    /// finite-difference paths, unchanged.
    fn exact_derivatives(&self) -> bool {
        false
    }

    /// pkt-bif: the exact second derivative `B(x, y) = D²F(u)[x, y]` into `out` (length n), returning true; false
    /// (the default) when the problem has none, and the callers ([`crate::derivatives::FdDirectional`]) fall back
    /// to upstream's five-point stencil.
    fn second_derivative(&self, _u: &[f64], _lambda: &[f64], _x: &[f64], _y: &[f64], _out: &mut [f64]) -> bool {
        false
    }

    /// pkt-bif: the exact third derivative `C(x, y, z) = D³F(u)[x, y, z]`, as
    /// [`second_derivative`](BifurcationProblem::second_derivative).
    fn third_derivative(&self, _u: &[f64], _lambda: &[f64], _x: &[f64], _y: &[f64], _z: &[f64], _out: &mut [f64]) -> bool {
        false
    }

    /// pkt-bif: the exact second derivative in directions over the state and every parameter,
    /// `D²F(u, λ)[(x, xl), (y, yl)]` (`xl`, `yl` of length p), returning true; false (the default) when the
    /// problem has none. Branch switching's branching equation differentiates in the parameter too.
    #[allow(clippy::too_many_arguments)]
    fn second_derivative_with_parameters(&self, _u: &[f64], _lambda: &[f64], _x: &[f64], _xl: &[f64], _y: &[f64], _yl: &[f64], _out: &mut [f64]) -> bool {
        false
    }

    fn state_name(&self, i: usize) -> String {
        format!("u{i}")
    }

    fn parameter_name(&self, k: usize) -> String {
        format!("p{k}")
    }
}

/// A reference to a problem is a problem, so a defining system can borrow one.
/// Every method forwards, overrides included.
impl<T: BifurcationProblem + ?Sized> BifurcationProblem for &T {
    fn state_dim(&self) -> usize {
        (**self).state_dim()
    }
    fn parameter_count(&self) -> usize {
        (**self).parameter_count()
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        (**self).residual(u, lambda, r)
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        (**self).jacobian(u, lambda, j)
    }
    fn parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut [f64]) {
        (**self).parameter_derivative(u, lambda, k, out)
    }
    fn jacobian_directional_derivative(&self, u: &[f64], lambda: &[f64], v: &[f64], out: &mut Matrix) {
        (**self).jacobian_directional_derivative(u, lambda, v, out)
    }
    fn jacobian_parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut Matrix) {
        (**self).jacobian_parameter_derivative(u, lambda, k, out)
    }
    fn exact_derivatives(&self) -> bool {
        (**self).exact_derivatives()
    }
    fn second_derivative(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], out: &mut [f64]) -> bool {
        (**self).second_derivative(u, lambda, x, y, out)
    }
    fn third_derivative(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], z: &[f64], out: &mut [f64]) -> bool {
        (**self).third_derivative(u, lambda, x, y, z, out)
    }
    fn second_derivative_with_parameters(&self, u: &[f64], lambda: &[f64], x: &[f64], xl: &[f64], y: &[f64], yl: &[f64], out: &mut [f64]) -> bool {
        (**self).second_derivative_with_parameters(u, lambda, x, xl, y, yl, out)
    }
    fn state_name(&self, i: usize) -> String {
        (**self).state_name(i)
    }
    fn parameter_name(&self, k: usize) -> String {
        (**self).parameter_name(k)
    }
}

impl<T: BifurcationProblem + ?Sized> BifurcationProblem for Box<T> {
    fn state_dim(&self) -> usize {
        (**self).state_dim()
    }
    fn parameter_count(&self) -> usize {
        (**self).parameter_count()
    }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        (**self).residual(u, lambda, r)
    }
    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        (**self).jacobian(u, lambda, j)
    }
    fn parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut [f64]) {
        (**self).parameter_derivative(u, lambda, k, out)
    }
    fn jacobian_directional_derivative(&self, u: &[f64], lambda: &[f64], v: &[f64], out: &mut Matrix) {
        (**self).jacobian_directional_derivative(u, lambda, v, out)
    }
    fn jacobian_parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut Matrix) {
        (**self).jacobian_parameter_derivative(u, lambda, k, out)
    }
    fn exact_derivatives(&self) -> bool {
        (**self).exact_derivatives()
    }
    fn second_derivative(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], out: &mut [f64]) -> bool {
        (**self).second_derivative(u, lambda, x, y, out)
    }
    fn third_derivative(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], z: &[f64], out: &mut [f64]) -> bool {
        (**self).third_derivative(u, lambda, x, y, z, out)
    }
    fn second_derivative_with_parameters(&self, u: &[f64], lambda: &[f64], x: &[f64], xl: &[f64], y: &[f64], yl: &[f64], out: &mut [f64]) -> bool {
        (**self).second_derivative_with_parameters(u, lambda, x, xl, y, yl, out)
    }
    fn state_name(&self, i: usize) -> String {
        (**self).state_name(i)
    }
    fn parameter_name(&self, k: usize) -> String {
        (**self).parameter_name(k)
    }
}

/// `∂F/∂λ_k` by central differences, with a step relative to `λ_k` (absolute
/// where it passes through zero, or the step would vanish with it). Usable
/// whether or not a problem overrides [`BifurcationProblem::parameter_derivative`],
/// so a test can hold an analytic derivative against it.
pub fn fd_parameter_derivative<P: BifurcationProblem + ?Sized>(problem: &P, u: &[f64], lambda: &[f64], k: usize, out: &mut [f64]) {
    let n = problem.state_dim();
    let h = 1e-7 * lambda[k].abs().max(1.0);
    let (mut plus, mut minus) = (lambda.to_vec(), lambda.to_vec());
    plus[k] += h;
    minus[k] -= h;
    // The step actually representable, so the divisor matches the perturbation.
    let h = (plus[k] - minus[k]) / 2.0;
    let (mut rp, mut rm) = (vec![0.0; n], vec![0.0; n]);
    problem.residual(u, &plus, &mut rp);
    problem.residual(u, &minus, &mut rm);
    for i in 0..n {
        out[i] = (rp[i] - rm[i]) / (2.0 * h);
    }
}

/// `D(F_u)[v]` by one central difference of the Jacobian along v. The step
/// is relative to the size of u and scaled by v's, so it perturbs u by about
/// 6e-6 of its magnitude whatever v's normalisation (the cube root of the
/// machine epsilon: a central difference's truncation and rounding errors
/// balance there). A zero v gives zero.
pub fn fd_jacobian_directional_derivative<P: BifurcationProblem + ?Sized>(problem: &P, u: &[f64], lambda: &[f64], v: &[f64], out: &mut Matrix) {
    let n = problem.state_dim();
    out.resize_zeroed(n, n);
    out.fill(0.0);
    let vmax = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if vmax == 0.0 {
        return;
    }
    let umax = u.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    let eps = 6e-6 * umax / vmax;
    let plus: Vec<f64> = u.iter().zip(v).map(|(a, b)| a + eps * b).collect();
    let minus: Vec<f64> = u.iter().zip(v).map(|(a, b)| a - eps * b).collect();
    let (mut jp, mut jm) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
    problem.jacobian(&plus, lambda, &mut jp);
    problem.jacobian(&minus, lambda, &mut jm);
    for i in 0..n {
        for p in 0..n {
            out[(i, p)] = (jp[(i, p)] - jm[(i, p)]) / (2.0 * eps);
        }
    }
}

/// `d(F_u)/d lambda_k` by a central difference of the Jacobian, with a step
/// relative to lambda_k (6e-6, absolute below 1).
pub fn fd_jacobian_parameter_derivative<P: BifurcationProblem + ?Sized>(problem: &P, u: &[f64], lambda: &[f64], k: usize, out: &mut Matrix) {
    let n = problem.state_dim();
    let h = 6e-6 * lambda[k].abs().max(1.0);
    let (mut plus, mut minus) = (lambda.to_vec(), lambda.to_vec());
    plus[k] += h;
    minus[k] -= h;
    let h = (plus[k] - minus[k]) / 2.0;
    let (mut jp, mut jm) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
    problem.jacobian(u, &plus, &mut jp);
    problem.jacobian(u, &minus, &mut jm);
    out.resize_zeroed(n, n);
    for i in 0..n {
        for p in 0..n {
            out[(i, p)] = (jp[(i, p)] - jm[(i, p)]) / (2.0 * h);
        }
    }
}

/// `∂F/∂u` by central differences, for validating an analytic Jacobian. Test
/// support, not for the solver path.
pub fn numerical_jacobian<P: BifurcationProblem + ?Sized>(problem: &P, u: &[f64], lambda: &[f64]) -> Matrix {
    let n = problem.state_dim();
    let mut j = Matrix::zeros(n, n);
    let (mut rp, mut rm) = (vec![0.0; n], vec![0.0; n]);
    for col in 0..n {
        let h = 1e-7 * u[col].abs().max(1.0);
        let (mut plus, mut minus) = (u.to_vec(), u.to_vec());
        plus[col] += h;
        minus[col] -= h;
        let h = (plus[col] - minus[col]) / 2.0;
        problem.residual(&plus, lambda, &mut rp);
        problem.residual(&minus, lambda, &mut rm);
        for row in 0..n {
            j[(row, col)] = (rp[row] - rm[row]) / (2.0 * h);
        }
    }
    j
}
