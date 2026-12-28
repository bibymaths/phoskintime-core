//! Ports of the helpers of SciPy 1.18.1's `scipy/optimize/_lsq/common.py` that the TRF uses, with the same
//! decisions in the same order. Floating-point details follow NumPy where they decide a branch: `min` / `max` as
//! Python's built-ins (the first argument unless the second is strictly smaller / larger), `np.argmin` (the first
//! NaN, else the first minimum), `np.min` / `np.max` propagate NaN.
//!
//! The quadratic model of `build_quadratic_1d` and `evaluate_quadratic` is evaluated with the triangular factor of
//! the augmented Jacobian (`‖J_h s‖² + sᵀ diag(diag_h) s = ‖R s‖²`, see [`crate::factor`]; on the block structure
//! when the factorisation is structured, [`crate::block`]) instead of `J_h` and `diag_h`: the same quantities,
//! rounded differently.

use crate::factor::AugFactor;
use crate::kernels::{axpy, dot, nrm2};

/// Machine epsilon (`np.finfo(float).eps`).
pub const EPS: f64 = f64::EPSILON;

/// Python's `min(a, b)`.
#[inline]
pub fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Python's `max(a, b)`.
#[inline]
pub fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// `norm(x)`.
#[inline]
pub fn norm(x: &[f64]) -> f64 {
    nrm2(x)
}

/// `norm(x, ord=np.inf)` (NaN if any entry is NaN).
pub fn norm_inf(x: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &v in x {
        let a = v.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > m {
            m = a;
        }
    }
    m
}

/// Raised by [`intersect_trust_region`] (SciPy raises `ValueError`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntersectError {
    /// `s` is zero
    ZeroDirection,
    /// `x` is not within the trust region
    Outside,
}

/// `intersect_trust_region(x, s, Delta)`: the roots `t_neg <= t_pos` of `‖x + s t‖² = Delta²`.
pub fn intersect_trust_region(x: &[f64], s: &[f64], delta: f64) -> Result<(f64, f64), IntersectError> {
    let a = dot(s, s);
    if a == 0.0 {
        return Err(IntersectError::ZeroDirection);
    }
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    if c > 0.0 {
        return Err(IntersectError::Outside);
    }
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let t1 = q / a;
    let t2 = c / q;
    if t1 < t2 {
        Ok((t1, t2))
    } else {
        Ok((t2, t1))
    }
}

/// `solve_lsq_trust_region(n, m, uf, s, V, Delta, initial_alpha=alpha)` with `rtol = 0.01`, `max_iter = 10`:
/// writes the step into `p` and returns `Some((alpha, n_iter))`. `m` is the number of residuals (SciPy passes the
/// Jacobian's, not the augmented matrix's). `suf` and `w` are scratch of length `k`.
///
/// On a structured factorisation ([`AugFactor::is_structured`]) the same control flow runs on the block structure
/// ([`crate::block`]); it returns `None` when it meets an intermediate it does not take (a non-positive or non-finite
/// `alpha`, a non-finite step): the caller then factors densely ([`AugFactor::factor_dense`]) and calls again. On a
/// dense factorisation it always returns `Some`.
#[allow(clippy::too_many_arguments)] // SciPy's arguments, in its order
pub fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    fac: &AugFactor,
    delta: f64,
    initial_alpha: f64,
    p: &mut [f64],
    suf: &mut [f64],
    w: &mut [f64],
) -> Option<(f64, usize)> {
    if fac.is_structured() {
        return fac.block().expect("structured").solve_lsq_trust_region(delta, initial_alpha, p);
    }
    if fac.is_sparse() {
        return fac.sparse().expect("sparse").solve_lsq_trust_region(delta, initial_alpha, p);
    }
    let (s, uf) = (fac.s(), fac.uf());
    let k = s.len();
    let rtol = 0.01;
    let max_iter = 10;
    for i in 0..k {
        suf[i] = s[i] * uf[i];
    }
    let phi_and_derivative = |alpha: f64, suf: &[f64], w: &mut [f64]| -> (f64, f64) {
        // denom = s**2 + alpha; p_norm = norm(suf / denom); phi_prime = -sum(suf**2 / denom**3) / p_norm
        let mut t = 0.0;
        for i in 0..k {
            let denom = s[i] * s[i] + alpha;
            w[i] = suf[i] / denom;
            t += suf[i] * suf[i] / libm::pow(denom, 3.0);
        }
        let p_norm = norm(&w[..k]);
        (p_norm - delta, -t / p_norm)
    };

    let full_rank = if m >= n { s[k - 1] > EPS * m as f64 * s[0] } else { false };
    if full_rank {
        for i in 0..k {
            w[i] = uf[i] / s[i];
        }
        v_times(fac, &w[..k], p);
        p.iter_mut().for_each(|v| *v = -*v);
        if norm(p) <= delta {
            return Some((0.0, 0));
        }
    }
    let mut alpha_upper = norm(&suf[..k]) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0, suf, w);
        -phi / phi_prime
    } else {
        0.0
    };
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        py_max(0.001 * alpha_upper, (alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };
    let mut it = 0;
    for it_ in 0..max_iter {
        it = it_;
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = py_max(0.001 * alpha_upper, (alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha, suf, w);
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
    for i in 0..k {
        w[i] = suf[i] / (s[i] * s[i] + alpha);
    }
    v_times(fac, &w[..k], p);
    p.iter_mut().for_each(|v| *v = -*v);
    let scale = delta / norm(p);
    p.iter_mut().for_each(|v| *v *= scale);
    Some((alpha, it + 1))
}

/// `p = V w`.
fn v_times(fac: &AugFactor, w: &[f64], p: &mut [f64]) {
    p.iter_mut().for_each(|v| *v = 0.0);
    for (i, &wi) in w.iter().enumerate() {
        axpy(wi, fac.v_col(i), p);
    }
}

/// `update_tr_radius(Delta, actual_reduction, predicted_reduction, step_norm, bound_hit)` -> `(Delta, ratio)`.
pub fn update_tr_radius(delta: f64, actual: f64, predicted: f64, step_norm: f64, bound_hit: bool) -> (f64, f64) {
    let ratio = if predicted > 0.0 {
        actual / predicted
    } else if predicted == actual && actual == 0.0 {
        1.0
    } else {
        0.0
    };
    let delta = if ratio < 0.25 {
        0.25 * step_norm
    } else if ratio > 0.75 && bound_hit {
        delta * 2.0
    } else {
        delta
    };
    (delta, ratio)
}

/// `build_quadratic_1d(J, g, s, diag=diag)` -> `(a, b)` with `J_aug` as `R`.
pub fn build_quadratic_1d(fac: &AugFactor, g: &[f64], s: &[f64]) -> (f64, f64) {
    let a = 0.5 * fac.model_sq(s);
    let b = dot(g, s);
    (a, b)
}

/// `build_quadratic_1d(J, g, s, diag=diag, s0=s0)` -> `(a, b, c)` with `J_aug` as `R`.
pub fn build_quadratic_1d_s0(fac: &AugFactor, g: &[f64], s: &[f64], s0: &[f64]) -> (f64, f64, f64) {
    let a = 0.5 * fac.model_sq(s);
    let b = dot(g, s) + fac.model_dot(s0, s);
    let c = 0.5 * fac.model_sq(s0) + dot(g, s0);
    (a, b, c)
}

/// `minimize_quadratic_1d(a, b, lb, ub, c=c)` -> `(t, y)`.
pub fn minimize_quadratic_1d(a: f64, b: f64, lb: f64, ub: f64, c: f64) -> (f64, f64) {
    let mut t = [lb, ub, 0.0];
    let mut nt = 2;
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if lb < extremum && extremum < ub {
            t[2] = extremum;
            nt = 3;
        }
    }
    // np.argmin: the first NaN, else the first minimum
    let mut best = 0;
    let mut best_y = t[0] * (a * t[0] + b) + c;
    if !best_y.is_nan() {
        for (i, &ti) in t.iter().enumerate().take(nt).skip(1) {
            let y = ti * (a * ti + b) + c;
            if y.is_nan() {
                best = i;
                best_y = y;
                break;
            }
            if y < best_y {
                best = i;
                best_y = y;
            }
        }
    }
    (t[best], best_y)
}

/// `evaluate_quadratic(J, g, s, diag=diag)` = `0.5 ‖J_aug s‖² + gᵀ s` with `J_aug` as `R`.
pub fn evaluate_quadratic(fac: &AugFactor, g: &[f64], s: &[f64]) -> f64 {
    let q = fac.model_sq(s);
    let l = dot(s, g);
    0.5 * q + l
}

/// `in_bounds(x, lb, ub)`.
pub fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter().zip(lb).zip(ub).all(|((&x, &l), &u)| x >= l && x <= u)
}

/// `step_size_to_bound(x, s, lb, ub)`: the step and, in `hits`, -1 / 1 / 0 per coordinate.
pub fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64], hits: &mut [i8]) -> f64 {
    let n = x.len();
    let step = |i: usize| -> f64 {
        if s[i] != 0.0 {
            let a = (lb[i] - x[i]) / s[i];
            let b = (ub[i] - x[i]) / s[i];
            // np.maximum propagates NaN
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else if a > b {
                a
            } else {
                b
            }
        } else {
            f64::INFINITY
        }
    };
    let mut min_step = f64::INFINITY;
    for i in 0..n {
        let st = step(i);
        if st.is_nan() {
            min_step = f64::NAN;
            break;
        }
        if st < min_step {
            min_step = st;
        }
    }
    for i in 0..n {
        let sign: i8 = if s[i] > 0.0 {
            1
        } else if s[i] < 0.0 {
            -1
        } else {
            0
        };
        hits[i] = if step(i) == min_step { sign } else { 0 };
    }
    min_step
}

/// `find_active_constraints(x, lb, ub, rtol)`: -1 / 1 / 0 per coordinate.
pub fn find_active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64, active: &mut [i8]) {
    for i in 0..x.len() {
        active[i] = 0;
        if rtol == 0.0 {
            if x[i] <= lb[i] {
                active[i] = -1;
            }
            if x[i] >= ub[i] {
                active[i] = 1;
            }
            continue;
        }
        let lower_dist = x[i] - lb[i];
        let upper_dist = ub[i] - x[i];
        let lower_threshold = rtol * 1f64.max(lb[i].abs());
        let upper_threshold = rtol * 1f64.max(ub[i].abs());
        // np.minimum propagates NaN
        let nmin = |a: f64, b: f64| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) };
        if lb[i].is_finite() && lower_dist <= nmin(upper_dist, lower_threshold) {
            active[i] = -1;
        }
        if ub[i].is_finite() && upper_dist <= nmin(lower_dist, upper_threshold) {
            active[i] = 1;
        }
    }
}

/// `make_strictly_feasible(x, lb, ub, rstep)` in place (`active` is scratch).
pub fn make_strictly_feasible(x: &mut [f64], lb: &[f64], ub: &[f64], rstep: f64, active: &mut [i8]) {
    find_active_constraints(x, lb, ub, rstep, active);
    for i in 0..x.len() {
        if active[i] == -1 {
            x[i] = if rstep == 0.0 { nextafter(lb[i], ub[i]) } else { lb[i] + rstep * 1f64.max(lb[i].abs()) };
        } else if active[i] == 1 {
            x[i] = if rstep == 0.0 { nextafter(ub[i], lb[i]) } else { ub[i] - rstep * 1f64.max(ub[i].abs()) };
        }
    }
    for i in 0..x.len() {
        if x[i] < lb[i] || x[i] > ub[i] {
            x[i] = 0.5 * (lb[i] + ub[i]);
        }
    }
}

/// `np.nextafter(a, b)`.
fn nextafter(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a < b {
        a.next_up()
    } else if a > b {
        a.next_down()
    } else {
        b
    }
}

/// `CL_scaling_vector(x, g, lb, ub)` into `v`, `dv`.
pub fn cl_scaling_vector(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64], v: &mut [f64], dv: &mut [f64]) {
    for i in 0..x.len() {
        v[i] = 1.0;
        dv[i] = 0.0;
        if g[i] < 0.0 && ub[i].is_finite() {
            v[i] = ub[i] - x[i];
            dv[i] = -1.0;
        }
        if g[i] > 0.0 && lb[i].is_finite() {
            v[i] = x[i] - lb[i];
            dv[i] = 1.0;
        }
    }
}

/// `check_termination(dF, F, dx_norm, x_norm, ratio, ftol, xtol)`: 4, 2, 3 or None.
pub fn check_termination(df: f64, f: f64, dx_norm: f64, x_norm: f64, ratio: f64, ftol: f64, xtol: f64) -> Option<i32> {
    let ftol_satisfied = df < ftol * f && ratio > 0.25;
    let xtol_satisfied = dx_norm < xtol * (xtol + x_norm);
    if ftol_satisfied && xtol_satisfied {
        Some(4)
    } else if ftol_satisfied {
        Some(2)
    } else if xtol_satisfied {
        Some(3)
    } else {
        None
    }
}
