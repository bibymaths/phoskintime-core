//! Ports of `trf_bounds`, `trf_no_bounds` and `select_step` of SciPy 1.18.1's `scipy/optimize/_lsq/trf.py` with
//! `tr_solver='exact'`, `loss` linear or robust ([`crate::loss`]) and `x_scale` an array (SciPy's default for TRF is ones). Same decisions
//! in the same order; the differences are listed in the crate docs.

use crate::common::*;
use crate::factor::{AugFactor, FactorError};
use crate::kernels::dot;
use crate::lsmr::{Subspace, TwoDError};
use crate::{Iterate, Options, Problem, Solution, Status, TrSolver};

/// The trust-region model's quadratics that `select_step` evaluates: on the dense or structured factorisation
/// (`‖R s‖²`) or on the scaled Jacobian of the LSMR subproblem (`‖J_h s‖² + sᵀ diag_h s`, SciPy's form).
trait Model {
    fn evaluate(&self, g: &[f64], s: &[f64]) -> f64;
    fn quad_1d(&self, g: &[f64], s: &[f64]) -> (f64, f64);
    fn quad_1d_s0(&self, g: &[f64], s: &[f64], s0: &[f64]) -> (f64, f64, f64);
}

impl Model for AugFactor {
    #[inline]
    fn evaluate(&self, g: &[f64], s: &[f64]) -> f64 {
        evaluate_quadratic(self, g, s)
    }
    #[inline]
    fn quad_1d(&self, g: &[f64], s: &[f64]) -> (f64, f64) {
        build_quadratic_1d(self, g, s)
    }
    #[inline]
    fn quad_1d_s0(&self, g: &[f64], s: &[f64], s0: &[f64]) -> (f64, f64, f64) {
        build_quadratic_1d_s0(self, g, s, s0)
    }
}

impl Model for Subspace {
    #[inline]
    fn evaluate(&self, g: &[f64], s: &[f64]) -> f64 {
        Subspace::evaluate(self, g, s)
    }
    #[inline]
    fn quad_1d(&self, g: &[f64], s: &[f64]) -> (f64, f64) {
        Subspace::quad_1d(self, g, s)
    }
    #[inline]
    fn quad_1d_s0(&self, g: &[f64], s: &[f64], s0: &[f64]) -> (f64, f64, f64) {
        Subspace::quad_1d_s0(self, g, s, s0)
    }
}

/// State of a run shared by the two loops.
pub(crate) struct Start {
    pub x0: Vec<f64>,
    pub f0: Vec<f64>,
    pub j0: Vec<f64>,
    /// taken before the start's evaluation
    pub deadline: Deadline,
}

/// `g = Jᵀ f` for a row-major `m x n` Jacobian.
fn compute_grad(j: &[f64], f: &[f64], n: usize, g: &mut [f64]) {
    g.iter_mut().for_each(|v| *v = 0.0);
    for (row, &fi) in j.chunks_exact(n).zip(f) {
        crate::kernels::axpy(fi, row, g);
    }
}

/// Every entry finite. In chunks of 16 with `&` (no early exit inside a chunk), which vectorises; `all` stops at
/// each element and does not. The same answer.
fn all_finite(v: &[f64]) -> bool {
    let (c, rest) = v.as_chunks::<16>();
    rest.iter().all(|x| x.is_finite()) && c.iter().all(|c| c.iter().fold(true, |a, x| a & x.is_finite()))
}

/// Scratch vectors of the inner loop.
struct Work {
    p_h: Vec<f64>,
    p: Vec<f64>,
    r_h: Vec<f64>,
    r: Vec<f64>,
    ag_h: Vec<f64>,
    ag: Vec<f64>,
    tmp: Vec<f64>,
    hits: Vec<i8>,
    suf: Vec<f64>,
    w: Vec<f64>,
}

impl Work {
    fn new(n: usize, k: usize) -> Self {
        Work {
            p_h: vec![0.0; n],
            p: vec![0.0; n],
            r_h: vec![0.0; n],
            r: vec![0.0; n],
            ag_h: vec![0.0; n],
            ag: vec![0.0; n],
            tmp: vec![0.0; n],
            hits: vec![0; n],
            suf: vec![0.0; k],
            w: vec![0.0; k],
        }
    }
}

/// Which step `select_step` returned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StepKind {
    /// the trust-region step (inside the bounds, or contracted to stay strictly inside)
    TrustRegion,
    /// the step reflected at the first bound it crosses
    Reflected,
    /// the constrained Cauchy step along the scaled anti-gradient
    Cauchy,
}

/// `select_step(x, J_h, diag_h, g_h, p, p_h, d, Delta, lb, ub, theta)`. `w.p`, `w.p_h` hold the trust-region step
/// on entry; on return the chosen step and its hat-space form are in (`step`, `step_h`) of the returned kind's
/// buffers and the predicted reduction is returned.
#[allow(clippy::too_many_arguments)]
fn select_step<M: Model>(
    x: &[f64],
    fac: &M,
    g_h: &[f64],
    d: &[f64],
    delta: f64,
    lb: &[f64],
    ub: &[f64],
    theta: f64,
    w: &mut Work,
) -> Result<(StepKind, f64), IntersectError> {
    let n = x.len();
    for i in 0..n {
        w.tmp[i] = x[i] + w.p[i];
    }
    if in_bounds(&w.tmp, lb, ub) {
        let p_value = fac.evaluate(g_h, &w.p_h);
        return Ok((StepKind::TrustRegion, -p_value));
    }
    let p_stride = step_size_to_bound(x, &w.p, lb, ub, &mut w.hits);

    // reflected direction
    for i in 0..n {
        w.r_h[i] = if w.hits[i] != 0 { -w.p_h[i] } else { w.p_h[i] };
        w.r[i] = d[i] * w.r_h[i];
    }
    // restrict the trust-region step so that it hits the bound
    for i in 0..n {
        w.p[i] *= p_stride;
        w.p_h[i] *= p_stride;
        w.tmp[i] = x[i] + w.p[i]; // x_on_bound
    }
    let (_, to_tr) = intersect_trust_region(&w.p_h, &w.r_h, delta)?;
    let to_bound = step_size_to_bound(&w.tmp, &w.r, lb, ub, &mut w.hits);
    let r_stride = py_min(to_bound, to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let l = (1.0 - theta) * p_stride / r_stride;
        let u = if r_stride == to_bound { theta * to_bound } else { to_tr };
        (l, u)
    } else {
        (0.0, -1.0)
    };
    let r_value = if r_stride_l <= r_stride_u {
        let (a, b, c) = fac.quad_1d_s0(g_h, &w.r_h, &w.p_h);
        let (r_stride, r_value) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        for i in 0..n {
            w.r_h[i] *= r_stride;
            w.r_h[i] += w.p_h[i];
            w.r[i] = w.r_h[i] * d[i];
        }
        r_value
    } else {
        f64::INFINITY
    };

    // correct p_h to make it strictly interior
    for i in 0..n {
        w.p[i] *= theta;
        w.p_h[i] *= theta;
    }
    let p_value = fac.evaluate(g_h, &w.p_h);

    for i in 0..n {
        w.ag_h[i] = -g_h[i];
        w.ag[i] = d[i] * w.ag_h[i];
    }
    let to_tr = delta / norm(&w.ag_h);
    let to_bound = step_size_to_bound(x, &w.ag, lb, ub, &mut w.hits);
    let ag_stride = if to_bound < to_tr { theta * to_bound } else { to_tr };
    let (a, b) = fac.quad_1d(g_h, &w.ag_h);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    for i in 0..n {
        w.ag_h[i] *= ag_stride;
        w.ag[i] *= ag_stride;
    }

    if p_value < r_value && p_value < ag_value {
        Ok((StepKind::TrustRegion, -p_value))
    } else if r_value < p_value && r_value < ag_value {
        Ok((StepKind::Reflected, -r_value))
    } else {
        Ok((StepKind::Cauchy, -ag_value))
    }
}

fn step_of(w: &Work, kind: StepKind) -> (&[f64], &[f64]) {
    match kind {
        StepKind::TrustRegion => (&w.p, &w.p_h),
        StepKind::Reflected => (&w.r, &w.r_h),
        StepKind::Cauchy => (&w.ag, &w.ag_h),
    }
}

/// What ended the loop besides SciPy's statuses.
enum Stop {
    Scipy(i32),
    Callback,
    MaxIter,
    JacobianFailed,
    Factor(FactorError),
    Intersect(IntersectError),
    TwoD(TwoDError),
    MaxTime,
}

/// The end of the run's time ([`Options::max_seconds`]); the clock is read only with a finite limit.
pub(crate) struct Deadline(Option<(web_time::Instant, f64)>);

impl Deadline {
    pub(crate) fn new(max_seconds: Option<f64>) -> Self {
        Deadline(max_seconds.filter(|s| s.is_finite()).map(|s| (web_time::Instant::now(), s)))
    }
    fn expired(&self) -> bool {
        self.0.is_some_and(|(t, s)| t.elapsed().as_secs_f64() >= s)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish(
    x: Vec<f64>,
    cost: f64,
    f_true: Vec<f64>,
    g: Vec<f64>,
    g_norm: f64,
    lb: &[f64],
    ub: &[f64],
    bounded: bool,
    xtol: f64,
    stop: Option<Stop>,
    nfev: usize,
    njev: usize,
    iterations: usize,
    step_kinds: [usize; 3],
    factorizations: [usize; 3],
) -> Solution {
    let n = x.len();
    let mut active_mask = vec![0i8; n];
    if bounded {
        find_active_constraints(&x, lb, ub, xtol, &mut active_mask);
    }
    let status = match stop {
        None => Status::MaxNfev,
        Some(Stop::Scipy(1)) => Status::Gtol,
        Some(Stop::Scipy(2)) => Status::Ftol,
        Some(Stop::Scipy(3)) => Status::Xtol,
        Some(Stop::Scipy(4)) => Status::FtolXtol,
        Some(Stop::Scipy(_)) => unreachable!("check_termination returns 2, 3 or 4"),
        Some(Stop::Callback) => Status::Callback,
        Some(Stop::MaxIter) => Status::MaxIter,
        Some(Stop::MaxTime) => Status::MaxTime,
        Some(Stop::JacobianFailed) => Status::JacobianFailed,
        Some(Stop::Factor(e)) => Status::LinAlg(format!("{e:?}")),
        Some(Stop::Intersect(e)) => Status::LinAlg(format!("intersect_trust_region: {e:?}")),
        Some(Stop::TwoD(e)) => Status::LinAlg(format!("solve_trust_region_2d: {e:?}")),
    };
    Solution {
        x,
        cost,
        fun: f_true,
        grad: g,
        optimality: g_norm,
        active_mask,
        message: status.message(),
        status,
        nfev,
        njev,
        iterations,
        step_kinds,
        dense_factorizations: factorizations[0],
        structured_factorizations: factorizations[1],
        sparse_factorizations: factorizations[2],
        secant_updates: 0,
        geodesic_steps: 0,
        lsmr_solves: 0,
        lsmr_iterations: 0,
    }
}

/// Schubert's sparse secant update of the row-major `m x n` Jacobian `j` for the step `s` and residual change `df`:
/// per row, on its nonzero `pattern`, `J_i += (df_i - J_i s) s_i / (s_i . s_i)` (`s_i`: `s` on the row's pattern).
fn schubert_update(j: &mut [f64], pattern: &[bool], s: &[f64], df: &[f64], n: usize) {
    for ((row, pat), &dfi) in j.chunks_exact_mut(n).zip(pattern.chunks_exact(n)).zip(df) {
        let mut js = 0.0;
        let mut den = 0.0;
        for k in 0..n {
            js += row[k] * s[k];
            if pat[k] {
                den += s[k] * s[k];
            }
        }
        if den > 0.0 {
            let c = (dfi - js) / den;
            for k in 0..n {
                if pat[k] {
                    row[k] += c * s[k];
                }
            }
        }
    }
}

/// [`solve_lsq_trust_region`] on the iteration's factorisation; when a structured solve gives up, the iteration
/// continues on the dense factorisation (`refactor`), counted in `kinds[0]`.
#[allow(clippy::too_many_arguments)]
fn solve_tr(
    n: usize,
    m: usize,
    fac: &mut AugFactor,
    refactor: &mut dyn FnMut(&mut AugFactor) -> Result<(), FactorError>,
    delta: f64,
    alpha: f64,
    w: &mut Work,
    kinds: &mut [usize; 3],
) -> Result<f64, FactorError> {
    if let Some((a, _)) = solve_lsq_trust_region(n, m, fac, delta, alpha, &mut w.p_h, &mut w.suf, &mut w.w) {
        return Ok(a);
    }
    refactor(fac)?;
    kinds[0] += 1;
    let (a, _) = solve_lsq_trust_region(n, m, fac, delta, alpha, &mut w.p_h, &mut w.suf, &mut w.w).expect("dense solve");
    Ok(a)
}


/// Geodesic acceleration of the trust-region step `w.p_h` (scaled; `w.p = d w.p_h`) with damping `alpha`
/// ([`crate::Geodesic`]): on success `w.p_h` and `w.p` become `v + a/2` and the model's predicted reduction of that
/// step is returned. `None`: not applicable (not the dense factorisation, a failed or non-finite evaluation, the
/// acceleration too large, or the step leaving the trust region or the bounds); `w` is then unchanged. `nfev`
/// counts the evaluation.
#[allow(clippy::too_many_arguments)]
fn geodesic<P: Problem + ?Sized>(
    prob: &mut P,
    gd: &crate::Geodesic,
    x: &[f64],
    f: &[f64],
    j: &[f64],
    d: &[f64],
    fac: &AugFactor,
    alpha: f64,
    delta: f64,
    bounds: Option<(&[f64], &[f64])>,
    g_h: &[f64],
    w: &mut Work,
    nfev: &mut usize,
) -> Option<f64> {
    if fac.path_index() != 0 {
        return None;
    }
    let (m, n) = (f.len(), x.len());
    let vn = norm(&w.p_h);
    if !(vn > 0.0) {
        return None;
    }
    // r_vv from one more residual at x + h v
    let xt: Vec<f64> = (0..n).map(|i| x[i] + gd.h * w.p[i]).collect();
    let mut ft = vec![0.0; m];
    let ok = prob.residual(&xt, &mut ft);
    *nfev += 1;
    if !ok || !all_finite(&ft) {
        return None;
    }
    let mut rvv = vec![0.0; m];
    for r in 0..m {
        let jr = &j[r * n..(r + 1) * n];
        let jv: f64 = jr.iter().zip(&w.p).map(|(a, b)| a * b).sum();
        rvv[r] = (2.0 / gd.h) * ((ft[r] - f[r]) / gd.h - jv);
    }
    // b = D Jᵀ r_vv; a_h = -Σ_i v_i (v_iᵀ b) / (s_i² + α)
    let mut b = vec![0.0; n];
    for r in 0..m {
        let jr = &j[r * n..(r + 1) * n];
        for c in 0..n {
            b[c] += jr[c] * rvv[r];
        }
    }
    for c in 0..n {
        b[c] *= d[c];
    }
    let mut a_h = vec![0.0; n];
    for i in 0..fac.k() {
        let vi = fac.v_col(i);
        let si = fac.s()[i];
        let den = si * si + alpha;
        if !(den > 0.0) {
            continue;
        }
        let c: f64 = vi.iter().zip(&b).map(|(p, q)| p * q).sum::<f64>() / den;
        for k in 0..n {
            a_h[k] -= c * vi[k];
        }
    }
    let an = norm(&a_h);
    if !an.is_finite() || 2.0 * an / vn > gd.ratio_max {
        return None;
    }
    let p_new: Vec<f64> = (0..n).map(|i| w.p_h[i] + 0.5 * a_h[i]).collect();
    if norm(&p_new) > delta {
        return None;
    }
    let step: Vec<f64> = (0..n).map(|i| d[i] * p_new[i]).collect();
    if let Some((lb, ub)) = bounds {
        if (0..n).any(|i| !(x[i] + step[i] > lb[i] && x[i] + step[i] < ub[i])) {
            return None;
        }
    }
    w.p_h.copy_from_slice(&p_new);
    w.p.copy_from_slice(&step);
    Some(-evaluate_quadratic(fac, g_h, &w.p_h))
}

/// `trf_bounds`.
pub(crate) fn trf_bounds<P: Problem + ?Sized>(
    prob: &mut P,
    st: Start,
    lb: &[f64],
    ub: &[f64],
    scale: &[f64],
    o: &Options,
    callback: &mut dyn FnMut(&Iterate) -> bool,
) -> Solution {
    let Start { x0, f0, j0, deadline } = st;
    let (m, n) = (f0.len(), x0.len());
    let mut x = x0.clone();
    let mut f = f0;
    let mut f_true = f.clone();
    let mut nfev = 1usize;
    let mut j = j0;
    let mut njev = 1usize;
    let mut cost = match &o.loss {
        None => 0.5 * dot(&f, &f),
        Some(l) => l.scale(&mut f, &mut j, n),
    };
    let mut g = vec![0.0; n];
    compute_grad(&j, &f, n, &mut g);
    let scale_inv: Vec<f64> = scale.iter().map(|s| 1.0 / s).collect();

    let (mut v, mut dv) = (vec![0.0; n], vec![0.0; n]);
    cl_scaling_vector(&x, &g, lb, ub, &mut v, &mut dv);
    for i in 0..n {
        if dv[i] != 0.0 {
            v[i] *= scale_inv[i];
        }
    }
    let tmp: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i] / v[i].sqrt()).collect();
    let mut delta = norm(&tmp);
    if delta == 0.0 {
        delta = 1.0;
    }
    // SciPy computes `g_norm = norm(g * v, ord=np.inf)` here too; the loop recomputes it before reading it (NaN is
    // read only when the secant experiment's exact Jacobian fails before the first)
    let gv = vec![0.0; n];
    let mut g_norm = f64::NAN;

    let max_nfev = o.max_nfev.unwrap_or(100 * n);
    let mut alpha = 0.0f64;
    let mut stop: Option<Stop> = None;
    let mut iteration = 0usize;
    let mut fac = AugFactor::with_structure(m, n, true, o.structure);
    // a robust loss on no row is the linear loss, bit for bit
    if o.loss.is_some_and(|l| l.rows != Some(0)) {
        fac.sort_rows_by_size();
    }
    // `tr_solver = "lsmr"`: SciPy's 2-D subspace model instead of the factorisation
    let lsmr_o = match &o.tr_solver {
        TrSolver::Lsmr(l) => Some(l),
        TrSolver::Exact => None,
    };
    let mut sub = lsmr_o.map(|_| Subspace::new(m, n));
    let mut kinds = [0usize; 3];
    let mut w = Work::new(n, fac.k());
    let (mut d, mut diag_h, mut g_h, mut gv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], gv);
    let (mut x_new, mut f_new) = (vec![0.0; n], vec![0.0; m]);
    let mut cost_new = 0.0;
    let mut step_kinds = [0usize; 3];
    let mut geo_steps = 0usize;
    let mut active = vec![0i8; n];
    // the secant experiment (`Options::secant`): the exact Jacobians' nonzero pattern, the updates in a row since
    // the last exact one, all updates, and whether `j` is an exact one
    let mut pattern: Vec<bool> = if o.secant > 0 { j.iter().map(|&v| v != 0.0).collect() } else { Vec::new() };
    let (mut secant_run, mut secant_total) = (0usize, 0usize);
    let mut refresh = false;
    let (mut s_buf, mut df_buf) = if o.secant > 0 { (vec![0.0; n], vec![0.0; m]) } else { (Vec::new(), Vec::new()) };

    loop {
        if refresh {
            // an exact Jacobian at x (after a failed or rejected trial on an updated one, or before a stop)
            refresh = false;
            secant_run = 0;
            let ok = prob.jacobian(&x, &mut j);
            njev += 1;
            if !ok || !all_finite(&j) {
                stop = Some(Stop::JacobianFailed);
                break;
            }
            for (p, &v) in pattern.iter_mut().zip(&j) {
                *p |= v != 0.0;
            }
            compute_grad(&j, &f, n, &mut g);
        }
        cl_scaling_vector(&x, &g, lb, ub, &mut v, &mut dv);
        for i in 0..n {
            gv[i] = g[i] * v[i];
        }
        g_norm = norm_inf(&gv);
        if g_norm < o.gtol {
            if secant_run > 0 {
                refresh = true;
                continue;
            }
            stop = Some(Stop::Scipy(1));
        }
        if stop.is_some() || nfev == max_nfev {
            break;
        }
        if deadline.expired() {
            stop = Some(Stop::MaxTime);
            break;
        }
        if iteration >= o.max_iter {
            stop = Some(Stop::MaxIter);
            break;
        }
        for i in 0..n {
            if dv[i] != 0.0 {
                v[i] *= scale_inv[i];
            }
            d[i] = v[i].sqrt() * scale[i];
            diag_h[i] = g[i] * dv[i] * scale[i];
            g_h[i] = d[i] * g[i];
        }
        if let (Some(sub), Some(lo)) = (sub.as_mut(), lsmr_o) {
            sub.build(&j, &d, Some(&diag_h), &f, &g_h, delta, lo);
        } else {
            if let Err(e) = fac.factor(&j, &d, Some(&diag_h), &f) {
                if secant_run > 0 {
                    // an updated Jacobian that does not factor: an exact one at x
                    refresh = true;
                    continue;
                }
                stop = Some(Stop::Factor(e));
                break;
            }
            kinds[fac.path_index()] += 1;
        }
        let theta = py_max(0.995, 1.0 - g_norm);

        let mut actual_reduction = -1.0f64;
        let mut last_ratio = 0.0f64;
        while actual_reduction <= 0.0 && nfev < max_nfev && !deadline.expired() {
            if let Some(sub) = sub.as_ref() {
                if let Err(e) = sub.step(delta, &mut w.p_h) {
                    if secant_run > 0 {
                        refresh = true;
                    } else {
                        stop = Some(Stop::TwoD(e));
                    }
                    break;
                }
            } else {
                let mut refactor = |fac: &mut AugFactor| fac.factor_dense(&j, &d, Some(&diag_h), &f);
                alpha = match solve_tr(n, m, &mut fac, &mut refactor, delta, alpha, &mut w, &mut kinds) {
                    Ok(a) => a,
                    Err(e) => {
                        // on an updated Jacobian: an exact one at x, not a stop
                        if secant_run > 0 {
                            refresh = true;
                        } else {
                            stop = Some(Stop::Factor(e));
                        }
                        break;
                    }
                };
            }
            for i in 0..n {
                w.p[i] = d[i] * w.p_h[i];
            }
            let selected = match sub.as_ref() {
                Some(sub) => select_step(&x, sub, &g_h, &d, delta, lb, ub, theta, &mut w),
                None => select_step(&x, &fac, &g_h, &d, delta, lb, ub, theta, &mut w),
            };
            let (kind, predicted_reduction) = match selected {
                Ok(r) => r,
                Err(e) => {
                    if secant_run > 0 {
                        refresh = true;
                    } else {
                        stop = Some(Stop::Intersect(e));
                    }
                    break;
                }
            };
            let mut predicted_reduction = predicted_reduction;
            if let (Some(gd), None, StepKind::TrustRegion) = (&o.geodesic, sub.as_ref(), kind) {
                if nfev + 1 < max_nfev {
                    if let Some(pr) =
                        geodesic(prob, gd, &x, &f, &j, &d, &fac, alpha, delta, Some((lb, ub)), &g_h, &mut w, &mut nfev)
                    {
                        predicted_reduction = pr;
                        geo_steps += 1;
                    }
                }
            }
            step_kinds[kind as usize] += 1;
            let (step, step_h) = step_of(&w, kind);
            for i in 0..n {
                x_new[i] = x[i] + step[i];
            }
            // pure functions of the step: SciPy takes them after the evaluation
            let step_h_norm = norm(step_h);
            let step_norm = norm(step);
            make_strictly_feasible(&mut x_new, lb, ub, 0.0, &mut active);
            let ok = prob.residual(&x_new, &mut f_new);
            nfev += 1;
            if !ok || !all_finite(&f_new) {
                delta = 0.25 * step_h_norm;
                if secant_run > 0 {
                    // a failed trial on an updated Jacobian: an exact one at x before the next trial
                    refresh = true;
                    break;
                }
                continue;
            }
            cost_new = match &o.loss {
                None => 0.5 * dot(&f_new, &f_new),
                Some(l) => l.cost(&f_new),
            };
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) =
                update_tr_radius(delta, actual_reduction, predicted_reduction, step_h_norm, step_h_norm > 0.95 * delta);
            if let Some(s) = check_termination(actual_reduction, cost, step_norm, norm(&x), ratio, o.ftol, o.xtol) {
                if secant_run == 0 {
                    stop = Some(Stop::Scipy(s));
                    break;
                }
                // ftol / xtol met by a step of an updated Jacobian: not a stop; the step is taken as any other, then
                // an exact Jacobian at the point (x_new if accepted), whose next step decides
                refresh = true;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
            last_ratio = ratio;
            if actual_reduction <= 0.0 && secant_run > 0 {
                // a rejected trial on an updated Jacobian: an exact one at x before the next trial
                refresh = true;
                break;
            }
        }
        if matches!(stop, Some(Stop::Intersect(_)) | Some(Stop::Factor(_)) | Some(Stop::TwoD(_))) {
            break;
        }
        if actual_reduction > 0.0 {
            // `refresh`: an exact Jacobian at the new point, at the loop's top
            let update = !refresh && o.secant > 0 && secant_run < o.secant && last_ratio >= 0.25;
            if update {
                // the step and the residual change, before x and f become the new point
                for i in 0..n {
                    s_buf[i] = x_new[i] - x[i];
                }
                for i in 0..m {
                    df_buf[i] = f_new[i] - f[i];
                }
                schubert_update(&mut j, &pattern, &s_buf, &df_buf, n);
                if !all_finite(&j) {
                    // an update that overflowed (a tiny step on a row's pattern): an exact Jacobian at the new point
                    refresh = true;
                }
            }
            std::mem::swap(&mut x, &mut x_new);
            std::mem::swap(&mut f, &mut f_new);
            f_true.copy_from_slice(&f);
            cost = cost_new;
            if update {
                secant_run += 1;
                secant_total += 1;
            } else if !refresh {
                secant_run = 0;
                let ok = prob.jacobian(&x, &mut j);
                njev += 1;
                if !ok || !all_finite(&j) {
                    stop = Some(Stop::JacobianFailed);
                    iteration += 1;
                    break;
                }
                for (p, &v) in pattern.iter_mut().zip(&j) {
                    *p |= v != 0.0;
                }
                if let Some(l) = &o.loss {
                    l.scale(&mut f, &mut j, n);
                }
            }
            if !refresh {
                compute_grad(&j, &f, n, &mut g);
            }
        }
        iteration += 1;
        if callback(&Iterate { iteration, nfev, njev, x: &x, cost }) {
            stop = Some(Stop::Callback);
            break;
        }
    }
    let mut sol = finish(x, cost, f_true, g, g_norm, lb, ub, true, o.xtol, stop, nfev, njev, iteration, step_kinds, kinds);
    sol.secant_updates = secant_total;
    sol.geodesic_steps = geo_steps;
    if let Some(sub) = sub {
        sol.lsmr_solves = sub.lsmr_solves;
        sol.lsmr_iterations = sub.lsmr_iterations;
    }
    sol
}

/// `trf_no_bounds`.
pub(crate) fn trf_no_bounds<P: Problem + ?Sized>(
    prob: &mut P,
    st: Start,
    scale: &[f64],
    o: &Options,
    callback: &mut dyn FnMut(&Iterate) -> bool,
) -> Solution {
    let Start { x0, f0, j0, deadline } = st;
    let (m, n) = (f0.len(), x0.len());
    let mut x = x0.clone();
    let mut f = f0;
    let mut f_true = f.clone();
    let mut nfev = 1usize;
    let mut j = j0;
    let mut njev = 1usize;
    let mut cost = match &o.loss {
        None => 0.5 * dot(&f, &f),
        Some(l) => l.scale(&mut f, &mut j, n),
    };
    let mut g = vec![0.0; n];
    compute_grad(&j, &f, n, &mut g);
    let scale_inv: Vec<f64> = scale.iter().map(|s| 1.0 / s).collect();
    let tmp: Vec<f64> = (0..n).map(|i| x0[i] * scale_inv[i]).collect();
    let mut delta = norm(&tmp);
    if delta == 0.0 {
        delta = 1.0;
    }
    let max_nfev = o.max_nfev.unwrap_or(100 * n);
    let mut alpha = 0.0f64;
    let mut stop: Option<Stop> = None;
    let mut iteration = 0usize;
    let mut fac = AugFactor::with_structure(m, n, false, o.structure);
    // a robust loss on no row is the linear loss, bit for bit
    if o.loss.is_some_and(|l| l.rows != Some(0)) {
        fac.sort_rows_by_size();
    }
    let lsmr_o = match &o.tr_solver {
        TrSolver::Lsmr(l) => Some(l),
        TrSolver::Exact => None,
    };
    let mut sub = lsmr_o.map(|_| Subspace::new(m, n));
    let mut kinds = [0usize; 3];
    let mut w = Work::new(n, fac.k());
    let d = scale.to_vec();
    let mut g_h = vec![0.0; n];
    let (mut x_new, mut f_new) = (vec![0.0; n], vec![0.0; m]);
    let mut cost_new = 0.0;
    let mut g_norm;
    let mut step_kinds = [0usize; 3];
    let mut geo_steps = 0usize;

    loop {
        g_norm = norm_inf(&g);
        if g_norm < o.gtol {
            stop = Some(Stop::Scipy(1));
        }
        if stop.is_some() || nfev == max_nfev {
            break;
        }
        if deadline.expired() {
            stop = Some(Stop::MaxTime);
            break;
        }
        if iteration >= o.max_iter {
            stop = Some(Stop::MaxIter);
            break;
        }
        for i in 0..n {
            g_h[i] = d[i] * g[i];
        }
        if let (Some(sub), Some(lo)) = (sub.as_mut(), lsmr_o) {
            sub.build(&j, &d, None, &f, &g_h, delta, lo);
        } else {
            if let Err(e) = fac.factor(&j, &d, None, &f) {
                stop = Some(Stop::Factor(e));
                break;
            }
            kinds[fac.path_index()] += 1;
        }
        let mut actual_reduction = -1.0f64;
        while actual_reduction <= 0.0 && nfev < max_nfev && !deadline.expired() {
            let predicted_reduction = if let Some(sub) = sub.as_ref() {
                if let Err(e) = sub.step(delta, &mut w.p_h) {
                    stop = Some(Stop::TwoD(e));
                    break;
                }
                -sub.evaluate(&g_h, &w.p_h)
            } else {
                let mut refactor = |fac: &mut AugFactor| fac.factor_dense(&j, &d, None, &f);
                alpha = match solve_tr(n, m, &mut fac, &mut refactor, delta, alpha, &mut w, &mut kinds) {
                    Ok(a) => a,
                    Err(e) => {
                        stop = Some(Stop::Factor(e));
                        break;
                    }
                };
                -evaluate_quadratic(&fac, &g_h, &w.p_h)
            };
            step_kinds[0] += 1;
            for i in 0..n {
                w.p[i] = d[i] * w.p_h[i];
            }
            let mut predicted_reduction = predicted_reduction;
            if let (Some(gd), None) = (&o.geodesic, sub.as_ref()) {
                if nfev + 1 < max_nfev {
                    if let Some(pr) = geodesic(prob, gd, &x, &f, &j, &d, &fac, alpha, delta, None, &g_h, &mut w, &mut nfev) {
                        predicted_reduction = pr;
                        geo_steps += 1;
                    }
                }
            }
            for i in 0..n {
                x_new[i] = x[i] + w.p[i];
            }
            let ok = prob.residual(&x_new, &mut f_new);
            nfev += 1;
            let step_h_norm = norm(&w.p_h);
            if !ok || !all_finite(&f_new) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            cost_new = match &o.loss {
                None => 0.5 * dot(&f_new, &f_new),
                Some(l) => l.cost(&f_new),
            };
            actual_reduction = cost - cost_new;
            let (delta_new, ratio) =
                update_tr_radius(delta, actual_reduction, predicted_reduction, step_h_norm, step_h_norm > 0.95 * delta);
            let step_norm = norm(&w.p);
            if let Some(s) = check_termination(actual_reduction, cost, step_norm, norm(&x), ratio, o.ftol, o.xtol) {
                stop = Some(Stop::Scipy(s));
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if matches!(stop, Some(Stop::Factor(_)) | Some(Stop::TwoD(_))) {
            break;
        }
        if actual_reduction > 0.0 {
            std::mem::swap(&mut x, &mut x_new);
            std::mem::swap(&mut f, &mut f_new);
            f_true.copy_from_slice(&f);
            cost = cost_new;
            let ok = prob.jacobian(&x, &mut j);
            njev += 1;
            if !ok || !all_finite(&j) {
                stop = Some(Stop::JacobianFailed);
                iteration += 1;
                break;
            }
            if let Some(l) = &o.loss {
                l.scale(&mut f, &mut j, n);
            }
            compute_grad(&j, &f, n, &mut g);
        }
        iteration += 1;
        if callback(&Iterate { iteration, nfev, njev, x: &x, cost }) {
            stop = Some(Stop::Callback);
            break;
        }
    }
    let mut sol = finish(x, cost, f_true, g, g_norm, &[], &[], false, o.xtol, stop, nfev, njev, iteration, step_kinds, kinds);
    sol.geodesic_steps = geo_steps;
    if let Some(sub) = sub {
        sol.lsmr_solves = sub.lsmr_solves;
        sol.lsmr_iterations = sub.lsmr_iterations;
    }
    sol
}

#[cfg(test)]
mod tests {
    use super::all_finite;

    /// The chunked all_finite gives `iter().all(is_finite)`'s answer: lengths 0..=40 (every remainder of 16, one
    /// to two full chunks), NaN, +inf and -inf at each position, and the finite vectors (with -0.0 and subnormals).
    #[test]
    fn all_finite_is_the_plain_check() {
        for n in 0..=40usize {
            let v: Vec<f64> = (0..n).map(|i| [1.5, -0.0, 5e-324, -2.0e300][i % 4]).collect();
            assert!(all_finite(&v), "n = {n}");
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for at in 0..n {
                    let mut w = v.clone();
                    w[at] = bad;
                    assert!(!all_finite(&w), "n = {n}, entry {at} = {bad}");
                }
            }
        }
    }
}
