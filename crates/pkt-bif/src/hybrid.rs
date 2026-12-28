//! Periodic orbits through events: multi-segment hybrid boundary-value problems (pkt-bif's own code,
//! BSD-3-Clause; bifurcata's periodic orbits ([`crate::collocation`]) have no events).
//!
//! A hybrid cycle is a sequence of segments; segment `k` flows in regime `R_k` for a duration `T_k`, from the jumped
//! end of segment `k - 1` (cyclically) until the trigger of its ending event `e_k` is crossed. The unknowns are each
//! segment's trajectory, in rescaled time `τ ∈ [0, 1]` (orthogonal collocation: `N` equal intervals, Lagrange
//! polynomials of degree `m` on equispaced nodes, collocation at the `m` Gauss-Legendre points of each interval),
//! and its duration. The equations: collocation, `x_k(0) = P_{k-1}(x_{k-1}(1))` (the jump map of event `e_{k-1}`
//! in reduced coordinates) and `g_{e_k}(x_k(1)) = 0`. No phase condition is needed: each segment starts on an event
//! surface. Newton's method with the exact Jacobian (the model's tapes, the triggers' and assignments' tangents).
//!
//! **Floquet multipliers** from the monodromy matrix `M = S_K Φ_K ⋯ S_1 Φ_1`: `Φ_k` the segment's fundamental
//! matrix from the same collocation applied to the variational equation, `S_k = P_x + (f⁺ − P_x f⁻) g_x / (g_x f⁻)`
//! the saltation matrix of the event (`f⁻` before, `f⁺` after it, in their regimes). One multiplier is 1 (the flow
//! direction).
//!
//! **Start**: [`HybridCycle::from_simulation`] integrates the hybrid system (classical RK4 with a fixed step,
//! crossings located by bisection on the step) past its transient and takes the last repetition of the event
//! sequence as the guess. [`HybridCycle::continue_in`] follows a cycle in a parameter (natural continuation, the
//! previous cycle as the guess).

use crate::complex::Complex;
use crate::core_model::CoreModel;
use crate::events::{EventLayer, Regime};
use crate::linalg::{Lu, eigenvalues};
use crate::matrix::Matrix;
use crate::problem::BifurcationProblem;

/// Options of the hybrid boundary-value problem.
#[derive(Debug, Clone)]
pub struct HybridOptions {
    /// Collocation intervals per segment (default 20).
    pub intervals: usize,
    /// Polynomial degree (collocation points per interval; default 4).
    pub degree: usize,
    /// Newton tolerance on the update, relative (default 1e-12).
    pub tol: f64,
    /// Newton iterations (default 40).
    pub max_iter: usize,
    /// RK4 step of the start simulation, in model time (default 1e-3).
    pub sim_step: f64,
    /// Length of the start simulation (default 200).
    pub sim_time: f64,
}

impl Default for HybridOptions {
    fn default() -> Self {
        HybridOptions { intervals: 20, degree: 4, tol: 1e-12, max_iter: 40, sim_step: 1e-3, sim_time: 200.0 }
    }
}

/// One segment of a hybrid cycle.
#[derive(Debug, Clone)]
pub struct Segment {
    /// The regime the segment flows in.
    pub regime: Regime,
    /// The event that ends it (index into [`EventLayer::events`]).
    pub event: usize,
    /// Its duration.
    pub duration: f64,
    /// The reduced state at the nodes, `N m + 1` of them in rescaled time (node `i` at `τ = i / (N m)`).
    pub nodes: Vec<Vec<f64>>,
}

/// A hybrid cycle.
#[derive(Debug, Clone)]
pub struct HybridCycle {
    pub segments: Vec<Segment>,
    /// The parameters.
    pub lambda: Vec<f64>,
    /// Newton's final residual (max norm).
    pub residual: f64,
    /// Newton iterations of the last solve.
    pub iterations: usize,
    /// Floquet multipliers (after [`HybridCycle::floquet`]).
    pub multipliers: Vec<Complex>,
}

/// Gauss-Legendre points on [0, 1].
fn gauss_points(m: usize) -> Vec<f64> {
    let mut x = Vec::with_capacity(m);
    for i in 0..m {
        // Newton on P_m from the Chebyshev guess
        let mut t = (std::f64::consts::PI * (i as f64 + 0.75) / (m as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, t);
            for k in 2..=m {
                let p2 = ((2 * k - 1) as f64 * t * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let (p, pm1) = if m == 0 { (1.0, 0.0) } else if m == 1 { (t, 1.0) } else { (p1, p0) };
            let dp = m as f64 * (t * p - pm1) / (t * t - 1.0);
            let dt = p / dp;
            t -= dt;
            if dt.abs() < 1e-16 {
                break;
            }
        }
        x.push(0.5 * (1.0 - t));
    }
    x.sort_by(|a, b| a.total_cmp(b));
    x
}

/// Lagrange basis on the equispaced nodes l/m of [0, 1]: values and derivatives at s.
fn lagrange(m: usize, s: f64) -> (Vec<f64>, Vec<f64>) {
    let nodes: Vec<f64> = (0..=m).map(|l| l as f64 / m as f64).collect();
    let mut val = vec![0.0; m + 1];
    let mut der = vec![0.0; m + 1];
    for l in 0..=m {
        let mut v = 1.0;
        for q in 0..=m {
            if q != l {
                v *= (s - nodes[q]) / (nodes[l] - nodes[q]);
            }
        }
        val[l] = v;
        let mut d = 0.0;
        for r in 0..=m {
            if r == l {
                continue;
            }
            let mut p = 1.0 / (nodes[l] - nodes[r]);
            for q in 0..=m {
                if q != l && q != r {
                    p *= (s - nodes[q]) / (nodes[l] - nodes[q]);
                }
            }
            d += p;
        }
        der[l] = d;
    }
    (val, der)
}

struct Colloc {
    n_int: usize,
    m: usize,
    /// per Gauss point: basis values and derivatives (local s ∈ [0, 1])
    basis: Vec<(Vec<f64>, Vec<f64>)>,
}

impl Colloc {
    fn new(n_int: usize, m: usize) -> Colloc {
        Colloc { n_int, m, basis: gauss_points(m).into_iter().map(|s| lagrange(m, s)).collect() }
    }
    fn nodes(&self) -> usize {
        self.n_int * self.m + 1
    }
}

fn rk4(model: &CoreModel, u: &mut [f64], lambda: &[f64], h: f64) {
    let n = u.len();
    let mut k = vec![vec![0.0; n]; 4];
    let mut x = u.to_vec();
    model.residual(&x, lambda, &mut k[0]);
    for i in 0..n {
        x[i] = u[i] + 0.5 * h * k[0][i];
    }
    model.residual(&x, lambda, &mut k[1]);
    for i in 0..n {
        x[i] = u[i] + 0.5 * h * k[1][i];
    }
    model.residual(&x, lambda, &mut k[2]);
    for i in 0..n {
        x[i] = u[i] + h * k[2][i];
    }
    model.residual(&x, lambda, &mut k[3]);
    for i in 0..n {
        u[i] += h / 6.0 * (k[0][i] + 2.0 * k[1][i] + 2.0 * k[2][i] + k[3][i]);
    }
}

fn set(model: &CoreModel, r: &Regime) {
    model.set_regime(&r.discrete, &r.constants);
}

/// The jump map of event `e` in reduced coordinates, applied in `regime`: (jumped reduced state, new regime).
fn jump(model: &CoreModel, layer: &EventLayer, e: usize, u: &[f64], lambda: &[f64], regime: &Regime) -> (Vec<f64>, Regime) {
    set(model, regime);
    let y = model.full_state(u, lambda);
    let (y2, r2) = layer.fire(model, e, &y, lambda, regime);
    (model.reduce(&y2), r2)
}

/// The Jacobian of the jump map (reduced, n × n), exact: `K · DR · A` with `DR` from the assignments' tangents.
fn jump_jacobian(model: &CoreModel, layer: &EventLayer, e: usize, u: &[f64], lambda: &[f64], regime: &Regime) -> Matrix {
    set(model, regime);
    let n = u.len();
    let y = model.full_state(u, lambda);
    let mut out = Matrix::zeros(n, n);
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[j] = 1.0;
        let (dy, dp) = model.state_dir(&x);
        x[j] = 0.0;
        let d = layer.fire_tangent(model, e, &y, lambda, &dy, &dp);
        let red = model.reduce(&d);
        for i in 0..n {
            out[(i, j)] = red[i];
        }
    }
    out
}

impl HybridCycle {
    /// The guess from a simulation of the hybrid system from `u0` (reduced) in `regime`; the cycle is the last
    /// repetition of the event sequence, which must repeat within the simulated time.
    pub fn from_simulation(model: &CoreModel, layer: &EventLayer, u0: &[f64], lambda: &[f64], regime: &Regime, options: &HybridOptions) -> Result<HybridCycle, String> {
        let n = u0.len();
        let h = options.sim_step;
        let mut u = u0.to_vec();
        let mut reg = regime.clone();
        let mut t = 0.0;
        let mut seg_start = (u.clone(), 0.0, reg.clone());
        // (regime, start, duration, event)
        let mut segs: Vec<(Regime, Vec<f64>, f64, usize)> = Vec::new();
        set(model, &reg);
        let mut g = layer.g(model, &model.full_state(&u, lambda), lambda);
        while t < options.sim_time && segs.len() < 10_000 {
            let mut un = u.clone();
            set(model, &reg);
            rk4(model, &mut un, lambda, h);
            let gn = layer.g(model, &model.full_state(&un, lambda), lambda);
            let fired = (0..layer.events.len()).find(|&e| g[e] <= 0.0 && gn[e] > 0.0);
            match fired {
                None => {
                    u = un;
                    g = gn;
                    t += h;
                }
                Some(e) => {
                    // bisection on the step for the crossing
                    let (mut lo, mut hi) = (0.0, h);
                    for _ in 0..60 {
                        let mid = 0.5 * (lo + hi);
                        let mut um = u.clone();
                        rk4(model, &mut um, lambda, mid);
                        if layer.g(model, &model.full_state(&um, lambda), lambda)[e] > 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    let mut uc = u.clone();
                    rk4(model, &mut uc, lambda, hi);
                    t += hi;
                    segs.push((seg_start.2.clone(), seg_start.0.clone(), t - seg_start.1, e));
                    let (uj, r2) = jump(model, layer, e, &uc, lambda, &reg);
                    u = uj;
                    reg = r2;
                    set(model, &reg);
                    g = layer.g(model, &model.full_state(&u, lambda), lambda);
                    seg_start = (u.clone(), t, reg.clone());
                }
            }
        }
        // the shortest period K of the event and regime sequence at the end
        let s = segs.len();
        let period = (1..=s / 3).find(|&k| (0..2 * k).all(|i| segs[s - 1 - i].3 == segs[s - 1 - i - k].3 && segs[s - 1 - i].0 == segs[s - 1 - i - k].0));
        let k = period.ok_or("no repeating event sequence in the simulated time: no hybrid cycle found")?;
        let colloc = Colloc::new(options.intervals, options.degree);
        let mut segments = Vec::with_capacity(k);
        for (r, start, dur, e) in &segs[s - k..] {
            set(model, r);
            let nn = colloc.nodes();
            let mut nodes = Vec::with_capacity(nn);
            let mut x = start.clone();
            nodes.push(x.clone());
            let sub = 20;
            let dt = dur / ((nn - 1) * sub) as f64;
            for _ in 1..nn {
                for _ in 0..sub {
                    rk4(model, &mut x, lambda, dt);
                }
                nodes.push(x.clone());
            }
            debug_assert_eq!(nodes[0].len(), n);
            segments.push(Segment { regime: r.clone(), event: *e, duration: *dur, nodes });
        }
        set(model, regime);
        let mut c = HybridCycle { segments, lambda: lambda.to_vec(), residual: f64::NAN, iterations: 0, multipliers: Vec::new() };
        c.correct(model, layer, options)?;
        Ok(c)
    }

    /// The period: the sum of the durations.
    pub fn period(&self) -> f64 {
        self.segments.iter().map(|s| s.duration).sum()
    }

    fn residual_and_jacobian(&self, model: &CoreModel, layer: &EventLayer, colloc: &Colloc, want_jac: bool) -> (Vec<f64>, Option<Matrix>) {
        let kk = self.segments.len();
        let n = self.segments[0].nodes[0].len();
        let nn = colloc.nodes();
        let block = n * nn + 1;
        let size = kk * block;
        let mut r = vec![0.0; size];
        let mut jac = if want_jac { Some(Matrix::zeros(size, size)) } else { None };
        let lambda = &self.lambda;
        let h = 1.0 / colloc.n_int as f64;
        let mut f = vec![0.0; n];
        let mut jm = Matrix::zeros(n, n);
        for (k, seg) in self.segments.iter().enumerate() {
            set(model, &seg.regime);
            let off = k * block;
            let t_col = off + n * nn; // the duration's column
            let mut row = off;
            // collocation
            for j in 0..colloc.n_int {
                for (bv, bd) in &colloc.basis {
                    let mut x = vec![0.0; n];
                    let mut dx = vec![0.0; n];
                    for l in 0..=colloc.m {
                        let node = &seg.nodes[j * colloc.m + l];
                        for i in 0..n {
                            x[i] += bv[l] * node[i];
                            dx[i] += bd[l] * node[i] / h;
                        }
                    }
                    model.residual(&x, lambda, &mut f);
                    for i in 0..n {
                        r[row + i] = dx[i] - seg.duration * f[i];
                    }
                    if let Some(jac) = jac.as_mut() {
                        model.jacobian(&x, lambda, &mut jm);
                        for l in 0..=colloc.m {
                            let col0 = off + (j * colloc.m + l) * n;
                            for i in 0..n {
                                jac[(row + i, col0 + i)] += bd[l] / h;
                                for q in 0..n {
                                    jac[(row + i, col0 + q)] -= seg.duration * jm[(i, q)] * bv[l];
                                }
                            }
                        }
                        for i in 0..n {
                            jac[(row + i, t_col)] = -f[i];
                        }
                    }
                    row += n;
                }
            }
            // start: x_k(0) = P_{k-1}(x_{k-1}(1))
            let pk = (k + kk - 1) % kk;
            let prev = &self.segments[pk];
            let end_prev = prev.nodes.last().unwrap();
            let (p, _) = jump(model, layer, prev.event, end_prev, lambda, &prev.regime);
            for i in 0..n {
                r[row + i] = seg.nodes[0][i] - p[i];
            }
            if let Some(jac) = jac.as_mut() {
                let pj = jump_jacobian(model, layer, prev.event, end_prev, lambda, &prev.regime);
                let pcol = pk * block + (nn - 1) * n;
                for i in 0..n {
                    jac[(row + i, off + i)] += 1.0;
                    for q in 0..n {
                        jac[(row + i, pcol + q)] -= pj[(i, q)];
                    }
                }
            }
            row += n;
            // end: g_{e_k}(x_k(1)) = 0
            set(model, &seg.regime);
            let end = seg.nodes.last().unwrap();
            let gv = layer.g(model, &model.full_state(end, lambda), lambda)[seg.event];
            r[row] = gv;
            if let Some(jac) = jac.as_mut() {
                let ecol = off + (nn - 1) * n;
                let gu = layer.gradient_u(model, seg.event, end, lambda);
                for q in 0..n {
                    jac[(row, ecol + q)] = gu[q];
                }
            }
            debug_assert_eq!(row + 1, off + block);
        }
        (r, jac)
    }

    fn pack(&self) -> Vec<f64> {
        let mut x = Vec::new();
        for s in &self.segments {
            for node in &s.nodes {
                x.extend_from_slice(node);
            }
            x.push(s.duration);
        }
        x
    }

    fn unpack(&mut self, x: &[f64]) {
        let mut i = 0;
        for s in self.segments.iter_mut() {
            for node in s.nodes.iter_mut() {
                let n = node.len();
                node.copy_from_slice(&x[i..i + n]);
                i += n;
            }
            s.duration = x[i];
            i += 1;
        }
    }

    /// Newton's method on the boundary-value problem.
    pub fn correct(&mut self, model: &CoreModel, layer: &EventLayer, options: &HybridOptions) -> Result<(), String> {
        let saved = model.regime();
        let colloc = Colloc::new(options.intervals, options.degree);
        let mut x = self.pack();
        let mut result = Err(format!("hybrid cycle: Newton did not converge in {} iterations", options.max_iter));
        for it in 0..options.max_iter {
            let (r, j) = self.residual_and_jacobian(model, layer, &colloc, true);
            let rhs: Vec<f64> = r.iter().map(|v| -v).collect();
            let dx = match Lu::new(&j.unwrap()).and_then(|lu| lu.solve(&rhs)) {
                Ok(d) => d,
                Err(e) => {
                    result = Err(format!("hybrid cycle: singular Newton matrix ({})", e.detail));
                    break;
                }
            };
            let mut step = 0.0f64;
            for i in 0..x.len() {
                x[i] += dx[i];
                step = step.max(dx[i].abs() / x[i].abs().max(1.0));
            }
            self.unpack(&x);
            self.iterations = it + 1;
            if self.segments.iter().any(|s| !(s.duration > 0.0)) {
                result = Err("hybrid cycle: a segment's duration became non-positive".into());
                break;
            }
            if step <= options.tol {
                let (r, _) = self.residual_and_jacobian(model, layer, &colloc, false);
                self.residual = r.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                result = Ok(());
                break;
            }
        }
        model.set_regime(&saved.0, &saved.1);
        result
    }

    /// The Floquet multipliers (stored in `multipliers` and returned).
    pub fn floquet(&mut self, model: &CoreModel, layer: &EventLayer, options: &HybridOptions) -> Result<Vec<Complex>, String> {
        let saved = model.regime();
        let colloc = Colloc::new(options.intervals, options.degree);
        let n = self.segments[0].nodes[0].len();
        let kk = self.segments.len();
        let lambda = self.lambda.clone();
        let h = 1.0 / colloc.n_int as f64;
        let m = colloc.m;
        let mut mono = Matrix::identity(n);
        let mut jm = Matrix::zeros(n, n);
        for k in 0..kk {
            let seg = &self.segments[k];
            set(model, &seg.regime);
            // the segment's fundamental matrix, interval by interval
            let mut phi = Matrix::identity(n);
            for j in 0..colloc.n_int {
                // unknowns z_1..z_m (n each); equations at the m Gauss points
                let mut a = Matrix::zeros(n * m, n * m);
                let mut b = Matrix::zeros(n * m, n);
                for (c, (bv, bd)) in colloc.basis.iter().enumerate() {
                    let mut x = vec![0.0; n];
                    for l in 0..=m {
                        let node = &seg.nodes[j * m + l];
                        for i in 0..n {
                            x[i] += bv[l] * node[i];
                        }
                    }
                    model.jacobian(&x, &lambda, &mut jm);
                    for l in 0..=m {
                        for i in 0..n {
                            for q in 0..n {
                                let v = if i == q { bd[l] / h } else { 0.0 } - seg.duration * jm[(i, q)] * bv[l];
                                if l == 0 {
                                    b[(c * n + i, q)] -= v;
                                } else {
                                    a[(c * n + i, (l - 1) * n + q)] += v;
                                }
                            }
                        }
                    }
                }
                let lu = Lu::new(&a).map_err(|e| format!("Floquet: {}", e.detail))?;
                let mut step = Matrix::zeros(n, n);
                for q in 0..n {
                    let col: Vec<f64> = (0..n * m).map(|r| b[(r, q)]).collect();
                    let z = lu.solve(&col).map_err(|e| format!("Floquet: {}", e.detail))?;
                    for i in 0..n {
                        step[(i, q)] = z[(m - 1) * n + i];
                    }
                }
                phi = step.mul(&phi);
            }
            // saltation at the segment's end
            let end = seg.nodes.last().unwrap().clone();
            let mut fm = vec![0.0; n];
            model.residual(&end, &lambda, &mut fm);
            let gu = layer.gradient_u(model, seg.event, &end, &lambda);
            let pj = jump_jacobian(model, layer, seg.event, &end, &lambda, &seg.regime);
            let (ujump, r2) = jump(model, layer, seg.event, &end, &lambda, &seg.regime);
            set(model, &r2);
            let mut fp = vec![0.0; n];
            model.residual(&ujump, &lambda, &mut fp);
            let gf: f64 = gu.iter().zip(&fm).map(|(a, b)| a * b).sum();
            if gf.abs() < 1e-300 {
                return Err(format!("Floquet: segment {k} meets its event surface tangentially"));
            }
            let pf = pj.mul_vec(&fm);
            let mut s = pj.clone();
            for i in 0..n {
                for q in 0..n {
                    s[(i, q)] += (fp[i] - pf[i]) * gu[q] / gf;
                }
            }
            mono = s.mul(&phi).mul(&mono);
        }
        model.set_regime(&saved.0, &saved.1);
        let mu = eigenvalues(&mono).map_err(|e| format!("Floquet: {}", e.detail))?;
        self.multipliers = mu.clone();
        Ok(mu)
    }

    /// Natural continuation in parameter `k` through `values`: one corrected cycle per value (the previous one as
    /// the guess). Stops at the first value that does not converge, returning the cycles so far and the error.
    pub fn continue_in(&self, model: &CoreModel, layer: &EventLayer, k: usize, values: &[f64], options: &HybridOptions) -> (Vec<HybridCycle>, Option<String>) {
        let mut out = Vec::new();
        let mut cur = self.clone();
        for &v in values {
            cur.lambda[k] = v;
            match cur.correct(model, layer, options) {
                Ok(()) => out.push(cur.clone()),
                Err(e) => return (out, Some(format!("at {} = {v}: {e}", model.parameter_name(k)))),
            }
        }
        (out, None)
    }
}
