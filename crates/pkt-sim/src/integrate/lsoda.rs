//! LSODA-type integration (Petzold 1983): variable-order Adams-Moulton (orders 1-12, functional iteration) for
//! non-stiff stretches, BDF (orders 1-5, block Newton on the exact Jacobian) for stiff ones, switching
//! automatically. A re-implementation on the core's lanes in Nordsieck form with fixed-step coefficients and
//! rescaling on step changes, as LSODE/LSODA do; not ODEPACK's code, so results agree with SciPy's LSODA to the
//! tolerance, not bit for bit.
//!
//! Nordsieck history z_j = h^j y^(j) / j!, j = 0..q. Predict with the Pascal matrix; correct z = z_pred + ℓ e with
//! the method's ℓ (ℓ_1 = 1): Adams ℓ from ∫_{-1}^{x} Π_{i<q} (1 + u/i) du, BDF ℓ from Π_{i<=q} (1 + x/i), each
//! normalised by its x coefficient. Local error by Milne's device: Adams γ*_q / (γ_q - γ*_q) (AB/AM error
//! constants), BDF 1 / (q + 2), times ℓ_0 e. Order and step selection as LSODE (factors 1.3, 1.2, 1.4).
//! Stiffness switching: Adams -> BDF when BDF could take a step at least 5 times larger than Adams can (Adams is
//! limited by accuracy and by convergence of functional iteration, |J| estimated from its contraction); BDF -> Adams
//! when the reverse holds (|J| from the exact block Jacobians).

use pkt_model::error::CoreError;
use pkt_kernels::lanes;
use crate::multistep::{log_op, logs, Ctx, MsOp};
use crate::rk::Tableau;
use crate::solver::{Compiled, SimOptions, SimResult, Work};

const MAX_ADAMS: usize = 12;
const MAX_BDF: usize = 5;
const MAXCOR: usize = 3;

/// Polynomial coefficients (ascending) of a product of (1 + x / i).
fn poly_prod(roots: impl Iterator<Item = usize>) -> Vec<f64> {
    let mut p = vec![1.0];
    for i in roots {
        let mut n = vec![0.0; p.len() + 1];
        for (k, &c) in p.iter().enumerate() {
            n[k] += c;
            n[k + 1] += c / i as f64;
        }
        p = n;
    }
    p
}

/// ℓ of order q (length q + 1), ℓ_1 = 1.
pub fn ell(bdf: bool, q: usize) -> Vec<f64> {
    if bdf {
        let p = poly_prod(1..=q);
        let s = p[1];
        p.iter().map(|c| c / s).collect()
    } else {
        // Λ(x) = ∫_{-1}^{x} Π_{i<q} (1 + u/i) du
        let p = poly_prod(1..q);
        let mut l = vec![0.0; q + 1];
        for (k, &c) in p.iter().enumerate() {
            l[k + 1] = c / (k + 1) as f64;
        }
        // value at -1
        let at = (1..=q).map(|k| l[k] * (-1.0f64).powi(k as i32)).sum::<f64>();
        l[0] = -at;
        let s = l[1];
        l.iter().map(|c| c / s).collect()
    }
}

/// Adams-Bashforth (γ) and Adams-Moulton (γ*) error constants of order k: γ_k from γ_0 = 1,
/// Σ_{j<=k} γ_j / (k + 1 - j) = 1; γ*_k = γ_k - γ_{k-1}.
pub fn adams_constants(kmax: usize) -> (Vec<f64>, Vec<f64>) {
    let mut g = vec![1.0f64; kmax + 2];
    for k in 1..=kmax + 1 {
        let mut s = 0.0;
        for j in 0..k {
            s += g[j] / (k + 1 - j) as f64;
        }
        g[k] = 1.0 - s;
    }
    let gs: Vec<f64> = (0..=kmax + 1).map(|k| if k == 0 { 1.0 } else { g[k] - g[k - 1] }).collect();
    (g, gs)
}

struct Fam {
    bdf: bool,
    /// error constant (LTE per h^{p+1} y^{(p+1)}) of order p, p = 1..=max
    c: Vec<f64>,
    /// Milne factor of order q: LTE ≈ milne[q] |ℓ_0 e|
    milne: Vec<f64>,
    ells: Vec<Vec<f64>>,
    max: usize,
}

fn fam(bdf: bool) -> Fam {
    let max = if bdf { MAX_BDF } else { MAX_ADAMS };
    let (g, gs) = adams_constants(max + 2);
    let mut c = vec![0.0; max + 3];
    let mut milne = vec![0.0; max + 1];
    for p in 1..=max + 2 {
        c[p] = if bdf { 1.0 / (p + 1) as f64 } else { gs[p].abs() };
    }
    for q in 1..=max {
        milne[q] = if bdf { 1.0 / (q + 2) as f64 } else { (gs[q] / (g[q] - gs[q])).abs() };
    }
    let ells = (0..=max).map(|q| if q == 0 { vec![] } else { ell(bdf, q) }).collect();
    Fam { bdf, c, milne, ells, max }
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

impl Compiled {
    fn wnorm<const W: usize>(&self, v: &[[f64; W]], y: &[[f64; W]], o: &SimOptions) -> f64 {
        self.wnorm_lanes(v, y, o).iter().fold(0.0f64, |m, &x| m.max(if x.is_nan() { f64::INFINITY } else { x }))
    }

    /// the weighted RMS norm of each lane
    fn wnorm_lanes<const W: usize>(&self, v: &[[f64; W]], y: &[[f64; W]], o: &SimOptions) -> [f64; W] {
        let ns = v.len();
        if ns == 0 {
            return [0.0; W];
        }
        std::array::from_fn(|q| {
            let mut s = 0.0;
            for i in 0..ns {
                let sc = o.atol + o.rtol * y[i][q].abs();
                s += (v[i][q] / sc).powi(2);
            }
            (s / ns as f64).sqrt()
        })
    }

    /// max over lanes and blocks of the block Jacobian's infinity norm, at the current registers
    fn jac_norm<const W: usize>(&self, w: &mut Work<W>) -> f64 {
        let mut m = 0.0f64;
        for blk in &self.blocks {
            lanes::run::<W>(&blk.inner_jac, &mut w.r);
            let n = blk.states.len();
            let mut rows = vec![[0.0f64; W]; n];
            for (e, &(i, _)) in blk.jent.iter().enumerate() {
                let v = w.r[blk.jreg[e] as usize];
                for q in 0..W {
                    rows[i as usize][q] += v[q].abs();
                }
            }
            for r in rows {
                for x in r {
                    m = m.max(x);
                }
            }
        }
        m
    }

    pub(crate) fn integrate_lsoda_impl<const W: usize>(
        &self,
        w: &mut Work<W>,
        o: &SimOptions,
        ctx: &mut Ctx<W>,
        res: &mut SimResult<W>,
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        let fams = [fam(false), fam(true)];
        let mut mode = 0usize; // 0 Adams, 1 BDF
        let mut q = 1usize;
        // the step grows only where the order and step are selected, so it is limited there and here
        let dtmax = o.controller.dtmax.unwrap_or(f64::INFINITY);
        let mut h = ctx.h0.min(dtmax);
        let mut t = o.t0;
        let mut z: Vec<Vec<[f64; W]>> = vec![vec![[0.0; W]; ns]; MAX_ADAMS + 2];
        let mut e = vec![[0.0f64; W]; ns];
        let mut e_prev = vec![[0.0f64; W]; ns];
        let mut have_prev = false;
        let mut h_prev = h;
        let mut since_change = 0usize;
        let mut jnorm_ad = 0.0f64; // Adams' estimate of |J|
        let mut since_switch_check = 0usize;
        let mut scratch = w.r.clone();
        let mut ypred = vec![[0.0f64; W]; ns];
        // a tableau with one implicit stage and no predictor: the BDF corrector runs as an implicit stage
        let stage_tab = Tableau::implicit_euler();
        if w.k.len() < 2 * ns {
            w.k.resize(2 * ns, [0.0; W]);
        }
        let init = |c: &Compiled, w: &mut Work<W>, z: &mut Vec<Vec<[f64; W]>>, h: f64| {
            let f = c.rates(w);
            for i in 0..ns {
                z[0][i] = w.y[i];
                z[1][i] = f[i].map(|x| x * h);
            }
        };
        init(self, w, &mut z, h);
        log_op(res, o, MsOp::NordsieckRestart { t, h }, &w.y);
        // a change of the step or order, recorded for the forward sensitivities
        let scale_op = |res: &mut SimResult<W>, order: usize, factor: f64| {
            if logs(res, o) {
                res.ms.get_or_insert_with(Default::default).ops.push(MsOp::NordsieckScale { order, factor });
            }
        };
        let rescale = |z: &mut Vec<Vec<[f64; W]>>, q: usize, r: f64| {
            let mut f = 1.0;
            for row in z.iter_mut().take(q + 1).skip(1) {
                f *= r;
                for v in row.iter_mut() {
                    for x in v.iter_mut() {
                        *x *= f;
                    }
                }
            }
        };
        // z <- z P (Pascal), and its exact inverse (the additions undone in reverse order)
        let predict = |z: &mut Vec<Vec<[f64; W]>>, q: usize, sign: f64| {
            if sign > 0.0 {
                for k in 0..q {
                    for j in (k..q).rev() {
                        for i in 0..ns {
                            for l in 0..W {
                                z[j][i][l] += z[j + 1][i][l];
                            }
                        }
                    }
                }
            } else {
                for k in (0..q).rev() {
                    for j in k..q {
                        for i in 0..ns {
                            for l in 0..W {
                                z[j][i][l] -= z[j + 1][i][l];
                            }
                        }
                    }
                }
            }
        };
        let hard = ctx.hard.clone();
        // the lane that limited the step size last in this stop interval (a rejection's cause, or the largest error
        // of an accepted step): named when the step size falls below its minimum
        let mut culprit: Option<usize>;
        // where the step size first fell below its minimum (time, BDF), and the attempts below it since (see below)
        let mut below: Option<(f64, bool)> = None;
        let mut below_attempts = 0usize;
        let mut limits = [0usize; W];
        for &stop in &hard {
            // a lane named for this interval only (never one from an earlier interval)
            culprit = None;
            while t < stop {
                crate::multistep::too_many(res, o, t, &limits)?;
                if stop - t <= 1e-13 * t.abs().max(1.0) {
                    // a gap below the smallest step (stops one ulp apart, e.g. per-lane event times): moved onto the
                    // stop; the state would change by about f * gap, below any tolerance. Not a failed solve
                    t = stop;
                    break;
                }
                let hmin = 1e-13 * t.abs().max(1.0);
                // the step that still moves t; ODEPACK and CVODE have no other limit (their default hmin is 0)
                let floor = f64::EPSILON * t.abs().max(1.0);
                if t + h >= stop * (1.0 - 1e-14) {
                    let hn = stop - t;
                    rescale(&mut z, q, hn / h);
                    scale_op(res, q, hn / h);
                    h = hn;
                    since_change = 0;
                }
                let t_old = t;
                let f = &fams[mode];
                // one accepted step
                let est = loop {
                    // Below hmin the history is what fails (a jump in the rates, or high-order terms that no smaller
                    // step repairs): start again at order 1 from the last state, and go down to `floor`, the step
                    // a jump is only passed with (h J about the tolerance). A run that does not get on (a solution
                    // that blows up) fails as at the first hmin. A run that never reaches hmin is unchanged bit for
                    // bit.
                    if h < hmin {
                        if below.is_none_or(|(at, _)| t - at > 1e-9 * at.abs().max(1.0)) {
                            below = Some((t, f.bdf));
                            below_attempts = 0;
                        }
                        below_attempts += 1;
                        if h < 0.99 * floor || below_attempts > 100 {
                            let (at, bdf) = below.unwrap_or((t, f.bdf));
                            return Err(CoreError::SolveFailed {
                                lane: culprit,
                                reason: format!("LSODA ({}): step size below its minimum", if bdf { "BDF" } else { "Adams" }),
                                time: at,
                            });
                        }
                        if q > 1 {
                            for i in 0..ns {
                                w.rr[i] = z[0][i];
                            }
                            self.rhs_at(w, t, true, 0);
                            q = 1;
                            since_change = 0;
                            have_prev = false;
                            for row in z.iter_mut().skip(2) {
                                row.fill([0.0; W]);
                            }
                            for i in 0..ns {
                                z[1][i] = w.k[i].map(|x| x * h);
                            }
                            w.have.iter_mut().for_each(|v| *v = false);
                            log_op(res, o, MsOp::NordsieckRestart { t, h }, &z[0]);
                        }
                    }
                    let tn = if (t + h - stop).abs() <= 1e-14 * stop.abs().max(1.0) { stop } else { t + h };
                    predict(&mut z, q, 1.0);
                    let l = &f.ells[q];
                    let mut ok = true;
                    for i in 0..ns {
                        ypred[i] = z[0][i];
                    }
                    if !f.bdf {
                        // functional iteration: e <- h f(y_pred + ℓ0 e) - z1
                        for v in e.iter_mut() {
                            *v = [0.0; W];
                        }
                        let mut old = f64::INFINITY;
                        let mut conv = false;
                        let mut rate_max = 0.0f64;
                        for m in 0..MAXCOR {
                            for i in 0..ns {
                                w.rr[i] = std::array::from_fn(|k| ypred[i][k] + l[0] * e[i][k]);
                            }
                            self.rhs_at(w, tn, true, 0);
                            w.newton_iters += 1;
                            let mut delta = vec![[0.0f64; W]; ns];
                            for i in 0..ns {
                                for k in 0..W {
                                    let en = h * w.k[i][k] - z[1][i][k];
                                    delta[i][k] = l[0] * (en - e[i][k]);
                                    e[i][k] = en;
                                }
                            }
                            let dl = self.wnorm_lanes(&delta, &ypred, o);
                            culprit = Some(crate::multistep::worst_lane(&dl));
                            let dn = dl.iter().fold(0.0f64, |m, &x| m.max(if x.is_nan() { f64::INFINITY } else { x }));
                            if m > 0 && old > 0.0 {
                                rate_max = rate_max.max(dn / old);
                            }
                            if !dn.is_finite() {
                                break;
                            }
                            // newton_tol as given: the floor of 10 eps / rtol (`rk::newton_tol`, which the BDF
                            // corrector has) is not used here: it fixed none of the failures seen at tight rtol, and
                            // with it some runs at rtol 1e-13 took many times the steps or failed
                            if dn <= o.newton_tol || (m > 0 && dn / old < 0.9 && (dn / old) / (1.0 - dn / old) * dn <= o.newton_tol) {
                                conv = true;
                                break;
                            }
                            if m > 0 && dn > 2.0 * old {
                                break;
                            }
                            old = dn;
                        }
                        if rate_max > 0.0 {
                            jnorm_ad = jnorm_ad.max(rate_max / (h * l[0]));
                        }
                        ok = conv;
                    } else {
                        // Newton, block by block: Y - hℓ0 f(Y) = y_pred - ℓ0 z1, e = (Y - y_pred) / ℓ0
                        let g = h * l[0];
                        for i in 0..ns {
                            w.rr[i] = std::array::from_fn(|k| ypred[i][k] - l[0] * z[1][i][k]);
                            w.k[i] = z[1][i].map(|x| x / h);
                        }
                        if let Err(bad) = self.implicit_stage(w, tn, g, 1, &stage_tab, o) {
                            culprit = bad.iter().position(|&b| b);
                            ok = false;
                        } else {
                            for i in 0..ns {
                                let y = w.r[self.state_regs[i] as usize];
                                e[i] = std::array::from_fn(|k| (y[k] - ypred[i][k]) / l[0]);
                            }
                        }
                    }
                    if !ok {
                        crate::multistep::count_attempt(&mut limits, culprit);
                        res.newton_failures += 1;
                        res.rejected += 1;
                        predict(&mut z, q, -1.0);
                        rescale(&mut z, q, 0.25);
                        scale_op(res, q, 0.25);
                        h *= 0.25;
                        since_change = 0;
                        w.have.iter_mut().for_each(|v| *v = false);
                        continue;
                    }
                    let le: Vec<[f64; W]> = e.iter().map(|v| v.map(|x| l[0] * x)).collect();
                    let ynew: Vec<[f64; W]> = (0..ns).map(|i| std::array::from_fn(|k| ypred[i][k] + le[i][k])).collect();
                    let el = self.wnorm_lanes(&le, &ynew, o);
                    let est = f.milne[q] * el.iter().fold(0.0f64, |m, &x| m.max(if x.is_nan() { f64::INFINITY } else { x }));
                    if est > 1.0 {
                        crate::multistep::limited_by(&mut culprit, &mut limits, Some(crate::multistep::worst_lane(&el)));
                        res.rejected += 1;
                        predict(&mut z, q, -1.0);
                        let mut r = (0.9 * libm::pow(est, -1.0 / (q as f64 + 1.0))).clamp(0.2, 0.9);
                        // the smallest step is tried before giving up
                        if h * r < floor && h > 1.001 * floor {
                            r = floor / h;
                        }
                        rescale(&mut z, q, r);
                        scale_op(res, q, r);
                        h *= r;
                        since_change = 0;
                        continue;
                    }
                    // accept: z = z_pred + ℓ e
                    for j in 0..=q {
                        for i in 0..ns {
                            for k in 0..W {
                                z[j][i][k] += l[j] * e[i][k];
                            }
                        }
                    }
                    t = tn;
                    crate::multistep::limited_by(&mut culprit, &mut limits, Some(crate::multistep::worst_lane(&el)));
                    break est;
                };
                res.steps += 1;
                if o.record_steps {
                    res.step_log.push((t_old, t - t_old));
                }
                // registers and states at t
                w.r[0] = [t; W];
                for i in 0..ns {
                    w.y[i] = z[0][i];
                    w.r[self.state_regs[i] as usize] = z[0][i];
                }
                if o.record_states > 0 && !res.record_truncated {
                    res.step_y.push((res.steps, w.y.clone()));
                }
                log_op(res, o, MsOp::NordsieckAccept { t, h, order: q, bdf: f.bdf }, &w.y);
                lanes::run::<W>(&self.all_tape, &mut w.r);
                // outputs inside (t_old, t): the Nordsieck polynomial
                while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] < t && ctx.times[ctx.next_out] > t_old {
                    let to = ctx.times[ctx.next_out];
                    let s = (to - t) / h;
                    scratch.copy_from_slice(&w.r);
                    for i in 0..ns {
                        let mut y = [0.0f64; W];
                        let mut p = 1.0;
                        for zj in z.iter().take(q + 1) {
                            for k in 0..W {
                                y[k] += zj[i][k] * p;
                            }
                            p *= s;
                        }
                        scratch[self.state_regs[i] as usize] = y;
                    }
                    scratch[0] = [to; W];
                    lanes::run::<W>(&self.all_tape, &mut scratch);
                    res.values.push(ctx.selections.iter().map(|&reg| scratch[reg as usize]).collect());
                    if logs(res, o) {
                        let yi: Vec<[f64; W]> = self.state_regs.iter().map(|&r| scratch[r as usize]).collect();
                        log_op(res, o, MsOp::NordsieckInterp { to, t, h, order: q }, &yi);
                    }
                    ctx.next_out += 1;
                }
                if t < stop {
                    while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] == t {
                        res.values.push(ctx.selections.iter().map(|&reg| w.r[reg as usize]).collect());
                        log_op(res, o, MsOp::At { t }, &w.y);
                        ctx.next_out += 1;
                    }
                }
                since_change += 1;
                since_switch_check += 1;
                // order and step selection (after q + 1 steps at this order and step)
                let f = &fams[mode];
                let mut rh = 1.0;
                let mut newq = q;
                if since_change > q {
                    let rhsm = 1.0 / (1.2 * libm::pow(est, 1.0 / (q as f64 + 1.0)) + 1.2e-6);
                    let mut best = rhsm;
                    if q > 1 {
                        let zq: Vec<[f64; W]> = z[q].clone();
                        let ed = f.c[q - 1] * factorial(q) * self.wnorm(&zq, &w.y, o);
                        let rhdn = 1.0 / (1.3 * libm::pow(ed, 1.0 / q as f64) + 1.3e-6);
                        if rhdn > best {
                            best = rhdn;
                            newq = q - 1;
                        }
                    }
                    if q < f.max && have_prev {
                        let lq = f.ells[q][q];
                        let r = (h / h_prev).powi(q as i32 + 1);
                        let d: Vec<[f64; W]> = (0..ns)
                            .map(|i| std::array::from_fn(|k| lq * (e[i][k] - r * e_prev[i][k]) / ((q + 1) as f64 * (q + 2) as f64)))
                            .collect();
                        let eu = f.c[q + 1] * factorial(q + 2) * self.wnorm(&d, &w.y, o);
                        let rhup = 1.0 / (1.4 * libm::pow(eu, 1.0 / (q as f64 + 2.0)) + 1.4e-6);
                        if rhup > best {
                            best = rhup;
                            newq = q + 1;
                        }
                    }
                    rh = best.min(10.0);
                    if rh < 1.1 && newq == q {
                        rh = 1.0;
                    }
                }
                if newq != q && logs(res, o) {
                    let op = MsOp::NordsieckOrder { from: q, to: newq, bdf: f.bdf };
                    res.ms.get_or_insert_with(Default::default).ops.push(op);
                }
                if newq == q + 1 {
                    let lq = f.ells[q][q];
                    for i in 0..ns {
                        z[q + 1][i] = e[i].map(|x| lq * x / (q + 1) as f64);
                    }
                } else if newq + 1 == q {
                    for i in 0..ns {
                        z[q][i] = [0.0; W];
                    }
                }
                // stiffness switching, every 10 steps
                let mut newmode = mode;
                if since_switch_check >= 10 && rh >= 1.0 {
                    since_switch_check = 0;
                    let h_acc = h * rh.max(1.0);
                    if mode == 0 && jnorm_ad > 0.0 {
                        let qb = newq.min(MAX_BDF);
                        let h_conv = 0.5 / (fams[0].ells[newq][0] * jnorm_ad);
                        let h_ad = h_acc.min(h_conv);
                        let ratio = fams[1].c[qb] / fams[0].c[newq];
                        let h_bdf = h_acc * libm::pow(ratio, -1.0 / (qb as f64 + 1.0));
                        if h_bdf > 5.0 * h_ad {
                            newmode = 1;
                            newq = qb;
                            rh = (h_bdf / h).min(10.0);
                        } else if h_conv < h_acc {
                            rh = (h_conv / h).min(rh);
                        }
                    } else if mode == 1 {
                        let jn = self.jac_norm(w);
                        let qa = newq;
                        let h_conv = if jn > 0.0 { 0.5 / (fams[0].ells[qa][0] * jn) } else { f64::INFINITY };
                        let ratio = fams[0].c[qa] / fams[1].c[qa];
                        let h_ad = (h_acc * libm::pow(ratio, -1.0 / (qa as f64 + 1.0))).min(h_conv);
                        if h_ad > 5.0 * h_acc {
                            newmode = 0;
                            jnorm_ad = jn;
                            rh = (h_ad / h).min(10.0);
                        }
                    }
                }
                // controller.dtmax; a factor within rounding of 1 is 1 (no rescaling, the step count goes on)
                if h * rh > dtmax {
                    rh = dtmax / h;
                    if (rh - 1.0).abs() <= 1e-12 {
                        rh = 1.0;
                    }
                }
                e_prev.copy_from_slice(&e);
                have_prev = true;
                h_prev = h;
                if newq != q || newmode != mode || rh != 1.0 {
                    q = newq;
                    mode = newmode;
                    rescale(&mut z, q, rh);
                    scale_op(res, q, rh);
                    h *= rh;
                    since_change = 0;
                    have_prev = false;
                    w.have.iter_mut().for_each(|v| *v = false);
                }
            }
            log_op(res, o, MsOp::Stop { t: stop }, &w.y);
            if self.at_stop(w, stop, ctx.changes, &mut ctx.next_change, ctx.ev_time, ctx.fired) {
                q = 1;
                since_change = 0;
                have_prev = false;
                for row in z.iter_mut().skip(2) {
                    for v in row.iter_mut() {
                        *v = [0.0; W];
                    }
                }
                init(self, w, &mut z, h);
                log_op(res, o, MsOp::NordsieckRestart { t: stop, h }, &w.y);
            }
            while ctx.next_out < ctx.times.len() && ctx.times[ctx.next_out] <= stop {
                res.values.push(ctx.selections.iter().map(|&reg| w.r[reg as usize]).collect());
                log_op(res, o, MsOp::At { t: stop }, &w.y);
                ctx.next_out += 1;
            }
        }
        Ok(())
    }
}
