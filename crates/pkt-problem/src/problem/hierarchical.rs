//! Hierarchical optimisation (SOLVER_GAPS G-07, opt-in): scaling, offset and noise parameters solved in closed form
//! inside each evaluation, so that an optimizer sees only the other parameters.
//!
//! # Where the closed forms are exact
//!
//! For outer parameters `x` held, let `f(θ) = ½ Σ r²` be the cost (module docs of [`super`]) as a function of the
//! inner parameters `θ`. Then `min_{x,θ} f = min_x min_θ f`, and the profiled problem has the joint problem's
//! optima exactly when `argmin_θ f` is computed exactly. [`Problem::hierarchy`] accepts an inner parameter only where
//! that holds, and refuses the rest with the reason:
//!
//! - every inner parameter is estimated, has no prior (independent or correlated: a prior row would add a term the
//!   closed forms below do not contain) and its id occurs in the model only in the positions below (counted over the
//!   whole model document, so a use anywhere else, an initial assignment, a rate, an event, another observable, is
//!   seen and refused);
//! - **offset** `b`: an observable's math is `["+", ..., b, ...]` (`b` one argument of the top sum), its
//!   transformation `lin`, the parameter on the `lin` scale. **Scaling** `s`: the math (after an offset is taken out)
//!   is `["*", ..., s, ...]`. Under `lin` the residuals `(y - s g - b) / σ` are affine in `(s, b)`; under `log` /
//!   `log10` (no offset allowed) `T(y) - T(s) - T(g)` is affine in `u = T(s)` (needs `s > 0`: a log-scaled parameter
//!   or a positive lower bound; every observable of one `s` the same transformation). With `g` and the weights `1/σ²`
//!   independent of `θ`, `f` is a convex quadratic in the linear parameters of a component (the parameters joined by
//!   sharing observables). Components of at most two parameters are solved exactly with their bounds: the
//!   unconstrained minimiser when it is inside, else the best of the four edges' clamped one-dimensional minimisers
//!   (the minimum of a convex quadratic over a rectangle is interior or on an edge). Larger components are refused;
//! - **noise** `σ`: an observable's noise is exactly `σ`, its distribution normal. Its measurements have scale rows,
//!   so `f(σ) = A / (2σ²) + n ln σ + const` with `A = Σ (T(y) - T(h))²` over them, unimodal in `σ > 0`: the minimiser
//!   `σ² = A / n` clamped to the bounds is exact. The parameter must be positive (log-scaled, or a positive lower
//!   bound). Exact while no scale row is clipped at zero (`σ` above about `e^-50`): a clipped row is an error. A
//!   linear component whose rows have an inner noise must have one inner noise on all of its rows: its weights are
//!   then equal, its minimiser does not depend on `σ`, and `σ` follows from it.
//!
//! An evaluation ([`Problem::evaluate_profiled`]) simulates once with the inner parameters at the reference
//! `s = 1`, `b = 0`, `σ = 1` (observables and noise are outputs only: the states do not depend on them), reads
//! `g` and the other noise from the outputs, solves for `θ`, and scores the outputs with `θ` put in. The result is the
//! evaluation at the full x that [`Problem::evaluate`] gives up to the rounding of `s g + b`.
//!
//! A scaling under an offset is read only when the offset is inner too (`g` is then the rest of the sum); with an
//! outer offset it is refused.

use super::{Problem, Scale};
use pkt_model::error::CoreError;
use pkt_model::expr::{Expr, Op};
use pkt_sim::solver::SimOptions;

/// What an inner parameter is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InnerKind {
    /// a factor of the observable
    Scaling,
    /// a summand of the observable
    Offset,
    /// the observable's noise
    Sigma,
}

/// One inner parameter of a [`Hierarchy`].
#[derive(Debug, Clone)]
pub struct Inner {
    /// index into [`Problem::params`]
    pub param: usize,
    /// its column in x
    pub col: usize,
    /// what it is
    pub kind: InnerKind,
    /// the observables it is in
    pub observables: Vec<usize>,
}

/// The inner parameters of a problem, checked ([`Problem::hierarchy`]).
#[derive(Debug, Clone)]
pub struct Hierarchy {
    /// the inner parameters, in the order named
    pub inner: Vec<Inner>,
    /// per observable: (scaling, offset, sigma) as indices into `inner`
    by_obs: Vec<(Option<usize>, Option<usize>, Option<usize>)>,
    /// components of the linear parameters (indices into `inner`, one or two each)
    components: Vec<Vec<usize>>,
}

impl Hierarchy {
    /// The columns of x the inner parameters take (the outer optimizer holds them).
    pub fn columns(&self) -> Vec<usize> {
        self.inner.iter().map(|q| q.col).collect()
    }
}

fn json_count(v: &serde_json::Value, id: &str) -> usize {
    match v {
        serde_json::Value::String(s) => usize::from(s == id),
        serde_json::Value::Array(a) => a.iter().map(|x| json_count(x, id)).sum(),
        serde_json::Value::Object(o) => o.values().map(|x| json_count(x, id)).sum(),
        _ => 0,
    }
}

impl Problem {
    /// The inner parameters `ids` checked against the conditions of [`hierarchical`](self) under which their
    /// closed forms are exact.
    ///
    /// # Errors
    ///
    /// [`CoreError::Input`] naming the parameter and the condition it fails.
    pub fn hierarchy(&self, ids: &[&str]) -> Result<Hierarchy, CoreError> {
        let bad = |id: &str, why: &str| CoreError::Input(format!("inner parameter {id}: {why}"));
        let doc = serde_json::to_value(&self.model).map_err(|e| CoreError::Invalid(format!("{e}")))?;
        let nobs = self.model.observables.len();
        let named = |e: &Expr| -> Option<usize> {
            match e {
                Expr::Sym(s) => ids.iter().position(|&i| i == s),
                _ => None,
            }
        };
        // per observable, the named (scaling, offset, noise), as positions in `ids`
        let mut found = vec![(None::<usize>, None::<usize>, None::<usize>); nobs];
        for (i, o) in self.model.observables.iter().enumerate() {
            found[i].2 = o.noise.as_ref().and_then(named);
            let mut rest = &o.math;
            if let Expr::Op(Op::Add, args) = &o.math {
                let hits: Vec<usize> = args.iter().filter_map(named).collect();
                if hits.len() > 1 {
                    return Err(bad(ids[hits[0]], "more than one named offset in one observable"));
                }
                if let Some(&b) = hits.first() {
                    found[i].1 = Some(b);
                    let others: Vec<&Expr> = args.iter().filter(|e| named(e) != Some(b)).collect();
                    // a scaling under an offset only when the rest of the sum is one product
                    rest = if others.len() == 1 { others[0] } else { &Expr::Num(0.0) };
                }
            }
            if let Expr::Op(Op::Mul, args) = rest {
                let hits: Vec<usize> = args.iter().filter_map(named).collect();
                if hits.len() > 1 {
                    return Err(bad(ids[hits[0]], "more than one named scaling in one observable"));
                }
                found[i].0 = hits.first().copied();
            }
        }
        let mut inner = Vec::<Inner>::new();
        let mut by_obs = vec![(None, None, None); nobs];
        for (k, &id) in ids.iter().enumerate() {
            let pi = self.params.iter().position(|q| q.id == id).ok_or_else(|| bad(id, "not in the parameter table"))?;
            if ids[..k].contains(&id) {
                return Err(bad(id, "named twice"));
            }
            let q = &self.params[pi];
            let col = self.col[pi].ok_or_else(|| bad(id, "not estimated"))?;
            if q.prior.is_some() || self.correlated.as_ref().is_some_and(|c| c.members.contains(&pi)) {
                return Err(bad(id, "has a prior"));
            }
            let positive = q.scale != Scale::Lin || q.lower > 0.0;
            let mut kinds = vec![];
            let mut obs = vec![];
            for (i, f) in found.iter().enumerate() {
                for (slot, kind) in [(f.0, InnerKind::Scaling), (f.1, InnerKind::Offset), (f.2, InnerKind::Sigma)] {
                    if slot == Some(k) {
                        kinds.push(kind);
                        obs.push(i);
                    }
                }
            }
            let Some(&kind) = kinds.first() else { return Err(bad(id, "is no scaling, offset or noise of an observable")) };
            if kinds.iter().any(|&x| x != kind) {
                return Err(bad(id, "is more than one kind (scaling, offset, noise)"));
            }
            // its constant's id once, and the uses found: any other occurrence is a use the closed form ignores
            if json_count(&doc, id) != 1 + obs.len() {
                return Err(bad(id, "occurs in the model outside its observables' scaling, offset or noise"));
            }
            let trs: Vec<Scale> = obs.iter().map(|&i| self.transform[i]).collect();
            match kind {
                InnerKind::Sigma if !positive => return Err(bad(id, "a noise needs a log scale or a positive lower bound")),
                InnerKind::Offset if trs.iter().any(|&t| t != Scale::Lin) || q.scale != Scale::Lin => {
                    return Err(bad(id, "an offset needs lin observables and the lin parameter scale"));
                }
                InnerKind::Scaling if trs.iter().any(|&t| t != trs[0]) => {
                    return Err(bad(id, "a scaling of observables with different transformations"));
                }
                InnerKind::Scaling if trs[0] != Scale::Lin && (!positive || obs.iter().any(|&i| found[i].1.is_some())) => {
                    return Err(bad(id, "a scaling of a log observable needs a positive parameter and no offset"));
                }
                _ => {}
            }
            for &i in &obs {
                match kind {
                    InnerKind::Scaling => by_obs[i].0 = Some(k),
                    InnerKind::Offset => by_obs[i].1 = Some(k),
                    InnerKind::Sigma => by_obs[i].2 = Some(k),
                }
            }
            inner.push(Inner { param: pi, col, kind, observables: obs });
        }
        // components of the linear parameters (joined through shared observables)
        let lin: Vec<usize> = (0..inner.len()).filter(|&k| inner[k].kind != InnerKind::Sigma).collect();
        let mut comp_of: Vec<Option<usize>> = vec![None; inner.len()];
        let mut components: Vec<Vec<usize>> = vec![];
        for &k in &lin {
            if comp_of[k].is_some() {
                continue;
            }
            let mut c = vec![k];
            let mut at = 0;
            while at < c.len() {
                let a = c[at];
                for &i in &inner[a].observables {
                    for other in [by_obs[i].0, by_obs[i].1].into_iter().flatten() {
                        if !c.contains(&other) {
                            c.push(other);
                        }
                    }
                }
                at += 1;
            }
            let n = components.len();
            for &m in &c {
                comp_of[m] = Some(n);
            }
            components.push(c);
        }
        for c in &components {
            let names = || c.iter().map(|&k| self.params[inner[k].param].id.clone()).collect::<Vec<_>>().join(", ");
            if c.len() > 2 {
                return Err(CoreError::Input(format!("inner parameters {}: a linear component of more than two", names())));
            }
            // one inner noise on all of its rows, or none on any
            let sig: Vec<Option<usize>> =
                c.iter().flat_map(|&k| inner[k].observables.iter().map(|&i| by_obs[i].2)).collect();
            if sig.iter().any(|s| *s != sig[0]) {
                return Err(CoreError::Input(format!(
                    "inner parameters {}: their observables do not share one inner noise (or none)",
                    names()
                )));
            }
            if c.len() == 2 && c.iter().any(|&k| self.transform[inner[k].observables[0]] != Scale::Lin) {
                return Err(CoreError::Input(format!("inner parameters {}: two linear parameters of a log observable", names())));
            }
        }
        Ok(Hierarchy { inner, by_obs, components })
    }

    /// The evaluation at x with the inner parameters of `h` at their closed-form optimum (the values x holds in
    /// their columns are not read), and that x.
    ///
    /// # Errors
    ///
    /// The simulation's, and [`CoreError::Input`] when a noise's optimum clips a scale row (module docs).
    pub fn evaluate_profiled(&self, h: &Hierarchy, x: &[f64], o: &SimOptions) -> Result<(super::Eval, Vec<f64>), CoreError> {
        let nobs = self.transform.len();
        let mut xr = x.to_vec();
        for q in &h.inner {
            let p = &self.params[q.param];
            let lin = match q.kind {
                InnerKind::Offset => 0.0,
                _ => 1.0,
            };
            xr[q.col] = match p.scale {
                Scale::Lin => lin,
                Scale::Log => 0.0,
                Scale::Log10 => 0.0,
            };
        }
        let mut outs = self.outputs(&xr, o)?;
        let lin_bounds = |k: usize| {
            let p = &self.params[h.inner[k].param];
            (p.scale.unscale(p.lower), p.scale.unscale(p.upper))
        };
        let mut val = vec![f64::NAN; h.inner.len()];
        // the linear components
        for c in &h.components {
            // rows: (weight, target z, coefficient per member)
            let mut rows: Vec<(f64, f64, [f64; 2])> = vec![];
            let log_tr = self.transform[h.inner[c[0]].observables[0]];
            for m in &self.meas {
                let (sc, of, _) = h.by_obs[m.obs];
                let mut coef = [0.0; 2];
                let mut used = false;
                for (slot, &k) in c.iter().enumerate() {
                    if sc == Some(k) || of == Some(k) {
                        used = true;
                        let g = outs[m.exp][m.time][m.obs];
                        coef[slot] = if of == Some(k) { 1.0 } else { g };
                    }
                }
                if !used {
                    continue;
                }
                let sigma = outs[m.exp][m.time][nobs + m.obs];
                let w = 1.0 / (sigma * sigma);
                let g = outs[m.exp][m.time][m.obs];
                if log_tr != Scale::Lin {
                    // T(y) - T(g) = u, the coefficient 1
                    rows.push((w, log_tr.apply(m.y) - log_tr.apply(g), [1.0, 0.0]));
                } else {
                    // y = coef · θ (the scaled g of an observable whose scaling is in another component: none,
                    // components join every linear parameter of an observable)
                    rows.push((w, m.y, coef));
                }
            }
            if log_tr != Scale::Lin {
                let k = c[0];
                let (lo, hi) = lin_bounds(k);
                let (sw, swz) = rows.iter().fold((0.0, 0.0), |(a, b), r| (a + r.0, b + r.0 * r.1));
                let u = if sw > 0.0 { swz / sw } else { 0.0 };
                let (ulo, uhi) = (log_tr.apply(lo), log_tr.apply(hi));
                val[k] = log_tr.unscale(u.clamp(ulo, uhi));
                continue;
            }
            let bounds: Vec<(f64, f64)> = c.iter().map(|&k| lin_bounds(k)).collect();
            let defaults: Vec<f64> = c.iter().map(|&k| if h.inner[k].kind == InnerKind::Offset { 0.0 } else { 1.0 }).collect();
            let theta = bounded_lls(&rows, &bounds, &defaults);
            for (slot, &k) in c.iter().enumerate() {
                val[k] = theta[slot];
            }
        }
        // put the linear parameters into the observables
        for e in outs.iter_mut() {
            for row in e.iter_mut() {
                for (i, &(sc, of, _)) in h.by_obs.iter().enumerate() {
                    if let Some(k) = sc {
                        row[i] *= val[k];
                    }
                    if let Some(k) = of {
                        row[i] += val[k];
                    }
                }
            }
        }
        // the noises
        let ln2pi = libm::log(2.0 * std::f64::consts::PI);
        for (k, q) in h.inner.iter().enumerate().filter(|(_, q)| q.kind == InnerKind::Sigma) {
            let (mut a, mut n) = (0.0, 0usize);
            for m in self.meas.iter().filter(|m| h.by_obs[m.obs].2 == Some(k)) {
                let tr = self.transform[m.obs];
                let d = tr.apply(m.y) - tr.apply(outs[m.exp][m.time][m.obs]);
                a += d * d;
                n += 1;
            }
            let (lo, hi) = lin_bounds(k);
            let s = if n > 0 { (a / n as f64).sqrt() } else { 1.0 };
            let s = s.clamp(lo, hi);
            for m in self.meas.iter().filter(|m| h.by_obs[m.obs].2 == Some(k)) {
                let tr = self.transform[m.obs];
                let t = libm::log(s) + 0.5 * ln2pi + super::transformation_term(tr, m.y);
                if !(2.0 * t + super::scale_row_offset(tr, m.y) > 0.0) {
                    let id = &self.params[q.param].id;
                    return Err(CoreError::Input(format!("inner noise {id}: its optimum {s:e} clips a scale row")));
                }
            }
            val[k] = s;
        }
        for e in outs.iter_mut() {
            for row in e.iter_mut() {
                for (i, &(_, _, sg)) in h.by_obs.iter().enumerate() {
                    if let Some(k) = sg {
                        row[nobs + i] = val[k];
                    }
                }
            }
        }
        let mut xs = x.to_vec();
        for (k, q) in h.inner.iter().enumerate() {
            let p = &self.params[q.param];
            xs[q.col] = match p.scale {
                Scale::Lin => val[k],
                Scale::Log => libm::log(val[k]),
                Scale::Log10 => libm::log10(val[k]),
            }
            .clamp(p.lower, p.upper);
        }
        Ok((self.terms(&outs, &xs), xs))
    }
}

/// `argmin Σ w (z - a·θ)²` over the box (one or two parameters), exact: the unconstrained minimiser when it is inside,
/// else the best clamped minimiser on the edges. `defaults`: the value of a parameter the rows do not determine.
pub(crate) fn bounded_lls(rows: &[(f64, f64, [f64; 2])], bounds: &[(f64, f64)], defaults: &[f64]) -> Vec<f64> {
    let f = |t: &[f64; 2]| -> f64 { rows.iter().map(|r| r.0 * (r.1 - r.2[0] * t[0] - r.2[1] * t[1]).powi(2)).sum() };
    // the 1-D minimiser of coordinate j with the other at `t`
    let along = |j: usize, t: [f64; 2]| -> [f64; 2] {
        let o = 1 - j;
        let (mut aa, mut az) = (0.0, 0.0);
        for r in rows {
            let z = r.1 - if bounds.len() > 1 { r.2[o] * t[o] } else { 0.0 };
            aa += r.0 * r.2[j] * r.2[j];
            az += r.0 * r.2[j] * z;
        }
        let mut t = t;
        t[j] = if aa > 0.0 { az / aa } else { defaults[j] }.clamp(bounds[j].0, bounds[j].1);
        t
    };
    if bounds.len() == 1 {
        return vec![along(0, [defaults[0], 0.0])[0]];
    }
    let (mut a00, mut a01, mut a11, mut b0, mut b1) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for r in rows {
        a00 += r.0 * r.2[0] * r.2[0];
        a01 += r.0 * r.2[0] * r.2[1];
        a11 += r.0 * r.2[1] * r.2[1];
        b0 += r.0 * r.2[0] * r.1;
        b1 += r.0 * r.2[1] * r.1;
    }
    let det = a00 * a11 - a01 * a01;
    let inside = |t: &[f64; 2]| (0..2).all(|j| t[j] >= bounds[j].0 && t[j] <= bounds[j].1);
    if det > 1e-14 * (a00 * a11).max(f64::MIN_POSITIVE) {
        let t = [(b0 * a11 - b1 * a01) / det, (a00 * b1 - a01 * b0) / det];
        if inside(&t) {
            return t.to_vec();
        }
    }
    let mut best: Option<([f64; 2], f64)> = None;
    for j in 0..2 {
        for side in [bounds[1 - j].0, bounds[1 - j].1] {
            let mut t = [0.0; 2];
            t[1 - j] = side;
            let t = along(j, t);
            let v = f(&t);
            if best.is_none_or(|b| v < b.1) {
                best = Some((t, v));
            }
        }
    }
    best.expect("four edges").0.to_vec()
}

#[cfg(test)]
mod tests {
    use super::bounded_lls;

    /// The bounded solve against a fine grid of the box.
    #[test]
    fn bounded_lls_is_the_minimum_over_the_box() {
        let rows: Vec<(f64, f64, [f64; 2])> =
            (0..8).map(|i| (1.0 + 0.1 * i as f64, 2.0 + 0.3 * i as f64 - 0.05 * (i * i) as f64, [0.5 + 0.2 * i as f64, 1.0])).collect();
        let f = |t: &[f64]| -> f64 { rows.iter().map(|r| r.0 * (r.1 - r.2[0] * t[0] - r.2[1] * t[1]).powi(2)).sum() };
        for b in [[(-10.0, 10.0), (-10.0, 10.0)], [(0.0, 0.5), (-10.0, 10.0)], [(1.5, 3.0), (2.0, 2.5)], [(-1.0, 0.0), (0.0, 0.1)]] {
            let t = bounded_lls(&rows, &b, &[1.0, 0.0]);
            let mut g = f64::INFINITY;
            for i in 0..=400 {
                for j in 0..=400 {
                    let p = [b[0].0 + (b[0].1 - b[0].0) * i as f64 / 400.0, b[1].0 + (b[1].1 - b[1].0) * j as f64 / 400.0];
                    g = g.min(f(&p));
                }
            }
            assert!(f(&t) <= g + 1e-12, "{b:?}: {} vs grid {g}", f(&t));
        }
    }
}
