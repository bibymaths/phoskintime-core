//! `phoskintime-core-problem/1`: a model, its parameter table and its measurements (from PEtab v1, see
//! `python/phoskintime_core/petab_import.py`), and the objective on them.
//!
//! Residuals: `(T(y) - T(h)) / sigma` per measurement (`T` the observable transformation: lin, ln, log10; `h` the
//! observable, `sigma` its noise, fixed: the importer refuses noise that varies with θ) and `(v - mu) / sd` per
//! normal objective prior (`v` the parameter on the linear scale for `normal`, on its parameter scale for
//! `parameterScaleNormal`). `cost = ½ Σ r²`; `nll` = the PEtab negative log-likelihood (posterior with priors):
//! cost plus `Σ ln(sigma √(2π))`, the transformation's `Σ ln y` (`ln(y ln 10)`), `Σ ln(sd √(2π))` of the normal
//! priors and `Σ ln(b - a)` of the uniform ones.
//!
//! The estimated parameters `x` are on their parameter scale (lin, log = ln, log10), as the optimizer sees them.
//! Observables and noise compile as assignments of the model (`__obs<i>`, `__noise<i>`), so their derivatives come
//! from the same tapes as the states'.

use pkt_model::error::CoreError;
use pkt_model::model::{Assign, Model};
use pkt_sim::solver::{Compiled, SimOptions};
use serde::Deserialize;

pub const FORMAT: &str = "phoskintime-core-problem/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    Lin,
    Log,
    Log10,
}

impl Scale {
    fn parse(s: &str) -> Result<Scale, CoreError> {
        Ok(match s {
            "lin" => Scale::Lin,
            "log" => Scale::Log,
            "log10" => Scale::Log10,
            _ => return Err(CoreError::unsupported("parameter scale / transformation", s)),
        })
    }
    /// linear value of a scaled value
    pub fn unscale(self, x: f64) -> f64 {
        match self {
            Scale::Lin => x,
            Scale::Log => x.exp(),
            Scale::Log10 => 10f64.powf(x),
        }
    }
    /// d(linear value) / d(scaled value)
    pub fn dunscale(self, x: f64) -> f64 {
        match self {
            Scale::Lin => 1.0,
            Scale::Log => x.exp(),
            Scale::Log10 => 10f64.powf(x) * std::f64::consts::LN_10,
        }
    }
    /// the transformation of a value (observables)
    pub fn apply(self, v: f64) -> f64 {
        match self {
            Scale::Lin => v,
            Scale::Log => v.ln(),
            Scale::Log10 => v.log10(),
        }
    }
    pub fn dapply(self, v: f64) -> f64 {
        match self {
            Scale::Lin => 1.0,
            Scale::Log => 1.0 / v,
            Scale::Log10 => 1.0 / (v * std::f64::consts::LN_10),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct PriorJson {
    #[serde(rename = "type")]
    kind: String,
    parameters: Vec<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ParamJson {
    id: String,
    scale: String,
    lower: f64,
    upper: f64,
    nominal: f64,
    estimate: bool,
    prior: Option<PriorJson>,
    #[allow(dead_code)]
    init_prior: Option<PriorJson>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasJson {
    observable: String,
    time: f64,
    value: f64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProblemJson {
    format: String,
    #[allow(dead_code)]
    source: serde_json::Value,
    model: Model,
    parameters: Vec<ParamJson>,
    measurements: Vec<MeasJson>,
    t0: f64,
    #[serde(default)]
    reference: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prior {
    /// normal on the linear value (`on_scale` false) or on the scaled value
    Normal { mu: f64, sd: f64, on_scale: bool },
    /// uniform on [a, b] (constant inside; the optimizer's bounds keep x inside)
    Uniform { a: f64, b: f64 },
}

#[derive(Debug, Clone)]
pub struct Param {
    pub id: String,
    pub scale: Scale,
    /// bounds on the parameter scale (PEtab: lowerBound/upperBound are linear values)
    pub lower: f64,
    pub upper: f64,
    /// nominal on the parameter scale
    pub nominal: f64,
    pub estimate: bool,
    pub prior: Option<Prior>,
    /// index of the constant in the compiled model
    pub constant: usize,
}

#[derive(Debug, Clone, Copy)]
struct Meas {
    obs: usize,
    time: usize,
    y: f64,
}

pub struct Problem {
    pub compiled: Compiled,
    pub params: Vec<Param>,
    /// indices into `params` of the estimated parameters (the order of x)
    pub est: Vec<usize>,
    pub times: Vec<f64>,
    pub t0: f64,
    /// observable registers, then noise registers
    sel: Vec<u32>,
    transform: Vec<Scale>,
    obs_ids: Vec<String>,
    meas: Vec<Meas>,
    base: Vec<f64>,
    pub reference: Option<serde_json::Value>,
}

/// Residuals and the objective terms of one parameter vector.
#[derive(Debug, Clone)]
pub struct Eval {
    pub residuals: Vec<f64>,
    /// ½ Σ r² over the measurements
    pub data_cost: f64,
    /// ½ Σ r² over the priors
    pub prior_cost: f64,
    /// PEtab negative log-likelihood / posterior
    pub nll: f64,
    /// ½ Σ r² per observable (in `Problem::observable_ids` order)
    pub data_by_obs: Vec<f64>,
}

impl Eval {
    pub fn cost(&self) -> f64 {
        self.data_cost + self.prior_cost
    }
}

impl Problem {
    pub fn from_json(text: &str) -> Result<Problem, CoreError> {
        let p: ProblemJson = serde_json::from_str(text).map_err(|e| CoreError::Invalid(format!("problem JSON: {e}")))?;
        if p.format != FORMAT {
            return Err(CoreError::Invalid(format!("problem format '{}', expected '{FORMAT}'", p.format)));
        }
        let mut m = p.model.clone();
        let nobs = m.observables.len();
        let mut transform = Vec::with_capacity(nobs);
        for (i, o) in p.model.observables.iter().enumerate() {
            if o.distribution.as_deref().unwrap_or("normal") != "normal" {
                return Err(CoreError::unsupported("noise distribution", o.distribution.as_deref().unwrap_or("")));
            }
            transform.push(Scale::parse(o.transformation.as_deref().unwrap_or("lin"))?);
            m.assignments.push(Assign { target: format!("__obs{i}"), math: o.math.clone() });
            let noise = o.noise.clone().ok_or_else(|| CoreError::Invalid(format!("observable {} without noise", o.id)))?;
            m.assignments.push(Assign { target: format!("__noise{i}"), math: noise });
        }
        m.observables.clear();
        let compiled = Compiled::new(&m)?;
        let mut params = Vec::with_capacity(p.parameters.len());
        for q in &p.parameters {
            let scale = Scale::parse(&q.scale)?;
            let sc = |v: f64| match scale {
                Scale::Lin => v,
                Scale::Log => v.ln(),
                Scale::Log10 => v.log10(),
            };
            let constant = compiled
                .const_ids
                .iter()
                .position(|c| c == &q.id)
                .ok_or_else(|| CoreError::Invalid(format!("parameter '{}' is not a constant of the model", q.id)))?;
            let prior = match &q.prior {
                None => None,
                Some(pr) => Some(match (pr.kind.as_str(), pr.parameters.as_slice()) {
                    ("normal", [mu, sd]) => Prior::Normal { mu: *mu, sd: *sd, on_scale: false },
                    ("parameterScaleNormal", [mu, sd]) => Prior::Normal { mu: *mu, sd: *sd, on_scale: true },
                    ("uniform", [a, b]) => Prior::Uniform { a: *a, b: *b },
                    ("parameterScaleUniform", [a, b]) => Prior::Uniform { a: *a, b: *b },
                    (k, _) => return Err(CoreError::unsupported("objective prior", k)),
                }),
            };
            if let Some(Prior::Normal { sd, .. }) = prior {
                if !(sd > 0.0) {
                    return Err(CoreError::Invalid(format!("parameter '{}': prior sd must be > 0", q.id)));
                }
            }
            params.push(Param {
                id: q.id.clone(),
                scale,
                lower: sc(q.lower),
                upper: sc(q.upper),
                nominal: sc(q.nominal),
                estimate: q.estimate,
                prior,
                constant,
            });
        }
        let est: Vec<usize> = (0..params.len()).filter(|&i| params[i].estimate).collect();
        let mut times: Vec<f64> = p.measurements.iter().map(|m| m.time).collect();
        times.push(p.t0);
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times.dedup();
        if times.first().is_some_and(|&t| t < p.t0) {
            return Err(CoreError::Input("a measurement before t0".into()));
        }
        let obs_index: std::collections::HashMap<&str, usize> =
            p.model.observables.iter().enumerate().map(|(i, o)| (o.id.as_str(), i)).collect();
        let mut meas = Vec::with_capacity(p.measurements.len());
        for x in &p.measurements {
            let obs = *obs_index
                .get(x.observable.as_str())
                .ok_or_else(|| CoreError::Invalid(format!("measurement of unknown observable '{}'", x.observable)))?;
            let time = times.binary_search_by(|t| t.partial_cmp(&x.time).unwrap()).unwrap();
            meas.push(Meas { obs, time, y: x.value });
        }
        let mut sel = vec![];
        for i in 0..nobs {
            sel.push(compiled.reg_of(&format!("__obs{i}")).unwrap());
        }
        for i in 0..nobs {
            sel.push(compiled.reg_of(&format!("__noise{i}")).unwrap());
        }
        let mut base = compiled.const_default.clone();
        for q in &params {
            base[q.constant] = q.scale.unscale(q.nominal);
        }
        let obs_ids = p.model.observables.iter().map(|o| o.id.clone()).collect();
        Ok(Problem { compiled, params, est, times, t0: p.t0, sel, transform, obs_ids, meas, base, reference: p.reference })
    }

    pub fn observable_ids(&self) -> &[String] {
        &self.obs_ids
    }

    pub fn n_x(&self) -> usize {
        self.est.len()
    }

    pub fn n_measurements(&self) -> usize {
        self.meas.len()
    }

    pub fn n_residuals(&self) -> usize {
        self.meas.len() + self.est.iter().filter(|&&i| matches!(self.params[i].prior, Some(Prior::Normal { .. }))).count()
            + self.params.iter().filter(|p| !p.estimate && matches!(p.prior, Some(Prior::Normal { .. }))).count()
    }

    /// x at the nominal values (scaled)
    pub fn x_nominal(&self) -> Vec<f64> {
        self.est.iter().map(|&i| self.params[i].nominal).collect()
    }

    pub fn bounds(&self) -> (Vec<f64>, Vec<f64>) {
        (self.est.iter().map(|&i| self.params[i].lower).collect(), self.est.iter().map(|&i| self.params[i].upper).collect())
    }

    /// The model's constants at x (estimated parameters scaled; the others at their nominal values).
    pub fn constants(&self, x: &[f64]) -> Vec<f64> {
        let mut c = self.base.clone();
        for (k, &i) in self.est.iter().enumerate() {
            let p = &self.params[i];
            c[p.constant] = p.scale.unscale(x[k]);
        }
        c
    }

    /// value of parameter `i` on its scale at x
    fn scaled(&self, i: usize, x: &[f64]) -> f64 {
        match self.est.iter().position(|&e| e == i) {
            Some(k) => x[k],
            None => self.params[i].nominal,
        }
    }

    /// Residuals and terms from the observables and noise at the measurement times (`out[t][j]`, observables then
    /// noise) and x.
    fn terms(&self, out: &[Vec<f64>], x: &[f64]) -> Eval {
        let nobs = self.transform.len();
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let mut r = Vec::with_capacity(self.n_residuals());
        let (mut data, mut prior, mut nll) = (0.0, 0.0, 0.0);
        let mut by_obs = vec![0.0; nobs];
        for m in &self.meas {
            let h = out[m.time][m.obs];
            let sigma = out[m.time][nobs + m.obs];
            let tr = self.transform[m.obs];
            let ri = (tr.apply(m.y) - tr.apply(h)) / sigma;
            r.push(ri);
            data += 0.5 * ri * ri;
            by_obs[m.obs] += 0.5 * ri * ri;
            nll += 0.5 * ri * ri + sigma.ln() + 0.5 * ln2pi;
            nll += match tr {
                Scale::Lin => 0.0,
                Scale::Log => m.y.ln(),
                Scale::Log10 => (m.y * std::f64::consts::LN_10).ln(),
            };
        }
        for i in self.prior_order() {
            let p = &self.params[i];
            let v = self.scaled(i, x);
            match p.prior {
                Some(Prior::Normal { mu, sd, on_scale }) => {
                    let val = if on_scale { v } else { p.scale.unscale(v) };
                    let ri = (val - mu) / sd;
                    r.push(ri);
                    prior += 0.5 * ri * ri;
                    nll += 0.5 * ri * ri + sd.ln() + 0.5 * ln2pi;
                }
                Some(Prior::Uniform { a, b }) => nll += (b - a).ln(),
                None => {}
            }
        }
        Eval { residuals: r, data_cost: data, prior_cost: prior, nll, data_by_obs: by_obs }
    }

    /// parameters with a prior, in table order (estimated and fixed ones: a fixed one's prior is a constant term)
    fn prior_order(&self) -> Vec<usize> {
        (0..self.params.len()).filter(|&i| self.params[i].prior.is_some()).collect()
    }

    /// Residuals and objective terms at x.
    pub fn evaluate(&self, x: &[f64], o: &SimOptions) -> Result<Eval, CoreError> {
        let c: Vec<[f64; 1]> = self.constants(x).iter().map(|&v| [v]).collect();
        let o = SimOptions { t0: self.t0, ..o.clone() };
        let res = self.compiled.simulate::<1>(Some(&c), &self.times, &self.sel, &o)?;
        if let Some(e) = &res.lane_errors[0] {
            return Err(CoreError::SolveFailed { lane: Some(0), reason: e.clone(), time: 0.0 });
        }
        let out: Vec<Vec<f64>> = res.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect();
        Ok(self.terms(&out, x))
    }

    /// The simulation behind `evaluate` (statistics: steps, rejections, Newton iterations, factor time).
    pub fn simulate_x(&self, x: &[f64], o: &SimOptions) -> Result<pkt_sim::solver::SimResult<1>, CoreError> {
        let c: Vec<[f64; 1]> = self.constants(x).iter().map(|&v| [v]).collect();
        let o = SimOptions { t0: self.t0, ..o.clone() };
        self.compiled.simulate::<1>(Some(&c), &self.times, &self.sel, &o)
    }

    /// Residuals at W parameter vectors in one batch (lanes): `xs[k][q]` is x_k of lane q. Failed lanes: None.
    pub fn evaluate_lanes<const W: usize>(&self, xs: &[[f64; W]], o: &SimOptions) -> Result<Vec<Option<Eval>>, CoreError> {
        let mut c: Vec<[f64; W]> = self.base.iter().map(|&v| [v; W]).collect();
        for (k, &i) in self.est.iter().enumerate() {
            let p = &self.params[i];
            for q in 0..W {
                c[p.constant][q] = p.scale.unscale(xs[k][q]);
            }
        }
        let o = SimOptions { t0: self.t0, ..o.clone() };
        let res = self.compiled.simulate::<W>(Some(&c), &self.times, &self.sel, &o)?;
        Ok((0..W)
            .map(|q| {
                if res.lane_errors[q].is_some() {
                    return None;
                }
                let out: Vec<Vec<f64>> = res.values.iter().map(|row| row.iter().map(|v| v[q]).collect()).collect();
                let x: Vec<f64> = xs.iter().map(|v| v[q]).collect();
                Some(self.terms(&out, &x))
            })
            .collect())
    }

    /// Residuals and their Jacobian (row-major, n_residuals x n_x) at x: forward sensitivities with W directions
    /// on the lanes per sweep.
    pub fn jacobian<const W: usize>(&self, x: &[f64], o: &SimOptions) -> Result<(Eval, Vec<f64>), CoreError> {
        let consts = self.constants(x);
        let which: Vec<usize> = self.est.iter().map(|&i| self.params[i].constant).collect();
        let o = SimOptions { t0: self.t0, ..o.clone() };
        let (out, d) = self.compiled.jacobian_lanes::<W>(&consts, &which, &self.times, &self.sel, &o)?;
        let ev = self.terms(&out, x);
        let nobs = self.transform.len();
        let n = self.est.len();
        let mut jac = vec![0.0; ev.residuals.len() * n];
        let dlin: Vec<f64> = self.est.iter().enumerate().map(|(k, &i)| self.params[i].scale.dunscale(x[k])).collect();
        for (row, m) in self.meas.iter().enumerate() {
            let h = out[m.time][m.obs];
            let sigma = out[m.time][nobs + m.obs];
            let tr = self.transform[m.obs];
            let ri = ev.residuals[row];
            for k in 0..n {
                let dh = d[m.time][m.obs][k];
                let ds = d[m.time][nobs + m.obs][k];
                // r = (T(y) - T(h)) / σ: dr = -T'(h) dh / σ - r dσ / σ
                jac[row * n + k] = (-tr.dapply(h) * dh / sigma - ri * ds / sigma) * dlin[k];
            }
        }
        let mut row = self.meas.len();
        for i in self.prior_order() {
            let p = &self.params[i];
            if let Some(Prior::Normal { sd, on_scale, .. }) = p.prior {
                if let Some(k) = self.est.iter().position(|&e| e == i) {
                    jac[row * n + k] = if on_scale { 1.0 / sd } else { p.scale.dunscale(x[k]) / sd };
                }
                row += 1;
            }
        }
        Ok((ev, jac))
    }
}
