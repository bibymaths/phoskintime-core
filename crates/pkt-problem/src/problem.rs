//! `phoskintime-core-problem/1`: a model, its parameter table and its measurements (from PEtab v1, see
//! `python/phoskintime_core/petab_import.py`), and the objective on them.
//!
//! Residuals: `(T(y) - T(h)) / sigma` per measurement (`T` the observable transformation: lin, ln, log10; `h` the
//! observable, `sigma` its noise formula at the measurement) and `(v - mu) / sd` per normal objective prior (`v` the
//! parameter on the linear scale for `normal`, on its parameter scale for `parameterScaleNormal`). `cost = ½ Σ r²`;
//! `nll` = the PEtab negative log-likelihood (posterior with priors): the data and prior rows' `½ Σ r²` plus
//! `Σ ln(sigma √(2π))`, the transformation's `Σ ln y` (`ln(y ln 10)`), `Σ ln(sd √(2π))` of the normal priors and
//! `Σ ln(b - a)` of the uniform ones.
//!
//! Noise that varies with x (its formula reads an estimated parameter, a state, a discrete variable or a constant
//! that an initial assignment or an event sets, directly or through assignments): `Σ ln sigma` is then not a
//! constant, and a least-squares fit of the rows above would minimise something other than `nll`. Each measurement
//! of such an observable has a second row, the scale row `sqrt(max(2 t + c, 0))` with `t = ln sigma + ½ ln 2π` plus
//! the transformation's term above and the offset `c = 100` (`+ max(0, -2 ln y)` under log / log10), so that
//! `½ Σ (scale rows)² = Σ t + ½ Σ c`: the least-squares cost is `nll` plus a constant of the problem (below
//! `sigma ≈ e^-50` the row is 0 and the cost no longer follows `nll`). This is the formulation of sbmlsim 0.84.0
//! (MIT) `sbmlsim/fit/petab_v2/likelihood.py` (`likelihood_residuals`, `likelihood_offsets`, `LIKELIHOOD_OFFSET`),
//! with which PhosKinTime fits such problems (`fit/fit_sbmlsim.py`); reimplemented from its documented behaviour.
//! The scale rows follow the data rows, in measurement order, before the prior rows; a problem without varying
//! noise has none (and the same residuals as before, bit for bit).
//!
//! Correlated priors (`prior_correlation`: pairs `[a, b, ρ]`, PhosKinTime's pooling `fixed_tau` and sbmlsim's
//! `prior_correlation`): the normal priors of the parameters named are one multivariate normal of their scores
//! `z = (v - mu) / sd` with the correlation `R = L L'` (a Gaussian copula of the marginals). Their rows are the
//! whitened scores `w = L⁻¹ z`, after the independent prior rows (sbmlsim's `JointPrior` order), so `½ Σ w² =
//! ½ z' R⁻¹ z`; `nll` adds `Σ ln(sd √(2π)) + ln det L` of the members. Without a correlation the rows are those
//! above. (The correlated rows match sbmlsim 0.84.0 (MIT) `sbmlsim/fit/priors.py` `JointPrior`,
//! `_Correlated.whitened` and `_correlated_term`: reimplemented from their behaviour, not their code;
//! `docs/LICENCES.md`.) This is the problem PhosKinTime exports for pooling `fixed_tau` (mu integrated out); PhosKinTime's own
//! objective keeps mu and the truncation of the members' priors to their bounds, so the two agree only where the
//! bounds are far from the priors (`docs/INTEGRATION.md`). A fixed member is accepted (its score is a constant).
//!
//! Conditions (PEtab's condition table): `conditions` give numeric values of model constants that are not in the
//! parameter table; a measurement names its simulation `condition` and, optionally, its `preequilibration`
//! condition (the run starts at the rest state under that condition's values, see
//! [`pkt_sim::solver::PreEquilibration`], then takes its own condition's). Every distinct pair is one experiment,
//! simulated on its own; the residuals stay in measurement order. Without conditions there is one experiment.
//!
//! The estimated parameters `x` are on their parameter scale (lin, log = ln, log10), as the optimizer sees them.
//! Observables and noise compile as assignments of the model (`__obs<i>`, `__noise<i>`), so their derivatives come
//! from the same tapes as the states'.

use pkt_model::error::CoreError;
use pkt_model::model::{Assign, Model};
use pkt_sim::sens::{Forward1, FORWARD_RECORD_LIMIT};
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};
use serde::Deserialize;

/// The value of `format` in a problem document that this version reads.
pub const FORMAT: &str = "phoskintime-core-problem/1";

/// A scale: of a parameter (PEtab `parameterScale`) or of an observable (`observableTransformation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// Linear: the value itself (`lin`).
    Lin,
    /// Natural logarithm (`log`).
    Log,
    /// Base-10 logarithm (`log10`).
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
    /// d(transformed value) / d(value) at `v`.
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
    #[serde(default)]
    condition: Option<String>,
    #[serde(default)]
    preequilibration: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct CondJson {
    id: String,
    /// model constant -> value
    constants: std::collections::BTreeMap<String, f64>,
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
    /// pairs `[a, b, rho]` of the correlation of the normal scores of normal priors
    #[serde(default)]
    prior_correlation: Vec<(String, String, f64)>,
    #[serde(default)]
    conditions: Vec<CondJson>,
    /// acceptance of a pre-equilibrated rest state (max |dy/dt|), default 1e-10
    #[serde(default)]
    preequilibration_tol: Option<f64>,
}

/// One experiment: its condition's constant values, its pre-equilibration, its output times.
#[derive(Debug, Clone)]
pub struct Experiment {
    /// Id of the simulation condition; None for a problem without conditions.
    pub condition: Option<String>,
    /// Id of the pre-equilibration condition, if any.
    pub preequilibration_condition: Option<String>,
    /// (constant index, value) of the simulation condition
    pub overrides: Vec<(usize, f64)>,
    /// The pre-equilibration as the solver takes it (constants of the rest phase and its tolerance).
    pub preequilibration: Option<PreEquilibration>,
    /// sorted, with t0
    pub times: Vec<f64>,
}

/// The correlated normal priors of a problem: the members (indices into `params`, table order), the rows of the
/// inverse of the lower Cholesky factor of their correlation (one per member, its nonzero entries `(param,
/// weight)` in table order: the correlation is factored per connected set of members, which in table order gives
/// the same L, without fill-in between the sets) and ln det L.
#[derive(Debug, Clone)]
pub struct Correlated {
    /// Indices into [`Problem::params`] of the correlated parameters, ascending.
    pub members: Vec<usize>,
    /// One whitened residual row per member, in member order.
    pub rows: Vec<PriorRow>,
    /// ln det L = Σ ln L_ii
    pub log_det_l: f64,
}

/// One prior residual row: `r = Σ weight · z_i` over its terms, `z_i = (v_i - mu_i) / sd_i` the score of the
/// normal prior of parameter `i` (see [`Problem::prior_score`]).
#[derive(Debug, Clone)]
pub struct PriorRow {
    /// (index into [`Problem::params`], weight) pairs.
    pub terms: Vec<(usize, f64)>,
}

/// Objective prior of a parameter (PEtab `objectivePriorType`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Prior {
    /// normal on the linear value (`on_scale` false) or on the scaled value
    Normal {
        /// Mean.
        mu: f64,
        /// Standard deviation, > 0.
        sd: f64,
        /// False: the prior is on the linear value (PEtab `normal`); true: on the value on its parameter scale
        /// (`parameterScaleNormal`).
        on_scale: bool,
    },
    /// uniform on [a, b] (constant inside; the optimizer's bounds keep x inside)
    Uniform {
        /// Lower end of the interval, as given in the problem.
        a: f64,
        /// Upper end of the interval, as given in the problem.
        b: f64,
    },
}

/// One row of the parameter table.
#[derive(Debug, Clone)]
pub struct Param {
    /// Parameter id; the constant of the model with the same id takes its value.
    pub id: String,
    /// The parameter's scale.
    pub scale: Scale,
    /// bounds on the parameter scale (PEtab: lowerBound/upperBound are linear values)
    pub lower: f64,
    /// Upper bound, on the parameter scale.
    pub upper: f64,
    /// nominal on the parameter scale
    pub nominal: f64,
    /// True: it is a component of x. False: it stays at its nominal value.
    pub estimate: bool,
    /// Objective prior, if any.
    pub prior: Option<Prior>,
    /// index of the constant in the compiled model
    pub constant: usize,
}

#[derive(Debug, Clone, Copy)]
struct Meas {
    obs: usize,
    /// experiment, and the index into its times
    exp: usize,
    time: usize,
    y: f64,
}

/// A loaded estimation problem: compiled model, parameter table, experiments and measurements.
pub struct Problem {
    /// The compiled model, with each observable and its noise added as assignments.
    pub compiled: Compiled,
    /// The parameter table, in document order.
    pub params: Vec<Param>,
    /// indices into `params` of the estimated parameters (the order of x)
    pub est: Vec<usize>,
    /// every output time of every experiment (sorted, with t0)
    pub times: Vec<f64>,
    /// The experiments, one per distinct (condition, pre-equilibration condition) pair of the measurements.
    pub experiments: Vec<Experiment>,
    /// Start time of every experiment.
    pub t0: f64,
    /// observable registers, then noise registers
    sel: Vec<u32>,
    transform: Vec<Scale>,
    obs_ids: Vec<String>,
    meas: Vec<Meas>,
    base: Vec<f64>,
    /// The problem document's `reference`, kept as given: PhosKinTime's objective values when the PEtab importer
    /// found them. It does not enter the objective.
    pub reference: Option<serde_json::Value>,
    /// The correlated block of the normal priors, if the problem has `prior_correlation`.
    pub correlated: Option<Correlated>,
    /// per parameter: its column in x (None when fixed)
    col: Vec<Option<usize>>,
    /// per parameter: a member of the correlated block
    member: Vec<bool>,
    prior_rows: Vec<PriorRow>,
    /// the scale rows: (measurement index, offset c), in measurement order (see the module docs)
    scale_rows: Vec<(usize, f64)>,
}

/// sbmlsim's `LIKELIHOOD_OFFSET`: the offset of a scale row (a scale down to `e^-50` keeps its square positive).
pub const SCALE_ROW_OFFSET: f64 = 100.0;

/// Residuals and the objective terms of one parameter vector.
#[derive(Debug, Clone)]
pub struct Eval {
    /// One per measurement in document order, then the scale rows ([`Problem::n_scale_rows`]), then the prior
    /// rows of [`Problem::prior_rows`].
    pub residuals: Vec<f64>,
    /// ½ Σ r² over the measurements
    pub data_cost: f64,
    /// ½ Σ r² over the priors
    pub prior_cost: f64,
    /// ½ Σ r² over the scale rows (0 without them)
    pub scale_cost: f64,
    /// PEtab negative log-likelihood / posterior
    pub nll: f64,
    /// ½ Σ r² per observable (in `Problem::observable_ids` order)
    pub data_by_obs: Vec<f64>,
    /// The noise `sigma` of each measurement, in document order.
    pub sigma: Vec<f64>,
}

impl Eval {
    /// The least-squares cost `½ Σ r²` over every row, `data_cost + prior_cost + scale_cost`. Without scale rows
    /// the last term is +0, which leaves the sum's bits as they were (the sum of squares is never -0).
    pub fn cost(&self) -> f64 {
        self.data_cost + self.prior_cost + self.scale_cost
    }
}

impl Problem {
    /// Load a problem document: compile the model, put the parameter table on its scales, and group the
    /// measurements into experiments.
    ///
    /// # Errors
    ///
    /// [`CoreError::Invalid`], [`CoreError::Input`] or [`CoreError::Unsupported`] when the document does not match
    /// the format, names something that does not exist or asks for something the core does not implement; errors
    /// of compiling the model are passed on.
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
        if let Some(m) = p.measurements.iter().find(|m| !m.time.is_finite() || !m.value.is_finite()) {
            return Err(CoreError::Input(format!("a measurement of '{}' with a time or value that is not finite", m.observable)));
        }
        let mut times: Vec<f64> = p.measurements.iter().map(|m| m.time).collect();
        times.push(p.t0);
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times.dedup();
        if times.first().is_some_and(|&t| t < p.t0) {
            return Err(CoreError::Input("a measurement before t0".into()));
        }
        let pre_tol = p.preequilibration_tol.unwrap_or(1e-10);
        let (mut experiments, exp_of) = experiments(&p, &compiled, &params, pre_tol)?;
        for (e, ex) in experiments.iter_mut().enumerate() {
            let mut t: Vec<f64> = p.measurements.iter().zip(&exp_of).filter(|(_, &k)| k == e).map(|(m, _)| m.time).collect();
            t.push(p.t0);
            t.sort_by(|a, b| a.partial_cmp(b).unwrap());
            t.dedup();
            ex.times = t;
        }
        let obs_index: std::collections::HashMap<&str, usize> =
            p.model.observables.iter().enumerate().map(|(i, o)| (o.id.as_str(), i)).collect();
        let mut meas = Vec::with_capacity(p.measurements.len());
        for (x, &exp) in p.measurements.iter().zip(&exp_of) {
            let obs = *obs_index
                .get(x.observable.as_str())
                .ok_or_else(|| CoreError::Invalid(format!("measurement of unknown observable '{}'", x.observable)))?;
            let time = experiments[exp].times.binary_search_by(|t| t.partial_cmp(&x.time).unwrap()).unwrap();
            meas.push(Meas { obs, exp, time, y: x.value });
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
        let correlated = correlation(&params, &p.prior_correlation)?;
        let mut col = vec![None; params.len()];
        for (k, &i) in est.iter().enumerate() {
            col[i] = Some(k);
        }
        let mut member = vec![false; params.len()];
        if let Some(c) = &correlated {
            for &i in &c.members {
                member[i] = true;
            }
        }
        let estimated: std::collections::HashSet<&str> = est.iter().map(|&i| params[i].id.as_str()).collect();
        let varies: Vec<bool> = p.model.observables.iter().map(|o| noise_varies(&p.model, o.noise.as_ref(), &estimated)).collect();
        let scale_rows: Vec<(usize, f64)> = meas
            .iter()
            .enumerate()
            .filter(|(_, m)| varies[m.obs])
            .map(|(k, m)| {
                let extra = match transform[m.obs] {
                    Scale::Lin => 0.0,
                    // sbmlsim's offset of a log distribution (log10 is log-normal there): -2 ln y where it is
                    // finite and positive
                    Scale::Log | Scale::Log10 => {
                        let l = m.y.ln();
                        if l.is_finite() { (-2.0 * l).max(0.0) } else { 0.0 }
                    }
                };
                (k, SCALE_ROW_OFFSET + extra)
            })
            .collect();
        let mut prior_rows: Vec<PriorRow> = (0..params.len())
            .filter(|&i| matches!(params[i].prior, Some(Prior::Normal { .. })) && !member[i])
            .map(|i| PriorRow { terms: vec![(i, 1.0)] })
            .collect();
        if let Some(c) = &correlated {
            prior_rows.extend(c.rows.iter().cloned());
        }
        Ok(Problem {
            compiled, params, est, times, experiments, t0: p.t0, sel, transform, obs_ids, meas, base, reference: p.reference,
            correlated, col, member, prior_rows, scale_rows,
        })
    }

    /// Number of scale rows: one per measurement of an observable whose noise varies with x (module docs).
    pub fn n_scale_rows(&self) -> usize {
        self.scale_rows.len()
    }

    /// The measurements that have a scale row, in row order (indices into the measurements).
    pub fn scale_row_measurements(&self) -> impl Iterator<Item = usize> + '_ {
        self.scale_rows.iter().map(|&(k, _)| k)
    }

    fn is_member(&self, i: usize) -> bool {
        self.member[i]
    }

    /// The prior residual rows after the data rows, in their order: one per independent normal prior (table order,
    /// fixed parameters included), then the correlated block.
    pub fn prior_rows(&self) -> &[PriorRow] {
        &self.prior_rows
    }

    /// The column of parameter `i` in x (None when it is fixed).
    pub fn column_of(&self, i: usize) -> Option<usize> {
        self.col[i]
    }

    /// The score `z = (v - mu) / sd` of parameter `i`'s normal prior at x and its first and second derivatives in
    /// the parameter's scaled value (0 for a fixed parameter). None without a normal prior.
    pub fn prior_score(&self, i: usize, x: &[f64]) -> Option<(f64, f64, f64)> {
        let p = &self.params[i];
        let Some(Prior::Normal { mu, sd, on_scale }) = p.prior else { return None };
        let v = self.scaled(i, x);
        let estimated = self.col[i].is_some();
        if on_scale {
            return Some(((v - mu) / sd, if estimated { 1.0 / sd } else { 0.0 }, 0.0));
        }
        let (d1, d2) = match p.scale {
            Scale::Lin => (1.0, 0.0),
            Scale::Log => (v.exp(), v.exp()),
            Scale::Log10 => (10f64.powf(v) * std::f64::consts::LN_10, 10f64.powf(v) * std::f64::consts::LN_10 * std::f64::consts::LN_10),
        };
        let z = (p.scale.unscale(v) - mu) / sd;
        Some(if estimated { (z, d1 / sd, d2 / sd) } else { (z, 0.0, 0.0) })
    }

    /// Ids of the observables, in model order.
    pub fn observable_ids(&self) -> &[String] {
        &self.obs_ids
    }

    /// Number of estimated parameters, the length of x.
    pub fn n_x(&self) -> usize {
        self.est.len()
    }

    /// Number of measurements.
    pub fn n_measurements(&self) -> usize {
        self.meas.len()
    }

    /// Number of residuals: the measurements, the scale rows and one per normal prior.
    pub fn n_residuals(&self) -> usize {
        self.meas.len() + self.scale_rows.len() + self.params.iter().filter(|p| matches!(p.prior, Some(Prior::Normal { .. }))).count()
    }

    /// x at the nominal values (scaled)
    pub fn x_nominal(&self) -> Vec<f64> {
        self.est.iter().map(|&i| self.params[i].nominal).collect()
    }

    /// Lower and upper bounds of x, on the parameter scales.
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
        match self.col[i] {
            Some(k) => x[k],
            None => self.params[i].nominal,
        }
    }

    /// Residuals and terms from the observables and noise at the measurement times (`out[t][j]`, observables then
    /// noise) and x.
    fn terms(&self, outs: &[Vec<Vec<f64>>], x: &[f64]) -> Eval {
        let nobs = self.transform.len();
        let ln2pi = (2.0 * std::f64::consts::PI).ln();
        let mut r = Vec::with_capacity(self.n_residuals());
        let (mut data, mut prior, mut nll) = (0.0, 0.0, 0.0);
        let mut by_obs = vec![0.0; nobs];
        let mut sigmas = Vec::with_capacity(self.meas.len());
        for m in &self.meas {
            let out = &outs[m.exp];
            let h = out[m.time][m.obs];
            let sigma = out[m.time][nobs + m.obs];
            sigmas.push(sigma);
            let tr = self.transform[m.obs];
            let ri = (tr.apply(m.y) - tr.apply(h)) / sigma;
            r.push(ri);
            data += 0.5 * ri * ri;
            by_obs[m.obs] += 0.5 * ri * ri;
            nll += 0.5 * ri * ri + sigma.ln() + 0.5 * ln2pi;
            nll += transformation_term(tr, m.y);
        }
        let mut scale = 0.0;
        for &(k, c) in &self.scale_rows {
            let s = self.scale_row(k, sigmas[k], c);
            r.push(s);
            scale += 0.5 * s * s;
        }
        for i in self.prior_order() {
            let p = &self.params[i];
            let v = self.scaled(i, x);
            match p.prior {
                Some(Prior::Normal { .. }) if self.is_member(i) => {}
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
        if let Some(c) = &self.correlated {
            // w = L⁻¹ z, the sum over the row's entries in table order from 0 (as sbmlsim's
            // `_Correlated.whitened`, whose other terms are exact zeros)
            let mut z = vec![0.0; self.params.len()];
            for &i in &c.members {
                z[i] = self.prior_score(i, x).unwrap().0;
            }
            for row in &c.rows {
                let mut w = 0.0;
                for &(i, l) in &row.terms {
                    w += l * z[i];
                }
                r.push(w);
                prior += 0.5 * w * w;
                nll += 0.5 * w * w;
            }
            for &i in &c.members {
                if let Some(Prior::Normal { sd, .. }) = self.params[i].prior {
                    nll += sd.ln() + 0.5 * ln2pi;
                }
            }
            nll += c.log_det_l;
        }
        Eval { residuals: r, data_cost: data, prior_cost: prior, scale_cost: scale, nll, data_by_obs: by_obs, sigma: sigmas }
    }

    /// The scale row of measurement `k` at its noise `sigma`, offset `c`: `sqrt(max(2 t + c, 0))`,
    /// `t = ln sigma + ½ ln 2π + ` the transformation's term (module docs).
    fn scale_row(&self, k: usize, sigma: f64, c: f64) -> f64 {
        let m = &self.meas[k];
        let t = sigma.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln() + transformation_term(self.transform[m.obs], m.y);
        let v = 2.0 * t + c;
        // NaN stays NaN (a noise that is not a number must not read as a zero row); below 0: the row is 0
        if v < 0.0 { 0.0 } else { v.sqrt() }
    }

    /// parameters with a prior, in table order (estimated and fixed ones: a fixed one's prior is a constant term)
    fn prior_order(&self) -> Vec<usize> {
        (0..self.params.len()).filter(|&i| self.params[i].prior.is_some()).collect()
    }

    /// The model's constants of experiment `e` at x: `constants(x)` with its condition's values.
    pub fn experiment_constants(&self, e: usize, x: &[f64]) -> Vec<f64> {
        let mut c = self.constants(x);
        for &(i, v) in &self.experiments[e].overrides {
            c[i] = v;
        }
        c
    }

    /// The simulation options of experiment `e`: t0 and its pre-equilibration.
    fn experiment_options(&self, e: usize, o: &SimOptions) -> SimOptions {
        SimOptions { t0: self.t0, preequilibration: self.experiments[e].preequilibration.clone(), ..o.clone() }
    }

    /// Residuals and objective terms at x.
    ///
    /// # Errors
    ///
    /// The errors of [`Compiled::simulate`], unchanged. A failed solve is [`CoreError::SolveFailed`] with the model
    /// time of the failure; its lane is 0 (the one lane of the run) or None where the solver attributes the failure
    /// to no lane. The experiment that failed is not named.
    pub fn evaluate(&self, x: &[f64], o: &SimOptions) -> Result<Eval, CoreError> {
        let mut outs = Vec::with_capacity(self.experiments.len());
        for res in self.simulate_x(x, o)? {
            // a one-lane run returns its failure as Err (above, with its time), so lane_errors is all None here;
            // kept so that a failed run could never be scored
            if let Some(e) = &res.lane_errors[0] {
                return Err(CoreError::SolveFailed { lane: Some(0), reason: e.clone(), time: 0.0 });
            }
            outs.push(res.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect());
        }
        Ok(self.terms(&outs, x))
    }

    /// [`Problem::evaluate`] that also keeps each experiment's forward run recorded, so that
    /// [`Problem::jacobian_from`] at the same x need not run it again. The same residuals, bit for bit. The
    /// records hold at most `FORWARD_RECORD_LIMIT` numbers together (or `o.record_limit` each); an experiment's
    /// record past its share is dropped and its Jacobian runs the forward pass itself.
    pub fn evaluate_recorded(&self, x: &[f64], o: &SimOptions) -> Result<(Eval, Vec<Forward1>), CoreError> {
        if !o.method.has_forward_sensitivities() {
            // no forward sensitivities for this method: nothing to record
            return Ok((self.evaluate(x, o)?, Vec::new()));
        }
        let share = (FORWARD_RECORD_LIMIT / self.experiments.len().max(1)).max(1);
        let o = &SimOptions { record_limit: if o.record_limit > 0 { o.record_limit } else { share }, ..o.clone() };
        // every experiment first, then the lane errors: the errors `evaluate` gives, in its order
        let fwd = (0..self.experiments.len())
            .map(|e| {
                self.compiled.forward_recorded(
                    &self.experiment_constants(e, x),
                    &self.experiments[e].times,
                    &self.sel,
                    &self.experiment_options(e, o),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut outs = Vec::with_capacity(self.experiments.len());
        for f in &fwd {
            let res = f.result();
            // as in `evaluate`: not reached, a failed one-lane run is already an Err
            if let Some(err) = &res.lane_errors[0] {
                return Err(CoreError::SolveFailed { lane: Some(0), reason: err.clone(), time: 0.0 });
            }
            outs.push(res.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect());
        }
        Ok((self.terms(&outs, x), fwd))
    }

    /// The simulations behind `evaluate`, one per experiment (statistics: steps, rejections, Newton iterations,
    /// factor time).
    pub fn simulate_x(&self, x: &[f64], o: &SimOptions) -> Result<Vec<pkt_sim::solver::SimResult<1>>, CoreError> {
        (0..self.experiments.len())
            .map(|e| {
                let c: Vec<[f64; 1]> = self.experiment_constants(e, x).iter().map(|&v| [v]).collect();
                self.compiled.simulate::<1>(Some(&c), &self.experiments[e].times, &self.sel, &self.experiment_options(e, o))
            })
            .collect()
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
        let mut per = Vec::with_capacity(self.experiments.len());
        for (e, ex) in self.experiments.iter().enumerate() {
            let mut ce = c.clone();
            for &(i, v) in &ex.overrides {
                ce[i] = [v; W];
            }
            per.push(self.compiled.simulate::<W>(Some(&ce), &ex.times, &self.sel, &self.experiment_options(e, o))?);
        }
        Ok((0..W)
            .map(|q| {
                if per.iter().any(|res| res.lane_errors[q].is_some()) {
                    return None;
                }
                let outs: Vec<Vec<Vec<f64>>> = per
                    .iter()
                    .map(|res| res.values.iter().map(|row| row.iter().map(|v| v[q]).collect()).collect())
                    .collect();
                let x: Vec<f64> = xs.iter().map(|v| v[q]).collect();
                Some(self.terms(&outs, &x))
            })
            .collect())
    }

    /// The lane width of [`Problem::jacobian_auto_from`]: the one of 8 and 16 that leaves fewer lane slots unused
    /// over its sweeps for the estimated parameters' colours ([`Compiled::direction_colours`]), 16 on a tie.
    /// Every width gives the same bits. Measured (one thread, pinned): 7 colours (k1s10), 5.5 ms per Jacobian at 8
    /// lanes against 7.0 ms at 16; 9 colours (k1), 8 lanes in two sweeps as fast as 16 in one (a tie: 16); 20
    /// colours (tgfb_net_small_tf), 3 sweeps of 8 against 2 of 16: the 20-start fit 16.0 s against 18.2 s (4
    /// lanes, 5 sweeps: 23.9 s, so not offered).
    pub fn jacobian_width(&self) -> usize {
        let which: Vec<usize> = self.est.iter().map(|&i| self.params[i].constant).collect();
        let colours = self.compiled.direction_colours(&which).into_iter().max().map_or(0, |m| m + 1);
        width_for(colours)
    }

    /// [`Problem::jacobian_from`] at the width [`Problem::jacobian_width`] picks.
    pub fn jacobian_auto_from(&self, x: &[f64], o: &SimOptions, fwd: Vec<Forward1>) -> Result<(Eval, Vec<f64>), CoreError> {
        match self.jacobian_width() {
            8 => self.jacobian_from::<8>(x, o, fwd),
            _ => self.jacobian_from::<16>(x, o, fwd),
        }
    }

    /// [`Problem::jacobian`] at the width [`Problem::jacobian_width`] picks.
    pub fn jacobian_auto(&self, x: &[f64], o: &SimOptions) -> Result<(Eval, Vec<f64>), CoreError> {
        self.jacobian_auto_from(x, o, Vec::new())
    }

    /// [`Problem::jacobian_auto`] and the derivatives of the mean and the noise of every measurement that has a
    /// scale row ([`NoiseRows`]): the parts of the Fisher information of a noise that varies with x. The residuals
    /// and the Jacobian are the same bits as [`Problem::jacobian_auto`]'s.
    pub fn jacobian_noise_auto(&self, x: &[f64], o: &SimOptions) -> Result<(Eval, Vec<f64>, NoiseRows), CoreError> {
        let (e, j, n) = match self.jacobian_width() {
            8 => self.jacobian_parts::<8>(x, o, Vec::new(), true)?,
            _ => self.jacobian_parts::<16>(x, o, Vec::new(), true)?,
        };
        Ok((e, j, n.expect("asked for")))
    }

    /// Residuals and their Jacobian (row-major, n_residuals x n_x) at x: forward sensitivities with W directions
    /// on the lanes per sweep.
    pub fn jacobian<const W: usize>(&self, x: &[f64], o: &SimOptions) -> Result<(Eval, Vec<f64>), CoreError> {
        self.jacobian_from::<W>(x, o, Vec::new())
    }

    /// [`Problem::jacobian`] starting from the forward runs [`Problem::evaluate_recorded`] kept (one per experiment,
    /// in order; fewer or none: those experiments run theirs). A record made at another x is not used. The same bits.
    pub fn jacobian_from<const W: usize>(
        &self,
        x: &[f64],
        o: &SimOptions,
        fwd: Vec<Forward1>,
    ) -> Result<(Eval, Vec<f64>), CoreError> {
        self.jacobian_parts::<W>(x, o, fwd, false).map(|(e, j, _)| (e, j))
    }

    /// [`Problem::jacobian_from`], and with `noise` the [`NoiseRows`] of the scale-row measurements as well.
    fn jacobian_parts<const W: usize>(
        &self,
        x: &[f64],
        o: &SimOptions,
        fwd: Vec<Forward1>,
        noise: bool,
    ) -> Result<(Eval, Vec<f64>, Option<NoiseRows>), CoreError> {
        let which: Vec<usize> = self.est.iter().map(|&i| self.params[i].constant).collect();
        let mut outs = Vec::with_capacity(self.experiments.len());
        let mut ds = Vec::with_capacity(self.experiments.len());
        let mut fwd = fwd.into_iter();
        for e in 0..self.experiments.len() {
            let mut fj = self.compiled.jacobian_flat_from::<W>(
                &self.experiment_constants(e, x),
                &which,
                &self.experiments[e].times,
                &self.sel,
                &self.experiment_options(e, o),
                fwd.next(),
            )?;
            // a row of the lane Jacobian per estimated parameter: the residual rows below are built to that width
            assert_eq!(fj.n_k, self.est.len());
            outs.push(std::mem::take(&mut fj.values));
            ds.push(fj);
        }
        let ev = self.terms(&outs, x);
        let nobs = self.transform.len();
        let n = self.est.len();
        // the measurement rows written in order (each in full), then the prior rows zeroed for their terms: no zero
        // fill of the rows written anyway
        let len = ev.residuals.len() * n;
        let mut jac = Vec::with_capacity(len);
        let dlin: Vec<f64> = self.est.iter().enumerate().map(|(k, &i)| self.params[i].scale.dunscale(x[k])).collect();
        for (row, m) in self.meas.iter().enumerate() {
            let (out, d) = (&outs[m.exp], &ds[m.exp]);
            let h = out[m.time][m.obs];
            let sigma = out[m.time][nobs + m.obs];
            let tr = self.transform[m.obs];
            let ri = ev.residuals[row];
            let (dh, ds) = (d.row(m.time, m.obs), d.row(m.time, nobs + m.obs));
            let a = -tr.dapply(h);
            // r = (T(y) - T(h)) / σ: dr = -T'(h) dh / σ - r dσ / σ
            jac.extend(dh.iter().zip(ds).zip(&dlin).map(|((&dh, &ds), &dl)| (a * dh / sigma - ri * ds / sigma) * dl));
        }
        debug_assert_eq!(jac.len(), self.meas.len() * n);
        // the mean and noise rows of the scale-row measurements: the two terms of their data rows above
        let rows = noise.then(|| {
            let k = self.scale_rows.len();
            let mut nr = NoiseRows { measurements: Vec::with_capacity(k), mean: Vec::with_capacity(k * n), log_sigma: Vec::with_capacity(k * n) };
            for &(k, _) in &self.scale_rows {
                let m = &self.meas[k];
                let (out, d) = (&outs[m.exp], &ds[m.exp]);
                let h = out[m.time][m.obs];
                let sigma = out[m.time][nobs + m.obs];
                let (dh, dsig) = (d.row(m.time, m.obs), d.row(m.time, nobs + m.obs));
                let a = -self.transform[m.obs].dapply(h);
                nr.measurements.push(k);
                nr.mean.extend(dh.iter().zip(&dlin).map(|(&dh, &dl)| a * dh / sigma * dl));
                nr.log_sigma.extend(dsig.iter().zip(&dlin).map(|(&dv, &dl)| dv / sigma * dl));
            }
            nr
        });
        // the scale rows: s = sqrt(2 t + c), ds = dt / s = dσ / (σ s); 0 where the row is held at 0
        for (j, &(k, _)) in self.scale_rows.iter().enumerate() {
            let m = &self.meas[k];
            let (out, d) = (&outs[m.exp], &ds[m.exp]);
            let sigma = out[m.time][nobs + m.obs];
            let s = ev.residuals[self.meas.len() + j];
            let dsig = d.row(m.time, nobs + m.obs);
            if s > 0.0 {
                let f = 1.0 / (sigma * s);
                jac.extend(dsig.iter().zip(&dlin).map(|(&dv, &dl)| f * dv * dl));
            } else {
                // s is 0 (held) or not a number: the row's derivative is 0 or not a number with it
                jac.extend(std::iter::repeat_n(if s == 0.0 { 0.0 } else { f64::NAN }, n));
            }
        }
        jac.resize(len, 0.0);
        let first_prior = self.meas.len() + self.scale_rows.len();
        for (j, pr) in self.prior_rows().iter().enumerate() {
            let row = first_prior + j;
            for &(i, w) in &pr.terms {
                if let Some(k) = self.col[i] {
                    let p = &self.params[i];
                    let Some(Prior::Normal { sd, on_scale, .. }) = p.prior else { unreachable!() };
                    let d = if on_scale { 1.0 / sd } else { p.scale.dunscale(x[k]) / sd };
                    jac[row * n + k] += if w == 1.0 { d } else { w * d };
                }
            }
        }
        Ok((ev, jac, rows))
    }
}

/// The parts of the data rows of the measurements whose noise varies with x (those with a scale row), on x's
/// scales: with `r = (T(y) - T(h)) / σ`, its derivative is `mean - r · log_sigma`, `mean = -T'(h) ∂h / σ` and
/// `log_sigma = ∂σ / σ = ∂ ln σ`. The Fisher information of such a measurement (a normal of mean `T(h)` and
/// standard deviation σ) is `meanᵀ mean + 2 log_sigmaᵀ log_sigma`.
#[derive(Debug, Clone)]
pub struct NoiseRows {
    /// The measurements (indices into the measurements), in scale-row order.
    pub measurements: Vec<usize>,
    /// One row of `n_x` per measurement (row-major): `-T'(h) ∂h / σ`.
    pub mean: Vec<f64>,
    /// One row of `n_x` per measurement (row-major): `∂σ / σ`.
    pub log_sigma: Vec<f64>,
}

/// The term of the transformation's Jacobian in a measurement's negative log density: 0 (lin), `ln y` (log),
/// `ln(y ln 10)` (log10).
fn transformation_term(tr: Scale, y: f64) -> f64 {
    match tr {
        Scale::Lin => 0.0,
        Scale::Log => y.ln(),
        Scale::Log10 => (y * std::f64::consts::LN_10).ln(),
    }
}

/// Whether an observable's noise can vary with x: its formula reads, directly or through assignment rules, a
/// state, a discrete variable, an estimated parameter or a constant that an initial assignment or an event sets.
/// Conservative: such a noise gets scale rows even where its value turns out not to move (their Jacobian is then 0).
/// No noise (None): false (the problem refuses it elsewhere).
fn noise_varies(model: &Model, noise: Option<&pkt_model::expr::Expr>, estimated: &std::collections::HashSet<&str>) -> bool {
    use std::collections::{HashMap, HashSet};
    let Some(noise) = noise else { return false };
    let rules: HashMap<&str, &pkt_model::expr::Expr> = model.assignments.iter().map(|a| (a.target.as_str(), &a.math)).collect();
    let mut moving: HashSet<&str> = model.states.iter().map(|s| s.id.as_str()).collect();
    moving.extend(model.discrete.iter().map(|d| d.id.as_str()));
    moving.extend(estimated.iter().copied());
    moving.extend(model.initial_assignments.iter().map(|a| a.target.as_str()));
    moving.extend(model.events.iter().flat_map(|e| e.assignments.iter().map(|a| a.target.as_str())));
    let mut stack = vec![];
    noise.symbols(&mut stack);
    let mut seen: HashSet<&str> = HashSet::new();
    while let Some(s) = stack.pop() {
        if !seen.insert(s) {
            continue;
        }
        if moving.contains(s) {
            return true;
        }
        if let Some(e) = rules.get(s) {
            e.symbols(&mut stack);
        }
    }
    false
}

// The refusals (normal priors only, |rho| < 1, positive definite) match sbmlsim 0.84.0 (MIT)
// `sbmlsim/fit/priors.py:_correlated_term`, which also takes log-normal priors; reimplemented.
/// The correlated block of `pairs` (None without pairs): every name a parameter with a normal prior, no pair of a
/// name with itself or twice, |ρ| < 1, and the correlation positive definite.
fn correlation(params: &[Param], pairs: &[(String, String, f64)]) -> Result<Option<Correlated>, CoreError> {
    use std::collections::{HashMap, HashSet};
    if pairs.is_empty() {
        return Ok(None);
    }
    let index: HashMap<&str, usize> = params.iter().enumerate().map(|(i, p)| (p.id.as_str(), i)).collect();
    let pos = |id: &str| -> Result<usize, CoreError> {
        let i = *index
            .get(id)
            .ok_or_else(|| CoreError::Invalid(format!("prior_correlation: '{id}' is not a parameter")))?;
        if !matches!(params[i].prior, Some(Prior::Normal { .. })) {
            return Err(CoreError::Invalid(format!(
                "prior_correlation: '{id}' has no normal prior (a correlation takes normal priors, whose scores are \
                 the standardized values)"
            )));
        }
        Ok(i)
    };
    let mut seen = HashSet::with_capacity(pairs.len());
    let mut idx = Vec::with_capacity(pairs.len());
    for (a, b, rho) in pairs {
        let (ia, ib) = (pos(a)?, pos(b)?);
        if ia == ib {
            return Err(CoreError::Invalid(format!("prior_correlation: '{a}' is paired with itself")));
        }
        if !(rho.is_finite() && rho.abs() < 1.0) {
            return Err(CoreError::Invalid(format!("prior_correlation: rho({a}, {b}) = {rho} is not in (-1, 1)")));
        }
        let key = (ia.min(ib), ia.max(ib));
        if !seen.insert(key) {
            return Err(CoreError::Invalid(format!("prior_correlation: the pair ({a}, {b}) is listed twice")));
        }
        idx.push((key, *rho));
    }
    let mut members: Vec<usize> = idx.iter().flat_map(|&((a, b), _)| [a, b]).collect();
    members.sort_unstable();
    members.dedup();
    let at: HashMap<usize, usize> = members.iter().enumerate().map(|(m, &i)| (i, m)).collect();
    // connected sets of members (union-find over the pairs, rho = 0 included)
    let mut parent: Vec<usize> = (0..members.len()).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    for &((a, b), _) in &idx {
        let (ra, rb) = (find(&mut parent, at[&a]), find(&mut parent, at[&b]));
        if ra != rb {
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut sets: HashMap<usize, Vec<usize>> = HashMap::new();
    for m in 0..members.len() {
        let root = find(&mut parent, m);
        sets.entry(root).or_default().push(m); // ascending member order = table order
    }
    let mut row_of: Vec<PriorRow> = vec![PriorRow { terms: vec![] }; members.len()];
    let mut log_det_l = vec![0.0; members.len()];
    for set in sets.values() {
        let k = set.len();
        let local: HashMap<usize, usize> = set.iter().enumerate().map(|(l, &m)| (m, l)).collect();
        let mut r = vec![0.0; k * k];
        for a in 0..k {
            r[a * k + a] = 1.0;
        }
        for &((a, b), rho) in &idx {
            if let (Some(&la), Some(&lb)) = (local.get(&at[&a]), local.get(&at[&b])) {
                r[la * k + lb] = rho;
                r[lb * k + la] = rho;
            }
        }
        // Cholesky R = L L'
        let mut l = vec![0.0; k * k];
        for a in 0..k {
            for b in 0..=a {
                let mut s = r[a * k + b];
                for c in 0..b {
                    s -= l[a * k + c] * l[b * k + c];
                }
                if a == b {
                    if !(s > 0.0) {
                        let ids: Vec<&str> = set.iter().map(|&m| params[members[m]].id.as_str()).collect();
                        return Err(CoreError::Invalid(format!("prior_correlation of {ids:?} is not positive definite")));
                    }
                    l[a * k + a] = s.sqrt();
                } else {
                    l[a * k + b] = s / l[b * k + b];
                }
            }
        }
        // L⁻¹ by forward substitution, column by column
        let mut linv = vec![0.0; k * k];
        for c in 0..k {
            for a in c..k {
                let mut s = if a == c { 1.0 } else { 0.0 };
                for b in c..a {
                    s -= l[a * k + b] * linv[b * k + c];
                }
                linv[a * k + c] = s / l[a * k + a];
            }
        }
        for a in 0..k {
            log_det_l[set[a]] = l[a * k + a].ln();
            row_of[set[a]] = PriorRow {
                terms: (0..=a).filter(|&b| linv[a * k + b] != 0.0).map(|b| (members[set[b]], linv[a * k + b])).collect(),
            };
        }
    }
    // Σ ln L_ii in table order
    let log_det_l = log_det_l.iter().sum();
    Ok(Some(Correlated { members, rows: row_of, log_det_l }))
}

/// The experiments of a problem and each measurement's experiment: one per distinct (condition,
/// pre-equilibration condition) pair, in order of first appearance; one without conditions. Conditions set model
/// constants that are not parameters of the table, by number.
fn experiments(
    p: &ProblemJson,
    compiled: &Compiled,
    params: &[Param],
    pre_tol: f64,
) -> Result<(Vec<Experiment>, Vec<usize>), CoreError> {
    use std::collections::HashMap;
    if p.conditions.is_empty() {
        if p.measurements.iter().any(|m| m.condition.is_some() || m.preequilibration.is_some()) {
            return Err(CoreError::Invalid("a measurement names a condition, the problem has no conditions".into()));
        }
        let one = Experiment { condition: None, preequilibration_condition: None, overrides: vec![], preequilibration: None, times: vec![] };
        return Ok((vec![one], vec![0; p.measurements.len()]));
    }
    if !(pre_tol > 0.0 && pre_tol.is_finite()) {
        return Err(CoreError::Invalid(format!("preequilibration_tol {pre_tol} must be > 0")));
    }
    let const_index: HashMap<&str, usize> = compiled.const_ids.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    let mut conds: HashMap<&str, Vec<(usize, f64)>> = HashMap::new();
    for c in &p.conditions {
        let mut ov = Vec::with_capacity(c.constants.len());
        for (id, &v) in &c.constants {
            let &i = const_index
                .get(id.as_str())
                .ok_or_else(|| CoreError::Invalid(format!("condition '{}': '{id}' is not a constant of the model", c.id)))?;
            if params.iter().any(|q| q.constant == i) {
                return Err(CoreError::Invalid(format!(
                    "condition '{}': '{id}' is a parameter of the table (a condition sets constants that are not)",
                    c.id
                )));
            }
            if !v.is_finite() {
                return Err(CoreError::Invalid(format!("condition '{}': '{id}' = {v} is not finite", c.id)));
            }
            if compiled.initial_assignment_constants().iter().any(|(t, _)| *t == i) {
                return Err(CoreError::unsupported(
                    &format!("condition '{}' setting '{id}', which an initial assignment sets", c.id),
                    id,
                ));
            }
            ov.push((i, v));
        }
        if conds.insert(c.id.as_str(), ov).is_some() {
            return Err(CoreError::Invalid(format!("condition '{}' is listed twice", c.id)));
        }
    }
    let only = (p.conditions.len() == 1).then(|| p.conditions[0].id.clone());
    let mut key_of: HashMap<(String, Option<String>), usize> = HashMap::new();
    let mut exps: Vec<Experiment> = vec![];
    let mut exp_of = Vec::with_capacity(p.measurements.len());
    for m in &p.measurements {
        let sim = m
            .condition
            .clone()
            .or_else(|| only.clone())
            .ok_or_else(|| CoreError::Invalid(format!("a measurement of '{}' names no condition", m.observable)))?;
        let key = (sim.clone(), m.preequilibration.clone());
        if let Some(&e) = key_of.get(&key) {
            exp_of.push(e);
            continue;
        }
        let ov = conds
            .get(sim.as_str())
            .ok_or_else(|| CoreError::Invalid(format!("measurement condition '{sim}' is not in the conditions")))?;
        let preequilibration = match &m.preequilibration {
            None => None,
            Some(pc) => {
                let pov = conds
                    .get(pc.as_str())
                    .ok_or_else(|| CoreError::Invalid(format!("pre-equilibration condition '{pc}' is not in the conditions")))?;
                // the rest phase: the pre-equilibration condition's values, and the model's own values of the
                // constants only the simulation condition sets
                let mut constants: Vec<(usize, f64)> = pov.clone();
                for &(i, _) in ov {
                    if !constants.iter().any(|&(j, _)| j == i) {
                        constants.push((i, compiled.const_default[i]));
                    }
                }
                constants.sort_by_key(|&(i, _)| i);
                Some(PreEquilibration { constants, tol: pre_tol })
            }
        };
        key_of.insert(key, exps.len());
        exp_of.push(exps.len());
        exps.push(Experiment {
            condition: Some(sim),
            preequilibration_condition: m.preequilibration.clone(),
            overrides: ov.clone(),
            preequilibration,
            times: vec![],
        });
    }
    if exps.is_empty() {
        let one = Experiment { condition: only, preequilibration_condition: None, overrides: vec![], preequilibration: None, times: vec![] };
        exps.push(one);
    }
    Ok((exps, exp_of))
}

/// The lane width for `colours` shared lanes (see [`Problem::jacobian_width`]): 8 up to 8 colours (as before the
/// slot rule) and wherever its sweeps leave fewer lane slots unused than 16's, else 16.
fn width_for(colours: usize) -> usize {
    let slots = |w: usize| colours.div_ceil(w) * w;
    if colours <= 8 || slots(8) < slots(16) { 8 } else { 16 }
}

#[cfg(test)]
mod width_tests {
    use super::width_for;

    #[test]
    fn width_leaves_the_fewest_lane_slots_unused() {
        // k1s10 (7), k1 (9: a tie at 16 slots, 16), tgfb_net_small_tf (20: 24 slots at 8 against 32)
        assert_eq!(width_for(0), 8);
        assert_eq!(width_for(1), 8);
        assert_eq!(width_for(7), 8);
        assert_eq!(width_for(8), 8);
        assert_eq!(width_for(9), 16);
        assert_eq!(width_for(16), 16);
        assert_eq!(width_for(17), 8);
        assert_eq!(width_for(20), 8);
        assert_eq!(width_for(24), 8);
        assert_eq!(width_for(25), 16);
        assert_eq!(width_for(32), 16);
    }
}
