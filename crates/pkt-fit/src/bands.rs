//! Bands of a fitted model's curves from its parameter uncertainty (PhosKinTime's `sim/bands.py`):
//!
//! - **draws** from the Laplace approximation ([`laplace_draws`]): `x = x̂ + F z`, `F` the square root of its
//!   covariance ([`crate::laplace::Laplace::factor`]), `z` standard normal, optionally kept inside the bounds by
//!   rejection; simulate them with [`pkt_sim::solver::Compiled::scan`] ([`scan_samples`] gives its inputs) and
//!   reduce with [`percentile_band`] (method A, the ensemble);
//! - the **delta method** ([`delta_band`], method B): `Var y(t) ≈ S(t) Σ S(t)'` from the sensitivities, in log state
//!   where the curve is positive.
//!
//! Both are in the coordinates the optimizer searched (x on its parameter scale), as PhosKinTime's
//! `posterior_covariance`. A Laplace band is only as wide as the directions the data and priors determine: the
//! draws (and the covariance of [`delta_band`]) have no spread along an undetermined direction (the pseudo-inverse
//! drops it). A parameter with weight in such a direction ([`Draws::undetermined`]) can still move along the
//! determined ones, so a curve that depends on it alone gets a band that is too narrow, not one that is honest;
//! only a parameter lying wholly in the undetermined directions stays at x̂. A point with negative curvature is
//! refused.
//!
//! Draws without bounds can leave the bounds (a linear parameter can turn negative): pass the problem's bounds to
//! [`laplace_draws`] when the model needs them.

use crate::laplace::Laplace;
use crate::rng::SplitMix;
use pkt_model::error::CoreError;
use pkt_problem::problem::Problem;

/// The central mass a band covers by default (PhosKinTime's `LEVEL`).
pub const LEVEL: f64 = 0.9;

/// `(low, middle, high)`, one value per time.
pub type Band = (Vec<f64>, Vec<f64>, Vec<f64>);
/// The inputs of a scan of parameter vectors (see [`scan_samples`]).
#[derive(Debug, Clone)]
pub struct ScanSamples {
    /// the constants at the nominal values (the fixed parameters' values)
    pub base: Vec<f64>,
    /// the constants of the estimated parameters
    pub which: Vec<usize>,
    /// their linear values, one row per vector
    pub samples: Vec<Vec<f64>>,
    /// the problem's start time: set `ScanOptions::sim.t0` to it
    pub t0: f64,
}

/// Parameter vectors drawn from a Laplace approximation (see [`laplace_draws`]).
#[derive(Debug, Clone)]
pub struct Draws {
    /// the draws, on the parameter scale (`[draw][parameter]`)
    pub x: Vec<Vec<f64>>,
    /// draws made (with rejection: more than kept)
    pub tried: usize,
    /// parameters with weight in an undetermined direction, along which the draws have no spread
    pub undetermined: Vec<usize>,
}

/// `n` draws from the Laplace approximation `N(x̂, C)` (stream `seed`); `bounds`: keep only draws inside them (at
/// most `100 n + 1000` tries, else an error saying how many were inside).
pub fn laplace_draws(l: &Laplace, n: usize, seed: u64, bounds: Option<(&[f64], &[f64])>) -> Result<Draws, CoreError> {
    let k = l.x.len();
    if l.n_negative > 0 {
        return Err(CoreError::Input(format!(
            "the precision has {} negative eigenvalues: x is not a minimum, the Laplace approximation has no density",
            l.n_negative
        )));
    }
    if let Some((lo, hi)) = bounds {
        if lo.len() != k || hi.len() != k {
            return Err(CoreError::Input("bounds do not match the parameters".into()));
        }
        if (0..k).any(|a| lo[a].is_nan() || hi[a].is_nan() || lo[a] > hi[a]) {
            return Err(CoreError::Input("bounds must not be NaN, lower ≤ upper".into()));
        }
    }
    let r = l.rank;
    let max_tries = n.saturating_mul(100).saturating_add(1000);
    let mut out = Vec::with_capacity(n.min(1 << 16));
    let mut tried = 0;
    let mut rng = SplitMix::new(seed, [0x6c61_706c, 0, 0, 0]);
    while out.len() < n {
        if tried >= max_tries {
            return Err(CoreError::Input(format!(
                "{} of {tried} draws were inside the bounds; the Laplace approximation is far from them",
                out.len()
            )));
        }
        tried += 1;
        let z: Vec<f64> = (0..r).map(|_| rng.normal()).collect();
        let x: Vec<f64> = (0..k).map(|a| l.x[a] + (0..r).map(|j| l.factor[a * r + j] * z[j]).sum::<f64>()).collect();
        if let Some((lo, hi)) = bounds {
            if (0..k).any(|a| x[a] < lo[a] || x[a] > hi[a]) {
                continue;
            }
        }
        out.push(x);
    }
    Ok(Draws { x: out, tried, undetermined: (0..k).filter(|&a| l.undetermined[a]).collect() })
}

/// The inputs of [`pkt_sim::solver::Compiled::scan`] for parameter vectors `xs` of `p` (no conditions): the
/// estimated parameters' constants and their linear values per vector; the base constants are `p.constants`
/// at any x (the fixed parameters at their nominal values).
pub fn scan_samples(p: &Problem, xs: &[Vec<f64>]) -> Result<ScanSamples, CoreError> {
    if p.experiments.len() != 1 || !p.experiments[0].overrides.is_empty() || p.experiments[0].preequilibration.is_some() {
        return Err(CoreError::unsupported("scan samples of a problem with conditions", "conditions"));
    }
    if let Some(x) = xs.iter().find(|x| x.len() != p.n_x()) {
        return Err(CoreError::Input(format!("a vector of {} values, the problem estimates {}", x.len(), p.n_x())));
    }
    let which: Vec<usize> = p.est.iter().map(|&i| p.params[i].constant).collect();
    let samples = xs.iter().map(|x| p.est.iter().zip(x).map(|(&i, &v)| p.params[i].scale.unscale(v)).collect()).collect();
    Ok(ScanSamples { base: p.constants(&p.x_nominal()), which, samples, t0: p.t0 })
}

/// The two-sided normal quantile of `level` (0.9 → 1.6449), Φ⁻¹((1 + level) / 2).
pub fn z_for(level: f64) -> Result<f64, CoreError> {
    if !(level > 0.0 && level < 1.0) {
        return Err(CoreError::Input(format!("a level is a probability strictly between 0 and 1, not {level}")));
    }
    // the lower tail keeps a level near 1 finite ((1 + level) / 2 rounds to 1)
    Ok(-normal_quantile(0.5 * (1.0 - level)))
}

/// Φ⁻¹(p) for p in (0, 1): algorithm AS 241 (PPND16, about 1e-16 relative).
#[allow(clippy::excessive_precision)] // the published coefficients, as printed
pub fn normal_quantile(p: f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
            + 45921.953931549871457)
            * r
            + 13731.693765509461125)
            * r
            + 1971.5909503065514427)
            * r
            + 133.14166789178437745)
            * r
            + 3.387132872796366608)
            / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                + 21213.794301586595867)
                * r
                + 5394.1960214247511077)
                * r
                + 687.1870074920579083)
                * r
                + 42.313330701600911252)
                * r
                + 1.0);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-libm::log(r)).sqrt();
    let v = if r <= 5.0 {
        let r = r - 1.6;
        (((((((7.7454501427834140764e-4 * r + 0.0227238449892691845833) * r + 0.24178072517745061177) * r
            + 1.27045825245236838258)
            * r
            + 3.64784832476320460504)
            * r
            + 5.7694972214606914055)
            * r
            + 4.6303378461565452959)
            * r
            + 1.42343711074968357734)
            / (((((((1.05075007164441684324e-9 * r + 5.475938084995344946e-4) * r + 0.0151986665636164571966) * r
                + 0.14810397642748007459)
                * r
                + 0.68976733498510000455)
                * r
                + 1.6763848301838038494)
                * r
                + 2.05319162663775882187)
                * r
                + 1.0)
    } else {
        let r = r - 5.0;
        (((((((2.01033439929228813265e-7 * r + 2.71155556874348757815e-5) * r + 0.0012426609473880784386) * r
            + 0.026532189526576123093)
            * r
            + 0.29656057182850489123)
            * r
            + 1.7848265399172913358)
            * r
            + 5.4637849111641143699)
            * r
            + 6.6579046435011037772)
            / (((((((2.04426310338993978564e-15 * r + 1.4215117583164458887e-7) * r + 1.8463183175100546818e-5) * r
                + 7.868691311456132591e-4)
                * r
                + 0.0148753612908506148525)
                * r
                + 0.13692988092273580531)
                * r
                + 0.59983220655588793769)
                * r
                + 1.0)
    };
    if q < 0.0 { -v } else { v }
}

/// Method A's reduction (PhosKinTime's `percentile_band`): per time the percentiles `50(1 − level)`, 50,
/// `50(1 + level)` over the finite values of the curves (`[curve][time]`; NumPy's `nanpercentile`, linear),
/// NaN where fewer than two curves are finite. Errors: fewer than two curves, a level outside (0, 1), curves of
/// different lengths.
pub fn percentile_band(curves: &[Vec<f64>], level: f64) -> Result<Band, CoreError> {
    if curves.len() < 2 {
        return Err(CoreError::Input(format!("a percentile band needs at least two curves, got {}", curves.len())));
    }
    z_for(level)?;
    let nt = curves[0].len();
    if curves.iter().any(|c| c.len() != nt) {
        return Err(CoreError::Input("curves of different lengths".into()));
    }
    let qs = [0.5 * (1.0 - level), 0.5, 0.5 * (1.0 + level)];
    let mut out = [vec![f64::NAN; nt], vec![f64::NAN; nt], vec![f64::NAN; nt]];
    let mut col = Vec::with_capacity(curves.len());
    for t in 0..nt {
        col.clear();
        col.extend(curves.iter().map(|c| c[t]).filter(|v| v.is_finite()));
        if col.len() < 2 {
            continue;
        }
        col.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (k, &q) in qs.iter().enumerate() {
            let pos = q * (col.len() - 1) as f64;
            let (i, f) = (pos.floor() as usize, pos - pos.floor());
            let hi = col[(i + 1).min(col.len() - 1)];
            out[k][t] = col[i] + f * (hi - col[i]);
        }
    }
    let [low, mid, high] = out;
    Ok((low, mid, high))
}

/// Method B's reduction (PhosKinTime's `delta_band`): `sd(t) = sqrt(S(t) Σ S(t)')` of one curve `y` from its
/// sensitivities `jac` (`[time][k]`, in the coordinates of `cov`, k × k row-major); the band `y ± z sd`, or with
/// `log_state` `y e^{± z sd / y}` where y > 0 (the symmetric band elsewhere); NaN sd where a row or y is not finite.
/// A variance that is not positive (also NaN, from a NaN in `cov`) gives sd 0, as PhosKinTime's.
pub fn delta_band(
    y: &[f64],
    jac: &[Vec<f64>],
    cov: &[f64],
    level: f64,
    log_state: bool,
) -> Result<Band, CoreError> {
    if y.is_empty() && jac.is_empty() {
        z_for(level)?;
        return Ok((vec![], vec![], vec![]));
    }
    let k = jac.first().map_or(0, |r| r.len());
    if jac.len() != y.len() || jac.iter().any(|r| r.len() != k) {
        return Err(CoreError::Input(format!("a jacobian of {} rows does not match a curve of {}", jac.len(), y.len())));
    }
    if cov.len() != k * k {
        return Err(CoreError::Input(format!("a covariance of {} entries does not match a jacobian of {k} columns", cov.len())));
    }
    let z = z_for(level)?;
    let (mut low, mut high) = (vec![f64::NAN; y.len()], vec![f64::NAN; y.len()]);
    for (i, row) in jac.iter().enumerate() {
        let v = y[i];
        let sd = if row.iter().all(|x| x.is_finite()) && v.is_finite() {
            let var: f64 = (0..k).map(|a| row[a] * (0..k).map(|b| cov[a * k + b] * row[b]).sum::<f64>()).sum();
            if var > 0.0 { var.sqrt() } else { 0.0 }
        } else {
            f64::NAN
        };
        if log_state && v.is_finite() && v > 0.0 && sd.is_finite() {
            low[i] = v * libm::exp(-z * sd / v);
            high[i] = v * libm::exp(z * sd / v);
        } else {
            low[i] = v - z * sd;
            high[i] = v + z * sd;
        }
    }
    Ok((low, y.to_vec(), high))
}

/// The posterior of `l` as sbmlsim writes it, with the objective `posterior` (the curvature holds the data and
/// the priors; without priors it is the likelihood's with the uniform priors of the bounds) (`sbmlsim.fit.posterior.ParameterPosterior.to_dict`, the
/// `posterior.json` of a fit), so `ParameterPosterior.read` and PhosKinTime's `posterior_covariance` take it:
/// values and bounds in the model's units, the covariance on the parameter scale, `units` null (the model's),
/// `targets` the model constants, `sigma2` 1 (a likelihood), `step` 0 (the Jacobian is from forward
/// sensitivities, not differences). `problems` names the parameters at a bound and those whose 95 % interval
/// reaches past one, in sbmlsim-core's words. Refuses, naming the parameters, a direction the data and priors do
/// not determine (as sbmlsim does; the rank decision here is the Laplace's, on the equilibrated precision with its
/// tolerance, sbmlsim's is on the precision with 1e-8, so a badly scaled problem sbmlsim refuses can pass here) and a
/// point with negative curvature. PhosKinTime's MCMC start (`posterior_zeus`) reads the covariance as one in ln θ:
/// for it, every parameter should be on the `log` scale.
// Keys and checks match sbmlsim 0.84.0 (MIT) `sbmlsim/fit/posterior.py:ParameterPosterior.to_dict`; the two
// `problems` messages are sbmlsim-core 0.99.0's (MIT) wording. Reimplemented; see docs/LICENCES.md.
pub fn posterior_json(p: &Problem, l: &Laplace, opid: &str, sid: &str) -> Result<serde_json::Value, CoreError> {
    let n = l.x.len();
    if n != p.n_x() {
        return Err(CoreError::Input(format!("a Laplace approximation of {n} parameters, the problem estimates {}", p.n_x())));
    }
    let name = |k: usize| p.params[p.est[k]].id.clone();
    let list = |f: &[bool]| (0..n).filter(|&k| f[k]).map(name).collect::<Vec<_>>().join(", ");
    if l.n_negative > 0 {
        return Err(CoreError::Input(format!(
            "'{opid}': the precision has negative curvature in the directions of {}: x is not a minimum",
            list(&l.negative_curvature)
        )));
    }
    if l.undetermined.iter().any(|&u| u) {
        return Err(CoreError::Input(format!(
            "'{opid}': neither the data nor the priors determine a direction of {}: the posterior there is the \
             uniform prior of the bounds, which a normal does not describe",
            list(&l.undetermined)
        )));
    }
    let par = |k: usize| &p.params[p.est[k]];
    let scale_name = |k: usize| match par(k).scale {
        pkt_problem::problem::Scale::Lin => "LINEAR",
        pkt_problem::problem::Scale::Log => "LOG",
        pkt_problem::problem::Scale::Log10 => "LOG10",
    };
    let z = normal_quantile(0.975);
    let mut problems = vec![];
    for k in 0..n {
        let (lo, hi) = (par(k).lower, par(k).upper);
        if l.at_bound[k] {
            problems.push(format!("the parameter '{}' is at a bound, the posterior is cut off there and is no normal", name(k)));
        } else if l.x[k] - z * l.sd[k] < lo || l.x[k] + z * l.sd[k] > hi {
            problems.push(format!("the 95 % interval of the parameter '{}' reaches past a bound, which cuts off the posterior", name(k)));
        }
    }
    let covariance: Vec<Vec<f64>> = (0..n).map(|a| (0..n).map(|b| 0.5 * (l.covariance[a * n + b] + l.covariance[b * n + a])).collect()).collect();
    Ok(serde_json::json!({
        "opid": opid,
        "sid": sid,
        "method": "laplace",
        "objective": "posterior",
        "pids": (0..n).map(name).collect::<Vec<_>>(),
        "targets": (0..n).map(|k| p.compiled.const_ids[par(k).constant].clone()).collect::<Vec<_>>(),
        "values": (0..n).map(|k| par(k).scale.unscale(l.x[k])).collect::<Vec<_>>(),
        "units": vec![serde_json::Value::Null; n],
        "scales": (0..n).map(scale_name).collect::<Vec<_>>(),
        "covariance": covariance,
        "lower_bounds": (0..n).map(|k| par(k).scale.unscale(par(k).lower)).collect::<Vec<_>>(),
        "upper_bounds": (0..n).map(|k| par(k).scale.unscale(par(k).upper)).collect::<Vec<_>>(),
        "n": p.n_measurements(),
        "sigma2": 1.0,
        "step": 0.0,
        "problems": problems,
        "noise": Vec::<String>::new(),
    }))
}

/// The posterior contraction of every parameter with a normal prior on its scaled value (`parameterScaleNormal`, or
/// `normal` on a linear parameter),
/// `1 − C_jj / sd_prior²`: 0 where the data add nothing to the prior, towards 1 where they determine the
/// parameter. `None` for a parameter without such a prior and for one
/// whose variance is not finite.
pub fn contraction(p: &Problem, l: &Laplace) -> Vec<Option<f64>> {
    let n = l.x.len();
    (0..n)
        .map(|k| {
            let q = &p.params[p.est[k]];
            match q.prior {
                Some(pr)
                    if pr.family == pkt_problem::problem::Family::Normal
                        && pr.var == pkt_problem::problem::Variable::of_scale(q.scale)
                        && l.sd[k].is_finite() =>
                {
                    Some(1.0 - l.covariance[k * n + k] / (pr.scale * pr.scale))
                }
                _ => None,
            }
        })
        .collect()
}
