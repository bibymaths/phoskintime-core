//! The Laplace approximation, the posterior document and the batched log density of `Problem`, moved from
//! `crates/pkt-py/src/laplace.rs`.

use crate::common::SimArgs;
use crate::control::Control;
use crate::problem::PktProblem;
use crate::value::{Args, Dict, Value};
use crate::{input, Failure};
use pktcore::density::{log_density_with, DensityHook, DensityOptions, DensityValue};
use pktcore::laplace::{laplace_with, LaplaceOptions, NoiseFisher};
use pktcore::StepControl;

/// The [`LaplaceOptions`] of the keyword arguments.
pub(crate) fn laplace_options(a: &Args) -> Result<LaplaceOptions, Failure> {
    let rank_tolerance = a.f64("rank_tolerance")?;
    let noise = a.str("noise")?;
    let noise = NoiseFisher::from_name(noise).ok_or_else(|| input(format!("noise must be 'exact' or 'mean', not '{noise}'")))?;
    Ok(LaplaceOptions { rank_tolerance, noise })
}

pub(crate) fn laplace(h: &PktProblem, a: &Args) -> Result<Value, Failure> {
    let x = a.vec("x")?;
    let o = SimArgs::of(a)?.options()?;
    let lo = laplace_options(a)?;
    let p = &h.problem;
    let l = laplace_with(p, &x, &o, &lo)?;
    let n = p.n_x();
    let mut d = Dict::new();
    d.set("free_determined", Value::Bool(l.free_determined()));
    d.set("x", Value::vec_f64(l.x));
    d.set("cost", Value::float(l.cost));
    d.set("fisher", Value::matrix(n, n, l.fisher)?);
    d.set("precision", Value::matrix(n, n, l.precision)?);
    d.set("eigenvalues", Value::vec_f64(l.eigenvalues));
    d.set("rank", Value::uint(l.rank));
    d.set("rank_tolerance", Value::float(l.rank_tolerance));
    d.set("covariance", Value::matrix(n, n, l.covariance)?);
    d.set("factor", Value::matrix(n, l.rank, l.factor)?);
    d.set("sd", Value::vec_f64(l.sd));
    d.set("undetermined", Value::bools(l.undetermined));
    d.set("negative_curvature", Value::bools(l.negative_curvature));
    d.set("n_negative", Value::uint(l.n_negative));
    d.set("at_bound", Value::bools(l.at_bound));
    d.set("free", Value::u64s(&l.free));
    d.set("free_eigenvalues", Value::vec_f64(l.free_eigenvalues));
    d.set("free_rank", Value::uint(l.free_rank));
    d.set("free_negative", Value::uint(l.free_negative));
    d.set("free_undetermined", Value::bools(l.free_undetermined));
    Ok(d.value())
}

/// The posterior document as JSON text (C++ parses it).
pub(crate) fn posterior_json(h: &PktProblem, a: &Args) -> Result<Value, Failure> {
    let x = a.vec("x")?;
    let o = SimArgs::of(a)?.options()?;
    let lo = laplace_options(a)?;
    let p = &h.problem;
    let n = p.n_x();
    let given = match a.opt_rows("covariance")? {
        None => None,
        Some(rows) => {
            if rows.len() != n || rows.iter().any(|r| r.len() != n) {
                let cols = rows.first().map_or(0, Vec::len);
                return Err(input(format!("a covariance of {} x {cols}, the problem estimates {n} parameters", rows.len())));
            }
            let c: Vec<f64> = rows.concat();
            if c.iter().any(|v| !v.is_finite()) {
                return Err(input("a covariance given has a value which is not finite"));
            }
            Some(c)
        }
    };
    let (opid, sid) = (a.str("opid")?, a.str("sid")?);
    let mut l = laplace_with(p, &x, &o, &lo)?;
    if let Some(c) = given {
        l.sd = (0..n).map(|k| c[k * n + k].sqrt()).collect();
        l.covariance = c;
        l.undetermined = vec![false; n];
        l.negative_curvature = vec![false; n];
        l.n_negative = 0;
    }
    let v = pktcore::bands::posterior_json(p, &l, opid, sid)?;
    Ok(Value::str(v.to_string()))
}

pub(crate) struct Hook<'a>(pub(crate) &'a Control);

impl DensityHook for Hook<'_> {
    fn cancelled(&self) -> bool {
        !self.0.go_on()
    }

    fn points_done(&self, done: usize, total: usize) -> bool {
        self.0.progress(done, total)
    }
}

pub(crate) fn log_density(h: &PktProblem, a: &Args, control: &Control) -> Result<Value, Failure> {
    let mut sim = SimArgs::of(a)?.options()?;
    let step_control = a.str("step_control")?;
    sim.step_control = StepControl::from_name(step_control)
        .ok_or_else(|| input(format!("step_control must be 'per_lane' or 'shared', not '{step_control}'")))?;
    let value = a.str("value")?;
    let value = DensityValue::from_name(value).ok_or_else(|| input(format!("value must be 'nll' or 'cost', not '{value}'")))?;
    let o = DensityOptions { sim, lanes: a.usize("lanes")?, threads: a.usize("threads")?, value, bounds: a.bool("bounds")? };
    let xs = a.rows("xs")?;
    let r = log_density_with(&h.problem, &xs, &o, &Hook(control))?;
    control.raised()?;
    let r = r.ok_or_else(|| control.failure())?;
    Ok(Value::vec_f64(r))
}
