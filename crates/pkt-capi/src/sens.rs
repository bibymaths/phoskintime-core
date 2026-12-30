//! Trajectory sensitivities, adjoint gradients, design rows, Laplace draws and bands.

use crate::common::{finite, SimArgs};
use crate::laplace::laplace_options;
use crate::model::{changes_arg, constants_arg, without_lane, PktModel};
use crate::problem::PktProblem;
use crate::value::{as_list, as_str, Args, Dict, Value};
use crate::{input, Failure};
use pktcore::adjoint::{Adjoint, Checkpoint};
use pktcore::laplace::laplace_with;
use pktcore::sens::FlatJacobian;
use pktcore::{Compiled, CoreError, StepControl};

fn core_input(msg: String) -> CoreError {
    CoreError::Input(msg)
}

/// The checked inputs of one derivative run of a `Model`.
struct Run {
    consts: Vec<f64>,
    changes: Vec<(f64, Vec<(usize, f64)>)>,
    y0: Option<Vec<f64>>,
    which: Vec<usize>,
    reg: Vec<u32>,
    o: pktcore::SimOptions,
}

/// What `sensitivities` and `design_rows` take besides their own arguments.
struct Common {
    parameters: Vec<String>,
    constants: Option<Vec<(String, f64)>>,
    changes: Vec<(f64, Vec<(String, f64)>)>,
    y0: Option<Vec<f64>>,
    t0: f64,
    lanes: usize,
    args: SimArgs,
}

impl Common {
    fn run(&self, m: &PktModel, times: &[f64], sel: &[String]) -> Result<Run, CoreError> {
        let (o, reg) = m.run_settings(&self.args, self.t0, StepControl::default(), times, sel)?;
        let consts: Vec<f64> = match m.consts(self.constants.as_deref())? {
            Some(c) => c.into_iter().map(|v| v[0]).collect(),
            None => m.compiled.const_default.clone(),
        };
        let mut which = Vec::with_capacity(self.parameters.len());
        for p in &self.parameters {
            let i = *m.constants.get(p).ok_or_else(|| core_input(format!("unknown parameter '{p}' (not a constant of the model)")))?;
            if which.contains(&i) {
                return Err(core_input(format!("parameter '{p}' given twice")));
            }
            which.push(i);
        }
        let y0 = match &self.y0 {
            None => None,
            Some(y) => Some(m.states_in(y, "y0")?),
        };
        Ok(Run { consts, changes: m.changes(&self.changes)?, y0, which, reg, o })
    }

    fn jacobian(&self, m: &PktModel, r: &Run, times: &[f64]) -> Result<FlatJacobian, CoreError> {
        let c = &m.compiled;
        let f = match self.lanes {
            1 => Compiled::jacobian_flat_changes::<1>,
            2 => Compiled::jacobian_flat_changes::<2>,
            4 => Compiled::jacobian_flat_changes::<4>,
            8 => Compiled::jacobian_flat_changes::<8>,
            n => return Err(core_input(format!("lanes must be 1, 2, 4 or 8, got {n}"))),
        };
        f(c, &r.consts, &r.changes, r.y0.as_deref(), &r.which, times, &r.reg, &r.o).map_err(without_lane)
    }

    /// Per parameter, the factor of its column: θ for d/d ln θ (θ > 0 required), else 1.
    fn scale(&self, r: &Run, log_parameters: bool) -> Result<Vec<f64>, CoreError> {
        r.which
            .iter()
            .zip(&self.parameters)
            .map(|(&i, name)| {
                let v = r.consts[i];
                if !log_parameters {
                    Ok(1.0)
                } else if v > 0.0 && v.is_finite() {
                    Ok(v)
                } else {
                    Err(core_input(format!("log_parameters: parameter '{name}' = {v} is not positive")))
                }
            })
            .collect()
    }
}

fn common_of(a: &Args) -> Result<Common, Failure> {
    Ok(Common {
        parameters: a.strs("parameters")?,
        constants: constants_arg(a)?,
        changes: changes_arg(a, "changes")?,
        y0: a.opt_vec("y0")?,
        t0: a.f64("t0")?,
        lanes: a.usize("lanes")?,
        args: SimArgs::of(a)?,
    })
}

pub(crate) fn sensitivities(m: &PktModel, a: &Args) -> Result<Value, Failure> {
    let times = a.vec("times")?;
    let sel = a.opt_strs("selections")?.unwrap_or_else(|| m.state_ids());
    let log_parameters = a.bool("log_parameters")?;
    let common = common_of(a)?;
    let np = common.parameters.len();
    let r = common.run(m, &times, &sel)?;
    let scale = common.scale(&r, log_parameters)?;
    let j = common.jacobian(m, &r, &times)?;
    let values: Vec<f64> = j.values.iter().flatten().copied().collect();
    let mut d = j.d;
    if log_parameters {
        for row in d.chunks_exact_mut(np.max(1)) {
            for (x, s) in row.iter_mut().zip(&scale) {
                *x *= s;
            }
        }
    }
    let jac = Value::array3_of(vec![times.len(), sel.len(), np], d)?;
    Ok(Value::Tuple(vec![Value::matrix(times.len(), sel.len(), values)?, jac]))
}

/// The gradient of `sum(weights * values)` with respect to `parameters` by an adjoint: `(values, grad)`.
pub(crate) fn adjoint_gradient(m: &PktModel, a: &Args) -> Result<Value, Failure> {
    let times = a.vec("times")?;
    let weights = a.rows("weights")?;
    let adjoint = match a.str("adjoint")? {
        "discrete" => Adjoint::Discrete(Checkpoint::All),
        "interpolated" => Adjoint::Interpolated,
        "backsolve" => Adjoint::Backsolve,
        other => return Err(input(format!("adjoint must be 'discrete', 'interpolated' or 'backsolve', got '{other}'"))),
    };
    let sel = a.opt_strs("selections")?.unwrap_or_else(|| m.state_ids());
    if weights.len() != times.len() || weights.iter().any(|r| r.len() != sel.len()) {
        return Err(input(format!("weights must have the shape ({}, {}) of the values", times.len(), sel.len())));
    }
    if weights.iter().flatten().any(|w| !w.is_finite()) {
        return Err(input("weights must be finite"));
    }
    let parameters = a.strs("parameters")?;
    let common = Common {
        parameters,
        constants: constants_arg(a)?,
        changes: vec![],
        y0: None,
        t0: a.f64("t0")?,
        lanes: 1,
        args: SimArgs::of(a)?,
    };
    let r = common.run(m, &times, &sel)?;
    let c: Vec<[f64; 1]> = r.consts.iter().map(|&v| [v]).collect();
    let seeds: Vec<Vec<[f64; 1]>> = weights.iter().map(|row| row.iter().map(|&w| [w]).collect()).collect();
    let loss = |v: &[Vec<[f64; 1]>]| {
        let l: f64 = v.iter().zip(&seeds).flat_map(|(v, w)| v.iter().zip(w)).map(|(v, w)| v[0] * w[0]).sum();
        ([l], seeds.clone())
    };
    let g = m.compiled.gradient::<1>(Some(&c), &times, &r.reg, &r.o, adjoint, &loss).map_err(without_lane)?;
    let values: Vec<f64> = g.values.iter().flatten().map(|v| v[0]).collect();
    let grad: Vec<f64> = r.which.iter().map(|&i| g.grad[i][0]).collect();
    Ok(Value::Tuple(vec![Value::matrix(times.len(), sel.len(), values)?, Value::vec_f64(grad)]))
}

/// `(output, time)` pairs.
fn rows_of(v: &Value) -> Option<Vec<(String, f64)>> {
    as_list(v)?
        .iter()
        .map(|r| match as_list(r)? {
            [o, Value::Float(t)] => Some((as_str(o)?.to_string(), *t)),
            _ => None,
        })
        .collect()
}

pub(crate) fn design_rows(m: &PktModel, a: &Args) -> Result<Value, Failure> {
    let rows = a.need("rows", rows_of)?;
    let common = common_of(a)?;
    let log_parameters = a.bool("log_parameters")?;
    let fold_change = a.opt_f64("fold_change")?;
    let log_values = a.bool("log_values")?;
    let floor = a.f64("floor")?;
    let np = common.parameters.len();
    let n = rows.len();
        if floor.is_nan() {
            return Err(input("floor is NaN"));
        }
        if let Some(t) = fold_change {
            finite(t, "fold_change")?;
        }
        // the outputs (first-seen order) and the sorted distinct times, the reference time among them
        let mut outs: Vec<String> = Vec::new();
        let mut times: Vec<f64> = Vec::new();
        for (k, (o, t)) in rows.iter().enumerate() {
            finite(*t, &format!("rows[{k}] time"))?;
            if !outs.contains(o) {
                outs.push(o.clone());
            }
            times.push(*t);
        }
        times.extend(fold_change);
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        times.dedup();
        let r = common.run(m, &times, &outs)?;
        let scale = common.scale(&r, log_parameters)?;
        let j = common.jacobian(m, &r, &times)?;
        let ti = |t: f64| times.binary_search_by(|x| x.partial_cmp(&t).unwrap()).expect("a time of the rows");
        let mut values = Vec::with_capacity(n);
        let mut jac = Vec::with_capacity(n * np);
        let mut dv = vec![0.0; np];
        for (o, t) in &rows {
            let s = outs.iter().position(|x| x == o).expect("an output of the rows");
            let a = ti(*t);
            let y = j.values[a][s];
            let dy = j.row(a, s);
            let mut v = y;
            dv.copy_from_slice(dy);
            if let Some(tr) = fold_change {
                let b = ti(tr);
                let yr = j.values[b][s];
                let dyr = j.row(b, s);
                v = y / yr;
                for k in 0..np {
                    dv[k] = (dy[k] - v * dyr[k]) / yr;
                }
            }
            if log_values {
                if v > floor {
                    for x in dv.iter_mut() {
                        *x /= v;
                    }
                    v = v.ln();
                } else {
                    dv.iter_mut().for_each(|x| *x = 0.0);
                    v = floor.ln();
                }
            }
            values.push(v);
            jac.extend(dv.iter().zip(&scale).map(|(x, s)| x * s));
        }
    Ok(Value::Tuple(vec![Value::vec_f64(values), Value::matrix(n, np, jac)?]))
}

pub(crate) fn laplace_draws(h: &PktProblem, a: &Args) -> Result<Value, Failure> {
    let x = a.vec("x")?;
    let o = SimArgs::of(a)?.options()?;
    let lo = laplace_options(a)?;
    let (n, seed, bounded) = (a.usize("n")?, a.u64("seed")?, a.bool("bounded")?);
    let p = &h.problem;
    let nx = p.n_x();
    let l = laplace_with(p, &x, &o, &lo)?;
    let lower: Vec<f64> = p.est.iter().map(|&i| p.params[i].lower).collect();
    let upper: Vec<f64> = p.est.iter().map(|&i| p.params[i].upper).collect();
    let bounds = bounded.then_some((lower.as_slice(), upper.as_slice()));
    let d = pktcore::bands::laplace_draws(&l, n, seed, bounds)?;
    let mut out = Dict::new();
    let rows = d.x.len();
    out.set("x", Value::matrix(rows, nx, d.x.concat())?);
    out.set("tried", Value::uint(d.tried));
    out.set("undetermined", Value::uints(&d.undetermined));
    Ok(out.value())
}

fn triple(lo: Vec<f64>, mid: Vec<f64>, hi: Vec<f64>) -> Value {
    Value::Tuple(vec![Value::vec_f64(lo), Value::vec_f64(mid), Value::vec_f64(hi)])
}

pub(crate) fn delta_band(a: &Args) -> Result<Value, Failure> {
    let (y, jac, cov) = (a.vec("y")?, a.rows("jac")?, a.rows("cov")?);
    let k = jac.first().map_or(0, Vec::len);
    if cov.len() != k || cov.iter().any(|r| r.len() != k) {
        let cols = cov.first().map_or(0, Vec::len);
        return Err(input(format!("a covariance of {} x {cols} does not match a jacobian of {k} columns", cov.len())));
    }
    let (lo, mid, hi) = pktcore::bands::delta_band(&y, &jac, &cov.concat(), a.f64("level")?, a.bool("log_state")?)?;
    Ok(triple(lo, mid, hi))
}

pub(crate) fn percentile_band(a: &Args) -> Result<Value, Failure> {
    let (lo, mid, hi) = pktcore::bands::percentile_band(&a.rows("curves")?, a.f64("level")?)?;
    Ok(triple(lo, mid, hi))
}
