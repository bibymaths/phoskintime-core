//! Trajectory sensitivities, design rows, Laplace draws and bands (B4): `Model.sensitivities`,
//! `Model.design_rows` (methods of `Model`, PyO3's `multiple-pymethods`), `Problem.laplace_draws` (a method of
//! `Problem`), and the module functions `delta_band` and `percentile_band` (`pktcore::bands`).
//!
//! The derivatives are the core's forward sensitivities ([`Compiled::jacobian_flat_changes`]): the exact derivative
//! of the Runge-Kutta discretisation, one forward run and one tangent sweep per lane width of parameters, with timed
//! changes and a start state as `Model.simulate` takes them. Their values are `Model.simulate`'s bits.

use crate::common::{matrix, py_err, Real1, Real2, SimArgs};
use crate::model::{finite, without_lane, Change, Loaded, PyModel, Values};
use crate::problem::PyProblem;
use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pktcore::laplace::{laplace_with, LaplaceOptions, NoiseFisher, DEFAULT_RANK_TOLERANCE};
use pktcore::sens::FlatJacobian;
use pktcore::{CoreError, StepControl};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn input(msg: String) -> CoreError {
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
    fn run(&self, m: &Loaded, times: &[f64], sel: &[String]) -> Result<Run, CoreError> {
        let (o, reg) = m.run_settings(&self.args, self.t0, StepControl::default(), times, sel)?;
        let consts: Vec<f64> = match m.consts(self.constants.as_deref())? {
            Some(c) => c.into_iter().map(|v| v[0]).collect(),
            None => m.compiled.const_default.clone(),
        };
        let mut which = Vec::with_capacity(self.parameters.len());
        for p in &self.parameters {
            let i = *m.constants.get(p).ok_or_else(|| input(format!("unknown parameter '{p}' (not a constant of the model)")))?;
            if which.contains(&i) {
                return Err(input(format!("parameter '{p}' given twice")));
            }
            which.push(i);
        }
        let y0 = match &self.y0 {
            None => None,
            Some(y) => Some(m.states_in(y, "y0")?),
        };
        Ok(Run { consts, changes: m.changes(&self.changes)?, y0, which, reg, o })
    }

    fn jacobian(&self, m: &Loaded, r: &Run, times: &[f64]) -> Result<FlatJacobian, CoreError> {
        let c = &m.compiled;
        let f = match self.lanes {
            1 => Compiled::jacobian_flat_changes::<1>,
            2 => Compiled::jacobian_flat_changes::<2>,
            4 => Compiled::jacobian_flat_changes::<4>,
            8 => Compiled::jacobian_flat_changes::<8>,
            n => return Err(input(format!("lanes must be 1, 2, 4 or 8, got {n}"))),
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
                    Err(input(format!("log_parameters: parameter '{name}' = {v} is not positive")))
                }
            })
            .collect()
    }
}

use pktcore::Compiled;

#[pymethods]
impl PyModel {
    /// Outputs and their derivatives with respect to `parameters` (constant ids): `(values, jac)`, values
    /// `(len(times), len(selections))` (the bits of `simulate` with the same arguments) and jac
    /// `(len(times), len(selections), len(parameters))`, `jac[t, s, k] = d values[t, s] / d parameters[k]`
    /// (`log_parameters=True`: d / d ln θ_k = θ_k d / d θ_k).
    ///
    /// `constants`, `changes`, `y0`, `selections`, `t0` and the solver settings are those of `simulate` (selections
    /// default to the states; a reaction rate is refused). A timed change sets a constant to a value that does not
    /// depend on the parameters: a changed parameter's derivative after its change comes from before it. Forward
    /// sensitivities (the exact derivative of the Runge-Kutta discretisation; BDF with changes or `y0`, and Radau5 /
    /// LSODA, are refused by name), `lanes` (1, 2, 4, 8) parameters per tangent sweep.
    #[pyo3(signature = (times, parameters, *, selections=None, constants=None, changes=Vec::new(), y0=None, t0=0.0,
                        log_parameters=false, lanes=4, rtol=None, atol=None, method=None, max_steps=None))]
    #[allow(clippy::too_many_arguments)]
    fn sensitivities<'py>(
        &self,
        py: Python<'py>,
        times: Real1,
        parameters: Vec<String>,
        selections: Option<Vec<String>>,
        constants: Option<Values>,
        changes: Vec<Change>,
        y0: Option<Real1>,
        t0: f64,
        log_parameters: bool,
        lanes: usize,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray3<f64>>)> {
        let m = &self.loaded;
        let times = times.0;
        let sel = selections.unwrap_or_else(|| m.state_ids());
        let common = Common {
            parameters,
            constants: constants.map(|v| v.0),
            changes: changes.into_iter().map(|Change(t, v)| (t, v.0)).collect(),
            y0: y0.map(|v| v.0),
            t0,
            lanes,
            args: SimArgs { rtol, atol, method, max_steps, newton_tol: None },
        };
        let np = common.parameters.len();
        let (values, d) = py
            .detach(|| {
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
                Ok((values, d))
            })
            .map_err(py_err)?;
        let shape = (times.len(), sel.len(), np);
        let jac = Array3::from_shape_vec(shape, d)
            .map_err(|e| crate::exceptions::InputError::new_err(format!("internal: jac of shape {shape:?}: {e}")))?;
        Ok((matrix(py, times.len(), sel.len(), values)?, jac.into_pyarray(py)))
    }

    /// Values and derivatives of design rows: `rows` is a sequence of `(output, time)` (an output is any selection of
    /// `simulate`, not a reaction rate; times not before `t0`, in any order); returns `(values (n_rows,), jac (n_rows,
    /// len(parameters)))`. One call is one condition: its `constants`, `changes` and `y0` as in `sensitivities`; a
    /// design over several conditions is one call per condition, the rows stacked.
    ///
    /// Each row's value is built from the output y at its time: with `fold_change=t_ref`, `y(t) / y(t_ref)` of the same
    /// output (derivative by the quotient rule); with `log_values`, `ln(max(v, floor))` (derivative `dv / v`, and 0
    /// where the floor holds, as NumPy's `log(maximum(v, floor))` differentiated). `log_parameters` (the default):
    /// columns are d / d ln θ (every parameter positive), as PhosKinTime's design differences in ln θ.
    #[pyo3(signature = (rows, parameters, *, constants=None, changes=Vec::new(), y0=None, t0=0.0, log_parameters=true,
                        fold_change=None, log_values=false, floor=0.0, lanes=4, rtol=None, atol=None, method=None,
                        max_steps=None))]
    #[allow(clippy::too_many_arguments)]
    fn design_rows<'py>(
        &self,
        py: Python<'py>,
        rows: Vec<(String, f64)>,
        parameters: Vec<String>,
        constants: Option<Values>,
        changes: Vec<Change>,
        y0: Option<Real1>,
        t0: f64,
        log_parameters: bool,
        fold_change: Option<f64>,
        log_values: bool,
        floor: f64,
        lanes: usize,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let m = &self.loaded;
        let common = Common {
            parameters,
            constants: constants.map(|v| v.0),
            changes: changes.into_iter().map(|Change(t, v)| (t, v.0)).collect(),
            y0: y0.map(|v| v.0),
            t0,
            lanes,
            args: SimArgs { rtol, atol, method, max_steps, newton_tol: None },
        };
        let np = common.parameters.len();
        let n = rows.len();
        let (values, jac) = py
            .detach(|| {
                if floor.is_nan() {
                    return Err(input("floor is NaN".into()));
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
                Ok((values, jac))
            })
            .map_err(py_err)?;
        Ok((values.into_pyarray(py), matrix(py, n, np, jac)?))
    }
}

#[pymethods]
impl PyProblem {
    /// `n` draws from the Laplace approximation at x (`pktcore::bands::laplace_draws`, stream `seed`), on the
    /// parameter scales: a dict with `x` `(n, n_x)`, `tried` (draws made; more than n when `bounded` rejects some)
    /// and `undetermined` (indices of the parameters with weight in a direction the data and priors do not
    /// determine: the draws have no spread along it). `bounded`: keep only draws inside the problem's bounds (at most
    /// `100 n + 1000` tries, else an `InputError` saying how many were inside). Raises `InputError` at a point with
    /// negative curvature. `rank_tolerance`, `noise` and the solver settings are `laplace`'s.
    #[pyo3(signature = (x, n, *, seed=0, bounded=true, rank_tolerance=DEFAULT_RANK_TOLERANCE, noise="exact", rtol=None,
                        atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn laplace_draws<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        n: usize,
        seed: u64,
        bounded: bool,
        rank_tolerance: f64,
        noise: &str,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let noise = NoiseFisher::from_name(noise)
            .ok_or_else(|| py_err(input(format!("noise must be 'exact' or 'mean', not '{noise}'"))))?;
        let lo = LaplaceOptions { rank_tolerance, noise };
        let p = &self.problem;
        let nx = p.n_x();
        let d = py
            .detach(|| {
                let l = laplace_with(p, &x, &o, &lo)?;
                let lower: Vec<f64> = p.est.iter().map(|&i| p.params[i].lower).collect();
                let upper: Vec<f64> = p.est.iter().map(|&i| p.params[i].upper).collect();
                let bounds = bounded.then_some((lower.as_slice(), upper.as_slice()));
                pktcore::bands::laplace_draws(&l, n, seed, bounds)
            })
            .map_err(py_err)?;
        let out = PyDict::new(py);
        let rows = d.x.len();
        out.set_item("x", matrix(py, rows, nx, d.x.concat())?)?;
        out.set_item("tried", d.tried)?;
        out.set_item("undetermined", d.undetermined)?;
        Ok(out)
    }
}

/// Method B's band of one curve (`pktcore::bands::delta_band`, PhosKinTime's `sim/bands.py:delta_band`):
/// `(low, y, high)` from `y` `(nt,)`, its sensitivities `jac` `(nt, k)` and the covariance `cov` `(k, k)` of the
/// same coordinates; `sd = sqrt(row cov row')` (0 where not positive, NaN where a row or y is not finite), the band
/// `y ± z sd` or, with `log_state` where y > 0, `y exp(± z sd / y)`; z the two-sided normal quantile of `level`.
#[pyfunction]
#[pyo3(signature = (y, jac, cov, *, level=pktcore::bands::LEVEL, log_state=true))]
fn delta_band<'py>(
    py: Python<'py>,
    y: Real1,
    jac: Real2,
    cov: Real2,
    level: f64,
    log_state: bool,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let (y, jac, cov) = (y.0, jac.0, cov.0);
    let k = jac.first().map_or(0, Vec::len);
    if cov.len() != k || cov.iter().any(|r| r.len() != k) {
        let cols = cov.first().map_or(0, Vec::len);
        return Err(py_err(input(format!("a covariance of {} x {cols} does not match a jacobian of {k} columns", cov.len()))));
    }
    let (lo, mid, hi) =
        py.detach(|| pktcore::bands::delta_band(&y, &jac, &cov.concat(), level, log_state)).map_err(py_err)?;
    Ok((lo.into_pyarray(py), mid.into_pyarray(py), hi.into_pyarray(py)))
}

/// Method A's band (`pktcore::bands::percentile_band`, PhosKinTime's `sim/bands.py:percentile_band`): per time the
/// percentiles `50 (1 - level)`, 50, `50 (1 + level)` of the finite values of `curves` `(m, nt)` (NumPy's linear
/// `nanpercentile`), NaN where fewer than two curves are finite: `(low, median, high)`.
#[pyfunction]
#[pyo3(signature = (curves, *, level=pktcore::bands::LEVEL))]
fn percentile_band<'py>(
    py: Python<'py>,
    curves: Real2,
    level: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let curves = curves.0;
    let (lo, mid, hi) = py.detach(|| pktcore::bands::percentile_band(&curves, level)).map_err(py_err)?;
    Ok((lo.into_pyarray(py), mid.into_pyarray(py), hi.into_pyarray(py)))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(delta_band, m)?)?;
    m.add_function(wrap_pyfunction!(percentile_band, m)?)?;
    Ok(())
}
