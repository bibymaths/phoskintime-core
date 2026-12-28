//! The Laplace approximation, the posterior document and the batched log density (methods of `Problem`).

use crate::common::{matrix, py_err, Cancelled, Control, Real1, Real2, SimArgs};
use crate::problem::PyProblem;
use numpy::{IntoPyArray, PyArray1};
use pktcore::density::{log_density_with, DensityHook, DensityOptions, DensityValue};
use pktcore::laplace::{laplace_with, LaplaceOptions, NoiseFisher, DEFAULT_RANK_TOLERANCE};
use pktcore::{CoreError, StepControl};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Mutex;

/// The [`LaplaceOptions`] of the keyword arguments.
fn laplace_options(rank_tolerance: f64, noise: &str) -> Result<LaplaceOptions, CoreError> {
    let noise = NoiseFisher::from_name(noise)
        .ok_or_else(|| CoreError::Input(format!("noise must be 'exact' or 'mean', not '{noise}'")))?;
    Ok(LaplaceOptions { rank_tolerance, noise })
}

#[pymethods]
impl PyProblem {
    /// Fisher information and the Laplace approximation at x (`pktcore::laplace`): a dict with `x`, `cost`,
    /// `fisher` and `precision` (n x n), `eigenvalues`, `rank`, `rank_tolerance`, `covariance` (n x n), `factor`
    /// (n x rank, `covariance = factor @ factor.T`), `sd`, `undetermined`, `negative_curvature`, `n_negative`,
    /// `at_bound`, `free`, `free_eigenvalues`, `free_rank`, `free_negative`, `free_undetermined`,
    /// `free_determined`. `noise`: the Fisher information of a noise that varies with x (`pktcore::laplace`
    /// module docs): `"exact"` (the default) the mean's and the variance's terms, `"mean"` the mean's alone; a
    /// problem whose noise does not vary has the same result with either.
    #[pyo3(signature = (x, *, rank_tolerance=DEFAULT_RANK_TOLERANCE, noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn laplace<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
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
        let lo = laplace_options(rank_tolerance, noise).map_err(py_err)?;
        let p = &self.problem;
        let l = py.detach(|| laplace_with(p, &x, &o, &lo)).map_err(py_err)?;
        let n = p.n_x();
        let d = PyDict::new(py);
        d.set_item("free_determined", l.free_determined())?;
        d.set_item("x", l.x.into_pyarray(py))?;
        d.set_item("cost", l.cost)?;
        d.set_item("fisher", matrix(py, n, n, l.fisher)?)?;
        d.set_item("precision", matrix(py, n, n, l.precision)?)?;
        d.set_item("eigenvalues", l.eigenvalues.into_pyarray(py))?;
        d.set_item("rank", l.rank)?;
        d.set_item("rank_tolerance", l.rank_tolerance)?;
        d.set_item("covariance", matrix(py, n, n, l.covariance)?)?;
        d.set_item("factor", matrix(py, n, l.rank, l.factor)?)?;
        d.set_item("sd", l.sd.into_pyarray(py))?;
        d.set_item("undetermined", l.undetermined.into_pyarray(py))?;
        d.set_item("negative_curvature", l.negative_curvature.into_pyarray(py))?;
        d.set_item("n_negative", l.n_negative)?;
        d.set_item("at_bound", l.at_bound.into_pyarray(py))?;
        d.set_item("free", l.free.into_pyarray(py))?;
        d.set_item("free_eigenvalues", l.free_eigenvalues.into_pyarray(py))?;
        d.set_item("free_rank", l.free_rank)?;
        d.set_item("free_negative", l.free_negative)?;
        d.set_item("free_undetermined", l.free_undetermined.into_pyarray(py))?;
        Ok(d)
    }

    // The document's keys match sbmlsim 0.84.0 (MIT) `fit/posterior.py:ParameterPosterior.to_dict`, by way of
    // `pktcore::bands::posterior_json`; reimplemented from reading its Python source.
    /// The Laplace posterior at x as sbmlsim writes it (`posterior.json`: `pktcore::bands::posterior_json`), as a
    /// dict: values and bounds in the model's units, the covariance on the parameter scale. Raises `InputError`
    /// for a direction the data and priors do not determine or negative curvature (naming the parameters).
    /// `covariance` (n x n, finite): the document of that covariance in place of the core's own (the inverse of a
    /// precision the caller built, e.g. from a Fisher information given; symmetrised as the core's), its sd the
    /// square roots of its diagonal; the core's own curvature then refuses nothing. `noise` as in `laplace`.
    #[pyo3(signature = (x, *, opid="core", sid="laplace", rank_tolerance=DEFAULT_RANK_TOLERANCE, covariance=None,
                        noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn posterior_json<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        opid: &str,
        sid: &str,
        rank_tolerance: f64,
        covariance: Option<Real2>,
        noise: &str,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let lo = laplace_options(rank_tolerance, noise).map_err(py_err)?;
        let p = &self.problem;
        let n = p.n_x();
        let given = match covariance {
            None => None,
            Some(Real2(rows)) => {
                if rows.len() != n || rows.iter().any(|r| r.len() != n) {
                    let cols = rows.first().map_or(0, Vec::len);
                    return Err(py_err(pktcore::CoreError::Input(format!(
                        "a covariance of {} x {cols}, the problem estimates {n} parameters",
                        rows.len()
                    ))));
                }
                let c: Vec<f64> = rows.concat();
                if c.iter().any(|v| !v.is_finite()) {
                    return Err(py_err(pktcore::CoreError::Input("a covariance given has a value which is not finite".into())));
                }
                Some(c)
            }
        };
        let (opid, sid) = (opid.to_string(), sid.to_string());
        let v = py
            .detach(|| {
                let mut l = laplace_with(p, &x, &o, &lo)?;
                if let Some(c) = given {
                    l.sd = (0..n).map(|k| c[k * n + k].sqrt()).collect();
                    l.covariance = c;
                    l.undetermined = vec![false; n];
                    l.negative_curvature = vec![false; n];
                    l.n_negative = 0;
                }
                pktcore::bands::posterior_json(p, &l, &opid, &sid)
            })
            .map_err(py_err)?;
        py.import("json")?.call_method1("loads", (v.to_string(),))
    }
}

/// The callbacks of `log_density` on a [`Control`]: the first exception of a callable (or [`Cancelled`]) is kept
/// and ends the call.
struct Hook {
    control: Control,
    error: Mutex<Option<PyErr>>,
}

impl Hook {
    /// Whether the call goes on after `call`.
    fn run(&self, call: impl FnOnce(&Control) -> PyResult<()>) -> bool {
        if self.error.lock().unwrap().is_some() {
            return false;
        }
        // not under the lock: the callable takes the GIL
        match call(&self.control) {
            Ok(()) => true,
            Err(e) => {
                self.error.lock().unwrap().get_or_insert(e);
                false
            }
        }
    }
}

impl DensityHook for Hook {
    fn cancelled(&self) -> bool {
        !self.run(Control::check)
    }

    fn points_done(&self, done: usize, total: usize) -> bool {
        self.run(|c| c.progress(done, total))
    }
}

#[pymethods]
impl PyProblem {
    /// The log density of the posterior at every row of `xs` (`(n, n_x)`, on the parameter scales): an array of
    /// n (`pktcore::density`). `value`: `"nll"` (the default) is `-nll` of `evaluate`, the log density with every
    /// normalising constant; `"cost"` is `-cost` (minus `½ Σ r²`, PhosKinTime's objective; `-nll` plus a constant).
    /// A row is `-inf` where a value is not finite, where it is outside the bounds (unless `bounds=False`), where
    /// a simulation fails or where the value is not finite; the other rows are unaffected. The rows run in batches
    /// of `lanes` (1, 2, 4, 8; 0, the default: batches of 8 when every thread gets one, the rest one by one,
    /// `pktcore::density::AUTO_LANES`) on `threads` threads (0: every core). `step_control="shared"` (the default) gives
    /// a batch one step size (a row then depends on its batch; with `lanes=0` the batches depend on the thread
    /// count); with `"per_lane"` every row is `evaluate` of that row alone, bit for bit, for any lanes and threads. `progress(done, total)` is called
    /// after each batch (from the threads, one at a time, `done` increasing), `cancel()` before each: a true value
    /// raises `phoskintime_core.Cancelled`; an exception of either is raised. The GIL is released meanwhile. For
    /// zeus: `EnsembleSampler(..., log_density_function, vectorize=True)` with `lambda xs: problem.log_density(xs)`.
    #[pyo3(signature = (xs, *, value="nll", bounds=true, threads=0, lanes=0, step_control="shared", progress=None,
                        cancel=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn log_density<'py>(
        &self,
        py: Python<'py>,
        xs: Real2,
        value: &str,
        bounds: bool,
        threads: usize,
        lanes: usize,
        step_control: &str,
        progress: Option<Py<PyAny>>,
        cancel: Option<Py<PyAny>>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let mut sim = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        sim.step_control = StepControl::from_name(step_control).ok_or_else(|| {
            py_err(CoreError::Input(format!("step_control must be 'per_lane' or 'shared', not '{step_control}'")))
        })?;
        let value = DensityValue::from_name(value)
            .ok_or_else(|| py_err(CoreError::Input(format!("value must be 'nll' or 'cost', not '{value}'"))))?;
        let o = DensityOptions { sim, lanes, threads, value, bounds };
        let hook = Hook { control: Control::new(py, progress, cancel)?, error: Mutex::new(None) };
        let p = &self.problem;
        let xs = xs.0;
        let r = py.detach(|| log_density_with(p, &xs, &o, &hook)).map_err(py_err)?;
        if let Some(e) = hook.error.into_inner().unwrap() {
            return Err(e);
        }
        let r = r.ok_or_else(|| Cancelled::new_err("cancelled"))?;
        Ok(r.into_pyarray(py))
    }
}

/// Nothing to add to the module: the methods above are part of `Problem`.
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
