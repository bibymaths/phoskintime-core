//! The Laplace approximation and the posterior document (methods of `Problem`).

use crate::common::{matrix, py_err, Real1, Real2, SimArgs};
use crate::problem::PyProblem;
use numpy::IntoPyArray;
use pktcore::laplace::{laplace, DEFAULT_RANK_TOLERANCE};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pymethods]
impl PyProblem {
    /// Fisher information and the Laplace approximation at x (`pktcore::laplace`): a dict with `x`, `cost`,
    /// `fisher` and `precision` (n x n), `eigenvalues`, `rank`, `rank_tolerance`, `covariance` (n x n), `factor`
    /// (n x rank, `covariance = factor @ factor.T`), `sd`, `undetermined`, `negative_curvature`, `n_negative`,
    /// `at_bound`, `free`, `free_eigenvalues`, `free_rank`, `free_negative`, `free_undetermined`,
    /// `free_determined`.
    #[pyo3(signature = (x, *, rank_tolerance=DEFAULT_RANK_TOLERANCE, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn laplace<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        rank_tolerance: f64,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let p = &self.problem;
        let l = py.detach(|| laplace(p, &x, &o, rank_tolerance)).map_err(py_err)?;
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
    /// square roots of its diagonal; the core's own curvature then refuses nothing.
    #[pyo3(signature = (x, *, opid="core", sid="laplace", rank_tolerance=DEFAULT_RANK_TOLERANCE, covariance=None,
                        rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn posterior_json<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        opid: &str,
        sid: &str,
        rank_tolerance: f64,
        covariance: Option<Real2>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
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
                let mut l = laplace(p, &x, &o, rank_tolerance)?;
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

/// Nothing to add to the module: the methods above are part of `Problem`.
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
