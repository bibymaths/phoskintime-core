//! The `Problem` class: loading, its properties, residuals, objective terms, the Jacobian and trajectories. Its
//! fits are in `fit`, its Laplace approximation in `laplace`; here also the plain-Rust part of these calls.

use crate::common::{check_x, exceptions, matrix, py_err, Real1, SimArgs};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pktcore::problem::{Problem, Scale};
use pktcore::{CoreError, SimOptions};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyPermissionError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::{Component, Path, PathBuf};

/// The scale name of a parameter: `lin`, `log` (natural) or `log10`.
pub fn scale_name(s: Scale) -> &'static str {
    match s {
        Scale::Lin => "lin",
        Scale::Log => "log",
        Scale::Log10 => "log10",
    }
}

/// Per estimated parameter (x order), its `lower`, `upper` and `nominal` as the problem document `text` gives them
/// (linear values). `p` must be the problem loaded from `text`.
pub fn linear_table(p: &Problem, text: &str) -> Result<Vec<[f64; 3]>, CoreError> {
    let v: serde_json::Value = serde_json::from_str(text).map_err(|e| CoreError::Invalid(format!("problem JSON: {e}")))?;
    let rows = v["parameters"].as_array().ok_or_else(|| CoreError::Invalid("problem JSON: no parameters".into()))?;
    if rows.len() != p.params.len() {
        return Err(CoreError::Invalid("problem JSON: the parameter table changed".into()));
    }
    p.est
        .iter()
        .map(|&i| {
            let f = |k: &str| {
                rows[i][k].as_f64().ok_or_else(|| CoreError::Invalid(format!("parameter '{}': {k} is not a number", p.params[i].id)))
            };
            Ok([f("lower")?, f("upper")?, f("nominal")?])
        })
        .collect()
}

/// The registers of output names: a symbol of the model (state, constant, discrete variable, assignment, reaction,
/// `__d_<state>`) or, when no symbol has the name, an observable id of the problem.
pub fn selection_registers(p: &Problem, names: &[String]) -> Result<Vec<u32>, CoreError> {
    names
        .iter()
        .map(|n| {
            if let Some(r) = p.compiled.reg_of(n) {
                return Ok(r);
            }
            if let Some(i) = p.observable_ids().iter().position(|o| o == n) {
                if let Some(r) = p.compiled.reg_of(&format!("__obs{i}")) {
                    return Ok(r);
                }
            }
            Err(CoreError::Input(format!(
                "unknown selection '{n}' (a state, constant, assignment, reaction or observable id)"
            )))
        })
        .collect()
}

/// The trajectories of one experiment.
#[derive(Debug, Clone)]
pub struct Trajectory {
    /// index into [`Problem::experiments`]
    pub experiment: usize,
    /// its simulation condition (None without conditions)
    pub condition: Option<String>,
    /// its pre-equilibration condition
    pub preequilibration_condition: Option<String>,
    /// output times
    pub times: Vec<f64>,
    /// row-major `times.len() x selections`: `values[t * k + j]` is selection `j` at time `t`
    pub values: Vec<f64>,
}

/// Simulate experiments of `p` at x (one lane each): the selections at `times` (None: the experiment's own
/// times, its measurement times and t0), each experiment with its condition's constants and pre-equilibration,
/// as [`Problem::evaluate`] runs it. `experiments` None: all, in order.
pub fn simulate(
    p: &Problem,
    x: &[f64],
    selections: &[String],
    times: Option<&[f64]>,
    experiments: Option<&[usize]>,
    o: &SimOptions,
) -> Result<Vec<Trajectory>, CoreError> {
    check_x(p, x, "x")?;
    if let Some(t) = times {
        // the solver's own check (sorted, not before t0) lets NaN and infinities through
        if let Some((i, v)) = t.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(CoreError::Input(format!("output time times[{i}] = {v:?} is not finite")));
        }
    }
    let sel = selection_registers(p, selections)?;
    let all: Vec<usize> = (0..p.experiments.len()).collect();
    let which = experiments.unwrap_or(&all);
    if let Some(&e) = which.iter().find(|&&e| e >= p.experiments.len()) {
        return Err(CoreError::Input(format!("experiment {e} does not exist (the problem has {})", p.experiments.len())));
    }
    let mut out = Vec::with_capacity(which.len());
    for &e in which {
        let ex = &p.experiments[e];
        let t: Vec<f64> = times.map(<[f64]>::to_vec).unwrap_or_else(|| ex.times.clone());
        let c: Vec<[f64; 1]> = p.experiment_constants(e, x).iter().map(|&v| [v]).collect();
        // the options `Problem::evaluate` gives experiment e: the problem's t0 and the experiment's pre-equilibration
        let eo = SimOptions { t0: p.t0, preequilibration: ex.preequilibration.clone(), ..o.clone() };
        let r = p.compiled.simulate::<1>(Some(&c), &t, &sel, &eo)?;
        if let Some(err) = &r.lane_errors[0] {
            // as `Problem::evaluate` reports a failed lane (one lane: the solver returns its error instead)
            return Err(CoreError::SolveFailed { lane: Some(0), reason: err.clone(), time: 0.0 });
        }
        let values = r.values.iter().flat_map(|row| row.iter().map(|v| v[0])).collect();
        out.push(Trajectory {
            experiment: e,
            condition: ex.condition.clone(),
            preequilibration_condition: ex.preequilibration_condition.clone(),
            times: t,
            values,
        });
    }
    Ok(out)
}

/// The folder of a PEtab v1 problem given as its `problem.yaml` or as the folder itself, written as Python's
/// `str(Path(folder))` writes it (the document records it): no `.` components, no repeated or trailing separators.
fn petab_dir(path: &Path) -> PyResult<String> {
    let dir = if path.is_dir() {
        path
    } else {
        if !path.is_file() {
            return Err(PyFileNotFoundError::new_err(format!("{}: no such PEtab problem", path.display())));
        }
        if path.file_name().is_none_or(|n| n != "problem.yaml") {
            return Err(exceptions::InputError::new_err(format!(
                "input: a PEtab v1 problem is its problem.yaml or the folder that holds it, not {}",
                path.display()
            )));
        }
        path.parent().unwrap_or(Path::new(""))
    };
    let clean: PathBuf = dir.components().filter(|c| *c != Component::CurDir).collect();
    match clean.to_str() {
        Some("") => Ok(".".into()),
        Some(s) => Ok(s.into()),
        None => Err(exceptions::InputError::new_err("input: the path is not valid UTF-8")),
    }
}

/// `(residuals, jacobian)` as NumPy arrays.
type ResidualsJacobian<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// A loaded estimation problem (`phoskintime-core-problem/1`): the compiled model, the parameter table, the
/// experiments and the measurements. Immutable; safe to share between threads.
#[pyclass(frozen, name = "Problem", module = "phoskintime_core._core")]
pub struct PyProblem {
    pub(crate) problem: Problem,
    /// the problem document (pickling)
    source: String,
    /// per estimated parameter (x order): lower, upper and nominal as the document gives them (linear values)
    linear: Vec<[f64; 3]>,
}

impl PyProblem {
    fn new(text: String) -> Result<Self, pktcore::CoreError> {
        let problem = Problem::from_json(&text)?;
        let linear = linear_table(&problem, &text)?;
        Ok(PyProblem { problem, source: text, linear })
    }

    fn x_from(&self, x: Real1, what: &str) -> PyResult<Vec<f64>> {
        let v = x.0;
        if v.len() != self.problem.n_x() {
            return Err(exceptions::InputError::new_err(format!(
                "input: {what} has {} values, the problem estimates {}",
                v.len(),
                self.problem.n_x()
            )));
        }
        Ok(v)
    }
}

#[pymethods]
impl PyProblem {
    /// Load a problem from its JSON text (compiles the model; the GIL is released meanwhile).
    #[staticmethod]
    fn from_json(py: Python<'_>, text: String) -> PyResult<Self> {
        py.detach(|| PyProblem::new(text)).map_err(py_err)
    }

    /// Load a problem from a JSON file (a path or `os.PathLike`).
    #[staticmethod]
    fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let text = py.detach(|| std::fs::read_to_string(&path)).map_err(|e| {
            let msg = format!("{}: {e}", path.display());
            match e.kind() {
                std::io::ErrorKind::NotFound => PyFileNotFoundError::new_err(msg),
                std::io::ErrorKind::PermissionDenied => PyPermissionError::new_err(msg),
                _ => PyOSError::new_err(msg),
            }
        })?;
        Self::from_json(py, text)
    }

    /// Load a PEtab v1 problem with the native reader (crate `pkt-sbml`; no libsbml): `yaml_path` is its
    /// `problem.yaml`, or the folder that holds it. The problem document is the one the Python exporter
    /// (`petab_import.from_petab`) writes, byte for byte; what that document cannot express, or the reader does not
    /// cover, raises `UnsupportedError`.
    #[staticmethod]
    fn from_petab(py: Python<'_>, yaml_path: PathBuf) -> PyResult<Self> {
        let dir = petab_dir(&yaml_path)?;
        let text = py.detach(|| pkt_sbml::petab_json(&dir)).map_err(|e| match e {
            pkt_sbml::Error::Unsupported { .. } => exceptions::UnsupportedError::new_err(e.to_string()),
            pkt_sbml::Error::Invalid(_) | pkt_sbml::Error::NotValid { .. } => exceptions::InvalidError::new_err(e.to_string()),
        })?;
        Self::from_json(py, text)
    }

    /// Pickle as the problem document.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String,))> {
        Ok((slf.get_type().getattr("from_json")?, (slf.get().source.clone(),)))
    }

    /// The problem document's JSON text, as loaded.
    #[getter]
    fn json(&self) -> &str {
        &self.source
    }

    fn __repr__(&self) -> String {
        let p = &self.problem;
        format!(
            "Problem(n_x={}, n_residuals={}, n_measurements={}, experiments={}, states={})",
            p.n_x(),
            p.n_residuals(),
            p.n_measurements(),
            p.experiments.len(),
            p.compiled.n_states()
        )
    }

    /// Number of estimated parameters (the length of x).
    #[getter]
    fn n_x(&self) -> usize {
        self.problem.n_x()
    }

    /// Number of residuals: one per measurement, then the scale rows, then the prior rows (one per prior of an
    /// estimated parameter that has one, `pkt_problem::prior`; the correlated block's, one per estimated member).
    #[getter]
    fn n_residuals(&self) -> usize {
        self.problem.n_residuals()
    }

    /// Number of scale rows: one per measurement of an observable whose noise varies with x (after the data
    /// rows; `crates/pkt-problem`).
    #[getter]
    fn n_scale_rows(&self) -> usize {
        self.problem.n_scale_rows()
    }

    /// Number of measurements (the data rows, first among the residuals).
    #[getter]
    fn n_measurements(&self) -> usize {
        self.problem.n_measurements()
    }

    /// Ids of the estimated parameters, in the order of x.
    #[getter]
    fn parameter_ids(&self) -> Vec<String> {
        self.problem.est.iter().map(|&i| self.problem.params[i].id.clone()).collect()
    }

    /// Scale of each estimated parameter (`lin`, `log` = natural, `log10`), in the order of x.
    #[getter]
    fn parameter_scales(&self) -> Vec<&'static str> {
        self.problem.est.iter().map(|&i| scale_name(self.problem.params[i].scale)).collect()
    }

    /// Ids of every parameter of the table (estimated and fixed), in table order.
    #[getter]
    fn table_ids(&self) -> Vec<String> {
        self.problem.params.iter().map(|q| q.id.clone()).collect()
    }

    /// x at the nominal values (on the parameter scales).
    #[getter]
    fn x_nominal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.problem.x_nominal().into_pyarray(py)
    }

    /// (lower, upper) bounds of x, on the parameter scales.
    #[getter]
    fn bounds<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let (lo, hi) = self.problem.bounds();
        (lo.into_pyarray(py), hi.into_pyarray(py))
    }

    /// (lower, upper) bounds of the estimated parameters as the document gives them (linear values, PEtab's
    /// lowerBound / upperBound); `to_scale` of them is `bounds`, bit for bit.
    #[getter]
    fn bounds_linear<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>) {
        let lo: Vec<f64> = self.linear.iter().map(|v| v[0]).collect();
        let hi: Vec<f64> = self.linear.iter().map(|v| v[1]).collect();
        (lo.into_pyarray(py), hi.into_pyarray(py))
    }

    /// Nominal values of the estimated parameters as the document gives them (linear values); `to_scale` of them
    /// is `x_nominal`, bit for bit.
    #[getter]
    fn nominal_linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.linear.iter().map(|v| v[2]).collect::<Vec<f64>>().into_pyarray(py)
    }

    /// Linear values of the estimated parameters on their scales (x order): v, ln v or log10 v, with the core's
    /// functions (the ones the problem's bounds and nominal values are made with).
    #[pyo3(name = "to_scale")]
    fn scaled<'py>(&self, py: Python<'py>, values: Real1) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.x_from(values, "values")?;
        let p = &self.problem;
        Ok(p.est.iter().zip(&v).map(|(&i, &a)| p.params[i].scale.apply(a)).collect::<Vec<f64>>().into_pyarray(py))
    }

    /// x on the parameter scales to linear values: x, exp x or 10^x.
    #[pyo3(name = "from_scale")]
    fn unscaled<'py>(&self, py: Python<'py>, x: Real1) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let v = self.x_from(x, "x")?;
        let p = &self.problem;
        Ok(p.est.iter().zip(&v).map(|(&i, &a)| p.params[i].scale.unscale(a)).collect::<Vec<f64>>().into_pyarray(py))
    }

    /// Ids of the observables, in model order.
    #[getter]
    fn observable_ids(&self) -> Vec<String> {
        self.problem.observable_ids().to_vec()
    }

    /// Ids of the model's states, in model order (the default selections of `simulate`).
    #[getter]
    fn state_ids(&self) -> Vec<String> {
        self.problem.compiled.state_ids.clone()
    }

    /// Start time of every experiment.
    #[getter]
    fn t0(&self) -> f64 {
        self.problem.t0
    }

    /// The experiments: per experiment `condition`, `preequilibration_condition` (None when absent) and `times`
    /// (its measurement times and t0, sorted).
    #[getter]
    fn experiments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for ex in &self.problem.experiments {
            let d = PyDict::new(py);
            d.set_item("condition", ex.condition.clone())?;
            d.set_item("preequilibration_condition", ex.preequilibration_condition.clone())?;
            d.set_item("times", ex.times.clone().into_pyarray(py))?;
            out.append(d)?;
        }
        Ok(out)
    }

    /// The problem document's `reference` (PhosKinTime's objective values, when the importer found them), as
    /// Python objects; None when absent.
    #[getter]
    fn reference<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        match &self.problem.reference {
            None => Ok(None),
            Some(v) => Ok(Some(py.import("json")?.call_method1("loads", (v.to_string(),))?)),
        }
    }

    /// The residuals at x: `(T(y) - T(h)) / sigma` per measurement (document order), then the prior rows.
    #[pyo3(signature = (x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    fn residuals<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let p = &self.problem;
        let e = py
            .detach(|| {
                check_x(p, &x, "x")?;
                p.evaluate(&x, &o)
            })
            .map_err(py_err)?;
        Ok(e.residuals.into_pyarray(py))
    }

    /// The residuals and the objective terms at x: a dict with `residuals`, `data_cost` (½ Σ r² of the
    /// measurements), `prior_cost` (of the prior rows), `cost` (their sum), `nll` (the PEtab negative
    /// log-likelihood / posterior), `data_by_observable` (½ Σ r² per observable id) and `sigma` (the noise of
    /// each measurement, in measurement order).
    #[pyo3(signature = (x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let p = &self.problem;
        let e = py
            .detach(|| {
                check_x(p, &x, "x")?;
                p.evaluate(&x, &o)
            })
            .map_err(py_err)?;
        let d = PyDict::new(py);
        d.set_item("data_cost", e.data_cost)?;
        d.set_item("prior_cost", e.prior_cost)?;
        d.set_item("scale_cost", e.scale_cost)?;
        d.set_item("cost", e.cost())?;
        d.set_item("nll", e.nll)?;
        let by = PyDict::new(py);
        for (k, v) in p.observable_ids().iter().zip(&e.data_by_obs) {
            by.set_item(k, *v)?;
        }
        d.set_item("data_by_observable", by)?;
        d.set_item("residuals", e.residuals.into_pyarray(py))?;
        d.set_item("sigma", e.sigma.into_pyarray(py))?;
        Ok(d)
    }

    /// The Jacobian of the residuals at x, `(n_residuals, n_x)` row-major, from forward sensitivities (Runge-Kutta
    /// methods and `bdf`; `lsoda` and `radau` have none and raise).
    #[pyo3(signature = (x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    fn jacobian<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self.residuals_and_jacobian(py, x, rtol, atol, method, max_steps, newton_tol)?.1)
    }

    /// `(residuals, jacobian)` at x from one forward-sensitivity run (the residuals are `residuals(x)`'s, bit for
    /// bit).
    #[pyo3(signature = (x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    fn residuals_and_jacobian<'py>(
        &self,
        py: Python<'py>,
        x: Real1,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<ResidualsJacobian<'py>> {
        let x = x.0;
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let p = &self.problem;
        let (e, j) = py
            .detach(|| {
                check_x(p, &x, "x")?;
                p.jacobian_auto(&x, &o)
            })
            .map_err(py_err)?;
        let m = e.residuals.len();
        Ok((e.residuals.into_pyarray(py), matrix(py, m, p.n_x(), j)?))
    }

    /// Trajectories at x (default: the nominal x), one dict per experiment: `experiment` (its index),
    /// `condition`, `preequilibration_condition`, `times`, `selections` and `values` (`(len(times),
    /// len(selections))`). `selections`: model symbols (states, constants, assignments, reactions, `__d_<state>`) or
    /// observable ids; default the states. `times`: sorted, not before t0; default each experiment's own times.
    /// `experiments`: indices; default all.
    #[pyo3(signature = (x=None, *, selections=None, times=None, experiments=None, rtol=None, atol=None, method=None,
                        max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn simulate<'py>(
        &self,
        py: Python<'py>,
        x: Option<Real1>,
        selections: Option<Vec<String>>,
        times: Option<Real1>,
        experiments: Option<Vec<usize>>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyList>> {
        let p = &self.problem;
        let x = x.map(|v| v.0).unwrap_or_else(|| p.x_nominal());
        let sel = selections.unwrap_or_else(|| p.compiled.state_ids.clone());
        let times = times.map(|v| v.0);
        let o = SimArgs { rtol, atol, method, max_steps, newton_tol }.options().map_err(py_err)?;
        let trajs = py
            .detach(|| simulate(p, &x, &sel, times.as_deref(), experiments.as_deref(), &o))
            .map_err(py_err)?;
        let out = PyList::empty(py);
        for t in trajs {
            let d = PyDict::new(py);
            d.set_item("experiment", t.experiment)?;
            d.set_item("condition", t.condition)?;
            d.set_item("preequilibration_condition", t.preequilibration_condition)?;
            let n = t.times.len();
            d.set_item("times", t.times.into_pyarray(py))?;
            d.set_item("selections", sel.clone())?;
            d.set_item("values", matrix(py, n, sel.len(), t.values)?)?;
            out.append(d)?;
        }
        Ok(out)
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProblem>()
}
