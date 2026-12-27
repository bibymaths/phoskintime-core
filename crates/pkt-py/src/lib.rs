//! Python bindings of phoskintime-core: the extension module `phoskintime_core._core` (PyO3, built with maturin
//! from the repository's `pyproject.toml`). The Python package around it is `python/phoskintime_core`; its
//! `backend` module gives the object PhosKinTime calls on sbmlsim's problem (`docs/INTEGRATION.md`).
//!
//! # What it exposes
//!
//! `Problem` (a loaded `phoskintime-core-problem/1`: `Problem.from_json(text)`, `Problem.from_file(path)`) with
//! `residuals(x)`, `jacobian(x)`, `residuals_and_jacobian(x)` (forward sensitivities), `evaluate(x)` (residuals
//! and the objective terms: data cost, prior cost, cost, nll), `simulate(x)` (trajectories per experiment),
//! `fit(starts)` (multistart: optimizer `ptrf` by default, every [`pktcore::fit::FitOptions`] field),
//! `fit_start(x0, held=...)` (one fit, some parameters held: a profile refit) and `laplace(x)` (Fisher information
//! and the Laplace approximation). x is on the parameter scales of the problem (lin, ln, log10), as the optimizer
//! sees it. Arrays come in as anything `numpy.asarray` takes (copied to f64) and go out as new NumPy arrays
//! (row-major `(n_residuals, n_x)` for the Jacobian); the numbers are the core's, bit for bit.
//!
//! Simulation keyword arguments (`rtol`, `atol`, `method`, `max_steps`) default to the fit's
//! (`FitOptions::default().sim`: KenCarp5 at rtol 1e-8, atol 1e-10), so an evaluation and a fit with the same
//! arguments simulate alike. The CLI's `pktcore eval` defaults differ (atol 1e-8): pass the values to compare.
//!
//! Arrays must hold real numbers: a complex, string or object array raises `TypeError` (NumPy's cast to float64
//! would drop the imaginary part with a warning only, or parse strings), and so does a masked array, also inside lists
//! and tuples (its mask would be dropped).
//!
//! # The JIT
//!
//! Built with the core's `jit` feature (Cranelift native code for the one-lane tapes on x86-64; nothing elsewhere),
//! as the `pktcore` binaries are. Results are the same bit for bit with and without it. `jit_enabled()`,
//! `jit_available()`, `set_jit(on)`; the environment variable `PKTCORE_JIT=0` (or `off`, `false`, `no`) before the
//! first call switches it off.
//!
//! # Errors
//!
//! A core error raises a subclass of `phoskintime_core._core.CoreError` with the core's message:
//! `UnsupportedError` ([`pktcore::CoreError::Unsupported`]), `InvalidError` (`Invalid`), `SolveFailedError`
//! (`SolveFailed`), `InputError` (`Input`, and the bindings' own argument checks: lengths, non-finite values,
//! unknown names). A file that cannot be read raises `OSError` (`FileNotFoundError`, ...). A fit does not raise for a
//! start that fails: its status is `failed` and its `termination` the reason, as in `pktcore fit`.
//!
//! # The GIL and threads
//!
//! Every call that loads, simulates, evaluates or fits releases the GIL ([`Python::detach`]) for the Rust part;
//! the arguments are copied into Rust values first and the results converted after, so no Python object is touched
//! while the GIL is released. A `Problem` is immutable after loading (a frozen class; the Rust `Problem` is `Sync`)
//! and each call makes its own work buffers, so one `Problem` can be used from several Python threads at once, and
//! the calls run in parallel. `fit(threads=n)` runs its starts on `n` Rust threads inside the call (each start on
//! one thread, as `pktcore fit`); no thread outlives a call, so a process can fork between calls. A call cannot be
//! interrupted (Ctrl-C is seen when it returns). A `Problem` pickles as its problem document (it is compiled again
//! when unpickled), so it can be sent to worker processes.
//!
//! # Stable ABI
//!
//! `abi3-py311`: one wheel per platform for CPython 3.11 and later. 3.11 is the oldest CPython with security support
//! (3.10's ended in October 2026), it puts the buffer protocol in the limited API, and PhosKinTime requires 3.14,
//! which the wheel covers. Free-threaded CPython (3.13t / 3.14t) is not an abi3 target. wasm is out of scope here
//! (the web build is its own crate).

use numpy::ndarray::Array2;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pyo3::exceptions::PyTypeError;
use pktcore::fit::StartResult;
use pktcore::laplace::{laplace, DEFAULT_RANK_TOLERANCE};
use pktcore::problem::Problem;
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyPermissionError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::path::PathBuf;

pub mod api;

use api::{FitArgs, SimArgs};

/// The Python exceptions of the module.
pub mod exceptions {
    use pyo3::create_exception;
    use pyo3::exceptions::PyException;

    create_exception!(
        phoskintime_core._core,
        CoreError,
        PyException,
        "An error of phoskintime-core; the message is the core's. Subclasses: UnsupportedError, InvalidError, \
         SolveFailedError, InputError."
    );
    create_exception!(
        phoskintime_core._core,
        UnsupportedError,
        CoreError,
        "A model or problem construct, or an option, the core does not implement (refused by name)."
    );
    create_exception!(
        phoskintime_core._core,
        InvalidError,
        CoreError,
        "The model or problem document is invalid (unknown symbol, wrong format, ...)."
    );
    create_exception!(
        phoskintime_core._core,
        SolveFailedError,
        CoreError,
        "A simulation failed (step size underflow, Newton divergence, non-finite values)."
    );
    create_exception!(
        phoskintime_core._core,
        InputError,
        CoreError,
        "An argument is wrong: sizes, non-finite values, unknown names."
    );
}

/// The Python exception of a core error, with the core's message.
pub fn py_err(e: pktcore::CoreError) -> PyErr {
    use exceptions::*;
    let msg = e.to_string();
    match e {
        pktcore::CoreError::Unsupported { .. } => UnsupportedError::new_err(msg),
        pktcore::CoreError::Invalid(_) => InvalidError::new_err(msg),
        pktcore::CoreError::SolveFailed { .. } => SolveFailedError::new_err(msg),
        pktcore::CoreError::Input(_) => InputError::new_err(msg),
    }
}

/// A 1-D array argument of real numbers, copied as f64: anything `numpy.asarray` makes an array of booleans,
/// integers or floats of. A complex array is refused with a TypeError (NumPy's cast to float64 would drop the
/// imaginary parts with a warning only), and so are arrays of strings or objects (which the cast would parse).
pub struct Real1(Vec<f64>);

/// A 2-D array argument of real numbers, copied as f64 row by row; refused as [`Real1`].
pub struct Real2(Vec<Vec<f64>>);

/// Whether `obj` is a masked array or holds one in nested lists and tuples (`depth` levels).
fn holds_masked(obj: &Bound<'_, PyAny>, masked: &Bound<'_, PyAny>, depth: usize) -> PyResult<bool> {
    if obj.is_instance(masked)? {
        return Ok(true);
    }
    if depth > 0 && (obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>()) {
        for v in obj.try_iter()? {
            if holds_masked(&v?, masked, depth - 1)? {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// `numpy.asarray(obj)` when it is an `ndim`-dimensional array of real numbers, else a TypeError.
fn real_array<'py>(obj: &Bound<'py, PyAny>, ndim: usize) -> PyResult<Bound<'py, PyAny>> {
    let np = obj.py().import("numpy")?;
    if holds_masked(obj, &np.getattr("ma")?.getattr("MaskedArray")?, ndim)? {
        // numpy.asarray would return the data under the mask as if it were values
        return Err(PyTypeError::new_err(
            "a masked array: the core does not take masks (pass a.filled(value) or the unmasked values)",
        ));
    }
    let a = np.call_method1("asarray", (obj,))?;
    let dtype = a.getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    match kind.as_str() {
        "b" | "i" | "u" | "f" => {}
        "c" => {
            return Err(PyTypeError::new_err(
                "complex values: the core takes real numbers (pass the real part explicitly to drop the imaginary one)",
            ))
        }
        _ => return Err(PyTypeError::new_err(format!("an array of dtype {}: the core takes real numbers", dtype.str()?))),
    }
    let nd: usize = a.getattr("ndim")?.extract()?;
    if nd != ndim {
        return Err(PyTypeError::new_err(format!("a {nd}-dimensional array, where a {ndim}-dimensional one is expected")));
    }
    Ok(a)
}

impl<'a, 'py> FromPyObject<'a, 'py> for Real1 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let a = real_array(&obj.to_owned(), 1)?;
        let v: PyArrayLike1<'py, f64, AllowTypeChange> = a.extract()?;
        Ok(Real1(v.as_array().iter().copied().collect()))
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Real2 {
    type Error = PyErr;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let a = real_array(&obj.to_owned(), 2)?;
        let v: PyArrayLike2<'py, f64, AllowTypeChange> = a.extract()?;
        Ok(Real2(v.as_array().rows().into_iter().map(|r| r.iter().copied().collect()).collect()))
    }
}

fn matrix<'py>(py: Python<'py>, rows: usize, cols: usize, v: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = Array2::from_shape_vec((rows, cols), v)
        .map_err(|e| exceptions::InputError::new_err(format!("internal: a {rows} x {cols} matrix: {e}")))?;
    Ok(a.into_pyarray(py))
}

fn start_dict<'py>(py: Python<'py>, k: usize, r: &StartResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("start", k)?;
    d.set_item("x0", r.x0.clone().into_pyarray(py))?;
    d.set_item("x", r.x.clone().into_pyarray(py))?;
    d.set_item("cost", r.cost)?;
    d.set_item("data_cost", r.data_cost)?;
    d.set_item("prior_cost", r.prior_cost)?;
    d.set_item("nll", r.nll)?;
    d.set_item("termination", &r.termination)?;
    d.set_item("status", r.status)?;
    d.set_item("converged", r.converged)?;
    d.set_item("iterations", r.iterations)?;
    d.set_item("residual_evals", r.residual_evals)?;
    d.set_item("jacobian_evals", r.jacobian_evals)?;
    d.set_item("failed_simulations", r.failed_simulations)?;
    d.set_item("seconds", r.seconds)?;
    Ok(d)
}

fn options_dict<'py>(py: Python<'py>, o: &pktcore::fit::FitOptions) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("optimizer", o.optimizer.name())?;
    d.set_item("ptrf_structure", o.ptrf_structure.name())?;
    d.set_item("ptrf_secant", o.ptrf_secant)?;
    d.set_item("ptrf_tr_solver", o.ptrf_tr_solver.name())?;
    d.set_item("ftol", o.ftol)?;
    d.set_item("xtol", o.xtol)?;
    d.set_item("gtol", o.gtol)?;
    d.set_item("max_nfev", o.max_nfev)?;
    d.set_item("max_iter", o.max_iter)?;
    d.set_item("method", o.sim.method.name())?;
    d.set_item("rtol", o.sim.rtol)?;
    d.set_item("atol", o.sim.atol)?;
    d.set_item("max_steps", o.sim.max_steps)?;
    d.set_item("newton_tol", o.sim.newton_tol)?;
    Ok(d)
}

/// `(residuals, jacobian)` as NumPy arrays.
type ResidualsJacobian<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// A loaded estimation problem (`phoskintime-core-problem/1`): the compiled model, the parameter table, the
/// experiments and the measurements. Immutable; safe to share between threads.
#[pyclass(frozen, name = "Problem", module = "phoskintime_core._core")]
pub struct PyProblem {
    problem: Problem,
    /// the problem document (pickling)
    source: String,
    /// per estimated parameter (x order): lower, upper and nominal as the document gives them (linear values)
    linear: Vec<[f64; 3]>,
}

impl PyProblem {
    fn new(text: String) -> Result<Self, pktcore::CoreError> {
        let problem = Problem::from_json(&text)?;
        let linear = api::linear_table(&problem, &text)?;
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

    /// Number of residuals: one per measurement, then the scale rows, then one per normal prior.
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
        self.problem.est.iter().map(|&i| api::scale_name(self.problem.params[i].scale)).collect()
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
                api::check_x(p, &x, "x")?;
                p.evaluate(&x, &o)
            })
            .map_err(py_err)?;
        Ok(e.residuals.into_pyarray(py))
    }

    /// The residuals and the objective terms at x: a dict with `residuals`, `data_cost` (½ Σ r² of the
    /// measurements), `prior_cost` (of the prior rows), `cost` (their sum), `nll` (the PEtab negative
    /// log-likelihood / posterior) and `data_by_observable` (½ Σ r² per observable id).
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
                api::check_x(p, &x, "x")?;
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
                api::check_x(p, &x, "x")?;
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
            .detach(|| api::simulate(p, &x, &sel, times.as_deref(), experiments.as_deref(), &o))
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

    /// A multistart least-squares fit from every row of `starts` (`(k, n_x)`, on the parameter scales), each start
    /// on one of `threads` threads (0: every core; at most one per start). Options as `FitOptions` (None: its
    /// default): `optimizer` (`ptrf`, `trf`, `blm`, `lbfgsb`, `tnc`), `ptrf_structure` (`auto`, `dense`,
    /// `forced`, `sparse`), `ptrf_tr_solver` (`exact`, the default, or `lsmr`), `ftol`, `xtol`, `gtol`, `max_nfev` (0: 100 per parameter), `max_iter`, and the simulation's
    /// `rtol`, `atol`, `method`, `max_steps`. Returns a dict: `starts` (per start: `start`, `x0`, `x`, `cost`,
    /// `data_cost`, `prior_cost`, `nll`, `termination`, `status`, `converged`, `iterations`, `residual_evals`,
    /// `jacobian_evals`, `failed_simulations`, `seconds`), `optima` (the distinct optima: `rank`, `cost`,
    /// `cost_gap`, `representative`, `starts`, `spread`, `same_cost_as`), `unconverged_starts`, `options`, `threads`
    /// and `wall_seconds`.
    #[pyo3(signature = (starts, *, threads=1, optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None,
                        max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        &self,
        py: Python<'py>,
        starts: Real2,
        threads: usize,
        optimizer: Option<String>,
        ptrf_structure: Option<String>,
        ptrf_secant: Option<usize>,
        ptrf_tr_solver: Option<String>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_nfev: Option<u64>,
        max_iter: Option<u64>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let starts = starts.0;
        let args = FitArgs {
            optimizer, ptrf_structure, ptrf_secant, ptrf_tr_solver, ftol, xtol, gtol, max_nfev, max_iter, sim: SimArgs { rtol, atol, method, max_steps, newton_tol },
        };
        let o = args.options().map_err(py_err)?;
        let p = &self.problem;
        let t = std::time::Instant::now();
        let mf = py.detach(|| api::fit_multistart(p, &starts, &o, threads)).map_err(py_err)?;
        let wall = t.elapsed().as_secs_f64();
        let d = PyDict::new(py);
        let rows = PyList::empty(py);
        for (k, r) in mf.results.iter().enumerate() {
            rows.append(start_dict(py, k, r)?)?;
        }
        d.set_item("starts", rows)?;
        let optima = PyList::empty(py);
        for opt in &mf.optima.optima {
            let od = PyDict::new(py);
            od.set_item("rank", opt.rank)?;
            od.set_item("cost", opt.cost)?;
            od.set_item("cost_gap", opt.cost_gap)?;
            od.set_item("representative", opt.representative)?;
            od.set_item("starts", opt.members.clone())?;
            od.set_item("spread", opt.spread)?;
            od.set_item("same_cost_as", opt.same_cost_as)?;
            optima.append(od)?;
        }
        d.set_item("optima", optima)?;
        d.set_item("unconverged_starts", mf.optima.unconverged.clone())?;
        d.set_item("options", options_dict(py, &mf.options)?)?;
        d.set_item("threads", mf.threads)?;
        d.set_item("wall_seconds", wall)?;
        Ok(d)
    }

    /// One fit from x0 with the parameters `held` (indices into x) kept at their x0 values (a profile refit); the
    /// options as in `fit`. Returns the per-start dict of `fit` (`start` 0); `x` and `x0` are full vectors.
    #[pyo3(signature = (x0, *, held=Vec::new(), optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None,
                        max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit_start<'py>(
        &self,
        py: Python<'py>,
        x0: Real1,
        held: Vec<usize>,
        optimizer: Option<String>,
        ptrf_structure: Option<String>,
        ptrf_secant: Option<usize>,
        ptrf_tr_solver: Option<String>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_nfev: Option<u64>,
        max_iter: Option<u64>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x0 = x0.0;
        let args = FitArgs {
            optimizer, ptrf_structure, ptrf_secant, ptrf_tr_solver, ftol, xtol, gtol, max_nfev, max_iter, sim: SimArgs { rtol, atol, method, max_steps, newton_tol },
        };
        let o = args.options().map_err(py_err)?;
        let p = &self.problem;
        let r = py.detach(|| api::fit_one(p, &x0, &held, &o)).map_err(py_err)?;
        start_dict(py, 0, &r)
    }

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

/// The fit defaults (`FitOptions::default()`), which every keyword argument left out takes.
#[pyfunction]
fn default_options(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    options_dict(py, &pktcore::fit::FitOptions::default())
}

/// The names of the integration methods.
#[pyfunction]
fn method_names() -> Vec<&'static str> {
    api::method_names()
}

/// The names of the fit optimizers.
#[pyfunction]
fn optimizer_names() -> Vec<&'static str> {
    api::optimizer_names()
}

/// Whether the native code of the JIT is used (`pktcore::jit::enabled`): built in on x86-64 and not switched off
/// (by `set_jit(False)` or the environment variable `PKTCORE_JIT=0` before the first call). Every result is the same
/// bit for bit either way.
#[pyfunction]
fn jit_enabled() -> bool {
    pktcore::jit::enabled()
}

/// Whether the JIT is built in (`pktcore::jit::AVAILABLE`: the `jit` feature on x86-64).
#[pyfunction]
fn jit_available() -> bool {
    pktcore::jit::AVAILABLE
}

/// Switch the JIT on or off for the whole process (`pktcore::jit::set_enabled`): a problem loaded while it is off
/// has no native code; one loaded while it is on runs the interpreter while it is off. No effect where it is not
/// built in.
#[pyfunction]
fn set_jit(on: bool) {
    pktcore::jit::set_enabled(on)
}

/// `values` mapped one by one with `f(value, scale)` for the scales `scales` (`lin`, `log`, `log10`).
fn libm_map<'py>(
    py: Python<'py>,
    values: Real1,
    scales: Vec<String>,
    f: fn(f64, &str) -> Option<f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if scales.len() != values.0.len() {
        return Err(exceptions::InputError::new_err(format!(
            "input: {} scales for {} values",
            scales.len(),
            values.0.len()
        )));
    }
    let mut out = Vec::with_capacity(values.0.len());
    for (&v, s) in values.0.iter().zip(&scales) {
        match f(v, s) {
            Some(y) => out.push(y),
            None => return Err(exceptions::InputError::new_err(format!("input: scale '{s}' is lin, log or log10"))),
        }
    }
    Ok(out.into_pyarray(py))
}

// The values the compiled sbmlsim-core 0.99.0 (MIT; no source read) checks its priors' supports with: measured on
// invented problems (it links libm 0.2.16); reimplemented with the same crate.
/// `x` on the scales `scales` (`lin`, `log`, `log10`, one per value) to linear values with the `libm` crate's
/// functions: x, `libm::exp(x)` or `libm::pow(10, x)`. These are the values sbmlsim-core 0.99 (sbmlsim 0.84's
/// compiled engine, which links libm 0.2.16) checks its priors' supports with in its Laplace posterior; they can
/// differ from the core's `from_scale` (the platform's `exp` / `powf`) by an ulp (measured: libm `exp(1.0986122886681098)`
/// is 3.0, the platform's 3.0000000000000004). `phoskintime_core.backend` uses them to refuse where sbmlsim refuses.
#[pyfunction]
fn libm_from_scale<'py>(py: Python<'py>, x: Real1, scales: Vec<String>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    libm_map(py, x, scales, |v, s| match s {
        "lin" => Some(v),
        "log" => Some(libm::exp(v)),
        "log10" => Some(libm::pow(10.0, v)),
        _ => None,
    })
}

// x of a parameter set's values as the compiled sbmlsim-core 0.99.0 (MIT; no source read) takes it: measured on
// invented problems; reimplemented with the same crate.
/// Linear `values` to x on the scales `scales` with the `libm` crate's functions: the value, `libm::log(v)` or
/// `libm::log10(v)`, as sbmlsim-core 0.99 takes x of a parameter set's values (measured: at v = 0.0006004452354609654
/// libm's ln is one ulp above the platform's, and sbmlsim's Laplace posterior refuses there as from libm's x).
#[pyfunction]
fn libm_to_scale<'py>(py: Python<'py>, values: Real1, scales: Vec<String>) -> PyResult<Bound<'py, PyArray1<f64>>> {
    libm_map(py, values, scales, |v, s| match s {
        "lin" => Some(v),
        "log" => Some(libm::log(v)),
        "log10" => Some(libm::log10(v)),
        _ => None,
    })
}

/// The module `phoskintime_core._core`.
#[pymodule]
#[pyo3(name = "_core")]
fn core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use exceptions::*;
    let py = m.py();
    m.add("__version__", pktcore::VERSION)?;
    m.add_class::<PyProblem>()?;
    m.add_function(wrap_pyfunction!(default_options, m)?)?;
    m.add_function(wrap_pyfunction!(method_names, m)?)?;
    m.add_function(wrap_pyfunction!(optimizer_names, m)?)?;
    m.add_function(wrap_pyfunction!(jit_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(jit_available, m)?)?;
    m.add_function(wrap_pyfunction!(set_jit, m)?)?;
    m.add_function(wrap_pyfunction!(libm_from_scale, m)?)?;
    m.add_function(wrap_pyfunction!(libm_to_scale, m)?)?;
    m.add("CoreError", py.get_type::<CoreError>())?;
    m.add("UnsupportedError", py.get_type::<UnsupportedError>())?;
    m.add("InvalidError", py.get_type::<InvalidError>())?;
    m.add("SolveFailedError", py.get_type::<SolveFailedError>())?;
    m.add("InputError", py.get_type::<InputError>())?;
    Ok(())
}
