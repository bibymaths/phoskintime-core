//! What every area shares: the exceptions, the array conversions, the simulation settings and the check of x, the
//! call control (progress and cancel), and the module-level functions.

use crate::fit::options_dict;
use numpy::ndarray::Array2;
use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLike1, PyArrayLike2};
use pktcore::fit::{FitOptions, Optimizer};
use pktcore::problem::Problem;
use pktcore::rk::Method;
use pktcore::{CoreError, SimOptions};
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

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
pub struct Real1(pub(crate) Vec<f64>);

/// A 2-D array argument of real numbers, copied as f64 row by row; refused as [`Real1`].
pub struct Real2(pub(crate) Vec<Vec<f64>>);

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

pub(crate) fn matrix<'py>(py: Python<'py>, rows: usize, cols: usize, v: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let a = Array2::from_shape_vec((rows, cols), v)
        .map_err(|e| exceptions::InputError::new_err(format!("internal: a {rows} x {cols} matrix: {e}")))?;
    Ok(a.into_pyarray(py))
}

/// Simulation settings of an evaluation; `None` keeps the fit default (`FitOptions::default().sim`: KenCarp5,
/// rtol 1e-8, atol 1e-10, Newton tolerance 1e-3, the other [`SimOptions`] defaults), so that an evaluation and a fit
/// with the same arguments simulate alike.
#[derive(Debug, Clone, Default)]
pub struct SimArgs {
    /// relative tolerance
    pub rtol: Option<f64>,
    /// absolute tolerance
    pub atol: Option<f64>,
    /// integration method by name ([`Method::from_name`])
    pub method: Option<String>,
    /// step attempts before a run fails
    pub max_steps: Option<usize>,
    /// the implicit stages' Newton tolerance (`SimOptions::newton_tol`)
    pub newton_tol: Option<f64>,
}

impl SimArgs {
    /// The [`SimOptions`] of these settings. Errors: an unknown method name ([`CoreError::Input`]). Tolerances are
    /// checked by the solver when it runs.
    pub fn options(&self) -> Result<SimOptions, CoreError> {
        self.over(FitOptions::default().sim)
    }

    /// `o` with these settings. Errors as [`SimArgs::options`].
    pub fn over(&self, mut o: SimOptions) -> Result<SimOptions, CoreError> {
        if let Some(v) = self.rtol {
            o.rtol = v;
        }
        if let Some(v) = self.atol {
            o.atol = v;
        }
        if let Some(m) = &self.method {
            o.method = Method::from_name(m).ok_or_else(|| {
                CoreError::Input(format!("unknown integration method '{m}' (one of {})", method_names().join(", ")))
            })?;
        }
        if let Some(n) = self.max_steps {
            o.max_steps = n;
        }
        if let Some(v) = self.newton_tol {
            if v.is_nan() || v <= 0.0 {
                return Err(CoreError::Input(format!("newton_tol must be > 0, got {v}")));
            }
            o.newton_tol = v;
        }
        Ok(o)
    }
}

/// x must have one finite value per estimated parameter.
pub fn check_x(p: &Problem, x: &[f64], what: &str) -> Result<(), CoreError> {
    if x.len() != p.n_x() {
        return Err(CoreError::Input(format!("{what} has {} values, the problem estimates {}", x.len(), p.n_x())));
    }
    if let Some(k) = x.iter().position(|v| !v.is_finite()) {
        return Err(CoreError::Input(format!("{what}[{k}] = {} is not finite", x[k])));
    }
    Ok(())
}

/// The fit defaults (`FitOptions::default()`), which every keyword argument left out takes.
#[pyfunction]
fn default_options(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    options_dict(py, &pktcore::fit::FitOptions::default())
}

/// The names of the integration methods.
#[pyfunction]
pub fn method_names() -> Vec<&'static str> {
    Method::ALL.iter().map(|m| m.name()).collect()
}

/// The names of the fit optimizers.
#[pyfunction]
pub fn optimizer_names() -> Vec<&'static str> {
    Optimizer::ALL.iter().map(|o| o.name()).collect()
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

// not a `CoreError`: nothing failed, and code which handles the core's errors (a failed simulation) must not
// swallow a cancellation
create_exception!(
    phoskintime_core,
    Cancelled,
    PyException,
    "A long call stopped because its `cancel` callable returned true; it leaves no result marked complete."
);

/// The optional Python callables of a long call, `progress(done, total)` and `cancel() -> bool`, callable from Rust
/// on any thread: each call takes the GIL for its duration. The caller must not hold the GIL while it waits for
/// threads which call these (the bindings' calls run detached). No call of the module takes them yet.
pub struct Control {
    progress: Option<Py<PyAny>>,
    cancel: Option<Py<PyAny>>,
}

impl Control {
    /// A `TypeError` for an argument which is given and not callable.
    pub fn new(py: Python<'_>, progress: Option<Py<PyAny>>, cancel: Option<Py<PyAny>>) -> PyResult<Self> {
        for (name, f) in [("progress", &progress), ("cancel", &cancel)] {
            if f.as_ref().is_some_and(|f| !f.bind(py).is_callable()) {
                return Err(PyTypeError::new_err(format!("{name} is not callable")));
            }
        }
        Ok(Control { progress, cancel })
    }

    /// `progress(done, total)`, if given; what it raises is returned. Counts are passed as they come: a caller with
    /// several threads reports them in order itself.
    pub fn progress(&self, done: usize, total: usize) -> PyResult<()> {
        match &self.progress {
            None => Ok(()),
            Some(f) => Python::attach(|py| f.call1(py, (done, total)).map(drop)),
        }
    }

    /// [`Cancelled`] when `cancel()` is given and returns a true value; what it raises is returned.
    pub fn check(&self) -> PyResult<()> {
        let Some(f) = &self.cancel else { return Ok(()) };
        Python::attach(|py| {
            if f.bind(py).call0()?.is_truthy()? {
                Err(Cancelled::new_err("cancelled"))
            } else {
                Ok(())
            }
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    use exceptions::*;
    let py = m.py();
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
    m.add("Cancelled", py.get_type::<Cancelled>())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    /// The `progress`, `cancel`, `seen` and `flag` of a Python snippet.
    fn namespace<'py>(py: Python<'py>, code: &CStr) -> Bound<'py, PyDict> {
        let g = PyDict::new(py);
        py.run(code, Some(&g), None).unwrap();
        g
    }

    fn get(g: &Bound<'_, PyDict>, name: &str) -> Option<Py<PyAny>> {
        g.get_item(name).unwrap().map(Bound::unbind)
    }

    #[test]
    fn without_callables_nothing_happens() {
        Python::initialize();
        let c = Python::attach(|py| Control::new(py, None, None)).unwrap();
        c.check().unwrap();
        c.progress(1, 2).unwrap();
    }

    #[test]
    fn calls_from_a_thread_while_detached() {
        Python::initialize();
        Python::attach(|py| {
            let g = namespace(py, c"seen = []\nflag = [False]\nprogress = lambda d, t: seen.append((d, t))\ncancel = lambda: flag[0]");
            let c = Control::new(py, get(&g, "progress"), get(&g, "cancel")).unwrap();
            py.detach(|| {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        c.check().unwrap();
                        c.progress(1, 2).unwrap();
                        c.progress(2, 2).unwrap();
                    });
                });
            });
            let seen: Vec<(usize, usize)> = g.get_item("seen").unwrap().unwrap().extract().unwrap();
            assert_eq!(seen, [(1, 2), (2, 2)]);
            py.run(c"flag[0] = True", Some(&g), None).unwrap();
            let e = py.detach(|| c.check()).unwrap_err();
            assert!(e.is_instance_of::<Cancelled>(py));
            assert!(!e.is_instance_of::<exceptions::CoreError>(py));
        });
    }

    #[test]
    fn errors_of_the_callables_and_non_callables() {
        Python::initialize();
        Python::attach(|py| {
            let g = namespace(py, c"def progress(d, t):\n    raise KeyError('p')\ndef cancel():\n    raise ValueError('c')\nnumber = 1");
            let c = Control::new(py, get(&g, "progress"), get(&g, "cancel")).unwrap();
            assert!(c.progress(0, 1).unwrap_err().is_instance_of::<pyo3::exceptions::PyKeyError>(py));
            assert!(c.check().unwrap_err().is_instance_of::<pyo3::exceptions::PyValueError>(py));
            for (p, k) in [(get(&g, "number"), None), (None, get(&g, "number"))] {
                let e = Control::new(py, p, k).err().unwrap();
                assert!(e.is_instance_of::<PyTypeError>(py));
            }
        });
    }
}
