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
//! `fit_start(x0, held=...)` (one fit, some parameters held: a profile refit), `laplace(x)` (Fisher information
//! and the Laplace approximation) and `log_density(xs)` (the log posterior density of many points in lanes and
//! threads, e.g. zeus's walkers). x is on the parameter scales of the problem (lin, ln, log10), as the optimizer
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
//! `Model` (a compiled `phoskintime-core-model/1` without a problem: `Model.from_json(text)`,
//! `Model.from_sbml(text, state_order=..., breakpoints=...)`) with `simulate(times, constants=, changes=, y0=, ...)`,
//! `simulate_batch` (many sets in lanes and threads), `rhs`, `values`, `state_jacobian` and `initial_state`. Its simulation defaults are the core's (`SimOptions`:
//! SDIRK4, rtol 1e-8, atol 1e-10), not the fit's.
//!
//! # Errors
//!
//! A core error raises a subclass of `phoskintime_core._core.CoreError` with the core's message:
//! `UnsupportedError` ([`pktcore::CoreError::Unsupported`]), `InvalidError` (`Invalid`), `SolveFailedError`
//! (`SolveFailed`), `InputError` (`Input`, and the bindings' own argument checks: lengths, non-finite values,
//! unknown names). A file that cannot be read raises `OSError` (`FileNotFoundError`, ...). A fit does not raise for a
//! start that fails: its status is `failed` and its `termination` the reason, as in `pktcore fit`.
//! `phoskintime_core.Cancelled` (not a `CoreError`) is what a long call with a `cancel` callable raises ([`Control`]:
//! `profile`, `log_density`).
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
//!
//! # Layout
//!
//! One module per area, each with a `register` which adds its names to the module: `common` (exceptions, array
//! conversion, call control, module functions), `problem`, `fit`, `laplace` (the latter two add methods to
//! `Problem`: PyO3's `multiple-pymethods`), `model` (the `Model` class), `report` (the renderers of
//! `phoskintime_core.report`), `bif` (`bif_continue`, `bif_hybrid`), `profile` (`Problem.profile`), `sens` (`Model.sensitivities`, `Model.design_rows`, `Problem.laplace_draws`,
//! `delta_band`, `percentile_band`), `scan` (`Model.scan`, `run_scenarios`) and `gsa` (the designs and estimators of
//! `phoskintime_core.gsa`). `api` names the plain-Rust part of them.

use pyo3::prelude::*;

pub mod api;
mod bif;
mod common;
mod fit;
mod gsa;
mod laplace;
mod model;
mod problem;
mod profile;
mod report;
mod scan;
mod sens;

pub use common::{exceptions, py_err, Cancelled, Control, Real1, Real2};
pub use problem::PyProblem;

/// The module `phoskintime_core._core`.
#[pymodule]
#[pyo3(name = "_core")]
fn core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", pktcore::VERSION)?;
    problem::register(m)?;
    common::register(m)?;
    model::register(m)?;
    scan::register(m)?;
    sens::register(m)?;
    fit::register(m)?;
    profile::register(m)?;
    laplace::register(m)?;
    gsa::register(m)?;
    bif::register(m)?;
    report::register(m)?;
    Ok(())
}
