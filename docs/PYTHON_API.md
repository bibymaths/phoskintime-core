# Python API of phoskintime_core

The public names of the `phoskintime_core` package: the compiled module `phoskintime_core._core` (the nanobind C++
module of `bindings/nanobind` over the Rust C ABI `crates/pkt-capi`) and the pure-Python modules in
`python/phoskintime_core`. Each entry gives the signature as Python sees it (for the compiled part, written in the
Rust notation of the signature the module was ported from) and the first sentence of its docstring or doc comment;
"Defined in" names the Rust file that does the work. `(no docstring)` marks a name without one.

Counts: 73 Rust-side names (functions, exception types, classes, methods, getters) and 79 Python-side
names (functions, classes and their methods).

## Native module `phoskintime_core._core` (`crates/pkt-capi`, `bindings/nanobind`)

### Exceptions

#### `CoreError`

```python
class CoreError(Exception)  # module phoskintime_core._core
```

An error of phoskintime-core; the message is the core's.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `UnsupportedError`

```python
class UnsupportedError(CoreError)  # module phoskintime_core._core
```

A model or problem construct, or an option, the core does not implement (refused by name).

Defined in `bindings/nanobind/src/module.cpp`.

#### `InvalidError`

```python
class InvalidError(CoreError)  # module phoskintime_core._core
```

The model or problem document is invalid (unknown symbol, wrong format, ...).

Defined in `bindings/nanobind/src/module.cpp`.

#### `SolveFailedError`

```python
class SolveFailedError(CoreError)  # module phoskintime_core._core
```

A simulation failed (step size underflow, Newton divergence, non-finite values).

Defined in `bindings/nanobind/src/module.cpp`.

#### `InputError`

```python
class InputError(CoreError)  # module phoskintime_core._core
```

An argument is wrong: sizes, non-finite values, unknown names.

Defined in `bindings/nanobind/src/module.cpp`.

#### `Cancelled`

```python
class Cancelled(Exception)  # module phoskintime_core
```

A long call stopped because its `cancel` callable returned true; it leaves no result marked complete.

Defined in `crates/pkt-capi/src/misc.rs`.

### Functions

#### `bif_continue`

```rust
fn bif_continue(py: Python<'_>, model: String, request: String) -> PyResult<String>
```

Equilibrium continuation in one parameter, events per regime (`pkt_bif::api::continue_json`).

Defined in `crates/pkt-capi/src/misc.rs`.

#### `bif_hybrid`

```rust
fn bif_hybrid(py: Python<'_>, model: String, request: String) -> PyResult<String>
```

A hybrid cycle through events (`pkt_bif::api::hybrid_json`).

Defined in `crates/pkt-capi/src/misc.rs`.

#### `default_options`

```rust
fn default_options(py: Python<'_>) -> PyResult<Bound<'_, PyDict>>
```

The fit defaults (`FitOptions::default()`), which every keyword argument left out takes.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `method_names`

```rust
pub fn method_names() -> Vec<&'static str>
```

The names of the integration methods.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `optimizer_names`

```rust
pub fn optimizer_names() -> Vec<&'static str>
```

The names of the fit optimizers.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `jit_enabled`

```rust
fn jit_enabled() -> bool
```

Whether the native code of the JIT is used (`pktcore::jit::enabled`): built in on x86-64 and not switched off (by `set_jit(False)` or the environment variable `PKTCORE_JIT=0` before the first call).

Defined in `crates/pkt-capi/src/misc.rs`.

#### `jit_available`

```rust
fn jit_available() -> bool
```

Whether the JIT is built in (`pktcore::jit::AVAILABLE`: the `jit` feature on x86-64).

Defined in `crates/pkt-capi/src/misc.rs`.

#### `set_jit`

```rust
fn set_jit(on: bool)
```

Switch the JIT on or off for the whole process (`pktcore::jit::set_enabled`): a problem loaded while it is off has no native code; one loaded while it is on runs the interpreter while it is off.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `libm_from_scale`

```rust
fn libm_from_scale<'py>(py: Python<'py>, x: Real1, scales: Vec<String>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

`x` on the scales `scales` (`lin`, `log`, `log10`, one per value) to linear values with the `libm` crate's functions: x, `libm::exp(x)` or `libm::pow(10, x)`.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `libm_to_scale`

```rust
fn libm_to_scale<'py>(py: Python<'py>, values: Real1, scales: Vec<String>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Linear `values` to x on the scales `scales` with the `libm` crate's functions: the value, `libm::log(v)` or `libm::log10(v)`, as sbmlsim-core 0.99 takes x of a parameter set's values (measured: at v = ...

Defined in `crates/pkt-capi/src/misc.rs`.

#### `start_design`

```rust
fn start_design<'py>(py: Python<'py>, lower: Real1, upper: Real1, start: Real1, log: Vec<bool>, n: usize, sampling: &str, seed: u64) -> PyResult<Bound<'py, PyArray2<f64>>>
```

Python signature: `(lower, upper, start, log, n, *, sampling="loguniform_lhs", seed=0)`

The start design of `Problem.start_values` on given bounds and start values (linear values), `log[j]`: parameter `j` has a logarithmic scale (the backend's `start_values`, whose values are in the model's units).

Defined in `crates/pkt-capi/src/fit.rs`.

#### `report_render`

```rust
fn report_render(py: Python<'_>, document: &Bound<'_, PyAny>, language: &str, standalone: bool) -> PyResult<String>
```

The document as LaTeX (`standalone`: with preamble) or Typst.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `report_block`

```rust
fn report_block(py: Python<'_>, block: &Bound<'_, PyAny>, context: &Bound<'_, PyTuple>, language: &str) -> PyResult<String>
```

One block, its references resolved among the blocks of `context`.

Defined in `crates/pkt-capi/src/misc.rs`.

#### `report_escape`

```rust
fn report_escape(text: &str, language: &str) -> PyResult<String>
```

(no docstring)

Defined in `crates/pkt-capi/src/misc.rs`.

#### `sbml_write` / `sbml_validate`

`phoskintime_core.write_sbml(model, *, level=3, version=2, rest=None, metadata=None)` gives the SBML document of a core
model as `{text, left_out, warnings}`; `phoskintime_core.validate_sbml(text, **categories)` gives libSBML's consistency
rules as a list of `{id, severity, category, package, line, column, message}`. The metadata form and the categories are
in the docstrings of `phoskintime_core.sbml`.

### Classes

#### `Model`

A compiled model (`phoskintime-core-model/1`).

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.from_json`

```rust
fn from_json(py: Python<'_>, text: String) -> PyResult<Self>
```

Compile a model from its JSON text.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.from_sbml`

```rust
fn from_sbml(py: Python<'_>, text: String, state_order: Option<Vec<String>>, breakpoints: Option<Real1>) -> PyResult<Self>
```

Python signature: `(text, *, state_order=None, breakpoints=None)`

Compile an SBML Level 3 document's text (the native reader, no libsbml).

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.__reduce__`

```rust
fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String))>
```

Pickle as the model document.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.json`

```rust
fn json(&self) -> &str
```

The model document's JSON text.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.__repr__`

```rust
fn __repr__(&self) -> String
```

(no docstring)

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.state_ids`

```rust
fn state_ids(&self) -> Vec<String>
```

Ids of the states, in the order of every state array.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.constant_ids`

```rust
fn constant_ids(&self) -> Vec<String>
```

Ids of the constants.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.reaction_ids`

```rust
fn reaction_ids(&self) -> Vec<String>
```

Ids of the reactions (selections and `values` give a reaction's rate as written).

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.constants`

```rust
fn constants<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>
```

The model's constants as a new dict; NaN where only an initial assignment gives the value.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.simulate`

```rust
fn simulate<'py>(&self, py: Python<'py>, times: Real1, constants: Option<Values>, changes: Vec<Change>, y0: Option<Real1>, selections: Option<Vec<String>>, t0: f64, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, step_control: &str) -> PyResult<Bound<'py, PyArray2<f64>>>
```

Python signature: `(times, *, constants=None, changes=Vec::new(), y0=None, selections=None, t0=0.0, rtol=None, atol=None, method=None, max_steps=None, step_control="shared")`

The selections at `times` (sorted, not before `t0`), `(len(times), len(selections))`; selections default to the states (also constants, assignments, reactions, `time`; rates come from `rhs`).

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.simulate_batch`

```rust
fn simulate_batch<'py>(&self, py: Python<'py>, times: Real1, constant_sets: ConstantSets, changes: Vec<Change>, y0s: Option<Real2>, selections: Option<Vec<String>>, t0: f64, lanes: usize, step_control: &str, threads: usize, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>) -> PyResult<(Bound<'py, PyArray3<f64>>, Vec<Option<String>>)>
```

Python signature: `(times, constant_sets, *, changes=Vec::new(), y0s=None, selections=None, t0=0.0, lanes=4, step_control="shared", threads=0, rtol=None, atol=None, method=None, max_steps=None)`

`simulate` of many sets: `(values, errors)`, values `(n_sets, len(times), len(selections))` and per set None or why its solve failed (its values NaN).

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.rhs`

```rust
fn rhs<'py>(&self, py: Python<'py>, t: f64, y: Real1, constants: Option<Values>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Python signature: `(t, y, *, constants=None)`

dy/dt at `(t, y)`, in state order.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.values`

```rust
fn values<'py>(&self, py: Python<'py>, t: f64, y: Real1, ids: Vec<String>, constants: Option<Values>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Python signature: `(t, y, ids, *, constants=None)`

The values of `ids` (states, constants, assignments, reactions, `time`, `__d_<state>`) at `(t, y)`.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.state_jacobian`

```rust
fn state_jacobian<'py>(&self, py: Python<'py>, t: f64, y: Real1, constants: Option<Values>) -> PyResult<Bound<'py, PyArray2<f64>>>
```

Python signature: `(t, y, *, constants=None)`

df_i/dy_j at `(t, y)`, `(n_states, n_states)`, rows and columns in state order.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.initial_state`

```rust
fn initial_state<'py>(&self, py: Python<'py>, t0: f64, constants: Option<Values>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Python signature: `(t0, *, constants=None)`

The states at `t0` before any integration: initial values and initial assignments (with a steady-state start, the guess its rest state is computed from).

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.steady_state`

```rust
fn steady_state<'py>(&self, py: Python<'py>, t0: f64, guess: Option<Real1>, constants: Option<Values>, tol: f64, max_time: Option<f64>, wall_time: Option<f64>, cancel: Option<Py<PyAny>>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(t0, guess=None, *, constants=None, tol=1e-8, max_time=None, wall_time=None, cancel=None)`

The rest state under the model held at `t0`, from `guess` (default: the initial values and initial assignments). Returns a dict: `y` (None unless accepted), `accepted`, `status` (`converged`, `max_time`, `wall_time`, `failed`), `max_abs_rate`, `min_state`, `max_real_eigenvalue`, `stability_checked`, `rounding_floor`, `reason`, `wall_time_s`, `tolerance`, `time_reached`, `steps`, `conservation_laws`. `max_time` limits the search's accepted pseudo-time (not a simulated time), `wall_time` its seconds; `cancel()` returning true raises `Cancelled`.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Model.rest_report`

```rust
fn rest_report<'py>(&self, py: Python<'py>, t: f64, y: Real1, constants: Option<Values>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(t, y, *, constants=None)`

How close `y` is to rest at `t`: `max_abs_rate`, `min_state`, `max_real_eigenvalue` (conservation-reduced; None where not computed) and `eigenvalues` (which system, or why skipped). Initial assignments that set constants are evaluated from `y`.

Defined in `crates/pkt-capi/src/model.rs`.

#### `Problem`

A loaded estimation problem (`phoskintime-core-problem/1`): the compiled model, the parameter table, the experiments and the measurements.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.fit`

```rust
fn fit<'py>(&self, py: Python<'py>, starts: Real2, threads: usize, optimizer: Option<String>, ptrf_structure: Option<String>, ptrf_secant: Option<usize>, ptrf_tr_solver: Option<String>, ftol: Option<f64>, xtol: Option<f64>, gtol: Option<f64>, max_nfev: Option<u64>, max_iter: Option<u64>, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>, loss: Option<String>, loss_scale: Option<f64>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(starts, *, threads=1, optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None, loss=None, loss_scale=None)`

A multistart least-squares fit from every row of `starts` (`(k, n_x)`, on the parameter scales), each start on one of `threads` threads (0: every core; at most one per start).

Defined in `crates/pkt-capi/src/fit.rs`.

#### `Problem.fit_start`

```rust
fn fit_start<'py>(&self, py: Python<'py>, x0: Real1, held: Vec<usize>, optimizer: Option<String>, ptrf_structure: Option<String>, ptrf_secant: Option<usize>, ptrf_tr_solver: Option<String>, ftol: Option<f64>, xtol: Option<f64>, gtol: Option<f64>, max_nfev: Option<u64>, max_iter: Option<u64>, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>, loss: Option<String>, loss_scale: Option<f64>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(x0, *, held=Vec::new(), optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None, loss=None, loss_scale=None)`

One fit from x0 with the parameters `held` (indices into x) kept at their x0 values (a profile refit); the options as in `fit`.

Defined in `crates/pkt-capi/src/fit.rs`.

#### `Problem.start_values`

```rust
fn start_values<'py>(&self, py: Python<'py>, n: usize, sampling: &str, seed: u64) -> PyResult<Bound<'py, PyArray2<f64>>>
```

Python signature: `(n, *, sampling="loguniform_lhs", seed=0)`

`n` starts of a fit, `(n, n_x)` on the parameter scales, inside the bounds: rows for `fit`.

Defined in `crates/pkt-capi/src/fit.rs`.

#### `Problem.laplace`

```rust
fn laplace<'py>(&self, py: Python<'py>, x: Real1, rank_tolerance: f64, noise: &str, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(x, *, rank_tolerance=DEFAULT_RANK_TOLERANCE, noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

Fisher information and the Laplace approximation at x (`pktcore::laplace`): a dict with `x`, `cost`, `fisher` and `precision` (n x n), `eigenvalues`, `rank`, `rank_tolerance`, `covariance` (n x n), `factor` (n x ...

Defined in `crates/pkt-capi/src/laplace.rs`.

#### `Problem.posterior_json`

```rust
fn posterior_json<'py>(&self, py: Python<'py>, x: Real1, opid: &str, sid: &str, rank_tolerance: f64, covariance: Option<Real2>, noise: &str, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyAny>>
```

Python signature: `(x, *, opid="core", sid="laplace", rank_tolerance=DEFAULT_RANK_TOLERANCE, covariance=None, noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

The Laplace posterior at x as sbmlsim writes it (`posterior.json`: `pktcore::bands::posterior_json`), as a dict: values and bounds in the model's units, the covariance on the parameter scale.

Defined in `crates/pkt-capi/src/laplace.rs`.

#### `Problem.log_density`

```rust
fn log_density<'py>(&self, py: Python<'py>, xs: Real2, value: &str, bounds: bool, threads: usize, lanes: usize, step_control: &str, progress: Option<Py<PyAny>>, cancel: Option<Py<PyAny>>, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Python signature: `(xs, *, value="nll", bounds=true, threads=0, lanes=0, step_control="shared", progress=None, cancel=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

The log density of the posterior at every row of `xs` (`(n, n_x)`, on the parameter scales): an array of n (`pktcore::density`).

Defined in `crates/pkt-capi/src/laplace.rs`.

#### `Problem.from_json`

```rust
fn from_json(py: Python<'_>, text: String) -> PyResult<Self>
```

Load a problem from its JSON text (compiles the model; the GIL is released meanwhile).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.from_file`

```rust
fn from_file(py: Python<'_>, path: PathBuf) -> PyResult<Self>
```

Load a problem from a JSON file (a path or `os.PathLike`).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.from_petab`

```rust
fn from_petab(py: Python<'_>, yaml_path: PathBuf) -> PyResult<Self>
```

Load a PEtab v1 problem with the native reader (crate `pkt-sbml`; no libsbml): `yaml_path` is its `problem.yaml`, or the folder that holds it.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.__reduce__`

```rust
fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (String))>
```

Pickle as the problem document.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.json`

```rust
fn json(&self) -> &str
```

The problem document's JSON text, as loaded.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.__repr__`

```rust
fn __repr__(&self) -> String
```

(no docstring)

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.n_x`

```rust
fn n_x(&self) -> usize
```

Number of estimated parameters (the length of x).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.n_residuals`

```rust
fn n_residuals(&self) -> usize
```

Number of residuals: one per measurement, then the scale rows, then the prior rows (one per prior of an estimated parameter that has one, `pkt_problem::prior`; the correlated block's, one per estimated member).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.n_scale_rows`

```rust
fn n_scale_rows(&self) -> usize
```

Number of scale rows: one per measurement of an observable whose noise varies with x (after the data rows; `crates/pkt-problem`).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.n_measurements`

```rust
fn n_measurements(&self) -> usize
```

Number of measurements (the data rows, first among the residuals).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.parameter_ids`

```rust
fn parameter_ids(&self) -> Vec<String>
```

Ids of the estimated parameters, in the order of x.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.parameter_scales`

```rust
fn parameter_scales(&self) -> Vec<&'static str>
```

Scale of each estimated parameter (`lin`, `log` = natural, `log10`), in the order of x.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.table_ids`

```rust
fn table_ids(&self) -> Vec<String>
```

Ids of every parameter of the table (estimated and fixed), in table order.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.x_nominal`

```rust
fn x_nominal<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
```

x at the nominal values (on the parameter scales).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.bounds`

```rust
fn bounds<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)
```

(lower, upper) bounds of x, on the parameter scales.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.bounds_linear`

```rust
fn bounds_linear<'py>(&self, py: Python<'py>) -> (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)
```

(lower, upper) bounds of the estimated parameters as the document gives them (linear values, PEtab's lowerBound / upperBound); `to_scale` of them is `bounds`, bit for bit.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.nominal_linear`

```rust
fn nominal_linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>>
```

Nominal values of the estimated parameters as the document gives them (linear values); `to_scale` of them is `x_nominal`, bit for bit.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.to_scale`

```rust
fn scaled<'py>(&self, py: Python<'py>, values: Real1) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Linear values of the estimated parameters on their scales (x order): v, ln v or log10 v, with the core's functions (the ones the problem's bounds and nominal values are made with).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.from_scale`

```rust
fn unscaled<'py>(&self, py: Python<'py>, x: Real1) -> PyResult<Bound<'py, PyArray1<f64>>>
```

x on the parameter scales to linear values: x, exp x or 10^x.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.observable_ids`

```rust
fn observable_ids(&self) -> Vec<String>
```

Ids of the observables, in model order.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.state_ids`

```rust
fn state_ids(&self) -> Vec<String>
```

Ids of the model's states, in model order (the default selections of `simulate`).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.t0`

```rust
fn t0(&self) -> f64
```

Start time of every experiment.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.experiments`

```rust
fn experiments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>>
```

The experiments: per experiment `condition`, `preequilibration_condition` (None when absent) and `times` (its measurement times and t0, sorted).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.reference`

```rust
fn reference<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>>
```

The problem document's `reference` (PhosKinTime's objective values, when the importer found them), as Python objects; None when absent.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.residuals`

```rust
fn residuals<'py>(&self, py: Python<'py>, x: Real1, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyArray1<f64>>>
```

Python signature: `(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

The residuals at x: `(T(y) - T(h)) / sigma` per measurement (document order), then the prior rows.

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.evaluate`

```rust
fn evaluate<'py>(&self, py: Python<'py>, x: Real1, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

The residuals and the objective terms at x: a dict with `residuals`, `data_cost` (½ Σ r² of the measurements), `prior_cost` (of the prior rows), `cost` (their sum), `nll` (the PEtab negative log-likelihood / ...

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.jacobian`

```rust
fn jacobian<'py>(&self, py: Python<'py>, x: Real1, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyArray2<f64>>>
```

Python signature: `(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

The Jacobian of the residuals at x, `(n_residuals, n_x)` row-major, from forward sensitivities (Runge-Kutta methods and `bdf`; `lsoda` and `radau` have none and raise).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.residuals_and_jacobian`

```rust
fn residuals_and_jacobian<'py>(&self, py: Python<'py>, x: Real1, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<ResidualsJacobian<'py>>
```

Python signature: `(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

`(residuals, jacobian)` at x from one forward-sensitivity run (the residuals are `residuals(x)`'s, bit for bit).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.simulate`

```rust
fn simulate<'py>(&self, py: Python<'py>, x: Option<Real1>, selections: Option<Vec<String>>, times: Option<Real1>, experiments: Option<Vec<usize>>, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyList>>
```

Python signature: `(x=None, *, selections=None, times=None, experiments=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

Trajectories at x (default: the nominal x), one dict per experiment: `experiment` (its index), `condition`, `preequilibration_condition`, `times`, `selections` and `values` (`(len(times), len(selections))`).

Defined in `crates/pkt-capi/src/problem.rs`.

#### `Problem.profile`

```rust
fn profile<'py>(&self, py: Python<'py>, x_ref: Real1, indices: Vec<usize>, cost_ref: f64, threshold: f64, factor: f64, abort_below: Option<f64>, restarts: usize, jitter: Vec<f64>, initial_step: f64, min_step: f64, max_step: f64, step_factor: f64, max_cost_fraction: f64, max_points: usize, seed: u64, predictor: bool, agree_fraction: f64, jump_tolerance: f64, threads: usize, progress: Option<Py<PyAny>>, cancel: Option<Py<PyAny>>, optimizer: Option<String>, ptrf_structure: Option<String>, ptrf_secant: Option<usize>, ptrf_tr_solver: Option<String>, ftol: Option<f64>, xtol: Option<f64>, gtol: Option<f64>, max_nfev: Option<u64>, max_iter: Option<u64>, rtol: Option<f64>, atol: Option<f64>, method: Option<String>, max_steps: Option<usize>, newton_tol: Option<f64>) -> PyResult<Bound<'py, PyDict>>
```

Python signature: `(x_ref, indices, *, cost_ref, threshold, factor, abort_below=None, restarts=8, jitter=vec![0.5, 2.0, 6.0], initial_step=0.1, min_step=0.01, max_step=1.0, step_factor=2.0, max_cost_fraction=0.2, max_points=100, seed=42, predictor=false, agree_fraction=1e-3, jump_tolerance=0.5, threads=0, progress=None, cancel=None, optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

Profile likelihoods of the parameters `indices` (into x) from `x_ref`, whose cost (½ Σ r², priors included) is `cost_ref`: each parameter is held at a walk of values towards each bound and the others are refitted ...

Defined in `crates/pkt-capi/src/profile.rs`.

## Python modules (`python/phoskintime_core`)

Only public names (no leading underscore) of functions and classes are listed, with their methods. Module
variables are not listed. The package `__init__` also serves `Cancelled` and `Model` (from `_core`) and the
backend names (`load`, `load_core`, `load_petab`, `CoreProblem`, `Settings`, `fisher_information`,
`posterior_laplace`) on first use; each is listed under the module that defines it.

### `phoskintime_core` (`python/phoskintime_core/__init__.py`)

phoskintime-core: block solver and optimizer for PhosKinTime models (see README.md).

#### `phoskintime_core.native_available`

```python
def native_available() -> bool
```

True when the compiled module ``phoskintime_core._core`` imports.

### `phoskintime_core.backend` (`python/phoskintime_core/backend.py`)

phoskintime-core as PhosKinTime's fit backend: an object with the surface PhosKinTime calls on sbmlsim's problem, backed by the compiled module ``phoskintime_core._core`` (crate ``crates/pkt-capi``).

#### `phoskintime_core.backend.UnconstrainedError`

```python
class UnconstrainedError(InputError, ValueError)
```

:func:`posterior_laplace`: the data and the priors do not constrain a direction (sbmlsim's ``ValueError``).

#### `phoskintime_core.backend.FisherMismatchError`

```python
class FisherMismatchError(InputError, ValueError)
```

:func:`posterior_laplace`: the Fisher information given is not the one of the parameter set (sbmlsim's ``ValueError``).

#### `phoskintime_core.backend.PriorUndefinedError`

```python
class PriorUndefinedError(InputError, ValueError)
```

:func:`posterior_laplace`: sbmlsim's difference quotients of the prior's Hessian reach a point where the prior has density 0 (outside the bounds, or outside a uniform prior's interval; sbmlsim's ``ValueError``, see ...

#### `phoskintime_core.backend.FisherMatrixError`

```python
class FisherMatrixError(InputError, ValueError)
```

:func:`posterior_laplace`: the matrix of a Fisher information given is not a square, finite and symmetric matrix of the problem's parameters (sbmlsim's ``ValueError``, see :func:`_check_fisher_matrix`).

#### `phoskintime_core.backend.SimulationFailedError`

```python
class SimulationFailedError(SolveFailedError, ValueError)
```

:func:`fisher_information`, :func:`posterior_laplace`: a simulation at the parameter set failed (sbmlsim's ``ValueError``, in its words; the core's ``SolveFailedError`` too).

#### `phoskintime_core.backend.PetabIdError`

```python
class PetabIdError(InputError, ValueError)
```

:func:`load_petab`: the problem's ``id`` is not one sbmlsim's PEtab v2 reader validates (a string of a letter or ``_`` and word characters).

#### `phoskintime_core.backend.PriorRefusedError`

```python
class PriorRefusedError(InputError, ValueError)
```

``scales="sbmlsim"`` under ``posterior``: an estimated parameter's normal or log-normal prior which sbmlsim-core refuses to build (sbmlsim's ``CoreProblemError``, a ``ValueError``, in its words; ...

#### `phoskintime_core.backend.Settings`

```python
class Settings
```

sbmlsim's ``FitSettings`` as the core takes them (same field names, so ``dataclasses.replace`` works), plus the core's integration method and step limit.

#### `phoskintime_core.backend.Settings.of`

```python
@classmethod
def of(cls, settings: Any) -> 'Settings'
```

Settings from ``None`` (the defaults), this class, or sbmlsim's ``FitSettings`` (a dataclass; fields it lacks take the defaults), every field checked: what the core does not have raises ``UnsupportedError`` naming ...

#### `phoskintime_core.backend.Settings.simulation`

```python
def simulation(self) -> dict
```

The simulation keyword arguments of the compiled module's calls.

#### `phoskintime_core.backend.Parameter`

```python
class Parameter
```

An estimated parameter as sbmlsim's problem lists it: ``pid``, bounds and start in the model's units, and the scale it is searched on.

#### `phoskintime_core.backend.load`

```python
def load(source: Any) -> Problem
```

The compiled module's :class:`Problem` of a ``phoskintime-core-problem/1`` document (path, JSON text or dict).

#### `phoskintime_core.backend.sbmlsim_scales`

```python
def sbmlsim_scales(document: Mapping, parameter_scale: Any='log10') -> dict
```

The problem document as sbmlsim has the PEtab v2 conversion of a PEtab v1 problem.

#### `phoskintime_core.backend.CoreProblem`

```python
class CoreProblem
```

sbmlsim's problem surface over a core :class:`Problem` (see the module docstring).

#### `phoskintime_core.backend.CoreProblem.__init__`

```python
def __init__(self, problem: Any, settings: Any=None, *, opid: str='core', prior_correlation: Sequence | None=None, scales: str='document')
```

(no docstring)

#### `phoskintime_core.backend.CoreProblem.initialize`

```python
def initialize(self, settings: Any=None) -> None
```

Take ``settings`` (sbmlsim's ``FitSettings`` or :class:`Settings`, checked by :meth:`Settings.of`): the objective, the tolerances and, with ``scales="sbmlsim"``, the ``parameter_scale`` (the problem is compiled again ...

#### `phoskintime_core.backend.CoreProblem.pids`

```python
@property
def pids(self) -> list[str]
```

Ids of the estimated parameters, in the order of x.

#### `phoskintime_core.backend.CoreProblem.scales`

```python
@property
def scales(self) -> list[str]
```

The scale every estimated parameter is searched on (``lin``, ``log``, ``log10``), in the order of x.

#### `phoskintime_core.backend.CoreProblem.bounds`

```python
@property
def bounds(self) -> tuple[np.ndarray, np.ndarray]
```

(lower, upper) in the model's units, as the problem document gives them.

#### `phoskintime_core.backend.CoreProblem.prior_correlation`

```python
@property
def prior_correlation(self) -> list[tuple]
```

The correlated priors of the problem document, ``[(a, b, rho), ...]`` (read only: they are part of the compiled problem).

#### `phoskintime_core.backend.CoreProblem.prior_correlation`

```python
@prior_correlation.setter
def prior_correlation(self, value: Any) -> None
```

(no docstring)

#### `phoskintime_core.backend.CoreProblem.to_scale`

```python
def to_scale(self, values: Any) -> np.ndarray
```

Model-unit values to x (the core's functions: ``to_scale(bounds)`` are the fit's bounds bit for bit).

#### `phoskintime_core.backend.CoreProblem.from_scale`

```python
def from_scale(self, x: Any) -> np.ndarray
```

x to model-unit values.

#### `phoskintime_core.backend.CoreProblem.residuals`

```python
def residuals(self, x: Any) -> np.ndarray
```

The residual rows of the objective at x, the measurement rows in sbmlsim's sign (prediction minus data, the negative of the core's); a failed evaluation as sbmlsim's (see the module docstring), with ...

#### `phoskintime_core.backend.CoreProblem.optimizer_jacobian`

```python
def optimizer_jacobian(self, x: Any) -> np.ndarray
```

d residuals / dx at x, ``(rows, n_x)``, from forward sensitivities (the sign of :meth:`residuals`); the rows of an experiment whose simulation fails are 0.

#### `phoskintime_core.backend.CoreProblem.cost_least_square`

```python
def cost_least_square(self, x: Any) -> float
```

sbmlsim's cost at x, ``½ Σ r² - offset``: the negative log-likelihood (``likelihood``: of the data) or log-posterior (``posterior``), the core's ``nll`` (PEtab v1's terms); infinite for a failed evaluation, which ...

#### `phoskintime_core.backend.CoreProblem.start_values`

```python
def start_values(self, size: int, algorithm: Any=_LEAST_SQUARE, sampling: Any=_LOGUNIFORM_LHS, seed: int | None=None) -> list[np.ndarray | None]
```

sbmlsim's ``start_values(size, algorithm=LEAST_SQUARE, sampling=LOGUNIFORM_LHS, seed=None)``: one start per run in the model's units, ``None`` per run for another algorithm (the global optimizer draws its own).

#### `phoskintime_core.backend.CoreProblem.evaluate`

```python
def evaluate(self, x: Any) -> dict
```

Residuals and objective terms at x (the compiled module's ``evaluate``), at the settings' tolerances.

#### `phoskintime_core.backend.CoreProblem.simulate`

```python
def simulate(self, x: Any=None, **kwargs) -> list[dict]
```

Trajectories per experiment at x (default: the nominal values); keywords as the compiled module's ``simulate`` (``selections``, ``times``, ``experiments``); tolerances from the settings unless given.

#### `phoskintime_core.backend.CoreProblem.fit`

```python
def fit(self, starts: Any=None, *, clip: bool=True, threads: int=1, **options) -> dict
```

The core's multistart least squares of the objective (in place of sbmlsim's ``run_optimization``; the likelihood fits the problem without its priors) from ``starts`` (rows in the model's units; default one start at ...

#### `phoskintime_core.backend.CoreProblem.fit_start`

```python
def fit_start(self, start: Any, *, held: Sequence[int]=(), clip: bool=True, **options) -> dict
```

One fit of the objective from ``start`` (model units) with the parameters ``held`` (indices into x) kept: a profile refit.

#### `phoskintime_core.backend.CoreProblem.x_of`

```python
def x_of(self, values: Mapping[str, float] | Any) -> np.ndarray
```

x of model-unit values given by pid (a mapping, or an object with ``values`` such as sbmlsim's ParameterSet); every estimated parameter must be named.

#### `phoskintime_core.backend.load_core`

```python
def load_core(source: Any, settings: Any=None, *, opid: str | None=None, scales: str='document') -> tuple[CoreProblem, Settings]
```

``(CoreProblem, Settings)`` of a ``phoskintime-core-problem/1`` document (path, JSON text or dict), as ``load_sbmlsim`` returns ``(problem, settings)``.

#### `phoskintime_core.backend.load_petab`

```python
def load_petab(petab_v1_dir: str | os.PathLike, settings: Any=None, *, opid: str | None=None, scales: str='sbmlsim') -> tuple[CoreProblem, Settings]
```

``load_core`` of PhosKinTime's PEtab v1 export (``problem.yaml`` and its tables, ``prior_correlation.json`` when present), through ``petab_import.from_petab`` (python-libsbml).

#### `phoskintime_core.backend.FisherResult`

```python
class FisherResult
```

sbmlsim's ``fisher_information`` result as PhosKinTime reads it: ``matrix`` (n x n, on x's scales: J_dᵀ J_d of the data rows, from forward sensitivities), ``pids``, the point ``x`` (the platform's x of the values, as ...

#### `phoskintime_core.backend.fisher_information`

```python
def fisher_information(problem: CoreProblem, settings: Any, ps: Any, alpha: float=0.95, step: float | None=None, rank_tolerance: float | None=SBMLSIM_RANK_TOLERANCE, n_cores: int | None=None, require_sensitivities: bool=False) -> FisherResult
```

sbmlsim's ``fisher_information(problem, settings, parameter_set, alpha=, step=, rank_tolerance=, n_cores=, require_sensitivities=)`` on the core: the Fisher information of the data rows at ``ps`` (values by pid in ...

#### `phoskintime_core.backend.LaplacePosterior`

```python
class LaplacePosterior
```

sbmlsim's ``posterior_laplace`` result as PhosKinTime reads it: ``pids``, ``mean`` (x, on the parameter scales), ``covariance``, ``standard_deviations``, ``k`` (number of parameters), ``problems``, and :meth:`write` ...

#### `phoskintime_core.backend.LaplacePosterior.write`

```python
def write(self, path: str | os.PathLike) -> Path
```

Write ``posterior.json`` (sbmlsim's format) to ``path``.

#### `phoskintime_core.backend.posterior_laplace`

```python
def posterior_laplace(problem: CoreProblem, settings: Any, ps: Any, *, fisher: Any=None, step: float | None=None, rank_tolerance: float | None=SBMLSIM_RANK_TOLERANCE, n_cores: int | None=None) -> LaplacePosterior
```

sbmlsim's ``posterior_laplace(problem, settings, parameter_set, *, fisher=, step=, rank_tolerance=, n_cores=)`` on the core (``pktcore::laplace`` and ``bands::posterior_json``): the Laplace posterior at ``ps`` ...

### `phoskintime_core.export` (`python/phoskintime_core/export.py`)

Exporter: a PhosKinTime problem -> ``phoskintime-core-model/1``, from PhosKinTime's own plan.

#### `phoskintime_core.export.plan_extras`

```python
def plan_extras(plan) -> dict
```

What the plan adds to the SBML: state order, drive knots, the mechanism file's sha256.

#### `phoskintime_core.export.export_plan`

```python
def export_plan(problem, theta, eff: dict, folder: str | Path) -> tuple[dict, Path]
```

Write ``model.xml`` (PhosKinTime's SBML of the plan at θ) and ``model.core.json`` into ``folder``.

#### `phoskintime_core.export.steady_start`

```python
def steady_start(model: dict, problem, plan) -> None
```

initial_condition_policy "steady_state_all": the SBML's initial amounts are PhosKinTime's rest state at θ; the core model instead carries the guess PhosKinTime starts its rest search from (the System's data-built ...

#### `phoskintime_core.export.write`

```python
def write(model: dict, path: str | Path) -> Path
```

(no docstring)

#### `phoskintime_core.export.read`

```python
def read(path: str | Path) -> dict
```

(no docstring)

### `phoskintime_core.petab_import` (`python/phoskintime_core/petab_import.py`)

PEtab v1 -> ``phoskintime-core-problem/1`` (plain data): the problem PhosKinTime exports for its sbmlsim fit (``phoskintime.networkmodel.exchange.petab.export_problem``), read as written.

#### `phoskintime_core.petab_import.from_petab`

```python
def from_petab(petab_dir: str | Path) -> dict
```

The core problem of a PEtab v1 directory (``problem.yaml`` with one problem, one condition).

#### `phoskintime_core.petab_import.main`

```python
def main(argv=None) -> int
```

(no docstring)

### `phoskintime_core.posterior` (`python/phoskintime_core/posterior.py`)

The posterior of a problem on the core: the log density for an MCMC sampler (zeus, emcee) in one batched call.

#### `phoskintime_core.posterior.LogDensity`

```python
class LogDensity
```

``f(xs)``: :meth:`Problem.log_density` of the rows of ``xs`` (on the parameter scales), with the keyword arguments given here (``value``, ``bounds``, ``threads``, ``lanes``, ``step_control``, ``rtol``, ``atol``, ...

#### `phoskintime_core.posterior.LogDensity.__init__`

```python
def __init__(self, problem: Any, **options: Any) -> None
```

(no docstring)

### `phoskintime_core.report.document` (`python/phoskintime_core/report/document.py`)

The document model: a ``Document`` of blocks whose text is a sequence of inline spans.

#### `phoskintime_core.report.document.Text`

```python
class Text
```

Plain text, escaped by the renderers.

#### `phoskintime_core.report.document.Code`

```python
class Code
```

Literal text in a monospace font, e.g.

#### `phoskintime_core.report.document.Math`

```python
class Math
```

Inline formula, in LaTeX and in Typst.

#### `phoskintime_core.report.document.Cite`

```python
class Cite
```

Citation of the references with these keys.

#### `phoskintime_core.report.document.Ref`

```python
class Ref
```

Reference to the table, figure, equation or section with this label.

#### `phoskintime_core.report.document.Paragraph`

```python
class Paragraph
```

Paragraph of inline spans.

#### `phoskintime_core.report.document.Equation`

```python
class Equation
```

Display equation, in LaTeX and in Typst.

#### `phoskintime_core.report.document.Table`

```python
class Table
```

Table with a caption and a header.

#### `phoskintime_core.report.document.Table.alignment`

```python
@property
def alignment(self) -> str
```

The alignment characters, one per column.

#### `phoskintime_core.report.document.Figure`

```python
class Figure
```

Figure with a caption; ``path`` is relative to the output directory.

#### `phoskintime_core.report.document.Section`

```python
class Section
```

Section with a title and blocks; ``level`` 1 is a top level section.

#### `phoskintime_core.report.document.Document`

```python
class Document
```

Document with a title and blocks.

#### `phoskintime_core.report.document.p`

```python
def p(*parts: str | Inline, key: str='') -> Paragraph
```

A paragraph; a string part is a ``Text``.

### `phoskintime_core.report.render` (`python/phoskintime_core/report/render.py`)

LaTeX and Typst of a document (the Rust crate ``pkt-report``), and the PDF of a Typst file by an external Typst: no compiler is bundled.

#### `phoskintime_core.report.render.escape_latex`

```python
def escape_latex(text: str) -> str
```

Text which LaTeX typesets literally.

#### `phoskintime_core.report.render.escape_typst`

```python
def escape_typst(text: str) -> str
```

Text which Typst typesets literally.

#### `phoskintime_core.report.render.compile_pdf`

```python
def compile_pdf(typ_path: Path | str, pdf_path: Path | str | None=None, *, typst: str='auto', root: Path | str | None=None, font_paths: Sequence[Path | str]=()) -> Path
```

Compile a Typst file to PDF with a Typst found on this machine.

#### `phoskintime_core.report.render.TypstRenderer`

```python
class TypstRenderer(_Renderer)
```

Render as Typst source.

#### `phoskintime_core.report.render.LaTeXRenderer`

```python
class LaTeXRenderer(_Renderer)
```

Render as a LaTeX fragment (``render``) or a standalone document (``render_standalone``).

#### `phoskintime_core.report.render.LaTeXRenderer.render_standalone`

```python
def render_standalone(self, document: Document) -> str
```

The document as a LaTeX document with preamble.

### `phoskintime_core.sbml_import` (`python/phoskintime_core/sbml_import.py`)

SBML -> ``phoskintime-core-model/1`` (plain data, see ``schema/phoskintime-core-model-1.schema.json``).

#### `phoskintime_core.sbml_import.Unsupported`

```python
class Unsupported(ValueError)
```

A construct the format ``phoskintime-core-model/1`` cannot express, named by ``feature``.

#### `phoskintime_core.sbml_import.Unsupported.__init__`

```python
def __init__(self, feature: str, where: str='')
```

(no docstring)

#### `phoskintime_core.sbml_import.Expr`

```python
class Expr
```

libsbml ASTNode -> expression tree, with the model's function definitions inlined.

#### `phoskintime_core.sbml_import.Expr.__init__`

```python
def __init__(self, functions: dict[str, tuple[list[str], Any]] | None=None)
```

(no docstring)

#### `phoskintime_core.sbml_import.symbols`

```python
def symbols(expr: Any, out: set | None=None) -> set[str]
```

The symbols an expression reads.

#### `phoskintime_core.sbml_import.time_breakpoints`

```python
def time_breakpoints(expr: Any, out: set | None=None) -> set[float]
```

Times ``c`` of the comparisons ``time <op> c`` (or ``c <op> time``) in an expression: where a piecewise input changes its piece, so the integrator can stop there.

#### `phoskintime_core.sbml_import.check_expr`

```python
def check_expr(expr: Any, where: str='') -> None
```

Raise ``Unsupported`` if ``expr`` is not a well-formed expression of the format.

#### `phoskintime_core.sbml_import.sha256_text`

```python
def sha256_text(text: str) -> str
```

(no docstring)

#### `phoskintime_core.sbml_import.read_document`

```python
def read_document(sbml: str | Path)
```

(libsbml document, its text) of an SBML file or text; raises on read errors.

#### `phoskintime_core.sbml_import.from_sbml`

```python
def from_sbml(sbml: str | Path, *, extras: dict | None=None) -> dict
```

The core model of an SBML document (file path or text).

#### `phoskintime_core.sbml_import.validate`

```python
def validate(model: dict) -> None
```

Raise ``Unsupported`` / ``ValueError`` if the model is not a valid, self-consistent core model.

