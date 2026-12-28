# nanobind replaces PyO3 (DECISIONS_PENDING "Decided" 20)

Path: Rust `crates/pkt-capi` (C ABI, cbindgen header) -> thin C++ nanobind module (`bindings/nanobind/`) -> the
unchanged Python package `python/phoskintime_core`. Built with scikit-build-core + CMake; `STABLE_ABI` (abi3) on
CPython 3.12+, a version-specific build on 3.11 (nanobind has no stable ABI there; PyO3 gives one abi3 wheel from
3.11, so 3.11 needs its own wheel or `requires-python` moves to 3.12: owner's call at release).

## Inventory of pkt-py's Python surface

Extracted from `crates/pkt-py/src` (`*` marks keyword-only arguments). Also: `_core.__version__`; exceptions
`CoreError` (base `Exception`) with `UnsupportedError`, `InvalidError`, `SolveFailedError`, `InputError`, and
`Cancelled` (base `Exception`, not a `CoreError`; module name `phoskintime_core`); both classes are frozen, pickle by
their JSON document and have `__repr__`.

### `model.rs`

- `Model.from_json(text)` (static)
- `Model.from_sbml(text, *, state_order=None, breakpoints=None)` (static)
- `Model.__reduce__()`
- `Model.json` (property)
- `Model.__repr__()`
- `Model.state_ids` (property)
- `Model.constant_ids` (property)
- `Model.reaction_ids` (property)
- `Model.constants` (property)
- `Model.simulate(times, *, constants=None, changes=(), y0=None, selections=None, t0=0.0, rtol=None, atol=None, method=None, max_steps=None, step_control="shared")`
- `Model.simulate_batch(times, constant_sets, *, changes=(), y0s=None, selections=None, t0=0.0, lanes=4, step_control="shared", threads=0, rtol=None, atol=None, method=None, max_steps=None)`
- `Model.rhs(t, y, *, constants=None)`
- `Model.values(t, y, ids, *, constants=None)`
- `Model.state_jacobian(t, y, *, constants=None)`
- `Model.steady_state(t0, guess=None, *, constants=None, tol=1e-8, max_time=None, wall_time=None, cancel=None)`
- `Model.rest_report(t, y, *, constants=None)`
- `Model.initial_state(t0, *, constants=None)`

### `problem.rs`

- `Problem.from_json(text)` (static)
- `Problem.from_file(path)` (static)
- `Problem.from_petab(yaml_path)` (static)
- `Problem.__reduce__()`
- `Problem.json` (property)
- `Problem.__repr__()`
- `Problem.n_x` (property)
- `Problem.n_residuals` (property)
- `Problem.n_scale_rows` (property)
- `Problem.n_measurements` (property)
- `Problem.parameter_ids` (property)
- `Problem.parameter_scales` (property)
- `Problem.table_ids` (property)
- `Problem.x_nominal` (property)
- `Problem.bounds` (property)
- `Problem.bounds_linear` (property)
- `Problem.nominal_linear` (property)
- `Problem.to_scale(values)`
- `Problem.from_scale(x)`
- `Problem.observable_ids` (property)
- `Problem.state_ids` (property)
- `Problem.t0` (property)
- `Problem.experiments` (property)
- `Problem.reference` (property)
- `Problem.residuals(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `Problem.evaluate(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `Problem.jacobian(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `Problem.residuals_and_jacobian(x, *, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `Problem.simulate(x=None, *, selections=None, times=None, experiments=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

### `fit.rs`

- `Problem.fit(starts, *, threads=1, optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None, loss=None, loss_scale=None)`
- `Problem.fit_start(x0, *, held=(), optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None, loss=None, loss_scale=None)`
- `Problem.start_values(n, *, sampling="loguniform_lhs", seed=0)`
- `start_design(lower, upper, start, log, n, *, sampling="loguniform_lhs", seed=0)`

### `laplace.rs`

- `Problem.laplace(x, *, rank_tolerance=DEFAULT_RANK_TOLERANCE, noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `Problem.posterior_json(x, *, opid="core", sid="laplace", rank_tolerance=DEFAULT_RANK_TOLERANCE, covariance=None, noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `Problem.log_density(xs, *, value="nll", bounds=true, threads=0, lanes=0, step_control="shared", progress=None, cancel=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

### `profile.rs`

- `Problem.profile(x_ref, indices, *, cost_ref, threshold, factor, abort_below=None, restarts=8, jitter=(0.5, 2.0, 6.0), initial_step=0.1, min_step=0.01, max_step=1.0, step_factor=2.0, max_cost_fraction=0.2, max_points=100, seed=42, predictor=false, agree_fraction=1e-3, jump_tolerance=0.5, threads=0, progress=None, cancel=None, optimizer=None, ptrf_structure=None, ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None, max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`

### `sens.rs`

- `Model.sensitivities(times, parameters, *, selections=None, constants=None, changes=(), y0=None, t0=0.0, log_parameters=false, lanes=4, rtol=None, atol=None, method=None, max_steps=None)`
- `Model.design_rows(rows, parameters, *, constants=None, changes=(), y0=None, t0=0.0, log_parameters=true, fold_change=None, log_values=false, floor=0.0, lanes=4, rtol=None, atol=None, method=None, max_steps=None)`
- `Problem.laplace_draws(x, n, *, seed=0, bounded=true, rank_tolerance=DEFAULT_RANK_TOLERANCE, noise="exact", rtol=None, atol=None, method=None, max_steps=None, newton_tol=None)`
- `delta_band(y, jac, cov, *, level=bands.LEVEL, log_state=true)`
- `percentile_band(curves, *, level=bands.LEVEL)`

### `scan.rs`

- `Model.scan(samples, names, times, *, constants=None, changes=(), sample_changes=None, selections=None, keep=None, t0=0.0, lanes=0, threads=0, reductions=(), pooled=(), keep_trajectories=true, quantiles=None, step_control="shared", rtol=None, atol=None, method=None, max_steps=None, progress=None, cancel=None)`
- `run_scenarios(jobs, *, threads=0, rtol=None, atol=None, method=None, max_steps=None, progress=None, cancel=None)`

### `gsa.rs`

- `gsa_morris_sample(d, trajectories, levels, seed, groups)`
- `gsa_morris_select(cube, points, k)`
- `gsa_saltelli(d, n, seed, second_order, skip, groups)`
- `gsa_fast_sample(d, n, m, seed, phases)`
- `gsa_lhs(d, n, seed)`
- `gsa_random(d, n, seed)`
- `gsa_sobol_indices(y, d, second_order, conf_level, count, seed, given)`
- `gsa_morris_effects(cube, y, levels, conf_level, count, seed, given, groups)`
- `gsa_fast_indices(y, d, m, conf_level, count, seed, given)`

### `report.rs`

- `report_render(document, language, standalone)`
- `report_block(block, context, language)`
- `report_escape(text, language)`

### `bif.rs`

- `bif_continue(model, request)`
- `bif_hybrid(model, request)`

### `common.rs`

- `default_options()`
- `method_names()`
- `optimizer_names()`
- `jit_enabled()`
- `jit_available()`
- `set_jit(on)`
- `libm_from_scale(x, scales)`
- `libm_to_scale(values, scales)`

## Behaviour the port must keep (not visible in the signatures)

- Array arguments: anything `numpy.asarray` makes a bool/int/float array, copied as f64; complex, string, object and
  masked arrays (also masked inside lists/tuples) and a wrong number of dimensions raise `TypeError` with the same
  message. nanobind's implicit ndarray conversion would accept complex-to-real, so this stays an explicit check in
  C++ (the `real_array` logic of `common.rs`) before the `nb::ndarray` cast.
- `constants` is any mapping (`.items()`); a change is a pair `(time, mapping)`; `constant_sets` is a sequence of
  mappings or a 2-D array.
- Unknown `step_control` raises `ValueError`; non-callable `progress`/`cancel` raise `TypeError`.
- `SimArgs` defaults differ per class (Problem: fit defaults, KenCarp5 rtol 1e-8; Model: `SimOptions::default()`).
- Outputs are new writable NumPy arrays; dict key order as today.

## C ABI (`crates/pkt-capi`)

- **Handles:** opaque `PktModel`, `PktProblem`; `pkt_x_from_...(..., X **out)` and `pkt_x_free` (null allowed).
  Immutable after loading, so calls on one handle may run concurrently.
- **Errors:** every fallible call returns `PktStatus` (OK, UNSUPPORTED, INVALID, SOLVE_FAILED, INPUT, PANIC; later
  CANCELLED, CALLBACK, IO for `from_file`'s `OSError`); the message is `pkt_last_error()`, thread-local, valid until
  the thread's next failed call. Every body is under `catch_unwind`: no unwinding crosses the boundary.
- **Ownership:** input pointers are borrowed for the call only. Where the size is known before the call, the caller
  allocates the output (NumPy memory, no copy). Where it is not (dicts of fit/laplace/profile/scan results, lists,
  JSON text, per-set error strings), the call returns an opaque `PktResult`: typed entries by name
  (`pkt_result_get_f64(r, key, &data, &ndim, &shape, &strides)`, `_i64`, `_str`, nested results), freed with
  `pkt_result_free`; the C++ side wraps the data in `nb::ndarray` with a capsule that keeps the result alive.
- **Buffers:** `const double *` + counts. Matrices are C-contiguous row-major; C++ converts (copies) strided input
  before the call, so the ABI takes no input strides. Results report `shape` and `strides` (in elements).
- **Strings:** documents as pointer + length (UTF-8); ids and names as NUL-terminated `char *` arrays.
- **Options:** `#[repr(C)]` structs; NaN / null / 0 = the default. Grow them only with a leading `struct_size`
  (add before the first release; `PktSimOptions` of the slice does not have it yet).
- **Callbacks:** `PktControl { int (*progress)(void *user, size_t done, size_t total); int (*cancel)(void *user);
  void *user; }`. They may be called from worker threads. The C++ trampoline takes `nb::gil_scoped_acquire`, calls
  Python, stores a raised exception in `user` and returns non-zero; the core stops, the call returns CALLBACK or
  CANCELLED and C++ rethrows the stored exception or raises `Cancelled`. A C++ exception never unwinds into Rust.
- **Threading / GIL:** C++ converts arguments, releases the GIL (`nb::gil_scoped_release`) around the ABI call, reads
  `pkt_last_error` on the same thread, builds results with the GIL held. No Python object is touched in Rust. Threads
  stay inside a call (`std::thread::scope`), so fork between calls stays safe. Free-threaded CPython: not a target.
- **Logic location:** what `pkt-py` does in Rust today (`api`, batching in `model.rs`, `fit_multistart`, scan, gsa)
  moves into `pkt-capi` (or a plain-Rust `pkt-api` crate below it). C++ only converts types.
- **Header:** `crates/pkt-capi/include/pkt_capi.h`, committed, regenerated by
  `cbindgen --config crates/pkt-capi/cbindgen.toml --crate pkt-capi -o crates/pkt-capi/include/pkt_capi.h crates/pkt-capi`;
  CI must diff a fresh one against it.

## Build layout

- `crates/pkt-capi`: `staticlib` (linked into the module) + `cdylib`; root workspace member, `jit` feature off by
  default so core builds do not change, on in the Python build.
- `bindings/nanobind/`: `CMakeLists.txt` (runs `cargo build --release -p pkt-capi --features jit --locked`, then
  `nanobind_add_module(... STABLE_ABI NB_STATIC)`), `src/*.cpp` (one file per area, as pkt-py's modules),
  `tests/`, `pyproject.toml` (scikit-build-core). The slice installs `phoskintime_core_nb` top level; at the switch
  the root `pyproject.toml` takes over this build and installs `phoskintime_core/_core`.
- To settle at the switch: the sdist must contain the Rust workspace; cross/manylinux builds need C++17, CMake and
  cargo; `-DCARGO` profile settings come from the root `Cargo.toml` (lto "fat").

```
cmake -S bindings/nanobind -B <build> -DPython_EXECUTABLE=<venv>/bin/python && cmake --build <build>
PYTHONPATH=<build> <venv>/bin/python -m pytest bindings/nanobind/tests     # PyO3 module installed by maturin
```

## Port order

1. (done in the slice) `Model.from_json`, `state_ids`, `simulate` without `changes`/`y0`/`step_control`
   (`bindings/nanobind/tests/test_bits.py`: 8 passed against the PyO3 module, x86-64 Linux, CPython 3.14).
2. Shared conversion layer: `real_array` checks, mappings, exceptions under their final names, module functions.
3. Rest of `Model` (changes, y0, batch, rhs/values/jacobian/initial_state, from_sbml, pickling, repr).
4. `Problem` load/properties/residuals/jacobian/simulate (`from_petab` included).
5. `PktResult`; fit, fit_start, start values.
6. `PktControl`; steady_state, log_density, profile, scan, run_scenarios.
7. laplace, posterior_json, laplace_draws, bands, sensitivities, design_rows.
8. gsa, bif, report (report takes Python objects: serialise to JSON in C++/Python and pass text).

## Tests

- Reuse `python/tests` unchanged: it is the acceptance suite, run against the nanobind `_core` once names match.
  Error messages and types are compared by those tests; do not edit them to fit the port.
- While both exist: `bindings/nanobind/tests/test_bits.py` compares each ported call with PyO3 bit for bit.
- Gates that go through the bindings are rerun on the nanobind build before PyO3 is removed; until then `not run`.
- `crates/pkt-py/tests/api.rs` and the `#[cfg(test)]` tests in `common.rs` move to `pkt-capi` (callback tests become
  C ABI tests with C function pointers). The `pktpy_dump` example (used by `conftest.py`) moves too.
- Add: a C ABI misuse test (null pointers, wrong `out_len`), and a leak check (ASan/valgrind) of handle/result free.

## Deleted at the end

`crates/pkt-py/` (crate, its `Cargo.lock`, example, tests), maturin and PyO3 config in `pyproject.toml`, the
`exclude` entry in `Cargo.toml`, the pyo3/rust-numpy rows in `docs/LICENCES.md`, and every maturin step in CI,
`gates/`, `tools/`, README and docs (`grep -ri "maturin\|pyo3"`).
