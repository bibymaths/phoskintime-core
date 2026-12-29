# nanobind replaces PyO3 (DECISIONS_PENDING "Decided" 20)

Path: Rust `crates/pkt-capi` (C ABI, cbindgen header) -> thin C++ nanobind module (`bindings/nanobind/`) -> the
unchanged Python package `python/phoskintime_core`. Built with scikit-build-core + CMake; `STABLE_ABI`,
`requires-python >= 3.12` (owner: DECISIONS_PENDING "Decided" 25).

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

As built (it replaces the first draft's typed buffers, option structs and `PktResult`):

- **Handles:** opaque `PktModel`, `PktProblem`, made by `pkt_model_from_json` / `_from_sbml` and
  `pkt_problem_from_json` / `_from_file` / `_from_petab`, freed by their `_free` (null allowed). Immutable after
  loading, so calls on one handle may run concurrently.
- **Calls:** `pkt_model_call`, `pkt_problem_call`, `pkt_function_call(handle, name, args, control, &out)`. `args` is a
  dict of the Python method's keyword arguments and `out` its result, both `PktValue` trees (none, bool, int, float,
  str, list, tuple, dict, f64 / u64 / bool arrays, model handle). A new argument or result field needs no new C
  function or struct. Array results are owned by the tree: the C++ side wraps them for NumPy without a copy, with the
  tree as their owner.
- **Errors:** every fallible call returns `PktStatus` (the core's four classes, PANIC, TYPE_ERROR, VALUE_ERROR,
  CANCELLED, CALLBACK, OS_ERROR, NOT_FOUND, PERMISSION); the message is `pkt_last_error()`, thread-local. Every call
  is under `catch_unwind`.
- **Callbacks:** `PktControl { progress, cancel, user }`, function pointers called from any thread. The C++
  trampoline takes the GIL, keeps a raised exception and returns non-zero; the core stops, the call returns CALLBACK
  or CANCELLED and C++ rethrows or raises `Cancelled`. A C++ exception never unwinds into Rust.
- **Threading / GIL:** C++ converts the arguments, releases the GIL around the ABI call and builds the results with it
  held. No Python object is touched in Rust. Free-threaded CPython: not a target.
- **Split:** defaults and value checks are Rust's (`crates/pkt-capi`, moved from `pkt-py`); C++ binds the signatures
  (a spec string per method, bound as PyO3 binds them) and checks and converts types (`bindings/nanobind/src`).
- **Header:** `crates/pkt-capi/include/pkt_capi.h`, committed, regenerated by
  `cbindgen --config crates/pkt-capi/cbindgen.toml --crate pkt-capi -o crates/pkt-capi/include/pkt_capi.h crates/pkt-capi`;
  CI must diff a fresh one against it (not yet in CI).

## Build layout

- `crates/pkt-capi`: `staticlib` (linked into the module); root workspace member, `jit` feature off by default, on in
  the Python build.
- `bindings/nanobind/`: `CMakeLists.txt` (runs `cargo build --release -p pkt-capi --features jit --locked`, then
  `nanobind_add_module(_core STABLE_ABI NB_STATIC ...)`, installs `phoskintime_core` with `_core`), `src/`, `tests/`,
  `pyproject.toml` (scikit-build-core; `requires-python >= 3.12`, one `cp312-abi3` wheel per platform).
- The sdist and the manylinux wheel: see "Status". Cross builds need C++17, CMake and cargo.

```
CARGO_TARGET_DIR=<dir> pip wheel --no-deps bindings/nanobind -w <out>     # the package's wheel
cmake -S bindings/nanobind -B <build> -DPython_EXECUTABLE=<venv>/bin/python && cmake --build <build>
cmake --install <build> --prefix <stage>                                  # <stage>/phoskintime_core for PYTHONPATH
# against PyO3 (a venv with the maturin wheel):
PKT_NB_SO=<stage>/phoskintime_core/_core.abi3.so <venv-pyo3>/bin/python -m pytest bindings/nanobind/tests
```

## Status

Every call of the inventory is ported (port order 1-8). `bindings/nanobind/tests` compares both call by call (133
of 133); `tools/bits_b0.py` differs only in docstrings and text signatures. Measured 2026-12-29 on x86-64 Linux at
`49065eb` plus the commits that add this paragraph:

- **Release build:** `tools/nanobind_sdist.py` makes the sdist (tracked files only); `tools/nanobind_manylinux.sh`
  builds the cp312-abi3 `manylinux_2_28_x86_64` wheel from it (PyPA image; `auditwheel repair`; newest symbol
  GLIBC_2.28). Not built: aarch64, musllinux, macOS, Windows.
- **Installs:** the wheel on CPython 3.12 and 3.13, the sdist built from source on 3.12, and the PyO3 module:
  `python/tests` 247 passed, 1 failed, 1 skipped (needs the `phoskintime` package) on the wheel. The failure,
  `test_from_sbml_is_the_exporters_model[model_a]`, is in the core, not in a binding.
- **Deadlock found and fixed:** the first array calls of a process from several threads hung the nanobind module
  (numpy's objects were looked up under a function-local static's guard, and the lookup releases the GIL). Gate B4
  found it; `python/tests/test_first_call_threads.py` reproduces it. The PyO3 module did not have it.
- **Memory:** ASan + UBSan on the C++ module and ASan on `pkt-capi` (nightly `-Zsanitizer=address`, linked with
  GCC's libasan; the C++ with `-fsanitize=address,undefined`), `python/tests`, `bindings/nanobind/tests` and the
  `pkt-capi` tests: no error, no undefined behaviour reported, no leak from this code. The one finding, the
  signatures' one-time metadata (held nowhere a leak checker looks), is now kept in a list.
  To repeat: build with `-DCARGO=<a wrapper that runs cargo +nightly --target ... and copies libpkt_capi.a to
  release/>`, then run Python with `LD_PRELOAD="libasan.so libstdc++.so"` and `PYTHONMALLOC=malloc`.
- **Gates on both bindings:** see "Gate parity" below.

### Gate parity

Each was run on the PyO3 build and on the nanobind wheel's module (two trees of the same commit,
`.ref-env-074`, BLAS threads 1) and the result files compared value by value without times, hosts and file hashes.
This compares the bindings; it does not renew a gate's verdict.

| run | values compared | differences | verdict on both |
|---|---|---|---|
| priors (`gates/priors_petab.py`) | 16 | 0 | pass |
| B7 E (`b7_density.py`) | 598 | 0 | pass |
| B7 N (`b7_laplace.py`) | 719 | 0 | pass |
| B7 S (`b7_zeus.py`, k1s10 and tgfb_net_small_tf) | 55 | 0 | pass (chains identical) |
| B2 (`b2_steady.py`, on `runs/g1_12_steady`) | 1100 | 0 | fail: B2-2 (those exports are not the ones of the recorded pass) |
| B3 (`b3_scan.py`, 24 mechanisms without methylation_chain) | 2135 | 0 | pass |
| B1 (`b1_model.py` e_sim, e_sbml, n; 24 mechanisms) | 1027 | 0 | fail: e_sim (`pktcore-run` of these jobs now shares the step size over a batch) |
| G2 points through the binding: 9 data sets at x_nominal and the reference's best start, `evaluate`, `residuals_and_jacobian`, `from_petab` | all hashes | 0 | (no verdict) |
| B4's calls: sensitivities (8 parameters), design rows, batch, bands, 25 mechanisms | all hashes | 0 | (no verdict) |
| B8 (`b8_gsa.py`), stopped after 11 mechanisms on each | verdict lines of the 10 mechanisms done on both | 0 | all pass (partial) |
| B2-4 exact (`b2_4_exact.py`), stopped after 13 of 24 mechanisms | 13 result lines | 0 | 13 pass (partial) |

Not completed: the rest of B8 and B2-4 (hours of reference-side work), `b4_sens.py` itself (its finite differences ran for over half an hour without finishing the second
mechanism), B1's timed `batch` part, B9.

### Left before PyO3 can be removed

1. **Root `pyproject.toml`:** the one `tools/nanobind_sdist.py` writes (scikit-build-core,
   `cmake.source-dir = "bindings/nanobind"`, `requires-python >= 3.12`), plus the maturin file's classifiers, URLs
   and pytest options; an `sdist.include`/`exclude` list so that the sdist comes from the root and the staging
   script goes. This drops CPython 3.11.
2. **Development build:** the gates and tests import `_core` from `python/phoskintime_core` (`maturin develop` put
   it there). `cmake --install` into `python/` would overwrite the sources and `_web` links, so add an option (or a
   script) that copies only `_core.abi3.so` there.
3. **Tests:** move `crates/pkt-py/tests`, the `#[cfg(test)]` tests of `common.rs` and the `pktpy_dump` example to
   `pkt-capi`; `python/tests/conftest.py`'s build instructions and `PKTPY_DUMP_BIN` default with them.
   `bindings/nanobind/tests` goes with PyO3.
4. **CI (`.github/workflows/ci.yml`):** the `python` job installs with scikit-build-core (C++17 compiler, CMake),
   drops `cargo test` of `pkt-py` and its cache paths; the `licences` job drops the `pkt-py` manifest; add the
   `cbindgen` header diff; add a wheel and sdist job (on GitHub `cibuildwheel` can use Docker, not needed
   locally).
5. **Docs and tools:** every `maturin` / PyO3 mention (`grep -ri "maturin\|pyo3"`: README-level docs,
   `docs/{ARCHITECTURE,INTEGRATION,PYTHON_API,PHOSKINTIME_REPLACEMENT,BIFURCATION_DESIGN,LICENCES}.md`,
   `gates/{b1_model,priors_petab}.py`, `tools/{check_develop.sh,check_import_parity.py,check_loss_cost.py}`), and
   the `exclude` entry in the root `Cargo.toml`.
6. **Gates not run on nanobind:** B9 (needs the wasm builds and browsers) and those listed above as not completed. Gates that run only the CLI (G1, G2,
   G3, G5) do not load a binding.

## Tests

- Reuse `python/tests` unchanged: it is the acceptance suite, run against the nanobind `_core` once names match.
  Error messages and types are compared by those tests; do not edit them to fit the port.
- While both exist: `bindings/nanobind/tests/test_bits.py` compares each ported call with PyO3 bit for bit.
- Gates that go through the bindings are rerun on the nanobind build before PyO3 is removed; until then `not run`.
- `crates/pkt-py/tests/api.rs` and the `#[cfg(test)]` tests in `common.rs` move to `pkt-capi` (callback tests become
  C ABI tests with C function pointers). The `pktpy_dump` example (used by `conftest.py`) moves too.
- `crates/pkt-capi/tests/abi.rs`: misuse, a call and its value, the callbacks. Still to add: a leak check
  (ASan / valgrind) of handle and value free.

## Deleted at the end

`crates/pkt-py/` (crate, its `Cargo.lock`, example, tests), maturin and PyO3 config in `pyproject.toml`, the
`exclude` entry in `Cargo.toml`, the pyo3/rust-numpy rows in `docs/LICENCES.md`, and every maturin step in CI,
`gates/`, `tools/`, README and docs (`grep -ri "maturin\|pyo3"`).

## Typed entries (small, frequent calls)

The value tree costs about a microsecond per call, more than PyO3's extraction. `simulate` (without `changes`), `rhs`,
the properties, `log_density`, `residuals`, `jacobian` and `residuals_and_jacobian` therefore have typed C entries
(`crates/pkt-capi/src/typed.rs`: plain arguments, borrowed input buffers copied once in Rust, caller-owned outputs) and
`METH_FASTCALL` methods (`bindings/nanobind/src/typed.cpp`). Every other call, and `simulate` with `changes`, takes the
tree. `bindings/nanobind/tests` compares both routes with PyO3 call by call.

