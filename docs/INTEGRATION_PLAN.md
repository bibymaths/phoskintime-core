# Integration plan: phoskintime-core as PhosKinTime's default backend

Small steps for PhosKinTime's branch `core-replacement`; the owner approves each one on its own. Nothing here has been
changed in PhosKinTime or run. All `path:line` refer to `origin/core-replacement` at `4dca548` (it equals its base:
`git diff 4dca548 origin/core-replacement` is empty). Paths without a top folder are under `phoskintime/networkmodel/`.
Core API names are those of `python/phoskintime_core` (nanobind build, `bindings/nanobind`, `docs/NANOBIND_PLAN.md`).
The diff sketches are sketches: not compiled.

## Rules for every step

- **Switch.** One run option, `backend` (`[networkmodel] backend`, flag `--backend`), values `core` and `sbmlsim`.
  `sbmlsim` means today's stack (libroadrunner for simulation and steady states, sbmlsim / sbmlsim-core for fits and
  uncertainty). Steps 1-12 default to `sbmlsim` (opt-in); step 13 makes `core` the default with `sbmlsim` as the
  fallback. Until a step lands, its area uses today's stack under either value.
- **Fallback.** Under `core`, fall back to today's stack, with one logged line naming the reason, when
  `phoskintime_core` is not importable, or the core refuses the input (`UnsupportedError`, `InvalidError`, or an
  adapter rule below). Never fall back on a failed solve: it stays a failure (`SolveFailedError` re-raised as the
  `RuntimeError` callers catch today). `metadata.json` records the backend used per area and the fallback reason.
- **Unchanged.** Equations, objective, likelihood, priors, bounds, θ / state / observable order, output file names and
  columns. `fit/objective_np.py` stays the independent scorer. libroadrunner stays the conformance reference.
- **Tests.** Only PhosKinTime's unit tests and invented inputs (`sim/golden/`, `tests/synthetic_network.py`,
  `tests/small_systems.py`). No real data, no `phoskintime run` on real data. Tests that need the core use
  `pytest.importorskip("phoskintime_core")`, and the existing suite must stay green with the package absent.
  Comparisons: 1e-6 relative to the scenario's largest value (the conformance suite's rule and the owner's).
  A skipped test is `not run`, not a pass.

## Dependency changes (step 1; nothing removed before step 13)

- `pyproject.toml`: optional extra, not a runtime dependency (the package is not published; a runtime dependency would
  break `pip install phoskintime`):

```diff
 [project.optional-dependencies]
+core = ["phoskintime-core==0.1.0"]        # not on PyPI until the core is released
```

- `pixi.toml`: a feature and environment of its own, so the default environment and its lock are untouched. The wheel
  is built from this repository (`tools/nanobind_manylinux.sh`, or `pip wheel bindings/nanobind` with cargo and C++17):

```diff
+[feature.core.pypi-dependencies]
+phoskintime-core = { path = "<local wheel>" }     # owner: where the wheel lives until release
+[environments]
+core = { features = ["core", "dev"] }
```

- Limits: `requires-python >= 3.12` (PhosKinTime pins 3.14; the wheel was tested on 3.12 and 3.13, not 3.14);
  built for linux x86-64 only (`platforms` also lists osx-64 and osx-arm64: there the fallback applies);
  the root `pyproject.toml` here builds it with scikit-build-core (PyO3 / maturin removed 2026-12-29).
- libsbml, libroadrunner, sbmlsim, sbmlsim-core, sbmlutils stay. Removing them is Part 1.5 of
  `docs/PHOSKINTIME_REPLACEMENT.md` and not part of this plan.

## Steps

### 0. Test the wheel on Python 3.14 (this repository; no PhosKinTime change)

PhosKinTime requires 3.14; the cp312-abi3 wheel has been tested on 3.12 and 3.13 only. Build it
(`tools/nanobind_manylinux.sh`), install it with NumPy into a clean 3.14 environment and run `python/tests`. Step 1
waits for a `pass`; status now: `not run`.

### 1. Opt-in switch; core for plain simulation only

- **Touches.** `run/options.py:67-69` (`OPTIONS`); `phoskintime/config_loader.py:460` (`_NETWORKMODEL_TOP_LEVEL_KEYS`,
  if it does not take registry keys itself); `configs/config.toml:170`; `sim/simulate_sbml.py:146` (`SbmlModel._build`),
  `:193` (`set_parameters`), `:249` (`simulate`), `:567` (`model_of`); new `sim/core_runtime.py`; `pyproject.toml`,
  `pixi.toml` (above).
- **Change.**

```diff
 # run/options.py
+    _opt("backend", "choice", "sbmlsim", "Numerical backend: sbmlsim (today's stack) | core (phoskintime-core; "
+         "simulation only so far).", choices=("sbmlsim", "core"), run_default="sbmlsim"),

 # sim/core_runtime.py (new)
+def build(sbml, plan):                      # None: use roadrunner, reason logged
+    from phoskintime_core import Model
+    from phoskintime_core.export import plan_extras
+    return Model.from_sbml(sbml, state_order=list(plan.state_map), breakpoints=plan_extras(plan)["breakpoints"])

 # sim/simulate_sbml.py
     def _build(...):
+        self._core = None
+        if backend == "core" and not self._initial: self._core = core_runtime.build(self.sbml, plan)
+    def _constants(self, sys) -> dict:      # the id -> value pairs set_parameters writes today (one function for both)
     def simulate(self, sys, t_eval, *, rtol, atol, max_steps, y0=None):
         t = ...; y0 = ...
+        if self._core is not None:
+            if t.size == 1: return y0[None, :]
+            return self._core.simulate(t, constants=self._constants(sys), y0=y0, t0=float(t[0]),
+                                       rtol=rtol, atol=atol, method="kencarp5", max_steps=max_steps)
```

- **Adapter rules (fallback).** `self._initial` true (initial assignments: `per_layer` rest species, `{P0}`-type
  formulas, derived groups, delay chains): `Model.simulate(y0=...)` replaces state initial assignments with `y0`,
  unlike `start` (see step 4). A parameter id of `_constants` that is not in `Model.constant_ids`: fallback, never
  dropped. `t_eval` not ascending: roadrunner.
- **Stays on roadrunner.** `steady_state`, `rates`, `values`, `rest_report`, every direct `.rr` use, the fit.
  `y0` under `steady_state_all` is still roadrunner's rest state, passed in.
- **Test.** New `tests/test_core_backend.py`: on small systems of the four model families (`tests/small_systems.py`)
  and one `write_network` system, `simulate` under both backends at rtol = atol = 1e-10, max difference <= 1e-6;
  with an invented parameter change; refusal cases log and return roadrunner's array bit for bit; with the option unset,
  the arrays are bit for bit today's.
- **Risk.** `max_steps` counts all step attempts in the core, per output interval in CVODE: a long grid may fail where
  roadrunner passes (test with the default 200000). Species in compartments of size != 1: check amount versus
  concentration. `score_repeats` and `time_resolved.fit_check` see the new trajectory (same objective code; a mixed
  run compares a core fit reference with roadrunner reports until step 3, so tolerance checks there apply).
- **Unchanged.** As above; defaults unchanged, so no behaviour change unless opted in.

### 2. Point evaluations: rates and rule values

- **Touches.** `sim/simulate_sbml.py:548` (`rates`), `:558` (`values`); callers `sim/trajectory.py:104` (`rhs_value`),
  `uncertainty/steady_state_analysis.py:263`.
- **Change.** Under `_core`: `rates` -> `self._core.rhs(t, y, constants=...)`; `values` ->
  `self._core.values(t, y, list(ids), constants=...)`. `rest_report` stays on roadrunner (step 5).
- **Test.** Same systems: rates and every assignment id at invented states, both backends, 1e-6.
- **Risk.** An id `values` reads today that is not a core selection (e.g. a reaction id is one; a unit or compartment
  alias may not): fallback per call. **Unchanged.** Column order (`state_map`).

### 3. The direct `.rr` users and a `core` conformance runtime

- **Touches.** `run/export.py:579-610` (`export_assignments`), `:660` (id set); `sim/time_resolved.py:316-365`
  (`evaluate`); `analysis/mechanistic_insights.py:70-80`; `analysis/posterior_ensemble.py:293-335`;
  `sim/conformance.py:30,65` (`RUNTIMES`, `_run`).
- **Change.** Each use goes through one new `SbmlModel.trajectory(sys, times, y0, ids, rtol, atol, max_steps)`:
  roadrunner's `timeCourseSelections` today, `Model.simulate(times, selections=state_map + ids, ...)` under `core`
  (assignment and reaction ids are selections; ids from `Model.constant_ids` / `reaction_ids`). `conformance` gets
  runtime `"core"` (`Model.from_sbml(apply_structure(model, perts))`, `changes=[(t, {id: v})]`).
- **Test.** `tests/test_sim.py::test_conformance_every_runtime_reproduces_the_golden_trajectories` with `core` added;
  export and time-resolved tables of one invented run, both backends, 1e-6.
- **Risk.** Timed-change boundary semantics against segment-wise roadrunner; reaction ids differ if the core splits a
  reaction over compartments (`__per_<comp>`). **Unchanged.** Table columns and units.

### 4. Models with initial assignments (needs a core change first)

- **Needs from the core.** A start where `y0` sets the initial amounts and state initial assignments are still
  evaluated from them at the call's constants (PhosKinTime's `start`, `:206-233`, and `initial_state`, `:235`).
  Built: `y0_mode="initial"` of `simulate`,
  `simulate_batch` and `initial_state` (`docs/INTEGRATION.md`, "Start states"). The PhosKinTime wiring is open.
- **Touches.** `sim/simulate_sbml.py:206-240`, `model/network.py:771` (`y0`, `per_layer`).
- **Change.** `_build` no longer refuses `self._initial`; `initial_state` -> the new core call (or
  `Model.initial_state(t0, constants=...)` where `y0` is the data state).
- **Test.** A `per_layer` system and a delay chain from `tests/`: initial state and trajectory, both backends.
- **Risk.** Amount / concentration assignment order. **Unchanged.** `initial_condition_policy` meaning.
- **Why this belongs in the core (evidence, 2026-12-29).**
  - It is PhosKinTime's default start, not an edge case. `initial_condition_policy = per_layer` is the default
    (`docs/Documentation/configuration.md:208`; CHANGELOG "N18 closed", owner decision 2026-12-21): a layer measured at
    t0 starts at its measurement, every other layer at its pre-stimulus steady state at the current θ, written as
    initial assignments.
  - PhosKinTime realises it as SBML/roadrunner semantics: `setFloatingSpeciesInitAmounts(y0)` then `resetAll()`, so
    initial assignments are evaluated from the given amounts at the current θ (`sim/simulate_sbml.py:206-233`,
    `initial_state` `:235`). This is the SBML meaning of an initial assignment at t0, not a PhosKinTime extension.
  - The core's `simulate(y0=...)` replaces those states' initial assignments with `y0`. With the core forced as the
    default (integration step 1 trial, throwaway copy), about half the simulations fell back to roadrunner for this
    reason, so the default can't move to the core (step 13) without it.
  - No equation, objective, prior, bound or ordering changes: only the start state's definition is matched. The core
    already has pieces of it: `initial_state(consts, t0)` and `rest_state_at` (`6742281`, INTEGRATION.md "Initial state
    under per_layer"); `rest_report` evaluates initial assignments that set constants from `y` (ACCEPTANCE B2).
  - Verdict: implement it, reusing those pieces, and check it against libroadrunner's `init(...)`+`resetAll` on
    invented fixtures. Implemented in the core (2026-12-29: `python/tests/test_y0_initial.py`).

### 5. Steady state and rest report

- **Touches.** `sim/simulate_sbml.py:266-465` (`steady_state`), `:535-546` (`rest_report`); callers
  `model/network.py:774-800`, `uncertainty/sensitivity_matrix.py:62`, `run/runner.py:672-680`.
- **Change.** `res = self._core.steady_state(t0, guess, constants=..., tol=tol, max_time=..., wall_time=...)` (result
  keys `y, accepted, status, max_abs_rate, min_state, max_real_eigenvalue, stability_checked, reason, wall_time_s`);
  map them into `last_steady_state`, return `None` when not accepted (callers raise the same `SteadyStateError`).
  `rest_report` -> `Model.rest_report`, keys kept. The core has one rest solve for the current
  `steady_state_method` values; the legacy v0.7.x `newton` stays roadrunner (old runs only).
- **Test.** `tests/test_steady_state_{report,v57,v65,phospho,export}.py` under both backends; rest states 1e-6.
- **Risk.** Accept / reject rule near zero eigenvalues and above 1000 states differs (core gate B2-4 is `not run`:
  `GATES.md`); parameter draws near the boundary may flip. **Unchanged.** Tolerance, rule names, message text.

### 6. Fit: SciPy engine on the core's problem

- **Touches.** `fit/fit_scipy.py:66-74` (`_prepared`), `:81-112` (`_one_start`), `:115-160` (`fit`);
  `fit/fit_sbmlsim.py:53-79` (`write_problem`, reused unchanged).
- **Change.**

```diff
-    problem, _ = load_sbmlsim(yaml_file)
+    if backend == "core": problem, _ = phoskintime_core.backend.load_petab(folder / fs.PETAB_V1)
     problem.initialize(settings)        # residuals, optimizer_jacobian, cost_least_square, to_scale unchanged
```

  Starts stay `problem_sbmlsim.start_values(...)` (the core's designs use other random streams), and `_store_run`
  keeps sbmlsim's problem so run files are identical in format.
- **Test.** `tests/test_fit_scipy_runner.py` (`PHOSKINTIME_E2E=1`, synthetic network) with `backend = "core"`:
  same starts, objective no worse than sbmlsim's within 1e-6, resume works.
- **Risk.** The core's Jacobian is exact, sbmlsim's a difference quotient, so end points differ slightly;
  `fixed_tau` correlation and pre-equilibration are refused in some forms (fallback). **Unchanged.** Objective,
  priors, bounds, order (the problem is PhosKinTime's own PEtab export).

### 7. Fit: native core engine

- **Touches.** new `fit/fit_core.py` (`fit`, `unsupported`, `RUNS_DIR = "optimization/core_runs"`);
  `fit/__init__.py:10` (`ENGINES`); `run/options.py:69` (`fit_engine` gains `core`); `run/runner.py:1071-1090`
  (`backend = "core"` with `fit_engine = "sbmlsim"` selects it); `fit/fit_sbmlsim.py:306` (`score_repeats`, reused).
- **Change.** `problem.fit(starts, threads=cores, ftol=, xtol=, gtol=, max_nfev=)` (`CoreProblem.fit`); each start
  written with sbmlsim's `_store_run` as in step 6; status `limit` -> `budget_exhausted`; `unsupported` lists
  nothing for `differential_evolution` (`fit(algorithm=, size=, seed=, indices=)`); `fit_timeout` is `max_seconds`, resume is
  `runs.missing_runs`.
- **Test.** `tests/test_fit_engines.py` (engine listed, refusals) and the E2E test of step 6 with `fit_engine = "core"`.
- **Risk.** Optimizer (`ptrf`) differs: minima compared statistically across starts. **Unchanged.** As step 6.

### 8. Profile likelihood refits

- **Touches.** `uncertainty/profile_walk.py:249-292` (`_load`, `_init`, `_refit`); `uncertainty/profiles_sbmlsim.py:83`
  (`_settings`), `:108-129` (`_refit`).
- **Change.** `_load` uses `backend.load_petab`; `_refit` passes `jac=problem.optimizer_jacobian` in place of
  `diff_step`, or `CoreProblem.fit_start(start, held=[index])`. The reference refits use step 7's engine. The walk
  itself stays PhosKinTime's.
- **Test.** `tests/test_profile_walk.py`, `tests/test_profile_data_only.py` on their invented problems, both backends:
  profile costs 1e-6, same interval ends.
- **Risk.** Exact Jacobian changes paths near bounds. **Unchanged.** Walk rules, thresholds, seeds, CSV columns.

### 9. Laplace and empirical Bayes

- **Touches.** `uncertainty/posterior_sbmlsim.py:128-175` (`run_posterior`);
  `uncertainty/empirical_bayes_sbmlsim.py:62-108` (`_fit_and_laplace`).
- **Change.** Import `fisher_information`, `posterior_laplace` from `phoskintime_core.backend` and pass the problem of
  `load_petab`; the fit inside empirical Bayes is step 7.
- **Test.** `tests/test_empirical_bayes_sbmlsim.py`, `tests/test_empirical_bayes_squarem.py` and `posterior.json` of
  an invented problem, both backends: covariance within 1e-4 (`ACCEPTANCE.md`), same pids and problem list.
- **Risk.** The prior Hessian is exact in the core and differs near bounds (documented, `docs/INTEGRATION.md`); the
  core refuses where noise depends on x. **Unchanged.** `posterior.json` schema, rank tolerance.

### 10. MCMC log density

- **Touches.** `uncertainty/posterior_zeus.py:78-160` (`_problem`, the target's `__call__`), `:312` (`run_chain`).
- **Change.** Target = `Problem.log_density(xs, value=..., step_control="per_lane", threads=...)` or
  `phoskintime_core.posterior.LogDensity(problem)` with zeus `vectorize=True`.
- **Test.** `tests/test_posterior_zeus.py`: density equal to today's at invented points (1e-6), short seeded chain.
- **Risk.** Chains are not bit for bit across backends (compare means within 2 Monte-Carlo errors). **Unchanged.**
  Priors, box, streams, checkpoint files.

### 11. Scans, draws and experiments

- **Touches.** `sim/run.py:84-200` (`_simulation`, `_simulate_one`, `simulate`); `app/explorer.py:867` (`run_scenarios`),
  `:903` (`_worker_main`), `:993` (`run_gp_bands`), `:1045` (`run_bands`); `analysis/posterior_ensemble.py:328-335`.
- **Change.** A job per sample: `{"model": Model.from_sbml(apply_structure(...)), "times": t, "constants": values,
  "changes": [(t, {...})], "selections": variables}` run by `phoskintime_core.scan.run_scenarios(jobs, threads=,
  rtol=, atol=, progress=, cancel=)`, or `Model.scan` for one model with many draws. `Result.engine` names the core.
- **Test.** `tests/test_sim.py` (knockout, inhibition window, draws and bands), `tests/test_explorer_pipeline.py`,
  `tests/test_explorer_generated.py`, both backends at `sim.run.TOLERANCES`, 1e-6.
- **Risk.** A failed draw is NaN plus `error`, where sbmlsim raises: keep today's handling. **Unchanged.** Quantiles,
  spec files, bundle columns.

### 12. Sensitivities, bands, design

- **Touches.** `sim/bands.py:220-440` (`covariance`, `percentile_band`, `delta_band`), `:440-505`
  (`forward_sensitivities`, `ensemble_curves`); `uncertainty/sensitivity_matrix.py:38-70` (`solve`).
- **Change.** `forward_sensitivities` -> `Model.sensitivities`; bands -> `phoskintime_core.percentile_band` /
  `delta_band`; `sensitivity_matrix.solve` -> step 1's `simulate`, or `Model.design_rows` in place of its differences.
- **Test.** `tests/test_bands.py` and the design-matrix tests under both backends (sensitivities 1e-5).
- **Risk.** Band definitions must match (check argument meaning before swapping). **Unchanged.** Parameter order.
- **Not here.** Morris / Sobol (`sim/sensitivity.py`, `analysis/temporal_sensitivity.py`,
  `uncertainty/sensitivity.py`): `phoskintime_core.gsa` exists but its random streams differ from SALib's and
  sbmlsim's; a separate step once the owner accepts statistical rather than point parity.

### 13. Make `core` the default

- **Touches.** `run/options.py` (default `core`, `run_default` stays `sbmlsim` for old runs); `configs/config.toml`;
  `pyproject.toml` / `pixi.toml` (core becomes a normal dependency, only after the core is released).
- **Change.** `_opt("backend", "choice", "core", ...)`; sbmlsim and libroadrunner stay as the fallback.
- **Test.** The whole suite in the `core` environment with `backend = "core"` and again with `"sbmlsim"`; the E2E
  runs on the synthetic network; the owner's gates in `GATES.md` for the areas used (G3, B2, B5-B7) `pass` first.
- **Risk.** Users without the wheel (macOS, unreleased package) silently-but-logged use the old stack.
  **Unchanged.** Old run folders rebuild with `sbmlsim`.

## Gaps: what is genuinely missing

Reconciled with `docs/PHOSKINTIME_REPLACEMENT.md` (items B0-B9, S4, X, A, P) and `GATES.md` at `477efee`. Gate
statuses are the recorded ones; none was rerun for this plan.

| Call site | Item, gate (status) | Missing, and where it would go |
|---|---|---|
| `sim/simulate_sbml.py:206-240`, `model/network.py:771`: `y0` as initial amounts, state initial assignments evaluated from them | B1 (pass; does not cover this) | built: `y0_mode="initial"`; no gate (step 4: wiring) |
| `exchange/petab.py:681-699` (`convert`, v1 to v2) | gate PW (pass) | built: `_core.petab_v1_to_v2(<v1>/problem.yaml, <v2>)`; the wrapper still copies `prior_correlation.json`; no linting (no gate for the wiring) |
| `fit/fit_sbmlsim.py:280`, `fit/fit_scipy.py:110` (`_store_run`): run files, resume by run index | B5; G2 pass, G3 fail (one data set, rate) | built: `python/phoskintime_core/runs.py`; no gate (steps 6-7: wiring) |
| `fit/fit_sbmlsim.py` option `differential_evolution` | B5; DE gate (`gates/results/de_gate.json`) | built: `optimizer="de"`, `backend` (`algorithm=DIFFERENTIAL_EVOLUTION`), `runs.store_run` (`fit_timeout`: built, `max_seconds`; `fit_residual`: built in `backend`) |
| `fit/fit_pypesto.py` under adjoints, models with events | issue #9; no B item | built: `Compiled::gradient`, `Model.adjoint_gradient` (gradient of `sum(weights * values)`); `gates/results/adjoint_events.json` pass. Refused: event delays, `delay()`, compound state triggers, steady-state starts. PhosKinTime wiring not done |
| `exchange/experiments.py:95-152` (`Simulation.to_dict/from_dict`) | S4; no gate | `pkt-sbml::experiment` (not written) |
| `exchange/experiments.py:184-187`, `sim/sensitivity.py:234-316`, `analysis/temporal_sensitivity.py`: `SensitivityResult`, netCDF, charts, `Formula` observables | B8 (pass: designs, indices, reductions) / S6-S8 | result class and netCDF in `python/phoskintime_core` (beside `gsa.py`) |
| `exchange/sbml_model.py:196-560` (sbmlutils factory: units, annotations, notes, creators), `sim/bands.py:283` (distrib) | X1, X2; R-X1 **fail** (latest rerun: steady-state starts), writer at all levels not run | built: `phoskintime_core.write_sbml(model, metadata=...)` (units, names, SBO, notes, annotations, creators, distrib). Missing: units on numeric literals, several compartments, named function definitions, ORCID (the core model does not hold the first three) |
| `app/explorer.py:2011-2025` (`validate_doc`) | X3 validator, **fail** (one recorded libSBML difference) | built: `phoskintime_core.validate_sbml` (`modeling_practice=False, units=False, strict_units=False` for the explorer's check) |
| `exchange/sedml.py`, `exchange/combine.py`, `exchange/uniprot.py` annotations | Part 3, E; no gate | `pkt-standards` (SED-ML L1V3/L1V4 and OMEX, `phoskintime_core.sedml` / `.omex`; UniProt annotations not written) |
| `app/panels.py`, `app/figure.py`, `sim/panels_bundle.py`: panel declarations, bundle writer, front end | A1, A3; no gate (the engine is B9, **pass**) | built: `pkt-app`, `web/`, `phoskintime_core.app` (`docs/APP.md`, with what is left out); no gate; PhosKinTime does not yet write a declaration |
| `phoskintime/config/progress.py:35,148-149`: reporters, event file | P1; callbacks pass under B3, B9 | `python/phoskintime_core/progress.py` (not written) |

Not gaps (the core has them; only wiring or a gate is open):

- **Steady state.** The core's own rest solve (pseudo-transient continuation, then Newton; `crates/pkt-sim/src/steady.rs`).
  G1 steady_state_all passes (its reference used `simulation+newton`); B2 fails on B2-4 as first run, re-judged `not
  run`. roadrunner's NLEQ2 (`steady_state_method = "newton"`) is only for rebuilding old runs.
- **Scans, draws** (B3, pass); **sensitivities, design rows, bands** (B4, built, not run); **global sensitivity** (B8,
  pass); **profiles** (B6, `Problem.profile`, no gate; the legacy adaptive walk is retired by B6, not ported).
- **Laplace, MCMC density** (B7, pass; Laplace takes noise that depends on x, the sbmlsim surface refuses it).
- **Start designs** (`CoreProblem.start_values`, the core's own random streams) and **robust losses** (gate R-B5
  **fail**, 169 of 176 invented cases; no effect on PhosKinTime's likelihood and posterior fits).
- **Reports** (R1, pass; `phoskintime_core.report`, `compile_pdf` runs an external Typst): for
  `analysis/posterior_ensemble.py:608-680`, a later wiring step.
- **Browser engine** (B9 and A2 wasm, pass) for `sim/web.py`; its Node runner replaces `run_node`.
- **libsbml model editing** (`app/explorer.py`, `app/extrapolation.py`, `app/sbgn.py`): stays; the edited SBML is read by
  `Model.from_sbml`.

## Owner decisions needed

1. Where the core wheel lives until release (step 1).
2. Whether the flip (step 13) waits for steps 4 and 5 or ships with fallbacks.
3. New random streams for start designs and global sensitivity, or point parity (steps 7, 12).
