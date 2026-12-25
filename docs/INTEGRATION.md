# Integration with PhosKinTime

phoskintime-core does not change PhosKinTime (CLAUDE.md rule 1). This file records two things: facts about
PhosKinTime that the core depends on, each with its source, and what PhosKinTime would need in order to use the core.

## Facts confirmed by the PhosKinTime session (2026-12-24)

These come from that session's reading of the code and git history. It ran nothing.

- **Versions.**
  - The gate reference stays **v0.7.4** (`aed9450`), as the owner decided on 2026-12-23.
  - v0.7.5 is released: tag on `a7b9d17` (PhosKinTime PR #114), on PyPI.
  - v0.7.6 is in development. It is issue #115: the run config becomes an object, which changes where tolerances and grids are read from, not their values.
- **v0.7.4 → v0.7.5, with the defaults.** Results are as in v0.7.4:
  - No change to the objective, likelihood, priors, bounds, or state/parameter/observable order.
  - No change to the PEtab v1 export (`exchange/petab.py`, `petab_conditions.py`) or to the sbmlsim stack pins. `lxml>=6,<7` is now declared; it was already a transitive dependency.
  - Special-case changes:
    - `exchange/sbml.py` (`94ce45f`): `{tf.<id>}` may read a TF's own assignments.
    - `model/form_table.py` (`d0ff951`, #111): site codes stay exact past 63 sites.
    - `model/network.py` (`6b98ebf`, #112): data-derived drives are 1 before every sample, but only when `stimulus_time` is set.
  - New opt-in options: `fit_engine = "scipy"` (`fit/fit_scipy.py`, `0d26883`), `value = "tfopt_beta"` (`6d446ef`) and `stimulus_time` (`6b98ebf`).
- **Run folders.**
  - `optimization/sbmlsim_runs/*_run_<k>.json` and `problem/petab_v1` are unchanged in v0.7.5 and in the v0.7.6 work.
  - The SciPy engine writes `optimization/scipy_runs` in the same run-file format.
- **Steady start.**
  - The rule lives in `model/network.py` `System.steady_state_y0`, reached through `sim/simulate_sbml.py` `SbmlModel.steady_state`. (Earlier core notes said `Network`; the correct name is `System`.)
  - It is unchanged from v0.7.4 to v0.7.5 and in the v0.7.6 work.
- **Gradients through the steady start.**
  - The pyPESTO engine uses AMICI pre-equilibration with forward or adjoint sensitivities (`fit/fit_pypesto.py:115-118`).
  - The sbmlsim and SciPy engines take the Jacobian from sbmlsim-core `optimizer_jacobian`. By the evidence it is a difference quotient, not confirmed in sbmlsim-core (see the call-site map below). With finite differences, each perturbed residual re-runs the pre-equilibration.

## Needs: phoskintime-core as PhosKinTime's default backend (owner direction 2026-12-24)

- PyO3 + maturin bindings, with a surface that matches the sbmlsim / sbmlsim-core calls PhosKinTime makes. sbmlsim stays available as the fallback. **Built** for the fit side (2026-12-25): see the next section.
- Call-site map: below. A per-site replaceability list for roadrunner, AMICI and pyPESTO (drop-in / needs-feature / keep) has been asked of the PhosKinTime session (2026-12-24).

## The Python bindings, and what PhosKinTime would change to use them

Nothing in PhosKinTime is changed from here. This section says what exists in this repository and what a later
PhosKinTime change would do. The call sites come from reading PhosKinTime v0.7.4 (`aed9450`) and the SciPy engine
(`fit/fit_scipy.py`) of the current PhosKinTime checkout; nothing of PhosKinTime was run.

### What exists

- **Build.** The crate `crates/pkt-py` (PyO3 0.30, `abi3-py311`) and the root `pyproject.toml` (maturin). The
  wheel holds `phoskintime_core` with the compiled module `phoskintime_core._core`. It is one wheel for CPython 3.11
  and later; PhosKinTime requires 3.14. Commands: `maturin build --release` (a wheel in `target/wheels/`) or
  `maturin develop --release`. Only Linux was built; wasm is out of scope. A wheel built on a newer glibc is tagged
  for it (`manylinux_2_39` here), so wheels for release need a manylinux container (release workflow, not written).
- **Runtime dependency.** NumPy. The exporter modules import python-libsbml themselves when called, as before;
  libsbml is not a dependency of the package.
- **`phoskintime_core._core.Problem`.** Load with `Problem.from_json(text)` / `Problem.from_file(path)`; it pickles as
  its problem document.
  - Properties: `n_x`, `n_residuals`, `n_measurements`, `parameter_ids`, `parameter_scales`, `table_ids`,
    `x_nominal`, `bounds`, `bounds_linear`, `nominal_linear`, `observable_ids`, `state_ids`, `experiments`, `t0`,
    `reference`.
  - Methods: `to_scale` / `from_scale`, `residuals(x)`, `jacobian(x)` and `residuals_and_jacobian(x)` (forward
    sensitivities), `evaluate(x)` (residuals, `data_cost`, `prior_cost`, `cost`, `nll`, `data_by_observable`),
    `simulate(x, selections=, times=, experiments=)`, `fit(starts, threads=, optimizer=, ptrf_structure=, ftol=,
    xtol=, gtol=, max_nfev=, max_iter=)`, `fit_start(x0, held=)`, `laplace(x)`, `posterior_json(x)`.
  - Every call takes `rtol`, `atol`, `method` and `max_steps`. The defaults are the fit's (KenCarp5, 1e-8 / 1e-10,
    optimizer `ptrf`).
  - Its numbers equal the Rust API's and the CLI's bit for bit: `python/tests` compares against `pktcore eval`,
    `pktcore fit`, `pktcore run` and `pktpy_dump`.
- **Errors.** `CoreError` and its subclasses `UnsupportedError`, `InvalidError`, `SolveFailedError` and
  `InputError`, with the core's messages. A failed start in `fit` is a result with status `failed`, not an
  exception.
- **The GIL and threads.** The GIL is released during every Rust call. A `Problem` is immutable and can be shared by
  Python threads. `fit(threads=n)` runs its starts on Rust threads. No thread outlives a call, so a process can fork
  between calls.
- **`phoskintime_core.backend`.** sbmlsim's problem surface over a core `Problem`. It is listed in
  `backend.SBMLSIM_SURFACE`.
  - `load_core(problem.json)` and `load_petab(v1_dir)` return `(CoreProblem, Settings)`, as `load_sbmlsim` returns
    `(problem, settings)`. `load_petab` goes through `petab_import.from_petab`, which needs libsbml.
  - `CoreProblem` has `parameters` (`pid`, `lower_bound`, `upper_bound`, a writable `start_value`), `pids`,
    `bounds`, `opid`, `initialize(settings)`, `to_scale`, `from_scale`, `residuals`, `optimizer_jacobian`,
    `cost_least_square`, `_last_evaluation_failed`, `start_values` and `prior_correlation`.
  - The core's own calls: `fit` (starts in model units, clipped into the box as the SciPy engine does), `fit_start`
    (held parameters), `evaluate` and `simulate`.
  - `fisher_information(problem, settings, ps, ...)` and `posterior_laplace(problem, settings, ps, ...)` take
    sbmlsim's arguments. The second gives `mean`, `covariance`, `standard_deviations`, `pids`, `k`, `problems` and
    `write(path)`, which writes sbmlsim's `posterior.json`.
  - `Settings` has sbmlsim's field names (`objective`, `relative_tolerance`, `absolute_tolerance`,
    `loss_function`, `residual`), so `dataclasses.replace` works on it. sbmlsim's own `FitSettings` objects are
    read by attribute.

### What PhosKinTime would change (a PhosKinTime change, not made here)

1. **A config key and the fallback.**
   - The key: `fit_engine = "core"`, or a `backend` key beside `fit_engine`.
   - Fall back to sbmlsim when `import phoskintime_core.backend` raises `ImportError` (the compiled module is not
     installed).
   - Also fall back when `load_petab` raises `UnsupportedError`: the importer refuses, by name, what the core does
     not implement. The fallback should be logged with the message.
2. **The SciPy engine** (`fit/fit_scipy.py`). In `_prepared`, `load_sbmlsim(yaml)` becomes
   `backend.load_petab(folder / PETAB_V1)`. `problem.initialize(settings)`, `bounds`, `to_scale`, `from_scale`,
   `residuals`, `optimizer_jacobian` and `cost_least_square` are then used unchanged (the backend tests run SciPy's
   `least_squares` this way). The Jacobian becomes exact (forward sensitivities) instead of a difference quotient.
   Two calls still need sbmlsim's problem:
   - `problem.start_values(n, sampling=, seed=)`: sbmlsim's random designs are not reproduced, only `start`.
   - `_store_run(problem=...)`, which writes the run file.
3. **A core fit engine** (`fit/fit_core.py` in `fit.ENGINES`, with `fit`, `unsupported` and `RUNS_DIR`):
   - `write_problem` as now;
   - `backend.load_petab`;
   - starts from sbmlsim's `start_values` (so start k is the same point in every engine);
   - `CoreProblem.fit(starts, threads=cores, ftol=, xtol=, gtol=, max_nfev=)` with `lsq_options`;
   - each start written in the sbmlsim run-file format (`x0`, `x` by pid; `values` per start gives the fitted point
     in model units);
   - `score_repeats` unchanged.
   - `budget_exhausted` maps from status `limit`.
4. **Profiles** (`uncertainty/profile_walk.py`).
   - `_load` uses `initialize`, `parameters` and `to_scale`, which are covered.
   - `_refit` can keep SciPy and pass `jac=problem.optimizer_jacobian` instead of `diff_step`, or call
     `problem.fit_start(start, held=[index])`, the core's TRF with the parameter held.
   - sbmlsim's `profile_likelihood` (the non-walk path) has no counterpart in the bindings.
5. **Laplace and empirical Bayes** (`posterior_sbmlsim.py`, `empirical_bayes_sbmlsim.py`). Import
   `fisher_information` and `posterior_laplace` from `phoskintime_core.backend` and pass a problem from
   `load_petab`. The `ParameterSet` (values by pid) is read as it is. The fit inside empirical Bayes is item 3.
6. **Test the switch.** Compare the core engine against the sbmlsim engine on the G3 data sets before making it the
   default.

### Gaps, and what to check when switching

- **Not covered by the bindings:**
  - a simulator without a problem document. The seam behind `sim/simulate_sbml.py` `SbmlModel` (set_parameters,
    start, simulate, rates, values, steady_state; `Compiled` with `rhs`, `state_jacobian`, `values_at`) has no
    binding: `Problem.simulate` needs a problem;
  - sbmlsim's start designs;
  - run-file writing;
  - `profile_likelihood`;
  - `differential_evolution`, robust losses and the `relative` residual;
  - a time limit (`fit_timeout`);
  - scans, Sobol / Morris (`pktcore::scan`, `pktcore::gsa`) and bands;
  - adjoint gradients.
- **To verify against sbmlsim** (sbmlsim was not read for this):
  - that sbmlsim's optimizer space is the PEtab parameter scale that `to_scale` uses;
  - what sbmlsim's `residuals` returns for a failed simulation (the backend returns NaN and sets
    `_last_evaluation_failed`);
  - that its `LIKELIHOOD` objective is the data rows alone (the backend drops the prior rows);
  - the scale of its Fisher matrix (the backend's is on x's scales).
- **Objective.** A `likelihood` fit or Laplace of a problem that has priors is refused: the core fits and curves
  every residual row of the problem. Export such a problem without priors instead.

## Where PhosKinTime calls its numerical stacks (PhosKinTime session, HEAD `274f7cb`, from reading code only)

Paths are under `phoskintime/networkmodel/`. There are three stacks:
- libroadrunner: PhosKinTime's own simulation, steady states, objective scoring and exports.
- sbmlsim / sbmlsim-core: fit, profiles, Laplace, empirical Bayes, scans and the Explorer.
- AMICI/pyPESTO: optional, fit only.

A fit is optimised in sbmlsim-core or AMICI, then re-scored in roadrunner (`fit/fit_sbmlsim.py:333-339`).

- **Simulation.** Everything goes through `sim/simulate_sbml.py` `SbmlModel`, one per System, cached by `model_of`.
  - `new_roadrunner(sbml)` (:34).
  - `set_parameters` (:191) takes ids from `table.sbml_ids_of`.
  - `start` (:204).
  - `simulate(sys, t_eval, rtol, atol, max_steps, y0)` (:247), on CVODE; returns `(n_times, n_states)` in `plan.state_map` order.
  - `rates` (:546) and `values(ids)` (:556).
  - Default tolerances: `[networkmodel.solver]` 1e-8 / 1e-8, 200000 steps.
  - Direct `.rr` uses to cover:
    - `sim/time_resolved.py:316-362`;
    - `run/export.py:579-610` and `export_S_rates`;
    - `analysis/mechanistic_insights.py:60-80`;
    - `analysis/posterior_ensemble.py:321-331`;
    - `exchange/sbml.py:1329` `verify_rhs`;
    - `sim/experiments.py:479`.
  - Acceptance harness: `sim/conformance.py`, which compares runtimes against golden files at relative 1e-6.
- **Steady state.** Roadrunner only.
  - Entry: `model/network.py:774` `System.steady_state_y0` calls `SbmlModel.steady_state` (`simulate_sbml.py:264`).
  - Method: simulate to rest on a frozen-time copy (`sim/steady.py:140-239`, `rr.oneStep`), optionally polished by Newton with central differences.
  - Eigenvalue check: finite-difference Jacobian, skipped above 1000 states.
  - In fits, `steady_state_all` is instead a PEtab pre-equilibration (condition `c_pre`; `exchange/petab.py:430-436, 509, 588, 726-736`), solved by sbmlsim-core or AMICI.
- **Fit engines.** Selected at `run/runner.py:1071` `engine(fit_engine).fit(...)`.
  - All engines share `write_problem` (`fit_sbmlsim.py:53`): PEtab v1, then v2, then `load_sbmlsim` (`exchange/petab.py:702`). Coordinates are `ln_<sbml id>`.
  - sbmlsim: `run_optimization(...)` (`fit_sbmlsim.py:280`), with no jac and no diff_step.
  - scipy: `least_squares(problem.residuals, x0, jac=problem.optimizer_jacobian, method="trf")` (`fit_scipy.py:85`).
  - pypesto: AMICI on PEtab v1. It uses adjoints above 100 parameters, otherwise forward sensitivities. Under `steady_state_all` it uses integrationOnly (`fit_pypesto.py:96-119`).
  - `optimizer_jacobian`: a **difference quotient by the evidence, not confirmed in sbmlsim-core**. The evidence: sbmlsim's fit default `jac = "2-point"` with step `sqrt(rtol)` (`sbmlsim/fit/optimization.py:125-169`), and `tools/bench_network.py:40-43`.
- **Uncertainty.** Always sbmlsim:
  - profiles (`profiles_sbmlsim.py`; default walk scipy trf with `diff_step`);
  - Laplace (`posterior_sbmlsim.py`, `fisher_information`, `posterior_laplace`);
  - empirical Bayes (`empirical_bayes_sbmlsim.py`);
  - MCMC (`posterior_zeus`), which calls `problem.value` only.
- **Explorer, experiments, web exports.** sbmlsim `Simulator`.
- **Switches.**
  - `fit_engine` (sbmlsim | pypesto | scipy) chooses only the main fit's optimizer.
  - `simulator_backend` (native-jit | native-c | native-tiered) chooses the sbmlsim-core compiler, and only for the Morris analysis.
  - No switch replaces roadrunner, and no environment variable selects a backend.

### Narrowest seam for the core (the PhosKinTime session's proposal; a change in PhosKinTime, not done from here)
1. A simulator behind `SbmlModel` / `model_of`: set_parameters, start, simulate, rates, values, steady_state, initial_state, rest_report. It takes a plan or SBML plus ids and returns `(T, n)` in `state_map` order. Close the `.rr` uses listed above first.
2. A fit engine module in `fit.ENGINES` (fit, unsupported, RUNS_DIR) that reuses `write_problem` and `score_repeats`.
3. Profiles, Laplace and empirical Bayes take sbmlsim's problem object: the core needs an object with the same surface (`residuals`, `optimizer_jacobian`, `value`, `fisher_information`).
4. Test with a `sim/conformance.py` runtime, behind a new config key.

## Can the core replace roadrunner, AMICI/pyPESTO and sbmlsim? (owner question, 2026-12-24)

The site list and the verdicts come from the PhosKinTime session (HEAD `274f7cb`, code reading only). That session
judged each site against a feature list we gave it; it did not look at the core. The **core** column is checked
against this repository at `2b51f06`.

### Drop-in today, if the core simulates the plan JSON
- Simulation:
  - `sim/simulate_sbml.py` build/set/start/`simulate` (:34, 146-262), plus the trajectory users in `sim/trajectory.py`, `run/runner.py`, `run/export.py`, `uncertainty/sensitivity.py:327`, `steady_state_analysis.py:89` and `model/unfitted.py:418`.
  - The steady start (`simulate_sbml.py:264-361` with `sim/steady.py`) and `_RestStart`.
- Fits:
  - sbmlsim `run_optimization` and `fit_once`, for the default single condition.
  - The scipy engine: residuals and the ln θ Jacobian.
  - pyPESTO/AMICI, when the fit has no events with adjoints. The core's fits use forward sensitivities, which cover the RNA-reference time event.
- Uncertainty and design:
  - Profile refits and profile-walk residuals.
  - Empirical-Bayes refits.
  - `sensitivity_matrix.py` (central differences today; exact forward sensitivities in the core).
  - `sim/bands.py`.
- Explorer: states for the explorer and `sim/run.py`, as batched lanes.

### Needs a feature. "Core" says what this repository actually has

| Need | Core |
|---|---|
| RHS at (t, y) (`rates`, `rhs_value`) | Internal only (`Compiled::rates`, `pub(crate)`). A public `rhs(t, y, θ)` is needed. |
| Assignment rules as outputs (`values`, Ptotal_*, synth_*) | **Available**: any assignment id is a selection (`reg_of`); tested in `forward_sensitivities_from_steady_state`. |
| Reaction rates as outputs (`time_resolved.py`, posterior ensembles) | **Available** (`d039b17`): every reaction id is a selection (its kinetic law, after the run); no sensitivities of rates yet. |
| Initial state under per_layer (initial assignments at θ) | **Available**: `initial_state(consts, t0)` and `rest_state_at` (`c7f70bd`). |
| Newton polish with conservation laws | **Available** in another form: `steady.rs` does pseudo-transient continuation and switches to Newton with the exact block Jacobian. Conserved totals are kept exactly. |
| State Jacobian and stability check | **Available**: `rhs`, `values_at`, `state_jacobian(consts, t0, t, y)` (`c7f70bd`); conservation-reduced eigenvalues inside the steady start. |
| Several conditions, each with its own rest state | **Available** (problem `conditions`, a measurement's `condition` / `preequilibration`; `SimOptions.preequilibration`; PEtab condition table and `preequilibrationConditionId`). Limits, each refused by name: numeric condition values only (no parameter names), no species or compartment columns, no condition on a constant an initial assignment sets, no pre-equilibration on a constant an initial assignment to a constant reads, adjoints refuse pre-equilibration. The rest state must be stable (every Jacobian eigenvalue negative, no negative state; PhosKinTime's rule), stricter than sbmlsim's v2 rule (|dx/dt| ≤ 1e-8 + 1e-6|x|): a state that is quiet only because its input is zero is refused. PhosKinTime's steady export shape loads: its `ev_rna_reference` trigger `and(geq(time, t_rna), lt(preeq_flag, 0.5))` is an event time gated by conditions of constants (checked on an invented model of that shape; not yet on a real export). |
| Adjoints with events | **Missing** (issue #9). Forward sensitivities cover time events. |
| `ref_*` rate rule under steady_state_all (`petab.py:495-499`) | To verify against a real `steady_state_all` problem (G2/G3 on such a data set). |
| Correlated `fixed_tau` prior (`petab.py:717-722`) | **Available** as the exported PEtab problem defines it (`037db0b`): `prior_correlation` pairs, the multivariate normal of the members' scores (sbmlsim's `prior_correlation`). Limit: PhosKinTime's own `fixed_tau` term (`fit/priors.py` `_pooled`) fits mu and adds `Σ log Z_k(mu)`, the truncation of each member's prior to its bounds; the export integrates mu out without the truncation (`fixed_tau_marginals`, `petab_correlation`). The two agree where the bounds are far from the members' priors (a reviewer's probe: 2e-16 with bounds 1e-12..1e12) and differ otherwise (5 % on an invented pool with bounds 0.05..20), so a G2 comparison of a `fixed_tau` run against `objective_at_theta_hat` holds only far from the bounds and at the conditional optimum of mu. |
| differential_evolution; losses other than the default | **Missing**. basin's robust losses could be wired up as an opt-in. |
| Fisher information (p × p, ln θ) | **Available**: `pkt_fit::laplace` (`fae93dd`): Fisher JᵀJ and the precision with the exact prior Hessian. |
| Laplace posterior | **Available**: `pkt_fit::laplace` (covariance, sd, undetermined and negative-curvature directions, rank). Not yet: the posterior.json writer (quantiles, contraction). |
| Legacy profile_likelihood walk | **Available**: `pkt_fit::profile` (`29a656e`), PhosKinTime's restart walk with held-parameter refits (`fit_start_held`). |
| Morris / Sobol designs and indices | **Available** (`pkt_fit::gsa`): Sobol' sequence (SciPy's bit for bit, scrambled from the core's own stream), the Saltelli design, S1 / ST / S2 with bootstrap intervals, Morris trajectories and effects (`mu`, `mu_star`, `sigma`, interval of `mu_star`), equal to sbmlsim-core's to 4e-16 on the same values and resamples; runs through `Compiled::scan`. Not yet: FAST, groups of parameters, Morris optimal trajectories, the CLI or bindings. Draws of the same seed differ from SALib's and sbmlsim-core's (other random streams). |
| Backend switch in PhosKinTime | PhosKinTime side: a new config key. |

### Keep in roadrunner or sbmlsim
- PEtab/SBML/SED-ML input and output and conversion.
- The RHS check of the written SBML.
- `sim/conformance.py`: the reference side, and the acceptance test for a core runtime.
- Parity scoring in `fit/objective_np.py` and `score_repeats`.
- MCMC objective values (`posterior_zeus`), until the core runs them.
- The legacy NLEQ2 rebuild.
- Validation, web bundles and SBML editing.

### Where accuracy is limited today, and the core's exact derivatives would change results (PhosKinTime session; "unverified" where marked)
- **Fit Jacobian:** forward difference with step sqrt(rtol) = 1e-4 at rtol 1e-8. Whether sbmlsim-core takes this path is unverified.
- **Profile refits:** the same forward difference.
- **Fisher/Laplace fallback:** central difference with step cbrt(rtol). Which path runs is unverified.
- **Optimizer tolerances:** ftol/xtol/gtol of 1e-12 against an integrator rtol of 1e-8.
- **Steady start:** the Newton polish and the stability Jacobian use central differences, and stability is skipped above 1000 states or past a wall-time limit.
- **`central_jacobian`:** step 1e-4 in ln θ.

## External dependencies the core could cover (PhosKinTime session, develop `0c2947f`, code and docs reading only)

The sizes are the PhosKinTime session's estimates for the core, given that simulation, exact sensitivities and
fitting already exist. They are unverified.

**Owner direction (2026-12-24):** everything in Rust (AVX2, SIMD, wasm) wherever possible, as soon as possible.
The session's "keep" column below is its assessment, not a decision. Where the owner's direction and that
assessment differ, the core builds the Rust version, and PhosKinTime decides when to switch.

**Key finding.** PhosKinTime's post-fit tools (Explorer, `sim/`) edit `model.xml` with libsbml and then simulate it.
For the core to take them over, either:
- **Route A:** PhosKinTime writes the core JSON from its plan and redoes those edits on the JSON (moderate); or
- **Route B:** the core gets a native SBML reader (issue #1). That is moderate for the subset PhosKinTime writes, and large for the full spec plus validation.

| Area | Today | What the core needs | Size |
|---|---|---|---|
| MCMC (`uncertainty/posterior_zeus.py`) | zeus; the log density from roadrunner | Batched log density through PyO3 (zeus vectorize); objective parity (log-fc Gaussian, noise, box); multivariate-normal priors; several conditions | cheap / moderate / cheap / moderate. A Rust sampler is moderate. |
| Profile likelihood (`profiles_sbmlsim.py`, `profile_walk.py`) | sbmlsim, sbmlsim-core residuals, scipy TRF with finite differences | Refits with a parameter held (`walk` already takes a refit callable); correlated priors as Cholesky residual rows; several conditions | cheap / cheap / moderate |
| Fisher, Laplace, empirical Bayes (`posterior_sbmlsim.py`, `empirical_bayes_sbmlsim.py`) | sbmlsim fit.fisher / fit.posterior: forward sensitivities where available, otherwise central differences | JᵀWJ from exact sensitivities, plus the prior Hessian, rank handling and draws; `posterior.json` for its consumers | cheap |
| Experiment design (`sensitivity_matrix.py`) | roadrunner central differences at 1e-12/1e-14 | Observable and design-row sensitivities | cheap |
| Morris / Sobol (`uncertainty/sensitivity.py`, `sim/sensitivity.py`, `exchange/experiments.py`, `temporal_sensitivity.py`) | SALib, sbmlsim.sensitivity, on roadrunner | Batched evaluation of a sample matrix, with per-time and reduced outputs (mean/max/min/last) and failure flags | cheap. Designs and indices in Rust are moderate. |
| SBML read/edit (~30 places) | python-libsbml | Route A or B | moderate to large |
| SBML validation (`sbml_model.py validate_sbml`) | libsbml checkConsistency | A checker for hundreds of spec rules | large |
| SED-ML (`exchange/sedml.py`) | python-libsedml | A writer (moderate); conformance (large) | moderate / large |
| OMEX, annotations (`combine.py`, `uniprot.py`, `gene_ontology.py`) | pymetadata | OMEX writing; registry and web-service lookups | cheap / large |
| SBML writer with units and annotations (`sbml_model.py`, explorer scenarios) | sbmlutils | A writer | large |
| CellML (`exchange/cellml.py`) | sbml2cellml, libcellml | Conversion and validation | large |
| ODE documents (`standards.py`, `posterior_ensemble.py`, `tools/build_equations.py`) | sbmlode 0.3.4 (Markdown/LaTeX/typst) | Documents from the JSON | moderate |

**Explorer, web app, panels** (the PhosKinTime session's map):
- **Explorer simulation.** `Simulator(n_workers=CPUs-2)` at 1e-10/1e-12, called by `run_scenarios`, `run_gp_bands` and serial draws. The core can take this over through PyO3: model reuse, chosen outputs, explicit grids, chunked calls for progress and cancel, and draws as batched lanes. Cheap with Route A.
- **Scans.** Scenarios, GP draws and dose pages can run as lanes. Whether lanes can follow different timed-change schedules is unverified; cheap if it is missing.
- **Bundle export and browser engine** (`sim/panels_bundle.py`, `sim/web.py`). This needs the core in wasm (moderate), a JavaScript host for the web front end's endpoint contract (moderate; the contract has not been read) and an exporter of its own (moderate). Interpreting the JSON in wasm needs no per-model compile.
- **Bands.** Joint draws as lanes plus quantiles (cheap). This removes the `seed_ensemble_draws` workaround.
- **Node/wasm parity** (`simulate_node`, `go_no_go`, `sim/conformance.py`). A Node runner for the core's wasm (cheap). roadrunner stays as the independent reference.
- **Outside the engine:**
  - the panel schema, the front end and the plot renderer (UI work);
  - the GP continuation (scikit-learn), whose draws become lanes;
  - cpdust, which is already Rust/wasm.

**The PhosKinTime session's "keep" list:**
- python-libsbml (reference reader, writer and checker);
- sbmlutils;
- python-libsedml;
- pymetadata;
- sbml2cellml and libcellml;
- sbmlode;
- the SALib and sbmlsim index estimators;
- the panel schema, the web front end and the renderer;
- zeus (with batched evaluations);
- roadrunner, as an independent conformance check.

**The session's "replace" list, all on the engine side:**
- Explorer and `sim/` simulation and scans;
- the roadrunner simulation in the objective, MCMC and Morris;
- the sbmlsim and scipy fit engines;
- profile-walk refits;
- Fisher, Laplace and empirical Bayes;
- `sensitivity_matrix.py`;
- global-sensitivity evaluations;
- the browser engine;
- steady states;
- reaction-rate outputs, when a caller needs them.

## Upstream observations (from reviews of the core's correlated priors, 2026-12-24; PhosKinTime is read-only here)

- `exchange/petab.py` writes `prior_correlation.json` only when the prior has `n_hyper` or `laplacian`. A run
  whose only correlated term is the latent TFs' RW2 would export its marginals without the correlation, and
  neither sbmlsim nor the core could tell.
- With `aggregation = "mean"`, `_sigma_eff` / `_kappa` divide by `n` while `term()` divides by `n_free`; they differ
  when some parameters are fixed.
- A `parameterScaleNormal` prior on a log-scale parameter is PhosKinTime's density on ln θ (no Jacobian); sbmlsim
  reads it as log-normal in the linear value, whose cost has an extra `Σ ln θ`. The core follows PhosKinTime. The
  `log_parameters` export (priors normal on ℓ = ln θ) has no such difference.
