# Where phoskintime-core replaces PhosKinTime, and where it should not

Survey of 2026-12-27: PhosKinTime HEAD `4dca548` (`v0.8.0-2`), phoskintime-core `8084057`. Four read-only surveys
of the PhosKinTime tree (nothing was run, changed or measured), their main claims checked against the code (pins,
imports, the Python binding surface, gate rows). Verdicts are judged on merit, independent of what the core covers
today; the column "core today" says that separately. PhosKinTime paths are relative to `phoskintime/networkmodel/`
unless they start with another top-level folder. Companion: `docs/INTEGRATION.md` (the contract and an older
call-site map, lines 465-643).

## Headline

- **Nothing is replaced yet.** No PhosKinTime code imports `phoskintime_core` or calls `pktcore` (only
  `ROADMAP.md:18` mentions the effort). "Covers" below means the capability exists in the core, not that it is wired.
- **The Python binding is problem-level only**: `Problem.residuals`, `evaluate`, `jacobian`,
  `residuals_and_jacobian`, `simulate`, `fit`, `fit_start(x0, held=)`, `laplace`, `posterior_json`
  (`crates/pkt-py/src/lib.rs:451-757`). Lane scans (`crates/pkt-sim/src/scan.rs`), Sobol'/Morris
  (`crates/pkt-fit/src/gsa.rs`), bands (`bands.rs`) and the profile walk (`profile.rs`) exist in Rust with no Python
  binding and no `pktcore` command. There is no wasm crate yet (`pkt-wasm`/`web/` are planned, `ARCHITECTURE.md:39`).
- **What should move**: the numerically heavy loops — fit, objective solve, profiles, global sensitivity, Laplace /
  empirical Bayes, draw ensembles and MCMC densities, the web app's simulations, later the browser engine.
- **What should stay**: equations, objective, likelihood, priors, bounds and θ order (single source in PhosKinTime,
  the core consumes the export); independent verifiers; data loading, ID mapping, model construction; standards
  writing (SBML, PEtab v2, SED-ML, OMEX, SBGN); UI, plots, reports, orchestration.
- **Blockers before PhosKinTime switches anything** (`GATES.md`): G1 steady_state_all fail, G2 goldens fail (2 of
  79), G3 fail (1 of 9 data sets on the convergence rate), G5 fail (builds, batch composition; wasm builds not run),
  G6 not run. The gates use PhosKinTime v0.7.4; v0.8 features (latent TFs, declared TF drives) are unverified.

## 1. The sbmlsim family

### Dependencies

| Package | `pyproject.toml` | `pixi.toml` | Status |
|---|---|---|---|
| sbmlsim | line 52, `==0.84.0` | line 72 | required |
| sbmlsim-core | line 53, `==0.99.0` | line 75 | required |
| sbmlutils | line 46, `==0.28.0` | line 67 | required |
| sbmlsim-web | not declared | not declared | its assets ship inside sbmlsim (`THIRD_PARTY.md:35-36`); no `sbmlsim_web` import |

None is optional. No environment variable selects a backend (`SBMLSIM_PROGRESS` only controls progress display);
the engine key is `fit_engine = "sbmlsim"` in `configs/config.toml`.

### Use sites and verdicts

Verdicts: **available** (built in the core, PhosKinTime needs a change), **planned** (a stated core plan, not
built), **sensible** (a good candidate, not built or only in Rust), **keep** (should not be replaced).

| PhosKinTime site | sbmlsim-family API | Purpose | Verdict | Why / core source |
|---|---|---|---|---|
| `exchange/petab.py:702-723` `load_sbmlsim` | sbmlsim `from_petab`, `Covariance` | Load the PEtab problem for every fit and uncertainty step | available | `backend.load_petab` (`INTEGRATION.md:92-108`); still imports through the Python exporter (libsbml), not `pkt-sbml` |
| `fit/fit_sbmlsim.py:215,245-280,388-423` | `fit.runner.run_optimization`, `fit.options`, `OptimizationResult` | Multistart fit, single refit | available, partly | `Problem.fit` / `fit_start`; not covered: sbmlsim's random start designs, `differential_evolution`, robust losses, fit timeout, run-file writing (`_store_run`) |
| `fit/fit_scipy.py:64-132` | `residuals`, `optimizer_jacobian`, `_store_run` | SciPy engine on sbmlsim's problem | available, partly | residuals and Jacobian mirrored; start values and run files still sbmlsim |
| `uncertainty/profile_walk.py:264-305`, `profiles_sbmlsim.py:84-129` | `run_optimization`, `default_diff_step` | Profile refits (the default restart walk) | available | `fit_start(held=)`; the whole walk exists as `pkt_fit::profile` (no binding) |
| `uncertainty/profiles_sbmlsim.py:203-239,456` | `fit.identifiability.profile_likelihood`, `plot_all` | Legacy adaptive walk and its plots | keep, then retire | no binding planned; the restart walk is the default |
| `uncertainty/posterior_sbmlsim.py:128-171` | `fisher_information`, `posterior_laplace` | Laplace posterior | available | `backend.posterior_laplace`, `crates/pkt-fit/src/laplace.rs`; refuses noise that depends on x (estimated σ) |
| `uncertainty/empirical_bayes_sbmlsim.py:58-105` | fit + Fisher + Laplace | Empirical-Bayes pooling | available | repeated fits on the core engine |
| `uncertainty/posterior_zeus.py:119-171,521` | `problem.value` | MCMC log density | sensible | single `evaluate` is bound; the lane batch (`problem.rs:734`) is Rust only |
| `sim/run.py:76-180,278-362` | `Simulator`, `Simulation`, `Change` | Perturbation experiments × draws, bands | sensible | `scan.rs` has constant overrides and timed changes; needs a model-level (not problem-level) binding |
| `app/explorer.py:867-1064` | `Simulator`, `Scan`, `Dimension`, `parallel.in_worker` | Explorer scenarios, GP and posterior draws | sensible | the app's main hot path; same binding as above |
| `sim/bands.py:167-248,440-523` | `fit.posterior`, `Simulator.sensitivities` | Laplace Σ, delta-method bands, ensemble curves | sensible | `laplace.rs`, `bands.rs`, `sens.rs`; Python gets only residual Jacobians |
| `sim/sensitivity.py:129-379`, `analysis/temporal_sensitivity.py:86-112` | `sensitivity`, `sampling`, `Scan`, `Formula` | Morris / Sobol' / FAST evaluation and indices | sensible for the evaluation, keep the estimators as reference | `gsa.rs` (no FAST, no groups, no optimal trajectories), random streams differ |
| `exchange/experiments.py:47-284` | `Simulation` JSON, `SensitivityResult` netCDF | The archive's runnable experiments | keep | the archive must rerun in a public engine without PhosKinTime |
| `exchange/petab.py:681-699` | `petab_v2.conversion.convert_v1` | PEtab v1 → v2 | keep | the core reads v1 and refuses v2; it needs no v2 |
| `exchange/standards.py:255-275` | `PetabReader`, `Simulator` | Re-read the archive's PEtab v2 | keep | deliberately a third-party reader |
| `sim/conformance.py:30-110` | runtime `"sbmlsim"` | Cross-runtime conformance | keep; add a `core` runtime | the reference side must stay independent |
| `sim/web.py:58-179` | `webapp.compile.compile_sbml`, sbmlsim-core `runtime_wasm` | Model → wasm, Node parity | planned (engine), keep (plot renderer) | needs `pkt-wasm` and a JS host |
| `sim/panels_bundle.py`, `app/panels.py`, `app/figure.py`, `app/server.py`, `app/static/*` | `sbmlsim.panel`, `serve.export`, sbmlsim-web assets | Web-app schema, bundle export, front end | keep | UI contract; only the engine behind it could move |
| `exchange/sbml_model.py:196-556` | `sbmlutils.factory`, `create_model` (sbmlsim-core writer) | Write the SBML model | keep | the core reads SBML only; a writer is a large separate project |
| `app/explorer.py:2011-2025` | `sbmlutils.validation.validate_doc` | Validate a downloaded scenario | keep | standards validation |
| `analysis/posterior_ensemble.py:608-680` | `sbmlsim.report` renderers | Equation documents (LaTeX/Typst) | keep | typesetting |
| `config/progress.py`, `run/runner.py:35`, others | `sbmlsim.progress`, `events.recording` | Progress and event logs | keep | the core should accept progress/cancel callbacks instead |
| `tests/`, `tools/bench_*.py`, `notebooks/` | many | Tests, baselines, tutorials | keep while sbmlsim is a backend; add core parity tests | |

**Relied on and not covered by the core at all**: SBML writing and validation; PEtab v2; sbmlsim experiment JSON
and netCDF results; the panel/app schema, bundle export and front end; progress reporting; report rendering;
sbmlsim's start designs, `differential_evolution`, robust losses, fit timeout, `profile_likelihood`; FAST and
population designs. Planned but not built: the browser/Node engine.

## 2. The rest of PhosKinTime

### Simulation and model (`sim/`, `model/`)

| Area | Core today | Verdict | Reason |
|---|---|---|---|
| `sim/simulate_sbml.py:135-564` `SbmlModel.simulate/rates/values` (roadrunner, the numpy objective's solve) | covers (`pkt-sim/src/solver`) | replace, keep roadrunner selectable | hot path; immutable core model needs no `System.hold()` lock |
| `sim/simulate_sbml.py:266-465`, `sim/steady.py:125-400` steady state | partly (`pkt-sim/src/steady.rs`) | replace partly | numerics move (exact Jacobians); option names and messages stay; G1 steady fails; no `max_time`/`wall_time` limits in the core |
| `sim/trajectory.py:80-117` wrappers | covers | replace behind the wrapper | one switch point for `run/export.py`, `run/runner.py`, `uncertainty/sensitivity.py`, `analysis/mechanistic_insights.py` |
| `sim/time_resolved.py:316-450` dense solve with fluxes | covers (selections incl. reactions, `__d_<state>`) | replace with the fit engine | `fit_check` (543-575, 5e-8) needs the same engine on both sides |
| `sim/experiments.py:349-485` `apply_structure` (libsbml edits) | no | keep | defines equations; the core imports the edited SBML |
| `model/` (mechanism, templates, forms, formula language, network `Index`, `build_matrix`, inputs, latent TF, params, parameterisation, bounds, observables, likelihood rows, initial conditions, conservation, symbolic) | consumes the export only | keep | source of truth for equations, θ order, bounds, observables; a second generator would fork the model |

### Fitting and uncertainty (`fit/`, `uncertainty/`, `analysis/`, `run/`)

| Area | Core today | Verdict | Reason |
|---|---|---|---|
| `fit/fit_sbmlsim.py:215,388`, `fit/fit_scipy.py:101` multistart | covers (`pkt-fit/src/fit.rs`, `backend.py`) | replace (new `fit/fit_core.py`, `fit_engine = "core"`) | the heaviest loop; G4 measured 4.39× vs the SciPy baseline on one problem (not vs sbmlsim, not other problems) |
| `fit/fit_pypesto.py:143` AMICI/pyPESTO | partly (adjoints refuse pre-equilibration and events) | keep as optional cross-check | independent engine |
| `fit/objective_np.py`, `priors.py`, `noise.py`, `problem.py`, `dirichlet.py`, `graph_prior.py` | the export form is covered (`pkt-problem`, G2 objective pass); no Dirichlet prior | keep | single source and independent re-scorer |
| `uncertainty/profile_walk.py:145-305` | Rust only (`profile.rs`, a port of this walk) | replace | thousands of refits; first step needs no new binding (`fit_start(held=)`) |
| `uncertainty/sensitivity.py:387`, `run/runner.py:722-805` Morris | Rust only (`gsa.rs`), no Morris local optimisation | replace the evaluation | keep metric, CSVs, plots |
| `uncertainty/sensitivity_matrix.py:68-95`, `experiment_design.py:195`, `design_file.py:383` | partly (`jacobian`, `laplace`; no design-row API) | replace partly | exact derivatives instead of central differences |
| `uncertainty/posterior_sbmlsim.py:101`, `empirical_bayes_sbmlsim.py:58` | covers (x-varying noise refused) | replace | binding exists |
| `uncertainty/posterior_zeus.py:119` | single evaluate bound | replace the density only | needs a batched binding and a parity test (its self-check is 1e-8; G2 certifies 1e-6) |
| `analysis/posterior_ensemble.py:321,783` draws | partly | replace the draw simulations | lanes and threads; PCA, figures stay |
| `uncertainty/empirical_bayes.py`, `utils.py:553-1009` (thresholds, n_eff, identifiability labels), `analysis/{compare,summary_table,...}`, `run/*` orchestration, `insights.py` | no | keep | statistics and decisions on finished results; two copies would drift |

### Data, app and the rest (`data/`, `app/`, `common/`, `study/`, `networkpruning/`, `config/`, `rust/cpdust`, `tools/`, `validation/`)

| Area | Core today | Verdict | Reason |
|---|---|---|---|
| `data/cache.py:11`, `data/conditions.py:568` objective data path | covers in another form (via PEtab) | replace with the objective | the index/weight arrays go away when the core evaluates; row mapping stays |
| `data/{io,dataset,time_columns,replicates,noise_weights,weight_adapter,tf_orphans,baselines}.py` | no | keep | I/O and model preparation |
| `app/explorer.py:867-1064` scenario / GP / posterior runs | partly (`simulate`, one lane per experiment, `api.rs:239-260`) | replace | interactive latency; needs batched draws, per-call fixed-parameter and timed changes, progress/cancel callbacks |
| Web-app browser engine (`app/explorer.py:1723` → `sim/panels_bundle.py:537`, `static/webapp.js:74-100`) | no | replace (large) | same engine in browser and fit; needs `pkt-wasm`, a JS host, COOP/COEP headers (`app/server.py:111-119` sends none) |
| `app/extrapolation.py` GP fits | no | keep; run its draws as core lanes | small linear algebra |
| `app/{server,backend,panels,figure,sbgn,latex}.py`, static front end | no | keep | UI |
| `common/` (bundle, results, contracts, Fréchet distance, workers, utils), `study/`, `config/` | no | keep | packaging, ID mapping, config; `workers.py` matters less once the core owns threads |
| `networkpruning/` | no | keep | runs once before the model is built |
| `rust/cpdust` (changepoints of a plotted curve, `cpdust.wasm`) | no overlap | keep separate | own C ABI, signal analysis; a later `pkt-wasm` loads beside it |
| `tools/build_sim_golden.py`, `validation/petab/*` (AMICI) | n/a | keep | independent references must not be the engine under test |
| `tools/bench_*.py` | n/a | keep; add a core column | |

## 3. Ranked replacements (all areas)

The ranking is judgement, not measurement; the only speed measurement is G4 (above).

1. **Problem loading and the fit engine.** `exchange/petab.py:702` → `backend.load_petab`; a `fit/fit_core.py` engine
   beside `fit_sbmlsim.py` and `fit_scipy.py`. Call sites: `fit/fit_sbmlsim.py:252,420`, `fit/fit_scipy.py:66,132`,
   `uncertainty/profiles_sbmlsim.py:88`, `posterior_sbmlsim.py:154,169`, `empirical_bayes_sbmlsim.py:81`,
   `run/runner.py:1090,1230`. Keep `score_repeats` and the run-file formats.
2. **Profile likelihood.** `profile_walk.py:264,290`, `profiles_sbmlsim.py:108`; call sites `run/runner.py:1907-1911`,
   `analysis/milestone_profiles.py:193`. Step 1: `fit_start(held=)`; step 2: bind `profile.rs`.
3. **The objective's solve behind `SbmlModel` / `sim/trajectory.py`.** Call sites `fit/objective_np.py:614`,
   `sim/trajectory.py:95-117` and its users, `model/network.py:769,792`, `model/unfitted.py:443`. Needs a
   System → compiled-model binding (`export.export_plan` exists) and G1 steady passing.
4. **Batched simulations: draws, experiments, the Explorer.** `sim/run.py`, `sim/bands.py:492-523`,
   `app/explorer.py:874-1060`, `analysis/posterior_ensemble.py:783`. Needs a `Compiled::scan` binding with changes.
5. **Global sensitivity evaluation.** `sim/sensitivity.py`, `uncertainty/sensitivity.py:387`,
   `run/runner.py:722-805,2029-2049`, `analysis/temporal_sensitivity.py:86`. Needs gsa/scan bindings; validate indices
   against SALib/sbmlsim first.
6. **Laplace, empirical Bayes, MCMC density.** Bindings exist for Laplace; x-varying noise and a batched density are
   missing.
7. **Browser engine** (`sim/web.py`, `sim/panels_bundle.py:605-627`, `app/static/webapp.js`): highest effort.

## 4. Contract risks to settle before wiring

- **State order and breakpoints** come from `plan.state_map` and the drive knots through
  `python/phoskintime_core/export.py:42-55`, not from the SBML alone; the native `pkt-sbml` path does not carry these
  plan extras by itself — check parity before using it beyond PEtab problems.
- **Parameter coordinates**: the core has `lin`/`log`/`log10`; softplus and logit θ go through the PEtab export's
  linear or ln form (`exchange/petab.py:739-775`).
- **Priors**: no Dirichlet prior in the core; `prior_correlation.json` is written only with `n_hyper` or
  `laplacian`, so an RW2-only latent-TF correlation is lost (`INTEGRATION.md`, not re-verified in code).
- **Format strictness**: `phoskintime-core-model/1` refuses unknown fields, time events only, no delays; a new plan
  construct needs a format change.
- **Random streams** differ (start designs, walk jitter, Morris/Sobol' samples): record engine and seed rule; do not
  expect identical samples. Thread counts do not change core results (G5 threads part, pass).
- **Result files** read downstream (`common/bundle/build.py:557-711`): `optimization/<engine>_runs/*_run_<k>.json`,
  `multistart_summary.csv`, `multistart_parameters.csv`, `best_fit.csv`, `profiles/profile_likelihood_summary.csv`
  (columns `sbmlsim_cost`, `sbmlsim_id`), `posterior/posterior.json`, `posterior_samples.csv` (`chain`),
  `sensitivity_indices.csv`.
- **Same engine on both sides** where an export checks against the fit's own solve (`sim/time_resolved.py:543-575`).

## 5. Corrections to other documents

- `INTEGRATION.md:458` lists scans, Sobol'/Morris and bands as not covered by the bindings: true for the bindings,
  but the Rust implementations exist (`scan.rs`, `gsa.rs`, `bands.rs`).
- `INTEGRATION.md:589` says the native SBML read side exists but the PyO3 path does not use it yet: still true.
- `CLAUDE.md` lists a `wasm/` folder; it does not exist (the wasm crate is planned, `ARCHITECTURE.md:39`).
- `INTEGRATION.md`'s call-site map (465-643) was made at an older PhosKinTime HEAD; this file is current at `4dca548`.
