# phoskintime-core replaces the sbmlsim family and the rest of PhosKinTime

**Note (2026-12-29):** the PyO3 crate `pkt-py` named below was replaced by `crates/pkt-capi` (Rust C ABI) and
`bindings/nanobind` (C++ module); paths and line numbers here are those of their date.

**Owner decision (2026-12-27):** the core replaces sbmlsim, sbmlsim-core, sbmlutils and sbmlsim-web **completely**;
every candidate and all seven ranked items of the first survey are full replacements; and the items that survey
listed as "should never move to the core" (equations and model generation, objective, likelihood, priors, bounds and
θ order, independent verifiers, data loading and ID mapping, standards writing, UI, plots, reports, orchestration,
`rust/cpdust`) move into the core as well.

**Owner decision (2026-12-28):** that last part is narrowed by a boundary (Part 3.0). Generic parts of the list move
into the core; PhosKinTime's domain stays with PhosKinTime, as Python or as its own domain crates on top of the core.

Basis: PhosKinTime HEAD `4dca548` (`v0.8.0-2`), phoskintime-core `73f61ab`. Two rounds of read-only surveys (four,
then three agents); main claims checked against the code (pins, imports, the binding surface, gate rows, cited lines,
the tolerances quoted from `ACCEPTANCE.md`). Nothing was run or measured; sizes (S, M, L, XL) are relative effort
judged from code, not time. PhosKinTime paths are relative to `phoskintime/networkmodel/` unless they start with
another top-level folder. The first survey's per-module verdict tables are in this file's history (`3cee8c0`).

## Where things stand

- **Nothing is replaced yet.** No PhosKinTime code imports `phoskintime_core` or calls `pktcore` (`ROADMAP.md:18`
  only mentions the effort).
- **The Python binding is problem-level only**: `Problem.residuals`, `evaluate`, `jacobian`,
  `residuals_and_jacobian`, `simulate`, `fit`, `fit_start(x0, held=)`, `laplace`, `posterior_json`
  (`crates/pkt-py/src/lib.rs:451-757`). Lane scans (`pkt-sim/src/scan.rs`), Sobol'/Morris (`pkt-fit/src/gsa.rs`),
  bands (`bands.rs`) and the profile walk (`profile.rs`) exist in Rust with no binding and no `pktcore` command. No
  wasm crate exists (`pkt-wasm`/`web/` planned, `ARCHITECTURE.md:39`).
- **Gates** (`GATES.md`): G1 steady_state_all fail, G2 goldens fail (2 of 79), G3 fail (1 of 9 data sets on the
  convergence rate), G5 fail (builds, batch composition; wasm builds not run), G6 not run. The gates use PhosKinTime
  v0.7.4; v0.8 features (latent TFs, declared TF drives) are unverified. A layer is switched only after its gates pass.

### Dependencies at the survey

| Package | `pyproject.toml` | `pixi.toml` | Status |
|---|---|---|---|
| sbmlsim | line 52, `==0.84.0` | line 72 | required |
| sbmlsim-core | line 53, `==0.99.0` | line 75 | required |
| sbmlutils | line 46, `==0.28.0` | line 67 | required |
| sbmlsim-web | not declared | not declared | its assets ship inside sbmlsim (`THIRD_PARTY.md:35-36`); no `sbmlsim_web` import |

None is optional. No environment variable selects a backend (`SBMLSIM_PROGRESS` only controls progress display);
the engine key is `fit_engine = "sbmlsim"` in `configs/config.toml`.


## Owner decisions needed before work starts

1. **Repository boundary.** Decided (owner 2026-12-27): PhosKinTime is changed only on its pushed working branch
   `core-replacement` (from `4dca548`), kept in sync with this repository and agreed with the owner step by step; no
   PR, no change to `main` and no tag until phoskintime-core is released (`CLAUDE.md` rule 1). Needs are recorded in
   `docs/INTEGRATION.md`.
2. **Scope documents.** `ARCHITECTURE.md` and `CLAUDE.md` describe the core as the block solver and optimizer and
   `phoskintime-core-model/1` as carrying no family names; moving the generic exchange, app, plot and report parts in
   needs an owner-approved edit of both.
3. **Rule 4 is kept by porting, not redesigning**: equations, objective, likelihood, priors, bounds and orders are
   reproduced exactly behind parity checks fixed in `ACCEPTANCE.md` before measuring (Part 3.1).
4. **Reference versions**: a v0.8.x reference environment beside v0.7.4, and the sbmlsim 0.84.0 / sbmlsim-core
   0.99.0 / sbmlutils 0.28.0 / sbmlsim-web 0.16.0 reference environment kept after PhosKinTime drops the pins.
5. **Random streams**: port the reference streams (start designs, walk jitter, Morris/Sobol' samples, GP draws) so
   points are equal, or accept new streams with statistical parity.
6. **Per-format rules**: canonical-XML equality where byte equality with libSBML/third-party serialisers is not
   reachable; netCDF variable names (`_sbmlsim_` kept or renamed with a reader for both); the legacy profile walk
   (port or delete); where the thin Python layer lives at the end (PhosKinTime or `python/` here).
7. **Independent verification** weakens once one code base writes equations, SBML and runtime (Part 3, C): the
   frozen-oracle mitigations need the owner's acceptance.

## Rules for every item

- **Goal (owner, 2026-12-27): better mathematically, faster, more efficient** — not a like-for-like copy. Where the
  old path is numerically weaker (accuracy, stability, conditioning, error control), the core does better and is
  judged against a tighter independent reference (as G1 uses libroadrunner at 1e-12), not against the old path's
  error. Speed and memory are measured, never assumed; hot paths are vectorised (SIMD/AVX2, wasm simd128). The
  model's meaning (equations, objective, likelihood, priors, bounds, orders) changes only by an owner decision.
- **Tunable and standalone (owner, 2026-12-27).** Every method, tolerance and strategy is an option with a default,
  never hard-wired; an old behaviour that is replaced stays selectable where it is still useful (for example
  `StepControl::{PerLane, Shared}`). The core is usable without PhosKinTime: the generic crates (model, kernels,
  solver, sensitivities, fit, SBML/PEtab) take no PhosKinTime names or files, and PhosKinTime-specific parts (model
  generation, its data loaders, its reports and panel content) are PhosKinTime's, in domain crates on top (Part 3.0),
  which the generic crates never depend on.
- Comparisons with a reference: values 1e-6 relative (owner), solver 1e-10, Jacobian and sensitivities 1e-5,
  Laplace covariance 1e-4, MCMC means within 2 Monte-Carlo standard errors (`ACCEPTANCE.md`); file schemas exact
  (keys, columns, dtypes, order). A new check is written into `ACCEPTANCE.md` and fails before code is written.
- Freeze the oracle first: PhosKinTime's and sbmlsim's outputs recorded on invented fixtures (in git) and on the
  G2/G3 data sets (under `runs/`, never in git) before a Python path is deleted.
- Licences BSD-3-compatible only (`cargo deny check licenses`, `docs/LICENCES.md`); no GPL, LGPL or source-available
  runtime dependency, so libSBML, libroadrunner, AMICI, libSEDML and libCellML are test references in `gates/` only.
  sbmlsim declares "MIT AND CC-BY-SA-3.0": copy no code or asset before checking which part is CC-BY-SA. Kinase
  Library and DoRothEA data never enter the package.
- Every long call releases the GIL, takes progress and cancel callbacks, and gives the same bits for any thread count.
- Old run folders stay readable (run JSON files, `posterior.json`, netCDF).
- One switch per item: the Python path stays the oracle until parity passes, then is deleted.

## Part 1 — Complete replacement of the sbmlsim family

### 1.1 Use sites the first survey missed

| Site | API |
|---|---|
| `fit/fit_sbmlsim.py:41`, `model/build_matrix.py:17`, `uncertainty/profile_walk.py:37`, `sim/bands.py:505` | `progress.activity` |
| `fit/fit_scipy.py:77-78` | `RUN_IN_PYTHON`, private `_store_run` |
| `sim/bands.py:192` | `fit.posterior.POSTERIOR_FILE`, `ParameterPosterior` (reader) |
| `sim/sensitivity.py:72,466` | `sampling.LogUniform`, `sampling.population` |
| `sim/panels_bundle.py:82-130` | the on-disk layout `sbmlsim.data.load_pkdb_dataframe` reads |
| `sim/panels_bundle.py:186-245` | rewrites the draw matrix inside `bundle.json` |
| `sim/panels_bundle.py:396,481-482,570-571,867-881` | `panel.AppVariant`, `project.Project`, `serve.export`, `serve.runner`, web assets |
| `run/options.py:83-156` | user-facing option values named after sbmlsim enums, `SBMLSIM_PROGRESS` |
| `config/progress.py:35,81-86,148-149` (top folder `phoskintime/`) | `progress.NAMES`, logger `sbmlsim.progress`, `events.recording` |
| `exchange/credits.py:22-49`, `exchange/standards.py:297`, `exchange/experiments.py:30-52` | citations and reader snippets that tell users to install sbmlsim |
| `tools/bench_jacobian.py:506-706`, `tools/bench_network.py:146-404` (top folder) | `fit.core_problem`, `fit.fit_core`, `runner` |
| `app/static/{webapp.js,webapp-shell.js}` | sbmlsim-web elements and the sbmlsim-core JavaScript API |

### 1.2 Work items by sbmlsim API

Sizes: S, M, L, XL (relative effort, not time). "Binding" is what PhosKinTime calls in `phoskintime_core` (pkt-py).

#### F. Fit and uncertainty

| Id | Sites | Needed from sbmlsim (preserve) | Core replacement | Binding | Size / needs | Acceptance |
|---|---|---|---|---|---|---|
| F1 problem load | `exchange/petab.py:702-723` | `from_petab` of **PEtab v2** plus sbmlsim extension; `(problem, settings)`; `prior_correlation.json` as Gaussian copula | `pkt-sbml` PEtab v1 and v2 reader (new `petab2.rs`); plan extras (state order, drive knots) carried | `load_petab(dir)` | L / S1 for the extension | residuals, Jacobian, cost equal on every PhosKinTime export form (multi-condition, pre-equilibration `petab.py:721-733`, ln θ) |
| F2 PEtab v2 writing | `petab.py:681-699` | `convert_v1`: v2 files, copies the correlation file | `pkt-sbml::petab2` writer, or export v2 directly and skip v1 | `petab.convert_v1(src, dst)` | M / F1 | output passes the `petab` library's v2 lint (third party) and gives identical residuals |
| F3 multistart and refit | `fit/fit_sbmlsim.py:181-286,330-441`, `fit_scipy.py:64-140`, `empirical_bayes_sbmlsim.py:58-105`, `profiles_sbmlsim.py:84-140` | `run_optimization(size, seed, n_cores, runs_dir, indices, sampling, algorithm, timeout, serial, lsq)`; one `*_run_<k>.json` per repeat; resume by `run`; `df_fits` columns `run, cost, success, message, duration` and one per pid; `MaxEvaluations` message prefix; loss and residual types | `pkt-fit::fit` plus new `starts.rs` (LHS, log-uniform), `de.rs`, robust losses in `pkt-trf`, timeout, `runs.rs` (run-file reader/writer) | `Problem.fit(..., sampling, algorithm, loss, residual, timeout, runs_dir, indices, progress, cancel)`; `read_runs(dir)` | L / F1, P1 | per option: same minimum from the same explicit starts; old run folders load and resume; a timed-out repeat keeps its x and is not converged |
| F4 profiles | `profile_walk.py:264-305`, `profiles_sbmlsim.py:84-305,456` | `default_diff_step`; `profile_likelihood`, `ProfileSettings(alpha)`, `ParameterSet`; per-profile `values, costs, paths, converged, index_optimum`; `sbmlsim_identifiability.json`; `plot_all` | restart walk: `pkt_fit::profile` (bind); legacy adaptive walk: port as `profile_adaptive` or delete it in PhosKinTime (owner choice) | `Problem.profile(indices, x_ref, settings)` | M (bind) + M (port) / F3 | interval ends and point costs equal to reference; CSV columns unchanged |
| F5 Laplace, empirical Bayes | `posterior_sbmlsim.py:128-171`, `empirical_bayes_sbmlsim.py:58-105`, `sim/bands.py:167-248` | `fisher_information(rank_tolerance)`, `posterior_laplace`, `posterior.json` schema, `ParameterPosterior.read` (`pids, scales, values, covariance`) | `pkt-fit::laplace`, `bands.rs`; **add noise that depends on x** (refused today) | exists; add `ParameterPosterior.read` | M / F1 | covariance, mean, problems list equal; files read in both directions |
| F6 MCMC density | `posterior_zeus.py:119-171,521` | `problem.value` | batched `evaluate` over lanes | `Problem.evaluate_batch(X)` | S / F1 | batch equals single equals reference; meets the module's own 1e-8 self-check or the owner relaxes it |

#### S. Simulation, sensitivity, bands

| Id | Sites | Needed (preserve) | Core replacement | Binding | Size / needs | Acceptance |
|---|---|---|---|---|---|---|
| S1 simulate | `sim/run.py:76-180`, `sim/conformance.py:30-110`, `exchange/experiments.py:142-152`, `exchange/standards.py:255-275` | `Simulation(start,end,times/steps,preinit_changes,changes=[Change])`; `result.columns/values`; `Simulator.load/compile`, integrator settings; `SteadyState`, presimulation | model-level API over `pkt-sim`, fed by `pkt-sbml` (not problem-level) | `Model.load(sbml)`, `Model.simulate(sim)` | L / events and functions coverage in `pkt-sbml` | trajectories vs reference and libroadrunner; SBML Test Suite 3.5.0 time-course subset |
| S2 scans and draws | `app/explorer.py:867-1064`, `sim/run.py:278-362`, `analysis/posterior_ensemble.py:783` | `Scan`, `Dimension(values=/simulations=)`, `keep`, `time`, `points=range`, `on_error="flag"`, stop between blocks; `sbmlsim.parallel.in_worker` override becomes unnecessary | `pkt_sim::scan` with per-lane changes and step control | `Model.scan(sim, dims, keep, time, points, progress, cancel)` | M / S1, P1 | every point equals a single simulation and the reference; failed points flagged alike; thread count does not change results |
| S3 sensitivities and bands | `sim/bands.py:440-540`, `bands.py:167-248` | `Simulator.sensitivities(model, sim, params, selections)[curve, p]` | `pkt-sim::grad` forward sensitivities | `Model.sensitivities(...)` | M / S1 | vs reference and AMICI at 1e-5 |
| S4 experiment files | `exchange/experiments.py:47-152`; `exchange/sedml.py:139` | `Simulation.to_dict/from_dict` keys `type, time_unit, start, end, preinit_changes, changes[{times,values}], presimulation, times, steps, time_shift, seed`, same number encoding | new module `pkt-sbml::experiment` (serde) | `Simulation`, `Change`, `.to_dict()/.from_dict()` | S / S1 | every reference JSON round-trips byte-equivalent and simulates alike |
| S5 sampling designs | `sim/sensitivity.py:79-135,378-470`, `temporal_sensitivity.py:86-135`, `experiments.py:160-205` | `designs.morris/sobol/fast/lhs/random/local`, `population`, `Uniform(relative=)`, `LogUniform`, `design.to_dict()` record that reproduces the points, levels, second order | `pkt-fit::gsa` plus FAST, groups, optimal trajectories, LHS, local, population (new `design.rs`) | `design(kind, distributions, n, seed, ...)` | L / none | owner choice: port the reference random streams (points equal) or new streams (record engine and seed; indices agree within the bootstrap interval) |
| S6 indices and outputs | `sim/sensitivity.py:137-360`, `temporal_sensitivity.py:135-200` | `morris/sobol/fast/local` indices with bootstrap intervals; `Formula` observables incl. `mean, max, min, at(x,t)`; `.ds` variables `<obs>.<index>` over `(parameter,time)`; `to_dataframe` | `gsa.rs`, `pkt-model::expr` reducers; result class in Python on xarray | `sobol_indices`, `morris_effects`, `SensitivityResult` | M / S2, S5 | indices on the same output matrix equal reference and SALib |
| S7 netCDF | `experiments.py:56-80,215-285` | netCDF4/HDF5, gzip, one JSON attribute, stacked arrays `_sbmlsim_stack<i>` / dimension `_sbmlsim_variable<i>` | `SensitivityResult.to_netcdf/from_netcdf` in the `phoskintime_core` Python package on h5netcdf (no Rust HDF5 writer proposed). Keep the `_sbmlsim_` names, or rename with a reader for both (owner choice) | same | S / S6 | reference reads ours and the reverse; plain xarray reads it without plugins |
| S8 charts | `sim/sensitivity.py:135-163,331-376`, `profiles` `plot_all` | `plot_heatmap, plot_indices, plot_morris` returning savable figures | plotly functions in the Python package or in PhosKinTime | `plots.*` | S / S6 | same data arrays in each figure (not pixel equality) |

#### W. Writing, validation, reports, progress

| Id | Sites | Needed (preserve) | Core replacement | Binding | Size / needs | Acceptance |
|---|---|---|---|---|---|---|
| X1 SBML writer | `exchange/sbml_model.py:196-560` | factory `Model, Compartment, Species, Parameter, Reaction, AssignmentRule, RateRule, InitialAssignment, Event, Function, UnitDefinition, ModelUnits, Units`; units in formulas; event `trigger_persistent, initialValue, useValuesFromTriggerTime`; SBO, notes, MIRIAM annotations, creators; L3v2; shortest round-trip numbers (goldens) | new writer in `pkt-sbml` (`write.rs`); coverage reference: the spec matrix and Test Suite 3.5.0 harness of ode2sbml (MIT) | `sbml.write(model_dict, path)` | XL / none | reference libSBML: 0 errors in all categories incl. units once; canonical model equality with the reference file; libroadrunner and AMICI trajectories equal; goldens unchanged or re-recorded by owner decision |
| X2 distrib and model editing | `sim/bands.py:295-345`, `exchange/panels_sbml.py:36-70` (libsbml today, output consumed by the sbmlsim family) | distrib `uncertainty` on parameters; knob parameters added | `pkt-sbml` distrib read/write | `sbml.set_uncertainty`, `sbml.add_parameters` | M / X1 | reference `model_distributions` reads the same distributions |
| X3 validation | `app/explorer.py:2011-2025` | `validate_doc(backend="libsbml", units off)`: `is_valid()`, `error_count` | interim (drops the sbmlutils pin early): PhosKinTime's own libsbml check `exchange/sbml_model.py` `validate_sbml`; final (validation is generic, Part 3.0): a core validator in `pkt-sbml` (`validate.rs`, consistency and units rules), libSBML kept as the test reference in `gates/` (Part 3, E) | `sbml.validate(text) -> list[issue]` | S interim, XL final / X1 | same accept/reject as libSBML on valid and deliberately broken documents, every SBML Test Suite case and fixture |
| R1 equation report | `analysis/posterior_ensemble.py:605-690` | `Document, Section, Table, Equation, p`; `LaTeXRenderer.render_standalone`, `TypstRenderer.render`, `compile_pdf`; pdflatex first | text templates for `.tex`/`.typ` (in the Python package or PhosKinTime); PDF through the Typst Rust library in a new `pkt-report` crate (or the `typst` wheel declared directly) | `report.render`, `report.compile_typst` | M / none | `.tex` compiles; same equations and table cells; PDF produced without pdflatex |
| P1 progress and events | all `activity` sites, `config/progress.py`, `run/runner.py:35,1366,1909,1935,2341,2361` | `auto|bar|log|none` or bool; `resolve(setting, console)`, `reporter`, `activity(kind,label,total,workers).advance()`; `events.recording(path)` file format; logger lines | progress and cancel callbacks in every long core call (new `pkt-model::progress` trait); Python `phoskintime_core.progress` with reporters | same names; `PHOSKINTIME_PROGRESS`, `SBMLSIM_PROGRESS` as alias | M / none | same settings accepted; event file has the same kinds and counts; cancel stops a scan and a fit |

#### A. Web app (replaces sbmlsim-web, sbmlsim.panel, sbmlsim.serve, sbmlsim.webapp, sbmlsim-core wasm)

Contract to preserve or to replace on both sides in one step:

- **Bundle** `panelbundle/8` (`sim/panels_bundle.py:19`): `bundle.json` keys `contract, model, title, sbmlsim (engine version), variant, answers.<variant>.{app,panels,maps}, models.<key>.{sbml,compiled,variant,selections,settings,absolute_tolerances}`; per model `model.xml, model.wasm, model.json, engine.wasm, mathlib.wasm, plot.wasm, sbmlsim-core.js`; `web/` assets with `VERSION.json`; standalone `index.html`; `lineage.json`; `verify` file list (`panels_bundle.py:910-936`).
- **Page** (`app/static/webapp.js:60-135`): `loadPlot`, `registerRenderer({plot, attachFigure, boxStats, histogram})`, `createInlineEndpoint({bundle, files, engine, mathlib})`, `registerEndpoint("local:...")`; paths `/api/models/{m}/app`, `/panels/{id}?variant=`, panel simulate (request contract `simulation/1`).
- **Elements** (`app/static/webapp-shell.js:205-440`): `<sbmlsim-panel endpoint model panel variant layout heading-level>` with `drawn()`; CSS tokens `--sbmlsim-ramp-*`; figure `data-k` bindings.
- **Declaration** (`app/panels.py`, `app/figure.py:95-200`): `App, AppPage, AppFigure, AppVariant, Panel, PanelSimulation(start,end,points,uncertainty), PanelCurve, LinearConversion, PanelData(dataset, sel), PanelUncertainty(max_draws,level), PageScan, Knob, Choice`; limits `MAX_GRID`=64, `MAX_CURVES`, `MAX_FIGURE_BYTES`; knob formulas evaluated by the engine.
- **Data** layout `<data_path>/<study>/.<dataset>.tsv` with `<column>_unit` columns (`panels_bundle.py:82-130`).
- CSP `default-src 'self'`, no network; `app/server.py:109-119` sends no COOP/COEP (needed for wasm threads).

| Id | Core replacement | Binding | Size / needs | Acceptance |
|---|---|---|---|---|
| A1 schema | new crate `pkt-app`: panel/app types, limits, `bundle.json` writer (own contract name, e.g. `pktbundle/1`, or `panelbundle/8` compatible), data reader | `app.Panel` etc., `app.export_bundle(project, out)` | L / S4 | every PhosKinTime declaration validates and is refused where the reference refuses; `bundle.json` answers equal field by field |
| A2 engine | new crate `pkt-wasm` plus JS host: load model, simulate, draw batch from the bundle's joint rows, knobs; workers and SIMD; model interpreted or compiled per model | `wasm.compile(sbml, out)`, `wasm.run_node(jobs)` (replaces `sim/web.py:58-205`) | XL / S1, X2 | Node results vs native core 1e-6 (PhosKinTime's `LIMIT_REL`, `sim/web.py`); size and `LIMIT_MS` measured, not assumed |
| A3 front end | `web/`: panel element with `drawn()`, inline endpoint, plot drawing (uPlot, already shipped, or wasm renderer), figures, variants, export; OPFS and isolation as planned | `app.web_assets(out)` (replaces `panels_bundle.py:853-881`) | XL / A1, A2 | browser tests (`tests/test_app_browser.py`, `test_webapp_browser.py`, `test_panels.py`) pass with no sbmlsim installed; exported folder opens from a static server |
| A4 server headers | `app/server.py` sends COOP/COEP; optional `pkt-serve` | none | S / A2 | `crossOriginIsolated` true; single-threaded fallback works |

Outside the family, and generic, so moved to the core by Part 3 (E): `pymetadata` (OMEX, MIRIAM, `exchange/combine.py:72-189`, `exchange/uniprot.py:70-145`) and `python-libsedml` (`exchange/sedml.py:175-350`) are separate pins; Part 3 replaces them with `pkt-standards` (SED-ML, OMEX, annotations). X1 must accept annotations and creators without pymetadata objects. `python-libsbml` (used directly in many places) goes with Part 3 (A, E): plan edits without an XML round trip and the core writer.

### 1.3 Keeping independence after the replacement

- The archive must still run without PhosKinTime: `phoskintime_core` has to be publicly installable before `exchange/experiments.py` snippets (`:30-52`) and `standards.py:297` name it; SED-ML stays the engine-neutral description.
- `standards.py:250-275` should re-read PEtab v2 with a third-party reader (`petab` library plus libroadrunner), not with the writer's own reader.
- `sim/conformance.py`: replace runtime `sbmlsim` by `core`; `roadrunner` remains the independent side.
- Test fixtures and goldens recorded from sbmlsim are frozen as files before the pins go.

### 1.4 Waves for the sbmlsim family

| Wave | Items | Result |
|---|---|---|
| 0 | fix tolerances and reference environment in `ACCEPTANCE.md`; record reference fixtures; close gates G1, G2, G3, G5 as far as they cover items used | measurable targets |
| 1 (no new engine) | X3, R1, P1, F3 binding parts, F4 bind, F5, F6 | first imports gone, `sbmlsim_cost` columns kept or aliased |
| 2 | F1, F3 remainder, F2, S1, S4 | fit and uncertainty run on `fit_engine = "core"` |
| 3 | S2, S3, S5, S6, S7, S8 | no sbmlsim import in simulation, sensitivity, Explorer |
| 4 | X1, X2 | no sbmlutils import |
| 5 | A1, A2, A4, then A3 | no sbmlsim-core or sbmlsim-web use |
| 6 | port `tests/`, `tools/bench_*`, `notebooks/`, docs, credits, `THIRD_PARTY.md`; `fit_engine="sbmlsim"` becomes an alias with a warning, then is removed | pins removed |

X1 and A2 are the long poles; both can start in wave 1 in parallel.

### 1.5 When each pin can be dropped

A pin is dropped when (a) no file of PhosKinTime outside the reference environment imports the package, (b) its acceptance checks are `pass`, and (c) the lock file no longer contains it through another dependency. sbmlsim requires sbmlutils and sbmlsim-core, and sbmlutils requires sbmlsim-core, so removing only their direct pins earlier changes nothing in the environment.

| Pin | Direct uses | Items needed | Exact condition |
|---|---|---|---|
| `sbmlsim==0.84.0` (and the bundled sbmlsim-web 0.16.0) | fit, uncertainty, simulation, sensitivity, experiments, PEtab v2, panels, serve, webapp, report, progress | F1-F6, S1-S8, R1, P1, A1-A4, `tools/`, tests, notebooks | `grep -rE "\bsbmlsim\b"` finds no import or asset path in code, and A3 ships its own `web/` assets |
| `sbmlutils==0.28.0` | `exchange/sbml_model.py:196-560`, `app/explorer.py:2011` | X1, X3 | both imports gone **and** sbmlsim removed |
| `sbmlsim-core==0.99.0` | `sim/web.py:75-118` (and every sbmlsim or sbmlutils call underneath) | A2, A3 (`plot.wasm`, `sbmlsim-core.js`) | `sim/web.py` import gone **and** sbmlsim and sbmlutils removed (`pkpdutils`, a dependency of sbmlsim only, also requires it) |

Before removing sbmlsim, declare directly what PhosKinTime imports and today gets through it or does not declare: `xarray` (`exchange/experiments.py`, tests), `h5netcdf` (S7), `petab` outside the `amici` extra if the third-party reader is used, `typst` if R1 keeps the wheel; `hdf5plugin` only to read old zstd-compressed files.

## Part 2 — Replacement work items (the ranked items and candidates)

The 7 ranked items of the first survey and every candidate ("available", "sensible", "planned", "replace", "replace partly"), duplicates merged, as work items with their Python API, call sites, gates and files. Items B1-B9 implement the F and S rows of Part 1 (B5 = F1+F3, B6 = F4, B7 = F5+F6, B3 = S2, B4 = S3, B8 = S5+S6, B9 = A2); the former "keep" rows are Part 1 (X, R, P, A) and Part 3. Code read at core `7352c0d`/`73f61ab` and PhosKinTime `4dca548`; nothing was run. PhosKinTime paths are relative to `phoskintime/networkmodel/`. PhosKinTime call-site changes are made in PhosKinTime; this repository only documents them.

Common rules for every item:
- Comparisons with the reference are 1e-6 relative (owner), except where `ACCEPTANCE.md` sets another bound (Jacobian 1e-5, Laplace covariance 1e-4, MCMC 2 Monte-Carlo standard errors).
- A "new check" means: written into `ACCEPTANCE.md` before anything is measured.
- Every long call releases the GIL and gives the same bits for any thread count.
- Random streams differ from sbmlsim and SALib: parity of designs and draws is checked on samples passed in explicitly; results record engine and seed.

### 2.1 Overview

| ID | Item | Ranked / row | Size | Needs |
|---|---|---|---|---|
| B0 | Binding layout, call control, packaging | prerequisite | S | - |
| B1 | Model object: compile and simulate without a PEtab problem | 3; `simulate_sbml`, `trajectory`, `time_resolved` | L | B0 |
| B2 | Steady state: limits, report, G1 | 3; `sim/steady.py` | M-L (G1 cause unknown) | B0 (binding via B1) |
| B3 | Batched simulation | 4; `sim/run.py`, explorer, ensembles, extrapolation draws | L | B1 |
| B4 | Trajectory sensitivities, bands, design rows | `sim/bands.py`, `sensitivity_matrix`, design | L | B1 |
| B5 | PEtab loading and fit engine | 1; `petab.py:702`, fit engines, objective data path | L | B0 |
| B6 | Profile likelihood | 2 | M | B5 (step 2: B0 only) |
| B7 | Laplace, empirical Bayes, MCMC density | 6 | M-L | B0, B5 |
| B8 | Global sensitivity | 5 | L | B3 |
| B9 | Browser engine | 7 | XL | B1 API frozen, B3 |

### 2.2 Items

#### B0. Binding layout, call control, packaging

- **Goal.** Nothing in PhosKinTime yet; lets B1-B8 be built without editing the same files.
- **Reuse.** `crates/pkt-py/src/lib.rs` (`PyProblem`, `py_err`, `real_array`, `matrix`), `api.rs` (`SimArgs`, `FitArgs`).
- **Missing.** Split into `pkt-py/src/{common,problem,model,scan,sens,fit,profile,laplace,gsa}.rs`, each with its own `register(m)`; `lib.rs` only calls them (empty stubs created now). A `Control` (progress and cancel) type in core, checked between batches, starts, profile steps and samples; a `Cancelled` exception. A declared dependency so PhosKinTime can install `phoskintime_core` (the maturin wheel build exists in `pyproject.toml`).
- **API.** Every long call takes `progress: Callable[[int, int], None] | None = None` (done, total) and `cancel: Callable[[], bool] | None = None`; raises `phoskintime_core.Cancelled`. `threads: int = 1` (0: all).
- **Call sites.** `pyproject.toml`, `pixi.toml` (add the package). `config/progress.py` and `run/runner.py` progress stay; they pass the callbacks.
- **Gate.** Existing `cargo test`, licence check; `Problem` methods give the same bits before and after the split.
- **Files.** All of `crates/pkt-py/`, one new small module in `pkt-sim` for `Control`. Must land first, alone.

#### B1. Model object: compile and simulate without a PEtab problem

- **Goal.** PhosKinTime stops solving through roadrunner in `SbmlModel` and its wrappers; roadrunner stays selectable and stays the conformance reference.
- **Reuse.** `pkt-sim/src/solver`: `Compiled::from_json`, `reg_of` (states, constants, assignments, reactions, `__d_<state>`), `simulate_changes` (`run.rs:28`), `rhs`, `values_at`, `state_jacobian`, `initial_state`, `rest_state_at` (`eval.rs:109-180`). `pkt-sbml` (`l3.rs`, `json.rs`). `python/phoskintime_core/export.py` (`export_plan`, `plan_extras`).
- **Missing.**
  - Python binding of `Compiled`.
  - Native SBML route with the plan extras (state order, drive breakpoints), which `pkt-sbml` does not carry today.
  - System/plan to compiled model in memory: `export_plan` writes a file and reads it back through python-libsbml, and `write_sbml` on the PhosKinTime side is what it translates.
  - Initial state override (`y0=`), which `simulate_sbml.simulate` takes and `Compiled::simulate` does not expose.
  - In-place parameter update by id on an immutable model (constants vector per call); removes the need for `System.hold()`.
- **API.**
  ```python
  Model.from_json(text: str) -> Model
  Model.from_sbml(text: str, *, state_order: list[str] | None = None, breakpoints: ArrayLike = ()) -> Model
  Model.state_ids, .constant_ids, .reaction_ids, .constants (dict)
  model.simulate(times, *, constants: Mapping[str, float] | None = None, changes: Sequence[tuple[float, Mapping[str, float]]] = (),
                 y0: ArrayLike | None = None, selections: list[str] | None = None, t0: float = 0.0,
                 rtol=None, atol=None, method=None, max_steps=None) -> ndarray  # (n_times, n_selections)
  model.rhs(t, y, *, constants=None) -> ndarray
  model.values(t, y, ids, *, constants=None) -> ndarray
  model.state_jacobian(t, y, *, constants=None) -> ndarray
  model.initial_state(t0, *, constants=None) -> ndarray
  ```
- **Call sites.** New core runtime behind `sim/simulate_sbml.py:135-564` (`simulate` :247, `rates` :546, `values` :556, `model_of` :567); `sim/trajectory.py:80-117` (users: `run/export.py:993,1077`, `run/runner.py:907,1446,1773`, `uncertainty/sensitivity.py:327`, `uncertainty/steady_state_analysis.py:89`, `analysis/mechanistic_insights.py:120`); `model/unfitted.py:443`; direct `.rr` uses: `sim/time_resolved.py:348`, `run/export.py:600,660`, `analysis/mechanistic_insights.py:73`, `analysis/posterior_ensemble.py:317-335`; `fit/objective_np.py:614` reaches the solve through this wrapper. `sim/time_resolved.py:543-575` (`fit_check`) must use the same engine as the fit.
- **Gate.** G1 (default-start and random-θ rows pass today) rerun through the Python `Model` API; G2 order; `sim/conformance.py` with a new `core` runtime at 1e-6. New check: `rhs`, `values`, reaction rates against roadrunner; `y0` override against roadrunner.
- **Files.** `pkt-py/src/model.rs`, `pkt-sbml/*`, `pkt-sim/src/solver/{run,eval}.rs`, `python/phoskintime_core/{export,sbml_import}.py`, new `python/phoskintime_core/runtime.py`.

#### B2. Steady state: limits, report, G1

- **Goal.** PhosKinTime stops integrating to rest, polishing and checking stability itself (`sim/steady.py`), keeping its option names and messages.
- **Reuse.** `pkt-sim/src/steady.rs` (`rest_state`, `SteadyInfo`, conservation-reduced eigenvalues), `eval.rs:123` `rest_state_at`.
- **Missing.** `max_time` (model time) and `wall_time` limits; a status equal to `converged | max_time | wall_time | failed`; `tol` per call; the record fields PhosKinTime logs. Fix or explain the G1 `steady_state_all` failure (fails today; cause not established here).
- **API.**
  ```python
  model.steady_state(t0: float, guess: ArrayLike | None = None, *, constants=None, tol: float = ..., max_time: float | None = None,
                     wall_time: float | None = None, cancel=None) -> dict
  # y (or None), accepted, status, max_abs_rate, min_state, max_real_eigenvalue, stability_checked, rounding_floor, reason, wall_time_s
  model.rest_report(t, y, *, constants=None) -> dict
  ```
- **Call sites.** `sim/simulate_sbml.py:266-465` (`steady_state` :266), :600-608; `sim/steady.py:125-400`; `model/network.py:769,774-797` (`steady_state_y0`); `uncertainty/sensitivity_matrix.py:62`; record used at `run/runner.py:675`.
- **Gate.** G1 `steady_state_all` must pass. New check: status mapping for the time limits, and `rest_report` against PhosKinTime's on the gate mechanisms.
- **Files.** `pkt-sim/src/steady.rs`; the two methods go in `pkt-py/src/model.rs`, so one worker takes B1's and B2's bindings or B2 hands B1 the Rust function only.

#### B3. Batched simulation: draws, experiments, Explorer

- **Goal.** PhosKinTime stops using sbmlsim `Simulator`, `Scan`, `Dimension`, `Change`, `parallel.in_worker`, and its per-draw loops.
- **Reuse.** `pkt-sim/src/scan.rs` (`Compiled::scan::<W>`, `ScanResult::quantiles`, `Reduce`, `Pool`, failed-sample handling), `solver/perlane.rs`.
- **Missing.** Binding; per-call fixed constants (`base`) and shared timed changes exist in Rust, but per-sample change times or values do not (module doc of `scan.rs`); different experiments/scenarios in one call; fold change to t0 and float32 output can stay in PhosKinTime; progress and cancel per batch; `keep`-only selections to bound memory. Structural perturbations stay `apply_structure` (libsbml, keep), so each edited model is compiled with `Model.from_sbml`.
- **API.**
  ```python
  model.scan(samples: ndarray, names: list[str], times, *, constants=None, changes=(), sample_changes: Sequence | None = None,
             selections=None, t0=0.0, lanes: int = 0, threads: int = 0, reductions=(), pooled=(), keep_trajectories=True,
             quantiles=None, rtol=None, atol=None, method=None, max_steps=None, progress=None, cancel=None) -> dict
  # values (n_samples, n_times, n_sel) | None, reduced, pooled, quantiles, failed (list[str | None]), times
  run_scenarios(jobs: Sequence[dict(model, constants, changes, times, selections)], *, threads=0, progress=None, cancel=None) -> list[dict]
  ```
- **Call sites.** `sim/run.py:76-180` (`_simulate_one` :84, `simulate` :129, draws loop); `app/explorer.py:867-1064` (`run_scenarios` :886, `engine_threads`, `_worker_main` :916-917, `run_gp_bands` :1022-1037, `run_bands`); `sim/bands.py:492` `ensemble_curves`; `analysis/posterior_ensemble.py:321-335,783-885`; `app/extrapolation.py` draws; change builder `sim/experiments.py:488`.
- **Gate.** G5 (batch composition fails today: must pass, or record that per-sample results depend on the batch within tolerance); G1 tolerance per sample against the single run. New check: scan with timed changes and draws against sbmlsim `Scan` on the same draws at `sim.run.TOLERANCES`; cancel leaves no partial result marked complete.
- **Files.** `pkt-sim/src/scan.rs`, `pkt-py/src/scan.rs`. Shares only the `Model` type with B1.

#### B4. Trajectory sensitivities, bands, design rows

- **Goal.** PhosKinTime stops using `Simulator.sensitivities` and central differences on roadrunner for bands, local sensitivity and experiment design.
- **Reuse.** `pkt-sim/src/grad/sens.rs` (`Compiled::sensitivities`, `sensitivities_seeded`, `forward_recorded`), `pkt-fit/src/bands.rs` (`laplace_draws`, `percentile_band`, `delta_band`, `contraction`), `laplace.rs`.
- **Missing.** Binding; sensitivities with timed changes (`sens.rs` states "not yet"); sensitivities of reaction rates if a caller asks for them; a design-row API (list of (output, time) rows, per-condition constants and changes) returning values and dy/dθ; fold-change chain rule for observables; bindings of `laplace_draws`, `percentile_band`, `delta_band`.
- **API.**
  ```python
  model.sensitivities(times, parameters: list[str], *, selections=None, constants=None, changes=(), y0=None, t0=0.0, ...)
      -> tuple[ndarray, ndarray]  # values (nt, ns), jac (nt, ns, np)
  model.design_rows(rows: Sequence[tuple[str, float]], parameters, *, constants=None, changes=(), log_parameters=True, ...)
      -> tuple[ndarray, ndarray]  # values (n_rows,), jac (n_rows, np)
  phoskintime_core.delta_band(y, jac, cov, *, level=0.9, log_state=True) -> tuple[ndarray, ndarray, ndarray]
  phoskintime_core.percentile_band(curves, *, level=0.9) -> tuple[ndarray, ndarray, ndarray]
  problem.laplace_draws(x, n, *, seed=0, bounded=True) -> dict  # x (n, n_x), tried, undetermined
  ```
- **Call sites.** `sim/bands.py:167-248,366-440` and `forward_sensitivities` :440-489; `sim/sensitivity.py` local design (:117); `uncertainty/sensitivity_matrix.py:38-95,146`; `uncertainty/experiment_design.py:102,195-239`; `uncertainty/design_file.py:293,404-466`; `analysis/temporal_sensitivity.py` needs no derivatives (B8).
- **Gate.** G2 Jacobian rule (1e-5 per column against converged central differences) applied to trajectory and design-row columns. New check: bands against `sim/bands.py` on the same draws and covariance; design scores against the current central differences within their own error.
- **Files.** `pkt-sim/src/grad/sens.rs`, `pkt-fit/src/bands.rs`, `pkt-py/src/sens.rs`.

#### B5. PEtab loading and fit engine

- **Goal.** PhosKinTime stops loading and fitting through sbmlsim (and needs no sbmlsim problem object in the SciPy engine).
- **Reuse.** `python/phoskintime_core/backend.py` (`load_petab`, `load_core`, `CoreProblem`, `fit`), `petab_import.py`, `pkt-sbml/src/petab.rs`, `pkt-fit/src/fit.rs` (`fit_starts`, `fit_start_held`), `optima.rs`, `Problem.evaluate/residuals/jacobian`.
- **Missing.** Native `pkt-sbml` import from Python (today the Python exporter with libsbml); parity of native import on every PhosKinTime export used; sbmlsim's start designs (`loguniform_lhs` default and the others; `backend.start_values` gives only the `START` sampling and raises for the rest); robust losses (soft_l1, cauchy, arctan, huber as `run/options.py:124`); `differential_evolution`; per-repeat timeout; callbacks; resume by run index and run-file writing/reading (`_store_run`, `OptimizationResult.from_directory`) in the same layout.
- **API.**
  ```python
  Problem.from_petab(yaml_path: str | Path) -> Problem
  problem.start_values(n, *, sampling="loguniform_lhs", seed=0) -> ndarray
  problem.fit(starts, *, loss="linear", loss_scale=1.0, algorithm="least_square", timeout=0.0, indices=None,
              progress=None, cancel=None, on_result: Callable[[dict], None] | None = None, ...) -> dict
  phoskintime_core.runs.write(runs_dir, result, *, opid, k) ; .read(runs_dir) -> pandas.DataFrame
  ```
- **Call sites.** `exchange/petab.py:702` (`load_sbmlsim`); new `fit/fit_core.py` with `fit_engine = "core"` beside `fit/fit_sbmlsim.py:252-290,388-423` and `fit/fit_scipy.py:66,85,132`; `run/runner.py:1071-1090,1230`; `run/options.py:84-126`. `data/cache.py:11`, `data/conditions.py:568`: the objective's index arrays are unused once the core evaluates; row mapping and `fit/objective_np.py` (independent re-scorer) stay. Keep `score_repeats`, run-file names and columns.
- **Gate.** G2 (goldens fail today, 2 of 79), G3 (fails today, 1 of 9 on the convergence rate), G4, G5. New checks: native import equals the exporter (`tools/check_import_parity.py`); robust-loss costs against sbmlsim at the same θ; run files read by `common/bundle/build.py:557-711`.
- **Files.** `pkt-fit/src/fit.rs`, `pkt-trf` (losses), `pkt-py/src/{fit,problem}.rs`, `python/phoskintime_core/{backend,petab_import,runs}.py`.

#### B6. Profile likelihood

- **Goal.** PhosKinTime stops running the restart walk and its refits through sbmlsim and SciPy; `profiles_sbmlsim` legacy adaptive walk is retired (no binding).
- **Reuse.** `pkt-fit/src/profile.rs` (`profile`, `ProfileSettings`, `ProfileResult::interval`), `fit_start_held`, bound `fit_start(held=)`.
- **Missing.** Step 1: none in core (PhosKinTime passes a `refit_many` built on `fit_start(held=)`; many refits in one call would help). Step 2: binding of `profile`, progress/cancel, threads over parameters, profile plots stay in PhosKinTime.
- **API.**
  ```python
  problem.profile(x_ref, indices: list[int], *, cost_ref: float, threshold: float, factor: float, abort_below=None,
                  restarts=8, jitter=(0.5, 2, 6), initial_step=0.1, min_step=0.01, max_step=1.0, step_factor=2.0,
                  max_cost_fraction=0.2, max_points=100, seed=42, predictor=False, agree_fraction=1e-3, jump_tolerance=0.5,
                  threads=0, progress=None, cancel=None, **fit_options) -> dict  # points, stops, intervals
  ```
- **Call sites.** `uncertainty/profile_walk.py:264-300` (`_refit`), :290-348 (`Refitter`), `walk` :145; `uncertainty/profiles_sbmlsim.py:88,108-130,263-296,424`; `run/runner.py:1906-1911`; `analysis/milestone_profiles.py:181-193`.
- **Gate.** `ACCEPTANCE.md` G3 bullet: profiles agree within the reference's profile step. No reference run exists for k1s10 (G3 row "not run"); a reference profile run must be produced first, otherwise this stays "not run".
- **Files.** `pkt-fit/src/profile.rs`, `pkt-py/src/profile.rs`, `python/phoskintime_core/profiles.py`.

#### B7. Laplace, empirical Bayes, MCMC density

- **Goal.** PhosKinTime stops using sbmlsim `fisher_information` and `posterior_laplace`, and evaluates zeus walkers in one batch.
- **Reuse.** `pkt-fit/src/laplace.rs`, `bands.rs` `posterior_json`, `backend.fisher_information/posterior_laplace`, `Problem::evaluate_lanes` (`problem.rs:734`).
- **Missing.** Laplace for noise that depends on x (`laplace` refuses `n_scale_rows() > 0`; needs the Fisher term of the variance); posterior sample writing; batched log density with threads (`evaluate_lanes` is Rust only; failed lane gives -inf); multivariate-normal prior cases checked; no Dirichlet prior (state as a limit or add it). zeus stays the sampler; a Rust sampler is not required.
- **API.**
  ```python
  problem.laplace(x, *, rank_tolerance=..., noise="exact") -> dict   # no refusal for x-varying noise
  problem.log_density(xs: ndarray, *, threads=0, lanes=0, progress=None, cancel=None, ...) -> ndarray  # (n,), -inf on failure
  ```
- **Call sites.** `uncertainty/posterior_sbmlsim.py:101-175` (:154,166,169,171); `uncertainty/empirical_bayes_sbmlsim.py:58-105` (:81,91,101,105); `run/runner.py:614-620,1850-1852,1931`; `uncertainty/posterior_zeus.py:119-141` (`LogPosterior`, use `vectorize=True`), :331 (`EnsembleSampler`), :521 (self-check).
- **Gate.** `ACCEPTANCE.md` G3 bullet: Laplace covariance within 1e-4 relative at the same θ, MCMC means within 2 Monte-Carlo standard errors. New checks: batched density equals `Problem.evaluate` per point at 1e-6 (zeus self-check is 1e-8, tighter than G2 certifies; settle before measuring); x-varying-noise Fisher against a converged reference.
- **Files.** `pkt-fit/src/laplace.rs`, `pkt-problem/src/problem.rs` (scale-row Jacobian, batch), `pkt-py/src/laplace.rs`, `python/phoskintime_core/posterior.py`. `log_density` is a `Problem` method: put it in `laplace.rs` as a second `#[pymethods]` block (needs PyO3 `multiple-pymethods`) or a free function, so B5's `problem.rs` is not edited.

#### B8. Global sensitivity

- **Goal.** PhosKinTime stops evaluating Morris/Sobol designs through roadrunner, SALib simulation loops and `sbmlsim.sensitivity` / `sampling`.
- **Reuse.** `pkt-fit/src/gsa.rs` (`sobol_sequence`, `saltelli`, `sobol_indices`, `morris_sample`, `morris_effects`, `unit_to_box`), `scan.rs` pooled reductions (they follow `_compute_scalar_metric`).
- **Missing.** Binding; Morris local optimisation (PhosKinTime passes `local_optimization=True`, `uncertainty/sensitivity.py:453-458`); FAST, LHS, random, local and population designs, parameter groups (needed to drop sbmlsim's `sampling` in `sim/sensitivity.py:87-127,447-468`); per-observable reductions on different time grids and fold change before pooling; result table with the same columns. SALib and sbmlsim estimators stay as the reference in tests.
- **API.**
  ```python
  phoskintime_core.gsa.morris_sample(d, n, *, levels=4, seed=0, local_optimization=False, candidates=None) -> ndarray
  phoskintime_core.gsa.saltelli(d, n, *, seed=None, second_order=False) ; .fast(d, n, seed=0) ; .lhs(d, n, seed=0) ; .random(d, n, seed=0)
  phoskintime_core.gsa.sobol_indices(y, d, *, second_order=False, resamples=100, conf_level=0.95, seed=0) -> dict
  phoskintime_core.gsa.morris_effects(x, y, *, levels=4, resamples=100, conf_level=0.95, seed=0) -> dict
  phoskintime_core.gsa.fast_indices(y, d, ...) -> dict
  # evaluation: model.scan(...) (B3)
  ```
- **Call sites.** `uncertainty/sensitivity.py:295-343,387-563`; `run/runner.py:722-805` (by observable), :2029-2052; `sim/sensitivity.py:87-200,234-372`; `analysis/temporal_sensitivity.py:86-128`; `run/options.py:136` (backend option goes).
- **Gate.** New check, fixed before measuring: estimators against SALib on identical designs and outputs; scan outputs against the current per-sample simulation at 1e-6; scalar metric equal to `_compute_scalar_metric`.
- **Files.** `pkt-fit/src/gsa.rs` (or new `gsa/` module), `pkt-py/src/gsa.rs`. Per-observable reductions, if done in `scan.rs`, belong to the B3 worker.

#### B9. Browser engine

- **Goal.** The web app and Node parity stop using sbmlsim `compile_sbml`, sbmlsim-core `runtime_wasm` and the sbmlsim-web engine.
- **Reuse.** `pkt-model`, `pkt-kernels` (interpreter; the JIT is x86-64 only), `pkt-sim` (`scan` runs single-threaded on wasm32), `pkt-sbml`. No `pkt-wasm` or `web/` exists (`ARCHITECTURE.md:39`); no harness in `wasm/`.
- **Missing.** `crates/pkt-wasm` (f64x2 and scalar), JS host implementing the endpoint contract the front end calls (the contract has not been read), worker pool, COOP/COEP headers, Node runner, bundle writer (`model.json` instead of per-model wasm). The front end, panel schema and plot renderer (`plot.wasm`) are UI: replacing sbmlsim-web completely also needs those, decided in the front-end work item, not here.
- **API.** JavaScript: `createRuntime()`, `instantiate(modelJson)`, `simulate(request)`, `scan(request)`, `cancel()`. Python: `phoskintime_core.web.export_bundle(models: Mapping[str, Model], out_dir) -> Path`, `.simulate_node(model, experiments, *, repeat=1) -> list[dict]`.
- **Call sites.** `sim/web.py:57-61,66-100,98-162`; `sim/panels_bundle.py:70-96,537-630`; `app/explorer.py:1723` (`webapp`); `app/server.py:111-119` (headers); `app/static/webapp.js:61-103`; `sim/conformance.py` `browser` runtime.
- **Gate.** G5 wasm builds (f64x2 and scalar, each passes G1; not run today). New check: browser-host outputs against native at the G1 tolerance.
- **Files.** New `crates/pkt-wasm`, `web/`, `python/phoskintime_core/web.py`. `Cargo.toml` workspace members is the only shared file.

### 2.3 Dependency graph

```
B0 -> B1, B2, B5, B6(step 2), B7
B1 -> B3, B4, B9
B2 -> B1 (steady_state binding lands in the Model object); G1 steady -> call-site switch of steady state and B5 on steady_state_all
B5 -> B6 (step 1 switch), B7 (PhosKinTime switch)
B3 -> B8, B9
B4 -> B7 draws/bands use (laplace_draws), sim/bands switch
G2 goldens, G3, G5 -> PhosKinTime switches anything (fit, profiles, posterior)
G6 (opt-in proposal) -> PhosKinTime merges a backend key
all of B1-B9 switched -> sbmlsim / sbmlsim-core dependencies removable (subject to the other sections: writing, PEtab v2, experiments, reports)
```

### 2.4 Parallel groups

| Wave | Workers (no shared files) | Note |
|---|---|---|
| 0 | B0 | alone |
| 1 | A: B1 (+ the B2 binding) · B: B2 core (`steady.rs`) · C: B5 · D: B6 · E: B7 | D and E call `fit_start_held` / `evaluate_lanes` without editing `fit.rs` |
| 2 | F: B3 · G: B4 · H: B8 designs and estimators (`gsa.rs` only; evaluation waits for F) | start when `Model` from B1 is merged |
| 3 | I: B9 | after B1 and B3 |

Shared files to assign to one owner:
- `crates/pkt-py/src/lib.rs`, `Cargo.toml`, `python/phoskintime_core/__init__.py`, `ACCEPTANCE.md`, `GATES.md`: integrator only.
- `pkt-sim/src/solver/`: B1 worker only.
- `pkt-problem/src/problem.rs`: B7 worker; B5 asks for changes there.
- `pkt-sim/src/scan.rs`: B3 worker (also serves B8).

## Part 3 — The core and the domain (the former "never move" list)

Owner decision (2026-12-28): the former "never move" list is divided by one boundary, not moved into the core as a
whole. Generic parts go to the core; PhosKinTime's domain stays PhosKinTime's. Design only; no parity or timing was run
or measured.
PhosKinTime paths are relative to `phoskintime/networkmodel/` unless they start with another top-level folder
(`study/`, `common/`, `networkpruning/`, `config/`, `tools/`, `validation/`, `rust/` sit beside or above it).

### 3.0 The boundary

- **Core (generic).** Anything useful to any SBML or PEtab user, with no PhosKinTime concept in it: SBML, PEtab,
  SED-ML, OMEX and CellML exchange, validation and conversion; simulation; fitting; profiles; Laplace and MCMC;
  sensitivity and GSA; plotting and report primitives; the wasm and web engine and the generic app and bundle
  machinery; generic data formats (CSV, TSV, xlsx and netCDF readers and writers); the independent-verifier gates.
  These are phoskintime-core crates.
- **PhosKinTime domain.** The mechanism catalogue and model builder (mechanism TOML, skeletons, edges, inputs,
  templates and forms, network index, latent TF, `make_plan` and the emitters as far as they encode PhosKinTime's model
  families); bound and θ-order rules; PhosKinTime's observable and prior policies (the machinery they use is core: the
  priors, noise and coordinates of `pkt-problem`; PhosKinTime's prior TOML defaults and rules are domain); studies;
  the config schema; run orchestration; biological analyses; network pruning policies; loaders for PhosKinTime's own
  inputs (study folders, ID mapping, TF orphans); the content of the app's panels; adapters with restricted licences
  (Kinase Library, DoRothEA), which never enter the core.
- **Domain crates.** Domain parts may still be fast Rust: `pkt-mech`, `pkt-plan`, `pkt-param`, `pkt-study`,
  `pkt-prune`, `pkt-config`, `pkt-run` and `pkt-analysis`, owned by PhosKinTime. They depend on the core, never the
  other way round. They live in a Rust workspace in PhosKinTime's repository or, if kept here, in a separate folder
  (for example `domain/`) excluded from the core's published crates.
- **Reason.** The owner's principle that the core is tunable and standalone: it must build, publish and be useful
  without PhosKinTime. Domain knowledge stays with its owner, who can change a model family or a rule without a core
  release.

### 3.1 Rules for every move

1. **The boundary rule.** A part goes to the core only if it is useful without PhosKinTime and names no PhosKinTime
   concept. Where one file holds both, it is split: the generic part to a core crate, the rest to a domain crate or to
   PhosKinTime's Python.
2. **Generic crates never depend on domain crates**, not as a build, optional or test dependency. Domain crates may
   live in PhosKinTime's repository.
3. **A move is a port, not a redesign.** Equations, objective, likelihood, priors, bounds and state, parameter and
   observable order do not change. Known oddities are ported as they are; fixes come later, as separate decisions.
4. **Freeze the oracle first** (step P0): record PhosKinTime's outputs before porting, on invented fixtures (in git)
   and on the G2/G3 data sets (under `runs/`, never in git).
5. **One switch per item.** The Python path stays as the oracle until parity passes, then is deleted. No period in
   which both are edited. An upstream change to a ported module reopens its parity check.
6. **Parity classes**, to be written into `ACCEPTANCE.md` before any measurement:

| class | applies to | pass |
|---|---|---|
| E exact | names, order, counts, index arrays, refusal cases, JSON and TOML records, run-file columns | equal |
| B bytes | SBML, core model, core problem, PEtab tables, SED-ML, CellML, SBGN, manifests | byte-identical; where a third-party serialiser fixes the layout, canonical XML equality, recorded as an owner-accepted rule per format. Time stamps and tool versions are injected, not compared |
| N numeric | RHS, objective, priors, Jacobian, trajectories | the existing G1 and G2 tolerances |
| S statistical | GP draws, sampled sensitivity, MCMC, anything with a new random stream | the G3 rule (own Monte Carlo error) |
| V visual | plots, UI | plotted data equal (class E or N); looks are reviewed, not gated |

7. **Reference versions.** The gates use v0.7.4. Latent TFs and declared TF drives need a v0.8.x reference
   environment; adding it is an owner decision recorded in `ACCEPTANCE.md`.
8. **Repository boundary.** PhosKinTime is changed only on its working branch `core-replacement`, step by step with
   the owner (`CLAUDE.md` rule 1); the needs are recorded in `docs/INTEGRATION.md`.
9. **No data.** Loader and study fixtures are invented. Kinase Library (CC BY-NC-SA) and DoRothEA (GPL-3) data never
   enter a package: the core takes user-supplied tables only. No LGPL or GPL dependency (`deny.toml`), so libSBML
   (LGPL-2.1-or-later) can be a test reference only.

### 3.2 What goes where

Sizes (relative, from line counts, not time estimates): S under 500 Python lines, M 500-1500, L 1500-4000,
XL over 4000 or high semantic risk; a split row's size covers its own part and is judgement. Crate names marked * are
new. "Stays" in "PhosKinTime keeps" means PhosKinTime owns it, as Python or in the named domain crate.

#### A. Equations and model generation

| item (PhosKinTime) | core source of truth | format | PhosKinTime keeps | parity | size |
|---|---|---|---|---|---|
| mechanism TOML, skeletons (`model/mechanism.py:177-430`), edge sets (`model/edges.py:118-416`), inputs (`model/inputs.py:121-600`), assignments (`model/assignments.py:82-351`) | PhosKinTime domain crate: `pkt-mech`* | mechanism TOML unchanged; shipped presets stay package files with the same sha256 | stays | E on parsed records and every refusal message | L |
| expression trees and their evaluation | core: `pkt-model::expr` | as today | nothing | N on values at seeded points | S |
| PhosKinTime's formula syntax and its names (`model/formula.py:64-300`) | PhosKinTime domain crate: `pkt-mech`, on `pkt-model::expr` | same text syntax | stays | E on syntax trees and errors | M |
| templates, forms (`model/templates.py:71-374`, `model/form_table.py:60-764`, `model/forms.py`, `families.py`) | PhosKinTime domain crate: `pkt-mech` | same | stays | E on species, form codes and order for every preset and cap case | L |
| network index, System, build_matrix, kinase input (`model/network.py:23-468`, `model/build_matrix.py:23-149`), latent TF (`model/latent_tf.py:48-285`), initial conditions, conservation, symbolic | PhosKinTime domain crate: `pkt-mech` (`index`, `latent`, `initial`) | arrays in memory; sparse layout as today | stays; `System` as a read-only view over the crate | E on indices and matrix pattern, N on values | L |
| `make_plan` and the model-family emitters (`exchange/sbml.py:312-1260`, plan RHS `1261-1374`, `plan_at:1506`, `1686-1800`) | PhosKinTime domain crate: `pkt-plan`* | `ExportPlan` as versioned JSON | stays. **Highest risk item** | B on plan JSON; N on RHS | XL |
| the model the plan emits | core: `pkt-model`, `pkt-sbml` | `phoskintime-core-model/1`, the one hand-over from the domain to the core | nothing | B | M |
| `apply_structure` and experiments (`sim/experiments.py:116-507`) | PhosKinTime domain crate: `pkt-plan` module `perturb`: edits the plan or model graph, no XML round trip | experiments JSON unchanged | stays | B on the edited SBML; N on G1 trajectories of every preset | M |

#### B. Objective, likelihood, priors, bounds, θ, observables, noise

| item | core source of truth | format | PhosKinTime keeps | parity | size |
|---|---|---|---|---|---|
| residuals, objective terms and Jacobian (`fit/objective_np.py:107-376`) | core: `pkt-problem` | `phoskintime-core-problem/1`, extended (format version bump) | `evaluate` wrapper | E on rows; N on objective, each term and Jacobian at seeded θ | M |
| run system assembly: row plan and terms of a PhosKinTime run (`fit/posterior_objective.py:75-799`) | PhosKinTime domain crate: `pkt-run` | emits the problem JSON | stays | E on rows | L |
| likelihood and noise models (`fit/noise.py:76-473`) | core: `pkt-problem::noise` | problem JSON; x-dependent noise added | nothing; the choice of model is config | N, including estimated σ | M |
| prior densities, correlation and precision blocks, Dirichlet (`fit/priors.py`, `fit/dirichlet.py:78-239`, `fit/graph_prior.py`) | core: `pkt-problem::{priors,dirichlet,graph}` | resolved priors in problem JSON; full blocks, so RW2-only correlation is not lost | nothing | N on log density and gradient | L |
| prior TOML, defaults, rules, graph built from the network (`fit/priors.py:83-1463`, `fit/graph_prior.py:49-167`) | PhosKinTime domain crate: `pkt-param`* | priors TOML unchanged; output is the resolved table | stays | E on the resolved table | M |
| bounds and θ order (`model/bound_rules.py:58-187`, `bound_select.py:157-312`, `params.py:123-257`) | PhosKinTime domain crate: `pkt-param` | bound tables unchanged | stays | E on order and names; bounds bit-equal | M |
| coordinate transforms softplus/logit/log (`model/parameterisation.py:51-306`) | core: `pkt-problem::coords`, beside lin/log/log10 | per-parameter coordinate in problem JSON | nothing | N on transforms, both softplus forms | S |
| which coordinate and bound each parameter gets (same file, the rules) | PhosKinTime domain crate: `pkt-param` | written into the problem JSON | stays | E | S |
| observable formulas and their evaluation | core: `pkt-model::expr`, `pkt-problem` | problem JSON | nothing | N on values | S |
| which observables exist and their state sets (`model/observables.py:107-429`, mapping in `exchange/petab.py:134-320`) | PhosKinTime domain crate: `pkt-param::observables` | same TOML entries | stays | E on state sets | M |

#### C. Independent verifiers

The core owns the generic verification workflow (`pktcore verify`, `gates/`). libroadrunner (Apache-2.0), AMICI
(BSD-3-Clause), libSBML and libCellML stay **test references installed only in `gates/` and CI environments**, never
runtime or package dependencies. They read files the core writes and import no core code. Checks of PhosKinTime's own
model families run the same gates from the domain side.

| item | core source of truth | becomes | independent reference | PhosKinTime keeps | size |
|---|---|---|---|---|---|
| `verify_rhs` (`exchange/sbml.py:1375`) | core: `gates/` | gate: core RHS against roadrunner rates on the core-written SBML (rtol 1e-8, atol 1e-9 as today) | roadrunner | the preset cases fed to it | S |
| `check_merged` (`exchange/petab_conditions.py:291`) | PhosKinTime domain crate: `pkt-plan` | the same gate per condition | roadrunner | stays | S |
| rebuild check (`fit/problem.py:1231`) | PhosKinTime domain crate: `pkt-run` | runtime check: reload and re-score within 1e-8 | none; it is self-consistency, not validation | stays | S |
| conformance (`sim/conformance.py:34-131`) | core: `gates/g_conformance.py` | runtimes roadrunner, core native, core wasm; the sbmlsim runtime is dropped | roadrunner plus frozen golden CSVs | nothing | M |
| AMICI cross-check (`validation/petab/compare_amici.py`, `smoke_test.py`), pyPESTO engine (`fit/fit_pypesto.py:80`) | core: `validation/` with its own lock file | the pyPESTO engine is not ported, only the comparison | AMICI, pyPESTO, Fides | nothing | S |
| `tools/build_sim_golden.py` (goldens of PhosKinTime's model families) | PhosKinTime domain crate: `pkt-plan` | goldens regenerated only on a deliberate change of the mathematics, by roadrunner | roadrunner | stays | S |

**The risk, plainly.** Today the generator (PhosKinTime) and the solver under test (core) are separate code bases.
The boundary keeps the generator of the equations (domain crates) apart from the SBML writer and the runtime (core).
Once both are Rust ports, roadrunner on the core's SBML checks the solver and the writer, **not whether the generated
equations are right**: a porting error present in both the plan and the SBML passes. Mitigations, none complete:
(a) goldens and plan dumps frozen from PhosKinTime before deletion, for every preset and feature (the main oracle; it
only covers what was recorded); (b) the existing former-JAX reference fixtures (`tests/fixtures/gate1/`) carried over;
(c) hand-derived small mechanisms with analytic or conservation checks; (d) a tagged, installable last Python
PhosKinTime kept for differential runs on random mechanisms. A new feature added after the port has no second
implementation unless one is written on purpose.

#### D. Data loading, ID mapping, model construction

| item | core source of truth | format | PhosKinTime keeps | parity | size |
|---|---|---|---|---|---|
| format readers and writers (CSV, TSV, xlsx, Parquet, netCDF; the generic part of `data/io.py:137-251`) | core: `pkt-io`* | inputs unchanged; crates `csv`, `calamine`, `arrow`/`parquet` | nothing | E on tables; numbers bit-equal (float parsing and tie ordering are where pandas differs) | M |
| `data/{io,dataset,time_columns,replicates,noise_weights,weight_adapter,baselines,conditions,cache}.py` (`data/dataset.py:228-465`) | PhosKinTime domain crate: `pkt-study`*, on `pkt-io` | same | stays; DataFrame adaptors | E on tables, dropped rows and findings | L |
| TF orphans (`data/tf_orphans.py:76-349`) | PhosKinTime domain crate: `pkt-study::orphans` | same | stays | E and N per policy | M |
| `study/` (`folder.py:86-376`, `ids.py:55-123`, `sources.py:85-200`, `materialize.py:41-162`, `mapping.py`, `ptmweave.py:52-78`) | PhosKinTime domain crate: `pkt-study` | study TOML unchanged; ptmweave and mapping stay external programs or files | stays | B on materialised inputs and run config | L |
| unfitted and drawn models (`model/unfitted.py:247-513`) | PhosKinTime domain crate: `pkt-study::unfitted` | same bundle | stays | B; draws need the NumPy stream ported, else class S | M |
| `networkpruning/` (`api.py:42-66`, `kernels.py`) | PhosKinTime domain crate: `pkt-prune`* (SIMD) | same triplet tables | stays | E on kept edges, N on scores | M |

Kinase and TF networks remain user inputs; no third-party interaction database is shipped.

#### E. Standards writing

| item | core source of truth | crate or licence | PhosKinTime keeps | parity | size |
|---|---|---|---|---|---|
| SBML writing and validation (`exchange/sbml_model.py:176-607`, `panels_sbml.py`, `rest_start.py:82`) | core: `pkt-sbml::write` (XML by `quick-xml`, MIT) | replaces sbmlutils and libSBML writing | nothing | B (element order, number formatting); libSBML consistency check on every fixture in gates; SBML Test Suite for the reader | XL |
| PEtab tables and YAML from a model and problem | core: `pkt-petab`* | TSV and YAML; needs a permissive YAML crate (pick by `cargo deny`) | nothing | B on tables; official PEtab linter in gates | M |
| PhosKinTime's export mapping and conditions (`exchange/petab.py:321-700`, `petab_conditions.py:119-589`) | PhosKinTime domain crate: `pkt-plan` | builds the input of `pkt-petab` | stays | B on tables | M |
| SED-ML (`exchange/sedml.py:94-447`), OMEX (`combine.py:143`) | core: `pkt-standards`* | own XML writer; `zip` (MIT) | nothing | B for XML, entry list and hashes for archives; libSEDML read-back in gates | M |
| CellML (`cellml.py:43`) | core: `pkt-standards::cellml`, from the model | own XML | nothing | canonical XML against sbml2cellml output; libCellML validation in gates | M |
| SBGN writing (`sbgn.py:94-494`, `app/sbgn.py:115-215`) | core: `pkt-standards::sbgn` | own XML; keep the MIT notice if any libsbgnpy logic is ported | nothing | B; libsbgnpy validation in gates | M |
| SBGN glyph rules for PhosKinTime's species and reactions (`sbgn_rules.py`) | PhosKinTime domain crate: `pkt-plan` | a mapping handed to the writer | stays | E | S |
| annotation writing and cache-first lookup (`uniprot.py:49-139`, `gene_ontology.py:129-204`) | core: `pkt-standards::annotate` | optional HTTP (`ureq`, MIT or Apache-2.0; its TLS stack needs a licence check, ISC is not in the allow list) | nothing | E from a recorded invented cache | M |
| ID mapping of PhosKinTime's entities and its credits (`credits.py:95`) | PhosKinTime domain crate: `pkt-study` | annotation records for the writer | stays | E | S |
| ODE documents (`standards.py:94-681`; sbmlode) | core: `pkt-standards::ode_doc` (Markdown, LaTeX, Typst from the expression tree) | no new dependency | PhosKinTime's section text | equations compared as parsed expressions; layout reviewed | M |

Writing SBML without libSBML moves the whole burden of standard conformance to the gates; a file that only the core's
reader accepts is a defect the core cannot see by itself.

#### F. UI, plots, reports, orchestration, config, progress

| item | core source of truth | replacement | PhosKinTime keeps | licences | parity | size |
|---|---|---|---|---|---|---|
| server and session (`app/server.py:99-407`, the generic part of `backend.py:96-353`) | core: `pkt-serve` | sends COOP/COEP; long fits native | nothing | `axum` MIT, `tokio` MIT | E on routes and JSON | M |
| panel, figure and Explorer machinery (generic part of `app/explorer.py`, `panels.py`, `figure.py:88`) | core: `pkt-app`*, `web/`, `pkt-wasm` | panel types, limits and views with workers | nothing | uPlot MIT, KaTeX MIT (fonts partly OFL 1.1; keep notices); `wasm-bindgen` MIT/Apache-2.0 | E on payloads, N on runs | L |
| panel content, extrapolation (`app/explorer.py:59-2294`, `panels.py`, `extrapolation.py:38-409`) | PhosKinTime domain crate: `pkt-analysis`* | panel declarations over `pkt-app` | stays | GP on `faer` (MIT) | E on payloads, S on GP draws | L |
| sbmlsim-web run app (`sim/panels_bundle.py:35-949`, `sim/web.py:48-162`, `app/static/webapp.js`, `exchange/webapp.py`) | core: `pkt-app`, `pkt-wasm`, `web/` | the same panels; no sbmlsim-web assets | its panel declarations | own code | V, data E/N; wasm vs native within G1 | L |
| LaTeX of formulas (`app/latex.py`, SBML2LaTeX) | core: `pkt-report`* | emitted from the core expression tree; removes the external Java program | nothing | none new | V | S |
| plot and report primitives (static and interactive plots, tables, PDF, xlsx) | core: `pkt-plot`*, `pkt-report` | static SVG/PNG with `plotters` (MIT); interactive with uPlot; heat maps and graphs as own SVG; PDF with Typst; xlsx with `rust_xlsxwriter` | nothing | `resvg` only if the chosen release is Apache-2.0 OR MIT; audit Typst's dependency tree and fonts, or emit `.typ` and call it externally; verify with `cargo deny` | V: each figure also writes its data table, compared E/N | L |
| PhosKinTime's figures and reports (`run/export.py:93-311`, `insights.py`, `analysis/*`, `uncertainty/{sensitivity,steady_state_analysis,posterior_zeus}.py`, `networkpruning/plotting.py`, `analysis/{design_report,summary_table}.py`, `uncertainty/design_file.py`) | PhosKinTime domain crate: `pkt-analysis` | built on the primitives | stays | | V, data E/N | L |
| results contract and bundle (`common/bundle/build.py:795,1226`, `contract.py`, `common/results.py:242-363`, `external_results.py`) | PhosKinTime domain crate: `pkt-run`* | manifests and contract as today | stays | | E on tables, B on manifests apart from time stamps | L |
| statistics and decisions on results (`utils.py:553-1009`, `uncertainty/empirical_bayes.py`, `analysis/{compare,curve_similarity,posterior_ensemble,milestone_profiles,temporal_sensitivity,mechanistic_insights}.py`, `common/posthoc.py`, `insights.py`) | PhosKinTime domain crate: `pkt-analysis` | | stays | `faer` for PCA and linear algebra | E on labels and thresholds, N on statistics | L |
| generic curve statistics (`common/frechet`) | core: `pkt-fit` | Fréchet distance | nothing | | N | S |
| orchestration (`run/runner.py:1472`, `run/api.py:80-356`, `facade.py:126`) | PhosKinTime domain crate: `pkt-run` | stages and run folder layout unchanged | stays | `clap` MIT/Apache-2.0 | E on file names and columns; N on values | XL |
| config schema and options (`config_loader.py:214-631`, `run/options.py:58-495`, `run/{config,run_config,sections}.py`, `config/cli.py`) | PhosKinTime domain crate: `pkt-config`* | one option table generating CLI, TOML schema and Python signatures | stays | `toml`, `serde` MIT/Apache-2.0 | E on resolved config for every option and error | L |
| progress, cancel and logging (`config/{progress,logconf}.py`, `common/workers.py`) | core: progress trait in `pkt-model::progress` | events, cancel; own threads | its event names and log set-up | `tracing` MIT | E on event kinds; cancel tested | S |
| `rust/cpdust` | core: `pkt-cpdust`* | moved as is, later SIMD, built into `pkt-wasm` | nothing | BSD-3-Clause, no dependencies | E: same changepoints and cost | S |
| `tools/bench_*.py`, core column | core: `bench/` | | the PhosKinTime columns | | none | S |

**What PhosKinTime keeps at the end:** the `phoskintime` package, CLI and Python API, its domain (as Python or as
domain crates), the documentation and notebooks. It no longer keeps its own solvers, optimizers, profile and
posterior machinery, standards writers, app server or plot engine: it is a domain layer on the core.

### 3.3 Order and parallel work

```
P0 freeze oracle + parity rules
 -> generic layer (core): pkt-problem extensions, pkt-sbml write, pkt-petab, pkt-standards, pkt-io,
    pkt-plot, pkt-report, pkt-app
 -> domain layer (PhosKinTime): pkt-mech -> pkt-param -> pkt-plan -> pkt-run -> cutover
```

P0 (M) comes first and blocks all. Before the work splits, one person-or-agent fixes the interfaces: `ExportPlan` JSON,
problem JSON additions, the index and table types. The core workers build the generic layer here. The domain crates
are PhosKinTime's work, done with the owner on its working branch, each after the generic layer it uses.

| worker | owns (only) | items | can start |
|---|---|---|---|
| C0 integrator | root `Cargo.toml`, `Cargo.lock`, `deny.toml`, `docs/LICENCES.md`, `schema/`, `crates/pkt-py`, `crates/pkt-cli`, `python/`, `ACCEPTANCE.md` | P0, interfaces, bindings, merges | now |
| C3 | `pkt-problem` | objective terms, noise, prior densities, coordinates | now (against dumped PhosKinTime arrays) |
| C4 | `pkt-io` | format readers and writers | now |
| C6 | `pkt-sbml`, `pkt-petab` | E, SBML and PEtab rows | writer against dumped plans now |
| C7 | `pkt-standards` | E, the other core rows | after plan JSON |
| C9 | `pkt-serve`, `pkt-app`, `pkt-wasm`, `web/`, `pkt-cpdust` | F app and browser | serve, cpdust now; wasm after `pkt-sim` portable build |
| C10 | `pkt-plot`, `pkt-report` | F primitives | now (they read finished run files) |
| C11 | `gates/`, `validation/`, `bench/` | C, core rows | now |
| C1 (domain) | `pkt-mech` | A, mechanism rows | after interfaces |
| C2 (domain) | `pkt-param`, then `pkt-plan` | B rules; `make_plan`, perturb, export mapping | param after the index type; plan after C1 |
| C5 (domain) | `pkt-study`, `pkt-prune` | D domain rows | after `pkt-io`; unfitted after C2 |
| C8 (domain) | `pkt-config` | config, options | now |
| C10d (domain) | `pkt-analysis` | F figures, panel content, statistics | after C10 and C9's panel types |
| C12 (domain) | `pkt-run` | orchestration, run assembly, results contract | last: needs C2, C3, C5, C8 |

No two workers touch one crate or file; requests for a shared file go to C0. New core crates enter this workspace
through C0 before a worker starts. Current crate work in `pkt-sim`, `pkt-fit` and `pkt-trf` (the replacements proper)
is not part of this table and must not be edited by these workers; the Fréchet row goes to the owner of `pkt-fit`.

### 3.4 Costs the owner should see

- **PhosKinTime stays most of its own code.** A count of the Python under `phoskintime/` at `4dca548` (read only,
  `find … -name '*.py' | xargs wc -l`): 67,902 lines, of which `networkmodel/` 57,863 (`model` 10,957, `exchange`
  7,587, `run` 6,957, `fit` 6,274, `sim` 5,452, `data` 5,078, `app` 4,856, `uncertainty` 4,683, `analysis` 4,060, its
  two top-level modules 1,959), `common/` 3,817, `study/` 2,281, `config/` 1,287, `networkpruning/` 817, the package
  root 1,837. Tests, `tools/`, `validation/` and notebooks are not counted.
- **Estimate of the split**, by assigning whole files to one side from their row above (a judgement, not a
  measurement): about 33,600 lines (50%) are domain, about 9,800 (14%) are replaced by the core, and about 24,500
  (36%) are in files that hold both. If half of the mixed lines stay, PhosKinTime keeps about 46,000 lines, roughly
  two thirds; the range is 34,000 to 58,000. These are today's Python lines counted by ownership. Porting a domain
  part to a domain crate removes Python but not PhosKinTime's responsibility for it, and the size of the Rust is not
  estimated.
- Porting domain parts to Rust is still a large rewrite, but an optional one per item. Until a part is cut over,
  upstream feature work on it has to freeze or be ported twice.
- The existing gates G1, G2, G3, G5 are not all passing (`GATES.md`); moving the source of truth on top of them
  stacks unverified layers. Cutover of a layer should wait for its gates.
- Independent verification gets weaker (section C).
- `ARCHITECTURE.md` and `CLAUDE.md` (scope: block solver and optimizer) need owner-approved edits to cover the generic
  parts above. `phoskintime-core-model/1` keeps carrying no family names.

### 3.5 Not verified

Third-party crate and library licences are from general knowledge, not checked with `cargo deny`; `resvg`, Typst's
dependency tree and the HTTP/TLS stack in particular. Line numbers are definition starts at `4dca548`; module
internals were read selectively, so sizes, the core/domain assignment of mixed files and porting risks are judgement.
Byte-identical SBML and CellML output without libSBML has not been shown to be achievable.

## How the three parts fit together

1. Wave 0 (blocks all): the owner decisions above, oracle freeze, parity classes and tolerances in `ACCEPTANCE.md`,
   binding split B0, interface types (`ExportPlan` JSON, problem JSON additions).
2. Bindings on what exists (B1-B2, B5-B7; Part 1 F, R1, P1), the SBML writer X1 and the wasm engine A2 started in
   parallel (the long poles), Part 3 parts that need no new interface (`pkt-plot`, `pkt-report`, `pkt-io`, `gates/`;
   on the PhosKinTime side `pkt-config`) started at once.
3. Fit and uncertainty on `fit_engine = "core"` (B5-B7): sbmlsim leaves the fit path.
4. Simulation, sensitivity, Explorer (B3, B4, B8; S rows): sbmlsim leaves simulation.
5. Writing (X1-X3, Part 3 E), then model generation and the plan in PhosKinTime's domain crates (Part 3 A, B):
   sbmlutils and python-libsbml leave.
6. Browser (A1-A4, B9, Part 3 F app): sbmlsim-core and sbmlsim-web leave; then the pins go together (1.5).
7. Orchestration last: `pkt-run` is a PhosKinTime domain crate. PhosKinTime becomes a domain layer on the core, not
   a thin shell.

One integrator owns the shared files across all three parts (B0 in Part 2 is C0 in Part 3): the root `Cargo.toml`
and `Cargo.lock`, `deny.toml`, `docs/LICENCES.md`, `schema/`, `crates/pkt-py/src/lib.rs`, `crates/pkt-cli`,
`python/phoskintime_core/__init__.py`, `ACCEPTANCE.md`, `GATES.md`. A crate has one owner at a time across the parts
(for example `pkt-sbml`: X1 in Part 1 is C6 in Part 3; `pkt-problem`: B7 in Part 2 is C3 in Part 3, which then
takes B7's problem changes).

## Contract risks to settle before wiring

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

## Corrections to other documents

- `INTEGRATION.md:458` lists scans, Sobol'/Morris and bands as not covered by the bindings: true for the bindings,
  but the Rust implementations exist (`scan.rs`, `gsa.rs`, `bands.rs`).
- `INTEGRATION.md:589` says the native SBML read side exists but the PyO3 path does not use it yet: still true.
- `CLAUDE.md` lists a `wasm/` folder; it does not exist (the wasm crate is planned, `ARCHITECTURE.md:39`).
- `INTEGRATION.md`'s call-site map (465-643) was made at an older PhosKinTime HEAD; this file is current at `4dca548`.
