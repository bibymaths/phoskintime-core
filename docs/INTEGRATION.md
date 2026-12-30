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

- **Plan:** [`INTEGRATION_PLAN.md`](INTEGRATION_PLAN.md): the ordered steps for PhosKinTime's `core-replacement`
  branch, the gaps and the dependency changes. Where it differs from the sections below (nanobind in place of PyO3), the
  plan is newer.
- Python bindings (first PyO3 + maturin, now nanobind over a Rust C ABI), with a surface that matches the sbmlsim / sbmlsim-core calls PhosKinTime makes. sbmlsim stays available as the fallback. **Built** for the fit side (2026-12-25): see the next section.
- Call-site map: below. A per-site replaceability list for roadrunner, AMICI and pyPESTO (drop-in / needs-feature / keep) has been asked of the PhosKinTime session (2026-12-24).

## The Python bindings, and what PhosKinTime would change to use them

Nothing in PhosKinTime is changed from here. This section says what exists in this repository and what a later
PhosKinTime change would do. The call sites come from reading PhosKinTime v0.7.4 (`aed9450`) and the SciPy engine
(`fit/fit_scipy.py`) of the current PhosKinTime checkout; nothing of PhosKinTime was run.

### What exists

- **Build.** The C++ module `bindings/nanobind` (nanobind, stable ABI) over the Rust C ABI `crates/pkt-capi` (its
  header `include/pkt_capi.h` is cbindgen's output, compared in CI), and the root `pyproject.toml` (scikit-build-core).
  The wheel holds `phoskintime_core` with the compiled module `phoskintime_core._core`. It is one wheel per platform
  for CPython 3.12 and later; PhosKinTime requires 3.14. cargo, CMake and a C++17 compiler are needed. Commands:
  `pip wheel --no-deps . -w <out>` or `python -m build`; in the checkout `tools/dev_build.sh <python>` builds the
  module into `python/`. Only Linux was built; wasm is out of scope. A wheel built on a newer glibc is tagged for it,
  so wheels for release come from `tools/nanobind_manylinux.sh` (`manylinux_2_28`; release workflow not written).
  - `pkt-capi` is a member of the root workspace: `cargo test --workspace` runs its tests and needs no Python.
  - The JIT is on, as in the `pktcore` binaries (the core's `jit` feature: Cranelift native code for the one-lane
    tapes on x86-64, nothing elsewhere; the same bits as the interpreter). `jit_enabled()`, `jit_available()`,
    `set_jit(on)`; `PKTCORE_JIT=0` in the environment switches it off.
- **Runtime dependency.** NumPy. The exporter modules import python-libsbml themselves when called, as before;
  libsbml is not a dependency of the package.
- **`phoskintime_core._core.Problem`.** Load with `Problem.from_json(text)` / `Problem.from_file(path)`; it pickles as
  its problem document.
  - Properties: `n_x`, `n_residuals`, `n_measurements`, `parameter_ids`, `parameter_scales`, `table_ids`,
    `x_nominal`, `bounds`, `bounds_linear`, `nominal_linear`, `observable_ids`, `state_ids`, `experiments`, `t0`,
    `reference`.
  - Methods: `to_scale` / `from_scale`, `residuals(x)`, `jacobian(x)` and `residuals_and_jacobian(x)` (forward
    sensitivities), `evaluate(x)` (residuals, `data_cost`, `prior_cost`, `cost`, `nll`, `data_by_observable`),
    `simulate(x, selections=, times=, experiments=)`, `fit(starts, threads=, optimizer=, ptrf_structure=,
    ptrf_secant=, ptrf_tr_solver=, ftol=, xtol=, gtol=, max_nfev=, max_iter=)`, `fit_start(x0, held=)`, `laplace(x, rank_tolerance=, noise="exact")`,
    `posterior_json(x, covariance=, noise="exact")` (`covariance`: the document of a covariance given in place of the
    core's own), `log_density(xs, value="nll", bounds=True, threads=0, lanes=0, step_control="shared",
    progress=None, cancel=None, rtol=, atol=, method=, max_steps=, newton_tol=)` (B7: rows of xs in batches of
    lanes on threads; with `step_control="per_lane"` each value equals `-evaluate(x)["nll"]` of its row alone, bit
    for bit, for every thread count and lane width, with `"shared"` it depends on its batch; `-inf` where a row fails, is outside the bounds or not finite). `evaluate` also returns `sigma`.
    `phoskintime_core.posterior.LogDensity(problem, **options)` is the sampler's callable (a row: a float; rows: an
    array, zeus `vectorize=True`; pickles).
  - An experiment is a (condition, pre-equilibration condition) pair; a measurement naming no condition is in the
    problem's single condition (the core's rule), so the backend's rows of a failed experiment (1e3, Jacobian 0)
    are only that experiment's (tested: one condition, measurements without it, some pre-equilibrated in it).
  - Every call takes `rtol`, `atol`, `method`, `max_steps` and `newton_tol`. The defaults are the fit's (KenCarp5,
    1e-8 / 1e-10, Newton tolerance 1e-3, optimizer `ptrf`; `newton_tol=3e-2`, `ptrf_secant=k` and `ptrf_tr_solver="lsmr"` (SciPy's
    iterative trust-region subproblem; the dense solve stays the default) are options; owner 2026-12-27).
    From 256 parameters the default (`ptrf_structure="auto"`) factors the scaled Jacobian with a sparse QR (the
    exact subproblem, up to rounding; 3.7x faster at 800 parameters, 4.6x at 1500 on invented problems; owner
    2026-12-27); `ptrf_structure="sparse"` forces it, `"dense"` keeps the dense QR + SVD. `json` is the document as loaded.
  - Arrays must hold real numbers: complex, string and object arrays raise `TypeError` (NumPy's cast would drop the
    imaginary part with a warning only), and so do masked arrays, also inside lists and tuples (`numpy.asarray` would
    drop the mask and read the data under it). Output times that are not finite raise `InputError`.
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
    `(problem, settings)`. `load_petab` goes through `petab_import.from_petab`, which needs libsbml. Its `opid`
    defaults to sbmlsim's id of the problem: sbmlsim's PEtab reader takes the `sbmlsim` extension's `opid`, else the
    problem's `id`, else `PetabExperiment`, and petab1to2 writes no extension, so PhosKinTime's exports are
    `PetabExperiment` (measured), as in sbmlsim's messages and `posterior.json`; `load_core` keeps the model id. A
    problem `id` which sbmlsim's validation refuses (not a string, or not matching `^[a-zA-Z_]\w*$`; measured: 123,
    true, '' and '007') raises `PetabIdError` (a `ValueError`); `id: null` is `PetabExperiment`. sbmlsim raises
    pydantic's `ValidationError` (a `ValueError`) for an id which is no string, and jsonschema's `ValidationError`
    (not a `ValueError`) for one failing the pattern, its message `'007' does not match '^[a-zA-Z_]\\w*$'`. Where
    jsonschema is importable (sbmlsim depends on it, the package does not), the backend's error for the pattern is
    jsonschema's `ValidationError` too (a subclass named so and an `InputError`, not a `ValueError`), with sbmlsim's
    message and `str` (measured: equal for '', '007', 'a-b', 'a b' and 'é1'); without jsonschema, a `PetabIdError`
    (a `ValueError`) with that message.
  - `CoreProblem` has `parameters` (`pid`, `lower_bound`, `upper_bound`, a writable `start_value`: the nominal
    value clipped into the bounds, as sbmlsim's PEtab reader sets it), `pids`, `bounds`, `opid`,
    `initialize(settings)`, `to_scale`, `from_scale`, `residuals`, `optimizer_jacobian`, `cost_least_square`,
    `_last_evaluation_failed`, `start_values` and `prior_correlation`.
  - `CoreProblem(..., prior_correlation=[(a, b, rho), ...])` writes the pairs into the problem document before it is
    converted and compiled (so the refusals below apply to them); pairs that differ from the document's own raise
    `InputError`.
  - `start_values(size, algorithm=LEAST_SQUARE, sampling=LOGUNIFORM_LHS, seed=None)` has sbmlsim's signature and
    return type (a list of arrays, `None` per run for `DIFFERENTIAL_EVOLUTION`). `sampling=START` is every run at
    the start values. The other designs (`LOGUNIFORM_LHS`, the default, `LOGUNIFORM`, `UNIFORM`, `UNIFORM_LHS`) are
    drawn from the core's own random streams (owner decision 2026-12-27), so a seed does not give sbmlsim's points:
    a parameter searched on `log` / `log10` is log-uniform under the `LOGUNIFORM` designs, every other one uniform.
    Compare fit outcomes statistically, or read the starts of an earlier run and pass them to `fit`. `algorithm` must be sbmlsim's enum member
    (an object with `name`): for the string `'LEAST_SQUARE'` sbmlsim returns `[None] * n` (measured), which the
    backend does not copy; a string, `None` or a number raises `InputError`.
  - The core's own calls: `fit` (starts in model units, clipped into the box as the SciPy engine does), `fit_start`
    (held parameters), `evaluate` and `simulate`.
  - `fisher_information(problem, settings, ps, ...)` and `posterior_laplace(problem, settings, ps, ...)` take
    sbmlsim's arguments. The second gives `mean`, `covariance`, `standard_deviations`, `pids`, `k`, `problems` and
    `write(path)`, which writes sbmlsim's `posterior.json`.
    - `step`: sbmlsim then takes the data's Jacobian by central differences of that relative step (measured: with
      `step=1e-2` its Fisher matrix moves by 9.6e-5 relative from its default, which agrees with the backend's to
      6.8e-7 on an invented problem). The core's Jacobian is from forward sensitivities, so a `step` other than None
      raises `UnsupportedError` naming it, in both calls. `alpha`, `rank_tolerance`, `n_cores` and
      `require_sensitivities` do not change sbmlsim's matrix (measured, 6.8e-7 in every case) and are not used.
    - Accuracy. A review checked the Fisher information against a closed-form computation in 40 digits: the core's
      standard deviations agree with it to 3.5e-10 on 200 points, where sbmlsim's are off by 2e-6 to 7e-6. On one
      invented problem (a species observed at t ≈ 1e-4 and 1e6) sbmlsim's Fisher entry of a fast rate is exactly 0
      where the true value is 1815.075 (the core's 1815.07505): sbmlsim's predictions at t = 5e-5 to 2e-4 do not move
      with that rate (its `jacobian_of` was `sensitivities`). So where the backend and sbmlsim differ by about 1e-6
      in a standard deviation, the backend's is the accurate one.
    - `fisher=` of `posterior_laplace`: checked as sbmlsim checks it (measured): the pids and the objective must be
      the problem's, and the values the parameter set's to a relative 1e-12 (accepted at 9.9e-13, refused at
      1.01e-12, either sign, on a `lin` and a `log10` parameter). Otherwise `FisherMismatchError` (a `ValueError`)
      with sbmlsim's message, `'<opid>': the Fisher information of '<sid>' (objective '<objective>') is not the one of
      the parameter set '<sid>' (objective '<objective>').` The matrix given then takes the place of the data's
      curvature, as in sbmlsim, which uses it as given, whatever scale it was taken on (measured at k = 0.48: sd
      0.0431320 with its own, 0.0305558 with that matrix doubled, 0.0977626 with one taken on `LOG`; the backend
      agrees to 1e-8), with the core's prior Hessian. The rank test and the document are then that precision's
      (its inverse, symmetrised as the core's, through `posterior_json(x, covariance=)`), so a data Fisher of the
      core's which is singular where the matrix given is not refuses nothing (measured: a parameter the model does
      not use, under `likelihood`, with a full-rank matrix given: sbmlsim's covariance to 1e-12, without the matrix
      both refuse it). `fisher_information`'s result carries `sid` (the parameter
      set's), `values` and `objective` for the check. Before that, sbmlsim checks the matrix itself
      (`FisherInformation.to_dict`, sbmlsim-core's `fisher_decomposition`; measured on 90 matrices, the symmetry
      threshold to the ulp at four scales), and the backend in the same order and words. First `to_dict` reads the
      rows as numbers and then the matrix's `shape` and `dtype`, so a 1-D matrix raises Python's `TypeError`
      `'numpy.float64' object is not iterable`, a 3-D one `TypeError` `only 0-dimensional arrays can be converted to
      Python scalars`, and a list of lists `AttributeError` `'list' object has no attribute 'shape'` (measured; the
      backend raises the same, none of them a `ValueError`). Then (`FisherMatrixError`, a `ValueError`): `The Fisher
      information must be a square matrix, not of the shape (2, 3).`; `The matrix is not
      finite: a[i, j] = NaN.` (the first in row-major order); `The matrix is not symmetric: a[i, j] = 0e0, a[j, i] =
      5e0.` where `|a[i, j] - a[j, i]| > 1e-12 max |a|` (the first i > j in row-major order, the numbers as Rust's
      `{:e}`). A square matrix of the wrong size is refused later, after the fisher's identity and the prior's
      support (`A matrix of 2 x 2 needs 4 values, not 9.`).
    - The order of sbmlsim's refusals in `posterior_laplace` (measured): the given matrix, the given fisher's
      identity, the simulation (without a fisher: `'<opid>': the simulations of the parameter set '<sid>' failed (an
      integration of a condition failed), so the Fisher information of the complete data cannot be evaluated.`, also
      from `fisher_information`; the backend's `SimulationFailedError`, a `ValueError` and the core's
      `SolveFailedError`), the prior's support (below), the given matrix's size. With a fisher given sbmlsim does not
      simulate; the backend still does, for the core's prior Hessian, after the same checks, so at a point whose
      simulation fails it raises where sbmlsim (with a valid prior there) answers. Only an integration failure is
      put in sbmlsim's words.
    - The prior's Hessian. sbmlsim takes it by central differences, and refuses where they reach a point of density
      0 (sbmlsim-core's `stats_posterior_laplace`, measured on 95 points of 12 invented problems: every refusal and
      its message). Under `posterior` with a prior on an estimated parameter: steps h_j = 1e-4 max(1, |x_j|) around
      a centre moved inside the bounds on x's scale (`ub - h` if `x + h > ub`, then `lb + h` if `x - h < lb`), at
      c ± h_j e_j parameter by parameter, the others at their moved centres. x is sbmlsim-core's of the parameter
      set's values, the `libm` crate's `log` / `log10` (`libm_to_scale`; at 0.0006004452354609654 one ulp from the
      platform's ln, which moves the stencil: measured), and so are the bounds the centre is moved inside: libm's x
      of the bounds in the model's units, as the core's bounds on x are (libm's too). The platform's `math.log` /
      `log10` differ from libm's by an ulp at 4.7 % of ln and 1.6 % of log10 bound values (443 sampled), both ways;
      measured at 92 points within 2.5 h of 11 such bounds (ln and log10, both edges, libm's x outside the platform's
      bound and inside it, PhosKinTime's ℓ = ln θ on `lin` searched on log10 among them), every outcome and message
      the backend's. The posterior mean and `FisherResult.x` are the platform's x, as sbmlsim reports them (its mean
      is `to_scale` of the values with Python's `math`; measured, bit for bit); the core is evaluated at that x
      clipped into its bounds wherever the values lie within theirs (outside them it raises `InputError`). With
      `scales="sbmlsim"` sbmlsim's other rules on a bound are the platform's as well: the uniform priors' points of
      density 0, their difference quotient's direction and the bound checks of `problems` use the platform's x of the
      bounds clipped into the core's box, and the platform's `exp` / `10 ** x`. Bit-for-bit agreement with sbmlsim in this mode is measured on Linux (glibc), whose `log`
      is an ulp from the core's libm at some bounds; macOS and Windows have another `log`, and the tests resting on the
      Linux measurements run on Linux only (owner 2026-12-30). The core's own scales do not depend on the platform. The stencil decides only sbmlsim's refusals: the
      backend's prior Hessian is the core's exact one at x, so within h of a bound, where sbmlsim's quotients are
      taken around the moved centre, a standard deviation can differ from sbmlsim's (measured: 2e-5 to 2e-4 relative
      for normal(0.0835; 0.0835) of a log10 parameter on [0.0118, 0.590], within h of the upper bound; beyond h they
      agree to 1e-6). Every prior of sbmlsim is truncated at the parameter's
      bounds, so every estimated parameter's density is 0 outside its bounds whatever its prior (normal, log-normal,
      uniform, or none: petab1to2's uniform prior of the bounds), and a uniform prior's outside [a, b] too: the
      support is [max(a, lb), min(b, ub)], closed (a `lin` value on a bound has density; measured). Its values at the
      stencil points are libm's (`exp`, `pow(10, x)`, which sbmlsim-core links), not clipped into the bounds, and can
      differ from the platform's by an ulp (libm reads `exp(ln 3.0000000000000004)` as 3.0). A point outside the
      support raises `ValueError` `The prior is not defined at [values], its Hessian cannot be computed.`, the values
      as Python's repr (`2.0000000000000004e+16`, `9.999999999999999e-06`). The backend does the same with
      `libm_from_scale` (`PriorUndefinedError`, a `ValueError`, the same message). This refuses, as sbmlsim does:
      - within h of a bound which libm's round trip leaves, whatever the prior (measured: log10 bounds 0.0005, 0.0025
        and 5, ln 0.0002 and 0.0006; with normal, log-normal (`parameterScaleNormal` on log10, PhosKinTime's
        default), uniform priors on or wider than the bounds, and none); there the core's `ptrf` fit ends when the
        optimum is beyond the bound (an ulp to 1e-11 inside; tested);
      - within h of a bound where a flat prior is a few ulps inside the bounds (PhosKinTime's flat priors), where the
        core's `ptrf` fit ends likewise (tested).
      Without a prior on an estimated parameter, and under `likelihood`, there is no prior Hessian and no refusal.
      A normal prior whose density underflows to 0 (|z| above about 38) is refused by sbmlsim too; the backend does
      not reproduce that. sbmlsim's residuals do not have this truncation's zeros: they clip the value into the
      bounds (measured: on both bounds the cost is finite with normal, log-normal and wide uniform priors, its
      difference across the box the backend's to 1e-9), so the optimizers and the rows below concern only a uniform
      prior short of a bound.
    - Objective `likelihood` (PhosKinTime calls it with priors off): sbmlsim's precision is then the data's `J'J`
      alone (the uniform priors of the bounds), and so is the backend's, on the problem without its priors; the
      document's `objective` is `likelihood`. On an invented problem the covariances agreed with sbmlsim's to 3e-9 at
      the MAP and to 3.0e-6 near the lower bound, where sbmlsim's difference quotients are less accurate (the
      backend's agrees with the closed form to the solver's 1e-9).
    - `problems` are sbmlsim's, in its words (measured): a parameter whose distance to a bound on x's scale is at
      most 1e-3 of the width of its bounds there (inclusive; on `lin` [0, 1000], 999 is at the bound, one ulp below is
      not) is `'<pid>' is at a bound, the posterior is cut off there and is no normal`; otherwise one whose 95 %
      interval x ± 1.959963984540054 sd reaches past a bound is `the 95 % interval of '<pid>' reaches past a bound,
      which cuts off the posterior`. The core's own `posterior_json` has its own words and its at-bound rule
      (1e-8 max(1, |bound|)); the covariance does not depend on either.
  - `posterior_laplace` tests the rank of the precision as sbmlsim does (sbmlsim-core's `stats_posterior_laplace`,
    probed on matrices of known spectrum): the eigenvalues of the precision itself, not equilibrated; one that is
    not above `rank_tolerance` times the largest (a negative one too) is a direction the data and the priors do not
    constrain; default `rank_tolerance` 1e-8, sbmlsim's `DEFAULT_RANK_TOLERANCE`. Such a direction raises
    `UnconstrainedError` (a `ValueError`, as sbmlsim's, and an `InputError`) with sbmlsim's message, naming per
    direction (smallest eigenvalue first) the parameters whose weight in the unit eigenvector is above 0.1. The core's
    own `laplace` equilibrates the precision first and has the default 1e-12, so it keeps directions sbmlsim refuses:
    on an invented problem with one weakly identified parameter (prior sd 1e3) sbmlsim refuses at 1e-8 and gives a
    covariance at 1e-9, and so does the backend (tested). The precision is the core's (exact sensitivities and prior
    Hessian); sbmlsim's is from difference quotients, so near the tolerance the two tests can still decide
    differently. On that problem sbmlsim's covariance of the weak parameter is 6.2 % below the backend's: the inverse
    of sbmlsim's covariance minus its Fisher matrix, its prior Hessian, is 1.0658e-6 there, where the prior
    normal(0, 1000) has 1e-6 (the well-determined parameter's variance agrees to 1.8e-5). Where the unconstrained
    directions share an eigenvalue (a null space of more than one dimension) their eigenvectors are arbitrary: the
    number of directions is sbmlsim's, the names per direction can differ from its (11 of 12 random degenerate cases
    named differently, the count the same in all).
  - `Settings` has the fields of sbmlsim's `FitSettings`, so `dataclasses.replace` works on it, and is frozen, as
    sbmlsim's: a changed setting is a new object given to `initialize`. sbmlsim's own `FitSettings` objects are read
    by attribute (below).

### Settings, failed simulations and scales, as sbmlsim 0.84.0 has them

Read from sbmlsim 0.84.0's source (`sbmlsim.fit.options`, `sbmlsim.fit.optimization`, `sbmlsim.fit.petab_v2.reader`,
`sbmlsim.model.tolerances`) and PEtab's `petab/v2/petab1to2.py` in a read-only environment. Invented PEtab
problems were run with sbmlsim from that environment (scratch directory, nothing installed or changed) to see what its
compiled engine returns: two for the failure semantics, and six for the priors and the residual sign (the
reviewer's three and three more, at rtol 1e-12, atol 1e-14).

- **What the backend reads from `FitSettings`.** `Settings.of` reads all twelve fields.
  - Taken: `objective` `likelihood` or `posterior`; `relative_tolerance`; `absolute_tolerance` as a number, or as
    sbmlsim's `AbsoluteTolerance` with one value for `amount`, `concentration` and `other` (PhosKinTime's
    `replace(settings, absolute_tolerance=float(atol))` makes one); `parameter_scale` (see the scale rule below).
  - Refused with `UnsupportedError` naming the setting, when other than the default:
    - `objective` `least_squares` (the core has no weighted least squares);
    - `loss_function` (other than `linear`);
    - `weighting_curves`, `weighting_points`, `count_weighting` (sbmlsim's likelihood and posterior read no weights
      either);
    - `error_model` (the core reads the noise of the problem document);
    - `initial_time_step` other than 0 (the core picks its first step);
    - `data_at_change` `before` (the core's outputs at a change are the state after it, as PEtab and as sbmlsim's
      PEtab reader sets it);
    - an `AbsoluteTolerance` with values per kind, overrides per state or a `relative` tolerance;
    - a field `Settings` does not know (a misspelled name, or a setting of a newer sbmlsim), naming it.
  - Only `None`, `Settings` and dataclasses (sbmlsim's `FitSettings` is one) are read. A dict or another object
    raises `TypeError`, naming the attributes that are not settings: no setting is ignored.
- **Failed simulations** (measured on the probe, one of two conditions failing):
  - `residuals`: the measurements of the experiments whose simulation failed get 1e3 (sbmlsim's
    `LIKELIHOOD_FAILURE_RESIDUAL`); the other experiments' rows and the prior rows are computed; `_last_evaluation_failed`
    is set. A residual that is not finite (e.g. the log of a negative prediction) is 1e3 and fails the evaluation too.
    SciPy's TRF continues from such a point; with NaN it would stop.
  - `optimizer_jacobian`: the rows of a failed experiment are 0, the others computed. It does not change
    `_last_evaluation_failed`, as sbmlsim's does not.
  - `cost_least_square`: infinite, and sets the flag. Otherwise it is sbmlsim's `½ Σ r² - offset`, the negative
    log-likelihood (`likelihood`) or log-posterior (`posterior`). The backend returns the core's `nll`; for the
    likelihood, the `nll` of the problem without its priors.
  - x outside the bounds (on x's scale; the bounds themselves are inside) under `posterior`, when an estimated
    parameter has a prior: sbmlsim's priors are truncated at the bounds, and petab1to2 gives every other estimated
    parameter the uniform prior of its bounds, so its evaluation fails there. Measured on an invented one-parameter
    problem (k `log` on [1e-3, 100], at k = 150 and 5e-4): the data rows computed, the prior row 1e3,
    `_last_evaluation_failed` set, the cost infinite, the Jacobian's prior row NaN. The backend does the same (the
    prior rows of the parameters outside; a parameter without a normal prior has no row, the evaluation still fails,
    and its Jacobian has no NaN). Without a prior on an estimated parameter sbmlsim's posterior does not fail outside
    the bounds (measured: costs 199.45 at log10 k = ub + 0.1, 188.80 at k = 5.1 and 189.33 at -0.1 on `lin` [0, 5],
    also with a prior on a fixed parameter, which sbmlsim does not fit), and neither does the backend (the same
    costs). Under `likelihood` there is no prior and no such failure, as in sbmlsim.
  - The rows of the other experiments come from problems of each experiment's measurements alone. Where nothing
    fails they are the problem's rows bit for bit (tested).
- **Sign.** sbmlsim's measurement residuals are prediction minus data, `(T(h) - T(y)) / σ`; the core's own are
  data minus prediction. The backend's `residuals` and `optimizer_jacobian` give the measurement rows in sbmlsim's
  sign (the core's negated, which is exact). The probe's data rows agreed with sbmlsim's, sign included, to 1e-9.
  The prior rows are the core's `(v - μ) / sd`. The core's own calls (`evaluate`, `fit`, `CoreProblem.core`) keep
  the core's sign.
- **Differences that remain** (from the probes):
  - Row layout. sbmlsim's residual vector is, per observable, its measurement rows and then a constant row per
    measurement for the noise term, `sqrt(2 (ln σ + ½ ln 2π) + 100)` with 50 per row in `offset` (9.860665 for
    σ = 0.1); then its prior rows, which have a form of their own: `sqrt(c - 2 ln p(θ))`, with `c` twice the
    largest log density on a grid of the bounds plus 1 (measured: 1.118034 and 1.414214 = `sqrt(z² + 1)` for
    `normal(0.4, 0.2)` at z = 0.5 and 1; 1.0 for a uniform prior inside it; 1e3 where the density is 0). The core
    has one row per measurement in document order, then one per prior of an estimated parameter that has one
    (`crates/pkt-problem/src/prior.rs`: `(u - μ') / σ` for the normal family, an offset row for the others).
    The core reports what these rows (and the constant difference of the prior
    rows) add to `½ Σ r²` as `cost_constant` (`evaluate`, a fit's dict, `CoreProblem.cost_constant()`): core
    `½ Σ r²` + `cost_constant` = sbmlsim's `½ Σ r²` (2026-12-30, `python/tests/test_sbmlsim_fit.py`, 1e-12).
    Constant rows do not
    move an optimum while σ is not estimated. Where the noise varies with x (2026-12-27: a noise formula that
    reads an estimated parameter, a state, a discrete variable or a constant an initial assignment or event sets,
    e.g. PhosKinTime's `exp(ln_sigma_<m>)` under `noise_sigma = "estimated"`), the core adds sbmlsim's form of these
    rows for those measurements only, `sqrt(max(2 t + c, 0))` with `t = ln σ + ½ ln 2π` plus the transformation's
    term and `c = 100` (`+ max(0, -2 ln y)` under log / log10, sbmlsim's `likelihood_offsets`), after the data rows
    in measurement order and before the prior rows (`Eval::scale_cost`, `Problem::n_scale_rows`): the core's
    least-squares cost is then the PEtab `nll` plus a constant, so its fits minimise the reference's objective.
    This backend's sbmlsim surface has these problems too (2026-12-30; before it refused them): the data rows, then
    the scale rows, then the prior rows, and `J'J` of data and scale rows as its Fisher information and the data part
    of its Laplace precision, which is sbmlsim's (measured, `python/tests/test_sbmlsim_fit.py`, 1e-6). sbmlsim's own
    `optimizer_jacobian` is up to 2e-3 off the central differences of its residuals on those problems (with a fixed
    noise too); the backend's agrees with the differences to 1e-6. The core's Laplace approximation (`pkt-fit`
    `laplace`, B7) takes such noise differently: the expected Fisher information of a normal approximation (`pkt-fit` `laplace`, B7) takes it: the expected Fisher information of a normal
    whose mean and σ vary with x, `Σ m mᵀ + 2 ℓ ℓᵀ` with `m` the mean's derivative over σ and `ℓ = ∂ ln σ`
    (`noise="exact"`, the default; `noise="mean"` keeps only the mean's term); the scale rows are a fit device and
    no part of it.
  - Cost constants (`posterior`). The probe's likelihood cost was the PEtab sum `Σ ½ r² + ln σ + ½ ln 2π`, which is
    the core's data `nll`. Since 2026-12-28 (ACCEPTANCE.md "Priors, one method") the core's priors are PEtab v1's as
    petab 0.11 implements them: densities of the linear value, a normal (Laplace) prior truncated at the bounds with
    its `ln Z`, a uniform prior clipped to them. Those are sbmlsim's (PEtab v2's) terms, so the posterior costs
    agree without a constant, but for `ln(ub - lb)` per estimated parameter without a prior when another has one
    (petab1to2 gives it a uniform prior on its bounds; the core gives it none). The tests compare the backend's cost
    with sbmlsim's measured costs directly (`python/tests/test_backend.py`). Before, the core's priors had no `ln Z`,
    the log-scale `parameterScaleNormal` was a density on the scale and the uniform's constant was `ln(b - a)`, and
    sbmlsim's cost minus the backend's was, per estimated parameter, `ln Z` (normal), `ln s + m - d²/2 + ln Z`
    (converted log-scale `parameterScaleNormal`), `ln(ub - lb)` (no prior) and `ln(ub - lb) - ln(b - a)` (uniform
    containing the bounds). On the probes these constants made the prior part of the cost (posterior minus
    likelihood) agree with sbmlsim's to 1.9e-13 relative in all five probes the core loads (-0.290967554752 for
    PhosKinTime's pattern, one `log` parameter with `parameterScaleNormal`(-1, 0.5) on [1e-3, 100] searched on
    `log10`; -0.193039554159 a `log10` parameter; -1.125 the first searched on `log`; 0.147878323860 and
    -1.520186566636 three parameters, two log-normal and one without a prior, on `log10` and `log`; 0.069258 the
    first probe: `ln 2` for a parameter on [-1, 1] without a prior plus `ln Z = -0.623889`). The whole cost agreed to
    1.9e-10 relative, which is the integrators' difference: on the one-state probe both engines' data residuals are
    within 4e-10 of the exact solution at rtol 1e-12. The MAPs agreed to 2.2e-8 (one parameter, `minimize_scalar`)
    and 2.6e-7 (three parameters, Nelder-Mead on each cost).
  - sbmlsim's `optimizer_jacobian` of the measurement rows differed from the exact derivative by 1e-3 relative on
    the one-state probe (central differences of its own residuals by up to 6e-8; the core's sensitivities by 4e-10). A
    SciPy fit that passes `jac=problem.optimizer_jacobian` therefore stops at slightly different points with the
    two backends.
  - A condition whose sensitivities fail where its simulation does not: sbmlsim takes central differences for its
    rows; the core's Jacobian fails, and its rows are 0.
- **The scale rule for PEtab v2 files without `parameterScale`.** PEtab v2 has no `parameterScale`, and the v2
  conversion of PhosKinTime's export (`petab1to2`) has none and no sbmlsim extension. This was checked on the
  baseline `tgfb_net_small_k1-v0.7.4`: v1 has `parameterScale` `lin` for all 132 estimated `ln_*` parameters, v2 has
  no scale column, and no lower bound is positive. sbmlsim then searches a parameter whose lower bound is not
  positive on the linear scale, and every other one on `FitSettings.parameter_scale` (default `LOG10`). The backend
  applies that rule with `scales="sbmlsim"`, the default of `load_petab`; the problem is compiled again when
  `initialize` changes `parameter_scale`. For that baseline the rule changes nothing (every parameter `lin`).
  `scales="document"`, the default of `load_core`, keeps each parameter's own scale, which in sbmlsim too takes
  precedence over the setting. For `load_petab` it refuses a v1 table without the `parameterScale` of an estimated
  parameter.
- **Priors in that mode.** PEtab v2 and sbmlsim define every prior as a density of the parameter's linear value;
  petab1to2 converts the v1 `parameterScale*` priors, and `sbmlsim_scales` converts them as it does:
  - `normal` and `uniform` are unchanged; `parameterScaleNormal` / `parameterScaleUniform` of a `lin` parameter
    become `normal` / `uniform`.
  - `parameterScaleNormal` (μ, σ) of a `log` / `log10` parameter is the log-normal density of θ in v2: ln θ ~ N(m, d),
    with m, d = μ, σ (times ln 10 for `log10`), and its Jacobian 1/θ: the core's `logNormal`(m, d), on whatever
    scale is searched. That is also the density petab 0.11 gives the v1 prior (a density of the linear value), so
    `scales="document"` and `"sbmlsim"` have the same cost there; they differ in the scale searched. This is
    PhosKinTime's export with `log_parameters=False` (`log` parameters with
    `parameterScaleNormal` priors), which `load_petab` now loads under sbmlsim's default `LOG10`. PhosKinTime's
    `log_parameters=True` export (`ln_*` parameters, `lin`, `normal` priors) needs no conversion.
  - Refused under `posterior` (not under `likelihood`, as sbmlsim, which builds them there), in sbmlsim's words
    (`PriorRefusedError`, a `ValueError`, as sbmlsim's `CoreProblemError`): a normal or log-normal prior which
    sbmlsim-core refuses to build, `'<opid>': sbmlsim-core does not fit the problem: The document fitproblem/1 has
    the prior 'normal' of 'k', which the engine does not evaluate.` (`'log-normal'` for a converted
    `parameterScaleNormal`), naming the first such estimated parameter in table order. sbmlsim-core's rule is not
    documented; reconstructed from its outcomes on 279 invented priors (every one reproduced): with the prior's mean
    μ and sd σ of its variable (θ, or ln θ for a log-normal prior) outside the bounds of that variable, it refuses
    where the normal's mass between the bounds, `Φ((hi - μ)/σ) - Φ((lo - μ)/σ)` with `Φ(z) = erfc(-z/√2)/2`, is 0
    (a mean more than about 8.29 σ below the lower bound, where Φ rounds to 1; above the upper bound Φ keeps its
    precision), or the density at the midpoint m of the bounds of θ, `φ(z)/σ` (divided by m for a log-normal
    prior), underflows to 0 (|z| above about 38.6). A mean inside the bounds was refused in no measured case (also
    where the midpoint's density underflows, normal(1; 0.001) on [0.0005, 10]). Examples: normal
    (0.00049; 0.001) on [0.0005, 10] (the midpoint 5.0 is 5000 σ above the mean) and normal(-0.8295; 0.1) on [0, 1]
    (8.295 σ below) are refused, normal(-0.829; 0.1) and normal(4.3; 0.1) on [0, 1] are not. Fixed
    parameters are not checked (sbmlsim fits none), nor the members of a `prior_correlation` (not measured).
  - Refused in both modes, naming the parameter: a `uniform` prior (or a `parameterScaleUniform` one, against the
    bounds on its scale, exactly) of an estimated parameter whose interval does not contain the bounds. The core,
    PEtab and sbmlsim have no density outside [a, b]; the core's nll is infinite there, while sbmlsim's cost is finite
    (measured: uniform(0.3, 0.9) on [0, 5] at θ = 0.2 gives sbmlsim's cost 500021.44, prior row 1e3, and no
    failure). PhosKinTime's exports put the interval at the bounds, which loads.
  - One case of a `uniform` prior short of the bounds loads: by at most 1e-12 relative (rounding: PhosKinTime writes
    the bounds of its flat priors as exp(ln lo), exp(ln hi), a few ulps off), where sbmlsim's density is 0 at no
    point of the box but the bound itself. sbmlsim reads the value as `clip(from_scale(x), lower, upper)` against
    [a, b] (measured on 185 points of 22 invented problems, all agreeing), so at such a bound its prior row is 1e3
    and its cost about 5e5 higher, not failed (uniform(0.05, 3) on [exp(ln 0.05), exp(ln 3)] at the upper bound:
    500143.37; uniform(0.3, 30) searched on `log`: 500211.85). The backend gives sbmlsim's values there: a row after
    the core's per such parameter, sbmlsim's value inside, `sqrt(1 + 2 max(ln L, 0))` with L the length of [a, b]
    within the bounds (its Jacobian 0), and 1e3 at the bound, with sbmlsim's difference quotient as its Jacobian,
    `±(1e3 - row) / δ`, δ = 1e-3 max(1, |x|); and `cost_least_square` the core's plus `5e5 - row² / 2`, the core's
    problem having the interval widened to the bounds (its density 0 at the bound otherwise) and the cost the
    difference `ln L - ln(ub - lb)` added back. The
    Jacobian of the row is sbmlsim's difference quotient everywhere (measured bit for bit, the sign of a zero
    included): in each column k the forward step δ_k, backward `(r(x - δ_k e_k) - r(x)) / -δ_k` when `x_k + δ_k` is
    above the upper bound; so it is `(1e3 - row) / δ` also where the forward step lands exactly on the bound
    (998221.3 at 3.0 / 10^0.001 below ub), and the other columns are 0.0, or -0.0 where their step is backward
    (measured: 381 entries of 165 points, two parameters with edges).
    On the reviewers' and these probes the rows, Jacobians and costs agree with sbmlsim's (rows to 1e-15, Jacobians
    bit for bit, costs to 1e-9). Where the density would be 0 on more than the bound point (a `lin` bound a few ulps
    off, or a difference-quotient point outside), or the bounds are narrower than two steps δ, the prior is refused.
    Of the core's optimizers, `ptrf` and `trf` never evaluate at a bound: their starts move 1e-10 max(1, |bound|)
    inside and every trial point is repaired into the open box (pkt-trf; basin's TRF `interior`), so they cannot end
    there (tested with the optimum beyond the bound: the start clipped onto the bound, the fit ends inside and its
    cost is the backend's). `blm` (its step scaled back by 0.995 of the distance can round onto the bound), `lbfgsb`
    and `tnc` (projected onto the bounds; measured: both end exactly on the bound, reporting the core's 5.16 where
    sbmlsim's cost is 500003.58) are refused by `fit` and `fit_start` while such a bound exists under `posterior`
    (`optimizer=None` is the core's default, `ptrf`);
    a result exactly at the bound raises in any case. `fit_start` with a parameter held exactly at such a bound (the
    core's fit keeps a held parameter at its start) raises `UnsupportedError`; `evaluate` reports the core's cost
    (of the interval widened to the bounds).
  - Refused, naming the parameter and the prior, where the backend does not convert the prior: a
    `parameterScaleUniform` prior of a log-scale parameter (log-uniform in v2, which no PEtab v1 type of a parameter
    searched on another scale gives); a `parameterScaleLaplace` prior or another type (not measured against sbmlsim);
    a log-scale `parameterScaleNormal` prior where sbmlsim searches the parameter on `lin` (a lower bound that is
    not positive, or `parameter_scale` `LINEAR`); and one in a `prior_correlation` (sbmlsim's correlation of a
    log-normal member was not measured). `scales="document"` reads all of them as
    PEtab v1 does.
  - Fixed parameters keep their scale and prior (a fixed parameter's prior is not part of the core's objective). The
    conversion is in the problem document the backend compiles.
  - Under `likelihood` the backend compiles the problem without its priors, as sbmlsim's likelihood reads none (the
    core refuses a normal prior with no mass inside the bounds, which sbmlsim's likelihood builds).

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
   - `problem.start_values(n, sampling=, seed=)`: sbmlsim's points are not reproduced (the core's designs come from
     its own streams).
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
  - `profile_likelihood`;
  - `differential_evolution` and sbmlsim's weighted least squares (with its robust losses and weights);
  - scans, Sobol / Morris (`pktcore::scan`, `pktcore::gsa`) and bands;
  - adjoint gradients.
- **To verify against sbmlsim:** the scale of its Fisher matrix (the backend's is on x's scales); the cost
  constants above on a PhosKinTime problem.
- **Objective.** A `likelihood` fit uses the problem without its priors (as sbmlsim's likelihood reads no priors), and
  so does a Laplace posterior with the `likelihood` objective (the data's curvature, as sbmlsim's).

## Start states: `y0_mode` (integration plan, step 4)

`Model.simulate`, `Model.simulate_batch` (rows of `y0s`) and `Model.initial_state` take a given `y0` in one of two
meanings. `y0_mode="state"` (default, unchanged): `y0` is the state at `t0` and replaces the states' initial
assignments. `y0_mode="initial"`: what PhosKinTime's `SbmlModel.start` does
(`phoskintime/networkmodel/sim/simulate_sbml.py:206-233` on `core-replacement`):

1. `y0` replaces the states' initial values. A state with its own initial assignment (PhosKinTime: the per-layer
   rest species, `:217-219`, and delay-chain stages, which are rate-rule parameters) does not take its entry.
2. Every initial assignment is evaluated at the call's constants, in dependency order together with the assignment
   rules (libroadrunner's `resetAll`, `:222`): `P0_`/`R0_`/`x0_` parameters and derived groups read the overridden
   species, or an assigned species' assigned value; rest species and chain stages take their assignments' values.
3. The run starts from that: assigned states at their assignment's value, every other state at `y0` (`:223-232`).

So `initial_state(t0, constants=c, y0=sys.data_y0())` is PhosKinTime's `initial_state` (`:235-240`, used by
`model/network.py:771`), and `simulate(..., y0=y0, y0_mode="initial")` its `simulate` (`:249-264`).

Differences and limits:

- **PhosKinTime's order keeps `y0` (measured, libroadrunner 2.12).** `start` writes the initial amounts
  (`:216-219`) and then, for derived groups, per-layer states or delay chains, `init(<parameter>)` (`:220-221`)
  through `rr.model[...]` (`set_parameters`, `:193-204`). That write keeps the amounts; only the RoadRunner-level
  `rr["init(<parameter>)"]` discards amounts set before it. So `resetAll` evaluates the assignments from `y0`, as the
  core does, in either order (`python/tests/test_y0_initial.py`; PhosKinTime's own regression test on
  `core-replacement`, `4d8efcaa`). An earlier note here, measured with `rr[...]`, said the opposite; it was wrong.

- `y0` has one entry per core state, in `state_ids` order. PhosKinTime's `state_map` has the species only: for a
  delay chain the adapter appends the stage ids to `state_order` and passes any finite value for them.
- Assignments are evaluated at `t0` (libroadrunner: at time 0, before `setTime(t0)`); PhosKinTime's read no time.
- A constant given in `constants` that an initial assignment sets is overwritten by the assignment.
- `keep_state=True` (`:206`, inside PhosKinTime's steady-state solve) has no counterpart here (plan step 5).
- A model's steady-state start is not run, and a pre-equilibration is refused, as with `state`. Sensitivities
  (`sensitivities`, `design_rows`) and `run_scenarios` / `scan` take `y0` as `state` only.

The package exports `CoreError`, `InputError`, `InvalidError`, `SolveFailedError` and `UnsupportedError`
(`from phoskintime_core import CoreError`).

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
against this repository at `dc8e6ee`.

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
| Reaction rates as outputs (`time_resolved.py`, posterior ensembles) | **Available** (`34aa561`): every reaction id is a selection (its kinetic law, after the run); no sensitivities of rates yet. |
| Initial state under per_layer (initial assignments at θ) | **Available**: `initial_state(consts, t0)` and `rest_state_at` (`6742281`). From given data amounts: `y0_mode="initial"` ("Start states"). |
| Newton polish with conservation laws | **Available** in another form: `steady.rs` does pseudo-transient continuation and switches to Newton with the exact block Jacobian. Conserved totals are kept exactly. |
| State Jacobian and stability check | **Available**: `rhs`, `values_at`, `state_jacobian(consts, t0, t, y)` (`6742281`); conservation-reduced eigenvalues inside the steady start. |
| Several conditions, each with its own rest state | **Available** (problem `conditions`, a measurement's `condition` / `preequilibration`; `SimOptions.preequilibration`; PEtab condition table and `preequilibrationConditionId`). Limits, each refused by name: numeric condition values only (no parameter names), no species or compartment columns, no condition on a constant an initial assignment sets, no pre-equilibration on a constant an initial assignment to a constant reads (gradients through a pre-equilibrated start: adjoint and forward, implicit function theorem). The rest state must be stable (every Jacobian eigenvalue negative, no negative state; PhosKinTime's rule), stricter than sbmlsim's v2 rule (|dx/dt| ≤ 1e-8 + 1e-6|x|): a state that is quiet only because its input is zero is refused. PhosKinTime's steady export shape loads: its `ev_rna_reference` trigger `and(geq(time, t_rna), lt(preeq_flag, 0.5))` is an event time gated by conditions of constants (checked on an invented model of that shape; not yet on a real export). |
| Adjoints with events | **Missing** (issue #9). Forward sensitivities cover time events. |
| `ref_*` rate rule under steady_state_all (`petab.py:495-499`) | To verify against a real `steady_state_all` problem (G2/G3 on such a data set). |
| Correlated `fixed_tau` prior (`petab.py:717-722`) | **Available** as the exported PEtab problem defines it (`c5271b3`): `prior_correlation` pairs, the multivariate normal of the members' scores (sbmlsim's `prior_correlation`). Limit: PhosKinTime's own `fixed_tau` term (`fit/priors.py` `_pooled`) fits mu and adds `Σ log Z_k(mu)`, the truncation of each member's prior to its bounds; the export integrates mu out without the truncation (`fixed_tau_marginals`, `petab_correlation`). The two agree where the bounds are far from the members' priors (a reviewer's probe: 2e-16 with bounds 1e-12..1e12) and differ otherwise (5 % on an invented pool with bounds 0.05..20), so a G2 comparison of a `fixed_tau` run against `objective_at_theta_hat` holds only far from the bounds and at the conditional optimum of mu. |
| losses other than the default | **Available** in the core's fit (`loss=`, `loss_scale=`, `ptrf`; SciPy's `soft_l1`, `huber`, `cauchy`, `arctan`), applied to the measurement residuals. sbmlsim 0.84.0 applies its loss to its weighted least squares only: under its likelihood and posterior objectives (PhosKinTime's) its fit and cost ignore `fit_loss`. |
| differential_evolution | **Available** in the compiled module's fit: `fit(starts, optimizer="de", de_seed=)` (`Optimizer::De`; sbmlsim-core's settings, start `k` is run `k`, x0 unused; `ACCEPTANCE.md`, `gates/results/de_gate.json`). In `backend`: `CoreProblem.fit(algorithm=DIFFERENTIAL_EVOLUTION, size=, seed=, indices=)`; `runs.store_run` writes its runs as sbmlsim's DE runs (`jacobian` is `sensitivities`, the polish's). |
| fit_timeout | **Available**: `fit(..., max_seconds=)` / `fit_start`, seconds per start (`FitOptions::max_seconds`). A start out of time has the status `max_time` (sbmlsim's `MaxTime`: not converged); 0 stops after the start's evaluation. |
| fit_residual | **Available** in `backend` under `likelihood` / `posterior`, PhosKinTime's objectives: `normalized` gives the `absolute` numbers (sbmlsim divides only its weighted least squares by the data mean; it refuses data of mean 0), `..._to_baseline` raise sbmlsim's `ValueError`. sbmlsim's weighted least squares is not in the core. |
| Run files and resume | **Available**: `phoskintime_core.runs` (`write_run` writes sbmlsim's bytes; `store_run` for a start of `CoreProblem.fit`; `run_indices` / `missing_runs` by the file's index). sbmlsim's `from_directory(...).df_fits` numbers runs by position, not by file index, so PhosKinTime's `done_before` (`fit_sbmlsim.py`, `fit_scipy.py`) picks the wrong runs when an earlier file is missing. |
| Fisher information (p × p, ln θ) | **Available**: `pkt_fit::laplace` (`5e4a46d`): Fisher JᵀJ and the precision with the exact prior Hessian. |
| Laplace posterior | **Available**: `pkt_fit::laplace` (covariance, sd, undetermined and negative-curvature directions, rank). Not yet: the posterior.json writer (quantiles, contraction). |
| Legacy profile_likelihood walk | **Available**: `pkt_fit::profile` (`f9d65a5`), PhosKinTime's restart walk with held-parameter refits (`fit_start_held`). |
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
  The read side of the subset exists (2026-12-27, crate `pkt-sbml`): SBML Level 3 core and PEtab v1 into the core's
  JSON, the same bytes as the Python exporter on all 785 local PhosKinTime exports it reads (`tools/check_import_parity.py`;
  the other 251 are PEtab v2, which both refuse). `pktcore-fit import <dir> <problem.json>`, or `pktcore-fit fit <dir>`
  directly: 0.03 s for the tf export against 0.62 s through libsbml. Writing SBML back (the edits above) and the
  full spec's validation are not done; the Python exporter stays the path for documents outside the subset.

| Area | Today | What the core needs | Size |
|---|---|---|---|
| MCMC (`uncertainty/posterior_zeus.py`) | zeus; the log density from roadrunner | Batched log density through the bindings (zeus vectorize); objective parity (log-fc Gaussian, noise, box); multivariate-normal priors; several conditions | cheap / moderate / cheap / moderate. A Rust sampler is moderate. |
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
- **Explorer simulation.** `Simulator(n_workers=CPUs-2)` at 1e-10/1e-12, called by `run_scenarios`, `run_gp_bands` and serial draws. The core can take this over through the bindings: model reuse, chosen outputs, explicit grids, chunked calls for progress and cancel, and draws as batched lanes. Cheap with Route A.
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
  when some parameters are fixed. The objective (`fit/objective_np.py`) divides by `n`, so the `prior_groups`
  golden's `term` (from `Prior.term`) is 0.185 off what the fit minimises (gate G2 goldens compares against the
  objective's prior term, owner amendment 2026-12-25). Make the two agree, or document the difference.

## Upstream observations (gate G2 goldens, 2026-12-25; v0.7.4 rerun on the goldens' inputs)

- Stale goldens: 3 predictions in `tests/golden/v0_7_1/{sequential,saturation}/observables.json` differ by
  1.06-1.09e-6 from v0.7.4 itself at rtol = atol = 1e-12 (they reproduce at the default 1e-8). Regenerating them at
  tighter tolerances would make them a 1e-6 reference.
- The rhs Jacobian of the sequential golden (`v0_7_1` and `pre_v29` `rhs.json`): one entry differs by 5.9e-6 from
  a central difference of the rates, while v0.7.4's own Jacobian code reproduces the stored value. Worth checking
  that entry's accuracy (a numerical Jacobian at that point would explain it; not investigated here).
- `tests/golden/prior_groups`: 85 of 308 residual SHA-256 values are not reproduced bit for bit in the reference
  environment (the θ bytes are the golden's); the numeric prior values are. Not investigated.
- A `parameterScaleNormal` prior on a log-scale parameter is PhosKinTime's density on ln θ (no Jacobian); sbmlsim
  reads it as log-normal in the linear value, whose cost has an extra `Σ ln θ`. Since 2026-12-28 the core follows
  petab 0.11 (ACCEPTANCE.md "Priors, one method": the density of the linear value, as sbmlsim), and truncates normal
  priors at the bounds (`ln Z`), which PhosKinTime's objective does not. The `log_parameters` export (priors normal
  on ℓ = ln θ, `lin`) has only the `ln Z` difference, a constant of the objective.

## Morris and Sobol: statistical parity (owner 2026-12-30; rules fixed before measuring)

The core's designs and bootstrap use their own random streams, so a seed does not reproduce SALib's or sbmlsim's
points. PhosKinTime's test `tests/test_core_gsa.py` holds these rules (solver tolerances rtol 1e-10, atol 1e-12 where
the call takes them):

1. **Same sample matrix.** Both engines simulate one sample matrix, drawn with a fixed seed. A response agrees when
   `|y_core - y_ref| <= 1e-6 * max|y_ref|` over every sample. For every response that agrees, the indices agree within
   1e-6: Morris `mu`, `mu_star`, `sigma` relative to the response's largest `mu_star`; Sobol `S1`, `ST` absolute (their
   scale is 1). Bootstrap intervals come from different random streams and are not compared point by point.
2. **Independent samples.** Each engine draws its own design with the fixed seed. For every parameter and response the
   intervals `[v - conf, v + conf]` of the two engines overlap: Morris `mu_star`, Sobol `S1` and `ST` (`mu` and `sigma`
   have no interval). The rule takes rule 1's resolution (owner decision 2026-12-30, taken after the first
   measurement): intervals are compared for the indices above 1e-6 of the response's largest index; an index below that
   on both engines is an agreeing zero.

Measured (wheel of `385a2b5`): rule 1 holds (outputs within 1.8e-9, Morris within 5.0e-9 of the largest `mu_star`,
Sobol within 2.1e-9) and rule 2 holds. Without its resolution rule 2 failed only where a parameter does not move a
response: both engines give indices of the solver's noise (`mu_star` <= 6e-10 beside 0.42, `ST` <= 3e-17 beside 1)
whose intervals need not overlap.
