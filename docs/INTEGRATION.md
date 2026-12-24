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
  - The sbmlsim and SciPy engines take the Jacobian from sbmlsim-core `optimizer_jacobian`. Whether that is finite differences or sensitivities is **not verified**.

## Needs: phoskintime-core as PhosKinTime's default backend (owner direction 2026-12-24)

- PyO3 + maturin bindings, with a surface that matches the sbmlsim / sbmlsim-core calls PhosKinTime makes. sbmlsim stays available as the fallback.
- The call-site map (module:function, arguments, return shapes, any backend switch) is pending from the PhosKinTime session.
