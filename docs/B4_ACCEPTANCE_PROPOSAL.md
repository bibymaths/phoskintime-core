# B4 acceptance proposal (trajectory sensitivities, bands, design rows)

Proposed checks for `ACCEPTANCE.md` (only the coordinator edits it), written before any B4 measurement (rule 5).
Spec: `docs/PHOSKINTIME_REPLACEMENT.md` "#### B4.". Tolerances are those already fixed in `ACCEPTANCE.md` (G2's
Jacobian rule; the owner's 1e-6 for core-vs-reference values, 2026-12-24); nothing new is loosened.

## Cases (fixed now)

- **Models:** the 25 G1 mechanisms at their `start` set (`<g1>/<mechanism>/job.json`, case `start`; the exports are read in
  place, nothing copied), plus the invented fixtures of `python/tests`.
- **Parameters:** per mechanism, every constant whose value differs between the job's 101 cases (the estimated ones),
  in id order. `methylation_chain` (1060 states): the first 8 of them in id order (one FD solve takes seconds there;
  all 64 would take hours). All parameters are positive, so log-parameter columns are defined.
- **Times and selections:** the job's own (`times`, `selections`; no G1 selection is a reaction rate).
- **Timed changes:** each mechanism once without changes and once with one change at the job's 8th output time
  (index 7, an output time, so the outputs at the change show the new values): the first parameter set to 2x its value
  and the second to 0.5x (both differentiated: after the change their own direction is held at the new value, i.e. its
  tangent is zero).
- **Design rows:** per mechanism, rows `(s, t)` for the job's first 5 selections that are states and every output time
  t > 0; fold change to t = 0 of the same output, natural log of the value (floor 1e-12), log parameters (d/d ln θ);
  with and without the timed change above.

## Checks

1. **N, trajectory columns** (`model.sensitivities`, core at rtol = atol = 1e-10, the Model's default method):
   G2's Jacobian rule per parameter column (the column is every (time, selection) entry, flattened):
   `||J_core[:, j] - J_fd[:, j]||_2 <= 1e-5 * max(||J_fd[:, j]||_2, 1e-12)`. `J_fd`: converged central differences of
   `Model.simulate` (the core's forward run, independent of the tangent code) with the same changes, solves at
   rtol 1e-13 / atol 1e-16 (ACCEPTANCE 2026-12-23), step `h0 = 1e-3 * max(|θ_j|, 1e-3)` halved until two successive
   columns agree to 1e-7 relative (2-norm), at most 20 halvings, with the owner's FD-noise rule (smallest successive
   change <= 1e-6 accepted); a column that does not converge counts as a fail. Counted per mechanism x {no change,
   change}: columns, pass, fail, not converged.
2. **N, design-row columns** (`model.design_rows`, log parameters, fold change, log values): the same rule, the FD in
   ln θ (`h0 = 1e-3 * max(|ln θ_j|, 1e-3)`) of the row values computed from `Model.simulate` at rtol 1e-13 / atol 1e-16.
3. **E, values:** the `values` of `sensitivities` equal `Model.simulate` (same constants, changes, options) bit for bit;
   `design_rows` values equal the fold change / log computed in NumPy from `Model.simulate` within 1e-12 relative
   (one division and one log in a different order). Every case.
4. **E, unchanged bits:** without timed changes the derivative path is the existing one: `cargo test --workspace
   --release` (golden bits, `jacobian_lanes` and the problem Jacobian tests) passes unchanged; `Problem.jacobian` bits
   unchanged (`python/tests`).
5. **N, bands vs `sim/bands.py`** (PhosKinTime v0.7.4 in `.ref-env-074`, read-only): on the same inputs,
   `phoskintime_core.percentile_band` vs `bands.percentile_band` (curves: the core's `Model.simulate_batch` of the
   job's 101 draw sets, each selection) and `phoskintime_core.delta_band` vs `bands.delta_band` (y and jac from
   `model.sensitivities(log_parameters=True)`, covariance `bands.covariance` of ln θ over the 101 draws, shrink 0.1),
   levels 0.68, 0.9, 0.95, log_state True and False: every value within 1e-6 relative (`|core - ref| <= 1e-6 *
   max(|ref|, 1e-300)`), NaN at the same places.
6. **N, design scores vs the current central differences, within their own error:** per mechanism (no change), S from
   `model.design_rows` (check 2's rows) and S_h, S_{h/2} from PhosKinTime's current method: central differences in
   ln θ with step h = 1e-4 (`JACOBIAN_STEP`) and h/2 on libroadrunner at rtol 1e-12 / atol 1e-14
   (`JACOBIAN_TOLERANCES`) of the same rows on the export's SBML. Scores from PhosKinTime's own
   `uncertainty.sensitivity_matrix.fisher_summary` (rank_tol 1e-6): `log_det_F`, `rank`, every `sd_ln`, every
   singular value. Pass: `rank` equal, and each real score within its own error,
   `|score(S_core) - score(S_h)| <= max(2 |score(S_h) - score(S_{h/2})|, 1e-6 |score(S_h)|)`.
7. **E, `problem.laplace_draws`:** the same seed gives the same bits on every call and thread count; with
   `bounded=True` every draw inside the bounds; `tried >= n`; undetermined parameters reported as the Rust
   `laplace_draws`. Invented problems (`python/tests`).

## Commands and result

`.ref-env-074/bin/python -I gates/b4_sens.py --g1 runs/g1_12_def` (parts `n`, `design`, `values`, `bands`, `scores`)
writes `gates/results/b4_sens.json`: ids, counts and worst fractions only (no paths, parameter names or values).
Unit tests: `cargo test --workspace --release`; `.ref-env-074/bin/python -m pytest python/tests -q`.

Not delivered in B4: sensitivities of reaction rates (refused by name, as before); BDF and the other multistep
methods with timed changes are refused by name if not covered (stated in the result file).
