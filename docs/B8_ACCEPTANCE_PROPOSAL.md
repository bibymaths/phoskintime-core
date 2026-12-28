# B8 global sensitivity: proposed acceptance checks (for ACCEPTANCE.md)

Status: **proposal**, written 2026-12-28 before any B8 code and before any B8 measurement. Only the coordinator moves
it into `ACCEPTANCE.md`, after the owner approves the tolerances; until then nothing here is a gate. No tolerance of
G1-G5 is changed. Spec: `docs/PHOSKINTIME_REPLACEMENT.md` "#### B8.". API under test: `phoskintime_core.gsa`, with
`Model.scan` (B3) as the evaluation.

## What PhosKinTime does today (v0.7.4, read only)

- `uncertainty/sensitivity.py`: Morris only. `SALib.sample.morris.sample(N, num_levels, local_optimization=True,
  seed)`, one simulation per point, `_compute_scalar_metric` of the pooled fold changes, `SALib.analyze.morris`
  (95 %). `local_optimization=True` has **no effect** there: SALib optimises only when `optimal_trajectories` is
  given, and PhosKinTime does not give it.
- `sim/sensitivity.py`: sbmlsim designs (`morris`, `sobol`, `fast`, `lhs`, `random`, `local`, `population`) and
  indices (`morris`, `sobol`, `fast`, `local`); the estimators are SALib's. `analysis/temporal_sensitivity.py`:
  sbmlsim Sobol, per time point.

Reference: SALib (and, for `local`, sbmlsim) of `.ref-env-074`. SALib is a test reference only, not a dependency.

## Noise and random streams

The core's random streams are not numpy's or sbmlsim's, so nothing drawn from a seed is compared across the two.
Every comparison is on the same numbers: the gate passes designs, outputs, FAST phases and bootstrap resample indices
(made with numpy, in the reference's own order of draws) into the core. So no Monte-Carlo error enters a comparison.
Seeded bootstrap intervals of the core are not compared with seeded SALib intervals.

## Checks

- **E1 reproducibility**: every design (`morris_sample` with and without selection, `saltelli`, `fast`, `lhs`,
  `random`) at a fixed seed gives the same bits twice and in a second process; every estimator at a fixed seed
  likewise.
- **E2 lanes and threads**: the design evaluated by `Model.scan` (per-lane step control) for lanes 1/2/4/8 × threads
  1/2/4/8 gives the same bits in outputs, metric and indices.
- **N1 estimators** (identical design, outputs and resamples; outputs: the core's): Morris `mu`, `mu_star`, `sigma`,
  `mu_star_conf`; Sobol `S1`, `ST`, `S2` and their intervals; FAST `S1`, `ST` and intervals, against SALib, element
  by element: `|core - ref| <= 1e-6 max|ref| + 1e-12` (max over the parameters of that element). NaN at the same
  places. `local` `raw` / `normalized` against sbmlsim's formulas (`(y+ - y-) / (2 delta p)`,
  `(y+ - y-) / (2 delta y_ref)`, recomputed by the gate): the same rule. An element with a failed point, or whose
  values vary by less than 1e-6 relative over the design (indices of solver noise), is counted, not compared.
- **N2 designs** (where no random stream is involved, or it is passed in): unscrambled `saltelli` bit for bit equal to
  `SALib.sample.sobol.sample(scramble=False)`; `fast` with SALib's phases within 1e-12 absolute; `morris_select` on a
  candidate set the same trajectories as SALib's local optimisation, or (ties on the grid) a set whose summed distance
  is within 1e-6 relative of it. Morris trajectories of the core: every step moves exactly one parameter (or group) by
  Δ on the grid.
- **N3 scan outputs** on the design's points against sbmlsim `Scan` on the same points at PhosKinTime's
  `sim.run.TOLERANCES`: per sample and selection `max_t |core - ref| <= 1e-6 max_t |ref| + 1e-12`; failure on one side
  only is a fail.
- **N4 metric**: `gsa.scalar_metric` equals `_compute_scalar_metric` (all seven metrics, with and without fold change,
  non-finite values dropped): 1e-12 relative.
- **N5 indices end to end**: the same estimator on the metric of the core's and of the reference's outputs. Morris:
  `|Δ mu_star| <= 2 max_s |Δ y_s| / Δ + 1e-12` (the propagated output difference; `Δ y_s` measured). Sobol and FAST:
  `|Δ S1|, |Δ ST| <= 1e-4` absolute. An element whose reference metric varies by less than 1e-6 relative over the
  design is not compared and is counted (indices of solver noise).

## Cases

The G1 default-start jobs (`runs/g1_12_def/<mechanism>/job.json`), read in place. Parameters: the constants whose
value differs between a job's 101 sets (the first 8 in model order, fixed now for run time and stated in the result);
box: each column's [min, max] over those sets, log-uniform when min > 0, else uniform. Outputs: the job's state
selections on its times. Morris: 10 trajectories, 4 levels. Sobol: base sample 64, second order. FAST: 65 points per
parameter, M = 4. Seed 20261228; 100 resamples; level 0.95. A mechanism with no varying constant is `not run`.

Script `gates/b8_gsa.py`, result `gates/results/b8_gsa.json` (ids, counts, worst fractions of a bound; no paths,
parameter names or values). Command: `.ref-env-074/bin/python -I gates/b8_gsa.py --g1 runs/g1_12_def`.

## Not in this proposal

- Speed: no timing claim.
- Sobol-sequence scrambling, LHS, random draws: distributional properties are unit tests, not gate checks.
- Statistical accuracy of the indices (analytic Ishigami / linear functions): unit tests.
