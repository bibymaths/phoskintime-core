# B3 batched simulation: proposed acceptance checks (for ACCEPTANCE.md, section R)

Status: **proposal**, written 2026-12-28 before any B3 code and before any B3 measurement. Only the coordinator moves
it into `ACCEPTANCE.md`; until then nothing here is a gate. No tolerance of G1-G5 is changed; every check reuses one.
Spec: `docs/PHOSKINTIME_REPLACEMENT.md` "#### B3.". API under test: `Model.scan(...)` and
`phoskintime_core.run_scenarios(...)` (bindings `crates/pkt-py/src/scan.rs`, Rust `Compiled::scan_with` in
`crates/pkt-sim/src/scan.rs`).

Cases (read in place, never committed): G1's default-start jobs (`runs/g1_12_def/<mechanism>/job.json`, 25
mechanisms × 101 sets; a set = the case's constants; times and selections as in the job) and the invented fixtures of
the tests. Script `gates/b3_scan.py`, result `gates/results/b3_scan.json` (ids, counts, worst fractions of a bound;
no paths, parameter names or values). Command:
`.ref-env-074/bin/python -I gates/b3_scan.py --g1 runs/g1_12_def` (parts `e`, `g5`, `n`, `cancel`; `--parts`
selects).

## E — per sample equals its run alone (B1's rule, carried to the scan)

- `e`: with `step_control="per_lane"` (the default) every sample of `model.scan` equals `Model.simulate` of that
  sample alone (its constants on top of `constants`, the common `changes` merged with its own `sample_changes`)
  bit for bit, values and failure text, for `lanes` 1, 2, 4, 8, `threads` 1, 2, 4, 8, with and without
  `sample_changes`, on every G1 default-start job and every invented fixture. A failed sample is NaN with its own
  error; the others are unaffected (bitwise). This is "G1 tolerance per sample against the single run" with the
  tolerance 0; the G1 rule is the bound only for `step_control="shared"` (below).
- `run_scenarios`: every job's values equal `Model.simulate` of that job alone bit for bit, for `threads` 1, 2, 4, 8,
  jobs of different models, times, selections and changes in one call; a failing job gives its error, the others are
  unaffected.
- Reductions, pooled values and quantiles with `keep_trajectories=False` are bit for bit those with the trajectories
  kept (memory: only reductions and, for quantiles, the selections' trajectories inside the call).
- Existing goldens unchanged: `golden_bits`, `lane_independence`, B1's `simulate_batch` per-lane check, the
  `Compiled::scan` tests (`crates/pkt-sim/tests/scan.rs`).

## G5 — batch composition through the scan

- `g5`: G5's batch-composition protocol (ACCEPTANCE.md 2026-12-25) applied to `model.scan` on the G1 default-start
  jobs: reference each set alone (1 lane); compositions 4 lanes in G1's order, 4 lanes reversed, and 2 and 8 lanes in
  one shuffled order (seed 20261225; the binding has widths 1, 2, 4, 8, so 16 and 32 are not run here and stay
  covered by `gates/g5_robustness.py` on `pktcore-run`).
  - `per_lane`: pass = every set and selection bitwise equal to the set alone (stricter than G5's rule).
  - `shared`: recorded, not judged beyond G5's own rule: per set and selection
    `max_t |batched - alone| <= 1e-6 * max_t |alone| + 1e-10` (G1's rule); the count of sets over it and the worst
    fraction are written. This records that a shared-control result depends on its batch, within or outside the
    tolerance, as the spec asks.

## N — scan with timed changes and draws against sbmlsim `Scan`

- `n`: per G1 mechanism, the job's 101 sets as draws (the constants whose value differs between the sets are the
  draw columns; the others keep the model's values), on the export's SBML (`draws/start/model.xml`) in sbmlsim
  (`.ref-env-074`, the sbmlsim PhosKinTime uses) and the export's core model in the core; both sides at
  PhosKinTime's `sim.run.TOLERANCES` (rtol 1e-10, atol 1e-12; the core with its default method), output on the job's
  times, the job's selections that are states (the sbmlsim result's variables).
  - (a) common timed changes, the draws as a `Dimension(values=...)` (PhosKinTime's `run_gp_bands` pattern): at the
    output time nearest one third of the span the first constant of the mechanism that is a plain number (not set
    by an initial or assignment rule, not `cell`/compartment) takes 2× its model value.
  - (b) per-sample timed changes as a `Dimension(simulations=...)` (the `run_scenarios` pattern): (a)'s change, and at
    the output time nearest two thirds of the span the same constant takes 0.5× that sample's value of it
    (`sample_changes` on the core side).
  - Pass per sample and selection: G1's rule `max_t |core - ref| <= 1e-6 * max_t |ref| + 1e-12` (`atol_floor` the
    larger of the two runs' atol: both 1e-12). A sample that fails on one side only is a fail; failing on both is
    not compared and is counted. A mechanism without such a constant is `not run` for (a) and (b) with the reason.

## Cancel and progress

- `cancel`: `cancel()` returning true before batch k (k = 0, 1, middle, last) raises `phoskintime_core.Cancelled`
  and the call returns nothing (no dict, no partial values marked complete), for `threads` 1 and 4; the same for
  `run_scenarios`. `progress(done, total)` is called once per batch, `done` strictly increasing, the last call
  `done == total`; a scan with callbacks gives the same bits as without. An exception raised by either callable is
  raised by the call. Measured on the invented fixtures and one G1 job.

## Not in this proposal

- Speed: no timing claim; the scan is timed only if the owner asks (then G4/B1's protocol, as measured).
- Fold change to t0 and float32 output stay in PhosKinTime (spec). Structural perturbations stay `apply_structure`
  (each edited model compiled with `Model.from_sbml`).
