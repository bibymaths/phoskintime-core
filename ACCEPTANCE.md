# ACCEPTANCE — tolerances (fixed before any measurement)

Written 2026-12-23, before any gate was measured. These values close the "Open decisions" of PhosKinTime #110 as
decided by the owner. They are **never changed after a result has been seen**. A gate result is `pass`, `fail` or
`not run`, always with the command and the result file (`GATES.md`).

Reference stack: PhosKinTime v0.7.3 (`decf22d0e6ce5b899dcef7aa241d60da65dfbc07`) from git, sbmlsim 0.84.0,
sbmlsim-core 0.99.0, libroadrunner 2.12.0 (`.ref-env`). libroadrunner is the reference for trajectories, sbmlsim for fits.

## G1 — trajectories

- Reference run: libroadrunner, CVODE, rtol = atol = 1e-12, on the SBML written from the same plan as the core model
  (owner amendment 2026-12-24; before it rtol = atol = 1e-10).
- Pass per trajectory (one state or observable over the output times of one experiment):
  `max_t |core(t) - ref(t)| <= 1e-6 * max_t |ref(t)| + atol_floor`, `atol_floor` the larger of the two runs' absolute
  tolerances (reference 1e-12, core default 1e-10: 1e-10 here). An identically 0 reference trajectory is the case
  `max_t |ref| = 0`. (Owner amendments 2026-12-24; before them: 1e-6 of the largest value, and `<= 1e-12` for an
  identically 0 reference; then `atol_floor` = the reference's atol.)
- A case passes if every trajectory passes; a family passes if every case passes.
- The core runs at its default tolerance for this gate; the tolerance used is written in the result file.
- Random θ: 100 draws, uniform inside the bounds in the parameter's own scale (log-uniform where the bounds are
  log-scaled in PhosKinTime's layout), seed 20261223.
- A mechanism the format cannot express passes only as a **refusal by name** (the feature is named in the error).

## G2 — objective and derivatives

- Objective, prior and each likelihood term: `|core - ref| <= 1e-6 * max(|ref|, 1e-300)` (1e-8 until the owner decision of
  2026-12-24 below) at the same θ, both engines at
  rtol 1e-10 (and atol 1e-10).
- Jacobian: each column `j` within `||J_core[:, j] - J_fd[:, j]||_2 <= 1e-5 * max(||J_fd[:, j]||_2, 1e-12)`,
  where `J_fd` is a converged central difference: step `h` halved from `h0 = 1e-3 * max(|θ_j|, 1e-3)` until two
  successive columns agree to 1e-7 relative (2-norm), at most 20 halvings; a column that does not converge is
  reported as such and counts as a fail of the check, not a pass.
- State, parameter and observable order: exactly equal (names and positions) to PhosKinTime's.
- Goldens: PhosKinTime's goldens reproduced at the G2 tolerance. Reference (owner amendment 2026-12-25, below):
  PhosKinTime v0.7.4 itself, run on each golden's inputs; the stored golden files are a diagnostic.

## G3 — fits

- Multistart, same starts (same seeds), same bounds, same objective, both engines run to convergence.
- Best objective: `best_core <= best_ref * (1 + 1e-6)` (no worse than the reference by more than 1e-6 relative).
- Convergence rate (share of starts that report convergence and reach within 1e-6 relative of their own best):
  core's rate `>=` reference's rate.
- Fitted parameters: compared where identifiable (profile-likelihood or Laplace identifiable in the reference);
  reported for the rest, not gated.
- Data sets: shape B (synthetic), `tgfb_net_small`, `tgfb_net_measured`. TNBC only if provided.
- Profiles, Laplace, MCMC: agree with the current stack within their own error (profile: the reference's profile
  step; Laplace: covariance entries within 1e-4 relative of the reference at the same θ̂; MCMC: posterior means within
  2 Monte-Carlo standard errors).
- t = 0 in the TGF-β data is typed in (fold change 1), not measured (#112): it is never claimed as a measurement.

## G4 — speed and memory

- Baseline: `bench/baseline_scipy.py` (SciPy `least_squares`, TRF, PhosKinTime's own residuals and Jacobian, grouped
  Jacobian of #110 E3) — not today's default engine.
- Pass: time to the same converged objective (within 1e-6 relative of the baseline's) at least **2×** shorter.
- Peak memory (max RSS) no higher than the baseline's.
- At least 5 runs per side; median and range reported; CPU model, core count, load and versions recorded.
- Protocol, fixed 2026-12-26 before the first G4 measurement (**owner decision**: the problem is the `tf` run):
  - Problem: the finished PhosKinTime v0.7.4 run of `tgfb_net_small_tf` (8 kinases, 5 TFs, 10 proteins; 59 of 79
    parameters estimated; 175 measurements). G4 is run only once G2 objective and G3 pass on it.
  - Starts: the run's 20 multistart starts, from the reference's own x0 (as G3).
  - Baseline: `bench/baseline_scipy.py --run-dir <run>` (SciPy TRF, the grouped forward-difference Jacobian, the
    run's tolerances and evaluation budget). Core: `pktcore fit` with the fit defaults (KenCarp5 + ptrf) at the
    run's tolerances, on the problem imported from the run's PEtab export.
  - One thread per side: each process pinned to one CPU (`taskset`), the engine on one thread, BLAS on one thread.
  - Timed: wall time from the run folder to the 20 fitted starts, per process: the baseline's whole process (the
    run's problem rebuilt without the reproduction check, sbmlsim loaded and initialised, 20 fits); the core's PEtab
    import plus its fit. Per-start fit times are reported beside it. Scoring is not timed.
  - Same converged objective: each side's best of the 20 starts scored by PhosKinTime's objective at
    rtol = atol = 1e-10 (G3's scoring) — every start of every round is scored, a side's best is its lowest; pass needs
    `best_core <= best_baseline * (1 + 1e-6)` in every round, the ratio of the median times `>= 2` and the median
    peak RSS (whole process, `/usr/bin/time %M`) no higher. The core side is two processes (import, fit): its time is
    their sum, its peak RSS the larger of their two peaks.
  - Rounds interleaved (baseline, core, baseline, ...); load at the start and end of every round, the commit and
    the binary's sha256 recorded.

## G5 — robustness

- Builds (f64x4 native, scalar native, f64x2 wasm, scalar wasm): each passes G1; any two agree within the G1 tolerance.
- Batch composition: a set's result stays within the G1 tolerance whichever sets share its batch.
- A failed lane does not change the other lanes' results (bitwise for the native builds).
- Thread count and seed: identical results (bitwise) for 1, 2, 4, 8 threads; same seed → same result.
- A failed solve is reported and never scored.

## Protocol details added after measuring (no tolerance changed)

Each entry: what the text above left open, when it was fixed, and the measurement that showed the gap. The
earlier measurement stays on record.

- 2026-12-23, G2 Jacobian: the text fixes the Jacobian bound and the step-halving rule but not the tolerance of
  the solves inside the central differences. Fixed as **rtol 1e-13, atol 1e-16** (the reference side, tighter
  than the engines' 1e-10). Gap shown by: k1s10 at θ_start with FD solves at rtol 1e-12 / atol 1e-14 left 2 of
  61 columns unconverged after 20 halvings (solver noise dominates at small h; counted as fails). At 1e-13 /
  1e-16 the same 2 columns converge after one halving, with errors 4.4e-8 and 7.2e-8 against the bound of 1e-5.
  `pktcore-fit jaccheck --fd-rtol --fd-atol` takes the values; the default stays 1e-12 / 1e-14.
- 2026-12-23, G2 Jacobian, **owner decision**: FD noise at the level measured on k1s10 is allowed. Rule: when the
  successive FD columns never agree to 1e-7 within the 20 halvings, `J_fd` is the column at the halving with the
  smallest successive change, provided that change is `<= 1e-6`; otherwise the column is not converged (a fail).
  The bound on the core (1e-5) is unchanged. Measured before the decision: successive changes 1.1e-7..3.1e-7 on the
  4 unconverged columns of the four k1s10 families at θ_start, core within 6e-8..3e-7 of those columns.
- 2026-12-23, G1, **owner decision**: the reference tolerance stays rtol = atol = 1e-10 for every trajectory,
  tiny or not, and for steady-state starts; the G1 tolerance stays 1e-6 of the trajectory's largest value.
- 2026-12-23, **owner decisions**: the reference for every gate is PhosKinTime **v0.7.4** (`aed9450`, released;
  `.ref-env-074` = the `.ref-env` pins with PhosKinTime v0.7.4), replacing v0.7.3 (`decf22d`); G1 and the G4 baseline
  are rerun against it. G3 data sets: `tgfb_net_small_k1s10` (one site per protein) **and** one multi-site
  subnetwork of `tgfb_net_small` (`tgfb_net_small_k1`), in place of the full `tgfb_net_small`.
- 2026-12-24, **owner decision**: the fit defaults are KenCarp5 (rtol = atol = 1e-8 as the reference's runs) and
  basin TRF, from the fit benchmark on `tgfb_net_small_k1s10` (`bench/fit_matrix.sh`, 19 adaptive RK methods with
  TRF, 4 optimizers): every passing method reached the same best (7.5e-8 below the reference's), KenCarp5 in the
  least time (75 s summed over the 20 starts, sdirk4 233 s; loaded machine). Simulation without a fit (G1) keeps
  its default (sdirk4). Explicit methods are not used for fits: their frozen-step sensitivities diverge on stiff
  stretches (measured, issue #9).
- 2026-12-24, **owner decision**: just before the release, simulation without a fit (`SimOptions`, `pktcore-run`)
  defaults to KenCarp5 as well; G1 is then rerun with that default for the release's result files.
- 2026-12-25, **owner decision** (G2 goldens; made after the first run, `gates/results/g2_goldens.json` at `5799460`:
  69 pass, 5 fail, 5 refused): the reference of every golden is PhosKinTime v0.7.4 itself, as for G1, applied to
  every golden of a kind, not only the failing values:
  - values that depend on an integration (trajectories, predictions, observables, and objective terms computed
    from them): v0.7.4's own code on the golden's inputs at rtol = atol = 1e-12;
  - values from v0.7.4's derivative code (the rhs Jacobian): v0.7.4's own code on the golden's inputs;
  - prior terms: the prior term of v0.7.4's objective (what the fit minimises), not `Prior.term`, which under mean
    aggregation divides by the number of free parameters where the objective divides by all (`fit/priors.py`
    vs `fit/objective_np.py`; recorded in `docs/INTEGRATION.md`).
  Unchanged: 1e-6 relative per value (`max(|ref|, 1e-300)`), the core at rtol = atol = 1e-10, refused is not a
  pass. Where v0.7.4 rerun reproduces a stored golden that the core misses, the fail stands. The comparison with
  the stored goldens stays in the result file, beside the verdict.
- 2026-12-25, **owner decision** (replacing the same day's first answer, basin's TRF): the fit optimizer default is
  pkt-trf (`ptrf`), because it is faster; one start's convergence missing on G3 is accepted for the default. Its G3
  (`gates/results/g3_fit_ptrf.json`, dense and structured) passes 7 of 8 and fails k1_combinatorial on the rate
  (6/20 vs 7/20); basin's TRF passes all 8. The G3 rows and their verdicts stay as measured. Every method and
  optimizer stays selectable (`--method`, `--optimizer`, `--ptrf-structure`; `FitOptions`).
- 2026-12-24, **owner decision**: every core-versus-reference agreement tolerance is **1e-6 relative**.
  - G2 objective, prior and likelihood terms change from 1e-8 to 1e-6.
  - G1 (1e-6 of each trajectory's largest value) and G3/G4 (1e-6) were already 1e-6.
  - Unchanged: the solver tolerances of both engines (rtol = atol = 1e-10 for G1/G2), the G2 Jacobian check against
    finite differences (1e-5, FD floor 1e-6), and G1's absolute bound for an identically zero reference (1e-12).
  - Measured before the decision (`gates/g2_reference_check.py`, `runs/g2diag/`): three G2 objective rows of
    `tgfb_net_small_k1_saturation` failed at 1.1e-8..2.5e-8. At 1e-12 the reference agrees with the core to about
    1e-12 relative, while at the gate's 1e-10 the reference is off by 1.1e-8. So the difference is the reference's
    own integration error.
- 2026-12-24, G1, **owner amendment** (a tolerance change, made after measuring; recorded here with what was
  known): a trajectory passes when `max_t |core - ref| <= 1e-6 max_t |ref| + atol_ref`, `atol_ref` the reference run's
  absolute tolerance (1e-10 for G1). It replaces the bound `<= 1e-12` for an identically 0 reference and the purely
  relative test for every other trajectory. The floor is chosen by principle, not from the fails:
  - it is what the reference resolves: CVODE controls the error of a component to about `atol + rtol |y|`, so near
    0 a difference below `atol_ref` cannot be confirmed against it;
  - it comes from the reference's own settings, not from these models: a model in other units, run at another
    atol, gets that atol (the long-term goal, a general SBML engine);
  - it is the SBML Test Suite's form (`|expected - actual| <= absolute + relative |expected|`);
  - additive, no threshold: a trajectory just above a "zero" threshold would still be asked 1e-16 absolute.
  Known before the decision:
  - G1 default start (v0.7.4) failed 5 of 25 mechanisms. In four of them every stored failing trajectory differs by
    at most 1e-11 absolute (combinatorial 3.2e-12, methylation_chain 1.0e-11, primed_site 8.5e-14, two_site_groups
    4.4e-12) on trajectories whose largest values are 4.8e-47 .. 5.4e-6; methylation_chain's worst relative difference
    (0.13) is on a trajectory the file did not keep (only 20 failing trajectories per draw are stored). kinase_complex
    failed on complexes of 3e-5 .. 0.019 by 6e-11 .. 2.7e-8: not near the floor, and still failing under it (8 draws,
    1.1 .. 3.7 times the bound).
  - drug_inhibitor, steady start: the inhibitor's exact rest state is 0, the reference's 8.7e-165 .. 1.1e-7 (44
    draws; 6 of them above 1e-10, which still fail under the floor).
  The same rule serves `gates/g1_conformance.py`. Earlier result files are rescored from their stored differences
  (`gates/g1_rescore.py`, exact where the list was not cut); a draw whose cut list passes is `undetermined` and its
  mechanism needs a rerun (default start: methylation_chain, 3 draws).
- 2026-12-24, G1, **owner amendment** (reference tolerance and floor; made after measuring):
  - The reference runs at rtol = atol = 1e-12 (was 1e-10). The floor `atol_floor` is the larger of the two runs'
    absolute tolerances (was the reference's): with the reference at 1e-12 and the core at its default 1e-10 the
    floor stays 1e-10, the value of the earlier amendment. Below the core's own atol its run does not resolve a
    difference, as below the reference's atol the reference does not.
  - Not a looser test: the 1e-6 relative bound and the 1e-10 floor are unchanged; the reference is more accurate.
  Known before the decision (`gates/g1_reference_check.py`, `gates/results/g1_reference_check.json`, the 32
  trajectories of kinase_complex's 8 failing default-start draws; distance to libroadrunner at rtol 1e-14 / atol
  1e-20, relative to each trajectory's largest value):
  - reference at rtol = atol = 1e-10: 1.0e-6 .. 3.8e-6 on every trajectory, so G1 at 1e-6 could not be decided
    against it; the core at its default (rtol 1e-8, atol 1e-10): 3.8e-9 .. 7.5e-7;
  - the error is atol's (the reference alone on the same 32 trajectories, `--atol-sweep`,
    `gates/results/g1_reference_atol.json`): rtol 1e-12 with atol 1e-10 is still 6.4e-6 off; rtol = atol = 1e-12:
    4.4e-8 (23 times below the bound); rtol 1e-12 / atol 1e-14: 5.1e-10.
  Every G1 result file made at the 1e-10 reference stays as recorded and is superseded by the rerun at 1e-12; it is
  not rescored (the reference values changed).
- 2026-12-24, **solver fix that affects the G2 finite-difference reference side** (not a gate tolerance):
  - The implicit RK methods now floor Newton's convergence test at 10 eps / rtol (`rk::newton_tol`, as in SciPy's
    Radau). Without it, the FD reference runs at rtol 1e-13 / atol 1e-16 failed with KenCarp5 at the reference best
    of the k1 combinatorial, sequential and saturation sets ("Newton failed at the smallest step"): corrections of
    1e-16 cannot change states near 1.
  - The floor is inactive at rtol >= 2.2e-12 (default newton_tol), so every engine-side run at 1e-10 or 1e-8 is
    bitwise unchanged.
  - The FD columns of G2 Jacobian checks made before this fix do not reproduce bitwise. Those result files stay as
    recorded, and the checks are rerun with the fix before they are cited for this code.

- 2026-12-25, **G5** (fixed before any G5 measurement; no tolerance changed: G1's tolerance as written; script
  `gates/g5_robustness.py`, result `gates/results/g5_robustness.json`). What the text leaves open:
  - Builds. f64x4 native = the default binary; scalar native = the same binary with `PKTCORE_PORTABLE=1` (portable
    kernels: no AVX2 kernel and no wide JIT code; the one-lane JIT is scalar code and stays on; pkt-trf's own AVX2
    kernels of the fit's linear algebra are not switched, they take no part in G1). "Passes G1" = G1's three scripts
    as they are (`g1_conformance.py`, `g1_random.py` at the default start and with `--policy steady_state_all`),
    each with its own verdict. "Any two agree": per case and selection `max_t |a - b| <= 1e-6 min(max_t |a|,
    max_t |b|) + 1e-10` (G1's rule with either build as the reference, the stricter scale), on every case of those
    runs (their core jobs rerun with both builds); a case that fails in one build only is a disagreement, one that
    fails in both is not compared and is not a pass. The two wasm builds are `not run` until a wasm host exists, so
    G5 is `not run` or `fail` until then, never `pass`.
  - Batch composition. Cases: G1's random-θ sets at the default start (25 mechanisms × 101 θ; a mechanism's sets
    share one model, so they can share a batch; G1's conformance scenarios cannot, pktcore-run batches only cases with
    the same times, changes and selections). Reference: each set alone (1 lane). Compositions: 4 lanes in G1's order
    (G1's own batches), 4 lanes reversed, and 2, 8, 16, 32 lanes in one shuffled order (seed 20261225): other
    companions, lane positions and widths. Pass per set and selection: `max_t |batched - alone| <= 1e-6
    max_t |alone| + 1e-10`; a set that fails in one run only fails; one failed in both is not compared, not a pass.
    Both native builds.
  - Failed lane. "Does not change the other lanes' results" = bit for bit (every selection at every output time,
    IEEE bits) the same sets' results in the same job without the failing set (pktcore-run fills the free lane with
    the batch's first set; the solver replaces a failed lane by a copy of a good one). Invented models: a finite-time
    blow-up (X' = k X^2 with k past 1 / t_end) and a NaN rate (sqrt k, k < 0). Widths 2, 4, 8, 16, 32, one failing
    set at every lane position, and two (first and last lane) at widths 4 to 32; the failing set must be reported
    (ok false, an error, no values). Both native builds.
  - Threads and seed. "Identical" = the same sha256 of the canonical output (keys sorted) without `seconds`,
    `wall_seconds` and `threads`. Commands: `pktcore fit` on `tgfb_net_small_k1s10` and `tgfb_net_small_k1` from the
    reference's 20 starts at 1, 2, 4, 8 threads and 8 again; the seeded and threaded library functions (profiles,
    the scans of a scrambled Saltelli design and of a Morris design with their bootstrap indices, Laplace draws and
    their scan; `crates/core/examples/g5_seeded.rs`) at 1, 2, 4, 8 threads with seed 1, again at 8, and at 8 with
    seed 2. Same seed: identical. Seed 2: every seeded draw (designs, resamples, Laplace draws) must differ; a
    profile need not (its best refit can come from the unjittered restart 0): reported, not gated. Both native
    builds.
  - Failed solve. On invented problems whose simulation fails at some x: `pktcore eval`, `jaccheck` and `timing` at
    a failing x, `pktcore fit` with every optimizer from a failing start and from starts whose trials can fail, and
    the library functions of `g5_seeded` from the fit's best point. Reported = an error exit naming the failure, or
    a status / count / flag in the output; never scored = no number in place of the failed cost (null, absent or
    NaN), never among the optima, every optimum's cost that of a successful evaluation at its point (bit for bit).
- 2026-12-26, G4 timer (no tolerance changed): `/usr/bin/time` was no longer present on the machine for the second
  G4 run (the first, `gates/results/g4_tf.json`, used it). `gates/g4_speed.sh` uses GNU time where it is installed,
  else `gates/rtime.py`, which writes the same two numbers: wall seconds, and the child's peak RSS as the kernel
  reports it to `wait4` (`ru_maxrss`, the source of GNU time's `%M`). Each run records its timer (`timer`).
- 2026-12-27, fit defaults (owner decision of 2026-12-26 on experiments 5 and 7; written before any measurement
  of the new defaults; no tolerance changed): fits use (a) pkt-trf's secant updates (`Options::secant = k`, Schubert's
  sparse update between exact Jacobians) and (b) the implicit stages' Newton tolerance 3e-2 (was 1e-3). k is chosen
  from {1, 2}, both with (b), by the median over the 9 G3 data sets of the 20-start fit wall time (one pinned
  thread per data set, each on its own L3 slice, k = 1 and 2 interleaved on the same CPU), among the k with 20/20
  converged on every set; a tie within 2% goes to k = 1 (fewer updates in a row). The choice is recorded here before
  the gate reruns. Then G2 (objective; Jacobian at θ_start and the reference best), G3, G4 (tf) and G5's threads and
  seed sub-check are rerun on the new defaults with their fixed tolerances. Simulation defaults are unchanged
  (Newton 1e-3). The old behaviour stays selectable (`--ptrf-secant 0 --newton-tol 1e-3`).
  - k chosen (2026-12-27, before the gate reruns): **k = 2**. Binary `77ce08f` (forced alignment), Newton 3e-2, 2
    rounds per set: 20/20 converged on all 9 sets with both k; median over the sets of the fit wall time 11.13 s
    (k = 2) vs 11.58 s (k = 1), −3.9%, outside the 2% tie band (per set k = 2 is faster on the 5 larger sets and
    the saturation family, slower by 5-7% on k1s10's other three families).
  - k rechosen (2026-12-27, still before the gate reruns): **k = 1**. After the choice above, a unit test (pkt-fit's
    stationarity check, |J^T r| < 1e-6, unchanged) failed on k = 2; the fix (`701aa50`: every stop test decided on
    an exact Jacobian; no update after a step whose reduction is within 100 ftol cost) changes the k = 1 and k = 2
    paths, so the choice was rerun by the same protocol on binary `701aa50`: 20/20 converged on all 9 sets with both
    k; median over the sets 12.16 s (k = 1) vs 12.96 s (k = 2), k = 2 6.6% slower (the median set is tf for both;
    k = 2 is faster on the 5 larger sets). Result files: `runs/exp/kchoice2/` (ignored).
  - **Owner decision (2026-12-27), replacing the k choice above:** the fit default is **secant updates off**
    (`ptrf_secant = 0`) with Newton tolerance **3e-2**; secant updates stay selectable (`--ptrf-secant k`,
    `ptrf_secant=k`). Reason: with them on, pkt-fit's unit test `ptrf_fit_recovers_the_trf_optimum`
    (|J^T r| < 1e-6, unchanged) is not met: |g| 3.5e-6 (k = 1, ftol stop decided on an exact step), 3.5e-6 with
    gtol deciding (ftol = xtol = 1e-15), 3.1e-6 at sim rtol 1e-12, 2.1e-6 with both, every cost within ~1e-14 of the
    exact runs'; the exact runs reach 8e-8. The 100 ftol rule of `701aa50` is removed (it changed one path, it was
    no rule of the method). The gate reruns are on this default: Newton 3e-2, secant off.
  - Which paths the Newton tolerance 3e-2 reaches (2026-12-27, a clarification of "simulation defaults are
    unchanged" above, which means `SimOptions::default()`, 1e-3): every entry point that takes the fit's simulation
    settings, by the earlier design that an evaluation and a fit with the same arguments simulate alike —
    `pktcore-fit fit | eval | jaccheck | timing`, the Python bindings' `fit`, `evaluate`, `residuals`, `jacobian`,
    `simulate`, `laplace`, `posterior_json`, and `pktpy_dump`; so G2's objective and Jacobian checks evaluate the
    core at 3e-2 (with their fixed rtol / atol). The G2 Jacobian's FD reference keeps 1e-3 (`--fd-newton-tol`).
    `pktcore-run` and the library's `SimOptions::default()` keep 1e-3.
  - **Owner decision (2026-12-27), after the gate reruns on `ae3f029`:** the fit default Newton tolerance goes back
    to **1e-3** (`SimOptions::default()`); 3e-2 stays selectable (`--newton-tol`, `newton_tol=`). On 3e-2, G3 failed
    on k1_combinatorial (rate 0.30 vs 0.35: one start in the second optimum) and a Python backend test failed (one
    row 1.1e-7 vs atol 1e-7); G2, G4 (4.30×) and G5 threads passed (PROGRESS.md). Fit defaults now: KenCarp5,
    pkt-trf, Newton 1e-3, secant updates off. The gates are rerun on this default.
  - Correction and confirmation (2026-12-27): the G3 fail on k1_combinatorial is not caused by Newton 3e-2; it fails
    the same at 1e-3 (binary `6ac53bd`): the known pkt-trf rate result (start 13 at the second optimum, accepted for
    the default on 2026-12-25). The comparison that suggested otherwise used a basin-TRF run. Told this, the owner
    keeps Newton **1e-3** as the fit default (3e-2's measured fault: a Python backend test, 1.1e-7 vs atol 1e-7).
- 2026-12-27, G1 steady_state_all, **owner amendment** (reference method and draws the reference cannot export;
  made after the analysis of `bdff3c8`, before any rerun; no tolerance changed):
  - The reference's rest state is computed with PhosKinTime's own `steady_state_method = "simulation+newton"`
    (its run option: the simulation as before, then its Newton polish), set in the run config of every problem of
    the steady_state_all runs (`gates/g1_random.py --steady-method simulation+newton`). Reason: the default
    `"simulation"` stops at max |dy/dt| <= 1e-8, about 1e-4 short of the rest state on slow modes, which the 1e-6
    rule then scores as the core's error (139 of 207 failing draws on `e3e7be1`). The rule, the libroadrunner run
    (rtol = atol = 1e-12) and the core's settings are unchanged. The default-start runs are unaffected.
  - A draw for which PhosKinTime itself has no accepted rest state (its export raises `SteadyStateError`) is
    **excluded and recorded**: counted as `excluded_reference_no_steady_state` with the error, not compared, not a
    pass and not a fail. Every other non-pass (an other export error, the reference or the core failing, a
    trajectory over its bound) still fails the draw. A mechanism passes if every draw not excluded passes and at
    least one draw is compared; one with no compared draw is `no_draw_compared`, not a pass.
  - Every steady_state_all result file made before this amendment stays as recorded and is superseded by the rerun;
    it is not rescored (the reference values change).
- 2026-12-27, G2, **owner acceptance** of the gate-script changes of `461a7d6` (no tolerance changed): for a noise
  given as a formula of the states or parameters, σ is read from the core's own output of that formula; and the
  `noise_prior` term is compared as computed from the core's prior rows. The scale rows (sbmlsim's form of a noise
  that varies with θ) are added only where σ varies.
- 2026-12-27, pkt-trf, **owner decision** (large problems): an iterative trust-region subproblem (LSMR, SciPy's
  `tr_solver = "lsmr"` path of TRF) is added as an option; the dense solve stays and stays the default, so the
  default fit path and every gate result on it are unchanged. The LSMR option is checked against SciPy's TRF with
  `tr_solver = "lsmr"` before it is offered; G3 on it is a separate run, not the default's verdict.
- 2026-12-27, G4, **owner decision** (the core's import step; written before the G4 rerun; no tolerance changed):
  the core's PEtab import is the binary's own (`pktcore-fit import <petab_v1> <problem.json>`, crate `pkt-sbml`)
  in place of the Python exporter (`phoskintime_core.petab_import`, libsbml). `gates/g4_speed.sh` defaults to it
  (`G4_IMPORT=native`; `G4_IMPORT=python` keeps the earlier step). Before round 1 both imports run once, untimed,
  and their problem files must be the same bytes, else the run stops. Everything else of the protocol of
  2026-12-26 is unchanged: the core side is still two processes (import, fit), timed as their sum, its peak RSS the
  larger of the two. `gates/results/g4_tf.json` is replaced by the rerun; the earlier result (Python import, 4.22×,
  `5236943`) is kept in it as `earlier`.
- 2026-12-27, G1 steady_state_all, **owner decision** (a rounding floor in the core's rest-state acceptance; written
  before the code and before any measurement of it; G1's comparison rule and tolerances unchanged):
  - The core accepted a rest state only at max_i |dy_i/dt| <= `tol` (1e-8, PhosKinTime's rule). Where a state's
    rate is a sum of terms far above `tol`, the rate at the rest state cannot be evaluated below the rounding of
    those terms (combinatorial draw043 on `3c57d3b`: states near 1.4e9, max |dy/dt| 1.49e-8 = 2^-26, the Newton
    step below one ulp of the states), so no floating-point state meets the rule and the draw failed in the core.
  - Rule: state i's residual passes if `|f_i| <= max(tol, 10 eps s_i)`, `s_i = sum_j |J_ij| |y_j|` over the states
    j of i's block (the exact block Jacobian at the final point), eps = 2^-52: the size of the change of f_i that
    a few ulps of each state make. The factor 10 is that of the core's Newton floor (`rk::newton_tol`, 10 eps /
    rtol), chosen by that precedent, not from draw043. Blocks above `EIGEN_MAX_STATES` states (no Jacobian at the
    end) keep `tol` alone. The floor enters wherever the core tests the residual of a rest state (the acceptance,
    and each round of the settled iteration); the iteration itself (its stop test, steps, integration fallback) is
    unchanged, so every rest state is the same bits as before and only lanes refused before can be accepted. A lane
    accepted through the floor is reported (`rounding_floor` in the output).
  - G1 steady_state_all is then rerun in full on the binary with the floor; the run on `3c57d3b` (without it) is
    recorded as it is and superseded.
- 2026-12-27, G5 batch composition, **owner decision** (option 1 of the analysis of `gates/results/g5_robustness.json`;
  written before the code and before any measurement of it; no tolerance changed):
  - Finding: lanes of a batch shared one step size (the worst lane's), so a set's integration error depended on its
    companions; 18 of 15150 sets per build differed from the set alone by up to 1.70 of G1's bound (G1's
    reference: those sets fail alone, 1.01-1.73, and pass in every batch, worst 0.952).
  - Change: per-lane step control for a batch of independent sets (W > 1, no step recording): each lane has its
    own time, step size, error test, step-size history, stop list (the common output, breakpoint and change times
    plus its own event times), Newton convergence (a converged lane is not iterated further) and factor cache
    (made, kept and aged per lane). Lanes wait for each other only at the common stops. BDF, Radau, LSODA and the
    legacy SDIRK4 path run each lane of such a batch alone (one lane at a time). Unchanged: one-lane runs (every
    fit's forward run), and runs that record their steps (the forward run of sensitivities and adjoints, whose
    tangent and adjoint sweeps replay one step sequence; with W > 1 they keep the shared step control).
  - Target, checked by tests before any gate: every lane of a batch is bit for bit the same set run alone (one
    lane), for every one-step method, widths 2 to 32, lane orders, with breakpoints, events, timed changes, steady
    starts and failing lanes; one-lane results bit for bit unchanged (`golden_bits` at W = 1, a fit's output).
  - Kept if, in addition: the wall time of the batched simulation of G1's default-start jobs (25 mechanisms ×
    101 sets, 4 lanes, `pktcore-run`, one pinned CPU, 3 runs interleaved with the shared-control binary) is at most
    2% above the shared control's median, or it is faster. If slower by more, it is reported to the owner, not
    kept or dropped silently.
  - Then rerun: G1 (conformance, default start, steady_state_all: batched results change) and G5 (every part), on
    the new binary; their earlier result files stay as recorded and are superseded.

- 2026-12-28, **owner decision**: the default step control of a batch is **shared** again (one step size for all
  lanes; `StepControl::Shared`, `step_control="shared"` in `pktcore-run`, `Model.simulate`, `Model.simulate_batch`,
  `Model.scan`, `Problem.log_density` and the wasm scan). Per-lane step control stays an option with the same bits. It
  replaces "per-lane stays the default" (2026-12-28) and the `step_control="per_lane"` default of the B1 signature
  below: G1 default start failed with the per-lane default (kinase_complex 3 of 101 draws, two_site_groups 1).
  Checks that need a set's own bits (B1 E `per_lane`, B3 E and G5 per-lane, B7 E, B8 E2, B9 E2) pass
  `step_control="per_lane"` explicitly; no check and no tolerance changes. G1 default start is rerun; G5 `batch`
  compares batches with sets alone, so under the shared default its finding of 2026-12-27 stands.

## State events (2026-12-29, written before measuring)

A trigger that is not a comparison of `time` with an expression that does not change during a run is located during
the run (`crates/pkt-sim/src/solver/stevent.rs`); time-only triggers keep their exact stops.

- **Location**: the switch from false to true is bracketed to `1e-12 max(1, |t|)` in time and the events fire at
  the right end of the bracket (trigger true). A switch within that distance of a stop (output, knot, change, end)
  is at the stop. The trigger is sampled at a quarter, half, three quarters and the end of every accepted step; two
  switches of one trigger between two samples are not seen.
- **Semantics**: SBML's `initialValue`, `persistent` and `useValuesFromTriggerTime`; events triggered at one instant
  run in declaration order; at most 1000 per instant. No delays and no priorities (the reader refuses them).
- **Batches**: a model with a state trigger runs every lane on its own, under shared and per-lane step control
  alike. So no lane's event changes another lane's result, and each lane is bit for bit its set run alone. Its
  results may differ from the shared-step results of a batch, which for these models did not exist before.
- **Scope**: Runge-Kutta methods (the default included) and BDF. Radau5, LSODA, the legacy SDIRK4 path,
  steady-state starts, pre-equilibration, recording, sensitivities and gradients refuse such a model.
- **Judging**: the reader gate N and its rule are unchanged. A sample next to an event instant that differs from
  libroadrunner by the event's jump is a failure and is reported.

## Event delays, priorities and `delay()` (2026-12-29, written before measuring)

No tolerance of any earlier section changes.

- **Event delay**: evaluated at trigger time; negative or NaN fails the run. A positive delay puts one pending
  execution (per lane) at `t_trigger + d`, a stop of the integration; a zero delay runs at the trigger instant.
  Values are those of trigger time or of execution time (`useValuesFromTriggerTime`). `persistent=false` drops a
  pending execution when the trigger is seen false before it runs (sampled as state events are: a quarter, half,
  three quarters and the end of every step). Each false-to-true transition makes its own execution. A pending time
  within `1e-12 max(1, |t|)` of a stop runs at that stop.
- **Priority**: among the executions of one instant the highest priority runs first, one at a time; after each,
  triggers, persistence and priorities are evaluated again. Events without a priority rank below every event with
  one and run among themselves in declaration order. **Ties**: SBML Level 3 asks for a random order among events of
  equal priority. The Test Suite expects that: its `RandomEventExecution` cases are stochastic (each states its
  own failure probability, about one in a million) and check only quantities that do not depend on the draw. The
  core takes a pseudo-random choice from a fixed seed per run, so a run is reproducible bit for bit.
- **`delay(x, d)`**: the value of `x` at `t - d`. Where `x` depends on time and constants only, it is the
  expression evaluated at `t - d` (also before `t0`; Test Suite case 00937 expects this); where it depends on
  states or event-set variables, the history before `t0` is its value at `t0`, and after it the dense output
  (cubic Hermite of states and rates per accepted step). Steps never exceed a positive delay (method of steps);
  `t0 + k d` and event and knot times `+ k d` (k <= 4) are stops. A `delay` inside the `x` or `d` of a delay is
  refused; a negative delay fails the run.
- **Changed after the first measurement (2026-12-29)**, no tolerance: the history before `t0` was "the value at
  `t0`" for state-dependent `x`; Test Suite cases 00938-00943 expect the model's start evaluated at `t - d`
  (initial assignments and rules read that time). That rule replaces it (a value without time in it is still
  constant before `t0`). A `delay()` in the delay argument `d` is allowed (in the value `x` still refused); only a
  constant `d` caps the steps, a state-dependent one shorter than the step reads the last segment's interpolant
  beyond its end (case 00985). The first run is the "20 suite_fail, 5 not_run" one at L2.
- **Scope**: Runge-Kutta methods. BDF, Radau5, LSODA, legacy SDIRK4, steady-state starts, pre-equilibration,
  recording, sensitivities and gradients refuse such a model. Batches run lane by lane (as state events).
- **Judging**: reader gate N and its rule are unchanged where libroadrunner runs the file. Where libroadrunner
  refuses a file the core reads (it has no `delay()`), the file is judged against the Test Suite's own expected
  results with the case settings' tolerances, `|core - expected| <= absolute + relative |expected|`, and counted
  apart (`suite_pass` / `suite_fail`); such a failure is a gate failure.
- **Wasm**: native and wasm results of the new cases are bit-equal (the A2 rule).

## R — replacement of the sbmlsim family and the rest of PhosKinTime (owner decision 2026-12-27)

Scope and items: `docs/PHOSKINTIME_REPLACEMENT.md`. Written before any code of these items and before any
measurement of them. Tolerances of G1-G5 are unchanged; items reuse them.

- **Parity classes** (every item names its class; an item passes only when every check of its class passes):
  - E exact: names, order, counts, index arrays, refusal cases and messages, JSON/TOML records, run-file columns.
  - B bytes: written documents (SBML, core model and problem JSON, PEtab tables, SED-ML, manifests) byte-identical to
    the reference; where a third-party serialiser fixes the layout, canonical-XML equality, accepted per format by
    the owner before it is used. Time stamps and tool versions are injected, not compared.
  - N numeric: values 1e-6 relative to the reference (owner), solver 1e-10, Jacobian and sensitivities 1e-5,
    Laplace covariance 1e-4, MCMC means within 2 Monte-Carlo standard errors (G1-G3 rules).
  - S statistical: anything drawn from a new random stream (G3 rule: within its own Monte-Carlo error).
  - V visual: plots and UI; the plotted data are checked as E or N, looks are reviewed, not gated.
- **References**: PhosKinTime v0.7.4 (`.ref-env-074`) and, for v0.8 features, a v0.8.x reference environment (to be
  built, its commit recorded here before use); sbmlsim 0.84.0, sbmlsim-core 0.99.0, sbmlutils 0.28.0 (sbmlsim-web
  0.16.0 inside) kept in a reference environment after PhosKinTime drops them; libSBML, libroadrunner, AMICI as
  test-only references in `gates/`, never runtime or package dependencies.
- **Oracle freeze**: before a PhosKinTime Python path is replaced, its outputs on invented fixtures (in git) and on
  the G2/G3 data sets (under `runs/`, never in git) are recorded with the command, commit and environment.
- **B0 binding split** (no behaviour change): `crates/pkt-py` split into one module per area with its own
  registration; every Python test passes and every bound function gives the same bits before and after (a hash of
  the outputs of `python/tests` and of a fixed call list on the invented fixtures). Progress and cancel: a cancelled
  call raises `phoskintime_core.Cancelled` and leaves no result marked complete; a progress callback sees
  monotonically non-decreasing counts ending at the total; results do not depend on whether callbacks are given.
- **X1 SBML writer, first increment** (core model `phoskintime-core-model/1` to SBML Level 3 Version 2 core):
  - E: write then read back with `pkt-sbml` gives the identical core model document (every invented fixture in
    `tests/fixtures`, every model the G1/G2 gates export, every SBML Test Suite 3.5.0 case `pkt-sbml` reads).
  - Validity: libSBML (test-only, the reference environment) reports 0 errors in every consistency category except
    units on every written file; units are checked when the writer emits them.
  - N: libroadrunner trajectories of the written file equal those of the source SBML at the G1 rule.
- 2026-12-29, R-X1, **owner decision** (DECISIONS_PENDING 31; written before the rerun): a steady-state start is no
  longer left out. The writer puts the core's computed rest state into the initial values and records the start in an
  annotation (docs/SBML_STEADY_STATE.md), which the reader restores. E round trip: `steady_state` must read back
  identical, as every field SBML holds; four fields remain that SBML has no place for. A steady-state model without an
  accepted rest state is refused by name: it is not written, and the round trip reports it as a failure. N is
  unchanged (libroadrunner on the written file against the source at the G1 rule), as are validity and the inputs.
- 2026-12-29, R-X1, **owner decision** (DECISIONS_PENDING 32; written before the rerun): the reference rest state of an
  export with a `steady_state` start is computed by **simulation followed by Newton**, as G1's reference does. The
  source `model.xml` holds the simulated point (`steady_state_method = "simulation"`); the gate applies the second half
  of PhosKinTime's `simulation+newton` to it with PhosKinTime's own functions (`sim.steady.frozen_time_sbml` at
  `t_hold`, `newton_polish` in the directions of the conservation-reduced system) and keeps the polished point under
  `SbmlModel._polish`'s conditions: max |dy/dt| is lower, no state is below -tol, no conserved total moved by more than
  1e-9 relative. Only the source's initial amounts change. Inputs and tolerance are unchanged (1e-6 rel, 1e-10 abs).
- 2026-12-29, R-X1, **owner decision** (DECISIONS_PENDING 35; written before the rerun): an SBML Test Suite case whose
  `testTags` (`<case>-model.m`) include `RandomEventExecution` (stochastic by the SBML specification) counts as
  **not run**, with the tag as the reason, never as pass. Nothing else changes.
- 2026-12-29, R-X1, **owner decision** (DECISIONS_PENDING 36; written before the rerun): where libroadrunner refuses a
  Test Suite case (the 28 `delay()` cases), the written SBML, read back and run in the core engine (`pktcore-run`,
  KenCarp5, rtol 1e-12, atol 1e-16), is compared against the Test Suite's own expected results
  (`<case>-results.csv`, listed variables) at the case's stated tolerances (`|core - expected| <= absolute + relative
  |expected|`), as the reader gates do. A separate class, `suite_pass` / `suite_fail`; `suite_fail` fails the gate.
- **A2 wasm engine, first increment** (`pkt-wasm`: load a core model, simulate):
  - N: Node results of the wasm build (simd128 f64x2 and scalar) equal the native core within G1's rule on the G1
    conformance cases and the G1 default-start draws; the two wasm builds agree bit for bit with each other where the
    native portable build does (G5's builds rule).
  - Timing is reported as measured, never assumed.
- 2026-12-27, R-X1, **owner decisions** after the first X1 run (`gates/results/x1_sbml_writer.json`, kept as the
  earlier result; written before the rerun):
  - No model annotation: the writer writes only what SBML holds. The five fields SBML has no place for (`source`,
    `observables`, `state_order`, `steady_state`, breakpoints the math does not imply) are not written; the writer
    returns the list of fields it left out for each model (none is dropped silently). E round trip: the model read
    back is identical in every other field; in those five it equals what the reader derives from the written file
    (`source` its own hash, no observables, the implied breakpoints, no `state_order`, no `steady_state`).
  - Trajectories of SBML Test Suite cases are compared on the variables the case's settings file lists
    (`variables:`), as the suite itself judges them; gate exports and fixtures stay compared on every id both files
    share. The bound is unchanged (G1 rule).
- **B1 model object, first increment** (Python `phoskintime_core.Model`: `from_json`, native `from_sbml` through
  `pkt-sbml`, ids, `simulate` with constants, timed changes, `y0`, selections, `t0`; `rhs`, `values`,
  `state_jacobian`, `initial_state`):
  - E: `Model.simulate` gives the same bits as the Rust `Compiled` path (`pktcore-run`) for every G1 default-start
    job (25 mechanisms × 101 sets) and every invented fixture; so G1's recorded default-start result carries over.
  - N: `rhs`, `values` (assignments and reaction rates) and `simulate` with a `y0` override against libroadrunner
    at the G1 rule; `state_jacobian` against libroadrunner's full Jacobian at 1e-5 relative (G2's derivative rule),
    on the G1 conformance cases and the start θ of every G1 mechanism.
  - E: `from_sbml` gives the same core model as `from_json` of the Python exporter's output on every G1 export and
    fixture (the import parity rule of G4).
  - 2026-12-29, decision 18 applied to the gate's script: the two bit-for-bit comparisons with `pktcore-run`
    (`e_sim` and `batch`) compare a set with itself alone, so `pktcore-run` is given a copy of each G1 job with
    `"step_control": "per_lane"` (the job files are not changed). Rule, sets and tolerances unchanged.
- **B5 PEtab and fit engine, first increment** (`Problem.from_petab` native from Python; robust losses):
  - E: `Problem.from_petab(yaml)` gives the same problem document as the Python exporter route
    (`tools/check_import_parity.py`) on every G2/G3 data set and fixture, and the same objective bits at the start θ.
  - N: losses `soft_l1`, `huber`, `cauchy`, `arctan` with `f_scale`, as SciPy's `least_squares(method="trf")`
    defines them (its `scale_for_robust_loss_function`): cost, gradient and every iterate within the pkt-trf
    reference rule of the linear loss against SciPy on the invented problems of `tools/gen_trf_refs.py`; cost at the
    same θ equal to sbmlsim's (reference environment) within 1e-6 relative on the G2 data sets. `linear` unchanged
    bit for bit (`golden_bits`, a fit's output).
  - Start designs other than the current `START` sampling wait for the owner's random-stream decision.
- 2026-12-27, **owner decision**: random streams are the core's own (not sbmlsim's ported). Start designs
  `LOGUNIFORM`, `UNIFORM`, `LOGUNIFORM_LHS` (default), `UNIFORM_LHS`, `START` (B5), fixed before code:
  - E: same seed gives the same bits on every platform and thread count; every point within the bounds; LHS designs
    put exactly one point in each of the n equal strata of every dimension (log or linear scale as named); `START`
    gives the parameters' start values exactly as today.
  - S: per dimension, the design's marginal is uniform on its scale (Kolmogorov-Smirnov at α = 0.01 over 100 seeds,
    the number of rejections within its binomial 99% interval); sbmlsim's designs pass the same test, as the check
    of the test itself.
  - Fit outcomes from the core's designs are compared statistically (G3's convergence-rate rule), never point by
    point with sbmlsim's starts.
- **B6 profile likelihood** (`problem.profile`, the restart walk of `pkt-fit/src/profile.rs`; the legacy adaptive
  walk is retired, owner decision pending on deletion):
  - E: the binding gives the same bits as the Rust `profile` for the same settings and seed, for any thread count
    (threads over parameters); a cancelled walk raises `Cancelled` and returns no interval.
  - N: G3's profile rule (profiles agree within the reference's profile step) against PhosKinTime's walk on its
    reference run. That reference run is a PhosKinTime workflow on real data, which an automated session does not
    start (CLAUDE.md): until the owner runs it, this part is `not run`. On invented problems: each profile point's
    refit cost within 1e-6 relative of an independent SciPy refit at the same held value.
- **B7 Laplace, empirical Bayes, batched density**:
  - E: `problem.log_density(xs)` equals `Problem.evaluate` of each point alone bit for bit, for any thread count and
    lane width (this needs per-lane step control kept: one-lane forward runs; if it is not kept, reported to the owner
    before measuring); a failed point gives `-inf`, the others are unaffected.
  - N: Laplace covariance within 1e-4 relative of sbmlsim's `posterior_laplace` at the same θ (G3 rule) on the G3
    data sets; for noise that depends on x (no refusal any more, `noise="exact"`: the Fisher term of the variance
    included), within 1e-4 relative of an independent implementation (NumPy, central differences of σ(x) and the
    residuals, step converged by Richardson extrapolation) on invented problems and the G3 data sets that have such
    noise; multivariate-normal prior cases within 1e-6 relative of the same independent implementation.
  - S: MCMC means from zeus using the batched density within 2 Monte-Carlo standard errors of zeus using the
    per-point density (G3 rule).
- 2026-12-27, **owner decision**: `Model.simulate_batch` is added in B1 (brought forward from B3), fixed before code:
  `simulate_batch(times, constant_sets, *, changes=(), y0s=None, selections=None, t0=0.0, lanes=4,
  step_control="per_lane", threads=0, ...)` -> values `(n_sets, n_times, n_selections)` and one error (or None) per set.
  - E, `per_lane`: every set equals `Model.simulate` of that set alone bit for bit, for lanes 1, 2, 4, 8, any set
    order, a number of sets not a multiple of the lane width, any thread count, with timed changes, with `y0s` and
    with failing sets (a failing set gives NaN and its error alone gives the same text; the others are unaffected).
  - E, `shared`: every batch equals `pktcore-run` with `"step_control": "shared"` on the same sets in the same order
    and width (its batching and padding), bit for bit, for any thread count.
  - Timing reported as measured: the G1 default-start jobs through `simulate_batch` against `pktcore-run`.

## R-PB — PEtab benchmark collection (owner decision 2026-12-27)

Written before any run. The whole collection, PEtab v1 and v2: `PEtab-dev/petab-benchmark-problems` at
`49900951a559` (2026-11-09), 35 problems (35 in v1, 2 also in v2), kept under `data/benchmarks/` (ignored, never
committed or packaged; its data follow the original publications' terms). Each problem and version gets exactly one
outcome, recorded in `docs/PETAB_BENCHMARKS.md` and `gates/results/petab_benchmarks.json` (problem ids, outcomes,
reasons, worst fractions of the bounds, times; no measurements, parameter values or paths):
- **verified**: every check below passes.
- **differs**: the core imported and ran the problem and at least one check fails (which one, worst fraction).
- **not tested**: the core refuses the problem (its error text recorded; a gap for the importer), or the reference
  cannot run it (its error recorded). A problem that ran is never `not tested`.

Reference: libroadrunner 2.12 at rtol = atol = 1e-12 (G1's amended reference), one simulation per simulation
condition with PEtab's pre-equilibration and condition overrides, observables and noise from the problem's formulas
parsed by the `petab` 0.11 library (`petab.v1` / `petab.v2`), the negative log-likelihood by that library's own
likelihood function where it has one. The harness (`gates/petab_benchmarks.py`) is reviewed before its first run.
Core: the native import (`Problem.from_petab`), the default simulation settings at rtol 1e-10 (G2's rule), at the
problem's nominal parameters.
- Simulated observables: every measurement row within `1e-6 * max|ref| + 1e-10`, max over the rows of the same
  observable and condition (G1's rule).
- Negative log-likelihood at the nominal parameters: G2's objective rule (1e-6 relative).
- Gradient of the negative log-likelihood (estimated parameters, on the problem's scales): G2's Jacobian rule applied
  to the gradient as one column, against a converged central difference of the reference's negative log-likelihood.
- v1 and v2 of the same problem: the core's negative log-likelihood and gradient agree within G2's rules (the
  collection requires the two to be the same problem).
- Wall time of one objective-and-gradient evaluation in the core and of the reference's simulations: reported as
  measured, not gated.
- **PEtab v2 import** (`pkt-sbml`, `format_version: 2.0.0`; for R-PB), fixed before code:
  - E: the v2 route reads every v2 problem of the collection, and every v1 problem converted by the `petab` 0.11
    library's own converter (`petab.v2.petab1to2`), or refuses it with a named unsupported feature (counted).
  - N: for each problem with both, the core's v2 import and its v1 import give the same negative log-likelihood and
    gradient at the nominal parameters (G2's rules, on each version's parameter scales mapped to each other); for
    the converted problems likewise against their v1 source.
  - E: every v1 import is unchanged (the reader's output hash on every Test Suite case, fixture and benchmark v1
    problem before and after).
  - Then R-PB is run on the v2 problems through this route.
- 2026-12-27, R-PB, **owner decision** after the first (unreviewed) run, written before the rerun: the reference
  gradient is libroadrunner 2.12's forward sensitivities (CVODES, `timeSeriesSensitivities`) at rtol = atol = 1e-12,
  carried through the problem's observable, noise and prior formulas by their exact derivatives (parsed by the
  `petab` library), on the parameters' scales. Observable and noise parameters enter only those formulas and are
  differentiated exactly there. A component libroadrunner gives no sensitivity for (for example a parameter that
  only sets a species' initial value through a condition) is taken from the converged central difference of G2's
  rule, recorded as such; one that does not converge either fails the check. The check itself is unchanged (G2's
  Jacobian rule applied to the gradient as one column). Guard for the reference: on every problem where the
  central difference converges, the sensitivity gradient and the central difference agree under the same rule; a
  disagreement makes that problem `not tested` (reference inconsistent), not `verified`. The central difference is
  kept in the result file for information. The first run's counts are not cited (run before review).
- 2026-12-27, G1 steady_state_all, **owner approval**: the outer rest-state loop (`rest_state_settled`: initial
  assignments evaluated again from each rest state) gets a faster method, written before code and measurement; no
  tolerance changes:
  - Option `rest_settle`: `fixed_point` (today's loop, PhosKinTime's rule, kept bit for bit), `anderson` (Anderson
    acceleration of the same fixed point) and `newton` (Newton on the combined system f(y; c(y)) = 0, c the initial
    assignments to constants, Jacobian J_y + J_c dc/dy). The default is chosen by the G1 rerun below and recorded.
  - Acceptance of a rest state unchanged for every method: the residual at the state's own initial assignments
    within `tol` (with the rounding floor of `6ed0eb5`), states >= -tol, a stable Jacobian, the same reports.
  - Tests first: an invented model whose fixed point contracts slowly (factor 0.95 per round) that `fixed_point`
    does not settle in 50 rounds and the new methods do; on every invented model where `fixed_point` settles, the new
    methods reach a state within the rest state's precision (`1e-4 tol + 1e-12 |y|`) of it; `fixed_point` bits
    unchanged (`golden_bits`, the newton_paths hashes).
  - Then G1 steady_state_all is rerun in full with the new default; the run on `56c8e62` stays recorded.
- **SBML Level 2 reader** (`pkt-sbml`, Levels 2 versions 1-5 into the same core model; for R-PB), fixed before code:
  - E: every Level 3 input reads exactly as before (the reader's output hash on every SBML Test Suite 3.5.0 L3
    file, fixture, and the benchmark problems' L3 models); Level 2 inputs, refused today, are new.
  - N: every Test Suite case with an L2 file that the reader takes: trajectories of the core model against
    libroadrunner on that L2 file at G1's rule, on the variables the case's settings list (the suite's rule, as
    R-X1); the same case's L2 and L3 files give the same core model where both are read (canonical comparison, ids
    and math equal), else the difference is listed.
  - Refusals name the L2 feature (counted); never a silently wrong model.
  - Then R-PB is run on every benchmark problem whose model is L2, through this route, v1 and v2.
- 2026-12-29, SBML reader gate E baseline, **owner decision** (DECISIONS_PENDING 29; a rule change, no tolerance
  changed; written before the rerun): E compares against the stored baseline. After a change that makes refused
  files readable, E passes only if every line of a file read both before and after is byte-equal, and the only
  differing lines belong to newly read files (refused before, read after). The list of those files and the check's
  result are recorded in the result file, and then the new output becomes the baseline.
  - Amended the same day, **owner decision** (DECISIONS_PENDING 30; written before the rerun): the refusals that had
    become vaguer first name the SBML feature again. A file refused both before and after may then have another
    message, provided it is still refused; every such file and message change is listed in the result. A line of a
    file read before that differs, or a file read before and refused now, still fails E.
- 2026-12-27, **owner decision**: platform-independent bits. Every `f64` transcendental call outside the tapes
  (`powf`, `exp`, `ln`, `log10`, `log2`, `exp_m1`, `ln_1p`, `cbrt`, trigonometric and hyperbolic functions) in
  pkt-sim, pkt-fit, pkt-trf, pkt-problem, pkt-linalg and pkt-kernels goes through the `libm` crate (as the tapes
  already do); `powi` stays (the same multiplication sequence on every target), `sqrt` is exact. Written before code:
  - E: the wasm builds (simd128 and scalar) equal the native portable build bit for bit on the G1 conformance
    cases and every G1 default-start draw (`gates/a2_wasm_parity.py`, now with the bit rule as a check); native
    default equals native portable (G5's rule).
  - E: a lint test fails the build on any such call outside `libm` in those crates.
  - The golden hashes change once, in one commit with this change alone, regenerated and listed; then G1 (all
    three), G2, G3, G4 and G5 are rerun on the new binary; earlier results stay recorded and are superseded.
  - Wall time of a pinned whole fit and of the G1 default-start batched run, before and after: reported as
    measured (an owner decision for reproducibility, not a speed change; the 2% rule does not decide it).
- 2026-12-27, B5 robust losses, **owner decision** after the first run (whose sbmlsim comparison is recorded as an
  invalid check, not a pass): sbmlsim 0.84 applies a loss only to its least-squares objective (under likelihood and
  posterior the loss has no effect). The check becomes: at the same θ, the core's cost with the loss on its data
  rows equals sbmlsim's least-squares cost with the same loss and `f_scale`, within 1e-6 relative, on the G2 data
  sets, for `linear`, `soft_l1`, `huber`, `cauchy`, `arctan` and two `f_scale` values. The SciPy comparison stays as
  written (169 of 176 in the first run: fail).
- 2026-12-27, B5 least-squares loss check, **owner decision** (after its run): sbmlsim's least-squares objective
  uses raw residuals (measurement − simulation) while the core divides by σ; the comparison sets every observable's
  σ to 1 on the core's side, so both sides apply the loss to the same residuals. The comparison with the imported σ
  stays in the result file for information. Cells sbmlsim cannot produce (`huber`; `f_scale` other than 1) are
  `not run` (no reference); the SciPy comparison covers them.
- 2026-12-27, **owner decisions** after the review of the R-PB harness (they replace the forward-sensitivity
  decision of `b5dea41`, whose reference the review found unreliable: difference-quotient right-hand side, initial
  assignment dependence ignored), written before any rerun:
  - **Priors, one method (owner: the objective may change; no option):** the PEtab specification as the `petab`
    0.11 library implements it (`petab.v1.priors`): a normal (and Laplace) prior truncated to the parameter's bounds
    (its normalising term included), a prior on the parameter scale of a log-scaled parameter as the density of the
    linear value (the change-of-variables term), a uniform prior on its interval clipped to the bounds, priors only
    on estimated parameters. Checks: every prior type and scale against `petab.v1.priors` at 1e-12 relative on
    invented parameters (value and gradient); on PhosKinTime's problems (normal and uniform, linear scale) the
    residuals, Jacobians and every fit output stay bit for bit, and the negative log-likelihood changes by exactly
    the computed constant; G2's objective comparison with v0.7.4 is then made after subtracting that constant.
  - **R-PB reference gradient:** AMICI (BSD-3) in its own test-only environment (`.ref-env-amici`, never a
    dependency), forward sensitivities of its own symbolic model, at rtol = atol = 1e-12 (and at 1e-10, the two
    agreeing under G2's Jacobian rule as its convergence check), through AMICI's PEtab objective. libroadrunner
    stays the reference for simulations and the likelihood.
  - **R-PB gradient point:** the gradient is judged at a seeded point: each estimated parameter shifted by a draw
    uniform in [-0.3, 0.3] on its scale (seed fixed in the harness and recorded), clipped to its bounds; the same
    point for core and reference. At the nominal parameters, where the gradient is a cancellation residue near the
    optimum, it is reported for information only. Guard: where the converged central difference exists at the
    seeded point, it agrees with AMICI under the same rule, else the problem is `not tested` (reference
    inconsistent).
- 2026-12-27, **owner request**: SBML **every level and version** in `pkt-sbml`, reader and writer: Level 1 versions
  1-2, Level 2 versions 1-5, Level 3 versions 1-2 (core), each by the official specification document of that level
  and version (sbml.org); extends the Level 2 reader bullet above and X1 (whose Level 3 results stay). Fixed before
  code:
  - Reader, every level/version: as the Level 2 reader bullet — Level 3 output byte-identical before and after (E);
    every Test Suite 3.5.0 file of that level/version the reader takes against libroadrunner at G1's rule on the
    case's listed variables (N); for one case read at several levels/versions, the core models equal (canonical) or
    each difference listed with its cause; anything else refused with a named feature, counts by level/version.
  - Writer, every level/version (`pkt_sbml::write` with a target level/version; the default stays Level 3 version 2
    as X1, bit for bit): a model the target cannot express (e.g. events, initial assignments, function definitions
    or delays in Level 1; initial assignments, constraints in Level 2 version 1) is refused with a named feature —
    never a lossy or approximate file. For every Test Suite case read and every fixture: (E) the written file
    validates with libSBML at its level/version with 0 errors (consistency checks on, as X1); (E) reading it back
    gives the same core model (canonical); (N) libroadrunner on the written file against the core at G1's rule on
    the listed variables; counts written/refused by level/version and feature.
  - Level 1 spellings (`specie`, `specieReference`, infix formulas, its predefined rate-law names) by its
    specification; MathML ↔ infix through one parser tested on every Level 1 Test Suite formula.
  - Checks in `gates/` scripts with the reference environment (`.ref-env-074`, libSBML 5.22, libroadrunner 2.12);
    result files carry ids, counts and fractions only.
- 2026-12-28, **owner decision**: X3 becomes a **Rust SBML validator and converter** in `pkt-sbml` (BSD-3, the same
  code in native, Python and wasm), with libSBML only as the test reference; validation must pass before writing.
  Sources: the specification documents of every level/version (sbmlteam/sbml-specifications at `e2e007f`, read in
  place under `data/references/`; their validation-rule appendices are the rule list), the API and option set of
  libsbml-utils.js (BSD-2, at `9ca1fec`: `validateSBMLString` categories, `getAllConvertersOptions` keys). The
  schemas there (XSD, RelaxNG) are LGPL-2.1: test references only, never packaged. Fixed before code:
  - API: `validate(text, options) -> issues` (rule id = libSBML's error id, severity, category, package, line,
    column, message); categories as libSBML's (general, identifier, units, MathML, SBO, overdetermined, modeling
    practice, strict units), each an option, default all on. `convert(text, converter, options)` with libSBML's
    converter keys and options. `write` validates its output and refuses it on any error (the issues returned);
    warnings are returned with the document. Not an option (owner: validation needs to pass before writing).
  - E, validator: per document, the multiset of (error id, severity) equals libSBML 5.22's (reference environment,
    `checkConsistency` with the same categories) on: every SBML Test Suite 3.5.0 file of every level/version, every
    fixture, the PEtab benchmark collection's models, libSBML's own validator test files (read in place from a
    clone under `data/references/`), and invented broken documents, at least one per implemented rule (committed
    fixtures are invented). Line/column agreement reported. Results per rule id: implemented and agreeing,
    implemented and differing (with the document), not implemented; a rule not implemented makes the document's
    check `not run`, never a pass. Every document the writer produces also validates against its level's schema
    (test-only, `xmllint`/lxml).
  - E, converters (those with a use for PhosKinTime and the campaign: expandFunctionDefinitions,
    expandInitialAssignments, promoteLocalParameters, sortRules, replaceReactions (reactions → rate rules), rateOf,
    renameSIds, stripPackage, comp flattening, inferUnits, units, distrib ↔ annotation; level/version is the
    all-levels writer): on the same documents, the core's output and libSBML's (same options) read back to equal
    core models (canonical), both validate with 0 errors, and libroadrunner on both against the core at G1's rule
    on the Test Suite's listed variables; a converter libSBML refuses, the core refuses too (same reason class).
    FBC/COBRA, render and layout converters: `not run` (no use; listed).
  - libsbml-utils.js / the precompiled `sbml_validator.wasm`, `sbml_utils.wasm` (libSBML 5.21.1): a second
    reference run under Node in `gates/` for the wasm host (same verdicts as 5.22 on the documents above, or each
    version difference listed); never packaged.
  - Speed: validation time (all categories, units on) of an invented large model (≥ 400 states, ≥ 900 reactions)
    and of every G4 model, core against libSBML, measured, reported (PhosKinTime records 650.9 s for libSBML's
    units category on a 206-gene model).
- 2026-12-28, **owner decision** (amends the X3 bullet above): the FBC (v1 ↔ v2, COBRA ↔ FBC), render and layout
  converters are in scope too (PhosKinTime will use them through the core). They act on the SBML document, not on
  the simulation model, so the core keeps those packages' content in its document model (read, carried through,
  written). Checks, written before code: on every document of the X3 set that carries the package (plus the
  libSBML test files for fbc, layout and render, read in place, and invented documents): the core's output and
  libSBML's at the same options are equal as canonical XML (attribute order, whitespace and namespace prefixes
  normalised) or each difference listed with its cause; both validate with 0 errors including the package's own
  rules (the validator covers the fbc, layout and render rules of their specifications for these documents);
  conversion there and back gives the input again where libSBML's does. The "not run" line for these converters is
  replaced by this.
- 2026-12-28, **R1 equation report**, fixed before code: a new crate `pkt-report` (document model `Document`,
  `Section`, `Table`, `Equation`, paragraph; LaTeX and Typst renderers; PDF through the Typst Rust library, no
  pdflatex) and its Python binding `phoskintime_core.report` with the names PhosKinTime uses from
  `sbmlsim.report` (0.84, reference environment).
  - E: for every document PhosKinTime's `write_equations` builds (on invented runs) and invented documents covering
    every element and escape case, the `.tex` and `.typ` texts equal `sbmlsim.report`'s `LaTeXRenderer`/
    `TypstRenderer` output byte for byte, or each difference is listed with its cause and judged by the owner.
  - E: the `.tex` compiles with pdflatex in the test environment where it exists (test-only); the PDF from the
    core's Typst compile has the same text (pdftotext, whitespace normalised) as the PDF from `sbmlsim.report`'s
    `compile_pdf` on the same `.typ`; equations and table cells equal.
  - Licences: Typst crates and bundled fonts listed in `docs/LICENCES.md` (BSD-3-compatible; fonts under OFL or
    similar permissive font licences), `cargo deny` clean.
- 2026-12-28, **wasm simd128 kernels for 4 or more lanes** (A2 follow-up; today the wasm build falls back to the
  portable kernels at 4+ lanes), fixed before code:
  - E: simd128 kernels at 4 and 8 lanes (pairs of f64x2) equal the portable kernels at the same width bit for bit
    on every tape instruction (invented tapes covering each opcode, NaN, infinities, signed zeros, subnormals) and on
    the G1 conformance cases and default-start draws through `pkt-wasm` (no fused operations unless the portable
    path fuses the same).
  - N: unchanged: the A2 parity check (G1's rule against native) passes at 4 and 8 lanes.
  - Speed: wasm simd128 against wasm portable at 4 lanes on the G1 default-start jobs, on a quiet host, pinned,
    3 alternating rounds, median; kept only if at least 2 % faster (perf-target rule), else recorded and dropped.
- 2026-12-28, rest_settle, **owner decision** after the first run (replaces the clause "the new methods reach a
  state within `1e-4 tol + 1e-12 |y|` of the fixed-point state", which failed on 12 of 287 invented models where
  the fixed point was the less accurate one; that run is recorded as fail under the old clause): each method is
  judged against an independent reference rest state — the closed form where the invented model has one, else the
  combined system `f(y; c(y)) = 0` solved in extended precision (double-double Newton polished to its rounding
  floor). Pass for a method on a model: within `1e-4 tol + 1e-12 |y|` of the reference **and**, where
  `fixed_point` settles, no farther from it than `fixed_point` is (both conditions; corrected the same day: the
  first wording said "or", which the owner did not approve). Reported per method: count within, worst, and the models where
  it is farther than `fixed_point`. `fixed_point` stays bit for bit. One method is chosen after the G1 rerun with
  each (owner: one method in the long run), with its cost on the largest G1/G4 models measured first.
- 2026-12-28, **owner decisions** after the upstream survey (`docs/UPSTREAM_SBML_ISSUES.md`), written before any
  run they apply to:
  - X3 validator and converters: where libSBML 5.22 has a confirmed open upstream bug (an issue in
    sbmlteam/libsbml whose thread or a maintainer reply confirms it, cited by number) and the core follows the
    specification text, the rule counts as **pass, recorded as a known libSBML difference** (rule id, document,
    issue number, the specification section followed). Every such difference is listed in the result file and in
    `docs/UPSTREAM_SBML_ISSUES.md`; no other difference passes. When libSBML releases a fix, the rule is rechecked
    against the fixed release.
  - Simulation reference (G1, R-PB, X1/X3 trajectory checks): a case that hits a known open libroadrunner 2.12
    defect (cited by sys-bio/roadrunner issue or PR number; e.g. equality triggers, floor/ceil/rem/quotient roots,
    close roots, chattering, very short intervals) is judged against **AMICI** (test-only `.ref-env-amici`, its
    own simulation at rtol = atol = 1e-12) under the same rule; pass if the core agrees with AMICI; `not tested` if
    AMICI cannot run it. Which cases hit a defect is decided by the defect's stated conditions, written into the
    harness before the run, never by the outcome. Where AMICI itself has a known open defect in that area
    (AMICI-dev/AMICI issue cited), the case is `not tested`.
- 2026-12-28, **owner decision**: per-lane step control stays the default; its overhead is cut. Measured before
  (marvin, quiet, one binary at `c4017fc`, both settings, 3 alternating rounds, `runs/perlane_keep_marvin/keep.json`):
  total median 965 s per-lane against 934 s shared (+3.3 %); per job median +25 %, 24 of 25 jobs more than 2 %
  slower (the total is 85 % `methylation_chain`, equal in both). Fixed before code:
  - E: per-lane bits unchanged (golden hashes, `lane_independence`, B1's `simulate_batch` per-lane check: each set
    equals its own one-lane run); shared bits unchanged.
  - Speed: the same 25 G1 default-start jobs, same protocol and host, judged per job and in total; a change is kept
    only if the total and the median per-job time improve by at least 2 % each (perf-target rule) and no job gets
    more than 2 % slower; each kept change measured on its own.
- 2026-12-28, R1, **owner decision** (after the licence finding: the Typst crates compile in GPL-2+-only Slovak
  hyphenation patterns, MPL/LPPL hyphenation data and CC BY-SA citation styles, none removable by a feature): the
  core bundles **no Typst compiler**. `pkt-report` renders `.tex` and `.typ` (the byte-equal part of the R1 checks,
  unchanged); `compile_pdf` runs an external Typst found at run time (the `typst` Python package or a `typst`
  executable on PATH; an option names which), and refuses with a clear error when none is found. Checks unchanged
  otherwise: the PDF text check runs with the external Typst (recorded with its version); `cargo deny` and a scan of
  the built wheel for licence texts of GPL/LGPL/MPL/LPPL/CC BY-SA data are clean.
- 2026-12-28, Laplace covariance comparison (G3 and B7), **owner decision** after the B7 run (the entrywise
  relative rule failed on 8 of 9 G3 sets against the independent reference, every failing entry an off-diagonal
  covariance with |correlation| ≤ 1e-5; that result is recorded as fail under the old rule): diagonal entries
  within 1e-4 relative of the reference; off-diagonal entries `|ΔC_ij| ≤ 1e-4·sqrt(C_ii·C_jj)` (the correlation
  scale), both at the same θ. Applies to every Laplace covariance comparison (G3's "Laplace" clause, B7 N against
  sbmlsim and against the independent implementation). Tolerance values unchanged.
- 2026-12-28, X3 SBO rules, **owner decision**: the core ships the SBO term hierarchy as a separate data file
  generated from the official SBO release (Artistic License 2.0), unmodified in content, with its licence text,
  source URL, release version/date and the generation command recorded in `docs/LICENCES.md` and next to the file;
  nothing from libSBML's compiled table (LGPL). The validator can also take a newer SBO file at run time (option).
  Checks: the generated file's is-a relations equal those of the SBO release it names (a test regenerates and
  compares); SBO rules 10701-10718, 99701, 99702 then follow the X3 rule (libSBML-equal verdicts per document).
- 2026-12-28, G3 Laplace clause and B7 N, **owner decision** after the B7 run: the reference is the **independent
  exact implementation** (NumPy, Richardson-converged central differences of the residuals and σ, exact prior
  Hessian, its simulations at rtol = atol = 1e-12), at the same θ, under the correlation-scale rule above. The
  comparison with sbmlsim's `posterior_laplace` stays recorded as fail, with its cause (its central-difference
  prior Hessian, 0.9-31 % off 1/sd²) and the diagnostic with the exact prior Hessian substituted (9/9 within the
  rule) beside it.
- 2026-12-28, rest_settle reference rule and the one method, **owner decision** after the reference run (301
  models): (a) the clause "no farther than fixed_point" counts only differences beyond rounding noise: a method
  fails it when its distance to the reference exceeds fixed_point's by more than 0.01 of the bound
  (1e-4 tol + 1e-12|y|); the bound against the reference is unchanged and decisive. (b) `newton` becomes the single
  rest_settle method once its cost is measured on an invented large model with many initial-assignment targets
  (at least as large as methylation_chain: ≥ 1000 states, ≥ 100 targets) against fixed_point, median of 5 on a
  pinned CPU; if it is slower beyond the measurement's spread the owner decides. Then fixed_point and anderson are
  removed and G1 is rerun on newton (pass/fail/not run as usual).
- 2026-12-28, rest_settle, **owner decision** after the large-model timing (invented 1000-state model, arthur,
  median of 5, spread < 1 %: newton 1.8-3.6x slower than fixed_point with 900 weakly coupled targets, 3x faster with
  strong coupling, fixed_point failing with 900 strongly coupled targets): `newton` stays the one method; its linear
  step becomes Jacobian-free Krylov (GMRES on directional derivatives, one sensitivity solve per Krylov iteration,
  no dense targets x targets LU). Checks before the other methods are removed: the reference rule above (bound
  decisive; "no farther" beyond 0.01 of the bound) on the 301 models; the same timing grid (100/900 targets, weak
  and strong, 1 and 8 lanes, plus a 1060-state repeat) not slower than fixed_point beyond the spread where
  fixed_point succeeds. Then fixed_point and anderson are removed and G1 is rerun.
- 2026-12-28, **bifurcation analysis (`pkt-bif`, generic core)**, owner decisions on `docs/BIFURCATION_DESIGN.md`:
  own crate on the core's tapes, conservation reduction and faer; bifurcata-rs (MIT) a reading reference for phases
  1-2 (porting decided at phase 3); BifurcationKit.jl ("bifurcation.jl") 0.5.6 pinned in a gates Julia environment
  as the external reference; **models with events are allowed** (equilibria per event regime with trigger crossings
  located as special points and the event assignments applied; periodic orbits through events as multi-segment
  hybrid boundary-value problems); all phases 0-3 built now in parallel. Defaults chosen with the design's
  "better mathematically, one method" rule (owner may change): exact nested tangents for every normal-form
  coefficient (no finite differences); Floquet multipliers from the periodic Schur form; collocation only for
  periodic orbits; the structural multistationarity pre-check (deficiency, injectivity) included in phase 2. Checks
  fixed before code (design section 7.2): the analytic model suite with closed forms (special-point location 1e-8
  relative to the parameter scale; normal-form coefficients 1e-6 relative with the same sign, after the convention
  is fixed per coefficient; branch points on a closed-form curve 1e-8; cycle radius and period 1e-8 on the Hopf
  normal form; Floquet multipliers 1e-8); against BifurcationKit 1e-6 relative on located points with both located
  at their tightest setting, and equal kinds and number of special points; event models: trigger-crossing points
  against closed forms at 1e-8 and hybrid cycles against an analytic piecewise-linear oscillator at 1e-8; every
  check with a deliberately broken control that must fail.
- 2026-12-28, R1, **owner decisions** after the R1 run: (a) the core keeps its newer Unicode tables; the unicode check
  compares escaping only on code points assigned in both the reference's Unicode version (16.0.0) and the core's,
  and lists the rest as differing with the cause (unassigned in the reference), not as fail; (b) a render that
  raises leaves no partial renderer state (the core resets on error); the invented-documents check judges
  byte-equality on every output not preceded by a raised error in the same renderer, and lists those that are
  (2 of 39449 in the first run) as differing with the cause. Both runs of the first rule stay recorded as fail.
- 2026-12-28, bifurcation, **owner decision replacing the "own crate" part of the bullet above**: use bifurcata-rs
  (MIT, github.com/sys-bio/bifurcata-rs) in one core crate, `pkt-bif`: its source is brought into the crate (it is
  git-only, so it cannot be a crates.io dependency) with its MIT notice kept in the crate and recorded in
  `docs/LICENCES.md` as derived code, adapted to the core (no process-wide `faer::set_global_parallelism`; exact
  derivatives from the core's tapes where the core provides them, its finite differences kept only as an option;
  models compiled by the core, SBML through `pkt-sbml`). Events, references (closed forms decisive,
  BifurcationKit.jl 0.5.6 in a gates environment) and the tolerances of the bullet above are unchanged; bifurcata-rs's
  own tests must keep passing after the adaptation.
- 2026-12-28, X3, **owner decision** on XML entity declarations (rule 1008): the core matches libSBML 5.22 built
  with expat 2.7.4 — internal entities are expanded as expat expands them, under expat's amplification limit
  (factor 100 above its 8 MiB activation threshold); on a breach the core reports what libSBML reports (id 0 at
  expat's position); 1008 only where expat raises it. External entities are never fetched. Checks: fixtures with
  entities nested 1, 3, 5 levels (10, 1000, 100000 characters) read with libSBML's verdicts, and a 10^7-character
  expansion reports the breach as libSBML does, with time and memory bounded (measured).
- 2026-12-28, bifurcation, **owner decision** on the BifurcationKit codimension-2 points (trial run: cusp and
  cat_fold differ by 322× and 1550× the 1e-6 bound, cat_hopf stops in BifurcationKit): BifurcationKit is rerun with
  its own codimension-2 refinement switched on (settings fixed in `gates/bif_reference.jl` before the rerun, never
  tuned to the comparison). Where an exact or published value exists (the cusp at (0,0) exactly; MatCont's
  catalytic cusp point), both tools are judged against it at 1e-6 and the result lists both distances. What still
  differs stays **fail** with its cause; a BifurcationKit stop stays **not run**. The tolerance is unchanged.
- 2026-12-28, B3 batched simulation (`Model.scan`, `run_scenarios`), fixed before any B3 measurement; full text in
  `docs/B3_ACCEPTANCE_PROPOSAL.md` at `7745709` (accepted as written). Script `gates/b3_scan.py`, result
  `gates/results/b3_scan.json`.
  - E: with per-lane step control every sample equals `Model.simulate` of that sample alone bit for bit (values and
    failure text) for lanes 1/2/4/8 and threads 1/2/4/8, with and without per-sample changes, on every G1
    default-start job and every invented fixture; `run_scenarios` jobs equal their run alone bit for bit; reductions,
    pooled values and quantiles without kept trajectories equal those with them; existing goldens unchanged.
  - G5 through the scan: per-lane compositions (4 in order, 4 reversed, 2 and 8 shuffled, seed 20261225) bitwise
    equal to the set alone; shared step control recorded against G1's rule, not judged beyond G5.
  - N against sbmlsim `Scan` on the G1 jobs' 101 sets, common timed changes and per-sample timed changes, both at
    rtol 1e-10 / atol 1e-12: G1's rule `max_t |core - ref| <= 1e-6 max_t |ref| + 1e-12`; one-sided failure = fail;
    a mechanism without a plain constant to change is not run with the reason.
  - Cancel and progress: cancel before batch 0/1/middle/last raises `Cancelled` with no partial result (threads 1
    and 4, also `run_scenarios`); progress once per batch, strictly increasing, last = total; callbacks change no bits.
- 2026-12-28, B4 trajectory sensitivities, design rows, bands (`Model.sensitivities`, `Model.design_rows`,
  `delta_band`, `percentile_band`, `Problem.laplace_draws`), fixed before any B4 measurement; full text in
  `docs/B4_ACCEPTANCE_PROPOSAL.md` at `9a35246` (accepted as written). Script `gates/b4_sens.py`, result
  `gates/results/b4_sens.json`. Cases: the 25 G1 mechanisms at their start set, every estimated constant
  (methylation_chain: the first 8 in id order, fixed now for run time and stated in the result), each without and
  with one timed change at output index 7.
  - N1/N2: trajectory and design-row columns (log parameters, fold change, log values) under G2's rule
    `||J_core[:,j] - J_fd[:,j]||_2 <= 1e-5 max(||J_fd[:,j]||_2, 1e-12)` against converged central differences of
    `Model.simulate` at rtol 1e-13 / atol 1e-16 (halving to 1e-7 agreement, owner's FD-noise rule); not converged = fail.
  - E3: `sensitivities` values = `Model.simulate` bit for bit; `design_rows` values within 1e-12 rel of NumPy's.
  - E4: without timed changes the existing derivative bits are unchanged (workspace tests, `Problem.jacobian`).
  - N5: bands against PhosKinTime v0.7.4 `sim/bands.py` on the same inputs, levels 0.68/0.9/0.95, log and linear:
    1e-6 rel, NaN at the same places.
  - N6: `fisher_summary` scores against the current roadrunner central differences (h = 1e-4 and h/2, rtol 1e-12):
    rank equal and each score within max(2 |S_h - S_{h/2}| score difference, 1e-6 rel).
  - E7: `laplace_draws` same seed same bits for every thread count, bounded draws inside bounds, `tried >= n`.
- 2026-12-28, **owner decisions** after protocol defects found on one-model trials (trials recorded as superseded):
  - B3 N(a): the constant given the common timed change is left out of the draw columns on both sides (it keeps its
    model value in every sample), because sbmlsim lets a draw value override a timed change of the same target;
    PhosKinTime's `run_gp_bands` keeps draws and perturbations on separate constants. Tolerance and N(b) unchanged.
  - B4 N6: per mechanism the parameters are those the rows depend on (a nonzero core or FD column); singular values
    are compared only above `rank_tol · σ1`; `log_det_F` and `sd_ln` only when F has full rank, otherwise both sides
    must be -inf / inf. The bound is unchanged.
  - X3 `fbc to cobra`: matches libSBML — content COBRA (SBML L2V1) cannot hold is dropped as libSBML drops it
    (sboTerm/metaid on fbc elements, the replaced kinetic law, objectives COBRA cannot express), an exception to
    "refuse, never lose" for this converter only; the core returns the list of what was dropped. The gate judges
    output equal to libSBML's.
- 2026-12-28, R-PB, **owner decisions**:
  - Pre-equilibration stability: a state alone in its block whose rate is identically zero (proved by zero
    propagation through the value tapes from the initial states) is left out of the "every eigenvalue negative"
    check, in pre-equilibration only (Raimundez). Accumulators fed by a decaying input, self-reading unstable states
    and derivatives with respect to the zero that makes the state neutral stay refused
    (`crates/pkt-sim/tests/preequilibration_neutral.rs`).
  - Borghans stays **differs**: the default KenCarp5 at rtol 1e-10 is 1.95 of the bound from the reference (the
    core's own integration error; it converges with tolerance, 0.025 at 1e-12, and the other core methods pass at
    1e-10). No rule change.
- 2026-12-28, X3 `fbc to cobra`, **owner decision** (amends the two bullets above on this converter): the converter's
  departures from libSBML are accepted as intended, because they keep what libSBML loses or writes invalidly. The
  gate counts them as `known departure`, by name; anything else that differs stays `differing`, and a converted
  output that adds a libSBML error to its source's is never a known departure:
  - `fbc version 2 bounds kept`: libSBML writes LOWER_BOUND INF and UPPER_BOUND without a value where fbc version 1
    flux bounds do not set them; the core writes the bounds, -INF and INF where there are none.
  - `fbc version 3 content converted (integer charges)`: libSBML disables only fbc versions 1 and 2 and leaves a
    version 3 model's fbc content in the Level 2 document; the core converts it, charges as integers. (There is no
    libSBML conversion to compare the content with: the check is that the core's output has no fbc namespace and
    adds no libSBML error.)
  - `FLUX_VALUE without units, species notes added to`: libSBML declares FLUX_VALUE dimensionless (every Level 2 law
    then breaks 10541) and writes over a species' notes.
  - `comp or layout refused by name`: libSBML writes the Level 3 comp or layout elements into the Level 2 document.
  - `core refuses where libSBML's output is invalid` (added by the owner the same day): libSBML's conversion has
    errors its source lacks, and the core refuses the document.
- 2026-12-28, B4, **owner decision**: the design rows of checks N2, E3 and N6 come from the first 5 state selections
  whose value at t = 0 in the start set is positive (where the fold change to t = 0 is defined); tolerances
  unchanged. The run with the rows as first written is kept and recorded as superseded.
- 2026-12-28, **B9 browser engine** (owner 2026-12-28: the proposal of `docs/B9_ACCEPTANCE_PROPOSAL.md` and all its
  extras), written before any B9 code of this increment and before any B9 measurement. No tolerance of G1-G5 or of
  the A2 text changes. APIs under test: `crates/pkt-wasm` (`simulate`, `scan`, `quantiles`, `steadyState`) and the
  JavaScript host `web/host` (`createRuntime`, `instantiate`, `simulate`, `scan`, `steadyState`, `cancel`).
  Script `gates/b9_browser.py`, result `gates/results/b9_browser.json`.

  Reference:

  The native core built from the same commit, through the Python bindings (`Model.simulate`, `Model.scan`,
  `Model.steady_state`), so that the reference does not pass through pkt-wasm's own request layer. Native runs both the
  default (SIMD) and `PKTCORE_PORTABLE=1` builds. Node (version recorded) runs the wasm builds `simd128` and `scalar`.

  Cases: the G1 conformance jobs and the G1 default-start draws (as A2), plus scans over invented and G1 models with
  common and per-sample timed changes, a failing sample, every reduction and pooled value, and quantiles; steady states
  at default and perturbed constants, with a guess, and a case that is not accepted. Lanes 2, 4 and 8. No data in git.

  Step control (added before any measurement, after the shared default returned): trajectories and scans are checked
  both at the core's default (`shared`, not named in the request; the native reference batches the same sets together,
  `Model.simulate_batch` and `Model.scan` at the same lanes) and with `step_control="per_lane"`. E2 and E3 at shared
  step control keep the lane count fixed.

  Checks:

  - **E1 wasm = native, per sample**: trajectories, reductions, pooled values, quantiles, the failed set and, for
    steady states, `y`, `accepted`, `status`, `max_abs_rate`, `steps`: **bit for bit** against native portable, for both
    wasm builds (the rule of the 2026-12-27 libm decision, extended to the B9 calls). Failure *messages* are compared as
    "failed or not", not as text. NaN equals NaN.
  - **E2 workers**: `web/host` with 1, 2, 4 and 8 workers, and the in-thread fallback, gives the same bits, per-lane
    step control. Shared step control is compared at a fixed lane count only.
  - **E3 chunking**: a scan's bits do not depend on the chunk size (multiples of the lane count).
  - **E4 cancel and progress**: `progress(done, total)` has strictly increasing `done` ending at `total`; a cancel (from
    `progress`, from an `AbortSignal`, and `cancel()` while a chunk runs) rejects with `AbortError`, delivers no result,
    and the next call on the same runtime gives the bits of an uncancelled one.
  - **E5 isolation**: the static server sends COOP `same-origin`, COEP `require-corp`, CORP `same-origin`; in a
    headless browser `crossOriginIsolated` is true, the pool runs, the OPFS store returns the bytes written, and a
    server without the headers takes the in-thread fallback with the same bits. Run in a real Chromium (Firefox
    as well where its build is available) under a test-only Playwright driver (approved 2026-12-28).
  - **N** (A2, unchanged): against native default builds, G1's rule.
  - **Speed**: wall time of one scan (size fixed in the gate script) against native, per worker count: reported as
    measured, no threshold.
  - **E6 extras** (approved with the proposal): Playwright is a development dependency only, never in the wheel or
    the bundle; `coi-serviceworker` (MIT, vendored with its header) gives `crossOriginIsolated` true in the headless
    browser on a server without the headers; the Python wheel holds `web/` (host, server, service worker) and the Node
    runner, checked in the installed files.
  - **E7 fit in the browser**: the core's fit (default solver and `ptrf`, the native defaults) through `pkt-wasm`
    and the JavaScript host, with progress and cancel: on one small G3 data set (never in git) the fitted
    parameters, costs, statuses and iteration and evaluation counts of every start are bit for bit those of the
    native portable build. A difference is reported with its cause; it is not a pass.
- 2026-12-28, B3 check N, **owner 2026-12-28** (decision 8; a reference protocol change only, written before the
  rerun): the sbmlsim `Scan` reference of B3 N runs at **rtol 1e-12** / atol 1e-12 (was rtol 1e-10). The core's scans
  stay at rtol 1e-10 / atol 1e-12, and the rule `max_t |core - ref| <= 1e-6 max_t |ref| + 1e-12` is unchanged. The run
  against the 1e-10 reference (24 of 25) stays on record.

## B8 global sensitivity (fixed before measuring)

**Owner approval 2026-12-28** (decision 9, all): the tolerances below; PhosKinTime's `local_optimization=True` without `optimal_trajectories` optimises nothing, the core matches by default and optimises only with `candidates=`; a failed sample gives NaN and PhosKinTime's call site checks `failed` and keeps aborting; each mechanism is capped at its first 8 varying constants. Moved here from `docs/B8_ACCEPTANCE_PROPOSAL.md` before the full gate was run.

### What PhosKinTime does today (v0.7.4, read only)

- `uncertainty/sensitivity.py`: Morris only. `SALib.sample.morris.sample(N, num_levels, local_optimization=True,
  seed)`, one simulation per point, `_compute_scalar_metric` of the pooled fold changes, `SALib.analyze.morris`
  (95 %). `local_optimization=True` has **no effect** there: SALib optimises only when `optimal_trajectories` is
  given, and PhosKinTime does not give it.
- `sim/sensitivity.py`: sbmlsim designs (`morris`, `sobol`, `fast`, `lhs`, `random`, `local`, `population`) and
  indices (`morris`, `sobol`, `fast`, `local`); the estimators are SALib's. `analysis/temporal_sensitivity.py`:
  sbmlsim Sobol, per time point.

Reference: SALib (and, for `local`, sbmlsim) of `.ref-env-074`. SALib is a test reference only, not a dependency.

### Noise and random streams

The core's random streams are not numpy's or sbmlsim's, so nothing drawn from a seed is compared across the two.
Every comparison is on the same numbers: the gate passes designs, outputs, FAST phases and bootstrap resample indices
(made with numpy, in the reference's own order of draws) into the core. So no Monte-Carlo error enters a comparison.
Seeded bootstrap intervals of the core are not compared with seeded SALib intervals.

### Checks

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

### Cases

The G1 default-start jobs (`runs/g1_12_def/<mechanism>/job.json`), read in place. Parameters: the constants whose
value differs between a job's 101 sets (the first 8 in model order, fixed now for run time and stated in the result);
box: each column's [min, max] over those sets, log-uniform when min > 0, else uniform. Outputs: the job's state
selections on its times. Morris: 10 trajectories, 4 levels. Sobol: base sample 64, second order. FAST: 65 points per
parameter, M = 4. Seed 20261228; 100 resamples; level 0.95. A mechanism with no varying constant is `not run`.

Script `gates/b8_gsa.py`, result `gates/results/b8_gsa.json` (ids, counts, worst fractions of a bound; no paths,
parameter names or values). Command: `.ref-env-074/bin/python -I gates/b8_gsa.py --g1 runs/g1_12_def`.

### Not in this proposal

- Speed: no timing claim.
- Sobol-sequence scrambling, LHS, random draws: distributional properties are unit tests, not gate checks.
- Statistical accuracy of the indices (analytic Ishigami / linear functions): unit tests.

## B2 steady state (fixed before measuring)

**Owner approval 2026-12-28** (decision 10, all): the checks and tolerances below, and the four behaviours: `max_time` limits the search's pseudo-time; a converged but refused state is `converged` with `accepted = False`; `rest_report` evaluates initial assignments from `y`; `wall_time` is refused on wasm32, and past it the stability check is skipped (`stability_checked = False`). Moved here from `docs/B2_ACCEPTANCE_PROPOSAL.md` before the gate was run.

### Delivered

- Rust: `Compiled::steady_state_at` (rest state from a guess, with limits) and `Compiled::rest_report`.
- Python: `Model.steady_state(t0, guess=None, *, constants=None, tol=1e-8, max_time=None, wall_time=None, cancel=None)`
  and `Model.rest_report(t, y, *, constants=None)`.
- Method: the existing rest search (pseudo-transient continuation, ROS2 fallback, `rest_settle` "newton"), unchanged.
  With no limit and no cancel the states are those of the model's steady-state start, bit for bit.
- Limits, tested between iterations (the call stops within one iteration of a limit):
  - `max_time`: on the accepted **pseudo-time** of the search (the sum of its accepted steps), not a simulated time.
    PhosKinTime's limit is on simulated minutes; the two do not correspond one to one.
  - `wall_time`: seconds, one budget for the search and the stability check (past it the check is skipped and
    reported, as PhosKinTime does).
  - `cancel`: raises `Cancelled`; no result.
- `status`: `converged` (every rate within its bound), `max_time`, `wall_time`, `failed`. `accepted` is separate:
  converged, no state below `-tol`, and every checked eigenvalue negative. `y` is None unless accepted.
- The acceptance's rounding floor is reported (`rounding_floor`).
- `rest_report`: `max_abs_rate`, `min_state`, `max_real_eigenvalue` (conservation-reduced; None where skipped),
  `eigenvalues` (which system, or why skipped). Initial assignments that set constants are evaluated from `y`, as the
  rest search's acceptance does.

### Checks

Reference: PhosKinTime v0.7.4 (read-only) with libroadrunner, in `.ref-env-074`. sbmlsim has no part in
PhosKinTime's steady state.

| Check | Cases | Pass |
|---|---|---|
| B2-1 G1 `steady_state_all` | as `ACCEPTANCE.md` (25 mechanisms, start + 100 draws, `simulation+newton`) | unchanged: `max_t \|core - ref\| <= 1e-6 max_t \|ref\| + 1e-10` |
| B2-2 one-point rest states | the same mechanisms and draws: `Model.steady_state` from PhosKinTime's data-built state against PhosKinTime's rest state | same rule, per state; reference draws without an accepted rest state excluded and counted |
| B2-3 status mapping | invented closed-form models: relaxing; slow with `max_time` far below the relaxation; `wall_time` far below the solve; no rest state; unstable rest state | status and `accepted` as expected, exactly; `max_time` / `wall_time` also the status PhosKinTime gives on the same model |
| B2-4 `rest_report` | the gate mechanisms at the data-built state and at the reference's rest state | `max_abs_rate`, `min_state`: `\|core - ref\| <= 1e-6 \|ref\| + 1e-10`; `max_real_eigenvalue`: `\|core - ref\| <= 1e-5 \|ref\| + 1e-10` |

The eigenvalue tolerance is the Jacobian rule's 1e-5: PhosKinTime's Jacobian is a central difference of step 1e-6,
so 1e-6 would test its differencing error.

- 2026-12-28, B8 N5, **owner 2026-12-28, rule change** (made after the first run had shown a fail; relayed by the
  coordinator, written before re-judging): an output whose spread (max - min) of the reference's value over the design
  is within G1's agreement bound, `1e-6 max|ref of that output over its whole trajectory, all design points| + 1e-10`,
  is not compared (its indices are noise; for the two norm outputs the output itself is that maximum's scope), and is
  listed in the result file. The earlier exclusion (varies by less than 1e-6 relative) stays; no bound changes. Shown
  by: drug_inhibitor, one last-time value decayed to 4.6e-9 of its peak, whose spread 1.4e-11 equals the
  core-reference difference (Sobol S1 -0.26 vs 0.71), N3 passing on the same points. The first verdict stays on record.
- 2026-12-28, B8 N3 reference, **owner 2026-12-28** (a reference protocol change only, made after the first run had
  shown a fail, relayed by the coordinator, written before the rerun): the sbmlsim `Scan` reference of B8 N3 (and the
  same reference outputs in N5) runs at **rtol 1e-12 / atol 1e-14** (was `sim.run.TOLERANCES`, 1e-10 / 1e-12). The
  core and the bounds are unchanged. N3 is rerun on two_site_groups only (1 Morris point 3.45x and 1 FAST point 2.9x the
  bound at the old reference; the first verdict stays on record); the mechanisms that passed keep their records, made at
  the old reference.
  Superseded the same day, before the gate was recorded: N3 and N5 were rerun on all 25 mechanisms at rtol 1e-12 /
  atol 1e-14, so the record carries one reference setting. First verdicts: `gates/results/b8_gsa_first_run.json`.

- 2026-12-29, B2-4, **owner 2026-12-29, reference change** (made after the first run had shown a fail; relayed by the
  coordinator, written before re-judging). The core's output and every bound are unchanged.
  1. `max_real_eigenvalue` reference: the eigenvalues of an exact Jacobian computed independently of the core
     (`sympy` differentiation of the exported SBML's equations, `mpmath` evaluation and eigenvalues). PhosKinTime's
     central-difference values are kept as a cross-check only.
  2. Reduced space: the known conservation zero modes (left null space of the SBML stoichiometry) are removed from
     the reference too.
  3. methylation_chain's eigenvalue is **not run** (the reference skips more than 1000 states).
  4. The suspected cause on site_weighted_activity (`rest_report` evaluates initial assignments from `y`, approved
     behaviour 2026-12-28) is verified first. If confirmed, the reference is put in the same initial-assignment state
     (assigned constants evaluated from `y`) before comparing, for rates and eigenvalues.
  The first verdict stays on record in `gates/results/b2_steady_first_run.json`.
- 2026-12-29, **owner decision 38**: a gate whose only not-run cases are SBML Test Suite cases tagged
  `RandomEventExecution` (stochastic by the SBML specification) is **pass**, those cases listed as not run with their
  tag; any other not-run case keeps the gate at not run. No tolerance changed.
- 2026-12-28, B4, **owner decision** (owner 2026-12-28), written before the full run: in the design-row checks (N2,
  the design rows of E3, and N6) a column the core gives as exactly 0 passes **only** when the parameter is
  structurally absent from the rows' outputs: not in `Model.dependencies(outputs)`, the backwards closure over the
  model's formulas (reactions, assignments, initial assignments, rate rules, events with their triggers, observables;
  states of a reaction linked under a rest-state start). Noise of the finite difference never makes a column pass:
  every other column, exact-0 ones without the proof included, is judged by the FD rule above, and an absent
  parameter's column that is not exactly 0 too. N6 leaves the structurally-zero columns out of the parameters the rows
  depend on. The result counts `structural_zero` and `fd_judged` columns and lists the structural ones by column index.
  Trajectory columns (N1), tolerances and everything else are unchanged.
- 2026-12-28, B4, finite-difference protocol of the design-row columns (*provisional* until the owner confirms;
  written before the full run): the first step in ln θ is `1e-3 max(|ln θ|, 1)` instead of
  `1e-3 max(|ln θ|, 1e-3)`, which started at 1e-6 for θ near 1 (step noise above the agreement from the first
  halving, found on a two-mechanism trial). Halvings, agreement, noise limit and the bound are unchanged.
- 2026-12-28, B4, reference of the residual design-row columns (owner 2026-12-28), written before it was measured: a
  design-row column that fails the finite-difference rule above (not converged, or outside the bound) is judged once
  more, by the same rule with the same tolerances, against a more accurate reference that uses `Model.simulate`
  only: Richardson-extrapolated central differences `R(h) = (4 D(h/2) - D(h)) / 3` in ln θ, solves at rtol 1e-14 /
  atol 1e-18, first step `h = 64e-3 max(|ln θ|, 1)`, halved (at most 20 times) until two successive `R` agree
  (1e-7; noise rule 1e-6), bound `1e-5 max(||R||, 1e-12)`. The result counts these columns (`richardson_judged`).
- 2026-12-28, B4 N6, reference defect (*provisional* until the owner confirms; found on a two-mechanism trial, written
  before the full run): the roadrunner central differences set each parameter as its initial value (`init(id)`) and
  `resetAll`, so that initial assignments reading it are evaluated again, as in the core, `Model.simulate` and
  PhosKinTime's own reset of such models. The earlier `setValue` + `reset` kept the start set's assigned values and so
  differentiated another model (derivative 5.3 where the model's is 0). Step, solver tolerances and the score rule are
  unchanged.
- 2026-12-28, B4, two amendments (owner 2026-12-28), written before they were measured; bounds unchanged.
  - N2: a design-row column that also fails against the Richardson reference is judged against a high-precision
    forward-mode derivative that does not use the core (`gates/b4_exact.py`): the model document's formulas at the
    same binary64 θ, states and their d / d ln θ integrated together in mpmath (30 digits, adaptive Dormand-Prince
    5(4), stopping at every breakpoint and timed change), the column taken from the run at local tolerance 1e-12 and
    accepted as a reference when it differs from the run at 1e-10 by at most `1e-7 max(||column||, 1e-12)`. The rule
    `||J_core - R|| <= 1e-5 max(||R||, 1e-12)` is as before. A model the evaluator does not support (events,
    rest-state start) keeps the FD verdict. The result counts `exact_judged`.
  - N6: at deficient rank (of the reference) a matching rank passes and the core's `log_det_F = -inf` with every
    `sd_ln = inf` is correct, whatever the reference's noise makes of them; `log_det_F` and `sd_ln` are compared only
    at full rank.
- 2026-12-28, B4 N6, reference precision and deficient rank (owner 2026-12-28), written before they were measured.
  - The roadrunner differences are taken at three solver tolerances: rtol / atol 1e-12 / 1e-14, 1e-13 / 1e-16 and
    1e-14 / 1e-18. The reference score is that of the tightest at the step h = 1e-4. Its error estimate is the larger
    of its step difference (h against h/2) and its difference from the middle tolerance (h). The bound is as before,
    `max(2 error estimate, 1e-6 rel)`. The result also counts the scores that would fail with the step difference
    alone (`fail_step_estimate_only`).
  - At deficient rank only the rank is compared (with the singular values above `rank_tol sigma_1`, as before);
    `log_det_F` and `sd_ln` are compared at full rank only, and nothing is asked of them at deficient rank on either
    side. This replaces the `-inf` / `inf` clauses above.
- 2026-12-28, B4 N2, roundoff allowance (owner 2026-12-28, **tolerance change**), written before re-judging: a
  design-row column also passes if in every row `|core - reference| <= 64 eps max_k |J_core[row, k]|` (eps = 2^-52,
  the largest sensitivity of that row over all columns of the mechanism's design matrix, same case), whatever the
  reference of that column is, provided the reference converged. It applies to every design-row column; the bound
  `1e-5 max(||reference||, 1e-12)` is otherwise unchanged. Reason: a derivative that is exactly 0 (independence at
  the parameter point) comes out of double arithmetic at about 1e-16, above the floor's 1e-17. The result counts the
  columns that pass by the allowance only (`roundoff_allowance`).
- 2026-12-28, B4 N2, roundoff allowance scale (owner 2026-12-28, **tolerance change**), written before re-judging;
  replaces the row scale of the bullet above: a design-row column also passes if every entry has
  `|core - reference| <= 64 eps max |J_core|`, the maximum over the whole design matrix of that mechanism and case.
  Reason: a row that is constant in time holds roundoff only, so its own largest sensitivity is no scale.

## Differential evolution (owner decision 2026-12-29, written before measuring)

`Optimizer::De` (opt-in; the default stays ptrf) against the differential evolution of sbmlsim-core 0.99.0, run through
sbmlsim 0.84.0 in `.ref-env-074` with its fit defaults: best1bin, updating deferred, population 5 per parameter,
recombination 0.7, mutation dithered in [0.5, 1), tol 0.01, atol 0, at most 1000 generations, least-squares polish.
The core runs with the same settings. Problems (invented, PEtab, read by both; data with a fixed deterministic
perturbation, so that the optimum's cost is not 0):

- **chain8**: a linear chain of 8 species, 8 rates on log10, all species observed;
- **cascade24**: a cascade of 8 activation-deactivation units, 24 parameters on log10, all units observed.

10 runs of each engine per problem (seed 1, runs 0 to 9). Both engines' optima are evaluated by the core at rtol 1e-10,
atol 1e-12 (one evaluator for both).

- **pass** per problem: the core's best cost <= sbmlsim's best cost x (1 + 1e-6), and the core's median cost <=
  sbmlsim's median cost x (1 + 1e-6);
- **pass** thread invariance: the core's 10 runs (x, cost, evaluations, status) bit-identical on 1, 8 and 16 threads.

Script `gates/de_gate.py`, result `gates/results/de_gate.json`.

## PEtab v1 to v2 writer (gate PW, written before measuring)

`pkt_sbml::petab_v1_to_v2` (C ABI and nanobind `petab_v1_to_v2`) against `petab.v2.petab1to2` of the `petab` 0.11.0
library in `.ref-env-074` (validation on, `reparametrize="none"`, as `sbmlsim.fit.petab_v2.conversion.convert_v1`
calls it), on invented PEtab v1 problems that the reference accepts.

- **E files**: the same set of files; model files byte for byte; YAML files equal once parsed; every table has the
  same columns in the same order and the same rows in the same order. A cell is equal when its text is the same, or
  when both are numbers within 1e-15 relative (the reference's `numpy` `exp`/`log` may differ from the C library's
  in the last bit). No other difference is allowed. Byte-identical tables are counted, not required.
- **E lint and read**: the reference's v2 reader loads the core's output and `petab.v2.lint_problem` reports no
  error; the core's v2 import gives the same problem document from the core's output as from the reference's (the
  `source` record aside), for the problems it can express.
- **E objective**: for the problems whose priors the conversion preserves (none, or normal priors on linear
  parameters on every estimated one), the core's nll and residuals at the same linear parameter values from the v1
  problem and from the converted v2 problem agree within 1e-12 relative (of max(1, |value|)); the number that agree
  bit for bit is recorded.
- **E refusals**: each invented input the reference refuses is refused by the core, which writes nothing.

Script `gates/petab_v2_writer.py`, result `gates/results/petab_v2_writer.json`.

## Adjoint gradients with events (issue #9, 2026-12-30, written before measuring)

No tolerance of any earlier section changes. Replaces, for gradients only, the refusals in the scope of the state
event and delay sections (forward sensitivities and delays stay refused). `Compiled::gradient` accepts models with events (time events whose times
may depend on parameters; state events with one-comparison triggers, priorities, cascades, `persistent`,
`useValuesFromTriggerTime`). It refuses event delays and `delay()`, state triggers that are not one comparison, events
that assign constants, and two trigger times at one instant with different derivatives; steady-state and
pre-equilibrated starts stay refused.

- **Rule** (G2's Jacobian rule applied to the gradient as one column, as R-PB):
  `||g_adj - g_ref||_2 <= 1e-5 max(||g_ref||_2, 1e-12)`, `g` = dL / d(all constants) of a weighted least-squares loss
  on the outputs.
- **Reference 1, finite differences** (every model): Richardson-extrapolated central differences
  `R(h) = (4 D(h/2) - D(h)) / 3`, solves at rtol 1e-13 / atol 1e-15, first step `h = 1e-3 max(|theta|, 1e-3)`, halved
  (at most 20 times) until two successive `R` columns agree to 1e-7 relative; else the column with the smallest change,
  if that change is <= 1e-6; else not converged (a fail).
- **Reference 2, forward sensitivities** (only models they accept: time events with parameter-independent times): the
  same rule, `g_ref` = J^T dL/dy.
- **Cases** (invented): at least five models, covering a fixed-time state jump, a fixed-time discrete switch, a
  parameter-dependent event time, a state event, a state event with a parameter-dependent threshold switching a
  discrete variable, and priorities with a cascade. Each case with the discrete (all, every, bisection),
  interpolated and backsolve adjoints; adjoint runs at rtol 1e-11 / atol 1e-13. A backsolve failure caused by the
  backward integration of the states itself is reported, not hidden.
- Command: `PKT_GATE_OUT=$PWD/gates/results/adjoint_events.json cargo test --release -p pkt-sim --test adjoint_events`.

## Algebraic rules: index-1 DAE (issue #3, 2026-12-30, written before measuring)

No tolerance of any earlier section changes. Replaces, for simulation with `radau5` and `bdf`, the reader's refusal
"algebraic rule". KenCarp5, the other Runge-Kutta methods and LSODA refuse a model with algebraic rules by name, as
do sensitivities, adjoints, steady states, pre-equilibration and continuation. The reader refuses a rule that the
bipartite matching of rules to undetermined variables leaves without a variable (overdetermined, or index above 1).

- **Cases**: every SBML Test Suite 3.5.0 semantic case whose `.m` file names the tag `AlgebraicRule`, every SBML file
  of the case (all levels and versions).
- **Rule** (the Test Suite's own, as `against_suite` of the reader gate): for every variable of the settings file and
  every row, `|got - expected| <= absolute + relative * |expected|` with the case's `absolute` and `relative`; equal
  values and NaN against NaN pass. A species named under `amount` / `concentration` is converted with its
  compartment's size where the model's symbol is the other one.
- **Runs**: the Rust reader's core model, `pktcore-run`, one lane, rtol 1e-10, atol 1e-14, once with `bdf` and once
  with `radau5`.
- **Verdict**, per method: `pass` if every file of every case is read, run and passes; `fail` if any run fails or
  differs; otherwise `not run`, with every file not run listed with its reason (the reader's or the engine's
  refusal). A file the case does not have is not a file.

Script `gates/dae_algebraic.py`, result `gates/results/dae_algebraic.json`.

## Gradients from steady-state starts and multistep forward sensitivities (issue #9, 2026-12-30, written before measuring)

No tolerance of any earlier section changes. Replaces these refusals: adjoint gradients from a steady-state start and
from a pre-equilibrated start; forward sensitivities under BDF with timed changes or a given start state; forward
sensitivities under LSODA. Rest state y*(p): f(y*, p) = 0 on the conservation-reduced blocks, so
dy*/dp = dy0/dp - Z (Z^T J Z)^{-1} Z^T (df/dp + J dy0/dp) (implicit function theorem; Z the range of the block's
stoichiometry, as the rest search). A singular reduced Jacobian is refused by name. Still refused: forward
sensitivities under Radau5, forward sensitivities of a constant the pre-equilibration overrides, what the events
section refuses.

- **Rule** (G2's Jacobian rule, 1e-5 relative): adjoint gradients as one column,
  `||g - g_ref||_2 <= 1e-5 max(||g_ref||_2, 1e-12)`; forward sensitivities per constant's column of all outputs at
  all times, `||J[:,j] - R[:,j]||_2 <= 1e-5 max(||R[:,j]||_2, 1e-12)`.
- **Finite differences**: Richardson-extrapolated central differences `R(h) = (4 D(h/2) - D(h)) / 3`, KenCarp5 solves
  at rtol 1e-13 / atol 1e-15, rest states at tol 1e-12, first step `h = 1e-3 max(|theta|, 1e-3)`, halved (at most 20
  times) until two successive `R` columns agree to 1e-7 relative; else the column with the smallest change, if that
  change is <= 1e-6; else not converged (a fail).
- **S, rest starts** (at least five invented models, covering: a model's own steady-state start without and with
  conservation laws, block-to-block dependence, initial assignments to constants read at the rest state,
  pre-equilibration without and with conservation laws, and events after t0): each case
  S1 adjoint (discrete all / every / bisection, interpolated, backsolve; rtol 1e-11 / atol 1e-13) against finite
  differences of the rest-start run;
  S2 the same adjoints against forward sensitivities (`g_ref = J^T dL/dy`, forward at rtol 1e-11 / atol 1e-13);
  S3 the discrete adjoint against finite differences of a long simulation to rest: the model without the
  steady-state start, simulated from its initial values (under the pre-equilibration's constants) until time `T` (at
  least 40 slowest time constants), and the run started from that state (`y0`, state mode). Independent of the rest
  search and of the implicit function theorem.
- **M, multistep forward sensitivities** (at least five invented models, covering: a plain stiff nonlinear model,
  events, timed changes of constants, a given start state, a steady-state start): BDF and LSODA forward sensitivities
  at rtol 1e-10 / atol 1e-12 against finite differences (BDF's and LSODA's derivatives are those of the run's
  discrete map with its step and order decisions held).
- Command: `PKT_GATE_OUT=$PWD/gates/results/rest_and_multistep_sens.json cargo test --release -p pkt-sim --test rest_multistep_grad`.
- Amendment after the first run (reference only; no bound, case or step changed): S3's simulation to rest first ran
  the events (the rest start is taken before any) and, for a model's own start with initial assignments to constants,
  kept the constants of the initial values instead of those of the rest state. It failed two cases for that reason
  (rel 0.64, 0.76; every S1, S2 and M row passed). The reference now simulates the model without events, and without a
  pre-equilibration simulates on from its end state (state mode evaluates the initial assignments again) until no
  state changes by more than 1e-13.

## Issue #5: `eq` triggers, event order, further SBML core features (2026-12-30, written before measuring)

No tolerance of any earlier section changes; the reader gates keep their rules (N: rtol 1e-6, atol 1e-10).

- **`eq` / `neq` triggers**: the change of sign of `lhs - rhs` between two trigger samples is located to
  `1e-12 max(1, |t|)`; there `eq` is taken as true and `neq` as false. A jump over zero (the bracket ends differ by
  more than 1e-6 of the sampled margins) is no crossing; a touch without a change of sign is not seen.
- **Random event order**: SBML leaves the order of simultaneous events without priorities open. The default stays
  declaration order (and seed 0 for equal priorities). `event_seed` makes both a seeded pseudo-random choice,
  reproducible bit for bit. Test Suite cases tagged `RandomEventExecution` judge themselves statistically (their
  results file holds what does not depend on the draw, their `error` variable a test of the draws): such a case run
  with `event_seed` is judged by its own settings file (`|expected - actual| <= absolute + relative |expected|`).
  Decisions 35 and 38 are unchanged.
- **Reader gate N, models with algebraic rules** (read since issue #3, after the last L3 run): the core runs them
  with `bdf`, KenCarp5 refusing them by name, and with `radau5` where `bdf` refuses (an `unsupported` answer, not a
  solve that fails); where both refuse the file is `not_run` with the refusals. The same for Level 1 and Level 3
  (the `radau5` fallback: owner decision 2026-12-30, written before the L1 rerun). Rule, tolerances and reference
  are unchanged. A comp document's ids are those of its flat form (libSBML's flattening), for the reference and the
  listed variables.

## Reader L1: files libroadrunner cannot simulate (owner decision 44, 2026-12-30; written before measuring)

- Applies only to a file the core reads on which libroadrunner fails (today 13 Level 1 Version 1 files of libSBML's
  own validator tests). Every other file is judged as before; no tolerance changes.
- Reference, in this order; the core is never a reference:
  1. expected results shipped with the file (libSBML's test data has none for these; a Test Suite case's
     `-results.csv`, at its tolerances);
  2. else AMICI (BSD-3, `.ref-env-amici`, test-only), rtol = atol = 1e-12, on the same file, variables and output
     times. It counts only if AMICI imports the file and its run reports success. Judged by G1's rule of the gate
     (NaN agrees only with NaN);
  3. else the file stays **not run** (`reference_failed`, both errors recorded).
- The gate passes only if no file is `fail` and none is `reference_failed`; otherwise it is `fail` or `not run`.

## S — SED-ML L1V3/L1V4 and COMBINE/OMEX (`pkt-standards`; written before any measurement, 2026-12-30)

- **Inputs** (downloaded into `runs/sedml/`, never in git):
  - the SBML examples of the BioSimulators test suite (`examples/sbml-core/*.omex`; code MIT, the modelling projects
    CC0-1.0, `LICENSE-DATA`), with the `reports.h5` shipped in each;
  - for information only, not part of the verdict: the SED-ML L1V3 / L1V4 specification examples (repository
    `SED-ML/sed-ml`, which states no licence for them), with the `results/tellurium/report1.csv` some ship.
- **E (formats)**, every BioSimulators SBML archive: the archive read, written and read again has the same entries
  (bytes), manifest contents and metadata; each of its SED-ML files parsed, written (same level and version) and
  parsed again gives an identical document; or the file is refused naming the element (a refusal is listed, not a
  pass).
- **Run**: each archive either runs or each output that cannot run is refused naming the element or the KiSAO id.
  Stochastic algorithms and methods the core does not have are refused: those outputs count `not run`.
- **N (values)**: every report the core produces against libroadrunner 2.12.0 (`.ref-env-074`), CVODE rtol = atol =
  1e-12, the SED-ML read by python-libsedml 2.0.34 in the gate script. Core: rtol 1e-12, atol 1e-14, the method the
  file's KiSAO id maps to. Per data set, the G1 rule:
  `max |core - ref| <= 1e-6 * max |ref| + 1e-10` (identically 0 reference: max |ref| = 0), same shape, data set ids
  and labels exact.
- **H (shipped results)**: the same data sets against the archive's `reports.h5` at the same rule, ids, labels and
  shapes exact. The suite does not state the tolerance its results were computed at.
- **Verdict**: pass only if E, N and H pass for every output that is run. Refused outputs are listed by name.
- 2026-12-30, **owner decision** (written after the first run, which failed, and before the rerun):
  1. **H** is for information only: it is reported and not judged. **N**, libroadrunner at rtol = atol = 1e-12, is the
     gate's reference. The verdict is E, Run and N.
  2. **Fixed-step methods** (forward Euler, KiSAO 30, with its step KISAO:0000483): the reference runs the same method
     at the same step, with libroadrunner's `euler` integrator (one step per output interval divided by
     `subdivision_steps`, so the output interval must be a whole number of steps). A fixed-step output whose method
     libroadrunner does not have, or whose step does not divide the output interval, is **not run**. Such outputs are
     listed and do not count against the verdict. Inputs, core settings and the rule per data set are unchanged.

## PB — PEtab benchmark collection against AMICI (issue #11, owner-approved)

Written before any PB measurement. Collection `PEtab-dev/petab-benchmark-problems` at
`c44d5ede9bf979db5aa8ae4e94fc31fba9776675` (the commit of #11), fetched into `runs/petab-benchmark/` (ignored, never
committed). 35 problems in v1, 2 of them also in v2: 37 cases. R-PB above (libroadrunner reference) is unchanged.
- Read: the core's native import (`pktcore-fit import`, v1 and v2) and the problem built and evaluated at the
  nominal parameters. Anything the core declines by name is a refusal (counted, the reason recorded).
- Reference values: the collection ships no likelihood or chi² value. It ships simulated observables
  (`simulations.tsv`, v1) of unstated accuracy; they are compared and reported, **not gated**. The reference is
  AMICI 1.3.0 with petab 0.11.0 (`.ref-env-amici`), rtol = atol = 1e-12, its PEtab objective at the nominal
  parameters.
- Core: rtol = atol = 1e-10 (G2's rule), default method and settings, at the nominal parameters.
- Negative log-likelihood of the data (no priors: the core's `nll` of the problem with every objective prior removed;
  AMICI's `-llh`): `|core - ref| <= 1e-6 * max(|ref|, 1e-300)` (G2).
- Simulated observables, per observable and condition over the measurement rows (G1's rule):
  `max |core - ref| <= 1e-6 * max |ref| + 1e-10`.
- A case **passes** if both pass; **fails** if one fails, or the core imports the problem and cannot evaluate it
  (crash or solve failure); **not run** if the core refuses it or AMICI cannot run it (reason recorded).
- Gate PB passes if no case fails. Result file `gates/results/pb.json`: problem ids, outcomes, reasons, fractions of
  the bounds; no paths, names of parameters or values of parameters, observables or measurements.

### Solver tolerances of a case (owner, 2026-12-30; written before the rerun)

Where the collection's own settings for a problem give a per-state or a relative absolute tolerance, both engines run
that problem with it; otherwise the case runs with the tolerances above and, if it fails, stays fail. Checked at
`c44d5ede` before the rerun: no problem's files (`problem.yaml`, `metadata.yaml`) and none of the collection's own
scripts set one, so every case runs with the tolerances above.

## Time-resolved weights (issue #12, 2026-12-30, written before measuring)

Invented models only. Existing tolerances; nothing new is loosened.
- **Release tests**: `cargo test --release -p pkt-sim -p pkt-model` passes; `cargo tq` and `python/tests` pass.
- **libroadrunner**: `crates/pkt-sbml/tests/fixtures/model_w.xml` (weights piecewise in τ = ln(1 + t/min)), both
  engines at rtol = 1e-10, atol = 1e-12, states at invented output times including weight knots. G1's rule, per
  state: `max |core - ref| <= 1e-6 * max |ref| + 1e-10`. The core's breakpoints are those of the import alone (none
  passed by the caller).
- **Breakpoints**: a condition on τ = ln(1 + time/c), literal c > 0, inline or through assignment rules, gives the
  breakpoint c·expm1(k) rounded to 12 significant digits, in the native import and the Python exporter alike.
- **A knot at t0**: a breakpoint within 1e-13·max(|t0|, 1) after t0 (the solver's smallest step) is t0.
- **Timing** (for the record, no pass/fail): release build, pinned CPU, median of 3 process runs.
