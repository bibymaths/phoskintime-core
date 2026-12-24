# PROGRESS

## Handoff (2026-12-24, 14:00 CET; paused by the owner)

Branch `build/v0.1`, last commit `854a8d4`, pushed to `origin/build/v0.1` at the owner's request. Workspace tests
103 passed; run and fit baselines bit-identical through `f1d9447`/`31f53ec`; wasm32 builds.

**Pick up here, in order:**
1. **Steady start, kinase_complex.** `854a8d4` projects only the rest solve's polishing steps (76740e6 projected
   every step, so the core refused 39 of 98 kinase_complex draws: |f| stalled near 3e-5 in a 71-state block with
   2 conservation laws). draw001 converges again, but the cause of the stall under full projection is not
   understood, and the fix is not yet measured against the reference. Run:
   `CARGO_TARGET_DIR=target/dev cargo build --release -p pkt-cli --bin pktcore-run && cp target/dev/release/pktcore-run runs/pktcore-run-854a8d4 &&
   PKTCORE_GATE_BIN=$PWD/runs/pktcore-run-854a8d4 .ref-env-074/bin/python -I gates/g1_random.py --only kinase_complex drug_inhibitor --policy steady_state_all --work runs/g1diag_kc --out runs/g1diag_kc.json`
   Expect: kinase_complex core_failed back near 6, drug_inhibitor's 22 fails against an identically-zero
   reference still gone (`runs/g1diag_drug.json` has the 76740e6 numbers for comparison).
2. **Full steady gate** on that binary (tmux, about 6 h; `g1ss3` was stopped as invalid):
   `PKTCORE_GATE_BIN=... .ref-env-074/bin/python -I gates/g1_random.py --policy steady_state_all --work runs/g1_074_steady_v4 --out gates/results/g1_random_steady.json`.
   It is scored under the amended rule from the start (no rescore needed). Then GATES.md row, PROGRESS.
   Remaining expected steady fails: the slow-mode class (1e-5..3e-4; PhosKinTime stops its rest simulation at
   max |dy/dt| <= 1e-8) and 6 drug_inhibitor draws whose reference sp_I is 2e-8..1e-7 (exact value 0).
3. **Still running in tmux** (left on purpose; stop with `tmux kill-session -t NAME`):
   - `g1bdf`: G1 default start with `--method bdf` (`gates/results/g1_random_bdf.json`, uncommitted, partial;
     first mechanisms scored under the old rule: rescore once with `python3 gates/g1_rescore.py FILE` when done),
     then `bench/sim_methods.py` (sdirk4, kencarp5, bdf, lsoda; `runs/bench/sim_methods.json`). So far BDF fails
     sequential, combinatorial, kinase_complex at 4e-6..4e-5 (less accurate than sdirk4 at the same tolerance).
   - `g1def`: waits for the timing, then G1 default start with the current script (`runs/g1_074_v2.json`, binary
     `runs/pktcore-run-76740e6`; default start is not affected by the rest-state changes). Settles
     methylation_chain's 3 undetermined draws; if complete, it replaces `gates/results/g1_random.json`.
   - `g1diag`: `gates/g1_reference_check.py --work runs/g1_074` (core and reference at tighter tolerances on the
     default-start fails; output only at the end, `gates/results/g1_reference_check.json`): tells whether
     kinase_complex's default-start fails (8 draws, 1.1-3.7x the bound) are core or reference.
4. **activator_repressor_n2, steady:** 38 export failures in g1ss3 were ENOSPC (/tmp full, 13:00). The rerun of
   item 2 covers it.
5. Then the queue in "Next": too-many-steps lane, PyO3 bindings, docs, wasm/web, G4, G5, release.

**Decisions taken today (owner):** G1 rule amended to `max_t |core - ref| <= 1e-6 max_t |ref| + atol_ref`
(ACCEPTANCE.md); licence notices reproduced verbatim are allowed; BDF G1 run + timing queued to inform the
release simulation default (KenCarp5 is still the plan).

## Done
- Step 0: branch `build/v0.1`, `CLAUDE.md`, `.gitignore`, `tools/check_no_data.py` (+ pre-commit hook), `ACCEPTANCE.md`.
- Data: 5 archives sha256 OK, unpacked, `study check` ok on all 5 (`data/README.local.md`). TNBC inputs (6 files)
  extracted from the owner's tarball into `data/real/tnbc/` (owner approval 2026-12-23).
- Reference env `.ref-env` (PhosKinTime decf22d from git, sbmlsim 0.84.0, sbmlsim-core 0.99.0, libroadrunner 2.12.0);
  pinned source clone `.ref-env/src-phoskintime` (decf22d) for tools/tests.
- Step 1 (`bench/baseline_scipy.py`, `bench/run_step1.sh`; results `runs/baseline/*.json`, not in git):
  - shape B (195 θ, 2909 rows): residuals 3.9 ms, grouped Jacobian 27 ms; SciPy TRF start 0: 13.5 s, cost
    5574.980487; reference engine fit (start 0, uncapped): 1004 s, 357 iterations, cost 5574.980417 (same optimum,
    1.3e-8 relative).
  - shape A (916 θ, 15386 rows): residuals 19.7 ms, grouped Jacobian 0.33 s (engine Jacobian 0.88 s); SciPy TRF
    start 0: 1288 s, 199 Jacobian steps, 6.5 s per step (1216 s of it in SciPy's own dense TRF), cost 35941.85;
    reference engine capped at 600 s: 4 iterations in 669 s (~150 s per iteration), far from converged.
  - vs #110 E1 (eval ~10 ms, SciPy step ~8 s, engine step ~70 s): evaluation 2x slower here, SciPy step similar,
    engine step ~2x slower. Machine differs (EPYC 7451 Zen 1, 2.3 GHz); the ratios between the three agree.
  - Finding: at the shipped rtol 1e-8 integrator noise dominates some FD Jacobian columns (structure is correct:
    at rtol 1e-10 off-structure entries drop 1e5x) -> the core's Jacobian replays the base run's steps.
- Step 2: `schema/phoskintime-core-model-1.schema.json`, `python/phoskintime_core` (SBML -> core model, exporter
  from `plan_at`/`write_sbml`, sha256), `gates/export_examples.py`: 4 families + 21 examples exported, schema-valid,
  round trip (`gates/results/export_examples.json`). Three examples need the settings their headers name
  (priors file in likelihood mode; observation_model likelihood; TF network knobs).
- Step 3 (in progress), `crates/core`:
  - tapes with CSE, exact rewrites, dead-code removal, forward-mode AD (exact block Jacobians, sparse entries);
  - lane kernels over a `Lanes` trait (alignwave pattern): AVX2 f64x4 and 2 x f64x4, NEON, simd128, portable;
    bit-identical to portable on random tapes (`tests/kernels.rs`);
  - Tarjan blocks, SDIRK4 (Hairer-Wanner, L-stable), worst-lane error control, time events, breakpoints;
  - factors of I - g J kept across steps (CVODE-style), faer sparse LU per lane above 16 states.
  - All 25 exported models load and simulate (`cargo run --release --example inspect -- runs/export_examples/*/core/model.core.json`).
  - Measured (8 identical parameter sets, distributive, 8 proteins): W=8 AVX2 45.9 ms, W=4 66.7 ms, scalar 195 ms.
    Interpreter dispatch (~4-10 ns/instruction) dominates, so more lanes per instruction is the lever; AVX2 vs
    SSE2 matters only for compare/select/min/max.

- G1 conformance (4 families x 8 scenarios): pass, worst 1.3e-8 at the 1e-10 reference; rerun at the amended 1e-12
  reference (2026-12-24): pass, worst 4.6e-9 relative of the largest value (`gates/results/g1_conformance.json`).
- Steady-state start (`steady_state_all`) in the core (`steady.rs`): block-wise pseudo-transient continuation,
  PhosKinTime's acceptance rule, max |f| <= 1e-12 reached.
- Methods (`rk.rs`, `multistep.rs`, `lsoda.rs`), all on the lane/block machinery: SDIRK4 (default), diffrax's
  Euler, Heun, Midpoint, Ralston, Bosh3, Tsit5, Dopri5, Dopri8, ImplicitEuler, Kvaerno3/4/5, KenCarp3/4/5, Sil3;
  SciPy's RK23, RK45, DOP853, Radau, BDF, LSODA (re-implemented). Controllers: diffrax PID, SciPy I, classic I,
  constant. Tests: Butcher order conditions to order 8 (b and embedded), observed orders, Robertson for every
  implicit method, LSODE coefficients; the generic SDIRK4 step is bit-identical to the original one.
- Gradients (`adjoint.rs`, `sens.rs`, reverse/forward-mode tapes in `tape.rs`), all on the lanes:
  - discrete adjoint of every RK method (explicit and DIRK; implicit stages by transposed block solves in reverse
    topological order) with checkpoints: every step, every K-th step, recursive bisection (O(log N) states);
  - interpolated continuous adjoint (Hermite forward, implicit DIRK backward) for every method incl. Radau, BDF,
    LSODA; BacksolveAdjoint (diffrax);
  - forward sensitivities = tangent of the discrete RK map.
  - Tests (`tests/adjoints.rs`, invented models): discrete adjoint vs central FD with constant steps ~1e-10 for
    14 methods; schedules agree to 1e-12; adaptive (rtol 1e-10) vs FD of a tight solve: discrete 3e-10,
    interpolated 3e-10..1.5e-9 (incl. Radau/BDF/LSODA), backsolve 9e-8; Robertson (stiff) for implicit discrete
    and interpolated; forward sensitivities vs FD ~1e-10 and J^T seed = adjoint gradient to 1e-14.
  - Measured, not asserted: backsolve after a BDF forward 2.8e-6 (inherits the forward end-state error).
  - Not yet: gradients with events, timed changes, steady-state starts; forward sensitivities for multistep.

- Problem layer and fits (commit 26ea662 + this one):
  - `python/phoskintime_core/petab_import.py`: PhosKinTime's PEtab v1 export -> `phoskintime-core-problem/1`;
    refuses by name what the core does not implement (several conditions, non-normal noise, noise with θ,
    placeholders, other priors).
  - `problem.rs`: residuals (T(y)-T(h))/σ + normal-prior residuals, cost ½Σr², PEtab NLL, per-observable terms;
    Jacobian from forward sensitivities (directions on the lanes, W = 16), now through time events.
  - `fit.rs`: basin TrustRegionReflective, SciPy tolerances; status converged | xtol | limit | failed.
  - `pktcore-fit eval | fit | jaccheck` (jaccheck = the ACCEPTANCE G2 protocol with its trace).
  - Tests on invented problems: objective terms by hand, Jacobian vs FD ~6e-9, TRF recovers, event sensitivities
    vs FD ~5e-10..8.5e-10.
- k1s10 (tgfb_net_small subnetwork, 30 states, 61 estimated ln θ, 210 measurements), see `GATES.md`:
  - G2 objective vs PhosKinTime v0.7.4 at 1e-10: 41/41 points pass, worst 5.9e-9.
  - G2 Jacobian: pass at the reference best (worst 3.4e-8); fail at θ_start (one FD column does not converge,
    FD noise floor 1.7e-7 > 1e-7; core within 1.3e-7 of the FD columns).
  - G3 best + rate: pass (core best 7.5e-8 below the reference's, 20/20 vs 18/20); core multistart wall 72 s on
    20 threads (not a G4 measurement).
  - Same checks on the sequential, combinatorial and saturation runs (PhosKinTime v0.7.4 released): G2 objective
    pass for all; Jacobian at the reference best pass for all; at θ_start sequential/combinatorial fail by FD
    non-convergence (as distributive), saturation pass; G3 pass for all (saturation: core best 4.4e-7 lower,
    rate 20/20 vs 3/20).
  - `.ref-env-074` = `.ref-env` pins + PhosKinTime v0.7.4 (aed9450) for this case only.
- `deny.toml` (permissive licences only; `cargo deny check licenses` ok), `docs/LICENCES.md` generated.

- Fit speed (order item 1), k1s10, each change bit-identical fits (x, cost, iterations on starts 0 and 13),
  side-by-side single measurements on a loaded machine (not G4 numbers):
  - constant assignments out of the per-step tape (`f0cb0bb`): 46 -> 34 s per start (sdirk4);
  - Jacobian primal on one lane, one factorisation per stage and block for all directions; tangent tapes without
    the primal tape they differentiate (`15bb9f0`): 34 -> 13.7 s; tangent table, no per-stage allocation
    (`a396b53`): 13.7 -> 12.1 s. callgrind (sdirk4, W = 16, one Jacobian + evals): 851M -> 428M instructions.
  - Jacobian at the k1s10 best (W = 16): sdirk4 0.27 -> 0.062 s, kvaerno5 0.157 -> 0.036 s, kencarp4 0.141 ->
    0.032 s.
  - Solvers at 1e-8 with TRF, 20 starts, 8 threads, scored by PhosKinTime's objective: kencarp4 15.3 s,
    kvaerno5 18.1 s, sdirk4 36.5 s wall; all G3 pass, best 7.5e-8 below the reference, 20/20 converged.
- Optimizers (`9b8ca9b`): `--optimizer trf | blm | lbfgsb | tnc` (L-BFGS-B / TNC on ½Σr² with gradient Jᵀr).
  Smoke (k1s10 start 13, kencarp4): BLM reaches 0.0357690017 in 9 s then basin stops with "non-finite damping"
  (status failed); L-BFGS-B converged 0.0357690021 in 293 s; TNC reaches 0.0357690017 in 62 s then "line search
  failed".
- k1 (multi-site, 68 / 77 states, 132 / 141 parameters): distributive G2 objective 41/41 (3.7e-9), G3 pass
  (best -5.9e-8, rate 0.45 vs 0.35); combinatorial G2 objective 41/41 (4.5e-9), G3 pass (best -7.9e-8, rate
  0.35 vs 0.35), core multistart 112 s wall on 20 threads (reference 2001 s; not G4).
- G2/G3 on k1s10 and the four multi-site k1 families with KenCarp5 + TRF and the Newton-floor binary
  (`0e57fde`): G2 objective 41/41 each at 1e-6 (worst 2.5e-8), every Jacobian column passes at θ_start and the
  reference best, G3 pass on all five (`GATES.md`; `gates/collect_g23.py` writes the result files).
- Engine (2026-12-24), each reviewed by a subagent before its commit:
  - point evaluation: `rhs`, `state_jacobian`, `values_at`, `initial_state`, `rest_state_at` (`c7f70bd`); tapes
    keep zero tangents zero where a factor is not finite (a state at 0 gave NaN Jacobian rows / sensitivities);
  - Fisher information + Laplace approximation, equilibrated rank decision, negative-curvature flag (`fae93dd`;
    not a gate: no reference comparison run);
  - reaction rates as outputs, `reg_of(reaction id)` (`d039b17`); derivatives of them refused;
  - fix: an event at t0 assigning a state was integrated from the old value (`16a2eec`; no gate had one);
  - held-parameter fits (`fit_start_held`) and profile likelihoods, PhosKinTime's restart walk (`29a656e`);
  - sample-matrix scans `Compiled::scan`: batches on lanes over threads, per-selection and pooled (Morris target)
    reductions, failure flags, quantile bands (`43a45c0`); with it `simulate_changes` names every failing lane
    (two failing samples in one batch failed the whole batch), and lane-less failures (multistep, Radau5, step
    limits) are resolved per sample in a scan;
  - correlated priors (`prior_correlation`, PhosKinTime's fixed_tau export; `037db0b`, `a22ad59`): the PEtab
    problem as exported; PhosKinTime's own fixed_tau term keeps mu and the bounds' truncation, so they agree only
    far from the bounds (`docs/INTEGRATION.md`). None of these is a gate: no reference comparison run.
  - several conditions and pre-equilibration (`e4ed650`, review fixes `70fd885`): problem `conditions`, a
    measurement's `condition` / `preequilibration`, the PEtab condition table; conflicts with initial assignments
    to constants and compartment sizes refused by name. PhosKinTime's steady export does not load yet (its
    `ev_rna_reference` needs compound event triggers);
  - bands (`871f61e`): Laplace draws (`Laplace::factor`) through `scan`, `percentile_band` / `delta_band` as
    PhosKinTime's `sim/bands.py` (to 1e-14 on invented inputs), `posterior_json` in sbmlsim's format (read back by
    sbmlsim and PhosKinTime), prior contraction; review fixes `46f47d4`;
  - global sensitivity (`27b3fdf`, review fixes `f41d886`): Sobol' sequence (SciPy's bit for bit), Saltelli design,
    S1 / ST / S2, Morris design and effects, equal to sbmlsim-core's to 4e-16 on the same values and resamples
    (fixture from `tools/gsa_reference.py`). The direction-number table's BSD licence file is written but not
    committed: its copyright line names the table's authors (owner to decide, see below);
  - compound event triggers `and(time comparison, conditions of constants)` (`a3e6834`), so PhosKinTime's steady
    export shape loads; timed changes of constants an event time reads are refused. Under review.

## Running
- tmux `g1bdf`: G1 default start with the core on BDF (`gates/g1_random.py --method bdf --work runs/g1_074_bdf --out
  gates/results/g1_random_bdf.json`, log `runs/g1_074_bdf.log`), then `bench/sim_methods.py` (sdirk4, kencarp5, bdf,
  lsoda; 7 interleaved rounds; `runs/bench/sim_methods.json`). For the release choice of the simulation default.
  Early: BDF at rtol 1e-8 fails sequential (10 of 101 draws, 1.8e-5), which passes on the default method.
- G1 rule amended (owner, 2026-12-24; `1badf83`, review fixes `9939c74`): `max_t |core - ref| <= 1e-6 max_t |ref| + atol_ref`.
  The running gates `g1ss3` and `g1bdf` scored their first mechanisms under the old rule: rescore each result file once
  (`python3 gates/g1_rescore.py FILE`) before reading or committing it. Default start rescored: kinase_complex fail (8
  draws), methylation_chain undetermined (3 draws).
- tmux `g1def`: waits for the timing (`runs/bench/sim_methods.log` done), then G1 default start on `76740e6` with the
  current script (`--work runs/g1_074_v2 --out runs/g1_074_v2.json`): settles methylation_chain; replaces
  `gates/results/g1_random.json` if it is the full run.
- (stopped 14:00, invalid: the 76740e6 projection refused 39 kinase_complex draws) tmux `g1ss3`: G1 steady_state_all on `76740e6` (binary copy `runs/pktcore-run-76740e6` via PKTCORE_GATE_BIN, so
  the BDF gate's `target/release` binary is untouched), work `runs/g1_074_steady_v3`, out
  `gates/results/g1_random_steady.json`, log `runs/g1_074_steady_v3.log`. Replaces `g1ss2` (on `2740fe2`, stopped at
  15 of 25: every mechanism fail; outliers sequential 110, kinase_complex 0.067, drug_inhibitor 2.5e150).
- drug_inhibitor diagnosis (2026-12-24): 58 of 67 failing draws fail only on the inhibitor sp_I, whose exact rest state
  is 0 (sp_I' = -k_clear sp_I). Core side (fixed in `76740e6`): the rest solve stopped at sp_I = 1e-12/k_clear (up to
  1.7e-9) where the reference is identically 0 (22 draws; now <= 1e-12). Reference side (44 draws, for the owner): the
  reference's sp_I is 8.7e-165 .. 1.1e-7 where the exact value is 0 (PhosKinTime stops at max |dy/dt| <= 1e-8, leaving
  up to 1e-8/k_clear); against a non-zero reference max the rule is relative, so a core at ~0 fails. Rest: 9 draws of
  the slow-mode class (1.3e-6 .. 3.3e-5). Rerun: `runs/g1diag_drug.json`.
- tmux `g1diag`: `gates/g1_reference_check.py --work runs/g1_074` (default start; logs `runs/g1diag/`). The
  steady diagnosis there ran on the old binary: rerun after `g1ss2`.
- G1 default start (v0.7.4): fail on 5 of 25 (1e-6..5e-6 of trajectories with absolute differences 1e-12..1e-29;
  methylation_chain up to 0.13 on trajectories of size about 1e-24). Unchanged by `706ceaf` (bitwise baselines).

## Next
- Owner direction 2026-12-24: everything in Rust/AVX2/SIMD/wasm wherever possible, now. Order by the sizes in
  `docs/INTEGRATION.md`. Cheap engine items first:
  - ~~Morris / Sobol~~ (done; FAST, groups, optimal trajectories not yet);
  - ~~compound event triggers~~ (done);
  - PyO3 bindings;
  - ~~public RHS and Jacobian calls~~ (done); ~~Fisher, Laplace, posterior.json, contraction~~ (done; CLI or
    bindings still to expose them);
  - ~~held-parameter refits, profiles~~ (done); ~~batched sample-matrix scans~~ (done; Morris / Sobol designs and
    indices still to do);
  - ~~posterior draws as lanes~~ (done);
  - ~~correlated priors~~ (done);
  - ~~several conditions~~ (done);
  - ~~reaction-rate outputs~~ (done; their sensitivities not yet).
  - ~~multistep (Radau5 / BDF / LSODA) failures carry no lane~~ (done: the lane that limited the step in its stop
    interval is named; a gap to a stop below the smallest step is moved onto the stop). "too many steps" still names
    no lane (RK and multistep), nor do the adjoint's backward-step failures: the scan's per-sample fallback stays.
  Then the wasm host and exporter, then the native SBML reader (#1).
- Web/serve (owner 2026-12-24): OPFS, cross-origin isolation (COOP/COEP/CORP), parallel Web Workers with SIMD, following
  `~/Documents/alignwave` (`cmd_serve.rs`, `alignwave-wasm`, `web/src/lib/{scheduler,opfs,isolation}.ts`, `docs/worker-protocol.md`).
- wasm (from the web study, `runs/study/web_capabilities.md`): `pkt-fit` traps in wasm32 (`Instant::now()` in
  `fit_start`, `std::thread::scope` in `fit_starts`): make both optional. simd128 serves W = 2 only; the fit's W = 16
  Jacobian falls back to portable kernels. G5 needs G1 to pass on the wasm build.
- After the queued work (owner, 2026-12-24): (a) docs: crate-level and item docstrings for every crate, reviewed
  for accuracy against the code (`cargo doc` without warnings); (b) PyO3 + maturin bindings with an
  sbmlsim-compatible surface, so PhosKinTime can use phoskintime-core as its default backend while sbmlsim stays
  available as the fallback. PhosKinTime itself is not changed here: what it needs goes in `docs/INTEGRATION.md`.
- Release checklist: switch the simulation default (`SimOptions`, `pktcore-run`) to KenCarp5 (owner, 2026-12-24),
  then rerun G1 (default and steady) with it for the release's result files.
- Order (owner, 2026-12-23): (1) speed of the PhosKinTime fits, (2) the gradient gaps the fits hit (#9:
  steady-state starts, multistep sensitivities), (3) G4 measured; then general SBML as its own milestone: native
  reader #1, state events #2, DAEs #3, delays #4, remaining features #5, SBML Test Suite #6, benchmark vs
  libroadrunner / sbmlsim-core #7, PEtab benchmark collection #11 (GitHub issues of bibymaths/phoskintime-core).
  SIMD gaps #8, JIT #10.
- Speed: the forward run's accepted stages kept for the tangents (the recompute is ~27% of a Jacobian), bounds
  checks in the tangent loops; default method from the fit benchmark.
- G4: finished-run mode for `bench/baseline_scipy.py` under v0.7.4; >= 5 runs per side on an idle machine.
- G2 order check and goldens; profiles, Laplace, MCMC; PyO3 bindings; G5; CI; wasm; docs.
- G3 (owner suggestion): KinOpt/TFOpt weights for the TGF-β networks with their latest versions.

## Blockers
- None open. Owner decisions 2026-12-23 (in `ACCEPTANCE.md`): reference PhosKinTime v0.7.4 (aed9450); G1
  reference tolerance unchanged (G1 fails stand, so the core cannot be proposed while G1 fails); FD noise floor
  <= 1e-6 allowed in the G2 Jacobian check; G3 on k1s10 and k1.
