# PROGRESS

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

- G1 conformance (4 families x 8 scenarios): pass, worst 1.3e-8 (`gates/results/g1_conformance.json`).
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

## Running
- tmux `g1`: G1 random θ, default start (`gates/results/g1_random.json`, log `runs/g1_random/all.log`).
  So far: most mechanisms pass (worst ~1e-7); combinatorial 3/101 and kinase_complex 8/101 fail at 1e-6..4e-6.
  Diagnosis (`gates/g1_reference_check.py`): on the failing draws the **reference** at its fixed 1e-10 is
  1e-6..3.5e-6 from its own converged solution (1e-14), the core at default 7e-8..6.7e-7. Gate stays **fail**
  under ACCEPTANCE.md; amending the reference tolerance is the owner's decision.
- tmux `g1ss`: G1 random θ, steady_state_all (`gates/results/g1_random_steady.json`). Fails at 1e-5..1e-4:
  PhosKinTime's rest state is accepted at max |f| <= 1e-8 (measured 9e-9) with slow modes |λ| ~ 3e-4, so it is
  resolved to ~3e-5 only; the core's rest state has max |f| <= 1e-12 (`gates/g1_steady_check.py`). Some draws:
  PhosKinTime finds no accepted steady state (export_failed). Gate **fail** under the fixed protocol; owner's call.
- Both runs started with binary from before commit a70fb1a (same numerics for the default method); rerun both
  from the committed binary for the final result files.

## Next
- Order (owner, 2026-12-23): (1) speed of the PhosKinTime fits (profile; SIMD gaps #8), (2) the gradient gaps the
  fits hit (#9: steady-state starts, multistep sensitivities), (3) G4 measured; then general SBML as its own
  milestone: native reader #1, state events #2, DAEs #3, delays #4, remaining features #5, SBML Test Suite #6,
  benchmark vs libroadrunner / sbmlsim-core #7 (GitHub issues of bibymaths/phoskintime-core).
- G2 order check and goldens; G3 on tgfb_net_measured and shape B; profiles, Laplace, MCMC.
- Method comparison on all 25 mechanisms (accuracy vs reference, steps, time), PID settings.
- Step 5: objective, PyO3 bindings, G2/G3. G3 reference: `tgfb_net_small_k1s10` fit by the PhosKinTime session
  (best 0.035769008, 19/20 converged), `/home/abhinav/Documents/phoskintime-baselines/tgfb_net_small_k1s10-v0.7.4/`
  — **v0.7.4** (aed9450), not the pinned v0.7.3; the session reports no change to objective, likelihood, priors,
  bounds, sbmlsim settings, and v0.7.3 cannot run this subnetwork. Owner to confirm v0.7.4 as reference.
- G3 (owner suggestion): KinOpt/TFOpt weights for the TGF-β networks with their latest versions.

## Blockers
- Owner decisions 2026-12-23: G1 reference tolerance unchanged for every trajectory (G1 fails stand); FD noise
  floor <= 1e-6 allowed in the G2 Jacobian check (all k1s10 Jacobian checks pass); reference for the gates:
  "v0.7.5" — no such release exists (PyPI and GitHub end at v0.7.4): asked the owner whether v0.7.4 is meant.
