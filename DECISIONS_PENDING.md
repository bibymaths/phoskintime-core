# Decisions pending owner confirmation

Rule (owner, 2026-12-28, away ~8 h from 06:20): decisions are split by risk.

- **Provisional (taken by the coordinator, recommended option):** protocol or case fixes found on a trial run
  (tolerance unchanged, written before the full run), and scope choices inside a work item's brief. Each is listed
  here and labelled *provisional* in ACCEPTANCE.md / GATES.md until confirmed; a rejected one is undone and its
  gate rerun.
- **Stacked (waiting for the owner; the item pauses, other work continues):** loosening a tolerance; changing
  equations, objective, likelihood, priors, bounds or orderings; marking a gate passed under a new rule; exceptions
  to "refuse, never lose content"; anything in PhosKinTime or another repository; anything irreversible (push,
  tag, publish, deletion of unmerged work).

## Decided (owner, 2026-12-28 ~14:00, via AskUserQuestion)

1. G1 default start / per-lane: **revert the default to shared step control**; per-lane stays an option; rerun G1.
2. B4 design rows: an exact-0 column passes **only on structural proof from the tapes** (parameter absent from the
   rows' outputs); no FD-noise passes. Then rerun the whole B4 gate.
3. Python libm tests: **the backend reproduces sbmlsim's platform-math box** with Python math and clips into the core
   box (test_backend 1208 unchanged); 1627 and test_native 214 restated for libm.
4. test_b7 symmetry: **symmetrise c in the core** ((c + c^T)/2); the check stays at rtol 1e-14.
5. SBML writer units: **the writer emits unit definitions** so the 79 pairs validate; rerun sbml_writer_levels.
6. fbc to cobra: **accept the departures** (lossless behaviour), documented as intended.
7. Reader N: **rerun with the core engine** as ACCEPTANCE says (L1/L2/L3).
8. B3 n: **rerun the reference at rtol 1e-12** (reference protocol only; core unchanged).
9. B8: **approve all** (proposal tolerances; no optimisation by default; NaN on a failed sample, the call site keeps
   aborting; 8-constant cap). Run the gate.
10. B2: **approve all** (proposal and the four behaviour answers). Run the gate.
11. B9: approve the proposal and **all extras**: test-only Playwright, ship web/ and the Node runner in the wheel,
    vendor coi-serviceworker (MIT), fit in the browser.
12. Provisional calls **confirmed**: hypot through libm; G1 floor row from marvin's run.

13. (14:55) Writer units: **accepted** the worker's form in place of "emit units". At L1 to L2v3, where a species form
    breaks a unit rule, rate-rule-only states are written as parameters; the file reads back identically.
14. (14:55) fbc to cobra: **add** "core refuses where libSBML's output is invalid" (21 cases) to the accepted
    departures; the other 6 (3 broken fbc sources, 3 XML differences) stay differing and are looked at.

15. (15:50) B4 residual columns (5 numerically cancelling at rho_tx = 1, 2 with FD noise above 1e-6): judge them
    against a **more accurate independent reference** (Richardson-extrapolated FD and/or tighter-tolerance FD
    solves); rule and tolerances unchanged.

16. (16:30) B4 N2: columns cancelling at rho_tx = 1 are certified by an **independent high-precision forward-mode
    derivative** (mpmath/sympy), not FD; rule and tolerance unchanged.
17. (16:30) B4 N6: **at deficient rank a matching rank passes** (the core's -inf log_det is correct); log_det is
    compared only at full rank (clause change, owner).

18. (17:55) Bit-for-bit set-independence checks (B1 E, B3 E, G5 per-lane, B7 E, B8 E2, B9 E2) run with
    `step_control="per_lane"` explicitly under the shared default (ACCEPTANCE amendment): **accepted**.

19. (18:55) B4 N6 (A): the reference is rerun at a **tighter tolerance plus a third level** for its error estimate;
    bound and rule unchanged. (B): at deficient rank **only the rank is compared**; log_det and sd_ln are not compared
    (replaces the reading "core must give -inf/inf"); the core output is unchanged.

20. (19:35) Python bindings: **nanobind replaces PyO3 entirely**. Rust exports a C ABI (cbindgen), a thin C++
    nanobind module wraps it (scikit-build-core/CMake). pkt-py's surface and tests are ported; PyO3/maturin are
    removed once nanobind passes the same tests and gates. Queued after the current gate runs.

21. (20:05) B4 N2 **tolerance change (owner)**: a column also passes if |core - reference| <= 64 eps x the row's
    largest |sensitivity| (double roundoff allowance; the old bound 1e-5 x 1e-12 = 1e-17 lies below eps). Applies to
    every column. Prompted by 10 exact-zero columns in activator_repressor(_n2) (core ~1e-16, mpmath ~1e-32).
    (20:55) Scale changed by the owner from the row's largest |sensitivity| to the **whole design matrix's** largest
    |sensitivity| (rows constant in time have only roundoff entries, row max ~1e-18).

22. (20:30) B9 E1/E7 (steady states and fit not bit-equal wasm vs native): **fix with fixed-order linear
    algebra**. Prove the cause first; route the steady-state Newton and the fit's dense solves through a fixed-order
    path on every target; keep only if the speed cost is under 2% wall. Tolerance unchanged (bit for bit).

23. (20:45) B8 N5 **rule change (owner)**: an output whose spread over the design is within the G1 agreement bound
    (1e-6 x max|output over its trajectory| + 1e-10) is excluded as noise, and listed in the result. Prompted by
    drug_inhibitor's decayed last-time state (spread 1.4e-11 = core-reference difference).

24. (21:40) B8 N3: the sbmlsim reference runs at **rtol 1e-12 / atol 1e-14** (reference protocol only, as B3 n);
    core and bound unchanged. Prompted by two_site_groups (Morris 3.45x, FAST 2.9x the bound at 1e-10/1e-12; 0.028
    at atol 1e-14).

25. (22:10) Python support moves to **requires-python >= 3.12** (one nanobind stable-ABI wheel per platform);
    3.11 is dropped. Check PhosKinTime's own requirement before release.

26. (23:50) pkt-trf scipy test 'underdetermined' (after the fixed-order SVD: cost difference 3e-20 absolute against
    the 1e-20 floor, a few ulp of x; SVD as accurate as faer's against 50-digit values): moved into the test's
    existing **"decided by rounding"** class, compared at the ulp level of x; no other floor changes.

27. (2026-12-29 01:50) B2-4 (rest_report eigenvalues vs PhosKinTime, 19 mechanisms failing): reference = eigenvalues
    of an **independent exact Jacobian** (sympy/mpmath), PhosKinTime's FD values a cross-check only, bound unchanged;
    **compare on the reduced space** (conservation zero modes removed from the reference); methylation_chain **not
    run** (PhosKinTime skips over 1000 states); site_weighted initial assignments: **verify, then compare like for
    like** (approved behaviour).
28. (2026-12-29 01:30) Agent cap: workers that only wait on long runs do not count; the cap is on actively working
    Sonnets.

29. (2026-12-29) SBML reader gate E after event delays/priorities/`delay()`: **new baseline**. The check first
    shows that only the lines of the 396 newly read files differ and every other line is byte-equal; that check
    is recorded in the result, then the new output becomes E's baseline. The rule is written into ACCEPTANCE
    before the rerun (a rule change, no tolerance changed).
    **Result (2026-12-29, needs the owner):** the check does not hold as decided. No line of a read file changed and
    396 are newly read, but 120 lines of files refused before and after differ (the message now names the next reason
    instead of the delay or priority). E is recorded as fail and no new baseline is taken.

30. (2026-12-29) Reader gate E, follow-up to 29: first restore the by-name refusal messages that became vaguer
    (~23 files now say "unknown symbol"/"initial assignment to ..."). Then E also allows a still-refused file's
    message to change, provided the file is still refused; every changed message is listed in the result. Then the new
    baseline is taken. Written into ACCEPTANCE before the rerun.
31. (2026-12-29) X1 writer exports from a steady-state start (3410 fails, predating the delay merge): the **writer
    emits the pre-equilibration in a form SBML can carry**: initial values set at the computed rest state, plus an
    annotation recording the steady-state start, so other tools read a model starting at rest. X1's comparison is unchanged.

32. (2026-12-29) X1 exports, 415 remaining fails: the reference rest state is computed by **simulation followed by
    Newton** (as G1), removing the exporter's early stop at |dy/dt| ~ 1e-8. Tolerance unchanged; written into ACCEPTANCE
    before the rerun.
33. (2026-12-29) **Decouple pkt-sbml from pkt-sim**: the writer takes the rest state as an input from its caller (core /
    pkt-cli compute it), so the SBML crate stays independent of the integrators. The Python reader also reads the
    steady-state annotation.

34. (2026-12-29) **G2 goldens: passed by owner decision.** The measurement is unchanged and stays on record (77 pass,
    2 fail, 0 refused, 36 outside scope; the 2 fails are `v0_7_1` and `pre_v29` sequential `rhs.json`, one Jacobian
    entry each). GATES shows the row as pass by owner decision, with the measured result beside it.

35. (2026-12-29) X1: Test Suite cases tagged **RandomEventExecution** (stochastic by the SBML spec) count as
    **not run** in X1, with the tag as the reason, never as pass; written into ACCEPTANCE before re-judging; other
    cases unchanged. Basis: on 01599 libroadrunner gave 10 trajectories in 10 runs, while the core was bit-identical
    10/10 at 1 and 4 lanes.

36. (2026-12-29) X1: where libroadrunner refuses a Test Suite case (the 28 `delay()` cases), the written SBML's core
    run is compared against **the Test Suite's own expected results** at the suite's stated tolerances, recorded as
    a separate class; written into ACCEPTANCE first.
37. (2026-12-29) PhosKinTime integration: **steps 0 and 1 of docs/INTEGRATION_PLAN.md approved**: test the wheel on
    Python 3.14, then the opt-in `backend` option on `core-replacement`, core for plain simulation only, roadrunner
    fallback and still the default. Commits only, pushed when the owner says; PhosKinTime's own unit tests and synthetic
    fixtures only; no real-data workflows.

38. (2026-12-29) A gate whose only not-run cases are Test Suite cases tagged **RandomEventExecution** (stochastic by
    the SBML spec) counts as **pass**, with those cases listed as not run in the same row. Any other not-run case still
    keeps a gate at not run. Applied to X1 (0 fail, 11 such cases).

39. (2026-12-29) **B2 and B4: passed by owner decision.** The measurements stay as recorded. B2: B2-1 to B2-3 pass and
    B2-4 passes on 24 mechanisms; methylation_chain's eigenvalue check is not run. B4: bands pass, N6 has 0 fails, and N2
    passes on 24 mechanisms; the kinase_complex reference run (arthur, tmux pktb4/pktb4k) was still going when this was
    decided, and its result is added when it ends. GATES shows both rows as pass by owner decision, with the measured
    state beside them.

40. (2026-12-29) PhosKinTime integration: step 1 (`d901531e`) pushed to `core-replacement` by owner request;
    **steps 2 and 3 approved**: rates/values through the core under the opt-in backend, then the remaining direct `.rr`
    users and a `core` conformance runtime, as in docs/INTEGRATION_PLAN.md. Same rules as step 1.

41. **2026-12-29: start-order "bug" withdrawn.** The owner approved fixing PhosKinTime's `start` order on the claim that
    its `init(<parameter>)` write discards the amounts. Measured again: PhosKinTime writes through `rr.model[...]`,
    which keeps them; only `rr[...]` discards (the core test's route). No PhosKinTime code change; regression test
    only (`4d8efcaa` on core-replacement, unpushed); core docs corrected.

42. **2026-12-30: the rest of the work, all approved (owner, one round of questions).**
    - Integration: steps 9-10 (Laplace, empirical Bayes, MCMC), 11-12 (scans, draws, experiments; sensitivities,
      bands, design), 13 (core as PhosKinTime's default, after the 46 core-forced failures are re-judged), and a fit
      progress callback in the core.
    - Engine: #3 algebraic rules (index-1 DAE), #9 rest (steady-state-start gradients, multistep forward
      sensitivities), #8 SIMD gaps and batched sparse LU, and the failing gates (G5 batch composition, R-B5 robust
      losses, G1 steady state without the floor, reader L1/L3).
    - Standards: #5 SBML features refused by name (RandomEventExecution, `eq` triggers), SED-ML + OMEX
      (pkt-standards), #11 PEtab benchmark collection, #7 BioModels benchmark against libroadrunner and sbmlsim-core.
    - Product: web front end and panels (pkt-app), release preparation (nothing published until asked), lane-batched
      DE as the default if measured faster, and last a final gate rerun on the final develop plus a high-effort
      review.
    - Order: as agent slots free (cap 6), dependencies first; the final gate rerun and review come last.

43. **2026-12-30: solver work beyond sbmlsim-core, libroadrunner, SUNDIALS and OpenCOR (owner, one round of
    questions), after decision 42's queue and before the final gate rerun.**
    - Scale: sparse direct LU in the implicit integrators (KLU-like, symbolic factorization reused across steps and
      lanes), matrix-free Newton-Krylov (GMRES with ILU / block-Jacobi preconditioning), variable-order Adams for
      non-stiff problems, checkpointed adjoints.
    - Parity: stochastic simulation (Gillespie direct, tau-leaping; seeded, batched), metabolic control analysis
      (elasticities, flux and concentration control coefficients), robust steady state (damped Newton with line search
      / trust region, automatic moiety conservation, continuation fallback), DAE forward and adjoint sensitivities plus
      forward Radau5 sensitivities.
    - Beyond: GPU / WebGPU lanes (wgpu; CPU stays the reference), ahead-of-time per-model code generation (measured
      against the tapes), automatic Jacobian / sensitivity sparsity with graph coloring, per-lane stiffness switching
      (bit-reproducible).

44. **2026-12-30: failing gates (owner, one round of questions).** R-B5 losses accepted as it stands: 172 of 176
    measured, the 4 failing cases kept in the record (rosenbrock_bounded/huber/0.1 at 1.9e-10 of 1e-10, core 7.5e-11
    and SciPy 1.1e-10 off a 60-digit solution; 3 rosenbrock_max_nfev/1.5 stopping on budget, SciPy differing with
    itself under reversed rows); no tolerance changed. G1 no-floor row: rerun on current develop with the
    simulation+newton reference (decision of 2026-12-27). Reader L1: the 13 files where libroadrunner's CVODE does
    not converge get another reference (the files' own expected results, or a second reference simulator, never the
    core); without one they stay not run; L1 and L3 rerun after #5.

45. **2026-12-30: integration step 10 accuracy accepted (owner).** At the MCMC runs' tolerances (1e-8) the core's
    log density differs from libroadrunner's by up to 3.7e-5 relative at sampled points (solver error, the core's
    about 5x libroadrunner's there; 2.5e-6 absolute at 1e-12). Accepted as tolerance-proportional error: no
    investigation, no default changed; users tighten tolerances when they need more.

46. **2026-12-30: time-resolved network weights (owner; PhosKinTime #125, phoskintime-core #12).** Both are built
    now, before phoskintime-core's release (#125 on `core-replacement`). α(t), β(t) (ptmweight: one value per data
    time, first-difference penalty over τ = ln(1 + t/t₁), L2 or L1) enter PhosKinTime piecewise-linearly in τ, end
    values held, breakpoints at the data times, for L2 and L1 results alike. Static weights stay the default
    (`weights = "static" | "time_resolved"`). TF-degree normalisation by the static s; `dirichlet` and
    `weight_smoothing` refused by name in time-resolved mode. A time-resolved run reports: static vs time-resolved on
    PhosKinTime's own criterion; ptmweight's multistart bands per edge; provenance in metadata.json (λ_α, λ_β,
    selection rule, penalty, bundle sha256); a warning when β_j(t) changes sign. The documentation explains three
    readings of α(t) besides dynamics counted twice (a real time-varying network, effective activity correcting the
    drive proxy, identifiability over time), with outputs for each: a handover table (dominant kinase per site and
    time, changes only where bands do not overlap), a drive-correction view (spread of α_ik(t) across a kinase's
    sites), and a resolved-edge mask (edges with bands wider than a set fraction marked unresolved, optionally held
    static). Input tables (owner, after ptmweight's proposal): PhosKinTime reads ptmweight's bundle contract 1.3 as
    it exists (tables/edge_weights_t.parquet, tables/regulator_weights_t.parquet, manifest.json `smooth` and
    `selected` blocks, sha256 per file); 1.2 bundles keep working. Proposed additions used when present: `time_index`
    (join on it, else exact match of time labels), `t1` and `time_unit` (else t1 = first positive data time in minutes,
    with a warning), an `interpolation` note (a bundle naming another rule is refused). Adding them to ptmweight is
    for ptmweight's own session, on the owner's word there. PEtab benchmark follow-ups (#11, owner): per-measurement
    observable/noise parameters, parameter-valued conditions, condition/event/initial-assigned values, t = inf data,
    parameter-valued piecewise switch times as breakpoints, Giordano with the collection's own atol where it gives
    one (written before rerunning), Borghans investigated.

47. **2026-12-30: control analysis after PySCeSToolbox (owner, one round of questions), with decision 43.** Our own
    implementation (PySCeSToolbox is BSD-3; PySCeS's licence unverified, Maxima likely GPL: neither is a
    dependency). Core: numeric flux, concentration and response coefficients at steady state from the reduced
    Jacobian, the summation and connectivity theorems as tests; the thermodynamic/kinetic elasticity split for rate
    laws of the form v = f(X)(1 - Gamma/Keq), refused by name where the split is not unique; symbolic control
    coefficients (control patterns) from the tapes for small models; supply-demand rate characteristics (clamp one
    species, scan it, supply and demand rates and their elasticities). PhosKinTime, after integration step 13:
    time-resolved response coefficients d ln x(t) / d ln u_k from forward sensitivities; futile-cycle diagnostics per
    site (phosphorylation and dephosphorylation flux, net vs cycling flux, implied ATP turnover); the split of each
    site's inflow elasticity into kinase drive and substrate/occupancy (mass action) over time; supply-demand per
    phosphoform, mainly near the pre-stimulus rest. Sources: doi:10.1093/bioinformatics/btx567,
    doi:10.1021/jp108412s, doi:10.1093/bioinformatics/btq141.
48. **2026-12-30: integration step 13 blockers (owner, one round of questions).** Of the 47 core-forced failures,
    39 are sbmlsim/roadrunner records (now run only there), 4 assert the engine, 4 are real; the default is not
    switched yet. (1) test_time_resolved (core states differ up to 5.6e-7 between export and fit grids, bound 5e-8):
    **dense output in the core** -- an option under which the step sequence does not depend on the output times
    (output by interpolation), turned on by PhosKinTime; the 5e-8 test stays; cost and accuracy measured. (2)
    `log_det_F` of a Fisher matrix singular at `rank_tol` is **-inf** (PhosKinTime d32a12de). Then the flip.
49. **2026-12-30: PhosKinTime #125 judgement calls (owner, one round of questions).** t1 fallback (a bundle without t1):
    **the first positive time difference, as ptmweight** (replaces decision 46's first positive time), with a warning.
    Static vs time-resolved: at the same θ, plus an optional `weights_static_run`; no automatic refit. Kept: edges a
    bundle leaves unresolved keep whole static rows (Σα kept); `kinopt_alpha_source` other than workbook and a
    renormalising `remove_edge` are refused in time-resolved mode. Parameter tables and loop gains show α(t).
50. **2026-12-30: the web front end for any SBML model (owner, two rounds of questions).** Own contract `pktbundle/1`
    (no `panelbundle/8` reader); sbmlsim-web's scope (PK/PD-shaped) is not the limit. Inputs opened in the page (the
    Rust readers in wasm): SBML files, COMBINE/OMEX with SED-ML (its experiments and plots), PEtab problems (data per
    condition, fits in the page), and `pktbundle/1`. Views: network diagram (values/fluxes over time), steady states
    and 1-D/2-D scans and phase planes, bifurcation (pkt-bif), sensitivity (local, Morris/Sobol) and control
    coefficients (decision 47). Uncertainty: bands from parameter sets, draws from declared distributions (incl.
    PEtab priors), per-set readouts with histograms and box spreads, stochastic ensembles once SSA lands (decision
    43). Fitting in the page with progress and cancel. Keeping and sharing: OPFS workspace, export as OMEX/SED-ML,
    state in the link, CSV and SVG/PNG figures.
51. **2026-12-30: beyond the sbmlsim stack (owner, two rounds of questions after inspecting sbmlsim, sbmlutils,
    sbmlsim-core), all before the release (added to the queue before the final gate rerun).**
    - Structure: structural identifiability (Lie-derivative/rank tests on the tapes), stoichiometric analysis
      (moieties, null spaces, dead ends, elementary flux modes for small networks), model reduction (time-scale
      separation, lumping, pruning, with an error bound checked by simulation), run diagnostics (stiffness ratio,
      step-limiting states, conditioning, failure reasons, a suggested solver).
    - Inference: HMC/NUTS on the adjoints (chains on lanes, R-hat, ESS), SMC/ABC, Bayesian optimal design (expected
      information gain), model selection (AIC/BIC with profiles, evidence by bridge sampling, cross-validation
      across conditions).
    - Hybrid and authoring: neural-network terms in rate laws trained with the adjoints (PEtab SciML read and
      written), SBML units checked in Rust, a model authoring API (Rust, Python, the page) writing valid SBML,
      annotations kept and edited and SBML validation rules checked natively.
    - Populations: virtual populations (distributions, copulas, covariates, acceptance on outputs), polynomial
      chaos, rare-event estimation (importance sampling, subset simulation).
    - Reproducibility: run certificates (hash of model, options, engine version and output bits), semantic model
      diff with the outputs a change moves, regression verify (bit for bit or within a tolerance), credibility
      records (ASME V&V 40) with a scorecard.
    - Interop: `pktcore serve` (JSON-RPC jobs, progress, results), a Jupyter widget of the page's panels, Antimony
      read/write, CellML import, BioNetGen network expansion, R and Julia bindings over the C ABI.
    - Scale: checkpoint/resume of long fits, samplers and scans; a content-addressed result store keyed by the run
      certificate. Not chosen: many hosts.
52. **2026-12-30: release 0.1.0 with the current scope (owner, one round of questions).** Decisions 43, 47 and 51 move
    to 0.2+; the web phases and the BioModels benchmark go in only if finished and reviewed before the final gates.
    The final gate rerun, the review and the packaging start now, beside the running work. Wheels for Linux x86-64
    and aarch64 (manylinux_2_28), macOS arm64 and x86-64, Windows x86-64, each built and tested in CI. The crate
    `pkt-wasm` is published as `pkt-wasmism` (`pkt-wasm` is taken on crates.io; the library keeps `pkt_wasm`).

## Provisional

- 2026-12-28 `libm` (merge `e3ba95d`): `hypot` was also routed through `libm` and banned by the lint test,
  though not on the ACCEPTANCE list (it is not exactly rounded, so its bits differ by platform; same intent as the
  bullet). `crates/pkt-sbml/src/mathml.rs` keeps std `powf` for number parsing (pkt-sbml is outside the bullet's
  crate list).

- **G1 floor row source (provisional, 12-28 13:40):** recorded from marvin's run, which passes 25/25. It uses the same command, binary and tolerance as arthur's run. On arthur all 101 methylation_chain reference solves hit PhosKinTime's 60 s wall limit under host load, so that mechanism is "reference timed out" there, neither pass nor fail. Both result files are kept.

- 2026-12-28 B4 FD step (worker commit ddb1536): the ln-theta FD step started at 1e-6 for theta near 1; fixed in the
  FD protocol, tolerances unchanged, written into ACCEPTANCE before the full run (smoke fails 9 to 7 per case).

- 2026-12-28 B4 N6 reference (worker commit 2cb43e3): the roadrunner reference kept stale initial assignments;
  fixed in the reference protocol, tolerances unchanged.

- 2026-12-28 B9 gate (worker): the first run's 1e7 pseudo-time limit left 600 of 624 rest states unaccepted; the
  limit was removed and the reference and the scan/steady part rerun (same verdict). Protocol fix, tolerance unchanged.

## Stacked

- 2026-12-28 B4 design rows (checks N2, E3, N6) [note: the unattended full B4 run was stopped at 11:25 after its worktree was removed under it; no result file; the whole B4 gate reruns after this decision]: even with rows from states positive at t = 0, many row
  outputs do not depend on most parameters (often constant outputs). The core gives exactly 0; the FD of the ln fold
  change picks up step-control noise (up to ~2e-4) that never converges, so those columns are "not converged" = fail.
  Proposed (agent): a column the core gives as exactly 0 passes when the parameter is structurally absent from the
  rows' outputs (proved from the tapes) or the FD successive changes show noise only. This is a new pass condition,
  so it waits for the owner. Until then N2/E3/N6 stay not run; check 1 is recorded by its rule (one FD-noise column on
  dirichlet_tf_weights = fail), bands are judged as written.
- 2026-12-28 SBML writer validation (X1/X3): with the writer now validating its output (X3: refuse on any error),
  79 model-target pairs that were written before are refused for unit errors (10541 at L1v1, L1v2, L2v1-v3; 10532 at
  L1v2; libSBML reports them as errors too). sbml_writer_levels is recorded as fail. Options: keep refusing (current),
  have the writer emit units, or exempt unit rules. Waits for the owner (changes a pass condition).
- 2026-12-28 fbc to cobra: the owner chose "match libSBML", but the branch departs where libSBML loses data or writes
  invalid output (keeps fbc v2 bounds, integer v3 charges; adds to notes; refuses comp/layout by name; converts v3
  content). So 4 equal / 373 differing. Either make it match libSBML literally, or accept these departures. Waits for
  the owner.
- 2026-12-28 B3 part n: two_site_groups has 1 of 101 samples at 1.22 of the bound against sbmlsim Scan at rtol 1e-10;
  the core moves 0.011 of the bound between 1e-10 and 1e-12, so the gap looks to be on the reference side. Recorded as
  fail; a tighter reference tolerance would be a protocol change, so it waits for the owner.
- 2026-12-28 SBML reader gate N: it runs the rewritten L3v2 file in libroadrunner, while the ACCEPTANCE bullet says
  "trajectories of the core model". Either accept libroadrunner for N, or rerun N with the core engine. Until then the
  reader N verdicts carry this note. (After merging the validating writer, gates/x3_converters.py needs a rerun.)
- 2026-12-28 G1 default start on the libm binary: kinase_complex fails 3 of 101 draws (worst 1.73 of the bound). Cause
  (worker, checked): per-lane step control (309ee30), not libm; the same draws run alone on 56c8e62 fail identically.
  So the per-lane default makes G1 default start fail. Options: keep per-lane and record G1 as fail, tighten the core's
  default tolerance for G1, or revert the default to shared step control. Waits for the owner.
- 2026-12-28 B8 global sensitivity: (1) approve the tolerances in docs/B8_ACCEPTANCE_PROPOSAL.md (estimators and
  scan outputs 1e-6; new: end-to-end Sobol/FAST indices 1e-4 absolute, Morris mu_star within the propagated output
  difference); (2) PhosKinTime passes local_optimization=True without optimal_trajectories, so SALib does no
  optimisation; the core matches by default and optimises only with candidates= (keep?); (3) a failed sample gives NaN,
  PhosKinTime aborts Morris: its call site should check failed and keep aborting (right?); (4) the gate caps each
  mechanism at its first 8 varying constants (enough?). Full gate not run until approved.
- 2026-12-28 Python tests after libm (3 fail on develop): the sbmlsim-compatible backend (scales="sbmlsim") takes
  bounds from the core's libm box, while sbmlsim uses platform math, so values can differ by one ulp at a bound.
  test_backend.py:1208 (a forward step landing exactly on sbmlsim's bound now counts as past it), test_backend.py:1627
  (asserts libm and core bounds differ, now equal by construction), test_native.py:214 (residual rebuilt with platform
  math.log). Options: (a) the backend reproduces sbmlsim's platform-math box with Python math and clips into the core
  box (fixes 1208 without changing it); 1627 and 214 restated to libm; or (b) accept the one-ulp difference and restate
  all three. Tests stay failing until decided.
  Also test_b7.py:158: since libm the Laplace covariance is symmetric only to 2.4e-14 relative; the document holds
  (c + cT)/2, so the check at rtol 1e-14 fails. A worker restated it as exact equality with (c + cT)/2, which drops the
  bound on the asymmetry; not merged (that would weaken the check). Options: accept the larger asymmetry (a new bound),
  or symmetrise c in the core as well.
- 2026-12-28 B2 steady state (docs/B2_ACCEPTANCE_PROPOSAL.md): approve the proposal and its tolerances
  (max_real_eigenvalue in rest_report at 1e-5 relative, since PhosKinTime's Jacobian is a finite difference), and:
  (1) max_time limits the search's pseudo-time, not simulated minutes as in PhosKinTime (accept, or a real integration
  = method change?); (2) converged-but-refused gives status "converged", accepted=False, where PhosKinTime says
  "rejected" (keep four statuses?); (3) rest_report evaluates initial assignments from y, PhosKinTime uses its current
  instance; (4) wall_time refused on wasm32; past it the stability check is skipped and a state may be accepted with
  stability_checked=False, as PhosKinTime does. Gate not run until approved.
- 2026-12-28 B9 browser engine (docs/B9_ACCEPTANCE_PROPOSAL.md): (1) approve the proposal (wasm = native bit for bit
  per sample; same bits for any worker count or chunk size); (2) may a test-only headless browser driver (e.g.
  Playwright) be added for the isolation/OPFS check?; (3) bundle contract: provisional pktengine/1 (engine + models)
  until A1 decides; (4) package web/ and the Node runner in the wheel?; (5) fit in the browser wanted?; (6) copy
  alignwave's vendored coi-serviceworker (MIT) for header-less static hosts? Gate not run until approved.

## 53 (owner 2026-12-30): sbmlsim-compat libm tests are Linux-only

The two tests that reproduce sbmlsim with `scales="sbmlsim"` from glibc-measured tables (stencil box, prior refusal)
fail on macOS and Windows, whose `log` differs from glibc's by an ulp at some bounds. Decision: run them on Linux only
(`GLIBC_ONLY` in python/tests/test_backend.py), documented in docs/INTEGRATION.md; the compat mode keeps the platform's
`log`. Found by release run 52822845166.

## 54 (owner 2026-12-30): simulation default stays SDIRK4 for 0.1.0

The final rerun's G1 default start failed with KenCarp5 as simulation default (sequential 21, combinatorial 5 of 101
draws; worst 6.2x of the bound). Diagnosis (sequential's 21 failing + 10 passing draws, combinatorial's 5 + 10,
libroadrunner 1e-12): KenCarp5 controls each step to tolerance, but over ~300 steps the errors add up on small states
(1.8e-9 against a bound of ~3e-10 near 2e-4); SDIRK4 passes (worst 0.18) with ~12x more steps (3682 vs 308), its
error estimate being cautious. Newton tolerance 1e-5: no change; KenCarp4: 9 of 31 fail; KenCarp5 at atol 1e-12: 4
of 31 fail scored with the gate's floor (which follows the core's atol). The same cause is behind PB's four KenCarp5
global-error cases. Decision: simulations default to SDIRK4, fits stay KenCarp5 (G3); KenCarp5 stays selectable. 0.2:
a default that accounts for global error (calibrated tolerance per method). `pktcore run` jobs take `newton_tol`.

