# GATES — status

Tolerances: `ACCEPTANCE.md` (fixed before measuring; protocol details added later are listed there, none changes
a tolerance). Status is `pass`, `fail` or `not run`; each with its command and result file. Unit tests passing is
not validation.

Reference: PhosKinTime v0.7.3 (`decf22d`, `.ref-env`) where it can run the case. **tgfb_net_small_k1s10** cannot be
built by v0.7.3; its reference is v0.7.4 (`aed9450`, `.ref-env-074`, same pins otherwise) — **pending owner
confirmation**; until then the k1s10 results below are provisional.

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| G1 | 25 mechanisms × 100 random θ, default start | **fail** (running; so far 4 mechanisms fail: combinatorial, kinase_complex, methylation_chain, primed_site) | `gates/results/g1_random.json` (partial) | `.ref-env/bin/python -I gates/g1_random.py` (tmux `g1`) |
| G1 | same, steady_state_all | **fail** (running) | `gates/results/g1_random_steady.json` (partial) | `.ref-env/bin/python -I gates/g1_random.py --policy steady_state_all --work runs/g1_random_steady --out gates/results/g1_random_steady.json` (tmux `g1ss`) |
| G2 objective | k1s10: θ_start, 20 sbmlsim fits, 20 core fits (41 points) | **pass** (41/41, worst 5.9e-9 vs 1e-8; objective, data, prior, per modality) | `gates/results/g2_objective_k1s10.json` | `.ref-env-074/bin/python gates/g2_objective.py ...` (in the file) |
| G2 Jacobian | k1s10 at the reference best (start 13) | **pass** (61/61 columns, worst 3.4e-8 vs 1e-5) | `gates/results/g2_jacobian_k1s10.json` | `pktcore-fit jaccheck ...` (in the file) |
| G2 Jacobian | k1s10 at θ_start | **fail** (60/61; one FD column does not converge: FD noise 1.7e-7 > the 1e-7 agreement rule; the core is within 1.3e-7 of each FD column) | `gates/results/g2_jacobian_k1s10.json` | same |
| G2 | state / parameter / observable order; PhosKinTime goldens | not run | — | — |
| G3 | k1s10, 20 starts (the reference's own x0), best objective + convergence rate, both scored by PhosKinTime's objective at 1e-10 | **pass** (best: core 0.0357690009766 vs ref 0.0357690036716, −7.5e-8 rel; rate 20/20 vs 18/20) | `gates/results/g3_fit_k1s10.json` | `python3 gates/g3_fit.py ...` (in the file) |
| G3 | k1s10 fitted parameters, profiles, Laplace, MCMC | not run | — | — |
| G3 | shape B, tgfb_net_measured, TNBC | not run | — | — |
| G4 | speed / memory vs `bench/baseline_scipy.py` | not run | — | — |
| G5 | robustness | not run | — | — |
| G6 | opt-in proposal | not run | — | — |

Notes
- G3 k1s10: the core fit ran sdirk4 at rtol = atol = 1e-8 (the reference fit's tolerances), basin TRF with
  ftol = xtol = gtol = 1e-12 and 100·n_x evaluations, 20 threads, wall 72 s. The reference's start 10 exhausted its
  budget and start 18 reports convergence 3.9e-6 above its best. This is **not** a speed comparison (G4).
- G2 Jacobian at θ_start: a fail under the fixed protocol; whether the protocol's FD convergence rule should allow
  for the FD noise floor is the owner's decision. The trace is in the result file.
