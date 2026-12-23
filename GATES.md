# GATES — status

Tolerances: `ACCEPTANCE.md` (fixed before measuring; protocol details added later are listed there, none changes
a tolerance). Status is `pass`, `fail` or `not run`; each with its command and result file. Unit tests passing is
not validation.

Reference: PhosKinTime **v0.7.4** (`aed9450`, released; `.ref-env-074`, the `.ref-env` pins otherwise) for every
gate (owner, 2026-12-23). G1 is being rerun against it (the v0.7.3 results are kept under `runs/`, not gates).
G3 data sets: k1s10 and the multi-site `tgfb_net_small_k1` (owner, 2026-12-23; k1 reference fits requested).
k1s10 = AKT1 and its 10 top sites (10 proteins, one site each, 30 states, 61 estimated ln θ, 210 measurements); four
mechanism families, each its own PhosKinTime run (distributive = the rows without a family suffix).

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| G1 | 25 mechanisms × 100 random θ, default start | running against v0.7.4 (v0.7.3 run: fail, 4 mechanisms: combinatorial, kinase_complex, methylation_chain, primed_site) | `gates/results/g1_random.json` (partial) | `.ref-env/bin/python -I gates/g1_random.py` (tmux `g1`) |
| G1 | same, steady_state_all | running against v0.7.4 (v0.7.3 run stopped, superseded; partial: fail) | `gates/results/g1_random_steady.json` (partial) | `.ref-env/bin/python -I gates/g1_random.py --policy steady_state_all --work runs/g1_random_steady --out gates/results/g1_random_steady.json` (tmux `g1ss`) |
| G2 objective | k1s10: θ_start, 20 sbmlsim fits, 20 core fits (41 points) | **pass** (41/41, worst 5.9e-9 vs 1e-8; objective, data, prior, per modality) | `gates/results/g2_objective_k1s10.json` | `.ref-env-074/bin/python gates/g2_objective.py ...` (in the file) |
| G2 Jacobian | k1s10 at the reference best (start 13) | **pass** (61/61 columns, worst 3.4e-8 vs 1e-5) | `gates/results/g2_jacobian_k1s10.json` | `pktcore-fit jaccheck ...` (in the file) |
| G2 Jacobian | k1s10 at θ_start | **pass** (61/61, worst 1.0e-7; one column taken at its FD noise floor 1.7e-7, allowed by the owner 2026-12-23; before that decision: fail 60/61) | `gates/results/g2_jacobian_k1s10.json` | in the file |
| G2 objective | k1s10 sequential / combinatorial / saturation, 41 points each | **pass** (worst 5.9e-9 / 5.4e-9 / 6.6e-9) | `gates/results/g2_objective_k1s10_<family>.json` | in the files |
| G2 Jacobian | same families, at the reference best | **pass** (61/61 each, worst 3.4e-8 / 3.4e-8 / 3.3e-8) | `gates/results/g2_jacobian_k1s10_<family>.json` | in the files |
| G2 Jacobian | same families, at θ_start | **pass** (61/61 each; worst 1.0e-7 / 3.0e-7 / 8.7e-8; 1 / 2 / 0 columns at their FD noise floor 1.1e-7..2.6e-7, owner rule; before it: sequential and combinatorial fail) | same | in the files |
| G2 | state / parameter / observable order; PhosKinTime goldens | not run | — | — |
| G3 | k1s10, 20 starts (the reference's own x0), best objective + convergence rate, both scored by PhosKinTime's objective at 1e-10 | **pass** (best: core 0.0357690009766 vs ref 0.0357690036716, −7.5e-8 rel; rate 20/20 vs 18/20) | `gates/results/g3_fit_k1s10.json` | `python3 gates/g3_fit.py ...` (in the file) |
| G3 | k1s10 sequential / combinatorial / saturation, same protocol | **pass** (best rel −7.5e-8 / −7.7e-8 / −4.4e-7; rate 20/20 each vs 18/20 / 17/20 / 3/20) | `gates/results/g3_fit_k1s10_<family>.json` | in the files |
| G3 | k1s10 fitted parameters, profiles, Laplace, MCMC | not run (no reference: the PhosKinTime uncertainty runs for k1s10 were cancelled by the owner) | — | — |
| G3 | tgfb_net_small_k1 (multi-site) | not run (reference fits requested from the PhosKinTime session) | — | — |
| G3 | shape B, tgfb_net_measured, TNBC | not run | — | — |
| G4 | speed / memory vs `bench/baseline_scipy.py` | not run | — | — |
| G5 | robustness | not run | — | — |
| G6 | opt-in proposal | not run | — | — |

Notes
- G3 k1s10: the core fit ran sdirk4 at rtol = atol = 1e-8 (the reference fit's tolerances), basin TRF with
  ftol = xtol = gtol = 1e-12 and 100·n_x evaluations, 20 threads, wall 72 s. The reference's start 10 exhausted its
  budget and start 18 reports convergence 3.9e-6 above its best. Family fits: wall 79 / 75 / 57 s. These are
  **not** speed comparisons (G4). Saturation: the reference reports 20/20 converged, but only 3 starts end within
  1e-6 of its best. Distributive, sequential and combinatorial are one model here (one site per protein).
- G2 Jacobian at θ_start: owner decision 2026-12-23 allows FD noise of the measured level (rule in ACCEPTANCE.md);
  the results before the decision stay in each file (`before_owner_decision`).
- G1: owner decision 2026-12-23, the reference tolerance stays 1e-10 for every trajectory: the G1 fails stand.
