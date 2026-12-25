# GATES — status

Tolerances: `ACCEPTANCE.md` (fixed before measuring; protocol details added later are listed there, none changes
a tolerance, except the owner amendments listed there with what was measured before them). Status is `pass`, `fail`
or `not run`; each with its command and result file. Unit tests passing is not validation.

**G1 reference amended (owner, 2026-12-24):** libroadrunner at rtol = atol = 1e-12 (was 1e-10; at 1e-10 it was
1–4e-6 off on kinase_complex), floor = the larger of the two runs' atol (1e-10). The default-start row is the
rerun at 1e-12 (2026-12-25); the other G1 rows were made at the 1e-10 reference and stand as recorded until their
reruns replace them.

Reference: PhosKinTime **v0.7.4** (`aed9450`, released; `.ref-env-074`, the `.ref-env` pins otherwise) for every
gate (owner, 2026-12-23). G1 is being rerun against it (the v0.7.3 results are kept under `runs/`, not gates).
G3 data sets: k1s10 and the multi-site `tgfb_net_small_k1` (owner, 2026-12-23; k1 reference fits requested).
k1s10 = AKT1 and its 10 top sites (10 proteins, one site each, 30 states, 61 estimated ln θ, 210 measurements); four
mechanism families, each its own PhosKinTime run (distributive = the rows without a family suffix).

| Gate | Case | Status | Result file | Command |
|---|---|---|---|---|
| G1 | 25 mechanisms × 100 random θ, default start | **pass** at the amended reference (libroadrunner rtol = atol = 1e-12, rule `1e-6 max|ref| + 1e-10`): 25 of 25 mechanisms, 101 draws each (the start θ + 100 random), every trajectory within its bound; closest to the bound: kinase_complex 0.69, two_site_groups 0.23, methylation_chain 0.13 of it. Core binary `854a8d4` (sha256 a30529518aa1…), default method, rtol 1e-8 / atol 1e-10. Before the amendment (1e-10 reference): kinase_complex failed 8 of 101 draws, the reference's error (`gates/results/g1_reference_check.json`) | `gates/results/g1_random.json` | `PKTCORE_GATE_BIN=runs/pktcore-run-854a8d4 .ref-env-074/bin/python -I gates/g1_random.py --work runs/g1_12_def --out runs/g1_12_def.json`, copied to the result file |
| G1 | same, steady_state_all | **fail** at the amended reference (libroadrunner rtol = atol = 1e-12, rule `1e-6 max|ref| + 1e-10`): 25 of 25 mechanisms fail; of 2525 draws 2115 pass, 207 fail, 155 not exported by the reference, 48 failed in the core. Most failing draws are 1e-5..1e-4 of the largest value; outliers kinase_complex (69 of 101 fail, worst 0.17), drug_inhibitor (reference overflow, worst 3e138), site_weighted_activity* (most draws not exported). Core binary `854a8d4` (sha256 a30529518aa1…), default method, rtol 1e-8 / atol 1e-10. Earlier run at the 1e-10 reference: also 25 of 25 fail | `gates/results/g1_random_steady.json` | `PKTCORE_GATE_BIN=runs/pktcore-run-854a8d4 .ref-env-074/bin/python -I gates/g1_random.py --policy steady_state_all --work runs/g1_12_steady --out runs/g1_12_steady.json`, copied to the result file |
| G1 (method) | 25 mechanisms × 100 random θ, default start, `--method bdf` (informs the simulation default, not the gate) | **fail** against v0.7.4 under the amended rule: sequential 7, combinatorial 1, kinase_complex 8, methylation_chain 2 (+6 undetermined), primed_site 1, two_site_groups 15 failing draws of 101; 19 pass | `gates/results/g1_random_bdf.json` | `.ref-env-074/bin/python -I gates/g1_random.py --method bdf --work runs/g1_074_bdf`; rescored: `python3 gates/g1_rescore.py gates/results/g1_random_bdf.json` |
| G2 objective | k1s10: θ_start, 20 sbmlsim fits, 20 core fits (KenCarp5 + TRF, `8819320`) (41 points) | **pass** (41/41, worst 5.9e-9 vs 1e-6; objective, data, prior, per modality; earlier run on SDIRK4 fits: 5.9e-9, `7933b92`) | `gates/results/g2_objective_k1s10.json` | `.ref-env-074/bin/python gates/g2_objective.py ...` (in the file) |
| G2 Jacobian | k1s10 at the reference best (start 13) | **pass** (61/61 columns, worst 3.6e-8 vs 1e-5; KenCarp5, `7ade51a`; earlier SDIRK4: 3.4e-8) | `gates/results/g2_jacobian_k1s10.json` | `pktcore jaccheck ...` (in the file) |
| G2 Jacobian | k1s10 at θ_start | **pass** (61/61, worst 3.9e-8, no column at its FD noise floor; earlier SDIRK4 run `8ae6793`: worst 1.0e-7 with one column at its noise floor, owner rule 2026-12-23; before that rule: fail 60/61) | `gates/results/g2_jacobian_k1s10.json` | in the file |
| G2 objective | k1s10 sequential / combinatorial / saturation, 41 points each (SDIRK4 fits, `7933b92`) | **pass** (worst 5.9e-9 / 5.4e-9 / 6.6e-9; measured against 1e-8, also below 1e-6) | `gates/results/g2_objective_k1s10_<family>.json` | in the files |
| G2 Jacobian | same families, at the reference best | **pass** (61/61 each, worst 3.4e-8 / 3.4e-8 / 3.3e-8) | `gates/results/g2_jacobian_k1s10_<family>.json` | in the files |
| G2 Jacobian | same families, at θ_start | **pass** (61/61 each; worst 1.0e-7 / 3.0e-7 / 8.7e-8; 1 / 2 / 0 columns at their FD noise floor 1.1e-7..2.6e-7, owner rule; before it: sequential and combinatorial fail) | same | in the files |
| G2 order | state / parameter / observable names and positions vs PhosKinTime v0.7.4 (the 8 G3 data sets and `tgfb_net_small_tf`, the 4 conformance models, PhosKinTime's golden and gate-1 synthetic problems) | **fail**: 43 pass, 0 fail, 5 refused (4 `likelihood/*/estimated`: noise that depends on estimated parameters or states; `objective_rows/two_conditions`: placeholder noise / observable parameters); refused is not a pass. Simxml and JAX cases check states only (recorded per case); measurement-row order is an importer check, outside the verdict | `gates/results/g2_order.json` | `.ref-env-074/bin/python -I -B gates/g2_order.py --work <work> --stored <problems>` |
| G2 goldens | PhosKinTime v0.7.4's goldens reproduced per value at 1e-6 (core rtol = atol = 1e-10) | **fail**: 69 pass, 5 fail, 5 refused (the 5 problems above), 36 outside the core's scope with reasons (SBML / PEtab / CSV writing, hashes, input tables, reaction plans). Fails: `v0_7_1` and `pre_v29` sequential `rhs.json`, one Jacobian entry each (5.9e-6; a central difference of the core's rates sides with the core, 1.9e-9); `v0_7_1` sequential and saturation observables, 3 values (1.06-1.09e-6; the goldens were made at 1e-8, PhosKinTime rerun tight agrees with the core to 1.6e-10); `prior_groups` mean, 22 `term` values (0.185: PhosKinTime's `Prior.term` divides by n_free, its objective by n; the core matches the objective) | `gates/results/g2_goldens.json` | `.ref-env-074/bin/python -I -B gates/g2_goldens.py --work <work>` |
| G3 | k1s10, 20 starts (the reference's own x0), best objective + convergence rate, both scored by PhosKinTime's objective at 1e-10 | **pass** (KenCarp5 + TRF with faer's SVD, fits `ba03b67`, 2026-12-25: best −7.5e-8 rel, rate 20/20 vs 18/20; earlier: TRF with basin's SVD `8819320` −7.5e-8, 20/20; SDIRK4 `7933b92` −7.5e-8, 20/20) | `gates/results/g3_fit_k1s10.json` | `python3 gates/g3_fit.py ...` (in the file) |
| G3 | k1s10 sequential / combinatorial / saturation, same protocol | **pass** (KenCarp5 + TRF with faer's SVD, fits `ba03b67`, 2026-12-25: best rel −7.5e-8 / −7.7e-8 / −4.4e-7; rate 20/20 each vs 18/20 / 17/20 / 3/20; earlier SDIRK4 fits `7933b92`: the same) | `gates/results/g3_fit_k1s10_<family>.json` | in the files |
| G3 | k1s10 fitted parameters, profiles, Laplace, MCMC | not run (no reference: the PhosKinTime uncertainty runs for k1s10 were cancelled by the owner) | — | — |
| G2 objective | tgfb_net_small_k1 distributive / combinatorial / sequential / saturation (multi-site, 132 estimated ln θ), 41 points each, core fits KenCarp5 + TRF | **pass** (41/41 each; worst 3.7e-9 / 4.5e-9 / 1.6e-9 / 2.5e-8 vs 1e-6. Saturation against the earlier 1e-8: 38/41 — the reference's own error at 1e-10, see ACCEPTANCE.md, owner decision 2026-12-24) | `gates/results/g2_objective_k1[_<family>].json` | in the files |
| G2 Jacobian | same four, at the reference best (starts 13 / 3 / 7 / 0) | **pass** (132/132 each; worst 3.3e-8 / 3.4e-8 / 5.3e-8 / 3.4e-8; `7ade51a`: before the Newton-floor fix the FD reference solves at 1e-13 failed on three of them) | `gates/results/g2_jacobian_k1[_<family>].json` | in the files |
| G2 Jacobian | same four, at θ_start | **pass** (132/132 each; worst 2.8e-7 / 3.6e-8 / 3.3e-8 / 6.2e-8; distributive: 5 columns at their FD noise floor ≤ 1.5e-7, owner rule) | same | in the files |
| G3 | tgfb_net_small_k1 distributive / combinatorial / sequential / saturation, 20 starts, same protocol | **pass** (KenCarp5 + TRF with faer's SVD, fits `ba03b67` (rerun on `2b8f06d`, after shared lanes and 8-lane Jacobians: all 160 fits of the 8 G3 data sets bit-identical to `ba03b67`'s), scored 2026-12-25 after the v0.7.4 reference checkout was rebuilt from `aed9450`, prior file sha256 as the runs record it: best rel −5.9e-8 / −7.9e-8 / −4.3e-8 / −9.7e-7; rate 9/20 vs 7/20, 7/20 vs 7/20, 5/20 vs 5/20, 18/20 vs 2/20; earlier with basin's SVD, fits `0723ad1` / `e921385`: the same figures) | `gates/results/g3_fit_k1[_<family>].json` | in the files |
| G3 (optimizer) | the 8 G3 data sets above with `--optimizer ptrf` (pkt-trf, structure Auto: the block-angular factorisation where certified, else dense; the fit default since the owner decision of 2026-12-25, which accepts this result for the default; the verdict stands) | **fail**: 7 of 8 pass; tgfb_net_small_k1_combinatorial fails the rate, 6/20 vs the reference's 7/20 (its best −7.9e-8 rel passes): start 13 ends at the second optimum where basin's TRF reaches the best; the others: best rel within −4.4e-7..−4.3e-8, rates k1s10 20/20 ×4, k1 9/20, sequential 6/20 vs 5/20, saturation 18/20. Binary `d80ba72` (fits only, `G23_SKIP_JAC=1`); the same verdict as the dense path at `2b8f06d` (kept in the file as `earlier`). Summed per-start fit time (16 threads, a shared machine, indicative): k1s10 16.2 s, k1 41.9 s, k1 saturation 435.6 s; the dense path at `2b8f06d` 19.0 / 54.8 / 606.2 s, basin's TRF there 21.0 / 64.9 / 674.4 s | `gates/results/g3_fit_ptrf.json` | `runs/g3ptrf2/run_all.sh` (in the file) |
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
- Fit optimizer: the G2/G3 rows other than "G3 (optimizer)" were measured with basin's TRF, then the fit default.
  Since the owner decision of 2026-12-25 the default is pkt-trf (`ptrf`); to rerun those rows as measured, pass
  `PKTCORE_FIT_ARGS="--optimizer trf"` to `gates/g23_dataset.sh` (each result file records its optimizer).
- G2 objective tolerance is 1e-6 since the owner decision of 2026-12-24 (every reference comparison 1e-6; the
  Jacobian check stays 1e-5). Results measured earlier against 1e-8 are listed with that.
- Committed results are written by `gates/collect_g23.py` from `runs/g23/<dataset>/`: Jacobian columns numbered in
  x order, no parameter names, no local paths; a superseded file's status stays under `earlier` with its commit.
- G2 Jacobian at θ_start: owner decision 2026-12-23 allows FD noise of the measured level (rule in ACCEPTANCE.md);
  the results before the decision stay in each file (`before_owner_decision`).
- G1: owner decision 2026-12-23, the reference tolerance stays 1e-10 for every trajectory: the G1 fails stand.
  Superseded 2026-12-24 (owner): reference at rtol = atol = 1e-12, floor = the larger of the two runs' atol (ACCEPTANCE.md).
