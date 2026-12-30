# Benchmarks

None of these timings is G4. G4 needs at least 5 runs per side on an idle machine (ACCEPTANCE.md).

## Simulation methods: time on the G1 jobs (2026-12-24)

- **Command:** `python3 bench/sim_methods.py --work runs/g1_074 runs/g1_074_steady --methods sdirk4 kencarp5 bdf lsoda --runs 7`; results `bench/results/sim_methods.json`.
- **What each cell is:** one `pktcore-run` call on one G1 batch (the 101 random-θ draws of one mechanism, 4 lanes,
  rtol = atol = 1e-10), wall time in seconds, median of 7 runs. Methods ran interleaved, the order rotated each
  round. Bold: the fastest method on that row. "lanes solved" is the same for every method on every row.
- **Binary:** sha256 `a30529518aa1…` = `target/release/pktcore-run` built by the script at its start from `e3e7be1`
  (the rest solve that projects only its polishing steps). Results file recorded at `5e22c1b`.
- **Machine:** AMD EPYC 7451 24-Core Processor (96 threads), shared with other sessions (load 7.3 before,
  2.0 after). Not G4.
- **Accuracy is not in this table.** G1 accuracy per method: SDIRK4 (the default) is `gates/results/g1_random.json`
  (fails kinase_complex only); BDF is `gates/results/g1_random_bdf.json` (below); KenCarp5 and LSODA have no G1 run yet,
  so neither is validated as a simulation default.

### Default start

| mechanism | lanes solved | SDIRK4 | KenCarp5 | BDF | LSODA |
|---|---|---|---|---|---|
| acetylation_mm | 101/101 | 5.57 | 0.955 | **0.436** | 0.707 |
| activator_repressor | 101/101 | 5.09 | 0.881 | **0.406** | 1.59 |
| activator_repressor_n2 | 101/101 | 5.18 | 0.886 | **0.405** | 1.6 |
| combinatorial | 101/101 | 18.1 | 3.3 | **1.17** | 1.34 |
| constant_mrna | 101/101 | 5.18 | 0.884 | **0.378** | 1.54 |
| dirichlet_tf_weights | 101/101 | 1.92 | 0.582 | **0.418** | 0.616 |
| dirichlet_weights | 101/101 | 5.67 | 0.958 | **0.431** | 0.551 |
| distributive | 101/101 | 5.79 | 0.959 | **0.414** | 0.524 |
| drive_without_gain | 101/101 | 5.45 | 0.916 | **0.403** | 0.632 |
| drug_inhibitor | 101/101 | 6.33 | 1.07 | **0.453** | 0.573 |
| fitted_mrna_start | 101/101 | 6.12 | 1.12 | **0.54** | 0.895 |
| kinase_complex | 101/101 | 16.6 | 4.72 | **1.59** | 2.48 |
| ligand_receptor | 101/101 | 5.83 | 0.972 | **0.421** | 0.531 |
| methylation_chain | 101/101 | 1130 | **248** | 268 | 248 |
| no_mrna_layer | 101/101 | 5.72 | 0.946 | **0.411** | 0.516 |
| nuclear_transport | 101/101 | 9.19 | 1.66 | **0.707** | 0.875 |
| observation_noise | 101/101 | 5.67 | 0.953 | **0.411** | 0.514 |
| observation_scale | 101/101 | 5.52 | 0.943 | **0.414** | 0.521 |
| primed_site | 101/101 | 17.7 | 3.26 | **1.15** | 1.35 |
| saturating_drive | 101/101 | 4.68 | 0.917 | **0.472** | 0.888 |
| saturation | 101/101 | 5.22 | 0.909 | **0.42** | 1.85 |
| sequential | 101/101 | 5.34 | 0.961 | **0.435** | 0.55 |
| site_weighted_activity | 101/101 | 23.5 | 2.67 | **0.507** | 2.02 |
| site_weighted_activity_fit_beta | 101/101 | 25.6 | 2.74 | **0.504** | 1.7 |
| two_site_groups | 101/101 | 5.81 | 1.02 | **0.441** | 0.532 |

### steady_state_all

| mechanism | lanes solved | SDIRK4 | KenCarp5 | BDF | LSODA |
|---|---|---|---|---|---|
| acetylation_mm | 101/101 | 5.14 | 0.871 | **0.38** | 1.63 |
| activator_repressor | 101/101 | 4.87 | 0.855 | **0.369** | 1.57 |
| activator_repressor_n2 | 101/101 | 4.94 | 0.863 | **0.369** | 1.44 |
| combinatorial | 98/99 | 16.2 | 2.93 | **1.01** | 2.76 |
| constant_mrna | 101/101 | 4.88 | 0.84 | **0.333** | 1.58 |
| dirichlet_tf_weights | 99/99 | 1.44 | 0.501 | **0.361** | 0.998 |
| dirichlet_weights | 100/100 | 5.05 | 0.86 | **0.363** | 1.56 |
| distributive | 101/101 | 5.31 | 0.881 | **0.363** | 1.39 |
| drive_without_gain | 100/100 | 4.78 | 0.81 | **0.344** | 1.66 |
| drug_inhibitor | 95/95 | 5.17 | 0.875 | **0.355** | 1.55 |
| fitted_mrna_start | 100/100 | 4.95 | 0.856 | **0.353** | 1.31 |
| kinase_complex | 94/98 | **1** | 1.03 | 1.12 | 1.05 |
| ligand_receptor | 101/101 | 5.3 | 0.884 | **0.373** | 1.41 |
| methylation_chain | 99/99 | 962 | 255 | 271 | **205** |
| no_mrna_layer | 101/101 | 5.28 | 0.879 | **0.367** | 1.39 |
| nuclear_transport | 92/92 | 7.68 | 1.42 | **0.568** | 2.23 |
| observation_noise | 100/100 | 5.05 | 0.849 | **0.357** | 1.38 |
| observation_scale | 98/98 | 4.95 | 0.85 | **0.353** | 1.57 |
| primed_site | 99/100 | 15.5 | 2.97 | **1.03** | 2.84 |
| saturating_drive | 94/99 | 4.01 | 0.762 | **0.356** | 1.49 |
| saturation | 101/101 | 4.78 | 0.842 | **0.356** | 1.57 |
| sequential | 100/100 | 4.65 | 0.855 | **0.372** | 1.41 |
| site_weighted_activity | 25/42 | **0.798** | 0.803 | 0.8 | 0.8 |
| site_weighted_activity_fit_beta | 26/45 | 0.899 | 0.903 | **0.897** | 0.905 |
| two_site_groups | 95/96 | 4.78 | 0.857 | **0.359** | 1.11 |

Steady-start rows use the `runs/g1_074_steady` batches; their lanes-solved counts are those of `e3e7be1`'s rest solve
(kinase_complex 94 of 98, where `ff65fcc` found 59).

### BDF accuracy (G1, default start, v0.7.4, amended rule)

Status **fail**; the 19 mechanisms not listed pass. Command `.ref-env-074/bin/python -I gates/g1_random.py --method bdf --work runs/g1_074_bdf`, rescored once with
`python3 gates/g1_rescore.py gates/results/g1_random_bdf.json` (the run began before the amendment).

| mechanism | BDF, G1 default start (pass / fail / undetermined of 101) |
|---|---|
| sequential | 94 / 7 / 0 |
| combinatorial | 100 / 1 / 0 |
| kinase_complex | 93 / 8 / 0 |
| methylation_chain | 93 / 2 / 6 |
| primed_site | 100 / 1 / 0 |
| two_site_groups | 86 / 15 / 0 |

**Reading:** at the same rtol = atol = 1e-10, on default start, BDF is 1.4–5.4× faster than KenCarp5, about 2× on most (methylation_chain:
KenCarp5 and LSODA are 8% faster than BDF) and 4–51× faster than SDIRK4; KenCarp5 is 3.3–9.3× faster than SDIRK4. BDF is
less accurate: 6 mechanisms fail G1 against 1 for SDIRK4. KenCarp5's G1 accuracy is the open question for the release
default. On steady start, rows where many lanes have no rest state (kinase_complex, site_weighted_activity*) take the
same time for every method: the time there is the rest solve, not the method.

## Fit matrix: solvers × optimizers on `tgfb_net_small_k1s10` (2026-12-23/24)

- **Command:** `bench/fit_matrix.sh` (stage 1: every adaptive RK method with TRF; stage 2: TRF, BLM, L-BFGS-B and TNC for
  kencarp4, sdirk4 and the fastest stage-1 method), then `python3 bench/fit_matrix_summary.py runs/fit_matrix/k1s10`.
- **What each cell runs:** 20 starts (the reference's own x0), 8 threads. Each cell is scored with `gates/g2_objective.py` and
  `gates/g3_fit.py` against PhosKinTime v0.7.4.
- **Binary:** commit `553396a`, the one before the TRF roundoff → `xtol` mapping (`10fb5f6`). The `failed` stops of dop853
  and implicit_euler at the optimum are that roundoff case.
- **Machine:** AMD EPYC 7451 (2 × 24 cores, 96 threads), shared with other jobs (load 14–17). Every cell ran once.
- **Columns:**
  - `best rel`: core best against reference best.
  - `rate`: the G3 convergence rate, core/reference.
  - `near`: the share of starts whose PhosKinTime objective is within 1e-6 of the reference best.
  - `sum start s` / `med s`: the sum and the median of the per-start fit times.

```
method          opt     G3      best rel      rate  near statuses                         sum start s   med s    wall    it   nfev   njev
kencarp5        trf     pass   -7.56e-08 1.00/0.90  1.00 converged:20                            75.0     3.6    10.5   104    120    104
kencarp4        trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           107.4     5.2    14.8   106    124    107
kvaerno5        trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           117.3     5.7    16.5   102    121    103
rk45            trf     fail   -7.53e-08 0.65/0.90  0.65 converged:13,failed:7                  170.0     9.5    34.1    96    108     97
kencarp3        trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           224.9    10.8    30.9   104    119    104
dop853          trf     fail   -7.57e-08 0.35/0.90  1.00 converged:7,failed:13                  225.1     8.7    54.8    82    112     82
sdirk4          trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           232.9    11.3    33.9   102    116    102
tsit5           trf     fail   -7.56e-08 0.65/0.90  0.65 converged:13,failed:7                  248.7     9.2    81.0    87    100     88
rk23            trf     pass   -7.54e-08 1.00/0.90  1.00 converged:20                           267.4    11.6    49.8   101    118    102
kvaerno4        trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           270.4    13.0    37.3   102    122    104
dopri8          trf     fail   -7.57e-08 0.85/0.90  0.85 converged:17,failed:3                  304.0    11.5    58.5    96    108     96
bosh3           trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           343.1    15.0    65.1   104    120    105
sil3            trf     pass   -7.54e-08 1.00/0.90  1.00 converged:20                           396.1    18.8    54.8   100    116    100
dopri5          trf     fail   -7.54e-08 0.75/0.90  0.75 converged:16,failed:4                  461.9    10.3   288.5    92    106     94
kvaerno3        trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                           503.0    23.9    69.7   103    121    104
midpoint        trf     pass   -7.55e-08 1.00/0.90  1.00 converged:20                          3763.1   185.1   519.3   102    121    104
implicit_euler  trf     pass   -2.19e-08 0.90/0.90  1.00 converged:18,failed:2                 3765.6   189.8   544.2   106    127    106
heun            trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                          3920.0   187.5   539.3   100    118    102
ralston         trf     pass   -7.53e-08 1.00/0.90  1.00 converged:20                          4003.7   196.6   554.3   104    122    106
kencarp5        blm     fail   -7.53e-08 0.00/0.90  1.00 failed:20                               95.0     4.8    13.8   238    238    156
kencarp4        blm     fail   -7.52e-08 0.00/0.90  1.00 failed:20                              155.2     7.5    22.9   250    250    160
sdirk4          blm     fail   -7.52e-08 0.00/0.90  1.00 failed:20                              336.3    17.0    47.3   238    240    162
kencarp5        lbfgsb  pass   -7.25e-08 1.00/0.90  1.00 converged:20                           674.7    29.6   120.3  1236   1334   1334
kencarp4        lbfgsb  pass   -7.41e-08 1.00/0.90  1.00 converged:20                          1255.5    47.1   358.0  1240   1342   1342
sdirk4          lbfgsb  pass   -7.27e-08 1.00/0.90  1.00 converged:20                          2049.6    91.1   377.4  1244   1340   1340
kencarp5        tnc     fail   -7.52e-08 0.00/0.90  1.00 failed:20                              866.6    43.1   126.7   130   1872   1688
kencarp4        tnc     fail   -7.52e-08 0.00/0.90  1.00 failed:20                             1321.0    63.2   197.9   134   1791   1672
sdirk4          tnc     fail   -7.52e-08 0.00/0.90  1.00 failed:20                             2920.6   143.8   422.8   135   1902   1716
```

Reading:
- **Methods.** KenCarp5 + TRF reaches the same best as every passing method, in the least time. It became the fit
  default (owner, 2026-12-24).
- **Explicit methods** (rk45, tsit5, dopri5, dopri8) fail G3. On stiff stretches their frozen-step sensitivities
  diverge; issue #9 has the remedy (errconS).
- **BLM and TNC** end at the best objective from every start (`near` 1.00) but report failures: "non-finite damping" (basin
  bounded LM) and "line search failed" (TNC). Both are failures to progress at the optimum. They are kept as
  `failed`, as SciPy's TNC reports its own line-search stop.
- **L-BFGS-B** passes, but needs about 12× the TRF iterations.

## Batched log density: lane width (B7, 2026-12-28)

- **Command:** `taskset -c 20 python bench/b7_density_lanes.py --problems runs/problems --out runs/b7/lanes_1thread.json`;
  results `bench/results/b7_density_lanes.json`.
- **What each cell is:** one `Problem.log_density` call on 256 points around the reference's best start (seed 0), one
  pinned thread, the fit's default simulation (KenCarp5, rtol 1e-8, atol 1e-10, per-lane step control), JIT on;
  median of 5 runs (the range is within 1 % of the median).
- **Machine:** erekose (AMD EPYC, 96 threads), shared (load 1.4). Not G4.

| data set | 1 lane | 2 lanes | 4 lanes | 8 lanes |
|---|---|---|---|---|
| k1s10 | 0.249 s | 0.413 s | 0.285 s | **0.238 s** |
| tgfb_net_small_k1 | 0.821 s | 1.304 s | 0.926 s | **0.758 s** |
| tgfb_net_small_tf | 0.542 s | 1.125 s | 0.684 s | **0.488 s** |

Reading: 8 lanes are 4-10 % faster than one point at a time; 2 and 4 lanes are slower (the one-lane path runs native
code). `lanes = 0` (the default, `pkt_fit::density::AUTO_LANES`) takes batches of 8 when every thread gets at least
one and runs the rest one by one. In the zeus S gate (`gates/results/b7_zeus.json`, 8 threads, same chains bit for
bit) the batched density took 121 s against 285 s per point on k1s10 and 145 s against 448 s on tgfb_net_small_tf
(one run each, shared machine).

## Differential evolution in lanes

`de_lanes` simulates a generation's members together (`Problem::evaluate_lanes`, per-lane step control); the bits are
those of one at a time (`crates/pkt-fit/tests/de.rs`). One run, one thread pinned to one CPU, erekose (96 threads,
shared, 1-minute load average 7-93 during the runs), median of 3, lanes interleaved:

| problem | evaluations | 1 lane | 4 lanes | 8 lanes |
|---|---|---|---|---|
| cascade24 (24 parameters, full run) | 120272 | 70.1 s | 97.9 s | 70.4 s |
| cascade102 (102 parameters, 20 generations, no polish) | 10710 | 24.7 s | 39.3 s | 36.6 s |

No width saved the 2 % the perf rule asks, so the default stays one member at a time.

## Differential evolution across threads

`de_threads` evaluates a generation's members across threads; same bits for any count (`crates/pkt-fit/tests/de.rs`).
One run (`bench/de_threads.py 12 3`, seed 1), `taskset -c 0-11`, marvin (48 CPUs, shared, 1-minute load average
12-15), median of 3, interleaved:

| problem | evaluations | 1 thread | 12 threads |
|---|---|---|---|
| cascade24 (24 parameters, full run) | 120272 | 51.01 s | 8.35 s |
| cascade102 (102 parameters, 30 generations, no polish) | 15810 | 24.58 s | 3.34 s |

Above the 2 % the perf rule asks, so it is on by default: a multistart with more threads than starts gives the spare
ones to its generations (`de_threads` 0, the default; 1 turns it off). The default `threads=1` is one thread as before.
