# Benchmarks

None of these timings is G4. G4 needs at least 5 runs per side on an idle machine (ACCEPTANCE.md).

## Fit matrix: solvers × optimizers on `tgfb_net_small_k1s10` (2026-12-23/24)

- **Command:** `bench/fit_matrix.sh` (stage 1: every adaptive RK method with TRF; stage 2: TRF, BLM, L-BFGS-B and TNC for
  kencarp4, sdirk4 and the fastest stage-1 method), then `python3 bench/fit_matrix_summary.py runs/fit_matrix/k1s10`.
- **What each cell runs:** 20 starts (the reference's own x0), 8 threads. Each cell is scored with `gates/g2_objective.py` and
  `gates/g3_fit.py` against PhosKinTime v0.7.4.
- **Binary:** commit `9b8ca9b`, the one before the TRF roundoff → `xtol` mapping (`d81ef7f`). The `failed` stops of dop853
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
