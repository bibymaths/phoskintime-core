# Changelog

All notable changes of phoskintime-core. Gate status: `GATES.md`; tolerances: `ACCEPTANCE.md`; measurements:
`docs/BENCHMARKS.md`. Nothing is published yet.

## [0.1.0] - unreleased

First release: a standalone Rust simulation, sensitivity and fitting engine for SBML/PEtab models, made to replace
the sbmlsim stack (libroadrunner, sbmlsim-core, sbmlutils, sbmlsim-web) under PhosKinTime (PhosKinTime issue #110),
and its default numerical backend there.

### Model and import
- `phoskintime-core-model/1` (JSON Schema in `schema/`), exported from PhosKinTime or read natively from SBML
  (`pkt-sbml`: L1-L3 core, events with delays, priorities and persistence, algebraic rules as index-1 DAEs,
  `delay()`, comp flattening) and PEtab v1 (measurement-specific observable and noise parameters, condition
  values naming parameters, pre-equilibration, measurements at t = inf, parameter-valued switch times); a PEtab v2
  writer. Features the core cannot take are refused by name.
- SED-ML L1V3/L1V4 and COMBINE/OMEX archives (`pkt-standards`).

### Simulation (`pkt-sim`)
- Lane-batched SIMD integration (AVX2, wasm simd128) over many parameter sets: SDIRK4, KenCarp3/4/5, Kvaerno5,
  Tsit5 and other Runge-Kutta tableaux, Radau5, BDF, LSODA; shared or per-lane step control (each lane bit for bit
  its set alone). Default method: SDIRK4 for simulations, KenCarp5 for fits (owner decision 54: KenCarp5 at
  the default tolerances fails gate G1).
- Batched sparse LU above 16 states; block-triangular structure with dense small blocks.
- `OutputMode::Step`: steps independent of the output times (outputs from side steps), so a time shared by two
  grids gets the same bits.
- Breakpoints from model knots, τ-conditioned time-resolved weights and switch times; timed changes; state events.
- Steady states (simulation, Newton, the rest settle), pre-equilibration, rest reports.
- Forward sensitivities and discrete adjoints, including events, steady-state starts and multistep methods.

### Fitting (`pkt-fit`, `pkt-trf`, `pkt-problem`)
- Own trust-region reflective least squares (`ptrf`, following SciPy's `trf`; dense, sparse QR from 256
  parameters, LSMR), SciPy's robust losses, multistart, differential evolution across threads (bit-identical),
  a progress callback.
- PhosKinTime's objective, priors, estimated and state-dependent noise, cost constants; profile likelihoods,
  the Laplace posterior, empirical Bayes, the MCMC target; experiment-design matrices.

### Analysis and bindings
- Bifurcation continuation (`pkt-bif`), reports (`pkt-report`), parameter scans and global sensitivity (Morris,
  Sobol).
- C ABI (`pkt-capi`) and a nanobind Python module (`phoskintime_core`); command line `pktcore`; the browser
  engine (`pkt-wasm`, `web/`: OPFS, cross-origin isolation, worker pool) with in-browser fits.

### Validation
- Gates G1-G5, B1-B9, L1-L3 (SBML Test Suite and readers), S (SED-ML), PB (PEtab benchmark collection), X1/X3 and
  others, each with command and result file (`GATES.md`). Open fails at the time of writing: L3 (2 suite cases),
  PB (7 of 37), X1, G5 (accepted batch finding); the final gate rerun precedes the release.

Licence: BSD-3-Clause; no GPL or source-available dependency (`docs/LICENCES.md`).
