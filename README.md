# phoskintime-core

SBML and PEtab simulation, sensitivities and parameter fitting in Rust: SIMD-batched solvers, adjoints, Python and
browser bindings — the numerical engine of [PhosKinTime](https://github.com/bibymaths/phoskintime).

phoskintime-core reads SBML and PEtab models natively (no libsbml), simulates many parameter sets at once in SIMD
lanes, computes forward and adjoint sensitivities, and fits parameters with its own trust-region least-squares
solver. It is standalone: PhosKinTime uses it as its default backend, but nothing here depends on PhosKinTime.

## What it does

- **Import**: SBML Level 1-3 core (events with delays, priorities and persistence; algebraic rules as index-1 DAEs;
  `delay()`; comp flattening) and PEtab v1, plus a PEtab v2 writer; SED-ML L1V3/L1V4 and COMBINE/OMEX archives.
  Constructs the core does not implement are refused by name, never approximated.
- **Simulation**: lane-batched integration (AVX2, NEON, wasm simd128) with SDIRK4 (the simulation default),
  KenCarp3/4/5 (KenCarp5 the fits' default), Kvaerno5, Tsit5 and other Runge-Kutta tableaux, Radau5, BDF and LSODA;
  shared or per-lane step control; batched sparse LU for larger systems; breakpoints, timed changes, state events; steady states and pre-equilibration.
- **Sensitivities**: forward sensitivities and discrete, interpolated and backsolve adjoints, including events,
  steady-state starts and multistep methods.
- **Fitting**: trust-region reflective least squares (`ptrf`; dense, sparse QR or LSMR), robust losses, multistart,
  differential evolution, profile likelihoods, Laplace posterior, empirical Bayes.
- **Analysis**: bifurcation continuation, parameter scans, Morris and Sobol global sensitivity, reports as LaTeX and
  Typst.
- **Interfaces**: a Python package (nanobind over a C ABI), the `pktcore` command line, and a WebAssembly engine
  with a browser front end (`web/`).

## Install

```sh
pip install phoskintime-core        # Python >= 3.12; Linux, macOS and Windows wheels
cargo add phoskintime-core          # the Rust facade crate (lib `pktcore`)
cargo install pkt-cli               # the `pktcore` command line
```

## Python

```python
import numpy as np
from phoskintime_core._core import Model, Problem

model = Model.from_sbml(open("model.xml").read())
y = model.simulate([0.0, 0.5, 2.0])           # (times, selections)

problem = Problem.from_petab("problem.yaml")   # PEtab v1
starts = problem.start_values(8, seed=1)
result = problem.fit(starts, threads=4)        # multistart least squares
```

The full list of names is in [`docs/PYTHON_API.md`](docs/PYTHON_API.md).

## Command line

```sh
pktcore eval problem.json      # objective, residuals and Jacobian at the start values
pktcore fit problem.json       # fit
pktcore run job.json           # a simulation job
```

## Validation

Every comparison against a reference (libroadrunner, SciPy, the SBML Test Suite, the PEtab benchmark collection,
PhosKinTime's own results) is a gate with a fixed tolerance, a command and a result file:
[`GATES.md`](GATES.md), tolerances in [`ACCEPTANCE.md`](ACCEPTANCE.md), measurements in
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Open failures are listed there, not hidden.

## Layout

The Cargo workspace (`crates/`) is described in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md); the Python package
is in `python/`, the C++ module in `bindings/nanobind`, the browser front end in `web/`, the model and problem JSON
Schemas in `schema/`. Changes: [`CHANGELOG.md`](CHANGELOG.md).

## Licence

BSD-3-Clause. No GPL or source-available dependency; the list is in [`docs/LICENCES.md`](docs/LICENCES.md).
