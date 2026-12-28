# PEtab benchmark collection (ACCEPTANCE.md R-PB)

- Collection: `PEtab-dev/petab-benchmark-problems` at `49900951a559`.
- Reference: libroadrunner 2.12.0 at rtol = atol = 1e-12, petab 0.11.0 formulas and likelihood.
- Reference gradient: AMICI 1.3.0 forward sensitivities at rtol = atol = 1e-12 (and 1e-10), at the nominal parameters shifted by uniform draws in [-0.3, 0.3] on each scale, seed 20261227.
- Simulation reference routed to AMICI (ACCEPTANCE.md R-PB, owner decision 2026-12-28) for a case that meets a confirmed libroadrunner 2.12 defect's stated condition, decided on the model: sys-bio/roadrunner#1498 (an event trigger with an equality (eq); fixed by merged PR sys-bio/roadrunner#1503 (2026-12-10, after 2.12.0); AMICI's open AMICI-dev/AMICI#3800 in the same area: not tested); sys-bio/roadrunner#1499 (ceiling or floor in a kinetic law or rate rule, with the assignment rules and function definitions it uses; fixed by merged PR sys-bio/roadrunner#1503 (2026-12-10, after 2.12.0)). Routed cases: none.
- Core: commit `a4fc1bc`, rtol = atol = 1e-10, at the nominal parameters.
- Rules and outcomes: ACCEPTANCE.md, R-PB. Result file: `gates/results/petab_benchmarks.json`.
- Harness review (R-PB): the first run was made before it and is not cited; these results are a rerun with the review's findings fixed.
- Commands:

      cargo build --release -p pkt-cli --bin pktcore-fit
      PKT_PETAB_BENCHMARKS=<collection checkout> <ref-env>/bin/python -I gates/petab_benchmarks.py \
          --core <target>/release/pktcore-fit --amici-python <AMICI env>/bin/python

Count (problem and version): **8 verified, 3 differs, 26 not tested** of 37.

Core time: one objective-and-gradient evaluation. Reference time: its simulations of all conditions once.

| ID | v1 outcome | v2 outcome | v1/v2 agreement | reason / worst check | core time | reference time |
|---|---|---|---|---|---|---|
| Alkan_SciSignal2018 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name> sets &lt;name>, which is not a constant of the model | - | - |
| Armistead_CellDeathDis2024 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: required SBML package 'comp' | - | - |
| Bachmann_MSB2011 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: observableParameter1_&lt;id>: values that differ between measurements and name parameters (not yet) (&lt;id>) | - | - |
| Beer_MolBioSystems2014 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: MathML element &lt;name> (reaction &lt;id>) | - | - |
| Bertozzi_PNAS2020 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name>: &lt;id> = &lt;name> names a parameter (not yet) | - | - |
| Blasi_CellSystems2016 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: placeholders without values (no &lt;id>): [&lt;name>] (&lt;id>) | - | - |
| Boehm_JProteomeRes2014 | verified | verified | passed | worst simulated observables: 0.00152 of the bound | v1: 0.00303 s; v2: 0.00306 s | v1: 0.0021 s; v2: 0.00229 s |
| Borghans_BiophysChem1997 | differs | - | - | simulated observables: 1.95 of the bound | 0.0686 s | 0.0175 s |
| Brannmark_JBC2010 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: observableParameter1_&lt;id>: values that differ between measurements and name parameters (not yet) (&lt;id>) | - | - |
| Bruno_JExpBot2016 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name>: &lt;id> = &lt;name> names a parameter (not yet) | - | - |
| Chen_MSB2009 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: noiseParameter1_&lt;id>: values that differ between measurements of one condition (not yet) (&lt;id>) | - | - |
| Crauste_CellSystems2017 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: noiseParameter1_&lt;id>: values that differ between measurements of one condition (not yet) (&lt;id>) | - | - |
| Elowitz_Nature2000 | verified | - | - | worst simulated observables: 0.019 of the bound | 0.0566 s | 0.00686 s |
| Fiedler_BMCSystBiol2016 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name> sets &lt;name>, which is not a constant of the model | - | - |
| Froehlich_CellSystems2018 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: observableParameter1_&lt;id>: values that differ between measurements and name parameters (not yet) (&lt;id>) | - | - |
| Fujita_SciSignal2010 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: noiseParameter1_&lt;id>: values that differ between measurements of one condition (not yet) (&lt;id>) | - | - |
| Giordano_Nature2020 | not tested | - | - | core import refuses: conditions: no column &lt;name> | - | - |
| Isensee_JCB2018 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: observableParameter1_&lt;id>: values that differ between measurements and name parameters (not yet) (&lt;id>) | - | - |
| Lang_PLOSComputBiol2024 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name>: &lt;id> = &lt;name> names a parameter (not yet) | - | - |
| Laske_PLOSComputBiol2019 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name> sets the initial value of species &lt;name> (not yet) | - | - |
| Liu_IFACPapersOnLine2025 | not tested | - | - | core refuses the problem: unsupported: event trigger other than a comparison of time with a constant expression | - | - |
| Lucarelli_CellSystems2018 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name>: &lt;id> = &lt;name> names a parameter (not yet) | - | - |
| Okuonghae_ChaosSolitonsFractals2020 | verified | - | - | worst negative log-likelihood: 0.00216 of the bound | 0.00166 s | 0.000956 s |
| Oliveira_NatCommun2021 | not tested | - | - | core import refuses: could not convert string to float: &lt;name> | - | - |
| Perelson_Science1996 | verified | - | - | worst simulated observables: 0.00133 of the bound | 0.0011 s | 0.000896 s |
| Rahman_MBS2016 | verified | - | - | worst simulated observables: 0.00163 of the bound | 0.00212 s | 0.00136 s |
| Raia_CancerResearch2011 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name> sets &lt;name>, which is not a constant of the model | - | - |
| Raimundez_PCB2020 | differs | - | - | core: core fails to simulate: evaluate: SolveFailed { lane: Some(0), reason: &lt;name>, time: 0.0 } | - | - |
| SalazarCavazos_MBoC2020 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: noiseParameter1_&lt;id>: values that differ between measurements of one condition (not yet) (&lt;id>) | - | - |
| Schwen_PONE2014 | not tested | differs | not run (the other version did not run (v1)) | v1: core import refuses: unsupported by phoskintime-core-model/1: observableParameter1_&lt;id>: values that differ between measurements and name parameters (not yet) (&lt;id>); v2: negative log-likelihood: 3.76e+04 of the bound | v1: -; v2: 0.0589 s | v1: -; v2: 0.0293 s |
| Smith_BMCSystBiol2013 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name> sets &lt;name>, which is not a constant of the model | - | - |
| Sneyd_PNAS2002 | verified | - | - | worst simulated observables: 0.0316 of the bound | 0.0135 s | 0.0106 s |
| Weber_BMC2015 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name> sets &lt;name>, which is not a constant of the model | - | - |
| Zhao_QuantBiol2020 | not tested | - | - | core import refuses: unsupported by phoskintime-core-model/1: noiseParameter1_&lt;id>: values that differ between measurements and name parameters (not yet) (&lt;id>) | - | - |
| Zheng_PNAS2012 | verified | - | - | worst simulated observables: 0.204 of the bound | 0.00686 s | 0.0135 s |

## Notes

- `Borghans_BiophysChem1997`: as `Elowitz_Nature2000` (PEtab-dev/petab-benchmark-problems#342).
- `Chen_MSB2009`: an open upstream issue reports errors in its measurement table (https://github.com/PEtab-dev/petab-benchmark-problems/issues/175). That is separate from any simulation difference.
- `Crauste_CellSystems2017`: an open upstream issue reports an unbounded species (a missing death reaction; PEtab-dev/petab-benchmark-problems#183).
- `Elowitz_Nature2000`: an open upstream issue reports a huge upper bound on an estimated Hill coefficient (PEtab-dev/petab-benchmark-problems#342); the checks are at the nominal and the seeded point, not at the bounds.
- `Perelson_Science1996`: open upstream items report digitised instead of raw data and a model fix (PEtab-dev/petab-benchmark-problems#322, PR #323). The core and the reference read the same pinned tables, so this does not decide its outcome.
- `Zheng_PNAS2012`: an open upstream issue reports measurements that equal the simulation (PEtab-dev/petab-benchmark-problems#181); the committed simulation tables are never read.
