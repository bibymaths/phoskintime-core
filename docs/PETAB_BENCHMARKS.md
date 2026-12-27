# PEtab benchmark collection (ACCEPTANCE.md R-PB)

- Collection: `PEtab-dev/petab-benchmark-problems` at `49900951a559`.
- Reference: libroadrunner 2.12.0 at rtol = atol = 1e-12, petab 0.11.0 formulas and likelihood.
- Core: commit `1795988`, rtol = atol = 1e-10, at the nominal parameters.
- Rules and outcomes: ACCEPTANCE.md, R-PB. Result file: `gates/results/petab_benchmarks.json`.
- Harness review (R-PB): the first run was made before it and is not cited; these results are a rerun with the review's findings fixed.
- Commands:

      cargo build --release -p pkt-cli --bin pktcore-fit
      PKT_PETAB_BENCHMARKS=<collection checkout> <ref-env>/bin/python -I gates/petab_benchmarks.py \
          --core <target>/release/pktcore-fit

Count (problem and version): **1 verified, 0 differs, 36 not tested** of 37.

Core time: one objective-and-gradient evaluation. Reference time: its simulations of all conditions once.

| ID | v1 outcome | v2 outcome | reason / worst check | core time | reference time |
|---|---|---|---|---|---|
| Alkan_SciSignal2018 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Armistead_CellDeathDis2024 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: required SBML package 'comp' | - | - |
| Bachmann_MSB2011 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Beer_MolBioSystems2014 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Bertozzi_PNAS2020 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name>: &lt;id> = &lt;name> names a parameter (not yet) | - | - |
| Blasi_CellSystems2016 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Boehm_JProteomeRes2014 | not tested | not tested | v1: core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3); v2: core import refuses: unsupported by phoskintime-core-model/1: PEtab format_version "2.0.0" | - | - |
| Borghans_BiophysChem1997 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Brannmark_JBC2010 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Bruno_JExpBot2016 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Chen_MSB2009 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Crauste_CellSystems2017 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Elowitz_Nature2000 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Fiedler_BMCSystBiol2016 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Froehlich_CellSystems2018 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Fujita_SciSignal2010 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Giordano_Nature2020 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Isensee_JCB2018 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Lang_PLOSComputBiol2024 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: condition &lt;name>: &lt;id> = &lt;name> names a parameter (not yet) | - | - |
| Laske_PLOSComputBiol2019 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Liu_IFACPapersOnLine2025 | not tested | - | core refuses the problem: unsupported: event trigger other than a comparison of time with a constant expression | - | - |
| Lucarelli_CellSystems2018 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Okuonghae_ChaosSolitonsFractals2020 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Oliveira_NatCommun2021 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Perelson_Science1996 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Rahman_MBS2016 | verified | - | worst gradient: 0.267 of the bound | 0.00212 s | 0.00146 s |
| Raia_CancerResearch2011 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Raimundez_PCB2020 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| SalazarCavazos_MBoC2020 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: noiseParameter1_&lt;id>: values that differ between measurements of one condition (not yet) (&lt;id>) | - | - |
| Schwen_PONE2014 | not tested | not tested | v1: core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3); v2: core import refuses: unsupported by phoskintime-core-model/1: PEtab format_version "2.0.0" | - | - |
| Smith_BMCSystBiol2013 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Sneyd_PNAS2002 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Weber_BMC2015 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Zhao_QuantBiol2020 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |
| Zheng_PNAS2012 | not tested | - | core import refuses: unsupported by phoskintime-core-model/1: a document that is not SBML Level 3 core (the native import reads Level 3) | - | - |

## Notes

- `Chen_MSB2009`: an open upstream issue reports errors in its measurement table (https://github.com/PEtab-dev/petab-benchmark-problems/issues/175). That is separate from any simulation difference.
