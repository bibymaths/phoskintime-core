"""Write the G1 conformance cases as pktcore-run job files (with their core models), for gates/a2_wasm_parity.py.

The cases are those of gates/g1_conformance.py (PhosKinTime's golden families and their experiments); no reference
simulation runs here. Needs the reference environment (PhosKinTime):
``.ref-env-074/bin/python -I gates/a2_conformance_jobs.py OUT_DIR``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def main() -> int:
    from phoskintime.networkmodel.sim.conformance import GOLDEN, MODELS, golden_experiments
    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes, times_for
    from phoskintime.networkmodel.sim.model import load
    from phoskintime.networkmodel.sim.run import outputs
    from phoskintime_core.sbml_import import from_sbml

    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    for name in MODELS:
        model = load(GOLDEN / f"{name}.xml")
        variables = outputs(model)
        for exp in golden_experiments(name):
            for scenario, perts in exp.scenarios():
                sbml = out / f"{k:02d}_{name}.xml"
                sbml.write_text(apply_structure(model, perts))
                before, timed = parameter_changes(model, perts)
                times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
                mp = out / f"{k:02d}_{name}.core.json"
                mp.write_text(json.dumps(from_sbml(sbml), allow_nan=False))
                job = {"model": str(mp), "lanes": 4,
                       "cases": [{"name": f"{name}/{scenario}", "constants": before,
                                  "changes": [[t, v] for t, v in timed if t < times[-1]],
                                  "times": times, "selections": variables}]}
                (out / f"{k:02d}_{name}.job.json").write_text(json.dumps(job))
                k += 1
    print(f"{k} conformance jobs in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
