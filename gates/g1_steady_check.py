"""Diagnosis for G1 steady-state (initial_condition_policy steady_state_all) cases that fail.

For every compared, failing draw in gates/results/g1_random_steady.json: max |dy/dt| (libroadrunner's rates of
change) at PhosKinTime's rest state (the SBML's initial amounts) and at the core's rest state (the core's values at
t_hold), their largest difference, and the slowest eigenvalues of the full Jacobian at PhosKinTime's rest. A rest
state accepted at max |f| <= tol is only resolved to about tol / |λ_slowest| along the slowest mode.
This does not change the gate's outcome.

    .ref-env-074/bin/python -I gates/g1_steady_check.py  ->  gates/results/g1_steady_check.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE_RUN = ROOT / "target" / "release" / "pktcore-run"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "runs" / "g1_random_steady"),
                    help="the --work folder of the gate run whose results are diagnosed")
    args = ap.parse_args()
    import roadrunner

    res = json.loads((ROOT / "gates/results/g1_random_steady.json").read_text())
    work = Path(args.work)
    rows = []
    for mech in res["results"]:
        bad = [c for c in mech.get("cases", []) if c.get("outcome") == "compared" and not c["ok"]]
        if not bad:
            continue
        base = work / mech["mechanism"]
        job = json.loads((base / "job.json").read_text())
        cases = {c["name"]: c for c in job["cases"]}
        for c in bad:
            case = cases[c["draw"]]
            draw_dir = base / "draws" / c["draw"]
            states = [s["id"] for s in json.loads((draw_dir / "model.core.json").read_text())["states"]]
            idx = [case["selections"].index(s) for s in states]
            one = {"model": job["model"], "lanes": 1, "cases": [{**case, "times": [case["times"][0]]}]}
            o = json.loads(subprocess.run([str(CORE_RUN)], input=json.dumps(one), capture_output=True, text=True,
                                          check=True).stdout)["results"][0]
            if not o["ok"]:
                rows.append({"mechanism": mech["mechanism"], "draw": c["draw"], "core_error": o["error"]})
                continue
            core_rest = np.asarray(o["values"])[0][idx]
            rr = roadrunner.RoadRunner(str(draw_dir / "model.xml"))
            ref_rest = np.array([rr.model[s] for s in states])
            fid = list(rr.model.getFloatingSpeciesIds())

            def resid(y):
                for s, v in zip(states, y):
                    rr.model[s] = float(v)
                r = np.asarray(rr.getRatesOfChange())
                return np.array([r[fid.index(s)] for s in states])

            fr, fc = resid(ref_rest), resid(core_rest)
            for s, v in zip(states, ref_rest):
                rr.model[s] = float(v)
            ev = np.linalg.eigvals(np.asarray(rr.getFullJacobian()))
            slow = sorted(ev.real, key=abs)[:3]
            d = np.abs(core_rest - ref_rest)
            row = {"mechanism": mech["mechanism"], "draw": c["draw"], "gate_worst_rel": c.get("worst_rel"),
                   "max_abs_rate_at_phoskintime_rest": float(np.max(np.abs(fr))),
                   "max_abs_rate_at_core_rest": float(np.max(np.abs(fc))),
                   "max_abs_rest_difference": float(d.max()), "at_state": states[int(d.argmax())],
                   "slowest_eigenvalues_real": [float(x) for x in slow]}
            rows.append(row)
            print(json.dumps(row))
    doc = {"command": "python -I gates/g1_steady_check.py --work " + work.relative_to(ROOT).as_posix(), "rows": rows,
           "note": "diagnosis only; the gate's reference stays PhosKinTime's rest state"}
    (ROOT / "gates/results/g1_steady_check.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
