"""Diagnosis for G1 random-θ cases that fail: is the core or the reference off?

For every failing (draw, variable) in gates/results/g1_random.json, solve again with libroadrunner at
rtol 1e-12 and 1e-14 (atol = rtol * 1e-6) and with the core at its default and at (1e-10, 1e-16), (1e-12, 1e-20).
Report each one's distance to the tightest reference, relative to that trajectory's largest value.
This does not change the gate's outcome: G1's reference is fixed at 1e-10 in ACCEPTANCE.md.

    .ref-env-074/bin/python -I gates/g1_reference_check.py   ->  gates/results/g1_reference_check.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE_RUN = ROOT / "target" / "release" / "pktcore-run"


def ref(sbml, times, var, rtol, atol):
    import roadrunner

    rr = roadrunner.RoadRunner(str(sbml))
    rr.integrator.relative_tolerance = rtol
    rr.integrator.absolute_tolerance = atol
    rr.integrator.maximum_num_steps = 10**7
    return np.asarray(rr.simulate(times=list(times), selections=[var]))[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "runs" / "g1_random"),
                    help="the --work folder of the gate run whose results are diagnosed")
    args = ap.parse_args()
    res = json.loads((ROOT / "gates/results/g1_random.json").read_text())
    work = Path(args.work)
    out = []
    for mech in res["results"]:
        bad = [c for c in mech.get("cases", []) if c.get("outcome") == "compared" and not c["ok"]]
        if not bad:
            continue
        job = json.loads((work / mech["mechanism"] / "job.json").read_text())
        cases = {c["name"]: c for c in job["cases"]}
        for c in bad:
            case = cases[c["draw"]]
            sbml = work / mech["mechanism"] / "draws" / c["draw"] / "model.xml"
            for f in [f for f in c["failed"] if not f["ok"]]:
                var = f["variable"]
                j = case["selections"].index(var)
                refs = {f"{t:g}": ref(sbml, case["times"], var, t, t if t >= 1e-10 else t * 1e-6)
                        for t in (1e-10, 1e-12, 1e-14)}
                best = refs["1e-14"]
                scale = float(np.max(np.abs(best)))
                row = {"mechanism": mech["mechanism"], "draw": c["draw"], "variable": var, "max_value": scale,
                       "reference": {k: float(np.max(np.abs(v - best)) / scale) for k, v in refs.items()},
                       "core": {}}
                for rt, at in ((None, None), (1e-10, 1e-16), (1e-12, 1e-20)):
                    one = {"model": job["model"], "lanes": 1, "cases": [case]}
                    if rt:
                        one |= {"rtol": rt, "atol": at}
                    o = json.loads(subprocess.run([str(CORE_RUN)], input=json.dumps(one), capture_output=True,
                                                  text=True, check=True).stdout)
                    r = o["results"][0]
                    key = f"rtol {o['rtol']:g} atol {o['atol']:g}" + (" (default)" if rt is None else "")
                    row["core"][key] = (float(np.max(np.abs(np.asarray(r["values"])[:, j] - best)) / scale)
                                        if r["ok"] else None)
                out.append(row)
                print(json.dumps(row))
    doc = {"command": "python -I gates/g1_reference_check.py --work " + work.relative_to(ROOT).as_posix(),
           "note": "distance of each solve to the tightest reference (roadrunner rtol 1e-14, atol 1e-20), relative "
                   "to the trajectory's largest value; diagnosis only, the gate's reference stays at 1e-10",
           "rows": out}
    (ROOT / "gates/results/g1_reference_check.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
