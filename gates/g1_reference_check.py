"""Diagnosis for G1 random-θ cases that fail: is the core or the reference off?

For every failing (draw, variable) in gates/results/g1_random.json, solve again with libroadrunner at
rtol 1e-12 and 1e-14 (atol = rtol * 1e-6) and with the core at its default and at (1e-10, 1e-16), (1e-12, 1e-20).
Report each one's distance to the tightest reference, relative to that trajectory's largest value.
This does not change the gate's outcome: G1's reference is fixed at 1e-10 in ACCEPTANCE.md.

    .ref-env-074/bin/python -I gates/g1_reference_check.py --work runs/g1_074 [--jobs 8]
        ->  gates/results/g1_reference_check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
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


def diagnose(work: Path, mechanism: str, draw: str, variables: list[str]) -> list[dict]:
    """The rows of one draw: the reference per variable at each tolerance, the core once per tolerance (one run
    gives every selection)."""
    job = json.loads((work / mechanism / "job.json").read_text())
    case = {c["name"]: c for c in job["cases"]}[draw]
    sbml = work / mechanism / "draws" / draw / "model.xml"
    core = {}
    for rt, at in ((None, None), (1e-10, 1e-16), (1e-12, 1e-20)):
        one = {"model": job["model"], "lanes": 1, "cases": [case]}
        if rt:
            one |= {"rtol": rt, "atol": at}
        o = json.loads(subprocess.run([str(CORE_RUN)], input=json.dumps(one), capture_output=True,
                                      text=True, check=True).stdout)
        r = o["results"][0]
        key = f"rtol {o['rtol']:g} atol {o['atol']:g}" + (" (default)" if rt is None else "")
        core[key] = np.asarray(r["values"]) if r["ok"] else None
    rows = []
    for var in variables:
        j = case["selections"].index(var)
        refs = {f"{t:g}": ref(sbml, case["times"], var, t, t if t >= 1e-10 else t * 1e-6)
                for t in (1e-10, 1e-12, 1e-14)}
        best = refs["1e-14"]
        scale = float(np.max(np.abs(best)))
        rows.append({"mechanism": mechanism, "draw": draw, "variable": var, "max_value": scale,
                     "reference": {k: float(np.max(np.abs(v - best)) / scale) for k, v in refs.items()},
                     "core": {k: (float(np.max(np.abs(v[:, j] - best)) / scale) if v is not None else None)
                              for k, v in core.items()}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(ROOT / "runs" / "g1_random"),
                    help="the --work folder of the gate run whose results are diagnosed")
    ap.add_argument("--jobs", type=int, default=8, help="draws diagnosed in parallel (one process each)")
    args = ap.parse_args()
    res = json.loads((ROOT / "gates/results/g1_random.json").read_text())
    work = Path(args.work).resolve()
    tasks = []
    for mech in res["results"]:
        for c in mech.get("cases", []):
            if c.get("outcome") == "compared" and not c["ok"]:
                tasks.append((mech["mechanism"], c["draw"], [f["variable"] for f in c["failed"] if not f["ok"]]))
    print(f"{len(tasks)} draws, {sum(len(t[2]) for t in tasks)} trajectories, {args.jobs} in parallel", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(diagnose, work, *t) for t in tasks]
        for t, fu in zip(tasks, futures):
            for row in fu.result():
                print(json.dumps(row), flush=True)
    out = [row for fu in futures for row in fu.result()]  # in the order of the results file
    doc = {"command": "python -I gates/g1_reference_check.py --work " + work.relative_to(ROOT).as_posix(),
           "note": "distance of each solve to the tightest reference (roadrunner rtol 1e-14, atol 1e-20), relative "
                   "to the trajectory's largest value; diagnosis only, the gate's reference stays at 1e-10",
           "core_binary_sha256": hashlib.sha256(CORE_RUN.read_bytes()).hexdigest(),
           "rows": out}
    (ROOT / "gates/results/g1_reference_check.json").write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
