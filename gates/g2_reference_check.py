"""G2 diagnosis (not a gate): for the named points, the objective terms of both engines at rtol = atol = 1e-10 (the
gate's) and at tighter tolerances, to see which side carries the integration error when a G2 objective row fails.
The gate result is not changed by this script: G2 stays as `gates/g2_objective.py` measured it.

Reference: PhosKinTime's problem of a finished run (``load_problem(copy, check=True)``, as in g2_objective.py), then
``Problem.terms(raw θ)`` with ``config.ODE_REL_TOL = ODE_ABS_TOL`` set to each tolerance (roadrunner/CVODE).
Core: ``pktcore eval --x-named <point> --rtol t --atol t --method m`` for each method given.

    .ref-env-074/bin/python gates/g2_reference_check.py --problem runs/problems/<name>.problem.json \\
        --run-dir <baseline run> --core-fit runs/g23/<name>/fit.json --bin target/release/pktcore \\
        --points sbmlsim_11,core_9 --tols 1e-10,1e-12 --methods sdirk4,kencarp5 --out runs/g2diag/<name>.json

Output: objective values and relative differences only (no measurements, no parameter values).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--core-fit")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--work", default="runs/g2diag")
    ap.add_argument("--points", required=True, help="comma-separated point names as in g2_objective.py")
    ap.add_argument("--tols", default="1e-10,1e-12")
    ap.add_argument("--methods", default="sdirk4,kencarp5")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    tols = [float(t) for t in a.tols.split(",")]
    methods = a.methods.split(",")
    wanted = a.points.split(",")

    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    src = Path(a.run_dir).resolve()
    copy = work / f"ref_{src.name}"
    if not copy.exists():
        shutil.copytree(src, copy, ignore=shutil.ignore_patterns("*.png", "*.pdf"))
    conf = copy / "study" / "config.toml"
    if conf.exists():
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)

    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.run import config as cfg

    prob = load_problem(copy, check=True)
    pj = json.loads(Path(a.problem).read_text())
    est = [q for q in pj["parameters"] if q["estimate"]]
    points: dict[str, dict] = {"theta_start": {q["id"]: float(q["nominal"]) for q in est}}
    for f in (copy / "optimization" / "sbmlsim_runs").glob("PetabExperiment_run_*.json"):
        v = json.loads(f.read_text())
        pids = [q["pid"] for q in v["parameters"]]
        points[f"sbmlsim_{f.stem.rsplit('_', 1)[1]}"] = dict(zip(pids, map(float, v["fits"][0]["x"])))
    if a.core_fit:
        ids = [q["id"] for q in est]
        for r in json.loads(Path(a.core_fit).read_text())["starts"]:
            points[f"core_{r['start']}"] = dict(zip(ids, map(float, r["x"])))

    rows = []
    for name in wanted:
        x = points[name]
        raw = _raw_vector(prob, x)
        row = {"point": name, "ref": {}, "core": {}}
        for t in tols:
            cfg.ODE_REL_TOL = t
            cfg.ODE_ABS_TOL = t
            prob._objectives.clear()
            try:
                row["ref"][f"{t:g}"] = float(prob.terms(raw)["objective"])
            except Exception as exc:  # noqa: BLE001 - recorded
                row["ref"][f"{t:g}"] = f"failed: {type(exc).__name__}"
            xf = work / f"x_{name}.json"
            xf.write_text(json.dumps(x))
            for m in methods:
                cp = subprocess.run([a.bin, "eval", a.problem, "--x-named", str(xf), "--rtol", str(t), "--atol", str(t),
                                     "--method", m], capture_output=True, text=True)
                row["core"][f"{m}@{t:g}"] = json.loads(cp.stdout)["cost"] if cp.returncode == 0 else "failed"
            xf.unlink()
        base = row["core"].get(f"{methods[0]}@{min(tols):g}")
        if isinstance(base, float):
            row["rel_to_tightest_core"] = {
                **{f"ref@{k}": (v - base) / base for k, v in row["ref"].items() if isinstance(v, float)},
                **{k: (v - base) / base for k, v in row["core"].items() if isinstance(v, float)},
            }
        rows.append(row)
        print(name, json.dumps(row.get("rel_to_tightest_core", row)), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"diagnosis": "G2 objective reference check", "tols": tols,
                                       "methods": methods, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
