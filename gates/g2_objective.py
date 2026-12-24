"""G2 (objective): PhosKinTime's objective terms against the core's at the same θ, both at rtol = atol = 1e-10.

ACCEPTANCE.md G2: objective, prior and each likelihood term within ``|core - ref| <= 1e-6 * max(|ref|, 1e-300)``
(1e-8 before the owner decision of 2026-12-24).

Reference: PhosKinTime's own problem of a finished run, rebuilt with
``phoskintime.networkmodel.fit.problem.load_problem`` from a copy of the run folder (the original is read only;
``check=True`` first reproduces fit.json at the run's own tolerances), then ``Problem.terms(raw θ)`` with
``config.ODE_REL_TOL = ODE_ABS_TOL = 1e-10``. The raw θ of a PEtab point is ``fit_sbmlsim._raw_vector`` (the
mapping PhosKinTime uses for its sbmlsim fits).

Core: ``pktcore-fit eval <problem> --x-named <point> --rtol 1e-10 --atol 1e-10`` on the problem imported from the
same run's PEtab export (``phoskintime_core.petab_import``).

Points: θ_start (the PEtab nominal values), every sbmlsim start's fitted x, every core fit's x (if given).

Run with the reference Python, e.g.::

    .ref-env-074/bin/python gates/g2_objective.py --problem runs/problems/k1s10.problem.json \\
        --run-dir <baseline run> --core-fit runs/fit/k1s10_20starts.json \\
        --bin target/release/pktcore-fit --out gates/results/g2_objective_k1s10.json

The result file holds objective values only (no measurements, no parameter values).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOL = 1e-6  # owner decision 2026-12-24 (was 1e-8)
SOLVER_TOL = 1e-10


def rel(core: float, ref: float) -> float:
    return abs(core - ref) / max(abs(ref), 1e-300)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--core-fit")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--work", default="runs/g2")
    ap.add_argument("--method", default="sdirk4")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    src = Path(a.run_dir).resolve()
    copy = work / f"ref_{src.name}"
    if not copy.exists():
        shutil.copytree(src, copy, ignore=shutil.ignore_patterns("*.png", "*.pdf"))
    conf = copy / "study" / "config.toml"
    if conf.exists():
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)

    import numpy as np
    import phoskintime
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.run import config as cfg

    run_tol = (float(cfg.ODE_REL_TOL), float(cfg.ODE_ABS_TOL))
    t = time.perf_counter()
    prob = load_problem(copy, check=True)  # P2: reproduces fit.json at the run's tolerances, else raises
    rebuild_s = time.perf_counter() - t
    cfg.ODE_REL_TOL = SOLVER_TOL
    cfg.ODE_ABS_TOL = SOLVER_TOL
    prob._objectives.clear()

    pj = json.loads(Path(a.problem).read_text())
    est = [q for q in pj["parameters"] if q["estimate"]]
    points: list[tuple[str, dict]] = [("theta_start", {q["id"]: float(q["nominal"]) for q in est})]
    runs_dir = copy / "optimization" / "sbmlsim_runs"
    for f in sorted(runs_dir.glob("PetabExperiment_run_*.json"), key=lambda p: int(p.stem.rsplit("_", 1)[1])):
        v = json.loads(f.read_text())
        pids = [q["pid"] for q in v["parameters"]]
        points.append((f"sbmlsim_{f.stem.rsplit('_', 1)[1]}", dict(zip(pids, map(float, v["fits"][0]["x"])))))
    if a.core_fit:
        cf = json.loads(Path(a.core_fit).read_text())
        ids = [q["id"] for q in est]
        for r in cf["starts"]:
            points.append((f"core_{r['start']}", dict(zip(ids, map(float, r["x"])))))

    rows = []
    worst = 0.0
    for name, x in points:
        missing = [q["id"] for q in est if q["id"] not in x]
        if missing:
            rows.append({"point": name, "outcome": "not_run", "error": f"x lacks {missing[:3]}"})
            continue
        raw = _raw_vector(prob, x)
        t = time.perf_counter()
        try:
            ref = prob.terms(raw)
        except Exception as exc:  # noqa: BLE001 - recorded
            rows.append({"point": name, "outcome": "reference_failed", "error": f"{type(exc).__name__}: {exc}"[:400]})
            continue
        ref_s = time.perf_counter() - t
        xf = work / f"x_{name}.json"
        xf.write_text(json.dumps(x))
        cp = subprocess.run([a.bin, "eval", a.problem, "--x-named", str(xf), "--rtol", str(SOLVER_TOL),
                             "--atol", str(SOLVER_TOL), "--method", a.method], capture_output=True, text=True)
        xf.unlink()
        if cp.returncode != 0:
            rows.append({"point": name, "outcome": "core_failed", "error": cp.stderr[-400:]})
            continue
        core = json.loads(cp.stdout)
        terms = {
            "objective": (core["cost"], ref["objective"]),
            "data_term": (core["data_cost"], ref["data_term"]),
            "prior_term": (core["prior_cost"], ref["prior_term"]),
        }
        # per modality: the core's per-observable terms summed by the observable's modality
        by_mod: dict[str, float] = {}
        for oid, v in core["data_by_observable"].items():
            mod = oid.split("_")[1]
            by_mod[mod] = by_mod.get(mod, 0.0) + v
        br = ref.get("breakdown", {})
        names = {"protein": "protein", "rna": "mrna", "mrna": "mrna", "phospho": "phospho", "psite": "phospho"}
        for mod, v in by_mod.items():
            key = names.get(mod, mod)
            if key in br:
                terms[f"data_{key}"] = (v, br[key])
        out = {k: {"core": c, "ref": r, "rel": rel(c, r)} for k, (c, r) in terms.items()}
        w = max(o["rel"] for o in out.values())
        worst = max(worst, w)
        rows.append({"point": name, "outcome": "pass" if w <= TOL else "fail", "worst_rel": w, "terms": out,
                     "unmatched_breakdown": sorted(set(br) - {t[5:] for t in terms if t.startswith("data_")}),
                     "core_seconds": core["seconds"], "ref_seconds": ref_s})
        print(f"{name:14s} {rows[-1]['outcome']:5s} worst {w:.2e}  obj core {core['cost']:.15g} ref "
              f"{ref['objective']:.15g}", flush=True)

    counts: dict[str, int] = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    status = "pass" if counts.get("pass", 0) == len(rows) and rows else "fail"
    res = {
        "gate": "G2 objective", "status": status, "tolerance": TOL, "solver_tolerance": SOLVER_TOL,
        "command": " ".join([sys.executable, *sys.argv]), "counts": counts, "worst_rel": worst,
        "reference": {"phoskintime": getattr(phoskintime, "__version__", "?"), "run": src.name,
                      "run_tolerances": run_tol, "rebuild_seconds": rebuild_s, "p2_check": "passed"},
        "core": {"bin": a.bin, "method": a.method}, "rows": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("status", "counts", "worst_rel")}))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
