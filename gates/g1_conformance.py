"""Gate G1, part 1: PhosKinTime's conformance suite (four golden families, their experiments) in the core.

For every golden model and every scenario of its experiments:

- reference: libroadrunner (CVODE) at rtol = atol = 1e-12 (ACCEPTANCE.md G1), run segment-wise between the
  timed changes exactly as ``phoskintime.networkmodel.sim.conformance.simulate_roadrunner`` does (only the
  tolerances differ: PhosKinTime's suite uses rtol 1e-10, atol 1e-12);
- core: the scenario's SBML (``apply_structure``) converted to ``phoskintime-core-model/1``, the parameter changes
  (``parameter_changes``) given as constants and timed changes, at the core's default tolerances;
- pass per trajectory (one reported variable of one scenario): ``max_t |core - ref| <= 1e-6 * max_t |ref| + atol``,
  atol the larger of the reference's and the core's absolute tolerances (ACCEPTANCE.md G1, owner amendments
  2026-12-24).

Also reported, not gated: the reference against the suite's stored ``*.reference.csv`` (rtol 1e-10, atol 1e-12).

Run: ``.ref-env-074/bin/python -I gates/g1_conformance.py`` (writes ``gates/results/g1_conformance.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

# ACCEPTANCE.md G1 (owner amendments 2026-12-24): reference at rtol = atol = 1e-12;
# max_t |core - ref| <= TOL_REL max_t |ref| + TOL_ABS, TOL_ABS the larger of the two runs' absolute tolerances
REF_RTOL = REF_ATOL = 1e-12
CORE_ATOL = 1e-10  # the core's default atol, which this gate runs at; a run reporting another atol fails
TOL_REL = 1e-6
TOL_ABS = max(REF_ATOL, CORE_ATOL)
CORE_RUN = ROOT / "target" / "release" / "pktcore-run"


def reference(model, sbml: str, before: dict, timed: list, times: list, variables: list) -> np.ndarray:
    """Segment-wise libroadrunner run (PhosKinTime's ``simulate_roadrunner``, at the G1 tolerances)."""
    import roadrunner

    rr = roadrunner.RoadRunner(sbml)
    rr.integrator.relative_tolerance = REF_RTOL
    rr.integrator.absolute_tolerance = REF_ATOL
    rr.integrator.maximum_num_steps = 10**7
    for pid, v in before.items():
        rr.setValue(pid, v)
    cuts = [(t, v) for t, v in timed if t < times[-1]]
    edges = [0.0, *[t for t, _ in cuts], times[-1]]
    rows = {}
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if k:
            for pid, v in cuts[k - 1][1].items():
                rr.setValue(pid, v)
        grid = sorted({lo, hi, *[t for t in times if lo <= t <= hi]})
        res = np.asarray(rr.simulate(times=grid, selections=["time", *variables]))
        for r in res:
            rows[float(r[0])] = r[1:]
    return np.asarray([rows[min(rows, key=lambda x: abs(x - t))] for t in times])


def compare(core: np.ndarray, ref: np.ndarray, variables: list) -> list[dict]:
    out = []
    for j, v in enumerate(variables):
        r, c = ref[:, j], core[:, j]
        scale = float(np.max(np.abs(r)))
        diff = float(np.max(np.abs(c - r)))
        rel = diff / scale if scale > 0.0 else None
        # a non-finite reference fails (inf <= inf would pass it)
        ok = bool(np.all(np.isfinite(r)) and diff <= TOL_REL * scale + TOL_ABS)
        out.append({"variable": v, "max_abs_diff": diff, "max_rel_diff": rel, "scale": scale, "ok": ok})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "g1_conformance.json"))
    ap.add_argument("--lanes", type=int, default=4)
    args = ap.parse_args()

    from importlib.metadata import version

    from phoskintime.networkmodel.sim.conformance import GOLDEN, MODELS, golden_experiments
    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes, times_for
    from phoskintime.networkmodel.sim.model import load
    from phoskintime.networkmodel.sim.run import outputs
    from phoskintime_core.sbml_import import Unsupported, from_sbml

    subprocess.run(["cargo", "build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run"],
                   cwd=ROOT, check=True)
    record = {
        "gate": "G1 conformance",
        "command": "python -I gates/g1_conformance.py" + (f" --lanes {args.lanes}" if args.lanes != 4 else ""),
        "tolerance": {"rel_of_max": TOL_REL, "abs": TOL_ABS,
                      "rule": "max_t |core - ref| <= rel_of_max * max_t |ref| + abs"},
        "reference": {"engine": "libroadrunner", "version": version("libroadrunner"), "rtol": REF_RTOL,
                      "atol": REF_ATOL}, "core_atol": CORE_ATOL,
        "phoskintime": version("phoskintime"),
        "core_binary_sha256": hashlib.sha256(CORE_RUN.read_bytes()).hexdigest(),
        "machine": {"cpu": platform.processor() or platform.machine()},
        "cases": [],
    }
    with tempfile.TemporaryDirectory(prefix="g1_") as tmp:
        tmp = Path(tmp)
        for name in MODELS:
            model = load(GOLDEN / f"{name}.xml")
            variables = outputs(model)
            stored = pd.read_csv(GOLDEN / f"{name}.reference.csv")
            for exp in golden_experiments(name):
                for scenario, perts in exp.scenarios():
                    case = {"family": name, "scenario": scenario}
                    sbml = apply_structure(model, perts)
                    before, timed = parameter_changes(model, perts)
                    times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
                    t0 = time.perf_counter()
                    ref = reference(model, sbml, before, timed, times, variables)
                    case["reference_seconds"] = time.perf_counter() - t0
                    # stored golden trajectory (info)
                    g = stored[stored.scenario == scenario]
                    if len(g):
                        want = g.pivot(index="time", columns="variable", values="value")[variables].to_numpy(float)
                        case["reference_vs_stored_golden_max_rel"] = float(
                            np.max(np.abs(ref - want)) / max(float(np.max(np.abs(want))), 1e-300))
                    p = tmp / f"{name}_{len(record['cases'])}.xml"
                    p.write_text(sbml)
                    try:
                        cm = from_sbml(p)
                    except Unsupported as exc:
                        case.update(ok=False, refused=str(exc))
                        record["cases"].append(case)
                        continue
                    mp = tmp / f"{name}_{len(record['cases'])}.core.json"
                    mp.write_text(json.dumps(cm, allow_nan=False))
                    job = {"model": str(mp), "lanes": args.lanes,
                           "cases": [{"name": scenario, "constants": before,
                                      "changes": [[t, v] for t, v in timed if t < times[-1]],
                                      "times": times, "selections": variables}]}
                    jp = tmp / "job.json"
                    jp.write_text(json.dumps(job))
                    t0 = time.perf_counter()
                    run = subprocess.run([str(CORE_RUN), str(jp)], capture_output=True, text=True)
                    case["core_seconds_incl_load"] = time.perf_counter() - t0
                    if run.returncode != 0:
                        case.update(ok=False, error=run.stderr[-2000:])
                        record["cases"].append(case)
                        continue
                    out = json.loads(run.stdout)
                    if "compile_error" in out:
                        case.update(ok=False, error=out["compile_error"])
                        record["cases"].append(case)
                        continue
                    record.setdefault("core", {k: out[k] for k in ("isa", "lanes", "rtol", "atol", "core_version")})
                    if out["atol"] != CORE_ATOL:
                        case.update(ok=False, error=f"core ran at atol {out['atol']}, the gate's floor assumes {CORE_ATOL}")
                        record["cases"].append(case)
                        continue
                    res = out["results"][0]
                    if not res["ok"]:
                        case.update(ok=False, error=res["error"])
                        record["cases"].append(case)
                        continue
                    traj = compare(np.asarray(res["values"], float), ref, variables)
                    worst = max(traj, key=lambda d: d["max_rel_diff"] or 0.0)
                    case.update(ok=all(d["ok"] for d in traj), steps=res["steps"], rejected=res["rejected"],
                                trajectories=len(traj), failed=[d["variable"] for d in traj if not d["ok"]],
                                worst_variable=worst["variable"], worst_rel=worst["max_rel_diff"],
                                detail=traj)
                    record["cases"].append(case)
                    print(f"{name:14} {scenario:28} {'pass' if case['ok'] else 'FAIL'}  worst {worst['max_rel_diff']:.2e}"
                          f" ({worst['variable']}) steps {res['steps']}", flush=True)
    record["families"] = {f: all(c["ok"] for c in record["cases"] if c["family"] == f) for f in MODELS}
    record["status"] = "pass" if all(record["families"].values()) else "fail"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1))
    print("G1 conformance:", record["status"], record["families"])
    return 0 if record["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
