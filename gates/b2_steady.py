"""Gate B2 (ACCEPTANCE.md, "B2 steady state"): ``Model.steady_state`` and ``Model.rest_report``.

- ``b2_1``: G1 ``steady_state_all`` with ``simulation+newton``: the verdict of that run of ``gates/g1_random.py``
  (``--g1-result``), not measured again here;
- ``b2_2``: per G1 draw, ``Model.steady_state`` from the data-built state (the core model's initial values and initial
  assignments) against PhosKinTime's rest state (the draw's SBML at load), per state
  ``|core - ref| <= 1e-6 |ref| + 1e-10``; draws without an accepted reference rest state are excluded and counted;
- ``b2_3``: status mapping on invented closed-form models; ``max_time`` / ``wall_time`` also against the status of
  PhosKinTime's ``sim.steady.simulate_to_rest`` on the same model;
- ``b2_4``: ``Model.rest_report`` against PhosKinTime's rates and stability code (``SbmlModel._stability``) on the
  draw's SBML, at the data-built state and at the reference's rest state: ``max_abs_rate`` and ``min_state``
  ``1e-6 |ref| + 1e-10``, ``max_real_eigenvalue`` ``1e-5 |ref| + 1e-10``.

``--g1-work`` is the work folder of the G1 ``steady_state_all`` run (read only; its per-draw exports). The built module
is taken from ``python/``. Run:
``.ref-env-074/bin/python -I gates/b2_steady.py --g1-work <work> --g1-result <result>``.
Writes ids, counts and worst fractions of a bound only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

REL, ABS, REL_EIG = 1e-6, 1e-10, 1e-5
QUANTITIES = {"max_abs_rate": REL, "min_state": REL, "max_real_eigenvalue": REL_EIG}


def frac(core, ref, rel=REL) -> float:
    """``|core - ref| / (rel |ref| + 1e-10)``, the worst element; inf when either is not finite."""
    core, ref = np.asarray(core, float), np.asarray(ref, float)
    if core.shape != ref.shape or not (np.isfinite(core).all() and np.isfinite(ref).all()):
        return float("inf")
    return float((np.abs(core - ref) / (rel * np.abs(ref) + ABS)).max(initial=0.0))


# ------------------------------------------------------------------------------------------- one mechanism (b2_2, b2_4)

def mechanism(name: str, work: Path, labels: list[str], scratch: Path) -> dict:
    """Runs in its own process: PhosKinTime keeps module state (the config path) between problems."""
    import roadrunner
    from phoskintime_core import Model

    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(work / "config.toml")
    from phoskintime.networkmodel.exchange.sbml import plan_at
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim import steady as S
    from phoskintime.networkmodel.sim.simulate_sbml import SbmlModel

    prob = api.problem(str(work / "config.toml"), ["--steady-state-method", "simulation+newton"],
                       work_dir=scratch)
    plan, _start, _fitted = plan_at(prob, prob.theta_start, api._problem_settings(prob))
    laws = list(getattr(plan, "conservation_laws", None) or [])
    state_map = list(plan.state_map)
    model_like = SimpleNamespace(conservation_laws=laws, state_map=state_map)

    one = {"compared": 0, "within": 0, "not_accepted": {}, "worst_fraction": 0.0, "failed_draws": []}
    rep = {p: {k: {"compared": 0, "within": 0, "worst_fraction": 0.0, "skipped_one_side": 0, "skipped_both": 0}
               for k in QUANTITIES} for p in ("data_built", "reference_rest")}
    errors = []
    for label in labels:
        folder = work / "draws" / label
        try:
            doc = json.loads((folder / "model.core.json").read_text())
            model = Model.from_json(json.dumps(doc))
            t0, tol = float(doc["steady_state"]["t_hold"]), float(doc["steady_state"]["tol"])
            ids = list(model.state_ids)
            rr = roadrunner.RoadRunner(str(folder / "model.xml"))
            floating = list(rr.model.getFloatingSpeciesIds())
            order = np.array([floating.index(s) for s in state_map], dtype=int)
            to_map = np.array([ids.index(s) for s in state_map], dtype=int)
            ref_rest = np.asarray(rr.model.getFloatingSpeciesAmounts(), float)[order]
            data_built = np.asarray(model.initial_state(t0), float)[to_map]

            r = model.steady_state(t0, tol=tol)
            one["compared"] += 1
            if not r["accepted"]:
                one["not_accepted"][r["status"]] = one["not_accepted"].get(r["status"], 0) + 1
                one["failed_draws"].append(label)
            else:
                f = frac(np.asarray(r["y"], float)[to_map], ref_rest)
                one["worst_fraction"] = max(one["worst_fraction"], f)
                one["within"] += f <= 1.0
                if f > 1.0:
                    one["failed_draws"].append(label)

            rr.model.setTime(t0)
            rates = S.rates_function(rr, order)
            for point, y in (("data_built", data_built), ("reference_rest", ref_rest)):
                y_core = np.empty(len(ids))
                y_core[to_map] = y
                got = model.rest_report(t0, y_core)
                dy = rates(y)
                st = SbmlModel._stability(model_like, rr, order, y, S.Deadline(S.DEFAULT_WALL_TIME))
                want = {"max_abs_rate": float(np.max(np.abs(dy))), "min_state": float(np.min(y)),
                        "max_real_eigenvalue": st["max_real_eigenvalue"]}
                for k, rel in QUANTITIES.items():
                    q = rep[point][k]
                    a, b = got[k], want[k]
                    if a is None and b is None:
                        q["skipped_both"] += 1
                        continue
                    if a is None or b is None:
                        q["skipped_one_side"] += 1
                        continue
                    f = frac(a, b, rel)
                    q["compared"] += 1
                    q["within"] += f <= 1.0
                    q["worst_fraction"] = max(q["worst_fraction"], f)
        except Exception as exc:  # noqa: BLE001 - counted, a fail
            errors.append({"draw": label, "error": type(exc).__name__})
    one["failed_draws"] = one["failed_draws"][:10]
    return {"b2_2": one, "b2_4": rep, "errors": errors, "conservation_laws": len(laws)}


# ------------------------------------------------------------------------------------------------------------- b2_3

def core_model(states, reactions, constants=()):
    from phoskintime_core import Model

    return Model.from_json(json.dumps({
        "format": "phoskintime-core-model/1", "id": "m", "source": {"invented": "gates/b2_steady.py"},
        "constants": [{"id": k, "value": v} for k, v in constants], "discrete": [],
        "states": [{"id": s, "initial": v} for s, v in states], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": r, "rate": rate, "stoichiometry": s} for r, rate, s in reactions],
        "rate_rules": [], "events": [], "observables": [], "breakpoints": []}))


def decay_sbml(kin: float, k: float) -> str:
    """A' = kin - k A from A = 0, the same model as ``core_model``'s decay."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    c = m.createCompartment()
    c.setId("cell"), c.setSize(1.0), c.setConstant(True), c.setSpatialDimensions(3)
    s = m.createSpecies()
    s.setId("A"), s.setCompartment("cell"), s.setInitialAmount(0.0), s.setHasOnlySubstanceUnits(True)
    s.setBoundaryCondition(False), s.setConstant(False)
    for pid, value in (("kin", kin), ("k", k)):
        p = m.createParameter()
        p.setId(pid), p.setValue(value), p.setConstant(True)
    for rid, formula, sign in (("prod", "kin", 1), ("deg", "k * A", -1)):
        r = m.createReaction()
        r.setId(rid), r.setReversible(False)
        ref = r.createProduct() if sign > 0 else r.createReactant()
        ref.setSpecies("A"), ref.setStoichiometry(1.0), ref.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(formula))
    return libsbml.writeSBMLToString(doc)


def phoskintime_status(kin: float, k: float, *, max_time: float, wall_time: float) -> str:
    import roadrunner
    from phoskintime.networkmodel.sim import steady as S

    rr = roadrunner.RoadRunner(decay_sbml(kin, k))
    return S.simulate_to_rest(rr, np.array([0]), t0=0.0, tol=1e-8, max_time=max_time, deadline=S.Deadline(wall_time),
                              rtol=1e-10, atol=1e-12, max_steps=10**6)["status"]


def part_b2_3() -> dict:
    decay = lambda kin, k: core_model(  # noqa: E731
        [("A", 0.0)], [("in", "kin", [["A", 1]]), ("out", ["*", "k", "A"], [["A", -1]])], [("kin", kin), ("k", k)])
    grows = core_model([("A", 0.0)], [("in", 1.0, [["A", 1]])])
    unstable = core_model([("A", 1.0)], [("g", ["-", "A", 1.0], [["A", 1]])])
    cases = {
        "relaxing": (lambda: decay(1.5, 0.5).steady_state(0.0), "converged", True, None),
        "slow_max_time": (lambda: decay(1.0, 1e-3).steady_state(0.0, max_time=1e-3), "max_time", False,
                          (1.0, 1e-3, {"max_time": 1e-3, "wall_time": 1e9})),
        "wall_time": (lambda: decay(1.0, 1e-3).steady_state(0.0, wall_time=1e-12), "wall_time", False,
                      (1.0, 1e-3, {"max_time": 1e7, "wall_time": 1e-12})),
        "no_rest_state": (lambda: grows.steady_state(0.0), "failed", False, None),
        "unstable": (lambda: unstable.steady_state(0.0), "converged", False, None),
    }
    out = {}
    for name, (call, status, accepted, ref) in cases.items():
        r = call()
        rec = {"expected": [status, accepted], "core": [r["status"], r["accepted"]],
               "pass": r["status"] == status and r["accepted"] is accepted
                       and (r["y"] is not None) is accepted}
        if ref is not None:
            kin, k, limits = ref
            rec["phoskintime_status"] = phoskintime_status(kin, k, **limits)
            rec["pass"] = bool(rec["pass"] and rec["phoskintime_status"] == r["status"])
        out[name] = rec
    return {"cases": out, "pass": all(v["pass"] for v in out.values())}


# -------------------------------------------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1-work", required=True, help="work folder of the G1 steady_state_all run (read only)")
    ap.add_argument("--g1-result", required=True, help="result file of that run (B2-1)")
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "b2_steady.json"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    from concurrent.futures import ThreadPoolExecutor

    from phoskintime_core import _core

    g1 = json.loads(Path(a.g1_result).read_text())
    if g1.get("policy") != "steady_state_all" or g1.get("steady_method") != "simulation+newton":
        raise SystemExit("--g1-result is not a steady_state_all simulation+newton run")
    rec = {"gate": "B2 steady state", "protocol": "ACCEPTANCE.md, B2 steady state",
           "tolerance": {"rel": REL, "abs": ABS, "rel_eigenvalue": REL_EIG},
           "core_module_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
           "command": "python -I gates/b2_steady.py --g1-work <G1 steady work> --g1-result <G1 steady result>",
           "b2_1": {"result_file": "gates/results/" + Path(a.g1_result).name,
                    "core_binary_sha256": g1.get("core_binary_sha256"), "status": g1["status"],
                    "mechanisms": len(g1["results"]),
                    "passed": sum(r["outcome"] in ("pass", "refused") for r in g1["results"])},
           "b2_3": part_b2_3()}

    names, per = [], {}
    for r in g1["results"]:
        if a.only and r["mechanism"] not in a.only:
            continue
        cases = r.get("cases", [])
        outcomes = [c.get("outcome") for c in cases]
        per[r["mechanism"]] = {
            "excluded_no_reference_rest_state": outcomes.count("excluded_reference_no_steady_state"),
            "reference_export_failed": outcomes.count("export_failed"),
            "labels": [c["draw"] for c in cases
                       if c.get("outcome") not in ("excluded_reference_no_steady_state", "export_failed")]}
        names.append(r["mechanism"])

    scratch = Path(tempfile.mkdtemp(prefix="b2_", dir=Path(a.g1_work).resolve().parent))

    def run(name):
        work = (Path(a.g1_work) / name).resolve()
        labels = [x for x in per[name]["labels"] if (work / "draws" / x / "model.core.json").is_file()]
        spec = json.dumps({"name": name, "work": str(work), "labels": labels, "scratch": str(scratch / name)})
        p = subprocess.run([sys.executable, "-I", __file__, "--_one"], input=spec, capture_output=True, text=True)
        try:
            res = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            print(p.stderr[-3000:], file=sys.stderr)
            res = {"harness_error": True}
        res.update({k: v for k, v in per[name].items() if k != "labels"})
        res["draws_without_export"] = len(per[name]["labels"]) - len(labels)
        print(name, "done", flush=True)
        return name, res

    with ThreadPoolExecutor(a.jobs) as pool:
        rec["mechanisms"] = dict(pool.map(run, names))

    bad2, bad4, worst2 = [], [], 0.0
    worst4 = {k: 0.0 for k in QUANTITIES}
    for name, r in rec["mechanisms"].items():
        if "harness_error" in r or r["errors"] or r["draws_without_export"]:
            bad2.append(name), bad4.append(name)
            if "harness_error" in r:
                continue
        o = r["b2_2"]
        worst2 = max(worst2, o["worst_fraction"])
        if not o["compared"] or o["within"] != o["compared"] or r["reference_export_failed"]:
            bad2.append(name)
        for point in r["b2_4"].values():
            for k, q in point.items():
                worst4[k] = max(worst4[k], q["worst_fraction"])
                if q["within"] != q["compared"] or q["skipped_one_side"]:
                    bad4.append(name)
    total = [r["b2_2"] for r in rec["mechanisms"].values() if "b2_2" in r]
    rec["b2_2"] = {"status": "fail" if bad2 else "pass" if len(names) == 25 else "not run",
                   "draws_compared": sum(o["compared"] for o in total), "within": sum(o["within"] for o in total),
                   "excluded": sum(r["excluded_no_reference_rest_state"] for r in rec["mechanisms"].values()),
                   "worst_fraction": worst2, "failing_mechanisms": sorted(set(bad2))}
    rec["b2_4"] = {"status": "fail" if bad4 else "pass" if len(names) == 25 else "not run",
                   "worst_fraction": worst4, "failing_mechanisms": sorted(set(bad4))}
    b21 = "pass" if rec["b2_1"]["status"] == "pass" else "fail"
    verdicts = [b21, rec["b2_2"]["status"], "pass" if rec["b2_3"]["pass"] else "fail", rec["b2_4"]["status"]]
    rec["status"] = "fail" if "fail" in verdicts else "not run" if "not run" in verdicts else "pass"
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print({"status": rec["status"], "b2_1": b21, "b2_2": rec["b2_2"]["status"], "b2_3": rec["b2_3"]["pass"],
           "b2_4": rec["b2_4"]["status"]})
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["--_one"]:
        s = json.loads(sys.stdin.read())
        print(json.dumps(mechanism(s["name"], Path(s["work"]), s["labels"], Path(s["scratch"]))))
        sys.exit(0)
    sys.exit(main())
