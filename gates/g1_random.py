"""Gate G1, part 2: every exportable mechanism (4 families + models/examples) at its start θ and 100 random θ.

Per mechanism (one subprocess each; PhosKinTime keeps module state between problems):

- the problem of the synthetic network ``gates/export_examples.py`` uses (8 proteins, seed 0, the settings the
  example names); θ draws uniform inside the raw bounds (``problem.lower``/``upper``; raw θ is PhosKinTime's
  search space: ln of the physical value under the log parameterisation, so this is log-uniform there), seed
  20261223 (ACCEPTANCE.md G1); a parameter with an infinite bound keeps its start value (recorded);
- each θ: ``export_plan`` writes the SBML from the plan at θ and the core model from that SBML;
- reference: libroadrunner at rtol = atol = 1e-12 on that SBML; core: its default tolerances, 4 lanes, the draws of
  one mechanism batched (their models differ only in constant values; checked, else run one by one);
- outputs: every state and every assignment at ``problem.solver_times``; pass per trajectory as in part 1.

A draw whose reference run fails is reported (``reference_failed``) and is not a pass.

Run: ``.ref-env-074/bin/python -I gates/g1_random.py [--draws 100] [--only NAME ...]``
(writes ``gates/results/g1_random.json``; work under ``runs/g1_random/``).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".ref-env-074" / "src-phoskintime"
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gates"))

SEED = 20261223
# ACCEPTANCE.md G1 (owner amendments 2026-12-24): reference at rtol = atol = 1e-12 (at 1e-10 it was 1-4e-6 off on
# kinase_complex); max_t |core - ref| <= TOL_REL max_t |ref| + TOL_ABS, TOL_ABS the larger of the two runs'
# absolute tolerances (below it one of them does not resolve a difference)
REF_RTOL = REF_ATOL = 1e-12
CORE_ATOL = 1e-10  # the core's default atol, which this gate runs at; a run reporting another atol is a core_error
TOL_REL = 1e-6
TOL_ABS = max(REF_ATOL, CORE_ATOL)
CORE_RUN_DEFAULT = ROOT / "target" / "release" / "pktcore-run"
# PKTCORE_GATE_BIN: another pktcore-run (a diagnosis next to a running gate); then nothing is built
CORE_RUN = Path(os.environ.get("PKTCORE_GATE_BIN") or CORE_RUN_DEFAULT)


def _examples():
    spec = importlib.util.spec_from_file_location("_export_examples", ROOT / "gates" / "export_examples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reference(sbml: Path, times, variables) -> np.ndarray:
    import roadrunner

    rr = roadrunner.RoadRunner(str(sbml))
    rr.integrator.relative_tolerance = REF_RTOL
    rr.integrator.absolute_tolerance = REF_ATOL
    rr.integrator.maximum_num_steps = 10**7
    res = np.asarray(rr.simulate(times=list(times), selections=["time", *variables]))
    return res[:, 1:]


def compare(core: np.ndarray, ref: np.ndarray, variables) -> list[dict]:
    out = []
    for j, v in enumerate(variables):
        r, c = ref[:, j], core[:, j]
        scale = float(np.max(np.abs(r)))
        diff = float(np.max(np.abs(c - r)))
        if not np.all(np.isfinite(r)):
            out.append({"variable": v, "ok": False, "note": "reference not finite"})
            continue
        bound = TOL_REL * scale + TOL_ABS
        out.append({"variable": v, "max_rel_diff": diff / scale if scale > 0.0 else None, "max_abs_diff": diff,
                    "scale": scale, "of_bound": diff / bound, "ok": bool(diff <= bound)})
    return out


def strip_values(m: dict) -> str:
    """The model without its constant values (draws of one mechanism must agree on everything else)."""
    m = dict(m)
    m["constants"] = [c["id"] for c in m["constants"]]
    m["source"] = {}
    return json.dumps(m, sort_keys=True)


def one(path: Path | None, family: str | None, work: Path, n_draws: int, lanes: int, policy: str = "",
        method: str = "", steady_method: str = "",
        rest_settle: str = "") -> dict:
    from phoskintime_core import export as ex
    from phoskintime_core.sbml_import import Unsupported

    exm = _examples()
    gen = exm._gen()
    work.mkdir(parents=True, exist_ok=True)
    extra_settings, knobs = exm.NEEDS.get(path.stem if path else "", ({}, {}))
    paths = gen.write_network(work / "data", 8, 0, **knobs)
    settings = {} if family else {"mechanism": str(path), **extra_settings}
    if policy:
        settings["initial_condition_policy"] = policy
    conf = gen.write_network_config(work, paths, family or "distributive", settings=settings)
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    from phoskintime.networkmodel.run import api

    name = family or path.stem
    rec = {"mechanism": name, "draws": n_draws, "seed": SEED, "policy": policy or "default",
           "steady_method": steady_method or "default"}
    try:
        # the reference's rest-state method, as the run's own option (ACCEPTANCE.md, 2026-12-27 G1 amendment)
        extra = ["--steady-state-method", steady_method] if steady_method else []
        prob = api.problem(str(conf), extra, work_dir=work / "work")
        eff = api._problem_settings(prob)
    except Exception as exc:  # noqa: BLE001
        rec.update(outcome="reference_failed", error=f"{type(exc).__name__}: {exc}"[:800])
        return rec
    lo, hi = np.asarray(prob.lower, float), np.asarray(prob.upper, float)
    start = np.asarray(prob.theta_start, float)
    finite = np.isfinite(lo) & np.isfinite(hi)
    rng = np.random.default_rng(SEED)
    draws = [("start", start)]
    for k in range(n_draws):
        u = rng.random(start.size)
        th = np.where(finite, lo + u * (hi - lo), start)
        draws.append((f"draw{k:03d}", th))
    rec.update(theta_size=int(start.size), theta_unbounded_kept_at_start=int((~finite).sum()),
               parameterisation=getattr(prob, "parameterisation", None))
    times = [float(t) for t in np.asarray(prob.solver_times, float)]
    rec["times"] = times

    exported = []
    cases = []
    for label, th in draws:
        folder = work / "draws" / label
        try:
            model, sbml = ex.export_plan(prob, th, eff, folder)
        except Unsupported as exc:
            rec.update(outcome="refused", feature=exc.feature, where=exc.where)
            return rec
        except Exception as exc:  # noqa: BLE001 - PhosKinTime could not build this θ (e.g. no steady state)
            err = f"{type(exc).__name__}: {exc}"[:400]
            if policy == "steady_state_all" and type(exc).__name__ == "SteadyStateError":
                # PhosKinTime has no accepted rest state here: excluded and recorded (ACCEPTANCE.md 2026-12-27)
                cases.append({"draw": label, "ok": False, "outcome": "excluded_reference_no_steady_state",
                              "error": err})
            else:
                cases.append({"draw": label, "ok": False, "outcome": "export_failed", "error": err})
            continue
        exported.append((label, model, sbml))
    if not exported:
        rec.update(outcome="no_draw_exported", cases=cases)
        return rec
    variables = [s["id"] for s in exported[0][1]["states"]] + [a["target"] for a in exported[0][1]["assignments"]]
    base = exported[0][1]
    same = all(strip_values(m) == strip_values(base) for _, m, _ in exported)
    rec["batched"] = same

    # reference
    refs = {}
    for label, _, sbml in exported:
        t0 = time.perf_counter()
        try:
            refs[label] = reference(sbml, times, variables)
        except Exception as exc:  # noqa: BLE001
            refs[label] = None
            cases.append({"draw": label, "ok": False, "outcome": "reference_failed",
                          "error": f"{type(exc).__name__}: {exc}"[:400]})
    # core
    def run(model_path, job_cases):
        job = {"model": str(model_path), "lanes": lanes, "cases": job_cases}
        if method:
            job["method"] = method
        if rest_settle:
            job["rest_settle"] = rest_settle
        jp = work / "job.json"
        jp.write_text(json.dumps(job))
        r = subprocess.run([str(CORE_RUN), str(jp)], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-1500:])
        out = json.loads(r.stdout)
        if "compile_error" in out:
            raise RuntimeError(out["compile_error"])
        return out

    core_results = {}
    t0 = time.perf_counter()
    try:
        if same:
            mp = work / "draws" / exported[0][0] / "model.core.json"
            job_cases = [{"name": label, "constants": {c["id"]: c["value"] for c in m["constants"]
                                                       if c["value"] is not None},
                          "times": times, "selections": variables} for label, m, _ in exported]
            out = run(mp, job_cases)
            core_results = {r["name"]: r for r in out["results"]}
        else:
            for label, _, _ in exported:
                out = run(work / "draws" / label / "model.core.json",
                          [{"name": label, "times": times, "selections": variables}])
                core_results[label] = out["results"][0]
        rec["core"] = {k: out.get(k) for k in ("isa", "method", "lanes", "rtol", "atol", "core_version")}
        if out.get("atol") != CORE_ATOL:
            raise RuntimeError(f"core ran at atol {out.get('atol')}, the gate's floor assumes {CORE_ATOL}")
    except RuntimeError as exc:
        rec.update(outcome="core_error", error=str(exc))
        return rec
    rec["core_seconds_incl_load"] = time.perf_counter() - t0

    for label, _, _ in exported:
        ref = refs.get(label)
        if ref is None:
            continue
        res = core_results[label]
        if not res["ok"]:
            cases.append({"draw": label, "ok": False, "outcome": "core_failed", "error": res["error"]})
            continue
        traj = compare(np.asarray(res["values"], float), ref, variables)
        bad = [d for d in traj if not d["ok"]]
        worst = max((d.get("max_rel_diff") or 0.0) for d in traj)
        cases.append({"draw": label, "ok": not bad, "outcome": "compared", "worst_rel": worst,
                      "worst_of_bound": max(d.get("of_bound", float("inf")) for d in traj),
                      "steps": res["steps"], "n_failed": len(bad), "failed": bad[:20],
                      # the core's rest state accepted through its rounding floor (ACCEPTANCE.md 2026-12-27)
                      **({"rounding_floor": True} if res.get("steady_rounding_floor") else {})})
    rec["cases"] = cases
    counts = {}
    for c in cases:
        k = "pass" if c["ok"] else c["outcome"] if c["outcome"] != "compared" else "fail"
        counts[k] = counts.get(k, 0) + 1
    rec["counts"] = counts
    rec["rounding_floor_draws"] = sum(1 for c in cases if c.get("rounding_floor"))
    rec["worst_rel"] = max((c.get("worst_rel") or 0.0) for c in cases) if cases else None
    excluded = counts.get("excluded_reference_no_steady_state", 0)
    if counts.get("pass", 0) + excluded == len(draws):
        rec["outcome"] = "pass" if counts.get("pass", 0) > 0 else "no_draw_compared"
    else:
        rec["outcome"] = "fail"
    return rec


def _shown(work: str) -> str:
    """The work folder as the result file shows it: relative to the checkout, else a placeholder (no local path;
    a work folder in another checkout, e.g. from a worktree, made `relative_to` raise after the whole run)."""
    try:
        return Path(work).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return "<work>"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "g1_random.json"))
    ap.add_argument("--work", default=str(ROOT / "runs" / "g1_random"))
    ap.add_argument("--draws", type=int, default=100)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--policy", default="", help="initial_condition_policy for every problem (default: the config's)")
    ap.add_argument("--method", default="", help="the core's method (default: pktcore-run's)")
    ap.add_argument("--steady-method", default="",
                    help="the reference's steady_state_method (PhosKinTime run option; default: the config's)")
    ap.add_argument("--rest-settle", default="", help="the core's rest_settle (default: pktcore-run's)")
    args = ap.parse_args()
    if not os.environ.get("PKTCORE_GATE_BIN"):
        subprocess.run(["cargo", "build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run"],
                       cwd=ROOT, check=True)
    examples = sorted((SRC / "models" / "examples").glob("*.toml"))
    jobs = [(None, f) for f in ("distributive", "sequential", "combinatorial", "saturation")]
    jobs += [(p, None) for p in examples]
    if args.only:
        jobs = [j for j in jobs if (j[1] or j[0].stem) in args.only]
    results = []
    for path, fam in jobs:
        name = fam or path.stem
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-I", __file__, "--_one", str(path) if path else "", fam or "",
                            str((Path(args.work) / name).resolve()), str(args.draws), str(args.lanes), args.policy,
                            args.method, args.steady_method, args.rest_settle],
                           capture_output=True, text=True)
        try:
            rec = json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            rec = {"mechanism": name, "outcome": "harness_error", "error": (r.stderr or r.stdout)[-2000:]}
        rec["seconds"] = time.perf_counter() - t0
        results.append(rec)
        print(f"{name:32} {rec['outcome']:18} {rec.get('counts', '')} worst {rec.get('worst_rel')} "
              f"{rec.get('feature') or rec.get('error', '')[:200]} ({rec['seconds']:.0f} s)", flush=True)
        Path(args.out).write_text(json.dumps({"partial": True, "results": results}, indent=1))
    status = "pass" if all(r["outcome"] in ("pass", "refused") for r in results) else "fail"
    out = {"gate": "G1 random θ",
           "command": "python -I gates/g1_random.py" + (f" --draws {args.draws}" if args.draws != 100 else "")
                      + (f" --policy {args.policy}" if args.policy else "")
                      + (f" --method {args.method}" if args.method else "")
                      + (f" --steady-method {args.steady_method}" if args.steady_method else "")
                      + (f" --rest-settle {args.rest_settle}" if args.rest_settle else "")
                      + (f" --work {_shown(args.work)}"
                         if Path(args.work).resolve() != (ROOT / "runs" / "g1_random").resolve() else ""),
           "policy": args.policy or "default",
           "method": args.method or "default",
           "steady_method": args.steady_method or "default",
           "rest_settle": args.rest_settle or "default",
           "tolerance": {"rel_of_max": TOL_REL, "abs": TOL_ABS,
                         "rule": "max_t |core - ref| <= rel_of_max * max_t |ref| + abs"},
           "reference": {"engine": "libroadrunner", "rtol": REF_RTOL, "atol": REF_ATOL}, "core_atol": CORE_ATOL,
           "seed": SEED, "status": status,
           "core_binary_sha256": hashlib.sha256(CORE_RUN.read_bytes()).hexdigest(),
           "summary": {r["mechanism"]: r["outcome"] for r in results}, "results": results}
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("G1 random θ:", status)
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_one":
        p, fam, work, n, lanes = sys.argv[2:7]
        policy = sys.argv[7] if len(sys.argv) > 7 else ""
        method = sys.argv[8] if len(sys.argv) > 8 else ""
        steady_method = sys.argv[9] if len(sys.argv) > 9 else ""
        rest_settle = sys.argv[10] if len(sys.argv) > 10 else ""
        try:
            rec = one(Path(p) if p else None, fam or None, Path(work), int(n), int(lanes), policy, method,
                      steady_method, rest_settle)
        except Exception as exc:  # noqa: BLE001
            rec = {"mechanism": fam or Path(p).stem, "outcome": "harness_error",
                   "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-3000:]}
        print(json.dumps(rec))
        sys.exit(0)
    sys.exit(main())
