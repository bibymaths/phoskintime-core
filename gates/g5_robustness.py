"""Gate G5 (robustness): one sub-check per bullet of ACCEPTANCE.md G5, each with its own status, command and data,
collected into ``gates/results/g5_robustness.json``. The protocol the text leaves open is fixed in ACCEPTANCE.md
("Protocol details", entry 2026-12-25 G5), written before measuring.

Builds: ``f64x4`` = the default native build (AVX2 kernels, wide JIT code); ``scalar`` = the same binary with
``PKTCORE_PORTABLE=1`` (the portable kernels; ``has_avx2()`` false, so the wide code is not used either). The wasm
builds (f64x2 = simd128, scalar wasm) are ``not run``: no wasm host of the core's jobs exists yet, so G5 as a whole
cannot pass yet.

Parts (each writes ``<work>/<part>.json``; ``collect`` assembles the result file):

- ``g1 --build f64x4|scalar|all``: G1's own scripts, unchanged (``g1_conformance.py``, ``g1_random.py`` default start
  and ``--policy steady_state_all``), with that build; hours (the reference side), run in tmux;
- ``builds``: each build's G1 verdicts, and the two builds against each other on every G1 case (the core jobs of
  those runs, rerun with both builds): ``max_t |a - b| <= 1e-6 min(max_t |a|, max_t |b|) + 1e-10`` per selection;
- ``batch``: G1's random-theta sets (default start) alone (1 lane) and in batches of other compositions (widths 2,
  4, 8, 16, 32, orders, lane positions): within the G1 tolerance of the set alone; both native builds;
- ``failed_lane``: invented models, one lane failing (a finite-time blow-up, a NaN rate) at every lane position of
  widths 2..32: the other sets' values bit for bit those of the same batch without the failing set; both builds;
- ``threads``: ``pktcore fit`` (the real k1s10 and k1 problems, the reference's starts) at 1, 2, 4, 8 threads, and
  the seeded / threaded library functions (``examples/g5_seeded.rs``: profiles, GSA designs and their scans,
  bootstrap resamples, Laplace draws and their scan) at 1, 2, 4, 8 threads and seeds 1, 1, 2: every number but the
  timings and the thread count identical (sha256 of the canonical outputs); both builds;
- ``failed_solve``: invented problems whose simulation fails at some x: ``pktcore eval``, ``jaccheck``, ``timing``,
  ``fit`` (every optimizer) and the library functions of ``g5_seeded``: the failure is reported (status, count,
  error) and never scored (no number for it as a cost, not an optimum, not in a comparison).

Committed data: statuses, counts, hashes, booleans, mechanism names of the invented G1 networks; no parameter names,
no measurements, no local paths (``<work>``, ``<problems>``).

Run (Python with numpy; ``g1`` and ``builds`` need the reference environment, ``.ref-env-074/bin/python``):
``python -I gates/g5_robustness.py <part> --work <work> --bin-dir <dir with pktcore, pktcore-run>``.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "gates" / "results" / "g5_robustness.json"

# ACCEPTANCE.md G1 (owner amendments 2026-12-24): max_t |core - ref| <= TOL_REL max_t |ref| + TOL_ABS, TOL_ABS the
# larger of the two runs' absolute tolerances (both runs here at the core's default atol 1e-10)
TOL_REL = 1e-6
TOL_ABS = 1e-10
CORE_ATOL = 1e-10

BUILDS = {"f64x4": {"PKTCORE_PORTABLE": None}, "scalar": {"PKTCORE_PORTABLE": "1"}}
EXPECT = {"f64x4": {"portable": False}, "scalar": {"portable": True}}
G1_PARTS = {
    "conformance": ["gates/g1_conformance.py"],
    "random_default": ["gates/g1_random.py"],
    "random_steady": ["gates/g1_random.py", "--policy", "steady_state_all", "--steady-method", "simulation+newton"],
}
SEED = 20261225  # the shuffles of the batch compositions
THREADS = [1, 2, 4, 8]
MAX_WORKERS = 4  # parallel pktcore processes of one part (the machine is shared)


# ---------------------------------------------------------------- helpers

def env_of(build: str) -> dict:
    env = dict(os.environ)
    for k, v in BUILDS[build].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    env.pop("PKTCORE_JIT", None)
    return env


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bits(v) -> bytes:
    """IEEE bits of a JSON number (None = NaN as serde_json writes it)."""
    return struct.pack("<d", float("nan") if v is None else float(v))


def same_bits(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    fa = [bits(v) for row in a for v in row]
    fb = [bits(v) for row in b for v in row]
    return len(a) == len(b) and fa == fb


def arr(values) -> np.ndarray:
    return np.asarray([[np.nan if v is None else v for v in row] for row in values], float)


def run_job(bin_dir: Path, build: str, job: dict, path: Path) -> dict:
    """``pktcore-run`` on ``job`` (written to ``path``) with the build's environment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job))
    r = subprocess.run([str(bin_dir / "pktcore-run"), str(path)], capture_output=True, text=True, env=env_of(build))
    if r.returncode != 0:
        return {"harness_error": r.stderr[-1500:]}
    out = json.loads(r.stdout)
    if "compile_error" in out:
        return {"harness_error": out["compile_error"]}
    return out


def check_build(out: dict, build: str) -> str | None:
    """The run reports the build it was asked for (portable switch, atol)."""
    if out.get("portable") != EXPECT[build]["portable"]:
        return f"run reports portable={out.get('portable')}, expected {EXPECT[build]['portable']}"
    if out.get("atol") != CORE_ATOL:
        return f"run at atol {out.get('atol')}, the floor assumes {CORE_ATOL}"
    return None


def traj_bound(core: np.ndarray, ref: np.ndarray) -> tuple[bool, float]:
    """G1's rule with ``ref`` the reference: per selection max_t |core - ref| <= 1e-6 max_t |ref| + 1e-10; the
    largest diff / bound over the selections."""
    if core.shape != ref.shape or not (np.all(np.isfinite(core)) and np.all(np.isfinite(ref))):
        return False, float("inf")
    diff = np.max(np.abs(core - ref), axis=0)
    bound = TOL_REL * np.max(np.abs(ref), axis=0) + TOL_ABS
    return bool(np.all(diff <= bound)), float(np.max(diff / bound)) if diff.size else 0.0


def pair_bound(a: np.ndarray, b: np.ndarray) -> tuple[bool, float]:
    """Two builds (no reference): the G1 rule with either as the reference, the stricter scale."""
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False, float("inf")
    diff = np.max(np.abs(a - b), axis=0)
    bound = TOL_REL * np.minimum(np.max(np.abs(a), axis=0), np.max(np.abs(b), axis=0)) + TOL_ABS
    return bool(np.all(diff <= bound)), float(np.max(diff / bound)) if diff.size else 0.0


def write(work: Path, part: str, rec: dict) -> None:
    (work / f"{part}.json").write_text(json.dumps(rec, indent=1))
    print(f"{part}: {rec.get('status')}", flush=True)


def bin_info(bin_dir: Path) -> dict:
    return {k: sha256_file(bin_dir / k)[:16] for k in ("pktcore", "pktcore-run") if (bin_dir / k).exists()}


# ---------------------------------------------------------------- g1: G1's scripts with a build

def part_g1(a) -> int:
    work = Path(a.work)
    builds = list(BUILDS) if a.build == "all" else [a.build]
    procs = []
    for build in builds:
        bw = work / "g1" / build
        bw.mkdir(parents=True, exist_ok=True)
        env = env_of(build)
        env["PKTCORE_GATE_BIN"] = str(Path(a.bin_dir) / "pktcore-run")
        for name, script in G1_PARTS.items():
            cmd = [sys.executable, "-I", str(ROOT / script[0]), *script[1:], "--out", str(bw / f"{name}.json")]
            if name != "conformance":
                cmd += ["--work", str(bw / name)]
            log = open(bw / f"{name}.log", "w")
            procs.append((build, name, cmd, time.time(), subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log,
                                                                          stderr=subprocess.STDOUT), log))
    for build in builds:
        print(f"G1 with build {build}: {len(G1_PARTS)} parts started", flush=True)
    done = {}
    left = list(procs)
    while left:  # each part's time at its own end (not when the loop reaches it)
        for item in list(left):
            build, name, cmd, t0, p, log = item
            rc = p.poll()
            if rc is None:
                continue
            log.close()
            left.remove(item)
            done.setdefault(build, {})[name] = {"exit": rc, "seconds": time.time() - t0,
                                                "command": " ".join(["python -I", *cmd[2:]])}
            print(f"{build} {name}: exit {rc} ({time.time() - t0:.0f} s)", flush=True)
        if left:
            time.sleep(5)
    for build, parts in done.items():
        (work / "g1" / build / "summary.json").write_text(json.dumps(
            {"build": build, "env": {k: v for k, v in BUILDS[build].items()}, "bin": bin_info(Path(a.bin_dir)),
             "parts": parts}, indent=1))
    return 0


# ---------------------------------------------------------------- builds

def g1_cases(work: Path, build: str, part: str) -> list[tuple[str, dict]]:
    """The core jobs of a G1 random run (one per mechanism; per draw where the draws were not batched)."""
    res = json.loads((work / "g1" / build / f"{part}.json").read_text())
    jobs = []
    for rec in res["results"]:
        mech = rec["mechanism"]
        mw = work / "g1" / build / part / mech
        if not (mw / "job.json").exists() or "times" not in rec:
            continue
        if rec.get("batched"):
            jobs.append((mech, json.loads((mw / "job.json").read_text())))
        else:
            for c in rec.get("cases", []):
                mp = mw / "draws" / c["draw"] / "model.core.json"
                if mp.exists():
                    m = json.loads(mp.read_text())
                    var = [s["id"] for s in m["states"]] + [x["target"] for x in m["assignments"]]
                    jobs.append((f"{mech}/{c['draw']}", {"model": str(mp), "lanes": 4, "cases": [
                        {"name": c["draw"], "times": rec["times"], "selections": var}]}))
    return jobs


def conformance_jobs(tmp: Path) -> list[tuple[str, dict]]:
    """The core jobs of G1 part 1 (gates/g1_conformance.py builds them in a temporary folder; the same steps)."""
    sys.path.insert(0, str(ROOT / "python"))
    from phoskintime.networkmodel.sim.conformance import GOLDEN, MODELS, golden_experiments
    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes, times_for
    from phoskintime.networkmodel.sim.model import load
    from phoskintime.networkmodel.sim.run import outputs
    from phoskintime_core.sbml_import import Unsupported, from_sbml

    jobs = []
    for name in MODELS:
        model = load(GOLDEN / f"{name}.xml")
        variables = outputs(model)
        for exp in golden_experiments(name):
            for scenario, perts in exp.scenarios():
                sbml = apply_structure(model, perts)
                before, timed = parameter_changes(model, perts)
                times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
                k = len(jobs)
                p = tmp / f"{name}_{k}.xml"
                p.write_text(sbml)
                try:
                    cm = from_sbml(p)
                except Unsupported:
                    continue
                mp = tmp / f"{name}_{k}.core.json"
                mp.write_text(json.dumps(cm, allow_nan=False))
                jobs.append((f"{name}/{scenario}", {"model": str(mp), "lanes": 4, "cases": [
                    {"name": scenario, "constants": before, "changes": [[t, v] for t, v in timed if t < times[-1]],
                     "times": times, "selections": variables}]}))
    return jobs


def compare_runs(oa: dict, ob: dict) -> dict:
    """Two builds' outputs of one job, per case."""
    ra = {r["name"]: r for r in oa["results"]}
    rb = {r["name"]: r for r in ob["results"]}
    counts = {"agree": 0, "disagree": 0, "one_failed": 0, "both_failed": 0, "bitwise": 0}
    worst = 0.0
    bad = []
    for name in ra:
        x, y = ra[name], rb.get(name)
        if y is None:
            counts["one_failed"] += 1
            bad.append(name)
            continue
        if not x["ok"] and not y["ok"]:
            counts["both_failed"] += 1
            continue
        if x["ok"] != y["ok"]:
            counts["one_failed"] += 1
            bad.append(name)
            continue
        ok, of = pair_bound(arr(x["values"]), arr(y["values"]))
        worst = max(worst, of)
        counts["agree" if ok else "disagree"] += 1
        counts["bitwise"] += int(same_bits(x["values"], y["values"]))
        if not ok:
            bad.append(name)
    return {"counts": counts, "worst_of_bound": worst, "disagreeing": bad[:20]}


def part_builds(a) -> int:
    work, bin_dir = Path(a.work), Path(a.bin_dir)
    rec = {"part": "builds", "command": "python -I gates/g5_robustness.py builds --work <work> --bin-dir <bin>",
           "bin": bin_info(bin_dir),
           "tolerance": {"g1": "max_t |core - ref| <= 1e-6 max_t |ref| + 1e-10 (ACCEPTANCE.md G1)",
                         "pair": "max_t |a - b| <= 1e-6 min(max_t |a|, max_t |b|) + 1e-10 per case and selection"},
           "builds": {}}
    passes = {}
    for build in BUILDS:
        bw = work / "g1" / build
        summ = json.loads((bw / "summary.json").read_text())
        parts = {}
        for name in G1_PARTS:
            f = bw / f"{name}.json"
            if not f.exists():
                parts[name] = {"status": "not run", "why": "no result file", "exit": summ["parts"][name]["exit"]}
                continue
            r = json.loads(f.read_text())
            info = {"status": r.get("status", "not run"), "exit": summ["parts"][name]["exit"],
                    "seconds": round(summ["parts"][name]["seconds"]),
                    "command": summ["parts"][name]["command"].replace(str(work), "<work>"),
                    "core": r.get("core") or next((x.get("core") for x in r.get("results", []) if x.get("core")), None),
                    "core_binary_sha256": (r.get("core_binary_sha256") or "")[:16]}
            if name == "conformance":
                info["families"] = r.get("families")
                info["cases"] = len(r.get("cases", []))
                info["failed_cases"] = sum(1 for c in r.get("cases", []) if not c.get("ok"))
            else:
                info["mechanisms"] = {x["mechanism"]: {"outcome": x["outcome"], "counts": x.get("counts"),
                                                       "worst_of_bound": max((c.get("worst_of_bound") or 0.0
                                                                              for c in x.get("cases", [])),
                                                                             default=None)}
                                      for x in r.get("results", [])}
            parts[name] = info
        ok = all(p["status"] == "pass" for p in parts.values())
        passes[build] = ok
        rec["builds"][f"{build}_native"] = {"env": BUILDS[build], "g1": parts,
                                            "status": "pass" if ok else "fail" if all(
                                                p["status"] in ("pass", "fail") for p in parts.values()) else "not run"}
    for w in ("f64x2_wasm", "scalar_wasm"):
        rec["builds"][w] = {"status": "not run", "why": "no wasm host of the core's jobs exists yet (no wasm32 "
                                                        "runner of pktcore-run's jobs); not built for this gate"}

    # agreement of the two native builds on every G1 case: the f64x4 run's jobs, rerun with both builds
    import tempfile
    agreement = {}
    with tempfile.TemporaryDirectory(prefix="g5_conf_") as tmp:
        sets = {"conformance": conformance_jobs(Path(tmp))}
        same_inputs = {}
        for part in ("random_default", "random_steady"):
            sets[part] = g1_cases(work, "f64x4", part)
            # the scalar build's G1 run exported the same jobs (same draws, same models)
            other = dict(g1_cases(work, "scalar", part))
            same_inputs[part] = f"{sum(1 for k, j in sets[part] if k in other and job_sha(j) == job_sha(other[k]))}" \
                                f" of {len(sets[part])}"
        aw = work / "builds_jobs"

        def one(item):
            part, label, job = item
            outs = {}
            for build in BUILDS:
                o = run_job(bin_dir, build, job, aw / build / part / f"{label.replace('/', '__')}.job.json")
                if "harness_error" in o:
                    return part, label, {"harness_error": o["harness_error"][:500]}
                err = check_build(o, build)
                if err:
                    return part, label, {"harness_error": err}
                outs[build] = o
            return part, label, compare_runs(outs["f64x4"], outs["scalar"])

        items = [(part, label, job) for part, jobs in sets.items() for label, job in jobs]
        with cf.ThreadPoolExecutor(MAX_WORKERS) as ex:
            for part, label, r in ex.map(one, items):
                agreement.setdefault(part, {})[label] = r
                print(f"builds {part} {label}: {r.get('counts', r.get('harness_error'))}", flush=True)
    summary = {}
    for part, per in agreement.items():
        tot = {"agree": 0, "disagree": 0, "one_failed": 0, "both_failed": 0, "bitwise": 0, "harness_error": 0}
        worst = 0.0
        for r in per.values():
            if "harness_error" in r:
                tot["harness_error"] += 1
                continue
            for k, v in r["counts"].items():
                tot[k] += v
            worst = max(worst, r["worst_of_bound"])
        summary[part] = {"jobs": len(per), "counts": tot, "worst_of_bound": worst}
    # conformance cases are named by family / scenario (the golden models of PhosKinTime's suite, invented networks)
    agree_ok = all(s["counts"]["disagree"] == 0 and s["counts"]["one_failed"] == 0 and s["counts"]["both_failed"] == 0
                   and s["counts"]["harness_error"] == 0 for s in summary.values())
    rec["g1_jobs_identical_between_builds"] = same_inputs
    rec["agreement_f64x4_vs_scalar"] = {
        "status": "pass" if agree_ok else "fail",
        "rule": "pass per case: both builds ok and every selection within the pair bound; a case failed in one build "
                "is a disagreement; a case failed in both is not compared and is not a pass",
        "summary": summary,
        "per_job": {part: {k: v for k, v in per.items()} for part, per in agreement.items()},
    }
    rec["each_passes_g1"] = {b: ("pass" if passes[b] else "fail") for b in BUILDS}
    rec["status"] = "fail" if (not all(passes.values()) or not agree_ok) else "not run"  # wasm builds not run
    rec["status_note"] = ("not run while the wasm builds are not run; fail when a native build fails G1 or the "
                          "native builds disagree")
    write(work, "builds", rec)
    return 0


# ---------------------------------------------------------------- batch composition

COMPOSITIONS = [("w4_g1_order", 4, "identity"), ("w4_reversed", 4, "reversed"), ("w2_shuffled", 2, "shuffled"),
                ("w8_shuffled", 8, "shuffled"), ("w16_shuffled", 16, "shuffled"), ("w32_shuffled", 32, "shuffled")]


def job_sha(job: dict) -> str:
    """The inputs of a G1 job: its cases and its model's content (not the model's path)."""
    model = json.loads(Path(job["model"]).read_text())
    return hashlib.sha256(json.dumps({"cases": job["cases"], "model": model}, sort_keys=True).encode()).hexdigest()[:16]


def part_batch(a) -> int:
    work, bin_dir = Path(a.work), Path(a.bin_dir)
    src = Path(a.g1_work) if a.g1_work else work / "g1" / "f64x4" / "random_default"
    mechs = sorted(p.name for p in src.iterdir() if (p / "job.json").exists())
    if a.only:
        mechs = [m for m in mechs if m in a.only]
    bw = work / "batch_jobs"
    builds = a.builds.split(",")

    def one(item):
        build, mech = item
        job = json.loads((src / mech / "job.json").read_text())
        cases = job["cases"]
        n = len(cases)
        t0 = time.time()
        alone = run_job(bin_dir, build, {**job, "lanes": 1}, bw / build / mech / "alone.job.json")
        if "harness_error" in alone or check_build(alone, build):
            return build, mech, {"harness_error": alone.get("harness_error") or check_build(alone, build)}
        ref = {r["name"]: r for r in alone["results"]}
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(n).tolist()
        out = {"sets": n, "alone_failed": sum(1 for r in ref.values() if not r["ok"]), "job_sha256": job_sha(job),
               "compositions": {}}
        for cname, lanes, order in COMPOSITIONS:
            idx = list(range(n)) if order == "identity" else list(range(n))[::-1] if order == "reversed" else perm
            o = run_job(bin_dir, build, {**job, "lanes": lanes, "cases": [cases[i] for i in idx]},
                        bw / build / mech / f"{cname}.job.json")
            if "harness_error" in o or check_build(o, build):
                out["compositions"][cname] = {"harness_error": o.get("harness_error") or check_build(o, build)}
                continue
            counts = {"within": 0, "outside": 0, "one_failed": 0, "both_failed": 0, "bitwise": 0}
            worst, bad = 0.0, []
            for r in o["results"]:
                al = ref[r["name"]]
                if not r["ok"] and not al["ok"]:
                    counts["both_failed"] += 1
                    continue
                if r["ok"] != al["ok"]:
                    counts["one_failed"] += 1
                    bad.append(r["name"])
                    continue
                ok, of = traj_bound(arr(r["values"]), arr(al["values"]))
                worst = max(worst, of)
                counts["within" if ok else "outside"] += 1
                counts["bitwise"] += int(same_bits(r["values"], al["values"]))
                if not ok:
                    bad.append(r["name"])
            out["compositions"][cname] = {"lanes": lanes, "order": order, "isa": o.get("isa"), "counts": counts,
                                          "worst_of_bound": worst, "outside_or_failed": bad[:20]}
        out["seconds"] = time.time() - t0
        return build, mech, out

    rec = {"part": "batch", "command": "python -I gates/g5_robustness.py batch --work <work> --bin-dir <bin>"
                                       + (" --g1-work <g1 work>" if a.g1_work else "")
                                       + (f" --only {' '.join(a.only)}" if a.only else ""),
           "g1_work": "the jobs of an earlier G1 random run (default start) of the same export" if a.g1_work
                      else "the jobs of this binary's G1 run (<work>/g1/f64x4/random_default)",
           "bin": bin_info(bin_dir), "cases": "G1 random theta, default start: the jobs of gates/g1_random.py "
                                             "(25 mechanisms x 101 sets, one model per mechanism)",
           "reference": "each set alone (lanes 1)", "seed_shuffle": SEED,
           "compositions": [{"name": c, "lanes": w, "order": o} for c, w, o in COMPOSITIONS],
           "tolerance": "max_t |batched - alone| <= 1e-6 max_t |alone| + 1e-10 per set and selection (G1's rule, the "
                        "set alone as the reference); a set ok in one run only fails; failed in both: not compared, "
                        "not a pass",
           "results": {}}
    items = [(b, m) for b in builds for m in mechs]
    with cf.ThreadPoolExecutor(MAX_WORKERS) as ex:
        for build, mech, r in ex.map(one, items):
            rec["results"].setdefault(build, {})[mech] = r
            print(f"batch {build} {mech}: " + (r.get("harness_error") or " ".join(
                f"{c}:{v.get('counts', v)}" for c, v in r["compositions"].items())), flush=True)
    bad = 0
    for build, per in rec["results"].items():
        for mech, r in per.items():
            if "harness_error" in r:
                bad += 1
                continue
            for c in r["compositions"].values():
                if "harness_error" in c or c["counts"]["outside"] or c["counts"]["one_failed"] or c["counts"]["both_failed"]:
                    bad += 1
    rec["summary"] = {b: {"mechanisms": len(per), "sets_compared": sum(
        c["counts"]["within"] + c["counts"]["outside"] for r in per.values() if "compositions" in r
        for c in r["compositions"].values() if "counts" in c),
        "outside": sum(c["counts"]["outside"] for r in per.values() if "compositions" in r
                       for c in r["compositions"].values() if "counts" in c),
        "failed": sum(c["counts"]["one_failed"] + c["counts"]["both_failed"] for r in per.values()
                      if "compositions" in r for c in r["compositions"].values() if "counts" in c),
        "bitwise_equal_to_alone": sum(c["counts"]["bitwise"] for r in per.values() if "compositions" in r
                                      for c in r["compositions"].values() if "counts" in c),
        "worst_of_bound": max((c["worst_of_bound"] for r in per.values() if "compositions" in r
                               for c in r["compositions"].values() if "counts" in c), default=None)}
        for b, per in rec["results"].items()}
    complete = len(mechs) == 25 and set(builds) == set(BUILDS)
    rec["status"] = "fail" if bad else ("pass" if complete else "not run")
    if not complete and not bad:
        rec["status_note"] = "a subset (--only / --builds): no verdict on the whole"
    write(work, "batch", rec)
    return 0


def part_batch_diag(a) -> int:
    """Diagnosis of the batch part (not a verdict): every set outside the bound or failed, against G1's reference
    (libroadrunner at rtol = atol = 1e-12 on the draw's SBML, gates/g1_random.py), alone and in each composition
    (the batch part's saved jobs, rerun: the runs are deterministic)."""
    work, bin_dir = Path(a.work), Path(a.bin_dir)
    sys.path.insert(0, str(ROOT / "gates"))
    import g1_random
    batch = json.loads((work / "batch.json").read_text())
    rec = {"part": "batch_diag", "command": "python -I gates/g5_robustness.py batch_diag --work <work> --bin-dir <bin>",
           "rule": "of_bound = max over selections of max_t |core - ref| / (1e-6 max_t |ref| + 1e-10), ref = G1's "
                   "reference; > 1 fails G1", "sets": {}}
    for build, per in batch["results"].items():
        for mech, r in per.items():
            names = sorted({n for c in r.get("compositions", {}).values() for n in c.get("outside_or_failed", [])})
            if not names:
                continue
            jobs = {c: json.loads((work / "batch_jobs" / build / mech / f"{c}.job.json").read_text())
                    for c in ["alone", *r["compositions"]]}
            outs = {c: {x["name"]: x for x in run_job(bin_dir, build, j, work / "batch_diag" / build / mech / f"{c}.json")["results"]}
                    for c, j in jobs.items()}
            draws = Path(jobs["alone"]["model"]).parents[1]
            for n in names:
                case = next(c for c in jobs["alone"]["cases"] if c["name"] == n)
                ref = g1_random.reference(draws / n / "model.xml", case["times"], case["selections"])
                rec["sets"].setdefault(build, {})[f"{mech}/{n}"] = {
                    c: (round(traj_bound(arr(o[n]["values"]), ref)[1], 3) if o[n]["ok"] else "failed") for c, o in outs.items()}
                print(f"batch_diag {build} {mech}/{n}: {rec['sets'][build][f'{mech}/{n}']}", flush=True)
    rec["status"] = "diagnostic"
    write(work, "batch_diag", rec)
    return 0


# ---------------------------------------------------------------- failed lane

def lane_models() -> dict:
    """Invented models: (model, good constants per set, failing constants, times, selections)."""
    base = {"format": "phoskintime-core-model/1", "source": {"sbml_sha256": "0"}, "discrete": [],
            "assignments": [], "initial_assignments": [], "rate_rules": [], "events": [], "observables": [],
            "breakpoints": []}
    blowup = {**base, "id": "g5_blowup",
              "constants": [{"id": "k", "value": 0.05}, {"id": "c", "value": 0.5}],
              "states": [{"id": "X", "initial": 1.0}, {"id": "Y", "initial": 1.0}],
              # X' = k X^2 (X = 1 / (1 - k t): finite on [0, 10] for k < 0.1, blows up at t = 1 / k), Y' = -c Y + X
              "reactions": [{"id": "r1", "rate": ["*", "k", ["*", "X", "X"]], "stoichiometry": [["X", 1]]},
                            {"id": "r2", "rate": ["*", "c", "Y"], "stoichiometry": [["Y", -1]]},
                            {"id": "r3", "rate": "X", "stoichiometry": [["Y", 1]]}]}
    nanrate = {**base, "id": "g5_nan_rate",
               "constants": [{"id": "k", "value": 0.5}, {"id": "c", "value": 0.5}],
               "states": [{"id": "X", "initial": 1.0}, {"id": "Y", "initial": 0.0}],
               # X' = -sqrt(k) X (NaN for k < 0), Y' = c X - Y
               "reactions": [{"id": "r1", "rate": ["*", ["sqrt", "k"], "X"], "stoichiometry": [["X", -1]]},
                             {"id": "r2", "rate": ["*", "c", "X"], "stoichiometry": [["Y", 1]]},
                             {"id": "r3", "rate": "Y", "stoichiometry": [["Y", -1]]}]}
    times = [0.5 * i for i in range(21)]
    good_b = [{"k": 0.002 + 0.003 * i, "c": 0.1 + 0.05 * i} for i in range(31)]
    good_n = [{"k": 0.05 + 0.04 * i, "c": 0.2 + 0.03 * i} for i in range(31)]
    return {"blowup": (blowup, good_b, [{"k": 1.0, "c": 0.3}, {"k": 2.0, "c": 0.4}], times, ["X", "Y"]),
            "nan_rate": (nanrate, good_n, [{"k": -1.0, "c": 0.3}, {"k": -2.0, "c": 0.4}], times, ["X", "Y"])}


def part_failed_lane(a) -> int:
    work, bin_dir = Path(a.work), Path(a.bin_dir)
    lw = work / "failed_lane"
    lw.mkdir(parents=True, exist_ok=True)
    rec = {"part": "failed_lane", "command": "python -I gates/g5_robustness.py failed_lane --work <work> --bin-dir <bin>",
           "bin": bin_info(bin_dir),
           "comparison": "each other set's values (every selection, every output time) bit for bit those of the same "
                         "job without the failing set(s) (pktcore-run fills a free lane with the batch's first set); "
                         "the failing set reported (ok false, an error) with no values; diagnostic: the batch whose "
                         "failing lane holds a copy of the first good set at the same position",
           "results": {}}
    failures = 0
    for mname, (model, goods, fails, times, sels) in lane_models().items():
        mp = lw / f"{mname}.core.json"
        mp.write_text(json.dumps(model))
        case = lambda name, cs: {"name": name, "constants": cs, "times": times, "selections": sels}  # noqa: E731
        layouts = []
        for w in (2, 4, 8, 16, 32):
            for f in range(w):
                layouts.append((w, (f,)))
            if w >= 4:
                layouts.append((w, (0, w - 1)))
        for build in BUILDS:
            stats = {"batches": 0, "pass": 0, "fail": 0, "failing_reported": 0, "steps_equal": 0,
                     "diagnostic_copy_bitwise": 0, "failures": []}
            for w, fpos in layouts:
                n_good = w - len(fpos)
                names, cs = [], []
                g = iter(range(n_good))
                fi = iter(range(len(fpos)))
                for q in range(w):
                    if q in fpos:
                        k = next(fi)
                        names.append(f"fail{k}")
                        cs.append(fails[k])
                    else:
                        k = next(g)
                        names.append(f"good{k}")
                        cs.append(goods[k])
                tag = f"{mname}_{build}_w{w}_f{'-'.join(map(str, fpos))}"
                full = run_job(bin_dir, build, {"model": str(mp), "lanes": w,
                                                "cases": [case(nm, c) for nm, c in zip(names, cs)]},
                               lw / "jobs" / f"{tag}.full.json")
                keep = [(nm, c) for nm, c in zip(names, cs) if nm.startswith("good")]
                without = run_job(bin_dir, build, {"model": str(mp), "lanes": w,
                                                   "cases": [case(nm, c) for nm, c in keep]},
                                  lw / "jobs" / f"{tag}.without.json")
                first_good = keep[0][1]
                copy = run_job(bin_dir, build, {"model": str(mp), "lanes": w, "cases": [
                    case(nm, first_good if nm.startswith("fail") else c) for nm, c in zip(names, cs)]},
                               lw / "jobs" / f"{tag}.copy.json")
                stats["batches"] += 1
                errs = [o.get("harness_error") or check_build(o, build) for o in (full, without, copy)]
                if any(errs):
                    stats["fail"] += 1
                    stats["failures"].append({"layout": [w, list(fpos)], "harness_error": str(errs)[:300]})
                    continue
                rf = {r["name"]: r for r in full["results"]}
                rw = {r["name"]: r for r in without["results"]}
                rc = {r["name"]: r for r in copy["results"]}
                reported = all(not rf[nm]["ok"] and rf[nm]["error"] and rf[nm]["values"] is None
                               for nm in names if nm.startswith("fail"))
                ok = reported and all(rf[nm]["ok"] and rw[nm]["ok"] and same_bits(rf[nm]["values"], rw[nm]["values"])
                                      for nm, _ in keep)
                stats["failing_reported"] += int(reported)
                # what is reported for a failing set (the first one seen)
                stats.setdefault("example_error", next((rf[nm]["error"] for nm in names if nm.startswith("fail")), None))
                stats["diagnostic_copy_bitwise"] += int(all(
                    rc[nm]["ok"] and same_bits(rf[nm]["values"], rc[nm]["values"]) for nm, _ in keep))
                stats["steps_equal"] += int(rf[keep[0][0]].get("steps") == rw[keep[0][0]].get("steps"))
                if ok:
                    stats["pass"] += 1
                else:
                    stats["fail"] += 1
                    diff = [nm for nm, _ in keep if not (rf[nm]["ok"] and rw[nm]["ok"]
                                                         and same_bits(rf[nm]["values"], rw[nm]["values"]))]
                    stats["failures"].append({"layout": [w, list(fpos)], "failing_reported": reported,
                                              "sets_not_bitwise": diff[:10],
                                              "failing_errors": [rf[nm]["error"] for nm in names
                                                                 if nm.startswith("fail")][:2]})
            rec["results"].setdefault(mname, {})[build] = stats
            failures += stats["fail"]
            print(f"failed_lane {mname} {build}: {stats['pass']}/{stats['batches']} pass, reported "
                  f"{stats['failing_reported']}, copy-diagnostic {stats['diagnostic_copy_bitwise']}", flush=True)
    rec["layouts"] = "widths 2, 4, 8, 16, 32; one failing set at every lane position; two failing sets (first and " \
                     "last lane) for widths 4..32"
    rec["status"] = "pass" if failures == 0 else "fail"
    write(work, "failed_lane", rec)
    return 0


# ---------------------------------------------------------------- threads and seed

def canon_digest(doc, drop=("seconds", "wall_seconds", "threads", "secs")) -> str:
    def strip(v):
        if isinstance(v, dict):
            return {k: strip(x) for k, x in v.items() if k not in drop}
        if isinstance(v, list):
            return [strip(x) for x in v]
        return v
    return hashlib.sha256(json.dumps(strip(doc), sort_keys=True, allow_nan=True).encode()).hexdigest()


def run_cli(bin_dir: Path, build: str, args: list[str], out: Path | None = None, timeout=None) -> dict:
    t0 = time.time()
    r = subprocess.run([str(bin_dir / "pktcore"), *args], capture_output=True, text=True, env=env_of(build),
                       timeout=timeout)
    rec = {"exit": r.returncode, "stdout": r.stdout, "stderr": r.stderr[-3000:], "seconds": time.time() - t0}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(r.stdout)
    return rec


def seeded_bin(a) -> Path:
    return Path(a.bin_dir) / "g5_seeded"


def run_seeded(a, build: str, problem: Path, x: Path, threads: int, seed: int, out: Path, parts: str) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([str(seeded_bin(a)), str(problem), "--x", str(x), "--threads", str(threads), "--seed",
                        str(seed), "--out", str(out), "--parts", parts], capture_output=True, text=True,
                       env=env_of(build))
    if r.returncode != 0:
        return {"exit": r.returncode, "stderr": r.stderr[-2000:]}
    doc = json.loads(out.read_text())
    return {"exit": 0, "doc": doc, "seconds": time.time() - t0}


def part_threads(a) -> int:
    work, bin_dir = Path(a.work), Path(a.bin_dir)
    tw = work / "threads"
    problems = {name: (Path(a.problems) / f"{name}.problem.json", Path(runs)) for name, runs in
                (("tgfb_net_small_k1s10", a.runs_k1s10), ("tgfb_net_small_k1", a.runs_k1)) if runs}
    rec = {"part": "threads", "command": "python -I gates/g5_robustness.py threads --work <work> --bin-dir <bin> "
                                         "--problems <problems> --runs-k1s10 <runs> --runs-k1 <runs>",
           "bin": {**bin_info(bin_dir), "g5_seeded": sha256_file(seeded_bin(a))[:16]},
           "compared": "sha256 of the canonical output (keys sorted) without 'seconds', 'wall_seconds', 'threads'",
           "fit": {}, "seeded": {},
           "history": "first run (2026-12-25): the bands part drew inside the bounds and every run refused with "
                      "'0 of 4200 draws were inside the bounds' (k1s10's fit has parameters at their bounds), the same "
                      "at every thread count and seed; g5_seeded draws without bounds since"}
    bad = 0
    best_x = None
    cross = {}
    for build in BUILDS:
        for name, (prob, runs) in problems.items():
            digests, info = {}, {}
            for t in [*THREADS, 8]:
                tag = f"t{t}" if f"t{t}" not in digests else f"t{t}_again"
                r = run_cli(bin_dir, build, ["fit", str(prob), "--sbmlsim-runs", str(runs), "--threads", str(t)],
                            tw / build / f"{name}.fit.{tag}.json")
                if r["exit"] != 0:
                    digests[tag] = None
                    info[tag] = {"exit": r["exit"], "stderr": r["stderr"][-300:]}
                    continue
                doc = json.loads(r["stdout"])
                if doc.get("portable") != EXPECT[build]["portable"]:
                    digests[tag] = None
                    info[tag] = {"error": f"portable={doc.get('portable')}"}
                    continue
                digests[tag] = canon_digest(doc)
                # across builds (informative): the same without the build's own flag
                cross.setdefault(name, {})[build] = canon_digest(doc, ("seconds", "wall_seconds", "threads", "portable"))
                info[tag] = {"wall_seconds": round(doc["wall_seconds"], 1), "threads": doc["threads"],
                             "starts": len(doc["starts"]), "converged": sum(s["converged"] for s in doc["starts"]),
                             "failed_simulations": sum(s["failed_simulations"] for s in doc["starts"])}
                if build == "f64x4" and name == "tgfb_net_small_k1s10" and t == 8 and best_x is None:
                    ok = [s for s in doc["starts"] if s["converged"] and s["cost"] is not None]
                    best_x = min(ok, key=lambda s: s["cost"])["x"]
                print(f"threads fit {build} {name} {tag}: {digests[tag][:12] if digests[tag] else info[tag]} "
                      f"({r['seconds']:.0f} s)", flush=True)
            same = len({d for d in digests.values()}) == 1 and None not in digests.values()
            bad += not same
            rec["fit"].setdefault(build, {})[name] = {"identical": same, "digest": next(iter(digests.values()))[:16]
                                                      if same else {k: (v or "")[:16] for k, v in digests.items()},
                                                      "runs": info}
    for name in problems:
        # informative, not gated (G5 asks the builds to agree within G1's tolerance on G1's cases)
        rec["fit"].setdefault("cross_build_identical_but_the_portable_flag", {})[name] = (
            len(cross.get(name, {})) == len(BUILDS) and len(set(cross[name].values())) == 1)

    # seeded and threaded library functions at the best k1s10 fit (f64x4, 8 threads)
    if best_x is not None:
        xp = tw / "x_best_k1s10.json"
        xp.write_text(json.dumps(best_x))
        prob = problems["tgfb_net_small_k1s10"][0]
        for build in BUILDS:
            runs = {}
            for t, s in [(1, 1), (2, 1), (4, 1), (8, 1), (8, 1), (8, 2)]:
                tag = f"t{t}_s{s}" if f"t{t}_s{s}" not in runs else f"t{t}_s{s}_again"
                runs[tag] = run_seeded(a, build, prob, xp, t, s, tw / build / f"seeded.{tag}.json",
                                       "profile,sobol,morris,bands")
                r = runs[tag]
                print(f"threads seeded {build} {tag}: exit {r['exit']} ({r.get('seconds', 0):.0f} s)", flush=True)
            parts = ["profile", "sobol", "morris", "bands"]
            res = {}
            for part in parts:
                dg = {tag: (canon_digest(r["doc"]["parts"][part]) if r["exit"] == 0 and part in r["doc"]["parts"]
                            else None) for tag, r in runs.items()}
                same_seed = [dg[k] for k in ("t1_s1", "t2_s1", "t4_s1", "t8_s1", "t8_s1_again")]
                ident = None not in same_seed and len(set(same_seed)) == 1
                differs = dg["t8_s2"] is not None and dg["t8_s2"] != dg["t8_s1"]
                errs = {k: r["doc"]["parts"][part].get("error") for k, r in runs.items()
                        if r["exit"] == 0 and isinstance(r["doc"]["parts"].get(part), dict)
                        and r["doc"]["parts"][part].get("error")}
                d1 = runs["t1_s1"].get("doc", {}).get("parts", {}).get(part, {})
                scan = d1.get("scan") if isinstance(d1, dict) else None
                res[part] = {"same_seed_identical_over_threads_and_repeat": ident, "other_seed_differs": differs,
                             "scan_samples_failed": (f"{scan['n_failed']} of {len(scan['failed'])}" if scan else None),
                             "digest_seed1": (dg["t1_s1"] or "")[:16], "digest_seed2": (dg["t8_s2"] or "")[:16],
                             "errors": errs or None,
                             "seconds": {k: round(r["doc"]["seconds"].get(part, 0), 1) for k, r in runs.items()
                                         if r["exit"] == 0}}
                # a different seed must change every seeded draw (designs, resamples, Laplace draws); a profile's
                # points need not change (its best refit can come from the unjittered restart 0): not gated
                bad += not ident
                if part != "profile":
                    bad += not differs
            rec["seeded"][build] = res
    else:
        rec["seeded"] = {"status": "not run", "why": "no converged k1s10 fit to take x from"}
        bad += 1
    rec["status"] = "pass" if bad == 0 and len(problems) == 2 else "fail" if bad else "not run"
    write(work, "threads", rec)
    return 0


# ---------------------------------------------------------------- failed solve

def failing_problem() -> dict:
    """X' = k X^2, X(0) = 1: X = 1 / (1 - k t), a solve past t = 1 / k fails; data at t = 1..4 from k = 0.2 (a fit
    from below steps towards the failing region k > 0.25); k estimated on the ln scale in [1e-3, 10]."""
    model = {"format": "phoskintime-core-model/1", "id": "g5_fail", "source": {"sbml_sha256": "0"},
             "constants": [{"id": "k", "value": 0.2}], "discrete": [], "states": [{"id": "X", "initial": 1.0}],
             "assignments": [], "initial_assignments": [],
             "reactions": [{"id": "r", "rate": ["*", "k", ["*", "X", "X"]], "stoichiometry": [["X", 1]]}],
             "rate_rules": [], "events": [],
             "observables": [{"id": "o", "math": "X", "transformation": "lin", "noise": 0.05, "distribution": "normal"}],
             "breakpoints": []}
    meas = [{"observable": "o", "time": float(t), "value": 1.0 / (1.0 - 0.2 * t) * (1.0 + 0.01 * ((-1) ** t))}
            for t in (1, 2, 3, 4)]
    return {"format": "phoskintime-core-problem/1", "source": {}, "model": model, "measurements": meas, "t0": 0.0,
            "parameters": [{"id": "k", "scale": "log", "lower": 1e-3, "upper": 10.0, "nominal": 0.2, "estimate": True,
                            "prior": None, "init_prior": None}]}


def part_failed_solve(a) -> int:
    import math
    work, bin_dir = Path(a.work), Path(a.bin_dir)
    fw = work / "failed_solve"
    fw.mkdir(parents=True, exist_ok=True)
    prob = fw / "g5_fail.problem.json"
    prob.write_text(json.dumps(failing_problem()))
    runs = fw / "runs"
    runs.mkdir(exist_ok=True)
    starts = {0: math.log(5.0), 1: math.log(0.01), 2: math.log(0.05), 3: math.log(0.24)}
    for k, x0 in starts.items():
        (runs / f"G5_run_{k}.json").write_text(json.dumps({"parameters": [{"pid": "k"}], "fits": [{"x0": [x0], "x": [x0]}]}))
    x_fail, x_ok = json.dumps([math.log(5.0)]), json.dumps([math.log(0.2)])
    rec = {"part": "failed_solve", "command": "python -I gates/g5_robustness.py failed_solve --work <work> --bin-dir <bin>",
           "bin": bin_info(bin_dir), "problem": "invented: X' = k X^2 (fails past t = 1/k), data t = 1..4, k in [1e-3, 10]",
           "checks": {}}
    checks = rec["checks"]

    def has_number(text: str, key: str) -> bool:
        try:
            doc = json.loads(text.strip().splitlines()[0]) if text.strip() else {}
        except json.JSONDecodeError:
            return False
        return isinstance(doc.get(key), (int, float))

    for build in BUILDS:
        c = {}
        # eval: at a failing x an error exit naming the failure and no cost; at a good x a cost (control)
        r = run_cli(bin_dir, build, ["eval", str(prob), "--x", x_fail])
        c["eval_failing_x"] = {"exit": r["exit"], "error_named": "SolveFailed" in r["stderr"] or "solve failed" in r["stderr"],
                               "cost_printed": has_number(r["stdout"], "cost")}
        c["eval_failing_x"]["ok"] = r["exit"] != 0 and c["eval_failing_x"]["error_named"] and not c["eval_failing_x"]["cost_printed"]
        r = run_cli(bin_dir, build, ["eval", str(prob), "--x", x_ok])
        c["eval_good_x_control"] = {"exit": r["exit"], "cost_printed": has_number(r["stdout"], "cost")}
        c["eval_good_x_control"]["ok"] = r["exit"] == 0 and c["eval_good_x_control"]["cost_printed"]
        # jaccheck at a failing x: error exit, no verdict
        r = run_cli(bin_dir, build, ["jaccheck", str(prob), "--x", x_fail])
        c["jaccheck_failing_x"] = {"exit": r["exit"], "error_named": "SolveFailed" in r["stderr"] or "solve failed" in r["stderr"],
                                   "verdict_printed": '"pass"' in r["stdout"]}
        c["jaccheck_failing_x"]["ok"] = r["exit"] != 0 and c["jaccheck_failing_x"]["error_named"] and not c["jaccheck_failing_x"]["verdict_printed"]
        # timing at a failing x: the error reported, cost null, the Jacobians' errors reported
        r = run_cli(bin_dir, build, ["timing", str(prob), "--x", x_fail, "--methods", "kencarp5", "--widths", "1,4",
                                     "--reps", "1"])
        try:
            row = json.loads(r["stdout"])["rows"][0]
            c["timing_failing_x"] = {"exit": r["exit"], "cost": row["eval"]["cost"],
                                     "eval_error_reported": bool(row["eval"]["stats"].get("error")),
                                     "jacobian_errors_reported": all(v["error"] for v in row["jacobian"].values())}
            c["timing_failing_x"]["ok"] = (row["eval"]["cost"] is None and c["timing_failing_x"]["eval_error_reported"]
                                           and c["timing_failing_x"]["jacobian_errors_reported"])
        except (json.JSONDecodeError, KeyError, IndexError) as exc:
            c["timing_failing_x"] = {"exit": r["exit"], "ok": False, "error": f"{type(exc).__name__}: {exc}",
                                     "stderr": r["stderr"][-300:]}
        # fit, every optimizer: the failing start reported and never scored; the others' optimum a successful point
        for opt in ("ptrf", "trf", "blm", "lbfgsb", "tnc"):
            r = run_cli(bin_dir, build, ["fit", str(prob), "--sbmlsim-runs", str(runs), "--threads", "2",
                                         "--optimizer", opt], fw / build / f"fit_{opt}.json")
            entry = {"exit": r["exit"]}
            try:
                doc = json.loads(r["stdout"])
            except json.JSONDecodeError:
                entry.update(ok=False, stderr=r["stderr"][-300:])
                c[f"fit_{opt}"] = entry
                continue
            st = {s["start"]: s for s in doc["starts"]}
            s0 = st[0]
            in_optima = {k for o in doc["optima"] for k in o["starts"]}
            entry["failing_start"] = {"status": s0["status"], "converged": s0["converged"], "cost": s0["cost"],
                                      "failed_simulations": s0["failed_simulations"],
                                      "in_unconverged": 0 in doc["unconverged_starts"], "in_optima": 0 in in_optima}
            fs_ok = (s0["status"] == "failed" and not s0["converged"] and s0["cost"] is None
                     and s0["failed_simulations"] >= 1 and 0 in doc["unconverged_starts"] and 0 not in in_optima)
            # every optimum: a finite cost, the cost of its representative, equal to a successful eval at its x
            opt_ok, evals = True, []
            for o in doc["optima"]:
                rep = st[o["representative"]]
                e = run_cli(bin_dir, build, ["eval", str(prob), "--x", json.dumps(rep["x"])])
                try:
                    ecost = json.loads(e["stdout"].splitlines()[0])["cost"]
                except (json.JSONDecodeError, IndexError, KeyError):
                    ecost = None
                same = (isinstance(o["cost"], (int, float)) and math.isfinite(o["cost"]) and e["exit"] == 0
                        and ecost is not None and bits(ecost) == bits(o["cost"]) and bits(rep["cost"]) == bits(o["cost"]))
                evals.append(same)
                opt_ok &= same
            # every start with a cost: it is finite; any start without one is not in an optimum
            nan_scored = [k for k, s in st.items() if s["cost"] is None and k in in_optima]
            entry["optima"] = len(doc["optima"])
            entry["optima_cost_is_a_successful_eval"] = evals
            entry["starts_without_cost_in_an_optimum"] = nan_scored
            entry["failed_simulations_per_start"] = {k: s["failed_simulations"] for k, s in sorted(st.items())}
            entry["status_per_start"] = {k: s["status"] for k, s in sorted(st.items())}
            # with no optimum (the optimizer reports every start failed) the optimum part is not exercised
            entry["optima_exercised"] = len(doc["optima"]) >= 1
            entry["failing_start_reported_not_scored"] = fs_ok
            entry["ok"] = r["exit"] == 0 and fs_ok and opt_ok and not nan_scored
            c[f"fit_{opt}"] = entry
        # library functions that score (profiles' refits, GSA scans and indices, Laplace draws and band) on the same
        # problem from its best fit: failed simulations reported per point / sample, never a number
        fitp = json.loads((fw / build / "fit_ptrf.json").read_text() or "{}")
        best = min((s for s in fitp.get("starts", []) if s["converged"] and s["cost"] is not None),
                   key=lambda s: s["cost"], default=None)
        if best is not None:
            xp = fw / build / "x_best.json"
            xp.write_text(json.dumps(best["x"]))
            sr = run_seeded(a, build, prob, xp, 2, 1, fw / build / "seeded.json", "profile,sobol,morris,bands")
            if sr["exit"] == 0:
                c["library"] = library_failed(sr["doc"])
            else:
                c["library"] = {"ok": False, "exit": sr["exit"], "stderr": sr["stderr"][-300:]}
        else:
            c["library"] = {"ok": False, "why": "no converged ptrf start"}
        checks[build] = c
        print(f"failed_solve {build}: " + ", ".join(f"{k} {'ok' if v.get('ok') else 'FAIL'}" for k, v in c.items()),
              flush=True)
    rec["status"] = "pass" if all(v.get("ok") for c in checks.values() for v in c.values()) else "fail"
    write(work, "failed_solve", rec)
    return 0


def hexf(h: str) -> float:
    return struct.unpack("<d", bytes.fromhex(h)[::-1])[0]


def library_failed(doc: dict) -> dict:
    """In g5_seeded's output: every failed scan sample's pooled value is NaN and flagged; an index from NaN values is
    NaN; a profile point with every refit failed has NaN cost and ok false."""
    import math
    out = {}
    ok = True
    for part in ("sobol", "morris", "bands"):
        p = doc["parts"].get(part, {})
        if "error" in p:
            out[part] = {"error": p["error"][:200]}
            continue
        sc = p["scan"]
        pooled = [hexf(h) for h in sc["pooled"][0]]
        failed = [f is not None for f in sc["failed"]]
        trajs = sc["trajectories"] or [[] for _ in failed]
        flagged_nan = all(math.isnan(v) and all(math.isnan(hexf(h)) for row in t for h in row)
                          for v, f, t in zip(pooled, failed, trajs) if f)
        out[part] = {"samples": len(failed), "failed": sum(failed), "failed_are_nan": flagged_nan}
        ok &= flagged_nan
        if part == "sobol" and "indices" in p and "s1" in p["indices"]:
            s1 = [hexf(h) for h in p["indices"]["s1"]]
            out[part]["indices_nan_when_a_sample_failed"] = (not any(failed)) or all(math.isnan(v) for v in s1)
            ok &= out[part]["indices_nan_when_a_sample_failed"]
        if part == "morris" and "effects" in p and "mu" in p["effects"]:
            mu = [hexf(h) for h in p["effects"]["mu"]]
            out[part]["effects_finite"] = sum(math.isfinite(v) for v in mu)
    pr = doc["parts"].get("profile", {})
    if "points" in pr:
        pts = pr["points"]
        # a point whose every refit failed (no restart chosen) carries no number as its cost or profile value
        bad = [q for q in pts if q["best_restart"] is None
               and not (math.isnan(hexf(q["cost"])) and math.isnan(hexf(q["delta"])))]
        out["profile"] = {"points": len(pts), "refits_failed": sum(q["n_failed"] for q in pts),
                          "points_all_failed": sum(1 for q in pts if q["best_restart"] is None),
                          "failed_point_with_a_number": len(bad), "stopped": pr["stopped"]}
        ok &= not bad
    out["failures_seen"] = sum(v.get("failed", 0) for v in out.values() if isinstance(v, dict)) + \
        out.get("profile", {}).get("refits_failed", 0)
    out["ok"] = ok and out["failures_seen"] > 0
    return out


# ---------------------------------------------------------------- collect

def part_collect(a) -> int:
    work = Path(a.work)
    parts = {}
    for name in ("builds", "batch", "failed_lane", "threads", "failed_solve"):
        f = work / f"{name}.json"
        parts[name] = json.loads(f.read_text()) if f.exists() else {"status": "not run", "why": "not measured"}
    if (work / "batch_diag.json").exists() and "results" in parts["batch"]:
        parts["batch"]["diagnostic_vs_g1_reference"] = json.loads((work / "batch_diag.json").read_text())
    if "results" in parts["batch"]:
        # the batch cases are G1's jobs; when taken from an earlier G1 run (--g1-work), they must equal this run's
        g1w = work / "g1" / "f64x4" / "random_default"
        same, n = 0, 0
        for per in parts["batch"]["results"].values():
            for mech, r in per.items():
                f = g1w / mech / "job.json"
                if "job_sha256" in r and f.exists():
                    n += 1
                    same += int(job_sha(json.loads(f.read_text())) == r["job_sha256"])
        parts["batch"]["jobs_identical_to_this_g1_run"] = f"{same} of {n}"
        if same != n:
            parts["batch"]["status"] = "fail"
            parts["batch"]["status_note"] = "the batch cases differ from this binary's G1 run: rerun on its jobs"
    statuses = [p["status"] for p in parts.values()]
    overall = "fail" if "fail" in statuses else "not run"  # the wasm builds are not run: G5 cannot pass yet
    doc = {"gate": "G5 robustness", "status": overall,
           "status_rule": "pass only if every sub-check passes, the wasm builds included; they are not run (no wasm "
                          "host), so the gate is 'not run' unless a sub-check fails",
           "protocol": "ACCEPTANCE.md, protocol entry 2026-12-25 (G5)",
           "machine": {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count()},
           "sub_checks": {k: {"status": v["status"]} for k, v in parts.items()},
           "parts": parts}
    text = json.dumps(doc, indent=1)
    subs = [(str(work.resolve()), "<work>"), (str(work), "<work>")]
    if a.problems:
        subs.append((str(Path(a.problems).resolve()), "<problems>"))
    subs += [(str(ROOT), "<root>"), (str(Path.home()), "<home>")]
    for p, ph in subs:
        text = text.replace(p, ph)
    if "/home/" in text or "/tmp/" in text:
        raise SystemExit("collect: a local path is left in the result file")
    Path(a.out).write_text(text)
    print("G5:", overall, {k: v["status"] for k, v in parts.items()})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["g1", "builds", "batch", "batch_diag", "failed_lane", "threads", "failed_solve",
                                     "collect"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--bin-dir", default=str(ROOT / "target" / "release"))
    ap.add_argument("--build", default="all", choices=["all", *BUILDS])
    ap.add_argument("--builds", default=",".join(BUILDS))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--g1-work", default="")
    ap.add_argument("--problems", default="")
    ap.add_argument("--runs-k1s10", default="")
    ap.add_argument("--runs-k1", default="")
    ap.add_argument("--out", default=str(RESULT))
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    return {"g1": part_g1, "builds": part_builds, "batch": part_batch, "batch_diag": part_batch_diag,
            "failed_lane": part_failed_lane,
            "threads": part_threads, "failed_solve": part_failed_solve, "collect": part_collect}[a.part](a)


if __name__ == "__main__":
    sys.exit(main())
