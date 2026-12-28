"""ACCEPTANCE.md B9 browser engine: the wasm builds through ``web/host`` in Node and a headless browser against the native
core (through the Python bindings), bit for bit; workers, chunking, cancel, isolation, the wheel, and the speed.

Run with a Python that has the built wheel installed (the reference), after ``crates/pkt-wasm/build.sh`` and
``npm install`` in ``web/test`` (test-only Playwright; browsers from ``~/.cache/ms-playwright``):

``python gates/b9_browser.py --draws <G1 work dir> --conformance <jobs dir> --wheel <wheel> --pkg <pkg dir>
--problem <G3 problem.json> --work runs/b9 [--procs 22]``

Writes gates/results/b9_browser.json.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "web" / "test"
BUILDS = ("simd128", "scalar")
LANES = (2, 4, 8)
REDUCTIONS = ["mean", "max", "min", "last", "integral"]
POOLED = ["total", "abs_total", "mean", "abs_mean", "variance", "l2", "max_abs"]
QS = [0.0, 0.1, 0.5, 0.9, 1.0]
G1_SCAN_MODELS = ("two_site_groups", "kinase_complex", "drug_inhibitor", "saturating_drive")
TOL_REL, TOL_ABS = 1e-6, 1e-10
SEED = 20261228


# ---- canonical bytes ----------------------------------------------------------------------------------------------
def canon(a) -> bytes:
    """Exact bytes, every non-finite value as one NaN (the wasm JSON has null for all of them)."""
    v = np.array(a, dtype=np.float64).ravel()
    v[~np.isfinite(v)] = np.nan
    return v.tobytes()


def dec(s) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float64)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- cases --------------------------------------------------------------------------------------------------------
def load_jobs(draws: Path, conformance: Path) -> list[dict]:
    jobs = []
    for p in sorted(conformance.glob("*.job.json")):
        j = json.loads(p.read_text())
        model = p.parent / Path(j["model"]).name
        jobs.append({"set": "conformance", "name": p.name.removesuffix(".job.json"), "model": str(model), "job": j})
    for p in sorted(draws.glob("*/job.json")):
        j = json.loads(p.read_text())
        jobs.append({"set": "draws", "name": p.parent.name, "model": j["model"], "job": j})
    for job in jobs:
        names = [c["name"] for c in job["job"]["cases"]]
        assert len(set(names)) == len(names), job["name"]
    return jobs


MODES = ("default", "per_lane")  # default: the core's step control (shared), left out of the request


def request_of(job: dict, lanes: int, mode: str) -> dict:
    r = {k: v for k, v in job["job"].items() if k != "model"}
    r.update(lanes=lanes)
    if mode == "per_lane":
        r["step_control"] = "per_lane"
    return r


INVENTED = json.dumps({
    "format": "phoskintime-core-model/1", "id": "b9", "source": {},
    "constants": [{"id": "a", "value": 1.0}, {"id": "k", "value": 0.5}, {"id": "g", "value": 0.1},
                  {"id": "b", "value": 0.2}],
    "discrete": [], "states": [{"id": "y", "initial": 0.0}, {"id": "z", "initial": 1.0}],
    "assignments": [], "initial_assignments": [], "reactions": [],
    "rate_rules": [{"target": "y", "math": ["-", "a", ["*", "k", "y"]]},
                   {"target": "z", "math": ["-", ["*", "g", ["*", "z", "z"]], ["*", "b", "y"]]}],
    "events": [], "observables": [], "breakpoints": []})
NO_REST = json.dumps({
    "format": "phoskintime-core-model/1", "id": "drift", "source": {}, "constants": [{"id": "a", "value": 1.0}],
    "discrete": [], "states": [{"id": "y", "initial": 0.0}], "assignments": [], "initial_assignments": [],
    "reactions": [], "rate_rules": [{"target": "y", "math": "a"}], "events": [], "observables": [], "breakpoints": []})


def scan_cases(jobs: list[dict]) -> list[dict]:
    """Scans over the invented model (with a failing sample) and four G1 mechanisms (their default-start model)."""
    rng = np.random.default_rng(SEED)
    out = []
    n = 37
    inv = [[float(rng.uniform(0.5, 2)), float(rng.uniform(0.3, 1.0)), float(rng.uniform(0.01, 0.1)),
            float(rng.uniform(0.0, 0.1))] for _ in range(n)]
    inv[5] = [0.1, 1.0, 20.0, 0.0]  # z blows up before the last time: a failing sample
    out.append({"model_name": "invented", "model": INVENTED, "names": ["a", "k", "g", "b"], "samples": inv,
                "times": [0.0, 0.25, 0.5, 1.0, 2.0], "selections": ["y", "z"], "constants": {"k": 0.6},
                "changes": [[0.75, {"a": 2.0}]],
                "sample_changes": [[[1.5, {"b": 0.3}]] if i % 3 == 0 else None for i in range(n)]})
    for name in G1_SCAN_MODELS:
        job = next(j for j in jobs if j["set"] == "draws" and j["name"] == name)
        text = Path(job["model"]).read_text()
        doc = json.loads(text)
        case = job["job"]["cases"][0]
        given = case.get("constants", {})
        value = {c["id"]: given.get(c["id"], c["value"]) for c in doc["constants"]}
        free = [k for k, v in value.items() if isinstance(v, (int, float)) and v > 0]
        pick = [free[int(i)] for i in rng.choice(len(free), size=min(6, len(free)), replace=False)]
        names, (c1, c2) = pick[:4], (pick[4], pick[5])
        samples = [[float(value[k] * math.exp(rng.uniform(-0.4, 0.4))) for k in names] for _ in range(n)]
        times = case["times"]
        mid = float(times[len(times) // 2]) + 0.125
        out.append({"model_name": name, "model": text, "names": names, "samples": samples, "times": times,
                    "selections": case["selections"], "constants": {k: v for k, v in given.items() if k not in names},
                    "changes": [[mid, {c1: value[c1] * 1.5}]],
                    "sample_changes": [[[mid + 1.0, {c2: value[c2] * float(rng.uniform(0.5, 2))}]] if i % 2 else None
                                       for i in range(n)]})
    return out


def scan_variants(c: dict):
    """``default/*``: no step_control (the core's default, shared); the others per_lane."""
    default = {k: c[k] for k in ("names", "times", "selections", "constants")}
    default.update(reductions=REDUCTIONS, pooled=POOLED, quantiles=QS)
    base = {**default, "step_control": "per_lane"}
    for lanes in LANES:
        for prefix, b in (("", base), ("default/", default)):
            yield f"{prefix}common/{lanes}", {**b, "changes": c["changes"], "lanes": lanes}
            yield f"{prefix}per_sample_changes/{lanes}", {**b, "sample_changes": c["sample_changes"], "lanes": lanes}
    yield "keep_no_trajectories/4", {**base, "changes": c["changes"], "lanes": 4, "keep": c["selections"][-1:],
                                     "keep_trajectories": False}


def steady_cases(jobs: list[dict]) -> list[dict]:
    """Rest states: the invented model, one without a rest state, and the default-start model of every G1
    mechanism (default and
    perturbed constants, a guess, a tight pseudo-time limit). Guesses are filled from the native default result."""
    rng = np.random.default_rng(SEED + 1)
    out = [{"name": "invented/default", "model": INVENTED, "request": {}},
           {"name": "invented/perturbed", "model": INVENTED, "request": {"constants": {"a": 3.0, "k": 2.0}}},
           {"name": "no_rest_state", "model": NO_REST, "request": {"max_time": 100.0}},
           {"name": "invented/max_time", "model": INVENTED, "request": {"max_time": 1e-3, "tol": 1e-12}}]
    for job in jobs:
        if job["set"] != "draws":
            continue
        mech = job["name"]
        text = Path(job["model"]).read_text()
        doc = json.loads(text)
        given = job["job"]["cases"][0].get("constants", {})
        out.append({"name": f"{mech}/default", "model": text, "request": {"constants": given}})
        for k in range(2):
            pert = {c["id"]: float(given.get(c["id"], c["value"]) * math.exp(rng.uniform(-0.2, 0.2)))
                    for c in doc["constants"] if given.get(c["id"], c["value"]) > 0}
            out.append({"name": f"{mech}/perturbed{k}", "model": text,
                        "request": {"constants": {**given, **pert}}})
        out.append({"name": f"{mech}/guess", "model": text, "request": {"constants": given},
                    "guess_from": f"{mech}/default"})
    return out


# ---- native reference (subprocess: PKTCORE_PORTABLE is read once) ---------------------------------------------------
_MODELS: dict = {}


def _model(text_or_path: str):
    import phoskintime_core as pc  # noqa: PLC0415

    if text_or_path not in _MODELS:
        text = text_or_path if text_or_path.lstrip().startswith("{") else Path(text_or_path).read_text()
        _MODELS[text_or_path] = pc.Model.from_json(text)
    return _MODELS[text_or_path]


def _ref_case(arg):
    path, case = arg
    m = _model(path)
    try:
        v = m.simulate(case["times"], constants=case.get("constants"),
                       changes=[(t, d) for t, d in case.get("changes", [])], selections=case["selections"],
                       step_control="per_lane")
    except Exception as e:  # the failed set is compared as failed or not
        return None, str(e)[:200]
    return canon(v), None


def _shared_groups(cases: list) -> list[list]:
    """The engine's batching: cases with the same times, change times and ids, and selections, in their order."""
    groups: dict = {}
    for c in cases:
        key = (tuple(c["times"]), tuple((t, tuple(sorted(d))) for t, d in c.get("changes", [])), tuple(c["selections"]))
        groups.setdefault(key, []).append(c)
    return list(groups.values())


def _ref_shared(arg):
    """Consecutive cases of one group at the default (shared) step control, ``lanes`` at a time."""
    path, g, lanes = arg
    m = _model(path)
    # simulate_batch takes one change list: the values must be common to the group
    assert all(c.get("changes", []) == g[0].get("changes", []) for c in g)
    values, errors = m.simulate_batch(g[0]["times"], [c.get("constants", {}) for c in g],
                                      changes=[(t, d) for t, d in g[0].get("changes", [])],
                                      selections=g[0]["selections"], lanes=lanes, threads=1)
    return {c["name"]: ((None, str(e)[:200]) if e is not None else (canon(v), None))
            for c, v, e in zip(g, values, errors)}


def _native_scan(m, text_name: str, req: dict, samples, threads=1) -> dict:
    kw = {k: req[k] for k in ("selections", "keep", "lanes", "reductions", "pooled", "keep_trajectories",
                              "step_control") if k in req}
    if "constants" in req:
        kw["constants"] = req["constants"]
    if "changes" in req:
        kw["changes"] = [(t, d) for t, d in req["changes"]]
    if "sample_changes" in req:
        kw["sample_changes"] = [None if s is None else [(t, d) for t, d in s] for s in req["sample_changes"]]
    r = m.scan(np.array(samples), req["names"], req["times"], threads=threads, quantiles=req.get("quantiles"), **kw)
    return {"values": None if r["values"] is None else canon(r["values"]),
            "reduced": {k: canon(v) for k, v in r["reduced"].items()},
            "pooled": {k: canon(v) for k, v in r["pooled"].items()},
            "quantiles": None if r["quantiles"] is None else canon(r["quantiles"]),
            "failed": [f is not None for f in r["failed"]]}


def _native_steady(case: dict, done: dict) -> dict:
    m = _model(case["model"])
    req = dict(case["request"])
    guess = None
    if "guess_from" in case:
        y = done[case["guess_from"]]["y_raw"]
        guess = None if y is None else [v * 1.05 + 1e-3 for v in y]
    r = m.steady_state(0.0, guess, constants=req.get("constants"), tol=req.get("tol", 1e-8),
                       max_time=req.get("max_time"))
    return {"guess": guess, "ids": list(m.state_ids), "y_raw": None if r["y"] is None else list(map(float, r["y"])),
            "y": None if r["y"] is None else canon(r["y"]), "accepted": r["accepted"], "status": r["status"],
            "max_abs_rate": canon([r["max_abs_rate"]]), "steps": r["steps"]}


def _native_fit(path: Path) -> dict:
    """The native fit (FitOptions' defaults) of the core's start design (8 starts, seed 0) and the nominal x."""
    from phoskintime_core._core import Problem  # noqa: PLC0415

    p = Problem.from_file(path)
    starts = np.vstack([p.start_values(1, sampling="start"), p.start_values(8, seed=0)])
    r = p.fit(starts, threads=8)
    return {"starts": starts.tolist(), "results": [
        {"x": canon(s["x"]), "costs": canon([s["cost"], s["data_cost"], s["prior_cost"], s["nll"]]),
         "status": s["status"], "termination": s["termination"], "converged": s["converged"],
         "counts": [s["iterations"], s["residual_evals"], s["jacobian_evals"], s["failed_simulations"]]}
        for s in r["starts"]]}


def fit_compare(got: list, ref: list) -> dict:
    """Per field, the starts that differ; the largest relative differences of x and of the cost."""
    out = {"starts": len(ref), "bit_equal": 0, "differs": {}, "max_rel_x": 0.0, "max_rel_cost": 0.0}
    for g, r in zip(got, ref):
        x, c = dec(g["x"]), dec(g["costs"])
        bad = [k for k in ("status", "termination", "converged", "counts") if g[k] != r[k]]
        bad += [k for k, v in (("x", x), ("costs", c)) if canon(v) != r[k]]
        for k in bad:
            out["differs"][k] = out["differs"].get(k, 0) + 1
        out["bit_equal"] += not bad
        for key, a, name in (("x", x, "max_rel_x"), ("costs", c[:1], "max_rel_cost")):
            b = np.frombuffer(r[key], dtype=np.float64)[: a.size]
            rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
            if rel.size and np.isfinite(rel).any():
                out[name] = max(out[name], float(np.nanmax(rel)))
    if len(got) != len(ref):
        out["differs"]["number_of_starts"] = 1
    return out


def reference(args) -> None:
    jobs = load_jobs(args.draws, args.conformance)
    out: dict = {"simulate": {}, "scan": {}, "steady": {}}
    with mp.get_context("spawn").Pool(args.procs) as pool:
        flat = [((j["set"], j["name"], c["name"]), (j["model"], c)) for j in jobs for c in j["job"]["cases"]]
        for (key, _), res in zip(flat, pool.map(_ref_case, [a for _, a in flat], chunksize=1)):
            out["simulate"][key] = res
        out["shared"] = {}
        # slices of 8 sets (a multiple of every lane count) batch as the whole group does
        work = [(j, lanes, g[i:i + 8]) for j in jobs for lanes in LANES for g in _shared_groups(j["job"]["cases"])
                for i in range(0, len(g), 8)]
        work.sort(key=lambda t: -Path(t[0]["model"]).stat().st_size)
        args_ = [(j["model"], g, lanes) for j, lanes, g in work]
        for (j, lanes, _), res in zip(work, pool.map(_ref_shared, args_, chunksize=1)):
            for name, r in res.items():
                out["shared"][(j["set"], j["name"], name, lanes)] = r
    for c in scan_cases(jobs):
        m = _model(c["model"])
        for vname, req in scan_variants(c):
            out["scan"][(c["model_name"], vname)] = _native_scan(m, c["model_name"], req, c["samples"])
    done: dict = {}
    for c in steady_cases(jobs):
        done[c["name"]] = _native_steady(c, done)
    out["steady"] = done
    if args.problem:
        out["fit"] = _native_fit(args.problem)
    args.reference.write_bytes(pickle.dumps(out))


# ---- drivers --------------------------------------------------------------------------------------------------------
class Driver:
    def __init__(self, site: Path, kind: str, *, isolation=True, coi=False, node="node"):
        cmd = [node, str(TEST / "driver.mjs"), str(site), kind]
        if not isolation:
            cmd.append("--no-isolation")
        if coi:
            cmd.append("--coi")
        self.err = tempfile.TemporaryFile("w+")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True)
        self.ready = self._read()

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            self.err.seek(0)
            raise RuntimeError(f"driver ended: {self.err.read()[-3000:]}")
        return json.loads(line)

    def __call__(self, spec: dict) -> dict:
        self.p.stdin.write(json.dumps(spec) + "\n")
        self.p.stdin.flush()
        r = self._read()
        if "error" in r:
            raise RuntimeError(r["error"][:3000])
        return r["value"]

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_site(work: Path, pkg: Path) -> Path:
    site = work / "site"
    if site.exists():
        shutil.rmtree(site)
    site.mkdir(parents=True)
    shutil.copytree(ROOT / "web" / "host", site / "host")
    for f in ("serve.mjs", "package.json", "coi-serviceworker.js"):
        shutil.copy(ROOT / "web" / f, site / f)
    for f in ("drive.js", "index.html", "coi.html"):
        shutil.copy(TEST / f, site / f)
    for b in BUILDS:
        shutil.copytree(pkg / f"pkg-{b}", site / f"pkg-{b}")
    return site


def scan_equal(got: dict, ref: dict) -> list[str]:
    bad = []
    if got["failed"] != ref["failed"]:
        bad.append("failed")
    for k in ("values", "quantiles"):
        g, r = got[k], ref[k]
        if (g is None) != (r is None) or (g is not None and canon(dec(g)) != r):
            bad.append(k)
    for part in ("reduced", "pooled"):
        if set(got[part]) != set(ref[part]):
            bad.append(part)
            continue
        bad += [f"{part}.{k}" for k, v in got[part].items() if canon(dec(v)) != ref[part][k]]
    return bad


def steady_equal(got: dict, ref: dict) -> list[str]:
    bad = [k for k in ("accepted", "status", "steps") if got[k] != ref[k]]
    if (got["y"] is None) != (ref["y"] is None) or (got["y"] is not None and canon(dec(got["y"])) != ref["y"]):
        bad.append("y")
    if canon(dec(got["max_abs_rate"])) != ref["max_abs_rate"]:
        bad.append("max_abs_rate")
    if got["states"] != ref["ids"]:
        bad.append("states")
    return bad


def sim_compare(got: dict, job: dict, ref, lanes: int, mode: str) -> dict:
    """Bit equality per case, and G1's rule (A2's N) against native default."""
    res = {"cases": 0, "bits_differ": 0, "failed_differs": 0, "worst_of_bound": 0.0, "over": 0}
    by_name = {c["name"]: c for c in got["results"]}
    for c in job["job"]["cases"]:
        res["cases"] += 1
        g = by_name.get(c["name"])
        key = (job["set"], job["name"], c["name"])
        native, _ = ref["simulate"][key] if mode == "per_lane" else ref["shared"][(*key, lanes)]
        if g is None or g["ok"] != (native is not None):
            res["failed_differs"] += 1
            continue
        if not g["ok"]:
            continue
        a = dec(g["values"])
        if canon(a) != native:
            res["bits_differ"] += 1
        b = np.frombuffer(native, dtype=np.float64)
        if a.size != b.size:
            res["over"] += 1
            continue
        cols = len(c["selections"])
        am, bm = a.reshape(-1, cols), b.reshape(-1, cols)
        bound = TOL_REL * np.max(np.abs(bm), axis=0) + TOL_ABS
        of = np.max(np.abs(am - bm), axis=0) / bound
        of = np.where(np.isfinite(of), of, np.inf)
        res["over"] += int(np.sum(of > 1.0))
        res["worst_of_bound"] = max(res["worst_of_bound"], float(of.max()))
    return res


# ---- parts ----------------------------------------------------------------------------------------------------------
def part_simulate(site, jobs, ref, args, record):
    drivers = (("node", BUILDS, ("conformance", "draws")), ("chromium", BUILDS, ("conformance", "draws")),
               ("firefox", BUILDS, ("conformance",)))
    tasks = [(kind, b, lanes, j, mode) for kind, builds, sets in drivers for b in builds for lanes in LANES
             for j in jobs if j["set"] in sets for mode in MODES]
    # the slowest jobs first
    tasks.sort(key=lambda t: -len(t[3]["job"]["cases"]) * Path(t[3]["model"]).stat().st_size)
    pools: dict = {}

    def run(task):
        kind, build, lanes, job, mode = task
        q = pools.setdefault(kind, queue.SimpleQueue())
        try:
            d = q.get_nowait()
        except queue.Empty:
            d = Driver(site, kind, node=args.node)
        spec = {"op": "simulate", "build": build, "workers": 0 if kind == "node" else 1,
                "model": Path(job["model"]).read_text(), "request": request_of(job, lanes, mode)}
        try:
            got = d(spec)
        except RuntimeError as e:
            d.close()
            return {"driver": kind, "build": build, "lanes": lanes, "step_control": mode, "set": job["set"],
                    "name": job["name"],
                    "error": str(e)[:1500]}
        q.put(d)
        r = sim_compare(got, job, ref, lanes, mode)
        row = {"driver": kind, "build": build, "lanes": lanes, "step_control": mode, "set": job["set"],
               "name": job["name"],
               "isa": got["isa"], **r}
        print("simulate", kind, build, lanes, mode, job["set"], job["name"], r, flush=True)
        return row

    with ThreadPoolExecutor(args.procs) as ex:
        rows = list(ex.map(run, tasks))
    for q in pools.values():
        while not q.empty():
            q.get().close()
    record["simulate"] = rows


def part_scan_steady(site, jobs, ref, record, args):
    cases = scan_cases(jobs)
    scan_rows, steady_rows = [], []
    for kind in ("node", "chromium", "firefox"):
        with Driver(site, kind, node=args.node) as d:
            for c in cases:
                for vname, req in scan_variants(c):
                    for build in BUILDS:
                        got = d({"op": "scan", "build": build, "workers": 0 if kind == "node" else 2,
                                 "model": c["model"], "request": {**req, "samples": c["samples"]}})
                        native = ref["scan"][(c["model_name"], vname)]
                        bad = scan_equal(got, native)
                        scan_rows.append({"driver": kind, "build": build, "model": c["model_name"], "variant": vname,
                                          "failed_samples": sum(native["failed"]), "differs": bad})
                        if bad:
                            print("scan DIFFERS", kind, build, c["model_name"], vname, bad, flush=True)
            for c in steady_cases(jobs):
                native = ref["steady"][c["name"]]
                req = dict(c["request"])
                if native["guess"] is not None:
                    req["guess"] = native["guess"]
                for build in BUILDS:
                    got = d({"op": "steady", "build": build, "workers": 0 if kind == "node" else 1,
                             "model": c["model"], "request": req})
                    bad = steady_equal(got, native)
                    steady_rows.append({"driver": kind, "build": build, "name": c["name"],
                                        "accepted": native["accepted"], "status": native["status"], "differs": bad})
                    if bad:
                        print("steady DIFFERS", kind, build, c["name"], bad, flush=True)
            print("scan/steady done for", kind, flush=True)
    record["scan"], record["steady"] = scan_rows, steady_rows


def part_workers(site, jobs, ref, record, args):
    cases = scan_cases(jobs)[:3]
    rows = []
    for kind in ("node", "chromium", "firefox"):
        with Driver(site, kind, node=args.node) as d:
            for c in cases:
                variants = dict(scan_variants(c))
                for vname in ("common/4", "per_sample_changes/4", "default/common/4", "default/per_sample_changes/4"):
                    req = {**variants[vname], "samples": c["samples"]}
                    native = ref["scan"][(c["model_name"], vname)]
                    for build in BUILDS:
                        for workers in (0, 1, 2, 4, 8):
                            for chunk in (None, 4, 12, 40):
                                options = {} if chunk is None else {"chunk": chunk}
                                got = d({"op": "scan", "build": build, "workers": workers, "model": c["model"],
                                         "request": req, "options": options})
                                bad = scan_equal(got, native)
                                rows.append({"driver": kind, "build": build, "model": c["model_name"],
                                             "variant": vname, "workers": workers, "chunk": chunk,
                                             "pool_size": got["poolSize"], "inline": got["inline"], "differs": bad})
                                if bad:
                                    print("workers DIFFERS", rows[-1], flush=True)
            print("workers/chunks done for", kind, flush=True)
    record["workers_chunks"] = rows


def part_cancel(site, jobs, record, args):
    c = scan_cases(jobs)[1]
    req = {**dict(scan_variants(c))["common/2"], "samples": c["samples"] * 4}
    rows = []
    for kind in ("node", "chromium", "firefox"):
        with Driver(site, kind, node=args.node) as d:
            for build in BUILDS:
                for workers in (0, 1, 4):
                    got = d({"op": "cancel", "build": build, "workers": workers, "model": c["model"], "request": req,
                             "chunk": 2})
                    ok = all(got[k] for k in ("progress", "fromSignal", "fromProgress", "whileRunning"))
                    rows.append({"driver": kind, "build": build, "workers": workers, "ok": ok,
                                 **{k: got[k] for k in ("progress", "fromSignal", "fromProgress", "whileRunning")}})
                    print("cancel", rows[-1], flush=True)
    record["cancel"] = rows


def headers_check(site: Path, args) -> dict:
    p = subprocess.Popen([args.node, str(site / "serve.mjs"), str(site), "--port", "0"], stdout=subprocess.PIPE,
                         text=True)
    try:
        url = p.stdout.readline().strip()
        with urllib.request.urlopen(url + "host/runtime.js") as r:
            h = {k.lower(): v for k, v in r.headers.items()}
    finally:
        p.kill()
        p.wait()
    want = {"cross-origin-opener-policy": "same-origin", "cross-origin-embedder-policy": "require-corp",
            "cross-origin-resource-policy": "same-origin"}
    return {"sent": {k: h.get(k) for k in want}, "ok": all(h.get(k) == v for k, v in want.items())}


def part_isolation(site, jobs, ref, record, args):
    c = scan_cases(jobs)[0]
    req = {**dict(scan_variants(c))["common/4"], "samples": c["samples"]}
    native = ref["scan"][(c["model_name"], "common/4")]
    out = {"server_headers": headers_check(site, args), "browsers": {}}
    for kind in ("chromium", "firefox"):
        res = {}
        modes = {"headers": {}, "no_headers": {"isolation": False}, "no_headers_coi": {"isolation": False, "coi": True}}
        for mode, kw in modes.items():
            with Driver(site, kind, node=args.node, **kw) as d:
                r = {"version": d.ready.get("version"), "page": d({"op": "page"})}
                for build in BUILDS:
                    info = d({"op": "info", "build": build})
                    got = d({"op": "scan", "build": build, "model": c["model"], "request": req})
                    r[build] = {"pool_size": info["poolSize"], "inline": info["inline"],
                                "capabilities": info["capabilities"], "differs": scan_equal(got, native)}
                if mode == "headers":
                    r["opfs"] = {b: d({"op": "opfs", "build": b, "workers": 2, "model": c["model"], "request": req,
                                       "chunk": 8}) for b in BUILDS}
                res[mode] = r
        out["browsers"][kind] = res

        def iso(mode):
            return res[mode]["page"]["crossOriginIsolated"]

        ok = {
            "headers_isolated": iso("headers") and res["headers"]["page"]["sharedArrayBuffer"],
            "headers_pool": all(not res["headers"][b]["inline"] and res["headers"][b]["pool_size"] > 0 for b in BUILDS),
            "both_builds_same_bits": all(not res[m][b]["differs"] for m in modes for b in BUILDS),
            "opfs_roundtrip": all(v["equal"] and v["chunks"] > 1 for v in res["headers"]["opfs"].values()),
            "no_headers_not_isolated_in_thread": not iso("no_headers") and all(res["no_headers"][b]["inline"] for b in BUILDS),
            "coi_isolated": iso("no_headers_coi") and all(not res["no_headers_coi"][b]["inline"] for b in BUILDS),
        }
        res["checks"] = ok
        print("isolation", kind, ok, flush=True)
    record["isolation"] = out


def part_fit(site, ref, record, args):
    native = ref["fit"]
    text = args.problem.read_text()
    rows = []
    for kind, builds, workers in (("node", BUILDS, (0, 4)), ("chromium", BUILDS, (4,)), ("firefox", BUILDS[:1], (4,))):
        with Driver(site, kind, node=args.node) as d:
            for build in builds:
                for w in workers:
                    got = d({"op": "fit", "build": build, "workers": w, "problem": text, "starts": native["starts"],
                             "cancel": w > 0})
                    r = {"driver": kind, "build": build, "workers": w, "progress": got["progress"],
                         "cancel": got["cancelled"], "same_after_cancel": got["again"], "ms": round(got["ms"], 1),
                         "n_x": got["nX"], **fit_compare(got["starts"], native["results"])}
                    rows.append(r)
                    print("fit", r, flush=True)
    record["fit"] = {"problem": args.problem.name, "problem_sha256": sha(args.problem), "runs": rows}


WEB_FILES = {"_web/host/isolation.js": "web/host/isolation.js", "_web/host/pool.js": "web/host/pool.js",
             "_web/host/runtime.js": "web/host/runtime.js", "_web/host/store.js": "web/host/store.js",
             "_web/host/worker.js": "web/host/worker.js", "_web/serve.mjs": "web/serve.mjs",
             "_web/package.json": "web/package.json", "_web/coi-serviceworker.js": "web/coi-serviceworker.js",
             "_web/node/run.mjs": "crates/pkt-wasm/node/run.mjs"}


def part_wheel(site, record, args):
    """The wheel holds the files (the source's bytes), no test code or Playwright; the installed package exports and
    runs from outside the checkout."""
    with zipfile.ZipFile(args.wheel) as z:
        names = z.namelist()
        missing = [w for w in WEB_FILES if f"phoskintime_core/{w}" not in names]
        differ = [w for w, src in WEB_FILES.items()
                  if w not in missing and z.read(f"phoskintime_core/{w}") != (ROOT / src).read_bytes()]
    forbidden = [n for n in names if "node_modules" in n or "playwright" in n or "_web/test" in n or "drive" in n]
    code = f"""
import json, sys
from pathlib import Path
import phoskintime_core as pc
from phoskintime_core.web import export_bundle, simulate_node
m = {INVENTED!r}
out = export_bundle({{"inv": m}}, Path(sys.argv[1]) / "bundle", pkg_dir=sys.argv[2])
r = simulate_node(m, [{{"name": "c", "times": [1.0], "selections": ["y"]}}], pkg_dir=sys.argv[2])
print(json.dumps({{"package": "site-packages/" + "/".join(pc.__file__.split("site-packages/", 1)[-1:]), "files": sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
                   "ok": r[0]["ok"]}}))
"""
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run([sys.executable, "-I", "-c", code, tmp, str(args.pkg)], capture_output=True, text=True,
                             cwd=tmp)
    installed = json.loads(run.stdout) if run.returncode == 0 else {"error": run.stderr[-1500:]}
    ok = (not missing and not differ and not forbidden and installed.get("ok") is True
          and "site-packages" in installed.get("package", "")
          and "coi-serviceworker.js" in installed.get("files", [])
          and not any("playwright" in f or "node_modules" in f for f in installed.get("files", [])))
    record["wheel"] = {"file": args.wheel.name, "sha256": sha(args.wheel), "missing": missing, "differs": differ,
                       "forbidden": forbidden, "installed": installed, "ok": ok}
    print("wheel", ok, missing, differ, forbidden, flush=True)


def part_speed(site, jobs, record, args):
    c = scan_cases(jobs)[1]
    rng = np.random.default_rng(SEED + 2)
    n = 2000
    base = np.array(c["samples"][0])
    samples = (base * np.exp(rng.uniform(-0.2, 0.2, size=(n, base.size)))).tolist()
    req = {k: c[k] for k in ("names", "times", "selections", "constants")}
    req.update(lanes=4, keep_trajectories=True)
    m = _model(c["model"])
    speed = {"model": c["model_name"], "samples": n, "lanes": 4, "step_control": "default (shared)", "rounds": 3,
             "median_ms": {}}
    for t in (1, 2, 4, 8):
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            _native_scan(m, c["model_name"], req, samples, threads=t)
            times.append(1e3 * (time.perf_counter() - t0))
        speed["median_ms"][f"native threads {t}"] = round(statistics.median(times), 1)
    for kind in ("node", "chromium", "firefox"):
        with Driver(site, kind, node=args.node) as d:
            for build, workers in (("simd128", 1), ("simd128", 2), ("simd128", 4), ("simd128", 8), ("scalar", 1)):
                spec = {"op": "scan", "build": build, "workers": workers, "model": c["model"],
                        "request": {**req, "samples": samples}, "timeOnly": True}
                d(spec)  # warm up: workers booted, model compiled
                speed["median_ms"][f"{kind} {build} workers {workers}"] = round(
                    statistics.median(d(spec)["ms"] for _ in range(3)), 1)
            print("speed done", kind, flush=True)
    speed["loadavg"] = os.getloadavg()
    record["speed"] = speed


def verdicts(record: dict) -> dict:
    sim = record["simulate"]
    sim_ok = all("error" not in r and r["bits_differ"] == 0 and r["failed_differs"] == 0 for r in sim)
    iso = record["isolation"]
    return {
        "E1_wasm_equals_native_bits": sim_ok and not any(r["differs"] for r in record["scan"] + record["steady"])
        and record["reference"]["default_equals_portable"],
        "E2_E3_workers_chunks": not any(r["differs"] for r in record["workers_chunks"]),
        "E4_cancel_progress": all(r["ok"] for r in record["cancel"]),
        "E5_isolation": iso["server_headers"]["ok"] and all(
            all(b["checks"].values()) for b in iso["browsers"].values()),
        "E6_wheel_coi_playwright": record["wheel"]["ok"] and all(
            b["checks"]["coi_isolated"] for b in iso["browsers"].values()),
        "E7_fit_equals_native_bits": all(
            r["bit_equal"] == r["starts"] and not r["differs"] and r["progress"] and r["cancel"] is not False
            and r["same_after_cancel"] is not False for r in record["fit"]["runs"]),
        "N_g1_rule_against_native": all("error" not in r and r["over"] == 0 and r["failed_differs"] == 0 for r in sim),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=Path, required=True)
    ap.add_argument("--conformance", type=Path, required=True)
    ap.add_argument("--wheel", type=Path)
    ap.add_argument("--problem", type=Path, help="E7: a small G3 problem document (never in git)")
    ap.add_argument("--pkg", type=Path, help="build.sh output (pkg-simd128/, pkg-scalar/)")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "b9")
    ap.add_argument("--procs", type=int, default=22)
    ap.add_argument("--node", default="node")
    ap.add_argument("--only", nargs="*", help="parts to rerun into an existing work dir's record")
    ap.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "b9_browser.json")
    args = ap.parse_args()
    args.work = args.work.resolve()
    args.draws, args.conformance = args.draws.resolve(), args.conformance.resolve()
    args.problem = args.problem.resolve() if args.problem else None
    if args.reference:
        reference(args)
        return 0
    args.work.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(args.draws, args.conformance)
    refs = {}
    for label, env in (("default", {}), ("portable", {"PKTCORE_PORTABLE": "1"})):
        path = args.work / f"reference_{label}.pkl"
        if not path.exists():
            t0 = time.perf_counter()
            subprocess.run([sys.executable, __file__, "--draws", str(args.draws), "--conformance", str(args.conformance),
                            "--procs", str(args.procs), "--reference", str(path),
                            *(["--problem", str(args.problem)] if args.problem else [])], check=True,
                           env={**{k: v for k, v in os.environ.items() if k != "PKTCORE_PORTABLE"}, **env})
            print("reference", label, round(time.perf_counter() - t0), "s", flush=True)
        refs[label] = pickle.loads(path.read_bytes())
    d, p = refs["default"], refs["portable"]
    equal = all(d[part][k][0] == p[part][k][0] for part in ("simulate", "shared") for k in d[part]) and \
        d["scan"] == p["scan"] and d.get("fit") == p.get("fit") and all(
        {k: v for k, v in d["steady"][n].items() if k != "y_raw"} ==
        {k: v for k, v in p["steady"][n].items() if k != "y_raw"} for n in d["steady"])
    ref = p  # E1 is against native portable; N against native default (below, equal when default == portable)

    saved = args.work / "record.json"
    record = json.loads(saved.read_text()) if args.only and saved.exists() else {}
    site = make_site(args.work, args.pkg.resolve())
    record["reference"] = {"default_equals_portable": equal,
                           "simulate_cases": len(d["simulate"]), "shared_case_lanes": len(d["shared"]),
                           "simulate_failed": sum(v[0] is None for v in d["simulate"].values())}
    parts = {"simulate": lambda: part_simulate(site, jobs, ref, args, record),
             "scan_steady": lambda: part_scan_steady(site, jobs, ref, record, args),
             "workers": lambda: part_workers(site, jobs, ref, record, args),
             "cancel": lambda: part_cancel(site, jobs, record, args),
             "isolation": lambda: part_isolation(site, jobs, ref, record, args),
             "wheel": lambda: part_wheel(site, record, args),
             "fit": lambda: part_fit(site, ref, record, args),
             "speed": lambda: part_speed(site, jobs, record, args)}
    for name, run in parts.items():
        if args.only and name not in args.only:
            continue
        t0 = time.perf_counter()
        run()
        record.setdefault("part_seconds", {})[name] = round(time.perf_counter() - t0, 1)
        saved.write_text(json.dumps(record))

    v = verdicts(record)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    sim = record["simulate"]
    summary = {
        "gate": "ACCEPTANCE B9: browser engine",
        "command": "python gates/b9_browser.py --draws <G1 work dir> --conformance <jobs dir> --wheel <wheel> "
                   "--pkg <pkg dir> --problem <G3 problem.json>",
        "status": "pass" if all(v.values()) else "fail",
        "verdicts": {k: "pass" if ok else "fail" for k, ok in v.items()},
        "git_head": head, "tracked_changes": dirty,
        "node": subprocess.run([args.node, "--version"], capture_output=True, text=True).stdout.strip(),
        "browsers": {k: b["headers"]["version"] for k, b in record["isolation"]["browsers"].items()},
        "wasm": {b: {"sha256": sha(site / f"pkg-{b}" / "pkt_wasm_bg.wasm"),
                     "bytes": (site / f"pkg-{b}" / "pkt_wasm_bg.wasm").stat().st_size} for b in BUILDS},
        "counts": {
            "simulate_runs": len(sim), "simulate_case_comparisons": sum(r.get("cases", 0) for r in sim),
            "simulate_errors": sum("error" in r for r in sim),
            "simulate_bits_differ": sum(r.get("bits_differ", 0) for r in sim),
            "simulate_worst_of_bound": max(r.get("worst_of_bound", math.inf) for r in sim),
            "scan_runs": len(record["scan"]), "scan_differ": sum(bool(r["differs"]) for r in record["scan"]),
            "scan_runs_with_failed_sample": sum(r["failed_samples"] > 0 for r in record["scan"]),
            "steady_runs": len(record["steady"]), "steady_differ": sum(bool(r["differs"]) for r in record["steady"]),
            "steady_not_accepted": sum(not r["accepted"] for r in record["steady"]),
            "workers_chunk_runs": len(record["workers_chunks"]),
            "workers_chunk_differ": sum(bool(r["differs"]) for r in record["workers_chunks"]),
            "cancel_runs": len(record["cancel"]),
        },
        **record,
    }
    args.out.write_text(json.dumps(summary, indent=1))
    print("B9:", summary["status"], summary["verdicts"], summary["counts"], flush=True)
    return 0 if summary["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
