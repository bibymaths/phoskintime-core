"""ACCEPTANCE.md R, A2 wasm engine, first increment: the two wasm builds (simd128, scalar) against the native core.

Every job file (pktcore-run's format) runs at each of --lanes in five engines: native ``pktcore-run``, native with
``PKTCORE_PORTABLE=1``, wasm simd128, wasm simd128 with the portable tape kernels forced (``simd128p``, run.mjs
``--portable``: the same build and width, the kernels' reference) and wasm scalar (Node, crates/pkt-wasm/node/run.mjs). Rule (G1's), per
trajectory (one selection of one case): ``max_t |wasm - native| <= 1e-6 * max_t |native| + 1e-10``. Also reported:
whether the builds agree bit for bit, and the measured times. ``wasm_kernels_bits`` (ACCEPTANCE 2026-12-28, wasm
simd128 kernels for 4 or more lanes): every job bit-equal between simd128 and simd128p and between simd128 and scalar.

Jobs: the G1 default-start draws a G1 run left (``--draws runs/g1_12_def``: ``<mechanism>/job.json``) and the G1
conformance cases (``--conformance DIR``, written by gates/a2_conformance_jobs.py). Python 3 standard library only.
Run: ``python3 gates/a2_wasm_parity.py --draws DIR --conformance DIR`` (writes gates/results/a2_wasm_parity.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = Path(os.environ.get("CARGO_TARGET_DIR") or ROOT / "target")
TOL_REL, TOL_ABS = 1e-6, 1e-10
ENGINES = ("native", "portable", "simd128", "simd128p", "scalar")
# (what, a, b): bit-for-bit comparisons
BIT_PAIRS = (("simd128_vs_scalar", "simd128", "scalar"), ("native_vs_portable", "native", "portable"),
             ("simd128_vs_simd128p", "simd128", "simd128p"),
             ("simd128_vs_portable", "simd128", "portable"), ("scalar_vs_portable", "scalar", "portable"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(engine: str, job: Path, lanes: int, work: Path, args) -> tuple[dict, dict]:
    out = work / f"{engine}.json"
    env = dict(os.environ)
    env.pop("PKTCORE_PORTABLE", None)
    times = {}
    if engine in ("native", "portable"):
        if engine == "portable":
            env["PKTCORE_PORTABLE"] = "1"
        j = json.loads(job.read_text())
        j["lanes"] = lanes
        jp = work / f"{engine}.job.json"
        jp.write_text(json.dumps(j))
        cmd = [str(TARGET / "release" / "pktcore-run"), str(jp)]
    else:
        build = "simd128" if engine == "simd128p" else engine
        cmd = [args.node, str(ROOT / "crates" / "pkt-wasm" / "node" / "run.mjs"),
               str(TARGET / "pkt-wasm" / f"pkg-{build}"), str(job), "--lanes", str(lanes), "--out", str(out)]
        if engine == "simd128p":
            cmd.append("--portable")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    times["process_ms"] = 1e3 * (time.perf_counter() - t0)
    if r.returncode != 0:
        return {"run_error": r.stderr[-1500:]}, times
    if engine in ("simd128", "simd128p", "scalar"):
        times.update(json.loads(r.stderr.strip().splitlines()[-1]))
        return json.loads(out.read_text()), times
    return json.loads(r.stdout), times


def bits(values) -> bytes:
    """Every number of a result's values, exactly; null (not finite) as its own mark."""
    # (an infinity is written "INF" or "-INF")
    return b"".join(b"null" if v is None else struct.pack("<d", float(v)) for row in values or [] for v in row)


def bit_equal(a: dict, b: dict) -> bool:
    ra, rb = a.get("results"), b.get("results")
    if ra is None or rb is None or len(ra) != len(rb):
        return False
    return all(x["name"] == y["name"] and x["ok"] == y["ok"] and bits(x["values"]) == bits(y["values"])
               and x.get("steps") == y.get("steps") and x.get("rejected") == y.get("rejected")
               for x, y in zip(ra, rb))


def compare(got: dict, ref: dict) -> dict:
    """The rule, per trajectory. A case the native core fails has no trajectories; both must fail it."""
    res = {"cases": 0, "trajectories": 0, "over": 0, "status_differs": 0, "failed_in_both": 0,
           "worst_of_bound": 0.0, "worst": None}
    if "results" not in got or "results" not in ref or len(got["results"]) != len(ref["results"]):
        res["error"] = str(got.get("run_error") or got.get("compile_error") or ref.get("run_error")
                           or ref.get("compile_error") or "result counts differ")[:1500]
        return res
    for g, r in zip(got["results"], ref["results"]):
        res["cases"] += 1
        if g["name"] != r["name"] or g["ok"] != r["ok"]:
            res["status_differs"] += 1
            continue
        if not r["ok"]:
            res["failed_in_both"] += 1
            continue
        for j in range(len(r["values"][0])):
            res["trajectories"] += 1
            a = [None if row[j] is None else float(row[j]) for row in g["values"]]
            b = [None if row[j] is None else float(row[j]) for row in r["values"]]
            if any(v is None or not math.isfinite(v) for v in a + b) or len(a) != len(b):
                res["over"] += 1
                continue
            bound = TOL_REL * max(map(abs, b)) + TOL_ABS
            of = max(abs(x - y) for x, y in zip(a, b)) / bound
            res["over"] += of > 1.0
            if of >= res["worst_of_bound"]:
                res["worst_of_bound"] = of
                res["worst"] = f"{r['name']} selection {j}"
    return res


def passed(c: dict) -> bool:
    return "error" not in c and c["over"] == 0 and c["status_differs"] == 0 and c["failed_in_both"] == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=Path, help="a G1 work directory: <mechanism>/job.json")
    ap.add_argument("--only", nargs="*", help="mechanisms of --draws")
    ap.add_argument("--skip", nargs="*", default=[], help="mechanisms of --draws left out (recorded)")
    ap.add_argument("--parallel", action="store_true", help="the engines of a job run side by side")
    ap.add_argument("--conformance", type=Path, help="directory of *.job.json")
    ap.add_argument("--lanes", default="2,4")
    ap.add_argument("--node", default="node")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "a2_wasm_parity")
    ap.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "a2_wasm_parity.json")
    args = ap.parse_args()
    lanes_list = [int(x) for x in args.lanes.split(",")]
    if not args.no_build:
        subprocess.run(["cargo", "build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run"],
                       cwd=ROOT, check=True)
        subprocess.run([str(ROOT / "crates" / "pkt-wasm" / "build.sh")], cwd=ROOT, check=True)
    jobs = []
    if args.conformance:
        jobs += [("conformance", p.name.removesuffix(".job.json"), p)
                 for p in sorted(args.conformance.glob("*.job.json"))]
    if args.draws:
        jobs += [("draws", p.parent.name, p) for p in sorted(args.draws.glob("*/job.json"))
                 if (not args.only or p.parent.name in args.only) and p.parent.name not in args.skip]
    if not jobs:
        ap.error("no jobs")
    args.work.mkdir(parents=True, exist_ok=True)
    wasm = {b: TARGET / "pkt-wasm" / f"pkg-{b}" / "pkt_wasm_bg.wasm" for b in ("simd128", "scalar")}
    record = {
        "gate": "ACCEPTANCE R: A2 wasm engine, first increment",
        "command": "python3 gates/a2_wasm_parity.py --draws <G1 work dir> --conformance <jobs dir>",
        "tolerance": {"rel_of_max": TOL_REL, "abs": TOL_ABS,
                      "rule": "max_t |wasm - native| <= rel_of_max * max_t |native| + abs"},
        "node": subprocess.run([args.node, "--version"], capture_output=True, text=True).stdout.strip(),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
        "loadavg_at_start": os.getloadavg(),
        "native_binary_sha256": sha(TARGET / "release" / "pktcore-run"),
        "wasm": {b: {"sha256": sha(p), "bytes": p.stat().st_size} for b, p in wasm.items()},
        "jobs": [],
    }
    kinds = [k for k, _, _ in jobs]
    record["job_counts"] = {k: kinds.count(k) for k in sorted(set(kinds))}
    record["skipped"], record["engines_side_by_side"] = args.skip, args.parallel
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for kind, name, job in jobs:
        for lanes in lanes_list:
            with ThreadPoolExecutor(len(ENGINES) if args.parallel else 1) as pool:
                done = list(pool.map(lambda e: run(e, job, lanes, args.work, args), ENGINES))
            results = {e: d[0] for e, d in zip(ENGINES, done)}
            times = {e: d[1] for e, d in zip(ENGINES, done)}
            row = {"set": kind, "name": name, "lanes": lanes,
                   "isa": {e: results[e].get("isa") for e in ENGINES},
                   "vs_native": {e: compare(results[e], results["native"]) for e in ("simd128", "scalar")},
                   "bits": {w: bit_equal(results[a], results[b]) for w, a, b in BIT_PAIRS},
                   "times_ms": times}
            row["ok"] = all(passed(c) for c in row["vs_native"].values())
            record["jobs"].append(row)
            worst = {e: c["worst_of_bound"] for e, c in row["vs_native"].items()}
            print(f"{kind:11} {name:34} lanes {lanes} {'pass' if row['ok'] else 'FAIL'}  of bound "
                  f"simd128 {worst['simd128']:.2e} scalar {worst['scalar']:.2e}  bits "
                  + " ".join(f"{w}={'y' if v else 'n'}" for w, v in row["bits"].items()), flush=True)
    rows = record["jobs"]
    record["worst_of_bound"] = {e: max(r["vs_native"][e]["worst_of_bound"] for r in rows)
                                for e in ("simd128", "scalar")}
    record["bits_equal_jobs"] = {w: f"{sum(r['bits'][w] for r in rows)}/{len(rows)}" for w, _, _ in BIT_PAIRS}
    record["total_process_ms"] = {f"{e} lanes {n}": round(sum(r["times_ms"][e]["process_ms"] for r in rows
                                                              if r["lanes"] == n), 1)
                                  for n in lanes_list for e in ENGINES}
    record["total_wasm_simulate_ms"] = {
        f"{e} lanes {n}": round(sum(r["times_ms"][e].get("simulate_ms", 0.0) for r in rows if r["lanes"] == n), 1)
        for n in lanes_list for e in ("simd128", "simd128p", "scalar")}
    # the two wasm builds must agree bit for bit where the portable native build agrees with the default one
    record["status"] = "pass" if all(r["ok"] and (r["bits"]["simd128_vs_scalar"] or not r["bits"]["native_vs_portable"])
                                     for r in rows) else "fail"
    record["wasm_kernels_bits"] = {
        "rule": "simd128 equals simd128p (portable kernels, same build and width) and scalar bit for bit, every job",
        "lanes": lanes_list,
        "status": "pass" if all(r["bits"]["simd128_vs_simd128p"] and r["bits"]["simd128_vs_scalar"] for r in rows)
        else "fail"}
    args.out.write_text(json.dumps(record, indent=1))
    print("A2 wasm parity:", record["status"], "worst of bound", record["worst_of_bound"],
          "bit-equal jobs", record["bits_equal_jobs"], "wasm kernels bits", record["wasm_kernels_bits"]["status"])
    return 0 if record["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
