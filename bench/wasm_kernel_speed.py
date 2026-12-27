"""Speed of the wasm simd128 tape kernels against the portable ones at the same width (ACCEPTANCE 2026-12-28, wasm
simd128 kernels for 4 or more lanes).

The G1 default-start jobs (``<draws>/<mechanism>/job.json``) run as gates/a2_wasm_parity.py runs them (Node,
crates/pkt-wasm/node/run.mjs, the simd128 build at ``--lanes``), once with the automatic kernel choice (``simd``) and
once with ``--portable`` (``portable``: the same build, the portable kernels), one process at a time, pinned to one
core (``taskset -c CORE``). Rounds alternate the order (simd first in odd rounds, portable first in even ones). Per
round and variant: the sum over the jobs of run.mjs's ``simulate_ms`` (inside the process, without Node's start, the
module load and the model compile) and of the process wall time. Reported: every round, the medians, the ratio
portable / simd of the medians, and whether every job's results are bit-equal between the variants.

Run: ``python3 bench/wasm_kernel_speed.py --draws DIR --pkg TARGET/pkt-wasm/pkg-simd128 --out runs/x.json``.
Python 3 standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=Path, required=True)
    ap.add_argument("--pkg", type=Path, required=True, help="the simd128 wasm-bindgen package directory")
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--core", default="24")
    ap.add_argument("--node", default="node")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "wasm_kernel_speed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    jobs = [p for p in sorted(args.draws.glob("*/job.json")) if p.parent.name not in args.skip]
    args.work.mkdir(parents=True, exist_ok=True)
    wasm = args.pkg / "pkt_wasm_bg.wasm"
    record = {"what": "wasm simd128 vs portable tape kernels, simd128 build, G1 default-start jobs",
              "command": "python3 bench/wasm_kernel_speed.py " + " ".join(
                  f"--{k} {v}" for k, v in (("lanes", args.lanes), ("rounds", args.rounds), ("core", args.core))),
              "host": os.uname().nodename, "lanes": args.lanes, "core": args.core,
              "node": subprocess.run([args.node, "--version"], capture_output=True, text=True).stdout.strip(),
              "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                         text=True).stdout.strip(),
              "wasm_sha256": hashlib.sha256(wasm.read_bytes()).hexdigest(),
              "jobs": [p.parent.name for p in jobs], "skipped": args.skip,
              "loadavg_at_start": os.getloadavg(), "rounds": []}
    outputs: dict[tuple[str, str], str] = {}
    isa = {}
    for k in range(args.rounds):
        order = ("simd", "portable") if k % 2 == 0 else ("portable", "simd")
        rnd = {"round": k + 1, "order": order, "loadavg": os.getloadavg()}
        for v in order:
            sim = wall = 0.0
            per_job = {}
            for job in jobs:
                out = args.work / f"{job.parent.name}.{v}.json"
                cmd = ["taskset", "-c", args.core, args.node, str(ROOT / "crates" / "pkt-wasm" / "node" / "run.mjs"),
                       str(args.pkg), str(job), "--lanes", str(args.lanes), "--out", str(out)]
                if v == "portable":
                    cmd.append("--portable")
                t0 = time.perf_counter()
                r = subprocess.run(cmd, capture_output=True, text=True)
                dt = 1e3 * (time.perf_counter() - t0)
                if r.returncode != 0:
                    raise SystemExit(f"{job}: {r.stderr[-1500:]}")
                t = json.loads(r.stderr.strip().splitlines()[-1])
                sim += t["simulate_ms"]
                wall += dt
                per_job[job.parent.name] = round(t["simulate_ms"], 1)
                res = json.loads(out.read_text())
                isa[v] = res["isa"]
                text = json.dumps(res["results"])
                prev = outputs.setdefault((job.parent.name, v), text)
                if prev != text:
                    raise SystemExit(f"{job} {v}: results differ between rounds")
            rnd[v] = {"simulate_ms": round(sim, 1), "process_ms": round(wall, 1), "per_job_simulate_ms": per_job}
            print(f"round {k + 1} {v:8} simulate {sim / 1e3:8.2f} s  process {wall / 1e3:8.2f} s", flush=True)
        record["rounds"].append(rnd)
    record["isa"] = isa
    med = {v: {m: statistics.median(r[v][m] for r in record["rounds"]) for m in ("simulate_ms", "process_ms")}
           for v in ("simd", "portable")}
    record["median"] = med
    record["ratio_portable_over_simd"] = {m: med["portable"][m] / med["simd"][m] for m in ("simulate_ms", "process_ms")}
    record["faster_pct"] = {m: 100.0 * (1.0 - med["simd"][m] / med["portable"][m]) for m in ("simulate_ms", "process_ms")}
    record["results_bit_equal"] = all(outputs[(j.parent.name, "simd")] == outputs[(j.parent.name, "portable")]
                                      for j in jobs)
    record["loadavg_at_end"] = os.getloadavg()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1))
    print("median", med, "simd faster by %", record["faster_pct"], "bit-equal", record["results_bit_equal"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
