#!/usr/bin/env python3
"""Run a command a few times pinned to one CPU; report the median wall time, the peak RSS and the last JSON line.

    python3 bench/scale_run.py --cpu 6 --reps 3 --out runs/scale/s30_eval.json -- \
        target-scale/release/pktcore-fit eval runs/scale/s30.json

The child's RSS is polled (every 0.1 s, from /proc) and the child is killed past ``--max-rss-gib`` (default 16);
the kill is reported, not retried. Peak RSS is the kernel's ``ru_maxrss`` of the child. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time


def rss_kib(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def once(cmd: list[str], cpu: str, cap_kib: int, timeout: float) -> dict:
    t0 = time.perf_counter()
    p = subprocess.Popen(["taskset", "-c", cpu, *cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    killed = None
    out_chunks: list[str] = []
    # stdout can be large (fit rows): read it on a thread-free loop via communicate with a short timeout
    while True:
        try:
            out, err = p.communicate(timeout=0.1)
            out_chunks.append(out)
            break
        except subprocess.TimeoutExpired:
            if rss_kib(p.pid) > cap_kib:
                killed = f"RSS above {cap_kib // (1024 * 1024)} GiB"
            elif time.perf_counter() - t0 > timeout:
                killed = f"wall above {timeout} s"
            if killed:
                p.kill()
                out, err = p.communicate()
                out_chunks.append(out)
                break
    wall = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    out = "".join(out_chunks)
    js = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    return {"wall": wall, "rc": p.returncode, "killed": killed, "maxrss_kib_children": ru.ru_maxrss,
            "stderr_tail": err[-2000:] if err else "", "json": js}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", default="6")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--max-rss-gib", type=float, default=16.0)
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    runs = []
    for _ in range(a.reps):
        r = once(cmd, a.cpu, int(a.max_rss_gib * 1024 * 1024), a.timeout)
        runs.append(r)
        if r["killed"] or r["rc"] != 0:
            break
    # ru_maxrss of RUSAGE_CHILDREN is the largest over the children so far: the peak of the runs
    res = {"cmd": cmd, "cpu": a.cpu, "reps": len(runs), "walls": [r["wall"] for r in runs],
           "median_wall": statistics.median(r["wall"] for r in runs), "peak_rss_mib": runs[-1]["maxrss_kib_children"] / 1024,
           "rc": [r["rc"] for r in runs], "killed": [r["killed"] for r in runs if r["killed"]],
           "stderr_tail": runs[-1]["stderr_tail"], "json": [r["json"] for r in runs]}
    with open(a.out, "w") as f:
        json.dump(res, f)
    print(json.dumps({k: res[k] for k in ("median_wall", "walls", "peak_rss_mib", "rc", "killed")}))
    return 0 if not res["killed"] and all(c == 0 for c in res["rc"]) else 1


if __name__ == "__main__":
    sys.exit(main())
