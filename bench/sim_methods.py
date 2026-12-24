"""Simulation time per method on the G1 jobs (default start and steady_state_all): which method suits simulations.

Each job is a G1 batch (`runs/<work>/<mechanism>/job.json`: the 101 draws of one mechanism, 4 lanes), run by
`target/release/pktcore-run` with `"method"` set. The methods run interleaved, `--runs` rounds, the order rotated
each round, so a drift in the machine's load reaches every method alike. Per (job, method): the wall times (median,
min, max), the largest resident set (`ru_maxrss` of the child), the steps and the lanes solved. Accuracy is not
measured here: that is G1 with `gates/g1_random.py --method`.

Not G4 (that compares fits with the SciPy baseline): a comparison of the core's own methods. The machine, its load
before and after, the commit and the binary's sha256 are recorded.

    python3 bench/sim_methods.py --work runs/g1_074 runs/g1_074_steady_v2 --out runs/bench/sim_methods.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_RUN = ROOT / "target" / "release" / "pktcore-run"


def run_once(job_text: str) -> tuple[float, int, dict]:
    """Wall seconds, max RSS (KiB, the child's own ru_maxrss), parsed output of one pktcore-run."""
    t = time.perf_counter()
    p = subprocess.Popen([str(CORE_RUN)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True)
    p.stdin.write(job_text)
    p.stdin.close()
    out = p.stdout.read()
    _, status, ru = os.wait4(p.pid, 0)  # reap it here (not via Popen) to get its own rusage
    p.returncode = os.waitstatus_to_exitcode(status)
    wall = time.perf_counter() - t
    if p.returncode != 0:
        raise RuntimeError(f"pktcore-run exited {p.returncode}")
    return wall, ru.ru_maxrss, json.loads(out)


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", nargs="+", default=[str(ROOT / "runs" / "g1_074")])
    ap.add_argument("--methods", nargs="+", default=["sdirk4", "kencarp5", "bdf"])
    ap.add_argument("--runs", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "runs" / "bench" / "sim_methods.json"))
    args = ap.parse_args()
    subprocess.run(["cargo", "build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run"], cwd=ROOT, check=True)
    jobs = []
    for w in args.work:
        for jp in sorted(Path(w).glob("*/job.json")):
            job = json.loads(jp.read_text())
            if len(job.get("cases", [])) < 2:  # not batched: job.json holds only the last draw
                continue
            jobs.append((f"{Path(w).name}/{jp.parent.name}", job))
    machine = {"cpu": cpu_model(), "cpus": os.cpu_count(), "load_before": os.getloadavg(), "host_os": platform.platform()}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    rows = []
    for name, job in jobs:
        texts = {m: json.dumps(dict(job, method=m)) for m in args.methods}
        rec = {m: {"wall": [], "rss_kib": []} for m in args.methods}
        for k in range(args.runs):
            order = args.methods[k % len(args.methods):] + args.methods[:k % len(args.methods)]
            for m in order:
                wall, rss, out = run_once(texts[m])
                rec[m]["wall"].append(wall)
                rec[m]["rss_kib"].append(rss)
                res = out.get("results", [])
                rec[m]["ok"] = sum(1 for r in res if r.get("ok"))
                rec[m]["cases"] = len(res)
                rec[m]["steps_median"] = statistics.median([r.get("steps", 0) for r in res if r.get("ok")] or [0])
        row = {"job": name}
        for m in args.methods:
            r = rec[m]
            row[m] = {"wall_median": statistics.median(r["wall"]), "wall_min": min(r["wall"]), "wall_max": max(r["wall"]),
                      "max_rss_kib": max(r["rss_kib"]), "ok": r["ok"], "cases": r["cases"],
                      "steps_median": r["steps_median"], "runs": len(r["wall"])}
        rows.append(row)
        print(f"{name:42} " + " | ".join(
            f"{m} {row[m]['wall_median']:.3f}s [{row[m]['wall_min']:.3f}-{row[m]['wall_max']:.3f}] "
            f"ok {row[m]['ok']}/{row[m]['cases']}" for m in args.methods), flush=True)
    machine["load_after"] = os.getloadavg()
    def rel(w: str) -> str:  # no local paths outside the repository in the record
        r = Path(w).resolve()
        return r.relative_to(ROOT).as_posix() if r.is_relative_to(ROOT) else Path(w).name

    doc = {"command": "python3 bench/sim_methods.py --work " + " ".join(rel(w) for w in args.work)
               + f" --methods {' '.join(args.methods)} --runs {args.runs}",
           "commit": commit, "core_binary_sha256": hashlib.sha256(CORE_RUN.read_bytes()).hexdigest(),
           "machine": machine, "rows": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
