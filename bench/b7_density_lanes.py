"""Timing of ``Problem.log_density`` by lane width (B7: the default of ``lanes``), one thread and several.

Per problem document: ``n`` points around the reference's best start (``x + 0.3 N(0, 1)``, seed 0, clipped into
the bounds), ``log_density`` for lanes 1, 2, 4, 8 at the fit's default simulation, ``reps`` repetitions, the
median and range of the wall time; one thread (pin the process, e.g. ``taskset -c 2``) and ``--threads``.

    taskset -c 2 python bench/b7_density_lanes.py --problems runs/problems --out runs/b7/lanes.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gates"))

import numpy as np  # noqa: E402

from b7_density import best_start  # noqa: E402
from phoskintime_core import _core  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=Path, default=ROOT / "runs" / "problems")
    ap.add_argument("--g3", nargs="*", default=["k1s10", "tgfb_net_small_k1", "tgfb_net_small_tf"])
    ap.add_argument("--points", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--threads", type=int, nargs="*", default=[1])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = []
    for name in a.g3:
        pfile = a.problems / f"{name}.problem.json"
        doc = json.loads(pfile.read_text())
        p = _core.Problem.from_file(pfile)
        lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
        x0 = np.clip(best_start(Path(doc["source"]["petab_v1"]).parents[1], list(p.parameter_ids)), lo, hi)
        xs = np.clip(x0 + 0.3 * np.random.default_rng(0).standard_normal((a.points, p.n_x)), lo, hi)
        for threads in a.threads:
            for lanes in (1, 2, 4, 8):
                p.log_density(xs[:8], lanes=lanes, threads=threads)  # warm up (JIT, caches)
                ts = []
                for _ in range(a.reps):
                    t = time.perf_counter()
                    p.log_density(xs, lanes=lanes, threads=threads)
                    ts.append(time.perf_counter() - t)
                rows.append({"dataset": name, "threads": threads, "lanes": lanes, "points": a.points,
                             "median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts)})
                print(json.dumps(rows[-1]), flush=True)
    out = {"what": "Problem.log_density wall time by lane width", "jit": _core.jit_enabled(),
           "machine": {"host": platform.node(), "cpus": os.cpu_count(), "load": os.getloadavg(),
                       "affinity": len(os.sched_getaffinity(0))}, "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
