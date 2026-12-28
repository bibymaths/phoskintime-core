"""B7 E (ACCEPTANCE.md "B7 Laplace, empirical Bayes, batched density"): ``Problem.log_density(xs)`` equals
``Problem.evaluate`` of each point alone, bit for bit, for any thread count and lane width; a failed point gives
-inf, the others are unaffected. On the G3 problem documents (and the invented ones of ``python/tests/test_b7.py``,
which run in pytest).

Points per data set: the reference's best start (``optimization/sbmlsim_runs``, ``metadata.json``
``best_start_id``) and ``n - 1`` points around it, ``x + 0.3 N(0, 1)`` per component (seed 0), clipped into the
bounds, and two points outside the bounds; ``n = 29`` (not a multiple of any lane width). Each is evaluated alone
(``evaluate``: ``-nll``, -inf where it raises ``SolveFailedError``), then ``log_density`` for lanes 0 (automatic), 1, 2, 4, 8 and
threads 1, 4, 12 at the fit's default simulation (KenCarp5, rtol 1e-8, atol 1e-10, per-lane step control). A
point outside the bounds must be -inf. Timing (indicative, the machine shared): the seconds of each call.

    python gates/b7_density.py --problems runs/problems --out gates/results/b7_density.json

The result file holds counts, outcomes and seconds: no measurements or parameter values.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np  # noqa: E402

from phoskintime_core import _core  # noqa: E402

G3 = ["k1s10", "k1s10_combinatorial", "k1s10_sequential", "k1s10_saturation", "tgfb_net_small_k1",
      "tgfb_net_small_k1_combinatorial", "tgfb_net_small_k1_sequential", "tgfb_net_small_k1_saturation",
      "tgfb_net_small_tf"]
LANES = (0, 1, 2, 4, 8)  # 0: the automatic choice
THREADS = (1, 4, 12)


def best_start(run: Path, ids: list[str]) -> np.ndarray:
    best = int(json.loads((run / "metadata.json").read_text())["multistart"]["best_start_id"])
    v = json.loads((run / "optimization" / "sbmlsim_runs" / f"PetabExperiment_run_{best}.json").read_text())
    pids = [q["pid"] for q in v["parameters"]]
    x = dict(zip(pids, map(float, v["fits"][0]["x"])))
    return np.array([x[i] for i in ids])


def bits(v) -> list[str]:
    return [float(a).hex() for a in np.asarray(v, dtype=float)]


def case(name: str, problems: Path, n: int) -> dict:
    pfile = problems / f"{name}.problem.json"
    doc = json.loads(pfile.read_text())
    run = Path(doc["source"]["petab_v1"]).parents[1]
    p = _core.Problem.from_file(pfile)
    lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
    x0 = np.clip(best_start(run, list(p.parameter_ids)), lo, hi)  # sbmlsim's x is on the same (lin / log) scales
    rng = np.random.default_rng(0)
    xs = np.clip(x0 + 0.3 * rng.standard_normal((n - 3, p.n_x)), lo, hi)
    out1, out2 = x0.copy(), x0.copy()
    out1[0] = hi[0] + 1.0
    out2[-1] = lo[-1] - 1.0
    xs = np.vstack([x0, xs, out1, out2])
    t = time.perf_counter()
    want = []
    for x in xs:
        try:
            v = -p.evaluate(x)["nll"]
        except _core.SolveFailedError:
            v = -np.inf
        want.append(v if np.isfinite(v) else -np.inf)
    want = np.asarray(want)
    inside = np.all((xs >= lo) & (xs <= hi), axis=1)
    want_b = bits(np.where(inside, want, -np.inf))
    row = {"dataset": name, "n_x": p.n_x, "points": int(n), "outside_bounds": int((~inside).sum()),
           "failed_alone": int(np.sum(np.isneginf(want) & inside)), "seconds_alone": round(time.perf_counter() - t, 3),
           "calls": []}
    ok = True
    for lanes in LANES:
        for threads in THREADS:
            t = time.perf_counter()
            got = p.log_density(xs, lanes=lanes, threads=threads, step_control="per_lane")
            sec = time.perf_counter() - t
            same = bits(got) == want_b
            ok &= same
            row["calls"].append({"lanes": lanes, "threads": threads, "bits_equal": same, "seconds": round(sec, 3),
                                 "n_differ": int(sum(a != b for a, b in zip(bits(got), want_b)))})
    row["outcome"] = "pass" if ok else "fail"
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=Path, default=ROOT / "runs" / "problems")
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", type=int, default=29)
    ap.add_argument("--g3", nargs="*", default=G3)
    a = ap.parse_args(argv)
    rows = []
    for name in a.g3:
        r = case(name, a.problems, a.points)
        rows.append(r)
        print(f"{name:34s} {r['outcome']} failed alone {r['failed_alone']}  " + " ".join(
            f"{c['lanes']}x{c['threads']}:{c['seconds']:.2f}s" for c in r["calls"]), flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
    status = "pass" if rows and all(r["outcome"] == "pass" for r in rows) else "fail"
    out = {"gate": "B7 E (batched log density, bits of evaluate alone)", "status": status,
           "command": " ".join(["python gates/b7_density.py"] + (argv or sys.argv[1:])),
           "commit": commit + (" (dirty)" if dirty else ""), "jit": _core.jit_enabled(),
           "simulation": "the fit's default (KenCarp5, rtol 1e-8, atol 1e-10, step_control per_lane)",
           "machine": {"host": platform.node(), "cpus": os.cpu_count(), "load": os.getloadavg()},
           "rows": rows}
    Path(a.out).write_text((json.dumps(out, indent=1) + "\n").replace(str(ROOT) + "/", ""))
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
