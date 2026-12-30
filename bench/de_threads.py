"""Wall time of one differential evolution (``de_threads`` 1 against several) on cascade24 (24 parameters) and the
same cascade with 34 units (102 parameters), both invented (gates/de_gate.py). Also the trajectory is compared bit
for bit. Pin the process (``taskset -c 0-11``). Usage: python bench/de_threads.py [threads] [repeats]."""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gates"))
import de_gate as gate  # noqa: E402

from phoskintime_core import _core  # noqa: E402


def cascade(units: int):
    """gates/de_gate.py's cascade24 with ``units`` units (3 parameters each)."""
    import math

    species = {f"X{i}": 0.0 for i in range(1, units + 1)}
    truth, bounds = {}, {}
    for i in range(1, units + 1):
        for name, base, step in (("a", 0.2, 0.31), ("d", -0.3, 0.23), ("K", -0.5, 0.41)):
            truth[f"{name}{i}"] = 10.0 ** (base + 0.4 * math.sin(step * 7 * i))
            bounds[f"{name}{i}"] = (1e-2, 10.0)
    reactions = []
    for i in range(1, units + 1):
        x = gate._ci(f"X{i}")
        rest = gate._apply("minus", "<cn>1</cn>", x)
        upstream = gate._ci(f"X{i - 1}") if i > 1 else "<cn>1</cn>"
        up = gate._apply("divide", gate._apply("times", gate._ci(f"a{i}"), upstream, rest),
                         gate._apply("plus", gate._ci(f"K{i}"), rest))
        reactions.append((f"u{i}", [], [f"X{i}"], up))
        reactions.append((f"w{i}", [f"X{i}"], [], gate._apply("times", gate._ci(f"d{i}"), x)))

    def rhs(_, s, p):
        out = np.empty(units)
        for i in range(units):
            upstream = s[i - 1] if i else 1.0
            out[i] = p[f"a{i + 1}"] * upstream * (1 - s[i]) / (p[f"K{i + 1}"] + 1 - s[i]) - p[f"d{i + 1}"] * s[i]
        return out

    return species, truth, bounds, reactions, rhs, [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0]


def main() -> None:
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    # the large problem stops at a generation cap without a polish, so that the time is the populations'
    cases = (("cascade24", gate.cascade24, {}),
             ("cascade102", lambda: cascade(34), {"de_max_generations": 30, "de_polish": False}))
    with tempfile.TemporaryDirectory() as tmp:
        for name, make, options in cases:
            problem = _core.Problem.from_petab(gate.write_problem(name, make, Path(tmp) / name))
            x0 = np.zeros(problem.n_x)
            seconds, keys = {1: [], threads: []}, set()
            for _ in range(repeats):
                for t in (1, threads):
                    load = os.getloadavg()
                    start = time.perf_counter()
                    r = problem.fit_start(x0, optimizer="de", de_seed=1, de_threads=t, **options)
                    seconds[t].append(time.perf_counter() - start)
                    keys.add((r["x"].tobytes(), r["cost"], r["residual_evals"], r["jacobian_evals"], r["status"]))
                    print(f"{name} threads={t} {seconds[t][-1]:.3f} s load={load[0]:.1f}", flush=True)
            one, many = (statistics.median(seconds[t]) for t in (1, threads))
            print(json.dumps({"problem": name, "parameters": problem.n_x, "evals": r["residual_evals"],
                              "status": r["status"], "median_1": one, f"median_{threads}": many,
                              "speedup": one / many, "same_bits": len(keys) == 1}), flush=True)


if __name__ == "__main__":
    main()
