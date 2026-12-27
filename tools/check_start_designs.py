#!/usr/bin/env python3
"""Statistical check of the start designs (ACCEPTANCE.md R, B5): per dimension, the design's marginal is uniform on its
scale. For each of 100 seeds a design of POINTS points is drawn and every dimension is tested by Kolmogorov-Smirnov
against the uniform on that scale at alpha = 0.01; the number of rejections of a dimension must lie in the 99% interval
of Binomial(100, 0.01). The same test runs on sbmlsim's designs, which checks the test.

    check_start_designs.py core    [--log] <petab v1 problem.yaml>    (an environment with phoskintime_core)
    check_start_designs.py sbmlsim [--log] <petab v2 problem.yaml>    (the reference environment)

The G2/G3 problems' parameters are all on the linear scale, where the log designs draw as the uniform ones; --log
tests the log scale too: for ``core`` on the invented decay problem of the Python tests (scales log, lin, log10; the
path is not read), for ``sbmlsim`` with every parameter of the loaded problem set, in memory only, to log10 and the
invented bounds [1e-4, 1e3].

Reads the problem in place and writes nothing but its counts, to stdout.
"""
import sys

import numpy as np
from scipy import stats

SEEDS, POINTS, ALPHA = 100, 100, 0.01
DESIGNS = ("loguniform_lhs", "loguniform", "uniform_lhs", "uniform")


def core(path, log):
    from phoskintime_core import _core
    if log:
        import json
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "tests"))
        from conftest import decay_document
        p = _core.Problem.from_json(json.dumps(decay_document()))
    else:
        p = _core.Problem.from_petab(path)
    lower, upper = p.bounds_linear
    scales = p.parameter_scales

    def draw(design, seed):
        rows = p.start_values(POINTS, sampling=design, seed=seed)
        return np.array([p.from_scale(r) for r in rows])

    return p.parameter_ids, lower, upper, scales, draw


def sbmlsim(path, log):
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from sbmlsim.fit.options import SamplingType
    p, settings = load_sbmlsim(path)
    if log:
        for q in p.parameters:
            q.lower_bound, q.upper_bound, q.start_value = 1e-4, 1e3, 1.0
            q.scale = type(q.scale)["LOG10"]
    p.initialize(settings)
    lower, upper = (np.array(b, dtype=float) for b in zip(*((q.lower_bound, q.upper_bound) for q in p.parameters)))
    scales = [str(getattr(q.scale, "name", q.scale)).lower() for q in p.parameters]

    def draw(design, seed):
        return np.array(p.start_values(POINTS, sampling=SamplingType[design.upper()], seed=seed))

    return [q.pid for q in p.parameters], lower, upper, scales, draw


def main():
    log = "--log" in sys.argv
    engine, path = [a for a in sys.argv[1:] if a != "--log"]
    ids, lower, upper, scales, draw = {"core": core, "sbmlsim": sbmlsim}[engine](path, log)
    low, high = stats.binom.interval(0.99, SEEDS, ALPHA)
    low, high = int(low), int(high)
    finite = [j for j in range(len(ids)) if np.isfinite(lower[j]) and np.isfinite(upper[j]) and upper[j] > lower[j]]
    print(f"engine {engine}: {len(ids)} parameters, {len(finite)} with a finite range, scales "
          f"{ {s: scales.count(s) for s in set(scales)} }, {SEEDS} seeds of {POINTS} points, "
          f"rejections allowed [{low}, {high}]")
    failed_total = 0
    for design in DESIGNS:
        rejections = np.zeros(len(ids), dtype=int)
        outside = 0
        for seed in range(SEEDS):
            x = draw(design, seed)
            outside += int(((x < lower * (1 - 1e-12 * np.sign(lower))) | (x > upper * (1 + 1e-12 * np.sign(upper)))).sum())
            for j in finite:
                lo, hi, v = lower[j], upper[j], x[:, j]
                if design.startswith("log") and scales[j] not in ("lin", "linear"):
                    lo, hi = np.log(lo if lo > 0 else 1e-10), np.log(hi)
                    v = np.log(v)
                u = (v - lo) / (hi - lo)
                rejections[j] += stats.kstest(u, "uniform").pvalue < ALPHA
        r = rejections[finite]
        bad = [(ids[j], int(rejections[j])) for j in finite if not low <= rejections[j] <= high]
        failed_total += len(bad)
        print(f"  {design}: {len(finite)} dimensions, {int(r.sum())} rejections of {SEEDS * len(finite)} tests, per "
              f"dimension min {r.min()} max {r.max()}, outside the interval {len(bad)} {bad[:8]}, points outside the "
              f"bounds {outside}")
    print(f"dimensions outside the interval, all designs: {failed_total}")
    return 1 if failed_total else 0


if __name__ == "__main__":
    sys.exit(main())
