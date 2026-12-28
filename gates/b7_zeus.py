"""B7 S (ACCEPTANCE.md "B7 Laplace, empirical Bayes, batched density"): MCMC means from zeus using the batched
density within 2 Monte-Carlo standard errors of zeus using the per-point density (the G3 rule).

- Per-point density (the reference path, as PhosKinTime's ``LogPosterior`` evaluates one walker at a time):
  ``-Problem.evaluate(x)["nll"]``, -inf outside the bounds, where ``SolveFailedError`` is raised or the value is not
  finite; zeus ``vectorize=False``.
- Batched density: ``phoskintime_core.posterior.LogDensity(problem, threads=T)`` (``Problem.log_density``: lanes
  and threads); zeus ``vectorize=True``.
- Both chains: the same zeus version and settings (``DifferentialMove``, ``mu=1e3`` as PhosKinTime's first segment,
  light mode off), the same walkers' start (``start``: a ball around the optimum x̂ of the core's fit (invented) or
  the reference's best start (G3), seed 1) and the same seed of NumPy's global stream (zeus draws from it).
- Means after ``burn`` steps; the Monte-Carlo standard error of a component is ``sd / sqrt(n_eff)``, ``n_eff =
  steps × walkers / τ`` with τ zeus's ``AutoCorrTime`` of that component (at least 1). Pass: every component of every
  problem has ``|mean_batched - mean_per_point| <= 2 MCSE_per_point``. Also reported: whether the two chains are
  identical bit for bit (they are when every density value is, and zeus draws the same numbers), and the wall time
  of each run (indicative: a shared machine).

Problems: invented ones (``gates/b7_independent.py``: one whose noise varies with x, one with a multivariate-normal
prior), and, with ``--g3``, G3 problem documents (``--problems``), started from the reference's best start.

    /path/to/python-with-zeus gates/b7_zeus.py --out gates/results/b7_zeus.json [--g3 k1s10] [--threads 12]

The result file holds counts, fractions, times and versions: no measurements, parameter values or draws.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gates"))

import numpy as np  # noqa: E402
import zeus  # noqa: E402

import b7_independent as ind  # noqa: E402
from phoskintime_core import _core  # noqa: E402
from phoskintime_core.posterior import LogDensity  # noqa: E402


class PerPoint:
    """The per-point density (module docs)."""

    def __init__(self, p):
        self.p = p
        self.lo, self.hi = (np.asarray(b, dtype=float) for b in p.bounds)

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(x)) or np.any(x < self.lo) or np.any(x > self.hi):
            return -np.inf
        try:
            v = -self.p.evaluate(x)["nll"]
        except _core.SolveFailedError:
            return -np.inf
        return v if np.isfinite(v) else -np.inf


def start(p, x_hat, nwalkers, seed=1):
    """Walkers around x̂: x̂ + w z, z ~ N(0, 1) per component, w = min(sd of the core's Laplace approximation,
    1 % of the bounds' width) (a prior-dominated sd may exceed the bounds); a component outside its bounds is drawn
    again."""
    cov = np.asarray(p.laplace(x_hat)["covariance"])
    lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
    w = np.minimum(np.sqrt(np.diag(cov)), 0.01 * (hi - lo))
    rng = np.random.default_rng(seed)
    out = np.empty((nwalkers, x_hat.size))
    for k in range(nwalkers):
        z = x_hat + w * rng.standard_normal(x_hat.size)
        bad = (z < lo) | (z > hi)
        while bad.any():
            z[bad] = x_hat[bad] + w[bad] * rng.standard_normal(int(bad.sum()))
            bad = (z < lo) | (z > hi)
        out[k] = z
    return out


def run(f, vectorize, x0, steps, seed):
    np.random.seed(seed)
    random.seed(seed)
    s = zeus.EnsembleSampler(x0.shape[0], x0.shape[1], f, vectorize=vectorize, moves=[zeus.moves.DifferentialMove()],
                             mu=1e3, verbose=False, light_mode=False)
    t = time.perf_counter()
    s.run_mcmc(x0, steps, progress=False)
    return s, time.perf_counter() - t


def case(name, p, x_hat, *, steps, burn, threads, nwalkers=None):
    nw = nwalkers or max(2 * p.n_x + 2, 16)
    x0 = start(p, x_hat, nw)
    s_ref, t_ref = run(PerPoint(p), False, x0, steps, 7)
    s_bat, t_bat = run(LogDensity(p, threads=threads), True, x0, steps, 7)
    c_ref = s_ref.get_chain(discard=burn)
    c_bat = s_bat.get_chain(discard=burn)
    identical = c_ref.shape == c_bat.shape and np.array_equal(c_ref, c_bat) and np.array_equal(
        s_ref.get_log_prob(), s_bat.get_log_prob())
    tau = np.maximum(np.atleast_1d(zeus.AutoCorrTime(c_ref)), 1.0)
    n_eff = c_ref.shape[0] * c_ref.shape[1] / tau
    flat_ref, flat_bat = c_ref.reshape(-1, p.n_x), c_bat.reshape(-1, p.n_x)
    mcse = flat_ref.std(axis=0, ddof=1) / np.sqrt(n_eff)
    diff = np.abs(flat_bat.mean(axis=0) - flat_ref.mean(axis=0))
    frac = np.where(diff == 0.0, 0.0, diff / (2.0 * mcse))
    return {"problem": name, "n_x": p.n_x, "walkers": nw, "steps": steps, "burn": burn,
            "identical_chains": bool(identical), "worst_fraction_of_2_mcse": float(frac.max()),
            "n_fail": int(np.sum(frac > 1.0)), "tau_min": float(tau.min()), "tau_max": float(tau.max()),
            "seconds_per_point": round(t_ref, 2), "seconds_batched": round(t_bat, 2), "threads": threads,
            "outcome": "pass" if np.all(frac <= 1.0) else "fail"}


def invented_cases():
    out = []
    for name, doc, x in (ind.noise_problems(_core)[1], ind.mvn_problems(_core)[0]):
        p = _core.Problem.from_json(json.dumps(doc))
        r = p.fit_start(x, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        out.append((name, p, np.asarray(r["x"], dtype=float)))
    return out


def g3_cases(names, problems):
    out = []
    for name in names:
        pfile = problems / f"{name}.problem.json"
        doc = json.loads(pfile.read_text())
        runp = Path(doc["source"]["petab_v1"]).parents[1]
        p = _core.Problem.from_file(pfile)
        best = int(json.loads((runp / "metadata.json").read_text())["multistart"]["best_start_id"])
        v = json.loads((runp / "optimization" / "sbmlsim_runs" / f"PetabExperiment_run_{best}.json").read_text())
        x = dict(zip([q["pid"] for q in v["parameters"]], map(float, v["fits"][0]["x"])))
        lo, hi = (np.asarray(b, dtype=float) for b in p.bounds)
        x0 = np.clip(np.array([x[i] for i in p.parameter_ids]), lo, hi)
        out.append((name, p, x0))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--burn", type=int, default=1000)
    ap.add_argument("--g3", nargs="*", default=[])
    ap.add_argument("--g3-steps", type=int, default=600)
    ap.add_argument("--g3-burn", type=int, default=200)
    ap.add_argument("--problems", type=Path, default=ROOT / "runs" / "problems")
    a = ap.parse_args(argv)
    rows = []
    for name, p, x in invented_cases():
        rows.append(case(name, p, x, steps=a.steps, burn=a.burn, threads=a.threads))
        print(json.dumps(rows[-1]), flush=True)
    for name, p, x in g3_cases(a.g3, a.problems):
        rows.append(case(name, p, x, steps=a.g3_steps, burn=a.g3_burn, threads=a.threads))
        print(json.dumps(rows[-1]), flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
    status = "pass" if rows and all(r["outcome"] == "pass" for r in rows) else "fail"
    out = {"gate": "B7 S (zeus means, batched vs per-point density)", "status": status,
           "command": " ".join(["python gates/b7_zeus.py"] + (argv or sys.argv[1:])),
           "commit": commit + (" (dirty)" if dirty else ""),
           "rule": "every component: |mean_batched - mean_per_point| <= 2 MCSE of the per-point chain",
           "versions": {"zeus": zeus.__version__, "numpy": np.__version__, "python": platform.python_version(),
                        "core": _core.__version__},
           "machine": {"host": platform.node(), "cpus": os.cpu_count(), "load": os.getloadavg()},
           "rows": rows}
    Path(a.out).write_text((json.dumps(out, indent=1) + "\n").replace(str(ROOT) + "/", ""))
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
