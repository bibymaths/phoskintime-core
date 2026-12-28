"""B7 N on the G3 data sets, diagnostics (not a gate; ``gates/b7_laplace.py`` is the gate): where the core's Laplace
covariance and the references differ, and why.

Per data set, at the θ of ``gates/b7_laplace.py`` (the reference's best start), H = the exact prior Hessian
(``b7_independent.prior_hessian`` of the core's document: 1/sd² for PhosKinTime's linear normal priors):

- ``core``: the core's ``laplace`` at rtol = atol = 1e-10 (the gate's), and at 1e-12 (its own convergence);
- ``independent``: ``b7_independent.fisher_reference`` (Richardson central differences of the residuals and σ)
  with simulations at rtol = atol = 1e-12, plus H; the Richardson error estimate of every column recorded;
- ``sbmlsim``: ``fisher_information`` at rtol = atol = 1e-10 as PhosKinTime calls it (``auto``: its forward
  sensitivities), with ``require_sensitivities``, and with central differences at its default step
  (cbrt(rtol)) and at 10x and 0.1x of it; each plus H.

For each pair: the entrywise comparison of the covariances at 1e-4 (``b7_independent.compare``), the Fisher
difference (largest |ΔF| / largest |F|), the failing entries' kind (diagonal or not) and the largest
|correlation| among them, and ΔC predicted by first-order perturbation (C ΔF C) against the actual difference.

    .ref-env-074/bin/python -I gates/b7_laplace_diag.py --problems runs/problems --out runs/b7/laplace_diag.json

Output: fractions, counts and seconds; no measurements or parameter values.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gates"))

import numpy as np  # noqa: E402

import b7_independent as ind  # noqa: E402
from b7_laplace import G3  # noqa: E402
from phoskintime_core import _core  # noqa: E402

TOL = 1e-4


def richardson_err(f, x, k, tol=1e-11, h0=1e-2):
    """``b7_independent.richardson`` returning (derivative, error estimate), never raising."""
    def d(h):
        a, b = x.copy(), x.copy()
        a[k] += h
        b[k] -= h
        return (f(a) - f(b)) / (2.0 * h)

    h, dh = h0, d(h0)
    prev, best, best_err = None, None, math.inf
    for _ in range(16):
        dh2 = d(h / 2.0)
        r = (4.0 * dh2 - dh) / 3.0
        if prev is not None:
            scale = max(1.0, float(np.max(np.abs(r))))
            err = float(np.max(np.abs(r - prev))) / scale
            if err < best_err:
                best, best_err = r, err
            if err <= tol or err > 4.0 * best_err:
                break
        prev, h, dh = r, h / 2.0, dh2
    return best, best_err


def fisher_independent(p, x, sim):
    nm = p.n_measurements
    e = p.evaluate(x, **sim)
    r = np.asarray(e["residuals"], dtype=float)[:nm]
    s = np.asarray(e["sigma"], dtype=float)
    cols, scols, errs = [], [], []
    for k in range(x.size):
        c, er = richardson_err(lambda v: np.asarray(p.evaluate(v, **sim)["residuals"], dtype=float)[:nm], x, k)
        cs, ers = richardson_err(lambda v: np.asarray(p.evaluate(v, **sim)["sigma"], dtype=float), x, k)
        cols.append(c)
        scols.append(cs)
        errs.append(max(er, ers))
    dr, ds = np.column_stack(cols), np.column_stack(scols)
    ell = ds / s[:, None]
    m = dr + r[:, None] * ell
    return m.T @ m + 2.0 * ell.T @ ell, errs


def pair(c_core, f_core, c_ref, f_ref):
    c = ind.compare(c_core, c_ref, TOL)
    d = np.abs(c_core - c_ref)
    frac = np.where(d == 0.0, 0.0, d / (TOL * np.abs(c_ref)))
    fail = frac > 1.0
    sd = np.sqrt(np.diag(c_ref))
    rho = np.abs(c_ref) / np.outer(sd, sd)
    pred = c_ref @ (f_ref - f_core) @ c_ref  # C_core - C_ref to first order: C (F_ref - F_core) C
    out = {"worst_fraction": c["worst"], "n_fail": c["n_fail"], "n": c["n"],
           "fisher_diff_rel_to_max": float(np.max(np.abs(f_core - f_ref)) / np.max(np.abs(f_ref))),
           "n_fail_diagonal": int(np.sum(np.diag(fail))),
           "worst_sd_rel": float(np.max(np.abs(np.sqrt(np.diag(c_core)) / sd - 1.0))),
           "worst_diff_rel_to_sd_product": float(np.max(d / np.outer(sd, sd)))}
    if fail.any():
        out["max_abs_correlation_failing"] = float(rho[fail].max())
        out["median_abs_correlation_failing"] = float(np.median(rho[fail]))
        out["min_abs_correlation_passing"] = float(rho[~fail].min()) if (~fail).any() else None
        i = np.unravel_index(int(np.argmax(frac)), frac.shape)
        out["worst_entry_correlation"] = float(rho[i])
    act = c_core - c_ref
    out["first_order_explains"] = float(np.max(np.abs(act - pred)) / max(np.max(np.abs(act)), 1e-300))
    return out


def one(name, problems, work, threads):
    pfile = problems / f"{name}.problem.json"
    doc = json.loads(pfile.read_text())
    src = Path(doc["source"]["petab_v1"]).parents[1]
    run = work / f"ref_{src.name}"
    if not run.exists():
        shutil.copytree(src, run, ignore=shutil.ignore_patterns("*.png", "*.pdf", "*.zip", "*.tar.gz"))
    conf = run / "study" / "config.toml"
    if conf.exists():
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from phoskintime.networkmodel.fit import fit_sbmlsim as fs
    from sbmlsim.fit.fisher import default_step, fisher_information
    from sbmlsim.fit.options import ObjectiveType
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.result import OptimizationResult

    def fresh():
        q, s = load_sbmlsim(run / fs.PETAB_V2 / "problem.yaml")
        return q, replace(s, objective=ObjectiveType.POSTERIOR, relative_tolerance=1e-10, absolute_tolerance=1e-10)

    fits = OptimizationResult.from_directory(run / fs.RUNS_DIR).df_fits
    best_id = int(json.loads((run / "metadata.json").read_text())["multistart"]["best_start_id"])
    best = fits[fits["run"] == best_id].iloc[0]
    q, s = fresh()
    pids = [a.pid for a in q.parameters]
    ps = ParameterSet(sid=f"run_{best_id}", values={pid: float(best[pid]) for pid in pids})
    p = _core.Problem.from_file(pfile)
    ids = list(p.parameter_ids)
    x = np.asarray(p.to_scale([float(best[i]) for i in ids]), dtype=float)
    h = ind.prior_hessian(doc, x)
    row = {"dataset": name, "n_x": p.n_x}

    lap = p.laplace(x, rtol=1e-10, atol=1e-10)
    f_core = np.asarray(lap["fisher"], dtype=float)
    c_core = np.asarray(lap["covariance"], dtype=float)
    row["core_prior_hessian_vs_exact"] = float(np.max(np.abs(np.asarray(lap["precision"]) - f_core - h))
                                               / np.max(np.abs(h)))
    row["precision_condition"] = float(np.linalg.cond(f_core + h))
    lap12 = p.laplace(x, rtol=1e-12, atol=1e-12)
    row["core_1e-10_vs_core_1e-12"] = pair(c_core, f_core, np.asarray(lap12["covariance"]), np.asarray(lap12["fisher"]))

    t = time.perf_counter()
    f_ind, errs = fisher_independent(p, x, {"rtol": 1e-12, "atol": 1e-12})
    row["independent_seconds"] = round(time.perf_counter() - t, 1)
    row["independent_richardson_err_max"] = float(max(errs))
    row["independent_richardson_err_median"] = float(np.median(errs))
    row["core_vs_independent"] = pair(c_core, f_core, np.linalg.inv(f_ind + h), f_ind)
    row["core_1e-12_vs_independent"] = pair(np.asarray(lap12["covariance"]), np.asarray(lap12["fisher"]),
                                            np.linalg.inv(f_ind + h), f_ind)

    order = None
    step0 = default_step(1e-10)
    variants = [("auto", {}), ("sensitivities", {"require_sensitivities": True}), ("cd_default_step", {"step": step0}),
                ("cd_10x_step", {"step": 10 * step0}), ("cd_0.1x_step", {"step": 0.1 * step0})]
    for label, kw in variants:
        q, s = fresh()
        try:
            fi = fisher_information(q, s, ps, rank_tolerance=1e-300, n_cores=threads, **kw)
        except Exception as e:  # noqa: BLE001
            row[f"sbmlsim_{label}"] = {"not_run": f"{type(e).__name__}: {e}"}
            continue
        if order is None:
            order = [list(fi.pids).index(i) for i in ids]
        f_s = np.asarray(fi.matrix, dtype=float)[np.ix_(order, order)]
        r = pair(c_core, f_core, np.linalg.inv(f_s + h), f_s)
        r["sbmlsim_step"] = None if fi.step is None else float(fi.step)
        r["vs_independent_fisher_diff_rel_to_max"] = float(np.max(np.abs(f_s - f_ind)) / np.max(np.abs(f_ind)))
        row[f"sbmlsim_{label}"] = r
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", type=Path, default=ROOT / "runs" / "problems")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "b7" / "laplace")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--g3", nargs="*", default=G3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.one:
        a.out.write_text(json.dumps(one(a.one, a.problems, a.work, a.threads)) + "\n")
        return 0
    rows = []
    for name in a.g3:
        out = a.work / f"diag_{name}.json"
        out.unlink(missing_ok=True)
        done = subprocess.run([sys.executable, "-I", __file__, "--one", name, "--out", str(out), "--problems",
                               str(a.problems), "--work", str(a.work), "--threads", str(a.threads)],
                              capture_output=True, text=True)
        if done.returncode != 0 or not out.exists():
            tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
            rows.append({"dataset": name, "not_run": tail[0]})
        else:
            rows.append(json.loads(out.read_text()))
        print(json.dumps(rows[-1]), flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    a.out.write_text(json.dumps({"what": "B7 N diagnostics (not a gate)", "commit": commit,
                                 "command": " ".join(["gates/b7_laplace_diag.py"] + (argv or sys.argv[1:])),
                                 "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
