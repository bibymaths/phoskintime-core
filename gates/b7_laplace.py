"""B7 N (ACCEPTANCE.md "B7 Laplace, empirical Bayes, batched density"): the core's Laplace covariance against its
references.

1. G3 data sets: ``Problem.laplace`` against sbmlsim 0.84.0's ``posterior_laplace`` at the same θ, the reference's
   best start (the G3 rule: covariance entries within 1e-4 relative). The reference is called as PhosKinTime v0.7.4
   calls it (``uncertainty/posterior_sbmlsim.py:run_posterior``): its PEtab v2 problem through
   ``exchange.petab.load_sbmlsim``, the objective ``posterior`` where the run's prior is active (else
   ``likelihood``), ``fisher_information`` first (rank tolerance 1e-300) for PhosKinTime's ``rank_tolerance`` rule,
   then ``posterior_laplace`` on a fresh problem; θ is the best start of the run's ``sbmlsim_runs``
   (``metadata.json`` ``best_start_id``). Both sides simulate at rtol = atol = 1e-10 (G2's evaluation tolerance;
   the core: KenCarp5, its forward sensitivities; sbmlsim-core: its own). The core's x is ``Problem.scaled`` of the
   same values, its parameters matched to sbmlsim's by id. Noise that varies with x: none of the G3 data sets has
   it (recorded per set as ``n_scale_rows``), so the second check below has no G3 case.
2. Invented problems (``gates/b7_independent.py``): noise that varies with x, ``noise="exact"``, within 1e-4
   relative of the independent NumPy implementation; multivariate-normal priors within 1e-6 relative of it.

Comparison: entry by entry, ``|core - ref| <= tol |ref|`` (``b7_independent.compare``); the worst fraction is
reported (pass: <= 1, every entry). Also reported, not gated: the worst ``|core - ref| / sqrt(ref_ii ref_jj)``.

    .ref-env-074/bin/python -I gates/b7_laplace.py --out gates/results/b7_laplace.json [--g3 k1s10 ...] [--threads 8]

The result file holds counts, fractions, times and versions: no measurements, parameter values or covariances.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gates"))

import numpy as np  # noqa: E402

import b7_independent as ind  # noqa: E402
from phoskintime_core import _core  # noqa: E402

G3 = ["k1s10", "k1s10_combinatorial", "k1s10_sequential", "k1s10_saturation", "tgfb_net_small_k1",
      "tgfb_net_small_k1_combinatorial", "tgfb_net_small_k1_sequential", "tgfb_net_small_k1_saturation",
      "tgfb_net_small_tf"]
TOL_REF = 1e-10
TIGHT = dict(rtol=1e-12, atol=1e-14)


def scaled_metric(core: np.ndarray, ref: np.ndarray) -> float:
    d = np.sqrt(np.outer(np.diag(ref), np.diag(ref)))
    return float(np.max(np.abs(core - ref) / d))


def reference_posterior(run: Path, threads: int):
    """sbmlsim's posterior at the run's best start, as PhosKinTime v0.7.4 calls it (module docs): (pids, values,
    covariance, objective, seconds)."""
    from dataclasses import replace

    import pandas as pd
    from phoskintime.networkmodel.exchange.petab import load_sbmlsim
    from phoskintime.networkmodel.fit import fit_sbmlsim as fs
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.uncertainty.posterior_sbmlsim import rank_tolerance
    from sbmlsim.fit.fisher import DEFAULT_RANK_TOLERANCE, fisher_information
    from sbmlsim.fit.options import ObjectiveType
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.posterior import posterior_laplace
    from sbmlsim.fit.result import OptimizationResult

    t0 = time.perf_counter()
    yaml_file = run / fs.PETAB_V2 / "problem.yaml"
    problem_def = load_problem(run)
    prior_on = problem_def.prior is not None and bool(getattr(problem_def.prior, "active", False))
    objective = ObjectiveType.POSTERIOR if prior_on else ObjectiveType.LIKELIHOOD

    def fresh():
        p, s = load_sbmlsim(yaml_file)
        return p, replace(s, objective=objective, relative_tolerance=TOL_REF, absolute_tolerance=TOL_REF)

    fits = OptimizationResult.from_directory(run / fs.RUNS_DIR).df_fits
    best_id = int(json.loads((run / "metadata.json").read_text())["multistart"]["best_start_id"])
    best = fits[fits["run"] == best_id].iloc[0]
    problem, settings = fresh()
    pids = [p.pid for p in problem.parameters]
    ps = ParameterSet(sid=f"run_{best_id}", values={pid: float(best[pid]) for pid in pids})
    table = pd.read_csv(run / fs.PETAB_V1 / "parameters.tsv", sep="\t").set_index("parameterId")
    fisher = fisher_information(problem, settings, ps, rank_tolerance=1e-300, n_cores=threads)
    data_max = float(np.linalg.eigvalsh(np.asarray(fisher.matrix, float)).max())
    tol, _ = rank_tolerance(table, data_max, DEFAULT_RANK_TOLERANCE)
    problem, settings = fresh()
    post = posterior_laplace(problem, settings, ps, rank_tolerance=tol, n_cores=threads)
    return (list(post.pids), {pid: float(best[pid]) for pid in pids}, np.asarray(post.covariance, float),
            objective.value, time.perf_counter() - t0)


def g3_case(name: str, threads: int) -> dict:
    pfile = ROOT / "runs" / "problems" / f"{name}.problem.json"
    doc = json.loads(pfile.read_text())
    run = Path(doc["source"]["petab_v1"]).parents[1]
    p = _core.Problem.from_file(pfile)
    row = {"dataset": name, "n_x": p.n_x, "n_scale_rows": p.n_scale_rows, "tolerance": 1e-4}
    try:
        pids, values, cov_ref, objective, t_ref = reference_posterior(run, threads)
    except Exception as e:  # noqa: BLE001 - a reference that cannot run is recorded, not invented
        row.update(outcome="not run", reason=f"reference: {type(e).__name__}: {e}")
        return row
    ids = list(p.parameter_ids)
    if sorted(ids) != sorted(pids):
        row.update(outcome="not run", reason="the core's and sbmlsim's estimated parameters differ")
        return row
    lin = np.array([values[i] for i in ids])
    x = np.asarray(p.scaled(lin), dtype=float)
    t0 = time.perf_counter()
    lap = p.laplace(x, rtol=TOL_REF, atol=TOL_REF)
    t_core = time.perf_counter() - t0
    order = [pids.index(i) for i in ids]
    ref = cov_ref[np.ix_(order, order)]
    core = np.asarray(lap["covariance"], dtype=float)
    c = ind.compare(core, ref, 1e-4)
    row.update(objective=objective, rank=int(lap["rank"]), worst_fraction=c["worst"], n_fail=c["n_fail"],
               n_entries=c["n"], worst_entry_is_diagonal=c["entry"][0] == c["entry"][1],
               worst_scaled=scaled_metric(core, ref),
               worst_sd_rel=float(np.max(np.abs(np.sqrt(np.diag(core)) / np.sqrt(np.diag(ref)) - 1.0))),
               seconds_reference=round(t_ref, 2), seconds_core=round(t_core, 3),
               outcome="pass" if c["n_fail"] == 0 else "fail")
    return row


def invented() -> list[dict]:
    rows = []
    for kind, cases, tol in (("noise_varies", ind.noise_problems(_core), 1e-4),
                             ("multivariate_normal_prior", ind.mvn_problems(_core), 1e-6)):
        for name, doc, x in cases:
            p = _core.Problem.from_json(json.dumps(doc))
            lap = p.laplace(x, **TIGHT)
            ref = ind.laplace_reference(p, doc, x, TIGHT)
            c = ind.compare(lap["covariance"], ref["covariance"], tol)
            rows.append({"kind": kind, "case": name, "n_x": p.n_x, "n_scale_rows": p.n_scale_rows, "tolerance": tol,
                         "worst_fraction": c["worst"], "n_fail": c["n_fail"], "n_entries": c["n"],
                         "worst_scaled": scaled_metric(np.asarray(lap["covariance"]), ref["covariance"]),
                         "outcome": "pass" if c["n_fail"] == 0 else "fail"})
    # not gated: the noise parameters' entries with the mean's are 0 by structure (b7_independent.noise_problems)
    for name, doc, x in ind.noise_problems(_core, structural_zeros=True):
        p = _core.Problem.from_json(json.dumps(doc))
        lap = p.laplace(x, **TIGHT)
        ref = ind.laplace_reference(p, doc, x, TIGHT)
        c = ind.compare(lap["covariance"], ref["covariance"], 1e-4)
        rows.append({"kind": "diagnostic: noise_is_a_parameter (not gated)", "case": name, "n_x": p.n_x,
                     "n_scale_rows": p.n_scale_rows, "tolerance": 1e-4, "worst_fraction": c["worst"],
                     "n_fail": c["n_fail"], "n_entries": c["n"],
                     "worst_scaled": scaled_metric(np.asarray(lap["covariance"]), ref["covariance"]),
                     "note": "the failing entries are those between the noise and the mean parameters: 0 by "
                             "structure in the core, the differences' rounding in the reference",
                     "outcome": "diagnostic"})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--g3", nargs="*", default=G3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-g3", action="store_true")
    a = ap.parse_args(argv)
    rows = invented()
    for r in rows:
        print(f"{r['kind']:26s} {r['case']:26s} {r['outcome']:5s} worst {r['worst_fraction']:.3g}", flush=True)
    g3 = []
    if not a.skip_g3:
        for name in a.g3:
            r = g3_case(name, a.threads)
            g3.append(r)
            print(f"G3 {name:34s} {r['outcome']:7s} worst {r.get('worst_fraction', float('nan')):.3g} "
                  f"{r.get('reason', '')}", flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
    allrows = [r for r in rows + g3 if r["outcome"] != "diagnostic"]
    status = "pass" if allrows and all(r["outcome"] == "pass" for r in allrows) else "fail"
    if any(r["outcome"] == "not run" for r in g3):
        status = "fail" if any(r["outcome"] == "fail" for r in allrows) else "not run"
    out = {
        "gate": "B7 N (Laplace covariance)", "status": status,
        "command": " ".join([".ref-env-074/bin/python -I gates/b7_laplace.py"] + (argv or sys.argv[1:])),
        "commit": commit + (" (dirty)" if dirty else ""),
        "rule": "entry by entry |core - ref| <= tol |ref|; G3 vs sbmlsim posterior_laplace tol 1e-4 at the "
                "reference's best start, both at rtol = atol = 1e-10; invented: the independent NumPy "
                "implementation (gates/b7_independent.py), noise that varies 1e-4, multivariate-normal priors 1e-6",
        "g3_noise_varies": "none of the G3 data sets has noise that varies with x (n_scale_rows 0 each)"
        if g3 and all(r.get("n_scale_rows") == 0 for r in g3) else "see n_scale_rows",
        "invented": rows, "g3": g3,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "core": _core.__version__},
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
