"""B7 N (ACCEPTANCE.md "B7 Laplace, empirical Bayes, batched density"): the core's Laplace covariance against its
references.

1. G3 data sets: ``Problem.laplace`` at its defaults (the fit's simulation) against sbmlsim 0.84.0's
   ``posterior_laplace`` at the same θ, the reference's best start, and against the independent implementation
   (2.) at that θ. The reference is called as PhosKinTime v0.7.4 calls it (``uncertainty/posterior_sbmlsim.py:
   run_posterior``): its PEtab v2 problem through ``exchange.petab.load_sbmlsim``, the objective ``posterior``
   where the run's prior is active (else ``likelihood``), ``fisher_information`` first (rank tolerance 1e-300) for
   PhosKinTime's ``rank_tolerance`` rule, then ``posterior_laplace`` on a fresh problem; θ is the best start of the
   run's ``sbmlsim_runs`` (``metadata.json`` ``best_start_id``); sbmlsim simulates at rtol = atol = 1e-10 (G2's
   evaluation tolerance). The core's x is ``Problem.to_scale`` of the same values, its parameters matched to
   sbmlsim's by id. Noise that varies with x: none of the G3 data sets has it (recorded per set as
   ``n_scale_rows``), so that check has no G3 case.
2. The independent NumPy implementation (``gates/b7_independent.py``: Richardson central differences of the
   residuals and σ, simulations at rtol 1e-12, atol 1e-14; the prior Hessian from the document's formulas): on the
   G3 sets (1e-4) and on invented problems, noise that varies with x (``noise="exact"``, 1e-4) and
   multivariate-normal priors (1e-6).

Decisive (ACCEPTANCE.md, owner decision 2026-12-28): G3's Laplace clause and B7 N are judged against the independent
exact implementation (2.); the comparison with sbmlsim is recorded beside it (``vs_sbmlsim``, ``decisive: false``,
with its cause: sbmlsim's prior Hessian by central differences, and sbmlsim's Fisher with the exact prior Hessian).

Rule (ACCEPTANCE.md, owner decision 2026-12-28, every Laplace covariance comparison): diagonal entries within the
tolerance relative of the reference; off-diagonal entries ``|ΔC_ij| <= tol sqrt(C_ii C_jj)`` (the correlation
scale); ``b7_independent.compare_correlation_scale``, worst fractions of diagonals and off-diagonals reported apart.
The entrywise rule before it (``|ΔC_ij| <= tol |C_ij|``) is recorded too (``*_old_rule``; it failed on the G3 sets,
every failing entry an off-diagonal near 0). Diagnostics (not gated): sbmlsim's prior Hessian against the exact
one, sbmlsim's Fisher with the exact prior Hessian, the core at rtol 1e-10; ``gates/b7_laplace_diag.py`` has more.

    .ref-env-074/bin/python -I gates/b7_laplace.py --out gates/results/b7_laplace.json [--g3 k1s10 ...] [--threads 8]
        [--problems runs/problems]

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
    # the reference's own priors (its PEtab v2 table): the exact Hessian of a normal prior is 1/sd² (diagnostic)
    v2 = pd.read_csv(run / fs.PETAB_V2 / "parameters.tsv", sep="\t").set_index("parameterId")
    exact = []
    for pid in post.pids:
        kind = str(v2.loc[pid].get("priorDistribution", ""))
        exact.append(1.0 / float(str(v2.loc[pid, "priorParameters"]).split(";")[1]) ** 2 if kind == "normal"
                     else (0.0 if kind in ("", "nan", "uniform") else float("nan")))
    return (list(post.pids), {pid: float(best[pid]) for pid in pids}, np.asarray(post.covariance, float),
            objective.value, time.perf_counter() - t0, np.asarray(fisher.matrix, float), np.asarray(exact))


def g3_case(name: str, threads: int, problems: Path, work: Path) -> dict:
    """One G3 data set, in its own process (``--one``): PhosKinTime reads its configuration from the environment
    at import, so the run's ``study/config.toml`` is set first. The run folder is copied to ``work`` (without
    figures) and read there, as ``gates/g2_objective.py`` does: nothing is written to the run folder."""
    import os
    import shutil

    pfile = problems / f"{name}.problem.json"
    doc = json.loads(pfile.read_text())
    src = Path(doc["source"]["petab_v1"]).parents[1]
    run = work / f"ref_{src.name}"
    if not run.exists():
        shutil.copytree(src, run, ignore=shutil.ignore_patterns("*.png", "*.pdf", "*.zip", "*.tar.gz"))
    conf = run / "study" / "config.toml"
    if conf.exists():
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    p = _core.Problem.from_file(pfile)
    row = {"dataset": name, "n_x": p.n_x, "n_scale_rows": p.n_scale_rows, "tolerance": 1e-4}
    try:
        pids, values, cov_ref, objective, t_ref, fisher_ref, prior_exact = reference_posterior(run, threads)
    except Exception as e:  # noqa: BLE001 - a reference that cannot run is recorded, not invented
        row.update(outcome="not run", reason=f"reference: {type(e).__name__}: {e}")
        return row
    ids = list(p.parameter_ids)
    if sorted(ids) != sorted(pids):
        row.update(outcome="not run", reason="the core's and sbmlsim's estimated parameters differ")
        return row
    lin = np.array([values[i] for i in ids])
    x = np.asarray(p.to_scale(lin), dtype=float)
    t0 = time.perf_counter()
    lap = p.laplace(x)  # the core at its defaults (the fit's simulation: KenCarp5, rtol 1e-8, atol 1e-10)
    t_core = time.perf_counter() - t0
    order = [pids.index(i) for i in ids]
    ref = cov_ref[np.ix_(order, order)]
    core = np.asarray(lap["covariance"], dtype=float)
    row.update(objective=objective, rank=int(lap["rank"]), core_simulation="defaults",
               seconds_reference=round(t_ref, 2), seconds_core=round(t_core, 3))
    row["vs_sbmlsim"] = ind.compare_correlation_scale(core, ref, 1e-4)
    row["vs_sbmlsim_old_rule"] = ind.old_rule(core, ref, 1e-4)
    row["vs_sbmlsim"]["worst_sd_rel"] = float(np.max(np.abs(np.sqrt(np.diag(core)) / np.sqrt(np.diag(ref)) - 1.0)))
    t0 = time.perf_counter()
    try:
        r = ind.laplace_reference(p, doc, x, TIGHT)
        row["vs_independent"] = ind.compare_correlation_scale(core, r["covariance"], 1e-4)
        row["vs_independent_old_rule"] = ind.old_rule(core, r["covariance"], 1e-4)
        row["vs_independent"]["seconds"] = round(time.perf_counter() - t0, 1)
    except RuntimeError as e:  # a difference column that does not converge: recorded, the comparison not run
        row["vs_independent"] = {"outcome": "not run", "reason": str(e)}
    lap10 = p.laplace(x, rtol=TOL_REF, atol=TOL_REF)  # diagnostic: the core at the reference's tolerance
    row["diag_core_rtol_1e-10_vs_sbmlsim"] = ind.compare_correlation_scale(np.asarray(lap10["covariance"]), ref, 1e-4)
    # decisive (owner decision 2026-12-28): the independent exact implementation; sbmlsim recorded beside it
    row["outcome"] = row["vs_independent"]["outcome"]
    row["vs_sbmlsim"]["decisive"] = False
    row["vs_sbmlsim"]["cause"] = ("sbmlsim's prior Hessian by central differences (PRIOR_STEP 1e-4 relative) is "
                                  "off the exact one (1/sd^2 of a normal prior): diag_sbmlsim_prior_hessian_worst_rel; "
                                  "with the exact prior Hessian: diag_vs_sbmlsim_fisher_exact_prior")
    row["vs_independent"]["decisive"] = True
    # diagnostics (not gated): where the two differ
    f_ref = fisher_ref[np.ix_(order, order)]
    f_core = np.asarray(lap["fisher"], dtype=float)
    row["diag_fisher_worst_rel_to_max"] = float(np.max(np.abs(f_core - f_ref)) / np.max(np.abs(f_ref)))
    h_sbml = np.diag(np.linalg.inv(ref) - f_ref)  # sbmlsim's prior Hessian, diagonal: its precision minus its Fisher
    h_exact = prior_exact[order]
    h_core = np.diag(np.asarray(lap["precision"]) - f_core)
    normal = h_exact > 0  # normal priors (relative); uniform ones (exact 0): absolute, against the largest
    row["diag_n_normal_priors"] = int(normal.sum())
    row["diag_sbmlsim_prior_hessian_worst_rel"] = float(np.max(np.abs(h_sbml - h_exact)[normal] / h_exact[normal]))
    row["diag_core_prior_hessian_worst_rel"] = float(np.max(np.abs(h_core - h_exact)[normal] / h_exact[normal]))
    if not normal.all():
        big = float(np.max(h_exact))
        row["diag_sbmlsim_uniform_prior_hessian_worst_abs_rel_to_max"] = float(np.max(np.abs(h_sbml[~normal])) / big)
        row["diag_core_uniform_prior_hessian_worst_abs_rel_to_max"] = float(np.max(np.abs(h_core[~normal])) / big)
    row["diag_precision_condition"] = float(np.linalg.cond(np.asarray(lap["precision"])))
    if np.all(np.isfinite(h_exact)):
        hybrid = np.linalg.inv(f_ref + np.diag(h_exact))  # sbmlsim's Fisher, the exact prior Hessian
        row["diag_vs_sbmlsim_fisher_exact_prior"] = ind.compare_correlation_scale(core, hybrid, 1e-4)
    return row


def invented() -> list[dict]:
    rows = []
    for kind, cases, tol in (("noise_varies", ind.noise_problems(_core), 1e-4),
                             ("multivariate_normal_prior", ind.mvn_problems(_core), 1e-6)):
        for name, doc, x in cases:
            p = _core.Problem.from_json(json.dumps(doc))
            lap = p.laplace(x, **TIGHT)
            ref = ind.laplace_reference(p, doc, x, TIGHT)
            c = ind.compare_correlation_scale(lap["covariance"], ref["covariance"], tol)
            rows.append({"kind": kind, "case": name, "n_x": p.n_x, "n_scale_rows": p.n_scale_rows, "tolerance": tol,
                         "vs_independent": c,
                         "vs_independent_old_rule": ind.old_rule(lap["covariance"], ref["covariance"], tol),
                         "outcome": c["outcome"]})
    # not gated: the noise parameters' entries with the mean's are 0 by structure (b7_independent.noise_problems)
    for name, doc, x in ind.noise_problems(_core, structural_zeros=True):
        p = _core.Problem.from_json(json.dumps(doc))
        lap = p.laplace(x, **TIGHT)
        ref = ind.laplace_reference(p, doc, x, TIGHT)
        rows.append({"kind": "noise_is_a_parameter", "case": name, "n_x": p.n_x,
                     "n_scale_rows": p.n_scale_rows, "tolerance": 1e-4,
                     "vs_independent": ind.compare_correlation_scale(lap["covariance"], ref["covariance"], 1e-4),
                     "vs_independent_old_rule": ind.old_rule(lap["covariance"], ref["covariance"], 1e-4),
                     "note": "the entries between the noise and the mean parameters are 0 by structure in the core "
                             "and the differences' rounding in the reference (they failed the old entrywise rule, "
                             "so this case was a diagnostic before 2026-12-28)"})
        rows[-1]["outcome"] = rows[-1]["vs_independent"]["outcome"]
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--g3", nargs="*", default=G3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-g3", action="store_true")
    ap.add_argument("--problems", type=Path, default=ROOT / "runs" / "problems",
                    help="the folder of the G3 problem documents (gates/g23_dataset.sh writes them there)")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "b7" / "laplace")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--one-out", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.one:
        a.one_out.write_text(json.dumps(g3_case(a.one, a.threads, a.problems, a.work)) + "\n")
        return 0
    rows = invented()
    for r in rows:
        c = r["vs_independent"]
        print(f"{r['kind']:26s} {r['case']:26s} {r['outcome']:5s} diag {c['worst_diagonal']:.3g} "
              f"off {c['worst_off_diagonal']:.3g} | old rule {r['vs_independent_old_rule']['outcome']}", flush=True)
    g3 = []
    if not a.skip_g3:
        for name in a.g3:
            out = a.work / f"{name}.json"
            out.unlink(missing_ok=True)
            cmd = [sys.executable, "-I", __file__, "--out", str(out), "--one", name, "--one-out", str(out),
                   "--threads", str(a.threads), "--problems", str(a.problems), "--work", str(a.work)]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if done.returncode != 0 or not out.exists():
                tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
                r = {"dataset": name, "outcome": "not run", "reason": f"the reference process failed: {tail[0]}"}
            else:
                r = json.loads(out.read_text())
            g3.append(r)
            msg = r.get("reason", "")
            for k in ("vs_sbmlsim", "vs_independent"):
                c = r.get(k, {})
                if "worst_diagonal" in c:
                    msg += f" {k} diag {c['worst_diagonal']:.3g} off {c['worst_off_diagonal']:.3g}"
                elif c:
                    msg += f" {k} {c.get('outcome')}"
            print(f"G3 {name:34s} {r['outcome']:7s}{msg}", flush=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode != 0
    allrows = rows + g3
    status = "pass" if allrows and all(r["outcome"] == "pass" for r in allrows) else "fail"
    if any(r["outcome"] == "not run" for r in g3):
        status = "fail" if any(r["outcome"] == "fail" for r in allrows) else "not run"
    out = {
        "gate": "B7 N (Laplace covariance)", "status": status,
        "command": " ".join([".ref-env-074/bin/python -I gates/b7_laplace.py"] + (argv or sys.argv[1:])),
        "commit": commit + (" (dirty)" if dirty else ""),
        "rule": "ACCEPTANCE.md owner decision 2026-12-28: diagonal entries within tol relative, off-diagonal "
                "|dC_ij| <= tol sqrt(C_ii C_jj) of the reference, at the same theta. G3 (the reference's best "
                "start): the core at its defaults against sbmlsim posterior_laplace (rtol = atol = 1e-10) and "
                "against the independent NumPy implementation (gates/b7_independent.py, rtol 1e-12, atol 1e-14), "
                "tol 1e-4; invented: against the independent implementation, noise that varies 1e-4, "
                "multivariate-normal priors 1e-6. Decisive: the independent implementation (owner decision 2026-12-28); "
                "sbmlsim recorded beside it. The entrywise rule before it is recorded as *_old_rule",
        "g3_noise_varies": "none of the G3 data sets has noise that varies with x (n_scale_rows 0 each)"
        if g3 and all(r.get("n_scale_rows") == 0 for r in g3) else "see n_scale_rows",
        "invented": rows, "g3": g3,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "core": _core.__version__},
    }
    Path(a.out).write_text((json.dumps(out, indent=1) + "\n").replace(str(ROOT) + "/", ""))
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
