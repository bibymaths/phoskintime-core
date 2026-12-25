"""G4 baseline (PhosKinTime #109, #110 "Plan" step 1): SciPy ``least_squares`` (trust region reflective) on
PhosKinTime's own residuals and Jacobian, with the grouped Jacobian of #110 E3.

This is the "best Python-only engine" G4 compares against. It is built here, outside PhosKinTime (which is never
changed): it imports the reference PhosKinTime v0.7.4 (``aed9450``; owner, 2026-12-23) and its own tools read-only.

    .ref-env-074/bin/python -I bench/baseline_scipy.py --shape B --starts 0 --out runs/baseline/B.json
    .ref-env-074/bin/python -I bench/baseline_scipy.py --shape A --starts 0 --jac grouped --out runs/baseline/A.json

What it runs, all on the problem the shipped fit runs on:

1. The problem: ``tools/bench_jacobian.py``'s ``prepare`` (reference source, ``.ref-env-074/src-phoskintime``): the synthetic
   network of ``tests/synthetic_network.py`` at shape A or B, the shipped config, the run's PEtab problem
   (``fit_sbmlsim.write_problem``) and sbmlsim's ``OptimizationProblem`` initialised as ``fit_sbmlsim.fit`` does
   (posterior objective when the prior is active, the solver tolerances of ``[networkmodel.solver]``), the start
   values of the run's multistart (``start_values(n_starts, ...)``, seed of the config).
2. Residuals: ``DocumentProblem.residuals`` of the problem the fit runs on (``OptimizationProblem._fit_handle``), the
   whole vector sbmlsim-core's trust region minimises (weighted data residuals, noise-scale rows, prior rows).
   A failed evaluation keeps the engine's own finite penalty (as the engine's fit does) and is counted.
3. Jacobian (``--jac``):
   - ``grouped`` (default): forward differences with column grouping (columns with no common row share an evaluation) on the structure read from
     the SBML dependency graph (``bench_jacobian.structure``), the engine's own step ``1e-3 * max(1, |x|)`` turned
     into the bounds as SciPy does (``bench_jacobian.steps_of``; reproduced to 6e-14 against
     ``optimizer_jacobian``), all group points in one batch of the engine. G + 1 simulations instead of n + 1.
   - ``engine``: ``DocumentProblem.optimizer_jacobian`` (the Jacobian sbmlsim-core's trust region steps with).
4. ``scipy.optimize.least_squares(method="trf", x_scale=1.0, tr_solver=...)`` with the bounds in the search space,
   ``ftol = xtol = gtol = fit_tolerance`` and ``max_nfev`` = ``fit_sbmlsim.lsq_options(eff, n_parameters)``.
5. Every start is scored with PhosKinTime's own objective (``Problem.value`` of ``fit_sbmlsim._raw_vector``).

Recorded per start: wall time, evaluations, Jacobians, failed evaluations, the time split (residuals, Jacobian,
the optimizer's own work), the cost trace (wall, cost) at every evaluation, status and message, final cost, the
PhosKinTime objective, and the peak RSS of the process. Also the single-call timings that #110 E1 states
(one residual evaluation, one Jacobian each way), the machine (CPU model, cores, load at start and end) and versions.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / ".ref-env-074" / "src-phoskintime"   # reference PhosKinTime source, aed9450 (read-only)
PINNED = "aed9450c3abeb8f4272445bb9ee40ba76b8a51b7"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def machine() -> dict:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count()
    return {"cpu_model": cpu_model(), "logical_cpus": os.cpu_count(), "cpus_available": cpus,
            "physical_cores": _physical_cores(), "python": platform.python_version(),
            "platform": platform.platform(), "load_avg": list(os.getloadavg())}


def _physical_cores() -> int | None:
    try:
        seen = set()
        phys = core = None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
            elif not line.strip() and phys is not None:
                seen.add((phys, core))
                phys = core = None
        return len(seen) or None
    except OSError:
        return None


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for pkg in ("phoskintime", "sbmlsim", "sbmlsim-core", "libroadrunner", "numpy", "scipy"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def peak_rss_mb() -> float:
    """Peak resident set size of this process (Linux: ru_maxrss in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Counted:
    """Residuals and Jacobian of the fit with counts, timings and a cost trace."""

    def __init__(self, bj, handle, S, groups, lb, ub, jac: str, offset: float, t0: float):
        self.bj, self.handle, self.S, self.groups = bj, handle, S, groups
        self.lb, self.ub, self.jac_kind, self.offset, self.t0 = lb, ub, jac, offset, t0
        self.nfev = self.njev = self.failed = 0
        self.t_fun = self.t_jac = 0.0
        self.trace: list[list[float]] = []
        self.best = np.inf

    def fun(self, x):
        t = time.perf_counter()
        r, failed = self.handle.residuals(self.bj._point(x))
        r = np.asarray(r, dtype=float)
        self.t_fun += time.perf_counter() - t
        self.nfev += 1
        self.failed += bool(failed)
        cost = float(0.5 * r @ r) - self.offset
        self.best = min(self.best, cost) if not failed else self.best
        self.trace.append([time.perf_counter() - self.t0, cost, int(bool(failed))])
        return r

    def jac(self, x):
        t = time.perf_counter()
        x = np.asarray(x, dtype=float)
        if self.jac_kind == "engine":
            J = np.asarray(self.handle.optimizer_jacobian(self.bj._point(x)), dtype=float)
        else:
            steps = self.bj.steps_of(x, 1e-3, self.lb, self.ub)
            J, failed = self.bj.sparse_fd(self.handle, x, self.S, self.groups, steps)
            self.failed += int(failed)
        self.t_jac += time.perf_counter() - t
        self.njev += 1
        return J


def _median_time(fn, n: int) -> tuple[float, list[float]]:
    reps = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        reps.append(time.perf_counter() - t)
    return statistics.median(reps), reps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--shape", choices=["A", "B"], required=True)
    ap.add_argument("--model", default="distributive")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the synthetic network (bench_network's).")
    ap.add_argument("--starts", type=int, nargs="+", default=[0], help="Indices of the multistart's starts.")
    ap.add_argument("--jac", choices=["grouped", "engine"], default="grouped")
    ap.add_argument("--tr-solver", choices=["exact", "lsmr"], default="exact")
    ap.add_argument("--cores", type=int, default=None, help="Engine threads (default: the config's; 0 = all).")
    ap.add_argument("--initial-condition-policy", default="per_layer", help="Shipped value: per_layer.")
    ap.add_argument("--timings", type=int, default=5, help="Repeats of the single-call timings (E1).")
    ap.add_argument("--no-fit", action="store_true", help="Only the single-call timings.")
    ap.add_argument("--max-nfev", type=int, default=None, help="Override (default: lsq_options' budget).")
    ap.add_argument("--reference-seconds", type=float, default=None,
                    help="Also run the reference engine's fit (sbmlsim-core TRF, the shipped fit) from the same "
                         "starts, capped at this many seconds (0: no cap).")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    args = ap.parse_args(argv)

    bj = _load("_pkt_bench_jacobian", SRC / "tools" / "bench_jacobian.py")
    bn = bj._bench_network()
    ns = argparse.Namespace(shape=args.shape, proteins=100, sites=None, kinases=None, kinase_only=None,
                            kinases_per_site=None, tfs=None, targets_per_tf=None, protein_times=None,
                            rna_times=None, seed=args.seed, model=args.model, work_dir=str(Path(args.work_dir).resolve()),
                            cores=args.cores, start_index=args.starts[0],
                            initial_condition_policy=args.initial_condition_policy)
    m0 = machine()
    times: dict = {}
    ctx = bj.prepare(ns, bn, times)
    problem, handle, prob = ctx["problem"], ctx["handle"], ctx["prob"]

    from scipy.optimize import least_squares

    from phoskintime.networkmodel.fit import fit_sbmlsim as fs

    lb, ub = bj.bounds_of(problem)
    n_par = len(problem.pids)
    lopts = fs.lsq_options(ctx["eff"], n_par)
    if args.max_nfev:
        lopts["max_nfev"] = int(args.max_nfev)
    starts_all = problem.start_values(ctx["n_starts"], ctx["ropts"]["algorithm"], ctx["ropts"]["sampling"],
                                      seed=ctx["seed"])
    x_first = np.asarray(problem.to_scale(np.asarray(starts_all[args.starts[0]], float)), float)
    layout = bj.residual_layout(problem, handle, x_first)
    t = time.perf_counter()
    S, sinfo = bj.structure(problem, layout, Path(ctx["yaml"]).parent / "model.xml")
    groups = bj.group_columns(S)
    times["structure_and_groups"] = time.perf_counter() - t
    if not bj.check_groups(S, groups):
        raise SystemExit("column grouping is invalid")
    offset = float(handle.offset)

    # E1: single-call timings at the first start
    single = {}
    single["residuals"], single["residuals_reps"] = _median_time(lambda: handle.residuals(bj._point(x_first)),
                                                                 args.timings)
    steps = bj.steps_of(x_first, 1e-3, lb, ub)
    single["jacobian_grouped"], single["jacobian_grouped_reps"] = _median_time(
        lambda: bj.sparse_fd(handle, x_first, S, groups, steps), max(1, min(args.timings, 3)))
    single["jacobian_engine"], single["jacobian_engine_reps"] = _median_time(
        lambda: handle.optimizer_jacobian(bj._point(x_first)), max(1, min(args.timings, 3)))
    Jg = bj.sparse_fd(handle, x_first, S, groups, steps)[0]
    Je = np.asarray(handle.optimizer_jacobian(bj._point(x_first)), float)
    single["grouped_vs_engine"] = bj.agreement(Jg, Je)
    # the dense linear algebra of one TRF step with tr_solver="exact" is an SVD of the (m x n) Jacobian
    t = time.perf_counter()
    np.linalg.svd(Je, full_matrices=False)
    single["svd_of_jacobian"] = time.perf_counter() - t
    del Jg, Je

    fits = []
    if not args.no_fit:
        for k in args.starts:
            x0 = np.asarray(problem.to_scale(np.asarray(starts_all[k], float)), float)
            t0 = time.perf_counter()
            c = Counted(bj, handle, S, groups, lb, ub, args.jac, offset, t0)
            res = least_squares(c.fun, x0, jac=c.jac, bounds=(lb, ub), method="trf", x_scale=1.0,
                                tr_solver=args.tr_solver, **lopts)
            wall = time.perf_counter() - t0
            vals = {pid: float(v) for pid, v in zip(problem.pids, problem.from_scale(res.x))}
            raw = fs._raw_vector(prob, vals)
            try:
                pkt = float(prob.value(raw))
            except Exception as exc:  # noqa: BLE001 - recorded
                pkt = f"{type(exc).__name__}: {exc}"
            r_end, failed_end = handle.residuals(bj._point(res.x))
            fits.append({
                "start": int(k), "wall_seconds": wall, "status": int(res.status), "message": str(res.message),
                "success": bool(res.success) and not bool(failed_end),
                "budget_exhausted": int(res.status) == 0,
                "nfev": int(res.nfev), "njev": int(res.njev) if res.njev is not None else c.njev,
                "failed_evaluations": c.failed, "final_failed": bool(failed_end),
                "seconds_residuals": c.t_fun, "seconds_jacobian": c.t_jac,
                "seconds_optimizer": wall - c.t_fun - c.t_jac,
                "seconds_per_jacobian_step": wall / max(1, c.njev),
                "cost_start": c.trace[0][1] if c.trace else None, "cost_final": float(res.cost) - offset,
                "phoskintime_objective": pkt, "optimality": float(res.optimality),
                "x_sha256": hashlib.sha256(np.asarray(res.x, float).tobytes()).hexdigest()[:16],
                "x": [float(v) for v in res.x], "trace": c.trace,
            })
            print(f"start {k}: {fits[-1]['message']} cost {fits[-1]['cost_final']:.10g} "
                  f"nfev {res.nfev} njev {fits[-1]['njev']} wall {wall:.1f} s", flush=True)

    reference = []
    if args.reference_seconds is not None:
        for k in args.starts:
            rrec, xr = bj.run_start(ctx, float(args.reference_seconds), int(k))
            vals = {pid: float(v) for pid, v in zip(problem.pids, problem.from_scale(xr))}
            try:
                rrec["phoskintime_objective"] = float(prob.value(fs._raw_vector(prob, vals)))
            except Exception as exc:  # noqa: BLE001 - recorded
                rrec["phoskintime_objective"] = f"{type(exc).__name__}: {exc}"
            rrec["cost_final"] = float(handle.cost(bj._point(xr)))
            rrec["x"] = [float(v) for v in xr]
            reference.append(rrec)
            print(f"reference start {k}: {rrec.get('status')} cost {rrec['cost_final']:.10g} "
                  f"evaluations {rrec.get('evaluations')} jacobians {rrec.get('jacobians')} wall {rrec['wall']:.1f} s",
                  flush=True)

    rec = {
        "tool": "bench/baseline_scipy.py", "note": args.note, "argv": sys.argv[1:] if argv is None else argv,
        "pinned": {"phoskintime_commit": PINNED, "bench_jacobian_sha256": _sha(SRC / "tools" / "bench_jacobian.py"),
                   "synthetic_network_sha256": _sha(SRC / "tests" / "synthetic_network.py")},
        "shape": args.shape, "model": args.model, "network_seed": args.seed, "shape_counts": ctx["shape"],
        "settings": {"objective": ctx["objective"], "rtol": ctx["rtol"], "atol": ctx["atol"],
                     "initial_condition_policy": args.initial_condition_policy, "cores": ctx["cores"],
                     "n_starts_config": ctx["n_starts"], "seed_config": ctx["seed"], "lsq": lopts,
                     "jac": args.jac, "tr_solver": args.tr_solver, "x_scale": 1.0, "method": "trf"},
        "problem": {"parameters": n_par, "residual_rows": layout["n_rows"], "data_rows": layout["n_data"],
                    "groups": len(groups), "structure": sinfo, "offset": offset},
        "setup_seconds": times, "single_call_seconds": single, "fits": fits, "reference_engine": reference,
        "peak_rss_mb": peak_rss_mb(), "machine_start": m0, "load_avg_end": list(os.getloadavg()),
        "versions": versions(),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("problem", "single_call_seconds", "peak_rss_mb")}, indent=1,
                     default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
