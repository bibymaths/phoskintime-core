"""Gate B8 (ACCEPTANCE.md, "B8 global sensitivity"): ``phoskintime_core.gsa``.

Parts, per G1 default-start job (read in place): ``e1`` designs and estimators give the same bits at a seed, also in
another process; ``e2`` the Morris design through ``Model.scan`` gives the same bits for lanes and threads 1/2/4/8;
``n1`` estimators against SALib on the same designs, outputs and resamples; ``n2`` designs; ``n3`` scan outputs on
the design points against sbmlsim ``Scan``; ``n4`` ``scalar_metric`` against PhosKinTime's
``_compute_scalar_metric`` (needs ``--phoskintime``); ``n5`` indices of the core's and the reference's metric.

Run (the built module is taken from ``python/``):
``.ref-env-074/bin/python -I gates/b8_gsa.py --g1 runs/g1_12_def --phoskintime <v0.7.4 checkout>``. Writes ids,
counts and worst fractions of a bound only.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "gates"))

from b3_scan import REF_TOLERANCES, Job, bits  # noqa: E402
from phoskintime_core import _core, gsa  # noqa: E402

SEED, RESAMPLES, CONF, MAX_PARAMS = 20261228, 100, 0.95, 8
TRAJECTORIES, LEVELS, SOBOL_N, FAST_N, FAST_M = 10, 4, 64, 65, 4
REL, ABS, NOISE = 1e-6, 1e-12, 1e-6
#: the sbmlsim reference of N3 / N5 (ACCEPTANCE.md B8, owner 2026-12-28); the core stays at REF_TOLERANCES
B8_REF_TOLERANCES = {"relative_tolerance": 1e-12, "absolute_tolerance": 1e-14}
METRICS = ("total_signal", "absolute_total_signal", "mean", "absolute_mean", "variance", "l2_norm", "max_abs")


def fraction(got, want, rel=REL, floor=ABS) -> float:
    """Worst ``|got - want| / (rel max|want| + floor)``, the max over the first axis (parameters); inf when the NaN
    places differ."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    if got.shape != want.shape or not np.array_equal(np.isnan(got), np.isnan(want)):
        return math.inf
    scale = np.nan_to_num(np.abs(want)).max(axis=0, keepdims=True)
    f = np.nan_to_num(np.abs(got - want)) / (rel * scale + floor)
    return float(f.max(initial=0.0))


class Case:
    """One mechanism: the varied constants, their box and the three designs on the unit cube."""

    def __init__(self, job: Job):
        self.job = job
        self.names = job.names[:MAX_PARAMS]
        self.d = len(self.names)
        smp = job.samples[:, : self.d]
        self.lo, self.hi = smp.min(axis=0), smp.max(axis=0)
        self.log = bool((self.lo > 0).all())
        self.designs = {
            "morris": gsa.morris_sample(self.d, TRAJECTORIES, levels=LEVELS, seed=SEED),
            "sobol": gsa.saltelli(self.d, SOBOL_N, seed=SEED, second_order=True),
            "fast": gsa.fast(self.d, FAST_N, seed=SEED, m=FAST_M),
        }
        self.states = [s for s in job.selections if s in set(job.model.state_ids)]
        self._scans = {}

    def box(self, kind):
        return gsa.to_box(self.designs[kind], self.lo, self.hi, log=self.log)

    def scan(self, kind, **kw) -> dict:
        tol = dict(rtol=REF_TOLERANCES["relative_tolerance"], atol=REF_TOLERANCES["absolute_tolerance"])
        return self.job.model.scan(self.box(kind), self.names, self.job.times, selections=self.job.selections,
                                   step_control="per_lane", **tol, **kw)

    def core(self, kind) -> dict:
        if kind not in self._scans:
            self._scans[kind] = self.scan(kind, lanes=4, threads=8)
        return self._scans[kind]

    def outputs(self, values) -> np.ndarray:
        """The analysed elements ``(points, k)``: l2 of the values and of the fold changes to the first time, and
        every selection at the last time. ``values``: ``(points, times, selections)``."""
        n, nt, ns = values.shape
        fc = gsa.fold_change(values, [([[i] for i in range(ns)], range(nt), 0)])
        cols = [gsa.scalar_metric(values), gsa.scalar_metric(fc)]
        return np.column_stack(cols + [values[:, -1, i] for i in range(ns)])


def usable(y: np.ndarray) -> np.ndarray:
    """Columns with every value finite and a spread above the solver noise."""
    ok = np.isfinite(y).all(axis=0)
    span = np.ptp(np.where(ok, y, 0.0), axis=0)
    return ok & (span > NOISE * np.abs(np.where(ok, y, 0.0)).max(axis=0))


def design_digest() -> str:
    out = hashlib.sha256()
    for a in (gsa.morris_sample(5, 8, seed=SEED), gsa.saltelli(5, 32, seed=SEED), gsa.fast(5, 65, seed=SEED),
              gsa.lhs(5, 32, seed=SEED), gsa.random(5, 32, seed=SEED),
              gsa.morris_sample(5, 6, seed=SEED, local_optimization=True, candidates=20)):
        out.update(bits(a))
    x = gsa.saltelli(3, 32, seed=SEED)
    for a in gsa.sobol_indices(x.sum(axis=1) + x[:, 0] * x[:, 1], 3, seed=SEED).values():
        out.update(bits(a))
    x = gsa.morris_sample(3, 8, seed=SEED)
    for a in gsa.morris_effects(x, x.sum(axis=1) + x[:, 0] * x[:, 1], seed=SEED).values():
        out.update(bits(a))
    x = gsa.fast(3, 65, seed=SEED)
    for a in gsa.fast_indices(x.sum(axis=1) + x[:, 0] * x[:, 1], 3, seed=SEED).values():
        out.update(bits(a))
    return out.hexdigest()


def part_e1() -> dict:
    here = [design_digest(), design_digest()]
    code = (f"import sys; sys.path[:0] = [{str(ROOT / 'python')!r}, {str(ROOT / 'gates')!r}]; "
            "import b8_gsa; print(b8_gsa.design_digest())")
    other = subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True).stdout
    return {"pass": here[0] == here[1] == other.strip()}


def part_e2(case: Case) -> dict:
    ref, same, total = None, 0, 0
    for lanes in (1, 2, 4, 8):
        for threads in (1, 2, 4, 8):
            v = case.scan("morris", lanes=lanes, threads=threads)["values"]
            y = case.outputs(v)
            eff = gsa.morris_effects(case.designs["morris"], y, levels=LEVELS, seed=SEED)
            got = bits(v) + bits(y) + b"".join(bits(a) for a in eff.values())
            ref = ref or got
            same += got == ref
            total += 1
    return {"runs": total, "same": same, "pass": same == total}


def salib_indices(case: Case, kind: str, y: np.ndarray) -> tuple[dict, dict]:
    """SALib's and the core's indices of the columns ``y``, with SALib's resamples."""
    from SALib.analyze import fast as afast
    from SALib.analyze import morris as amorris
    from SALib.analyze import sobol as asobol

    d = case.d
    problem = {"num_vars": d, "names": [str(i) for i in range(d)], "bounds": [[0.0, 1.0]] * d}
    x = case.designs[kind]
    ref = []
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        for k in range(y.shape[1]):
            if kind == "morris":
                r = amorris.analyze(problem, x, y[:, k], num_levels=LEVELS, num_resamples=RESAMPLES, seed=SEED,
                                    conf_level=CONF)
                keys = ("mu", "mu_star", "sigma", "mu_star_conf")
            elif kind == "sobol":
                r = asobol.analyze(problem, y[:, k], calc_second_order=True, num_resamples=RESAMPLES, seed=SEED,
                                   conf_level=CONF)
                keys = ("S1", "S1_conf", "ST", "ST_conf", "S2", "S2_conf")
            else:
                r = afast.analyze(problem, y[:, k], M=FAST_M, num_resamples=RESAMPLES, seed=SEED, conf_level=CONF)
                keys = ("S1", "S1_conf", "ST", "ST_conf")
            ref.append({key: np.ma.filled(np.ma.asarray(r[key], dtype=float), np.nan) for key in keys})
    ref = {key: np.stack([r[key] for r in ref], axis=-1) for key in ref[0]}
    if kind == "morris":
        rng = np.random.default_rng(SEED)
        idx = np.array([rng.integers(TRAJECTORIES, size=(RESAMPLES, TRAJECTORIES)) for _ in range(d)])
        got = gsa.morris_effects(x, y, levels=LEVELS, resamples=idx, conf_level=CONF)
    elif kind == "sobol":
        idx = np.random.default_rng(SEED).integers(SOBOL_N, size=(SOBOL_N, RESAMPLES)).T
        got = gsa.sobol_indices(y, d, second_order=True, resamples=idx, conf_level=CONF)
    else:
        np.random.seed(SEED)
        starts = np.array([[np.random.randint(0, FAST_N) for _ in range(RESAMPLES)] for _ in range(d)])
        got = gsa.fast_indices(y, d, m=FAST_M, resamples=starts, conf_level=CONF)
    return ref, got


def part_n1(case: Case) -> dict:
    out = {}
    for kind in case.designs:
        y = case.outputs(case.core(kind)["values"])
        keep = usable(y)
        rec = {"elements": int(keep.sum()), "not_compared": int((~keep).sum())}
        if keep.any():
            ref, got = salib_indices(case, kind, y[:, keep])
            rec["worst_fraction"] = {k: fraction(got[k], ref[k]) for k in ref}
        out[kind] = rec
    x = gsa.local_design(case.lo * 0.5 + case.hi * 0.5, 0.1)
    v = case.job.model.scan(x, case.names, case.job.times, selections=case.job.selections,
                            step_control="per_lane")["values"]
    y = case.outputs(v)
    y = y[:, usable(y)]
    if y.shape[1]:
        got = gsa.local_indices(y, x, 0.1)
        diff = y[1::2] - y[2::2]
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = diff / (0.2 * x[0])[:, None]
            normalized = np.where(y[0] != 0, diff / (0.2 * y[0]), np.nan)
        out["local"] = {"worst_fraction": {"raw": fraction(got["raw"], raw),
                                           "normalized": fraction(got["normalized"], normalized)}}
    worst = [f for r in out.values() for f in r.get("worst_fraction", {}).values()]
    out["pass"] = bool(worst) and max(worst) <= 1.0
    return out


def part_n2(case: Case) -> dict:
    from SALib.sample import fast_sampler, sobol
    from SALib.sample.morris.local import LocalOptimisation

    d = case.d
    problem = {"num_vars": d, "names": [str(i) for i in range(d)], "bounds": [[0.0, 1.0]] * d}
    out = {}
    out["saltelli_bitwise"] = bits(gsa.saltelli(d, SOBOL_N, second_order=True)) == bits(
        sobol.sample(problem, SOBOL_N, calc_second_order=True, scramble=False))
    rng = np.random.default_rng(SEED)
    phases = [2 * math.pi * rng.random() for _ in range(d)]
    out["fast_max_abs"] = float(np.abs(gsa.fast(d, FAST_N, phases=phases, m=FAST_M)
                                       - fast_sampler.sample(problem, FAST_N, M=FAST_M, seed=SEED)).max())
    cube = gsa.morris_sample(d, 20, levels=LEVELS, seed=SEED)
    got = gsa.morris_select(cube, 5)
    want = [int(i) for i in LocalOptimisation().find_local_maximum(cube, 20, d, 5)]

    def summed(idx):
        t = cube.reshape(20, d + 1, d)
        return math.sqrt(sum(
            float(np.float32(np.sqrt(((t[a][:, None] - t[b][None]) ** 2).sum(-1)).sum())) ** 2
            for k, a in enumerate(idx) for b in idx[k + 1:]))

    out["select_same_set"] = got == want
    out["select_distance_rel"] = abs(summed(got) - summed(want)) / summed(want)
    x = case.designs["morris"].reshape(TRAJECTORIES, d + 1, d)
    step = np.abs(np.diff(x, axis=1))
    delta = LEVELS / (2 * (LEVELS - 1))
    out["one_move_per_step"] = bool(((step > 1e-12).sum(axis=2) == 1).all()
                                    and np.allclose(step[step > 1e-12], delta, rtol=0, atol=1e-12))
    out["pass"] = bool(out["saltelli_bitwise"] and out["fast_max_abs"] <= 1e-12 and out["one_move_per_step"]
                       and (out["select_same_set"] or out["select_distance_rel"] <= REL))
    return out


def reference_values(case: Case, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """sbmlsim's values ``(points, times, states)`` on the design's points and which points failed."""
    from sbmlsim.simulation import Dimension, Scan, Simulation
    from sbmlsim.simulator import Simulator

    job = case.job
    grid = np.asarray(job.times, float)
    times = sorted({float(t) for t in job.times} | {0.0})
    box = case.box(kind)
    sim = Simulator(n_workers=8)
    sim.set_integrator_settings(**B8_REF_TOLERANCES)
    scan = Scan(simulation=Simulation(end=times[-1], start=0.0, times=times),
                dimensions=(Dimension("draw", values={k: box[:, i] for i, k in enumerate(case.names)}),))
    r = sim.run(str(job.dir / "draws" / "start" / "model.xml"), scan, keep=list(case.states), time=grid,
                on_error="flag")
    vals = np.stack([np.asarray(r.ds[v].values, float).reshape(len(box), len(grid)) for v in case.states], axis=-1)
    return vals, np.isnan(vals).all(axis=(1, 2))


def part_n3_n5(case: Case) -> tuple[dict, dict]:
    if not case.states:
        return {"not_run": "no state selections"}, {"not_run": "no state selections"}
    columns = [case.job.selections.index(s) for s in case.states]
    n3, n5 = {}, {}
    for kind in case.designs:
        ref, ref_failed = reference_values(case, kind)
        r = case.core(kind)
        core = r["values"][:, :, columns]
        rec = {"points": len(ref), "compared": 0, "within": 0, "failed_one_side": 0, "failed_both": 0,
               "worst_fraction": 0.0}
        for s in range(len(ref)):
            cf = r["failed"][s] is not None
            if cf and ref_failed[s]:
                rec["failed_both"] += 1
            elif cf != bool(ref_failed[s]):
                rec["failed_one_side"] += 1
            else:
                bound = REL * np.abs(ref[s]).max(axis=0) + ABS
                f = float((np.abs(core[s] - ref[s]).max(axis=0) / bound).max())
                rec["compared"] += 1
                rec["within"] += f <= 1.0
                rec["worst_fraction"] = max(rec["worst_fraction"], f)
        n3[kind] = rec

        y_ref, y_core = case.outputs(ref), case.outputs(core)
        compared = usable(y_ref) & np.isfinite(y_core).all(axis=0)
        noise = within_g1_bound(ref, y_ref)
        keep = compared & ~noise
        out = {"elements": int(keep.sum()), "not_compared": int((~keep).sum()),
               "excluded_within_g1_bound": [output_label(int(e)) for e in np.flatnonzero(compared & noise)]}
        if keep.any():
            y_ref, y_core = y_ref[:, keep], y_core[:, keep]
            x, d = case.designs[kind], case.d
            if kind == "morris":
                a, b = (gsa.morris_effects(x, y, levels=LEVELS, seed=SEED)["mu_star"] for y in (y_core, y_ref))
                bound = 2 * np.abs(y_core - y_ref).max(axis=0) / (LEVELS / (2 * (LEVELS - 1))) + ABS
                out["worst_fraction"] = float((np.abs(a - b) / bound).max())
            else:
                fn = gsa.sobol_indices if kind == "sobol" else gsa.fast_indices
                kw = {"second_order": True} if kind == "sobol" else {"m": FAST_M}
                a, b = (fn(y, d, seed=SEED, **kw) for y in (y_core, y_ref))
                out["worst_abs"] = max(float(np.abs(a[k] - b[k]).max()) for k in ("S1", "ST"))
                out["worst_fraction"] = out["worst_abs"] / 1e-4
        n5[kind] = out
    n3["pass"] = all(v["within"] == v["compared"] and v["failed_one_side"] == 0 and v["compared"]
                     for v in n3.values())
    worst = [v["worst_fraction"] for v in n5.values() if "worst_fraction" in v]
    n5["pass"] = bool(worst) and max(worst) <= 1.0
    return n3, n5


def within_g1_bound(ref: np.ndarray, y_ref: np.ndarray) -> np.ndarray:
    """Outputs whose spread over the design is within G1's bound of their whole trajectory (ACCEPTANCE.md B8, owner
    2026-12-28): ``ptp <= 1e-6 max|ref trajectory| + 1e-10``. ``ref``: ``(points, times, states)``; the first two
    elements of ``y_ref`` are norms (their own scope), the others each state's last value."""
    finite = np.nan_to_num(y_ref)
    scale = np.concatenate([np.abs(finite[:, :2]).max(axis=0), np.abs(np.nan_to_num(ref)).max(axis=(0, 1))])
    return np.ptp(finite, axis=0) <= REL * scale + 1e-10


def output_label(e: int) -> str:
    return ("l2", "l2_fold_change")[e] if e < 2 else f"last_value_of_state_{e - 2}"


def reference_metric(phoskintime: Path):
    """PhosKinTime's ``_compute_scalar_metric`` and its helper, taken from the source (the module is not imported:
    it loads the whole configuration)."""
    import pandas as pd

    path = phoskintime / "phoskintime" / "networkmodel" / "uncertainty" / "sensitivity.py"
    tree = ast.parse(path.read_text())
    keep = [f for f in tree.body if isinstance(f, ast.FunctionDef)
            and f.name in ("_safe_pred_values", "_compute_scalar_metric")]
    space = {"np": np, "pd": pd, "logger": None}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(path), "exec"), space)  # noqa: S102
    return lambda row, metric: space["_compute_scalar_metric"](
        *(pd.DataFrame({"pred_fc": part}) for part in np.array_split(row, 3)), metric=metric)


def part_n4(case: Case, ref) -> dict:
    v = case.core("morris")["values"]
    ns, nt = v.shape[2], v.shape[1]
    fc = gsa.fold_change(v, [([[i] for i in range(ns)], range(nt), 0)])
    worst = 0.0
    for data in (v.reshape(len(v), -1), fc):
        for metric in METRICS:
            got = gsa.scalar_metric(data, metric)
            for k, row in enumerate(data):
                if np.isnan(row).all():
                    continue
                want = ref(row, metric)
                worst = max(worst, abs(got[k] - want) / (1e-12 * abs(want) + 1e-300))
    return {"worst_fraction": float(worst), "pass": worst <= 1.0}


def overall(verdicts: dict) -> str:
    """the record's top-level status: fail if any part fails, else not run if any part is not run"""
    found = verdicts.values()
    return "fail" if "fail" in found else "not run" if "not run" in found else "pass"


def rejudge_n5(g1: Path, out_path: Path, names: list[str]) -> int:
    rec = json.loads(out_path.read_text())
    before = rec.setdefault("n5_before_rule_change", {"verdict": rec["verdicts"]["n5"], "mechanisms": {}})
    for name in names:
        _, n5 = part_n3_n5(Case(Job(g1 / name / "job.json")))
        before["mechanisms"].setdefault(name, rec["parts"]["n5"][name])
        rec["parts"]["n5"][name] = n5
        found = [r["pass"] for r in rec["parts"]["n5"].values() if "not_run" not in r]
        rec["verdicts"]["n5"] = "pass" if found and all(found) else "fail"
        rec["n5_rule"] = {"changed": "owner 2026-12-28 (ACCEPTANCE.md B8)",
                          "rejudged": sorted(before["mechanisms"]),
                          "command": "python -I gates/b8_gsa.py --g1 <g1 default start> --rejudge-n5 <mechanisms>"}
        rec["status"] = overall(rec["verdicts"])
        out_path.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"n5   {name:32} {'pass' if n5['pass'] else 'FAIL'} excluded "
              f"{ {k: len(v['excluded_within_g1_bound']) for k, v in n5.items() if k != 'pass'} }", flush=True)
    print(rec["verdicts"])
    return 0


def rerun_n3(g1: Path, out_path: Path, names: list[str]) -> int:
    rec = json.loads(out_path.read_text())
    before = rec.setdefault("n3_before_reference_change", {"mechanisms": {}})
    for name in names:
        n3, n5 = part_n3_n5(Case(Job(g1 / name / "job.json")))
        before["mechanisms"].setdefault(name, {"n3": rec["parts"]["n3"][name], "n5": rec["parts"]["n5"][name]})
        rec["parts"]["n3"][name], rec["parts"]["n5"][name] = n3, n5
        for p in ("n3", "n5"):
            found = [r["pass"] for r in rec["parts"][p].values() if "not_run" not in r]
            rec["verdicts"][p] = "pass" if found and all(found) else "fail"
        rec["n3_reference"] = {"changed": "owner 2026-12-28 (ACCEPTANCE.md B8)", "engine": "sbmlsim Scan",
                               "rtol": 1e-12, "atol": 1e-14, "rerun": sorted(before["mechanisms"]),
                               "others": "rtol 1e-10 / atol 1e-12",
                               "command": "python -I gates/b8_gsa.py --g1 <g1 default start> --rerun-n3 <mechanisms>"}
        rec["status"] = overall(rec["verdicts"])
        out_path.write_text(json.dumps(rec, indent=1) + "\n")
        worst = max(v["worst_fraction"] for k, v in n3.items() if k != "pass")
        print(f"n3   {name:32} {'pass' if n3['pass'] else 'FAIL'} worst {worst:.3g}; n5 "
              f"{'pass' if n5['pass'] else 'FAIL'}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True, help="G1 default-start work folder (read only)")
    ap.add_argument("--phoskintime", default=None, help="PhosKinTime v0.7.4 checkout (read only; part n4)")
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "b8_gsa.json"))
    ap.add_argument("--only", nargs="*", default=None, help="only these mechanisms")
    ap.add_argument("--rejudge-n5", nargs="*", default=None,
                    help="solve N5 again for these mechanisms of the result in --out (values are not stored there) "
                         "and replace their N5 entries; the earlier ones are kept under n5_before_rule_change")
    ap.add_argument("--rerun-n3", nargs="*", default=None,
                    help="N3 (and N5, same reference outputs) again for these mechanisms of the result in --out; the "
                         "earlier entries are kept under n3_before_reference_change")
    a = ap.parse_args()
    if a.rerun_n3 is not None:
        return rerun_n3(Path(a.g1), Path(a.out), a.rerun_n3)
    if a.rejudge_n5 is not None:
        return rejudge_n5(Path(a.g1), Path(a.out), a.rejudge_n5)
    paths = sorted(Path(a.g1).glob("*/job.json"))
    if a.only:
        paths = [p for p in paths if p.parent.name in a.only]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ref = reference_metric(Path(a.phoskintime)) if a.phoskintime else None
    rec = {"gate": "B8 global sensitivity", "protocol": "ACCEPTANCE.md, B8 global sensitivity", "seed": SEED,
           "core_module_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
           "jit": _core.jit_enabled(), "parts": {"e1": {"all": part_e1()}}}
    for path in paths:
        job = Job(path)
        case = Case(job) if job.names else None
        parts = ("e2", "n1", "n2", "n3", "n4", "n5")
        if case is None:
            res = {p: {"not_run": "no varying constant"} for p in parts}
        else:
            res = {"e2": part_e2(case), "n1": part_n1(case), "n2": part_n2(case)}
            res["n3"], res["n5"] = part_n3_n5(case)
            res["n4"] = part_n4(case, ref) if ref else {"not_run": "no --phoskintime"}
            res["e2"]["parameters"] = case.d
        for p in parts:
            rec["parts"].setdefault(p, {})[job.name] = res[p]
            print(f"{p:4} {job.name:32} {res[p].get('not_run') or ('pass' if res[p]['pass'] else 'FAIL')}",
                  flush=True)
        rec["verdicts"] = {}
        for p, found in rec["parts"].items():
            verdicts = [r["pass"] for r in found.values() if "not_run" not in r]
            rec["verdicts"][p] = "not run" if not verdicts else "pass" if all(verdicts) else "fail"
        rec["status"] = overall(rec["verdicts"])
        out_path.write_text(json.dumps(rec, indent=1) + "\n")
    print(rec.get("verdicts"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
