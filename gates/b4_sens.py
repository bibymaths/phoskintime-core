"""Gate B4 (ACCEPTANCE.md, B4 bullet; proposal docs/B4_ACCEPTANCE_PROPOSAL.md): trajectory sensitivities, design
rows, bands.

Parts (numbers as in the proposal):

- ``n`` (1, 2): per G1 mechanism at its ``start`` set, without and with one timed change, every parameter column of
  ``Model.sensitivities`` (rtol = atol = 1e-10) and of ``Model.design_rows`` (fold change to t = 0, ln values, floor
  1e-12, d / d ln θ) against converged central differences of ``Model.simulate`` at rtol 1e-13 / atol 1e-16 (G2's
  Jacobian rule, step halving, FD-noise rule). A design-row column exactly 0 passes without a difference only when
  its parameter is structurally absent from the rows' outputs (``Model.dependencies``; owner, 2026-12-28), else the
  same FD rule judges it ("FD-judged"). A design-row column that fails the rule is judged once more by the same rule
  against Richardson-extrapolated differences of solves at rtol 1e-14 / atol 1e-18 (owner, 2026-12-28), and one that
  still fails against the mpmath forward-mode derivative of ``b4_exact.py`` (owner, 2026-12-28); a column also passes
  within the roundoff allowance of 64 eps of the design matrix's largest sensitivity (owner, 2026-12-28);
- ``values`` (3): ``sensitivities``' values equal ``simulate``'s bits; ``design_rows``' values within 1e-12 relative
  of the same rows computed in NumPy from ``simulate``;
- ``bands`` (5): ``percentile_band`` and ``delta_band`` against PhosKinTime v0.7.4's ``sim/bands.py`` on the same
  inputs, 1e-6 relative, NaN at the same places;
- ``scores`` (6): PhosKinTime's ``fisher_summary`` of S from ``design_rows`` against that of PhosKinTime's current
  central differences (step 1e-4 and 5e-5 in ln θ, libroadrunner at rtol 1e-14 / atol 1e-18), within their error (step and tolerance differences).

Reads the exports in place; writes ids, counts and worst fractions only.

Run (the built module from ``python/``): ``.ref-env-074/bin/python -I gates/b4_sens.py --g1 runs/g1_12_def``
(``--parts``, ``--jobs``; writes ``gates/results/b4_sens.json``).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phoskintime_core import Model, _core  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b4_exact  # noqa: E402

CORE = {"rtol": 1e-10, "atol": 1e-10}
FD_TOL = {"rtol": 1e-13, "atol": 1e-16, "max_steps": 10**7}
REF_TOL = {"rtol": 1e-14, "atol": 1e-18, "max_steps": 10**7}  # the residual columns' reference
REF_STEP = 64.0  # its first step, in units of the plain differences' first step
JAC_REL, JAC_FLOOR = 1e-5, 1e-12
AGREE, NOISE, HALVINGS = 1e-7, 1e-6, 20
VALUE_REL = 1e-12
ROUNDOFF = 64.0  # the design rows' roundoff allowance, in eps of the design matrix's largest |sensitivity|
BAND_REL = 1e-6
FLOOR = 1e-12
N_ROW_STATES = 5
LIMITED = {"methylation_chain": 8}
#: design rows: "as_written" (the first 5 state selections) or "positive_t0" (the owner's amendment of 2026-12-28)
ROWS = {"mode": "positive_t0"}
SCORE_STEP = 1e-4  # PhosKinTime's JACOBIAN_STEP
# PhosKinTime's JACOBIAN_TOLERANCES, then two tighter levels (owner, 2026-12-28): the last is the reference
RR_LEVELS = ({"rtol": 1e-12, "atol": 1e-14}, {"rtol": 1e-13, "atol": 1e-16}, {"rtol": 1e-14, "atol": 1e-18})


def structural_zeros(model, row_outs, params, jac) -> list:
    """Indices of the columns of ``jac`` that are exactly 0 and proved so: the parameter is not in
    ``model.dependencies(row_outs)`` (owner, 2026-12-28). Every other column is judged by differences."""
    deps = set(model.dependencies(row_outs))
    return [k for k, p in enumerate(params) if p not in deps and np.all(jac[:, k] == 0.0)]


#: worker processes of the mpmath reference (pure Python: threads would run it one at a time)
EXACT = {"pool": None}


#: threads that compute one mechanism's columns side by side (--column-jobs; scheduling only, the same numbers)
COLUMNS = {"jobs": 1}


def exact_submit(model, consts, p, changes, rows) -> list:
    """The two runs (``b4_exact.TOLERANCES``) of the mpmath forward-mode derivative, in worker processes."""
    doc = json.loads(model.json)
    return [EXACT["pool"].submit(b4_exact.design_column, doc, consts, p, changes, rows, tol, FLOOR)
            for tol in b4_exact.TOLERANCES]


def exact_result(runs: list):
    """(column, status) of ``exact_submit``'s runs, or None where the model is not supported."""
    try:
        coarse, fine = (r.result() for r in runs)
    except b4_exact.Unsupported:
        return None
    agree = np.linalg.norm(fine - coarse) <= AGREE * max(np.linalg.norm(fine), JAC_FLOOR)
    return fine, "converged" if agree else "not converged"


def load(job_path: Path):
    job = json.loads(job_path.read_text())
    model = Model.from_json(Path(job["model"]).read_text())
    cases = job["cases"]
    start = next(c for c in cases if c["name"] == "start")
    consts = dict(start["constants"])
    varying = sorted(k for k in consts if len({json.dumps(c["constants"].get(k)) for c in cases}) > 1)
    params = varying[: LIMITED.get(job_path.parent.name, len(varying))]
    times = [float(t) for t in start["times"]]
    sel = list(start["selections"])
    tc = times[7]
    change = [(tc, {params[0]: 2.0 * consts[params[0]], params[1]: 0.5 * consts[params[1]]})]
    states = set(model.state_ids)
    cand = [s for s in sel if s in states]
    if ROWS["mode"] == "positive_t0":
        # amendment (owner, 2026-12-28): the first states positive at t = 0 in the start set (fold change defined)
        y_t0 = model.simulate([0.0], constants=consts, selections=cand)[0] if cand else []
        cand = [s for s, v in zip(cand, y_t0) if v > 0.0]
    row_out = cand[:N_ROW_STATES]
    rows = [(s, t) for s in row_out for t in times if t > 0.0]
    return job, model, cases, consts, params, times, sel, change, rows


def converged_column(f, theta: float, log: bool, richardson: bool = False):
    """Central differences of f at theta with G2's halving rule: (column, status) where status is "converged",
    "noise" (the owner's FD-noise rule) or "not converged". With ``richardson`` the sequence is the extrapolation
    (4 D(h/2) - D(h)) / 3 from a first step ``REF_STEP`` times larger."""
    x0 = math.log(theta) if log else theta
    # in ln θ the step is relative already: |ln θ| near 0 (θ near 1) must not shrink it (amendment 2026-12-28)
    h = 1e-3 * max(abs(x0), 1.0 if log else 1e-3)
    to = (lambda x: math.exp(x)) if log else (lambda x: x)

    def diff(h):
        return (np.asarray(f(to(x0 + h))) - np.asarray(f(to(x0 - h)))).ravel() / (2.0 * h)

    if richardson:
        h *= REF_STEP
        cache = {}

        def cached(h):
            if h not in cache:
                cache[h] = diff(h)
            return cache[h]

        def col(h):
            return (4.0 * cached(h / 2.0) - cached(h)) / 3.0
    else:
        col = diff

    prev = col(h)
    best = (math.inf, prev)
    for _ in range(HALVINGS):
        h /= 2.0
        cur = col(h)
        n = np.linalg.norm(cur)
        change = np.linalg.norm(cur - prev) / n if n > 0 else (0.0 if np.linalg.norm(prev) == 0 else math.inf)
        if change <= AGREE:
            return cur, "converged"
        if change < best[0]:
            best = (change, cur)
        prev = cur
    if best[0] <= NOISE:
        return best[1], "noise"
    return best[1], "not converged"


class Worst:
    def __init__(self):
        self.n = self.failed = self.not_converged = self.noise = self.structural = self.richardson = self.exact = self.allowed = 0
        self.worst = 0.0

    def add(self, frac: float, status: str, allowed: bool = False):
        self.n += 1
        self.noise += status == "noise"
        if status == "not converged":
            self.not_converged += 1
            self.failed += 1
        elif not frac <= 1.0:
            if allowed:
                self.allowed += 1
                return  # its fraction of the relative bound says nothing: the column passed by the allowance
            self.failed += 1
        self.worst = max(self.worst, frac) if math.isfinite(frac) else math.inf

    def add_structural(self):
        self.n += 1
        self.structural += 1

    def merge(self, o):
        self.richardson += o.richardson
        self.exact += o.exact
        self.allowed += o.allowed
        self.structural += o.structural
        self.n += o.n
        self.failed += o.failed
        self.not_converged += o.not_converged
        self.noise += o.noise
        self.worst = max(self.worst, o.worst)

    def record(self, design: bool = False):
        extra = {"structural_zero": self.structural, "fd_judged": self.n - self.structural,
                 "richardson_judged": self.richardson, "exact_judged": self.exact,
                 "roundoff_allowance": self.allowed} if design else {}
        return {**extra, "columns": self.n, "pass": self.n - self.failed, "fail": self.failed,
                "not_converged": self.not_converged, "fd_noise_rule": self.noise,
                "worst_fraction_of_bound": self.worst}


def fraction(core_col, fd_col) -> float:
    bound = JAC_REL * max(np.linalg.norm(fd_col), JAC_FLOOR)
    return float(np.linalg.norm(np.asarray(core_col).ravel() - fd_col) / bound)


def roundoff(core_col, fd_col, scale) -> bool:
    """Every entry within ``ROUNDOFF`` eps of the design matrix's largest |sensitivity| (``scale``; owner,
    2026-12-28, design rows only)."""
    diff = np.abs(np.asarray(core_col).ravel() - fd_col)
    return bool(np.all(diff <= ROUNDOFF * np.finfo(float).eps * scale))


def column_check(w: Worst, core_col, fd_col, status, scale=None):
    allowed = scale is not None and roundoff(core_col, fd_col, scale)
    w.add(fraction(core_col, fd_col), status, allowed)


def row_values(y: np.ndarray, times, outs, rows):
    """ln of the fold change to t = 0, floored, of each row from a simulation at ``times`` x ``outs``."""
    vals = []
    for o, t in rows:
        s = outs.index(o)
        v = y[times.index(t), s] / y[times.index(0.0), s]
        vals.append(math.log(max(v, FLOOR)))
    return np.asarray(vals)


# --------------------------------------------------------------------------------------------- n and values

def n_mechanism(job_path: Path, trajectory: bool = True) -> tuple:
    name = job_path.parent.name
    _, model, _, consts, params, times, sel, change, rows = load(job_path)
    out = {}
    vals = {"sens_cases": 0, "sens_same_bits": 0, "rows_cases": 0, "rows_within": 0, "rows_worst_rel": 0.0}
    row_times = sorted({t for _, t in rows} | {0.0})
    row_outs = list(dict.fromkeys(o for o, _ in rows))
    structural, residual = {}, []
    for label, ch in (("no_change", []), ("change", change)):
        # 1: trajectory columns
        if trajectory:
            y, jac = model.sensitivities(times, params, selections=sel, constants=consts, changes=ch, **CORE)
            ref = model.simulate(times, constants=consts, changes=ch, selections=sel, **CORE)
            vals["sens_cases"] += 1
            vals["sens_same_bits"] += int(y.tobytes() == ref.tobytes())
            w = Worst()

            def trajectory_column(k):
                p = params[k]

                def f(v):
                    c = dict(consts)
                    c[p] = v
                    return model.simulate(times, constants=c, changes=ch, selections=sel, **FD_TOL)

                return converged_column(f, consts[p], log=False)

            with ThreadPoolExecutor(max_workers=COLUMNS["jobs"]) as cols:
                for k, (fd, status) in enumerate(cols.map(trajectory_column, range(len(params)))):
                    column_check(w, jac[:, :, k], fd, status)
            out[f"trajectory_{label}"] = w
        # 2: design-row columns
        v, jr = model.design_rows(rows, params, constants=consts, changes=ch, fold_change=0.0, log_values=True,
                                  floor=FLOOR, log_parameters=True, **CORE)
        yv = model.simulate(row_times, constants=consts, changes=ch, selections=row_outs, **CORE)
        want = row_values(yv, row_times, row_outs, rows)
        rel = float(np.max(np.abs(v - want) / np.maximum(np.abs(want), 1e-300))) if len(want) else 0.0
        vals["rows_cases"] += 1
        vals["rows_within"] += int(rel <= VALUE_REL)
        vals["rows_worst_rel"] = max(vals["rows_worst_rel"], rel)
        w = Worst()
        zero = structural_zeros(model, row_outs, params, jr)
        structural[f"design_{label}"] = zero
        scale = np.abs(jr).max()
        def design_column(k):
            """(column, status, judged by Richardson, the exact reference's runs or None)."""
            p = params[k]

            def g(val, tol=FD_TOL):
                c = dict(consts)
                c[p] = val
                yy = model.simulate(row_times, constants=c, changes=ch, selections=row_outs, **tol)
                return row_values(yy, row_times, row_outs, rows)

            def failing(fd, status):
                return status == "not converged" or not (fraction(jr[:, k], fd) <= 1.0 or roundoff(jr[:, k], fd, scale))

            fd, status = converged_column(g, consts[p], log=True)
            if not failing(fd, status):
                return fd, status, False, None
            # the residual columns' more accurate reference, the same rule (owner, 2026-12-28)
            fd, status = converged_column(lambda v: g(v, tol=REF_TOL), consts[p], log=True, richardson=True)
            runs = exact_submit(model, consts, p, ch, rows) if failing(fd, status) else None
            return fd, status, True, runs

        with ThreadPoolExecutor(max_workers=COLUMNS["jobs"]) as cols:
            judged = [k for k in range(len(params)) if k not in zero]
            results = dict(zip(judged, cols.map(design_column, judged)))
        for k in range(len(params)):
            if k in zero:
                w.add_structural()
                continue
            fd, status, richardson, runs = results[k]
            w.richardson += richardson
            if runs is not None:
                # judged after every column, so that a mechanism's references run side by side
                residual.append((w, jr[:, k], scale, fd, status, runs))
                continue
            column_check(w, jr[:, k], fd, status, scale)
        out[f"design_{label}"] = w
    for w, column, scale, fd, status, runs in residual:
        ref = exact_result(runs)
        if ref is not None:
            w.exact += 1
            fd, status = ref
        column_check(w, column, fd, status, scale)
    print(f"n      {name:32} " + "  ".join(f"{k} {x.failed}/{x.n} worst {x.worst:.3g}" for k, x in out.items()),
          flush=True)
    return name, out, vals, len(params), structural


def n_part(g1: Path, jobs: int, trajectory: bool = True) -> tuple:
    rec, total = {"mechanisms": {}}, {}
    values = {"sens_cases": 0, "sens_same_bits": 0, "rows_cases": 0, "rows_within": 0, "rows_worst_rel": 0.0}
    # the biggest first (the 1060-state mechanism dominates)
    paths = sorted(g1.glob("*/job.json"), key=lambda p: (p.parent.name not in LIMITED, p.parent.name))
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=spawn) as exact, ThreadPoolExecutor(max_workers=jobs) as pool:
        EXACT["pool"] = exact
        for name, out, vals, npar, structural in pool.map(lambda p: n_mechanism(p, trajectory), paths):
            rec["mechanisms"][name] = {"parameters": npar, "structural_zero_columns": structural,
                                       **{k: w.record(k.startswith("design_")) for k, w in out.items()}}
            for k, w in out.items():
                total.setdefault(k, Worst()).merge(w)
            for k in ("sens_cases", "sens_same_bits", "rows_cases", "rows_within"):
                values[k] += vals[k]
            values["rows_worst_rel"] = max(values["rows_worst_rel"], vals["rows_worst_rel"])
    rec["total"] = {k: w.record(k.startswith("design_")) for k, w in total.items()}
    rec["verdict"] = "pass" if all(w.failed == 0 for w in total.values()) else "fail"
    values["verdict"] = ("pass" if values["sens_same_bits"] == values["sens_cases"]
                         and values["rows_within"] == values["rows_cases"] else "fail")
    return rec, values


# ------------------------------------------------------------------------------------------------- bands

def rel_ok(got, want):
    got, want = np.asarray(got, float), np.asarray(want, float)
    nan_same = bool(np.array_equal(np.isnan(got), np.isnan(want)))
    m = ~np.isnan(want) & ~np.isnan(got)
    frac = (np.abs(got[m] - want[m]) / (BAND_REL * np.maximum(np.abs(want[m]), 1e-300)))
    return nan_same, float(frac.max()) if frac.size else 0.0


def bands_mechanism(job_path: Path) -> tuple:
    from phoskintime.networkmodel.sim import bands

    name = job_path.parent.name
    _, model, cases, consts, params, times, sel, _, _ = load(job_path)
    sets = [c["constants"] for c in cases]
    curves, errors = model.simulate_batch(times, sets, selections=sel, step_control="per_lane")
    ok = [e is None for e in errors]
    y, jac = model.sensitivities(times, params, selections=sel, constants=consts, log_parameters=True, **CORE)
    thetas = np.log(np.array([[s[p] for p in params] for s in sets]))
    cov = bands.covariance(thetas, shrink=0.1)
    n = worst = bad = 0
    for level in (0.68, 0.9, 0.95):
        for s in range(len(sel)):
            pairs = [zip(_core.percentile_band(curves[:, :, s], level=level),
                         bands.percentile_band(curves[:, :, s], level=level))]
            for log_state in (True, False):
                pairs.append(zip(_core.delta_band(y[:, s], jac[:, s, :], cov, level=level, log_state=log_state),
                                 bands.delta_band(y[:, s], jac[:, s, :], cov, level=level, log_state=log_state)))
            for pair in pairs:
                for got, want in pair:
                    nan_same, frac = rel_ok(got, want)
                    n += 1
                    bad += int(not nan_same or frac > 1.0)
                    worst = max(worst, frac)
    print(f"bands  {name:32} {bad}/{n} worst {worst:.3g} (failed draws {ok.count(False)})", flush=True)
    return name, {"arrays": n, "fail": bad, "worst_fraction_of_bound": worst, "failed_draws": ok.count(False)}


def bands_part(g1: Path, jobs: int) -> dict:
    rec = {"mechanisms": {}}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, r in pool.map(bands_mechanism, sorted(g1.glob("*/job.json"))):
            rec["mechanisms"][name] = r
    rec["arrays"] = sum(r["arrays"] for r in rec["mechanisms"].values())
    rec["fail"] = sum(r["fail"] for r in rec["mechanisms"].values())
    rec["worst_fraction_of_bound"] = max(r["worst_fraction_of_bound"] for r in rec["mechanisms"].values())
    rec["verdict"] = "pass" if rec["fail"] == 0 else "fail"
    return rec


# ------------------------------------------------------------------------------------------------ scores

def scores_mechanism(job_path: str) -> tuple:
    import libsbml
    import roadrunner
    from phoskintime.networkmodel.uncertainty.sensitivity_matrix import fisher_summary

    job_path = Path(job_path)
    name = job_path.parent.name
    _, model, _, consts, params, _, _, _, rows = load(job_path)
    row_times = sorted({t for _, t in rows} | {0.0})
    row_outs = list(dict.fromkeys(o for o, _ in rows))
    _, s_core = model.design_rows(rows, params, constants=consts, fold_change=0.0, log_values=True, floor=FLOOR,
                                  log_parameters=True, **CORE)
    sbml = (job_path.parent / "draws" / "start" / "model.xml").read_text(encoding="utf-8")
    base_doc = libsbml.readSBMLFromString(sbml)
    base_model = base_doc.getModel()
    rr = roadrunner.RoadRunner(sbml)

    def tolerance(level: dict):
        rr.integrator.relative_tolerance = level["rtol"]
        rr.integrator.absolute_tolerance = level["atol"]

    tolerance(RR_LEVELS[-1])
    rr.integrator.maximum_num_steps = 10**7
    for p in params:
        assert base_model.getParameter(p) is not None and base_model.getInitialAssignment(p) is None, "a parameter"

    def run(c: dict) -> np.ndarray:
        # every parameter back at the start set, then the point's; species and initial assignments from them
        rr.resetToOrigin()
        for p in params:
            # as initial values, so that resetAll evaluates the initial assignments that read them again
            # (a plain setValue + reset keeps the start set's assigned values; rr.setValue("init(..)") is slow)
            rr.model[f"init({p})"] = float(c[p])
        rr.resetAll()
        res = np.asarray(rr.simulate(times=row_times, selections=row_outs))
        return row_values(res, row_times, row_outs, rows)

    start_check = run(consts)

    def fd(h):
        cols = []
        for p in params:
            up, dn = dict(consts), dict(consts)
            up[p] = consts[p] * math.exp(h)
            dn[p] = consts[p] * math.exp(-h)
            cols.append((run(up) - run(dn)) / (2.0 * h))
        return np.stack(cols, axis=1)

    s_h, s_h2 = fd(SCORE_STEP), fd(SCORE_STEP / 2)
    tolerance(RR_LEVELS[-2])
    s_mid = fd(SCORE_STEP)
    zero = structural_zeros(model, row_outs, params, s_core)
    # amendment (owner, 2026-12-28): the parameters the rows depend on (a nonzero core or FD column); singular values
    # above rank_tol * sigma_1 only; log_det_F and sd_ln only at full rank, else both -inf / inf
    keep = np.any(s_core != 0.0, axis=0) | np.any(s_h != 0.0, axis=0)
    # amendment (owner, 2026-12-28): a column proved 0 is not one the rows depend on, whatever the differences show
    keep[zero] = False
    s_core, s_h, s_h2, s_mid = s_core[:, keep], s_h[:, keep], s_h2[:, keep], s_mid[:, keep]
    a, b, c, m = (fisher_summary(s, rank_tol=1e-6) for s in (s_core, s_h, s_h2, s_mid))
    n = fail = fail_step = 0
    worst = 0.0
    rank_equal = a["rank"] == b["rank"]
    full = b["rank"] == int(keep.sum())

    def compare(u, v, half, middle):
        nonlocal n, fail, fail_step, worst
        n += 1
        bound = max(2.0 * max(abs(v - half), abs(v - middle)), 1e-6 * abs(v))
        frac = abs(u - v) / bound if bound > 0 else (0.0 if u == v else math.inf)
        fail += int(not frac <= 1.0)
        fail_step += int(not abs(u - v) <= max(2.0 * abs(v - half), 1e-6 * abs(v)))
        worst = max(worst, frac)

    sa, sb, sc, sm = (np.asarray(d["singular_values"], float) for d in (a, b, c, m))
    for u, v, half, middle in zip(sa, sb, sc, sm):
        if v > 1e-6 * sb[0]:
            compare(u, v, half, middle)
    # amendment (owner, 2026-12-28): at deficient rank only the rank is compared, not log_det_F and sd_ln
    if full:
        compare(a["log_det_F"], b["log_det_F"], c["log_det_F"], m["log_det_F"])
        for u, v, half, middle in zip(a["sd_ln"], b["sd_ln"], c["sd_ln"], m["sd_ln"]):
            compare(u, v, half, middle)
    # the roadrunner rows at the start against the core's values (a check of the reference itself)
    v_core, _ = model.design_rows(rows, params, constants=consts, fold_change=0.0, log_values=True, floor=FLOOR,
                                  **CORE)
    ref_rel = float(np.max(np.abs(start_check - v_core) / np.maximum(np.abs(start_check), 1e-300)))
    print(f"scores {name:32} rank {'=' if rank_equal else '!='} {fail}/{n} worst {worst:.3g} (ref rows {ref_rel:.2g})",
          flush=True)
    return name, {"parameters": int(keep.size), "parameters_kept": int(keep.sum()), "full_rank": bool(full),
                  "structural_zero_columns": zero, "fd_judged": int(keep.size) - len(zero),
                  "scores": n, "fail": fail + int(not rank_equal), "fail_step_estimate_only": fail_step + int(not rank_equal), "rank_equal": rank_equal,
                  "worst_fraction_of_bound": worst, "reference_rows_rel_to_core": ref_rel}


def scores_part(g1: Path, jobs: int) -> dict:
    rec = {"mechanisms": {}}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for name, r in pool.map(scores_mechanism, [str(p) for p in sorted(g1.glob("*/job.json"))]):
            rec["mechanisms"][name] = r
    rec["scores"] = sum(r["scores"] for r in rec["mechanisms"].values())
    rec["fail"] = sum(r["fail"] for r in rec["mechanisms"].values())
    rec["fail_step_estimate_only"] = sum(r["fail_step_estimate_only"] for r in rec["mechanisms"].values())
    rec["worst_fraction_of_bound"] = max(r["worst_fraction_of_bound"] for r in rec["mechanisms"].values())
    rec["verdict"] = "pass" if rec["fail"] == 0 else "fail"
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", type=Path, required=True)
    ap.add_argument("--parts", default="n,bands,scores")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--column-jobs", type=int, default=1, help="threads per mechanism for its columns (part n)")
    ap.add_argument("--rows", choices=("positive_t0", "as_written"), default="positive_t0")
    ap.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "b4_sens.json")
    a = ap.parse_args()
    ROWS["mode"] = a.rows
    COLUMNS["jobs"] = a.column_jobs
    rec = json.loads(a.out.read_text()) if a.out.is_file() else {}
    rec.update({
        "gate": "B4 trajectory sensitivities, bands, design rows",
        "core_module_version": _core.__version__,
        "jit": _core.jit_enabled(),
        "tolerance": {"jacobian_column_rel": JAC_REL, "fd_agree": AGREE, "fd_noise": NOISE, "halvings": HALVINGS,
                      "values_rel": VALUE_REL, "bands_rel": BAND_REL, "scores": "max(2 error estimate, 1e-6 rel), estimate max of the step and tolerance-level differences; amendment 2026-12-28: parameters the rows depend on, singular values above rank_tol sigma_1, log_det_F and sd_ln at full rank only"},
        "core_settings": CORE, "fd_settings": {k: v for k, v in FD_TOL.items() if k != "max_steps"},
        "residual_reference": {"method": "Richardson-extrapolated central differences", "first_step_factor": REF_STEP,
                               **{k: v for k, v in REF_TOL.items() if k != "max_steps"}},
        "score_reference": {"engine": "libroadrunner", "tolerance_levels": list(RR_LEVELS), "step_ln": SCORE_STEP},
        "design_rows": a.rows,
        "limited_parameters": {"methylation_chain": LIMITED["methylation_chain"]},
    })
    cmd = rec.setdefault("command", [])
    for part in a.parts.split(","):
        t = time.time()
        if part == "n":
            rec["n"], rec["values"] = n_part(a.g1, a.jobs)
        elif part == "design":
            # the design-row columns and values alone (check 2, the rows of check 3), e.g. after a change of the rows
            rec["design"], rec["values_design"] = n_part(a.g1, a.jobs, trajectory=False)
        elif part == "bands":
            rec["bands"] = bands_part(a.g1, a.jobs)
        elif part == "scores":
            rec["scores"] = scores_part(a.g1, a.jobs)
        else:
            raise SystemExit(f"unknown part {part}")
        rec.setdefault("wall_s", {})[part] = round(time.time() - t, 1)
        line = f"python -I gates/b4_sens.py --g1 <runs/g1_12_def> --parts {part} --jobs {a.jobs} --rows {a.rows}"
        if line not in cmd:
            cmd.append(line)
        a.out.write_text(json.dumps(rec, indent=1) + "\n")


if __name__ == "__main__":
    main()
