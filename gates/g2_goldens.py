"""Gate G2 (goldens): PhosKinTime's goldens (v0.7.4, read from the reference checkout at run time) reproduced by the
core at the G2 tolerance ``|core - ref| <= 1e-6 * max(|ref|, 1e-300)``, value by value, the core at
rtol = atol = 1e-10 (ACCEPTANCE.md G2).

The reference (owner decision 2026-12-25) is PhosKinTime v0.7.4 itself on each golden's inputs
(``gates/g2_goldens_ref.py``): integration-dependent values at rtol = atol = 1e-12, the rhs Jacobian from its
derivative code, prior terms from its objective (not ``Prior.term``). Where the rerun reproduces a stored golden that
the core misses, the fail stands. The comparison with the stored files stays in the result
(``diagnostic_stored_golden``), and so does the rerun against the stored files (``v074_rerun_vs_stored``). A value the
rerun cannot produce is ``not run``; no other reference replaces it.

What the core is given: the model PhosKinTime writes (``phoskintime_core.export.export_plan`` for rates, the golden
SBML files for trajectories) and the PEtab v1 problem PhosKinTime exports at the golden's θ
(``exchange.petab.export_problem``, log coordinates), imported by ``phoskintime_core.petab_import``. The core
evaluates them: ``pktcore-run`` (trajectories, observables) and the probe of ``gates/g2_order.py`` (the library's
``Problem::evaluate``, ``Compiled::rhs`` / ``state_jacobian``), sdirk4.

PhosKinTime's likelihood-mode terms are compared through the offset PhosKinTime states for its own export
(``phoskintime_reference.json`` ``constant_offset``) and the priors' constants of the core's objective
(``crates/pkt-problem/src/prior.rs``, PEtab v1 as petab 0.11 has it; :func:`prior_constants`): data = nll -
prior_cost - Σ ln(sd √2π) - Σ ln Z - Σ ln(b' - a') - ln det L - offset, with the truncation masses Z of the normal
priors and the uniform intervals clipped to the bounds, estimated parameters only. PhosKinTime's prior term is the
core's after subtracting the computed constant of that definition (ACCEPTANCE.md "Priors, one method"): prior =
prior_cost + Σ ln(sd √2π) + ln det L (likelihood mode), plus the terms of fixed parameters' priors, which the core no
longer counts. ``main`` checks the constants on an invented problem first (:func:`self_check`).

A golden (or a part of one) the core has no counterpart for is listed with the reason; it is not a pass. A value that
fails at the gate tolerance stays a fail; the core at rtol 1e-12 / atol 1e-14 is recorded beside it as a diagnosis only.

The result file holds counts, positions and differences: no names, no golden values except the size of a failing one,
no local paths.

Run (after ``cargo build --release -p pkt-cli``)::

    <ref-env-074>/bin/python -I -B gates/g2_goldens.py --work <scratch dir>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("g2_order", Path(__file__).resolve().with_name("g2_order.py"))
go = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(go)
ROOT, PKT, FAMILIES = go.ROOT, go.PKT, go.FAMILIES
_rspec = importlib.util.spec_from_file_location("g2_goldens_ref", Path(__file__).resolve().with_name("g2_goldens_ref.py"))
gr = importlib.util.module_from_spec(_rspec)
_rspec.loader.exec_module(gr)

TOL = 1e-6
GATE_TOL = (1e-10, 1e-10)  # rtol, atol of the core (ACCEPTANCE.md G2)
DIAG_TOL = (1e-12, 1e-14)
MODALITY = {"protein": "protein", "rna": "mrna", "mrna": "mrna", "phospho": "phospho", "psite": "phospho",
            "state": "phospho"}  # obs_state_*: a phospho row with a State


def num(v) -> float:
    """A number from the core's JSON (serde writes a non-finite one as null)."""
    return math.nan if v is None else float(v)


def as_float(v) -> float:
    """A golden value: a float or a ``float.hex`` string."""
    return float.fromhex(v) if isinstance(v, str) else float(v)


def misses(value: float, ref: float) -> bool:
    """``value`` outside the gate tolerance of ``ref``; ±inf matches only the same infinity, NaN matches nothing."""
    if value == ref:
        return False
    if not math.isfinite(ref) or not math.isfinite(value):
        return True
    return not abs(value - ref) <= TOL * max(abs(ref), 1e-300)


def compare(table: dict, quantity: str, value: float, ref: float, fail: bool | None = None) -> None:
    """Count one value in ``table[quantity]``. ``fail``: the verdict (``Stats.add`` passes it); without it the
    comparison is a diagnostic one (a stored file against a rerun), where NaN equals NaN."""
    d = table.setdefault(quantity, {"n": 0, "n_fail": 0, "worst_rel": 0.0, "max_abs_diff": 0.0})
    if fail is None:
        fail = misses(value, ref) and not (math.isnan(value) and math.isnan(ref))
    d["n"] += 1
    if value != ref and math.isfinite(ref) and math.isfinite(value):
        diff = abs(value - ref)
        d["worst_rel"] = max(d["worst_rel"], min(diff / max(abs(ref), 1e-300), sys.float_info.max))
        d["max_abs_diff"] = max(d["max_abs_diff"], min(diff, sys.float_info.max))
        if fail:
            d["max_abs_diff_of_fails"] = max(d.get("max_abs_diff_of_fails", 0.0), diff)
            d["max_abs_ref_of_fails"] = max(d.get("max_abs_ref_of_fails", 0.0), abs(ref))
            if ref == 0.0:
                d["fails_with_ref_0"] = d.get("fails_with_ref_0", 0) + 1
    elif fail:
        d["non_finite_fails"] = d.get("non_finite_fails", 0) + 1
    if fail:
        d["n_fail"] += 1


def total(table: dict) -> tuple[int, int, float]:
    return (sum(d["n"] for d in table.values()), sum(d["n_fail"] for d in table.values()),
            max((d["worst_rel"] for d in table.values()), default=0.0))


class Stats:
    """Value-by-value comparison per quantity. ``q``: the verdict (core against the v0.7.4 rerun; where the rerun
    reproduces the stored golden that the core misses, the fail stands). ``stored``: core against the stored golden
    (diagnostic). ``repro``: the rerun against the stored golden. ``diag``: the core at the tighter tolerance (not
    gated); ``imp``: values the importer (not the core) produced (recorded, not counted). ``norun``: values without a
    reference (the rerun gave none, or it is NaN, which says nothing)."""

    def __init__(self):
        self.q: dict[str, dict] = {}
        self.diag: dict[str, dict] = {}
        self.imp: dict[str, dict] = {}
        self.stored: dict[str, dict] = {}
        self.repro: dict[str, dict] = {}
        self.norun: dict[str, int] = {}

    def add(self, quantity: str, core, ref, *, stored=None, rerun=None, stands: bool = True, diag: bool = False,
            importer: bool = False):
        """``ref``: the reference (None: v0.7.4 gave no value). ``stored``: the stored golden's value. ``rerun``: what
        v0.7.4 gives for the stored field when that is not the reference (prior terms). ``stands=False``: the stored
        field is not the reference quantity (``Prior.term``), so a miss of it alone is no fail."""
        if importer and diag:
            return
        core = num(core)
        ref = None if ref is None else as_float(ref)
        stored = None if stored is None else as_float(stored)
        if ref is not None and stored is not None and not math.isfinite(ref) and math.isfinite(stored):
            ref = None  # the rerun failed for this value: not a reference
        rerun = ref if rerun is None else as_float(rerun)
        if ref is not None and math.isnan(ref):
            ref = None  # a NaN reference cannot be matched: not run
        if stored is not None and not diag and not importer:
            compare(self.stored, quantity, core, stored)
            if rerun is None:
                self.repro.setdefault(quantity, {"n": 0, "n_fail": 0, "worst_rel": 0.0, "max_abs_diff": 0.0})
                self.repro[quantity]["n"] += 1
                self.repro[quantity]["n_fail"] += 1
            else:
                compare(self.repro, quantity, rerun, stored)
        if ref is None:
            if not diag and not importer:
                self.norun[quantity] = self.norun.get(quantity, 0) + 1
            return
        table = self.imp if importer else self.diag if diag else self.q
        fail = misses(core, ref)
        if not fail and stands and stored is not None and not importer:
            if not misses(ref, stored) and misses(core, stored):
                fail = True
                d = table.setdefault(quantity, {"n": 0, "n_fail": 0, "worst_rel": 0.0, "max_abs_diff": 0.0})
                d["fails_on_a_reproduced_stored_golden"] = d.get("fails_on_a_reproduced_stored_golden", 0) + 1
        compare(table, quantity, core, ref, fail)

    def missing(self, quantity: str, n: int = 1, *, diag: bool = False):
        d = (self.diag if diag else self.q).setdefault(
            quantity, {"n": 0, "n_fail": 0, "worst_rel": 0.0, "max_abs_diff": 0.0})
        d["n"] += n
        d["n_fail"] += n
        d["no_core_value"] = d.get("no_core_value", 0) + n

    def n_fail(self) -> int:
        return total(self.q)[1]


def stored_fields(stats: Stats | None) -> dict:
    """The two comparisons with the stored golden file, beside the verdict."""
    out = {}
    if stats is None:
        return out
    if stats.repro:
        n, bad, worst = total(stats.repro)
        out["v074_rerun_vs_stored"] = {"reproduces": bad == 0, "n": n, "n_differ": bad, "worst_rel": worst,
                                       "quantities": stats.repro}
    if stats.stored:
        n, bad, worst = total(stats.stored)
        out["diagnostic_stored_golden"] = {"n": n, "n_fail": bad, "worst_rel": worst, "quantities": stats.stored}
    return out


def item(golden: str, stats: Stats | None = None, *, reason: str = "", in_scope: bool = True, status: str = "",
         **extra) -> dict:
    """One golden (or part of one) of the result: pass, fail, refused or not run. ``in_scope=False``: the core has no
    counterpart (listed with the reason, never a pass)."""
    out = {"golden": golden, "in_scope": in_scope}
    if stats is not None and stats.q:
        n, bad, worst = total(stats.q)
        out.update(status=status or ("fail" if bad else "not run" if stats.norun else "pass"), n=n, n_fail=bad,
                   worst_rel=worst, quantities=stats.q)
        if stats.diag:
            _, bad, worst = total(stats.diag)
            out["diagnostic_at_rtol_1e-12"] = {"n_fail": bad, "worst_rel": worst, "quantities": stats.diag}
    else:
        out["status"] = status or "not run"
    if stats is not None and stats.norun:
        out["values_without_reference (not run)"] = stats.norun
        reason = reason or "no reference for some values: the v0.7.4 rerun gave none, or NaN"
    out.update(stored_fields(stats))
    if stats is not None and stats.imp:
        out["importer_values (not counted)"] = stats.imp
    if reason:
        out["reason"] = reason
    out.update(extra)
    return out


def refused(golden: str, feature: str, stats: Stats | None = None, **extra) -> dict:
    """A golden the core refuses; ``stats`` only carries the rerun against the stored file."""
    return item(golden, status="refused", reason=f"the core refuses it by name: {feature}", feature=feature,
                **stored_fields(stats), **extra)


def repro_terms(stats: Stats, ref: dict, stored: dict) -> None:
    """The rerun against the stored terms only (no core values: a refused golden)."""
    for k in ("objective", "data_term", "prior_term"):
        compare(stats.repro, k, as_float(ref[k]), as_float(stored[k]))
    for k, v in stored.get("breakdown", {}).items():
        if k in ref["breakdown"]:
            compare(stats.repro, f"breakdown.{k}", as_float(ref["breakdown"][k]), as_float(v))


_ROWLESS = ("uniform",)  # a prior without a residual row (crates/pkt-problem/src/prior.rs), besides pSU on lin


def _upper_tail(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def ln_mass_normal(mu: float, sd: float, lo: float, hi: float) -> float:
    """ln Z, the mass of normal(mu, sd) in [lo, hi], from the tail away from the mean (as the core computes it)."""
    a, b = (lo - mu) / sd, (hi - mu) / sd
    if a >= 0.0:
        return math.log(_upper_tail(a) - _upper_tail(b))
    if b <= 0.0:
        return math.log(_upper_tail(-b) - _upper_tail(-a))
    return math.log1p(-(_upper_tail(-a) + _upper_tail(b)))


def prior_constants(doc: dict) -> dict:
    """The θ-independent prior terms of the core's nll beyond ``prior_cost`` (crates/pkt-problem/src/prior.rs), for
    the priors this gate meets (on the linear value: ``normal``, ``parameterScaleNormal`` / ``parameterScaleUniform``
    of a ``lin`` parameter, ``uniform``); another prior raises (its change-of-variables term is not a constant of
    this form), as does a correlated block with a fixed member (the core conditions on it).

    ``norm``: Σ ln(sd √2π), ``ln_z``: Σ ln Z (the truncation to the bounds), ``uniform``: Σ ln(min(b, ub) - max(a,
    lb)), over the estimated parameters; ``fixed_quad`` and ``fixed_norm``: Σ ½ ((v - mu) / sd)² and Σ ln(sd √2π) of
    the fixed parameters' normal priors at their nominal values (not in the core's objective; PhosKinTime's)."""
    out = dict.fromkeys(("norm", "ln_z", "uniform", "fixed_quad", "fixed_norm"), 0.0)
    estimated = {p["id"]: bool(p.get("estimate")) for p in doc["parameters"]}
    for pair in doc.get("prior_correlation") or []:
        if not all(estimated.get(str(i), False) for i in pair[:2]):
            raise RuntimeError("prior_constants: a correlated prior on a fixed parameter (the core conditions on it)")
    for p in doc["parameters"]:
        pr = p.get("prior")
        if pr is None:
            continue
        kind, scale = pr["type"], p["scale"]
        linear = kind in ("normal", "uniform") or (kind.startswith("parameterScale") and scale == "lin")
        if not linear or kind.endswith(("Laplace", "laplace")):
            raise RuntimeError(f"prior_constants: a {kind} prior on the {scale} scale is not handled here")
        first, second = (float(v) for v in pr["parameters"])
        lb, ub = float(p["lower"]), float(p["upper"])
        if kind.endswith(("Normal", "normal")):
            norm = math.log(second * math.sqrt(2.0 * math.pi))
            if p.get("estimate"):
                out["norm"] += norm
                out["ln_z"] += ln_mass_normal(first, second, lb, ub)
            else:
                out["fixed_norm"] += norm
                out["fixed_quad"] += 0.5 * ((float(p["nominal"]) - first) / second) ** 2
        elif p.get("estimate"):
            out["uniform"] += math.log(min(second, ub) - max(first, lb))
    return out


def self_check(exe: Path, work: Path) -> dict:
    """:func:`prior_constants` against the core on an invented problem without measurements, where nll - prior_cost
    is the constant alone: normal priors (one wider than its bounds, one truncated hard, a correlated pair), a
    uniform interval clipped by the bounds, a fixed parameter's prior (not counted), at the nominal values and at
    another x. Raises if they differ by more than 1e-12 relative."""
    model = {"format": "phoskintime-core-model/1", "id": "check", "source": {"invented": "gates/g2_goldens.py"},
             "constants": [{"id": c, "value": 1.0} for c in "abcde"], "discrete": [],
             "states": [{"id": "X", "initial": 1.0}], "assignments": [], "initial_assignments": [],
             "reactions": [{"id": "r", "rate": ["*", "a", "X"], "stoichiometry": [["X", -1]]}],
             "rate_rules": [], "events": [], "observables": [], "breakpoints": []}

    def par(pid, scale, lo, hi, nominal, est, kind, a, b):
        return {"id": pid, "scale": scale, "lower": lo, "upper": hi, "nominal": nominal, "estimate": est,
                "prior": {"type": kind, "parameters": [a, b]}, "init_prior": None}

    doc = {"format": "phoskintime-core-problem/1", "source": {"invented": "gates/g2_goldens.py"}, "model": model,
           "parameters": [par("a", "lin", 0.0, 2.0, 0.4, True, "normal", 0.3, 0.5),
                          par("b", "log", 0.01, 10.0, 1.2, True, "normal", 1.5, 0.7),
                          par("c", "lin", 0.5, 2.0, 1.0, True, "uniform", 0.2, 3.0),
                          par("d", "lin", 0.0, 5.0, 1.3, False, "normal", 1.0, 0.2),
                          par("e", "lin", 3.0, 4.0, 3.5, True, "parameterScaleNormal", 0.0, 1.0)],
           "measurements": [], "t0": 0.0, "prior_correlation": [["a", "b", 0.3]]}
    path = work / "self_check_problem.json"
    path.write_text(json.dumps(doc))
    xfile = work / "self_check_x.json"
    xfile.write_text(json.dumps({"a": 1.1, "b": 0.3, "c": 1.7, "e": 3.9}))
    want = prior_constants(doc)
    worst = 0.0
    for x in ("-", xfile):
        e = go.probe(exe, "eval", path, x, 1e-10, 1e-10)
        if "error" in e:
            raise RuntimeError(f"self check: {e['error']}")
        const = want["norm"] + want["ln_z"] + want["uniform"] + e["log_det_l"]
        got = num(e["nll"]) - num(e["prior_cost"])
        worst = max(worst, abs(got - const) / max(abs(const), 1e-300))
    if not worst <= 1e-12:
        raise RuntimeError(f"self check: nll - prior_cost differs from the computed constant by {worst:.3e} relative")
    return {"invented_problem": "5 parameters, 2 evaluations", "worst_rel": worst, "tolerance": 1e-12}


class Core:
    def __init__(self, work: Path, probe: Path):
        self.work, self.probe, self.n = work, probe, 0

    def write(self, doc, name: str | None = None) -> Path:
        self.n += 1
        path = self.work / (name or f"doc_{self.n}.json")
        path.write_text(json.dumps(doc, allow_nan=False))
        return path

    def evaluate(self, problem: Path, tol, x: Path | None = None) -> dict:
        got = go.probe(self.probe, "eval", problem, x or "-", *tol)
        if "error" in got:
            raise RuntimeError(got["error"])
        return got

    def run(self, model: dict, cases: list[dict], tol) -> list[dict]:
        job = {"model": str(self.write(model)), "lanes": 4, "rtol": tol[0], "atol": tol[1], "cases": cases}
        cp = subprocess.run([str(ROOT / "target" / "release" / "pktcore-run"), str(self.write(job))],
                            capture_output=True, text=True)
        if cp.returncode:
            raise RuntimeError(cp.stderr[-800:])
        out = json.loads(cp.stdout)
        if "compile_error" in out:
            raise RuntimeError(out["compile_error"])
        return out["results"]


# ------------------------------------------------------------------------------------------------------------------
# the conformance suite's trajectories
# ------------------------------------------------------------------------------------------------------------------

def trajectories(family: str, core: Core) -> list[dict]:
    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes, read_spec, times_for
    from phoskintime.networkmodel.sim.model import load
    from phoskintime_core.sbml_import import Unsupported, from_sbml

    golden = PKT / "phoskintime" / "networkmodel" / "sim" / "golden"
    stored: dict = {}
    with open(golden / f"{family}.reference.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            stored.setdefault(r["scenario"], {}).setdefault(float(r["time"]), {})[r["variable"]] = float(r["value"])
    model = load(golden / f"{family}.xml")
    experiments = read_spec(golden / f"{family}.experiments.json")
    rerun = gr.conformance(model, experiments)
    stats, seen, errors, refusals = Stats(), set(), [], []
    for exp in experiments:
        for scenario, perts in exp.scenarios():
            want = stored.get(scenario)
            if want is None:
                errors.append("a scenario of the experiments is not in the stored csv")
                continue
            seen.add(scenario)
            rtimes, rvars, rvalues = rerun[scenario]
            sbml = apply_structure(model, perts)
            before, timed = parameter_changes(model, perts)
            times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
            stored_times = sorted(want)
            variables = list(want[stored_times[0]])
            path = core.work / f"sim_{len(seen)}.xml"
            path.write_text(sbml)
            try:
                cm = from_sbml(path)
            except Unsupported as exc:
                refusals.append(exc.feature)
                continue
            case = {"name": scenario, "constants": before, "changes": [[t, v] for t, v in timed if t < times[-1]],
                    "times": times, "selections": variables}
            for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
                res = core.run(cm, [case], tol)[0]
                if not res["ok"]:
                    stats.missing("trajectory", len(stored_times) * len(variables), diag=diag)
                    errors.append(f"core failed: {res['error'][:200]}")
                    continue
                for t in stored_times:
                    row = res["values"][times.index(t)] if t in times else None
                    for j, v in enumerate(variables):
                        if row is None:
                            stats.missing("trajectory", diag=diag)
                        else:
                            ref = rvalues[rtimes.index(t)][rvars.index(v)] if t in rtimes and v in rvars else None
                            stats.add("trajectory", row[j], ref, stored=want[t][v], diag=diag)
    extra = {"scenarios": len(seen)}
    if set(stored) - seen:
        errors.append(f"{len(set(stored) - seen)} stored scenarios not run")
    if errors:
        extra["errors"] = sorted(set(errors))
    if refusals:
        extra["refused_features"] = sorted(set(refusals))
    out = item(f"sim/golden/{family}.reference.csv", stats, **extra)
    out["status"] = "fail" if errors or stats.n_fail() else "refused" if refusals else out["status"]
    return [out]


# ------------------------------------------------------------------------------------------------------------------
# objective values
# ------------------------------------------------------------------------------------------------------------------

class Point:
    """The core's objective at one θ: PhosKinTime's export at θ, imported and evaluated at its nominal values."""

    def __init__(self, prob, eff, theta, core: Core, tag: str):
        import numpy as np

        from phoskintime.networkmodel.exchange.petab import export_problem
        from phoskintime_core.petab_import import from_petab

        folder = core.work / f"petab_{tag}"
        export_problem(prob, np.asarray(theta, float), folder, eff=eff, label="gate", log_parameters=True)
        self.folder = folder
        self.ref = json.loads((folder / "phoskintime_reference.json").read_text())
        self.doc = from_petab(folder)
        self.path = core.write(self.doc, f"problem_{tag}.json")
        self.core = core

    def terms(self, tol, *, noise_nll: bool, prior_nll: bool, x: Path | None = None) -> dict:
        """PhosKinTime's terms from the core's outputs: objective, data_term, prior_term, breakdown, per condition.

        ``noise_nll``: the observation model is a likelihood; ``prior_nll``: the prior's mode is "likelihood"."""
        e = self.core.evaluate(self.path, tol, x)
        meas = self.doc["measurements"]
        obs = {o["id"]: o for o in self.doc["model"]["observables"]}
        sigma_of = {p["id"]: p["nominal"] for p in self.doc["parameters"]}
        by_mod: dict[str, float] = {}
        rss: dict[str, float] = {}
        count: dict[str, int] = {}
        sig: dict[str, float] = {}
        per_cond: dict[str, dict] = {}
        if len(e["residuals"]) < len(meas):
            raise RuntimeError("the core returned fewer residuals than measurements")
        for k, (m, r) in enumerate(zip(meas, map(num, e["residuals"]))):
            mod = MODALITY[m["observable"].split("_")[1]]
            half = 0.5 * r * r
            count[mod] = count.get(mod, 0) + 1
            cond = per_cond.setdefault(m.get("condition", "-"), {})
            cond[mod] = cond.get(mod, 0.0) + half
            if noise_nll:
                noise = obs[m["observable"]]["noise"]
                # a number or a parameter: the importer's value; a formula (a noise that varies with θ): the
                # core's σ of the row
                s = (noise if isinstance(noise, (int, float)) else sigma_of[noise] if isinstance(noise, str)
                     else num(e["sigma"][k]))
                sig[mod] = s
                half += math.log(s * math.sqrt(2.0 * math.pi))
                rss[mod] = rss.get(mod, 0.0) + (r * s) ** 2
            by_mod[mod] = by_mod.get(mod, 0.0) + half
        c = prior_constants(self.doc)
        normal = c["norm"] + e["log_det_l"]  # correlated priors (crates/pkt-problem: nll adds ln det L)
        noise_prior = self.noise_prior(e)
        # PhosKinTime's prior term: the core's without the truncation constants Σ ln Z, with the fixed parameters'
        # priors (ACCEPTANCE.md "Priors, one method": the comparison after subtracting the computed constant)
        prior = num(e["prior_cost"]) + c["fixed_quad"] + ((normal + c["fixed_norm"]) if prior_nll else 0.0)
        if noise_nll:
            data = (num(e["nll"]) - num(e["prior_cost"]) - normal - c["ln_z"] - c["uniform"]
                    - self.ref["constant_offset"])
        else:
            data = num(e["data_cost"])
        out = {"objective": data + prior, "data_term": data, "prior_term": prior, "breakdown": dict(by_mod),
               "per_condition": per_cond}
        out["breakdown"]["prior"] = prior
        if noise_prior is not None:
            out["breakdown"]["noise_prior"] = noise_prior
        if noise_nll:
            for mod in count:
                out["breakdown"].update({f"rss_{mod}": rss[mod], f"sigma_{mod}": sig[mod], f"n_{mod}": count[mod]})
        return out


    def noise_prior(self, e: dict) -> float | None:
        """PhosKinTime's ``noise_prior`` (``fit.noise.NoiseModel.neg_log_prior``, normalised whatever the prior's
        mode) from the core's prior rows of the parameters the noise formulas read: Σ ½ r² + ln(sd √(2π)). The
        core's prior rows follow the data and scale rows, one per estimated parameter's prior that has one, in table
        order (crates/pkt-problem/src/prior.rs; without a correlated block; with one, or without such a parameter,
        None: the value is missing, not a pass); a fixed parameter's normal prior (no row) at its nominal value."""
        from phoskintime_core.sbml_import import symbols

        read = set().union(*(symbols(o["noise"]) for o in self.doc["model"]["observables"]))
        with_row = [p for p in self.doc["parameters"] if p.get("estimate") and p.get("prior")
                    and p["prior"]["type"] not in _ROWLESS
                    and not (p["prior"]["type"] == "parameterScaleUniform" and p["scale"] == "lin")]
        normal = ("normal", "parameterScaleNormal")
        mine = [k for k, p in enumerate(with_row) if p["id"] in read and p["prior"]["type"] in normal]
        fixed = [p for p in self.doc["parameters"] if not p.get("estimate") and p["id"] in read
                 and (p.get("prior") or {}).get("type") in normal]
        if not (mine or fixed) or self.doc.get("prior_correlation"):
            return None
        first = len(self.doc["measurements"]) + int(e["n_scale_rows"])
        rows = [num(r) for r in e["residuals"][first:]]
        if len(rows) != len(with_row):
            raise RuntimeError("the core's prior rows are not one per estimated parameter's prior with a row")
        sd = lambda p: float(p["prior"]["parameters"][1])  # noqa: E731
        return (sum(0.5 * rows[k] ** 2 + math.log(sd(with_row[k]) * math.sqrt(2.0 * math.pi)) for k in mine)
                + sum(0.5 * ((float(p["nominal"]) - float(p["prior"]["parameters"][0])) / sd(p)) ** 2
                      + math.log(sd(p) * math.sqrt(2.0 * math.pi)) for p in fixed))


def add_terms(stats: Stats, got: dict, ref: dict | None, stored: dict,
              *, keys=("objective", "data_term", "prior_term"), skip=(), diag: bool = False):
    """``ref``: v0.7.4's rerun of the terms, ``stored``: the golden's record (values are floats or ``float.hex``
    strings); the golden decides which values are compared."""
    ref = ref or {}
    for k in keys:
        stats.add(k, got[k], ref.get(k), stored=stored[k], diag=diag)
    for k, v in stored.get("breakdown", {}).items():
        if k in skip or k.startswith("mse_"):
            continue
        if k in got["breakdown"]:
            # n_* and sigma_* are counts and noise values of the importer's JSON, not core outputs
            stats.add(f"breakdown.{k}", got["breakdown"][k], ref.get("breakdown", {}).get(k), stored=v, diag=diag,
                      importer=k.startswith(("n_", "sigma_")))
        else:
            stats.missing(f"breakdown.{k}", diag=diag)
    for cond, mods in stored.get("per_condition", {}).items():
        for mod, v in mods.items():
            if mod.startswith(("mse_", "n_")):
                continue
            c = got["per_condition"].get(cond, {})
            if mod in c:
                stats.add(f"per_condition.{mod}", c[mod], ref.get("per_condition", {}).get(cond, {}).get(mod),
                          stored=v, diag=diag)
            else:
                stats.missing(f"per_condition.{mod}", diag=diag)


def jacobian_diagnosis(core: Core, mpath: Path, order: list, gmap: list, stored: list, ref: list, got: list) -> list:
    """For each Jacobian entry the core misses (against the rerun or the stored golden): core, rerun and golden against
    a central difference of the core's rates."""
    out = []
    pos = [order.index(s) for s in gmap]
    for k, (p, r, g) in enumerate(zip(stored, ref, got)):
        y = [p["y"][gmap.index(s)] for s in order]
        for i, a in enumerate(pos):
            for j, b in enumerate(pos):
                gold, rr, mine = p["jacobian"][i][j], r["jacobian"][i][j], g["jacobian"][a][b]
                if not misses(mine, gold) and not misses(mine, rr):
                    continue
                h = 1e-5 * max(abs(y[b]), 1e-2)
                pts = [{"t": p["t"], "y": [v + s * h if n == b else v for n, v in enumerate(y)]} for s in (1, -1)]
                up, down = go.probe(core.probe, "rhs", mpath, core.write(pts))
                fd = (up["dydt"][a] - down["dydt"][a]) / (2 * h)
                rel = lambda x, z: abs(x - z) / max(abs(z), 1e-300)  # noqa: E731
                out.append({"point": k, "row": i, "column": j, "core_vs_golden_rel": rel(mine, gold),
                            "core_vs_rerun_rel": rel(mine, rr), "rerun_vs_golden_rel": rel(rr, gold),
                            "core_vs_difference_rel": rel(mine, fd), "rerun_vs_difference_rel": rel(rr, fd),
                            "golden_vs_difference_rel": rel(gold, fd)})
    return out


def family_goldens(kind: str, family: str, core: Core) -> list[dict]:
    """``tests/golden/v0_7_1`` and ``pre_v29``: rhs, objective, observables, bounds (sbml, s_rates: listed)."""
    import numpy as np

    from phoskintime.networkmodel.model import parameterisation as P
    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime_core import export as ex

    pre = kind == "pre_v29"
    prob, eff, _ = go.build(f"{kind}:{family}", core.work)
    gold = PKT / "tests" / "golden" / kind / family
    load = lambda n: json.loads((gold / n).read_text())  # noqa: E731
    tag = f"{kind}/{family}"
    out = [item(f"{tag}/sbml.json", in_scope=False, reason="canonical math of PhosKinTime's SBML writer; the core "
                                                          "reads SBML and writes none"),
           item(f"{tag}/s_rates.json", in_scope=False, reason="S_rates_picked.csv export; the core has no such export")]

    # v0.7.4's rerun on the golden's inputs
    rhs, obj, gobs, bounds = load("rhs.json"), load("objective.json"), load("observables.json"), load("bounds.json")
    rr = gr.family(prob, rhs, obj["theta_start"], obj["theta_2"])

    # rates and state Jacobian
    model, _ = ex.export_plan(prob, np.asarray(obj["theta_start"], float), eff, core.work / "plan")
    mpath = core.work / "plan" / "model.core.json"
    order = [s["id"] for s in model["states"]]
    gmap = rhs["state_map"]
    stats = Stats()
    if sorted(order) != sorted(gmap) or rr["state_map"] != gmap or not rhs["points"]:
        stats.missing("states")
    else:
        pts = [{"t": p["t"], "y": [p["y"][gmap.index(s)] for s in order]} for p in rhs["points"]]
        got = go.probe(core.probe, "rhs", mpath, core.write(pts))
        if len(got) != len(rhs["points"]):
            stats.missing("points", len(rhs["points"]))
        for p, r, g in zip(rhs["points"], rr["points"], got):
            pos = [order.index(s) for s in gmap]
            for i, a in enumerate(pos):
                stats.add("dydt", g["dydt"][a], r["dydt"][i], stored=p["dydt"][i])
                for j, b in enumerate(pos):
                    stats.add("jacobian", g["jacobian"][a][b], r["jacobian"][i][j], stored=p["jacobian"][i][j])
    extra = {}
    if stats.q.get("jacobian", {}).get("n_fail") or stats.stored.get("jacobian", {}).get("n_fail"):
        extra["diagnosis of failing jacobian entries (central difference of the core's rates, not gated)"] = \
            jacobian_diagnosis(core, mpath, order, gmap, rhs["points"], rr["points"], got)
    if stats.q.get("jacobian"):
        cols = []
        for p, g in zip(rr["points"], got):
            pos = [order.index(s) for s in gmap]
            J, R = np.asarray(g["jacobian"])[np.ix_(pos, pos)], np.asarray(p["jacobian"])
            cols += [float(np.linalg.norm(J[:, j] - R[:, j]) / max(np.linalg.norm(R[:, j]), 1e-12))
                     for j in range(R.shape[1])]
        extra["jacobian_worst_column_2norm_rel (information, not gated)"] = max(cols)
    out.append(item(f"{tag}/rhs.json", stats, **extra))

    # objective terms at the two θ
    skip = ("prior",) if pre else ()
    keys = ("data_term",) if pre else ("objective", "data_term", "prior_term")
    stats = Stats()
    points = {}
    for name, th in (("start", obj["theta_start"]), ("2", obj["theta_2"])):
        points[name] = Point(prob, eff, th, core, name)
        for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
            add_terms(stats, points[name].terms(tol, **modes(prob)), rr["objective"][name], obj[f"at_theta_{name}"],
                      keys=keys, skip=skip, diag=diag)
    extra = {"note": "prior, prior_term, objective are not golden values here (PhosKinTime's own test leaves them "
                     "out)"} if pre else {}
    out.append(item(f"{tag}/objective.json", stats, **extra))

    # predicted observables at θ_start, every row (baseline rows included)
    point = points["start"]
    table = prob.numpy_objective().residual_table(np.asarray(obj["theta_start"], float))  # the rows' series and order
    ref_rows = go.tsv(point.folder / "phoskintime_reference.tsv")
    model = dict(point.doc["model"])
    ids = [o["id"] for o in model["observables"]]
    model["assignments"] = model["assignments"] + [{"target": f"gate_{o['id']}", "math": o["math"]}
                                                  for o in model["observables"]]
    model["observables"] = []
    times = [float(t) for t in gobs["times"]]
    case = {"name": "o", "times": times, "selections": [f"gate_{i}" for i in ids]}
    stats = Stats()
    for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
        res = core.run(model, [case], tol)[0]
        if not res["ok"]:
            raise RuntimeError(res["error"])
        for mod, g in gobs["modalities"].items():
            df = table[mod]
            ref = rr["modalities"].get(mod, {})
            if len(df) != len(g["pred"]) or len(ref.get("pred", ())) != len(g["pred"]) or rr["times"] != times:
                stats.missing("pred", len(g["pred"]), diag=diag)
                continue
            mine = [r for r in ref_rows if r["modality"] == mod]
            series_id = {}
            if int(df["in_likelihood"].sum()) != len(mine):
                stats.missing("pred", len(g["pred"]), diag=diag)
                continue
            for s, r in zip(df["series"][df["in_likelihood"]], mine):
                series_id[s] = r["observableId"]
            for k, (s, ti) in enumerate(zip(df["series"], df["time_index"])):
                if s not in series_id:
                    stats.missing("pred", diag=diag)
                    continue
                stats.add("pred", res["values"][int(ti)][ids.index(series_id[s])], ref["pred"][k],
                          stored=g["pred"][k], diag=diag)
            kept = [k for k, keep in enumerate(df["in_likelihood"]) if keep]
            have = [m["value"] for m in point.doc["measurements"]
                    if MODALITY[m["observable"].split("_")[1]] == mod]
            if len(kept) != len(have):
                stats.missing("obs (count)", len(kept), diag=diag)
            else:
                for a, k in zip(have, kept):  # the measurements are the importer's
                    stats.add("obs", a, ref["obs"][k], stored=g["obs"][k], diag=diag, importer=True)
    out.append(item(f"{tag}/observables.json", stats,
                    note="weights w are PhosKinTime's data weights, not a core output"))

    # names and bounds: PhosKinTime's raw bounds as physical values against the core's (on each parameter's scale)
    got = go.probe(core.probe, "problem", point.path)
    rb = rr["bounds"]
    stats = Stats()
    nm = name_map_of(prob)
    names = [nm[n] for n in rb["parameter_names"]]
    mine = [go.strip_ln(p["id"]) for p in got["parameters"]]
    same_names = rb["parameter_names"] == bounds["parameter_names"]
    compare(stats.repro, "parameter_names (equal)", 1.0 if same_names else 0.0, 1.0)
    if mine != names or any(len(bounds[k]) != len(mine) or len(rb[k]) != len(mine)
                            for k in ("lower", "upper", "fixed_mask")):
        stats.missing("parameter_names")
    else:
        stats.add("parameter_names (equal)", 1, 1)
        unscale = {"Lin": lambda v: v, "Log": math.exp, "Log10": lambda v: 10.0 ** v}
        for side in ("lower", "upper"):
            want = np.asarray(P.to_physical_np(np.asarray(rb[side], float)), float)
            gold_phys = np.asarray(P.to_physical_np(np.asarray(bounds[side], float)), float)
            for k, p in enumerate(got["parameters"]):
                v = unscale[p["scale"]](num(p[side]))
                stats.add(side, math.exp(v) if p["id"].startswith("ln_") else v, want[k], stored=gold_phys[k])
        for k, p in enumerate(got["parameters"]):
            stats.add("fixed_mask", float(not p["estimate"]), float(rb["fixed_mask"][k]),
                      stored=float(bounds["fixed_mask"][k]))
    out.append(item(f"{tag}/bounds.json", stats, parameterisation=str(P.get_mode()),
                    note="bounds compared as physical values; design bounds and custom_bounds are PhosKinTime's "
                         "problem settings, not held by the core (not compared)"))
    return out


def likelihood_goldens(family: str, mode: str, core: Core) -> list[dict]:
    import numpy as np

    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime_core.sbml_import import Unsupported

    name = f"likelihood/{family}/likelihood_{mode}.json"
    gold = json.loads((PKT / "tests" / "golden" / name).read_text())
    prob, eff, _ = go.build(f"likelihood:{family}/{mode}", core.work)
    out = [item(f"{name} (petab files)", in_scope=False, reason="PEtab export by PhosKinTime; the core writes no "
                                                                "PEtab")]
    stats = Stats()
    rr = {n: gr.terms(prob, gold[f"theta_{n}"]) for n in ("start", "2")}
    same_names = [str(n) for n in prob.parameter_names] == gold["parameter_names"]
    try:
        points = {n: Point(prob, eff, gold[f"theta_{n}"], core, n) for n in ("start", "2")}
    except Unsupported as exc:
        compare(stats.repro, "parameter_names (equal)", float(same_names), 1.0)
        for n in ("start", "2"):
            repro_terms(stats, rr[n], gold[f"at_theta_{n}"])
        out.append(refused(f"{name} (objective)", exc.feature, stats))
        return out
    compare(stats.repro, "parameter_names (equal)", float(same_names), 1.0)
    nm = name_map_of(prob)
    got = go.probe(core.probe, "problem", points["start"].path)
    names = [nm.get(n) or (f"sigma_{n[6:-1]}" if n.startswith("sigma[") else n) for n in gold["parameter_names"]]
    mine = [go.strip_ln(p["id"]) for p in got["parameters"]]
    if mine == names:
        stats.add("parameter_names (equal)", 1, 1)
    else:
        stats.missing("parameter_names")
    for n, p in points.items():
        for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
            add_terms(stats, p.terms(tol, **modes(prob)), rr[n], gold[f"at_theta_{n}"], diag=diag)
    out.append(item(f"{name} (objective)", stats, note="breakdown mse_<modality> is a PhosKinTime report value over "
                                                       "all rows, not a core output (not compared)"))
    return out


def modes(prob) -> dict:
    return {"noise_nll": prob.observation_model != "linear_fc_mse",
            "prior_nll": prob.prior is not None and prob.prior.mode == "likelihood"}


def rows_goldens(case: str, core: Core) -> list[dict]:
    import numpy as np

    from tests.golden import capture_objective_rows as cr
    from phoskintime_core.sbml_import import Unsupported

    name = f"objective_rows/{case}.json"
    gold = json.loads((PKT / "tests" / "golden" / name).read_text())
    prob, eff, _ = go.build(f"rows:{case}", core.work)
    thetas = cr._thetas(prob)
    same = hashlib.sha256(np.concatenate(thetas).tobytes()).hexdigest() == gold["theta_sha256"]
    stats, errors, verdicts, features = Stats(), [], [], set()
    if len(thetas) != len(gold["at"]):
        return [item(name, status="fail", reason=f"{len(thetas)} θ built, {len(gold['at'])} in the golden")]
    rr = gr.rows(prob, thetas)
    for k, (th, want) in enumerate(zip(thetas, gold["at"])):
        before = stats.n_fail()
        if "error" in rr[k] or "error" in want:
            errors.append(f"theta {k}: PhosKinTime " + ("v0.7.4 rerun" if "error" in rr[k] else "golden") +
                          " records a solver error")
            verdicts.append("not run")
            continue
        try:
            p = Point(prob, eff, th, core, str(k))
            for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
                add_terms(stats, p.terms(tol, **modes(prob)), rr[k], want, diag=diag)
            verdicts.append("fail" if stats.n_fail() > before else "pass")
        except Unsupported as exc:
            features.add(exc.feature)
            repro_terms(stats, rr[k], want)
            verdicts.append("fail" if stats.n_fail() > before else "refused")
        except (SystemExit, Exception) as exc:  # noqa: BLE001 - recorded; the θ is not compared
            errors.append(f"theta {k}: {type(exc).__name__}: {str(exc)[:200]}")
            verdicts.append("fail" if stats.n_fail() > before else "not run")
    if stats.norun and "fail" not in verdicts and "refused" not in verdicts:
        verdicts.append("not run")
        errors.append("v0.7.4 rerun gave no value for some golden values")
    status = next((v for v in ("fail", "refused", "not run") if v in verdicts), "pass" if verdicts else "not run")
    if not same:  # not the golden's inputs: no value of it can count as a pass
        status = "fail"
    extra = {"theta_bits_equal_to_golden": same, "n_theta": len(thetas), "per_theta": verdicts,
             "note": "pred_sha256 is a hash of PhosKinTime's prediction bits, no tolerance comparison possible (not "
                     "compared)"}
    if errors:
        extra["errors"] = errors
    if features:
        extra["refused_features"] = sorted(features)
    return [item(name, stats, status=status, **extra)]


def prior_goldens(core: Core) -> list[dict]:
    """``prior_groups/distributive.json``: the prior-off objective and each prior variant PEtab can carry."""
    import numpy as np

    from tests.golden import capture_objective_rows as cr
    from tests.golden import capture_prior_groups as cp
    from phoskintime_core.sbml_import import Unsupported

    name = "prior_groups/distributive.json"
    gold = json.loads((PKT / "tests" / "golden" / name).read_text())
    prob, eff, _ = go.build("rows:distributive", core.work)
    thetas = cr._thetas(prob)
    same_theta = hashlib.sha256(np.concatenate(thetas).tobytes()).hexdigest() == gold["theta_sha256"]
    rr = gr.prior_groups(prob)
    differ, n_hashes = {}, 0
    for vname, stored in gold["variants"].items():
        pairs = [(w["residuals"], r.get("residuals")) for w, r in zip(stored, rr["variants"].get(vname, []))
                 if "residuals" in w]
        n_hashes += len(pairs)
        if any(a != b for a, b in pairs):
            differ[vname] = sum(a != b for a, b in pairs)
    out = [item(f"{name} (residual hashes)", in_scope=False, reason="SHA-256 of PhosKinTime's prior residual bits",
                **{"v074_rerun_vs_stored": {"reproduces": not differ, "n": n_hashes, "n_differ": sum(differ.values()),
                                            "n_differ_by_variant": differ, "note": "bit hashes: no size of the difference"}})]
    points = [Point(prob, eff, th, core, str(k)) for k, th in enumerate(thetas)]
    xs = []
    for k, p in enumerate(points):
        xs.append(core.write({q["id"]: q["nominal"] for q in p.doc["parameters"]}, f"x_{k}.json"))
    stats = Stats()
    if len(points) != len(gold["prior_off"]) or len(rr["prior_off"]) != len(gold["prior_off"]):
        stats.missing("prior_off (number of θ differs from the golden)", len(gold["prior_off"]))
    for p, r, want in zip(points, rr["prior_off"], gold["prior_off"]):
        for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
            stats.add("prior_off", p.terms(tol, **modes(prob))["data_term"], r, stored=want, diag=diag)
    out.append(item(f"{name} (prior_off)", stats))

    def rerun_only(vname: str) -> Stats:
        """The rerun of a variant against its stored record (every stored number)."""
        stats = Stats()
        for w, r in zip(gold["variants"][vname], rr["variants"].get(vname, [])):
            for key in ("term", "nld"):
                if w.get(key) is not None and r.get(key) is not None:
                    compare(stats.repro, key, as_float(r[key]), as_float(w[key]))
            for key, v in w.get("objective", {}).items():
                if key != "error" and key in r.get("objective", {}):
                    compare(stats.repro, f"objective.{key}", as_float(r["objective"][key]), as_float(v))
        return stats

    shipped = prob.prior
    for vname, (prior, hyper) in cp.variants(shipped).items():
        label = f"{name} ({vname})"
        want = gold["variants"][vname]
        ref = rr["variants"][vname]
        if hyper is not None:
            out.append(item(label, in_scope=False, reason="pooling fixed_tau with its hyperparameter in θ: PhosKinTime "
                                                          "exports it with mu integrated out, another function",
                            **stored_fields(rerun_only(vname))))
            continue
        if len(want) != len(points) or len(ref) != len(points):
            out.append(item(label, status="fail", reason=f"{len(points)} θ built, {len(want)} in the golden"))
            continue
        prob.prior = prior if prior.active else None
        stats = Stats()
        try:
            variant = Point(prob, eff, thetas[0], core, f"v_{vname}")
            prob.prior = shipped
            for k, (w, r) in enumerate(zip(want, ref)):
                terms_ref = r.get("objective", {})
                if "error" in terms_ref:
                    terms_ref = {}
                for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
                    got = variant.terms(tol, noise_nll=False, prior_nll=prior.mode == "likelihood", x=xs[k])
                    add_terms(stats, got, terms_ref, w["objective"], diag=diag)
                    for key in ("term", "nld"):
                        if w.get(key) is not None:  # the reference is the objective's prior term, not Prior.term
                            # only the mean variant's ``term`` records another quantity than the reference:
                            # Prior.term divides by n_free, the objective by n. Everywhere else a reproduced
                            # stored value the core misses stays a fail.
                            stats.add(key, got["prior_term"], terms_ref.get("prior_term"), stored=w[key],
                                      rerun=r.get(key), stands=not (vname == "mean" and key == "term"), diag=diag)
        except Unsupported as exc:
            out.append(refused(label, exc.feature, rerun_only(vname)))
        except ValueError as exc:
            if "hierarchical_lognormal has no PEtab v1" not in str(exc):
                out.append(item(label, status="not run", reason=f"error: {type(exc).__name__}"))
                continue
            out.append(item(label, in_scope=False, reason="PhosKinTime's PEtab export refuses the family "
                                                          "hierarchical_lognormal (no PEtab v1 form)",
                            **stored_fields(rerun_only(vname))))
        except (SystemExit, Exception) as exc:  # noqa: BLE001
            out.append(item(label, status="not run", reason=f"error: {type(exc).__name__}"))
        else:
            out.append(item(label, stats))
        finally:
            prob.prior = shipped
    for i in out:  # the golden's θ, bit for bit (as objective_rows records it)
        i["theta_bits_equal_to_golden"] = same_theta
        if not same_theta and i["in_scope"]:
            i["status"] = "fail"
    return out


def multicondition_golden(core: Core) -> list[dict]:
    import numpy as np

    name = "fixtures/multicondition_golden/single_condition.json"
    gold = json.loads((PKT / "tests" / name).read_text())
    prob, eff, _ = go.build("multicondition:example", core.work)
    theta = np.asarray(prob.theta_start, float)
    rr = gr.terms(prob, theta)
    p = Point(prob, eff, theta, core, "start")
    stats = Stats()
    stats.add("n_theta", len(go.probe(core.probe, "problem", p.path)["parameters"]), len(theta),
              stored=gold["n_theta"])
    for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
        add_terms(stats, p.terms(tol, **modes(prob)), rr, gold, diag=diag)
    return [item(name, stats, note="solver_times and n_obs (rows with baselines) are PhosKinTime's run grid and data "
                                   "counts (not compared)")]


def state_reference_golden(variant: str, core: Core) -> list[dict]:
    """``tests/test_state_reference.py`` ``BEFORE``: objective, data and prior term at θ_start."""
    import numpy as np

    from tests import test_state_reference as sr

    want = sr.BEFORE["me1" if variant.startswith("me1") else "empty State"]
    prob, eff, _ = go.build(f"state_ref:{variant}", core.work)
    theta = np.asarray(prob.theta_start, float)
    rr = gr.terms(prob, theta)
    p = Point(prob, eff, theta, core, "start")
    stats = Stats()
    for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
        add_terms(stats, p.terms(tol, **modes(prob)), rr, want, diag=diag)
    return [item(f"test_state_reference.py BEFORE ({variant})", stats)]


def jax_goldens(family: str, core: Core) -> list[dict]:
    """``tests/fixtures/gate1/jax_reference.npz``: the right-hand side at 200 recorded points and the trajectories."""
    import numpy as np

    from phoskintime.networkmodel.exchange.sbml import sid

    ref = np.load(PKT / "tests" / "fixtures" / "gate1" / "jax_reference.npz", allow_pickle=False)
    code = go.JAX[family]
    g = lambda k: ref[f"f{code}_{k}"]  # noqa: E731
    name = f"fixtures/gate1/jax_reference.npz ({family}"
    plan, s, model = go.jax_model(family, core.work)
    mpath = core.write(model, "jax_model.json")
    order = [q["id"] for q in model["states"]]
    states = list(plan.state_map)
    stats = Stats()
    worst_flux = 0.0
    rr = gr.gate1(code, core.work)
    if sorted(order) != sorted(states) or rr["states"] != states:
        stats.missing("states")
    else:
        keys, sizes = [str(k) for k in g("param_keys")], g("param_sizes")
        points = []
        for row, y, t in zip(g("params"), g("states"), g("times")):
            par, start = {}, 0
            for k, n in zip(keys, sizes):
                par[k] = row[start:start + int(n)]
                start += int(n)
            consts = {sid(k[0], gene): float(par[k][i]) for k in ("A_i", "B_i", "C_i", "D_i", "E_i")
                      for i, gene in enumerate(s.idx.proteins)}
            consts.update({sid("Dp", gene, site): float(par["Dp_i"][s.idx.offset_s[i] + j])
                           for i, gene in enumerate(s.idx.proteins) for j, site in enumerate(s.idx.sites[i])})
            consts.update({sid("ck", kin): float(par["c_k"][k]) for k, kin in enumerate(s.idx.kinases)})
            consts["tf_scale"] = float(par["tf_scale"][0])
            points.append({"t": float(t), "y": [float(y[states.index(q)]) for q in order], "constants": consts})
        got = go.probe(core.probe, "rhs", mpath, core.write(points))
        want = g("rhs")
        if len(got) != len(want) or len(rr["rhs"]) != len(want):
            stats.missing("dydt", int(want.size))
        for row, again, res in zip(want, rr["rhs"], got):
            mine = [num(res["dydt"][order.index(q)]) for q in states]
            for a, r, b in zip(mine, again, row):
                stats.add("dydt", a, r, stored=b)
            row = np.asarray(again)
            worst_flux = max(worst_flux, float(np.max(np.abs(np.asarray(mine) - row)) / np.max(np.abs(row))))
    out = [item(f"{name}, rhs)", stats,
                **{"diagnosis: worst |diff| / max |rhs| of its point (not gated)": worst_flux})]

    times, want = [float(t) for t in g("traj_times")], g("traj")
    stats, errors = Stats(), []
    case = {"name": "traj", "times": times, "selections": states}
    for diag, tol in ((False, GATE_TOL), (True, DIAG_TOL)):
        res = core.run(model, [case], tol)[0]
        if not res["ok"] or len(res["values"]) != len(want) or want.shape != (len(times), len(states)) \
                or rr["times"] != times or rr["states"] != states:
            stats.missing("trajectory", int(want.size), diag=diag)
            errors.append(str(res.get("error"))[:200])
            continue
        for mine, again, row in zip(res["values"], rr["traj"], want):
            for a, r, b in zip(mine, again, row):
                stats.add("trajectory", a, r, stored=b, diag=diag)
    out.append(item(f"{name}, trajectories)", stats, **({"errors": errors} if errors else {})))
    return out


#: goldens with no counterpart in the core, listed (not a pass)
OUT_OF_SCOPE = [
    *[(f"exports/{f}/petab.json", "PEtab v1 export by PhosKinTime; the core writes no PEtab") for f in FAMILIES],
    ("fixtures/dataset_golden/*", "PhosKinTime's input tables (load_data); the core loads no input tables"),
    ("fixtures/dataset_golden/reference_digest.json", "digest of PhosKinTime's input tables"),
    ("test_remove_edge_renormalise.py BEFORE_GOLDEN", "text digests of PhosKinTime's SBML rewrite (apply_structure)"),
    ("fixtures/mechanism/plans_v070.json", "reaction plans (ids, names, reactants, formulas) of PhosKinTime's model "
                                           "builder; the core reads the SBML and builds no reaction plan"),
]

CASES = ([f"sim:{f}" for f in FAMILIES] + [f"{k}:{f}" for k in ("v0_7_1", "pre_v29") for f in FAMILIES]
         + [f"likelihood:{f}/{m}" for f in FAMILIES for m in ("estimated", "fixed")]
         + [f"rows:{c}" for c in go.ROW_CASES] + ["prior_groups:distributive", "multicondition:example"]
         + [f"state_ref:{v}" for v in go.STATE_REF] + [f"jax:{f}" for f in go.JAX])


def one(case: str, work: Path, probe: Path) -> dict:
    from phoskintime_core.sbml_import import Unsupported

    core = Core(work, probe)
    kind, _, rest = case.partition(":")
    try:
        if kind == "sim":
            items = trajectories(rest, core)
        elif kind in ("v0_7_1", "pre_v29"):
            items = family_goldens(kind, rest, core)
        elif kind == "likelihood":
            items = likelihood_goldens(*rest.split("/"), core)
        elif kind == "rows":
            items = rows_goldens(rest, core)
        elif kind == "prior_groups":
            items = prior_goldens(core)
        elif kind == "state_ref":
            items = state_reference_golden(rest, core)
        elif kind == "jax":
            items = jax_goldens(rest, core)
        else:
            items = multicondition_golden(core)
    except Unsupported as exc:
        items = [refused(case, exc.feature)]
    return {"case": case, "outcome": "done", "items": items}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "g2_goldens.json"))
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    partial = a.only is not None
    go.refuse_partial_overwrite(partial, a.out)
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    exe = go.build_probe(work)
    check = self_check(exe, work)  # the priors' constants against the core (raises on a difference)
    print("prior constants self check:", check, flush=True)
    cases = [c for c in CASES if a.only is None or c in a.only]

    def run(case):
        rec = go.child(__file__, case, work, [str(exe)])
        items = rec.get("items") or [item(case, reason="harness: " + rec.get("error", "?"))]
        for i in items:
            i["case"] = case
        print(f"{case:40} " + " ".join(f"{i['status']}{'' if i['in_scope'] else '(out)'}" for i in items)
              + f" {rec.get('error', '')[:300]}", flush=True)
        return items

    with ThreadPoolExecutor(a.jobs) as pool:
        items = [i for group in pool.map(run, cases) for i in group]
    if not partial:
        items += [item(n, in_scope=False, reason=r) for n, r in OUT_OF_SCOPE]
    inside = [i for i in items if i["in_scope"]]
    counts = {s: sum(i["status"] == s for i in inside) for s in ("pass", "fail", "refused", "not run")}
    counts["outside the core's scope (not a pass)"] = len(items) - len(inside)
    features: dict[str, int] = {}
    for i in inside:
        if i["status"] == "refused":
            for f in i.get("refused_features", [i.get("feature", "?")]):
                features[f] = features.get(f, 0) + 1
    status = "partial (not a gate result)" if partial else go.gate_status([i["status"] for i in inside])
    reproduced = [(i["golden"], i["v074_rerun_vs_stored"]) for i in items if "v074_rerun_vs_stored" in i]
    not_reproduced = {g: r.get("worst_rel", None) for g, r in reproduced if not r["reproduces"]}
    out = {"gate": "G2 goldens", "status": status,
           "rule": "|core - ref| <= 1e-6 max(|ref|, 1e-300) per value, core rtol = atol = 1e-10 (ACCEPTANCE.md G2); "
                   "ref = PhosKinTime v0.7.4 rerun on the golden's inputs (integrations at rtol = atol = 1e-12, rhs "
                   "Jacobian from its code, prior terms from its objective); where the rerun reproduces a stored "
                   "golden the core misses, the fail stands; pass only if every item in scope passes, refused is not "
                   "a pass",
           "command": go.command_line({"--work": "<work>", "--out": "<out>"}),
           "reference": {"phoskintime": "v0.7.4 (aed9450)", "rtol": gr.REF_TOL, "atol": gr.REF_TOL,
                         "goldens": "<phoskintime-v074>, read at run time"},
           "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip(),
           "core_binary_sha256": hashlib.sha256((ROOT / "target" / "release" / "pktcore-run").read_bytes()).hexdigest(),
           "goldens_the_rerun_does_not_reproduce (worst rel vs the stored file, 1e-6)": not_reproduced,
           "n_goldens_compared_with_the_rerun": len(reproduced),
           "prior_constants_self_check": check,
           "counts": counts, "refused_by_feature (items)": features, "items": items}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(go.scrub(out, work), indent=1) + "\n")
    print("G2 goldens:", status, counts)
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_one":
        case_, folder_, exe_ = sys.argv[2:5]
        try:
            record = one(case_, Path(folder_), Path(exe_))
        except (SystemExit, Exception) as exc:  # noqa: BLE001
            record = go.failure_record(case_, exc)
        print("@@" + json.dumps(record))
        sys.exit(0)
    sys.exit(main())
