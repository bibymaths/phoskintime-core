"""Gate R-PB (ACCEPTANCE.md): the PEtab benchmark collection, core against libroadrunner.

Run with the reference environment's Python, isolated (`-I`):

    PKT_PETAB_BENCHMARKS=<collection checkout> <ref-env>/bin/python -I gates/petab_benchmarks.py
        --amici-python <AMICI env>/bin/python

The collection is data: it is read in place; problem files, simulations and reference values go to
`runs/petab_benchmarks/` (ignored). The result file and the document hold problem ids, outcomes, reasons,
fractions of the bounds and times only: no measurements, parameter names or values, no paths.

Core side: `pktcore-fit import`, then `pktcore-fit eval --rtol 1e-10 --atol 1e-10 --simulations .. --gradient`.
Reference side: one libroadrunner model per simulation condition (rtol = atol = 1e-12, CVODE, stiff), the SBML
edited with libsbml to carry the parameter values and the condition's overrides (their initial assignments
removed); pre-equilibration to a steady state at the reference's precision (`Reference.steady`), the state
carried over except where the condition sets it (in PEtab v2 a constant the pre-equilibration sets stays set, see
`Reference.experiment`);
observables and noise from the formulas parsed by the petab library; the likelihood by the library's
`calculate_single_llh`, row by row (at the nominal parameters also checked against `calculate_llh` where that
function can evaluate the noise formulas).

The reference gradient is AMICI's (`petab_benchmarks_amici.py`), at a seeded point. It is used only where AMICI
runs, gives every sensitivity, agrees with itself at 1e-12 and 1e-10, agrees with libroadrunner's likelihood there
(1e-6) and, where the central difference converges, with that difference; otherwise the gradient check is
`not tested`, and the simulation and likelihood checks still decide. Objective priors are the `petab` library's
(ACCEPTANCE.md, "Priors, one method"): v1 `Prior.from_par_dict(row, "objective").neglogprior(x, x_scaled=True)`, v2
the parameter's `prior_dist` (the density of the linear value, truncated to the bounds); their derivative is
exact (`prior_slope`). A core that crashes, times out or writes unreadable output is a difference.

Simulation reference routed to AMICI (ACCEPTANCE.md, owner decisions after the upstream survey, 2026-12-28): a case
that meets the stated conditions of a libroadrunner 2.12 defect of `RR_DEFECTS` (confirmed upstream: a merged fix
or a maintainer reply; `docs/UPSTREAM_SBML_ISSUES.md`) is judged against AMICI's own simulation at rtol = atol =
1e-12 (the rows, the library's likelihood on them, the central difference of AMICI's likelihood as the guard),
recorded per case with the defect ids; `not tested` if AMICI cannot run it or has a known open defect in that area
(cited). The conditions are decided on the model before any simulation. Not routed: sys-bio/roadrunner#1504,
#1505, #1506, #1508 (open, no maintainer reply), #857 (its condition, a start time other than 0, never holds here).

PEtab-class items of the survey checked here (verdict-relevant for the collection): the library's log-normal
likelihood holds the 1/y term (petab-benchmark-problems#17; `self_check`), a prior the library evaluates as not
finite inside the bounds makes the reference unable to judge it (libpetab-python#607), the committed simulation
tables and reference likelihoods are never read (petab-benchmark-problems#278, #343, #344, #181; AMICI#3503), data
and model faults of the collection are recorded as notes (`NOTES`).
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import libsbml
import numpy as np
import pandas as pd
import roadrunner
import sympy as sp
from scipy import stats

import petab.v1 as petab1
from petab.v1.calculate import calculate_single_llh as llh_v1
from petab.v2.calculate import calculate_single_llh as llh_v2
from petab.v1.math import sympify_petab
from petab.v1.priors import Prior
from petab.v1.distributions import Laplace, Normal, Uniform
from petab.v2.core import Parameter as ParameterV2
from petab.versions import get_major_version

ROOT = Path(__file__).resolve().parent.parent

REF_TOL = 1e-12
CORE_TOL = 1e-10
SIM_REL, SIM_ABS = 1e-6, 1e-10
NLL_REL = 1e-6
GRAD_REL, GRAD_FLOOR = 1e-5, 1e-12
FD_AGREE, FD_HALVINGS = 1e-7, 20
STEADY_TOL = 1e-12
POLISH_FROM = 1e-6
LIMIT_SECONDS = 7200.0
# the gradient's point (ACCEPTANCE.md R-PB, owner decisions after the harness review)
GRADIENT_SEED = 20261227
GRADIENT_SHIFT = 0.3
AMICI_TOLERANCES = (1e-12, 1e-10)
AMICI_VERSIONS = set()  # as AMICI's environment reports it

# libroadrunner 2.12.0 defects confirmed upstream whose cases take AMICI as the simulation reference: id, how it is
# confirmed, the stated condition (decided on the SBML model before any run, `rr_defects`), AMICI's own open defect in
# that area (then neither reference judges it: `not tested`)
RR_DEFECTS = (
    dict(id="sys-bio/roadrunner#1498", confirmed="fixed by merged PR sys-bio/roadrunner#1503 (2026-12-10, after 2.12.0)",
         condition="an event trigger with an equality (eq)", amici="AMICI-dev/AMICI#3800"),
    dict(id="sys-bio/roadrunner#1499", confirmed="fixed by merged PR sys-bio/roadrunner#1503 (2026-12-10, after 2.12.0)",
         condition="ceiling or floor in a kinetic law or rate rule, with the assignment rules and function "
                   "definitions it uses", amici=None),
)


class RefError(Exception):
    """The reference cannot run the problem."""


class RefTimeout(Exception):
    pass


class HarnessLimit(Exception):
    """Something the problem has that this harness does not implement."""


class CoreFailed(Exception):
    """The core failed where the harness asked it for more than the first evaluation."""


class CoreBroke(CoreFailed):
    """The core timed out or wrote what cannot be read."""

    def __init__(self, what):
        super().__init__(f"core crashed/timed out: {what}")


class HarnessDefect(Exception):
    """The harness disagrees with itself: the run stops, no problem is marked."""


def scalar(v):
    """A table cell: a float, or the name it holds."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v).strip()


def tokens(cell):
    if cell is None or (isinstance(cell, float) and math.isnan(cell)) or str(cell).strip() == "":
        return []
    return [scalar(t) for t in str(cell).split(";")]


def text_or_none(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() in ("", "nan"):
        return None
    return str(v)


# ---------------------------------------------------------------------------------------------- the problem tables


class Spec:
    """What the reference needs of a problem, from either PEtab version.

    params: id -> dict(scale, nominal (linear), estimate, prior (kind, a, b) | None)
    experiments: key -> (pre-equilibration overrides | None, simulation overrides); overrides: target -> float | id
    observables: id -> dict(formula, noise (sympy), scale, distribution, obs_ph, noise_ph)
    rows: one per measurement, in file order
    """

    def __init__(self):
        self.params = {}
        self.experiments = {}
        self.observables = {}
        self.rows = []
        self.sbml = None
        self.v2 = False
        self.own = {}  # v2: experiment key -> what its simulation period itself sets
        self.table_llh = None  # v1: (measurement_df, observable_df, parameter_df) for calculate_llh


def yaml_of(d):
    import yaml

    return yaml.safe_load((d / "problem.yaml").read_text())


def load_v1(d):
    spec = Spec()
    y = yaml_of(d)
    prob = y["problems"][0]
    spec.sbml = d / prob["sbml_files"][0]
    pdf = petab1.get_parameter_df(str(d / y["parameter_file"]))
    odf = petab1.get_observable_df(str(d / prob["observable_files"][0]))
    cdf = petab1.get_condition_df(str(d / prob["condition_files"][0]))
    mdf = petab1.get_measurement_df(str(d / prob["measurement_files"][0]))
    for pid, r in pdf.iterrows():
        prior = None
        estimate = int(r.get("estimate", 1)) == 1
        if text_or_none(r.get("objectivePriorType")) and estimate:
            try:
                prior = Prior.from_par_dict(r.to_dict(), type_="objective")
            except ValueError as e:  # the library refuses it
                prior = RefError(f"the petab library refuses a prior: {e}")
        spec.params[pid] = dict(
            scale=text_or_none(r.get("parameterScale")) or "lin",
            nominal=float(r["nominalValue"]),
            lower=float(r["lowerBound"]), upper=float(r["upperBound"]),
            estimate=estimate,
            prior=prior,
        )
    conds = {}
    for cid, r in cdf.iterrows():
        ov = {}
        for col, v in r.items():
            if col == "conditionName" or (isinstance(v, float) and math.isnan(v)):
                continue
            ov[col] = scalar(v)
        conds[cid] = ov
    for oid, r in odf.iterrows():
        o = dict(
            formula=sympify_petab(r["observableFormula"]),
            noise=sympify_petab(r["noiseFormula"]),
            scale=text_or_none(r.get("observableTransformation")) or "lin",
            distribution=text_or_none(r.get("noiseDistribution")) or "normal",
        )
        for kind in ("observable", "noise"):
            names = {s.name for s in (o["formula"].free_symbols | o["noise"].free_symbols)}
            pat = re.compile(rf"^{kind}Parameter(\d+)_{re.escape(oid)}$")
            found = sorted((int(m.group(1)), n) for n in names for m in [pat.match(n)] if m)
            o[f"{kind}_ph" if kind == "noise" else "obs_ph"] = [n for _, n in found]
        spec.observables[oid] = o
    for _, r in mdf.iterrows():
        sim = str(r["simulationConditionId"])
        pre = text_or_none(r.get("preequilibrationConditionId"))
        key = (pre, sim)
        if key not in spec.experiments:
            spec.experiments[key] = (None if pre is None else conds[pre], conds[sim])
        spec.rows.append(dict(
            observable=str(r["observableId"]), key=key, condition=sim, preequilibration=pre, time=float(r["time"]),
            y=float(r["measurement"]), obs_par=tokens(r.get("observableParameters")),
            noise_par=tokens(r.get("noiseParameters"))))
    spec.table_llh = (mdf, odf, pdf)
    return spec


def load_v2(d):
    spec = Spec()
    spec.v2 = True
    y = yaml_of(d)
    if len(y["model_files"]) != 1:
        raise HarnessLimit("a v2 problem with several models")
    spec.sbml = d / next(iter(y["model_files"].values()))["location"]

    def table(key):
        frames = [pd.read_csv(d / f, sep="\t", dtype=str) for f in y.get(key, [])]
        return pd.concat(frames) if frames else pd.DataFrame()

    for _, r in table("parameter_files").iterrows():
        estimate = str(r["estimate"]).strip().lower() in ("true", "1", "1.0")
        prior = None
        if text_or_none(r.get("priorDistribution")) and estimate:
            try:
                prior = ParameterV2.model_validate(r.dropna().to_dict()).prior_dist
            except (ValueError, IndexError) as e:  # IndexError: a uniform prior without its two numbers
                prior = RefError(f"the petab library refuses a prior: {e}")
        spec.params[r["parameterId"]] = dict(
            scale="lin", nominal=float(r["nominalValue"]),
            lower=float(r["lowerBound"]), upper=float(r["upperBound"]), estimate=estimate, prior=prior)
    conds = {}
    for _, r in table("condition_files").iterrows():
        v = sympify_petab(r["targetValue"])
        if v.is_number:
            value = float(v)
        elif v.is_Symbol:
            value = v.name
        else:
            raise HarnessLimit("a v2 condition with an expression as target value")
        conds.setdefault(r["conditionId"], {})[r["targetId"]] = value
    periods = {}
    for _, r in table("experiment_files").iterrows():
        cid = text_or_none(r.get("conditionId"))
        periods.setdefault(r["experimentId"], []).append((float(r["time"]), cid))
    for _, r in table("observable_files").iterrows():
        dist = text_or_none(r.get("noiseDistribution")) or "normal"
        spec.observables[r["observableId"]] = dict(
            formula=sympify_petab(r["observableFormula"]), noise=sympify_petab(r["noiseFormula"]),
            scale="lin", distribution=dist,
            obs_ph=[s for s in str(text_or_none(r.get("observablePlaceholders")) or "").split(";") if s],
            noise_ph=[s for s in str(text_or_none(r.get("noisePlaceholders")) or "").split(";") if s])
    for _, r in table("measurement_files").iterrows():
        eid = text_or_none(r.get("experimentId"))
        if eid not in spec.experiments:
            pre, main = None, {}
            if eid is not None:
                per = sorted(periods[eid], key=lambda p: p[0])
                merged = {}
                for t, cid in per:
                    merged.setdefault(t, {}).update(conds.get(cid, {}) if cid else {})
                if -math.inf in merged:
                    pre = merged.pop(-math.inf)
                times = sorted(merged)
                # later periods that change nothing are no periods
                if not times or times[0] != 0.0 or any(merged[t] for t in times[1:]):
                    raise HarnessLimit("a v2 experiment with periods other than one at time 0")
                spec.own[eid] = merged[0.0]
                main = {**(pre or {}), **merged[0.0]}  # see `Reference.experiment`
            spec.experiments[eid] = (pre, main)
        spec.rows.append(dict(
            observable=r["observableId"], key=eid, condition=eid, preequilibration=None, time=float(r["time"]),
            y=float(r["measurement"]), obs_par=tokens(r.get("observableParameters")),
            noise_par=tokens(r.get("noiseParameters"))))
    return spec


# ---------------------------------------------------------------------------------------------------- the reference


def prior_distribution(prior):
    """The library's distribution of a prior (v1 `Prior` or v2 distribution)."""
    if isinstance(prior, RefError):
        raise prior
    return prior.distribution if isinstance(prior, Prior) else prior


def prior_value(prior, theta, scale):
    """The library's negative log prior at theta (on the parameter's scale): the density of the linear value."""
    if isinstance(prior, RefError):
        raise prior
    if isinstance(prior, Prior):
        return float(prior.neglogprior(theta, x_scaled=True))
    return float(-np.log(prior.pdf(unscale(theta, scale))))


def prior_slope(prior, theta, scale):
    """d(negative log prior)/dtheta, exact: the density of x = unscale(theta) is the density of u = x, ln x or
    log10 x (the distribution's log base) times |du/dx|, truncated (a constant factor inside the bounds)."""
    dist = prior_distribution(prior)
    x, dx = unscale(theta, scale), dlinear(theta, scale)
    if dist.logbase is False:
        u, du, dj = x, 1.0, 0.0
    else:
        lnb = math.log(dist.logbase)
        u, du, dj = math.log(x) / lnb, 1.0 / (x * lnb), 1.0 / x  # -ln|du/dx| = ln x + ln ln b
    if isinstance(dist, Normal):
        g = (u - dist.loc) / dist.scale**2
    elif isinstance(dist, Laplace):
        g = math.copysign(1.0, u - dist.loc) / dist.scale if u != dist.loc else 0.0
    elif isinstance(dist, Uniform):
        g = 0.0
    else:
        raise HarnessLimit(f"a prior of the family {type(dist).__name__}")
    return (g * du + dj) * dx


def unscale(x, scale):
    return x if scale == "lin" else math.exp(x) if scale == "log" else 10.0**x


def to_scale(v, scale):
    return v if scale == "lin" else math.log(v) if scale == "log" else math.log10(v)


class Reference:
    def __init__(self, spec, deadline):
        self.spec = spec
        self.deadline = deadline
        doc = libsbml.readSBMLFromFile(str(spec.sbml))
        if doc.getModel() is None:
            raise RefError("libsbml cannot read the model")
        self.doc = doc
        m = doc.getModel()
        self.species = {s.getId(): s for s in m.getListOfSpecies()}
        self.compartments = {c.getId() for c in m.getListOfCompartments()}
        self.parameters = {p.getId() for p in m.getListOfParameters()}
        self.reactions = {r.getId() for r in m.getListOfReactions()}
        self.sim_seconds = 0.0
        self.steady_residual = None  # the largest accepted scaled residual of a steady state
        # the symbols of the formulas that are read from the simulation
        sbml_ids = set(self.species) | self.compartments | self.parameters | self.reactions
        self.compiled = {}
        need = []
        for oid, o in spec.observables.items():
            fs, ns = o["formula"].free_symbols, o["noise"].free_symbols
            fa = sorted(fs, key=lambda s: s.name)
            na = sorted(ns, key=lambda s: s.name)
            self.compiled[oid] = (
                [s.name for s in fa], sp.lambdify(fa, o["formula"], "numpy"),
                [s.name for s in na], sp.lambdify(na, o["noise"], "numpy"))
            for s in fs | ns:
                if s.name in sbml_ids and s.name not in need:
                    need.append(s.name)
        self.need = need

    def selection(self, sid):
        s = self.species.get(sid)
        return f"[{sid}]" if s is not None and not s.getHasOnlySubstanceUnits() else sid

    def values(self, theta):
        """Linear value of every parameter of the table at x (dict id -> scaled value of the estimated ones)."""
        return {pid: unscale(theta[pid], p["scale"]) if p["estimate"] else p["nominal"]
                for pid, p in self.spec.params.items()}

    def number(self, v, values):
        if isinstance(v, str):
            if v not in values:
                raise RefError("a table names a value that is neither a number nor a parameter of the table")
            return values[v]
        return v

    def model(self, values, overrides):
        doc = self.doc.clone()
        m = doc.getModel()

        def put(target, v):
            m.removeInitialAssignment(target)
            if target in self.species:
                s = m.getSpecies(target)
                if s.getHasOnlySubstanceUnits():
                    s.unsetInitialConcentration()
                    s.setInitialAmount(v)
                else:
                    s.unsetInitialAmount()
                    s.setInitialConcentration(v)
            elif target in self.compartments:
                m.getCompartment(target).setSize(v)
            elif target in self.parameters:
                m.getParameter(target).setValue(v)
            else:
                raise RefError("a condition sets something the model has no species, parameter or compartment for")

        for pid, v in values.items():
            if pid in self.parameters:
                put(pid, v)
        for target, v in overrides.items():
            if isinstance(v, float) and math.isnan(v):
                continue
            put(target, self.number(v, values))
        rr = roadrunner.RoadRunner(libsbml.writeSBMLToString(doc))
        rr.setIntegrator("cvode")
        integ = rr.getIntegrator()
        integ.setValue("relative_tolerance", REF_TOL)
        integ.setValue("absolute_tolerance", REF_TOL)
        integ.setValue("stiff", True)
        integ.setValue("maximum_num_steps", 10**7)
        integ.setValue("variable_step_size", False)
        return rr

    def state_ids(self, rr):
        """The state variables, in the order of `getRatesOfChange` (amounts of species, rate-rule variables)."""
        return [rr.model.getStateVectorId(k) for k in range(len(rr.getRatesOfChange()))]

    def steady(self, rr):
        """Bring `rr` to a steady state at the reference's precision: integrate by decades, Newton-polish once
        near, accept when max |dy_i/dt| / max(|y_i|, 1) <= 1e-12 and a tenfold longer integration moves no state
        by more than 1e-12 of max(|y_i|, 1)."""
        ids = self.state_ids(rr)
        if not ids:
            return

        def get():
            return np.array([rr.getValue(i) for i in ids])

        def put(y):
            for i, v in zip(ids, y):
                rr.setValue(i, float(v))

        def rate():
            return np.array(rr.getRatesOfChange(), dtype=float)

        def residual(y, f):
            return float(np.max(np.abs(f) / np.maximum(np.abs(y), 1.0)))

        def polish():
            """Newton in the column space of the Jacobian, which keeps the conservation laws."""
            y = get()
            best = (residual(y, rate()), y)
            for _ in range(10):
                if best[0] <= 0.01 * STEADY_TOL:
                    break
                y = best[1]
                put(y)
                f = rate()
                jac = np.empty((len(ids), len(ids)))
                for k in range(len(ids)):
                    h = 6e-6 * max(abs(y[k]), 1e-3)
                    d = np.zeros(len(ids))
                    d[k] = h
                    put(y + d)
                    hi = rate()
                    put(y - d)
                    jac[:, k] = (hi - rate()) / (2.0 * h)
                u, sv, _ = np.linalg.svd(jac)
                u = u[:, sv > 1e-12 * sv[0]] if sv[0] > 0 else u[:, :0]
                z = np.linalg.lstsq(jac @ u, -f, rcond=None)[0]
                new = y + u @ z
                put(new)
                r = residual(new, rate())
                if not r < best[0]:
                    break
                best = (r, new)
            put(best[1])
            return best

        t, t1, last = 0.0, 10.0, math.inf
        while t1 <= 1e14:
            rr.simulate(times=[t, t1])
            y = get()
            last = residual(y, rate())
            if last <= POLISH_FROM:
                last, z = polish()
                # a root elsewhere than where the integration is going is not this steady state
                near = np.max(np.abs(z - y) / np.maximum(np.abs(y), 1.0)) <= POLISH_FROM
                if near and last <= STEADY_TOL:
                    rr.simulate(times=[t1, 10.0 * t1])
                    moved = np.max(np.abs(get() - z) / np.maximum(np.abs(z), 1.0))
                    put(z)
                    if moved <= STEADY_TOL:
                        self.steady_residual = max(last, self.steady_residual or 0.0)
                        return
                put(y)
            t, t1 = t1, t1 * 10.0
        raise RefError(f"no steady state at the reference's precision (scaled residual {last:.3g})")

    def experiment(self, key, values, times):
        """The needed symbols at `times` (inf: the steady state) of experiment `key`: name -> array.

        PEtab v2 after a pre-equilibration: a change is an assignment made once, at its period's start, and the next
        period starts from the state the one before ended in. PEtab-dev/PEtab, `doc/v2/documentation_data_format.rst`
        (commit fbb47abd9860), section "Reinitialization semantics": "The *current* values are taken from the
        simulation results at the end of the preceding time period." and "The initial model state for the new period
        ... is the model state after all these updates have been applied." So what the pre-equilibration set on a
        constant is still set (petab 0.11 `petab/v2/converters.py`, line 100: "since the value set at the start
        persists"), and what it set on a state variable is not set again: the state reached is carried over, unless
        the simulation period itself sets it. The spec evaluates initial assignments at the first period only (section
        "Initialization and parameter application"), so in the model rebuilt for the second one every non-state
        quantity with an initial assignment is set to its value at the end of the first."""
        pre, over = self.spec.experiments[key]
        state = None
        if pre is not None:
            rr = self.model(values, pre)
            t0 = time.perf_counter()
            self.steady(rr)
            self.sim_seconds += time.perf_counter() - t0
            state = {i: rr.getValue(i) for i in self.state_ids(rr)}
            if self.spec.v2:
                own = self.spec.own[key]
                frozen = {}
                for ia in self.doc.getModel().getListOfInitialAssignments():
                    target = ia.getSymbol()
                    if target in state or target in own:
                        continue
                    if target not in self.species and target not in self.compartments | self.parameters:
                        raise HarnessLimit("initial assignments in later periods")  # a stoichiometry
                    frozen[target] = float(rr.getValue(self.selection(target)))
                over = {**frozen, **{k: v for k, v in over.items() if k in own or k not in state}}
        rr = self.model(values, over)
        if state is not None:
            for i, v in state.items():
                if i not in over or (isinstance(over[i], float) and math.isnan(over[i])):
                    rr.setValue(i, v)
        sel = ["time"] + [self.selection(s) for s in self.need]
        finite = sorted({t for t in times if math.isfinite(t)})
        if finite and finite[0] < 0:
            raise RefError("a measurement before time 0")
        grid = sorted({0.0, *finite})
        if len(grid) == 1:
            grid.append(1.0)
        rr.timeCourseSelections = sel
        t0 = time.perf_counter()
        res = np.array(rr.simulate(times=grid))
        table = {t: res[i] for i, t in enumerate(grid)}
        if any(math.isinf(t) for t in times):
            rr.reset()
            if state is not None:
                for i, v in state.items():
                    if i not in over or (isinstance(over[i], float) and math.isnan(over[i])):
                        rr.setValue(i, v)
            self.steady(rr)
            table[math.inf] = np.array([rr.getValue(s) if s != "time" else math.inf for s in sel])
        self.sim_seconds += time.perf_counter() - t0
        out = np.array([table[t] for t in times])
        if not np.all(np.isfinite(out[:, 1:])):
            raise RefError("the simulation has values that are not finite")
        return {s: out[:, 1 + k] for k, s in enumerate(self.need)}

    def run(self, theta):
        """(simulation, sigma) per measurement row at x."""
        if time.monotonic() > self.deadline:
            raise RefTimeout()
        values = self.values(theta)
        rows = self.spec.rows
        sim = np.empty(len(rows))
        sigma = np.empty(len(rows))
        by_key = {}
        for i, r in enumerate(rows):
            by_key.setdefault(r["key"], []).append(i)
        for key, idx in by_key.items():
            got = self.experiment(key, values, [rows[i]["time"] for i in idx])
            for n, i in enumerate(idx):
                r = rows[i]
                o = self.spec.observables[r["observable"]]
                env = {}
                for ph, pars in ((o["obs_ph"], r["obs_par"]), (o["noise_ph"], r["noise_par"])):
                    if len(ph) != len(pars):
                        raise RefError("a measurement's parameter overrides do not match the placeholders")
                    env.update({name: self.number(v, values) for name, v in zip(ph, pars)})

                def value(name):
                    if name in env:
                        return env[name]
                    if name in got:
                        return got[name][n]
                    if name in values:
                        return values[name]
                    if name == "time":
                        return r["time"]
                    raise RefError("a formula reads a symbol that is nowhere defined")

                fa, f, na, g = self.compiled[r["observable"]]
                sim[i] = float(f(*[value(s) for s in fa]))
                env[r["observable"]] = sim[i]
                sigma[i] = float(g(*[value(s) for s in na]))
        return sim, sigma

    def nll_of(self, theta, sim, sigma):
        total = 0.0
        for r, h, s in zip(self.spec.rows, sim, sigma):
            o = self.spec.observables[r["observable"]]
            # v2 names the log-normal and log-Laplace distributions; v1 gives the observable a transformation
            fn = llh_v2 if o["distribution"].startswith("log-") else llh_v1
            total -= fn(r["y"], h, o["scale"], o["distribution"], s)
        total += sum(self.prior_terms(theta))
        return float(total)

    def prior_terms(self, theta):
        """Each estimated parameter's objective prior as the library's negative log density, which its likelihood
        does not hold. A prior of positive density everywhere (normal, Laplace) that the library evaluates as not
        finite inside the bounds is the library's numerics (libpetab-python#607): the reference cannot judge it."""
        for pid, p in self.spec.params.items():
            if p["prior"] is None or not p["estimate"]:
                continue
            t = theta[pid]
            v = prior_value(p["prior"], t, p["scale"])
            inside = to_scale(p["lower"], p["scale"]) <= t <= to_scale(p["upper"], p["scale"]) if (
                p["scale"] == "lin" or p["lower"] > 0) else t <= to_scale(p["upper"], p["scale"])
            if not math.isfinite(v) and inside and not isinstance(prior_distribution(p["prior"]), Uniform):
                raise RefError("the petab library's prior is not finite inside the bounds (libpetab-python#607)")
            yield v

    def prior_gradient(self, theta, ids):
        """d(prior terms of `nll_of`)/dtheta (exact, `prior_slope`): AMICI's likelihood gradient does not hold
        them."""
        g = np.zeros(len(ids))
        for j, pid in enumerate(ids):
            p = self.spec.params[pid]
            if p["prior"] is not None and p["estimate"]:
                g[j] = prior_slope(p["prior"], theta[pid], p["scale"])
        return g

    def nll(self, theta):
        sim, sigma = self.run(theta)
        v = self.nll_of(theta, sim, sigma)
        if not math.isfinite(v):
            raise RefError("the negative log-likelihood is not finite")
        return v

    def gradient(self, theta, ids):
        """Converged central difference of nll on the parameter scales (G2's rule, the gradient as one column)."""

        def cd(k):
            g = np.empty(len(ids))
            for j, pid in enumerate(ids):
                h = 1e-3 * max(abs(theta[pid]), 1e-3) * 0.5**k
                hi = self.nll({**theta, pid: theta[pid] + h})
                lo = self.nll({**theta, pid: theta[pid] - h})
                g[j] = (hi - lo) / (2.0 * h)
            return g

        prev, best = cd(0), (math.inf, None, 0)
        for k in range(1, FD_HALVINGS + 1):
            cur = cd(k)
            change = float(np.linalg.norm(cur - prev) / max(np.linalg.norm(cur), 1e-300))
            if change < best[0]:
                best = (change, cur, k)
            prev = cur
            if change <= FD_AGREE:
                return cur, dict(converged=True, halvings=k, smallest_change=change)
        # not converged: the column of the smallest change is kept for the record only, the check fails
        return best[1], dict(converged=False, halvings=FD_HALVINGS, smallest_change=best[0])

    def library_table_nll(self, sim):
        """The library's `calculate_llh` on the tables (v1), where it can evaluate the noise formulas."""
        if self.spec.table_llh is None:
            return None
        mdf, odf, pdf = self.spec.table_llh
        sdf = mdf.rename(columns={"measurement": "simulation"}).copy()
        sdf["simulation"] = sim
        try:
            return -float(petab1.calculate_llh(mdf, sdf, odf, pdf))
        except Exception:  # noise formulas of states: the function does not take them
            return None


def seeded_point(spec, est):
    """Each estimated parameter shifted by a uniform draw in [-0.3, 0.3] on its scale, clipped to its bounds; the
    draws in the parameter table's order."""
    draws = np.random.default_rng(GRADIENT_SEED).uniform(-GRADIENT_SHIFT, GRADIENT_SHIFT, len(est))
    out = {}
    for pid, u in zip(est, draws):
        p = spec.params[pid]
        lo = -math.inf if p["scale"] != "lin" and p["lower"] <= 0 else to_scale(p["lower"], p["scale"])
        hi = to_scale(p["upper"], p["scale"])
        out[pid] = float(min(max(to_scale(p["nominal"], p["scale"]) + u, lo), hi))
    return out


def amici_gradients(amici_python, models, directory, work, points, routed=None):
    """AMICI's likelihood gradient on the parameter scales at each of `points` and both tolerances, from a
    subprocess of AMICI's own environment: point name -> tolerance -> (llh, {id: d llh / d theta}). `routed`
    (the estimated ids of a case whose simulation reference is AMICI): also its rows (point -> tolerance ->
    (simulation, sigma)) and its central difference at the seeded point, returned as `(gradients, rows, fd)`."""
    req, out = work / "amici_request.json", work / "amici_result.json"
    out.unlink(missing_ok=True)
    extra = {} if routed is None else dict(
        rows=True, fd=dict(point="seeded", ids=list(routed), agree=FD_AGREE, halvings=FD_HALVINGS))
    req.write_text(json.dumps(dict(problem=str(directory / "problem.yaml"), models=str(models),
                                   tolerances=list(AMICI_TOLERANCES), points=points, out=str(out), **extra)))
    try:
        r = subprocess.run([str(amici_python), "-I", str(ROOT / "gates" / "petab_benchmarks_amici.py"), str(req)],
                           capture_output=True, text=True, timeout=LIMIT_SECONDS)
        (work / "amici.log").write_text(r.stdout + r.stderr)
        lines = r.stderr.strip().splitlines()
        why = lines[-1] if lines else f"exit {r.returncode}"
    except subprocess.TimeoutExpired:
        why = "did not finish in 2 h"
    # the file is written after the seeded point and again after the nominal one, so what happens at the nominal
    # point costs only the information entry
    if not out.exists():
        raise RefError("AMICI failed: " + why)
    got = json.loads(out.read_text())
    AMICI_VERSIONS.add(got["version"])
    grads = {name: {float(tol): (v["llh"], v["sllh"]) for tol, v in per.items()}
             for name, per in got["points"].items()}
    if routed is None:
        return grads
    if "fd" not in got or set(got["points"]) != set(points):
        raise RefError("AMICI failed: " + why)
    rows = {name: {float(tol): (np.array(v["simulation"], dtype=float), np.array(v["sigma"], dtype=float))
                   for tol, v in per.items()} for name, per in got["points"].items()}
    return grads, rows, got["fd"]


def rr_defects(doc):
    """The entries of `RR_DEFECTS` whose stated condition the SBML document meets (decided on the model alone)."""
    m = doc.getModel()
    funcs = {f.getId(): f.getMath() for f in m.getListOfFunctionDefinitions()}
    assigned = {r.getVariable(): r.getMath() for r in m.getListOfRules() if r.isAssignment()}

    def walk(ast, seen, want):
        if ast is None:
            return False
        if ast.getType() in want:
            return True
        name = ast.getName() if ast.isName() or ast.getType() == libsbml.AST_FUNCTION else None
        for table in (assigned, funcs):
            if name in table and name not in seen:
                seen.add(name)
                if walk(table[name], seen, want):
                    return True
        return any(walk(ast.getChild(i), seen, want) for i in range(ast.getNumChildren()))

    eq = any(walk(e.getTrigger().getMath() if e.isSetTrigger() else None, set(), {libsbml.AST_RELATIONAL_EQ})
             for e in m.getListOfEvents())
    jumps = {libsbml.AST_FUNCTION_CEILING, libsbml.AST_FUNCTION_FLOOR}
    rates = [r.getKineticLaw().getMath() for r in m.getListOfReactions() if r.isSetKineticLaw()]
    rates += [r.getMath() for r in m.getListOfRules() if r.isRate()]
    floor = any(walk(a, set(), jumps) for a in rates)
    hit = {"sys-bio/roadrunner#1498": eq, "sys-bio/roadrunner#1499": floor}
    return [d for d in RR_DEFECTS if hit[d["id"]]]


class AmiciSimulation:
    """The simulation reference of a routed case: AMICI's rows at 1e-12 with the library's likelihood and priors
    (through `ref`, whose libroadrunner models are never built), and the central difference of AMICI's likelihood as
    the guard."""

    name = "AMICI"

    def __init__(self, ref, rows, fd, est):
        self.ref, self.rows, self.fd, self.est = ref, rows, fd, est
        self.points = {}

    def prior_terms(self, theta):
        return self.ref.prior_terms(theta)

    def prior_gradient(self, theta, ids):
        return self.ref.prior_gradient(theta, ids)

    def at(self, name):
        sim, sigma = self.rows[name][AMICI_TOLERANCES[0]]
        if not (np.all(np.isfinite(sim)) and np.all(np.isfinite(sigma))):
            raise RefError("AMICI's simulation has values that are not finite")
        return sim, sigma

    def nll(self, theta):
        name = next(n for n, t in self.points.items() if t == theta)
        v = self.ref.nll_of(theta, *self.at(name))
        if not math.isfinite(v):
            raise RefError("the negative log-likelihood is not finite")
        return v

    def gradient(self, theta, ids):
        assert theta == self.points["seeded"] and list(ids) == list(self.est)
        g = np.array([self.fd["gradient"][p] for p in ids], dtype=float) + self.prior_gradient(theta, ids)
        return g, dict(converged=self.fd["converged"], halvings=self.fd["halvings"],
                       smallest_change=self.fd["smallest_change"])


def distance(g, ref):
    """G2's Jacobian rule on the gradient as one column: the difference as a fraction of its bound."""
    frac = float(np.linalg.norm(g - ref) / (GRAD_REL * max(np.linalg.norm(ref), GRAD_FLOOR)))
    return frac if math.isfinite(frac) else math.inf


def gradient_checks(rec, ref, spec, est, core_nominal, core_at, amici_at):
    """The gradient check at the seeded point against AMICI, the finite-difference guard, and the nominal
    gradient for information. `core_at(theta)` -> (nll, {id: gradient}[, held scale rows]); `amici_at(points)` as
    `amici_gradients`. Raises where the reference cannot give a gradient to compare with: the check is then
    `not tested`, never a difference."""
    nominal = {p: to_scale(spec.params[p]["nominal"], spec.params[p]["scale"]) for p in est}
    seeded = seeded_point(spec, est)
    core_nll, core_g, *held = core_at(seeded)
    held = held[0] if held else 0
    g = np.array([core_g.get(p, math.nan) for p in est], dtype=float)
    if not np.all(np.isfinite(g)):
        rec["checks"]["gradient"] = failed_check("core returned NaN")
        return
    got = amici_at(dict(nominal=nominal, seeded=seeded))

    def reference(name, theta, tol):
        llh, sllh = got[name][tol]
        missing = [p for p in est if sllh.get(p) is None or not math.isfinite(sllh[p])]
        if missing:
            raise RefError(f"AMICI gives no sensitivity for {len(missing)} of {len(est)} estimated parameters")
        return -np.array([sllh[p] for p in est], dtype=float) + ref.prior_gradient(theta, est)

    info = rec["gradient_nominal"] = dict(note="information only")
    try:
        at_nominal = reference("nominal", nominal, AMICI_TOLERANCES[0])
        info["core_vs_amici"] = distance(np.array([core_nominal[p] for p in est]), at_nominal)
        info["amici_norm"] = float(np.linalg.norm(at_nominal))
    except (RefError, KeyError) as e:
        info["note"] = f"information only; not available ({type(e).__name__})"

    tight, loose = (reference("seeded", seeded, t) for t in AMICI_TOLERANCES)
    agree = distance(loose, tight)
    record = rec["gradient_reference"] = dict(amici_tolerances_agreement=agree, norm=float(np.linalg.norm(tight)))
    if not agree <= 1.0:
        raise RefError(f"reference gradient not converged: AMICI at 1e-10 against 1e-12 is {agree:.3g} of the bound")
    # the same problem on both reference sides: their likelihoods at the point
    own = ref.nll(seeded)
    lik = own - float(sum(ref.prior_terms(seeded)))
    same = abs(-got["seeded"][AMICI_TOLERANCES[0]][0] - lik) / max(abs(lik), 1e-300)
    record["amici_llh_vs_reference"] = same
    record["core_nll_vs_reference_at_point"] = abs(core_nll - own) / max(abs(own), 1e-300)
    if not same <= NLL_REL:
        other = "the library's on AMICI's simulation" if getattr(ref, "name", None) == "AMICI" else "libroadrunner's"
        rec["gradient_untested"] = (f"reference inconsistent: AMICI's and {other} log-likelihood at the "
                                    f"seeded point differ by {same:.3g} relative")
        return
    try:
        fd, fdi = ref.gradient(seeded, est)
    except Exception as e:  # the difference does not exist here: no guard
        record["guard"] = dict(exists=False, reason=type(e).__name__)
    else:
        record["guard"] = dict(exists=fdi["converged"], smallest_change=fdi["smallest_change"],
                               halvings=fdi["halvings"], difference_vs_amici=distance(fd, tight))
        if fdi["converged"] and not distance(fd, tight) <= 1.0:
            rec["gradient_untested"] = ("reference inconsistent: the converged central difference and AMICI differ "
                                        f"by {distance(fd, tight):.3g} of the bound at the seeded point")
            return
    entry = check_of(distance(g, tight))
    if held:
        entry["held_scale_rows"] = held
        if not entry["passed"]:
            entry["note"] = f"{entry['worst_fraction']:.3g} of the bound; {held} scale rows held at 0"
    rec["checks"]["gradient"] = entry


# --------------------------------------------------------------------------------------------------------- the core


def run_core(core, args):
    try:
        return subprocess.run([str(core), *args], capture_output=True, text=True, timeout=LIMIT_SECONDS)
    except subprocess.TimeoutExpired:
        raise CoreBroke(f"{args[0]} did not finish in 2 h") from None


def read_json(path, what):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        raise CoreBroke(f"no readable {what}") from None


def eval_lines(stdout):
    """`eval --gradient`'s two lines: (the evaluation, the gradient)."""
    try:
        ev, gr = [json.loads(x) for x in stdout.splitlines() if x.startswith("{")][:2]
        ev["nll"], gr["ids"], gr["gradient"], gr["gradient_seconds"], gr["held_scale_rows"]
    except (ValueError, KeyError, TypeError):
        raise CoreBroke("unreadable eval output") from None
    return ev, gr


def identifiers(d):
    """Every identifier of a problem's tables, to keep them out of the recorded error texts."""
    out = set()
    for f in d.glob("*.tsv"):
        try:
            df = pd.read_csv(f, sep="\t", dtype=str)
        except Exception:
            continue
        out.update(df.columns)
        for c in df.columns:
            if c.endswith("Id") or c in ("observableParameters", "noiseParameters", "targetValue"):
                for v in df[c].dropna():
                    out.update(str(v).split(";"))
    for f in d.glob("*.xml"):
        out.update(re.findall(r'\bid="([^"]+)"', f.read_text(errors="replace")))
    keep = {"comp", "conditionId", "model", "time", "observableId", "sbml"}
    return {i for i in out if i not in keep and re.fullmatch(r"[A-Za-z_]\w*", i)}


def clean(text, d, ids):
    """An error text without paths, identifiers or values."""
    text = " ".join(str(text).split())
    # the core's error as its Debug form: its message, without the place (an id) it names
    m = re.search(r'(Unsupported) \{ feature: "((?:[^"\\]|\\.)*)", at: "(?:[^"\\]|\\.)*" \}', text) or \
        re.search(r'(Invalid|Input)\("((?:[^"\\]|\\.)*)"\)', text)
    if m:
        text = f"{m.group(1).lower()}: " + m.group(2).replace('\\"', "'").replace("\\'", "'")
    text = text.replace(str(d), "<problem>")
    # a placeholder names its observable: `observableParameter1_<id>`
    text = re.sub(r"\b(observable|noise)Parameter(\d+)_\w+", r"\1Parameter\2_<id>", text)
    text = re.sub(r'Some\(Str\(("[\d.]+")\)\)', r"\1", text)
    text = re.sub(r"(/[\w.\-]+){2,}/?", "<path>", text)
    long = sorted((i for i in ids if len(i) >= 4 and ("_" in i or any(c.isdigit() for c in i))), key=len, reverse=True)
    for i in long:
        text = text.replace(i, "<id>")
    text = re.sub(r"""(["'])([^"']*)\1""",
                  lambda m: m.group(0) if m.group(2) == "comp" or re.fullmatch(r"[\d.]+", m.group(2)) else "<name>", text)
    for i in sorted(ids, key=len, reverse=True):
        if len(i) >= 2:
            text = re.sub(rf"(?<![\w<]){re.escape(i)}(?![\w>])", "<id>", text)
    return text[:300]


def check_of(fraction, **more):
    return dict(passed=bool(fraction <= 1.0), worst_fraction=float(fraction), **more)


def failed_check(note, **more):
    return dict(passed=False, worst_fraction=None, note=note, **more)


def nan_of(v):
    """The core writes a value that is not finite as JSON null."""
    return math.nan if v is None else float(v)


def panic_message(stderr):
    """(panicked, the message) of a failed core run."""
    lines = stderr.strip().splitlines()
    at = next((i for i, x in enumerate(lines) if "panicked at" in x), None)
    msg = " ".join(lines[at + 1:at + 2] if at is not None else lines[-1:])
    return at is not None, msg.removeprefix("pktcore-fit: ")


def import_failure(rec, returncode, stderr, d, ids):
    """A refusal by name (the program's own exit) is `not tested`; anything else is a crash of the core."""
    panicked, msg = panic_message(stderr)
    if returncode == 2 and not panicked:
        rec["blocker"] = "core import refuses: " + clean(stderr.strip().removeprefix("pktcore-fit: "), d, ids)
    else:
        rec["checks"]["core"] = failed_check("core crashed on import: " + clean(msg, d, ids))


def eval_failure(rec, stderr, d, ids):
    panicked, msg = panic_message(stderr)
    if msg.startswith("problem:") or "Unsupported" in msg:
        rec["blocker"] = "core refuses the problem: " + clean(msg, d, ids)
    elif "SolveFailed" in msg or not panicked or msg.startswith(("evaluate:", "jacobian:")):
        rec["checks"]["core"] = failed_check("core fails to simulate: " + clean(msg, d, ids))
    else:
        rec["checks"]["core"] = failed_check("core crashed: " + clean(msg, d, ids))


def rows_mismatch(sims, spec, conditions):
    """What differs between the core's measurement rows and the reference's, or None. `conditions`: id -> constants
    of the core's problem. v1 compares condition ids; v2, where the core merges equal experiments under one id,
    what the experiment's periods set."""
    if len(sims) != len(spec.rows):
        return "count"
    # one condition that sets nothing and no pre-equilibration: the core's problem has no conditions
    trivial = len(spec.experiments) == 1 and all(pre is None and not over for pre, over in spec.experiments.values())
    targets = {t for pre, over in spec.experiments.values() for t in (*(pre or {}), *over)}
    names = {row["observable"] for row in spec.rows}

    def same(cid, want):
        have = {} if cid is None else conditions.get(cid)
        if have is None:
            return False
        have = {t: v for t, v in have.items() if t in targets}
        return have.keys() == want.keys() and all(
            isinstance(v, float) and math.isclose(have[t], v, rel_tol=1e-15) for t, v in want.items())

    for c, row in zip(sims, spec.rows):
        got = c["observable"]
        # v2: an observable whose placeholders take several sets of values is split into `{id}__1`, ...
        split = spec.v2 and got not in names and re.fullmatch(re.escape(row["observable"]) + r"__\d+", got)
        if got != row["observable"] and not split:
            return "observable"
        if not (c["time"] == row["time"] or (c["time"] is None and math.isinf(row["time"]))):
            return "time"
        if spec.v2:
            pre, over = spec.experiments[row["key"]]
            if (c["preequilibration"] is None) != (pre is None):
                return "condition"
            if not (same(c["condition"], over) and same(c["preequilibration"], pre or {})):
                return "condition"
        else:
            ids = (c["condition"], c["preequilibration"])
            if ids != (row["condition"], row["preequilibration"]) and not (trivial and ids == (None, None)):
                return "condition"
    return None


def one(pid, version, d, work, core, limit, amici):
    """One problem and version: its record, not yet decided, and what the v1/v2 check needs of the core (nominal
    nll and gradient, a gradient at another point, the parameter table), or None if the core did not run."""
    rec = dict(id=pid, version=version, outcome=None, reason=None, blocker=None, checks={}, core_seconds=None,
               reference_seconds=None)
    work.mkdir(parents=True, exist_ok=True)
    ids = identifiers(d)
    pj = work / "problem.json"
    pj.unlink(missing_ok=True)
    tol = ["--rtol", str(CORE_TOL), "--atol", str(CORE_TOL)]
    try:
        r = run_core(core, ["import", str(d), str(pj)])
        if r.returncode != 0:
            import_failure(rec, r.returncode, r.stderr, d, ids)
            return rec, None
        try:
            conditions = {c["id"]: c["constants"] for c in read_json(pj, "problem").get("conditions", [])}
        except (KeyError, TypeError, AttributeError):
            raise CoreBroke("unreadable problem") from None
        simf = work / "simulations.json"
        simf.unlink(missing_ok=True)
        r = run_core(core, ["eval", str(pj), *tol, "--simulations", str(simf), "--gradient"])
        (work / "core_eval.txt").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            eval_failure(rec, r.stderr, d, ids)
            return rec, None
        ev, grad = eval_lines(r.stdout)
        sims = read_json(simf, "simulations")
        keys = {"observable", "condition", "preequilibration", "time", "simulation"}
        if not (isinstance(sims, list) and all(isinstance(c, dict) and keys <= c.keys() for c in sims)):
            raise CoreBroke("unreadable simulations")
    except CoreBroke as e:
        rec["checks"]["core"] = failed_check(str(e))
        return rec, None
    rec["core_seconds"] = grad["gradient_seconds"]

    def core_at(theta):
        named = work / "x_seeded.json"
        named.write_text(json.dumps(theta))
        r = run_core(core, ["eval", str(pj), *tol, "--x-named", str(named), "--gradient"])
        (work / "core_eval_seeded.txt").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            raise CoreFailed("core fails at the seeded point: " + clean(panic_message(r.stderr)[1], d, ids))
        ev, gr = eval_lines(r.stdout)
        return (nan_of(ev["nll"]), {i: nan_of(v) for i, v in zip(gr["ids"], gr["gradient"])},
                gr["held_scale_rows"])

    kept = dict(nll=nan_of(ev["nll"]), gradient={i: nan_of(v) for i, v in zip(grad["ids"], grad["gradient"])},
                at=core_at, params=None, spec=None, priors=False)

    def why(e):
        if isinstance(e, RefTimeout):
            return "reference did not finish in 2 h"
        if isinstance(e, HarnessLimit):
            return f"harness: {e}"  # the harness's own words: no identifiers
        return f"reference cannot run it: {type(e).__name__}: " + clean(e, d, ids)

    ref = None
    try:
        spec = (load_v1 if version == "v1" else load_v2)(d)
        kept.update(params=spec.params, spec=spec,
                    priors=any(q["prior"] is not None and q["estimate"] for q in spec.params.values()))
        differ = rows_mismatch(sims, spec, conditions)
        if differ:
            rec["checks"]["rows"] = failed_check(f"core and reference measurement rows differ: {differ}")
            return rec, kept
        ref = Reference(spec, time.monotonic() + limit)
        est = [p for p, q in spec.params.items() if q["estimate"]]
        theta = {p: to_scale(spec.params[p]["nominal"], spec.params[p]["scale"]) for p in est}
        defects = rr_defects(ref.doc)
        rec["simulation_reference"] = dict(reference="AMICI" if defects else "libroadrunner",
                                           defects=[x["id"] for x in defects])
        if defects:
            both = [x for x in defects if x["amici"]]
            if both:
                raise RefError("libroadrunner 2.12 defect " + ", ".join(x["id"] for x in both) + " and AMICI's open "
                               "defect " + ", ".join(x["amici"] for x in both) + " in the same area: neither "
                               "reference judges it")
            if spec.v2:
                raise HarnessLimit("the AMICI simulation route reads PEtab v1 problems only")
            seeded = seeded_point(spec, est)
            t0 = time.perf_counter()
            grads, rows, fd = amici_gradients(amici[0], amici[1] / f"{pid}_{version}", d, work,
                                              dict(nominal=theta, seeded=seeded), routed=est)
            rec["reference_seconds"] = time.perf_counter() - t0
            routed = AmiciSimulation(ref, rows, fd, est)
            routed.points = dict(nominal=theta, seeded=seeded)
            sim, sigma = routed.at("nominal")
        else:
            sim, sigma = ref.run(theta)
            rec["reference_seconds"] = ref.sim_seconds
            if ref.steady_residual is not None:
                rec["reference_steady_residual"] = ref.steady_residual

        # simulated observables, per observable and condition
        groups = {}
        for i, row in enumerate(spec.rows):
            groups.setdefault((row["observable"], row["key"]), []).append(i)
        h = np.array([nan_of(c["simulation"]) for c in sims])
        if not np.all(np.isfinite(h)):
            rec["checks"]["simulations"] = failed_check("core returned NaN")
        else:
            worst = 0.0
            for idx in groups.values():
                bound = SIM_REL * np.max(np.abs(sim[idx])) + SIM_ABS
                worst = max(worst, np.max(np.abs(h[idx] - sim[idx])) / bound)
            rec["checks"]["simulations"] = check_of(worst, rows=len(sims), groups=len(groups))

        nll = ref.nll_of(theta, sim, sigma)
        table = ref.library_table_nll(sim)
        if table is not None:
            # (the library's function has no objective priors; `nll` does)
            data = nll - sum(ref.prior_terms(theta))
            if not abs(table - data) <= 1e-9 * abs(data):
                raise HarnessDefect(f"{pid} {version}: the row sum differs from the library's calculate_llh")
            rec["library_table_llh_agrees"] = True
        if not math.isfinite(kept["nll"]):
            rec["checks"]["nll"] = failed_check("core returned NaN")
        else:
            rec["checks"]["nll"] = check_of(abs(kept["nll"] - nll) / (NLL_REL * max(abs(nll), 1e-300)))
        (work / "reference.json").write_text(json.dumps(dict(nll=nll, simulation=sim.tolist())))
    except HarnessDefect:
        raise
    except Exception as e:  # the reference cannot run it: recorded
        rec["blocker"] = why(e)
        return rec, kept

    # the gradient: a failure here keeps the checks made above
    def amici_at(points):
        if defects:  # the routed case's run above
            return grads
        return amici_gradients(amici[0], amici[1] / f"{pid}_{version}", d, work, points)

    if defects:
        ref = routed

    if sorted(grad["ids"]) != sorted(est):
        rec["checks"]["gradient"] = failed_check("estimated parameter sets differ")
    else:
        try:
            gradient_checks(rec, ref, spec, est, kept["gradient"], core_at, amici_at)
        except HarnessDefect:
            raise
        except CoreBroke as e:
            rec["checks"]["core"] = failed_check(str(e))
        except CoreFailed as e:
            rec["checks"]["gradient"] = failed_check(str(e))
        except Exception as e:  # the reference cannot give it: not tested, never a difference
            rec["gradient_untested"] = why(e)
    return rec, kept


NAMES = dict(simulations="simulated observables", nll="negative log-likelihood", gradient="gradient",
             v1_v2_nll="v1/v2 negative log-likelihood", v1_v2_gradient="v1/v2 gradient",
             rows="measurement rows", core="core", v1_v2="v1/v2 agreement")


def decide(rec):
    """A version's outcome, once, from its own checks. A failed check: `differs`. `verified` only with every
    required check present and passed; otherwise `not tested`, with the reason that stopped it."""
    required = {"simulations", "nll", "gradient"}
    blocker = rec.pop("blocker")
    untested = rec.pop("gradient_untested", None)
    worst = lambda kc: math.inf if kc[1]["worst_fraction"] is None else kc[1]["worst_fraction"]
    failed = [(k, c) for k, c in rec["checks"].items() if not c["passed"]]
    if failed:
        parts = []
        for k, c in sorted(failed, key=worst, reverse=True):
            text = f"{NAMES[k]}: {c.get('note') or format(c['worst_fraction'], '.3g') + ' of the bound'}"
            parts.append(text)
        parts += [f"gradient not tested: {untested}"] if untested else []
        rec["outcome"], rec["reason"] = "differs", "; ".join(parts + ([blocker] if blocker else []))
    elif required <= set(rec["checks"]):
        k, c = max(rec["checks"].items(), key=worst)
        rec["outcome"], rec["reason"] = "verified", f"worst {NAMES[k]}: {c['worst_fraction']:.3g} of the bound"
    else:
        rec["outcome"], rec["reason"] = "not tested", blocker or f"gradient not tested: {untested}"


def conclude(records, pair):
    """A problem's outcomes, from its versions' records and its v1/v2 record (None: only one version): a failed
    agreement makes every version `differs`; one that was not run blocks nothing."""
    for rec in records:
        if pair is not None and pair["status"] == "failed":
            rec["checks"]["v1_v2"] = failed_check(pair["reason"])
        decide(rec)


def dlinear(theta, scale):
    """d(linear value) / d(value on the scale)."""
    return 1.0 if scale == "lin" else math.exp(theta) if scale == "log" else 10.0**theta * math.log(10.0)


def parameter_map(p1, p2):
    """(v1 id, v2 id, whether v2's parameter is v1's scaled value itself) per estimated parameter, or None when the
    two sets do not match. A v2 id may be the v1 id, or `log10_<id>` / `log_<id>` of a v1 parameter on that
    scale (the collection's reparametrisation)."""
    est1 = [i for i, q in p1.items() if q["estimate"]]
    est2 = [i for i, q in p2.items() if q["estimate"]]
    out = []
    for i2 in est2:
        if i2 in p1:
            out.append((i2, i2, False))
            continue
        m = re.fullmatch(r"(log10|log)_(.+)", i2)
        if not (m and m.group(2) in p1 and p1[m.group(2)]["scale"] == m.group(1) and p2[i2]["scale"] == "lin"):
            return None
        out.append((m.group(2), i2, True))
    return out if sorted(i for i, _, _ in out) == sorted(est1) else None


def agreement(pid, v1, v2):
    """The v1/v2 check of a problem with both, its own record. `v1`, `v2`: what `one` kept of the core, or None.
    The negative log-likelihood at the nominal parameters; the gradient at the seeded point of the v1 parameter
    table, the same point given to both, on v1's scales; the nominal gradients for information."""

    def not_run(reason, checks=None):
        return dict(id=pid, status="not run", reason=reason, checks=checks or {})

    missing = [k for k, v in (("v1", v1), ("v2", v2)) if v is None]
    if missing:
        return not_run("neither version ran" if len(missing) == 2 else f"the other version did not run ({missing[0]})")
    if math.isfinite(v1["nll"]) and math.isfinite(v2["nll"]):
        nll = check_of(abs(v2["nll"] - v1["nll"]) / (NLL_REL * max(abs(v1["nll"]), 1e-300)))
    else:
        nll = failed_check("core returned NaN")
    checks = dict(v1_v2_nll=nll)
    record = {}
    p1, p2 = v1.get("params"), v2.get("params")
    pairs = None if p1 is None or p2 is None else parameter_map(p1, p2)
    if p1 is None or p2 is None:
        stopped = "the harness could not read a version's parameters"
    elif pairs is None:
        stopped = None
        checks["v1_v2_gradient"] = failed_check("estimated parameters do not match")
    else:
        stopped = None
        order = [i for i, q in p1.items() if q["estimate"]]
        to2 = {i1: (i2, itself) for i1, i2, itself in pairs}

        def mapped(theta1, g2):
            """v2's gradient on v1's scales."""
            out = []
            for i1 in order:
                i2, itself = to2[i1]
                t, s1 = theta1[i1], p1[i1]["scale"]
                if itself:
                    out.append(g2[i2])
                else:
                    s2 = p2[i2]["scale"]
                    out.append(g2[i2] * dlinear(t, s1) / dlinear(to_scale(unscale(t, s1), s2), s2))
            return np.array(out, dtype=float)

        nominal = {i: to_scale(p1[i]["nominal"], p1[i]["scale"]) for i in order}
        record["gradient_nominal"] = dict(
            note="information only",
            v2_vs_v1=distance(mapped(nominal, v2["gradient"]), np.array([v1["gradient"][i] for i in order])))
        theta1 = seeded_point(v1["spec"], order)
        theta2 = {}
        for i1 in order:
            i2, itself = to2[i1]
            theta2[i2] = theta1[i1] if itself else to_scale(unscale(theta1[i1], p1[i1]["scale"]), p2[i2]["scale"])
        try:
            g1 = v1["at"](theta1)[1]
            g1 = np.array([g1[i] for i in order], dtype=float)
            g2 = mapped(theta1, v2["at"](theta2)[1])
        except CoreFailed as e:
            checks["v1_v2_gradient"] = failed_check(str(e))
        else:
            if np.all(np.isfinite(g1)) and np.all(np.isfinite(g2)):
                checks["v1_v2_gradient"] = check_of(distance(g2, g1))
            else:
                checks["v1_v2_gradient"] = failed_check("core returned NaN")
    failed = [k for k, c in checks.items() if not c["passed"]]
    if stopped and not failed:
        return not_run(stopped, checks)
    reason = "; ".join(
        f"{NAMES[k]}: {c.get('note') or format(c['worst_fraction'], '.3g') + ' of the bound'}"
        for k, c in checks.items() if k in failed or not failed)
    return dict(id=pid, status="failed" if failed else "passed", reason=reason, checks=checks, **record)


# ------------------------------------------------------------------------------------------------------ the outputs


def seconds(v):
    return "-" if v is None else f"{v:.3g} s"


NOTES = {
    "Chen_MSB2009": "`Chen_MSB2009`: an open upstream issue reports errors in its measurement table "
                    "(https://github.com/PEtab-dev/petab-benchmark-problems/issues/175). That is separate from any "
                    "simulation difference.",
    "Perelson_Science1996": "`Perelson_Science1996`: open upstream items report digitised instead of raw data and "
                            "a model fix (PEtab-dev/petab-benchmark-problems#322, PR #323). The core and the "
                            "reference read the same pinned tables, so this does not decide its outcome.",
    "Crauste_CellSystems2017": "`Crauste_CellSystems2017`: an open upstream issue reports an unbounded species "
                               "(a missing death reaction; PEtab-dev/petab-benchmark-problems#183).",
    "Elowitz_Nature2000": "`Elowitz_Nature2000`: an open upstream issue reports a huge upper bound on an estimated "
                          "Hill coefficient (PEtab-dev/petab-benchmark-problems#342); the checks are at the nominal "
                          "and the seeded point, not at the bounds.",
    "Borghans_BiophysChem1997": "`Borghans_BiophysChem1997`: as `Elowitz_Nature2000` "
                                "(PEtab-dev/petab-benchmark-problems#342).",
    "Zheng_PNAS2012": "`Zheng_PNAS2012`: an open upstream issue reports measurements that equal the simulation "
                      "(PEtab-dev/petab-benchmark-problems#181); the committed simulation tables are never read.",
}


def assert_no_leak(text):
    assert not any(x in text for x in ("/home", "/tmp", "ln_")), "a path or a parameter name in an output"


def document(result):
    recs = result["problems"]
    by_id = {}
    for r in recs:
        by_id.setdefault(r["id"], {})[r["version"]] = r
    c = result["counts"]
    agreed = {a["id"]: a["status"] + (f" ({a['reason']})" if a["status"] != "passed" else "")
              for a in result["v1_v2"]}
    lines = [
        "# PEtab benchmark collection (ACCEPTANCE.md R-PB)",
        "",
        *([] if result.get("complete", True) else ["**Partial: the run has not finished.**", ""]),
        f"- Collection: `PEtab-dev/petab-benchmark-problems` at `{result['collection_commit']}`.",
        f"- Reference: libroadrunner {result['reference']['libroadrunner']} at rtol = atol = 1e-12, petab "
        f"{result['reference']['petab']} formulas and likelihood.",
        f"- Reference gradient: AMICI {', '.join(result['reference']['amici']) or '(not reached)'} forward sensitivities at rtol = atol = 1e-12 (and 1e-10), at the nominal "
        f"parameters shifted by uniform draws in [-0.3, 0.3] on each scale, seed {result['reference']['gradient_seed']}.",
        "- Simulation reference routed to AMICI (ACCEPTANCE.md R-PB, owner decision 2026-12-28) for a case that "
        "meets a confirmed libroadrunner 2.12 defect's stated condition, decided on the model: "
        + "; ".join(f"{x['id']} ({x['condition']}; {x['confirmed']}"
                    + (f"; AMICI's open {x['amici']} in the same area: not tested" if x["amici"] else "") + ")"
                    for x in RR_DEFECTS) + ". Routed cases: "
        + (", ".join(f"{r['id']} {r['version']} ({', '.join(r['simulation_reference']['defects'])})"
                     for r in recs if r.get("simulation_reference", {}).get("defects")) or "none") + ".",
        f"- Core: commit `{result['core_commit']}`, rtol = atol = 1e-10, at the nominal parameters.",
        "- Rules and outcomes: ACCEPTANCE.md, R-PB. Result file: `gates/results/petab_benchmarks.json`.",
        "- Harness review (R-PB): the first run was made before it and is not cited; these results are a rerun "
        "with the review's findings fixed.",
        "- Commands:",
        "",
        "      cargo build --release -p pkt-cli --bin pktcore-fit",
        "      PKT_PETAB_BENCHMARKS=<collection checkout> <ref-env>/bin/python -I gates/petab_benchmarks.py \\",
        "          --core <target>/release/pktcore-fit --amici-python <AMICI env>/bin/python",
        "",
        f"Count (problem and version): **{c['verified']} verified, {c['differs']} differs, "
        f"{c['not tested']} not tested** of {len(recs)}.",
        "",
        "Core time: one objective-and-gradient evaluation. Reference time: its simulations of all conditions once.",
        "",
        "| ID | v1 outcome | v2 outcome | v1/v2 agreement | reason / worst check | core time | reference time |",
        "|---|---|---|---|---|---|---|",
    ]
    for pid, v in by_id.items():
        def join(f):
            got = [(k, f(r)) for k, r in sorted(v.items())]
            if len({t for _, t in got}) == 1:
                return got[0][1]
            return "; ".join(f"{k}: {t}" for k, t in got)

        lines.append("| " + " | ".join([
            pid, v["v1"]["outcome"], v["v2"]["outcome"] if "v2" in v else "-", agreed.get(pid, "-"),
            join(lambda r: r["reason"].replace("|", "\\|").replace("<", "&lt;")),
            join(lambda r: seconds(r["core_seconds"])), join(lambda r: seconds(r["reference_seconds"]))]) + " |")
    notes = [NOTES[pid] for pid in by_id if pid in NOTES]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    return "\n".join(lines) + "\n"


def head_of(repo):
    head = (repo / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = head[5:]
        f = repo / ".git" / ref
        if f.exists():
            return f.read_text().strip()
        for line in (repo / ".git" / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    return head


def self_check():
    """Invented cases for the outcome rules, the row comparison, the core's failures and the steady state."""
    ok = dict(passed=True, worst_fraction=0.5)

    def run(checks, blocker=None):
        rec = dict(checks=checks, blocker=blocker)
        decide(rec)
        return rec["outcome"], rec["reason"]

    three = dict(simulations=ok, nll=ok, gradient=ok)
    assert run(dict(three))[0] == "verified"
    assert run({}, "core import refuses: x") == ("not tested", "core import refuses: x")
    assert run(dict(simulations=ok), "reference cannot run it: y") == ("not tested", "reference cannot run it: y")
    assert run(dict(simulations=ok, nll=ok, gradient=failed_check("reference gradient failed")))[0] == "differs"
    # v1/v2 on an invented core: v1 has a on log10 and b linear, v2 has `log10_a` (a's scaled value) and b
    def table(**scales):
        return {i: dict(scale=c, nominal=1.0, lower=1e-3, upper=10.0, estimate=True, prior=None)
                for i, c in scales.items()}

    def kept(params, gradient, nll=1.0, priors=False):
        spec = Spec()
        spec.params = params
        return dict(nll=nll, gradient=gradient(dict.fromkeys(params, 0.0)), at=lambda t: (nll, gradient(t)),
                    params=params, spec=spec, priors=priors)

    one_side = agreement("p", kept(table(k="lin"), lambda t: dict(k=1.0)), None)
    assert (one_side["status"], one_side["reason"]) == ("not run", "the other version did not run (v2)")
    assert agreement("p", None, None)["reason"] == "neither version ran"
    v1 = kept(table(a="log10", b="lin"), lambda t: dict(a=t["a"] + 2.0, b=t["b"]))
    names = table(log10_a="lin", b="lin")
    same = kept(names, lambda t: dict(log10_a=t.get("log10_a", 0.0) + 2.0, b=t.get("b", 0.0)))
    got = agreement("p", v1, same)
    assert got["status"] == "passed" and got["gradient_nominal"]["note"] == "information only", got
    assert agreement("p", v1, kept(names, lambda t: dict(log10_a=0.0, b=0.0)))["status"] == "failed"
    assert agreement("p", v1, {**same, "nll": 2.0})["status"] == "failed"
    assert agreement("p", v1, kept(table(c="lin"), lambda t: dict(c=0.0)))["status"] == "failed"
    # the same id, v2 linear where v1 is log10: the chain rule d a / d log10 a
    lin = kept(table(a="lin", b="lin"),
               lambda t: dict(a=(math.log10(t["a"]) + 2.0) / (t["a"] * math.log(10.0)) if t["a"] else 1.0, b=t["b"]))
    assert agreement("p", v1, lin)["status"] == "passed"

    # a gradient that cannot be compared: the other checks still decide
    two = dict(simulations=ok, nll=ok)
    rec = dict(checks=dict(two), blocker=None, gradient_untested="reference inconsistent: q")
    decide(rec)
    assert (rec["outcome"], rec["reason"]) == ("not tested", "gradient not tested: reference inconsistent: q")
    rec = dict(checks=dict(two, nll=check_of(2.0)), blocker=None, gradient_untested="reference inconsistent: q")
    decide(rec)
    assert rec["outcome"] == "differs" and "gradient not tested" in rec["reason"]
    # a failed v1/v2 agreement is both versions' difference; one not run blocks nothing
    for status, outcome in (("failed", "differs"), ("not run", "verified"), ("passed", "verified")):
        recs = [dict(checks=dict(three), blocker=None) for _ in range(2)]
        conclude(recs, dict(status=status, reason="r"))
        assert [r["outcome"] for r in recs] == [outcome] * 2, (status, recs)
    for leak in ("/home/x", "/tmp/x", "ln_k"):
        try:
            assert_no_leak(leak)
        except AssertionError:
            continue
        raise RuntimeError("a leak passes: " + leak)

    # the gradient checks on an invented nll = sum((theta - 1)^2) / 2 with a fake AMICI: equal, a tolerance pair that
    # disagrees, and a finite difference that disagrees with it
    spec = Spec()
    spec.params = {i: dict(scale="lin", nominal=0.9, lower=0.0, upper=1.0, estimate=True, prior=None) for i in "ab"}
    point = seeded_point(spec, ["a", "b"])
    assert point == seeded_point(spec, ["a", "b"]) and all(0.6 <= v <= 1.0 for v in point.values())

    class Fake:
        shift = 0.0  # what libroadrunner's likelihood differs by from AMICI's

        def prior_gradient(self, theta, ids):
            return np.zeros(len(ids))

        def prior_terms(self, theta):
            return []

        def nll(self, theta):
            return sum((v - 1.0) ** 2 for v in theta.values()) / 2 + self.shift

        def gradient(self, theta, ids):
            return np.array([theta[i] - 1.0 for i in ids]), dict(converged=True, halvings=1, smallest_change=0.0)

    class Shifted(Fake):
        shift = 1e-3

    def fake_amici(scale=1.0, loose=1.0, none=False):
        def at(points):
            return {n: {t: (-Fake().nll(th), {i: None if none else
                                              -(v - 1.0) * scale * (loose if t == AMICI_TOLERANCES[1] else 1.0)
                                              for i, v in th.items()}) for t in AMICI_TOLERANCES}
                    for n, th in points.items()}

        return at

    def core_at(theta):
        return Fake().nll(theta), {i: v - 1.0 for i, v in theta.items()}, 0

    def checked(ref, amici, core=core_at):
        rec = dict(checks={})
        gradient_checks(rec, ref, spec, ["a", "b"], {"a": -0.1, "b": -0.1}, core, amici)
        return rec

    assert checked(Fake(), fake_amici())["checks"]["gradient"]["passed"]
    # AMICI against itself, or with no sensitivity: the reference cannot run it
    for amici in (fake_amici(loose=1.001), fake_amici(none=True)):
        try:
            checked(Fake(), amici)
        except RefError:
            continue
        raise RuntimeError("an unusable reference gradient is compared with")
    # a finite difference, or a likelihood, that disagrees with AMICI: no gradient verdict
    for ref, amici in ((Fake(), fake_amici(scale=1.001)), (Shifted(), fake_amici())):
        rec = checked(ref, amici)
        assert "gradient" not in rec["checks"] and rec["gradient_untested"].startswith("reference inconsistent"), rec
    # a core gradient that differs, with scale rows held: the difference names them
    off = lambda t: (Fake().nll(t), {i: 2 * (v - 1.0) for i, v in t.items()}, 3)
    entry = checked(Fake(), fake_amici(), off)["checks"]["gradient"]
    assert not entry["passed"] and "3 scale rows held" in entry["note"], entry
    assert checked(Fake(), fake_amici(), lambda t: (0.0, {}, 0))["checks"]["gradient"]["note"] == "core returned NaN"
    # AMICI's subprocess: the seeded point's values are read although the nominal one failed
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        stub = tmp / "stub"
        for body, seeded_only in (('echo boom >&2; exit 1', False),
                                  ('echo \'{"version":"stub","points":{"seeded":{"1e-12":{"llh":0,"sllh":{}}}}}\' '
                                   '> "$(dirname "$3")/amici_result.json"; exit 1', True)):
            stub.write_text("#!/bin/sh\n" + body + "\n")
            stub.chmod(0o755)
            try:
                got = amici_gradients(stub, tmp, tmp, tmp, {})
            except RefError:
                assert not seeded_only
            else:
                assert seeded_only and list(got) == ["seeded"], got
        AMICI_VERSIONS.discard("stub")
        # the core's unreadable output and timeouts are its own
        for bad in ("", '{"nll": 1}', "{x"):
            try:
                eval_lines(bad)
            except CoreBroke as e:
                assert str(e).startswith("core crashed/timed out")
                continue
            raise RuntimeError("unreadable eval output passes")
        stub.write_text('#!/bin/sh\nif [ "$1" = import ]; then echo nonsense > "$3"; fi\n')
        rec, kept_ = one("p", "v1", tmp, tmp / "w", stub, 1.0, None)
        assert kept_ is None and rec["checks"]["core"]["note"].startswith("core crashed/timed out"), rec
        global LIMIT_SECONDS
        limit, LIMIT_SECONDS = LIMIT_SECONDS, 0.2
        stub.write_text("#!/bin/sh\nexec sleep 2\n")
        rec, _ = one("p", "v1", tmp, tmp / "w", stub, 1.0, None)
        LIMIT_SECONDS = limit
        assert "did not finish" in rec["checks"]["core"]["note"], rec
        # v2 rows: the pre-equilibration's changes persist, a species apart; later empty periods are none
        files = dict(model_files={"m": {"location": "m.xml"}}, parameter_files=["p.tsv"], condition_files=["c.tsv"],
                     experiment_files=["e.tsv"], observable_files=["o.tsv"], measurement_files=["y.tsv"])
        (tmp / "problem.yaml").write_text(json.dumps(files))
        (tmp / "m.xml").write_text('<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">'
                                   '<model><listOfSpecies><species id="A"/></listOfSpecies></model></sbml>')
        for name, rows in dict(
                p=["parameterId nominalValue lowerBound upperBound estimate priorDistribution priorParameters",
                   "k 1 0 2 true uniform -"],
                c=["conditionId targetId targetValue", "pre u 1", "pre A 5", "sim v 2"],
                e=["experimentId time conditionId", "x -inf pre", "x 0 sim", "x 4 -"],
                o=["observableId observableFormula noiseFormula", "o A 1"],
                y=["observableId experimentId time measurement", "o x 1 1"]).items():
            (tmp / f"{name}.tsv").write_text(
                "".join("\t".join("" if f == "-" else f for f in r.split(" ")) + "\n" for r in rows))
        v2 = load_v2(tmp)
        assert v2.experiments["x"] == ({"u": 1.0, "A": 5.0}, {"u": 1.0, "A": 5.0, "v": 2.0}), v2.experiments
        assert v2.own["x"] == {"v": 2.0}, v2.own
    conditions = {"first": {"u": 1.0, "A": 5.0, "v": 2.0, "observableParameter1_o": 3.0},
                  "preequilibration:first": {"u": 1.0, "A": 5.0}}
    c = dict(observable="o__2", time=1.0, condition="first", preequilibration="preequilibration:first")
    assert rows_mismatch([c], v2, conditions) is None
    assert rows_mismatch([{**c, "condition": "preequilibration:first"}], v2, conditions) == "condition"
    assert rows_mismatch([{**c, "preequilibration": None}], v2, conditions) == "condition"
    assert rows_mismatch([{**c, "observable": "q"}], v2, conditions) == "observable"

    d, ids = Path("/nowhere"), set()
    for code, err, want in ((2, "pktcore-fit: unsupported by x", None), (101, "thread 'main' panicked at a:1:\nboom",
                            "core crashed on import"), (-11, "", "core crashed on import")):
        rec = dict(checks={}, blocker=None)
        import_failure(rec, code, err, d, ids)
        assert (want is None and rec["blocker"] and not rec["checks"]) or rec["checks"]["core"]["note"].startswith(want)
    for err, want in (("thread 'main' panicked at a:1:\nevaluate: SolveFailed { }", "core fails to simulate"),
                      ("thread 'main' panicked at a:1:\nindex out of bounds", "core crashed")):
        rec = dict(checks={}, blocker=None)
        eval_failure(rec, err, d, ids)
        assert rec["checks"]["core"]["note"].startswith(want)

    spec = Spec()
    spec.experiments = {(None, "a"): (None, {"u": 1.0}), ("p", "a"): ({}, {"u": 1.0})}
    spec.rows = [dict(observable="o", time=1.0, condition="a", preequilibration="p")]
    core_row = dict(observable="o", time=1.0, condition="a", preequilibration="p")
    assert rows_mismatch([core_row], spec, {}) is None
    assert rows_mismatch([], spec, {}) == "count"
    for key, v in (("observable", "q"), ("time", 2.0), ("condition", "b"), ("preequilibration", None)):
        assert rows_mismatch([{**core_row, key: v}], spec, {}) == ("condition" if key == "preequilibration" else key)


    # A <-> B (k1 = 1000, k2 = 0.001 k1: stiff, A + B conserved), C' = 3 - C / 2 by a rate rule, from t = 0
    def species(i, v):
        return (f'<species id="{i}" compartment="c" initialConcentration="{v}" hasOnlySubstanceUnits="false" '
                f'boundaryCondition="false" constant="false"/>')

    def reaction(i, a, b, k):
        return (f'<reaction id="{i}" reversible="false" fast="false"><listOfReactants><speciesReference species="{a}" '
                f'stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference '
                f'species="{b}" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math '
                f'xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>{k}</cn><ci>{a}</ci></apply></math>'
                f'</kineticLaw></reaction>')

    sbml = ('<?xml version="1.0"?><sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">'
            '<model><listOfCompartments><compartment id="c" size="2" constant="true"/></listOfCompartments>'
            f'<listOfSpecies>{species("A", 1)}{species("B", 0)}</listOfSpecies>'
            '<listOfParameters><parameter id="C" value="1" constant="false"/></listOfParameters>'
            '<listOfRules><rateRule variable="C"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/>'
            '<cn>3</cn><apply><divide/><ci>C</ci><cn>2</cn></apply></apply></math></rateRule></listOfRules>'
            f'<listOfReactions>{reaction("f", "A", "B", 1000)}{reaction("r", "B", "A", 1)}</listOfReactions>'
            '</model></sbml>')
    ref = Reference.__new__(Reference)
    ref.steady_residual = None
    rr = roadrunner.RoadRunner(sbml)
    integ = rr.getIntegrator()
    integ.setValue("relative_tolerance", REF_TOL)
    integ.setValue("absolute_tolerance", REF_TOL)
    integ.setValue("maximum_num_steps", 10**7)
    ref.steady(rr)
    got = [rr.getValue("[A]"), rr.getValue("[B]"), rr.getValue("C")]
    assert np.allclose(got, [1 / 1001, 1000 / 1001, 6.0], rtol=1e-11, atol=1e-12), got
    assert ref.steady_residual <= STEADY_TOL
    # pre-equilibration at u = 1 (A' = u - 2 A: A = 1/2), then u = 4: A(t) = 2 - 3/2 exp(-2 t), and t = inf
    spec = Spec()
    spec.experiments = {("p", "s"): ({"u": 1.0, "C": 7.0}, {"u": 4.0, "C": math.nan})}
    ref = Reference.__new__(Reference)
    ref.spec, ref.doc = spec, libsbml.readSBMLFromString(
        '<?xml version="1.0"?><sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">'
        '<model><listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>'
        f'<listOfSpecies>{species("A", 0)}{species("C", 0)}</listOfSpecies>'
        '<listOfParameters><parameter id="u" value="0" constant="true"/></listOfParameters>'
        '<listOfRules><rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/>'
        '<ci>u</ci><apply><times/><cn>2</cn><ci>A</ci></apply></apply></math></rateRule>'
        '<rateRule variable="C"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0</cn></math></rateRule>'
        '</listOfRules>'
        '</model></sbml>')
    ref.species = {i: ref.doc.getModel().getSpecies(i) for i in "AC"}
    ref.parameters, ref.compartments = {"u"}, {"c"}
    ref.need, ref.sim_seconds, ref.steady_residual = ["A", "C"], 0.0, None
    both = ref.experiment(("p", "s"), {}, [0.0, 1.0, math.inf])
    assert np.allclose(both["C"], 7.0), both
    got = both["A"]
    assert np.allclose(got, [0.5, 2 - 1.5 * math.exp(-2.0), 2.0], rtol=1e-9, atol=1e-12), got
    # PEtab v2: a state the pre-equilibration set is not set again (A, C), a constant stays set (w)
    ref.doc.getModel().createParameter().setId("w")
    w = ref.doc.getModel().getParameter("w")
    w.setValue(0.0)
    w.setConstant(True)
    ref.parameters, ref.need = {"u", "w"}, ["A", "C", "w"]
    ref.spec.v2 = True
    ref.spec.experiments = {"x": ({"u": 1.0, "A": 5.0, "C": 7.0, "w": 3.0}, {"u": 4.0, "A": 5.0, "C": 7.0, "w": 3.0})}
    ref.spec.own = {"x": {"u": 4.0}}
    # ... and an initial assignment (z = u) is not evaluated again when the second period changes u
    ref.doc.getModel().createParameter().setId("z")
    ref.doc.getModel().getParameter("z").setConstant(True)
    ia = ref.doc.getModel().createInitialAssignment()
    ia.setSymbol("z")
    ia.setMath(libsbml.parseL3Formula("u"))
    ref.parameters, ref.need = ref.parameters | {"z"}, [*ref.need, "z"]
    got = ref.experiment("x", {}, [0.0, math.inf])
    assert np.allclose(got["z"], 1.0), got
    assert np.allclose(got["A"], [0.5, 2.0]) and np.allclose(got["C"], 7.0) and np.allclose(got["w"], 3.0), got
    ref.spec = Spec()
    ref.spec.params = {i: dict(scale="lin", nominal=1.0, lower=0.0, upper=4.0, estimate=e,
                               prior=Prior("uniform", (0.0, 4.0), bounds=(0.0, 4.0)))
                       for i, e in (("e", True), ("f", False))}
    assert list(ref.prior_terms({"e": 1.0})) == [math.log(4.0)]
    # priors: the library's value; the exact slope against a central difference of it, inside the bounds
    for kind, pars, scale_, lo, hi in (("normal", (1.3, 0.8), "log10", 0.05, 6.0),
                                       ("parameterScaleNormal", (0.1, 0.4), "log10", 0.05, 6.0),
                                       ("parameterScaleNormal", (0.1, 0.4), "log", 0.05, 6.0),
                                       ("laplace", (1.25, 0.8), "lin", 0.05, 6.0),
                                       ("logNormal", (0.2, 0.9), "log", 0.01, 50.0),
                                       ("parameterScaleUniform", (-1.0, 0.5), "log10", 0.05, 6.0),
                                       ("uniform", (0.5, 3.7), "log", 0.05, 6.0)):
        prior = Prior(kind, pars, bounds=(lo, hi), transformation=scale_)
        for x in (0.2, 0.7, 2.5):
            t, h = to_scale(x, scale_), 1e-5
            cd = (prior_value(prior, t + h, scale_) - prior_value(prior, t - h, scale_)) / (2 * h)
            if not math.isfinite(cd):  # outside a uniform prior's interval
                continue
            assert math.isclose(prior_slope(prior, t, scale_), cd, rel_tol=1e-6, abs_tol=1e-8), (kind, scale_, x)
    lib = ParameterV2.model_validate(dict(parameterId="q", lowerBound="-2", upperBound="3", nominalValue="0",
                                          estimate="true", priorDistribution="normal", priorParameters="0.5;2"))
    v2p = lib.prior_dist
    assert math.isclose(prior_value(v2p, 1.0, "lin"), -math.log(v2p.pdf(1.0))) and \
        math.isclose(prior_slope(v2p, 1.0, "lin"), (1.0 - 0.5) / 4.0)
    # petab-benchmark-problems#17: the library's log-normal likelihood holds the 1/y term (y ln 10 on log10)
    y_, h_, s_ = 2.0, 1.5, 0.3
    for scale_, b in (("log10", 10.0), ("log", math.e)):
        want = (-0.5 * math.log(2 * math.pi * s_**2) - 0.5 * ((math.log(y_, b) - math.log(h_, b)) / s_) ** 2
                - math.log(y_ * math.log(b)))
        assert math.isclose(llh_v1(y_, h_, scale_, "normal", s_), want, rel_tol=1e-14), scale_
    assert math.isclose(llh_v2(y_, h_, "lin", "log-normal", s_), llh_v1(y_, h_, "log", "normal", s_), rel_tol=1e-14)

    # the routing: each defect's condition on invented models, decided on the model alone
    def model(body):
        return libsbml.readSBMLFromString(
            '<?xml version="1.0"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" '
            f'version="2"><model>{body}</model></sbml>')

    mml = 'xmlns="http://www.w3.org/1998/Math/MathML"'
    time_ = '<csymbol definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>'
    event = (f'<listOfEvents><event useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">'
             f'<math {mml}><apply><{{}}/>{time_}<cn>1</cn></apply></math></trigger></event></listOfEvents>')
    params = '<listOfParameters><parameter id="x" value="1" constant="false"/><parameter id="w" constant="false"/>' \
             '</listOfParameters>'
    jump = (f'<listOfFunctionDefinitions><functionDefinition id="f"><math {mml}><lambda><bvar><ci>a</ci></bvar>'
            f'<apply><floor/><ci>a</ci></apply></lambda></math></functionDefinition></listOfFunctionDefinitions>'
            + params +
            f'<listOfRules><assignmentRule variable="w"><math {mml}><apply><ci>f</ci><ci>x</ci></apply></math>'
            f'</assignmentRule><rateRule variable="x"><math {mml}><apply><minus/><ci>w</ci></apply></math>'
            '</rateRule></listOfRules>')
    ids = lambda doc: [x["id"] for x in rr_defects(doc)]
    assert ids(model(params + event.format("eq"))) == ["sys-bio/roadrunner#1498"]
    assert ids(model(params + event.format("geq"))) == []
    assert ids(model(jump)) == ["sys-bio/roadrunner#1499"]
    assert ids(model(jump.replace("<floor/>", "<abs/>"))) == []
    assert ids(model(jump.replace('variable="x"><math', 'variable="x"><math').replace("<ci>w</ci>", "<cn>1</cn>"))) \
        == [], "an assignment rule no rate uses"
    # a routed case's gradient: the library's likelihood on AMICI's rows, AMICI's central difference as the guard
    spec = Spec()
    spec.params = {i: dict(scale="lin", nominal=0.9, lower=0.0, upper=1.0, estimate=True, prior=None) for i in "ab"}

    class Lib(Fake):
        def nll_of(self, theta, sim, sigma):
            return Fake().nll(theta)

    pts = dict(nominal=dict(a=0.9, b=0.9), seeded=seeded_point(spec, ["a", "b"]))
    rows = {n: {AMICI_TOLERANCES[0]: (np.zeros(1), np.ones(1))} for n in pts}
    for fd_scale, untested in ((1.0, False), (1.01, True)):
        fd = dict(gradient={i: (v - 1.0) * fd_scale for i, v in pts["seeded"].items()}, converged=True, halvings=2,
                  smallest_change=0.0)
        routed = AmiciSimulation(Lib(), rows, fd, ["a", "b"])
        routed.points = pts
        rec = dict(checks={})
        gradient_checks(rec, routed, spec, ["a", "b"], {"a": -0.1, "b": -0.1}, core_at, fake_amici())
        assert ("gradient_untested" in rec) == untested and (untested or rec["checks"]["gradient"]["passed"]), rec
    print("self-check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated problem ids")
    ap.add_argument("--self-check", action="store_true", help="invented cases only; no collection needed")
    ap.add_argument("--core", type=Path, default=ROOT / "target" / "release" / "pktcore-fit")
    ap.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "petab_benchmarks.json")
    ap.add_argument("--doc", type=Path, default=ROOT / "docs" / "PETAB_BENCHMARKS.md")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "petab_benchmarks")
    ap.add_argument("--limit", type=float, default=LIMIT_SECONDS, help="seconds of reference per problem")
    ap.add_argument("--amici-python", type=Path, default=os.environ.get("PKT_AMICI_PYTHON"),
                    help="the Python of AMICI's environment (the reference gradient)")
    ap.add_argument("--amici-models", type=Path, help="where AMICI compiles its models (default: under --work)")
    a = ap.parse_args()
    if a.self_check:
        self_check()
        return
    if not a.amici_python or not Path(a.amici_python).exists():
        sys.exit("give --amici-python (or PKT_AMICI_PYTHON): the reference gradient is AMICI's")
    amici = (a.amici_python, (a.amici_models or a.work / "amici_models").resolve())
    base = os.environ.get("PKT_PETAB_BENCHMARKS")
    if not base:
        sys.exit("set PKT_PETAB_BENCHMARKS to the collection's checkout")
    base = Path(base).resolve()
    roadrunner.Logger.setLevel(roadrunner.Logger.LOG_CRITICAL)
    core_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True, check=True).stdout.strip()
    dirs = sorted(p for p in (base / "problems").iterdir() if p.is_dir())
    if a.only:
        dirs = [p for p in dirs if p.name in a.only.split(",")]
    records, pairs = [], []

    def finite(v):
        if isinstance(v, dict):
            return {k: finite(x) for k, x in v.items()}
        if isinstance(v, list):
            return [finite(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            return str(v)
        return v

    def write(complete):
        counts = {k: sum(r["outcome"] == k for r in records) for k in ("verified", "differs", "not tested")}
        result = dict(
            gate="R-PB", complete=complete, collection_commit=head_of(base)[:12], core_commit=core_commit,
            reference=dict(libroadrunner=roadrunner.__version__, petab=__import__("petab").__version__,
                           rtol=REF_TOL, atol=REF_TOL, amici=sorted(AMICI_VERSIONS),
                           amici_tolerances=list(AMICI_TOLERANCES), gradient_seed=GRADIENT_SEED,
                           gradient_shift=GRADIENT_SHIFT),
            core=dict(rtol=CORE_TOL, atol=CORE_TOL), counts=counts,
            counts_by_version={v: {k: sum(r["outcome"] == k and r["version"] == v for r in records)
                                   for k in ("verified", "differs", "not tested")} for v in ("v1", "v2")},
            rr_defects=list(RR_DEFECTS),
            routed=[dict(id=r["id"], version=r["version"], defects=r["simulation_reference"]["defects"])
                    for r in records if r.get("simulation_reference", {}).get("defects")],
            problems=records, v1_v2=pairs)
        text = json.dumps(finite(result), indent=1) + "\n"
        doc = document(result)
        for t in (text, doc):
            assert_no_leak(t)
        for path, t in ((a.out, text), (a.doc, doc)):
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            part.write_text(t)
            part.replace(path)
        return counts

    for n, p in enumerate(dirs):
        got = {}
        for version in ("v1", "v2"):
            d = p / version
            if d.is_dir():
                got[version] = one(p.name, version, d, a.work / f"{p.name}_{version}", a.core, a.limit, amici)
        pair = agreement(p.name, got["v1"][1], got["v2"][1]) if "v2" in got else None
        conclude([rec for rec, _ in got.values()], pair)
        for rec, _ in got.values():
            records.append(rec)
            print(f"{rec['id']} {rec['version']}: {rec['outcome']}: {rec['reason']}", flush=True)
        if pair is not None:
            pairs.append(pair)
            print(f"{p.name} v1/v2: {pair['status']}: {pair['reason']}", flush=True)
        counts = write(n + 1 == len(dirs))
    print(counts)


if __name__ == "__main__":
    main()
