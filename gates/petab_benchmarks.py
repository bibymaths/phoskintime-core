"""Gate R-PB (ACCEPTANCE.md): the PEtab benchmark collection, core against libroadrunner.

Run with the reference environment's Python, isolated (`-I`):

    PKT_PETAB_BENCHMARKS=<collection checkout> <ref-env>/bin/python -I gates/petab_benchmarks.py

The collection is data: it is read in place; problem files, simulations and reference values go to
`runs/petab_benchmarks/` (ignored). The result file and the document hold problem ids, outcomes, reasons,
fractions of the bounds and times only: no measurements, parameter names or values, no paths.

Core side: `pktcore-fit import`, then `pktcore-fit eval --rtol 1e-10 --atol 1e-10 --simulations .. --gradient`.
Reference side: one libroadrunner model per simulation condition (rtol = atol = 1e-12, CVODE, stiff), the SBML
edited with libsbml to carry the parameter values and the condition's overrides (their initial assignments
removed); pre-equilibration to max |dy/dt| <= 1e-10, the state carried over except where the condition sets it;
observables and noise from the formulas parsed by the petab library; the likelihood by the library's
`calculate_single_llh`, row by row (at the nominal parameters also checked against `calculate_llh` where that
function can evaluate the noise formulas). Objective priors, which the library's likelihood does not hold, are
added with scipy's densities.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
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
from petab.versions import get_major_version

ROOT = Path(__file__).resolve().parent.parent

REF_TOL = 1e-12
CORE_TOL = 1e-10
SIM_REL, SIM_ABS = 1e-6, 1e-10
NLL_REL = 1e-6
GRAD_REL, GRAD_FLOOR = 1e-5, 1e-12
FD_AGREE, FD_HALVINGS = 1e-7, 20
STEADY_RATE = 1e-10
LIMIT_SECONDS = 7200.0


class RefError(Exception):
    """The reference cannot run the problem."""


class RefTimeout(Exception):
    pass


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
        kind = text_or_none(r.get("objectivePriorType"))
        if kind:
            a, b = (float(v) for v in str(r["objectivePriorParameters"]).split(";"))
            prior = (kind, a, b)
        spec.params[pid] = dict(
            scale=text_or_none(r.get("parameterScale")) or "lin",
            nominal=float(r["nominalValue"]),
            estimate=int(r.get("estimate", 1)) == 1,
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
    y = yaml_of(d)
    if len(y["model_files"]) != 1:
        raise RefError("v2 problem with several models")
    spec.sbml = d / next(iter(y["model_files"].values()))["location"]

    def table(key):
        frames = [pd.read_csv(d / f, sep="\t", dtype=str) for f in y.get(key, [])]
        return pd.concat(frames) if frames else pd.DataFrame()

    for _, r in table("parameter_files").iterrows():
        kind = text_or_none(r.get("priorDistribution"))
        prior = None
        if kind:
            a, b = (float(v) for v in str(r["priorParameters"]).split(";"))
            prior = (kind, a, b)
        spec.params[r["parameterId"]] = dict(
            scale="lin", nominal=float(r["nominalValue"]),
            estimate=str(r["estimate"]).strip().lower() in ("true", "1", "1.0"), prior=prior)
    conds = {}
    for _, r in table("condition_files").iterrows():
        v = sympify_petab(r["targetValue"])
        if v.is_number:
            value = float(v)
        elif v.is_Symbol:
            value = v.name
        else:
            raise RefError("v2 condition with an expression as target value (not in this harness)")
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
                if list(merged) != [0.0]:
                    raise RefError("v2 experiment with periods other than one at time 0 (not in this harness)")
                main = merged[0.0]
            spec.experiments[eid] = (pre, main)
        spec.rows.append(dict(
            observable=r["observableId"], key=eid, condition=eid, preequilibration=None, time=float(r["time"]),
            y=float(r["measurement"]), obs_par=tokens(r.get("observableParameters")),
            noise_par=tokens(r.get("noiseParameters"))))
    return spec


# ---------------------------------------------------------------------------------------------------- the reference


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
        self.rate_vars = [r.getVariable() for r in m.getListOfRules() if r.isRate()]
        self.sim_seconds = 0.0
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

    def steady(self, rr):
        """Integrate until max |dy/dt| <= STEADY_RATE."""
        t, t1 = 0.0, 10.0
        while t1 <= 1e14:
            if len(rr.model.getStateVector()) == 0:
                return
            rr.simulate(times=[t, t1])
            if np.max(np.abs(rr.model.getStateVectorRate())) <= STEADY_RATE:
                return
            t, t1 = t1, t1 * 10.0
        raise RefError("no steady state: max |dy/dt| stays above 1e-10")

    def experiment(self, key, values, times):
        """The needed symbols at `times` (inf: the steady state) of experiment `key`: name -> array."""
        pre, over = self.spec.experiments[key]
        state = None
        if pre is not None:
            rr = self.model(values, pre)
            t0 = time.perf_counter()
            self.steady(rr)
            self.sim_seconds += time.perf_counter() - t0
            ids = list(rr.model.getFloatingSpeciesIds()) + [v for v in self.rate_vars if v not in self.species]
            state = {i: rr.getValue(i) for i in ids}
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
                    if i not in over:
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
        values = self.values(theta)
        for pid, p in self.spec.params.items():
            if p["prior"] is None:
                continue
            kind, a, b = p["prior"]
            v = to_scale(values[pid], p["scale"]) if kind.startswith("parameterScale") else values[pid]
            if kind in ("normal", "parameterScaleNormal"):
                total -= stats.norm.logpdf(v, a, b)
            elif kind in ("uniform", "parameterScaleUniform"):
                total += math.log(b - a)
            else:
                raise RefError("an objective prior this harness does not evaluate")
        return float(total)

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


# --------------------------------------------------------------------------------------------------------- the core


def run_core(core, args):
    t = time.perf_counter()
    r = subprocess.run([str(core), *args], capture_output=True, text=True, timeout=LIMIT_SECONDS)
    return r, time.perf_counter() - t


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


def one(pid, version, d, work, core, limit):
    """One problem and version: the record of the result file, and the core's (nll, gradient) for v1 == v2."""
    rec = dict(id=pid, version=version, outcome="not tested", reason=None, checks={}, core_seconds=None,
               reference_seconds=None)
    work.mkdir(parents=True, exist_ok=True)
    ids = identifiers(d)
    pj = work / "problem.json"
    pj.unlink(missing_ok=True)
    r, _ = run_core(core, ["import", str(d), str(pj)])
    if r.returncode != 0:
        msg = r.stderr.strip()
        msg = msg.removeprefix("pktcore-fit: ")
        rec["reason"] = "core import refuses: " + clean(msg, d, ids)
        return rec, None
    simf = work / "simulations.json"
    simf.unlink(missing_ok=True)
    r, _ = run_core(core, ["eval", str(pj), "--rtol", str(CORE_TOL), "--atol", str(CORE_TOL),
                           "--simulations", str(simf), "--gradient"])
    (work / "core_eval.txt").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        lines = r.stderr.strip().splitlines()
        at = next((i for i, x in enumerate(lines) if "panicked at" in x), None)
        msg = " ".join(lines[at + 1:at + 2] if at is not None else lines[-1:]).removeprefix("pktcore-fit: ")
        if msg.startswith("problem:") or "Unsupported" in msg:
            rec["reason"] = "core refuses the problem: " + clean(msg, d, ids)
        else:
            rec["outcome"] = "differs"
            rec["reason"] = "core fails to simulate: " + clean(msg, d, ids)
        return rec, None
    out = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
    ev, grad = out[0], out[1]
    sims = json.loads(simf.read_text())
    rec["core_seconds"] = grad["gradient_seconds"]
    core_values = (ev["nll"], dict(zip(grad["ids"], grad["gradient"])))

    try:
        spec = (load_v1 if version == "v1" else load_v2)(d)
        ref = Reference(spec, time.monotonic() + limit)
        est = [p for p, q in spec.params.items() if q["estimate"]]
        theta = {p: to_scale(spec.params[p]["nominal"], spec.params[p]["scale"]) for p in est}
        ref.sim_seconds = 0.0
        sim, sigma = ref.run(theta)
        rec["reference_seconds"] = ref.sim_seconds
        nll = ref.nll_of(theta, sim, sigma)
        table = ref.library_table_nll(sim)
        if table is not None and all(q["prior"] is None for q in spec.params.values()):
            if not abs(table - nll) <= 1e-9 * abs(nll):
                raise RefError("the harness's row sum differs from the library's calculate_llh")
            rec["library_table_llh_agrees"] = True

        # simulated observables, per observable and condition
        if len(sims) != len(spec.rows):
            raise RefError("core and reference count different measurement rows")
        groups = {}
        for i, (c, row) in enumerate(zip(sims, spec.rows)):
            if c["observable"] != row["observable"] or (c["time"] is not None and c["time"] != row["time"]):
                raise RefError("core and reference measurement rows are not in the same order")
            groups.setdefault((row["observable"], row["key"]), []).append(i)
        h = np.array([c["simulation"] if c["simulation"] is not None else math.nan for c in sims], dtype=float)
        worst = 0.0
        for idx in groups.values():
            bound = SIM_REL * np.max(np.abs(sim[idx])) + SIM_ABS
            diff = np.max(np.abs(h[idx] - sim[idx]))
            worst = max(worst, diff / bound if math.isfinite(diff) else math.inf)
        rec["checks"]["simulations"] = check_of(worst, rows=len(sims), groups=len(groups))

        core_nll = math.nan if ev["nll"] is None else ev["nll"]
        frac = abs(core_nll - nll) / (NLL_REL * max(abs(nll), 1e-300))
        rec["checks"]["nll"] = check_of(frac if math.isfinite(frac) else math.inf)

        order = grad["ids"]
        if sorted(order) != sorted(est):
            rec["checks"]["gradient"] = dict(passed=False, worst_fraction=None, note="estimated parameter sets differ")
        else:
            fd, info = ref.gradient(theta, order)
            g = np.array([math.nan if v is None else v for v in grad["gradient"]], dtype=float)
            frac = float(np.linalg.norm(g - fd) / (GRAD_REL * max(np.linalg.norm(fd), GRAD_FLOOR)))
            frac = frac if math.isfinite(frac) else math.inf
            entry = check_of(frac, fd_converged=info["converged"], fd_halvings=info["halvings"],
                             fd_smallest_change=info["smallest_change"], held_scale_rows=grad["held_scale_rows"])
            entry["passed"] = entry["passed"] and info["converged"]
            rec["checks"]["gradient"] = entry
        (work / "reference.json").write_text(json.dumps(dict(nll=nll, simulation=sim.tolist())))
    except RefTimeout:
        rec["reason"] = "reference did not finish in 2 h"
        return rec, core_values
    except Exception as e:  # the reference cannot run it: recorded
        rec["reason"] = f"reference cannot run it: {type(e).__name__}: " + clean(e, d, ids)
        return rec, core_values
    decide(rec)
    return rec, core_values


NAMES = dict(simulations="simulated observables", nll="negative log-likelihood", gradient="gradient",
             v1_v2_nll="v1/v2 negative log-likelihood", v1_v2_gradient="v1/v2 gradient")


def decide(rec):
    failed = [(k, c) for k, c in rec["checks"].items() if not c["passed"]]
    rec["outcome"] = "differs" if failed else "verified"
    worst = lambda kc: math.inf if kc[1]["worst_fraction"] is None else kc[1]["worst_fraction"]
    if failed:
        parts = []
        for k, c in sorted(failed, key=worst, reverse=True):
            text = f"{NAMES[k]}: {c.get('note') or format(c['worst_fraction'], '.3g') + ' of the bound'}"
            if k == "gradient" and c.get("fd_converged") is False:
                text += " (reference difference not converged)"
            parts.append(text)
        rec["reason"] = "; ".join(parts)
    else:
        k, c = max(rec["checks"].items(), key=worst)
        rec["reason"] = f"worst {NAMES[k]}: {c['worst_fraction']:.3g} of the bound"


def same_problem(a, b):
    """The v1/v2 checks from the core's (nll, gradient) of both; a v2 id may carry a scale prefix."""
    nll_a, ga = a
    nll_b, gb = b
    frac = abs(nll_b - nll_a) / (NLL_REL * max(abs(nll_a), 1e-300))
    out = dict(v1_v2_nll=check_of(frac))

    def key(i):
        return re.sub(r"^log(10)?_", "", i)

    ka, kb = {key(i): v for i, v in ga.items()}, {key(i): v for i, v in gb.items()}
    if set(ka) != set(kb) or len(ka) != len(ga) or len(kb) != len(gb):
        out["v1_v2_gradient"] = dict(passed=False, worst_fraction=None, note="estimated parameters do not match")
    else:
        x = np.array([ka[i] for i in sorted(ka)])
        y = np.array([kb[i] for i in sorted(ka)])
        out["v1_v2_gradient"] = check_of(float(np.linalg.norm(y - x) / (GRAD_REL * max(np.linalg.norm(x), GRAD_FLOOR))))
    return out


# ------------------------------------------------------------------------------------------------------ the outputs


def seconds(v):
    return "-" if v is None else f"{v:.3g} s"


def document(result):
    recs = result["problems"]
    by_id = {}
    for r in recs:
        by_id.setdefault(r["id"], {})[r["version"]] = r
    c = result["counts"]
    lines = [
        "# PEtab benchmark collection (ACCEPTANCE.md R-PB)",
        "",
        f"- Collection: `PEtab-dev/petab-benchmark-problems` at `{result['collection_commit']}`.",
        f"- Reference: libroadrunner {result['reference']['libroadrunner']} at rtol = atol = 1e-12, petab "
        f"{result['reference']['petab']} formulas and likelihood.",
        f"- Core: commit `{result['core_commit']}`, rtol = atol = 1e-10, at the nominal parameters.",
        "- Rules and outcomes: ACCEPTANCE.md, R-PB. Result file: `gates/results/petab_benchmarks.json`.",
        "- Harness review: R-PB asks for it before the first run; these results were made before that review.",
        "- Commands:",
        "",
        "      cargo build --release -p pkt-cli --bin pktcore-fit",
        "      PKT_PETAB_BENCHMARKS=<collection checkout> <ref-env>/bin/python -I gates/petab_benchmarks.py \\",
        "          --core <target>/release/pktcore-fit",
        "",
        f"Count (problem and version): **{c['verified']} verified, {c['differs']} differs, "
        f"{c['not tested']} not tested** of {len(recs)}.",
        "",
        "Core time: one objective-and-gradient evaluation. Reference time: its simulations of all conditions once.",
        "",
        "| ID | v1 outcome | v2 outcome | reason / worst check | core time | reference time |",
        "|---|---|---|---|---|---|",
    ]
    for pid, v in by_id.items():
        def join(f):
            got = [(k, f(r)) for k, r in sorted(v.items())]
            if len({t for _, t in got}) == 1:
                return got[0][1]
            return "; ".join(f"{k}: {t}" for k, t in got)

        lines.append("| " + " | ".join([
            pid, v["v1"]["outcome"], v["v2"]["outcome"] if "v2" in v else "-",
            join(lambda r: r["reason"].replace("|", "\\|").replace("<", "&lt;")),
            join(lambda r: seconds(r["core_seconds"])), join(lambda r: seconds(r["reference_seconds"]))]) + " |")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated problem ids")
    ap.add_argument("--core", type=Path, default=ROOT / "target" / "release" / "pktcore-fit")
    ap.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "petab_benchmarks.json")
    ap.add_argument("--doc", type=Path, default=ROOT / "docs" / "PETAB_BENCHMARKS.md")
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "petab_benchmarks")
    ap.add_argument("--limit", type=float, default=LIMIT_SECONDS, help="seconds of reference per problem")
    a = ap.parse_args()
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
    records = []
    for p in dirs:
        got = {}
        for version in ("v1", "v2"):
            d = p / version
            if not d.is_dir():
                continue
            rec, values = one(p.name, version, d, a.work / f"{p.name}_{version}", a.core, a.limit)
            got[version] = (rec, values)
            records.append(rec)
        if "v2" in got:
            v1, v2 = got["v1"], got["v2"]
            if v1[1] is not None and v2[1] is not None:
                checks = same_problem(v1[1], v2[1])
                for rec, _ in (v1, v2):
                    if rec["checks"]:
                        rec["checks"].update(checks)
                        decide(rec)
            else:
                for rec, _ in (v1, v2):
                    if rec["outcome"] == "verified":
                        rec["outcome"] = "differs"
                        rec["reason"] = "v1/v2 agreement not checked (the core did not run the other version)"
        for rec, _ in got.values():
            print(f"{rec['id']} {rec['version']}: {rec['outcome']}: {rec['reason']}", flush=True)
    counts = {k: sum(r["outcome"] == k for r in records) for k in ("verified", "differs", "not tested")}
    result = dict(
        gate="R-PB", collection_commit=head_of(base)[:12], core_commit=core_commit,
        reference=dict(libroadrunner=roadrunner.__version__, petab=__import__("petab").__version__,
                       rtol=REF_TOL, atol=REF_TOL),
        core=dict(rtol=CORE_TOL, atol=CORE_TOL), counts=counts, problems=records)

    def finite(v):
        if isinstance(v, dict):
            return {k: finite(x) for k, x in v.items()}
        if isinstance(v, list):
            return [finite(x) for x in v]
        if isinstance(v, float) and not math.isfinite(v):
            return str(v)
        return v

    text = json.dumps(finite(result), indent=1) + "\n"
    doc = document(result)
    for t in (text, doc):
        assert "/home" not in t and "ln_" not in t, "a path or a parameter name in an output"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.doc.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text)
    a.doc.write_text(doc)
    print(counts)


if __name__ == "__main__":
    main()
