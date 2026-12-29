"""Gate B1 (ACCEPTANCE.md section R, "B1 model object, first increment"): ``phoskintime_core.Model``.

Parts:

- ``e_sim`` (E): every G1 default-start job (``<g1>/<mechanism>/job.json``): ``Model.simulate`` with its defaults
  against ``pktcore-run``'s output of that job, bit for bit, every case;
- ``e_sbml`` (E): every G1 export (``<g1>/<mechanism>/draws/*/model.{xml,core.json}``): ``Model.from_sbml`` of the
  SBML with the export's state order and breakpoints against (a) the Python exporter's import of the same file with
  the same extras, byte for byte, and (b) the export itself: every field equal except ``id`` and the exporter's own
  ``source`` keys, which only the plan has;
- ``n`` (N): on the G1 conformance cases and the start θ of every G1 mechanism, against libroadrunner: ``rhs`` and
  ``values`` (assignments, reaction rates) at the reference trajectory's points and ``simulate`` with a ``y0``
  override at the G1 rule; ``state_jacobian`` against ``getFullJacobian`` per column at 1e-5 relative;
- ``batch`` (E and timing): ``Model.simulate_batch`` of each G1 default-start job against ``pktcore-run``, bit for
  bit, and both wall times as measured (``--repeats`` runs per side, one by default: the 1060-state job takes tens of minutes a run; run under ``taskset`` on one CPU).

Reads the exports in place; writes counts and worst fractions only.

Run (the built module is taken from ``python/``, after ``maturin develop --release``):
``.ref-env-074/bin/python -I gates/b1_model.py --g1 runs/g1_12_def --bin target/release/pktcore-run``
(writes ``gates/results/b1_model.json``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phoskintime_core import Model, _core  # noqa: E402

# the G1 rule (ACCEPTANCE.md, owner amendments 2026-12-24) and G2's derivative rule
TOL_REL, TOL_ABS, REF_TOL = 1e-6, 1e-10, 1e-12
JAC_REL, JAC_FLOOR = 1e-5, 1e-12
EXPORTER_SOURCE_KEYS = ("phoskintime_version", "exporter", "mechanism")


def bits(a) -> bytes:
    return np.asarray(a, dtype=np.float64).tobytes()


# ------------------------------------------------------------------------------------------------------------- E

def per_lane_job(job: dict, folder: str) -> Path:
    """A copy of a G1 job for ``pktcore-run`` with per-lane step control: the parts that compare bits need each set of
    a batch to be that set alone (ACCEPTANCE.md, B1, decision 18). The G1 job itself runs the shared default."""
    path = Path(folder) / "job.json"
    path.write_text(json.dumps(dict(job, step_control="per_lane")))
    return path


def e_sim_job(job_path: Path, core_run: Path) -> tuple:
    job = json.loads(job_path.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        out = json.loads(subprocess.run([str(core_run), str(per_lane_job(job, tmp))], check=True, capture_output=True,
                                        text=True).stdout)
    results = {r["name"]: r for r in out["results"]}
    model = Model.from_json(Path(job["model"]).read_text())
    same, bad = 0, []
    for case in job["cases"]:
        r = results[case["name"]]
        y = model.simulate(case["times"], constants=case.get("constants"), changes=case.get("changes", []),
                           selections=case["selections"])
        if r["ok"] and y.shape == np.shape(r["values"]) and bits(y) == bits(r["values"]):
            same += 1
        else:
            bad.append(case["name"])
    name = job_path.parent.name
    print(f"e_sim  {name:32} {same}/{len(job['cases'])}", flush=True)
    core = {k: out[k] for k in ("isa", "jit", "method", "lanes", "rtol", "atol", "core_version")}
    return name, {"cases": len(job["cases"]), "same": same, "differ": bad[:10]}, core


def e_sim(g1: Path, core_run: Path, jobs: int) -> dict:
    """``jobs`` mechanisms at a time (the module releases the GIL; each comparison is one set alone)."""
    rec = {"mechanisms": {}, "cases": 0, "same": 0}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, row, core in pool.map(lambda p: e_sim_job(p, core_run), sorted(g1.glob("*/job.json"))):
            rec["mechanisms"][name] = row
            rec["cases"] += row["cases"]
            rec["same"] += row["same"]
            rec["core"] = core
    rec["status"] = "pass" if rec["cases"] == rec["same"] and len(rec["mechanisms"]) == 25 else "fail"
    return rec


def e_sbml(g1: Path) -> dict:
    from phoskintime_core.sbml_import import from_sbml

    rec = {"exports": 0, "same_as_python_import": 0, "same_as_export": 0, "exporter_only_keys": list(EXPORTER_SOURCE_KEYS),
           "exports_with_knots_beyond_the_math": 0, "mechanisms": {}, "differ": []}
    for mech in sorted(p.parent for p in g1.glob("*/job.json")):
        n = a = b = 0
        for folder in sorted((mech / "draws").iterdir()):
            sbml = folder / "model.xml"
            export_text = (folder / "model.core.json").read_text()
            export = json.loads(export_text)
            extras = {k: export[k] for k in ("state_order", "breakpoints") if k in export}
            text = sbml.read_text(encoding="utf-8")
            native = Model.from_sbml(text, state_order=extras.get("state_order"),
                                     breakpoints=extras.get("breakpoints", ()))
            n += 1
            python = json.dumps(from_sbml(sbml, extras=extras))
            if native.json == python:
                a += 1
            else:
                rec["differ"].append(f"{mech.name}/{folder.name}: python import")
            mine = json.loads(native.json)
            theirs = dict(export, id=mine["id"],
                          source={k: v for k, v in export["source"].items() if k not in EXPORTER_SOURCE_KEYS})
            # json.dumps: the floats' shortest form, so equal text is equal bits (-0.0 included)
            if json.dumps(mine, sort_keys=True) == json.dumps(theirs, sort_keys=True):
                b += 1
            else:
                rec["differ"].append(f"{mech.name}/{folder.name}: export")
            if json.loads(Model.from_sbml(text).json)["breakpoints"] != export["breakpoints"]:
                rec["exports_with_knots_beyond_the_math"] += 1
        rec["mechanisms"][mech.name] = {"exports": n, "same_as_python_import": a, "same_as_export": b}
        rec["exports"] += n
        rec["same_as_python_import"] += a
        rec["same_as_export"] += b
        print(f"e_sbml {mech.name:32} python import {a}/{n}, export {b}/{n}", flush=True)
    rec["differ"] = rec["differ"][:20]
    rec["status"] = "pass" if rec["exports"] == rec["same_as_python_import"] == rec["same_as_export"] > 0 else "fail"
    return rec


def batch(g1: Path, core_run: Path, repeats: int) -> dict:
    """``simulate_batch`` on every G1 default-start job: bits against ``pktcore-run`` (per_lane, the job's lanes), and
    wall times, measured only. One thread; pin the whole process to one CPU (``taskset``). ``pktcore-run``'s time is
    its process: start, read, compile, run, write its JSON; the module's are ``Model.from_json`` with
    ``simulate_batch``, and ``simulate_batch`` alone."""
    rec = {"mechanisms": {}, "cases": 0, "same": 0, "repeats": repeats, "threads": 1,
           "affinity_cpus": len(os.sched_getaffinity(0))}
    totals = {k: np.zeros(repeats) for k in ("pktcore_run", "from_json_and_batch", "batch_only")}
    for job_path in sorted(g1.glob("*/job.json")):
        job = json.loads(job_path.read_text())
        cases = job["cases"]
        times, sel = cases[0]["times"], cases[0]["selections"]
        assert all(c["times"] == times and c["selections"] == sel and not c.get("changes") for c in cases)
        sets = [c.get("constants", {}) for c in cases]
        text = Path(job["model"]).read_text()
        t = {k: [] for k in totals}
        tmp = tempfile.TemporaryDirectory()
        run_job = per_lane_job(job, tmp.name)
        for _ in range(repeats):
            t0 = time.perf_counter()
            run = subprocess.run([str(core_run), str(run_job)], check=True, capture_output=True, text=True)
            t1 = time.perf_counter()
            model = Model.from_json(text)
            t2 = time.perf_counter()
            values, errors = model.simulate_batch(times, sets, selections=sel, lanes=job["lanes"], threads=1,
                                                  step_control="per_lane")
            t3 = time.perf_counter()
            t["pktcore_run"].append(t1 - t0)
            t["from_json_and_batch"].append(t3 - t1)
            t["batch_only"].append(t3 - t2)
        tmp.cleanup()
        results = {r["name"]: r for r in json.loads(run.stdout)["results"]}
        same = sum(1 for k, c in enumerate(cases)
                   if errors[k] is None and results[c["name"]]["ok"] and bits(values[k]) == bits(results[c["name"]]["values"]))
        name = job_path.parent.name
        rec["mechanisms"][name] = {"cases": len(cases), "same": same, "lanes": job["lanes"],
                                   "seconds": {k: spread(v) for k, v in t.items()}}
        rec["cases"] += len(cases)
        rec["same"] += same
        for k, v in t.items():
            totals[k] += v
        print(f"batch  {name:32} {same}/{len(cases)}  " + "  ".join(f"{k} {np.median(v):.3f}" for k, v in t.items()),
              flush=True)
    rec["total_seconds"] = {k: spread(v) for k, v in totals.items()}
    rec["cpu"] = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                       if ln.startswith("model name")), "unknown")
    rec["load_average"] = os.getloadavg()
    rec["status"] = "pass" if rec["cases"] == rec["same"] and len(rec["mechanisms"]) == 25 else "fail"
    return rec


def spread(v) -> dict:
    return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))}


# ------------------------------------------------------------------------------------------------------------- N

def roadrunner_of(sbml: str):
    import roadrunner

    rr = roadrunner.RoadRunner(sbml)
    rr.integrator.relative_tolerance = REF_TOL
    rr.integrator.absolute_tolerance = REF_TOL
    rr.integrator.maximum_num_steps = 10**7
    return rr


def edited(sbml: str, constants: dict, y0: dict | None) -> str:
    """The SBML with the parameter values ``constants`` and, with ``y0``, every state's initial value set to it (its
    initial assignment removed; the others are evaluated from y0 by roadrunner). What "y0 is the state at t0" means
    in SBML."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    for pid, v in constants.items():
        p = m.getParameter(pid)
        assert p is not None, pid
        assert m.getInitialAssignment(pid) is None, pid
        p.setValue(v)
    for sid, v in (y0 or {}).items():
        s = m.getSpecies(sid)
        m.removeInitialAssignment(sid)
        if s.getHasOnlySubstanceUnits():
            s.unsetInitialConcentration()
            s.setInitialAmount(v)
        else:
            s.unsetInitialAmount()
            s.setInitialConcentration(v)
    return libsbml.writeSBMLToString(doc)


def check_shape_of(sbml: str) -> None:
    """The comparisons below read each species' symbol as the state: in a compartment of size != 1 that needs
    ``hasOnlySubstanceUnits`` (the symbol is the amount, what roadrunner's ``id`` selection, ``setInitialAmount`` and
    rates of change give). No rate rules."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    m = doc.getModel()
    assert all(s.getHasOnlySubstanceUnits() or m.getCompartment(s.getCompartment()).getSize() == 1.0
               for s in m.getListOfSpecies()), "a concentration species in a compartment of size != 1"
    assert not any(m.getRule(i).isRate() for i in range(m.getNumRules())), "rate rules"


def reference(rr, timed, times, variables) -> np.ndarray:
    """Segment-wise roadrunner run between the timed changes (as gates/g1_conformance.py)."""
    cuts = [(t, v) for t, v in timed if t < times[-1]]
    edges = [0.0, *[t for t, _ in cuts], times[-1]]
    rows = {}
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if k:
            for pid, v in cuts[k - 1][1].items():
                rr.setValue(pid, v)
        grid = sorted({lo, hi, *[t for t in times if lo <= t <= hi]})
        res = np.asarray(rr.simulate(times=grid, selections=["time", *variables]))
        for r in res:
            rows[float(r[0])] = r[1:]
    return np.asarray([rows[t] for t in times])


class Point:
    """roadrunner at given (t, y): the rates, symbol values and the full Jacobian."""

    def __init__(self, sbml: str, states: list):
        self.rr = roadrunner_of(sbml)
        floating = list(self.rr.model.getFloatingSpeciesIds())
        assert sorted(floating) == sorted(states), "floating species != states"
        self.order = np.array([floating.index(s) for s in states])
        self.states = states
        import libsbml

        m = libsbml.readSBMLFromString(sbml).getModel()
        self.size = np.array([m.getCompartment(m.getSpecies(s).getCompartment()).getSize() for s in states])

    def at(self, t, y, constants):
        for pid, v in constants.items():
            self.rr.setValue(pid, v)
        self.rr.model.setTime(float(t))
        amounts = np.empty(len(y))
        amounts[self.order] = y
        self.rr.model.setFloatingSpeciesAmounts(amounts)

    def rates(self) -> np.ndarray:
        na = self.rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        vals = np.asarray(na, dtype=float).ravel()
        return vals[[cols.index(s) for s in self.states]]

    def values(self, ids) -> np.ndarray:
        return np.array([float(self.rr[i]) for i in ids])

    def jacobian(self) -> np.ndarray:
        na = self.rr.getFullJacobian()
        cols = [str(c).strip("[]") for c in na.colnames]
        rows = [str(c).strip("[]") for c in na.rownames]
        a = np.asarray(na, dtype=float)
        a = a[np.ix_([rows.index(s) for s in self.states], [cols.index(s) for s in self.states])]
        # getFullJacobian is in concentrations; the states are amounts: V J V^-1 (1 in unit compartments)
        return self.size[:, None] * a / self.size[None, :]


class Worst:
    """The worst fraction of a bound and what gave it."""

    def __init__(self):
        self.n, self.failed, self.worst, self.at = 0, 0, 0.0, None

    def add(self, fraction: float, label: str):
        self.n += 1
        if not fraction <= 1.0:
            self.failed += 1
        if not fraction <= self.worst:
            self.worst, self.at = float(fraction), label

    def trajectories(self, core: np.ndarray, ref: np.ndarray, names, label: str):
        """The G1 rule, per variable over the rows."""
        assert core.shape == ref.shape, (core.shape, ref.shape)
        for j, v in enumerate(names):
            r, c = ref[:, j], core[:, j]
            bound = TOL_REL * float(np.max(np.abs(r))) + TOL_ABS
            frac = float(np.max(np.abs(c - r))) / bound if np.all(np.isfinite(r)) else float("inf")
            self.add(frac, f"{label} {v}")

    def jacobian(self, core: np.ndarray, ref: np.ndarray, names, label: str):
        for j, v in enumerate(names):
            d = float(np.linalg.norm(core[:, j] - ref[:, j]))
            self.add(d / (JAC_REL * max(float(np.linalg.norm(ref[:, j])), JAC_FLOOR)), f"{label} column {v}")

    def record(self) -> dict:
        return {"compared": self.n, "failed": self.failed, "worst_of_bound": self.worst, "worst_at": self.at}


def n_case(label: str, sbml: str, core_json: str, before: dict, timed: list, times: list, worst: dict) -> None:
    check_shape_of(sbml)
    core = json.loads(core_json)
    model = Model.from_json(core_json)
    states = model.state_ids
    assigned = [a["target"] for a in core["assignments"]]
    symbols = assigned + model.reaction_ids
    variables = states + assigned
    ref = reference(roadrunner_of(edited(sbml, before, None)), timed, times, variables)
    ys = ref[:, : len(states)]

    def constants_at(t):
        c = dict(before)
        for tc, v in timed:
            if tc <= t and tc < times[-1]:
                c.update(v)
        return c

    point = Point(edited(sbml, before, None), states)
    # getFullJacobian fails on a species that has an initial assignment (roadrunner cannot set it), so its reference
    # reads the same ODE with each state's initial value given as the number instead; the rates do not depend on it
    jac_point = Point(edited(sbml, before, dict(zip(states, map(float, ys[0])))), states)
    f_core, f_ref, v_core, v_ref = [], [], [], []
    jac_at = {0, len(times) // 3, len(times) - 1}
    for k, (t, y) in enumerate(zip(times, ys)):
        c = constants_at(t)
        point.at(t, y, c)
        f_core.append(model.rhs(t, y, constants=c))
        f_ref.append(point.rates())
        v_core.append(model.values(t, y, symbols, constants=c))
        v_ref.append(point.values(symbols))
        if k in jac_at:
            jac_point.at(t, y, c)
            worst["jacobian"].jacobian(model.state_jacobian(t, y, constants=c), jac_point.jacobian(), states,
                                       f"{label} t={t}")
    worst["rhs"].trajectories(np.array(f_core), np.array(f_ref), states, label)
    worst["values"].trajectories(np.array(v_core), np.array(v_ref), symbols, label)

    # initial_state: the reference's state at t0
    worst["initial_state"].trajectories(model.initial_state(0.0, constants=before)[None, :], ys[:1], states, label)
    # y0 override: an invented perturbation of the default start (no state negative, none left at zero)
    u = np.random.default_rng(20261227).random((2, len(states)))
    y0 = ys[0] * (0.5 + u[0]) + 0.05 * u[1]
    y_ref = reference(roadrunner_of(edited(sbml, before, dict(zip(states, map(float, y0))))), timed, times, variables)
    y_core = model.simulate(times, constants=before, changes=[(t, v) for t, v in timed if t < times[-1]], y0=y0,
                            selections=variables)
    worst["y0_simulate"].trajectories(y_core, y_ref, variables, label)


def invented_two_compartments() -> str:
    """A(cyt, size 1) <-> B(nuc, size 0.25), amount species: dA/dt = -k1 A + k2 B^2 = -dB/dt."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    for cid, size in (("cyt", 1.0), ("nuc", 0.25)):
        c = m.createCompartment()
        c.setId(cid), c.setSize(size), c.setConstant(True), c.setSpatialDimensions(3)
    for sid, cid, v in (("A", "cyt", 2.0), ("B", "nuc", 0.5)):
        sp = m.createSpecies()
        sp.setId(sid), sp.setCompartment(cid), sp.setInitialAmount(v), sp.setHasOnlySubstanceUnits(True)
        sp.setBoundaryCondition(False), sp.setConstant(False)
    for pid, v in (("k1", 0.7), ("k2", 0.3)):
        q = m.createParameter()
        q.setId(pid), q.setValue(v), q.setConstant(True)
    for rid, src, dst, law in (("out", "A", "B", "k1 * A"), ("back", "B", "A", "k2 * B * B")):
        r = m.createReaction()
        r.setId(rid), r.setReversible(False)
        for ref, sid in ((r.createReactant(), src), (r.createProduct(), dst)):
            ref.setSpecies(sid), ref.setStoichiometry(1.0), ref.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    return libsbml.writeSBMLToString(doc)


def jacobian_self_check() -> dict:
    """The unit conversion of the Jacobian reference, on the invented model, against the analytic amount Jacobian; the
    core is held to the same numbers, and the other comparisons of the part run on the model too."""
    sbml = invented_two_compartments()
    y, k1, k2 = np.array([1.3, 0.8]), 0.7, 0.3
    exact = np.array([[-k1, 2 * k2 * y[1]], [k1, -2 * k2 * y[1]]])
    point = Point(sbml, ["A", "B"])
    point.at(0.0, y, {})
    reference_, core_, unconverted = Worst(), Worst(), Worst()
    reference_.jacobian(point.jacobian(), exact, ["A", "B"], "roadrunner, converted")
    raw = point.jacobian() * point.size[None, :] / point.size[:, None]
    unconverted.jacobian(raw, exact, ["A", "B"], "roadrunner, as returned")
    with tempfile.TemporaryDirectory(prefix="b1_") as tmp:
        from phoskintime_core.sbml_import import from_sbml

        path = Path(tmp) / "two.xml"
        path.write_text(sbml)
        core_json = json.dumps(from_sbml(path))
    core_.jacobian(Model.from_json(core_json).state_jacobian(0.0, y), exact, ["A", "B"], "core")
    worst = {k: Worst() for k in ("rhs", "values", "initial_state", "y0_simulate", "jacobian")}
    n_case("self-check", sbml, core_json, {}, [], [0.0, 0.5, 1.0, 2.0, 4.0], worst)
    ok = not reference_.failed and not core_.failed and unconverted.failed == 2 \
        and all(w.n and not w.failed for w in worst.values())
    return {"reference_vs_analytic": reference_.record(), "core_vs_analytic": core_.record(),
            "unconverted_columns_that_differ": unconverted.failed, **{k: w.record() for k, w in worst.items()},
            "status": "pass" if ok else "fail"}


def n_part(g1: Path) -> dict:
    from phoskintime.networkmodel.sim.conformance import GOLDEN, MODELS, golden_experiments
    from phoskintime.networkmodel.sim.experiments import apply_structure, parameter_changes, times_for
    from phoskintime.networkmodel.sim.model import load
    from phoskintime_core.sbml_import import from_sbml

    keys = ("rhs", "values", "initial_state", "y0_simulate", "jacobian")
    rec = {"groups": {}, "errors": []}
    total = {k: Worst() for k in keys}

    def group(name, cases):
        worst = {k: Worst() for k in keys}
        done = 0
        for label, args in cases:
            try:
                n_case(label, *args, worst)
                done += 1
            except Exception as exc:  # noqa: BLE001 - recorded, and the part fails
                rec["errors"].append(f"{label}: {type(exc).__name__}: {exc}"[:400])
        rec["groups"][name] = {"cases": done, **{k: w.record() for k, w in worst.items()}}
        for k, w in worst.items():
            total[k].n += w.n
            total[k].failed += w.failed
            if not w.worst <= total[k].worst:
                total[k].worst, total[k].at = w.worst, w.at
        print(f"n      {name:32} {done} cases  " + "  ".join(
            f"{k} {w.failed}/{w.n} worst {w.worst:.3g}" for k, w in worst.items()), flush=True)

    with tempfile.TemporaryDirectory(prefix="b1_") as tmp:
        for name in MODELS:
            model = load(GOLDEN / f"{name}.xml")
            cases = []
            for exp in golden_experiments(name):
                for scenario, perts in exp.scenarios():
                    sbml = apply_structure(model, perts)
                    before, timed = parameter_changes(model, perts)
                    times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
                    p = Path(tmp) / "m.xml"
                    p.write_text(sbml)
                    cases.append((f"conformance {name} {scenario}",
                                  (sbml, json.dumps(from_sbml(p)), before, timed, times)))
            group(f"conformance {name}", cases)
    for job_path in sorted(g1.glob("*/job.json")):
        job = json.loads(job_path.read_text())
        start = job_path.parent / "draws" / "start"
        case = next(c for c in job["cases"] if c["name"] == "start")
        times = sorted(set(case["times"]) | {0.0})
        group(job_path.parent.name, [(job_path.parent.name, ((start / "model.xml").read_text(encoding="utf-8"),
                                                             (start / "model.core.json").read_text(), {}, [], times))])
    rec["total"] = {k: w.record() for k, w in total.items()}
    rec["self_check"] = jacobian_self_check()
    print("n      self-check", rec["self_check"]["status"], flush=True)
    rec["status"] = "pass" if rec["self_check"]["status"] == "pass" and not rec["errors"] and all(w.n and not w.failed for w in total.values()) else "fail"
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True, help="G1 default-start work folder (read only)")
    ap.add_argument("--bin", required=True, help="pktcore-run")
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "b1_model.json"))
    ap.add_argument("--parts", nargs="*", default=["e_sim", "e_sbml", "n", "batch"])
    ap.add_argument("--repeats", type=int, default=1, help="timed runs per side (part batch)")
    ap.add_argument("--jobs", type=int, default=1, help="mechanisms at a time (part e_sim)")
    a = ap.parse_args()
    g1, core_run = Path(a.g1).resolve(), Path(a.bin).resolve()
    record = {
        "gate": "B1 model object",
        "command": "python -I gates/b1_model.py --g1 <runs/g1_12_def> --bin <pktcore-run>"
                   + ("" if len(a.parts) == 4 else " --parts " + " ".join(a.parts)),
        "tolerance": {"g1_rule": {"rel_of_max": TOL_REL, "abs": TOL_ABS}, "jacobian_column_rel": JAC_REL},
        "reference": {"engine": "libroadrunner", "rtol": REF_TOL, "atol": REF_TOL},
        "core_binary_sha256": hashlib.sha256(core_run.read_bytes()).hexdigest(),
        "core_module_version": _core.__version__, "jit": _core.jit_enabled(),
    }
    if "e_sim" in a.parts:
        record["e_sim"] = e_sim(g1, core_run, a.jobs)
    if "e_sbml" in a.parts:
        record["e_sbml"] = e_sbml(g1)
    if "n" in a.parts:
        record["n"] = n_part(g1)
    if "batch" in a.parts:
        record["batch"] = batch(g1, core_run, a.repeats)
    record["status"] = "pass" if all(record[p]["status"] == "pass" for p in a.parts) else "fail"
    Path(a.out).write_text(json.dumps(record, indent=1) + "\n")
    print("B1:", record["status"], {p: record[p]["status"] for p in a.parts})
    if "n" in a.parts:
        print(json.dumps(record["n"]["total"], indent=1))
        print("\n".join(record["n"]["errors"][:10]))
    return 0 if record["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
