#!/usr/bin/env python3
"""B2-4 as amended by the owner on 2026-12-29 (ACCEPTANCE.md, B2 steady state).

The same draws and points as ``gates/b2_steady.py`` (data-built state and libroadrunner's rest state of each draw of
the G1 ``steady_state_all`` run). ``max_real_eigenvalue`` is compared with the eigenvalues of an exact Jacobian built
here from the draw's SBML: ``sympy`` differentiates the kinetic laws and assignment rules (chain rule through the
rules), ``mpmath`` evaluates them and computes the eigenvalues block by block, and the conservation zero modes (the
deficiency of the stoichiometry matrix) are removed. The core's equations are not used. ``max_abs_rate`` and ``min_state`` stay against
libroadrunner. With ``--ia from-y`` (the default) the constants set by initial assignments are evaluated from the
state compared, in the reference as in ``rest_report``. ``--verify-ia`` reports the rate difference both ways.
PhosKinTime's central-difference value is recorded as a cross-check.

    .ref-env-074/bin/python -I gates/b2_4_exact.py --g1-work <G1 steady work> --g1-result <G1 steady result>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

REL, ABS, REL_EIG = 1e-6, 1e-10, 1e-5
MAX_STATES = 1000  # PhosKinTime's sim.steady.EIGEN_MAX_STATES
DPS = 30


def frac(a: float, b: float, rel: float) -> float:
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("inf")
    return abs(a - b) / (rel * abs(b) + ABS)


def _per_amount(model, species) -> float:
    """What one unit of a species' amount is in the model's math."""
    if species.getHasOnlySubstanceUnits():
        return 1.0
    return 1.0 / model.getCompartment(species.getCompartment()).getSize()


class Exact:
    """The SBML model's right-hand side and exact Jacobian, from the file alone."""

    def __init__(self, path: str):
        import libsbml
        import sympy as sp

        doc = libsbml.readSBML(path)
        m = doc.getModel()
        self.time = sp.Symbol("__time", real=True)
        self.sym = {}
        self.values = {}
        for c in m.getListOfCompartments():
            self.values[c.getId()] = c.getSize()
        for p in m.getListOfParameters():
            self.values[p.getId()] = p.getValue()
        self.floating, species, self.scale = [], [], {}
        for s in m.getListOfSpecies():
            species.append(s.getId())
            if s.getBoundaryCondition() or s.getConstant():
                self.values[s.getId()] = s.getInitialAmount() if s.isSetInitialAmount() else s.getInitialConcentration()
            else:
                self.floating.append(s.getId())
                # the state is the amount; in the math a species reads as a concentration unless it says otherwise
                self.scale[s.getId()] = _per_amount(m, s)
        if m.getNumEvents() or m.getNumFunctionDefinitions() or m.getNumConstraints():
            raise ValueError("events, functions or constraints are not handled here")

        rules = {}
        for r in m.getListOfRules():
            if not r.isAssignment():
                raise ValueError("only assignment rules are handled here")
            rules[r.getVariable()] = self.expr(r.getMath())
        self.rules, done = [], set()

        def order(name, seen=()):
            if name in done:
                return
            if name in seen:
                raise ValueError("cyclic assignment rules")
            for dep in sorted(str(x) for x in rules[name].free_symbols):
                if dep in rules:
                    order(dep, (*seen, name))
            done.add(name)
            self.rules.append((name, rules[name]))

        for name in rules:
            order(name)

        self.assigned = [(a.getSymbol(), self.expr(a.getMath())) for a in m.getListOfInitialAssignments()
                         if a.getSymbol() not in species]
        index = {s: i for i, s in enumerate(self.floating)}
        self.N = np.zeros((len(self.floating), m.getNumReactions()))
        self.laws = []
        for j, r in enumerate(m.getListOfReactions()):
            kl = r.getKineticLaw()
            if kl.getNumParameters() or kl.getNumLocalParameters():
                raise ValueError("local parameters are not handled here")
            self.laws.append(self.expr(kl.getMath()))
            for side, sign in ((r.getListOfReactants(), -1), (r.getListOfProducts(), 1)):
                for ref in side:
                    if ref.getSpecies() in index:
                        self.N[index[ref.getSpecies()], j] += sign * ref.getStoichiometry()
        s = np.linalg.svd(self.N, compute_uv=False)
        self.rank = int((s > 1e-9 * s.max()).sum())

        # partial derivatives of every rule and law by the symbols they read
        state = set(self.floating)
        ruled = {n for n, _ in self.rules}

        def compile_(e):
            names = sorted(str(x) for x in e.free_symbols)
            args = [self.sym[n] if n != "__time" else self.time for n in names]
            f = sp.lambdify(args, e, "mpmath")
            partials = [(n, sp.lambdify(args, sp.diff(e, self.sym[n]), "mpmath")) for n in names
                        if n in state or n in ruled]
            return names, f, partials

        self.c_rules = [(n, compile_(e)) for n, e in self.rules]
        self.c_laws = [compile_(e) for e in self.laws]
        self.c_assigned = [(n, compile_(e)) for n, e in self.assigned]

    def expr(self, node):
        import libsbml as L
        import sympy as sp

        kids = [self.expr(node.getChild(i)) for i in range(node.getNumChildren())]
        t = node.getType()
        if t == L.AST_NAME_TIME:
            return self.time
        if node.isName():
            return self.sym.setdefault(node.getName(), sp.Symbol(node.getName(), real=True))
        if t == L.AST_INTEGER:
            return sp.Integer(node.getInteger())
        if node.isNumber():
            return sp.Float(node.getReal(), 17)
        if t == L.AST_PLUS:
            return sp.Add(*kids)
        if t == L.AST_TIMES:
            return sp.Mul(*kids)
        if t == L.AST_MINUS:
            return -kids[0] if len(kids) == 1 else kids[0] - kids[1]
        if t == L.AST_DIVIDE:
            return kids[0] / kids[1]
        if t in (L.AST_POWER, L.AST_FUNCTION_POWER):
            return kids[0] ** kids[1]
        if t == L.AST_FUNCTION_EXP:
            return sp.exp(kids[0])
        if t == L.AST_FUNCTION_ABS:
            return sp.Abs(kids[0])
        if t == L.AST_FUNCTION_LN:
            return sp.log(kids[0])
        relations = {L.AST_RELATIONAL_LT: sp.StrictLessThan, L.AST_RELATIONAL_LEQ: sp.LessThan,
                     L.AST_RELATIONAL_GT: sp.StrictGreaterThan, L.AST_RELATIONAL_GEQ: sp.GreaterThan}
        if t in relations:
            return relations[t](kids[0], kids[1])
        if t == L.AST_FUNCTION_PIECEWISE:
            pieces = [(kids[i], kids[i + 1]) for i in range(0, len(kids) - 1, 2)]
            if len(kids) % 2:
                pieces.append((kids[-1], True))
            return sp.Piecewise(*pieces)
        raise ValueError(f"SBML math node {t} is not handled here")

    def point(self, y, t: float, ia_values: dict | None):
        """(rates, max real eigenvalue of the reduced Jacobian, the constants the initial assignments set)."""
        import mpmath as mp

        mp.mp.dps = DPS
        n = len(self.floating)
        env = {k: mp.mpf(float(v)) for k, v in self.values.items()}
        env["__time"] = mp.mpf(float(t))
        grad = {}
        for i, s in enumerate(self.floating):
            env[s] = mp.mpf(float(y[i])) * self.scale[s]
            grad[s] = {i: mp.mpf(self.scale[s])}

        def value(c):
            names, f, _ = c
            return f(*[env[k] for k in names])

        assigned = {name: value(c) for name, c in self.c_assigned}
        if ia_values is not None:
            env.update({k: mp.mpf(float(v)) for k, v in ia_values.items()})
        else:
            env.update(assigned)

        def gradient(c):
            names, _, partials = c
            args = [env[k] for k in names]
            out = {}
            for name, d in partials:
                v = d(*args)
                if v:
                    for i, g in grad[name].items():
                        out[i] = out.get(i, 0) + v * g
            return out

        for name, c in self.c_rules:
            env[name] = value(c)
            grad[name] = gradient(c)
        v = [value(c) for c in self.c_laws]
        f = [mp.fsum(self.N[i, j] * v[j] for j in np.nonzero(self.N[i])[0]) for i in range(n)]
        J = mp.zeros(n, n)
        for j, c in enumerate(self.c_laws):
            g = gradient(c)
            for i in np.nonzero(self.N[:, j])[0]:
                for k, d in g.items():
                    J[int(i), k] += self.N[i, j] * d
        return f, max_real_eigenvalue(J, n - self.rank), assigned


def max_real_eigenvalue(J, zero_modes: int) -> float:
    """The largest real part of J's eigenvalues without its ``zero_modes`` conservation zeros. J is split into the
    strongly connected blocks of its exact nonzero pattern (block triangular, so the blocks' eigenvalues are J's);
    the ``zero_modes`` eigenvalues nearest zero are removed, and each of them has to be a numerical zero."""
    import mpmath as mp
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    pattern = csr_matrix(np.array([[J[i, k] != 0 for k in range(J.cols)] for i in range(J.rows)]))
    count, label = connected_components(pattern, connection="strong")
    values = []
    for b in range(count):
        idx = [int(i) for i in np.nonzero(label == b)[0]]
        if len(idx) == 1:
            values.append(J[idx[0], idx[0]])
            continue
        values.extend(_eigenvalues(mp.matrix([[J[i, k] for k in idx] for i in idx])))
    values.sort(key=abs)
    if any(abs(v) > mp.mpf("1e-12") for v in values[:zero_modes]):
        raise ArithmeticError("a conservation zero mode is not zero")
    return float(max(mp.re(v) for v in values[zero_modes:]))


def _eigenvalues(J):
    """mpmath's eigenvalues; where its QR does not converge, from a shifted matrix or at more digits."""
    import mpmath as mp

    last = None
    for dps, shift in ((DPS, 0), (DPS, 1), (DPS, 7), (60, 0), (60, 3)):
        with mp.workdps(dps):
            try:
                ev = mp.eig(J + shift * mp.eye(J.rows) if shift else J, left=False, right=False)
                return [e - shift for e in ev]
            except RuntimeError as exc:
                last = exc
    raise last


def mechanism(spec: dict) -> dict:
    """One process per mechanism: PhosKinTime keeps module state (the config path)."""
    import roadrunner
    from phoskintime_core import Model

    name, work, labels = spec["name"], Path(spec["work"]), spec["labels"]
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(work / "config.toml")
    from phoskintime.networkmodel.exchange.sbml import plan_at
    from phoskintime.networkmodel.run import api
    from phoskintime.networkmodel.sim import steady as S

    prob = api.problem(str(work / "config.toml"), ["--steady-state-method", "simulation+newton"],
                       work_dir=Path(spec["scratch"]))
    plan = plan_at(prob, prob.theta_start, api._problem_settings(prob))[0]
    state_map = list(plan.state_map)
    too_big = len(state_map) > MAX_STATES
    out = {p: {k: {"compared": 0, "within": 0, "worst_fraction": 0.0}
               for k in ("max_abs_rate", "min_state", "max_real_eigenvalue")}
           for p in ("data_built", "reference_rest")}
    cross = {"phoskintime_fd_worst_fraction": 0.0, "compared": 0}
    ia = {"ia_constants": 0, "rate_worst_fraction_loaded": 0.0, "rate_worst_fraction_from_y": 0.0}
    errors, failed = [], []

    def note(point, key, a, b, rel, label):
        q = out[point][key]
        f = frac(a, b, rel)
        q["compared"] += 1
        q["within"] += f <= 1.0
        q["worst_fraction"] = max(q["worst_fraction"], f)
        if f > 1.0 and len(failed) < 10:
            failed.append({"draw": label, "point": point, "quantity": key, "fraction": f})

    for label in labels:
        folder = work / "draws" / label
        try:
            doc = json.loads((folder / "model.core.json").read_text())
            model = Model.from_json(json.dumps(doc))
            t0 = float(doc["steady_state"]["t_hold"])
            ids = list(model.state_ids)
            rr = roadrunner.RoadRunner(str(folder / "model.xml"))
            floating = list(rr.model.getFloatingSpeciesIds())
            order = np.array([floating.index(s) for s in state_map], dtype=int)
            to_map = np.array([ids.index(s) for s in state_map], dtype=int)
            ref_rest = np.asarray(rr.model.getFloatingSpeciesAmounts(), float)[order]
            data_built = np.asarray(model.initial_state(t0), float)[to_map]
            exact = Exact(str(folder / "model.xml")) if not too_big else None
            ex = None if exact is None else np.array([state_map.index(s) for s in exact.floating], dtype=int)
            assigned_ids = [a.getSymbol() for a in _assignments(folder / "model.xml", floating)]
            loaded = {k: float(rr.getValue(k)) for k in assigned_ids}
            ia["ia_constants"] = len(assigned_ids)
            rr.model.setTime(t0)
            rates = S.rates_function(rr, order)
            for point, y in (("data_built", data_built), ("reference_rest", ref_rest)):
                y_core = np.empty(len(ids))
                y_core[to_map] = y
                got = model.rest_report(t0, y_core)
                for k, v in loaded.items():
                    rr[k] = v
                want_loaded = float(np.max(np.abs(rates(y))))
                from_y = _assigned_at(folder / "model.xml", state_map, floating, y, t0)
                for k, v in from_y.items():
                    rr[k] = v
                want_from_y = float(np.max(np.abs(rates(y))))
                ia["rate_worst_fraction_loaded"] = max(ia["rate_worst_fraction_loaded"],
                                                       frac(got["max_abs_rate"], want_loaded, REL))
                ia["rate_worst_fraction_from_y"] = max(ia["rate_worst_fraction_from_y"],
                                                       frac(got["max_abs_rate"], want_from_y, REL))
                if spec["ia"] == "loaded":
                    for k, v in loaded.items():
                        rr[k] = v
                note(point, "max_abs_rate", got["max_abs_rate"],
                     want_from_y if spec["ia"] == "from-y" else want_loaded, REL, label)
                note(point, "min_state", got["min_state"], float(np.min(y)), REL, label)
                if spec["verify_only"] or too_big:
                    continue
                _, lam, _ = exact.point(y[ex], t0, None if spec["ia"] == "from-y" else loaded)
                note(point, "max_real_eigenvalue", got["max_real_eigenvalue"], lam, REL_EIG, label)
                J = S.fd_jacobian(S.rates_function(rr, order), y)
                _G, Zp = S.conservation_basis(getattr(plan, "conservation_laws", None) or [], state_map)
                cross["phoskintime_fd_worst_fraction"] = max(cross["phoskintime_fd_worst_fraction"],
                                                             frac(S.stability(J, Zp), lam, REL_EIG))
                cross["compared"] += 1
        except Exception as exc:  # noqa: BLE001 - counted, a fail
            errors.append({"draw": label, "error": f"{type(exc).__name__}"})
    checks = [q for point in out.values() for k, q in point.items() if not (too_big and k == "max_real_eigenvalue")]
    verdict = ("fail" if errors or any(q["within"] != q["compared"] for q in checks) else
               "not run" if too_big or spec["verify_only"] or not labels else "pass")
    res = {"status": verdict, "states": len(state_map), "draws": len(labels), "points": out,
           "failed": failed, "errors": errors[:5], "initial_assignments": ia, "cross_check": cross}
    if too_big:
        res["not_run"] = "max_real_eigenvalue not run (reference skips > 1000 states)"
    return res


_SBML = {}


def _assignments(path: Path, floating: list[str]):
    import libsbml

    if path not in _SBML:
        _SBML.clear()
        _SBML[path] = libsbml.readSBML(str(path))
    m = _SBML[path].getModel()
    species = {s.getId() for s in m.getListOfSpecies()}
    return [a for a in m.getListOfInitialAssignments() if a.getSymbol() not in species]


def _assigned_at(path: Path, state_map, floating, y, t: float) -> dict:
    """The constants the initial assignments set, evaluated with the species at ``y``: a name is read from ``y``, from
    its own initial assignment or assignment rule, or from the file's value."""
    import libsbml as L

    assigned = _assignments(path, floating)
    m = _SBML[path].getModel()
    defs = {a.getSymbol(): a.getMath() for a in assigned}
    defs.update({r.getVariable(): r.getMath() for r in m.getListOfRules()})
    env = {s: float(v) * _per_amount(m, m.getSpecies(s)) for s, v in zip(state_map, y)}

    def name_value(name):
        if name not in env:
            if name in defs:
                env[name] = ev(defs[name])
            elif m.getParameter(name) is not None:
                env[name] = m.getParameter(name).getValue()
            elif m.getCompartment(name) is not None:
                env[name] = m.getCompartment(name).getSize()
            else:
                env[name] = m.getSpecies(name).getInitialAmount()
        return env[name]

    def ev(n):
        kind = n.getType()
        if kind == L.AST_NAME_TIME:
            return t
        if n.isName():
            return name_value(n.getName())
        if n.isNumber():
            return n.getValue()
        k = [ev(n.getChild(i)) for i in range(n.getNumChildren())]
        if kind == L.AST_PLUS:
            return sum(k)
        if kind == L.AST_TIMES:
            return float(np.prod(k))
        if kind == L.AST_MINUS:
            return -k[0] if len(k) == 1 else k[0] - k[1]
        if kind == L.AST_DIVIDE:
            return k[0] / k[1]
        if kind in (L.AST_POWER, L.AST_FUNCTION_POWER):
            return k[0] ** k[1]
        if kind == L.AST_FUNCTION_EXP:
            return float(np.exp(k[0]))
        if kind == L.AST_FUNCTION_LN:
            return float(np.log(k[0]))
        if kind == L.AST_FUNCTION_ABS:
            return abs(k[0])
        relations = {L.AST_RELATIONAL_LT: np.less, L.AST_RELATIONAL_LEQ: np.less_equal,
                     L.AST_RELATIONAL_GT: np.greater, L.AST_RELATIONAL_GEQ: np.greater_equal}
        if kind in relations:
            return bool(relations[kind](k[0], k[1]))
        if kind == L.AST_FUNCTION_PIECEWISE:
            for i in range(0, len(k) - 1, 2):
                if k[i + 1]:
                    return k[i]
            return k[-1]
        raise ValueError(f"SBML math node {kind} is not handled here")

    return {a.getSymbol(): ev(a.getMath()) for a in assigned}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1-work", required=True)
    ap.add_argument("--g1-result", required=True)
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "b2_steady.json"))
    ap.add_argument("--first", default=str(ROOT / "gates" / "results" / "b2_steady_first_run.json"))
    ap.add_argument("--ia", choices=("from-y", "loaded"), default="from-y")
    ap.add_argument("--verify-ia", action="store_true", help="rates only, both ways; nothing is written")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    from phoskintime_core import _core

    g1 = json.loads(Path(a.g1_result).read_text())
    specs = []
    with tempfile.TemporaryDirectory(prefix="b2_") as scratch:
        for r in g1["results"]:
            name = r["mechanism"]
            if a.only and name not in a.only:
                continue
            labels = [c["draw"] for c in r.get("cases", [])
                      if c.get("outcome") not in ("excluded_reference_no_steady_state", "export_failed")]
            specs.append({"name": name, "work": str((Path(a.g1_work) / name).resolve()), "labels": labels,
                          "scratch": str(Path(scratch) / name), "ia": a.ia, "verify_only": a.verify_ia})
        results = {}
        with ProcessPoolExecutor(a.jobs, max_tasks_per_child=1) as pool:
            for spec, res in zip(specs, pool.map(mechanism, specs)):
                results[spec["name"]] = res
                worst = {k: max(res["points"][p][k]["worst_fraction"] for p in res["points"])
                         for k in ("max_abs_rate", "min_state", "max_real_eigenvalue")}
                print(spec["name"], res["status"], {k: float(f"{v:.3g}") for k, v in worst.items()},
                      "ia", {k: float(f"{v:.3g}") for k, v in res["initial_assignments"].items()},
                      res["errors"][:2], flush=True)
    if a.verify_ia:
        return 0
    first = json.loads(Path(a.first).read_text())
    statuses = [r["status"] for r in results.values()]
    complete = len(results) == 25
    b24 = {"status": "fail" if "fail" in statuses else "not run" if "not run" in statuses or not complete else "pass",
           "passed": statuses.count("pass"), "failed": statuses.count("fail"), "not_run": statuses.count("not run"),
           "initial_assignments": a.ia, "mechanisms": results,
           "core_module_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
           "command": "python -I gates/b2_4_exact.py --g1-work <G1 steady work> --g1-result <G1 steady result>"}
    rec = {k: first[k] for k in ("gate", "protocol", "tolerance", "b2_1", "b2_2", "b2_3")}
    rec["b2_4"] = b24
    b23 = "pass" if rec["b2_3"]["pass"] else "fail"
    verdicts = [rec["b2_1"]["status"], rec["b2_2"]["status"], b23, b24["status"]]
    rec = {"status": "fail" if "fail" in verdicts else "not run" if "not run" in verdicts else "pass", **rec,
           "b2_1_to_3": "from the first run (gates/results/b2_steady_first_run.json), unchanged"}
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    print({"status": rec["status"], **{k: b24[k] for k in ("status", "passed", "failed", "not_run")}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
