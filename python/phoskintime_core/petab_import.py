"""PEtab v1 -> ``phoskintime-core-problem/1`` (plain data): the problem PhosKinTime exports for its sbmlsim fit
(``phoskintime.networkmodel.exchange.petab.export_problem``), read as written.

The problem JSON holds the core model (``sbml_import.from_sbml`` of the PEtab SBML, with the PEtab observables in
``observables``), the parameter table and the measurements. It adds no mathematics: every observable, noise and
prior formula is the PEtab one, translated; a PEtab feature the core does not implement yet is refused by name
(``Unsupported``), never approximated.

What the core's objective is (``crates/pkt-problem/src/problem.rs``): residuals ``(t(y) - t(h)) / sigma`` per measurement
(``t`` the observable transformation), and the rows of the objective priors of the estimated parameters (every PEtab
v1 type, as the ``petab`` library defines its density: truncated to the bounds, a density of the linear value;
``crates/pkt-problem/src/prior.rs``); cost ``½ Σ r²``; the PEtab negative log-likelihood (posterior) adds
``Σ ln(sigma √(2π))`` (and the transformation's Jacobian) and the priors' normalising constants. The importer computes
none of it: it writes each prior's type and parameters as given (an empty list for a ``parameterScaleUniform`` prior
without parameters, which then takes the bounds on the parameter's scale). A noise formula that reads estimated parameters or states is kept as it is: the core gives
its measurements scale rows, so that the least-squares cost is that negative log-likelihood plus a constant.

Placeholders (``observableParameter<k>_<id>``, ``noiseParameter<k>_<id>`` and the measurement table's
``observableParameters`` / ``noiseParameters``): see ``_placeholders``; no field of the format is added.

The problem file contains measurements: it is data and is written only under ``runs/`` (ignored), never committed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from .sbml_import import Expr, Unsupported, _substitute, from_sbml, read_document, symbols, validate

FORMAT = "phoskintime-core-problem/1"

#: objective prior types implemented by the core (others are refused)
PRIORS = {"normal", "laplace", "logNormal", "logLaplace", "uniform", "parameterScaleNormal", "parameterScaleLaplace",
          "parameterScaleUniform"}
SCALES = {"lin", "log", "log10"}
TRANSFORMS = {"lin", "log", "log10"}


def _tsv(path: Path) -> list[dict[str, str]]:
    # utf-8-sig: a byte order mark (spreadsheet exports) is no part of the first column's name
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="\t")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _formula(text: str, where: str) -> Any:
    import libsbml  # noqa: PLC0415 (exporter side only, see sbml_import)

    text = str(text)
    if not text.isascii():
        # libsbml's L3 parser stops at the first non-ASCII character without an error ('a \u2013 b' reads as 'a')
        raise Unsupported(f"a formula with a non-ASCII character: {text!r}", where)
    st = libsbml.L3ParserSettings()
    st.setParseLog(libsbml.L3P_PARSE_LOG_AS_LN)  # PEtab: log is the natural logarithm
    node = libsbml.parseL3FormulaWithSettings(text, st)
    if node is None:
        raise Unsupported(f"formula not parsed: {text!r}", where)
    return Expr()(node, where)


def _empty(v: str | None) -> bool:
    return v is None or str(v).strip() == "" or str(v).strip().lower() == "nan"


def _float(v: str) -> float:
    return float(str(v).strip())


#: PEtab v1's placeholders of an observable's formulas: ``observableParameter<k>_<id>``, ``noiseParameter<k>_<id>``
PLACEHOLDER = re.compile(r"(observable|noise)Parameter([0-9]+)_(.+)")
#: the measurement table's column of the values of each kind of placeholder
PLACEHOLDER_COLUMN = {"observable": "observableParameters", "noise": "noiseParameters"}


def _placeholders(observables: list[dict], meas_rows: list[dict], cond_values: dict[str, dict[str, float]],
                  model: dict, param_ids: set[str]) -> None:
    """PEtab's placeholders of the observable and noise formulas, with their values from the measurement table
    (``observableParameters`` / ``noiseParameters``: one value per placeholder, ``;``-separated, in placeholder order;
    a number or a parameter of the table), as the core's terms; ``observables``, ``cond_values`` and ``model`` are
    changed in place:

    - a placeholder with one value in every measurement of its observable: that value (the number, or the
      parameter's symbol) is put in the formula;
    - numbers that differ between conditions but not within one simulation condition: a constant of the model with
      that id, which each condition sets (the conditions table's form; a placeholder is read by the observable and
      noise formulas only, so a pre-equilibration does not read it); the model's own value is the first one met;
    - anything else is refused by name (values that differ within one condition, or between measurements that name
      parameters).

    Raises:
        Unsupported: a placeholder of another observable, placeholders not numbered 1..n, a measurement with
            another number of values than its observable has placeholders, a value that is neither a number nor a
            parameter of the table, or values the forms above do not cover.
    """
    counts: dict[str, dict[str, int]] = {}
    for o in observables:
        found: dict[str, set[int]] = {"observable": set(), "noise": set()}
        for sym in symbols(o["math"]) | symbols(o["noise"]):
            mt = PLACEHOLDER.fullmatch(sym)
            if mt is None:
                continue
            if mt.group(3) != o["id"]:
                if sym in param_ids:  # a parameter of the table whose name looks like a placeholder
                    continue
                raise Unsupported(f"placeholder {sym!r} of another observable", o["id"])
            found[mt.group(1)].add(int(mt.group(2)))
        for kind, ks in found.items():
            if ks != set(range(1, len(ks) + 1)):
                raise Unsupported(f"{kind} placeholders numbered {sorted(ks)} (PEtab: 1..n)", o["id"])
        if any(f"noiseParameter{k}_{o['id']}" in symbols(o["math"]) for k in found["noise"]):
            raise Unsupported("a noise placeholder in the observable formula", o["id"])
        counts[o["id"]] = {kind: len(ks) for kind, ks in found.items()}
    values: dict[tuple[str, str], list[tuple[str, Any]]] = {}
    for r in meas_rows:
        oid = r["observableId"]
        if oid not in counts:
            continue  # an unknown observable: refused with the measurements
        for kind, col in PLACEHOLDER_COLUMN.items():
            cell = r.get(col)
            tokens = [] if _empty(cell) else [t.strip() for t in str(cell).split(";")]
            if len(tokens) != counts[oid][kind]:
                raise Unsupported(f"a measurement with {len(tokens)} {col} for {counts[oid][kind]} placeholders", oid)
            for k, tok in enumerate(tokens, start=1):
                try:
                    v: Any = float(tok)
                except ValueError:
                    if tok not in param_ids:
                        raise Unsupported(f"{col} value {tok!r} is neither a number nor a parameter of the table",
                                          oid) from None
                    v = tok
                if isinstance(v, float) and not math.isfinite(v):
                    raise Unsupported(f"{col} value {tok!r} is not finite", oid)
                values.setdefault((oid, f"{kind}Parameter{k}_{oid}"), []).append((r["simulationConditionId"], v))
    env: dict[str, dict[str, Any]] = {}
    for (oid, sym), rows in values.items():
        distinct = {v for _, v in rows}
        if len(distinct) == 1:
            env.setdefault(oid, {})[sym] = next(iter(distinct))
            continue
        if any(isinstance(v, str) for v in distinct):
            raise Unsupported(f"{sym}: values that differ between measurements and name parameters (not yet)", oid)
        per: dict[str, set[float]] = {}
        for c, v in rows:
            per.setdefault(c, set()).add(v)
        if any(len(vs) > 1 for vs in per.values()):
            raise Unsupported(f"{sym}: values that differ between measurements of one condition (not yet)", oid)
        model["constants"].append({"id": sym, "value": rows[0][1]})
        for c, vs in per.items():
            if c in cond_values:  # an unknown condition: refused with the measurements
                cond_values[c][sym] = next(iter(vs))
    constants = {c["id"] for c in model["constants"]}
    for o in observables:
        if o["id"] in env:
            o["math"] = _substitute(o["math"], env[o["id"]])
            o["noise"] = _substitute(o["noise"], env[o["id"]])
        left = {sym for sym in symbols(o["math"]) | symbols(o["noise"])
                if PLACEHOLDER.fullmatch(sym) and sym not in constants}
        if left:
            raise Unsupported(f"placeholders without values (no measurement): {sorted(left)}", o["id"])


def _settle_unchanged(model: dict, named: set[str]) -> None:
    """A ``constant="false"`` symbol that no rule or event changes is held as ``discrete`` by the reader. One that the
    PEtab tables name is a constant of the problem: moved there, so that a table or a condition may set it."""
    events = {a["target"] for ev in model.get("events", []) for a in ev.get("assignments", [])}
    moved = [d for d in model.get("discrete", []) if d["id"] in named and d["id"] not in events]
    if moved:
        model["discrete"] = [d for d in model["discrete"] if d not in moved]
        model["constants"] += moved


def _values(r: dict) -> list[tuple[Any, bool]]:
    """The placeholder values a measurement gives, position by position (the two lists kept apart): the value
    (numbers by their bits) and whether it names a parameter."""
    out: list[tuple[Any, bool]] = []
    for col in PLACEHOLDER_COLUMN.values():
        cell = r.get(col)
        for tok in [] if _empty(cell) else [t.strip() for t in str(cell).split(";")]:
            try:
                out.append((float(tok).hex(), False))
            except ValueError:
                out.append((tok, True))
        out.append((";", False))
    return out


def _needs_split(rows: list[dict]) -> bool:
    """A placeholder whose value varies and names a parameter, or varies within one condition."""
    every = [_values(r) for r in rows]
    if any(len(v) != len(every[0]) for v in every):
        return False  # a wrong number of values: _placeholders says so
    for k in range(len(every[0])):
        of_condition: dict = {}
        varies = any(v[k] != every[0][k] for v in every)
        names = any(v[k][1] for v in every)
        within = any(of_condition.setdefault(r.get("simulationConditionId"), v[k][0]) != v[k][0]
                     for r, v in zip(rows, every))
        if varies and (names or within):
            return True
    return False


def _split_observables(observables: list[dict], meas_rows: list[dict], obs_ids: set[str], model_ids: set[str],
                       param_ids: set[str]) -> list[dict]:
    """An observable whose measurements give placeholders values that one observable cannot hold becomes one
    observable per distinct set of values, ``{id}__1``, ``{id}__2``, ... (the same formula, noise and data, so the
    same objective); ``meas_rows`` and ``obs_ids`` take the new ids."""
    out = []
    for o in observables:
        oid = o["id"]
        of = [r for r in meas_rows if r["observableId"] == oid]
        if not of or not _needs_split(of):
            out.append(o)
            continue
        sets: list[tuple[list, str]] = []
        n = 0
        for r in of:
            v = _values(r)
            new_id = next((i for w, i in sets if w == v), None)
            if new_id is None:
                while True:
                    n += 1
                    new_id = f"{oid}__{n}"
                    if new_id not in obs_ids | model_ids | param_ids:
                        break
                env = {}
                for sym in symbols(o["math"]) | symbols(o["noise"]):
                    mt = PLACEHOLDER.fullmatch(sym)
                    if mt and mt.group(3) == oid:
                        env[sym] = f"{mt.group(1)}Parameter{mt.group(2)}_{new_id}"
                out.append({**o, "id": new_id, "math": _substitute(o["math"], env),
                            "noise": _substitute(o["noise"], env)})
                sets.append((v, new_id))
            r["observableId"] = new_id
        obs_ids.update(i for _, i in sets)
    return out


def _lower_conditions(model: dict, conds: dict[str, dict[str, float | str]], param_ids: set[str],
                      from_size: set[str]) -> tuple[dict[str, dict[str, float]], set[str]]:
    """Condition entries that a constant's number cannot express: a parameter of the table as the value, or a target
    whose value the model itself sets at the start (a species, a discrete variable, a constant with an initial
    assignment). The value of a condition is ``X__cond + sum_p X__cond_is_p * p``; a plain constant ``X`` becomes
    that assignment, the others get an initial assignment ``piecewise(value, X__cond_set == 1, original)``.
    Returns the conditions in numbers and those that set the start of a species or discrete variable; ``model`` is
    changed in place."""
    targets: dict[str, None] = {}
    for cid, vals in conds.items():
        for k, v in vals.items():
            if isinstance(v, str) and v not in param_ids:
                raise Unsupported(f"condition {cid!r}: {k} = {v!r} names no parameter of the table")
            targets[k] = None
    lists = (("constants", "id"), ("discrete", "id"), ("states", "id"), ("assignments", "target"), ("reactions", "id"))
    taken = set(param_ids) | {c[field] for key, field in lists for c in model[key]}

    def fresh(name: str) -> str:
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    new: dict[str, tuple] = {}
    assignments = []
    for x in targets:
        state = next((c for c in model["states"] if c["id"] == x), None)
        discrete = next((c for c in model["discrete"] if c["id"] == x), None)
        constant = next((c for c in model["constants"] if c["id"] == x), None)
        assigned = next((a["math"] for a in model["initial_assignments"] if a["target"] == x), None)
        names = [vals[x] for vals in conds.values() if isinstance(vals.get(x), str)]
        start = state is not None or discrete is not None
        if (not (start or assigned is not None or names)) or x in from_size or (not start and constant is None):
            if names:
                raise Unsupported(f"a condition sets {x!r}, which is not a constant of the model, to a parameter")
            continue
        own = state.get("initial") if state is not None else (discrete or constant).get("value")
        own = math.nan if own is None else own
        value = fresh(f"{x}__cond")
        by_start = start or assigned is not None
        flag = fresh(f"{x}__cond_set") if by_start else None
        is_: dict[str, str] = {}
        for p in names:
            if p not in is_:
                is_[p] = fresh(f"{x}__cond_is_{p}")
        model["constants"].append({"id": value, "value": 0.0 if by_start else own})
        if flag is not None:
            model["constants"].append({"id": flag, "value": 0.0})
        model["constants"].extend({"id": c, "value": 0.0} for c in is_.values())
        expr: Any = value
        if is_:
            expr = ["+", value, *(["*", c, p] for p, c in is_.items())]
        if flag is not None:
            math_ = ["piecewise", expr, ["eq", flag, 1.0], assigned if assigned is not None else own]
            ia = {"target": x, "math": math_}
            at = next((i for i, a in enumerate(model["initial_assignments"]) if a["target"] == x), None)
            if at is None:
                model["initial_assignments"].append(ia)
            else:
                model["initial_assignments"][at] = ia
        else:
            model["constants"] = [c for c in model["constants"] if c["id"] != x]
            assignments.append({"target": x, "math": expr})
        new[x] = (value, flag, is_, start)
    # first: they read constants only, and other assignments may read them
    model["assignments"][:0] = assignments
    out: dict[str, dict[str, float]] = {}
    started = set()
    for cid, vals in conds.items():
        v: dict[str, float] = {}
        for k, val in vals.items():
            if k not in new:
                v[k] = val
                continue
            value, flag, is_, start = new[k]
            if start:
                started.add(cid)
            if flag is not None:
                v[flag] = 1.0
            v[value] = 0.0 if isinstance(val, str) else val
            if isinstance(val, str):
                v[is_[val]] = 1.0
        out[cid] = v
    return out, started


def from_petab(petab_dir: str | Path) -> dict:
    """The core problem of a PEtab v1 directory (``problem.yaml`` with one problem, one condition)."""
    import yaml  # noqa: PLC0415

    d = Path(petab_dir)
    spec = yaml.safe_load((d / "problem.yaml").read_text())
    if str(spec.get("format_version")) != "1":
        raise Unsupported(f"PEtab format_version {spec.get('format_version')!r}")
    probs = spec["problems"]
    if len(probs) != 1:
        raise Unsupported("PEtab file with several problems")
    pr = probs[0]
    for key in ("sbml_files", "condition_files", "measurement_files", "observable_files"):
        if len(pr[key]) != 1:
            raise Unsupported(f"several {key}")
    sbml = d / pr["sbml_files"][0]
    model = from_sbml(sbml)
    # compartment sizes are folded into the rates at import (1 / V of concentration species): not settable
    doc = read_document(sbml)[0]  # held: the model belongs to the document
    compartments = {c.getId() for c in doc.getModel().getListOfCompartments()}
    # species whose initial value the reader derived from a compartment size set by an initial assignment: a value
    # given to one here would be overwritten by that derivation
    assigned = {ia.getSymbol() for ia in doc.getModel().getListOfInitialAssignments()}
    from_size = {a["target"] for a in model["initial_assignments"]} - assigned
    del doc

    # conditions: numbers or parameters of the table, by model quantity
    conds = _tsv(d / pr["condition_files"][0])
    if not conds:
        raise Unsupported("an empty condition table")
    written: dict[str, dict[str, float | str]] = {}
    for c in conds:
        if c["conditionId"] in written:
            raise Unsupported(f"condition {c['conditionId']!r} is listed twice")
        vals = {}
        for k, v in c.items():
            if k in ("conditionId", "conditionName"):
                continue
            if _empty(v):  # not set by this condition (PEtab's NaN: keep)
                continue
            try:
                f: float | str = float(v)
            except ValueError:
                f = v.strip()
            else:
                if math.isnan(f):
                    continue
            if k in compartments:
                raise Unsupported(f"condition {c['conditionId']!r} sets the size of compartment {k!r} (not yet)")
            vals[k] = f
        written[c["conditionId"]] = vals

    # parameters
    par_rows = _tsv(d / spec["parameter_file"])
    _settle_unchanged(model, {r.get("parameterId") for r in par_rows} | {k for c in conds for k in c})
    const_ids = {c["id"] for c in model["constants"]}
    model_ids = const_ids | {s["id"] for s in model["states"]} | {a["target"] for a in model["assignments"]}
    params = []
    for r in par_rows:
        pid = r["parameterId"]
        scale = r.get("parameterScale", "lin") or "lin"
        if scale not in SCALES:
            raise Unsupported(f"parameterScale {scale!r}", pid)
        est = int(_float(r.get("estimate", "1"))) == 1
        nominal = _float(r["nominalValue"])

        def bound(k):  # PEtab v1: the bounds of a parameter which is not estimated may be blank
            return nominal if not est and str(r[k]).strip() == "" else _float(r[k])

        p = {"id": pid, "scale": scale, "lower": bound("lowerBound"), "upper": bound("upperBound"),
             "nominal": nominal, "estimate": est, "prior": None, "init_prior": None}
        for col, key in (("objectivePriorType", "prior"), ("initializationPriorType", "init_prior")):
            t = r.get(col)
            if _empty(t):
                continue
            pcol = col.replace("Type", "Parameters")
            # no parameters: parameterScaleUniform takes the bounds on the scale (petab's ``Prior.from_par_dict``),
            # written as an empty list; every other type needs its two numbers
            if t == "parameterScaleUniform" and _empty(r.get(pcol)):
                pars = []
            else:
                pars = [float(x) for x in str(r[pcol]).split(";")]
            if key == "prior" and t not in PRIORS:
                raise Unsupported(f"objective prior {t!r}", pid)
            p[key] = {"type": t, "parameters": pars}
        if pid in compartments:
            raise Unsupported("a compartment size in the parameter table (sizes are folded into the rates)", pid)
        if any(pid in vals for vals in written.values()):
            raise Unsupported("a parameter of the table that a condition also sets", pid)
        if pid in model_ids and pid not in const_ids:
            raise Unsupported("an estimated or tabled parameter that is not a constant of the model", pid)
        if pid in from_size:
            raise Unsupported("a parameter of the table that is a species of a compartment sized by an initial "
                              "assignment (not yet)", pid)
        if pid not in model_ids:
            # a parameter of the observables or the noise only: a constant of the problem's model
            model["constants"].append({"id": pid, "value": p["nominal"]})
            const_ids.add(pid)
        params.append(p)
    # nominal values in the model: the table's (lin value of the scaled nominal? PEtab: nominalValue is linear)
    nominal = {p["id"]: p["nominal"] for p in params}
    for c in model["constants"]:
        if c["id"] in nominal:
            c["value"] = nominal[c["id"]]

    cond_values, started = _lower_conditions(model, written, {p["id"] for p in params}, from_size)
    const_ids = {c["id"] for c in model["constants"]}
    state_ids = {s["id"] for s in model["states"]}
    for cid_, vals in cond_values.items():
        for k in vals:
            if k in state_ids:
                raise Unsupported(f"condition {cid_!r} sets the initial value of species {k!r} (not yet)")
            if k not in const_ids:
                raise Unsupported(f"condition {cid_!r} sets {k!r}, which is not a constant of the model")
            if k in from_size:
                raise Unsupported(f"condition {cid_!r} sets species {k!r} of a compartment sized by an initial "
                                  "assignment (not yet)")

    # observables
    obs_rows = _tsv(d / pr["observable_files"][0])
    meas_rows = _tsv(d / pr["measurement_files"][0])
    obs_ids = {r["observableId"] for r in obs_rows}
    observables = []
    for r in obs_rows:
        oid = r["observableId"]
        tr = r.get("observableTransformation") or "lin"
        if tr not in TRANSFORMS:
            raise Unsupported(f"observableTransformation {tr!r}", oid)
        dist = r.get("noiseDistribution") or "normal"
        if dist != "normal":
            raise Unsupported(f"noiseDistribution {dist!r} (not yet)", oid)
        math_ = _formula(r["observableFormula"], f"observable {oid}")
        noise = _formula(r["noiseFormula"], f"noise {oid}")
        if (symbols(math_) | symbols(noise)) & obs_ids:
            raise Unsupported("an observable or noise formula that names an observable (not yet)", oid)
        # noise that varies with θ (estimated parameters, states) is the core's: its scale rows
        # (crates/pkt-problem/src/problem.rs)
        observables.append({"id": oid, "math": math_, "transformation": tr, "noise": noise, "distribution": dist})
    # an observable with placeholders that nothing measures has no values for them and no term in the objective
    observables = [o for o in observables
                   if not any(mt and mt.group(3) == o["id"]
                              for mt in map(PLACEHOLDER.fullmatch, symbols(o["math"]) | symbols(o["noise"])))
                   or any(r["observableId"] == o["id"] for r in meas_rows)]
    observables = _split_observables(observables, meas_rows, obs_ids, model_ids, {p["id"] for p in params})
    _placeholders(observables, meas_rows, cond_values, model, {p["id"] for p in params})
    model["observables"] = observables
    validate(model)

    # measurements
    meas = []
    used = set()
    for r in meas_rows:
        sim, pre = r["simulationConditionId"], r.get("preequilibrationConditionId")
        pre = None if _empty(pre) else pre
        for c in (sim, pre):
            if c is not None and c not in cond_values:
                raise Unsupported(f"measurement of unknown condition {c!r}", r["observableId"])
        if pre is not None and sim in started:
            raise Unsupported(f"condition {sim!r} sets the start of a species or discrete variable after a "
                              "pre-equilibration (not yet)", r["observableId"])
        used.add((sim, pre))
        if r["observableId"] not in obs_ids:
            raise Unsupported("measurement of an unknown observable", r["observableId"])
        t = _float(r["time"])
        if math.isnan(t) or t == -math.inf:
            raise Unsupported("a measurement time that is not a number", r["observableId"])
        m = {"observable": r["observableId"], "time": t, "value": _float(r["measurement"])}
        m["condition"] = sim
        if pre is not None:
            m["preequilibration"] = pre
        meas.append(m)
    # one condition without values and no pre-equilibration: the problem without conditions (as before)
    plain = len(used) <= 1 and all(p is None and not cond_values[s] for s, p in used)
    if plain:
        for m in meas:
            del m["condition"]

    files = [sbml, d / spec["parameter_file"], d / pr["condition_files"][0], d / pr["measurement_files"][0],
             d / pr["observable_files"][0]]
    out = {
        "format": FORMAT,
        "source": {"petab_v1": str(d), "sha256": {f.name: _sha(f) for f in files}},
        "model": model,
        "parameters": params,
        "measurements": meas,
        "t0": 0.0,
    }
    if not plain:
        out["conditions"] = [{"id": c, "constants": v} for c, v in cond_values.items()]
    # correlated priors (PhosKinTime pooling fixed_tau: prior_correlation.json beside problem.yaml, read by its
    # load_sbmlsim); the core checks the members (normal priors) and the correlation. The pairs are sbmlsim 0.84.0's
    # (MIT) `prior_correlation` (sbmlsim/fit/priors.py); only the data format is matched, no code taken.
    corr = d / "prior_correlation.json"
    if corr.is_file():
        doc = json.loads(corr.read_text(encoding="utf-8"))
        pairs = doc.get("prior_correlation") if isinstance(doc, dict) else None
        if not isinstance(pairs, list) or any(not isinstance(p, list) or len(p) != 3 for p in pairs):
            raise Unsupported(f"{corr.name}: expected {{\"prior_correlation\": [[a, b, rho], ...]}}")
        out["prior_correlation"] = [[str(a), str(b), float(rho)] for a, b, rho in pairs]
        files.append(corr)
        out["source"]["sha256"][corr.name] = _sha(corr)
    ref = d / "phoskintime_reference.json"
    if ref.is_file():
        r = json.loads(ref.read_text())
        out["reference"] = {k: r[k] for k in ("objective_at_theta_hat", "data_term", "prior_term", "constant_offset",
                                              "n_measurements", "observation_model", "noise_variance",
                                              "data_term_factor") if k in r}
    return out


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("petab_dir")
    ap.add_argument("out", help="problem JSON (under runs/: it contains measurements)")
    a = ap.parse_args(argv)
    prob = from_petab(a.petab_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(prob))
    print(f"{a.out}: {len(prob['model']['states'])} states, {sum(p['estimate'] for p in prob['parameters'])} "
          f"estimated parameters, {len(prob['model']['observables'])} observables, "
          f"{len(prob['measurements'])} measurements")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
