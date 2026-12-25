"""PEtab v1 -> ``phoskintime-core-problem/1`` (plain data): the problem PhosKinTime exports for its sbmlsim fit
(``phoskintime.networkmodel.exchange.petab.export_problem``), read as written.

The problem JSON holds the core model (``sbml_import.from_sbml`` of the PEtab SBML, with the PEtab observables in
``observables``), the parameter table and the measurements. It adds no mathematics: every observable, noise and
prior formula is the PEtab one, translated; a PEtab feature the core does not implement yet is refused by name
(``Unsupported``), never approximated.

What the core's objective is (``crates/pkt-problem/src/problem.rs``): residuals ``(t(y) - t(h)) / sigma`` per measurement
(``t`` the observable transformation), and ``(v - mu) / sd`` per normal objective prior; cost ``½ Σ r²``; the PEtab
negative log-likelihood (posterior) adds ``Σ ln(sigma √(2π))`` (and the transformation's Jacobian) and the priors'
normalising constants.

The problem file contains measurements: it is data and is written only under ``runs/`` (ignored), never committed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .sbml_import import Expr, Unsupported, from_sbml, read_document, symbols, validate

FORMAT = "phoskintime-core-problem/1"

#: objective prior types implemented by the core (others are refused)
PRIORS = {"normal", "parameterScaleNormal", "uniform", "parameterScaleUniform"}
SCALES = {"lin", "log", "log10"}
TRANSFORMS = {"lin", "log", "log10"}


def _tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="") as fh:
        return [dict(r) for r in csv.DictReader(fh, delimiter="\t")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _formula(text: str, where: str) -> Any:
    import libsbml  # noqa: PLC0415 (exporter side only, see sbml_import)

    st = libsbml.L3ParserSettings()
    st.setParseLog(libsbml.L3P_PARSE_LOG_AS_LN)  # PEtab: log is the natural logarithm
    node = libsbml.parseL3FormulaWithSettings(str(text), st)
    if node is None:
        raise Unsupported(f"formula not parsed: {text!r}", where)
    return Expr()(node, where)


def _empty(v: str | None) -> bool:
    return v is None or str(v).strip() == "" or str(v).strip().lower() == "nan"


def _float(v: str) -> float:
    return float(str(v).strip())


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
    del doc

    # conditions: numeric values of model constants (not of species, not naming parameters)
    conds = _tsv(d / pr["condition_files"][0])
    if not conds:
        raise Unsupported("an empty condition table")
    cond_values: dict[str, dict[str, float]] = {}
    for c in conds:
        if c["conditionId"] in cond_values:
            raise Unsupported(f"condition {c['conditionId']!r} is listed twice")
        vals = {}
        for k, v in c.items():
            if k in ("conditionId", "conditionName"):
                continue
            if _empty(v):  # not set by this condition (PEtab's NaN: keep)
                continue
            try:
                f = float(v)
            except ValueError:
                raise Unsupported(f"condition {c['conditionId']!r}: {k} = {v!r} names a parameter (not yet)") from None
            if math.isnan(f):
                continue
            if k in compartments:
                raise Unsupported(f"condition {c['conditionId']!r} sets the size of compartment {k!r} (not yet)")
            vals[k] = f
        cond_values[c["conditionId"]] = vals

    # parameters
    par_rows = _tsv(d / spec["parameter_file"])
    const_ids = {c["id"] for c in model["constants"]}
    model_ids = const_ids | {s["id"] for s in model["states"]} | {a["target"] for a in model["assignments"]}
    params = []
    for r in par_rows:
        pid = r["parameterId"]
        scale = r.get("parameterScale", "lin") or "lin"
        if scale not in SCALES:
            raise Unsupported(f"parameterScale {scale!r}", pid)
        est = int(_float(r.get("estimate", "1"))) == 1
        p = {"id": pid, "scale": scale, "lower": _float(r["lowerBound"]), "upper": _float(r["upperBound"]),
             "nominal": _float(r["nominalValue"]), "estimate": est, "prior": None, "init_prior": None}
        for col, key in (("objectivePriorType", "prior"), ("initializationPriorType", "init_prior")):
            t = r.get(col)
            if _empty(t):
                continue
            pars = [float(x) for x in str(r[col.replace("Type", "Parameters")]).split(";")]
            if key == "prior" and t not in PRIORS:
                raise Unsupported(f"objective prior {t!r}", pid)
            p[key] = {"type": t, "parameters": pars}
        if pid in compartments:
            raise Unsupported("a compartment size in the parameter table (sizes are folded into the rates)", pid)
        if any(pid in vals for vals in cond_values.values()):
            raise Unsupported("a parameter of the table that a condition also sets", pid)
        if pid in model_ids and pid not in const_ids:
            raise Unsupported("an estimated or tabled parameter that is not a constant of the model", pid)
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

    state_ids = {s["id"] for s in model["states"]}
    for cid_, vals in cond_values.items():
        for k in vals:
            if k in state_ids:
                raise Unsupported(f"condition {cid_!r} sets the initial value of species {k!r} (not yet)")
            if k not in const_ids:
                raise Unsupported(f"condition {cid_!r} sets {k!r}, which is not a constant of the model")

    # observables
    obs_rows = _tsv(d / pr["observable_files"][0])
    est_ids = {p["id"] for p in params if p["estimate"]}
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
        nsyms = symbols(noise)
        if any(s.startswith("noiseParameter") or s.startswith("observableParameter") for s in
               nsyms | symbols(math_)):
            raise Unsupported("placeholder noise/observable parameters (not yet)", oid)
        if nsyms & (est_ids | {s["id"] for s in model["states"]} | {a["target"] for a in model["assignments"]}):
            # the noise varies with θ: ln σ is not constant, the objective is not ½Σr² + const
            raise Unsupported("noise that depends on estimated parameters or states (not yet)", oid)
        observables.append({"id": oid, "math": math_, "transformation": tr, "noise": noise, "distribution": dist})
    model["observables"] = observables
    validate(model)

    # measurements
    obs_ids = {o["id"] for o in observables}
    meas = []
    used = set()
    for r in _tsv(d / pr["measurement_files"][0]):
        for col in ("observableParameters", "noiseParameters"):
            if not _empty(r.get(col)):
                raise Unsupported(f"measurement column {col}", r["observableId"])
        sim, pre = r["simulationConditionId"], r.get("preequilibrationConditionId")
        pre = None if _empty(pre) else pre
        for c in (sim, pre):
            if c is not None and c not in cond_values:
                raise Unsupported(f"measurement of unknown condition {c!r}", r["observableId"])
        used.add((sim, pre))
        if r["observableId"] not in obs_ids:
            raise Unsupported("measurement of an unknown observable", r["observableId"])
        t = _float(r["time"])
        if not math.isfinite(t):
            raise Unsupported("measurement at infinite time (steady-state data)", r["observableId"])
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
