"""Gate PW (ACCEPTANCE.md): the core's PEtab v1 -> v2 writer against petab 0.11's `petab1to2`, on invented problems.

    .ref-env-074/bin/python -I gates/petab_v2_writer.py --core-site <site-packages with phoskintime_core> \
        --work <empty folder> [--out gates/results/petab_v2_writer.json]
"""
from __future__ import annotations

import argparse
import io
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REL_CELL = 1e-15
REL_OBJECTIVE = 1e-12

SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="0.8" constant="true"/>
      <parameter id="k2" value="0.3" constant="true"/>
      <parameter id="u" value="1" constant="true"/>
      <parameter id="v" value="1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/>
        <apply><plus/><apply><times/><ci>k2</ci><ci>v</ci><ci>B</ci></apply><apply><minus/><cn>1</cn><ci>A</ci></apply></apply><apply><times/><ci>k1</ci><ci>u</ci><ci>A</ci></apply></apply></math></rateRule>
      <rateRule variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/>
        <apply><times/><ci>k1</ci><ci>u</ci><ci>A</ci></apply><apply><times/><ci>k2</ci><ci>v</ci><ci>B</ci></apply></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>
"""


def t(text: str) -> str:
    """Tables written with `|` for the tab."""
    return text.strip("\n").replace("|", "\t") + "\n"


def yaml_text(conditions="conditions.tsv", measurements="measurements.tsv", observables="observables.tsv",
              parameters="parameters.tsv", model="model.xml", extra="") -> str:
    return (f"format_version: 1\n{extra}parameter_file: {parameters}\nproblems:\n- sbml_files: [{model}]\n"
            f"  condition_files: [{conditions}]\n  measurement_files: [{measurements}]\n"
            f"  observable_files: [{observables}]\n")


PLAIN_PARS = t("""
parameterId|parameterName|parameterScale|lowerBound|upperBound|nominalValue|estimate
k1|rate 1|log10|0.001|100|0.7|1
k2|rate 2|log|0.01|10|0.4|1
sd|noise|lin|0.001|10|0.2|1
scaling|fixed|lin|0|10|1.5|0
""")

FULL = {
    "problem.yaml": yaml_text(),
    "conditions.tsv": t("""
conditionId|conditionName|u|v
rest|before|0.5|2
low|low|1|2
high|high|3|2
alone|only u|3|
plain|as is||
"""),
    "parameters.tsv": PLAIN_PARS,
    "observables.tsv": t("""
observableId|observableName|observableFormula|noiseFormula|observableTransformation|noiseDistribution
obsB|B|observableParameter1_obsB * B + 0.01|noiseParameter1_obsB|log10|normal
obsA|A|A + v + scaling|sd|lin|normal
obsL|log|A + B|0.1|log|
"""),
    "measurements.tsv": t("""
observableId|simulationConditionId|preequilibrationConditionId|time|measurement|observableParameters|noiseParameters|replicateId|experimentId
obsB|low|rest|1|0.6|1.5|sd|r1|x
obsB|low|rest|2|0.7|1.5|sd|r1|x
obsB|high|rest|1|1.9|2.5|sd|r2|y
obsA|high|rest|3|2.1|||r1|x
obsB|alone||1|1.2|2.5|sd|r1|x
obsL|plain||2|0.9|||r1|x
obsA|low||4|1.3|||r1|x
"""),
}

PRIORS = {
    **FULL,
    # every tabled parameter is read somewhere (the reference's linter refuses extraneous ones)
    "observables.tsv": FULL["observables.tsv"].replace(
        "A + v + scaling", "A + v + scaling + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + b1 + b2 + b3 + fixed2"),
    "parameters.tsv": t("""
parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate|initializationPriorType|initializationPriorParameters|objectivePriorType|objectivePriorParameters
k1|log10|0.001|100|0.7|1|uniform|0.001;100|parameterScaleNormal|0;1
k2|log|0.01|10|0.4|1|||parameterScaleLaplace|-1;2
a1|log10|0.001|100|1|1|||parameterScaleUniform|-2;1
a2|log|0.001|100|1|1|||parameterScaleUniform|-20;1
a3|log10|0.001|100|1|1|||parameterScaleUniform|-4;5
a4|log10|0.001|100|1|1|||parameterScaleUniform|
a5|lin|0|10|1|1|||parameterScaleUniform|1;3
a6|lin|0|10|1|1|||parameterScaleNormal|1;3
a7|log|0.1|10|1|1|||logNormal|0;1
a8|log10|0.1|10|1|1|||logLaplace|0;1
a9|lin|0|10|1|1|||normal|1;3
b1|lin|0|10|1|1|||laplace|1;3
b2|log10|0.1|10|1|1|||uniform|1;3
b3|log10|0.1|10|1|1|||parameterScaleUniform|-0.5;0.5
sd|lin|0.001|10|0.2|1||||
scaling|lin|0|10|1.5|0|||normal|1;1
fixed2|log10|1|10|1.5|0||||
"""),
}

#: normal priors on linear parameters on every estimated one: the objective is preserved
NORMAL = {
    **FULL,
    "parameters.tsv": t("""
parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate|objectivePriorType|objectivePriorParameters
k1|lin|0.001|100|0.7|1|normal|0.5;1
k2|lin|0.01|10|0.4|1|parameterScaleNormal|0.5;1
sd|lin|0.001|10|0.2|1|normal|0.3;0.5
scaling|lin|0|10|1.5|0||
"""),
}

#: as PhosKinTime's export: one condition, lin and log observables, normal noise
EXPORT = {
    "problem.yaml": yaml_text(extra=""),
    "conditions.tsv": t("conditionId|conditionName\nc0|the data"),
    "parameters.tsv": PLAIN_PARS,
    "observables.tsv": t("""
observableId|observableFormula|observableTransformation|noiseFormula|noiseDistribution
obs_A|A / scaling|lin|0.1|normal
obs_B|max(B, 1e-12)|log|sd|normal
"""),
    "measurements.tsv": t("""
observableId|simulationConditionId|time|measurement
obs_A|c0|1|0.8
obs_A|c0|2|0.7
obs_B|c0|1|0.3
obs_B|c0|4|0.5
"""),
}

#: condition tables with only integers, only empty cells, a preequilibration-only pair, integer times and odd cells
FORMATS = {
    "problem.yaml": yaml_text(extra="id: invented\n"),
    "conditions.tsv": t("""
conditionId|u|v
c1|1|2
c2|3|4
e|NA|nan
"""),
    "parameters.tsv": t("""
parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate
k1|log10|1e-05|1E5|0.7|1
k2|lin|0|100000|4|0
sd|lin|1|10|2|1
"""),
    "observables.tsv": t("""
observableId|observableFormula|noiseFormula|observableName
o|A|sd|NA
p|B|2|
"""),
    "measurements.tsv": t("""
observableId|simulationConditionId|preequilibrationConditionId|time|measurement|datasetId
o|c2|c1|0|1|d
o|e|c1|1|2|d
p|c1|e|2|3|NA
p|e|e|3|4|d
p|c1|c1|10|5|d
"""),
}

#: paths below the folder, two measurement files
NESTED = {
    "problem.yaml": yaml_text("tables/conditions.tsv", "tables/m1.tsv, tables/m2.tsv", "tables/observables.tsv",
                              "tables/parameters.tsv", "net.v1.xml"),
    "tables/conditions.tsv": t("conditionId|u\nc1|1.5\nc2|2.5"),
    "tables/parameters.tsv": PLAIN_PARS,
    "tables/observables.tsv": t("observableId|observableFormula|noiseFormula\no|A + scaling|sd"),
    "tables/m1.tsv": t("observableId|simulationConditionId|time|measurement\no|c2|1|0.5\no|c1|2|0.25"),
    "tables/m2.tsv": t("observableId|simulationConditionId|preequilibrationConditionId|time|measurement\no|c1|c2|1|0.75"),
}

CASES = {"full": FULL, "priors": PRIORS, "normal": NORMAL, "export": EXPORT, "formats": FORMATS, "nested": NESTED}
#: the conversion preserves their objective (the core's v1 import refuses `nested`: several measurement files)
SAME_OBJECTIVE = ("full", "normal", "export")

REFUSALS = {
    "unknown_condition": {**FULL, "measurements.tsv": FULL["measurements.tsv"].replace("\tplain\t", "\tnowhere\t")},
    "no_parameter_scale": {**FULL, "parameters.tsv": t(
        "parameterId|lowerBound|upperBound|nominalValue|estimate\nk1|0|1|0.5|1\nk2|0|1|0.5|1\nsd|0|1|0.5|1\n"
        "scaling|0|1|0.5|0")},
    "placeholder_gap": {**FULL, "observables.tsv": FULL["observables.tsv"].replace("noiseParameter1_obsB",
                                                                                 "noiseParameter2_obsB")},
    "bad_transformation": {**FULL, "observables.tsv": FULL["observables.tsv"].replace("\tlin\t", "\tsqrt\t")},
    "version_2": {**FULL, "problem.yaml": yaml_text().replace("format_version: 1", "format_version: 2.0.0")},
    "bad_prior": {**PRIORS, "parameters.tsv": PRIORS["parameters.tsv"].replace("\tlogNormal\t", "\tgamma\t")},
}


def write(folder: Path, files: dict) -> Path:
    files = dict(files)
    model = "net.v1.xml" if "tables/conditions.tsv" in files else "model.xml"
    files[model] = SBML
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return folder / "problem.yaml"


def files_of(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file())


def cells(path: Path) -> list[list[str]]:
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]


def same_cell(a: str, b: str) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return abs(x - y) <= REL_CELL * max(abs(x), abs(y))


def compare_files(ref: Path, core: Path) -> dict:
    out = {"files": files_of(ref), "differences": [], "tables": 0, "byte_identical_tables": 0}
    if files_of(ref) != files_of(core):
        out["differences"].append(f"files: reference {files_of(ref)}, core {files_of(core)}")
        return out
    for name in files_of(ref):
        a, b = ref / name, core / name
        if name.endswith(".yaml"):
            x, y = (yaml.safe_load(p.read_text()) for p in (a, b))
            # key order is part of what the reference writes
            if x != y or list(x) != list(y):
                out["differences"].append(f"{name}: {x} != {y}")
        elif name.endswith(".tsv"):
            out["tables"] += 1
            out["byte_identical_tables"] += a.read_bytes() == b.read_bytes()
            x, y = cells(a), cells(b)
            if [len(r) for r in x] != [len(r) for r in y] or x[0] != y[0]:
                out["differences"].append(f"{name}: shape or columns {x[0]} x {len(x)} != {y[0]} x {len(y)}")
                continue
            for i, (r, s) in enumerate(zip(x[1:], y[1:])):
                for column, c, d in zip(x[0], r, s):
                    if not same_cell(c, d):
                        out["differences"].append(f"{name} row {i} {column}: {c!r} != {d!r}")
        elif a.read_bytes() != b.read_bytes():
            out["differences"].append(f"{name}: bytes differ")
    return out


def document(core, folder: Path):
    """The core's problem document of a folder without the source record, or the refusal."""
    try:
        doc = json.loads(core.Problem.from_petab(str(folder / "problem.yaml")).json)
    except core.CoreError as e:
        return {"refused": f"{type(e).__name__}: {e}".replace(str(folder), "<folder>")}
    doc.pop("source")
    return doc


def objective(core, v1: Path, v2: Path) -> dict:
    p1 = core.Problem.from_petab(str(v1 / "problem.yaml"))
    p2 = core.Problem.from_petab(str(v2 / "problem.yaml"))
    ids = [[p["id"] for p in json.loads(p.json)["parameters"] if p["estimate"]] for p in (p1, p2)]
    out = {"same_order": ids[0] == ids[1], "points": [], "bit_identical": 0, "within": True}
    nominal = [p["nominal"] for p in json.loads(p1.json)["parameters"] if p["estimate"]]
    for factor in (1.0, 1.3, 0.6):
        linear = [v * factor for v in nominal]
        e1 = p1.evaluate(p1.to_scale(linear), rtol=1e-10, atol=1e-10)
        e2 = p2.evaluate(p2.to_scale(linear), rtol=1e-10, atol=1e-10)
        a = np.concatenate([[e1["nll"]], np.asarray(e1["residuals"], float)])
        b = np.concatenate([[e2["nll"]], np.asarray(e2["residuals"], float)])
        if a.shape != b.shape:
            out["within"] = False
            out["points"].append({"factor": factor, "sizes": [a.size, b.size]})
            continue
        rel = float(np.max(np.abs(a - b) / np.maximum(1.0, np.abs(a))))
        out["within"] &= rel <= REL_OBJECTIVE and math.isfinite(rel)
        out["bit_identical"] += a.tobytes() == b.tobytes()
        out["points"].append({"factor": factor, "nll_v1": float(a[0]), "nll_v2": float(b[0]), "max_rel": rel})
    out["within"] &= out["same_order"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-site", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "petab_v2_writer.json")
    args = ap.parse_args()
    sys.path.append(str(args.core_site))
    warnings.simplefilter("ignore")
    import logging

    logging.disable(logging.WARNING)
    import petab
    from petab import v2
    from petab.v2.petab1to2 import petab1to2
    from phoskintime_core import _core

    cases, refusals = {}, {}
    for name, files in CASES.items():
        root = args.work / name
        v1 = write(root / "v1", files)
        petab1to2(v1, output_dir=root / "ref")
        _core.petab_v1_to_v2(str(v1), str(root / "core"))
        case = compare_files(root / "ref", root / "core")
        issues = v2.lint_problem(v2.Problem.from_yaml(root / "core" / "problem.yaml"))
        case["lint_errors"] = [str(i) for i in issues if i.level > v2.lint.ValidationIssueSeverity.WARNING]
        ref_doc, core_doc = document(_core, root / "ref"), document(_core, root / "core")
        case["core_reader_same_document"] = ref_doc == core_doc
        case["core_reader_refused"] = core_doc.get("refused")
        if name in SAME_OBJECTIVE:
            case["objective"] = objective(_core, root / "v1", root / "core")
        case["pass"] = (not case["differences"] and not case["lint_errors"] and case["core_reader_same_document"]
                        and case.get("objective", {}).get("within", True))
        cases[name] = case
    for name, files in REFUSALS.items():
        root = args.work / name
        v1 = write(root / "v1", files)
        entry = {}
        for engine, run in (("reference", lambda: petab1to2(v1, output_dir=root / "ref")),
                            ("core", lambda: _core.petab_v1_to_v2(str(v1), str(root / "core")))):
            try:
                run()
                entry[engine] = None
            except Exception as e:  # noqa: BLE001
                entry[engine] = f"{type(e).__name__}: {e}".replace(str(root), "<folder>")[:200]
        entry["core_wrote_nothing"] = not (root / "core").exists()
        entry["pass"] = entry["reference"] is not None and entry["core"] is not None and entry["core_wrote_nothing"]
        refusals[name] = entry
    passed = all(c["pass"] for c in [*cases.values(), *refusals.values()])
    result = {"gate": "PW", "petab": petab.__version__, "pandas": pd.__version__, "rel_cell": REL_CELL,
              "rel_objective": REL_OBJECTIVE, "status": "pass" if passed else "fail", "cases": cases,
              "refusals": refusals}
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, c in {**cases, **refusals}.items():
        print(name, "pass" if c["pass"] else "FAIL",
              "" if c["pass"] else json.dumps({k: v for k, v in c.items() if k != "files"})[:900])
    print(result["status"])
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
