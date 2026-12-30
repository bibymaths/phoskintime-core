"""``petab_import.from_petab`` on an invented PEtab v1 problem (nothing from data/): a noise formula of estimated
parameters is kept, and the placeholders of the observable and noise formulas become core terms (one value: in the
formula; values per condition: a constant of the model that each condition sets); what those forms do not cover is
refused by name. Needs python-libsbml and PyYAML (the exporter side), not the compiled module."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

pytest.importorskip("libsbml")
pytest.importorskip("yaml")

from phoskintime_core.petab_import import from_petab  # noqa: E402
from phoskintime_core.sbml_import import Unsupported  # noqa: E402

SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="decay">
    <listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="cell" initialConcentration="2" hasOnlySubstanceUnits="false"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.5" constant="true"/>
      <parameter id="u" value="0" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r" reversible="false" fast="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""

OBSERVABLES = [
    # placeholders: the scale per condition, the noise per condition
    {"observableId": "oa", "observableFormula": "observableParameter1_oa * A", "observableTransformation": "lin",
     "noiseFormula": "noiseParameter1_oa", "noiseDistribution": "normal"},
    # a noise of an estimated parameter (ln σ)
    {"observableId": "ob", "observableFormula": "A", "observableTransformation": "log",
     "noiseFormula": "exp(ln_s)", "noiseDistribution": "normal"},
    # one noise placeholder, the same parameter in every row
    {"observableId": "oc", "observableFormula": "A", "observableTransformation": "lin",
     "noiseFormula": "noiseParameter1_oc + 0.1", "noiseDistribution": "normal"},
]

PARAMETERS = [
    {"parameterId": "k", "parameterScale": "log", "lowerBound": 0.01, "upperBound": 10, "nominalValue": 0.5,
     "estimate": 1},
    {"parameterId": "ln_s", "parameterScale": "lin", "lowerBound": -5, "upperBound": 1, "nominalValue": -2,
     "estimate": 1, "objectivePriorType": "normal", "objectivePriorParameters": "-2;1"},
    {"parameterId": "s_c", "parameterScale": "log", "lowerBound": 0.01, "upperBound": 1, "nominalValue": 0.2,
     "estimate": 1},
]


def measurements(oa_obs=("2", "3"), oa_noise=("0.5", "0.7"), oc_noise="s_c") -> list[dict]:
    rows = []
    for c, op, nz in (("c1", oa_obs[0], oa_noise[0]), ("c2", oa_obs[1], oa_noise[1])):
        for t in (1.0, 2.0):
            rows.append({"observableId": "oa", "simulationConditionId": c, "time": t, "measurement": 1.0 + t,
                         "observableParameters": op, "noiseParameters": nz})
            rows.append({"observableId": "ob", "simulationConditionId": c, "time": t, "measurement": 0.5 * t,
                         "observableParameters": "", "noiseParameters": ""})
            rows.append({"observableId": "oc", "simulationConditionId": c, "time": t, "measurement": 0.3 * t,
                         "observableParameters": "", "noiseParameters": oc_noise})
    return rows


def write(folder: Path, meas: list[dict], observables=OBSERVABLES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.xml").write_text(SBML)

    def table(name, rows):
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(folder / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, cols, delimiter="\t")
            w.writeheader()
            w.writerows(rows)

    table("observables.tsv", observables)
    table("parameters.tsv", PARAMETERS)
    table("measurements.tsv", meas)
    table("conditions.tsv", [{"conditionId": "c1", "u": 0.0}, {"conditionId": "c2", "u": 1.0}])
    (folder / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n")
    return folder


def test_placeholders_and_estimated_noise(tmp_path):
    doc = from_petab(write(tmp_path / "p", measurements()))
    obs = {o["id"]: o for o in doc["model"]["observables"]}
    # values per condition: constants of the model, set by each condition
    assert obs["oa"]["math"] == ["*", "observableParameter1_oa", "A"]
    assert obs["oa"]["noise"] == "noiseParameter1_oa"
    consts = {c["id"]: c["value"] for c in doc["model"]["constants"]}
    assert consts["observableParameter1_oa"] == 2.0 and consts["noiseParameter1_oa"] == 0.5
    conds = {c["id"]: c["constants"] for c in doc["conditions"]}
    assert conds["c1"] == {"u": 0.0, "observableParameter1_oa": 2.0, "noiseParameter1_oa": 0.5}
    assert conds["c2"] == {"u": 1.0, "observableParameter1_oa": 3.0, "noiseParameter1_oa": 0.7}
    # the noise of an estimated parameter, as written
    assert obs["ob"]["noise"] == ["exp", "ln_s"]
    # one value in every row (a parameter): put in the formula, no constant
    assert obs["oc"]["noise"] == ["+", "s_c", 0.1]
    assert "noiseParameter1_oc" not in consts
    assert [m["condition"] for m in doc["measurements"][:3]] == ["c1"] * 3


def test_one_number_in_every_row_goes_into_the_formula(tmp_path):
    doc = from_petab(write(tmp_path / "p", measurements(oa_obs=("2", "2"), oa_noise=("0.5", "0.5"))))
    obs = {o["id"]: o for o in doc["model"]["observables"]}
    assert obs["oa"]["math"] == ["*", 2.0, "A"]
    assert obs["oa"]["noise"] == 0.5
    assert not any(c["id"].endswith("Parameter1_oa") for c in doc["model"]["constants"])


@pytest.mark.parametrize("change, feature", [
    # too many values for the placeholders
    (lambda rows: rows[0].update(observableParameters="2;3"), "observableParameters for 1 placeholders"),
    # a value that is neither a number nor a parameter
    (lambda rows: rows[2].update(noiseParameters="nope"), "neither a number nor a parameter"),
    # a value that is not finite
    (lambda rows: rows[0].update(noiseParameters="inf"), "not finite"),
])
def test_refused_by_name(tmp_path, change, feature):
    rows = measurements()
    change(rows)
    with pytest.raises(Unsupported, match=feature):
        from_petab(write(tmp_path / "p", rows))


@pytest.mark.parametrize("row, value", [
    # values that differ within one condition
    (0, "0.9"),
    # parameters that differ between rows
    (2, "k"),
])
def test_values_one_observable_cannot_hold_split_it(tmp_path, row, value):
    rows = measurements()
    rows[row]["noiseParameters"] = value
    oid = rows[row]["observableId"]
    doc = from_petab(write(tmp_path / "p", rows))
    obs = {o["id"]: o for o in doc["model"]["observables"]}
    assert oid not in obs and {f"{oid}__1", f"{oid}__2"} <= set(obs)
    # every measurement names an observable of the model; a split one's noise is that of its row
    for given, m in zip(rows, doc["measurements"]):
        noise = obs[m["observable"]]["noise"]
        if given["observableId"] == oid:
            value = given["noiseParameters"]
            assert noise == (float(value) if oid == "oa" else ["+", value, 0.1])


def test_placeholder_of_another_observable_is_refused(tmp_path):
    observables = [dict(o) for o in OBSERVABLES]
    observables[2]["noiseFormula"] = "noiseParameter1_oa"
    with pytest.raises(Unsupported, match="of another observable"):
        from_petab(write(tmp_path / "p", measurements(), observables))


FUNCTIONS_L3V2 = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="fdef">
    <listOfFunctionDefinitions>
      <functionDefinition id="hill"><math xmlns="http://www.w3.org/1998/Math/MathML">
        <lambda><bvar><ci>x</ci></bvar><bvar><ci>n</ci></bvar>
          <apply><divide/><apply><power/><ci>x</ci><ci>n</ci></apply>
            <apply><plus/><cn>1</cn><apply><power/><ci>x</ci><ci>n</ci></apply></apply></apply></lambda></math>
      </functionDefinition>
    </listOfFunctionDefinitions>
    <listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="cell" initialConcentration="2" hasOnlySubstanceUnits="false"
      boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfParameters><parameter id="k" value="0.5" constant="true"/></listOfParameters>
    <listOfReactions><reaction id="r" reversible="false">
      <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
      <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
        <apply><times/><ci>k</ci><apply><ci>hill</ci><ci>A</ci><cn>2</cn></apply>
          <apply><max/><ci>A</ci><cn>0</cn></apply></apply></math></kineticLaw>
    </reaction></listOfReactions>
  </model>
</sbml>
"""


def test_function_definitions_are_inlined_and_level3_version2_is_read():
    """A call of a function definition is inlined (it was refused as an unknown function: the expression reader
    held its own empty dict), and a Level 3 Version 2 document is read (libsbml's l3v2extendedmath plugin, which
    every Version 2 document enables, is no package that a model requires)."""
    from phoskintime_core.sbml_import import from_sbml

    m = from_sbml(FUNCTIONS_L3V2)
    rate = m["reactions"][0]["rate"]
    hill = ["/", ["pow", "A", 2.0], ["+", 1.0, ["pow", "A", 2.0]]]
    assert rate == ["*", "k", hill, ["max", "A", 0.0]]


def test_a_formula_with_a_non_ascii_character_is_refused():
    # libsbml reads 'a \u2013 b' as 'a' (it stops at the character); the exporter refuses it by name
    pytest.importorskip("libsbml")
    from phoskintime_core.petab_import import _formula

    for text in ("a \u2013 b", "x\u00e9", "a+\u00b5"):
        with pytest.raises(Unsupported, match="non-ASCII"):
            _formula(text, "observable o")


def test_a_condition_names_parameters_and_sets_a_species(tmp_path):
    d = write(tmp_path / "p", measurements())
    (d / "conditions.tsv").write_text("conditionId\tu\tA\nc1\ts_c\t4\nc2\t1\t\n")
    doc = from_petab(d)
    consts = {c["id"]: c["value"] for c in doc["model"]["constants"]}
    assert "u" not in consts and consts["u__cond"] == 0.0 and consts["u__cond_is_s_c"] == 0.0
    assert {"target": "u", "math": ["+", "u__cond", ["*", "u__cond_is_s_c", "s_c"]]} in doc["model"]["assignments"]
    assert {"target": "A", "math": ["piecewise", "A__cond", ["eq", "A__cond_set", 1.0], 2.0]} \
        in doc["model"]["initial_assignments"]
    conds = {c["id"]: c["constants"] for c in doc["conditions"]}
    assert conds["c1"]["u__cond_is_s_c"] == 1.0 and conds["c1"]["A__cond"] == 4.0 and conds["c1"]["A__cond_set"] == 1.0
    assert conds["c2"]["u__cond"] == 1.0 and "A__cond_set" not in conds["c2"]
