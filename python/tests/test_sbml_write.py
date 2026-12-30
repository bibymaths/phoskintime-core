"""``write_sbml`` and ``validate_sbml`` (crate ``pkt-sbml`` through the compiled module), on invented models.

libSBML judges the written files and the validator's ids, in the interpreter ``PKT_LIBSBML_PYTHON`` names (default:
this one); without python-libsbml there those tests skip."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

from phoskintime_core import InvalidError, Model, UnsupportedError, validate_sbml, write_sbml

from conftest import decay_document

PYTHON = os.environ.get("PKT_LIBSBML_PYTHON", sys.executable)


def model_document() -> dict:
    document = decay_document()["model"]
    return dict(document, observables=[], source={})


METADATA = {
    "unit_definitions": {"min": [{"kind": "second", "multiplier": 60}],
                         "per_min": [{"kind": "second", "exponent": -1, "multiplier": 60}]},
    "model": {"name": "invented <decay> & \"co\"", "sbo": "SBO:0000062", "notes": "First.\n\nSecond <b> & more.",
              "annotations": [["bqbiol:hasTaxon", "taxonomy/9606"], ["bqmodel:isDescribedBy", "urn:invented:1"]],
              "creators": [{"family": "Family", "given": "Given", "email": "a@example.org", "organization": "Org"},
                           {"family": "Other", "given": "One"}],
              "created": "2026-01-02T03:04:05Z", "modified": "2026-01-02T03:04:05Z",
              "time_units": "min", "substance_units": "dimensionless", "extent_units": "dimensionless",
              "volume_units": "dimensionless"},
    "elements": {
        "A": {"name": "A form", "sbo": "SBO:0000252", "units": "dimensionless", "notes": "a species",
              "annotations": [["is", "uniprot/P00000"], ["isVersionOf", "hgnc.symbol/XYZ"], ["is", "mod/MOD:00696"]]},
        "r1": {"name": "reaction one", "sbo": "SBO:0000216", "annotations": [["isVersionOf", "go/GO:0006468"]]},
        "k2": {"units": "per_min", "sbo": "SBO:0000009", "distribution": "lognormal(-1.2, 0.25)",
               "distribution_name": "multistart"},
        "kdeg": {"units": "per_min", "distribution": "normal(0.05, 0.01)", "distribution_name": "multistart"},
    },
}

LIBSBML = r"""
import json, sys, libsbml
doc = libsbml.readSBMLFromString(sys.stdin.read())
doc.checkConsistency()
out = {"errors": [[e.getErrorId(), e.getSeverity()] for e in (doc.getError(i) for i in range(doc.getNumErrors()))]}
m = doc.getModel()
if m is not None:
    out["model"] = [m.getName(), m.getSBOTermID(), m.getTimeUnits(), m.getNumUnitDefinitions(), m.isSetNotes()]
    h = m.getModelHistory()
    if h is not None:
        out["creators"] = [[c.getFamilyName(), c.getGivenName(), c.getEmail(), c.getOrganisation()]
                           for c in h.getListCreators()]
    out["terms"] = sorted(t.getResourceURI(k) for e in [m, *m.getListOfSpecies(), *m.getListOfReactions()]
                          for t in e.getCVTerms() or [] for k in range(t.getNumResources()))
    out["distributions"] = {}
    for p in m.getListOfParameters():
        plugin = p.getPlugin("distrib")
        for u in (plugin.getListOfUncertainties() if plugin else []):
            for child in u.getListOfUncertParameters():
                out["distributions"][p.getId()] = [u.getName(), libsbml.formulaToL3String(child.getMath()), p.getUnits()]
print(json.dumps(out))
"""


def libsbml_report(text: str) -> dict:
    run = subprocess.run([PYTHON, "-c", LIBSBML], input=text, capture_output=True, text=True, check=False)
    if "No module named 'libsbml'" in run.stderr:
        pytest.skip("no python-libsbml (set PKT_LIBSBML_PYTHON)")
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


def read_back(text: str) -> dict:
    """The model the Rust reader gives, without what names the text it came from."""
    document = json.loads(Model.from_sbml(text).json)
    document.pop("source")
    return document


def libsbml_errors(report: dict) -> list:
    return [e for e in report["errors"] if e[1] >= 2]


@pytest.mark.parametrize("version", [1, 2])
def test_metadata_is_written_and_changes_no_mathematics(version):
    model = model_document()
    plain = write_sbml(model, version=version)
    full = write_sbml(model, version=version, metadata=METADATA)
    assert read_back(full["text"]) == read_back(plain["text"])
    assert [w for w in full["warnings"] if w["severity"] in ("error", "fatal")] == []
    report = libsbml_report(full["text"])
    assert libsbml_errors(report) == []
    assert report["model"] == ['invented <decay> & "co"', "SBO:0000062", "min", 2, True]
    assert report["creators"] == [["Family", "Given", "a@example.org", "Org"], ["Other", "One", "", ""]]
    assert "https://identifiers.org/uniprot/P00000" in report["terms"]
    assert "urn:invented:1" in report["terms"]
    assert report["distributions"] == {"k2": ["multistart", "lognormal(-1.2, 0.25)", "per_min"],
                                       "kdeg": ["multistart", "normal(0.05, 0.01)", "per_min"]}


def test_without_metadata_the_text_is_the_writers():
    model = model_document()
    plain = write_sbml(model)
    assert write_sbml(model, metadata={})["text"] == plain["text"]
    assert write_sbml(Model.from_json(json.dumps(model)))["text"] == plain["text"]
    assert libsbml_errors(libsbml_report(plain["text"])) == []


def test_the_written_model_simulates_as_the_model():
    model = Model.from_json(json.dumps(model_document()))
    back = Model.from_sbml(write_sbml(model, metadata=METADATA)["text"])
    times = [0.5, 2.0, 8.0]
    a, b = (m.simulate(times, selections=["A", "B"]) for m in (model, back))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_refusals():
    model = model_document()
    for metadata in ({"elements": {"nothing": {"name": "x"}}}, {"elements": {"A": {"distribution": "normal(0, 1)"}}},
                     {"elements": {"k1": {"distribution": "normal(0)"}}}, {"elements": {"k1": {"unit": "min"}}},
                     {"model": {"annotations": [["bqbiol:nope", "x"]]}}, {"elements": {"k1": {"units": "undefined"}}}):
        with pytest.raises(InvalidError):
            write_sbml(model, metadata=metadata)
    with pytest.raises(UnsupportedError):
        write_sbml(model, level=2, version=4, metadata=METADATA)
    assert 'level="2"' in write_sbml(model, level=2, version=4)["text"]


SBML = ('<?xml version="1.0" encoding="UTF-8"?>\n<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" '
        'level="3" version="2"><model>{}</model></sbml>')
COMPARTMENT = '<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>'
K = '<listOfParameters><parameter id="k" value="1" constant="true"/></listOfParameters>'
BROKEN = {
    "duplicate id": SBML.format('<listOfParameters><parameter id="k" constant="true"/>'
                                '<parameter id="k" constant="true"/></listOfParameters>'),
    "species without compartment": SBML.format(
        '<listOfSpecies><species id="s" compartment="nowhere" hasOnlySubstanceUnits="true" boundaryCondition="false" '
        'constant="false"/></listOfSpecies>'),
    "undefined symbol": SBML.format(K + '<listOfInitialAssignments><initialAssignment symbol="k">'
                                    '<math xmlns="http://www.w3.org/1998/Math/MathML"><ci>zz</ci></math>'
                                    '</initialAssignment></listOfInitialAssignments>'),
    "missing attribute": SBML.format('<listOfParameters><parameter id="k"/></listOfParameters>'),
    "assigned constant": SBML.format(K + '<listOfRules><assignmentRule variable="k">'
                                     '<math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math>'
                                     '</assignmentRule></listOfRules>'),
    "bad SBO": SBML.format(COMPARTMENT.replace('size="1"', 'sboTerm="SBO:0000009" size="1"')),
    "not XML": "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml",
}


@pytest.mark.parametrize("name", BROKEN)
def test_the_validator_finds_libsbmls_errors(name):
    # libSBML's checkConsistency leaves the strict unit category off
    found = validate_sbml(BROKEN[name], strict_units=False)
    assert found and all(f["message"] and f["severity"] in ("info", "warning", "error", "fatal") for f in found)
    severity = {"info": 0, "warning": 1, "error": 2, "fatal": 3}
    assert sorted([f["id"], severity[f["severity"]]] for f in found) == sorted(libsbml_report(BROKEN[name])["errors"])


def test_validator_categories():
    text = write_sbml(model_document())["text"]
    assert any(f["category"] == "SBML unit consistency" for f in validate_sbml(text))
    off = validate_sbml(text, units=False, strict_units=False, modeling_practice=False)
    assert not any(f["category"] in ("SBML unit consistency", "Modeling practice") for f in off)
    with pytest.raises(TypeError):
        validate_sbml(text, nothing=True)
