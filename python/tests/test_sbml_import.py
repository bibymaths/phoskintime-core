"""``sbml_import.from_sbml`` where an ``initialAssignment`` sets a compartment's size: the size attribute is not the
size, so every conversion between amounts and concentrations reads the compartment's symbol. Expected values worked
out by hand for the invented document the Rust reader's tests use (crates/pkt-sbml/tests/fixtures/model_c.xml:
c = v0/50 = 2, not its attribute 5.4; e = 10, no attribute; d = 4). Needs python-libsbml, not the compiled module."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("libsbml")

from phoskintime_core.sbml_import import Unsupported, from_sbml  # noqa: E402

DOC = Path(__file__).resolve().parents[2] / "crates" / "pkt-sbml" / "tests" / "fixtures" / "model_c.xml"
RATE = ["*", "c", "k", "S"]


def test_initial_values_use_the_size_at_the_start():
    m = from_sbml(DOC)
    assert [(c["id"], c["value"]) for c in m["constants"]] == \
        [("c", 5.4), ("d", 4.0), ("e", None), ("v0", 100.0), ("k", 0.5), ("B", None)]
    assert m["discrete"] == [{"id": "Z", "value": None}]
    assert [(s["id"], s["initial"]) for s in m["states"]] == \
        [("S", None), ("P", 1.5), ("Q", None), ("W", 2.0), ("U", None), ("X", None), ("R", None)]
    assert [(a["target"], a["math"]) for a in m["initial_assignments"]] == [
        ("c", ["/", "v0", 50.0]), ("e", 10.0), ("X", 9.0), ("S", ["/", 1.0, "c"]), ("Q", ["*", 3.0, "c"]),
        ("U", ["/", 5.0, "e"]), ("B", ["/", 4.0, "c"]), ("R", ["/", 6.0, "c"]), ("Z", ["/", 2.0, "c"])]


def test_reactions_divide_by_the_compartment_symbol():
    m = from_sbml(DOC)
    assert m["reactions"] == [
        {"id": "r1", "rate": RATE, "stoichiometry": [["W", 0.25], ["Q", 1.0]]},
        {"id": "r1__per_c_", "rate": ["/", RATE, "c"], "stoichiometry": [["S", -1.0], ["P", 1.0]]},
        {"id": "r1__per_e", "rate": ["/", RATE, "e"], "stoichiometry": [["U", 2.0]]},
        {"id": "r1__per_c", "rate": ["*", "k", "W"], "stoichiometry": [["W", -0.25]]}]
    assert m["rate_rules"] == [{"target": "R", "math": "k"}]


@pytest.mark.parametrize("case", ["sized_compartment_species_in_condition",
                                  "sized_compartment_species_in_parameters"])
def test_a_petab_value_for_a_species_derived_from_such_a_size_is_refused(case, tmp_path):
    pytest.importorskip("yaml")
    from phoskintime_core.petab_import import from_petab

    cases = json.loads((DOC.parent / "petab_refused.json").read_text())
    folder = tmp_path / case
    folder.mkdir()
    for name, text in next(c for c in cases if c["name"] == case)["files"].items():
        (folder / name).write_text(text)
    with pytest.raises(Unsupported, match="sized by an initial"):
        from_petab(str(folder))


#: what the Rust writer records for a steady-state start (docs/SBML_STEADY_STATE.md): A <-> B at rest, A + B = 4; the
#: assignment that sets B is in the annotation only
AT_REST = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
<model id="rest">
<annotation>
<steadyState xmlns="urn:phoskintime-core:steady-state:1" tHold="0.0" tol="1e-10">
<guess symbol="A" value="4.0"/>
<guess symbol="B"/>
<initialAssignment symbol="B" index="0" math="[&quot;*&quot;,0.0,&quot;A&quot;]"/>
</steadyState>
</annotation>
<listOfCompartments><compartment id="c" spatialDimensions="3" size="1" constant="true"/></listOfCompartments>
<listOfSpecies>
<species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
<species id="B" compartment="c" initialAmount="3" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
</listOfSpecies>
<listOfRules>
<rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><ci>B</ci><ci>A</ci></apply></math></rateRule>
<rateRule variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><ci>A</ci><ci>B</ci></apply></math></rateRule>
</listOfRules>
</model>
</sbml>
"""


def test_a_steady_state_start_is_read_from_its_annotation():
    m = from_sbml(AT_REST)
    assert m["steady_state"] == {"t_hold": 0.0, "tol": 1e-10}
    assert [(s["id"], s["initial"]) for s in m["states"]] == [("A", 4.0), ("B", None)]
    assert m["initial_assignments"] == [{"target": "B", "math": ["*", 0.0, "A"]}]
    plain = from_sbml(AT_REST.replace("urn:phoskintime-core:steady-state:1", "urn:other"))
    assert "steady_state" not in plain and [s["initial"] for s in plain["states"]] == [1.0, 3.0]
