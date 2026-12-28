"""Writes the validator's invented fixtures for the SBO rules (99701, 10701-10718, 99702): one small model per rule and
level/version with an SBO term out of its branch, unknown or obsolete on one element
(`crates/pkt-sbml/tests/fixtures/validate/NNNNN-fail-<tag>.xml`). Every document is made up here; nothing is taken
from a model, a test suite or a specification.

    python3 tools/x3_fixtures_sbo.py [out-dir]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "crates/pkt-sbml/tests/fixtures/validate"
NS = {
    (2, 2): "http://www.sbml.org/sbml/level2/version2", (2, 3): "http://www.sbml.org/sbml/level2/version3",
    (2, 4): "http://www.sbml.org/sbml/level2/version4", (2, 5): "http://www.sbml.org/sbml/level2/version5",
    (3, 1): "http://www.sbml.org/sbml/level3/version1/core", (3, 2): "http://www.sbml.org/sbml/level3/version2/core",
}
MATH = 'xmlns="http://www.w3.org/1998/Math/MathML"'


def sbo(terms, key):
    return f' sboTerm="{terms[key]}"' if key in terms else ""


def doc(lv, **t):
    """A model with every element kind that has an SBO constraint; `t` gives the sboTerm of some of them (keys:
    model, fd, ct, st, c, s, p, ia, rule, cons, rxn, sr, mod, kl, lp, ev, trig, delay, prio, ea)."""
    level, version = lv
    l3 = level == 3
    one = f"<math {MATH}><cn> 1 </cn></math>"
    fd = (f'<functionDefinition id="f"{sbo(t, "fd")}><math {MATH}><lambda><bvar><ci> x </ci></bvar><ci> x </ci>'
          f"</lambda></math></functionDefinition>")
    types = ""
    if level == 2 and version < 5 and ("ct" in t or "st" in t):
        types = (f'<listOfCompartmentTypes><compartmentType id="ct"{sbo(t, "ct")}/></listOfCompartmentTypes>'
                 f'<listOfSpeciesTypes><speciesType id="st"{sbo(t, "st")}/></listOfSpeciesTypes>')
    if l3:
        comp = f'<compartment id="c"{sbo(t, "c")} spatialDimensions="3" size="1" units="litre" constant="true"/>'
        sp = (f'<species id="s"{sbo(t, "s")} compartment="c" initialAmount="1" substanceUnits="mole" '
              f'hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>')
        params = (f'<parameter id="k"{sbo(t, "p")} value="1" units="dimensionless" constant="true"/>'
                  '<parameter id="p" value="1" units="dimensionless" constant="false"/>'
                  '<parameter id="q" value="1" units="dimensionless" constant="false"/>')
        model = (f'<model id="m"{sbo(t, "model")} substanceUnits="mole" timeUnits="second" volumeUnits="litre" '
                 f'extentUnits="mole">')
        sref = f'<speciesReference species="s"{sbo(t, "sr")} stoichiometry="1" constant="true"/>'
        kpar = (f'<listOfLocalParameters><localParameter id="kp"{sbo(t, "lp")} value="0" units="per_second"/>'
                f"</listOfLocalParameters>")
        rate = f"<math {MATH}><apply><times/><ci> kp </ci><ci> s </ci></apply></math>"
        rxn_attrs = ' reversible="false"' + ('' if version > 1 else ' fast="false"')
        ev_attrs = ' useValuesFromTriggerTime="true"'
        trig_attrs = ' initialValue="true" persistent="true"'
        uds = ('<listOfUnitDefinitions><unitDefinition id="per_second"><listOfUnits>'
               '<unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>'
               "</listOfUnitDefinitions>")
    else:
        types_ok = version < 5 and ("ct" in t or "st" in t)
        comp = f'<compartment id="c"{sbo(t, "c")}{" compartmentType=\"ct\"" if types_ok else ""} size="1"/>'
        sp = (f'<species id="s"{sbo(t, "s")}{" speciesType=\"st\"" if types_ok else ""} compartment="c" '
              f'initialAmount="1" hasOnlySubstanceUnits="true"/>')
        params = (f'<parameter id="k"{sbo(t, "p")} value="1" units="dimensionless"/>'
                  '<parameter id="p" value="1" units="dimensionless" constant="false"/>'
                  '<parameter id="q" value="1" units="dimensionless" constant="false"/>')
        model = f'<model id="m"{sbo(t, "model")}>'
        sref = f'<speciesReference species="s"{sbo(t, "sr")}/>'
        kpar = f'<listOfParameters><parameter id="kp"{sbo(t, "lp")} value="0" units="per_second"/></listOfParameters>'
        rate = f"<math {MATH}><apply><times/><ci> kp </ci><ci> s </ci></apply></math>"
        rxn_attrs = ' reversible="false"'
        ev_attrs = ""
        trig_attrs = ""
        uds = ('<listOfUnitDefinitions><unitDefinition id="per_second"><listOfUnits>'
               '<unit kind="second" exponent="-1"/></listOfUnits></unitDefinition></listOfUnitDefinitions>')
    prio = f'<priority{sbo(t, "prio")}>{one}</priority>' if l3 and "prio" in t else ""
    mods = (f'<listOfModifiers><modifierSpeciesReference species="s"{sbo(t, "mod")}/></listOfModifiers>'
            if "mod" in t else "")
    parts = [
        f"<listOfFunctionDefinitions>{fd}</listOfFunctionDefinitions>",
        uds,
        types,
        f"<listOfCompartments>{comp}</listOfCompartments>",
        f"<listOfSpecies>{sp}</listOfSpecies>",
        f"<listOfParameters>{params}</listOfParameters>",
        f'<listOfInitialAssignments><initialAssignment symbol="q"{sbo(t, "ia")}>{one}</initialAssignment>'
        "</listOfInitialAssignments>",
        f'<listOfRules><assignmentRule variable="p"{sbo(t, "rule")}>{one}</assignmentRule></listOfRules>',
        f"<listOfConstraints><constraint{sbo(t, 'cons')}><math {MATH}><true/></math></constraint></listOfConstraints>",
        f'<listOfReactions><reaction id="r"{sbo(t, "rxn")}{rxn_attrs}><listOfReactants>{sref}</listOfReactants>'
        f'{mods}<kineticLaw{sbo(t, "kl")}>{rate}{kpar}</kineticLaw></reaction></listOfReactions>',
        f'<listOfEvents><event id="e"{sbo(t, "ev")}{ev_attrs}><trigger{sbo(t, "trig")}{trig_attrs}><math {MATH}>'
        f'<apply><gt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol>'
        f'<cn> 1 </cn></apply></math></trigger><delay{sbo(t, "delay")}>{one}</delay>{prio}'
        f'<listOfEventAssignments><eventAssignment variable="q"{sbo(t, "ea")}>{one}</eventAssignment>'
        "</listOfEventAssignments></event></listOfEvents>",
    ]
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<!-- Invented test document for the core\'s validator. -->\n'
            f'<sbml xmlns="{NS[lv]}" level="{level}" version="{version}">\n  {model}\n    '
            + "\n    ".join(p for p in parts if p) + "\n  </model>\n</sbml>\n")


L2V2, L2V3, L2V4, L2V5, L3V1, L3V2 = (2, 2), (2, 3), (2, 4), (2, 5), (3, 1), (3, 2)
# terms by branch (from the shipped SBO release): 4 modelling framework, 64 mathematical expression, 1 rate law,
# 2 quantitative parameter, 10 reactant, 11 product, 19 modifier, 231 occurring entity, 240 material entity,
# 290 physical compartment (a material entity), 5 obsolete, 9999 not a term
MATHX, MATERIAL, FRAMEWORK, OCCURRING = "SBO:0000064", "SBO:0000290", "SBO:0000004", "SBO:0000231"
F = {
    "10701-fail-01": doc(L3V2, model=MATHX),
    "10701-fail-l2v2": doc(L2V2, model=OCCURRING),
    "10701-fail-l2v5": doc(L2V5, model=FRAMEWORK),
    "10702-fail-01": doc(L3V2, fd=MATERIAL),
    "10703-fail-01": doc(L3V2, p=MATHX),
    "10703-fail-l2v4": doc(L2V4, lp=MATHX),  # a kinetic law's parameter in Level 2
    "10704-fail-01": doc(L3V2, ia=MATERIAL),
    "10705-fail-01": doc(L3V2, rule=MATERIAL),
    "10706-fail-01": doc(L3V2, cons=MATERIAL),
    "10707-fail-01": doc(L3V2, rxn=MATHX),
    "10707-fail-l2v2": doc(L2V2, rxn=MATHX),
    "10708-fail-01": doc(L3V2, sr="SBO:0000019", mod=MATHX),  # a reactant with a modifier's term, a modifier's
    "10708-fail-modifier": doc(L3V2, mod="SBO:0000015"),  # a modifier with a reactant's term (substrate)
    "10709-fail-01": doc(L3V2, kl=MATHX),
    "10710-fail-01": doc(L3V2, ev=MATHX),
    "10711-fail-01": doc(L3V2, ea=MATERIAL),
    "10712-fail-01": doc(L3V2, c=MATHX),
    "10712-fail-l2v3": doc(L2V3, c=MATHX),
    "10713-fail-01": doc(L3V2, s=MATHX),
    "10714-fail-l2v3": doc(L2V3, ct=MATHX, st="SBO:0000240"),
    "10714-fail-l2v4": doc(L2V4, ct=MATHX, st="SBO:0000240"),
    "10715-fail-l2v4": doc(L2V4, ct="SBO:0000240", st=MATHX),
    "10716-fail-01": doc(L3V2, trig=MATERIAL, prio=MATERIAL),  # a priority's term is not checked
    "10717-fail-01": doc(L3V2, delay=MATERIAL),
    "10718-fail-01": doc(L3V2, lp=MATHX),
    "99701-fail-01": doc(L3V2, p="SBO:0009999", rule=MATERIAL),  # only the 99701 is reported
    "99701-fail-l2v4": doc(L2V4, rule="SBO:0009999"),
    "99702-fail-01": doc(L3V2, ia="SBO:0000005"),
    "99702-fail-modifier": doc(L3V2, mod="SBO:0000005"),
    "99702-fail-l3v1": doc(L3V1, model="SBO:0000005"),
}

# a document's own term must be a modelling framework (libSBML checks it while reading <sbml>)
F["10719-fail-01"] = doc(L3V2).replace('level="3" version="2">', 'level="3" version="2" sboTerm="SBO:0000064">', 1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in F.items():
        (OUT / f"{name}.xml").write_text(text)
    print(f"{len(F)} fixtures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
