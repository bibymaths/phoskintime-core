"""Writes the validator's invented fixtures: one small broken SBML Level 3 Version 2 document per rule
(`crates/pkt-sbml/tests/fixtures/validate/NNNNN-fail-01.xml`, with `NAME.options.json` where the rule needs categories
off). Every document is made up here; nothing is taken from a model, a test suite or a specification.

    python3 tools/x3_fixtures.py [out-dir]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "crates/pkt-sbml/tests/fixtures/validate"
# rules libSBML reaches only with other categories off (libSBML's category keys)
OPTIONS = {"20701": {"LIBSBML_CAT_IDENTIFIER_CONSISTENCY": False}}
NS = "http://www.sbml.org/sbml/level3/version2/core"
MU = 'substanceUnits="mole" timeUnits="second" volumeUnits="litre" areaUnits="area" lengthUnits="metre" extentUnits="mole"'
AREA = '<unitDefinition id="area"><listOfUnits><unit kind="metre" exponent="2" scale="0" multiplier="1"/></listOfUnits></unitDefinition>'


def math(x):
    return f'<math xmlns="http://www.w3.org/1998/Math/MathML">{x}</math>'


def ci(x):
    return f"<ci> {x} </ci>"


def doc(body, model_attrs=MU, uds=""):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<!-- Invented test document for the core\'s validator. -->\n'
            f'<sbml xmlns="{NS}" level="3" version="2">\n  <model id="m" {model_attrs}>\n'
            f'    <listOfUnitDefinitions>{AREA}{uds}</listOfUnitDefinitions>\n{body}\n  </model>\n</sbml>\n')


C = '<listOfCompartments><compartment id="c" spatialDimensions="3" size="1" units="litre" constant="{k}"/></listOfCompartments>'
S = ('<listOfSpecies><species id="s" compartment="c" initialAmount="1" substanceUnits="mole" '
     'hasOnlySubstanceUnits="true" boundaryCondition="{b}" constant="false"/></listOfSpecies>')
P = ('<listOfParameters><parameter id="t" value="1" units="second" constant="true"/>'
     '<parameter id="q" value="1" units="mole" constant="false"/>{extra}</listOfParameters>')


def base(cconst="true", sb="true", extra=""):
    return C.format(k=cconst) + S.format(b=sb) + P.format(extra=extra)


def rxn(kl, sr_id="", sr_const="true"):
    ida = f' id="{sr_id}"' if sr_id else ""
    return (f'<listOfReactions><reaction id="r" reversible="false"><listOfReactants>'
            f'<speciesReference{ida} species="s" stoichiometry="1" constant="{sr_const}"/></listOfReactants>'
            f'<kineticLaw>{math(kl)}</kineticLaw></reaction></listOfReactions>')


def rules(kind, var, m):
    return f'<listOfRules><{kind} variable="{var}">{math(m)}</{kind}></listOfRules>'


def ia(var, m):
    return f'<listOfInitialAssignments><initialAssignment symbol="{var}">{math(m)}</initialAssignment></listOfInitialAssignments>'


def event(ea_var=None, ea=None, delay=None, prio=None):
    d = f"<delay>{math(delay)}</delay>" if delay else ""
    p = f"<priority>{math(prio)}</priority>" if prio else ""
    e = (f'<listOfEventAssignments><eventAssignment variable="{ea_var}">{math(ea)}</eventAssignment>'
         f'</listOfEventAssignments>') if ea_var else ""
    trig = math("<apply><gt/><csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\"> time </csymbol><ci> t </ci></apply>")
    return (f'<listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger initialValue="true" '
            f'persistent="true">{trig}</trigger>{p}{d}{e}</event></listOfEvents>')


F = {}
F["10501"] = doc(base(extra='<parameter id="u" value="1" units="second" constant="false"/>') + rules("assignmentRule", "u", f"<apply><plus/>{ci('t')}{ci('q')}</apply>"))
F["10503"] = doc(C.format(k="true") + '<listOfSpecies><species id="s" compartment="c" initialAmount="1" substanceUnits="mole" hasOnlySubstanceUnits="true" boundaryCondition="true" constant="false"/></listOfSpecies>'
                 + '<listOfParameters><parameter id="k1" value="1" units="mps" constant="true"/><parameter id="k2" value="1" units="mole" constant="true"/></listOfParameters>'
                 + '<listOfReactions><reaction id="r1" reversible="false"><listOfReactants><speciesReference species="s" stoichiometry="1" constant="true"/></listOfReactants>'
                 + f'<kineticLaw>{math(ci("k1"))}</kineticLaw></reaction><reaction id="r2" reversible="false"><listOfProducts><speciesReference species="s" stoichiometry="1" constant="true"/></listOfProducts>'
                 + f'<kineticLaw>{math(ci("k2"))}</kineticLaw></reaction></listOfReactions>',
                 uds='<unitDefinition id="mps"><listOfUnits><unit kind="mole" exponent="1" scale="0" multiplier="1"/><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>')
F["10511"] = doc(base(cconst="false") + rules("assignmentRule", "c", ci("t")))
F["10512"] = doc(base() + rules("assignmentRule", "s", ci("t")))
F["10513"] = doc(base() + rules("assignmentRule", "q", ci("t")))
F["10514"] = doc(base() + rules("assignmentRule", "sr", ci("t")) + rxn(f"<apply><divide/>{ci('q')}{ci('t')}</apply>", "sr", "false"))
F["10521"] = doc(base() + ia("c", ci("t")))
F["10522"] = doc(base() + ia("s", ci("t")))
F["10523"] = doc(base() + ia("q", ci("t")))
F["10524"] = doc(base() + ia("sr", ci("t")) + rxn(f"<apply><divide/>{ci('q')}{ci('t')}</apply>", "sr"))
F["10531"] = doc(base(cconst="false") + rules("rateRule", "c", ci("t")))
F["10532"] = doc(base() + rules("rateRule", "s", ci("t")))
F["10533"] = doc(base() + rules("rateRule", "q", ci("t")))
F["10534"] = doc(base() + rules("rateRule", "sr", ci("t")) + rxn(f"<apply><divide/>{ci('q')}{ci('t')}</apply>", "sr", "false"))
F["10541"] = doc(base(sb="false") + rxn(ci("t")))
F["10542"] = doc(C.format(k="true") + '<listOfSpecies><species id="s" compartment="c" initialAmount="1" substanceUnits="mole" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false" conversionFactor="cf"/></listOfSpecies>'
                 + P.format(extra='<parameter id="cf" value="2" units="second" constant="true"/>') + rxn(f"<apply><divide/>{ci('q')}{ci('t')}</apply>"))
F["10551"] = doc(base() + event("q", ci("q"), delay=ci("q")))
F["10561"] = doc(base(cconst="false") + event("c", ci("t")))
F["10562"] = doc(base() + event("s", ci("t")))
F["10563"] = doc(base() + event("q", ci("t")))
F["10564"] = doc(base() + event("sr", ci("t")) + rxn(f"<apply><divide/>{ci('q')}{ci('t')}</apply>", "sr", "false"))
F["10565"] = doc(base() + event("q", ci("q"), prio=ci("t")))
F["20217"] = doc(base(), MU.replace('timeUnits="second"', 'timeUnits="mole"'))
F["20218"] = doc(base(), MU.replace('volumeUnits="litre"', 'volumeUnits="second"'))
F["20219"] = doc(base(), MU.replace('areaUnits="area"', 'areaUnits="second"'))
F["20220"] = doc(base(), MU.replace('lengthUnits="metre"', 'lengthUnits="second"'))
F["20221"] = doc(base(), MU.replace('extentUnits="mole"', 'extentUnits="second"'))
F["20233"] = doc(base(), MU.replace('substanceUnits="mole"', 'substanceUnits="second"'))
for r, dims in (("20507", 1), ("20508", 2), ("20509", 3)):
    F[r] = doc(f'<listOfCompartments><compartment id="c" spatialDimensions="{dims}" size="1" units="second" constant="true"/></listOfCompartments>' + S.format(b="true") + P.format(extra=""))
for r, dims, attr in (("20511", 1, 'lengthUnits="metre"'), ("20512", 2, 'areaUnits="area"'), ("20513", 3, 'volumeUnits="litre"')):
    F[r] = doc(f'<listOfCompartments><compartment id="c" spatialDimensions="{dims}" size="1" constant="true"/></listOfCompartments>' + S.format(b="true") + P.format(extra=""), MU.replace(attr, ""))
F["20518"] = doc('<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>' + S.format(b="true") + P.format(extra=""))
F["20608"] = doc(C.format(k="true") + S.format(b="true").replace('substanceUnits="mole"', 'substanceUnits="second"') + P.format(extra=""))
F["20616"] = doc(C.format(k="true") + S.format(b="true").replace(' substanceUnits="mole"', "") + P.format(extra=""), MU.replace('substanceUnits="mole" ', ""))
F["20702"] = doc(base(extra='<parameter id="x" value="1" constant="true"/>'))
F["99505"] = doc(base(extra='<parameter id="x" value="1" constant="true"/><parameter id="u" value="1" units="mole" constant="false"/>') + rules("assignmentRule", "u", f"<apply><times/>{ci('x')}{ci('q')}</apply>"))
F["99506"] = doc(base(extra='<parameter id="u" value="1" units="mole" constant="false"/>') + rules("assignmentRule", "u", ci("q")), MU.replace('timeUnits="second" ', ""))
F["20701"] = doc(base(extra='<parameter id="x" value="1" units="nounit" constant="true"/>'))
F["99507"] = doc(base(sb="false") + rxn(f"<apply><divide/>{ci('q')}{ci('t')}</apply>"), MU.replace(' extentUnits="mole"', ""))
F["99508"] = F["20513"]
F["99509"] = doc(base() + '<listOfInitialAssignments><initialAssignment symbol="q"/></listOfInitialAssignments>')

# identifier consistency
F["10301"] = doc(base(extra='<parameter id="c" value="1" units="second" constant="true"/>'))
F["10302"] = doc(base(), uds='<unitDefinition id="area"><listOfUnits><unit kind="metre" exponent="2" scale="0" multiplier="1"/></listOfUnits></unitDefinition>')
F["10303"] = doc(base(sb="false") + rxn(ci("t")).replace("<kineticLaw>", '<kineticLaw><listOfLocalParameters><localParameter id="k" value="1" units="second"/><localParameter id="k" value="2" units="second"/></listOfLocalParameters>').replace("<math", "<math", 1))
F["10304"] = doc(base(extra='<parameter id="u" value="1" units="mole" constant="false"/>') + '<listOfRules>' + f'<assignmentRule variable="u">{math(ci("q"))}</assignmentRule><rateRule variable="u">{math(ci("q"))}</rateRule></listOfRules>')
F["10305"] = doc(base(extra='<parameter id="u" value="1" units="mole" constant="false"/>') + event("u", ci("q")).replace("</listOfEventAssignments>", f'<eventAssignment variable="u">{math(ci("q"))}</eventAssignment></listOfEventAssignments>'))
F["10306"] = doc(base(extra='<parameter id="u" value="1" units="mole" constant="false"/>') + rules("assignmentRule", "u", ci("q")) + event("u", ci("q")))
F["10307"] = doc(base().replace('<parameter id="t"', '<parameter metaid="x1" id="t"').replace('<parameter id="q"', '<parameter metaid="x1" id="q"'))
F["10313"] = doc(base(extra='<parameter id="x" value="1" units="nounit" constant="true"/>'))

for r, text in F.items():
    (OUT / f"{r}-fail-01.xml").write_text(text)
    if r in OPTIONS:
        (OUT / f"{r}-fail-01.options.json").write_text(json.dumps(OPTIONS[r]) + "\n")
print(len(F), "fixtures")
