"""Writes the validator's invented fixtures for the MathML consistency rules (102xx): small broken SBML documents,
one or more per rule and level/version (`crates/pkt-sbml/tests/fixtures/validate/NNNNN-fail-<tag>.xml`, with
`NAME.options.json` where libSBML reaches the rule only with a category off). Every document is made up here;
nothing is taken from a model, a test suite or a specification.

    python3 tools/x3_fixtures_math.py [out-dir]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "crates/pkt-sbml/tests/fixtures/validate"
NS = {
    (2, 1): "http://www.sbml.org/sbml/level2", (2, 2): "http://www.sbml.org/sbml/level2/version2",
    (2, 3): "http://www.sbml.org/sbml/level2/version3", (2, 4): "http://www.sbml.org/sbml/level2/version4",
    (2, 5): "http://www.sbml.org/sbml/level2/version5", (3, 1): "http://www.sbml.org/sbml/level3/version1/core",
    (3, 2): "http://www.sbml.org/sbml/level3/version2/core",
}
TIME = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol>'
RATE_OF = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf"> rateOf </csymbol>'


def math(x):
    return f'<math xmlns="http://www.w3.org/1998/Math/MathML">{x}</math>'


def ci(x):
    return f"<ci> {x} </ci>"


def cn(x, units=None):
    u = f' sbml:units="{units}"' if units else ""
    return f"<cn{u}> {x} </cn>"


def ap(op, *args):
    head = op if op.startswith("<") else f"<{op}/>"
    return f"<apply>{head}{''.join(args)}</apply>"


def pw(*pieces, otherwise=None):
    out = "".join(f"<piece>{v}{c}</piece>" for v, c in pieces)
    if otherwise is not None:
        out += f"<otherwise>{otherwise}</otherwise>"
    return f"<piecewise>{out}</piecewise>"


def lam(args, body):
    return "<lambda>" + "".join(f"<bvar>{ci(a)}</bvar>" for a in args) + body + "</lambda>"


def doc(lv, body, extra_params="", comps=None, species="", fds="", rxns="", uds=""):
    """A model with compartment c, parameter p (set by the rules in `body`) and k (constant)."""
    level, version = lv
    sbml_ns = f' xmlns:sbml="{NS[lv]}"' if level == 3 else ""
    if level == 3:
        comp = comps or '<compartment id="c" spatialDimensions="3" size="1" units="litre" constant="true"/>'
        params = ('<parameter id="p" value="1" units="dimensionless" constant="false"/>'
                  '<parameter id="k" value="1" units="dimensionless" constant="true"/>')
        model = '<model id="m" substanceUnits="mole" timeUnits="second" volumeUnits="litre" extentUnits="mole">'
    else:
        comp = comps or '<compartment id="c" size="1"/>'
        params = '<parameter id="p" value="1" units="dimensionless" constant="false"/><parameter id="k" value="1" units="dimensionless"/>'
        model = '<model id="m">'
    parts = [
        f"<listOfFunctionDefinitions>{fds}</listOfFunctionDefinitions>" if fds else "",
        f"<listOfUnitDefinitions>{uds}</listOfUnitDefinitions>" if uds else "",
        f"<listOfCompartments>{comp}</listOfCompartments>",
        f"<listOfSpecies>{species}</listOfSpecies>" if species else "",
        f"<listOfParameters>{params}{extra_params}</listOfParameters>",
        body,
        rxns,
    ]
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<!-- Invented test document for the core\'s validator. -->\n'
            f'<sbml xmlns="{NS[lv]}"{sbml_ns} level="{level}" version="{version}">\n  {model}\n    '
            + "\n    ".join(p for p in parts if p) + "\n  </model>\n</sbml>\n")


def ar(var, m):
    return f'<assignmentRule variable="{var}">{math(m)}</assignmentRule>'


def rules(*rs):
    return "<listOfRules>" + "".join(rs) + "</listOfRules>"


def fd(fid, m):
    return f'<functionDefinition id="{fid}">{math(m)}</functionDefinition>'


L2V4, L3V2 = (2, 4), (3, 2)
F = {}
OPTIONS = {}
F["10208-fail-01"] = doc(L3V2, rules(ar("p", lam(["x"], ci("x")))))
F["10208-fail-l2v2"] = doc((2, 2), rules(ar("p", lam(["x"], ci("x")))))
F["10209-fail-01"] = doc(L2V4, rules(ar("p", pw((cn(1), ap("and", "<true/>", cn(1))), otherwise=cn(0)))))
F["10209-fail-l3v1"] = doc((3, 1), rules(ar("p", pw((cn(1), ap("not", cn(1))), otherwise=cn(0)))))
F["10210-fail-01"] = doc(L2V4, rules(ar("p", pw((cn(1), ap("gt", ap("plus", "<true/>", cn(1)), cn(0))), otherwise=cn(0)))))
F["10211-fail-01"] = doc(L2V4, rules(ar("p", pw((cn(1), ap("eq", cn(1), "<true/>")), otherwise=cn(0)))))
F["10212-fail-01"] = doc(L2V4, rules(ar("p", pw((cn(1), "<true/>"), otherwise="<false/>"))))
F["10213-fail-01"] = doc(L2V4, rules(ar("p", pw((cn(1), cn(1)), otherwise=cn(0)))))
# libSBML's general checks report 10214 too and stop on it as an error; the MathML copy shows with them off
F["10214-fail-01"] = doc(L3V2, rules(ar("p", ap(ci("f"), cn(1)))))
OPTIONS["10214-fail-01"] = {"LIBSBML_CAT_GENERAL_CONSISTENCY": False}
# Level 2 Version 1: a warning, so the general checks do not stop and libSBML reports it twice
F["10214-fail-l2v1"] = doc((2, 1), rules(ar("p", ap(ci("f"), cn(1)))))
F["10215-fail-01"] = doc(L3V2, rules(ar("p", ci("q"))))
# a reaction id in math is allowed from Level 2 Version 2 on
F["10215-fail-l2v1"] = doc((2, 1), rules(ar("p", ci("r"))), species='<species id="s" compartment="c" initialAmount="1"/>',
                           rxns='<listOfReactions><reaction id="r"><listOfReactants><speciesReference species="s"/></listOfReactants>'
                           f'<kineticLaw>{math(ci("k"))}</kineticLaw></reaction></listOfReactions>')
KL3 = ('<listOfReactions><reaction id="r" reversible="false"><listOfReactants><speciesReference species="s" stoichiometry="1" constant="true"/></listOfReactants>'
       '<kineticLaw>{m}<listOfLocalParameters><localParameter id="kl" value="1" units="{u}"/></listOfLocalParameters></kineticLaw></reaction></listOfReactions>')
S3 = '<species id="s" compartment="c" initialAmount="1" substanceUnits="mole" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>'
F["10216-fail-01"] = doc(L3V2, rules(ar("p", ci("kl"))), species=S3, rxns=KL3.format(m=math(ci("kl")), u="per_second"),
                         uds='<unitDefinition id="per_second"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>')
F["10216-fail-l2v4"] = doc(L2V4, rules(ar("p", ci("kl"))), species='<species id="s" compartment="c" initialAmount="1"/>',
                           rxns='<listOfReactions><reaction id="r"><listOfReactants><speciesReference species="s"/></listOfReactants>'
                           f'<kineticLaw>{math(ap("times", ci("kl"), ci("s")))}<listOfParameters><parameter id="kl" value="1"/></listOfParameters></kineticLaw></reaction></listOfReactions>')
F["10217-fail-01"] = doc(L2V4, rules(ar("p", "<true/>")))
F["10217-fail-l3v1"] = doc((3, 1), rules(ar("p", ap("gt", ci("k"), cn(1)))))
F["10218-fail-01"] = doc(L3V2, rules(ar("p", ap("sin", ci("k"), ci("k")))))
F["10218-fail-l2v1"] = doc((2, 1), rules(ar("p", ap("divide", ci("k")))))
# Level 2 Versions 1-3: a call's argument count is 10218
F["10218-fail-l2v3"] = doc((2, 3), rules(ar("p", ap(ci("f"), ci("k"), ci("k")))), fds=fd("f", lam(["x"], ci("x"))))
# libSBML's l3v2extendedmath package validator (after the core checks; once per plugin, and the fixtures declare
# xmlns:sbml for the core on <sbml>, which gives a second plugin): quotient takes two arguments
F["10218-fail-quotient"] = doc(L3V2, rules(ar("p", ap("quotient", ci("k")))))
F["10219-fail-01"] = doc(L3V2, rules(ar("p", ap(ci("f"), ci("k"), ci("k")))), fds=fd("f", lam(["x"], ci("x"))))
F["10219-fail-l2v4"] = doc(L2V4, rules(ar("p", ap(ci("f")))), fds=fd("f", lam(["x"], ci("x"))))
F["10221-fail-01"] = doc(L3V2, rules(ar("p", cn(1, "nounits"))))
F["10222-fail-01"] = doc((2, 5), rules(ar("p", ci("z"))),
                         comps='<compartment id="c" size="1"/><compartment id="z" spatialDimensions="0"/>')
F["10223-fail-01"] = doc(L3V2, rules(ar("p", ap(RATE_OF, cn(1)))))
F["10224-fail-01"] = doc(L3V2, rules(ar("p", ap(RATE_OF, ci("q"))), ar("q", ci("k"))),
                         extra_params='<parameter id="q" value="1" units="dimensionless" constant="false"/>')
F["10224-fail-algebraic"] = doc(L3V2, rules(ar("p", ap(RATE_OF, ci("q"))),
                                            f'<algebraicRule>{math(ap("minus", ci("q"), ci("k")))}</algebraicRule>'),
                                extra_params='<parameter id="q" value="1" units="dimensionless" constant="false"/>')
C3 = '<compartment id="c" spatialDimensions="3" size="1" units="litre" constant="false"/>'
S3C = '<species id="s" compartment="c" initialConcentration="1" substanceUnits="mole" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>'
F["10225-fail-01"] = doc(L3V2, rules(ar("p", ap(RATE_OF, ci("s"))), ar("c", cn(1, "litre"))), comps=C3, species=S3C)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in F.items():
        (OUT / f"{name}.xml").write_text(text)
        if name in OPTIONS:
            (OUT / f"{name}.options.json").write_text(json.dumps(OPTIONS[name], indent=1) + "\n")
    print(f"{len(F)} fixtures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
