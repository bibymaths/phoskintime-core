"""Expected outputs of the native SBML / PEtab import (crate pkt-sbml), made by the Python exporter (libsbml) from
invented inputs only (nothing from data/). Run from the repository root with the reference environment:

    .ref-env-074/bin/python -I tools/gen_sbml_fixtures.py

Writes under crates/pkt-sbml/tests/fixtures/: model_w.xml, model_*.expected.json (``from_sbml``), formulas.json (``_formula``
of each invented formula: its tree, or null where the exporter refuses it), petab_a.json (an invented PEtab v1
problem as {file name: text}; tables are not stored as files, see tools/check_no_data.py) and
petab_a.expected.json (``from_petab`` of that folder written out, its recorded ``source.petab_v1`` set to
"petab_a", as the Rust test sets it).
"""
from __future__ import annotations

import csv
import json
import math
import tempfile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from phoskintime_core.petab_import import _formula, from_petab  # noqa: E402
from phoskintime_core.sbml_import import from_sbml  # noqa: E402

FIX = ROOT / "crates" / "pkt-sbml" / "tests" / "fixtures"

FORMULAS = [
    "a + b + c", "a - b - c", "a*b*c", "a/b/c", "9.9999999999999998e-13", "2.5e-3", "1e5", "3", "3.0", "-x", "-2",
    "- 2.5", "time", "log(x)", "log10(x)", "ln(x)", "x^2", "x^y^z", "max(a,b,c)", "min(a, b)", "(a+b)*c",
    "exp(-k*t)", "sqrt(x)", "abs(x)", "a < b", "a && b", "!a", "piecewise(1, a<b, 0)", "pi", "e", "true",
    "pow(a,b)", "root(3,x)", "log(2,x)", "a + -b", "2*-x", "1.5E+3", "0.1", "a + (b + c)", "(a + b) + c",
    "a + b - c", "a - b + c", "a*(b*c)", "(a*b)*c", "-x^2", "a == b", "a != b", "a || b && c", "2 * 3e2", "x^-2",
    "+x", "exp(1)", "floor(x)", "ceil(x)", "ceiling(x)", "sin(x)", "tanh(x)", "max(a)", "xor(a,b)", "not(a)",
    "and(a,b,c)", "geq(a,b)", "1/2", "inf", "INF", "1.", "  a  ", "x_1 * 2", "exp( -0.5 * x)", "a && b && c",
    "a || b || c", "a && b || c", "a<b && c>d", "!a && b", "-a*b", "-a+b", "a*-b^2", "a/b*c", "a*b/c", "2^3^2",
    "-2^2", "(-2)^2", "PI", "Pi", "TIME", "Time", "INFINITY", "Inf", "True", "FALSE", "E", "exponentiale",
    "ExponentialE", "EXP(x)", "Max(a,b)", "MAX(a,b)", "Log(x)", "LOG10(x)", "SQRT(x)", "Abs(x)", "Ceiling(x)",
    "power(a,b)", "plus(a,b,c)", "times(a,b)", "minus(a,b)", "divide(a,b)", "plus()", "times()", "and()",
    "or(a)", "3e2", "3.e2", ".5", ".5e1", "5.", "1E-05", "1e+05", "007", "0.000", "1e-400", "x1", "_x", "a_b2",
    "piecewise(1, a < b)", "piecewise(1)", "root(x)", "root(3, x)", "log(x, y)", "min(a)", "a^b^c^d", "a - -b",
    "a--b", "a+-+b", "!!a", "xor(a)", "xor(a,b,c)", "a ^ b", "2*(3)", "(a)", "((a+b))", "a+b+c+d-e+f",
    "a*(b*(c*d))", "(a*b)*(c*d)", "1/2/3", "(a && b) && c", "a && (b && c)", "(a || b) || c", "and(a,b) && c",
    "plus(a,b)+c", "(a+b)+(c+d)", "a+b+(c+d)", "times(a,b)*c", "-(a+b)", "-(-a)", "- - a", "+ - a", "a^-b^c",
    "0.12345678901234567890e-5", "123.456e-7", "1e308", "2.2250738585072014e-308", "4.9e-324", "1e-323", "0e5",
    "-0.0", "0.0e0", "  \t a + b \n", "a +\nb", "x_", "a >= b", "a <= b", "!(a)", "! a",
    "max((P_A + X_A_S_1), 9.9999999999999998e-13) / 1", "observableParameter1_o * A + noiseParameter2_o",
    "6.324555320336759", "sqrt(sigma^2 + (0.1*A)^2)", "piecewise(time, time < 5, 5)",
    # refused by the native import (units, chained comparisons, %, exponents beyond 308); the exporter's tree
    # is recorded, the Rust test requires an error
    "3 mole", "a < b <= c", "a == b == c", "a % b", "1.5e400", "1e309", "eq(a,b,c)",
    # refused by both (syntax, unknown functions, functions the format has no operator for, arity)
    "a.b", "a@b", "a b", "(a)(b)", "exp()", "not(a,b)", "f(x)", "delay(x,1)", "rateOf(x)", "factorial(x)",
    "arcsin(x)", "sec(x)", "quotient(a,b)", "rem(a,b)", "ln(x,y)", "sqrt(x,y)", "pow(a)", "max()", "f()",
    "avogadro", "a=b", "a===b", "a=<b", "a+", "1.2.3", "2e3e4", "a+\u00b5", "a \u2013 b", "\u00b5", "x\u00e9",
]
# formulas the native import refuses on purpose although libsbml reads them (the Rust test expects an error)
NATIVE_REFUSES = {"max()", "3 mole", "a < b <= c", "a == b == c", "a % b", "1.5e400", "1e309", "eq(a,b,c)", "2e3e4",
                  "a=b", "a===b", "a=<b"}


def write_model_w() -> None:
    """model_w.xml: time-resolved network weights as PhosKinTime writes them into SBML (issue #12), invented values.
    Each weight is ``piecewise`` linear in tau = ln(1 + time/min) between the data times, the end values held: the
    site inflows S_i = sum_k w_ik c_k u_k use weights read through the rule ``tau``; the TF input alpha * beta has
    beta written with the logarithm in place."""
    import libsbml

    def lit(v):
        return f"{float(v)!r} dimensionless"

    def linear(x, knots, v):
        terms = [lit(v[0]), f"lt({x}, {lit(knots[0])})"]
        for i in range(len(knots) - 1):
            s = f"(({x} - {lit(knots[i])}) / ({lit(knots[i + 1])} - {lit(knots[i])}))"
            terms += [f"{lit(v[i])} + ({lit(v[i + 1])} - {lit(v[i])}) * {s}", f"lt({x}, {lit(knots[i + 1])})"]
        return f"piecewise({', '.join(terms + [lit(v[-1])])})"

    data = [0.0, 1.0, 4.0, 15.0]
    tau = [math.log1p(t) for t in data]
    inline = "ln(1 dimensionless + time / 1 min)"
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("invented_w")
    unit = m.createUnitDefinition()
    unit.setId("min")
    u = unit.createUnit()
    u.setKind(libsbml.UNIT_KIND_SECOND)
    u.setExponent(1)
    u.setScale(0)
    u.setMultiplier(60)
    m.setTimeUnits("min")
    c = m.createCompartment()
    c.setId("cell")
    c.setSize(1.0)
    c.setConstant(True)
    for sid, v in (("PA", 1.0), ("PS1", 0.1), ("PS2", 0.2), ("RB", 0.5)):
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment("cell")
        sp.setInitialAmount(v)
        sp.setHasOnlySubstanceUnits(True)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    for pid, v in (("c1", 0.8), ("c2", 1.3), ("kd", 0.5), ("ks", 0.7)):
        par = m.createParameter()
        par.setId(pid)
        par.setValue(v)
        par.setConstant(True)

    def rule(target, formula):
        par = m.createParameter()
        par.setId(target)
        par.setConstant(False)
        r = m.createAssignmentRule()
        r.setVariable(target)
        math_ = libsbml.parseL3Formula(formula)
        assert math_ is not None, libsbml.getLastParseL3Error()
        r.setMath(math_)

    rule("tau", inline)
    rule("u1", "piecewise(1 dimensionless, lt(time, 0 min), 1 dimensionless + 0.5 dimensionless * time / 2.5 min, "
               "lt(time, 2.5 min), 1.5 dimensionless)")
    rule("u2", "1 dimensionless")
    rule("w11", linear("tau", tau, [0.7, 0.9, 0.4, 0.6]))
    rule("w12", linear("tau", tau, [0.3, 0.1, 0.6, 0.4]))
    rule("w21", linear("tau", tau, [0.9, 0.9, 0.9, 0.9]))
    rule("alpha", linear("tau", tau, [0.5, 0.65, 0.3, 0.4]))
    rule("beta", linear(inline, tau, [0.8, -0.2, -0.6, 0.3]))
    rule("S1", "w11 * c1 * u1 + w12 * c2 * u2")
    rule("S2", "w21 * c1 * u1")
    for rid, reactant, product, formula in (
            ("r1", "PA", "PS1", "S1 * PA"), ("r2", "PA", "PS2", "S2 * PA"), ("r3", "PS1", "PA", "kd * PS1"),
            ("r4", "PS2", "PA", "kd * PS2"), ("r5", None, "RB", "ks * exp(alpha * beta * PS1)"),
            ("r6", "RB", None, "kd * RB")):
        rx = m.createReaction()
        rx.setId(rid)
        rx.setReversible(False)
        for name, make in ((reactant, rx.createReactant), (product, rx.createProduct)):
            if name:
                ref = make()
                ref.setSpecies(name)
                ref.setStoichiometry(1.0)
                ref.setConstant(True)
        if rid == "r5":
            rx.createModifier().setSpecies("PS1")
        rx.createKineticLaw().setMath(libsbml.parseL3Formula(formula))
    libsbml.writeSBMLToFile(doc, str(FIX / "model_w.xml"))


def formula_or_none(text: str):
    try:
        return _formula(text, "formula")
    except Exception:  # noqa: BLE001 - a refusal is recorded as null
        return None


def write_petab(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.xml").write_text((FIX / "model_b.xml").read_text())
    (folder / "problem.yaml").write_text(
        "# invented PEtab v1 problem\nformat_version: 1\nparameter_file: parameters.tsv\nproblems:\n"
        "- condition_files: [conditions.tsv]\n  measurement_files:\n  - measurements.tsv\n"
        "  observable_files: ['observables.tsv']\n  sbml_files: [model.xml]\n")

    def table(name, header, rows):
        with open(folder / name, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)

    table("conditions.tsv", ["conditionId", "conditionName", "k"], [["c1", "first", ""], ["c2", "", "2.5"]])
    table("parameters.tsv",
          ["parameterId", "parameterScale", "lowerBound", "upperBound", "nominalValue", "estimate",
           "objectivePriorType", "objectivePriorParameters"],
          [["conv__k", "log10", "1e-3", "1E3", "3", "1", "parameterScaleNormal", "0.5;1"],
           ["scale_y", "lin", "0.1", "10", " 1.25 ", "1", "", ""],
           ["ln_s", "lin", "-5", "inf", "-2", "1", "normal", "-2;0.5"],
           ["fixed", "", "-INF", "Infinity", "0.000001", "0", "nan", ""]])
    table("observables.tsv",
          ["observableId", "observableFormula", "observableTransformation", "noiseFormula", "noiseDistribution"],
          [["oy", "observableParameter1_oy * Y + fixed", "lin", "noiseParameter1_oy", "normal"],
           ["ox", "max(X, 1e-12) / 1", "log", "exp(ln_s)", ""],
           ["oz", "X + Y", "", "noiseParameter1_oz + 0.1", "normal"]])
    rows = []
    for c, op, nz in (("c1", "scale_y", "0.5"), ("c2", "scale_y", "0.7")):
        for t in ("0", "1.5", "10"):
            rows.append(["oy", c, t, str(1.0 + float(t)), op, nz])
            rows.append(["ox", c, t, "0.25", "", ""])
            rows.append(["oz", c, t, "3", "", "ln_s"])
    table("measurements.tsv",
          ["observableId", "simulationConditionId", "time", "measurement", "observableParameters", "noiseParameters"],
          rows)
    (folder / "prior_correlation.json").write_text(json.dumps({"prior_correlation": [["conv__k", "ln_s", 0.25]]}))
    (folder / "phoskintime_reference.json").write_text(json.dumps(
        {"objective_at_theta_hat": 12.5, "n_measurements": 18, "observation_model": "invented", "other": [1, 2],
         "noise_variance": 0.5, "data_term_factor": 1.0}))


def petab_b(folder: Path) -> None:
    """petab_a's problem with what DictReader and PyYAML read too: rows with a trailing tab (an extra empty field,
    ignored outside the condition table), a YAML comment holding an apostrophe, a quoted file name, a correlation
    given as a string."""
    write_petab(folder)
    for name in ("parameters.tsv", "measurements.tsv", "observables.tsv"):
        lines = (folder / name).read_text().splitlines()
        (folder / name).write_text("\n".join([lines[0]] + [ln + "\t" for ln in lines[1:]]) + "\n")
    (folder / "problem.yaml").write_text(
        "format_version: 1  # it's version 1\nparameter_file: 'parameters.tsv'  # the model's parameters\n"
        "problems:\n  - condition_files: [conditions.tsv]\n    measurement_files: [\"measurements.tsv\"]\n"
        "    observable_files: [observables.tsv]  # PEtab's tables\n    sbml_files:\n      - model.xml\n")
    (folder / "prior_correlation.json").write_text(json.dumps({"prior_correlation": [["conv__k", "ln_s", "0.25"]]}))


def refusals(base: Path) -> list[dict]:
    """PEtab problems the exporter refuses (each petab_a with one change), with the exporter's refusal checked."""
    cases = []

    def case(name, change):
        folder = base / name
        write_petab(folder)
        change(folder)
        try:
            from_petab(str(folder))
        except Exception as e:  # noqa: BLE001
            cases.append({"name": name, "python": f"{type(e).__name__}: {e}",
                          "files": {f.name: f.read_text() for f in sorted(folder.iterdir())}})
            return
        raise SystemExit(f"{name}: the exporter reads it; not a refusal case")

    def short_estimate(folder):
        t = folder / "parameters.tsv"
        lines = t.read_text().splitlines()
        lines[2] = "\t".join(lines[2].split("\t")[:5])  # scale_y without its estimate (and later) cells
        t.write_text("\n".join(lines) + "\n")

    def condition_extra(folder):
        t = folder / "conditions.tsv"
        lines = t.read_text().splitlines()
        lines[1] += "\t"
        t.write_text("\n".join(lines) + "\n")

    def nan_breakpoint(folder):
        m = (folder / "model.xml").read_text()
        rule = ('<listOfRules><rateRule variable="k"><math xmlns="http://www.w3.org/1998/Math/MathML"><piecewise>'
                '<piece><cn>1</cn><apply><lt/><csymbol definitionURL="http://www.sbml.org/sbml/symbols/time">t'
                '</csymbol><notanumber/></apply></piece><otherwise><cn>0</cn></otherwise></piecewise></math>'
                '</rateRule></listOfRules>')
        m = m.replace('<parameter id="k" value="1.5" constant="true"/>', '<parameter id="k" value="1.5" constant="false"/>')
        (folder / "model.xml").write_text(m.replace("<listOfReactions>", rule + "<listOfReactions>"))

    def sized_species(folder):
        # c's size from an initial assignment, B a boundary species in it: B's initial value is derived from c, and
        # an override of B would be overwritten by that derivation
        m = (folder / "model.xml").read_text()
        b = ('<species id="B" compartment="c" initialAmount="2" hasOnlySubstanceUnits="false" '
             'boundaryCondition="true" constant="false"/>')
        ia = ('<listOfInitialAssignments><initialAssignment symbol="c"><math xmlns="http://www.w3.org/1998/Math/'
              'MathML"><cn>2</cn></math></initialAssignment></listOfInitialAssignments>')
        m = m.replace("</listOfSpecies>", b + "</listOfSpecies>")
        (folder / "model.xml").write_text(m.replace("<listOfReactions>", ia + "<listOfReactions>"))

    def sized_species_condition(folder):
        sized_species(folder)
        t = folder / "conditions.tsv"
        lines = t.read_text().splitlines()
        t.write_text("\n".join([lines[0] + "\tB", lines[1] + "\t", lines[2] + "\t3"]) + "\n")

    def sized_species_parameter(folder):
        sized_species(folder)
        with open(folder / "parameters.tsv", "a") as fh:
            fh.write("B\tlin\t0\t10\t3\t0\t\t\n")

    case("sized_compartment_species_in_condition", sized_species_condition)
    case("sized_compartment_species_in_parameters", sized_species_parameter)
    case("short_estimate", short_estimate)
    case("condition_extra_field", condition_extra)
    case("nan_breakpoint", nan_breakpoint)
    return cases


def main() -> int:
    write_model_w()
    for m in sorted(FIX.glob("model_*.xml")):
        (m.parent / (m.stem + ".expected.json")).write_text(json.dumps(from_sbml(m)))
    out = [[f, formula_or_none(f), f in NATIVE_REFUSES] for f in FORMULAS]
    (FIX / "formulas.json").write_text(json.dumps(out, indent=0) + "\n")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "petab_a"
        write_petab(folder)
        files = {f.name: f.read_text() for f in sorted(folder.iterdir())}
        prob = from_petab(str(folder))
        folder_b = Path(tmp) / "petab_b"
        petab_b(folder_b)
        files_b = {f.name: f.read_text() for f in sorted(folder_b.iterdir())}
        prob_b = from_petab(str(folder_b))
        refused = refusals(Path(tmp) / "refused")
    prob["source"]["petab_v1"] = "petab_a"
    prob_b["source"]["petab_v1"] = "petab_b"
    (FIX / "petab_a.json").write_text(json.dumps(files, indent=1) + "\n")
    (FIX / "petab_a.expected.json").write_text(json.dumps(prob))
    (FIX / "petab_b.json").write_text(json.dumps(files_b, indent=1) + "\n")
    (FIX / "petab_b.expected.json").write_text(json.dumps(prob_b))
    (FIX / "petab_refused.json").write_text(json.dumps(refused, indent=1) + "\n")
    print(f"{len(out)} formulas ({sum(r[1] is None for r in out)} refused by the exporter), "
          f"{len(list(FIX.glob('model_*.xml')))} models, 2 PEtab problems, {len(refused)} PEtab refusals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
