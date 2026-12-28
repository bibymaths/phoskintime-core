//! SBML Level 1 (versions 1-2): names as ids, infix formulas and predefined rate laws, `specie` spellings, read
//! into the core model the Level 3 document of the same model gives. All documents are invented.

use pkt_sbml::{from_sbml, json::dumps};

const M: &str = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;

fn l1(version: u32, body: &str) -> String {
    format!(r#"<sbml xmlns="http://www.sbml.org/sbml/level1" level="1" version="{version}"><model name="m">{body}</model></sbml>"#)
}

fn model(doc: &str) -> String {
    let mut j = from_sbml(doc).unwrap_or_else(|e| panic!("{e}: {doc}"));
    j.remove("source");
    dumps(&j)
}

fn refused(doc: &str, want: &str) {
    match from_sbml(doc) {
        Ok(j) => panic!("read, wanted {want:?}: {}", dumps(&j)),
        Err(e) => assert!(e.to_string().contains(want), "{want:?}: refused as {e}"),
    }
}

/// One reaction `A -> B` with the kinetic law `formula`, and the parameters `p`, `q`.
fn one(formula: &str) -> String {
    l1(
        2,
        &format!(
            r#"<listOfCompartments><compartment name="c" volume="2"/></listOfCompartments>
<listOfSpecies><species name="A" compartment="c" initialAmount="3"/><species name="B" compartment="c" initialAmount="0"/></listOfSpecies>
<listOfParameters><parameter name="p" value="4"/><parameter name="q" value="5"/></listOfParameters>
<listOfReactions><reaction name="r"><listOfReactants><speciesReference species="A"/></listOfReactants>
<listOfProducts><speciesReference species="B"/></listOfProducts><kineticLaw formula="{formula}"/></reaction></listOfReactions>"#
        ),
    )
}

fn rate(formula: &str) -> String {
    let j = from_sbml(&one(formula)).unwrap_or_else(|e| panic!("{formula}: {e}"));
    dumps(j.get("reactions").unwrap().as_arr().unwrap()[0].get("rate").unwrap())
}

#[test]
fn a_model_as_in_level_3() {
    for v in 1..=2 {
        // version 1 spells specie
        let s = if v == 1 { "specie" } else { "species" };
        let two = l1(
            v,
            &format!(
                r#"<listOfCompartments><compartment name="c" volume="2"/><compartment name="d"/></listOfCompartments>
<listOfSpecies><{s} name="A" compartment="c" initialAmount="3"/><{s} name="B" compartment="c" initialAmount="1" boundaryCondition="true"/>
<{s} name="C" compartment="d" initialAmount="0"/></listOfSpecies>
<listOfParameters><parameter name="p" value="4"/><parameter name="x" value="0"/><parameter name="y" value="1"/></listOfParameters>
<listOfRules><parameterRule name="x" formula="2 * p"/><parameterRule name="y" type="rate" formula="-p"/></listOfRules>
<listOfReactions><reaction name="r"><listOfReactants><{s}Reference {s}="A" stoichiometry="3" denominator="10"/></listOfReactants>
<listOfProducts><{s}Reference {s}="C"/></listOfProducts>
<kineticLaw formula="k * A * B"><listOfParameters><parameter name="k" value="0.5"/></listOfParameters></kineticLaw></reaction></listOfReactions>"#
            ),
        );
        let ci = |x: &str| format!("<ci>{x}</ci>");
        let math = |x: String| format!("<math {M}>{x}</math>");
        let three = format!(
            r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="m">
<listOfCompartments><compartment id="c" size="2" constant="true"/><compartment id="d" size="1" constant="true"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
<species id="B" compartment="c" initialAmount="1" hasOnlySubstanceUnits="false" boundaryCondition="true" constant="false"/>
<species id="C" compartment="d" initialAmount="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="p" value="4" constant="true"/><parameter id="x" value="0" constant="false"/><parameter id="y" value="1" constant="false"/></listOfParameters>
<listOfRules><assignmentRule variable="x">{}</assignmentRule><rateRule variable="y">{}</rateRule></listOfRules>
<listOfReactions><reaction id="r" reversible="true" fast="false"><listOfReactants><speciesReference species="A" stoichiometry="0.3" constant="true"/></listOfReactants>
<listOfProducts><speciesReference species="C" stoichiometry="1" constant="true"/></listOfProducts>
<kineticLaw>{}<listOfLocalParameters><localParameter id="k" value="0.5"/></listOfLocalParameters></kineticLaw></reaction></listOfReactions></model></sbml>"#,
            math(format!("<apply><times/><cn>2</cn>{}</apply>", ci("p"))),
            math(format!("<apply><minus/>{}</apply>", ci("p"))),
            math(format!("<apply><times/>{}{}{}</apply>", ci("k"), ci("A"), ci("B"))),
        );
        assert_eq!(model(&two), model(&three), "L1V{v}");
        let j = from_sbml(&two).unwrap();
        assert_eq!(j.get("source").unwrap().get("sbml_level"), Some(&pkt_sbml::json::J::Int(1)));
    }
}

/// Level 1's precedence: unary minus binds tighter than `^`, which associates to the left.
#[test]
fn formulas() {
    assert_eq!(rate("p - q - 1"), r#"["-", ["-", "p", "q"], 1.0]"#);
    assert_eq!(rate("p + q * A / 2 + 1"), r#"["+", "p", ["/", ["*", "q", "A"], 2.0], 1.0]"#);
    assert_eq!(rate("p^q^2"), r#"["pow", ["pow", "p", "q"], 2.0]"#);
    assert_eq!(rate("-p^2"), r#"["pow", ["neg", "p"], 2.0]"#);
    assert_eq!(rate("-2 + -(2)"), r#"["+", -2.0, ["neg", 2.0]]"#);
    assert_eq!(rate("sqr(p) + log(q) + log10(q) + sqrt(q) + pow(p, q) + 1.5e-3"), r#"["+", ["pow", "p", 2.0], ["ln", "q"], ["log10", "q"], ["sqrt", "q"], ["pow", "p", "q"], 0.0015]"#);
}

/// The predefined rate laws are their tables' formulas over the arguments.
#[test]
fn rate_laws() {
    assert_eq!(rate("uui(A, p, q)"), rate("p * A / (q + A)"));
    assert_eq!(rate("mass(A, B, p)"), rate("p * A * B"));
    assert_eq!(rate("hilli(A, p, q, 2)"), rate("p * pow(A, 2) / (pow(q, 2) + pow(A, 2))"));
    refused(&one("uui(A, p)"), "rate law 'uui' with 2 arguments");
    refused(&one("massr(A, B, p, q)"), "function 'massr'");
}

#[test]
fn refusals() {
    refused(&one("p * time"), "'time' in a Level 1 formula");
    refused(&one("acos(p)"), "function 'acos'");
    refused(&one("p > 1"), "not parsed");
    refused(&one("p * zz"), "unknown symbol 'zz'");
    refused(&l1(2, r#"<listOfEvents/>"#), "<listOfEvents> in <model>");
    refused(&l1(1, r#"<listOfSpecies><species name="A" compartment="c" initialAmount="1"/></listOfSpecies>"#), "<species> in <listOfSpecies>");
    refused(&l1(2, r#"<listOfCompartments><compartment id="c"/></listOfCompartments>"#), "attribute 'id'");
    refused(&l1(2, r#"<listOfParameters><parameter name="p" value="1" constant="true"/></listOfParameters>"#), "attribute 'constant'");
    let c = r#"<listOfCompartments><compartment name="c"/></listOfCompartments>"#;
    refused(&l1(2, &format!(r#"{c}<listOfRules><compartmentVolumeRule compartment="c" formula="1"/></listOfRules>"#)), "compartment size set by an assignment rule");
    refused(&l1(2, &format!(r#"{c}<listOfRules><compartmentVolumeRule compartment="c" type="rate" formula="1"/></listOfRules>"#)), "compartment of changing size");
    refused(&l1(2, r#"<listOfRules><algebraicRule formula="1"/></listOfRules>"#), "algebraic rule");
    refused(&l1(3, ""), "version 3");
}
