//! SBML core features read since issue #5, on invented documents.
use pkt_sbml::json::dumps;
use pkt_sbml::from_sbml;
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

/// An SBML Level 3 Version 2 document of the model content `body`; `head`: more attributes of `<sbml>`.
fn doc(head: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"{head}><model id="m">{body}</model></sbml>"#
    )
}

fn math(x: &str) -> String {
    format!(r#"<math xmlns="http://www.w3.org/1998/Math/MathML">{x}</math>"#)
}

#[test]
fn a_comp_submodel_is_flattened() {
    let head = r#" xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1" comp:required="true""#;
    let text = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"{head}>
        <model id="top"><comp:listOfSubmodels><comp:submodel comp:id="A" comp:modelRef="d"/></comp:listOfSubmodels></model>
        <comp:listOfModelDefinitions><comp:modelDefinition id="d"><listOfParameters>
        <parameter id="k" value="2" constant="true"/></listOfParameters></comp:modelDefinition></comp:listOfModelDefinitions></sbml>"#
    );
    let m = from_sbml(&text).unwrap();
    let constants = m.get("constants").unwrap().as_arr().unwrap();
    assert_eq!(constants[0].get("id").and_then(|i| i.as_str()), Some("A__k"));
}

/// The values of `names` at `times`, simulated from the model the reader makes of `text`.
fn run(text: &str, times: &[f64], names: &[&str]) -> Vec<Vec<f64>> {
    let c = Compiled::from_json(&dumps(&from_sbml(text).unwrap())).unwrap();
    let sel: Vec<u32> = names.iter().map(|n| c.reg_of(n).unwrap()).collect();
    let o = SimOptions { method: Method::KenCarp5, rtol: 1e-11, atol: 1e-14, ..Default::default() };
    let r = c.simulate::<1>(None, times, &sel, &o).unwrap();
    r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-7 * b.abs().max(1.0)
}

/// A reaction `S ->` of rate `k S C` in the compartment `C`.
fn decay(compartment: &str, species: &str, rest: &str, stoichiometry: &str, law: &str) -> String {
    format!(
        r#"<listOfCompartments>{compartment}</listOfCompartments><listOfSpecies>{species}</listOfSpecies>
        <listOfParameters><parameter id="k" value="0.5" constant="true"/>{rest}<listOfReactions>
        <reaction id="J" reversible="false"><listOfReactants><speciesReference species="S" {stoichiometry}/>
        </listOfReactants><kineticLaw>{}</kineticLaw></reaction></listOfReactions>"#,
        math(law)
    )
}

const LAW: &str = "<apply><times/><ci>k</ci><ci>S</ci><ci>C</ci></apply>";
const SPECIES: &str = r#"<species id="S" compartment="C" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#;

/// C = 1 + t (a rate rule): the amount n of S obeys n' = -k n, the concentration is n / C.
#[test]
fn a_growing_compartment_keeps_amounts() {
    let c = r#"<compartment id="C" size="1" constant="false"/>"#;
    let rule = format!(r#"</listOfParameters><listOfRules><rateRule variable="C">{}</rateRule></listOfRules>"#, math("<cn>1</cn>"));
    let text = doc("", &decay(c, SPECIES, &rule, r#"stoichiometry="1" constant="true""#, LAW));
    for (row, t) in run(&text, &[0.0, 1.0, 3.0], &["S", "C"]).iter().zip([0.0, 1.0, 3.0f64]) {
        assert!(close(row[1], 1.0 + t) && close(row[0], 2.0 * (-0.5 * t).exp() / (1.0 + t)), "{t}: {row:?}");
    }
}

/// An event that doubles the size halves the concentration.
#[test]
fn an_event_that_changes_the_size_keeps_the_amount() {
    let c = r#"<compartment id="C" size="1" constant="false"/>"#;
    let event = format!(
        r#"</listOfParameters><listOfEvents><event useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">{}</trigger>
        <listOfEventAssignments><eventAssignment variable="C">{}</eventAssignment></listOfEventAssignments></event></listOfEvents>"#,
        math(r#"<apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol><cn>1</cn></apply>"#),
        math("<cn>2</cn>")
    );
    let text = doc("", &decay(c, SPECIES, &event, r#"stoichiometry="1" constant="true""#, LAW));
    let v = run(&text, &[2.0], &["S"]);
    assert!(close(v[0][0], (-1.0f64).exp()), "{v:?}");
}

/// The stoichiometry is a parameter of the math, and a conversion factor multiplies the change.
#[test]
fn a_variable_stoichiometry_and_a_conversion_factor() {
    let c = r#"<compartment id="C" size="1" constant="true"/>"#;
    let species = SPECIES.replace("constant=\"false\"/>", "constant=\"false\" conversionFactor=\"f\"/>");
    let ia = format!(
        r#"<parameter id="f" value="3" constant="true"/><parameter id="y" constant="false"/></listOfParameters>
        <listOfInitialAssignments><initialAssignment symbol="n">{}</initialAssignment></listOfInitialAssignments>
        <listOfRules><assignmentRule variable="y">{}</assignmentRule></listOfRules>"#,
        math("<cn>2</cn>"),
        math(r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf">rateOf</csymbol><ci>S</ci></apply>"#)
    );
    let text = doc("", &decay(c, &species, &ia, r#"id="n" constant="true""#, LAW));
    // S' = -f n k S = -3 S
    let v = run(&text, &[1.0], &["S", "y", "n"]);
    let s = 2.0 * (-3.0f64).exp();
    assert!(close(v[0][0], s) && close(v[0][1], -3.0 * s) && v[0][2] == 2.0, "{v:?}");
}

/// A reaction id read by a rule, the avogadro constant, functions written out, a rule without math.
#[test]
fn reaction_ids_functions_and_missing_math() {
    let c = r#"<compartment id="C" size="1" constant="true"/><compartment id="P" spatialDimensions="0" constant="true"/>"#;
    let f = |x: &str| format!("<apply>{x}</apply>");
    let value = f(&format!(
        "<plus/><ci>J</ci>{}{}{}{}",
        f(r#"<quotient/><cn>-7</cn><cn>2</cn>"#),
        f("<rem/><cn>-7</cn><cn>2</cn>"),
        f("<arccos/><cn>0.5</cn>"),
        f("<factorial/><cn>4</cn>")
    ));
    let rest = format!(
        r#"<parameter id="y" constant="false"/><parameter id="z" value="1" constant="false"/><parameter id="a" constant="false"/></listOfParameters>
        <listOfRules><assignmentRule variable="y">{}</assignmentRule><assignmentRule variable="z"/>
        <assignmentRule variable="a">{}</assignmentRule></listOfRules>"#,
        math(&value),
        math(r#"<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/avogadro">N</csymbol>"#)
    );
    let text = doc("", &decay(c, SPECIES, &rest, r#"stoichiometry="1" constant="true""#, LAW));
    let v = run(&text, &[0.0], &["y", "a"]);
    let want = 1.0 - 3.0 - 1.0 + std::f64::consts::FRAC_PI_3 + 24.0;
    assert!(close(v[0][0], want) && v[0][1] == 6.022_141_79e23, "{v:?}");
}

/// A constant species in a compartment that grows keeps its amount.
#[test]
fn a_constant_species_keeps_its_amount() {
    let c = r#"<compartment id="C" size="1" constant="false"/>"#;
    let species = SPECIES.replace("constant=\"false\"/>", "constant=\"true\"/>");
    let rule = format!(r#"</listOfParameters><listOfRules><rateRule variable="C">{}</rateRule></listOfRules>"#, math("<cn>1</cn>"));
    let text = doc("", &decay(c, &species, &rule, r#"stoichiometry="1" constant="true""#, LAW));
    let v = run(&text, &[3.0], &["S"]);
    assert!(close(v[0][0], 0.5), "{v:?}");
}

/// Every state written as a species of a model without constants: the writer adds the compartment they need.
#[test]
fn species_without_a_constant_compartment_are_written_back() {
    let c = r#"<compartment id="C" size="1" constant="false"/>"#;
    let body = format!(
        r#"<listOfCompartments>{c}</listOfCompartments><listOfSpecies>{SPECIES}</listOfSpecies><listOfRules><rateRule variable="C">{}</rateRule></listOfRules>"#,
        math("<ci>C</ci>")
    );
    let model = from_sbml(&doc("", &body)).unwrap();
    let written = pkt_sbml::write::to_sbml_document(&model).unwrap().text;
    let without = |mut j: pkt_sbml::json::J| {
        j.remove("source");
        dumps(&j)
    };
    assert_eq!(without(from_sbml(&written).unwrap()), without(model), "{written}");
}

/// Species and size assigned by one event: the concentration is one in the size before it (Test Suite 01779).
#[test]
fn an_event_assigning_species_and_size_uses_the_old_size() {
    let c = r#"<compartment id="C" size="0.5" constant="false"/>"#;
    for (rules, before) in [(String::new(), 2.0), (format!("<listOfRules><rateRule variable=\"S\">{}</rateRule></listOfRules>", math("<cn>0</cn>")), 2.0)] {
        let assign = |v: &str| format!(r#"<eventAssignment variable="{v}">{}</eventAssignment>"#, math("<cn>0.2</cn>"));
        let body = format!(
            r#"<listOfCompartments>{c}</listOfCompartments><listOfSpecies>{SPECIES}</listOfSpecies>{rules}<listOfEvents>
            <event useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true">{}</trigger>
            <listOfEventAssignments>{}{}</listOfEventAssignments></event></listOfEvents>"#,
            math(r#"<apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol><cn>1</cn></apply>"#),
            assign("S"),
            assign("C")
        );
        let v = run(&doc("", &body), &[0.5, 2.0], &["S"]);
        assert!(close(v[0][0], before) && close(v[1][0], 0.5), "{v:?}");
    }
}
