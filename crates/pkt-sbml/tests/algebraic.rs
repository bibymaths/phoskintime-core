//! The reader's matching of algebraic rules to variables (invented documents).
use pkt_sbml::from_sbml;
use pkt_sbml::write::to_sbml_document;
use pkt_sbml::json::dumps;

fn document(parameters: &str, rules: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfParameters>{parameters}</listOfParameters><listOfRules>{rules}</listOfRules></model></sbml>"#
    )
}

fn parameter(id: &str, constant: bool) -> String {
    format!(r#"<parameter id="{id}" value="1" constant="{constant}"/>"#)
}

/// `0 = a + b`
fn rule(a: &str, b: &str) -> String {
    format!(
        r#"<algebraicRule><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><plus/><ci>{a}</ci><ci>{b}</ci></apply></math></algebraicRule>"#
    )
}

#[test]
fn rules_are_matched_to_variables_by_augmenting_paths() {
    // the first rule reads x and y, the second only x: the first must take y
    let p = parameter("x", false) + &parameter("y", false) + &parameter("c", true);
    let out = dumps(&from_sbml(&document(&p, &(rule("x", "y") + &rule("x", "c")))).unwrap());
    assert!(out.contains(r#""algebraic_rules": [{"target": "y""#), "{out}");
    assert!(out.contains(r#"{"target": "x""#), "{out}");
}

#[test]
fn a_rule_without_a_variable_is_refused() {
    let p = parameter("x", false) + &parameter("c", true);
    for rules in [rule("c", "c"), rule("x", "c") + &rule("x", "c")] {
        let e = from_sbml(&document(&p, &rules)).unwrap_err().to_string();
        assert!(e.contains("index above 1"), "{e}");
    }
}

#[test]
fn the_writer_writes_the_rules_back() {
    let p = parameter("x", false) + &parameter("y", false) + &parameter("c", true);
    let model = from_sbml(&document(&p, &(rule("x", "y") + &rule("x", "c")))).unwrap();
    let written = to_sbml_document(&model).unwrap().text;
    let again = dumps(&from_sbml(&written).unwrap());
    assert!(again.contains(r#""algebraic_rules": [{"target": "y""#), "{written}\n{again}");
}
