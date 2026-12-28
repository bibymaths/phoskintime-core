//! The converters (`pkt_sbml::convert`) on invented documents: what each changes, what it refuses, and that the
//! core model of the result is the source's where the converter keeps the mathematics.

use pkt_sbml::convert::{convert, Refusal};
use pkt_sbml::json::{dumps, J};

const L3V2: &str = "http://www.sbml.org/sbml/level3/version2/core";
const M: &str = "http://www.w3.org/1998/Math/MathML";

/// An L3V2 document with this model body.
fn doc(body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="{L3V2}" level="3" version="2">
  <model id="m">
{body}
  </model>
</sbml>"#
    )
}

fn math(inner: &str) -> String {
    format!(r#"<math xmlns="{M}">{inner}</math>"#)
}

const COMPARTMENT: &str = r#"<listOfCompartments><compartment id="c" size="2" constant="true" spatialDimensions="3"/></listOfCompartments>"#;

fn species(ids: &[&str]) -> String {
    let s: String = ids
        .iter()
        .map(|id| format!(r#"<species id="{id}" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>"#))
        .collect();
    format!("<listOfSpecies>{s}</listOfSpecies>")
}

fn params(ps: &[(&str, f64, bool)]) -> String {
    let s: String = ps.iter().map(|(id, v, c)| format!(r#"<parameter id="{id}" value="{v}" constant="{c}"/>"#)).collect();
    format!("<listOfParameters>{s}</listOfParameters>")
}

/// The core model without its `source` (the text's hash differs).
fn core(text: &str) -> J {
    let mut j = pkt_sbml::from_sbml(text).unwrap_or_else(|e| panic!("{e}\n{text}"));
    j.set("source", J::Null);
    j
}

fn ok(text: &str, converter: &str, options: &str) -> String {
    convert(text, converter, options).unwrap_or_else(|e| panic!("{e}\n{:?}\n{text}", e.issues)).text
}

// ---------------------------------------------------------------------------------------------------- functions

fn with_functions() -> String {
    let f = math("<lambda><bvar><ci>x</ci></bvar><bvar><ci>y</ci></bvar><apply><minus/><ci>x</ci><ci>y</ci></apply></lambda>");
    let g = math("<lambda><bvar><ci>x</ci></bvar><apply><times/><cn>2</cn><apply><ci>f</ci><ci>x</ci><cn>1</cn></apply></apply></lambda>");
    let law = math("<apply><times/><ci>k</ci><apply><ci>f</ci><ci>B</ci><ci>A</ci></apply><apply><ci>g</ci><ci>A</ci></apply></apply>");
    doc(&format!(
        r#"<listOfFunctionDefinitions><functionDefinition id="f">{f}</functionDefinition><functionDefinition id="g">{g}</functionDefinition></listOfFunctionDefinitions>
{COMPARTMENT}{}{}
<listOfReactions><reaction id="R" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw>{law}</kineticLaw></reaction></listOfReactions>"#,
        species(&["A", "B"]),
        params(&[("k", 0.5, true)])
    ))
}

#[test]
fn expand_function_definitions_inlines_every_call_at_once() {
    let src = with_functions();
    let out = ok(&src, "expandFunctionDefinitions", "");
    assert!(!out.contains("functionDefinition"), "{out}");
    assert!(!out.contains("<ci> f </ci>") && !out.contains("<ci>f</ci>"), "{out}");
    // f(B, A) = B - A: the arguments are substituted at once (libsbml#299)
    assert_eq!(dumps(&core(&out)), dumps(&core(&src)));
    let c = core(&out);
    let law = &c.get("reactions").and_then(|r| r.as_arr()).expect("reactions")[0];
    let rate = dumps(law.get("rate").expect("rate"));
    assert!(rate.contains(r#"["-", "B", "A"]"#), "{rate}");
}

#[test]
fn expand_function_definitions_skip_ids_keeps_them() {
    let out = ok(&with_functions(), "expandFunctionDefinitions", r#"{"options": [{"key": "skipIds", "value": "f"}]}"#);
    assert!(out.contains(r#"<functionDefinition id="f">"#), "{out}");
    assert!(!out.contains(r#"<functionDefinition id="g">"#), "{out}");
}

/// Two elements with one id (rule 10301): libSBML's converters that check the document first refuse it.
fn duplicate_ids() -> String {
    with_functions().replace(r#"<parameter id="k" value="0.5" constant="true"/>"#, r#"<parameter id="k" value="0.5" constant="true"/><parameter id="A" value="1" constant="true"/>"#)
}

#[test]
fn expand_function_definitions_refuses_an_invalid_document() {
    let e = convert(&duplicate_ids(), "expandFunctionDefinitions", "").expect_err("refused");
    assert_eq!(e.refusal, Refusal::InvalidSource);
    assert!(e.issues.iter().any(|i| i.id == 10301), "{:?}", e.issues);
}

// ------------------------------------------------------------------------------------------- initial assignments

#[test]
fn expand_initial_assignments_sets_values() {
    let src = doc(&format!(
        r#"{COMPARTMENT}{}{}
<listOfInitialAssignments>
<initialAssignment symbol="p2">{}</initialAssignment>
<initialAssignment symbol="A">{}</initialAssignment>
<initialAssignment symbol="p3">{}</initialAssignment>
</listOfInitialAssignments>
<listOfRules><rateRule variable="r">{}</rateRule></listOfRules>"#,
        species(&["A"]),
        params(&[("p1", 3.0, true), ("p2", 0.0, true), ("p3", 0.0, true), ("r", 4.0, false)]),
        math("<apply><times/><cn>2</cn><ci>p1</ci></apply>"),
        // libsbml#524: log base 2
        math("<apply><log/><logbase><cn>2</cn></logbase><cn>8</cn></apply>"),
        // libsbml#491: a rate rule's variable has its initial value
        math("<apply><plus/><ci>r</ci><ci>p2</ci></apply>"),
        math("<cn>1</cn>")
    ));
    let out = ok(&src, "expandInitialAssignments", "");
    assert!(!out.contains("initialAssignment"), "{out}");
    let c = core(&out);
    let value = |id: &str| -> f64 {
        for part in ["constants", "discrete"] {
            for x in c.get(part).and_then(|v| v.as_arr()).expect("list") {
                if x.get("id").and_then(|i| i.as_str()) == Some(id) {
                    return x.get("value").and_then(|v| v.as_f64()).expect("value");
                }
            }
        }
        panic!("no {id}")
    };
    assert_eq!(value("p2"), 6.0);
    assert_eq!(value("p3"), 10.0);
    assert!(out.contains(r#"initialConcentration="3""#), "{out}");
}

// ------------------------------------------------------------------------------------------- local parameters

#[test]
fn promote_local_parameters_renames_and_avoids_clashes() {
    let law = math("<apply><times/><ci>k</ci><ci>k2</ci><ci>A</ci></apply>");
    let src = doc(&format!(
        r#"{COMPARTMENT}{}{}
<listOfReactions><reaction id="R" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw>{law}<listOfLocalParameters><localParameter id="k" value="2"/><localParameter id="k2" value="3"/></listOfLocalParameters></kineticLaw></reaction></listOfReactions>"#,
        species(&["A"]),
        params(&[("R_k", 7.0, true)])
    ));
    let out = ok(&src, "promoteLocalParameters", "");
    assert!(!out.contains("localParameter"), "{out}");
    assert!(out.contains(r#"<parameter id="R_k_1" value="2" constant="true"/>"#), "{out}");
    assert!(out.contains(r#"<parameter id="R_k2" value="3" constant="true"/>"#), "{out}");
    // libSBML removes them from the last on: R_k2 is added before R_k_1
    assert!(out.find("R_k2").expect("R_k2") < out.find("R_k_1").expect("R_k_1"), "{out}");
    let rate = dumps(core(&out).get("reactions").and_then(|r| r.as_arr()).expect("r")[0].get("rate").expect("rate"));
    assert!(rate.contains("R_k_1") && rate.contains("R_k2"), "{rate}");
}

// ---------------------------------------------------------------------------------------------------- sortRules

#[test]
fn sort_rules_orders_assignments_by_dependency() {
    let src = doc(&format!(
        r#"{}
<listOfInitialAssignments><initialAssignment symbol="q1">{}</initialAssignment><initialAssignment symbol="q2">{}</initialAssignment></listOfInitialAssignments>
<listOfRules>
<rateRule variable="r">{}</rateRule>
<assignmentRule variable="a">{}</assignmentRule>
<assignmentRule variable="b">{}</assignmentRule>
<assignmentRule variable="c">{}</assignmentRule>
</listOfRules>"#,
        params(&[("q1", 0.0, true), ("q2", 0.0, true), ("r", 0.0, false), ("a", 0.0, false), ("b", 0.0, false), ("c", 0.0, false)]),
        math("<apply><times/><cn>2</cn><ci>q2</ci></apply>"),
        math("<cn>1</cn>"),
        math("<ci>a</ci>"),
        math("<apply><plus/><ci>b</ci><cn>1</cn></apply>"),
        math("<apply><plus/><ci>c</ci><cn>1</cn></apply>"),
        math("<cn>1</cn>")
    ));
    let out = ok(&src, "sortRules", "");
    let at = |s: &str| out.find(s).unwrap_or_else(|| panic!("{s} in {out}"));
    // assignment rules first, each after what it reads, then the other rules
    assert!(at(r#"variable="c""#) < at(r#"variable="b""#));
    assert!(at(r#"variable="b""#) < at(r#"variable="a""#));
    assert!(at(r#"variable="a""#) < at(r#"variable="r""#));
    assert!(at(r#"symbol="q2""#) < at(r#"symbol="q1""#));
}

// --------------------------------------------------------------------------------------------- replaceReactions

#[test]
fn replace_reactions_writes_rate_rules() {
    let law = math("<apply><times/><ci>k</ci><ci>A</ci><ci>c</ci></apply>");
    let src = doc(&format!(
        r#"{COMPARTMENT}{}{}
<listOfReactions><reaction id="R" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<listOfProducts><speciesReference species="B" stoichiometry="2" constant="true"/></listOfProducts><kineticLaw>{law}</kineticLaw></reaction></listOfReactions>"#,
        species(&["A", "B"]),
        params(&[("k", 0.5, true)])
    ));
    let out = ok(&src, "replaceReactions", "");
    assert!(!out.contains("<reaction "), "{out}");
    let c = core(&out);
    let rules = c.get("rate_rules").and_then(|r| r.as_arr()).expect("rate rules");
    let targets: Vec<&str> = rules.iter().map(|r| r.get("target").and_then(|t| t.as_str()).expect("t")).collect();
    // products first, then reactants (libSBML's order)
    assert_eq!(targets, vec!["B", "A"]);
    // d[A]/dt = -(k A c) / c, d[B]/dt = 2 (k A c) / c: the same right-hand sides as the reaction's
    let rhs = dumps(&rules[1].get("math").expect("math").clone());
    assert!(rhs.contains(r#""/""#) && rhs.contains(r#""c""#), "{rhs}");
}

#[test]
fn replace_reactions_refuses_an_invalid_document() {
    assert_eq!(convert(&duplicate_ids(), "replaceReactions", "").expect_err("refused").refusal, Refusal::InvalidSource);
}

// ------------------------------------------------------------------------------------------------- replaceRateOf

#[test]
fn replace_rate_of_to_function_and_back() {
    let src = doc(&format!(
        r#"{}<listOfRules><rateRule variable="x">{}</rateRule><assignmentRule variable="y">{}</assignmentRule></listOfRules>"#,
        params(&[("x", 1.0, false), ("y", 0.0, false)]),
        math("<cn>2</cn>"),
        math(r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/rateOf"> rateOf </csymbol><ci>x</ci></apply>"#)
    ));
    let out = ok(&src, "replaceRateOf", "");
    assert!(out.contains(r#"<functionDefinition id="rateOf">"#), "{out}");
    assert!(out.contains(r#"definition="http://en.wikipedia.org/wiki/Derivative""#), "{out}");
    assert!(!out.contains("symbols/rateOf"), "{out}");
    let back = ok(&out, "replaceRateOf", r#"{"toFunction": "false"}"#);
    assert!(back.contains("symbols/rateOf"), "{back}");
    assert!(!back.contains("functionDefinition"), "{back}");
}

// ---------------------------------------------------------------------------------------------------- renameSIds

#[test]
fn rename_sids_renames_ids_and_references() {
    let law = math("<apply><times/><ci>k</ci><ci>A</ci></apply>");
    let src = doc(&format!(
        r#"{COMPARTMENT}{}{}
<listOfInitialAssignments><initialAssignment symbol="A">{}</initialAssignment></listOfInitialAssignments>
<listOfReactions><reaction id="R" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw>{law}<listOfLocalParameters><localParameter id="k" value="2"/></listOfLocalParameters></kineticLaw></reaction></listOfReactions>"#,
        species(&["A"]),
        params(&[("k", 1.0, true)]),
        math("<ci>k</ci>")
    ));
    let out = ok(&src, "renameSIds", r#"{"currentIds": "A,k,c", "newIds": "X,kk,cell"}"#);
    assert!(out.contains(r#"<species id="X" compartment="cell""#), "{out}");
    assert!(out.contains(r#"<speciesReference species="X""#), "{out}");
    assert!(out.contains(r#"<initialAssignment symbol="X">"#), "{out}");
    assert!(out.contains(r#"<parameter id="kk""#), "{out}");
    // the kinetic law's k is its local parameter: neither it nor its references are renamed
    assert!(out.contains(r#"<localParameter id="k""#), "{out}");
    let rate = dumps(core(&out).get("reactions").and_then(|r| r.as_arr()).expect("r")[0].get("rate").expect("rate"));
    assert!(rate.contains("R__k") && rate.contains("\"X\""), "{rate}");
    let ia = dumps(core(&out).get("initial_assignments").expect("ia"));
    assert!(ia.contains("\"kk\""), "{ia}");
    let bad = convert(&src, "renameSIds", r#"{"currentIds": "A", "newIds": "1x"}"#).expect_err("refused");
    assert_eq!(bad.refusal, Refusal::InvalidAttributeValue);
    let bad = convert(&src, "renameSIds", r#"{"currentIds": "A,k", "newIds": "X"}"#).expect_err("refused");
    assert_eq!(bad.refusal, Refusal::UnexpectedAttribute);
}
