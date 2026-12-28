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

#[test]
fn rename_sids_follows_comp_port_references() {
    let rule = math("<cn>2</cn>");
    let src = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1" level="3" version="1" comp:required="true">
  <model id="top">
    <listOfParameters><parameter id="q" constant="false"><comp:listOfReplacedElements><comp:replacedElement comp:portRef="q" comp:submodelRef="S"/></comp:listOfReplacedElements></parameter></listOfParameters>
    <comp:listOfSubmodels><comp:submodel comp:id="S" comp:modelRef="inner"/></comp:listOfSubmodels>
  </model>
  <comp:listOfModelDefinitions>
    <comp:modelDefinition id="inner">
      <listOfParameters><parameter id="q" constant="false"/></listOfParameters>
      <listOfRules><assignmentRule variable="q">{rule}</assignmentRule></listOfRules>
      <comp:listOfPorts><comp:port comp:idRef="q" comp:id="q"/></comp:listOfPorts>
    </comp:modelDefinition>
  </comp:listOfModelDefinitions>
</sbml>"#
    );
    let out = ok(&src, "renameSIds", r#"{"currentIds": "q", "newIds": "r"}"#);
    assert!(out.contains(r#"comp:portRef="r""#), "{out}");
    assert!(out.contains(r#"comp:id="r""#), "{out}");
    ok(&out, "flatten comp", "");
}

// ----------------------------------------------------------------------------------------------------- packages

const FBC1: &str = "http://www.sbml.org/sbml/level3/version1/fbc/version1";
const FBC2: &str = "http://www.sbml.org/sbml/level3/version1/fbc/version2";
const DISTRIB: &str = "http://www.sbml.org/sbml/level3/version1/distrib/version1";

fn fbc2() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:fbc="{FBC2}" level="3" version="1" fbc:required="false">
  <model fbc:strict="true">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" fbc:charge="1" fbc:chemicalFormula="H2O"/></listOfSpecies>
    <listOfParameters><parameter id="lb" value="-1000" constant="true"/><parameter id="ub" value="1000.5" constant="true"/><parameter id="z" value="0" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="R1" reversible="true" fast="false" fbc:lowerFluxBound="lb" fbc:upperFluxBound="ub">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <fbc:geneProductAssociation fbc:id="ga1">
          <fbc:or><fbc:and><fbc:geneProductRef fbc:geneProduct="g1"/><fbc:geneProductRef fbc:geneProduct="g2"/></fbc:and><fbc:geneProductRef fbc:geneProduct="g3"/></fbc:or>
        </fbc:geneProductAssociation>
      </reaction>
      <reaction id="R2" reversible="false" fast="false" fbc:lowerFluxBound="z" fbc:upperFluxBound="ub">
        <listOfProducts><speciesReference species="A" stoichiometry="1" constant="true"/></listOfProducts>
        <fbc:geneProductAssociation><fbc:geneProductRef fbc:geneProduct="g1"/></fbc:geneProductAssociation>
      </reaction>
    </listOfReactions>
    <fbc:listOfObjectives fbc:activeObjective="o"><fbc:objective fbc:id="o" fbc:type="maximize"><fbc:listOfFluxObjectives><fbc:fluxObjective fbc:reaction="R1" fbc:coefficient="1"/></fbc:listOfFluxObjectives></fbc:objective></fbc:listOfObjectives>
    <fbc:listOfGeneProducts><fbc:geneProduct fbc:id="g1" fbc:label="b0001.1"/><fbc:geneProduct fbc:id="g2" fbc:label="g-2"/><fbc:geneProduct fbc:id="g3" fbc:label="g3"/></fbc:listOfGeneProducts>
  </model>
</sbml>"#
    )
}

fn fbc1() -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:fbc="{FBC1}" level="3" version="1" fbc:required="false">
  <model>
    <annotation>
      <listOfGeneAssociations xmlns="{FBC1}">
        <geneAssociation id="ga1" reaction="J0"><or><gene reference="b111"/><and><gene reference="x-2"/><gene reference="b111"/></and></or></geneAssociation>
      </listOfGeneAssociations>
    </annotation>
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/><species id="B" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfReactions>
      <reaction id="J0" reversible="false" fast="false">
        <listOfReactants><speciesReference species="A" constant="true" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" constant="true" stoichiometry="1"/></listOfProducts>
      </reaction>
      <reaction id="J1" reversible="true" fast="false">
        <listOfReactants><speciesReference species="B" constant="true" stoichiometry="1"/></listOfReactants>
      </reaction>
    </listOfReactions>
    <fbc:listOfFluxBounds>
      <fbc:fluxBound fbc:id="bound1" fbc:reaction="J0" fbc:operation="equal" fbc:value="10"/>
      <fbc:fluxBound fbc:id="bound2" fbc:reaction="J1" fbc:operation="lessEqual" fbc:value="5"/>
    </fbc:listOfFluxBounds>
    <fbc:listOfObjectives fbc:activeObjective="obj1">
      <fbc:objective fbc:id="obj1" fbc:type="maximize"><fbc:listOfFluxObjectives><fbc:fluxObjective fbc:reaction="J0" fbc:coefficient="1"/></fbc:listOfFluxObjectives></fbc:objective>
    </fbc:listOfObjectives>
  </model>
</sbml>"#
    )
}

#[test]
fn strip_package_removes_its_elements_attributes_and_namespace() {
    let out = ok(&fbc2(), "stripPackage", r#"{"stripPackage":"true","package":"fbc"}"#);
    assert!(!out.contains("fbc"), "{out}");
    assert!(out.contains(r#"<parameter id="ub" value="1000.5" constant="true"/>"#), "{out}");
    // a package the document does not use: unchanged
    assert_eq!(ok(&fbc2(), "stripPackage", r#"{"stripPackage":"true","package":"layout"}"#), fbc2());
}

#[test]
fn fbc_v2_to_v1_writes_flux_bounds_and_gene_associations() {
    let out = ok(&fbc2(), "convert fbc v2 to fbc v1", r#"{"convert fbc v2 to fbc v1":"true"}"#);
    assert!(out.contains(FBC1) && !out.contains(FBC2), "{out}");
    for b in [
        // every digit kept, in the shortest form that reads back as the same double (libSBML writes %.15g)
        r#"<fbc:fluxBound fbc:reaction="R1" fbc:operation="greaterEqual" fbc:value="-1e3"/>"#,
        r#"<fbc:fluxBound fbc:reaction="R1" fbc:operation="lessEqual" fbc:value="1000.5"/>"#,
        r#"<fbc:fluxBound fbc:reaction="R2" fbc:operation="greaterEqual" fbc:value="0"/>"#,
    ] {
        assert!(out.contains(b), "{b}\n{out}");
    }
    assert!(out.contains(r#"<geneAssociation reaction="R1">"#) && out.contains(r#"<gene reference="g-2"/>"#), "{out}");
    assert!(!out.contains("geneProduct") && !out.contains("strict") && !out.contains("FluxBound="), "{out}");
    assert!(out.find("listOfObjectives").unwrap() < out.find("listOfFluxBounds").unwrap(), "{out}");
}

#[test]
fn fbc_v1_to_v2_writes_bound_parameters_and_gene_products() {
    let out = ok(&fbc1(), "convert fbc v1 to fbc v2", r#"{"convert fbc v1 to fbc v2":"true"}"#);
    assert!(out.contains(FBC2) && !out.contains(FBC1), "{out}");
    for p in [
        r#"<parameter sboTerm="SBO:0000625" id="fb_J0_equal" value="10" constant="true"/>"#,
        r#"<parameter sboTerm="SBO:0000625" id="fb_J1_lessEqual" value="5" constant="true"/>"#,
        r#"<parameter sboTerm="SBO:0000626" id="fb_default_lower" value="-INF" constant="true"/>"#,
        r#"fbc:lowerFluxBound="fb_J0_equal" fbc:upperFluxBound="fb_J0_equal""#,
        r#"fbc:upperFluxBound="fb_J1_lessEqual" fbc:lowerFluxBound="fb_default_lower""#,
        r#"<fbc:geneProduct fbc:id="gp_b__ONE____ONE____ONE__" fbc:label="b111"/>"#,
        r#"<fbc:geneProduct fbc:id="gp_x__MINUS____TWO__" fbc:label="x-2"/>"#,
        r#"<model fbc:strict="true">"#,
    ] {
        assert!(out.contains(p), "{p}\n{out}");
    }
    assert!(!out.contains("annotation") && !out.contains("fluxBound"), "{out}");
    assert_eq!(out.matches("<fbc:geneProduct ").count(), 2, "{out}");
}

fn with_distrib(call: &str, extra: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:distrib="{DISTRIB}" level="3" version="1" distrib:required="true">
  <model>
    <listOfParameters>{extra}<parameter id="p" constant="false"/><parameter id="q" constant="false"/></listOfParameters>
    <listOfRules>
      <assignmentRule variable="p">{}</assignmentRule>
      <assignmentRule variable="q">{}</assignmentRule>
    </listOfRules>
  </model>
</sbml>"#,
        math(call),
        math(r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/distrib/normal">normal</csymbol><cn>0</cn><cn>1</cn></apply>"#)
    )
}

#[test]
fn distrib_to_annotations_writes_function_definitions() {
    let call = r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/distrib/uniform">uniform</csymbol><cn>1</cn><cn>3</cn></apply>"#;
    let out = ok(&with_distrib(call, r#"<parameter id="uniform" value="1" constant="true"/>"#), "convert distrib to annotations", r#"{"convert distrib to annotations":"true","writeMeans":"true"}"#);
    assert!(!out.contains(DISTRIB) && !out.contains("distrib:") && !out.contains("csymbol"), "{out}");
    assert!(out.contains(r#"<functionDefinition id="uniform1">"#) && out.contains(r#"<functionDefinition id="normal">"#), "{out}");
    assert!(out.contains(r#"definition="http://en.wikipedia.org/wiki/Uniform_distribution_(continuous)""#), "{out}");
    assert_eq!(out.matches("<functionDefinition ").count(), 2, "{out}");
    let j = core(&out);
    // the core reader expands the function: p = (1 + 3) / 2
    let text = dumps(&j);
    assert!(text.contains(r#""target": "p", "math": ["/", ["+", 1.0, 3.0], 2.0]"#), "{text}");
    // a call with the other number of arguments has no annotation form
    let call = r#"<apply><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/distrib/normal">normal</csymbol><cn>1</cn><cn>3</cn><cn>0</cn><cn>5</cn></apply>"#;
    let e = convert(&with_distrib(call, ""), "convert distrib to annotations", r#"{"convert distrib to annotations":"true"}"#).unwrap_err();
    assert_eq!(e.refusal, Refusal::Failed);
}

fn varying(rule: &str) -> String {
    let law = math("<apply><times/><ci>k</ci><ci>A</ci><ci>c</ci></apply>");
    doc(&format!(
        r#"<listOfCompartments><compartment id="c" size="2" constant="false" spatialDimensions="3"/></listOfCompartments>{}{}
<listOfRules>{rule}</listOfRules>
<listOfReactions><reaction id="r" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants><kineticLaw>{law}</kineticLaw></reaction></listOfReactions>"#,
        species(&["A"]),
        params(&[("k", 0.5, true), ("v", 1.0, false)])
    ))
}

#[test]
fn replace_reactions_dilutes_in_a_growing_compartment() {
    let out = ok(&varying(&format!(r#"<rateRule variable="c">{}</rateRule>"#, math("<cn>0.1</cn>"))), "replaceReactions", r#"{"replaceReactions":"true"}"#);
    // the core model refuses changing compartments; the rule as written: d[A]/dt = -(k A c)/c - A (0.1 / c)
    let rule: String = out[out.find(r#"<rateRule variable="A">"#).expect("rule")..].split("</rateRule>").next().unwrap().split_whitespace().collect();
    assert_eq!(
        rule,
        r#"<rateRulevariable="A"><mathxmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><apply><times/><apply><minus/><cn>1</cn></apply><apply><divide/><apply><times/><ci>k</ci><ci>A</ci><ci>c</ci></apply><ci>c</ci></apply></apply><apply><times/><ci>A</ci><apply><divide/><cn>0.1</cn><ci>c</ci></apply></apply></apply></math>"#
    );
    // a size set by an assignment rule has no dV/dt to write: refused by name
    let e = convert(&varying(&format!(r#"<assignmentRule variable="c">{}</assignmentRule>"#, math("<ci>v</ci>"))), "replaceReactions", r#"{"replaceReactions":"true"}"#).unwrap_err();
    assert_eq!(e.refusal, Refusal::Unsupported);
    assert!(e.message.contains("'A'") && e.message.contains("'c'"), "{}", e.message);
}

// ------------------------------------------------------------------------------------------------------- Level 1

fn level1(version: u32, reactions: &str, extra: &str) -> String {
    let (sp, sr) = if version == 1 { ("specie", "specieReference") } else { ("species", "speciesReference") };
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level1" level="1" version="{version}">
  <model name="m">
    <listOfCompartments><compartment name="c" volume="2"/></listOfCompartments>
    <listOfSpecies><{sp} name="A" compartment="c" initialAmount="1"/><{sp} name="B" compartment="c" initialAmount="0"/></listOfSpecies>
    <listOfParameters><parameter name="p" value="3"/></listOfParameters>
    {extra}
    <listOfReactions>{}</listOfReactions>
  </model>
</sbml>"#,
        reactions.replace("SR", sr)
    )
}

#[test]
fn promote_local_parameters_on_level_1_renames_the_formula() {
    let r = r#"<reaction name="R" reversible="false"><listOfReactants><SR species="A"/></listOfReactants><listOfProducts><SR species="B"/></listOfProducts>
<kineticLaw formula="k*A + p"><listOfParameters><parameter name="k" value="0.5"/></listOfParameters></kineticLaw></reaction>"#;
    let rule = r#"<listOfRules><parameterRule name="p" formula="uui(A,  2, 3)"/></listOfRules>"#;
    let src = level1(2, r, rule);
    let out = ok(&src, "promoteLocalParameters", "");
    assert!(out.contains(r#"<parameter name="R_k" value="0.5"/>"#), "{out}");
    assert!(out.contains(r#"formula="R_k * A + p""#), "{out}");
    // an element the converter did not change is written as it was read
    assert!(out.contains(r#"<parameterRule name="p" formula="uui(A,  2, 3)"/>"#), "{out}");
    pkt_sbml::from_sbml(&out).expect("the output reads");
}

#[test]
fn replace_reactions_on_level_1_writes_rate_rules_with_the_denominator() {
    let r = r#"<reaction name="R" reversible="false"><listOfReactants><SR specie="A" stoichiometry="3" denominator="10"/></listOfReactants><listOfProducts><SR specie="B"/></listOfProducts>
<kineticLaw formula="p*A*c"/></reaction>"#;
    let out = ok(&level1(2, &r.replace("specie=", "species="), ""), "replaceReactions", "");
    assert!(!out.contains("<reaction"), "{out}");
    // d[B]/dt = p A c / c; d[A]/dt = -(3/10) p A c / c (libSBML writes -3)
    assert!(out.contains(r#"<speciesConcentrationRule formula="p * A * c / c" species="B" type="rate"/>"#), "{out}");
    assert!(out.contains(r#"<speciesConcentrationRule formula="-0.3 * (p * A * c / c)" species="A" type="rate"/>"#), "{out}");
    // Level 1 Version 1 needs a reaction: the output would be invalid, so it is refused
    assert_eq!(convert(&level1(1, r, ""), "replaceReactions", "").expect_err("refused").refusal, Refusal::InvalidOutput);
}

#[test]
fn level_1_formulas_follow_libsbml_layout() {
    // grouping: right operands of the same precedence, unary minus, powers
    let r = r#"<reaction name="R" reversible="false"><listOfReactants><SR species="A"/></listOfReactants>
<kineticLaw formula="(p - (A - c)) / (c * A) ^ 2 * -(A + p) + log10(A) + sqrt(c) + log(p)"/></reaction>"#;
    let out = ok(&level1(2, r, ""), "replaceReactions", "");
    assert!(out.contains(r#"formula="-1 * (((p - (A - c)) / (c * A)^2 * -(A + p) + log10(A) + sqrt(c) + log(p)) / c)""#), "{out}");
}

// ---------------------------------------------------------------------------------------------------- units

fn units_doc(ns: &str, level: u32, version: u32, model_attrs: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="{ns}" level="{level}" version="{version}">
  <model id="m"{model_attrs}>
{body}
  </model>
</sbml>"#
    )
}

#[test]
fn units_converts_values_to_si_base_units() {
    let body = r#"<listOfUnitDefinitions>
  <unitDefinition id="mmol"><listOfUnits><unit kind="mole" exponent="1" scale="-3" multiplier="1"/></listOfUnits></unitDefinition>
  <unitDefinition id="per_s"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>
</listOfUnitDefinitions>
<listOfCompartments><compartment id="c" size="2" units="litre" spatialDimensions="3" constant="true"/></listOfCompartments>
<listOfSpecies>
  <species id="S" compartment="c" initialAmount="1" substanceUnits="mmol" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  <species id="T" compartment="c" initialConcentration="1" substanceUnits="mmol" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
</listOfSpecies>
<listOfParameters><parameter id="k" value="1" units="per_s" constant="true"/></listOfParameters>"#;
    let text = units_doc("http://www.sbml.org/sbml/level3/version1/core", 3, 1, r#" timeUnits="second" extentUnits="mole" substanceUnits="mole" volumeUnits="litre""#, body);
    let out = ok(&text, "units", "");
    // 2 litre = 2e-3 m^3, with a new definition for the model's volume units
    assert!(out.contains(r#"<compartment id="c" size="2e-3" units="unitSid_0""#), "{out}");
    assert!(out.contains(r#"volumeUnits="unitSid_0""#), "{out}");
    assert!(out.contains(r#"<unitDefinition id="unitSid_0">"#) && out.contains(r#"<unit kind="metre" exponent="3" scale="0" multiplier="1"/>"#), "{out}");
    // 1 mmol is 1e-3 mole (libSBML writes 2e-3: it multiplies an amount by its compartment's size)
    assert!(out.contains(r#"<species id="S" compartment="c" initialAmount="1e-3" substanceUnits="mole""#), "{out}");
    // 1 mmol/litre is 1 mole/m^3
    assert!(out.contains(r#"<species id="T" compartment="c" initialConcentration="1" substanceUnits="mole""#), "{out}");
    // the definition no longer used goes; one already in SI stays
    assert!(!out.contains(r#"id="mmol""#), "{out}");
    assert!(out.contains(r#"<parameter id="k" value="1" units="per_s""#), "{out}");
    // without removeUnusedUnits the old definition stays
    let kept = ok(&text, "units", r#"{"units": "true", "removeUnusedUnits": "false"}"#);
    assert!(kept.contains(r#"id="mmol""#), "{kept}");
}

#[test]
fn units_converts_with_one_rounding() {
    // 0.0171 l/kg is 1.71e-5 m^3/kg exactly (litre 1e-3, kg as gram x 1000: powers of ten, shifted); 70 /min is
    // 70/60 per second (one division)
    let body = r#"<listOfUnitDefinitions>
  <unitDefinition id="l_per_kg"><listOfUnits><unit kind="litre" exponent="1" scale="0" multiplier="1"/><unit kind="gram" exponent="-1" scale="0" multiplier="1000"/></listOfUnits></unitDefinition>
  <unitDefinition id="per_min"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="60"/></listOfUnits></unitDefinition>
</listOfUnitDefinitions>
<listOfParameters>
  <parameter id="f" value="0.0171" units="l_per_kg" constant="true"/>
  <parameter id="hr" value="70" units="per_min" constant="true"/>
</listOfParameters>"#;
    let out = ok(&units_doc("http://www.sbml.org/sbml/level2/version4", 2, 4, "", body), "units", "");
    assert!(out.contains(r#"<parameter id="f" value="1.71e-5" units="unitSid_0""#), "{out}");
    assert!(out.contains(&format!(r#"<parameter id="hr" value="{}" units="unitSid_1""#, 70.0f64 / 60.0)), "{out}");
}

#[test]
fn units_refuses_offsets_and_undeclared_units() {
    let body = r#"<listOfUnitDefinitions>
  <unitDefinition id="degC"><listOfUnits><unit kind="kelvin" exponent="1" scale="0" multiplier="1" offset="273.15"/></listOfUnits></unitDefinition>
</listOfUnitDefinitions>
<listOfParameters><parameter id="t" value="20" units="degC" constant="true"/></listOfParameters>"#;
    let e = convert(&units_doc("http://www.sbml.org/sbml/level2", 2, 1, "", body), "units", "").expect_err("refused");
    assert_eq!(e.refusal, Refusal::Unsupported, "{e}");
    // a parameter without units: its value cannot be converted (libSBML's 80701)
    let body = r#"<listOfParameters><parameter id="p" value="2" constant="true"/></listOfParameters>"#;
    let e = convert(&units_doc("http://www.sbml.org/sbml/level3/version2/core", 3, 2, "", body), "units", "").expect_err("refused");
    assert_eq!(e.refusal, Refusal::InvalidSource, "{e}");
}

const FBC3: &str = "http://www.sbml.org/sbml/level3/version1/fbc/version3";

fn fbc3(species_charge: &str, objective: &str, extra: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:fbc="{FBC3}" level="3" version="1" fbc:required="false">
  <model fbc:strict="false">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false" fbc:charge="{species_charge}"/></listOfSpecies>
    <listOfReactions><reaction id="J0" reversible="false" fast="false"><listOfReactants><speciesReference species="A" constant="true" stoichiometry="1"/></listOfReactants></reaction></listOfReactions>
    <fbc:listOfObjectives fbc:activeObjective="o">
      <fbc:objective fbc:id="o" fbc:type="maximize"><fbc:listOfFluxes>{objective}</fbc:listOfFluxes></fbc:objective>
    </fbc:listOfObjectives>{extra}
  </model>
</sbml>"#
    )
}

#[test]
fn fbc_v3_to_v1_keeps_charges_and_refuses_what_version_1_cannot_say() {
    let opts = r#"{"convert fbc v2 to fbc v1":"true"}"#;
    let linear = r#"<fbc:fluxObjective fbc:reaction="J0" fbc:coefficient="1" fbc:variableType="linear"/>"#;
    let out = ok(&fbc3("2", linear, ""), "convert fbc v2 to fbc v1", opts);
    // the charge kept (libSBML writes 0), version 3's variableType gone, the list named as libSBML writes it
    assert!(out.contains(r#"fbc:charge="2""#) && !out.contains("variableType"), "{out}");
    assert!(out.contains("<fbc:listOfFluxObjectives>") && !out.contains("listOfFluxes"), "{out}");
    for (charge, objective, extra, what) in [
        ("2.5", linear, "", "not an integer"),
        ("2", r#"<fbc:fluxObjective fbc:reaction="J0" fbc:coefficient="1" fbc:variableType="quadratic" fbc:reaction2="J0"/>"#, "", "quadratic"),
        ("2", linear, r#"<fbc:listOfUserDefinedConstraints><fbc:userDefinedConstraint fbc:id="u" fbc:lowerBound="l" fbc:upperBound="h"/></fbc:listOfUserDefinedConstraints>"#, "user-defined"),
    ] {
        let e = convert(&fbc3(charge, objective, extra), "convert fbc v2 to fbc v1", opts).expect_err("refused");
        assert_eq!(e.refusal, Refusal::Unsupported, "{e}");
        assert!(e.to_string().contains(what), "{e}");
    }
}

#[test]
fn strip_package_fbc_v1_removes_its_gene_associations() {
    let out = ok(&fbc1(), "stripPackage", r#"{"stripPackage":"true","package":"fbc"}"#);
    assert!(!out.contains("fbc") && !out.contains("geneAssociation") && !out.contains("<annotation"), "{out}");
}

#[test]
fn expanded_initial_assignment_of_a_zero_dimensional_species_is_its_amount() {
    let body = format!(
        r#"<listOfCompartments><compartment id="z" spatialDimensions="0"/></listOfCompartments>
<listOfSpecies><species id="S" compartment="z" initialAmount="1"/></listOfSpecies>
<listOfInitialAssignments><initialAssignment symbol="S">{}</initialAssignment></listOfInitialAssignments>"#,
        math("<cn>2.5</cn>")
    );
    let text = units_doc("http://www.sbml.org/sbml/level2/version4", 2, 4, "", &body);
    let out = ok(&text, "expandInitialAssignments", "");
    // libSBML writes initialConcentration="2.5", which a zero-dimensional compartment's species cannot have (20604)
    assert!(out.contains(r#"<species id="S" compartment="z" initialAmount="2.5"/>"#), "{out}");
}

// -------------------------------------------------------------------------------------------------- inferUnits

fn l3(head: &str, body: &str) -> String {
    doc(body).replace(r#"<model id="m">"#, &format!(r#"<model id="m" {head}>"#))
}

/// The units attribute of parameter `id`.
fn units_of<'a>(out: &'a str, id: &str) -> Option<&'a str> {
    let p = out.split('<').find(|t| t.starts_with("parameter ") && t.contains(&format!(r#"id="{id}""#)))?;
    p.split(r#" units=""#).nth(1)?.split('"').next()
}

#[test]
fn infer_units_from_the_one_unknown_of_a_formula() {
    let rule = math("<apply><times/><ci>k</ci><ci>S</ci></apply>");
    let src = l3(
        r#"substanceUnits="mole" volumeUnits="litre" timeUnits="second""#,
        &format!(
            r#"<listOfCompartments><compartment id="c" size="1" constant="true" spatialDimensions="3"/></listOfCompartments>
<listOfSpecies><species id="S" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="k" value="2" constant="true"/><parameter id="y" value="0" constant="false" units="mole"/></listOfParameters>
<listOfRules><assignmentRule variable="y">{rule}</assignmentRule></listOfRules>"#
        ),
    );
    // k * S = y in mole with S in mole: k is a pure number
    assert_eq!(units_of(&ok(&src, "inferUnits", ""), "k"), Some("dimensionless"));
    // the same as a rate of change: k is per second, a new unit definition
    let rate = src.replace("assignmentRule", "rateRule");
    let out = ok(&rate, "inferUnits", "");
    assert_eq!(units_of(&out, "k"), Some("unitSid_0"), "{out}");
    assert!(out.contains(r#"<unit kind="second" exponent="-1""#), "{out}");
    assert_eq!(dumps(&core(&out)), dumps(&core(&rate)));
    // without time units the rate says nothing about k
    let none = rate.replace(r#" timeUnits="second""#, "");
    assert_eq!(ok(&none, "inferUnits", ""), none);
}

#[test]
fn infer_units_takes_nothing_from_time_without_units() {
    let rule = math(r#"<apply><times/><ci>k</ci><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol></apply>"#);
    let src = l3(
        "",
        &format!(
            r#"<listOfParameters><parameter id="k" value="2" constant="true"/><parameter id="y" constant="false" units="mole"/></listOfParameters>
<listOfRules><assignmentRule variable="y">{rule}</assignmentRule></listOfRules>"#
        ),
    );
    assert_eq!(ok(&src, "inferUnits", ""), src);
    // with time units k is mole per second
    let timed = src.replace(r#"<model id="m" >"#, r#"<model id="m" timeUnits="second">"#);
    assert_eq!(units_of(&ok(&timed, "inferUnits", ""), "k"), Some("unitSid_0"));
}

#[test]
fn fbc_to_cobra_names_what_it_drops() {
    let fbc = "http://www.sbml.org/sbml/level3/version1/fbc/version2";
    let src = format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:fbc="{fbc}" level="3" version="1" fbc:required="false">
<model id="m" fbc:strict="false">
<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
<listOfSpecies><species id="S" compartment="c" initialAmount="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="lo" value="-3" constant="true"/><parameter id="hi" value="7" constant="true"/></listOfParameters>
<listOfReactions><reaction id="r" reversible="true" fast="false" fbc:lowerFluxBound="lo" fbc:upperFluxBound="hi">
<listOfReactants><speciesReference species="S" constant="true"/></listOfReactants>
<kineticLaw>{law}</kineticLaw></reaction></listOfReactions>
<fbc:listOfObjectives fbc:activeObjective="o"><fbc:objective fbc:id="o" fbc:type="minimize" fbc:name="n">
<fbc:listOfFluxObjectives><fbc:fluxObjective fbc:reaction="r" fbc:coefficient="2"/></fbc:listOfFluxObjectives></fbc:objective></fbc:listOfObjectives>
</model></sbml>"#,
        law = math("<cn>5</cn>")
    );
    let out = convert(&src, "convert fbc to cobra", "").unwrap_or_else(|e| panic!("{e}"));
    let all = out.dropped.join("; ");
    for what in ["kinetic law of reaction 'r'", "name of the fbc objective 'o'", "objective 'o' is minimised", "stoichiometry of 'S' is not set"] {
        assert!(all.contains(what), "{what}: {all}");
    }
    assert!(out.text.contains(r#"id="LOWER_BOUND" value="-3""#) && out.text.contains(r#"id="UPPER_BOUND" value="7""#), "{}", out.text);
    assert!(out.text.contains("parameterId_0") && !out.text.contains("fbc"), "{}", out.text);
}

#[test]
fn flatten_comp_prefixes_replaces_converts_and_deletes() {
    let comp = "http://www.sbml.org/sbml/level3/version1/comp/version1";
    let species = |id: &str, extra: &str| {
        format!(r#"<species id="{id}" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false">{extra}</species>"#)
    };
    let compartment = r#"<listOfCompartments><compartment id="c" size="1" constant="true" spatialDimensions="3"/></listOfCompartments>"#;
    let src = format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:comp="{comp}" level="3" version="1" comp:required="true">
<model id="top">{compartment}
<listOfSpecies>{top_species}</listOfSpecies>
<listOfParameters><parameter id="tc" value="2" constant="true"/></listOfParameters>
<comp:listOfSubmodels><comp:submodel comp:id="a" comp:modelRef="sub" comp:timeConversionFactor="tc">
<comp:listOfDeletions><comp:deletion comp:idRef="gone"/></comp:listOfDeletions></comp:submodel></comp:listOfSubmodels>
</model>
<comp:listOfModelDefinitions><comp:modelDefinition id="sub">{compartment}
<listOfSpecies>{sub_species}</listOfSpecies>
<listOfParameters><parameter id="k" value="3" constant="true"/><parameter id="gone" value="1" constant="true"/></listOfParameters>
<listOfReactions><reaction id="r" reversible="false" fast="false">
<listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw>{law}</kineticLaw></reaction></listOfReactions>
</comp:modelDefinition></comp:listOfModelDefinitions></sbml>"#,
        top_species = species("Y", r#"<comp:listOfReplacedElements><comp:replacedElement comp:idRef="X" comp:submodelRef="a"/></comp:listOfReplacedElements>"#),
        sub_species = species("X", ""),
        law = math("<apply><times/><ci>k</ci><ci>X</ci></apply>")
    );
    let out = convert(&src, "flatten comp", "").unwrap_or_else(|e| panic!("{e}")).text;
    assert!(!out.contains("comp:") && !out.contains("gone") && !out.contains("a__X"), "{out}");
    for what in [r#"id="a__r""#, r#"id="a__k""#, r#"species="Y""#, r#"id="a__c""#] {
        assert!(out.contains(what), "{what}: {out}");
    }
    // the law over the time factor, in the flattened names
    let flat: String = out.split_whitespace().collect();
    assert!(flat.contains("<divide/><cntype=\"integer\">1</cn><ci>tc</ci>") && flat.contains("<ci>a__k</ci><ci>Y</ci>"), "{out}");
}

/// Two `listOfFluxBounds` in one model (fbc rule 2020201): both are read, so no bound is lost.
#[test]
fn a_second_list_of_flux_bounds_is_read_too() {
    let text = format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:fbc="{FBC1}" level="3" version="1" fbc:required="false">
  <model>
    <listOfCompartments><compartment id="c" constant="true" size="1"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfReactions>
      <reaction id="R1" reversible="false" fast="false"><listOfReactants><speciesReference species="A" constant="true" stoichiometry="1"/></listOfReactants></reaction>
      <reaction id="R2" reversible="false" fast="false"><listOfProducts><speciesReference species="A" constant="true" stoichiometry="1"/></listOfProducts></reaction>
    </listOfReactions>
    <fbc:listOfFluxBounds><fbc:fluxBound fbc:reaction="R1" fbc:operation="lessEqual" fbc:value="10"/></fbc:listOfFluxBounds>
    <fbc:listOfFluxBounds><fbc:fluxBound fbc:reaction="R2" fbc:operation="lessEqual" fbc:value="23"/></fbc:listOfFluxBounds>
  </model>
</sbml>"#
    );
    let cobra = ok(&text, "convert fbc to cobra", r#"{"convert fbc to cobra": "true"}"#);
    for bound in [r#"id="UPPER_BOUND" value="10""#, r#"id="UPPER_BOUND" value="23""#] {
        assert!(cobra.contains(bound), "{bound}\n{cobra}");
    }
    let v2 = ok(&text, "convert fbc v1 to fbc v2", r#"{"convert fbc v1 to fbc v2": "true"}"#);
    assert!(v2.contains("fb_R1_lessEqual") && v2.contains("fb_R2_lessEqual"), "{v2}");
}

/// `equal` after `greaterEqual` sets both sides: the upper bound is not lost behind the lower one already there.
#[test]
fn an_equal_flux_bound_after_a_lower_one_sets_both_sides() {
    let text = format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" xmlns:fbc="{FBC1}" level="3" version="1" fbc:required="false">
  <model>
    <listOfCompartments><compartment id="c" constant="true" size="1"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="c" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfReactions>
      <reaction id="R1" reversible="false" fast="false"><listOfReactants><speciesReference species="A" constant="true" stoichiometry="1"/></listOfReactants></reaction>
    </listOfReactions>
    <fbc:listOfFluxBounds>
      <fbc:fluxBound fbc:reaction="R1" fbc:operation="greaterEqual" fbc:value="10"/>
      <fbc:fluxBound fbc:reaction="R1" fbc:operation="equal" fbc:value="7"/>
    </fbc:listOfFluxBounds>
  </model>
</sbml>"#
    );
    let cobra = ok(&text, "convert fbc to cobra", r#"{"convert fbc to cobra": "true"}"#);
    for bound in [r#"id="LOWER_BOUND" value="7""#, r#"id="UPPER_BOUND" value="7""#] {
        assert!(cobra.contains(bound), "{bound}\n{cobra}");
    }
}
