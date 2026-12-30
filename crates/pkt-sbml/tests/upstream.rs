//! Failures reported against other SBML software (`docs/UPSTREAM_SBML_ISSUES.md`) that the reader must not have:
//! stack overflow on deep or wide math (libsbml#522, roadrunner#1437), entity expansion (libsbml#213), the
//! amount-only species of 0-D compartments after a change of level (libsbml#231), the `avogadro` csymbol
//! (sbml-specifications#428). The documents are invented. Tests run on 2 MB threads.

use pkt_sbml::from_sbml;
use pkt_sbml::write::to_sbml_level;

const M: &str = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;

fn l3(math: &str) -> String {
    format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfParameters><parameter id="x" value="1" constant="false"/><parameter id="k" value="1" constant="true"/></listOfParameters>
<listOfRules><assignmentRule variable="x"><math {M}>{math}</math></assignmentRule></listOfRules></model></sbml>"#
    )
}

fn l1(formula: &str) -> String {
    format!(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level1" level="1" version="2"><model name="m">
<listOfParameters><parameter name="x" value="1"/><parameter name="k" value="1"/></listOfParameters>
<listOfRules><parameterRule name="x" formula="{formula}"/></listOfRules></model></sbml>"#
    )
}

fn refused(doc: &str, want: &str) {
    match from_sbml(doc) {
        Ok(_) => panic!("read, wanted {want:?}"),
        Err(e) => assert!(e.to_string().contains(want), "{want:?}: {e}"),
    }
}

const N: usize = 100_000;

#[test]
fn deep_math_is_refused_not_overflowed() {
    let nested = format!("{}<ci>k</ci>{}", "<apply><exp/>".repeat(N), "</apply>".repeat(N));
    refused(&l3(&nested), "nested more than");
    refused(&l1(&format!("{}k{}", "exp(".repeat(N), ")".repeat(N))), "nested more than");
    refused(&l1(&format!("{}k{}", "(".repeat(N), ")".repeat(N))), "nested more than");
    refused(&l1(&format!("{}k", "-".repeat(N))), "nested more than");
    // left-associative chains are as deep as they are long
    refused(&l1(&vec!["k"; N].join(" - ")), "nested more than");
}

#[test]
fn a_wide_sum_is_read() {
    let sum = format!("<apply><plus/>{}</apply>", "<ci>k</ci>".repeat(N));
    from_sbml(&l3(&sum)).expect("an n-ary sum of 1e5 terms");
    from_sbml(&l1(&vec!["k"; N].join(" + "))).expect("a Level 1 sum of 1e5 terms");
}

#[test]
fn entities_are_not_expanded() {
    let doc = format!(
        r#"<?xml version="1.0"?><!DOCTYPE sbml [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">]>{}"#,
        l3("<ci>k</ci>").replace(r#"id="m""#, r#"id="m" name="&b;""#)
    );
    refused(&doc, "cannot read the SBML document");
}

/// A species in a 0-D compartment has no concentration: after a change of level it is an amount.
#[test]
fn zero_dimensional_species_stay_amounts() {
    let doc = from_sbml(
        r#"<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model id="m">
<listOfCompartments><compartment id="c" spatialDimensions="0" size="1"/></listOfCompartments>
<listOfSpecies><species id="S" compartment="c" initialAmount="3"/></listOfSpecies>
<listOfParameters><parameter id="k" value="1"/></listOfParameters>
<listOfReactions><reaction id="r" reversible="false"><listOfReactants><speciesReference species="S"/></listOfReactants>
<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>S</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>"#,
    )
    .expect("read");
    for (level, version) in [(3, 1), (3, 2)] {
        let w = to_sbml_level(&doc, level, version).expect("written").text;
        assert!(w.contains(r#"hasOnlySubstanceUnits="true""#), "{w}");
    }
}

/// `avogadro` is the value Level 3 fixes for it.
#[test]
fn avogadro_is_its_value() {
    let math = r#"<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/avogadro">NA</csymbol>"#;
    let got = pkt_sbml::json::dumps(&pkt_sbml::from_sbml(&l3(math)).unwrap());
    assert!(got.contains("6.02214179e+23"), "{got}");
}
