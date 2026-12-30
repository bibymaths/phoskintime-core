//! SBML Level 2 (versions 1-5) read into the same core model as the Level 3 document of the same model
//! (ACCEPTANCE R, "SBML Level 2 reader"); what Level 2 does not have, or the format cannot express, is refused by
//! name. All documents are invented.

use pkt_sbml::{from_sbml, json::dumps, json::J};

const M: &str = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;
const TIME: &str = r#"<csymbol definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>"#;

fn l2(version: u32, body: &str) -> String {
    let ns = match version {
        1 => "http://www.sbml.org/sbml/level2".to_string(),
        v => format!("http://www.sbml.org/sbml/level2/version{v}"),
    };
    format!(r#"<sbml xmlns="{ns}" level="2" version="{version}"><model id="m">{body}</model></sbml>"#)
}

fn l3(body: &str) -> String {
    format!(r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="m">{body}</model></sbml>"#)
}

/// The model without its `source` (hash, level, version).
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

/// Defaults (compartment, species, parameter, stoichiometry, event flags), kinetic-law parameters,
/// a rational stoichiometryMath, a function definition, ignored type lists and units.
fn pair(version: u32) -> (String, String) {
    let math = |x: &str| format!("<math {M}>{x}</math>");
    let func = format!(
        r#"<listOfFunctionDefinitions><functionDefinition id="f">{}</functionDefinition></listOfFunctionDefinitions>"#,
        math("<lambda><bvar><ci>x</ci></bvar><apply><times/><ci>x</ci><ci>x</ci></apply></lambda>")
    );
    let ia = format!(
        r#"<listOfInitialAssignments><initialAssignment symbol="B">{}</initialAssignment></listOfInitialAssignments>"#,
        math("<apply><ci>f</ci><ci>A</ci></apply>")
    );
    let trigger = math(&format!("<apply><geq/>{TIME}<cn>2</cn></apply>"));
    let ev = |tr_attrs: &str, ev_attrs: &str| {
        format!(
            r#"<listOfEvents><event id="e"{ev_attrs}><trigger{tr_attrs}>{trigger}</trigger><listOfEventAssignments><eventAssignment variable="p">{}</eventAssignment></listOfEventAssignments></event></listOfEvents>"#,
            math("<cn>3</cn>")
        )
    };
    let rate = math("<apply><times/><ci>k</ci><ci>A</ci><ci>p</ci></apply>");
    let types = if version >= 2 {
        r#"<listOfCompartmentTypes><compartmentType id="ct"/></listOfCompartmentTypes><listOfSpeciesTypes><speciesType id="st"/></listOfSpeciesTypes>"#
    } else {
        ""
    };
    let units = r#"<listOfUnitDefinitions><unitDefinition id="substance"><listOfUnits><unit kind="mole"/></listOfUnits></unitDefinition></listOfUnitDefinitions>"#;
    let ia2 = if version >= 2 { ia.as_str() } else { "" };
    let two = l2(
        version,
        &format!(
            r#"{func}{units}{types}<listOfCompartments><compartment id="c" size="2"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3"/><species id="B" compartment="c" initialConcentration="1"/></listOfSpecies>
<listOfParameters><parameter id="p" value="1" constant="false"/><parameter id="q" value="4"/></listOfParameters>{ia2}
<listOfReactions><reaction id="r"><listOfReactants><speciesReference species="A"/></listOfReactants>
<listOfProducts><speciesReference species="B"><stoichiometryMath>{}</stoichiometryMath></speciesReference></listOfProducts>
<kineticLaw>{rate}<listOfParameters><parameter id="k" value="0.5"/></listOfParameters></kineticLaw></reaction></listOfReactions>{}"#,
            math(r#"<cn type="rational">3<sep/>2</cn>"#),
            ev("", "")
        ),
    );
    let three = l3(&format!(
        r#"{func}<listOfCompartments><compartment id="c" size="2" constant="true"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
<species id="B" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="p" value="1" constant="false"/><parameter id="q" value="4" constant="true"/></listOfParameters>{ia2}
<listOfReactions><reaction id="r" reversible="true" fast="false"><listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
<listOfProducts><speciesReference species="B" stoichiometry="1.5" constant="true"/></listOfProducts>
<kineticLaw>{rate}<listOfLocalParameters><localParameter id="k" value="0.5"/></listOfLocalParameters></kineticLaw></reaction></listOfReactions>{}"#,
        ev(r#" persistent="true" initialValue="true""#, r#" useValuesFromTriggerTime="true""#)
    ));
    (two, three)
}

#[test]
fn every_version_reads_as_the_level_3_model() {
    for v in 1..=5 {
        let (two, three) = pair(v);
        assert_eq!(model(&two), model(&three), "L2V{v}");
        let j = from_sbml(&two).unwrap();
        let source = j.get("source").unwrap();
        assert_eq!(source.get("sbml_level"), Some(&J::Int(2)));
        assert_eq!(source.get("sbml_version"), Some(&J::Int(v.into())));
    }
}

/// A species of a 0-dimensional compartment is an amount (Level 2: the attribute does not apply).
#[test]
fn zero_dimensional_compartment() {
    let body = |c: &str, s: &str| {
        format!(
            r#"<listOfCompartments><compartment id="c" size="4"{c}/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3"{s}/></listOfSpecies>"#
        )
    };
    assert_eq!(
        model(&l2(4, &body(r#" spatialDimensions="0""#, ""))),
        model(&l2(4, &body("", r#" hasOnlySubstanceUnits="true""#)))
    );
}

/// Without a size, a 0-dimensional compartment is refused as that: the model format has no compartment without a
/// value (its Level 3 form is refused too, as a value not set).
#[test]
fn zero_dimensional_compartment_without_size() {
    let body = r#"<listOfCompartments><compartment id="c" spatialDimensions="0"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3"/></listOfSpecies>"#;
    for v in 1..=5 {
        // nothing reads the missing size: the compartment is left out, its species an amount
        let got = model(&l2(v, body));
        assert!(got.contains(r#""constants": []"#), "{got}");
    }
    // another missing value keeps its own name, also beside a 0-dimensional compartment with a size
    let other = r#"<listOfCompartments><compartment id="c" spatialDimensions="0" size="1"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3"/></listOfSpecies>
<listOfParameters><parameter id="p"/></listOfParameters>"#;
    refused(&l2(4, other), "value not set and no initial assignment (p)");
}

#[test]
fn what_level_2_does_not_have_is_refused() {
    let math = |x: &str| format!("<math {M}>{x}</math>");
    let one = math("<cn>1</cn>");
    let rule = |x: &str| {
        format!(
            r#"<listOfParameters><parameter id="v" constant="false" value="0"/></listOfParameters><listOfRules><rateRule variable="v">{}</rateRule></listOfRules>"#,
            math(x)
        )
    };
    refused(&l2(4, &rule("<apply><max/><cn>1</cn><cn>2</cn></apply>")), "MathML <max> (not in SBML Level 2)");
    refused(
        &l2(4, &rule(r#"<csymbol definitionURL="http://www.sbml.org/sbml/symbols/avogadro">a</csymbol>"#)),
        "csymbol avogadro (not in SBML Level 2)",
    );
    assert!(from_sbml(&l2(4, &rule(r#"<apply><csymbol definitionURL="http://www.sbml.org/sbml/symbols/delay">d</csymbol><ci>v</ci><cn>1</cn></apply>"#))).is_ok());
    assert!(model(&l2(4, &rule("<apply><factorial/><cn>3</cn></apply>"))).contains("\"factorial\""));
    let kl = |extra: &str, sr: &str| {
        format!(
            r#"<listOfCompartments><compartment id="c" size="1"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="1"/></listOfSpecies>
<listOfParameters><parameter id="p" value="2"/></listOfParameters>
<listOfReactions><reaction id="r"><listOfReactants>{sr}</listOfReactants><kineticLaw>{one}{extra}</kineticLaw></reaction></listOfReactions>"#
        )
    };
    let plain = r#"<speciesReference species="A"/>"#;
    assert!(from_sbml(&l2(4, &kl("", plain))).is_ok());
    refused(&l2(4, &kl("<listOfLocalParameters/>", plain)), "<listOfLocalParameters> in <kineticLaw>");
    let sm = |x: &str| format!(r#"<speciesReference species="A"><stoichiometryMath>{}</stoichiometryMath></speciesReference>"#, math(x));
    // one that reads a symbol is the stoichiometry at every time
    assert!(model(&l2(4, &kl("", &sm("<ci>p</ci>")))).contains("r__stoichiometry_Reactants_0"));
    refused(&l2(4, &kl("", r#"<speciesReference species="A" denominator="2"/>"#)), "attribute 'denominator'");
    refused(
        &l2(4, &kl("", r#"<speciesReference species="A" stoichiometry="2"><stoichiometryMath/></speciesReference>"#)),
        "both",
    );
    let ev = |tr: &str, ev: &str, extra: &str| {
        format!(
            r#"<listOfEvents><event{ev}><trigger{tr}>{}</trigger>{extra}</event></listOfEvents>"#,
            math("<true/>")
        )
    };
    refused(&l2(4, &ev(r#" persistent="false""#, "", "")), "attribute 'persistent'");
    refused(&l2(4, &ev(r#" initialValue="false""#, "", "")), "attribute 'initialValue'");
    refused(&l2(3, &ev("", r#" useValuesFromTriggerTime="false""#, "")), "attribute 'useValuesFromTriggerTime'");
    assert!(from_sbml(&l2(4, &ev("", r#" useValuesFromTriggerTime="false""#, ""))).is_ok());
    assert!(model(&l2(4, &ev("", "", &format!("<delay>{one}</delay>")))).contains("\"delay\""));
    refused(&l2(4, &ev("", "", &format!("<priority>{one}</priority>"))), "<priority> in <event>");
    refused(&l2(1, "<listOfInitialAssignments/>"), "<listOfInitialAssignments> in <model>");
    refused(&l2(4, r#"<listOfCompartments><compartment id="c" volume="2"/></listOfCompartments>"#), "attribute 'volume'");
    refused(&l2(4, "<listOfParameters/><listOfParameters/>"), "a second <listOfParameters>");
    refused(&l2(4, r#"<listOfParameters xmlns="urn:x"/>"#), "another namespace");
    // a compartment a rule or an event changes (`constant` is true where absent, but it then changes)
    let c = r#"<listOfCompartments><compartment id="c" size="1"/></listOfCompartments>"#;
    assert!(model(&l2(4, &format!(r#"{c}<listOfRules><rateRule variable="c">{one}</rateRule></listOfRules>"#))).contains(r#"{"id": "c", "initial": 1.0}"#));
    let resize = format!(r#"<listOfEventAssignments><eventAssignment variable="c">{one}</eventAssignment></listOfEventAssignments>"#);
    assert!(model(&l2(4, &format!("{c}{}", ev("", "", &resize)))).contains(r#""discrete": [{"id": "c""#));
    // level and version must be the namespace's
    refused(&l2(4, "").replace(r#"version="4">"#, r#"version="3">"#), "namespace");
    refused(&l2(6, ""), "Levels 1, 2 and 3");
}

/// Ids that SBML gives a value and the model format does not (a reaction's rate, a species reference's
/// stoichiometry) are refused by that feature, not as unknown symbols.
#[test]
fn reaction_and_species_reference_ids_in_math_are_read() {
    let math = |x: &str| format!("<math {M}>{x}</math>");
    let body = |extra: &str| {
        format!(
            r#"<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
<listOfSpecies><species id="A" compartment="c" initialAmount="3" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters><parameter id="p" value="1" constant="false"/></listOfParameters>{}
<listOfReactions><reaction id="J0" reversible="false" fast="false"><listOfReactants><speciesReference id="sr" species="A" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw>{}</kineticLaw></reaction></listOfReactions>{}"#,
            if extra.starts_with("<listOfInitialAssignments") || extra.starts_with("<listOfRules") { extra } else { "" },
            math("<ci>A</ci>"),
            if extra.starts_with("<listOfEvents") { extra } else { "" },
        )
    };
    let rule = |x: &str| {
        format!(r#"<listOfRules><assignmentRule variable="p">{}</assignmentRule></listOfRules>"#, math(&format!("<ci>{x}</ci>")))
    };
    let delay = |x: &str| {
        format!(
            r#"<listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger persistent="true" initialValue="true">{}</trigger><delay>{}</delay></event></listOfEvents>"#,
            math(&format!("<apply><geq/>{TIME}<cn>2</cn></apply>")),
            math(&format!("<ci>{x}</ci>"))
        )
    };
    let initial = |symbol: &str| {
        format!(
            r#"<listOfInitialAssignments><initialAssignment symbol="{symbol}">{}</initialAssignment></listOfInitialAssignments>"#,
            math("<cn>2</cn>")
        )
    };
    // a reaction id is its rate, a species reference id its stoichiometry
    assert!(model(&l3(&body(&rule("J0")))).contains(r#"{"target": "p", "math": "A"}"#));
    assert!(model(&l3(&body(&delay("J0")))).contains(r#""delay": "A""#));
    for text in [rule("sr"), delay("sr"), initial("sr")] {
        assert!(model(&l3(&body(&text))).contains(r#""id": "sr""#), "{text}");
    }
    // another unknown symbol stays one
    refused(&l3(&body(&rule("zz"))), "unknown symbol 'zz'");
}
