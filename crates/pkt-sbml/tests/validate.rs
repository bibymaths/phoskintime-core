//! The validator on the committed invented fixtures (`tests/fixtures/validate`): a file `NNNNN-fail-*.xml` is
//! broken against rule NNNNN and must report it; a file `pass-*.xml` must report nothing. A fixture's options, if not
//! the default, are in `NAME.options.json`. The exact agreement with libSBML on these and the other documents is the
//! gate's (`gates/x3_validator.py`).

use std::path::Path;

use pkt_sbml::validate::{implemented, issues_json, validate, Options, Severity};

#[test]
fn fixtures_report_their_rule() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/validate");
    let mut n = 0;
    let mut covered = std::collections::BTreeSet::new();
    for e in std::fs::read_dir(&dir).expect("fixtures") {
        let p = e.expect("entry").path();
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        if !name.ends_with(".xml") {
            continue;
        }
        let text = std::fs::read_to_string(&p).expect("read");
        // a fixture's options, if any, are in NAME.options.json (libSBML's category keys)
        let opts = match std::fs::read_to_string(p.with_extension("options.json")) {
            Ok(o) => Options::from_json(&o).expect("options"),
            Err(_) => Options::default(),
        };
        let issues = validate(&text, &opts);
        if let Some(rule) = name.split('-').next().and_then(|s| s.parse::<u32>().ok()) {
            assert!(issues.iter().any(|i| i.id == rule), "{name}: rule {rule} not reported: {}", issues_json(&issues));
            covered.insert(rule);
        } else if name.starts_with("pass-") {
            assert!(issues.is_empty(), "{name}: {}", issues_json(&issues));
        }
        n += 1;
    }
    assert!(n > 0);
    // at least one broken document per implemented rule of Level 3 Version 2
    let missing: Vec<u32> = implemented(3, 2).into_iter().filter(|r| !covered.contains(r)).collect();
    assert!(missing.is_empty(), "rules without a fixture: {missing:?}");
}

#[test]
fn options_from_json() {
    let o = Options::from_json(r#"{"LIBSBML_CAT_UNITS_CONSISTENCY": false}"#).expect("options");
    assert!(!o.units && o.general && o.strict_units);
    assert!(Options::from_json(r#"{"NOPE": true}"#).is_err());
    assert_eq!(Options::from_json("").expect("empty"), Options::default());
}

#[test]
fn json_shape() {
    let doc = r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m"><listOfParameters><parameter id="k" units="dimensionless" constant="true"/></listOfParameters></model></sbml>"#;
    let issues = validate(doc, &Options::default());
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].id, 80702);
    assert_eq!(issues[0].severity, Severity::Warning);
    let j: serde_json::Value = serde_json::from_str(&issues_json(&issues)).expect("json");
    assert_eq!(j[0]["errorId"], 80702);
    assert_eq!(j[0]["severity"], "warning");
    assert_eq!(j[0]["category"], "Modeling practice");
    assert_eq!(j[0]["package"], "core");
}

const HEAD: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m" timeUnits="second" extentUnits="mole" substanceUnits="mole"><listOfParameters><parameter id="x" value="1" units="dimensionless" constant="false"/><parameter id="y" value="1" units="dimensionless" constant="true"/></listOfParameters><listOfRules><assignmentRule variable="x"><math xmlns="http://www.w3.org/1998/Math/MathML">"#;
const TAIL: &str = "</math></assignmentRule></listOfRules></model></sbml>\n";

/// sbmlteam/libsbml#522: a sum of 10^5 terms (libSBML reads it as a tree 10^5 deep) and a math nested 10^5 levels
/// are checked without overflowing the stack, in about linear time.
#[test]
fn deep_and_wide_math_do_not_overflow() {
    let n = 100_000;
    let wide = format!("{HEAD}<apply><plus/>{}</apply>{TAIL}", "<ci>y</ci>".repeat(n));
    let deep = format!("{HEAD}{}<ci>y</ci>{}{TAIL}", "<apply><plus/><ci>y</ci>".repeat(n), "</apply>".repeat(n));
    for doc in [wide, deep] {
        let t = std::time::Instant::now();
        let issues = validate(&doc, &Options::default());
        assert!(issues.is_empty(), "{}", issues_json(&issues));
        assert!(t.elapsed().as_secs() < 60, "{:?}", t.elapsed());
    }
}

/// sbmlteam/libsbml#213: internal entities are expanded as libSBML's expat does, within its limit on their
/// amplification; external ones are never fetched (values from libSBML 5.22).
#[test]
fn entities_expand_as_libsbml_does() {
    let doc = |levels: usize, model: &str| {
        let mut dtd = String::from(r#"<!ENTITY a0 "aaaaaaaaaa">"#);
        for i in 1..levels {
            let refs = format!("&a{};", i - 1).repeat(10);
            dtd.push_str(&format!(r#"<!ENTITY a{i} "{refs}">"#));
        }
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE sbml [{dtd}]>\n<sbml xmlns=\"http://www.sbml.org/sbml/level3/version2/core\" level=\"3\" version=\"2\">{model}</sbml>"
        )
    };
    let issues = validate(&doc(3, r#"<model id="m" name="&a2;"/>"#), &Options::default());
    assert!(issues.is_empty(), "{}", issues_json(&issues));
    // 10^7 characters: past expat's limit, id 0 at expat's position
    let issues = validate(&doc(7, r#"<model id="m" name="&a6;"/>"#), &Options::default());
    assert_eq!(issues.len(), 1, "{}", issues_json(&issues));
    assert_eq!((issues[0].id, issues[0].severity), (0, Severity::Fatal));
    assert_eq!((issues[0].line, issues[0].column), (3, 82));
    // an external entity in an attribute value is refused
    let external = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE sbml [<!ENTITY e SYSTEM "x.xml">]>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m" name="&e;"/></sbml>"#;
    let issues = validate(external, &Options::default());
    assert_eq!(issues.len(), 1, "{}", issues_json(&issues));
    assert_eq!((issues[0].id, issues[0].line, issues[0].column), (1011, 3, 102));
}

/// The limit is found while expanding (10^9 characters are never built), and a chain of 10^5 entities, each the one
/// before, is expanded without overflowing the stack (libSBML reports nothing for it).
#[test]
fn entity_expansion_is_bounded() {
    let doc = |dtd: &str, model: &str| {
        format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE sbml [{dtd}]>\n<sbml xmlns=\"http://www.sbml.org/sbml/level3/version2/core\" level=\"3\" version=\"2\">{model}</sbml>"
        )
    };
    let mut nested = String::from(r#"<!ENTITY a0 "aaaaaaaaaa">"#);
    for i in 1..9 {
        nested.push_str(&format!(r#"<!ENTITY a{i} "{}">"#, format!("&a{};", i - 1).repeat(10)));
    }
    let mut chain = String::from(r#"<!ENTITY a0 "x">"#);
    for i in 1..100_000 {
        chain.push_str(&format!(r#"<!ENTITY a{i} "&a{};">"#, i - 1));
    }
    let notes = |e: &str| format!(r#"<model id="m"><notes><p xmlns="http://www.w3.org/1999/xhtml">&{e};</p></notes></model>"#);
    for model in [r#"<model id="m" name="&a8;"/>"#.to_string(), notes("a8")] {
        let t = std::time::Instant::now();
        let issues = validate(&doc(&nested, &model), &Options::default());
        assert_eq!(issues.iter().map(|i| i.id).collect::<Vec<_>>(), [0], "{}", issues_json(&issues));
        assert!(t.elapsed().as_secs() < 30, "{:?}", t.elapsed());
    }
    for model in [r#"<model id="m" name="&a99999;"/>"#.to_string(), notes("a99999")] {
        let issues = validate(&doc(&chain, &model), &Options::default());
        assert!(issues.is_empty(), "{}", issues_json(&issues));
    }
}

fn kinetic_law_model(units: &str, extra_params: &str, fds: &str, local: &str, kl: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m" timeUnits="second" extentUnits="mole" substanceUnits="mole" volumeUnits="litre">
<listOfFunctionDefinitions>{fds}</listOfFunctionDefinitions>
<listOfUnitDefinitions>{units}</listOfUnitDefinitions>
<listOfCompartments><compartment id="C" spatialDimensions="3" size="1" units="litre" constant="true"/></listOfCompartments>
<listOfSpecies><species id="S" compartment="C" initialAmount="1" substanceUnits="mole" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/></listOfSpecies>
<listOfParameters>{extra_params}</listOfParameters>
<listOfReactions><reaction id="r" reversible="false"><listOfReactants><speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>
<kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">{kl}</math><listOfLocalParameters>{local}</listOfLocalParameters></kineticLaw></reaction></listOfReactions>
</model></sbml>"#
    )
}

/// sbmlteam/libsbml#530: in `k * S^n` with `n` a local parameter (value 2), `n` is the local value (libSBML 5.22
/// derives the exponent NaN): units mole/s, as the reaction's extent per time, so no 10541.
#[test]
fn a_local_parameter_exponent_is_its_value() {
    let units = r#"<unitDefinition id="per_mole_s"><listOfUnits><unit kind="mole" exponent="-1" scale="0" multiplier="1"/><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>"#;
    let local = r#"<localParameter id="k" value="1" units="per_mole_s"/><localParameter id="n" value="2" units="dimensionless"/>"#;
    let kl = "<apply><times/><ci>k</ci><apply><power/><ci>S</ci><ci>n</ci></apply></apply>";
    let issues = validate(&kinetic_law_model(units, "", "", local, kl), &Options::default());
    assert!(!issues.iter().any(|i| i.id == 10541 || i.id == 10501), "{}", issues_json(&issues));
}

/// sbmlteam/libsbml#529: `k * f(S, S) * f(C, C)` with `f(x, y) = x * y` has the units of k mole^2 litre^2 every
/// time (libSBML 5.22's result depends on its heap): k in 1/(mole litre^2 s) gives mole/s, so no 10541; with k in
/// 1/s it is reported.
#[test]
fn repeated_function_calls_have_their_units() {
    let fd = r#"<functionDefinition id="f"><math xmlns="http://www.w3.org/1998/Math/MathML"><lambda><bvar><ci>x</ci></bvar><bvar><ci>y</ci></bvar><apply><times/><ci>x</ci><ci>y</ci></apply></lambda></math></functionDefinition>"#;
    let units = r#"<unitDefinition id="ku"><listOfUnits><unit kind="mole" exponent="-1" scale="0" multiplier="1"/><unit kind="litre" exponent="-2" scale="0" multiplier="1"/><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition><unitDefinition id="per_s"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>"#;
    let kl = "<apply><times/><ci>k</ci><apply><ci>f</ci><ci>S</ci><ci>S</ci></apply><apply><ci>f</ci><ci>C</ci><ci>C</ci></apply></apply>";
    for _ in 0..20 {
        let ok = kinetic_law_model(units, r#"<parameter id="k" value="1" units="ku" constant="true"/>"#, fd, "", kl);
        let issues = validate(&ok, &Options::default());
        assert!(!issues.iter().any(|i| i.id == 10541), "{}", issues_json(&issues));
        let bad = kinetic_law_model(units, r#"<parameter id="k" value="1" units="per_s" constant="true"/>"#, fd, "", kl);
        assert_eq!(validate(&bad, &Options::default()).iter().filter(|i| i.id == 10541).count(), 2);
    }
}

/// libsbml-utils.js's `validateSBMLString` adds the reader's issues, then after `checkConsistency` the whole log
/// again (warnings and errors), so a read-time warning is listed twice when the checks find anything; libSBML's log
/// (and the core) has it once.
#[test]
fn read_time_warnings_once() {
    let doc = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" xmlns:nope="http://www.sbml.org/sbml/level3/version1/nope/version1" nope:required="false" level="3" version="2"><model id="m"><listOfParameters><parameter id="k" units="dimensionless" constant="true"/></listOfParameters></model></sbml>"#;
    let ids: Vec<u32> = validate(doc, &Options::default()).iter().map(|i| i.id).collect();
    assert_eq!(ids, vec![99108, 80702]);
}
