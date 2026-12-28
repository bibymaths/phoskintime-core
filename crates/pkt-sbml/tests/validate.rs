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
    let doc = r#"<?xml version="1.0"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m"><listOfParameters><parameter id="k" units="dimensionless" constant="true"/></listOfParameters></model></sbml>"#;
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
