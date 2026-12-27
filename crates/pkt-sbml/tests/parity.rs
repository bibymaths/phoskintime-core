//! The native import against the Python exporter (libsbml) on invented inputs: the expected files under
//! `tests/fixtures/` were written by `tools/gen_sbml_fixtures.py` (the exporter's own output, `json.dumps`);
//! the native import must give the same bytes. The real PhosKinTime exports are checked the same way by
//! `tools/check_import_parity.py` (not committed: they are data).

use pkt_sbml::json::{dumps, parse, J};
use pkt_sbml::{formula, from_petab, from_sbml, from_sbml_file, petab_json, Error};
use std::path::Path;

fn fixture(name: &str) -> String {
    std::fs::read_to_string(Path::new("tests/fixtures").join(name)).expect("fixture")
}

#[test]
fn models_are_the_exporters_bytes() {
    for m in ["model_a", "model_b"] {
        let got = dumps(&from_sbml_file(&Path::new("tests/fixtures").join(format!("{m}.xml"))).expect(m));
        assert_eq!(got, fixture(&format!("{m}.expected.json")), "{m}");
    }
    // the same document with Windows newlines: Python reads text with universal newlines (the recorded sha256 is
    // that of the text read), so the model is the same bytes
    let crlf = std::env::temp_dir().join(format!("pkt_sbml_crlf_{}.xml", std::process::id()));
    std::fs::write(&crlf, fixture("model_b.xml").replace('\n', "\r\n")).expect("write");
    let got = dumps(&from_sbml_file(&crlf).expect("crlf"));
    std::fs::remove_file(&crlf).ok();
    assert_eq!(got, fixture("model_b.expected.json"), "model_b with CRLF");
}

#[test]
fn formulas_are_the_exporters_trees() {
    let cases = parse(&fixture("formulas.json")).expect("formulas.json");
    let mut n_ok = 0;
    for c in cases.as_arr().expect("a list") {
        let c = c.as_arr().expect("[formula, tree, native_refuses]");
        let (text, want, refuses) = (c[0].as_str().expect("text"), &c[1], c[2] == J::Bool(true));
        let got = formula(text);
        if refuses || *want == J::Null {
            assert!(got.is_err(), "{text:?}: the native import must refuse it, gave {:?}", got.map(|g| dumps(&g)));
        } else {
            let got = got.unwrap_or_else(|e| panic!("{text:?}: {e}"));
            assert_eq!(dumps(&got), dumps(want), "{text:?}");
            n_ok += 1;
        }
    }
    assert!(n_ok > 150, "{n_ok} formulas compared");
}

/// The invented PEtab problem of `petab_a.json` written into a folder of its own; returns the folder.
fn write_petab() -> std::path::PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pkt_sbml_{}", std::process::id())).join("petab_a");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let files = parse(&fixture("petab_a.json")).expect("petab_a.json");
    let J::Obj(kv) = files else { panic!("an object") };
    for (name, text) in kv {
        std::fs::write(dir.join(name), text.as_str().expect("text")).expect("write");
    }
    dir
}

#[test]
fn petab_problem_is_the_exporters_bytes() {
    let dir = write_petab();
    let mut p = from_petab(dir.to_str().expect("utf-8")).expect("petab_a");
    assert_eq!(p.get("source").and_then(|s| s.get("petab_v1")), Some(&J::s(dir.to_str().unwrap())));
    p.get_mut("source").expect("source").set("petab_v1", J::s("petab_a"));
    assert_eq!(dumps(&p), fixture("petab_a.expected.json"));
    assert_eq!(petab_json(dir.to_str().unwrap()).expect("text"), dumps(&from_petab(dir.to_str().unwrap()).unwrap()));
    // the path is recorded as Python's str(Path(d)): repeated slashes, `.` and a trailing slash removed
    let parent = dir.parent().expect("parent").to_str().expect("utf-8");
    let q = from_petab(&format!("{parent}/.//petab_a/")).expect("petab_a");
    assert_eq!(q.get("source").and_then(|s| s.get("petab_v1")), Some(&J::s(dir.to_str().unwrap())));
    std::fs::remove_dir_all(dir.parent().unwrap()).ok();
}

fn doc(model: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="m">
<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
<listOfParameters><parameter id="k" value="1" constant="true"/><parameter id="v" value="1" constant="false"/></listOfParameters>
<listOfSpecies><species id="A" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
{model}</model></sbml>"#
    )
}

const M: &str = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;

fn refused(text: &str) -> String {
    match from_sbml(text) {
        Err(Error::Unsupported { feature, .. }) => feature,
        other => panic!("not refused by name: {other:?}"),
    }
}

#[test]
fn constructs_the_format_cannot_express_are_refused_by_name() {
    let ok = doc("");
    assert!(from_sbml(&ok).is_ok());
    let cases = [
        (format!(r#"<listOfRules><algebraicRule><math {M}><ci>A</ci></math></algebraicRule></listOfRules>"#), "algebraic rule"),
        (
            format!(r#"<listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true"><math {M}><true/></math></trigger><delay><math {M}><cn>1</cn></math></delay></event></listOfEvents>"#),
            "event delay",
        ),
        (
            format!(r#"<listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true"><math {M}><true/></math></trigger><priority><math {M}><cn>1</cn></math></priority></event></listOfEvents>"#),
            "event priority",
        ),
        (
            format!(r#"<listOfReactions><reaction id="r" reversible="false" fast="true"><kineticLaw><math {M}><ci>k</ci></math></kineticLaw></reaction></listOfReactions>"#),
            "fast reaction",
        ),
        (
            format!(r#"<listOfRules><rateRule variable="v"><math {M}><apply><csymbol definitionURL="http://www.sbml.org/sbml/symbols/delay">delay</csymbol><ci>A</ci><cn>1</cn></apply></math></rateRule></listOfRules>"#),
            "delay()",
        ),
        (format!(r#"<listOfRules><rateRule variable="v"><math {M}><apply><max/><ci>A</ci><ci>k</ci></apply></math></rateRule></listOfRules>"#), "MathML <max>"),
        (format!(r#"<listOfRules><rateRule variable="v"><math {M}><apply><arcsin/><ci>A</ci></apply></math></rateRule></listOfRules>"#), "MathML element 'arcsin'"),
        (format!(r#"<listOfRules><rateRule variable="v"><math {M}><apply><ci>nofunc</ci><ci>A</ci></apply></math></rateRule></listOfRules>"#), "unknown function"),
    ];
    for (body, want) in cases {
        let f = refused(&doc(&body));
        assert!(f.contains(want), "{want:?}: refused as {f:?}");
    }
    let conv = ok.replace(r#"<model id="m">"#, r#"<model id="m" conversionFactor="k">"#);
    assert!(refused(&conv).contains("conversionFactor"));
    let pkg = ok.replace(
        r#"level="3" version="1">"#,
        r#"xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1" comp:required="true" level="3" version="1">"#,
    );
    assert!(refused(&pkg).contains("required SBML package 'comp'"));
    let l2 = r#"<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model/></sbml>"#;
    assert!(refused(l2).contains("Level 3"));
}
