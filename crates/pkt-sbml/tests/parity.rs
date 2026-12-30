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
    for m in ["model_a", "model_b", "model_c", "model_w"] {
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

/// The files of a PEtab problem ({name: text}) written into a folder `name` of its own; returns the folder.
fn write_files(name: &str, files: &J) -> std::path::PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pkt_sbml_{}_{name}", std::process::id())).join(name);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let J::Obj(kv) = files else { panic!("an object") };
    for (f, text) in kv {
        std::fs::write(dir.join(f), text.as_str().expect("text")).expect("write");
    }
    dir
}

/// The invented PEtab problem of `petab_a.json` written into a folder of its own; returns the folder.
fn write_petab() -> std::path::PathBuf {
    write_files("petab_a", &parse(&fixture("petab_a.json")).expect("petab_a.json"))
}

#[test]
fn petab_tables_and_yaml_as_python_reads_them() {
    // trailing tabs (extra fields DictReader ignores), a YAML comment with an apostrophe, quoted names, a
    // correlation given as a string: the exporter reads them, so must the native import, to the same bytes
    let dir = write_files("petab_b", &parse(&fixture("petab_b.json")).expect("petab_b.json"));
    let mut p = from_petab(dir.to_str().unwrap()).unwrap_or_else(|e| panic!("petab_b: {e}"));
    p.get_mut("source").expect("source").set("petab_v1", J::s("petab_b"));
    assert_eq!(dumps(&p), fixture("petab_b.expected.json"));
    std::fs::remove_dir_all(dir.parent().unwrap()).ok();
}

#[test]
fn petab_problems_the_exporter_refuses_are_refused() {
    let cases = parse(&fixture("petab_refused.json")).expect("petab_refused.json");
    let cases = cases.as_arr().expect("a list");
    assert!(cases.len() >= 3);
    for c in cases {
        let name = c.get("name").and_then(|n| n.as_str()).expect("name");
        let dir = write_files(name, c.get("files").expect("files"));
        let got = from_petab(dir.to_str().unwrap());
        assert!(got.is_err(), "{name}: read, but the exporter refuses it ({:?})", c.get("python"));
        std::fs::remove_dir_all(dir.parent().unwrap()).ok();
    }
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

/// Event delays, priorities and `delay()` are read (the Python exporter refuses them).
#[test]
fn delays_and_priorities_are_read() {
    let body = format!(
        r#"<listOfRules><rateRule variable="v"><math {M}><apply><csymbol definitionURL="http://www.sbml.org/sbml/symbols/delay">delay</csymbol><ci>A</ci><cn>1</cn></apply></math></rateRule></listOfRules><listOfEvents><event id="e" useValuesFromTriggerTime="true"><trigger initialValue="true" persistent="true"><math {M}><true/></math></trigger><priority><math {M}><cn>2</cn></math></priority><delay><math {M}><cn>1</cn></math></delay></event></listOfEvents>"#
    );
    let got = dumps(&from_sbml(&doc(&body)).expect("read"));
    for want in [r#""delay""#, r#""priority""#] {
        assert!(got.contains(want), "{want}: {got}");
    }
}

#[test]
fn constructs_the_format_cannot_express_are_refused_by_name() {
    let ok = doc("");
    assert!(from_sbml(&ok).is_ok());
    let cases = [
        (format!(r#"<listOfRules><algebraicRule><math {M}><ci>k</ci></math></algebraicRule></listOfRules>"#), "algebraic rule"),
        (
            format!(r#"<listOfReactions><reaction id="r" reversible="false" fast="true"><kineticLaw><math {M}><ci>k</ci></math></kineticLaw></reaction></listOfReactions>"#),
            "fast reaction",
        ),
        (format!(r#"<listOfRules><rateRule variable="v"><math {M}><apply><max/><ci>A</ci><ci>k</ci></apply></math></rateRule></listOfRules>"#), "MathML <max>"),
        (format!(r#"<listOfRules><rateRule variable="v"><math {M}><apply><ci>nofunc</ci><ci>A</ci></apply></math></rateRule></listOfRules>"#), "unknown function"),
    ];
    for (body, want) in cases {
        let f = refused(&doc(&body));
        assert!(f.contains(want), "{want:?}: refused as {f:?}");
    }
    let pkg = ok.replace(
        r#"level="3" version="1">"#,
        r#"xmlns:multi="http://www.sbml.org/sbml/level3/version1/multi/version1" multi:required="true" level="3" version="1">"#,
    );
    assert!(refused(&pkg).contains("required SBML package 'multi'"));
    let l4 = r#"<sbml xmlns="http://www.sbml.org/sbml/level4" level="4" version="1"><model/></sbml>"#;
    assert!(refused(l4).contains("Levels 1, 2 and 3"));
}

/// An unbounded parameter: the importer writes Python's `Infinity` (the exporter's bytes), and the problem loads.
#[test]
fn a_problem_with_infinite_bounds_loads() {
    for name in ["petab_a", "petab_b"] {
        let text = fixture(&format!("{name}.expected.json"));
        assert!(text.contains("-Infinity"), "{name}");
        pkt_problem::problem::Problem::from_json(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// Knots conditioned on tau = ln(1 + time/min), through the rule `tau` or in place, are breakpoints at the data times.
#[test]
fn tau_knots_are_breakpoints() {
    let model = from_sbml_file(Path::new("tests/fixtures/model_w.xml")).expect("model_w");
    let got: Vec<f64> = model.get("breakpoints").and_then(J::as_arr).expect("breakpoints").iter().filter_map(J::as_f64).collect();
    assert_eq!(got, [0.0, 1.0, 2.5, 4.0, 15.0]);
}
