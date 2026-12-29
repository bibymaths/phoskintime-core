//! The SBML writer (ACCEPTANCE R, X1): a written document read back by this crate is the identical core model in
//! everything SBML holds; what it has no place for is not written and is listed (`Written::left_out`).
//! The invented fixtures run by default; the SBML Test Suite and exported models are `#[ignore]`d and named by
//! environment variables (their files are not in the repository):
//!
//! - `PKT_SBML_TEST_SUITE`: the `semantic` folder of the SBML Test Suite;
//! - `PKT_SBML_EXPORTS`: a folder searched for `*.core.json` models;
//! - `PKT_SBML_WRITE_DIR`: where the written files and `manifest.tsv` go, for `gates/x1_sbml_writer.py`.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use pkt_model::Model;
use pkt_sbml::json::{dumps, parse, J};
use pkt_sbml::write::{to_sbml, to_sbml_at_rest, to_sbml_document, to_sbml_level, Written, TARGETS};
use pkt_sbml::{from_sbml, sha256_hex};

/// The document as one string: what "identical" means here. Object keys sorted (a `Model` and the reader order them
/// differently), an optional field that is null is the same as absent, floats as their shortest round-trip
/// digits (so -0.0, Infinity and NaN count).
fn canon(j: &J) -> String {
    fn sorted(j: &J) -> J {
        match j {
            J::Obj(kv) => {
                let optional = ["state_order", "steady_state", "transformation", "noise", "distribution"];
                let mut out: Vec<(String, J)> = kv
                    .iter()
                    .filter(|(k, v)| !(*v == J::Null && optional.contains(&k.as_str())))
                    .map(|(k, v)| (k.clone(), sorted(v)))
                    .collect();
                out.sort_by(|a, b| a.0.cmp(&b.0));
                J::Obj(out)
            }
            J::Arr(v) => J::Arr(v.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    dumps(&sorted(j))
}

fn model_of(json: &str) -> Model {
    Model::from_json(json).expect("core model")
}

fn doc_of(model: &Model) -> J {
    parse(&serde_json::to_string(model).expect("serialise")).expect("JSON")
}

/// The times a comparison of `time` with a number names, in the expressions the reader takes breakpoints from.
fn implied_breakpoints(doc: &J) -> J {
    fn walk(e: &J, out: &mut Vec<f64>) {
        let J::Arr(v) = e else { return };
        if let [J::Str(op), x, y] = v.as_slice() {
            // the model time, also as `time / 1` or `time * 1`
            let time = |e: &J| {
                *e == J::s("time")
                    || matches!(e.as_arr().map(Vec::as_slice), Some([J::Str(o), J::Str(t), J::Float(one)]) if (o == "/" || o == "*") && t == "time" && *one == 1.0)
            };
            let number = match (x, y) {
                (x, J::Float(c)) if time(x) => Some(*c),
                (J::Float(c), y) if time(y) => Some(*c),
                _ => None,
            };
            if let (true, Some(c)) = (["lt", "leq", "gt", "geq", "eq", "neq"].contains(&op.as_str()), number) {
                out.push(c);
            }
        }
        v.iter().skip(1).for_each(|x| walk(x, out));
    }
    let mut found = vec![];
    for (list, key) in [("assignments", "math"), ("rate_rules", "math"), ("reactions", "rate")] {
        for x in doc.get(list).and_then(J::as_arr).expect(list) {
            walk(x.get(key).expect(key), &mut found);
        }
    }
    found.sort_by(f64::total_cmp);
    found.dedup();
    J::Arr(found.into_iter().map(J::Float).collect())
}

/// The rest state of a model with a steady-state start, computed as a caller of the writer does; `None` without one.
fn rest_of(doc: &J) -> Result<Option<Vec<f64>>, String> {
    if doc.get("steady_state").is_none_or(|s| *s == J::Null) {
        return Ok(None);
    }
    let model = pktcore::Model::from_json(&dumps(doc)).map_err(|e| e.to_string())?;
    pktcore::rest_state(&model).map(Some).map_err(|e| e.to_string())
}

/// The document written at a level and version, at rest if it starts there.
fn write_at(doc: &J, level: u8, version: u8) -> Result<Written, pkt_sbml::Error> {
    match rest_of(doc).expect("a rest state") {
        Some(rest) => to_sbml_at_rest(doc, level, version, &rest),
        None => to_sbml_level(doc, level, version),
    }
}

/// Write, read back, compare: identical in every field SBML holds (a steady-state start by its annotation); in the
/// four it has no place for, what the reader derives from the written file, and `left_out` names those of them the
/// model had otherwise.
fn round_trip(doc: &J) -> Result<Written, String> {
    let written = match rest_of(doc).map_err(|e| format!("not written: {e}"))? {
        Some(rest) => to_sbml_at_rest(doc, 3, 2, &rest),
        None => to_sbml_document(doc),
    }
    .map_err(|e| format!("not written: {e}"))?;
    let steady = doc.get("steady_state").is_some_and(|s| *s != J::Null);
    if written.text.contains("<annotation") != steady {
        return Err("an annotation is written without a steady-state start, or none with one".into());
    }
    let back = from_sbml(&written.text).map_err(|e| format!("not read back: {e}"))?;
    let implied = implied_breakpoints(doc);
    let mut expected = doc.clone();
    let source = J::obj(vec![
        ("sbml_sha256", J::s(&sha256_hex(written.text.as_bytes()))),
        ("sbml_level", J::Int(3)),
        ("sbml_version", J::Int(2)),
    ]);
    let set = |v: &J| *v != J::Null;
    let lost = [
        ("source", true),
        ("observables", doc.get("observables").and_then(J::as_arr).is_some_and(|o| !o.is_empty())),
        ("breakpoints", dumps(doc.get("breakpoints").expect("breakpoints")) != dumps(&implied)),
        ("state_order", doc.get("state_order").is_some_and(set)),
    ];
    expected.set("source", source);
    expected.set("observables", J::Arr(vec![]));
    expected.set("breakpoints", implied);
    if expected.get("state_order").is_some() {
        expected.set("state_order", J::Null);
    }
    let (a, b) = (canon(&expected), canon(&back));
    if a != b {
        let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
        let cut = |s: &str| String::from_utf8_lossy(&s.as_bytes()[at.saturating_sub(60)..(at + 60).min(s.len())]).into_owned();
        return Err(format!("differs: {:?} / {:?}", cut(&a), cut(&b)));
    }
    let want: Vec<&str> = lost.iter().filter(|l| l.1).map(|l| l.0).collect();
    if written.left_out != want {
        return Err(format!("left_out {:?}, expected {want:?}", written.left_out));
    }
    Ok(written)
}

/// How often each field was left out, for the report of the ignored tests.
fn count(counts: &mut std::collections::BTreeMap<String, usize>, written: &Written) {
    for k in &written.left_out {
        *counts.entry(k.clone()).or_default() += 1;
    }
}

/// Written files for the gate script: `<name>.xml` and one line `name, written, source` of `manifest.tsv`.
struct Out(Option<(PathBuf, std::fs::File)>);

impl Out {
    fn new(part: &str) -> Out {
        Out(std::env::var_os("PKT_SBML_WRITE_DIR").map(|d| {
            let d = PathBuf::from(d).join(part);
            std::fs::create_dir_all(&d).expect("mkdir");
            let manifest = std::fs::File::create(d.join("manifest.tsv")).expect("manifest");
            (d, manifest)
        }))
    }

    fn put(&mut self, name: &str, text: &str, source: &Path) {
        if let Some((d, manifest)) = &mut self.0 {
            let file = d.join(format!("{name}.xml"));
            std::fs::write(&file, text).expect("write");
            writeln!(manifest, "{name}\t{}\t{}", file.display(), source.display()).expect("manifest");
        }
    }
}

/// The SBML documents among the fixtures: the `.xml` files and the models inside the PEtab problems.
fn fixture_documents() -> Vec<(String, PathBuf, String)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut out = vec![];
    for name in ["model_a.xml", "model_b.xml", "model_c.xml"] {
        let p = dir.join(name);
        out.push((name.trim_end_matches(".xml").to_string(), p.clone(), std::fs::read_to_string(&p).expect(name)));
    }
    for name in ["petab_a.json", "petab_b.json"] {
        let j = parse(&std::fs::read_to_string(dir.join(name)).expect(name)).expect(name);
        let J::Obj(files) = j else { panic!("{name}: an object") };
        for (f, text) in files {
            if f.ends_with(".xml") {
                let stem = format!("{}_{}", name.trim_end_matches(".json"), f.trim_end_matches(".xml"));
                out.push((stem, dir.join(name), text.as_str().expect("text").to_string()));
            }
        }
    }
    out
}

#[test]
fn fixtures_round_trip() {
    let mut out = Out::new("fixtures");
    let docs = fixture_documents();
    assert!(docs.len() >= 3, "{}", docs.len());
    for (name, path, text) in docs {
        let written = round_trip(&from_sbml(&text).expect(&name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        // the source document of a model inside a PEtab fixture is written out next to the result
        let source = if path.extension().is_some_and(|e| e == "xml") {
            path
        } else {
            let p = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}.source.xml"));
            std::fs::write(&p, &text).expect("write");
            p
        };
        out.put(&name, &written.text, &source);
    }
}

/// An invented model with every operator of the format, every list and every non-SBML field.
fn every_construct() -> String {
    let ops = [
        r#"["+","A","k",2.5]"#,
        r#"["+",["+","A","k"],1]"#,
        r#"["*",["*","A","k"],["*","A",3]]"#,
        r#"["+","A",["+","k",1]]"#,
        r#"["-","A",-2]"#,
        r#"["/","A",1e-12]"#,
        r#"["neg",["neg","A"]]"#,
        r#"["neg",2]"#,
        r#"["pow","A",0.30000000000000004]"#,
        r#"["exp",["ln","A"]]"#,
        r#"["log10",["sqrt","A"]]"#,
        r#"["abs",["floor",["ceil","A"]]]"#,
        r#"["sin",["cos",["tan","A"]]]"#,
        r#"["sinh",["cosh",["tanh","A"]]]"#,
        r#"["min","A","k",1e300]"#,
        r#"["max","A"]"#,
        r#"["piecewise",1,["lt","time",2],2,["leq","A","k"],-0.0]"#,
        r#"["piecewise",1,["gt","time",3.5]]"#,
        r#"["and",["geq","A",1],["eq","A","k"],["neq","A",5e-324]]"#,
        r#"["or",["not","A"]]"#,
        r#"["xor","A","k","time"]"#,
        r#"1.7976931348623157e308"#,
        r#"-123456789.012345"#,
    ];
    let assigns: Vec<String> =
        ops.iter().enumerate().map(|(i, e)| format!(r#"{{"target":"x{i}","math":{e}}}"#)).collect();
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"every","source":{{"note":"<a & \"b\">\n","n":[1,0.1,null]}},
"constants":[{{"id":"c","value":2.0}},{{"id":"k","value":null}},{{"id":"r1__kf","value":1e-30}}],
"discrete":[{{"id":"d","value":0.0}},{{"id":"d2","value":null}}],
"states":[{{"id":"P","initial":1.0}},{{"id":"A","initial":0.1}},{{"id":"B","initial":null}},{{"id":"Q","initial":3.0}}],
"assignments":[{}],
"initial_assignments":[{{"target":"k","math":["*",2,"c"]}},{{"target":"B","math":"A"}},{{"target":"d2","math":1}}],
"reactions":[{{"id":"r1","rate":["*","r1__kf","A","d"],"stoichiometry":[["B",0.5],["A",-2.0]]}},
{{"id":"r2","rate":["*","k","B","Q"],"stoichiometry":[["A",1.0]]}},{{"id":"r3","rate":1,"stoichiometry":[]}}],
"rate_rules":[{{"target":"P","math":["neg","P"]}},{{"target":"Q","math":0}}],
"events":[{{"id":"e1","trigger":["geq","time",4],"persistent":false,"initial_value":false,
"use_values_from_trigger_time":false,"assignments":[{{"target":"d","math":["+","d",1]}},{{"target":"A","math":0}}]}},
{{"id":"e2","trigger":["lt",5,"time"],"persistent":true,"initial_value":true,"use_values_from_trigger_time":true,
"assignments":[]}}],
"observables":[{{"id":"o","math":["+","A","B"],"transformation":"log10","noise":0.5,"distribution":null}}],
"breakpoints":[1.5,2.0,4.0],"state_order":["A","B","P","Q"]}}"#,
        assigns.join(",")
    )
}

#[test]
fn every_operator_list_and_field_round_trips() {
    let mut out = Out::new("constructed");
    let m = model_of(&every_construct());
    let written = round_trip(&doc_of(&m)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(written.left_out, ["source", "observables", "breakpoints", "state_order"]);
    assert_eq!(to_sbml(&m).expect("from a Model"), written);
    let text = written.text;
    let source = Path::new(env!("CARGO_TARGET_TMPDIR")).join("every.source.xml");
    out.put("every", &text, &source);
}

#[test]
fn what_cannot_be_expressed_is_an_error() {
    let base = model_of(&every_construct());
    let cases: &[(&str, &str, &str)] = &[
        ("unary plus", r#""math":["+","A","k",2.5]"#, r#""math":["+","A"]"#),
        ("zero stoichiometry", r#"["B",0.5]"#, r#"["B",0.0]"#),
        ("a species twice", r#"["B",0.5]"#, r#"["A",0.5]"#),
        ("an id SBML cannot write", r#""id":"e1""#, r#""id":"e 1""#),
        ("an undeclared symbol", r#""math":["neg",2.0]"#, r#""math":"nowhere""#),
    ];
    for (what, from, to) in cases {
        let text = serde_json::to_string(&base).expect("serialise");
        assert!(text.contains(from), "{what}: {from}");
        let m = model_of(&text.replacen(from, to, 1));
        assert!(to_sbml(&m).is_err(), "{what}: written");
    }
}

/// Test Suite cases: every one `pkt-sbml` reads is written and must read back identical.
#[test]
#[ignore = "needs PKT_SBML_TEST_SUITE"]
fn test_suite_round_trip() {
    let root = PathBuf::from(std::env::var_os("PKT_SBML_TEST_SUITE").expect("PKT_SBML_TEST_SUITE"));
    let mut cases: Vec<PathBuf> = std::fs::read_dir(&root).expect("suite").map(|e| e.expect("entry").path()).filter(|p| p.is_dir()).collect();
    cases.sort();
    let mut out = Out::new("testsuite");
    let (mut read, mut not_loadable, mut equal, mut no_file) = (0, 0, 0, 0);
    let mut failures = vec![];
    let mut left_out = Default::default();
    for dir in &cases {
        let name = dir.file_name().expect("name").to_string_lossy().into_owned();
        let Some(path) = ["l3v2", "l3v1"].iter().map(|v| dir.join(format!("{name}-sbml-{v}.xml"))).find(|p| p.exists()) else {
            no_file += 1;
            continue;
        };
        let Ok(j) = pkt_sbml::from_sbml_file(&path) else { continue };
        read += 1;
        if Model::from_json(&dumps(&j)).is_err() {
            not_loadable += 1;
        }
        match round_trip(&j) {
            Ok(written) => {
                equal += 1;
                count(&mut left_out, &written);
                out.put(&name, &written.text, &path);
            }
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    println!(
        "cases {}, without an L3 file {no_file}, read {read} (of them not loadable as pkt_model::Model: {not_loadable}), written and round-tripped equal {equal}, failed {}",
        cases.len(),
        failures.len()
    );
    println!("Test Suite, fields left out (files): {left_out:?}");
    for l in &failures {
        println!("FAIL {l}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

fn core_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).expect("folder") {
        let p = e.expect("entry").path();
        if p.is_dir() {
            core_files(&p, out);
        } else if p.to_string_lossy().ends_with(".core.json") {
            out.push(p);
        }
    }
}

/// Models exported by the gates (core JSON files): written and read back identical. The source document of the
/// trajectory comparison is the `model.xml` beside a model, where there is one.
#[test]
#[ignore = "needs PKT_SBML_EXPORTS"]
fn exported_models_round_trip() {
    let root = PathBuf::from(std::env::var_os("PKT_SBML_EXPORTS").expect("PKT_SBML_EXPORTS"));
    let mut files = vec![];
    core_files(&root, &mut files);
    files.sort();
    assert!(!files.is_empty());
    let mut out = Out::new("exports");
    let mut failures = vec![];
    let mut left_out = Default::default();
    for (i, f) in files.iter().enumerate() {
        // the gates' models as `pkt_model::Model` reads them
        let m = model_of(&std::fs::read_to_string(f).expect("model"));
        match round_trip(&doc_of(&m)) {
            Ok(written) => {
                count(&mut left_out, &written);
                out.put(&format!("m{i:03}"), &written.text, &f.with_file_name("model.xml"));
            }
            Err(e) => failures.push(format!("{}: {e}", f.display())),
        }
    }
    println!("exported models {}, round-tripped equal {}, failed {}", files.len(), files.len() - failures.len(), failures.len());
    println!("exported models, fields left out (files): {left_out:?}");
    for l in &failures {
        println!("FAIL {l}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// Every level and version: what is written reads back as the model; what a target cannot say is named.
#[test]
fn every_level_and_version() {
    for name in ["model_a", "model_b", "model_c"] {
        let doc = from_sbml(&std::fs::read_to_string(format!("tests/fixtures/{name}.xml")).expect("fixture")).expect(name);
        assert_eq!(to_sbml_level(&doc, 3, 2).map(|w| w.text).ok(), to_sbml_document(&doc).map(|w| w.text).ok());
        for (level, version) in TARGETS {
            match to_sbml_level(&doc, level, version) {
                Ok(w) => assert!(w.text.contains(&format!("level=\"{level}\" version=\"{version}\""))),
                Err(pkt_sbml::Error::Unsupported { .. }) => {}
                Err(e) => panic!("{name} L{level}V{version}: {e}"),
            }
        }
    }
}

/// A model every level holds, and one feature at a time.
#[test]
fn refused_by_the_target() {
    let base = r#"<sbml xmlns="http://www.sbml.org/sbml/level1" level="1" version="2"><model name="m">
<listOfCompartments><compartment name="c" volume="4"/></listOfCompartments>
<listOfSpecies><species name="A" compartment="c" initialAmount="3"/><species name="B" compartment="c" initialAmount="0"/></listOfSpecies>
<listOfParameters><parameter name="k" value="0.5"/><parameter name="x" value="0"/><parameter name="y" value="0"/></listOfParameters>
<listOfRules><parameterRule name="y" formula="k + -(2) - -2"/><parameterRule name="x" formula="2 * y"/></listOfRules>
<listOfReactions><reaction name="r"><listOfReactants><speciesReference species="A" stoichiometry="2" denominator="3"/></listOfReactants>
<listOfProducts><speciesReference species="B"/></listOfProducts><kineticLaw formula="c * k * A^2 / (x + 1)"/></reaction></listOfReactions></model></sbml>"#;
    let doc = from_sbml(base).expect("base");
    for (level, version) in TARGETS {
        let w = to_sbml_level(&doc, level, version).unwrap_or_else(|e| panic!("L{level}V{version}: {e}"));
        from_sbml(&w.text).expect("read back");
    }
    let with = |key: &str, value: &str| {
        let mut d = doc.clone();
        d.set(key, parse(value).expect("JSON"));
        d
    };
    let refused = |d: &J, level, version, want: &str| match to_sbml_level(d, level, version) {
        Ok(w) => panic!("L{level}V{version} written: {}", w.text),
        Err(e) => assert!(e.to_string().contains(want), "{want:?}: {e}"),
    };
    let ia = with("initial_assignments", r#"[{"target": "k", "math": 1.0}]"#);
    refused(&ia, 2, 1, "initial assignments in SBML Level 2 Version 1");
    refused(&ia, 1, 2, "initial assignments in SBML Level 1");
    to_sbml_level(&ia, 2, 2).expect("Level 2 Version 2 has them");
    let event = |persistent: bool| {
        with("events", &format!(r#"[{{"id": "e", "trigger": ["geq", "time", 1.0], "persistent": {persistent}, "initial_value": true, "use_values_from_trigger_time": true, "assignments": [{{"target": "A", "math": 1.0}}]}}]"#))
    };
    refused(&event(true), 1, 2, "events in SBML Level 1");
    refused(&event(false), 2, 4, "non-persistent");
    to_sbml_level(&event(true), 2, 1).expect("Level 2 events");
    to_sbml_level(&event(false), 3, 1).expect("Level 3 events");
    let rate = |math: &str| with("reactions", &format!(r#"[{{"id": "r", "rate": {math}, "stoichiometry": [["B", 0.25]]}}]"#));
    refused(&rate(r#"["piecewise", "A", "k", 0.0]"#), 2, 4, "Boolean and numeric");
    refused(&rate(r#"["piecewise", "A", "k", 0.0]"#), 3, 1, "Boolean and numeric");
    to_sbml_level(&rate(r#"["piecewise", "A", "k", 0.0]"#), 3, 2).expect("Level 3 Version 2 converts");
    refused(&with("reactions", r#"[{"id": "r", "rate": "k", "stoichiometry": []}]"#), 1, 2, "changes no species");
    refused(&rate(r#"["max", "A", "k"]"#), 2, 5, "MathML <max>");
    refused(&rate(r#"["max", "A", "k"]"#), 3, 1, "MathML <max>");
    refused(&rate(r#"["piecewise", 1.0, ["lt", "A", "k"], 0.0]"#), 1, 2, "'piecewise' in a Level 1 formula");
    refused(&rate(r#"["*", "time", "k"]"#), 1, 2, "the model time");
    to_sbml_level(&rate(r#"["*", "time", "k"]"#), 2, 1).expect("Level 2 has the time");
}

/// ACCEPTANCE X3: the writer validates what it writes and refuses it on any error, with the issues; warnings come
/// with the document. The invented model reads back the same but its initial assignments depend on each other
/// (rule 20906).
#[test]
fn what_does_not_validate_is_refused() {
    let base = r#"<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
<listOfParameters><parameter id="p" value="1" constant="true"/><parameter id="q" value="2" constant="true"/></listOfParameters></model></sbml>"#;
    let mut doc = from_sbml(base).expect("base");
    let written = to_sbml_document(&doc).expect("valid");
    // no units are written, which libSBML's rules warn about
    assert!(!written.warnings.is_empty());
    assert!(written.warnings.iter().all(|i| i.severity < pkt_sbml::validate::Severity::Error));
    doc.set("initial_assignments", parse(r#"[{"target": "p", "math": "q"}, {"target": "q", "math": "p"}]"#).expect("JSON"));
    for (level, version) in [(3, 2), (3, 1), (2, 5)] {
        match to_sbml_level(&doc, level, version) {
            Err(e @ pkt_sbml::Error::NotValid { .. }) => {
                assert!(e.to_string().contains("20906"), "{e}");
                let pkt_sbml::Error::NotValid { issues } = e else { unreachable!() };
                assert!(issues.iter().any(|i| i.id == 20906 && i.severity >= pkt_sbml::validate::Severity::Error));
            }
            other => panic!("L{level}V{version}: {other:?}"),
        }
    }
}

/// A rule-only variable beside species in a kinetic law: as a species it would be in moles, which fails the unit
/// rules below Level 3 (10541; 10532 for the rule-only model). It is written as a parameter there, at no other target.
#[test]
fn a_rule_only_state_is_a_parameter_where_the_unit_rules_need_it() {
    let with_reaction = r#"{"format":"phoskintime-core-model/1","id":"m","constants":[{"id":"C","value":2.0}],
        "discrete":[],"states":[{"id":"k","initial":1.0},{"id":"A","initial":0.5},{"id":"B","initial":0.0}],
        "assignments":[],"initial_assignments":[],
        "reactions":[{"id":"r","rate":["*","C","k","A"],"stoichiometry":[["A",-1.0],["B",1.0]]}],
        "rate_rules":[{"target":"k","math":0.5}],"events":[],"observables":[],"breakpoints":[]}"#;
    let rules_only = r#"{"format":"phoskintime-core-model/1","id":"m","constants":[{"id":"k","value":1.0}],
        "discrete":[],"states":[{"id":"A","initial":0.5},{"id":"B","initial":0.0}],
        "assignments":[],"initial_assignments":[],"reactions":[],
        "rate_rules":[{"target":"A","math":["*",-1.0,"k","A"]},{"target":"B","math":["*","k","A"]}],
        "events":[],"observables":[],"breakpoints":[]}"#;
    for (json, rule_only) in [(with_reaction, "k"), (rules_only, "B")] {
        let doc = parse(json).expect("JSON");
        for (level, version) in TARGETS {
            let written = match to_sbml_level(&doc, level, version) {
                Ok(w) => w,
                Err(pkt_sbml::Error::Unsupported { .. }) if (level, version) == (1, 1) && rule_only == "B" => continue,
                Err(e) => panic!("{rule_only} l{level}v{version}: {e}"),
            };
            let back = from_sbml(&written.text).expect("read back");
            assert_eq!(back.get("states").map(dumps), doc.get("states").map(dumps), "l{level}v{version}");
            // from Level 2 Version 4 on units are warnings: written as before
            let species = written.text.contains(&format!("<species id=\"{rule_only}\""));
            assert_eq!(species, (level, version) >= (2, 4) && rule_only == "k", "{rule_only} l{level}v{version}: {}", written.text);
        }
    }
}

/// An invented reversible conversion started at rest: `A0` is set by an initial assignment (a constant computed from
/// the states), and `B` by one that targets a state. A + B stays 4, so from the guess the rest state is A = 1, B = 3.
fn resting(extra: &str) -> String {
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"rest","source":{{}},"constants":[{{"id":"C","value":1.0}},{{"id":"kf","value":3.0}},{{"id":"kr","value":1.0}},{{"id":"total","value":null}}],
"discrete":[],"states":[{{"id":"A","initial":4.0}},{{"id":"B","initial":null}}],
"assignments":[],"initial_assignments":[{{"target":"total","math":["+","A","B"]}},{{"target":"B","math":["*",0.0,"A"]}}],
"reactions":[{{"id":"f","rate":["*","kf","A"],"stoichiometry":[["A",-1.0],["B",1.0]]}},
{{"id":"r","rate":["*","kr","B"],"stoichiometry":[["B",-1.0],["A",1.0]]}}],
"rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{{"t_hold":0.0,"tol":1e-10}}{extra}}}"#
    )
}

/// The initial amounts of the written document, as another tool reads them.
fn initial_amounts(text: &str) -> Vec<(String, f64)> {
    let part = |line: &str, key: &str| line.split_once(&format!(" {key}=\"")).map(|(_, v)| v.split('"').next().unwrap().to_string());
    text.lines()
        .filter(|l| l.starts_with("<species "))
        .map(|l| (part(l, "id").unwrap(), part(l, "initialAmount").unwrap().parse().unwrap()))
        .collect()
}

#[test]
fn a_steady_state_start_is_written_at_rest_and_read_back() {
    let doc = doc_of(&model_of(&resting("")));
    let written = round_trip(&doc).unwrap_or_else(|e| panic!("{e}"));
    let amounts = initial_amounts(&written.text);
    assert_eq!(amounts.len(), 2);
    for ((id, x), (want_id, want)) in amounts.iter().zip([("A", 1.0), ("B", 3.0)]) {
        assert_eq!(id, want_id);
        assert!((x - want).abs() < 1e-9, "{id} = {x}");
    }
    assert!(written.text.contains(pkt_sbml::STEADY_NAMESPACE));
    // the assignment that sets a state would undo the rest value in another tool; the constant's stays
    assert!(!written.text.contains("<initialAssignment symbol=\"B\">"), "{}", written.text);
    assert!(written.text.contains("<initialAssignment symbol=\"total\">"));
    // written again from what was read back: the same document
    let again = write_at(&from_sbml(&written.text).expect("read back"), 3, 2).expect("written again");
    assert_eq!(again.text, written.text);
    for (level, version) in [(3, 1), (2, 5), (2, 2)] {
        let w = write_at(&doc, level, version).unwrap_or_else(|e| panic!("L{level}V{version}: {e}"));
        let back = from_sbml(&w.text).expect("read back");
        assert_eq!(back.get("steady_state"), doc.get("steady_state"), "L{level}V{version}");
        assert_eq!(back.get("states").map(dumps), doc.get("states").map(dumps), "L{level}V{version}");
    }
    // Level 1 has no initial assignments: without the one on a constant, the state's is in the annotation alone
    let l1 = doc_of(&model_of(&resting("").replace(r#"{"target":"total","math":["+","A","B"]},"#, "").replace(r#""id":"total","value":null"#, r#""id":"total","value":4.0"#)));
    for (level, version) in [(1, 1), (1, 2)] {
        let w = write_at(&l1, level, version).unwrap_or_else(|e| panic!("L{level}V{version}: {e}"));
        let back = from_sbml(&w.text).expect("read back");
        for k in ["steady_state", "states", "initial_assignments"] {
            assert_eq!(back.get(k).map(dumps), l1.get(k).map(dumps), "L{level}V{version} {k}");
        }
    }
}

#[test]
fn a_steady_state_start_without_a_rest_state_is_refused() {
    // A grows for ever
    let text = resting("").replace(r#"["*","kr","B"]"#, r#"["*",-1.0,"kf","A"]"#);
    let e = rest_of(&doc_of(&model_of(&text))).expect_err("no rest state");
    assert!(e.contains("without an accepted rest state"), "{e}");
    // the writer itself computes none: it refuses the start without one, and one of the wrong size
    let doc = doc_of(&model_of(&resting("")));
    let e = to_sbml_document(&doc).expect_err("no rest state given");
    assert!(e.to_string().contains("without an accepted rest state"), "{e}");
    let e = to_sbml_at_rest(&doc, 3, 2, &[1.0]).expect_err("one value for two states");
    assert!(e.to_string().contains("one finite value per state"), "{e}");
}
