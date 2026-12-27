//! The SBML writer (ACCEPTANCE R, X1): a written document read back by this crate is the identical core model.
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
use pkt_sbml::write::{to_sbml, to_sbml_document};
use pkt_sbml::from_sbml;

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

/// Write, read back, compare; the written text on success.
fn round_trip(doc: &J) -> Result<String, String> {
    let text = to_sbml_document(doc).map_err(|e| format!("not written: {e}"))?;
    let back = from_sbml(&text).map_err(|e| format!("not read back: {e}"))?;
    let (a, b) = (canon(doc), canon(&back));
    if a != b {
        let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
        let cut = |s: &str| String::from_utf8_lossy(&s.as_bytes()[at.saturating_sub(60)..(at + 60).min(s.len())]).into_owned();
        return Err(format!("differs: {:?} / {:?}", cut(&a), cut(&b)));
    }
    Ok(text)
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
        out.put(&name, &written, &source);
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
"breakpoints":[1.5,2.0,4.0],"state_order":["A","B","P","Q"],"steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#,
        assigns.join(",")
    )
}

#[test]
fn every_operator_list_and_field_round_trips() {
    let mut out = Out::new("constructed");
    let m = model_of(&every_construct());
    let text = round_trip(&doc_of(&m)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(to_sbml(&m).expect("from a Model"), text);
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
            Ok(text) => {
                equal += 1;
                out.put(&name, &text, &path);
            }
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    println!(
        "cases {}, without an L3 file {no_file}, read {read} (of them not loadable as pkt_model::Model: {not_loadable}), written and round-tripped equal {equal}, failed {}",
        cases.len(),
        failures.len()
    );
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
    for (i, f) in files.iter().enumerate() {
        // the gates' models as `pkt_model::Model` reads them
        let m = model_of(&std::fs::read_to_string(f).expect("model"));
        match round_trip(&doc_of(&m)) {
            Ok(text) => out.put(&format!("m{i:03}"), &text, &f.with_file_name("model.xml")),
            Err(e) => failures.push(format!("{}: {e}", f.display())),
        }
    }
    println!("exported models {}, round-tripped equal {}, failed {}", files.len(), files.len() - failures.len(), failures.len());
    for l in &failures {
        println!("FAIL {l}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}
