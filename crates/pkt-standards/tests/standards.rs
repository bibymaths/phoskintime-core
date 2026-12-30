//! OMEX and SED-ML on an invented decay model (A -> B, rate k A), against the analytic solution.

use std::path::PathBuf;

use pkt_standards::omex::{self, Archive, Content, Creator, Metadata};
use pkt_standards::run::{self, Options, Run, Table};
use pkt_standards::{sedml, Error};

const SEDML: &str = include_str!("fixtures/decay.sedml");
const SBML: &str = include_str!("fixtures/decay.xml");
const SPEC: &str = "http://identifiers.org/combine.specifications/";

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn archive(sedml: &str) -> Archive {
    let mut a = Archive::default();
    a.contents.push(Content { location: ".".into(), format: format!("{SPEC}omex"), master: false });
    a.add("decay.xml", &format!("{SPEC}sbml.level-3.version-1"), false, SBML.into()).unwrap();
    a.add("./experiment.sedml", &format!("{SPEC}sed-ml"), true, sedml.into()).unwrap();
    a
}

fn table<'a>(r: &'a Run, id: &str) -> &'a Table {
    r.outputs.iter().find(|t| t.id == id).unwrap()
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-7 * w.abs() + 1e-9, "{what}: {got:?} against {want:?}");
    }
}

fn check(run: &Run) {
    assert!(run.refused.is_empty(), "{:?}", run.refused);
    let t = table(run, "course_report");
    let times = [1.0, 1.5, 2.0, 2.5, 3.0];
    close(&t.columns[0].values, &times, "time");
    close(&t.columns[1].values, &times.map(|t: f64| 10.0 * (-0.5 * t).exp()), "A");
    // k = 1 and twice the initial concentration
    close(&t.columns[2].values, &times.map(|t: f64| 20.0 * (-t).exp()), "A, fast");
    close(&t.columns[3].values, &times.map(|t: f64| (-0.5 * (t - 1.0)).exp()), "A / max A");
    assert_eq!(t.shape, [5]);
    // three one-steps with k = 0.5, 0, 0.5 on carried states
    let p = table(run, "pulse_report");
    let f = (-0.5_f64).exp();
    close(&p.columns[0].values, &[0.0, 1.0, 1.0, 2.0, 2.0, 3.0], "pulse time");
    close(&p.columns[1].values, &[10.0, 10.0 * f, 10.0 * f, 10.0 * f, 10.0 * f, 10.0 * f * f], "pulse A");
    assert_eq!(p.shape, [3, 2]);
    // at rest every A is B
    let s = table(run, "scan_plot");
    close(&s.columns[0].values, &[1.0, 2.0], "rest B");
    assert_eq!((s.kind, s.curves.len(), s.columns.len()), ("plot2D", 1, 1));
}

#[test]
fn runs_a_folder_and_an_archive() {
    let options = Options::default();
    check(&run::run_path(&fixtures().join("decay.sedml"), &options).unwrap());
    let bytes = archive(SEDML).write().unwrap();
    let read = Archive::read(&bytes).unwrap();
    assert!(read.unlisted().is_empty());
    check(&run::run_archive(&read, &options).unwrap());
    let csv = run::to_csv(table(&run::run_archive(&read, &options).unwrap(), "course_report"));
    assert!(csv.starts_with("time,A,\"A, fast\",A / max A\n1.0,"), "{csv}");
}

#[test]
fn documents_round_trip_in_both_versions() {
    let doc = sedml::read(SEDML).unwrap();
    for version in [3, 4] {
        let text = sedml::write(&doc, version).unwrap();
        let mut again = sedml::read(&text).unwrap();
        assert_eq!(again.version, version);
        again.version = 4;
        assert_eq!(again, doc, "version {version}:\n{text}");
    }
    // and through the JSON the bindings use
    let json = serde_json::to_string(&doc).unwrap();
    assert_eq!(serde_json::from_str::<sedml::Document>(&json).unwrap(), doc);
}

fn refusal(text: &str) -> String {
    let a = archive(text);
    match run::run_archive(&a, &Options::default()) {
        Err(e @ Error::Unsupported { .. }) => e.to_string(),
        other => panic!("not refused: {other:?}"),
    }
}

#[test]
fn what_is_not_covered_is_refused_by_name() {
    let with = |from: &str, to: &str| refusal(&SEDML.replacen(from, to, 1));
    assert!(with("<listOfModels>", "<listOfDataDescriptions/><listOfModels>").contains("listOfDataDescriptions"));
    assert!(with("KISAO:0000019", "KISAO:0000029").contains("KISAO:0000029"));
    assert!(with("KISAO:0000209", "KISAO:0000475").contains("KISAO:0000475"));
    assert!(with("urn:sedml:language:sbml", "urn:sedml:language:cellml").contains("cellml"));
    assert!(with("source=\"decay.xml\"", "source=\"urn:miriam:biomodels.db:X\"").contains("urn:miriam"));
    assert!(with("symbol=\"urn:sedml:symbol:time\"", "symbol=\"urn:sedml:symbol:other\"").contains("symbol:other"));
    assert!(with("@id='k']/@value", "@id='k' or @id='j']/@value").contains("XPath predicate"));
    assert!(with("<uniformTimeCourse id", "<uniformTimeCourse color=\"red\" id").contains("'color'"));
}

#[test]
fn keep_going_lists_the_refused_outputs() {
    let a = archive(&SEDML.replacen("KISAO:0000282", "KISAO:0000029", 1));
    let r = run::run_archive(&a, &Options { keep_going: true, ..Options::default() }).unwrap();
    assert_eq!(r.outputs.len(), 2);
    assert_eq!(r.refused.len(), 1);
    assert_eq!(r.refused[0].id, "scan_plot");
    assert!(r.refused[0].reason.contains("KISAO:0000029"));
    // a method named by the caller replaces the file's algorithm
    let o = Options { method: Some(pktcore::rk::Method::KenCarp5), rtol: Some(1e-11), atol: Some(1e-13), ..Options::default() };
    check(&run::run_archive(&archive(&SEDML.replacen("KISAO:0000019", "KISAO:0000029", 1)), &o).unwrap());
}

#[test]
fn xml_changes() {
    let changed = SEDML.replacen(
        "<changeAttribute target=\"/sbml:sbml/sbml:model/sbml:listOfParameters/sbml:parameter[@id='k']/@value\" newValue=\"1\"/>",
        "<removeXML target=\"/sbml:sbml/sbml:model/sbml:listOfParameters/sbml:parameter[@id='k']\"/>\
         <addXML target=\"/sbml:sbml/sbml:model/sbml:listOfParameters\"><newXML><parameter id=\"k\" value=\"1\" constant=\"true\"/></newXML></addXML>",
        1,
    );
    // the added element takes the model's namespace
    let changed = changed.replace("<newXML><parameter ", "<newXML><parameter xmlns=\"http://www.sbml.org/sbml/level3/version1/core\" ");
    check(&run::run_archive(&archive(&changed), &Options::default()).unwrap());
}

#[test]
fn archives_round_trip_and_formats_are_checked() {
    let mut a = archive(SEDML);
    let metadata = vec![Metadata {
        about: ".".into(),
        description: Some("A decay <model> & its experiment".into()),
        creators: vec![Creator { given: Some("Ada".into()), family: Some("Invented".into()), ..Creator::default() }],
        created: Some("2026-01-01T00:00:00Z".into()),
        modified: vec!["2026-01-02T00:00:00Z".into()],
    }];
    a.add("metadata.rdf", &format!("{SPEC}omex-metadata"), false, omex::write_metadata(&metadata).into()).unwrap();
    a.add("notes/a.txt", "http://purl.org/NET/mediatypes/text/plain", false, b"x".to_vec()).unwrap();
    let bytes = a.write().unwrap();
    let back = Archive::read(&bytes).unwrap();
    assert_eq!(back, a);
    assert_eq!(back.write().unwrap(), bytes);
    assert_eq!(back.metadata().unwrap(), metadata);
    for bad in ["text/plain", "http://identifiers.org/combine.specifications/word", "http://example.org/sbml", "http://purl.org/NET/mediatypes/text"] {
        assert!(matches!(a.add("x", bad, false, vec![]), Err(Error::Unsupported { .. })), "{bad}");
    }
    for bad in ["../x", "/x", "a/../../x", "c:x"] {
        assert!(omex::normalize(bad).is_err(), "{bad}");
    }
    let manifest = omex::write_manifest(&a.contents);
    assert_eq!(omex::parse_manifest(&manifest).unwrap(), a.contents);
    assert!(omex::parse_manifest(&manifest.replace("specifications/sed-ml", "specifications/unknown")).is_err());
}
