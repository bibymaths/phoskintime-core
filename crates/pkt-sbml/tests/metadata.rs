//! Writer metadata (units, names, SBO terms, notes, annotations, history, distrib): it adds no mathematics, the
//! written text without it is unchanged, and what it cannot attach is refused.

use pkt_sbml::json::{parse, J};
use pkt_sbml::write::{to_sbml_document, to_sbml_level, to_sbml_with, Metadata};
use pkt_sbml::{from_sbml, Error};

const MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"m","source":{},
"constants":[{"id":"cell","value":1.0},{"id":"k","value":0.5}],"discrete":[],
"states":[{"id":"A","initial":1.0}],"assignments":[{"target":"T","math":["*",2.0,"A"]}],"initial_assignments":[],
"reactions":[{"id":"r","rate":["*","k","A"],"stoichiometry":[["A",-1.0]]}],"rate_rules":[],
"events":[{"id":"e","trigger":["gt","time",1.0],"persistent":true,"initial_value":false,
"use_values_from_trigger_time":true,"assignments":[{"target":"A","math":2.0}]}],
"observables":[],"breakpoints":[1.0]}"#;

const METADATA: &str = r#"{"unit_definitions":{"per_min":[{"kind":"second","exponent":-1,"multiplier":60}]},
"model":{"name":"n","notes":"a\n\nb","creators":[{"family":"F","given":"G"}],"annotations":[["hasTaxon","taxonomy/9606"]]},
"elements":{"cell":{"units":"dimensionless"},"A":{"name":"a","sbo":"SBO:0000252"},
"k":{"units":"per_min","distribution":"normal(0.5, 0.1)","distribution_name":"d"},"r":{"notes":"x"},"e":{"name":"ev"}}}"#;

fn doc() -> J {
    parse(MODEL).unwrap()
}

#[test]
fn metadata_reads_back_as_the_plain_document() {
    for version in [1, 2] {
        let meta = Metadata::from_json(METADATA).unwrap();
        let plain = to_sbml_level(&doc(), 3, version).unwrap();
        let full = to_sbml_with(&doc(), 3, version, None, &meta).unwrap();
        let read = |t: &str| {
            let mut m = from_sbml(t).unwrap();
            m.set("source", J::Null);
            pkt_sbml::json::dumps(&m)
        };
        assert_eq!(read(&plain.text), read(&full.text));
        for part in ["distrib:required=\"true\"", "<unitDefinition id=\"per_min\">", "sboTerm=\"SBO:0000252\"",
                     "rdf:about=\"#pkt_meta_model\"", "<p>a</p><p>b</p>", "symbols/distrib/normal"] {
            assert!(full.text.contains(part), "{part}\n{}", full.text);
        }
        assert_eq!(plain.text, to_sbml_with(&doc(), 3, version, None, &Metadata::default()).unwrap().text);
    }
    assert_eq!(to_sbml_document(&doc()).unwrap().text, to_sbml_level(&doc(), 3, 2).unwrap().text);
}

#[test]
fn metadata_that_cannot_be_written_is_refused() {
    let meta = |t: &str| Metadata::from_json(t);
    for bad in [r#"{"elements":{"A":{"nope":1}}}"#, r#"{"elements":{"A":{"sbo":"SBO:1"}}}"#,
                r#"{"elements":{"k":{"distribution":"poisson(1, 2)"}}}"#, r#"{"model":{"creators":[{"family":"F"}]}}"#] {
        assert!(matches!(meta(bad), Err(Error::Invalid(_))), "{bad}");
    }
    for bad in [r#"{"elements":{"zz":{"name":"x"}}}"#, r#"{"elements":{"A":{"distribution":"normal(0, 1)"}}}"#] {
        let written = to_sbml_with(&doc(), 3, 2, None, &meta(bad).unwrap());
        assert!(matches!(written, Err(Error::Invalid(_))), "{bad}");
    }
    let written = to_sbml_with(&doc(), 2, 4, None, &meta("{}").unwrap());
    assert!(matches!(written, Err(Error::Unsupported { .. })));
}

/// The model's annotation element is shared by the steady-state record and the RDF.
#[test]
fn metadata_and_a_steady_state_start_share_the_annotation() {
    let mut steady = doc();
    steady.set("steady_state", parse(r#"{"t_hold":0.0,"tol":1e-8}"#).unwrap());
    let meta = Metadata::from_json(METADATA).unwrap();
    let written = to_sbml_with(&steady, 3, 2, Some(&[0.0]), &meta).unwrap();
    let model = written.text.split("<listOfCompartments>").next().unwrap();
    assert!(model.contains("steadyState") && model.contains("pkt_meta_model"));
    assert_eq!(model.matches("</annotation>").count(), 1, "{model}");
    assert_ne!(from_sbml(&written.text).unwrap().get("steady_state"), Some(&J::Null));
}
