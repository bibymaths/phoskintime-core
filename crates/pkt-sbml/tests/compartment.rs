//! A compartment whose size an `initialAssignment` sets: the size attribute is not the size. Every conversion
//! between amounts and concentrations reads the compartment's symbol. Expected values worked out by hand for the
//! invented `fixtures/model_c.xml` (c = v0/50 = 2, not its attribute 5.4; e = 10, no attribute; d = 4).

use pkt_sbml::json::{dumps, parse, J};
use pkt_sbml::from_sbml_file;
use std::path::Path;

fn model() -> J {
    from_sbml_file(Path::new("tests/fixtures/model_c.xml")).expect("model_c")
}

fn is(model: &J, field: &str, want: &str) {
    let got = dumps(model.get(field).expect(field));
    assert_eq!(got, dumps(&parse(want).expect("JSON")), "{field}");
}

/// Initial amounts of concentration species (and concentrations of amount species) become initial assignments
/// that divide (multiply) by the compartment; a species with its own initial assignment gets none, a species of a
/// compartment without one (W) keeps its number.
#[test]
fn initial_values_use_the_size_at_the_start() {
    let m = model();
    is(&m, "constants", r#"[{"id":"c","value":5.4},{"id":"d","value":4.0},{"id":"e","value":null},
        {"id":"v0","value":100.0},{"id":"k","value":0.5},{"id":"B","value":null}]"#);
    is(&m, "discrete", r#"[{"id":"Z","value":null}]"#);
    is(&m, "states", r#"[{"id":"S","initial":null},{"id":"P","initial":1.5},{"id":"Q","initial":null},
        {"id":"W","initial":2.0},{"id":"U","initial":null},{"id":"X","initial":null},{"id":"R","initial":null}]"#);
    is(&m, "initial_assignments", r#"[{"target":"c","math":["/","v0",50.0]},{"target":"e","math":10.0},
        {"target":"X","math":9.0},{"target":"S","math":["/",1.0,"c"]},{"target":"Q","math":["*",3.0,"c"]},
        {"target":"U","math":["/",5.0,"e"]},{"target":"B","math":["/",4.0,"c"]},{"target":"R","math":["/",6.0,"c"]},
        {"target":"Z","math":["/",2.0,"c"]}]"#);
}

/// A reaction's concentration species in such a compartment change by rate / compartment: one more reaction per
/// compartment holds them (`<id>__per_<compartment>`, an id the document does not use); the reaction itself keeps
/// its kinetic law and the other species. Rules give concentrations and are not scaled.
#[test]
fn reactions_divide_by_the_compartment_symbol() {
    let m = model();
    is(&m, "reactions", r#"[
        {"id":"r1","rate":["*","c","k","S"],"stoichiometry":[["W",0.25],["Q",1.0]]},
        {"id":"r1__per_c_","rate":["/",["*","c","k","S"],"c"],"stoichiometry":[["S",-1.0],["P",1.0]]},
        {"id":"r1__per_e","rate":["/",["*","c","k","S"],"e"],"stoichiometry":[["U",2.0]]},
        {"id":"r1__per_c","rate":["*","k","W"],"stoichiometry":[["W",-0.25]]}]"#);
    is(&m, "rate_rules", r#"[{"target":"R","math":"k"}]"#);
}
