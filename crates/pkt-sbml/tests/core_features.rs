//! SBML core features read since issue #5, on invented documents.
use pkt_sbml::from_sbml;

/// An SBML Level 3 Version 2 document of the model content `body`; `head`: more attributes of `<sbml>`.
fn doc(head: &str, body: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"{head}><model id="m">{body}</model></sbml>"#
    )
}

fn math(x: &str) -> String {
    format!(r#"<math xmlns="http://www.w3.org/1998/Math/MathML">{x}</math>"#)
}

#[test]
fn a_comp_submodel_is_flattened() {
    let head = r#" xmlns:comp="http://www.sbml.org/sbml/level3/version1/comp/version1" comp:required="true""#;
    let text = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"{head}>
        <model id="top"><comp:listOfSubmodels><comp:submodel comp:id="A" comp:modelRef="d"/></comp:listOfSubmodels></model>
        <comp:listOfModelDefinitions><comp:modelDefinition id="d"><listOfParameters>
        <parameter id="k" value="2" constant="true"/></listOfParameters></comp:modelDefinition></comp:listOfModelDefinitions></sbml>"#
    );
    let m = from_sbml(&text).unwrap();
    let constants = m.get("constants").unwrap().as_arr().unwrap();
    assert_eq!(constants[0].get("id").and_then(|i| i.as_str()), Some("A__k"));
}
