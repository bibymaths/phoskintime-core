//! Changes of a model's XML at XPath targets: attribute values, added, replaced and removed elements.

use std::collections::HashMap;

use roxmltree::Node;

use crate::xml::{self, escape};
use crate::{invalid, unsupported, xpath, Error};

pub(super) enum Edit<'a> {
    Attribute(&'a str),
    Add(&'a str),
    Replace(&'a str),
    Remove,
}

/// What a target selects in a model: the symbol's id, its element's kind, and the attribute named.
pub(super) struct Symbol {
    pub id: String,
    pub kind: &'static str,
    pub attribute: Option<String>,
    pub substance_units: bool,
}

/// The one symbol (species, global parameter, compartment or reaction) `target` selects.
pub(super) fn symbol(model: &str, target: &str, namespaces: &HashMap<String, String>) -> Result<Symbol, Error> {
    let doc = xml::parse(model)?;
    let selection = xpath::select(&doc, target, namespaces)?;
    let [node] = selection.nodes.as_slice() else {
        return Err(invalid(format!("target '{target}' selects {} elements, not one", selection.nodes.len())));
    };
    let kind = match node.tag_name().name() {
        "species" => "species",
        "compartment" => "compartment",
        "reaction" => "reaction",
        "parameter" if node.parent_element().and_then(|p| p.parent_element()).is_some_and(|m| m.tag_name().name() == "model") => "parameter",
        other => return Err(unsupported(format!("target on a <{other}> (species, global parameters, compartments and reactions)"), target)),
    };
    let id = node.attribute("id").or_else(|| node.attribute("name"));
    Ok(Symbol {
        id: id.ok_or_else(|| invalid(format!("target '{target}': the element has no id")))?.to_string(),
        kind,
        attribute: selection.attribute,
        substance_units: matches!(node.attribute("hasOnlySubstanceUnits"), Some("true" | "1")),
    })
}

/// The range of the attribute `name` (without namespace): whole and value.
fn attribute_range(n: Node, name: &str) -> Option<(std::ops::Range<usize>, std::ops::Range<usize>)> {
    n.attributes().find(|a| a.namespace().is_none() && a.name() == name).map(|a| (a.range(), a.range_value()))
}

/// `model` with `edit` at `target`. `remove` names an attribute to take off the elements (the other initial value
/// of a species).
pub(super) fn apply(model: &str, target: &str, namespaces: &HashMap<String, String>, edit: &Edit, attribute: Option<&str>, remove: Option<&str>) -> Result<String, Error> {
    let doc = xml::parse(model)?;
    let selection = xpath::select(&doc, target, namespaces)?;
    if selection.nodes.is_empty() {
        return Err(invalid(format!("target '{target}' selects nothing in the model")));
    }
    let attribute = attribute.or(selection.attribute.as_deref());
    let mut edits: Vec<(std::ops::Range<usize>, String)> = Vec::new();
    for &n in &selection.nodes {
        let range = n.range();
        match edit {
            Edit::Attribute(value) => {
                let name = attribute.ok_or_else(|| invalid(format!("target '{target}' does not name an attribute")))?;
                match attribute_range(n, name) {
                    Some((_, v)) => edits.push((v, escape(value))),
                    None => {
                        let end = xml::tag_end(model, range.start);
                        let at = end - if model[..end].ends_with("/>") { 2 } else { 1 };
                        edits.push((at..at, format!(" {name}=\"{}\"", escape(value))));
                    }
                }
                if let Some((whole, _)) = remove.and_then(|r| attribute_range(n, r)) {
                    edits.push((whole, String::new()));
                }
            }
            _ if attribute.is_some() => return Err(invalid(format!("target '{target}' of an XML change names an attribute"))),
            Edit::Add(new) => {
                let end = xml::tag_end(model, range.start);
                if model[..end].ends_with("/>") {
                    let tag = model[range.start + 1..end].split(|c: char| c.is_whitespace() || c == '/').next().unwrap_or("");
                    edits.push((end - 2..end, format!(">{new}</{tag}>")));
                } else {
                    let close = model[..range.end].rfind("</").ok_or_else(|| invalid(format!("target '{target}': no end tag")))?;
                    edits.push((close..close, new.to_string()));
                }
            }
            Edit::Replace(new) => edits.push((range, new.to_string())),
            Edit::Remove => edits.push((range, String::new())),
        }
    }
    edits.sort_by_key(|e| (e.0.start, e.0.end));
    if edits.windows(2).any(|w| w[0].0.end > w[1].0.start) {
        return Err(unsupported("a change of elements nested in each other", target));
    }
    let mut out = model.to_string();
    for (range, text) in edits.into_iter().rev() {
        out.replace_range(range, &text);
    }
    Ok(out)
}
