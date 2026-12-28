//! Reading a document: the XML, the `<sbml>` element's level and version, and the problems libSBML's reader reports
//! while it reads (they are reported whatever the options are, and an error among them stops the consistency checks).

use roxmltree::Document;

use super::doc::Doc;
use super::{Category, Issue, Log, Severity};

/// The read-time rules this module checks.
pub const RULES: &[u32] = &[1008];

pub struct Parsed<'a> {
    pub xml: Document<'a>,
    pub log: Log,
}

/// A DOCTYPE whose internal subset declares an entity: (line, column) of the declaration. Such a document is
/// refused, not expanded (an entity that expands to entities grows exponentially: sbmlteam/libsbml#213).
fn entity_declaration(text: &str) -> Option<(u32, u32)> {
    let start = text.find("<!DOCTYPE")?;
    let rest = &text[start..];
    let open = rest.find('[')?;
    if rest.find('>').is_some_and(|gt| gt < open) {
        return None;
    }
    let subset = &rest[open..rest.find("]").map_or(rest.len(), |e| e + 1).max(open)];
    let at = start + open + subset.find("<!ENTITY")?;
    let line = text[..at].matches('\n').count() as u32 + 1;
    // libSBML's column: the characters before the '<'
    let col = text[text[..at].rfind('\n').map_or(0, |i| i + 1)..at].chars().count() as u32;
    Some((line, col))
}

fn xml_issue(id: u32, (line, column): (u32, u32), message: String) -> Issue {
    Issue { id, severity: Severity::Error, category: Category::Xml, package: "core".into(), line, column, message }
}

/// Parses the text; an XML error is the only issue of a document that is not well-formed XML. A document that
/// declares an entity is refused with 1008 (XML construct not permitted).
pub fn parse(text: &str) -> Result<Parsed<'_>, Vec<Issue>> {
    if let Some(at) = entity_declaration(text) {
        return Err(vec![xml_issue(1008, at, "entity declarations are not permitted (they are not expanded)".into())]);
    }
    if let Some(e) = super::xmlwf::check(text) {
        return Err(vec![xml_issue(e.id, super::xmlwf::position(text, e.at), format!("the document is not well-formed XML: {}", e.message))]);
    }
    let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let xml = match Document::parse_with_options(text, opts) {
        Ok(x) => x,
        Err(e) => {
            let p = e.pos();
            // well-formed for expat, refused by roxmltree
            return Err(vec![xml_issue(1006, (p.row, p.col.saturating_sub(1)), format!("the document is not well-formed XML: {e}"))]);
        }
    };
    let root = xml.root_element();
    let num = |k: &str| root.attribute(k).and_then(|v| v.trim().parse::<u32>().ok());
    let level = num("level").unwrap_or(3);
    // libSBML's defaults when an attribute is missing or unreadable: Level 3 Version 2
    let version = num("version").unwrap_or(2);
    Ok(Parsed { xml, log: Log::new(level, version) })
}

/// The read-time checks on the built document (none yet beyond the parse).
pub fn check(_d: &Doc, _log: &mut Log) {}

/// The depth the checks recurse to on this document: the element nesting, plus for each `<apply>` its number of
/// arguments (an n-ary `plus` or `times` is read as nested binary nodes, as libSBML reads it).
pub fn depth(xml: &Document) -> usize {
    let mut d = vec![0usize; xml.descendants().count() + 1];
    let mut max = 0;
    for n in xml.descendants() {
        let up = n.parent().map_or(0, |p| d[p.id().get_usize()]);
        let extra = if n.is_element() && n.tag_name().name() == "apply" { n.children().filter(|c| c.is_element()).count() } else { 0 };
        let x = up + 1 + extra;
        d[n.id().get_usize()] = x;
        max = max.max(x);
    }
    max
}
