//! Reading a document: the XML, the `<sbml>` element's level and version, and the problems libSBML's reader reports
//! while it reads (they are reported whatever the options are, and an error among them stops the consistency checks).

use roxmltree::Document;

use super::doc::Doc;
use super::{Category, Issue, Log, Severity};

/// The read-time rules this module checks.
pub const RULES: &[u32] = &[];

pub struct Parsed<'a> {
    pub xml: Document<'a>,
    pub log: Log,
}

/// Parses the text; an XML error is the only issue of a document that is not well-formed XML.
pub fn parse(text: &str) -> Result<Parsed<'_>, Vec<Issue>> {
    let opts = roxmltree::ParsingOptions { allow_dtd: true, ..Default::default() };
    let xml = match Document::parse_with_options(text, opts) {
        Ok(x) => x,
        Err(e) => {
            let p = e.pos();
            return Err(vec![Issue {
                id: 1002,
                severity: Severity::Error,
                category: Category::Xml,
                package: "core".into(),
                line: p.row,
                column: p.col,
                message: format!("the document is not well-formed XML: {e}"),
            }]);
        }
    };
    let root = xml.root_element();
    let num = |k: &str| root.attribute(k).and_then(|v| v.trim().parse::<u32>().ok());
    let level = num("level").unwrap_or(3);
    let version = num("version").unwrap_or(if level == 3 { 2 } else { 1 });
    Ok(Parsed { xml, log: Log::new(level, version) })
}

/// The read-time checks on the built document (none yet beyond the parse).
pub fn check(_d: &Doc, _log: &mut Log) {}
