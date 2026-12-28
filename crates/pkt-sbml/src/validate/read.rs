//! Reading a document: the XML, the `<sbml>` element's level and version, and the problems libSBML's reader reports
//! while it reads (they are reported whatever the options are, and an error among them stops the consistency checks).

use roxmltree::Document;

use super::doc::Doc;
use super::entities::{Dtd, Expanded};
use super::xmlwf::XmlError;
use super::{Category, Issue, Log, Severity};

/// The read-time rules this module checks.
pub const RULES: &[u32] = &[];

pub struct Parsed<'a> {
    pub xml: Document<'a>,
    pub log: Log,
}

fn xml_issue(id: u32, (line, column): (u32, u32), message: String) -> Issue {
    Issue { id, severity: Severity::Error, category: Category::Xml, package: "core".into(), line, column, message }
}

/// Parses the text; an XML error is the only issue of a document that is not well-formed XML. The entities of
/// the internal subset are expanded as expat expands them (external ones never fetched), within expat's limit on
/// their amplification (beyond it the error libSBML reports, id 0); `buf` holds the copy the tree is built from.
pub fn parse<'a>(text: &'a str, buf: &'a mut Option<String>) -> Result<Parsed<'a>, Vec<Issue>> {
    let dtd = super::entities::parse(text);
    let (e, expanded) = scan(text, dtd.as_ref());
    if let Some(e) = e {
        let (id, category, severity) = if e.id == 0 { (0, Category::Internal, Severity::Fatal) } else { (e.id, Category::Xml, Severity::Error) };
        let mut issue = xml_issue(id, super::xmlwf::position(text, e.at), format!("the document is not well-formed XML: {}", e.message));
        issue.category = category;
        issue.severity = severity;
        return Err(vec![issue]);
    }
    let text: &'a str = match expanded {
        Some(x) => {
            let t = buf.insert(x.text).as_str();
            super::doc::set_source(Some((t, text, x.map)));
            t
        }
        None => {
            super::doc::set_source(None);
            text
        }
    };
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

/// The well-formedness check and, for a well-formed document with a DTD, its expansion. Both recurse once per
/// entity nested in another, so a document that declares many entities is read on a thread whose stack fits them.
fn scan(text: &str, dtd: Option<&Dtd>) -> (Option<XmlError>, Option<Expanded>) {
    let run = || {
        let (e, _skipped) = super::xmlwf::check_with(text, dtd);
        let x = dtd.filter(|_| e.is_none()).map(|d| d.expand(text));
        (e, x)
    };
    let n = dtd.map_or(0, |d| d.ents.len());
    if n <= 64 || cfg!(target_arch = "wasm32") {
        return run();
    }
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .stack_size((4 << 20) + n * (8 << 10))
            .spawn_scoped(s, run)
            .expect("parsing thread")
            .join()
            .expect("parsing thread")
    })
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
