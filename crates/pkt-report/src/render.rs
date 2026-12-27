//! What both renderers share: the labels of the blocks and what a reference to one is called.

use std::collections::HashMap;
use std::fmt;

use crate::document::Block;

/// The files of the list of references (`sbmlsim.report.references`).
pub(crate) const BIBLIOGRAPHY_FILE: &str = "references.bib";
pub(crate) const STYLE_FILE: &str = "references.csl";

/// What cannot be rendered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReportError {
    DuplicateLabel(String),
    UnknownLabel(String),
}

impl fmt::Display for ReportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReportError::DuplicateLabel(l) => write!(f, "duplicate label '{l}'"),
            ReportError::UnknownLabel(l) => write!(f, "reference to the unknown label '{l}'"),
        }
    }
}

impl std::error::Error for ReportError {}

/// The kind of a labelled block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Table,
    Figure,
    Equation,
    Section,
}

impl Kind {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Table => "Table",
            Kind::Figure => "Figure",
            Kind::Equation => "Equation",
            Kind::Section => "Section",
        }
    }
}

pub(crate) type Labels<'a> = HashMap<&'a str, Kind>;

/// The labels of the blocks, in document order; a label used twice is an error.
pub(crate) fn labels(blocks: &[Block]) -> Result<Labels<'_>, ReportError> {
    fn visit<'a>(blocks: &'a [Block], out: &mut Labels<'a>) -> Result<(), ReportError> {
        for block in blocks {
            let (kind, label) = match block {
                Block::Paragraph(_) => continue,
                Block::Equation { label, .. } => (Kind::Equation, label),
                Block::Table(t) => (Kind::Table, &t.label),
                Block::Figure { label, .. } => (Kind::Figure, label),
                Block::Section { label, .. } => (Kind::Section, label),
            };
            if !label.is_empty() && out.insert(label.as_str(), kind).is_some() {
                return Err(ReportError::DuplicateLabel(label.clone()));
            }
            if let Block::Section { blocks, .. } = block {
                visit(blocks, out)?;
            }
        }
        Ok(())
    }
    let mut out = Labels::new();
    visit(blocks, &mut out)?;
    Ok(out)
}

pub(crate) fn target(labels: &Labels<'_>, label: &str) -> Result<Kind, ReportError> {
    labels.get(label).copied().ok_or_else(|| ReportError::UnknownLabel(label.to_string()))
}

/// Python's `str.strip()`: Unicode white space and the four information separators U+001C..U+001F.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}
