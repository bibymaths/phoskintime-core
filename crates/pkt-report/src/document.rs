//! The format-independent document model.

/// A span of text inside a paragraph, a caption or a table cell.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Inline {
    /// Plain text, escaped by the renderers.
    Text(String),
    /// Literal text in a monospace font, e.g. an identifier.
    Code(String),
    /// Inline formula, given in both languages.
    Math { latex: String, typst: String },
    /// Citation of the references with these keys.
    Cite(Vec<String>),
    /// Reference to the table, figure, equation or section with this label.
    Ref(String),
}

/// A table with a caption and a header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub caption: Vec<Inline>,
    pub header: Vec<String>,
    /// One `Vec` of cells per row, each as long as `header`.
    pub rows: Vec<Vec<Inline>>,
    pub label: String,
    /// One of `l`, `r`, `c` per column; empty: the first column left, the others right.
    pub align: String,
}

impl Table {
    /// The alignment characters, one per column.
    pub fn alignment(&self) -> String {
        if !self.align.is_empty() {
            self.align.clone()
        } else if self.header.is_empty() {
            String::new()
        } else {
            format!("l{}", "r".repeat(self.header.len() - 1))
        }
    }
}

/// A block of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Block {
    Paragraph(Vec<Inline>),
    /// Display equation, given in both languages.
    Equation { latex: String, typst: String, label: String },
    Table(Table),
    /// A figure; `path` is relative to the output directory.
    Figure { path: String, caption: Vec<Inline>, label: String },
    /// A section; `level` 1 is a top level one.
    Section { title: String, blocks: Vec<Block>, level: i64, label: String },
}

/// A document.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Document {
    pub title: String,
    pub blocks: Vec<Block>,
    /// The cited references exist as `references.bib` (and, for Typst, the style `references.csl`) next to the
    /// output: the renderers then write the list of references. The files themselves are the caller's.
    pub bibliography: bool,
}
