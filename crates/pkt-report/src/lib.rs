//! Report documents and their renderers.
//!
//! A [`Document`] is a title and [`Block`]s (paragraphs, equations, tables, figures, sections) whose text is a
//! sequence of [`Inline`] spans. [`render_latex`] / [`render_latex_standalone`] write LaTeX, [`render_typst`] Typst
//! source, and `compile_pdf` (feature `pdf`) turns a Typst file into a PDF with the Typst library: no TeX, no
//! system fonts.
//!
//! The text is that of `sbmlsim.report` 0.84.0 byte for byte (its model, its `LaTeXRenderer` and `TypstRenderer`),
//! so a report written here and one written there are the same files; `gates/r1_report.py` checks it. Equations
//! carry their source in both languages and are copied, not translated.

mod document;
mod latex;
#[cfg(feature = "pdf")]
mod pdf;
mod render;
mod typst_source;

pub use document::{Block, Document, Inline, Table};
pub use latex::{escape_latex, render_latex, render_latex_block, render_latex_standalone};
#[cfg(feature = "pdf")]
pub use pdf::{compile_pdf, PdfError, PdfOptions};
pub use render::ReportError;
pub use typst_source::{escape_typst, render_typst, render_typst_block};
