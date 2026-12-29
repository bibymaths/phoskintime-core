//! Report documents and their renderers.
//!
//! A [`Document`] is a title and [`Block`]s (paragraphs, equations, tables, figures, sections) whose text is a
//! sequence of [`Inline`] spans. [`render_latex`] / [`render_latex_standalone`] write LaTeX, [`render_typst`] Typst
//! source. No PDF is made here and no Typst compiler is bundled (its crates embed GPL, MPL, LPPL and CC BY-SA data):
//! `phoskintime_core.report.compile_pdf` runs a Typst found on the machine.
//!
//! The text is that of `sbmlsim.report` 0.84.0 byte for byte (its model, its `LaTeXRenderer` and `TypstRenderer`),
//! so a report written here and one written there are the same files; `gates/r1_report.py` checks it. Equations
//! carry their source in both languages and are copied, not translated.
//!
//! # In the workspace
//!
//! No workspace dependencies. Used by `pkt-capi`, which exposes the renderers as `phoskintime_core.report`.

mod document;
mod latex;
mod render;
mod typst_source;

pub use document::{Block, Document, Inline, Table};
pub use latex::{escape_latex, render_latex, render_latex_block, render_latex_standalone};
pub use render::ReportError;
pub use typst_source::{escape_typst, render_typst, render_typst_block};
