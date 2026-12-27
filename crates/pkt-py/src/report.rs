//! The renderers of `phoskintime_core.report` (crate `pkt-report`). The document is the Python dataclasses of
//! `report/document.py`, copied into the Rust model with the GIL held; rendering and compiling run without it.

use std::path::{Path, PathBuf};

use pkt_report::{Block, Document, Inline, ReportError, Table};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple, PyType};

/// The classes of `report/document.py`.
struct Classes<'py> {
    text: Bound<'py, PyType>,
    code: Bound<'py, PyType>,
    math: Bound<'py, PyType>,
    cite: Bound<'py, PyType>,
    reference: Bound<'py, PyType>,
    paragraph: Bound<'py, PyType>,
    equation: Bound<'py, PyType>,
    table: Bound<'py, PyType>,
    figure: Bound<'py, PyType>,
    section: Bound<'py, PyType>,
}

impl<'py> Classes<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        let module = py.import("phoskintime_core.report.document")?;
        let class = |name: &str| -> PyResult<Bound<'py, PyType>> { Ok(module.getattr(name)?.cast_into()?) };
        Ok(Classes {
            text: class("Text")?,
            code: class("Code")?,
            math: class("Math")?,
            cite: class("Cite")?,
            reference: class("Ref")?,
            paragraph: class("Paragraph")?,
            equation: class("Equation")?,
            table: class("Table")?,
            figure: class("Figure")?,
            section: class("Section")?,
        })
    }

    fn inline(&self, span: &Bound<'py, PyAny>) -> PyResult<Inline> {
        Ok(if span.is_instance(&self.text)? {
            Inline::Text(string(span, "text")?)
        } else if span.is_instance(&self.code)? {
            Inline::Code(string(span, "text")?)
        } else if span.is_instance(&self.math)? {
            Inline::Math { latex: string(span, "latex")?, typst: string(span, "typst")? }
        } else if span.is_instance(&self.cite)? {
            Inline::Cite(items(&span.getattr("keys")?, |k| k.extract())?)
        } else if span.is_instance(&self.reference)? {
            Inline::Ref(string(span, "label")?)
        } else {
            return Err(PyTypeError::new_err(format!("unknown span {}", span.repr()?)));
        })
    }

    fn inlines(&self, block: &Bound<'py, PyAny>, name: &str) -> PyResult<Vec<Inline>> {
        items(&block.getattr(name)?, |s| self.inline(s))
    }

    fn blocks(&self, blocks: &Bound<'py, PyAny>) -> PyResult<Vec<Block>> {
        items(blocks, |b| self.block(b))
    }

    fn block(&self, block: &Bound<'py, PyAny>) -> PyResult<Block> {
        Ok(if block.is_instance(&self.paragraph)? {
            Block::Paragraph(self.inlines(block, "content")?)
        } else if block.is_instance(&self.equation)? {
            Block::Equation {
                latex: string(block, "latex")?,
                typst: string(block, "typst")?,
                label: string(block, "label")?,
            }
        } else if block.is_instance(&self.table)? {
            let cell = |c: &Bound<'py, PyAny>| match c.cast::<PyString>() {
                Ok(s) => Ok(Inline::Text(s.to_str()?.to_string())),
                Err(_) => self.inline(c),
            };
            Block::Table(Table {
                caption: self.inlines(block, "caption")?,
                header: items(&block.getattr("header")?, |h| h.extract())?,
                rows: items(&block.getattr("rows")?, |row| items(row, cell))?,
                label: string(block, "label")?,
                align: string(block, "align")?,
            })
        } else if block.is_instance(&self.figure)? {
            Block::Figure {
                path: string(block, "path")?,
                caption: self.inlines(block, "caption")?,
                label: string(block, "label")?,
            }
        } else if block.is_instance(&self.section)? {
            Block::Section {
                title: string(block, "title")?,
                blocks: self.blocks(&block.getattr("blocks")?)?,
                level: block.getattr("level")?.extract()?,
                label: string(block, "label")?,
            }
        } else {
            return Err(PyTypeError::new_err(format!("unknown block {}", block.repr()?)));
        })
    }
}

fn string(object: &Bound<'_, PyAny>, name: &str) -> PyResult<String> {
    object.getattr(name)?.extract()
}

fn items<'py, T>(
    sequence: &Bound<'py, PyAny>,
    mut item: impl FnMut(&Bound<'py, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    sequence.try_iter()?.map(|x| item(&x?)).collect()
}

fn latex(language: &str) -> PyResult<bool> {
    match language {
        "latex" => Ok(true),
        "typst" => Ok(false),
        other => Err(PyValueError::new_err(format!("unknown language '{other}' (latex, typst)"))),
    }
}

fn invalid(e: ReportError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The document as LaTeX (`standalone`: with preamble) or Typst.
#[pyfunction]
fn report_render(py: Python<'_>, document: &Bound<'_, PyAny>, language: &str, standalone: bool) -> PyResult<String> {
    let is_latex = latex(language)?;
    let classes = Classes::new(py)?;
    let document = Document {
        title: string(document, "title")?,
        blocks: classes.blocks(&document.getattr("blocks")?)?,
        bibliography: document.getattr("references")?.is_truthy()?,
    };
    py.detach(|| match (is_latex, standalone) {
        (true, true) => pkt_report::render_latex_standalone(&document),
        (true, false) => pkt_report::render_latex(&document),
        (false, _) => pkt_report::render_typst(&document),
    })
    .map_err(invalid)
}

/// One block, its references resolved among the blocks of `context`.
#[pyfunction]
fn report_block(
    py: Python<'_>,
    block: &Bound<'_, PyAny>,
    context: &Bound<'_, PyTuple>,
    language: &str,
) -> PyResult<String> {
    let is_latex = latex(language)?;
    let classes = Classes::new(py)?;
    let block = classes.block(block)?;
    let context = classes.blocks(context.as_any())?;
    let render = if is_latex { pkt_report::render_latex_block } else { pkt_report::render_typst_block };
    render(&block, &context).map_err(invalid)
}

#[pyfunction]
fn report_escape(text: &str, language: &str) -> PyResult<String> {
    Ok(if latex(language)? { pkt_report::escape_latex(text) } else { pkt_report::escape_typst(text) })
}

#[pyfunction]
fn report_compile_pdf(
    py: Python<'_>,
    source: PathBuf,
    output: PathBuf,
    root: Option<PathBuf>,
    font_paths: Vec<PathBuf>,
) -> PyResult<()> {
    let options = pkt_report::PdfOptions { root, font_paths };
    py.detach(|| pkt_report::compile_pdf(Path::new(&source), Path::new(&output), &options))
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(report_render, m)?)?;
    m.add_function(wrap_pyfunction!(report_block, m)?)?;
    m.add_function(wrap_pyfunction!(report_escape, m)?)?;
    m.add_function(wrap_pyfunction!(report_compile_pdf, m)?)?;
    Ok(())
}
