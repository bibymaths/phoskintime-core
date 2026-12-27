//! Typst source, to be compiled to PDF.

use crate::document::{Block, Document, Inline};
use crate::render::{labels, strip, target, Labels, ReportError, BIBLIOGRAPHY_FILE, STYLE_FILE};

/// The set and show rules of every document.
const PREAMBLE: &str = "#set page(paper: \"a4\", margin: 2cm)\n\
#set text(size: 10pt)\n\
#set heading(numbering: \"1.1\")\n\
#set math.equation(numbering: \"(1)\")\n\
// a table longer than a page continues on the next page, its\n\
// caption above it and its header repeated\n\
#show figure.where(kind: table): set block(breakable: true)\n\
#show figure.where(kind: table): set figure.caption(position: top)\n\n";

/// Text which Typst typesets literally.
pub fn escape_typst(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    push_escaped(&mut out, text);
    out
}

fn push_escaped(out: &mut String, text: &str) {
    for c in text.chars() {
        if matches!(c, '\\' | '#' | '$' | '*' | '_' | '@' | '<' | '>' | '[' | ']' | '`' | '~' | '=' | '/') {
            out.push('\\');
        }
        out.push(c);
    }
}

/// A Typst string literal.
fn push_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Whether Typst would read markup which directly follows an embedded call (`#raw("x")`) as part of it: a `;`
/// (consumed), `(` (arguments) or `.name` (a field).
fn continues_call(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(';' | '(') => true,
        // Python's `str.isidentifier` of one character
        Some('.') => chars.next().is_some_and(|c| c == '_' || unicode_ident::is_xid_start(c)),
        _ => false,
    }
}

/// The document as Typst source.
pub fn render_typst(document: &Document) -> Result<String, ReportError> {
    let labels = labels(&document.blocks)?;
    let mut out = String::from(PREAMBLE);
    out.push_str("#align(center, text(size: 16pt, weight: \"bold\")[");
    push_escaped(&mut out, &document.title);
    out.push_str("])\n\n");
    blocks(&mut out, &document.blocks, &labels)?;
    if document.bibliography {
        out.push_str(&format!("\n\n#bibliography(\"{BIBLIOGRAPHY_FILE}\", style: \"{STYLE_FILE}\")"));
    }
    out.push('\n');
    Ok(out)
}

/// One block, its references resolved among the blocks of `context` (which holds it).
pub fn render_typst_block(block: &Block, context: &[Block]) -> Result<String, ReportError> {
    let labels = labels(context)?;
    let mut out = String::new();
    render(&mut out, block, &labels)?;
    Ok(out)
}

fn blocks(out: &mut String, items: &[Block], labels: &Labels<'_>) -> Result<(), ReportError> {
    for (i, block) in items.iter().enumerate() {
        if i > 0 {
            out.push_str("\n\n");
        }
        render(out, block, labels)?;
    }
    Ok(())
}

fn render(out: &mut String, block: &Block, labels: &Labels<'_>) -> Result<(), ReportError> {
    match block {
        Block::Paragraph(content) => inlines(out, content, labels)?,
        Block::Equation { typst, label, .. } => {
            out.push_str("$ ");
            out.push_str(strip(typst));
            out.push_str(" $");
            if !label.is_empty() {
                out.push_str(&format!(" <{label}>"));
            }
        }
        Block::Table(table) => {
            let align: Vec<&str> = table
                .alignment()
                .chars()
                .map(|a| match a {
                    'l' => "left",
                    'r' => "right",
                    _ => "center",
                })
                .collect();
            out.push_str(&format!(
                "#figure(\n  table(\n  columns: {},\n  align: ({},),\n  table.header(",
                table.header.len(),
                align.join(", ")
            ));
            for (i, h) in table.header.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push('[');
                push_escaped(out, h);
                out.push(']');
            }
            out.push(')');
            for c in table.rows.iter().flatten() {
                out.push_str(",\n  ");
                cell(out, c, labels)?;
            }
            out.push_str(",\n  ),\n  caption: [");
            inlines(out, &table.caption, labels)?;
            out.push_str(&format!("],\n) <{}>", table.label));
        }
        Block::Figure { path, caption, label } => {
            out.push_str("#figure(\n  image(");
            push_string(out, path);
            out.push_str(", width: 100%),\n  caption: [");
            inlines(out, caption, labels)?;
            out.push_str(&format!("],\n) <{label}>"));
        }
        Block::Section { title, blocks: inner, level, label } => {
            // the heading's depth; bounded, so an absurd level cannot exhaust the memory
            out.push_str(&"=".repeat((*level).clamp(1, 1000) as usize));
            out.push(' ');
            push_escaped(out, title);
            if !label.is_empty() {
                out.push_str(&format!(" <{label}>"));
            }
            if !inner.is_empty() {
                out.push_str("\n\n");
                blocks(out, inner, labels)?;
            }
        }
    }
    Ok(())
}

fn cell(out: &mut String, span: &Inline, labels: &Labels<'_>) -> Result<(), ReportError> {
    if let Inline::Code(text) = span {
        out.push_str("raw(");
        push_string(out, text);
        out.push(')');
    } else {
        out.push('[');
        inline(out, span, labels)?;
        out.push(']');
    }
    Ok(())
}

fn inlines(out: &mut String, content: &[Inline], labels: &Labels<'_>) -> Result<(), ReportError> {
    let mut after_call = false;
    for span in content {
        let start = out.len();
        inline(out, span, labels)?;
        if after_call && continues_call(&out[start..]) {
            out.insert(start, '\\');
        }
        after_call = matches!(span, Inline::Code(_) | Inline::Cite(_) | Inline::Ref(_));
    }
    Ok(())
}

fn inline(out: &mut String, span: &Inline, labels: &Labels<'_>) -> Result<(), ReportError> {
    match span {
        Inline::Text(text) => push_escaped(out, text),
        Inline::Code(text) => {
            out.push_str("#raw(");
            push_string(out, text);
            out.push(')');
        }
        Inline::Math { typst, .. } => {
            out.push('$');
            out.push_str(strip(typst));
            out.push('$');
        }
        Inline::Cite(keys) => {
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                out.push_str(&format!("#cite(<{key}>)"));
            }
        }
        Inline::Ref(label) => {
            target(labels, label)?;
            out.push_str(&format!("#ref(<{label}>)"));
        }
    }
    Ok(())
}
