//! LaTeX: a fragment to paste into a document, or a standalone document for pdflatex (T1, utf8 input).

use unicode_normalization::UnicodeNormalization;

use crate::document::{Block, Document, Inline};
use crate::render::{labels, strip, target, Kind, Labels, ReportError};

const SECTIONS: [&str; 4] = ["section", "subsection", "subsubsection", "paragraph"];

/// The characters LaTeX reads as commands.
fn special(c: char) -> Option<&'static str> {
    Some(match c {
        '\\' => r"\textbackslash{}",
        '{' => r"\{",
        '}' => r"\}",
        '$' => r"\$",
        '&' => r"\&",
        '#' => r"\#",
        '%' => r"\%",
        '_' => r"\_",
        '^' => r"\textasciicircum{}",
        '~' => r"\textasciitilde{}",
        _ => return None,
    })
}

/// Symbols pdflatex does not read from utf8 text, as LaTeX math.
fn symbol(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{3b1}' => r"\alpha", // α
        '\u{3b2}' => r"\beta", // β
        '\u{3b3}' => r"\gamma", // γ
        '\u{393}' => r"\Gamma", // Γ
        '\u{3b4}' => r"\delta", // δ
        '\u{394}' => r"\Delta", // Δ
        '\u{3b5}' => r"\varepsilon", // ε
        '\u{3b6}' => r"\zeta", // ζ
        '\u{3b7}' => r"\eta", // η
        '\u{3b8}' => r"\theta", // θ
        '\u{398}' => r"\Theta", // Θ
        '\u{3ba}' => r"\kappa", // κ
        '\u{3bb}' => r"\lambda", // λ
        '\u{39b}' => r"\Lambda", // Λ
        '\u{3bc}' => r"\mu", // μ
        '\u{b5}' => r"\mu", // µ
        '\u{3bd}' => r"\nu", // ν
        '\u{3be}' => r"\xi", // ξ
        '\u{3c0}' => r"\pi", // π
        '\u{3a0}' => r"\Pi", // Π
        '\u{3c1}' => r"\rho", // ρ
        '\u{3c3}' => r"\sigma", // σ
        '\u{3a3}' => r"\Sigma", // Σ
        '\u{3c4}' => r"\tau", // τ
        '\u{3c6}' => r"\varphi", // φ
        '\u{3a6}' => r"\Phi", // Φ
        '\u{3c7}' => r"\chi", // χ
        '\u{3c8}' => r"\psi", // ψ
        '\u{3a8}' => r"\Psi", // Ψ
        '\u{3c9}' => r"\omega", // ω
        '\u{3a9}' => r"\Omega", // Ω
        '\u{221e}' => r"\infty", // ∞
        '\u{b1}' => r"\pm", // ±
        '\u{2213}' => r"\mp", // ∓
        '\u{d7}' => r"\times", // ×
        '\u{b7}' => r"\cdot", // ·
        '\u{f7}' => r"\div", // ÷
        '\u{2264}' => r"\leq", // ≤
        '\u{2265}' => r"\geq", // ≥
        '\u{2260}' => r"\neq", // ≠
        '\u{2248}' => r"\approx", // ≈
        '\u{223c}' => r"\sim", // ∼
        '\u{2192}' => r"\rightarrow", // →
        '\u{2190}' => r"\leftarrow", // ←
        '\u{2194}' => r"\leftrightarrow", // ↔
        '\u{2212}' => r"-", // −
        '\u{221a}' => r"\surd", // √
        '\u{2211}' => r"\sum", // ∑
        '\u{222b}' => r"\int", // ∫
        '\u{2202}' => r"\partial", // ∂
        '\u{2208}' => r"\in", // ∈
        '\u{b0}' => r"^{\circ}", // °
        '\u{2070}' => r"^{0}", // ⁰
        '\u{b9}' => r"^{1}", // ¹
        '\u{b2}' => r"^{2}", // ²
        '\u{b3}' => r"^{3}", // ³
        '\u{2074}' => r"^{4}", // ⁴
        '\u{2075}' => r"^{5}", // ⁵
        '\u{2076}' => r"^{6}", // ⁶
        '\u{2077}' => r"^{7}", // ⁷
        '\u{2078}' => r"^{8}", // ⁸
        '\u{2079}' => r"^{9}", // ⁹
        '\u{207b}' => r"^{-}", // ⁻
        '\u{2080}' => r"_{0}", // ₀
        '\u{2081}' => r"_{1}", // ₁
        '\u{2082}' => r"_{2}", // ₂
        '\u{2083}' => r"_{3}", // ₃
        _ => return None,
    })
}

/// Text symbols pdflatex does not read from utf8 text.
fn punctuation(c: char) -> Option<&'static str> {
    Some(match c {
        '\u{a0}' => r"~",
        '\u{2009}' => r"\,",
        '\u{2013}' => r"--", // –
        '\u{2014}' => r"---", // —
        '\u{2018}' => r"`", // ‘
        '\u{2019}' => r"'", // ’
        '\u{201c}' => r"``", // “
        '\u{201d}' => r"''", // ”
        '\u{2026}' => r"\ldots{}", // …
        '\u{2030}' => r"\textperthousand{}", // ‰
        _ => return None,
    })
}

/// Text which LaTeX typesets literally. Greek letters, `±`, `∞`, superscripts and the like become math
/// (`ensuremath`), Latin letters with accents stay, other characters are folded to their ASCII compatibility form
/// where they have one.
pub fn escape_latex(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    push_escaped(&mut out, text);
    out
}

fn push_escaped(out: &mut String, text: &str) {
    for c in text.chars() {
        if let Some(s) = special(c) {
            out.push_str(s);
        } else if c.is_ascii() {
            out.push(c);
        } else if let Some(s) = symbol(c) {
            out.push_str("\\ensuremath{");
            out.push_str(s);
            out.push('}');
        } else if let Some(s) = punctuation(c) {
            out.push_str(s);
        } else if u32::from(c) < 0x180 && c.is_alphabetic() {
            out.push(c);
        } else {
            let start = out.len();
            for f in std::iter::once(c).nfkd().filter(char::is_ascii) {
                match special(f) {
                    Some(s) => out.push_str(s),
                    None => out.push(f),
                }
            }
            if out.len() == start {
                out.push(c);
            }
        }
    }
}

/// The blocks of a document (no preamble), with a final newline.
pub fn render_latex(document: &Document) -> Result<String, ReportError> {
    let labels = labels(&document.blocks)?;
    let mut out = String::new();
    blocks(&mut out, &document.blocks, &labels)?;
    if document.bibliography {
        out.push_str("\n\n\\bibliographystyle{unsrt}\n\\bibliography{references}");
    }
    out.push('\n');
    Ok(out)
}

/// A LaTeX document with preamble.
pub fn render_latex_standalone(document: &Document) -> Result<String, ReportError> {
    let body = render_latex(document)?;
    Ok(format!(
        "\\documentclass{{article}}\n\
         \\usepackage[T1]{{fontenc}}\n\
         \\usepackage[utf8]{{inputenc}}\n\
         \\usepackage{{amsmath}}\n\
         \\usepackage{{graphicx}}\n\
         \\usepackage{{booktabs}}\n\
         \\usepackage{{longtable}}\n\
         \\usepackage{{hyperref}}\n\
         \\title{{{}}}\n\
         \\date{{}}\n\
         \\begin{{document}}\n\
         \\maketitle\n\n\
         {body}\n\
         \\end{{document}}\n",
        escape_latex(&document.title)
    ))
}

/// One block, its references resolved among the blocks of `context` (which holds it).
pub fn render_latex_block(block: &Block, context: &[Block]) -> Result<String, ReportError> {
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
        Block::Equation { latex, label, .. } => {
            out.push_str("\\begin{equation}");
            if !label.is_empty() {
                push_label(out, label);
            }
            out.push('\n');
            out.push_str(strip(latex));
            out.push_str("\n\\end{equation}");
        }
        // a longtable breaks across pages: the caption and the label head the first page, the header repeats
        Block::Table(table) => {
            let columns = table.alignment();
            let header: Vec<String> = table.header.iter().map(|h| escape_latex(h)).collect();
            let header = header.join(" & ");
            // the rows before the caption: the first unknown label of a row is the one reported
            let mut rows = String::new();
            for row in &table.rows {
                for (i, cell) in row.iter().enumerate() {
                    if i > 0 {
                        rows.push_str(" & ");
                    }
                    inline(&mut rows, cell, labels)?;
                }
                rows.push_str(" \\\\\n");
            }
            out.push_str(&format!("\\begin{{longtable}}{{{columns}}}\n\\caption{{"));
            inlines(out, &table.caption, labels)?;
            out.push('}');
            push_label(out, &table.label);
            out.push_str(&format!(
                " \\\\\n\\toprule\n{header} \\\\\n\\midrule\n\\endfirsthead\n\
                 \\multicolumn{{{}}}{{l}}{{\\small\\tablename~\\thetable{{}} (continued)}} \\\\\n\
                 \\toprule\n{header} \\\\\n\\midrule\n\\endhead\n\
                 \\bottomrule\n\\endlastfoot\n",
                columns.chars().count()
            ));
            out.push_str(&rows);
            out.push_str("\\end{longtable}");
        }
        Block::Figure { path, caption, label } => {
            out.push_str("\\begin{figure}[htbp]\n\\centering\n\\includegraphics[width=\\linewidth]{");
            out.push_str(&graphics_path(path));
            out.push_str("}\n\\caption{");
            inlines(out, caption, labels)?;
            out.push_str("}\n");
            push_label(out, label);
            out.push_str("\n\\end{figure}");
        }
        Block::Section { title, blocks: inner, level, label } => {
            let command = SECTIONS[((*level).clamp(1, 4) - 1) as usize];
            out.push('\\');
            out.push_str(command);
            out.push('{');
            push_escaped(out, title);
            out.push('}');
            if !label.is_empty() {
                push_label(out, label);
            }
            if !inner.is_empty() {
                out.push_str("\n\n");
                blocks(out, inner, labels)?;
            }
        }
    }
    Ok(())
}

fn push_label(out: &mut String, label: &str) {
    out.push_str("\\label{");
    out.push_str(label);
    out.push('}');
}

/// The path as Python's `PurePosixPath` writes it (no `.` parts, no repeated or trailing `/`), an `.svg` replaced
/// by the `.png` next to it (pdflatex reads no SVG).
fn graphics_path(path: &str) -> String {
    let root = if path.starts_with("//") && !path.starts_with("///") {
        "//"
    } else if path.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let mut out = format!("{root}{}", parts.join("/"));
    if out.is_empty() {
        out.push('.');
        return out;
    }
    if let Some(name) = parts.last() {
        // a suffix needs a stem which is not only dots (".svg" and "..svg" have none)
        if let Some(dot) = name.rfind('.') {
            if name[..dot].chars().any(|c| c != '.') && name[dot..].eq_ignore_ascii_case(".svg") {
                out.truncate(out.len() - (name.len() - dot));
                out.push_str(".png");
            }
        }
    }
    out
}

fn inlines(out: &mut String, content: &[Inline], labels: &Labels<'_>) -> Result<(), ReportError> {
    content.iter().try_for_each(|span| inline(out, span, labels))
}

fn inline(out: &mut String, span: &Inline, labels: &Labels<'_>) -> Result<(), ReportError> {
    match span {
        Inline::Text(text) => push_escaped(out, text),
        Inline::Code(text) => {
            out.push_str("\\texttt{");
            push_escaped(out, text);
            out.push('}');
        }
        Inline::Math { latex, .. } => {
            out.push('$');
            out.push_str(latex);
            out.push('$');
        }
        Inline::Cite(keys) => {
            out.push_str("\\cite{");
            out.push_str(&keys.join(","));
            out.push('}');
        }
        Inline::Ref(label) => match target(labels, label)? {
            Kind::Equation => out.push_str(&format!("Equation~\\eqref{{{label}}}")),
            kind => out.push_str(&format!("{}~\\ref{{{label}}}", kind.name())),
        },
    }
    Ok(())
}
