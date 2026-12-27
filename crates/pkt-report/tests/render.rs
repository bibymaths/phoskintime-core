//! The renderers' rules on small invented documents. That the text is `sbmlsim.report`'s is checked against it by
//! `gates/r1_report.py`.

use pkt_report::*;

fn text(t: &str) -> Inline {
    Inline::Text(t.into())
}

fn document() -> Document {
    let table = Table {
        caption: vec![text("Rates")],
        header: vec!["name".into(), "value".into()],
        rows: vec![vec![Inline::Code("k_1".into()), text("0.5 µM")]],
        label: "tab:r".into(),
        align: String::new(),
    };
    Document {
        title: "A_1".into(),
        blocks: vec![Block::Section {
            title: "S".into(),
            level: 1,
            label: "sec:s".into(),
            blocks: vec![
                Block::Paragraph(vec![Inline::Code("x".into()), text(".y "), Inline::Ref("tab:r".into())]),
                Block::Equation { latex: " a = b \n".into(), typst: " a = b ".into(), label: "eq:a".into() },
                Block::Table(table),
            ],
        }],
        bibliography: false,
    }
}

#[test]
fn latex() {
    let out = render_latex(&document()).unwrap();
    assert!(out.starts_with("\\section{S}\\label{sec:s}\n\n\\texttt{x}.y Table~\\ref{tab:r}\n\n"), "{out}");
    assert!(out.contains("\\begin{equation}\\label{eq:a}\na = b\n\\end{equation}"), "{out}");
    assert!(out.contains("\\texttt{k\\_1} & 0.5 \\ensuremath{\\mu}M \\\\\n\\end{longtable}\n"), "{out}");
}

#[test]
fn typst() {
    let out = render_typst(&document()).unwrap();
    assert!(out.contains("[A\\_1])\n\n= S <sec:s>\n\n#raw(\"x\")\\.y #ref(<tab:r>)\n\n$ a = b $ <eq:a>"), "{out}");
    assert!(out.contains("columns: 2,\n  align: (left, right,),\n  table.header([name], [value]),\n  raw(\"k_1\")"));
}

#[test]
fn labels_are_unique_and_known() {
    let mut d = document();
    d.blocks.push(Block::Paragraph(vec![Inline::Ref("nowhere".into())]));
    assert_eq!(render_latex(&d), Err(ReportError::UnknownLabel("nowhere".into())));
    d.blocks.push(Block::Equation { latex: "x".into(), typst: "x".into(), label: "sec:s".into() });
    assert_eq!(render_typst(&d), Err(ReportError::DuplicateLabel("sec:s".into())));
}

#[cfg(feature = "pdf")]
#[test]
fn pdf() {
    let dir = std::env::temp_dir().join(format!("pkt-report-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("a.typ");
    std::fs::write(&source, render_typst(&document()).unwrap()).unwrap();
    compile_pdf(&source, &dir.join("a.pdf"), &PdfOptions::default()).unwrap();
    assert!(std::fs::read(dir.join("a.pdf")).unwrap().starts_with(b"%PDF"));
    std::fs::write(&source, "#image(\"../outside.png\")").unwrap();
    assert!(compile_pdf(&source, &dir.join("b.pdf"), &PdfOptions::default()).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}
