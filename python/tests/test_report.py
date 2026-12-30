"""``phoskintime_core.report`` on a small invented document. That its text is ``sbmlsim.report``'s is checked against
it by ``gates/r1_report.py``."""
from __future__ import annotations

import sys

import pytest

from phoskintime_core.report.document import Document, Equation, Ref, Section, Table, p
from phoskintime_core.report.render import LaTeXRenderer, TypstRenderer, compile_pdf


def document() -> Document:
    table = Table(p("Rates").content, ("name", "value"), (("k_1", "0.5 µM"),), label="tab:r")
    equation = Equation("a = b", "a = b", label="eq:a")
    return Document("Invented: A_1", (p("See the table."), Section("Equations", (equation, table), label="sec:e")))


def test_renderers():
    tex = LaTeXRenderer().render_standalone(document())
    assert tex.startswith("\\documentclass{article}\n") and "\\title{Invented: A\\_1}" in tex
    assert "k\\_1 & 0.5 \\ensuremath{\\mu}M \\\\" in tex
    typ = TypstRenderer().render(document())
    assert "= Equations <sec:e>\n\n$ a = b $ <eq:a>" in typ and "[k\\_1],\n  [0.5 µM]" in typ


def test_block():
    renderer = TypstRenderer()
    d = document()
    renderer.render(d)
    assert renderer.block(d.blocks[1]).startswith("= Equations <sec:e>")


def test_errors():
    with pytest.raises(ValueError, match="has 1 cells, the header 2"):
        Table((), ("a", "b"), (("x",),), label="t")
    with pytest.raises(ValueError, match="duplicate label 'a'"):
        TypstRenderer().render(Document("t", (Equation("x", "x", "a"), Equation("x", "x", "a"))))
    with pytest.raises(ValueError, match="unknown label 'z'"):
        from phoskintime_core.report.document import Ref

        LaTeXRenderer().render(Document("t", (p(Ref("z")),)))
    with pytest.raises(TypeError, match="unknown block"):
        LaTeXRenderer().render(Document("t", ("text",)))


def test_a_raising_render_resets_the_renderer():
    good = Equation("x", "x", label="eq:x")
    renderer = LaTeXRenderer()
    renderer.render(Document("t", (good,)))
    refers = Table((Ref("eq:x"),), ("h",), (), label="tab")
    bad = Document("t", (good, refers, Equation("y", "y", label="eq:x")))
    for fail in (lambda: renderer.render(bad), lambda: renderer.render_standalone(bad),
                 lambda: renderer.block(Table((Ref("nowhere"),), ("h",), (), label="u"))):
        renderer.render(Document("t", (good, refers)))
        with pytest.raises(ValueError):
            fail()
        assert renderer._blocks == ()
        assert renderer.block(good) == LaTeXRenderer().block(good)


def test_compile_pdf(tmp_path):
    pytest.importorskip("typst")
    source = tmp_path / "a.typ"
    source.write_text(TypstRenderer().render(document()), encoding="utf-8")
    assert compile_pdf(source, typst="python") == tmp_path / "a.pdf"
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
    (tmp_path / "bad.typ").write_text("#nonsense(", encoding="utf-8")
    with pytest.raises(RuntimeError, match="typst could not compile 'bad.typ'"):
        compile_pdf(tmp_path / "bad.typ")


def test_compile_pdf_with_an_executable(tmp_path):
    """A stand-in for the executable: the arguments and the error are what is checked."""
    if sys.platform == "win32":  # a batch file; %~dpn0 is its path without the extension
        exe = tmp_path / "typst.cmd"
        exe.write_text('@echo off\r\necho %* > "%~dpn0.args"\r\n'
                       'echo %* | findstr /c:"bad" >nul && (echo broken 1>&2 & exit /b 1)\r\nexit /b 0\r\n')
    else:
        exe = tmp_path / "typst"
        exe.write_text('#!/bin/sh\necho "$@" > "$0.args"\ncase "$*" in *bad*) echo broken >&2; exit 1;; esac\n')
        exe.chmod(0o755)
    source = tmp_path / "a.typ"
    compile_pdf(source, typst=str(exe), font_paths=[tmp_path])
    assert (tmp_path / "typst.args").read_text().split() == [
        "compile", "--root", str(tmp_path), "--font-path", str(tmp_path), "--", str(source), str(tmp_path / "a.pdf")]
    with pytest.raises(RuntimeError, match="could not compile 'bad.typ': broken"):
        compile_pdf(tmp_path / "bad.typ", typst=str(exe))


def test_compile_pdf_without_typst(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "typst", None)
    monkeypatch.setenv("PATH", str(tmp_path))
    for choice, message in (("auto", "no Typst to make the PDF with"), ("python", "cannot be imported"),
                            ("binary", "no executable 'typst' on PATH"), ("/nowhere/typst", "no executable")):
        with pytest.raises(RuntimeError, match=message):
            compile_pdf(tmp_path / "a.typ", typst=choice)


def test_section_levels_below_one():
    """A level of 0 or below renders as a top-level section, as sbmlsim's renderers do (R1; the module read the level
    as unsigned and raised OverflowError on a negative one)."""
    for level in (0, -1, -(2**62)):
        d = Document("t", (Section("S", (p("x"),), level=level),))
        top = Document("t", (Section("S", (p("x"),), level=1),))
        assert TypstRenderer().render(d) == TypstRenderer().render(top)
        assert LaTeXRenderer().render_standalone(d) == LaTeXRenderer().render_standalone(top)
