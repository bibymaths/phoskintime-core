"""LaTeX and Typst of a document, and the PDF of a Typst file (the Rust crate ``pkt-report``)."""
from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from .. import _core
from .document import Block, Document, Paragraph, Section

__all__ = ["LaTeXRenderer", "TypstRenderer", "compile_pdf", "escape_latex", "escape_typst"]


def escape_latex(text: str) -> str:
    """Text which LaTeX typesets literally."""
    return _core.report_escape(text, "latex")


def escape_typst(text: str) -> str:
    """Text which Typst typesets literally."""
    return _core.report_escape(text, "typst")


def compile_pdf(typ_path: Path | str, pdf_path: Path | str | None = None, *, root: Path | str | None = None,
                font_paths: Sequence[Path | str] = ()) -> Path:
    """Compile a Typst file to PDF.

    Args:
        typ_path: Typst source.
        pdf_path: PDF to write, by default next to the source.
        root: directory the paths in the source are resolved in, by default the source's.
        font_paths: further fonts (files or directories) beside the bundled ones; system fonts are not searched.

    Returns:
        Path of the PDF.

    Raises:
        RuntimeError: when the source cannot be compiled.
    """
    typ_path = Path(typ_path)
    out = Path(pdf_path) if pdf_path else typ_path.with_suffix(".pdf")
    try:
        _core.report_compile_pdf(os.fspath(typ_path), os.fspath(out), None if root is None else os.fspath(root),
                                 [os.fspath(f) for f in font_paths])
    except RuntimeError as err:
        raise RuntimeError(f"typst could not compile '{typ_path.name}': {err}") from err
    return out


def _holds(blocks: Sequence[Block], block: Block) -> bool:
    return any(b is block or (isinstance(b, Section) and _holds(b.blocks, block)) for b in blocks)


class _Renderer:
    _LANGUAGE = ""

    def __init__(self) -> None:
        self._blocks: tuple[Block, ...] = ()

    def render(self, document: Document) -> str:
        """The document as text."""
        text = _core.report_render(document, self._LANGUAGE, False)
        self._blocks = tuple(document.blocks)
        return text

    def block(self, block: Block) -> str:
        """One block; a numbered block of the document rendered before may refer to its labels."""
        if isinstance(block, Paragraph) or not _holds(self._blocks, block):
            self._blocks = (block,)
        return _core.report_block(block, self._blocks, self._LANGUAGE)


class TypstRenderer(_Renderer):
    """Render as Typst source."""

    _LANGUAGE = "typst"


class LaTeXRenderer(_Renderer):
    """Render as a LaTeX fragment (``render``) or a standalone document (``render_standalone``)."""

    _LANGUAGE = "latex"

    def render_standalone(self, document: Document) -> str:
        """The document as a LaTeX document with preamble."""
        text = _core.report_render(document, self._LANGUAGE, True)
        self._blocks = tuple(document.blocks)
        return text
