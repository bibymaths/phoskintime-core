"""LaTeX and Typst of a document (the Rust crate ``pkt-report``), and the PDF of a Typst file by an external Typst:
no compiler is bundled."""
from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Sequence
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


def compile_pdf(typ_path: Path | str, pdf_path: Path | str | None = None, *, typst: str = "auto",
                root: Path | str | None = None, font_paths: Sequence[Path | str] = ()) -> Path:
    """Compile a Typst file to PDF with a Typst found on this machine.

    Args:
        typ_path: Typst source.
        pdf_path: PDF to write, by default next to the source.
        typst: which Typst: ``"python"`` (the ``typst`` Python package), ``"binary"`` (the ``typst`` executable on
            PATH), the path of an executable, or ``"auto"`` (the package if it imports, else the executable).
        root: directory the paths in the source are resolved in, by default the source's.
        font_paths: further directories of fonts.

    Returns:
        Path of the PDF.

    Raises:
        RuntimeError: when there is no such Typst, or it cannot compile the source.
    """
    typ_path = Path(typ_path)
    out = Path(pdf_path) if pdf_path else typ_path.with_suffix(".pdf")
    run = _compiler(os.fspath(typst))
    try:
        run(os.fspath(typ_path), os.fspath(out), os.fspath(typ_path.parent if root is None else root),
            [os.fspath(f) for f in font_paths])
    except Exception as err:
        raise RuntimeError(f"typst could not compile '{typ_path.name}': {err}") from err
    return out


_Run = Callable[[str, str, str, list[str]], None]


def _package() -> _Run | None:
    """The ``typst`` Python package, or None when it cannot be imported."""
    try:
        import typst  # noqa: PLC0415
    except ImportError:
        return None

    def run(source: str, output: str, root: str, fonts: list[str]) -> None:
        typst.compile(source, output=output, root=root, font_paths=fonts)

    return run


def _executable(path: str) -> _Run:
    def run(source: str, output: str, root: str, fonts: list[str]) -> None:
        command = [path, "compile", "--root", root]
        for folder in fonts:
            command += ["--font-path", folder]
        done = subprocess.run([*command, "--", source, output], capture_output=True, text=True, errors="replace")
        if done.returncode != 0:
            raise RuntimeError(done.stderr.strip() or f"exit status {done.returncode}")

    return run


def _compiler(choice: str) -> _Run:
    if choice in ("auto", "python"):
        package = _package()
        if package is not None:
            return package
        if choice == "python":
            raise RuntimeError("no Typst: the Python package 'typst' cannot be imported (pip install typst)")
    name = "typst" if choice in ("auto", "binary") else choice
    found = shutil.which(name)
    if found is not None:
        return _executable(found)
    if choice == "auto":
        raise RuntimeError("no Typst to make the PDF with: install the Python package (pip install typst) or put a "
                           "'typst' executable on PATH; the .typ file can be compiled anywhere")
    raise RuntimeError(f"no Typst: no executable '{name}'" + (" on PATH" if choice == "binary" else ""))


def _holds(blocks: Sequence[Block], block: Block) -> bool:
    return any(b is block or (isinstance(b, Section) and _holds(b.blocks, block)) for b in blocks)


class _Renderer:
    _LANGUAGE = ""

    def __init__(self) -> None:
        self._blocks: tuple[Block, ...] = ()

    def render(self, document: Document) -> str:
        """The document as text."""
        return self._render(document, False)

    def _render(self, document: Document, standalone: bool) -> str:
        """Render and keep the document's blocks for ``block``; a render which raises leaves the renderer empty."""
        self._blocks = ()
        text = _core.report_render(document, self._LANGUAGE, standalone)
        self._blocks = tuple(document.blocks)
        return text

    def block(self, block: Block) -> str:
        """One block; a numbered block of the document rendered before may refer to its labels."""
        context = self._blocks
        if isinstance(block, Paragraph) or not _holds(context, block):
            context = (block,)
        self._blocks = ()
        text = _core.report_block(block, context, self._LANGUAGE)
        self._blocks = context
        return text


class TypstRenderer(_Renderer):
    """Render as Typst source."""

    _LANGUAGE = "typst"


class LaTeXRenderer(_Renderer):
    """Render as a LaTeX fragment (``render``) or a standalone document (``render_standalone``)."""

    _LANGUAGE = "latex"

    def render_standalone(self, document: Document) -> str:
        """The document as a LaTeX document with preamble."""
        return self._render(document, True)
