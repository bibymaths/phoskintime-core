"""The document model: a ``Document`` of blocks whose text is a sequence of inline spans.

The classes, their fields and ``p`` are those of ``sbmlsim.report.document`` (0.84.0), so code which builds a report
there builds it here by changing its imports. The renderers (``render``) number nothing themselves: tables, figures,
equations and sections are referred to by their label.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "Block", "Cite", "Code", "Document", "Equation", "Figure", "Inline", "Math", "Paragraph", "Ref", "Section",
    "Table", "Text", "p",
]


@dataclass(frozen=True)
class Text:
    """Plain text, escaped by the renderers."""

    text: str


@dataclass(frozen=True)
class Code:
    """Literal text in a monospace font, e.g. an identifier."""

    text: str


@dataclass(frozen=True)
class Math:
    """Inline formula, in LaTeX and in Typst."""

    latex: str
    typst: str


@dataclass(frozen=True)
class Cite:
    """Citation of the references with these keys."""

    keys: tuple[str, ...]


@dataclass(frozen=True)
class Ref:
    """Reference to the table, figure, equation or section with this label."""

    label: str


Inline = Text | Code | Math | Cite | Ref


@dataclass(frozen=True)
class Paragraph:
    """Paragraph of inline spans."""

    content: tuple[Inline, ...]
    key: str = ""


@dataclass(frozen=True)
class Equation:
    """Display equation, in LaTeX and in Typst."""

    latex: str
    typst: str
    label: str = ""
    key: str = ""


@dataclass(frozen=True)
class Table:
    """Table with a caption and a header. ``align``: one of ``l``, ``r``, ``c`` per column; empty: the first column
    left, the others right."""

    caption: tuple[Inline, ...]
    header: tuple[str, ...]
    rows: tuple[tuple[str | Code | Math, ...], ...]
    label: str
    align: str = ""
    key: str = ""

    def __post_init__(self) -> None:
        n = len(self.header)
        if self.align and (len(self.align) != n or set(self.align) - set("lrc")):
            raise ValueError(
                f"align '{self.align}' of table '{self.label}' must be one of l, r, c per column ({n} columns)")
        for row in self.rows:
            if len(row) != n:
                raise ValueError(f"row of table '{self.label}' has {len(row)} cells, the header {n}")

    @property
    def alignment(self) -> str:
        """The alignment characters, one per column."""
        if self.align:
            return self.align
        return "l" + "r" * (len(self.header) - 1) if self.header else ""


@dataclass(frozen=True)
class Figure:
    """Figure with a caption; ``path`` is relative to the output directory."""

    path: str
    caption: tuple[Inline, ...]
    label: str
    key: str = ""


@dataclass(frozen=True)
class Section:
    """Section with a title and blocks; ``level`` 1 is a top level section."""

    title: str
    blocks: tuple[Block, ...]
    level: int = 1
    label: str = ""
    key: str = ""


Block = Paragraph | Equation | Table | Figure | Section


@dataclass(frozen=True)
class Document:
    """Document with a title and blocks. ``references``: the cited references, of which the renderers only ask
    whether there are any: then they write the list of references, from the files ``references.bib`` (and, for
    Typst, ``references.csl``) which the caller puts next to the output."""

    title: str
    blocks: tuple[Block, ...]
    references: tuple[Any, ...] = ()


def p(*parts: str | Inline, key: str = "") -> Paragraph:
    """A paragraph; a string part is a ``Text``."""
    return Paragraph(tuple(Text(part) if isinstance(part, str) else part for part in parts), key=key)
