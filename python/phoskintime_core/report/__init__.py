"""Report documents as LaTeX, Typst and PDF, with the names PhosKinTime uses from ``sbmlsim.report``.

``report.document`` holds the model (``Document``, ``Section``, ``Table``, ``Equation``, ``p`` and the inline spans),
``report.render`` the renderers (``LaTeXRenderer``, ``TypstRenderer``) and ``compile_pdf``. The text the renderers
write is ``sbmlsim.report`` 0.84.0's byte for byte (``gates/r1_report.py``). No Typst compiler is bundled:
``compile_pdf`` runs an external one (the ``typst`` Python package or executable). There is no HTML renderer.
"""
from .document import Cite, Code, Document, Equation, Figure, Math, Paragraph, Ref, Section, Table, Text, p
from .render import LaTeXRenderer, TypstRenderer, compile_pdf, escape_latex, escape_typst

__all__ = [
    "Cite", "Code", "Document", "Equation", "Figure", "LaTeXRenderer", "Math", "Paragraph", "Ref", "Section", "Table",
    "Text", "TypstRenderer", "compile_pdf", "escape_latex", "escape_typst", "p",
]
