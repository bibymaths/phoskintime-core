"""SED-ML Level 1 Version 3 and 4: read, written and run by the core (the Rust crate ``pkt-standards``).

Elements, attributes and algorithms that are not covered raise ``UnsupportedError`` with their name. ``notes``,
``annotation``, styles and axes are kept as text. KiSAO ids choose the core's method (CVODE and BDF ids: ``bdf``,
LSODA ids: ``lsoda``, Radau: ``radau``, Dormand-Prince: ``dopri5``, Euler; steady state root finding: the rest
solve); other ids are refused unless ``method=`` names a method.

Functions:
    read(source) -> dict: the document of a file or of a SED-ML text.
    write(document, version=None) -> str: the SED-ML text, at Level 1 ``version`` 3 or 4.
    run(path, ...) -> dict: the reports and plots of an OMEX archive or SED-ML file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import _core

__all__ = ["read", "run", "write"]


def read(source: str | os.PathLike) -> dict[str, Any]:
    """The document of the SED-ML file ``source``, or of ``source`` itself when it is XML text."""
    text = source if isinstance(source, str) and source.lstrip().startswith("<") else Path(source).read_text(encoding="utf-8")
    return json.loads(_core.sedml_read(text))


def write(document: dict, version: int | None = None) -> str:
    """The SED-ML text of ``document`` (as :func:`read` gives it), at Level 1 ``version`` (default: the document's)."""
    return _core.sedml_write(json.dumps(document, allow_nan=False), version=version)


def run(path: str | os.PathLike, *, method: str | None = None, rtol: float | None = None, atol: float | None = None,
        max_steps: int | None = None, keep_going: bool = False, out_dir: str | os.PathLike | None = None) -> dict:
    """Run an OMEX archive or a SED-ML file (its model sources relative to it).

    ``method``, ``rtol``, ``atol`` and ``max_steps`` override the file's algorithm and parameters. With
    ``keep_going`` the outputs that can be produced are and the others are listed in ``refused``; without it the
    first refusal or failure raises. With ``out_dir`` every output is also written as ``<out_dir>/<sedml>/<id>.csv``.

    Gives ``{"outputs": [...], "refused": [{sedml, id, reason}]}``, each output
    ``{"sedml", "id", "name", "kind": "report" | "plot2D" | "plot3D", "columns": [{id, label, values}],
    "curves": [{id, x, y, z}], "shape"}``. The runs of a repeated task follow each other in ``values``; ``shape`` is
    ``[iterations, points]`` when they have one length.
    """
    return _core.sedml_run(os.fspath(path), method=method, rtol=rtol, atol=atol, max_steps=max_steps,
                           keep_going=keep_going, out_dir=None if out_dir is None else os.fspath(out_dir))
