"""COMBINE (OMEX) archives, read and written by the core (the Rust crate ``pkt-standards``).

An archive is a zip with ``manifest.xml``, which lists every file with its format URI (a COMBINE specification URI
``http://identifiers.org/combine.specifications/...`` or a media type URI ``http://purl.org/NET/mediatypes/...``;
others are refused), and OMEX metadata (``metadata.rdf``).

Functions:
    read(path) -> dict: ``{"contents": [{location, format, master}], "unlisted": [...], "metadata": [...]}``.
    extract(path, out_dir): every file of the archive, the manifest included.
    write(path, entries, metadata=None): a new archive.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from typing import Any

from . import _core

__all__ = ["extract", "read", "write"]


def read(path: str | os.PathLike) -> dict[str, Any]:
    """The manifest, the files it does not list and the OMEX metadata of the archive at ``path``.

    Each metadata entry is ``{"about", "description", "creators": [{given, family, email, organization}], "created",
    "modified"}``. Raises ``UnsupportedError`` for a format URI or location that is refused and ``InvalidError`` for
    an archive that cannot be read.
    """
    return json.loads(_core.omex_read(os.fspath(path)))


def extract(path: str | os.PathLike, out_dir: str | os.PathLike) -> None:
    """Write every file of the archive at ``path`` into ``out_dir``."""
    _core.omex_extract(os.fspath(path), os.fspath(out_dir))


def write(path: str | os.PathLike, entries: Iterable[Mapping[str, Any]], metadata: list[dict] | None = None) -> None:
    """Write an archive.

    Each entry is ``{"location", "format", "master"?}`` with its data as ``"file"`` (a path) or ``"text"``.
    ``metadata`` (as :func:`read` gives it) is written as ``metadata.rdf``.
    """
    spec = {"entries": [dict(e) for e in entries], "metadata": metadata}
    for entry in spec["entries"]:
        if "file" in entry:
            entry["file"] = os.fspath(entry["file"])
    _core.omex_write(os.fspath(path), json.dumps(spec))
