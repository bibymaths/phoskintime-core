"""SBML written from a core model, and the validator, both of the Rust crate ``pkt-sbml`` (no libSBML).

:func:`write_sbml` is the writer (``crates/pkt-sbml/src/write.rs``): the document reads back to the same model and
is refused if it has a validation error. :func:`validate_sbml` gives libSBML's consistency rules as findings, with
libSBML's error ids.

``metadata`` (Level 3 only) adds what a core model does not record; it changes no mathematics::

    {
        "unit_definitions": {"per_min": [{"kind": "second", "exponent": -1, "multiplier": 60}]},
        "model": {"name": ..., "sbo": "SBO:0000062", "notes": "text\\n\\nsecond paragraph",
                  "annotations": [["bqbiol:hasTaxon", "taxonomy/9606"]],
                  "creators": [{"family": ..., "given": ..., "email": ..., "organization": ...}],
                  "created": "2026-01-01T00:00:00Z", "modified": "2026-01-01T00:00:00Z",
                  "time_units": "min", "substance_units": "dimensionless", "extent_units": "dimensionless",
                  "volume_units": ..., "area_units": ..., "length_units": ...},
        "elements": {id: {"units": ..., "name": ..., "sbo": ..., "notes": ..., "annotations": [...],
                          "distribution": "lognormal(mu, sigma)", "distribution_name": ...}},
    }

An element is a compartment, species, parameter, reaction or event of the written document; ``units`` is the unit of a
compartment or parameter and the substance unit of a species. ``distribution`` (parameters only; ``normal``,
``lognormal`` or ``uniform``) is the SBML distrib package. A resource without ``://`` or ``urn:`` gets
``https://identifiers.org/`` in front.
"""
from __future__ import annotations

import json
from typing import Any

from . import _core


def write_sbml(model: Any, *, level: int = 3, version: int = 2, rest=None, metadata: dict | None = None) -> dict:
    """The SBML document of ``model`` (a ``Model``, its JSON text or the dict of the format).

    ``rest`` is the rest state of a model with a ``steady_state`` start, in the order of the model's states
    (``Model.steady_state(t0)["y"]``). Gives ``{"text", "left_out", "warnings"}``: the document, the fields of the
    model SBML has no place for, and the validator's findings below an error. Raises ``UnsupportedError`` for what the
    level cannot say and ``InvalidError`` for a model or metadata that cannot be written.
    """
    if not isinstance(model, str):
        model = json.dumps(model) if isinstance(model, dict) else model.json
    return _core.sbml_write(model, level=level, version=version, rest=rest,
                            metadata=None if metadata is None else json.dumps(metadata, allow_nan=False))


def validate_sbml(text: str, **categories: bool) -> list[dict]:
    """The findings of the validator on the SBML document ``text``.

    Each is ``{"id", "severity", "category", "package", "line", "column", "message"}``; ``severity`` is ``info``,
    ``warning``, ``error`` or ``fatal`` and ``id`` libSBML's error id. ``identifier``, ``general``, ``sbo``, ``mathml``,
    ``units``, ``strict_units``, ``overdetermined`` and ``modeling_practice`` (all ``True``) switch the categories.
    libSBML's ``checkConsistency`` leaves ``strict_units`` off (with it on, a unit warning can be listed twice).
    Packages other than core are not validated.
    """
    return _core.sbml_validate(text, **categories)
