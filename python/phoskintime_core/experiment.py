"""Simulation experiments as sbmlsim 0.84 defines them: ``Simulation`` dictionaries read and written by the core.

An experiment is a ``sbmlsim.simulation.Simulation`` written as JSON (``Simulation.to_dict``) and read back with
``Simulation.from_dict``. The core reads and writes the same dictionaries (``pkt_sbml::experiment``, the reference
being sbmlsim 0.84's ``simulation/definition.py``): every field, the values as they are (numbers, formulas,
quantities ``{"value", "unit"}``, uncertain values ``{"uncertain": ...}``, kept without evaluation), and the seed
when there is one. ``roundtrip(d)`` returns the dictionary the core writes for ``d``; for a dictionary sbmlsim wrote
it is equal to ``d``.

What is checked is the shape ``from_dict`` needs and the seed range; sbmlsim's semantic checks (``start < end``,
``times`` and ``steps`` both given) are not repeated here, so a simulation sbmlsim would refuse is read and then
refused when it is run.

Functions:
    roundtrip(d) -> dict: the simulation dictionary ``d`` read by the core and written back.
    from_json(text) -> dict: the dictionary of a JSON text, checked and written back by the core.
    to_json(d) -> str: the JSON of a dictionary, as ``Simulation.to_json`` writes it (with the core's checks).

Raises:
    ValueError: a dictionary the core does not read (the message is the core's).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ._core import InputError, experiment_roundtrip

__all__ = ["from_json", "roundtrip", "to_json"]


def _core_roundtrip(text: str) -> dict[str, Any]:
    try:
        return json.loads(experiment_roundtrip(text))
    except InputError as err:
        raise ValueError(str(err)) from None


def roundtrip(d: Mapping[str, Any]) -> dict[str, Any]:
    """The simulation dictionary ``d`` read by the core and written back (see the module).

    Raises:
        ValueError: ``d`` is not a simulation dictionary the core reads.
    """
    return _core_roundtrip(json.dumps(d, allow_nan=False))


def from_json(text: str) -> dict[str, Any]:
    """The dictionary of a JSON text of a simulation, read and written back by the core.

    Raises:
        ValueError: the text is not a simulation the core reads.
    """
    return _core_roundtrip(text)


def to_json(d: Mapping[str, Any]) -> str:
    """The JSON (indent 2) of the simulation dictionary ``d``, as the core writes it.

    The key order is the core's (sorted maps, fields in sbmlsim's order), not sbmlsim's insertion order: the
    dictionaries compare equal, the bytes may not.

    Raises:
        ValueError: ``d`` is not a simulation dictionary the core reads.
    """
    return json.dumps(roundtrip(d), indent=2)
