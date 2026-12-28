"""The nanobind slice against the PyO3 module, bit for bit, on a small invented model.

Needs both modules: ``phoskintime_core._core`` (maturin) and ``phoskintime_core_nb`` (CMake; on PYTHONPATH).
"""
import json

import numpy as np
import pytest

from phoskintime_core import _core

nb = pytest.importorskip("phoskintime_core_nb")

MODEL = json.dumps({
    "format": "phoskintime-core-model/1", "id": "chain", "source": {"invented": "bindings/nanobind/tests"},
    "constants": [{"id": "k1", "value": 0.7}, {"id": "k2", "value": 0.2}],
    "discrete": [],
    "states": [{"id": "A", "initial": 2.0}, {"id": "B", "initial": 0.1}],
    "state_order": ["B", "A"],
    "assignments": [{"target": "total", "math": ["+", "A", "B"]}],
    "initial_assignments": [],
    "reactions": [
        {"id": "r1", "rate": ["*", "k1", "A"], "stoichiometry": [["A", -1], ["B", 1]]},
        {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1]]},
    ],
    "rate_rules": [], "events": [], "observables": [], "breakpoints": [],
})
TIMES = np.array([0.0, 0.25, 1.0, 2.5, 4.0, 9.0])


@pytest.mark.parametrize("kwargs", [
    {},
    {"constants": {"k1": 1.3}},
    {"selections": ["A", "total", "r2"], "rtol": 1e-10, "atol": 1e-12, "method": "kencarp5"},
    {"t0": -1.0, "max_steps": 100000},
    {"selections": []},
])
def test_simulate_bits(kwargs):
    old, new = _core.Model.from_json(MODEL), nb.Model.from_json(MODEL)
    assert new.state_ids == old.state_ids == ["B", "A"]
    a, b = old.simulate(TIMES, **kwargs), new.simulate(TIMES, **kwargs)
    assert a.shape == b.shape and a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


@pytest.mark.parametrize("kwargs", [{"constants": {"nope": 1.0}}, {"selections": ["nope"]}, {"method": "nope"}])
def test_errors(kwargs):
    with pytest.raises(_core.InputError) as old:
        _core.Model.from_json(MODEL).simulate(TIMES, **kwargs)
    with pytest.raises(nb.InputError) as new:
        nb.Model.from_json(MODEL).simulate(TIMES, **kwargs)
    assert str(new.value) == str(old.value)
