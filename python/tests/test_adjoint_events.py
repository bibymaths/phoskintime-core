"""``Model.adjoint_gradient`` on a model with events (ACCEPTANCE.md, "Adjoint gradients with events"): an invented
decay A' = -k A with a dose at a time that is a parameter and a state event that doses again at a threshold."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phoskintime_core import Model, UnsupportedError

TIMES = [0.0, 0.5, 1.6, 2.5, 4.0]
TIGHT = {"rtol": 1e-11, "atol": 1e-13}
PARS = ["k", "T", "dose", "thr"]


def document(extra: dict | None = None) -> dict:
    def event(name, trigger, math_):
        return {"id": name, "trigger": trigger, "initial_value": True, "persistent": True,
                "use_values_from_trigger_time": True, "assignments": [{"target": "A", "math": math_}],
                **(extra or {})}

    return {
        "format": "phoskintime-core-model/1", "id": "dosed", "source": {"invented": "python/tests"},
        "constants": [{"id": k, "value": v} for k, v in (("k", 0.8), ("T", 1.1), ("dose", 0.7), ("thr", 0.4))],
        "discrete": [], "states": [{"id": "A", "initial": 2.0}], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": "d", "rate": ["*", "k", "A"], "stoichiometry": [["A", -1]]}], "rate_rules": [],
        "events": [event("at", ["geq", "time", "T"], ["+", "A", "dose"]),
                   event("low", ["lt", "A", "thr"], ["+", "A", "dose"])],
        "observables": [], "breakpoints": [],
    }


@pytest.fixture(scope="module")
def model() -> Model:
    return Model.from_json(json.dumps(document()))


def loss(model, weights, theta) -> float:
    y = model.simulate(TIMES, constants=theta, method="KenCarp5", rtol=1e-13, atol=1e-15)
    return float(np.sum(weights * np.asarray(y)))


@pytest.mark.parametrize("adjoint", ["discrete", "interpolated", "backsolve"])
def test_adjoint_gradient_with_events(model, adjoint):
    weights = np.array([[math.cos(i)] for i in range(len(TIMES))])
    theta = {"k": 0.8, "T": 1.1, "dose": 0.7, "thr": 0.4}
    values, grad = model.adjoint_gradient(TIMES, weights, PARS, adjoint, method="KenCarp5", **TIGHT)
    assert np.asarray(values).shape == (len(TIMES), 1)
    fd = []
    for name in PARS:
        def central(h, name=name):
            return (loss(model, weights, {**theta, name: theta[name] + h})
                    - loss(model, weights, {**theta, name: theta[name] - h})) / (2 * h)

        h = 1e-4 * theta[name]
        fd.append((4 * central(h / 2) - central(h)) / 3)
    assert np.linalg.norm(np.asarray(grad) - fd) <= 1e-5 * np.linalg.norm(fd)


def test_refusals(model):
    weights = np.ones((len(TIMES), 1))
    delayed = Model.from_json(json.dumps(document({"delay": 0.2})))
    with pytest.raises(UnsupportedError, match="delay"):
        delayed.adjoint_gradient(TIMES, weights, ["k"], "discrete", method="KenCarp5")
    with pytest.raises(Exception, match="adjoint must be"):
        model.adjoint_gradient(TIMES, weights, ["k"], "nope")
    with pytest.raises(Exception, match="shape"):
        model.adjoint_gradient(TIMES, weights[:2], ["k"], "discrete", method="KenCarp5")
