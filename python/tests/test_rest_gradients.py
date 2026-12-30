"""Gradients from a steady-state start and BDF / LSODA forward sensitivities through the bindings (ACCEPTANCE.md,
"Gradients from steady-state starts and multistep forward sensitivities"): an invented production and decay
A' = kin - k A, started at rest, with a dose at t = 1; closed form A(t) = kin / k (+ dose e^{-k (t - 1)})."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phoskintime_core import Model

TIMES = [0.0, 0.5, 1.5, 3.0]
TIGHT = {"rtol": 1e-11, "atol": 1e-13}
PARS = ["kin", "k", "dose"]
THETA = {"kin": 0.9, "k": 0.6, "dose": 0.4}


@pytest.fixture(scope="module")
def model() -> Model:
    return Model.from_json(json.dumps({
        "format": "phoskintime-core-model/1", "id": "rest", "source": {"invented": "python/tests"},
        "constants": [{"id": k, "value": v} for k, v in THETA.items()],
        "discrete": [], "states": [{"id": "A", "initial": 0.1}], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": "in", "rate": "kin", "stoichiometry": [["A", 1]]},
                      {"id": "out", "rate": ["*", "k", "A"], "stoichiometry": [["A", -1]]}],
        "rate_rules": [],
        "events": [{"id": "d", "trigger": ["geq", "time", 1.0], "initial_value": True, "persistent": True,
                    "use_values_from_trigger_time": True, "assignments": [{"target": "A", "math": ["+", "A", "dose"]}]}],
        "observables": [], "breakpoints": [], "steady_state": {"t_hold": 0.0, "tol": 1e-12},
    }))


def exact_jacobian():
    kin, k, dose = (THETA[p] for p in PARS)
    rows = []
    for t in TIMES:
        e = math.exp(-k * (t - 1.0)) if t >= 1.0 else 0.0
        rows.append([1.0 / k, -kin / k**2 - (dose * (t - 1.0) * e if t >= 1.0 else 0.0), e])
    return np.array(rows)


@pytest.mark.parametrize("adjoint", ["discrete", "interpolated", "backsolve"])
def test_adjoint_gradient_from_a_steady_state_start(model, adjoint):
    weights = np.array([[math.cos(i)] for i in range(len(TIMES))])
    _, grad = model.adjoint_gradient(TIMES, weights, PARS, adjoint, method="KenCarp5", **TIGHT)
    want = weights[:, 0] @ exact_jacobian()
    assert np.linalg.norm(np.asarray(grad) - want) <= 1e-5 * np.linalg.norm(want)


@pytest.mark.parametrize("method", ["BDF", "LSODA"])
def test_multistep_sensitivities(model, method):
    _, jac = model.sensitivities(TIMES, PARS, method=method, **TIGHT)
    got = np.asarray(jac)[:, 0, :]
    want = exact_jacobian()
    for j in range(len(PARS)):
        assert np.linalg.norm(got[:, j] - want[:, j]) <= 1e-5 * np.linalg.norm(want[:, j])
