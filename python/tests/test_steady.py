"""``Model.steady_state`` and ``Model.rest_report`` on invented models with closed forms (B2)."""
from __future__ import annotations

import json

import numpy as np
import pytest

import phoskintime_core
from phoskintime_core import Cancelled, Model, _core


def document(states, reactions, constants=()) -> str:
    return json.dumps({
        "format": "phoskintime-core-model/1", "id": "m", "source": {"invented": "python/tests"},
        "constants": [{"id": k, "value": v} for k, v in constants], "discrete": [],
        "states": [{"id": s, "initial": v} for s, v in states], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": r, "rate": rate, "stoichiometry": s} for r, rate, s in reactions],
        "rate_rules": [], "events": [], "observables": [], "breakpoints": [],
    })


def decay(kin=1.5, k=0.5) -> Model:
    """A' = kin - k A: rest kin / k, eigenvalue -k."""
    return Model.from_json(document(
        [("A", 0.0)], [("in", "kin", [["A", 1]]), ("out", ["*", "k", "A"], [["A", -1]])], [("kin", kin), ("k", k)]))


def pair() -> Model:
    """A <-> B (k1 = 2, k2 = 3): one law, A* = 0.6 (A + B), eigenvalue -5."""
    return Model.from_json(document(
        [("A", 1.0), ("B", 0.0)],
        [("f", ["*", 2.0, "A"], [["A", -1], ["B", 1]]), ("r", ["*", 3.0, "B"], [["B", -1], ["A", 1]])]))


def test_steady_state_record():
    r = decay().steady_state(0.0, [7.0])
    assert r["accepted"] and r["status"] == "converged" and r["reason"] is None
    np.testing.assert_allclose(r["y"], [3.0], atol=1e-9)
    assert r["max_abs_rate"] <= 1e-8 and r["min_state"] == pytest.approx(3.0)
    assert r["max_real_eigenvalue"] == pytest.approx(-0.5) and r["stability_checked"]
    assert r["tolerance"] == 1e-8 and r["wall_time_s"] >= 0.0 and r["steps"] > 0 and r["time_reached"] > 0.0
    assert r["conservation_laws"] == 0 and r["rounding_floor"] is False


def test_constants_guess_and_conserved_totals():
    r = decay().steady_state(0.0, constants={"kin": 3.0})
    np.testing.assert_allclose(r["y"], [6.0], atol=1e-9)
    r = pair().steady_state(0.0, np.array([1.0, 4.0]))
    np.testing.assert_allclose(r["y"], [3.0, 2.0], atol=1e-9)
    assert r["conservation_laws"] == 1


def test_limits():
    slow = decay(1.0, 1e-3)
    r = slow.steady_state(0.0, max_time=1e-3)
    assert r["status"] == "max_time" and not r["accepted"] and r["y"] is None
    assert r["reason"].startswith("stopped at the max_time limit")
    r = slow.steady_state(0.0, wall_time=1e-12)
    assert r["status"] == "wall_time" and r["y"] is None and r["max_real_eigenvalue"] is None
    assert not r["stability_checked"]


def test_refused_and_failed():
    grows = Model.from_json(document([("A", 0.0)], [("in", 1.0, [["A", 1]])]))
    r = grows.steady_state(0.0)
    assert r["status"] == "failed" and not r["accepted"] and r["reason"]
    unstable = Model.from_json(document([("A", 1.0)], [("g", ["-", "A", 1.0], [["A", 1]])]))
    r = unstable.steady_state(0.0)
    assert r["status"] == "converged" and not r["accepted"] and r["y"] is None
    assert r["max_real_eigenvalue"] == pytest.approx(1.0)


def test_cancel():
    slow = decay(1.0, 1e-3)
    with pytest.raises(Cancelled):
        slow.steady_state(0.0, cancel=lambda: True)
    with pytest.raises(KeyError):
        slow.steady_state(0.0, cancel=lambda: {}["no"])
    with pytest.raises(TypeError):
        slow.steady_state(0.0, cancel=1)
    assert slow.steady_state(0.0, cancel=lambda: False)["accepted"]


def test_bad_arguments():
    m = decay()
    for kw in ({"tol": 0.0}, {"max_time": -1.0}, {"wall_time": 0.0}, {"guess": [1.0, 2.0]}, {"guess": [float("nan")]}):
        with pytest.raises(_core.InputError):
            m.steady_state(0.0, **kw)


def test_rest_report():
    r = decay().rest_report(0.0, [1.0])
    assert r == {"max_abs_rate": 1.0, "min_state": 1.0, "max_real_eigenvalue": -0.5, "eigenvalues": "full system"}
    r = pair().rest_report(0.0, [1.0, 4.0])
    assert r["max_abs_rate"] == 10.0 and r["max_real_eigenvalue"] == pytest.approx(-5.0)
    assert r["eigenvalues"] == "conservation-reduced system (1 laws)"


def _roadrunner_to_rest(roadrunner, sbml, max_time, tol=1e-8):
    """PhosKinTime's ``sim.steady.simulate_to_rest``: one CVODE step at a time until ``max |dy/dt| <= tol`` or the
    model time passes ``max_time``."""
    rr = roadrunner.RoadRunner(sbml)
    integ = rr.integrator
    integ.relative_tolerance, integ.absolute_tolerance, integ.variable_step_size = 1e-8, 1e-10, True
    t, steps = 0.0, 0
    while np.abs(rr.getRatesOfChange()).max() > tol:
        if t >= max_time:
            return "max_time", t
        t = float(rr.oneStep(t, min(max_time - t, 1e6 * max(1.0, t)), steps == 0))
        steps += 1
    return "converged", t


def test_max_simulated_time_against_libroadrunner():
    roadrunner = pytest.importorskip("roadrunner")
    # A' = -k A from 1, k = 1e-3: max |dA/dt| = 1e-3 exp(-1e-3 t) <= 1e-8 from t = 1e3 ln 1e5 = 11513
    sbml = ('<?xml version="1.0" encoding="UTF-8"?>'
            '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">'
            '<listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>'
            '<listOfSpecies><species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" '
            'boundaryCondition="false" constant="false"/></listOfSpecies>'
            '<listOfParameters><parameter id="k" value="0.001" constant="true"/></listOfParameters>'
            '<listOfReactions><reaction id="r" reversible="false"><listOfReactants>'
            '<speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants><kineticLaw>'
            '<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>A</ci></apply></math>'
            "</kineticLaw></reaction></listOfReactions></model></sbml>")
    m = phoskintime_core.Model.from_sbml(sbml, state_order=["A"])
    for max_time, status in ((5e3, "max_time"), (1e4, "max_time"), (1.3e4, "converged"), (1e7, "converged")):
        ref, ref_time = _roadrunner_to_rest(roadrunner, sbml, max_time)
        r = m.steady_state(0.0, max_simulated_time=max_time)
        assert (ref, r["status"]) == (status, status), max_time
        assert r["accepted"] == (status == "converged") and (r["y"] is None) == (status == "max_time")
        if status == "max_time":
            assert r["time_reached"] == max_time and ref_time >= max_time
            np.testing.assert_allclose(r["max_abs_rate"], 1e-3 * np.exp(-1e-3 * max_time), rtol=1e-4)
            assert "simulated-time limit" in r["reason"]
        else:
            assert 1.15e4 < r["time_reached"] <= max_time
    plain = m.steady_state(0.0)
    assert plain["status"] == "converged" and plain["time_reached"] != r["time_reached"]
    with pytest.raises(phoskintime_core.CoreError):
        m.steady_state(0.0, max_simulated_time=-1.0)
