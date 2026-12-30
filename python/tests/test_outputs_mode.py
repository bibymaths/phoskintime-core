"""``outputs="step"``: a Runge-Kutta run's steps do not depend on its output times, so a time shared by two grids gets
the same bits (an invented stiff phosphorylation cycle with a knot)."""
import json

import numpy as np
import pytest

from phoskintime_core import Model

MODEL = {
    "format": "phoskintime-core-model/1", "id": "t", "source": {"sbml_sha256": "0"},
    "constants": [{"id": "k1", "value": 40.0}, {"id": "k2", "value": 3.0}, {"id": "km", "value": 0.05},
                  {"id": "d", "value": 0.7}],
    "discrete": [], "states": [{"id": "S", "initial": 1.0}, {"id": "P", "initial": 0.0}, {"id": "PP", "initial": 0.0}],
    "assignments": [], "initial_assignments": [],
    "reactions": [
        {"id": "r1", "rate": ["/", ["*", "k1", "S"], ["+", "km", "S"]], "stoichiometry": [["S", -1], ["P", 1]]},
        {"id": "r2", "rate": ["*", "k2", "P"], "stoichiometry": [["P", -1], ["PP", 1]]},
        {"id": "r3", "rate": ["*", "d", "PP", ["piecewise", 1, ["gt", "time", 3], 0]],
         "stoichiometry": [["PP", -1], ["S", 1]]}],
    "rate_rules": [], "events": [], "observables": [], "breakpoints": [3],
}
COARSE = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0])
FINE = np.arange(161) * 0.05


@pytest.fixture(scope="module")
def m():
    return Model.from_json(json.dumps(MODEL))


def _shared(fine):
    return [int(np.flatnonzero(FINE == t)[0]) for t in COARSE]


@pytest.mark.parametrize("method", ["kencarp5", "sdirk4"])
def test_shared_times_same_bits(m, method):
    kw = dict(rtol=1e-8, atol=1e-10, method=method)
    a = m.simulate(COARSE, outputs="step", **kw)
    b = m.simulate(FINE, outputs="step", **kw)
    np.testing.assert_array_equal(a, b[_shared(FINE)])
    a = m.simulate(COARSE, **kw)  # the default, stops: the grids differ
    b = m.simulate(FINE, **kw)
    assert not np.array_equal(a, b[_shared(FINE)])


def test_batch_takes_the_option(m):
    sets = [{"k1": 40.0}, {"k1": 10.0}, {"k1": 80.0}]
    a, ea = m.simulate_batch(COARSE, sets, outputs="step", rtol=1e-8, atol=1e-10, method="kencarp5")
    b, eb = m.simulate_batch(FINE, sets, outputs="step", rtol=1e-8, atol=1e-10, method="kencarp5")
    assert not any(ea) and not any(eb)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b)[:, _shared(FINE)])


def test_unknown_value_is_refused(m):
    with pytest.raises(ValueError, match="outputs"):
        m.simulate(COARSE, outputs="dense")
