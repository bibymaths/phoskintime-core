"""``optimizer="de"`` through the compiled module (invented decay problem): the same runs for 1, 8 and 16 threads, and
the DE arguments checked."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phoskintime_core import _core

PROBLEM = {
    "format": "phoskintime-core-problem/1", "source": {}, "t0": 0.0,
    "model": {"format": "phoskintime-core-model/1", "id": "decay", "source": {"sbml_sha256": "0"},
              "constants": [{"id": "k", "value": 1.0}], "discrete": [], "states": [{"id": "A", "initial": 2.0}],
              "assignments": [], "initial_assignments": [],
              "reactions": [{"id": "r", "rate": ["*", "k", "A"], "stoichiometry": [["A", -1]]}], "rate_rules": [],
              "events": [], "breakpoints": [],
              "observables": [{"id": "o", "math": "A", "transformation": "lin", "noise": 0.05,
                               "distribution": "normal"}]},
    "measurements": [{"observable": "o", "time": t, "value": 2 * math.exp(-0.8 * t) + 0.01 * math.sin(7 * t)}
                     for t in (0.5, 1.0, 2.0, 3.0, 5.0)],
    "parameters": [{"id": "k", "scale": "log10", "lower": 0.01, "upper": 10.0, "nominal": 0.5, "estimate": True,
                    "prior": None, "init_prior": None}],
}


def test_de():
    p = _core.Problem.from_json(json.dumps(PROBLEM))
    starts = np.zeros((10, 1))
    fits = [p.fit(starts, optimizer="de", de_seed=1, threads=t) for t in (1, 8, 16)]
    key = [[(s["x"].tobytes(), s["cost"], s["residual_evals"], s["status"]) for s in f["starts"]] for f in fits]
    assert key[0] == key[1] == key[2]
    # a generation across threads: one fit with its own, and a multistart's spare ones
    for t in (4, 8, 16):
        for out in (p.fit_start([0.0], optimizer="de", de_seed=1, de_threads=t),
                    p.fit(starts[:1], optimizer="de", de_seed=1, threads=t)["starts"][0]):
            assert (out["x"].tobytes(), out["cost"], out["residual_evals"], out["status"]) == key[0][0]
    ptrf = p.fit_start([0.0])
    assert all(s["converged"] and s["cost"] <= ptrf["cost"] * (1 + 1e-6) for s in fits[0]["starts"])
    assert fits[0]["options"]["optimizer"] == "de" and fits[0]["options"]["de_popsize"] == 5
    # run k alone is start k of the multistart
    one = p.fit_start([0.0], optimizer="de", de_seed=1, de_run=3)
    assert (one["x"].tobytes(), one["residual_evals"]) == (fits[0]["starts"][3]["x"].tobytes(),
                                                           fits[0]["starts"][3]["residual_evals"])
    with pytest.raises(_core.InputError, match="optimizer de"):
        p.fit_start([0.0], de_seed=1)
    with pytest.raises(_core.InputError, match="de_cr"):
        p.fit_start([0.0], optimizer="de", de_cr=1.5)
