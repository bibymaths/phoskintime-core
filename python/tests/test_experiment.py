"""The simulation dictionaries of sbmlsim 0.84 read and written by the core (phoskintime_core.experiment).

The fixture is sbmlsim 0.84's own ``Simulation.to_dict`` output of invented simulations (every field: changes,
preinit_changes, presimulation, time_shift, seed, quantities with units, uncertain values); see
``crates/pkt-sbml/tests/fixtures/sbmlsim_0_84_simulations.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from phoskintime_core import experiment

FIXTURE = Path(__file__).resolve().parents[2] / "crates" / "pkt-sbml" / "tests" / "fixtures" / "sbmlsim_0_84_simulations.json"


@pytest.fixture(scope="module")
def sbmlsim_dicts() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_sbmlsim_dictionaries_round_trip_equal(sbmlsim_dicts):
    assert set(sbmlsim_dicts) == {"all_fields", "minimal", "seed_max", "steps_no_seed"}
    for name, d in sbmlsim_dicts.items():
        assert experiment.roundtrip(d) == d, name


def test_all_fields_are_kept_as_sbmlsim_wrote_them(sbmlsim_dicts):
    d = experiment.roundtrip(sbmlsim_dicts["all_fields"])
    assert d["changes"][1]["values"]["k2"]["uncertain"]["nominal"] == 1.5
    assert d["end"] == {"value": 10.0, "unit": "hour"}
    assert d["preinit_changes"]["kf"] == "2*k1"
    assert d["presimulation"]["max_time"] == 1000.0 and d["seed"] == 42 and d["time_shift"] == 2.5


def test_json_text_round_trip(sbmlsim_dicts):
    d = sbmlsim_dicts["all_fields"]
    assert experiment.from_json(experiment.to_json(d)) == d
    assert experiment.from_json(json.dumps(d)) == d


def test_seed_absent_and_full_range(sbmlsim_dicts):
    assert "seed" not in experiment.roundtrip(sbmlsim_dicts["minimal"])
    assert experiment.roundtrip(sbmlsim_dicts["seed_max"])["seed"] == 2**64 - 1


@pytest.mark.parametrize("bad", [
    {"type": "Simulation", "start": 0.0},                       # no end
    {"type": "Simulation", "end": 1.0, "seed": -1},             # seed below the range
    {"type": "Simulation", "end": 1.0, "seed": 2**64},          # seed above the range
    {"type": "Other", "end": 1.0},                              # not a simulation
    {"type": "Simulation", "end": 1.0, "changes": [{"times": [0.0]}]},  # a change without values
])
def test_refuses_what_from_dict_refuses_in_shape(bad):
    with pytest.raises(ValueError):
        experiment.roundtrip(bad)


def test_sbmlsim_reads_the_core_output(sbmlsim_dicts):
    """sbmlsim's own ``from_dict`` accepts what the core writes, when sbmlsim 0.84 is importable."""
    pytest.importorskip("sbmlsim")
    from sbmlsim.simulation import Simulation

    for name, d in sbmlsim_dicts.items():
        assert Simulation.from_dict(experiment.roundtrip(d)).to_dict() == d, name
