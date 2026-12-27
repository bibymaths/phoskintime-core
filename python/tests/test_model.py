"""``phoskintime_core.Model``: the compiled model without a problem (docs/PHOSKINTIME_REPLACEMENT.md B1). All models
are invented here or are the invented fixtures of crates/pkt-sbml. Bits are compared with the CLI's ``pktcore run``
(the Rust ``Compiled`` path), values with closed forms.
"""
from __future__ import annotations

import json
import math
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import phoskintime_core
from conftest import ROOT, blowup_document, conditions_document, decay_document, hexes, run_json
from phoskintime_core import Model, _core

FIXTURES = ROOT / "crates" / "pkt-sbml" / "tests" / "fixtures"
TIMES = [0.0, 0.25, 1.0, 2.5, 4.0, 9.0]

K1, K2, A0 = 0.7, 0.2, 2.0


def chain_document(**extra) -> dict:
    """A -> B -> (linear): A(0) = a0, B(0) = 0.1; ``tot`` = A(0) + B(0) set by an initial assignment from the
    states, ``total`` = A + B by an assignment rule."""
    d = {
        "format": "phoskintime-core-model/1", "id": "chain", "source": {"invented": "python/tests"},
        "constants": [{"id": "k1", "value": K1}, {"id": "k2", "value": K2}, {"id": "a0", "value": A0},
                      {"id": "tot", "value": None}],
        "discrete": [],
        "states": [{"id": "A", "initial": None}, {"id": "B", "initial": 0.1}],
        "assignments": [{"target": "total", "math": ["+", "A", "B"]}],
        "initial_assignments": [{"target": "A", "math": "a0"}, {"target": "tot", "math": ["+", "A", "B"]}],
        "reactions": [
            {"id": "r1", "rate": ["*", "k1", "A"], "stoichiometry": [["A", -1], ["B", 1]]},
            {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1]]},
        ],
        "rate_rules": [], "events": [], "observables": [], "breakpoints": [],
    }
    d.update(extra)
    return d


def exact(t: float, a: float, b: float, k1: float = K1, k2: float = K2) -> tuple[float, float]:
    ea, eb = math.exp(-k1 * t), math.exp(-k2 * t)
    return a * ea, b * eb + a * k1 / (k2 - k1) * (ea - eb)


@pytest.fixture(scope="module")
def chain() -> Model:
    return Model.from_json(json.dumps(chain_document()))


def test_ids_and_constants(chain):
    assert phoskintime_core.Model is _core.Model
    assert chain.state_ids == ["A", "B"]
    assert chain.constant_ids == ["k1", "k2", "a0", "tot"]
    assert chain.reaction_ids == ["r1", "r2"]
    c = chain.constants
    assert list(c) == chain.constant_ids and c["k1"] == K1 and math.isnan(c["tot"])
    c["k1"] = 99.0  # a copy
    assert chain.constants["k1"] == K1
    with pytest.raises(AttributeError):
        chain.state_ids = []


def test_simulate_closed_form_selections_and_constants(chain):
    y = chain.simulate(TIMES, rtol=1e-10, atol=1e-12)
    assert y.shape == (len(TIMES), 2) and y.dtype == np.float64
    want = np.array([exact(t, A0, 0.1) for t in TIMES])
    np.testing.assert_allclose(y, want, rtol=1e-7, atol=1e-9)
    s = chain.simulate(TIMES, selections=["total", "r2", "k1", "tot", "time"], constants={"k1": 1.3, "a0": 1.0},
                       rtol=1e-10, atol=1e-12)
    w = np.array([exact(t, 1.0, 0.1, 1.3) for t in TIMES])
    np.testing.assert_allclose(s[:, 0], w.sum(axis=1), rtol=1e-7)
    np.testing.assert_allclose(s[:, 1], K2 * w[:, 1], rtol=1e-7)
    assert (s[:, 2] == 1.3).all() and (s[:, 3] == 1.1).all() and s[:, 4].tolist() == TIMES
    # the call's constants do not stay in the model
    assert hexes(chain.simulate(TIMES, rtol=1e-10, atol=1e-12)) == hexes(y)
    assert chain.simulate([], selections=["A"]).shape == (0, 1)
    assert chain.simulate([1.0], selections=[]).shape == (1, 0)


def test_timed_changes_and_t0(chain):
    y = chain.simulate([1.0, 2.0, 3.0], changes=[(2.0, {"k1": 0.0})], t0=1.0, rtol=1e-10, atol=1e-12)
    at2 = exact(1.0, A0, 0.1)
    np.testing.assert_allclose(y[0], [A0, 0.1])
    np.testing.assert_allclose(y[1], at2, rtol=1e-7)
    np.testing.assert_allclose(y[2], [at2[0], at2[1] * math.exp(-K2)], rtol=1e-7)


def test_y0(chain):
    default = chain.simulate(TIMES)
    assert hexes(chain.simulate(TIMES, y0=[A0, 0.1])) == hexes(default)
    y0 = np.array([0.5, 1.5])
    y = chain.simulate(TIMES, y0=y0, selections=["A", "B", "tot", "a0", "total", "r1"], rtol=1e-10, atol=1e-12)
    w = np.array([exact(t, *y0) for t in TIMES])
    np.testing.assert_allclose(y[:, :2], w, rtol=1e-7, atol=1e-9)
    # the initial assignments of constants read y0; the state's own (A = a0) is replaced by it
    assert (y[:, 2] == 2.0).all() and (y[:, 3] == A0).all()
    np.testing.assert_allclose(y[:, 4], w.sum(axis=1), rtol=1e-7)
    np.testing.assert_allclose(y[:, 5], K1 * w[:, 0], rtol=1e-7, atol=1e-9)
    z = chain.simulate([3.0, 4.0], y0=y0, t0=3.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(z, [y0, exact(1.0, *y0)], rtol=1e-7)
    with pytest.raises(_core.InputError, match="y0"):
        chain.simulate(TIMES, y0=[1.0])
    with pytest.raises(_core.InputError, match="y0"):
        chain.simulate(TIMES, y0=[1.0, math.nan])


def test_y0_skips_the_steady_state_start():
    m = Model.from_json(json.dumps(chain_document(
        constants=[{"id": "k1", "value": K1}, {"id": "k2", "value": K2}, {"id": "a0", "value": A0},
                   {"id": "tot", "value": None}, {"id": "s", "value": 0.4}],
        reactions=[{"id": "r0", "rate": "s", "stoichiometry": [["A", 1]]},
                   {"id": "r1", "rate": ["*", "k1", "A"], "stoichiometry": [["A", -1], ["B", 1]]},
                   {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1]]}],
        steady_state={"t_hold": 0.0, "tol": 1e-10})))
    np.testing.assert_allclose(m.simulate([0.0])[0], [0.4 / K1, 0.4 / K2], rtol=1e-7)
    assert m.simulate([0.0], y0=[5.0, 6.0]).tolist() == [[5.0, 6.0]]
    assert m.initial_state(0.0).tolist() == [A0, 0.1]


def test_events_at_t0_apply_to_y0():
    ev = {"id": "e", "trigger": ["geq", "time", 0.0], "persistent": True, "initial_value": False,
          "use_values_from_trigger_time": True, "assignments": [{"target": "B", "math": ["+", "B", 1.0]}]}
    m = Model.from_json(json.dumps(chain_document(events=[ev])))
    assert m.simulate([0.0], y0=[1.0, 2.0]).tolist() == [[1.0, 3.0]]


def test_point_evaluations(chain):
    y = [0.5, 1.5]
    np.testing.assert_array_equal(chain.rhs(1.0, y), [-K1 * 0.5, K1 * 0.5 - K2 * 1.5])
    np.testing.assert_array_equal(chain.rhs(1.0, y, constants={"k1": 2.0}), [-1.0, 1.0 - K2 * 1.5])
    v = chain.values(3.0, y, ["total", "r1", "r2", "A", "k2", "time", "__d_B"])
    np.testing.assert_array_equal(v, [2.0, K1 * 0.5, K2 * 1.5, 0.5, K2, 3.0, K1 * 0.5 - K2 * 1.5])
    np.testing.assert_array_equal(chain.state_jacobian(1.0, y), [[-K1, 0.0], [K1, -K2]])
    np.testing.assert_array_equal(chain.state_jacobian(1.0, y, constants={"k1": 2.0}), [[-2.0, 0.0], [2.0, -K2]])
    np.testing.assert_array_equal(chain.initial_state(0.0), [A0, 0.1])
    np.testing.assert_array_equal(chain.initial_state(0.0, constants={"a0": 7.0}), [7.0, 0.1])


def test_state_order():
    doc = chain_document(state_order=["B", "A"])
    m = Model.from_json(json.dumps(doc))
    plain = Model.from_json(json.dumps(chain_document()))
    assert m.state_ids == ["B", "A"]
    assert hexes(m.simulate(TIMES)) == hexes(plain.simulate(TIMES, selections=["B", "A"]))
    assert hexes(m.simulate(TIMES, y0=[1.5, 0.5])) == hexes(plain.simulate(TIMES, y0=[0.5, 1.5], selections=["B", "A"]))
    np.testing.assert_array_equal(m.initial_state(0.0), [0.1, A0])
    np.testing.assert_array_equal(m.rhs(0.0, [1.5, 0.5]), plain.rhs(0.0, [0.5, 1.5])[::-1])
    np.testing.assert_array_equal(m.values(0.0, [1.5, 0.5], ["A", "B"]), [0.5, 1.5])
    np.testing.assert_array_equal(m.state_jacobian(0.0, [1.5, 0.5]), [[-K2, K1], [0.0, -K1]])
    for bad in (["A"], ["A", "A"], ["A", "B", "B"]):
        with pytest.raises(_core.InvalidError, match="state_order"):
            Model.from_json(json.dumps(chain_document(state_order=bad)))


def test_errors(chain):
    with pytest.raises(_core.InvalidError):
        Model.from_json("{}")
    for kw, match in (
        ({"constants": {"nope": 1.0}}, "nope"),
        ({"constants": {"k1": math.inf}}, "k1"),
        ({"changes": [(1.0, {"A": 1.0})]}, "A"),
        ({"changes": [(math.nan, {"k1": 1.0})]}, "change"),
        ({"changes": [(0.0, {"k1": 1.0})]}, "after t0"),
        ({"selections": ["nope"]}, "nope"),
        ({"selections": ["__tan0"]}, "__tan0"),
        ({"selections": ["__d_A"]}, "rhs"),
        ({"changes": [(1.0,)]}, "pair"),
        ({"method": "nope"}, "nope"),
        ({"t0": math.nan}, "t0"),
    ):
        with pytest.raises((_core.InputError, TypeError), match=match):
            chain.simulate(TIMES, **kw)
    with pytest.raises(_core.InputError, match="times"):
        chain.simulate([0.0, math.nan])
    with pytest.raises(TypeError):
        chain.simulate(TIMES, y0=np.array([1j, 2j]))
    with pytest.raises(_core.SolveFailedError):
        chain.simulate(TIMES, max_steps=1)
    for call in (chain.rhs, chain.state_jacobian):
        with pytest.raises(_core.InputError):
            call(0.0, [1.0])
        with pytest.raises(_core.InputError):
            call(math.inf, [1.0, 2.0])
    with pytest.raises(_core.InputError, match="nope"):
        chain.values(0.0, [1.0, 2.0], ["nope"])


def test_pickle_threads_and_methods(chain):
    again = pickle.loads(pickle.dumps(chain))
    assert again.json == chain.json and hexes(again.simulate(TIMES)) == hexes(chain.simulate(TIMES))
    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(lambda k: hexes(chain.simulate(TIMES, constants={"k1": k})), [0.3, 0.4, 0.5, 0.6] * 4))
    assert rows[:4] == rows[4:8] == rows[12:]
    for method in ("sdirk4", "kencarp5", "bdf", "lsoda", "radau5"):
        np.testing.assert_allclose(chain.simulate([1.0], method=method, rtol=1e-8, atol=1e-10)[0],
                                   exact(1.0, A0, 0.1), rtol=1e-4)


def _cases() -> list[tuple[str, dict, list[dict]]]:
    """(name, model document, cases of a ``pktcore run`` job) of every invented model here."""
    times = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    ks = [{"k1": 0.3 + 0.1 * i, "k2": 0.9 - 0.1 * i} for i in range(6)]
    out = [
        ("chain", chain_document(), [{"constants": c, "changes": [[1.5, {"k1": 0.1}]]} for c in ks]),
        ("decay", decay_document()["model"], [{"constants": c, "changes": []} for c in ks]),
        ("conditions", conditions_document()["model"], [{"constants": {"u": 1.0 + i}, "changes": []} for i in range(5)]),
        ("blowup", blowup_document()["model"], [{"constants": {"k1": 0.01 * i}, "changes": []} for i in range(1, 4)]),
        ("model_b", json.loads((FIXTURES / "model_b.expected.json").read_text()),
         [{"constants": {"k": 0.5 * i}, "changes": []} for i in range(1, 4)]),
    ]
    for _, model, cases in out:
        sel = ([s["id"] for s in model["states"]] + [a["target"] for a in model["assignments"]]
               + [r["id"] for r in model["reactions"]])
        for k, case in enumerate(cases):
            case.update(name=f"c{k}", times=times, selections=sel)
    return out


@pytest.mark.parametrize("lanes", [1, 4])
@pytest.mark.parametrize(("name", "doc", "cases"), _cases(), ids=[c[0] for c in _cases()])
def test_same_bits_as_the_rust_path(cli, tmp_path, name, doc, cases, lanes):
    (tmp_path / "m.json").write_text(json.dumps(doc))
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"model": str(tmp_path / "m.json"), "lanes": lanes, "cases": cases}))
    out = run_json(cli, "run", job)
    m = Model.from_json(json.dumps(doc))
    results = {r["name"]: r for r in out["results"]}
    assert len(results) == len(cases)
    for c in cases:
        r = results[c["name"]]
        assert r["ok"], r["error"]
        y = m.simulate(c["times"], constants=c["constants"], changes=c["changes"], selections=c["selections"])
        assert hexes(y) == hexes(r["values"]), c["name"]


@pytest.mark.parametrize("name", ["model_a", "model_b"])
def test_from_sbml_is_the_exporters_model(name):
    """The fixtures' expected files are the Python exporter's own output (libsbml)."""
    text = (FIXTURES / f"{name}.xml").read_text(encoding="utf-8")
    want = (FIXTURES / f"{name}.expected.json").read_text(encoding="utf-8")
    if "Infinity" in want:  # a value the format's JSON cannot hold: both routes are refused
        with pytest.raises(_core.InvalidError):
            Model.from_sbml(text)
        with pytest.raises(_core.InvalidError):
            Model.from_json(want)
        return
    m = Model.from_sbml(text)
    assert m.json == want.rstrip("\n")
    times = [0.0, 0.5, 2.0]
    assert hexes(m.simulate(times)) == hexes(Model.from_json(want).simulate(times))


def test_from_sbml_extras():
    text = (FIXTURES / "model_b.xml").read_text(encoding="utf-8")
    m = Model.from_sbml(text, state_order=["Y", "X"], breakpoints=np.array([4.0, 1.0, 4.0]))
    doc = json.loads(m.json)
    assert doc["state_order"] == ["Y", "X"] and doc["breakpoints"] == [1.0, 4.0] and m.state_ids == ["Y", "X"]
    with pytest.raises(_core.InvalidError, match="state_order"):
        Model.from_sbml(text, state_order=["Y", "Z"])
    with pytest.raises(_core.InputError, match="breakpoints"):
        Model.from_sbml(text, breakpoints=[math.nan])
    with pytest.raises(_core.InvalidError):
        Model.from_sbml("<sbml")
    with pytest.raises(_core.UnsupportedError):
        Model.from_sbml('<sbml xmlns="http://www.sbml.org/sbml/level2" level="2" version="4"><model/></sbml>')


def test_step_control(cli, tmp_path):
    """One set: both step controls give its bits. A ``per_lane`` batch of different sets: every lane is its set
    alone; a ``shared`` batch of four equal sets is that set too (a batch of different sets is not: its lanes share
    steps, and ``Model`` runs one set)."""
    name, doc, cases = next(c for c in _cases() if c[0] == "chain")
    (tmp_path / "m.json").write_text(json.dumps(doc))
    m = Model.from_json(json.dumps(doc))
    for control, batch in (("per_lane", cases[:4]), ("shared", [dict(cases[3], name=f"e{k}") for k in range(4)])):
        job = tmp_path / f"{control}.json"
        job.write_text(json.dumps({"model": str(tmp_path / "m.json"), "lanes": 4, "step_control": control,
                                   "cases": batch}))
        out = run_json(cli, "run", job)
        assert out["step_control"] == control
        results = {r["name"]: r for r in out["results"]}
        for c in batch:
            kw = {"constants": c["constants"], "changes": c["changes"], "selections": c["selections"]}
            y = m.simulate(c["times"], step_control=control, **kw)
            assert hexes(y) == hexes(results[c["name"]]["values"]), (control, c["name"])
            assert hexes(y) == hexes(m.simulate(c["times"], **kw))
    with pytest.raises(ValueError, match="per_lane.*shared"):
        m.simulate(TIMES, step_control="both")
