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
    # per-lane batches: every case of the job is that case alone, which ``Model.simulate`` runs
    job.write_text(json.dumps({"model": str(tmp_path / "m.json"), "lanes": lanes, "step_control": "per_lane",
                               "cases": cases}))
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
    """The fixtures' expected files are the Python exporter's own output (libsbml). model_a holds ``Infinity``, which
    core models take on both routes (16d7e18)."""
    text = (FIXTURES / f"{name}.xml").read_text(encoding="utf-8")
    want = (FIXTURES / f"{name}.expected.json").read_text(encoding="utf-8")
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
        # a valid Level 2 Version 4 document with a feature the core refuses by name (a fast reaction)
        Model.from_sbml(
            '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model>'
            '<listOfCompartments><compartment id="c" size="1"/></listOfCompartments>'
            '<listOfSpecies><species id="s" compartment="c" initialAmount="1"/></listOfSpecies>'
            '<listOfReactions><reaction id="r" fast="true"><listOfReactants><speciesReference species="s"/>'
            '</listOfReactants><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>s</ci></math>'
            '</kineticLaw></reaction></listOfReactions></model></sbml>'
        )


def test_algebraic_rules_run_with_radau5_and_bdf():
    """An algebraic rule (0 = a - 2 t) is read and solved; other methods refuse it by name."""
    m = Model.from_sbml(
        '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model>'
        '<listOfParameters><parameter id="a" value="1" constant="false"/></listOfParameters>'
        '<listOfRules><algebraicRule><math xmlns="http://www.w3.org/1998/Math/MathML">'
        '<apply><minus/><ci>a</ci><apply><times/><cn>2</cn><csymbol encoding="text" '
        'definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol></apply></apply></math>'
        '</algebraicRule></listOfRules></model></sbml>'
    )
    for method in ("radau5", "bdf"):
        got = m.simulate([0.0, 1.5], selections=["a"], method=method)
        np.testing.assert_allclose(got[:, 0], [0.0, 3.0], atol=1e-9)
    with pytest.raises(_core.UnsupportedError, match="algebraic rules"):
        m.simulate([1.0], selections=["a"], method="kencarp5")


def test_defaults_are_the_cli_defaults(cli, tmp_path):
    """``Model.simulate`` and ``simulate_batch`` without solver settings give the bits of a ``pktcore run`` job
    without any (both take the core's ``SimOptions`` defaults); naming the settings the job reports gives them
    too, another method or tolerance does not."""
    name, doc, cases = next(c for c in _cases() if c[0] == "chain")
    (tmp_path / "m.json").write_text(json.dumps(doc))
    job = tmp_path / "job.json"
    # one lane: a set alone (the default step control of a batch is shared)
    job.write_text(json.dumps({"model": str(tmp_path / "m.json"), "lanes": 1, "cases": cases}))
    out = run_json(cli, "run", job)
    assert out["step_control"] == "shared"
    results = {r["name"]: r for r in out["results"]}
    m = Model.from_json(json.dumps(doc))
    named = {"method": out["method"].lower(), "rtol": out["rtol"], "atol": out["atol"]}
    for c in cases:
        kw = {"changes": c["changes"], "selections": c["selections"]}
        want = hexes(results[c["name"]]["values"])
        assert hexes(m.simulate(c["times"], constants=c["constants"], **kw)) == want, c["name"]
        assert hexes(m.simulate(c["times"], constants=c["constants"], **named, **kw)) == want, c["name"]
        assert hexes(m.simulate_batch(c["times"], [c["constants"]], **kw)[0]) == want, c["name"]
        for other in ({"method": "kencarp5"}, {"rtol": 1e-7}, {"atol": 1e-6}):  # kencarp5: not the default (SDIRK4)
            assert hexes(m.simulate(c["times"], constants=c["constants"], **other, **kw)) != want, other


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


# ---------------------------------------------------------------------------------------------------------- batches

def _sets(n: int) -> tuple[list[dict], np.ndarray]:
    """n invented constant sets of the chain model and a start state per set."""
    rng = np.random.default_rng(5)
    sets = [{"k1": float(a), "k2": float(b)} for a, b in zip(rng.uniform(0.1, 2.0, n), rng.uniform(0.1, 2.0, n))]
    return sets, rng.uniform(0.0, 3.0, (n, 2))


CHANGES = [(1.5, {"k1": 0.05}), (3.0, {"k2": 1.7})]
SELECT = ["A", "B", "total", "r1", "tot"]


def _alone(m: Model, sets, y0s=None, **kw) -> tuple[list, list]:
    """(values as hex or None, error or None) of each set run alone by ``Model.simulate``."""
    values, errors = [], []
    for k, c in enumerate(sets):
        try:
            y = m.simulate(TIMES, constants=c, y0=None if y0s is None else y0s[k], **kw)
            values.append(hexes(y))
            errors.append(None)
        except _core.SolveFailedError as e:
            values.append(None)
            errors.append(str(e))
    return values, errors


def _check(result, alone, shape):
    values, errors = result
    assert values.shape == shape and errors == alone[1]
    for k, want in enumerate(alone[0]):
        if want is None:
            assert np.isnan(values[k]).all(), k
        else:
            assert hexes(values[k]) == want, k


@pytest.mark.parametrize("with_y0", [False, True])
@pytest.mark.parametrize("method", ["sdirk4", "bdf"])
def test_batch_per_lane_is_each_set_alone(chain, with_y0, method):
    n = 11
    sets, y0s = _sets(n)
    y0s = y0s if with_y0 else None
    kw = {"changes": CHANGES, "selections": SELECT, "method": method}
    values, errors = _alone(chain, sets, y0s, **kw)
    assert errors == [None] * n
    for order in (np.arange(n), np.random.default_rng(1).permutation(n)):
        want = ([values[k] for k in order], [None] * n)
        for lanes in (1, 2, 4, 8):
            for threads in (1, 2, 8):
                r = chain.simulate_batch(TIMES, [sets[k] for k in order], y0s=None if y0s is None else y0s[order],
                                         lanes=lanes, threads=threads, step_control="per_lane", **kw)
                _check(r, want, (n, len(TIMES), len(SELECT)))


def test_batch_failing_sets(chain):
    """Sets whose solve fails (too many steps for a stiff k1): NaN and the error the set alone gives, the others
    unaffected; also a batch in which every set fails."""
    sets, y0s = _sets(10)
    for k in (1, 2, 3, 6, 9):
        sets[k]["k1"] = -10.0 * (k + 1)  # grows without bound: the step budget runs out
    kw = {"selections": SELECT, "max_steps": 200, "method": "sdirk4", "rtol": 1e-6, "atol": 1e-8}
    for start in (None, y0s):
        alone = _alone(chain, sets, start, **kw)
        failed = [e is not None for e in alone[1]]
        assert any(failed) and not all(failed)
        for lanes in (1, 2, 4, 8):
            for threads in (1, 8):
                r = chain.simulate_batch(TIMES, sets, y0s=start, lanes=lanes, threads=threads, step_control="per_lane",
                                         **kw)
                _check(r, alone, (10, len(TIMES), len(SELECT)))
    bad = [sets[k] for k in (1, 2, 3, 6, 9)]
    alone = _alone(chain, bad, **kw)
    assert all(alone[1])
    for lanes in (1, 2, 4, 8):
        _check(chain.simulate_batch(TIMES, bad, lanes=lanes, step_control="per_lane", **kw), alone,
               (5, len(TIMES), len(SELECT)))


@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
@pytest.mark.parametrize("failing", [False, True])
def test_batch_shared_is_pktcore_run(cli, tmp_path, lanes, failing):
    sets, _ = _sets(11)
    if failing:
        for k in (1, 8, 9, 10):
            sets[k]["k1"] = -400.0  # grows past the largest float: the solve fails
    doc = chain_document()
    (tmp_path / "m.json").write_text(json.dumps(doc))
    changes = [(1.5, {"k2": 1.7})]
    cases = [{"name": f"s{k:02d}", "constants": c, "changes": changes, "times": TIMES, "selections": SELECT}
             for k, c in enumerate(sets)]  # the CLI's defaults, which are Model's
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"model": str(tmp_path / "m.json"), "lanes": lanes, "step_control": "shared",
                               "cases": cases}))
    out = run_json(cli, "run", job)
    results = {r["name"]: r for r in out["results"]}
    m = Model.from_json(json.dumps(doc))
    for threads in (1, 8):
        values, errors = m.simulate_batch(TIMES, sets, changes=changes, selections=SELECT, lanes=lanes,
                                          step_control="shared", threads=threads)
        assert any(errors) == failing
        for k, case in enumerate(cases):
            r = results[case["name"]]
            assert errors[k] == r["error"], k
            if r["ok"]:
                assert hexes(values[k]) == hexes(r["values"]), k
            else:
                assert np.isnan(values[k]).all(), k


def test_batch_shared_with_y0s(chain):
    """Shared control from given states: equal sets in one batch are the set alone; different sets are close to
    theirs."""
    sets, y0s = _sets(8)
    same = chain.simulate_batch(TIMES, [sets[0]] * 4, y0s=np.tile(y0s[0], (4, 1)), step_control="shared")[0]
    for row in same:
        assert hexes(row) == hexes(chain.simulate(TIMES, constants=sets[0], y0=y0s[0]))
    values, errors = chain.simulate_batch(TIMES, sets, y0s=y0s, step_control="shared")
    assert errors == [None] * 8
    for k in range(8):
        np.testing.assert_allclose(values[k], chain.simulate(TIMES, constants=sets[k], y0=y0s[k]), rtol=1e-5,
                                   atol=1e-8)


def test_batch_arguments(chain):
    sets, _ = _sets(3)
    array = np.tile(np.array([chain.constants[i] for i in chain.constant_ids]), (3, 1))
    for row, c in zip(array, sets):
        row[0], row[1] = c["k1"], c["k2"]
    a, b = chain.simulate_batch(TIMES, array), chain.simulate_batch(TIMES, sets)
    assert hexes(a[0]) == hexes(b[0]) and a[1] == [None] * 3 and a[0].shape == (3, len(TIMES), 2)
    values, errors = chain.simulate_batch(TIMES, [])
    assert values.shape == (0, len(TIMES), 2) and errors == []
    for kw, match in (({"lanes": 3}, "lanes"), ({"y0s": np.ones((2, 2))}, "y0s"), ({"y0s": np.ones((3, 3))}, "y0s"),
                      ({"selections": ["nope"]}, "nope"), ({"changes": [(1.0, {"A": 1.0})]}, "A")):
        with pytest.raises(_core.InputError, match=match):
            chain.simulate_batch(TIMES, sets, **kw)
    with pytest.raises(_core.InputError, match="columns"):
        chain.simulate_batch(TIMES, np.ones((3, 2)))
    with pytest.raises(_core.InputError, match="nope"):
        chain.simulate_batch(TIMES, [{"nope": 1.0}])
    with pytest.raises(TypeError):
        chain.simulate_batch(TIMES, {"k1": 1.0})
    with pytest.raises(ValueError, match="per_lane.*shared"):
        chain.simulate_batch(TIMES, sets, step_control="both")


def _lane_models() -> dict[str, tuple[dict, list[dict], list]]:
    """name -> (chain-model variant, constant sets, timed changes): per-lane paths the plain chain does not take."""
    rng = np.random.default_rng(11)
    draw = lambda **lo_hi: [{k: float(rng.uniform(*v)) for k, v in lo_hi.items()} for _ in range(11)]  # noqa: E731
    base = chain_document()
    feed = [{"id": "r0", "rate": "s", "stoichiometry": [["A", 1]]}] + base["reactions"]
    with_s = base["constants"] + [{"id": "s", "value": 0.4}]
    # events at times that depend on a constant (so they differ per set), one at t0
    ev = lambda i, t, x: {"id": i, "trigger": ["geq", "time", t], "persistent": True, "initial_value": False,  # noqa: E731
                          "use_values_from_trigger_time": True, "assignments": [{"target": "B", "math": x}]}
    events = [ev("e0", 0.0, ["+", "B", "a0"]), ev("e1", "a0", ["*", "B", 2.0])]
    # A <-> B nonlinear: one block, Newton iterations that differ per set
    cycle = [{"id": "r0", "rate": "s", "stoichiometry": [["A", 1]]},
             {"id": "r1", "rate": ["*", "k1", "A", "A"], "stoichiometry": [["A", -1], ["B", 1]]},
             {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1], ["A", 1]]},
             {"id": "r3", "rate": ["*", 0.1, "B"], "stoichiometry": [["B", -1]]}]
    k = {"k1": (0.1, 5.0), "k2": (0.1, 5.0)}
    ss = {"t_hold": 0.0, "tol": 1e-10}
    # sets 2, 5 and 10 of the steady-state start have none (A grows without bound): their errors are their own
    steady = draw(**k, s=(0.1, 1.0))
    for i in (2, 5, 10):
        steady[i]["k1"] = -0.5
    return {
        "events": (chain_document(events=events), draw(**k, a0=(0.3, 5.0)), CHANGES),
        "steady": (chain_document(constants=with_s, reactions=feed, steady_state=ss), steady, [(1.0, {"s": 2.0})]),
        "cycle": (chain_document(constants=with_s, reactions=cycle),
                  draw(k1=(0.1, 500.0), k2=(0.1, 500.0), s=(0.1, 3.0), a0=(0.1, 10.0)), [(1.5, {"s": 0.0})]),
    }


def _methods(m: Model) -> list[str]:
    with pytest.raises(_core.InputError) as e:
        m.simulate([1.0], method="?")
    return str(e.value).split("(one of ")[1].rstrip(")").split(", ")


@pytest.mark.parametrize("name", ["events", "steady", "cycle"])
def test_batch_lane_widths_every_method(name):
    """``per_lane``: whatever the lane width, a set's values and error are those of ``simulate`` of it alone, bit
    for bit, for every integration method."""
    doc, sets, changes = _lane_models()[name]
    m = Model.from_json(json.dumps(doc))
    # euler has no error estimate and ``Model`` takes no constant step
    methods = [x for x in _methods(m) if x != "euler"]
    assert {"sdirk4", "kencarp5", "radau", "bdf", "lsoda"} <= set(methods)
    n = len(sets)
    for method in methods:
        # max_steps: an explicit method on a stiff set fails soon (its error is compared too)
        kw = {"changes": changes, "selections": SELECT, "method": method, "max_steps": 20_000, "rtol": 1e-6,
              "atol": 1e-8}
        alone = _alone(m, sets, **kw)
        assert any(e is None for e in alone[1]), method
        if name == "steady":
            # an explicit method may run out of steps on further sets
            assert all(alone[1][k] and "steady state" in alone[1][k] for k in (2, 5, 10)), (method, alone[1])
        for lanes in (1, 2, 4, 8):
            values, errors = m.simulate_batch(TIMES, sets, lanes=lanes, step_control="per_lane", **kw)
            assert errors == alone[1], (method, lanes)
            for k, want in enumerate(alone[0]):
                got = np.isnan(values[k]).all() if want is None else hexes(values[k]) == want
                assert got, (method, lanes, k)
