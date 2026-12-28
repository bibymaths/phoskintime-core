"""``Model.scan`` and ``run_scenarios`` (docs/PHOSKINTIME_REPLACEMENT.md B3). Invented models only. Every sample
and job is compared bit for bit with ``Model.simulate`` of it alone; reductions, pooled values and quantiles with
NumPy; cancel and progress.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import phoskintime_core
from conftest import hexes
from phoskintime_core import Cancelled, Model, _core, merge_changes, run_scenarios

TIMES = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
NAMES = ["k", "a", "c"]
SELECT = ["A", "B", "r2", "tot"]


def model_document() -> dict:
    """A' = -k A, B' = k A - m B + c B², A(0) = a, B(0) = 0.2; tot = A + B; c > 0 can blow up."""
    return {
        "format": "phoskintime-core-model/1", "id": "b3py", "source": {"invented": "python/tests"},
        "constants": [{"id": "k", "value": 0.5}, {"id": "m", "value": 0.3}, {"id": "a", "value": 1.0},
                      {"id": "c", "value": 0.0}],
        "discrete": [], "states": [{"id": "A", "initial": None}, {"id": "B", "initial": 0.2}],
        "assignments": [{"target": "tot", "math": ["+", "A", "B"]}],
        "initial_assignments": [{"target": "A", "math": "a"}],
        "reactions": [
            {"id": "r1", "rate": ["*", "k", "A"], "stoichiometry": [["A", -1], ["B", 1]]},
            {"id": "r2", "rate": ["*", "m", "B"], "stoichiometry": [["B", -1]]},
            {"id": "r3", "rate": ["*", "c", ["*", "B", "B"]], "stoichiometry": [["B", 1]]},
        ],
        "rate_rules": [], "events": [], "observables": [], "breakpoints": [],
    }


@pytest.fixture(scope="module")
def model() -> Model:
    return Model.from_json(json.dumps(model_document()))


def samples(n: int = 13) -> np.ndarray:
    """(k, a, c) rows; row 6 blows up."""
    return np.array([[0.2 + 0.09 * i, 0.5 + 0.13 * ((i * 5) % 7), 2.0 if i == 6 else 0.0] for i in range(n)])


COMMON = [(1.5, {"k": 1.2})]


def own(n: int = 13) -> list:
    out = []
    for i in range(n):
        out.append([None, [(1.5, {"m": 0.1 * (i + 1)})],
                    [(1.0, {"k": 2.0 + 0.1 * i}), (4.0, {"m": 0.05 * i})],
                    [(2.5, {"k": 0.3 + 0.01 * i, "m": 0.9})]][i % 4])
    return out


def alone(model, row, changes, base=None, **kw):
    """The sample alone: its values, or the error text of its failure."""
    constants = {**(base or {}), **dict(zip(NAMES, row))}
    try:
        return model.simulate(TIMES, constants=constants, changes=changes, selections=SELECT, **kw), None
    except _core.SolveFailedError as e:
        return None, str(e)


def test_exports():
    assert phoskintime_core.run_scenarios is run_scenarios
    assert phoskintime_core.merge_changes is merge_changes
    assert merge_changes([(1.0, {"a": 1.0, "b": 2.0})], [(1.0, {"a": 3.0}), (0.5, {"c": 1.0})]) == \
        [(0.5, {"c": 1.0}), (1.0, {"a": 3.0, "b": 2.0})]


@pytest.mark.parametrize("lanes", [1, 2, 4, 8])
@pytest.mark.parametrize("method", ["kencarp5", "sdirk4", "tsit5", "bdf"])
def test_every_sample_is_simulate_alone(model, lanes, method):
    smp, sc = samples(), own()
    base = {"m": 0.35}
    want = [alone(model, smp[s], merge_changes(COMMON, sc[s]), base, method=method) for s in range(len(smp))]
    assert want[6][0] is None and want[6][1]
    assert all(w[0] is not None for s, w in enumerate(want) if s != 6)
    for threads in (1, 3):
        r = model.scan(smp, NAMES, TIMES, constants=base, changes=COMMON, sample_changes=sc, selections=SELECT,
                       lanes=lanes, threads=threads, method=method, reductions=["mean", "integral"],
                       step_control="per_lane")
        assert r["values"].shape == (len(smp), len(TIMES), len(SELECT))
        assert r["selections"] == SELECT and r["keep"] == SELECT
        assert hexes(r["times"]) == hexes(TIMES)
        for s, (v, err) in enumerate(want):
            if err is None:
                assert r["failed"][s] is None, (s, r["failed"][s])
                assert hexes(r["values"][s]) == hexes(v), (lanes, threads, s)
            else:
                assert r["failed"][s] == err
                assert np.isnan(r["values"][s]).all() and np.isnan(r["reduced"]["mean"][s]).all()


def test_shared_control_and_no_sample_changes(model):
    smp = samples()[[0, 1, 2, 3, 4, 5, 7, 8]]
    a = model.scan(smp, NAMES, TIMES, changes=COMMON, selections=SELECT, step_control="shared", lanes=4)
    b = model.scan(smp, NAMES, TIMES, changes=COMMON, selections=SELECT, step_control="shared", lanes=4,
                   sample_changes=[None] * len(smp))
    assert hexes(a["values"]) == hexes(b["values"])
    for s in range(len(smp)):
        v, _ = alone(model, smp[s], COMMON)
        scale = np.abs(v).max(axis=0)
        assert (np.abs(a["values"][s] - v).max(axis=0) <= 1e-6 * scale + 1e-10).all()


def test_reductions_pooled_quantiles_against_numpy(model):
    smp = samples()
    r = model.scan(smp, NAMES, TIMES, changes=COMMON, sample_changes=own(), selections=SELECT,
                   reductions=["mean", "max", "min", "last", "integral"],
                   pooled=["total", "abs_total", "mean", "abs_mean", "variance", "l2", "max_abs"],
                   quantiles=[0.025, 0.5, 0.975])
    v = r["values"]
    ok = [s for s in range(len(smp)) if r["failed"][s] is None]
    t = np.asarray(TIMES)
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)  # noqa: E731
    close(r["reduced"]["mean"][ok], v[ok].mean(axis=1))
    assert hexes(r["reduced"]["max"][ok]) == hexes(v[ok].max(axis=1))
    assert hexes(r["reduced"]["min"][ok]) == hexes(v[ok].min(axis=1))
    assert hexes(r["reduced"]["last"][ok]) == hexes(v[ok][:, -1])
    close(r["reduced"]["integral"][ok], np.trapezoid(v[ok], t, axis=1))
    flat = v[ok].reshape(len(ok), -1)
    close(r["pooled"]["total"][ok], flat.sum(axis=1))
    close(r["pooled"]["abs_total"][ok], np.abs(flat).sum(axis=1))
    close(r["pooled"]["mean"][ok], flat.mean(axis=1))
    close(r["pooled"]["abs_mean"][ok], np.abs(flat).mean(axis=1))
    close(r["pooled"]["variance"][ok], flat.var(axis=1))
    close(r["pooled"]["l2"][ok], np.sqrt((flat ** 2).sum(axis=1)))
    close(r["pooled"]["max_abs"][ok], np.abs(flat).max(axis=1))
    assert math.isnan(r["pooled"]["total"][6])
    close(r["quantiles"], np.quantile(v[ok], [0.025, 0.5, 0.975], axis=0))


def test_keep_and_no_trajectories_are_the_same_bits(model):
    smp = samples()
    kw = dict(changes=COMMON, sample_changes=own(), selections=SELECT, reductions=["mean", "last"], pooled=["l2"],
              quantiles=[0.1, 0.9])
    full = model.scan(smp, NAMES, TIMES, **kw)
    kept = model.scan(smp, NAMES, TIMES, keep=["tot", "A"], **kw)
    bare = model.scan(smp, NAMES, TIMES, keep=["tot", "A"], keep_trajectories=False, **kw)
    assert bare["values"] is None and kept["keep"] == ["tot", "A"]
    assert hexes(kept["values"]) == hexes(full["values"][:, :, [3, 0]])
    assert hexes(bare["quantiles"]) == hexes(kept["quantiles"]) == hexes(full["quantiles"][:, :, [3, 0]])
    for name in ("mean", "last"):
        assert hexes(bare["reduced"][name]) == hexes(full["reduced"][name])
    assert hexes(bare["pooled"]["l2"]) == hexes(full["pooled"]["l2"])
    assert bare["failed"] == full["failed"]
    nothing = model.scan(smp, NAMES, TIMES, keep_trajectories=False, reductions=["max"])
    assert nothing["values"] is None and nothing["quantiles"] is None


@pytest.mark.parametrize("threads", [1, 4])
def test_cancel_and_progress(model, threads):
    smp = samples(40)
    kw = dict(changes=COMMON, sample_changes=own(40), selections=SELECT, lanes=2, threads=threads)
    plain = model.scan(smp, NAMES, TIMES, **kw)
    seen = []
    r = model.scan(smp, NAMES, TIMES, progress=lambda d, t: seen.append((d, t)), cancel=lambda: False, **kw)
    assert hexes(r["values"]) == hexes(plain["values"]) and r["failed"] == plain["failed"]
    assert all(b[0] > a[0] for a, b in zip(seen, seen[1:])) and seen[-1] == (40, 40)
    nb = len(seen)
    for at in (0, 1, nb // 2, nb - 1):
        asked = []

        def cancel():
            asked.append(1)
            return len(asked) > at

        with pytest.raises(Cancelled):
            model.scan(smp, NAMES, TIMES, cancel=cancel, **kw)
    with pytest.raises(KeyError):
        model.scan(smp, NAMES, TIMES, progress=lambda d, t: {}["x"], **kw)
    with pytest.raises(ZeroDivisionError):
        model.scan(smp, NAMES, TIMES, cancel=lambda: 1 / 0, **kw)
    with pytest.raises(TypeError):
        model.scan(smp, NAMES, TIMES, cancel=3, **kw)


def test_scan_refusals(model):
    smp = samples(3)
    bad = [
        dict(names=["k", "zz", "c"]),
        dict(samples=np.ones((3, 2))),
        dict(samples=np.array([[1.0, math.nan, 0.0]])),
        dict(sample_changes=[None, None]),
        dict(sample_changes=[None, [(0.0, {"k": 1.0})], None]),
        dict(sample_changes=[None, [(2.0, {"k": 1.0}), (1.0, {"k": 1.0})], None]),
        dict(sample_changes=[None, [(1.0, {"nope": 1.0})], None]),
        dict(keep=["A", "nope"]),
        dict(reductions=["median"]),
        dict(pooled=["sum"]),
        dict(quantiles=[1.5]),
        dict(lanes=3),
        dict(step_control="global"),
    ]
    for kw in bad:
        args = dict(samples=smp, names=NAMES)
        args.update(kw)
        with pytest.raises((_core.CoreError, ValueError, TypeError)):
            model.scan(args.pop("samples"), args.pop("names"), TIMES, selections=SELECT, **args)
    empty = model.scan(np.zeros((0, 3)), NAMES, TIMES, reductions=["mean"], quantiles=[0.5])
    assert empty["values"].shape == (0, len(TIMES), 2) and empty["failed"] == []
    assert np.isnan(empty["quantiles"]).all()


def test_run_scenarios_is_simulate_alone(model):
    other = Model.from_json(json.dumps({**model_document(), "id": "other",
                                        "states": [{"id": "A", "initial": None}, {"id": "B", "initial": 1.5}]}))
    jobs, want = [], []
    for i in range(17):
        m = model if i % 3 else other
        times = TIMES if i % 2 else [0.0, 0.3, 2.0, 9.0]
        job = {"model": m, "times": times, "constants": {"k": 0.3 + 0.05 * i, "c": 2.0 if i == 7 else 0.0},
               "changes": [(1.1, {"m": 0.1 * i})] if i % 4 else [],
               "selections": None if i % 5 == 0 else ["B", "tot"]}
        if i == 9:
            job["y0"] = [0.4, 0.6]
        if i == 11:
            job["t0"] = -1.0
        jobs.append(job)
        kw = {k: v for k, v in job.items() if k not in ("model", "times") and v is not None}
        try:
            want.append((m.simulate(times, **kw), None))
        except _core.SolveFailedError as e:
            want.append((None, str(e)))
    assert want[7][1] is not None
    for threads in (1, 2, 4, 8):
        out = run_scenarios(jobs, threads=threads)
        assert len(out) == len(jobs)
        for (v, err), r, job in zip(want, out, jobs):
            assert r["error"] == err
            assert r["selections"] == (job["selections"] or ["A", "B"])
            if err is None:
                assert hexes(r["values"]) == hexes(v)
            else:
                assert np.isnan(r["values"]).all() and r["values"].shape == (len(job["times"]), len(r["selections"]))
    seen = []
    run_scenarios(jobs, threads=4, progress=lambda d, t: seen.append((d, t)))
    assert [d for d, _ in seen] == list(range(1, 18)) and all(t == 17 for _, t in seen)
    for at in (0, 1, 9, 16):
        asked = []
        with pytest.raises(Cancelled):
            run_scenarios(jobs, threads=4, cancel=lambda: asked.append(1) or len(asked) > at)
    assert run_scenarios([]) == []
    with pytest.raises(_core.CoreError, match=r"jobs\[1\]"):
        run_scenarios([jobs[0], {"model": model, "times": TIMES, "constants": {"nope": 1.0}}])
    with pytest.raises(TypeError):
        run_scenarios([{"model": model, "times": TIMES, "colour": 1}])
    with pytest.raises(TypeError):
        run_scenarios([{"times": TIMES}])
