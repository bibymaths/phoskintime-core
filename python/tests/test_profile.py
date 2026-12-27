"""`Problem.profile` (ACCEPTANCE.md R, B6): the binding gives the bits of the Rust `profile` (the dump example,
``--profile``) for the same settings and seed, for any thread count; progress and cancel; and, on invented problems,
each point's refit cost against an independent SciPy refit at the same held value."""
from __future__ import annotations

import json
import math
import struct

import numpy as np
import pytest

from conftest import closed_form, conditions_document, decay_document, run_json
from phoskintime_core import _core

#: the stop reasons of the binding and their Rust variants
REASONS = {"crossed": "Crossed", "bound": "Bound", "failed": "Failed", "max_points": "MaxPoints",
           "below_reference": "BelowReference", "stopped_elsewhere": "StoppedElsewhere"}
THRESHOLD = 1.92
#: settings which are not the defaults
OTHER = dict(restarts=2, jitter=[0.3, 1.0], initial_step=0.05, min_step=0.02, max_step=0.5, step_factor=1.5,
             max_cost_fraction=0.3, max_points=7, seed=7, predictor=True, agree_fraction=1e-2, jump_tolerance=0.2,
             abort_below=1e-3)


def bits(v) -> str:
    return struct.pack(">d", float(v)).hex()


def reference(p):
    r = p.fit_start(p.x_nominal, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    assert r["converged"], r["termination"]
    return r["x"], r["cost"]


def run(p, x, c0, indices, **kw):
    return p.profile(x, indices, cost_ref=c0, threshold=THRESHOLD, factor=1.0, **kw)


def canonical_point(q: dict) -> dict:
    out = dict(q)
    out["side"] = {"below": "Below", "above": "Above"}[q["side"]]
    out["x"] = [bits(v) for v in q["x"]]
    for k in ("value", "cost", "delta", "jump", "predictor_error"):
        out[k] = bits(q[k])
    return out


def canonical(r: dict) -> dict:
    """The binding's result in the dump's form (floats as their bits)."""
    opt = lambda v: None if v is None else bits(v)  # noqa: E731
    return {
        "points": [canonical_point(q) for q in r["points"]],
        "stops": [[s["index"], s["side"].capitalize(), REASONS[s["reason"]]] for s in r["stops"]],
        "beat": None if r["beat"] is None else canonical_point(r["beat"]),
        "n_refits": r["n_refits"], "unresolved": r["unresolved"], "branch_jumps": r["branch_jumps"],
        "intervals": [[i, opt(lo), opt(hi)] for i, (lo, hi) in r["intervals"].items()],
    }


def rust(dump, path, x, c0, indices, **kw) -> dict:
    spec = dict(x_ref=[float(v) for v in x], indices=indices, cost_ref=c0, threshold=THRESHOLD, factor=1.0, **kw)
    return run_json(dump, path, "--profile", json.dumps(spec))


@pytest.mark.parametrize("settings", [{}, OTHER], ids=["defaults", "other"])
@pytest.mark.parametrize("problem", ["decay", "conditions"])
def test_bits_of_the_rust_walk_for_any_thread_count(problem, settings, dump, tmp_path):
    doc = decay_document([1.3, 0.3, 0.9, 0.5, 0.5, 0.7, 0.25, 0.7, 0.1, 0.55, 0.03, 0.3]) if problem == "decay" \
        else conditions_document()
    path = tmp_path / "p.json"
    path.write_text(json.dumps(doc))
    p = _core.Problem.from_json(json.dumps(doc))
    x, c0 = reference(p)
    indices = [2, 0, 1] if problem == "decay" else [1, 0]
    want = rust(dump, path, x, c0, indices, **settings)
    assert len(want["points"]) > 4
    for threads in (1, 2, 8, 0):
        got = canonical(run(p, x, c0, indices, threads=threads, **settings))
        assert got == want, threads


def test_bits_with_a_reference_that_is_not_the_minimum(dump, decay, decay_file):
    x, _ = reference(decay)
    moved = np.array(x)
    moved[1] += 0.3
    r0 = decay.fit_start(moved, held=[1])
    got = run(decay, r0["x"], r0["cost"], [1], abort_below=1e-6, restarts=1)
    assert got["beat"] is not None and got["beat"]["delta"] < 0
    assert "below_reference" in {s["reason"] for s in got["stops"]}
    assert canonical(got) == rust(dump, decay_file, r0["x"], r0["cost"], [1], abort_below=1e-6, restarts=1)


def test_progress_counts_parameters_and_changes_nothing(decay):
    x, c0 = reference(decay)
    plain = canonical(run(decay, x, c0, [0, 1, 2], restarts=1))
    seen: list = []
    calls = [0]

    def cancel():
        calls[0] += 1
        return False

    got = run(decay, x, c0, [0, 1, 2], restarts=1, threads=4, progress=lambda d, t: seen.append((d, t)), cancel=cancel)
    assert canonical(got) == plain
    done = [d for d, _ in seen]
    assert done == sorted(done) and done[-1] == 3 and all(t == 3 for _, t in seen), seen
    # checked between refits: at least once per refit
    assert calls[0] >= got["n_refits"]


@pytest.mark.parametrize("threads", [1, 8])
def test_cancel_after_k_progress_calls(decay, threads):
    x, c0 = reference(decay)
    full: list = []
    run(decay, x, c0, [0, 1, 2], restarts=1, progress=lambda d, t: full.append((d, t)))
    for k in range(len(full) + 1):
        seen: list = []
        out = None
        with pytest.raises(_core.Cancelled):
            out = run(decay, x, c0, [0, 1, 2], restarts=1, threads=threads,
                      progress=lambda d, t: seen.append((d, t)), cancel=lambda: len(seen) >= k)
        assert out is None and seen == full[:len(seen)] and len(seen) >= k


def test_cancel_between_refits_and_errors_of_the_callables(decay):
    x, c0 = reference(decay)
    calls = [0]

    def cancel():
        calls[0] += 1
        return calls[0] > 3

    seen: list = []
    with pytest.raises(_core.Cancelled):
        run(decay, x, c0, [0, 1, 2], threads=1, cancel=cancel, progress=lambda d, t: seen.append(d))
    assert calls[0] == 4 and seen == []

    def boom(*_):
        raise KeyError("boom")

    for kw in ({"progress": boom}, {"cancel": boom}):
        with pytest.raises(KeyError):
            run(decay, x, c0, [0], restarts=0, **kw)
    with pytest.raises(TypeError):
        run(decay, x, c0, [0], progress=1)


def test_fit_options_and_refused_arguments(decay):
    x, c0 = reference(decay)
    r = run(decay, x, c0, [0], restarts=0, max_nfev=1, initial_step=0.01, min_step=0.01)
    assert {s["reason"] for s in r["stops"]} == {"failed"}
    assert all(math.isnan(q["cost"]) and q["best_restart"] is None for q in r["points"])
    assert r["intervals"] == {0: (None, None)}
    for kw, indices in (({}, [3]), ({}, [0, 0]), ({"min_step": 2.0}, [0]), ({"optimizer": "nope"}, [0]),
                        ({"rtol": 1e-8, "method": "nope"}, [0])):
        with pytest.raises(_core.InputError):
            run(decay, x, c0, indices, **kw)
    with pytest.raises(TypeError):
        run(decay, x, c0, [0], no_such_option=1)


# The independent refits: SciPy's trf on the free parameters, from the walk's own start (with restarts = 0: the
# previous point's solution, the held value set).

def scipy_refit(residuals, start, held, lower, upper) -> float:
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    free = [k for k in range(len(start)) if k != held]

    def f(z):
        x = np.array(start)
        x[free] = z
        return residuals(x)

    r = least_squares(f, np.asarray(start)[free], method="trf", bounds=(lower[free], upper[free]), jac="3-point",
                      ftol=1e-15, xtol=1e-15, gtol=1e-15)
    return float(r.cost)


def closed_form_residuals():
    """The conditions problem's residuals from its closed forms (no core code): x = (ln kin, ln k)."""
    doc = conditions_document()
    links = {("c1", "c_pre"): 0, ("c2", "c_pre"): 1, ("c1", None): 2}
    rows = [(links[m["condition"], m.get("preequilibration")], m["time"], m["value"]) for m in doc["measurements"]]

    def residuals(x):
        kin, k = math.exp(x[0]), math.exp(x[1])
        return np.array([(y - closed_form(e, kin, k, t)) / 0.1 for e, t, y in rows])

    return residuals


@pytest.mark.parametrize("problem", ["decay", "conditions"])
def test_each_point_against_an_independent_scipy_refit(problem, request):
    p = request.getfixturevalue(problem)
    sim = dict(rtol=1e-11, atol=1e-13)
    residuals = closed_form_residuals() if problem == "conditions" else (lambda x: p.residuals(x, **sim))
    x, c0 = reference(p)
    lower, upper = p.bounds
    r = run(p, x, c0, list(range(p.n_x)), restarts=0, ftol=1e-12, xtol=1e-12, gtol=1e-12, newton_tol=1e-6, **sim)
    previous: dict = {}
    worst = 0.0
    for q in r["points"]:
        assert q["ok"]
        # the previous *accepted* point of the side (rejected steps do not move the walk)
        start = np.array(previous.get((q["index"], q["side"]), x))
        start[q["index"]] = q["value"]
        previous[q["index"], q["side"]] = q["x"]
        want = scipy_refit(residuals, start, q["index"], lower, upper)
        worst = max(worst, abs(q["cost"] - want) / want)
    print(f"{problem}: {len(r['points'])} points, worst relative cost difference {worst:.2e}")
    assert len(r["points"]) >= 2 * p.n_x and worst < 1e-6
