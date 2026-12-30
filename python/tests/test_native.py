"""The compiled module ``phoskintime_core._core`` on invented problems: its numbers against the CLI (``pktcore eval``,
``pktcore fit``, ``pktcore run``) and the Rust API (``pktpy_dump``) bit for bit, simulations, fits, the Laplace
approximation, errors, pickling, threads and the GIL."""
from __future__ import annotations

import json
import math
import os
import pickle
import platform
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from phoskintime_core import _core
from conftest import (KIN, K, TIMES, TRUE, closed_form, conditions_document, decay_document, hexes, mutated,
                      run_json, x_of)

#: points of the decay problem the comparisons run at
POINTS = [x_of(0.6, 0.4, 1.8), x_of(1.3, 0.2, 2.6), x_of(**TRUE)]
#: the options `pktcore eval` and `pktpy_dump` take by default
CLI = {"rtol": 1e-8, "atol": 1e-8, "method": "kencarp5"}


def test_module_surface():
    d = _core.default_options()
    assert d == {"optimizer": "ptrf", "ptrf_structure": "auto", "ftol": 1e-8, "xtol": 1e-8, "gtol": 1e-8,
                 "max_nfev": 0, "max_iter": 100000, "method": "kencarp5", "rtol": 1e-8, "atol": 1e-10,
                 "max_steps": 2000000, "ptrf_secant": 0, "ptrf_tr_solver": "exact",
                 "newton_tol": 1e-3, "loss": "linear", "loss_scale": 1.0}
    assert "kencarp5" in _core.method_names() and "sdirk4" in _core.method_names()
    assert _core.optimizer_names() == ["trf", "ptrf", "blm", "lbfgsb", "tnc", "de"]
    assert _core.__version__ == "0.1.0"
    for name in ("UnsupportedError", "InvalidError", "SolveFailedError", "InputError"):
        assert issubclass(getattr(_core, name), _core.CoreError)
    assert issubclass(_core.CoreError, Exception)


def test_problem_properties(decay, decay_doc):
    p = decay
    assert (p.n_x, p.n_measurements, p.n_residuals) == (3, 12, 14)  # two normal priors; the uniform has no row
    assert p.parameter_ids == ["k1", "k2", "s0"]
    assert p.parameter_scales == ["log", "lin", "log10"]
    assert p.table_ids == ["k1", "k2", "s0", "kdeg"]
    assert p.observable_ids == ["oa", "ob"]
    assert p.state_ids == ["A", "B"]
    assert p.t0 == 0.0 and p.reference is None
    lo, hi = p.bounds_linear
    assert lo.tolist() == [1e-3, 0.01, 0.1] and hi.tolist() == [1e2, 5.0, 10.0]
    assert p.nominal_linear.tolist() == [0.5, 0.5, 2.5]
    # the core's scale functions make the bounds and the nominal x, bit for bit
    blo, bhi = p.bounds
    assert hexes(p.to_scale(lo)) == hexes(blo) and hexes(p.to_scale(hi)) == hexes(bhi)
    assert hexes(p.to_scale(p.nominal_linear)) == hexes(p.x_nominal)
    np.testing.assert_allclose(p.from_scale(p.x_nominal), [0.5, 0.5, 2.5], rtol=1e-15)
    (ex,) = p.experiments
    assert ex["condition"] is None and ex["preequilibration_condition"] is None
    assert ex["times"].tolist() == [0.0] + TIMES
    assert repr(p) == "Problem(n_x=3, n_residuals=14, n_measurements=12, experiments=1, states=2)"
    ref = _core.Problem.from_json(json.dumps(mutated(decay_doc, reference={"objective": 1.5, "terms": [1, 2]})))
    assert ref.reference == {"objective": 1.5, "terms": [1, 2]}


@pytest.mark.parametrize("opts", [CLI, {"rtol": 1e-10, "atol": 1e-12, "method": "sdirk4"}])
def test_objective_terms_equal_the_cli(decay, decay_file, cli, opts):
    for x in POINTS:
        ref = run_json(cli, "eval", decay_file, "--x", json.dumps(x.tolist()), "--rtol", opts["rtol"],
                       "--atol", opts["atol"], "--method", opts["method"])
        e = decay.evaluate(x, **opts)
        for k in ("data_cost", "prior_cost", "cost", "nll"):
            assert float(e[k]).hex() == float(ref[k]).hex(), k
        assert {k: float(v).hex() for k, v in e["data_by_observable"].items()} == \
            {k: float(v).hex() for k, v in ref["data_by_observable"].items()}
        assert ref["n_residuals"] == len(e["residuals"]) == decay.n_residuals
        # the residuals, summed as the core sums them (in order, ½ r² each), give the CLI's terms
        data = prior = 0.0
        for r in e["residuals"][: decay.n_measurements]:
            data += 0.5 * r * r
        for r in e["residuals"][decay.n_measurements:]:
            prior += 0.5 * r * r
        assert (data.hex(), prior.hex()) == (float(ref["data_cost"]).hex(), float(ref["prior_cost"]).hex())
        assert hexes(decay.residuals(x, **opts)) == hexes(e["residuals"])


def test_residuals_and_jacobian_equal_the_rust_api(decay, decay_file, conditions, tmp_path, dump):
    cond_file = tmp_path / "conditions.problem.json"
    cond_file.write_text(json.dumps(conditions_document()))
    cases = [(decay, decay_file, x) for x in POINTS] + [(conditions, cond_file, np.log([0.7, 0.3]))]
    for p, f, x in cases:
        ref = run_json(dump, f, "--x", json.dumps(x.tolist()))
        r = p.residuals(x, **CLI)
        j = p.jacobian(x, **CLI)
        r2, j2 = p.residuals_and_jacobian(x, **CLI)
        assert j.shape == (p.n_residuals, p.n_x) and j.flags.c_contiguous and j.dtype == np.float64
        assert hexes(r) == hexes(ref["residuals"]) == hexes(r2)
        assert hexes(j) == hexes(ref["jacobian"]) == hexes(j2)
        assert float(p.evaluate(x, **CLI)["cost"]).hex() == float(ref["cost"]).hex()


def test_jacobian_against_central_differences(decay):
    x = POINTS[0]
    j = decay.jacobian(x, rtol=1e-10, atol=1e-12)
    tight = {"rtol": 1e-12, "atol": 1e-14}
    for k in range(decay.n_x):
        h = 1e-5
        a, b = x.copy(), x.copy()
        a[k] += h
        b[k] -= h
        fd = (decay.residuals(a, **tight) - decay.residuals(b, **tight)) / (2 * h)
        assert np.linalg.norm(j[:, k] - fd) <= 1e-6 * np.linalg.norm(fd), k


def test_bdf_jacobian_against_central_differences(decay):
    """BDF's forward sensitivities (the run's operations replayed on the tangents) against differences of a tight
    default-method solve"""
    x = POINTS[0]
    j = decay.jacobian(x, rtol=1e-10, atol=1e-12, method="bdf")
    tight = {"rtol": 1e-12, "atol": 1e-14}
    for k in range(decay.n_x):
        h = 1e-5
        a, b = x.copy(), x.copy()
        a[k] += h
        b[k] -= h
        fd = (decay.residuals(a, **tight) - decay.residuals(b, **tight)) / (2 * h)
        assert np.linalg.norm(j[:, k] - fd) <= 1e-6 * np.linalg.norm(fd), k


def test_inputs_are_converted_to_float64(decay):
    x = POINTS[0]
    ref = hexes(decay.residuals(x))
    assert hexes(decay.residuals(x.tolist())) == ref
    assert hexes(decay.residuals(tuple(x))) == ref
    assert hexes(decay.residuals(np.asarray(x)[::-1].copy()[::-1])) == ref  # a reversed view: strides
    assert hexes(decay.residuals(np.asarray(x, dtype=np.longdouble))) == ref


def test_only_real_arrays_are_taken(decay):
    x = POINTS[0]
    for bad in (x.astype(complex), np.array(x, dtype=complex) + 1e-3j, [complex(v) for v in x]):
        with pytest.raises(TypeError, match="complex"):
            decay.residuals(bad)
    with pytest.raises(TypeError, match="complex"):
        decay.simulate(x, times=np.array([0.0, 1.0 + 1j]))
    with pytest.raises(TypeError, match="dtype <U"):
        decay.residuals(np.array(["0.1", "0.2", "0.3"]))
    with pytest.raises(TypeError, match="dtype object"):
        decay.residuals([0.1, None, 0.3])
    with pytest.raises(TypeError, match="2-dimensional array, where a 1-dimensional"):
        decay.residuals(np.atleast_2d(x))
    with pytest.raises(TypeError, match="1-dimensional array, where a 2-dimensional"):
        decay.fit(x)
    assert hexes(decay.residuals(x.astype(np.float32))) == hexes(decay.residuals(x.astype(np.float32).astype(float)))
    assert hexes(decay.residuals(np.array([1, 0, 0]))) == hexes(decay.residuals([1.0, 0.0, 0.0]))


def test_output_times_must_be_finite(decay):
    x = POINTS[0]
    for t, shown in (([0.0, float("nan"), 2.0], "NaN"), ([0.0, float("inf")], "inf"), ([float("-inf"), 1.0], "-inf")):
        with pytest.raises(_core.InputError, match=rf"times\[\d\] = {shown} is not finite"):
            decay.simulate(x, times=t)


def test_the_document_round_trips(decay, decay_doc):
    assert json.loads(decay.json) == decay_doc
    assert hexes(_core.Problem.from_json(decay.json).residuals(POINTS[0])) == hexes(decay.residuals(POINTS[0]))


def test_jit_switch_gives_the_same_bits(decay):
    """The JIT on and off give the same bits: a problem loaded with it, run without it, and one loaded without it
    (no native code) run with the switch on again. PKTCORE_JIT=0 starts the process with it off."""
    on = _core.jit_enabled()
    assert isinstance(on, bool) and isinstance(_core.jit_available(), bool)
    if platform.machine() in ("x86_64", "AMD64") and os.environ.get("PKTCORE_EXPECT_JIT") == "1":
        assert _core.jit_available()  # a release wheel: built with the core's `jit` feature (test builds have none)
    off_env = os.environ.get("PKTCORE_JIT", "").strip().lower() in ("0", "off", "false", "no")
    assert on is (_core.jit_available() and not off_env)

    def rows(p):
        return [(hexes(p.residuals(x)), hexes(p.jacobian(x))) for x in POINTS]

    def fits(p):
        return [hexes(p.fit([x])["starts"][0]["x"]) for x in POINTS[:2]]

    ref, ref_fits = rows(decay), fits(decay)
    try:
        _core.set_jit(not on)
        assert _core.jit_enabled() is ((not on) and _core.jit_available())
        other = _core.Problem.from_json(decay.json)  # compiled with the switch flipped
        assert rows(decay) == ref and rows(other) == ref
        assert fits(decay) == ref_fits and fits(other) == ref_fits
        _core.set_jit(on)
        assert rows(other) == ref and fits(other) == ref_fits
    finally:
        _core.set_jit(on)
    assert _core.jit_enabled() is on


def test_simulate_gives_the_predictions_behind_the_residuals(decay, decay_doc):
    x = POINTS[1]
    sel = ["oa", "ob", "A", "B", "Btot", "r1"]
    (tr,) = decay.simulate(x, selections=sel, **CLI)
    assert tr["experiment"] == 0 and tr["condition"] is None and tr["selections"] == sel
    assert tr["times"].tolist() == [0.0] + TIMES and tr["values"].shape == (7, len(sel))
    v = tr["values"]
    at = {t: i for i, t in enumerate(tr["times"])}
    res = decay.residuals(x, **CLI)
    for row, m in enumerate(decay_doc["measurements"]):
        i = at[m["time"]]
        y = m["value"]
        # the core's ln is libm's, which can differ from the platform's (``math.log``) by an ulp
        ln_y, ln_v = _core.libm_to_scale([y, v[i, 1]], ["log", "log"])
        r = (y - v[i, 0]) / 0.05 if m["observable"] == "oa" else (ln_y - ln_v) / 0.1
        assert float(r).hex() == float(res[row]).hex(), row
    k1, s0 = math.exp(x[0]), 10.0 ** x[2]
    assert v[0, 2] == s0  # A(0) = s0, the initial assignment
    np.testing.assert_allclose(v[:, 0], v[:, 2] / s0, rtol=1e-15)
    np.testing.assert_allclose(v[:, 4], v[:, 2] + v[:, 3], rtol=1e-15)
    np.testing.assert_allclose(v[:, 5], k1 * v[:, 2] / (1 + v[:, 2]), rtol=1e-14)  # the reaction's kinetic law
    # defaults: the nominal x, the states, the experiment's times
    (d,) = decay.simulate()
    assert d["selections"] == ["A", "B"] and d["times"].tolist() == [0.0] + TIMES
    (n,) = decay.simulate(decay.x_nominal, selections=["A", "B"])
    assert hexes(d["values"]) == hexes(n["values"])
    (o,) = decay.simulate(x, selections=["A"], times=[0.0, 0.25, 7.5])
    assert o["times"].tolist() == [0.0, 0.25, 7.5] and o["values"].shape == (3, 1)


def test_simulate_equals_pktcore_run(decay, decay_doc, cli, tmp_path):
    model = tmp_path / "decay.model.json"
    model.write_text(json.dumps(decay_doc["model"]))
    x = POINTS[0]
    values = dict(zip(decay.parameter_ids, decay.from_scale(x).tolist()))
    sel = ["A", "B", "Btot"]
    times = [0.0] + TIMES
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"model": str(model), "rtol": 1e-8, "atol": 1e-10, "lanes": 1, "method": "kencarp5",
                               "cases": [{"name": "c", "constants": {**values, "kdeg": 0.05}, "times": times,
                                          "selections": sel}]}))
    (ref,) = run_json(cli, "run", job)["results"]
    assert ref["ok"], ref["error"]
    (tr,) = decay.simulate(x, selections=sel, rtol=1e-8, atol=1e-10, method="kencarp5")
    assert hexes(tr["values"]) == hexes(ref["values"])


def test_simulate_experiments_with_conditions(conditions):
    p = conditions
    assert [(e["condition"], e["preequilibration_condition"]) for e in p.experiments] == \
        [("c2", "c_pre"), ("c1", None), ("c1", "c_pre")]
    x = np.log([KIN, K])
    out = p.simulate(x, selections=["A", "oA"], rtol=1e-11, atol=1e-13)
    assert [t["experiment"] for t in out] == [0, 1, 2]
    form = {0: 1, 1: 2, 2: 0}  # experiment -> closed form
    for t in out:
        exact = [closed_form(form[t["experiment"]], KIN, K, s) for s in t["times"]]
        np.testing.assert_allclose(t["values"][:, 0], exact, rtol=1e-8)
        assert hexes(t["values"][:, 0]) == hexes(t["values"][:, 1])  # oA = A
    (only,) = p.simulate(x, selections=["A"], experiments=[2])
    assert only["condition"] == "c1" and only["preequilibration_condition"] == "c_pre"


def _run_files(p, starts, folder):
    folder.mkdir()
    for k, s in enumerate(starts):
        doc = {"parameters": [{"pid": pid} for pid in p.parameter_ids], "fits": [{"x0": list(map(float, s))}]}
        (folder / f"decay_run_{k}.json").write_text(json.dumps(doc))
    return folder


def test_fit_equals_the_cli(decay, decay_file, cli, tmp_path):
    starts = [decay.x_nominal, POINTS[0], POINTS[1], x_of(0.2, 1.5, 4.0)]
    runs = _run_files(decay, starts, tmp_path / "runs")
    ref = run_json(cli, "fit", decay_file, "--sbmlsim-runs", runs, "--threads", 2)
    out = decay.fit(np.array(starts), threads=2, ftol=1e-12, xtol=1e-12, gtol=1e-12, **CLI)
    assert ref["optimizer"] == out["options"]["optimizer"] == "ptrf"
    assert out["threads"] == 2 and len(out["starts"]) == len(ref["starts"]) == len(starts)
    for mine, theirs in zip(out["starts"], ref["starts"]):
        assert mine["start"] == theirs["start"]
        assert hexes(mine["x0"]) == hexes(theirs["x0"])
        assert hexes(mine["x"]) == hexes(theirs["x"])
        for k in ("cost", "data_cost", "prior_cost", "nll"):
            assert float(mine[k]).hex() == float(theirs[k]).hex(), k
        for k in ("status", "converged", "iterations", "residual_evals", "jacobian_evals", "failed_simulations",
                  "termination"):
            assert mine[k] == theirs[k], k
    assert [(o["rank"], o["starts"], o["representative"]) for o in out["optima"]] == \
        [(o["rank"], o["starts"], o["representative"]) for o in ref["optima"]]
    assert out["unconverged_starts"] == ref["unconverged_starts"]
    # basin's TRF through the same keyword
    ref_trf = run_json(cli, "fit", decay_file, "--sbmlsim-runs", runs, "--threads", 1, "--optimizer", "trf",
                       "--only", "1")
    trf = decay.fit([starts[1]], optimizer="trf", ftol=1e-12, xtol=1e-12, gtol=1e-12, **CLI)
    assert hexes(trf["starts"][0]["x"]) == hexes(ref_trf["starts"][0]["x"])


def test_fit_converges(decay):
    starts = np.array([decay.x_nominal, POINTS[0], x_of(0.2, 1.5, 4.0)])
    out = decay.fit(starts, threads=3)
    assert out["options"] == _core.default_options()
    best = min(out["starts"], key=lambda r: r["cost"])
    for r in out["starts"]:
        assert r["converged"] and r["status"] in ("converged", "xtol"), r["termination"]
        assert r["cost"] < decay.evaluate(r["x0"])["cost"]
        assert abs(r["cost"] - best["cost"]) <= 1e-9 * best["cost"]
    assert len(out["optima"]) == 1 and out["unconverged_starts"] == []
    # near the generating parameters (the data are perturbed by about 1 %)
    fitted = dict(zip(decay.parameter_ids, decay.from_scale(best["x"])))
    for k, v in TRUE.items():
        assert abs(fitted[k] - v) <= 0.05 * v, (k, fitted[k])
    # the gradient Jᵀr vanishes there, relative to its size at the start
    r, j = decay.residuals_and_jacobian(best["x"])
    r0, j0 = decay.residuals_and_jacobian(starts[0])
    assert np.linalg.norm(j.T @ r) <= 1e-5 * np.linalg.norm(j0.T @ r0)


def test_fit_start_holds_parameters(decay):
    x0 = POINTS[1]
    r = decay.fit_start(x0, held=[2])
    assert r["start"] == 0 and r["converged"], r["termination"]
    assert r["x"][2] == x0[2] and r["x"][0] != x0[0]
    assert r["cost"] < decay.evaluate(x0)["cost"]
    free = decay.fit_start(x0)
    assert free["cost"] <= r["cost"]


def test_laplace_and_posterior(decay):
    best = min(decay.fit(np.array([decay.x_nominal]))["starts"], key=lambda r: r["cost"])
    x = best["x"]
    lap = decay.laplace(x)
    n = decay.n_x
    j = decay.jacobian(x)[: decay.n_measurements]
    np.testing.assert_allclose(lap["fisher"], j.T @ j, rtol=1e-12)
    assert lap["precision"].shape == lap["covariance"].shape == (n, n)
    assert lap["rank"] == n and lap["free_determined"] and lap["n_negative"] == 0
    np.testing.assert_allclose(lap["covariance"] @ lap["precision"], np.eye(n), atol=1e-9)
    np.testing.assert_allclose(lap["factor"] @ lap["factor"].T, lap["covariance"], rtol=1e-10, atol=1e-14)
    assert hexes(lap["sd"]) == hexes(np.sqrt(np.diag(lap["covariance"])))
    assert lap["undetermined"].dtype == np.bool_ and not lap["undetermined"].any()
    doc = decay.posterior_json(x, opid="decay", sid="run_0")
    assert (doc["opid"], doc["sid"], doc["method"], doc["pids"]) == ("decay", "run_0", "laplace", ["k1", "k2", "s0"])
    assert doc["scales"] == ["LOG", "LINEAR", "LOG10"]
    np.testing.assert_allclose(doc["covariance"], lap["covariance"], rtol=1e-15)
    np.testing.assert_allclose(doc["values"], decay.from_scale(x), rtol=1e-15)


def test_errors_raise_with_the_cores_messages(decay, decay_doc, tmp_path):
    with pytest.raises(_core.InvalidError, match="missing field"):
        _core.Problem.from_json("{}")
    with pytest.raises(_core.InvalidError, match="expected 'phoskintime-core-problem/1'"):
        _core.Problem.from_json(json.dumps(mutated(decay_doc, format="other/1")))
    laplace_noise = mutated(decay_doc)
    laplace_noise["model"]["observables"][0]["distribution"] = "laplace"
    with pytest.raises(_core.UnsupportedError, match="unsupported: noise distribution"):
        _core.Problem.from_json(json.dumps(laplace_noise))
    with pytest.raises(FileNotFoundError, match="nope.json"):
        _core.Problem.from_file(tmp_path / "nope.json")
    x = POINTS[0]
    with pytest.raises(_core.InputError, match="x has 2 values, the problem estimates 3"):
        decay.residuals(x[:2])
    with pytest.raises(_core.InputError, match=r"x\[1\] = NaN is not finite"):
        decay.jacobian([x[0], float("nan"), x[2]])
    with pytest.raises(_core.InputError, match="unknown integration method 'rk99'"):
        decay.residuals(x, method="rk99")
    with pytest.raises(_core.InputError, match="unknown optimizer 'newton'"):
        decay.fit([x], optimizer="newton")
    with pytest.raises(_core.InputError, match="unknown ptrf_structure 'banded'"):
        decay.fit([x], ptrf_structure="banded")
    with pytest.raises(_core.InputError, match="start 0 has 2 values"):
        decay.fit([x[:2]])
    with pytest.raises(_core.InputError, match="held index 5"):
        decay.fit_start(x, held=[5])
    with pytest.raises(_core.InputError, match="unknown selection 'Z'"):
        decay.simulate(x, selections=["Z"])
    with pytest.raises(_core.InputError, match="output times must be sorted"):
        decay.simulate(x, times=[2.0, 1.0])
    with pytest.raises(_core.InputError, match="rtol must be > 0"):
        decay.residuals(x, rtol=0.0)
    with pytest.raises(_core.SolveFailedError, match="too many steps"):
        decay.residuals(x, max_steps=2)
    with pytest.raises(_core.InputError, match="forward sensitivities need a Runge-Kutta method, BDF or LSODA, not radau"):
        decay.jacobian(x, method="radau")
    with pytest.raises(TypeError):
        decay.simulate(x, selections="A")  # a string is not a list of names
    # a failed start is a result, not an exception
    (bad,) = decay.fit([x], max_steps=2)["starts"]
    assert bad["status"] == "failed" and not bad["converged"] and bad["termination"].startswith("error")


def test_pickle_round_trip(decay):
    q = pickle.loads(pickle.dumps(decay))
    assert isinstance(q, _core.Problem) and q is not decay
    assert hexes(q.residuals(POINTS[0])) == hexes(decay.residuals(POINTS[0]))
    assert q.parameter_ids == decay.parameter_ids


def test_one_problem_from_several_threads(decay):
    serial = [(hexes(decay.residuals(x)), hexes(decay.jacobian(x))) for x in POINTS * 4]
    with ThreadPoolExecutor(4) as pool:
        par = list(pool.map(lambda x: (hexes(decay.residuals(x)), hexes(decay.jacobian(x))), POINTS * 4))
    assert par == serial


def test_the_gil_is_released_during_a_call(decay):
    base = [decay.x_nominal, POINTS[0], POINTS[1], x_of(0.2, 1.5, 4.0)]
    # as many starts as make a call of about 0.2 s on this machine (a fixed count took 0.02 s on a CI runner, too
    # short for the check below to mean anything)
    t = time.perf_counter()
    decay.fit(np.array(base * 8), threads=1, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    once = time.perf_counter() - t
    starts = np.array(base * (8 * max(1, math.ceil(0.2 / max(once, 1e-6)))))
    took = {}

    def work():
        t = time.perf_counter()
        decay.fit(starts, threads=1, ftol=1e-12, xtol=1e-12, gtol=1e-12)
        took["s"] = time.perf_counter() - t

    th = threading.Thread(target=work)
    th.start()
    time.sleep(0.01)  # let the worker enter the call
    ticks = 0
    while th.is_alive():
        ticks += 1
    th.join()
    # the call must be long enough for the check to mean something
    assert took["s"] > 0.05, took
    # with the GIL held for the whole call this thread would stall until it returns
    assert ticks > 10_000, (ticks, took)


def test_cancelled_is_exported_and_is_not_a_core_error(decay):
    """``phoskintime_core.Cancelled`` (no call raises it yet): an Exception of its own, not a CoreError."""
    import phoskintime_core  # noqa: PLC0415

    c = phoskintime_core.Cancelled
    assert c is _core.Cancelled and c.__mro__[1] is Exception and not issubclass(c, _core.CoreError)
    e = pickle.loads(pickle.dumps(c("stopped")))
    assert type(e) is c and str(e) == "stopped"
