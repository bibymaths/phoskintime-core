"""The nanobind module against the PyO3 module, bit for bit, call by call, on small invented models.

Needs both: ``phoskintime_core._core`` as installed from the maturin (PyO3) build, and the nanobind module's file in
``PKT_NB_SO`` (``<build>/_core.abi3.so`` of the CMake build), which is loaded under another package name. ``Problem``
calls are compared more widely by ``tools/bits_b0.py`` run on each build. Every result, error type and message must
agree; wall-clock fields are left out.
"""
import importlib.util
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from phoskintime_core import _core as old

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
from conftest import TIMES, TRUE, decay_document, x_of  # noqa: E402

if "PKT_NB_SO" not in os.environ:
    pytest.skip("PKT_NB_SO (the nanobind module's file) is not set", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("pkt_nb._core", os.environ["PKT_NB_SO"])
new = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(new)

TIMED = ("seconds", "wall_seconds", "wall_time_s")


def canon(v) -> str:
    """A text that differs whenever a bit, a type, a shape or a key order does."""
    if isinstance(v, np.ndarray):
        return f"nd({v.dtype.str},{v.shape},{v.flags.c_contiguous},{v.flags.writeable},{v.tobytes().hex()})"
    if isinstance(v, float):
        return f"f({v.hex()})"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k!r}:{canon(x)}" for k, x in v.items() if k not in TIMED) + "}"
    if isinstance(v, (list, tuple)):
        return type(v).__name__ + "[" + ",".join(canon(x) for x in v) + "]"
    return f"{type(v).__name__}({v!r})"


def outcome(call, module) -> str:
    try:
        return canon(call(module))
    except Exception as e:  # noqa: BLE001 - the error is the outcome
        return f"raise {type(e).__name__}: {e}"


def same(call, *, raises: bool | None = False):
    a, b = outcome(call, old), outcome(call, new)
    assert b == a
    if raises is not None:
        assert a.startswith("raise") == raises, a[:300]


MODEL = json.dumps({
    "format": "phoskintime-core-model/1", "id": "chain", "source": {"invented": "bindings/nanobind/tests"},
    "constants": [{"id": "k1", "value": 0.7}, {"id": "k2", "value": 0.2}],
    "discrete": [],
    "states": [{"id": "A", "initial": 2.0}, {"id": "B", "initial": 0.1}],
    "state_order": ["B", "A"],
    "assignments": [{"target": "total", "math": ["+", "A", "B"]}],
    "initial_assignments": [],
    "reactions": [
        {"id": "r1", "rate": ["*", "k1", "A"], "stoichiometry": [["A", -1], ["B", 1]]},
        {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1]]},
    ],
    "rate_rules": [], "events": [], "observables": [], "breakpoints": [],
})
T = np.array([0.0, 0.25, 1.0, 2.5, 4.0, 9.0])
Y = [0.3, 1.1]
CH = [(1.0, {"k1": 1.5}), (3.0, {"k2": 0.9, "k1": 0.1})]
SETS = [{"k1": 0.1 * i + 0.2} for i in range(7)]


def model(m):
    return m.Model.from_json(MODEL)


MODEL_CALLS = {
    "props": lambda M: [M.json, M.state_ids, M.constant_ids, M.reaction_ids, M.constants, repr(M)],
    "simulate": lambda M: M.simulate(T),
    "simulate.options": lambda M: M.simulate(T, constants={"k1": 1.3}, changes=CH, y0=Y, selections=["A", "total", "r2"],
                                             t0=-1.0, rtol=1e-10, atol=1e-12, method="kencarp5", max_steps=100000),
    "simulate.empty": lambda M: M.simulate(T, selections=[]),
    "simulate.int_times": lambda M: M.simulate([0, 1, 2]),
    "batch": lambda M: M.simulate_batch(T, SETS, changes=CH, lanes=4, threads=2),
    "batch.array": lambda M: M.simulate_batch(T, np.array([[0.5, 0.1], [0.6, 0.2], [0.7, 0.3]]),
                                              y0s=[Y, Y, Y], step_control="per_lane", lanes=2),
    "batch.fail": lambda M: M.simulate_batch(T, SETS, max_steps=3),
    "batch.none": lambda M: M.simulate_batch(T, []),
    "rhs": lambda M: M.rhs(0.5, Y, constants={"k2": 2.0}),
    "constants.twice": lambda M: [(c := M.constants, c.clear(), M.constants)],
    "rhs.plain": lambda M: [M.rhs(0.5, np.array(Y)), M.rhs(t=1, y=(1, 2), constants={})],
    "simulate.given_none": lambda M: M.simulate(times=list(T), constants=None, changes=(), y0=None, selections=None,
                                                rtol=None, method=None, max_steps=None),
    "simulate.views": lambda M: M.simulate(np.repeat(T, 2)[::2], constants={}, y0=np.array(Y),
                                           selections=("B", "A")),
    "values": lambda M: M.values(0.5, Y, ["A", "total", "r1", "time", "__d_A"]),
    "jac": lambda M: M.state_jacobian(0.5, Y),
    "rest": lambda M: M.rest_report(0.0, Y),
    "initial": lambda M: M.initial_state(0.0),
    "steady": lambda M: M.steady_state(0.0, constants={"k2": 0.3}),
    "steady.guess": lambda M: M.steady_state(0.0, Y, tol=1e-10, max_time=1e6, wall_time=100.0, cancel=lambda: False),
    "sens": lambda M: M.sensitivities(T, ["k2", "k1"], changes=CH, selections=["A", "total"]),
    "sens.log": lambda M: M.sensitivities(T, ["k1"], log_parameters=True, lanes=1, y0=Y),
    "rows": lambda M: M.design_rows([("A", 1.0), ("B", 0.5), ("total", 4.0)], ["k1", "k2"], changes=CH),
    "rows.fold": lambda M: M.design_rows([("A", 1.0), ("B", 2.0)], ["k1"], fold_change=0.5, log_values=True,
                                         floor=1e-3, log_parameters=False),
    "scan": lambda M: M.scan(np.array([[0.1], [0.5], [0.9], [1.3], [2.0]]), ["k1"], T, changes=CH,
                             sample_changes=[None, [(2.0, {"k2": 1.0})], [], None, None],
                             selections=["A", "B"], keep=["B"], reductions=["mean", "max", "integral"],
                             pooled=["total", "l2"], quantiles=[0.1, 0.5], lanes=2, threads=2),
    "scan.no_values": lambda M: M.scan([[0.1], [0.5]], ["k1"], T, keep_trajectories=False, reductions=["last"],
                                       progress=lambda d, t: None, cancel=lambda: False),
}

MODEL_ERRORS = {
    "times_none": lambda M: M.simulate(None),
    "t0_none": lambda M: M.simulate(T, t0=None),
    "changes_none": lambda M: M.simulate(T, changes=None),
    "step_control_none": lambda M: M.simulate(T, step_control=None),
    "method_type": lambda M: M.simulate(T, method=1),
    "max_steps_negative": lambda M: M.simulate(T, max_steps=-1),
    "selection_item": lambda M: M.simulate(T, selections=[1]),
    "selection_type": lambda M: M.simulate(T, selections=3),
    "y0_empty": lambda M: M.simulate(T, y0=[]),
    "multiple": lambda M: M.simulate(T, times=T),
    "too_many": lambda M: M.simulate(T, 1, 2),
    "rhs.len": lambda M: M.rhs(0.0, [1.0]),
    "rhs.t": lambda M: M.rhs("a", Y),
    "rhs.nan": lambda M: M.rhs(float("nan"), Y),
    "rhs.constant": lambda M: M.rhs(0.0, Y, constants={"nope": 1.0}),
    "rhs.missing": lambda M: M.rhs(),
    "constant": lambda M: M.simulate(T, constants={"nope": 1.0}),
    "constants_type": lambda M: M.simulate(T, constants=[1.0]),
    "constant_value": lambda M: M.simulate(T, constants={"k1": "a"}),
    "selection": lambda M: M.simulate(T, selections=["nope"]),
    "selection_str": lambda M: M.simulate(T, selections="A"),
    "method": lambda M: M.simulate(T, method="nope"),
    "step_control": lambda M: M.simulate(T, step_control="x"),
    "complex": lambda M: M.simulate(T.astype(complex)),
    "string": lambda M: M.simulate(["a"]),
    "masked": lambda M: M.simulate(np.ma.array(T)),
    "ndim": lambda M: M.simulate(np.atleast_2d(T)),
    "rtol_type": lambda M: M.simulate(T, rtol="a"),
    "change": lambda M: M.simulate(T, changes=[(1.0,)]),
    "y0_len": lambda M: M.simulate(T, y0=[1.0]),
    "max_steps": lambda M: M.simulate(T, max_steps=1),
    "positional": lambda M: M.simulate(T, {}),
    "keyword": lambda M: M.simulate(T, nope=1),
    "missing": lambda M: M.simulate(),
    "lanes": lambda M: M.simulate_batch(T, SETS, lanes=3),
    "sets_map": lambda M: M.simulate_batch(T, {"k1": 1.0}),
    "y0s": lambda M: M.simulate_batch(T, SETS, y0s=[Y]),
    "sens.parameter": lambda M: M.sensitivities(T, ["nope"]),
    "sens.twice": lambda M: M.sensitivities(T, ["k1", "k1"]),
    "rows.time": lambda M: M.design_rows([("A", float("nan"))], ["k1"]),
    "scan.name": lambda M: M.scan([[1.0]], ["nope"], T),
    "scan.keep": lambda M: M.scan([[1.0]], ["k1"], T, keep=["r1"]),
    "scan.reduction": lambda M: M.scan([[1.0]], ["k1"], T, reductions=["x"]),
    "scan.progress": lambda M: M.scan([[1.0]], ["k1"], T, progress=1),
    "scan.cancel": lambda M: M.scan([[1.0]], ["k1"], T, cancel=lambda: True),
    "steady.cancel": lambda M: M.steady_state(0.0, cancel=lambda: True),
    "steady.raises": lambda M: M.steady_state(0.0, cancel=lambda: {}["x"]),
    "scan.raises": lambda M: M.scan([[1.0]], ["k1"], T, progress=lambda d, t: {}["y"]),
}


@pytest.mark.parametrize("name", MODEL_CALLS)
def test_model(name):
    same(lambda m: MODEL_CALLS[name](model(m)))


@pytest.mark.parametrize("name", MODEL_ERRORS)
def test_model_errors(name):
    same(lambda m: MODEL_ERRORS[name](model(m)), raises=True)


def test_pickle():
    m = model(new)
    assert m.__reduce__()[1] == (MODEL,)
    assert m.__reduce__()[0].__qualname__ == model(old).__reduce__()[0].__qualname__


def jobs(m):
    a, b = model(m), model(m)
    return [{"model": a, "times": T}, {"model": b, "times": [1.0, 2.0], "selections": ["total"], "changes": CH,
                                       "y0": Y, "t0": 0.5, "constants": {"k1": 0.4}}]


FUNCTIONS = {
    "run_scenarios": (False, lambda m: m.run_scenarios(jobs(m), threads=2, progress=lambda d, t: None)),
    "run_scenarios.fail": (False, lambda m: m.run_scenarios(jobs(m), max_steps=2)),
    "run_scenarios.key": (True, lambda m: m.run_scenarios([{"nope": 1}])),
    "run_scenarios.model": (True, lambda m: m.run_scenarios([{"times": T}])),
    "run_scenarios.id": (True, lambda m: m.run_scenarios([{"model": model(m), "times": T, "selections": ["z"]}])),
    "run_scenarios.cancel": (True, lambda m: m.run_scenarios(jobs(m), cancel=lambda: True)),
    "start_design": (False, lambda m: m.start_design([0.1, 0.0], [10.0, 1.0], [1.0, 0.5], [True, False], 4, seed=3)),
    "start_design.sampling": (True, lambda m: m.start_design([0.1], [1.0], [0.5], [True], 4, sampling="x")),
    "delta_band": (False, lambda m: m.delta_band([1.0, 2.0], [[1.0, 0.0], [0.5, 0.5]], np.eye(2) * 0.1)),
    "delta_band.shape": (True, lambda m: m.delta_band([1.0], [[1.0, 0.0]], np.eye(3))),
    "percentile_band": (False, lambda m: m.percentile_band(np.arange(12.0).reshape(3, 4), level=0.5)),
    "gsa.morris_sample": (False, lambda m: m.gsa_morris_sample(3, 4, 4, 1, None)),
    "gsa.morris_sample.groups": (False, lambda m: m.gsa_morris_sample(3, 4, 4, 1, [0, 0, 1])),
    "gsa.saltelli": (False, lambda m: m.gsa_saltelli(3, 8, None, True, 0, None)),
    "gsa.fast": (False, lambda m: m.gsa_fast_sample(2, 70, 4, 5, None)),
    "gsa.lhs": (False, lambda m: m.gsa_lhs(2, 5, 3)),
    "gsa.random": (False, lambda m: m.gsa_random(2, 5, 3)),
    "gsa.groups": (True, lambda m: m.gsa_saltelli(3, 8, 1, False, 0, [0])),
    "gsa.dim": (True, lambda m: m.gsa_saltelli(10**6, 8, 1, False, 0, None)),
    "bif.bad": (True, lambda m: m.bif_continue("{}", "{}")),
    "escape": (False, lambda m: m.report_escape("a_b & 50%", "latex")),
    "escape.language": (True, lambda m: m.report_escape("a", "html")),
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions(name):
    raises, call = FUNCTIONS[name]
    same(call, raises=raises)


def test_run_scenarios_from_a_generator():
    """The models of jobs made on the fly stay alive for the call."""
    def made(m):
        return ({"model": m.Model.from_json(MODEL), "times": T} for _ in range(20))

    same(lambda m: m.run_scenarios(made(m), threads=4))


def test_gsa_estimators():
    def estimators(m):
        x = m.gsa_saltelli(2, 16, 1, False, 0, None)
        y = np.column_stack([x[:, 0] + 2 * x[:, 1], x[:, 0] ** 2])
        sobol = m.gsa_sobol_indices(y, 2, False, 0.95, 10, 7, None)
        cube = m.gsa_morris_sample(2, 8, 4, 2, None)
        ym = np.column_stack([cube[:, 0] * 3, cube.sum(axis=1)])
        morris = m.gsa_morris_effects(cube, ym, 4, 0.95, 10, 7, None, None)
        fast = m.gsa_fast_sample(2, 70, 4, 5, None)
        fi = m.gsa_fast_indices(fast[:, :1], 2, 4, 0.95, 10, 7, None)
        return [sobol, morris, fi, m.gsa_morris_select(cube, 3, 3)]

    same(estimators)


def problem(m):
    p = m.Problem.from_json(json.dumps(decay_document()))
    (tr,) = p.simulate(x_of(**TRUE), selections=["oa", "ob"], times=TIMES, rtol=1e-12, atol=1e-14)
    return m.Problem.from_json(json.dumps(decay_document([float(v) for v in tr["values"].ravel() * 1.01])))


X = x_of(0.6, 0.4, 1.8)
PROBLEM_CALLS = {
    "properties": lambda p: [p.n_x, p.n_residuals, p.n_scale_rows, p.n_measurements, p.t0, p.parameter_ids,
                             p.parameter_scales, p.table_ids, p.observable_ids, p.state_ids, p.x_nominal, p.bounds,
                             p.bounds_linear, p.nominal_linear, p.experiments, p.reference, p.json, repr(p)],
    "properties.twice": lambda p: [(a := p.x_nominal, a.__setitem__(0, 9.0), p.x_nominal), p.bounds, p.bounds, p.n_x],
    "residuals": lambda p: [p.residuals(X), p.jacobian(x=list(X)), p.residuals_and_jacobian(X, rtol=1e-10, atol=1e-12,
                                                                                          newton_tol=1e-4)],
    "log_density.empty": lambda p: p.log_density(np.empty((0, 3))),
    "log_density": lambda p: p.log_density([X, X + 0.1, X + 100.0], threads=2, lanes=2),
    "log_density.cost": lambda p: p.log_density([X], value="cost", bounds=False, step_control="per_lane",
                                                progress=lambda d, t: None),
    "profile": lambda p: p.profile(p.fit_start(X)["x"], [0, 1], cost_ref=p.fit_start(X)["cost"], threshold=1.92,
                                   factor=1.0, max_points=4, restarts=2, threads=2),
    "draws": lambda p: p.laplace_draws(p.fit_start(X)["x"], 5, seed=2),
    "start_values": lambda p: p.start_values(5, seed=4),
    "start_values.nominal": lambda p: p.start_values(2, sampling="start"),
    "fit.huber": lambda p: p.fit([X], loss="huber", loss_scale=0.5),
    "picked": lambda p: pickle.dumps(p.json),
}

PROBLEM_ERRORS = {
    "residuals.len": lambda p: p.residuals([1.0]),
    "jacobian.nan": lambda p: p.jacobian([float("nan"), 0.0, 0.0]),
    "jacobian.newton": lambda p: p.jacobian(X, newton_tol=-1.0),
    "residuals.keyword": lambda p: p.residuals(X, nope=1),
    "log_density.len": lambda p: p.log_density([X[:2]]),
    "log_density.ndim": lambda p: p.log_density(X),
    "log_density.bounds": lambda p: p.log_density([X], bounds=1),
    "log_density.step_none": lambda p: p.log_density([X], step_control=None),
    "log_density.threads": lambda p: p.log_density([X], threads=-1),
    "log_density.method": lambda p: p.log_density([X], method="x"),
    "log_density.value": lambda p: p.log_density([X], value="x"),
    "log_density.step": lambda p: p.log_density([X], step_control="x"),
    "log_density.cancel": lambda p: p.log_density([X], cancel=lambda: True),
    "log_density.raises": lambda p: p.log_density([X], progress=lambda d, t: {}["x"]),
    "log_density.not_callable": lambda p: p.log_density([X], cancel=3),
    "profile.cancel": lambda p: p.profile(X, [0], cost_ref=1.0, threshold=1.0, factor=1.0, cancel=lambda: True),
    "profile.missing": lambda p: p.profile(X, [0]),
    "start_values.sampling": lambda p: p.start_values(2, sampling="x"),
    "start_values.negative": lambda p: p.start_values(-1),
    "noise": lambda p: p.laplace(X, noise="x"),
    "loss": lambda p: p.fit([X], loss="x"),
    "held": lambda p: p.fit_start(X, held=1),
}


@pytest.mark.parametrize("name", PROBLEM_CALLS)
def test_problem(name):
    same(lambda m: PROBLEM_CALLS[name](problem(m)))


@pytest.mark.parametrize("name", PROBLEM_ERRORS)
def test_problem_errors(name):
    same(lambda m: PROBLEM_ERRORS[name](problem(m)), raises=True)
