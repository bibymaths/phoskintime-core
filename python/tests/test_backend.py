"""``phoskintime_core.backend``: the sbmlsim problem surface PhosKinTime calls, on invented problems: the same numbers
as the compiled module, the objective's rows, settings in sbmlsim's shape, failed simulations, starts, fits, Fisher
and Laplace with sbmlsim's arguments, SciPy's least squares on it (as PhosKinTime's SciPy engine calls it)."""
from __future__ import annotations

import dataclasses
import enum
import json
import pickle

import numpy as np
import pytest

import phoskintime_core
from phoskintime_core import _core, backend
from phoskintime_core.backend import CoreProblem, Settings, load_core
from conftest import TRUE, hexes, x_of

X = x_of(0.6, 0.4, 1.8)


class Objective(enum.Enum):
    """A stand-in for sbmlsim's option enums (only the member names are read)."""

    LIKELIHOOD = "likelihood"
    POSTERIOR = "posterior"


class Loss(enum.Enum):
    LINEAR = "linear"
    SOFT_L1 = "soft_l1"


@dataclasses.dataclass
class FitSettingsLike:
    """The fields of sbmlsim's FitSettings PhosKinTime sets (a stand-in; sbmlsim is not a dependency here)."""

    objective: Objective = Objective.POSTERIOR
    relative_tolerance: float = 1e-6
    absolute_tolerance: float = 1e-8
    loss_function: Loss = Loss.LINEAR
    residual: str = "ABSOLUTE"


@dataclasses.dataclass
class ParameterSetLike:
    sid: str
    values: dict


@pytest.fixture()
def problem(decay_file) -> CoreProblem:
    p, s = load_core(decay_file)
    assert s is p.settings
    return p


def test_lazy_package_access(decay_file):
    assert phoskintime_core.native_available()
    assert phoskintime_core.load_core is backend.load_core
    assert phoskintime_core.backend is backend
    with pytest.raises(AttributeError):
        phoskintime_core.nothing_here  # noqa: B018


def test_load_from_path_text_dict(decay_doc, decay_file):
    ref = hexes(load_core(decay_file)[0].residuals(X))
    for source in (str(decay_file), decay_file.read_text(), decay_doc):
        p, _ = load_core(source)
        assert hexes(p.residuals(X)) == ref
    assert backend.load(decay_doc).n_x == 3
    with pytest.raises(_core.InputError):
        load_core(42)


def test_parameters_and_scales(problem):
    assert problem.opid == "decay" and problem.pids == ["k1", "k2", "s0"]
    assert [(q.pid, q.lower_bound, q.upper_bound, q.start_value, q.scale) for q in problem.parameters] == [
        ("k1", 1e-3, 1e2, 0.5, "log"), ("k2", 0.01, 5.0, 0.5, "lin"), ("s0", 0.1, 10.0, 2.5, "log10")]
    problem.parameters[0].start_value = 0.7
    assert problem.start_values(2).tolist() == [[0.7, 0.5, 2.5], [0.7, 0.5, 2.5]]
    with pytest.raises(AttributeError, match="fixed by the problem document"):
        problem.parameters[0].lower_bound = 1.0
    lo, hi = problem.bounds
    clo, chi = problem.core.bounds
    # PhosKinTime's SciPy engine: to_scale of the bounds is the optimizer's box (the core's, bit for bit)
    assert hexes(problem.to_scale(lo)) == hexes(clo) and hexes(problem.to_scale(hi)) == hexes(chi)
    np.testing.assert_allclose(problem.from_scale(problem.to_scale([0.3, 0.2, 4.0])), [0.3, 0.2, 4.0], rtol=1e-15)
    assert problem.prior_correlation == []
    with pytest.raises(_core.UnsupportedError):
        problem.prior_correlation = [("k1", "k2", 0.5)]


def test_residual_rows_follow_the_objective(problem):
    core = problem.core
    sim = problem.settings.simulation()
    full = core.residuals(X, **sim)
    assert hexes(problem.residuals(X)) == hexes(full)
    assert hexes(problem.optimizer_jacobian(X)) == hexes(core.jacobian(X, **sim))
    assert float(problem.cost_least_square(X)).hex() == float(core.evaluate(X, **sim)["cost"]).hex()
    problem.initialize(FitSettingsLike(objective=Objective.LIKELIHOOD, relative_tolerance=1e-8,
                                       absolute_tolerance=1e-10))
    assert problem.settings.objective == "likelihood"
    r = problem.residuals(X)
    assert len(r) == core.n_measurements and hexes(r) == hexes(full[: core.n_measurements])
    assert problem.optimizer_jacobian(X).shape == (core.n_measurements, core.n_x)
    assert float(problem.cost_least_square(X)).hex() == float(core.evaluate(X, **sim)["data_cost"]).hex()
    with pytest.raises(_core.UnsupportedError, match="likelihood fit of a problem with priors"):
        problem.fit()


def test_settings_in_sbmlsims_shape(problem):
    s = Settings.of(FitSettingsLike())
    assert (s.objective, s.relative_tolerance, s.absolute_tolerance, s.loss_function, s.residual) == \
        ("posterior", 1e-6, 1e-8, "linear", "absolute")
    assert s.method == _core.default_options()["method"]
    # PhosKinTime changes settings with dataclasses.replace
    t = dataclasses.replace(Settings(), objective=Objective.LIKELIHOOD, relative_tolerance=1e-9)
    problem.initialize(t)
    assert problem.settings.objective == "likelihood" and problem.settings.relative_tolerance == 1e-9
    assert hexes(problem.residuals(X)) == hexes(
        problem.core.residuals(X, rtol=1e-9, atol=Settings().absolute_tolerance)[: problem.core.n_measurements])
    with pytest.raises(_core.UnsupportedError, match="loss function"):
        problem.initialize(FitSettingsLike(loss_function=Loss.SOFT_L1))
    with pytest.raises(_core.UnsupportedError, match="residual"):
        Settings.of(FitSettingsLike(residual="normalized"))
    with pytest.raises(_core.UnsupportedError, match="objective"):
        Settings.of(dataclasses.replace(Settings(), objective="map"))


def test_a_failed_simulation_gives_nan_and_the_flag(problem):
    problem.initialize(dataclasses.replace(Settings(), max_steps=2))
    r = problem.residuals(X)
    assert problem._last_evaluation_failed and r.shape == (problem.core.n_residuals,) and np.isnan(r).all()
    j = problem.optimizer_jacobian(X)
    assert problem._last_evaluation_failed and j.shape == (problem.core.n_residuals, 3) and np.isnan(j).all()
    problem.initialize(Settings())
    assert np.isfinite(problem.residuals(X)).all() and not problem._last_evaluation_failed
    with pytest.raises(_core.InputError):  # other errors raise
        problem.residuals(X[:2])


def test_start_values(problem):
    class Sampling(enum.Enum):
        START = 1
        LOGUNIFORM_LHS = 2

    assert problem.start_values(3, sampling=Sampling.START, seed=1).tolist() == [[0.5, 0.5, 2.5]] * 3
    with pytest.raises(_core.UnsupportedError, match="start sampling"):
        problem.start_values(3, sampling=Sampling.LOGUNIFORM_LHS, seed=1)


def test_fit_from_model_units_is_the_cores(problem):
    starts = np.array([[0.5, 0.5, 2.5], [0.6, 0.4, 1.8], [1e-4, 0.5, 2.5]])  # the last below k1's bound: clipped
    out = problem.fit(starts, threads=2, ftol=1e-10)
    x0 = np.clip(problem.to_scale(starts[2]), *problem.core.bounds)
    ref = problem.core.fit(np.array([problem.to_scale(starts[0]), problem.to_scale(starts[1]), x0]), threads=2,
                           ftol=1e-10, **problem.settings.simulation())
    for mine, theirs in zip(out["starts"], ref["starts"]):
        assert hexes(mine["x"]) == hexes(theirs["x"]) and mine["status"] == theirs["status"]
        assert list(mine["values"]) == problem.pids
        np.testing.assert_allclose(list(mine["values"].values()), problem.from_scale(mine["x"]), rtol=0)
    best = min(out["starts"], key=lambda r: r["cost"])
    for k, v in TRUE.items():
        assert abs(best["values"][k] - v) <= 0.05 * v
    one = problem.fit(None)
    assert len(one["starts"]) == 1 and one["starts"][0]["converged"]
    held = problem.fit_start([0.6, 0.4, 1.8], held=[2])
    assert held["x"][2] == problem.to_scale([0.6, 0.4, 1.8])[2]


def test_fisher_and_laplace_with_sbmlsims_arguments(problem, tmp_path):
    best = min(problem.fit(None)["starts"], key=lambda r: r["cost"])
    ps = ParameterSetLike(sid="run_0", values=best["values"])
    fisher = backend.fisher_information(problem, problem.settings, ps, rank_tolerance=1e-300, n_cores=2)
    lap = problem.core.laplace(problem.x_of(ps), **problem.settings.simulation())
    assert hexes(fisher.matrix) == hexes(lap["fisher"]) and fisher.pids == problem.pids
    assert hexes(backend.fisher_information(problem, None, best["values"]).matrix) == hexes(lap["fisher"])
    post = backend.posterior_laplace(problem, problem.settings, ps, rank_tolerance=1e-12)
    assert post.pids == problem.pids and post.k == 3
    assert hexes(post.mean) == hexes(problem.x_of(ps))
    assert hexes(post.standard_deviations) == hexes(lap["sd"])
    f = post.write(tmp_path / "posterior.json")
    doc = json.loads(f.read_text())
    assert doc["method"] == "laplace" and doc["pids"] == problem.pids and doc["opid"] == "decay"
    np.testing.assert_array_equal(np.asarray(doc["covariance"]), post.covariance)
    with pytest.raises(_core.InputError, match="no value for s0"):
        problem.x_of({"k1": 0.5, "k2": 0.5})
    problem.initialize(dataclasses.replace(Settings(), objective="likelihood"))
    with pytest.raises(_core.UnsupportedError, match="likelihood"):
        backend.posterior_laplace(problem, None, ps)


def test_scipy_least_squares_as_phoskintimes_scipy_engine_calls_it(problem):
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    lower, upper = (np.asarray(problem.to_scale(b), dtype=float) for b in problem.bounds)
    x0 = np.clip(np.asarray(problem.to_scale([0.5, 0.5, 2.5]), dtype=float), lower, upper)
    r = least_squares(problem.residuals, x0, jac=problem.optimizer_jacobian, bounds=(lower, upper), method="trf",
                      ftol=1e-10, xtol=1e-10, gtol=1e-10)
    assert r.status > 0 and not problem._last_evaluation_failed
    core = problem.fit([[0.5, 0.5, 2.5]], ftol=1e-10, xtol=1e-10, gtol=1e-10)["starts"][0]
    # SciPy's TRF and the core's port of it reach the same optimum
    assert abs(problem.cost_least_square(r.x) - core["cost"]) <= 1e-9 * core["cost"]
    np.testing.assert_allclose(r.x, core["x"], rtol=1e-5, atol=1e-7)


def test_pickles_for_worker_processes(problem):
    q = pickle.loads(pickle.dumps(problem))
    assert hexes(q.residuals(X)) == hexes(problem.residuals(X))
    assert q.settings == problem.settings and q.pids == problem.pids


def test_surface_table_names_real_methods():
    for call, status in backend.SBMLSIM_SURFACE.items():
        assert status.startswith(("covered", "replaced", "gap")), call
        if call.startswith("problem.") and status.startswith("covered"):
            name = call.split(".")[1].split("(")[0].split("[")[0].split(" ")[0]
            assert hasattr(CoreProblem, name) or name in ("parameters", "opid", "_last_evaluation_failed"), name
