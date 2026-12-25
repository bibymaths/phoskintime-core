"""``phoskintime_core.backend``: the sbmlsim problem surface PhosKinTime calls, on invented problems: the same numbers
as the compiled module, the objective's rows, settings in sbmlsim's shape (stand-ins with the attribute structure of
sbmlsim 0.84.0's ``FitSettings``; sbmlsim itself is not imported), failed simulations as sbmlsim makes them, the
search scales, starts, fits, Fisher and Laplace with sbmlsim's arguments, SciPy's least squares on it (as
PhosKinTime's SciPy engine calls it)."""
from __future__ import annotations

import dataclasses
import enum
import json
import math
import pickle
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

import phoskintime_core
from phoskintime_core import _core, backend
from phoskintime_core.backend import FAILED_RESIDUAL, CoreProblem, Settings, load_core, sbmlsim_scales
from conftest import BLOWUP_DATA, TRUE, blowup_document, decay_document, hexes, x_of

X = x_of(0.6, 0.4, 1.8)


# --- stand-ins with the structure of sbmlsim 0.84.0's options (sbmlsim.fit.options, sbmlsim.model.tolerances) ------
class ResidualType(enum.Enum):
    ABSOLUTE = 1
    NORMALIZED = 2
    ABSOLUTE_TO_BASELINE = 3
    NORMALIZED_TO_BASELINE = 4


class ParameterScaleType(enum.Enum):
    LINEAR = 1
    LOG = 2
    LOG10 = 3


class LossFunctionType(enum.Enum):
    LINEAR = 1
    SOFT_L1 = 2
    CAUCHY = 3
    ARCTAN = 4


class WeightingCurvesType(enum.Enum):
    MAPPING = 1
    POINTS = 2


class WeightingPointsType(enum.Enum):
    NO_WEIGHTING = 1
    ERROR_WEIGHTING = 2


class CountWeightingType(enum.StrEnum):
    ROW = "row"
    SMALLEST = "smallest"


class DataAtChangeType(enum.StrEnum):
    BEFORE = "before"
    AFTER = "after"


class ObjectiveType(enum.StrEnum):
    LEAST_SQUARES = "least_squares"
    LIKELIHOOD = "likelihood"
    POSTERIOR = "posterior"


class SamplingType(enum.Enum):
    LOGUNIFORM = 1
    UNIFORM = 2
    LOGUNIFORM_LHS = 3
    UNIFORM_LHS = 4
    START = 5


@dataclasses.dataclass(frozen=True)
class AbsoluteTolerance:
    amount: float = 1e-10
    concentration: float = 1e-10
    other: float = 1e-10
    ids: Mapping[str, float] | tuple = ()
    relative: float | None = None
    scales: Mapping[str, float] | tuple = ()

    def __post_init__(self) -> None:
        for name in ("ids", "scales"):
            object.__setattr__(self, name, tuple(sorted(dict(getattr(self, name)).items())))

    @classmethod
    def of(cls, value: Any) -> "AbsoluteTolerance":
        return value if isinstance(value, AbsoluteTolerance) else cls(float(value), float(value), float(value))


@dataclasses.dataclass(frozen=True)
class FitSettings:
    """sbmlsim's ``FitSettings``: its fields, defaults and the normalization of its ``__post_init__``."""

    residual: ResidualType = ResidualType.ABSOLUTE
    parameter_scale: ParameterScaleType = ParameterScaleType.LOG10
    loss_function: LossFunctionType = LossFunctionType.LINEAR
    weighting_curves: Any = dataclasses.field(default_factory=tuple)
    weighting_points: WeightingPointsType = WeightingPointsType.NO_WEIGHTING
    relative_tolerance: float = 1e-6
    absolute_tolerance: Any = 1e-10
    initial_time_step: float = 0.0
    data_at_change: DataAtChangeType = DataAtChangeType.BEFORE
    objective: ObjectiveType = ObjectiveType.LEAST_SQUARES
    count_weighting: CountWeightingType = CountWeightingType.ROW
    error_model: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "objective", ObjectiveType(self.objective))
        object.__setattr__(self, "weighting_curves", tuple(self.weighting_curves))
        object.__setattr__(self, "absolute_tolerance", AbsoluteTolerance.of(self.absolute_tolerance))
        object.__setattr__(self, "data_at_change", DataAtChangeType(self.data_at_change))
        object.__setattr__(self, "count_weighting", CountWeightingType(self.count_weighting))


def from_petab_settings(**changes) -> FitSettings:
    """The settings sbmlsim's PEtab v2 reader gives a problem without its extension (priors: the posterior), changed
    as PhosKinTime changes them (``dataclasses.replace``)."""
    s = FitSettings(data_at_change=DataAtChangeType.AFTER, objective=ObjectiveType.POSTERIOR)
    return dataclasses.replace(s, **changes)


@dataclasses.dataclass
class ParameterSetLike:
    sid: str
    values: dict


@pytest.fixture()
def problem(decay_file) -> CoreProblem:
    p, s = load_core(decay_file)
    assert s is p.settings
    return p


@pytest.fixture()
def blowup() -> CoreProblem:
    return load_core(blowup_document(), from_petab_settings(relative_tolerance=1e-8, absolute_tolerance=1e-10))[0]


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
    assert hexes(CoreProblem(_core.Problem.from_json(json.dumps(decay_doc))).residuals(X)) == ref
    assert backend.load(decay_doc).n_x == 3
    with pytest.raises(_core.InputError):
        load_core(42)
    with pytest.raises(_core.InputError, match="scales is 'document' or 'sbmlsim'"):
        load_core(decay_doc, scales="petab")


def test_parameters_and_scales(problem):
    assert problem.opid == "decay" and problem.pids == ["k1", "k2", "s0"]
    assert problem.scales == ["log", "lin", "log10"]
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


def test_residual_rows_and_cost_follow_the_objective(problem, decay_doc):
    core = problem.core
    sim = problem.settings.simulation()
    full = core.residuals(X, **sim)
    e = core.evaluate(X, **sim)
    assert hexes(problem.residuals(X)) == hexes(full) and not problem._last_evaluation_failed
    assert hexes(problem.optimizer_jacobian(X)) == hexes(core.jacobian(X, **sim))
    # sbmlsim's cost is ½ Σ r² less its offset: the negative log-posterior, the core's nll
    assert float(problem.cost_least_square(X)).hex() == float(e["nll"]).hex()
    problem.initialize(from_petab_settings(objective=ObjectiveType.LIKELIHOOD, relative_tolerance=1e-8))
    assert problem.settings.objective == "likelihood"
    r = problem.residuals(X)
    assert len(r) == core.n_measurements and hexes(r) == hexes(full[: core.n_measurements])
    assert hexes(problem.optimizer_jacobian(X)) == hexes(core.jacobian(X, **sim)[: core.n_measurements])
    # the likelihood's cost: the data's terms of the nll, Σ ½ r² + ln σ + ½ ln 2π (+ ln y of a log observable)
    data = 0.0
    for m, ri in zip(decay_doc["measurements"], r):
        sigma, log = (0.05, False) if m["observable"] == "oa" else (0.1, True)
        data += 0.5 * ri * ri + math.log(sigma) + 0.5 * math.log(2 * math.pi) + (math.log(m["value"]) if log else 0.0)
    cost = problem.cost_least_square(X)
    assert cost == pytest.approx(data, rel=1e-13) and cost < e["nll"]
    # the likelihood fits the data alone (the problem without its priors)
    fitted = problem.fit(None)["starts"][0]
    assert fitted["converged"] and fitted["prior_cost"] == 0.0


def test_settings_of_sbmlsims_fit_settings(problem):
    s = Settings.of(from_petab_settings())
    assert (s.objective, s.relative_tolerance, s.absolute_tolerance, s.loss_function, s.residual, s.parameter_scale,
            s.data_at_change) == ("posterior", 1e-6, 1e-10, "linear", "absolute", "log10", "after")
    assert s.method == _core.default_options()["method"]
    # PhosKinTime: replace(settings, objective=..., relative_tolerance=float(rtol), absolute_tolerance=float(atol))
    t = from_petab_settings(objective=ObjectiveType.LIKELIHOOD, relative_tolerance=1e-9, absolute_tolerance=1e-12)
    assert isinstance(t.absolute_tolerance, AbsoluteTolerance)
    problem.initialize(t)
    assert problem.settings.objective == "likelihood" and problem.settings.absolute_tolerance == 1e-12
    assert hexes(problem.residuals(X)) == hexes(
        problem.core.residuals(X, rtol=1e-9, atol=1e-12)[: problem.core.n_measurements])
    # this module's own Settings take dataclasses.replace as well
    u = dataclasses.replace(Settings(), objective="likelihood", relative_tolerance=1e-9)
    assert Settings.of(u).relative_tolerance == 1e-9


@pytest.mark.parametrize("name, value", [
    ("objective", ObjectiveType.LEAST_SQUARES),
    ("loss_function", LossFunctionType.SOFT_L1),
    ("residual", ResidualType.NORMALIZED),
    ("weighting_curves", (WeightingCurvesType.MAPPING,)),
    ("weighting_points", WeightingPointsType.ERROR_WEIGHTING),
    ("count_weighting", CountWeightingType.SMALLEST),
    ("error_model", object()),
    ("initial_time_step", 1e-3),
    ("data_at_change", DataAtChangeType.BEFORE),
    ("absolute_tolerance", AbsoluteTolerance(1e-10, 1e-12, 1e-10)),
    ("absolute_tolerance", AbsoluteTolerance(ids={"A": 1e-14})),
    ("absolute_tolerance", AbsoluteTolerance(relative=1e-6)),
])
def test_a_setting_the_core_does_not_have_raises_by_name(problem, name, value):
    with pytest.raises(_core.UnsupportedError, match=f"unsupported: {name}"):
        problem.initialize(from_petab_settings(**{name: value}))


def test_failed_experiments_as_sbmlsim(blowup):
    good, bad = blowup.to_scale([0.1, 0.02]), blowup.to_scale([5.0, 0.02])
    with pytest.raises(_core.SolveFailedError):
        blowup.core.residuals(bad)
    rows_bad = [k for k, (c, _, _) in enumerate(BLOWUP_DATA) if c == "c_bad"]
    rows_ok = [k for k, (c, _, _) in enumerate(BLOWUP_DATA) if c == "c_ok"]
    r = blowup.residuals(bad)
    assert blowup._last_evaluation_failed and r.shape == (6,)
    assert r[rows_bad].tolist() == [FAILED_RESIDUAL] * 3
    # the experiment which did not fail: its residuals, from its simulation (another path of the core)
    ok = [e["condition"] for e in blowup.core.experiments].index("c_ok")
    (tr,) = blowup.core.simulate(bad, selections=["obsA"], experiments=[ok], **blowup.settings.simulation())
    at = dict(zip(tr["times"].tolist(), tr["values"][:, 0]))
    expect = [(BLOWUP_DATA[k][2] - at[BLOWUP_DATA[k][1]]) / 0.1 for k in rows_ok]
    assert hexes(r[rows_ok]) == hexes(expect)
    assert r[5] == (5.0 - 0.1) / 1.0  # the prior row
    assert blowup.cost_least_square(bad) == math.inf and blowup._last_evaluation_failed
    # a good point clears the flag; the jacobian does not change it (as sbmlsim's)
    assert np.isfinite(blowup.residuals(good)).all() and not blowup._last_evaluation_failed
    j = blowup.optimizer_jacobian(bad)
    assert not blowup._last_evaluation_failed and j.shape == (6, 2)
    assert (j[rows_bad] == 0.0).all() and j[5].tolist() == [1.0, 0.0]
    h = 1e-6
    for k in range(2):
        a, b = bad.copy(), bad.copy()
        a[k] += h
        b[k] -= h
        fd = (blowup.residuals(a) - blowup.residuals(b))[rows_ok] / (2 * h)
        np.testing.assert_allclose(j[rows_ok, k], fd, rtol=1e-5, atol=1e-8)


def test_the_rows_of_a_failed_evaluation_are_the_problems(blowup, problem):
    # where nothing fails, the per-experiment problems and the prior problem give the problem's rows bit for bit
    x = blowup.to_scale([0.3, -0.1])
    sim = blowup.settings.simulation()
    assert hexes(blowup._failed(x, jacobian=False)) == hexes(blowup.core.residuals(x, **sim))
    assert hexes(blowup._failed(x, jacobian=True)) == hexes(blowup.core.jacobian(x, **sim))
    # one experiment: every data row fails, the prior rows are the problem's
    problem.initialize(dataclasses.replace(Settings(), max_steps=2))
    r, j = problem.residuals(X), problem.optimizer_jacobian(X)
    full = problem.core.residuals(X, rtol=Settings().relative_tolerance, atol=Settings().absolute_tolerance)
    assert problem._last_evaluation_failed and (r[:12] == FAILED_RESIDUAL).all() and hexes(r[12:]) == hexes(full[12:])
    assert (j[:12] == 0.0).all() and hexes(j[12:]) == hexes(problem.core.jacobian(X)[12:])
    assert problem.cost_least_square(X) == math.inf
    with pytest.raises(_core.InputError):  # other errors raise
        problem.residuals(X[:2])


def test_a_residual_which_is_not_finite_fails_the_evaluation():
    doc = decay_document([1.0] * 12)
    doc["model"]["observables"][1]["math"] = ["-", "B", 0.5]  # log of a negative value before B reaches 0.5
    p = load_core(doc)[0]
    raw = p.core.residuals(X)
    assert np.isnan(raw).any()
    r = p.residuals(X)
    assert p._last_evaluation_failed and np.isfinite(r).all()
    assert hexes(r[np.isnan(raw)]) == hexes([FAILED_RESIDUAL] * int(np.isnan(raw).sum()))
    assert hexes(r[~np.isnan(raw)]) == hexes(raw[~np.isnan(raw)])
    assert p.cost_least_square(X) == math.inf and p._last_evaluation_failed


def test_scipy_continues_from_a_failed_start(blowup):
    least_squares = pytest.importorskip("scipy.optimize").least_squares
    lower, upper = (np.asarray(blowup.to_scale(b), dtype=float) for b in blowup.bounds)
    lsq = {"bounds": (lower, upper), "method": "trf", "ftol": 1e-10, "xtol": 1e-10, "gtol": 1e-10}
    ref = least_squares(blowup.residuals, blowup.to_scale([0.1, 0.0]), jac=blowup.optimizer_jacobian, **lsq)
    x0 = blowup.to_scale([5.0, 0.0])
    blowup.residuals(x0)
    assert blowup._last_evaluation_failed  # the start fails, with NaN SciPy would stop here
    r = least_squares(blowup.residuals, x0, jac=blowup.optimizer_jacobian, **lsq)
    assert r.status > 0 and np.isfinite(r.cost) and not blowup._last_evaluation_failed
    assert blowup.cost_least_square(r.x) == pytest.approx(blowup.cost_least_square(ref.x), rel=1e-8)


def test_sbmlsim_scales(decay_doc):
    doc = json.loads(json.dumps(decay_doc))
    doc["parameters"][0]["prior"] = {"type": "normal", "parameters": [1.0, 2.0]}  # on the linear value
    doc["parameters"][1]["prior"] = {"type": "parameterScaleNormal", "parameters": [0.25, 1.0]}  # k2: lin
    p = load_core(doc, scales="sbmlsim")[0]
    assert p.scales == ["log10", "log10", "log10"]  # every lower bound positive: sbmlsim's default log10
    assert sbmlsim_scales(doc)["parameters"][1]["prior"]["type"] == "normal"  # the same prior on the linear value
    ref = load_core(doc)[0]
    theta = [0.6, 0.4, 1.8]
    a, b = ref.evaluate(ref.to_scale(theta)), p.evaluate(p.to_scale(theta))
    for k in ("data_cost", "prior_cost", "nll"):
        assert b[k] == pytest.approx(a[k], rel=1e-12), k  # the same objective at the same parameters
    lo, hi = p.bounds
    assert hexes(p.to_scale(lo)) == hexes(p.core.bounds[0]) and lo.tolist() == ref.bounds[0].tolist()
    # a lower bound which is not positive: lin; the settings' scale for the others, recompiled by initialize
    doc["parameters"][1]["lower"] = 0.0
    p = load_core(doc, from_petab_settings(parameter_scale=ParameterScaleType.LOG), scales="sbmlsim")[0]
    assert p.scales == ["log", "lin", "log"]
    p.parameters[0].start_value = 0.9
    p.initialize(from_petab_settings(parameter_scale=ParameterScaleType.LINEAR))
    assert p.scales == ["lin", "lin", "lin"] and p.parameters[0].start_value == 0.9
    # the document's scales are the default of load_core: the settings' parameter_scale applies to no parameter
    q = load_core(doc, from_petab_settings(parameter_scale=ParameterScaleType.LINEAR))[0]
    assert q.scales == ["log", "lin", "log10"]
    # a prior on the scale of a parameter whose scale would change is refused by name
    with pytest.raises(_core.UnsupportedError, match="parameter 'k1': a parameterScaleNormal prior on the log scale"):
        load_core(decay_doc, scales="sbmlsim")


def test_load_petab_refuses_a_v1_table_without_scales(tmp_path):
    pytest.importorskip("yaml")
    (tmp_path / "problem.yaml").write_text("format_version: 1\nparameter_file: parameters.tsv\nproblems: []\n")
    (tmp_path / "parameters.tsv").write_text("parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
                                             "k1\t0.1\t10\t1\t1\nk2\t0.1\t10\t1\t0\n")
    with pytest.raises(_core.UnsupportedError, match="no parameterScale for the estimated parameters k1"):
        backend.load_petab(tmp_path, scales="document")


def test_start_values(problem):
    assert problem.start_values(3, sampling=SamplingType.START, seed=1).tolist() == [[0.5, 0.5, 2.5]] * 3
    with pytest.raises(_core.UnsupportedError, match="start sampling"):
        problem.start_values(3, sampling=SamplingType.LOGUNIFORM_LHS, seed=1)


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
    assert r.cost == pytest.approx(core["cost"], rel=1e-9)
    np.testing.assert_allclose(r.x, core["x"], rtol=1e-5, atol=1e-7)


def test_pickles_for_worker_processes(problem, blowup):
    for p in (problem, blowup):
        x = p.to_scale(p.start_values(1)[0])
        p.residuals(x)
        q = pickle.loads(pickle.dumps(p))
        assert hexes(q.residuals(x)) == hexes(p.residuals(x))
        assert q.settings == p.settings and q.pids == p.pids and q.scales == p.scales
    bad = blowup.to_scale([5.0, 0.02])
    assert hexes(pickle.loads(pickle.dumps(blowup)).residuals(bad)) == hexes(blowup.residuals(bad))


def test_surface_table_names_real_methods():
    for call, status in backend.SBMLSIM_SURFACE.items():
        assert status.startswith(("covered", "replaced", "gap")), call
        if call.startswith("problem.") and status.startswith("covered"):
            name = call.split(".")[1].split("(")[0].split("[")[0].split(" ")[0]
            assert hasattr(CoreProblem, name) or name in ("parameters", "opid", "_last_evaluation_failed"), name
