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
import sys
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
LN10 = math.log(10.0)


#: The sbmlsim-compat scales (``scales="sbmlsim"``) take sbmlsim's x from the platform's log; the tables below were
#: measured on Linux (glibc), whose log is an ulp from the core's libm at some bounds. macOS and Windows have another
#: log, so the tests that rest on those tables run on Linux only (owner 2026-12-30; docs/INTEGRATION.md).
GLIBC_ONLY = pytest.mark.skipif(sys.platform != "linux", reason="reference values measured with glibc's log (Linux)")


def sbmlsim_sign(rows: np.ndarray, n: int) -> np.ndarray:
    """The core's residual (or Jacobian) rows in sbmlsim's sign: the first ``n`` (the measurements') negated."""
    out = np.array(rows, dtype=float)
    out[:n] *= -1.0
    return out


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


class OptimizationAlgorithmType(enum.Enum):
    LEAST_SQUARE = 1
    DIFFERENTIAL_EVOLUTION = 2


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
    assert [v.tolist() for v in problem.start_values(2, sampling=SamplingType.START)] == [[0.7, 0.5, 2.5]] * 2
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
    n = core.n_measurements
    e = core.evaluate(X, **sim)
    assert hexes(problem.residuals(X)) == hexes(sbmlsim_sign(full, n)) and not problem._last_evaluation_failed
    assert hexes(problem.optimizer_jacobian(X)) == hexes(sbmlsim_sign(core.jacobian(X, **sim), n))
    # sbmlsim's cost is ½ Σ r² less its offset: the negative log-posterior, the core's nll
    assert float(problem.cost_least_square(X)).hex() == float(e["nll"]).hex()
    problem.initialize(from_petab_settings(objective=ObjectiveType.LIKELIHOOD, relative_tolerance=1e-8))
    assert problem.settings.objective == "likelihood"
    r = problem.residuals(X)
    assert len(r) == n and hexes(r) == hexes(-full[:n])
    assert hexes(problem.optimizer_jacobian(X)) == hexes(-core.jacobian(X, **sim)[:n])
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
        -problem.core.residuals(X, rtol=1e-9, atol=1e-12)[: problem.core.n_measurements])
    # this module's own Settings take dataclasses.replace as well
    u = dataclasses.replace(Settings(), objective="likelihood", relative_tolerance=1e-9)
    assert Settings.of(u).relative_tolerance == 1e-9


@pytest.mark.parametrize("name, value", [
    ("objective", ObjectiveType.LEAST_SQUARES),
    ("loss_function", LossFunctionType.SOFT_L1),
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
    expect = [(at[BLOWUP_DATA[k][1]] - BLOWUP_DATA[k][2]) / 0.1 for k in rows_ok]  # sbmlsim's sign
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
    n = blowup.core.n_measurements
    assert hexes(blowup._failed(x, jacobian=False)) == hexes(sbmlsim_sign(blowup.core.residuals(x, **sim), n))
    assert hexes(blowup._failed(x, jacobian=True)) == hexes(sbmlsim_sign(blowup.core.jacobian(x, **sim), n))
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
    assert hexes(r[~np.isnan(raw)]) == hexes(sbmlsim_sign(raw, p.core.n_measurements)[~np.isnan(raw)])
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
    # k1's parameterScaleNormal prior on ln: PEtab v2's log-normal density, the core's logNormal
    # (test_sbmlsim_reads_log_scale_priors_...)
    q = sbmlsim_scales(decay_doc)["parameters"][0]
    assert q["scale"] == "log10" and q["prior"] == {"type": "logNormal", "parameters": [-0.2, 2.0]}


def test_measurement_rows_have_sbmlsims_sign(problem, decay_doc):
    sim = problem.settings.simulation()
    n = problem.core.n_measurements
    raw, r = problem.core.residuals(X, **sim), problem.residuals(X)
    assert hexes(r[:n]) == hexes(-raw[:n]) and hexes(r[n:]) == hexes(raw[n:])  # the prior rows are the core's
    # prediction minus data over the noise (oa: lin, noise 0.05), from the simulation (another path of the core)
    (tr,) = problem.core.simulate(X, selections=["oa"], **sim)
    at = dict(zip(tr["times"].tolist(), tr["values"][:, 0]))
    rows = [k for k, m in enumerate(decay_doc["measurements"]) if m["observable"] == "oa"]
    meas = decay_doc["measurements"]
    assert hexes(r[rows]) == hexes([(at[meas[k]["time"]] - meas[k]["value"]) / 0.05 for k in rows])
    # the Jacobian in the same sign: central differences of the residuals
    j, h = problem.optimizer_jacobian(X), 1e-6
    for k in range(3):
        a, b = X.copy(), X.copy()
        a[k] += h
        b[k] -= h
        np.testing.assert_allclose(j[:, k], (problem.residuals(a) - problem.residuals(b)) / (2 * h), rtol=1e-5,
                                   atol=1e-7)


def _with_k1(decay_doc: dict, scale: str, mu: float, sd: float) -> dict:
    doc = json.loads(json.dumps(decay_doc))
    doc["parameters"][0].update(scale=scale, prior={"type": "parameterScaleNormal", "parameters": [mu, sd]})
    return doc


@pytest.mark.parametrize("v1_scale, mu, sd", [("log", -0.2, 2.0), ("log10", -0.5, 0.3)])
@pytest.mark.parametrize("setting", [ParameterScaleType.LOG10, ParameterScaleType.LOG])
def test_sbmlsim_reads_log_scale_priors_as_petab_v2(decay_doc, v1_scale, mu, sd, setting):
    """A parameterScaleNormal prior of a log-scale parameter is, in PEtab v2 and sbmlsim (petab1to2), the log-normal
    density of θ: ln θ ~ N(m, d) (m, d = μ, σ times ln 10 for log10) with its 1/θ. The core's logNormal after
    sbmlsim_scales gives exactly that, which is also PEtab v1's density as petab 0.11 has it (of the linear value):
    the same nll on another scale, and the MAP is the log-normal's mode in both."""
    doc = _with_k1(decay_doc, v1_scale, mu, sd)
    f = LN10 if v1_scale == "log10" else 1.0
    m, d = mu * f, sd * f
    s = LN10 if setting is ParameterScaleType.LOG10 else 1.0
    settings = from_petab_settings(parameter_scale=setting)
    p, ref = load_core(doc, settings, scales="sbmlsim")[0], load_core(doc, settings)[0]
    assert p.scales[0] == ("log10" if s == LN10 else "log") and ref.scales[0] == v1_scale
    for theta in ([0.6, 0.4, 1.8], [0.05, 0.9, 3.0], [3.0, 0.2, 0.5]):
        lhs = p.cost_least_square(p.to_scale(theta))
        rhs = ref.cost_least_square(ref.to_scale(theta))
        assert lhs == pytest.approx(rhs, rel=1e-12, abs=1e-12), theta
    # the prior alone (k1 estimated, no measurements): its MAP is the log-normal's mode exp(m - d²) in both modes
    only = json.loads(json.dumps(doc))
    only["measurements"] = []
    for q in only["parameters"][1:]:
        q["estimate"] = False
    for scales, mode in (("sbmlsim", math.exp(m - d * d)), ("document", math.exp(m - d * d))):
        fit = load_core(only, settings, scales=scales)[0].fit(None, ftol=1e-14, xtol=1e-14, gtol=1e-14)["starts"][0]
        assert fit["converged"] and fit["values"]["k1"] == pytest.approx(mode, rel=1e-10), scales


def test_sbmlsim_refuses_priors_the_core_cannot_give(decay_doc):
    doc = json.loads(json.dumps(decay_doc))
    doc["parameters"][2]["prior"] = {"type": "parameterScaleUniform", "parameters": [-1.0, 1.0]}  # s0, log10
    with pytest.raises(_core.UnsupportedError, match="parameter 's0': a parameterScaleUniform prior on the log10 "
                                                     "scale is a log-uniform density"):
        load_core(doc, scales="sbmlsim")
    assert load_core(doc)[0].scales[2] == "log10"  # PEtab v1's uniform density on the scale: the document's mode
    with pytest.raises(_core.UnsupportedError, match="parameter 'k1': a parameterScaleNormal prior on the log scale "
                                                     "is a log-normal density .* on the lin scale"):
        load_core(decay_doc, from_petab_settings(parameter_scale=ParameterScaleType.LINEAR), scales="sbmlsim")
    doc = json.loads(json.dumps(decay_doc))
    doc["prior_correlation"] = [["k1", "k2", 0.3]]
    with pytest.raises(_core.UnsupportedError, match="parameter 'k1': .* in a prior_correlation"):
        load_core(doc, scales="sbmlsim")


#: sbmlsim 0.84.0's MAP of k in the problem of write_petab_v1 (PEtab v2 conversion, posterior, parameter_scale
#: LOG10, rtol 1e-12, atol 1e-14), measured outside the tests (sbmlsim is not imported here)
SBMLSIM_MAP_K = 0.4819227077744843


def write_petab_v1(d, prior: str = "parameterScaleNormal", pars: str = "-1.0;0.5") -> None:
    """An invented PEtab v1 problem as PhosKinTime writes its parameters (log scale, a parameterScaleNormal prior
    on ln θ): A' = -k A, A(0) = 2, oA = A with noise 0.1, three measurements."""
    libsbml = pytest.importorskip("libsbml")
    pytest.importorskip("yaml")
    d.mkdir(parents=True, exist_ok=True)
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId("m")
    c = m.createCompartment()
    c.setId("c"), c.setSize(1), c.setConstant(True)
    a = m.createSpecies()
    a.setId("A"), a.setCompartment("c"), a.setInitialAmount(2.0), a.setHasOnlySubstanceUnits(True)
    a.setBoundaryCondition(False), a.setConstant(False)
    k = m.createParameter()
    k.setId("k"), k.setValue(0.5), k.setConstant(True)
    r = m.createReaction()
    r.setId("r"), r.setReversible(False), r.setFast(False)
    x = r.createReactant()
    x.setSpecies("A"), x.setStoichiometry(1), x.setConstant(True)
    r.createKineticLaw().setMath(libsbml.parseL3Formula("k*A"))
    libsbml.writeSBMLToFile(doc, str(d / "model.xml"))
    (d / "observables.tsv").write_text("observableId\tobservableFormula\tnoiseFormula\noA\tA\t0.1\n")
    (d / "conditions.tsv").write_text("conditionId\nc0\n")
    (d / "measurements.tsv").write_text("observableId\tsimulationConditionId\ttime\tmeasurement\n"
                                        "oA\tc0\t0.5\t1.5\noA\tc0\t1\t1.2\noA\tc0\t2\t0.8\n")
    (d / "parameters.tsv").write_text(
        "parameterId\tparameterScale\tlowerBound\tupperBound\tnominalValue\testimate\tobjectivePriorType\t"
        f"objectivePriorParameters\nk\tlog\t0.001\t100\t0.5\t1\t{prior}\t{pars}\n")
    (d / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n")


def test_load_petab_takes_phoskintimes_log_parameters_with_their_priors(tmp_path):
    """PhosKinTime's export (log_parameters=False): a log-scale parameter with a parameterScaleNormal prior. The
    default load_petab (scales="sbmlsim", sbmlsim's default LOG10) searches it on log10 with the log-normal prior
    of PEtab v2, as sbmlsim does: cost and MAP as sbmlsim's, the cost that of PEtab v1 (petab 0.11's density of θ)."""
    write_petab_v1(tmp_path)
    p, s = backend.load_petab(tmp_path)
    assert p.scales == ["log10"] and s.parameter_scale == "log10"
    settings = from_petab_settings(relative_tolerance=1e-12, absolute_tolerance=1e-14)
    p = backend.load_petab(tmp_path, settings)[0]
    ref = backend.load_petab(tmp_path, settings, scales="document")[0]  # PEtab v1: ln θ normal, a density of θ
    assert ref.scales == ["log"]
    for theta in (0.2, 0.5, 0.9):
        assert p.cost_least_square(p.to_scale([theta])) == pytest.approx(
            ref.cost_least_square(ref.to_scale([theta])), rel=1e-12)
    fit = p.fit(None, ftol=1e-14, xtol=1e-14, gtol=1e-14)["starts"][0]
    assert fit["converged"] and fit["values"]["k"] == pytest.approx(SBMLSIM_MAP_K, rel=1e-8)
    write_petab_v1(tmp_path / "u", "parameterScaleUniform", "-5;2")
    with pytest.raises(_core.UnsupportedError, match="parameter 'k': a parameterScaleUniform prior on the log scale"):
        backend.load_petab(tmp_path / "u")


def test_settings_of_reads_no_other_type_and_no_unknown_field(problem):
    assert Settings.of(None) == Settings()
    mine = Settings(objective="likelihood")
    assert Settings.of(mine) == mine
    with pytest.raises(TypeError, match=r"not dict \(with 'loss_functon', 'rtol', which are not settings\)"):
        Settings.of({"loss_functon": "cauchy", "rtol": 1e-3, "objective": "likelihood"})
    with pytest.raises(TypeError, match="not dict; dataclasses.replace"):
        Settings.of({"objective": "likelihood"})
    with pytest.raises(TypeError, match=r"not O \(with 'loss', 'rtol', which are not settings\)"):
        Settings.of(type("O", (), {"rtol": 1e-3, "loss": "cauchy"})())

    @dataclasses.dataclass(frozen=True)
    class Newer(FitSettings):
        relative_tolarence: float = 1e-3

    with pytest.raises(_core.UnsupportedError, match="Newer field\\(s\\) 'relative_tolarence': not settings"):
        problem.initialize(Newer())


def test_load_petab_refuses_a_v1_table_without_scales(tmp_path):
    pytest.importorskip("yaml")
    (tmp_path / "problem.yaml").write_text("format_version: 1\nparameter_file: parameters.tsv\nproblems: []\n")
    (tmp_path / "parameters.tsv").write_text("parameterId\tlowerBound\tupperBound\tnominalValue\testimate\n"
                                             "k1\t0.1\t10\t1\t1\nk2\t0.1\t10\t1\t0\n")
    with pytest.raises(_core.UnsupportedError, match="no parameterScale for the estimated parameters k1"):
        backend.load_petab(tmp_path, scales="document")


def test_start_values_as_sbmlsims_signature(problem):
    """sbmlsim's start_values(size, algorithm=LEAST_SQUARE, sampling=LOGUNIFORM_LHS, seed=None): START is every run
    at the start values, another algorithm None per run; the random designs (the core's own streams) are inside the
    bounds and repeat with their seed."""
    starts = problem.start_values(3, OptimizationAlgorithmType.LEAST_SQUARE, SamplingType.START, seed=1)
    assert isinstance(starts, list) and [v.tolist() for v in starts] == [[0.5, 0.5, 2.5]] * 3
    assert [v.tolist() for v in problem.start_values(2, sampling=SamplingType.START)] == [[0.5, 0.5, 2.5]] * 2
    assert problem.start_values(3, OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION) == [None] * 3
    lower, upper = problem.bounds
    for sampling in (SamplingType.LOGUNIFORM_LHS, SamplingType.LOGUNIFORM, SamplingType.UNIFORM,
                     SamplingType.UNIFORM_LHS):
        a, b = (np.array(problem.start_values(20, sampling=sampling, seed=7)) for _ in range(2))
        assert a.shape == (20, 3) and a.tobytes() == b.tobytes()
        assert (a >= lower).all() and (a <= upper).all()
    assert np.array(problem.start_values(20, seed=7)).tobytes() == np.array(
        problem.start_values(20, sampling=SamplingType.LOGUNIFORM_LHS, seed=7)).tobytes()
    assert len(problem.start_values(3)) == 3  # no seed: one is drawn, as sbmlsim
    with pytest.raises(_core.InputError, match="the sampling is the third argument"):
        problem.start_values(3, SamplingType.START)  # positional: the second argument is the algorithm
    with pytest.raises(ValueError, match="non-negative integer"):
        problem.start_values(3, sampling=SamplingType.START, seed=-1)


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
    lik = backend.posterior_laplace(problem, None, ps)  # sbmlsim's: the data's curvature alone
    data = problem._data_problem().laplace(problem.x_of(ps), **problem.settings.simulation())
    assert hexes(lik.standard_deviations) == hexes(data["sd"]) and lik.document["objective"] == "likelihood"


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
        x = p.to_scale(p.start_values(1, sampling=SamplingType.START)[0])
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


# --- third review: matching sbmlsim 0.84.0 on invented problems ----------------------------------------------------
#: sbmlsim 0.84.0 on the problem of one_state_document() (its PEtab v1 form converted to v2, posterior, LOG10,
#: rtol 1e-12, atol 1e-14), measured outside the tests: cost and its three data rows per k
SBMLSIM_ONE_STATE = {
    0.2: (21.811493762700678, [3.006490451554038, 4.2116849192641155, 5.140936396496825]),
    0.5: (-3.9952109603879364, [0.49832995916845313, 0.009911576551056012, -0.7881011959405404]),
    0.9: (19.36639025071952, [-2.311040640793691, -3.9495155187598785, -4.759484980762108]),
    100.0: (280.01588748704444, [-15.00000000000001, -11.999999999999998, -8.0]),  # at the upper bound
    0.001: (168.0737018184465, [4.890301946146868, 7.781205575420582, 11.564804700966404]),  # at the lower bound
}
#: outside the bounds: sbmlsim's evaluation fails (cost inf, prior row 1e3, its Jacobian row NaN); the data rows
SBMLSIM_OUTSIDE = {150.0: [-15.0, -11.999999999999998, -8.0], 0.0005: [4.895275143258422, 7.791098651272665,
                                                                       11.584379291331006]}


def one_state_document(scale: str = "log", lower: float = 1e-3, upper: float = 100.0, nominal: float = 0.5,
                       prior: dict | None = None) -> dict:
    """An invented problem (the third review's): A' = -(k + k2) A, A(0) = 2, oA = A with noise 0.1, three
    measurements; k estimated (default: log, [1e-3, 100], parameterScaleNormal(-1, 0.5), PhosKinTime's pattern),
    k2 fixed at 0.01."""
    model = {
        "format": "phoskintime-core-model/1", "id": "one", "source": {"invented": "python/tests"},
        "constants": [{"id": "k", "value": 0.5}, {"id": "k2", "value": 0.01}], "discrete": [],
        "states": [{"id": "A", "initial": 2.0}], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": "r", "rate": ["*", ["+", "k", "k2"], "A"], "stoichiometry": [["A", -1]]}],
        "rate_rules": [], "events": [],
        "observables": [{"id": "oA", "math": "A", "transformation": "lin", "noise": 0.1, "distribution": "normal"}],
        "breakpoints": [],
    }
    prior = {"type": "parameterScaleNormal", "parameters": [-1.0, 0.5]} if prior is None else prior
    params = [
        {"id": "k", "scale": scale, "lower": lower, "upper": upper, "nominal": nominal, "estimate": True,
         "prior": prior, "init_prior": None},
        {"id": "k2", "scale": "lin", "lower": 0.0, "upper": 1.0, "nominal": 0.01, "estimate": False, "prior": None,
         "init_prior": None},
    ]
    meas = [{"observable": "oA", "time": t, "value": y} for t, y in ((0.5, 1.5), (1.0, 1.2), (2.0, 0.8))]
    return {"format": "phoskintime-core-problem/1", "source": {"invented": "python/tests"}, "model": model,
            "parameters": params, "measurements": meas, "t0": 0.0}


TIGHT = from_petab_settings(relative_tolerance=1e-12, absolute_tolerance=1e-14)


def test_cost_rows_and_bounds_as_sbmlsims_measured():
    """The PhosKinTime pattern against sbmlsim's measured numbers: the data rows (sbmlsim's sign), the cost (the
    core's log-normal prior truncated at the bounds is sbmlsim's), and x outside the bounds failing as sbmlsim's."""
    p = load_core(one_state_document(), TIGHT, scales="sbmlsim")[0]
    for k, (cost, rows) in SBMLSIM_ONE_STATE.items():
        x = p.to_scale([k])
        r = p.residuals(x)
        assert not p._last_evaluation_failed and np.isfinite(p.optimizer_jacobian(x)).all(), k
        np.testing.assert_allclose(r[:3], rows, rtol=1e-8, atol=1e-9)
        assert p.cost_least_square(x) == pytest.approx(cost, rel=1e-9), k
    for k, rows in SBMLSIM_OUTSIDE.items():
        x = p.to_scale([k])
        r, j = p.residuals(x), p.optimizer_jacobian(x)
        assert p._last_evaluation_failed and r[3] == FAILED_RESIDUAL, k  # the prior row, as sbmlsim's
        np.testing.assert_allclose(r[:3], rows, rtol=1e-8, atol=1e-9)
        assert np.isnan(j[3]).all() and np.isfinite(j[:3]).all()
        assert p.cost_least_square(x) == math.inf and p._last_evaluation_failed
    # the likelihood has no prior: no bounds there (as sbmlsim's, whose likelihood reads no priors)
    q = load_core(one_state_document(), dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD),
                  scales="sbmlsim")[0]
    assert math.isfinite(q.cost_least_square(q.to_scale([150.0]))) and not q._last_evaluation_failed


#: sbmlsim 0.84.0's posterior cost at k = 0.5 of one_state_document with a uniform prior on [0, 5] (k on lin,
#: [0, 5]); the same with uniform(-1, 10) (PEtab v2 truncates it at the bounds)
SBMLSIM_UNIFORM_AT_05 = -2.106734525635261


def test_a_uniform_prior_must_contain_the_bounds():
    unif = lambda a, b: one_state_document("lin", 0.0, 5.0, prior={"type": "uniform", "parameters": [a, b]})  # noqa
    for a, b in ((0.3, 0.9), (0.6, 0.9), (2.0, 3.0), (0.0, 4.9), (0.1, 5.0)):
        for scales in ("document", "sbmlsim"):
            with pytest.raises(_core.UnsupportedError, match=rf"parameter 'k': a uniform prior on \[{a!r}, {b!r}\], "
                                                             r"which does not contain its bounds \[0.0, 5.0\]"):
                load_core(unif(a, b), TIGHT, scales=scales)
    # at the bounds (PhosKinTime's exports) and wider: taken; the core's uniform is clipped to the bounds, as sbmlsim's
    for a, b in ((0.0, 5.0), (-1.0, 10.0)):
        p = load_core(unif(a, b), TIGHT, scales="sbmlsim")[0]
        assert p.cost_least_square(p.to_scale([0.5])) == pytest.approx(SBMLSIM_UNIFORM_AT_05, rel=1e-9)
    # parameterScaleUniform on the scale (document mode, PEtab v1): its interval against the bounds on that scale
    doc = one_state_document("log10", 0.1, 10.0, prior={"type": "parameterScaleUniform", "parameters": [-1.0, 1.0]})
    assert load_core(doc)[0].scales == ["log10"]
    doc["parameters"][0]["prior"]["parameters"] = [-0.5, 1.0]
    with pytest.raises(_core.UnsupportedError, match="a parameterScaleUniform prior on \\[-0.5, 1.0\\], which does not"):
        load_core(doc)


def test_prior_correlation_given_is_the_documents(decay_doc):
    with_doc = dict(json.loads(json.dumps(decay_doc)), prior_correlation=[["k1", "k2", 0.5]])
    a, c = CoreProblem(decay_doc), CoreProblem(with_doc)
    b = CoreProblem(decay_doc, prior_correlation=[("k1", "k2", 0.5)])
    assert b.prior_correlation == [("k1", "k2", 0.5)] == c.prior_correlation
    assert float(b.cost_least_square(X)).hex() == float(c.cost_least_square(X)).hex()
    assert b.cost_least_square(X) != a.cost_least_square(X)
    assert hexes(b.residuals(X)) == hexes(c.residuals(X)) and len(b.residuals(X)) == len(a.residuals(X))
    b2 = CoreProblem(_core.Problem.from_json(json.dumps(decay_doc)), prior_correlation=[("k1", "k2", 0.5)])
    assert float(b2.cost_least_square(X)).hex() == float(c.cost_least_square(X)).hex()  # a compiled one: recompiled
    assert CoreProblem(with_doc, prior_correlation=[("k1", "k2", 0.5)]).prior_correlation == [("k1", "k2", 0.5)]
    with pytest.raises(_core.InputError, match="differs from the problem document's"):
        CoreProblem(with_doc, prior_correlation=[("k1", "k2", 0.4)])
    # the argument meets the refusal of a correlated converted prior (k1: ln, parameterScaleNormal)
    with pytest.raises(_core.UnsupportedError, match="parameter 'k1': .* in a prior_correlation"):
        CoreProblem(decay_doc, prior_correlation=[("k1", "k2", 0.5)], scales="sbmlsim")


def rank_document() -> dict:
    """An invented problem (the third review's) whose second parameter the data hardly see: A' = -k A, A(0) = 2,
    oA = A + 1e-6 off (noise 0.1); k lin [0, 5] normal(0.5, 1), off lin [-1e4, 1e4] normal(0, 1000)."""
    doc = one_state_document("lin", 0.0, 5.0, prior={"type": "normal", "parameters": [0.5, 1.0]})
    doc["model"]["constants"] = [{"id": "k", "value": 0.5}, {"id": "off", "value": 0.0}]
    doc["model"]["reactions"][0]["rate"] = ["*", "k", "A"]
    doc["model"]["observables"][0]["math"] = ["+", "A", ["*", 1e-6, "off"]]
    doc["parameters"][1] = {"id": "off", "scale": "lin", "lower": -1e4, "upper": 1e4, "nominal": 0.0,
                            "estimate": True, "prior": {"type": "normal", "parameters": [0.0, 1000.0]},
                            "init_prior": None}
    return doc


#: sbmlsim 0.84.0's posterior_laplace of rank_document at k = 0.48, off = 0 (PEtab v2, posterior, rtol 1e-12):
#: refused at its default and at 1e-8 ("do not constrain 1 direction(s) ..., of [['off']]"), this covariance at
#: 1e-9, 1e-10 and 1e-12. Its off-off entry is not the exact one: the inverse of this covariance minus sbmlsim's
#: Fisher matrix, its prior Hessian by central differences, is 1.0658e-6 for off, where normal(0, 1000) has 1e-6
#: (and 1 + 8e-8 for k, where it is 1).
SBMLSIM_RANK_COVARIANCE = [[0.002219812869807381, 0.7391646412326813], [0.7391646412326813, 938232.889281166]]


def test_laplace_rank_test_is_sbmlsims():
    p = load_core(rank_document(), TIGHT, scales="sbmlsim")[0]
    assert p.scales == ["lin", "lin"]
    ps = {"k": 0.48, "off": 0.0}
    for kw in ({}, {"rank_tolerance": 1e-8}):
        with pytest.raises(backend.UnconstrainedError) as err:
            backend.posterior_laplace(p, TIGHT, ps, **kw)
        assert isinstance(err.value, ValueError) and isinstance(err.value, _core.InputError)
        assert str(err.value) == (
            "'one': the data and the priors do not constrain 1 direction(s) of the parameters, of [['off']]; the "
            "posterior is the uniform prior of the bounds there, which the Laplace approximation cannot describe. "
            "Give these parameters priors and fit the objective 'posterior', or see the profile likelihood.")
    lap = p.core.laplace(p.x_of(ps), **p.settings.simulation())
    exact = np.linalg.inv(lap["precision"])  # the data's J'J and the priors' exact Hessian diag(1, 1e-6)
    np.testing.assert_allclose(np.diag(lap["precision"] - lap["fisher"]), [1.0, 1e-6], rtol=1e-12)
    for tol in (1e-9, 1e-10, 1e-12):
        post = backend.posterior_laplace(p, TIGHT, ps, rank_tolerance=tol)
        np.testing.assert_allclose(post.covariance, exact, rtol=1e-10)
        assert post.covariance[0, 0] == pytest.approx(SBMLSIM_RANK_COVARIANCE[0][0], rel=1e-4)
        assert post.covariance[1, 1] == pytest.approx(1 / (1e-6 + 3e-10), rel=1e-3)  # sbmlsim's: 6.2 % lower
        assert post.problems == []
    # the core's own test equilibrates the precision and would have taken it at 1e-8
    assert p.core.laplace(p.x_of(ps), rank_tolerance=1e-8, **p.settings.simulation())["rank"] == 2
    # sbmlsim's test on matrices of known spectrum (sbmlsim-core's stats_posterior_laplace, measured)
    rot = np.array([[math.cos(0.3), -math.sin(0.3)], [math.sin(0.3), math.cos(0.3)]])
    cases = [(np.diag([1.0, 1e-8]), [["b"]]), (np.diag([1.0, 1.0000001e-8]), []), (np.diag([1e10, 1.0]), [["b"]]),
             (np.diag([1.0, -0.5]), [["b"]]), (np.diag([1.0, 1e-10, 1e-11, 2.0]), [["c"], ["b"]]),
             (rot @ np.diag([1.0, 1e-9]) @ rot.T, [["b", "a"]])]
    for m, named in cases:
        assert backend._unconstrained(m, ["a", "b", "c", "d"][: len(m)], 1e-8) == named


def test_settings_are_frozen(problem):
    with pytest.raises(dataclasses.FrozenInstanceError):
        problem.settings.objective = "likelihood"
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().relative_tolerence = 1e-3
    problem.initialize(dataclasses.replace(problem.settings, objective="likelihood"))
    assert len(problem.residuals(X)) == problem.core.n_measurements


def test_other_parameter_scale_priors_are_named():
    for scale in ("log10", "lin"):
        doc = one_state_document(scale, prior={"type": "parameterScaleLaplace", "parameters": [0.0, 1.0]})
        with pytest.raises(_core.UnsupportedError, match="objective prior parameterScaleLaplace") as err:
            load_core(doc, scales="sbmlsim")
        assert "log-uniform" not in str(err.value)


def test_start_values_are_clipped_into_the_bounds_as_sbmlsims_reader(caplog):
    for nominal, start in ((500.0, 100.0), (1e-5, 1e-3), (0.5, 0.5)):
        for scales in ("document", "sbmlsim"):
            caplog.clear()
            with caplog.at_level("WARNING", logger="phoskintime_core.backend"):
                p = load_core(one_state_document(nominal=nominal), scales=scales)[0]
            assert p.parameters[0].start_value == start
            assert p.start_values(1, sampling=SamplingType.START)[0].tolist() == [start]
            warned = [r.getMessage() for r in caplog.records]
            assert warned == ([] if nominal == start else [
                f"The nominal value '{nominal}' of the parameter 'k' is outside of its bounds [0.001, 100.0], the fit "
                f"starts at '{start}'."])
    p = load_core(one_state_document(nominal=500.0))[0]
    p.parameters[0].start_value = 50.0
    p.initialize(Settings(parameter_scale="log"))  # a start value set by hand is kept
    assert p.parameters[0].start_value == 50.0


def test_masked_arrays_are_refused(problem):
    masked = np.ma.array(X, mask=[False, True, False])
    for call in (lambda: problem.residuals(masked), lambda: problem.optimizer_jacobian(masked),
                 lambda: problem.cost_least_square(masked), lambda: problem.core.residuals(masked),
                 lambda: problem.to_scale(np.ma.array([0.6, 0.4, 1.8], mask=[0, 0, 1])),
                 lambda: problem.fit(np.ma.array([[0.5, 0.5, 2.5]], mask=[[0, 1, 0]]))):
        with pytest.raises(TypeError, match="masked array"):
            call()
    assert np.isfinite(problem.residuals(np.ma.array(X).filled())).all()


# --- fourth review: sbmlsim 0.84.0's values at the bounds, its Laplace checks -----------------------------------------
#: sbmlsim 0.84.0 on one_state_document("log", exp(ln a), exp(ln b), prior uniform(a, b)) (PhosKinTime's flat-prior
#: pattern), PEtab v2, posterior, rtol 1e-12, atol 1e-14, measured outside the tests: per (a, b, parameter_scale),
#: the bounds on x's scale and, at x, (the prior row, its Jacobian, the cost, the three data rows)
SBMLSIM_UNIFORM_EDGES = {
    (0.05, 3.0, "LOG10"): ((-1.301029995663981, 0.4771212547196625), {
        0.4771212547196625: (1000.0, 998221.3459187623, 500143.3705724533,
                             [-10.559654122751516, -11.014166424488254, -7.951406608068159]),
        0.47712125471966244: (1.7786540812376803, 0.0, 144.9523776235675,
                              [-10.559654122747535, -11.014166424486342, -7.951406608067942]),
        -1.301029995663981: (1.7786540812376803, 0.0, 77.42901376197028,
                             [4.408910670899948, 6.835290671568588, 9.738408734139547])}),
    (0.3, 30.0, "LOG"): ((-1.2039728043259361, 3.4011973816621555), {
        3.4011973816621555: (1000.0, 293193.89960571314, 500211.8489690076,
                             [-14.999993912467062, -11.99999999999811, -7.9999999999999964]),
        3.401197381662155: (2.7896763417316546, 0.0, 215.74011605344225,
                            [-14.999993912467062, -11.999999999998105, -8.0])}),
    (0.003, 0.4, "LOG10"): ((-2.522878745280338, -0.3979400086720376), {
        -2.522878745280338: (1000.0, -395976.2243305882, 500102.2247290819,
                             [4.870421586027103, 7.741682700320021, 11.486701792116607]),
        -2.5228787452803374: (1.0, 0.0, 102.72472908188095, [4.8704215860271045, 7.741682700320025, 11.486701792116609]),
        -0.3979400086720376: (1.0, 0.0, -3.101688967658191, [1.2929463280760745, 1.2730050029108253, 0.8086330906463923])}),
    (0.001, 100.0, "LOG10"): ((-3.0, 2.0), {  # no point of density 0: no row in the backend
        2.0: (3.195359192935308, -0.0, 216.9542205065701, [-15.00000000000001, -11.999999999999998, -8.0]),
        -3.0: (3.195359192935308, 0.0, 109.55768105803935, [4.890301946146868, 7.781205575420584, 11.564804700966402])}),
}


def flat_prior_document(a: float, b: float, scale: str = "log", **kw) -> dict:
    """PhosKinTime's flat prior: uniform(a, b), the bounds written as exp(ln a), exp(ln b)."""
    return one_state_document(scale, math.exp(math.log(a)) if a > 0 else a, math.exp(math.log(b)),
                              prior={"type": "uniform", "parameters": [a, b]}, **kw)


def test_uniform_prior_at_a_bound_is_sbmlsims():
    """sbmlsim reads the value as clip(from_scale(x), lower, upper) against [a, b]: at a bound a few ulps outside
    [a, b] its density is 0 (prior row 1e3, cost about 5e5 higher, no failure); the backend gives its values there
    (a row after the core's; the core's uniform is clipped to the bounds, as sbmlsim's)."""
    for (a, b, scale), ((xl, xu), points) in SBMLSIM_UNIFORM_EDGES.items():
        doc = flat_prior_document(a, b)
        p = load_core(doc, dataclasses.replace(TIGHT, parameter_scale=scale), scales="sbmlsim")[0]
        assert [hexes(v) for v in p.core.bounds] == [hexes([xl]), hexes([xu])]
        for x, (row, jac, cost, data) in points.items():
            r, j = p.residuals([x]), p.optimizer_jacobian([x])
            assert not p._last_evaluation_failed, (a, b, x)
            np.testing.assert_allclose(r[:3], data, rtol=1e-8)
            assert p.cost_least_square([x]) == pytest.approx(cost, rel=1e-9), (a, b, x)
            if (a, b) == (0.001, 100.0):
                assert len(r) == 3 and j.shape == (3, 1)  # sbmlsim's density is positive on the whole box
                continue
            assert r[3] == pytest.approx(row, rel=1e-15) and j[3, 0] == pytest.approx(jac, rel=1e-12, abs=0.0)
        # outside the bounds: failed, as sbmlsim (its row 1e3, Jacobian NaN)
        x = np.nextafter(xu, np.inf)
        r, j = p.residuals([x]), p.optimizer_jacobian([x])
        assert p._last_evaluation_failed and p.cost_least_square([x]) == math.inf
        if len(r) > 3:
            assert r[3] == FAILED_RESIDUAL and np.isnan(j[3, 0])
    # the likelihood has no prior, and no row
    q = load_core(flat_prior_document(0.05, 3.0), dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD),
                  scales="sbmlsim")[0]
    assert len(q.residuals(q.core.bounds[1])) == 3


def test_uniform_prior_short_of_the_bounds_on_more_than_the_bound_is_refused():
    for lower, upper in ((-1e-17, 5.0), (0.0, 5.0 + 4e-15)):  # sbmlsim's density 0 on several points of the box
        doc = one_state_document("lin", lower, upper, prior={"type": "uniform", "parameters": [0.0, 5.0]})
        with pytest.raises(_core.UnsupportedError, match="density is 0 on more of the box than the bound itself"):
            load_core(doc, TIGHT, scales="sbmlsim")
    doc = one_state_document("lin", 0.0, np.nextafter(5.0, 6.0), prior={"type": "uniform", "parameters": [0.0, 5.0]})
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]  # one ulp: only the bound itself
    assert p.residuals([np.nextafter(5.0, 6.0)])[3] == FAILED_RESIDUAL and p.residuals([5.0])[3] == 1.0 * math.sqrt(
        1 + 2 * math.log(5.0))


def test_the_cores_fit_does_not_end_at_a_bound_of_density_0():
    """The core's fit moves its starts 1e-10 inside the bounds and keeps its steps at least one ulp inside, so it
    cannot end on the one point where sbmlsim's density is 0, even with the optimum beyond it; a parameter held at
    that bound (fit_start) would keep it, which raises; the backend's cost there is sbmlsim's."""
    doc = flat_prior_document(0.05, 3.0)
    doc["measurements"] = [{"observable": "oA", "time": t, "value": y} for t, y in ((0.5, 0.05), (1.0, 0.002), (2.0, 0.0))]
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    xu = p.core.bounds[1][0]
    for optimizer in ("ptrf", "trf"):
        out = p.fit([[3.0000000000000004]], optimizer=optimizer, max_nfev=200)["starts"][0]
        assert out["x0"][0] == xu and out["x"][0] < xu, optimizer  # the start clipped to the bound
        assert xu - out["x"][0] < 1e-6  # the optimum is beyond the bound
        assert p.cost_least_square(out["x"]) == pytest.approx(out["nll"], rel=1e-12)
    edge = p._uniform[0][3][0]
    assert p.cost_least_square([xu]) == pytest.approx(p.evaluate([xu])["nll"] + edge.penalty, rel=1e-15)
    with pytest.raises(_core.UnsupportedError, match="held at its bound"):  # the core's fit would stay there
        p.fit_start([3.0000000000000004], held=[0])
    inside = p.fit_start([1.0], held=[0])
    assert inside["x"][0] == p.to_scale([1.0])[0] and inside["nll"] == pytest.approx(p.cost_least_square(inside["x"]))
    assert edge.penalty == 0.5e6 - 0.5 * (1 + 2 * math.log(3.0 - 0.05000000000000001))


#: sbmlsim 0.84.0 with no prior on an estimated parameter (one_state_document("lin", 0, 5) without k's prior, k2 fixed
#: with normal(0.01, 0.1)), posterior: the costs at k = 5.1, -0.1 (outside the bounds: no failure) and 2.0
SBMLSIM_NO_ESTIMATED_PRIOR = {5.1: 188.80140501471953, -0.1: 189.3283084481921, 2.0: 97.95870326967417}


def test_outside_the_bounds_fails_only_with_an_estimated_prior():
    doc = one_state_document("lin", 0.0, 5.0)
    doc["parameters"][0]["prior"] = None
    doc["parameters"][1]["prior"] = {"type": "normal", "parameters": [0.01, 0.1]}  # a fixed parameter's prior
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    assert p._has_priors() and not p._has_estimated_priors()
    costs = {}
    for x, cost in SBMLSIM_NO_ESTIMATED_PRIOR.items():
        costs[x] = p.cost_least_square([x])
        assert not p._last_evaluation_failed and np.isfinite(p.residuals([x])).all() and not p._last_evaluation_failed
    for x in (5.1, -0.1):  # the fixed prior is a constant of the backend's cost, no part of sbmlsim's
        assert costs[x] - costs[2.0] == pytest.approx(SBMLSIM_NO_ESTIMATED_PRIOR[x] - SBMLSIM_NO_ESTIMATED_PRIOR[2.0],
                                                      rel=1e-9)
    # an estimated parameter with a prior: every estimated parameter outside fails (petab1to2 gives the others the
    # uniform prior of their bounds), as sbmlsim's ([0.5, 1.2]: k2 outside [0, 1], without a prior of its own)
    doc = one_state_document("lin", 0.0, 5.0, prior={"type": "normal", "parameters": [0.4, 0.2]})
    doc["parameters"][1].update(estimate=True, lower=0.0, upper=1.0)
    q = load_core(doc, TIGHT, scales="sbmlsim")[0]
    for x in ([0.5, 1.2], [0.5, -0.1], [5.5, 0.01]):
        assert q.cost_least_square(x) == math.inf and q._last_evaluation_failed
    assert q.cost_least_square([0.5, 0.01]) < math.inf and not q._last_evaluation_failed


def test_a_step_is_refused_and_a_fisher_is_checked_as_sbmlsim():
    p = load_core(one_state_document(), TIGHT, scales="sbmlsim")[0]
    ps = ParameterSetLike(sid="p", values={"k": 0.48})
    for call in (lambda: backend.fisher_information(p, TIGHT, ps, step=1e-2),
                 lambda: backend.posterior_laplace(p, TIGHT, ps, step=1e-2)):
        with pytest.raises(_core.UnsupportedError, match=r"step=0.01"):
            call()
    for rel, ok in ((0.0, True), (9.9e-13, True), (-9.9e-13, True), (1.01e-12, False), (-1.01e-12, False),
                    (1e-6, False)):
        f = backend.fisher_information(p, TIGHT, ParameterSetLike(sid="q", values={"k": 0.48 * (1 + rel)}))
        if ok:
            backend.posterior_laplace(p, TIGHT, ps, fisher=f)
        else:
            with pytest.raises(backend.FisherMismatchError) as err:
                backend.posterior_laplace(p, TIGHT, ps, fisher=f)
            assert isinstance(err.value, ValueError) and str(err.value) == (
                "'one': the Fisher information of 'q' (objective 'posterior') is not the one of the parameter set 'p' "
                "(objective 'posterior').")
    lik = dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD)
    f = backend.fisher_information(p, lik, ps)
    with pytest.raises(backend.FisherMismatchError, match=r"of 'p' \(objective 'likelihood'\) is not the one of the "
                                                          r"parameter set 'p' \(objective 'posterior'\)"):
        backend.posterior_laplace(p, TIGHT, ps, fisher=f)


#: sbmlsim 0.84.0's posterior_laplace of one_state_document() with the objective likelihood (rtol 1e-12): the
#: covariance and the problems per k; its Fisher information at 0.48. Against the exact covariance (A = 2 exp(-(k + k2) t),
#: J = dA/dlog10 k / 0.1) sbmlsim's is off by 1e-9 at 0.48 and 5, by up to 3.0e-6 near the lower bound.
_AT = "'k' is at a bound, the posterior is cut off there and is no normal"
SBMLSIM_LIKELIHOOD_LAPLACE = {0.48: (0.0018743156865104686, []), 5.0: (0.011015528242479325, []),
                              0.001: (93.3110427394831, [_AT]), 0.00101: (91.47521226778638, [_AT]),
                              0.0012: (64.8442060604483, ["the 95 % interval of 'k' reaches past a bound, which cuts off "
                                                          "the posterior"])}


def test_laplace_of_the_likelihood_is_sbmlsims():
    lik = dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD)
    p = load_core(one_state_document(), lik, scales="sbmlsim")[0]
    for k, (cov, problems) in SBMLSIM_LIKELIHOOD_LAPLACE.items():
        post = backend.posterior_laplace(p, lik, ParameterSetLike(sid="p", values={"k": k}))
        fisher = sum((2 * t * math.exp(-(k + 0.01) * t) * k * LN10 / 0.1) ** 2 for t in (0.5, 1.0, 2.0))
        assert post.covariance[0, 0] == pytest.approx(1 / fisher, rel=1e-8), k  # the exact one, to the solver
        assert post.covariance[0, 0] == pytest.approx(cov, rel=5e-6) and post.problems == problems, k
        assert post.document["objective"] == "likelihood" and post.document["sid"] == "p"
    np.testing.assert_allclose(backend.fisher_information(p, lik, {"k": 0.48}).matrix, [[533.5280535701875]], rtol=1e-6)


#: sbmlsim 0.84.0's problems of the Laplace posterior of one_state_document() (posterior), x = a bound -+ d on log10
#: (width 5): at a bound to d = 0.005 (1e-3 of the width), the 95 % interval from 0.0055
def test_laplace_problems_are_sbmlsims_words_and_distance():
    p = load_core(one_state_document(), TIGHT, scales="sbmlsim")[0]
    lo, hi = p.core.bounds[0][0], p.core.bounds[1][0]
    at = "'k' is at a bound, the posterior is cut off there and is no normal"
    past = "the 95 % interval of 'k' reaches past a bound, which cuts off the posterior"
    for d, words in ((0.0, at), (0.001, at), (0.005, at), (0.0055, past), (0.05, past)):
        for x in (hi - d, lo + d):
            post = backend.posterior_laplace(p, TIGHT, {"k": float(p.from_scale([x])[0])})
            assert post.problems == [words] == post.document["problems"], (d, x)
    assert backend.posterior_laplace(p, TIGHT, {"k": 0.48}).problems == []
    # the distance is inclusive (sbmlsim, k lin [0, 1000] normal(500, 300): at a bound at 999 and 1, not one ulp
    # further inside)
    q = load_core(one_state_document("lin", 0.0, 1000.0, prior={"type": "normal", "parameters": [500.0, 300.0]}),
                  TIGHT, scales="sbmlsim")[0]
    for k, words in ((999.0, [at]), (np.nextafter(999.0, 0.0), [past]), (1.0, [at]), (np.nextafter(1.0, 2.0), [])):
        assert backend.posterior_laplace(q, TIGHT, {"k": float(k)}).problems == words, k


def test_degenerate_null_space_count_is_sbmlsims():
    """In a null space of more than one dimension the eigenvectors are arbitrary: the names can differ from sbmlsim's,
    the number of directions cannot (sbmlsim-core's stats_posterior_laplace, measured: 2 for these)."""
    rng = np.random.default_rng(5)
    q = np.linalg.qr(rng.normal(size=(3, 1)))[0]
    m = q @ q.T  # rank 1
    assert len(backend._unconstrained(m, ["a", "b", "c"], 1e-8)) == 2
    assert backend._unconstrained(np.diag([1.0, 0.0, 0.0]), ["a", "b", "c"], 1e-8) == [["b"], ["c"]]


def test_masked_values_inside_lists_and_string_algorithms_are_refused():
    p = load_core(one_state_document())[0]
    x = p.to_scale([0.5])
    for call in (lambda: p.fit([np.ma.array([0.5], mask=[True])]), lambda: p.residuals([np.ma.array(x[0], mask=True)]),
                 lambda: p.core.residuals([np.ma.array(x[0], mask=True)]), lambda: p.cost_least_square([np.ma.masked]),
                 lambda: p.fit_start([np.ma.array(0.5, mask=True)])):
        with pytest.raises(TypeError, match="masked array"):
            call()
    for algorithm in ("LEAST_SQUARE", "least_square", None, 1):
        with pytest.raises(_core.InputError, match="returns None per run for any other value, a string included"):
            p.start_values(2, algorithm, SamplingType.START)
    assert [v.tolist() for v in p.start_values(2, OptimizationAlgorithmType.LEAST_SQUARE, SamplingType.START)] == [
        [0.5], [0.5]]


# --- fifth review: sbmlsim's prior-Hessian refusal, interior optimizers, the uniform row's quotient, fisher, opid ---
_UNDEF = "The prior is not defined at [{}], its Hessian cannot be computed."

#: sbmlsim 0.84.0's posterior_laplace of flat_prior_document(a, b) (PEtab v2, posterior, rtol 1e-12) on the
#: parameter_scale given, measured outside the tests: per x, None (a posterior) or the value its refusal names;
#: around the switch where its moved stencil (h = 1e-4 max(1, |x|)) reaches the bound
SBMLSIM_LAPLACE_EDGES = {
    (0.05, 3.0, "LOG10"): {0.4771212547196625: "3.0000000000000004", 0.4770712547196625: "3.0000000000000004",
                           0.4770212547196625: "3.0000000000000004", 0.47702125471966245: None,
                           0.4769212547196625: None},
    (0.003, 0.4, "LOG10"): {-2.522878745280338: "0.0029999999999999983", -2.5227526013430737: "0.0029999999999999983",
                            -2.5226264826320746: "0.0029999999999999983", -2.522626482632074: None,
                            -2.5223741695312816: None},
    (0.3, 30.0, "LOG"): {3.4011973816621555: "30.000000000000004", 3.4008572959325623: "30.000000000000004",
                         3.400857295932562: None, 3.400517142185823: None},
    (0.003, 0.4, "LOG"): {-5.809142990314028: "0.002999999999999999", -5.808562134100618: "0.002999999999999999",
                          -5.808562134100617: None},
    # sbmlsim's own libm reads exp(ln ub) as 3.0 here: no refusal, though its residuals have density 0 at ub
    (0.05, 3.0, "LOG"): {1.0986122886681098: None, 1.0985024384242676: None},
}

#: the same for uniform priors exactly at the bounds (one_state_document(scale, lo, hi, uniform(lo, hi))): libm's round
#: trip of a bound can leave [a, b] (no clipping into the bounds)
SBMLSIM_LAPLACE_EXACT = {
    (0.0005, 5.0, "LOG10"): {-3.3010299956639813: "0.0004999999999999999", -3.300864944164198: "0.0004999999999999999",
                             -3.3003697896648485: None, 0.6989700043360189: "5.000000000000001",
                             0.6988049528362357: None},
    (0.0025, 3.0, "LOG10"): {-2.6020599913279625: "0.002499999999999999", -2.601539579329697: None,
                             0.47712125471966244: None},
    (0.0002, 2.0, "LOG"): {-8.517193191416238: "0.00019999999999999985", -8.515489752777954: None,
                           0.6931471805599453: None},
    (0.0006, 4.0, "LOG"): {-7.418580902748128: "0.0005999999999999997", -7.417097186567578: None},
}


def _with_k3(doc: dict, prior: dict | None, lower: float = 0.0005, upper: float = 5.0, scale: str = "log") -> dict:
    """``doc`` with a third parameter k3, estimated, which the model does not use."""
    doc["model"]["constants"].append({"id": "k3", "value": 0.5})
    doc["parameters"].append({"id": "k3", "scale": scale, "lower": lower, "upper": upper, "nominal": 0.5,
                              "estimate": True, "prior": prior, "init_prior": None})
    return doc


def _laplace_outcome(p, settings, x) -> str | None:
    """sbmlsim's refusal message at x (on x's scale; its values as sbmlsim's from_scale gives them), or at the values
    given by pid; None for a posterior."""
    values = x if isinstance(x, Mapping) else {pid: float(v) for pid, v in zip(p.pids, p.from_scale(x))}
    try:
        backend.posterior_laplace(p, settings, values)
    except backend.PriorUndefinedError as e:
        assert isinstance(e, ValueError)
        return str(e)
    return None


def test_laplace_refuses_where_sbmlsims_prior_stencil_reaches_density_0():
    for table, make in ((SBMLSIM_LAPLACE_EDGES, flat_prior_document),
                        (SBMLSIM_LAPLACE_EXACT, lambda a, b: one_state_document(
                            "log", a, b, prior={"type": "uniform", "parameters": [a, b]}))):
        for (a, b, scale), points in table.items():
            s = dataclasses.replace(TIGHT, parameter_scale=scale)
            p = load_core(make(a, b), s, scales="sbmlsim")[0]
            for x, value in points.items():
                assert _laplace_outcome(p, s, [x]) == (None if value is None else _UNDEF.format(value)), (a, b, x)
    # the uniform prior of the bounds of an estimated parameter without a prior (petab1to2), named with the others'
    # values at sbmlsim's moved centre; parameter by parameter, upper side first
    doc = _with_k3(one_state_document("lin", 0.0, 5.0, prior={"type": "normal", "parameters": [0.4, 0.2]}), None)
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    for k3, value in ((0.0005, "0.5, 0.0004999999999999999"), (5.0, "0.5, 5.000000000000001")):
        assert _laplace_outcome(p, TIGHT, p.to_scale([0.5, k3])) == _UNDEF.format(value)
    with pytest.raises(backend.UnconstrainedError):  # sbmlsim's next error there: k3 is not constrained
        backend.posterior_laplace(p, TIGHT, {"k": 0.5, "k3": 0.5})
    doc = _with_k3(flat_prior_document(0.05, 3.0), None)
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    for x, value in (([0.0, 0.6989200043360189], "1.0, 5.000000000000001"),
                     ([0.0, -3.300864944164198], "1.0, 0.0004999999999999999"),
                     ([0.4770712547196625, -3.300864944164198], "3.0000000000000004, 0.0005003801705771692"),
                     ([0.4770712547196625, 0.6989200043360189], "3.0000000000000004, 4.998848839990783"),
                     ([-1.301029995663981, 0.6989700043360189], "0.05001498090519481, 5.000000000000001"),
                     ([-1.3009649441641977, 0.6989700043360189], "0.05001498015603735, 5.000000000000001")):
        assert _laplace_outcome(p, TIGHT, x) == _UNDEF.format(value), x
    # no prior on any estimated parameter, or the likelihood: sbmlsim has no prior to differentiate
    none = one_state_document("log", 0.0005, 5.0)
    none["parameters"][0]["prior"] = None
    for doc, s in ((none, TIGHT),
                   (one_state_document("log", 0.0005, 5.0, prior={"type": "uniform", "parameters": [0.0005, 5.0]}),
                    dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD))):
        p = load_core(doc, s, scales="sbmlsim")[0]
        assert _laplace_outcome(p, s, p.core.bounds[0]) is None


def test_laplace_at_the_ptrf_map_next_to_a_bound_of_density_0_is_refused():
    """PhosKinTime's path: the core's fit ends one ulp inside the bound (the optimum beyond it), where sbmlsim's
    moved stencil reaches the bound and its Laplace posterior refuses; so does the backend's."""
    doc = flat_prior_document(0.05, 3.0)
    doc["measurements"] = [{"observable": "oA", "time": t, "value": y} for t, y in ((0.5, 0.05), (1.0, 0.002), (2.0, 0.0))]
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    out = p.fit([[1.0]])["starts"][0]
    assert 0.0 < p.core.bounds[1][0] - out["x"][0] < 1e-4  # within sbmlsim's step h of the bound
    with pytest.raises(backend.PriorUndefinedError, match=r"not defined at \[3\.0000000000000004\]"):
        backend.posterior_laplace(p, TIGHT, ParameterSetLike(sid="map", values=out["values"]))


def test_optimizers_which_can_end_on_a_bound_of_density_0_are_refused(monkeypatch):
    doc = flat_prior_document(0.05, 3.0)
    doc["measurements"] = [{"observable": "oA", "time": t, "value": y} for t, y in ((0.5, 0.05), (1.0, 0.002), (2.0, 0.0))]
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    for name in ("lbfgsb", "tnc", "blm"):
        with pytest.raises(_core.UnsupportedError, match=f"optimizer '{name}'.*density is 0 at a bound"):
            p.fit([[1.0]], optimizer=name)
        with pytest.raises(_core.UnsupportedError, match=f"optimizer '{name}'"):
            p.fit_start([1.0], optimizer=name)
    for name in ("ptrf", "trf"):
        assert p.fit([[1.0]], optimizer=name)["starts"][0]["x"][0] < p.core.bounds[1][0]
    lik = load_core(doc, dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD), scales="sbmlsim")[0]
    normal = load_core(one_state_document("log10"), TIGHT, scales="sbmlsim")[0]  # a posterior without such a bound
    for q in (lik, normal):
        for name in ("lbfgsb", "tnc", "blm"):
            assert q.fit([[0.5]], optimizer=name)["starts"] and q.fit_start([0.5], optimizer=name)["x"].size == 1
    # the guard: a result exactly on the bound (which ptrf and trf cannot give) raises rather than report the core's cost
    xu = p.core.bounds[1][0]
    real = p._objective_problem()

    class EndsOnTheBound:
        def fit(self, x0, **kw):
            out = real.fit(x0, **kw)
            out["starts"][0]["x"] = np.array([xu])
            return out

    monkeypatch.setattr(p, "_objective_problem", lambda: EndsOnTheBound())
    with pytest.raises(_core.CoreError, match="ended exactly at the bound"):
        p.fit([[1.0]])


#: sbmlsim 0.84.0's Jacobian of the uniform row of flat_prior_document(a, b) where its forward step lands exactly on
#: the bound (x + δ == ub, δ = 1e-3 max(1, |x|)), one ulp beside it (backward step, -0.0) and at the bounds
SBMLSIM_UNIFORM_QUOTIENT = {
    (0.05, 3.0, "LOG10"): {0.4761212547196625: 998221.3459187623, 0.47612125471966243: 0.0,
                           0.47612125471966255: -0.0, 0.4771212547196625: 998221.3459187623},
    (0.3, 30.0, "LOG"): {3.3977995820800753: 293487.0935053188, 3.397799582080075: 0.0, 3.3977995820800757: -0.0,
                         3.4011973816621555: 293193.89960571314},
    (0.003, 0.4, "LOG10"): {-2.522878745280338: -395976.2243305882, -2.5203583868934443: 0.0},
    (0.003, 0.4, "LOG"): {-5.809142990314028: -171970.28919165864, -5.803339650663364: 0.0},
    (0.05, 3.0, "LOG"): {1.0975147738942155: 909528.8461374063, 1.0975147738942153: 0.0, 1.0975147738942157: -0.0,
                         1.0986122886681098: 908620.2259114949},
    # no bound of density 0: sbmlsim's row is constant (Jacobian 0); the backend adds no row for it
    (0.002, 20.0, "LOG10"): {-2.6989700043360187: 0.0, -2.696273730605414: 0.0},
}


def test_the_uniform_rows_jacobian_is_sbmlsims_difference_quotient():
    for (a, b, scale), points in SBMLSIM_UNIFORM_QUOTIENT.items():
        p = load_core(flat_prior_document(a, b), dataclasses.replace(TIGHT, parameter_scale=scale), scales="sbmlsim")[0]
        for x, want in points.items():
            jac = p.optimizer_jacobian([x])
            got = jac[3, 0] if p._uniform else 0.0
            assert jac.shape[0] == 3 + (1 if p._uniform else 0)
            assert got == want and math.copysign(1.0, got) == math.copysign(1.0, want), (a, b, x, got)


#: sbmlsim 0.84.0's posterior_laplace of one_state_document("log10") (PEtab v2, posterior, rtol 1e-12) at k = 0.48
#: with a fisher given: its sd with its own fisher, with that matrix doubled, and with the fisher taken on LOG
SBMLSIM_GIVEN_FISHER = {"as is": 0.04313198371, "doubled": 0.0305558162, "LOG": 0.09776257947}


def test_a_given_fishers_matrix_is_used_as_sbmlsim_uses_it():
    p = load_core(one_state_document("log10"), TIGHT, scales="sbmlsim")[0]
    ps = ParameterSetLike(sid="p", values={"k": 0.48})
    f = backend.fisher_information(p, TIGHT, ps)
    fl = backend.fisher_information(p, dataclasses.replace(TIGHT, parameter_scale="LOG"), ps)
    for name, g in (("as is", f), ("doubled", dataclasses.replace(f, matrix=2 * f.matrix)), ("LOG", fl)):
        post = backend.posterior_laplace(p, TIGHT, ps, fisher=g)
        assert post.standard_deviations[0] == pytest.approx(SBMLSIM_GIVEN_FISHER[name], rel=1e-8), name
        assert post.document["covariance"] == post.covariance.tolist()
    with pytest.raises(backend.FisherMatrixError, match=r"^A matrix of 1 x 1 needs 1 values, not 4\.$"):
        backend.posterior_laplace(p, TIGHT, ps, fisher=dataclasses.replace(f, matrix=np.eye(2)))


def test_load_petab_names_the_problem_as_sbmlsim(tmp_path):
    d = tmp_path / "petab"
    write_petab_v1(d)
    p = backend.load_petab(d)[0]
    assert p.opid == backend.SBMLSIM_PETAB_OPID == "PetabExperiment"
    with pytest.raises(backend.FisherMismatchError, match="^'PetabExperiment': the Fisher information"):
        backend.posterior_laplace(p, None, {"k": 0.48}, fisher=backend.fisher_information(p, None, {"k": 0.5}))
    (d / "problem.yaml").write_text("id: mine\n" + (d / "problem.yaml").read_text())
    assert backend.load_petab(d)[0].opid == "mine" and backend.load_petab(d, opid="given")[0].opid == "given"


# --- sixth review: priors truncated at the bounds, libm's x, sbmlsim's order and words, signed zeros, inputs ---

#: sbmlsim 0.84.0's posterior_laplace of one_state_document(scale, lo, hi, prior) (PEtab v2, posterior, rtol 1e-12),
#: measured outside the tests: per k, None (a posterior) or the value its refusal names. Every prior is truncated at
#: the bounds, so where libm's round trip of a bound leaves it the stencil refuses whatever the prior
SBMLSIM_TRUNCATED = [
    ("log", 0.01, 5.0, "LOG10", [{"type": "normal", "parameters": [3.0, 1.0]},
                                 {"type": "uniform", "parameters": [0.001, 9.0]},
                                 {"type": "parameterScaleNormal", "parameters": [0.5, 0.3]}],
     {5.0: "5.000000000000001", 4.999424386862343: "5.000000000000001", 4.998848839990783: "5.000000000000001",
      4.998273359377691: None, 4.9965473150129505: None}),
    ("log", 0.0005, 10.0, "LOG10", [{"type": "normal", "parameters": [0.01, 1.0]},
                                    {"type": "uniform", "parameters": [0.0001, 10.0]}],
     {0.0005: "0.0004999999999999999", 0.000500190058674637: "0.0004999999999999999", 0.000500380189593874: None,
      10.0: None}),
    # libm's ln of 0.0006004452354609654 is one ulp above the platform's: from it, sbmlsim's stencil reaches the bound
    ("log", 0.0006, 4.0, "LOG", [{"type": "normal", "parameters": [0.5, 1.0]}],
     {0.0006: "0.0005999999999999997", 0.0006004452354609653: "0.0005999999999999997",
      0.0006004452354609654: "0.0005999999999999997", 0.0006004452354609655: None, 4.0: None}),
    # lin: the round trip is exact and the support closed, a value on a bound has density
    ("lin", 0.0, 4.0, "LOG10", [{"type": "normal", "parameters": [1.0, 2.0]}, {"type": "uniform", "parameters": [0.0, 4.0]}],
     {0.0: None, 1e-4: None, 4.0: None, 3.9996: None}),
]


def test_every_prior_is_truncated_at_the_bounds_in_sbmlsims_stencil():
    for scale, lo, hi, setting, priors, points in SBMLSIM_TRUNCATED:
        s = dataclasses.replace(TIGHT, parameter_scale=setting)
        for prior in priors:
            p = load_core(one_state_document(scale, lo, hi, prior=prior), s, scales="sbmlsim")[0]
            for k, value in points.items():
                got = _laplace_outcome(p, s, {"k": k})
                assert got == (None if value is None else _UNDEF.format(value)), (lo, hi, prior["type"], k)


def test_the_ptrf_map_on_a_bound_which_libm_leaves_is_refused():
    """PhosKinTime's default prior family: a log-normal prior (parameterScaleNormal on log10), the optimum beyond the
    upper bound 5: the core's fit ends within an ulp of it, where sbmlsim's stencil reaches libm's 5.000000000000001,
    outside the bounds; so the Laplace posterior is refused, as sbmlsim refuses it."""
    doc = one_state_document("log", 0.01, 5.0, prior={"type": "parameterScaleNormal", "parameters": [0.0, 1.0]})
    doc["measurements"] = [{"observable": "oA", "time": t, "value": y} for t, y in ((0.5, 0.05), (1.0, 0.002), (2.0, 0.0))]
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    out = p.fit([[1.0]])["starts"][0]
    assert 0.0 <= p.core.bounds[1][0] - out["x"][0] < 1e-4  # within sbmlsim's step h of the bound
    assert _laplace_outcome(p, TIGHT, out["values"]) == _UNDEF.format("5.000000000000001")


def test_sbmlsims_x_is_libms_and_its_message_pythons_repr():
    # two flat priors (sbmlsim measured): k's value printed from libm's round trip of libm's x
    doc = _with_k3(flat_prior_document(0.05, 3.0), {"type": "uniform", "parameters": [0.003, 0.4]},
                   lower=math.exp(math.log(0.003)), upper=math.exp(math.log(0.4)))
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    assert _laplace_outcome(p, TIGHT, {"k": 2.9972381699533854, "k3": 0.002999999999999999}) == _UNDEF.format(
        "2.997238169953386, 0.0029999999999999983")
    x, x_libm = backend._point(p, None, {"k": 2.9972381699533854, "k3": 0.002999999999999999})
    assert x_libm.tolist() == _core.libm_to_scale([2.9972381699533854, 0.002999999999999999],
                                                  ["log10", "log10"]).tolist()
    assert x.tolist() == [math.log10(2.9972381699533854), math.log10(0.002999999999999999)]  # the platform's
    v = 0.0006004452354609654  # libm's ln one ulp from the platform's (and sbmlsim refuses from libm's)
    assert abs(_core.libm_to_scale([v], ["log"])[0] - math.log(v)) == np.spacing(abs(math.log(v)))
    # sbmlsim's message writes Python's repr (measured): 2.0000000000000004e+16, 2.4999999999999994e-07, -1e-05
    doc = one_state_document("log", 0.0005, 10.0, prior={"type": "uniform", "parameters": [0.0005, 10.0]})
    for pid, scale, lo, hi, prior in (("big", "log", math.exp(math.log(1e15)), math.exp(math.log(3e17)),
                                       {"type": "uniform", "parameters": [1e15, 3e17]}),
                                      ("small", "log", math.exp(math.log(1e-9)), math.exp(math.log(1e-3)),
                                       {"type": "uniform", "parameters": [1e-9, 1e-3]}),
                                      ("neg", "lin", -5.0, 5.0, None)):
        doc["model"]["constants"].append({"id": pid, "value": 1.0})
        doc["parameters"].append({"id": pid, "scale": scale, "lower": lo, "upper": hi, "nominal": 1.0,
                                  "estimate": True, "prior": prior, "init_prior": None})
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    for vals, msg in (({"k": 0.0005, "big": 2e16, "small": 2.5e-7, "neg": -1e-5},
                       "0.0004999999999999999, 2.0000000000000004e+16, 2.4999999999999994e-07, -1e-05"),
                      ({"k": 0.0005, "big": 1.234e17, "small": 1e-5, "neg": 1e-7},
                       "0.0004999999999999999, 1.2340000000000035e+17, 9.999999999999999e-06, 1e-07"),
                      ({"k": 0.0005, "big": 1e16, "small": 0.0001, "neg": -0.0},
                       "0.0004999999999999999, 1e+16, 0.0001, -0.0"),
                      ({"k": 0.0005, "big": 9.99e15, "small": 0.00011, "neg": 1.23456},
                       "0.0004999999999999999, 9990000000000012.0, 0.00010999999999999996, 1.23456")):
        assert _laplace_outcome(p, TIGHT, vals) == _UNDEF.format(msg), vals


def _blowup_with_k3():
    """blowup_document (its simulation fails at k1 = 5) with k3, unused, log10 [0.0005, 5], no prior: k1's prior
    makes sbmlsim differentiate k3's uniform prior of the bounds, refused at 0.0005."""
    doc = blowup_document()
    doc["model"]["constants"].append({"id": "k3", "value": 0.5})
    doc["parameters"].append({"id": "k3", "scale": "log10", "lower": 0.0005, "upper": 5.0, "nominal": 0.5,
                              "estimate": True, "prior": None, "init_prior": None})
    return load_core(doc, TIGHT)[0]


#: sbmlsim 0.84.0's words for a failed simulation in fisher_information and posterior_laplace (measured)
_FAILED = ("'{}': the simulations of the parameter set 'p' failed (an integration of a condition failed), so the "
           "Fisher information of the complete data cannot be evaluated.")


def test_sbmlsims_order_a_failed_simulation_before_the_priors_support():
    p = _blowup_with_k3()
    failing = ParameterSetLike(sid="p", values={"k1": 5.0, "off": 0.02, "k3": 0.0005})
    for fn in (backend.fisher_information, backend.posterior_laplace):
        with pytest.raises(backend.SimulationFailedError) as e:
            fn(p, TIGHT, failing)
        assert str(e.value) == _FAILED.format(p.opid) and isinstance(e.value, (ValueError, _core.SolveFailedError))
    good = ParameterSetLike(sid="p", values={"k1": 0.1, "off": 0.02, "k3": 0.0005})
    with pytest.raises(backend.PriorUndefinedError, match=r"\[0\.1, 0\.02, 0\.0004999999999999999\]"):
        backend.posterior_laplace(p, TIGHT, good)
    # a given fisher: sbmlsim does not simulate, its prior is refused at the failing point (the backend's check
    # precedes its simulation)
    f = backend.fisher_information(p, TIGHT, ParameterSetLike(sid="p", values={"k1": 0.1, "off": 0.02, "k3": 0.5}))
    at = dataclasses.replace(f, values=np.array([5.0, 0.02, 0.0005]))
    with pytest.raises(backend.PriorUndefinedError):
        backend.posterior_laplace(p, TIGHT, failing, fisher=at)


def test_a_given_matrix_is_checked_as_sbmlsim_in_its_order():
    """sbmlsim-core's fisher_decomposition (measured): square, then finite (row-major), then symmetric to 1e-12 of the
    largest entry (i > j, row-major), each a ValueError in its words; then the fisher's identity; the size last."""
    from types import SimpleNamespace as N

    def msg(m):
        try:
            backend._check_fisher_matrix(N(matrix=m))
        except backend.FisherMatrixError as e:
            assert isinstance(e, ValueError)
            return str(e)
        return None

    nan, inf = math.nan, math.inf
    for m, want in (
            (np.ones((2, 3)), "The Fisher information must be a square matrix, not of the shape (2, 3)."),
            (np.zeros((0, 0)), "The Fisher information of no parameters has no statistics."),
            ([[1.0, nan], [inf, 1.0]], "The matrix is not finite: a[0, 1] = NaN."),
            ([[1.0, 0.0], [inf, nan]], "The matrix is not finite: a[1, 0] = inf."),
            ([[1.0, 0.0], [0.0, -inf]], "The matrix is not finite: a[1, 1] = -inf."),
            ([[1.0, 1.0, nan], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "The matrix is not finite: a[0, 2] = NaN."),
            ([[1556.0338499590869, 5.0], [0.0, 2591.2085019322985]],
             "The matrix is not symmetric: a[1, 0] = 0e0, a[0, 1] = 5e0."),
            ([[1.0, -0.001], [0.0, 1.0]], "The matrix is not symmetric: a[1, 0] = 0e0, a[0, 1] = -1e-3."),
            ([[1.0, 1556.0338499590869], [0.0, 1.0]],
             "The matrix is not symmetric: a[1, 0] = 0e0, a[0, 1] = 1.5560338499590869e3."),
            ([[1.0, 1e21], [0.0, 1.0]], "The matrix is not symmetric: a[1, 0] = 0e0, a[0, 1] = 1e21."),
            ([[1, 0, 0, 5], [0, 1, 7, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
             "The matrix is not symmetric: a[2, 1] = 0e0, a[1, 2] = 7e0."),
            ([[1.0, -0.0], [0.0, 1.0]], None), ([[1.0, 5e-324], [0.0, 1.0]], None),
            ([[1, 0, 0], [5e-11, 1, 0], [0, 0, 100]], None),
            ([[1, 0, 0], [5e-11, 1, 0], [0, 0, 1]], "The matrix is not symmetric: a[1, 0] = 5e-11, a[0, 1] = 0e0.")):
        assert msg(np.asarray(m, dtype=float)) == want, m
    # before these, sbmlsim's to_dict reads the rows as numbers, then the matrix's shape (seventh review, measured)
    for m, err, want in ((np.ones(4), TypeError, "'numpy.float64' object is not iterable"),
                         (np.ones((1, 2, 2)), TypeError,
                          "only 0-dimensional arrays can be converted to Python scalars"),
                         ([[1.0, 0.0], [0.0, 1.0]], AttributeError, "'list' object has no attribute 'shape'")):
        with pytest.raises(err) as e:
            backend._check_fisher_matrix(N(matrix=m))
        assert str(e.value) == want and not isinstance(e.value, ValueError), m
    for big in (1e6, 3.0, 1000.0, 7.3):  # the threshold, to the ulp
        tol = 1e-12 * big
        assert msg(np.array([[big, 0.0], [tol, big]])) is None
        assert msg(np.array([[big, 0.0], [np.nextafter(tol, 1.0), big]])) is not None
    # in posterior_laplace: the matrix before the identity, the identity before the size
    p = load_core(one_state_document("log10"), TIGHT, scales="sbmlsim")[0]
    ps = ParameterSetLike(sid="p", values={"k": 0.48})
    f = backend.fisher_information(p, TIGHT, ps)
    other = dataclasses.replace(f, values=np.array([0.5]))
    with pytest.raises(backend.FisherMatrixError, match="not finite"):
        backend.posterior_laplace(p, TIGHT, ps, fisher=dataclasses.replace(other, matrix=np.array([[nan]])))
    with pytest.raises(backend.FisherMismatchError):
        backend.posterior_laplace(p, TIGHT, ps, fisher=dataclasses.replace(other, matrix=np.eye(3)))
    with pytest.raises(backend.FisherMatrixError, match=r"^A matrix of 1 x 1 needs 1 values, not 9\.$"):
        backend.posterior_laplace(p, TIGHT, ps, fisher=dataclasses.replace(f, matrix=np.eye(3)))
    with pytest.raises(AttributeError, match="'list' object has no attribute 'shape'"):  # sbmlsim's, measured
        backend.posterior_laplace(p, TIGHT, ps, fisher=dataclasses.replace(f, matrix=f.matrix.tolist()))
    with pytest.raises(TypeError, match="'numpy.float64' object is not iterable"):
        backend.posterior_laplace(p, TIGHT, ps, fisher=dataclasses.replace(f, matrix=f.matrix.ravel()))


def test_the_uniform_rows_other_columns_have_sbmlsims_signed_zeros():
    """sbmlsim's quotient in a column whose step is backward (x_k + δ_k above its upper bound) is 0.0 / -δ: -0.0
    (measured: 42 entries with k2 at its upper bound)."""
    doc = _with_k3(flat_prior_document(0.05, 3.0), {"type": "uniform", "parameters": [0.003, 0.4]},
                   lower=math.exp(math.log(0.003)), upper=math.exp(math.log(0.4)))
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    lo, hi = p.core.bounds
    rows = {pid: 3 + i for i, (_, pid, _, _) in enumerate(p._uniform)}
    for xk in (0.4751212547196625, 0.4761202547196625, 0.4761212547196625, 0.47612125471966243, float(hi[0])):
        for xk3, sign in ((float(hi[1]), -1.0), (float(hi[1]) - 2e-3, 1.0), (float(lo[1]), 1.0)):
            j = p.optimizer_jacobian([xk, xk3])
            assert j[rows["k"], 1] == 0.0 and math.copysign(1.0, j[rows["k"], 1]) == sign, (xk, xk3)
            back = xk + 1e-3 * max(1.0, abs(xk)) > hi[0]
            assert math.copysign(1.0, j[rows["k3"], 0]) == (-1.0 if back else 1.0), (xk, xk3)


def test_optimizer_none_is_the_default_and_problem_ids_are_validated_as_sbmlsim(tmp_path):
    doc = flat_prior_document(0.05, 3.0)
    p = load_core(doc, TIGHT, scales="sbmlsim")[0]
    assert p.fit([[1.0]], optimizer=None)["starts"][0]["x"].tolist() == p.fit([[1.0]])["starts"][0]["x"].tolist()
    assert p.fit_start([1.0], optimizer=None)["x"].tolist() == p.fit_start([1.0])["x"].tolist()
    d = tmp_path / "petab"
    write_petab_v1(d)
    body = (d / "problem.yaml").read_text()
    for given, want in (("null", "PetabExperiment"), ("_a1", "_a1"), ("my_problem", "my_problem")):
        (d / "problem.yaml").write_text(f"id: {given}\n" + body)
        assert backend.load_petab(d)[0].opid == want
    for given in ("123", "true", "''", "'007'", "1.5", "'a-b'"):  # sbmlsim's validation fails (measured: the first four)
        (d / "problem.yaml").write_text(f"id: {given}\n" + body)
        with pytest.raises(_core.InputError) as e:
            backend.load_petab(d)
        # no string: pydantic's ValueError in sbmlsim; the pattern: jsonschema's error where it is importable (below)
        assert isinstance(e.value, ValueError) == (given in ("123", "true", "1.5")), given


def _independent_document(scale: str, lo: float, hi: float, nominal: float, prior: dict) -> dict:
    """An invented one-parameter problem (the sixth review's probes): S' = -k S, S(0) = 2, observed with noise 0.05 at
    t / nominal for t = 0.5, 1, 2, the data 2 exp(-1.1 nominal t / nominal)."""
    doc = one_state_document(scale, lo, hi, nominal=nominal, prior=prior)
    doc["model"]["constants"][1]["value"] = 0.0  # k2
    doc["parameters"][1]["nominal"] = 0.0
    doc["model"]["observables"][0]["noise"] = 0.05
    doc["measurements"] = [{"observable": "oA", "time": t / nominal, "value": 2.0 * math.exp(-1.1 * nominal * (t / nominal))}
                           for t in (0.5, 1.0, 2.0)]
    return doc


#: sbmlsim 0.84.0's cost_least_square on the bounds (x_lo, x_hi) of _independent_document (posterior, rtol 1e-12):
#: finite, no 5e5 (its residuals clip the value into the bounds, so the truncation of its priors at the bounds adds no
#: density 0 there); the backend's differs by a constant of the prior, so the difference of the two is sbmlsim's
SBMLSIM_COST_ON_BOUNDS = [
    ("log", 0.01, 5.0, 3.0, "LOG10", {"type": "normal", "parameters": [3.0, 1.0]}, (1116.8108327099033, 33.97857080901434)),
    ("log10", 0.01, 5.0, 3.0, "LOG10", {"type": "parameterScaleNormal", "parameters": [0.0, 1.0]},
     (1110.286153150148, 34.38282888116217)),
    ("log", 0.0005, 10.0, 0.01, "LOG10", {"type": "uniform", "parameters": [0.0001, 10.0]},
     (933.3107248625306, 360.83341944148043)),
    ("log", 0.0006, 4.0, 0.01, "LOG", {"type": "normal", "parameters": [0.5, 1.0]}, (896.80218665896, 365.20523428890465)),
    ("lin", 0.0, 4.0, 0.5, "LOG10", {"type": "normal", "parameters": [1.0, 2.0]}, (1126.7989307926457, 343.9796625629908)),
]


def test_a_prior_truncated_at_the_bounds_has_density_on_them_in_the_residuals():
    """The truncation at the bounds (HIGH of the sixth review) applies to sbmlsim's Laplace stencil, whose values are
    not clipped; its residuals clip the value into the bounds, so on a bound the cost is finite for every prior
    (measured), the backend adds no row, and lbfgsb (which can end on a bound) is not refused."""
    for scale, lo, hi, nominal, setting, prior, (c_lo, c_hi) in SBMLSIM_COST_ON_BOUNDS:
        s = dataclasses.replace(TIGHT, parameter_scale=setting)
        p = load_core(_independent_document(scale, lo, hi, nominal, prior), s, scales="sbmlsim")[0]
        xl, xu = p.core.bounds[0][0], p.core.bounds[1][0]
        assert not p._uniform and p.residuals([xu]).shape == (p.core.n_residuals,)
        assert p.cost_least_square([xl]) - p.cost_least_square([xu]) == pytest.approx(c_lo - c_hi, rel=1e-9), prior
        assert p.fit([[nominal]], optimizer="lbfgsb")["starts"]


# --- seventh review: libm's box of the bounds, the platform's mean, sbmlsim's classes, its refusal of a prior ---

#: sbmlsim 0.84.0 on _independent_document(scale, lo, hi, nominal, prior) (PEtab v2, posterior, rtol 1e-12) at bounds
#: whose libm x differs from the platform's by an ulp (ln and log10, both edges, libm's outside and inside; the last
#: three PhosKinTime's l = ln theta on lin, searched on log10), measured outside the tests: per k (the bound and
#: points within 2.5 h of it), (the values its Laplace refusal names or None, its posterior mean, its Fisher matrix)
SBMLSIM_LIBM_BOX = [
    # lower bound: libm's x -4.605170185988092, outside the platform's -4.605170185988091
    ("log", 0.01, 1.0, 0.1, "LOG", {"type": "normal", "parameters": [0.1, 0.1]},
     {0.01: ("0.009999999999999995", None, 59.61952328237852),
      0.010000000000000004: ("0.009999999999999995", None, 59.61952328237862),
      0.01000092107645369: ("0.009999999999999995", None, 59.62865326238045),
      0.010002763483883424: ("0.009999999999999995", None, 59.64691281533347),
      0.010004375868808877: ("0.009999999999999995", None, 59.662892103796395),
      0.01000460623072841: (None, -4.604709668969492, 59.66517619129084),
      0.010004836597952281: (None, -4.604686643118562, 59.66745822770463),
      0.010007370987536266: (None, -4.604433358758333, 59.69258119687231),
      0.010011519555381697: (None, -4.6040188934415935, 59.73371185517739)}),
    # lower bound: libm's x -2.407945608651872, inside the platform's -2.4079456086518722
    ("log", 0.09, 9.0, 0.9, "LOG", {"type": "normal", "parameters": [0.9, 0.9]},
     {0.09: (None, -2.4079456086518722, 59.61952359085087),
      0.09000433440646488: (None, -2.407897449739699, 59.62429843855165),
      0.09001300384564069: (None, -2.407801131915353, 59.63384399032478),
      0.09002059028992833: (None, -2.4077168538190503, 59.64219937403803),
      0.09002167411987823: (None, -2.407704814091007, 59.64338843442957),
      0.09002275796287718: (None, -2.407692774362964, 59.64458482070014),
      0.09003468109715121: (None, -2.407560337354488, 59.65771431585644),
      0.09005419508691072: (None, -2.407343622249709, 59.67920529028504)}),
    # upper bound: libm's x -2.407945608651872, outside the platform's -2.4079456086518722
    ("log", 0.0009, 0.09, 0.009, "LOG", {"type": "normal", "parameters": [0.009, 0.009]},
     {0.08994583752797677: (None, -2.4085475950540354, 1.82509399675264),
      0.08996533226190644: (None, -2.4083308799492564, 1.8219337637395085),
      0.0899772477903888: (None, -2.4081984429407806, 1.820004788112425),
      0.0899783310985036: ("0.09000000000000002", None, 1.8198295102651532),
      0.08997941441966127: ("0.09000000000000002", None, 1.8196542476990958),
      0.08998699803297674: ("0.09000000000000002", None, 1.8184278116237464),
      0.08999566580227035: ("0.09000000000000002", None, 1.8170270262849069),
      0.08999999999999998: ("0.09000000000000002", None, 1.8163269744117334),
      0.09: ("0.09000000000000002", None, 1.8163269744117345)}),
    # upper bound: libm's x 1.0986122886681096, inside the platform's 1.0986122886681098
    ("log", 0.03, 3.0, 0.3, "LOG", {"type": "parameterScaleNormal", "parameters": [-0.5, 0.5]},
     {2.9991761539246053: (None, 1.0983376355959427, 1.8203224634213346),
      2.9994727124455642: (None, 1.098436510701923, 1.8188832323282107),
      2.999653957088221: (None, 1.0984969343777997, 1.8180041748569207),
      2.9996704344169713: (None, 1.098502427439243, 1.8179242815906196),
      2.999686911836233: (None, 1.0985079205006862, 1.8178443901915817),
      2.999802256305421: (None, 1.0985463719307897, 1.8172852136775477),
      2.9999340839868447: (None, 1.0985903164223365, 1.8166463405557702),
      3.0: (None, 1.0986122886681098, 1.816326974673728)}),
    # lower bound: libm's x 1.954242509439325, inside the platform's 1.9542425094393248
    ("log10", 90.0, 9000.0, 900.0, "LOG10", {"type": "parameterScaleNormal", "parameters": [3.0, 0.5]},
     {90.0: (None, 1.9542425094393248, 316.09663842724194),
      90.00810002188668: (None, 1.9542815942895135, 316.1439408617473),
      90.02430225273748: (None, 1.954359763989891, 316.2385362761651),
      90.0384815971888: (None, 1.9544281624777216, 316.3213077995457),
      90.04050740012897: (None, 1.9544379336902686, 316.3331415430422),
      90.04253324864834: (None, 1.954447704902816, 316.3449611372556),
      90.06482059087844: (None, 1.954555188240835, 316.47511326637556),
      90.10130268725052: (None, 1.9547310700666847, 316.68819737451065)}),
    # upper bound: libm's x 1.6020599913279623, inside the platform's 1.6020599913279625
    ("log10", 0.4, 40.0, 4.0, "LOG10", {"type": "normal", "parameters": [4.0, 4.0]},
     {39.9631282100207: (None, 1.6016594763301306, 9.701266022431177),
      39.97639813733295: (None, 1.60180366172935, 9.675552128471455),
      39.98450970643224: (None, 1.601891775028873, 9.659866413411796),
      39.98524720341526: (None, 1.6018997853288297, 9.658441514864725),
      39.98598471400109: (None, 1.6019077956287864, 9.657016794750822),
      39.99114766900174: (None, 1.6019638677284829, 9.64704860917319),
      39.9970490052967: (None, 1.602027950128136, 9.63566708669691),
      40.0: (None, 1.6020599913279625, 9.629980555033582)}),
    # lower bound: libm's x -0.2218487496163564, outside the platform's -0.22184874961635637
    ("log10", 0.6, 60.0, 6.0, "LOG10", {"type": "normal", "parameters": [6.0, 6.0]},
     {0.6: (None, -0.22184874961635637, 316.0966368571727),
      0.6000276316573535: (None, -0.22182874961635632, 316.1208504406629),
      0.6000828987896615: (None, -0.22178874961635636, 316.1692251412732),
      0.6001312617062365: (None, -0.22175374961635635, 316.21157934267956),
      0.6001381710124949: (None, -0.22174874961635635, 316.2176392257368),
      0.6001450803983: (None, -0.22174374961635634, 316.22368639984415),
      0.6002210888925058: (None, -0.22168874961635637, 316.290255471625),
      0.6003454871936166: (None, -0.22159874961635634, 316.39921243690986)}),
    # upper bound: libm's x 1.954242509439325, outside the platform's 1.9542425094393248
    ("log10", 0.9, 90.0, 9.0, "LOG10", {"type": "normal", "parameters": [9.0, 9.0]},
     {89.8988112093762: (None, 1.9537539488119648, 9.716996352360304),
      89.93522606117693: (None, 1.9539298306378146, 9.685594550717115),
      89.95748684271483: (None, 1.9540373139758336, 9.666446734912055),
      89.95951082332965: (None, 1.9540470851883809, 9.664707623507722),
      89.96153484948258: ("90.00000000000003", None, 9.66296874515255),
      89.97570430770752: ("90.00000000000003", None, 9.650804133773862),
      89.99190070705161: ("90.00000000000003", None, 9.636917530515793),
      89.99999999999997: ("90.00000000000003", None, 9.629980555033582),
      90.0: ("90.00000000000003", None, 9.629980555033592)}),
    # upper bound: libm's x 0.04084445256892068, outside the platform's 0.04084445256892067
    ("lin", 0.4054651081081644, 1.0986122886681098, 0.6931471805599453, "LOG10",
     {"type": "normal", "parameters": [0.6931471805599453, 0.3]},
     {1.0979800585862967: (None, 0.04059445256892069, 2138.222348404963),
      1.0982076194908854: (None, 0.040684452568920705, 2137.964087400551),
      1.0983467077050677: (None, 0.0407394525689207, 2137.80621811393),
      1.09835935296164: (None, 0.040744452568920696, 2137.7918821150847),
      1.098371998363797: (None, 0.04074945256892065, 2137.7775250578215),
      1.0984605202554096: (None, 0.04078445256892065, 2137.6770591556615),
      1.0985616968674605: (None, 0.04082445256892063, 2137.5622164362294),
      1.0986122886681098: (None, 0.04084445256892067, 2137.5048159757443)}),
    # lower bound: libm's x -0.7391619794899374, outside the platform's -0.7391619794899373
    ("lin", 0.1823215567939546, 2.4849066497880004, 1.3862943611198906, "LOG10",
     {"type": "normal", "parameters": [1.3862943611198906, 0.5]},
     {0.1823215567939546: ("0.18232155679395456", None, 491.77755517191304),
      0.18232155679395462: ("0.18232155679395456", None, 491.7775551719132),
      0.18232995320526377: ("0.18232155679395456", None, 491.81287943792097),
      0.18234674718793362: ("0.18232155679395456", None, 491.88354584776044),
      0.18236144319166872: ("0.18232155679395456", None, 491.94538950706317),
      0.18236354271745772: (None, -0.7390619794899373, 491.95422345409315),
      0.18236564226741853: (None, -0.7390569794899373, 491.9630731257448),
      0.18238873891240714: (None, -0.7390019794899373, 492.0602723431768),
      0.18242653973227552: (None, -0.7389119794899374, 492.2193639160282)}),
    # lower bound: libm's x 0.2066742274911189, inside the platform's 0.20667422749111888
    ("lin", 1.6094379124341003, 3.912023005428146, 2.70805020110221, "LOG10",
     {"type": "normal", "parameters": [2.70805020110221, 0.5]},
     {1.6094379124341003: (None, 0.20667422749111888, 2438.5119387949494),
      1.609512031495647: (None, 0.20669422749111888, 2438.5535187553924),
      1.6096602798590602: (None, 0.2067342274911189, 2438.6365951755024),
      1.6097900083782133: (None, 0.20676922749111887, 2438.709249973649),
      1.6098085418772812: (None, 0.20677422749111887, 2438.719628735119),
      1.6098270755897253: (None, 0.20677922749111888, 2438.7300119266406),
      1.6100309605101284: (None, 0.20683422749111888, 2438.8441503952226),
      1.6103646460802117: (None, 0.20692422749111886, 2439.0309125598915)}),
]


@GLIBC_ONLY
def test_sbmlsims_stencil_box_is_libms_and_its_mean_the_platforms():
    """HIGH of the seventh review: sbmlsim moves its stencil inside libm's x of the bounds, not the platform's, and
    reports the platform's x; the core's box is libm's too, and the core is evaluated at the platform's x clipped into
    it, so a parameter set on such a bound answers (an x outside the core's box raises InputError)."""
    for scale, lo, hi, nominal, setting, prior, points in SBMLSIM_LIBM_BOX:
        s = dataclasses.replace(TIGHT, parameter_scale=setting)
        p = load_core(_independent_document(scale, lo, hi, nominal, prior), s, scales="sbmlsim")[0]
        sc = p.core.parameter_scales[0]
        libm = _core.libm_to_scale([lo, hi], [sc, sc]).tolist()
        assert libm == [p.core.bounds[0][0], p.core.bounds[1][0]], (lo, hi)  # the core's box is libm's
        ln = {"log": math.log, "log10": math.log10}[sc]
        assert libm != [ln(lo), ln(hi)], (lo, hi)  # an ulp from the platform's at one edge
        for k, (value, mean, fisher) in points.items():
            ps = ParameterSetLike(sid="p", values={"k": k})
            x = ln(k)  # sbmlsim's x, the platform's (an ulp outside the core's box at some bounds)
            f = backend.fisher_information(p, s, ps)
            # sbmlsim's Fisher is the less accurate one (docs/INTEGRATION.md: off by 2e-6 to 7e-6 in an sd)
            assert f.x.tolist() == [x] and f.matrix[0, 0] == pytest.approx(fisher, rel=1e-5), (lo, hi, k)
            assert _laplace_outcome(p, s, {"k": k}) == (None if value is None else _UNDEF.format(value)), (lo, hi, k)
            if value is None:
                assert backend.posterior_laplace(p, s, ps).mean.tolist() == [mean] == [x], (lo, hi, k)


#: sbmlsim 0.84.0's refusal to build a normal or log-normal prior (posterior), measured outside the tests on invented
#: problems: (v1 scale, lb, ub, prior type, mean, sd, refused); the backend's rule is reconstructed from 279 of these
SBMLSIM_REFUSED_PRIORS = [
    ("lin", 0.0005, 10.0, "normal", 0.0004, 0.001, True), ("lin", 0.0005, 10.0, "normal", 0.0005, 0.001, False),
    ("lin", 0.0005, 10.0, "normal", 0.0004, 10.0, False), ("lin", 0.0005, 10.0, "normal", -1.0, 0.001, True),
    ("lin", 0.0005, 10.0, "normal", -1.0, 100.0, False), ("lin", 0.0005, 10.0, "normal", 1e6, 1.0, True),
    ("lin", 0.0005, 10.0, "normal", 1.0, 0.001, False), ("lin", 0.0005, 10.0, "normal", 11.0, 0.1, True),
    ("lin", 0.0005, 10.0, "normal", 11.0, 0.2, False), ("log10", 0.0005, 10.0, "normal", 0.00049, 0.001, True),
    ("log", 0.0005, 10.0, "normal", 0.0004, 0.1, True), ("log", 0.0005, 10.0, "normal", 0.0004, 0.2, False),
    ("lin", 0.0, 1.0, "normal", -0.829, 0.1, False), ("lin", 0.0, 1.0, "normal", -0.8295, 0.1, True),
    ("lin", 0.0, 1.0, "normal", 4.3, 0.1, False), ("lin", 0.0, 1.0, "normal", 4.4, 0.1, True),
    ("lin", 0.0, 77.1, "normal", -1e-12, 1.0, False), ("lin", 0.0, 77.2, "normal", -1e-12, 1.0, True),
    ("lin", 0.0, 7680.0, "normal", -1e-10, 100.0, False), ("lin", 0.0, 7700.0, "normal", -1e-10, 100.0, True),
    ("lin", 0.0005, 10.0, "parameterScaleNormal", -4.0, 0.1, True),
    ("log", 0.0005, 10.0, "parameterScaleNormal", -4.0, 0.1, False),
    ("log10", 0.0005, 10.0, "parameterScaleNormal", -4.0, 0.1, True),
    ("log", 0.1, 10.0, "parameterScaleNormal", -2.4, 0.1, True),
    ("log", 0.1, 10.0, "parameterScaleNormal", -2.4, 0.2, False),
    ("log", 0.1, 10.0, "parameterScaleNormal", -3.2, 0.1, True),
    ("log", 0.1, 10.0, "parameterScaleNormal", 3.2, 0.1, False),
    ("log", 0.1, 1000.0, "parameterScaleNormal", -2.4, 0.15, True),
    ("log10", 0.1, 1000.0, "parameterScaleNormal", -1.05, 0.06, True),
    ("log10", 0.1, 1000.0, "parameterScaleNormal", -1.05, 0.2, False),
    ("log", 1e-20, 10.0, "parameterScaleNormal", -45.5, 1.0, False),
    ("log", 1e-20, 10.0, "parameterScaleNormal", -46.5, 1.0, True),
]

def _mass_underflows(scale: str, lo: float, hi: float, kind: str, mu: float, sd: float) -> bool:
    """Whether a normal prior's mass between the bounds (of its variable: θ, or the scale for parameterScaleNormal)
    is 0 in double precision, from the tail away from the mean (crates/pkt-problem/src/prior.rs refuses it)."""
    if kind == "parameterScaleNormal" and scale != "lin":
        f = math.log if scale == "log" else math.log10
        lo, hi = f(lo), f(hi)
    q = lambda z: 0.5 * math.erfc(z / math.sqrt(2.0))  # noqa: E731, the upper tail
    a, b = (lo - mu) / sd, (hi - mu) / sd
    mass = q(a) - q(b) if a >= 0.0 else q(-b) - q(-a) if b <= 0.0 else 1.0 - q(-a) - q(b)
    return mass == 0.0


_REFUSED = ("'{}': sbmlsim-core does not fit the problem: The document fitproblem/1 has the prior '{}' of '{}', which "
            "the engine does not evaluate.")


@GLIBC_ONLY
def test_sbmlsims_refusal_to_build_a_prior_is_reproduced():
    """LOW d of the seventh review: sbmlsim-core refuses a normal or log-normal prior whose mean is outside the bounds
    where its mass between them or its density at their midpoint is 0 (posterior only; the first estimated
    parameter in table order; not a fixed one)."""
    for scale, lo, hi, kind, mu, sd, refused in SBMLSIM_REFUSED_PRIORS:
        doc = one_state_document(scale, lo, hi, nominal=0.5 * (lo + hi), prior={"type": kind, "parameters": [mu, sd]})
        name = "log-normal" if kind == "parameterScaleNormal" and scale != "lin" else "normal"
        if refused:
            with pytest.raises(backend.PriorRefusedError) as e:
                load_core(doc, TIGHT, opid="PetabExperiment", scales="sbmlsim")
            assert str(e.value) == _REFUSED.format("PetabExperiment", name, "k") and isinstance(e.value, ValueError)
            # sbmlsim builds it for the likelihood (the backend's problem has no priors there); the document's own
            # scales are the core's priors, truncated at the bounds: refused where the mass there underflows
            load_core(doc, dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD), scales="sbmlsim")
            if _mass_underflows(scale, lo, hi, kind, mu, sd):
                with pytest.raises(_core.InvalidError, match="no mass inside the bounds"):
                    load_core(doc, TIGHT)
            else:
                load_core(doc, TIGHT)
        else:
            load_core(doc, TIGHT, scales="sbmlsim")
    # two refused priors: the first in table order; a fixed parameter's prior is not built (measured)
    k3 = {"type": "normal", "parameters": [-5.0, 0.1]}
    for first, want in (({"type": "normal", "parameters": [-0.9, 0.1]}, "k"),
                        ({"type": "normal", "parameters": [0.5, 0.2]}, "k3")):
        doc = _with_k3(one_state_document("lin", 0.0, 1.0, prior=first), k3, lower=0.0, upper=2.0, scale="lin")
        with pytest.raises(backend.PriorRefusedError, match=f"of '{want}', which"):
            load_core(doc, TIGHT, scales="sbmlsim")
        doc["parameters"][-1]["estimate"] = False
        if want == "k3":
            load_core(doc, TIGHT, scales="sbmlsim")
    p = load_core(one_state_document("lin", 0.0, 1.0, prior={"type": "normal", "parameters": [-0.9, 0.1]}),
                  dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD), scales="sbmlsim")[0]
    with pytest.raises(backend.PriorRefusedError):  # initialize under posterior refuses it as sbmlsim's would
        p.initialize(TIGHT)


#: sbmlsim 0.84.0's str of its error for the problem id '007': jsonschema's ValidationError (measured)
SBMLSIM_ID_007 = (
    "'007' does not match '^[a-zA-Z_]\\\\w*$'\n"
    '\n'
    "Failed validating 'pattern' in schema['properties']['id']:\n"
    "    {'type': 'string',\n"
    "     'description': 'Identifier of the PEtab problem.\\n'\n"
    "                    '\\n'\n"
    "                    'This is optional and has no effect on the PEtab '\n"
    "                    'problem itself.\\n',\n"
    "     'pattern': '^[a-zA-Z_]\\\\w*$'}\n"
    '\n'
    "On instance['id']:\n"
    "    '007'")


def test_an_id_failing_petabs_pattern_is_jsonschemas_error_as_sbmlsims(tmp_path, monkeypatch):
    """LOW c of the seventh review: where jsonschema is importable (the test extra), the error of an id failing the
    pattern is jsonschema's ValidationError as sbmlsim's (its name, message and str, not a ValueError), and an
    InputError; without jsonschema, a PetabIdError (a ValueError) with sbmlsim's message."""
    import sys

    import jsonschema

    d = tmp_path / "petab"
    write_petab_v1(d)
    body = (d / "problem.yaml").read_text()
    for given in ("''", "'007'", "'a-b'", "'a b'", "'é1'"):
        (d / "problem.yaml").write_text(f"id: {given}\n" + body, encoding="utf-8")
        with pytest.raises(jsonschema.ValidationError) as e:
            backend.load_petab(d)
        value = given.strip("'")
        assert e.value.message == f"{value!r} does not match '^[a-zA-Z_]\\\\w*$'"
        assert type(e.value).__name__ == "ValidationError" and e.value.validator == "pattern"
        assert isinstance(e.value, _core.InputError) and not isinstance(e.value, ValueError)
        if value == "007":
            assert str(e.value) == SBMLSIM_ID_007
        monkeypatch.setitem(sys.modules, "jsonschema", None)  # not importable
        with pytest.raises(backend.PetabIdError) as e2:
            backend.load_petab(d)
        assert str(e2.value) == e.value.message and not isinstance(e2.value, jsonschema.ValidationError)
        monkeypatch.undo()
    (d / "problem.yaml").write_text("id: 123\n" + body)
    with pytest.raises(backend.PetabIdError) as e:  # pydantic's ValidationError in sbmlsim, a ValueError as this
        backend.load_petab(d)
    assert isinstance(e.value, ValueError) and not isinstance(e.value, jsonschema.ValidationError)


# --- the harness review of d343df8: a given fisher over a singular data Fisher; a measurement naming no condition ---

#: sbmlsim 0.84.0's posterior_laplace (likelihood, rtol 1e-12) of _independent_document("log10", 1e-3, 100, 0.5) with
#: k3 (log10 [0.0005, 5], estimated, no prior), which the model does not use, at k = 0.48, k3 = 0.5, a full-rank matrix
#: given in its fisher (measured outside the tests): name -> (the matrix, sbmlsim's covariance); its problems none
SBMLSIM_GIVEN_FULL_RANK = {
    "diag": ([[2566.674410206564, 0.0], [0.0, 4.0]],
              [[0.00038960921417357364, 0.0], [0.0, 0.25]]),
    "coupled": ([[2566.674410206564, 0.5], [0.5, 4.0]],
              [[0.00038961870161333383, -4.870233770166673e-05], [-4.870233770166673e-05, 0.25000608779221273]]),
}


def test_a_given_full_rank_fisher_over_a_singular_data_fisher_is_sbmlsims_posterior():
    """The core's own data Fisher has a zero column (k3); a given full-rank matrix is the curvature, as sbmlsim's:
    the core's own Laplace of its singular Fisher does not refuse (it raised InputError)."""
    prior = {"type": "parameterScaleNormal", "parameters": [-1.0, 0.5]}
    doc = _with_k3(_independent_document("log10", 1e-3, 100.0, 0.5, prior), None, lower=0.0005, upper=5.0, scale="log10")
    s = dataclasses.replace(TIGHT, objective=ObjectiveType.LIKELIHOOD)
    p = load_core(doc, s, scales="sbmlsim")[0]
    ps = ParameterSetLike(sid="p", values={"k": 0.48, "k3": 0.5})
    f = backend.fisher_information(p, s, ps)
    assert f.matrix[:, 1].tolist() == [0.0, 0.0] and f.matrix[1, :].tolist() == [0.0, 0.0]  # k3: no data
    with pytest.raises(backend.UnconstrainedError, match=r"of \[\['k3'\]\]"):  # without the matrix, as sbmlsim's
        backend.posterior_laplace(p, s, ps, fisher=f)
    for name, (matrix, covariance) in SBMLSIM_GIVEN_FULL_RANK.items():
        post = backend.posterior_laplace(p, s, ps, fisher=dataclasses.replace(f, matrix=np.array(matrix)))
        np.testing.assert_allclose(post.covariance, covariance, rtol=1e-12, atol=0, err_msg=name)
        assert post.covariance.tolist() == post.covariance.T.tolist() == post.document["covariance"], name
        assert post.standard_deviations.tolist() == np.sqrt(np.diag(post.covariance)).tolist(), name
        assert post.mean.tolist() == p.to_scale([0.48, 0.5]).tolist() and post.problems == [], name
    with pytest.raises(_core.InputError, match="covariance"):  # the binding checks a covariance given
        p.core.posterior_json(p.to_scale([0.48, 0.5]), rank_tolerance=0.0, covariance=np.eye(3))


def _one_condition_document() -> dict:
    """blowup_document with one condition c (u = 1) which no measurement names: three measurements without, two
    pre-equilibrated in c. The pre-equilibration of A' = k1 u A^2 finds no rest state (it fails at every x); the
    experiment without one, at k1 = 0.1, blows up only at t = 10, after its last time 2."""
    doc = blowup_document()
    doc["conditions"] = [{"id": "c", "constants": {"u": 1.0}}]
    plain = [{"observable": "obsA", "time": t, "value": y} for t, y in ((0.5, 1.06), (1.0, 1.10), (2.0, 1.27))]
    pre = [{"observable": "obsA", "time": t, "value": y, "preequilibration": "c"} for t, y in ((0.5, 1.06), (1.0, 1.10))]
    doc["measurements"] = plain + pre
    return doc


def test_a_failed_experiment_of_measurements_naming_no_condition_leaves_the_others_rows():
    """A measurement without a condition is in the experiment of the problem's single condition (the core's rule):
    when the pre-equilibrated experiment fails, the other one's residual and Jacobian rows are its own."""
    doc = _one_condition_document()
    p = load_core(doc)[0]
    assert [(e["condition"], e["preequilibration_condition"]) for e in p.core.experiments] == [("c", None), ("c", "c")]
    assert [rows.tolist() for rows, _ in p._experiment_problems()] == [[0, 1, 2], [3, 4]]
    x = p.to_scale([0.1, 0.02])
    with pytest.raises(_core.SolveFailedError, match="pre-equilibration"):
        p.core.residuals(x)
    alone = dict(doc, measurements=doc["measurements"][:3])  # the successful experiment's problem
    q = load_core(alone)[0]
    r = p.residuals(x)
    assert p._last_evaluation_failed
    j = p.optimizer_jacobian(x)
    assert r[3:5].tolist() == [FAILED_RESIDUAL] * 2 and (j[3:5] == 0.0).all()
    assert hexes(r[:3]) == hexes(q.residuals(x)[:3]) and hexes(j[:3]) == hexes(q.optimizer_jacobian(x)[:3])
    (tr,) = p.core.simulate(x, selections=["obsA"], experiments=[0], **p.settings.simulation())
    at = dict(zip(tr["times"].tolist(), tr["values"][:, 0]))
    assert hexes(r[:3]) == hexes([(at[m["time"]] - m["value"]) / 0.1 for m in doc["measurements"][:3]])  # sbmlsim's sign
    assert r[5] == (0.1 - 0.1) / 1.0 and j[5].tolist() == [1.0, 0.0]  # the prior row


def test_noise_that_varies_with_x_has_scale_rows_on_the_surface():
    # the measurement rows in sbmlsim's sign, then the scale rows as the core has them, then the prior rows; the
    # comparison with sbmlsim is test_sbmlsim_fit.py's
    doc = decay_document()
    doc["model"]["observables"][0]["noise"] = ["*", 0.05, "k2"]  # k2 is estimated
    core = _core.Problem.from_json(json.dumps(doc))
    n, n_scale = len(doc["measurements"]), core.n_scale_rows
    assert n_scale == n // 2 and core.n_residuals == n + n_scale + 2
    assert core.scale_row_measurements == [k for k, m in enumerate(doc["measurements"])
                                           if m["observable"] == doc["model"]["observables"][0]["id"]]
    p = load_core(doc)[0]
    x = core.x_nominal
    own = core.residuals(x, **p.settings.simulation())
    own[:n] *= -1.0
    assert hexes(p.residuals(x)) == hexes(own)
    assert p.optimizer_jacobian(x).shape == (core.n_residuals, core.n_x)
    assert _core.Problem.from_json(json.dumps(decay_document())).n_scale_rows == 0
