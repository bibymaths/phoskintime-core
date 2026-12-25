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
LN10 = math.log(10.0)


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
    # k1's parameterScaleNormal prior on ln: PEtab v2's log-normal density (test_sbmlsim_reads_log_scale_priors_...)
    q = sbmlsim_scales(decay_doc)["parameters"][0]
    assert q["scale"] == "log10" and q["prior"] == {"type": "parameterScaleNormal",
                                                     "parameters": [(-0.2 - 4.0) / LN10, 2.0 / LN10]}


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
    density of θ: ln θ ~ N(m, d) (m, d = μ, σ times ln 10 for log10) with its 1/θ. The core's prior after
    sbmlsim_scales gives exactly that, plus the constant C = ln s + m - d²/2 (s: ln θ per unit of the scale
    searched): nll + C = PEtab v1's nll + ln θ (+ ln ln 10 for a log10 prior), and the MAP is the log-normal's mode."""
    doc = _with_k1(decay_doc, v1_scale, mu, sd)
    f = LN10 if v1_scale == "log10" else 1.0
    m, d = mu * f, sd * f
    s = LN10 if setting is ParameterScaleType.LOG10 else 1.0
    C = math.log(s) + m - d * d / 2
    settings = from_petab_settings(parameter_scale=setting)
    p, ref = load_core(doc, settings, scales="sbmlsim")[0], load_core(doc, settings)[0]
    assert p.scales[0] == ("log10" if s == LN10 else "log") and ref.scales[0] == v1_scale
    for theta in ([0.6, 0.4, 1.8], [0.05, 0.9, 3.0], [3.0, 0.2, 0.5]):
        lhs = p.cost_least_square(p.to_scale(theta)) + C
        rhs = ref.cost_least_square(ref.to_scale(theta)) + math.log(theta[0]) + (math.log(LN10) if f != 1.0 else 0.0)
        assert lhs == pytest.approx(rhs, rel=1e-12, abs=1e-12), theta
    # the prior alone (k1 estimated, no measurements): its MAP is the log-normal's mode exp(m - d²); PEtab v1's
    # density on the scale has its mode at exp(m)
    only = json.loads(json.dumps(doc))
    only["measurements"] = []
    for q in only["parameters"][1:]:
        q["estimate"] = False
    for scales, mode in (("sbmlsim", math.exp(m - d * d)), ("document", math.exp(m))):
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
    of PEtab v2, as sbmlsim does: cost and MAP as sbmlsim's (apart from the constant C)."""
    write_petab_v1(tmp_path)
    p, s = backend.load_petab(tmp_path)
    assert p.scales == ["log10"] and s.parameter_scale == "log10"
    settings = from_petab_settings(relative_tolerance=1e-12, absolute_tolerance=1e-14)
    p = backend.load_petab(tmp_path, settings)[0]
    ref = backend.load_petab(tmp_path, settings, scales="document")[0]  # PEtab v1: normal density of ln θ
    assert ref.scales == ["log"]
    C = math.log(LN10) - 1.0 - 0.25 / 2
    for theta in (0.2, 0.5, 0.9):
        assert p.cost_least_square(p.to_scale([theta])) + C == pytest.approx(
            ref.cost_least_square(ref.to_scale([theta])) + math.log(theta), rel=1e-12)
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
