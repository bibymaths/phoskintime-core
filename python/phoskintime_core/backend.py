"""phoskintime-core as PhosKinTime's fit backend: an object with the surface PhosKinTime calls on sbmlsim's problem,
backed by the compiled module ``phoskintime_core._core`` (crate ``crates/pkt-py``).

PhosKinTime (v0.7.4, and the SciPy engine of v0.7.5) loads sbmlsim's problem with
``exchange.petab.load_sbmlsim(yaml) -> (problem, settings)`` and then uses, on the problem:

- ``parameters`` (each ``pid``, ``lower_bound``, ``upper_bound``, a writable ``start_value``), ``pids``, ``bounds``,
  ``opid``;
- ``initialize(settings)`` (settings: ``objective``, ``relative_tolerance``, ``absolute_tolerance``,
  ``loss_function``, ``residual``, changed with ``dataclasses.replace``);
- ``to_scale(values)``, ``from_scale(x)``, ``residuals(x)``, ``optimizer_jacobian(x)``, ``cost_least_square(x)``,
  ``_last_evaluation_failed``, ``start_values(n, sampling=, seed=)``, ``prior_correlation``;

and passes it to sbmlsim's ``run_optimization``, ``fisher_information``, ``posterior_laplace`` and
``profile_likelihood``. :func:`load_core` is the counterpart of ``load_sbmlsim`` for a ``phoskintime-core-problem/1``
document, :func:`load_petab` for PhosKinTime's PEtab v1 export (through ``petab_import.from_petab``, which needs
python-libsbml); both return ``(CoreProblem, Settings)``. :func:`fisher_information` and :func:`posterior_laplace`
take sbmlsim's arguments. The fit itself is :meth:`CoreProblem.fit` (the core's multistart, ``ptrf`` by default)
in place of ``run_optimization``. What is not covered is listed in :data:`SBMLSIM_SURFACE` and
``docs/INTEGRATION.md``.

x ("the optimizer's space") is on the parameters' scales (``lin``, ``log`` = ln, ``log10``). Values (``start_value``,
``bounds``, ``start_values``, a ParameterSet) are in the model's units. Which scale a parameter is searched on
(``scales=``): ``"document"`` takes the problem document's scale of every parameter, the default of
:func:`load_core` (every parameter has its own scale, which in sbmlsim takes precedence over the settings'
``parameter_scale``); ``"sbmlsim"`` applies sbmlsim's rule for a PEtab v2 problem, which has no scales: an estimated
parameter whose lower bound is not positive is searched on ``lin``, every other one on the settings'
``parameter_scale`` (sbmlsim's default ``log10``). It is the default of :func:`load_petab`, because PhosKinTime's
sbmlsim steps read the PEtab v2 conversion of its PEtab v1 export, which drops the v1 ``parameterScale``. The
priors then are PEtab v2's too (densities of the linear value; :func:`sbmlsim_scales`): a ``parameterScaleNormal``
prior of a log-scale parameter is sbmlsim's log-normal prior, exactly up to a constant, and what the core's priors
cannot give is refused naming the parameter.

Objectives: ``posterior`` uses every residual row of the problem (measurements, then the normal priors);
``likelihood`` the measurement rows (the core's problem without its priors). ``residuals`` and
``optimizer_jacobian`` give the measurement rows in sbmlsim's sign, prediction minus data (the negative of the
core's own calls, ``evaluate`` and ``core``). sbmlsim's weighted least squares, its
weights, losses other than ``linear``, residuals other than ``absolute``, error models, a first step and data before
a change are not in the core: a setting other than its default raises ``UnsupportedError`` naming it, as does a
field :class:`Settings` does not know.

A failed simulation is what sbmlsim makes of it: the residuals of the measurements of the failed experiments are
``FAILED_RESIDUAL`` (1e3), the other experiments' and the priors' rows are computed, ``_last_evaluation_failed`` is
set, ``cost_least_square`` is infinite, and the rows of the failed experiments in ``optimizer_jacobian`` are 0. A
residual which is not finite fails the evaluation the same way. Every other error raises. The object is not shared
between processes: create one per process (it pickles).
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from . import _core
except ImportError as exc:  # pragma: no cover - only without the compiled module
    raise ImportError(
        "phoskintime_core._core (the compiled module) is not available: build it with maturin "
        "(`maturin develop --release`, see pyproject.toml), or use sbmlsim, the fallback"
    ) from exc

from ._core import CoreError, InputError, InvalidError, Problem, SolveFailedError, UnsupportedError

__all__ = [
    "CoreError", "InputError", "InvalidError", "SolveFailedError", "UnsupportedError", "Problem",
    "Settings", "Parameter", "CoreProblem", "FisherResult", "LaplacePosterior", "SBMLSIM_SURFACE", "FAILED_RESIDUAL",
    "load", "load_core", "load_petab", "sbmlsim_scales", "fisher_information", "posterior_laplace",
]

_DEFAULTS = _core.default_options()

#: the residual of a measurement whose simulation failed or whose residual is not finite: sbmlsim's
#: ``LIKELIHOOD_FAILURE_RESIDUAL`` (sbmlsim-core's ``FAILED_RESIDUAL``)
FAILED_RESIDUAL = 1e3

#: sbmlsim's ``ParameterScaleType`` names and the core's scale names
_SCALES = {"linear": "lin", "lin": "lin", "log": "log", "log10": "log10"}


def _choice(v: Any) -> str:
    """The lower-case name of an option given as a string or an enum member (sbmlsim's option enums)."""
    return str(getattr(v, "name", v)).lower()


def _tolerance(v: Any) -> float:
    """The core's one absolute tolerance of sbmlsim's ``absolute_tolerance``: a number, or its ``AbsoluteTolerance``
    (``amount``, ``concentration``, ``other``, ``ids``, ``relative``, ``scales``) with one value for every kind and
    neither overrides by state nor tolerances relative to a scale."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    kinds = [getattr(v, k, None) for k in ("amount", "concentration", "other")]
    if any(k is None for k in kinds):
        raise UnsupportedError(f"unsupported: absolute_tolerance {v!r} (a number or sbmlsim's AbsoluteTolerance)")
    ids, scales = dict(getattr(v, "ids", ()) or ()), dict(getattr(v, "scales", ()) or ())
    relative = getattr(v, "relative", None)
    if len({float(k) for k in kinds}) != 1 or ids or scales or relative is not None:
        raise UnsupportedError(
            f"unsupported: absolute_tolerance per kind of state, per state or relative to a scale ({v}): the core "
            "has one absolute tolerance for every state")
    return float(kinds[0])


@dataclass
class Settings:
    """sbmlsim's ``FitSettings`` as the core takes them (same field names, so ``dataclasses.replace`` works), plus
    the core's integration method and step limit. Defaults: sbmlsim's, except the tolerances (the core's fit
    defaults, ``_core.default_options()``) and the objective ``posterior``. :meth:`of` reads sbmlsim's own settings.
    """

    residual: Any = "absolute"
    parameter_scale: Any = "log10"
    loss_function: Any = "linear"
    weighting_curves: Any = ()
    weighting_points: Any = "no_weighting"
    relative_tolerance: float = _DEFAULTS["rtol"]
    absolute_tolerance: Any = _DEFAULTS["atol"]
    initial_time_step: float = 0.0
    data_at_change: Any = "after"
    objective: Any = "posterior"
    count_weighting: Any = "row"
    error_model: Any = None
    method: str = _DEFAULTS["method"]
    max_steps: int = _DEFAULTS["max_steps"]

    @classmethod
    def of(cls, settings: Any) -> "Settings":
        """Settings from ``None`` (the defaults), this class, or sbmlsim's ``FitSettings`` (a dataclass; fields it
        lacks take the defaults), every field checked: what the core does not have raises ``UnsupportedError``
        naming the setting. A field this class does not know (a misspelled name, or a setting of a newer sbmlsim)
        raises ``UnsupportedError`` naming it, and anything else (a dict, an object with attributes) ``TypeError``:
        no setting is ignored."""
        base = cls()
        if settings is None:
            src = base
        elif isinstance(settings, cls):
            src = settings
        elif dataclasses.is_dataclass(settings) and not isinstance(settings, type):
            unknown = [f.name for f in dataclasses.fields(settings) if f.name not in cls.__dataclass_fields__]
            if unknown:
                raise UnsupportedError(
                    f"unsupported: {type(settings).__name__} field(s) {', '.join(map(repr, unknown))}: not settings "
                    f"the core knows ({', '.join(cls.__dataclass_fields__)})")
            src = settings
        else:
            names = (list(settings) if isinstance(settings, Mapping) else
                     [n for n in dir(settings) if not n.startswith("_") and not callable(getattr(settings, n))])
            unknown = [str(n) for n in names if n not in cls.__dataclass_fields__]
            raise TypeError(
                f"settings: sbmlsim's FitSettings, this module's Settings or None, not {type(settings).__name__}"
                + (f" (with {', '.join(map(repr, unknown))}, which are not settings)" if unknown else "")
                + "; dataclasses.replace(Settings(), **fields) makes Settings from field values")
        s = cls(**{k: getattr(src, k, getattr(base, k)) for k in cls.__dataclass_fields__})
        for k in ("residual", "parameter_scale", "loss_function", "weighting_points", "data_at_change", "objective",
                  "count_weighting"):
            setattr(s, k, _choice(getattr(s, k)))
        s.weighting_curves = tuple(_choice(w) for w in (s.weighting_curves or ()))
        refuse = {
            "objective": (s.objective not in ("likelihood", "posterior"),
                          "the core has the likelihood and the posterior, not sbmlsim's weighted least squares"),
            "parameter_scale": (s.parameter_scale not in _SCALES, "linear, log or log10"),
            "loss_function": (s.loss_function != "linear", "the core has the linear loss"),
            "residual": (s.residual != "absolute", "the core has the absolute residuals"),
            "weighting_curves": (bool(s.weighting_curves), "the core has no weights (and sbmlsim's likelihood and "
                                                           "posterior read none)"),
            "weighting_points": (s.weighting_points != "no_weighting", "the core has no weights"),
            "count_weighting": (s.count_weighting != "row", "the core has no weights"),
            "error_model": (s.error_model is not None, "the core reads the noise of the problem document"),
            "initial_time_step": (float(s.initial_time_step) != 0.0, "the core chooses its first step"),
            "data_at_change": (s.data_at_change != "after", "the core's outputs at a change are the state after it "
                                                            "(PEtab's semantics)"),
        }
        for name, (bad, why) in refuse.items():
            if bad:
                raise UnsupportedError(f"unsupported: {name} = {getattr(s, name)!r} ({why})")
        s.relative_tolerance = float(s.relative_tolerance)
        s.absolute_tolerance = _tolerance(s.absolute_tolerance)
        s.initial_time_step = float(s.initial_time_step)
        return s

    def simulation(self) -> dict:
        """The simulation keyword arguments of the compiled module's calls."""
        return {"rtol": self.relative_tolerance, "atol": self.absolute_tolerance, "method": self.method,
                "max_steps": int(self.max_steps)}


@dataclass
class Parameter:
    """An estimated parameter as sbmlsim's problem lists it: ``pid``, bounds and start in the model's units, and the
    scale it is searched on. Only ``start_value`` can change (the bounds are the problem document's)."""

    pid: str
    lower_bound: float
    upper_bound: float
    start_value: float
    scale: str

    def __setattr__(self, name: str, value: Any) -> None:
        if name != "start_value" and name in self.__dict__:
            raise AttributeError(f"{name} is fixed by the problem document (only start_value can change)")
        super().__setattr__(name, value)


def _source_text(source: Any) -> str:
    """The JSON text of a problem given as a path, ``os.PathLike``, JSON text or a dict."""
    if isinstance(source, Mapping):
        return json.dumps(source)
    if isinstance(source, os.PathLike):
        return Path(source).read_text(encoding="utf-8")
    if isinstance(source, str):
        return source if source.lstrip().startswith("{") else Path(source).read_text(encoding="utf-8")
    raise InputError(f"input: a problem is a path, JSON text or a dict, not {type(source).__name__}")


def load(source: Any) -> Problem:
    """The compiled module's :class:`Problem` of a ``phoskintime-core-problem/1`` document (path, JSON text or dict)."""
    return Problem.from_json(_source_text(source))


#: ln θ = factor × (θ on the scale)
_LN_FACTOR = {"log": 1.0, "log10": math.log(10.0)}


def _log_normal_prior(q: dict, prior: dict, scale: str, correlated: set) -> dict:
    """The core's prior of a ``parameterScaleNormal`` prior of a log-scale parameter, as PEtab v2 (``petab1to2``)
    and so sbmlsim read it: the log-normal density of θ, ln θ ~ N(m, d), with ``m``, ``d`` the prior's mean and sd
    in units of ln (times ln 10 for ``log10``), and its Jacobian 1/θ. As a function of v = ln θ / s (``scale``, the
    scale searched, s its factor) its negative logarithm is ``½ ((v - μ') / σ')² + ln σ' + ½ ln 2π + C`` with
    ``μ' = (m - d²) / s``, ``σ' = d / s`` and ``C = ln s + m - d² / 2``: the core's ``parameterScaleNormal`` (μ', σ')
    on that scale, exactly, plus a constant (``docs/INTEGRATION.md``). Refused, naming the parameter and the
    prior, where the core's priors cannot give that density: a ``parameterScaleUniform`` prior (a log-uniform
    density, -ln of which is linear in v), a parameter searched on ``lin`` (lower bound not positive), and a
    parameter in a ``prior_correlation`` (the core would correlate the shifted scores, not the log-normal's)."""
    kind, pid, old = prior["type"], q["id"], q["scale"]
    where = f"parameter '{pid}': a {kind} prior on the {old} scale"
    if kind != "parameterScaleNormal":
        raise UnsupportedError(
            f"unsupported: {where} is a log-uniform density of the parameter in PEtab v2 and sbmlsim (petab1to2), "
            "which the core's priors (normal, normal on the parameter's scale, uniform) cannot give; load with "
            "scales='document' for PEtab v1's uniform density on the scale, or give the prior on the linear value")
    if scale not in _LN_FACTOR:
        raise UnsupportedError(
            f"unsupported: {where} is a log-normal density of the parameter in PEtab v2 and sbmlsim, which the "
            f"core cannot give on the {scale} scale sbmlsim searches it on (a lower bound that is not positive, or "
            "parameter_scale linear)")
    if pid in correlated:
        raise UnsupportedError(
            f"unsupported: {where} in a prior_correlation: its PEtab v2 density is log-normal, and the core would "
            "correlate the shifted scores of its converted prior, not the log-normal's; load with scales='document'")
    mu, sd = (float(v) for v in prior["parameters"])
    f = _LN_FACTOR[old]
    m, d = (mu * f, sd * f) if old == "log10" else (mu, sd)  # petab1to2: float(p) * math.log(10) for log10
    s = _LN_FACTOR[scale]
    return {**prior, "type": "parameterScaleNormal", "parameters": [(m - d * d) / s, d / s]}


def sbmlsim_scales(document: Mapping, parameter_scale: Any = "log10") -> dict:
    """The problem document as sbmlsim has the PEtab v2 conversion of a PEtab v1 problem.

    Scales (``sbmlsim.fit.petab_v2.reader``, ``_scale_of``; PEtab v2 has none): an estimated parameter whose lower
    bound is not positive is searched on ``lin``, every other one on ``parameter_scale``. Priors (PEtab v2 and
    sbmlsim define every prior as a density of the parameter's linear value; ``petab1to2`` converts the v1
    ``parameterScale*`` priors): ``normal`` and ``uniform`` are unchanged; ``parameterScaleNormal`` /
    ``parameterScaleUniform`` of a ``lin`` parameter become ``normal`` / ``uniform``; ``parameterScaleNormal`` of a
    ``log`` / ``log10`` parameter, a log-normal density of θ, becomes the core's prior that gives the same density
    up to a constant (:func:`_log_normal_prior`, which refuses what the core cannot give). Bounds and nominal values
    are unchanged (the document gives them in the model's units). Fixed parameters keep their scale and prior
    (a constant of the objective)."""
    scale = _SCALES.get(_choice(parameter_scale))
    if scale is None:
        raise UnsupportedError(f"unsupported: parameter_scale = {parameter_scale!r} (linear, log or log10)")
    doc = json.loads(json.dumps(document))
    correlated = {str(i) for c in doc.get("prior_correlation") or [] for i in c[:2]}
    for q in doc["parameters"]:
        if not q.get("estimate"):
            continue
        new = "lin" if not float(q["lower"]) > 0.0 else scale
        prior = q.get("prior")
        if prior and str(prior.get("type", "")).startswith("parameterScale"):
            if q["scale"] == "lin":
                linear = {"parameterScaleNormal": "normal", "parameterScaleUniform": "uniform"}.get(prior["type"])
                if linear is None:
                    raise UnsupportedError(f"unsupported: parameter '{q['id']}': objective prior {prior['type']}")
                q["prior"] = {**prior, "type": linear}
            else:
                q["prior"] = _log_normal_prior(q, prior, new, correlated)
        q["scale"] = new
    return doc


class CoreProblem:
    """sbmlsim's problem surface over a core :class:`Problem` (see the module docstring). ``core`` is the compiled
    problem, for the core's own calls (``evaluate``, ``simulate``, ``fit``, ``laplace``). ``problem``: a compiled
    :class:`Problem` or a problem document (dict, JSON text or path); ``scales``: ``"document"`` or ``"sbmlsim"``
    (see the module docstring)."""

    def __init__(self, problem: Any, settings: Any = None, *, opid: str = "core",
                 prior_correlation: Sequence | None = None, scales: str = "document"):
        text = problem.json if isinstance(problem, Problem) else _source_text(problem)
        self._document = json.loads(text)
        if scales not in ("document", "sbmlsim"):
            raise InputError(f"input: scales is 'document' or 'sbmlsim', not {scales!r}")
        self._scales = scales
        self.opid = str(opid)
        self._effective: dict | None = None
        self.core: Problem | None = None
        if prior_correlation is None:
            prior_correlation = self._document.get("prior_correlation") or []
        self._prior_correlation = [tuple(p) for p in prior_correlation]
        self._last_evaluation_failed = False
        self.parameters: list[Parameter] = []
        if isinstance(problem, Problem) and scales == "document":
            self._use(self._document, problem)
        self.initialize(settings)

    def __repr__(self) -> str:
        return f"CoreProblem(opid={self.opid!r}, {self.core!r}, objective={self.settings.objective!r})"

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_derived": {}}

    # --- the problems behind the surface --------------------------------------------------------------------------
    def _use(self, doc: dict, core: Problem | None = None) -> None:
        """Make ``doc`` (the document on the scales searched) the problem: compiled unless ``core`` is given; the
        parameters keep their start values."""
        self.core = Problem.from_json(json.dumps(doc)) if core is None else core
        self._effective = doc
        self._derived: dict = {}
        starts = {p.pid: p.start_value for p in self.parameters}
        lo, hi = self.core.bounds_linear
        self.parameters = [Parameter(pid, float(a), float(b), float(starts.get(pid, c)), sc) for pid, a, b, c, sc in
                           zip(self.core.parameter_ids, lo, hi, self.core.nominal_linear, self.core.parameter_scales)]

    def _derive(self, key: Any, change) -> Problem:
        """A problem of the effective document changed by ``change`` (same x, built once)."""
        if key not in self._derived:
            doc = json.loads(json.dumps(self._effective))
            change(doc)
            self._derived[key] = Problem.from_json(json.dumps(doc))
        return self._derived[key]

    def _has_priors(self) -> bool:
        return bool(self._effective.get("prior_correlation")) or any(q.get("prior") for q in
                                                                     self._effective["parameters"])

    def _data_problem(self) -> Problem:
        """The problem without its priors: the measurement rows, and the negative log-likelihood of the data (the
        core sums the data's terms first, so its ``nll`` is the data's part of the problem's, bit for bit)."""
        if not self._has_priors():
            return self.core

        def strip(doc: dict) -> None:
            for q in doc["parameters"]:
                q["prior"] = None
            doc.pop("prior_correlation", None)

        return self._derive("data", strip)

    def _prior_problem(self) -> Problem:
        """The problem without measurements: its residuals are the prior rows (no integration)."""
        return self._derive("priors", lambda doc: doc.__setitem__("measurements", []))

    def _experiment_problems(self) -> list[tuple[np.ndarray, Problem]]:
        """Per experiment of the problem, the rows of its measurements and the problem of those alone (no priors)."""
        if "experiments" not in self._derived:
            meas = self._effective["measurements"]
            out = []
            for ex in self.core.experiments:
                key = (ex["condition"], ex["preequilibration_condition"])
                rows = np.array([k for k, m in enumerate(meas)
                                 if (m.get("condition"), m.get("preequilibration")) == key], dtype=int)

                def only(doc: dict, rows=rows) -> None:
                    doc["measurements"] = [doc["measurements"][k] for k in rows]
                    for q in doc["parameters"]:
                        q["prior"] = None
                    doc.pop("prior_correlation", None)

                out.append((rows, self._derive(("experiment", key), only)))
            self._derived["experiments"] = out
        return self._derived["experiments"]

    def _objective_problem(self) -> Problem:
        return self._data_problem() if self.settings.objective == "likelihood" else self.core

    def _failed(self, x: Any, jacobian: bool) -> np.ndarray:
        """The rows of a failed evaluation, as sbmlsim makes them: per experiment whose simulation fails, its
        measurements' residuals ``FAILED_RESIDUAL`` and Jacobian rows 0; the other experiments' rows and the prior
        rows computed."""
        sim = self.settings.simulation()
        n = self.core.n_measurements
        out = np.zeros((self._rows, self.core.n_x)) if jacobian else np.full(self._rows, FAILED_RESIDUAL)
        if len(self.core.experiments) > 1:
            for rows, sub in self._experiment_problems():
                try:  # measurement rows: sbmlsim's sign (see _sbmlsim_sign)
                    out[rows] = -(sub.jacobian(x, **sim) if jacobian else sub.residuals(x, **sim))
                except SolveFailedError:
                    pass
        if self._rows > n:
            prior = self._prior_problem()
            out[n:] = prior.jacobian(x, **sim) if jacobian else prior.residuals(x, **sim)
        return out

    def _sbmlsim_sign(self, a: np.ndarray) -> np.ndarray:
        """Residual rows (or Jacobian rows) in sbmlsim's orientation: its measurement residuals are prediction minus
        data, ``(T(h) - T(y)) / σ``, the negative of the core's ``(T(y) - T(h)) / σ``; the prior rows are the core's
        (``(v - μ) / sd``; sbmlsim's prior rows have a form of their own). Negation is exact."""
        a = np.array(a, dtype=float)
        a[: self.core.n_measurements] *= -1.0
        return a

    def _sanitized(self, r: np.ndarray, failed: bool) -> np.ndarray:
        """sbmlsim's ``_sanitized``: a residual which is not finite is ``FAILED_RESIDUAL`` and fails the evaluation."""
        finite = np.isfinite(r)
        if not finite.all():
            r, failed = np.where(finite, r, FAILED_RESIDUAL), True
        self._last_evaluation_failed = bool(failed)
        return r

    # --- sbmlsim's surface -------------------------------------------------------------------------------------
    def initialize(self, settings: Any = None) -> None:
        """Take ``settings`` (sbmlsim's ``FitSettings`` or :class:`Settings`, checked by :meth:`Settings.of`): the
        objective, the tolerances and, with ``scales="sbmlsim"``, the ``parameter_scale`` (the problem is compiled
        again when the scales change)."""
        s = Settings.of(settings)
        doc = sbmlsim_scales(self._document, s.parameter_scale) if self._scales == "sbmlsim" else self._document
        if self._effective is None or doc != self._effective:
            self._use(doc)
        self.settings = s
        self._rows = self.core.n_measurements if s.objective == "likelihood" else self.core.n_residuals

    @property
    def pids(self) -> list[str]:
        """Ids of the estimated parameters, in the order of x."""
        return [p.pid for p in self.parameters]

    @property
    def scales(self) -> list[str]:
        """The scale every estimated parameter is searched on (``lin``, ``log``, ``log10``), in the order of x."""
        return list(self.core.parameter_scales)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) in the model's units, as the problem document gives them."""
        return self.core.bounds_linear

    @property
    def prior_correlation(self) -> list[tuple]:
        """The correlated priors of the problem document, ``[(a, b, rho), ...]`` (read only: they are part of the
        compiled problem)."""
        return list(self._prior_correlation)

    @prior_correlation.setter
    def prior_correlation(self, value: Any) -> None:
        raise UnsupportedError("unsupported: setting prior_correlation (it is read from the problem document: "
                               "prior_correlation.json beside the PEtab v1 problem.yaml)")

    def to_scale(self, values: Any) -> np.ndarray:
        """Model-unit values to x (the core's functions: ``to_scale(bounds)`` are the fit's bounds bit for bit)."""
        return self.core.to_scale(values)

    def from_scale(self, x: Any) -> np.ndarray:
        """x to model-unit values."""
        return self.core.from_scale(x)

    def residuals(self, x: Any) -> np.ndarray:
        """The residual rows of the objective at x, the measurement rows in sbmlsim's sign (prediction minus data,
        the negative of the core's); a failed evaluation as sbmlsim's (see the module docstring), with
        ``_last_evaluation_failed`` set."""
        try:
            r, failed = self._sbmlsim_sign(self.core.residuals(x, **self.settings.simulation())[: self._rows]), False
        except SolveFailedError:
            r, failed = self._failed(x, jacobian=False), True
        return self._sanitized(r, failed)

    def optimizer_jacobian(self, x: Any) -> np.ndarray:
        """d residuals / dx at x, ``(rows, n_x)``, from forward sensitivities (the sign of :meth:`residuals`); the
        rows of an experiment whose simulation fails are 0. As sbmlsim's, it does not change
        ``_last_evaluation_failed``."""
        try:
            return self._sbmlsim_sign(self.core.jacobian(x, **self.settings.simulation())[: self._rows])
        except SolveFailedError:
            return self._failed(x, jacobian=True)

    def cost_least_square(self, x: Any) -> float:
        """sbmlsim's cost at x, ``½ Σ r² - offset``: the negative log-likelihood (``likelihood``: of the data) or
        log-posterior (``posterior``), the core's ``nll`` (PEtab v1's terms); infinite for a failed evaluation, which
        sets ``_last_evaluation_failed``."""
        try:
            e = self._objective_problem().evaluate(x, **self.settings.simulation())
        except SolveFailedError:
            self._last_evaluation_failed = True
            return float("inf")
        self._sanitized(np.asarray(e["residuals"]), False)
        return float("inf") if self._last_evaluation_failed else float(e["nll"])

    def start_values(self, n: int, sampling: Any = None, seed: int | None = None) -> np.ndarray:
        """``n`` starts in the model's units. Only sbmlsim's ``start`` sampling (every start at ``start_value``):
        sbmlsim's random designs (``loguniform_lhs``, ...) draw from its own random streams, which the core does not
        reproduce; draw them with sbmlsim, or read the starts of an earlier run, and pass them to :meth:`fit`."""
        name = "start" if sampling is None else _choice(sampling)
        if name != "start":
            raise UnsupportedError(f"unsupported: start sampling ({name}; sbmlsim's random streams: draw the starts "
                                   "with sbmlsim and pass them to fit)")
        return np.tile(np.array([p.start_value for p in self.parameters], dtype=float), (int(n), 1))

    # --- the core's own calls, in the problem's terms ------------------------------------------------------------
    def evaluate(self, x: Any) -> dict:
        """Residuals and objective terms at x (the compiled module's ``evaluate``), at the settings' tolerances."""
        return self.core.evaluate(x, **self.settings.simulation())

    def simulate(self, x: Any = None, **kwargs) -> list[dict]:
        """Trajectories per experiment at x (default: the nominal values); keywords as the compiled module's
        ``simulate`` (``selections``, ``times``, ``experiments``); tolerances from the settings unless given."""
        return self.core.simulate(x, **{**self.settings.simulation(), **kwargs})

    def _x0(self, start: Any, clip: bool) -> np.ndarray:
        x0 = np.asarray(self.to_scale(start), dtype=float)
        if clip:
            lo, hi = self.core.bounds
            x0 = np.clip(x0, lo, hi)
        return x0

    def _with_values(self, row: dict) -> dict:
        row["values"] = dict(zip(self.pids, (float(v) for v in self.from_scale(row["x"]))))
        return row

    def fit(self, starts: Any = None, *, clip: bool = True, threads: int = 1, **options) -> dict:
        """The core's multistart least squares of the objective (in place of sbmlsim's ``run_optimization``; the
        likelihood fits the problem without its priors) from ``starts`` (rows in the model's units; default one start
        at the parameters' ``start_value``), each moved into the bounds (``clip``, as PhosKinTime's SciPy engine does)
        on x. ``options``: the compiled module's ``fit`` keywords (``optimizer`` default ``ptrf``, ``ptrf_structure``,
        ``ftol``, ``xtol``, ``gtol``, ``max_nfev``, ``max_iter``; tolerances of the simulation from the settings).
        Returns its dict; each start also has ``values`` (the fitted point by pid, in the model's units)."""
        rows = self.start_values(1) if starts is None else np.atleast_2d(np.asarray(starts))
        x0 = np.array([self._x0(s, clip) for s in rows], dtype=float).reshape(len(rows), self.core.n_x)
        out = self._objective_problem().fit(x0, threads=int(threads), **{**self.settings.simulation(), **options})
        for row in out["starts"]:
            self._with_values(row)
        return out

    def fit_start(self, start: Any, *, held: Sequence[int] = (), clip: bool = True, **options) -> dict:
        """One fit of the objective from ``start`` (model units) with the parameters ``held`` (indices into x) kept:
        a profile refit. Returns the per-start dict of :meth:`fit`."""
        out = self._objective_problem().fit_start(self._x0(start, clip), held=list(held),
                                                  **{**self.settings.simulation(), **options})
        return self._with_values(out)

    def x_of(self, values: Mapping[str, float] | Any) -> np.ndarray:
        """x of model-unit values given by pid (a mapping, or an object with ``values`` such as sbmlsim's
        ParameterSet); every estimated parameter must be named."""
        vals = values if isinstance(values, Mapping) else getattr(values, "values", None)
        if not isinstance(vals, Mapping):
            raise InputError(f"input: values by pid (a mapping or a ParameterSet), not {type(values).__name__}")
        missing = [p for p in self.pids if p not in vals]
        if missing:
            raise InputError(f"input: no value for {', '.join(missing)}")
        return self.to_scale(np.array([float(vals[p]) for p in self.pids], dtype=float))


def _with_settings(problem: CoreProblem, settings: Any) -> CoreProblem:
    if settings is not None:
        problem.initialize(settings)
    return problem


def load_core(source: Any, settings: Any = None, *, opid: str | None = None,
              scales: str = "document") -> tuple[CoreProblem, Settings]:
    """``(CoreProblem, Settings)`` of a ``phoskintime-core-problem/1`` document (path, JSON text or dict), as
    ``load_sbmlsim`` returns ``(problem, settings)``. ``opid`` defaults to the model id; ``scales``: the document's
    (default) or sbmlsim's rule (see the module docstring)."""
    doc = json.loads(_source_text(source))
    problem = CoreProblem(doc, settings, opid=opid or str(doc.get("model", {}).get("id", "core")), scales=scales)
    return problem, problem.settings


def _v1_scales_given(petab_v1_dir: Path) -> None:
    """Refuse a PEtab v1 parameter table without the ``parameterScale`` of an estimated parameter (PEtab v1
    requires it; the importer would read an absent one as ``lin``)."""
    import yaml  # noqa: PLC0415

    spec = yaml.safe_load((petab_v1_dir / "problem.yaml").read_text(encoding="utf-8"))
    table = petab_v1_dir / spec["parameter_file"]
    with open(table, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    missing = [r["parameterId"] for r in rows if str(r.get("estimate", "1")).strip() in ("1", "1.0", "true")
               and not str(r.get("parameterScale") or "").strip()]
    if missing:
        raise UnsupportedError(
            f"unsupported: {table}: no parameterScale for the estimated parameters {', '.join(missing)} (load with "
            "scales='sbmlsim' to search them as sbmlsim does)")


def load_petab(petab_v1_dir: str | os.PathLike, settings: Any = None, *, opid: str | None = None,
               scales: str = "sbmlsim") -> tuple[CoreProblem, Settings]:
    """``load_core`` of PhosKinTime's PEtab v1 export (``problem.yaml`` and its tables, ``prior_correlation.json``
    when present), through ``petab_import.from_petab`` (python-libsbml). ``scales`` defaults to ``"sbmlsim"``: the
    search space of sbmlsim on the PEtab v2 conversion of the export, which has no scales (see the module
    docstring); ``"document"`` keeps the v1 ``parameterScale`` and refuses a table without it."""
    from .petab_import import from_petab  # noqa: PLC0415 (libsbml only when called)

    if scales == "document":
        _v1_scales_given(Path(petab_v1_dir))
    return load_core(from_petab(petab_v1_dir), settings, opid=opid, scales=scales)


@dataclass
class FisherResult:
    """sbmlsim's ``fisher_information`` result as PhosKinTime reads it: ``matrix`` (n x n, on x's scales: J_dᵀ J_d
    of the data rows, from forward sensitivities), ``pids``, and the point ``x``."""

    matrix: np.ndarray
    pids: list[str]
    x: np.ndarray


def _point(problem: CoreProblem, settings: Any, ps: Any) -> np.ndarray:
    _with_settings(problem, settings)
    return problem.x_of(ps)


def fisher_information(problem: CoreProblem, settings: Any, ps: Any, rank_tolerance: float | None = None,
                       n_cores: int = 1) -> FisherResult:
    """sbmlsim's ``fisher_information(problem, settings, ps, rank_tolerance=, n_cores=)`` on the core: the
    Fisher information of the data rows at ``ps`` (values by pid in the model's units). ``rank_tolerance`` and
    ``n_cores`` are accepted and not used (the matrix does not depend on them; the core's Jacobian is one call)."""
    del rank_tolerance, n_cores
    x = _point(problem, settings, ps)
    lap = problem.core.laplace(x, **problem.settings.simulation())
    return FisherResult(matrix=np.asarray(lap["fisher"]), pids=problem.pids, x=x)


@dataclass
class LaplacePosterior:
    """sbmlsim's ``posterior_laplace`` result as PhosKinTime reads it: ``pids``, ``mean`` (x, on the parameter
    scales), ``covariance``, ``standard_deviations``, ``k`` (number of parameters), ``problems``, and
    :meth:`write` (sbmlsim's ``posterior.json``). ``document`` is that file's content."""

    pids: list[str]
    mean: np.ndarray
    covariance: np.ndarray
    standard_deviations: np.ndarray
    k: int
    problems: list[str]
    document: dict

    def write(self, path: str | os.PathLike) -> Path:
        """Write ``posterior.json`` (sbmlsim's format) to ``path``."""
        p = Path(path)
        p.write_text(json.dumps(self.document, indent=2) + "\n", encoding="utf-8")
        return p


def posterior_laplace(problem: CoreProblem, settings: Any, ps: Any, rank_tolerance: float | None = None,
                      n_cores: int = 1) -> LaplacePosterior:
    """sbmlsim's ``posterior_laplace(problem, settings, ps, rank_tolerance=, n_cores=)`` on the core
    (``pktcore::laplace`` and ``bands::posterior_json``): the Laplace posterior at ``ps`` (values by pid, model
    units). The objective must be ``posterior`` (the core's curvature holds the data and the priors). ``n_cores`` is
    not used. Raises ``InputError`` for an undetermined direction or negative curvature, naming the parameters."""
    del n_cores
    x = _point(problem, settings, ps)
    if problem.settings.objective != "posterior":
        raise UnsupportedError("unsupported: a Laplace posterior with objective likelihood (the core's curvature "
                               "holds the data and the priors)")
    kw = {} if rank_tolerance is None else {"rank_tolerance": float(rank_tolerance)}
    doc = problem.core.posterior_json(x, opid=problem.opid, sid="laplace", **kw, **problem.settings.simulation())
    cov = np.asarray(doc["covariance"], dtype=float)
    return LaplacePosterior(pids=list(doc["pids"]), mean=x, covariance=cov,
                            standard_deviations=np.sqrt(np.diag(cov)), k=len(doc["pids"]),
                            problems=list(doc["problems"]), document=doc)


#: The calls PhosKinTime makes on sbmlsim's problem and module functions, and how the core covers each
#: (``covered``, or ``gap: <why>``); kept in step with docs/INTEGRATION.md.
SBMLSIM_SURFACE: dict[str, str] = {
    "load_sbmlsim(yaml) -> (problem, settings)": "covered: load_core(problem.json) / load_petab(v1 dir)",
    "problem.parameters[*].pid / lower_bound / upper_bound / start_value": "covered (start_value writable)",
    "problem.pids": "covered",
    "problem.bounds": "covered (model units, the document's)",
    "problem.opid": "covered (the model id unless given)",
    "problem.initialize(settings)": "covered: every FitSettings field; a value the core does not have (weighted "
                                    "least squares, weights, losses, error models, ...) or a field it does not "
                                    "know raises naming it",
    "problem.to_scale / from_scale": "covered (scales='sbmlsim': sbmlsim's rule for a PEtab v2 problem, its priors "
                                     "as PEtab v2's)",
    "problem.residuals(x)": "covered (sbmlsim's sign, prediction minus data; a failed experiment's rows 1e3 and "
                            "_last_evaluation_failed, as sbmlsim; the row order is the problem's, without sbmlsim's "
                            "constant rows of the noise)",
    "problem.optimizer_jacobian(x)": "covered (forward sensitivities, the sign of residuals; a failed experiment's "
                                     "rows 0, as sbmlsim)",
    "problem.cost_least_square(x)": "covered (the negative log-likelihood / -posterior, inf on failure; sbmlsim's "
                                    "up to constants of the priors, see docs/INTEGRATION.md)",
    "problem._last_evaluation_failed": "covered (set by residuals and cost_least_square)",
    "problem.prior_correlation": "covered read-only (from the document; assigning raises)",
    "problem.start_values(n, sampling, seed)": "gap: only sampling 'start'; sbmlsim's random designs are not "
                                               "reproduced",
    "sbmlsim.fit.runner.run_optimization": "replaced by CoreProblem.fit (ptrf multistart); no sbmlsim run files "
                                           "(_store_run, OptimizationResult.from_directory): the caller writes them",
    "sbmlsim.fit.fisher.fisher_information": "covered: fisher_information (matrix on x's scales)",
    "sbmlsim.fit.posterior.posterior_laplace": "covered: posterior_laplace (mean, covariance, sd, problems, write)",
    "sbmlsim.fit.identifiability.profile_likelihood": "gap: not wrapped; the walk's refits are CoreProblem.fit_start"
                                                      " (held parameters); pktcore::profile has no binding yet",
    "algorithm differential_evolution, losses other than linear": "gap: not in the core",
    "timeout (run_optimization)": "gap: no time limit in the core's fit (max_nfev / max_iter only)",
}
