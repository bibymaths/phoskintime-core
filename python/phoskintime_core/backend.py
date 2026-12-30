"""phoskintime-core as PhosKinTime's fit backend: an object with the surface PhosKinTime calls on sbmlsim's problem,
backed by the compiled module ``phoskintime_core._core`` (``bindings/nanobind`` over ``crates/pkt-capi``).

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
take sbmlsim's arguments (a ``step``, sbmlsim's central differences, raises); :func:`posterior_laplace` takes both
objectives as sbmlsim, checks a given ``fisher`` as sbmlsim and uses its matrix as sbmlsim does, refuses where
sbmlsim's differences of the prior's Hessian reach a density of 0, tests the rank of the precision as sbmlsim does
(its test, its default 1e-8) and raises its error where it does, and gives sbmlsim's problems in its words. The fit
itself is :meth:`CoreProblem.fit` (the core's multistart, ``ptrf`` by default) in place of ``run_optimization``. ``start_values`` has sbmlsim's signature and its designs, drawn
from the core's own random streams (not sbmlsim's points; ``START`` is every run at the start values); an algorithm
which is not sbmlsim's enum member raises (sbmlsim returns None per run for a string). Start values are the nominal
values clipped into the bounds, as sbmlsim's PEtab reader sets them. :class:`Settings` is frozen, as sbmlsim's. What is
not covered is listed in :data:`SBMLSIM_SURFACE` and ``docs/INTEGRATION.md``.

x ("the optimizer's space") is on the parameters' scales (``lin``, ``log`` = ln, ``log10``). Values (``start_value``,
``bounds``, ``start_values``, a ParameterSet) are in the model's units. Which scale a parameter is searched on
(``scales=``): ``"document"`` takes the problem document's scale of every parameter, the default of
:func:`load_core` (every parameter has its own scale, which in sbmlsim takes precedence over the settings'
``parameter_scale``); ``"sbmlsim"`` applies sbmlsim's rule for a PEtab v2 problem, which has no scales: an estimated
parameter whose lower bound is not positive is searched on ``lin``, every other one on the settings'
``parameter_scale`` (sbmlsim's default ``log10``). It is the default of :func:`load_petab`, because PhosKinTime's
sbmlsim steps read the PEtab v2 conversion of its PEtab v1 export, which drops the v1 ``parameterScale``. The
priors then are PEtab v2's too (densities of the linear value; :func:`sbmlsim_scales`): a ``parameterScaleNormal``
prior of a log-scale parameter becomes the core's ``logNormal`` prior, sbmlsim's log-normal density, and what the
backend does not convert is refused naming the parameter; under ``posterior``, so is a normal or log-normal prior which
sbmlsim-core refuses to build (its mean outside the bounds and its mass there or its density at their midpoint 0;
:func:`_sbmlsim_refused_prior`, :class:`PriorRefusedError` in sbmlsim's words); so is, in both modes, a uniform
prior whose interval does not contain the parameter's bounds (the core's nll is infinite outside [a, b], sbmlsim's
cost finite there), but for one short of them by
rounding (PhosKinTime's flat priors, bounds exp(ln lo), exp(ln hi)) where sbmlsim's density is 0 only at the bound
itself: there the backend gives sbmlsim's value (:func:`_uniform_rows`), and refuses the optimizers which can end on
that bound. :func:`load_petab` names the problem as sbmlsim's PEtab reader does (``PetabExperiment`` for
PhosKinTime's exports).

Objectives: ``posterior`` uses every residual row of the problem (measurements, then the prior rows of the estimated
parameters);
``likelihood`` the measurement rows (the core's problem without its priors). ``residuals`` and
``optimizer_jacobian`` give the measurement rows in sbmlsim's sign, prediction minus data (the negative of the
core's own calls, ``evaluate`` and ``core``). With a noise which depends on the estimated parameters or the states,
the rows of its scale (sbmlsim's ``sqrt(2 t + c)``, the core's scale rows) follow the measurement rows, and
:func:`fisher_information` and :func:`posterior_laplace` take ``J'J`` of both, as sbmlsim does (not the expected
information of the core's own ``laplace``). sbmlsim's weighted least squares, its
weights, losses other than ``linear``, error models, a first step and data before
a change are not in the core: a setting other than its default raises ``UnsupportedError`` naming it, as does a
field :class:`Settings` does not know. ``residual`` is sbmlsim's: under both objectives ``normalized`` gives the same
numbers as ``absolute`` (and refuses a curve whose data have the mean 0), and the residuals ``..._to_baseline`` raise
sbmlsim's ``ValueError``.

A failed simulation is what sbmlsim makes of it: the residuals of the measurements of the failed experiments are
``FAILED_RESIDUAL`` (1e3), the other experiments' and the priors' rows are computed, ``_last_evaluation_failed`` is
set, ``cost_least_square`` is infinite, and the rows of the failed experiments in ``optimizer_jacobian`` are 0. A
residual which is not finite fails the evaluation the same way, and so does, under ``posterior`` with a prior on an
estimated parameter, x outside the bounds (sbmlsim's priors are truncated there: the prior rows of the parameters
outside are 1e3, their Jacobian rows NaN). Masked arrays, also inside lists, raise ``TypeError``. Every other error raises. The object is not shared
between processes: create one per process (it pickles).
"""
from __future__ import annotations

import csv
import dataclasses
import decimal
import json
import logging
import math
import numbers
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from . import _core
except ImportError as exc:  # pragma: no cover - only without the compiled module
    raise ImportError(
        "phoskintime_core._core (the compiled module) is not available: build it with "
        "(`pip install .` or `tools/dev_build.sh`, see pyproject.toml), or use sbmlsim, the fallback"
    ) from exc

from ._core import (CoreError, InputError, InvalidError, Problem, SolveFailedError, UnsupportedError, libm_from_scale,
                    libm_to_scale)

__all__ = [
    "CoreError", "InputError", "InvalidError", "SolveFailedError", "UnsupportedError", "Problem",
    "Settings", "Parameter", "CoreProblem", "FisherResult", "LaplacePosterior", "SBMLSIM_SURFACE", "FAILED_RESIDUAL",
    "SBMLSIM_RANK_TOLERANCE", "UnconstrainedError", "FisherMismatchError", "PriorUndefinedError", "SBMLSIM_PETAB_OPID",
    "FisherMatrixError", "SimulationFailedError", "PetabIdError", "PriorRefusedError",
    "load", "load_core", "load_petab", "sbmlsim_scales", "fisher_information", "posterior_laplace",
]

_DEFAULTS = _core.default_options()

#: the residual of a measurement whose simulation failed or whose residual is not finite: sbmlsim's
#: ``LIKELIHOOD_FAILURE_RESIDUAL`` (sbmlsim-core's ``FAILED_RESIDUAL``)
# The value of sbmlsim 0.84.0 (MIT) `fit/optimization.py:LIKELIHOOD_FAILURE_RESIDUAL`, read from its Python source.
FAILED_RESIDUAL = 1e3

_LOG = logging.getLogger(__name__)

#: sbmlsim's ``ParameterScaleType`` names and the core's scale names
# The names of sbmlsim 0.84.0 (MIT) `fit/options.py:ParameterScaleType`, read from its Python source.
_SCALES = {"linear": "lin", "lin": "lin", "log": "log", "log10": "log10"}
#: sbmlsim 0.84.0's `ResidualType`, lower case
_RESIDUALS = ("absolute", "normalized", "absolute_to_baseline", "normalized_to_baseline")

#: sbmlsim's ``DEFAULT_RANK_TOLERANCE`` (``sbmlsim.fit.fisher``, sbmlsim-core's ``STATS_DEFAULT_RANK_TOLERANCE``)
# The value of sbmlsim 0.84.0 (MIT) `fit/fisher.py:DEFAULT_RANK_TOLERANCE`, read from its Python source.
SBMLSIM_RANK_TOLERANCE = 1e-8

#: a uniform prior's interval may fall short of a bound by this (relative to max(1, |bound|)): rounding, not a choice
_UNIFORM_SLACK = 1e-12


# The errors below are ValueErrors as sbmlsim 0.84.0's (MIT) `fit/core_problem.py:CoreProblemError` and its other errors
# are (read from its Python source); their messages are sbmlsim's where the raise says so.
class UnconstrainedError(InputError, ValueError):
    """:func:`posterior_laplace`: the data and the priors do not constrain a direction (sbmlsim's ``ValueError``)."""


class FisherMismatchError(InputError, ValueError):
    """:func:`posterior_laplace`: the Fisher information given is not the one of the parameter set (sbmlsim's
    ``ValueError``)."""


class PriorUndefinedError(InputError, ValueError):
    """:func:`posterior_laplace`: sbmlsim's difference quotients of the prior's Hessian reach a point where the prior
    has density 0 (outside the bounds, or outside a uniform prior's interval; sbmlsim's ``ValueError``, see
    :func:`_laplace_prior_points`)."""


class FisherMatrixError(InputError, ValueError):
    """:func:`posterior_laplace`: the matrix of a Fisher information given is not a square, finite and symmetric
    matrix of the problem's parameters (sbmlsim's ``ValueError``, see :func:`_check_fisher_matrix`)."""


class SimulationFailedError(SolveFailedError, ValueError):
    """:func:`fisher_information`, :func:`posterior_laplace`: a simulation at the parameter set failed (sbmlsim's
    ``ValueError``, in its words; the core's ``SolveFailedError`` too)."""


class PetabIdError(InputError, ValueError):
    """:func:`load_petab`: the problem's ``id`` is not one sbmlsim's PEtab v2 reader validates (a string of a letter or
    ``_`` and word characters). An id which is no string is a ``ValueError`` (as sbmlsim's pydantic error); one which
    fails the pattern is, where ``jsonschema`` is importable, jsonschema's ``ValidationError`` instead (not a
    ``ValueError``, as sbmlsim's; :func:`_id_pattern_error`)."""


class PriorRefusedError(InputError, ValueError):
    """``scales="sbmlsim"`` under ``posterior``: an estimated parameter's normal or log-normal prior which sbmlsim-core
    refuses to build (sbmlsim's ``CoreProblemError``, a ``ValueError``, in its words;
    :func:`_sbmlsim_refused_prior`)."""


def _not_masked(a: Any) -> Any:
    """``a``, unless it is or holds (in nested lists and tuples) a masked array: ``numpy.asarray`` would drop the mask
    and read the data under it."""
    if isinstance(a, np.ma.MaskedArray):
        raise TypeError("a masked array: the core does not take masks (pass a.filled(value) or the unmasked values)")
    if isinstance(a, (list, tuple)):
        for v in a:
            _not_masked(v)
    return a


class _Member:
    """A default that reads as sbmlsim's enum member of that name (``start_values``' defaults)."""

    def __init__(self, enum: str, name: str):
        self.name, self._repr = name, f"{enum}.{name}"

    def __repr__(self) -> str:
        return self._repr


# The defaults of sbmlsim 0.84.0 (MIT) `fit/optimization.py:OptimizationProblem.start_values`, read from its Python
# source.
_LEAST_SQUARE = _Member("OptimizationAlgorithmType", "LEAST_SQUARE")
_LOGUNIFORM_LHS = _Member("SamplingType", "LOGUNIFORM_LHS")


def _choice(v: Any) -> str:
    """The lower-case name of an option given as a string or an enum member (sbmlsim's option enums)."""
    return str(getattr(v, "name", v)).lower()


# The fields of sbmlsim 0.84.0 (MIT) `model/tolerances.py:AbsoluteTolerance`, read from its Python source.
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


# The field names (frozen, as there) of sbmlsim 0.84.0 (MIT) `fit/options.py:FitSettings`, read from its Python source;
# the defaults differ where the docstring says; reimplemented.
@dataclass(frozen=True)
class Settings:
    """sbmlsim's ``FitSettings`` as the core takes them (same field names, so ``dataclasses.replace`` works), plus
    the core's integration method and step limit. Defaults: sbmlsim's, except the tolerances (the core's fit
    defaults, ``_core.default_options()``) and the objective ``posterior``. :meth:`of` reads sbmlsim's own settings.
    Frozen, as sbmlsim's: a changed setting is a new object, given to ``initialize``.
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
        v = {k: getattr(src, k, getattr(base, k)) for k in cls.__dataclass_fields__}
        for k in ("residual", "parameter_scale", "loss_function", "weighting_points", "data_at_change", "objective",
                  "count_weighting"):
            v[k] = _choice(v[k])
        v["weighting_curves"] = tuple(_choice(w) for w in (v["weighting_curves"] or ()))
        s = cls(**v)
        refuse = {
            "objective": (s.objective not in ("likelihood", "posterior"),
                          "the core has the likelihood and the posterior, not sbmlsim's weighted least squares"),
            "parameter_scale": (s.parameter_scale not in _SCALES, "linear, log or log10"),
            "loss_function": (s.loss_function != "linear", "the core has the linear loss"),
            "residual": (s.residual not in _RESIDUALS, "sbmlsim's residual types: " + ", ".join(_RESIDUALS)),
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
        return dataclasses.replace(s, relative_tolerance=float(s.relative_tolerance),
                                   absolute_tolerance=_tolerance(s.absolute_tolerance),
                                   initial_time_step=float(s.initial_time_step))

    def simulation(self) -> dict:
        """The simulation keyword arguments of the compiled module's calls."""
        return {"rtol": self.relative_tolerance, "atol": self.absolute_tolerance, "method": self.method,
                "max_steps": int(self.max_steps)}


# The attributes PhosKinTime reads of sbmlsim 0.84.0 (MIT) `fit/objects.py:FitParameter` (pid, lower_bound, upper_bound,
# start_value), read from its Python source.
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


# The conversion of a parameterScaleNormal prior is petab 0.11.0's (MIT) `petab/v2/petab1to2.py:v1v2_parameter_df` (mean
# and sd times ln 10 for log10), which sbmlsim 0.84.0 (MIT) `fit/petab_v2/conversion.py` calls; read from its Python
# source and reimplemented as the core's prior of the same density.
def _log_normal_prior(q: dict, prior: dict, scale: str, correlated: set) -> dict:
    """The core's prior of a ``parameterScaleNormal`` prior of a log-scale parameter, as PEtab v2 (``petab1to2``)
    and so sbmlsim read it: the log-normal density of θ, ln θ ~ N(m, d), with ``m``, ``d`` the prior's mean and sd
    in units of ln (times ln 10 for ``log10``), and its Jacobian 1/θ: the core's ``logNormal`` (m, d), whatever the
    scale searched (the core's priors are densities of the linear value, ``crates/pkt-problem/src/prior.rs``).
    Refused, naming the parameter and the prior: a ``parameterScaleUniform`` prior (a log-uniform density of θ in
    PEtab v2, which no PEtab v1 type of a parameter searched on another scale gives), a parameter searched on ``lin``
    (lower bound not positive; sbmlsim's treatment of it was not measured), and a parameter in a
    ``prior_correlation`` (sbmlsim's correlation of a log-normal member was not measured)."""
    kind, pid, old = prior["type"], q["id"], q["scale"]
    where = f"parameter '{pid}': a {kind} prior on the {old} scale"
    if kind not in ("parameterScaleNormal", "parameterScaleUniform"):
        raise UnsupportedError(f"unsupported: {where}: objective prior {kind} (the conversions: parameterScaleNormal "
                               "of a log-scale parameter, normal, uniform)")
    if kind == "parameterScaleUniform":
        raise UnsupportedError(
            f"unsupported: {where} is a log-uniform density of the parameter in PEtab v2 and sbmlsim (petab1to2), "
            "which no PEtab v1 prior of a parameter searched on another scale gives; load with scales='document' for "
            "PEtab v1's prior, or give the prior on the linear value")
    if scale not in _LN_FACTOR:
        raise UnsupportedError(
            f"unsupported: {where} is a log-normal density of the parameter in PEtab v2 and sbmlsim, which the "
            f"backend does not give on the {scale} scale sbmlsim searches it on (a lower bound that is not positive, "
            "or parameter_scale linear)")
    if pid in correlated:
        raise UnsupportedError(
            f"unsupported: {where} in a prior_correlation: its PEtab v2 density is log-normal, and sbmlsim's "
            "correlation of a log-normal member was not measured; load with scales='document'")
    mu, sd = (float(v) for v in prior["parameters"])
    f = _LN_FACTOR[old]
    m, d = (mu * f, sd * f) if old == "log10" else (mu, sd)  # petab1to2: float(p) * math.log(10) for log10
    return {**prior, "type": "logNormal", "parameters": [m, d]}


# Matches the compiled sbmlsim-core 0.99.0 (MIT; no source read): rule measured on invented problems (279 priors);
# reimplemented.
def _sbmlsim_refused_prior(document: Mapping) -> tuple[str, str] | None:
    """The first estimated parameter (table order) whose prior sbmlsim-core 0.99 refuses to build under ``posterior``,
    and the prior's PEtab v2 name; None if there is none. sbmlsim's rule, reconstructed from its outcomes (279
    invented priors, every one reproduced; its ``likelihood`` builds them all): a normal prior of a variable u (PEtab
    v2's ``normal`` of the value θ, which v1's ``parameterScaleNormal`` of a ``lin`` parameter becomes) or a
    ``log-normal`` one (v1's ``parameterScaleNormal`` of a ``log`` / ``log10`` parameter: u = ln θ, its mean and sd
    times ln 10 for ``log10``), of mean μ and sd σ, truncated at the bounds [lo, hi] of u, is refused where μ is
    outside [lo, hi] and either the normal's mass between the bounds, Φ((hi - μ) / σ) - Φ((lo - μ) / σ) with
    Φ(z) = erfc(-z / √2) / 2, is 0 (a mean more than about 8.29 σ below lo, where Φ rounds to 1; above hi Φ keeps its
    precision), or the density at the midpoint m of the bounds of θ, φ(z) / σ (divided by m for a log-normal prior),
    underflows to 0 (|z| above about 38.6). A mean inside the bounds was refused in no measured case, whatever the
    density elsewhere.
    Parameters of a ``prior_correlation`` are not checked (sbmlsim's rule for them was not measured)."""
    members = {str(i) for c in document.get("prior_correlation") or [] for i in c[:2]}
    for q in document["parameters"]:
        prior = q.get("prior") or {}
        kind = prior.get("type")
        if not q.get("estimate") or q["id"] in members or kind not in ("normal", "parameterScaleNormal"):
            continue
        lb, ub = float(q["lower"]), float(q["upper"])
        mu, sd = (float(v) for v in prior["parameters"])
        log = kind == "parameterScaleNormal" and q["scale"] != "lin"
        if log:
            if not lb > 0.0:
                continue  # refused by sbmlsim_scales (a log-normal prior of a parameter searched on lin)
            f = _LN_FACTOR["log10"] if q["scale"] == "log10" else 1.0  # petab1to2, as _log_normal_prior
            mu, sd = mu * f, sd * f
            lo, hi = math.log(lb), math.log(ub)
        else:
            lo, hi = lb, ub
        if lo <= mu <= hi or not sd > 0.0:
            continue
        mass = 0.5 * math.erfc(-((hi - mu) / sd) / math.sqrt(2.0)) - 0.5 * math.erfc(-((lo - mu) / sd) / math.sqrt(2.0))
        mid = 0.5 * (lb + ub)
        z = ((math.log(mid) if log else mid) - mu) / sd
        density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) / sd
        if log:
            density /= mid
        if not mass > 0.0 or density == 0.0:
            return q["id"], "log-normal" if log else "normal"
    return None


@dataclass(frozen=True)
class _UniformEdge:
    """A bound of an estimated parameter at which sbmlsim's uniform prior has density 0 inside the bounds (see
    :func:`_uniform_rows`): x[j] exactly ``x``, the bound on x's scale."""

    j: int
    pid: str
    x: float
    #: the parameter's prior row in sbmlsim inside [a, b], sqrt(c - 2 ln p)
    inside: float
    #: sbmlsim's cost there minus its cost with the density inside: 1e3² / 2 - inside² / 2
    penalty: float


def _refuse_uniform(pid: str, kind: str, a: float, b: float, lb: float, ub: float, why: str) -> None:
    raise UnsupportedError(
        f"unsupported: parameter '{pid}': a {kind} prior on [{a!r}, {b!r}], which does not contain its bounds "
        f"[{lb!r}, {ub!r}]: {why}")


# The core's x is libm's (``to_scale``, ``from_scale``, ``bounds``: the same bits on every platform); sbmlsim 0.84.0's
# Python side takes them with the platform's math, one ulp away at some values, which decides what happens on a bound.
def _platform_to_scale(values: Any, scales: list[str]) -> np.ndarray:
    """Linear ``values`` to x with Python's ``math`` (``lin``, ``log`` = ln, ``log10``), as sbmlsim does."""
    f = {"lin": float, "log": math.log, "log10": math.log10}
    return np.array([f[s](float(v)) for v, s in zip(values, scales)], dtype=float)


def _platform_from_scale(x: Any, scales: list[str]) -> np.ndarray:
    """x to linear values with Python's ``math`` (``lin``, ``exp``, ``10 ** x``), as sbmlsim does."""
    f = {"lin": float, "log": math.exp, "log10": lambda v: 10.0 ** v}
    return np.array([f[s](float(v)) for v, s in zip(x, scales)], dtype=float)


def _sbmlsim_box(core: Problem) -> tuple[np.ndarray, np.ndarray]:
    """sbmlsim's box on x: the platform's x of the linear bounds, clipped into the core's (libm's) box, outside which
    the core does not evaluate."""
    scales = list(core.parameter_scales)
    lo, hi = (np.asarray(v, dtype=float) for v in core.bounds)
    return tuple(np.clip(_platform_to_scale(v, scales), lo, hi) for v in core.bounds_linear)


# The row sqrt(c - 2 log p) is sbmlsim 0.84.0's (MIT) `fit/priors.py:JointPrior.residuals` (read from its Python
# source); the values which the compiled sbmlsim-core 0.99.0 (MIT; no source read) evaluates (1e3 where the density is
# 0, the value clipped into the bounds) are measured on invented problems; reimplemented.
def _uniform_rows(document: Mapping, core: Problem, sbmlsim: bool) -> list[tuple[int, str, float, list[_UniformEdge]]]:
    """The uniform priors of the estimated parameters as sbmlsim 0.84.0 evaluates them, and the refusals.

    The core's uniform prior (PEtab's, clipped to the bounds: ``ln(min(b, ub) - max(a, lb))`` inside [a, b]) and
    sbmlsim's (PEtab v2's, truncated at the bounds) have density 0 where the value is outside [a, b]; the core's nll
    is infinite there, while for sbmlsim inside the bounds that is not a failure: its prior row is 1e3 and its cost
    about 5e5 higher. sbmlsim reads the value as
    ``clip(from_scale(x), lower, upper)`` (measured on 185 points of 22 invented problems: ``10 ** x`` / ``exp(x)``,
    clipped into the linear bounds, against [a, b]). So a prior containing the bounds is constant there in both, and
    one whose interval falls short of a bound is refused unless (1) by at most ``_UNIFORM_SLACK`` (rounding:
    PhosKinTime writes the bounds of its flat priors as exp(ln lo), exp(ln hi)), and (2) sbmlsim's density is 0 at
    no point of the box but the bound itself: there the backend reproduces sbmlsim's value (:class:`_UniformEdge`;
    the core's problem then has the interval widened to the bounds, see :meth:`CoreProblem._use`;
    a row per such parameter after the core's rows, and its Jacobian as sbmlsim's difference quotient, see
    :meth:`CoreProblem._with_uniform_rows`). The core's ``ptrf`` and ``trf`` never evaluate at a bound (their starts
    move inside by 1e-10, their trial points stay strictly inside), so they cannot end there; ``blm``, ``lbfgsb`` and
    ``tnc`` can (``lbfgsb`` and ``tnc`` project onto the bounds), and :meth:`CoreProblem.fit` refuses them while such
    a bound exists.

    With ``sbmlsim`` (``scales="sbmlsim"``) the box and ``from_scale`` are sbmlsim's, the platform's
    (:func:`_sbmlsim_box`, :func:`_platform_from_scale`).

    ``parameterScaleUniform`` of a log-scale parameter (``scales="document"``: PEtab v1's uniform on the scale) must
    contain the bounds on that scale exactly. Returns, per parameter with such bounds, (index in x, pid, its row's
    value inside, its edges)."""
    by_id = {q["id"]: q for q in document["parameters"]}
    xlo, xhi = _sbmlsim_box(core) if sbmlsim else (np.asarray(v, dtype=float) for v in core.bounds)
    llo, lhi = (np.asarray(v, dtype=float) for v in core.bounds_linear)
    scales = list(core.parameter_scales)

    def from_scale(xs):
        return _platform_from_scale(xs, scales) if sbmlsim else core.from_scale(xs)

    out = []
    for j, pid in enumerate(core.parameter_ids):
        q = by_id[pid]
        prior = q.get("prior") or {}
        kind = prior.get("type")
        if kind not in ("uniform", "parameterScaleUniform"):
            continue
        a, b = (float(v) for v in prior["parameters"])
        if kind == "parameterScaleUniform" and q["scale"] != "lin":
            if a > xlo[j] or b < xhi[j]:
                _refuse_uniform(pid, kind, a, b, float(xlo[j]), float(xhi[j]),
                                "PEtab v1's uniform prior on the scale has no density outside [a, b], where the core's "
                                "nll is infinite and sbmlsim's surface is not reproduced; give the prior the bounds on "
                                "the scale")
            continue
        lb, ub = float(llo[j]), float(lhi[j])
        if a <= lb and b >= ub:
            continue
        why = ("the uniform prior (the core's, sbmlsim's and PEtab's) has no density outside [a, b]: the core's nll is "
               "infinite there, sbmlsim's prior row 1e3 and its cost finite")
        if a > lb + _UNIFORM_SLACK * max(1.0, abs(lb)) or b < ub - _UNIFORM_SLACK * max(1.0, abs(ub)):
            _refuse_uniform(pid, kind, a, b, lb, ub, why + "; give the prior the bounds, or bounds inside the prior")

        def zero(v: float) -> bool:  # sbmlsim's density 0 at x[j] = v, inside the bounds
            xs = core.x_nominal.copy()
            xs[j] = v
            theta = min(max(float(from_scale(xs)[j]), lb), ub)
            return theta < a or theta > b

        edges = []
        inside = math.sqrt(1.0 + 2.0 * max(math.log(min(b, ub) - max(a, lb)), 0.0))
        for side, xb in ((1.0, float(xhi[j])), (-1.0, float(xlo[j]))):
            if not zero(xb):
                continue
            delta = 1e-3 * max(1.0, abs(xb))
            if zero(float(np.nextafter(xb, -side * np.inf))) or zero(xb - side * delta) or not (
                    xlo[j] <= xb - side * delta <= xhi[j]):
                _refuse_uniform(pid, kind, a, b, lb, ub, why + "; sbmlsim's density is 0 on more of the box than "
                                "the bound itself, where the core's fit can end; give the prior the bounds")
            if xhi[j] - xlo[j] < 2e-3 * max(1.0, abs(xlo[j]), abs(xhi[j])):
                _refuse_uniform(pid, kind, a, b, lb, ub, why + "; the bounds are narrower than two of sbmlsim's "
                                "difference steps, whose points the backend does not reproduce outside them")
            edges.append(_UniformEdge(j, pid, xb, inside, 0.5 * FAILED_RESIDUAL ** 2 - 0.5 * inside * inside))
        if edges:
            out.append((j, pid, inside, edges))
    return out


def _strip_priors(doc: dict) -> None:
    for q in doc["parameters"]:
        q["prior"] = None
    doc.pop("prior_correlation", None)


def _without_priors(document: Mapping) -> dict:
    """The problem document without its priors and their correlation."""
    doc = json.loads(json.dumps(document))
    _strip_priors(doc)
    return doc


# The scale rule is sbmlsim 0.84.0's (MIT) `fit/petab_v2/reader.py:PetabReader._scale_of`, the prior conversion petab
# 0.11.0's (MIT) `petab/v2/petab1to2.py`; reimplemented from reading their Python source.
def sbmlsim_scales(document: Mapping, parameter_scale: Any = "log10") -> dict:
    """The problem document as sbmlsim has the PEtab v2 conversion of a PEtab v1 problem.

    Scales (``sbmlsim.fit.petab_v2.reader``, ``_scale_of``; PEtab v2 has none): an estimated parameter whose lower
    bound is not positive is searched on ``lin``, every other one on ``parameter_scale``. Priors (PEtab v2 and
    sbmlsim define every prior as a density of the parameter's linear value; ``petab1to2`` converts the v1
    ``parameterScale*`` priors): ``normal`` and ``uniform`` are unchanged; ``parameterScaleNormal`` /
    ``parameterScaleUniform`` of a ``lin`` parameter become ``normal`` / ``uniform``; ``parameterScaleNormal`` of a
    ``log`` / ``log10`` parameter, a log-normal density of θ, becomes the core's ``logNormal`` prior of that density
    (:func:`_log_normal_prior`, which refuses what the backend does not convert). Bounds and nominal values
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
        compiled = isinstance(problem, Problem) and scales == "document"
        if prior_correlation is not None:
            # into the document: compiled with it, and checked as the document's (sbmlsim_scales' refusals)
            given = [[str(a), str(b), float(rho)] for a, b, rho in prior_correlation]
            mine = [[str(a), str(b), float(rho)] for a, b, rho in self._document.get("prior_correlation") or []]
            if mine and mine != given:
                raise InputError(f"input: prior_correlation {given} differs from the problem document's {mine}")
            if given and given != mine:
                self._document["prior_correlation"] = given
                compiled = False
        self._prior_correlation = [tuple(p) for p in self._document.get("prior_correlation") or []]
        self._last_evaluation_failed = False
        self.parameters: list[Parameter] = []
        if compiled:
            self._use(self._document, problem)
        self.initialize(settings)

    def __repr__(self) -> str:
        return f"CoreProblem(opid={self.opid!r}, {self.core!r}, objective={self.settings.objective!r})"

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_derived": {}}

    # --- the problems behind the surface --------------------------------------------------------------------------
    def _use(self, doc: dict, core: Problem | None = None) -> None:
        """Make ``doc`` (the document on the scales searched) the problem: compiled unless ``core`` is given; the
        parameters keep their start values. A new start value is the nominal value clipped into the bounds, as
        sbmlsim's PEtab reader does."""
        core = Problem.from_json(json.dumps(doc)) if core is None else core
        uniform = _uniform_rows(doc, core, self._scales == "sbmlsim")
        self._uniform_shift = 0.0
        if uniform:
            # The core's uniform prior has density 0 at such a bound (its nll infinite there), sbmlsim's row 1e3 and
            # a finite cost: the core's problem takes the interval out to the bounds (density 1 / (ub - lb)), and
            # cost_least_square adds back ln(min(b, ub) - max(a, lb)) - ln(ub - lb), the interval being short of a
            # bound by rounding only (_UNIFORM_SLACK), and the penalty of the bound (_UniformEdge).
            wide = json.loads(json.dumps(doc))
            llo, lhi = (np.asarray(v, dtype=float) for v in core.bounds_linear)
            by_id = {q["id"]: q for q in wide["parameters"]}
            for j, pid, _, _ in uniform:
                prior = by_id[pid]["prior"]
                a, b = (float(v) for v in prior["parameters"])
                lb, ub = float(llo[j]), float(lhi[j])
                prior["parameters"] = [min(a, lb), max(b, ub)]
                self._uniform_shift += math.log(min(b, ub) - max(a, lb)) - math.log(ub - lb)
            core = Problem.from_json(json.dumps(wide))
        self.core, self._effective, self._uniform = core, doc, uniform
        self._derived: dict = {}
        self._prior_rows = self._prior_rows_of(doc)
        starts = {p.pid: p.start_value for p in self.parameters}
        lo, hi = self.core.bounds_linear
        self.parameters = []
        for pid, a, b, c, sc in zip(self.core.parameter_ids, lo, hi, self.core.nominal_linear,
                                    self.core.parameter_scales):
            a, b, c = float(a), float(b), float(c)
            if pid not in starts and not a <= c <= b:
                clipped = min(max(c, a), b)
                # The clip and its warning (text copied verbatim) are sbmlsim 0.84.0's (MIT)
                # `fit/petab_v2/reader.py:PetabReader.fit_parameters`, read from its Python source.
                _LOG.warning("The nominal value '%s' of the parameter '%s' is outside of its bounds [%s, %s], the fit "
                             "starts at '%s'.", c, pid, a, b, clipped)  # sbmlsim's PEtab reader's warning
                c = clipped
            self.parameters.append(Parameter(pid, a, b, float(starts.get(pid, c)), sc))

    def _prior_rows_of(self, doc: dict) -> dict[str, list[int]]:
        """Per parameter id, its prior rows (indices after the measurement and scale rows): the core's rows are one per prior
        of an estimated parameter with a row (normal and Laplace types, a uniform one of a log-scale parameter) in
        table order, then the correlated block's, one per estimated member, which every estimated member's score
        enters (``crates/pkt-problem/src/prior.rs``)."""
        members = {str(i) for c in doc.get("prior_correlation") or [] for i in c[:2]}

        def has_row(q: dict) -> bool:
            kind = (q.get("prior") or {}).get("type")
            if kind is None:
                return False
            return kind not in ("uniform", "parameterScaleUniform") or (kind == "parameterScaleUniform"
                                                                         and q["scale"] != "lin")

        rows: dict[str, list[int]] = {}
        k = 0
        for q in doc["parameters"]:
            if q.get("estimate") and has_row(q) and q["id"] not in members:
                rows[q["id"]] = [k]
                k += 1
        block = [q["id"] for q in doc["parameters"] if q["id"] in members and q.get("estimate")]
        for pid in block:
            rows[pid] = list(range(k, k + len(block)))
        n = self.core.n_residuals - self._data_rows()
        if k + len(block) != n:  # pragma: no cover - a layout change
            every = list(range(n))
            rows = {q["id"]: every for q in doc["parameters"]}
        for i, (_, pid, _, _) in enumerate(self._uniform):  # the uniform rows follow the core's
            rows[pid] = rows.get(pid, []) + [n + i]
        return rows

    def _implicit_uniform_widths(self) -> list[float]:
        """The widths ``ub - lb`` of the uniform priors sbmlsim has and the problem document does not: under the
        posterior on sbmlsim's scales with an estimated parameter's prior, PEtab v2's conversion (petab1to2) gives
        every other estimated parameter the uniform prior of its bounds (:meth:`_has_estimated_priors`). Such a
        prior is constant: the backend has no row for it and adds it to the cost and to :meth:`cost_constant`."""
        if self._scales != "sbmlsim" or self.settings.objective != "posterior" or not self._has_estimated_priors():
            return []
        lo, hi = self.core.bounds_linear
        by_id = {q["id"]: q for q in self._effective["parameters"]}
        return [float(b) - float(a) for pid, a, b in zip(self.core.parameter_ids, lo, hi) if not by_id[pid].get("prior")]

    def _data_rows(self) -> int:
        """The rows of the data: one per measurement, then the scale rows of a noise which varies with x."""
        return self.core.n_measurements + self.core.n_scale_rows

    def _has_estimated_priors(self) -> bool:
        """Whether an estimated parameter has a prior: then PEtab v2's conversion (petab1to2) gives every other
        estimated parameter the uniform prior of its bounds, and sbmlsim's posterior fails outside the bounds; a
        fixed parameter's prior does not count (sbmlsim fits no fixed parameter)."""
        return any(q.get("estimate") and q.get("prior") for q in self._effective["parameters"])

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

        return self._derive("data", _strip_priors)

    def _prior_problem(self) -> Problem:
        """The problem without measurements: its residuals are the prior rows (no integration)."""
        return self._derive("priors", lambda doc: doc.__setitem__("measurements", []))

    def _experiment_problems(self) -> list[tuple[np.ndarray, Problem]]:
        """Per experiment of the problem, the rows of its measurements and the problem of those alone (no priors). A
        measurement's experiment is the core's: its (condition, pre-equilibration condition), its condition the
        problem's single one where it names none (pkt-problem's ``experiments``)."""
        if "experiments" not in self._derived:
            meas = self._effective["measurements"]
            conditions = self._effective.get("conditions") or []
            single = conditions[0]["id"] if len(conditions) == 1 else None

            def key_of(m: dict) -> tuple:
                c = m.get("condition")
                return (single if c is None else c, m.get("preequilibration"), math.isinf(m["time"]))

            out = []
            n, scale_rows = self.core.n_measurements, self.core.scale_row_measurements
            for ex in self.core.experiments:
                key = (ex["condition"], ex["preequilibration_condition"], ex["steady_state"])
                rows = np.array([k for k, m in enumerate(meas) if key_of(m) == key], dtype=int)

                def only(doc: dict, rows=rows) -> None:
                    doc["measurements"] = [doc["measurements"][k] for k in rows]
                    for q in doc["parameters"]:
                        q["prior"] = None
                    doc.pop("prior_correlation", None)

                # its rows in the problem's: its measurements', then their scale rows
                rows_of = set(rows.tolist())
                scale = [n + i for i, k in enumerate(scale_rows) if k in rows_of]
                out.append((np.concatenate([rows, np.array(scale, dtype=int)]), self._derive(("experiment", key), only)))
            self._derived["experiments"] = out
        return self._derived["experiments"]

    def _objective_problem(self) -> Problem:
        return self._data_problem() if self.settings.objective == "likelihood" else self.core

    # Matches the compiled sbmlsim-core 0.99.0 (MIT; no source read): the rows of a failed experiment and of the others,
    # rule measured on invented problems; reimplemented.
    def _failed(self, x: Any, jacobian: bool) -> np.ndarray:
        """The rows of a failed evaluation, as sbmlsim makes them: per experiment whose simulation fails, its
        measurements' and scale rows' residuals ``FAILED_RESIDUAL`` and Jacobian rows 0; the other experiments' rows and the prior
        rows computed."""
        sim = self.settings.simulation()
        n, m = self._data_rows(), self._core_rows
        out = np.zeros((m, self.core.n_x)) if jacobian else np.full(m, FAILED_RESIDUAL)
        if len(self.core.experiments) > 1:
            for rows, sub in self._experiment_problems():
                try:  # sbmlsim's sign (see _sbmlsim_sign)
                    part = sub.jacobian(x, **sim) if jacobian else sub.residuals(x, **sim)
                    out[rows] = self._sbmlsim_sign(part, sub.n_measurements)
                except SolveFailedError:
                    pass
        if m > n:
            prior = self._prior_problem()
            out[n:] = prior.jacobian(x, **sim) if jacobian else prior.residuals(x, **sim)
        return self._with_uniform_rows(out, x, jacobian)

    def _zero_density(self, x: Any) -> list[_UniformEdge]:
        """The edges (see :func:`_uniform_rows`) x is exactly at, under the posterior: sbmlsim's uniform prior has
        density 0 there."""
        if self.settings.objective != "posterior" or not self._uniform:
            return []
        xa = np.asarray(_not_masked(x), dtype=float)
        if xa.shape != (self.core.n_x,):
            return []
        return [e for _, _, _, edges in self._uniform for e in edges if xa[e.j] == e.x]

    def _box(self) -> tuple[np.ndarray, np.ndarray]:
        """The box of sbmlsim's rules on x: :func:`_sbmlsim_box` with ``scales="sbmlsim"``, else the core's."""
        if self._scales == "sbmlsim":
            return _sbmlsim_box(self.core)
        return tuple(np.asarray(v, dtype=float) for v in self.core.bounds)

    def _with_uniform_rows(self, a: np.ndarray, x: Any, jacobian: bool) -> np.ndarray:
        """``a`` (the core's rows) and, under the posterior, a row per parameter of :func:`_uniform_rows`, as
        sbmlsim has it: its value inside [a, b], or 1e3 at the bound where its density is 0; its Jacobian is
        sbmlsim's difference quotient of the row (measured, bit for bit, the signs of zeros included): in every column
        k the forward step δ_k = 1e-3 max(1, |x_k|), backward (``(r(x - δ_k e_k) - r(x)) / -δ_k``) when
        ``x_k + δ_k`` is above the upper bound; so it is not 0 at a bound of density 0 and where the step lands
        exactly on one, and the other columns, where the row does not change, are 0.0, or -0.0 where their step is
        backward."""
        if self._rows == self._core_rows:
            return a
        if not jacobian:
            zero = {e.pid for e in self._zero_density(x)}
            extra = np.array([FAILED_RESIDUAL if pid in zero else inside for _, pid, inside, _ in self._uniform])
            return np.concatenate([a, extra])
        xa = np.asarray(_not_masked(x), dtype=float)
        hi = self._box()[1]
        # a column whose step is backward: sbmlsim's 0.0 / -δ, -0.0, where the row does not change
        backward = xa + 1e-3 * np.maximum(1.0, np.abs(xa)) > hi
        extra = np.where(backward, -0.0, 0.0) * np.ones((len(self._uniform), 1))
        for i, (j, _, inside, edges) in enumerate(self._uniform):
            at = {e.x for e in edges}

            def row(v: float, at=at, inside=inside) -> float:
                return FAILED_RESIDUAL if v in at else inside

            xj = float(xa[j])
            # The difference quotient of the compiled sbmlsim-core 0.99.0 (MIT; no source read): step and direction
            # measured on invented problems (bit for bit, the signs of zeros included); reimplemented.
            delta = 1e-3 * max(1.0, abs(xj))
            if xj + delta > hi[j]:
                extra[i, j] = (row(xj - delta) - row(xj)) / -delta
            else:
                extra[i, j] = (row(xj + delta) - row(xj)) / delta
        return np.concatenate([a, extra])

    # The sign of the residuals of the compiled sbmlsim-core 0.99.0 (MIT; no source read): prediction minus data,
    # measured on invented problems.
    def _sbmlsim_sign(self, a: np.ndarray, n_measurements: int | None = None) -> np.ndarray:
        """Residual rows (or Jacobian rows) in sbmlsim's orientation: its measurement residuals are prediction minus
        data, ``(T(h) - T(y)) / σ``, the negative of the core's ``(T(y) - T(h)) / σ``; the prior rows are the core's
        (``(v - μ) / sd``; sbmlsim's prior rows have a form of their own), and so are the scale rows of a noise which
        varies with x (sbmlsim's ``sqrt(2 t + c)``). Negation is exact."""
        a = np.array(a, dtype=float)
        a[: self.core.n_measurements if n_measurements is None else n_measurements] *= -1.0
        return a

    # Priors truncated at the bounds, NaN outside: sbmlsim 0.84.0 (MIT) `fit/priors.py` (read from its Python source);
    # the rows 1e3 and Jacobian rows NaN of the compiled sbmlsim-core 0.99.0 (MIT; no source read): measured on invented
    # problems; reimplemented.
    def _out_of_bounds(self, x: Any) -> list[int] | None:
        """As sbmlsim under the posterior (PEtab v2's priors are truncated at the bounds): x outside the box (on x's
        scale, so the box itself is inside) fails the evaluation when an estimated parameter has a prior (see
        :meth:`_has_estimated_priors`; without, sbmlsim's posterior has no prior and does not fail). Returns the rows
        sbmlsim marks, the prior rows of the parameters outside (1e3 in the residuals, NaN in the Jacobian; none for
        a parameter without a prior row or a uniform row), or None when x is inside, no estimated parameter has a
        prior, or the objective is the likelihood."""
        if self.settings.objective != "posterior" or not self._has_estimated_priors():
            return None
        xa = np.asarray(_not_masked(x), dtype=float)
        if xa.shape != (self.core.n_x,):
            return None  # the core's own error
        lo, hi = self.core.bounds
        outside = np.flatnonzero((xa < lo) | (xa > hi))
        if not outside.size:
            return None
        n = self._data_rows()
        return sorted({n + k for j in outside for k in self._prior_rows.get(self.pids[j], [])})

    # sbmlsim 0.84.0 (MIT) `fit/optimization.py:_sanitized`, reimplemented from reading its Python source.
    def _sanitized(self, r: np.ndarray, failed: bool) -> np.ndarray:
        """sbmlsim's ``_sanitized``: a residual which is not finite is ``FAILED_RESIDUAL`` and fails the evaluation."""
        finite = np.isfinite(r)
        if not finite.all():
            r, failed = np.where(finite, r, FAILED_RESIDUAL), True
        self._last_evaluation_failed = bool(failed)
        return r

    def _check_residual(self, s: "Settings") -> None:
        """sbmlsim's ``fit_residual`` under the likelihood and the posterior. ``normalized`` divides the residuals of
        sbmlsim's weighted least squares (which the core does not have) by the mean of the curve's data; the
        likelihood's residuals are those of the noise, so it changes no number, and sbmlsim refuses a curve whose
        data have the mean 0. The residuals to the baseline shift the measurements, which sbmlsim refuses."""
        # The rules and the messages are sbmlsim 0.84.0's (MIT) `fit/optimization.py:_initialize_inplace`, read from
        # its Python source; a curve is named by the document's observable and condition, not sbmlsim's mapping id.
        if s.residual.endswith("_to_baseline"):
            raise ValueError(
                f"'{self.opid}': the objective '{s.objective}' is the likelihood of the measurements, which the "
                f"residual '{s.residual.upper()}' shifts to the baseline of their curve; choose the residual "
                f"'ABSOLUTE' or 'NORMALIZED'.")
        if s.residual != "normalized":
            return
        curves: dict[tuple, list[float]] = {}
        for m in self._document["measurements"]:
            key = (m["observable"], m.get("condition"), m.get("experiment"))
            curves.setdefault(key, []).append(float(m["value"]))
        for (observable, condition, experiment), values in curves.items():
            if np.mean(values) == 0.0:
                where = "".join(f", {k} '{v}'" for k, v in (("condition", condition), ("experiment", experiment))
                                if v is not None)
                raise ValueError(f"'{self.opid}': observable '{observable}'{where}: normalized residuals require "
                                 "training data with a nonzero mean.")

    # --- sbmlsim's surface -------------------------------------------------------------------------------------
    def initialize(self, settings: Any = None) -> None:
        """Take ``settings`` (sbmlsim's ``FitSettings`` or :class:`Settings`, checked by :meth:`Settings.of`): the
        objective, the tolerances and, with ``scales="sbmlsim"``, the ``parameter_scale`` (the problem is compiled
        again when the scales change)."""
        s = Settings.of(settings)
        self._check_residual(s)
        if self._scales == "sbmlsim" and s.objective == "posterior":
            refused = _sbmlsim_refused_prior(self._document)
            if refused is not None:
                # The message text is copied verbatim from sbmlsim 0.84.0's output: its prefix is sbmlsim's (MIT)
                # `fit/core_problem.py:REFUSED_PROBLEM` (read from its source), the rest the refusal of the compiled
                # sbmlsim-core 0.99.0 (MIT; no source read).
                raise PriorRefusedError(
                    f"'{self.opid}': sbmlsim-core does not fit the problem: The document fitproblem/1 has the prior "
                    f"'{refused[1]}' of '{refused[0]}', which the engine does not evaluate.")
        doc = sbmlsim_scales(self._document, s.parameter_scale) if self._scales == "sbmlsim" else self._document
        if s.objective == "likelihood":
            # the core's problem without its priors (as sbmlsim's likelihood, which reads none): the core refuses a
            # prior with no mass inside the bounds, which sbmlsim's likelihood builds
            doc = _without_priors(doc)
        if self._effective is None or doc != self._effective:
            self._use(doc)
        self.settings = s
        self._core_rows = self._data_rows() if s.objective == "likelihood" else self.core.n_residuals
        self._rows = self._core_rows + (0 if s.objective == "likelihood" else len(self._uniform))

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
        ``_last_evaluation_failed`` set. Under the posterior, x outside the bounds fails: the prior rows of the
        parameters outside are 1e3 (sbmlsim's prior is not defined there)."""
        outside = self._out_of_bounds(x)
        try:
            r = self._sbmlsim_sign(self.core.residuals(x, **self.settings.simulation())[: self._core_rows])
            r, failed = self._with_uniform_rows(r, x, False), False
        except SolveFailedError:
            r, failed = self._failed(x, jacobian=False), True
        if outside is not None:
            r[outside], failed = FAILED_RESIDUAL, True
        return self._sanitized(r, failed)

    def optimizer_jacobian(self, x: Any) -> np.ndarray:
        """d residuals / dx at x, ``(rows, n_x)``, from forward sensitivities (the sign of :meth:`residuals`); the
        rows of an experiment whose simulation fails are 0. As sbmlsim's, it does not change
        ``_last_evaluation_failed``."""
        outside = self._out_of_bounds(x)
        try:
            j = self._sbmlsim_sign(self.core.jacobian(x, **self.settings.simulation())[: self._core_rows])
            j = self._with_uniform_rows(j, x, True)
        except SolveFailedError:
            j = self._failed(x, jacobian=True)
        if outside is not None:
            j[outside] = np.nan
        return j

    # The cost ½ Σ r² - offset of sbmlsim 0.84.0 (MIT) `fit/optimization.py:OptimizationProblem.cost_least_square` and
    # `fit/priors.py:JointPrior.offset` (read from its Python source), here the core's nll: equal (the core's priors are
    # PEtab's densities of the linear value, truncated at the bounds, as sbmlsim's; measured on invented problems).
    def cost_least_square(self, x: Any) -> float:
        """sbmlsim's cost at x, ``½ Σ r² - offset``: the negative log-likelihood (``likelihood``: of the data) or
        log-posterior (``posterior``), the core's ``nll`` (PEtab v1's terms); infinite for a failed evaluation, which
        sets ``_last_evaluation_failed``; under the posterior, x outside the bounds fails (as sbmlsim's)."""
        if self._out_of_bounds(x) is not None:
            self._last_evaluation_failed = True
            return float("inf")
        try:
            e = self._objective_problem().evaluate(x, **self.settings.simulation())
        except SolveFailedError:
            self._last_evaluation_failed = True
            return float("inf")
        self._sanitized(np.asarray(e["residuals"]), False)
        if self._last_evaluation_failed:
            return float("inf")
        # sbmlsim's uniform prior with density 0 at a bound (see _uniform_rows): its row 1e3 instead of `inside`
        # (measured from the compiled sbmlsim-core 0.99.0 (MIT; no source read))
        shift = self._uniform_shift if self.settings.objective == "posterior" else 0.0
        shift += sum(math.log(w) for w in self._implicit_uniform_widths())
        return float(e["nll"]) + shift + sum(edge.penalty for edge in self._zero_density(x))

    def cost_constant(self, x: Any = None) -> float:
        """What ``½ Σ residuals(x)²`` of this problem leaves out of sbmlsim's ``½ Σ residuals(x)²`` under the
        settings' objective: sbmlsim's rows of a fixed noise, which the core does not have, and the constants by
        which its prior rows differ (the core's ``Problem::cost_constant``). The sum does not depend on x; x
        (default: the start values) is where the problem is simulated to read it. Raises ``SolveFailedError`` when
        that simulation fails; NaN with a correlated prior whose difference is not a constant.
        :meth:`cost_least_square` is sbmlsim's cost without sbmlsim's offset of these rows and needs no constant."""
        if x is None:
            x = self.to_scale([p.start_value for p in self.parameters])
        value = float(self._objective_problem().evaluate(x, **self.settings.simulation())["cost_constant"])
        if self.settings.objective == "posterior":
            # a row of :func:`_uniform_rows` is in ``residuals`` as sbmlsim's, so it is not left out
            value -= sum(0.5 * inside * inside for _, _, inside, _ in self._uniform)
        # sbmlsim's row of such a prior: ½ r² = ½ + max(ln w, 0)
        return value + sum(0.5 + max(math.log(w), 0.0) for w in self._implicit_uniform_widths())

    # The signature, defaults and None per run of another algorithm: sbmlsim 0.84.0 (MIT)
    # `fit/optimization.py:OptimizationProblem.start_values`, reimplemented from reading its Python source (only the
    # START sampling).
    def start_values(self, size: int, algorithm: Any = _LEAST_SQUARE, sampling: Any = _LOGUNIFORM_LHS,
                     seed: int | None = None) -> list[np.ndarray | None]:
        """sbmlsim's ``start_values(size, algorithm=LEAST_SQUARE, sampling=LOGUNIFORM_LHS, seed=None)``: one start
        per run in the model's units, ``None`` per run for another algorithm (the global optimizer draws its own).
        ``START`` is every run at the parameters' ``start_value``. The other designs are sbmlsim's in kind, not in
        their points: they are drawn from the core's own streams (``_core.start_design``; owner decision
        2026-12-27), a parameter searched on ``log`` / ``log10`` log-uniform under the ``LOGUNIFORM`` designs and
        every other one uniform; ``seed`` ``None`` draws one, as sbmlsim. ``algorithm`` is sbmlsim's enum member (an
        object with ``name``): for a string sbmlsim returns ``None`` per run, which the backend does not copy, it
        raises ``InputError``."""
        algo = _choice(algorithm) if hasattr(algorithm, "name") else None
        if algo not in ("least_square", "differential_evolution"):
            # sbmlsim returns None per run for anything but its LEAST_SQUARE member: a string such as
            # 'LEAST_SQUARE' and a sampling given in its place included
            raise InputError(f"input: algorithm is sbmlsim's OptimizationAlgorithmType LEAST_SQUARE or "
                             f"DIFFERENTIAL_EVOLUTION, not {algorithm!r} (sbmlsim returns None per run for any "
                             "other value, a string included; the sampling is the third argument)")
        if algo != "least_square":
            return [None] * int(size)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0):
            # The check and its message (copied verbatim): sbmlsim 0.84.0 (MIT) `fit/optimization.py:fit_seed`, read
            # from its Python source.
            raise ValueError(f"The seed of a fit is a non-negative integer, not {seed!r}.")  # sbmlsim's fit_seed
        name = _choice(sampling)
        start = [p.start_value for p in self.parameters]
        if name == "start":
            return [np.array(start, dtype=float) for _ in range(int(size))]
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
        lower, upper = self.bounds
        rows = _core.start_design(lower, upper, start, [s != "lin" for s in self.scales], int(size),
                                  sampling=name, seed=int(seed))
        return [np.array(row, dtype=float) for row in rows]

    # --- the core's own calls, in the problem's terms ------------------------------------------------------------
    def evaluate(self, x: Any) -> dict:
        """Residuals and objective terms at x (the compiled module's ``evaluate``), at the settings' tolerances."""
        return self.core.evaluate(x, **self.settings.simulation())

    def simulate(self, x: Any = None, **kwargs) -> list[dict]:
        """Trajectories per experiment at x (default: the nominal values); keywords as the compiled module's
        ``simulate`` (``selections``, ``times``, ``experiments``); tolerances from the settings unless given."""
        return self.core.simulate(x, **{**self.settings.simulation(), **kwargs})

    def _x0(self, start: Any, clip: bool) -> np.ndarray:
        x0 = np.asarray(self.to_scale(_not_masked(start)), dtype=float)
        if clip:
            lo, hi = self.core.bounds
            x0 = np.clip(x0, lo, hi)
        return x0

    def _with_values(self, row: dict) -> dict:
        row["values"] = dict(zip(self.pids, (float(v) for v in self.from_scale(row["x"]))))
        return row

    def fit(self, starts: Any = None, *, clip: bool = True, threads: int = 1, algorithm: Any = None,
            size: int | None = None, seed: int | None = None, indices: Sequence[int] | None = None, **options) -> dict:
        """The core's multistart least squares of the objective (in place of sbmlsim's ``run_optimization``; the
        likelihood fits the problem without its priors) from ``starts`` (rows in the model's units; default one start
        at the parameters' ``start_value``), each moved into the bounds (``clip``, as PhosKinTime's SciPy engine does)
        on x. ``options``: the compiled module's ``fit`` keywords (``optimizer`` default ``ptrf``, ``ptrf_structure``,
        ``ftol``, ``xtol``, ``gtol``, ``max_nfev``, ``max_iter``, ``progress``, ``cancel`` (see
        :mod:`phoskintime_core.fit_progress`); tolerances of the simulation from the settings).
        Returns its dict; each start also has ``values`` (the fitted point by pid, in the model's units). Under the
        posterior with a bound where sbmlsim's uniform prior has density 0 (:func:`_uniform_rows`), only ``ptrf``
        and ``trf`` (and ``de``, whose members are drawn inside the bounds) are taken: the others can end exactly on
        that bound and raise ``UnsupportedError``.

        ``algorithm`` is sbmlsim's ``OptimizationAlgorithmType`` member; ``DIFFERENTIAL_EVOLUTION`` is the core's
        ``optimizer="de"`` (:meth:`_fit_differential_evolution`, with ``size``, ``seed`` and ``indices``)."""
        if algorithm is not None:
            algo = _choice(algorithm) if hasattr(algorithm, "name") else None
            if algo == "differential_evolution":
                return self._fit_differential_evolution(starts, size, seed, indices, threads, options)
            if algo != "least_square":
                raise InputError(f"input: algorithm is sbmlsim's OptimizationAlgorithmType LEAST_SQUARE or "
                                 f"DIFFERENTIAL_EVOLUTION, not {algorithm!r}")
        if size is not None or seed is not None or indices is not None:
            raise InputError("input: size, seed and indices are of DIFFERENTIAL_EVOLUTION; least squares runs from "
                             "`starts`")
        rows = ([[p.start_value for p in self.parameters]] if starts is None else
                np.atleast_2d(np.asarray(_not_masked(starts))))
        x0 = np.array([self._x0(s, clip) for s in rows], dtype=float).reshape(len(rows), self.core.n_x)
        self._interior_optimizer(options)
        out = self._objective_problem().fit(x0, threads=int(threads), **{**self.settings.simulation(), **options})
        for row in out["starts"]:
            self._not_at_zero_density(row)
            self._with_values(row)
        return out

    def _fit_differential_evolution(self, starts: Any, size: int | None, seed: int | None,
                                    indices: Sequence[int] | None, threads: int, options: Mapping) -> dict:
        """The runs ``indices`` (default all) of a differential evolution of ``size`` runs from ``seed`` (``None``
        draws one, as sbmlsim), as sbmlsim's ``run_optimization`` with ``DIFFERENTIAL_EVOLUTION``: a run starts from
        no point (``starts`` is None or sbmlsim's ``None`` per run) and draws from the stream of the seed advanced by
        its index, so the runs of a resumed fit are those of the whole one. ``options``: sbmlsim's arguments of the
        optimizer (``maxiter``, ``popsize``, ``tol``, ``atol``, ``mutation`` as ``(min, max)``, ``recombination``,
        ``polish`` of ``"least_squares"`` or False; ``updating``, ``strategy`` and ``init`` of their one value) and
        the core's ``ftol``, ``xtol``, ``gtol``, ``max_nfev`` (of the polish), ``max_seconds``, ``de_lanes`` and
        ``de_threads``. Returns the dict
        of :meth:`fit`, each start with its ``run`` index, ``options["optimizer_kwargs"]`` what sbmlsim records; of
        runs which are not one block, without ``optima`` and ``unconverged_starts``."""
        if starts is not None:
            if any(s is not None for s in starts):
                raise InputError("input: a differential evolution starts from no point: starts is None or None per run")
            if size is not None and int(size) != len(starts):
                raise InputError(f"input: size {size} and {len(starts)} starts")
            size = len(starts)
        size = 1 if size is None else int(size)
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1, dtype=np.uint64)[0])
        elif isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0:
            # sbmlsim 0.84.0 (MIT) `fit/optimization.py:fit_seed`, its check and message, read from its Python source
            raise ValueError(f"The seed of a fit is a non-negative integer, not {seed!r}.")
        runs = list(range(size)) if indices is None else sorted({int(k) for k in indices})
        if not runs or runs[0] < 0 or runs[-1] >= size:
            raise InputError(f"input: indices are runs of 0 to {size - 1}, not {indices!r}")

        kwargs, core = {}, {}
        names = {"maxiter": "de_max_generations", "popsize": "de_popsize", "tol": "de_tol", "atol": "de_atol",
                 "recombination": "de_cr"}
        fixed = {"updating": "deferred", "strategy": "best1bin", "init": "latinhypercube"}
        for key, value in options.items():
            if key in ("ftol", "xtol", "gtol", "max_nfev", "max_seconds", "de_lanes", "de_threads"):
                core[key] = value
                continue
            if key == "optimizer" and value == "de":
                continue
            if key in names:
                core[names[key]] = value
            elif key == "mutation" and np.ndim(value) == 1 and len(value) == 2:
                core["de_dither"] = np.asarray(value, dtype=float)
                value = [float(v) for v in value]
            elif key == "polish" and (value is False or value == "least_squares"):
                core["de_polish"] = bool(value)
            elif not (key in fixed and value == fixed[key]):
                raise UnsupportedError(f"unsupported: the argument {key}={value!r} of a differential evolution")
            kwargs[key] = value.item() if isinstance(value, np.generic) else value

        self._interior_optimizer({"optimizer": "de"})
        problem = self._objective_problem()
        blocks: list[list[int]] = []
        for k in runs:
            if blocks and k == blocks[-1][-1] + 1:
                blocks[-1].append(k)
            else:
                blocks.append([k])
        outs = [problem.fit(np.zeros((len(b), self.core.n_x)), threads=int(threads), optimizer="de", de_seed=int(seed),
                            de_run=b[0], **{**self.settings.simulation(), **core}) for b in blocks]
        out = outs[0]
        if len(outs) > 1:
            out = {"starts": [row for o in outs for row in o["starts"]], "options": out["options"],
                   "threads": out["threads"], "wall_seconds": sum(o["wall_seconds"] for o in outs)}
        for k, row in zip(runs, out["starts"]):
            row["run"] = k
            self._not_at_zero_density(row)
            self._with_values(row)
        out["options"]["optimizer_kwargs"] = kwargs
        return out

    #: the core's optimizers whose iterates stay strictly inside the bounds (pkt-trf and basin's TRF repair every
    #: trial point to the open box; de draws and repairs its members in the box, on a bound with probability 0); blm scales its step back by 0.995 of the distance, which can round onto a
    #: bound, and lbfgsb and tnc project onto the bounds
    _INTERIOR_OPTIMIZERS = ("ptrf", "trf", "de")

    def _interior_optimizer(self, options: Mapping) -> None:
        """Refuse an optimizer which can end exactly on a bound where sbmlsim's uniform prior has density 0 (see
        :func:`_uniform_rows`): the core's result would report its own cost there, about 5e5 below sbmlsim's."""
        if self.settings.objective != "posterior" or not self._uniform:
            return
        name = options.get("optimizer")
        name = "ptrf" if name is None else str(name)  # None: the core's default
        if name not in self._INTERIOR_OPTIMIZERS:
            pids = [pid for _, pid, _, _ in self._uniform]
            raise UnsupportedError(
                f"unsupported: optimizer '{name}' with the uniform priors of {pids}, whose density is 0 at a bound "
                "(sbmlsim's cost there about 5e5 higher than the core's): it can end exactly on the bound; use "
                "'ptrf' or 'trf', whose iterates stay strictly inside the bounds")

    def _not_at_zero_density(self, row: Mapping) -> None:
        """A guard: a result exactly at a bound of density 0 (which ptrf and trf cannot reach) raises, so that no
        cost other than sbmlsim's is reported there."""
        at = self._zero_density(row["x"]) if row.get("x") is not None else []
        if at:
            raise CoreError(
                f"internal: a fit ended exactly at the bound {at[0].x!r} of '{at[0].pid}', where sbmlsim's uniform "
                "prior has density 0; its cost there is not the core's")

    def fit_start(self, start: Any, *, held: Sequence[int] = (), clip: bool = True, **options) -> dict:
        """One fit of the objective from ``start`` (model units) with the parameters ``held`` (indices into x) kept:
        a profile refit. Returns the per-start dict of :meth:`fit`. A parameter held exactly at a bound where
        sbmlsim's uniform prior has density 0 (see :func:`_uniform_rows`) raises ``UnsupportedError``: the core's fit
        would stay there with its own cost, where sbmlsim's is about 5e5 higher."""
        x0 = self._x0(start, clip)
        self._interior_optimizer(options)
        held = [int(j) for j in held]
        at = [e for e in self._zero_density(x0) if e.j in held]
        if at:
            raise UnsupportedError(
                f"unsupported: fit_start with '{at[0].pid}' held at its bound {at[0].x!r}, where sbmlsim's uniform "
                "prior has density 0 (its cost about 5e5 higher, the core's fit's that of the interval widened to the "
                "bounds); hold it inside the bounds")
        out = self._objective_problem().fit_start(x0, held=held, **{**self.settings.simulation(), **options})
        self._not_at_zero_density(out)
        return self._with_values(out)

    def x_of(self, values: Mapping[str, float] | Any) -> np.ndarray:
        """x of model-unit values given by pid (a mapping, or an object with ``values`` such as sbmlsim's
        ParameterSet); every estimated parameter must be named."""
        return self.to_scale(self._values_of(values))

    def _values_of(self, values: Mapping[str, float] | Any) -> np.ndarray:
        """The model-unit values of :meth:`x_of`, in the order of ``pids``."""
        vals = values if isinstance(values, Mapping) else getattr(values, "values", None)
        if not isinstance(vals, Mapping):
            raise InputError(f"input: values by pid (a mapping or a ParameterSet), not {type(values).__name__}")
        missing = [p for p in self.pids if p not in vals]
        if missing:
            raise InputError(f"input: no value for {', '.join(missing)}")
        return np.array([float(vals[p]) for p in self.pids], dtype=float)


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
    docstring); ``"document"`` keeps the v1 ``parameterScale`` and refuses a table without it. ``opid`` defaults to
    sbmlsim's id of the problem (:func:`_sbmlsim_opid`: ``PetabExperiment`` for PhosKinTime's exports)."""
    from .petab_import import from_petab  # noqa: PLC0415 (libsbml only when called)

    if scales == "document":
        _v1_scales_given(Path(petab_v1_dir))
    return load_core(from_petab(petab_v1_dir), settings, opid=opid or _sbmlsim_opid(Path(petab_v1_dir)),
                     scales=scales)


#: sbmlsim's id of a PEtab problem without an id of its own (``sbmlsim.fit.petab_v2.reader.PetabReader``)
# sbmlsim 0.84.0 (MIT) `fit/petab_v2/reader.py:PetabReader.__init__`: the extension's opid, else the problem's id, else
# `PetabExperiment`; read from its Python source.
SBMLSIM_PETAB_OPID = "PetabExperiment"


def _sbmlsim_opid(petab_v1_dir: Path) -> str:
    """The id sbmlsim gives the PEtab v2 conversion of a PEtab v1 problem (its reader: the ``sbmlsim`` extension's
    ``opid``, else the problem's ``id``, else ``PetabExperiment``; petab1to2 writes no extension and keeps the YAML's
    other keys), so that the backend's messages and ``posterior.json`` name the problem as sbmlsim does."""
    import yaml  # noqa: PLC0415 (PyYAML, as petab_import)

    spec = yaml.safe_load((petab_v1_dir / "problem.yaml").read_text()) or {}
    given = spec.get("id") if isinstance(spec, dict) else None
    if given is None:
        return SBMLSIM_PETAB_OPID
    # sbmlsim's PEtab v2 problem config: a string (pydantic) matching PEtab's identifier pattern (its JSON schema,
    # which jsonschema tests with re.search); measured: 123, true, '' and '007' fail its validation
    if not isinstance(given, str):
        # The bracketed text is pydantic's error of petab 0.11.0's (MIT) `petab/v2/core.py:ProblemConfig`, as sbmlsim
        # 0.84.0 raises it: copied verbatim from its output on invented problems.
        raise PetabIdError(f"input: the problem's id {given!r} is not a string (sbmlsim's PEtab v2 validation: "
                           f"Input should be a valid string [type=string_type, input_value={given!r}, "
                           f"input_type={type(given).__name__}])")
    if not re.search(_PETAB_ID, given):
        raise _id_pattern_error(given)
    return given


#: PEtab's identifier pattern, as sbmlsim's PEtab v2 reader validates a problem's ``id``
# The pattern and the schema below are copied verbatim from petab 0.11.0 (MIT) `petab/schemas/petab_schema.v2.0.0.yaml`,
# which sbmlsim 0.84.0's reader validates with jsonschema.
_PETAB_ID = r"^[a-zA-Z_]\w*$"

#: the schema of a problem's ``id`` in PEtab v2's JSON schema, which jsonschema's error names
_PETAB_ID_SCHEMA = {"type": "string",
                    "description": "Identifier of the PEtab problem.\n\nThis is optional and has no effect on the "
                                   "PEtab problem itself.\n",
                    "pattern": _PETAB_ID}

_ID_ERRORS: dict = {}


# jsonschema's (MIT) ValidationError of that pattern, as sbmlsim 0.84.0 (MIT) raises it: its class, message and str
# measured on invented problems; built with jsonschema's own class where it is installed.
def _id_pattern_error(given: str) -> Exception:
    """The error of a problem id which fails PEtab's pattern: sbmlsim's (measured) is jsonschema's ``ValidationError``
    of the pattern (not a ``ValueError``), its ``message`` ``'007' does not match '^[a-zA-Z_]\\\\w*$'``. Where
    ``jsonschema`` is importable (the package does not depend on it; sbmlsim does), the error is that
    ``ValidationError`` (a subclass of it named so, not a ``ValueError``, and the backend's ``InputError``), with its
    message, validator, instance, schema and paths, so ``str`` is sbmlsim's too; otherwise a :class:`PetabIdError`
    (a ``ValueError``) with the message."""
    message = f"{given!r} does not match {_PETAB_ID!r}"
    try:
        from jsonschema import ValidationError  # noqa: PLC0415 (optional: sbmlsim's class where it is installed)
    except ImportError:
        return PetabIdError(message)
    cls = _ID_ERRORS.get(ValidationError)
    if cls is None:

        class _ValidationError(InputError, ValidationError):
            """jsonschema's ``ValidationError`` of an id failing PEtab's pattern (sbmlsim's), and an ``InputError``."""

            def __init__(self, given: str) -> None:
                ValidationError.__init__(self, f"{given!r} does not match {_PETAB_ID!r}", validator="pattern",
                                         path=("id",), validator_value=_PETAB_ID, instance=given,
                                         schema=dict(_PETAB_ID_SCHEMA), schema_path=("properties", "id", "pattern"))

            __str__ = ValidationError.__str__

        _ValidationError.__name__ = _ValidationError.__qualname__ = "ValidationError"  # as sbmlsim's class reads
        cls = _ID_ERRORS[ValidationError] = _ValidationError
    return cls(given)


# The fields after sbmlsim 0.84.0 (MIT) `fit/fisher.py:FisherInformation` (matrix, pids, sid, values, objective), read
# from its Python source.
@dataclass
class FisherResult:
    """sbmlsim's ``fisher_information`` result as PhosKinTime reads it: ``matrix`` (n x n, on x's scales: J_dᵀ J_d
    of the data rows, from forward sensitivities), ``pids``, the point ``x`` (the platform's x of the values, as
    sbmlsim's posterior mean is; :func:`_point`), and what
    :func:`posterior_laplace` checks a Fisher information by: ``sid``, ``values`` (model units) and ``objective``."""

    matrix: np.ndarray
    pids: list[str]
    x: np.ndarray
    sid: str = "fisher"
    values: np.ndarray | None = None
    objective: str = "posterior"


# The mean is sbmlsim 0.84.0's (MIT) `fit/posterior.py:ParameterPosterior.mean` (`to_scale` with Python's math, read
# from its Python source); x_libm is libm's x as the compiled sbmlsim-core 0.99.0 (MIT; no source read) takes it (it
# links libm 0.2.16): measured on invented problems.
def _point(problem: CoreProblem, settings: Any, ps: Any) -> tuple[np.ndarray, np.ndarray]:
    """``(x, x_libm)`` of the parameter set ``ps``. With ``scales="sbmlsim"`` x is the platform's (Python's
    ``math.log`` / ``log10``), which sbmlsim reports (its posterior mean), else the core's ``to_scale``; the core is
    evaluated at :func:`_core_point` of it. x_libm is sbmlsim-core's, libm's ``log`` /
    ``log10`` (:func:`libm_to_scale`), one ulp from the platform's at some values (measured: 4.7 % of ln and 1.6 %
    of log10 bound values), from which sbmlsim takes its prior stencil (:func:`_laplace_prior_points`)."""
    _with_settings(problem, settings)
    values = problem._values_of(ps)
    core = problem.core
    if problem._scales == "sbmlsim":
        x = _platform_to_scale(values, list(core.parameter_scales))
    else:
        x = np.asarray(core.to_scale(values), dtype=float)
    return x, np.asarray(libm_to_scale(values, list(core.parameter_scales)), dtype=float)


def _core_point(problem: CoreProblem, ps: Any, x: np.ndarray) -> np.ndarray:
    """The point the core is evaluated at for x of the parameter set ``ps``: clipped into the core's (libm's) bounds
    on x wherever the values are within theirs (the platform's x can be an ulp outside); values outside raise in the
    core."""
    values = problem._values_of(ps)
    lo, hi = (np.asarray(v, dtype=float) for v in problem.core.bounds)
    llo, lhi = (np.asarray(v, dtype=float) for v in problem.core.bounds_linear)
    return np.where((values >= llo) & (values <= lhi), np.clip(x, lo, hi), x)


def _simulated(problem: CoreProblem, core: Any, ps: Any, x: np.ndarray) -> dict:
    """``core.laplace`` at x (the data's curvature and the prior's Hessian); a failed simulation raises sbmlsim's
    error in its words (:class:`SimulationFailedError`)."""
    try:
        return core.laplace(_core_point(problem, ps, x), **problem.settings.simulation())
    except SolveFailedError as e:
        # The message text is copied verbatim from the output of sbmlsim 0.84.0, made by the compiled sbmlsim-core
        # 0.99.0 (MIT; no source read) (measured on invented problems).
        raise SimulationFailedError(
            f"'{problem.opid}': the simulations of the parameter set '{_sid(ps)}' failed (an integration of a condition "
            "failed), so the Fisher information of the complete data cannot be evaluated.") from e


# sbmlsim's Fisher information of a noise which varies with x is J'J of every row of the data, its scale rows too:
# measured on invented problems (the compiled sbmlsim-core 0.99.0 (MIT; no source read)). The core's own Laplace takes
# the expected information of a normal instead (pkt-fit's laplace.rs), which is not sbmlsim's.
def _scale_row_fisher(problem: CoreProblem, core: Any, ps: Any, x: np.ndarray) -> np.ndarray | None:
    """``J'J`` of the measurement and scale rows at x, or None for a problem without scale rows; a failed
    simulation raises as :func:`_simulated`'s."""
    if not problem.core.n_scale_rows:
        return None
    try:
        j = core.jacobian(_core_point(problem, ps, x), **problem.settings.simulation())[: problem._data_rows()]
    except SolveFailedError as e:
        _simulated(problem, core, ps, x)  # sbmlsim's error
        raise SimulationFailedError(f"'{problem.opid}': the Jacobian of the parameter set '{_sid(ps)}' failed") from e
    return j.T @ j


# The `step` of sbmlsim 0.84.0 (MIT) `fit/fisher.py:fisher_information` (central differences when given), read from its
# Python source.
def _no_step(step: Any, where: str) -> None:
    """sbmlsim takes the data's Jacobian by central differences of the relative ``step`` when one is given; the
    core's is from forward sensitivities, which a step does not change."""
    if step is not None:
        raise UnsupportedError(f"unsupported: {where}(step={step!r}) (sbmlsim's central differences of the data's "
                               "Jacobian; the core's Jacobian is from forward sensitivities: leave step None)")


def _sid(ps: Any) -> str:
    return str(getattr(ps, "sid", "values"))


# The signature of sbmlsim 0.84.0 (MIT) `fit/fisher.py:fisher_information`, read from its Python source; the matrix is
# the core's own (forward sensitivities).
def fisher_information(problem: CoreProblem, settings: Any, ps: Any, alpha: float = 0.95, step: float | None = None,
                       rank_tolerance: float | None = SBMLSIM_RANK_TOLERANCE, n_cores: int | None = None,
                       require_sensitivities: bool = False) -> FisherResult:
    """sbmlsim's ``fisher_information(problem, settings, parameter_set, alpha=, step=, rank_tolerance=, n_cores=,
    require_sensitivities=)`` on the core: the Fisher information of the data rows at ``ps`` (values by pid in the
    model's units), from the core's forward sensitivities. ``alpha``, ``rank_tolerance``, ``n_cores`` and
    ``require_sensitivities`` do not change sbmlsim's matrix and are not used; a ``step`` (sbmlsim's central
    differences) raises ``UnsupportedError``."""
    del alpha, rank_tolerance, n_cores, require_sensitivities
    _no_step(step, "fisher_information")
    x = _point(problem, settings, ps)[0]
    matrix = _scale_row_fisher(problem, problem.core, ps, x)
    if matrix is None:
        matrix = np.asarray(_simulated(problem, problem.core, ps, x)["fisher"])
    return FisherResult(matrix=matrix, pids=problem.pids, x=x, sid=_sid(ps),
                        values=np.asarray(problem.from_scale(x), dtype=float), objective=problem.settings.objective)


# Matches the compiled sbmlsim-core 0.99.0 (MIT; no source read): the check (relative 1e-12) measured on invented
# problems, its message copied verbatim from its output; reimplemented.
def _check_fisher(problem: CoreProblem, ps: Any, x: np.ndarray, fisher: Any) -> None:
    """sbmlsim's check of a Fisher information given to ``posterior_laplace`` (sbmlsim-core's, measured): its
    parameters and objective are the problem's, and its values are the parameter set's to a relative 1e-12
    (accepted at 9.9e-13, refused at 1.01e-12, on a linear and a log10 parameter)."""
    pids = list(getattr(fisher, "pids", []) or [])
    values = getattr(fisher, "values", None)
    objective = _choice(getattr(fisher, "objective", ""))
    del x
    mine = problem._values_of(ps)
    same = (pids == problem.pids and values is not None and len(values) == len(mine)
            and all(math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0) for a, b in zip(values, mine))
            and objective == problem.settings.objective)
    if not same:
        raise FisherMismatchError(
            f"'{problem.opid}': the Fisher information of '{getattr(fisher, 'sid', '?')}' (objective '{objective}') "
            f"is not the one of the parameter set '{_sid(ps)}' (objective '{problem.settings.objective}').")


#: sbmlsim's distance of a parameter "at a bound" in a Laplace posterior, of the width of its bounds on x's scale
#: (measured: at 1e-3 of the width, not at 1.1e-3, on log10 widths 5 and 2 and linear widths 5 and 50)
# Matches the compiled sbmlsim-core 0.99.0 (MIT; no source read): value measured on invented problems.
_AT_BOUND = 1e-3

#: the 0.975 quantile of the standard normal (SciPy's ``norm.ppf(0.975)``; the 95 % interval of sbmlsim's problems)
# SciPy's (BSD-3-Clause) `scipy.stats.norm.ppf(0.975)`, the quantile the problems of sbmlsim-core 0.99.0 (MIT, compiled)
# use: measured on invented problems.
_Z95 = 1.959963984540054


# Matches the compiled sbmlsim-core 0.99.0 (MIT; no source read): the rule measured on invented problems, the two
# messages copied verbatim from its output; reimplemented.
def _laplace_problems(problem: CoreProblem, x: np.ndarray, sd: np.ndarray) -> list[str]:
    """sbmlsim's problems of a Laplace posterior, in its words: a parameter within ``_AT_BOUND`` of the width of its
    bounds (on x's scale) of a bound, else one whose 95 % interval reaches past a bound."""
    lo, hi = problem._box()
    out = []
    for k, pid in enumerate(problem.pids):
        if min(x[k] - lo[k], hi[k] - x[k]) <= _AT_BOUND * (hi[k] - lo[k]):
            out.append(f"'{pid}' is at a bound, the posterior is cut off there and is no normal")
        elif x[k] - _Z95 * sd[k] < lo[k] or x[k] + _Z95 * sd[k] > hi[k]:
            out.append(f"the 95 % interval of '{pid}' reaches past a bound, which cuts off the posterior")
    return out


#: sbmlsim's relative step of the prior's Hessian in its Laplace posterior (``sbmlsim.fit.posterior.PRIOR_STEP``)
# The value of sbmlsim 0.84.0 (MIT) `fit/posterior.py:PRIOR_STEP`, read from its Python source.
_PRIOR_STEP = 1e-4


# Rust's `{:e}` as the messages of the compiled sbmlsim-core 0.99.0 (MIT; no source read) show it: measured on invented
# matrices; reimplemented.
def _rust_exp(v: float) -> str:
    """``v`` as Rust's ``{:e}`` writes it (sbmlsim-core's matrix checks): the shortest digits in scientific notation,
    the exponent without a sign for positive powers and without padding (``5e0``, ``1.5560338499590869e3``,
    ``-1e-3``, ``0e0``, ``NaN``, ``inf``)."""
    v = float(v)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    sign = "-" if math.copysign(1.0, v) < 0 else ""
    if v == 0.0:
        return f"{sign}0e0"
    t = decimal.Decimal(repr(abs(v))).normalize().as_tuple()
    digits = "".join(map(str, t.digits))
    e = len(digits) - 1 + t.exponent
    mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    return f"{sign}{mantissa}e{e}"


# The first checks and their classes are sbmlsim 0.84.0's (MIT) `fit/fisher.py:FisherInformation.to_dict` and
# `_fingerprint` (reimplemented from reading its Python source); then `fisher_decomposition` of the compiled
# sbmlsim-core 0.99.0 (MIT; no source read): rule measured on invented matrices, messages copied verbatim from its
# output; reimplemented.
def _check_fisher_matrix(fisher: Any) -> np.ndarray:
    """sbmlsim's checks of the matrix of a Fisher information given to ``posterior_laplace``, which it makes first
    (``FisherInformation.to_dict``: sbmlsim-core's ``fisher_decomposition``; measured on 90 matrices): a square matrix
    of at least one parameter, finite (the first entry in row-major order which is not), symmetric to 1e-12 of its
    largest entry (``|a[i, j] - a[j, i]| <= 1e-12 max |a|``, i > j in row-major order; the threshold measured to the
    ulp at four scales); otherwise :class:`FisherMatrixError` with sbmlsim's message. Before these, as sbmlsim's
    ``to_dict`` (measured): the rows are read as numbers (``[[float(v) for v in row] for row in matrix]``: a 1-D
    matrix, whose rows are numbers, and a 3-D one, whose entries are arrays, raise Python's ``TypeError``), then the
    matrix's ``shape`` and ``dtype`` (a list or tuple, which has none, raises ``AttributeError``). Returns the
    matrix."""
    m = getattr(fisher, "matrix", None)
    for row in m:  # sbmlsim's FisherInformation.to_dict: a TypeError for a 1-D and a 3-D matrix
        for v in row:
            float(v)
    for name in ("shape", "dtype"):  # sbmlsim's _fingerprint: an AttributeError for a list
        getattr(m, name)
    a = np.asarray(m, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise FisherMatrixError(f"The Fisher information must be a square matrix, not of the shape {tuple(a.shape)}.")
    if a.size == 0:
        raise FisherMatrixError("The Fisher information of no parameters has no statistics.")
    bad = np.argwhere(~np.isfinite(a))
    if bad.size:
        i, j = (int(v) for v in bad[0])
        raise FisherMatrixError(f"The matrix is not finite: a[{i}, {j}] = {_rust_exp(a[i, j])}.")
    tol = 1e-12 * float(np.max(np.abs(a)))
    for i in range(a.shape[0]):
        for j in range(i):
            if abs(a[i, j] - a[j, i]) > tol:
                raise FisherMatrixError(f"The matrix is not symmetric: a[{i}, {j}] = {_rust_exp(a[i, j])}, "
                                        f"a[{j}, {i}] = {_rust_exp(a[j, i])}.")
    return a


# Matches `stats_posterior_laplace` of the compiled sbmlsim-core 0.99.0 (MIT; no source read): stencil, supports and
# refusal measured on invented problems, the message copied verbatim from its output; reimplemented. The step is sbmlsim
# 0.84.0's `PRIOR_STEP`.
def _laplace_prior_points(problem: CoreProblem, x_libm: np.ndarray) -> None:
    """sbmlsim's refusal of a Laplace posterior whose prior is not defined where its Hessian is taken (sbmlsim-core
    0.99's ``stats_posterior_laplace``, measured on invented problems: every refusal and its message).

    Under ``posterior``, with a prior on an estimated parameter (else sbmlsim has no prior there), sbmlsim takes the
    prior's Hessian by central differences of the step h_j = 1e-4 max(1, |x_j|) around a centre moved inside the
    bounds (on x's scale: c_j = x_j, then ``ub - h`` if ``c_j + h > ub``, then ``lb + h`` if ``c_j - h < lb``), at the
    points c ± h_j e_j, parameter by parameter (upper first), with every other parameter at its c_k. A point where
    the prior has density 0 raises sbmlsim's ``ValueError`` ``The prior is not defined at [values], its Hessian
    cannot be computed.``, naming the values of the first such point (Python's repr). Every prior of sbmlsim is
    truncated at the parameter's bounds, so the density of every estimated parameter is 0 outside its bounds, and
    a uniform prior's outside its interval too: the support is [max(a, lb), min(b, ub)], [lb, ub] for a normal or
    log-normal prior and for a parameter without a prior (petab1to2's uniform prior of the bounds), closed (a lin
    value on a bound has density; measured). Its values are libm's (``libm_from_scale``), not clipped into the
    bounds: so it refuses within h of a bound which libm's round trip leaves (measured: 0.0005, 0.0025 and 5 on log10,
    0.0002 and 0.0006 on ln), whatever the prior, and within h of a bound outside a flat prior a few ulps inside the
    bounds. ``x_libm`` is libm's x of the parameter set's values (:func:`_point`), and the box the centre is moved
    into is libm's x of the bounds (``libm_to_scale`` of the bounds in the model's units), not the core's (the
    platform's), which differ by an ulp at some bounds (measured: on ln and log10 bounds where libm's x lies outside
    the platform's and inside it, both edges). A normal prior's density underflowing to 0 (|z| above about 38) is
    not reproduced."""
    s = problem.settings
    if s.objective != "posterior" or not problem._has_estimated_priors():
        return
    core = problem.core
    by_id = {q["id"]: q for q in problem._effective["parameters"]}
    llo, lhi = (np.asarray(v, dtype=float) for v in core.bounds_linear)
    scales = list(core.parameter_scales)
    lo, hi = (np.asarray(libm_to_scale(v, scales), dtype=float) for v in (llo, lhi))  # sbmlsim's box: libm's x
    support = []  # (lower, upper) of the linear value, and (a, b) on x's scale or None
    for j, pid in enumerate(core.parameter_ids):
        prior = by_id[pid].get("prior") or {}
        kind = prior.get("type")
        lin_lo, lin_hi, on_scale = float(llo[j]), float(lhi[j]), None
        if kind == "uniform" or (kind == "parameterScaleUniform" and scales[j] == "lin"):
            a, b = (float(v) for v in prior["parameters"])
            lin_lo, lin_hi = max(a, lin_lo), min(b, lin_hi)
        elif kind == "parameterScaleUniform":  # PEtab v1's uniform on the scale (scales="document")
            on_scale = tuple(float(v) for v in prior["parameters"])
        support.append((lin_lo, lin_hi, on_scale))
    h = _PRIOR_STEP * np.maximum(1.0, np.abs(x_libm))
    c = np.array(x_libm, dtype=float)
    c = np.where(c + h > hi, hi - h, c)
    c = np.where(c - h < lo, lo + h, c)

    def zero(j: int, xj: float, vj: float) -> bool:
        lin_lo, lin_hi, on_scale = support[j]
        return vj < lin_lo or vj > lin_hi or (on_scale is not None and (xj < on_scale[0] or xj > on_scale[1]))

    vc = np.asarray(libm_from_scale(c, scales), dtype=float)
    at_c = [zero(k, c[k], vc[k]) for k in range(core.n_x)]
    for j in range(core.n_x):
        others = any(at_c[:j]) or any(at_c[j + 1:])
        for sign in (1.0, -1.0):
            pj = c[j] + sign * h[j]
            vj = float(libm_from_scale([pj], scales[j:j + 1])[0])
            if others or zero(j, pj, vj):
                values = vc.copy()
                values[j] = vj
                raise PriorUndefinedError(
                    f"The prior is not defined at [{', '.join(repr(float(v)) for v in values)}], its Hessian cannot "
                    "be computed.")


# The fields after sbmlsim 0.84.0 (MIT) `fit/posterior.py:ParameterPosterior`, `write` as its `write` (JSON, indent 2, a
# newline), read from its Python source.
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


# Matches `stats_posterior_laplace` of the compiled sbmlsim-core 0.99.0 (MIT; no source read): the rank test measured on
# matrices of known spectrum; reimplemented.
def _unconstrained(precision: np.ndarray, pids: Sequence[str], rank_tolerance: float) -> list[list[str]]:
    """sbmlsim's rank test of a Laplace precision (sbmlsim-core's ``stats_posterior_laplace``, measured on matrices
    of known spectrum): the eigenvalues of the precision itself, not equilibrated; an eigenvalue not above
    ``rank_tolerance`` times the largest one (a negative one too) is a direction the data and the priors do not
    constrain. Per such direction, smallest eigenvalue first, the parameters whose weight in the unit eigenvector
    is above 0.1, largest weight first. Empty when every direction is constrained. Where such directions share an
    eigenvalue (a null space of more than one dimension) their basis is arbitrary, and the names can differ from
    sbmlsim's (its eigenvectors are its own); their number cannot."""
    lam, vec = np.linalg.eigh(np.asarray(precision, dtype=float))
    top = lam[-1]
    out = []
    for i in range(len(lam)):
        if not lam[i] > rank_tolerance * top or not top > 0.0:
            w = np.abs(vec[:, i])
            out.append([pids[j] for j in sorted(np.flatnonzero(w > 0.1), key=lambda j: -w[j])])
    return out


# The signature of sbmlsim 0.84.0 (MIT) `fit/posterior.py:posterior_laplace` (read from its Python source); its order of
# checks measured on invented problems, from the compiled sbmlsim-core 0.99.0 (MIT; no source read); reimplemented on
# the core.
def posterior_laplace(problem: CoreProblem, settings: Any, ps: Any, *, fisher: Any = None, step: float | None = None,
                      rank_tolerance: float | None = SBMLSIM_RANK_TOLERANCE,
                      n_cores: int | None = None) -> LaplacePosterior:
    """sbmlsim's ``posterior_laplace(problem, settings, parameter_set, *, fisher=, step=, rank_tolerance=,
    n_cores=)`` on the core (``pktcore::laplace`` and ``bands::posterior_json``): the Laplace posterior at ``ps``
    (values by pid, model units) of the objective, as sbmlsim's: ``posterior``, the precision ``J'J + H_prior``;
    ``likelihood``, ``J'J`` (the uniform priors of the bounds, no curvature; the problem's priors are left out). The
    curvature is the core's (exact sensitivities and prior Hessian; ``n_cores`` is not used). A ``step`` (sbmlsim's
    central differences) raises ``UnsupportedError``. The mean is the platform's x of the values, as sbmlsim
    reports it (``scales="sbmlsim"``), the core is evaluated at it inside its bounds (:func:`_core_point`), and the
    prior's stencil is taken from libm's, as sbmlsim's (:func:`_point`).

    sbmlsim's checks, in its order (measured): a given ``fisher``'s matrix (:func:`_check_fisher_matrix`,
    :class:`FisherMatrixError`), then the fisher itself (:func:`_check_fisher`, :class:`FisherMismatchError`); without
    a fisher, the simulation (a failed one raises :class:`SimulationFailedError` in sbmlsim's words; with a fisher
    sbmlsim does not simulate, see below); where sbmlsim's difference quotients of the prior's Hessian reach a point
    of density 0, :class:`PriorUndefinedError` with sbmlsim's message (:func:`_laplace_prior_points`); then the size
    of a given matrix (``FisherMatrixError``, sbmlsim's words). All are ``ValueError``. A given fisher's matrix is
    used as sbmlsim uses it, in place of the data's curvature (as given, on whatever scales it was taken), with the
    core's prior Hessian, for which the backend simulates (so a point whose simulation fails raises there, where
    sbmlsim, which does not simulate, answers). The rank is tested as sbmlsim tests it (:func:`_unconstrained`,
    default ``SBMLSIM_RANK_TOLERANCE`` 1e-8): a direction it does not constrain raises :class:`UnconstrainedError`
    (a ``ValueError``) with sbmlsim's message; otherwise the covariance is the inverse of the precision. ``problems``
    are sbmlsim's, in its words (:func:`_laplace_problems`)."""
    del n_cores
    _no_step(step, "posterior_laplace")
    x, x_libm = _point(problem, settings, ps)
    core = problem._objective_problem()
    lap = None
    if fisher is not None:
        given = _check_fisher_matrix(fisher)
        _check_fisher(problem, ps, x, fisher)
    else:
        lap = _simulated(problem, core, ps, x)
    _laplace_prior_points(problem, x_libm)
    n = problem.core.n_x
    if fisher is not None:
        if given.shape != (n, n):
            raise FisherMatrixError(f"A matrix of {n} x {n} needs {n * n} values, not {given.size}.")
        lap = _simulated(problem, core, ps, x)  # the core's prior Hessian
    sim = problem.settings.simulation()
    tol = SBMLSIM_RANK_TOLERANCE if rank_tolerance is None else float(rank_tolerance)
    if not 0.0 <= tol < 1.0:
        raise InputError(f"input: rank_tolerance is in [0, 1), not {rank_tolerance!r}")
    precision = np.asarray(lap["precision"], dtype=float)
    scaled = None if fisher is not None else _scale_row_fisher(problem, core, ps, x)
    if scaled is not None:
        precision = scaled + (precision - np.asarray(lap["fisher"], dtype=float))
    if fisher is not None:  # sbmlsim reuses the matrix given (on whatever scale it was taken): the core's prior part
        precision = given + (precision - np.asarray(lap["fisher"], dtype=float))
    weak = _unconstrained(precision, problem.pids, tol)
    if weak:
        # The message text is copied verbatim from the output of sbmlsim 0.84.0, made by the compiled sbmlsim-core
        # 0.99.0 (MIT; no source read) (measured on invented problems).
        raise UnconstrainedError(
            f"'{problem.opid}': the data and the priors do not constrain {len(weak)} direction(s) of the parameters, "
            f"of {weak}; the posterior is the uniform prior of the bounds there, which the Laplace approximation "
            "cannot describe. Give these parameters priors and fit the objective 'posterior', or see the profile "
            "likelihood.")
    # positive definite: the core keeps every direction (cutoff 0), its covariance is the inverse; with a fisher given,
    # the document is the given precision's (its inverse, symmetrised as the core's), not the core's own curvature,
    # which may be singular where the matrix given is not
    given_cov = None if fisher is None and scaled is None else np.linalg.inv(precision)
    doc = core.posterior_json(_core_point(problem, ps, x), opid=problem.opid, sid=_sid(ps), rank_tolerance=0.0, covariance=given_cov, **sim)
    cov = np.asarray(doc["covariance"], dtype=float)
    sd = np.sqrt(np.diag(cov))
    doc["objective"] = problem.settings.objective
    doc["problems"] = _laplace_problems(problem, x, sd)
    return LaplacePosterior(pids=list(doc["pids"]), mean=x, covariance=cov, standard_deviations=sd,
                            k=len(doc["pids"]), problems=list(doc["problems"]), document=doc)


#: The calls PhosKinTime makes on sbmlsim's problem and module functions, and how the core covers each
#: (``covered``, or ``gap: <why>``); kept in step with docs/INTEGRATION.md.
SBMLSIM_SURFACE: dict[str, str] = {
    "load_sbmlsim(yaml) -> (problem, settings)": "covered: load_core(problem.json) / load_petab(v1 dir)",
    "problem.parameters[*].pid / lower_bound / upper_bound / start_value": "covered (start_value writable)",
    "problem.pids": "covered",
    "problem.bounds": "covered (model units, the document's)",
    "problem.opid": "covered (load_petab: sbmlsim's, PetabExperiment unless the problem has an id, an id sbmlsim's "
                    "validation refuses raises, one failing the pattern jsonschema's ValidationError where "
                    "jsonschema is importable; load_core: the model id; unless given)",
    "problem.initialize(settings)": "covered: every FitSettings field; a value the core does not have (weighted "
                                    "least squares, weights, losses, error models, ...) or a field it does not "
                                    "know raises naming it; scales='sbmlsim' under posterior refuses the normal "
                                    "and log-normal priors sbmlsim-core refuses to build, in its words",
    "problem.to_scale / from_scale": "covered (scales='sbmlsim': sbmlsim's rule for a PEtab v2 problem, its priors "
                                     "as PEtab v2's)",
    "problem.residuals(x)": "covered (sbmlsim's sign, prediction minus data; a failed experiment's rows 1e3 and "
                            "_last_evaluation_failed, as sbmlsim; x outside the bounds fails with an estimated "
                            "parameter's prior, as sbmlsim; the row order is the problem's, without sbmlsim's "
                            "constant rows of the noise (with a noise which varies with x, sbmlsim's scale rows "
                            "after the measurement rows); a uniform prior short of a bound by rounding has sbmlsim's "
                            "row after the core's)",
    "problem.optimizer_jacobian(x)": "covered (forward sensitivities, the sign of residuals; a failed experiment's "
                                     "rows 0, as sbmlsim; a uniform row's, sbmlsim's difference quotient)",
    "problem.cost_least_square(x)": "covered (the negative log-likelihood / -posterior, inf on failure; sbmlsim's "
                                    "(the priors as PEtab's densities, truncated at the bounds); sbmlsim's ~5e5 where "
                                    "its uniform density is 0 at a bound)",
    "problem._last_evaluation_failed": "covered (set by residuals and cost_least_square)",
    "problem.prior_correlation": "covered read-only (from the document; assigning raises)",
    "problem.start_values(size, algorithm, sampling, seed)": "covered: sbmlsim's signature and designs, drawn "
                                                             "from the core's own streams (not sbmlsim's points); "
                                                             "None per run for DIFFERENTIAL_EVOLUTION; an algorithm "
                                                             "not an enum member (a string) raises",
    "sbmlsim.fit.runner.run_optimization": "replaced by CoreProblem.fit (ptrf multistart); run files in sbmlsim's "
                                           "format and resume by run index: phoskintime_core.runs (store_run, "
                                           "missing_runs); with a uniform prior of density 0 at a bound, only ptrf and "
                                           "trf",
    "sbmlsim.fit.fisher.fisher_information": "covered: fisher_information (matrix on x's scales, at the platform's "
                                             "x of the values, which sbmlsim reports; a failed simulation in "
                                             "sbmlsim's words; a step, sbmlsim's central differences, raises)",
    "sbmlsim.fit.posterior.posterior_laplace": "covered: posterior_laplace, objectives posterior and likelihood "
                                               "(mean, covariance, sd, sbmlsim's problems, write; sbmlsim's rank "
                                               "test and default 1e-8; a fisher and its matrix checked and the "
                                               "matrix used as sbmlsim, sbmlsim's classes for a 1-D, 3-D or list "
                                               "matrix; its refusal where the prior's Hessian reaches density 0, "
                                               "every prior truncated at the bounds, from libm's x and libm's box of "
                                               "the bounds, but for a normal density's underflow; the mean the "
                                               "platform's x; sbmlsim's order and words; a step raises)",
    "sbmlsim.fit.identifiability.profile_likelihood": "gap: not wrapped; the walk's refits are CoreProblem.fit_start"
                                                      " (held parameters); pktcore::profile has no binding yet",
    "algorithm differential_evolution": "covered: CoreProblem.fit(algorithm=, size=, seed=, indices=) is the core's "
                                        "optimizer de with sbmlsim's settings; other points than sbmlsim's (its own "
                                        "streams); a fixed mutation scale raises",
    "losses other than linear": "gap: CoreProblem.fit takes loss= and loss_scale= (the core's extension); the "
                                "settings' loss_function is refused (sbmlsim applies it to its least squares only)",
    "timeout (run_optimization)": "covered: CoreProblem.fit(max_seconds=), per start; a start out of time has the "
                                  "status max_time (sbmlsim's MaxTime)",
    "settings.residual": "covered under likelihood and posterior: normalized gives the absolute residuals (and refuses "
                         "data of the mean 0), the residuals to the baseline raise, as sbmlsim; weighted least squares, "
                         "where they differ, is not in the core",
}
