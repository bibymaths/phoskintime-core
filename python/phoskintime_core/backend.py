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

x ("the optimizer's space") is on the parameters' PEtab scales (``lin``, ``log`` = ln, ``log10``); PhosKinTime's fit
export (``log_parameters=True``) makes every estimated parameter ℓ = ln θ on the ``lin`` scale, so there x is ℓ.
Values (``start_value``, ``bounds``, ``start_values``, a ParameterSet) are in the model's units. sbmlsim's own
convention for its optimizer space is not checked here (sbmlsim is not read by this package): that it equals the
PEtab scale is an assumption to verify when PhosKinTime switches.

Objectives: ``posterior`` (default) uses every residual row of the problem (measurements, then the normal priors);
``likelihood`` only the measurement rows (the prior rows dropped). Only sbmlsim's ``linear`` loss and ``absolute``
residual exist in the core; others raise ``UnsupportedError`` in :meth:`CoreProblem.initialize`.

A failed simulation makes ``residuals`` and ``optimizer_jacobian`` return NaN (SciPy's TRF then shrinks its trust
region) and sets ``_last_evaluation_failed``; every other error raises. The object is not shared between processes:
create one per process (it pickles, as its problem document).
"""
from __future__ import annotations

import json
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
    "Settings", "Parameter", "CoreProblem", "FisherResult", "LaplacePosterior", "SBMLSIM_SURFACE",
    "load", "load_core", "load_petab", "fisher_information", "posterior_laplace",
]

_DEFAULTS = _core.default_options()


def _choice(v: Any) -> str:
    """The lower-case name of an option given as a string or an enum member (sbmlsim's option enums)."""
    return str(getattr(v, "name", v)).lower()


@dataclass
class Settings:
    """The fields of sbmlsim's ``FitSettings`` that PhosKinTime sets (``dataclasses.replace`` works on it), plus the
    core's integration method and step limit. Defaults: the core's fit defaults (``_core.default_options()``),
    objective ``posterior``."""

    relative_tolerance: float = _DEFAULTS["rtol"]
    absolute_tolerance: float = _DEFAULTS["atol"]
    objective: Any = "posterior"
    loss_function: Any = "linear"
    residual: Any = "absolute"
    method: str = _DEFAULTS["method"]
    max_steps: int = _DEFAULTS["max_steps"]

    @classmethod
    def of(cls, settings: Any) -> "Settings":
        """Settings from this class or any object with sbmlsim's field names (missing ones take the defaults);
        checked: objective ``likelihood`` | ``posterior``, loss ``linear``, residual ``absolute``."""
        if settings is None:
            s = cls()
        elif isinstance(settings, cls):
            s = cls(**{k: getattr(settings, k) for k in cls.__dataclass_fields__})
        else:
            base = cls()
            s = cls(**{k: getattr(settings, k, getattr(base, k)) for k in cls.__dataclass_fields__})
        s.objective = _choice(s.objective)
        s.loss_function = _choice(s.loss_function)
        s.residual = _choice(s.residual)
        if s.objective not in ("likelihood", "posterior"):
            raise UnsupportedError(f"unsupported: objective ({s.objective}; the core has likelihood and posterior)")
        if s.loss_function != "linear":
            raise UnsupportedError(f"unsupported: loss function ({s.loss_function}; the core has linear)")
        if s.residual != "absolute":
            raise UnsupportedError(f"unsupported: residual ({s.residual}; the core has absolute)")
        s.relative_tolerance = float(s.relative_tolerance)
        s.absolute_tolerance = float(s.absolute_tolerance)
        return s

    def simulation(self) -> dict:
        """The simulation keyword arguments of the compiled module's calls."""
        return {"rtol": self.relative_tolerance, "atol": self.absolute_tolerance, "method": self.method,
                "max_steps": int(self.max_steps)}


@dataclass
class Parameter:
    """An estimated parameter as sbmlsim's problem lists it: ``pid``, bounds and start in the model's units, and its
    scale. Only ``start_value`` can change (the bounds are the problem document's)."""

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


class CoreProblem:
    """sbmlsim's problem surface over a core :class:`Problem` (see the module docstring). ``core`` is the compiled
    problem, for the core's own calls (``evaluate``, ``simulate``, ``fit``, ``laplace``)."""

    def __init__(self, problem: Problem, settings: Any = None, *, opid: str = "core",
                 prior_correlation: Sequence | None = None):
        self.core = problem
        self.opid = str(opid)
        lo, hi = problem.bounds_linear
        nominal = problem.nominal_linear
        self.parameters = [Parameter(pid, float(a), float(b), float(c), s) for pid, a, b, c, s in
                           zip(problem.parameter_ids, lo, hi, nominal, problem.parameter_scales)]
        self._prior_correlation = [tuple(p) for p in (prior_correlation or [])]
        self._last_evaluation_failed = False
        self.initialize(settings)

    def __repr__(self) -> str:
        return f"CoreProblem(opid={self.opid!r}, {self.core!r}, objective={self.settings.objective!r})"

    # --- sbmlsim's surface -------------------------------------------------------------------------------------
    def initialize(self, settings: Any = None) -> None:
        """Take the tolerances and the objective of ``settings`` (sbmlsim's ``FitSettings`` or :class:`Settings`)."""
        self.settings = Settings.of(settings)
        self._rows = self.core.n_measurements if self.settings.objective == "likelihood" else self.core.n_residuals

    @property
    def pids(self) -> list[str]:
        """Ids of the estimated parameters, in the order of x."""
        return [p.pid for p in self.parameters]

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
        """The residual rows of the objective at x; NaN when the simulation fails (``_last_evaluation_failed``)."""
        try:
            r = self.core.residuals(x, **self.settings.simulation())
        except SolveFailedError:
            self._last_evaluation_failed = True
            return np.full(self._rows, np.nan)
        self._last_evaluation_failed = False
        return r[: self._rows]

    def optimizer_jacobian(self, x: Any) -> np.ndarray:
        """d residuals / dx at x, ``(rows, n_x)``, from forward sensitivities; NaN when the simulation fails."""
        try:
            j = self.core.jacobian(x, **self.settings.simulation())
        except SolveFailedError:
            self._last_evaluation_failed = True
            return np.full((self._rows, self.core.n_x), np.nan)
        self._last_evaluation_failed = False
        return j[: self._rows]

    def cost_least_square(self, x: Any) -> float:
        """½ Σ r² of the objective's rows at x (the core's sums: ``cost`` or, for the likelihood, ``data_cost``)."""
        e = self.core.evaluate(x, **self.settings.simulation())
        return float(e["data_cost"] if self.settings.objective == "likelihood" else e["cost"])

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
        x0 = np.asarray(self.to_scale(np.asarray(start, dtype=float)), dtype=float)
        if clip:
            lo, hi = self.core.bounds
            x0 = np.clip(x0, lo, hi)
        return x0

    def _fit_kwargs(self, kwargs: dict) -> dict:
        if self.settings.objective == "likelihood" and self.core.n_residuals > self.core.n_measurements:
            raise UnsupportedError("unsupported: a likelihood fit of a problem with priors (the core fits every "
                                   "residual row: export the problem without priors, or use the posterior)")
        return {**self.settings.simulation(), **kwargs}

    def _with_values(self, row: dict) -> dict:
        row["values"] = dict(zip(self.pids, (float(v) for v in self.from_scale(row["x"]))))
        return row

    def fit(self, starts: Any = None, *, clip: bool = True, threads: int = 1, **options) -> dict:
        """The core's multistart least squares (in place of sbmlsim's ``run_optimization``) from ``starts`` (rows in
        the model's units; default one start at the parameters' ``start_value``), each moved into the bounds
        (``clip``, as PhosKinTime's SciPy engine does) on x. ``options``: the compiled module's ``fit`` keywords
        (``optimizer`` default ``ptrf``, ``ptrf_structure``, ``ftol``, ``xtol``, ``gtol``, ``max_nfev``,
        ``max_iter``; tolerances of the simulation from the settings). Returns its dict; each start also has
        ``values`` (the fitted point by pid, in the model's units)."""
        rows = self.start_values(1) if starts is None else np.atleast_2d(np.asarray(starts, dtype=float))
        x0 = np.array([self._x0(s, clip) for s in rows], dtype=float).reshape(len(rows), self.core.n_x)
        out = self.core.fit(x0, threads=int(threads), **self._fit_kwargs(options))
        for row in out["starts"]:
            self._with_values(row)
        return out

    def fit_start(self, start: Any, *, held: Sequence[int] = (), clip: bool = True, **options) -> dict:
        """One fit from ``start`` (model units) with the parameters ``held`` (indices into x) kept: a profile
        refit. Returns the per-start dict of :meth:`fit`."""
        out = self.core.fit_start(self._x0(start, clip), held=list(held), **self._fit_kwargs(options))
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


def load_core(source: Any, settings: Any = None, *, opid: str | None = None) -> tuple[CoreProblem, Settings]:
    """``(CoreProblem, Settings)`` of a ``phoskintime-core-problem/1`` document (path, JSON text or dict), as
    ``load_sbmlsim`` returns ``(problem, settings)``. ``opid`` defaults to the model id."""
    text = _source_text(source)
    doc = json.loads(text)
    problem = CoreProblem(Problem.from_json(text), settings,
                          opid=opid or str(doc.get("model", {}).get("id", "core")),
                          prior_correlation=doc.get("prior_correlation") or [])
    return problem, problem.settings


def load_petab(petab_v1_dir: str | os.PathLike, settings: Any = None, *,
               opid: str | None = None) -> tuple[CoreProblem, Settings]:
    """``load_core`` of PhosKinTime's PEtab v1 export (``problem.yaml`` and its tables, ``prior_correlation.json``
    when present), through ``petab_import.from_petab`` (python-libsbml)."""
    from .petab_import import from_petab  # noqa: PLC0415 (libsbml only when called)

    return load_core(from_petab(petab_v1_dir), settings, opid=opid)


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
    "problem.initialize(settings)": "covered: objective, tolerances; loss linear and residual absolute only",
    "problem.to_scale / from_scale": "covered (PEtab scales; sbmlsim's optimizer space to verify)",
    "problem.residuals(x)": "covered (NaN on a failed simulation, _last_evaluation_failed)",
    "problem.optimizer_jacobian(x)": "covered (forward sensitivities, not differences)",
    "problem.cost_least_square(x)": "covered",
    "problem._last_evaluation_failed": "covered",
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
