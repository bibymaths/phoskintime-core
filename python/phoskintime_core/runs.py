"""The run files of a multistart fit, one JSON file per run, in sbmlsim's format, and resume by run index.

sbmlsim stores every finished repeat of a fit as ``<runs_dir>/<opid>_run_<k>.json`` (``runner._store_run`` ->
``OptimizationResult.write_run``), and PhosKinTime reads the folder back with
``OptimizationResult.from_directory``. :func:`write_run` writes that file, byte for byte for the same values, and
:func:`store_run` writes a run of :meth:`~phoskintime_core.backend.CoreProblem.fit`, with the parameters and the
settings of the problem as sbmlsim records them (:func:`problem_records`), so that sbmlsim reads and combines the
folder, also one holding its own runs of the same problem. Neither sbmlsim nor anything else is imported.

Resume: :func:`run_indices` is the indices of the files and :func:`missing_runs` the ones of a fit of ``size`` runs
which have none. The index is the file's; the ``run`` column of sbmlsim's ``from_directory(...).df_fits`` is the
position of a run in the folder, which is the index only while no earlier run is missing.
"""
from __future__ import annotations

# The record of a run (its keys and their order, the atomic write) is sbmlsim 0.84.0's (MIT) `fit/result.py`
# (`OptimizationResult.write_run`, `to_dict`, `_run_index`), `serialization.py:to_json` and `atomic.py`, the fields
# of a parameter `fit/objects.py:FitParameter.to_dict` and those of the settings `fit/options.py:FitSettings.to_dict`,
# read from their Python source; reimplemented.

import json
import math
import os
import re
import secrets
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

__all__ = ["parameter_record", "settings_record", "fit_record", "write_run", "read_runs", "run_indices",
           "missing_runs", "problem_records", "store_run"]

_SCALE_NAMES = {"linear": "LINEAR", "lin": "LINEAR", "log": "LOG", "log10": "LOG10"}
#: the core's prior types (of sbmlsim's scales) to PEtab v2's distributions, sbmlsim's names
_DISTRIBUTIONS = {"normal": "normal", "logNormal": "log-normal", "uniform": "uniform", "laplace": "laplace",
                  "logLaplace": "log-laplace"}
#: ptrf's status code to the name sbmlsim-core gives the test which stopped a run
_PTRF_STATUS = {1: "GradientTolerance", 2: "RelativeCostTolerance", 3: "RelativeParamTolerance",
                4: "RelativeCostAndParamTolerance"}


def parameter_record(pid: str, start_value: float | None, lower_bound: float, upper_bound: float, *,
                     unit: str | None = "dimensionless", target: str | None = None, scale: str | None = None,
                     prior: Mapping | None = None, description: str | None = None) -> dict:
    """An estimated parameter of a run file (sbmlsim's ``FitParameter.to_dict``); ``prior`` is
    ``{"distribution": ..., "parameters": [...]}`` or None."""
    return {"pid": pid, "start_value": start_value, "lower_bound": lower_bound, "upper_bound": upper_bound,
            "unit": unit, "target": target, "scale": scale, "prior": None if prior is None else dict(prior),
            "description": description}


def settings_record(settings: Any) -> dict:
    """The settings of a run file (sbmlsim's ``FitSettings.to_dict``) of a
    :class:`~phoskintime_core.backend.Settings`."""
    atol = float(settings.absolute_tolerance)
    return {
        "residual": settings.residual.upper(),
        "parameter_scale": _SCALE_NAMES[settings.parameter_scale],
        "loss_function": settings.loss_function.upper(),
        "weighting_curves": [w.upper() for w in settings.weighting_curves],
        "weighting_points": settings.weighting_points.upper(),
        "relative_tolerance": float(settings.relative_tolerance),
        "absolute_tolerance": {"amount": atol, "concentration": atol, "other": atol, "ids": {}, "relative": None,
                               "scales": {}},
        "initial_time_step": float(settings.initial_time_step),
        "data_at_change": settings.data_at_change,
        "objective": settings.objective,
        "count_weighting": settings.count_weighting,
        "error_model": None,
    }


def fit_record(x: Any, x0: Any, cost: float, success: bool, status: Any, message: str, duration: float, nfev: int,
               *, algorithm: str = "LEAST_SQUARE", optimizer_kwargs: Mapping | None = None,
               polish_status: str | None = None) -> dict:
    """The fit of one run as sbmlsim's engine records it; ``x`` and ``x0`` in the model's units."""
    out = {"x": None if x is None else [float(v) for v in x], "x0": None if x0 is None else [float(v) for v in x0],
           "cost": float(cost), "success": bool(success), "status": status, "message": message,
           "duration": float(duration), "nfev": int(nfev), "algorithm": algorithm}
    if optimizer_kwargs is not None:
        out["optimizer_kwargs"] = dict(optimizer_kwargs)
    if polish_status is not None:
        out["polish_status"] = polish_status
    return out


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"a run file cannot hold a {type(value).__name__}")


def write_run(directory: str | os.PathLike, sid: str, *, opid: str | None, parameters: Iterable[Mapping],
              fit: Mapping, settings: Mapping | None, units: Mapping[str, str | None] | None = None,
              provenance: Mapping | None = None, prior_correlation: Mapping | None = None,
              optimizer_of: str | None = "engine", error_groups: Iterable[Mapping] = (),
              trajectory: Sequence[float] = ()) -> Path:
    """Write ``<directory>/<sid>.json`` as sbmlsim's ``OptimizationResult.write_run``: a temporary file which
    replaces the run's file, so that a reader never sees a partial run. ``parameters``, ``fit`` and ``settings`` as
    :func:`parameter_record`, :func:`fit_record` and :func:`settings_record` give them (their key order is the
    file's). ``units`` default to the parameters' own. Returns the path."""
    parameters = [dict(p) for p in parameters]
    record = {
        "sid": sid,
        "opid": opid,
        "parameters": parameters,
        "fits": [dict(fit)],
        "trajectories": [[float(c) for c in trajectory]],
        "units": {p["pid"]: (units or {}).get(p["pid"], p["unit"]) for p in parameters},
        "settings": None if settings is None else dict(settings),
        "provenance": None if provenance is None else dict(provenance),
    }
    if prior_correlation is not None:
        record["prior_correlation"] = dict(prior_correlation)
    record["optimizer_of"] = optimizer_of
    record["error_groups"] = [dict(g) for g in error_groups]
    cost = fit.get("cost")
    if cost is None or not math.isfinite(float(cost)):
        record["failed_runs"] = [{"run": 0, "message": str(fit.get("message") or "the run failed")}]
    text = json.dumps(record, indent=2, default=_encode)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{sid}.json"
    temporary = directory / f".{path.name}.{secrets.token_hex(8)}.tmp"
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _index(path: Path) -> int | None:
    _, sep, index = path.stem.rpartition("_run_")
    if not sep or not (index.isascii() and index.isdigit()):
        return None
    return int(index)


def _run_files(directory: str | os.PathLike) -> dict[int, Path]:
    files: dict[int, Path] = {}
    for path in sorted(Path(directory).glob("*_run_*.json")):
        k = _index(path)
        if k is None:
            continue
        if k in files:
            raise ValueError(f"two files of run {k} in '{directory}': {files[k].name}, {path.name}")
        files[k] = path
    return dict(sorted(files.items()))


def run_indices(directory: str | os.PathLike) -> list[int]:
    """The indices of the runs stored in ``directory`` (none if it does not exist)."""
    return list(_run_files(directory))


def missing_runs(directory: str | os.PathLike, size: int) -> list[int]:
    """The runs of a fit of ``size`` runs which ``directory`` does not hold: what a resumed fit runs."""
    done = set(run_indices(directory))
    return [k for k in range(int(size)) if k not in done]


def read_runs(directory: str | os.PathLike) -> dict[int, dict]:
    """The records of the runs of ``directory`` by their index, in its order; ``record["fits"][0]`` is the run."""
    return {k: json.loads(path.read_text(encoding="utf-8")) for k, path in _run_files(directory).items()}


def problem_records(problem: Any) -> tuple[list[dict], dict]:
    """(parameters, settings) of the run files of a :class:`~phoskintime_core.backend.CoreProblem` with its current
    settings: sbmlsim's for the PEtab problem (``scales="sbmlsim"``: the priors as PEtab v2 names them, ``scale``
    only where a lower bound that is not positive makes it linear). A problem with a ``prior_correlation`` raises
    (sbmlsim's record of it is not written here)."""
    from .backend import UnsupportedError, sbmlsim_scales

    if problem.prior_correlation:
        raise UnsupportedError("unsupported: a run file of a problem with a prior_correlation")
    s = problem.settings
    sbmlsim = problem._scales == "sbmlsim"
    document = sbmlsim_scales(problem._document, s.parameter_scale) if sbmlsim else problem._document
    by_id = {q["id"]: q for q in document["parameters"]}
    records = []
    for p, scale in zip(problem.parameters, problem.scales):
        prior = by_id[p.pid].get("prior")
        if prior:
            if prior["type"] not in _DISTRIBUTIONS:
                raise UnsupportedError(f"unsupported: a run file of the prior '{prior['type']}' of '{p.pid}' (sbmlsim "
                                       f"has PEtab v2's distributions; load with scales='sbmlsim')")
            prior = {"distribution": _DISTRIBUTIONS[prior["type"]],
                     "parameters": [float(v) for v in prior["parameters"]]}
        if sbmlsim:
            name = None if p.lower_bound > 0.0 else "LINEAR"
        else:
            name = _SCALE_NAMES[scale]
        records.append(parameter_record(p.pid, p.start_value, p.lower_bound, p.upper_bound, scale=name,
                                        prior=prior or None))
    return records, settings_record(s)


def _status(row: Mapping) -> tuple[str, str]:
    """(status, message) of a run as sbmlsim-core names them, of a start of the core's fit."""
    status, termination = row["status"], row.get("termination") or ""
    if status in ("converged", "xtol"):
        code = termination.removeprefix("ptrf status ").partition(":")[0]
        name = _PTRF_STATUS.get(int(code)) if code.lstrip("-").isdigit() else None
        name = name or "SolverConverged"
    elif status == "max_time":
        name = "MaxTime"
    elif status == "limit":
        # PhosKinTime reads "MaxEvaluations" as a budget used up
        name = "MaxIter" if termination.startswith("ptrf status -3:") or "Iterations" in termination \
            else "MaxEvaluations"
    else:
        return "Failed", f"Failed: {termination}"
    return name, name


def _de_kwargs(options: Mapping) -> dict:
    """The arguments sbmlsim records of a differential evolution: its defaults, then the arguments given and the three
    it fills in (``optimizer_metadata``); ``jacobian`` is the polish's, the core's forward sensitivities."""
    given = options.get("optimizer_kwargs")
    if given is None:  # a fit of the compiled module's optimizer="de": the settings which are not sbmlsim's defaults
        given = {name: options[key] for name, key, default in (
            ("maxiter", "de_max_generations", 1000), ("tol", "de_tol", 0.01), ("atol", "de_atol", 0.0),
            ("recombination", "de_cr", 0.7), ("popsize", "de_popsize", 5)) if options[key] != default}
        dither = [float(v) for v in options["de_dither"]]
        if dither != [0.5, 1.0]:
            given["mutation"] = dither
        if not options["de_polish"]:
            given["polish"] = False
    arguments = dict(given)
    for key, value in (("updating", "deferred"), ("popsize", 5), ("polish", "least_squares")):
        arguments.setdefault(key, value)
    defaults = {"strategy": "best1bin", "maxiter": 1000, "tol": 0.01, "atol": 0.0, "mutation": [0.5, 1.0],
                "recombination": 0.7, "init": "latinhypercube"}
    return {**defaults, **arguments, "jacobian": "sensitivities"}


def _de_status(row: Mapping) -> tuple[str, str | None]:
    """(status, polish status) of a run of the differential evolution as sbmlsim-core names them."""
    status, termination = row["status"], row.get("termination") or ""
    polish = None
    match = re.search(r"; polish: (\w+) \((ptrf status .*)\)", termination)
    if match:
        polish = _status({"status": match[1], "termination": match[2]})[0]
    names = {"converged": "PopulationConverged", "limit": "MaxIter", "max_time": "MaxTime"}
    return names.get(status, "Failed"), polish


def store_run(problem: Any, row: Mapping, directory: str | os.PathLike, k: int, *, options: Mapping | None = None,
              opid: str | None = None) -> Path:
    """Write run ``k`` of a fit of ``problem``: ``row`` is a start of :meth:`CoreProblem.fit` (``out["starts"][i]``)
    or the dict of ``fit_start``, ``options`` the fit's (``out["options"]``), recorded as the optimizer's arguments.
    The cost is sbmlsim's (``problem.cost_least_square``); a run whose cost is not finite did not succeed. Returns
    the path."""
    parameters, settings = problem_records(problem)
    x = np.asarray(row["x"], dtype=float)
    cost = float(problem.cost_least_square(x)) if np.isfinite(x).all() else math.inf
    cost = cost if math.isfinite(cost) else math.inf
    de = (options or {}).get("optimizer") == "de" or (row.get("termination") or "").startswith("de: ")
    polish = None
    if de:
        status, polish = _de_status(row)
        message = f"Failed: {row.get('termination')}" if status == "Failed" else status
    else:
        status, message = _status(row)
    if status == "Failed":
        cost = math.inf
    success = bool(row["converged"]) and math.isfinite(cost)
    kwargs = None
    if options is not None and de:
        kwargs = _de_kwargs(options)
    elif options is not None:
        kwargs = {"method": "trf", "jac": "2-point", "loss": options["loss"], "x_scale": 1.0,
                  "max_nfev": int(options["max_nfev"]) or 100 * len(parameters), "ftol": options["ftol"],
                  "xtol": options["xtol"], "gtol": options["gtol"], "jacobian": "sensitivities"}
    # a differential evolution starts from no point
    x0 = None if de else problem.from_scale(np.asarray(row["x0"], dtype=float))
    fit = fit_record(problem.from_scale(x), x0, cost, success, status, message, row["seconds"], row["residual_evals"],
                     algorithm="DIFFERENTIAL_EVOLUTION" if de else "LEAST_SQUARE", optimizer_kwargs=kwargs,
                     polish_status=polish)
    opid = problem.opid if opid is None else opid
    return write_run(directory, f"{opid}_run_{int(k)}", opid=opid, parameters=parameters, fit=fit, settings=settings)
