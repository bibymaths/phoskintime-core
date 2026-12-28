"""Global sensitivity (docs/PHOSKINTIME_REPLACEMENT.md B8): designs, indices and the scalar responses.

A design is ``(points, d)`` on the unit cube; map it onto the parameters' ranges (``to_box``), simulate it with
``Model.scan`` (the lanes and threads of the core; with ``step_control="per_lane"`` bit for bit for any of them), reduce the outputs (``scalar_metric``,
``fold_change``; or analyse every output element at once) and take the indices::

    x = gsa.morris_sample(d, 10, levels=4, seed=0)
    r = model.scan(gsa.to_box(x, lower, upper, log=True), names, times, step_control="per_lane")
    eff = gsa.morris_effects(x, r["values"], levels=4)          # arrays (d, len(times), n_selections)

The designs and estimators are SALib's definitions (what PhosKinTime and sbmlsim use), from the core's own random
streams: a seed does not give SALib's or sbmlsim's points or bootstrap. The estimators take any design and, for
parity, explicit resample indices. A failed sample is NaN in the scan's values and gives NaN indices where it is used
(Morris effects, Sobol, FAST); ``r["failed"]`` says why.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from . import _core

__all__ = ["fast", "fast_indices", "fold_change", "lhs", "local_design", "local_indices", "morris_effects",
           "morris_sample", "morris_select", "morris_table", "population", "random", "saltelli", "scalar_metric",
           "sobol_indices", "to_box"]

#: PhosKinTime's scalar Morris targets (``_compute_scalar_metric``)
METRICS = ("total_signal", "absolute_total_signal", "mean", "absolute_mean", "variance", "l2_norm", "max_abs")


def morris_sample(d: int, n: int, *, levels: int = 4, seed: int = 0, local_optimization: bool = False,
                  candidates: int | None = None, groups: Sequence[int] | None = None) -> np.ndarray:
    """``n`` Morris trajectories, ``(n (g + 1), d)`` (``g`` the number of groups, else ``d``).

    ``candidates`` (with ``local_optimization``) draws that many trajectories and keeps the ``n`` which SALib's
    local optimisation keeps (``morris_select``). ``local_optimization`` without ``candidates`` changes nothing, as
    ``SALib.sample.morris.sample`` without ``optimal_trajectories`` (PhosKinTime's call)."""
    if candidates is not None and not local_optimization:
        raise ValueError("candidates are selected by local_optimization=True")
    g = None if groups is None else [int(v) for v in groups]
    if candidates is None:
        return _core.gsa_morris_sample(d, n, levels, seed, g)
    cube = _core.gsa_morris_sample(d, candidates, levels, seed, g)
    points = d + 1 if g is None else max(g) + 2
    keep = _core.gsa_morris_select(cube, points, n)
    return cube.reshape(candidates, points, d)[keep].reshape(n * points, d)


def morris_select(cube, k: int, *, groups: Sequence[int] | None = None) -> list[int]:
    """The ``k`` trajectories of ``cube`` SALib's local optimisation keeps (ascending indices)."""
    cube = np.asarray(cube, dtype=np.float64)
    points = cube.shape[1] + 1 if groups is None else max(groups) + 2
    return _core.gsa_morris_select(cube, points, k)


def saltelli(d: int, n: int, *, seed: int | None = None, second_order: bool = False, skip: int = 0,
             groups: Sequence[int] | None = None) -> np.ndarray:
    """The Saltelli design of ``SALib.sample.sobol``: ``(n (g + 2), d)``, ``(n (2 g + 2), d)`` with the second order.
    ``seed=None`` is the unscrambled sequence (SALib's ``scramble=False``, bit for bit)."""
    return _core.gsa_saltelli(d, n, seed, second_order, skip, None if groups is None else [int(v) for v in groups])


def fast(d: int, n: int, *, seed: int = 0, m: int = 4, phases=None) -> np.ndarray:
    """The extended FAST design of ``SALib.sample.fast_sampler``: ``(d n, d)``, ``n > 4 m²``."""
    return _core.gsa_fast_sample(d, n, m, seed, phases)


def lhs(d: int, n: int, *, seed: int = 0) -> np.ndarray:
    """A Latin hypercube of ``n`` points, ``(n, d)``."""
    return _core.gsa_lhs(d, n, seed)


def random(d: int, n: int, *, seed: int = 0) -> np.ndarray:
    """``n`` uniform points, ``(n, d)``."""
    return _core.gsa_random(d, n, seed)


def population(function: Callable, d: int, n: int, *, seed: int = 0, method: str = "random") -> np.ndarray:
    """A population: ``function(covariates)`` (a row of ``d`` unit-cube values) -> parameter values, on ``n`` draws
    of ``random`` or ``lhs``; ``(n, n_parameters)``."""
    if method not in ("random", "lhs"):
        raise ValueError(f"method must be random or lhs, not {method!r}")
    draws = (lhs if method == "lhs" else random)(d, n, seed=seed)
    return np.array([np.asarray(function(row), dtype=np.float64) for row in draws])


def to_box(cube, lower, upper, *, log: bool = False) -> np.ndarray:
    """Unit-cube points on ``[lower, upper]``, uniform or (``log``) log-uniform."""
    cube = np.asarray(cube, dtype=np.float64)
    lo, hi = np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)
    if lo.shape != (cube.shape[1],) or hi.shape != lo.shape:
        raise ValueError(f"bounds of {cube.shape[1]} parameters expected")
    if not (np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()):
        raise ValueError("bounds must be finite, lower <= upper")
    if not log:
        return lo + cube * (hi - lo)
    if not (lo > 0).all():
        raise ValueError("a log-uniform range needs positive bounds")
    return np.exp(np.log(lo) + cube * (np.log(hi) - np.log(lo)))


def _outputs(y) -> tuple[np.ndarray, tuple]:
    """``(points, elements)`` and the shape of the elements."""
    y = np.asarray(y, dtype=np.float64)
    rest = y.shape[1:]
    return y.reshape(y.shape[0], int(np.prod(rest, dtype=int))), rest


def _resamples(resamples, seed: int) -> tuple[int, int, list | None]:
    """``(count, seed, given)``: a count, or an array of resample indices."""
    if np.ndim(resamples) == 0:
        return int(resamples), seed, None
    a = np.asarray(resamples)
    if not np.issubdtype(a.dtype, np.integer) or (a.size and a.min() < 0):
        raise ValueError("resample indices must be non-negative integers")
    # (count, n) for Sobol, (d, count, trajectories) for Morris
    return a.shape[1 if a.ndim == 3 else 0], seed, [int(v) for v in a.ravel()]


def _shaped(found: dict, d: int, rest: tuple) -> dict:
    return {k: v.reshape(((d, d) if k.startswith("S2") else (d,)) + rest) for k, v in found.items()}


def sobol_indices(y, d: int, *, second_order: bool = False, resamples=100, conf_level: float = 0.95,
                  seed: int = 0) -> dict:
    """``S1``, ``S1_conf``, ``ST``, ``ST_conf`` ``(d, ...)`` and with the second order ``S2``, ``S2_conf``
    ``(d, d, ...)`` of the outputs ``y`` ``(points, ...)`` of a ``saltelli`` design (``d``: parameters or groups), as
    ``SALib.analyze.sobol``. ``resamples``: a count (drawn from ``seed``) or ``(count, n)`` base-point indices."""
    flat, rest = _outputs(y)
    count, seed, given = _resamples(resamples, seed)
    return _shaped(_core.gsa_sobol_indices(flat, d, second_order, conf_level, count, seed, given), d, rest)


def morris_effects(x, y, *, levels: int = 4, resamples=100, conf_level: float = 0.95, seed: int = 0,
                   groups: Sequence[int] | None = None) -> dict:
    """``mu``, ``mu_star``, ``sigma``, ``mu_star_conf`` ``(d or g, ...)`` of the outputs ``y`` of the unit-cube
    trajectories ``x``, as ``SALib.analyze.morris``. ``resamples``: a count or ``(d, count, trajectories)``."""
    x = np.asarray(x, dtype=np.float64)
    flat, rest = _outputs(y)
    count, seed, given = _resamples(resamples, seed)
    g = None if groups is None else [int(v) for v in groups]
    d = x.shape[1] if g is None else max(g) + 1
    return _shaped(_core.gsa_morris_effects(x, flat, levels, conf_level, count, seed, given, g), d, rest)


def fast_indices(y, d: int, *, m: int = 4, resamples=100, conf_level: float = 0.95, seed: int = 0) -> dict:
    """``S1``, ``ST`` and their intervals ``(d, ...)`` of the outputs of a ``fast`` design, as
    ``SALib.analyze.fast``. ``resamples``: a count or ``(d, count)`` window starts. A constant block is NaN."""
    flat, rest = _outputs(y)
    if np.ndim(resamples) == 2:
        a = np.asarray(resamples)
        count, given = a.shape[1], [int(v) for v in a.ravel()]
    else:
        count, given = int(resamples), None
    return _shaped(_core.gsa_fast_indices(flat, d, m, conf_level, count, seed, given), d, rest)


def morris_table(effects: dict, names: Sequence[str]) -> dict:
    """PhosKinTime's table of one scalar response: columns ``Parameter``, ``mu``, ``mu_star``, ``sigma``,
    ``mu_star_conf``, sorted by ``mu_star`` descending (NaN last)."""
    if np.ndim(effects["mu_star"]) != 1 or len(names) != len(effects["mu_star"]):
        raise ValueError("a table needs one row per name and a scalar response")
    order = np.argsort(-effects["mu_star"], kind="stable")
    return {"Parameter": [names[i] for i in order],
            **{k: effects[k][order] for k in ("mu", "mu_star", "sigma", "mu_star_conf")}}


def local_design(reference, delta: float = 0.1, *, lower=None, upper=None) -> np.ndarray:
    """sbmlsim's local design: the reference, then per parameter ``reference (1 + delta)`` and
    ``reference (1 - delta)`` alone (``(2 d + 1, d)``), steps clamped to ``lower`` / ``upper`` when given."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be in (0, 1)")
    out = np.tile(ref, (2 * ref.size + 1, 1))
    for j in range(ref.size):
        for k, sign in ((1, 1.0), (2, -1.0)):
            v = ref[j] * (1.0 + sign * delta)
            if lower is not None:
                v = max(v, float(np.asarray(lower)[j]))
            if upper is not None:
                v = min(v, float(np.asarray(upper)[j]))
            out[2 * j + k, j] = v
    return out


def local_indices(y, points, delta: float = 0.1) -> dict:
    """``raw`` ``= (y+ - y-) / (2 delta p)`` and ``normalized`` ``= (y+ - y-) / (2 delta y_ref)`` ``(d, ...)`` of the
    outputs of a ``local_design`` (``points``). A clamped step is differentiated over the two values reached; a
    parameter that did not move is NaN, ``normalized`` is NaN where the reference output is 0."""
    x = np.asarray(points, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x.shape[1]
    if x.shape[0] != 2 * d + 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"a local design of {d} parameters has {2 * d + 1} points")
    ref, raw, normalized = x[0], [], []
    with np.errstate(divide="ignore", invalid="ignore"):
        for j in range(d):
            hi, lo = x[2 * j + 1, j], x[2 * j + 2, j]
            clamped = hi != ref[j] * (1.0 + delta) or lo != ref[j] * (1.0 - delta)
            span = hi - lo if clamped else 2.0 * delta * ref[j]
            diff = y[2 * j + 1] - y[2 * j + 2]
            r = diff / span if span != 0 else np.full_like(diff, np.nan)
            raw.append(r)
            normalized.append(np.where(y[0] != 0, r * ref[j] / np.where(y[0] != 0, y[0], 1.0), np.nan))
    return {"raw": np.array(raw), "normalized": np.array(normalized)}


def fold_change(values, blocks: Sequence[tuple]) -> np.ndarray:
    """Observables as fold changes, pooled into one row per sample (``(n_samples, k)``).

    ``values`` is ``(n_samples, n_times, n_selections)`` of ``Model.scan``; a block is
    ``(observables, times, baseline)``: ``observables`` a list of selection index lists (an observable is the sum of
    its selections, e.g. a protein's forms), ``times`` the time indices of this block's own grid, ``baseline`` the
    time index the fold change is taken against (None: no fold change). ``scalar_metric`` reduces the result."""
    v = np.asarray(values, dtype=np.float64)
    out = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for observables, times, baseline in blocks:
            for columns in observables:
                total = v[:, :, list(columns)].sum(axis=2)
                part = total[:, list(times)]
                out.append(part if baseline is None else part / total[:, [baseline]])
    return np.concatenate(out, axis=1) if out else np.empty((v.shape[0], 0))


def scalar_metric(values, metric: str = "l2_norm") -> np.ndarray:
    """PhosKinTime's ``_compute_scalar_metric`` per sample: a reduction of the finite values of each row of
    ``values`` ``(n_samples, ...)``; 0 when none is finite. A failed sample of a scan (all NaN) is NaN, not 0, so
    that its indices are NaN."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; one of {', '.join(METRICS)}")
    reduce = {"total_signal": np.sum, "absolute_total_signal": lambda a: np.sum(np.abs(a)), "mean": np.mean,
              "absolute_mean": lambda a: np.mean(np.abs(a)), "variance": np.var, "l2_norm": np.linalg.norm,
              "max_abs": lambda a: np.max(np.abs(a))}[metric]
    out = []
    for row in np.asarray(values, dtype=np.float64):
        row = row.ravel()
        finite = row[np.isfinite(row)]
        if not finite.size:
            out.append(np.nan if row.size and np.isnan(row).all() else 0.0)
        else:
            out.append(float(reduce(finite)))
    return np.array(out)
