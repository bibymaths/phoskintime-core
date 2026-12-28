"""Batched simulation (docs/PHOSKINTIME_REPLACEMENT.md B3): ``Model.scan`` and ``run_scenarios``.

``Model.scan(samples, names, times, ...)`` simulates a sample matrix of one model (posterior or GP draws, designs,
scenario values) on the lanes and threads of the core, with common and per-sample timed changes, reductions,
pooled values, quantiles and kept selections; ``run_scenarios(jobs, ...)`` runs many single simulations (any
models, times, selections and changes) on threads. Both take ``progress(done, total)`` and ``cancel()``; a cancel
raises ``phoskintime_core.Cancelled`` and returns nothing. With ``step_control="per_lane"`` every sample of a
scan is ``Model.simulate`` of it alone, bit for bit (the default, ``"shared"``, gives a batch one step size); every
``run_scenarios`` job is a single run.

PhosKinTime's sbmlsim calls and what replaces them:

- ``Scan(simulation, dimensions=(Dimension("draw", values=draws),))`` with ``keep=`` -> ``model.scan(draws_array,
  names, grid, changes=timed, selections=keep, keep_trajectories=False, quantiles=qs)`` (only the bands leave the
  call);
- ``Dimension("scenario", simulations={...})`` of one structure -> ``model.scan(values, names, grid,
  sample_changes=[timed of each scenario])``; different structures (``apply_structure``) -> one ``Model.from_sbml``
  each and ``run_scenarios``;
- the draws loop of ``sim.run.simulate`` -> ``model.scan``; fold change to t0 and float32 stay in PhosKinTime.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from . import _core

__all__ = ["merge_changes", "run_scenarios"]

Change = tuple[float, Mapping[str, float]]


def merge_changes(common: Sequence[Change], own: Sequence[Change] | None) -> list[tuple[float, dict[str, float]]]:
    """The timed changes a sample of ``Model.scan`` runs with: ``common`` merged with its ``own`` by time; at a time
    both give, one change with the common values and then the sample's (a sample's value of a constant wins).
    ``Model.simulate(times, changes=merge_changes(common, own), ...)`` is that sample alone."""
    out: dict[float, dict[str, float]] = {}
    for t, values in list(common) + list(own or ()):
        out.setdefault(float(t), {}).update({str(k): float(v) for k, v in dict(values).items()})
    return sorted(out.items(), key=lambda p: p[0])


def run_scenarios(jobs: Sequence[Mapping], *, threads: int = 0, rtol: float | None = None, atol: float | None = None,
                  method: str | None = None, max_steps: int | None = None,
                  progress: Callable[[int, int], object] | None = None,
                  cancel: Callable[[], object] | None = None) -> list[dict]:
    """Simulate every job alone, on ``threads`` threads (0: every core): one dict per job with ``values``
    (``(len(times), len(selections))``, NaN when its solve failed), ``error`` (None or why), ``times`` and
    ``selections``.

    A job is a dict with ``model`` (a ``Model``), ``times`` and optionally ``constants``, ``changes``,
    ``selections``, ``y0`` and ``t0``, as ``Model.simulate`` takes them; each result is ``Model.simulate`` of the
    job, bit for bit. An input error of any job raises before anything runs. ``progress(done, total)`` after each
    job, ``cancel()`` before each (a true value raises ``phoskintime_core.Cancelled``)."""
    return _core.run_scenarios(list(jobs), threads=threads, rtol=rtol, atol=atol, method=method, max_steps=max_steps,
                               progress=progress, cancel=cancel)
