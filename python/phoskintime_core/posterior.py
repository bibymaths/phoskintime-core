"""The posterior of a problem on the core: the log density for an MCMC sampler (zeus, emcee) in one batched call.

:class:`LogDensity` wraps :meth:`Problem.log_density` (``phoskintime_core._core``) as the callable a sampler takes:
a 2-D array of walkers ``(n_walkers, n_x)`` gives an array of their log densities in one call (zeus's
``vectorize=True``: the walkers in lanes and on threads), a 1-D point gives a float. It pickles (the problem as its
document, the options as given), so a multiprocessing pool can take it too. The Laplace approximation is
:meth:`Problem.laplace` (``noise="exact"`` includes the Fisher information of a noise that varies with x).

Example::

    import zeus
    from phoskintime_core import _core
    from phoskintime_core.posterior import LogDensity

    p = _core.Problem.from_file("problem.json")
    f = LogDensity(p, threads=8)
    sampler = zeus.EnsembleSampler(n_walkers, p.n_x, f, vectorize=True)
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["LogDensity"]


class LogDensity:
    """``f(xs)``: :meth:`Problem.log_density` of the rows of ``xs`` (on the parameter scales), with the keyword
    arguments given here (``value``, ``bounds``, ``threads``, ``lanes``, ``step_control``, ``rtol``, ``atol``,
    ``method``, ``max_steps``, ``newton_tol``, ``progress``, ``cancel``). A 1-D ``xs`` is one point and gives a
    float; a 2-D one an array of its rows. ``-inf`` where the density is 0 or not defined (outside the bounds, a
    failed simulation), the other rows unaffected; every row has the bits of ``problem.evaluate`` of it alone
    (``-nll``, or ``-cost`` with ``value="cost"``) under the default per-lane step control."""

    def __init__(self, problem: Any, **options: Any) -> None:
        self.problem = problem
        self.options = dict(options)
        # check the options once, on no point (an unknown keyword or value raises here, not in the sampler)
        problem.log_density(np.empty((0, problem.n_x)), **self.options)

    def __call__(self, xs: Any) -> Any:
        a = np.asarray(xs, dtype=float)
        if a.ndim == 1:
            return float(self.problem.log_density(a[None, :], **self.options)[0])
        return self.problem.log_density(a, **self.options)

    def __reduce__(self):
        return (_rebuild, (self.problem, self.options))


def _rebuild(problem: Any, options: dict) -> LogDensity:
    return LogDensity(problem, **options)
