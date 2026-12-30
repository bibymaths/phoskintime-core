"""A fit's progress events as sbmlsim's progress activities (:mod:`phoskintime_core.progress`).

``fit(..., progress=callable)`` and ``fit_start(..., progress=callable)`` call ``progress(event)`` once when a start
begins and once when it has finished, from the fit's threads, one call at a time. An event is a dict: ``event``
(``"start_begun"`` or ``"start_done"``), ``index`` (the start), ``done`` and ``total`` (starts finished and of the
call) and, for ``start_done``, ``cost``, ``status``, ``converged``, ``residual_evals`` and ``jacobian_evals``.

:func:`fit_activity` turns these events into one activity as sbmlsim's ``run_optimization`` reports it (kind ``fit``,
label ``optimizing``, the runs completed of the total), for the reporter of the context and ``progress.jsonl``::

    with progress.monitoring(run_dir), fit_activity(workers=8) as callback:
        out = problem.fit(starts, threads=8, progress=callback)
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager


@contextmanager
def fit_activity(label: str = "optimizing", *, kind: str = "fit", total: int | None = None, workers: int = 1,
                 progress: Callable[[dict], object] | None = None) -> Generator[Callable[[dict], None]]:
    """An activity around one core fit; yields the callback to pass as its ``progress``.

    ``total`` is the number of starts if it is known before the first event; ``workers`` the starts fitted at once
    (the fit's ``threads``). ``progress`` is called with every event after the activity is updated; what it raises
    ends the fit.
    """
    from phoskintime_core import progress as events

    with events.activity(kind, label, total=total, workers=workers) as act:

        def callback(event: dict) -> None:
            act.update(completed=event["done"], total=event["total"])
            if progress is not None:
                progress(event)

        yield callback
