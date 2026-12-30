"""``fit(..., progress=, cancel=)`` on the invented decay problem: the same results with and without the callbacks at
1, 8 and 16 threads; a ``start_begun`` then a ``start_done`` per start, ``done`` counting to the total; a raising
``progress`` and a true ``cancel()`` end the fit; :func:`phoskintime_core.fit_progress.fit_activity`."""
from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import decay_document, hexes
from phoskintime_core import _core
from phoskintime_core import progress as events
from phoskintime_core.fit_progress import fit_activity


@pytest.fixture(scope="module")
def problem() -> _core.Problem:
    return _core.Problem.from_json(json.dumps(decay_document()))


@pytest.fixture(scope="module")
def starts(problem) -> np.ndarray:
    return problem.start_values(12, seed=1)


def key(start: dict) -> tuple:
    return (hexes(start["x"]), float(start["cost"]).hex(), start["status"], start["residual_evals"],
            start["jacobian_evals"], start["iterations"], start["termination"])


@pytest.mark.parametrize("kw", [{"optimizer": "ptrf"}, {"optimizer": "de"}, {"optimizer": "de", "de_lanes": 4},
                                {"optimizer": "de", "de_lanes": 4, "de_threads": 4}],
                         ids=["ptrf", "de", "de_lanes", "de_threads"])
def test_callbacks_change_nothing_and_events_count_the_starts(problem, starts, kw):
    plain = [key(s) for s in problem.fit(starts, threads=1, **kw)["starts"]]
    for threads in (1, 8, 16):
        seen: list[dict] = []
        out = problem.fit(starts, threads=threads, progress=seen.append, cancel=lambda: False, **kw)
        assert [key(s) for s in out["starts"]] == plain
        assert len(seen) == 2 * len(starts)
        assert [e["done"] for e in seen if e["event"] == "start_done"] == list(range(1, len(starts) + 1))
        assert {e["total"] for e in seen} == {len(starts)}
        for k, row in enumerate(out["starts"]):
            begun, done = [e for e in seen if e["index"] == k]
            assert (begun["event"], done["event"]) == ("start_begun", "start_done")
            assert (done["cost"], done["status"], done["residual_evals"], done["jacobian_evals"], done["converged"]) == (
                row["cost"], row["status"], row["residual_evals"], row["jacobian_evals"], row["converged"])


def test_fit_start_reports_one_start(problem, starts):
    seen: list[dict] = []
    out = problem.fit_start(starts[0], progress=seen.append)
    assert key(out) == key(problem.fit_start(starts[0]))
    assert [(e["event"], e["done"], e["total"]) for e in seen] == [("start_begun", 0, 1), ("start_done", 1, 1)]


@pytest.mark.parametrize("threads", [1, 8])
def test_cancel_and_a_raising_progress_end_the_fit(problem, starts, threads):
    with pytest.raises(_core.Cancelled):
        problem.fit(starts, threads=threads, cancel=lambda: True)
    asked: list[int] = []
    seen: list[dict] = []

    def inside_a_start() -> bool:
        asked.append(1)
        return len(asked) > 3

    with pytest.raises(_core.Cancelled):
        problem.fit(starts, threads=threads, progress=seen.append, cancel=inside_a_start)
    assert len([e for e in seen if e["event"] == "start_done"]) < len(starts)

    def boom(event: dict) -> None:
        if event["event"] == "start_done":
            raise KeyError("progress")

    with pytest.raises(KeyError):
        problem.fit(starts, threads=threads, progress=boom)
    with pytest.raises(_core.Cancelled):
        problem.fit_start(starts[0], cancel=lambda: True)
    with pytest.raises(TypeError):
        problem.fit(starts, progress=3)


def test_fit_activity_records_the_events(problem, starts, tmp_path):
    seen: list[dict] = []
    with events.monitoring(tmp_path), fit_activity(workers=4, progress=seen.append) as callback:
        problem.fit(starts, threads=4, progress=callback)
    lines = [json.loads(line) for line in (tmp_path / events.EVENTS_FILE).read_text().splitlines()]
    assert [lines[0]["state"], lines[-1]["state"]] == ["started", "finished"]
    last = lines[-1]
    assert (last["kind"], last["label"], last["completed"], last["total"], last["error"]) == (
        "fit", "optimizing", len(starts), len(starts), None)
    assert len(seen) == 2 * len(starts)
