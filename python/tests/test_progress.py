"""The progress events of phoskintime_core.progress: sbmlsim's ``progress.jsonl`` line format, and the wiring to the
core's ``progress(done, total)`` callbacks.

The golden lines (``fixtures/progress_sbmlsim_0_84.jsonl``) are sbmlsim 0.84's own events for an invented sequence,
with the clock- and machine-dependent values normalized (``time``, ``elapsed``, ``eta``; ``cpu_percent`` always; the
other resource values as ``<n>``). Key order and separators are compared as they are.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from phoskintime_core import progress
from test_scan import model  # noqa: F401  (the fixture: a small invented model)
from phoskintime_core import run_scenarios

GOLDEN = Path(__file__).resolve().parent / "fixtures" / "progress_sbmlsim_0_84.jsonl"
TIME = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}\+00:00$")


def normalize_line(line: str) -> str:
    obj = json.loads(line)
    assert TIME.match(obj["time"]), obj["time"]
    obj["time"] = "<time>"
    for k in ("elapsed", "eta"):
        if obj.get(k) is not None:
            obj[k] = "<" + k + ">"
    res = obj["resources"]
    for k in res:
        if k == "cpu_percent":
            res[k] = "<cpu>"
        elif res[k] is not None and k != "workers":
            res[k] = "<n>"
    return json.dumps(obj)


def drive(Activity, EventReporter):
    """The sequence of the golden lines, through an implementation's Activity and EventReporter."""
    rep = EventReporter(throttle=0.0, now=lambda: 0.0)
    a = Activity(kind="scan", label="grid", total=4, workers=2, uid=1)
    rep.started(a)
    a.completed = 1
    rep.advanced(a)
    a.completed = 4
    rep.advanced(a)
    rep.finished(a, None)
    b = Activity(kind="fit", label="ex1", total=None, uid=2)
    rep.started(b)
    c = Activity(kind="profile", label="child", total=3, parent=b, uid=3)
    rep.started(c)
    c.completed = 3
    rep.finished(c, None)
    rep.advanced(b)
    rep.finished(b, ValueError("boom"))


def record(path: Path, recording, Activity, EventReporter) -> list[str]:
    with recording(path):
        drive(Activity, EventReporter)
    return [normalize_line(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_lines_are_sbmlsim_0_84_lines(tmp_path):
    got = record(tmp_path / "ours.jsonl", progress.recording, progress.Activity, progress.EventReporter)
    assert got == GOLDEN.read_text(encoding="utf-8").splitlines()


def test_lines_equal_sbmlsim_live(tmp_path):
    pytest.importorskip("sbmlsim")
    from sbmlsim.events import recording
    from sbmlsim.progress.core import Activity
    from sbmlsim.progress.reporters import EventReporter

    ours = record(tmp_path / "ours.jsonl", progress.recording, progress.Activity, progress.EventReporter)
    theirs = record(tmp_path / "sbmlsim.jsonl", recording, Activity, EventReporter)
    assert ours == theirs


def test_scenarios_report_their_steps(tmp_path, model):
    """The core's ``progress(done, total)`` of ``run_scenarios`` is the activity's progress, in the events file."""
    times = [0.0, 1.0, 2.0]
    jobs = [{"model": model, "times": times, "constants": {"k": 0.3 + 0.05 * i}} for i in range(6)]
    seen = []
    with progress.monitoring(tmp_path):
        with progress.tracked("scan", "scenarios", total=len(jobs), workers=2,
                              progress=lambda d, t: seen.append((d, t))) as cb:
            run_scenarios(jobs, threads=2, progress=cb)
    assert [d for d, _ in seen] == list(range(1, len(jobs) + 1))
    assert all(t == len(jobs) for _, t in seen)
    events = [json.loads(line) for line in (tmp_path / progress.EVENTS_FILE).read_text().splitlines()]
    assert [e["state"] for e in events][0] == "started" and events[-1]["state"] == "finished"
    assert sum(e["state"] == "started" for e in events) == 1 and sum(e["state"] == "finished" for e in events) == 1
    assert {e["kind"] for e in events} == {"scan"} and {e["label"] for e in events} == {"scenarios"}
    last = events[-1]
    assert last["completed"] == last["total"] == len(jobs) and last["error"] is None and last["depth"] == 0


def test_an_error_ends_the_activity_with_its_repr(tmp_path):
    with progress.monitoring(tmp_path):
        with pytest.raises(Exception):
            with progress.tracked("scan", "broken", total=1):
                raise RuntimeError("boom")
    events = [json.loads(line) for line in (tmp_path / progress.EVENTS_FILE).read_text().splitlines()]
    assert events[-1]["state"] == "finished" and events[-1]["error"] == repr(RuntimeError("boom"))


def test_setting_is_checked():
    assert isinstance(progress.resolve("none"), progress.EventReporter)
    with pytest.raises(ValueError):
        progress.resolve("loud")
