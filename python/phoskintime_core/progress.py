"""Progress of the long operations of a run, recorded as sbmlsim's events (``progress.jsonl``).

A long operation (a scan, a set of scenarios) opens an :func:`activity`: what it does, how many steps it has and how many
are done. The activities are reported to a reporter (:class:`EventReporter`), which writes one JSON line per event into
the recording of the process (:func:`recording`). The lines are in sbmlsim's format, the one ``progress.jsonl`` of a
run has: ``{"time": ..., "event": "progress", "state": ..., "kind": ..., "label": ..., "completed": ..., "total": ...,
"depth": ..., "elapsed": ..., "eta": ..., "uid": ..., "error": ..., "resources": {...}}`` with ``time`` in UTC,
milliseconds, ISO 8601. ``state`` is ``started`` when an activity starts, ``running`` at most once every throttle while
it runs and ``finished`` when it ends (``error`` is the ``repr`` of the exception it ended by, else ``null``).

:func:`resolve` takes sbmlsim's settings (``auto | bar | log | none``, or ``True``/``False``, or ``None`` for the
``SBMLSIM_PROGRESS`` environment variable). This module draws no bars and writes no log lines: every setting records the
events, which is what the run directory keeps; a console rendering is not part of the core.

:func:`tracked` wires an activity to the core's progress callbacks, which are ``progress(done, total)``, e.g.
``scan.run_scenarios(..., progress=cb)``. :func:`monitoring` is the context of a run: the reporter and the recording
into ``<run_dir>/progress.jsonl``.

Attributes:
    NAMES (tuple[str, ...]): the settings :func:`resolve` takes.
    ENV_NAME (str): the environment variable of the setting.
    EVENTS_FILE (str): the file the events are recorded in, inside the run directory.
    EVENT_THROTTLE (float): the seconds between two ``running`` events of an activity.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from typing import IO, Any, Protocol, runtime_checkable

NAMES: tuple[str, ...] = ("auto", "bar", "log", "none")
ENV_NAME = "SBMLSIM_PROGRESS"
EVENTS_FILE = "progress.jsonl"
EVENT_THROTTLE = 1.0

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_sink: IO[str] | None = None
_UIDS = count(1)
_ACTIVITY: ContextVar[Activity | None] = ContextVar("pkt_activity", default=None)
_REPORTER: ContextVar[Reporter | None] = ContextVar("pkt_reporter", default=None)
_DROPPED: dict[int, object] = {}


def _now() -> float:
    # monotonic and high-resolution everywhere: time.monotonic() ticks every ~16 ms on Windows, so a fast activity
    # showed no elapsed time and no eta there
    return time.perf_counter()


def _clean(value: Any) -> Any:
    """Replace the numbers JSON has no value for (NaN, infinity) by ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def emit(event: str, **fields: Any) -> None:
    """Record an event in the recording of the process, if there is one (a failing write is logged, not raised)."""
    if _sink is None:
        return
    record = {"time": datetime.now(UTC).isoformat(timespec="milliseconds"), "event": event, **_clean(fields)}
    try:
        line = json.dumps(record, default=str, allow_nan=False) + "\n"
        with _lock:
            sink = _sink
            if sink is not None:
                sink.write(line)
                sink.flush()
    except (OSError, ValueError) as err:
        logger.warning("The event '%s' could not be recorded: %s", event, err)


@contextmanager
def recording(path: str | Path) -> Generator[None]:
    """Record the events of the process into a file, appended line by line; a recording inside another replaces it."""
    global _sink
    with Path(path).open("a", encoding="utf-8", buffering=1) as sink:
        with _lock:
            previous, _sink = _sink, sink
        try:
            yield
        finally:
            with _lock:
                _sink = previous


class _Resources:
    """What of the machine the process uses: from ``/proc`` on Linux, the system calls of macOS (Mach, sysctl) and
    Windows (psapi, GlobalMemoryStatusEx) elsewhere, through ctypes; ``None`` where a value cannot be read."""

    def __init__(self) -> None:
        self._last: tuple[float, float] | None = None

    def _cpu_seconds(self) -> float | None:
        try:
            with open("/proc/self/stat", encoding="ascii") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, IndexError, ValueError):
            pass
        # elsewhere: user + system seconds of the process, what /proc/self/stat gives
        return time.process_time() if sys.platform in ("darwin", "win32") else None

    def _rss(self) -> int | None:
        try:
            with open("/proc/self/statm", encoding="ascii") as f:
                return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, IndexError, ValueError):
            pass
        try:
            if sys.platform == "darwin":
                return _darwin_rss()
            if sys.platform == "win32":
                return _windows_rss()
        except (OSError, AttributeError, ValueError):
            pass
        return None

    def _memory(self) -> tuple[int | None, int | None]:
        try:
            with open("/proc/meminfo", encoding="ascii") as f:
                info = {k: int(v.split()[0]) * 1024 for k, v in (line.split(":", 1) for line in f)}
            return info["MemTotal"] - info["MemAvailable"], info["MemTotal"]
        except (OSError, KeyError, ValueError, IndexError):
            pass
        try:
            if sys.platform == "darwin":
                return _darwin_memory()
            if sys.platform == "win32":
                return _windows_memory()
        except (OSError, AttributeError, ValueError):
            pass
        return None, None

    def sample(self, workers: int | None) -> dict[str, float | int | None]:
        """The sample as the ``resources`` field of an event; ``cpu_percent`` is None for the first sample."""
        cpu = self._cpu_seconds()
        wall = _now()
        cpu_percent: float | None = None
        if cpu is not None and self._last is not None and wall > self._last[1]:
            cpu_percent = round((cpu - self._last[0]) / (wall - self._last[1]) * 100.0, 1)
        self._last = None if cpu is None else (cpu, wall)
        used, total = self._memory()
        try:
            cores: int = len(os.sched_getaffinity(0))
        except AttributeError:
            cores = os.cpu_count() or 1
        return {
            "cores": cores,
            "workers": workers,
            "cpu_percent": cpu_percent,
            "rss": self._rss(),
            "memory_used": used,
            "memory_total": total,
        }


# macOS: the resident size of the task (task_info MACH_TASK_BASIC_INFO), the machine's memory (sysctl hw.memsize) and
# its used part, total less free and inactive pages (host_statistics64 HOST_VM_INFO64), as Activity Monitor counts
def _darwin_libc():  # noqa: ANN202
    import ctypes  # noqa: PLC0415

    return ctypes, ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)


def _darwin_rss() -> int | None:
    ctypes, libc = _darwin_libc()

    class _BasicInfo(ctypes.Structure):
        _fields_ = [("virtual_size", ctypes.c_uint64), ("resident_size", ctypes.c_uint64),
                    ("resident_size_max", ctypes.c_uint64), ("user_time", ctypes.c_int32 * 2),
                    ("system_time", ctypes.c_int32 * 2), ("policy", ctypes.c_int32),
                    ("suspend_count", ctypes.c_int32)]

    info = _BasicInfo()
    count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
    libc.mach_task_self.restype = ctypes.c_uint32
    if libc.task_info(libc.mach_task_self(), 20, ctypes.byref(info), ctypes.byref(count)) != 0:  # MACH_TASK_BASIC_INFO
        return None
    return int(info.resident_size)


def _darwin_memory() -> tuple[int | None, int | None]:
    ctypes, libc = _darwin_libc()
    total = ctypes.c_uint64(0)
    size = ctypes.c_size_t(ctypes.sizeof(total))
    if libc.sysctlbyname(b"hw.memsize", ctypes.byref(total), ctypes.byref(size), None, 0) != 0:
        return None, None
    stats = (ctypes.c_uint32 * 64)()  # vm_statistics64: free_count is word 0, inactive_count word 2
    count = ctypes.c_uint32(38)  # HOST_VM_INFO64_COUNT
    libc.mach_host_self.restype = ctypes.c_uint32
    if libc.host_statistics64(libc.mach_host_self(), 4, stats, ctypes.byref(count)) != 0:  # HOST_VM_INFO64
        return None, int(total.value)
    page = os.sysconf("SC_PAGE_SIZE")
    return int(total.value) - (stats[0] + stats[2]) * page, int(total.value)


# Windows: the working set of the process (GetProcessMemoryInfo) and the machine's memory (GlobalMemoryStatusEx)
def _windows_rss() -> int | None:
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class _Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                           "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                           "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

    c = _Counters()
    c.cb = ctypes.sizeof(c)
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi")
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return int(c.WorkingSetSize)


def _windows_memory() -> tuple[int | None, int | None]:
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class _Status(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [
            (n, ctypes.c_uint64) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                           "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

    st = _Status()
    st.dwLength = ctypes.sizeof(st)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(st)):
        return None, None
    return int(st.ullTotalPhys - st.ullAvailPhys), int(st.ullTotalPhys)


SAMPLER = _Resources()


def remaining(completed: float, total: float, elapsed: float, workers: int = 1) -> float | None:
    """The seconds which are left of an activity: the time per batch of ``workers`` steps times the batches left.

    None before the first step is done, 0.0 for an activity which is done.
    """
    if completed <= 0 or total <= 0 or elapsed <= 0:
        return None
    workers = max(int(workers), 1)
    batches_done = math.ceil(completed / workers)
    batches_total = math.ceil(total / workers)
    return max(elapsed / batches_done * batches_total - elapsed, 0.0)


@runtime_checkable
class Reporter(Protocol):
    """What renders the activities: called with the activity itself, which changes while it runs."""

    def started(self, activity: Activity) -> None: ...

    def advanced(self, activity: Activity) -> None: ...

    def finished(self, activity: Activity, error: BaseException | None) -> None: ...


@dataclass(eq=False, slots=True)
class Activity:
    """What a long operation does and how far it got.

    Attributes:
        kind: what kind of operation it is, e.g. ``"scan"``.
        label: what it runs on.
        total: the steps in total, None while they are not known.
        completed: the steps which are done.
        workers: the steps which are processed at once (for the estimate of the time which is left).
        parent: the activity this one runs in.
        started_at: the monotonic time the activity started.
        uid: the number which identifies the activity in the events.
        reporter: what the activity is reported to.
    """

    kind: str
    label: str = ""
    total: int | None = None
    completed: int = 0
    workers: int = 1
    parent: Activity | None = None
    started_at: float = field(default_factory=_now)
    uid: int = field(default_factory=lambda: next(_UIDS))
    reporter: Reporter | None = field(default=None, repr=False)

    @property
    def depth(self) -> int:
        """The activities this one runs in, 0 for the outermost one."""
        return 0 if self.parent is None else self.parent.depth + 1

    @property
    def elapsed(self) -> float:
        """The seconds since the activity started."""
        return _now() - self.started_at

    def remaining(self) -> float | None:
        """The seconds which are left (see :func:`remaining`), None when the total is not known."""
        if self.total is None:
            return None
        return remaining(self.completed, self.total, self.elapsed, self.workers)

    def update(self, *, completed: int | None = None, total: int | None = None, label: str | None = None,
               workers: int | None = None) -> None:
        """Report what the activity is at now."""
        if completed is not None:
            self.completed = completed
        if total is not None:
            self.total = total
        if label is not None:
            self.label = label
        if workers is not None:
            self.workers = workers
        _report(self.reporter, "advanced", self)

    def advance(self, steps: int = 1) -> None:
        """Report that ``steps`` more steps are done."""
        self.update(completed=self.completed + steps)

    def on_progress(self, done: int, total: int) -> None:
        """The core's ``progress(done, total)`` callback, as an update of the activity."""
        self.update(completed=int(done), total=int(total))


def _report(target: Reporter | None, method: str, activity: Activity, error: BaseException | None = None) -> None:
    """Call a reporter; a reporter which fails is logged once and dropped, the computation is never aborted."""
    if target is None or id(target) in _DROPPED:
        return
    try:
        if method == "finished":
            target.finished(activity, error)
        elif method == "started":
            target.started(activity)
        else:
            target.advanced(activity)
    except Exception as err:  # noqa: BLE001 - a reporter never aborts the computation
        _DROPPED[id(target)] = target
        logger.warning("The progress reporter %r failed and is dropped: %s", target, err)


class EventReporter:
    """Record the progress of the activities as events (see the module): one ``started``, ``running`` at most every
    ``throttle`` seconds, and one ``finished``."""

    def __init__(self, throttle: float = EVENT_THROTTLE, *, now: Callable[[], float] = _now) -> None:
        self.throttle = throttle
        self._now = now
        self._last: dict[int, float] = {}

    def _emit(self, activity: Activity, state: str, error: str | None = None) -> None:
        emit(
            "progress",
            state=state,
            kind=activity.kind,
            label=activity.label,
            completed=activity.completed,
            total=activity.total,
            depth=activity.depth,
            elapsed=activity.elapsed,
            eta=activity.remaining(),
            uid=activity.uid,
            error=error,
            resources=SAMPLER.sample(workers=activity.workers),
        )

    def started(self, activity: Activity) -> None:
        self._last[activity.uid] = float("-inf")
        self._emit(activity, "started")

    def advanced(self, activity: Activity) -> None:
        now = float(self._now())
        if now - self._last.get(activity.uid, float("-inf")) < self.throttle:
            return
        self._last[activity.uid] = now
        self._emit(activity, "running")

    def finished(self, activity: Activity, error: BaseException | None) -> None:
        self._last.pop(activity.uid, None)
        self._emit(activity, "finished", None if error is None else repr(error))


def resolve(value: str | bool | None = None) -> Reporter:
    """The reporter of a setting: ``auto | bar | log | none`` (or True/False, or None for ``SBMLSIM_PROGRESS``).

    Every setting gives an :class:`EventReporter`; only ``none`` and False are silent for a human, and the events are
    recorded in every case (see the module).

    Raises:
        ValueError: the setting is a string which is not one of :data:`NAMES`.
    """
    if value is None:
        value = os.environ.get(ENV_NAME)
    if isinstance(value, str) and value not in NAMES:
        raise ValueError(f"progress must be one of {', '.join(NAMES)}, not {value!r}")
    return EventReporter()


@contextmanager
def reporter(target: Reporter | None) -> Generator[None]:
    """Report the activities which run in the context to ``target``."""
    token = _REPORTER.set(target)
    try:
        yield
    finally:
        _REPORTER.reset(token)


def current_activity() -> Activity | None:
    """The activity of the context, None outside of one."""
    return _ACTIVITY.get()


@contextmanager
def activity(kind: str, label: str = "", *, total: int | None = None, workers: int = 1,
             parent: Activity | None = None) -> Generator[Activity]:
    """Report what a long operation does while it runs; it nests under the activity of the context (or ``parent``)."""
    above = parent if parent is not None else _ACTIVITY.get()
    target = _REPORTER.get()
    if target is None:
        target = above.reporter if above is not None else resolve(None)
    current = Activity(kind=kind, label=label, total=total, workers=workers, parent=above, reporter=target)
    token = _ACTIVITY.set(current)
    _report(target, "started", current)
    error: BaseException | None = None
    try:
        yield current
    except BaseException as err:
        error = err
        raise
    finally:
        _ACTIVITY.reset(token)
        _report(target, "finished", current, error)


@contextmanager
def tracked(kind: str, label: str = "", *, total: int | None = None, workers: int = 1,
            progress: Callable[[int, int], object] | None = None) -> Generator[Callable[[int, int], object]]:
    """An activity around a core call with a ``progress(done, total)`` callback.

    Yields the callback to pass to the core (``scan.run_scenarios(..., progress=cb)``); each call updates the activity
    and then calls ``progress`` if one is given.
    """
    with activity(kind, label, total=total, workers=workers) as act:

        def callback(done: int, total_: int) -> object:
            act.on_progress(done, total_)
            return progress(done, total_) if progress is not None else None

        yield callback


@contextmanager
def monitoring(run_dir: str | Path | None = None, *, value: str | bool | None = None) -> Generator[Reporter]:
    """The context of a run: the reporter of the setting, and the events recorded into ``<run_dir>/progress.jsonl``."""
    target = resolve(value)
    with reporter(target):
        if run_dir is None:
            yield target
        else:
            path = Path(run_dir) / EVENTS_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            with recording(path):
                yield target
