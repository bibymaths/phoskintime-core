"""Fixtures of the Python tests of the bindings: small invented problems (nothing from data/), the CLI and the dump
example to compare with.

Build first (release profile, as the comparisons are bit for bit against these binaries):

    cargo build --release -p pkt-cli
    cargo build --release --manifest-path crates/pkt-py/Cargo.toml --example pktpy_dump
    maturin develop --release      # or: maturin build --release, then pip install the wheel

Binaries: ``target/release/pktcore`` and ``crates/pkt-py/target/release/examples/pktpy_dump`` (pkt-py is a workspace
of its own) of the repository, or the environment variables ``PKTCORE_BIN`` / ``PKTPY_DUMP_BIN``; a missing one
fails the test that needs it. The JIT: as the environment says (``PKTCORE_JIT=0`` switches it off in the CLI, the
dump example and the module alike).
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from phoskintime_core import _core

ROOT = Path(__file__).resolve().parents[2]

#: the decay problem's generating parameters (linear values) and output times
TRUE = {"k1": 0.8, "k2": 0.3, "s0": 2.0}
TIMES = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]


def decay_document(values: list[float] | None = None) -> dict:
    """An invented two-state problem: A -> B (Michaelis-Menten-like), B -> (k2), A -> (kdeg, fixed); A(0) = s0 by
    an initial assignment; observables oa = A / s0 (lin, noise 0.05) and ob = B (log, noise 0.1); estimated k1
    (log, parameterScaleNormal prior), k2 (lin, normal prior), s0 (log10, uniform prior); kdeg fixed in the table.
    ``values``: the measurement values in document order (default 1.0 each)."""
    model = {
        "format": "phoskintime-core-model/1", "id": "decay", "source": {"invented": "python/tests"},
        "constants": [{"id": "k1", "value": 1.0}, {"id": "k2", "value": 1.0}, {"id": "s0", "value": 2.0},
                      {"id": "kdeg", "value": 0.05}],
        "discrete": [],
        "states": [{"id": "A", "initial": None}, {"id": "B", "initial": 0.1}],
        "assignments": [{"target": "Btot", "math": ["+", "A", "B"]}],
        "initial_assignments": [{"target": "A", "math": "s0"}],
        "reactions": [
            {"id": "r1", "rate": ["/", ["*", "k1", "A"], ["+", 1, "A"]], "stoichiometry": [["A", -1], ["B", 1]]},
            {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1]]},
            {"id": "r3", "rate": ["*", "kdeg", "A"], "stoichiometry": [["A", -1]]},
        ],
        "rate_rules": [], "events": [],
        "observables": [
            {"id": "oa", "math": ["/", "A", "s0"], "transformation": "lin", "noise": 0.05, "distribution": "normal"},
            {"id": "ob", "math": "B", "transformation": "log", "noise": 0.1, "distribution": "normal"},
        ],
        "breakpoints": [],
    }
    meas = [{"observable": o, "time": t, "value": 1.0} for t in TIMES for o in ("oa", "ob")]
    if values is not None:
        for m, v in zip(meas, values, strict=True):
            m["value"] = float(v)
    params = [
        {"id": "k1", "scale": "log", "lower": 1e-3, "upper": 1e2, "nominal": 0.5, "estimate": True,
         "prior": {"type": "parameterScaleNormal", "parameters": [-0.2, 2.0]}, "init_prior": None},
        {"id": "k2", "scale": "lin", "lower": 0.01, "upper": 5.0, "nominal": 0.5, "estimate": True,
         "prior": {"type": "normal", "parameters": [0.25, 1.0]}, "init_prior": None},
        {"id": "s0", "scale": "log10", "lower": 0.1, "upper": 10.0, "nominal": 2.5, "estimate": True,
         "prior": {"type": "uniform", "parameters": [0.1, 10.0]}, "init_prior": None},
        {"id": "kdeg", "scale": "lin", "lower": 0.0, "upper": 1.0, "nominal": 0.05, "estimate": False,
         "prior": None, "init_prior": None},
    ]
    return {"format": "phoskintime-core-problem/1", "source": {"invented": "python/tests"}, "model": model,
            "parameters": params, "measurements": meas, "t0": 0.0}


def x_of(k1: float, k2: float, s0: float) -> np.ndarray:
    """x of the decay problem (scales log, lin, log10)."""
    return np.array([math.log(k1), k2, math.log10(s0)])


@pytest.fixture(scope="session")
def decay_doc() -> dict:
    """The decay problem with data: the model at TRUE (rtol 1e-12) with a fixed invented perturbation."""
    p = _core.Problem.from_json(json.dumps(decay_document()))
    (tr,) = p.simulate(x_of(**TRUE), selections=["oa", "ob"], rtol=1e-12, atol=1e-14)
    at = {t: row for t, row in zip(tr["times"], tr["values"])}
    values = []
    for i, t in enumerate(TIMES):
        e = 0.01 * math.sin(i * 1.7)
        values += [float(at[t][0]) + e, float(at[t][1]) * (1.0 + 2.0 * e)]
    return decay_document(values)


@pytest.fixture()
def decay_file(decay_doc, tmp_path) -> Path:
    f = tmp_path / "decay.problem.json"
    f.write_text(json.dumps(decay_doc))
    return f


@pytest.fixture(scope="session")
def decay(decay_doc) -> _core.Problem:
    return _core.Problem.from_json(json.dumps(decay_doc))


KIN, K = 0.6, 0.4


def conditions_document() -> dict:
    """An invented one-state problem with three experiments (A' = kin u - k A, A(0) = 0.3, observable A):
    c1 (u = 2) after the rest state of c_pre (u = 1), c2 (u = 3) after c_pre, c1 from A(0); interleaved
    measurements from the closed forms with a small invented perturbation."""
    model = {
        "format": "phoskintime-core-model/1", "id": "cd", "source": {"invented": "python/tests"},
        "constants": [{"id": "kin", "value": 0.5}, {"id": "k", "value": 0.5}, {"id": "u", "value": 2.0}],
        "discrete": [], "states": [{"id": "A", "initial": 0.3}], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": "r_in", "rate": ["*", "kin", "u"], "stoichiometry": [["A", 1]]},
                      {"id": "r_out", "rate": ["*", "k", "A"], "stoichiometry": [["A", -1]]}],
        "rate_rules": [], "events": [],
        "observables": [{"id": "oA", "math": "A", "transformation": "lin", "noise": 0.1, "distribution": "normal"}],
        "breakpoints": [],
    }
    link = ({"condition": "c1", "preequilibration": "c_pre"}, {"condition": "c2", "preequilibration": "c_pre"},
            {"condition": "c1"})
    meas = []
    for t in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0):
        for e in (1, 2, 0):
            y = closed_form(e, KIN, K, t) * (1.0 + 0.01 * math.sin(t + e))
            meas.append({"observable": "oA", "time": t, "value": y, **link[e]})
    par = lambda pid: {"id": pid, "scale": "log", "lower": 1e-3, "upper": 1e2, "nominal": 0.5, "estimate": True,  # noqa: E731
                       "prior": None, "init_prior": None}
    return {"format": "phoskintime-core-problem/1", "source": {"invented": "python/tests"}, "model": model,
            "parameters": [par("kin"), par("k")], "measurements": meas, "t0": 0.0,
            "conditions": [{"id": "c_pre", "constants": {"u": 1.0}}, {"id": "c1", "constants": {"u": 2.0}},
                           {"id": "c2", "constants": {"u": 3.0}}],
            "preequilibration_tol": 1e-12}


def closed_form(e: int, kin: float, k: float, t: float) -> float:
    """A(t) of experiment e (0: c1 after c_pre, 1: c2 after c_pre, 2: c1 from A(0) = 0.3)."""
    x = math.exp(-k * t)
    if e == 2:
        return 2 * kin / k + (0.3 - 2 * kin / k) * x
    a, b = ((2.0, -1.0), (3.0, -2.0))[e]
    return kin / k * (a + b * x)


@pytest.fixture(scope="session")
def conditions() -> _core.Problem:
    return _core.Problem.from_json(json.dumps(conditions_document()))


#: the blow-up problem's measurements: (condition, time, value)
BLOWUP_DATA = [("c_ok", 0.5, 1.01), ("c_bad", 0.5, 1.06), ("c_ok", 1.0, 1.02), ("c_bad", 1.0, 1.10), ("c_bad", 2.0, 1.27)]


def blowup_document() -> dict:
    """An invented problem whose simulation fails for some x: A' = k1 u A² (A(0) = 1) blows up at t = 1 / (k1 u);
    observable A + off (noise 0.1); conditions c_ok (u = 0.01) and c_bad (u = 1); estimated k1 (lin, [0.01, 10],
    normal prior 0.1 +- 1) and off (lin, [-1, 1], no prior). At k1 = 5 the experiment c_bad fails before t = 0.5,
    c_ok does not (blow-up at t = 20)."""
    model = {
        "format": "phoskintime-core-model/1", "id": "blowup", "source": {"invented": "python/tests"},
        "constants": [{"id": "k1", "value": 0.1}, {"id": "u", "value": 1.0}, {"id": "off", "value": 0.0}],
        "discrete": [], "states": [{"id": "A", "initial": 1.0}], "assignments": [], "initial_assignments": [],
        "reactions": [{"id": "r", "rate": ["*", "k1", "u", "A", "A"], "stoichiometry": [["A", 1]]}],
        "rate_rules": [], "events": [],
        "observables": [{"id": "obsA", "math": ["+", "A", "off"], "transformation": "lin", "noise": 0.1,
                         "distribution": "normal"}],
        "breakpoints": [],
    }
    meas = [{"observable": "obsA", "time": t, "value": y, "condition": c} for c, t, y in BLOWUP_DATA]
    params = [
        {"id": "k1", "scale": "lin", "lower": 0.01, "upper": 10.0, "nominal": 0.1, "estimate": True,
         "prior": {"type": "normal", "parameters": [0.1, 1.0]}, "init_prior": None},
        {"id": "off", "scale": "lin", "lower": -1.0, "upper": 1.0, "nominal": 0.0, "estimate": True,
         "prior": None, "init_prior": None},
    ]
    return {"format": "phoskintime-core-problem/1", "source": {"invented": "python/tests"}, "model": model,
            "parameters": params, "measurements": meas, "t0": 0.0,
            "conditions": [{"id": "c_ok", "constants": {"u": 0.01}}, {"id": "c_bad", "constants": {"u": 1.0}}]}


def _binary(env: str, rel: str, build: str) -> Path:
    p = Path(os.environ.get(env, ROOT / rel))
    if not p.is_file():
        pytest.fail(f"{p} not found: run `{build}` (or set {env})")
    return p


@pytest.fixture(scope="session")
def cli() -> Path:
    return _binary("PKTCORE_BIN", "target/release/pktcore", "cargo build --release -p pkt-cli")


@pytest.fixture(scope="session")
def dump() -> Path:
    return _binary("PKTPY_DUMP_BIN", "crates/pkt-py/target/release/examples/pktpy_dump",
                   "cargo build --release --manifest-path crates/pkt-py/Cargo.toml --example pktpy_dump")


def run_json(*cmd) -> dict:
    """Run a command and parse the JSON of its first output line."""
    out = subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout
    return json.loads(out.splitlines()[0])


def hexes(values) -> list[str]:
    """The bits of floats, for exact comparisons that tell -0.0 and NaN payloads apart."""
    return [float(v).hex() for v in np.asarray(values, dtype=float).ravel()]


def mutated(doc: dict, **changes) -> dict:
    """A deep copy of ``doc`` with top-level keys replaced."""
    d = copy.deepcopy(doc)
    d.update(changes)
    return d
