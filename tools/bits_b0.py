#!/usr/bin/env python3
"""The bits of every output of ``phoskintime_core._core``, for the B0 binding split (ACCEPTANCE.md, section R).

A fixed call list on the invented fixtures of ``python/tests`` (nothing from data/): every bound function, property
and method, their signatures and docstrings, and the errors they raise. Each output is written as one line (arrays
as dtype, shape and bytes; floats in hex; errors as type and message) and hashed. Wall-clock fields (``seconds``,
``wall_seconds``) are left out. Names added by B0 (``Cancelled``) are left out of the module listing.

    python tools/bits_b0.py                  # prints the number of entries and the total SHA-256
    python tools/bits_b0.py --dump out.txt   # also writes one `name hash` line per entry, for diffing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "tests"))

from conftest import (K, KIN, TIMES, TRUE, blowup_document, conditions_document, decay_document,  # noqa: E402
                      mutated, x_of)

from phoskintime_core import _core  # noqa: E402

ADDED = {"Cancelled"}
ENTRIES: list[tuple[str, str]] = []


def canon(v) -> str:
    """A text that differs whenever a bit, a type, a shape or a key order does."""
    if isinstance(v, np.ndarray):
        return f"nd({v.dtype.str},{v.shape},{v.flags.c_contiguous},{v.tobytes().hex()})"
    if isinstance(v, float):
        return f"f({v.hex()})"
    if isinstance(v, dict):
        return "{" + ",".join(f"{k!r}:{canon(x)}" for k, x in v.items() if k not in ("seconds", "wall_seconds")) + "}"
    if isinstance(v, (list, tuple)):
        return type(v).__name__ + "[" + ",".join(canon(x) for x in v) + "]"
    return f"{type(v).__name__}({v!r})"


def record(name: str, call) -> object:
    try:
        v = call()
        text = canon(v)
    except Exception as e:  # noqa: BLE001 - the error is the output
        v = None
        text = f"raise {type(e).__module__}.{type(e).__qualname__}: {e}"
    ENTRIES.append((name, hashlib.sha256(text.encode()).hexdigest()))
    return v


def surface() -> None:
    record("module.doc", lambda: _core.__doc__)
    record("module.all", lambda: [n for n in _core.__all__ if n not in ADDED])
    record("module.dir", lambda: [n for n in dir(_core) if n not in ADDED and n != "__builtins__"
                                  and n not in ("__file__", "__spec__", "__loader__", "__cached__")])
    for owner, obj in (("module", _core), ("Problem", _core.Problem)):
        for n in sorted(vars(obj)):
            if n.startswith("__") or n in ADDED:
                continue
            a = vars(obj)[n]
            record(f"surface.{owner}.{n}", lambda a=a: [type(a).__name__, getattr(a, "__doc__", None),
                                                        getattr(a, "__text_signature__", None)])
    record("Problem.doc", lambda: [_core.Problem.__doc__, _core.Problem.__module__, _core.Problem.__qualname__])
    for n in ("CoreError", "UnsupportedError", "InvalidError", "SolveFailedError", "InputError"):
        c = getattr(_core, n)
        record(f"exception.{n}", lambda c=c: [c.__module__, c.__qualname__, c.__doc__,
                                               [b.__name__ for b in c.__mro__]])


def module_functions() -> None:
    for n in ("default_options", "method_names", "optimizer_names", "jit_enabled", "jit_available"):
        record(n, getattr(_core, n))
    record("__version__", lambda: _core.__version__)
    on = _core.jit_enabled()
    record("set_jit.off", lambda: [_core.set_jit(False), _core.jit_enabled()])
    record("set_jit.on", lambda: [_core.set_jit(True), _core.jit_enabled()])
    _core.set_jit(on)
    values = [1.0986122886681098, 0.0006004452354609654, 2.0]
    for f in ("libm_from_scale", "libm_to_scale"):
        g = getattr(_core, f)
        record(f, lambda g=g: g(values, ["log", "log10", "lin"]))
        record(f + ".exp", lambda g=g: g(values, ["log"] * 3))
        record(f + ".bad_scale", lambda g=g: g(values, ["lin", "ln", "lin"]))
        record(f + ".bad_len", lambda g=g: g(values, ["lin"]))


def problem(tag: str, p, points, good: bool = True) -> None:
    for n in ("json", "n_x", "n_residuals", "n_scale_rows", "n_measurements", "parameter_ids", "parameter_scales",
              "table_ids", "x_nominal", "bounds", "bounds_linear", "nominal_linear", "observable_ids", "state_ids",
              "t0", "experiments", "reference"):
        record(f"{tag}.{n}", lambda n=n: getattr(p, n))
    record(f"{tag}.repr", lambda: repr(p))
    record(f"{tag}.reduce", lambda: [p.__reduce__()[0].__qualname__, p.__reduce__()[1]])
    record(f"{tag}.pickle", lambda: pickle.loads(pickle.dumps(p)).json)
    record(f"{tag}.to_scale", lambda: p.to_scale(p.nominal_linear))
    record(f"{tag}.to_scale.bad", lambda: p.to_scale([1.0] * (p.n_x + 1)))
    optsets = ({}, {"rtol": 1e-8, "atol": 1e-8, "method": "kencarp5"}, {"method": "bdf", "newton_tol": 1e-4})
    for i, x in enumerate(points):
        record(f"{tag}.from_scale.{i}", lambda: p.from_scale(x))
        for j, o in enumerate(optsets):
            k = f"{tag}.{i}.{j}"
            record(f"{k}.residuals", lambda: p.residuals(x, **o))
            record(f"{k}.evaluate", lambda: p.evaluate(x, **o))
            record(f"{k}.jacobian", lambda: p.jacobian(x, **o))
            record(f"{k}.residuals_and_jacobian", lambda: p.residuals_and_jacobian(x, **o))
            record(f"{k}.simulate", lambda: p.simulate(x, **o))
        sel = list(p.state_ids) + list(p.observable_ids)
        record(f"{tag}.{i}.simulate.sel", lambda: p.simulate(x, selections=sel, times=[0.0, 0.25, 0.75]))
        record(f"{tag}.{i}.simulate.exp", lambda: p.simulate(x, experiments=[0]))
        record(f"{tag}.{i}.laplace", lambda: p.laplace(x))
        record(f"{tag}.{i}.laplace.tol", lambda: p.laplace(x, rank_tolerance=1e-4, rtol=1e-10, atol=1e-12))
        record(f"{tag}.{i}.posterior_json", lambda: p.posterior_json(x))
        record(f"{tag}.{i}.posterior_json.cov", lambda: p.posterior_json(
            x, opid="o", sid="s", covariance=np.eye(p.n_x) * 0.01))
        record(f"{tag}.{i}.fit_start", lambda: p.fit_start(x))
        record(f"{tag}.{i}.fit_start.held", lambda: p.fit_start(x, held=[p.n_x - 1], max_nfev=20))
    record(f"{tag}.simulate.default", lambda: p.simulate())
    if good:
        starts = np.array([p.x_nominal, *points])
        record(f"{tag}.fit", lambda: p.fit(starts, threads=2))
        record(f"{tag}.fit.all_cores", lambda: p.fit(starts, threads=0, ftol=1e-12, xtol=1e-12, gtol=1e-12))
        for o in _core.optimizer_names():
            record(f"{tag}.fit.{o}", lambda o=o: p.fit(starts[:2], optimizer=o, max_iter=30, max_nfev=50))
        record(f"{tag}.fit.options", lambda: p.fit(
            starts[:2], ptrf_structure="dense", ptrf_secant=2, ptrf_tr_solver="lsmr", rtol=1e-9, atol=1e-11,
            method="bdf", max_steps=100000, newton_tol=1e-4, max_iter=50))
    x = points[0]
    n = p.n_x
    errors = {
        "short": lambda: p.residuals(x[:-1]),
        "nan": lambda: p.jacobian([float("nan")] * n),
        "complex": lambda: p.residuals(np.asarray(x, dtype=complex)),
        "string": lambda: p.residuals(["a"] * n),
        "masked": lambda: p.residuals(np.ma.array(x)),
        "masked_nested": lambda: p.fit([np.ma.array(x)]),
        "ndim": lambda: p.residuals(np.atleast_2d(x)),
        "ndim2": lambda: p.fit(x),
        "method": lambda: p.residuals(x, method="rk99"),
        "newton_tol": lambda: p.residuals(x, newton_tol=0.0),
        "rtol": lambda: p.residuals(x, rtol=0.0),
        "max_steps": lambda: p.evaluate(x, max_steps=2),
        "radau": lambda: p.jacobian(x, method="radau"),
        "selection": lambda: p.simulate(x, selections=["Z"]),
        "selection_str": lambda: p.simulate(x, selections="A"),
        "times_nan": lambda: p.simulate(x, times=[0.0, float("nan")]),
        "times_order": lambda: p.simulate(x, times=[2.0, 1.0]),
        "experiment": lambda: p.simulate(x, experiments=[99]),
        "optimizer": lambda: p.fit([x], optimizer="newton"),
        "structure": lambda: p.fit([x], ptrf_structure="x"),
        "tr_solver": lambda: p.fit([x], ptrf_tr_solver="x"),
        "ftol": lambda: p.fit([x], ftol=-1.0),
        "no_starts": lambda: p.fit(np.empty((0, n))),
        "start_len": lambda: p.fit([x[:-1]]),
        "failed_start": lambda: p.fit([x], max_steps=2),
        "held_range": lambda: p.fit_start(x, held=[99]),
        "held_twice": lambda: p.fit_start(x, held=[0, 0]),
        "cov_shape": lambda: p.posterior_json(x, covariance=np.eye(n + 1)),
        "cov_nan": lambda: p.posterior_json(x, covariance=np.full((n, n), np.nan)),
        "positional": lambda: p.residuals(x, 1e-8),
        "keyword": lambda: p.residuals(x, nope=1),
    }
    for name, call in errors.items():
        record(f"{tag}.error.{name}", call)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", type=Path, help="write one `name hash` line per entry")
    args = ap.parse_args()

    surface()
    module_functions()

    base = _core.Problem.from_json(json.dumps(decay_document()))
    (tr,) = base.simulate(x_of(**TRUE), selections=["oa", "ob"], rtol=1e-12, atol=1e-14)
    at = dict(zip(tr["times"].tolist(), tr["values"].tolist()))
    values = []
    for i, t in enumerate(TIMES):
        e = 0.01 * np.sin(i * 1.7)
        values += [at[t][0] + e, at[t][1] * (1.0 + 2.0 * e)]
    decay = decay_document([float(v) for v in values])
    decay = mutated(decay, reference={"data_cost": 1.5, "note": "invented"})
    problem("decay", _core.Problem.from_json(json.dumps(decay)),
            [x_of(0.6, 0.4, 1.8), x_of(1.3, 0.2, 2.6)])
    problem("conditions", _core.Problem.from_json(json.dumps(conditions_document())),
            [np.log([KIN, K]), np.log([0.7, 0.3])])
    problem("blowup", _core.Problem.from_json(json.dumps(blowup_document())),
            [np.array([0.1, 0.0]), np.array([5.0, 0.0])], good=False)

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "decay.problem.json"
        f.write_text(json.dumps(decay))
        record("from_file", lambda: _core.Problem.from_file(f).json)
        record("from_file.str", lambda: _core.Problem.from_file(str(f)).json)
        # the message holds the temporary path: hash the type only
        record("from_file.missing", lambda: _raised(lambda: _core.Problem.from_file(Path(tmp) / "nope.json")))
        record("from_file.directory", lambda: _raised(lambda: _core.Problem.from_file(tmp)))
    record("from_json.empty", lambda: _core.Problem.from_json("{}"))
    record("from_json.format", lambda: _core.Problem.from_json(json.dumps(mutated(decay, format="other/1"))))
    noise = mutated(decay)
    noise["model"]["observables"][0]["distribution"] = "laplace"
    record("from_json.unsupported", lambda: _core.Problem.from_json(json.dumps(noise)))

    if args.dump:
        args.dump.write_text("".join(f"{n} {h}\n" for n, h in ENTRIES))
    total = hashlib.sha256("".join(f"{n} {h}\n" for n, h in ENTRIES).encode()).hexdigest()
    print(f"entries {len(ENTRIES)}")
    print(f"sha256 {total}")


def _raised(call) -> str:
    try:
        call()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__
    return "no error"


if __name__ == "__main__":
    main()
