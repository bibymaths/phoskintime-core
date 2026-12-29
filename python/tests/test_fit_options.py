"""``max_seconds`` (sbmlsim's ``timeout``) of the compiled module's fits, ``fit_residual`` of the backend and the run
files of ``phoskintime_core.runs``, on the invented decay problem; the comparisons with sbmlsim are
``test_sbmlsim_fit.py``."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from phoskintime_core import _core, runs
from phoskintime_core.backend import Settings, load_core


def test_max_seconds(decay):
    x0 = decay.start_values(2, seed=1)
    free = decay.fit(x0)
    for limit in (float("inf"), 1e9):
        out = decay.fit(x0, max_seconds=limit)
        assert [r["x"].tobytes() for r in out["starts"]] == [r["x"].tobytes() for r in free["starts"]]
    assert "max_seconds" not in free["options"]
    out = decay.fit(x0, max_seconds=0.0)
    assert out["options"]["max_seconds"] == 0.0
    for k, row in enumerate(out["starts"]):
        assert (row["status"], row["converged"], row["residual_evals"]) == ("max_time", False, 1)
        assert row["x"].tobytes() == x0[k].tobytes() and np.isfinite(row["cost"])
    assert not out["optima"]
    assert decay.fit_start(x0[0], max_seconds=0.0)["status"] == "max_time"
    for bad in (-1.0, float("nan")):
        with pytest.raises(_core.InputError, match="max_seconds"):
            decay.fit(x0, max_seconds=bad)


def test_run_files(decay_doc, tmp_path):
    with pytest.raises(_core.UnsupportedError, match="scales='sbmlsim'"):
        runs.problem_records(load_core(decay_doc)[0])  # a PEtab v1 prior has no name in sbmlsim's files
    problem = load_core(decay_doc, scales="sbmlsim")[0]
    out = problem.fit(max_seconds=0.0)
    path = runs.store_run(problem, out["starts"][0], tmp_path, 2, options=out["options"])
    record = json.loads(path.read_text())
    assert path.name == f"{problem.opid}_run_2.json" and record["sid"] == path.stem
    assert list(record) == ["sid", "opid", "parameters", "fits", "trajectories", "units", "settings", "provenance",
                            "optimizer_of", "error_groups"]
    assert record["fits"][0]["message"] == "MaxTime" and record["fits"][0]["success"] is False
    full = problem.fit()
    runs.store_run(problem, full["starts"][0], tmp_path, 0, options=full["options"])
    assert runs.run_indices(tmp_path) == [0, 2] and runs.missing_runs(tmp_path, 4) == [1, 3]
    assert runs.run_indices(tmp_path / "none") == []
    assert runs.read_runs(tmp_path)[0]["fits"][0]["success"] is True
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("objective", ["likelihood", "posterior"])
def test_normalized_residuals_are_the_absolute_ones(decay_doc, objective):
    problem = load_core(decay_doc)[0]
    x = np.asarray(problem.to_scale([p.start_value for p in problem.parameters]))
    out = []
    for residual in ("absolute", "normalized"):
        problem.initialize(dataclasses.replace(Settings(), objective=objective, residual=residual))
        out.append(problem.residuals(x).tobytes())
    assert out[0] == out[1]
    with pytest.raises(ValueError, match="choose the residual 'ABSOLUTE' or 'NORMALIZED'"):
        problem.initialize(dataclasses.replace(Settings(), objective=objective, residual="absolute_to_baseline"))
    with pytest.raises(_core.UnsupportedError, match="unsupported: residual"):
        problem.initialize(dataclasses.replace(Settings(), objective=objective, residual="relative"))
