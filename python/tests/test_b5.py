"""``Problem.from_petab``, the robust losses of ``fit`` and ``Problem.start_values`` on invented problems
(nothing from data/)."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phoskintime_core import _core
from conftest import decay_document, x_of


def test_from_petab_refusals(tmp_path):
    with pytest.raises(FileNotFoundError):
        _core.Problem.from_petab(tmp_path / "none" / "problem.yaml")
    (tmp_path / "other.yaml").write_text("")
    with pytest.raises(_core.InputError, match="problem.yaml or the folder"):
        _core.Problem.from_petab(tmp_path / "other.yaml")


def test_from_petab_equals_the_exporter(tmp_path):
    pytest.importorskip("libsbml")
    from phoskintime_core.petab_import import from_petab
    from test_petab_import import measurements, write

    d = write(tmp_path / "p", measurements())
    py = json.dumps(from_petab(str(d)))
    try:
        ref = _core.Problem.from_json(py)
    except _core.CoreError as e:
        with pytest.raises(type(e)):
            _core.Problem.from_petab(d)
        return
    for given in (d, d / "problem.yaml", f"{d}/./problem.yaml"):
        p = _core.Problem.from_petab(given)
        assert p.json == py
        assert p.evaluate(p.x_nominal)["cost"].hex() == ref.evaluate(ref.x_nominal)["cost"].hex()


def rho(kind, z):
    return {"soft_l1": 2 * (np.sqrt(1 + z) - 1), "huber": np.where(z <= 1, z, 2 * np.sqrt(z) - 1),
            "cauchy": np.log1p(z), "arctan": np.arctan(z)}[kind]


@pytest.mark.parametrize("kind", ["soft_l1", "huber", "cauchy", "arctan"])
def test_fit_with_a_robust_loss(decay, kind):
    n = decay.n_measurements
    for f_scale in (0.3, 2.0):
        out = decay.fit([x_of(0.6, 0.4, 1.8)], loss=kind, loss_scale=f_scale)
        assert (out["options"]["loss"], out["options"]["loss_scale"]) == (kind, f_scale)
        s = out["starts"][0]
        r = decay.evaluate(s["x"])["residuals"]
        data = 0.5 * f_scale**2 * rho(kind, (r[:n] / f_scale) ** 2).sum()
        assert math.isclose(s["data_cost"], data, rel_tol=1e-12)
        # the priors' rows keep the linear loss
        assert math.isclose(s["cost"], data + 0.5 * (r[n:] ** 2).sum(), rel_tol=1e-12)
        one = decay.fit_start(x_of(0.6, 0.4, 1.8), loss=kind, loss_scale=f_scale)
        assert one["x"].tobytes() == s["x"].tobytes()


def test_linear_loss_is_the_default(decay):
    starts = [x_of(0.6, 0.4, 1.8)]
    a, b = decay.fit(starts)["starts"][0], decay.fit(starts, loss="linear", loss_scale=3.0)["starts"][0]
    assert a["x"].tobytes() == b["x"].tobytes() and a["cost"].hex() == b["cost"].hex()


def test_loss_refusals(decay):
    starts = [decay.x_nominal]
    for kw, text in (({"loss": "l1"}, "unknown loss"), ({"loss": "cauchy", "loss_scale": 0.0}, "loss_scale"),
                     ({"loss": "cauchy", "optimizer": "trf"}, "ptrf"),
                     ({"loss": "cauchy", "ptrf_secant": 2}, "ptrf")):
        with pytest.raises(_core.InputError, match=text):
            decay.fit(starts, **kw)


def test_start_values(decay):
    lo, hi = decay.bounds
    for sampling in ("loguniform_lhs", "loguniform", "uniform_lhs", "uniform"):
        a = decay.start_values(50, sampling=sampling, seed=11)
        assert a.shape == (50, 3) and a.tobytes() == decay.start_values(50, sampling=sampling, seed=11).tobytes()
        assert (a >= lo).all() and (a <= hi).all()
        if sampling.endswith("lhs"):
            # one point per stratum of each dimension's scale: x for a log design of a log parameter, else linear
            values = np.array([decay.from_scale(row) for row in a])
            low, high = decay.bounds_linear
            for j, scale in enumerate(decay.parameter_scales):
                if sampling.startswith("log") and scale != "lin":
                    u = (a[:, j] - lo[j]) / (hi[j] - lo[j])
                else:
                    u = (values[:, j] - low[j]) / (high[j] - low[j])
                assert sorted((u * 50).astype(int).tolist()) == list(range(50)), (sampling, j)
    assert decay.start_values(2, sampling="start").tolist() == [decay.x_nominal.tolist()] * 2
    assert decay.start_values(4).tobytes() == decay.start_values(4, sampling="LOGUNIFORM_LHS", seed=0).tobytes()
    assert decay.start_values(0).shape == (0, 3)
    with pytest.raises(_core.InputError, match="unknown sampling"):
        decay.start_values(2, sampling="sobol")
