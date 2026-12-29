"""B4 (docs/PHOSKINTIME_REPLACEMENT.md): ``Model.sensitivities``, ``Model.design_rows``, ``Problem.laplace_draws``,
``phoskintime_core.delta_band`` and ``percentile_band``. Invented models only: the chain A -> B of ``test_model``
(closed forms of the states and their derivatives) and the decay problem of ``conftest``.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import phoskintime_core
from conftest import x_of
from phoskintime_core import Model
from test_model import A0, K1, K2, chain_document, exact

TIMES = [0.0, 0.25, 1.0, 2.5, 4.0, 9.0]
TIGHT = {"rtol": 1e-11, "atol": 1e-13}


@pytest.fixture(scope="module")
def chain() -> Model:
    return Model.from_json(json.dumps(chain_document()))


def d_exact(t: float, k1: float = K1, k2: float = K2, a0: float = A0, b0: float = 0.1) -> dict:
    """d(A, B)/d(k1, k2, a0) at t, closed form."""
    ea, eb = math.exp(-k1 * t), math.exp(-k2 * t)
    g = k1 / (k2 - k1)
    dg_dk1 = k2 / (k2 - k1) ** 2
    dg_dk2 = -k1 / (k2 - k1) ** 2
    return {
        ("A", "k1"): -t * a0 * ea, ("A", "k2"): 0.0, ("A", "a0"): ea,
        ("B", "k1"): a0 * (dg_dk1 * (ea - eb) + g * (-t * ea)),
        ("B", "k2"): -t * b0 * eb + a0 * (dg_dk2 * (ea - eb) + g * (t * eb)),
        ("B", "a0"): g * (ea - eb),
    }


def central(f, theta: dict, names, h=1e-5, log=False) -> np.ndarray:
    cols = []
    for n in names:
        up, dn = dict(theta), dict(theta)
        if log:
            up[n] = theta[n] * math.exp(h)
            dn[n] = theta[n] * math.exp(-h)
            step = 2 * h
        else:
            up[n] = theta[n] + h * theta[n]
            dn[n] = theta[n] - h * theta[n]
            step = 2 * h * theta[n]
        cols.append((np.asarray(f(up)) - np.asarray(f(dn))) / step)
    return np.stack(cols, axis=-1)


def test_sensitivities_closed_form(chain):
    pars = ["k1", "k2", "a0"]
    for method in ("KenCarp5", "SDIRK4", "Tsit5"):
        for lanes in (1, 2, 4, 8):
            y, jac = chain.sensitivities(TIMES, pars, method=method, lanes=lanes, **TIGHT)
            assert y.shape == (len(TIMES), 2) and jac.shape == (len(TIMES), 2, 3)
            for i, t in enumerate(TIMES):
                d = d_exact(t)
                for s, sid in enumerate(["A", "B"]):
                    for k, p in enumerate(pars):
                        assert jac[i, s, k] == pytest.approx(d[(sid, p)], rel=1e-7, abs=1e-9), (method, t, sid, p)


def test_values_are_simulate_bits(chain):
    ch = [(1.0, {"k1": 1.4})]
    for kw in ({}, {"changes": ch}, {"y0": [1.5, 0.3]}, {"changes": ch, "y0": [1.5, 0.3], "t0": 0.0},
               {"constants": {"k2": 0.5}, "selections": ["B", "total", "A"]}):
        y, _ = chain.sensitivities(TIMES, ["k1", "k2"], **kw)
        ref = chain.simulate(TIMES, **kw)
        assert y.tobytes() == ref.tobytes(), kw


def test_log_parameters_and_lanes_agree(chain):
    _, j = chain.sensitivities(TIMES, ["k1", "k2"], lanes=4)
    _, jl = chain.sensitivities(TIMES, ["k1", "k2"], lanes=1, log_parameters=True)
    np.testing.assert_allclose(jl, j * np.array([K1, K2]), rtol=1e-12, atol=0)


def test_timed_change_holds_the_changed_parameter(chain):
    """k1 set to 1.4 at t = 1: after it, A = A(1) e^{-1.4 (t - 1)}, so dA/dk1 = -1 * A(t) (only the first second's)."""
    ch = [(1.0, {"k1": 1.4})]
    y, jac = chain.sensitivities(TIMES, ["k1", "a0"], changes=ch, **TIGHT)
    for i, t in enumerate(TIMES):
        a = y[i, 0]
        want = -t * a if t < 1.0 else -1.0 * a
        assert jac[i, 0, 0] == pytest.approx(want, rel=1e-7, abs=1e-12), t
        assert jac[i, 0, 1] == pytest.approx(a / A0, rel=1e-7), t
    # against central differences of simulate with the same change
    fd = central(lambda th: chain.simulate(TIMES, constants=th, changes=ch, **TIGHT),
                 {"k1": K1, "k2": K2, "a0": A0}, ["k1", "k2", "a0"])
    _, j3 = chain.sensitivities(TIMES, ["k1", "k2", "a0"], changes=ch, **TIGHT)
    np.testing.assert_allclose(j3, fd, rtol=1e-6, atol=1e-7)  # dA/dk2 = 0: FD noise ~2e-8


def test_y0_has_zero_start_tangents(chain):
    y, jac = chain.sensitivities(TIMES, ["k1", "a0"], y0=[1.5, 0.3], **TIGHT)
    assert np.all(jac[0] == 0.0)
    # a0 no longer enters: A(0) is given
    assert np.all(jac[:, :, 1] == 0.0)
    for i, t in enumerate(TIMES):
        assert jac[i, 0, 0] == pytest.approx(-t * 1.5 * math.exp(-K1 * t), rel=1e-7, abs=1e-12)


def test_design_rows_fold_change_log_values(chain):
    rows = [("A", 2.5), ("B", 1.0), ("B", 9.0), ("A", 0.25), ("total", 4.0)]
    pars = ["k1", "k2", "a0"]
    th = {"k1": K1, "k2": K2, "a0": A0}

    def values(c, fold, logv, ch=()):
        ts = sorted({t for _, t in rows} | ({fold} if fold is not None else set()))
        sel = ["A", "B", "total"]
        y = chain.simulate(ts, constants=c, changes=list(ch), selections=sel, **TIGHT)
        out = []
        for o, t in rows:
            v = y[ts.index(t), sel.index(o)]
            if fold is not None:
                v = v / y[ts.index(fold), sel.index(o)]
            out.append(math.log(max(v, 1e-12)) if logv else v)
        return np.array(out)

    for fold in (None, 0.0, 1.0):
        for logv in (False, True):
            for ch in ((), [(2.0, {"k2": 0.6})]):
                v, j = chain.design_rows(rows, pars, fold_change=fold, log_values=logv, floor=1e-12, changes=list(ch),
                                         **TIGHT)
                np.testing.assert_allclose(v, values(th, fold, logv, ch), rtol=1e-12, atol=0)
                fd = central(lambda c: values(c, fold, logv, ch), th, pars, log=True)
                np.testing.assert_allclose(j, fd, rtol=1e-6, atol=1e-7)  # structural zeros: FD noise ~3e-9
                _, jlin = chain.design_rows(rows, pars, fold_change=fold, log_values=logv, floor=1e-12,
                                            changes=list(ch), log_parameters=False, **TIGHT)
                np.testing.assert_allclose(jlin * np.array([K1, K2, A0]), j, rtol=1e-12, atol=1e-300)


def test_dependencies_prove_zero_columns(chain):
    """A constant outside ``dependencies`` of the row outputs gives a design-row column of exactly zero."""
    deps = chain.dependencies(["A"])
    assert "k1" in deps and "A" in deps and "k2" not in deps
    _, jac = chain.design_rows([("A", 1.0), ("A", 4.0)], ["k1", "k2"], **TIGHT)
    assert np.all(jac[:, 1] == 0.0) and np.all(jac[:, 0] != 0.0)


def test_design_rows_floor_gives_zero_derivative(chain):
    v, j = chain.design_rows([("A", 9.0)], ["k1"], log_values=True, floor=10.0)
    assert v[0] == math.log(10.0) and j[0, 0] == 0.0


def test_errors(chain):
    with pytest.raises(phoskintime_core._core.InputError, match="unknown parameter"):
        chain.sensitivities(TIMES, ["nope"])
    with pytest.raises(phoskintime_core._core.InputError, match="twice"):
        chain.sensitivities(TIMES, ["k1", "k1"])
    with pytest.raises(phoskintime_core._core.InputError, match="lanes"):
        chain.sensitivities(TIMES, ["k1"], lanes=3)
    with pytest.raises(phoskintime_core._core.UnsupportedError, match="BDF"):
        chain.sensitivities(TIMES, ["k1"], method="BDF", changes=[(1.0, {"k1": 1.0})])
    with pytest.raises(phoskintime_core._core.CoreError):
        chain.sensitivities(TIMES, ["k1"], selections=["r1"])
    bad = json.loads(json.dumps(chain_document()))
    bad["constants"][1]["value"] = -0.2
    m = Model.from_json(json.dumps(bad))
    with pytest.raises(phoskintime_core._core.InputError, match="not positive"):
        m.sensitivities(TIMES, ["k2"], log_parameters=True)


# ------------------------------------------------------------------------------------------------- bands

def test_percentile_band_matches_numpy():
    rng = np.random.default_rng(3)
    curves = rng.normal(size=(37, 11))
    curves[3, 4] = np.nan
    curves[:36, 7] = np.nan  # one finite value left: NaN
    for level in (0.5, 0.9, 0.95):
        lo, mid, hi = phoskintime_core.percentile_band(curves, level=level)
        ref = np.nanpercentile(np.where(np.isfinite(curves), curves, np.nan),
                               [50 * (1 - level), 50, 50 * (1 + level)], axis=0)
        ok = np.isfinite(curves).sum(axis=0) >= 2
        for got, want in zip((lo, mid, hi), ref):
            np.testing.assert_allclose(got[ok], want[ok], rtol=1e-14, atol=0)
            assert np.all(np.isnan(got[~ok]))
    with pytest.raises(phoskintime_core._core.InputError):
        phoskintime_core.percentile_band(curves[:1])


def test_delta_band_formula():
    rng = np.random.default_rng(4)
    y = np.abs(rng.normal(size=9)) + 0.1
    y[2] = -0.5
    jac = rng.normal(size=(9, 4))
    a = rng.normal(size=(4, 4))
    cov = a @ a.T
    z = 1.6448536269514722
    sd = np.sqrt(np.einsum("ik,kl,il->i", jac, cov, jac))
    lo, mid, hi = phoskintime_core.delta_band(y, jac, cov, level=0.9, log_state=False)
    np.testing.assert_allclose(lo, y - z * sd, rtol=1e-13)
    np.testing.assert_allclose(hi, y + z * sd, rtol=1e-13)
    assert mid.tobytes() == y.tobytes()
    lo, _, hi = phoskintime_core.delta_band(y, jac, cov)
    pos = y > 0
    np.testing.assert_allclose(lo[pos], y[pos] * np.exp(-z * sd[pos] / y[pos]), rtol=1e-13)
    np.testing.assert_allclose(lo[~pos], (y - z * sd)[~pos], rtol=1e-13)
    with pytest.raises(phoskintime_core._core.InputError):
        phoskintime_core.delta_band(y, jac, cov[:3, :3])


def test_bands_against_phoskintime():
    bands = pytest.importorskip("phoskintime.networkmodel.sim.bands")
    rng = np.random.default_rng(5)
    curves = rng.lognormal(size=(25, 13))
    for level in (0.68, 0.9):
        for got, want in zip(phoskintime_core.percentile_band(curves, level=level),
                             bands.percentile_band(curves, level=level)):
            np.testing.assert_allclose(got, want, rtol=1e-12)
        y, jac = curves[0], rng.normal(size=(13, 3))
        cov = bands.covariance(rng.normal(size=(10, 3)))
        for log_state in (True, False):
            for got, want in zip(phoskintime_core.delta_band(y, jac, cov, level=level, log_state=log_state),
                                 bands.delta_band(y, jac, cov, level=level, log_state=log_state)):
                np.testing.assert_allclose(got, want, rtol=1e-12)


# ------------------------------------------------------------------------------------------ laplace draws

def test_laplace_draws(decay):
    x = x_of(0.8, 0.3, 2.0)
    a = decay.laplace_draws(x, 400, seed=7)
    b = decay.laplace_draws(x, 400, seed=7)
    assert a["x"].shape == (400, decay.n_x) and a["x"].tobytes() == b["x"].tobytes()
    assert a["tried"] >= 400
    c = decay.laplace_draws(x, 400, seed=8)
    assert c["x"].tobytes() != a["x"].tobytes()
    lo, hi = decay.bounds
    assert np.all(a["x"] >= lo) and np.all(a["x"] <= hi)
    # unbounded: mean and covariance of many draws near the Laplace's (4 standard errors)
    lap = decay.laplace(x)
    u = decay.laplace_draws(x, 4000, seed=1, bounded=False)
    assert u["tried"] == 4000
    sd = np.sqrt(np.diag(lap["covariance"]))
    assert np.all(np.abs(u["x"].mean(axis=0) - x) <= 4 * sd / math.sqrt(4000))
    np.testing.assert_allclose(np.cov(u["x"], rowvar=False), lap["covariance"], rtol=0.15, atol=1e-3 * sd.max() ** 2)
    assert list(a["undetermined"]) == [int(k) for k in np.flatnonzero(lap["undetermined"])]
