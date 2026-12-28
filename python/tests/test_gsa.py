"""``phoskintime_core.gsa`` (docs/PHOSKINTIME_REPLACEMENT.md B8). Invented functions and models only: indices of
functions whose values are known, parity with SALib on identical designs, outputs and resamples (where SALib is
installed; a test reference only), the metric against NumPy, and the same bits through ``Model.scan`` for any lanes
and threads.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import hexes
from phoskintime_core import Model, gsa
from test_scan import NAMES, TIMES, model_document

ISHIGAMI_S1 = [0.3139, 0.4424, 0.0]
ISHIGAMI_ST = [0.5576, 0.4424, 0.2437]


def ishigami(x: np.ndarray) -> np.ndarray:
    u = np.pi * (2.0 * x - 1.0)
    return np.sin(u[:, 0]) + 7.0 * np.sin(u[:, 1]) ** 2 + 0.1 * u[:, 2] ** 4 * np.sin(u[:, 0])


def close(got, want, tol=1e-9):
    got, want = np.asarray(got, float), np.asarray(want, float)
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    assert np.all(np.abs(got[ok] - want[ok]) <= tol * max(1.0, float(np.abs(want[ok]).max(initial=0.0))))


def test_sobol_and_fast_of_ishigami():
    x = gsa.saltelli(3, 2048, seed=1)
    r = gsa.sobol_indices(ishigami(x), 3, seed=2)
    np.testing.assert_allclose(r["S1"], ISHIGAMI_S1, atol=0.02)
    np.testing.assert_allclose(r["ST"], ISHIGAMI_ST, atol=0.02)
    x = gsa.fast(3, 2049, seed=1)
    r = gsa.fast_indices(ishigami(x), 3, resamples=20)
    np.testing.assert_allclose(r["S1"], ISHIGAMI_S1, atol=0.03)
    np.testing.assert_allclose(r["ST"], ISHIGAMI_ST, atol=0.05)


def test_morris_of_a_linear_function_and_elements():
    x = gsa.morris_sample(3, 8, seed=4)
    y = np.stack([3 * x[:, 0] - x[:, 1], 2 * x[:, 2]], axis=1).reshape(len(x), 1, 2)
    r = gsa.morris_effects(x, y)
    assert r["mu"].shape == (3, 1, 2)
    close(r["mu"][:, 0, 0], [3, -1, 0], 1e-12)
    close(r["mu_star"][:, 0, 1], [0, 0, 2], 1e-12)
    table = gsa.morris_table(gsa.morris_effects(x, y[:, 0, 0]), ["a", "b", "c"])
    assert table["Parameter"] == ["a", "b", "c"]


def test_seeds_give_the_same_bits():
    for f in (lambda s: gsa.morris_sample(4, 6, seed=s), lambda s: gsa.saltelli(4, 16, seed=s),
              lambda s: gsa.fast(4, 65, seed=s), lambda s: gsa.lhs(4, 16, seed=s),
              lambda s: gsa.random(4, 16, seed=s),
              lambda s: gsa.morris_sample(4, 5, seed=s, local_optimization=True, candidates=12)):
        assert hexes(f(3)) == hexes(f(3))
        assert hexes(f(3)) != hexes(f(4))
    assert hexes(gsa.morris_sample(3, 4, local_optimization=True)) == hexes(gsa.morris_sample(3, 4))
    with pytest.raises(ValueError):
        gsa.morris_sample(3, 4, candidates=8)


def test_local_design_and_population():
    ref = [2.0, 0.5]
    x = gsa.local_design(ref, 0.1)
    r = gsa.local_indices(x[:, 0] ** 2 * x[:, 1], x, 0.1)
    np.testing.assert_allclose(r["normalized"], [2.0, 1.0], rtol=1e-12)
    np.testing.assert_allclose(r["raw"], [2.0, 4.0], rtol=1e-12)
    clamped = gsa.local_design(ref, 0.1, upper=[2.1, 1.0])
    r = gsa.local_indices(clamped[:, 0], clamped, 0.1)
    np.testing.assert_allclose(r["raw"], [1.0, 0.0], rtol=1e-12)
    pop = gsa.population(lambda u: [u[0], u[0] + u[1]], 2, 5, seed=1, method="lhs")
    assert pop.shape == (5, 2)


def test_metric_and_fold_change():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(4, 7))
    v[1, 2] = np.nan
    v[3] = np.nan
    want = {"total_signal": np.sum, "absolute_total_signal": lambda a: np.sum(np.abs(a)), "mean": np.mean,
            "absolute_mean": lambda a: np.mean(np.abs(a)), "variance": np.var, "l2_norm": np.linalg.norm,
            "max_abs": lambda a: np.max(np.abs(a))}
    for name, f in want.items():
        got = gsa.scalar_metric(v, name)
        assert hexes(got[:3]) == hexes([f(r[np.isfinite(r)]) for r in v[:3]])
        assert np.isnan(got[3])
    assert gsa.scalar_metric([[np.inf, np.nan]], "mean")[0] == 0.0
    with pytest.raises(ValueError):
        gsa.scalar_metric(v, "median")
    values = np.arange(1.0, 25.0).reshape(2, 4, 3)
    got = gsa.fold_change(values, [([[0, 1], [2]], [1, 3], 0), ([[2]], [2], None)])
    total = values[:, :, :2].sum(axis=2)
    want = np.concatenate([total[:, [1, 3]] / total[:, [0]], values[:, [1, 3], 2] / values[:, [0], 2],
                           values[:, [2], 2]], axis=1)
    assert hexes(got) == hexes(want)


def test_through_scan_same_bits_for_lanes_and_threads():
    model = Model.from_json(json.dumps(model_document()))
    x = gsa.morris_sample(2, 6, seed=2)
    box = gsa.to_box(x, [0.2, 0.3], [1.0, 2.0], log=True)
    got = []
    for lanes in (1, 4, 8):
        for threads in (1, 4):
            r = model.scan(box, NAMES[:2], TIMES, lanes=lanes, threads=threads, step_control="per_lane")
            y = gsa.scalar_metric(r["values"])
            eff = gsa.morris_effects(x, y, seed=5)
            got.append(hexes(r["values"]) + hexes(y) + [h for v in eff.values() for h in hexes(v)])
    assert all(g == got[0] for g in got)


def test_parity_with_salib_on_the_same_numbers():
    pytest.importorskip("SALib")
    import math
    import warnings

    from SALib.analyze import fast as afast
    from SALib.analyze import morris as amorris
    from SALib.analyze import sobol as asobol
    from SALib.sample import fast_sampler, sobol
    from SALib.sample.morris.local import LocalOptimisation

    d = 3
    problem = {"num_vars": d, "names": ["a", "b", "c"], "bounds": [[0.0, 1.0]] * d}
    seed, resamples = 11, 50

    x = gsa.saltelli(d, 64, second_order=True)
    assert hexes(x) == hexes(sobol.sample(problem, 64, calc_second_order=True, scramble=False))
    y = ishigami(x)
    ref = asobol.analyze(problem, y, calc_second_order=True, num_resamples=resamples, seed=seed)
    idx = np.random.default_rng(seed).integers(64, size=(64, resamples)).T
    got = gsa.sobol_indices(y, d, second_order=True, resamples=idx)
    for k in ("S1", "S1_conf", "ST", "ST_conf", "S2", "S2_conf"):
        close(got[k], ref[k])

    rng = np.random.default_rng(seed)
    phases = [2 * math.pi * rng.random() for _ in range(d)]
    x = gsa.fast(d, 129, phases=phases)
    np.testing.assert_allclose(x, fast_sampler.sample(problem, 129, seed=seed), atol=1e-12)
    y = ishigami(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = afast.analyze(problem, y, num_resamples=resamples, seed=seed)
    np.random.seed(seed)
    starts = np.array([[np.random.randint(0, 129) for _ in range(resamples)] for _ in range(d)])
    got = gsa.fast_indices(y, d, resamples=starts)
    for k in ("S1", "S1_conf", "ST", "ST_conf"):
        close(got[k], ref[k], 1e-8)

    for groups in (None, [0, 1, 0]):
        x = gsa.morris_sample(d, 12, levels=4, seed=seed, groups=groups)
        y = ishigami(x)
        p = dict(problem) if groups is None else {**problem, "groups": ["g0", "g1", "g0"]}
        ref = amorris.analyze(p, x, y, num_levels=4, num_resamples=resamples, seed=seed)
        rng = np.random.default_rng(seed)
        idx = np.array([rng.integers(12, size=(resamples, 12)) for _ in range(d)])
        got = gsa.morris_effects(x, y, resamples=idx, groups=groups)
        for k in ("mu", "mu_star", "sigma", "mu_star_conf"):
            close(got[k], np.ma.filled(np.ma.asarray(ref[k], dtype=float), np.nan))

    cube = gsa.morris_sample(d, 10, levels=8, seed=3)
    want = LocalOptimisation().find_local_maximum(cube, 10, d, 4)
    assert gsa.morris_select(cube, 4) == [int(i) for i in want]
