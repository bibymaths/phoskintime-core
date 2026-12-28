"""B7 (ACCEPTANCE.md "B7 Laplace, empirical Bayes, batched density"), on invented problems:

- E: ``Problem.log_density(xs)`` is ``-evaluate(x)["nll"]`` of each row alone, bit for bit, for lanes 1, 2, 4, 8 and
  thread counts 1..4, row counts not a multiple of the width, pre-equilibrated experiments; a failing row is -inf and
  leaves the others; outside the bounds -inf; ``value="cost"``; progress and cancel; the ``LogDensity`` wrapper.
- N: ``Problem.laplace(x, noise="exact")`` for noise that varies with x within 1e-4 relative of the independent
  NumPy implementation (``gates/b7_independent.py``: Richardson-extrapolated central differences of σ(x) and the
  residuals), and multivariate-normal prior cases within 1e-6 relative of it.
"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np
import pytest

from conftest import ROOT, blowup_document, conditions_document, hexes
from phoskintime_core import _core
from phoskintime_core.posterior import LogDensity

sys.path.insert(0, str(ROOT / "gates"))
import b7_independent as ind  # noqa: E402

#: the independent implementation's simulation (tight: its differences need the forward run's accuracy)
TIGHT = dict(rtol=1e-12, atol=1e-14)


def problem(doc: dict) -> _core.Problem:
    return _core.Problem.from_json(json.dumps(doc))


def alone(p, xs, **sim) -> list[str]:
    """-nll of evaluate of each row alone, -inf where it fails or is not finite"""
    out = []
    for x in xs:
        try:
            v = -p.evaluate(x, **sim)["nll"]
        except _core.SolveFailedError:
            v = -np.inf
        out.append(v if np.isfinite(v) else -np.inf)
    return hexes(out)


def rows(lo, hi, n, seed=3):
    u = np.random.default_rng(seed).random((n, len(lo)))
    return np.asarray(lo) + u * (np.asarray(hi) - np.asarray(lo))


@pytest.mark.parametrize("which", ["blowup", "conditions"])
def test_log_density_is_evaluate_of_each_row_alone(which):
    if which == "blowup":
        p = problem(blowup_document())
        xs = rows([0.05, -0.5], [1.2, 0.5], 21)  # k1 above 0.5: the c_bad experiment fails
    else:
        p = problem(conditions_document())
        xs = rows([np.log(0.05)] * 2, [np.log(5.0)] * 2, 21)  # lanes 0: batches of 8 up to 2 threads, the rest alone
    want = alone(p, xs)
    if which == "blowup":
        assert 2 <= want.count(hexes([-np.inf])[0]) <= 19
    for lanes in (0, 1, 2, 4, 8):
        for threads in (1, 2, 3, 4):
            assert hexes(p.log_density(xs, lanes=lanes, threads=threads, step_control="per_lane")) == want, (lanes, threads)
    for n in (1, 3, 9):  # fewer rows than lanes, a partial last batch
        assert hexes(p.log_density(xs[:n], lanes=8, threads=2, step_control="per_lane")) == want[:n]
    perm = np.random.default_rng(1).permutation(len(xs))  # another batch composition: the same values
    assert hexes(p.log_density(xs[perm], lanes=4, threads=3, step_control="per_lane")) == [want[i] for i in perm]


def test_log_density_bounds_value_and_options():
    p = problem(blowup_document())
    xs = np.array([[0.2, 0.0], [0.0, 0.0], [0.2, 1.5], [np.nan, 0.0], [0.3, -0.1]])
    got = p.log_density(xs, lanes=4, threads=2, step_control="per_lane")
    assert hexes(got[[0, 4]]) == alone(p, xs[[0, 4]])
    assert np.all(got[1:4] == -np.inf)
    off = p.log_density(xs, bounds=False, lanes=2, step_control="per_lane")
    assert hexes(off[[1, 2]]) == alone(p, xs[[1, 2]]) and off[3] == -np.inf
    cost = p.log_density(xs[[0, 4]], value="cost", step_control="per_lane")
    assert hexes(cost) == hexes([-p.evaluate(x)["cost"] for x in xs[[0, 4]]])
    sim = dict(rtol=1e-10, atol=1e-12, method="sdirk4")
    assert hexes(p.log_density(xs[[0, 4]], step_control="per_lane", **sim)) == alone(p, xs[[0, 4]], **sim)
    # shared step control: a batch's lanes share the worst lane's steps, the values differ at the solver's error
    shared = p.log_density(xs[[0, 4]], step_control="shared", lanes=2)
    np.testing.assert_allclose(shared, p.log_density(xs[[0, 4]], step_control="per_lane"), rtol=1e-4)
    assert hexes(p.log_density(xs[[0, 4]], lanes=2)) == hexes(shared)  # shared is the default
    assert p.log_density(np.empty((0, 2))).shape == (0,)
    for kw, err in ((dict(lanes=3), _core.InputError), (dict(value="posterior"), _core.InputError),
                    (dict(step_control="worst"), _core.InputError), (dict(method="euler2"), _core.InputError)):
        with pytest.raises(err):
            p.log_density(xs, **kw)
    with pytest.raises(_core.InputError, match="point 0 has 3 values"):
        p.log_density(np.zeros((2, 3)))
    with pytest.raises(TypeError):
        p.log_density(np.zeros(2))  # one point is a row of a 2-D array (LogDensity takes 1-D)


def test_log_density_progress_and_cancel():
    p = problem(conditions_document())
    xs = rows([np.log(0.1)] * 2, [np.log(3.0)] * 2, 10)
    seen = []
    got = p.log_density(xs, lanes=4, threads=3, step_control="per_lane", progress=lambda d, t: seen.append((d, t)))
    assert hexes(got) == alone(p, xs)
    assert len(seen) == 3 and seen[-1] == (10, 10) and all(a[0] < b[0] for a, b in zip(seen, seen[1:]))
    with pytest.raises(_core.Cancelled):
        p.log_density(xs, lanes=2, threads=2, cancel=lambda: True)
    flag = []

    def stop_after_one():
        flag.append(1)
        return len(flag) > 1

    with pytest.raises(_core.Cancelled):
        p.log_density(xs, lanes=2, threads=1, cancel=stop_after_one)

    def boom(d, t):
        raise KeyError("progress")

    with pytest.raises(KeyError):
        p.log_density(xs, progress=boom)
    with pytest.raises(TypeError):
        p.log_density(xs, cancel=3)


def test_log_density_wrapper_for_samplers():
    p = problem(blowup_document())
    f = LogDensity(p, threads=2, lanes=4, step_control="per_lane")
    xs = rows([0.05, -0.5], [1.2, 0.5], 6)
    assert hexes(f(xs)) == alone(p, xs)
    assert isinstance(f(xs[0]), float) and hexes([f(xs[0])]) == alone(p, xs[:1])
    g = pickle.loads(pickle.dumps(f))
    assert hexes(g(xs)) == alone(p, xs) and g.options == f.options
    with pytest.raises(TypeError):
        LogDensity(p, thread=2)  # a misspelt option raises at once
    with pytest.raises(_core.InputError):
        LogDensity(p, value="posterior")


@pytest.mark.parametrize("case", range(3))
def test_laplace_of_noise_that_varies_against_the_independent_implementation(case):
    name, doc, x = ind.noise_problems(_core)[case]
    p = problem(doc)
    assert p.n_scale_rows > 0, name
    lap = p.laplace(x, **TIGHT)
    ref = ind.laplace_reference(p, doc, x, TIGHT)
    c = ind.compare(lap["covariance"], ref["covariance"], 1e-4)
    assert c["n_fail"] == 0, (name, c)
    assert lap["rank"] == p.n_x and lap["n_negative"] == 0
    # noise="mean": the variance's term left out. A parameter of the noise alone (ls, sb) then has no information
    # of its own, so its precision can be singular: the Fisher matrices are compared, on the exact one's scale
    mean = p.laplace(x, noise="mean", **TIGHT)
    f_m = ind.fisher_reference(p, x, TIGHT, variance=False)
    scale = np.sqrt(np.outer(np.diag(ref["fisher"]), np.diag(ref["fisher"])))
    assert np.all(np.abs(np.asarray(mean["fisher"]) - f_m) <= 1e-6 * scale), name
    assert not np.allclose(mean["fisher"], lap["fisher"])
    with pytest.raises(_core.InputError, match="noise must be"):
        p.laplace(x, noise="gauss_newton")
    doc_json = p.posterior_json(x, **TIGHT)  # the document's covariance: the core's, symmetrised
    np.testing.assert_allclose(np.asarray(doc_json["covariance"]), lap["covariance"], rtol=1e-14, atol=0)


def test_noise_parameters_have_no_information_with_the_mean_parameters():
    # σ = exp(ls), σ = sb: the expected information of a normal has no cross term of mean and variance, so the
    # core's entries between them are exactly 0; the independent implementation's are its rounding, and the others
    # agree as above
    name, doc, x = ind.noise_problems(_core, structural_zeros=True)[0]
    p = problem(doc)
    lap = p.laplace(x, **TIGHT)
    ref = ind.laplace_reference(p, doc, x, TIGHT)
    ids = list(p.parameter_ids)
    noise = [ids.index("ls"), ids.index("sb")]
    mean = [j for j in range(p.n_x) if j not in noise]
    f = np.asarray(lap["fisher"])
    assert np.all(f[np.ix_(mean, noise)] == 0.0) and np.all(f[np.ix_(noise, mean)] == 0.0)
    scale = np.sqrt(np.outer(np.diag(ref["fisher"]), np.diag(ref["fisher"])))
    assert np.all(np.abs(ref["fisher"][np.ix_(mean, noise)]) <= 1e-9 * scale[np.ix_(mean, noise)])
    # ls (oa's noise) and sb (ob's) are decoupled from each other too: of their block, the diagonal
    cov = np.asarray(lap["covariance"])
    c = ind.compare(cov[np.ix_(mean, mean)], ref["covariance"][np.ix_(mean, mean)], 1e-4)
    assert c["n_fail"] == 0, (name, c)
    c = ind.compare(np.diag(cov)[noise], np.diag(ref["covariance"])[noise], 1e-4)
    assert c["n_fail"] == 0, (name, c)


@pytest.mark.parametrize("case", range(4))
def test_laplace_of_multivariate_normal_priors_against_the_independent_implementation(case):
    name, doc, x = ind.mvn_problems(_core)[case]
    p = problem(doc)
    assert p.n_scale_rows == 0, name
    lap = p.laplace(x, **TIGHT)
    ref = ind.laplace_reference(p, doc, x, TIGHT)
    c = ind.compare(lap["covariance"], ref["covariance"], 1e-6)
    assert c["n_fail"] == 0, (name, c)
    # the prior's Hessian alone (the document's formulas) against the core's precision minus its Fisher matrix
    h = np.asarray(lap["precision"]) - np.asarray(lap["fisher"])
    c = ind.compare(h, ind.prior_hessian(doc, x), 1e-12)
    assert c["n_fail"] == 0, (name, "prior Hessian", c)
    # without varying noise both options are the same bits
    assert hexes(p.laplace(x, noise="mean", **TIGHT)["covariance"]) == hexes(lap["covariance"])
