"""B7 (ACCEPTANCE.md, "B7 Laplace, empirical Bayes, batched density", N): an independent implementation of the
Laplace covariance in NumPy, and the invented problems it is checked on.

The independent implementation (:func:`laplace_reference`) takes from the core only its forward evaluation at a
point (``Problem.evaluate``: the residuals of the measurements and their noise σ, simulated at a tight tolerance)
and the problem document; everything else is its own:

- the derivatives of the residuals r and of σ by central differences, Richardson-extrapolated
  (:func:`richardson`: ``D(h) = (f(x + h) - f(x - h)) / 2h``, ``R(h) = (4 D(h/2) - D(h)) / 3``, h halved from 1e-2,
  at most 16 halvings, until two successive R agree to ``tol`` relative to max(1, max |R|) or their difference
  grows again (the integrator's error then dominates): the R of the smallest difference, which must be below 1e-7,
  else the column did not converge and it raises);
- the Fisher information of the data: per measurement a normal of mean μ = T(h) and standard deviation σ(x),
  ``F = Σ mmᵀ + 2 ℓℓᵀ`` with ``ℓ = σ'/σ`` and ``m = -μ'/σ``, which is ``r' + r ℓ`` for the residual
  ``r = (T(y) - μ) / σ``; a noise that does not vary has ℓ = 0 and gives ``r'r'ᵀ``. ``variance=False`` leaves
  ``2 ℓℓᵀ`` out;
- the Hessian of the priors from the document's formulas (:func:`prior_hessian`): normal priors (on the linear
  value or on the parameter scale) with their scores ``z = (v - μ)/sd``, a multivariate normal of the scores with
  the correlation ``R`` of ``prior_correlation`` (identity without), ``½ zᵀR⁻¹z``, whose Hessian is ``J_zᵀR⁻¹J_z +
  diag(z'' ∘ R⁻¹z)``; uniform priors none;
- the covariance ``inv(F + H)`` (NumPy).

Comparison (:func:`compare`): entry by entry, ``|core - ref| <= tol * |ref|``; the worst fraction is
``max |core - ref| / (tol |ref|)`` (a pass is a worst fraction <= 1). Entries where both are exactly 0 pass.
"""
from __future__ import annotations

import copy
import json
import math
from typing import Any, Callable

import numpy as np

LN10 = math.log(10.0)


def richardson(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, k: int, tol: float = 1e-10,
               h0: float = 1e-2, accept: float = 1e-7) -> np.ndarray:
    """Richardson-extrapolated central difference of ``f`` along x_k (module docs): h halved from ``h0``; the
    estimate of a step is the difference of two successive extrapolations (max norm, relative to max(1, max |R|)).
    It stops at an estimate below ``tol``, or once the estimates grow (the integrator's error then outweighs the
    truncation error) and takes the extrapolation of the smallest estimate; it raises when that is above
    ``accept`` (the column did not converge)."""
    def d(h: float) -> np.ndarray:
        a, b = x.copy(), x.copy()
        a[k] += h
        b[k] -= h
        return (f(a) - f(b)) / (2.0 * h)

    h = h0
    dh = d(h)
    prev, best, best_err = None, None, math.inf
    for _ in range(16):
        dh2 = d(h / 2.0)
        r = (4.0 * dh2 - dh) / 3.0
        if prev is not None:
            scale = max(1.0, float(np.max(np.abs(r))) if r.size else 1.0)
            err = float(np.max(np.abs(r - prev))) / scale if r.size else 0.0
            if err < best_err:
                best, best_err = r, err
            if err <= tol:
                break
            if err > 4.0 * best_err:
                break
        prev, h, dh = r, h / 2.0, dh2
    if best is None or best_err > accept:
        raise RuntimeError(f"the Richardson differences along x{k} did not converge (estimate {best_err:.2e})")
    return best


def fisher_reference(problem: Any, x: np.ndarray, sim: dict, *, variance: bool = True, tol: float = 1e-10) -> np.ndarray:
    """The Fisher information of the data at x (module docs)."""
    x = np.asarray(x, dtype=float)
    nm = problem.n_measurements

    def res(v):
        return np.asarray(problem.evaluate(v, **sim)["residuals"], dtype=float)[:nm]

    def sig(v):
        return np.asarray(problem.evaluate(v, **sim)["sigma"], dtype=float)

    e = problem.evaluate(x, **sim)
    r = np.asarray(e["residuals"], dtype=float)[:nm]
    s = np.asarray(e["sigma"], dtype=float)
    n = x.size
    dr = np.column_stack([richardson(res, x, k, tol) for k in range(n)])  # nm x n
    ds = np.column_stack([richardson(sig, x, k, tol) for k in range(n)])
    ell = ds / s[:, None]
    m = dr + r[:, None] * ell
    f = m.T @ m
    if variance:
        f = f + 2.0 * ell.T @ ell
    return f


def _unscale(scale: str, v: float) -> tuple[float, float, float]:
    """(value, d/dx, d²/dx²) of the linear value of x on ``scale``."""
    if scale == "lin":
        return v, 1.0, 0.0
    if scale == "log":
        e = math.exp(v)
        return e, e, e
    e = 10.0 ** v
    return e, e * LN10, e * LN10 * LN10


def prior_hessian(doc: dict, x: np.ndarray) -> np.ndarray:
    """The Hessian of the priors' negative log density at x, from the document (module docs)."""
    est = [p for p in doc["parameters"] if p["estimate"]]
    col = {p["id"]: j for j, p in enumerate(est)}
    n = len(est)
    normals = []  # (id, z, dz, d2z, column or None)
    for p in doc["parameters"]:
        prior = p.get("prior")
        if not prior or prior["type"] not in ("normal", "parameterScaleNormal"):
            continue
        mu, sd = (float(v) for v in prior["parameters"])
        j = col.get(p["id"])
        xv = float(x[j]) if j is not None else float(p["nominal"])
        if prior["type"] == "parameterScaleNormal":
            v, d1, d2 = xv, 1.0, 0.0
        else:
            v, d1, d2 = _unscale(p["scale"], xv)
        normals.append((p["id"], (v - mu) / sd, d1 / sd, d2 / sd, j))
    m = len(normals)
    corr = np.eye(m)
    idx = {pid: i for i, (pid, *_rest) in enumerate(normals)}
    for a, b, rho in doc.get("prior_correlation", []):
        corr[idx[a], idx[b]] = corr[idx[b], idx[a]] = float(rho)
    rinv = np.linalg.inv(corr)
    z = np.array([q[1] for q in normals])
    jz = np.zeros((m, n))
    for i, (_, _, d1, _, j) in enumerate(normals):
        if j is not None:
            jz[i, j] = d1
    h = jz.T @ rinv @ jz
    w = rinv @ z
    for i, (_, _, _, d2, j) in enumerate(normals):
        if j is not None:
            h[j, j] += d2 * w[i]
    return h


def laplace_reference(problem: Any, doc: dict, x: np.ndarray, sim: dict, *, variance: bool = True,
                      tol: float = 1e-10) -> dict:
    """The independent Laplace approximation at x: ``fisher``, ``precision``, ``covariance``."""
    f = fisher_reference(problem, x, sim, variance=variance, tol=tol)
    prec = f + prior_hessian(doc, np.asarray(x, dtype=float))
    return {"fisher": f, "precision": prec, "covariance": np.linalg.inv(prec)}


def compare(core: np.ndarray, ref: np.ndarray, tol: float) -> dict:
    """Entry by entry (module docs): ``worst`` fraction of the tolerance, its entry, ``n_fail`` and ``n``."""
    core, ref = np.asarray(core, dtype=float), np.asarray(ref, dtype=float)
    d = np.abs(core - ref)
    allowed = tol * np.abs(ref)
    frac = np.where(d == 0.0, 0.0, np.divide(d, allowed, out=np.full_like(d, np.inf), where=allowed > 0))
    i = np.unravel_index(int(np.argmax(frac)), frac.shape)
    return {"worst": float(frac[i]), "entry": [int(v) for v in i], "n_fail": int(np.sum(frac > 1.0)),
            "n": int(frac.size), "tolerance": tol}


def compare_correlation_scale(core: np.ndarray, ref: np.ndarray, tol: float) -> dict:
    """The rule of every Laplace covariance comparison (ACCEPTANCE.md, owner decision 2026-12-28): diagonal
    entries within ``tol`` relative of the reference, off-diagonal ones ``|ΔC_ij| <= tol sqrt(C_ii C_jj)`` of the
    reference (the correlation scale). Worst fractions of the tolerance and failures, for each kind."""
    core, ref = np.asarray(core, dtype=float), np.asarray(ref, dtype=float)
    d = np.abs(core - ref)
    dg = np.diag(ref)
    scale = np.sqrt(np.abs(np.outer(dg, dg)))
    off = ~np.eye(ref.shape[0], dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac_diag = np.where(np.diag(d) == 0.0, 0.0, np.diag(d) / (tol * np.abs(dg)))
        frac_off = np.where(d == 0.0, 0.0, d / (tol * scale))[off]
    frac_diag = np.nan_to_num(frac_diag, nan=np.inf)
    frac_off = np.nan_to_num(frac_off, nan=np.inf)
    return {"tolerance": tol,
            "worst_diagonal": float(frac_diag.max()) if frac_diag.size else 0.0,
            "worst_off_diagonal": float(frac_off.max()) if frac_off.size else 0.0,
            "n_fail_diagonal": int(np.sum(frac_diag > 1.0)), "n_fail_off_diagonal": int(np.sum(frac_off > 1.0)),
            "n_diagonal": int(frac_diag.size), "n_off_diagonal": int(frac_off.size),
            "outcome": "pass" if not (np.any(frac_diag > 1.0) or np.any(frac_off > 1.0)) else "fail"}


def old_rule(core: np.ndarray, ref: np.ndarray, tol: float) -> dict:
    """The entrywise rule before 2026-12-28 (``compare``), recorded next to the rule in force."""
    c = compare(core, ref, tol)
    return {"rule": "entrywise |core - ref| <= tol |ref| (before 2026-12-28)", "tolerance": tol,
            "worst_fraction": c["worst"], "n_fail": c["n_fail"], "n": c["n"],
            "outcome": "pass" if c["n_fail"] == 0 else "fail under the old rule"}


# --- invented problems (nothing from data/) -------------------------------------------------------------------------

def _decay_model(noise_a: Any, noise_b: Any) -> dict:
    return {
        "format": "phoskintime-core-model/1", "id": "decay_noise", "source": {"invented": "gates/b7_independent.py"},
        "constants": [{"id": "k1", "value": 1.0}, {"id": "k2", "value": 1.0}, {"id": "s0", "value": 2.0},
                      {"id": "kdeg", "value": 0.05}, {"id": "ls", "value": -3.0}, {"id": "sb", "value": 0.1}],
        "discrete": [], "states": [{"id": "A", "initial": None}, {"id": "B", "initial": 0.1}],
        "assignments": [{"target": "sc", "math": ["+", 0.02, ["*", 0.1, "B"]]}],
        "initial_assignments": [{"target": "A", "math": "s0"}],
        "reactions": [
            {"id": "r1", "rate": ["/", ["*", "k1", "A"], ["+", 1, "A"]], "stoichiometry": [["A", -1], ["B", 1]]},
            {"id": "r2", "rate": ["*", "k2", "B"], "stoichiometry": [["B", -1]]},
            {"id": "r3", "rate": ["*", "kdeg", "A"], "stoichiometry": [["A", -1]]},
        ],
        "rate_rules": [], "events": [],
        "observables": [
            {"id": "oa", "math": ["/", "A", "s0"], "transformation": "lin", "noise": noise_a, "distribution": "normal"},
            {"id": "ob", "math": "B", "transformation": "log", "noise": noise_b, "distribution": "normal"},
            {"id": "oc", "math": "B", "transformation": "lin", "noise": "sc", "distribution": "normal"},
        ],
        "breakpoints": [],
    }


TIMES = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]


def _par(pid, scale, lo, hi, nominal, prior=None, estimate=True):
    return {"id": pid, "scale": scale, "lower": lo, "upper": hi, "nominal": nominal, "estimate": estimate,
            "prior": prior, "init_prior": None}


#: noise of oa and ob that reads an estimated parameter and a state: every entry of the information is nonzero
_COUPLED = (["*", ["exp", "ls"], ["+", 0.5, "A"]], ["*", "sb", ["+", 1.0, "B"]])


def noise_problems(core, *, structural_zeros: bool = False) -> list[tuple[str, dict, np.ndarray]]:
    """Invented problems whose noise varies with x: ``(name, document, x)``. Data: the model at a generating point
    (rtol 1e-12) with a fixed invented perturbation. The noise of oa and ob reads an estimated parameter and a
    state, that of oc a state, so no entry of the information or the covariance is 0 by structure.
    ``structural_zeros``: instead the problem whose noise parameters are the noise itself (σ = exp(ls), σ = sb, as
    PhosKinTime's estimated σ_m): the expected information of a normal has no term between its mean's and its
    variance's parameters, so those entries are exactly 0 in the core and the differences' rounding (about 1e-13
    of the entries' scale) in the independent implementation; a relative comparison there compares rounding."""
    out = []
    cases = (("noise_is_a_parameter", ["exp", "ls"], "sb", []),) if structural_zeros else (
        ("estimated_noise", *_COUPLED, []),
        ("state_noise", ["+", 0.03, ["*", 0.05, "A"]], 0.1, []),
        ("estimated_and_correlated", *_COUPLED, [["k1", "k2", 0.6]]),
    )
    for name, na, nb, extra in cases:
        params = [
            _par("k1", "log", 1e-3, 1e2, 0.5, {"type": "parameterScaleNormal", "parameters": [-0.2, 2.0]}),
            _par("k2", "lin", 0.01, 5.0, 0.5, {"type": "normal", "parameters": [0.25, 1.0]}),
            _par("s0", "log10", 0.1, 10.0, 2.5, {"type": "uniform", "parameters": [0.1, 10.0]}),
            _par("kdeg", "lin", 0.0, 1.0, 0.05, estimate=False),
            _par("ls", "lin", -8.0, 1.0, -3.0, {"type": "normal", "parameters": [-3.0, 2.0]}, estimate="ls" in str(na)),
            _par("sb", "log", 1e-3, 10.0, 0.1, None, estimate="sb" in str(nb)),
        ]
        doc = {"format": "phoskintime-core-problem/1", "source": {"invented": "gates/b7_independent.py"},
               "model": _decay_model(na, nb), "parameters": params,
               "measurements": [{"observable": o, "time": t, "value": 1.0} for t in TIMES for o in ("oa", "ob", "oc")],
               "t0": 0.0, "prior_correlation": extra}
        truth = {"k1": math.log(0.8), "k2": 0.3, "s0": math.log10(2.0), "ls": -2.8, "sb": math.log(0.12)}
        x_true = np.array([truth[p["id"]] for p in params if p["estimate"]])
        doc = _with_data(core, doc, x_true)
        x = x_true + 0.05 * np.sin(np.arange(x_true.size) + 1.0)
        out.append((name, doc, x))
    return out


def mvn_problems(core) -> list[tuple[str, dict, np.ndarray]]:
    """Invented problems with multivariate-normal priors (``prior_correlation``) and a noise that does not vary:
    ``(name, document, x)``. Members: a log-scale parameter with a prior on its linear value (the Hessian's
    ``z''`` term), a lin one, one on its parameter scale, a fixed member, two connected sets."""
    out = []
    base = [
        _par("k1", "log", 1e-3, 1e2, 0.5, {"type": "normal", "parameters": [0.7, 0.4]}),
        _par("k2", "lin", 0.01, 5.0, 0.5, {"type": "normal", "parameters": [0.25, 0.3]}),
        _par("s0", "log10", 0.1, 10.0, 2.5, {"type": "parameterScaleNormal", "parameters": [0.3, 0.5]}),
        _par("kdeg", "lin", 0.0, 1.0, 0.05, {"type": "normal", "parameters": [0.04, 0.02]}),
    ]
    for name, pairs, fixed_kdeg in (
        ("pair_log_lin", [["k1", "k2", 0.5]], True),
        ("three_members", [["k1", "k2", 0.4], ["k2", "s0", -0.3], ["k1", "s0", 0.2]], True),
        ("with_fixed_member", [["k1", "kdeg", 0.5], ["k2", "s0", 0.6]], True),
        ("two_sets_four_members", [["k1", "s0", -0.45], ["k2", "kdeg", 0.35]], False),
    ):
        params = copy.deepcopy(base)
        params[3]["estimate"] = not fixed_kdeg
        doc = {"format": "phoskintime-core-problem/1", "source": {"invented": "gates/b7_independent.py"},
               "model": _decay_model(0.05, 0.1), "parameters": params,
               "measurements": [{"observable": o, "time": t, "value": 1.0} for t in TIMES for o in ("oa", "ob")],
               "t0": 0.0, "prior_correlation": pairs}
        doc["model"]["observables"] = doc["model"]["observables"][:2]
        truth = {"k1": math.log(0.8), "k2": 0.3, "s0": math.log10(2.0), "kdeg": 0.05}
        x_true = np.array([truth[p["id"]] for p in params if p["estimate"]])
        doc = _with_data(core, doc, x_true)
        x = x_true + 0.05 * np.cos(np.arange(x_true.size) + 0.5)
        out.append((name, doc, x))
    return out


def _with_data(core, doc: dict, x: np.ndarray) -> dict:
    """``doc`` with its measurement values from the model at x (rtol 1e-12) and a fixed invented perturbation."""
    p = core.Problem.from_json(json.dumps(doc))
    obs = sorted({m["observable"] for m in doc["measurements"]})
    (tr,) = p.simulate(x, selections=obs, rtol=1e-12, atol=1e-14)
    at = {t: dict(zip(obs, row)) for t, row in zip(tr["times"], tr["values"])}
    d = copy.deepcopy(doc)
    for i, m in enumerate(d["measurements"]):
        e = 0.02 * math.sin(1.3 * i + 0.4)
        v = float(at[m["time"]][m["observable"]])
        m["value"] = v * (1.0 + e) if m["observable"] == "ob" else v + e
    return d
