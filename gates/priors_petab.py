#!/usr/bin/env python3
"""ACCEPTANCE.md, owner decisions after the review of the R-PB harness (2026-12-27), "Priors, one method": every
objective prior type and parameter scale against ``petab.v1.priors`` (petab 0.11) at 1e-12 relative on invented
parameters, value and gradient.

For every PEtab v1 type (normal, laplace, logNormal, logLaplace, uniform, parameterScaleNormal, parameterScaleLaplace,
parameterScaleUniform, the last also without parameters), every parameter scale (lin, log, log10) and four kinds of
bounds (both finite, lower bound -inf on the scale, upper bound "+inf", both "infinite": ±1e300, as the problem document
is JSON without infinities, and lower 0 on a log scale), a one-parameter problem without
measurements is built; the core's ``nll`` at x is the prior's negative log density alone, and its gradient is
``Jᵀ r`` of the prior rows. The reference is ``Prior.from_par_dict(row, type_="objective").neglogprior(x,
x_scaled=True)`` (the library's density of the linear value, truncated to the bounds); its gradient a converged
central difference (Ridders' extrapolation of the library's value; a point whose extrapolation's error estimate is
above 1e-13 relative is ``not tested``). Points: five inside the bounds on each scale, one beyond the upper bound where
it is finite, and the uniform interval's outside inside the bounds (density 0: both +inf).

Agreement: ``|core - ref| <= 1e-12 * max(|ref|, 1e-300)``, +inf equal to +inf. A configuration the library refuses
(ValueError) must be refused by the core (``refused by both``). The core also refuses a Laplace prior on ln x or
log10 x whose negative log density is unbounded below on the bounds (no least-squares form: its row needs the
infimum); counted on its own, from one invented case.

    .ref-env-074/bin/python -I gates/priors_petab.py [--out gates/results/priors_petab.json]

Needs the compiled module in ``python/phoskintime_core`` (``maturin develop``, or the pkt-py cdylib copied there as
``_core.abi3.so``). Writes counts and the worst fraction of the tolerance only.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from phoskintime_core import _core  # noqa: E402
from petab.v1.priors import Prior  # noqa: E402

TOL = 1e-12
CD_TOL = 1e-13
TYPES = ["normal", "laplace", "logNormal", "logLaplace", "uniform", "parameterScaleNormal", "parameterScaleLaplace",
         "parameterScaleUniform", "parameterScaleUniform()"]
SCALES = ["lin", "log", "log10"]
#: linear bounds per scale: (finite, lower open, upper open, both open); a log scale's open lower bound is 0 (-inf
#: on the scale); an infinite bound is ±1e300 for both sides (the problem document is JSON, which has no infinity;
#: the truncation's mass beyond it is 0 in floating point)
BIG = 1e300
BOUNDS = {"lin": [(0.05, 6.0), (-BIG, 6.0), (0.05, BIG), (-BIG, BIG)],
          "log": [(0.01, 50.0), (0.0, 50.0), (0.01, BIG), (0.0, BIG)]}
BOUNDS["log10"] = BOUNDS["log"]
#: test points (linear values) inside every bound above, then one beyond the finite upper bound
POINTS = {"lin": [0.2, 0.7, 1.1, 2.5, 4.4], "log": [0.05, 0.4, 1.3, 4.0, 20.0]}
POINTS["log10"] = POINTS["log"]
BEYOND = {"lin": 7.0, "log": 60.0, "log10": 60.0}


def scale(x: float, s: str) -> float:
    return {"lin": x, "log": math.log(x) if x > 0 else -math.inf, "log10": math.log10(x) if x > 0 else -math.inf}[s]


def unscale(t: float, s: str) -> float:
    return {"lin": t, "log": math.exp(t), "log10": 10.0 ** t}[s]


def parameters(kind: str, s: str) -> str | None:
    """Invented prior parameters (as the table writes them) for a type on scale s."""
    if kind == "parameterScaleUniform()":
        return None
    own = {"lin": None, "log": "ln", "log10": "log10"}[s]
    if kind == "normal":
        return "1.3;0.8"
    if kind == "laplace":  # its kink off the test points
        return "1.25;0.8"
    if kind in ("logNormal", "logLaplace"):
        return "0.2;0.9"
    if kind == "uniform":
        return "0.5;3.7"
    if own is None:
        return {"parameterScaleNormal": "1.3;0.8", "parameterScaleLaplace": "1.25;0.8", "parameterScaleUniform": "0.5;3.7"}[kind]
    if own == "ln":
        return {"parameterScaleNormal": "0.2;0.9", "parameterScaleLaplace": "0.2;0.9", "parameterScaleUniform": "-1.0;2.0"}[kind]
    return {"parameterScaleNormal": "0.1;0.5", "parameterScaleLaplace": "0.1;0.3", "parameterScaleUniform": "-0.5;1.2"}[kind]


def reference(kind: str, s: str, lb: float, ub: float, pars: str | None):
    row = {"parameterScale": s, "lowerBound": lb, "upperBound": ub,
           "objectivePriorType": kind.rstrip("()"), "objectivePriorParameters": np.nan if pars is None else pars}
    return Prior.from_par_dict(row, type_="objective")


def problem(kind: str, s: str, lb: float, ub: float, pars: str | None, nominal: float):
    model = {"format": "phoskintime-core-model/1", "id": "prior", "source": {"invented": "gates/priors_petab.py"},
             "constants": [{"id": "p", "value": nominal}], "discrete": [], "states": [{"id": "X", "initial": 1.0}],
             "assignments": [], "initial_assignments": [],
             "reactions": [{"id": "r", "rate": ["*", "p", "X"], "stoichiometry": [["X", -1]]}],
             "rate_rules": [], "events": [], "observables": [], "breakpoints": []}
    prior = {"type": kind.rstrip("()"), "parameters": [] if pars is None else [float(v) for v in pars.split(";")]}
    doc = {"format": "phoskintime-core-problem/1", "source": {"invented": "gates/priors_petab.py"}, "model": model,
           "parameters": [{"id": "p", "scale": s, "lower": lb, "upper": ub, "nominal": nominal, "estimate": True,
                           "prior": prior, "init_prior": None}], "measurements": [], "t0": 0.0}
    return _core.Problem.from_json(json.dumps(doc))


def ridders(f, x: float, h: float) -> tuple[float, float]:
    """Ridders' extrapolation of central differences (Numerical Recipes' dfridr): derivative and error estimate."""
    con, big, ntab, safe = 1.4, 1e300, 12, 2.0
    a = [[0.0] * ntab for _ in range(ntab)]
    a[0][0] = (f(x + h) - f(x - h)) / (2.0 * h)
    err, ans = big, a[0][0]
    for i in range(1, ntab):
        h /= con
        a[0][i] = (f(x + h) - f(x - h)) / (2.0 * h)
        fac = con * con
        for j in range(1, i + 1):
            a[j][i] = (a[j - 1][i] * fac - a[j - 1][i - 1]) / (fac - 1.0)
            fac *= con * con
            e = max(abs(a[j][i] - a[j - 1][i]), abs(a[j][i] - a[j - 1][i - 1]))
            if e <= err:
                err, ans = e, a[j][i]
        if abs(a[i][i] - a[i - 1][i - 1]) >= safe * err:
            break
    return ans, err


def singular_points(ref, kind: str, s: str, lb: float, ub: float) -> list[float]:
    """Points on the scale where the reference is not smooth: the bounds, a uniform interval's ends, a Laplace
    prior's kink."""
    out = [scale(lb, s) if lb > 0 or s == "lin" else -math.inf, scale(ub, s)]
    d = ref.distribution
    base = d.logbase
    def on_scale(u: float) -> float:
        x = u if base is False else float(base) ** u
        return scale(x, s) if x > 0 or s == "lin" else -math.inf
    if "aplace" in kind:
        out.append(on_scale(d.loc))
    if "niform" in kind:
        out += [on_scale(d._low), on_scale(d._high)]
    return [v for v in out if math.isfinite(v)]


def rel(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(b), 1e-300)


def main(argv: list[str]) -> int:
    out = ROOT / "gates" / "results" / "priors_petab.json"
    if "--out" in argv:
        out = Path(argv[argv.index("--out") + 1])
    counts = {"configurations": 0, "refused_by_both": 0, "values": 0, "values_pass": 0, "values_infinite_both": 0,
              "gradients": 0, "gradients_pass": 0, "gradients_not_tested": 0, "mismatched_refusals": 0,
              "unbounded_refused_by_core": 0}
    worst = {"value": 0.0, "gradient": 0.0}
    for kind in TYPES:
        for s in SCALES:
            for lb, ub in BOUNDS[s]:
                counts["configurations"] += 1
                pars = parameters(kind, s)
                nominal = 1.0
                try:
                    ref = reference(kind, s, lb, ub, pars)
                    ref_err = None
                except ValueError as e:
                    ref, ref_err = None, e
                try:
                    core = problem(kind, s, lb, ub, pars, nominal)
                    core_err = None
                except Exception as e:  # the core's InvalidError / UnsupportedError
                    core, core_err = None, e
                if ref is None or core is None:
                    if ref is None and core is None:
                        counts["refused_by_both"] += 1
                    else:
                        counts["mismatched_refusals"] += 1
                        print(f"refusal mismatch {kind} {s} [{lb}, {ub}]: ref {ref_err!r} core {core_err!r}")
                    continue
                pts = [scale(v, s) for v in POINTS[s]]
                # beyond the finite upper bound; not for a uniform prior whose lower end is -1e300: the library's
                # interval width U - L rounds to 1e300 there and puts U + 1 inside (its rounding, not a density)
                if ub < BIG and not ("niform" in kind and lb == -BIG):
                    pts.append(scale(BEYOND[s], s))
                sing = singular_points(ref, kind, s, lb, ub)
                for t in pts:
                    want = float(ref.neglogprior(t, x_scaled=True))
                    e = core.evaluate([t])
                    got = float(e["nll"])
                    counts["values"] += 1
                    if math.isinf(want) and want == got:
                        counts["values_infinite_both"] += 1
                        counts["values_pass"] += 1
                        continue
                    f = rel(got, want)
                    worst["value"] = max(worst["value"], f / TOL)
                    if f <= TOL:
                        counts["values_pass"] += 1
                    else:
                        print(f"value {kind} {s} [{lb}, {ub}] at {t}: core {got!r} ref {want!r} ({f:.2e})")
                    if not math.isfinite(want):
                        continue
                    counts["gradients"] += 1
                    dist = min([abs(t - v) for v in sing] + [1.0])
                    if not dist > 0.0:  # on a bound, an interval's end or a kink: no derivative
                        print(f"on a singular point {kind} {s} [{lb}, {ub}] at {t}: {sing}")
                        counts["gradients_not_tested"] += 1
                        continue
                    g_ref, g_err = ridders(lambda v: float(ref.neglogprior(v, x_scaled=True)), t, 0.25 * dist)
                    # not converged, or the library's density underflowing at a difference point (its -ln pdf is
                    # +inf beyond |z| ~ 38.6, where the core's log-space value stays finite)
                    if not (math.isfinite(g_ref) and g_err <= CD_TOL * abs(g_ref)):
                        print(f"not tested {kind} {s} [{lb}, {ub}] at {t}: {g_ref!r} +- {g_err!r}")
                        counts["gradients_not_tested"] += 1
                        continue
                    r, j = core.residuals_and_jacobian([t])
                    g = float((np.asarray(j).T @ np.asarray(r))[0]) if len(r) else 0.0
                    f = rel(g, g_ref)
                    worst["gradient"] = max(worst["gradient"], f / TOL)
                    if f <= TOL:
                        counts["gradients_pass"] += 1
                    else:
                        print(f"gradient {kind} {s} [{lb}, {ub}] at {t}: core {g!r} ref {g_ref!r} ({f:.2e})")
    # one invented case the core refuses: a Laplace prior on log10 x, b > 1 / ln 10, no lower bound (0)
    try:
        problem("parameterScaleLaplace", "log10", 0.0, 50.0, "0.1;0.6", 1.0)
    except Exception:
        counts["unbounded_refused_by_core"] += 1
    ok = (counts["values_pass"] == counts["values"] and counts["gradients_pass"] + counts["gradients_not_tested"]
          == counts["gradients"] and counts["mismatched_refusals"] == 0 and counts["unbounded_refused_by_core"] == 1)
    result = {"check": "ACCEPTANCE.md Priors, one method: every prior type x scale x bounds against petab.v1.priors",
              "command": ".ref-env-074/bin/python -I gates/priors_petab.py", "tolerance": TOL,
              "gradient_reference_tolerance": CD_TOL, "counts": counts,
              "worst_fraction": worst, "result": "pass" if ok else "fail"}
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
