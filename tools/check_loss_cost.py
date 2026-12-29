#!/usr/bin/env python3
"""ACCEPTANCE.md R, B5 (owner decision, 2026-12-27): at the same theta, the core's cost with the loss on its data rows
equals sbmlsim's least-squares cost with the same loss and f_scale, within 1e-6 relative, on the G2 data sets, for
linear, soft_l1, huber, cauchy, arctan and two f_scale values.

Both sides are least squares of the raw residuals (prediction minus data): sbmlsim's least-squares objective with the
settings PhosKinTime exports (no weighting) has them; the core's residuals are divided by the noise, so its problem is
the imported one with every observable's noise set to 1. The same comparison with the problem's own noise is printed
too (``as imported``), not as a verdict.

sbmlsim 0.84.0 has no huber and no f_scale other than 1: those cells are ``not run`` (no reference). For them the
loss applied here to sbmlsim's linear least-squares residuals is compared as a diagnostic, which is not a pass.

    check_loss_cost.py <petab v1 problem.yaml> <petab v2 problem.yaml>

Reference environment, with the module of ``tools/dev_build.sh`` in python/. Writes only to stdout; exit 1 on a fail.
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from phoskintime_core import _core  # noqa: E402
from phoskintime.networkmodel.exchange.petab import load_sbmlsim  # noqa: E402
from sbmlsim.fit.options import LossFunctionType, ObjectiveType  # noqa: E402

TOL, LIMIT = 1e-10, 1e-6
F_SCALES = (1.0, 5.0)
RHO = {"linear": lambda z: z, "soft_l1": lambda z: 2 * (np.sqrt(1 + z) - 1),
       "huber": lambda z: np.where(z <= 1, z, 2 * np.sqrt(z) - 1), "cauchy": np.log1p, "arctan": np.arctan}


def rel(a, b):
    return abs(a - b) / abs(b)


def main():
    core = _core.Problem.from_petab(sys.argv[1])
    doc = json.loads(core.json)
    for o in doc["model"]["observables"]:
        o["noise"] = 1.0
    unit = _core.Problem.from_json(json.dumps(doc))
    # theta: the nominal x, strictly inside the bounds as a fit's first evaluation has it
    x = core.fit_start(core.x_nominal, max_nfev=1, rtol=TOL, atol=TOL)["x"]
    theta = dict(zip(core.parameter_ids, x))
    p, settings = load_sbmlsim(sys.argv[2])
    settings = dataclasses.replace(settings, objective=ObjectiveType.LEAST_SQUARES, relative_tolerance=TOL,
                                   absolute_tolerance=TOL)
    print(f"sbmlsim: weighting_points {settings.weighting_points.name}, weighting_curves {settings.weighting_curves}, "
          f"residual {settings.residual.name}")
    theirs, rows = {}, None
    for loss in LossFunctionType:
        p.initialize(dataclasses.replace(settings, loss_function=loss))
        xs = p.to_scale(np.array([theta[q.pid] for q in p.parameters], dtype=float))
        theirs[loss.name.lower()] = p.cost_least_square(xs)
        if loss.name == "LINEAR":
            rows = p.residuals(xs)
    assert len(rows) == core.n_measurements, (len(rows), core.n_measurements)

    def cost(problem, loss, f_scale):
        kw = {} if loss == "linear" else {"loss": loss, "loss_scale": f_scale}
        out = problem.fit_start(x, max_nfev=1, rtol=TOL, atol=TOL, **kw)
        assert out["x"].tobytes() == x.tobytes()
        return out["data_cost"]

    failed = 0
    for loss, rho in RHO.items():
        # f_scale is not read by the linear loss: one cell
        for f_scale in F_SCALES[:1] if loss == "linear" else F_SCALES:
            mine, as_is = cost(unit, loss, f_scale), cost(core, loss, f_scale)
            if f_scale == 1.0 and loss in theirs:
                d = rel(mine, theirs[loss])
                failed += not d <= LIMIT
                print(f"{'pass' if d <= LIMIT else 'fail'} {loss} f_scale {f_scale}: core {mine!r} sbmlsim "
                      f"{theirs[loss]!r} rel {d:.3e} | as imported: core {as_is!r} rel {rel(as_is, theirs[loss]):.3e}")
            else:
                ref = 0.5 * f_scale**2 * np.sum(rho((rows / f_scale) ** 2))
                print(f"not run {loss} f_scale {f_scale}: sbmlsim has no such cost | diagnostic (not a pass): core "
                      f"{mine!r} against the loss on sbmlsim's residuals {float(ref)!r} rel {rel(mine, ref):.3e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
