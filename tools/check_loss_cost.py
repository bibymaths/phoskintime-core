#!/usr/bin/env python3
"""ACCEPTANCE.md R, B5: the cost of a robust loss at the same theta, the core against sbmlsim on a G2 data set.

sbmlsim 0.84.0 applies ``loss_function`` to its weighted least squares only: under the likelihood objective its cost is
the same for every loss (measured here and printed: the check as written compares the core's robust cost with that
linear cost, and fails). As a diagnostic, not the acceptance check, the core's robust data cost is also compared with
the same loss applied here to sbmlsim's data residual rows (f_scale 1, sbmlsim's only one; it has no huber).

    check_loss_cost.py <petab v1 problem.yaml> <petab v2 problem.yaml>

Reference environment, with the module of ``maturin develop`` in python/. Writes only to stdout.
"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from phoskintime_core import _core  # noqa: E402
from phoskintime.networkmodel.exchange.petab import load_sbmlsim  # noqa: E402
from sbmlsim.fit.options import LossFunctionType, ObjectiveType  # noqa: E402

TOL = 1e-10
RHO = {"soft_l1": lambda z: 2 * (np.sqrt(1 + z) - 1), "huber": lambda z: np.where(z <= 1, z, 2 * np.sqrt(z) - 1),
       "cauchy": np.log1p, "arctan": np.arctan}


def main():
    core = _core.Problem.from_petab(sys.argv[1])
    # theta: the nominal x, strictly inside the bounds as a fit's first evaluation has it
    x = core.fit_start(core.x_nominal, max_nfev=1, rtol=TOL, atol=TOL)["x"]
    theta = dict(zip(core.parameter_ids, x))
    p, settings = load_sbmlsim(sys.argv[2])
    settings = dataclasses.replace(settings, objective=ObjectiveType.LIKELIHOOD, relative_tolerance=TOL,
                                   absolute_tolerance=TOL)
    theirs, rows = {}, None
    for loss in LossFunctionType:
        p.initialize(dataclasses.replace(settings, loss_function=loss))
        xs = p.to_scale(np.array([theta[q.pid] for q in p.parameters], dtype=float))
        theirs[loss.name.lower()] = p.cost_least_square(xs)
        if loss.name == "LINEAR":
            # the data rows, without the constant rows of the noise's scales that sbmlsim's residual vector also has
            rows = np.concatenate([np.asarray(e["weighted"], dtype=float) for e in p.core.evaluate(xs)])
    n = core.n_measurements
    assert len(rows) == n, (len(rows), n)
    linear = core.fit_start(x, max_nfev=1, rtol=TOL, atol=TOL)
    d_lin = abs(linear["data_cost"] - 0.5 * np.sum(rows**2)) / (0.5 * np.sum(rows**2))
    print(f"linear: data cost, core against sbmlsim's rows, rel {d_lin:.3e}")
    for loss, rho in RHO.items():
        out = core.fit_start(x, loss=loss, max_nfev=1, rtol=TOL, atol=TOL)
        assert out["x"].tobytes() == x.tobytes()
        ref = 0.5 * np.sum(rho(rows**2))
        line = f"{loss}: core data cost {out['data_cost']!r}, the loss on sbmlsim's rows {ref!r}, " \
               f"rel {abs(out['data_cost'] - ref) / ref:.3e} (diagnostic)"
        if loss in theirs:
            # the acceptance check as written: the costs of the two engines (sbmlsim's includes its own constants)
            line += f"; sbmlsim's cost {theirs[loss]!r} (linear {theirs['linear']!r}), core cost {out['cost']!r}, " \
                    f"rel {abs(out['cost'] - theirs[loss]) / abs(theirs[loss]):.3e}"
        print(line)


if __name__ == "__main__":
    main()
