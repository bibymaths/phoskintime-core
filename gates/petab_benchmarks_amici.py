"""The reference gradient of gate R-PB: AMICI's forward sensitivities through its PEtab objective.

Run by `gates/petab_benchmarks.py` with the Python of AMICI's own test-only environment (`-I`), one request file
as its argument: `{problem, models, tolerances, points: {name: {parameter id: value on its scale}}, out}`. The
result file holds AMICI's version and, per point and tolerance (rtol = atol), `llh` (AMICI's log-likelihood,
without priors) and `sllh` (its gradient on the parameter scales). Both hold parameter names, so they stay under the run folder.
"""

import json
import math
import sys
from pathlib import Path

import amici
import petab.v1 as petab
from amici.importers.petab.v1 import import_petab_problem
from amici.sim.sundials import SensitivityMethod, SensitivityOrder
from amici.sim.sundials.petab.v1 import simulate_petab


def main():
    req = json.loads(Path(sys.argv[1]).read_text())
    problem = petab.Problem.from_yaml(req["problem"])
    # one model folder per problem; a complete model imported from the same inputs is used again
    model = import_petab_problem(problem, output_dir=req["models"])
    out = {}
    for name, theta in req["points"].items():
        out[name] = {}
        for tol in req["tolerances"]:
            solver = model.create_solver()
            solver.set_relative_tolerance(tol)
            solver.set_absolute_tolerance(tol)
            solver.set_max_steps(10**7)
            solver.set_sensitivity_order(SensitivityOrder.first)
            solver.set_sensitivity_method(SensitivityMethod.forward)
            res = simulate_petab(problem, amici_model=model, solver=solver, problem_parameters=dict(theta),
                                 scaled_parameters=True, scaled_gradients=True)
            bad = [r["status"] for r in res["rdatas"] if r["status"] != 0]
            if bad or not math.isfinite(res["llh"]) or res["sllh"] is None:
                sys.exit(f"the simulation at tolerance {tol:g} fails (status {bad[:1]})")
            out[name][str(tol)] = dict(llh=float(res["llh"]),
                                       sllh={k: float(v) for k, v in res["sllh"].items()})
    Path(req["out"]).write_text(json.dumps(dict(version=amici.__version__, points=out)))


if __name__ == "__main__":
    main()
