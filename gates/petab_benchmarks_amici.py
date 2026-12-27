"""The reference gradient of gate R-PB: AMICI's forward sensitivities through its PEtab objective.

Run by `gates/petab_benchmarks.py` with the Python of AMICI's own test-only environment (`-I`), one request file
as its argument: `{problem, models, tolerances, points: {name: {parameter id: value on its scale}}, out}`. The
result file holds AMICI's version and, per point and tolerance (rtol = atol), `llh` (AMICI's log-likelihood,
without priors) and `sllh` (its gradient on the parameter scales). Both hold parameter names, so they stay under
the run folder. PEtab v1 and v2 problems, each through AMICI's importer for it; pre-equilibration's steady state at
the run's tolerance (factors 1). The seeded point is evaluated and written first; a failure at another point leaves
that point out.
"""

import json
import math
import sys
from pathlib import Path

import amici
import petab.v1
import petab.v2
import yaml
from amici.importers.petab import PetabImporter
from amici.importers.petab.v1 import import_petab_problem
from amici.sim.sundials import SensitivityMethod, SensitivityOrder
from amici.sim.sundials.petab.v1 import simulate_petab


def configure(solver, tol):
    solver.set_relative_tolerance(tol)
    solver.set_absolute_tolerance(tol)
    solver.set_steady_state_tolerance_factor(1.0)
    solver.set_steady_state_sensi_tolerance_factor(1.0)
    solver.set_max_steps(10**7)
    solver.set_sensitivity_order(SensitivityOrder.first)
    solver.set_sensitivity_method(SensitivityMethod.forward)
    solver.set_sensitivity_method_pre_equilibration(SensitivityMethod.forward)


def loaded(path, models):
    """`run(theta, tol)` -> (statuses, llh, sllh) of the problem at `path`; one model folder per problem (a complete
    model imported from the same inputs is used again)."""
    version = str(yaml.safe_load(Path(path).read_text()).get("format_version", "1"))
    if version.split(".")[0] == "2":
        # v2 has no parameter scales: the values and the sensitivities are linear
        simulator = PetabImporter(petab.v2.Problem.from_yaml(path), output_dir=models).create_simulator()

        def run(theta, tol):
            configure(simulator.solver, tol)
            res = simulator.simulate(dict(theta))
            return [r.status for r in res.rdatas], res.llh, res.sllh
    else:
        problem = petab.v1.Problem.from_yaml(path)
        model = import_petab_problem(problem, output_dir=models)

        def run(theta, tol):
            solver = model.create_solver()
            configure(solver, tol)
            res = simulate_petab(problem, amici_model=model, solver=solver, problem_parameters=dict(theta),
                                 scaled_parameters=True, scaled_gradients=True)
            return [r["status"] for r in res["rdatas"]], res["llh"], res["sllh"]
    return run


def main():
    req = json.loads(Path(sys.argv[1]).read_text())
    run = loaded(req["problem"], req["models"])
    out = {}
    for name, theta in sorted(req["points"].items(), key=lambda kv: kv[0] != "seeded"):
        try:
            per = {}
            for tol in req["tolerances"]:
                status, llh, sllh = run(theta, tol)
                bad = [s for s in status if s != 0]
                if bad or not math.isfinite(llh) or sllh is None:
                    raise RuntimeError(f"the simulation at tolerance {tol:g} fails (status {bad[:1]})")
                per[str(tol)] = dict(llh=float(llh), sllh={k: float(v) for k, v in sllh.items()})
        except Exception as e:
            if name == "seeded":
                raise
            print(f"point {name} not available: {type(e).__name__}", file=sys.stderr)
            continue
        out[name] = per
        Path(req["out"]).write_text(json.dumps(dict(version=amici.__version__, points=out)))


if __name__ == "__main__":
    main()
