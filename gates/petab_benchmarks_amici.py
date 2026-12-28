"""The reference gradient of gate R-PB: AMICI's forward sensitivities through its PEtab objective.

Run by `gates/petab_benchmarks.py` with the Python of AMICI's own test-only environment (`-I`), one request file
as its argument: `{problem, models, tolerances, points: {name: {parameter id: value on its scale}}, out}`. The
result file holds AMICI's version and, per point and tolerance (rtol = atol), `llh` (AMICI's log-likelihood,
without priors) and `sllh` (its gradient on the parameter scales). Both hold parameter names, so they stay under
the run folder. PEtab v1 and v2 problems, each through AMICI's importer for it; pre-equilibration's steady state at
the run's tolerance (factors 1). The seeded point is evaluated and written first; a failure at another point leaves
that point out, unless the request asks for rows.

For a case routed to AMICI as its simulation reference (a known libroadrunner 2.12 defect), the request also has
`rows: true` (per point and tolerance, `simulation` and `sigma` per measurement row in the measurement table's
order, PEtab v1 only) and `fd: {point, ids, agree, halvings}` (the central difference of `-llh` at that point at the
first tolerance, by the harness's own `Reference.gradient` rule).
"""

import json
import math
import sys
from pathlib import Path

import amici
import numpy as np
import petab.v1
import petab.v2
import yaml
from amici.importers.petab import PetabImporter
from amici.importers.petab.v1 import import_petab_problem
from amici.sim.sundials import SensitivityMethod, SensitivityOrder
from amici.sim.sundials.petab.v1 import simulate_petab


def configure(solver, tol, sensitivities=True):
    solver.set_relative_tolerance(tol)
    solver.set_absolute_tolerance(tol)
    solver.set_steady_state_tolerance_factor(1.0)
    solver.set_steady_state_sensi_tolerance_factor(1.0)
    solver.set_max_steps(10**7)
    solver.set_sensitivity_order(SensitivityOrder.first if sensitivities else SensitivityOrder.none)
    solver.set_sensitivity_method(SensitivityMethod.forward)
    solver.set_sensitivity_method_pre_equilibration(SensitivityMethod.forward)


def v1_rows(problem, model, rdatas):
    """(simulation, sigma) per measurement row in the table's order: `rdatas_to_measurement_df`'s mapping
    (conditions in `get_simulation_conditions` order; the row's time and observable), with `sigmay` as well."""
    mdf = problem.measurement_df
    observables = list(model.get_observable_ids())
    sim, sigma = np.full(len(mdf), np.nan), np.full(len(mdf), np.nan)
    conditions = petab.v1.get_simulation_conditions(mdf)
    for (_, condition), rdata in zip(conditions.iterrows(), rdatas, strict=True):
        times = list(rdata["ts"])
        for label, row in petab.v1.get_rows_for_condition(mdf, condition).iterrows():
            t, o = times.index(row["time"]), observables.index(row["observableId"])
            sim[label], sigma[label] = rdata["y"][t, o], rdata["sigmay"][t, o]
    return sim.tolist(), sigma.tolist()


def loaded(path, models):
    """`run(theta, tol)` -> (statuses, llh, sllh) of the problem at `path`; one model folder per problem (a complete
    model imported from the same inputs is used again)."""
    version = str(yaml.safe_load(Path(path).read_text()).get("format_version", "1"))
    if version.split(".")[0] == "2":
        # v2 has no parameter scales: the values and the sensitivities are linear
        simulator = PetabImporter(petab.v2.Problem.from_yaml(path), output_dir=models).create_simulator()

        def run(theta, tol, sensitivities=True, rows=False):
            if rows:
                raise NotImplementedError("measurement rows of a PEtab v2 problem")
            configure(simulator.solver, tol, sensitivities)
            res = simulator.simulate(dict(theta))
            return [r.status for r in res.rdatas], res.llh, res.sllh, None
    else:
        problem = petab.v1.Problem.from_yaml(path)
        # row positions are the labels
        problem.measurement_df = problem.measurement_df.reset_index(drop=True)
        model = import_petab_problem(problem, output_dir=models)

        def run(theta, tol, sensitivities=True, rows=False):
            solver = model.create_solver()
            configure(solver, tol, sensitivities)
            res = simulate_petab(problem, amici_model=model, solver=solver, problem_parameters=dict(theta),
                                 scaled_parameters=True, scaled_gradients=True)
            got = v1_rows(problem, model, res["rdatas"]) if rows else None
            return [r["status"] for r in res["rdatas"]], res["llh"], res["sllh"], got
    return run


def central_difference(run, theta, ids, tol, agree, halvings):
    """d(-llh)/dtheta by the harness's `Reference.gradient` rule: steps 1e-3 max(|theta_j|, 1e-3) / 2^k until two
    successive columns agree within `agree` (relative, 2-norm)."""

    def nll(t):
        status, llh, _, _ = run(t, tol, sensitivities=False)
        if any(s != 0 for s in status) or not math.isfinite(llh):
            raise RuntimeError("a simulation of the central difference fails")
        return -float(llh)

    def cd(k):
        g = np.empty(len(ids))
        for j, pid in enumerate(ids):
            h = 1e-3 * max(abs(theta[pid]), 1e-3) * 0.5**k
            g[j] = (nll({**theta, pid: theta[pid] + h}) - nll({**theta, pid: theta[pid] - h})) / (2.0 * h)
        return g

    prev, best = cd(0), (math.inf, None, 0)
    for k in range(1, halvings + 1):
        cur = cd(k)
        change = float(np.linalg.norm(cur - prev) / max(np.linalg.norm(cur), 1e-300))
        if change < best[0]:
            best = (change, cur, k)
        prev = cur
        if change <= agree:
            return dict(gradient=dict(zip(ids, cur.tolist())), converged=True, halvings=k, smallest_change=change)
    return dict(gradient=dict(zip(ids, best[1].tolist())), converged=False, halvings=halvings,
                smallest_change=best[0])


def main():
    req = json.loads(Path(sys.argv[1]).read_text())
    run = loaded(req["problem"], req["models"])
    rows = bool(req.get("rows"))
    out = {}
    result = dict(version=amici.__version__, points=out)
    for name, theta in sorted(req["points"].items(), key=lambda kv: kv[0] != "seeded"):
        try:
            per = {}
            for tol in req["tolerances"]:
                status, llh, sllh, got = run(theta, tol, rows=rows)
                bad = [s for s in status if s != 0]
                if bad or not math.isfinite(llh) or sllh is None:
                    raise RuntimeError(f"the simulation at tolerance {tol:g} fails (status {bad[:1]})")
                per[str(tol)] = dict(llh=float(llh), sllh={k: float(v) for k, v in sllh.items()})
                if got is not None:
                    per[str(tol)].update(simulation=got[0], sigma=got[1])
        except Exception as e:
            if name == "seeded" or rows:
                raise
            print(f"point {name} not available: {type(e).__name__}", file=sys.stderr)
            continue
        out[name] = per
        Path(req["out"]).write_text(json.dumps(result))
    if req.get("fd"):
        fd = req["fd"]
        result["fd"] = central_difference(run, req["points"][fd["point"]], fd["ids"], req["tolerances"][0],
                                          fd["agree"], fd["halvings"])
        Path(req["out"]).write_text(json.dumps(result))


if __name__ == "__main__":
    main()
