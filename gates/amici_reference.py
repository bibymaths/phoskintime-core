"""ACCEPTANCE.md, "Reader L1: files libroadrunner cannot simulate": AMICI on one SBML file.

    .ref-env-amici/bin/python -I gates/amici_reference.py <file> <work folder> <job json>

The job holds ``names`` (species, parameters, compartments) and ``grid`` (start, end, steps). Prints one JSON line:
``{"values": [[..]]}`` (times x names, species in concentrations unless the file states amounts; non-finite as
strings) or ``{"error": ...}`` when AMICI does not import the file or its run does not report success.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def main(source: str, work: str, job: str) -> dict:
    import amici
    import libsbml
    from amici.importers.sbml import SbmlImporter
    from amici.sim.sundials import run_simulation

    spec = json.loads(job)
    names, (start, end, steps) = spec["names"], spec["grid"]
    name = "l1ref_" + "".join(c if c.isalnum() else "_" for c in Path(source).stem)
    SbmlImporter(source).sbml2amici(name, work, generate_sensitivity_code=False, verbose=False)
    model = amici.import_model_module(name, work).get_model()
    model.set_t0(start)
    model.set_timepoints([start + (end - start) * k / steps for k in range(steps + 1)])
    solver = model.create_solver()
    solver.set_relative_tolerance(1e-12)
    solver.set_absolute_tolerance(1e-12)
    solver.set_max_steps(10**6)
    rdata = run_simulation(model, solver)
    if rdata["status"] != 0:
        return {"error": f"AMICI run status {rdata['status']}"}
    states = list(model.get_state_ids())
    free = dict(zip(model.get_free_parameter_ids(), model.get_free_parameters()))
    fixed = dict(zip(model.get_fixed_parameter_ids(), model.get_fixed_parameters()))
    sbml = libsbml.readSBMLFromFile(source).getModel()
    columns = []
    for n in names:
        if n in states:
            columns.append([float(v) for v in rdata["x"][:, states.index(n)]])
            continue
        if n in free or n in fixed:
            value = free.get(n, fixed.get(n))
        elif sbml.getCompartment(n) is not None:
            value = sbml.getCompartment(n).getSize()
        else:
            return {"error": f"AMICI's model has no variable for {n}"}
        columns.append([float(value)] * (steps + 1))
    rows = [[v if math.isfinite(v) else str(v) for v in row] for row in zip(*columns)]
    return {"values": rows}


if __name__ == "__main__":
    try:
        out = main(*sys.argv[1:4])
    except Exception as exc:  # noqa: BLE001 - recorded
        out = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    print(json.dumps(out))
