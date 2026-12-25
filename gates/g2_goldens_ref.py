"""The G2 goldens' reference (ACCEPTANCE.md, owner decision 2026-12-25): PhosKinTime v0.7.4 itself, run on each
golden's inputs. Integration-dependent values at rtol = atol = 1e-12; its derivative code (rhs Jacobian) and its
right-hand side on the golden's points; prior terms from its objective.

Only v0.7.4's own code computes a value here (its capture functions under ``tests/golden``, its conformance suite, the
reaction of its gate-1 test). Used by ``gates/g2_goldens.py`` in one process per case; nothing is written outside the
case's scratch folder.
"""
from __future__ import annotations

import importlib.metadata
import math
from contextlib import contextmanager

REF_TOL = 1e-12  # rtol = atol of every reference integration
MAX_STEPS = 10_000_000  # conformance / gate-1 roadrunner at 1e-12: a step limit, not a tolerance


def version() -> str:
    v = importlib.metadata.version("phoskintime")
    if v != "0.7.4":
        raise RuntimeError(f"the reference environment has phoskintime {v}, not 0.7.4")
    return v


@contextmanager
def tight(prob):
    """PhosKinTime's objectives of ``prob`` built inside the block integrate at ``REF_TOL``; the settings and the
    cached objectives are restored / dropped afterwards (the PEtab export keeps its defaults)."""
    from phoskintime.networkmodel.run import config as cfg

    version()
    was = cfg.ODE_REL_TOL, cfg.ODE_ABS_TOL
    cfg.ODE_REL_TOL = cfg.ODE_ABS_TOL = REF_TOL
    prob._objectives.clear()
    try:
        obj = prob.numpy_objective()
        parts = [p for _, p, _ in getattr(obj, "parts", [])] or [obj]
        if any((o.tol["rtol"], o.tol["atol"]) != (REF_TOL, REF_TOL) for o in parts):
            raise RuntimeError("the reference tolerance did not reach PhosKinTime's objective")
        yield obj
    finally:
        cfg.ODE_REL_TOL, cfg.ODE_ABS_TOL = was
        prob._objectives.clear()


def terms(prob, theta) -> dict:
    """``Problem.terms`` at θ, tight, in the goldens' record form (``float.hex``)."""
    from tests.golden.capture_objective_rows import _terms_hex

    with tight(prob):
        return _terms_hex(prob.terms(theta))


def rows(prob, thetas) -> list[dict]:
    """``capture_objective_rows._at`` per θ, tight (a θ the solver refuses: ``{"error": ...}``)."""
    from tests.golden import capture_objective_rows as cr

    with tight(prob):
        return [cr._at(prob, th) for th in thetas]


def family(prob, rhs: dict, theta_start, theta_2) -> dict:
    """What ``tests/golden/capture.py`` records of one family, on the golden's inputs: dy/dt and roadrunner's
    Jacobian at the stored points (θ_start), the objective at the stored θ, the predictions and the bounds."""
    import numpy as np

    from phoskintime.networkmodel.fit.objective_np import predict_observables
    from phoskintime.networkmodel.model.params import unpack_params
    from phoskintime.networkmodel.sim.simulate_sbml import model_of

    theta = np.asarray(theta_start, float)
    with tight(prob) as obj:
        sysm = prob.sys
        mdl = model_of(sysm)
        with sysm.hold():
            sysm.update(**unpack_params(theta[: obj.n_model], prob.slices))
            points = []
            for p in rhs["points"]:
                y = np.asarray(p["y"], float)
                dy = mdl.rates(sysm, float(p["t"]), y)
                J = np.asarray(mdl.rr.getFullJacobian(), float)[np.ix_(mdl._order, mdl._order)]
                points.append({"t": p["t"], "y": p["y"], "dydt": [float(v) for v in dy],
                               "jacobian": J.tolist()})
        state_map = list(mdl.state_map)
        at = {n: terms_in(prob, th) for n, th in (("start", theta_start), ("2", theta_2))}
        t, Y = obj.trajectory(theta)
        preds = predict_observables(Y, prob.loss_data, prob.data_mode)
    return {
        "state_map": state_map,
        "points": points,
        "objective": at,
        "times": [float(v) for v in t],
        "modalities": {m: {"pred": np.asarray(p, float).ravel().tolist(), "obs": np.asarray(o, float).ravel().tolist(),
                           "w": np.asarray(w, float).ravel().tolist()} for m, (p, o, w) in preds.items()},
        "bounds": {"parameter_names": [str(n) for n in prob.parameter_names],
                   "lower": np.asarray(prob.lower, float).tolist(), "upper": np.asarray(prob.upper, float).tolist(),
                   "fixed_mask": [bool(v) for v in np.asarray(prob.fixed_mask)]},
    }


def terms_in(prob, theta) -> dict:
    """``terms`` inside an open ``tight`` block."""
    from tests.golden.capture_objective_rows import _terms_hex

    return _terms_hex(prob.terms(theta))


def prior_groups(prob) -> dict:
    """``capture_prior_groups``' record (all variants), tight."""
    from tests.golden import capture_objective_rows as cr
    from tests.golden import capture_prior_groups as cp

    thetas = cr._thetas(prob)
    with tight(prob) as obj:
        off = prob.numpy_objective(prior_off=True)
        rec = {"prior_off": [float(off.value(th)).hex() for th in thetas], "variants": {}}
        for name, (prior, hyper) in cp.variants(prob.prior).items():
            rec["variants"][name] = [cp._at(obj, prior, hyper, th) for th in thetas]
    return rec


def conformance(model, experiments) -> dict:
    """``{scenario: (times, variables, values)}`` of PhosKinTime's conformance suite in libroadrunner, tight."""
    from phoskintime.networkmodel.sim import conformance as cf
    from phoskintime.networkmodel.sim.experiments import times_for
    from phoskintime.networkmodel.sim.run import outputs

    version()
    was = cf.TOLERANCES
    cf.TOLERANCES = {"relative_tolerance": REF_TOL, "absolute_tolerance": REF_TOL}
    out = {}
    try:
        for exp in experiments:
            got = cf.simulate_roadrunner(model, exp)
            times = sorted({float(t) for t in times_for(exp, model)} | {0.0})
            for scenario, values in got.items():
                out[scenario] = (times, list(outputs(model)), values.tolist())
    finally:
        cf.TOLERANCES = was
    return out


def gate1(code: int, work) -> dict:
    """What ``tests/standards/test_sbml_gate1.py`` computes for family ``code``: v0.7.4's SBML of the toy System in
    libroadrunner, its rates at the 200 recorded points and its trajectory (tight)."""
    import numpy as np
    import roadrunner

    from tests.standards import test_sbml_gate1 as g1

    version()
    s, plan, path, res = g1._model(work, code)
    if res["errors"]:
        raise RuntimeError("v0.7.4's SBML of the gate-1 system has errors")
    ref = g1.REFERENCE
    rr = roadrunner.RoadRunner(str(path))
    fl = list(rr.model.getFloatingSpeciesIds())
    order = [fl.index(sp) for sp in plan.state_map]
    rhs = []
    for row, y, t in zip(ref[f"f{code}_params"], ref[f"f{code}_states"], ref[f"f{code}_times"]):
        g1._set_parameters(rr, s, g1._params(code, row))
        rr.model.setTime(float(t))
        state = np.empty(len(fl))
        state[order] = y
        rr.model.setFloatingSpeciesAmounts(state)
        na = rr.getRatesOfChangeNamedArray()
        cols = [c.strip("[]'").rstrip("'") for c in na.colnames]
        rhs.append(np.asarray(na).ravel()[[cols.index(sp) for sp in plan.state_map]].tolist())
    ts = [float(t) for t in ref[f"f{code}_traj_times"]]
    rr = roadrunner.RoadRunner(str(path))
    rr.integrator.relative_tolerance = REF_TOL
    rr.integrator.absolute_tolerance = REF_TOL
    rr.integrator.maximum_num_steps = MAX_STEPS
    rr.timeCourseSelections = ["time"] + list(plan.state_map)
    traj = np.asarray(rr.simulate(times=ts))[:, 1:]
    if not all(map(math.isfinite, traj.ravel())):
        raise RuntimeError("the reference trajectory is not finite")
    return {"states": list(plan.state_map), "rhs": rhs, "times": ts, "traj": traj.tolist()}
