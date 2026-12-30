"""sbmlsim 0.84.0 and the core side by side on an invented PEtab problem (nothing from data/): a start out of time,
``fit_residual``, and the run files. Needs sbmlsim (the reference environment), skipped without:

    PYTHONPATH=python .ref-env-074/bin/python -m pytest python/tests/test_sbmlsim_fit.py
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sbmlsim")

from sbmlsim.fit.options import ObjectiveType, OptimizationAlgorithmType, ResidualType, SamplingType  # noqa: E402
from sbmlsim.fit.petab_v2.conversion import convert_v1  # noqa: E402
from sbmlsim.fit.petab_v2.reader import from_petab  # noqa: E402
from sbmlsim.fit.result import OptimizationResult  # noqa: E402
from sbmlsim.fit.runner import run_optimization  # noqa: E402

from phoskintime_core import runs  # noqa: E402
from phoskintime_core.backend import load_petab  # noqa: E402

# A is constant (no reaction changes it), so both integrators give it exactly; C only gives the model a reaction
SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
<model id="flat"><listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>
<listOfSpecies>
<species id="A" compartment="cell" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false"
  constant="false"/>
<species id="C" compartment="cell" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false"
  constant="false"/></listOfSpecies>
<listOfParameters><parameter id="k" value="0.5" constant="true"/><parameter id="A0" value="2" constant="true"/>
<parameter id="ln_g" value="0" constant="true"/></listOfParameters>
<listOfInitialAssignments><initialAssignment symbol="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>A0</ci>
</math></initialAssignment></listOfInitialAssignments>
<listOfReactions><reaction id="r" reversible="false" fast="false"><listOfReactants><speciesReference species="C"
  stoichiometry="1" constant="true"/></listOfReactants><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
<apply><times/><ci>k</ci><ci>C</ci></apply></math></kineticLaw></reaction></listOfReactions></model></sbml>
"""
PARAMETERS = [
    {"parameterId": "k", "parameterScale": "log10", "lowerBound": 0.01, "upperBound": 10, "nominalValue": 0.5,
     "estimate": 1, "objectivePriorType": "parameterScaleNormal", "objectivePriorParameters": "-0.3;0.5"},
    {"parameterId": "A0", "parameterScale": "lin", "lowerBound": 0.5, "upperBound": 5, "nominalValue": 2,
     "estimate": 1, "objectivePriorType": "normal", "objectivePriorParameters": "2;1"},
    {"parameterId": "ln_g", "parameterScale": "lin", "lowerBound": -3, "upperBound": 3, "nominalValue": 0,
     "estimate": 1, "objectivePriorType": "uniform", "objectivePriorParameters": "-3;3"},
]
TIMES = (0.5, 1.0, 2.0, 3.0, 5.0)


def _table(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def _write(folder: Path, shift: float = 0.0) -> Path:
    """PEtab v1 problem; ``shift`` is added to the data of ``ob`` (-mean: data of the mean 0)."""
    folder.mkdir(parents=True)
    (folder / "model.xml").write_text(SBML)
    _table(folder / "observables.tsv", [
        {"observableId": "oa", "observableFormula": "A * exp(ln_g)", "noiseFormula": "0.1"},
        {"observableId": "ob", "observableFormula": "A * k", "noiseFormula": "0.2"}])
    _table(folder / "parameters.tsv", PARAMETERS)
    meas = [{"observableId": "oa", "simulationConditionId": "c1", "time": t, "measurement": 1.7 + 0.1 * math.sin(t)}
            for t in TIMES]
    ob = [1.0 + 0.3 * math.cos(t) for t in TIMES]
    if shift:
        ob = [-2.0, -1.0, 0.0, 1.0, 2.0]
    meas += [{"observableId": "ob", "simulationConditionId": "c1", "time": t, "measurement": v}
             for t, v in zip(TIMES, ob)]
    _table(folder / "measurements.tsv", meas)
    _table(folder / "conditions.tsv", [{"conditionId": "c1"}])
    (folder / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n")
    return folder


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("petab")
    v1 = _write(root / "v1")
    convert_v1(v1 / "problem.yaml", root / "v2")
    return v1, next((root / "v2").glob("*.yaml"))


def _pair(folders, **changes):
    """(sbmlsim problem, sbmlsim settings, core problem), both initialised with the same settings."""
    v1, v2 = folders
    problem, settings = from_petab(v2)
    settings = dataclasses.replace(settings, **changes)
    problem.initialize(settings)
    core = load_petab(v1)[0]
    core.initialize(settings)
    return problem, settings, core


X = ([math.log10(0.6), math.log10(2.2), 0.1], [math.log10(2.0), math.log10(1.1), -0.4])


@pytest.mark.parametrize("residual", [ResidualType.ABSOLUTE, ResidualType.NORMALIZED])
def test_residuals_are_sbmlsims(folders, residual):
    problem, _, core = _pair(folders, residual=residual)
    for x in X:
        ours, theirs = core.residuals(np.array(x)), problem.residuals(np.array(x))
        # the measurement rows (the ones ``fit_residual`` forms): sbmlsim's are, per observable, its data and then a
        # constant row of the noise per point, the prior rows last; the two sides' prior rows differ by construction
        # (the costs agree)
        n = len(TIMES)
        np.testing.assert_allclose(ours[: 2 * n], np.r_[theirs[:n], theirs[2 * n : 3 * n]], rtol=1e-12, atol=0.0)
        assert core.cost_least_square(np.array(x)) == pytest.approx(problem.cost_least_square(np.array(x)), rel=1e-12)


@pytest.mark.parametrize("residual", [ResidualType.ABSOLUTE_TO_BASELINE, ResidualType.NORMALIZED_TO_BASELINE])
def test_residuals_to_the_baseline_raise_sbmlsims_error(folders, residual):
    with pytest.raises(ValueError) as theirs:
        _pair(folders, residual=residual)
    v1, v2 = folders
    settings = dataclasses.replace(from_petab(v2)[1], residual=residual)
    with pytest.raises(ValueError) as ours:
        load_petab(v1)[0].initialize(settings)
    assert str(ours.value) == str(theirs.value)


def test_normalized_residuals_refuse_data_of_mean_zero(tmp_path):
    v1 = _write(tmp_path / "v1", shift=1.0)
    convert_v1(v1 / "problem.yaml", tmp_path / "v2")
    problem, settings = from_petab(next((tmp_path / "v2").glob("*.yaml")))
    settings = dataclasses.replace(settings, residual=ResidualType.NORMALIZED)
    with pytest.raises(ValueError, match="normalized residuals require training data with a nonzero mean"):
        problem.initialize(settings)
    with pytest.raises(ValueError, match="observable 'ob'.*normalized residuals require training data with a nonzero"):
        load_petab(v1)[0].initialize(settings)


def test_a_start_out_of_time(folders, tmp_path):
    problem, settings, core = _pair(folders)
    run_optimization(problem, settings, size=1, seed=1, n_cores=1, timeout=0.0, sampling=SamplingType.START,
                     runs_dir=tmp_path, show_progress=False)
    theirs = runs.read_runs(tmp_path)[0]["fits"][0]
    out = core.fit(max_seconds=0.0)
    row = out["starts"][0]
    assert out["options"]["max_seconds"] == 0.0 and row["status"] == "max_time" and not row["converged"]
    runs.store_run(core, row, tmp_path, 1, options=out["options"])
    ours = runs.read_runs(tmp_path)[1]["fits"][0]
    for key in ("success", "status", "message", "nfev"):
        assert ours[key] == theirs[key], key
    assert ours["status"] == "MaxTime" and ours["success"] is False
    np.testing.assert_allclose(ours["x"], theirs["x"], rtol=1e-12)
    assert ours["cost"] == pytest.approx(theirs["cost"], rel=1e-12)


def test_run_files(folders, tmp_path):
    problem, settings, core = _pair(folders)
    theirs = tmp_path / "theirs"
    run_optimization(problem, settings, size=2, seed=1, n_cores=1, runs_dir=theirs, show_progress=False)
    # the writer: sbmlsim's record in, sbmlsim's bytes out
    for k, record in runs.read_runs(theirs).items():
        path = runs.write_run(tmp_path / "copy", record["sid"], opid=record["opid"], parameters=record["parameters"],
                              fit=record["fits"][0], settings=record["settings"], units=record["units"])
        assert path.read_bytes() == (theirs / f"{record['sid']}.json").read_bytes(), k
    # the records of the core's problem are sbmlsim's
    parameters, record_settings = runs.problem_records(core)
    first = runs.read_runs(theirs)[0]
    assert json.dumps(parameters) == json.dumps(first["parameters"])
    assert json.dumps(record_settings) == json.dumps(first["settings"])
    # a resumed fit: the core runs the missing run into sbmlsim's folder, sbmlsim reads and combines it
    assert runs.missing_runs(theirs, 4) == [2, 3]
    out = core.fit(np.array([[0.7, 1.5, 0.2]]))
    runs.store_run(core, out["starts"][0], theirs, 3, options=out["options"])
    assert runs.run_indices(theirs) == [0, 1, 3] and runs.missing_runs(theirs, 4) == [2]
    result = OptimizationResult.from_directory(theirs)
    assert result.size == 3
    best = result.df_fits[result.df_fits.run == 2].iloc[0]  # sbmlsim's run column: the position, file 3 here
    assert bool(best["success"]) and best["message"] == out_message(theirs, 3)
    assert best["k"] == pytest.approx(out["starts"][0]["values"]["k"])


def out_message(directory: Path, k: int) -> str:
    return runs.read_runs(directory)[k]["fits"][0]["message"]


def test_a_failed_run_is_written_as_sbmlsims(folders, tmp_path):
    from scipy.optimize import OptimizeResult

    problem, settings, _ = _pair(folders)
    fit = OptimizeResult(x=None, x0=np.array([0.5, 2.0, 0.0]), cost=float("inf"), success=False, status=-1,
                         message="RuntimeError: nope", nfev=0, njev=0, duration=0.25)
    OptimizationResult.write_run(tmp_path / "a", problem.parameters, fit, [], "p_run_0", opid="p", settings=settings,
                                 units=problem.parameter_units, optimizer_of="python")
    theirs = (tmp_path / "a" / "p_run_0.json").read_bytes()
    record = json.loads(theirs)
    ours = runs.write_run(tmp_path / "b", "p_run_0", opid="p", parameters=record["parameters"], fit=fit,
                          settings=record["settings"], units=record["units"], optimizer_of="python")
    assert ours.read_bytes() == theirs


#: sbmlsim's arguments and the run keyword of a differential evolution: its defaults, settings given in another order
#: than the defaults', no polish at the generations' cap, out of time
DE_CASES = ({}, {"popsize": 7, "mutation": (0.4, 0.9), "tol": 0.02}, {"polish": False, "maxiter": 1}, {"timeout": 0.0})


@pytest.mark.parametrize("case", DE_CASES, ids=("defaults", "settings", "no-polish", "out-of-time"))
def test_runs_of_a_differential_evolution(folders, tmp_path, case):
    de = OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION
    problem, settings, core = _pair(folders)
    run_optimization(problem, settings, size=2, seed=1, n_cores=1, algorithm=de, runs_dir=tmp_path / "theirs",
                     show_progress=False, **case)
    theirs = runs.read_runs(tmp_path / "theirs")
    for k, record in theirs.items():  # the writer: sbmlsim's record in, sbmlsim's bytes out
        path = runs.write_run(tmp_path / "copy", record["sid"], opid=record["opid"], parameters=record["parameters"],
                              fit=record["fits"][0], settings=record["settings"], units=record["units"])
        assert path.read_bytes() == (tmp_path / "theirs" / f"{record['sid']}.json").read_bytes(), k

    arguments = {("max_seconds" if key == "timeout" else key): v for key, v in case.items()}
    out = core.fit(algorithm=de, size=2, seed=1, **arguments)
    assert [row["run"] for row in out["starts"]] == [0, 1]
    for k, row in enumerate(out["starts"]):
        runs.store_run(core, row, tmp_path / "ours", k, options=out["options"])
    ours = runs.read_runs(tmp_path / "ours")
    for k in (0, 1):
        a, b = ours[k]["fits"][0], theirs[k]["fits"][0]
        assert list(a) == list(b), k  # the keys and their order
        assert list(a["optimizer_kwargs"]) == list(b["optimizer_kwargs"])
        assert {**a["optimizer_kwargs"], "jacobian": None} == {**b["optimizer_kwargs"], "jacobian": None}
        for key in ("x0", "algorithm", "status", "message", "success"):
            assert a[key] == b[key], (k, key)
        if "timeout" in case or case.get("maxiter") == 1:
            assert a["nfev"] == b["nfev"]  # the populations alone, no polish
        else:
            assert a["cost"] == pytest.approx(b["cost"], rel=1e-5)
    result = OptimizationResult.from_directory(tmp_path / "ours")
    assert result.size == 2 and len(result.df_fits) == 2
    # resume: a run alone is that run of the whole fit
    again = core.fit(algorithm=de, size=2, seed=1, indices=[1], **arguments)
    assert [row["run"] for row in again["starts"]] == [1]
    if "timeout" not in case:
        assert again["starts"][0]["x"].tobytes() == out["starts"][1]["x"].tobytes()


def _write_two_sets(folder: Path, noise: dict[str, str], priors: bool) -> Path:
    """Two conditions (data sets) of two observables, one on the log10 scale; ``noise``: each one's formula."""
    folder.mkdir(parents=True)
    (folder / "model.xml").write_text(SBML.replace('<parameter id="ln_g" value="0" constant="true"/>',
                                                   '<parameter id="ln_g" value="0" constant="true"/>'
                                                   '<parameter id="dose" value="1" constant="true"/>'))
    _table(folder / "observables.tsv", [
        {"observableId": "oa", "observableFormula": "A * exp(ln_g) * dose", "observableTransformation": "lin",
         "noiseFormula": noise["oa"]},
        {"observableId": "ob", "observableFormula": "A * k * dose", "observableTransformation": "log10",
         "noiseFormula": noise["ob"]}])
    rows = [{**p, "objectivePriorType": p["objectivePriorType"] if priors else "",
             "objectivePriorParameters": p["objectivePriorParameters"] if priors else ""} for p in PARAMETERS]
    rows += [{"parameterId": f, "parameterScale": "log10", "lowerBound": 1e-3, "upperBound": 10, "nominalValue": 0.3,
              "estimate": 1, "objectivePriorType": "", "objectivePriorParameters": ""}
             for f in noise.values() if f.startswith("sd_")]
    _table(folder / "parameters.tsv", rows)
    _table(folder / "conditions.tsv", [{"conditionId": "c1", "dose": 1}, {"conditionId": "c2", "dose": 2.5}])
    _table(folder / "measurements.tsv",
           [{"observableId": o, "simulationConditionId": c, "time": t, "measurement": v * d * (1 + 0.1 * math.sin(t))}
            for c, d in (("c1", 1.0), ("c2", 2.5)) for o, v in (("oa", 1.7), ("ob", 0.9)) for t in TIMES])
    (folder / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n")
    return folder


@pytest.mark.parametrize("objective", [ObjectiveType.LIKELIHOOD, ObjectiveType.POSTERIOR], ids=("likelihood", "posterior"))
@pytest.mark.parametrize("data", ["one-set", "two-sets"])
def test_cost_constant_with_fixed_noise(folders, tmp_path, data, objective):
    """½ Σ r² of the core's rows plus ``cost_constant`` is ½ Σ r² of sbmlsim's."""
    if data == "two-sets":
        v1 = _write_two_sets(tmp_path / "v1", {"oa": "0.1", "ob": "0.2"}, priors=True)
        convert_v1(v1 / "problem.yaml", tmp_path / "v2")
        folders = v1, next((tmp_path / "v2").glob("*.yaml"))
    problem, _, core = _pair(folders, objective=objective)
    constants = []
    for x in X:
        ours, theirs = core.residuals(np.array(x)), problem.residuals(np.array(x))
        constants.append(core.cost_constant(np.array(x)))
        assert 0.5 * ours @ ours + constants[-1] == pytest.approx(0.5 * theirs @ theirs, rel=1e-12)
    assert constants[0] == pytest.approx(constants[1], rel=1e-14)
    assert core.cost_constant() == pytest.approx(constants[0], rel=1e-14)


@pytest.mark.parametrize("noise", [{"oa": "sd_oa", "ob": "sd_ob"}, {"oa": "0.1", "ob": "sd_ob"}],
                         ids=("estimated", "mixed"))
def test_cost_constant_with_estimated_noise(tmp_path, noise):
    """The core's own ``cost`` (its scale rows included) plus ``cost_constant`` is sbmlsim's ½ Σ r²."""
    from phoskintime_core import _core

    v1 = _write_two_sets(tmp_path / "v1", noise, priors=False)
    convert_v1(v1 / "problem.yaml", tmp_path / "v2")
    problem, settings = from_petab(next((tmp_path / "v2").glob("*.yaml")))
    problem.initialize(dataclasses.replace(settings, objective=ObjectiveType.LIKELIHOOD, relative_tolerance=1e-10,
                                           absolute_tolerance=1e-12))
    core = _core.Problem.from_petab(v1 / "problem.yaml")
    for k, a0, ln_g, sd in ((0.6, 2.2, 0.1, 0.25), (2.0, 1.1, -0.4, 0.05)):
        values = {"k": k, "A0": a0, "ln_g": ln_g, "sd_oa": sd, "sd_ob": 2 * sd}
        e = core.evaluate(core.to_scale(np.array([values[p] for p in core.parameter_ids])), rtol=1e-10, atol=1e-12)
        theirs = problem.residuals(problem.to_scale(np.array([values[p.pid] for p in problem.parameters])))
        assert e["cost"] + e["cost_constant"] == pytest.approx(0.5 * theirs @ theirs, rel=1e-12)
