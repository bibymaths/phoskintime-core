"""The differential evolution gate (ACCEPTANCE.md): ``optimizer="de"`` against sbmlsim-core's differential evolution on
two invented PEtab problems. Run with the reference environment and the compiled module built (tools/dev_build.sh):

    PYTHONPATH=python .ref-env-074/bin/python gates/de_gate.py [runs]
"""
from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from phoskintime_core import _core

ROOT = Path(__file__).resolve().parent.parent
RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SEED = 1
MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">{}</math>'


def _apply(op: str, *args: str) -> str:
    return f"<apply><{op}/>{''.join(args)}</apply>"


def _ci(name: str) -> str:
    return f"<ci>{name}</ci>"


def chain8():
    """S1 -> S2 -> ... -> S8 -> out."""
    n = 8
    species = {f"S{i}": 1.0 if i == 1 else 0.0 for i in range(1, n + 1)}
    truth = {f"k{i}": 10.0 ** v for i, v in enumerate((0.3, -0.4, 0.1, -0.9, 0.5, -0.2, -0.6, 0.0), 1)}
    bounds = {p: (1e-3, 10.0) for p in truth}
    reactions = [(f"r{i}", [f"S{i}"], [f"S{i + 1}"] if i < n else [], _apply("times", _ci(f"k{i}"), _ci(f"S{i}")))
                 for i in range(1, n + 1)]

    def rhs(_, s, p):
        flux = np.array([p[f"k{i + 1}"] * s[i] for i in range(n)])
        return np.concatenate(([0.0], flux[:-1])) - flux

    return species, truth, bounds, reactions, rhs, [float(t) for t in range(1, 13)]


def cascade24():
    """X_i' = a_i X_{i-1} (1 - X_i) / (K_i + 1 - X_i) - d_i X_i, X_0 = 1."""
    n = 8
    species = {f"X{i}": 0.0 for i in range(1, n + 1)}
    truth, bounds = {}, {}
    for i in range(1, n + 1):
        for name, base, step in (("a", 0.2, 0.31), ("d", -0.3, 0.23), ("K", -0.5, 0.41)):
            truth[f"{name}{i}"] = 10.0 ** (base + 0.4 * math.sin(step * 7 * i))
            bounds[f"{name}{i}"] = (1e-2, 10.0)
    reactions = []
    for i in range(1, n + 1):
        x = _ci(f"X{i}")
        rest = _apply("minus", '<cn>1</cn>', x)
        upstream = _ci(f"X{i - 1}") if i > 1 else "<cn>1</cn>"
        up = _apply("divide", _apply("times", _ci(f"a{i}"), upstream, rest), _apply("plus", _ci(f"K{i}"), rest))
        reactions.append((f"u{i}", [], [f"X{i}"], up))
        reactions.append((f"w{i}", [f"X{i}"], [], _apply("times", _ci(f"d{i}"), x)))

    def rhs(_, s, p):
        out = np.empty(n)
        for i in range(n):
            upstream = s[i - 1] if i else 1.0
            out[i] = p[f"a{i + 1}"] * upstream * (1 - s[i]) / (p[f"K{i + 1}"] + 1 - s[i]) - p[f"d{i + 1}"] * s[i]
        return out

    times = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0]
    return species, truth, bounds, reactions, rhs, times


def _sbml(name, species, truth, reactions) -> str:
    sp = "".join(f'<species id="{s}" compartment="cell" initialConcentration="{v}" hasOnlySubstanceUnits="false" '
                 'boundaryCondition="false" constant="false"/>' for s, v in species.items())
    par = "".join(f'<parameter id="{p}" value="{v!r}" constant="true"/>' for p, v in truth.items())

    def refs(tag, names):
        if not names:
            return ""
        body = "".join(f'<speciesReference species="{s}" stoichiometry="1" constant="true"/>' for s in names)
        return f"<{tag}>{body}</{tag}>"

    def modifiers(used, math_):
        names = [s for s in species if f"<ci>{s}</ci>" in math_ and s not in used]
        if not names:
            return ""
        return "<listOfModifiers>" + "".join(f'<modifierSpeciesReference species="{s}"/>' for s in names) + "</listOfModifiers>"

    rx = "".join(
        f'<reaction id="{r}" reversible="false" fast="false">{refs("listOfReactants", a)}{refs("listOfProducts", b)}'
        f'{modifiers(a + b, m)}<kineticLaw>{MATH.format(m)}</kineticLaw></reaction>' for r, a, b, m in reactions)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" '
            f'version="1">\n<model id="{name}"><listOfCompartments><compartment id="cell" size="1" constant="true"/>'
            f'</listOfCompartments><listOfSpecies>{sp}</listOfSpecies><listOfParameters>{par}</listOfParameters>'
            f'<listOfReactions>{rx}</listOfReactions></model></sbml>\n')


def _table(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def write_problem(name: str, make, folder: Path) -> Path:
    species, truth, bounds, reactions, rhs, times = make()
    folder.mkdir(parents=True)
    (folder / "model.xml").write_text(_sbml(name, species, truth, reactions))
    sol = solve_ivp(rhs, (0.0, times[-1]), list(species.values()), t_eval=times, args=(truth,), method="LSODA",
                    rtol=1e-12, atol=1e-14)
    assert sol.success
    _table(folder / "observables.tsv",
           [{"observableId": f"o_{s}", "observableFormula": s, "noiseFormula": "0.01"} for s in species])
    _table(folder / "parameters.tsv",
           [{"parameterId": p, "parameterScale": "log10", "lowerBound": bounds[p][0], "upperBound": bounds[p][1],
             "nominalValue": truth[p], "estimate": 1} for p in truth])
    _table(folder / "measurements.tsv",
           [{"observableId": f"o_{s}", "simulationConditionId": "c1", "time": t,
             "measurement": float(sol.y[i, k]) + 0.01 * math.sin(7.3 * k + 2.9 * i + 1.0)}
            for i, s in enumerate(species) for k, t in enumerate(times)])
    _table(folder / "conditions.tsv", [{"conditionId": "c1"}])
    (folder / "problem.yaml").write_text(
        "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- condition_files: [conditions.tsv]\n"
        "  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n  sbml_files: [model.xml]\n")
    return folder / "problem.yaml"


def reference_runs(v1: Path, work: Path):
    from sbmlsim.fit.options import OptimizationAlgorithmType
    from sbmlsim.fit.petab_v2.conversion import convert_v1
    from sbmlsim.fit.petab_v2.reader import from_petab
    from sbmlsim.fit.runner import run_optimization

    convert_v1(v1, work / "v2")
    problem, settings = from_petab(next((work / "v2").glob("*.yaml")))
    t = time.perf_counter()
    result = run_optimization(problem, settings, size=RUNS, seed=SEED, n_cores=1,
                              algorithm=OptimizationAlgorithmType.DIFFERENTIAL_EVOLUTION, runs_dir=work / "runs",
                              show_progress=False)
    seconds = time.perf_counter() - t
    ids = [p.pid for p in problem.parameters]
    assert len(result.fits) == RUNS
    return ids, result.fits, seconds


def main() -> int:
    out = {"runs": RUNS, "seed": SEED, "rule": "core <= sbmlsim * (1 + 1e-6), best and median", "problems": {}}
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for name, make in (("chain8", chain8), ("cascade24", cascade24)):
            work = Path(tmp) / name
            v1 = write_problem(name, make, work / "v1")
            core = _core.Problem.from_petab(v1)
            ids, fits, ref_seconds = reference_runs(v1, work)
            core_ids = list(core.parameter_ids)
            assert sorted(ids) == sorted(core_ids), (ids, core_ids)
            tight = {"rtol": 1e-10, "atol": 1e-12}

            def cost(x):
                return float(core.evaluate(x, **tight)["cost"])

            theirs = []
            for f in fits:
                values = dict(zip(ids, np.asarray(f["x"], dtype=float)))
                theirs.append(cost(core.to_scale(np.array([values[p] for p in core_ids]))))
            starts = np.zeros((RUNS, len(core_ids)))
            runs = {}
            for threads in (1, 8, 16):
                t = time.perf_counter()
                runs[threads] = core.fit(starts, optimizer="de", de_seed=SEED, threads=threads)
                runs[threads]["wall"] = time.perf_counter() - t
            key = {k: [(s["x"].tobytes(), s["cost"], s["residual_evals"], s["jacobian_evals"], s["status"])
                       for s in f["starts"]] for k, f in runs.items()}
            invariant = key[1] == key[8] == key[16]
            # one member at a time (de_lanes=1) against the lanes of the default: the same bits
            alone = {threads: core.fit(starts, optimizer="de", de_seed=SEED, de_lanes=1, threads=threads)
                     for threads in (1, 8, 16)}
            same = all([(s["x"].tobytes(), s["cost"], s["residual_evals"], s["jacobian_evals"], s["status"])
                        for s in f["starts"]] == key[1] for f in alone.values())
            ours = [cost(s["x"]) for s in runs[1]["starts"]]
            best = (min(ours), min(theirs))
            median = (float(np.median(ours)), float(np.median(theirs)))
            passed = best[0] <= best[1] * (1 + 1e-6) and median[0] <= median[1] * (1 + 1e-6)
            ok = ok and passed and invariant and same
            out["problems"][name] = {
                "parameters": len(core_ids),
                "truth_cost": cost(core.to_scale(np.array([make()[1][p] for p in core_ids]))),
                "core": {"costs": ours, "best": best[0], "median": median[0],
                         "status": [s["status"] for s in runs[1]["starts"]],
                         "residual_evals": [s["residual_evals"] for s in runs[1]["starts"]],
                         "wall_seconds_1_8_16": [runs[k]["wall"] for k in (1, 8, 16)]},
                "sbmlsim": {"costs": theirs, "best": best[1], "median": median[1],
                            "status": [f["status"] for f in fits], "nfev": [f["nfev"] for f in fits],
                            "wall_seconds": ref_seconds},
                "cost_gate": "pass" if passed else "fail",
                "thread_invariance": "pass" if invariant else "fail",
                "lanes_same_bits": "pass" if same else "fail",
            }
            print(name, {k: out["problems"][name][k] for k in ("cost_gate", "thread_invariance", "lanes_same_bits", "truth_cost")},
                  "core best/median", best[0], median[0], "sbmlsim", best[1], median[1], flush=True)
    out["result"] = "pass" if ok else "fail"
    if RUNS >= 10:
        (ROOT / "gates" / "results" / "de_gate.json").write_text(json.dumps(out, indent=1) + "\n")
    print("result", out["result"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
