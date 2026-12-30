"""Gate S (ACCEPTANCE.md): SED-ML and COMBINE/OMEX (`pkt-standards`) on the BioSimulators test suite's SBML archives.

E: each archive read, written and read again; each SED-ML file read, written and read again. N: every table the core
produces against libroadrunner (CVODE, rtol = atol = 1e-12; forward Euler against libroadrunner's Euler at the same
step), the SED-ML read by python-libsedml. H, for information only: the same tables against the archive's
`reports.h5`. The SED-ML specification's examples are run for information (no verdict).

Run with the reference environment's Python (libroadrunner, python-libsedml, h5py) and the core's module built into
`python/` (tools/dev_build.sh):

    <ref python> -I gates/sedml.py --bts <Biosimulators_test_suite> [--spec <sed-ml>] --work <dir> [--out <json>]

The result file holds names relative to the two checkouts, no local paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import libsbml
import libsedml
import numpy as np
import roadrunner

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from phoskintime_core import omex, sedml  # noqa: E402

CORE = {"rtol": 1e-12, "atol": 1e-14, "max_steps": 100_000_000}
REL, FLOOR = 1e-6, 1e-10


def judge(core: np.ndarray, ref: np.ndarray) -> dict:
    """The G1 rule on one data set: `max |core - ref| <= 1e-6 max |ref| + 1e-10`, NaN where the other is NaN."""
    if core.shape != ref.shape:
        return {"pass": False, "why": f"shape {list(core.shape)} against {list(ref.shape)}"}
    nan = np.isnan(ref)
    if not np.array_equal(np.isnan(core), nan):
        return {"pass": False, "why": "NaN positions differ"}
    scale = float(np.max(np.abs(ref[~nan]), initial=0.0))
    error = float(np.max(np.abs(core[~nan] - ref[~nan]), initial=0.0))
    bound = REL * scale + FLOOR
    return {"pass": error <= bound, "error_over_bound": error / bound}


def summary(sets: dict) -> dict:
    failed = sorted(k for k, v in sets.items() if not v["pass"])
    worst = max((v.get("error_over_bound", float("inf")) for v in sets.values()), default=None)
    return {"sets": len(sets), "failed": len(failed), "worst_error_over_bound": worst,
            "failed_sets": {k: sets[k] for k in failed[:12]}}


# ---- E ----

def check_formats(archive: Path, work: Path) -> dict:
    first = omex.read(archive)
    extracted = work / "extracted"
    omex.extract(archive, extracted)
    entries = [{**c, "file": extracted / c["location"]} for c in first["contents"]
               if c["location"] not in (".", "manifest.xml")]
    again = work / "again.omex"
    omex.write(again, entries)
    second = omex.read(again)
    listed = lambda r: sorted((c["location"], c["format"], c["master"]) for c in r["contents"]
                              if c["location"] not in (".", "manifest.xml"))
    with zipfile.ZipFile(archive) as a, zipfile.ZipFile(again) as b:
        same_bytes = all(a.read(c["location"]) == b.read(c["location"]) for c in first["contents"]
                         if c["location"] not in (".", "manifest.xml"))
    documents = {}
    for c in first["contents"]:
        if "sed-ml" in c["format"]:
            try:
                doc = sedml.read(extracted / c["location"])
                documents[c["location"]] = "equal" if sedml.read(sedml.write(doc)) == doc else "differs"
            except Exception as err:  # noqa: BLE001 - a refusal is recorded with its message
                documents[c["location"]] = f"refused: {err}"
    return {"entries_bytes_equal": same_bytes, "manifest_equal": listed(first) == listed(second),
            "metadata_equal": first["metadata"] == second["metadata"], "sedml": documents}


# ---- the reference: libsedml reads, libroadrunner runs ----

def change_model(text: str, changes) -> str:
    """`changeAttribute` changes applied with ElementTree (the only kind these archives have)."""
    root = ET.fromstring(text)
    uri = root.tag.split("}")[0].strip("{")
    for change in changes:
        if change.getElementName() != "changeAttribute":
            raise ValueError(f"reference: change {change.getElementName()} is not handled")
        path, attribute = change.getTarget().rsplit("/@", 1)
        steps = path.lstrip("/").split("/")[1:]
        found = root.findall("./" + "/".join(steps).replace("sbml:", "{%s}" % uri))
        if not found:
            raise ValueError(f"reference: target {change.getTarget()} selects nothing")
        for element in found:
            element.set(attribute, change.getNewValue())
    ET.register_namespace("", uri)
    return ET.tostring(root, encoding="unicode")


def selection(model: libsbml.Model, variable) -> str:
    if variable.getSymbol():
        return "time"
    ident = variable.getTarget().split("@id=")[1][1:].split("]")[0][:-1]
    species = model.getSpecies(ident)
    if species is not None and not species.getHasOnlySubstanceUnits():
        return f"[{ident}]"
    return ident


class NotRun(Exception):
    """A fixed-step method the reference cannot run at the same step (ACCEPTANCE.md S, owner 2026-12-30)."""


def kisao(sim) -> int:
    return int(sim.getAlgorithm().getKisaoID().split(":")[1]) if sim.isSetAlgorithm() else 19


def integrate(rr: roadrunner.RoadRunner, sim, times: list) -> None:
    """The reference's integrator for one time course: CVODE, or the same fixed-step method at the same step."""
    method = kisao(sim)
    if method == 30:
        algorithm = sim.getAlgorithm()
        parameters = {p.getKisaoID(): p.getValue() for p in (algorithm.getAlgorithmParameter(i)
                                                             for i in range(algorithm.getNumAlgorithmParameters()))}
        step = float(parameters["KISAO:0000483"])
        counts = {(b - a) / step for a, b in zip(times, times[1:])}
        n = round(min(counts))
        if n < 1 or any(abs(c - n) > 1e-9 * n for c in counts):
            raise NotRun(f"the step {step} does not divide every output interval")
        rr.setIntegrator("euler")
        rr.integrator.setValue("subdivision_steps", n)
    elif method in (31, 32):
        raise NotRun(f"libroadrunner has no integrator for the fixed-step KiSAO {method}")
    else:
        rr.setIntegrator("cvode")
        rr.integrator.relative_tolerance = 1e-12
        rr.integrator.absolute_tolerance = 1e-12
        rr.integrator.maximum_num_steps = 10_000_000


def reference(sedml_file: Path) -> dict:
    """`output id -> data set id -> values`, for every output whose tasks are uniform time courses."""
    doc = libsedml.readSedMLFromFile(str(sedml_file))
    tasks = {}
    for i in range(doc.getNumTasks()):
        task = doc.getTask(i)
        model = doc.getModel(task.getModelReference())
        sim = doc.getSimulation(task.getSimulationReference())
        tasks[task.getId()] = (model, sim)
    traces: dict = {}

    def trace(task_id: str, variable) -> np.ndarray:
        if task_id not in traces:
            model, sim = tasks[task_id]
            text = change_model((sedml_file.parent / model.getSource()).read_text(encoding="utf-8"),
                                [model.getChange(i) for i in range(model.getNumChanges())])
            sbml = libsbml.readSBMLFromString(text).getModel().clone()
            wanted = []
            for g in range(doc.getNumDataGenerators()):
                generator = doc.getDataGenerator(g)
                for v in range(generator.getNumVariables()):
                    var = generator.getVariable(v)
                    if var.getTaskReference() == task_id:
                        name = selection(sbml, var)
                        if name not in wanted:
                            wanted.append(name)
            rr = roadrunner.RoadRunner(text)
            start, first, end = sim.getInitialTime(), sim.getOutputStartTime(), sim.getOutputEndTime()
            steps = sim.getNumberOfSteps()
            times = [first + (end - first) * i / steps for i in range(steps + 1)]
            lead = [start] if start < first else []
            integrate(rr, sim, lead + times)
            result = np.array(rr.simulate(times=lead + times, selections=wanted))[len(lead):]
            traces[task_id] = (sbml, {name: result[:, k] for k, name in enumerate(wanted)})
        sbml, values = traces[task_id]
        return values[selection(sbml, variable)]

    def generator(ident: str) -> np.ndarray:
        g = doc.getDataGenerator(ident)
        names = {}
        for v in range(g.getNumVariables()):
            var = g.getVariable(v)
            names[var.getId()] = trace(var.getTaskReference(), var)
        for p in range(g.getNumParameters()):
            names[g.getParameter(p).getId()] = g.getParameter(p).getValue()
        formula = libsbml.formulaToL3String(g.getMath())
        return np.asarray(eval(formula.replace("^", "**"), {"__builtins__": {}, "exp": np.exp, "ln": np.log}, names))

    out = {}
    for i in range(doc.getNumOutputs()):
        output = doc.getOutput(i)
        try:
            if output.getElementName() == "report":
                sets = [output.getDataSet(k) for k in range(output.getNumDataSets())]
                out[output.getId()] = {d.getId(): generator(d.getDataReference()) for d in sets}
            else:
                curves = [output.getCurve(k) for k in range(output.getNumCurves())]
                ids = [x for c in curves for x in (c.getXDataReference(), c.getYDataReference())]
                out[output.getId()] = {x: generator(x) for x in dict.fromkeys(ids)}
        except NotRun as err:
            out[output.getId()] = err
        except Exception as err:  # noqa: BLE001 - recorded per output
            out[output.getId()] = f"reference not run: {err}"
    return out


# ---- H and N ----

def shipped(h5: h5py.File, location: str, ident: str):
    name = f"{location}/{ident}"
    if name not in h5:
        return None
    data = h5[name]
    text = lambda v: [x.decode() if isinstance(x, bytes) else str(x) for x in v]
    ids, labels = text(data.attrs["sedmlDataSetIds"]), text(data.attrs["sedmlDataSetLabels"])
    return {i: (label, np.asarray(data[k], dtype=float)) for k, (i, label) in enumerate(zip(ids, labels))}


def run_archive(archive: Path, work: Path) -> dict:
    result = sedml.run(archive, keep_going=True, **CORE)
    refused = [{"sedml": r["sedml"], "id": r["id"], "reason": r["reason"]} for r in result["refused"]]
    record = {"refused": refused, "outputs": len(result["outputs"]), "H": {}, "N": {}}
    with zipfile.ZipFile(archive) as z:
        z.extractall(work / "files")
    references: dict = {}
    h5_path = work / "files" / "reports.h5"
    with h5py.File(h5_path) as h5:
        h_sets, n_sets, h_missing, n_missing, fixed = {}, {}, [], [], []
        for table in result["outputs"]:
            location, ident = table["sedml"], table["id"]
            columns = {c["id"]: c for c in table["columns"]}
            expected = shipped(h5, location, ident)
            if expected is None:
                h_missing.append(f"{ident}: no shipped result")
            elif sorted(expected) != sorted(columns):
                h_sets[ident] = {"pass": False, "why": "data set ids differ"}
            else:
                for key, (label, values) in expected.items():
                    verdict = judge(np.asarray(columns[key]["values"]), values)
                    if table["kind"] == "report" and label != columns[key]["label"]:
                        verdict = {"pass": False, "why": "label differs"}
                    h_sets[f"{ident}/{key}"] = verdict
            if location not in references:
                references[location] = reference(work / "files" / location)
            ref = references[location][ident]
            if isinstance(ref, NotRun):
                fixed.append(f"{ident}: {ref}")
            elif isinstance(ref, str):
                n_missing.append(f"{ident}: {ref}")
            elif sorted(ref) != sorted(columns):
                n_sets[ident] = {"pass": False, "why": "data set ids differ"}
            else:
                for key, values in ref.items():
                    n_sets[f"{ident}/{key}"] = judge(np.asarray(columns[key]["values"]), np.asarray(values, dtype=float))
    record["H"] = {**summary(h_sets), "not_compared": h_missing}
    record["N"] = {**summary(n_sets), "not_compared": n_missing, "not_run_fixed_step": fixed}
    return record


def spec_examples(spec: Path, work: Path) -> dict:
    """The specification's examples: what runs, what is refused, and the difference from the tellurium tables shipped."""
    out = {}
    for archive in sorted(spec.glob("specification/level-1-version-[34]/examples/__omex__/*.omex")):
        name = archive.stem
        try:
            result = sedml.run(archive, keep_going=True)
        except Exception as err:  # noqa: BLE001 - recorded per archive
            out[name] = {"refused": [str(err)]}
            continue
        record = {"outputs": len(result["outputs"]), "refused": sorted({r["reason"] for r in result["refused"]})}
        with zipfile.ZipFile(archive) as z:
            z.extractall(work / name)
        shipped_csv = sorted((work / name).rglob("results/tellurium/report1.csv"))
        report = next((t for t in result["outputs"] if t["id"] == "report1"), None)
        if shipped_csv and report:
            rows = list(csv.reader(shipped_csv[0].open(encoding="utf-8")))
            sets = {}
            for k, label in enumerate(rows[0]):
                column = next((c for c in report["columns"] if c["label"] == label), None)
                if column is None:
                    sets[label] = {"pass": False, "why": "no column of this label"}
                    continue
                sets[label] = judge(np.asarray(column["values"]), np.array([float(r[k] or "nan") for r in rows[1:] if any(r)]))
            record["against_shipped_tellurium_csv"] = summary(sets)
        out[name] = record
    return out


def revision(folder: Path) -> str:
    return subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bts", type=Path, required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "sedml.json")
    args = parser.parse_args()
    shutil.rmtree(args.work, ignore_errors=True)
    cases = {}
    for archive in sorted((args.bts / "examples" / "sbml-core").glob("*.omex")):
        work = args.work / archive.stem
        work.mkdir(parents=True)
        record = {"E": check_formats(archive, work), **run_archive(archive, work)}
        cases[archive.stem] = record
        print(archive.stem, "refused", len(record["refused"]), "H failed", record["H"]["failed"], "of",
              record["H"]["sets"], "N failed", record["N"]["failed"], "of", record["N"]["sets"], flush=True)
    documents = [v for c in cases.values() for v in c["E"]["sedml"].values()]
    e_fail = sum(not (c["E"]["entries_bytes_equal"] and c["E"]["manifest_equal"] and c["E"]["metadata_equal"])
                 for c in cases.values()) + documents.count("differs")
    totals = {k: {"sets": sum(c[k]["sets"] for c in cases.values()), "failed": sum(c[k]["failed"] for c in cases.values()),
                  "not_compared": sum(len(c[k]["not_compared"]) for c in cases.values())} for k in ("H", "N")}
    totals["H"]["judged"] = False
    totals["N"]["not_run_fixed_step"] = sum(len(c["N"]["not_run_fixed_step"]) for c in cases.values())
    refused = [r["reason"] for c in cases.values() for r in c["refused"]]
    # an output that does not run must be refused by name; a failing solve is not a refusal
    solve_failures = sum(not r.startswith("unsupported") for r in refused)
    # H is for information (owner 2026-12-30): libroadrunner is the reference
    passed = e_fail == 0 and solve_failures == 0 and totals["N"]["failed"] == 0 and totals["N"]["not_compared"] == 0
    verdict = "pass" if passed else "fail"
    result = {
        "status": verdict,
        "rule": "max |core - ref| <= 1e-6 max |ref| + 1e-10 per data set",
        "core": CORE,
        "reference": {"libroadrunner": roadrunner.__version__, "libsedml": libsedml.getLibSEDMLDottedVersion(),
                      "rtol": 1e-12, "atol": 1e-12},
        "test_suite_commit": revision(args.bts),
        "E": {"archives": len(cases), "failed": e_fail, "documents_equal": documents.count("equal"),
              "documents_refused": sum(d.startswith("refused") for d in documents)},
        **totals,
        "refused_outputs": len(refused) - solve_failures,
        "solve_failures": solve_failures,
        "cases": cases,
    }
    if args.spec:
        result["specification_examples_for_information"] = {"commit": revision(args.spec),
                                                            "cases": spec_examples(args.spec, args.work / "spec")}
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "E", "H", "N", "refused_outputs", "solve_failures")}))


if __name__ == "__main__":
    main()
