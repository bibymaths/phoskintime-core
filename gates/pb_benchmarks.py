"""Gate PB (ACCEPTANCE.md): the PEtab benchmark collection, core against AMICI at the nominal parameters.

    <AMICI env>/bin/python -I gates/pb_benchmarks.py --collection <checkout>/problems --core <pktcore-fit>
        [--work runs/pb] [--out gates/results/pb.json] [--only ID ...] [--core-option=FLAG ...]

Core side: `pktcore-fit import`, the objective priors removed from the problem file (so `nll` is the data's),
`pktcore-fit eval --rtol 1e-10 --atol 1e-10 --simulations ..`. Reference: AMICI's PEtab objective at the nominal
parameters, rtol = atol = 1e-12, one process per case (`--amici-one`). The collection is data: problem files and
simulations stay under the work folder (ignored); the result file holds ids, outcomes, reasons and fractions of the
bounds only.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
CORE_TOL, REF_TOL = 1e-10, 1e-12
NLL_REL, SIM_REL, SIM_ABS = 1e-6, 1e-6, 1e-10
LIMIT = 3600.0


def yaml_of(d):
    return yaml.safe_load((d / "problem.yaml").read_text())


def tables(d, key):
    y = yaml_of(d)
    files = y[key] if key in y else y["problems"][0][key]
    return pd.concat([pd.read_csv(d / f, sep="\t") for f in files], ignore_index=True)


# ------------------------------------------------------------------------------------------------ AMICI (child process)


def amici_one(directory: Path, work: Path, out: Path) -> None:
    """The reference of one case: {llh, simulation per measurement row in the table's order} or {error}."""
    import amici
    import petab.v1
    import petab.v2
    from amici.sim.sundials import SensitivityOrder

    def configure(solver):
        solver.set_relative_tolerance(REF_TOL)
        solver.set_absolute_tolerance(REF_TOL)
        solver.set_steady_state_tolerance_factor(1.0)
        solver.set_max_steps(10**7)
        solver.set_sensitivity_order(SensitivityOrder.none)

    yaml_file = str(directory / "problem.yaml")
    mdf = tables(directory, "measurement_files")
    if str(yaml_of(directory)["format_version"]).startswith("2"):
        from amici.importers.petab import PetabImporter

        sim = PetabImporter(petab.v2.Problem.from_yaml(yaml_file), output_dir=work).create_simulator()
        configure(sim.solver)
        res = sim.simulate(dict(sim.petab_problem.get_x_nominal_dict()) if hasattr(sim, "petab_problem") else {})
        rdatas, llh = res.rdatas, res.llh
        names = list(sim.model.get_observable_ids()) if hasattr(sim, "model") else list(sim._model.get_observable_ids())
        by_id = {str(getattr(r, "id", "")): r for r in rdatas}

        def data_of(row):
            exp = row.get("experimentId")
            exp = "" if not isinstance(exp, str) else exp
            return by_id[exp] if exp in by_id else rdatas[0] if len(rdatas) == 1 else None

        values = []
        for _, row in mdf.iterrows():
            r = data_of(row)
            t = list(r["ts"]).index(row["time"])
            values.append(float(r["y"][t, names.index(row["observableId"])]))
        statuses = [r["status"] for r in rdatas]
    else:
        from amici.importers.petab.v1 import import_petab_problem
        from amici.sim.sundials.petab.v1 import simulate_petab

        problem = petab.v1.Problem.from_yaml(yaml_file)
        problem.measurement_df = problem.measurement_df.reset_index(drop=True)
        # AMICI takes one value per observable, condition and placeholder: per-time-point values become observables
        # of their own (the petab library's rewrite; the rows keep their order)
        if petab.v1.lint.measurement_table_has_timepoint_specific_mappings(problem.measurement_df):
            petab.v1.core.flatten_timepoint_specific_output_overrides(problem)
        model = import_petab_problem(problem, output_dir=work, generate_sensitivity_code=False)
        solver = model.create_solver()
        configure(solver)
        res = simulate_petab(problem, amici_model=model, solver=solver)
        rdatas, llh = res["rdatas"], res["llh"]
        statuses = [r["status"] for r in rdatas]
        names = list(model.get_observable_ids())
        pdf = problem.measurement_df
        sim_values = np.full(len(pdf), np.nan)
        conditions = petab.v1.get_simulation_conditions(pdf)
        for (_, cond), rdata in zip(conditions.iterrows(), rdatas, strict=True):
            times = list(rdata["ts"])
            for label, row in petab.v1.get_rows_for_condition(pdf, cond).iterrows():
                sim_values[label] = rdata["y"][times.index(row["time"]), names.index(row["observableId"])]
        values = sim_values.tolist()
    if any(s != 0 for s in statuses) or llh is None or not math.isfinite(llh):
        out.write_text(json.dumps({"error": f"AMICI's simulation fails (status {[s for s in statuses if s][:1]})"}))
        return
    out.write_text(json.dumps({"llh": float(llh), "simulation": values, "amici": amici.__version__}))


# -------------------------------------------------------------------------------------------------------- the harness


def identifiers(d):
    """Every identifier of a problem's files, to keep them out of the recorded error texts."""
    out = set()
    for f in d.glob("*.tsv"):
        df = pd.read_csv(f, sep="\t", dtype=str)
        out.update(df.columns)
        for c in df.columns:
            if c.endswith("Id") or c in ("observableParameters", "noiseParameters", "targetValue"):
                for v in df[c].dropna():
                    out.update(str(v).split(";"))
    for f in d.glob("*.xml"):
        out.update(re.findall(r'\bid="([^"]+)"', f.read_text(errors="replace")))
    keep = {"comp", "conditionId", "model", "time", "observableId", "sbml"}
    return {i for i in out if i not in keep and re.fullmatch(r"[A-Za-z_]\w*", i)}


def clean(text, d, ids):
    """An error text without paths, identifiers or values (the construct's name stays)."""
    text = " ".join(str(text).split()).replace(str(d), "<problem>")
    # a core error in its Debug form: the refused feature, without the place it names and the backtrace note
    m = re.search(r'Unsupported \{ feature: "((?:[^"\\]|\\.)*)", at: "', text)
    if m:
        text = "unsupported: " + m.group(1).replace('\\"', "'")
    text = re.sub(r"\b(observable|noise)Parameter(\d+)_\w+", r"\1Parameter\2_<id>", text)
    text = re.sub(r"(/[\w.\-]+){2,}/?", "<path>", text)
    text = re.sub(r"""(["'])([^"'\\]*)\1""",
                  lambda m: m.group(0) if m.group(2) == "comp" or re.fullmatch(r"[\d.]+", m.group(2)) else "<name>", text)
    for i in sorted(ids, key=len, reverse=True):
        if len(i) >= 2:
            text = re.sub(rf"(?<![\w<]){re.escape(i)}(?![\w>])", "<id>", text)
    return text[:240]


def run(argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=LIMIT)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, -9, "", "did not finish within the time limit")


def message(stderr):
    lines = stderr.strip().splitlines() or ["no message"]
    at = next((i for i, x in enumerate(lines) if "panicked at" in x), None)
    return " ".join(lines[at + 1:at + 3] if at is not None else lines[-1:]).removeprefix("pktcore-fit: ")


def fraction(sim, ref, groups):
    """G1's rule over each observable and condition: the largest error as a fraction of the bound."""
    worst = 0.0
    for rows in groups:
        r, s = ref[rows], sim[rows]
        e = np.max(np.where(s == r, 0.0, np.abs(s - r))) / (SIM_REL * np.max(np.abs(r)) + SIM_ABS)
        worst = max(worst, float(e) if math.isfinite(e) else math.inf)
    return worst


def groups_of(mdf):
    cols = [c for c in ("observableId", "simulationConditionId", "preequilibrationConditionId", "experimentId")
            if c in mdf.columns]
    return [list(v) for v in mdf.groupby(cols, dropna=False, sort=False).indices.values()]


def shipped(directory, mdf, sims, groups):
    """The core against the collection's `simulations.tsv` (reported, not gated), or None."""
    f = directory / "simulations.tsv"
    if not f.is_file():
        return None
    sdf = pd.read_csv(f, sep="\t")
    keys = [c for c in ("observableId", "simulationConditionId", "preequilibrationConditionId", "time")
            if c in mdf.columns and c in sdf.columns]
    norm = lambda row: tuple("" if pd.isna(row[k]) else row[k] for k in keys)
    table = {}
    for _, row in sdf.iterrows():
        table.setdefault(norm(row), float(row["simulation"]))
    ref = [table.get(norm(row)) for _, row in mdf.iterrows()]
    if any(v is None for v in ref):
        return None
    return fraction(sims, np.asarray(ref, float), groups)


def case(pid, version, directory, work, core, core_options=()):
    rec = {"id": pid, "version": version, "read": False, "outcome": "not run", "reason": None}
    work.mkdir(parents=True, exist_ok=True)
    ids = identifiers(directory)
    pj = work / "problem.json"
    r = run([core, "import", str(directory), str(pj)])
    if r.returncode != 0:
        rec["reason"] = clean(message(r.stderr), directory, ids)
        if r.returncode != 2 or "panicked at" in r.stderr:
            rec.update(outcome="fail", reason="core crashed on import: " + rec["reason"])
        return rec
    doc = json.loads(pj.read_text())
    for p in doc["parameters"]:
        p["prior"] = None
    doc.pop("prior_correlation", None)
    bare = work / "problem_without_priors.json"
    bare.write_text(json.dumps(doc))
    simf = work / "simulations.json"
    r = run([core, "eval", str(bare), "--rtol", str(CORE_TOL), "--atol", str(CORE_TOL), "--simulations", str(simf),
             *core_options])
    if r.returncode != 0:
        msg = message(r.stderr)
        if msg.startswith("problem:") or "Unsupported" in msg:
            rec["reason"] = clean(msg, directory, ids)
        else:
            rec.update(read=True, outcome="fail", reason="core fails to evaluate: " + clean(msg, directory, ids))
        return rec
    rec["read"] = True
    ev = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))
    sims = json.loads(simf.read_text())
    mdf = tables(directory, "measurement_files")
    groups = groups_of(mdf)
    values = np.array([math.nan if s["simulation"] is None else s["simulation"] for s in sims], float)
    assert len(values) == len(mdf), "measurement rows"
    if version == "v1":
        sf = shipped(directory, mdf, values, groups)
        rec["shipped_simulations_fraction"] = sf if sf is None or math.isfinite(sf) else "inf"
    out = work / "amici.json"
    out.unlink(missing_ok=True)
    r = run([sys.executable, "-I", __file__, "--amici-one", str(directory), str(work / "amici"), str(out)])
    if not out.is_file():
        (work / "amici.log").write_text(r.stdout + r.stderr)
        rec["reason"] = "AMICI cannot run it: " + clean(message(r.stderr), directory, ids)
        return rec
    ref = json.loads(out.read_text())
    if "error" in ref:
        rec["reason"] = ref["error"]
        return rec
    nll = math.nan if ev["nll"] is None else ev["nll"]
    f_nll = abs(nll + ref["llh"]) / (NLL_REL * max(abs(ref["llh"]), 1e-300))
    f_sim = fraction(values, np.asarray(ref["simulation"], float), groups)
    rec["nll_fraction"] = f_nll if math.isfinite(f_nll) else "inf"
    rec["simulation_fraction"] = f_sim if math.isfinite(f_sim) else "inf"
    rec["outcome"] = "pass" if f_nll <= 1.0 and f_sim <= 1.0 else "fail"
    if rec["outcome"] == "fail":
        rec["reason"] = f"negative log-likelihood {f_nll:.3g}, simulations {f_sim:.3g} of the bound"
    return rec


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--amici-one":
        amici_one(*map(Path, sys.argv[2:5]))
        return
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--collection", type=Path, required=True)
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=ROOT / "runs" / "pb")
    ap.add_argument("--out", type=Path, default=ROOT / "gates" / "results" / "pb.json")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--core-option", action="append", default=[],
                    help="an opt-in flag passed to `pktcore-fit eval` (e.g. --neutral-sets); recorded in the result")
    a = ap.parse_args()

    def git(d, *args):
        return subprocess.run(["git", "-C", str(d), *args], capture_output=True, text=True).stdout.strip()

    cases = []
    for d in sorted(p for p in a.collection.iterdir() if p.is_dir()):
        for version in ("v1", "v2"):
            if (d / version / "problem.yaml").is_file() and (not a.only or d.name in a.only):
                cases.append((d.name, version, (d / version).resolve()))
    records = []
    for pid, version, directory in cases:
        try:
            rec = case(pid, version, directory, (a.work / pid / version).resolve(), str(a.core.resolve()), a.core_option)
        except Exception as e:  # noqa: BLE001 - a harness error is shown, never a pass
            rec = {"id": pid, "version": version, "read": False, "outcome": "not run",
                   "reason": f"harness error: {type(e).__name__}: {clean(e, directory, identifiers(directory))}"}
        records.append(rec)
        print(pid, version, rec["outcome"], rec.get("reason") or "", rec.get("nll_fraction", ""),
              rec.get("simulation_fraction", ""), flush=True)
    counts = {k: sum(r["outcome"] == k for r in records) for k in ("pass", "fail", "not run")}
    result = {
        "gate": "PB",
        "verdict": "fail" if counts["fail"] else "pass",
        "collection_commit": git(a.collection, "rev-parse", "HEAD"),
        "core_commit": git(ROOT, "rev-parse", "--short", "HEAD"),
        "tolerances": {"core_rtol_atol": CORE_TOL, "reference_rtol_atol": REF_TOL, "nll_rel": NLL_REL,
                       "simulation_rel": SIM_REL, "simulation_abs": SIM_ABS},
        "reference": "AMICI 1.3.0, petab 0.11.0",
        **({"core_options": a.core_option} if a.core_option else {}),
        "cases": len(records),
        "read": sum(r["read"] for r in records),
        "refused": sum(not r["read"] and r["outcome"] == "not run" for r in records),
        "counts": counts,
        "results": records,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: result[k] for k in ("cases", "read", "refused", "counts", "verdict")}))


if __name__ == "__main__":
    main()
