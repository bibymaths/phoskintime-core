"""ACCEPTANCE R, "SBML every level and version": the writer.

    .ref-env-074/bin/python -I gates/sbml_writer_levels.py --suite <SBML Test Suite 3.5.0>/semantic --work <folder>

The core model of every Test Suite case the reader takes (its file of the highest level and version read) and of
every fixture is written to all nine levels and versions (``examples/levels_dump``; the writer itself reads each file
back and compares the core models, so a written file is one that reads back equal). For each written file:

- E: libSBML's consistency checks at the file's level and version, units off, 0 errors (as ``x1_sbml_writer.py``);
- N: libroadrunner on the written file against the core's own trajectories (``pktcore-run``, KenCarp5) at G1's rule
  on the case's listed variables (fixtures: on every state). Where the core cannot run the model (``pkt-sim`` takes
  time-triggered events only) or does not have a listed variable, the written file is compared with the source
  document in libroadrunner instead, counted apart (``pass_source``). A file that differs from the core's
  trajectories but not from the source's is ``core_differs``: a finding about the simulation, not about the writer.

Result: ids, counts and fractions only. libSBML and libroadrunner are test-only references.
"""
from __future__ import annotations

import argparse
import collections
import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("x1", ROOT / "gates" / "x1_sbml_writer.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)

TARGETS = ["l1v1", "l1v2", "l2v1", "l2v2", "l2v3", "l2v4", "l2v5", "l3v1", "l3v2"]


def selection(model, name: str) -> str:
    """libroadrunner's name of the quantity the core calls ``name`` in a written file: a species symbol is its
    amount with ``hasOnlySubstanceUnits`` (Level 2 on), else its concentration."""
    sp = model.getSpecies(name)
    return f"[{name}]" if sp is not None and not sp.getHasOnlySubstanceUnits() else name


def core_run(runner: str, core: dict, names: list[str], grid, work: Path, tag: str):
    """The core's trajectories of ``names`` (a reaction id is its rate), or None with what the core cannot do."""
    import numpy as np

    core = json.loads(json.dumps(core))
    rates = {r["id"]: r["rate"] for r in core.get("reactions", [])}
    core["assignments"] += [{"target": n, "math": rates[n]} for n in names if n in rates]
    model, job = work / f"{tag}.sim.json", work / f"{tag}.job.json"
    model.write_text(json.dumps(core))
    start, end, steps = grid
    times = [start + (end - start) * k / steps for k in range(steps + 1)]
    job.write_text(json.dumps({"model": str(model), "rtol": 1e-12, "atol": 1e-16, "lanes": 1, "method": "kencarp5",
                               "cases": [{"name": tag, "times": times, "selections": names}]}))
    try:
        r = subprocess.run([runner, str(job)], capture_output=True, text=True, timeout=120)
        out = json.loads(r.stdout)
    except (json.JSONDecodeError, subprocess.TimeoutExpired):
        return None
    if "compile_error" in out or not out["results"][0]["ok"]:
        return None
    # null is NaN; "INF" and "-INF" are infinities
    return np.array([[np.nan if v is None else float(v) for v in row] for row in out["results"][0]["values"]])


def judge(w, ref) -> tuple[bool, float]:
    """G1's rule per variable; the worst fraction of the limit."""
    import numpy as np

    worst = 0.0
    for k in range(ref.shape[1]):
        a, b = w[:, k], ref[:, k]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        finite = np.abs(b[np.isfinite(b)])
        limit = x1.RTOL * (finite.max() if finite.size else 0.0) + x1.ATOL
        with np.errstate(invalid="ignore"):
            diff = np.where(same, 0.0, np.abs(a - b))
        if not np.all(diff <= limit):
            return False, float("inf")
        worst = max(worst, float(diff.max() / limit))
    return True, worst


def one(dump: Path, record: dict, runner: str) -> dict:
    """Every written file of one model."""
    import libsbml
    import numpy as np

    n, source = record["n"], Path(record["file"])
    core = json.loads((dump / f"{n}.core.json").read_text())
    kv = x1.case_settings(source)
    if kv is None:
        listed, grid = [s["id"] for s in core["states"]], (0.0, 10.0, 100)
    else:
        listed = [v.strip() for v in kv.get("variables", "").split(",") if v.strip()]
        start = float(kv["start"])
        grid = (start, start + float(kv["duration"]), int(kv["steps"]))
    symbols = {x["id"] for part in ("constants", "discrete", "states") for x in core.get(part, [])}
    symbols |= {a["target"] for a in core["assignments"]} | {r["id"] for r in core["reactions"]}
    names = [v for v in listed if v in symbols]
    trajectories = core_run(runner, core, names, grid, dump, str(n)) if names and len(names) == len(listed) else None
    out = {}
    for t in TARGETS:
        if record.get(t) is not True:
            continue
        path = str(dump / f"{n}.{t}.xml")
        errors = x1.check(path)
        rec = {"errors": [e.split()[0] for e in errors]}
        model = libsbml.readSBMLFromFile(path).getModel()
        verdict = None
        if trajectories is not None:
            try:
                w = x1.simulate(path, [selection(model, v) for v in names], grid)[:, 1:]
            except Exception:  # noqa: BLE001 - judged against the source below
                w = None
            if w is not None and w.shape == trajectories.shape:
                ok, worst = judge(w, trajectories)
                if ok:
                    verdict = {"n": "pass_core", "worst": worst}
        if verdict is None:
            verdict = against_source(path, str(source), listed, grid, model)
            if verdict["n"] == "pass_source" and trajectories is not None:
                verdict["n"] = "core_differs"
        out[t] = {**rec, **verdict}
    return out


def against_source(written: str, source: str, listed: list[str], grid, model) -> dict:
    """The written file against the source document, both in libroadrunner."""
    import libsbml

    sm = libsbml.readSBMLFromFile(source).getModel()
    try:
        s = x1.simulate(source, [selection(sm, v) for v in listed], grid)[:, 1:]
    except Exception:  # noqa: BLE001 - recorded
        return {"n": "reference_failed"}
    try:
        w = x1.simulate(written, [selection(model, v) for v in listed], grid)[:, 1:]
    except Exception:  # noqa: BLE001 - a failure of the written file
        return {"n": "fail"}
    # a Level 1 species has no amount-only form: a source that lists an amount is compared as written
    ok, worst = judge(w, s)
    return {"n": "pass_source", "worst": worst} if ok else {"n": "fail"}


def refusal(record: dict) -> str:
    """A refusal's name: the feature the target lacks, or the rules the written document breaks (the writer validates
    what it writes), else the read back."""
    ids = sorted(set(re.findall(r"; (\d+) at line", record.get("invalid", ""))))
    return record.get("feature") or ("validation errors " + " ".join(ids) if ids else "read back differs or invalid")


def run(job: tuple[Path, dict, str]) -> dict:
    dump, record, runner = job
    try:
        r = subprocess.run([sys.executable, "-I", __file__, "--one", str(dump), str(record["n"]), runner],
                           capture_output=True, text=True, timeout=1800)
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError, subprocess.TimeoutExpired):
        return {t: {"errors": ["process"], "n": "fail"} for t in TARGETS if record.get(t) is True}


def records_of(dump: Path) -> list[dict]:
    return [json.loads(x) for x in (dump / "manifest.jsonl").read_text().splitlines()]


def order(path: str) -> tuple[int, int]:
    found = re.search(r"-sbml-l(\d)v(\d)\.xml$", path)
    return (int(found[1]), int(found[2])) if found else (9, 9)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "sbml_writer_levels.json"))
    args = ap.parse_args(argv)
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    cargo = lambda *a: subprocess.run(["cargo", *a], cwd=ROOT, check=True)  # noqa: E731
    cargo("build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run")
    runner = str(Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release" / "pktcore-run")

    # one source per case: the highest level and version the reader takes
    by_case = collections.defaultdict(list)
    for f in glob.glob(f"{args.suite}/*/*-sbml-l*.xml"):
        by_case[Path(f).parent.name].append(f)
    candidates = [f for _, fs in sorted(by_case.items()) for f in sorted(fs, key=order, reverse=True)]
    candidates += [str(f) for f in sorted((ROOT / "crates/pkt-sbml/tests/fixtures").glob("*.xml"))]
    (work / "w.list").write_text("\n".join(candidates) + "\n")
    dump = work / "levels"
    cargo("run", "--release", "-q", "-p", "pkt-sbml", "--example", "levels_dump", "--", str(work / "w.list"), str(dump))
    taken, records = set(), []
    for r in records_of(dump):
        path = Path(r["file"])
        key = path.parent.name if "-sbml-" in path.name else path.name
        if "read" not in r and key not in taken:
            taken.add(key)
            records.append({**r, "key": key})

    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, [(dump, r, runner) for r in records]))

    summary, failed = {}, []
    for t in TARGETS:
        refused = collections.Counter(refusal(r[t]) for r in records if r[t] is not True)
        rs = [(r["key"], x[t]) for r, x in zip(records, results) if t in x]
        worst = {k: max(((x["worst"], key) for key, x in rs if x["n"] == k), default=None)
                 for k in ("pass_core", "pass_source", "core_differs")}
        summary[t] = {
            "models": len(records), "written": len(rs), "with_libsbml_errors": sum(bool(x["errors"]) for _, x in rs),
            "N": dict(collections.Counter(x["n"] for _, x in rs)),
            "worst_fraction_of_limit": {k: v for k, v in worst.items() if v},
            "refused_by_feature": dict(refused.most_common()),
        }
        failed += [{"model": key, "target": t, "n": x["n"], "libsbml_error_ids": x["errors"]}
                   for key, x in rs if x["errors"] or x["n"] not in ("pass_core", "pass_source")]
        failed += [{"model": r["key"], "target": t, "n": "not written: invalid"}
                   for r in records if r[t] is not True and "feature" not in r[t]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"command": "gates/sbml_writer_levels.py", "rule": {"rtol": x1.RTOL, "atol": x1.ATOL}, "summary": summary,
         "not_passed": failed}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    bad = [f for f in failed if f["n"] in ("fail", "not written: invalid") or f.get("libsbml_error_ids")]
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        folder, index, exe = Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
        print(json.dumps(one(folder, records_of(folder)[index], exe)))
        sys.exit(0)
    sys.exit(main())
