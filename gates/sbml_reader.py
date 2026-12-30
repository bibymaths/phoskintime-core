"""ACCEPTANCE R, "SBML Level 2 reader" and, with ``--level 1`` or ``--level 3``, the Level 1 and Level 3 reader of
"every level and version".

    .ref-env-074/bin/python -I gates/sbml_reader.py --suite <SBML Test Suite 3.5.0>/semantic --work <folder> \
        [--e-baseline <file>] [--level 1|2|3] [--benchmarks <petab-benchmark-problems>] \
        [--libsbml-tests <libSBML source tree>]

Below, "L2" is the level given.

- E: the reader's output hash (``examples/reader_hash``) on every Level 3 input (Test Suite, fixtures, the benchmark
  problems' Level 3 models and their PEtab directories) against ``--e-baseline`` (default: the stored
  ``gates/sbml_reader_e.baseline``; a run writes its own as ``<work>/e.baseline``, also with ``--e-only``). E passes
  if every differing line belongs to a newly read file or to a file refused before and after (ACCEPTANCE, "SBML
  reader gate E baseline");
- N (Level 1): the Test Suite has no Level 1 Version 1 file, so these are compared too, counted apart: the Level 1
  Version 1 document the writer makes of each Test Suite case the reader takes (``examples/levels_dump``, from its
  highest level and version read; this project's writer, so not an independent input) and, with
  ``--libsbml-tests``, the Level 1 Version 1 files of libSBML's own tests (read in place; no settings file, so every
  id both files share is compared);
- N: every Test Suite L2 file the reader takes: the trajectories of its core model in the core engine
  (``pktcore-run``, KenCarp5, one lane) against libroadrunner on the L2 file itself, by the rule and on the listed
  variables of ``x1_sbml_writer.py``. A model the core engine refuses to run is ``not_run`` (with its refusal), never a
  pass; a run that fails is ``fail``;
- the core models of every two of a case's files (every level and version, one of them of this level) are equal
  where both are read (all but ``source``; canonical: lists ordered by id); differences are listed; the generated
  Level 1 Version 1 documents are such files;
- a difference between the two is given its cause (``cause``): number literals that differ beyond 12 digits, an
  operator nested in one file and not in the other, or a construct the lower level lacks;
- refusals of L2 files counted by feature and version; with ``--benchmarks``, what ``pktcore-fit import`` does with each v1
  problem (read in place).

Result: ids, counts, fractions and error classes only. libSBML and libroadrunner are test-only references.
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib.util
import itertools
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
X1 = ROOT / "gates" / "x1_sbml_writer.py"


def cargo(*args: str, **kw) -> subprocess.CompletedProcess:
    return subprocess.run(["cargo", *args], cwd=ROOT, check=True, **kw)


def level(path: str) -> str | None:
    head = Path(path).read_text(errors="replace")[:6000]
    tag = re.search(r"<sbml\b[^>]*>", head)
    found = tag and re.search(r"\blevel\s*=\s*[\"'](\d)", tag[0])
    return found[1] if found else None


def e_inputs(suite: str, benchmarks: str | None) -> list[str]:
    """The Level 3 inputs, as ``reader_hash`` lines."""
    out = [f"sbml {f}" for f in sorted(glob.glob(f"{suite}/*/*-sbml-l3v*.xml"))]
    # relative (reader_hash runs in ROOT): the same lines in every checkout
    out += [f"sbml {f.relative_to(ROOT)}" for f in sorted((ROOT / "crates/pkt-sbml/tests/fixtures").glob("*.xml"))]
    if benchmarks:
        out += [f"sbml {f}" for f in sorted(glob.glob(f"{benchmarks}/problems/*/v*/*.xml")) if level(f) == "3"]
        for d in sorted(glob.glob(f"{benchmarks}/problems/*/v*")):
            models = glob.glob(f"{d}/*.xml")
            if models and all(level(f) == "3" for f in models):
                out.append(f"petab {d}")
    return out


def reader_hash(lines: list[str], work: Path) -> list[str]:
    (work / "e.list").write_text("\n".join(lines) + "\n")
    out = cargo("run", "--release", "-q", "-p", "pkt-sbml", "--example", "reader_hash", "--", str(work / "e.list"),
                capture_output=True, text=True).stdout
    (work / "e.hashes").write_text(out)
    return out.splitlines()


def portable(lines: list[str], suite: str, benchmarks: str | None) -> list[str]:
    """``reader_hash`` lines as a stored baseline holds them: no local paths, and of a benchmark problem's refusal
    only the message's hash (it can name the problem's ids). A line that is already so stays."""
    roots = [(os.path.abspath(root), name) for root, name in ((suite, "<suite>"), (benchmarks, "<benchmarks>")) if root]
    out = []
    for line in lines:
        value, kind, path = re.fullmatch(r"(.*) (sbml|petab) (.*)", line).groups()
        for root, name in roots:
            if path == root or path.startswith(root + os.sep):
                path = name + path[len(root):]
        if path.startswith("<benchmarks>") and value.startswith("ERR[") and not value.startswith("ERR[sha256:"):
            value = f"ERR[sha256:{hashlib.sha256(value.encode()).hexdigest()}]"
        out.append(f"{value} {kind} {path}")
    return out


def e_check(before: list[str], after: list[str]) -> dict:
    """ACCEPTANCE, "SBML reader gate E baseline": every line that differs from the baseline must belong to a newly
    read file, or to a file refused both before and after (another message; listed). A line is ``<hash> <kind> <path>`` or, refused, ``ERR[message] <kind> <path>``."""
    def split(lines):
        out = {}
        for line in lines:
            value, kind, path = re.fullmatch(r"(.*) (sbml|petab) (.*)", line).groups()
            out[kind, path] = value
        return out

    def name(key):  # no local paths in a result
        kind, path = key
        p = Path(path)
        return f"{kind} {p.name}" if kind == "sbml" else f"{kind} {p.parent.name}/{p.name}"

    refused = lambda v: v is None or v.startswith("ERR[")
    old, new = split(before), split(after)
    differ = [k for k in {**old, **new} if old.get(k) != new.get(k)]
    newly = [k for k in differ if refused(old.get(k)) and not refused(new.get(k))]
    message = [k for k in differ if k in old and k in new and refused(old[k]) and refused(new[k])]
    other = [k for k in differ if k not in newly and k not in message]
    words = lambda v: re.sub(r" \([^()]*\)\]$", "]", v)
    return {
        "pass": not other,
        "read_before_and_after": sum(k in new and not refused(v) and not refused(new[k]) for k, v in old.items()),
        "read_before_changed_or_lost": [name(k) for k in other],
        "newly_read": len(newly),
        "newly_read_files": sorted(name(k) for k in newly),
        "refused_both_with_another_message": len(message),
        "refused_both_message_changes": dict(collections.Counter(
            f"{words(old[k])} -> {words(new[k])}" for k in message).most_common()),
        "refused_both_files": {name(k): [words(old[k]), words(new[k])] for k in sorted(message, key=name)},
        "refused_before_and_after": sum(refused(v) for v in new.values()),
    }


def canonical(core: dict) -> dict:
    """The model without ``source``, every list ordered by id (a level's file may list things in another order)."""
    out = {k: v for k, v in core.items() if k != "source"}
    for k, v in out.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            out[k] = sorted(v, key=lambda x: str(x.get("id", x.get("target"))))
    for r in out.get("reactions", []):
        r["stoichiometry"] = sorted(r["stoichiometry"])
    for e in out.get("events", []):
        e["assignments"] = sorted(e["assignments"], key=lambda a: a["target"])
    return out


def normal(x, flat: bool, digits: bool):
    """``x`` with nested ``+`` / ``*`` flattened and/or numbers rounded to 12 digits."""
    if isinstance(x, dict):
        return {k: normal(v, flat, digits) for k, v in x.items() if k != "source"}
    if isinstance(x, list):
        y = [normal(v, flat, digits) for v in x]
        if flat and y and y[0] in ("+", "*"):
            out = [y[0]]
            for a in y[1:]:
                out += a[1:] if isinstance(a, list) and a and a[0] == y[0] else [a]
            y = out
        return y
    return float(f"{x:.12g}") if digits and isinstance(x, float) else x


def quotients(x):
    """``x`` with a quotient of two numbers evaluated."""
    if isinstance(x, dict):
        return {k: quotients(v) for k, v in x.items()}
    if isinstance(x, list):
        y = [quotients(v) for v in x]
        if len(y) == 3 and y[0] == "/" and all(isinstance(v, float) for v in y[1:]) and y[2] != 0.0:
            return y[1] / y[2]
        return y
    return x


def unchanged_as_constant(m: dict) -> dict:
    """``m`` with the variables nothing changes (``constant="false"`` without rule or event) among the constants."""
    changed = {a["target"] for e in m.get("events", []) for a in e["assignments"]}
    moved = [x for x in m["discrete"] if x["id"] not in changed]
    return {**m, "discrete": [x for x in m["discrete"] if x["id"] in changed],
            "constants": sorted(m["constants"] + moved, key=lambda x: x["id"])}


def cause(low: dict, three: dict, version: str) -> str:
    """Why two canonical models of one case differ: the fewest of these rewrites that make them equal."""
    rewrites = {
        "number_literals": lambda m: normal(m, False, True),
        "operator_nesting": lambda m: normal(m, True, False),
        "number_written_as_quotient": quotients,
        "non_constant_that_nothing_changes": unchanged_as_constant,
        "parameter_only_in_one_file": lambda m: {**m, "constants": [
            x for x in m["constants"] if x["id"] in shared]},
    }
    shared = {x["id"] for x in low["constants"] + low["discrete"]} & {x["id"] for x in three["constants"] + three["discrete"]}
    for count in range(1, len(rewrites) + 1):
        for names in itertools.combinations(rewrites, count):
            a, b = low, three
            for name in names:
                a, b = rewrites[name](a), rewrites[name](b)
            if canonical(a) == canonical(b):
                return "+".join(names)
    if version in ("l1v1", "l1v2", "l2v1") and three["initial_assignments"] and not low["initial_assignments"]:
        return "no_initial_assignments_at_this_level_the_file_states_values"
    return "other"


def core_trajectories(core: dict, names: list[str], grid, work: Path, runner: str):
    """(values, None, None) of ``names`` in the core engine, or (None, status, error). A reaction id is its rate."""
    import numpy as np

    # a reaction id is its rate (an output of the core)
    model, job = work.with_suffix(".sim.json"), work.with_suffix(".job.json")
    model.write_text(json.dumps(core))
    start, end, steps = grid
    times = [start + (end - start) * k / steps for k in range(steps + 1)]
    # KenCarp5 refuses algebraic rules by name: bdf, then radau5, for those models (ACCEPTANCE, "Issue #5")
    methods = ("bdf", "radau5") if core.get("algebraic_rules") else ("kencarp5",)
    refusals = []
    for method in methods:
        status, result = engine(model, job, method, times, names, runner)
        if status != "not_run":
            break
        refusals.append(result)
    if status == "not_run":
        return None, status, "; ".join(refusals)
    if status == "fail":
        return None, status, result
    # null is NaN; "INF" and "-INF" are infinities
    return np.array([[np.nan if v is None else float(v) for v in row] for row in result]), None, None


def engine(model: Path, job: Path, method: str, times, names, runner: str) -> tuple:
    """(None, values), ("not_run", refusal) or ("fail", error) of one ``pktcore-run``."""
    job.write_text(json.dumps({"model": str(model), "rtol": 1e-12, "atol": 1e-16, "lanes": 1, "method": method,
                               "cases": [{"name": "n", "times": times, "selections": names}]}))
    try:
        r = subprocess.run([runner, str(job)], capture_output=True, text=True, timeout=600)
        out = json.loads(r.stdout)
    except subprocess.TimeoutExpired:
        return "fail", "core engine: timeout"
    except json.JSONDecodeError:
        return "fail", "core engine: " + (r.stderr.strip().splitlines() or ["no output"])[-1]
    if "compile_error" in out:
        return "not_run", "core engine refuses the model: " + out["compile_error"]
    result = out["results"][0]
    if not result["ok"]:
        # with a choice of methods, a refusal by name in the run is one too
        refused = method != "kencarp5" and result["error"].startswith("unsupported")
        return "not_run" if refused else "fail", "core engine: " + result["error"]
    return None, result["values"]


def one(core_file: str, source: str, runner: str) -> dict:
    """The core engine on the core model against libroadrunner on the file it was read from."""
    x1 = load("x1", X1)
    writer = load("levels", ROOT / "gates" / "sbml_writer_levels.py")
    core = json.loads(Path(core_file).read_text())
    document = x1.read_flat(source)
    model = document.getModel()
    symbols = {x["id"] for part in ("constants", "discrete", "states") for x in core[part]}
    symbols |= {a["target"] for a in core["assignments"]} | {r["id"] for r in core["reactions"]}
    kv = x1.case_settings(Path(source))

    def in_source(n):
        return any(get(n) is not None for get in (model.getSpecies, model.getParameter, model.getCompartment,
                                                  model.getReaction, model.getSpeciesReference))

    if kv is None:
        # no settings file: every species, parameter and compartment both have
        names = [x.getId() for part in (model.getListOfSpecies(), model.getListOfParameters(),
                                        model.getListOfCompartments()) for x in part]
        names = [n for n in names if n in symbols]
        grid = (0.0, max([k for k in core["breakpoints"] if k > 0], default=10.0), 100)
        if not names:
            return {"n": "nothing_to_compare"}
    else:
        names = [v.strip() for v in kv.get("variables", "").split(",") if v.strip()]
        start = float(kv["start"])
        grid = (start, start + float(kv["duration"]), int(kv["steps"]))
        missing = [n for n in names if not (in_source(n) and n in symbols)]
        if missing or not names:
            return {"n": "fail", "n_error": f"listed variables not in both: {missing or 'none listed'}"}
    try:
        ref = x1.simulate(source, [writer.selection(model, n) for n in names], grid)[:, 1:]
    except Exception as e:  # noqa: BLE001 - recorded
        if kv is None:
            return against_amici(core, core_file, source, names, grid, runner, writer, str(e))
        return against_suite(core, core_file, source, model, kv, names, grid, runner, str(e))
    values, status, error = core_trajectories(core, names, grid, Path(core_file).with_suffix(""), runner)
    if values is None:
        return {"n": status, "n_error": error[:300]}
    if values.shape != ref.shape:
        return {"n": "fail", "n_error": f"shape {values.shape} against {ref.shape}"}
    ok, worst = writer.judge(values, ref)
    return {"n": "pass", "n_worst": worst} if ok else {"n": "fail", "n_error": "trajectories differ"}


def against_suite(core, core_file, source, model, kv, names, grid, runner, refusal_text) -> dict:
    """ACCEPTANCE, "Event delays, priorities and delay()": where libroadrunner refuses a file, the core against the
    Test Suite's expected results at the case's tolerances (``suite_pass`` / ``suite_fail``)."""
    import csv

    import numpy as np

    expected = Path(source).parent / (Path(source).name.split("-sbml-")[0] + "-results.csv")
    if not expected.is_file():
        return {"n": "reference_failed", "n_error": refusal_text[:300]}
    with expected.open() as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    want = np.array([[float(v.strip().replace("INF", "inf").replace("NaN", "nan")) for v in r] for r in rows[1:]])
    # the sizes of compartments that change are asked for as outputs too
    changing = sorted({s.getCompartment() for s in (model.getSpecies(n) for n in names) if s is not None}
                      - {c["id"] for c in core["constants"]})
    values, status, error = core_trajectories(core, names + changing, grid, Path(core_file).with_suffix(""), runner)
    if values is None:
        return {"n": status, "n_error": error[:300]}
    listed = lambda key: {v.strip() for v in kv.get(key, "").split(",") if v.strip()}
    sizes = {c["id"]: c["value"] for c in core["constants"]}
    worst, atol, rtol = 0.0, float(kv["absolute"]), float(kv["relative"])
    for j, n in enumerate(names):
        got = values[:, j].copy()
        species = model.getSpecies(n)
        if species is not None:
            amounts = species.getHasOnlySubstanceUnits()
            compartment = species.getCompartment()
            size = values[:, len(names) + changing.index(compartment)] if compartment in changing else sizes.get(compartment)
            if n in listed("amount") and not amounts:
                got *= size
            elif n in listed("concentration") and amounts:
                got /= size
        exp = want[:, header.index(n)]
        if len(exp) != len(got):
            return {"n": "suite_fail", "n_error": f"{len(got)} rows against {len(exp)}"}
        same = (got == exp) | (np.isnan(got) & np.isnan(exp))
        with np.errstate(invalid="ignore"):
            frac = np.where(same, 0.0, np.abs(got - exp) / (atol + rtol * np.abs(exp)))
        worst = max(worst, float(np.max(np.where(np.isnan(frac), np.inf, frac))))
    if worst <= 1.0:
        return {"n": "suite_pass", "n_suite_worst": worst}
    return {"n": "suite_fail", "n_error": f"against the Test Suite results: {worst:.3g} of the limit"}


def against_amici(core, core_file, source, names, grid, runner, writer, refusal_text) -> dict:
    """ACCEPTANCE, "Reader L1: files libroadrunner cannot simulate": AMICI as the reference."""
    import numpy as np

    work = Path(core_file).with_suffix(".amici")
    r = subprocess.run([str(ROOT / ".ref-env-amici" / "bin" / "python"), "-I", str(ROOT / "gates" / "amici_reference.py"),
                        source, str(work), json.dumps({"names": names, "grid": grid})],
                       capture_output=True, text=True, timeout=1500)
    try:
        out = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        out = {"error": "AMICI process failed"}
    if "values" not in out:
        return {"n": "reference_failed", "n_error": f"libroadrunner: {refusal_text[:150]}; AMICI: {out['error'][:150]}"}
    values, status, error = core_trajectories(core, names, grid, Path(core_file).with_suffix(""), runner)
    if values is None:
        return {"n": status, "n_error": error[:300]}
    ref = np.array([[float(v) for v in row] for row in out["values"]])
    if values.shape != ref.shape:
        return {"n": "fail", "n_error": f"shape {values.shape} against {ref.shape}"}
    ok, worst = writer.judge(values, ref)
    return {"n": "pass", "n_worst": worst, "reference": "amici"} if ok else {
        "n": "fail", "n_error": "trajectories differ from AMICI"}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def simulate_job(job: tuple[str, str, str]) -> dict:
    """``one`` in its own process."""
    try:
        r = subprocess.run([sys.executable, "-I", __file__, "--one", *job], capture_output=True, text=True,
                           timeout=1800)
        rec = json.loads(r.stdout.strip().splitlines()[-1])
        if "n_error" in rec:  # results carry no local paths
            rec["n_error"] = re.sub(r"(/[\w.+-]+){2,}/?", "<path>", rec["n_error"])
        return rec
    except (IndexError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
        return {"n": "fail", "n_error": f"check process failed: {type(e).__name__}"}


def refusal(r: dict) -> str:
    return r.get("feature") or "invalid: " + re.sub(r"'[^']*'|\b(reaction|rule|assignment|event) \S+", "_", r["invalid"])


def dump_files(files: list[str], dump: Path) -> list[dict]:
    """``examples/l2_dump`` on ``files``: a record per file, with ``read``."""
    dump.mkdir(parents=True, exist_ok=True)
    (dump / "files.list").write_text("".join(f + "\n" for f in files))
    cargo("run", "--release", "-q", "-p", "pkt-sbml", "--example", "l2_dump", "--", str(dump / "files.list"), str(dump))
    records = [json.loads(x) for x in (dump / "manifest.jsonl").read_text().splitlines()]
    for r in records:
        r["read"] = not ("feature" in r or "invalid" in r)
        r["dump"] = dump
    return records


def generated_l1v1(cases: dict[str, dict[str, dict]], work: Path) -> list[str]:
    """The writer's Level 1 Version 1 document of each case, from its highest level and version read, named as a
    Test Suite file (with the case's settings beside it)."""
    order = [(c, max(v for v, r in vs.items() if r["read"])) for c, vs in sorted(cases.items())
             if any(r["read"] for r in vs.values())]
    out, target = work / "l1v1-write", work / "l1v1"
    out.mkdir(parents=True, exist_ok=True)
    target.mkdir(parents=True, exist_ok=True)
    (out / "w.list").write_text("".join(cases[c][v]["file"] + "\n" for c, v in order))
    cargo("run", "--release", "-q", "-p", "pkt-sbml", "--example", "levels_dump", "--", str(out / "w.list"), str(out))
    files = []
    for r in [json.loads(x) for x in (out / "manifest.jsonl").read_text().splitlines()]:
        if r.get("l1v1") is not True:
            continue
        case, source = order[r["n"]][0], Path(r["file"])
        file = target / f"{case}-sbml-l1v1.xml"
        file.write_text((out / f"{r['n']}.l1v1.xml").read_text())
        (target / f"{case}-settings.txt").write_text(source.with_name(f"{case}-settings.txt").read_text())
        files.append(str(file))
    return files


def l1v1_files(tree: str) -> list[str]:
    out = []
    for f in sorted(glob.glob(f"{tree}/src/**/*.xml", recursive=True)):
        tag = re.search(r"<sbml\b[^>]*>", Path(f).read_text(errors="replace")[:6000])
        if tag and all(re.search(rf"\b{k}\s*=\s*[\"']1[\"']", tag[0]) for k in ("level", "version")):
            out.append(f)
    return out


def compare_read(records: list[dict], jobs: int, runner: str) -> tuple[dict, list[tuple[dict, dict]]]:
    """N on every record read: the counts, and each compared record with its result."""
    todo = [r for r in records if r["read"]]
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(simulate_job, [(str(r["dump"] / f"{r['n']}.core.json"), r["file"], runner)
                                               for r in todo]))
    summary = {"files": len(records), "read": sum(r["read"] for r in records),
               "not_writable": sum("write_error" in r for r in records), "compared": len(todo),
               "not_run_by_reason": dict(collections.Counter(
                   re.sub(r"'[^']*'", "_", x["n_error"]) for x in results if x["n"] == "not_run").most_common()),
               "results": dict(collections.Counter(x["n"] for x in results)),
               "worst_fraction_of_limit": max((x.get("n_worst", 0.0) for x in results), default=0.0)}
    return summary, list(zip(todo, results))


def across_versions(cases: dict[str, dict[str, dict]], low: str) -> tuple[dict, list[dict]]:
    """Every two read files of a case, one of them of level ``low``: counts per pair of versions, and per case the
    differences (their cause, the parts, the pairs with them)."""
    pairs: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    differs: dict[tuple, list[str]] = collections.defaultdict(list)
    for case, vs in sorted(cases.items()):
        read = {v: json.loads((r["dump"] / f"{r['n']}.core.json").read_text()) for v, r in sorted(vs.items()) if r["read"]}
        for a, b in itertools.combinations(sorted(read), 2):
            if not (a.startswith(low) or b.startswith(low)):
                continue
            x, y = read[a], read[b]
            count = pairs[f"{a}~{b}"]
            if {k: v for k, v in x.items() if k != "source"} == {k: v for k, v in y.items() if k != "source"}:
                count["identical"] += 1
            elif canonical(x) == canonical(y):
                count["equal_up_to_order"] += 1
            else:
                count["differ"] += 1
                x, y = canonical(x), canonical(y)
                parts = tuple(sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k)))
                differs[case, cause(x, y, a), parts].append(f"{a}~{b}")
    total = sum(pairs.values(), collections.Counter())
    listed = [{"case": c, "cause": w, "parts": list(p), "pairs": v} for (c, w, p), v in sorted(differs.items())]
    by_cause = collections.Counter()
    for x in listed:
        by_cause[x["cause"]] += len(x["pairs"])
    return ({"pairs_compared": sum(total.values()), **total, "differ_by_cause": dict(by_cause.most_common()),
             "by_pair": {k: dict(v) for k, v in sorted(pairs.items())}}, listed)


def reason_class(line: str) -> str:
    """An importer's refusal without the ids it names."""
    line = re.sub(r'"[^"]*"|\([^()]*\)', "_", line.removeprefix("pktcore-fit: "))
    return re.sub(r"\b(observable|noise)Parameter\d+_\w+", r"\1Parameter", line).strip()


def benchmarks_import(benchmarks: str, work: Path, target: Path) -> dict:
    cargo("build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-fit")
    out = {}
    for d in sorted(glob.glob(f"{benchmarks}/problems/*/v1")):
        name = Path(d).parent.name
        levels = sorted({level(f) or "?" for f in glob.glob(f"{d}/*.xml")})
        r = subprocess.run([str(target / "release" / "pktcore-fit"), "import", d,
                            str(work / f"{name}.problem.json")], capture_output=True, text=True, timeout=600)
        out[name] = {"sbml_level": "".join(levels), "imported": r.returncode == 0,
                     "reason": None if r.returncode == 0 else reason_class((r.stderr.strip().splitlines() or ["?"])[-1])}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--benchmarks")
    ap.add_argument("--e-baseline", default=str(ROOT / "gates" / "sbml_reader_e.baseline"))
    ap.add_argument("--e-only", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--level", choices=("1", "2", "3"), default="2")
    ap.add_argument("--libsbml-tests")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    low = f"l{args.level}"
    args.out = args.out or str(ROOT / "gates" / "results" / f"sbml_l{args.level}_reader.json")
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    hashes = reader_hash(e_inputs(args.suite, args.benchmarks), work)
    hashes = portable(hashes, args.suite, args.benchmarks)
    (work / "e.baseline").write_text("\n".join(hashes) + "\n")
    if args.e_only:
        print(f"{len(hashes)} inputs hashed to {work / 'e.baseline'}")
        return 0
    before = portable(Path(args.e_baseline).read_text().splitlines(), args.suite, args.benchmarks)
    e = {"inputs": len(hashes), "baseline_inputs": len(before), "identical": before == hashes, **e_check(before, hashes)}

    cargo("build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run")
    runner = str(Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release" / "pktcore-run")

    files = sorted(glob.glob(f"{args.suite}/*/*-sbml-l*.xml"))
    cases: dict[str, dict[str, dict]] = collections.defaultdict(dict)

    def add(records):
        for r in records:
            case, version = re.match(r"(.*)-sbml-(l\dv\d)\.xml", Path(r["file"]).name).groups()
            cases[case][version] = r

    def named(r):
        return Path(r["file"]).name.removesuffix(".xml").replace("-sbml-", " ")

    add(dump_files(files, work / "dump"))
    here = [(c, v, r) for c, vs in sorted(cases.items()) for v, r in sorted(vs.items()) if v.startswith(low)]

    features = collections.Counter(refusal(r) for _, _, r in here if not r["read"])
    by_version = {v: {"files": sum(x == v for _, x, _ in here), "read": sum(x == v and r["read"] for _, x, r in here),
                      "refused_by_feature": dict(collections.Counter(
                          refusal(r) for _, x, r in here if x == v and not r["read"]).most_common())}
                  for v in sorted({v for _, v, _ in here})}
    here_cases = sorted({c for c, _, _ in here})
    read_cases = sorted({c for c, _, r in here if r["read"]})

    n_summary, compared = compare_read([r for _, _, r in here], args.jobs, runner)
    results = [x for _, x in compared]
    worst = max(((x.get("n_worst", 0.0), named(r)) for r, x in compared), default=(0.0, ""))
    not_passed = [{"file": named(r), "n": x["n"], "n_error": x.get("n_error", "")} for r, x in compared if x["n"] not in ("pass", "suite_pass")]
    not_writable = [named(r) for _, _, r in here if "write_error" in r]

    extra = {}
    if low == "l1":
        generated = dump_files(generated_l1v1(cases, work), work / "l1v1-dump")
        add(generated)
        inputs = [("l1v1_written_by_this_writer", generated, named)]
        if args.libsbml_tests:
            tree = args.libsbml_tests
            inputs.append(("l1v1_of_libsbml_tests", dump_files(l1v1_files(tree), work / "libsbml-dump"),
                           lambda r: Path(r["file"]).name))
        for name, records, ident in inputs:
            counts, pairs = compare_read(records, args.jobs, runner)
            refused = collections.Counter(refusal(r) for r in records if not r["read"])
            extra[name] = {**counts, "refused_by_feature": dict(refused.most_common())}
            results += [x for _, x in pairs]
            not_passed += [{"file": ident(r), "n": x["n"], "n_error": x.get("n_error", "")}
                           for r, x in pairs if x["n"] not in ("pass", "suite_pass")]
            not_writable += [ident(r) for r in records if "write_error" in r]

    across, differs = across_versions(cases, low)

    summary = {
        "E": e,
        "level": int(args.level), "files": len(here), "cases": len(here_cases),
        "files_read": sum(r["read"] for _, _, r in here), "cases_read": len(read_cases),
        "files_not_writable": not_writable,
        "refused_files_by_feature": dict(features.most_common()), "by_version": by_version,
        "N": {**n_summary, "worst_at": worst[1]},
        **extra,
        "across_versions": across,
    }
    if args.benchmarks:
        b = benchmarks_import(args.benchmarks, work, Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")))
        summary["benchmarks_v1"] = {
            "problems": len(b), "imported": sum(x["imported"] for x in b.values()),
            "l2_problems": sum(x["sbml_level"] == "2" for x in b.values()),
            "l2_imported": sum(x["imported"] for x in b.values() if x["sbml_level"] == "2"), "by_problem": b}
    Path(args.out).write_text(json.dumps(
        {"command": f"gates/sbml_reader.py --level {args.level}" + (" --libsbml-tests <libSBML>" if args.libsbml_tests else ""), "rule": {"rtol": 1e-6, "atol": 1e-10}, "summary": summary,
         "n_not_passed": not_passed, "differ_across_versions": differs}, indent=1) + "\n")
    brief = {k: v for k, v in summary.items() if k != "benchmarks_v1"}
    print(json.dumps(brief, indent=1))
    ok = e["pass"] and not any(x["n"] in ("fail", "suite_fail") for x in results) and not summary["files_not_writable"]
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print(json.dumps(one(*sys.argv[2:5])))
        sys.exit(0)
    sys.exit(main())
