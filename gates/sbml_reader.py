"""ACCEPTANCE R, "SBML Level 2 reader" and, with ``--level 1`` or ``--level 3``, the Level 1 and Level 3 reader of
"every level and version".

    .ref-env-074/bin/python -I gates/sbml_reader.py --suite <SBML Test Suite 3.5.0>/semantic --work <folder> \
        --e-baseline <hashes of the reader before Level 2> [--level 1|2|3] [--benchmarks <petab-benchmark-problems>] \
        [--libsbml-tests <libSBML source tree>]

Below, "L2" is the level given.

- E: the reader's output hash (``examples/reader_hash``) on every Level 3 input (Test Suite, fixtures, the benchmark
  problems' Level 3 models and their PEtab directories) equals that of ``--e-baseline``, a file the same command
  wrote at the commit before Level 2 with ``--e-only`` (``<work>/e.hashes``);
- N (Level 1): the Test Suite has no Level 1 Version 1 file, so these are compared too, counted apart: the Level 1
  Version 1 document the writer makes of each Test Suite case the reader takes (``examples/levels_dump``, from its
  highest level and version read; this project's writer, so not an independent input) and, with
  ``--libsbml-tests``, the Level 1 Version 1 files of libSBML's own tests (read in place; no settings file, so every
  id both files share is compared);
- N: every Test Suite L2 file the reader takes: its core model, written by ``pkt_sbml::write``, against the L2 file
  itself, both in libroadrunner, by the rule and on the listed variables of ``x1_sbml_writer.py``;
- the core models of every two of a case's files (every level and version, one of them of this level) are equal
  where both are read (all but ``source``; canonical: lists ordered by id); differences are listed; the generated
  Level 1 Version 1 documents are such files;
- a difference between the two is given its cause (``cause``): number literals that differ beyond 12 digits, an
  operator nested in one file and not in the other, or a construct the lower level lacks;
- refusals of L2 files counted by feature and version; with ``--benchmarks``, what ``pktcore-fit import`` does with each v1
  problem (read in place).

Result: ids, counts and fractions only. libSBML and libroadrunner are test-only references.
"""
from __future__ import annotations

import argparse
import collections
import glob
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


def simulate_job(job: tuple[str, str]) -> dict:
    """``x1_sbml_writer.py``'s comparison of one written file with its source, in its own process."""
    written, source = job
    try:
        r = subprocess.run([sys.executable, "-I", str(X1), "--one", written, source], capture_output=True, text=True,
                           timeout=1800)
        rec = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
        rec = {"n": "fail", "n_error": f"check process failed: {type(e).__name__}"}
    rec.pop("errors", None)  # libSBML validity of the writer's files is X1's check, not this one's
    return rec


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


def compare_read(records: list[dict], jobs: int) -> tuple[dict, list[tuple[dict, dict]]]:
    """N on every record read: the counts, and each compared record with its result."""
    todo = [r for r in records if r["read"] and "write_error" not in r]
    with ThreadPoolExecutor(jobs) as pool:
        results = list(pool.map(simulate_job, [(str(r["dump"] / f"{r['n']}.written.xml"), r["file"]) for r in todo]))
    summary = {"files": len(records), "read": sum(r["read"] for r in records),
               "not_writable": sum("write_error" in r for r in records), "compared": len(todo),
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
    ap.add_argument("--e-baseline")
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
    if args.e_only:
        print(f"{len(hashes)} inputs hashed to {work / 'e.hashes'}")
        return 0
    if not args.e_baseline:
        ap.error("--e-baseline is required")
    before = Path(args.e_baseline).read_text().splitlines()
    changed = sorted(set(before) ^ set(hashes))
    e = {"inputs": len(hashes), "baseline_inputs": len(before), "identical": before == hashes,
         "refused_before_and_after": sum(h.startswith("ERR[") for h in hashes), "changed": changed[:20]}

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

    n_summary, compared = compare_read([r for _, _, r in here], args.jobs)
    results = [x for _, x in compared]
    worst = max(((x.get("n_worst", 0.0), named(r)) for r, x in compared), default=(0.0, ""))
    not_passed = [{"file": named(r), "n": x["n"]} for r, x in compared if x["n"] != "pass"]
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
            counts, pairs = compare_read(records, args.jobs)
            refused = collections.Counter(refusal(r) for r in records if not r["read"])
            extra[name] = {**counts, "refused_by_feature": dict(refused.most_common())}
            results += [x for _, x in pairs]
            not_passed += [{"file": ident(r), "n": x["n"]} for r, x in pairs if x["n"] != "pass"]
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
    ok = e["identical"] and not any(x["n"] == "fail" for x in results) and not summary["files_not_writable"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
