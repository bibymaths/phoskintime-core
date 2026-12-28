"""ACCEPTANCE R, "SBML Level 2 reader" and, with ``--level 1``, the Level 1 reader of "every level and version".

    .ref-env-074/bin/python -I gates/sbml_reader.py --suite <SBML Test Suite 3.5.0>/semantic --work <folder> \
        --e-baseline <hashes of the reader before Level 2> [--level 1|2] [--benchmarks <petab-benchmark-problems>]

Below, "L2" is the level given.

- E: the reader's output hash (``examples/reader_hash``) on every Level 3 input (Test Suite, fixtures, the benchmark
  problems' Level 3 models and their PEtab directories) equals that of ``--e-baseline``, a file the same command
  wrote at the commit before Level 2 with ``--e-only`` (``<work>/e.hashes``);
- N: every Test Suite L2 file the reader takes: its core model, written by ``pkt_sbml::write``, against the L2 file
  itself, both in libroadrunner, by the rule and on the listed variables of ``x1_sbml_writer.py``;
- the core models of a case's L2 and L3 files are equal where both are read (all but ``source``; canonical: lists
  ordered by id); differences are listed;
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
        r = subprocess.run([str(target / "release" / "pktcore-fit"), "import", d, "--out",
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
    ap.add_argument("--level", choices=("1", "2"), default="2")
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

    files = sorted(glob.glob(f"{args.suite}/*/*-sbml-l[{args.level}3]v*.xml"))
    (work / "n.list").write_text("\n".join(files) + "\n")
    dump = work / "dump"
    cargo("run", "--release", "-q", "-p", "pkt-sbml", "--example", "l2_dump", "--", str(work / "n.list"), str(dump))
    records = [json.loads(x) for x in (dump / "manifest.jsonl").read_text().splitlines()]
    cases: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in records:
        case, version = re.match(r"(.*)-sbml-(l\dv\d)\.xml", Path(r["file"]).name).groups()
        r["read"] = not ("feature" in r or "invalid" in r)
        cases[case][version] = r

    l2 = [(c, v, r) for c, vs in sorted(cases.items()) for v, r in sorted(vs.items()) if v.startswith(low)]

    def refusal(r):
        return r.get("feature") or "invalid: " + re.sub(r"'[^']*'|\b(reaction|rule|assignment|event) \S+", "_", r["invalid"])

    features = collections.Counter(refusal(r) for _, _, r in l2 if not r["read"])
    by_version = {v: {"files": sum(x == v for _, x, _ in l2), "read": sum(x == v and r["read"] for _, x, r in l2),
                      "refused_by_feature": dict(collections.Counter(
                          refusal(r) for _, x, r in l2 if x == v and not r["read"]).most_common())}
                  for v in sorted({v for _, v, _ in l2})}
    l2_cases = sorted({c for c, _, _ in l2})
    read_cases = sorted({c for c, _, r in l2 if r["read"]})

    jobs = [(c, v, r) for c, v, r in l2 if r["read"] and "write_error" not in r]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(simulate_job, [(str(dump / f"{r['n']}.written.xml"), r["file"]) for _, _, r in jobs]))
    n_count = collections.Counter(x["n"] for x in results)
    worst = max((x.get("n_worst", 0.0), f"{c} {v}") for (c, v, _), x in zip(jobs, results))
    not_passed = [{"case": c, "version": v, "n": x["n"]}
                  for (c, v, _), x in zip(jobs, results) if x["n"] != "pass"]

    core = lambda r: json.loads((dump / f"{r['n']}.core.json").read_text())  # noqa: E731
    same = collections.Counter()
    differs, one_level_only = [], []
    for c, vs in sorted(cases.items()):
        three = [r for v, r in sorted(vs.items(), reverse=True) if v.startswith("l3")]
        for v, r in sorted(vs.items()):
            if not v.startswith(low) or not three:
                continue
            l3r = next((x for x in three if x["read"]), None)
            if r["read"] and l3r:
                a, b = core(r), core(l3r)
                if {k: x for k, x in a.items() if k != "source"} == {k: x for k, x in b.items() if k != "source"}:
                    same["identical"] += 1
                elif canonical(a) == canonical(b):
                    same["equal_up_to_order"] += 1
                else:
                    same["differ"] += 1
                    a, b = canonical(a), canonical(b)
                    differs.append({"case": c, "version": v, "cause": cause(a, b, v),
                                    "parts": sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))})
            elif r["read"] or l3r:
                side = f"{low}_only" if r["read"] else "l3_only"
                same[side] += 1
                one_level_only.append({"case": c, "version": v, "read": side,
                                       "other_refused": refusal(three[0] if r["read"] else r)})

    summary = {
        "E": e,
        "level": int(args.level), "files": len(l2), "cases": len(l2_cases),
        "files_read": sum(r["read"] for _, _, r in l2), "cases_read": len(read_cases),
        "files_not_writable": [f"{c} {v}" for c, v, r in l2 if "write_error" in r],
        "refused_files_by_feature": dict(features.most_common()), "by_version": by_version,
        "N": {"compared": len(jobs), "results": dict(n_count), "worst_fraction_of_limit": worst[0], "worst_at": worst[1]},
        "against_L3": {**same, "differ_by_cause": dict(collections.Counter(x["cause"] for x in differs)), "one_level_only_refusals": dict(collections.Counter(
            f"{x['read']}: {x['other_refused']}" for x in one_level_only).most_common())},
    }
    if args.benchmarks:
        b = benchmarks_import(args.benchmarks, work, Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")))
        summary["benchmarks_v1"] = {
            "problems": len(b), "imported": sum(x["imported"] for x in b.values()),
            "l2_problems": sum(x["sbml_level"] == "2" for x in b.values()),
            "l2_imported": sum(x["imported"] for x in b.values() if x["sbml_level"] == "2"), "by_problem": b}
    Path(args.out).write_text(json.dumps(
        {"command": f"gates/sbml_reader.py --level {args.level}", "rule": {"rtol": 1e-6, "atol": 1e-10}, "summary": summary,
         "n_not_passed": not_passed, "differ_from_l3": differs, "one_level_only": one_level_only}, indent=1) + "\n")
    brief = {k: v for k, v in summary.items() if k != "benchmarks_v1"}
    print(json.dumps(brief, indent=1))
    ok = e["identical"] and not any(x["n"] == "fail" for x in results) and not summary["files_not_writable"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
