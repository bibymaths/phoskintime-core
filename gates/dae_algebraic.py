"""ACCEPTANCE, "Algebraic rules: index-1 DAE": the SBML Test Suite's AlgebraicRule cases against the suite's results.

    python3 gates/dae_algebraic.py --suite <SBML Test Suite 3.5.0>/semantic --work <folder> --out <result.json>

The models are the Rust reader's (``examples/l2_dump``, which reads every level), run by ``pktcore-run``. Stdlib only.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import math
import re
import subprocess
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("bdf", "radau5")
RTOL, ATOL = 1e-10, 1e-14


def number(v: str) -> float:
    return float(v.strip().replace("INF", "inf").replace("NaN", "nan"))


def cases(suite: str) -> list[str]:
    out = []
    for m in sorted(glob.glob(f"{suite}/*/*-model.m")):
        if re.search(r"\bAlgebraicRule\b", Path(m).read_text(errors="replace")):
            out.append(Path(m).parent.name)
    return out


def amount_species(source: str) -> dict[str, tuple[bool, str]]:
    """Every species of the file: (its symbol is an amount, its compartment)."""
    out = {}
    zero = set()
    elements = list(ET.parse(source).getroot().iter())
    for e in elements:
        if e.tag.endswith("}compartment") and e.get("spatialDimensions", "").strip() == "0":
            zero.add(e.get("id"))
    for e in elements:
        if e.tag.endswith("}species") or e.tag.endswith("}specie"):
            comp = e.get("compartment")
            sid = e.get("id") or e.get("name")
            out[sid] = (e.get("hasOnlySubstanceUnits", "false").strip() in ("true", "1") or comp in zero, comp)
    return out


def judge(record: dict, source: str, method: str, runner: str, work: Path) -> dict:
    case = Path(source).parent.name
    name = Path(source).name
    if "feature" in record or "invalid" in record:
        why = f"reader refuses: {record['feature']}" if "feature" in record else f"reader: {record['invalid']}"
        return {"file": name, "status": "not_run", "reason": why}
    core = json.loads((work / "dump" / f"{record['n']}.core.json").read_text())
    settings = {}
    for line in (Path(source).parent / f"{case}-settings.txt").read_text().splitlines():
        k, _, v = line.partition(":")
        settings[k.strip()] = v.strip()
    listed = lambda key: [v.strip() for v in settings.get(key, "").split(",") if v.strip()]
    names = listed("variables")
    start, duration, steps = float(settings["start"]), float(settings["duration"]), int(settings["steps"])
    times = [start + duration * k / steps for k in range(steps + 1)]
    symbols = {x["id"] for part in ("constants", "discrete", "states") for x in core[part]}
    symbols |= {a["target"] for a in core["assignments"]}
    rates = {r["id"]: r["rate"] for r in core["reactions"]}
    missing = [n for n in names if n not in symbols and n not in rates]
    if missing:
        return {"file": name, "status": "fail", "reason": f"listed variables not in the model: {missing}"}
    core["assignments"] += [{"target": n, "math": rates[n]} for n in names if n in rates]
    species = amount_species(source)
    # the compartment of a converted species, selected with it
    convert = {}
    for n in names:
        if n in species:
            is_amount, comp = species[n]
            if n in listed("amount") and not is_amount:
                convert[n] = ("*", comp)
            elif n in listed("concentration") and is_amount:
                convert[n] = ("/", comp)
    selections = names + sorted({c for _, c in convert.values()} - set(names))
    stem = work / f"{record['n']}-{method}"
    model, job = stem.with_suffix(".model.json"), stem.with_suffix(".job.json")
    model.write_text(json.dumps(core))
    job.write_text(json.dumps({"model": str(model), "rtol": RTOL, "atol": ATOL, "lanes": 1, "method": method,
                               "cases": [{"name": "n", "times": times, "selections": selections}]}))
    try:
        r = subprocess.run([runner, str(job)], capture_output=True, text=True, timeout=600)
        out = json.loads(r.stdout)
    except subprocess.TimeoutExpired:
        return {"file": name, "status": "fail", "reason": "engine: timeout"}
    except json.JSONDecodeError:
        error = (r.stderr.strip().splitlines() or ["no output"])[-1]
        status = "not_run" if "unsupported" in error else "fail"
        return {"file": name, "status": status, "reason": f"engine: {error}"}
    if "compile_error" in out:
        return {"file": name, "status": "not_run", "reason": f"engine refuses: {out['compile_error']}"}
    result = out["results"][0]
    if not result["ok"]:
        # a refusal by name is "not run", a solve that fails is a failure
        status = "not_run" if "unsupported" in result["error"].lower() else "fail"
        return {"file": name, "status": status, "reason": f"engine: {result['error']}"}
    values = [[math.nan if v is None else float(v) for v in row] for row in result["values"]]
    with (Path(source).parent / f"{case}-results.csv").open() as f:
        rows = [r for r in csv.reader(f) if r]
    header = [h.strip() for h in rows[0]]
    expected = [[number(v) for v in r] for r in rows[1:]]
    if len(expected) != len(values):
        return {"file": name, "status": "fail", "reason": f"{len(values)} rows against {len(expected)}"}
    atol, rtol = float(settings["absolute"]), float(settings["relative"])
    worst, at = 0.0, ""
    for j, n in enumerate(names):
        for i, row in enumerate(values):
            got = row[j]
            if n in convert:
                op, comp = convert[n]
                size = row[selections.index(comp)]
                got = got * size if op == "*" else got / size
            exp = expected[i][header.index(n)]
            if got == exp or (math.isnan(got) and math.isnan(exp)):
                continue
            frac = abs(got - exp) / (atol + rtol * abs(exp))
            if math.isnan(frac):
                frac = math.inf
            if frac > worst:
                worst, at = frac, f"{n} at t = {times[i]}"
    if worst <= 1.0:
        return {"file": name, "status": "pass", "worst": worst}
    return {"file": name, "status": "fail", "reason": f"differs: {worst:.3g} of the limit ({at})", "worst": worst}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    cargo = lambda *args: subprocess.run(["cargo", *args], cwd=ROOT, check=True)
    cargo("build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run")
    target = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ROOT,
                                       check=True, capture_output=True, text=True).stdout)["target_directory"]
    runner = f"{target}/release/pktcore-run"
    ids = cases(a.suite)
    files = [f for c in ids for f in sorted(glob.glob(f"{a.suite}/{c}/*-sbml-*.xml"))]
    dump = a.work / "dump"
    dump.mkdir(parents=True, exist_ok=True)
    (dump / "files.list").write_text("".join(f + "\n" for f in files))
    cargo("run", "--release", "-q", "-p", "pkt-sbml", "--example", "l2_dump", "--", str(dump / "files.list"), str(dump))
    records = [json.loads(x) for x in (dump / "manifest.jsonl").read_text().splitlines()]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True, capture_output=True,
                            text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "crates"], cwd=ROOT, check=True, capture_output=True,
                                text=True).stdout.strip())
    result = {"gate": "algebraic rules (ACCEPTANCE, index-1 DAE)", "commit": commit, "dirty": dirty, "rtol": RTOL,
              "atol": ATOL, "cases": len(ids), "files": len(files)}
    for method in METHODS:
        with ThreadPoolExecutor(a.jobs) as pool:
            out = list(pool.map(lambda r: judge(r, r["file"], method, runner, a.work), records))
        for o in out:
            if "reason" in o:  # results carry no local paths
                o["reason"] = re.sub(r"(/[\w.+-]+){2,}/?", "<path>", o["reason"])[:300]
        counts = collections.Counter(o["status"] for o in out)
        by_case = collections.defaultdict(set)
        for o in out:
            by_case[o["file"].split("-sbml-")[0]].add(o["status"])
        case_counts = collections.Counter(
            "fail" if "fail" in s else "pass" if s == {"pass"} else "not_run" for s in by_case.values())
        not_run = collections.defaultdict(list)
        for o in out:
            if o["status"] == "not_run":
                not_run[o["reason"]].append(o["file"])
        result[method] = {
            "verdict": "fail" if counts["fail"] else "not run" if counts["not_run"] else "pass",
            "files": dict(counts),
            "cases": dict(case_counts),
            "worst_fraction_of_limit_of_passes": max((o["worst"] for o in out if o["status"] == "pass"), default=0.0),
            "failed": {o["file"]: o["reason"] for o in out if o["status"] == "fail"},
            "not_run": {k: v for k, v in sorted(not_run.items())},
        }
        print(method, result[method]["verdict"], dict(counts), dict(case_counts))
    a.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
