"""Score a G1 result file again under the current G1 rule (ACCEPTANCE.md), from the differences it stores.

The rule (owner amendments 2026-12-24): a trajectory passes when `max_t |core - ref| <= 1e-6 max_t |ref| + floor`,
floor the larger of the reference's and the core's absolute tolerances (read from the file: `reference.atol` and
`core_atol`; a file without `core_atol` predates the second amendment, its reference and core both ran at 1e-10). The earlier rules (1e-6 of the largest value;
`<= 1e-12` for an identically 0 reference) are stricter at every trajectory, so a trajectory that passed then
passes now, and every one that failed is in the file with its largest difference and its scale
(`max_abs_diff / max_rel_diff`; for an identically 0 reference the difference is the core's largest value): the
rescoring is exact. Except where the run cut a case's list of failed trajectories at 20 (`failed[:20]`): if those
pass now, the rest is unknown and the case is `undetermined` (not a pass; the gate's status is then `not run` if
nothing fails). The stored records stay, each with `ok` under the current rule: running it again changes nothing.

    python3 gates/g1_rescore.py gates/results/g1_random.json [--out FILE]   (default: in place)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOL_REL = 1e-6
CAP = 20


def trajectory_ok(d: dict, atol: float) -> tuple[bool, float]:
    """(passes, difference / bound) of one stored trajectory record."""
    if "max_abs_diff" not in d:  # e.g. "reference not finite"
        return False, float("inf")
    diff = d["max_abs_diff"]
    if d.get("scale") is not None:
        scale = d["scale"]
    elif d.get("max_rel_diff") is None:
        scale = 0.0
    else:
        scale = diff / d["max_rel_diff"] if d["max_rel_diff"] > 0 else 0.0
    bound = TOL_REL * scale + atol
    return diff <= bound, diff / bound


def rescore(doc: dict) -> dict:
    """Idempotent: every stored record is kept (with `ok` and `of_bound` under the current rule), and whether a
    case's list was cut is decided once, from the list as the run wrote it, and kept in `truncated`."""
    atol = max(float(doc["reference"]["atol"]), float(doc.get("core_atol", doc["reference"]["atol"])))
    for rec in doc["results"]:
        cases = rec.get("cases")
        if not cases:
            continue
        for c in cases:
            if c.get("outcome") not in ("compared", "undetermined"):
                continue
            stored = c.get("failed", [])
            if "truncated" not in c:
                c["truncated"] = c["n_failed"] > len(stored) if "n_failed" in c else len(stored) >= CAP
            n_now = 0
            for d in stored:
                ok, ratio = trajectory_ok(d, atol)
                d["of_bound"] = ratio
                d["ok"] = ok
                n_now += not ok
            c["n_failed_now"] = n_now
            if n_now:
                c.update(ok=False, outcome="compared")
                c.pop("note", None)
            elif not c["truncated"]:
                c.update(ok=True, outcome="compared")
                c.pop("note", None)
            else:
                c.update(ok=False, outcome="undetermined",
                         note=f"the run kept only the first {len(stored)} failed trajectories; they pass now, the rest unknown")
        counts = {}
        for c in cases:
            k = "pass" if c["ok"] else c["outcome"] if c["outcome"] != "compared" else "fail"
            counts[k] = counts.get(k, 0) + 1
        rec["counts"] = counts
        if rec.get("outcome") in ("pass", "fail", "undetermined"):  # not refusals or harness errors
            others = len(cases) - counts.get("pass", 0) - counts.get("undetermined", 0)
            rec["outcome"] = "pass" if counts.get("pass", 0) == len(cases) else (
                "undetermined" if others == 0 else "fail")
    # the gate's status: pass / fail / not run (CLAUDE.md); a mechanism left undetermined is not a pass
    statuses = [r["outcome"] for r in doc["results"]]
    if "status" in doc:
        doc["status"] = "pass" if all(x in ("pass", "refused") for x in statuses) else (
            "not run" if all(x in ("pass", "refused", "undetermined") for x in statuses) else "fail")
    if "summary" in doc:
        doc["summary"] = {r["mechanism"]: r["outcome"] for r in doc["results"]}
    doc["tolerance"] = {"rel_of_max": TOL_REL, "abs": atol,
                        "rule": "max_t |core - ref| <= rel_of_max * max_t |ref| + abs"}
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    src = Path(args.file)
    doc = json.loads(src.read_text())
    doc = rescore(doc)
    rel = lambda p: p.resolve().relative_to(ROOT).as_posix() if p.resolve().is_relative_to(ROOT) else p.name
    out = Path(args.out) if args.out else src
    doc.setdefault("rescored", []).append(
        {"command": f"python3 gates/g1_rescore.py {rel(src)}" + (f" --out {rel(out)}" if args.out else ""),
         "rule": doc["tolerance"]["rule"], "abs": doc["tolerance"]["abs"]})
    out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{rel(out)}: {doc.get('status', '?')}", {r["mechanism"]: (r["outcome"], r.get("counts")) for r in doc["results"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
