"""Score a G1 result file again under the current G1 rule (ACCEPTANCE.md), from the differences it stores.

The rule (owner amendment 2026-12-24): a trajectory passes when `max_t |core - ref| <= 1e-6 max_t |ref| + atol_ref`,
atol_ref the reference run's absolute tolerance (read from the file). The earlier rules (1e-6 of the largest value;
`<= 1e-12` for an identically 0 reference) are stricter at every trajectory, so a trajectory that passed then
passes now, and every one that failed is in the file with its largest difference and its scale
(`max_abs_diff / max_rel_diff`; for an identically 0 reference the difference is the core's largest value): the
rescoring is exact. Except where the file cut a case's list of failed trajectories at 20 (`failed[:20]`, before
`n_failed` was recorded): if those 20 pass now, the rest is unknown and the case is `undetermined` (not a pass).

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
    atol = float(doc["reference"]["atol"])
    for rec in doc["results"]:
        cases = rec.get("cases")
        if not cases:
            continue
        for c in cases:
            if c.get("outcome") not in ("compared", "undetermined"):
                continue
            kept = []
            for d in c.get("failed", []):
                ok, ratio = trajectory_ok(d, atol)
                d["of_bound"] = ratio
                d["ok"] = ok
                if not ok:
                    kept.append(d)
            stored = len(c.get("failed", []))
            known_all = c["n_failed"] == stored if "n_failed" in c else stored < CAP
            c["failed"] = kept
            c["n_failed_known"] = len(kept)
            if kept:
                c.update(ok=False, outcome="compared")
            elif known_all:
                c.update(ok=True, outcome="compared")
            else:
                c.update(ok=False, outcome="undetermined",
                         note=f"the file kept only the first {CAP} failed trajectories; they pass now, the rest unknown")
        counts = {}
        for c in cases:
            k = "pass" if c["ok"] else c["outcome"] if c["outcome"] != "compared" else "fail"
            counts[k] = counts.get(k, 0) + 1
        rec["counts"] = counts
        if rec.get("outcome") in ("pass", "fail", "undetermined"):  # not refusals or harness errors
            others = len(cases) - counts.get("pass", 0) - counts.get("undetermined", 0)
            rec["outcome"] = "pass" if counts.get("pass", 0) == len(cases) else (
                "undetermined" if others == 0 else "fail")
    statuses = [r["outcome"] for r in doc["results"]]
    if "status" in doc:
        doc["status"] = "pass" if all(s in ("pass", "refused") for s in statuses) else (
            "undetermined" if all(s in ("pass", "refused", "undetermined") for s in statuses) else "fail")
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
