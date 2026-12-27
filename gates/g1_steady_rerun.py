"""Diagnosis (not a gate): G1 steady_state_all rerun on the gate's own exported draws with another core binary.

Per mechanism: the gate's batched job (``<orig>/<mech>/job.json``: the draws the reference exported, 4 lanes) run by
``--bin``; each case scored against the gate's reference (libroadrunner at rtol = atol = 1e-12 from the draw's SBML,
whose initial amounts are the reference's rest state) with the gate's rule (``g1_random.compare``). The reference
trajectories are cached under ``--cache`` (they depend on the SBML only). Also per compared case: the drift of the
conserved totals (left null space of the core model's stoichiometry) of the core's rest state from those of the guess
(the draw's initial amounts), relative to the largest total.

Run: ``.ref-env-074/bin/python -I gates/g1_steady_rerun.py --bin <pktcore-run> --orig runs/g1_12_steady
--cache runs/g1sr_cache --out runs/g1sr_<tag>.json [--only NAME ...] [--variants <g1_steady_diag work>]``
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gates"))


def laws(cm: dict) -> np.ndarray:
    """Orthonormal basis (rows) of the left null space of the core model's stoichiometry, entries at rounding level
    set to 0."""
    import scipy.linalg as sl

    ids = [s["id"] for s in cm["states"]]
    pos = {s: i for i, s in enumerate(ids)}
    cols = []
    for r in cm["reactions"]:
        c = np.zeros(len(ids))
        for sp, st in r["stoichiometry"].items() if isinstance(r["stoichiometry"], dict) else r["stoichiometry"]:
            if sp in pos:
                c[pos[sp]] += float(st)
        if np.any(c):
            cols.append(c)
    for rr in cm.get("rate_rules", []):
        if rr["target"] in pos:
            c = np.zeros(len(ids))
            c[pos[rr["target"]]] = 1.0
            cols.append(c)
    if not cols:
        return np.eye(len(ids))
    g = sl.null_space(np.array(cols)).T
    # supports exact (an entry at the decomposition's rounding times a state of 1e9 would read as drift), then
    # orthonormal again
    if not g.size:
        return g
    keep = np.abs(g) > 1e-12 * np.abs(g).max(axis=1, keepdims=True)
    g = np.linalg.qr(np.where(keep, g, 0.0).T)[0].T
    # Householder QR does not keep exact zeros: the union of the supports again
    return np.where(keep.any(axis=0), g, 0.0)


def main() -> int:
    import g1_random as G

    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--variants", default=None,
                    help="g1_steady_diag.py's work folder: a failing case is also scored against its reference "
                         "rest-state variants (<mech>/variants/<v>/<draw>/model.xml)")
    args = ap.parse_args()
    orig, cache = Path(args.orig), Path(args.cache)
    gate = json.loads((ROOT / "gates" / "results" / "g1_random_steady.json").read_text())
    out = []
    for g in gate["results"]:
        name = g["mechanism"]
        if args.only and name not in args.only:
            continue
        job = json.loads((orig / name / "job.json").read_text())
        times = job["cases"][0]["times"]
        variables = job["cases"][0]["selections"]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(job, fh)
        p = subprocess.run([args.bin, fh.name], capture_output=True, text=True)
        Path(fh.name).unlink()
        if p.returncode != 0:
            out.append({"mechanism": name, "error": p.stderr[-1500:]})
            print(name, "core error", p.stderr[-300:], flush=True)
            continue
        res = {r["name"]: r for r in json.loads(p.stdout)["results"]}
        counts: dict[str, int] = {}
        cases = []
        for label, r in res.items():
            draw = orig / name / "draws" / label
            cf = cache / name / f"{label}.npy"
            if cf.exists():
                ref = np.load(cf)
            else:
                try:
                    ref = G.reference(draw / "model.xml", times, variables)
                except Exception as exc:  # noqa: BLE001
                    cases.append({"draw": label, "outcome": "reference_failed", "error": str(exc)[:300]})
                    counts["reference_failed"] = counts.get("reference_failed", 0) + 1
                    continue
                cf.parent.mkdir(parents=True, exist_ok=True)
                np.save(cf, ref)
            if not r["ok"]:
                cases.append({"draw": label, "outcome": "core_failed", "error": r["error"][:300]})
                counts["core_failed"] = counts.get("core_failed", 0) + 1
                continue
            vals = np.asarray(r["values"], float)
            traj = G.compare(vals, ref, variables)
            ok = all(d["ok"] for d in traj)
            cm = json.loads((draw / "model.core.json").read_text())
            ns = len(cm["states"])
            guess = np.array([s["initial"] for s in cm["states"]], float)
            Gm = laws(cm)
            drift = None
            if Gm.shape[0] and Gm.shape[0] < ns:
                tg, tc = Gm @ guess, Gm @ vals[0, :ns]
                drift = float(np.abs(tc - tg).max() / max(np.abs(tg).max(), 1e-300))
            k = "pass" if ok else "fail"
            vs = {}
            if not ok and args.variants:
                for vd in sorted((Path(args.variants) / name / "variants").glob(f"*/{label}/model.xml")):
                    v = vd.parent.parent.name
                    vf = cache / name / f"{label}.{v}.npy"
                    try:
                        vref = np.load(vf) if vf.exists() else G.reference(vd, times, variables)
                    except Exception:  # noqa: BLE001
                        continue
                    np.save(vf, vref)
                    vs[v] = max(d.get("of_bound", np.inf) for d in G.compare(vals, vref, variables))
            counts[k] = counts.get(k, 0) + 1
            cases.append({"draw": label, "outcome": k, "worst_of_bound": max(d.get("of_bound", np.inf) for d in traj),
                          "totals_drift_rel": drift, **({"variants_of_bound": vs} if vs else {})})
        rec = {"mechanism": name, "counts": counts, "gate_counts": g.get("counts"), "cases": cases}
        out.append(rec)
        dr = [c["totals_drift_rel"] for c in cases if c.get("totals_drift_rel") is not None]
        print(f"{name:32} {counts} (gate {g.get('counts')}) max totals drift "
              f"{max(dr) if dr else None}", flush=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
