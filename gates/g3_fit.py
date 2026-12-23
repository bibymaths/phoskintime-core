"""G3 (fits), best objective and convergence rate, from finished runs.

ACCEPTANCE.md G3: same starts, seeds and bounds; ``best_core <= best_ref * (1 + 1e-6)``; convergence rate (share of
starts that report convergence and reach within 1e-6 relative of their own best) of the core ``>=`` the reference's.

Inputs:
- the G2 objective result (``gates/g2_objective.py``), which scores every sbmlsim fit (``sbmlsim_<k>``) and every
  core fit (``core_<k>``) with **PhosKinTime's own objective** at rtol = atol = 1e-10: both engines' end points are
  judged by one function;
- the reference's ``optimization/multistart_summary.csv`` (its own convergence report per start);
- the core's fit result (``pktcore-fit fit``; status ``converged`` or ``xtol`` = SciPy success, see ``fit.rs``).

The core's starts are the reference's own x0 of each start (``PetabExperiment_run_<k>.json`` fits[0].x0), so the
starts, seeds and bounds are the same by construction; this is checked (``x0`` equality is not re-read here: the
fit tool reads them from the same files).

Not covered here (reported as not run): fitted parameters (need identifiability from profiles/Laplace), profiles,
Laplace, MCMC.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

TOL = 1e-6


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g2", required=True, help="g2_objective result JSON")
    ap.add_argument("--summary", required=True, help="reference multistart_summary.csv")
    ap.add_argument("--core-fit", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    g2 = json.loads(Path(a.g2).read_text())
    obj = {r["point"]: r["terms"]["objective"]["ref"] for r in g2["rows"] if "terms" in r}
    ref_rows = {int(r["start_id"]): r for r in csv.DictReader(open(a.summary))}
    core = {int(r["start"]): r for r in json.loads(Path(a.core_fit).read_text())["starts"]}
    starts = sorted(ref_rows)
    if sorted(core) != starts:
        print(f"start sets differ: ref {starts} core {sorted(core)}", file=sys.stderr)
        return 2

    def side(prefix, reported):
        vals = {k: obj.get(f"{prefix}_{k}") for k in starts}
        best = min(v for v in vals.values() if v is not None)
        per = []
        for k in starts:
            v = vals[k]
            near = v is not None and (v - best) / best <= TOL
            per.append({"start": k, "objective": v, "reports_converged": reported(k), "within_1e-6": near,
                        "counts": bool(reported(k) and near)})
        return best, per

    best_ref, ref_per = side("sbmlsim", lambda k: ref_rows[k]["success"] == "True")
    best_core, core_per = side("core", lambda k: bool(core[k]["converged"]))
    rate_ref = sum(p["counts"] for p in ref_per) / len(starts)
    rate_core = sum(p["counts"] for p in core_per) / len(starts)
    best_ok = best_core <= best_ref * (1 + TOL)
    rate_ok = rate_core >= rate_ref
    res = {
        "gate": "G3 fits (best objective, convergence rate)", "dataset": a.dataset,
        "status": "pass" if best_ok and rate_ok else "fail",
        "command": " ".join([sys.executable, *sys.argv]),
        "scored_by": "PhosKinTime Problem.terms at rtol = atol = %g (%s)" % (
            g2["solver_tolerance"], g2["reference"]["phoskintime"]),
        "best": {"core": best_core, "ref": best_ref, "rel": best_core / best_ref - 1, "pass": best_ok},
        "rate": {"core": rate_core, "ref": rate_ref, "pass": rate_ok},
        "core_status_counts": {s: sum(1 for r in core.values() if r["status"] == s)
                               for s in sorted({r["status"] for r in core.values()})},
        "ref_status_counts": {s: sum(1 for r in ref_rows.values() if r["convergence_status"] == s)
                              for s in sorted({r["convergence_status"] for r in ref_rows.values()})},
        "not_run": ["fitted parameters (identifiability)", "profiles", "Laplace", "MCMC"],
        "starts": {"ref": ref_per, "core": core_per},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("status", "best", "rate", "core_status_counts", "ref_status_counts")}))
    return 0 if res["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
