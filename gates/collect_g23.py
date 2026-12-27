"""Collect a G2/G3 run folder (runs/g23/<dataset>/: g2_objective.json, jac_start.json, jac_best.json, g3.json, log)
into the committed result files gates/results/{g2_objective,g2_jacobian,g3_fit}_<tag>.json.

The committed files carry no parameter names (Jacobian columns are numbered in x order), no measurements and no
local paths (the baselines folder becomes <baselines>, the repository root is dropped). A file of the same name
already in gates/results is superseded: its status and worst value are kept under "earlier" with the commit that
last changed it, so a rerun never erases what was measured before.

Usage: python3 gates/collect_g23.py runs/g23/tgfb_net_small_k1 --tag k1 [--note TEXT]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "gates" / "results"
JAC_TOL = ("||J_core,j - J_fd,j|| <= 1e-5 max(||J_fd,j||, 1e-12); J_fd per ACCEPTANCE.md G2 (FD solves rtol 1e-13 "
           "atol 1e-16; FD noise floor <= 1e-6 allowed, owner 2026-12-23)")


def scrub(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"]+/Documents/phoskintime-baselines", "<baselines>", text)
    text = text.replace(str(ROOT) + "/", "")
    text = re.sub(r"/home/[^\s\"]*", "<local>", text)
    return text


def scrubbed(obj):
    return json.loads(scrub(json.dumps(obj)))


def earlier(path: Path) -> dict | None:
    if not path.exists():
        return None
    old = json.loads(path.read_text())
    rev = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(path.relative_to(ROOT))], cwd=ROOT,
                         capture_output=True, text=True).stdout.strip()
    keep = {"commit": rev or None, "status": old.get("status")}
    if "worst_rel" in old:
        keep["worst_rel"] = old["worst_rel"]
    if "points" in old:
        keep["points"] = {k: {"status": v.get("status"), "worst_rel": v.get("worst_rel")} for k, v in old["points"].items()}
    if "best" in old:
        keep["best"], keep["rate"] = old["best"], old.get("rate")
    if "earlier" in old:
        keep["earlier"] = old["earlier"]
    return keep


def jac_point(raw: dict, command: str) -> dict:
    cols = raw["columns"]
    detail, floors, unconv = [], {}, []
    for k, c in enumerate(cols):
        d = {key: c[key] for key in ("error", "fd_converged", "fd_norm", "h", "halvings", "pass", "rel") if key in c}
        d["column"] = k
        detail.append(d)
        if c.get("fd_noise_floor"):
            floors[str(k)] = c["fd_noise_floor"]
        if not c.get("fd_converged", True):
            unconv.append(k)
    return {
        "status": "pass" if raw["pass"] else "fail",
        "command": command,
        "rule": "ACCEPTANCE.md G2 + owner decision 2026-12-23 (FD noise floor <= 1e-6 allowed)",
        "worst_rel": raw["worst_rel"],
        "columns_pass": sum(1 for c in cols if c["pass"]),
        "columns": len(cols),
        "fd_noise_floor_columns": floors,
        "fd_unconverged": unconv,
        "jacobian_seconds": raw.get("jacobian_seconds"),
        "method": raw.get("method"),
        "rtol": raw.get("rtol"),
        "atol": raw.get("atol"),
        "detail": detail,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--note", default=None)
    a = ap.parse_args()
    w = a.run
    dataset = w.name
    log = (w / "log").read_text()
    best = re.findall(r"reference best start (\d+)", log)[-1]
    # gates/g23_dataset.sh: HEAD at the run, the tree state, the sha256 of the fit binary
    lines = (w / "commit").read_text().splitlines() + ["unknown", "unknown"]
    commit_fit, tree_fit, bin_sha = lines[0].strip(), lines[1].strip(), lines[2].strip()
    commit_jac = (w / "commit_rejac").read_text().split()[0] if (w / "commit_rejac").exists() else commit_fit
    problem = f"runs/problems/{dataset}.problem.json"
    binary = f"runs/pktcore-{commit_jac}"
    common = f"--rtol 1e-10 --atol 1e-10 --fd-rtol 1e-13 --fd-atol 1e-16"
    out = {}

    g2 = json.loads((w / "g2_objective.json").read_text())
    g2["core"] = dict(g2.get("core", {}), commit=commit_jac)
    g2["core_fit_commit"] = commit_fit
    out[f"g2_objective_{a.tag}.json"] = g2

    jac = {
        "gate": "G2 Jacobian",
        "dataset": dataset,
        "tolerance": JAC_TOL,
        "points": {
            "theta_start": jac_point(json.loads((w / "jac_start.json").read_text()),
                                     f"{binary} jaccheck {problem} {common}"),
            f"sbmlsim_{best} (reference best)": jac_point(
                json.loads((w / "jac_best.json").read_text()),
                f"{binary} jaccheck {problem} --sbmlsim-run <baselines>/{dataset}-v0.7.4/optimization/sbmlsim_runs/"
                f"PetabExperiment_run_{best}.json {common}"),
        },
        "commit": commit_jac,
    }
    jac["status"] = "pass" if all(p["status"] == "pass" for p in jac["points"].values()) else "fail"
    out[f"g2_jacobian_{a.tag}.json"] = jac

    g3 = json.loads((w / "g3.json").read_text())
    fit = json.loads((w / "fit.json").read_text())
    g3["core_fit"] = {
        "command": f"PKTCORE_FIT=<binary of {commit_fit}> gates/g23_dataset.sh <baselines>/{dataset}-v0.7.4 {dataset} "
                   f"{fit.get('threads')}",
        "commit": commit_fit,
        "tree": tree_fit,
        "binary_sha256": bin_sha,
        "sim": f"{fit.get('method')} rtol = {fit.get('rtol')} atol = {fit.get('atol')}",
        "optimizer": fit.get("optimizer"),
        "ftol=xtol=gtol": fit.get("ftol"),
        "max_nfev": fit.get("max_nfev"),
        "threads": fit.get("threads"),
        "wall_seconds": fit.get("wall_seconds"),
        "not_a_timing_claim": "wall time on a shared machine; G4 is the speed gate",
    }
    out[f"g3_fit_{a.tag}.json"] = g3

    for name, obj in out.items():
        obj = scrubbed(obj)
        if a.note:
            obj["note"] = a.note
        prev = earlier(RES / name)
        if prev is not None:
            obj["earlier"] = prev
            # results kept whole by an owner decision (GATES.md notes) move to the new file as they are
            old = json.loads((RES / name).read_text())
            if "before_owner_decision" in old and "before_owner_decision" not in obj:
                obj["before_owner_decision"] = old["before_owner_decision"]
        text = json.dumps(obj, indent=1, sort_keys=False) + "\n"
        bad = re.findall(r"/home/|ln_[A-Za-z0-9]|\"id\":", text)
        if bad:
            print(f"{name}: refusing to write, found {sorted(set(bad))}", file=sys.stderr)
            return 1
        (RES / name).write_text(text)
        print(f"{name}: {obj.get('status')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
