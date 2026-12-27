"""G4 scoring and verdict for the rounds of ``gates/g4_speed.sh`` (ACCEPTANCE.md G4, protocol of 2026-12-26).

Every start of every round, both sides, scored by PhosKinTime's objective (``Problem.terms(raw θ)["objective"]``)
at ``config.ODE_REL_TOL = ODE_ABS_TOL = 1e-10`` on the run's problem rebuilt with ``load_problem(check=True)`` (G3's
scoring, as ``gates/g2_objective.py``). A side's best in a round is its lowest score.

Pass: at least 5 rounds; in every round ``best_core <= best_baseline * (1 + 1e-6)``; the ratio of the median times
(baseline process / core import + fit) ``>= 2``; the core's median peak RSS (the larger of its two processes) no higher
than the baseline's. Times and RSS from ``/usr/bin/time -f "%e %M"`` (seconds, KiB).

The result file holds objective values, times and counts only (no parameter names, values or measurements).

Run with the reference Python::

    PYTHONPATH=python .ref-env-074/bin/python gates/g4_score.py --work runs/g4/<name> --run-copy runs/g4/<name>/ref_run \\
        --rounds 5 --out runs/g4/<name>/g4.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

TOL = 1e-6
RATIO = 2.0
MIN_ROUNDS = 5
SOLVER_TOL = 1e-10


def timed(path: Path) -> tuple[float, int]:
    """(wall seconds, peak RSS KiB) from the last line of a ``/usr/bin/time -f "%e %M"`` file."""
    last = path.read_text().strip().splitlines()[-1].split()
    return float(last[0]), int(last[1])


def loads(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        k, *v = line.split()
        out[k] = [float(x) for x in v]
    return out


def scrub(text: str) -> str:
    text = re.sub(r"/home/[^/\s\"]+/Documents/phoskintime-baselines", "<baselines>", text)
    return re.sub(r"/home/[^\s\"]*", "<local>", text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--run-copy", required=True)
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--cpu", default="?")
    ap.add_argument("--name", default="?")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    work, copy = Path(a.work).resolve(), Path(a.run_copy).resolve()
    conf = copy / "study" / "config.toml"
    if conf.exists():
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)

    import phoskintime
    from phoskintime.networkmodel.fit.fit_sbmlsim import _raw_vector
    from phoskintime.networkmodel.fit.problem import load_problem
    from phoskintime.networkmodel.run import config as cfg

    prob = load_problem(copy, check=True)  # P2: reproduces fit.json at the run's tolerances, else raises
    cfg.ODE_REL_TOL = SOLVER_TOL
    cfg.ODE_ABS_TOL = SOLVER_TOL
    prob._objectives.clear()

    def score(x: dict) -> float | str:
        try:
            return float(prob.terms(_raw_vector(prob, x))["objective"])
        except Exception as exc:  # noqa: BLE001 - recorded
            return f"{type(exc).__name__}: {exc}"[:300]

    rounds = []
    for r in range(1, a.rounds + 1):
        d = work / f"round_{r}"
        row: dict = {"round": r, "load": loads(d / "load")}
        try:
            base = json.loads((d / "base.json").read_text())
            core = json.loads((d / "core.json").read_text())
            row["baseline_seconds"], row["baseline_rss_kib"] = timed(d / "base.time")
            imp_s, imp_kib = timed(d / "import.time")
            fit_s, fit_kib = timed(d / "fit.time")
        except (OSError, ValueError, IndexError, KeyError) as exc:
            row["outcome"] = "not_run"
            row["error"] = scrub(f"{type(exc).__name__}: {exc}")[:300]
            rounds.append(row)
            continue
        row["core_seconds"] = imp_s + fit_s
        row["core_import_seconds"], row["core_fit_seconds"] = imp_s, fit_s
        row["core_rss_kib"] = max(imp_kib, fit_kib)
        row["core_import_rss_kib"], row["core_fit_rss_kib"] = imp_kib, fit_kib
        row["ratio"] = row["baseline_seconds"] / row["core_seconds"]
        pids = base["pids"]
        b_scores = [score(dict(zip(pids, f["x"]))) for f in base["fits"]]
        c_scores = [score(dict(zip(core["ids"], s["x"]))) for s in core["starts"]]
        bad = [s for s in b_scores + c_scores if isinstance(s, str)]
        b_num = [s for s in b_scores if not isinstance(s, str)]
        c_num = [s for s in c_scores if not isinstance(s, str)]
        row["baseline"] = {"starts": len(base["fits"]), "scored": len(b_num),
                           "best": min(b_num) if b_num else None,
                           "fit_seconds": [f["wall_seconds"] for f in base["fits"]],
                           "nfev": [f["nfev"] for f in base["fits"]], "njev": [f["njev"] for f in base["fits"]],
                           "status": [f["status"] for f in base["fits"]],
                           "setup_seconds": base.get("setup_seconds"), "settings": base.get("settings")}
        row["core"] = {"starts": len(core["starts"]), "scored": len(c_num), "best": min(c_num) if c_num else None,
                       "fit_seconds": [s["seconds"] for s in core["starts"]],
                       "residual_evals": [s["residual_evals"] for s in core["starts"]],
                       "jacobian_evals": [s["jacobian_evals"] for s in core["starts"]],
                       "converged": [bool(s["converged"]) for s in core["starts"]],
                       "settings": {k: core.get(k) for k in ("method", "optimizer", "ptrf_structure", "rtol", "atol",
                                                             "ftol", "xtol", "gtol", "max_nfev", "threads", "jit")}}
        if bad:
            row["scoring_errors"] = [scrub(s) for s in bad[:5]]
        if b_num and c_num:
            bb, cb = row["baseline"]["best"], row["core"]["best"]
            row["best_rel"] = (cb - bb) / max(abs(bb), 1e-300)
            row["same_objective"] = cb <= bb * (1 + TOL)
            row["outcome"] = "measured"
        else:
            row["outcome"] = "scoring_failed"
        rounds.append(row)
        print(f"round {r}: baseline {row['baseline_seconds']:.2f} s {row['baseline_rss_kib'] / 1024:.0f} MiB, core "
              f"{row['core_seconds']:.2f} s {row['core_rss_kib'] / 1024:.0f} MiB, ratio {row['ratio']:.2f}, best "
              f"core {row['core']['best']!r} baseline {row['baseline']['best']!r}", flush=True)

    ok = [r for r in rounds if r["outcome"] == "measured"]
    summary: dict = {"rounds": len(rounds), "measured": len(ok)}
    if ok:
        bs = [r["baseline_seconds"] for r in ok]
        cs = [r["core_seconds"] for r in ok]
        br = [r["baseline_rss_kib"] for r in ok]
        cr = [r["core_rss_kib"] for r in ok]
        summary.update({
            "baseline_seconds": {"median": statistics.median(bs), "min": min(bs), "max": max(bs)},
            "core_seconds": {"median": statistics.median(cs), "min": min(cs), "max": max(cs)},
            "ratio_of_medians": statistics.median(bs) / statistics.median(cs),
            "ratio_per_round": {"min": min(r["ratio"] for r in ok), "max": max(r["ratio"] for r in ok)},
            "baseline_rss_kib": {"median": statistics.median(br), "min": min(br), "max": max(br)},
            "core_rss_kib": {"median": statistics.median(cr), "min": min(cr), "max": max(cr)},
            "best_rel_worst": max(r["best_rel"] for r in ok),
        })
    checks = {
        "rounds": len(ok) >= MIN_ROUNDS and len(ok) == len(rounds),
        "same_objective": bool(ok) and all(r["same_objective"] for r in ok),
        "ratio": bool(ok) and summary["ratio_of_medians"] >= RATIO,
        "rss": bool(ok) and summary["core_rss_kib"]["median"] <= summary["baseline_rss_kib"]["median"],
    }
    status = "pass" if all(checks.values()) else ("not run" if not ok else "fail")
    res = {
        "gate": "G4 speed and memory", "status": status, "checks": checks, "dataset": a.name,
        "criteria": {"objective": f"best_core <= best_baseline * (1 + {TOL}) in every round", "ratio": RATIO,
                     "rss": "median core peak RSS (larger of its two processes) <= median baseline peak RSS",
                     "min_rounds": MIN_ROUNDS, "scoring": f"PhosKinTime Problem.terms at rtol = atol = {SOLVER_TOL}"},
        "command": scrub(" ".join([sys.executable, *sys.argv])), "cpu_pinned": a.cpu,
        "reference": {"phoskintime": getattr(phoskintime, "__version__", "?"), "p2_check": "passed"},
        "commit": (work / "commit").read_text().split(), "summary": summary, "rounds": rounds,
        "core_import": (work / "import").read_text().strip() if (work / "import").is_file()
        else "Python exporter (phoskintime_core.petab_import)",
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("status", "checks", "summary")}, indent=1))
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
