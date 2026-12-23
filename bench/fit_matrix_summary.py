#!/usr/bin/env python3
"""Summary of bench/fit_matrix.sh: one row per (solver, optimizer) cell. Prints a table, writes <out>/summary.json
(no parameter names, no measurements: objective values, statuses, counts, times). --fastest-trf prints the solver
whose TRF cell passes G3 with the least wall time."""
import json, os, re, sys, statistics as st

def cells(o):
    walls = {}
    for line in open(os.path.join(o, "log")) if os.path.exists(os.path.join(o, "log")) else []:
        m = re.match(r"\S+ (\S+) (\S+) fit (\d+) wall ([\d.]+) load (\S+)", line)
        if m:
            walls[(m[1], m[2])] = (int(m[3]), float(m[4]), float(m[5]))
    rows = []
    for d in sorted(os.listdir(o)):
        w = os.path.join(o, d)
        if not os.path.isfile(os.path.join(w, "g3.json")):
            continue
        m, opt = d.rsplit("_", 1)
        g3 = json.load(open(os.path.join(w, "g3.json")))
        g2 = json.load(open(os.path.join(w, "g2_objective.json"))) if os.path.exists(os.path.join(w, "g2_objective.json")) else {}
        fit = json.load(open(os.path.join(w, "fit.json")))
        s = fit["starts"]
        rc, wall, load = walls.get((m, opt), (None, None, None))
        # starts whose end point is within 1e-6 of the reference best by PhosKinTime's objective, whatever their status
        objs = [r["terms"]["objective"]["ref"] for r in g2.get("rows", []) if r["point"].startswith("core_")]
        near = sum(1 for v in objs if v <= g3["best"]["ref"] * (1 + 1e-6)) / len(s)
        rows.append({
            "method": m, "optimizer": opt, "g3": g3.get("status"), "best_core": g3["best"]["core"], "best_ref": g3["best"]["ref"],
            "best_rel": g3["best"]["rel"], "rate_core": g3["rate"]["core"], "near_best": near, "rate_ref": g3["rate"]["ref"],
            "status_counts": g3.get("core_status_counts"), "g2_objective": g2.get("status"), "g2_worst_rel": g2.get("worst_rel"),
            "wall_s": wall, "load1": load, "threads": fit.get("threads"),
            "start_s_median": st.median(x["seconds"] for x in s), "start_s_sum": sum(x["seconds"] for x in s),
            "iterations_median": st.median(x["iterations"] for x in s),
            "nfev_median": st.median(x["residual_evals"] for x in s), "njev_median": st.median(x["jacobian_evals"] for x in s),
        })
    return rows

def main():
    o = sys.argv[1]
    rows = cells(o)
    if "--fastest-trf" in sys.argv:
        ok = [r for r in rows if r["optimizer"] == "trf" and r["g3"] == "pass" and r["start_s_sum"]]
        print(min(ok, key=lambda r: r["start_s_sum"])["method"] if ok else "kencarp4")
        return
    json.dump({"commit": open(os.path.join(o, "commit")).read().strip(), "cells": rows}, open(os.path.join(o, "summary.json"), "w"), indent=1)
    print(f"{'method':15s} {'opt':7s} {'G3':5s} {'best rel':>10s} {'rate':>9s} {'near':>5s} {'statuses':32s} {'sum start s':>11s} {'med s':>7s} {'wall':>7s} {'it':>5s} {'nfev':>6s} {'njev':>6s}")
    for r in sorted(rows, key=lambda r: (r["optimizer"] != "trf", r["optimizer"], r["start_s_sum"])):
        sc = ",".join(f"{k}:{v}" for k, v in (r["status_counts"] or {}).items())
        print(f"{r['method']:15s} {r['optimizer']:7s} {r['g3']:5s} {r['best_rel']:10.2e} {r['rate_core']:.2f}/{r['rate_ref']:.2f} {r['near_best']:5.2f} {sc:32s} "
              f"{r['start_s_sum']:11.1f} {r['start_s_median']:7.1f} {r['wall_s'] or float('nan'):7.1f} {r['iterations_median']:5.0f} "
              f"{r['nfev_median']:6.0f} {r['njev_median']:6.0f}")

main()
