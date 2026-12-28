"""The cost of `rest_settle` on a large invented model (ACCEPTANCE.md 2026-12-28, rest_settle, part b).

Writes the models and `pktcore-run` jobs into OUT (under runs/, never committed), and with --bin times them: median of
--reps runs, alternating the methods, each pinned to --cpu; the whole process, one output at t = 0, so that loading,
compiling and the rest state are what is timed (`baseline`: the same model without the steady start).

The model: a chain of proteins, each with an mRNA, the protein and its phosphosites (10 states per protein, 8 sites);
protein i's transcription reads a site of protein i - 1. Initial assignments at a steady start: Ptotal0 := P + sites
for every protein and, with `sites`, x0 := X for every site (1060 states, 106 or 954 targets at the default 106 proteins). `weak`: the rates
read them by 1e-3 (the fixed point settles at once); `strong`: a site's loss goes as (X / x0)^4 and the protein's as
(total / Ptotal0)^4 (the fixed point contracts slowly).

`newton` is the one method left; the comparison with `fixed_point` (`--methods fixed_point newton`) needs a
`pktcore-run` from before the removal (commit c2ce98c has both).

    python3 -I bench/rest_settle_large.py OUT [--bin pktcore-run --cpu 35 --reps 5 --lanes 1]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

SITES = 8


def mul(*a):
    return ["*", *a]


def model(proteins: int, sites: bool, strong: bool, steady: bool = True) -> dict:
    states, consts, ia, rx = [], [], [], []

    def const(name, value):
        consts.append({"id": name, "value": value})
        return name

    def state(name, initial):
        states.append({"id": name, "initial": initial})
        return name

    def reaction(rate, *stoichiometry):
        rx.append({"id": f"v{len(rx)}", "rate": rate, "stoichiometry": [list(s) for s in stoichiometry]})

    def felt(ratio):
        """1 at the self-consistent rest; how strongly a rate reads its initial assignment"""
        return ["pow", ratio, 4.0] if strong else ["+", 1.0, mul(1e-3, ["-", ratio, 1.0])]

    for i in range(proteins):
        m, p = state(f"R{i}", 1.0), state(f"P{i}", 1.0)
        xs = [state(f"X{i}_{s}", 0.1) for s in range(SITES)]
        vary = 1.0 + 0.5 * ((i * 7) % 11) / 10.0
        a = const(f"a{i}", 0.5 * vary)
        drive = ["+", 1.0, ["/", f"X{i - 1}_0", ["+", 1.0, f"X{i - 1}_0"]]] if i else 1.0
        reaction(mul(a, drive), (m, 1))
        reaction(mul(const(f"b{i}", 0.3), m), (m, -1))
        reaction(mul(const(f"c{i}", 0.4 * vary), m), (p, 1))
        total = const(f"Ptotal0_{i}", 0.0)
        ia.append({"target": total, "math": ["+", p, *xs]})
        reaction(mul(const(f"d{i}", 0.2), p, felt(["/", ["+", p, *xs], total])), (p, -1))
        for s, x in enumerate(xs):
            k = const(f"k{i}_{s}", 0.1 * (1 + s % 3) * vary)
            r = const(f"r{i}_{s}", 0.5 + 0.1 * (s % 4))
            loss = mul(const(f"q{i}_{s}", 0.3), x)
            if sites:
                x0 = const(f"x0_{i}_{s}", 0.0)
                ia.append({"target": x0, "math": x})
                loss = mul(loss, felt(["/", x, x0]))
            reaction(mul(k, p), (p, -1), (x, 1))
            reaction(mul(r, x), (x, -1), (p, 1))
            reaction(loss, (x, -1))
    out = {"format": "phoskintime-core-model/1", "id": "rest_settle_large", "source": {"sbml_sha256": "0"},
           "constants": consts, "discrete": [], "states": states, "assignments": [], "initial_assignments": ia,
           "reactions": rx, "rate_rules": [], "events": [], "observables": [], "breakpoints": []}
    if steady:
        out["steady_state"] = {"t_hold": 0.0, "tol": 1e-8}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--proteins", type=int, default=106)
    ap.add_argument("--bin", type=Path)
    ap.add_argument("--cpu", default="0")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--methods", nargs="+", default=["newton"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    selections = ["P0", f"P{args.proteins - 1}", f"X{args.proteins - 1}_0"]
    for sites, strong in itertools.product((False, True), (False, True)):
        name = f"{'sites' if sites else 'totals'}_{'strong' if strong else 'weak'}"
        jobs = {}
        for method in ["baseline", *args.methods]:
            steady = method != "baseline"
            mp = args.out / f"{name}{'' if steady else '_baseline'}.json"
            m = model(args.proteins, sites, strong, steady)
            mp.write_text(json.dumps(m))
            job = {"model": str(mp.resolve()), "lanes": args.lanes,
                   "cases": [{"name": f"c{q}", "constants": {"a0": 0.5 + 0.01 * q}, "times": [0.0],
                              "selections": selections} for q in range(args.lanes)]}
            if steady:
                job["rest_settle"] = method
            jobs[method] = args.out / f"job_{name}_{method}.json"
            jobs[method].write_text(json.dumps(job))
        if not args.bin:
            continue
        times = {k: [] for k in jobs}
        results = {}
        for _ in range(args.reps):
            for method, job in jobs.items():
                t0 = time.perf_counter()
                r = subprocess.run(["taskset", "-c", args.cpu, str(args.bin), str(job)], capture_output=True,
                                   text=True, check=True)
                times[method].append(time.perf_counter() - t0)
                results[method] = json.loads(r.stdout)["results"]
        print(f"{name}: {len(m['states'])} states, {len(m['initial_assignments'])} targets, lanes {args.lanes}, "
              f"load {os.getloadavg()[0]:.1f}", flush=True)
        for method, job in jobs.items():
            res = results[method]
            solves = ""
            if method != "baseline":
                env = {**os.environ, "PKTCORE_DEBUG_STEADY": "1"}
                err = subprocess.run(["taskset", "-c", args.cpu, str(args.bin), str(job)], capture_output=True,
                                     text=True, env=env, check=True).stderr.splitlines()
                rounds = sum(line.startswith("rest round") and "lane 0: max change" in line for line in err)
                newton = sum(line.startswith("rest newton") and " lane 0:" in line for line in err)
                solves = f" rest solves {rounds} newton evaluations {newton}"
            t = times[method]
            print(f"  {method:12} median {statistics.median(t):.4f} s  min {min(t):.4f}  max {max(t):.4f}  "
                  f"ok {all(x['ok'] for x in res)}{solves}"
                  + ("" if all(x["ok"] for x in res) else f"  {res[0]['error'][:200]}"), flush=True)


if __name__ == "__main__":
    main()
