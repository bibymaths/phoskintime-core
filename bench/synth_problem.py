#!/usr/bin/env python3
"""Invented PhosKinTime-like estimation problems at a chosen size (scale benchmarks; no data).

Writes a ``phoskintime-core-problem/1`` document (its ``model`` a ``phoskintime-core-model/1``, validated against
``schema/``) and, with ``--runs-dir``, start files in the layout ``pktcore-fit fit --sbmlsim-runs`` reads
(``<id>_run_<k>.json``: ``parameters[].pid``, ``fits[0].x0`` / ``x``). Everything is drawn from ``--seed``; nothing
comes from ``data/`` or a real run.

Mechanism (invented, PhosKinTime-shaped):

- kinase ``k``: activity state ``K_k``; basal synthesis ``ks_k``, degradation ``kd_k K_k``; for the activated kinases
  (``--feedback-kinases``) an activation ``ka_k X^2 / (Km_k^2 + X^2)`` by one phosphosite ``X`` of a substrate of
  this kinase or of the kinase before it in a ring, which closes feedback loops (strongly connected blocks larger
  than one protein);
- protein ``p``: mRNA ``R_p`` (synthesis ``A_p``, or ``A_p (1 + Y^2 / (Kt_p^2 + Y^2))`` with a transcriptional
  feedback from a site ``Y`` for a fraction ``--tf-feedback`` of the proteins; degradation ``B_p R_p``), protein
  ``P_p`` (translation ``C_p R_p``, degradation ``D_p P_p``) and one state ``P_p_s<j>`` per site (``--sites-mean``,
  1 to ``--sites-max``): phosphorylation ``P_p -> P_p_s<j>`` by each kinase of the site (1 or 2), mass action
  ``w K P_p`` or Hill ``w K^2 / (Kh^2 + K^2) P_p`` (``--hill-fraction``), dephosphorylation ``E P_p_s<j>`` and
  degradation ``D_p P_p_s<j>``.

Parameters: every rate constant on the ln scale with bounds ``[true / 1e3, true * 1e3]`` and a weak
``parameterScaleNormal`` prior (sd 2) around a perturbed ln(true); ``--estimate`` of them (a seeded random subset)
are estimated, the rest are fixed at their true values. Observables: each site (lin, noise 0.05), each protein's
total (P + sites, noise 0.05) and the mRNA of half the proteins (noise 0.05). Measurements: the observables at
``--times`` simulated from the true parameters (scipy BDF, rtol 1e-10) plus N(0, ``--noise``) noise.

Example::

    python3 bench/synth_problem.py --proteins 6 --kinases 3 --estimate 60 --seed 1 \
        --out runs/scale/s30.json --runs-dir runs/scale/s30_runs --starts 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = ROOT / "schema" / "phoskintime-core-model-1.schema.json"


def mul(*a):
    return ["*", *a]


def hill2(x, km):
    """x^2 / (km^2 + x^2)"""
    return ["/", ["pow", x, 2], ["+", ["pow", km, 2], ["pow", x, 2]]]


def build(args):
    rng = np.random.default_rng(args.seed)
    lognorm = lambda: float(np.exp(rng.normal(0.0, args.rate_sd)))  # noqa: E731
    consts = {}  # id -> true value (linear)
    states = []  # (id, initial)
    reactions = []

    def const(name, value):
        consts[name] = value
        return name

    nk, npr = args.kinases, args.proteins
    kin = [f"K_{k}" for k in range(nk)]
    for k in range(nk):
        states.append((kin[k], 1.0))
    # proteins and their sites
    sites = []  # (protein index, site state id)
    prot_sites = []
    for p in range(npr):
        ns = int(min(args.sites_max, max(1, rng.poisson(args.sites_mean - 1) + 1)))
        states.append((f"R_{p}", 1.0))
        states.append((f"P_{p}", 1.0))
        ids = []
        for j in range(ns):
            sid = f"P_{p}_s{j}"
            states.append((sid, 0.1))
            ids.append(sid)
            sites.append((p, sid))
        prot_sites.append(ids)
    # kinases of each site; substrates of each kinase
    site_kin = []
    subs = [[] for _ in range(nk)]
    for i, (p, sid) in enumerate(sites):
        ks = [int(k) for k in rng.choice(nk, size=min(nk, 1 + int(rng.random() < args.second_kinase)), replace=False)]
        site_kin.append(ks)
        for k in ks:
            subs[k].append(i)
    # kinase reactions; the activated ones read a site phosphorylated by themselves or the previous kinase of the ring
    fb = sorted(int(k) for k in rng.choice(nk, size=min(nk, args.feedback_kinases), replace=False))
    for k in range(nk):
        reactions.append((f"ks_{k}", const(f"ks_{k}", lognorm()), [(kin[k], 1)]))
        reactions.append((f"kd_{k}", mul(const(f"kd_{k}", lognorm()), kin[k]), [(kin[k], -1)]))
    for j, k in enumerate(fb):
        src = fb[j - 1] if len(fb) > 1 and rng.random() < args.ring else k
        pool = subs[src] or subs[k] or list(range(len(sites)))
        x = sites[int(rng.choice(pool))][1]
        rate = mul(const(f"ka_{k}", lognorm()), hill2(x, const(f"Km_{k}", 0.1 * lognorm())))
        reactions.append((f"ka_{k}", rate, [(kin[k], 1)]))
    # protein reactions
    tf = set(int(p) for p in rng.choice(npr, size=int(round(args.tf_feedback * npr)), replace=False))
    for p in range(npr):
        r, pp = f"R_{p}", f"P_{p}"
        a = const(f"A_{p}", lognorm())
        if p in tf:
            y = sites[int(rng.integers(len(sites)))][1]
            reactions.append((f"syn_{p}", mul(a, ["+", 1, hill2(y, const(f"Kt_{p}", 0.1 * lognorm()))]), [(r, 1)]))
        else:
            reactions.append((f"syn_{p}", a, [(r, 1)]))
        reactions.append((f"mdeg_{p}", mul(const(f"B_{p}", lognorm()), r), [(r, -1)]))
        reactions.append((f"tl_{p}", mul(const(f"C_{p}", lognorm()), r), [(pp, 1)]))
        d = const(f"D_{p}", lognorm())
        reactions.append((f"pdeg_{p}", mul(d, pp), [(pp, -1)]))
        for sid in prot_sites[p]:
            i = next(i for i, s in enumerate(sites) if s[1] == sid)
            for k in site_kin[i]:
                w = const(f"w_{k}_{sid}", lognorm())
                if rng.random() < args.hill_fraction:
                    rate = mul(w, hill2(kin[k], const(f"Kh_{k}_{sid}", lognorm())), pp)
                else:
                    rate = mul(w, kin[k], pp)
                reactions.append((f"ph_{k}_{sid}", rate, [(pp, -1), (sid, 1)]))
            reactions.append((f"dp_{sid}", mul(const(f"E_{sid}", lognorm()), sid), [(sid, -1), (pp, 1)]))
            reactions.append((f"sdeg_{sid}", mul(d, sid), [(sid, -1)]))
    # observables
    obs = []
    for p in range(npr):
        for sid in prot_sites[p]:
            obs.append((f"y_{sid}", sid))
        obs.append((f"y_tot_{p}", ["+", f"P_{p}", *prot_sites[p]]))
        if p % 2 == 0:
            obs.append((f"y_R_{p}", f"R_{p}"))
    return consts, states, reactions, obs, fb, tf


# --- evaluation of the expression trees (straight-line Python for scipy) ---

def py(e):
    if isinstance(e, (int, float)):
        return repr(float(e))
    if isinstance(e, str):
        return e
    op, *a = e
    if op == "*":
        return "(" + "*".join(py(x) for x in a) + ")"
    if op == "+":
        return "(" + "+".join(py(x) for x in a) + ")"
    if op == "/":
        return f"({py(a[0])}/{py(a[1])})"
    if op == "pow":
        return f"({py(a[0])}**{py(a[1])})"
    raise ValueError(op)


def symbols(e, out):
    if isinstance(e, str):
        out.add(e)
    elif isinstance(e, list):
        for x in e[1:]:
            symbols(x, out)
    return out


def simulate(consts, states, reactions, obs, times, theta):
    sidx = {s: i for i, (s, _) in enumerate(states)}
    lines = ["def rhs(t, y):", "    dy = [0.0] * %d" % len(states)]
    for s, i in sidx.items():
        lines.append(f"    {s} = y[{i}]")
    for c, v in theta.items():
        lines.append(f"    {c} = {v!r}")
    for j, (_, rate, st) in enumerate(reactions):
        lines.append(f"    v{j} = {py(rate)}")
        for s, coef in st:
            lines.append(f"    dy[{sidx[s]}] += {float(coef)!r} * v{j}")
    lines.append("    return dy")
    lines.append("def outs(y):")
    for s, i in sidx.items():
        lines.append(f"    {s} = y[{i}]")
    lines.append("    return [" + ", ".join(py(m) for _, m in obs) + "]")
    ns = {}
    exec("\n".join(lines), ns)  # noqa: S102 (code generated above from the invented trees)
    rows, cols = [], []
    for _, rate, st in reactions:
        dep = [sidx[s] for s in symbols(rate, set()) if s in sidx]
        for s, _ in st:
            for j in dep:
                rows.append(sidx[s])
                cols.append(j)
    n = len(states)
    rows += list(range(n))
    cols += list(range(n))
    sp = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    sp.data[:] = 1.0
    y0 = [v for _, v in states]
    sol = solve_ivp(ns["rhs"], (0.0, max(times)), y0, method="BDF", t_eval=times, rtol=1e-10, atol=1e-12,
                    jac_sparsity=sp)
    if not sol.success:
        raise RuntimeError(sol.message)
    nblk, lab = connected_components(sp, directed=True, connection="strong")
    sizes = np.bincount(lab)
    return np.array([ns["outs"](sol.y[:, i]) for i in range(len(times))]), sizes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--proteins", type=int, required=True)
    ap.add_argument("--kinases", type=int, required=True)
    ap.add_argument("--sites-mean", type=float, default=2.0)
    ap.add_argument("--sites-max", type=int, default=4)
    ap.add_argument("--second-kinase", type=float, default=0.3, help="fraction of sites with two kinases")
    ap.add_argument("--hill-fraction", type=float, default=0.3)
    ap.add_argument("--feedback-kinases", type=int, default=None, help="activated kinases (default kinases/3)")
    ap.add_argument("--ring", type=float, default=0.5, help="chance an activation reads the previous ring kinase")
    ap.add_argument("--tf-feedback", type=float, default=0.1)
    ap.add_argument("--rate-sd", type=float, default=0.5, help="sd of ln(true rate) around 0")
    ap.add_argument("--estimate", type=int, default=None, help="estimated parameters (default: all)")
    ap.add_argument("--times", default="0.5,1,2,4,8,16")
    ap.add_argument("--noise", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--start-sd", type=float, default=0.3, help="sd of the starts' ln-offsets from ln(true)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs-dir", default=None)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)
    if args.feedback_kinases is None:
        args.feedback_kinases = max(1, args.kinases // 3)

    t0 = time.time()
    consts, states, reactions, obs, fb, tf = build(args)
    times = [float(t) for t in args.times.split(",")]
    rng = np.random.default_rng(args.seed + 1)
    ids = list(consts)
    n_est = len(ids) if args.estimate is None else args.estimate
    if n_est > len(ids):
        sys.exit(f"--estimate {n_est}: the mechanism has only {len(ids)} parameters (add proteins or kinases)")
    est = set(rng.choice(len(ids), size=n_est, replace=False).tolist())
    y, sizes = simulate(consts, states, reactions, obs, times, consts)
    noisy = y + rng.normal(0.0, args.noise, size=y.shape)

    model = {
        "format": "phoskintime-core-model/1",
        "id": f"synth_p{args.proteins}_k{args.kinases}_s{args.seed}",
        "source": {"sbml_sha256": "0" * 64, "exporter": "bench/synth_problem.py (invented; no SBML)",
                   "mechanism": {"generator": "bench/synth_problem.py", "argv": vars(args)}},
        "constants": [{"id": c, "value": v} for c, v in consts.items()],
        "discrete": [],
        "states": [{"id": s, "initial": v} for s, v in states],
        "assignments": [],
        "initial_assignments": [],
        "reactions": [{"id": "v_" + r, "rate": rate, "stoichiometry": [[s, float(c)] for s, c in st]}
                      for r, rate, st in reactions],
        "rate_rules": [],
        "events": [],
        "observables": [{"id": o, "math": m, "transformation": "lin", "noise": 0.05, "distribution": "normal"}
                        for o, m in obs],
        "breakpoints": [],
    }
    model["source"]["sbml_sha256"] = hashlib.sha256(json.dumps(model, sort_keys=True).encode()).hexdigest()
    if not args.no_validate:
        import jsonschema

        jsonschema.validate(model, json.loads(SCHEMA.read_text()))
    params = []
    for i, c in enumerate(ids):
        v = consts[c]
        mu = math.log(v) + float(rng.normal(0.0, 0.5))
        params.append({"id": c, "scale": "log", "lower": v / 1e3, "upper": v * 1e3,
                       "nominal": float(v * math.exp(rng.normal(0.0, args.start_sd))) if i in est else v,
                       "estimate": i in est,
                       "prior": {"type": "parameterScaleNormal", "parameters": [mu, 2.0]} if i in est else None})
    meas = [{"observable": o, "time": t, "value": float(noisy[ti, oi])}
            for ti, t in enumerate(times) for oi, (o, _) in enumerate(obs)]
    problem = {"format": "phoskintime-core-problem/1",
               "source": {"generator": "bench/synth_problem.py", "invented": True, "seed": args.seed},
               "model": model, "parameters": params, "measurements": meas, "t0": 0.0}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(problem))
    est_ids = [ids[i] for i in sorted(est)]
    if args.runs_dir:
        rd = Path(args.runs_dir)
        rd.mkdir(parents=True, exist_ok=True)
        srng = np.random.default_rng(args.seed + 2)
        for k in range(args.starts):
            x0 = [float(math.log(consts[c]) + srng.normal(0.0, args.start_sd)) for c in est_ids]
            (rd / f"synth_run_{k}.json").write_text(json.dumps(
                {"parameters": [{"pid": c} for c in est_ids], "fits": [{"x0": x0, "x": x0}]}))
    summary = {"out": str(out), "states": len(states), "reactions": len(reactions), "constants": len(ids),
               "estimated": n_est, "observables": len(obs), "measurements": len(meas),
               "residual_rows": len(meas) + n_est, "sccs": int(len(sizes)), "largest_scc": int(sizes.max()),
               "scc_sizes_over_1": int((sizes > 1).sum()), "feedback_kinases": len(fb), "tf_feedback": len(tf),
               "bytes": out.stat().st_size, "seconds": round(time.time() - t0, 2)}
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
