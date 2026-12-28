"""Gate B3 (ACCEPTANCE.md section R, B3 batched simulation; proposal docs/B3_ACCEPTANCE_PROPOSAL.md): ``Model.scan``.

Parts, on every G1 default-start job (``<g1>/<mechanism>/job.json``: 101 sets of one model; a set's constants are
its case's; the draw columns are the constants whose value differs between the sets, the others the base):

- ``e``: per-lane scans bit for bit equal to ``Model.simulate`` of each set alone (values and failure text), lanes
  1, 2, 4, 8 and threads 1, 2, 4, 8, without sample changes (lanes, threads) = (1, 1), (2, 2), (4, 4), (8, 8) and
  with them (1, 8), (2, 4), (4, 2), (8, 1): every width and thread count in both settings;
- ``g5``: G5's batch-composition protocol through the scan: 4 lanes in G1's order, 4 reversed, 2 and 8 in one
  shuffled order (seed 20261225); ``per_lane`` bitwise against the set alone (pass/fail), ``shared`` recorded at
  G1's rule (count over the bound, worst fraction);
- ``n``: against sbmlsim's ``Scan`` (the reference environment's sbmlsim, PhosKinTime's) on the export's SBML, the
  core at PhosKinTime's ``sim.run.TOLERANCES`` (rtol 1e-10, atol 1e-12), the reference at rtol 1e-12, the job's state selections on its times:
  (a) a common timed change (the first plain constant takes 2x its model value at the output time nearest a third
  of the span) and the draws as ``Dimension(values=...)``, the changed constant left out of the draw columns on
  both sides (owner decision 2026-12-28: sbmlsim's values replace a target's timed change too); (b) (a) plus a per-sample change (the same constant takes
  0.5x the sample's value at the output time nearest two thirds of the span) as ``Dimension(simulations=...)`` and
  ``sample_changes``; pass per sample and selection ``max_t |core - ref| <= 1e-6 max_t |ref| + 1e-12``;
- ``cancel``: cancel before batch 0, 1, middle and last raises ``Cancelled`` and returns nothing, threads 1 and 4;
  progress strictly increasing to the total; with callbacks the same bits (one job: the first in name order;
  ``run_scenarios`` on the same sets alike).

The sample changes of ``e`` are (b)'s. Reads the exports in place; writes ids, counts and worst fractions only.

Run (the built module is taken from ``python/``):
``.ref-env-074/bin/python -I gates/b3_scan.py --g1 runs/g1_12_def`` (writes ``gates/results/b3_scan.json``;
``--parts`` selects, ``--jobs`` mechanisms at a time, ``--only`` some mechanisms; a part's earlier result in the
output file is kept when it is not rerun).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from phoskintime_core import Cancelled, Model, _core, merge_changes, run_scenarios  # noqa: E402

TOL_REL, TOL_ABS_G1, TOL_ABS_N = 1e-6, 1e-10, 1e-12
#: PhosKinTime's sim.run.TOLERANCES (read from PhosKinTime, not imported: the gate does not depend on it)
REF_TOLERANCES = {"relative_tolerance": 1e-10, "absolute_tolerance": 1e-12}
E_NO_CHANGES = [(1, 1), (2, 2), (4, 4), (8, 8)]
E_WITH_CHANGES = [(1, 8), (2, 4), (4, 2), (8, 1)]
SEED = 20261225


def bits(a) -> bytes:
    return np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()


class Job:
    """A G1 job: its model, sets as draws, times and selections."""

    def __init__(self, path: Path):
        job = json.loads(path.read_text())
        self.name = path.parent.name
        self.dir = path.parent
        self.model_path = Path(job["model"])
        self.doc = json.loads(self.model_path.read_text())
        self.model = Model.from_json(self.model_path.read_text())
        cases = job["cases"]
        first = cases[0]
        for c in cases:
            if c["times"] != first["times"] or c["selections"] != first["selections"] or c.get("changes"):
                raise SystemExit(f"{self.name}: the cases differ in times, selections or changes")
        self.times = [float(t) for t in first["times"]]
        self.selections = list(first["selections"])
        ids = self.model.constant_ids
        sets = [c.get("constants") or {} for c in cases]
        keys = [k for k in ids if any(k in s for s in sets)]
        self.names = [k for k in keys if len({repr(s.get(k)) for s in sets}) > 1]
        self.base = {k: float(first["constants"][k]) for k in keys if k not in self.names}
        self.samples = np.array([[float(s[k]) for k in self.names] for s in sets]).reshape(len(sets), len(self.names))
        self.sets = sets
        # the changed constant: the first plain number (no rule sets it, not a compartment), a draw column first
        ruled = {a["target"] for a in self.doc.get("assignments", []) + self.doc.get("initial_assignments", [])}
        ruled |= {r.get("target") for r in self.doc.get("rate_rules", [])}
        comps = {c["id"] for c in self.doc.get("compartments", [])} | {"cell"}
        plain = [c["id"] for c in self.doc["constants"] if c.get("value") is not None and c["id"] not in ruled
                 and c["id"] not in comps]
        pick = [k for k in plain if k in self.names] or plain
        self.changed = pick[0] if pick else None
        span = self.times[-1] - self.times[0]

        def at(frac):
            t = np.asarray(self.times)
            k = int(np.argmin(np.abs(t - (self.times[0] + frac * span))))
            while k < len(t) - 1 and t[k] <= self.times[0]:
                k += 1
            return float(t[k])

        self.t_a, self.t_b = at(1 / 3), at(2 / 3)
        if self.t_b <= self.t_a:
            self.t_b = next((float(t) for t in self.times if t > self.t_a), self.t_a)

    def common(self) -> list:
        if self.changed is None:
            return []
        default = next(c["value"] for c in self.doc["constants"] if c["id"] == self.changed)
        return [(self.t_a, {self.changed: 2.0 * float(default)})]

    def value_of(self, s: int) -> float:
        if self.changed in self.names:
            return float(self.samples[s][self.names.index(self.changed)])
        return float(self.base.get(self.changed, next(c["value"] for c in self.doc["constants"]
                                                      if c["id"] == self.changed)))

    def own(self) -> list:
        if self.changed is None or self.t_b <= self.t_a:
            return [None] * len(self.samples)
        return [[(self.t_b, {self.changed: 0.5 * self.value_of(s)})] for s in range(len(self.samples))]

    def constants_of(self, s: int) -> dict:
        return {**self.base, **dict(zip(self.names, map(float, self.samples[s])))}

    def alone(self, changes_of, threads: int = 8, **kw) -> list:
        """Every set alone through ``Model.simulate`` (B1, checked bit for bit against pktcore-run)."""
        def one(s):
            try:
                return self.model.simulate(self.times, constants=self.constants_of(s), changes=changes_of(s),
                                           selections=self.selections, **kw), None
            except _core.SolveFailedError as e:
                return None, str(e)
        with ThreadPoolExecutor(max_workers=threads) as pool:
            return list(pool.map(one, range(len(self.samples))))

    def scan(self, order=None, **kw) -> dict:
        smp = self.samples if order is None else self.samples[order]
        return self.model.scan(smp, self.names, self.times, constants=self.base, selections=self.selections, **kw)


def same_as_alone(r: dict, want: list, order=None) -> tuple[int, list]:
    order = list(range(len(want))) if order is None else list(order)
    same, bad = 0, []
    for k, s in enumerate(order):
        v, err = want[s]
        ok = (r["failed"][k] == err) and (np.isnan(r["values"][k]).all() if err else bits(r["values"][k]) == bits(v))
        same += ok
        if not ok:
            bad.append(s)
    return same, bad


# ---------------------------------------------------------------------------------------------------------------- E

def part_e(job: Job) -> dict:
    out = {"sets": len(job.samples), "draw_columns": len(job.names), "runs": []}
    common, own = job.common(), job.own()
    plain = job.alone(lambda s: [])
    merged = job.alone(lambda s: merge_changes(common, own[s]))
    out["failed_alone"] = sum(e is not None for _, e in plain)
    for with_changes, configs, want in ((False, E_NO_CHANGES, plain), (True, E_WITH_CHANGES, merged)):
        for lanes, threads in configs:
            kw = dict(changes=common, sample_changes=own) if with_changes else {}
            r = job.scan(lanes=lanes, threads=threads, step_control="per_lane", **kw)
            same, bad = same_as_alone(r, want)
            out["runs"].append({"sample_changes": with_changes, "lanes": lanes, "threads": threads, "same": same,
                                "differ": bad[:10]})
    out["pass"] = all(x["same"] == len(job.samples) for x in out["runs"])
    print(f"e      {job.name:32} {'pass' if out['pass'] else 'FAIL'}", flush=True)
    return out


# --------------------------------------------------------------------------------------------------------------- G5

def fraction(core: np.ndarray, ref: np.ndarray, floor: float) -> float:
    """The worst over selections of ``max_t |core - ref| / (1e-6 max_t |ref| + floor)``."""
    d = np.abs(core - ref).max(axis=0)
    return float((d / (TOL_REL * np.abs(ref).max(axis=0) + floor)).max())


def part_g5(job: Job) -> dict:
    want = job.alone(lambda s: [])
    n = len(job.samples)
    shuffled = np.random.default_rng(SEED).permutation(n)
    comps = [("g1_order", 4, np.arange(n)), ("reversed", 4, np.arange(n)[::-1]), ("shuffled", 2, shuffled),
             ("shuffled", 8, shuffled)]
    out = {"per_lane": [], "shared": []}
    for label, lanes, order in comps:
        r = job.scan(order=order, lanes=lanes, threads=8, step_control="per_lane")
        same, bad = same_as_alone(r, want, order)
        out["per_lane"].append({"composition": label, "lanes": lanes, "same": same, "differ": bad[:10]})
        r = job.scan(order=order, lanes=lanes, threads=8, step_control="shared")
        over, worst, compared, one_side = 0, 0.0, 0, 0
        for k, s in enumerate(order):
            v, err = want[s]
            if (err is None) != (r["failed"][k] is None):
                one_side += 1
                continue
            if err is not None:
                continue
            compared += 1
            f = fraction(r["values"][k], v, TOL_ABS_G1)
            worst = max(worst, f)
            over += f > 1.0
        out["shared"].append({"composition": label, "lanes": lanes, "compared": compared, "over_bound": over,
                              "failed_one_side": one_side, "worst_fraction": worst})
    out["pass"] = all(x["same"] == n for x in out["per_lane"])
    print(f"g5     {job.name:32} {'pass' if out['pass'] else 'FAIL'} shared over "
          f"{sum(x['over_bound'] for x in out['shared'])}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------------------------- N

#: the reference of part n (ACCEPTANCE.md, owner 2026-12-28); the core stays at REF_TOLERANCES
N_REF_TOLERANCES = {"relative_tolerance": 1e-12, "absolute_tolerance": 1e-12}


def sbmlsim_scan(job: Job, states: list, variant: str):
    """sbmlsim's values ``(n, T, S)`` and per point whether it failed."""
    from sbmlsim.simulation import Change, Dimension, Scan, Simulation
    from sbmlsim.simulator import Simulator

    grid = np.asarray(job.times, float)
    t = sorted({float(x) for x in job.times} | {0.0})
    common = job.common()
    own = job.own()
    sim = Simulator(n_workers=8)
    sim.set_integrator_settings(**N_REF_TOLERANCES)
    model = str(job.dir / "draws" / "start" / "model.xml")
    # the constants that are no draw column keep the model's values: none is set (sbmlsim's preinit value of a
    # constant would replace its initial assignment, the core's constants never do)
    base = {}

    def simulation(changes, pre):
        return Simulation(end=t[-1], start=0.0, times=t, preinit_changes=pre or None,
                          changes=[Change(x, v) for x, v in changes] or None)

    if variant == "a":
        # the changed constant is no draw column (owner decision 2026-12-28): it keeps its model value
        scan = Scan(simulation=simulation(common, base),
                    dimensions=(Dimension("draw", values={k: job.samples[:, i] for i, k in enumerate(job.names)
                                                          if k != job.changed}),))
    else:
        sims = {str(s): simulation(merge_changes(common, own[s]), {**base, **dict(zip(job.names,
                                                                                    map(float, job.samples[s])))})
                for s in range(len(job.samples))}
        scan = Scan(simulation=next(iter(sims.values())), dimensions=(Dimension("draw", simulations=sims),))
    r = sim.run(model, scan, keep=list(states), time=grid, on_error="flag")
    n = len(job.samples)
    vals = np.stack([np.asarray(r.ds[v].values, dtype=float).reshape(n, len(grid)) for v in states], axis=-1)
    failed = np.isnan(vals).all(axis=(1, 2))
    return vals, failed


def part_n(job: Job) -> dict:
    states = [s for s in job.selections if s in set(job.model.state_ids)]
    if job.changed is None or not states:
        return {"not_run": "no plain constant to change" if job.changed is None else "no state selections"}
    out = {"sets": len(job.samples), "states": len(states)}
    for variant in ("a", "b"):
        ref, ref_failed = sbmlsim_scan(job, states, variant)
        kw = dict(changes=job.common())
        if variant == "b":
            kw["sample_changes"] = job.own()
        tol = dict(rtol=REF_TOLERANCES["relative_tolerance"], atol=REF_TOLERANCES["absolute_tolerance"])
        if variant == "a":
            cols = [i for i, k in enumerate(job.names) if k != job.changed]
        else:
            cols = list(range(len(job.names)))
        r = job.model.scan(job.samples[:, cols], [job.names[i] for i in cols], job.times,
                           selections=job.selections, lanes=4, threads=8, step_control="per_lane", **tol, **kw)
        core = r["values"][:, :, [job.selections.index(s) for s in states]]
        passed = failed_one = failed_both = 0
        worst = 0.0
        for s in range(len(job.samples)):
            cf = r["failed"][s] is not None
            if cf and ref_failed[s]:
                failed_both += 1
                continue
            if cf != bool(ref_failed[s]):
                failed_one += 1
                continue
            f = fraction(core[s], ref[s], TOL_ABS_N)
            worst = max(worst, f)
            passed += f <= 1.0
        compared = len(job.samples) - failed_both - failed_one
        out[variant] = {"compared": compared, "pass": passed, "failed_one_side": failed_one,
                        "failed_both": failed_both, "worst_fraction": worst}
    out["pass"] = all(out[v]["pass"] == out[v]["compared"] and out[v]["failed_one_side"] == 0 for v in ("a", "b"))
    print(f"n      {job.name:32} {'pass' if out['pass'] else 'FAIL'} worst "
          f"{max(out['a']['worst_fraction'], out['b']['worst_fraction']):.3g}", flush=True)
    return out


# ----------------------------------------------------------------------------------------------------------- cancel

def part_cancel(job: Job) -> dict:
    out = {"job": job.name, "checks": []}
    common, own = job.common(), job.own()
    kw = dict(changes=common, sample_changes=own, lanes=4, step_control="per_lane")  # equals run_scenarios

    def check(label, ok):
        out["checks"].append({"check": label, "pass": bool(ok)})

    for threads in (1, 4):
        plain = job.scan(threads=threads, **kw)
        seen = []
        r = job.scan(threads=threads, progress=lambda d, t: seen.append((d, t)), cancel=lambda: False, **kw)
        check(f"same bits with callbacks, threads {threads}",
              bits(r["values"]) == bits(plain["values"]) and r["failed"] == plain["failed"])
        n = len(job.samples)
        check(f"progress increasing to the total, threads {threads}",
              bool(seen) and all(b[0] > a[0] for a, b in zip(seen, seen[1:])) and seen[-1] == (n, n))
        nb = len(seen)
        for at in sorted({0, 1, nb // 2, nb - 1}):
            asked = []
            got = "returned"
            try:
                job.scan(threads=threads, cancel=lambda: asked.append(1) or len(asked) > at, **kw)
            except Cancelled:
                got = "cancelled"
            check(f"scan cancelled before batch {at}, threads {threads}", got == "cancelled")
        jobs = [{"model": job.model, "times": job.times, "constants": job.constants_of(s),
                 "changes": merge_changes(common, own[s]), "selections": job.selections} for s in range(n)]
        for at in sorted({0, 1, n // 2, n - 1}):
            asked = []
            got = "returned"
            try:
                run_scenarios(jobs, threads=threads, cancel=lambda: asked.append(1) or len(asked) > at)
            except Cancelled:
                got = "cancelled"
            check(f"run_scenarios cancelled before job {at}, threads {threads}", got == "cancelled")
        res = run_scenarios(jobs, threads=threads)
        check(f"run_scenarios equals the scan, threads {threads}",
              all((x["error"] == plain["failed"][s]) and (x["error"] is not None or
                                                          bits(x["values"]) == bits(plain["values"][s]))
                  for s, x in enumerate(res)))
    out["pass"] = all(c["pass"] for c in out["checks"])
    print(f"cancel {job.name:32} {'pass' if out['pass'] else 'FAIL'} ({len(out['checks'])} checks)", flush=True)
    return out


PARTS = {"e": part_e, "g5": part_g5, "n": part_n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1", required=True, help="G1 default-start work folder (read only)")
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "b3_scan.json"))
    ap.add_argument("--parts", nargs="*", default=["e", "g5", "n", "cancel"])
    ap.add_argument("--jobs", type=int, default=1, help="mechanisms at a time")
    ap.add_argument("--only", nargs="*", default=None, help="only these mechanisms")
    a = ap.parse_args()
    paths = sorted(Path(a.g1).glob("*/job.json"))
    if a.only:
        paths = [p for p in paths if p.parent.name in a.only]
    out_path = Path(a.out)
    rec = json.loads(out_path.read_text()) if out_path.is_file() else {}
    rec.update({"gate": "B3 batched simulation", "proposal": "docs/B3_ACCEPTANCE_PROPOSAL.md",
                "tolerance": {"e_and_g5_per_lane": "bitwise", "g5_shared_g1_rule": {"rel_of_max": TOL_REL,
                                                                                     "abs": TOL_ABS_G1},
                              "n_g1_rule": {"rel_of_max": TOL_REL, "abs": TOL_ABS_N}},
                "reference_n": {"engine": "sbmlsim Scan (reference environment)", "rtol": N_REF_TOLERANCES["relative_tolerance"],
                                "atol": N_REF_TOLERANCES["absolute_tolerance"], "core_rtol": 1e-10},
                "core_module_sha256": hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
                "jit": _core.jit_enabled()})
    rec["superseded"] = ("2026-12-28 one-model trial of part n (dirichlet_tf_weights, before the owner decision: the "
                         "changed constant was also a draw column in (a)): fail, worst fraction 6.71e6; superseded "
                         "by the protocol with the changed constant out of (a)'s draw columns. A first full run of part n (4 mechanisms "
                         "done, 2 failing at worst 9.99e5) set the constants that are no draw column on both sides; "
                         "sbmlsim's preinit value replaces a constant's initial assignment, the core's never does "
                         "(activator_repressor, _n2: 16 such constants); stopped, superseded by the harness that "
                         "sets none (the proposal: the others keep the model's values)")
    rec.setdefault("parts", {})
    rec.setdefault("commands", {})
    t0 = time.time()
    jobs = [Job(p) for p in paths]
    for part in a.parts:
        cmd = (f"python -I gates/b3_scan.py --g1 <g1 default start> --parts {part} --jobs {a.jobs}"
               + (f" --only {' '.join(a.only)}" if a.only else ""))
        if part == "cancel":
            res = {"cancel": part_cancel(jobs[0])}
        else:
            with ThreadPoolExecutor(max_workers=a.jobs) as pool:
                res = dict(zip([j.name for j in jobs], pool.map(PARTS[part], jobs)))
        prev = rec["parts"].get(part, {}) if a.only else {}
        prev.update(res)
        verdicts = [r.get("pass") for r in prev.values() if "not_run" not in r]
        rec["parts"][part] = prev
        rec["commands"][part] = cmd
        rec.setdefault("verdicts", {})[part] = {
            "result": "pass" if verdicts and all(verdicts) else "fail",
            "mechanisms": len(prev), "passed": sum(bool(v) for v in verdicts),
            "not_run": sorted(k for k, r in prev.items() if "not_run" in r)}
        out_path.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"{part}: {rec['verdicts'][part]}", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(rec, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
