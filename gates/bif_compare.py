"""Bifurcation gate against BifurcationKit.jl 0.5.6 (ACCEPTANCE.md, bifurcation bullets of 2026-12-28).

    python3 gates/bif_compare.py [--reference out.json] [--pktcore target/release/pktcore] [--out gates/results/bif_bk.json]

Runs gates/bif_reference.jl (Julia, environment gates/julia-bif/, unless --reference gives its output) and
`pktcore bif continue` on the same invented models (CASES below, the equations of bif_reference.jl as
phoskintime-core-model/1 JSON), then compares. Tolerance (fixed in ACCEPTANCE.md): located points 1e-6 relative,
|core - reference| / max(|reference|, 1) on every parameter coordinate, with equal kinds and numbers of special
points per case. The fraction of a point is its error / 1e-6.

Rules for reading BifurcationKit's output, fixed before any comparison was made (design section 7.3):
  R1  :endpoint entries are the branch's ends, not special points.
  R2  a :bp where the branch's parameter turns is a fold (BifurcationKit 0.5.6 labels folds :bp).
  R3  codimension-2 points within 1e-8 of the curve's seed are discarded (the spurious cusp at the start point).
  R4  pkt-bif's NS0 (a bialternate zero that is not a Hopf) has no BifurcationKit label and is listed, not compared.
  R5  the reference location is BifurcationKit's own Newton refinement (newton_fold / newton_hopf, and newton_bt on
      the two-parameter curves) where it converged, else its bisection location.
  R6  where an exact or published value exists (EXACT: the cusp at (0,0); the catalytic cusp point as MatCont
      publishes it) both BifurcationKit and pkt-bif are judged against it at 1e-6 instead of against each other,
      and both distances are listed (owner decision of 2026-12-28).
A case whose reference run errors is "not run" (with the error); the gate passes only if every case runs and passes.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-6
KIND = {"fold": "LP", "bp": "BP", "hopf": "H", "cusp": "CP", "bt": "BT", "gh": "GH", "zh": "ZH", "hh": "HH"}

TIGHT = {"maxStep": 0.02, "tolResidual": 1e-13, "tolStep": 1e-13, "bisectionTolerance": 1e-14, "maxBisections": 100}


def model(mid, states, consts, rates=(), reactions=()):
    return {
        "format": "phoskintime-core-model/1", "id": mid, "source": {},
        "constants": [{"id": k, "value": v} for k, v in consts],
        "discrete": [], "states": [{"id": k, "initial": v} for k, v in states],
        "assignments": [], "initial_assignments": [], "reactions": list(reactions),
        "rate_rules": [{"target": t, "math": m} for t, m in rates],
        "events": [], "observables": [], "breakpoints": [],
    }


def newton1(f, df, x):
    for _ in range(100):
        x -= f(x) / df(x)
    return x


S_TOGGLE = newton1(lambda s: s**3 + s - 1, lambda s: 3 * s * s + 1, 0.7)
X_SCHLOGL = newton1(lambda x: 3 * x * x - x**3 - 2 * x - 0.5, lambda x: 6 * x - 3 * x * x - 2, -0.2)
X_EDEL = newton1(lambda x: 0.1 / x + 0.1 + x + x * x - 3, lambda x: -0.1 / x**2 + 1 + 2 * x, 0.03)
E_EDEL = (0.1 + X_EDEL**2) / X_EDEL
CAT_P = [("q1", 2.5), ("q2", 2.204678), ("q3", 10.0), ("q4", 0.0675), ("q5", 1.0), ("q6", 0.1), ("k", 0.4)]
CAT_Z = ["-", ["-", ["-", 1.0, "x"], "y"], "s"]
CAT = model(
    "catalytic", [("x", 0.001137), ("y", 0.891483), ("s", 0.062345)], CAT_P,
    rates=[
        ("x", ["-", ["-", ["*", 2.0, "q1", CAT_Z, CAT_Z], ["*", 2.0, "q5", "x", "x"]], ["*", "q3", "x", "y"]]),
        ("y", ["-", ["-", ["*", "q2", CAT_Z], ["*", "q6", "y"]], ["*", "q3", "x", "y"]]),
        ("s", ["-", ["*", "q4", CAT_Z], ["*", "k", "q4", "s"]]),
    ],
)
U3 = ["*", "u", "u", "u"]
CASES = {
    "cubic": (model("cubic", [("u", -1.3247179572447460)], [("l", -1.0)], [("u", ["-", ["+", "l", "u"], U3])]), "l", [-1.0, 1.0], 1, None),
    "schlogl": (model("schlogl", [("x", X_SCHLOGL)], [("b", -0.5)],
                      [("x", ["+", ["-", ["-", ["*", 3.0, "x", "x"], ["*", "x", "x", "x"]], ["*", 2.0, "x"]], "b"])]), "b", [-0.5, 0.5], 1, None),
    "bruss": (model("bruss", [("X", 1.0), ("Y", 1.0)], [("A", 1.0), ("B", 1.0)],
                    [("X", ["+", ["-", "A", ["*", ["+", "B", 1.0], "X"]], ["*", "X", "X", "Y"]]), ("Y", ["-", ["*", "B", "X"], ["*", "X", "X", "Y"]])]),
              "B", [1.0, 3.0], 1, None),
    "toggle": (model("toggle", [("u", S_TOGGLE), ("v", S_TOGGLE)], [("a", 1.0)],
                     [("u", ["-", ["/", "a", ["+", 1.0, ["*", "v", "v"]]], "u"]), ("v", ["-", ["/", "a", ["+", 1.0, ["*", "u", "u"]]], "v"])]),
               "a", [1.0, 3.0], 1, None),
    "selkov": (model("selkov", [("x", 0.1), ("y", 0.1 / 0.09)], [("a", 0.08), ("b", 0.1)],
                     [("x", ["+", ["-", ["*", "a", "y"], "x"], ["*", "x", "x", "y"]]), ("y", ["-", ["-", "b", ["*", "a", "y"]], ["*", "x", "x", "y"]])]),
               "b", [0.1, 1.2], 1, None),
    "catalytic": (CAT, "q2", [0.8, 2.3], -1, None),
    # the full Edelstein-type network; pkt-bif eliminates the law E + C = T itself (the reference has it by hand)
    "edelstein": (model("edelstein", [("X", X_EDEL), ("E", E_EDEL), ("C", 3.0 - E_EDEL)], [("a", 0.1), ("k", 1.0), ("kc", 1.0)], reactions=[
        {"id": "r1", "rate": ["+", "a", ["*", "X", "X"]], "stoichiometry": [["X", 1]]},
        {"id": "r2", "rate": ["*", "k", "X", "E"], "stoichiometry": [["X", -1], ["E", -1], ["C", 1]]},
        {"id": "r3", "rate": ["*", "kc", "C"], "stoichiometry": [["C", -1], ["E", 1]]},
    ]), "total:0", [0.5, 3.0], -1, None),
    "cusp": (model("cusp", [("u", -1.3247179572447460)], [("l1", -1.0), ("l2", 1.0)], [("u", ["-", ["+", "l1", ["*", "l2", "u"]], U3])]),
             "l1", [-1.0, 1.0], 1, ("fold", "l2")),
    "bt": (model("bt", [("x", -1.0), ("y", 0.0)], [("b1", -1.0), ("b2", 0.5), ("s", 0.7)],
                 [("x", "y"), ("y", ["+", "b1", ["*", "b2", "y"], ["*", "x", "x"], ["*", "s", "x", "y"]])]), "b1", [-1.0, 1.0], 1, ("fold", "b2")),
    "cat_fold": (CAT, "q2", [0.8, 2.3], -1, ("fold", "k")),
    "cat_hopf": (CAT, "q2", [0.8, 2.3], -1, ("hopf", "k")),
}


# Independent values (not part of the verdict): closed forms, and MatCont's printed values for the catalytic
# oscillator (crates/pkt-bif/tests/matcont.rs, six decimals). Per case the distance of each side's points to them,
# so a disagreement can be put on the side that is off.
KNOWN = {
    "cubic": {"LP": [[2 / (3 * math.sqrt(3))], [-2 / (3 * math.sqrt(3))]]},
    "schlogl": {"LP": [[x**3 - 3 * x * x + 2 * x] for x in (1 + 1 / math.sqrt(3), 1 - 1 / math.sqrt(3))]},
    "bruss": {"H": [[2.0]]},
    "toggle": {"BP": [[2.0]]},
    "selkov": {"H": [[math.sqrt(0.5 * (1 - 0.16 + s * 0.6))] for s in (1, -1)]},
    "cusp": {"CP": [[0.0, 0.0]]},
    "bt": {"BT": [[0.0, 0.0]]},
    "cat_fold": {"CP": [[1.006408, 0.355991]], "BT": [[1.417627, 0.971397], [1.161199, 0.722340]]},
    "cat_hopf": {"GH": [[0.891319, 0.232487], [0.924255, 0.305879]], "BT": [[1.417627, 0.971397], [1.161199, 0.722340]]},
}


# R6. cusp: the closed form of u' = l1 + l2 u - u^3. cat_fold: the cusp point of the catalytic oscillator as printed
# in the MatCont manual (August 2019, "Example: a catalytic oscillator"; six decimals, so its rounding is at most 5e-7).
EXACT = {("cusp", "CP"): [0.0, 0.0], ("cat_fold", "CP"): [1.006408, 0.355991]}


def dist(loc, ref):
    return max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(loc, ref))


def to_known(name, pts):
    out = []
    for p in pts:
        cands = KNOWN.get(name, {}).get(p["kind"], [])
        if cands:
            out.append({"kind": p["kind"], "loc": p["loc"], "distance": min(max(abs(a - b) / max(abs(b), 1.0) for a, b in zip(p["loc"], c)) for c in cands)})
    return out


def edel_total(state):
    return state["E"] + state["C"]


def run_core(pktcore, name):
    m, param, rng, direction, curve = CASES[name]
    req = {"parameter": param, "range": rng, "direction": direction, "continuation": dict(TIGHT), "spectrum": False}
    if name == "edelstein":
        # the total's own scale (an orthonormal law): ask once for the law, then range over T in its units
        probe = core_call(pktcore, m, {**req, "range": [-10.0, 10.0], "continuation": {"maxPoints": 2}})
        w = dict(zip(probe["state_ids"], probe["laws"][0]["coefficients"]))
        scale = w["E"]  # total = w_E E + w_C C with w_E = w_C
        lo, hi = sorted([rng[0] * scale, rng[1] * scale])
        req["range"] = [lo, hi]
        req["direction"] = direction if scale > 0 else -direction
    if curve:
        req["curve"] = {"kind": curve[0], "second": curve[1]}
        req["direction"] = 0  # both ways from the seed, as BifurcationKit's bothside = true
        req["continuation"]["maxPoints"] = 600
        req["continuation"]["parameterMin"] = -1e3
    return core_call(pktcore, m, req)


def core_call(pktcore, m, req):
    with tempfile.TemporaryDirectory() as d:
        mp, rp = Path(d, "model.json"), Path(d, "request.json")
        mp.write_text(json.dumps(m))
        rp.write_text(json.dumps(req))
        p = subprocess.run([pktcore, "bif", "continue", str(mp), str(rp)], capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.strip())
        return json.loads(p.stdout)


def ref_points(case):
    pts, listed = [], []
    seed = case.get("seed")
    for p in case["points"]:
        t = p["type"]
        if t == "endpoint":  # R1
            continue
        if t == "bp" and p.get("turns"):  # R2
            t = "fold"
        if case["kind"] == "curve" and seed and abs(p["parameter"] - seed["parameter"]) < 1e-8 and abs(p["second"] - seed["second"]) < 1e-8:  # R3
            listed.append({"kind": KIND.get(t, t), "rule": "R3"})
            continue
        loc = [p["parameter"]] + ([p["second"]] if case["kind"] == "curve" else [])
        r = p.get("refined")
        ok = bool(r and r.get("parameter") is not None and ("second" not in r or r["second"] is not None))
        if ok:  # R5
            loc = [r["parameter"]] + ([r["second"]] if case["kind"] == "curve" else [])
        pts.append({"kind": KIND.get(t, t), "loc": loc, "refined": ok})
    return pts, listed


def core_points(name, out):
    pts, listed = [], []
    for p in out["special_points"]:
        if p["kind"] == "NS0":  # R4
            listed.append({"kind": "NS0", "rule": "R4", "loc": [p["parameter_value"], p.get("second_value")]})
            continue
        if name == "edelstein":
            loc = [edel_total(p["state"])]
        else:
            loc = [p["parameter_value"]] + ([p["second_value"]] if "second_value" in p else [])
        pts.append({"kind": p["kind"], "loc": loc})
    return pts, listed


def compare(name, ref_case, core_out):
    rp, rl = ref_points(ref_case)
    cp, cl = core_points(name, core_out)
    count = lambda ps: {k: sum(1 for p in ps if p["kind"] == k) for k in sorted({p["kind"] for p in ps})}
    rc, cc = count(rp), count(cp)
    pairs, worst = [], 0.0
    for k in rc:
        used = set()
        for r in (p for p in rp if p["kind"] == k):
            best = None
            for j, c in enumerate(cp):
                if c["kind"] != k or j in used:
                    continue
                e = dist(c["loc"], r["loc"])
                if best is None or e < best[0]:
                    best = (e, j)
            if best is None:
                pairs.append({"kind": k, "reference": r["loc"], "core": None, "fraction": None})
                continue
            used.add(best[1])
            pair = {"kind": k, "reference": r["loc"], "reference_refined": r["refined"], "core": cp[best[1]]["loc"], "fraction": best[0] / TOL}
            exact = EXACT.get((name, k))
            if exact:  # R6
                d_ref, d_core = dist(r["loc"], exact), dist(cp[best[1]]["loc"], exact)
                pair.update({"judged_against": exact, "reference_distance": d_ref, "core_distance": d_core,
                             "fraction": max(d_ref, d_core) / TOL})
            worst = max(worst, pair["fraction"])
            pairs.append(pair)
    ok = rc == cc and all(p["fraction"] is not None and p["fraction"] <= 1.0 for p in pairs)
    paired = [p["core"] for p in pairs if p["core"] is not None]
    why = []
    for c in cp:  # reporting only: pkt-bif's points BifurcationKit has no partner for, against the printed values
        if c["loc"] not in paired:
            known = KNOWN.get(name, {}).get(c["kind"], [])
            near = f", {min(dist(c['loc'], k) for k in known):.3e} from a published/closed-form value" if known else ""
            why.append(f"{c['kind']}: pkt-bif has a point BifurcationKit does not, at {[round(x, 6) for x in c['loc']]}{near}")
    if rc != cc:
        why.append(f"numbers of special points differ: BifurcationKit {rc}, pkt-bif {cc}")
    for p in pairs:
        if "judged_against" in p and p["fraction"] > 1.0:
            why.append(f"{p['kind']}: distance to the exact/published value BifurcationKit {p['reference_distance']:.3e}, pkt-bif {p['core_distance']:.3e}")
        elif p["fraction"] is None:
            why.append(f"{p['kind']}: pkt-bif has no point to pair with BifurcationKit's")
        elif p["fraction"] > 1.0:
            why.append(f"{p['kind']}: located points differ by {p['fraction'] * TOL:.3e}")
    return {"case": name, "result": "pass" if ok else "fail", "why": "; ".join(why), "reference_counts": rc, "core_counts": cc,
            "worst_fraction": worst, "pairs": pairs, "listed_reference": rl, "listed_core": cl,
            "independent": {"reference": to_known(name, rp), "core": to_known(name, cp)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference")
    ap.add_argument("--pktcore", default=str(ROOT / "target/release/pktcore"))
    ap.add_argument("--out", default=str(ROOT / "gates/results/bif_bk.json"))
    a = ap.parse_args()
    if a.reference:
        ref = json.loads(Path(a.reference).read_text())
    else:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "ref.json")
            subprocess.run(["julia", f"--project={ROOT / 'gates/julia-bif'}", str(ROOT / "gates/bif_reference.jl"), str(p)], check=True)
            ref = json.loads(p.read_text())
    results = []
    for case in ref["cases"]:
        name = case["case"]
        if "error" in case:
            results.append({"case": name, "result": "not run", "why": "the reference errored: " + case["error"]})
            continue
        try:
            out = run_core(a.pktcore, name)
        except RuntimeError as e:
            results.append({"case": name, "result": "fail", "why": f"pkt-bif errored: {e}"})
            continue
        results.append(compare(name, case, out))
        ind = results[-1]["independent"]
        if ind["reference"] or ind["core"]:
            d = lambda side: max((x["distance"] for x in ind[side]), default=float("nan"))
            print(f"  {name}: largest distance to the independent values: reference {d('reference'):.2e}, core {d('core'):.2e}")
    for r in results:
        print(f"{r['case']:<12} {r['result']:<8} worst fraction {r.get('worst_fraction', float('nan')):.3e}  ref {r.get('reference_counts')}  core {r.get('core_counts')}  {r.get('why', '')}")
    n = {k: sum(1 for r in results if r["result"] == k) for k in ("pass", "fail", "not run")}
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    tree = "clean" if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode == 0 else "dirty"
    verdict = "pass" if n["pass"] == len(results) else ("fail" if n["fail"] else "not run")
    out = {"gate": "bif_bk", "command": "python3 gates/bif_compare.py", "reference": ref["reference"], "julia": ref["julia"],
           "tolerance": TOL, "rules": __doc__.split("Rules")[1].split("A case whose")[0].strip(), "commit": rev, "tree": tree,
           "result": verdict, "cases_total": len(results), **{k.replace(" ", "_"): v for k, v in n.items()},
           "worst_fraction": max((r.get("worst_fraction", 0.0) for r in results), default=0.0), "cases": results}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"{verdict}: {n}")
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
