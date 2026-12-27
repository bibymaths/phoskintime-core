"""Gate G2 (order): the core's state, parameter and observable order against PhosKinTime's (ACCEPTANCE.md G2:
"exactly equal (names and positions) to PhosKinTime's").

PhosKinTime's order, read from PhosKinTime itself (v0.7.4, read only) for the same model:

- states: ``ExportPlan.state_map`` of ``exchange.sbml.plan_at`` (the SBML id of every state index of its System);
- parameters: ``Problem.parameter_names`` (θ order) as SBML ids (``exchange.petab.name_map_of``), the estimated ones
  the rows whose physical upper bound is above the lower one, in θ order (the order of x);
- observables: the rows of ``observables.tsv`` of ``exchange.petab.export_problem`` (first appearance over PhosKinTime's
  residual table), and the measurement rows of ``phoskintime_reference.tsv`` (the order of the data residuals);
- for the stored goldens: ``rhs.json`` ``state_map`` and ``bounds.json`` ``parameter_names``, and the variable order of
  the conformance suite's ``*.reference.csv``.

The core's order is asked of the core: a small probe crate (written and built under ``--work``, linking this
repository's ``phoskintime-core``) loads the problem / model and prints ``Compiled::state_ids``, ``assign_ids``, the
parameter table, x (``Problem::est``) and ``Problem::observable_ids``.

Problems: the finished study runs under ``--baselines`` (a copy in ``--work`` is loaded, never the run itself), and
every golden model of PhosKinTime that can be exported (``tests/golden``, ``tests/fixtures/multicondition_golden``,
``sim/golden``). One process per problem.

Every case is pass, fail, refused or not run. A problem the core refuses by name is ``refused`` (not a pass; its plan
model's states are still compared). The gate passes only if every case passes; any fail or refused fails it. A run of
a subset (``--only``, or without ``--stored``) is not a gate result. Measurement rows are read from the importer's
JSON (the loaded core does not list them): recorded as an importer check, not part of a verdict.

The result file holds counts, positions and SHA-256 of the name lists: no names, no values, no local paths.

Run (reference Python, after ``cargo build --release -p pkt-cli``)::

    <ref-env-074>/bin/python -I -B gates/g2_order.py --work <scratch dir> [--stored <dir of problem JSONs>]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True  # the reference checkout is read only
ROOT = Path(__file__).resolve().parents[1]
PKT = Path(os.environ.get("PKTCORE_PHOSKINTIME", "~/Documents/phoskintime-v074")).expanduser()
BASELINES = Path(os.environ.get("PKTCORE_BASELINES", "~/Documents/phoskintime-baselines")).expanduser()
sys.path.insert(0, str(ROOT / "python"))
sys.path.append(str(PKT))  # tests.golden.*: the capture code of the goldens (phoskintime itself: the environment's)

FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")
DATASETS = tuple(f"{d}{f}" for d in ("tgfb_net_small_k1s10", "tgfb_net_small_k1")
                 for f in ("", "_sequential", "_combinatorial", "_saturation")) + ("tgfb_net_small_tf",)
G3_DATASETS = DATASETS[:-1]  # the data sets that have a stored problem JSON
STATE_REF = ("me1", "me1_option", "plain", "plain_option")  # tests/test_state_reference.py BEFORE
JAX = {"distributive": 0, "sequential": 1, "combinatorial": 2, "saturation": 4}  # tests/fixtures/gate1
ROW_CASES = (*FAMILIES, "methylation_me1", "methylation_me2_relative", "combinatorial_states", "observation_scale",
             "nuclear_transport", "two_conditions")

PROBE_MAIN = r'''
use pktcore::problem::Problem;
use pktcore::rk::Method;
use pktcore::{Compiled, SimOptions};
use serde_json::{json, Value};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&a[2]).expect("read");
    let out = match a[1].as_str() {
        "problem" => match Problem::from_json(&text) {
            Err(e) => json!({"error": e.to_string()}),
            Ok(p) => json!({
                "states": p.compiled.state_ids,
                "assignments": p.compiled.assign_ids,
                "parameters": p.params.iter().map(|q| json!({"id": q.id, "scale": format!("{:?}", q.scale),
                    "lower": q.lower, "upper": q.upper, "nominal": q.nominal, "estimate": q.estimate}))
                    .collect::<Vec<Value>>(),
                "x": p.est.iter().map(|&i| p.params[i].id.clone()).collect::<Vec<_>>(),
                "observables": p.observable_ids(),
            }),
        },
        "model" => match Compiled::from_json(&text) {
            Err(e) => json!({"error": e.to_string()}),
            Ok(c) => json!({"states": c.state_ids, "assignments": c.assign_ids}),
        },
        // residuals and terms at x (a[3]: {id: value} or "-" for the nominal values), rtol a[4], atol a[5]
        "eval" => {
            let p = Problem::from_json(&text).expect("problem");
            let x = if a[3] == "-" {
                p.x_nominal()
            } else {
                let v: Value = serde_json::from_str(&std::fs::read_to_string(&a[3]).expect("x")).expect("JSON");
                p.est.iter().map(|&i| v[&p.params[i].id].as_f64().expect("x lacks a parameter")).collect()
            };
            let o = SimOptions { rtol: a[4].parse().unwrap(), atol: a[5].parse().unwrap(), method: Method::Sdirk4,
                                 ..Default::default() };
            match p.evaluate(&x, &o) {
                Err(e) => json!({"error": e.to_string()}),
                Ok(e) => json!({"residuals": e.residuals, "data_cost": e.data_cost, "prior_cost": e.prior_cost,
                                "nll": e.nll, "data_by_observable": e.data_by_obs, "sigma": e.sigma,
                                "scale_cost": e.scale_cost, "n_scale_rows": p.n_scale_rows(),
                                "log_det_l": p.correlated.as_ref().map_or(0.0, |c| c.log_det_l)}),
            }
        }
        // rates and state Jacobian at the points of a[3]: [{"t": t, "y": [by state id order of the core]}]
        "rhs" => {
            let c = Compiled::from_json(&text).expect("compile");
            let pts: Value = serde_json::from_str(&std::fs::read_to_string(&a[3]).expect("points")).expect("JSON");
            let rows: Vec<Value> = pts.as_array().unwrap().iter().map(|pt| {
                let t = pt["t"].as_f64().unwrap();
                let y: Vec<[f64; 1]> = pt["y"].as_array().unwrap().iter().map(|v| [v.as_f64().unwrap()]).collect();
                // "constants": {id: value} over the model's values
                let consts: Vec<[f64; 1]> = {
                    let mut v: Vec<[f64; 1]> = c.const_default.iter().map(|&d| [d]).collect();
                    if let Some(m) = pt["constants"].as_object() {
                        for (k, x) in m {
                            let i = c.const_ids.iter().position(|q| q == k).expect("unknown constant");
                            v[i] = [x.as_f64().unwrap()];
                        }
                    }
                    v
                };
                let f = c.rhs::<1>(Some(&consts), 0.0, t, &y).expect("rhs");
                let j = c.state_jacobian::<1>(Some(&consts), 0.0, t, &y).expect("jacobian");
                json!({"dydt": f.iter().map(|v| v[0]).collect::<Vec<f64>>(),
                       "jacobian": j.iter().map(|r| r.iter().map(|v| v[0]).collect::<Vec<f64>>()).collect::<Vec<_>>()})
            }).collect();
            json!(rows)
        }
        m => panic!("mode {m}"),
    };
    println!("{out}");
}
'''


def build_probe(work: Path) -> Path:
    crate = work / "probe"
    (crate / "src").mkdir(parents=True, exist_ok=True)
    (crate / "src" / "main.rs").write_text(PROBE_MAIN)
    (crate / "Cargo.toml").write_text(
        '[package]\nname = "pkt-probe"\nversion = "0.0.0"\nedition = "2021"\n\n[workspace]\n\n[dependencies]\n'
        f'phoskintime-core = {{ path = "{(ROOT / "crates" / "core").as_posix()}" }}\n'
        'serde_json = { version = "1", features = ["float_roundtrip"] }\n')
    shutil.copy(ROOT / "Cargo.lock", crate / "Cargo.lock")
    subprocess.run(["cargo", "build", "--release", "--offline", "-q"], cwd=crate, check=True,
                   env=dict(os.environ, CARGO_TARGET_DIR=str(crate / "target")))
    return crate / "target" / "release" / "pkt-probe"


def probe(exe: Path, *args) -> dict:
    cp = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True)
    if cp.returncode:
        return {"error": cp.stderr[-600:]}
    return json.loads(cp.stdout)


def names_sha(names) -> str:
    return hashlib.sha256("\n".join(map(str, names)).encode()).hexdigest()


def compare_names(core, ref) -> dict:
    core, ref = list(core), list(ref)
    bad = [k for k in range(max(len(core), len(ref))) if k >= len(core) or k >= len(ref) or core[k] != ref[k]]
    out = {"equal": not bad, "n_core": len(core), "n_ref": len(ref), "sha256_core": names_sha(core),
           "sha256_ref": names_sha(ref)}
    if bad:
        out.update(n_mismatch=len(bad), mismatch_positions=bad[:40], same_set=sorted(core) == sorted(ref))
    return out


def strip_ln(pid: str) -> str:
    return pid[3:] if pid.startswith("ln_") else pid


def tsv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ------------------------------------------------------------------------------------------------------------------
# PhosKinTime's problems (one per process: PhosKinTime keeps module state)
# ------------------------------------------------------------------------------------------------------------------

def build(case: str, work: Path):
    """(problem, effective settings, run folder or None) of ``case``, built by PhosKinTime's own code."""
    from phoskintime.networkmodel.run.run_settings import load_run_settings

    kind, _, rest = case.partition(":")
    if kind == "data":
        src = BASELINES / f"{rest}-v0.7.4"
        if not src.is_dir():
            raise FileNotFoundError("the reference run of this data set is not present")
        copy = work / "run"
        shutil.copytree(src, copy, ignore=shutil.ignore_patterns("*.png", "*.pdf", "*.zip", "webapp", "plots"))
        conf = copy / "study" / "config.toml"
        if conf.exists():
            os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
        from phoskintime.networkmodel.fit.problem import load_problem

        return load_problem(copy, check=True), load_run_settings(copy), copy
    if kind in ("v0_7_1", "pre_v29"):
        from tests.golden import capture as cap

        pre = kind == "pre_v29"
        conf = cap._config(work, rest, pre_v29=pre)
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
        if pre:
            from phoskintime.networkmodel.data.tf_orphans import PRE_V29_ENV

            os.environ[PRE_V29_ENV] = "1"
        run = work / "run"
        return cap._problem(run, conf), load_run_settings(run), None
    if kind == "likelihood":
        from tests.golden import capture_likelihood as cl

        fam, mode = rest.split("/")
        conf = cl._config(work, fam, mode)
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
        run = work / "run"
        return cl._problem(run, conf), load_run_settings(run), None
    from phoskintime.networkmodel.run import api

    if kind == "state_ref":
        from phoskintime.networkmodel.run.example import write_example_project
        from tests.policy_pin import pin_data

        conf = pin_data(write_example_project(work / "example"))
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
        from tests import test_state_reference as sr

        # the installed package carries no example mechanisms: read the reference checkout's
        sr.METHYL = PKT / "models" / "examples" / "methylation_chain.toml"
        mech = sr._mech(work, sr.ME2_RELATIVE) if rest.endswith("_option") else sr.METHYL
        ms = sr._ms(work, conf, "me1" if rest.startswith("me1") else None)
        prob = sr._problem(work, conf, mech, ms, rest)
    elif kind == "rows":
        from tests.golden import capture_objective_rows as cr

        conf = cr.example_config(work, cr._family(rest))
        prob = cr.build(rest, conf, work / rest)
    elif kind == "multicondition":
        from tests.policy_pin import pin_data

        conf = pin_data(api.write_example(work / "project", n_starts=2, cores=1))
        os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
        prob = api.problem(conf, work_dir=work / "work")
    else:
        raise ValueError(case)
    return prob, api._problem_settings(prob), None


def reference_parameters(prob) -> tuple[list[str], list[str]]:
    """(all parameter ids, estimated ids) of PhosKinTime's θ, in θ order (hyperparameters have no SBML id)."""
    import numpy as np

    from phoskintime.networkmodel.exchange.petab import name_map_of
    from phoskintime.networkmodel.model import parameterisation as P

    nm = name_map_of(prob)
    lo = np.asarray(P.to_physical_np(prob.lower), float)
    hi = np.asarray(P.to_physical_np(prob.upper), float)
    ids, free = [], []
    for k, name in enumerate(prob.parameter_names):
        name = str(name)
        pid = nm.get(name) or (f"sigma_{name[6:-1]}" if name.startswith("sigma[") else name)
        ids.append(pid)
        if hi[k] > lo[k]:
            free.append(pid)
    return ids, free


def export(prob, eff, out: Path):
    """PhosKinTime's PEtab v1 export at θ_start in log coordinates (as its sbmlsim fit writes it)."""
    import numpy as np

    from phoskintime.networkmodel.exchange.petab import export_problem

    theta = np.asarray(prob.theta_start, float)
    export_problem(prob, theta, out, eff=eff, label="gate", log_parameters=True)
    return out


def refusal(kind: str, feature: str) -> str:
    """What is recorded of a refusal: the named feature, on real data only that it was refused."""
    return "refused by name" if kind == "data" else f"refused by name: {feature}"


def core_error(rec: dict, kind: str, where: str, message: str):
    """A problem / model the core did not load: ``refused`` (unsupported by name) or a failed load."""
    if "unsupported" in message:
        rec["refusals"].append({"where": where, "what": refusal(kind, message[-200:])})
    else:
        entry = {"where": where} if kind == "data" else {"where": where, "what": message[-300:]}
        rec["load_failures"].append(entry)


def order_case(case: str, work: Path, exe: Path, stored: str) -> dict:
    import numpy as np

    from phoskintime_core import export as ex
    from phoskintime_core.petab_import import from_petab
    from phoskintime_core.sbml_import import Unsupported

    kind, _, rest = case.partition(":")
    rec: dict = {"case": case, "checks": {}, "refusals": [], "load_failures": []}
    prob, eff, run = build(case, work)
    ref_ids, ref_free = reference_parameters(prob)
    checks = rec["checks"]

    # the model of PhosKinTime's plan (export_plan): states
    ref_states = None
    try:
        model, _ = ex.export_plan(prob, np.asarray(prob.theta_start, float), eff, work / "plan")
        ref_states = list(model["state_order"])  # ExportPlan.state_map
        got = probe(exe, "model", work / "plan" / "model.core.json")
        if "error" in got:
            core_error(rec, kind, "plan model", got["error"])
        else:
            checks["states (plan model)"] = compare_names(got["states"], ref_states)
    except Unsupported as exc:
        rec["refusals"].append({"where": "plan model", "what": refusal(kind, exc.feature)})

    # the estimation problem (PEtab): states, parameters, observables
    problems = {}
    try:
        folder = export(prob, eff, work / "petab")
        ref_obs = [r["observableId"] for r in tsv(folder / "observables.tsv")]
        ref_rows = [f'{r["observableId"]}@{float(r["time"])!r}' for r in tsv(folder / "phoskintime_reference.tsv")]
        problems["problem"] = folder
        if run is not None:
            problems["run_export"] = run / "problem" / "petab_v1"
    except (SystemExit, Exception) as exc:  # noqa: BLE001 - PhosKinTime gives no PEtab form: not run
        rec["reference_export_failed"] = type(exc).__name__
    if kind == "data":
        path = Path(stored) / f"{rest}.problem.json" if stored else None
        if path is None:
            rec["stored_problem"] = "not requested"
        elif path.exists():
            rec["stored_problem"] = "compared"
            problems["stored_problem"] = path
        else:
            rec["stored_problem"] = "no stored problem JSON"
    for label, source in problems.items():
        try:
            if label == "stored_problem":
                path, doc = source, json.loads(source.read_text())
            else:
                doc = from_petab(source)
                path = work / f"{label}.json"
                path.write_text(json.dumps(doc))
        except Unsupported as exc:
            rec["refusals"].append({"where": label, "what": refusal(kind, exc.feature)})
            continue
        except (SystemExit, Exception) as exc:  # noqa: BLE001
            rec["load_failures"].append({"where": label, "what": type(exc).__name__})
            continue
        got = probe(exe, "problem", path)
        if "error" in got:
            core_error(rec, kind, label, got["error"])
            continue
        sfx = "" if label == "problem" else f" ({label})"
        if "problem" in problems:
            if ref_states is not None:
                checks["states" + sfx] = compare_names(got["states"], ref_states)
            checks["parameters" + sfx] = compare_names([strip_ln(q["id"]) for q in got["parameters"]], ref_ids)
            checks["x (estimated parameters)" + sfx] = compare_names([strip_ln(q) for q in got["x"]], ref_free)
            checks["observables" + sfx] = compare_names(got["observables"], ref_obs)
            meas = [f'{m["observable"]}@{float(m["time"])!r}' for m in doc["measurements"]]
            rec.setdefault("importer_checks (not part of the verdict)", {})["measurement rows" + sfx] = \
                compare_names(meas, ref_rows)

    # the stored goldens' own order
    if kind in ("v0_7_1", "pre_v29") and "problem" in problems and (work / "problem.json").exists():
        got = probe(exe, "problem", work / "problem.json")
        gold = PKT / "tests" / "golden" / kind / rest
        rhs = json.loads((gold / "rhs.json").read_text())
        bounds = json.loads((gold / "bounds.json").read_text())
        from phoskintime.networkmodel.exchange.petab import name_map_of

        nm = name_map_of(prob)
        checks["states (golden rhs.json)"] = compare_names(got["states"], rhs["state_map"])
        checks["parameters (golden bounds.json)"] = compare_names(
            [strip_ln(q["id"]) for q in got["parameters"]], [nm[n] for n in bounds["parameter_names"]])

    required = {"states", "parameters", "x (estimated parameters)", "observables"}
    missing_stored = stored and kind == "data" and rest in G3_DATASETS and rec.get("stored_problem") != "compared"
    rec["outcome"] = ("fail" if rec["load_failures"] or not all(c["equal"] for c in checks.values())
                      else "refused" if rec["refusals"]
                      else "pass" if required <= set(checks) and not missing_stored else "not run")
    return rec


def simxml_case(family: str, work: Path, exe: Path) -> dict:
    """A golden model of the conformance suite: the core's states then assignments against the stored variables."""
    from phoskintime_core.sbml_import import Unsupported, from_sbml

    golden = PKT / "phoskintime" / "networkmodel" / "sim" / "golden"
    rec: dict = {"case": f"simxml:{family}", "checks": {},
                 "not_applicable": "parameters, x, observables of an estimation problem: a bare SBML model has no "
                                   "PhosKinTime θ or PEtab problem"}
    try:
        model = from_sbml(golden / f"{family}.xml")
    except Unsupported as exc:
        rec.update(outcome="refused", refusals=[{"where": "model", "what": refusal("simxml", exc.feature)}])
        return rec
    path = work / "model.json"
    path.write_text(json.dumps(model, allow_nan=False))
    got = probe(exe, "model", path)
    if "error" in got:
        rec.update(refusals=[], load_failures=[])
        core_error(rec, "simxml", "model", got["error"])
        rec["outcome"] = "refused" if rec["refusals"] else "fail"
        return rec
    variables: list[str] = []
    with open(golden / f"{family}.reference.csv", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["variable"] in variables:
                break
            variables.append(r["variable"])
    # PhosKinTime's variables: the states, then the assignment variables (sim.run.outputs)
    checks = rec["checks"]
    core = got["states"] + [a for a in got["assignments"] if a in set(variables)]
    checks["states and observables (golden reference.csv)"] = compare_names(core, variables)
    rec["outcome"] = "pass" if all(c["equal"] for c in checks.values()) else "fail"
    return rec


def jax_model(family: str, work: Path):
    """(plan, System, core model) of the toy System of PhosKinTime's gate 1 (tests/fixtures/gate1)."""
    from phoskintime.networkmodel.run.example import example_config_text

    conf = work / "config.toml"  # as PhosKinTime's tests/conftest.py: the shipped config with the example grids
    conf.write_text(example_config_text(), encoding="utf-8")
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    from tests.test_export_petab import Sys

    from phoskintime.networkmodel.exchange import sbml as ex
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime_core.export import plan_extras
    from phoskintime_core.sbml_import import from_sbml

    s = Sys(JAX[family])
    plan = ex.make_plan(s, s.p, model_code=JAX[family])
    path = work / "model.xml"
    if sm.write_sbml(plan, s, path)["errors"]:
        raise ValueError("SBML errors")
    return plan, s, from_sbml(path, extras=plan_extras(plan))


def jax_case(family: str, work: Path, exe: Path) -> dict:
    from phoskintime_core.sbml_import import Unsupported

    rec: dict = {"case": f"jax:{family}", "checks": {}, "refusals": [], "load_failures": [],
                 "not_applicable": "parameters, x, observables: the recorded toy System has no PEtab problem"}
    try:
        plan, _, model = jax_model(family, work)
    except Unsupported as exc:
        rec.update(outcome="refused", refusals=[{"where": "model", "what": refusal("jax", exc.feature)}])
        return rec
    path = work / "model.json"
    path.write_text(json.dumps(model, allow_nan=False))
    got = probe(exe, "model", path)
    if "error" in got:
        core_error(rec, "jax", "model", got["error"])
    else:
        rec["checks"]["states"] = compare_names(got["states"], plan.state_map)
    rec["outcome"] = ("fail" if rec["load_failures"] or not all(c["equal"] for c in rec["checks"].values())
                      else "refused" if rec["refusals"] else "pass")
    return rec


def one(case: str, work: Path, exe: Path, stored: str) -> dict:
    kind, _, rest = case.partition(":")
    if kind == "simxml":
        return simxml_case(rest, work, exe)
    if kind == "jax":
        return jax_case(rest, work, exe)
    return order_case(case, work, exe, stored)


def all_cases() -> list[str]:
    cases = [f"data:{d}" for d in DATASETS]
    cases += [f"simxml:{f}" for f in FAMILIES]
    cases += [f"{k}:{f}" for k in ("v0_7_1", "pre_v29") for f in FAMILIES]
    cases += [f"likelihood:{f}/{m}" for f in FAMILIES for m in ("estimated", "fixed")]
    cases += [f"rows:{c}" for c in ROW_CASES]
    cases += [f"state_ref:{v}" for v in STATE_REF] + [f"jax:{f}" for f in JAX]
    return cases + ["multicondition:example"]


def child(script: str, case: str, work: Path, extra: list[str]) -> dict:
    """``case`` in a fresh process of ``script`` (``--_one``); its last stdout line is the record."""
    folder = work / "cases" / case.replace(":", "_").replace("/", "_")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMBA_CACHE_DIR=str(work / "numba"))
    env.pop("PHOSKINTIME_NETWORKMODEL_CONFIG", None)
    cp = subprocess.run([sys.executable, "-I", "-B", script, "--_one", case, str(folder), *extra], cwd=folder, env=env,
                        capture_output=True, text=True, timeout=7200)
    (folder / "log.txt").write_text(cp.stdout + "\n--- stderr ---\n" + cp.stderr)
    for line in reversed(cp.stdout.splitlines()):
        if line.startswith("@@"):
            return json.loads(line[2:])
    error = "harness failed" if case.startswith("data:") else "harness: " + (cp.stderr or cp.stdout)[-800:]
    return {"case": case, "outcome": "not run", "error": error}


def failure_record(case: str, exc: BaseException) -> dict:
    """A case that raised: ``not run``; on real data only the error's class is kept."""
    rec = {"case": case, "outcome": "not run", "error_class": type(exc).__name__}
    if not case.startswith("data:"):
        rec.update(error=f"{type(exc).__name__}: {exc}"[:600], trace=traceback.format_exc()[-1500:])
    return rec


def scrub(obj, work: Path, extra: tuple = ()):
    text = json.dumps(obj)
    for path, mark in (*extra, (str(work), "<work>"), (str(BASELINES), "<baselines>"),
                       (str(PKT), "<phoskintime-v074>"), (str(ROOT), "<repo>"), (str(Path.home()), "<local>")):
        text = text.replace(path, mark)
    text = re.sub(r"\b\w+\[[A-Za-z0-9_]+\](?=:)", "<parameter>", text)  # a parameter named in an error message
    return json.loads(text)


def command_line(values: dict) -> str:
    """The command as run, the values of the path options replaced by placeholders."""
    argv = list(sys.argv)
    for k, word in enumerate(argv):
        for flag, mark in values.items():
            if word == flag and k + 1 < len(argv):
                argv[k + 1] = mark
            elif word.startswith(flag + "="):
                argv[k] = f"{flag}={mark}"
    argv[0] = os.path.relpath(Path(argv[0]).resolve(), ROOT)
    return " ".join(["<ref-env-074>/bin/python", "-I", *(["-B"] if sys.flags.dont_write_bytecode else []), *argv])


def gate_status(verdicts: list[str]) -> str:
    """pass only if every verdict is pass; else fail if any is fail or refused; else not run."""
    if verdicts and all(v == "pass" for v in verdicts):
        return "pass"
    return "fail" if {"fail", "refused"} & set(verdicts) else "not run"


def refuse_partial_overwrite(partial: bool, out: str):
    results = (ROOT / "gates" / "results").resolve()
    if partial and results in Path(out).resolve().parents:
        raise SystemExit("a subset is not a gate result: pass --out outside gates/results")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "g2_order.json"))
    ap.add_argument("--stored", default="", help="folder of the stored problem JSONs (required for a gate result)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    partial = a.only is not None or not a.stored
    refuse_partial_overwrite(partial, a.out)
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    exe = build_probe(work)
    stored = str(Path(a.stored).resolve()) if a.stored else ""
    cases = [c for c in all_cases() if a.only is None or c in a.only]

    def run(case):
        rec = child(__file__, case, work, [str(exe), stored])
        print(f"{case:45} {rec['outcome']:8} {rec.get('error', '')[:300]}", flush=True)
        return rec

    with ThreadPoolExecutor(a.jobs) as pool:
        results = list(pool.map(run, cases))
    counts = {v: sum(r["outcome"] == v for r in results) for v in ("pass", "fail", "refused", "not run")}
    features: dict[str, int] = {}
    for r in results:
        for what in sorted({x["what"] for x in r.get("refusals", [])}):
            features[what] = features.get(what, 0) + 1
    status = "partial (not a gate result)" if partial else gate_status([r["outcome"] for r in results])
    out = {"gate": "G2 state / parameter / observable order", "status": status,
           "rule": "names and positions exactly equal to PhosKinTime's (ACCEPTANCE.md G2); pass only if every case "
                   "passes, refused is not a pass",
           "command": command_line({"--work": "<work>", "--stored": "<problems>", "--out": "<out>"}),
           "reference": {"phoskintime": "v0.7.4 (aed9450)"},
           "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                    text=True).stdout.strip(),
           "counts": counts, "refused_by_feature (cases)": features,
           "summary": {r["case"]: r["outcome"] for r in results}, "results": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    extra = ((stored, "<problems>"),) if stored else ()
    Path(a.out).write_text(json.dumps(scrub(out, work, extra), indent=1) + "\n")
    print("G2 order:", status, counts)
    return 0 if status == "pass" else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_one":
        case_, folder_, exe_, stored_ = sys.argv[2:6]
        try:
            record = one(case_, Path(folder_), Path(exe_), stored_)
        except (SystemExit, Exception) as exc:  # noqa: BLE001
            record = failure_record(case_, exc)
        print("@@" + json.dumps(record))
        sys.exit(0)
    sys.exit(main())
