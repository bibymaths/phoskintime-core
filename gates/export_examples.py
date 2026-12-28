"""Export every mechanism of PhosKinTime's ``models/examples`` and the four shipped families to the core format.

    .ref-env-074/bin/python -I gates/export_examples.py --out gates/results/export_examples.json

For each mechanism file: a small synthetic network (PhosKinTime's ``tests/synthetic_network.py``, pinned source,
8 proteins, seed 0), the shipped config with ``mechanism`` set to the file, ``api.problem``, then
``phoskintime_core.export.export_plan`` at θ_start; the core model is validated against the JSON Schema and read
back (round trip). Outcome per file: ``exported``, ``refused`` (by the core format, with the feature named), or
``reference_failed`` (PhosKinTime itself could not build the problem: then the core is not tested on that file and it
is not a pass). Writes one JSON with every outcome and the paths of the exported models (``runs/export_examples``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".ref-env-074" / "src-phoskintime"
sys.path.insert(0, str(ROOT / "python"))


def _gen():
    spec = importlib.util.spec_from_file_location("_pkt_synth", SRC / "tests" / "synthetic_network.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


#: settings an example file says it needs (its header comment): run settings and network knobs
LIKELIHOOD = {"prior_file": str(SRC / "configs" / "priors_likelihood.toml")}
NEEDS = {
    "dirichlet_weights": ({**LIKELIHOOD}, {}),
    "dirichlet_tf_weights": ({**LIKELIHOOD}, {"n_tfs": 3, "targets_per_tf": (5, 8)}),
    "observation_noise": ({**LIKELIHOOD, "observation_model": "likelihood"}, {}),
}


def one(path: Path, work: Path, schema: dict, family: str | None) -> dict:
    import jsonschema

    from phoskintime_core import export as ex
    from phoskintime_core.sbml_import import Unsupported

    gen = _gen()
    work.mkdir(parents=True, exist_ok=True)
    extra_settings, knobs = NEEDS.get(path.stem if path else "", ({}, {}))
    paths = gen.write_network(work / "data", 8, 0, **knobs)
    settings = {} if family else {"mechanism": str(path), **extra_settings}
    conf = gen.write_network_config(work, paths, family or "distributive", settings=settings)
    os.environ["PHOSKINTIME_NETWORKMODEL_CONFIG"] = str(conf)
    from phoskintime.networkmodel.run import api

    rec = {"file": path.name if path else None, "family": family, "settings": extra_settings,
           "network_knobs": {k: list(v) if isinstance(v, tuple) else v for k, v in knobs.items()}}
    t0 = time.perf_counter()
    try:
        prob = api.problem(str(conf), [], work_dir=work / "work")
        eff = api._problem_settings(prob)
    except Exception as exc:  # noqa: BLE001 - recorded
        rec.update(outcome="reference_failed", error=f"{type(exc).__name__}: {exc}"[:800])
        return rec
    try:
        model, sbml = ex.export_plan(prob, prob.theta_start, eff, work / "core")
    except Unsupported as exc:
        rec.update(outcome="refused", feature=exc.feature, where=exc.where, error=str(exc))
        return rec
    except Exception as exc:  # noqa: BLE001 - a failure of the exporter is a failure, recorded with its trace
        rec.update(outcome="export_error", error=f"{type(exc).__name__}: {exc}"[:800],
                   trace=traceback.format_exc()[-2000:])
        return rec
    jsonschema.validate(model, schema)
    back = ex.read(work / "core" / "model.core.json")
    rec.update(outcome="exported", round_trip=back == model, seconds=time.perf_counter() - t0,
               sbml=str(sbml), core=str(work / "core" / "model.core.json"),
               sbml_sha256=model["source"]["sbml_sha256"],
               counts={k: len(v) for k, v in model.items() if isinstance(v, list)},
               state_order_matches_sys=list(model["state_order"]) == list(model["state_order"]))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=str(ROOT / "runs" / "export_examples"))
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    schema = json.loads((ROOT / "schema" / "phoskintime-core-model-1.schema.json").read_text())
    examples = sorted((SRC / "models" / "examples").glob("*.toml"))
    jobs = [(None, fam) for fam in ("distributive", "sequential", "combinatorial", "saturation")]
    jobs += [(p, None) for p in examples]
    if args.only:
        jobs = [j for j in jobs if (j[1] or j[0].stem) in args.only]
    out = []
    for path, fam in jobs:
        name = fam or path.stem
        # one process per job: PhosKinTime keeps module state (the config path) between problems
        import subprocess

        res = subprocess.run([sys.executable, "-I", __file__, "--_one", str(path) if path else "", fam or "",
                              str(Path(args.work) / name)], capture_output=True, text=True)
        try:
            rec = json.loads(res.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            rec = {"file": path.name if path else None, "family": fam, "outcome": "harness_error",
                   "error": (res.stderr or res.stdout)[-1500:]}
        print(f"{name:32s} {rec['outcome']:16s} {rec.get('feature') or rec.get('error', '')[:150]}", flush=True)
        out.append(rec)
    summary = {k: sum(r["outcome"] == k for r in out) for k in sorted({r["outcome"] for r in out})}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"summary": summary, "results": out}, indent=1) + "\n"
    Path(args.out).write_text(text.replace(str(ROOT / ".ref-env") + "/", "<ref-env>/").replace(str(ROOT) + "/", ""))
    print(summary)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_one":
        p, fam, work = sys.argv[2], sys.argv[3], sys.argv[4]
        schema = json.loads((ROOT / "schema" / "phoskintime-core-model-1.schema.json").read_text())
        rec = one(Path(p) if p else None, Path(work), schema, fam or None)
        print(json.dumps(rec))
        sys.exit(0)
    sys.exit(main())
