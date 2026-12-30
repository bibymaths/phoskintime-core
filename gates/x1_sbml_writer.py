"""ACCEPTANCE R, X1 (SBML writer): libSBML validity and libroadrunner trajectories of the written files.

    PKT_SBML_TEST_SUITE=<suite>/semantic PKT_SBML_EXPORTS=<folder of *.core.json> PKT_SBML_WRITE_DIR=<dir> \
        cargo test -p pkt-sbml --release --test write -- --include-ignored
    .ref-env-074/bin/python -I gates/x1_sbml_writer.py <dir> --out <results.json> --dump <l2_dump> --runner <pktcore-run>

``<dir>`` is searched for ``manifest.tsv`` files (name, written file, source file), as the Rust test writes them.

- validity: libSBML's consistency checks, every category except units; 0 errors on every written file;
- N: libroadrunner trajectories of the written file equal those of the source SBML at the G1 rule
  (|w - s| <= 1e-6 max|s| + 1e-10, per variable). An SBML Test Suite case is compared on the variables its
  settings file lists (``variables:``), as the suite judges it; a listed variable that one of the two files does not
  have is a failure. Whether the other ids both files share agree too is recorded (``extra_agree``), as information
  only. Gate exports and fixtures are compared on every species, parameter and compartment of the written file whose
  id the source has too, constants included (a kinetic law's local parameter has another name in the written file
  and is not compared). The writer's species are amounts holding the model's state, so a
  concentration species of the source is compared as ``[id]``. Times: the Test Suite case's settings; else 100 steps to the last
  breakpoint of the piecewise inputs, or to 10.

A source with a ``steady_state`` start (``model.core.json`` beside it) holds PhosKinTime's simulated rest point; the
Newton half of ``simulation+newton`` is applied to it first (``polished``), as G1's reference is computed.

A Test Suite case whose ``testTags`` (``<case>-model.m``) include ``RandomEventExecution`` is ``not_run``, the tag
as the reason (ACCEPTANCE R-X1, DECISIONS_PENDING 35): stochastic by the SBML specification, never a pass.

A source that libroadrunner cannot run is ``reference_failed`` (not compared, not a pass). For an SBML Test Suite case
(ACCEPTANCE R-X1, DECISIONS_PENDING 36) the written file, read back (``--dump``, the ``l2_dump`` example) and run in the
core engine (``--runner``, ``pktcore-run``), is compared against the suite's expected results at the case's tolerances
instead: ``suite_pass`` / ``suite_fail``, as ``sbml_reader.py`` judges them.
libSBML and libroadrunner are test-only references.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RTOL, ATOL = 1e-6, 1e-10
#: integrator tolerances of both simulations
SOLVER = (1e-12, 1e-16)


def check(path: str) -> list[str]:
    import libsbml

    doc = libsbml.readSBMLFromFile(path)
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, False)
    errors = [doc.getError(i) for i in range(doc.getNumErrors())]
    doc.checkConsistency()
    errors += [doc.getError(i) for i in range(doc.getNumErrors())]
    out = {f"{e.getErrorId()} [{e.getCategoryAsString()}] {e.getMessage().strip()[-300:]}"
           for e in errors
           if e.getSeverity() >= libsbml.LIBSBML_SEV_ERROR and e.getCategory() != libsbml.LIBSBML_CAT_UNITS_CONSISTENCY}
    return sorted(out)


def case_settings(source: Path) -> dict[str, str] | None:
    """A Test Suite case's settings file beside the source; None for any other source."""
    settings = source.with_name(source.name.split("-sbml-")[0] + "-settings.txt")
    if "-sbml-" in source.name and settings.exists():
        return dict(line.split(":", 1) for line in settings.read_text().splitlines() if ":" in line)
    return None


STOCHASTIC_TAG = "RandomEventExecution"


def stochastic(source: Path) -> bool:
    """A Test Suite case tagged ``RandomEventExecution`` in its model file (every Test Suite case has one)."""
    if case_settings(source) is None:
        return False
    text = source.with_name(source.name.split("-sbml-")[0] + "-model.m").read_text(encoding="utf-8")
    tags = next((line.split(":", 1)[1] for line in text.splitlines() if line.startswith("testTags:")), "")
    return STOCHASTIC_TAG in [t.strip() for t in tags.split(",")]


def times(source: Path, written_model) -> tuple[float, float, int]:
    kv = case_settings(source)
    if kv is not None:
        start = float(kv["start"])
        return start, start + float(kv["duration"]), int(kv["steps"])
    core = source.with_name("model.core.json")
    knots = json.loads(core.read_text())["breakpoints"] if core.exists() else []
    return 0.0, max([k for k in knots if k > 0], default=10.0), 100


def polished(source: Path) -> tuple[str, dict] | None:
    """The source SBML with its initial amounts after PhosKinTime's Newton polish (the second half of
    ``simulation+newton``; the keep conditions of ``SbmlModel._polish``), and what the polish did; None for a source
    without a steady-state start."""
    core = source.with_name("model.core.json")
    spec = json.loads(core.read_text()).get("steady_state") if core.exists() else None
    if not spec:
        return None
    import libsbml
    import numpy as np
    import roadrunner
    from phoskintime.networkmodel.sim import steady as S
    from scipy.linalg import null_space

    t_hold, tol = float(spec["t_hold"]), float(spec["tol"])
    text = source.read_text(encoding="utf-8")
    roadrunner.Logger.setLevel(roadrunner.Logger.LOG_FATAL)
    rr = roadrunner.RoadRunner(S.frozen_time_sbml(text))
    rr.model[S.T_HOLD] = t_hold
    rr.model.setTime(t_hold)
    ids = list(rr.model.getFloatingSpeciesIds())
    order = np.arange(len(ids))
    F = S.rates_function(rr, order)
    y = np.asarray(rr.model.getFloatingSpeciesAmounts(), dtype=float)
    # the conservation laws are the left null space of the reactions' stoichiometry
    N = np.asarray(rr.getFullStoichiometryMatrix(), dtype=float)
    N = N[[list(rr.getFullStoichiometryMatrix().rownames).index(i) for i in ids]]
    G = null_space(N.T).T
    Z = null_space(G) if G.size else None
    before = S.max_abs(F(y))
    pol = S.newton_polish(F, y, Z, tol=tol, deadline=S.Deadline(600.0))
    yp = pol["y"]
    drift = float(np.max(np.abs(G @ (yp - y)), initial=0.0)) if G.size else 0.0
    scale = float(np.max(np.abs(G @ y), initial=1.0)) if G.size else 1.0
    kept = bool(pol["max_abs_rate"] < before and float(np.min(yp, initial=0.0)) >= -tol
                and drift <= 1e-9 * max(1.0, scale))
    info = {"kept": kept, "max_abs_rate_before": before, "max_abs_rate_after": pol["max_abs_rate"], "laws": len(G)}
    if not kept:
        return text, info
    doc = libsbml.readSBMLFromString(text)
    model = doc.getModel()
    for sid, value in zip(ids, yp):
        sp = model.getSpecies(sid)
        if not sp.isSetInitialAmount() or model.getInitialAssignment(sid) is not None:
            raise RuntimeError(f"species {sid}: the source's initial value is not an initial amount")
        sp.setInitialAmount(float(value))
    return libsbml.writeSBMLToString(doc), info


def simulate(path: str, selections: list[str], grid: tuple[float, float, int]):
    import numpy as np
    import roadrunner

    roadrunner.Logger.setLevel(roadrunner.Logger.LOG_FATAL)
    rr = roadrunner.RoadRunner(path)
    rr.integrator.relative_tolerance, rr.integrator.absolute_tolerance = SOLVER
    rr.integrator.maximum_num_steps = 1_000_000
    rr.integrator.variable_step_size = False
    start, end, steps = grid
    rr.timeCourseSelections = ["time", *selections]
    return np.array(rr.simulate(start, end, steps + 1))


def against_suite(written: str, source: str, names: list[str], grid, dump: str, runner: str, refusal: str) -> dict:
    """``sbml_reader.against_suite`` for the core model read from the written file."""
    import importlib.util

    import libsbml

    spec = importlib.util.spec_from_file_location("sbml_reader", Path(__file__).with_name("sbml_reader.py"))
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    with tempfile.TemporaryDirectory(prefix="x1_suite_") as tmp:
        (Path(tmp) / "files.list").write_text(written + "\n")
        subprocess.run([dump, str(Path(tmp) / "files.list"), tmp], check=True, capture_output=True, timeout=600)
        core_file = Path(tmp) / "0.core.json"
        if not core_file.is_file():
            return {"n": "suite_fail", "n_error": "the written file is not read back"}
        core = json.loads(core_file.read_text())
        return reader.against_suite(core, str(core_file), source, libsbml.readSBMLFromFile(source).getModel(),
                                    case_settings(Path(source)), names, grid, runner, refusal)


def read_flat(path: str):
    """The libSBML document of ``path``; of a model that requires comp, its flat form, whose ids the core and
    libroadrunner use."""
    import libsbml

    document = libsbml.readSBMLFromFile(path)
    if document.getPlugin("comp") is not None and document.getPackageRequired("comp"):
        props = libsbml.ConversionProperties()
        props.addOption("flatten comp", True)
        props.addOption("performValidation", False)
        document.convert(props)
    return document


def compare(written: str, source: str, dump: str, runner: str) -> dict:
    import libsbml
    import numpy as np

    wdoc, sdoc = libsbml.readSBMLFromFile(written), read_flat(source)
    wm, sm = wdoc.getModel(), sdoc.getModel()
    names = [s.getId() for s in wm.getListOfSpecies()]
    names += [p.getId() for p in wm.getListOfParameters()]
    names += [c.getId() for c in wm.getListOfCompartments()]
    shared = [sm.getSpecies(n) or sm.getParameter(n) or sm.getCompartment(n) for n in names]
    names = [n for n, other in zip(names, shared) if other is not None]
    # a Test Suite case: the verdict is on its listed variables (a reaction's id is its rate), the rest is recorded
    kv = case_settings(Path(source))
    listed = None if kv is None else [v.strip() for v in kv.get("variables", "").split(",") if v.strip()]
    if listed is not None:
        def has(model, n):
            return any(get(n) is not None for get in (model.getSpecies, model.getParameter, model.getCompartment,
                                                      model.getReaction))
        missing = [n for n in listed if not (has(wm, n) and has(sm, n))]
        if missing or not listed:
            return {"n": "fail", "n_error": f"listed variables not in both files: {missing or 'none listed'}"}
        names += [n for n in listed if n not in names]
    if not names:
        return {"n": "nothing_to_compare"}
    source_sel = []
    for n in names:
        sp = sm.getSpecies(n)
        source_sel.append(f"[{n}]" if sp is not None and not sp.getHasOnlySubstanceUnits() else n)
    grid = times(Path(source), wm)
    polish = {}
    try:
        newton = polished(Path(source))
        if newton is not None:
            polish = {"polished": newton[1]}
        s = simulate(source if newton is None else newton[0], source_sel, grid)
    except Exception as e:  # noqa: BLE001 - recorded
        if listed is None:
            return {"n": "reference_failed", "n_error": str(e)[:300]}
        return against_suite(written, source, listed, grid, dump, runner, str(e))
    try:
        w = simulate(written, names, grid)
    except Exception as e:  # noqa: BLE001 - a failure of the written file
        return {"n": "fail", "n_error": f"written file not simulated: {str(e)[:300]}"}
    worst, bad, extra = 0.0, [], []
    for k, n in enumerate(names, start=1):
        a, b = w[:, k], s[:, k]
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        finite = np.abs(b[np.isfinite(b)])
        limit = RTOL * (finite.max() if finite.size else 0.0) + ATOL
        with np.errstate(invalid="ignore"):
            diff = np.where(same, 0.0, np.abs(a - b))
        judged = listed is None or n in listed
        if not np.all(diff <= limit):
            (bad if judged else extra).append(f"{n}: max diff {np.nanmax(diff):.3g} (limit {limit:.3g})")
        elif judged:
            worst = max(worst, float(diff.max() / limit))
    info = dict(polish)
    if listed is not None:
        info = {**polish, "listed": len(listed), "extra": len(names) - len(listed), "extra_agree": not extra}
        if extra:
            info["extra_differ"] = extra[:4]
    if bad:
        return {"n": "fail", "n_error": "; ".join(bad[:4]), "n_bad": len(bad), "variables": len(names), **info}
    return {"n": "pass", "n_worst": worst, "variables": len(names), **info}


def one(written: str, source: str, dump: str, runner: str) -> dict:
    rec = {"errors": check(written)}
    if not Path(source).exists() or Path(source).suffix != ".xml":
        rec["n"] = "no_source"
    elif stochastic(Path(source)):
        rec.update(n="not_run", n_reason=f"test tag {STOCHASTIC_TAG}")
    else:
        rec.update(compare(written, source, dump, runner))
    return rec


def run(job: tuple[str, str, str, str], dump: str, runner: str) -> dict:
    part, name, written, source = job
    rec = {"part": part, "name": name, "written": written, "source": source}
    try:
        r = subprocess.run([sys.executable, "-I", __file__, "--one", written, source, dump, runner], capture_output=True, text=True,
                           timeout=1800)
        rec.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except (IndexError, json.JSONDecodeError, subprocess.TimeoutExpired) as e:
        rec.update(errors=None, n="fail", n_error=f"check process failed: {type(e).__name__}")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--dump", required=True, help="the l2_dump example binary of pkt-sbml")
    ap.add_argument("--runner", required=True, help="pktcore-run")
    args = ap.parse_args(argv)
    jobs = []
    for manifest in sorted(Path(args.dir).rglob("manifest.tsv")):
        for line in manifest.read_text().splitlines():
            jobs.append((manifest.parent.name, *line.split("\t")))
    if not jobs:
        print("no written files")
        return 1
    with ThreadPoolExecutor(args.jobs) as pool:
        out = list(pool.map(lambda j: run(j, args.dump, args.runner), jobs))
    summary = {}
    for part in sorted({r["part"] for r in out}):
        rs = [r for r in out if r["part"] == part]
        n = {}
        for r in rs:
            n[r["n"]] = n.get(r["n"], 0) + 1
        summary[part] = {"files": len(rs), "files_with_libsbml_errors": sum(r["errors"] != [] for r in rs), "n": n}
        if "not_run" in n:
            summary[part]["not_run"] = {r["name"]: r.get("n_reason", r.get("n_error", "")) for r in rs if r["n"] == "not_run"}
        if any("extra_agree" in r for r in rs):
            summary[part]["extra_ids_differ_information_only"] = [r["name"] for r in rs if r.get("extra_agree") is False]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rule": {"rtol": RTOL, "atol": ATOL}, "summary": summary, "results": out},
                                         indent=1) + "\n")
    for r in out:
        if r["errors"] != []:
            print(f"INVALID {r['part']}/{r['name']}: {(r['errors'] or ['check failed'])[0][:200]}")
        if r["n"] in ("fail", "reference_failed", "suite_fail"):
            print(f"{r['n'].upper()} {r['part']}/{r['name']}: {r.get('n_error', '')[:200]}")
    print(json.dumps(summary))
    ok = all(r["errors"] == [] and r["n"] not in ("fail", "suite_fail") for r in out)
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        print(json.dumps(one(*sys.argv[2:6])))
        sys.exit(0)
    sys.exit(main())
