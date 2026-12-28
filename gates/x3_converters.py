"""ACCEPTANCE X3 (converters): the core's SBML converters (``pkt_sbml::convert``) against libSBML 5.22's, per
converter and document.

    CARGO_TARGET_DIR=<target> .ref-env-074/bin/python -I gates/x3_converters.py --work <folder> \
        [--sets suite,fixtures,petab,libsbml-conversion,libsbml-packages] [--converters a,b] [--jobs N] \
        [--out gates/results/x3_converters.json]

Documents (read in place, never copied): every SBML Test Suite 3.5.0 file of every level/version
(``PKT_SBML_TEST_SUITE``, the ``semantic`` folder), the committed invented fixtures, the PEtab benchmark
collection's models, libSBML's converter test files (``src/sbml/conversion/test/test-data``) and libSBML's package
test files (fbc, layout, render, comp, distrib test data). Converted documents go to ``--work`` (outside git).

Per converter and document, the core's conversion and libSBML's (``SBMLDocument.convert`` with the same
properties, after ``clearLog`` as libsbml-utils.js does) are compared:

- both refuse: ``refused both`` (same reason class if the core's refusal is libSBML's return code);
- one refuses: ``differing``, cause = the refusal (the core's refusal class, or libSBML's return code);
- both convert: E, model converters (expandFunctionDefinitions, expandInitialAssignments, promoteLocalParameters,
  sortRules, replaceReactions, replaceRateOf, renameSIds, units, inferUnits): the core models (``from_sbml``, the
  core's reader) of both outputs equal as canonical JSON (keys sorted, ``source`` dropped, numbers as f64, n-ary
  sums and products flattened in both: libSBML writes ``a*(b*c)`` as one product, a representation difference
  judged after canonicalisation). If not, but equal with
  every number rounded to 15 significant digits: ``differing``, cause "libSBML writes doubles with 15 significant
  digits". Where the core's reader takes neither output, the outputs are compared as for document converters.
  Document converters (stripPackage, comp flattening, distrib, fbc, COBRA, layout): canonical XML equality
  (element and attribute namespaces resolved, prefixes dropped, attributes sorted, whitespace-only text dropped,
  text trimmed, comments dropped, numbers compared as f64, MathML n-ary sums and products flattened in both);
  ``equal`` if equal so; else, if equal with numbers rounded to 15 significant digits, ``differing`` with cause
  "libSBML writes 15 digits"; else equal after the core's output is read and written once
  by libSBML (``equal after libSBML serialisation``: e.g. default attributes libSBML writes), else ``differing``.
  A difference libSBML shows that is not confirmed upstream (maintainer reply or merged fix) is ``differing``
  with cause "differing (unconfirmed libSBML difference)" and its reproducer (``UNCONFIRMED``).
- E: libSBML's ``checkConsistency`` (every category) on both outputs: error counts.
- N (Test Suite, model converters that keep the mathematics, both converted and changed): libroadrunner on both
  outputs against the core's own trajectories of the source (``pktcore-run``, KenCarp5) at G1's rule on the case's
  listed variables; where the core cannot run the source, against libroadrunner on the source. Converters that
  change values by design (replaceRateOf: rateOf becomes NaN; units: SI scaling) compare the two outputs with each
  other in libroadrunner instead.

Result: per converter, counts (equal / differing by cause / refused both / one refused by class / not run) and
document ids of the differences; no paths, no model content.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get("PKT_MAIN_CHECKOUT", "/home/abhinav/Documents/phoskintime-core"))
SUITE = Path(os.environ.get("PKT_SBML_TEST_SUITE", "/tmp/claude-1009/s/153170630750/scratchpad/ts/x/semantic"))
LIBSBML = MAIN / "data/references/libsbml/src/sbml"
PETAB = MAIN / "data/benchmarks/petab-benchmark-problems/problems"
FIXTURES = ROOT / "crates/pkt-sbml/tests/fixtures"

_spec = importlib.util.spec_from_file_location("x1", ROOT / "gates" / "x1_sbml_writer.py")
x1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(x1)
_spec = importlib.util.spec_from_file_location("levels", ROOT / "gates" / "sbml_writer_levels.py")
levels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(levels)

MODEL_CONVERTERS = ["expandFunctionDefinitions", "expandInitialAssignments", "promoteLocalParameters", "sortRules",
                    "replaceReactions", "replaceRateOf", "renameSIds", "units", "inferUnits"]
DOCUMENT_CONVERTERS = ["stripPackage", "flatten comp", "convert distrib to annotations", "convert fbc v1 to fbc v2",
                       "convert fbc v2 to fbc v1", "convert cobra", "convert fbc to cobra", "convert layout"]
# the mathematics stays: trajectories against the source's
KEEPS_MATH = {"expandFunctionDefinitions", "expandInitialAssignments", "promoteLocalParameters", "sortRules",
              "replaceReactions", "renameSIds", "inferUnits"}
# values change by design: the two outputs against each other
CHANGES_VALUES = {"replaceRateOf", "units"}

PACKAGE_RE = re.compile(r'xmlns:(\w+)="(http://www\.sbml\.org/sbml/level3/version\d/(\w+)/version(\d))"')


def documents(sets: list[str]) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if "suite" in sets:
        for p in sorted(SUITE.glob("*/*-sbml-l*v*.xml")):
            out.append((f"suite:{p.stem.replace('-sbml-', '-')}", str(p)))
    if "fixtures" in sets:
        for p in sorted(FIXTURES.glob("*.xml")) + sorted((FIXTURES / "validate").glob("*.xml")):
            out.append((f"fixture:{p.relative_to(FIXTURES).with_suffix('')}", str(p)))
    if "petab" in sets:
        for p in sorted(PETAB.rglob("*.xml")):
            if "<sbml" in p.read_text(errors="replace")[:4000]:
                out.append((f"petab:{p.relative_to(PETAB).with_suffix('')}", str(p)))
    if "libsbml-conversion" in sets:
        for p in sorted((LIBSBML / "conversion/test/test-data").glob("*.xml")):
            out.append((f"libsbml-conversion:{p.stem}", str(p)))
    if "libsbml-packages" in sets:
        for pkg in ["fbc", "layout", "render", "comp", "distrib"]:
            for p in sorted((LIBSBML / "packages" / pkg).rglob("test-data/**/*.xml")):
                out.append((f"libsbml-{pkg}:{p.relative_to(LIBSBML / 'packages' / pkg).with_suffix('')}", str(p)))
    return out


def first_ids(text: str) -> list[str]:
    """Up to two ids to rename: the first species and the first parameter of the document."""
    out = []
    for tag in ("species", "parameter"):
        m = re.search(rf'<{tag}\b[^>]*?\sid="([A-Za-z_][A-Za-z0-9_]*)"', text)
        if m and m[1] not in out:
            out.append(m[1])
    return out


def jobs_of(doc_id: str, path: str, converters: list[str]) -> list[dict]:
    """The conversions of one document: (converter, options) for the converters that apply to it."""
    text = Path(path).read_text(errors="replace")
    head = text[:20000]
    pkgs = {m[3]: (m[1], int(m[4])) for m in PACKAGE_RE.finditer(head)}
    level = re.search(r'<sbml\b[^>]*\slevel="(\d)"', head)
    level = int(level[1]) if level else 0
    out = []

    def add(conv: str, options: dict):
        if conv in converters:
            out.append({"doc": doc_id, "path": path, "converter": conv, "options": options})

    for conv in ["expandFunctionDefinitions", "expandInitialAssignments", "promoteLocalParameters", "sortRules",
                 "replaceReactions", "units", "inferUnits"]:
        add(conv, {conv: "true"})
    add("replaceRateOf", {"replaceRateOf": "true"})
    if "FD" in doc_id or "rateOf" in text and "functionDefinition" in text:
        add("replaceRateOf", {"replaceRateOf": "true", "toFunction": "false"})
    ids = first_ids(text)
    if ids:
        add("renameSIds", {"renameSIds": "true", "currentIds": ",".join(ids),
                           "newIds": ",".join(f"{i}_renamed" for i in ids)})
    for name in pkgs:
        add("stripPackage", {"stripPackage": "true", "package": name})
    if "comp" in pkgs:
        add("flatten comp", {"flatten comp": "true", "basePath": str(Path(path).parent)})
    if "distrib" in pkgs:
        add("convert distrib to annotations", {"convert distrib to annotations": "true"})
    if "fbc" in pkgs:
        if pkgs["fbc"][1] == 1:
            add("convert fbc v1 to fbc v2", {"convert fbc v1 to fbc v2": "true"})
        else:
            add("convert fbc v2 to fbc v1", {"convert fbc v2 to fbc v1": "true"})
        add("convert fbc to cobra", {"convert fbc to cobra": "true"})
    if level == 2 and ("FLUX_VALUE" in text or "LOWER_BOUND" in text or "GENE_ASSOCIATION" in text):
        add("convert cobra", {"convert cobra": "true"})
    if "layout" in pkgs:
        add("convert layout", {"convert layout": "true", "targetNamespaces": {"level": 2, "version": 4}})
    elif level == 2 and "listOfLayouts" in text:
        add("convert layout", {"convert layout": "true", "targetNamespaces": {"level": 3, "version": 1}})
    return out


def job_key(job: dict) -> str:
    return hashlib.sha256(json.dumps([job["doc"], job["converter"], job["options"]], sort_keys=True).encode()).hexdigest()[:20]


# ---------------------------------------------------------------------------------------------------- libSBML side

def lib_errors(text_or_doc) -> list[int]:
    """libSBML's error ids (severity error or fatal) on a document, every consistency category on."""
    import libsbml

    doc = libsbml.readSBMLFromString(text_or_doc) if isinstance(text_or_doc, str) else text_or_doc
    for cat in (libsbml.LIBSBML_CAT_GENERAL_CONSISTENCY, libsbml.LIBSBML_CAT_IDENTIFIER_CONSISTENCY,
                libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, libsbml.LIBSBML_CAT_MATHML_CONSISTENCY,
                libsbml.LIBSBML_CAT_SBO_CONSISTENCY, libsbml.LIBSBML_CAT_OVERDETERMINED_MODEL,
                libsbml.LIBSBML_CAT_MODELING_PRACTICE):
        doc.setConsistencyChecks(cat, True)
    doc.checkConsistency()
    return sorted({doc.getError(i).getErrorId() for i in range(doc.getNumErrors())
                   if doc.getError(i).getSeverity() >= libsbml.LIBSBML_SEV_ERROR})


def lib_convert(job: dict, work: Path) -> dict:
    import libsbml

    # read from the file, so that comp's external model definitions resolve against the document's folder
    doc = libsbml.readSBMLFromFile(job["path"])
    doc.getErrorLog().clearLog()
    props = libsbml.ConversionProperties()
    for k, v in job["options"].items():
        if k == "targetNamespaces":
            props.setTargetNamespaces(libsbml.SBMLNamespaces(v["level"], v["version"]))
        else:
            props.addOption(k, str(v))
    code = doc.convert(props)
    key = job_key(job)
    out = {"key": key, "code": code}
    if code == libsbml.LIBSBML_OPERATION_SUCCESS:
        written = libsbml.writeSBMLToString(doc)
        (work / "lib" / f"{key}.xml").write_text(written)
        out["errors"] = lib_errors(written)
        core_out = work / "core" / f"{key}.xml"
        if core_out.exists():
            core_text = core_out.read_text()
            out["core_errors"] = lib_errors(core_text)
            # the core's output as libSBML writes it
            (work / "core" / f"{key}.lib.xml").write_text(libsbml.writeSBMLToString(libsbml.readSBMLFromString(core_text)))
    else:
        core_out = work / "core" / f"{key}.xml"
        if core_out.exists():
            out["core_errors"] = lib_errors(core_out.read_text())
    return out


def lib_worker() -> int:
    work = Path(sys.argv[2])
    for line in sys.stdin:
        job = json.loads(line)
        try:
            r = lib_convert(job, work)
        except Exception as e:  # noqa: BLE001 - recorded, never a pass
            r = {"key": job_key(job), "code": "reference_failed", "message": type(e).__name__}
        print(json.dumps(r), flush=True)
    return 0


def run_lib(jobs: list[dict], work: Path, n: int) -> dict[str, dict]:
    chunks = [jobs[i::n] for i in range(n)]

    def one(chunk):
        out, pending = [], list(chunk)
        while pending:
            r = subprocess.run([sys.executable, "-I", __file__, "--lib-worker", str(work)],
                               input="".join(json.dumps(j) + "\n" for j in pending), capture_output=True, text=True,
                               timeout=36000)
            done = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
            out += done
            if len(done) < len(pending):  # libSBML crashed on the next job
                out.append({"key": job_key(pending[len(done)]), "code": "reference_failed", "message": "crash"})
                pending = pending[len(done) + 1:]
            else:
                pending = []
        return out

    with ThreadPoolExecutor(n) as pool:
        return {r["key"]: r for rs in pool.map(one, chunks) for r in rs}


# ------------------------------------------------------------------------------------------------------- core side

def run_core(binary: str, lines: list[str], n: int) -> list[dict]:
    chunks = [lines[i::n] for i in range(n)]

    def one(chunk):
        r = subprocess.run([binary], input="".join(x + "\n" for x in chunk), capture_output=True, text=True,
                           timeout=36000)
        return [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]

    with ThreadPoolExecutor(n) as pool:
        return [r for rs in pool.map(one, chunks) for r in rs]


# ----------------------------------------------------------------------------------------------------- comparisons

def flat(j):
    """n-ary sums and products flattened: ['+', a, ['+', b, c]] -> ['+', a, b, c] (libSBML writes them flat)."""
    if isinstance(j, dict):
        return {k: flat(v) for k, v in j.items()}
    if isinstance(j, list):
        if j and j[0] in ("+", "*"):
            out = [j[0]]
            for x in j[1:]:
                x = flat(x)
                out += x[1:] if isinstance(x, list) and x and x[0] == j[0] else [x]
            return out
        return [flat(v) for v in j]
    return j


def canonical_json(j):
    """A core model as compared: keys sorted, ``source`` dropped, sums and products flattened (numbers are f64)."""
    def walk(j):
        if isinstance(j, dict):
            return {k: walk(v) for k, v in sorted(j.items()) if k != "source"}
        if isinstance(j, list):
            return [walk(v) for v in j]
        return j
    return flat(walk(j))


def rounded(j):
    if isinstance(j, dict):
        return {k: rounded(v) for k, v in j.items()}
    if isinstance(j, list):
        return [rounded(v) for v in j]
    if isinstance(j, float):
        return float(f"{j:.15g}")
    return j


def close(a, b) -> bool:
    """Equal but for numbers within 4 ulp of each other."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or abs(a - b) <= 4 * 2.220446049250313e-16 * max(abs(a), abs(b))
    return a == b


MATHML = "{http://www.w3.org/1998/Math/MathML}"


def number(text: str, digits: int | None):
    """A number's text as compared: its f64 value (``digits``: rounded to that many significant digits)."""
    try:
        v = float(text)
    except ValueError:
        return text
    if v != v:
        return "NaN"
    return repr(float(f"{v:.{digits}g}") if digits else v)


def canonical_xml(path: Path, digits: int | None = None):
    """The document as a comparable tree: namespaces resolved, prefixes dropped, attributes sorted, whitespace-only
    text dropped, text trimmed, comments dropped, numbers (attribute values, text) compared as f64, MathML n-ary
    sums and products flattened (``<apply><plus/>a<apply><plus/>b c</apply></apply>`` as ``a + b + c``)."""
    from lxml import etree

    def walk(e):
        if not isinstance(e.tag, str):
            return None
        kids = [k for k in (walk(c) for c in e) if k is not None]
        if e.tag == MATHML + "apply" and kids and kids[0][0] in (MATHML + "plus", MATHML + "times"):
            op, merged = kids[0], [kids[0]]
            for k in kids[1:]:
                if k[0] == MATHML + "apply" and k[1] == () and k[3] and k[3][0] == op:
                    merged += list(k[3][1:])
                else:
                    merged.append(k)
            kids = merged
        text = number((e.text or "").strip(), digits)
        tails = [(c.tail or "").strip() for c in e]
        attrs = tuple(sorted((k, number(v, digits)) for k, v in e.attrib.items()))
        return (e.tag, attrs, text, tuple(kids), tuple(t for t in tails if t))

    parser = etree.XMLParser(remove_comments=True, resolve_entities=False, huge_tree=True)
    return walk(etree.parse(str(path), parser).getroot())


# differences libSBML shows that are not confirmed upstream (no maintainer reply, no merged fix): reported as
# "differing (unconfirmed)" with the reproducer, never as a known libSBML difference
UNCONFIRMED = {
    ("replaceReactions", "libsbml-conversion:issue-316"):
        "libSBML's ASTNode::exactlyEqual compares only the first node's children: the stoichiometry -1 matches the "
        "assignment rule FVre = 1 - (...) and is replaced by FVre (reproducer: test-data/issue-316.xml, species Car_dxm)",
}


# ---------------------------------------------------------------------------------------------------- trajectories

def renamed_names(job: dict, names: list[str]) -> list[str]:
    if job["converter"] != "renameSIds":
        return names
    m = dict(zip(job["options"]["currentIds"].split(","), job["options"]["newIds"].split(",")))

    def one(n):
        if n in m:
            return m[n]
        # comp: a flattened name (sub__S1) of a renamed id (S1 is renamed in every model definition too)
        head, sep, tail = n.rpartition("__")
        return f"{head}{sep}{m[tail]}" if sep and tail in m else n
    return [one(n) for n in names]


def sim(path: str, names: list[str], grid):
    import libsbml

    model = libsbml.readSBMLFromFile(path).getModel()
    sel = []
    for v in names:
        if model.getSpecies(v) is not None:
            sel.append(levels.selection(model, v))
        else:
            sel.append(v)
    return x1.simulate(path, sel, grid)[:, 1:]


def trajectories(job: dict, key: str, work: Path, runner: str) -> dict:
    """N for one conversion of a Test Suite file."""
    import numpy as np  # noqa: F401

    source = Path(job["path"])
    kv = x1.case_settings(source)
    if kv is None:
        return {"n": "not run", "cause": "no Test Suite settings"}
    listed = [v.strip() for v in kv.get("variables", "").split(",") if v.strip()]
    start = float(kv["start"])
    grid = (start, start + float(kv["duration"]), int(kv["steps"]))
    core_file, lib_file = work / "core" / f"{key}.xml", work / "lib" / f"{key}.xml"
    after = renamed_names(job, listed)
    try:
        a = sim(str(core_file), after, grid)
    except Exception:  # noqa: BLE001
        a = None
    try:
        b = sim(str(lib_file), after, grid)
    except Exception:  # noqa: BLE001
        b = None
    if job["converter"] in CHANGES_VALUES:
        if a is None or b is None:
            return {"n": "not run", "cause": "libroadrunner cannot run " + ("both" if a is None and b is None else
                                                                             "the core's" if a is None else "libSBML's")}
        ok, worst = levels.judge(a, b)
        return {"n": "pass_each_other" if ok else "fail_each_other", "worst": worst}
    ref, against = None, "core"
    model_file = work / "models" / f"src-{hashlib.sha256(job['path'].encode()).hexdigest()[:16]}.json"
    if model_file.exists():
        core = json.loads(model_file.read_text())
        symbols = {x["id"] for part in ("constants", "discrete", "states") for x in core.get(part, [])}
        symbols |= {x["target"] for x in core["assignments"]} | {r["id"] for r in core["reactions"]}
        if all(v in symbols for v in listed):
            ref = levels.core_run(runner, core, listed, grid, work / "sims", key)
    if ref is None:
        against = "source"
        try:
            ref = sim(str(source), listed, grid)
        except Exception:  # noqa: BLE001
            return {"n": "not run", "cause": "neither the core nor libroadrunner runs the source"}
    out = {"against": against}
    for side, x in (("core", a), ("libsbml", b)):
        if x is None or x.shape != ref.shape:
            out[side] = "fail" if x is None else "shape"
        else:
            ok, worst = levels.judge(x, ref)
            out[side] = "pass" if ok else "fail"
            out[f"{side}_worst"] = worst
    out["n"] = "pass" if out["core"] == "pass" and out["libsbml"] == "pass" else (
        "core_pass_libsbml_fail" if out["core"] == "pass" else
        "libsbml_pass_core_fail" if out["libsbml"] == "pass" else "both_fail")
    return out


def sim_worker() -> int:
    work, runner = Path(sys.argv[2]), sys.argv[3]
    for line in sys.stdin:
        job = json.loads(line)
        key = job_key(job)
        try:
            r = trajectories(job, key, work, runner)
        except Exception as e:  # noqa: BLE001
            r = {"n": "not run", "cause": f"harness: {type(e).__name__}"}
        r["key"] = key
        print(json.dumps(r), flush=True)
    return 0


def run_sims(jobs: list[dict], work: Path, runner: str, n: int) -> dict[str, dict]:
    chunks = [jobs[i::n] for i in range(n)]

    def one(chunk):
        out, pending = [], list(chunk)
        while pending:
            r = subprocess.run([sys.executable, "-I", __file__, "--sim-worker", str(work), runner],
                               input="".join(json.dumps(j) + "\n" for j in pending), capture_output=True, text=True,
                               timeout=36000)
            done = [json.loads(x) for x in r.stdout.splitlines() if x.startswith("{")]
            out += done
            if len(done) < len(pending):
                out.append({"key": job_key(pending[len(done)]), "n": "not run", "cause": "libroadrunner crashed"})
                pending = pending[len(done) + 1:]
            else:
                pending = []
        return out

    with ThreadPoolExecutor(n) as pool:
        return {r["key"]: r for rs in pool.map(one, chunks) for r in rs}


# ------------------------------------------------------------------------------------------------------------ main

def verdict(job: dict, core: dict, lib: dict, work: Path, models: dict[str, dict]) -> dict:
    key = job_key(job)
    lib_ok = lib.get("code") == 0
    if lib.get("code") == "reference_failed":
        return {"v": "not run", "cause": f"libSBML failed ({lib.get('message')})"}
    if not core.get("ok") and not lib_ok:
        same = core.get("code") == lib.get("code")
        return {"v": "refused both", "same_class": same, "core": core.get("refusal"), "libsbml": lib.get("code")}
    if not core.get("ok"):
        if lib_ok and job["converter"] == "replaceReactions" and dilutes(job["path"]):
            return {"v": "differing", "cause": LIBSBML_INCORRECT_DILUTION + "; core refused"}
        return {"v": "differing", "cause": f"core refused: {core.get('refusal')}", "message": core.get("message", "")[:200]}
    if not lib_ok:
        return {"v": "differing", "cause": f"libSBML refused: {lib.get('code')}"}
    out = {"errors_core": lib.get("core_errors", []), "errors_libsbml": lib.get("errors", [])}
    if job["converter"] in MODEL_CONVERTERS:
        a, b = models.get(f"core-{key}"), models.get(f"lib-{key}")
        if a is not None and b is not None:
            if a == b:
                return {**out, "v": "equal", "by": "core model"}
            if rounded(a) == rounded(b):
                return {**out, "v": "differing", "cause": "libSBML writes 15 digits"}
            if close(a, b):
                return {**out, "v": "differing", "cause": "numbers differ in the last digits only (at most 4 ulp)"}
            return {**out, "v": "differing", "cause": unconfirmed(job, work, key) or "core models differ"}
        if (a is None) != (b is None):
            return {**out, "v": "differing", "cause": unconfirmed(job, work, key) or "the core's reader takes only " + ("libSBML's" if a is None else "the core's") + " output"}
    try:
        x, y = canonical_xml(work / "core" / f"{key}.xml"), canonical_xml(work / "lib" / f"{key}.xml")
    except Exception as e:  # noqa: BLE001
        return {**out, "v": "not run", "cause": f"canonical XML: {type(e).__name__}"}
    if x == y:
        return {**out, "v": "equal", "by": "canonical XML"}
    if canonical_xml(work / "core" / f"{key}.xml", 15) == canonical_xml(work / "lib" / f"{key}.xml", 15):
        return {**out, "v": "differing", "cause": "libSBML writes 15 digits"}
    z = work / "core" / f"{key}.lib.xml"
    if z.exists() and canonical_xml(z) == y:
        return {**out, "v": "equal", "by": "canonical XML after libSBML serialisation"}
    return {**out, "v": "differing", "cause": unconfirmed(job, work, key) or "canonical XML differs"}


_DILUTED: dict[str, bool] = {}


def dilutes(path: str) -> bool:
    """Whether a concentration species of a reaction lives in a compartment whose size changes (rate rule,
    assignment rule or event): replaceReactions' rate rules then need -[S] (dV/dt) / V."""
    if path not in _DILUTED:
        import libsbml

        m = libsbml.readSBMLFromFile(path).getModel()
        out = False
        if m is not None:
            varying = {r.getVariable() for r in m.getListOfRules() if not r.isAlgebraic()}
            varying |= {a.getVariable() for e in m.getListOfEvents() for a in e.getListOfEventAssignments()}
            varying = {c for c in varying if m.getCompartment(c) is not None}
            for r in m.getListOfReactions():
                for sr in list(r.getListOfReactants()) + list(r.getListOfProducts()):
                    sp = m.getSpecies(sr.getSpecies())
                    if (sp is not None and r.isSetKineticLaw() and not sp.getHasOnlySubstanceUnits()
                            and not sp.getBoundaryCondition() and sp.getCompartment() in varying
                            and m.getCompartment(sp.getCompartment()).getSpatialDimensionsAsDouble() != 0):
                        out = True
        _DILUTED[path] = out
    return _DILUTED[path]


LIBSBML_INCORRECT_DILUTION = (
    "differing: libSBML incorrect (unconfirmed unless reported upstream): replaceReactions writes d[S]/dt = "
    "sum(rate)/V without -[S] (dV/dt)/V for species in a compartment of changing size; the core writes the term "
    "(rate rule) or refuses (assignment rule, event) (reproducer: Test Suite 00051)")


_LEVEL1: dict[str, dict] = {}


def level1(path: str) -> dict:
    """What a Level 1 source has that libSBML's converters get wrong (decided from the source alone): kinetic laws
    with local parameters, species references with a denominator other than 1."""
    if path not in _LEVEL1:
        text = Path(path).read_text(errors="replace")
        l1 = re.search(r'<sbml\b[^>]*\slevel="1"', text[:4000]) is not None
        laws = re.findall(r"<kineticLaw\b.*?</kineticLaw>", text, re.S)
        _LEVEL1[path] = {
            "locals": l1 and any("<listOfParameters" in k and "<parameter" in k for k in laws),
            "denominator": l1 and any(d.strip() != "1" for d in re.findall(r'\sdenominator="([^"]*)"', text)),
        }
    return _LEVEL1[path]


LIBSBML_INCORRECT_L1_LOCALS = (
    "differing: libSBML incorrect (unconfirmed unless reported upstream): promoteLocalParameters on Level 1 renames "
    "the kinetic law's parsed math but writes the formula it read (KineticLaw::getFormula keeps the read text), so "
    "the law names the removed local parameters (reproducer: Test Suite 00057 l1v2)")
LIBSBML_INCORRECT_L1_DENOMINATOR = (
    "differing: libSBML incorrect (unconfirmed unless reported upstream): replaceReactions on Level 1 takes "
    "SpeciesReference::getStoichiometry, the numerator, and leaves the denominator out (reproducer: Test Suite "
    "00022 l1v2, stoichiometry 3/10 written as 3)")


def unconfirmed(job: dict, work: Path, key: str) -> str | None:
    if job["converter"] == "replaceReactions" and dilutes(job["path"]):
        return LIBSBML_INCORRECT_DILUTION
    if job["converter"] == "promoteLocalParameters" and level1(job["path"])["locals"]:
        return LIBSBML_INCORRECT_L1_LOCALS
    if job["converter"] == "replaceReactions" and level1(job["path"])["denominator"]:
        return LIBSBML_INCORRECT_L1_DENOMINATOR
    why = UNCONFIRMED.get((job["converter"], job["doc"]))
    if why is None and job["converter"] == "renameSIds":
        # libSBML's SpeciesReference::getAllElements leaves out its stoichiometryMath, whose references keep the
        # old id (the core renames them)
        lib = (work / "lib" / f"{key}.xml").read_text(errors="replace")
        olds = job["options"]["currentIds"].split(",")
        for m in re.finditer(r"<stoichiometryMath\b.*?</stoichiometryMath>", lib, re.S):
            if any(re.search(rf"<ci>\s*{re.escape(o)}\s*</ci>", m[0]) for o in olds):
                why = ("libSBML does not rename references inside stoichiometryMath (SpeciesReference::getAllElements "
                       "omits it; no upstream report)")
                break
    return f"differing (unconfirmed libSBML difference): {why}" if why else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", required=True)
    ap.add_argument("--sets", default="suite,fixtures,petab,libsbml-conversion,libsbml-packages")
    ap.add_argument("--converters", default=",".join(MODEL_CONVERTERS + DOCUMENT_CONVERTERS))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--no-sims", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "gates" / "results" / "x3_converters.json"))
    args = ap.parse_args(argv)
    work = Path(args.work).resolve()
    for d in ("core", "lib", "models", "sims"):
        (work / d).mkdir(parents=True, exist_ok=True)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    cargo = lambda *a: subprocess.run(["cargo", *a], cwd=ROOT, check=True)  # noqa: E731
    cargo("build", "--release", "-q", "-p", "pkt-sbml", "--example", "convert_batch")
    cargo("build", "--release", "-q", "-p", "pkt-cli", "--bin", "pktcore-run")
    batch, runner = str(target / "release/examples/convert_batch"), str(target / "release/pktcore-run")

    converters = [c for c in args.converters.split(",") if c]
    docs = documents(args.sets.split(","))
    jobs = [j for d, p in docs for j in jobs_of(d, p, converters)]
    print(f"{len(docs)} documents, {len(jobs)} conversions", file=sys.stderr)

    # the core
    lines = ["\t".join(["convert", job_key(j), j["path"], j["converter"], json.dumps(j["options"]),
                        str(work / "core" / f"{job_key(j)}.xml")]) for j in jobs]
    core = {r["id"]: r for r in run_core(batch, lines, args.jobs)}
    # libSBML (also validates the core's outputs)
    lib = run_lib(jobs, work, args.jobs)
    # core models of the outputs and of the sources
    model_lines = []
    for j in jobs:
        k = job_key(j)
        if core.get(k, {}).get("ok"):
            model_lines.append("\t".join(["model", f"core-{k}", str(work / "core" / f"{k}.xml"), str(work / "models" / f"core-{k}.json")]))
        if lib.get(k, {}).get("code") == 0:
            model_lines.append("\t".join(["model", f"lib-{k}", str(work / "lib" / f"{k}.xml"), str(work / "models" / f"lib-{k}.json")]))
    for p in sorted({j["path"] for j in jobs}):
        model_lines.append("\t".join(["model", "src", p, str(work / "models" / f"src-{hashlib.sha256(p.encode()).hexdigest()[:16]}.json")]))
    models = {}
    for r in run_core(batch, model_lines, args.jobs):
        if r.get("ok") and r["id"] != "src":
            models[r["id"]] = canonical_json(json.loads((work / "models" / f"{r['id']}.json").read_text()))

    results = {}
    for j in jobs:
        k = job_key(j)
        results[k] = verdict(j, core.get(k, {"ok": False, "refusal": "no result"}), lib.get(k, {"code": "reference_failed", "message": "no result"}), work, models)

    # N
    sims = {}
    if not args.no_sims:
        todo = [j for j in jobs if j["doc"].startswith("suite:") and j["converter"] in KEEPS_MATH | CHANGES_VALUES
                and core.get(job_key(j), {}).get("ok") and core[job_key(j)].get("changed")
                and lib.get(job_key(j), {}).get("code") == 0]
        print(f"{len(todo)} trajectory checks", file=sys.stderr)
        sims = run_sims(todo, work, runner, args.jobs)

    summary, listing = {}, collections.defaultdict(list)
    for conv in converters:
        js = [j for j in jobs if j["converter"] == conv]
        rs = [(j, results[job_key(j)]) for j in js]
        counts = collections.Counter(r["v"] for _, r in rs)
        s = {"conversions": len(js), "documents": len({j["doc"] for j in js}), "verdicts": dict(counts)}
        s["equal_by"] = dict(collections.Counter(r["by"] for _, r in rs if r["v"] == "equal"))
        s["differing_by_cause"] = dict(collections.Counter(r["cause"] for _, r in rs if r["v"] == "differing").most_common())
        s["refused_both_same_class"] = sum(1 for _, r in rs if r["v"] == "refused both" and r["same_class"])
        s["refused_both_by_class"] = dict(collections.Counter(f"{r['core']} / {r['libsbml']}" for _, r in rs if r["v"] == "refused both").most_common())
        s["not_run_by_cause"] = dict(collections.Counter(r["cause"] for _, r in rs if r["v"] == "not run").most_common())
        both = [(j, r) for j, r in rs if "errors_core" in r]
        s["E_outputs_with_libsbml_errors"] = {"core": sum(bool(r["errors_core"]) for _, r in both),
                                              "libsbml": sum(bool(r["errors_libsbml"]) for _, r in both),
                                              "of": len(both)}
        s["E_libsbml_error_ids_on_core_outputs"] = dict(collections.Counter(i for _, r in both for i in r["errors_core"]).most_common(20))
        # errors libSBML finds on the core's output but not on its own output of the same conversion
        extra = [(j, sorted(set(r["errors_core"]) - set(r["errors_libsbml"]))) for j, r in both]
        s["E_core_outputs_with_errors_libsbml_output_lacks"] = sum(1 for _, e in extra if e)
        s["E_those_error_ids"] = dict(collections.Counter(i for _, e in extra for i in e).most_common(20))
        for j, e in extra:
            if e:
                listing[f"{conv} E"].append({"doc": j["doc"], "errors": e})
        ns = [sims[job_key(j)] for j in js if job_key(j) in sims]
        if ns:
            s["N"] = dict(collections.Counter(x["n"] for x in ns))
            # both outputs off the source's trajectories while equal to each other: the conversion itself (in both
            # libSBML and the core) changes the model, e.g. replaceReactions' rate rules in a varying compartment
            s["N_both_fail_with_equal_outputs"] = sum(1 for j in js if sims.get(job_key(j), {}).get("n") == "both_fail" and results[job_key(j)]["v"] == "equal")
            s["N_not_run_by_cause"] = dict(collections.Counter(x.get("cause") for x in ns if x["n"] == "not run"))
        summary[conv] = s
        for j, r in rs:
            if r["v"] == "differing":
                listing[conv].append({"doc": j["doc"], "cause": r["cause"]})
        for j in js:
            x = sims.get(job_key(j))
            if x and x["n"] not in ("pass", "pass_each_other", "not run"):
                listing[f"{conv} N"].append({"doc": j["doc"], "n": x["n"]})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({
        "command": "gates/x3_converters.py", "sets": args.sets.split(","), "documents": len(docs),
        "conversions": len(jobs), "rule": {"rtol": x1.RTOL, "atol": x1.ATOL}, "summary": summary,
        "differences": {k: v for k, v in listing.items()}}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--lib-worker":
        sys.exit(lib_worker())
    if len(sys.argv) > 1 and sys.argv[1] == "--sim-worker":
        sys.exit(sim_worker())
    sys.exit(main())
