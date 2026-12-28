"""ACCEPTANCE X3 (validator): the core's SBML validator against libSBML 5.22's checkConsistency, per document.

    .ref-env-074/bin/python -I gates/x3_validator.py ref  [--sets suite,libsbml,petab,fixtures] [--jobs N]
    cargo build -p pkt-sbml --release --example validate_batch
    .ref-env-074/bin/python -I gates/x3_validator.py compare --core <target>/release/examples/validate_batch \
        [--out gates/results/x3_validator.json]

Documents (read in place, never copied): every SBML Test Suite file (``PKT_SBML_TEST_SUITE``, the ``semantic``
folder), libSBML's validator test files (``data/references/libsbml/src/sbml/validator/test/test-data``), the PEtab
benchmark collection's models (``data/benchmarks/petab-benchmark-problems/problems``) and the committed invented
fixtures (``crates/pkt-sbml/tests/fixtures/validate``).

Reference: the document's whole error log after ``readSBMLFromString`` and ``checkConsistency`` with the same
categories as the core (default: all eight, strict units included), as (error id, severity) pairs, plus category,
line and column. The reference run is cached under ``runs/x3/ref-<set>.jsonl`` (ignored), keyed by the file's
SHA-256.

Verdict per document: ``not run`` if libSBML reports a rule the core does not implement or the document declares an
SBML package (the core checks core rules only); else ``fail`` if the multisets of (error id, severity) differ;
else ``pass`` if every rule that applies to the document's level/version (libSBML's error table) is implemented,
``not run`` if not (a rule not implemented never passes). A difference on a rule of a confirmed open libSBML bug
(``KNOWN_LIBSBML_BUGS``, fixed before any run) in a document meeting the bug's stated condition is a known libSBML
difference, listed with the issue and the specification section, and does not fail the document. Per rule id:
implemented and agreeing, implemented and differing (with the documents; an unconfirmed bug is named), known
libSBML difference, not implemented.
Line/column agreement is reported for the pairs that match. The result file holds ids, counts and rule ids only: no
paths, no model content.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get("PKT_MAIN_CHECKOUT", "/home/abhinav/Documents/phoskintime-core"))
SUITE = Path(os.environ.get("PKT_SBML_TEST_SUITE", "/tmp/claude-1009/s/153170630750/scratchpad/ts/x/semantic"))
LIBSBML_TESTS = MAIN / "data/references/libsbml/src/sbml/validator/test/test-data"
PETAB = MAIN / "data/benchmarks/petab-benchmark-problems/problems"
FIXTURES = ROOT / "crates/pkt-sbml/tests/fixtures/validate"
CACHE = MAIN / "runs/x3"

LIBSBML_SRC = MAIN / "data/references/libsbml/src/sbml"
SEVERITY = {0: "info", 1: "warning", 2: "error", 3: "fatal"}

#: ids the reference logs only for what the gate does not judge, or never under their own id
_PKG = "only for SBML Level 3 package namespaces or elements (documents with a package are not judged)"
# SBase::checkXHTML logs these only when the log already holds the critical XML error 1023 (an XML declaration
# inside the notes or message) or 1006 (a DOCTYPE there); SBMLReader::readInternal then finds the stream in error and
# sortReportedErrors removes every non-critical error, these included (seen on invented documents, tests/fixtures)
_XML_FIRST = ("logged only after the critical XML error 1023 / 1006, which makes the reader remove every "
              "non-critical error (sortReportedErrors)")
NOT_LOGGED_HERE = {1008: "InvalidXMLConstruct: libSBML maps it only from expat's external-entity-handling, "
                         "feature-requires-DTD and change-feature errors (ExpatParser.cpp), which need an external "
                         "entity handler or XML_UseForeignDTD that ExpatHandler.cpp never sets (its LibXML front end "
                         "is not built); the core logs it only when it refuses a document nested beyond its depth limit",
                   99950: "only when a registered callback interrupts reading (the reference registers none)",
                   20109: _PKG, 99102: _PKG, 99109: _PKG, 99994: _PKG, 99995: _PKG,
                   99502: "logged as 10501 (libSBML's SBMLError renames it)",
                   99503: "logged as 10501 (libSBML's SBMLError renames it)",
                   99504: "logged as 10501 (libSBML's SBMLError renames it)",
                   99999: "the upper bound of libSBML's own codes, not a rule",
                   99206: "Event reads timeUnits only before Level 2 Version 3, where the rule does not apply; after, "
                          "the attribute is refused while reading (10103 / 21225) and isSetTimeUnits stays false",
                   21152: "Reaction reads fast only in Level 3 Version 1, the rule is Level 3 Version 2's; there the "
                          "attribute is refused while reading (21110) and isSetFast stays false",
                   **{i: _XML_FIRST for i in (10802, 10803, 21004, 21005)}}


def never_logged() -> dict[int, str]:
    """The rule ids libSBML 5.22's reader and checkConsistency never log, with the reason: every id of its error table
    that no code outside the table, its level/version compatibility checks (checkL*Compatibility), its internal
    consistency check (checkInternalConsistency), its converters, its packages and its libxml2 and Xerces front ends
    (the reference is built with expat only) names (by enum name or number; comments and switch labels
    excluded), read from libSBML's
    sources; and NOT_LOGGED_HERE. A document is judged without them."""
    names: dict[int, list[str]] = defaultdict(list)
    for h in ("SBMLError.h", "xml/XMLError.h"):
        for m in re.finditer(r"^\s*,?\s*([A-Za-z0-9_]+)\s*=\s*(\d+)", (LIBSBML_SRC / h).read_text(), re.M):
            names[int(m.group(2))].append(m.group(1))
    skip_dirs = {"conversion", "packages", "test", "compress", "html2md", "maddy", "bindings"}
    skip_files = {"SBMLError.cpp", "XMLError.cpp", "SBMLError.h", "XMLError.h", "SBMLConvert.cpp",
                  "common-sbmlerror-codes.h"}
    words: set[str] = set()
    for f in LIBSBML_SRC.rglob("*"):
        rel = f.relative_to(LIBSBML_SRC).parts
        if (f.suffix not in (".cpp", ".c", ".cxx", ".h") or skip_dirs & set(rel[:-1]) or f.name in skip_files
                or "ErrorTable" in f.name or "Compatibility" in f.name or "InternalConsistency" in f.name
                or f.name.startswith(("LibXML", "Xerces"))):
            continue
        t = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", f.read_text(errors="replace"), flags=re.S))
        # SBMLDocument's checkL*Compatibility bodies (up to the next top-level definition)
        t = re.sub(r"\nSBMLDocument::checkL\w*Compatibility.*?(?=\n\S[^\n]*\n\S+::)", "", t, flags=re.S)
        t = re.sub(r"\bcase\s+\w+\s*:", "", t)  # a switch label tests an id, it does not log it
        # numbers only from 10000 (below, 4-digit constants such as buffer sizes are common)
        words |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\b\d{5,7}\b", t))
    table = ROOT / "crates/pkt-sbml/src/validate/table.rs"
    ids = [int(x) for x in re.findall(r"^\s*\((\d+),", table.read_text(), re.M)]
    out = {i: "named by no code of libSBML's reader or checkConsistency" for i in ids
           if str(i) not in words and not any(n in words for n in names.get(i, []))}
    out.update(NOT_LOGGED_HERE)
    return out

# Open libSBML 5.22 bugs (sbmlteam/libsbml issues), written here before any run, from the issues' own statements
# of when they occur (owner decision 2026-12-28, ACCEPTANCE X3): where a document meets an issue's condition and
# the core, following the specification, differs from libSBML on one of the issue's rules, the difference is a
# "known libSBML difference": a pass if the issue is confirmed (a maintainer reply confirms it, or a fix for it
# is merged into libSBML's development branch), else it stays a difference, marked with the issue. Never edited
# after seeing an outcome; "confirmation" records the evidence as checked on the date given.
UNIT_RULES = [10501, 10503, 10511, 10512, 10513, 10514, 10521, 10522, 10523, 10524, 10531, 10532, 10533, 10534,
              10541, 10542, 10551, 10561, 10562, 10563, 10564, 10565, 99505]
KNOWN_LIBSBML_BUGS = [
    {"issue": 529, "confirmed": False,
     "confirmation": "2026-12-28: no maintainer reply; fix PR sbmlteam/libsbml#541 open, not merged",
     "condition": "a math element calls one function definition two or more times",
     "rules": UNIT_RULES,
     "specification": "L3V2 core 3.4.10 / 4.3 (a call's units are those of the body with the arguments' units)"},
    {"issue": 530, "confirmed": False,
     "confirmation": "2026-12-28: no maintainer reply; fix PR sbmlteam/libsbml#540 open, not merged",
     "condition": "a kinetic law's math has a power whose exponent is a local parameter of that kinetic law",
     "rules": UNIT_RULES,
     "specification": "L3V2 core 4.11.5 (a local parameter shadows model-wide ids in its kinetic law)"},
    {"issue": "10601-matching", "confirmed": False,
     "confirmation": "2026-12-28: not reported upstream (owner decision: record only); libSBML 5.22's "
                     "OverDeterminedCheck search leaves an equation unmatched that a maximum matching (Hopcroft-Karp) "
                     "matches, so it misses an overdetermined model; seen on 255 of 4000 random models (replayed)",
     "condition": "the reproducer document fixture:10601-fail-04-l3v2",
     "documents": ["fixture:10601-fail-04-l3v2"],
     "rules": [10601],
     "specification": "L3V2 core 4.11.5 / Appendix B (overdetermined: no complete matching of equations to variables)"},
    {"issue": 522, "confirmed": True,
     "confirmation": "2026-12-28: a maintainer replied and reopened it (stack depth of flat-to-binary math)",
     "condition": "math nested, or n-ary plus/times arguments, more than 10000 deep",
     "rules": [],
     "specification": "no depth limit in L3V2 core 3.4"},
]


def bug_name(issue) -> str:
    return f"sbmlteam/libsbml#{issue}" if isinstance(issue, int) else f"libSBML {issue} (not reported upstream)"


def _bug_condition(issue, path: str, doc: str = "") -> bool:
    """Whether the document meets a known bug's stated condition (decided from the XML alone, or by the listed
    reproducer documents)."""
    listed = next((b.get("documents") for b in KNOWN_LIBSBML_BUGS if b["issue"] == issue), None)
    if listed is not None:
        return doc in listed
    import xml.etree.ElementTree as ET

    try:
        root = ET.parse(path).getroot()
    except Exception:  # noqa: BLE001 - not XML: no condition holds
        return False
    mml = "{http://www.w3.org/1998/Math/MathML}"

    def local(t):
        return t.rsplit("}", 1)[-1] if isinstance(t, str) else ""

    if issue == 529:
        fds = {e.get("id") for e in root.iter() if local(e.tag) == "functionDefinition"}
        for m in root.iter(mml + "math"):
            calls = Counter()
            for a in m.iter(mml + "apply"):
                head = next(iter(a), None)
                if head is not None and head.tag == mml + "ci" and (head.text or "").strip() in fds:
                    calls[(head.text or "").strip()] += 1
            if any(n >= 2 for n in calls.values()):
                return True
        return False
    if issue == 530:
        for kl in (e for e in root.iter() if local(e.tag) == "kineticLaw"):
            lps = {e.get("id") or e.get("name") for e in kl.iter() if local(e.tag) in ("localParameter", "parameter")}
            for a in kl.iter(mml + "apply"):
                kids = list(a)
                if len(kids) == 3 and kids[0].tag == mml + "power" and kids[2].tag == mml + "ci" \
                        and (kids[2].text or "").strip() in lps:
                    return True
        return False
    if issue == 522:
        best = 0
        stack = [(root, 0)]
        while stack:
            e, dd = stack.pop()
            dd += 1 + (len(list(e)) if e.tag == mml + "apply" else 0)
            best = max(best, dd)
            stack.extend((c, dd) for c in e)
        return best > 10000
    return False
#: the core's option names, libSBML's categories (checkConsistency's order)
CATEGORIES = ["identifier", "general", "sbo", "mathml", "units", "strict_units", "overdetermined", "modeling_practice"]


def documents(sets: list[str]) -> list[tuple[str, str]]:
    """(document id, path) of every document of the sets; ids name the set and the file's public name only."""
    out: list[tuple[str, str]] = []
    if "suite" in sets:
        for p in sorted(SUITE.glob("*/*-sbml-l*v*.xml")):
            out.append((f"suite:{p.stem.replace('-sbml-', '-')}", str(p)))
    if "libsbml" in sets:
        for p in sorted(LIBSBML_TESTS.rglob("*.xml")):
            out.append((f"libsbml:{p.parent.name.replace('-constraints', '')}/{p.stem}", str(p)))
    if "petab" in sets:
        for p in sorted(PETAB.rglob("*.xml")):
            if "<sbml" in p.read_text(errors="replace")[:4000]:
                # problem/version folder/stem: a problem's v1 and v2 models are different documents
                out.append((f"petab:{'/'.join(p.relative_to(PETAB).with_suffix('').parts)}", str(p)))
    if "fixtures" in sets:
        for p in sorted(FIXTURES.glob("*.xml")):
            out.append((f"fixture:{p.stem}", str(p)))
    return out


def libsbml_issues(path: str, categories: dict[str, bool]) -> dict:
    import libsbml

    text = Path(path).read_bytes().decode("utf-8", errors="replace")
    doc = libsbml.readSBMLFromString(text)
    flags = {
        "identifier": libsbml.LIBSBML_CAT_IDENTIFIER_CONSISTENCY,
        "general": libsbml.LIBSBML_CAT_GENERAL_CONSISTENCY,
        "sbo": libsbml.LIBSBML_CAT_SBO_CONSISTENCY,
        "mathml": libsbml.LIBSBML_CAT_MATHML_CONSISTENCY,
        "units": libsbml.LIBSBML_CAT_UNITS_CONSISTENCY,
        "strict_units": libsbml.LIBSBML_CAT_STRICT_UNITS_CONSISTENCY,
        "overdetermined": libsbml.LIBSBML_CAT_OVERDETERMINED_MODEL,
        "modeling_practice": libsbml.LIBSBML_CAT_MODELING_PRACTICE,
    }
    for k, f in flags.items():
        doc.setConsistencyChecks(f, categories.get(k, True))
    doc.checkConsistency()
    issues = []
    for i in range(doc.getNumErrors()):
        e = doc.getError(i)
        issues.append([e.getErrorId(), SEVERITY.get(e.getSeverity(), str(e.getSeverity())), e.getCategoryAsString(),
                       e.getLine(), e.getColumn(), e.getPackage() or "core"])
    return {"level": doc.getLevel(), "version": doc.getVersion(), "issues": issues}


OPTION_KEYS = {
    "LIBSBML_CAT_IDENTIFIER_CONSISTENCY": "identifier", "LIBSBML_CAT_GENERAL_CONSISTENCY": "general",
    "LIBSBML_CAT_SBO_CONSISTENCY": "sbo", "LIBSBML_CAT_MATHML_CONSISTENCY": "mathml",
    "LIBSBML_CAT_UNITS_CONSISTENCY": "units", "LIBSBML_CAT_STRICT_UNITS_CONSISTENCY": "strict_units",
    "LIBSBML_CAT_OVERDETERMINED_MODEL": "overdetermined", "LIBSBML_CAT_MODELING_PRACTICE": "modeling_practice",
}


def options_file(path: str) -> Path | None:
    """A fixture's validation options (`NAME.options.json`, libSBML's category keys), if it has any."""
    p = Path(path).with_suffix(".options.json")
    return p if p.exists() else None


def categories_for(path: str) -> dict[str, bool]:
    cats = {c: True for c in CATEGORIES}
    o = options_file(path)
    if o is not None:
        for k, v in json.loads(o.read_text()).items():
            cats[OPTION_KEYS[k]] = bool(v)
    return cats


def doc_sha(path: str) -> str:
    """The document's hash, with its options file's if it has one (so the cache follows both)."""
    h = hashlib.sha256(Path(path).read_bytes())
    o = options_file(path)
    if o is not None:
        h.update(o.read_bytes())
    return h.hexdigest()


def _ref_job(job):
    doc_id, path, cats = job
    sha = doc_sha(path)
    try:
        r = libsbml_issues(path, cats)
    except Exception as e:  # noqa: BLE001 - recorded, never a pass
        r = {"level": 0, "version": 0, "issues": [], "reference_failed": type(e).__name__}
    r.update({"doc": doc_id, "sha256": sha})
    return r


def _worker(jobs) -> list[dict]:
    r = subprocess.run([sys.executable, "-I", __file__, "worker"], input=json.dumps(jobs), capture_output=True,
                       text=True)
    if r.returncode != 0:
        raise RuntimeError(crash_cause(r.returncode))
    return [json.loads(x) for x in r.stdout.splitlines()]


def crash_cause(returncode: int) -> str:
    """How the libSBML child process ended: the signal that killed it (libSBML 5.22 segfaults, for instance, on a
    rateOf csymbol with no argument: RateOfAssignmentMathCheck reads child 0), or its exit status."""
    if returncode < 0:
        try:
            return f"killed by {signal.Signals(-returncode).name}"
        except ValueError:
            return f"killed by signal {-returncode}"
    return f"exit status {returncode}"


def _isolated(chunk) -> list[dict]:
    """libSBML in a child process: a document that crashes it is `reference_failed`, the others still run."""
    try:
        return _worker(chunk)
    except RuntimeError:
        out = []
        for j in chunk:
            try:
                out += _worker([j])
            except RuntimeError as e:
                out.append({"doc": j[0], "sha256": doc_sha(j[1]), "level": 0,
                            "version": 0, "issues": [], "reference_failed": f"crash: {e}"})
        return out


def cmd_worker() -> int:
    for job in json.loads(sys.stdin.read()):
        print(json.dumps(_ref_job(tuple(job))), flush=True)
    return 0


def cmd_ref(args) -> int:
    sets = args.sets.split(",")
    CACHE.mkdir(parents=True, exist_ok=True)
    for s in sets:
        docs = documents([s])
        cache = CACHE / f"ref-{s}.jsonl"
        old = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                r = json.loads(line)
                old[r["doc"]] = r
        todo = []
        keep = []
        for d, p in docs:
            sha = doc_sha(p)
            if d in old and old[d]["sha256"] == sha:
                keep.append(old[d])
            else:
                todo.append((d, p, categories_for(p)))
        chunks = [todo[i:i + 32] for i in range(0, len(todo), 32)]
        with ThreadPoolExecutor(args.jobs) as ex:
            new = [r for rs in ex.map(_isolated, chunks) for r in rs]
        rows = sorted(keep + new, key=lambda r: r["doc"])
        cache.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{s}: {len(rows)} documents ({len(new)} new)", file=sys.stderr)
    return 0


def load_ref(sets: list[str]) -> dict[str, dict]:
    out = {}
    for s in sets:
        for line in (CACHE / f"ref-{s}.jsonl").read_text().splitlines():
            r = json.loads(line)
            out[r["doc"]] = r
    return out


def run_core(binary: str, docs: list[tuple[str, str]]) -> dict[str, dict]:
    """The core's issues: the batch example reads `id<TAB>path` lines and writes one JSON line per document."""
    inp = "".join(f"{d}\t{p}\t{options_file(p) or ''}\n" for d, p in docs)
    r = subprocess.run([binary], input=inp, capture_output=True, text=True, check=True)
    out = {}
    for line in r.stdout.splitlines():
        j = json.loads(line)
        out[j["doc"]] = j
    return out


def cmd_compare(args) -> int:
    sets = args.sets.split(",")
    docs = documents(sets)
    ref = load_ref(sets)
    core = run_core(args.core, docs)
    meta = core.pop("__implemented__", {"rules": {}, "applicable": {}})
    implemented: dict[str, set[int]] = {k: set(v) for k, v in meta["rules"].items()}
    applicable: dict[str, set[int]] = {k: set(v) for k, v in meta["applicable"].items()}
    unlogged = never_logged()
    per_rule = defaultdict(lambda: {"agree_docs": 0, "differ_docs": [], "ref_count": 0, "core_count": 0, "lv": set(),
                                    "known_docs": 0, "bugs": set()})
    verdicts = Counter()
    per_set = defaultdict(Counter)
    position = Counter()
    failed_docs = []
    not_run_reason = Counter()
    known = []
    for d, path in docs:
        r = ref.get(d)
        c = core.get(d)
        s = d.split(":", 1)[0]
        if r is None or c is None or r.get("reference_failed"):
            verdicts["not run"] += 1
            per_set[s]["not run"] += 1
            why = "no result"
            if r is not None and r.get("reference_failed"):
                why = f"libSBML failed on the document ({r['reference_failed']})"
                if _bug_condition(522, path):
                    why += " (sbmlteam/libsbml#522)"
            not_run_reason[why] += 1
            continue
        lv = f"l{r['level']}v{r['version']}"
        # a document of no level/version libSBML knows (it stops at the XML or the <sbml> element, 99101, 20101-20103):
        # judged on the rules the core implements in every level/version; none of the table applies to it
        impl = implemented[lv] if lv in implemented else (set.intersection(*implemented.values()) if implemented else set())
        rm = Counter((i[0], i[1]) for i in r["issues"])
        cm = Counter((i[0], i[1]) for i in c["issues"])
        ids = {k[0] for k in rm} | {k[0] for k in cm}
        unimpl = {i for i in {k[0] for k in rm} if i not in impl}
        if unimpl or c.get("packages"):
            # libSBML reports a rule the core does not check (its order of stopping then differs too), or the
            # document has a package: not judged, and not counted for or against the rules
            verdicts["not run"] += 1
            per_set[s]["not run"] += 1
            not_run_reason["SBML package (core rules only)" if c.get("packages") else
                           "libSBML reports a rule not implemented"] += 1
            for i in unimpl:
                per_rule[i]["lv"].add(lv)
                per_rule[i]["ref_count"] += rm.get((i, "error"), 0) + rm.get((i, "warning"), 0)
            continue
        diff_ids = set()
        for i in ids:
            ri = Counter({k: v for k, v in rm.items() if k[0] == i})
            ci = Counter({k: v for k, v in cm.items() if k[0] == i})
            pr = per_rule[i]
            pr["lv"].add(lv)
            pr["ref_count"] += sum(ri.values())
            pr["core_count"] += sum(ci.values())
            if ri == ci:
                pr["agree_docs"] += 1
            elif i in impl or i in {k[0] for k in cm}:
                bugs = [b for b in KNOWN_LIBSBML_BUGS if i in b["rules"] and _bug_condition(b["issue"], path, d)]
                for b in bugs:
                    pr["bugs"].add(b["issue"])
                confirmed = [b for b in bugs if b["confirmed"]]
                if confirmed:
                    pr["known_docs"] += 1
                    known.append({"rule": i, "document": d, "issue": bug_name(confirmed[0]['issue']),
                                  "specification": confirmed[0]["specification"]})
                    continue
                diff_ids.add(i)
                if len(pr["differ_docs"]) < 20:
                    pr["differ_docs"].append(d)
        # line/column of matching pairs (in log order per id)
        rpos = defaultdict(list)
        for i in r["issues"]:
            rpos[(i[0], i[1])].append((i[3], i[4]))
        for i in c["issues"]:
            lst = rpos.get((i[0], i[1]))
            if lst:
                lc = lst.pop(0)
                position["line_agree" if lc[0] == i[3] else "line_differ"] += 1
                position["column_agree" if lc[1] == i[4] else "column_differ"] += 1
        missing = applicable.get(lv, set()) - impl - set(unlogged)
        if diff_ids:
            v = "fail"
            if len(failed_docs) < 200:
                failed_docs.append({"doc": d, "rules": sorted(diff_ids)})
        elif missing:
            v = "not run"
            not_run_reason["rules of the level/version not implemented"] += 1
        else:
            v = "pass"
        verdicts[v] += 1
        per_set[s][v] += 1
    # per rule status over every level/version the core lists or libSBML reports
    status = {}
    all_ids = set(per_rule) | set().union(*implemented.values()) if implemented else set(per_rule)
    for i in sorted(all_ids):
        pr = per_rule.get(i)
        impl_lv = sorted(lv for lv, s in implemented.items() if i in s)
        if i in unlogged:
            # never counted as agreeing; the core's spec fixtures (fail and pass) are their test
            st = f"not judged against libSBML (reference never logs: {unlogged[i]})"
        elif not impl_lv:
            st = "not implemented"
        elif pr and pr["differ_docs"]:
            st = "implemented, differing"
            confirmed = {b["issue"]: b["confirmed"] for b in KNOWN_LIBSBML_BUGS}
            unconfirmed = sorted((b for b in pr["bugs"] if not confirmed[b]), key=str)
            if unconfirmed:
                st += ": libSBML bug " + ", ".join(f"{bug_name(b)} (unconfirmed)" for b in unconfirmed)
        elif pr and pr["known_docs"]:
            st = "known libSBML difference"
        else:
            st = "implemented, agreeing"
        status[str(i)] = {
            "status": st,
            "implemented_in": impl_lv,
            "reported_in": sorted(pr["lv"]) if pr else [],
            "libsbml_count": pr["ref_count"] if pr else 0,
            "core_count": pr["core_count"] if pr else 0,
            "documents_agreeing": pr["agree_docs"] if pr else 0,
            "documents_differing": pr["differ_docs"] if pr else [],
            "documents_known_libsbml_difference": pr["known_docs"] if pr else 0,
        }
    summary = {
        "documents": dict(verdicts),
        "per_set": {k: dict(v) for k, v in per_set.items()},
        "rules": dict(Counter(v["status"] for v in status.values())),
        "positions": dict(position),
        "not_run_reasons": dict(not_run_reason),
        "missing_per_level_version": {lv: sorted(applicable[lv] - implemented.get(lv, set()) - set(unlogged))
                                      for lv in sorted(applicable)},
        "not_logged_by_reference": {str(i): r for i, r in sorted(unlogged.items())},
        "not_judged_implemented": sorted(i for i in unlogged if any(i in s for s in implemented.values())),
    }
    out = {"reference": "libSBML 5.22 readSBMLFromString + checkConsistency, all eight categories",
           "categories": CATEGORIES, "summary": summary, "failed_documents": failed_docs,
           "known_libsbml_bugs": KNOWN_LIBSBML_BUGS, "known_libsbml_differences": known,
           "rules": {k: v for k, v in status.items() if int(k) not in unlogged},
           "rules_not_judged_against_libsbml": {k: v for k, v in status.items() if int(k) in unlogged}}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    print(json.dumps(summary, indent=1))
    return 0 if verdicts.get("fail", 0) == 0 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ref")
    a.add_argument("--sets", default="suite,libsbml,petab,fixtures")
    a.add_argument("--jobs", type=int, default=6)
    b = sub.add_parser("compare")
    b.add_argument("--sets", default="suite,libsbml,petab,fixtures")
    b.add_argument("--core", required=True)
    b.add_argument("--out", default=str(ROOT / "gates/results/x3_validator.json"))
    sub.add_parser("worker")
    args = ap.parse_args(argv)
    if args.cmd == "worker":
        return cmd_worker()
    return cmd_ref(args) if args.cmd == "ref" else cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
