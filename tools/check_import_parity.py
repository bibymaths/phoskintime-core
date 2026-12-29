"""Native PEtab import against the Python exporter: for every PEtab v1 directory given (or found under the folders
given), the problem file of ``pktcore-fit import`` must be the same bytes as ``petab_import.from_petab`` writes
(``json.dumps``). Prints one line per directory (SAME / DIFF / BOTH_REFUSE / PY_ONLY / RS_ONLY / RS_CRASH) and a
summary; exit 1 if any directory is not SAME or BOTH_REFUSE. A refusal of the native import is its exit code 2
(`pktcore-fit`'s error exit); any other failure (a panic: 101) is RS_CRASH, never a refusal. Nothing is written outside --work.

    .ref-env-074/bin/python -I tools/check_import_parity.py --bin target/release/pktcore-fit --work runs/parity \
        <dir or folder> ...

With --binding in place of --bin/--work the native side is ``_core.Problem.from_petab`` (the module built into
python/ by ``tools/dev_build.sh``), given each directory's problem.yaml; where the documents are the same bytes, the
objective at the start x of that problem and of ``Problem.from_json`` of the exporter's document must have the same
bits too (cost, terms and residuals), else EVAL_DIFF. A refusal is ``UnsupportedError`` or ``InvalidError``;
BOTH_REFUSE_PROBLEM: the exporter writes a document, and ``Problem`` refuses it with the same message by both routes
(the bytes of the two documents are then the --bin run's to show).

Needs python-libsbml and PyYAML (the exporter side).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from phoskintime_core.petab_import import from_petab  # noqa: E402


def dirs_of(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if (p / "problem.yaml").is_file():
            out.append(p)
        elif p.is_dir():
            out.extend(sorted(y.parent for y in p.rglob("problem.yaml")))
    return out


def binding(d: Path, py: str | None) -> tuple[str, str]:
    """(verdict, detail) of ``Problem.from_petab`` of ``d`` against the exporter's document ``py`` (None: refused)."""
    from phoskintime_core import _core
    try:
        native = _core.Problem.from_petab(d / "problem.yaml")
    except (_core.UnsupportedError, _core.InvalidError) as e:
        if py is not None:
            try:  # a document the importer writes and Problem refuses, by both routes alike
                _core.Problem.from_json(py)
            except (_core.UnsupportedError, _core.InvalidError) as same:
                if str(same) == str(e):
                    return "BOTH_REFUSE_PROBLEM", f" {e}"[:300]
        return ("BOTH_REFUSE" if py is None else "PY_ONLY"), f" rust: {e}"[:300]
    if py is None:
        return "RS_ONLY", ""
    if native.json != py:
        return "DIFF", ""
    ref = _core.Problem.from_json(py)
    a, b = native.evaluate(native.x_nominal), ref.evaluate(ref.x_nominal)
    same = native.x_nominal.tobytes() == ref.x_nominal.tobytes() and a.keys() == b.keys() and all(
        _bits(a[k]) == _bits(b[k]) for k in a)
    return ("SAME" if same else "EVAL_DIFF"), f" cost {a['cost']!r}"


def _bits(v):
    return v.tobytes() if hasattr(v, "tobytes") else float(v).hex() if isinstance(v, float) else repr(v)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bin", help="pktcore-fit")
    ap.add_argument("--work", help="folder for the native import's files")
    ap.add_argument("--binding", action="store_true", help="check _core.Problem.from_petab instead")
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    if not a.binding and not (a.bin and a.work):
        ap.error("--bin and --work, or --binding")
    work = Path(a.work or ".")
    work.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for k, d in enumerate(dirs_of(a.paths)):
        try:
            py = json.dumps(from_petab(str(d)))
        except Exception as e:  # noqa: BLE001 - a refusal is a result here
            py = None
            py_err = f"{type(e).__name__}: {e}"
        if a.binding:
            verdict, extra = binding(d, py)
            if verdict in ("RS_ONLY", "BOTH_REFUSE"):
                extra = f" python: {py_err[:200]}{extra}"
            counts[verdict] = counts.get(verdict, 0) + 1
            print(f"{verdict} {d}{extra}", flush=True)
            continue
        out = work / f"{k}.json"
        r = subprocess.run([a.bin, "import", str(d), str(out)], capture_output=True, text=True)
        rs = out.read_bytes().decode() if r.returncode == 0 else None
        if r.returncode not in (0, 2):
            verdict = "RS_CRASH"
        elif py is not None and rs is not None:
            verdict = "SAME" if py == rs else "DIFF"
        elif py is None and rs is None:
            verdict = "BOTH_REFUSE"
        else:
            verdict = "PY_ONLY" if rs is None else "RS_ONLY"
        counts[verdict] = counts.get(verdict, 0) + 1
        extra = ""
        if verdict == "DIFF":
            i = next(i for i, (x, y) in enumerate(zip(py, rs)) if x != y) if len(py) == len(rs) or any(
                x != y for x, y in zip(py, rs)) else min(len(py), len(rs))
            extra = f" first difference at byte {i}: py {py[max(0, i - 40):i + 40]!r} rs {rs[max(0, i - 40):i + 40]!r}"
        elif verdict in ("PY_ONLY", "RS_CRASH"):
            extra = f" rust (exit {r.returncode}): {r.stderr.strip()[-300:]}"
        elif verdict in ("RS_ONLY", "BOTH_REFUSE"):
            extra = f" python: {py_err[:200]}" + (f" | rust: {r.stderr.strip()[:200]}" if rs is None else "")
        print(f"{verdict} {d}{extra}", flush=True)
        out.unlink(missing_ok=True)
    print("summary " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0 if set(counts) <= {"SAME", "BOTH_REFUSE", "BOTH_REFUSE_PROBLEM"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
