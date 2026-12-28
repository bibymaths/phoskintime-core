#!/usr/bin/env python3
"""Refuse data files outside ``data/`` (CLAUDE.md rule 3).

Checks the files git would commit (staged files with ``--staged``, otherwise every tracked
and untracked-but-not-ignored file):

1. No path under ``data/`` is tracked or staged.
2. No file has a data extension (tables, archives, spreadsheets, arrays), wherever it is.
   Test fixtures are small, invented and written as JSON or TOML, or built in code.
3. No file is byte-identical to a file under ``data/`` (catches a copy under another name).
4. No file above 2 MiB.

Exit 1 with one line per offending file. Standard library only.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_EXT = {
    ".csv", ".tsv", ".tab", ".txt.gz", ".gz", ".zip", ".xz", ".bz2", ".7z", ".tar",
    ".xlsx", ".xls", ".ods", ".parquet", ".feather", ".arrow", ".h5", ".hdf5", ".npz",
    ".npy", ".pkl", ".pickle", ".rds", ".rdata", ".mat", ".sbml", ".db", ".sqlite",
}
ALLOWED_PATHS = {"Cargo.lock", "uv.lock"}
# rule 3 exceptions (owner 2026-12-28): a published licence text that must ship verbatim with derived data; the
# committed file may equal exactly this one file under data/ and is checked by every other rule
IDENTICAL_ALLOWED = {"crates/pkt-sbml/data/sbo/LICENSE": "data/references/sbo/LICENSE"}
MAX_BYTES = 2 * 1024 * 1024


def git_files(staged: bool) -> list[str]:
    if staged:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"]
    else:
        cmd = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    out = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True).stdout
    return [p for p in out.decode().split("\0") if p]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_hashes() -> dict[int, list[Path]]:
    by_size: dict[int, list[Path]] = {}
    data = ROOT / "data"
    if data.is_dir():
        for p in data.rglob("*"):
            if p.is_file():
                by_size.setdefault(p.stat().st_size, []).append(p)
    return by_size


def main(argv: list[str]) -> int:
    staged = "--staged" in argv
    files = git_files(staged)
    by_size = data_hashes()
    bad: list[str] = []
    for rel in files:
        p = ROOT / rel
        if rel.split("/", 1)[0] == "data":
            bad.append(f"{rel}: path under data/ must never be committed")
            continue
        if rel in ALLOWED_PATHS:
            continue
        name = p.name.lower()
        if any(name.endswith(ext) for ext in DATA_EXT):
            bad.append(f"{rel}: data file extension; fixtures are invented JSON/TOML or built in code")
            continue
        if not p.is_file():
            continue
        size = p.stat().st_size
        if size > MAX_BYTES:
            bad.append(f"{rel}: {size} bytes, above the {MAX_BYTES} byte limit")
            continue
        if size > 0 and size in by_size:
            h = sha(p)
            for d in by_size[size]:
                if sha(d) == h and IDENTICAL_ALLOWED.get(rel) != d.relative_to(ROOT).as_posix():
                    bad.append(f"{rel}: identical to {d.relative_to(ROOT)}")
                    break
    for line in bad:
        print(f"check_no_data: {line}", file=sys.stderr)
    if bad:
        print(f"check_no_data: {len(bad)} file(s) refused", file=sys.stderr)
        return 1
    print(f"check_no_data: ok ({len(files)} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
