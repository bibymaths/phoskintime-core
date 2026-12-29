#!/usr/bin/env python3
"""The sdist of the nanobind package (docs/NANOBIND_PLAN.md): a staging tree of the tracked files the build needs
(Rust workspace, pure-Python package, C++ module, `web/`), the future root `pyproject.toml` (the one of
`bindings/nanobind` with `cmake.source-dir`), then `scikit_build_core.build.build_sdist` on it.

    <python with scikit-build-core> tools/nanobind_sdist.py <out dir>

Only files tracked by git are staged (nothing from data/); symlinks are staged as the files they point to.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", "LICENSE", "crates", "python/phoskintime_core",
         "bindings/nanobind", "web"]
#: not part of the build: the PyO3 crate (outside the workspace) and the nanobind package's own pyproject.toml
SKIP = ("crates/pkt-py/", "bindings/nanobind/pyproject.toml", "bindings/nanobind/tests/")


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--", *PATHS], check=True,
                           capture_output=True).stdout.decode().split("\0")
    pyproject = (ROOT / "bindings/nanobind/pyproject.toml").read_text()
    head = "[tool.scikit-build]\n"
    if head not in pyproject:
        sys.exit("no [tool.scikit-build] table in bindings/nanobind/pyproject.toml")
    pyproject = pyproject.replace(head, head + 'cmake.source-dir = "bindings/nanobind"\n', 1)
    with tempfile.TemporaryDirectory(prefix="pkt-sdist-") as tmp:
        stage = Path(tmp)
        for f in files:
            if not f or f.startswith(SKIP):
                continue
            (stage / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, stage / f)  # follows a symlink
        (stage / "pyproject.toml").write_text(pyproject)
        os.chdir(stage)
        from scikit_build_core.build import build_sdist

        print(out / build_sdist(str(out)))


if __name__ == "__main__":
    main()
