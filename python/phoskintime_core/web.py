"""The browser engine from Python (B9): export a folder a static server can serve, and run cases under Node.

The wasm packages come from ``crates/pkt-wasm/build.sh`` and are not part of the wheel, so ``pkg_dir`` is an argument.
The JavaScript host (``web/`` of the repository, with ``serve.mjs`` and the vendored ``coi-serviceworker.js`` for hosts
without COOP/COEP headers) and the Node runner are package data, in ``_web`` (links into the repository in a source
checkout); they are the defaults. The bundle layout ``pktengine/1`` holds the engine and the models only; the panel
contract (A1) is not decided.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = ["export_bundle", "simulate_node"]

_WEB = Path(__file__).resolve().parent / "_web"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _document(model) -> str:
    """A ``Model``'s document, or the document text itself."""
    return model if isinstance(model, str) else model.json


def export_bundle(models: Mapping[str, object], out_dir, *, pkg_dir, host_dir=None) -> Path:
    """Write ``out_dir``: ``bundle.json``, ``models/<name>.json``, ``pkg-simd128/``, ``pkg-scalar/``, ``host/``,
    ``serve.mjs``, ``coi-serviceworker.js`` and ``package.json``. ``models`` maps names to ``Model`` objects or document texts; ``pkg_dir`` is
    build.sh's output directory. ``out_dir`` must be new or empty. Returns it."""
    pkg_dir = Path(pkg_dir)
    host_dir = Path(host_dir) if host_dir else _WEB
    out = Path(out_dir)
    for name in models:
        if not _NAME.fullmatch(name):
            raise ValueError(f"model name {name!r} is not a file name")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    (out / "models").mkdir(parents=True, exist_ok=True)
    for build in ("pkg-simd128", "pkg-scalar"):
        shutil.copytree(pkg_dir / build, out / build)
    shutil.copytree(host_dir / "host", out / "host")
    for file in ("serve.mjs", "coi-serviceworker.js", "package.json"):
        shutil.copy(host_dir / file, out / file)
    entries = {}
    for name, model in models.items():
        (out / "models" / f"{name}.json").write_text(_document(model), encoding="utf-8")
        entries[name] = f"models/{name}.json"
    bundle = {"contract": "pktengine/1", "models": entries, "builds": ["pkg-simd128", "pkg-scalar"]}
    (out / "bundle.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    return out


def simulate_node(model, experiments: Sequence[Mapping], *, pkg_dir, repeat: int = 1, build: str = "simd128",
                  lanes: int | None = None, node: str = "node", runner=None) -> list[dict]:
    """Run ``experiments`` (cases of the engine's request: ``name``, ``times``, ``selections``, ``constants``,
    ``changes``) under Node, ``repeat`` times in fresh processes; the last run's results, one dict per case
    (``name``, ``ok``, ``error``, ``values``, ...). The engine groups cases into batches, so match by ``name``."""
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    runner = Path(runner) if runner else _WEB / "node" / "run.mjs"
    with tempfile.TemporaryDirectory() as tmp:
        doc, job = Path(tmp) / "model.json", Path(tmp) / "job.json"
        doc.write_text(_document(model), encoding="utf-8")
        request = {"model": str(doc), "cases": [dict(e) for e in experiments]}
        if lanes is not None:
            request["lanes"] = lanes
        job.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        for _ in range(repeat):
            run = subprocess.run([node, str(runner), str(Path(pkg_dir) / f"pkg-{build}"), str(job)],
                                 capture_output=True, text=True, check=False)
            if run.returncode != 0:
                raise RuntimeError(f"node failed: {run.stderr[-2000:]}")
    return json.loads(run.stdout)["results"]
