"""App bundles (``pktbundle/1``): a model's panels, data and documents as a folder the web front end opens.

The declaration is a plain dict (``schema/pktbundle-1.schema.json``, ``$defs/app``; ``docs/APP.md``). The core
checks it against the models, applies the derived targets of its panels and writes the folder; nothing here
simulates. :func:`export_app` adds the page and the engine, so that the folder is served as it is::

    export_app(out, declaration, {"model": model}, pkg_dir="target/pkt-wasm")
    # node out/serve.mjs out
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

from . import _core

__all__ = ["read_bundle", "write_bundle", "web_assets", "export_app", "CONTRACT"]

CONTRACT = "pktbundle/1"
_WEB = Path(__file__).resolve().parent / "_web"


def _document(model) -> str:
    """A ``Model``'s document, a document dict, or the document text itself."""
    if isinstance(model, str):
        return model
    return json.dumps(model) if isinstance(model, Mapping) else model.json


def write_bundle(out_dir, app: Mapping, models: Mapping[str, object]) -> dict:
    """Write ``out_dir`` (new or empty): ``bundle.json`` and ``models/``. ``models`` maps the names the variants
    of ``app`` use to ``Model`` objects, document dicts or document texts. Returns the written manifest.

    Raises ``InvalidError`` naming what is wrong in the declaration, ``OSError`` for the folder."""
    documents = {name: _document(model) for name, model in models.items()}
    return json.loads(_core.app_write(json.dumps(app, allow_nan=False), json.dumps(documents), str(out_dir)))


def read_bundle(path) -> dict:
    """The manifest of the bundle folder ``path``, after the core has checked it and its model documents."""
    return json.loads(_core.app_read(str(path)))


def web_assets(out_dir, *, pkg_dir, web_dir=None) -> Path:
    """Copy the page, the JavaScript host, ``serve.mjs``, ``coi-serviceworker.js`` and the wasm builds of
    ``pkg_dir`` (the output of ``crates/pkt-wasm/build.sh``) into ``out_dir``. Returns it."""
    out, pkg_dir = Path(out_dir), Path(pkg_dir)
    web_dir = Path(web_dir) if web_dir else _WEB
    out.mkdir(parents=True, exist_ok=True)
    for build in ("pkg-simd128", "pkg-scalar"):
        shutil.copytree(pkg_dir / build, out / build)
    for folder in ("host", "app"):
        shutil.copytree(web_dir / folder, out / folder)
    for file in ("index.html", "serve.mjs", "coi-serviceworker.js", "package.json"):
        shutil.copy(web_dir / file, out / file)
    return out


def export_app(out_dir, app: Mapping, models: Mapping[str, object], *, pkg_dir, web_dir=None) -> Path:
    """:func:`write_bundle` and :func:`web_assets` into one folder that a static server can serve."""
    write_bundle(out_dir, app, models)
    return web_assets(out_dir, pkg_dir=pkg_dir, web_dir=web_dir)
