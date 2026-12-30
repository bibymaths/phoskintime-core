"""App bundles (`phoskintime_core.app`, pkt-app): writer, reader and schema, on the invented example of web/test."""
import copy
import json
from pathlib import Path

import pytest

from phoskintime_core import InvalidError, app

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "web" / "test" / "example"


def declaration() -> dict:
    return json.loads((EXAMPLE / "app.json").read_text(encoding="utf-8"))


def models() -> dict:
    return {name: (EXAMPLE / f"{name}.json").read_text(encoding="utf-8") for name in ("full", "no_phos")}


def validator():
    jsonschema = pytest.importorskip("jsonschema")
    from referencing import Registry, Resource

    schemas = [json.loads((ROOT / "schema" / f"{n}.schema.json").read_text(encoding="utf-8"))
               for n in ("pktbundle-1", "phoskintime-core-model-1")]
    registry = Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in schemas)
    jsonschema.Draft202012Validator.check_schema(schemas[0])
    return jsonschema.Draft202012Validator(schemas[0], registry=registry)


def test_round_trip_and_schema(tmp_path):
    out = tmp_path / "bundle"
    written = app.write_bundle(out, declaration(), models())
    assert written == app.read_bundle(out) == json.loads((out / "bundle.json").read_text(encoding="utf-8"))
    assert written["contract"] == app.CONTRACT
    schema = validator()
    schema.validate(written)
    model_schema = json.loads((ROOT / "schema" / "phoskintime-core-model-1.schema.json").read_text(encoding="utf-8"))
    import jsonschema

    for key, entry in written["models"].items():
        jsonschema.validate(json.loads((out / entry["file"]).read_text(encoding="utf-8")), model_schema)
    # the derived panel has its own document per variant, the others share the given one
    assert written["runs"]["mrna"] == {"full": "full", "no_phos": "no_phos"}
    assert written["models"][written["runs"]["inhibit"]["full"]]["rename"] == {"K": "K__base", "k_dephos": "k_dephos__base"}


@pytest.mark.parametrize("change", [
    lambda m: m.update(contract="pktbundle/2"),
    lambda m: m["app"].update(extra=1),
    lambda m: m["app"]["panels"][0]["simulation"].update(points=2001),
    lambda m: m["app"]["panels"][3]["simulation"]["derived"].update(K=["nope", 1]),
])
def test_schema_refuses(tmp_path, change):
    manifest = copy.deepcopy(app.write_bundle(tmp_path / "bundle", declaration(), models()))
    change(manifest)
    assert not validator().is_valid(manifest)


def test_writer_refuses(tmp_path):
    bad = declaration()
    bad["panels"][0]["curves"][0]["id"] = "nope"
    bad["panels"][0]["data"][0]["curve"] = "nope"
    with pytest.raises(InvalidError, match="no output"):
        app.write_bundle(tmp_path / "a", bad, models())
    assert not (tmp_path / "a").exists()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "x").write_text("")
    with pytest.raises(OSError, match="not empty"):
        app.write_bundle(tmp_path / "b", declaration(), models())


def test_export_holds_the_page(tmp_path):
    pkg = tmp_path / "pkg"
    for build in ("pkg-simd128", "pkg-scalar"):
        (pkg / build).mkdir(parents=True)
    out = app.export_app(tmp_path / "site", declaration(), models(), pkg_dir=pkg)
    for name in ("bundle.json", "index.html", "app/main.js", "app/style.css", "host/runtime.js", "serve.mjs",
                 "coi-serviceworker.js", "pkg-scalar"):
        assert (out / name).exists(), name
