"""ACCEPTANCE B9 E6: the installed package holds the JavaScript host, the server, the service worker and the runner."""
from importlib.resources import files

FILES = ["host/isolation.js", "host/pool.js", "host/runtime.js", "host/store.js", "host/worker.js", "serve.mjs",
         "package.json", "coi-serviceworker.js", "node/run.mjs"]


def test_web_files_are_installed():
    web = files("phoskintime_core") / "_web"
    for name in FILES:
        f = web.joinpath(*name.split("/"))
        assert f.is_file(), name
        assert f.read_bytes(), name


def test_coi_serviceworker_keeps_its_licence():
    text = (files("phoskintime_core") / "_web" / "coi-serviceworker.js").read_text(encoding="utf-8")
    assert "MIT License" in text
    assert "Guido Zuidhof" in text
