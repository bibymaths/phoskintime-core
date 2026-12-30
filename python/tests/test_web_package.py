"""ACCEPTANCE B9 E6: the installed package holds the JavaScript host, the server, the service worker and the runner."""
import re
from importlib.resources import files

FILES = ["host/isolation.js", "host/pool.js", "host/runtime.js", "host/store.js", "host/worker.js", "serve.mjs",
         "index.html", "app/bundle.js", "app/dom.js", "app/figure.js", "app/main.js", "app/panel.js", "app/plot.js",
         "app/quantities.js", "app/requests.js", "app/style.css",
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


def test_no_synchronous_wasm_compile():
    """A browser's main thread refuses a synchronous compile or instantiation of a module over 8 MB (Chromium), and
    the host runs there with ``workers: 0``: no shipped script may use one (web/test/smoke.mjs checks it at run time)."""
    web = files("phoskintime_core") / "_web"
    for name in (f for f in FILES if f != "package.json"):
        text = (web / name).read_text(encoding="utf-8")
        found = re.findall(r"initSync\s*\(|new\s+WebAssembly\.(?:Module|Instance)\b", text)
        assert not found, f"{name}: {found}"
