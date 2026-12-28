"""R1, the equation report (ACCEPTANCE.md 2026-12-28): ``phoskintime_core.report`` against ``sbmlsim.report``.

1. ``write_equations``: PhosKinTime's own function (from a ``git archive`` of its checkout, never the checkout itself)
   on an invented run of each of the four model families, once with ``sbmlsim.report`` and once with the core's
   modules put under those names; its ``.tex`` and ``.typ`` files byte for byte, and the PDFs of the ``.typ`` (each
   side's own ``compile_pdf``).
2. Invented documents covering every element and escape case, seeded random documents, the errors, ``block()``, and
   every Unicode scalar value through the escapes.
3. pdflatex on the ``.tex`` files; pdftotext on the PDFs (whitespace normalised).
4. The built module holds no GPL font.

Run: ``.ref-env-074/bin/python -I -B gates/r1_report.py --lib <libpkt_py.so> --phoskintime <checkout>``
(``--lib``: ``cargo build --release --manifest-path crates/pkt-py/Cargo.toml --features extension-module``;
``--pdftotext``: a command, e.g. ``ssh -o BatchMode=yes HOST pdftotext``). Writes ``gates/results/r1_report.json``;
work under ``runs/r1_report/`` (ignored).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "runs" / "r1_report"
FAMILIES = ("distributive", "sequential", "combinatorial", "saturation")

# Every character the renderers treat on their own, and neighbours of those rules.
SPECIAL = ("\\{}$&#%_^~*@<>[]`=/;().\"'|!?+-:, \n\r\t"
           "αβγΓδΔεζηθΘκλΛμµνξπΠρσΣτφΦχψΨωΩ∞±∓×·÷≤≥≠≈∼→←↔−√∑∫∂∈°⁰¹²³⁴⁵⁶⁷⁸⁹⁻₀₁₂₃"
           "\u00a0\u2009\u2013\u2014\u2018\u2019\u201c\u201d\u2026\u2030"
           "äöüÄÖÜßéàçñøåŁłŽžĳŉſµªº×ƒǅﬁ½Ⅳ①ℕ™㎛Ａａ！～⁴ǈḂẛ가中😀\x1c\x1f\u2028\u3000\ufeff")


def build_modules(backend: str):
    name = {"ref": "sbmlsim.report", "core": "phoskintime_core.report"}[backend]
    return importlib.import_module(f"{name}.document"), importlib.import_module(f"{name}.render")


def stage(lib: Path) -> Path:
    """The package with the built module in it."""
    site = WORK / "site"
    shutil.rmtree(site, ignore_errors=True)
    shutil.copytree(ROOT / "python" / "phoskintime_core", site / "phoskintime_core",
                    ignore=shutil.ignore_patterns("__pycache__", "*.so"))
    shutil.copy(lib, site / "phoskintime_core" / "_core.abi3.so")
    return site


def checkout(source: Path) -> tuple[Path, str]:
    """The tracked files of the checkout's HEAD, extracted into the work directory."""
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()
    dest = WORK / f"phoskintime-{head[:12]}"
    if not (dest / ".complete").is_file():
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        data = subprocess.run(["git", "-C", str(source), "archive", head], check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            tar.extractall(dest, filter="data")
        (dest / ".complete").write_text(head)
    return dest, head


# ------------------------------------------------------------------------------------ workers (own process each)

def worker_fit(pk: Path, family: str) -> None:
    """One invented run: the synthetic network, fitted, with a Laplace posterior (as PhosKinTime's tests build it)."""
    sys.path.insert(0, str(pk))
    from tests.cov_analysis_helpers import RUN_FLAGS
    from tests.synthetic_network import run_networkmodel

    folder = WORK / "fit" / family
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    out, conf, rc = run_networkmodel(folder, flags=RUN_FLAGS, model=family,
                                     settings={"n_starts": 2, "laplace_draws": 20,
                                               "initial_condition_policy": '"data"'})
    if rc != 0:
        raise SystemExit(f"fit of {family} failed:\n{(folder / 'run.log').read_text()[-3000:]}")
    (folder / "done.json").write_text(json.dumps({"out": str(out), "conf": str(conf)}))


def worker_equations(pk: Path, site: Path, family: str, backend: str) -> None:
    """PhosKinTime's ensemble analysis with output "equations" only, without pdflatex (so the Typst path writes
    equations.typ and compiles it)."""
    sys.path[:0] = [str(pk), str(site)]
    calls = {"tex": 0, "typ": 0, "pdf_seconds": []}
    doc_module, render = build_modules(backend)
    if backend == "core":
        sys.modules["sbmlsim.report.document"] = doc_module
        sys.modules["sbmlsim.report.render"] = render
    original_tex, original_typ, original_pdf = (render.LaTeXRenderer.render_standalone, render.TypstRenderer.render,
                                                render.compile_pdf)

    def tex(self, document):
        calls["tex"] += 1
        return original_tex(self, document)

    def typ(self, document):
        calls["typ"] += 1
        return original_typ(self, document)

    def pdf(*args, **kwargs):
        start = time.perf_counter()
        out = original_pdf(*args, **kwargs)
        calls["pdf_seconds"].append(time.perf_counter() - start)
        return out

    render.LaTeXRenderer.render_standalone, render.TypstRenderer.render, render.compile_pdf = tex, typ, pdf
    which = shutil.which
    shutil.which = lambda name, *a, **k: None if name == "pdflatex" else which(name, *a, **k)

    from phoskintime.networkmodel.analysis import posterior_ensemble as pe
    from tests import cov_analysis_helpers as H

    run = json.loads((WORK / "fit" / family / "done.json").read_text())
    folder = WORK / "equations" / backend / family
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    settings = {"proteins": "all", "source": "laplace", "horizon_h": 1.0, "n_points": 5, "spacing": "log",
                "n_draws": 3, "quantiles": [0.025, 0.5, 0.975], "sites": "all", "outputs": ["equations"],
                "chunk_points": 25, "seed": 0}
    conf = folder / "ens.toml"
    conf.write_text("[analysis.ensemble]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items()))
    out = folder / "out"
    with H.run_mode(Path(run["out"])):
        rc = pe.main(["--run", run["out"], "--conf", str(conf), "--run-conf", run["conf"], "--out", str(out)])
    record = json.loads((out / "methods_and_diagnostics.json").read_text())
    equations = record["draw_sets"][0].get("equations", {}) if record["draw_sets"] else {}
    proteins = {}
    for protein in record["proteins"]:
        files = {ext: out / protein / f"equations.{ext}" for ext in ("tex", "typ", "pdf")}
        if files["tex"].is_file():
            entry = equations.get(protein, {})
            proteins[protein] = {**{k: entry.get(k) for k in ("engine", "n_odes", "n_rates", "n_assignments")},
                                 "files": {k: str(v) for k, v in files.items() if v.is_file()}}
    (folder / "result.json").write_text(json.dumps({"rc": rc, "proteins": proteins, "calls": calls,
                                                    "skipped": [s["why"] for s in record["skipped"]]}))


def spawn(args: list[str], log: Path, env: dict) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as f:
        rc = subprocess.run([sys.executable, "-I", "-B", __file__, *args], stdout=f, stderr=subprocess.STDOUT,
                            env=env).returncode
    if rc != 0:
        raise RuntimeError(f"worker {args} failed:\n{log.read_text()[-3000:]}")


# ------------------------------------------------------------------------------------------- invented documents

def covering_documents(d, refs) -> dict:
    """Documents (built from the model ``d``) over every element and escape case."""
    pieces = [SPECIAL[i:i + 7] for i in range(0, len(SPECIAL), 7)]
    every_text = d.Document(SPECIAL, (
        d.Section(SPECIAL, (
            d.p(SPECIAL), d.p(d.Code(SPECIAL)), *(d.p(x) for x in SPECIAL), *(d.p(d.Code(x)) for x in pieces),
            d.Table((d.Text(SPECIAL),), tuple(pieces[:3]),
                    ((pieces[3], d.Code(pieces[4]), d.Text(pieces[5])),
                     (d.Code(SPECIAL), SPECIAL, d.Math("x", "x"))), label="tab:s"),
            d.Figure(SPECIAL + ".png", (d.Text(SPECIAL),), "fig:s"),
        ), label="sec:s"),
    ))
    follows = (";", ";x", "(", "(a)", ".", ".a", ".a1", "._", ".1", ". a", "..", ".é", ".α", ".ª", "[", "{", "x", "",
               " (", "#", ".ℕ", ".\u2118", ".\u309b", ".\u037a")
    calls = (d.Code("c"), d.Cite(("k1",)), d.Cite(("k1", "k2")), d.Cite(()), d.Ref("sec:a"), d.Math("m", " m "),
             d.Text("t"))
    after_call = d.Document("after", (
        d.Section("A", tuple(d.p(c, f) for c in calls for f in follows), label="sec:a"),
        d.Section("B", tuple(d.p(f, c, f, c) for c in calls for f in follows)),
    ))
    paths = ("a.svg", "a.SVG", "./x//y.Svg", ".svg", "..svg", "a..svg", "a.b.svg", "/abs/p.png", "//x.svg",
             "///x.svg", "", ".", "./.", "x.svg/", "a.svg.", "dir.svg/a", "a b.png", "q\"uote\\.png", "n\nl\r\t.png",
             "../up.svg", "a/.svg", "a/..", "é.svg", "plot.svgz", "sVg")
    figures = d.Document("figures", tuple(d.Figure(x, (d.Text("c"),), f"fig:{i}") for i, x in enumerate(paths)))
    equations = d.Document("equations", tuple(
        d.Equation(f"{w}a = b{w}", f"{w}a = b{w}", label="" if i % 2 else f"eq:{i}")
        for i, w in enumerate(("", " ", "\n", "\t \n", "\u00a0", "\x1c", "\x1f\x1d", "\u2028", "\u3000", "\ufeff",
                               "\x85", "\u200b", "\x0b\x0c"))))
    header = ("p", "q", "r")
    row = ("1", d.Code("2"), d.Math("3", " 3 "))
    tables = d.Document("tables", (
        d.Table((), header, (), label="tab:empty"),
        d.Table((), (), (), label="tab:none"),
        d.Table((), (), ((),), label=""),
        *(d.Table((d.p("caption").content), header, (row, row), label=f"tab:{a}", align=a)
          for a in ("", "lrc", "ccc", "rll")),
        d.Table((d.Code("x"), d.Text(".y"), d.Ref("tab:lrc")), ("one",),
                ((d.Ref("tab:ccc"),), (d.Cite(("k",)),), ("",), (d.Text(";"),), (d.Math("a_1", "a_1"),)),
                label="tab:one"),
    ))
    nested = d.Document("nested", (
        d.Section("empty", ()),
        d.Section("l1", (d.Section("l2", (d.Section("l3", (d.Section("l4", (d.Section("l5", (), level=5),), level=4),),
                                                      level=3),), level=2, label="sec:2"),), level=1, label="sec:1"),
        d.Section("zero", (d.p(d.Ref("sec:1"), " ", d.Ref("sec:2"), d.Ref("eq:n"), d.Ref("tab:n"), d.Ref("fig:n")),),
                  level=0),
        d.Section("negative", (), level=-3),
        d.Section("nine", (), level=9),
        d.Section("deep", (d.Equation("x", "x", label="eq:n"), d.Table((), ("h",), (), label="tab:n"),
                           d.Figure("f.png", (), "fig:n"), d.p(), d.p("")), label=""),
    ))
    bibliography = d.Document("cited", (d.p("a ", d.Cite(("key1", "key2")), ".x"),), references=refs)
    return {"every_text": every_text, "after_call": after_call, "figures": figures, "equations": equations,
            "tables": tables, "nested": nested, "bibliography": bibliography, "empty": d.Document("", ()),
            "empty_paragraphs": d.Document("e", (d.p(), d.p(""), d.p()))}


def compilable_document(d, refs):
    """A document which pdflatex and Typst both compile, over every element and the escape tables."""
    text_symbols = SPECIAL.split("\n")[0] + ("αβγΓδΔεζηθΘκλΛμµνξπΠρσΣτφΦχψΨωΩ∞±∓×·÷≤≥≠≈∼→←↔−√∑∫∂∈°⁰¹²³⁴⁵⁶⁷⁸⁹⁻₀₁₂₃"
                                             "\u00a0\u2009\u2013\u2014\u2018\u2019\u201c\u201d\u2026äöüÄÖÜßéàçñ½ﬁ")
    words = " ".join(["phosphorylation"] * 12)
    rows = tuple((f"k_{i} [S_{i}]", f"{i * 1.25:.4g}", d.Code(f"A_i[{i}]"), d.Math(r"\beta_1", "beta_1"))
                 for i in range(120))
    return d.Document("Invented report: k_1 & α → β, 100 % [x] #1", (
        d.p("Text with ", d.Code("code_1[a]"), ".field; ", d.Math(r"a_1 + \frac{b}{c}", "a_1 + b/c"), " see ",
            d.Ref("tab:long"), ", ", d.Ref("eq:ode"), ", ", d.Ref("fig:one"), ", ", d.Ref("sec:sym"), " and ",
            d.Cite(("key1", "key2")), ". " + words),
        d.Section("Symbols & escapes", (
            d.p(text_symbols),
            d.p(d.Code("a_b^c~d\\e{f}$g&h#i%j")),
            d.p(";semi (paren) .dot [bracket] <angle> @at =eq /slash *star* `tick`"),
        ), label="sec:sym"),
        d.Section("Equations", (
            d.Equation("\\begin{aligned}\n\\dot{x} &= -k_1 x \\\\\n &\\quad + k_2 y\n\\end{aligned}",
                       "dot(x) &= -k_1 x \\\n &quad + k_2 y", label="eq:ode"),
            d.Equation(r"v = \frac{V_{\mathrm{max}} S}{K_m + S}", "v = (V_\"max\" S)/(K_m + S)", label="eq:mm"),
            d.Section("Sub", (d.p("none"), d.Section("Subsub", (d.p("x"),), level=3)), level=2),
        ), label="sec:eq"),
        d.Table(d.p("A table longer than a page, ", d.Code("tab_1")).content, ("name", "value", "id", "symbol"), rows,
                label="tab:long"),
        d.Table((d.Text("Centred"),), ("a", "b"), (("1", "2"),), label="tab:c", align="cc"),
        d.Figure("figure.png", (d.Text("An invented figure"),), "fig:one"),
    ), references=refs)


def outcome(call):
    try:
        return "ok", call()
    except Exception as e:  # noqa: BLE001 (the error is the thing compared)
        return type(e).__name__, str(e)


def outputs(backend: str, document) -> dict:
    _, r = build_modules(backend)
    out = {"latex": outcome(lambda: r.LaTeXRenderer().render(document)),
           "standalone": outcome(lambda: r.LaTeXRenderer().render_standalone(document)),
           "typst": outcome(lambda: r.TypstRenderer().render(document))}
    for name, cls in (("latex_block", r.LaTeXRenderer), ("typst_block", r.TypstRenderer)):
        out[name] = [outcome(lambda b=b: cls().block(b)) for b in document.blocks]
        renderer = cls()
        outcome(lambda: renderer.render(document))
        out[name + "_after_render"] = [outcome(lambda b=b: renderer.block(b)) for b in document.blocks]
    return out


def error_documents(d) -> dict:
    eq = d.Equation("x", "x", label="a")
    return {
        "duplicate": d.Document("t", (eq, d.Table((), ("h",), (), label="a"))),
        "duplicate_same_block": d.Document("t", (eq, eq)),
        "duplicate_nested": d.Document("t", (d.Section("s", (eq,), label="a"),)),
        "unknown": d.Document("t", (d.p(d.Ref("nowhere")),)),
        "unknown_in_caption": d.Document("t", (d.Table((d.Ref("z"),), ("h",), (), label="t"),)),
        "unknown_in_cell": d.Document("t", (d.Table((), ("h",), ((d.Ref("z"),),), label="t"),)),
        "unknown_span": d.Document("t", (d.Paragraph((3,)),)),
        "unknown_block": d.Document("t", ("not a block",)),
    }


def construction_errors(d) -> list:
    return [outcome(lambda: d.Table((), ("a", "b"), (), label="t", align="l")),
            outcome(lambda: d.Table((), ("a",), (), label="t", align="x")),
            outcome(lambda: d.Table((), ("a",), (("1", "2"),), label="t"))]


def random_document(d, rng: random.Random):
    pool = SPECIAL + "abcXYZ019" * 20

    def word() -> str:
        return "".join(rng.choice(pool) for _ in range(rng.randrange(0, 9)))

    def span(labels: list):
        kind = rng.randrange(6 if labels else 5)
        if kind == 0:
            return d.Text(word())
        if kind == 1:
            return d.Code(word())
        if kind == 2:
            return d.Math(word(), word())
        if kind == 3:
            return d.Cite(tuple(word() for _ in range(rng.randrange(3))))
        if kind == 4:
            return d.Text(rng.choice((";", "(", ".a", ".", "[", ""))+ word())
        return d.Ref(rng.choice(labels))

    def spans(labels):
        return tuple(span(labels) for _ in range(rng.randrange(5)))

    labels: list[str] = []
    count = 0

    def block(depth: int):
        nonlocal count
        kind = rng.randrange(5 if depth < 3 else 4)
        count += 1
        label = "" if rng.random() < 0.4 else f"l:{count}"
        if kind == 0:
            return d.Paragraph(spans(labels))
        if label:
            labels.append(label)
        if kind == 1:
            return d.Equation(word(), word(), label=label)
        if kind == 2:
            n = rng.randrange(4)
            rows = tuple(tuple(word() if rng.random() < 0.5 else span(labels) for _ in range(n))
                         for _ in range(rng.randrange(4)))
            align = "".join(rng.choice("lrc") for _ in range(n)) if rng.random() < 0.5 else ""
            return d.Table(spans(labels), tuple(word() for _ in range(n)), rows, label=label, align=align)
        if kind == 3:
            return d.Figure(rng.choice(("", "./", "a/", "//", "/")) + word() + rng.choice(("", ".svg", ".SVG", "/")),
                            spans(labels), label)
        return d.Section(word(), tuple(block(depth + 1) for _ in range(rng.randrange(4))),
                         level=rng.randrange(-1, 7), label=label)

    blocks = tuple(block(0) for _ in range(rng.randrange(6)))
    return d.Document(word(), blocks)


def scalar_values() -> dict:
    """Every Unicode scalar value through the escapes and the rule after a call."""
    every = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    out = {"code_points": len(every)}
    _, ref = build_modules("ref")
    _, core = build_modules("core")
    for name in ("escape_latex", "escape_typst"):
        a, b = getattr(ref, name), getattr(core, name)
        out[name] = [f"U+{ord(c):04X}" for c in every if a(c) != b(c)]
    results = {}
    for backend in ("ref", "core"):
        d, r = build_modules(backend)
        renderer = r.TypstRenderer()
        results[backend] = [renderer.block(d.p(d.Code("x"), "." + c)) for c in every]
    out["after_call"] = [f"U+{ord(c):04X}" for c, a, b in zip(every, results["ref"], results["core"]) if a != b]
    return out


# ------------------------------------------------------------------------------------------- PDF and pdflatex

def pdf_text(command: list[str], pdf: Path) -> str:
    out = subprocess.run([*command, str(pdf), "-"], check=True, capture_output=True, timeout=300).stdout
    return " ".join(out.decode("utf-8").split())


def pdflatex(tex: Path) -> tuple[bool, str]:
    for _ in range(2):  # longtable needs two passes
        proc = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=tex.parent,
                              capture_output=True, text=True, errors="replace", timeout=300)
        if proc.returncode != 0:
            return False, proc.stdout[-600:].replace(str(ROOT), ".")
    return True, ""


def png(path: Path) -> None:
    """A small grey square."""
    import struct
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    n = 64
    raw = b"".join(b"\x00" + bytes([128]) * n for _ in range(n))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def gpl_font(lib: Path) -> dict:
    """Whether bytes of the GPL font of typst-assets (NewCM10-Regular) are in the module; a bundled font as the
    control that the search finds fonts."""
    home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    fonts = sorted(home.glob("registry/src/*/typst-assets-0.15.1/files/fonts"))
    if not fonts:
        return {"status": "not run", "why": "typst-assets 0.15.1 is not in the cargo registry"}
    data = lib.read_bytes()

    def present(name: str) -> bool:
        font = (fonts[0] / name).read_bytes()
        return font[len(font) // 2:][:4096] in data

    control, gpl = present("LibertinusSerif-Regular.otf"), present("NewCM10-Regular.otf")
    return {"status": "pass" if control and not gpl else "fail", "control_found": control, "gpl_font_found": gpl}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", type=Path)
    parser.add_argument("--phoskintime", type=Path)
    parser.add_argument("--pdftotext", default=shutil.which("pdftotext"))
    parser.add_argument("--documents", type=int, default=3000, help="seeded random documents")
    parser.add_argument("--reuse-runs", action="store_true", help="keep the invented runs of an earlier call")
    parser.add_argument("--worker", nargs="+")
    args = parser.parse_args()
    if args.worker:
        kind, pk, *rest = args.worker
        if kind == "fit":
            worker_fit(Path(pk), rest[0])
        else:
            worker_equations(Path(pk), Path(rest[0]), rest[1], rest[2])
        return

    WORK.mkdir(parents=True, exist_ok=True)
    lib = args.lib.resolve()
    site = stage(lib)
    pk, head = checkout(args.phoskintime.resolve())
    env = dict(os.environ, PYTHONPATH=str(pk), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    result: dict = {"gate": "R1", "date": time.strftime("%Y-%m-%d"), "phoskintime_commit": head,
                    "reference": "sbmlsim.report " + importlib.metadata.version("sbmlsim")}
    differences: list[str] = []

    # 1. write_equations
    families, pairs = {}, []
    for family in FAMILIES:
        if not (args.reuse_runs and (WORK / "fit" / family / "done.json").is_file()):
            print(f"fit {family}", flush=True)
            spawn(["--worker", "fit", str(pk), family], WORK / "logs" / f"fit_{family}.log", env)
        sides = {}
        for backend in ("ref", "core"):
            print(f"equations {family} {backend}", flush=True)
            spawn(["--worker", "equations", str(pk), str(site), family, backend],
                  WORK / "logs" / f"equations_{family}_{backend}.log", env)
            sides[backend] = json.loads((WORK / "equations" / backend / family / "result.json").read_text())
        ref, core = sides["ref"], sides["core"]
        entry = {"proteins": sorted(ref["proteins"]), "tex_equal": 0, "typ_equal": 0, "engine": [],
                 "equations": {k: sum(p[k] or 0 for p in ref["proteins"].values())
                               for k in ("n_odes", "n_rates", "n_assignments")},
                 "renderer_calls": {s: {k: sides[s]["calls"][k] for k in ("tex", "typ")} for s in sides}}
        if sorted(ref["proteins"]) != sorted(core["proteins"]):
            differences.append(f"{family}: proteins differ")
        for protein, a in ref["proteins"].items():
            b = core["proteins"].get(protein, {"files": {}, "engine": None})
            entry["engine"] = sorted({*entry["engine"], str(a["engine"]), str(b["engine"])})
            for ext in ("tex", "typ"):
                same = (ext in a["files"] and ext in b["files"]
                        and Path(a["files"][ext]).read_bytes() == Path(b["files"][ext]).read_bytes())
                entry[f"{ext}_equal"] += same
                if not same:
                    differences.append(f"{family}/{protein}.{ext} differs or is missing")
            pairs.append((f"{family}/{protein}", a["files"], b["files"]))
        families[family] = entry
    documents = len(pairs)
    result["write_equations"] = {
        "families": families, "documents": documents,
        "status": "pass" if documents and all(f["tex_equal"] == f["typ_equal"] == len(f["proteins"])
                                              and f["renderer_calls"]["core"]["tex"] == len(f["proteins"])
                                              for f in families.values()) else "fail"}

    # 2. invented documents
    sys.path.insert(0, str(site))
    from sbmlsim.report.references import Reference, write_bibliography

    refs = tuple(Reference(f"key{i}", "software", {"author": "Invented, Name", "title": f"Invented tool {i}",
                                                   "year": "2000", "note": "1.0"}) for i in (1, 2))
    built = {}
    for backend in ("ref", "core"):
        d, _ = build_modules(backend)
        rng = random.Random(20261228)
        built[backend] = {**covering_documents(d, refs), "compilable": compilable_document(d, refs),
                          **error_documents(d),
                          **{f"random{i}": random_document(d, rng) for i in range(args.documents)}}
    compared, unequal, errors = 0, [], {}
    for name, document in built["ref"].items():
        a, b = outputs("ref", document), outputs("core", built["core"][name])
        for key in a:
            left, right = a[key], b[key]
            compared += len(left) if isinstance(a[key], list) else 1
            if left != right:
                unequal.append(f"{name}:{key}")
        if name in error_documents(build_modules("ref")[0]):
            errors[name] = a["typst"][0]
    made = [construction_errors(build_modules(s)[0]) for s in ("ref", "core")]
    compared += len(made[0])
    if made[0] != made[1]:
        unequal.append("construction errors")
    differences += unequal
    result["invented_documents"] = {"documents": len(built["ref"]), "seeded_random": args.documents,
                                    "outputs_compared": compared, "unequal": unequal[:40],
                                    "unequal_count": len(unequal), "errors": errors,
                                    "status": "pass" if not unequal else "fail"}
    print("scalar values", flush=True)
    scalars = scalar_values()
    bad = {k: v for k, v in scalars.items() if k != "code_points" and v}
    assigned = {k: sum(unicodedata.category(chr(int(x[2:], 16))) != "Cn" for x in v) for k, v in bad.items()}
    result["unicode"] = {"code_points": scalars["code_points"],
                         "unequal": {k: {"count": len(v), "assigned_in_reference": assigned[k], "first": v[:20]}
                                     for k, v in bad.items()},
                         "reference_unicode": unicodedata.unidata_version,
                         "status": "pass" if not bad else "fail"}

    # 3. pdflatex and the PDFs
    invented = WORK / "invented"
    shutil.rmtree(invented, ignore_errors=True)
    for backend in ("ref", "core"):
        folder = invented / backend
        folder.mkdir(parents=True)
        png(folder / "figure.png")
        write_bibliography(refs, folder)
        _, r = build_modules(backend)
        document = built[backend]["compilable"]
        (folder / "equations.tex").write_text(r.LaTeXRenderer().render_standalone(document), encoding="utf-8")
        (folder / "equations.typ").write_text(r.TypstRenderer().render(document), encoding="utf-8")
        r.compile_pdf(folder / "equations.typ", folder / "equations.pdf")
    pairs.append(("invented/compilable", *({e: str(invented / b / f"equations.{e}") for e in ("tex", "typ", "pdf")}
                                           for b in ("ref", "core"))))

    if shutil.which("pdflatex"):
        compiled, failed = 0, []
        tex_dir = WORK / "pdflatex"
        shutil.rmtree(tex_dir, ignore_errors=True)
        for name, _, core_files in pairs:
            folder = tex_dir / name
            folder.mkdir(parents=True)
            png(folder / "figure.png")
            shutil.copy(core_files["tex"], folder / "equations.tex")
            ok, log = pdflatex(folder / "equations.tex")
            compiled += ok
            if not ok:
                failed.append({"id": name, "log": log})
        result["pdflatex"] = {"documents": len(pairs), "compiled": compiled, "failed": failed,
                              "status": "pass" if not failed else "fail"}
    else:
        result["pdflatex"] = {"status": "not run", "why": "pdflatex not installed"}

    sizes, texts = {}, {}
    command = shlex.split(args.pdftotext) if args.pdftotext else None
    equal, unequal_text = 0, []
    for name, a, b in pairs:
        if "pdf" not in a or "pdf" not in b:
            unequal_text.append(f"{name}: a PDF is missing")
            continue
        sizes[name] = {"ref_bytes": Path(a["pdf"]).stat().st_size, "core_bytes": Path(b["pdf"]).stat().st_size}
        if command:
            left, right = pdf_text(command, Path(a["pdf"])), pdf_text(command, Path(b["pdf"]))
            texts[name] = len(right)
            if left == right and right:
                equal += 1
            else:
                unequal_text.append(name)
    if command:
        result["pdftotext"] = {"documents": len(pairs), "equal": equal, "unequal": unequal_text,
                               "characters": sum(texts.values()),
                               "status": "pass" if equal == len(pairs) else "fail"}
        differences += [f"pdf text: {x}" for x in unequal_text]
    else:
        result["pdftotext"] = {"status": "not run", "why": "pdftotext not installed"}

    # compile time of one .typ, both compilers, alternating, median
    times = {}
    for label, name in (("write_equations", pairs[0][0]), ("compilable", "invented/compilable")):
        _, a, b = next(x for x in pairs if x[0] == name)
        samples = {"ref": [], "core": []}
        for _ in range(7):
            for backend, files in (("ref", a), ("core", b)):
                _, r = build_modules(backend)
                start = time.perf_counter()
                r.compile_pdf(Path(files["typ"]), WORK / f"timing_{backend}.pdf")
                samples[backend].append(time.perf_counter() - start)
        times[label] = {"document": name, **{f"{k}_median_ms": round(1e3 * statistics.median(v), 2)
                                             for k, v in samples.items()}, **sizes.get(name, {})}
    result["pdf"] = {"sizes_total": {k: sum(s[k] for s in sizes.values()) for k in ("ref_bytes", "core_bytes")},
                     "compile": times, "cpus": len(os.sched_getaffinity(0)),
                     "load_1min": round(os.getloadavg()[0], 2)}

    # 4. fonts
    result["gpl_font"] = gpl_font(lib)
    result["module"] = {"bytes": lib.stat().st_size, "sha256": hashlib.sha256(lib.read_bytes()).hexdigest()}
    result["differences"] = differences[:60]
    causes = {}
    if any(x.startswith("duplicate") and x.endswith("_after_render") for x in differences):
        causes["duplicate*:*_after_render"] = (
            "block() on a renderer whose render() has just raised: sbmlsim.report keeps the part of the labels it had "
            "indexed, the core keeps nothing of a failed render and indexes the block alone. No file is written "
            "either way.")
    if bad:
        causes["unicode"] = (
            "code points unassigned in the reference's Unicode (its Python) and assigned in the newer tables of the "
            "Rust crates (unicode-normalization, unicode-ident); 'assigned_in_reference' counts the others.")
    result["causes"] = causes
    out = ROOT / "gates" / "results" / "r1_report.json"
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v.get("status") for k, v in result.items() if isinstance(v, dict) and "status" in v}))


if __name__ == "__main__":
    main()
