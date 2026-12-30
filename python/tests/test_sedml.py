"""`phoskintime_core.sedml` and `.omex` on the invented decay model of the Rust tests (A -> B, rate k A)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phoskintime_core import _core, omex, sedml

FIXTURES = Path(__file__).resolve().parents[2] / "crates" / "pkt-standards" / "tests" / "fixtures"
SPEC = "http://identifiers.org/combine.specifications/"
TIMES = np.array([1.0, 1.5, 2.0, 2.5, 3.0])


def entries(document: str) -> list[dict]:
    return [{"location": "decay.xml", "format": SPEC + "sbml", "file": FIXTURES / "decay.xml"},
            {"location": "experiment.sedml", "format": SPEC + "sed-ml", "master": True, "text": document}]


def test_archive_and_run(tmp_path):
    path = tmp_path / "decay.omex"
    metadata = [{"about": ".", "description": "invented", "creators": [], "created": None, "modified": []}]
    omex.write(path, entries((FIXTURES / "decay.sedml").read_text(encoding="utf-8")), metadata)
    manifest = omex.read(path)
    assert [c["location"] for c in manifest["contents"]] == [".", "decay.xml", "experiment.sedml", "metadata.rdf"]
    assert manifest["metadata"] == metadata and manifest["unlisted"] == []
    omex.extract(path, tmp_path / "files")
    assert (tmp_path / "files" / "decay.xml").read_bytes() == (FIXTURES / "decay.xml").read_bytes()

    result = sedml.run(path, out_dir=tmp_path / "out")
    assert result["refused"] == []
    tables = {t["id"]: t for t in result["outputs"]}
    a = tables["course_report"]["columns"][1]
    assert a["label"] == "A"
    np.testing.assert_allclose(a["values"], 10 * np.exp(-0.5 * TIMES), rtol=1e-7)
    assert len(list((tmp_path / "out").rglob("*.csv"))) == 3


def test_documents_and_refusals(tmp_path):
    document = sedml.read(FIXTURES / "decay.sedml")
    for version in (3, 4):
        assert sedml.read(sedml.write(document, version))["version"] == version
    assert sedml.read(sedml.write(document)) == document
    path = tmp_path / "bad.omex"
    text = (FIXTURES / "decay.sedml").read_text(encoding="utf-8").replace("KISAO:0000019", "KISAO:0000029")
    omex.write(path, entries(text))
    with pytest.raises(_core.UnsupportedError, match="KISAO:0000029"):
        sedml.run(path)
    assert {r["id"] for r in sedml.run(path, keep_going=True)["refused"]}
    with pytest.raises(_core.UnsupportedError):
        omex.write(path, [{"location": "a", "format": "text/plain", "text": ""}])
