"""Exporter: a PhosKinTime problem -> ``phoskintime-core-model/1``, from PhosKinTime's own plan.

    model, sbml_path = export_plan(problem, theta, eff, folder)

PhosKinTime is used read-only: ``exchange.sbml.plan_at`` (``make_plan`` on the problem's System at θ) and
``exchange.sbml_model.write_sbml`` write the official SBML record; the core model is translated from exactly that
file (``sbml_import.from_sbml``) and carries its sha256. The plan adds what the SBML does not say: PhosKinTime's
state order (``ExportPlan.state_map``) and the knots of the drives (``raw_kinase_grid``, the TF data drives), where the
integrator stops. No family name and no ``model_code`` is written: the mechanism is recorded by its file's sha256.
An SBML construct the format cannot express is refused by name (``sbml_import.Unsupported``).
"""
from __future__ import annotations

import json
from pathlib import Path

from phoskintime_core.sbml_import import FORMAT, Unsupported, from_sbml, sha256_text  # noqa: F401

EXPORTER = "phoskintime_core.export/1"


def _phoskintime_version() -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("phoskintime")
    except PackageNotFoundError:
        return None


def plan_extras(plan) -> dict:
    """What the plan adds to the SBML: state order, drive knots, the mechanism file's sha256."""
    knots: set[float] = set()
    if getattr(plan, "kinases", None) and getattr(plan, "raw_kinase_grid", None):
        knots |= {float(t) for t in plan.raw_kinase_grid}
    for _key, value in (getattr(plan, "tf_drives", None) or {}).items():
        knots |= {float(t) for t in value[0]}
    mech = dict(getattr(plan, "mechanism", None) or {})
    # the file's sha256 only: its name is often a family name ("distributive.toml"), which the format never carries
    mechanism = {k: mech[k] for k in ("sha256",) if k in mech}
    return {
        "id": "model",  # the SBML id is phoskintime_<family>: never carried
        "state_order": list(plan.state_map),
        "breakpoints": sorted(knots),
        "source": {"phoskintime_version": _phoskintime_version() or "unknown", "exporter": EXPORTER,
                   "mechanism": mechanism},
    }


def export_plan(problem, theta, eff: dict, folder: str | Path) -> tuple[dict, Path]:
    """Write ``model.xml`` (PhosKinTime's SBML of the plan at θ) and ``model.core.json`` into ``folder``.

    Returns:
        (core model, SBML path).

    Raises:
        Unsupported: a construct the core format cannot express, by name.
        ValueError: the SBML PhosKinTime wrote has errors.
    """
    from phoskintime.networkmodel.exchange import sbml_model as sm
    from phoskintime.networkmodel.exchange.sbml import plan_at

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plan, start, _fitted = plan_at(problem, theta, eff)
    sbml_path = folder / "model.xml"
    result = sm.write_sbml(plan, start, sbml_path)
    if result.get("errors"):
        raise ValueError(f"{sbml_path}: {result['errors']} SBML errors")
    model = from_sbml(sbml_path, extras=plan_extras(plan))
    # the hash is of the file as written (from_sbml hashes the text it read)
    assert model["source"]["sbml_sha256"] == sha256_text(sbml_path.read_text(encoding="utf-8"))
    write(model, folder / "model.core.json")
    return model, sbml_path


def write(model: dict, path: str | Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    return path


def read(path: str | Path) -> dict:
    from phoskintime_core.sbml_import import validate

    model = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(model)
    return model
