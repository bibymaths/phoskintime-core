"""``_core.petab_v1_to_v2`` on a small invented problem (nothing from data/): the converted problem has the v1
problem's objective at the same linear values; a refused problem raises and writes nothing. The comparison with
petab's converter is ``gates/petab_v2_writer.py``."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from phoskintime_core import _core

from conftest import ROOT  # noqa: F401  (the tests' folder is on the path)

SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="0.8" constant="true"/></listOfParameters>
    <listOfRules>
      <rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><cn>1</cn><apply><times/><ci>k</ci><ci>A</ci></apply></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>
"""


def write(folder: Path, transformation: str = "log10") -> Path:
    folder.mkdir()
    files = {
        "problem.yaml": "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- sbml_files: [model.xml]\n"
                        "  condition_files: [conditions.tsv]\n  measurement_files: [measurements.tsv]\n"
                        "  observable_files: [observables.tsv]\n",
        "model.xml": SBML,
        "conditions.tsv": "conditionId\tconditionName\nc0\tdata\n",
        "parameters.tsv": "parameterId\tparameterScale\tlowerBound\tupperBound\tnominalValue\testimate\n"
                          "k\tlog10\t0.001\t100\t0.7\t1\n",
        "observables.tsv": "observableId\tobservableFormula\tnoiseFormula\tobservableTransformation\n"
                           f"o\tA\t0.1\t{transformation}\n",
        "measurements.tsv": "observableId\tsimulationConditionId\ttime\tmeasurement\no\tc0\t1\t1.1\no\tc0\t2\t1.2\n",
    }
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder / "problem.yaml"


def test_converted_problem_has_the_same_objective(tmp_path: Path) -> None:
    v1 = write(tmp_path / "v1")
    v2 = Path(_core.petab_v1_to_v2(str(v1), str(tmp_path / "v2")))
    assert v2 == tmp_path / "v2" / "problem.yaml"
    assert not (tmp_path / "v2" / "conditions.tsv").exists()
    problems = [_core.Problem.from_petab(p) for p in (v1, v2)]
    values = [p.evaluate(p.to_scale([0.7]), rtol=1e-10, atol=1e-10) for p in problems]
    assert values[1]["nll"] == pytest.approx(values[0]["nll"], rel=1e-12)
    np.testing.assert_allclose(values[1]["residuals"], values[0]["residuals"], rtol=1e-12)


def test_refused_problem_writes_nothing(tmp_path: Path) -> None:
    v1 = write(tmp_path / "v1", transformation="sqrt")
    with pytest.raises(_core.UnsupportedError):
        _core.petab_v1_to_v2(str(v1), str(tmp_path / "v2"))
    assert not (tmp_path / "v2").exists()
