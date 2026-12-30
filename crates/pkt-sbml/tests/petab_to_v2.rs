//! The PEtab v1 to v2 writer on small invented problems: the written tables, the converted problem's objective and
//! the refusals. The comparison with `petab`'s converter is `gates/petab_v2_writer.py`.

use pkt_problem::problem::Problem;
use pkt_sbml::json::dumps;
use pkt_sbml::{from_petab, petab_v1_to_v2, Error};
use pkt_sim::solver::SimOptions;
use std::path::{Path, PathBuf};

const SBML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="0.8" constant="true"/>
      <parameter id="u" value="1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><ci>u</ci><apply><times/><ci>k</ci><ci>A</ci></apply></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>
"#;

fn t(s: &str) -> String {
    s.replace('|', "\t")
}

fn v1(name: &str, observables: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pkt_to_v2_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    let files = [
        ("problem.yaml", "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- sbml_files: [model.xml]\n  condition_files: [conditions.tsv]\n  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n".to_string()),
        ("model.xml", SBML.to_string()),
        ("conditions.tsv", t("conditionId|conditionName|u\nrest|r|0.5\nhigh|h|3\n")),
        ("parameters.tsv", t("parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|log10|0.001|100|0.7|1\nsd|lin|0.001|10|0.2|1\n")),
        ("observables.tsv", t(observables)),
        ("measurements.tsv", t("observableId|simulationConditionId|preequilibrationConditionId|time|measurement\no|high|rest|1|2.4\no|high|rest|2|3.1\n")),
    ];
    for (f, text) in files {
        std::fs::write(d.join(f), text).expect("write");
    }
    d
}

const OBS: &str = "observableId|observableFormula|noiseFormula|observableTransformation\no|A|sd|log10\n";

fn nll(dir: &Path) -> f64 {
    let doc = from_petab(dir.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let p = Problem::from_json(&dumps(&doc)).expect("problem");
    let o = SimOptions { rtol: 1e-10, atol: 1e-10, ..SimOptions::default() };
    p.jacobian_auto(&p.x_nominal(), &o).expect("jacobian").0.nll
}

#[test]
fn writes_the_v2_tables_and_keeps_the_objective() {
    let d = v1("ok", OBS);
    let out = d.join("v2");
    let yaml = petab_v1_to_v2(&d.join("problem.yaml"), &out).expect("convert");
    assert_eq!(yaml, out.join("problem.yaml"));
    let read = |f: &str| std::fs::read_to_string(out.join(f)).expect(f);
    assert_eq!(read("model.xml"), SBML);
    assert_eq!(read("conditions.tsv"), t("conditionId|targetId|targetValue\nrest|u|0.5\nhigh|u|3.0\n").replace("3.0", "3.0"));
    assert_eq!(
        read("experiments.tsv"),
        t("experimentId|time|conditionId\nexperiment__rest___high|-inf|rest\nexperiment__rest___high|0.0|high\n")
    );
    assert_eq!(
        read("parameters.tsv"),
        t("parameterId|lowerBound|upperBound|nominalValue|estimate|priorParameters\nk|0.001|100|0.7|true|\nsd|0.001|10|0.2|true|\n")
    );
    assert_eq!(
        read("observables.tsv"),
        t("observableId|observableFormula|noiseFormula|noiseDistribution|observablePlaceholders|noisePlaceholders\no|A|log(10) * (sd)|log-normal||\n")
    );
    assert_eq!(read("measurements.tsv"), t("experimentId|observableId|time|measurement\nexperiment__rest___high|o|1|2.4\nexperiment__rest___high|o|2|3.1\n"));
    let (a, b) = (nll(&d), nll(&out));
    assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "nll v1 {a} != v2 {b}");
}

#[test]
fn a_refused_problem_writes_nothing() {
    for (name, obs) in [
        ("transform", "observableId|observableFormula|noiseFormula|observableTransformation\no|A|sd|sqrt\n"),
        ("gap", "observableId|observableFormula|noiseFormula\no|observableParameter2_o * A|sd\n"),
    ] {
        let d = v1(name, obs);
        let out = d.join("v2");
        let e = petab_v1_to_v2(&d, &out).expect_err(name);
        assert!(matches!(e, Error::Unsupported { .. } | Error::Invalid(_)), "{e}");
        assert!(!out.exists(), "{name}: {out:?} was written");
    }
    let d = v1("in_place", OBS);
    assert!(petab_v1_to_v2(&d, &d).is_err());
}
