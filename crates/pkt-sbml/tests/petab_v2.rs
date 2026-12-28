//! The PEtab v2 import on small invented problems: the same problem written as PEtab v1 and as PEtab v2 gives the
//! same conditions, objective and gradient; what the problem format cannot express is refused by name.

use pkt_problem::problem::Problem;
use pkt_sbml::json::{dumps, J};
use pkt_sbml::{from_petab, Error};
use pkt_sim::solver::SimOptions;
use std::path::{Path, PathBuf};

const SBML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="0.8" constant="true"/>
      <parameter id="k2" value="0.3" constant="true"/>
      <parameter id="u" value="1" constant="true"/>
      <parameter id="v" value="1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/>
        <apply><plus/><apply><times/><ci>k2</ci><ci>v</ci><ci>B</ci></apply><apply><minus/><cn>1</cn><ci>A</ci></apply></apply><apply><times/><ci>k1</ci><ci>u</ci><ci>A</ci></apply></apply></math></rateRule>
      <rateRule variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/>
        <apply><times/><ci>k1</ci><ci>u</ci><ci>A</ci></apply><apply><times/><ci>k2</ci><ci>v</ci><ci>B</ci></apply></apply></math></rateRule>
    </listOfRules>
  </model>
</sbml>
"#;

/// A problem folder of its own holding `files` (and the model).
fn dir(name: &str, files: &[(&str, String)]) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pkt_petab2_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    std::fs::write(d.join("model.xml"), SBML).expect("model");
    for (f, text) in files {
        std::fs::write(d.join(f), text).expect("write");
    }
    d
}

/// Tables written with `|` for the tab.
fn t(s: &str) -> String {
    s.trim_start().replace('|', "\t")
}

const YAML1: &str = "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- sbml_files: [model.xml]\n  condition_files: [conditions.tsv]\n  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n";

fn v1(name: &str) -> PathBuf {
    dir(
        name,
        &[
            ("problem.yaml", YAML1.into()),
            ("conditions.tsv", t("conditionId|u|v\nrest|0.5|2\nlow|1|2\nhigh|3|2\nhigh_alone|3|\n")),
            (
                "parameters.tsv",
                t("parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate|objectivePriorType|objectivePriorParameters
k1|log10|0.001|100|0.7|1|parameterScaleNormal|0;1
k2|lin|0|10|0.4|1||
sd|log10|0.001|10|0.2|1||
"),
            ),
            (
                "observables.tsv",
                t("observableId|observableFormula|noiseFormula|observableTransformation
obsB|observableParameter1_obsB * B + 0.01|noiseParameter1_obsB|log10
obsA|A + log(2.0) + v|sd|lin
"),
            ),
            (
                "measurements.tsv",
                t("observableId|simulationConditionId|preequilibrationConditionId|time|measurement|observableParameters|noiseParameters
obsB|low|rest|1|0.6|1.5|sd
obsB|low|rest|2|0.7|1.5|sd
obsB|high|rest|1|1.9|2.5|sd
obsA|high|rest|3|2.1||
obsB|high_alone||1|1.2|2.5|sd
"),
            ),
        ],
    )
}

const YAML2: &str = "format_version: 2.0.0\nparameter_files: [parameters.tsv]\nmodel_files:\n  m:\n    location: model.xml\n    language: sbml\ncondition_files: [conditions.tsv]\nexperiment_files:\n- experiments.tsv\nmeasurement_files: [measurements.tsv]\nobservable_files: [observables.tsv]\nextensions: {}\n";

/// [`SBML`] with `k1` defined by the parameter `log10_k1`.
fn reparametrized() -> String {
    SBML.replace(
        r#"<parameter id="v" value="1" constant="true"/>"#,
        r#"<parameter id="v" value="1" constant="true"/><parameter id="log10_k1" value="0" constant="true"/>"#,
    )
    .replace(
        "<listOfRules>",
        r#"<listOfInitialAssignments><initialAssignment symbol="k1"><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><power/><cn type="integer">10</cn><ci>log10_k1</ci></apply></math></initialAssignment></listOfInitialAssignments>
    <listOfRules>"#,
    )
}

/// The v2 form of [`v1`]: `rest` changes u and v before time 0; `low` / `high` set u only (v stays 2 after `rest`).
/// The noise is stated for ln y (ln 10 times the log10 one), the placeholders carry names of their own, and `k1`
/// is estimated as `log10_k1` (the model sets `k1 = 10^log10_k1`), as `petab.v2.reparametrize_log` writes it.
fn v2_files() -> Vec<(&'static str, String)> {
    vec![
        ("problem.yaml", YAML2.into()),
        ("model.xml", reparametrized()),
        ("conditions.tsv", t("conditionId|targetId|targetValue\nrest|u|0.5\nrest|v|2\nlow|u|1\nhigh|u|3\nunused|A|7\n")),
        (
            "experiments.tsv",
            t("experimentId|time|conditionId
e_low|0|low
e_low|-inf|rest
e_high|-inf|rest
e_high|0|high
e_plain|0|high
"),
        ),
        (
            "parameters.tsv",
            t("parameterId|lowerBound|upperBound|nominalValue|estimate|priorDistribution|priorParameters
log10_k1|-3|2|-0.15490195998574316|true|normal|0;1
k2|0|10|0.4|true|uniform|0;10
sd|0.001|10|0.2|true||
"),
        ),
        (
            "observables.tsv",
            t("observableId|observableFormula|noiseFormula|noiseDistribution|observablePlaceholders|noisePlaceholders
obsB|scaling * B + 0.01|log(10) * noise|log-normal|scaling|noise
obsA|A + log(2.0) + v|sd|normal||
"),
        ),
        (
            "measurements.tsv",
            t("observableId|experimentId|time|measurement|observableParameters|noiseParameters
obsB|e_low|1|0.6|1.5|sd
obsB|e_low|2|0.7|1.5|sd
obsB|e_high|1|1.9|2.5|sd
obsA|e_high|3|2.1||
obsB|e_plain|1|1.2|2.5|sd
"),
        ),
    ]
}

fn load(d: &Path) -> Problem {
    let doc = from_petab(d.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
    Problem::from_json(&dumps(&doc)).unwrap_or_else(|e| panic!("{}: {e}", d.display()))
}

/// nll, and the gradient of the least-squares cost (J^T r) in the parameters' own scales.
fn nll_grad(p: &Problem) -> (f64, Vec<f64>) {
    let o = SimOptions { rtol: 1e-10, atol: 1e-10, ..SimOptions::default() };
    let x = p.x_nominal();
    let (e, j) = p.jacobian_auto(&x, &o).expect("jacobian");
    let n = p.n_x();
    let g = (0..n).map(|k| (0..e.residuals.len()).map(|i| j[i * n + k] * e.residuals[i]).sum()).collect();
    (e.nll, g)
}

#[test]
fn v2_is_the_same_problem_as_v1() {
    let (d1, d2) = (v1("same_v1"), dir("same_v2", &v2_files()));
    let (n1, mut g1) = nll_grad(&load(&d1));
    let (n2, g2) = nll_grad(&load(&d2));
    // v1's parameterScaleNormal of the log10 parameter k1 is a density of k1 (petab 0.11, pkt_problem::prior): it has
    // the change-of-variables term ln(k1 ln 10) = ln 10 · log10 k1 + ln ln 10 beyond v2's normal of the coordinate
    // log10_k1 (both truncated to the same bounds), and its gradient in log10 k1 is ln 10 more
    let ln10 = std::f64::consts::LN_10;
    let jacobian_term = (0.7f64).ln() + ln10.ln();
    // and v2 counts the uniform priors: k2's explicit one on [0, 10] and, since the problem has priors, sd's
    // implied one over its bounds (v1's parameters without a prior have no term)
    let uniform = (10.0f64 - 0.0).ln() + (10.0f64 - 0.001).ln();
    let want = n1 - jacobian_term + uniform;
    assert!((n2 - want).abs() <= 1e-6 * n1.abs(), "nll {n2} != {n1} - {jacobian_term} + {uniform}");
    g1[0] -= ln10;
    // log10 k1 is the same coordinate in both; sd is log10 in v1 and linear in v2
    let chain = [1.0, 1.0, 0.2 * ln10];
    let mapped: Vec<f64> = g2.iter().zip(chain).map(|(g, c)| g * c).collect();
    let num: f64 = mapped.iter().zip(&g1).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    let den: f64 = g1.iter().map(|b| b * b).sum::<f64>().sqrt();
    assert!(num <= 1e-5 * den.max(1e-12), "gradient {mapped:?} != {g1:?}");
}

/// The v2 problem with `file` replaced (`from` -> `to`; an empty `from` replaces the whole file).
fn changed(name: &str, file: &str, from: &str, to: &str) -> PathBuf {
    let mut files = v2_files();
    let i = files.iter().position(|(f, _)| *f == file).unwrap_or_else(|| {
        files.push(("mapping.tsv", String::new()));
        files.len() - 1
    });
    if from.is_empty() {
        files[i].1 = t(to);
    } else {
        let from = from.replace('|', "\t");
        assert!(files[i].1.contains(&from), "{name}: {file} has no {from:?}");
        files[i].1 = files[i].1.replacen(&from, &to.replace('|', "\t"), 1);
    }
    dir(name, &files)
}

fn document(d: &Path) -> J {
    from_petab(d.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", d.display()))
}

#[test]
fn conditions_carry_over_from_preequilibration() {
    let doc = document(&dir("carry", &v2_files()));
    let conditions = dumps(doc.get("conditions").expect("conditions"));
    // e_low and e_high keep v = 2 from the pre-equilibration; e_plain does not have it
    assert_eq!(
        conditions,
        concat!(
            r#"[{"id": "e_low", "constants": {"u": 1.0, "v": 2.0, "observableParameter1_obsB": 1.5}}, "#,
            r#"{"id": "e_high", "constants": {"u": 3.0, "v": 2.0, "observableParameter1_obsB": 2.5}}, "#,
            r#"{"id": "e_plain", "constants": {"u": 3.0, "observableParameter1_obsB": 2.5}}, "#,
            r#"{"id": "preequilibration:e_low", "constants": {"u": 0.5, "v": 2.0}}]"#
        )
    );
    // a uniform prior cuts the bounds to its interval and keeps its term, the interval cut to the bounds
    let doc = document(&changed("uniform", "parameters.tsv", "uniform|0;10", "uniform|-1;5"));
    let k2 = &doc.get("parameters").and_then(|p| p.as_arr()).expect("parameters")[1];
    assert_eq!(dumps(k2), r#"{"id": "k2", "scale": "lin", "lower": 0.0, "upper": 5.0, "nominal": 0.4, "estimate": true, "prior": {"type": "uniform", "parameters": [0.0, 5.0]}, "init_prior": null}"#);
}

/// PEtab v2's uniform prior on [a, b] truncated to the bounds is -ln p = ln(b' - a') there; with priors on some
/// estimated parameters, the others have it over their bounds; with no prior at all there is no term.
#[test]
fn uniform_priors_add_the_log_width() {
    let nll = |name: &str, k1: &str, k2: &str| {
        let mut files = v2_files();
        let i = files.iter().position(|(f, _)| *f == "parameters.tsv").expect("parameters");
        files[i].1 = t(&format!(
            "parameterId|lowerBound|upperBound|nominalValue|estimate|priorDistribution|priorParameters
log10_k1|-3|2|-0.15490195998574316|true|{k1}
k2|0|10|0.4|true|{k2}
sd|0.001|10|0.2|true||
"
        ));
        nll_grad(&load(&dir(name, &files))).0
    };
    let none = nll("u_none", "|", "|");
    // every width: log10_k1 the explicit [-1, 1], k2 the implied [0, 10], sd the implied [0.001, 10]
    let some = nll("u_some", "uniform|-1;1", "|");
    let want = none + 2.0f64.ln() + 10.0f64.ln() + 9.999f64.ln();
    assert!((some - want).abs() <= 1e-12 * want.abs(), "{some} != {want}");
    // the interval is cut to the bounds: [-5, 9] on log10_k1 is the whole [-3, 2]; [0.2, 99] on k2 is [0.2, 10]
    let cut = nll("u_cut", "uniform|-5;9", "uniform|0.2;99");
    let want = none + 5.0f64.ln() + 9.8f64.ln() + 9.999f64.ln();
    assert!((cut - want).abs() <= 1e-12 * want.abs(), "{cut} != {want}");
}

#[test]
fn equal_experiments_are_simulated_once() {
    let doc = document(&{
        let mut files = v2_files();
        for (f, text) in &mut files {
            match *f {
                "experiments.tsv" => text.push_str("e_twin\t-inf\trest\ne_twin\t0\thigh\n"),
                "measurements.tsv" => text.push_str("obsB\te_twin\t3\t2.2\t2.5\tsd\n"),
                _ => {}
            }
        }
        dir("twins", &files)
    });
    let meas = doc.get("measurements").and_then(|m| m.as_arr()).expect("measurements");
    let twin = meas.iter().find(|m| m.get("value") == Some(&J::Float(2.2))).expect("the twin's measurement");
    assert_eq!(twin.get("condition"), Some(&J::s("e_high")));
    assert_eq!(doc.get("conditions").and_then(|c| c.as_arr()).map(|c| c.len()), Some(4));
}

#[test]
fn log_is_natural_and_its_base_comes_last() {
    let doc = document(&changed("log", "observables.tsv", "A + log(2.0) + v", "A + log(8, 2) + v"));
    let obs = dumps(doc.get("model").and_then(|m| m.get("observables")).expect("observables"));
    assert!(obs.contains(r#"["/", ["ln", 8.0], ["ln", 2.0]]"#), "{obs}");
}

#[test]
fn what_the_problem_format_cannot_express_is_refused_by_name() {
    let cases: &[(&str, &str, &str, &str)] = &[
        ("observables.tsv", "log-normal", "log-laplace", "noiseDistribution \"log-laplace\""),
        ("observables.tsv", "|normal||", "|laplace||", "noiseDistribution \"laplace\""),
        ("parameters.tsv", "normal|0;1", "log-normal|0;1", "priorDistribution \"log-normal\""),
        ("parameters.tsv", "normal|0;1", "cauchy|0;1", "priorDistribution \"cauchy\""),
        ("parameters.tsv", "|0.4|true", "||true", "nominalValue"),
        ("parameters.tsv", "sd|0.001|10", "sd|-inf|10", "infinite"),
        ("experiments.tsv", "e_plain|0|high", "e_plain|0|high\ne_plain|5|low", "several periods"),
        ("experiments.tsv", "e_plain|0|high", "e_plain|2|high", "start times"),
        ("experiments.tsv", "e_plain|0|high", "e_plain|-inf|high", "no simulation period"),
        ("experiments.tsv", "e_plain|0|high", "e_plain|0|high\ne_plain|0|low", "set by two"),
        ("conditions.tsv", "rest|v|2", "rest|A|2", "species"),
        ("conditions.tsv", "rest|v|2", "rest|c|2", "compartment"),
        ("conditions.tsv", "rest|v|2", "rest|v|k2", "expression or a parameter"),
        ("conditions.tsv", "rest|v|2", "rest|k1|2", "initial assignment"),
        ("measurements.tsv", "e_plain|1|1.2", "e_plain|inf|1.2", "steady-state"),
        ("problem.yaml", "extensions: {}", "extensions:\n  sciml:\n    version: 1.0.0\n    required: true", "extension"),
        ("problem.yaml", "language: sbml", "language: pysb", "model language"),
        ("problem.yaml", "location: model.xml\n    language: sbml", "location: model.xml\n    language: sbml\n  n:\n    location: model.xml\n    language: sbml", "several models"),
        ("mapping.tsv", "", "petabEntityId|modelEntityId\nalias|c.A\n", "mapping table"),
    ];
    for (n, (file, from, to, want)) in cases.iter().enumerate() {
        let d = if *file == "mapping.tsv" {
            let mut files = v2_files();
            files[0].1.push_str("mapping_files: [mapping.tsv]\n");
            files.push(("mapping.tsv", t(to)));
            dir(&format!("refused{n}"), &files)
        } else {
            changed(&format!("refused{n}"), file, from, to)
        };
        match from_petab(d.to_str().unwrap()) {
            Ok(_) => panic!("case {n} ({want}): read"),
            Err(e @ Error::Unsupported { .. }) => assert!(e.to_string().contains(want), "case {n}: {e} (want {want})"),
            Err(e) => panic!("case {n} ({want}): not 'unsupported': {e}"),
        }
    }
}

/// Measurements of one observable that name different parameters, or several values in one experiment: split
/// into one observable per set of values, the same objective and gradient as the problem written that way.
#[test]
fn per_measurement_placeholder_values_split_the_observable() {
    let edit = |name: &str, observables: &str, measurements: &str| {
        let mut files = v2_files();
        for (f, text) in &mut files {
            match *f {
                "observables.tsv" => *text = t(observables),
                "measurements.tsv" => *text = t(measurements),
                "parameters.tsv" => text.push_str("off\t0\t10\t0.3\ttrue\t\t\nsd2\t0.001\t10\t0.4\ttrue\t\t\n"),
                _ => {}
            }
        }
        dir(name, &files)
    };
    let head = "observableId|observableFormula|noiseFormula|noiseDistribution|observablePlaceholders|noisePlaceholders\n";
    let split = edit(
        "split",
        &format!("{head}obsB|scaling + B|noise|normal|scaling|noise\n"),
        "observableId|experimentId|time|measurement|observableParameters|noiseParameters
obsB|e_low|1|0.6|off|sd
obsB|e_low|2|0.7|0.5|sd2
obsB|e_high|1|1.9|off|sd
",
    );
    let written = edit(
        "written",
        &format!("{head}obsB_a|off + B|sd|normal||\nobsB_b|0.5 + B|sd2|normal||\n"),
        "observableId|experimentId|time|measurement|observableParameters|noiseParameters
obsB_a|e_low|1|0.6||
obsB_b|e_low|2|0.7||
obsB_a|e_high|1|1.9||
",
    );
    let doc = document(&split);
    let ids: Vec<&str> = doc.get("model").and_then(|m| m.get("observables")).and_then(|o| o.as_arr()).expect("observables")
        .iter().filter_map(|o| o.get("id").and_then(|i| i.as_str())).collect();
    assert_eq!(ids, ["obsB__1", "obsB__2"]);
    let ((n1, g1), (n2, g2)) = (nll_grad(&load(&written)), nll_grad(&load(&split)));
    assert!((n2 - n1).abs() <= 1e-6 * n1.abs(), "nll {n2} != {n1}");
    let num: f64 = g1.iter().zip(&g2).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
    assert!(num <= 1e-5 * g1.iter().map(|a| a * a).sum::<f64>().sqrt(), "{g2:?} != {g1:?}");
}

#[test]
fn an_unmeasured_observable_with_placeholders_is_left_out() {
    let d = changed("unmeasured", "observables.tsv", "obsA|A", "obsC|p * A|sd|normal|p|\nobsA|A");
    let doc = document(&d);
    let obs = dumps(doc.get("model").and_then(|m| m.get("observables")).expect("observables"));
    assert!(!obs.contains("obsC") && obs.contains("obsA"), "{obs}");
}
