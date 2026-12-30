//! PEtab v1 forms of the benchmark collection (gate PB), on invented problems: a byte order mark, blank bounds of a
//! fixed parameter, `constant="false"` parameters nothing changes, and an `<apply>` around a lone `<apply>`.

use pkt_problem::problem::Problem;
use pkt_sbml::json::dumps;
use pkt_sbml::from_petab;
use pkt_sim::solver::SimOptions;
use std::path::{Path, PathBuf};

/// dA/dt = -k u A, A(0) = 1, `k` and `u` declared `constant="false"` although nothing changes them.
fn sbml(rate: &str) -> String {
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="1" constant="false"/>
      <parameter id="u" value="1" constant="false"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML">{rate}</math></rateRule>
    </listOfRules>
  </model>
</sbml>
"#
    )
}

const RATE: &str = "<apply><minus/><apply><times/><ci>k</ci><ci>u</ci><ci>A</ci></apply></apply>";

fn problem(name: &str, rate: &str, conditions: &str, parameters: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pkt_petab_tables_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("mkdir");
    let t = |s: &str| s.replace('|', "\t");
    let files = [
        ("problem.yaml", "format_version: 1\nparameter_file: parameters.tsv\nproblems:\n- sbml_files: [model.xml]\n  condition_files: [conditions.tsv]\n  measurement_files: [measurements.tsv]\n  observable_files: [observables.tsv]\n".to_string()),
        ("model.xml", sbml(rate)),
        ("conditions.tsv", t(conditions)),
        ("parameters.tsv", t(parameters)),
        ("observables.tsv", t("observableId|observableFormula|noiseFormula\no|A|1\n")),
        ("measurements.tsv", t("observableId|simulationConditionId|time|measurement\no|c0|1|0\n")),
    ];
    for (f, text) in files {
        std::fs::write(d.join(f), text).expect("write");
    }
    d
}

/// The data's negative log-likelihood at the nominal parameters (one measurement 0, sigma 1).
fn nll(d: &Path) -> f64 {
    let doc = from_petab(d.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
    let p = Problem::from_json(&dumps(&doc)).expect("problem");
    let o = SimOptions { rtol: 1e-10, atol: 1e-10, ..SimOptions::default() };
    p.evaluate(&p.x_nominal(), &o).expect("evaluate").nll
}

fn expected(a: f64) -> f64 {
    0.5 * a * a + (2.0 * std::f64::consts::PI).sqrt().ln()
}

const PARS: &str = "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|lin|0.01|10|3|1\n";

#[test]
fn unchanged_non_constant_parameters_are_set_by_the_tables() {
    // k from the parameter table (3), u from the condition (0.5): A(1) = exp(-1.5)
    let d = problem("nonconstant", RATE, "conditionId|u\nc0|0.5\n", PARS);
    let got = nll(&d);
    assert!((got - expected((-1.5f64).exp())).abs() < 1e-7, "{got}");
}

#[test]
fn a_byte_order_mark_and_blank_bounds_of_a_fixed_parameter_are_read() {
    let pars = "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|lin|0.01|10|3|1\nu|lin|||2|0\n";
    let d = problem("bom", RATE, "\u{feff}conditionId\nc0\n", pars);
    let got = nll(&d);
    assert!((got - expected((-6.0f64).exp())).abs() < 1e-7, "{got}");
}

#[test]
fn an_apply_around_a_lone_apply_is_the_inner_one() {
    let d = problem("apply", &format!("<apply>{RATE}</apply>"), "conditionId\nc0\n", PARS);
    let got = nll(&d);
    assert!((got - expected((-3.0f64).exp())).abs() < 1e-7, "{got}");
}

#[test]
fn per_measurement_parameters_split_the_observable() {
    // two replicates of one condition with their own scale and noise parameter; A(1) = exp(-3)
    let d = problem("perrow", RATE, "conditionId\nc0\n", "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|lin|0.01|10|3|1\ns1|lin|0.1|10|2|1\ns2|lin|0.1|10|4|1\n");
    let t = |s: &str| s.replace('|', "\t");
    std::fs::write(d.join("observables.tsv"), t("observableId|observableFormula|noiseFormula\no|observableParameter1_o * A|noiseParameter1_o\n")).unwrap();
    std::fs::write(d.join("measurements.tsv"), t("observableId|simulationConditionId|time|measurement|observableParameters|noiseParameters\no|c0|1|0|s1|1\no|c0|1|0|s2|0.5\n")).unwrap();
    let a = (-3.0f64).exp();
    let term = |m: f64, s: f64| 0.5 * (m / s) * (m / s) + (s * (2.0 * std::f64::consts::PI).sqrt()).ln();
    let want = term(2.0 * a, 1.0) + term(4.0 * a, 0.5);
    let got = nll(&d);
    assert!((got - want).abs() < 1e-7, "{got} {want}");
}

/// Residuals at the nominal parameters, and the Jacobian's largest distance from central differences.
fn residuals(d: &Path) -> (Vec<f64>, f64) {
    let doc = from_petab(d.to_str().unwrap()).unwrap_or_else(|e| panic!("{}: {e}", d.display()));
    let p = Problem::from_json(&dumps(&doc)).expect("problem");
    let o = SimOptions { rtol: 1e-11, atol: 1e-12, ..SimOptions::default() };
    let x = p.x_nominal();
    let (e, jac) = p.jacobian_auto(&x, &o).expect("jacobian");
    let mut worst = 0.0f64;
    for k in 0..x.len() {
        let h = 1e-5;
        let at = |s: f64| {
            let mut y = x.clone();
            y[k] += s * h;
            p.evaluate(&y, &o).expect("evaluate").residuals
        };
        for (i, (a, b)) in at(1.0).iter().zip(at(-1.0)).enumerate() {
            worst = worst.max(((a - b) / (2.0 * h) - jac[i * x.len() + k]).abs());
        }
    }
    (e.residuals, worst)
}

#[test]
fn a_condition_names_parameters_and_sets_species_discrete_and_assigned_values() {
    // dA/dt = -k A; k = 2 q by initial assignment, the discrete variable s is 1 until an event at time 5.
    // c0 names parameters for k and the start of A and sets s; c1 sets nothing, so keeps the model's own start.
    let model = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" constant="true"/>
      <parameter id="q" value="0.5" constant="true"/>
      <parameter id="s" value="1" constant="false"/>
    </listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="k"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>2</cn><ci>q</ci></apply></math></initialAssignment>
    </listOfInitialAssignments>
    <listOfRules>
      <rateRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><apply><times/><ci>k</ci><ci>A</ci></apply></apply></math></rateRule>
    </listOfRules>
    <listOfEvents>
      <event id="e" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol><cn>5</cn></apply></math></trigger>
        <listOfEventAssignments><eventAssignment variable="s"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>9</cn></math></eventAssignment></listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>
"#;
    let d = problem("condpar", RATE, "conditionId|k|A|s\nc0|kf|a0|4\nc1\n", "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nkf|log10|0.01|10|3|1\na0|lin|0.1|10|2|1\nq|lin|0.01|10|0.25|1\n");
    let t = |s: &str| s.replace('|', "\t");
    std::fs::write(d.join("model.xml"), model).unwrap();
    std::fs::write(d.join("observables.tsv"), t("observableId|observableFormula|noiseFormula\no|A + s|1\n")).unwrap();
    std::fs::write(d.join("measurements.tsv"), t("observableId|simulationConditionId|time|measurement\no|c0|1|0\no|c1|1|0\n")).unwrap();
    let (r, worst) = residuals(&d);
    let want = [-(2.0 * (-3.0f64).exp() + 4.0), -((-0.5f64).exp() + 1.0)];
    for (got, want) in r.iter().zip(want) {
        assert!((got - want).abs() < 1e-7, "{got} {want}");
    }
    assert!(worst < 1e-5, "{worst}");
}

#[test]
fn a_parameter_named_like_a_placeholder_of_no_observable_is_a_parameter() {
    let d = problem("likeph", RATE, "conditionId\nc0\n", "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|lin|0.01|10|3|1\nnoiseParameter1_x|lin|0.1|10|2|1\n");
    std::fs::write(d.join("observables.tsv"), "observableId\tobservableFormula\tnoiseFormula\no\tA\tnoiseParameter1_x\n").unwrap();
    let got = nll(&d);
    let a = (-3.0f64).exp() / 2.0;
    let want = 0.5 * a * a + (2.0 * (2.0 * std::f64::consts::PI).sqrt()).ln();
    assert!((got - want).abs() < 1e-7, "{got} {want}");
}

#[test]
fn a_pre_equilibration_condition_may_name_a_parameter() {
    // dA/dt = k (u - A): pre-equilibrated at u = p, so A = p, then u = 0 and A(1) = p exp(-k)
    let rate = "<apply><times/><ci>k</ci><apply><minus/><ci>u</ci><ci>A</ci></apply></apply>";
    let d = problem("preeqpar", rate, "conditionId|u\npre|p\nc0|0\n", "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|lin|0.01|10|3|1\np|log10|0.1|10|2|1\n");
    std::fs::write(d.join("measurements.tsv"), "observableId\tsimulationConditionId\tpreequilibrationConditionId\ttime\tmeasurement\no\tc0\tpre\t1\t0\n").unwrap();
    let (r, worst) = residuals(&d);
    assert!((r[0] + 2.0 * (-3.0f64).exp()).abs() < 1e-7, "{}", r[0]);
    assert!(worst < 1e-5, "{worst}");
}

#[test]
fn measurements_at_infinite_time_are_the_steady_state() {
    // dA/dt = k (u - A): at rest A = u, at time 1 A = u + (1 - u) exp(-k)
    let rate = "<apply><times/><ci>k</ci><apply><minus/><ci>u</ci><ci>A</ci></apply></apply>";
    let d = problem("infinite", rate, "conditionId|u\nc0|p\n", "parameterId|parameterScale|lowerBound|upperBound|nominalValue|estimate\nk|lin|0.01|10|3|1\np|log10|0.1|10|2|1\n");
    std::fs::write(d.join("measurements.tsv"), "observableId\tsimulationConditionId\ttime\tmeasurement\no\tc0\tinf\t0\no\tc0\t1\t0\n").unwrap();
    let (r, worst) = residuals(&d);
    assert!((r[0] + 2.0).abs() < 1e-7, "{}", r[0]);
    assert!((r[1] + 2.0 - (-3.0f64).exp()).abs() < 1e-7, "{}", r[1]);
    assert!(worst < 1e-5, "{worst}");
}
