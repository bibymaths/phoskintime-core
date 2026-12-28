//! The adapter from core-compiled models (`pkt_bif::core_model`), on invented models with closed forms: rates and
//! Jacobian against hand-written ones, the exact second and third derivatives against their closed forms, the
//! first Lyapunov coefficient from the exact derivatives, conservation reduction with a total as a parameter,
//! parameters by id, and SBML through pkt-sbml.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::core_model::{CoreModel, CoreModelOptions, Derivatives};
use pkt_bif::matrix::Matrix;
use pkt_bif::normal_forms::NormalFormCalculator;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::EquilibriumRun;
use pkt_bif::test_problems::Brusselator;
use pkt_bif::types::BifurcationKind;

/// The Brusselator as reactions: -> X (A), X -> Y (B X), 2X + Y -> 3X (X² Y), X -> (X).
pub const BRUSSELATOR: &str = r#"{"format":"phoskintime-core-model/1","id":"bruss","source":{},
    "constants":[{"id":"A","value":1.0},{"id":"B","value":2.0}],
    "discrete":[],
    "states":[{"id":"X","initial":1.0},{"id":"Y","initial":2.0}],
    "assignments":[],"initial_assignments":[],
    "reactions":[{"id":"r1","rate":"A","stoichiometry":[["X",1]]},
                 {"id":"r2","rate":["*","B","X"],"stoichiometry":[["X",-1],["Y",1]]},
                 {"id":"r3","rate":["*","X","X","Y"],"stoichiometry":[["X",1],["Y",-1]]},
                 {"id":"r4","rate":"X","stoichiometry":[["X",-1]]}],
    "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

/// A conserved cycle A <-> Ap (A + Ap = T) with X made from Ap: A -> Ap at k1 A / (km + A), Ap -> A at k2 Ap,
/// -> X at s Ap, X -> at d X.
const CYCLE: &str = r#"{"format":"phoskintime-core-model/1","id":"cyc","source":{},
    "constants":[{"id":"k1","value":0.8},{"id":"km","value":0.4},{"id":"k2","value":0.5},{"id":"s","value":1.2},
                 {"id":"d","value":0.3}],
    "discrete":[],
    "states":[{"id":"A","initial":1.5},{"id":"Ap","initial":0.5},{"id":"X","initial":1.0}],
    "assignments":[],"initial_assignments":[],
    "reactions":[{"id":"r1","rate":["/",["*","k1","A"],["+","km","A"]],"stoichiometry":[["A",-1],["Ap",1]]},
                 {"id":"r2","rate":["*","k2","Ap"],"stoichiometry":[["Ap",-1],["A",1]]},
                 {"id":"r3","rate":["*","s","Ap"],"stoichiometry":[["X",1]]},
                 {"id":"r4","rate":["*","d","X"],"stoichiometry":[["X",-1]]}],
    "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

fn close(a: f64, b: f64, tol: f64, what: &str) {
    assert!((a - b).abs() <= tol * b.abs().max(1.0), "{what}: {a} vs {b} (tol {tol:e})");
}

fn bruss() -> CoreModel {
    CoreModel::from_json(BRUSSELATOR, CoreModelOptions::default()).unwrap()
}

#[test]
fn brusselator_rates_and_jacobian_match_the_hand_written_problem() {
    let m = bruss();
    assert_eq!(m.state_dim(), 2);
    assert_eq!(m.parameter_ids(), &["A".to_string(), "B".to_string()]);
    for &(u, l) in &[([0.7, 1.9], [1.0, 2.0]), ([1.3, 0.4], [0.6, 3.1]), ([2.0, 2.5], [1.7, 0.2])] {
        let (mut r1, mut r2) = ([0.0; 2], [0.0; 2]);
        m.residual(&u, &l, &mut r1);
        Brusselator.residual(&u, &l, &mut r2);
        for i in 0..2 {
            close(r1[i], r2[i], 1e-14, "residual");
        }
        let (mut j1, mut j2) = (Matrix::zeros(2, 2), Matrix::zeros(2, 2));
        m.jacobian(&u, &l, &mut j1);
        Brusselator.jacobian(&u, &l, &mut j2);
        for i in 0..2 {
            for k in 0..2 {
                close(j1[(i, k)], j2[(i, k)], 1e-14, "jacobian");
            }
        }
        // dF/dB = (-X, X)
        let mut fb = [0.0; 2];
        m.parameter_derivative(&u, &l, 1, &mut fb);
        close(fb[0], -u[0], 1e-14, "dF/dB");
        close(fb[1], u[0], 1e-14, "dF/dB");
    }
}

#[test]
fn exact_second_and_third_derivatives_match_their_closed_forms() {
    let m = bruss();
    let (u, l) = ([0.7, 1.9], [1.0, 2.0]);
    let (x, y, z) = ([0.3, -1.1], [0.8, 0.25], [-0.6, 0.9]);
    // the only nonlinear term is X² Y (+ in dX, - in dY)
    let b = 2.0 * u[1] * x[0] * y[0] + 2.0 * u[0] * (x[0] * y[1] + x[1] * y[0]);
    let c = 2.0 * (x[0] * y[0] * z[1] + x[0] * y[1] * z[0] + x[1] * y[0] * z[0]);
    let mut out = [0.0; 2];
    assert!(m.second_derivative(&u, &l, &x, &y, &mut out));
    close(out[0], b, 1e-14, "B, row X");
    close(out[1], -b, 1e-14, "B, row Y");
    assert!(m.third_derivative(&u, &l, &x, &y, &z, &mut out));
    close(out[0], c, 1e-14, "C, row X");
    close(out[1], -c, 1e-14, "C, row Y");
    // D(F_u)[v] and dF_u/dB
    let mut d = Matrix::zeros(2, 2);
    m.jacobian_directional_derivative(&u, &l, &x, &mut d);
    for p in 0..2 {
        let mut e = [0.0; 2];
        e[p] = 1.0;
        let bp = 2.0 * u[1] * e[0] * x[0] + 2.0 * u[0] * (e[0] * x[1] + e[1] * x[0]);
        close(d[(0, p)], bp, 1e-14, "D(F_u)[v], row X");
        close(d[(1, p)], -bp, 1e-14, "D(F_u)[v], row Y");
    }
    m.jacobian_parameter_derivative(&u, &l, 1, &mut d);
    let want = [[-1.0, 0.0], [1.0, 0.0]];
    for i in 0..2 {
        for p in 0..2 {
            close(d[(i, p)], want[i][p], 1e-14, "dF_u/dB");
        }
    }
    // finite differences on request: no exact second derivative
    let fd = CoreModel::from_json(BRUSSELATOR, CoreModelOptions { derivatives: Derivatives::FiniteDifference, ..Default::default() }).unwrap();
    assert!(!fd.second_derivative(&u, &l, &x, &y, &mut out));
    assert!(!fd.exact_derivatives());
}

#[test]
fn first_lyapunov_coefficient_is_exact_with_the_tapes() {
    // l1 = -1/2 at A = 1, B = 2 (Kuznetsov's normalisation; tests/normal_forms.rs). Finite differences reach
    // 1e-4; the tapes reach rounding.
    let m = bruss();
    let h = NormalFormCalculator::new(&m).hopf(&Brusselator::equilibrium(1.0, 2.0), &[1.0, 2.0]).unwrap();
    close(h.omega, 1.0, 1e-12, "omega");
    close(h.l1, -0.5, 1e-12, "l1 exact");
    // broken control: the finite-difference path does not meet 1e-12
    let fd = CoreModel::from_json(BRUSSELATOR, CoreModelOptions { derivatives: Derivatives::FiniteDifference, ..Default::default() }).unwrap();
    let h = NormalFormCalculator::new(&fd).hopf(&Brusselator::equilibrium(1.0, 2.0), &[1.0, 2.0]).unwrap();
    close(h.l1, -0.5, 1e-4, "l1 finite differences");
    assert!((h.l1 + 0.5).abs() > 1e-12, "the finite-difference l1 is not exact to rounding: {}", h.l1);
}

#[test]
fn hopf_located_on_a_branch_of_the_core_model() {
    let m = bruss();
    let b = m.parameter_index("B").unwrap();
    let options = ContinuationOptions { parameter_min: 1.0, parameter_max: 3.0, max_step: 0.05, ..Default::default() };
    let run = EquilibriumRun {
        problem: &m,
        model_name: "bruss".into(),
        model_source: "core".into(),
        lambda0: vec![1.0, 1.0],
        active: b,
        u0: vec![1.0, 1.0],
        direction: 1,
        options,
    };
    let res = run.run().unwrap();
    let hopf: Vec<_> = res.branches[0].bifurcations.iter().filter(|x| x.kind == BifurcationKind::Hopf).collect();
    assert_eq!(hopf.len(), 1, "one Hopf point");
    close(hopf[0].point.lambda[b], 2.0, 1e-8, "Hopf at B = 1 + A²");
}

#[test]
fn conservation_reduction_with_the_total_as_parameter() {
    let m = CoreModel::from_json(CYCLE, CoreModelOptions::default()).unwrap();
    assert_eq!(m.full_dim(), 3);
    assert_eq!(m.state_dim(), 2, "one law eliminated");
    let t = m.parameter_index("total:0").expect("the total is a parameter");
    let mut species = m.law_species(0);
    species.sort();
    assert_eq!(species, vec!["A".to_string(), "Ap".to_string()]);
    let lambda = m.parameter_values();
    // the law is normalised (orthonormal basis): w = (1, 1, 0)/√2, so the total is (A + Ap)/√2
    close(lambda[t], 2.0 / 2f64.sqrt(), 1e-14, "total at the initial state");
    // the full state from the reduced one keeps the law
    let u = m.reduce(&[1.1, 0.9, 0.4]);
    let y = m.full_state(&u, &lambda);
    close(y[0] + y[1], 2.0, 1e-14, "A + Ap = 2");
    // rates of the independent states against the hand-written ones
    let mut r = vec![0.0; 2];
    m.residual(&u, &lambda, &mut r);
    let (a, ap, x) = (y[0], y[1], y[2]);
    let r1 = 0.8 * a / (0.4 + a);
    let full = [-r1 + 0.5 * ap, r1 - 0.5 * ap, 1.2 * ap - 0.3 * x];
    for (i, &k) in m.independent().iter().enumerate() {
        close(r[i], full[k], 1e-14, "reduced rate");
    }
    // Jacobian and dF/dtotal against central differences of the reduced residual
    let mut j = Matrix::zeros(2, 2);
    m.jacobian(&u, &lambda, &mut j);
    let h = 1e-6;
    for c in 0..2 {
        let (mut up, mut um) = (u.clone(), u.clone());
        up[c] += h;
        um[c] -= h;
        let (mut rp, mut rm) = (vec![0.0; 2], vec![0.0; 2]);
        m.residual(&up, &lambda, &mut rp);
        m.residual(&um, &lambda, &mut rm);
        for i in 0..2 {
            close(j[(i, c)], (rp[i] - rm[i]) / (2.0 * h), 1e-8, "reduced Jacobian");
        }
    }
    let mut ft = vec![0.0; 2];
    m.parameter_derivative(&u, &lambda, t, &mut ft);
    let (mut lp, mut lm) = (lambda.clone(), lambda.clone());
    lp[t] += h;
    lm[t] -= h;
    let (mut rp, mut rm) = (vec![0.0; 2], vec![0.0; 2]);
    m.residual(&u, &lp, &mut rp);
    m.residual(&u, &lm, &mut rm);
    for i in 0..2 {
        close(ft[i], (rp[i] - rm[i]) / (2.0 * h), 1e-8, "dF/dtotal");
    }
    // without the reduction the Jacobian is singular everywhere
    let full_model = CoreModel::from_json(CYCLE, CoreModelOptions { conservation: false, ..Default::default() }).unwrap();
    assert_eq!(full_model.state_dim(), 3);
    let mut j3 = Matrix::zeros(3, 3);
    let lam = full_model.parameter_values();
    full_model.jacobian(&[1.1, 0.9, 0.4], &lam, &mut j3);
    let det = j3[(0, 0)] * (j3[(1, 1)] * j3[(2, 2)] - j3[(1, 2)] * j3[(2, 1)]) - j3[(0, 1)] * (j3[(1, 0)] * j3[(2, 2)] - j3[(1, 2)] * j3[(2, 0)])
        + j3[(0, 2)] * (j3[(1, 0)] * j3[(2, 1)] - j3[(1, 1)] * j3[(2, 0)]);
    assert!(det.abs() < 1e-14, "full Jacobian singular: det {det}");
}

#[test]
fn parameters_by_id_and_refusals() {
    let m = CoreModel::from_json(BRUSSELATOR, CoreModelOptions { parameters: Some(vec!["B".into()]), ..Default::default() }).unwrap();
    assert_eq!(m.parameter_count(), 1);
    assert_eq!(m.parameter_name(0), "B");
    assert!(CoreModel::from_json(BRUSSELATOR, CoreModelOptions { parameters: Some(vec!["nope".into()]), ..Default::default() }).is_err());
    assert!(CoreModel::from_json(BRUSSELATOR, CoreModelOptions { parameters: Some(vec!["total:0".into()]), ..Default::default() }).is_err());
    let c = CoreModel::from_json(BRUSSELATOR, CoreModelOptions { constants: vec![("A".into(), 1.5)], ..Default::default() }).unwrap();
    assert_eq!(c.parameter_values(), vec![1.5, 2.0]);
}

/// The Brusselator as SBML Level 3, through pkt-sbml.
const BRUSSELATOR_SBML: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="bruss">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="X" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="Y" compartment="c" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="A" value="1" constant="true"/>
      <parameter id="B" value="2" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfProducts><speciesReference species="X" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="r2" reversible="false">
        <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="Y" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>B</ci><ci>X</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="r3" reversible="false">
        <listOfReactants><speciesReference species="X" stoichiometry="2" constant="true"/><speciesReference species="Y" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="X" stoichiometry="3" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>X</ci><ci>X</ci><ci>Y</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="r4" reversible="false">
        <listOfReactants><speciesReference species="X" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>X</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"#;

#[test]
fn sbml_through_pkt_sbml() {
    let m = CoreModel::from_sbml(BRUSSELATOR_SBML, CoreModelOptions { parameters: Some(vec!["A".into(), "B".into()]), ..Default::default() }).unwrap();
    assert_eq!(m.state_dim(), 2);
    let (u, l) = ([0.7, 1.9], [1.0, 2.0]);
    let (mut r1, mut r2) = ([0.0; 2], [0.0; 2]);
    m.residual(&u, &l, &mut r1);
    Brusselator.residual(&u, &l, &mut r2);
    for i in 0..2 {
        close(r1[i], r2[i], 1e-14, "SBML residual");
    }
    let h = NormalFormCalculator::new(&m).hopf(&Brusselator::equilibrium(1.0, 2.0), &l).unwrap();
    close(h.l1, -0.5, 1e-12, "SBML l1");
}
