//! Golden bits: hashes of every output bit of an invented model with blocks of 1, 2 and 3 states (the dense
//! block paths with the size a constant, N = 1 and 2, and the general one), simulated and differentiated with
//! KenCarp5 (one lane, 4 lanes, the per-lane sensitivities at 8 lanes, the broadcast Jacobian at 8 and 16 lanes),
//! Kvaerno5 (the most predictor terms) and BDF (the multistep shifted factor). The hashes were taken from the code
//! before the speed series that keeps the bits (3ed1f0c, before 3eb237c): a change of any bit of any value, of a
//! step count, or of the code paths' operation order fails here, where the lane-against-lane and JIT-against-
//! interpreter tests cannot see it. The same hashes with and without the `jit` feature, with AVX2 and portable
//! kernels (they give the same bits). `GOLDEN_PRINT=1` prints the hashes instead of comparing them.
//!
//! What it sees (checked by mutation, 2026-12-25): a one-bit change of every result of the broadcast solve of the
//! 1- and 2-state blocks (the sensitivities' stage solves) or of their LU factors fails it; a one-bit change of the
//! 1- and 2-state Newton corrections does not (not even at rtol 1e-12): the corrections are added to states far
//! larger than they are, so their last bit rounds away. The bits of the small solves themselves are pinned by
//! pkt-linalg's tests against the general solve.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

const MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"golden","source":{"sbml_sha256":"0"},
"constants":[{"id":"kx","value":1.3},{"id":"dx","value":0.2},{"id":"ka","value":0.8},{"id":"vm","value":1.7},
  {"id":"km","value":0.4},{"id":"kb","value":0.9},{"id":"db","value":0.15},{"id":"kp","value":0.6},
  {"id":"k1","value":2.1},{"id":"k2","value":0.7},{"id":"k3","value":1.1},{"id":"dr","value":0.05}],
"discrete":[],
"states":[{"id":"X","initial":0.05},{"id":"A","initial":0.3},{"id":"B","initial":0.0},{"id":"P","initial":0.2},
  {"id":"Q","initial":0.1},{"id":"R","initial":0.0}],
"assignments":[],"initial_assignments":[],
"reactions":[
  {"id":"gx","rate":["*","kx","X",["-",1,"X"]],"stoichiometry":[["X",1]]},
  {"id":"lx","rate":["*","dx","X"],"stoichiometry":[["X",-1]]},
  {"id":"pa","rate":["*","ka","X"],"stoichiometry":[["A",1]]},
  {"id":"ab","rate":["/",["*","vm","A"],["+","km","A"]],"stoichiometry":[["A",-1],["B",1]]},
  {"id":"ba","rate":["*","kb","B","B"],"stoichiometry":[["B",-1],["A",1]]},
  {"id":"lb","rate":["*","db","B"],"stoichiometry":[["B",-1]]},
  {"id":"pp","rate":["*","kp","B"],"stoichiometry":[["P",1]]},
  {"id":"pq","rate":["/",["*","k1","P"],["+",1,"P"]],"stoichiometry":[["P",-1],["Q",1]]},
  {"id":"qr","rate":["*","k2","Q"],"stoichiometry":[["Q",-1],["R",1]]},
  {"id":"rp","rate":["/",["*","k3","R"],["+",0.5,"R"]],"stoichiometry":[["R",-1],["P",1]]},
  {"id":"lr","rate":["*","dr","R"],"stoichiometry":[["R",-1]]}],
"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

/// FNV-1a over the bits (every NaN one value).
struct Hash(u64);
impl Hash {
    fn new() -> Self {
        Hash(0xcbf2_9ce4_8422_2325)
    }
    fn u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn f(&mut self, x: f64) {
        self.u64(if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() });
    }
}

fn times() -> Vec<f64> {
    (0..=20).map(|i| i as f64 * 0.5).collect()
}

fn opts(method: Method) -> SimOptions {
    SimOptions { rtol: 1e-8, atol: 1e-10, method, max_steps: 100_000, ..Default::default() }
}

/// Tight tolerances: Newton iterates to near the last bit, so its corrections reach the results.
fn tight(method: Method) -> SimOptions {
    SimOptions { rtol: 1e-12, atol: 1e-14, ..opts(method) }
}

/// The constants of lane q: the model's scaled by 1 + 0.07 q (constant i also by 1 + 0.01 i).
fn lanes<const W: usize>(cv: &[f64]) -> Vec<[f64; W]> {
    cv.iter().enumerate().map(|(i, &v)| std::array::from_fn(|q| v * (1.0 + 0.07 * q as f64) * (1.0 + 0.01 * i as f64))).collect()
}

fn simulate<const W: usize>(c: &Compiled, cv: &[f64], sel: &[u32], m: Method) -> u64 {
    simulate_with::<W>(c, cv, sel, &opts(m))
}

fn simulate_with<const W: usize>(c: &Compiled, cv: &[f64], sel: &[u32], o: &SimOptions) -> u64 {
    let m = o.method;
    let r = c.simulate::<W>(Some(&lanes::<W>(cv)), &times(), sel, o).unwrap_or_else(|e| panic!("{m:?} W={W}: {e}"));
    let mut h = Hash::new();
    r.values.iter().flatten().flatten().for_each(|&x| h.f(x));
    // the solver's counts too: a change of a Newton correction's last bit can move a convergence decision while the
    // states round to the same bits
    for k in [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters] {
        h.u64(k as u64);
    }
    h.0
}

fn sensitivities<const W: usize>(c: &Compiled, cv: &[f64], sel: &[u32], m: Method) -> u64 {
    let r = c.sensitivities::<W>(Some(&lanes::<W>(cv)), &times(), sel, &opts(m)).unwrap_or_else(|e| panic!("{m:?} W={W}: {e}"));
    let mut h = Hash::new();
    r.values.iter().flatten().flatten().for_each(|&x| h.f(x));
    r.dvalues.iter().flatten().flatten().flatten().for_each(|&x| h.f(x));
    h.u64(r.forward_steps as u64);
    h.0
}

fn jacobian<const W: usize>(c: &Compiled, cv: &[f64], sel: &[u32], m: Method) -> u64 {
    let which: Vec<usize> = (0..cv.len()).collect();
    let (v, d) = c.jacobian_lanes::<W>(cv, &which, &times(), sel, &opts(m)).unwrap_or_else(|e| panic!("{m:?} W={W}: {e}"));
    let mut h = Hash::new();
    v.iter().flatten().for_each(|&x| h.f(x));
    d.iter().flatten().flatten().for_each(|&x| h.f(x));
    h.0
}

#[test]
fn golden_bits() {
    let c = Compiled::from_json(MODEL).unwrap();
    // three blocks (X; A, B; P, Q, R), the largest of 3 states, all nonlinear
    assert_eq!(c.structure_summary(), (3, 3, 3));
    let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| [1.3, 0.2, 0.8, 1.7, 0.4, 0.9, 0.15, 0.6, 2.1, 0.7, 1.1, 0.05][i]).collect();
    let sel: Vec<u32> = ["X", "A", "B", "P", "Q", "R"].iter().map(|id| c.reg_of(id).unwrap()).collect();
    let got = [
        ("KenCarp5 simulate W=1", simulate::<1>(&c, &cv, &sel, Method::KenCarp5)),
        ("KenCarp5 simulate W=4", simulate::<4>(&c, &cv, &sel, Method::KenCarp5)),
        ("Kvaerno5 simulate W=4", simulate::<4>(&c, &cv, &sel, Method::Kvaerno5)),
        ("KenCarp5 simulate W=1 rtol 1e-12", simulate_with::<1>(&c, &cv, &sel, &tight(Method::KenCarp5))),
        ("KenCarp5 simulate W=4 rtol 1e-12", simulate_with::<4>(&c, &cv, &sel, &tight(Method::KenCarp5))),
        ("BDF simulate W=1 rtol 1e-12", simulate_with::<1>(&c, &cv, &sel, &tight(Method::Bdf))),
        ("BDF simulate W=1", simulate::<1>(&c, &cv, &sel, Method::Bdf)),
        ("BDF simulate W=4", simulate::<4>(&c, &cv, &sel, Method::Bdf)),
        ("KenCarp5 sensitivities W=8", sensitivities::<8>(&c, &cv, &sel, Method::KenCarp5)),
        ("Kvaerno5 sensitivities W=4", sensitivities::<4>(&c, &cv, &sel, Method::Kvaerno5)),
        ("KenCarp5 jacobian W=8", jacobian::<8>(&c, &cv, &sel, Method::KenCarp5)),
        ("KenCarp5 jacobian W=16", jacobian::<16>(&c, &cv, &sel, Method::KenCarp5)),
    ];
    if std::env::var_os("GOLDEN_PRINT").is_some() {
        for (what, h) in &got {
            println!("        (\"{what}\", 0x{h:016x}),");
        }
        return;
    }
    let want: [(&str, u64); 12] = GOLDEN;
    let mut bad = vec![];
    for ((what, h), (w, e)) in got.iter().zip(want) {
        assert_eq!(*what, w);
        if *h != e {
            bad.push(format!("{what}: hash 0x{h:016x}, golden 0x{e:016x}"));
        }
    }
    assert!(bad.is_empty(), "bits changed:\n{}", bad.join("\n"));
}

const GOLDEN: [(&str, u64); 12] = [
    ("KenCarp5 simulate W=1", 0xf6bc845e4a52f7e8),
    ("KenCarp5 simulate W=4", 0x62376ae9d1a20026),
    ("Kvaerno5 simulate W=4", 0xdfbf4e430950f355),
    ("KenCarp5 simulate W=1 rtol 1e-12", 0x894dde2680c7ebe9),
    ("KenCarp5 simulate W=4 rtol 1e-12", 0xb6a8d14ca3b5e8dc),
    ("BDF simulate W=1 rtol 1e-12", 0xc64a432b8e6d8d35),
    ("BDF simulate W=1", 0xc35e97369c7af219),
    ("BDF simulate W=4", 0xed4300ed3870e90f),
    ("KenCarp5 sensitivities W=8", 0xdcd65ef375177419),
    ("Kvaerno5 sensitivities W=4", 0x3a5ec96c6377bb25),
    ("KenCarp5 jacobian W=8", 0x5ca1e637b1fa6db2),
    ("KenCarp5 jacobian W=16", 0x5ca1e637b1fa6db2),
];
