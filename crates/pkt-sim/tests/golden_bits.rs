//! Golden bits: hashes of every output bit of an invented model with blocks of 1, 2 and 3 states (the dense
//! block paths with the size a constant, N = 1 and 2, and the general one), simulated and differentiated with
//! KenCarp5 (one lane, 4 lanes, the per-lane sensitivities at 8 lanes, the broadcast Jacobian at 8 and 16 lanes),
//! Kvaerno5 (the most predictor terms) and BDF (the multistep shifted factor). The hashes were taken from the code
//! before the speed series that keeps the bits (3ed1f0c, before 3eb237c): a change of any bit of any value, of a
//! step count, or of the code paths' operation order fails here, where the lane-against-lane and JIT-against-
//! interpreter tests cannot see it. The same hashes with and without the `jit` feature, with AVX2 and portable
//! kernels (they give the same bits). `GOLDEN_PRINT=1` prints the hashes instead of comparing them. The simulations
//! at 4 lanes (no step recording) are batches with per-lane step control since 2026-12-27 (owner decision,
//! ACCEPTANCE.md; `solver/perlane.rs`, each lane the bits of its set alone, `lane_independence.rs`): their hashes
//! were taken then; every one-lane, sensitivity and Jacobian hash is unchanged.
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

/// Every method (`Method::ALL`) at 1 and 4 lanes, adaptive and with constant steps, on the model above: the bits of
/// every value and count, pinned at d60deb0 (taken before the change of the Runge-Kutta stage sums' loop order;
/// the same with the JIT on and off and with portable kernels). The test above covers three methods; this one the
/// explicit methods' new-state sum (not stiffly accurate), the error sums and every tableau's stage sums. A method
/// that refuses a run (Euler without constant steps) gives its error message's hash. Equal hashes are expected
/// where the runs are the same: Dopri5 and RK45 (one tableau), Bosh3 and RK23, at constant steps (the error
/// estimate unused), and Euler's refusal at 1 and 4 lanes.
#[test]
fn every_method_golden_bits() {
    use pkt_sim::integrate::rk::Controller;
    let c = Compiled::from_json(MODEL).unwrap();
    let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| [1.3, 0.2, 0.8, 1.7, 0.4, 0.9, 0.15, 0.6, 2.1, 0.7, 1.1, 0.05][i]).collect();
    let sel: Vec<u32> = ["X", "A", "B", "P", "Q", "R"].iter().map(|id| c.reg_of(id).unwrap()).collect();
    fn run<const W: usize>(c: &Compiled, cv: &[f64], sel: &[u32], o: &SimOptions) -> u64 {
        match c.simulate::<W>(Some(&lanes::<W>(cv)), &times(), sel, o) {
            Ok(r) => {
                let mut h = Hash::new();
                r.values.iter().flatten().flatten().for_each(|&x| h.f(x));
                for k in [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters] {
                    h.u64(k as u64);
                }
                h.0
            }
            Err(e) => {
                let mut h = Hash::new();
                e.to_string().bytes().for_each(|b| h.u64(b as u64));
                h.0
            }
        }
    }
    let mut got = vec![];
    for m in Method::ALL {
        let adaptive = SimOptions { rtol: 1e-6, atol: 1e-9, ..opts(m) };
        let constant = SimOptions { controller: Controller::constant(1.0 / 64.0), ..opts(m) };
        got.push((format!("{m:?} W=1"), run::<1>(&c, &cv, &sel, &adaptive)));
        got.push((format!("{m:?} W=4"), run::<4>(&c, &cv, &sel, &adaptive)));
        got.push((format!("{m:?} W=4 constant"), run::<4>(&c, &cv, &sel, &constant)));
    }
    if std::env::var_os("GOLDEN_PRINT").is_some() {
        for (what, h) in &got {
            println!("    (\"{what}\", 0x{h:016x}),");
        }
        return;
    }
    assert_eq!(got.len(), EVERY_METHOD.len());
    let mut bad = vec![];
    for ((what, h), (w, e)) in got.iter().zip(EVERY_METHOD) {
        assert_eq!(what, w);
        if *h != e {
            bad.push(format!("{what}: hash 0x{h:016x}, golden 0x{e:016x}"));
        }
    }
    assert!(bad.is_empty(), "bits changed:\n{}", bad.join("\n"));
}

const EVERY_METHOD: [(&str, u64); 69] = [
    ("Sdirk4 W=1", 0xcb8bd759bc711cc1),
    ("Sdirk4 W=4", 0x74ede2a5ea782aa4),
    ("Sdirk4 W=4 constant", 0x758dd07c3c3abe0b),
    ("Euler W=1", 0xd4eb6730e587ab0f),
    ("Euler W=4", 0xd4eb6730e587ab0f),
    ("Euler W=4 constant", 0x8bba1590bff18ca1),
    ("Heun W=1", 0xe627e0624becd19f),
    ("Heun W=4", 0x22ac9af29ba99a7e),
    ("Heun W=4 constant", 0x105da743d76d1962),
    ("Midpoint W=1", 0xf1780d1cb01aea13),
    ("Midpoint W=4", 0x948f4c29173565aa),
    ("Midpoint W=4 constant", 0x44c7edb217aad06e),
    ("Ralston W=1", 0xf7205569d9a2e54c),
    ("Ralston W=4", 0x03a45aad77e5a492),
    ("Ralston W=4 constant", 0x9571272c499157d3),
    ("Bosh3 W=1", 0xbf64e3d8a6578dfa),
    ("Bosh3 W=4", 0x10d5c20199cd603b),
    ("Bosh3 W=4 constant", 0x75fa2e6f817bbba0),
    ("Tsit5 W=1", 0x9444efeaa50807f6),
    ("Tsit5 W=4", 0x4378a61af688ab46),
    ("Tsit5 W=4 constant", 0x59125e9ed72db098),
    ("Dopri5 W=1", 0x0a1c3d0c0d39d64f),
    ("Dopri5 W=4", 0x756ca0421fd3f5de),
    ("Dopri5 W=4 constant", 0x0fb7f6d3545b3b92),
    ("Dopri8 W=1", 0x43aec38972770312),
    ("Dopri8 W=4", 0x60103c510b620523),
    ("Dopri8 W=4 constant", 0x2b74903a8656efa8),
    ("Rk23 W=1", 0xa59e93b70d84447d),
    ("Rk23 W=4", 0x0dd3732b3cb23107),
    ("Rk23 W=4 constant", 0x75fa2e6f817bbba0),
    ("Rk45 W=1", 0x80ea75ea1fa867f3),
    ("Rk45 W=4", 0x9707a14f58158c0a),
    ("Rk45 W=4 constant", 0x0fb7f6d3545b3b92),
    ("Dop853 W=1", 0x0af0567353600759),
    ("Dop853 W=4", 0x9a1bc42eddd84cc7),
    ("Dop853 W=4 constant", 0x50ec31356f466868),
    ("ImplicitEuler W=1", 0xa0a181e30fd22339),
    ("ImplicitEuler W=4", 0x31af7bb45d48436c),
    ("ImplicitEuler W=4 constant", 0x5098b940705139c1),
    ("Kvaerno3 W=1", 0x00d03b00b60db4d0),
    ("Kvaerno3 W=4", 0x2d8e4e59c0f0b51a),
    ("Kvaerno3 W=4 constant", 0xa7fec781b9e8a557),
    ("Kvaerno4 W=1", 0x4fdb0fc722d3aeee),
    ("Kvaerno4 W=4", 0x722bf34cc88b2f8e),
    ("Kvaerno4 W=4 constant", 0x1c38d4f655adb036),
    ("Kvaerno5 W=1", 0xfaebbf31382536b9),
    ("Kvaerno5 W=4", 0xa7d2d0f17e175ab3),
    ("Kvaerno5 W=4 constant", 0x5c1ab629abac3988),
    ("KenCarp3 W=1", 0xf5a97e052f1c3220),
    ("KenCarp3 W=4", 0xfafeed5c04cae27f),
    ("KenCarp3 W=4 constant", 0x56b38ffb29dab81a),
    ("KenCarp4 W=1", 0x2829e27f9d72a634),
    ("KenCarp4 W=4", 0x7d547cd6c746aaf4),
    ("KenCarp4 W=4 constant", 0x25683c6cb127d100),
    ("KenCarp5 W=1", 0x6565106934f28c38),
    ("KenCarp5 W=4", 0xb7cc452116c6f57e),
    ("KenCarp5 W=4 constant", 0xf3da1a035ca7d952),
    ("Sil3 W=1", 0xb6a412917241d311),
    ("Sil3 W=4", 0xd02b30a7202c85b8),
    ("Sil3 W=4 constant", 0xc91de65f150709df),
    ("Radau5 W=1", 0xe66a17eeeba11173),
    ("Radau5 W=4", 0x4e026dad4187317a),
    ("Radau5 W=4 constant", 0xf47817b681048826),
    ("Bdf W=1", 0x0cf1803499cd574d),
    ("Bdf W=4", 0x2d9c1d846524fb08),
    ("Bdf W=4 constant", 0x9d820e3adf6974e5),
    ("Lsoda W=1", 0x9b42081fe21de1a9),
    ("Lsoda W=4", 0xcaf52df3f066787f),
    ("Lsoda W=4 constant", 0x3e6c22f38b958d10),
];

const GOLDEN: [(&str, u64); 12] = [
    ("KenCarp5 simulate W=1", 0xf6bc845e4a52f7e8),
    ("KenCarp5 simulate W=4", 0x716d76a87d49ad5e),
    ("Kvaerno5 simulate W=4", 0x64422320963702da),
    ("KenCarp5 simulate W=1 rtol 1e-12", 0x894dde2680c7ebe9),
    ("KenCarp5 simulate W=4 rtol 1e-12", 0x54c3fd44974be08a),
    ("BDF simulate W=1 rtol 1e-12", 0xc64a432b8e6d8d35),
    ("BDF simulate W=1", 0xc35e97369c7af219),
    ("BDF simulate W=4", 0x763a2deb614c8882),
    ("KenCarp5 sensitivities W=8", 0xdcd65ef375177419),
    ("Kvaerno5 sensitivities W=4", 0x3a5ec96c6377bb25),
    ("KenCarp5 jacobian W=8", 0x5ca1e637b1fa6db2),
    ("KenCarp5 jacobian W=16", 0x5ca1e637b1fa6db2),
];

/// `StepControl::Shared` (one step size for a batch, the behaviour before per-lane step control): every 4-lane run of
/// the two tests above gives the bits pinned before per-lane step control (`e79f747`), so the option is the earlier
/// batch exactly.
#[test]
fn shared_step_control_keeps_the_earlier_batch_bits() {
    use pkt_sim::integrate::rk::Controller;
    use pkt_sim::solver::StepControl;
    let c = Compiled::from_json(MODEL).unwrap();
    let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| [1.3, 0.2, 0.8, 1.7, 0.4, 0.9, 0.15, 0.6, 2.1, 0.7, 1.1, 0.05][i]).collect();
    let sel: Vec<u32> = ["X", "A", "B", "P", "Q", "R"].iter().map(|id| c.reg_of(id).unwrap()).collect();
    let shared = |o: SimOptions| SimOptions { step_control: StepControl::Shared, ..o };
    let run = |o: &SimOptions| -> u64 {
        match c.simulate::<4>(Some(&lanes::<4>(&cv)), &times(), &sel, o) {
            Ok(r) => {
                let mut h = Hash::new();
                r.values.iter().flatten().flatten().for_each(|&x| h.f(x));
                for k in [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters] {
                    h.u64(k as u64);
                }
                h.0
            }
            Err(e) => {
                let mut h = Hash::new();
                e.to_string().bytes().for_each(|b| h.u64(b as u64));
                h.0
            }
        }
    };
    let mut got = vec![];
    for m in Method::ALL {
        got.push((format!("{m:?} W=4"), run(&shared(SimOptions { rtol: 1e-6, atol: 1e-9, ..opts(m) }))));
        got.push((format!("{m:?} W=4 constant"), run(&shared(SimOptions { controller: Controller::constant(1.0 / 64.0), ..opts(m) }))));
    }
    got.push(("KenCarp5 simulate W=4".into(), simulate_with::<4>(&c, &cv, &sel, &shared(opts(Method::KenCarp5)))));
    got.push(("Kvaerno5 simulate W=4".into(), simulate_with::<4>(&c, &cv, &sel, &shared(opts(Method::Kvaerno5)))));
    got.push(("KenCarp5 simulate W=4 rtol 1e-12".into(), simulate_with::<4>(&c, &cv, &sel, &shared(tight(Method::KenCarp5)))));
    got.push(("BDF simulate W=4".into(), simulate_with::<4>(&c, &cv, &sel, &shared(opts(Method::Bdf)))));
    let mut bad = vec![];
    for (what, h) in &got {
        match SHARED_W4.iter().find(|(w, _)| w == what) {
            Some((_, e)) if e == h => {}
            Some((_, e)) => bad.push(format!("{what}: hash 0x{h:016x}, pinned 0x{e:016x}")),
            None => bad.push(format!("{what}: no pinned hash")),
        }
    }
    assert_eq!(got.len(), SHARED_W4.len());
    assert!(bad.is_empty(), "shared step control differs from the earlier batch:\n{}", bad.join("\n"));
}

/// The 4-lane hashes of `golden_bits` and `every_method_golden_bits` at `e79f747`, before per-lane step control.
const SHARED_W4: [(&str, u64); 50] = [
    ("Sdirk4 W=4", 0x4bd56aaf50d96a0e),
    ("Sdirk4 W=4 constant", 0x084a84c3c0ba3a15),
    ("Euler W=4", 0xd4eb6730e587ab0f),
    ("Euler W=4 constant", 0x8bba1590bff18ca1),
    ("Heun W=4", 0xfa2d0b555fb32e7d),
    ("Heun W=4 constant", 0x105da743d76d1962),
    ("Midpoint W=4", 0x30a34047dc238b3d),
    ("Midpoint W=4 constant", 0x44c7edb217aad06e),
    ("Ralston W=4", 0xfd72b072e9cef16d),
    ("Ralston W=4 constant", 0x9571272c499157d3),
    ("Bosh3 W=4", 0x2e227508ad04a1d6),
    ("Bosh3 W=4 constant", 0x75fa2e6f817bbba0),
    ("Tsit5 W=4", 0xa8f46f8a324a0f35),
    ("Tsit5 W=4 constant", 0x59125e9ed72db098),
    ("Dopri5 W=4", 0x481a244a27de638d),
    ("Dopri5 W=4 constant", 0x0fb7f6d3545b3b92),
    ("Dopri8 W=4", 0x5722726b01e83b8f),
    ("Dopri8 W=4 constant", 0x2b74903a8656efa8),
    ("Rk23 W=4", 0x80281f6b0406fe95),
    ("Rk23 W=4 constant", 0x75fa2e6f817bbba0),
    ("Rk45 W=4", 0x421c52d58fc06459),
    ("Rk45 W=4 constant", 0x0fb7f6d3545b3b92),
    ("Dop853 W=4", 0x9e8b202e02554713),
    ("Dop853 W=4 constant", 0x50ec31356f466868),
    ("ImplicitEuler W=4", 0x84ccd4ca5e54b563),
    ("ImplicitEuler W=4 constant", 0x6e104b27192f433e),
    ("Kvaerno3 W=4", 0xea903cf59942b81f),
    ("Kvaerno3 W=4 constant", 0xae505b1eefacafe9),
    ("Kvaerno4 W=4", 0x9c41a27ba4f70fc1),
    ("Kvaerno4 W=4 constant", 0x8c853c3b9837c517),
    ("Kvaerno5 W=4", 0xba897f73f29deb70),
    ("Kvaerno5 W=4 constant", 0x6e1fbea41c78d9e1),
    ("KenCarp3 W=4", 0x110e15705577dbd7),
    ("KenCarp3 W=4 constant", 0x8984beae6d867e15),
    ("KenCarp4 W=4", 0x98c048d618705e73),
    ("KenCarp4 W=4 constant", 0x098c0696ee6cabe7),
    ("KenCarp5 W=4", 0xd8da42b757f4ca0b),
    ("KenCarp5 W=4 constant", 0xe3f807b830275279),
    ("Sil3 W=4", 0x5c181d2fe33165c8),
    ("Sil3 W=4 constant", 0x2ad1dfb9c7055088),
    ("Radau5 W=4", 0x097a9def9ffc3f69),
    ("Radau5 W=4 constant", 0xf47817b681048826),
    ("Bdf W=4", 0x077cd2a3b253cdf1),
    ("Bdf W=4 constant", 0x9d820e3adf6974e5),
    ("Lsoda W=4", 0xb5720d4f184dc4ce),
    ("Lsoda W=4 constant", 0x3e6c22f38b958d10),
    ("KenCarp5 simulate W=4", 0x62376ae9d1a20026),
    ("Kvaerno5 simulate W=4", 0xdfbf4e430950f355),
    ("KenCarp5 simulate W=4 rtol 1e-12", 0xb6a8d14ca3b5e8dc),
    ("BDF simulate W=4", 0xed4300ed3870e90f),
];
