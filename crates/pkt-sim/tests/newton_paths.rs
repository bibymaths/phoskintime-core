//! The Newton paths of the implicit Runge-Kutta stages (`rk::implicit_stage`), bits pinned: every value, count and
//! error message of runs that take each path of the 1- and 2-state dense blocks and of the general block, at 1 and
//! 4 lanes, for the methods that solve their stages there (SDIRK4, implicit Euler, Kvaerno, KenCarp, LSODA's stiff
//! corrector). The paths: convergence by the scaled correction and by the contraction-rate test; slow convergence
//! on old factors (new factors, `newton_max` 1 and 2); slow convergence on fresh factors (the step fails); a
//! non-finite lane on old factors (the block's values back to the stage's start, new factors) and on fresh ones
//! (the step fails); the exact solve of a linear block with a constant Jacobian; new factors when the step size
//! moved by more than 30 %. Four invented models: the golden model of `golden_bits.rs` (blocks of 1, 2 and 3
//! states), one whose states blow up in finite time (`X' = k X^2`, and `A`, `B` growing as `A B`, so lanes go
//! non-finite), one whose state's square root goes below 0, and a linear one (a block of 2 states and one of 1, constant Jacobians). Each hash folds a model's
//! runs of one method: the option sets below at 1 lane, or at 4 lanes. `GOLDEN_PRINT=1` prints the hashes instead
//! of comparing them. Pinned at b36ad45 (before the dense blocks' Newton with local values). Since 2026-12-27 the 1-
//! and 4-lane runs are hashed apart: a 4-lane run is a batch with per-lane step control (owner decision, ACCEPTANCE.md;
//! `solver/perlane.rs`, which takes the general block path for every block and is checked lane by lane against the
//! one-lane runs in `lane_independence.rs`); its hashes were taken then (and again when a batch whose every lane
//! fails took lane 0's error as its set alone gives it), the one-lane hashes checked equal to the code before it
//! (e79f747); `four_lanes_are_their_sets_alone` checks the 4-lane runs lane by lane.
use pkt_sim::integrate::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions, StepControl};

const GOLDEN_MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"golden","source":{"sbml_sha256":"0"},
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

/// X' = kx X^2 blows up at t = 1 / (kx X0) (lane q: kx (1 + 0.07 q)): 9.1, 8.5, 8.0 and 7.5 at X0 = 1 and
/// kx = 0.11, within the 10 time units; A and B (one block) grow as ka A B, faster (a non-finite lane in the block
/// of 2; the block of 1 is stopped by the step control before its Newton overflows).
const BLOWUP_MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"blowup","source":{"sbml_sha256":"0"},
"constants":[{"id":"kx","value":0.11},{"id":"ka","value":0.3},{"id":"da","value":0.1}],
"discrete":[],
"states":[{"id":"X","initial":1.0},{"id":"A","initial":0.6},{"id":"B","initial":0.4}],
"assignments":[],"initial_assignments":[],
"reactions":[
  {"id":"gx","rate":["*","kx","X","X"],"stoichiometry":[["X",1]]},
  {"id":"gab","rate":["*","ka","A","B"],"stoichiometry":[["A",1],["B",1]]},
  {"id":"la","rate":["*","da","A"],"stoichiometry":[["A",-1]]}],
"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

/// S' = -ks sqrt(S) reaches 0 at t = 2 sqrt(S0) / ks (4 at S0 = 1, ks = 0.5), and a Newton iterate below 0 is NaN
/// (a non-finite lane in a block of 1).
const ROOT_MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"root","source":{"sbml_sha256":"0"},
"constants":[{"id":"ks","value":0.5}],
"discrete":[],
"states":[{"id":"S","initial":1.0}],
"assignments":[],"initial_assignments":[],
"reactions":[{"id":"ls","rate":["*","ks",["sqrt","S"]],"stoichiometry":[["S",-1]]}],
"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

/// Linear, with constant Jacobians: X and Y exchange (one block of 2), Z decays (a block of 1), and Y feeds Z.
const LINEAR_MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"linear","source":{"sbml_sha256":"0"},
"constants":[{"id":"k1","value":3.0},{"id":"k2","value":1.2},{"id":"d","value":0.4},{"id":"k3","value":25.0}],
"discrete":[],
"states":[{"id":"X","initial":1.0},{"id":"Y","initial":0.0},{"id":"Z","initial":0.5}],
"assignments":[],"initial_assignments":[],
"reactions":[
  {"id":"xy","rate":["*","k1","X"],"stoichiometry":[["X",-1],["Y",1]]},
  {"id":"yx","rate":["*","k2","Y"],"stoichiometry":[["Y",-1],["X",1]]},
  {"id":"yz","rate":["*","d","Y"],"stoichiometry":[["Y",-1],["Z",1]]},
  {"id":"lz","rate":["*","k3","Z"],"stoichiometry":[["Z",-1]]}],
"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

/// The methods whose stages `rk::implicit_stage` solves.
const METHODS: [Method; 7] =
    [Method::Sdirk4, Method::ImplicitEuler, Method::Kvaerno3, Method::Kvaerno5, Method::KenCarp3, Method::KenCarp5, Method::Lsoda];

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
    fn s(&mut self, s: &str) {
        s.bytes().for_each(|b| self.u64(b as u64));
    }
}

fn times() -> Vec<f64> {
    (0..=20).map(|i| i as f64 * 0.5).collect()
}

/// The option sets: default tolerances; Newton on one set of factors at most once and twice (slow convergence on
/// old and fresh factors); loose tolerances (long steps, the contraction-rate test); constant steps (the exact
/// solve keeps its factors).
fn option_sets(method: Method) -> Vec<(&'static str, SimOptions)> {
    let base = SimOptions { rtol: 1e-8, atol: 1e-10, method, max_steps: 20_000, step_control: StepControl::PerLane, ..Default::default() };
    vec![
        ("default", base.clone()),
        ("newton_max 1", SimOptions { newton_max: 1, ..base.clone() }),
        ("newton_max 2", SimOptions { newton_max: 2, ..base.clone() }),
        ("loose", SimOptions { rtol: 1e-3, atol: 1e-6, newton_tol: 0.3, ..base.clone() }),
        ("constant steps", SimOptions { controller: Controller::constant(1.0 / 16.0), ..base }),
    ]
}

/// The constants of lane q: the model's scaled by 1 + 0.07 q.
fn lanes<const W: usize>(cv: &[f64]) -> Vec<[f64; W]> {
    cv.iter().map(|&v| std::array::from_fn(|q| v * (1.0 + 0.07 * q as f64))).collect()
}

fn run<const W: usize>(h: &mut Hash, c: &Compiled, cv: &[f64], sel: &[u32], o: &SimOptions) {
    match c.simulate::<W>(Some(&lanes::<W>(cv)), &times(), sel, o) {
        Ok(r) => {
            r.values.iter().flatten().flatten().for_each(|&x| h.f(x));
            for k in [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters] {
                h.u64(k as u64);
            }
            for e in &r.lane_errors {
                h.s(e.as_deref().unwrap_or("-"));
            }
        }
        Err(e) => h.s(&e.to_string()),
    }
}

/// The hash of every option set's runs at one lane (`wide` false) or at 4 lanes (true): kept apart, so that a change
/// of the batches (per-lane step control, owner decision 2026-12-27) shows the one-lane bits unchanged.
fn model_hash(c: &Compiled, sel: &[u32], method: Method, wide: bool) -> u64 {
    let cv: Vec<f64> = c.const_default.clone();
    let mut h = Hash::new();
    for (what, o) in option_sets(method) {
        h.s(what);
        if wide {
            run::<4>(&mut h, c, &cv, sel, &o);
        } else {
            run::<1>(&mut h, c, &cv, sel, &o);
        }
    }
    h.0
}

/// The 4-lane runs of the golden hashes, lane by lane, are their sets alone (per-lane step control, owner decision
/// 2026-12-27): each lane's values bit for bit and its error, and when every lane fails, the batch's error is lane
/// 0's alone; on every path, model and method.
#[test]
fn four_lanes_are_their_sets_alone() {
    let models = [GOLDEN_MODEL, BLOWUP_MODEL, ROOT_MODEL, LINEAR_MODEL];
    let mut n = 0;
    for json in models {
        let c = Compiled::from_json(json).unwrap();
        let sel: Vec<u32> = c.state_regs.clone();
        let cv: Vec<f64> = c.const_default.clone();
        let four_c = lanes::<4>(&cv);
        for m in METHODS {
            for (what, o) in option_sets(m) {
                let alone: Vec<_> = (0..4)
                    .map(|q| {
                        let one: Vec<[f64; 1]> = four_c.iter().map(|v| [v[q]]).collect();
                        c.simulate::<1>(Some(&one), &times(), &sel, &o)
                    })
                    .collect();
                let text = |e: &pkt_model::error::CoreError| match e {
                    pkt_model::error::CoreError::SolveFailed { reason, time, .. } => {
                        format!("solve failed at t = {time}: {reason}")
                    }
                    e => e.to_string(),
                };
                match c.simulate::<4>(Some(&four_c), &times(), &sel, &o) {
                    Ok(b) => {
                        for (q, a) in alone.iter().enumerate() {
                            match a {
                                Ok(a) => {
                                    assert!(b.lane_errors[q].is_none(), "{} {what} lane {q}", m.name());
                                    for (ra, rb) in a.values.iter().zip(&b.values) {
                                        for (x, y) in ra.iter().zip(rb) {
                                            assert_eq!(x[0].to_bits(), y[q].to_bits(), "{} {what} lane {q}", m.name());
                                        }
                                    }
                                }
                                Err(e) => assert_eq!(b.lane_errors[q].as_deref(), Some(text(e).as_str()), "{} {what} lane {q}", m.name()),
                            }
                        }
                    }
                    Err(e) => {
                        assert!(alone.iter().all(|a| a.is_err()), "{} {what}: the batch failed ({e})", m.name());
                        assert_eq!(e.to_string(), alone[0].as_ref().unwrap_err().to_string(), "{} {what}", m.name());
                    }
                }
                n += 1;
            }
        }
    }
    assert!(n > 100, "{n}");
}

#[test]
fn newton_paths_golden_bits() {
    let golden = Compiled::from_json(GOLDEN_MODEL).unwrap();
    let blowup = Compiled::from_json(BLOWUP_MODEL).unwrap();
    let root = Compiled::from_json(ROOT_MODEL).unwrap();
    let linear = Compiled::from_json(LINEAR_MODEL).unwrap();
    // the block structures the paths need: dense blocks of 1 and 2 states (and one of 3) nonlinear, and linear
    // ones with constant Jacobians
    let shape = |c: &Compiled| {
        let mut v: Vec<(usize, bool, bool)> = c.blocks.iter().map(|b| (b.states.len(), b.linear, b.jac_const)).collect();
        v.sort();
        v
    };
    assert_eq!(shape(&golden), [(1, false, false), (2, false, false), (3, false, false)]);
    assert_eq!(shape(&blowup), [(1, false, false), (2, false, false)]);
    assert_eq!(shape(&root), [(1, false, false)]);
    assert_eq!(shape(&linear), [(1, true, true), (2, true, true)]);
    let sel = |c: &Compiled, ids: &[&str]| -> Vec<u32> { ids.iter().map(|id| c.reg_of(id).unwrap()).collect() };
    let models = [
        ("golden", &golden, sel(&golden, &["X", "A", "B", "P", "Q", "R"])),
        ("blowup", &blowup, sel(&blowup, &["X", "A", "B"])),
        ("root", &root, sel(&root, &["S"])),
        ("linear", &linear, sel(&linear, &["X", "Y", "Z"])),
    ];
    let mut got = vec![];
    for (name, c, s) in &models {
        for m in METHODS {
            got.push((format!("{name} {} W=1", m.name()), model_hash(c, s, m, false)));
            got.push((format!("{name} {} W=4", m.name()), model_hash(c, s, m, true)));
        }
    }
    if std::env::var_os("GOLDEN_PRINT").is_some() {
        for (what, h) in &got {
            println!("    (\"{what}\", 0x{h:016x}),");
        }
        return;
    }
    assert_eq!(got.len(), NEWTON_PATHS.len(), "one hash per model and method");
    let mut bad = vec![];
    for ((what, h), &(w, e)) in got.iter().zip(NEWTON_PATHS) {
        assert_eq!(what, w);
        if *h != e {
            bad.push(format!("{what}: hash 0x{h:016x}, golden 0x{e:016x}"));
        }
    }
    assert!(bad.is_empty(), "bits changed:\n{}", bad.join("\n"));
}

const NEWTON_PATHS: &[(&str, u64)] = &[
    ("golden sdirk4 W=1", 0x7f3ac495d944f024),
    ("golden sdirk4 W=4", 0x07ce54e9b113d3d5),
    ("golden implicit_euler W=1", 0x0db482206524a48b),
    ("golden implicit_euler W=4", 0x7366e2d459b99ab1),
    ("golden kvaerno3 W=1", 0x735367e85dc07dae),
    ("golden kvaerno3 W=4", 0x5fd3ef94a44c15a5),
    ("golden kvaerno5 W=1", 0xf1417ddfe55dd9d6),
    ("golden kvaerno5 W=4", 0x78c0a90831778cab),
    ("golden kencarp3 W=1", 0x40df97636183a4b8),
    ("golden kencarp3 W=4", 0x8febd98e504fda74),
    ("golden kencarp5 W=1", 0x2f8311621168e92b),
    ("golden kencarp5 W=4", 0xafc35f225e9496fb),
    ("golden lsoda W=1", 0xb79a971b44265c03),
    ("golden lsoda W=4", 0x3254e00c2f69181e),
    ("blowup sdirk4 W=1", 0x9cc7e86fe1e25d26),
    ("blowup sdirk4 W=4", 0x9cc7e86fe1e25d26),
    ("blowup implicit_euler W=1", 0xb538df5f1bcfbe0c),
    ("blowup implicit_euler W=4", 0xb538df5f1bcfbe0c),
    ("blowup kvaerno3 W=1", 0x109b6ef43109b4cf),
    ("blowup kvaerno3 W=4", 0x109b6ef43109b4cf),
    ("blowup kvaerno5 W=1", 0x1a1a7f9ead2faf72),
    ("blowup kvaerno5 W=4", 0x1a1a7f9ead2faf72),
    ("blowup kencarp3 W=1", 0xac9a75fad70f0f96),
    ("blowup kencarp3 W=4", 0xac9a75fad70f0f96),
    ("blowup kencarp5 W=1", 0x4dbbbce779af07aa),
    ("blowup kencarp5 W=4", 0x4dbbbce779af07aa),
    ("blowup lsoda W=1", 0xcea58dc20b8cf4d2),
    ("blowup lsoda W=4", 0xcea58dc20b8cf4d2),
    ("root sdirk4 W=1", 0xb98b5c40602e7e30),
    ("root sdirk4 W=4", 0xb98b5c40602e7e30),
    ("root implicit_euler W=1", 0xbeb1a7223c87a747),
    ("root implicit_euler W=4", 0xbeb1a7223c87a747),
    ("root kvaerno3 W=1", 0x786e0c5558a30faa),
    ("root kvaerno3 W=4", 0x786e0c5558a30faa),
    ("root kvaerno5 W=1", 0x2087a34adb234db2),
    ("root kvaerno5 W=4", 0x2087a34adb234db2),
    ("root kencarp3 W=1", 0x51aedba7a4a51484),
    ("root kencarp3 W=4", 0x51aedba7a4a51484),
    ("root kencarp5 W=1", 0x1e5b456ec92ee794),
    ("root kencarp5 W=4", 0x1e5b456ec92ee794),
    ("root lsoda W=1", 0x39b4f93770717b78),
    ("root lsoda W=4", 0x39b4f93770717b78),
    ("linear sdirk4 W=1", 0x5d4c4cdb588090a8),
    ("linear sdirk4 W=4", 0x47b6e06e61fd3b46),
    ("linear implicit_euler W=1", 0xc782676941c7de6d),
    ("linear implicit_euler W=4", 0x1d6a9a842e5e5c2c),
    ("linear kvaerno3 W=1", 0xa7d4a471950ef433),
    ("linear kvaerno3 W=4", 0xb0914b83609fdf88),
    ("linear kvaerno5 W=1", 0xb3fc08645670056f),
    ("linear kvaerno5 W=4", 0xa0c433920bd8723c),
    ("linear kencarp3 W=1", 0xd3765d291ba5b5f6),
    ("linear kencarp3 W=4", 0x8924277587584341),
    ("linear kencarp5 W=1", 0x2b3cdd5ad06ab6c4),
    ("linear kencarp5 W=4", 0xf3fbf5be843e64eb),
    ("linear lsoda W=1", 0x9261af48398201ca),
    ("linear lsoda W=4", 0x19fa86f064fb9e6e),
];
