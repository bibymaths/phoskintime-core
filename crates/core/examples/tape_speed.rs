//! ns per tape instruction: arithmetic-only and mixed tapes, AVX2 against portable, W=4 and W=1.
use pktcore::lanes;
use pktcore::tape::{Ins, TOp};
fn tape(ops: &[TOp], len: u32, nin: u32) -> Vec<Ins> {
    let mut s = 12345u64;
    let mut rnd = |n: u32| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 33) as u32) % n
    };
    (0..len)
        .map(|k| {
            let op = ops[rnd(ops.len() as u32) as usize];
            Ins { op, d: nin + k, a: rnd(nin + k), b: rnd(nin + k), c: rnd(nin + k) }
        })
        .collect()
}
fn time<const W: usize>(ins: &[Ins], n: usize) -> f64 {
    let mut r: Vec<[f64; W]> = (0..n).map(|i| [1.0 + i as f64 * 1e-3; W]).collect();
    let reps = (10_000_000 / ins.len()).max(100);
    let t = std::time::Instant::now();
    for _ in 0..reps {
        lanes::eval::<W>(ins, &mut r);
        std::hint::black_box(&mut r);
    }
    t.elapsed().as_secs_f64() * 1e9 / (reps * ins.len()) as f64
}
fn main() {
    let arith = [TOp::Add, TOp::Sub, TOp::Mul, TOp::Div];
    let mixed = [TOp::Add, TOp::Mul, TOp::Mul, TOp::Sub, TOp::Div, TOp::Select, TOp::Geq, TOp::Max, TOp::Copy];
    let transc = [TOp::Add, TOp::Mul, TOp::Exp, TOp::Pow];
    let addmul = [TOp::Add, TOp::Mul, TOp::Sub];
    for len in [50u32, 300, 5000] {
    println!("-- tape length {len}");
    for (name, ops) in [("add/mul/sub", &addmul[..]), ("arith+div", &arith[..]), ("mixed", &mixed[..]), ("with exp/pow", &transc[..])] {
        let ins = tape(ops, len, 64);
        let n = 64 + len as usize;
        let a4 = time::<4>(&ins, n);
        lanes::force_portable(true);
        let p4 = time::<4>(&ins, n);
        let s1 = time::<1>(&ins, n);
        lanes::force_portable(false);
        println!("{name:14} ns/instruction: W=4 avx2 {a4:.2} | W=4 portable {p4:.2} | W=1 {s1:.2}  (per lane: {:.2} / {:.2} / {s1:.2})", a4 / 4.0, p4 / 4.0);
    }
    }
}
