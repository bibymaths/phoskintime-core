//! The JIT's code against the one-lane interpreter (`lanes::eval::<1>`, the reference) and the portable kernel,
//! on random tapes over every operation: special values (NaN, ±0, ±inf, subnormals, huge and tiny), aliasing
//! (destinations that are operands, symbol registers overwritten and read again, inputs overwritten), short tapes
//! and long ones (several chunks, reads far behind the forwarding window). The whole register file is compared
//! after every tape: the same bits as the interpreter, NaN payloads and signs included (+0 and -0 differ); against
//! the portable kernel the lane kernels' contract (a NaN where it has one). Only with the `jit` feature on x86-64.
#![cfg(all(feature = "jit", target_arch = "x86_64"))]
use pkt_kernels::tape::{Ins, TOp, Tape};
use pkt_kernels::{jit, lanes};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // SplitMix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn value(&mut self) -> f64 {
        match self.below(20) {
            0 => f64::NAN,
            1 => -f64::NAN,
            2 => f64::from_bits(0x7ff8_0000_0000_1234), // a quiet NaN with a payload
            3 => 0.0,
            4 => -0.0,
            5 => f64::INFINITY,
            6 => f64::NEG_INFINITY,
            7 => 1.0,
            8 => -1.0,
            9 => f64::from_bits(1),                  // smallest subnormal
            10 => -f64::MIN_POSITIVE / 3.0,          // subnormal
            11 => f64::MAX,
            12 => (self.below(7) as f64) - 3.0,       // small integers: pow's exact exponents 1, 2, 3
            13 => 0.5,
            14 => f64::from_bits(0xfff0_0000_0000_0001), // a signalling NaN, negative
            _ => (self.next() as f64 / u64::MAX as f64 - 0.5) * 10f64.powi(self.below(13) as i32 - 6),
        }
    }
}

const OPS: [TOp; 38] = [
    TOp::Copy, TOp::Add, TOp::Sub, TOp::Mul, TOp::Div, TOp::Neg, TOp::Pow, TOp::Exp, TOp::Ln, TOp::Log10,
    TOp::Sqrt, TOp::Abs, TOp::Sign, TOp::Floor, TOp::Ceil, TOp::Sin, TOp::Cos, TOp::Tan, TOp::Sinh, TOp::Cosh,
    TOp::Tanh, TOp::Asin, TOp::Acos, TOp::Atan, TOp::Factorial, TOp::Min, TOp::Max, TOp::Lt, TOp::Leq, TOp::Gt, TOp::Geq, TOp::Eq, TOp::Neq, TOp::And, TOp::Or,
    TOp::Xor, TOp::Not, TOp::Select,
];

/// A random tape of `len` instructions over `nreg` registers. `alias`: destinations anywhere (inputs, operands of
/// the same instruction, registers read before); else fresh destinations above the `nin` inputs, read later.
fn tape(rng: &mut Rng, len: usize, nreg: u32, nin: u32, alias: bool, ops: &[TOp]) -> Vec<Ins> {
    (0..len)
        .map(|k| {
            let op = ops[rng.below(ops.len() as u64) as usize];
            let (d, avail) = if alias {
                (rng.below(nreg as u64) as u32, nreg)
            } else {
                let d = nin + k as u32;
                (d, d)
            };
            let mut pick = || {
                // mostly recent registers (forwarded values), sometimes old ones (reloads)
                if rng.below(3) > 0 && avail > 8 {
                    avail - 1 - rng.below(8.min(avail as u64)) as u32
                } else {
                    rng.below(avail as u64) as u32
                }
            };
            let (mut a, b, c) = (pick(), pick(), pick());
            if alias && rng.below(4) == 0 {
                a = d; // d == a
            }
            Ins { op, d, a, b, c }
        })
        .collect()
}

#[derive(Default)]
struct Count {
    values: usize,
    nan: usize,
}

/// Run `ins` with the JIT, the interpreter and the portable kernel on the same random register file and compare.
fn check(ins: Vec<Ins>, nreg: usize, rng: &mut Rng, n: &mut Count) {
    let r0: Vec<[f64; 1]> = (0..nreg).map(|_| [rng.value()]).collect();
    assert!(lanes::check_tape(&ins, nreg as u32));
    let mut t = Tape::new(ins);
    let st = jit::compile(&mut [&mut t]).expect("compiles");
    assert!(t.has_jit() && st.tapes == 1 && st.instructions == t.len());
    let (mut rj, mut ri, mut rp) = (r0.clone(), r0.clone(), r0.clone());
    lanes::run::<1>(&t, &mut rj);
    lanes::eval::<1>(&t, &mut ri);
    lanes::eval_portable::<1>(&t, &mut rp);
    for (k, ((x, y), z)) in rj.iter().zip(&ri).zip(&rp).enumerate() {
        let (x, y, z) = (x[0], y[0], z[0]);
        for (other, name) in [(y, "interpreter"), (z, "portable")] {
            let same = x.to_bits() == other.to_bits() || (name == "portable" && x.is_nan() && other.is_nan());
            assert!(
                same,
                "register {k}: jit {x:e} ({:#x}) vs {name} {other:e} ({:#x}); last write {:?}",
                x.to_bits(),
                other.to_bits(),
                t.iter().rev().find(|i| i.d as usize == k)
            );
        }
        n.values += 1;
        n.nan += usize::from(x.is_nan());
    }
}

#[test]
fn jit_matches_the_interpreter_bitwise() {
    assert!(jit::enabled(), "the JIT is on by default where it is built");
    let mut rng = Rng(7);
    let mut n = Count::default();
    let mut tapes = 0;
    // short tapes: fresh destinations and aliasing
    for _ in 0..1500 {
        let len = 1 + rng.below(80) as usize;
        let alias = rng.below(2) == 0;
        let nin = 24;
        let nreg = if alias { 8 + rng.below(40) as u32 } else { nin + len as u32 };
        let ins = tape(&mut rng, len, nreg, nin, alias, &OPS);
        check(ins, nreg as usize, &mut rng, &mut n);
        tapes += 1;
    }
    // every operation alone with every pair of special operands (and a third for Select)
    let specials: Vec<f64> = {
        let mut r = Rng(11);
        let mut v = vec![f64::NAN, -0.0, 0.0, f64::INFINITY, f64::NEG_INFINITY, f64::from_bits(1), 1.0, 2.0, 3.0, -2.0, 0.5];
        v.extend((0..5).map(|_| r.value()));
        v
    };
    let ns = specials.len() as u32;
    for &op in &OPS {
        let mut ins = vec![];
        for a in 0..ns {
            for b in 0..ns {
                ins.push(Ins { op, d: 2 * ns + a * ns + b, a, b: ns + b, c: ns + (a + b) % ns });
            }
        }
        let nreg = (2 * ns + ns * ns) as usize;
        let mut t = Tape::new(ins);
        jit::compile(&mut [&mut t]).unwrap();
        let mut r0 = vec![[0.0f64; 1]; nreg];
        for k in 0..ns as usize {
            r0[k] = [specials[k]];
            r0[ns as usize + k] = [specials[(k * 7 + 3) % ns as usize]];
        }
        let (mut rj, mut ri) = (r0.clone(), r0);
        lanes::run::<1>(&t, &mut rj);
        lanes::eval::<1>(&t, &mut ri);
        for (k, (x, y)) in rj.iter().zip(&ri).enumerate() {
            let (x, y) = (x[0], y[0]);
            assert!(x.to_bits() == y.to_bits(), "{op:?} register {k}: {x:e} vs {y:e}");
        }
        tapes += 1;
    }
    // every operation with its destination and operands aliased
    tapes += aliased(|ins, nreg, rng, n| check(ins.to_vec(), nreg, rng, n), &mut rng, &mut n);
    // long tapes: several chunks, aliasing in a small register file and fresh destinations in a large one
    for (len, alias) in [(jit::CHUNK * 3 + 17, true), (20_000, true), (12_000, false), (50_000, false)] {
        let nin = 64;
        let nreg = if alias { 300 } else { nin + len as u32 };
        let ins = tape(&mut rng, len, nreg, nin, alias, &OPS);
        check(ins, nreg as usize, &mut rng, &mut n);
        // arithmetic only (no shim calls, so the forwarding is never reset by a call)
        let arith = [TOp::Add, TOp::Sub, TOp::Mul, TOp::Div, TOp::Neg, TOp::Copy];
        let ins = tape(&mut rng, len, nreg, nin, alias, &arith);
        check(ins, nreg as usize, &mut rng, &mut n);
        tapes += 2;
    }
    eprintln!("{tapes} tapes, {} register values compared bit for bit ({} of them NaN)", n.values, n.nan);
}

#[test]
fn several_tapes_in_one_module_and_shared_code() {
    let mut rng = Rng(99);
    let nreg = 64u32;
    let ins: Vec<Vec<Ins>> = (0..5).map(|k| tape(&mut rng, k * 30, nreg, 16, true, &OPS)).collect();
    let mut ts: Vec<Tape> = ins.into_iter().map(Tape::new).collect();
    let st = {
        let mut refs: Vec<&mut Tape> = ts.iter_mut().collect();
        jit::compile(&mut refs).unwrap()
    };
    // the empty tape gets no code
    assert_eq!(st.tapes, 4);
    assert!(!ts[0].has_jit() && ts[1..].iter().all(|t| t.has_jit()));
    let r0: Vec<[f64; 1]> = (0..nreg).map(|_| [rng.value()]).collect();
    // clones share the code; drop the originals first, then run the clones from several threads
    let clones: Vec<Tape> = ts.to_vec();
    drop(ts);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let (mut rj, mut ri) = (r0.clone(), r0.clone());
                for t in &clones {
                    lanes::run::<1>(t, &mut rj);
                    lanes::eval::<1>(t, &mut ri);
                }
                for (x, y) in rj.iter().zip(&ri) {
                    assert!(x[0].to_bits() == y[0].to_bits());
                }
            });
        }
    });
    // more lanes: the interpreter (no code for W > 1)
    let mut r4: Vec<[f64; 4]> = r0.iter().map(|v| [v[0]; 4]).collect();
    let mut p4 = r4.clone();
    lanes::run::<4>(&clones[2], &mut r4);
    lanes::eval::<4>(&clones[2], &mut p4);
    assert!(r4.iter().flatten().zip(p4.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())));
}

#[test]
#[should_panic(expected = "register file of")]
fn short_register_file_is_refused() {
    let mut t = Tape::new(vec![Ins { op: TOp::Add, d: 9, a: 0, b: 1, c: 1 }]);
    jit::compile(&mut [&mut t]).unwrap();
    let mut r = vec![[1.0f64; 1]; 9];
    lanes::run::<1>(&t, &mut r);
}

/// The wide code (8 and 16 lanes, `jit::compile_wide`) against the AVX2 interpreter (`lanes::eval::<W>`), every lane
/// with its own random value, bit for bit (NaN payloads and signs included).
fn check_wide<const W: usize>(ins: &[Ins], nreg: usize, rng: &mut Rng, n: &mut Count) {
    let r0: Vec<[f64; W]> = (0..nreg).map(|_| std::array::from_fn(|_| rng.value())).collect();
    let mut t = Tape::new(ins.to_vec());
    let st = jit::compile_wide(&mut [&mut t]).expect("compiles");
    assert!(t.has_wide(8) && t.has_wide(16) && st.tapes == 1 && st.instructions == t.len());
    let (mut rj, mut ri) = (r0.clone(), r0);
    lanes::run::<W>(&t, &mut rj);
    lanes::eval::<W>(&t, &mut ri);
    for (k, (x, y)) in rj.iter().zip(&ri).enumerate() {
        for q in 0..W {
            let (x, y) = (x[q], y[q]);
            assert!(
                x.to_bits() == y.to_bits(),
                "{W} lanes, register {k} lane {q}: code {x:e} ({:#x}) vs interpreter {y:e} ({:#x}); last write {:?}",
                x.to_bits(),
                y.to_bits(),
                t.iter().rev().find(|i| i.d as usize == k)
            );
            n.values += 1;
            n.nan += usize::from(x.is_nan());
        }
    }
}

#[test]
fn wide_code_matches_the_interpreter_bitwise() {
    if !lanes::has_avx2() {
        eprintln!("no AVX2: wide code not made");
        assert!(jit::compile_wide(&mut [&mut Tape::new(vec![])]).is_err());
        return;
    }
    let mut rng = Rng(23);
    let mut n = Count::default();
    let mut tapes = 0;
    for _ in 0..600 {
        let len = 1 + rng.below(80) as usize;
        let alias = rng.below(2) == 0;
        let nin = 24;
        let nreg = if alias { 8 + rng.below(40) as u32 } else { nin + len as u32 };
        let ins = tape(&mut rng, len, nreg, nin, alias, &OPS);
        check_wide::<8>(&ins, nreg as usize, &mut rng, &mut n);
        check_wide::<16>(&ins, nreg as usize, &mut rng, &mut n);
        tapes += 1;
    }
    // every operation alone on every pair of special operands, the lanes holding different pairs
    tapes += specials_wide::<8>() + specials_wide::<16>();
    // every operation with its destination and operands aliased: d == a == b (== c), d == a, d == b
    tapes += aliased(|ins, nreg, rng, n| {
        check_wide::<8>(ins, nreg, rng, n);
        check_wide::<16>(ins, nreg, rng, n);
    }, &mut rng, &mut n);
    // long tapes, arithmetic only and everything
    for (len, alias) in [(5_000, true), (8_000, false)] {
        let nin = 64;
        let nreg = if alias { 300 } else { nin + len as u32 };
        for ops in [&OPS[..], &[TOp::Add, TOp::Sub, TOp::Mul, TOp::Div, TOp::Neg, TOp::Copy][..]] {
            let ins = tape(&mut rng, len, nreg, nin, alias, ops);
            check_wide::<8>(&ins, nreg as usize, &mut rng, &mut n);
            check_wide::<16>(&ins, nreg as usize, &mut rng, &mut n);
            tapes += 1;
        }
    }
    eprintln!("{tapes} tapes at 8 and 16 lanes, {} register values compared bit for bit ({} of them NaN)", n.values, n.nan);
}

/// Every operation alone on every pair of special operands at `W` lanes, the lanes holding different pairs.
fn specials_wide<const W: usize>() -> usize {
    let specials = [f64::NAN, -f64::NAN, f64::from_bits(0x7ff8_0000_0000_1234), -0.0, 0.0, f64::INFINITY,
        f64::NEG_INFINITY, f64::from_bits(1), 1.0, 2.0, 3.0, -2.0, 0.5, f64::from_bits(0xfff0_0000_0000_0001)];
    let ns = specials.len();
    for &op in &OPS {
        let mut t = Tape::new(vec![Ins { op, d: 3, a: 0, b: 1, c: 2 }]);
        jit::compile_wide(&mut [&mut t]).unwrap();
        // two rounds per first operand, so every second operand meets it in some lane at 8 lanes too
        for a in 0..ns {
            for round in 0..2 {
                // lane q: (a, b = a special that moves with q, c = a different one)
                let mut r: Vec<[f64; W]> = vec![[0.0; W]; 4];
                for q in 0..W {
                    let j = q + round * W;
                    r[0][q] = specials[a];
                    r[1][q] = specials[j % ns];
                    r[2][q] = specials[(a + j + 5) % ns];
                    r[3][q] = specials[(j * 3) % ns];
                }
                let (mut rj, mut ri) = (r.clone(), r);
                lanes::run::<W>(&t, &mut rj);
                lanes::eval::<W>(&t, &mut ri);
                for (k, (x, y)) in rj.iter().zip(&ri).enumerate() {
                    for q in 0..W {
                        assert!(
                            x[q].to_bits() == y[q].to_bits(),
                            "{W} lanes, {op:?} register {k} lane {q}: {:e} vs {:e}",
                            x[q],
                            y[q]
                        );
                    }
                }
            }
        }
    }
    OPS.len()
}

/// Tapes of every operation with its destination aliasing its operands, each checked by `check`: d == a == b == c
/// (chained, so each result feeds the next), d == a, d == b, d == c, and a == b with a fresh d. Returns the tapes.
fn aliased(mut check: impl FnMut(&[Ins], usize, &mut Rng, &mut Count), rng: &mut Rng, n: &mut Count) -> usize {
    let mut k = 0;
    for &op in &OPS {
        let shapes: [Vec<Ins>; 5] = [
            (0..6).map(|_| Ins { op, d: 1, a: 1, b: 1, c: 1 }).collect(),
            (0..6).map(|j| Ins { op, d: 1, a: 1, b: 2 + j % 3, c: 3 }).collect(),
            (0..6).map(|j| Ins { op, d: 2, a: 1 + (j % 2) * 3, b: 2, c: 3 }).collect(),
            (0..6).map(|_| Ins { op, d: 3, a: 1, b: 2, c: 3 }).collect(),
            (0..6).map(|j| Ins { op, d: 5 + j, a: 4, b: 4, c: 4 }).collect(),
        ];
        for ins in &shapes {
            check(ins, 11, rng, n);
            k += 1;
        }
    }
    k
}

#[test]
fn wide_several_tapes_in_one_module_and_shared_code() {
    if !lanes::has_avx2() {
        return;
    }
    let mut rng = Rng(101);
    let nreg = 64u32;
    // tapes with calls (non-native operations) and without, one empty
    let ins: Vec<Vec<Ins>> = (0..6)
        .map(|k| {
            let ops: &[TOp] = if k % 2 == 0 { &OPS } else { &[TOp::Exp, TOp::Pow, TOp::Ln, TOp::Mul, TOp::Add] };
            tape(&mut rng, k * 40, nreg, 16, true, ops)
        })
        .collect();
    let mut ts: Vec<Tape> = ins.into_iter().map(Tape::new).collect();
    let st = {
        let mut refs: Vec<&mut Tape> = ts.iter_mut().collect();
        jit::compile_wide(&mut refs).unwrap()
    };
    // the empty tape gets no code; the five others do, at 8 and 16 lanes (counted once each)
    assert_eq!(st.tapes, 5);
    assert!(!ts[0].has_wide(8) && ts[1..].iter().all(|t| t.has_wide(8) && t.has_wide(16)));
    let r0: Vec<[f64; 16]> = (0..nreg).map(|_| std::array::from_fn(|_| rng.value())).collect();
    let r8: Vec<[f64; 8]> = r0.iter().map(|v| std::array::from_fn(|q| v[q + 8])).collect();
    // clones share the code; drop the originals first, then run the clones from several threads in both widths
    let clones: Vec<Tape> = ts.to_vec();
    drop(ts);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let (mut rj, mut ri) = (r0.clone(), r0.clone());
                let (mut qj, mut qi) = (r8.clone(), r8.clone());
                for _ in 0..3 {
                    for t in &clones {
                        lanes::run::<16>(t, &mut rj);
                        lanes::eval::<16>(t, &mut ri);
                        lanes::run::<8>(t, &mut qj);
                        lanes::eval::<8>(t, &mut qi);
                    }
                }
                assert!(rj.iter().flatten().zip(ri.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits()));
                assert!(qj.iter().flatten().zip(qi.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits()));
            });
        }
    });
}

#[test]
fn wide_code_falls_back_to_the_interpreter() {
    if !lanes::has_avx2() {
        return;
    }
    let mut rng = Rng(5);
    let ins = tape(&mut rng, 200, 64, 16, true, &OPS);
    let mut t = Tape::new(ins);
    jit::compile_wide(&mut [&mut t]).unwrap();
    // other lane counts and the one-lane file: no wide code (the interpreter)
    assert!(t.has_wide(8) && t.has_wide(16) && !t.has_wide(4) && !t.has_jit());
    let r0: Vec<[f64; 4]> = (0..64).map(|_| std::array::from_fn(|_| rng.value())).collect();
    let (mut a, mut b) = (r0.clone(), r0);
    lanes::run::<4>(&t, &mut a);
    lanes::eval::<4>(&t, &mut b);
    assert!(a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits()));
}

#[test]
#[should_panic(expected = "register file of")]
fn wide_short_register_file_is_refused() {
    if !lanes::has_avx2() {
        panic!("register file of (no AVX2: nothing to test)");
    }
    let mut t = Tape::new(vec![Ins { op: TOp::Mul, d: 9, a: 0, b: 1, c: 1 }]);
    jit::compile_wide(&mut [&mut t]).unwrap();
    let mut r = vec![[1.0f64; 8]; 9];
    lanes::run::<8>(&t, &mut r);
}

/// A tape with heavy reuse for the wide code's value cache: fresh single-assignment temporaries above the `nin`
/// inputs, each read many times, mostly soon (from the cache) and sometimes much later (after it was evicted, or
/// after a call); interleaved with writes to the inputs (aliasing: d == a, registers overwritten and read again).
/// `calls`: some operations the code calls the interpreter for. Returns the tape and its temporaries.
fn reuse_tape(rng: &mut Rng, len: usize, nin: u32, calls: bool) -> (Vec<Ins>, Vec<u32>) {
    let native = [TOp::Add, TOp::Sub, TOp::Mul, TOp::Div, TOp::Neg, TOp::Copy, TOp::Abs, TOp::Min, TOp::Max, TOp::Lt,
        TOp::Eq, TOp::Select];
    let called = [TOp::Exp, TOp::Pow, TOp::Sign, TOp::And];
    let mut ins = Vec::with_capacity(len);
    let mut temps: Vec<u32> = vec![];
    let mut next = nin;
    for _ in 0..len {
        let op = if calls && rng.below(25) == 0 {
            called[rng.below(called.len() as u64) as usize]
        } else {
            native[rng.below(native.len() as u64) as usize]
        };
        let mut pick = |temps: &[u32]| -> u32 {
            let n = temps.len() as u64;
            match rng.below(10) {
                _ if n == 0 => rng.below(nin as u64) as u32,
                0 => rng.below(nin as u64) as u32,
                1 => temps[rng.below(n) as usize],                         // anywhere back
                _ => temps[(n - 1 - rng.below(n.min(6))) as usize],       // one of the last six
            }
        };
        let (a, b, c) = (pick(&temps), pick(&temps), pick(&temps));
        let d = if rng.below(5) == 0 {
            // an input: overwritten, maybe its own operand
            if rng.below(3) == 0 { a.min(nin - 1) } else { rng.below(nin as u64) as u32 }
        } else {
            next += 1;
            temps.push(next - 1);
            next - 1
        };
        ins.push(Ins { op, d, a, b, c });
    }
    (ins, temps)
}

/// The wide code on tapes with heavy reuse (`reuse_tape`) against the AVX2 interpreter at `W` lanes: without
/// private temporaries every register bit for bit; with them every other register bit for bit, and each private one
/// either the interpreter's bits or its bits before the run (the code may leave it unstored). Returns how many
/// private registers the code left unstored.
fn check_reuse<const W: usize>(ins: &[Ins], private: &[u32], nreg: usize, rng: &mut Rng, n: &mut Count) -> usize {
    let r0: Vec<[f64; W]> = (0..nreg).map(|_| std::array::from_fn(|_| rng.value())).collect();
    let mut t = Tape::with_private(ins.to_vec(), private.iter().copied());
    jit::compile_wide(&mut [&mut t]).expect("compiles");
    assert!(t.has_wide(W));
    let (mut rj, mut ri) = (r0.clone(), r0.clone());
    lanes::run::<W>(&t, &mut rj);
    lanes::eval::<W>(&t, &mut ri);
    let mut left = 0;
    for (k, (x, y)) in rj.iter().zip(&ri).enumerate() {
        let same = x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits());
        if t.private().binary_search(&(k as u32)).is_ok() {
            // per group of four lanes (one vector register): stored or not
            for g in 0..W / 4 {
                let q = 4 * g..4 * g + 4;
                let same = x[q.clone()].iter().zip(&y[q.clone()]).all(|(x, y)| x.to_bits() == y.to_bits());
                let old = x[q.clone()].iter().zip(&r0[k][q]).all(|(x, y)| x.to_bits() == y.to_bits());
                assert!(same || old, "{W} lanes, private register {k}: neither the interpreter's bits nor the old ones");
            }
            left += usize::from(!same);
        } else {
            assert!(
                same,
                "{W} lanes, register {k}: code {x:?} vs interpreter {y:?}; last write {:?} ({} instructions, {} private)",
                t.iter().rev().find(|i| i.d as usize == k),
                t.len(),
                t.private().len()
            );
        }
        n.values += W;
    }
    left
}

#[test]
fn wide_code_with_heavy_reuse_and_private_temporaries_matches_the_interpreter() {
    if !lanes::has_avx2() {
        return;
    }
    let mut rng = Rng(77);
    let mut n = Count::default();
    let (mut left, mut private) = (0, 0);
    for round in 0..240 {
        let len = [5, 40, 200, 1500][round % 4] + rng.below(30) as usize;
        let nin = 4 + rng.below(30) as u32;
        let (ins, temps) = reuse_tape(&mut rng, len, nin, round % 3 != 0);
        let nreg = lanes_regs(&ins);
        // no private registers: the cache alone, every register compared
        check_reuse::<8>(&ins, &[], nreg, &mut rng, &mut n);
        check_reuse::<16>(&ins, &[], nreg, &mut rng, &mut n);
        // the temporaries private, and some inputs claimed private (read before written, or written twice: refused)
        let mut cand = temps.clone();
        cand.extend((0..nin).filter(|_| rng.below(2) == 0));
        let t = Tape::with_private(ins.clone(), cand.iter().copied());
        // kept: written once, read only after that write
        for &r in t.private() {
            let w: Vec<usize> = (0..ins.len()).filter(|&k| ins[k].d == r).collect();
            let first_read = ins.iter().position(|i| [i.a, i.b, i.c].contains(&r));
            assert!(w.len() == 1 && first_read.is_none_or(|f| f > w[0]), "register {r} kept as private");
        }
        assert!(temps.iter().all(|r| t.private().contains(r)), "a temporary refused");
        private += t.private().len() * 2;
        left += check_reuse::<8>(&ins, &cand, nreg, &mut rng, &mut n);
        left += check_reuse::<16>(&ins, &cand, nreg, &mut rng, &mut n);
    }
    // the code does leave private temporaries unstored (else this test checks nothing of that path)
    assert!(left > private / 4, "{left} of {private} private registers left unstored");
    eprintln!("{} register values compared; {left} of {private} private registers left unstored", n.values);
}

fn lanes_regs(ins: &[Ins]) -> usize {
    pkt_kernels::tape::regs_used(ins)
}

#[test]
fn private_temporaries_are_checked() {
    let ins = vec![
        Ins { op: TOp::Add, d: 3, a: 0, b: 1, c: 1 }, // 3 written, then read
        Ins { op: TOp::Mul, d: 4, a: 3, b: 4, c: 4 }, // 4 read before (by) its write
        Ins { op: TOp::Add, d: 5, a: 3, b: 3, c: 3 },
        Ins { op: TOp::Add, d: 5, a: 5, b: 0, c: 0 }, // 5 written twice
        Ins { op: TOp::Neg, d: 6, a: 2, b: 2, c: 2 }, // 6 written once, never read: private
    ];
    let t = Tape::with_private(ins.clone(), [6, 5, 4, 3, 3, 9, 0]);
    assert_eq!(t.private(), &[3, 6]);
    assert!(Tape::new(ins).private().is_empty());
}
