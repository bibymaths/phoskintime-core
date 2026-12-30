//! wasm32 only: the simd128 tape kernels reproduce the portable kernel bit for bit at 2, 4 and 8 lanes, every bit
//! compared (NaN payload and sign included). Run under Node with wasm-bindgen-test-runner:
//!
//! ```text
//! CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner RUSTFLAGS="-C target-feature=+simd128" \
//!     cargo test -p pkt-kernels --release --target wasm32-unknown-unknown --test wasm_kernels
//! ```
//!
//! Two kinds of invented tapes: one instruction per opcode over every triple of a set of special values (NaN of
//! either sign and with a payload, infinities, signed zeros, the smallest and largest subnormals of either sign, the
//! smallest normal, the largest finite, ordinary values, and the arguments where `exp` overflows and underflows),
//! each lane a different triple, with the destination a fresh register and the first operand's register; and random
//! tapes of up to 60 instructions over every opcode (as `tests/kernels.rs`, with subnormals among the values).
//! The 4- and 8-lane simd128 kernels are built with the feature `simd128-wide` only (add `--features simd128-wide`);
//! without it, and without `simd128` (the scalar build), those widths run portable against portable and the kernel
//! names are checked to be portable.
#![cfg(target_arch = "wasm32")]

use pkt_kernels::lanes;
use pkt_kernels::tape::{Ins, TOp, Tape};
use wasm_bindgen_test::wasm_bindgen_test;

const OPS: [TOp; 38] = [
    TOp::Copy, TOp::Add, TOp::Sub, TOp::Mul, TOp::Div, TOp::Neg, TOp::Pow, TOp::Exp, TOp::Ln, TOp::Log10,
    TOp::Sqrt, TOp::Abs, TOp::Sign, TOp::Floor, TOp::Ceil, TOp::Sin, TOp::Cos, TOp::Tan, TOp::Sinh, TOp::Cosh,
    TOp::Tanh, TOp::Asin, TOp::Acos, TOp::Atan, TOp::Factorial, TOp::Min, TOp::Max, TOp::Lt, TOp::Leq, TOp::Gt, TOp::Geq, TOp::Eq, TOp::Neq, TOp::And, TOp::Or,
    TOp::Xor, TOp::Not, TOp::Select,
];

fn specials() -> Vec<f64> {
    let b = f64::from_bits;
    vec![
        f64::NAN,
        -f64::NAN,
        b(0x7ff8_0000_0000_0123), // quiet NaN with a payload
        b(0xfff8_dead_beef_0001), // negative quiet NaN with a payload
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        b(1),                     // smallest subnormal
        -b(1),
        b(0x000f_ffff_ffff_ffff), // largest subnormal
        -b(0x000f_ffff_ffff_ffff),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        1.0,
        -1.0,
        2.0,
        3.0,
        0.5,
        -2.5,
        0.7,
        710.0,  // exp overflows
        -746.0, // exp underflows to 0
        1e-300,
    ]
}

/// Every bit of every register of `x` equals `y`'s.
fn same_bits<const W: usize>(x: &[[f64; W]], y: &[[f64; W]], what: &dyn Fn(usize) -> String) {
    for (k, (a, b)) in x.iter().zip(y).enumerate() {
        for q in 0..W {
            assert!(
                a[q].to_bits() == b[q].to_bits(),
                "{} kernel at {W} lanes, register {k} lane {q}: {:#018x} ({}) vs portable {:#018x} ({}); {}",
                lanes::isa_name(W),
                a[q].to_bits(),
                a[q],
                b[q].to_bits(),
                b[q],
                what(k)
            );
        }
    }
}

/// Run `ins` on `r` with the dispatched kernel (both entry points: `eval` and `run` of a `Tape`) and the portable
/// one; all three equal bit for bit.
fn compare<const W: usize>(ins: &[Ins], r: &[[f64; W]], what: &dyn Fn(usize) -> String) {
    let (mut e, mut t, mut p) = (r.to_vec(), r.to_vec(), r.to_vec());
    lanes::eval::<W>(ins, &mut e);
    lanes::run::<W>(&Tape::new(ins.to_vec()), &mut t);
    lanes::eval_portable::<W>(ins, &mut p);
    same_bits(&e, &p, what);
    same_bits(&t, &p, what);
}

/// One instruction per opcode over every triple of [`specials`].
fn every_opcode<const W: usize>() -> usize {
    let s = specials();
    let n = s.len();
    let triples: Vec<[f64; 3]> =
        (0..n * n * n).map(|i| [s[i / (n * n)], s[(i / n) % n], s[i % n]]).collect();
    let mut checked = 0;
    for &op in &OPS {
        for chunk in triples.chunks(W) {
            // registers 0, 1, 2: a, b, c (a lane past the chunk repeats its first triple)
            let lane = |q: usize, j: usize| chunk[if q < chunk.len() { q } else { 0 }][j];
            let r: Vec<[f64; W]> =
                (0..4).map(|j| std::array::from_fn(|q| if j < 3 { lane(q, j) } else { 0.0 })).collect();
            let what = |k: usize| format!("op {op:?}, register {k}, triples {chunk:?}");
            compare::<W>(&[Ins { op, d: 3, a: 0, b: 1, c: 2 }], &r, &what);
            // the destination is the first operand's register
            compare::<W>(&[Ins { op, d: 0, a: 0, b: 1, c: 2 }], &r, &what);
            checked += chunk.len();
        }
    }
    checked
}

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
    fn value(&mut self, s: &[f64]) -> f64 {
        match self.below(4) {
            0 => s[self.below(s.len() as u64) as usize],
            1 => (self.below(5) as f64) - 2.0,
            _ => (self.next() as f64 / u64::MAX as f64 - 0.5) * 10f64.powi(self.below(9) as i32 - 4),
        }
    }
}

/// Random tapes over every opcode, every register compared.
fn random_tapes<const W: usize>(seed: u64) {
    let s = specials();
    let mut rng = Rng(seed);
    let nin = 24u32;
    for _ in 0..200 {
        let len = 1 + rng.below(60) as u32;
        let ins: Vec<Ins> = (0..len)
            .map(|k| {
                let avail = (nin + k) as u64;
                Ins {
                    op: OPS[rng.below(OPS.len() as u64) as usize],
                    d: nin + k,
                    a: rng.below(avail) as u32,
                    b: rng.below(avail) as u32,
                    c: rng.below(avail) as u32,
                }
            })
            .collect();
        let r: Vec<[f64; W]> = (0..nin + len).map(|_| std::array::from_fn(|_| rng.value(&s))).collect();
        compare::<W>(&ins, &r, &|k| format!("random tape (seed {seed}), instruction {:?}", ins.iter().find(|i| i.d as usize == k)));
    }
}

#[wasm_bindgen_test]
fn kernel_names() {
    #[cfg(target_feature = "simd128")]
    assert_eq!(lanes::isa_name(2), "simd128 (f64x2)");
    #[cfg(all(target_feature = "simd128", feature = "simd128-wide"))]
    {
        assert_eq!(lanes::isa_name(4), "simd128 (2 x f64x2)");
        assert_eq!(lanes::isa_name(8), "simd128 (4 x f64x2)");
    }
    #[cfg(all(target_feature = "simd128", not(feature = "simd128-wide")))]
    for w in [4, 8] {
        assert_eq!(lanes::isa_name(w), "portable");
    }
    #[cfg(not(target_feature = "simd128"))]
    for w in [2, 4, 8] {
        assert_eq!(lanes::isa_name(w), "portable");
    }
    assert_eq!(lanes::isa_name(16), "portable");
}

#[wasm_bindgen_test]
fn every_opcode_on_special_values() {
    let n = specials().len();
    for checked in [every_opcode::<2>(), every_opcode::<4>(), every_opcode::<8>()] {
        assert_eq!(checked, OPS.len() * n * n * n);
    }
}

#[wasm_bindgen_test]
fn random_tapes_at_2_4_8_lanes() {
    for seed in 0..50 {
        random_tapes::<2>(seed + 1000);
        random_tapes::<4>(seed);
        random_tapes::<8>(seed + 3000);
    }
}
