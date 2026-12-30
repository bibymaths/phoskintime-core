//! Every SIMD tape kernel reproduces the portable kernel bit for bit (random tapes over every operation, with
//! NaN, signed zeros, infinities and ordinary values). Every non-NaN value must have the same bits; a NaN must be a
//! NaN in both, its payload and sign are not compared (x86 vector and scalar code propagate different NaN payloads,
//! and no result depends on them: a NaN marks a lane as failed).
use pkt_kernels::lanes;
use pkt_kernels::tape::{Ins, TOp};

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
        match self.below(12) {
            0 => f64::NAN,
            1 => 0.0,
            2 => -0.0,
            3 => f64::INFINITY,
            4 => f64::NEG_INFINITY,
            5 => 1.0,
            6 => -1.0,
            7 => (self.below(5) as f64) - 2.0,
            _ => (self.next() as f64 / u64::MAX as f64 - 0.5) * 10f64.powi(self.below(9) as i32 - 4),
        }
    }
}

const OPS: [TOp; 38] = [
    TOp::Copy, TOp::Add, TOp::Sub, TOp::Mul, TOp::Div, TOp::Neg, TOp::Pow, TOp::Exp, TOp::Ln, TOp::Log10,
    TOp::Sqrt, TOp::Abs, TOp::Sign, TOp::Floor, TOp::Ceil, TOp::Sin, TOp::Cos, TOp::Tan, TOp::Sinh, TOp::Cosh,
    TOp::Tanh, TOp::Asin, TOp::Acos, TOp::Atan, TOp::Factorial, TOp::Min, TOp::Max, TOp::Lt, TOp::Leq, TOp::Gt, TOp::Geq, TOp::Eq, TOp::Neq, TOp::And, TOp::Or,
    TOp::Xor, TOp::Not, TOp::Select,
];

fn check<const W: usize>(seed: u64) {
    let mut rng = Rng(seed);
    let nin = 24u32;
    for _ in 0..200 {
        let len = 1 + rng.below(60) as u32;
        let ins: Vec<Ins> = (0..len)
            .map(|k| {
                let avail = nin + k;
                let op = OPS[rng.below(OPS.len() as u64) as usize];
                Ins {
                    op,
                    d: nin + k,
                    a: rng.below(avail as u64) as u32,
                    b: rng.below(avail as u64) as u32,
                    c: rng.below(avail as u64) as u32,
                }
            })
            .collect();
        let mut r: Vec<[f64; W]> = (0..nin + len).map(|_| std::array::from_fn(|_| rng.value())).collect();
        let mut p = r.clone();
        assert!(lanes::check_tape(&ins, r.len() as u32));
        lanes::eval::<W>(&ins, &mut r);
        lanes::eval_portable::<W>(&ins, &mut p);
        for (k, (x, y)) in r.iter().zip(&p).enumerate() {
            for q in 0..W {
                let same = x[q].to_bits() == y[q].to_bits() || (x[q].is_nan() && y[q].is_nan());
                assert!(
                    same,
                    "{} kernel, register {k} lane {q}: {} vs portable {} (tape {:?})",
                    lanes::isa_name(W),
                    x[q],
                    y[q],
                    ins.iter().find(|i| i.d as usize == k)
                );
            }
        }
    }
}

#[test]
fn simd_kernels_match_portable_bitwise() {
    for seed in 0..50 {
        check::<32>(seed + 5000);
        check::<16>(seed + 4000);
        check::<8>(seed + 3000);
        check::<4>(seed);
        check::<2>(seed + 1000);
        check::<1>(seed + 2000);
    }
    eprintln!("kernels checked: W=4 {}, W=2 {}", lanes::isa_name(4), lanes::isa_name(2));
}

/// A tape that names a register beyond the register file panics in every safe entry point (no read or write out of
/// bounds), with and without native code.
mod out_of_range {
    use pkt_kernels::lanes;
    use pkt_kernels::tape::{Ins, TOp, Tape};

    fn tape() -> Vec<Ins> {
        vec![Ins { op: TOp::Add, d: 9, a: 0, b: 1, c: 0 }]
    }

    #[test]
    #[should_panic(expected = "uses 10 registers")]
    fn eval_one_lane() {
        lanes::eval::<1>(&tape(), &mut [[1.0]; 4]);
    }

    #[test]
    #[should_panic(expected = "uses 10 registers")]
    fn eval_eight_lanes() {
        lanes::eval::<8>(&tape(), &mut [[1.0; 8]; 4]);
    }

    #[test]
    #[should_panic(expected = "uses 10 registers")]
    fn eval_portable() {
        lanes::eval_portable::<2>(&tape(), &mut [[1.0; 2]; 4]);
    }

    #[test]
    #[should_panic(expected = "uses 10 registers")]
    fn run_without_code() {
        lanes::run::<1>(&Tape::new(tape()), &mut [[1.0]; 4]);
    }

    #[test]
    fn exactly_enough_registers() {
        let mut r = [[1.0]; 10];
        lanes::run::<1>(&Tape::new(tape()), &mut r);
        assert_eq!(r[9][0], 2.0);
        assert_eq!(pkt_kernels::tape::regs_used(&tape()), 10);
        assert_eq!(pkt_kernels::tape::regs_used(&[]), 0);
    }
}
