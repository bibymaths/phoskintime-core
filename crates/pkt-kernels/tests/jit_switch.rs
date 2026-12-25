//! The JIT's switches once tapes have native code (one lane and wide): `jit::set_enabled(false)` and
//! `lanes::force_portable(true)` make `lanes::run` use the interpreter, and switching back uses the code again. In
//! its own test binary: the switches are process-wide, and the other JIT tests assert the code runs.
#![cfg(all(feature = "jit", target_arch = "x86_64"))]
use pkt_kernels::tape::{Ins, TOp, Tape};
use pkt_kernels::{jit, lanes};

fn same<const W: usize>(a: &[[f64; W]], b: &[[f64; W]]) -> bool {
    a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn switches_after_compiling() {
    // a tape over native and non-native operations, NaNs with different payloads in both operands
    let ops = [TOp::Add, TOp::Mul, TOp::Sub, TOp::Div, TOp::Max, TOp::Min, TOp::Exp, TOp::Select, TOp::Lt];
    let ins: Vec<Ins> =
        (0..200u32).map(|k| Ins { op: ops[k as usize % ops.len()], d: 8 + k % 24, a: k % 29, b: (k * 7) % 31, c: (k * 3) % 30 }).collect();
    let nreg = 32;
    let mut t = Tape::new(ins);
    jit::compile(&mut [&mut t]).unwrap();
    let wide = lanes::has_avx2();
    if wide {
        jit::compile_wide(&mut [&mut t]).unwrap();
        assert!(t.has_wide(8) && t.has_wide(16));
    }
    assert!(t.has_jit());
    let v = |k: usize| match k % 7 {
        0 => f64::from_bits(0x7ff8_0000_0000_0001 + k as u64),
        1 => -f64::from_bits(0x7ff8_0000_0000_1000 + k as u64),
        2 => 0.0,
        3 => -0.0,
        _ => (k as f64 - 40.0) / 7.0,
    };
    let r1: Vec<[f64; 1]> = (0..nreg).map(|k| [v(k)]).collect();
    let r8: Vec<[f64; 8]> = (0..nreg).map(|k| std::array::from_fn(|q| v(k * 8 + q))).collect();
    let run_all = |r1: &mut Vec<[f64; 1]>, r8: &mut Vec<[f64; 8]>| {
        lanes::run::<1>(&t, r1);
        lanes::run::<8>(&t, r8);
    };
    // the references: the interpreters with the switches as they are now (AVX2 where the CPU has it)
    let (mut i1, mut i8) = (r1.clone(), r8.clone());
    lanes::eval::<1>(&t, &mut i1);
    lanes::eval::<8>(&t, &mut i8);
    let (mut p1, mut p8) = (r1.clone(), r8.clone());
    lanes::eval_portable::<1>(t.ins(), &mut p1);
    lanes::eval_portable::<8>(t.ins(), &mut p8);
    for (on, forced) in [(true, false), (false, false), (true, true), (false, true), (true, false)] {
        jit::set_enabled(on);
        lanes::force_portable(forced);
        // which kernel `run` takes (the bits cannot tell: the code and the interpreter agree by design)
        assert_eq!(lanes::runs_code::<1>(&t), on, "one lane, jit {on}, portable forced {forced}");
        assert_eq!(lanes::runs_code::<8>(&t), on && wide && !forced, "8 lanes, jit {on}, portable forced {forced}");
        assert_eq!(lanes::runs_code::<16>(&t), on && wide && !forced, "16 lanes, jit {on}, portable forced {forced}");
        assert!(!lanes::runs_code::<4>(&t), "no code at 4 lanes");
        assert_eq!(lanes::has_avx2(), wide && !forced, "the AVX2 kernels while portable is forced: {forced}");
        let (mut a1, mut a8) = (r1.clone(), r8.clone());
        run_all(&mut a1, &mut a8);
        // the one-lane code and interpreter are one kernel; the portable kernels replace the AVX2 ones when forced
        assert!(same(&a1, &i1), "one lane, jit {on}, portable forced {forced}");
        if forced {
            assert!(same(&a8, &p8), "8 lanes, jit {on}, portable forced: the portable kernel's bits");
        } else {
            assert!(same(&a8, &i8), "8 lanes, jit {on}: the AVX2 interpreter's bits");
        }
    }
    lanes::force_portable(false);
    jit::set_enabled(true);
    assert!(lanes::runs_code::<1>(&t) && lanes::runs_code::<8>(&t) == wide, "the code again after switching back");
    let _ = p1;
}
