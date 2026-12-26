//! `broadcast_regs`: copies the registers listed (each one-lane value into every lane, the others untouched) and
//! refuses a register past either file with that register in the message, the largest one too (`regs_bound` in u64:
//! register u32::MAX needs 2^32 registers on every target, where a usize bound would wrap to 0 on 32-bit ones).
use pkt_kernels::lanes;

#[test]
fn copies_the_listed_registers_into_every_lane() {
    let src: Vec<[f64; 1]> = (0..10).map(|i| [i as f64 + 0.5]).collect();
    let mut dst = vec![[-1.0f64; 8]; 10];
    lanes::broadcast_regs::<8>(&mut dst, &src, &[3, 0, 9]);
    for (i, d) in dst.iter().enumerate() {
        let want = if [0, 3, 9].contains(&i) { i as f64 + 0.5 } else { -1.0 };
        assert!(d.iter().all(|&x| x.to_bits() == want.to_bits()), "register {i}: {d:?}");
    }
    assert_eq!(lanes::regs_bound(&[3, 0, 9]), 10);
    assert_eq!(lanes::regs_bound(&[]), 0);
    assert_eq!(lanes::regs_bound(&[7, u32::MAX, 1]), 1u64 << 32);
}

#[test]
#[should_panic(expected = "register 4294967295 out of range (register files of 10)")]
fn the_largest_register_is_refused() {
    let src = vec![[0.0f64; 1]; 10];
    let mut dst = vec![[0.0f64; 8]; 10];
    lanes::broadcast_regs::<8>(&mut dst, &src, &[2, u32::MAX]);
}

#[test]
#[should_panic(expected = "register 10 out of range (register files of 10)")]
fn the_shorter_file_bounds_the_copy() {
    let src = vec![[0.0f64; 1]; 10];
    let mut dst = vec![[0.0f64; 8]; 12];
    lanes::broadcast_regs::<8>(&mut dst, &src, &[10]);
}
