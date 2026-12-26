//! The structure detection of `BlockFactor::factor` (forced, so it always runs) refuses a Jacobian with a non-finite
//! entry wherever it is: in a chunk of four with zeros (±0) around it, after chunks of zeros, in the columns past
//! the last full chunk; NaN, +inf and -inf. Rows of zeros and of -0.0 are finite. Invented block-angular
//! Jacobians (two blocks of local columns and two global ones) of 5 to 13 columns, so every tail length 0..3 occurs.
use pkt_trf::block::{BlockFactor, Outcome};

/// Row i of block b = i % 2 has its two local columns and the last two (global); every other entry exact zero
/// (some -0.0).
fn jacobian(m: usize, n: usize) -> Vec<f64> {
    let mut j = vec![0.0f64; m * n];
    let half = (n - 2) / 2;
    for i in 0..m {
        let b = i % 2;
        for c in 0..2.min(half) {
            j[i * n + b * half + c] = 0.3 + 0.1 * (i + c) as f64;
        }
        j[i * n + n - 2] = 0.7 - 0.05 * i as f64;
        j[i * n + n - 1] = 0.2 + 0.03 * i as f64;
        if i % 3 == 0 {
            j[i * n + (n - 3)] = -0.0;
        }
    }
    j
}

#[test]
fn a_non_finite_entry_is_refused_wherever_it_is() {
    let mut checked = 0;
    for n in [5usize, 6, 7, 8, 9, 12, 13] {
        let m = 3 * n;
        let d = vec![1.0f64; n];
        let f = vec![0.1f64; m];
        let base = jacobian(m, n);
        let mut bf = BlockFactor::new(m, n, false);
        let ok = bf.factor(&base, &d, None, &f, true);
        assert_ne!(ok, Outcome::NonFiniteInput, "n = {n}: the finite Jacobian refused");
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in 0..m * n {
                let mut j = base.clone();
                j[at] = bad;
                let mut bf = BlockFactor::new(m, n, false);
                assert_eq!(bf.factor(&j, &d, None, &f, true), Outcome::NonFiniteInput, "n = {n}, entry {at} = {bad}");
                checked += 1;
            }
        }
        // all zeros and all -0.0: finite, never NonFiniteInput
        for z in [0.0f64, -0.0] {
            let mut bf = BlockFactor::new(m, n, false);
            assert_ne!(bf.factor(&vec![z; m * n], &d, None, &f, true), Outcome::NonFiniteInput, "n = {n}, all {z}");
        }
    }
    eprintln!("{checked} placements refused");
}
