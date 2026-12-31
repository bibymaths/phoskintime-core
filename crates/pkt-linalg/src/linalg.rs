//! Small dense solves over lanes (the block systems of a stage).

/// Gaussian elimination with partial pivoting chosen per lane (branch-free row swaps), in place.
/// `m` is row-major `n x n`; `rhs` has `n` entries; on return `rhs` holds the solution. Returns per lane whether a
/// pivot was zero or not finite (then that lane's solution is not finite either).
#[inline(always)]
pub fn solve_lanes<const W: usize>(n: usize, m: &mut [[f64; W]], rhs: &mut [[f64; W]]) -> [bool; W] {
    let mut ok = [true; W];
    if n == 1 {
        for l in 0..W {
            let p = m[0][l];
            ok[l] = p != 0.0 && p.is_finite();
            rhs[0][l] /= p;
        }
        return ok;
    }
    for k in 0..n {
        // pivot row per lane
        let mut best = [0.0f64; W];
        let mut piv = [k as f64; W];
        for l in 0..W {
            best[l] = m[k * n + k][l].abs();
        }
        for i in (k + 1)..n {
            let v = m[i * n + k];
            for l in 0..W {
                let a = v[l].abs();
                if a > best[l] {
                    best[l] = a;
                    piv[l] = i as f64;
                }
            }
        }
        // swap rows k and piv (lane-wise)
        for i in (k + 1)..n {
            let fi = i as f64;
            let mut any = false;
            for l in 0..W {
                any |= piv[l] == fi;
            }
            if !any {
                continue;
            }
            for j in k..n {
                let (rk, ri) = (m[k * n + j], m[i * n + j]);
                let (mut nk, mut ni) = (rk, ri);
                for l in 0..W {
                    if piv[l] == fi {
                        nk[l] = ri[l];
                        ni[l] = rk[l];
                    }
                }
                m[k * n + j] = nk;
                m[i * n + j] = ni;
            }
            let (bk, bi) = (rhs[k], rhs[i]);
            let (mut nk, mut ni) = (bk, bi);
            for l in 0..W {
                if piv[l] == fi {
                    nk[l] = bi[l];
                    ni[l] = bk[l];
                }
            }
            rhs[k] = nk;
            rhs[i] = ni;
        }
        let p = m[k * n + k];
        for l in 0..W {
            if !(p[l] != 0.0 && p[l].is_finite()) {
                ok[l] = false;
            }
        }
        let mut inv = [0.0f64; W];
        for l in 0..W {
            inv[l] = 1.0 / p[l];
        }
        for i in (k + 1)..n {
            let mut f = m[i * n + k];
            for l in 0..W {
                f[l] *= inv[l];
            }
            for j in (k + 1)..n {
                let mk = m[k * n + j];
                let mut mi = m[i * n + j];
                for l in 0..W {
                    mi[l] -= f[l] * mk[l];
                }
                m[i * n + j] = mi;
            }
            let bk = rhs[k];
            let mut bi = rhs[i];
            for l in 0..W {
                bi[l] -= f[l] * bk[l];
            }
            rhs[i] = bi;
        }
    }
    // back substitution
    for k in (0..n).rev() {
        let mut s = rhs[k];
        for j in (k + 1)..n {
            let mk = m[k * n + j];
            let xj = rhs[j];
            for l in 0..W {
                s[l] -= mk[l] * xj[l];
            }
        }
        let p = m[k * n + k];
        for l in 0..W {
            s[l] /= p[l];
        }
        rhs[k] = s;
    }
    ok
}

/// LU factorisation in place with partial pivoting per lane (branch-free row swaps). `m` row-major `n x n` becomes
/// the factors (unit-lower multipliers below the diagonal, U on and above); `piv[k]` holds per lane the row swapped
/// with row `k` (as f64). Returns per lane whether every pivot was non-zero and finite.
#[inline(always)]
pub fn lu_factor_lanes<const W: usize>(n: usize, m: &mut [[f64; W]], piv: &mut [[f64; W]]) -> [bool; W] {
    let mut ok = [true; W];
    for k in 0..n {
        let mut best = [0.0f64; W];
        let mut pk = [k as f64; W];
        for l in 0..W {
            best[l] = m[k * n + k][l].abs();
        }
        for i in (k + 1)..n {
            let v = m[i * n + k];
            for l in 0..W {
                let a = v[l].abs();
                if a > best[l] {
                    best[l] = a;
                    pk[l] = i as f64;
                }
            }
        }
        piv[k] = pk;
        for i in (k + 1)..n {
            let fi = i as f64;
            if !pk.iter().any(|&p| p == fi) {
                continue;
            }
            for j in 0..n {
                let (rk, ri) = (m[k * n + j], m[i * n + j]);
                let (mut nk, mut ni) = (rk, ri);
                for l in 0..W {
                    if pk[l] == fi {
                        nk[l] = ri[l];
                        ni[l] = rk[l];
                    }
                }
                m[k * n + j] = nk;
                m[i * n + j] = ni;
            }
        }
        let p = m[k * n + k];
        let mut inv = [0.0f64; W];
        for l in 0..W {
            if !(p[l] != 0.0 && p[l].is_finite()) {
                ok[l] = false;
            }
            inv[l] = 1.0 / p[l];
        }
        for i in (k + 1)..n {
            let mut f = m[i * n + k];
            for l in 0..W {
                f[l] *= inv[l];
            }
            m[i * n + k] = f;
            for j in (k + 1)..n {
                let mk = m[k * n + j];
                let mut mi = m[i * n + j];
                for l in 0..W {
                    mi[l] -= f[l] * mk[l];
                }
                m[i * n + j] = mi;
            }
        }
    }
    ok
}

/// [`lu_factor_lanes`] in single precision (SOLVER_GAPS G-18, mixed precision): the same operations in the same
/// order on `f32` (IEEE, no fused operations: the same bits on every target).
pub fn lu_factor_lanes_f32<const W: usize>(n: usize, m: &mut [[f32; W]], piv: &mut [[f32; W]]) -> [bool; W] {
    let mut ok = [true; W];
    for k in 0..n {
        let mut best = [0.0f32; W];
        let mut pk = [k as f32; W];
        for l in 0..W {
            best[l] = m[k * n + k][l].abs();
        }
        for i in (k + 1)..n {
            let v = m[i * n + k];
            for l in 0..W {
                let a = v[l].abs();
                if a > best[l] {
                    best[l] = a;
                    pk[l] = i as f32;
                }
            }
        }
        piv[k] = pk;
        for i in (k + 1)..n {
            let fi = i as f32;
            if !pk.iter().any(|&p| p == fi) {
                continue;
            }
            for j in 0..n {
                let (rk, ri) = (m[k * n + j], m[i * n + j]);
                let (mut nk, mut ni) = (rk, ri);
                for l in 0..W {
                    if pk[l] == fi {
                        nk[l] = ri[l];
                        ni[l] = rk[l];
                    }
                }
                m[k * n + j] = nk;
                m[i * n + j] = ni;
            }
        }
        let p = m[k * n + k];
        let mut inv = [0.0f32; W];
        for l in 0..W {
            if !(p[l] != 0.0 && p[l].is_finite()) {
                ok[l] = false;
            }
            inv[l] = 1.0 / p[l];
        }
        for i in (k + 1)..n {
            let mut f = m[i * n + k];
            for l in 0..W {
                f[l] *= inv[l];
            }
            m[i * n + k] = f;
            for j in (k + 1)..n {
                let mk = m[k * n + j];
                let mut mi = m[i * n + j];
                for l in 0..W {
                    mi[l] -= f[l] * mk[l];
                }
                m[i * n + j] = mi;
            }
        }
    }
    ok
}

/// Solve with the factors of [`lu_factor_lanes_f32`] in single precision.
pub fn lu_solve_lanes_f32<const W: usize>(n: usize, m: &[[f32; W]], piv: &[[f32; W]], b: &mut [[f32; W]]) {
    for k in 0..n {
        let pk = piv[k];
        for i in (k + 1)..n {
            let fi = i as f32;
            if !pk.iter().any(|&p| p == fi) {
                continue;
            }
            let (bk, bi) = (b[k], b[i]);
            let (mut nk, mut ni) = (bk, bi);
            for l in 0..W {
                if pk[l] == fi {
                    nk[l] = bi[l];
                    ni[l] = bk[l];
                }
            }
            b[k] = nk;
            b[i] = ni;
        }
    }
    for i in 1..n {
        let mut s = b[i];
        for j in 0..i {
            let f = m[i * n + j];
            let x = b[j];
            for l in 0..W {
                s[l] -= f[l] * x[l];
            }
        }
        b[i] = s;
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in (k + 1)..n {
            let u = m[k * n + j];
            let x = b[j];
            for l in 0..W {
                s[l] -= u[l] * x[l];
            }
        }
        let d = m[k * n + k];
        for l in 0..W {
            s[l] /= d[l];
        }
        b[k] = s;
    }
}

/// [`lu_factor_lanes`] for one lane on plain `f64`: the same operations in the same order (bit-identical), with
/// the row swap done directly (the lane version scans the rows below for the pivot row) and one length check
/// instead of one per access.
pub fn lu_factor1(n: usize, m: &mut [f64], piv: &mut [f64]) -> bool {
    assert!(
        n.checked_mul(n).is_some_and(|nn| m.len() >= nn) && piv.len() >= n,
        "lu_factor1: n = {n}, {} entries, {} pivots",
        m.len(),
        piv.len()
    );
    let (m, piv) = (m.as_mut_ptr(), piv.as_mut_ptr());
    // SAFETY: the length check above is the body's precondition. The small sizes get their own copy of the body
    // with `n` a constant (loops unrolled; the operations and their order are the same, so are the bits).
    unsafe {
        match n {
            1 => lu_factor1_body(1, m, piv),
            2 => lu_factor1_body(2, m, piv),
            3 => lu_factor1_body(3, m, piv),
            4 => lu_factor1_body(4, m, piv),
            5 => lu_factor1_body(5, m, piv),
            6 => lu_factor1_body(6, m, piv),
            7 => lu_factor1_body(7, m, piv),
            8 => lu_factor1_body(8, m, piv),
            _ => lu_factor1_body(n, m, piv),
        }
    }
}

/// [`lu_factor1`] for a size known at the call (`N` = 1 or 2, the common block sizes), inlined there: the same
/// body, so the same bits.
#[inline(always)]
pub fn lu_factor1_small<const N: usize>(m: &mut [f64], piv: &mut [f64]) -> bool {
    // N * N cannot overflow (the length check below relies on it)
    const { assert!(N >= 1 && N <= 8) };
    assert!(m.len() >= N * N && piv.len() >= N, "lu_factor1: n = {N}, {} entries, {} pivots", m.len(), piv.len());
    // SAFETY: the length check above is the body's precondition
    unsafe { lu_factor1_body(N, m.as_mut_ptr(), piv.as_mut_ptr()) }
}

/// The body of [`lu_factor1`]. Safety: `m` points to at least `n * n` and `piv` to at least `n` writable entries.
#[inline(always)]
unsafe fn lu_factor1_body(n: usize, m: *mut f64, piv: *mut f64) -> bool {
    let mut ok = true;
    // SAFETY: every index below is < n * n into m and < n into piv (the caller's precondition)
    unsafe {
        for k in 0..n {
            let mut best = (*m.add(k * n + k)).abs();
            let mut pk = k;
            for i in (k + 1)..n {
                let a = (*m.add(i * n + k)).abs();
                if a > best {
                    best = a;
                    pk = i;
                }
            }
            *piv.add(k) = pk as f64;
            if pk != k {
                std::ptr::swap_nonoverlapping(m.add(k * n), m.add(pk * n), n);
            }
            let p = *m.add(k * n + k);
            if !(p != 0.0 && p.is_finite()) {
                ok = false;
            }
            let inv = 1.0 / p;
            for i in (k + 1)..n {
                let f = *m.add(i * n + k) * inv;
                *m.add(i * n + k) = f;
                for j in (k + 1)..n {
                    *m.add(i * n + j) -= f * *m.add(k * n + j);
                }
            }
        }
    }
    ok
}

/// [`lu_solve1`] for a size known at the call (`N` = 1 or 2, the common block sizes), inlined there: the same body,
/// so the same bits.
#[inline(always)]
pub fn lu_solve1_small<const N: usize>(m: &[f64], piv: &[f64], b: &mut [f64]) {
    // N * N cannot overflow (the length check below relies on it)
    const { assert!(N >= 1 && N <= 8) };
    assert!(m.len() >= N * N && piv.len() >= N && b.len() >= N, "lu_solve1: n = {N}");
    // SAFETY: the length check above is the body's precondition
    unsafe { lu_solve1_body(N, m.as_ptr(), piv.as_ptr(), b.as_mut_ptr()) }
}

/// [`lu_solve_lanes`] for one lane on plain `f64` with the factors of [`lu_factor1`] (bit-identical). The last
/// row's pivot is not read (it is that row in every factorisation).
pub fn lu_solve1(n: usize, m: &[f64], piv: &[f64], b: &mut [f64]) {
    assert!(n.checked_mul(n).is_some_and(|nn| m.len() >= nn) && piv.len() >= n && b.len() >= n, "lu_solve1: n = {n}");
    let (m, piv, b) = (m.as_ptr(), piv.as_ptr(), b.as_mut_ptr());
    // SAFETY: the length check above is the body's precondition (small sizes unrolled as in `lu_factor1`)
    unsafe {
        match n {
            1 => lu_solve1_body(1, m, piv, b),
            2 => lu_solve1_body(2, m, piv, b),
            3 => lu_solve1_body(3, m, piv, b),
            4 => lu_solve1_body(4, m, piv, b),
            5 => lu_solve1_body(5, m, piv, b),
            6 => lu_solve1_body(6, m, piv, b),
            7 => lu_solve1_body(7, m, piv, b),
            8 => lu_solve1_body(8, m, piv, b),
            _ => lu_solve1_body(n, m, piv, b),
        }
    }
}

#[cold]
#[inline(never)]
fn bad_pivot(p: f64, k: usize, n: usize) -> ! {
    panic!("lu_solve1: pivot {p} of row {k} out of range (n = {n})")
}

/// The body of [`lu_solve1`]. Safety: `m` points to at least `n * n` entries, `piv` to at least `n` pivots, `b` to
/// at least `n` writable entries (a pivot out of range panics). The last row's pivot is not read: a factorisation
/// has no row below the last to choose (`lu_factor1` records `n - 1`), so its swap is none.
#[inline(always)]
unsafe fn lu_solve1_body(n: usize, m: *const f64, piv: *const f64, b: *mut f64) {
    // SAFETY: every index below is < n * n into m and < n into piv and b (the caller's precondition; each pivot is
    // checked against n)
    unsafe {
        for k in 0..n.saturating_sub(1) {
            let pf = *piv.add(k);
            // a pivot from elsewhere than `lu_factor1` must not index out of `b`: 0 <= p < n (NaN fails), checked
            // on the float, which makes the conversion exact for the integer part (cheaper than `as usize`)
            if !(pf >= 0.0 && pf < n as f64) {
                bad_pivot(pf, k, n);
            }
            let p = pf.to_int_unchecked::<i64>() as usize;
            debug_assert!(p >= k);
            if p != k {
                std::ptr::swap(b.add(k), b.add(p));
            }
        }
        for i in 1..n {
            let mut s = *b.add(i);
            for j in 0..i {
                s -= *m.add(i * n + j) * *b.add(j);
            }
            *b.add(i) = s;
        }
        for k in (0..n).rev() {
            let mut s = *b.add(k);
            for j in (k + 1)..n {
                s -= *m.add(k * n + j) * *b.add(j);
            }
            s /= *m.add(k * n + k);
            *b.add(k) = s;
        }
    }
}

/// Solve with the factors of [`lu_factor_lanes`]; `b` (n entries) becomes the solution.
#[inline(always)]
pub fn lu_solve_lanes<const W: usize>(n: usize, m: &[[f64; W]], piv: &[[f64; W]], b: &mut [[f64; W]]) {
    for k in 0..n {
        let pk = piv[k];
        for i in (k + 1)..n {
            let fi = i as f64;
            if !pk.iter().any(|&p| p == fi) {
                continue;
            }
            let (bk, bi) = (b[k], b[i]);
            let (mut nk, mut ni) = (bk, bi);
            for l in 0..W {
                if pk[l] == fi {
                    nk[l] = bi[l];
                    ni[l] = bk[l];
                }
            }
            b[k] = nk;
            b[i] = ni;
        }
    }
    for i in 1..n {
        let mut s = b[i];
        for j in 0..i {
            let f = m[i * n + j];
            let x = b[j];
            for l in 0..W {
                s[l] -= f[l] * x[l];
            }
        }
        b[i] = s;
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in (k + 1)..n {
            let u = m[k * n + j];
            let x = b[j];
            for l in 0..W {
                s[l] -= u[l] * x[l];
            }
        }
        let p = m[k * n + k];
        for l in 0..W {
            s[l] /= p[l];
        }
        b[k] = s;
    }
}

/// Solve with one scalar factorisation (`lu_factor_lanes::<1>`) for V right-hand sides on the lanes: the same
/// operations in the same order as [`lu_solve_lanes`] with V lanes that all hold this matrix (bit-identical). The
/// last row's pivot is not read (it is that row in every factorisation).
#[inline(always)]
pub fn lu_solve_bcast<const V: usize>(n: usize, m: &[[f64; 1]], piv: &[[f64; 1]], b: &mut [[f64; V]]) {
    // the common block sizes with `n` a constant (loops unrolled; the same operations in the same order)
    match n {
        1 => lu_solve_bcast_body::<V>(1, m, piv, b),
        2 => lu_solve_bcast_body::<V>(2, m, piv, b),
        _ => lu_solve_bcast_body::<V>(n, m, piv, b),
    }
}

#[inline(always)]
fn lu_solve_bcast_body<const V: usize>(n: usize, m: &[[f64; 1]], piv: &[[f64; 1]], b: &mut [[f64; V]]) {
    // the last row's pivot is that row (no row below it to choose): not read, as in `lu_solve1_body`
    for (k, pk) in piv[..n.saturating_sub(1)].iter().enumerate() {
        let pf = pk[0];
        // 0 <= p < b.len() (NaN fails), checked on the float, after which the conversion is exact for the integer
        // part (cheaper than `as usize`); the swap's own index check then always holds
        if !(pf >= 0.0 && pf < b.len() as f64) {
            bad_pivot(pf, k, b.len());
        }
        // SAFETY: pf is finite and in 0..b.len() (above)
        let p = unsafe { pf.to_int_unchecked::<i64>() } as usize;
        if p != k {
            b.swap(k, p);
        }
    }
    for i in 1..n {
        let mut s = b[i];
        for j in 0..i {
            let f = m[i * n + j][0];
            let x = b[j];
            for l in 0..V {
                s[l] -= f * x[l];
            }
        }
        b[i] = s;
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in (k + 1)..n {
            let u = m[k * n + j][0];
            let x = b[j];
            for l in 0..V {
                s[l] -= u * x[l];
            }
        }
        let p = m[k * n + k][0];
        for l in 0..V {
            s[l] /= p;
        }
        b[k] = s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pivoting_per_lane() {
        // lane 0 needs a row swap, lane 1 not
        let mut m = vec![[0.0, 2.0], [1.0, 1.0], [1.0, 1.0], [3.0, 4.0]];
        let mut b = vec![[1.0, 3.0], [2.0, 7.0]];
        let ok = solve_lanes::<2>(2, &mut m, &mut b);
        assert_eq!(ok, [true, true]);
        // lane 0: [[0,1],[1,3]] x = [1,2] -> x = [-1, 1]
        assert!((b[0][0] + 1.0).abs() < 1e-15 && (b[1][0] - 1.0).abs() < 1e-15);
        // lane 1: [[2,1],[1,4]] x = [3,7] -> x = [5/7, 11/7]
        assert!((b[0][1] - 5.0 / 7.0).abs() < 1e-15 && (b[1][1] - 11.0 / 7.0).abs() < 1e-15);
    }

    #[test]
    fn factor_then_solve_matches_direct() {
        // 3x3, lane 0 needs swaps at every column, lane 1 none
        let a0 = [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, -2.0, 1.0]];
        let a1 = [[5.0, 1.0, 0.0], [1.0, 6.0, 1.0], [0.0, 1.0, 7.0]];
        let mut m = vec![[0.0; 2]; 9];
        for i in 0..3 {
            for j in 0..3 {
                m[i * 3 + j] = [a0[i][j], a1[i][j]];
            }
        }
        let mut piv = vec![[0.0; 2]; 3];
        assert_eq!(lu_factor_lanes::<2>(3, &mut m, &mut piv), [true, true]);
        let rhs = [[1.0, 2.0], [2.0, -1.0], [3.0, 0.5]];
        let mut b = rhs.to_vec();
        lu_solve_lanes::<2>(3, &m, &piv, &mut b);
        for (l, a) in [a0, a1].iter().enumerate() {
            for i in 0..3 {
                let r: f64 = (0..3).map(|j| a[i][j] * b[j][l]).sum();
                assert!((r - rhs[i][l]).abs() < 1e-14, "lane {l} row {i}: {r}");
            }
        }
    }

    #[test]
    fn scalar_lu_is_the_one_lane_lu_bit_for_bit() {
        // pseudo-random matrices (pivoting needed, some with zero / repeated / NaN entries, one singular) of the
        // block sizes the integrators use
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for case in 0..400 {
            let n = 1 + case % 12;
            let mut a: Vec<f64> = (0..n * n).map(|_| rnd()).collect();
            match case % 7 {
                1 => a.iter_mut().step_by(3).for_each(|x| *x = 0.0),
                2 => (0..n).for_each(|j| a[j] = 0.0), // first row zero: singular
                3 => (0..n).for_each(|j| a[n * (n - 1) + j] = a[j]), // repeated row
                4 => a[n * n / 2] = f64::NAN,
                5 => a.iter_mut().for_each(|x| *x *= 1e-300),
                _ => {}
            }
            let b: Vec<f64> = (0..n).map(|_| rnd()).collect();
            let (mut ml, mut pl): (Vec<[f64; 1]>, Vec<[f64; 1]>) = (a.iter().map(|&x| [x]).collect(), vec![[0.0]; n]);
            let okl = lu_factor_lanes::<1>(n, &mut ml, &mut pl);
            let mut bl: Vec<[f64; 1]> = b.iter().map(|&x| [x]).collect();
            lu_solve_lanes::<1>(n, &ml, &pl, &mut bl);
            let (mut m1, mut p1) = (a.clone(), vec![0.0; n]);
            let ok1 = lu_factor1(n, &mut m1, &mut p1);
            let mut b1 = b.clone();
            lu_solve1(n, &m1, &p1, &mut b1);
            let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(okl[0], ok1, "case {case}");
            assert_eq!(bits(&ml.concat()), bits(&m1), "factors, case {case}");
            assert_eq!(bits(&pl.concat()), bits(&p1), "pivots, case {case}");
            assert_eq!(bits(&bl.concat()), bits(&b1), "solution, case {case}");
            // the inlined small sizes: the same body
            let mut bs = b.clone();
            match n {
                1 => lu_solve1_small::<1>(&m1, &p1, &mut bs),
                2 => lu_solve1_small::<2>(&m1, &p1, &mut bs),
                _ => lu_solve1(n, &m1, &p1, &mut bs),
            }
            assert_eq!(bits(&bs), bits(&b1), "small solve, case {case}");
            if n <= 2 {
                let (mut ms, mut ps) = (a.clone(), vec![0.0; n]);
                let oks = if n == 1 { lu_factor1_small::<1>(&mut ms, &mut ps) } else { lu_factor1_small::<2>(&mut ms, &mut ps) };
                assert_eq!(oks, ok1, "small factor ok, case {case}");
                assert_eq!(bits(&ms), bits(&m1), "small factors, case {case}");
                assert_eq!(bits(&ps), bits(&p1), "small pivots, case {case}");
            }
            // one factorisation for 4 right-hand sides = 4 lanes that all hold this matrix
            let rhs4: Vec<[f64; 4]> = (0..n).map(|i| [b[i], -b[i], 2.0 * b[i], b[(i + 1) % n]]).collect();
            let mut bc = rhs4.clone();
            lu_solve_bcast::<4>(n, &ml, &pl, &mut bc);
            let (m4, p4): (Vec<[f64; 4]>, Vec<[f64; 4]>) = (ml.iter().map(|x| [x[0]; 4]).collect(), pl.iter().map(|x| [x[0]; 4]).collect());
            let mut bl4 = rhs4;
            lu_solve_lanes::<4>(n, &m4, &p4, &mut bl4);
            assert_eq!(bits(&bc.concat()), bits(&bl4.concat()), "broadcast solve, case {case}");
        }
    }

    #[test]
    fn lu_solve1_refuses_a_pivot_out_of_range() {
        // negative ones too (-0.5 was truncated to 0 by `as usize` before); a pivot of a row above the last (the
        // last row's is not read: `the_last_rows_pivot_is_not_read`)
        for (n, bad) in [(2, 2.0), (3, -1.0), (2, f64::INFINITY), (9, 9.0), (2, -0.5), (2, f64::NAN)] {
            let m = vec![1.0; n * n];
            let mut piv: Vec<f64> = (0..n).map(|k| k as f64).collect();
            piv[0] = bad;
            let mut b = vec![1.0; n];
            let r = std::panic::catch_unwind(move || {
                if n <= 2 {
                    if n == 1 {
                        lu_solve1_small::<1>(&m, &piv, &mut b)
                    } else {
                        lu_solve1_small::<2>(&m, &piv, &mut b)
                    }
                } else {
                    lu_solve1(n, &m, &piv, &mut b)
                }
            });
            assert!(r.is_err(), "n = {n}, pivot {bad}");
            // the broadcast solve refuses it too
            let m1: Vec<[f64; 1]> = vec![[1.0]; n * n];
            let mut p1: Vec<[f64; 1]> = (0..n).map(|k| [k as f64]).collect();
            p1[0] = [bad];
            let mut b4 = vec![[1.0f64; 4]; n];
            let r = std::panic::catch_unwind(move || lu_solve_bcast::<4>(n, &m1, &p1, &mut b4));
            assert!(r.is_err(), "broadcast, n = {n}, pivot {bad}");
        }
    }

    /// The last row's pivot is that row in every factorisation (no row below it to choose), so the solves do not
    /// read it: whatever it holds (out of range, NaN), the result is bit for bit that of the factor's own pivots,
    /// and nothing is indexed with it.
    #[test]
    fn the_last_rows_pivot_is_not_read() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % 2001) as f64 / 1000.0 - 1.0
        };
        for n in 1..=9usize {
            let a: Vec<f64> = (0..n * n).map(|_| next()).collect();
            let b0: Vec<f64> = (0..n).map(|_| next()).collect();
            let (mut m, mut piv) = (a.clone(), vec![0.0; n]);
            assert!(lu_factor1(n, &mut m, &mut piv), "n = {n}: a random matrix factors");
            assert_eq!(piv[n - 1], (n - 1) as f64, "the factor records the last row as its own pivot");
            let solve = |piv: &[f64]| {
                let mut b = b0.clone();
                match n {
                    1 => lu_solve1_small::<1>(&m, piv, &mut b),
                    2 => lu_solve1_small::<2>(&m, piv, &mut b),
                    _ => lu_solve1(n, &m, piv, &mut b),
                }
                let m1: Vec<[f64; 1]> = m.iter().map(|&x| [x]).collect();
                let p1: Vec<[f64; 1]> = piv.iter().map(|&x| [x]).collect();
                let mut b4: Vec<[f64; 4]> = b0.iter().map(|&x| [x, 2.0 * x, -x, 0.5 * x]).collect();
                lu_solve_bcast::<4>(n, &m1, &p1, &mut b4);
                (b, b4)
            };
            let (want, want4) = solve(&piv);
            for bad in [f64::NAN, -1.0, n as f64, 1e300, 0.0] {
                let mut p = piv.clone();
                p[n - 1] = bad;
                let (got, got4) = solve(&p);
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&got), bits(&want), "n = {n}, last pivot {bad}");
                assert_eq!(bits(got4.as_flattened()), bits(want4.as_flattened()), "broadcast, n = {n}, last pivot {bad}");
            }
        }
    }
}
