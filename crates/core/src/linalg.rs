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
/// operations in the same order as [`lu_solve_lanes`] with V lanes that all hold this matrix (bit-identical).
#[inline(always)]
pub fn lu_solve_bcast<const V: usize>(n: usize, m: &[[f64; 1]], piv: &[[f64; 1]], b: &mut [[f64; V]]) {
    for k in 0..n {
        let p = piv[k][0] as usize;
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
}
