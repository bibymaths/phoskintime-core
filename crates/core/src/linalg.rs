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
}
