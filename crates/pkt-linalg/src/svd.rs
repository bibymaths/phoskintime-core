//! One-sided (Hestenes) Jacobi SVD in one fixed order of operations: no run-time instruction-set dispatch and no
//! FMA of its own, so that given the same `dot` and `rot` the result has the same bits on every target (owner decision
//! 2026-12-28, ACCEPTANCE B9).

/// Sweeps after which [`jacobi_svd`] gives up.
pub const MAX_SWEEPS: usize = 80;

/// The dot product of `a` and `b`, in increasing order (a `dot` for [`jacobi_svd`]).
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |s, (&x, &y)| s + x * y)
}

/// The plane rotation `x, y <- c x + s y, c y - s x` (a `rot` for [`jacobi_svd`]).
pub fn rot(c: f64, s: f64, x: &mut [f64], y: &mut [f64]) {
    for (x, y) in x.iter_mut().zip(y) {
        let (a, b) = (*x, *y);
        *x = c * a + s * b;
        *y = c * b - s * a;
    }
}

/// Rotate the columns of `a` (`rows x cols`, column-major) until they are orthogonal to each other, accumulating the
/// rotations in `v` (`cols x cols`, column-major, overwritten): on return `a_in = a v^T`, so that the column norms of
/// `a` are the singular values (in no particular order), its normalised columns the left and the columns of `v` the
/// right singular vectors. A column whose squared norm is at most `floor` counts as zero and is not rotated. The
/// entries of `a` must be of a size whose squares neither overflow nor underflow. False: not converged.
pub fn jacobi_svd(
    rows: usize,
    cols: usize,
    a: &mut [f64],
    v: &mut [f64],
    floor: f64,
    dot: impl Fn(&[f64], &[f64]) -> f64,
    rot: impl Fn(f64, f64, &mut [f64], &mut [f64]),
) -> bool {
    assert!(a.len() == rows * cols && v.len() == cols * cols);
    v.fill(0.0);
    for j in 0..cols {
        v[j * cols + j] = 1.0;
    }
    if rows == 0 {
        return true;
    }
    let tol = f64::EPSILON * (rows as f64).sqrt();
    let mut norm2 = vec![0.0; cols];
    for _ in 0..MAX_SWEEPS {
        for (j, c) in a.chunks_exact(rows).enumerate() {
            norm2[j] = dot(c, c);
        }
        let mut rotated = false;
        for p in 0..cols {
            for q in p + 1..cols {
                let (al, be) = (norm2[p], norm2[q]);
                if al <= floor || be <= floor {
                    continue;
                }
                let (head, tail) = a.split_at_mut(q * rows);
                let (x, y) = (&mut head[p * rows..(p + 1) * rows], &mut tail[..rows]);
                let ga = dot(x, y);
                if !(ga.abs() > tol * al.sqrt() * be.sqrt()) {
                    continue;
                }
                rotated = true;
                let zeta = (be - al) / (2.0 * ga);
                let t = if zeta.abs() > 1e150 { 0.5 / zeta } else { 1f64.copysign(zeta) / (zeta.abs() + (zeta * zeta + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = c * t;
                rot(c, -s, x, y);
                let (head, tail) = v.split_at_mut(q * cols);
                rot(c, -s, &mut head[p * cols..(p + 1) * cols], &mut tail[..cols]);
                // the norms of the rotated columns, from the columns themselves (no drift on graded columns)
                norm2[p] = dot(x, x);
                norm2[q] = dot(y, y);
            }
        }
        if !rotated {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructs_and_finds_the_rank() {
        let (rows, cols) = (7, 5);
        let mut a: Vec<f64> = (0..rows * cols).map(|i| ((i * 37 % 11) as f64 - 5.0) * 0.25).collect();
        // the last column a sum of the first two
        for i in 0..rows {
            a[4 * rows + i] = a[i] + a[rows + i];
        }
        let orig = a.clone();
        let mut v = vec![0.0; cols * cols];
        assert!(jacobi_svd(rows, cols, &mut a, &mut v, 0.0, dot, rot));
        for i in 0..rows {
            for j in 0..cols {
                let r: f64 = (0..cols).map(|k| a[k * rows + i] * v[k * cols + j]).sum();
                assert!((r - orig[j * rows + i]).abs() < 1e-12);
            }
        }
        let s: Vec<f64> = a.chunks_exact(rows).map(|c| dot(c, c).sqrt()).collect();
        assert_eq!(s.iter().filter(|&&s| s > 1e-10).count(), 4);
    }
}
