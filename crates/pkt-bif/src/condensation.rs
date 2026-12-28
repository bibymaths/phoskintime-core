//! Condensation of parameters for collocation Jacobians (specification
//! section 7.4).
//!
//! **The problem.** A periodic-orbit Newton step factors a matrix of
//! dimension n (nint m + 1) + borders; at n = 8 on 40 intervals that is 1289,
//! a dense LU of about 1.4 GFlop (Delphi: 110 ms, against 0.9 ms to assemble
//! and 1.5 ms to solve once factored), per Newton iteration, per point.
//!
//! **The structure.** Interval j's collocation rows involve only its own
//! m + 1 nodes and the border columns. Its m - 1 interior nodes appear in no
//! other equation except the rows belonging to no interval (periodicity,
//! phase, arclength). So each interval's n m rows are reduced, by Gauss-Jordan
//! over its (m - 1) n interior columns with pivoting confined to the block,
//! to n rows in the shared nodes and the borders. What is left is a system of
//! dimension (nint + 1) n + borders (329 rather than 1289 above), factored
//! densely; the interior values follow by back-substitution, one pivot row
//! each (Jordan, not Gauss, leaves every pivot row with a single interior
//! entry, so nothing needs ordering).
//!
//! AUTO's `conpar.f`, but on the ASSEMBLED matrix (assembly is under 1% of
//! the cost, and every Jacobian and its tests stay as they are), with the
//! reduced system to an ordinary LU. Exact, not an approximation.
//!
//! **Declining.** A block pivot of zero means the local block is singular,
//! which the structure cannot repair: the factorisation fails and the caller
//! falls back to the dense LU, which has the pivoting freedom to get through.
//! The reduced system's condition estimate stands in for the whole matrix's
//! (not the same number, but the factor carrying the coupling along the
//! orbit, moving for the same reasons).

use crate::linalg::Lu;
use crate::matrix::Matrix;
use crate::types::{SolveCode, SolveStatus};

/// The almost-block-diagonal shape of a collocation matrix: `intervals`
/// blocks of n m rows over m + 1 nodes of n unknowns (node-major, shared at
/// the ends), then `border_cols` trailing dense columns and n + border_cols
/// rows belonging to no interval, last. Three cases arise: 0 (the variational
/// system for the Floquet multipliers: n rows setting Phi(0) = I), 1 (the
/// square orbit system: the period, with periodicity and phase), 2 (the
/// continuation's: period and parameter, with periodicity, phase, arclength).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockShape {
    pub state_dim: usize,
    pub intervals: usize,
    pub coll_points: usize,
    pub border_cols: usize,
}

impl BlockShape {
    pub fn node_count(&self) -> usize {
        self.intervals * self.coll_points + 1
    }

    /// The matrix dimension.
    pub fn dim(&self) -> usize {
        self.state_dim * self.node_count() + self.border_cols
    }

    /// Rows belonging to no interval.
    pub fn extra_rows(&self) -> usize {
        self.state_dim + self.border_cols
    }

    /// The reduced system's dimension.
    pub fn reduced_dim(&self) -> usize {
        (self.intervals + 1) * self.state_dim + self.border_cols
    }

    /// m = 1 leaves no interior node to eliminate.
    pub fn is_condensable(&self) -> bool {
        self.state_dim > 0 && self.intervals > 0 && self.coll_points >= 2
    }
}

/// One interval's reduction: its rows after elimination (`w`, n m by
/// (m + 1) n + borders), the row transform that produced them (`e`), where
/// the pivots went, and the n rows left with no interior entry.
#[derive(Clone, Debug)]
struct IntervalBlock {
    w: Matrix,
    e: Matrix,
    pivot_row: Vec<usize>,
    pivot_col: Vec<usize>,
    left_row: Vec<usize>,
}

/// A condensed factorisation of a matrix of a given [`BlockShape`].
#[derive(Clone, Debug)]
pub struct CondensedLu {
    shape: BlockShape,
    blocks: Vec<IntervalBlock>,
    /// The extra rows' elimination factors, per interval and pivot.
    extra_f: Matrix,
    reduced: Lu,
}

impl CondensedLu {
    /// Factor `a` (square, of dimension `shape.dim()`); `a` is untouched.
    pub fn factor(a: &Matrix, shape: BlockShape) -> Result<Self, SolveStatus> {
        if !shape.is_condensable() {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, "condensation: the shape has nothing to condense"));
        }
        let (n, m, nint, nb) = (shape.state_dim, shape.coll_points, shape.intervals, shape.border_cols);
        let (nodes, dim) = (shape.node_count(), shape.dim());
        if a.rows() != dim || a.cols() != dim {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("condensation: matrix is {} by {}, the shape says {dim} by {dim}", a.rows(), a.cols())));
        }
        let rows = n * m;
        let cols = (m + 1) * n + nb;
        let npiv = (m - 1) * n;
        let extra_base = rows * nint;
        let global = |j: usize, l: usize| (j * m + l / n) * n + l % n;
        let interior = |l: usize| l < (m + 1) * n && (1..m).contains(&(l / n));

        let mut blocks = Vec::with_capacity(nint);
        for j in 0..nint {
            let mut w = Matrix::zeros(rows, cols);
            let mut e = Matrix::identity(rows);
            for r in 0..rows {
                for l in 0..(m + 1) * n {
                    w[(r, l)] = a[(j * rows + r, global(j, l))];
                }
                for k in 0..nb {
                    w[(r, (m + 1) * n + k)] = a[(j * rows + r, n * nodes + k)];
                }
            }
            let mut used = vec![false; rows];
            let (mut pivot_row, mut pivot_col) = (Vec::with_capacity(npiv), Vec::with_capacity(npiv));
            // Gauss-Jordan over the interior columns, pivoting within the block.
            for l in (0..(m + 1) * n).filter(|&l| interior(l)) {
                let best = (0..rows).filter(|&r| !used[r]).max_by(|&p, &q| w[(p, l)].abs().total_cmp(&w[(q, l)].abs()));
                let Some(pr) = best.filter(|&r| w[(r, l)] != 0.0) else {
                    return Err(SolveStatus::fail(
                        SolveCode::SingularJacobian,
                        format!("condensation: interval {j} has no usable pivot for its interior column {l}, so the block is singular and the structure cannot be used here"),
                    ));
                };
                used[pr] = true;
                pivot_row.push(pr);
                pivot_col.push(l);
                let piv = w[(pr, l)];
                for r in (0..rows).filter(|&r| r != pr) {
                    let f = w[(r, l)];
                    if f == 0.0 {
                        continue;
                    }
                    let f = f / piv;
                    for c in 0..cols {
                        w[(r, c)] -= f * w[(pr, c)];
                    }
                    w[(r, l)] = 0.0; // exactly, so later passes may skip it
                    for k in 0..rows {
                        e[(r, k)] -= f * e[(pr, k)];
                    }
                }
            }
            // The rows no pivot claimed survive into the reduced system.
            let left_row: Vec<usize> = (0..rows).filter(|&r| !used[r]).collect();
            if left_row.len() != n {
                return Err(SolveStatus::fail(
                    SolveCode::InvalidInput,
                    format!("condensation: interval {j} left {} rows uneliminated where the shape says {n}: the matrix is not the one described", left_row.len()),
                ));
            }
            blocks.push(IntervalBlock { w, e, pivot_row, pivot_col, left_row });
        }

        // The rows belonging to no interval. Periodicity touches only shared
        // nodes, so its factors come out zero; phase and arclength touch
        // everything and are reduced here. Each factor can be read straight
        // off the ORIGINAL matrix: the Gauss-Jordan left each pivot row with
        // exactly one interior entry, so one pivot cannot disturb another's.
        let rdim = shape.reduced_dim();
        let extra = shape.extra_rows();
        let mut extra_w = Matrix::zeros(extra, rdim);
        let mut extra_f = Matrix::zeros(extra, (nint * npiv).max(1));
        for ex in 0..extra {
            let r = extra_base + ex;
            for k in 0..=nint {
                for p in 0..n {
                    extra_w[(ex, k * n + p)] = a[(r, (k * m) * n + p)];
                }
            }
            for k in 0..nb {
                extra_w[(ex, (nint + 1) * n + k)] = a[(r, n * nodes + k)];
            }
            for (j, b) in blocks.iter().enumerate() {
                for i in 0..npiv {
                    let (l, p) = (b.pivot_col[i], b.pivot_row[i]);
                    let f = a[(r, global(j, l))] / b.w[(p, l)];
                    extra_f[(ex, j * npiv + i)] = f;
                    if f == 0.0 {
                        continue;
                    }
                    for k in 0..n {
                        extra_w[(ex, j * n + k)] -= f * b.w[(p, k)];
                        extra_w[(ex, (j + 1) * n + k)] -= f * b.w[(p, m * n + k)];
                    }
                    for k in 0..nb {
                        extra_w[(ex, (nint + 1) * n + k)] -= f * b.w[(p, (m + 1) * n + k)];
                    }
                }
            }
        }

        // Assemble and factor the reduced system.
        let mut reduced = Matrix::zeros(rdim, rdim);
        for (j, b) in blocks.iter().enumerate() {
            for (q, &r) in b.left_row.iter().enumerate() {
                for k in 0..n {
                    reduced[(j * n + q, j * n + k)] = b.w[(r, k)];
                    reduced[(j * n + q, (j + 1) * n + k)] = b.w[(r, m * n + k)];
                }
                for k in 0..nb {
                    reduced[(j * n + q, (nint + 1) * n + k)] = b.w[(r, (m + 1) * n + k)];
                }
            }
        }
        for ex in 0..extra {
            for c in 0..rdim {
                reduced[(nint * n + ex, c)] = extra_w[(ex, c)];
            }
        }
        // As a dense LU does: complete on a singular matrix and say so through
        // `singular()`, which Newton's Levenberg-Marquardt fallback reads.
        let reduced = Lu::factor(&reduced);
        Ok(Self { shape, blocks, extra_f, reduced })
    }

    pub fn shape(&self) -> BlockShape {
        self.shape
    }

    /// The reduced system's reciprocal condition estimate (see the module
    /// note on what it does and does not mean).
    pub fn reciprocal_condition(&self) -> f64 {
        self.reduced.reciprocal_condition()
    }

    pub fn singular(&self) -> bool {
        self.reduced.singular()
    }

    /// Solve A x = b.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        let s = self.shape;
        if b.len() != s.dim() {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("condensation: right-hand side has length {}, expected {}", b.len(), s.dim())));
        }
        let (n, m, nint, nb) = (s.state_dim, s.coll_points, s.intervals, s.border_cols);
        let rows = n * m;
        let npiv = (m - 1) * n;
        let extra_base = rows * nint;
        let nodes = s.node_count();
        // The same row operations on the right-hand side.
        let t: Vec<Vec<f64>> =
            self.blocks.iter().enumerate().map(|(j, blk)| (0..rows).map(|r| (0..rows).map(|k| blk.e[(r, k)] * b[j * rows + k]).sum()).collect()).collect();
        let mut red = vec![0.0; s.reduced_dim()];
        for (j, blk) in self.blocks.iter().enumerate() {
            for (q, &r) in blk.left_row.iter().enumerate() {
                red[j * n + q] = t[j][r];
            }
        }
        for ex in 0..s.extra_rows() {
            let mut v = b[extra_base + ex];
            for (j, blk) in self.blocks.iter().enumerate() {
                for i in 0..npiv {
                    v -= self.extra_f[(ex, j * npiv + i)] * t[j][blk.pivot_row[i]];
                }
            }
            red[nint * n + ex] = v;
        }
        let red = self.reduced.solve(&red)?;
        let mut x = vec![0.0; s.dim()];
        // The shared nodes and the borders, straight from the reduced solve.
        for k in 0..=nint {
            for p in 0..n {
                x[(k * m) * n + p] = red[k * n + p];
            }
        }
        for k in 0..nb {
            x[n * nodes + k] = red[(nint + 1) * n + k];
        }
        // The interior nodes, one pivot row each, independently.
        for (j, blk) in self.blocks.iter().enumerate() {
            for i in 0..npiv {
                let (r, l) = (blk.pivot_row[i], blk.pivot_col[i]);
                let mut v = t[j][r];
                for k in 0..n {
                    v -= blk.w[(r, k)] * x[(j * m) * n + k] + blk.w[(r, m * n + k)] * x[((j + 1) * m) * n + k];
                }
                for k in 0..nb {
                    v -= blk.w[(r, (m + 1) * n + k)] * x[n * nodes + k];
                }
                x[(j * m + l / n) * n + l % n] = v / blk.w[(r, l)];
            }
        }
        Ok(x)
    }
}

/// A factorisation of a square matrix: condensed when the matrix has a
/// condensable block shape and its blocks allow it, dense otherwise. What
/// Newton, the engine and the Floquet multipliers factor with.
#[derive(Clone, Debug)]
pub enum Factorization {
    Dense(Lu),
    Condensed(CondensedLu),
}

impl Factorization {
    /// Condensed if `shape` is given, condensable and matches `a`, and the
    /// blocks are not singular; else dense. The flag says whether a condensed
    /// factorisation was attempted and declined (counted by callers: it
    /// should not happen).
    pub fn new(a: &Matrix, shape: Option<BlockShape>) -> (Self, bool) {
        if let Some(s) = shape.filter(|s| s.is_condensable() && s.dim() == a.rows() && a.is_square()) {
            match CondensedLu::factor(a, s) {
                Ok(c) => return (Factorization::Condensed(c), false),
                Err(_) => return (Factorization::Dense(Lu::factor(a)), true),
            }
        }
        (Factorization::Dense(Lu::factor(a)), false)
    }

    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, SolveStatus> {
        match self {
            Factorization::Dense(lu) => lu.solve(b),
            Factorization::Condensed(c) => c.solve(b),
        }
    }

    pub fn reciprocal_condition(&self) -> f64 {
        match self {
            Factorization::Dense(lu) => lu.reciprocal_condition(),
            Factorization::Condensed(c) => c.reciprocal_condition(),
        }
    }

    pub fn singular(&self) -> bool {
        match self {
            Factorization::Dense(lu) => lu.singular(),
            Factorization::Condensed(c) => c.singular(),
        }
    }

    pub fn is_condensed(&self) -> bool {
        matches!(self, Factorization::Condensed(_))
    }
}
