#![allow(dead_code)]
// Invented block-angular problems for the structured factorisation tests (no real data): blocks of local columns
// plus global columns, shuffled column and row order, exact zeros elsewhere.

pub struct Rng(pub u64);
impl Rng {
    /// uniform [0, 1)
    pub fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform [-1, 1)
    pub fn s(&mut self) -> f64 {
        2.0 * self.u() - 1.0
    }
    /// uniform integer in lo..=hi
    pub fn int(&mut self, lo: usize, hi: usize) -> usize {
        lo + ((self.u() * (hi - lo + 1) as f64) as usize).min(hi - lo)
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let k = self.int(0, i);
            v.swap(i, k);
        }
    }
}

/// Kinds of special blocks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Special {
    None,
    /// one block with singular values spread over `cond`
    IllConditioned(f64),
    /// one block with two equal columns
    RankDeficient,
    /// one local column with no row of J (a block with zero rows: only its diagonal row, if any)
    ZeroRows,
}

/// A block-angular Jacobian: `m x n` row-major, with its residuals, the column scaling and the diagonal.
pub struct Linear {
    pub m: usize,
    pub n: usize,
    pub j: Vec<f64>,
    pub f: Vec<f64>,
    pub d: Vec<f64>,
    pub diag: Vec<f64>,
    pub blocks: Vec<Vec<usize>>,
    pub global: Vec<usize>,
}

/// Block sizes in `bmin..=bmax`, `ng` global columns, rows per block `b + extra` (`extra` random up to `2 b + 3`).
pub fn linear(seed: u64, nb: usize, bmin: usize, bmax: usize, ng: usize, special: Special) -> Linear {
    let mut r = Rng(seed);
    let sizes: Vec<usize> = (0..nb).map(|_| r.int(bmin, bmax)).collect();
    let nl: usize = sizes.iter().sum();
    let n = nl + ng;
    let mut perm: Vec<usize> = (0..n).collect();
    r.shuffle(&mut perm);
    let mut blocks = Vec::new();
    let mut k = 0;
    for &b in &sizes {
        blocks.push(perm[k..k + b].to_vec());
        k += b;
    }
    let global: Vec<usize> = perm[nl..].to_vec();
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
    for (bi, cols) in blocks.iter().enumerate() {
        let b = cols.len();
        let nr = b + r.int(0, 2 * b + 3);
        // block entries: random, optionally graded for the ill-conditioned block
        let grade: Vec<f64> = match special {
            Special::IllConditioned(c) if bi == 0 && b > 1 => (0..b).map(|q| c.powf(-(q as f64) / (b - 1) as f64)).collect(),
            _ => vec![1.0; b],
        };
        // a random orthogonal-ish mixing for the ill-conditioned block: entries = Σ_q x_rq grade_q y_qc
        let ymix: Vec<f64> = (0..b * b).map(|_| r.s()).collect();
        for _ in 0..nr {
            let mut row = Vec::new();
            let xr: Vec<f64> = (0..b).map(|_| r.s()).collect();
            for (ci, &c) in cols.iter().enumerate() {
                let v = if matches!(special, Special::IllConditioned(_)) && bi == 0 {
                    (0..b).map(|q| xr[q] * grade[q] * ymix[q * b + ci]).sum::<f64>()
                } else if r.u() < 0.8 {
                    xr[ci]
                } else {
                    0.0
                };
                row.push((c, v));
            }
            if special == Special::RankDeficient && bi == 0 && b > 1 {
                let v0 = row[0].1;
                row[1].1 = v0;
            }
            for &g in &global {
                if r.u() < 0.5 {
                    row.push((g, 0.3 * r.s()));
                }
            }
            rows.push(row);
        }
    }
    // global-only rows
    for _ in 0..r.int(0, ng + 2) {
        let row: Vec<(usize, f64)> = global.iter().map(|&g| (g, r.s())).collect();
        rows.push(row);
    }
    // a few zero rows
    for _ in 0..r.int(0, 2) {
        rows.push(Vec::new());
    }
    if special == Special::ZeroRows {
        // the first block's first column reaches no residual: make it a block of its own by removing it everywhere
        let c = blocks[0][0];
        for row in &mut rows {
            row.retain(|&(cc, _)| cc != c);
        }
    }
    r.shuffle(&mut rows);
    let m = rows.len();
    let mut j = vec![0.0; m * n];
    for (i, row) in rows.iter().enumerate() {
        for &(c, v) in row {
            j[i * n + c] = v;
        }
    }
    let f: Vec<f64> = (0..m).map(|_| r.s()).collect();
    let d: Vec<f64> = (0..n).map(|_| 0.5 + r.u()).collect();
    let mut diag: Vec<f64> = (0..n).map(|_| if r.u() < 0.3 { 0.0 } else { 0.5 * r.u() }).collect();
    if special == Special::RankDeficient {
        for &c in &blocks[0] {
            diag[c] = 0.0;
        }
    }
    Linear { m, n, j, f, d, diag, blocks, global }
}

/// An invented nonlinear least-squares problem with a block-angular Jacobian: per site `i` (local parameters
/// `θ_i`, `b_i` of them) and the global parameters `φ` (each site touches a random subset), residuals
/// `r_ik = exp(0.3 (u_ik · θ_i + v_ik · φ_i)) + 0.1 (u_ik · θ_i)² - y_ik`, plus one prior row per parameter
/// `(x_j - μ_j) / s_j` (so `m >= n`).
pub struct Sites {
    pub m: usize,
    pub n: usize,
    rows: Vec<SiteRow>,
    mu: Vec<f64>,
    sd: Vec<f64>,
    pub x_true: Vec<f64>,
    pub blocks: Vec<Vec<usize>>,
    pub global: Vec<usize>,
}

struct SiteRow {
    local: Vec<(usize, f64)>,
    glob: Vec<(usize, f64)>,
    y: f64,
}

impl Sites {
    pub fn new(seed: u64, nb: usize, bmin: usize, bmax: usize, ng: usize, rows_per_param: usize) -> Sites {
        let mut r = Rng(seed);
        let sizes: Vec<usize> = (0..nb).map(|_| r.int(bmin, bmax)).collect();
        let nl: usize = sizes.iter().sum();
        let n = nl + ng;
        let mut perm: Vec<usize> = (0..n).collect();
        r.shuffle(&mut perm);
        let mut blocks = Vec::new();
        let mut k = 0;
        for &b in &sizes {
            blocks.push(perm[k..k + b].to_vec());
            k += b;
        }
        let global: Vec<usize> = perm[nl..].to_vec();
        let x_true: Vec<f64> = (0..n).map(|_| r.s()).collect();
        let mut rows = Vec::new();
        for cols in &blocks {
            let touched: Vec<usize> = global.iter().copied().filter(|_| r.u() < 0.6).collect();
            for _ in 0..rows_per_param * cols.len() {
                let local: Vec<(usize, f64)> = cols.iter().map(|&c| (c, r.s())).collect();
                let glob: Vec<(usize, f64)> = touched.iter().map(|&g| (g, 0.5 * r.s())).collect();
                rows.push(SiteRow { local, glob, y: 0.0 });
            }
        }
        r.shuffle(&mut rows);
        let mut s = Sites { m: rows.len() + n, n, rows, mu: vec![0.0; n], sd: vec![0.0; n], x_true, blocks, global };
        for j in 0..n {
            s.mu[j] = s.x_true[j] + 0.3 * r.s();
            s.sd[j] = 2.0 + 3.0 * r.u();
        }
        let xt = s.x_true.clone();
        for i in 0..s.rows.len() {
            let (v, _) = s.row_value(i, &xt);
            s.rows[i].y = v + 0.01 * r.s();
        }
        s
    }

    fn row_value(&self, i: usize, x: &[f64]) -> (f64, f64) {
        let row = &self.rows[i];
        let a: f64 = row.local.iter().map(|&(c, u)| u * x[c]).sum();
        let b: f64 = row.glob.iter().map(|&(c, v)| v * x[c]).sum();
        let e = (0.3 * (a + b)).exp();
        (e + 0.1 * a * a, e)
    }
}

impl pkt_trf::Problem for Sites {
    fn m(&self) -> usize {
        self.m
    }
    fn n(&self) -> usize {
        self.n
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        for i in 0..self.rows.len() {
            r[i] = self.row_value(i, x).0 - self.rows[i].y;
        }
        let k = self.rows.len();
        for j in 0..self.n {
            r[k + j] = (x[j] - self.mu[j]) / self.sd[j];
        }
        true
    }
    fn jacobian(&mut self, x: &[f64], jac: &mut [f64]) -> bool {
        let n = self.n;
        jac.iter_mut().for_each(|v| *v = 0.0);
        for i in 0..self.rows.len() {
            let row = &self.rows[i];
            let a: f64 = row.local.iter().map(|&(c, u)| u * x[c]).sum();
            let b: f64 = row.glob.iter().map(|&(c, v)| v * x[c]).sum();
            let e = (0.3 * (a + b)).exp();
            for &(c, u) in &row.local {
                jac[i * n + c] = 0.3 * e * u + 0.2 * a * u;
            }
            for &(c, v) in &row.glob {
                jac[i * n + c] = 0.3 * e * v;
            }
        }
        let k = self.rows.len();
        for j in 0..n {
            jac[(k + j) * n + j] = 1.0 / self.sd[j];
        }
        true
    }
}

pub fn rel(a: &[f64], b: &[f64]) -> f64 {
    let d: f64 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
    let s: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    d / s.max(f64::MIN_POSITIVE)
}
