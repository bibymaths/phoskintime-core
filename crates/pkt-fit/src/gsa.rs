//! Global sensitivity analysis: designs on the unit cube and the estimators of their indices, as SALib defines
//! them and sbmlsim-core implements them (`sbmlsim_core.sensitivity`):
//!
//! - [`sobol_sequence`]: the Sobol' sequence of SciPy (`scipy.stats.qmc.Sobol(d, bits=30)`), bit for bit without
//!   scrambling; scrambled the way SciPy scrambles it (a random lower-triangular linear matrix per dimension and a
//!   digital shift), from this crate's own random stream;
//! - [`saltelli`] and [`sobol_indices`]: the design of `SALib.sample.sobol.sample` and the first-order, total and
//!   second-order Sobol indices of `SALib.analyze.sobol` (outputs centred and scaled per element, bootstrap
//!   intervals over resamples of the base points);
//! - [`morris_sample`] and [`morris_effects`]: the trajectories of `SALib.sample.morris.sample` and the elementary
//!   effects, `mu`, `mu_star`, `sigma` and the bootstrap interval of `mu_star` of `SALib.analyze.morris`.
//!
//! A design is a matrix of a row per point and a column per parameter on `[0, 1]`; the caller maps it through its
//! parameters' ranges (on the parameter scale) and simulates it, e.g. with [`pkt_sim::solver::Compiled::scan`]. An
//! estimator takes the values as a row per point and a column per element (a time point of an observable, a
//! pooled reduction), row-major, and estimates every element in one pass. Resamples are drawn from a seed by this
//! crate's generator (not numpy's, nor sbmlsim-core's), or given explicitly, which is how the estimators are
//! checked against sbmlsim-core.
//!
//! Origins: the designs and estimators are SALib's (MIT), reimplemented from its definitions; sbmlsim-core 0.99.0
//! (MIT) has the same in Rust and serves as the test reference (none of its code is used). The sequence's
//! direction-number recurrence is adapted from SciPy (BSD-3-Clause, `LICENSE-SciPy`). See `docs/LICENCES.md`.

use crate::rng::SplitMix;
use pkt_model::error::CoreError;

/// Bits of the Sobol' sequence (SciPy's default): at most `2^30` points.
pub const SOBOL_BITS: usize = 30;
/// Dimensions of the Sobol' sequence (the table of direction numbers kept here).
pub const SOBOL_MAX_DIM: usize = 2048;

/// The largest design or resample set built here (entries): larger requests are refused, not allocated.
pub const MAX_ENTRIES: usize = 1 << 28;

fn entries(parts: &[usize]) -> Result<usize, CoreError> {
    parts
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .filter(|&n| n <= MAX_ENTRIES)
        .ok_or_else(|| CoreError::Input(format!("a design or resample set of more than {MAX_ENTRIES} entries")))
}

static DIRECTIONS: &[u8] = include_bytes!("sobol_directions.bin");

fn direction(d: usize, k: usize) -> u32 {
    let at = (d * 19 + k) * 4;
    u32::from_le_bytes([DIRECTIONS[at], DIRECTIONS[at + 1], DIRECTIONS[at + 2], DIRECTIONS[at + 3]])
}

// Adapted from SciPy 1.18.1 (BSD-3-Clause) scipy/stats/_sobol.pyx:_initialize_v (see LICENSE-SciPy).
/// The direction numbers `v[d][j]` (`SOBOL_BITS` per dimension, scaled to the top bit), SciPy's `_initialize_v`.
fn direction_numbers(dim: usize) -> Vec<[u32; SOBOL_BITS]> {
    let mut v = vec![[0u32; SOBOL_BITS]; dim];
    if dim > 0 {
        v[0] = [1; SOBOL_BITS];
    }
    for (d, row) in v.iter_mut().enumerate().skip(1) {
        let p = direction(d, 0);
        let m = (32 - p.leading_zeros() - 1) as usize;
        for (j, r) in row.iter_mut().enumerate().take(m) {
            *r = direction(d, 1 + j);
        }
        for j in m..SOBOL_BITS {
            let mut newv = row[j - m];
            let mut pow2 = 1u32;
            for k in 0..m {
                pow2 <<= 1;
                if (p >> (m - 1 - k)) & 1 == 1 {
                    newv ^= pow2 * row[j - k - 1];
                }
            }
            row[j] = newv;
        }
    }
    for row in v.iter_mut() {
        for (j, r) in row.iter_mut().enumerate() {
            *r <<= SOBOL_BITS - 1 - j;
        }
    }
    v
}

/// Points `skip .. skip + n` of the Sobol' sequence of `d` dimensions (a row per point, row-major `n × d`).
/// `seed`: `None` is SciPy's sequence bit for bit (the first point is the origin); `Some(s)` scrambles it with a
/// random linear matrix per dimension and a digital shift drawn from `s`, which keeps the net property (every
/// dyadic interval of a dimension holds its share of the first `2^m` points).
pub fn sobol_sequence(d: usize, n: usize, seed: Option<u64>, skip: usize) -> Result<Vec<f64>, CoreError> {
    if d == 0 || d > SOBOL_MAX_DIM {
        return Err(CoreError::Input(format!("a Sobol' sequence of 1 to {SOBOL_MAX_DIM} dimensions, not {d}")));
    }
    if n == 0 || skip.checked_add(n).is_none_or(|e| e > 1 << SOBOL_BITS) {
        return Err(CoreError::Input(format!("1 to 2^{SOBOL_BITS} points of a Sobol' sequence (skip included)")));
    }
    entries(&[n, d])?;
    let mut v = direction_numbers(d);
    let mut quasi = vec![0u32; d];
    if let Some(s) = seed {
        let mut rng = SplitMix::new(s, [0x736f_626f, d as u64, 0, 0]);
        let mut bit = || rng.next() >> 63 == 1;
        for (dd, row) in v.iter_mut().enumerate() {
            // L: lower triangular with a unit diagonal over the digits (digit 0 is the top bit); v_j <- L v_j
            let mut l = [[false; SOBOL_BITS]; SOBOL_BITS];
            for (a, la) in l.iter_mut().enumerate() {
                for lab in la.iter_mut().take(a) {
                    *lab = bit();
                }
                la[a] = true;
            }
            for r in row.iter_mut() {
                let digit = |x: u32, k: usize| (x >> (SOBOL_BITS - 1 - k)) & 1 == 1;
                let mut out = 0u32;
                for (a, la) in l.iter().enumerate() {
                    let mut acc = false;
                    for (b, &lab) in la.iter().enumerate().take(a + 1) {
                        acc ^= lab && digit(*r, b);
                    }
                    if acc {
                        out |= 1 << (SOBOL_BITS - 1 - a);
                    }
                }
                *r = out;
            }
            let mut shift = 0u32;
            for k in 0..SOBOL_BITS {
                if bit() {
                    shift |= 1 << k;
                }
            }
            quasi[dd] = shift;
        }
    }
    let scale = 1.0 / (1u64 << SOBOL_BITS) as f64;
    // point i = point(i − 1) ^ v[ctz(i)] (Gray-code order); point 0 is the shift
    let advance = |quasi: &mut [u32], i: usize| {
        let c = (i as u32).trailing_zeros() as usize;
        for (q, vd) in quasi.iter_mut().zip(&v) {
            *q ^= vd[c];
        }
    };
    // jump to point `skip`: the shift ^ v[b] over the set bits b of its Gray code
    let gray = skip ^ (skip >> 1);
    for b in 0..SOBOL_BITS {
        if (gray >> b) & 1 == 1 {
            for (q, vd) in quasi.iter_mut().zip(&v) {
                *q ^= vd[b];
            }
        }
    }
    let mut out = Vec::with_capacity(n * d);
    for i in skip..skip + n {
        if i > skip {
            advance(&mut quasi, i);
        }
        out.extend(quasi.iter().map(|&q| q as f64 * scale));
    }
    Ok(out)
}

/// The design of `SALib.sample.sobol.sample` for `d` parameters on the Sobol' sequence of `2d` dimensions: per base
/// point `A`, then `AB_1 .. AB_d` (`A` with column j from `B`), with `second_order` `BA_1 .. BA_d`, then `B`:
/// `n (d + 2)` rows, `n (2d + 2)` with the second order (row-major, `d` columns).
pub fn saltelli(d: usize, n: usize, seed: Option<u64>, second_order: bool, skip: usize) -> Result<Vec<f64>, CoreError> {
    if d == 0 || 2 * d > SOBOL_MAX_DIM {
        return Err(CoreError::Input(format!("a Saltelli design of 1 to {} parameters, not {d}", SOBOL_MAX_DIM / 2)));
    }
    let step = if second_order { 2 * d + 2 } else { d + 2 };
    entries(&[n, step, d])?;
    let base = sobol_sequence(2 * d, n, seed, skip)?;
    let mut out = Vec::with_capacity(n * step * d);
    for i in 0..n {
        let a = &base[i * 2 * d..i * 2 * d + d];
        let b = &base[i * 2 * d + d..(i + 1) * 2 * d];
        out.extend_from_slice(a);
        for k in 0..d {
            out.extend((0..d).map(|j| if j == k { b[j] } else { a[j] }));
        }
        if second_order {
            for k in 0..d {
                out.extend((0..d).map(|j| if j == k { a[j] } else { b[j] }));
            }
        }
        out.extend_from_slice(b);
    }
    Ok(out)
}

/// The step of the grid of a Morris design on `[0, 1]`: `levels / (2 (levels − 1))`.
pub fn morris_delta(levels: usize) -> f64 {
    levels as f64 / (2.0 * (levels as f64 - 1.0))
}

/// The design of `SALib.sample.morris.sample`: `trajectories` trajectories of `d + 1` points each on the grid of
/// `levels` levels in `[0, 1]` (row-major, `d` columns). An odd number of levels is refused (its steps leave the
/// grid; SALib warns and sbmlsim-core accepts it); [`morris_effects`] takes any. A trajectory starts at a random point of the grid
/// `{0, .., 1 − Δ}` and moves every parameter once, in a random order, by `±Δ`.
pub fn morris_sample(d: usize, trajectories: usize, levels: usize, seed: u64) -> Result<Vec<f64>, CoreError> {
    if d == 0 || trajectories == 0 || levels < 2 || !levels.is_multiple_of(2) {
        return Err(CoreError::Input(format!(
            "a Morris design needs parameters, trajectories and an even number of levels (at least 2); got d {d}, \
             {trajectories} trajectories, {levels} levels"
        )));
    }
    entries(&[trajectories, d + 1, d])?;
    let delta = morris_delta(levels);
    let mut rng = SplitMix::new(seed, [0x6d6f_7272, d as u64, levels as u64, 0]);
    let starts = levels / 2;
    let start_grid: Vec<f64> =
        (0..starts).map(|k| if starts == 1 { 0.0 } else { k as f64 * (1.0 - delta) / (starts - 1) as f64 }).collect();
    let mut out = Vec::with_capacity(trajectories * (d + 1) * d);
    for _ in 0..trajectories {
        let x_star: Vec<f64> = (0..d).map(|_| start_grid[(rng.next() % starts as u64) as usize]).collect();
        let dir: Vec<f64> = (0..d).map(|_| if rng.next() >> 63 == 1 { 1.0 } else { -1.0 }).collect();
        let mut order: Vec<usize> = (0..d).collect();
        for i in (1..d).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        // B* = x* + Δ/2 ((2B − J) D* + J) P*: a parameter is at x* + Δ(1 − d)/2 before its step, x* + Δ(1 + d)/2 after
        let mut moved = vec![false; d];
        for row in 0..=d {
            if row > 0 {
                moved[order[row - 1]] = true;
            }
            out.extend((0..d).map(|j| {
                let s = if moved[j] { 1.0 } else { -1.0 };
                x_star[j] + 0.5 * delta * (s * dir[j] + 1.0)
            }));
        }
    }
    Ok(out)
}

/// Indices per parameter and element, row-major `d × elements` (S2: `d × d × elements`, NaN below the diagonal).
#[derive(Debug, Clone)]
pub struct SobolIndices {
    /// first-order indices
    pub s1: Vec<f64>,
    /// half-widths of the confidence intervals of `s1`
    pub s1_conf: Vec<f64>,
    /// total-order indices
    pub st: Vec<f64>,
    /// half-widths of the confidence intervals of `st`
    pub st_conf: Vec<f64>,
    /// second-order indices of the pairs above the diagonal; None without the second order
    pub s2: Option<Vec<f64>>,
    /// half-widths of the confidence intervals of `s2`
    pub s2_conf: Option<Vec<f64>>,
}

/// Resamples of a bootstrap: drawn (`Seed(seed, count)`) or given.
#[derive(Debug, Clone)]
pub enum Resamples<'a> {
    /// `(seed, count)`: draw `count` resamples from `seed`
    Seed(u64, usize),
    /// Sobol: `resamples × n` indices of base points; Morris: `d × resamples × trajectories` indices of
    /// trajectories (row-major)
    Given(&'a [usize], usize),
}

fn conf_z(conf_level: f64) -> Result<f64, CoreError> {
    if !(conf_level > 0.0 && conf_level < 1.0) {
        return Err(CoreError::Input(format!("a confidence level in (0, 1), not {conf_level}")));
    }
    Ok(crate::bands::normal_quantile(0.5 + 0.5 * conf_level))
}

fn std_ddof1(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (n - 1.0)).sqrt()
}

/// The Sobol indices of the values `y` (`points × elements`, row-major) of a [`saltelli`] design of `d`
/// parameters: per element the values are centred and divided by their standard deviation (an element without
/// spread keeps zero indices, as does every sample or resample whose pooled A and B have a variance ≤ machine
/// epsilon; an element with a value that is not finite gets NaN indices, where sbmlsim-core reports 0), `S1_j = mean(B (AB_j − A)) / var`, `ST_j = ½ mean((A − AB_j)²) / var`, `S2_jk =
/// mean(BA_j AB_k − A B) / var − S1_j − S1_k` (var of the pooled A and B); each interval is `z(conf_level)` times
/// the standard deviation (ddof 1) of the estimator over the resamples of the base points.
pub fn sobol_indices(
    y: &[f64],
    elements: usize,
    d: usize,
    second_order: bool,
    conf_level: f64,
    resamples: Resamples,
) -> Result<SobolIndices, CoreError> {
    let z = conf_z(conf_level)?;
    let step = if second_order { 2 * d + 2 } else { d + 2 };
    if d == 0 || elements == 0 || !y.len().is_multiple_of(elements * step) || y.is_empty() {
        return Err(CoreError::Input(format!(
            "{} values are not a Saltelli matrix of {d} parameters ({step} rows per base point) × {elements} elements",
            y.len()
        )));
    }
    let n = y.len() / (elements * step);
    let (rs, nres) = match resamples {
        Resamples::Seed(_, 0) | Resamples::Given(_, 0) => {
            return Err(CoreError::Input("at least one resample".into()));
        }
        Resamples::Seed(seed, k) => {
            entries(&[k, n])?;
            let mut rng = SplitMix::new(seed, [0x626f_6f74, n as u64, 0, 0]);
            ((0..k * n).map(|_| (rng.next() % n as u64) as usize).collect::<Vec<_>>(), k)
        }
        Resamples::Given(r, k) => {
            if Some(r.len()) != k.checked_mul(n) || r.iter().any(|&i| i >= n) {
                return Err(CoreError::Input(format!("resamples must be {k} × {n} indices below {n}")));
            }
            (r.to_vec(), k)
        }
    };
    let mut out = SobolIndices {
        s1: vec![0.0; d * elements],
        s1_conf: vec![0.0; d * elements],
        st: vec![0.0; d * elements],
        st_conf: vec![0.0; d * elements],
        s2: second_order.then(|| vec![f64::NAN; d * d * elements]),
        s2_conf: second_order.then(|| vec![f64::NAN; d * d * elements]),
    };
    let mut col = vec![0.0; n * step];
    for e in 0..elements {
        for (r, c) in col.iter_mut().enumerate() {
            *c = y[r * elements + e];
        }
        if col.iter().any(|v| !v.is_finite()) {
            // a failed point: no index (sbmlsim-core reports 0 for such an element)
            for j in 0..d {
                let at = j * elements + e;
                out.s1[at] = f64::NAN;
                out.s1_conf[at] = f64::NAN;
                out.st[at] = f64::NAN;
                out.st_conf[at] = f64::NAN;
            }
            continue;
        }
        let m = col.iter().sum::<f64>() / col.len() as f64;
        let sd = (col.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / col.len() as f64).sqrt();
        if sd > 0.0 {
            for c in col.iter_mut() {
                *c = (*c - m) / sd;
            }
        } else {
            for c in col.iter_mut() {
                *c -= m;
            }
        }
        let a = |i: usize| col[i * step];
        let b = |i: usize| col[i * step + step - 1];
        let ab = |i: usize, j: usize| col[i * step + 1 + j];
        let ba = |i: usize, j: usize| col[i * step + 1 + d + j];
        // var (ddof 0) of the pooled A and B over the base points `idx`
        let pooled_var = |idx: &[usize]| {
            let c = 2.0 * idx.len() as f64;
            let mean = idx.iter().map(|&i| a(i) + b(i)).sum::<f64>() / c;
            idx.iter().map(|&i| (a(i) - mean).powi(2) + (b(i) - mean).powi(2)).sum::<f64>() / c
        };
        let all: Vec<usize> = (0..n).collect();
        // a sample (or resample) whose pooled A and B have no variance (≤ machine epsilon, of the scaled values)
        // has zero indices, as the guard of SALib (MIT) `analyze/sobol.py`, which sbmlsim-core's behaves like
        let s1_of = |idx: &[usize], j: usize, v: f64| {
            if v <= f64::EPSILON {
                return 0.0;
            }
            idx.iter().map(|&i| b(i) * (ab(i, j) - a(i))).sum::<f64>() / idx.len() as f64 / v
        };
        let st_of = |idx: &[usize], j: usize, v: f64| {
            if v <= f64::EPSILON {
                return 0.0;
            }
            0.5 * idx.iter().map(|&i| (a(i) - ab(i, j)).powi(2)).sum::<f64>() / idx.len() as f64 / v
        };
        let s2_of = |idx: &[usize], j: usize, k: usize, v: f64| {
            if v <= f64::EPSILON {
                return 0.0;
            }
            idx.iter().map(|&i| ba(i, j) * ab(i, k) - a(i) * b(i)).sum::<f64>() / idx.len() as f64 / v
                - s1_of(idx, j, v)
                - s1_of(idx, k, v)
        };
        let v_all = pooled_var(&all);
        let res: Vec<&[usize]> = (0..nres).map(|r| &rs[r * n..(r + 1) * n]).collect();
        let v_res: Vec<f64> = res.iter().map(|r| pooled_var(r)).collect();
        for j in 0..d {
            let at = j * elements + e;
            out.s1[at] = s1_of(&all, j, v_all);
            out.st[at] = st_of(&all, j, v_all);
            let b1: Vec<f64> = res.iter().zip(&v_res).map(|(r, &v)| s1_of(r, j, v)).collect();
            let bt: Vec<f64> = res.iter().zip(&v_res).map(|(r, &v)| st_of(r, j, v)).collect();
            out.s1_conf[at] = z * std_ddof1(&b1);
            out.st_conf[at] = z * std_ddof1(&bt);
        }
        if let (Some(s2), Some(s2c)) = (out.s2.as_mut(), out.s2_conf.as_mut()) {
            for j in 0..d {
                for k in j + 1..d {
                    let at = (j * d + k) * elements + e;
                    s2[at] = s2_of(&all, j, k, v_all);
                    let bs: Vec<f64> = res.iter().zip(&v_res).map(|(r, &v)| s2_of(r, j, k, v)).collect();
                    s2c[at] = z * std_ddof1(&bs);
                }
            }
        }
    }
    Ok(out)
}

/// Elementary-effect statistics per parameter and element, row-major `d × elements`.
#[derive(Debug, Clone)]
pub struct MorrisEffects {
    /// mean elementary effect
    pub mu: Vec<f64>,
    /// mean magnitude of the elementary effects
    pub mu_star: Vec<f64>,
    /// standard deviation (ddof 1) of the elementary effects
    pub sigma: Vec<f64>,
    /// half-width of the confidence interval of `mu_star`
    pub mu_star_conf: Vec<f64>,
}

/// The elementary effects of the values `y` (`points × elements`, row-major) of the trajectories `cube`
/// (`points × d`, row-major) of a Morris design of `levels` levels: on every step the one parameter that moves, its
/// effect `sign(step) (y_after − y_before) / Δ`; `mu`, `mu_star` (mean of the magnitudes), `sigma` (ddof 1) over the
/// trajectories, the interval of `mu_star` over resamples of the trajectories (per parameter). Errors: points that
/// are no trajectories of `d + 1` points with one parameter moving per step.
pub fn morris_effects(
    cube: &[f64],
    d: usize,
    y: &[f64],
    elements: usize,
    levels: usize,
    conf_level: f64,
    resamples: Resamples,
) -> Result<MorrisEffects, CoreError> {
    let z = conf_z(conf_level)?;
    if d == 0 || !cube.len().is_multiple_of(d * (d + 1)) || cube.is_empty() || levels < 2 {
        return Err(CoreError::Input(format!("{} values are not trajectories of {} points of {d} parameters", cube.len(), d + 1)));
    }
    let nt = cube.len() / (d * (d + 1));
    if elements == 0 || y.len() != nt * (d + 1) * elements {
        return Err(CoreError::Input(format!("{} values for {} points × {elements} elements", y.len(), nt * (d + 1))));
    }
    let delta = morris_delta(levels);
    // per trajectory and step: (parameter, sign)
    let mut moves = vec![(0usize, 0.0f64); nt * d];
    for t in 0..nt {
        let mut seen = vec![false; d];
        for s in 0..d {
            let r0 = (t * (d + 1) + s) * d;
            let r1 = r0 + d;
            let changed: Vec<usize> = (0..d).filter(|&j| cube[r1 + j] != cube[r0 + j]).collect();
            if changed.len() != 1 || seen[changed[0]] {
                return Err(CoreError::Input(if changed.len() == 1 {
                    format!("trajectory {t}, step {s}: parameter {} moves a second time", changed[0])
                } else {
                    format!("trajectory {t}, step {s}: {} parameters move (one expected)", changed.len())
                }));
            }
            let j = changed[0];
            seen[j] = true;
            moves[t * d + s] = (j, (cube[r1 + j] - cube[r0 + j]).signum());
        }
    }
    let (rs, nres) = match resamples {
        Resamples::Seed(_, 0) | Resamples::Given(_, 0) => {
            return Err(CoreError::Input("at least one resample".into()));
        }
        Resamples::Seed(seed, k) => {
            entries(&[d, k, nt])?;
            let mut rng = SplitMix::new(seed, [0x6d6f_6f74, nt as u64, 0, 0]);
            ((0..d * k * nt).map(|_| (rng.next() % nt as u64) as usize).collect::<Vec<_>>(), k)
        }
        Resamples::Given(r, k) => {
            if Some(r.len()) != d.checked_mul(k).and_then(|x| x.checked_mul(nt)) || r.iter().any(|&i| i >= nt) {
                return Err(CoreError::Input(format!("resamples must be {d} × {k} × {nt} indices below {nt}")));
            }
            (r.to_vec(), k)
        }
    };
    let mut out = MorrisEffects {
        mu: vec![0.0; d * elements],
        mu_star: vec![0.0; d * elements],
        sigma: vec![0.0; d * elements],
        mu_star_conf: vec![0.0; d * elements],
    };
    let mut ee = vec![0.0; d * nt]; // [parameter][trajectory]
    for e in 0..elements {
        for t in 0..nt {
            for s in 0..d {
                let (j, sign) = moves[t * d + s];
                let y0 = y[(t * (d + 1) + s) * elements + e];
                let y1 = y[(t * (d + 1) + s + 1) * elements + e];
                ee[j * nt + t] = sign * (y1 - y0) / delta;
            }
        }
        for j in 0..d {
            let row = &ee[j * nt..(j + 1) * nt];
            let at = j * elements + e;
            out.mu[at] = row.iter().sum::<f64>() / nt as f64;
            out.mu_star[at] = row.iter().map(|v| v.abs()).sum::<f64>() / nt as f64;
            out.sigma[at] = std_ddof1(row);
            let ms: Vec<f64> = (0..nres)
                .map(|r| {
                    let idx = &rs[(j * nres + r) * nt..(j * nres + r + 1) * nt];
                    idx.iter().map(|&i| row[i].abs()).sum::<f64>() / nt as f64
                })
                .collect();
            out.mu_star_conf[at] = z * std_ddof1(&ms);
        }
    }
    Ok(out)
}

/// The points of a design on `[0, 1]^d` (`cube`, row-major) mapped linearly onto the box `[lo, hi]` (one row per
/// point): on the parameter scale, a box of ln or log10 values is a log-uniform range of the values.
pub fn unit_to_box(cube: &[f64], lo: &[f64], hi: &[f64]) -> Result<Vec<Vec<f64>>, CoreError> {
    let d = lo.len();
    if d == 0 || hi.len() != d || !cube.len().is_multiple_of(d) {
        return Err(CoreError::Input(format!("{} values are no points of the {d} dimensions of the box", cube.len())));
    }
    if (0..d).any(|j| !(lo[j].is_finite() && hi[j].is_finite() && lo[j] <= hi[j])) {
        return Err(CoreError::Input("a box needs finite bounds, lower ≤ upper".into()));
    }
    Ok(cube.chunks(d).map(|p| (0..d).map(|j| lo[j] + p[j] * (hi[j] - lo[j])).collect()).collect())
}
