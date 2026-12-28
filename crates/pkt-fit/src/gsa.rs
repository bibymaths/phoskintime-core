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
//!   effects, `mu`, `mu_star`, `sigma` and the bootstrap interval of `mu_star` of `SALib.analyze.morris`;
//!   [`morris_select`] is its local optimisation; [`saltelli_grouped`], [`morris_sample_grouped`] and
//!   [`morris_effects_grouped`] take parameter groups;
//! - [`fast_sample`] and [`fast_indices`] (extended FAST, `SALib.sample.fast_sampler` / `analyze.fast`), [`lhs`]
//!   and [`random`].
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

/// Parameter groups: `groups[j]` is the group of parameter j; group ids are `0..g`, each used. Returns `g`.
pub fn group_count(groups: &[usize]) -> Result<usize, CoreError> {
    let g = groups.iter().max().map_or(0, |&m| m.saturating_add(1));
    if g == 0 || g > groups.len() || (0..g).any(|k| !groups.contains(&k)) {
        return Err(CoreError::Input("groups must be the ids 0..g, each used by at least one parameter".into()));
    }
    Ok(g)
}

/// The design of `SALib.sample.sobol.sample` for `d` parameters on the Sobol' sequence of `2d` dimensions: per base
/// point `A`, then `AB_1 .. AB_d` (`A` with column j from `B`), with `second_order` `BA_1 .. BA_d`, then `B`:
/// `n (d + 2)` rows, `n (2d + 2)` with the second order (row-major, `d` columns).
pub fn saltelli(d: usize, n: usize, seed: Option<u64>, second_order: bool, skip: usize) -> Result<Vec<f64>, CoreError> {
    check_saltelli_dim(d)?;
    saltelli_grouped(&(0..d).collect::<Vec<_>>(), n, seed, second_order, skip)
}

fn check_saltelli_dim(d: usize) -> Result<(), CoreError> {
    if d == 0 || 2 * d > SOBOL_MAX_DIM {
        return Err(CoreError::Input(format!("a Saltelli design of 1 to {} parameters, not {d}", SOBOL_MAX_DIM / 2)));
    }
    Ok(())
}

/// [`saltelli`] with parameter groups ([`group_count`]): `AB_k` takes every column of group k from `B`, so a base
/// point has `g + 2` rows (`2g + 2` with the second order), and the indices are those of the groups.
pub fn saltelli_grouped(
    groups: &[usize],
    n: usize,
    seed: Option<u64>,
    second_order: bool,
    skip: usize,
) -> Result<Vec<f64>, CoreError> {
    let d = groups.len();
    check_saltelli_dim(d)?;
    let g = group_count(groups)?;
    let step = if second_order { 2 * g + 2 } else { g + 2 };
    entries(&[n, step, d])?;
    let base = sobol_sequence(2 * d, n, seed, skip)?;
    let mut out = Vec::with_capacity(n * step * d);
    for i in 0..n {
        let a = &base[i * 2 * d..i * 2 * d + d];
        let b = &base[i * 2 * d + d..(i + 1) * 2 * d];
        out.extend_from_slice(a);
        for k in 0..g {
            out.extend((0..d).map(|j| if groups[j] == k { b[j] } else { a[j] }));
        }
        if second_order {
            for k in 0..g {
                out.extend((0..d).map(|j| if groups[j] == k { a[j] } else { b[j] }));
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
    // sizes checked before anything of length d is made
    entries(&[trajectories.max(1), d.saturating_add(1), d])?;
    morris_sample_grouped(&(0..d).collect::<Vec<_>>(), trajectories, levels, seed)
}

/// [`morris_sample`] with parameter groups ([`group_count`]): `g + 1` points per trajectory, a step moves every
/// parameter of one group, each by `±Δ` in its own direction.
pub fn morris_sample_grouped(groups: &[usize], trajectories: usize, levels: usize, seed: u64) -> Result<Vec<f64>, CoreError> {
    let d = groups.len();
    if d == 0 || trajectories == 0 || levels < 2 || !levels.is_multiple_of(2) {
        return Err(CoreError::Input(format!(
            "a Morris design needs parameters, trajectories and an even number of levels (at least 2); got d {d}, \
             {trajectories} trajectories, {levels} levels"
        )));
    }
    let g = group_count(groups)?;
    entries(&[trajectories, g + 1, d])?;
    let delta = morris_delta(levels);
    let mut rng = SplitMix::new(seed, [0x6d6f_7272, d as u64, levels as u64, 0]);
    let starts = levels / 2;
    let start_grid: Vec<f64> =
        (0..starts).map(|k| if starts == 1 { 0.0 } else { k as f64 * (1.0 - delta) / (starts - 1) as f64 }).collect();
    let mut out = Vec::with_capacity(trajectories * (g + 1) * d);
    for _ in 0..trajectories {
        let x_star: Vec<f64> = (0..d).map(|_| start_grid[(rng.next() % starts as u64) as usize]).collect();
        let dir: Vec<f64> = (0..d).map(|_| if rng.next() >> 63 == 1 { 1.0 } else { -1.0 }).collect();
        let mut order: Vec<usize> = (0..g).collect();
        for i in (1..g).rev() {
            let j = (rng.next() % (i as u64 + 1)) as usize;
            order.swap(i, j);
        }
        // B* = x* + Δ/2 ((2B − J) D* + J) P*: a parameter is at x* + Δ(1 − d)/2 before its step, x* + Δ(1 + d)/2 after
        let mut moved = vec![false; g];
        for row in 0..=g {
            if row > 0 {
                moved[order[row - 1]] = true;
            }
            out.extend((0..d).map(|j| {
                let s = if moved[groups[j]] { 1.0 } else { -1.0 };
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
    if d > cube.len() {
        return Err(CoreError::Input(format!("{} values are not trajectories of {d} parameters", cube.len())));
    }
    morris_effects_grouped(cube, &(0..d).collect::<Vec<_>>(), y, elements, levels, conf_level, resamples)
}

/// [`morris_effects`] with parameter groups (a [`morris_sample_grouped`] design): the effects are taken per
/// parameter (on a step of its group, with the sign of its own move), and a group's `mu`, `mu_star` and
/// `mu_star_conf` are the means over its parameters, `sigma` NaN for a group of more than one (SALib's rules).
/// Rows are groups (`g × elements`); given resamples stay per parameter (`d × resamples × trajectories`).
pub fn morris_effects_grouped(
    cube: &[f64],
    groups: &[usize],
    y: &[f64],
    elements: usize,
    levels: usize,
    conf_level: f64,
    resamples: Resamples,
) -> Result<MorrisEffects, CoreError> {
    let z = conf_z(conf_level)?;
    let d = groups.len();
    if d == 0 || cube.is_empty() || levels < 2 {
        return Err(CoreError::Input("a Morris analysis needs parameters, points and at least 2 levels".into()));
    }
    let g = group_count(groups)?;
    if !cube.len().is_multiple_of(d * (g + 1)) {
        return Err(CoreError::Input(format!("{} values are not trajectories of {} points of {d} parameters", cube.len(), g + 1)));
    }
    let nt = cube.len() / (d * (g + 1));
    if elements == 0 || y.len() != nt * (g + 1) * elements {
        return Err(CoreError::Input(format!("{} values for {} points × {elements} elements", y.len(), nt * (g + 1))));
    }
    let delta = morris_delta(levels);
    // per parameter and trajectory: (step it moves on, sign)
    let mut moves = vec![(0usize, 0.0f64); d * nt];
    let size: Vec<usize> = (0..g).map(|k| groups.iter().filter(|&&x| x == k).count()).collect();
    for t in 0..nt {
        let mut seen = vec![false; g];
        for s in 0..g {
            let r0 = (t * (g + 1) + s) * d;
            let r1 = r0 + d;
            let changed: Vec<usize> = (0..d).filter(|&j| cube[r1 + j] != cube[r0 + j]).collect();
            let k = changed.first().map_or(0, |&j| groups[j]);
            if changed.len() != size[k] || changed.iter().any(|&j| groups[j] != k) {
                return Err(CoreError::Input(format!(
                    "trajectory {t}, step {s}: {} parameters move (one expected, or one whole group)",
                    changed.len()
                )));
            }
            if seen[k] {
                return Err(CoreError::Input(format!("trajectory {t}, step {s}: group {k} moves a second time")));
            }
            seen[k] = true;
            for &j in &changed {
                moves[j * nt + t] = (s, (cube[r1 + j] - cube[r0 + j]).signum());
            }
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
        mu: vec![0.0; g * elements],
        mu_star: vec![0.0; g * elements],
        sigma: vec![0.0; g * elements],
        mu_star_conf: vec![0.0; g * elements],
    };
    let mut ee = vec![0.0; d * nt]; // [parameter][trajectory]
    for e in 0..elements {
        for j in 0..d {
            for t in 0..nt {
                let (s, sign) = moves[j * nt + t];
                let y0 = y[(t * (g + 1) + s) * elements + e];
                let y1 = y[(t * (g + 1) + s + 1) * elements + e];
                ee[j * nt + t] = sign * (y1 - y0) / delta;
            }
        }
        for j in 0..d {
            let row = &ee[j * nt..(j + 1) * nt];
            let k = groups[j];
            let at = k * elements + e;
            let w = size[k] as f64;
            out.mu[at] += row.iter().sum::<f64>() / nt as f64 / w;
            out.mu_star[at] += row.iter().map(|v| v.abs()).sum::<f64>() / nt as f64 / w;
            out.sigma[at] = if size[k] == 1 { std_ddof1(row) } else { f64::NAN };
            let ms: Vec<f64> = (0..nres)
                .map(|r| {
                    let idx = &rs[(j * nres + r) * nt..(j * nres + r + 1) * nt];
                    idx.iter().map(|&i| row[i].abs()).sum::<f64>() / nt as f64
                })
                .collect();
            out.mu_star_conf[at] += z * std_ddof1(&ms) / w;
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

/// The trajectories SALib's local optimisation (Ruano et al. 2012) keeps: of the `cube` (`points × d`, trajectories
/// of `points` rows each) the `k` (at least 2, fewer than there are) with a large summed pairwise distance, as
/// ascending indices. The distance of two trajectories is the sum of the Euclidean distances of all their point
/// pairs (single precision, as SALib); ties take the last of the equal candidates.
pub fn morris_select(cube: &[f64], d: usize, points: usize, k: usize) -> Result<Vec<usize>, CoreError> {
    let len = d.checked_mul(points).filter(|&l| l > 0);
    let Some(len) = len.filter(|&l| !cube.is_empty() && cube.len().is_multiple_of(l)) else {
        return Err(CoreError::Input(format!("{} values are not trajectories of {points} points of {d} parameters", cube.len())));
    };
    let n = cube.len() / len;
    if k < 2 || k >= n {
        return Err(CoreError::Input(format!("the trajectories kept must be at least 2 and fewer than the {n} given; got {k}")));
    }
    entries(&[n, n])?;
    let mut dist = vec![0.0f32; n * n];
    for a in 0..n {
        for b in a + 1..n {
            let (ta, tb) = (&cube[a * len..(a + 1) * len], &cube[b * len..(b + 1) * len]);
            let v = if ta == tb {
                0.0
            } else {
                ta.chunks(d)
                    .flat_map(|p| tb.chunks(d).map(move |q| p.iter().zip(q).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt()))
                    .sum::<f64>() as f32
            };
            dist[a * n + b] = v;
            dist[b * n + a] = v;
        }
    }
    let total = |idx: &[usize]| {
        let mut s = 0.0f64;
        for (i, &a) in idx.iter().enumerate() {
            for &b in &idx[i + 1..] {
                let v = f64::from(dist[a * n + b]);
                s += v * v;
            }
        }
        s.sqrt()
    };
    // the last of the largest
    let best = |sets: &[Vec<usize>]| {
        let mut at = (0, f64::NEG_INFINITY);
        for (i, set) in sets.iter().enumerate() {
            let v = total(set);
            if v >= at.1 {
                at = (i, v);
            }
        }
        sets[at.0].clone()
    };
    let mut finals = Vec::with_capacity(k - 1);
    for i in 1..k {
        let start: Vec<Vec<usize>> = (0..n)
            .map(|row| {
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| dist[row * n + a].total_cmp(&dist[row * n + b]));
                let mut set: Vec<usize> = order.iter().rev().take(i).copied().collect();
                set.push(row);
                set
            })
            .collect();
        let mut set = best(&start);
        for _ in 0..k - i - 1 {
            let next: Vec<Vec<usize>> = (0..n)
                .filter(|c| !set.contains(c))
                .map(|c| {
                    let mut s = set.clone();
                    s.push(c);
                    s
                })
                .collect();
            set = best(&next);
        }
        finals.push(set);
    }
    let mut out = best(&finals);
    out.sort_unstable();
    Ok(out)
}

/// A Latin hypercube of `n` points in `[0, 1)^d` (row-major): per parameter one uniform point in each of the `n`
/// strata, in a random order (`SALib.sample.latin`, from this crate's random stream).
pub fn lhs(d: usize, n: usize, seed: u64) -> Result<Vec<f64>, CoreError> {
    if d == 0 || n == 0 {
        return Err(CoreError::Input("a design needs parameters and points".into()));
    }
    entries(&[n, d])?;
    let mut rng = SplitMix::new(seed, [0x6c68_73, d as u64, n as u64, 0]);
    let mut out = vec![0.0; n * d];
    for j in 0..d {
        let mut col: Vec<f64> = (0..n).map(|i| (i as f64 + rng.uniform()) / n as f64).collect();
        for i in (1..n).rev() {
            col.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        for i in 0..n {
            out[i * d + j] = col[i];
        }
    }
    Ok(out)
}

/// `n` independent uniform points in `(0, 1)^d` (row-major).
pub fn random(d: usize, n: usize, seed: u64) -> Result<Vec<f64>, CoreError> {
    if d == 0 || n == 0 {
        return Err(CoreError::Input("a design needs parameters and points".into()));
    }
    let len = entries(&[n, d])?;
    let mut rng = SplitMix::new(seed, [0x7261_6e64, d as u64, 0, 0]);
    Ok((0..len).map(|_| rng.uniform()).collect())
}

fn check_fast(d: usize, n: usize, m: usize) -> Result<(), CoreError> {
    if d == 0 || m == 0 || m.checked_mul(m).and_then(|v| v.checked_mul(4)).is_none_or(|v| n <= v) {
        return Err(CoreError::Input(format!("FAST needs parameters, M >= 1 and more than 4 M^2 points; got d {d}, M {m}, {n} points")));
    }
    Ok(())
}

/// The design of `SALib.sample.fast_sampler` (extended FAST): `d` blocks of `n` points (`n d` rows, row-major);
/// in block i parameter i runs at the frequency `floor((n − 1) / 2M)`, the others at low frequencies, all on the
/// search curve `0.5 + asin(sin(ω s + φ_i)) / π`. `phases` are the `d` shifts φ_i; None draws them from `seed`.
pub fn fast_sample(d: usize, n: usize, m: usize, seed: u64, phases: Option<&[f64]>) -> Result<Vec<f64>, CoreError> {
    use std::f64::consts::PI;
    check_fast(d, n, m)?;
    let len = entries(&[d, n, d])?;
    let phases = match phases {
        Some(p) if p.len() == d && p.iter().all(|v| v.is_finite()) => p.to_vec(),
        Some(_) => return Err(CoreError::Input(format!("{d} finite phases expected"))),
        None => {
            let mut rng = SplitMix::new(seed, [0x6661_7374, d as u64, n as u64, 0]);
            (0..d).map(|_| 2.0 * PI * rng.uniform()).collect()
        }
    };
    let high = (n - 1) / (2 * m);
    let top = high / (2 * m);
    let others = d - 1;
    // NumPy's floor(linspace(1, top, others)), or the frequencies 1..top in turn
    let low: Vec<usize> = (0..others)
        .map(|i| {
            if top < others {
                i % top + 1
            } else if others == 1 {
                1
            } else if i == others - 1 {
                top
            } else {
                (1.0 + i as f64 * ((top as f64 - 1.0) / (others as f64 - 1.0))).floor() as usize
            }
        })
        .collect();
    let mut out = Vec::with_capacity(len);
    for i in 0..d {
        let mut omega = low.clone();
        omega.insert(i, high);
        for t in 0..n {
            let s = (2.0 * PI / n as f64) * t as f64;
            out.extend(omega.iter().map(|&w| 0.5 + (1.0 / PI) * libm::asin(libm::sin(w as f64 * s + phases[i]))));
        }
    }
    Ok(out)
}

/// First-order and total indices of FAST, row-major `d × elements`.
#[derive(Debug, Clone)]
pub struct FastIndices {
    /// first-order indices
    pub s1: Vec<f64>,
    /// half-widths of the confidence intervals of `s1`
    pub s1_conf: Vec<f64>,
    /// total-order indices
    pub st: Vec<f64>,
    /// half-widths of the confidence intervals of `st`
    pub st_conf: Vec<f64>,
}

/// `(S1, ST)` of one search curve `y` with interference factor `m`; `cs` holds room for `y.len()` twiddles.
fn fast_orders(y: &[f64], m: usize, cs: &mut Vec<(f64, f64)>) -> (f64, f64) {
    let n = y.len();
    if y.iter().all(|&v| v == y[0]) {
        return (f64::NAN, f64::NAN);
    }
    let mean = y.iter().sum::<f64>() / n as f64;
    cs.clear();
    cs.extend((0..n).map(|t| {
        let a = 2.0 * std::f64::consts::PI * t as f64 / n as f64;
        (libm::cos(a), libm::sin(a))
    }));
    // |DFT_k|^2 of the centred values
    let power = |k: usize| {
        let (mut re, mut im, mut at) = (0.0, 0.0, 0);
        for &v in y {
            re += (v - mean) * cs[at].0;
            im += (v - mean) * cs[at].1;
            at += k;
            if at >= n {
                at -= n;
            }
        }
        re * re + im * im
    };
    // 2 Σ_{0<k<n/2} |f_k|^2 by Parseval (the Nyquist term of an even n left out)
    let mut twice = n as f64 * y.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
    if n.is_multiple_of(2) {
        twice -= power(n / 2);
    }
    let omega = (n - 1) / (2 * m);
    let first: f64 = (1..=m).map(|p| power(p * omega)).sum();
    let rest: f64 = (1..=omega / 2).map(power).sum();
    (2.0 * first / twice, 1.0 - 2.0 * rest / twice)
}

/// The indices of the values `y` (`n d × elements`, row-major) of a [`fast_sample`] design of `d` parameters, as
/// `SALib.analyze.fast`: per parameter's block the power spectrum at the multiples `1..M` of the high frequency
/// (`S1`) and below half of it (`1 − ST`); intervals from resamples of half a block, a window from a random start
/// that wraps round (`Resamples::Given`: `d × resamples` starts below `n`). NaN for a constant block or a value
/// that is not finite.
pub fn fast_indices(
    y: &[f64],
    elements: usize,
    d: usize,
    m: usize,
    conf_level: f64,
    resamples: Resamples,
) -> Result<FastIndices, CoreError> {
    let z = conf_z(conf_level)?;
    if d == 0 || elements == 0 || y.is_empty() || !y.len().is_multiple_of(elements * d) {
        return Err(CoreError::Input(format!("{} values are not {d} blocks of points × {elements} elements", y.len())));
    }
    let n = y.len() / (elements * d);
    check_fast(d, n, m)?;
    let (rs, nres) = match resamples {
        Resamples::Seed(_, 0) | Resamples::Given(_, 0) => {
            return Err(CoreError::Input("at least one resample".into()));
        }
        Resamples::Seed(seed, k) => {
            entries(&[d, k])?;
            let mut rng = SplitMix::new(seed, [0x6662_6f6f, n as u64, 0, 0]);
            ((0..d * k).map(|_| (rng.next() % n as u64) as usize).collect::<Vec<_>>(), k)
        }
        Resamples::Given(r, k) => {
            if Some(r.len()) != d.checked_mul(k) || r.iter().any(|&i| i >= n) {
                return Err(CoreError::Input(format!("resamples must be {d} × {k} starts below {n}")));
            }
            (r.to_vec(), k)
        }
    };
    let mut out = FastIndices {
        s1: vec![f64::NAN; d * elements],
        s1_conf: vec![f64::NAN; d * elements],
        st: vec![f64::NAN; d * elements],
        st_conf: vec![f64::NAN; d * elements],
    };
    let half = n.div_ceil(2);
    let (mut col, mut window, mut cs) = (vec![0.0; n], vec![0.0; half], Vec::new());
    let (mut b1, mut bt) = (vec![0.0; nres], vec![0.0; nres]);
    for e in 0..elements {
        for j in 0..d {
            for (t, c) in col.iter_mut().enumerate() {
                *c = y[(j * n + t) * elements + e];
            }
            if col.iter().any(|v| !v.is_finite()) {
                continue;
            }
            let at = j * elements + e;
            (out.s1[at], out.st[at]) = fast_orders(&col, m, &mut cs);
            for r in 0..nres {
                for (t, w) in window.iter_mut().enumerate() {
                    *w = col[(rs[j * nres + r] + t) % n];
                }
                (b1[r], bt[r]) = fast_orders(&window, m, &mut cs);
            }
            out.s1_conf[at] = z * std_ddof1(&b1);
            out.st_conf[at] = z * std_ddof1(&bt);
        }
    }
    Ok(out)
}
