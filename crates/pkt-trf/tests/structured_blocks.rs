//! Block sizes over the whole range `1..=MAX_BLOCK` and just above it, mixed sizes, many global columns and block
//! counts that do not fill the four-lane batches: the structured factorisation against the dense one, with the
//! tolerances of `tests/structured.rs` (see `structured_compare`).
//!
//! The planted structure here has dense blocks and dense global columns. With `MAX_GLOBAL` planted global columns
//! the detection cannot move further columns to the global set, so it must return the planted blocks exactly; with
//! fewer it may trade block columns for global ones by its flop estimate.

mod structured_cases;
mod structured_compare;

use pkt_trf::block::{Outcome, AUTO_MIN_N, MAX_BLOCK, MAX_GLOBAL};
use pkt_trf::factor::AugFactor;
use pkt_trf::{least_squares, Options, Structure};
use std::collections::BTreeSet;
use structured_cases::*;
use structured_compare::*;

/// Dense blocks of the given sizes (`b + b/4 + 1 ..= b + 3b/4 + 2` rows each) and `ng` columns present in every
/// row; shuffled columns and rows.
fn planted(seed: u64, sizes: &[usize], ng: usize) -> Linear {
    let mut r = Rng(seed);
    let nl: usize = sizes.iter().sum();
    let n = nl + ng;
    let mut perm: Vec<usize> = (0..n).collect();
    r.shuffle(&mut perm);
    let mut blocks = Vec::new();
    let mut k = 0;
    for &b in sizes {
        blocks.push(perm[k..k + b].to_vec());
        k += b;
    }
    let global = perm[nl..].to_vec();
    let mut rows: Vec<Vec<(usize, f64)>> = Vec::new();
    for cols in &blocks {
        let b = cols.len();
        for _ in 0..b + b / 4 + 1 + r.int(0, b / 2 + 1) {
            let mut row: Vec<(usize, f64)> = cols.iter().map(|&c| (c, r.s())).collect();
            row.extend(global.iter().map(|&g| (g, 0.3 * r.s())));
            rows.push(row);
        }
    }
    // enough global-only rows for m >= n and for the global part
    for _ in 0..ng + 2 {
        rows.push(global.iter().map(|&g| (g, r.s())).collect());
    }
    r.shuffle(&mut rows);
    let m = rows.len();
    let mut j = vec![0.0; m * n];
    for (i, row) in rows.iter().enumerate() {
        for &(c, v) in row {
            j[i * n + c] = v;
        }
    }
    let f = (0..m).map(|_| r.s()).collect();
    let d = (0..n).map(|_| 0.5 + r.u()).collect();
    let diag = (0..n).map(|_| if r.u() < 0.3 { 0.0 } else { 0.5 * r.u() }).collect();
    Linear { m, n, j, f, d, diag, blocks, global }
}

/// The detected blocks as a set of column sets.
fn detected(fs: &AugFactor) -> (BTreeSet<Vec<usize>>, Vec<usize>) {
    let blk = fs.block().unwrap();
    let blocks = (0..blk.summary().0).map(|i| blk.block_columns(i).to_vec()).collect();
    (blocks, blk.global_columns().to_vec())
}

fn assert_planted(c: &Linear, fs: &AugFactor, tag: &str) {
    assert_eq!(fs.outcome(), Some(Outcome::Structured), "{tag}");
    let sorted = |v: &[usize]| {
        let mut v = v.to_vec();
        v.sort_unstable();
        v
    };
    let (blocks, global) = detected(fs);
    assert_eq!(blocks, c.blocks.iter().map(|b| sorted(b)).collect::<BTreeSet<_>>(), "{tag}: blocks");
    assert_eq!(global, sorted(&c.global), "{tag}: global columns");
}

/// Every block size `1..=MAX_BLOCK`, eight sizes and one block of `MAX_BLOCK` per problem (nine blocks: two full
/// batches and one lane of a third), `MAX_GLOBAL` global columns.
#[test]
fn every_block_size_with_max_global() {
    let mut worst = Worst::default();
    let mut seen = BTreeSet::new();
    for chunk in 0..MAX_BLOCK / 8 {
        let mut sizes: Vec<usize> = (1..=8).map(|k| 8 * chunk + k).collect();
        sizes.push(MAX_BLOCK);
        let c = planted(chunk as u64 + 1, &sizes, MAX_GLOBAL);
        for aug in [false, true] {
            let (fd, fs) = factors(&c, aug);
            assert_planted(&c, &fs, &format!("chunk {chunk} aug {aug}"));
            assert_eq!(fs.block().unwrap().summary(), (9, MAX_GLOBAL, MAX_BLOCK));
            compare(&c, &fd, &fs, &mut worst);
        }
        seen.extend(sizes);
    }
    assert_eq!(seen, (1..=MAX_BLOCK).collect());
    println!("sizes 1..={MAX_BLOCK}, {MAX_GLOBAL} global: {worst:?}");
}

/// Block counts `1..=11` of `MAX_BLOCK`-wide and mixed blocks (every remainder of the batch of four).
#[test]
fn batch_remainders() {
    let mut worst = Worst::default();
    let mut counts = BTreeSet::new();
    for nb in 1..=11usize {
        let mut r = Rng(nb as u64 + 40);
        // mixed sizes, the last block filling up to at least MAX_GLOBAL local columns (so that half of n allows
        // MAX_GLOBAL global ones)
        let mut sizes: Vec<usize> = (0..nb).map(|_| r.int(1, 12)).collect();
        sizes[0] = MAX_BLOCK;
        let c = planted(200 + nb as u64, &sizes, MAX_GLOBAL);
        let (fd, fs) = factors(&c, nb % 2 == 0);
        assert_planted(&c, &fs, &format!("nb {nb}"));
        compare(&c, &fd, &fs, &mut worst);
        counts.insert(fs.block().unwrap().summary().0 % 4);
    }
    // five, six and seven blocks of exactly MAX_BLOCK
    for nb in [5usize, 6, 7] {
        let c = planted(300 + nb as u64, &vec![MAX_BLOCK; nb], MAX_GLOBAL);
        let (fd, fs) = factors(&c, true);
        assert_planted(&c, &fs, &format!("{nb} x {MAX_BLOCK}"));
        compare(&c, &fd, &fs, &mut worst);
    }
    assert_eq!(counts.len(), 4);
    println!("batch remainders: {worst:?}");
}

/// Few global columns: the detection is free to move block columns to the global set. Whatever it chooses must
/// agree with the dense path and respect both limits.
#[test]
fn free_choice_of_structure() {
    let mut worst = Worst::default();
    let (mut cases, mut kept, mut largest) = (0, 0, 0);
    for seed in 0..48u64 {
        let mut r = Rng(seed + 600);
        let nb = [1, 2, 3, 5, 6, 7][seed as usize % 6];
        let bmax = [8, 16, 32, MAX_BLOCK][seed as usize % 4];
        let sizes: Vec<usize> = (0..nb).map(|_| r.int(1, bmax)).collect();
        let ng = [0, 1, 7, 24][(seed / 4) as usize % 4];
        if sizes.iter().sum::<usize>() < 2 {
            continue;
        }
        let c = planted(600 + seed, &sizes, ng);
        let (fd, fs) = factors(&c, seed % 3 != 0);
        assert_eq!(fs.outcome(), Some(Outcome::Structured), "seed {seed} sizes {sizes:?} ng {ng}");
        let (_, g, b) = fs.block().unwrap().summary();
        assert!(b <= MAX_BLOCK && g <= MAX_GLOBAL && g <= c.n / 2, "seed {seed}: block {b}, global {g}, n {}", c.n);
        kept += (g == ng) as usize;
        largest = largest.max(b);
        compare(&c, &fd, &fs, &mut worst);
        cases += 1;
    }
    assert!(cases >= 40);
    println!("free choice: {cases} cases, {kept} kept the planted global count, largest block {largest}; {worst:?}");
}

/// Just above `MAX_BLOCK`: a column of the block becomes global if the global set has room, else the path is dense,
/// bit for bit.
#[test]
fn just_above_max_block() {
    let mut worst = Worst::default();
    // room for exactly one more global column
    for (seed, sizes) in [(1u64, vec![MAX_BLOCK + 1, 20, 9]), (2, vec![MAX_BLOCK + 1, MAX_BLOCK, 3, 2, 1])] {
        let c = planted(700 + seed, &sizes, MAX_GLOBAL - 1);
        let (fd, fs) = factors(&c, seed == 2);
        assert_eq!(fs.outcome(), Some(Outcome::Structured), "{sizes:?}");
        let (nb, g, b) = fs.block().unwrap().summary();
        assert_eq!((nb, g, b), (sizes.len(), MAX_GLOBAL, MAX_BLOCK), "{sizes:?}");
        let (_, global) = detected(&fs);
        let moved: Vec<usize> = global.iter().copied().filter(|g| !c.global.contains(g)).collect();
        assert!(moved.len() == 1 && c.blocks[0].contains(&moved[0]), "a column of the large block: {moved:?}");
        compare(&c, &fd, &fs, &mut worst);
    }
    // no global columns planted
    let c = planted(710, &[MAX_BLOCK + 1, 30], 0);
    let (fd, fs) = factors(&c, false);
    assert_eq!(fs.outcome(), Some(Outcome::Structured));
    let (_, g, b) = fs.block().unwrap().summary();
    assert!(g >= 1 && b <= MAX_BLOCK, "global {g}, block {b}");
    compare(&c, &fd, &fs, &mut worst);
    // the global set is full: no structure, dense bit for bit
    for (seed, sizes) in [(3u64, vec![MAX_BLOCK + 1, 20]), (4, vec![MAX_BLOCK + 2, MAX_BLOCK])] {
        let c = planted(700 + seed, &sizes, MAX_GLOBAL);
        for aug in [false, true] {
            let (fd, fs) = factors(&c, aug);
            assert_eq!(fs.outcome(), Some(Outcome::NotWorth), "{sizes:?}");
            same_subproblem_bits(&c, &fd, &fs);
        }
    }
    // one dense block: 2 MAX_BLOCK columns split into MAX_BLOCK global and MAX_BLOCK local, one more cannot
    let c = planted(720, &[MAX_BLOCK + MAX_GLOBAL], 0);
    let (fd, fs) = factors(&c, false);
    assert_eq!(fs.outcome(), Some(Outcome::Structured));
    assert_eq!(fs.block().unwrap().summary(), (1, MAX_GLOBAL, MAX_BLOCK));
    compare(&c, &fd, &fs, &mut worst);
    let c = planted(721, &[MAX_BLOCK + MAX_GLOBAL + 1], 0);
    let (fd, fs) = factors(&c, false);
    assert_eq!(fs.outcome(), Some(Outcome::NotWorth));
    same_subproblem_bits(&c, &fd, &fs);
    println!("just above MAX_BLOCK: {worst:?}");
}

/// Whole runs on problems with large blocks, with the block structure chosen by Forced and by Auto.
#[test]
fn whole_runs_large_blocks() {
    let mut worst = (0.0f64, 0.0f64);
    let (mut structured, mut runs, mut largest) = (0usize, 0usize, 0usize);
    for seed in 0..12u64 {
        let nb = [2, 3, 5, 6][seed as usize % 4];
        let ng = [0, 3, 12, 40][(seed / 3) as usize % 4];
        let bmin = if seed % 2 == 0 { 24 } else { MAX_BLOCK - 4 };
        let nb = if bmin > 24 { nb.min(3) } else { nb };
        let mk = || Sites::new(seed + 900, nb, bmin, MAX_BLOCK, ng, 2);
        let s = mk();
        let n = s.n;
        assert!(n >= AUTO_MIN_N);
        let mut r = Rng(seed + 901);
        let x0: Vec<f64> = s.x_true.iter().map(|v| v + 0.5 * r.s()).collect();
        let (lb, ub): (Vec<f64>, Vec<f64>) = if seed % 3 == 0 {
            (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
        } else {
            x0.iter().map(|&v| (v - 0.2 - 2.0 * r.u(), v + 0.2 + 2.0 * r.u())).unzip()
        };
        // the blocks at the start (unaugmented)
        {
            use pkt_trf::Problem;
            let mut p = mk();
            let mut j = vec![0.0; p.m * n];
            let mut f = vec![0.0; p.m];
            p.residual(&x0, &mut f);
            p.jacobian(&x0, &mut j);
            let mut fac = AugFactor::with_structure(p.m, n, false, Structure::Forced);
            fac.factor(&j, &vec![1.0; n], None, &f).unwrap();
            largest = largest.max(fac.block().unwrap().summary().2);
        }
        let mut o = Options { structure: Structure::Dense, ..Options::default() };
        let d = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
        for st in [Structure::Forced, Structure::Auto] {
            o.structure = st;
            let sol = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            let w = same_run_close(&d, &sol, &format!("seed {seed} n {n} {st:?}"));
            worst = (worst.0.max(w.0), worst.1.max(w.1));
            structured += sol.structured_factorizations;
            runs += 1;
        }
    }
    assert!(structured > runs, "{structured}");
    assert!(largest > 32, "{largest}");
    println!(
        "{runs} runs, {structured} structured factorisations, largest block at a start {largest}; worst cost rel \
         {:.1e}, x {:.1e} of its tolerance",
        worst.0, worst.1
    );
}
