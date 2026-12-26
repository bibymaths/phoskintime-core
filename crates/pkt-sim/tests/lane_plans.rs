//! The lane plans a compiled model keeps (`LanePlans` in `solver/mod.rs`: the lane colourings and the masks of the
//! outputs each constant owns, for the last 8 keys of each) give the bits computed afresh: one model is asked in
//! turn for Jacobians of up to 12 keys (`which` and selections: all, reversed, every other, a half, without the
//! first, with duplicates; all or every other output), more than are kept, in two rounds (so dropped keys come
//! back), with lane sharing on and off; each result bit for bit against the same call on a clone (which starts
//! with no plans). Random invented models (`common::model`). Its own test binary: lane sharing is process-wide.
use pkt_sim::integrate::rk::Method;
use pkt_sim::sens::share_lanes;
use pkt_sim::solver::SimOptions;

mod common;
use common::*;

fn bits(a: &Lanes) -> Result<Vec<u64>, String> {
    a.as_ref().map(|(v, d)| v.iter().flatten().chain(d.iter().flatten().flatten()).map(|x| x.to_bits()).collect()).map_err(|e| e.clone())
}

#[test]
fn kept_plans_give_the_bits_computed_afresh() {
    let (mut compared, mut shared, mut solved) = (0, 0, 0);
    for seed in 0..24u64 {
        let (json, p) = model(seed, false);
        let c = pkt_sim::solver::Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let all: Vec<usize> = p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).collect();
        let sel_all: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        if all.is_empty() || sel_all.is_empty() {
            continue;
        }
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: Method::KenCarp5, max_steps: 3000, ..Default::default() };
        let mut keys = vec![];
        for form in 0..6 {
            let which: Vec<usize> = match form {
                0 => all.clone(),
                1 => all.iter().rev().copied().collect(),
                2 => all.iter().step_by(2).copied().collect(),
                3 => all[..all.len().div_ceil(2)].to_vec(),
                4 => all.iter().skip(1).copied().collect(),
                _ => all.iter().chain(all.iter().step_by(3)).copied().collect(),
            };
            if which.is_empty() {
                continue;
            }
            keys.push((which.clone(), sel_all.clone()));
            keys.push((which, sel_all.iter().step_by(2).copied().collect::<Vec<u32>>()));
        }
        for round in 0..2 {
            for share in [true, false] {
                share_lanes(share);
                for (which, sel) in &keys {
                    let kept = jac::<8>(&c, &cv, which, sel, &o);
                    let fresh = jac::<8>(&c.clone(), &cv, which, sel, &o);
                    assert_eq!(bits(&kept), bits(&fresh), "seed {seed}, round {round}, sharing {share}, which {which:?}, {} outputs", sel.len());
                    compared += 1;
                    solved += usize::from(kept.is_ok());
                    if share && c.direction_colours(which).iter().max().map_or(0, |&m| m + 1) < which.len() {
                        shared += 1;
                    }
                }
            }
        }
    }
    share_lanes(true);
    eprintln!("{compared} Jacobians compared, {solved} solved, {shared} with shared lanes");
    assert!(solved > compared / 2 && shared > 20, "too few cases to be a test: {solved} solved, {shared} shared of {compared}");
}
