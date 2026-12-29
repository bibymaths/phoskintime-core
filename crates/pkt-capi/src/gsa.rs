//! Global sensitivity analysis: the designs and estimators of `pktcore::gsa`, moved from `crates/pkt-py/src/gsa.rs`.

use crate::common::unknown;
use crate::value::{Args, Dict, Value};
use crate::{input, Failure};
use pktcore::gsa::{self, Resamples};

/// A flat row-major matrix and its column count.
fn matrix(a: &Args, name: &str) -> Result<(Vec<f64>, usize), Failure> {
    let x = a.rows(name)?;
    let cols = x.first().map_or(0, Vec::len);
    Ok((x.into_iter().flatten().collect(), cols))
}

fn rows(flat: Vec<f64>, cols: usize) -> Result<Value, Failure> {
    let n = flat.len() / cols.max(1);
    Value::matrix(n, cols, flat)
}

fn identity(a: &Args, d: usize) -> Result<Vec<usize>, Failure> {
    match a.opt_usizes("groups")? {
        None => Ok((0..d).collect()),
        Some(g) if g.len() == d => Ok(g),
        Some(g) => Err(input(format!("{} groups for {d} parameters", g.len()))),
    }
}

/// The size limit of the core before an identity grouping of `d` is built.
fn checked_dim(d: usize) -> Result<usize, Failure> {
    if d > gsa::SOBOL_MAX_DIM {
        return Err(input(format!("at most {} parameters, not {d}", gsa::SOBOL_MAX_DIM)));
    }
    Ok(d)
}

fn resamples<'a>(given: &'a Option<Vec<usize>>, count: usize, seed: u64) -> Resamples<'a> {
    match given {
        Some(r) => Resamples::Given(r, count),
        None => Resamples::Seed(seed, count),
    }
}

pub(crate) fn call(name: &str, a: &Args) -> Result<Value, Failure> {
    let entry = |d: &mut Dict, k: &str, v: Vec<f64>| d.set(k, Value::vec_f64(v));
    Ok(match name {
        "gsa_morris_sample" => {
            let d = a.usize("d")?;
            let g = identity(a, checked_dim(d)?)?;
            rows(gsa::morris_sample_grouped(&g, a.usize("trajectories")?, a.usize("levels")?, a.u64("seed")?)?, d)?
        }
        "gsa_morris_select" => {
            let (c, d) = matrix(a, "cube")?;
            Value::uints(&gsa::morris_select(&c, d, a.usize("points")?, a.usize("k")?)?)
        }
        "gsa_saltelli" => {
            let d = a.usize("d")?;
            let g = identity(a, checked_dim(d)?)?;
            let out = gsa::saltelli_grouped(&g, a.usize("n")?, a.opt_u64("seed")?, a.bool("second_order")?, a.usize("skip")?)?;
            rows(out, d)?
        }
        "gsa_fast_sample" => {
            let d = a.usize("d")?;
            let phases = a.opt_vec("phases")?;
            rows(gsa::fast_sample(d, a.usize("n")?, a.usize("m")?, a.u64("seed")?, phases.as_deref())?, d)?
        }
        "gsa_lhs" => {
            let d = a.usize("d")?;
            rows(gsa::lhs(d, a.usize("n")?, a.u64("seed")?)?, d)?
        }
        "gsa_random" => {
            let d = a.usize("d")?;
            rows(gsa::random(d, a.usize("n")?, a.u64("seed")?)?, d)?
        }
        "gsa_sobol_indices" => {
            let (y, elements) = matrix(a, "y")?;
            let d = a.usize("d")?;
            checked_dim(d)?;
            let given = a.opt_usizes("given")?;
            let r = gsa::sobol_indices(
                &y,
                elements,
                d,
                a.bool("second_order")?,
                a.f64("conf_level")?,
                resamples(&given, a.usize("count")?, a.u64("seed")?),
            )?;
            let mut out = Dict::new();
            entry(&mut out, "S1", r.s1);
            entry(&mut out, "S1_conf", r.s1_conf);
            entry(&mut out, "ST", r.st);
            entry(&mut out, "ST_conf", r.st_conf);
            if let (Some(s2), Some(c)) = (r.s2, r.s2_conf) {
                entry(&mut out, "S2", s2);
                entry(&mut out, "S2_conf", c);
            }
            out.value()
        }
        "gsa_morris_effects" => {
            let (cube, d) = matrix(a, "cube")?;
            let (y, elements) = matrix(a, "y")?;
            let g = identity(a, checked_dim(d)?)?;
            let given = a.opt_usizes("given")?;
            let r = gsa::morris_effects_grouped(
                &cube,
                &g,
                &y,
                elements,
                a.usize("levels")?,
                a.f64("conf_level")?,
                resamples(&given, a.usize("count")?, a.u64("seed")?),
            )?;
            let mut out = Dict::new();
            entry(&mut out, "mu", r.mu);
            entry(&mut out, "mu_star", r.mu_star);
            entry(&mut out, "sigma", r.sigma);
            entry(&mut out, "mu_star_conf", r.mu_star_conf);
            out.value()
        }
        "gsa_fast_indices" => {
            let (y, elements) = matrix(a, "y")?;
            let d = a.usize("d")?;
            checked_dim(d)?;
            let given = a.opt_usizes("given")?;
            let r = gsa::fast_indices(
                &y,
                elements,
                d,
                a.usize("m")?,
                a.f64("conf_level")?,
                resamples(&given, a.usize("count")?, a.u64("seed")?),
            )?;
            let mut out = Dict::new();
            entry(&mut out, "S1", r.s1);
            entry(&mut out, "S1_conf", r.s1_conf);
            entry(&mut out, "ST", r.st);
            entry(&mut out, "ST_conf", r.st_conf);
            out.value()
        }
        n => return Err(unknown(n)),
    })
}
