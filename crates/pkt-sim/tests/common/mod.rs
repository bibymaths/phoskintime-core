//! The random invented models of `shared_lanes.rs` (several submodels: blocks, constant, time-varying and
//! state-reading assignments, events on states and discrete variables, initial assignments, steady starts), for
//! the test binaries that compare derivative paths bit for bit.
#![allow(dead_code)]
use pkt_sim::solver::{Compiled, SimOptions};

pub struct R(pub u64);
impl R {
    pub fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % m as u64) as usize
    }
    pub fn f(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * (self.n(1000) as f64 / 1000.0)
    }
}
pub fn pick(r: &mut R, v: &[String]) -> String {
    v[r.n(v.len())].clone()
}
pub fn expr(r: &mut R, syms: &[String], depth: usize) -> String {
    if depth == 0 || r.n(3) == 0 {
        return if r.n(6) == 0 { format!("{:.3}", r.f(0.1, 2.0)) } else { pick(r, syms) };
    }
    let a = expr(r, syms, depth - 1);
    let b = expr(r, syms, depth - 1);
    match r.n(12) {
        0 => format!(r#"["+",{a},{b}]"#),
        1 => format!(r#"["*",{a},{b}]"#),
        2 => format!(r#"["-",{a},{b}]"#),
        3 => format!(r#"["/",{a},["+",1.0,["abs",{b}]]]"#),
        4 => format!(r#"["neg",{a}]"#),
        5 => format!(r#"["exp",["neg",["abs",{a}]]]"#),
        6 => format!(r#"["ln",["+",1.0,["abs",{a}]]]"#),
        7 => format!(r#"["min",{a},{b}]"#),
        8 => format!(r#"["max",{a},{b}]"#),
        9 => format!(r#"["piecewise",{a},["gt",{b},0.5],{b}]"#),
        10 => format!(r#"["sqrt",["+",0.1,["abs",{a}]]]"#),
        _ => format!(r#"["sin",{a}]"#),
    }
}
pub fn q(s: &str) -> String {
    format!("\"{s}\"")
}

#[derive(Default)]
pub struct Parts {
    pub consts: Vec<String>,
    pub disc: Vec<String>,
    pub states: Vec<String>,
    pub asg: Vec<String>,
    pub ia: Vec<String>,
    pub rx: Vec<String>,
    pub ev: Vec<String>,
    /// names other submodels may read: constants and states
    pub shared: Vec<String>,
    /// constant ids and selected output ids
    pub cids: Vec<String>,
    pub outs: Vec<String>,
    /// a submodel that is one block of 18 states
    pub chain: bool,
}

/// Submodel `g` (names prefixed `g{g}_`); `link`: symbols of other submodels it may read; `rest`: one that can
/// come to rest (no events, nothing reads time).
pub fn submodel(r: &mut R, g: usize, link: &[String], rest: bool, p: &mut Parts) {
    let n = |s: &str| format!("g{g}_{s}");
    let nc = 2 + r.n(4);
    let chain = r.n(6) == 0;
    let ns = if chain { 18 } else { 1 + r.n(4) };
    p.chain |= chain;
    let nd = r.n(2);
    let consts: Vec<String> = (0..nc).map(|i| q(&n(&format!("c{i}")))).collect();
    for i in 0..nc {
        p.consts.push(format!(r#"{{"id":"{}","value":{:.3}}}"#, n(&format!("c{i}")), r.f(0.2, 1.5)));
        p.cids.push(n(&format!("c{i}")));
    }
    let disc: Vec<String> = (0..nd).map(|i| q(&n(&format!("d{i}")))).collect();
    for i in 0..nd {
        p.disc.push(format!(r#"{{"id":"{}","value":{:.3}}}"#, n(&format!("d{i}")), r.f(0.2, 1.5)));
    }
    let states: Vec<String> = (0..ns).map(|i| q(&n(&format!("S{i}")))).collect();
    for i in 0..ns {
        p.states.push(format!(r#"{{"id":"{}","initial":{:.3}}}"#, n(&format!("S{i}")), r.f(0.1, 1.0)));
        p.outs.push(n(&format!("S{i}")));
    }
    let mut cs = consts.clone();
    for i in 0..r.n(3) {
        let e = expr(r, &cs, 2);
        p.asg.push(format!(r#"{{"target":"{}","math":["+",0.0,{e}]}}"#, n(&format!("k{i}"))));
        cs.push(q(&n(&format!("k{i}"))));
    }
    let mut ts = cs.clone();
    ts.extend(disc.clone());
    if !rest {
        ts.push(q("time"));
    }
    for i in 0..r.n(3) {
        let e = expr(r, &ts, 2);
        p.asg.push(format!(r#"{{"target":"{}","math":["+",0.0,{e}]}}"#, n(&format!("u{i}"))));
        ts.push(q(&n(&format!("u{i}"))));
        p.outs.push(n(&format!("u{i}")));
    }
    let mut all = ts.clone();
    all.extend(states.clone());
    // outputs only (no rate reads them): derivatives that can overflow or be 0/0
    if r.n(3) == 0 {
        let e = match r.n(3) {
            0 => format!(r#"["exp",["*",800.0,{}]]"#, pick(r, &consts)),
            1 => format!(r#"["sqrt",["max",0.0,["-",{},1.0]]]"#, pick(r, &consts)),
            _ => format!(r#"["/",{},["-",{},{}]]"#, pick(r, &all), pick(r, &consts), pick(r, &consts)),
        };
        p.asg.push(format!(r#"{{"target":"{}","math":{e}}}"#, n("w0")));
        p.outs.push(n("w0"));
    }
    if r.n(4) == 0 {
        p.outs.push(n("c0"));
    }
    for i in 0..r.n(3) {
        let st = pick(r, &states);
        let e = expr(r, &all, 2);
        p.asg.push(format!(r#"{{"target":"{}","math":["*",{st},{e}]}}"#, n(&format!("h{i}"))));
        all.push(q(&n(&format!("h{i}"))));
        p.outs.push(n(&format!("h{i}")));
    }
    // a link: the production of one state reads a symbol of another submodel
    let linked = !link.is_empty() && r.n(3) == 0;
    for i in 0..ns {
        let mut e = expr(r, &all, 3);
        if linked && i == 0 {
            e = format!(r#"["+",{e},["*",0.3,{}]]"#, pick(r, link));
        }
        p.rx.push(format!(
            r#"{{"id":"{}","rate":["/",["abs",{e}],["+",1.0,["abs",{e}]]],"stoichiometry":[["{}",1]]}}"#,
            n(&format!("p{i}")),
            n(&format!("S{i}"))
        ));
        p.rx.push(format!(
            r#"{{"id":"{}","rate":["*","{}","{}"],"stoichiometry":[["{}",-1]]}}"#,
            n(&format!("q{i}")),
            n(&format!("c{}", r.n(nc))),
            n(&format!("S{i}")),
            n(&format!("S{i}"))
        ));
        if i > 0 && (chain || r.n(3) == 0) {
            let j = if chain { i - 1 } else { r.n(i) };
            p.rx.push(format!(
                r#"{{"id":"{}","rate":["*","{}",["-","{}","{}"]],"stoichiometry":[["{}",-1],["{}",1]]}}"#,
                n(&format!("x{i}")),
                n(&format!("c{}", r.n(nc))),
                n(&format!("S{j}")),
                n(&format!("S{i}")),
                n(&format!("S{j}")),
                n(&format!("S{i}"))
            ));
        }
    }
    let ia_c = (r.n(3) == 0).then(|| r.n(nc - 1) + 1);
    if let Some(c) = ia_c {
        p.ia.push(format!(r#"{{"target":"{}","math":["+",0.5,["*",0.1,"{}"]]}}"#, n(&format!("c{c}")), n("c0")));
    }
    if r.n(4) == 0 {
        p.ia.push(format!(r#"{{"target":"{}","math":["*",0.5,"{}"]}}"#, n("S0"), n("c0")));
    } else if nc > 2 && ia_c != Some(nc - 1) && r.n(2) == 0 {
        // a constant set from a state (its own submodel's or a linked one's): at a steady start, from the rest state
        let from = if !link.is_empty() && r.n(2) == 0 { pick(r, link) } else { q(&n("S0")) };
        p.ia.push(format!(r#"{{"target":"{}","math":["+",0.4,["*",0.2,{from}]]}}"#, n(&format!("c{}", nc - 1))));
    }
    for i in 0..if rest { 0 } else { r.n(3) } {
        let te = [0.0, 0.7, 1.3, 2.5][r.n(4)];
        let falling = te != 0.0 && r.n(4) == 0;
        let mut tg: Vec<String> = vec![n(&format!("S{}", r.n(ns)))];
        if nd > 0 {
            tg.push(n(&format!("d{}", r.n(nd))));
        }
        let a: Vec<String> = tg
            .iter()
            .map(|t| format!(r#"{{"target":"{t}","math":["+",0.2,["abs",{}]]}}"#, expr(r, &all, 2)))
            .collect();
        p.ev.push(format!(
            r#"{{"id":"{}","trigger":["{}","time",{te}],"persistent":true,"initial_value":{},"use_values_from_trigger_time":true,"assignments":[{}]}}"#,
            n(&format!("e{i}")),
            if falling { "lt" } else { "geq" },
            !falling && te != 0.0,
            a.join(",")
        ));
    }
    p.shared.extend(consts.iter().cloned());
    p.shared.extend(states.iter().cloned());
}

pub fn model(seed: u64, rest: bool) -> (String, Parts) {
    let mut r = R(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    for _ in 0..8 {
        r.n(2);
    }
    let mut p = Parts::default();
    for g in 0..2 + r.n(4) {
        let link = p.shared.clone();
        submodel(&mut r, g, &link, rest, &mut p);
    }
    let steady = if !rest && r.n(3) == 0 { r#","steady_state":{"t_hold":0.0,"tol":1e-10}"# } else { "" };
    let json = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"f","source":{{"sbml_sha256":"0"}},"constants":[{}],"discrete":[{}],"states":[{}],"assignments":[{}],"initial_assignments":[{}],"reactions":[{}],"rate_rules":[],"events":[{}],"observables":[],"breakpoints":[]{steady}}}"#,
        p.consts.join(","),
        p.disc.join(","),
        p.states.join(","),
        p.asg.join(","),
        p.ia.join(","),
        p.rx.join(","),
        p.ev.join(",")
    );
    (json, p)
}

pub type Lanes = Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>), String>;
pub const TIMES: [f64; 6] = [0.0, 0.3, 0.7, 1.3, 2.0, 4.0];

pub fn jac<const W: usize>(c: &Compiled, cv: &[f64], which: &[usize], sel: &[u32], o: &SimOptions) -> Lanes {
    c.jacobian_lanes::<W>(cv, which, &TIMES, sel, o).map_err(|e| format!("{e}"))
}

/// The same values and derivatives: bits, ±0 equal, NaN equal to NaN.
pub fn same(a: &Lanes, b: &Lanes) -> bool {
    let eq = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x == 0.0 && y == 0.0) || (x.is_nan() && y.is_nan());
    match (a, b) {
        (Ok((va, da)), Ok((vb, db))) => {
            va.iter().flatten().count() == vb.iter().flatten().count()
                && va.iter().flatten().zip(vb.iter().flatten()).all(|(&x, &y)| eq(x, y))
                && da.iter().flatten().flatten().count() == db.iter().flatten().flatten().count()
                && da.iter().flatten().flatten().zip(db.iter().flatten().flatten()).all(|(&x, &y)| eq(x, y))
        }
        (Err(x), Err(y)) => x == y,
        _ => false,
    }
}

pub fn nonfinite(a: &Lanes) -> bool {
    a.as_ref().is_ok_and(|(_, d)| d.iter().flatten().flatten().any(|x| !x.is_finite()))
}

