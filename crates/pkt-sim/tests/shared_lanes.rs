//! Lane sharing in `jacobian_lanes` (`Compiled::direction_colours`): constants whose sensitivity directions never
//! meet share a lane, and each output goes to the one constant whose structural support holds it. The derivatives
//! must be the same bits as with a lane per constant (`share_lanes(false)`; ±0 count as equal). Random invented
//! models made of several submodels (blocks, constant, time-varying and state-reading assignments, events on states
//! and discrete variables, initial assignments, some steady starts), sometimes linked (a submodel reads another's
//! state or constant), so that some constants share lanes and some do not; some submodels are one block of 18
//! states (sparse LU), some outputs are constants or assignments whose derivatives overflow (non-finite derivatives:
//! a shared lane then gives way to a lane per constant), some events fall; W = 1, 4 and 16, a `which` with
//! duplicates, a recorded forward run, a pre-equilibration; KenCarp5 and Tsit5.
use pkt_sim::integrate::rk::Method;
use pkt_sim::sens::share_lanes;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

struct R(u64);
impl R {
    fn n(&mut self, m: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % m as u64) as usize
    }
    fn f(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * (self.n(1000) as f64 / 1000.0)
    }
}
fn pick(r: &mut R, v: &[String]) -> String {
    v[r.n(v.len())].clone()
}
fn expr(r: &mut R, syms: &[String], depth: usize) -> String {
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
fn q(s: &str) -> String {
    format!("\"{s}\"")
}

#[derive(Default)]
struct Parts {
    consts: Vec<String>,
    disc: Vec<String>,
    states: Vec<String>,
    asg: Vec<String>,
    ia: Vec<String>,
    rx: Vec<String>,
    ev: Vec<String>,
    /// names other submodels may read: constants and states
    shared: Vec<String>,
    /// constant ids and selected output ids
    cids: Vec<String>,
    outs: Vec<String>,
    /// a submodel that is one block of 18 states
    chain: bool,
}

/// Submodel `g` (names prefixed `g{g}_`); `link`: symbols of other submodels it may read; `rest`: one that can
/// come to rest (no events, nothing reads time).
fn submodel(r: &mut R, g: usize, link: &[String], rest: bool, p: &mut Parts) {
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

fn model(seed: u64, rest: bool) -> (String, Parts) {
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

type Lanes = Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>), String>;
const TIMES: [f64; 6] = [0.0, 0.3, 0.7, 1.3, 2.0, 4.0];

fn jac<const W: usize>(c: &Compiled, cv: &[f64], which: &[usize], sel: &[u32], o: &SimOptions) -> Lanes {
    c.jacobian_lanes::<W>(cv, which, &TIMES, sel, o).map_err(|e| format!("{e}"))
}

/// The same values and derivatives: bits, ±0 equal, NaN equal to NaN.
fn same(a: &Lanes, b: &Lanes) -> bool {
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

fn nonfinite(a: &Lanes) -> bool {
    a.as_ref().is_ok_and(|(_, d)| d.iter().flatten().flatten().any(|x| !x.is_finite()))
}

/// Shared lanes (the default) against a lane per constant.
fn both(f: impl Fn() -> Lanes) -> (Lanes, Lanes) {
    share_lanes(true);
    let s = f();
    share_lanes(false);
    let u = f();
    share_lanes(true);
    (s, u)
}

#[test]
fn shared_lanes_give_the_same_derivatives() {
    let (mut solved, mut shared_cases, mut steady_ia, mut nonfin, mut chains, mut preeq, mut recorded) = (0, 0, 0, 0, 0, 0, 0);
    for seed in 0..160u64 {
        let (json, p) = model(seed, false);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).rev().collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let colours = c.direction_colours(&which);
        let ncol = colours.iter().max().map_or(0, |&m| m + 1);
        if ncol < which.len() {
            shared_cases += 1;
        }
        if json.contains("steady_state") && p.ia.iter().any(|a| a.contains("_S")) {
            steady_ia += 1;
        }
        let mut dup = which.clone();
        dup.extend(which.iter().step_by(3).copied());
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, ..Default::default() };
            let ctx = |what: &str| format!("seed {seed} {meth:?} {what} ({ncol} colours for {} constants)", which.len());
            let runs: [(&str, (Lanes, Lanes)); 4] = [
                ("W=1", both(|| jac::<1>(&c, &cv, &which, &sel, &o))),
                ("W=4", both(|| jac::<4>(&c, &cv, &which, &sel, &o))),
                ("W=16", both(|| jac::<16>(&c, &cv, &which, &sel, &o))),
                ("duplicates", both(|| jac::<4>(&c, &cv, &dup, &sel, &o))),
            ];
            for (what, (s, u)) in &runs {
                assert!(same(s, u), "{}: shared and separate lanes differ", ctx(what));
            }
            let (s, u) = &runs[0].1;
            if s.is_ok() {
                solved += 1;
                chains += usize::from(p.chain);
            }
            nonfin += usize::from(nonfinite(u));
            // a recorded forward run
            let (s, u) = both(|| {
                let rec = c.forward_recorded(&cv, &TIMES, &sel, &o).map_err(|e| format!("{e}"))?;
                c.jacobian_lanes_from::<4>(&cv, &which, &TIMES, &sel, &o, Some(rec)).map_err(|e| format!("{e}"))
            });
            assert!(same(&s, &runs[1].1 .1), "{}: recorded, shared vs separate without a record", ctx("record"));
            assert!(same(&s, &u), "{}: recorded, shared vs separate", ctx("record"));
            recorded += usize::from(s.is_ok());
            // a pre-equilibration with a changed constant

        }
    }
    // pre-equilibrations: models that can come to rest, a constant no initial assignment touches changed
    for seed in 0..80u64 {
        let (json, p) = model(seed, true);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).rev().collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let Some(id) = p.cids.iter().find(|id| !p.ia.iter().any(|a| a.contains(&format!("\"{id}\"")))) else { continue };
        let i = c.const_ids.iter().position(|x| x == id).unwrap();
        // the overridden constant is not differentiated
        let which: Vec<usize> = which.into_iter().filter(|&k| k != i).collect();
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let pre = PreEquilibration { constants: vec![(i, cv[i] * 1.5)], tol: 1e-10 };
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, preequilibration: Some(pre), ..Default::default() };
            let (s, u) = both(|| jac::<4>(&c, &cv, &which, &sel, &o));
            assert!(same(&s, &u), "seed {seed} {meth:?} pre-equilibration: shared and separate lanes differ");
            preeq += usize::from(s.is_ok());
        }
    }
    eprintln!(
        "{solved} solved runs, lanes shared in {shared_cases} models, {steady_ia} steady starts with a constant set \
         from a state, {nonfin} with non-finite derivatives, {chains} with an 18-state block, {preeq} \
         pre-equilibrations, {recorded} recorded"
    );
    assert!(solved >= 200, "only {solved} solved runs");
    assert!(shared_cases >= 120, "lanes shared in only {shared_cases} models");
    assert!(steady_ia >= 10, "only {steady_ia} steady starts with a constant set from a state");
    assert!(nonfin >= 20, "only {nonfin} runs with non-finite derivatives");
    assert!(chains >= 20, "only {chains} solved runs with an 18-state block");
    assert!(preeq >= 20, "only {preeq} solved pre-equilibrations");
    assert!(recorded >= 200, "only {recorded} recorded runs");
}

/// The two cases of non-finite derivatives a shared lane cannot give exactly: a constant's own derivative made NaN
/// by another constant's inf in a block solve (steady start, initial assignments), and an inf of one constant
/// that a lane of its own turns into NaN for the others (an output that overflows).
#[test]
fn non_finite_derivatives_fall_back_to_a_lane_per_constant() {
    let steady = r#"{"format":"phoskintime-core-model/1","id":"f","source":{"sbml_sha256":"0"},"constants":[{"id":"ka","value":1.0},{"id":"cA","value":1.0},{"id":"z","value":0.0},{"id":"cB","value":1.0}],"discrete":[],"states":[{"id":"A","initial":0.5},{"id":"B","initial":0.5}],"assignments":[],"initial_assignments":[{"target":"cA","math":["+",0.5,["*",0.5,"ka"]]},{"target":"cB","math":["+",1.0,["sqrt","z"]]}],"reactions":[{"id":"ra","rate":["-","cA","A"],"stoichiometry":[["A",1]]},{"id":"rb","rate":["-","cB","B"],"stoichiometry":[["B",1]]}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-10}}"#;
    let overflow = r#"{"format":"phoskintime-core-model/1","id":"f","source":{"sbml_sha256":"0"},"constants":[{"id":"ka","value":1.0},{"id":"n","value":2.0}],"discrete":[],"states":[{"id":"A","initial":0.5}],"assignments":[{"target":"u","math":["exp",["*",1000.0,"n"]]}],"initial_assignments":[],"reactions":[{"id":"ra","rate":["-","ka","A"],"stoichiometry":[["A",1]]}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    for (json, consts, outs) in [(steady, &["ka", "z"][..], &["A", "B"][..]), (overflow, &["ka", "n"][..], &["A", "u"][..])] {
        let c = Compiled::from_json(json).unwrap();
        let cv: Vec<f64> = c.const_default.clone();
        let which: Vec<usize> = consts.iter().map(|k| c.const_ids.iter().position(|x| x == k).unwrap()).collect();
        let sel: Vec<u32> = outs.iter().map(|o| c.reg_of(o).unwrap()).collect();
        assert_eq!(c.direction_colours(&which), vec![0, 0], "the two constants share a lane");
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { method: meth, ..Default::default() };
            let (s, u) = both(|| jac::<4>(&c, &cv, &which, &sel, &o));
            assert!(nonfinite(&u), "{meth:?}: a non-finite derivative");
            assert!(same(&s, &u), "{meth:?}: shared {s:?} separate {u:?}");
        }
    }
}
