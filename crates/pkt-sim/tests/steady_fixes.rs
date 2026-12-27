//! The rest state of the steady-state start (initial_condition_policy "steady_state_all") on invented models that
//! each failed in one way before (G1 steady_state_all, kinase_complex, saturating_drive, site_weighted_activity*):
//!
//! - conserved totals kept: a kinase with substrates (free kinase + its complexes conserved), states from 1e-9 to
//!   1e9, as one dense (14 states) and one sparse (26 states) block;
//! - the stability check at mixed scales: a ring of states with fast-released bound partners (rates of 1e12) and a
//!   slow loss of 1e-3, whose slow modes follow from the ring alone (with and without a conservation law), and the
//!   same ring with a slow gain (unstable);
//! - the physical rest state: a protein with a saturating phosphorylation and dephosphorylation, whose rate
//!   balances also have a root with negative amounts;
//! - a continuation that stalls (time integration from there) and rounds of initial assignments that settle with
//!   a residual above `tol` at their own initial assignments: two proteins that phosphorylate each other through
//!   a site-weighted activity normalised by initial assignments (x0 := X, Ptotal0 := P + ΣX), whose self-consistent
//!   rest state has activity 1 and a closed form.
//!
//! The parameters are invented (drawn by hand-written scans until the earlier code failed on them).
use pkt_sim::solver::Compiled;

/// A model in phoskintime-core-model/1 (steady_state start at t_hold 0, tol 1e-8).
#[derive(Default)]
struct M {
    consts: Vec<(String, f64)>,
    states: Vec<(String, f64)>,
    /// (id, rate, stoichiometry), JSON
    reactions: Vec<(String, String, String)>,
    assignments: Vec<(String, String)>,
    initial_assignments: Vec<(String, String)>,
}

impl M {
    fn c(&mut self, id: &str, v: f64) {
        self.consts.push((id.into(), v));
    }
    fn s(&mut self, id: &str, v: f64) {
        self.states.push((id.into(), v));
    }
    fn r(&mut self, id: &str, rate: &str, stoich: &[(&str, f64)]) {
        let st: Vec<String> = stoich.iter().map(|(s, v)| format!(r#"["{s}",{v:?}]"#)).collect();
        self.reactions.push((id.into(), rate.into(), format!("[{}]", st.join(","))));
    }
    fn compile(&self) -> Compiled {
        let kv = |v: &[(String, f64)], init: bool| -> String {
            let key = if init { "initial" } else { "value" };
            v.iter().map(|(k, x)| format!(r#"{{"id":"{k}","{key}":{x:?}}}"#)).collect::<Vec<_>>().join(",")
        };
        let tm = |v: &[(String, String)]| -> String {
            v.iter().map(|(k, x)| format!(r#"{{"target":"{k}","math":{x}}}"#)).collect::<Vec<_>>().join(",")
        };
        let rx: Vec<String> = self
            .reactions
            .iter()
            .map(|(id, rate, st)| format!(r#"{{"id":"{id}","rate":{rate},"stoichiometry":{st}}}"#))
            .collect();
        let json = format!(
            r#"{{"format":"phoskintime-core-model/1","id":"inv","source":{{"sbml_sha256":"0"}},
            "constants":[{}],"discrete":[],"states":[{}],"assignments":[{}],"initial_assignments":[{}],
            "reactions":[{}],"rate_rules":[],"events":[],"observables":[],"breakpoints":[],
            "steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#,
            kv(&self.consts, false),
            kv(&self.states, true),
            tm(&self.assignments),
            tm(&self.initial_assignments),
            rx.join(",")
        );
        Compiled::from_json(&json).unwrap()
    }
}

/// A state of the rest state (states in the model's order).
fn state(m: &M, y: &[[f64; 1]], id: &str) -> f64 {
    let i = m.states.iter().position(|(s, _)| s == id).unwrap_or_else(|| panic!("no state {id}"));
    y[i][0]
}

// ---- conserved totals ----

/// Two kinases K1, K2 (1 each at the start) binding n substrates S_j (made at ks, lost at kd) into complexes
/// C_k_j, which release S_j or its product P_j (dephosphorylated back at e, lost at dp). K_k + Σ_j C_k_j = 1.
/// Rates `[ks, kd, kon, koff, kcat, e, dp]`.
fn kinase(n: usize, rates: [f64; 7]) -> M {
    let mut m = M::default();
    for (k, v) in ["ks", "kd", "kon", "koff", "kcat", "e", "dp"].into_iter().zip(rates) {
        m.c(k, v);
    }
    m.s("K1", 1.0);
    m.s("K2", 1.0);
    for j in 0..n {
        let (s, p) = (format!("S{j}"), format!("P{j}"));
        m.s(&s, 1.0);
        m.s(&p, 0.0);
        m.r(&format!("syn{j}"), r#""ks""#, &[(&s, 1.0)]);
        m.r(&format!("deg{j}"), &format!(r#"["*","kd","{s}"]"#), &[(&s, -1.0)]);
        m.r(&format!("dep{j}"), &format!(r#"["*","e","{p}"]"#), &[(&p, -1.0), (&s, 1.0)]);
        m.r(&format!("pdeg{j}"), &format!(r#"["*","dp","{p}"]"#), &[(&p, -1.0)]);
        for k in 1..=2 {
            let (kk, cc) = (format!("K{k}"), format!("C{k}_{j}"));
            m.s(&cc, 0.0);
            let w = 1.0 / (1 + j + k) as f64;
            m.r(&format!("on{k}_{j}"), &format!(r#"["*","kon",{w:?},"{kk}","{s}"]"#), &[(&kk, -1.0), (&s, -1.0), (&cc, 1.0)]);
            m.r(&format!("off{k}_{j}"), &format!(r#"["*","koff","{cc}"]"#), &[(&cc, -1.0), (&kk, 1.0), (&s, 1.0)]);
            m.r(&format!("cat{k}_{j}"), &format!(r#"["*","kcat","{cc}"]"#), &[(&cc, -1.0), (&kk, 1.0), (&p, 1.0)]);
        }
    }
    m
}

#[test]
fn conserved_totals_are_kept() {
    // 2 + 4n states in one block: n = 3 dense, n = 6 sparse; substrates up to 1e9, free kinase down to 1e-9. The
    // last two: the continuation's steps at large h without the bordered system left the totals by 2e-2 and 0.5.
    let cases: [(usize, [f64; 7]); 6] = [
        (3, [1e7, 0.1, 1.0, 1.0, 1.0, 0.2, 1e-3]),
        (3, [1e8, 0.1, 1.0, 1.0, 1.0, 0.2, 1e-3]),
        (6, [1e7, 0.1, 1.0, 1.0, 1.0, 0.2, 1e-3]),
        (6, [1e8, 0.1, 1.0, 1.0, 1.0, 0.2, 1e-3]),
        (3, [1634835.439790596, 0.029440929368809092, 16.076722003974446, 4.924870745997316, 1.024631353729805,
             0.15066227325619624, 0.00012693386102525806]),
        (6, [134845.52074575349, 0.22852074671587816, 0.15001465330228014, 5.446985018091432, 0.8053739433232766,
             0.32232246099224815, 0.0006975735967954035]),
    ];
    for (n, rates) in cases {
        let m = kinase(n, rates);
        let c = m.compile();
        let (y, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
        assert!(info.accepted[0], "n {n} {rates:?}: {:?}", info.reason);
        for k in 1..=2 {
            let total = state(&m, &y, &format!("K{k}"))
                + (0..n).map(|j| state(&m, &y, &format!("C{k}_{j}"))).sum::<f64>();
            assert!((total - 1.0).abs() <= 1e-12, "n {n} {rates:?} K{k}: total {total:e}");
        }
    }
}

// ---- stability at mixed scales ----

/// n states X_i on a ring, exchanging with both neighbours at 1; each X_i bound into Y_i at 1, released at 1e12
/// (Y_i ~ 1e-12 X_i: rows and columns at 1e12 next to rates of 1e-3). X_0 is lost at d (d < 0: a gain); or, with
/// `law`, converted to B at d and B back at 2e-3 (ΣX + ΣY + B conserved). The guess is a rest state: 0, or X_i = a,
/// Y_i = a / 1e12, B = d a / 2e-3.
const RELEASE: f64 = 1e12;
fn ring(n: usize, d: f64, law: bool) -> M {
    let mut m = M::default();
    m.c("kx", 1.0);
    m.c("kb", 1.0);
    m.c("ku", RELEASE);
    m.c("d", d);
    m.c("d2", 2e-3);
    let a = if law { 1e-3 } else { 0.0 };
    for i in 0..n {
        m.s(&format!("X{i}"), a);
        m.s(&format!("Y{i}"), a / RELEASE);
    }
    for i in 0..n {
        let (x, x1, y) = (format!("X{i}"), format!("X{}", (i + 1) % n), format!("Y{i}"));
        m.r(&format!("fw{i}"), &format!(r#"["*","kx","{x}"]"#), &[(&x, -1.0), (&x1, 1.0)]);
        m.r(&format!("bw{i}"), &format!(r#"["*","kx","{x1}"]"#), &[(&x1, -1.0), (&x, 1.0)]);
        m.r(&format!("bind{i}"), &format!(r#"["*","kb","{x}"]"#), &[(&x, -1.0), (&y, 1.0)]);
        m.r(&format!("free{i}"), &format!(r#"["*","ku","{y}"]"#), &[(&y, -1.0), (&x, 1.0)]);
    }
    if law {
        m.s("B", d * a / 2e-3);
        m.r("out", r#"["*","d","X0"]"#, &[("X0", -1.0), ("B", 1.0)]);
        m.r("back", r#"["*","d2","B"]"#, &[("B", -1.0), ("X0", 1.0)]);
    } else {
        m.r("out", r#"["*","d","X0"]"#, &[("X0", -1.0)]);
    }
    m
}

/// The largest real part of the slow eigenvalues of `ring` (without the 0 of the conservation law), from the
/// system with Y_i at their quasi-steady state Y_i = X_i / 1e12: x' = (ring Laplacian - d e0 e0^T) x / (1 + 1e-12),
/// with B. Its entries are O(1); the fast modes change the slow ones by O(1e-12).
fn ring_slowest(n: usize, d: f64, law: bool) -> f64 {
    let k = n + law as usize;
    let s = 1.0 / (1.0 + 1.0 / RELEASE);
    let a = faer::Mat::<f64>::from_fn(k, k, |i, j| {
        if i == n || j == n {
            // B
            return match (i == n, j == n) {
                (true, true) => -2e-3,
                (true, false) if j == 0 => d * s,
                (false, true) if i == 0 => 2e-3 * s,
                _ => 0.0,
            };
        }
        let lap = if i == j { -2.0 } else if (i + 1) % n == j || (j + 1) % n == i { 1.0 } else { 0.0 };
        (lap - if i == 0 && j == 0 { d } else { 0.0 }) * s
    });
    let ev = a.eigenvalues().unwrap();
    ev.iter().map(|c| c.re).filter(|&r| !law || r.abs() > 1e-9).fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn a_stable_rest_state_at_mixed_scales_is_stable() {
    // |J| ~ 1e12, slowest mode ~ -1e-4: the QR algorithm on J places it only to about eps |J| ~ 1e-4
    for (n, law) in [(4, false), (9, false), (4, true), (8, true)] {
        let c = ring(n, 1e-3, law).compile();
        let (_, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
        let (got, want) = (info.max_real_eigenvalue[0], ring_slowest(n, 1e-3, law));
        assert!(want < 0.0);
        assert!(info.accepted[0], "n {n} law {law}: {:?} (largest real eigenvalue {got:e}, want {want:e})", info.reason);
        assert!((got - want).abs() <= 1e-6 * want.abs(), "n {n} law {law}: {got:e} vs {want:e}");
    }
}

#[test]
fn an_unstable_rest_state_at_mixed_scales_is_refused() {
    // the same ring with a slow gain: 0 is a rest state with a slow growing mode
    for n in [4, 9] {
        let c = ring(n, -1e-3, false).compile();
        let (_, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
        let (got, want) = (info.max_real_eigenvalue[0], ring_slowest(n, -1e-3, false));
        assert!(want > 0.0);
        assert!(!info.accepted[0], "n {n}: accepted (largest real eigenvalue {got:e})");
        assert!((got - want).abs() <= 1e-6 * want, "n {n}: {got:e} vs {want:e}");
    }
}

// ---- the physical rest state ----

/// P made at c, lost at dd, phosphorylated at each site i at s P / (1 + rho P) into X_i, dephosphorylated at
/// e X_i / (1 + sig X_i), X_i lost at dd + dp_i. From P = 0.7, X_i = 0.3.
fn saturating(c: f64, dd: f64, s: f64, rho: f64, e: f64, sig: f64, dp: &[f64]) -> M {
    let mut m = M::default();
    for (k, v) in [("C", c), ("D", dd), ("S", s), ("rho", rho), ("E", e), ("sig", sig)] {
        m.c(k, v);
    }
    m.s("P", 0.7);
    m.r("tl", r#""C""#, &[("P", 1.0)]);
    m.r("pd", r#"["*","D","P"]"#, &[("P", -1.0)]);
    for (i, &v) in dp.iter().enumerate() {
        let x = format!("X{i}");
        m.c(&format!("Dp{i}"), v);
        m.s(&x, 0.3);
        m.r(&format!("ph{i}"), r#"["/",["*","S","P"],["+",1.0,["*","rho","P"]]]"#, &[("P", -1.0), (&x, 1.0)]);
        m.r(&format!("de{i}"), &format!(r#"["/",["*","E","{x}"],["+",1.0,["*","sig","{x}"]]]"#), &[(&x, -1.0), ("P", 1.0)]);
        m.r(&format!("xd{i}"), &format!(r#"["*",["+","D","Dp{i}"],"{x}"]"#), &[(&x, -1.0)]);
    }
    m
}

/// The non-negative rest state of `saturating`, by bisection: for P >= 0 each X_i >= 0 solves
/// a = e X / (1 + sig X) + k X (a = s P / (1 + rho P), k = dd + dp_i; decreasing in X, one root), and P solves
/// c = dd P + Σ k_i X_i(P) (increasing in P, one root).
fn saturating_rest(c: f64, dd: f64, s: f64, rho: f64, e: f64, sig: f64, dp: &[f64]) -> (f64, Vec<f64>) {
    fn bisect(mut lo: f64, mut hi: f64, g: impl Fn(f64) -> f64) -> f64 {
        // g(lo) > 0 > g(hi)
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if g(mid) > 0.0 { lo = mid } else { hi = mid }
        }
        0.5 * (lo + hi)
    }
    let xs = |p: f64| -> Vec<f64> {
        let a = s * p / (1.0 + rho * p);
        dp.iter().map(|&v| bisect(0.0, a / (dd + v) + 1.0, |x| a - e * x / (1.0 + sig * x) - (dd + v) * x)).collect()
    };
    let p = bisect(0.0, c / dd + 1.0, |p| c - dd * p - dp.iter().zip(xs(p)).map(|(&v, x)| (dd + v) * x).sum::<f64>());
    (p, xs(p))
}

#[test]
fn the_rest_state_is_the_physical_one() {
    // the rate balances also hold at negative amounts (X_i < 0, past the pole of the saturation): a large step
    // from the start reached them
    let cases: [(f64, f64, f64, f64, f64, f64, &[f64]); 2] = [
        (6569.027150321613, 0.0307516266492584, 0.3869819467138639, 68.00800544514746, 1.917976195053157, 95.24832330147377, &[0.04620827493540589]),
        (671.172998742145, 0.19155822821305055, 0.4490269172769938, 85.83796356043297, 7.310362454387586, 93.87669047102398,
         &[1.7240886923561995, 0.11877174415180823, 0.17596709284669312, 0.050624729857005085]),
    ];
    for (k, &(c0, dd, s, rho, e, sig, dp)) in cases.iter().enumerate() {
        let m = saturating(c0, dd, s, rho, e, sig, dp);
        let c = m.compile();
        let (y, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
        assert!(info.accepted[0], "case {k}: {:?}", info.reason);
        let (p, xs) = saturating_rest(c0, dd, s, rho, e, sig, dp);
        let got = state(&m, &y, "P");
        assert!((got - p).abs() <= 1e-9 * p, "case {k} P: {got} vs {p}");
        for (i, x) in xs.iter().enumerate() {
            let got = state(&m, &y, &format!("X{i}"));
            assert!((got - x).abs() <= 1e-9 * x, "case {k} X{i}: {got} vs {x}");
        }
    }
}

// ---- stalled continuation, rounds of initial assignments ----

/// One protein of `cross`: mRNA made at a, lost at b; protein made at c R, lost at dd; its sites phosphorylated at
/// the other protein's Kt, dephosphorylated at e, lost at dd + dp_s; activity weights beta0 (total) and betas.
struct Prot {
    a: f64,
    b: f64,
    c: f64,
    dd: f64,
    e: f64,
    ck: f64,
    beta0: f64,
    betas: &'static [f64],
    dp: &'static [f64],
}

/// Two proteins phosphorylating each other's sites: Kt_i = ck_i act_i, act_i = (beta0 Ptot_i / Ptot0_i +
/// Σ_s beta_s X_s / x0_s) / (beta0 + Σ beta_s), with initial assignments Ptot0_i := P_i + Σ X_s, x0_s := X_s.
fn cross(p: [&Prot; 2]) -> M {
    let mut m = M::default();
    let mut tot_assign = vec![];
    let mut act_assign = vec![];
    let mut kt_assign = vec![];
    for i in 1..=2 {
        let (q, o) = (p[i - 1], 3 - i);
        for (k, v) in [("A", q.a), ("B", q.b), ("C", q.c), ("D", q.dd), ("E", q.e), ("ck", q.ck), ("b0_", q.beta0)] {
            m.c(&format!("{k}{i}"), v);
        }
        m.c(&format!("Pt0_{i}"), 1.0);
        m.s(&format!("R{i}"), 1.0);
        m.s(&format!("P{i}"), 0.7);
        let (r, pp) = (format!("R{i}"), format!("P{i}"));
        m.r(&format!("tx{i}"), &format!(r#""A{i}""#), &[(&r, 1.0)]);
        m.r(&format!("md{i}"), &format!(r#"["*","B{i}","{r}"]"#), &[(&r, -1.0)]);
        m.r(&format!("tl{i}"), &format!(r#"["*","C{i}","{r}"]"#), &[(&pp, 1.0)]);
        m.r(&format!("pd{i}"), &format!(r#"["*","D{i}","{pp}"]"#), &[(&pp, -1.0)]);
        let mut num = vec![format!(r#"["/",["*","b0_{i}","Pt{i}"],"Pt0_{i}"]"#)];
        let mut den = vec![format!(r#""b0_{i}""#)];
        let mut tot = vec![format!(r#""{pp}""#)];
        for (s, (&b, &dp)) in q.betas.iter().zip(q.dp).enumerate() {
            let x = format!("X{i}_{s}");
            m.s(&x, 0.3 / q.betas.len() as f64);
            m.c(&format!("b{i}_{s}"), b);
            m.c(&format!("Dp{i}_{s}"), dp);
            m.c(&format!("x0_{i}_{s}"), 1.0);
            m.r(&format!("ph{i}{s}"), &format!(r#"["*","Kt{o}","{pp}"]"#), &[(&pp, -1.0), (&x, 1.0)]);
            m.r(&format!("de{i}{s}"), &format!(r#"["*","E{i}","{x}"]"#), &[(&x, -1.0), (&pp, 1.0)]);
            m.r(&format!("xd{i}{s}"), &format!(r#"["*",["+","D{i}","Dp{i}_{s}"],"{x}"]"#), &[(&x, -1.0)]);
            num.push(format!(r#"["/",["*","b{i}_{s}","{x}"],"x0_{i}_{s}"]"#));
            den.push(format!(r#""b{i}_{s}""#));
            tot.push(format!(r#""{x}""#));
            m.initial_assignments.push((format!("x0_{i}_{s}"), format!(r#""{x}""#)));
        }
        let sum = |v: &[String]| format!(r#"["+",{}]"#, v.join(","));
        tot_assign.push((format!("Pt{i}"), sum(&tot)));
        act_assign.push((format!("act{i}"), format!(r#"["/",{},{}]"#, sum(&num), sum(&den))));
        kt_assign.push((format!("Kt{i}"), format!(r#"["*","ck{i}","act{i}"]"#)));
        m.initial_assignments.push((format!("Pt0_{i}"), sum(&tot)));
    }
    m.assignments = tot_assign.into_iter().chain(act_assign).chain(kt_assign).collect();
    m
}

/// The self-consistent rest state of `cross` (act_i = 1 there, so Kt_i = ck_i): R = a / b, X_s = Kt_o P / (e + dd
/// + dp_s), P = c R / (dd + n Kt_o - e Σ_s Kt_o / (e + dd + dp_s)).
fn cross_rest(p: [&Prot; 2]) -> Vec<(String, f64)> {
    let mut out = vec![];
    for i in 1..=2 {
        let (q, kt) = (p[i - 1], p[2 - i].ck);
        let r = q.a / q.b;
        let n = q.dp.len() as f64;
        let pp = q.c * r / (q.dd + n * kt - q.e * q.dp.iter().map(|&v| kt / (q.e + q.dd + v)).sum::<f64>());
        out.push((format!("R{i}"), r));
        out.push((format!("P{i}"), pp));
        for (s, &v) in q.dp.iter().enumerate() {
            out.push((format!("X{i}_{s}"), kt * pp / (q.e + q.dd + v)));
        }
    }
    out
}

const STALL: [Prot; 2] = [
    Prot {
        a: 0.0011904955722450495,
        b: 0.07640008481746405,
        c: 17.39656578988089,
        dd: 0.00038221460034229765,
        e: 0.0004282817116232147,
        ck: 1.4521644273870955,
        beta0: 0.24464797397907762,
        betas: &[0.16617431982853573, 0.1572246253816923, 0.41649480717731957, 0.015458273633374691],
        dp: &[5.595986196785577, 0.001233474860874113, 0.05040519832548681, 0.0025468353984882002],
    },
    Prot {
        a: 0.18375536146082966,
        b: 0.0011242992014227765,
        c: 17.155890751288243,
        dd: 0.023285822062002786,
        e: 0.00013126112473058114,
        ck: 0.018727825375913627,
        beta0: 0.5406559403934555,
        betas: &[0.4593440596065445],
        dp: &[8.9730604781043],
    },
];

const SETTLE: [Prot; 2] = [
    Prot {
        a: 1.1561424366611759,
        b: 0.003346396587937408,
        c: 72.00985204702259,
        dd: 0.0003806604533053462,
        e: 0.01779579895123046,
        ck: 3.2596902594572432,
        beta0: 0.5049294773439106,
        betas: &[0.49507052265608936],
        dp: &[0.27841266873766535],
    },
    Prot {
        a: 2.7688714595799704,
        b: 0.0002619801961299369,
        c: 122.49164187192348,
        dd: 0.5225345968999212,
        e: 0.0005173262924478027,
        ck: 0.31389400987343835,
        beta0: 0.46492456859824044,
        betas: &[0.5350754314017596],
        dp: &[0.002645799637865419],
    },
];

fn check_cross(name: &str, p: [&Prot; 2]) {
    let m = cross(p);
    let c = m.compile();
    let (y, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
    assert!(info.accepted[0], "{name}: {:?}", info.reason);
    for (id, want) in cross_rest(p) {
        let got = state(&m, &y, &id);
        assert!((got - want).abs() <= 1e-9 * want, "{name} {id}: {got} vs {want}");
    }
}

#[test]
fn a_stalled_continuation_goes_on_by_integration() {
    // the continuation's residual cannot fall on the way to this rest state (its step control refuses a rise)
    check_cross("stall", [&STALL[0], &STALL[1]]);
}

#[test]
fn a_settled_round_is_kept_at_its_own_residual() {
    // the rounds of initial assignments change no state by more than tol at round k, but Ptot0 evaluated again
    // from that round leaves a residual above tol: the rounds go on
    check_cross("settle", [&SETTLE[0], &SETTLE[1]]);
}

/// The rounding floor of the residual test (owner decision 2026-12-27, ACCEPTANCE.md): y' = a - b y with
/// a = 2.467e17, b = 1.002e8 rests at 2.462e9, where the rate's two terms are 2.5e17 and cannot cancel below their
/// rounding: no floating-point y within 40 ulps of a / b has |a - fl(b y)| below 32 (checked in Python), so none
/// has |y'| <= 1e-8. The floor `10 eps |b| |y|` (about 548) accepts it, reported as
/// `rounding_floor`; a state of unit terms beside it (z' = 1 - z) keeps the bound tol; a state with no rest state
/// (w' = 1, no Jacobian) is still refused.
#[test]
fn rest_state_at_the_rounding_floor_is_accepted_and_reported() {
    let mut m = M::default();
    m.c("a", 2.4671921154411187e17);
    m.c("b", 100210605.33511105);
    m.s("y", 1e9);
    m.s("z", 0.5);
    m.r("prod", r#""a""#, &[("y", 1.0)]);
    m.r("loss", r#"["*","b","y"]"#, &[("y", -1.0)]);
    m.r("zprod", "1.0", &[("z", 1.0)]);
    m.r("zloss", r#""z""#, &[("z", -1.0)]);
    let c = m.compile();
    let (y, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
    assert!(info.accepted[0], "{:?}", info.reason);
    assert!(info.rounding_floor[0] && info.rate_ok[0]);
    assert!(info.max_abs_rate[0] > 1e-8, "{}", info.max_abs_rate[0]);
    let (yy, zz) = (state(&m, &y, "y"), state(&m, &y, "z"));
    let rest = 2.4671921154411187e17 / 100210605.33511105;
    assert!((yy - rest).abs() <= 64.0 * f64::EPSILON * rest, "{yy} vs {rest}");
    assert!((zz - 1.0).abs() <= 1e-8, "{zz}");
    let iy = m.states.iter().position(|(s, _)| s == "y").unwrap();
    let iz = m.states.iter().position(|(s, _)| s == "z").unwrap();
    let want = 10.0 * f64::EPSILON * 100210605.33511105 * yy;
    assert!((info.rate_bound[iy][0] - want).abs() <= 1e-12 * want, "{} vs {want}", info.rate_bound[iy][0]);
    assert_eq!(info.rate_bound[iz][0], 1e-8);

    let mut m = M::default();
    m.s("w", 0.0);
    m.r("wprod", "1.0", &[("w", 1.0)]);
    let c = m.compile();
    let (_, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
    assert!(!info.accepted[0] && !info.rate_ok[0] && !info.rounding_floor[0], "{:?}", info.reason);
}
