//! The overdetermined-model check (10601): the model's equations must not outnumber what they can determine.
//!
//! The specifications (L2V2 onwards, section 4.11.5; L3 section 4.11.5) build a bipartite graph: one vertex per
//! equation (a species changed by reactions, every rule, every kinetic law) and one per variable (a non-constant
//! compartment, species or parameter, a reaction; in Level 3 a non-constant species reference), an edge where an
//! equation can determine a variable. The model is overdetermined if a maximum matching leaves an equation unmatched.
//!
//! The vertex and edge sets here are libSBML 5.22's (`OverDeterminedCheck.cpp`), which differ from the
//! specification's text in a few places; they are written down so that the verdicts can be compared:
//!
//! - the check runs only when the model has an algebraic rule with math (without one, nothing is checked);
//! - equations: each species that is neither a boundary condition nor constant and appears as a reactant or product
//!   of a reaction with a kinetic law (once), then every rule, then every kinetic law;
//! - variables: non-constant compartments, species and parameters (in Level 1 all of them), the reactions with a
//!   kinetic law, and in Level 3 the reactants' and products' species references with `constant="false"` (their
//!   `id`, possibly empty); counted with repeats for the first test below, matched by name;
//! - edges: a species equation to its species; an assignment or rate rule to its variable; every rule (rate rules
//!   too, which the specification leaves out) to each name in its math that is a variable; a kinetic law to its
//!   reaction and to each name in its math that is a variable (a local parameter's name included, which then means
//!   the model's component of that id); "a name" is libSBML's `ASTNode_isName`: a `<ci>` not at the head of an
//!   `<apply>`, a `<bvar>`'s `<ci>`, and the time and avogadro `<csymbol>`s by their text;
//! - more equations than variables (counted with repeats) is overdetermined without matching.
//!
//! The matching is a maximum matching (Hopcroft-Karp, `O(E sqrt(V))`). libSBML 5.22 instead runs a greedy matching
//! followed by a layered search that can stop early or report a cycle; on graphs where that search does not find
//! the maximum matching its verdict differs from the specification's (the gate lists such documents).
//!
//! Level 1 math is the `formula` attribute in Level 1 infix: its names are the identifiers not followed by `(` and
//! not one of libSBML's constants (`exponentiale`, `false`, `pi`, `true`, any case).

use std::collections::{HashMap, HashSet};

use super::doc::{boolean, Doc, Model, RuleKind, N};
use super::math::MATHML;
use super::Log;

/// The rules of this module.
pub const RULES: &[u32] = &[10601];

const SYMBOLS: &str = "http://www.sbml.org/sbml/symbols/";
const NIL: u32 = u32::MAX;

/// Runs the check on the document's model.
pub fn check(d: &Doc, log: &mut Log) {
    let Some(m) = &d.model else { return };
    if !m.rules.iter().any(|r| r.kind == RuleKind::Algebraic && has_math(d, r.el.node, r.math.as_ref().and_then(|x| x.root.as_ref()).is_some())) {
        return;
    }
    let g = Graph::build(d, m);
    if g.adj.len() > g.var_count || max_matching(&g.adj, g.n_vars) < g.adj.len() {
        log.add(
            10601,
            m.el.pos(),
            format!(
                "the model is overdetermined: {} equations, {} variables, and a maximum matching leaves an equation unmatched",
                g.adj.len(),
                g.var_count
            ),
        );
    }
}

/// libSBML's `isSetMath` of a rule or kinetic law: Level 1 a `formula` attribute, else a readable `<math>`.
fn has_math(d: &Doc, n: N, read: bool) -> bool {
    if d.level == 1 {
        n.attribute("formula").is_some_and(|f| !f.trim().is_empty())
    } else {
        read
    }
}

/// The equation graph.
struct Graph {
    /// Per equation, the variables (indices) it can determine.
    adj: Vec<Vec<u32>>,
    /// Distinct variable names.
    n_vars: usize,
    /// Variables counted as libSBML counts them (with repeats).
    var_count: usize,
}

impl Graph {
    fn build<'a>(d: &Doc<'a>, m: &Model<'a>) -> Graph {
        let l1 = d.level == 1;
        let flag = |n: N, k: &str, dflt: bool| n.attribute(k).and_then(boolean).unwrap_or(dflt);
        // variables
        let mut vars: HashMap<&'a str, u32> = HashMap::new();
        let mut var_count = 0;
        let mut add_var = |id: &'a str, vars: &mut HashMap<&'a str, u32>| {
            var_count += 1;
            let k = vars.len() as u32;
            vars.entry(id).or_insert(k);
        };
        for c in &m.compartments {
            if l1 || !flag(c.el.node, "constant", true) {
                add_var(c.el.id(), &mut vars);
            }
        }
        for s in &m.species {
            if l1 || !flag(s.el.node, "constant", false) {
                add_var(s.el.id(), &mut vars);
            }
        }
        for p in &m.parameters {
            if l1 || !flag(p.el.node, "constant", true) {
                add_var(p.el.id(), &mut vars);
            }
        }
        for r in &m.reactions {
            if r.kinetic_law.is_some() {
                add_var(r.el.id(), &mut vars);
            }
            if d.level > 2 {
                for s in r.reactants.iter().chain(&r.products) {
                    if !flag(s.el.node, "constant", false) {
                        add_var(s.el.id(), &mut vars);
                    }
                }
            }
        }
        let var = |id: &str| vars.get(id).copied();
        let mut adj: Vec<Vec<u32>> = vec![];
        // species changed by reactions (each once)
        let mut seen: HashSet<&str> = HashSet::new();
        for r in m.reactions.iter().filter(|r| r.kinetic_law.is_some()) {
            for sr in r.reactants.iter().chain(&r.products) {
                let Some(s) = sr.species.and_then(|id| d.species(id)) else { continue };
                let n = s.el.node;
                if flag(n, "boundaryCondition", false) || (!l1 && flag(n, "constant", false)) {
                    continue;
                }
                if seen.insert(s.el.id()) {
                    adj.push(var(s.el.id()).into_iter().collect());
                }
            }
        }
        let mut names = vec![];
        // rules
        for r in &m.rules {
            let mut e = vec![];
            if r.kind != RuleKind::Algebraic {
                e.extend(r.variable.and_then(var));
            }
            names.clear();
            math_names(d, r.el.node, &mut names);
            e.extend(names.iter().filter_map(|n| var(n)));
            adj.push(e);
        }
        // kinetic laws
        for r in &m.reactions {
            let Some(kl) = &r.kinetic_law else { continue };
            let mut e: Vec<u32> = var(r.el.id()).into_iter().collect();
            names.clear();
            math_names(d, kl.el.node, &mut names);
            e.extend(names.iter().filter_map(|n| var(n)));
            adj.push(e);
        }
        for e in &mut adj {
            e.sort_unstable();
            e.dedup();
        }
        Graph { adj, n_vars: vars.len(), var_count }
    }
}

/// The names in an element's math (libSBML's `getListOfNodes(ASTNode_isName)`), in Level 1 from its `formula`.
fn math_names<'a>(d: &Doc, n: N<'a>, out: &mut Vec<&'a str>) {
    if d.level == 1 {
        if let Some(f) = n.attribute("formula") {
            l1_names(f, out);
        }
        return;
    }
    let Some(math) = n.children().find(|c| c.is_element() && c.tag_name().name() == "math") else { return };
    let Some(top) = math.children().find(|c| c.is_element()) else { return };
    let mut stack = vec![top];
    while let Some(e) = stack.pop() {
        let tag = e.tag_name();
        let in_mathml = tag.namespace() == Some(MATHML);
        let head = || e.parent().is_some_and(|p| p.tag_name().name() == "apply" && p.children().find(|c| c.is_element()) == Some(e));
        match tag.name() {
            "ci" if in_mathml => {
                if !head() {
                    out.push(e.text().unwrap_or("").trim());
                }
                continue;
            }
            "csymbol" if in_mathml => {
                let url = e.attribute("definitionURL").unwrap_or("");
                if matches!(url.strip_prefix(SYMBOLS), Some("time" | "avogadro")) && !head() {
                    out.push(e.text().unwrap_or("").trim());
                }
                continue;
            }
            "annotation" | "annotation-xml" if in_mathml => continue,
            _ => {}
        }
        // children in reverse so that names come out in document order
        let kids: Vec<N<'a>> = e.children().filter(|c| c.is_element()).collect();
        stack.extend(kids.into_iter().rev());
    }
}

/// The names of a Level 1 infix formula: identifiers not called as functions and not libSBML's constants.
fn l1_names<'a>(f: &'a str, out: &mut Vec<&'a str>) {
    let b = f.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let name = &f[s..i];
            let mut j = i;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            let call = j < b.len() && b[j] == b'(';
            let constant = ["exponentiale", "false", "pi", "true"].iter().any(|k| k.eq_ignore_ascii_case(name));
            if !call && !constant {
                out.push(name);
            }
        } else if c.is_ascii_digit() || c == b'.' {
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                if j < b.len() && b[j].is_ascii_digit() {
                    i = j;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
}

/// The size of a maximum matching of the bipartite graph (equations `adj`, variables `0..nv`): Hopcroft-Karp with a
/// greedy start, breadth-first layers from the free equations and an explicit-stack depth-first search along them.
fn max_matching(adj: &[Vec<u32>], nv: usize) -> usize {
    let ne = adj.len();
    let mut match_e = vec![NIL; ne];
    let mut match_v = vec![NIL; nv];
    let mut size = 0;
    for (e, vs) in adj.iter().enumerate() {
        if let Some(&v) = vs.iter().find(|&&v| match_v[v as usize] == NIL) {
            match_v[v as usize] = e as u32;
            match_e[e] = v;
            size += 1;
        }
    }
    let mut dist = vec![NIL; ne];
    let mut queue: Vec<u32> = Vec::with_capacity(ne);
    let mut next = vec![0u32; ne];
    let mut stack: Vec<u32> = vec![];
    while size < ne {
        queue.clear();
        for e in 0..ne {
            if match_e[e] == NIL {
                dist[e] = 0;
                queue.push(e as u32);
            } else {
                dist[e] = NIL;
            }
        }
        let mut found = false;
        let mut h = 0;
        while h < queue.len() {
            let e = queue[h] as usize;
            h += 1;
            for &v in &adj[e] {
                let w = match_v[v as usize];
                if w == NIL {
                    found = true;
                } else if dist[w as usize] == NIL {
                    dist[w as usize] = dist[e] + 1;
                    queue.push(w);
                }
            }
        }
        if !found {
            break;
        }
        next.fill(0);
        for s in 0..ne {
            if match_e[s] != NIL {
                continue;
            }
            stack.clear();
            stack.push(s as u32);
            'dfs: while let Some(&e) = stack.last() {
                let e = e as usize;
                while (next[e] as usize) < adj[e].len() {
                    let v = adj[e][next[e] as usize];
                    next[e] += 1;
                    let w = match_v[v as usize];
                    if w == NIL {
                        // augment: each equation on the stack takes the variable it went through
                        for &x in stack.iter().rev() {
                            let x = x as usize;
                            let y = adj[x][next[x] as usize - 1];
                            match_e[x] = y;
                            match_v[y as usize] = x as u32;
                        }
                        size += 1;
                        break 'dfs;
                    }
                    if dist[w as usize] != NIL && dist[w as usize] == dist[e] + 1 {
                        stack.push(w);
                        continue 'dfs;
                    }
                }
                dist[e] = NIL;
                stack.pop();
            }
        }
    }
    size
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Maximum matching size by trying every assignment (small graphs).
    fn brute(adj: &[Vec<u32>], nv: usize) -> usize {
        fn go(adj: &[Vec<u32>], e: usize, used: &mut Vec<bool>) -> usize {
            if e == adj.len() {
                return 0;
            }
            let mut best = go(adj, e + 1, used);
            for &v in &adj[e] {
                if !used[v as usize] {
                    used[v as usize] = true;
                    best = best.max(1 + go(adj, e + 1, used));
                    used[v as usize] = false;
                }
            }
            best
        }
        go(adj, 0, &mut vec![false; nv])
    }

    #[test]
    fn matching_equals_brute_force() {
        // small random graphs (a fixed linear congruential sequence)
        let mut x: u64 = 20261228;
        let mut rnd = |n: u64| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        for _ in 0..3000 {
            let ne = rnd(8) as usize;
            let nv = 1 + rnd(8) as usize;
            let adj: Vec<Vec<u32>> = (0..ne)
                .map(|_| {
                    let mut e: Vec<u32> = (0..rnd(4)).map(|_| rnd(nv as u64) as u32).collect();
                    e.sort_unstable();
                    e.dedup();
                    e
                })
                .collect();
            assert_eq!(max_matching(&adj, nv), brute(&adj, nv), "{adj:?} {nv}");
        }
    }

    #[test]
    fn matching_needs_long_augmenting_paths() {
        // e_i -> {v_i, v_{i+1}}, greedy takes v_i ... except e_0 starts on v_1: a chain of reassignments
        let n = 2000;
        let mut adj: Vec<Vec<u32>> = (0..n).map(|i| vec![i as u32 + 1, i as u32]).collect();
        adj[n - 1] = vec![n as u32 - 1];
        // greedy: e_i takes v_{i+1}; the last equation then needs the whole chain shifted
        adj.iter_mut().take(n - 1).for_each(|e| e.sort_unstable_by(|a, b| b.cmp(a)));
        let adj: Vec<Vec<u32>> = adj;
        assert_eq!(max_matching(&adj, n), n);
    }

    fn only_overdetermined(doc: &str) -> Vec<u32> {
        let o = crate::validate::Options {
            identifier: false,
            general: false,
            sbo: false,
            mathml: false,
            units: false,
            strict_units: false,
            overdetermined: true,
            modeling_practice: false,
        };
        crate::validate::validate(doc, &o).iter().map(|i| i.id).collect()
    }

    const MML: &str = r#"xmlns="http://www.w3.org/1998/Math/MathML""#;

    fn l3(params: &str, rules: &str, reactions: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="m">
            <listOfCompartments><compartment id="c" size="1" spatialDimensions="3" constant="true"/></listOfCompartments>
            <listOfSpecies><species id="S" compartment="c" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/></listOfSpecies>
            <listOfParameters>{params}</listOfParameters><listOfRules>{rules}</listOfRules>{reactions}</model></sbml>"#
        )
    }

    fn p(id: &str, constant: bool) -> String {
        format!(r#"<parameter id="{id}" value="1" constant="{constant}"/>"#)
    }

    fn alg(body: &str) -> String {
        format!("<algebraicRule><math {MML}>{body}</math></algebraicRule>")
    }

    #[test]
    fn no_algebraic_rule_no_check() {
        // two assignment rules for one variable and nothing else: not checked without an algebraic rule
        let r = format!(r#"<assignmentRule variable="x"><math {MML}><cn>1</cn></math></assignmentRule>"#);
        assert!(only_overdetermined(&l3(&p("x", false), &format!("{r}{r}"), "")).is_empty());
        // the same with an algebraic rule of no variables: 3 equations, 1 variable
        assert_eq!(only_overdetermined(&l3(&p("x", false), &format!("{r}{r}{}", alg("<cn>0</cn>")), "")), [10601]);
    }

    #[test]
    fn names_as_libsbml_sees_them() {
        // the time csymbol is a name by its text: a variable called "t" is in the rule's equation
        let t = r#"<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> t </csymbol>"#;
        assert!(only_overdetermined(&l3(&p("t", false), &alg(t), "")).is_empty());
        // a function call's head is not a name; a semantics annotation is not math
        let call = "<apply><ci> t </ci><cn>1</cn></apply>";
        assert_eq!(only_overdetermined(&l3(&p("t", false), &alg(call), "")), [10601]);
        let sem = r#"<semantics><cn>1</cn><annotation-xml encoding="x"><ci> t </ci></annotation-xml></semantics>"#;
        assert_eq!(only_overdetermined(&l3(&p("t", false), &alg(sem), "")), [10601]);
        // a constant parameter is no variable
        assert_eq!(only_overdetermined(&l3(&p("t", true), &alg("<ci> t </ci>"), "")), [10601]);
    }

    #[test]
    fn rate_rule_math_and_species_references() {
        // a rate rule's math gives edges too (libSBML's graph, not the specification's): the rate rule for x can
        // take y, which leaves x to the algebraic rule
        let rate = format!(r#"<rateRule variable="x"><math {MML}><ci> y </ci></math></rateRule>"#);
        let two = format!("{}{}", p("x", false), p("y", false));
        assert!(only_overdetermined(&l3(&two, &format!("{rate}{}", alg("<ci> x </ci>")), "")).is_empty());
        // a non-constant species reference without an id is a variable vertex (counted), no edge reaches it
        let rx = |c: &str| {
            format!(
                r#"<listOfReactions><reaction id="r" reversible="false"><listOfProducts><speciesReference species="S" stoichiometry="1" constant="{c}"/></listOfProducts><kineticLaw><math {MML}><cn>1</cn></math></kineticLaw></reaction></listOfReactions>"#
            )
        };
        // equations: S, the rule, the kinetic law; variables: S, r (+ the reference)
        assert_eq!(only_overdetermined(&l3("", &alg("<ci> S </ci>"), &rx("true"))), [10601]);
        assert_eq!(only_overdetermined(&l3("", &alg("<ci> S </ci>"), &rx("false"))), [10601]);
    }

    /// An invented model: `ns` species, `nr` mass-action reactions, `nx` non-constant parameters bound by a chain of
    /// algebraic rules (`0 = x_{i+1} - x_i`, the last `0 = x_{nx-1} - S0`) whose first-come matching needs one
    /// augmenting path through the whole chain.
    fn big(ns: usize, nr: usize, nx: usize) -> String {
        let mut x = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="big"><listOfCompartments><compartment id="cell" spatialDimensions="3" size="1" constant="true"/></listOfCompartments><listOfSpecies>"#,
        );
        for i in 0..ns {
            x += &format!(r#"<species id="S{i}" compartment="cell" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>"#);
        }
        x += "</listOfSpecies><listOfParameters>";
        for r in 0..nr {
            x += &format!(r#"<parameter id="k{r}" value="0.1" constant="true"/>"#);
        }
        for i in 0..nx {
            x += &format!(r#"<parameter id="x{i}" value="1" constant="false"/>"#);
        }
        x += "</listOfParameters><listOfRules>";
        for i in 0..nx - 1 {
            x += &alg(&format!("<apply><minus/><ci> x{} </ci><ci> x{i} </ci></apply>", i + 1));
        }
        x += &alg(&format!("<apply><minus/><ci> x{} </ci><ci> S0 </ci></apply>", nx - 1));
        x += "</listOfRules><listOfReactions>";
        for r in 0..nr {
            let (a, b) = ((r * 7919) % ns, (r * 104729 + 1) % ns);
            x += &format!(
                r#"<reaction id="R{r}" reversible="false"><listOfReactants><speciesReference species="S{a}" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="S{b}" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math {MML}><apply><times/><ci> k{r} </ci><ci> S{a} </ci></apply></math></kineticLaw></reaction>"#
            );
        }
        x + "</listOfReactions></model></sbml>"
    }

    #[test]
    fn large_model_verdicts() {
        assert!(only_overdetermined(&big(500, 1000, 200)).is_empty());
        // one more algebraic rule on the chain's variables: overdetermined
        let doc = big(500, 1000, 200).replace("</listOfRules>", &format!("{}</listOfRules>", alg("<ci> x7 </ci>")));
        assert_eq!(only_overdetermined(&doc), [10601]);
    }

    /// Time of the check alone (graph and matching) on invented large models; run with
    /// `cargo test --release -p pkt-sbml --lib overdetermined_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn overdetermined_timing() {
        for (ns, nr, nx) in [(500, 1000, 200), (5000, 10000, 2000), (50000, 100000, 20000)] {
            let text = big(ns, nr, nx);
            let mut buf = None;
            let mut parsed = crate::validate::read::parse(&text, &mut buf).ok().expect("parse");
            let d = Doc::build(&parsed.xml, &mut parsed.log).expect("doc");
            let mut ts = vec![];
            for _ in 0..11 {
                let mut log = Log::new(3, 2);
                let t = std::time::Instant::now();
                check(&d, &mut log);
                ts.push(t.elapsed().as_secs_f64());
                assert!(log.issues.is_empty());
            }
            ts.sort_by(f64::total_cmp);
            let m = d.model.as_ref().expect("model");
            let t = std::time::Instant::now();
            let g = Graph::build(&d, m);
            let tb = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            assert_eq!(max_matching(&g.adj, g.n_vars), g.adj.len());
            let tm = t.elapsed().as_secs_f64();
            println!(
                "{ns} species, {nr} reactions, {nx} chained algebraic rules: check median {:.3} ms (one run: graph {:.3} ms, matching {:.3} ms)",
                ts[5] * 1e3,
                tb * 1e3,
                tm * 1e3
            );
        }
    }

    #[test]
    fn level1_names() {
        let mut v = vec![];
        l1_names("k1 * S1 / (Km + S1) + pow(x, 2) - 1.5e-3 * Pi + exp (y) + true_x", &mut v);
        assert_eq!(v, ["k1", "S1", "Km", "S1", "x", "y", "true_x"]);
    }
}
