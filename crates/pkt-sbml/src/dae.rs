//! Which variable each algebraic rule determines: the bipartite matching of the SBML specification (the
//! overdetermined-model check's graph, restricted to the algebraic rules and the variables nothing else determines).
//! A rule without a partner makes the model overdetermined or of index above 1, and it is refused.

use std::collections::{HashMap, HashSet};

use roxmltree::Node;

use crate::json::J;
use crate::{unsupported, Error};

fn children<'a, 'i>(m: Node<'a, 'i>, list: &str, item: &str) -> impl Iterator<Item = Node<'a, 'i>> {
    let (list, item) = (list.to_string(), item.to_string());
    m.children()
        .filter(move |c| c.is_element() && c.tag_name().name() == list)
        .flat_map(|c| c.children())
        .filter(move |c| c.is_element() && c.tag_name().name() == item)
}

fn symbols<'a>(e: &'a J, out: &mut Vec<&'a str>) {
    match e {
        J::Str(s) => out.push(s),
        J::Arr(v) => v.iter().skip(1).for_each(|a| symbols(a, out)),
        _ => {}
    }
}

/// One augmenting path from rule `r` (Kuhn's algorithm, iterative).
fn augment(r: usize, adj: &[Vec<usize>], owner: &mut [Option<usize>]) -> bool {
    let mut seen = vec![false; owner.len()];
    // (rule, next candidate)
    let mut stack: Vec<(usize, usize)> = vec![(r, 0)];
    let mut path: Vec<usize> = Vec::new();
    while let Some(&mut (rule, ref mut pos)) = stack.last_mut() {
        let Some(&v) = adj[rule].get(*pos) else {
            stack.pop();
            path.pop();
            continue;
        };
        *pos += 1;
        if std::mem::replace(&mut seen[v], true) {
            continue;
        }
        path.push(v);
        match owner[v] {
            Some(other) => stack.push((other, 0)),
            None => {
                for (&(rule, _), &v) in stack.iter().zip(&path) {
                    owner[v] = Some(rule);
                }
                return true;
            }
        }
    }
    false
}

/// The variable each of the `algebraic` rules (rule number, residual) determines, in their order.
pub(crate) fn matching(
    m: Node,
    l2: bool,
    algebraic: &[(usize, J)],
    assigned: &HashMap<String, J>,
    ruled: &HashMap<String, J>,
    event_targets: &HashSet<String>,
) -> Result<Vec<String>, Error> {
    if algebraic.is_empty() {
        return Ok(vec![]);
    }
    let flag = |n: Node, k: &str, default: bool| match n.attribute(k).map(str::trim) {
        Some("true" | "1") => true,
        Some("false" | "0") => false,
        _ => default,
    };
    // the variables a rule may determine
    let mut free: HashSet<&str> = HashSet::new();
    // Level 2: `constant` of a parameter and a compartment is true where absent
    for (list, item, default) in [("listOfParameters", "parameter", l2), ("listOfCompartments", "compartment", l2), ("listOfSpecies", "species", false)] {
        free.extend(children(m, list, item).filter(|n| !flag(*n, "constant", default)).filter_map(|n| n.attribute("id")));
    }
    // a species that reactions change is determined by them
    let mut in_reactions: HashSet<&str> = HashSet::new();
    for r in children(m, "listOfReactions", "reaction") {
        for list in ["listOfReactants", "listOfProducts"] {
            in_reactions.extend(children(r, list, "speciesReference").filter_map(|sr| sr.attribute("species")));
        }
    }
    for s in children(m, "listOfSpecies", "species") {
        if let Some(id) = s.attribute("id") {
            if in_reactions.contains(id) && !flag(s, "boundaryCondition", false) {
                free.remove(id);
            }
        }
    }
    free.retain(|id| !assigned.contains_key(*id) && !ruled.contains_key(*id));

    // candidates of each rule: first those the document gives neither a value nor an assignment of any kind, then
    // those no event or initial assignment sets, then all (a Level 1 file has no `constant` to tell them apart)
    let mut valued: HashSet<&str> = HashSet::new();
    for (list, item) in [("listOfParameters", "parameter"), ("listOfCompartments", "compartment"), ("listOfSpecies", "species")] {
        valued.extend(
            children(m, list, item)
                .filter(|n| ["value", "size", "initialAmount", "initialConcentration"].iter().any(|k| n.attribute(*k).is_some()))
                .filter_map(|n| n.attribute("id")),
        );
    }
    let initial: HashSet<&str> =
        children(m, "listOfInitialAssignments", "initialAssignment").filter_map(|a| a.attribute("symbol")).collect();
    let mut names: Vec<&str> = vec![];
    let mut index: HashMap<&str, usize> = HashMap::new();
    let mut adj: Vec<Vec<usize>> = vec![];
    for (_, math) in algebraic {
        let mut read = vec![];
        symbols(math, &mut read);
        let mut mine = vec![];
        for s in read {
            if free.contains(s) {
                let v = *index.entry(s).or_insert_with(|| {
                    names.push(s);
                    names.len() - 1
                });
                if !mine.contains(&v) {
                    mine.push(v);
                }
            }
        }
        adj.push(mine);
    }
    let tier = |with_value: bool| -> Vec<Vec<usize>> {
        adj.iter()
            .map(|a| {
                a.iter()
                    .copied()
                    .filter(|&v| !initial.contains(names[v]) && !event_targets.contains(names[v]))
                    .filter(|&v| with_value || !valued.contains(names[v]))
                    .collect()
            })
            .collect()
    };
    let mut owner: Vec<Option<usize>> = vec![None; names.len()];
    let mut unmatched: Vec<usize> = (0..algebraic.len()).collect();
    for graph in [tier(false), tier(true)] {
        unmatched.retain(|&r| !augment(r, &graph, &mut owner));
    }
    unmatched.retain(|&r| !augment(r, &adj, &mut owner));
    if let Some(&r) = unmatched.first() {
        return Err(unsupported(
            "algebraic rule that determines no variable (the model is overdetermined or of index above 1)",
            &format!("rule {}", algebraic[r].0),
        ));
    }
    let mut out = vec![String::new(); algebraic.len()];
    for (v, o) in owner.iter().enumerate() {
        if let Some(r) = *o {
            out[r] = names[v].to_string();
        }
    }
    // a compartment whose size a rule determines: only without species whose values its size converts
    for c in children(m, "listOfCompartments", "compartment") {
        let Some(cid) = c.attribute("id") else { continue };
        if out.iter().any(|t| t == cid)
            && children(m, "listOfSpecies", "species").any(|s| {
                s.attribute("compartment") == Some(cid)
                    && !(flag(s, "hasOnlySubstanceUnits", false) && s.attribute("initialConcentration").is_none())
            })
        {
            return Err(unsupported("compartment of changing size", cid));
        }
    }
    Ok(out)
}
