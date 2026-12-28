//! Converters of the model (libSBML's converters of the same keys, `src/sbml/conversion/*.cpp` of 5.22):
//! expandFunctionDefinitions, expandInitialAssignments, promoteLocalParameters, sortRules, replaceReactions,
//! replaceRateOf, renameSIds. Level 1 documents (infix formulas): promoteLocalParameters and replaceReactions act on the
//! model raised to Level 2's shape and write it back ([`super::level1`]); expandInitialAssignments has none to expand.

use std::collections::HashMap;

use super::level1;
use super::doc::{all_ids, clear_list, drop_empty_list, is_rule, items, Sbml, MATHML, MODEL_ORDER};
use super::math::{self, Fds};
use super::xml::{Element, Node};
use super::{check_source, refuse, Properties, Refusal, Refused};

/// libSBML's `IdList` of a comma-separated option (separators `,`, space, tab, `;`).
pub fn id_list(s: &str) -> Vec<String> {
    s.split([',', ' ', '\t', ';']).filter(|x| !x.is_empty()).map(String::from).collect()
}

fn no_model() -> Refused {
    refuse(Refusal::InvalidObject, "the document has no model")
}

fn level1(s: &Sbml, what: &str) -> Result<(), Refused> {
    if s.level == 1 {
        return Err(refuse(Refusal::Unsupported, format!("{what} on SBML Level 1 (infix formulas)")));
    }
    Ok(())
}

/// Calls `f` on every `<math>` of the model's core elements (rules, initial assignments, constraints, kinetic laws,
/// stoichiometry math, triggers, delays, priorities, event assignments), not those of function definitions; `f`
/// gets the math and the id of the reaction whose kinetic law holds it.
fn for_each_math(e: &mut Element, ns: &str, reaction: Option<&str>, f: &mut dyn FnMut(&mut Element, Option<&str>)) {
    let rid = if e.is(ns, "reaction") { e.attr("id").map(String::from) } else { None };
    let reaction = rid.as_deref().or(reaction);
    for c in e.children.iter_mut() {
        let Node::El(c) = c else { continue };
        if c.is(MATHML, "math") {
            f(c, reaction);
        } else if c.ns.as_deref() == Some(ns) && !matches!(c.name.as_str(), "functionDefinition" | "notes" | "annotation") {
            for_each_math(c, ns, reaction, f);
        }
    }
}

fn model_mut(s: &mut Sbml) -> Result<&mut Element, Refused> {
    s.model_mut().ok_or_else(no_model)
}

// ---------------------------------------------------------------------------------------- expandFunctionDefinitions

/// The function definitions of a model: id -> (arguments, body), in document order.
fn function_definitions(model: &Element, ns: &str) -> Vec<(String, Option<(Vec<String>, Element)>)> {
    items(model, ns, "listOfFunctionDefinitions", "functionDefinition")
        .into_iter()
        .filter_map(|fd| Some((fd.attr("id")?.to_string(), math::math_of(fd).and_then(math::lambda))))
        .collect()
}

/// `e` with every call of a function of `fds` replaced by its body (arguments substituted at once,
/// sbmlteam/libsbml#299), repeatedly, so that calls inside bodies are expanded too.
fn expand(e: &Element, fds: &Fds, depth: usize) -> Result<Element, Refused> {
    if depth > 512 {
        return Err(refuse(Refusal::Failed, "function definitions nested more than 512 deep (recursive?)"));
    }
    let mut out = e.clone();
    out.children = e
        .children
        .iter()
        .map(|c| match c {
            Node::El(x) => expand(x, fds, depth).map(Node::El),
            other => Ok(other.clone()),
        })
        .collect::<Result<_, _>>()?;
    if let Some(f) = math::call(&out) {
        if let Some((params, body)) = fds.get(&f) {
            let args: Vec<Element> = out.elements().skip(1).cloned().collect();
            let map: HashMap<String, Element> = params.iter().cloned().zip(args).collect();
            return expand(&math::substitute(body, &map), fds, depth + 1);
        }
    }
    Ok(out)
}

/// expandFunctionDefinitions (`SBMLFunctionDefinitionConverter`): every call of a function definition in the
/// model's math is replaced by the definition's body, and the definitions are removed; `skipIds` names those kept
/// (with their calls). The document is validated first (any error refuses it).
pub fn expand_function_definitions(s: &mut Sbml, text: &str, p: &Properties) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let model = s.model().ok_or_else(no_model)?;
    let defs = function_definitions(model, &ns);
    if items(model, &ns, "listOfFunctionDefinitions", "functionDefinition").is_empty() {
        return Ok(false);
    }
    check_source(text)?;
    let skip = id_list(p.get("skipIds"));
    let fds: Fds = defs.into_iter().filter(|(id, _)| !skip.contains(id)).filter_map(|(id, l)| Some((id, l?))).collect();
    let model = model_mut(s)?;
    let mut failed = None;
    for_each_math(model, &ns, None, &mut |m, _| {
        if failed.is_some() {
            return;
        }
        match expand(m, &fds, 0) {
            Ok(x) => *m = x,
            Err(e) => failed = Some(e),
        }
    });
    if let Some(e) = failed {
        return Err(e);
    }
    if let Some(list) = model.child_mut(&ns, "listOfFunctionDefinitions") {
        list.remove_children(|fd| fd.is(&ns, "functionDefinition") && !fd.attr("id").is_some_and(|id| skip.iter().any(|k| k == id)));
    }
    drop_empty_list(model, &ns, "listOfFunctionDefinitions");
    Ok(true)
}

// ----------------------------------------------------------------------------------------- expandInitialAssignments

/// A value of libSBML's `IdValueMap`: the value and whether it is set (by an attribute or by an assignment).
#[derive(Clone, Copy, Debug)]
struct Value {
    v: f64,
    set: bool,
}

/// What the evaluation of initial values reads from the model.
struct Initial {
    values: HashMap<String, Value>,
    /// ids that have no value and no assignment
    missing: Vec<String>,
    /// assignment rules: variable -> math
    rules: HashMap<String, Element>,
    /// initial assignments: symbol -> math (those still in the model)
    assignments: HashMap<String, Element>,
    /// kinetic laws: reaction -> math
    laws: HashMap<String, Element>,
    fds: Fds,
}

impl Initial {
    /// The value of a name as libSBML's `evaluateASTNode` takes it: the map's value; a value set by an assignment
    /// (NaN, set) is that assignment's math evaluated (an assignment rule, else an initial assignment, else a
    /// reaction's kinetic law).
    fn value(&self, name: &str, depth: usize) -> f64 {
        let Some(x) = self.values.get(name) else { return f64::NAN };
        if !(x.v.is_nan() && x.set) || depth > 256 {
            return x.v;
        }
        let math = self.rules.get(name).or_else(|| self.assignments.get(name)).or_else(|| self.laws.get(name));
        match math.and_then(math::body) {
            None => x.v,
            Some(b) => self.eval(b, depth + 1),
        }
    }

    fn eval(&self, e: &Element, depth: usize) -> f64 {
        math::eval(e, &mut |n| self.value(n, depth), &self.fds)
    }
}

fn number(e: &Element, k: &str) -> Option<f64> {
    e.attr(k).and_then(|v| match v.trim() {
        "INF" | "+INF" => Some(f64::INFINITY),
        "-INF" => Some(f64::NEG_INFINITY),
        "NaN" => Some(f64::NAN),
        t => t.parse().ok(),
    })
}

fn truth(e: &Element, k: &str, default: bool) -> bool {
    e.attr(k).map(|v| matches!(v.trim(), "true" | "1")).unwrap_or(default)
}

/// libSBML's `getComponentValuesForModel`: the initial value of every compartment, species, parameter and
/// species reference, and which have none.
fn initial_values(s: &Sbml, model: &Element) -> Initial {
    let ns = s.core.as_str();
    let l3v2 = s.l3v2();
    let mut rules: HashMap<String, (bool, Option<Element>)> = HashMap::new(); // variable -> (is assignment, math)
    if let Some(list) = model.child(ns, "listOfRules") {
        for r in list.elements().filter(|r| is_rule(r, ns)) {
            if let Some(v) = r.attr("variable") {
                rules.entry(v.to_string()).or_insert((r.name == "assignmentRule", math::math_of(r).cloned()));
            }
        }
    }
    let mut ias: HashMap<String, Option<Element>> = HashMap::new();
    for ia in items(model, ns, "listOfInitialAssignments", "initialAssignment") {
        if let Some(sym) = ia.attr("symbol") {
            ias.entry(sym.to_string()).or_insert(math::math_of(ia).cloned());
        }
    }
    let use_initial = |id: &str| {
        let no_rule = match rules.get(id) {
            None => true,
            Some((assign, m)) => !*assign || (l3v2 && m.is_none()),
        };
        let no_ia = match ias.get(id) {
            None => true,
            Some(m) => l3v2 && m.is_none(),
        };
        no_rule && no_ia
    };
    let mut values: HashMap<String, Value> = HashMap::new();
    let mut missing = vec![];
    let put = |values: &mut HashMap<String, Value>, id: &str, v: Option<f64>, missing: &mut Vec<String>| {
        let x = match v {
            None => {
                missing.push(id.to_string());
                Value { v: f64::NAN, set: false }
            }
            Some(v) => Value { v, set: true },
        };
        values.entry(id.to_string()).or_insert(x);
    };
    let assigned = Value { v: f64::NAN, set: true };
    for c in items(model, ns, "listOfCompartments", "compartment") {
        let Some(id) = c.attr("id") else { continue };
        if use_initial(id) {
            put(&mut values, id, number(c, "size").or_else(|| number(c, "volume")), &mut missing);
        } else {
            values.entry(id.to_string()).or_insert(assigned);
        }
    }
    for sp in items(model, ns, "listOfSpecies", "species") {
        let Some(id) = sp.attr("id") else { continue };
        if !use_initial(id) {
            values.entry(id.to_string()).or_insert(assigned);
            continue;
        }
        let (amount, conc) = (number(sp, "initialAmount"), number(sp, "initialConcentration"));
        let comp = sp.attr("compartment").and_then(|c| values.get(c)).copied();
        let v = match (amount, conc) {
            (None, None) => None,
            // the species' symbol is its amount: the initial amount, or the concentration times the size (libSBML
            // takes the unset amount, 0, here)
            _ if truth(sp, "hasOnlySubstanceUnits", false) => match (amount, conc, comp) {
                (Some(a), _, _) => Some(a),
                (None, Some(c), Some(Value { v, set: true })) => Some(c * v),
                _ => None,
            },
            (Some(a), _) => match comp {
                Some(Value { v, set: true }) => Some(a / v),
                _ => None,
            },
            (None, Some(c)) => Some(c),
        };
        put(&mut values, id, v, &mut missing);
    }
    for p in items(model, ns, "listOfParameters", "parameter") {
        let Some(id) = p.attr("id") else { continue };
        if use_initial(id) {
            put(&mut values, id, number(p, "value"), &mut missing);
        } else {
            values.entry(id.to_string()).or_insert(assigned);
        }
    }
    let mut laws = HashMap::new();
    let fds: Fds = function_definitions(model, ns).into_iter().filter_map(|(id, l)| Some((id, l?))).collect();
    for r in items(model, ns, "listOfReactions", "reaction") {
        for (list, reactant) in [("listOfReactants", true), ("listOfProducts", false)] {
            for sr in items(r, ns, list, "speciesReference") {
                let id = sr.attr("id").unwrap_or("");
                let smath = sr.child(ns, "stoichiometryMath").and_then(math::math_of).and_then(math::body);
                let has_smath = sr.child(ns, "stoichiometryMath").is_some();
                let plain = if reactant { smath.is_none() } else { !has_smath };
                if use_initial(id) && plain {
                    let st = number(sr, "stoichiometry");
                    let st = if st.is_none() && s.level <= 2 { Some(1.0) } else { st };
                    put(&mut values, id, st, &mut missing);
                } else if let Some(m) = smath {
                    let init = Initial {
                        values: values.clone(),
                        missing: vec![],
                        rules: HashMap::new(),
                        assignments: HashMap::new(),
                        laws: HashMap::new(),
                        fds: fds.clone(),
                    };
                    let v = init.eval(m, 0);
                    values.entry(id.to_string()).or_insert(Value { v, set: true });
                } else {
                    values.entry(id.to_string()).or_insert(assigned);
                }
            }
        }
        if let Some(id) = r.attr("id") {
            values.entry(id.to_string()).or_insert(assigned);
            if let Some(m) = r.child(ns, "kineticLaw").and_then(math::math_of) {
                laws.insert(id.to_string(), m.clone());
            }
        }
    }
    let rules = rules.into_iter().filter(|(_, (a, _))| *a).filter_map(|(k, (_, m))| Some((k, m?))).collect();
    let assignments = ias.into_iter().filter_map(|(k, m)| Some((k, m?))).collect();
    Initial { values, missing, rules, assignments, laws, fds }
}

/// Sets the initial value of `symbol` (a compartment, parameter, species or species reference); whether it is one.
fn set_initial(s: &mut Sbml, symbol: &str, value: f64) -> bool {
    let ns = s.core.clone();
    let text = math::shortest(value);
    let level = s.level;
    // a species of a zero-dimensional compartment denotes its amount (it has no concentration, 20604); libSBML
    // writes an initial concentration there
    let zero_dimensional = s.model().is_some_and(|m| {
        let compartment = items(m, &ns, "listOfSpecies", "species").into_iter().find(|e| e.attr("id") == Some(symbol)).and_then(|e| e.attr("compartment"));
        items(m, &ns, "listOfCompartments", "compartment").into_iter().find(|c| c.attr("id").is_some() && c.attr("id") == compartment).is_some_and(|c| {
            let dims = c.attr("spatialDimensions").and_then(|d| d.trim().parse::<f64>().ok());
            dims.unwrap_or(if level < 3 { 3.0 } else { f64::NAN }) == 0.0
        })
    });
    let model = s.model_mut().expect("model");
    for (list, item) in [("listOfCompartments", "compartment"), ("listOfParameters", "parameter"), ("listOfSpecies", "species")] {
        let Some(e) = model.child_mut(&ns, list).and_then(|l| l.elements_mut().find(|e| e.is(&ns, item) && e.attr("id") == Some(symbol)))
        else {
            continue;
        };
        match item {
            "compartment" => e.set_attr("size", &text),
            "parameter" => e.set_attr("value", &text),
            _ => {
                if truth(e, "hasOnlySubstanceUnits", false) || zero_dimensional {
                    e.remove_attr("initialConcentration");
                    e.set_attr("initialAmount", &text);
                } else {
                    e.remove_attr("initialAmount");
                    e.set_attr("initialConcentration", &text);
                }
            }
        }
        return true;
    }
    let mut found = false;
    if let Some(list) = model.child_mut(&ns, "listOfReactions") {
        for r in list.elements_mut() {
            for l in ["listOfProducts", "listOfReactants"] {
                if let Some(srs) = r.child_mut(&ns, l) {
                    for sr in srs.elements_mut().filter(|e| e.attr("id") == Some(symbol)) {
                        sr.set_attr("stoichiometry", &text);
                        found = true;
                    }
                }
            }
        }
    }
    found
}

/// expandInitialAssignments (`SBMLInitialAssignmentConverter`, `SBMLTransforms::expandInitialAssignments`): each
/// initial assignment whose math can be evaluated from the model's initial values is evaluated (libSBML's
/// evaluator; log with any base and n-ary logic as the specification, sbmlteam/libsbml#524; a rate rule's
/// variable has its initial value, sbmlteam/libsbml#491) and written as the symbol's value; the assignment is
/// removed. libSBML's order: from the last assignment to the first, repeated while any is removed. Validated first;
/// refused ([`Refusal::Failed`]) if any assignment is left.
pub fn expand_initial_assignments(s: &mut Sbml, text: &str) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let model = s.model().ok_or_else(no_model)?;
    if items(model, &ns, "listOfInitialAssignments", "initialAssignment").is_empty() {
        return Ok(false);
    }
    level1(s, "expandInitialAssignments")?;
    check_source(text)?;
    let mut init = initial_values(s, s.model().expect("model"));
    // libSBML tests the names against the values as first mapped (`values`), and evaluates with the map as it is
    // updated (`mModelValues`)
    let with_values: Vec<String> = init.values.iter().filter(|(_, v)| v.set).map(|(k, _)| k.clone()).collect();
    let missing = init.missing.clone();
    let mut changed = false;
    loop {
        let model = s.model().expect("model");
        let ias: Vec<(Option<String>, Option<Element>)> = items(model, &ns, "listOfInitialAssignments", "initialAssignment")
            .iter()
            .map(|ia| (ia.attr("symbol").map(String::from), math::math_of(ia).cloned()))
            .collect();
        let num = ias.len();
        let mut count = num;
        let mut bail = false;
        let mut remove: Vec<usize> = vec![];
        for i in (0..num).rev() {
            let (Some(sym), Some(m)) = &ias[i] else {
                count -= 1;
                continue;
            };
            let mut names = vec![];
            math::names(m, &mut names);
            if names.iter().any(|n| missing.contains(n)) {
                bail = true;
                continue;
            }
            if names.iter().any(|n| !with_values.contains(n)) {
                continue;
            }
            let v = math::body(m).map_or(f64::NAN, |b| init.eval(b, 0));
            if !v.is_nan() && set_initial(s, sym, v) {
                init.values.insert(sym.clone(), Value { v, set: true });
                init.assignments.remove(sym);
                remove.push(i);
                count -= 1;
            }
        }
        if !remove.is_empty() {
            changed = true;
            let model = s.model_mut().expect("model");
            let list = model.child_mut(&ns, "listOfInitialAssignments").expect("list");
            let mut k = 0;
            list.children.retain(|c| {
                let Node::El(e) = c else { return true };
                if !e.is(&ns, "initialAssignment") {
                    return true;
                }
                let keep = !remove.contains(&k);
                k += 1;
                keep
            });
        }
        if count == num {
            bail = true;
        }
        if count == 0 || bail {
            break;
        }
    }
    let model = s.model_mut().expect("model");
    drop_empty_list(model, &ns, "listOfInitialAssignments");
    if !items(model, &ns, "listOfInitialAssignments", "initialAssignment").is_empty() {
        return Err(refuse(Refusal::Failed, "initial assignments that cannot be evaluated from the initial values are left"));
    }
    Ok(changed)
}

// ----------------------------------------------------------------------------------------- promoteLocalParameters

/// The id libSBML's `getNewId` gives a promoted local parameter: `<reaction>_<local>`, else with `_1`, `_2`, ...
/// (libSBML tests the model's parameters only; every id of the model is tested here, so a promoted parameter never
/// takes the id of another element).
fn new_id(taken: &[String], rid: &str, lid: &str) -> String {
    let base = format!("{rid}_{lid}");
    if !taken.contains(&base) {
        return base;
    }
    (1..).map(|k| format!("{base}_{k}")).find(|c| !taken.contains(c)).expect("an id")
}

/// promoteLocalParameters (`SBMLLocalParameterConverter`): every kinetic law's local parameters become global
/// parameters `<reaction>_<id>` (constant), from the last of each law to the first, and the law's math refers to
/// them by the new ids.
/// Level 1: on the model raised to Level 2's shape ([`super::level1`]), then written back as Level 1 (libSBML
/// renames the law's math but writes the formula it read, which still names the local parameters).
pub fn promote_local_parameters(s: &mut Sbml) -> Result<bool, Refused> {
    if s.level == 1 {
        s.model().ok_or_else(no_model)?;
        let ns = s.core.clone();
        let has_locals = s.model().is_some_and(|m| {
            items(m, &ns, "listOfReactions", "reaction").iter().any(|r| r.child(&ns, "kineticLaw").and_then(|k| k.child(&ns, "listOfParameters")).is_some_and(|l| l.elements().next().is_some()))
        });
        if !has_locals {
            return Ok(false);
        }
        let raised = level1::raise(s)?;
        let changed = promote(s)?;
        level1::lower(s, &raised)?;
        return Ok(changed);
    }
    promote(s)
}

fn promote(s: &mut Sbml) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let (list, item) = s.local_parameter_list();
    let l3 = s.level >= 3;
    let model = model_mut(s)?;
    let mut taken = all_ids(model, &ns, item);
    let mut promoted: Vec<Element> = vec![];
    let mut changed = false;
    if let Some(reactions) = model.child_mut(&ns, "listOfReactions") {
        for r in reactions.elements_mut().filter(|r| r.is(&ns, "reaction")) {
            let rid = r.attr("id").unwrap_or("").to_string();
            let Some(law) = r.child_mut(&ns, "kineticLaw") else { continue };
            let locals: Vec<Element> = law.child(&ns, list).map(|l| l.elements().filter(|e| e.is(&ns, item)).cloned().collect()).unwrap_or_default();
            if locals.is_empty() {
                continue;
            }
            changed = true;
            for lp in locals.iter().rev() {
                let old = lp.attr("id").unwrap_or("").to_string();
                let id = new_id(&taken, &rid, &old);
                taken.push(id.clone());
                let mut p = lp.clone();
                p.name = "parameter".into();
                p.line = 0;
                p.set_attr("id", &id);
                if l3 {
                    p.set_attr("constant", "true");
                }
                promoted.push(p);
                if let Some(m) = math::math_of_mut(law) {
                    math::rename(m, &old, &id);
                }
            }
            clear_list(law, &ns, list);
        }
    }
    if !changed {
        return Ok(false);
    }
    let params = model.child_or_insert(&ns, "listOfParameters", MODEL_ORDER);
    params.children.extend(promoted.into_iter().map(Node::El));
    Ok(true)
}

// ---------------------------------------------------------------------------------------------------- sortRules

/// The names an expression reads (libSBML's `getSymbols`: `ASTNode::isName`).
fn symbols(m: Option<&Element>) -> Vec<String> {
    let mut out = vec![];
    if let Some(m) = m {
        math::symbol_names(m, &mut out);
    }
    out
}

/// libSBML's `reorderRules` / `reorderInitialAssignments`: an element that reads the variable of a later one swaps
/// with it, from the start again, until none does.
fn reorder<T: Clone>(items: &[T], var: impl Fn(&T) -> String, reads: impl Fn(&T) -> Vec<String>) -> Result<Vec<T>, Refused> {
    if items.len() < 2 {
        return Ok(items.to_vec());
    }
    let vars: Vec<String> = items.iter().map(&var).collect();
    let syms: Vec<Vec<String>> = items.iter().map(&reads).collect();
    // depends[v] = the variables v's math reads, in the order of the ids
    let mut depends: HashMap<String, Vec<String>> = vars.iter().map(|v| (v.clone(), vec![])).collect();
    for id in &vars {
        for (k, sy) in syms.iter().enumerate() {
            if sy.contains(id) {
                depends.get_mut(&vars[k]).expect("var").push(id.clone());
            }
        }
    }
    let mut order: Vec<usize> = (0..items.len()).collect();
    let limit = items.len() * items.len() * 4 + 16;
    let mut swaps = 0;
    'again: loop {
        for i in 0..order.len() {
            let first = order[i];
            for j in i + 1..order.len() {
                let second = order[j];
                if depends[&vars[first]].contains(&vars[second]) {
                    order[i] = second;
                    order[j] = first;
                    swaps += 1;
                    if swaps > limit {
                        return Err(refuse(Refusal::Failed, "the rules or initial assignments depend on each other in a cycle"));
                    }
                    continue 'again;
                }
            }
        }
        break;
    }
    Ok(order.into_iter().map(|k| items[k].clone()).collect())
}

/// The variable of a rule (Level 1 rules name it by `species`, `compartment` or `name`).
fn rule_variable(r: &Element) -> String {
    r.attr("variable").or_else(|| r.attr("species")).or_else(|| r.attr("specie")).or_else(|| r.attr("compartment")).or_else(|| r.attr("name")).unwrap_or("").to_string()
}

fn is_assignment_rule(r: &Element) -> bool {
    match r.name.as_str() {
        "assignmentRule" => true,
        "speciesConcentrationRule" | "specieConcentrationRule" | "compartmentVolumeRule" | "parameterRule" => r.attr("type").is_none_or(|t| t.trim() == "scalar"),
        _ => false,
    }
}

/// The names a Level 1 rule's infix formula reads.
fn formula_symbols(r: &Element, version: u32) -> Vec<String> {
    fn walk(a: &crate::expr::Ast, out: &mut Vec<String>) {
        use crate::expr::Ast;
        match a {
            Ast::Name(n) => {
                if !out.contains(n) {
                    out.push(n.clone());
                }
            }
            Ast::Op(_, k) | Ast::Call(_, k) => k.iter().for_each(|x| walk(x, out)),
            Ast::Lambda(_, b) => walk(b, out),
            _ => {}
        }
    }
    let mut out = vec![];
    if let Some(f) = r.attr("formula") {
        if let Ok(a) = crate::infix::parse(f, version as i128, "rule") {
            walk(&a, &mut out);
        }
    }
    out
}

/// sortRules (`SBMLRuleConverter`): the assignment rules first, in an order where each comes after those it reads
/// (libSBML's swap sort, starting from the rules in reverse document order), then the other rules in their order;
/// the initial assignments likewise. Validated first.
pub fn sort_rules(s: &mut Sbml, text: &str) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let (level, version) = (s.level, s.version);
    let model = s.model().ok_or_else(no_model)?;
    let rules: Vec<Element> = model.child(&ns, "listOfRules").map(|l| l.elements().filter(|r| is_rule(r, &ns)).cloned().collect()).unwrap_or_default();
    let ias: Vec<Element> = items(model, &ns, "listOfInitialAssignments", "initialAssignment").into_iter().cloned().collect();
    if rules.is_empty() && ias.is_empty() {
        return Ok(false);
    }
    check_source(text)?;
    let reads = |r: &Element| if level == 1 { formula_symbols(r, version) } else { symbols(math::math_of(r)) };
    let mut assignment: Vec<Element> = rules.iter().filter(|r| is_assignment_rule(r)).cloned().collect();
    assignment.reverse();
    let sorted = reorder(&assignment, rule_variable, reads)?;
    let others: Vec<Element> = rules.iter().filter(|r| !is_assignment_rule(r)).cloned().collect();
    let sorted_ias = reorder(&ias, |ia| ia.attr("symbol").unwrap_or("").to_string(), |ia| symbols(math::math_of(ia)))?;
    let model = model_mut(s)?;
    if let Some(list) = model.child_mut(&ns, "listOfRules") {
        let rest: Vec<Node> = list.children.iter().filter(|c| !matches!(c, Node::El(e) if is_rule(e, &ns))).filter(|c| !matches!(c, Node::Text(_))).cloned().collect();
        list.children = rest.into_iter().chain(sorted.into_iter().chain(others).map(Node::El)).collect();
    }
    if let Some(list) = model.child_mut(&ns, "listOfInitialAssignments") {
        let rest: Vec<Node> = list.children.iter().filter(|c| !matches!(c, Node::El(e) if e.is(&ns, "initialAssignment"))).filter(|c| !matches!(c, Node::Text(_))).cloned().collect();
        list.children = rest.into_iter().chain(sorted_ias.into_iter().map(Node::El)).collect();
    }
    Ok(true)
}

// --------------------------------------------------------------------------------------------- replaceReactions

/// replaceReactions (`SBMLReactionConverter`): every reaction becomes rate rules for its species. libSBML's steps:
/// validated first; local parameters promoted; initial assignments expanded; then per reaction, for its products and
/// then its reactants, the rate `stoichiometry * law` (the law divided by the compartment where the species is a
/// concentration, its compartment has dimensions and is not a constant of size 1 that the law does not read;
/// a stoichiometry of 1 on a product is left out; a reactant's is `-(s)`), with subexpressions equal to an
/// assignment rule's math replaced by its variable; rate rules of one species are added (`a + b`); boundary species
/// get none; the reactions are removed. `rateRuleVariablesShouldBeParameters`: those species become parameters
/// (their value: the species' symbol's initial value; libSBML takes the initial amount, 0 for a concentration).
///
/// Level 1: on the model raised to Level 2's shape ([`super::level1`]), then written back as Level 1; a species
/// reference's stoichiometry is `stoichiometry / denominator` (libSBML leaves the denominator out).
pub fn replace_reactions(s: &mut Sbml, text: &str, p: &Properties) -> Result<bool, Refused> {
    check_source(text)?;
    s.model().ok_or_else(no_model)?;
    if s.level == 1 {
        let ns = s.core.clone();
        if items(s.model().expect("model"), &ns, "listOfReactions", "reaction").is_empty() {
            return Ok(false);
        }
        let raised = level1::raise(s)?;
        let changed = reactions(s, p)?;
        level1::lower(s, &raised)?;
        return Ok(changed);
    }
    reactions(s, p)
}

fn reactions(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let original = s.model().ok_or_else(no_model)?.clone();
    if items(&original, &ns, "listOfReactions", "reaction").is_empty() {
        return Ok(false);
    }
    promote(s)?;
    let promoted = s.write();
    expand_initial_assignments(s, &promoted)?;
    let model = s.model().expect("model").clone();
    let species: HashMap<String, &Element> =
        items(&original, &ns, "listOfSpecies", "species").into_iter().filter_map(|e| Some((e.attr("id")?.to_string(), e))).collect();
    let compartments: HashMap<String, &Element> =
        items(&original, &ns, "listOfCompartments", "compartment").into_iter().filter_map(|e| Some((e.attr("id")?.to_string(), e))).collect();
    let original_ias: HashMap<String, Option<Element>> = items(&original, &ns, "listOfInitialAssignments", "initialAssignment")
        .into_iter()
        .filter_map(|e| Some((e.attr("symbol")?.to_string(), math::math_of(e).and_then(math::body).cloned())))
        .collect();
    let assignment_rules: Vec<(String, Option<Element>)> = original
        .child(&ns, "listOfRules")
        .map(|l| {
            l.elements()
                .filter(|r| r.is(&ns, "assignmentRule"))
                .filter_map(|r| Some((r.attr("variable")?.to_string(), math::math_of(r).and_then(math::body).cloned())))
                .collect()
        })
        .unwrap_or_default();
    let mut new_params: Vec<String> = vec![];
    let mut rate: Vec<(String, Element)> = vec![];
    for r in items(&model, &ns, "listOfReactions", "reaction") {
        let Some(law) = r.child(&ns, "kineticLaw").and_then(math::math_of).and_then(math::body) else { continue };
        for (list, reactant) in [("listOfProducts", false), ("listOfReactants", true)] {
            for sr in items(r, &ns, list, "speciesReference") {
                let Some(sp) = sr.attr("species") else { continue };
                // libSBML takes the first reference of the species in the list
                let sr = items(r, &ns, list, "speciesReference").into_iter().find(|x| x.attr("species") == Some(sp)).expect("itself");
                let st = match number(sr, "stoichiometry") {
                    // Level 1: a rational stoichiometry (numerator 1 by default)
                    _ if s.level == 1 => Some(math::cn(number(sr, "stoichiometry").unwrap_or(1.0) / number(sr, "denominator").unwrap_or(1.0))),
                    Some(v) => Some(math::cn(v)),
                    None => match sr.attr("id") {
                        Some(id) if original_ias.contains_key(id) => original_ias[id].clone(),
                        Some(id) if assignment_rules.iter().any(|(v, _)| v == id) => {
                            new_params.push(id.to_string());
                            Some(math::ci(id))
                        }
                        Some(_) => None,
                        None => sr.child(&ns, "stoichiometryMath").and_then(math::math_of).and_then(math::body).cloned(),
                    },
                };
                let st = st.unwrap_or_else(|| math::cn(1.0));
                let st = if reactant { math::apply("minus", vec![st]) } else { st };
                let Some(spe) = species.get(sp) else { return Err(refuse(Refusal::Failed, format!("no species {sp}"))) };
                let comp = spe.attr("compartment").and_then(|c| compartments.get(c));
                let divide = match comp {
                    None => true,
                    Some(c) => {
                        let dims = number(c, "spatialDimensions").unwrap_or(if s.level < 3 { 3.0 } else { f64::NAN });
                        let size = number(c, "size").or_else(|| number(c, "volume")).unwrap_or(if s.level == 1 { 1.0 } else { f64::NAN });
                        let constant = truth(c, "constant", true); // libSBML: an unset constant reads as true
                        let mut read = vec![];
                        math::names(law, &mut read);
                        let cid = c.attr("id").unwrap_or("");
                        !(truth(spe, "hasOnlySubstanceUnits", false) || dims == 0.0 || ((size - 1.0).abs() < f64::EPSILON.sqrt() && constant && !read.iter().any(|n| n == cid)))
                    }
                };
                let per = if divide {
                    math::apply("divide", vec![law.clone(), math::ci(comp.and_then(|c| c.attr("id")).unwrap_or(""))])
                } else {
                    law.clone()
                };
                let one = !reactant
                    && math::is(&st, "cn")
                    && st.attr("type").is_none_or(|t| t.trim() == "real")
                    && math::cn_value(&st).is_some_and(|v| (v - 1.0).abs() < f64::EPSILON.sqrt());
                let mut m = if one { per } else { math::apply("times", vec![st, per]) };
                if !one {
                    for (var, arm) in &assignment_rules {
                        if let Some(arm) = arm {
                            math::replace_expression(&mut m, arm, &math::ci(var));
                        }
                    }
                }
                rate.push((sp.to_string(), m));
            }
        }
    }
    // A concentration species in a compartment whose size changes: its rate rule needs the dilution term
    // -[S] (dV/dt) / V (libSBML leaves it out, giving a wrong model). Written where dV/dt is a rate rule; refused
    // where the size changes otherwise (assignment rule, event, algebraic rule).
    let rules_of = |kind: &str| -> Vec<(String, Option<Element>)> {
        original
            .child(&ns, "listOfRules")
            .map(|l| {
                l.elements()
                    .filter(|r| r.is(&ns, kind))
                    .filter_map(|r| Some((r.attr("variable")?.to_string(), math::math_of(r).and_then(math::body).cloned())))
                    .collect()
            })
            .unwrap_or_default()
    };
    let size_rates: HashMap<String, Option<Element>> = rules_of("rateRule").into_iter().filter(|(v, _)| compartments.contains_key(v)).collect();
    let mut size_set: Vec<String> = assignment_rules.iter().map(|(v, _)| v.clone()).filter(|v| compartments.contains_key(v)).collect();
    for ev in items(&original, &ns, "listOfEvents", "event") {
        for ea in items(ev, &ns, "listOfEventAssignments", "eventAssignment") {
            if let Some(v) = ea.attr("variable").filter(|v| compartments.contains_key(*v)) {
                size_set.push(v.to_string());
            }
        }
    }
    let algebraic = original.child(&ns, "listOfRules").is_some_and(|l| l.elements().any(|r| r.is(&ns, "algebraicRule")));
    let concentration_in = |sp: &str| -> Option<String> {
        let spe = species.get(sp)?;
        if truth(spe, "hasOnlySubstanceUnits", false) || truth(spe, "boundaryCondition", false) {
            return None;
        }
        let c = spe.attr("compartment")?;
        let ce = compartments.get(c)?;
        if number(ce, "spatialDimensions") == Some(0.0) {
            return None;
        }
        Some(c.to_string())
    };
    let mut dilution: Vec<(String, String, Element)> = vec![];
    for (sp, _) in &rate {
        let Some(c) = concentration_in(sp) else { continue };
        let varies = size_set.contains(&c) || (algebraic && !truth(compartments[&c], "constant", true));
        if varies {
            return Err(refuse(
                Refusal::Unsupported,
                format!("replaceReactions: species '{sp}' is a concentration in compartment '{c}', whose size changes by an assignment rule, event or algebraic rule; its rate rule would need dV/dt"),
            ));
        }
        if let Some(Some(dv)) = size_rates.get(&c) {
            if !dilution.iter().any(|(x, _, _)| x == sp) {
                dilution.push((sp.clone(), c.clone(), dv.clone()));
            }
        }
    }
    let model = model_mut(s)?;
    let as_params = p.flag("rateRuleVariablesShouldBeParameters", false);
    for id in &new_params {
        let mut e = Element::new(&ns, "parameter");
        e.set_attr("id", id);
        e.set_attr("constant", "false");
        model.child_or_insert(&ns, "listOfParameters", MODEL_ORDER).children.push(Node::El(e));
    }
    {
        let rules = model.child_or_insert(&ns, "listOfRules", MODEL_ORDER);
        for (sp, m) in &rate {
            if species.get(sp).is_some_and(|e| truth(e, "boundaryCondition", false)) {
                continue;
            }
            if let Some(rr) = rules.elements_mut().find(|r| r.is(&ns, "rateRule") && r.attr("variable") == Some(sp)) {
                let old = math::math_of(rr).and_then(math::body).cloned().unwrap_or_else(|| math::cn(0.0));
                let sum = math::apply("plus", vec![old, m.clone()]);
                rr.remove_children(|e| e.is(MATHML, "math"));
                rr.children.push(Node::El(math::math(sum)));
                continue;
            }
            let mut rr = Element::new(&ns, "rateRule");
            rr.set_attr("variable", sp);
            rr.children.push(Node::El(math::math(m.clone())));
            rules.children.push(Node::El(rr));
        }
    }
    if let Some(rules) = model.child_mut(&ns, "listOfRules") {
        for (sp, c, dv) in &dilution {
            if let Some(rr) = rules.elements_mut().find(|r| r.is(&ns, "rateRule") && r.attr("variable") == Some(sp)) {
                let old = math::math_of(rr).and_then(math::body).cloned().unwrap_or_else(|| math::cn(0.0));
                let term = math::apply("times", vec![math::ci(sp), math::apply("divide", vec![dv.clone(), math::ci(c)])]);
                rr.remove_children(|e| e.is(MATHML, "math"));
                rr.children.push(Node::El(math::math(math::apply("minus", vec![old, term]))));
            }
        }
    }
    drop_empty_list(model, &ns, "listOfRules");
    clear_list(model, &ns, "listOfReactions");
    if as_params {
        let sizes: HashMap<String, f64> = compartments.iter().filter_map(|(k, c)| Some((k.clone(), number(c, "size")?))).collect();
        let mut done = vec![];
        for (sp, _) in &rate {
            if done.contains(sp) {
                continue;
            }
            done.push(sp.clone());
            let Some(spe) = species.get(sp) else { continue };
            let size = spe.attr("compartment").and_then(|c| sizes.get(c)).copied().unwrap_or(f64::NAN);
            let hosu = truth(spe, "hasOnlySubstanceUnits", false);
            let value = match (number(spe, "initialAmount"), number(spe, "initialConcentration")) {
                (Some(a), _) if hosu => a,
                (None, Some(c)) if hosu => c * size,
                (Some(a), _) => a / size,
                (None, Some(c)) => c,
                _ => f64::NAN,
            };
            let mut e = Element::new(&ns, "parameter");
            e.set_attr("id", sp);
            if !value.is_nan() {
                e.set_attr("value", &math::shortest(value));
            }
            if let Some(u) = spe.attr("units").or_else(|| spe.attr("substanceUnits")) {
                e.set_attr("units", u);
            }
            e.set_attr("constant", "false");
            model.child_or_insert(&ns, "listOfParameters", MODEL_ORDER).children.push(Node::El(e));
            if let Some(list) = model.child_mut(&ns, "listOfSpecies") {
                list.remove_children(|e| e.attr("id") == Some(sp.as_str()));
            }
        }
        drop_empty_list(model, &ns, "listOfSpecies");
    }
    Ok(true)
}

// ------------------------------------------------------------------------------------------------- replaceRateOf

const SYMBOLS_ANNOTATION: &str = "http://sbml.org/annotations/symbols";
const DERIVATIVE: &str = "http://en.wikipedia.org/wiki/Derivative";

/// Rewrites every rateOf in `e`: csymbols into calls of `rateOf` (`to_function`), else calls into csymbols; how many.
fn rewrite_rate_of(e: &mut Element, to_function: bool) -> usize {
    let mut n = 0;
    if math::is(e, "apply") {
        if let Some(Node::El(h)) = e.children.iter_mut().find(|c| matches!(c, Node::El(_))) {
            if to_function && math::csymbol(h, math::RATE_OF) {
                *h = math::ci("rateOf");
                n += 1;
            } else if !to_function && math::name(h).as_deref() == Some("rateOf") {
                let mut c = math::el("csymbol");
                c.set_attr("encoding", "text");
                c.set_attr("definitionURL", math::RATE_OF);
                c.set_text(" rateOf ");
                *h = c;
                n += 1;
            }
        }
    }
    for c in e.elements_mut() {
        n += rewrite_rate_of(c, to_function);
    }
    n
}

/// Whether a function definition is the one replaceRateOf writes (`lambda(x, NaN)` with the symbols annotation).
fn is_rate_of_function(fd: &Element) -> bool {
    let Some((args, body)) = math::math_of(fd).and_then(math::lambda) else { return false };
    let ann = fd.elements().find(|e| e.name == "annotation");
    args.len() == 1
        && math::is(&body, "notanumber")
        && ann.is_some_and(|a| {
            let kids: Vec<&Element> = a.elements().collect();
            kids.len() == 1 && kids[0].attrs.len() == 1
        })
}

/// replaceRateOf (`SBMLRateOfConverter`): `toFunction` (default): every rateOf csymbol in the model's math becomes a
/// call of a function definition `rateOf` (`lambda(x, NaN)`, annotated with the symbols annotation) that is added;
/// else every call of `rateOf` becomes the csymbol and the definition `rateOf` is removed. Validated first.
pub fn replace_rate_of(s: &mut Sbml, text: &str, p: &Properties) -> Result<bool, Refused> {
    let ns = s.core.clone();
    s.model().ok_or_else(no_model)?;
    check_source(text)?;
    let to_function = p.flag("toFunction", true);
    let model = model_mut(s)?;
    let mut n = 0;
    {
        let mut probe = model.clone();
        for_each_math(&mut probe, &ns, None, &mut |m, _| n += rewrite_rate_of(m, to_function));
    }
    if to_function {
        if n == 0 {
            return Ok(false);
        }
        for_each_math(model, &ns, None, &mut |m, _| {
            rewrite_rate_of(m, true);
        });
        let mut fd = Element::new(&ns, "functionDefinition");
        fd.set_attr("id", "rateOf");
        let mut ann = Element::new(&ns, "annotation");
        let mut sym = Element::new(SYMBOLS_ANNOTATION, "symbols");
        sym.set_attr("definition", DERIVATIVE);
        ann.children.push(Node::El(sym));
        fd.children.push(Node::El(ann));
        let mut lambda = math::el("lambda");
        let mut bvar = math::el("bvar");
        bvar.children.push(Node::El(math::ci("x")));
        lambda.children.push(Node::El(bvar));
        lambda.children.push(Node::El(math::el("notanumber")));
        fd.children.push(Node::El(math::math(lambda)));
        model.child_or_insert(&ns, "listOfFunctionDefinitions", MODEL_ORDER).children.push(Node::El(fd));
        return Ok(true);
    }
    let fd = items(model, &ns, "listOfFunctionDefinitions", "functionDefinition").into_iter().find(|f| f.attr("id") == Some("rateOf"));
    if fd.is_some_and(is_rate_of_function) && n == 0 {
        return Ok(false);
    }
    for_each_math(model, &ns, None, &mut |m, _| {
        rewrite_rate_of(m, false);
    });
    if let Some(list) = model.child_mut(&ns, "listOfFunctionDefinitions") {
        list.remove_children(|f| f.is(&ns, "functionDefinition") && f.attr("id") == Some("rateOf"));
    }
    drop_empty_list(model, &ns, "listOfFunctionDefinitions");
    Ok(true)
}

// ---------------------------------------------------------------------------------------------------- renameSIds

/// Attributes that refer to an SId: (element, attribute), core and the packages' (attributes in any namespace).
pub(super) const SIDREFS: &[(&str, &str)] = &[
    ("species", "compartment"),
    ("species", "speciesType"),
    ("species", "conversionFactor"),
    ("specie", "compartment"),
    ("compartment", "outside"),
    ("compartment", "compartmentType"),
    ("reaction", "compartment"),
    ("speciesReference", "species"),
    ("specieReference", "specie"),
    ("modifierSpeciesReference", "species"),
    ("assignmentRule", "variable"),
    ("rateRule", "variable"),
    ("speciesConcentrationRule", "species"),
    ("specieConcentrationRule", "specie"),
    ("compartmentVolumeRule", "compartment"),
    ("parameterRule", "name"),
    ("initialAssignment", "symbol"),
    ("eventAssignment", "variable"),
    ("model", "conversionFactor"),
    // fbc
    ("fluxBound", "reaction"),
    ("fluxObjective", "reaction"),
    ("reaction", "lowerFluxBound"),
    ("reaction", "upperFluxBound"),
    ("geneProductRef", "geneProduct"),
    ("geneProduct", "associatedSpecies"),
    ("userDefinedConstraintComponent", "variable"),
    ("userDefinedConstraintComponent", "variable2"),
    ("userDefinedConstraint", "lowerBound"),
    ("userDefinedConstraint", "upperBound"),
    // layout
    ("compartmentGlyph", "compartment"),
    ("speciesGlyph", "species"),
    ("reactionGlyph", "reaction"),
    ("speciesReferenceGlyph", "speciesReference"),
    ("textGlyph", "originOfText"),
    ("referenceGlyph", "reference"),
    ("generalGlyph", "reference"),
    // comp
    ("replacedElement", "submodelRef"),
    ("replacedElement", "idRef"),
    ("replacedBy", "idRef"),
    ("deletion", "idRef"),
    ("port", "idRef"),
    ("sBaseRef", "idRef"),
    ("submodel", "modelRef"),
    ("replacedBy", "submodelRef"),
    ("replacedElement", "conversionFactor"),
    ("submodel", "timeConversionFactor"),
    ("submodel", "extentConversionFactor"),
    // groups
    ("member", "idRef"),
    // qual
    ("qualitativeSpecies", "compartment"),
    ("input", "qualitativeSpecies"),
    ("output", "qualitativeSpecies"),
    // distrib (L3V1 distrib draft)
    ("uncertParameter", "var"),
    ("uncertSpan", "varLower"),
    ("uncertSpan", "varUpper"),
];

/// Renames the element ids (not local parameters) and then the references to them.
fn rename_ids(e: &mut Element, ns: &str, map: &HashMap<String, String>, local: &str) -> Result<(), Refused> {
    if matches!(e.name.as_str(), "notes") || e.ns.as_deref() == Some(MATHML) {
        return Ok(());
    }
    let is_local = e.ns.as_deref() == Some(ns) && e.name == local && local == "localParameter";
    if !is_local && e.name != "annotation" {
        for a in e.attrs.iter_mut().filter(|a| a.name == "id") {
            if let Some(new) = map.get(&a.value) {
                a.value = new.clone();
            }
        }
    }
    if e.name == "annotation" {
        return Ok(());
    }
    for c in e.elements_mut() {
        rename_ids(c, ns, map, local)?;
    }
    Ok(())
}

fn rename_refs(e: &mut Element, ns: &str, map: &HashMap<String, String>, locals: &[String]) {
    if e.name == "notes" || e.name == "annotation" {
        return;
    }
    if e.is(MATHML, "math") {
        for (old, new) in map {
            if !locals.contains(old) {
                math::rename(e, old, new);
            }
        }
        return;
    }
    // comp's SBaseRefs, as `SBaseRef::renameSIdRefs`: portRef and unitRef follow too (port ids are renamed with
    // every other id); `deletion` names a deletion's id. metaIdRef is left alone: metaids are not renamed.
    let sbase_ref = matches!(e.name.as_str(), "replacedElement" | "replacedBy" | "deletion" | "port" | "sBaseRef");
    for a in e.attrs.iter_mut() {
        if SIDREFS.iter().any(|(el, at)| *el == e.name && *at == a.name)
            || sbase_ref && matches!(a.name.as_str(), "portRef" | "unitRef")
            || e.name == "replacedElement" && a.name == "deletion"
        {
            if let Some(new) = map.get(&a.value) {
                a.value = new.clone();
            }
        }
    }
    // a kinetic law's local parameters (Level 3) shadow the model's ids in its math
    let shadow: Vec<String> = if e.is(ns, "kineticLaw") {
        e.child(ns, "listOfLocalParameters")
            .map(|l| l.elements().filter_map(|p| p.attr("id").map(String::from)).collect())
            .unwrap_or_default()
    } else {
        locals.to_vec()
    };
    for c in e.elements_mut() {
        rename_refs(c, ns, map, &shadow);
    }
}

fn is_sid(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && c.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// renameSIds (`SBMLIdConverter`): the elements whose id is in `currentIds` (not local parameters) get the id at
/// the same place in `newIds`, and every reference to them (attributes and math, core and packages) follows.
/// Lists of different lengths: [`Refusal::UnexpectedAttribute`]; a new id that is no SId: invalid attribute value.
pub fn rename_sids(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let (_, local) = s.local_parameter_list();
    s.model().ok_or_else(no_model)?;
    if !p.has("currentIds") || !p.has("newIds") {
        return Ok(false);
    }
    let (old, new) = (id_list(p.get("currentIds")), id_list(p.get("newIds")));
    if old.len() != new.len() {
        return Err(refuse(Refusal::UnexpectedAttribute, "currentIds and newIds differ in length"));
    }
    let mut ids = vec![];
    let mut root = s.xml.root.clone();
    collect_all_ids(&root, &ns, local, &mut ids);
    let mut map = HashMap::new();
    for (o, n) in old.iter().zip(&new) {
        if ids.contains(o) {
            if !is_sid(n) {
                return Err(refuse(Refusal::InvalidAttributeValue, format!("'{n}' is no SId")));
            }
            map.entry(o.clone()).or_insert(n.clone());
        }
    }
    if map.is_empty() {
        return Ok(false);
    }
    rename_ids(&mut root, &ns, &map, local)?;
    rename_refs(&mut root, &ns, &map, &[]);
    s.xml.root = root;
    Ok(true)
}

fn collect_all_ids(e: &Element, ns: &str, local: &str, out: &mut Vec<String>) {
    if e.name == "notes" || e.name == "annotation" || e.ns.as_deref() == Some(MATHML) {
        return;
    }
    let is_local = e.ns.as_deref() == Some(ns) && e.name == local && local == "localParameter";
    if !is_local {
        for a in e.attrs.iter().filter(|a| a.name == "id") {
            out.push(a.value.clone());
        }
    }
    for c in e.elements() {
        collect_all_ids(c, ns, local, out);
    }
}
