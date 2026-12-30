//! Condition entries that a constant's number cannot express: a parameter of the table as the value, or a target
//! whose value the model itself sets at the start (a species, a discrete variable, a constant with an initial
//! assignment). Both become new constants of the model, so the problem's conditions stay numbers and every
//! derivative goes through the model's own terms.
//!
//! The value of a condition is `X__cond + Σ_p X__cond_is_p · p` (`X__cond`: its number, else 0; `X__cond_is_p`: 1
//! where it names `p`). A plain constant `X` becomes that assignment (`X__cond` defaulting to the model's value). A
//! species, discrete variable or assigned constant gets an initial assignment `piecewise(value, X__cond_set == 1,
//! original)`, so a condition that does not set it keeps the model's start.

use super::*;

/// One value of a condition table.
pub(super) enum Val {
    Num(f64),
    /// A parameter of the table, by id.
    Par(String),
}

/// Conditions as written, and as numbers for the model they have rewritten.
pub(super) type Conditions = Vec<(String, Vec<(String, f64)>)>;

fn list<'a>(model: &'a J, key: &str) -> impl Iterator<Item = &'a J> {
    model.get(key).and_then(|c| c.as_arr()).into_iter().flatten()
}

fn push(model: &mut J, key: &str, value: J) {
    model.get_mut(key).and_then(|c| c.as_arr_mut()).expect("a list of the model").push(value);
}

fn with_id<'a>(model: &'a J, key: &str, field: &str, id: &str) -> Option<&'a J> {
    list(model, key).find(|c| c.get(field).and_then(|i| i.as_str()) == Some(id))
}

/// The conditions in numbers, the model rewritten where they need it, and the conditions that set the start of a
/// species or discrete variable (which a pre-equilibration would overwrite).
pub(super) fn lower(
    model: &mut J,
    conds: &[(String, Vec<(String, Val)>)],
    param_ids: &HashSet<String>,
    from_size: &HashSet<String>,
) -> Result<(Conditions, HashSet<String>), Error> {
    let mut targets: Vec<&str> = vec![];
    for (cid, vals) in conds {
        for (k, v) in vals {
            if let Val::Par(p) = v {
                if !param_ids.contains(p) {
                    return Err(unsupported(&format!("condition {cid:?}: {k} = {p:?} names no parameter of the table"), ""));
                }
            }
            if !targets.contains(&k.as_str()) {
                targets.push(k);
            }
        }
    }
    let mut taken: HashSet<String> = param_ids.clone();
    for (key, field) in [("constants", "id"), ("discrete", "id"), ("states", "id"), ("assignments", "target"), ("reactions", "id")] {
        taken.extend(list(model, key).filter_map(|c| c.get(field).and_then(|i| i.as_str()).map(String::from)));
    }
    let mut fresh = |name: String| {
        let mut name = name;
        while !taken.insert(name.clone()) {
            name.push('_');
        }
        name
    };
    // per rewritten target: the constants a condition sets
    struct New {
        value: String,
        set: Option<String>,
        is: Vec<(String, String)>,
        start: bool,
    }
    let mut new: HashMap<&str, New> = HashMap::new();
    let mut assignments: Vec<J> = vec![];
    for &x in &targets {
        let state = with_id(model, "states", "id", x);
        let discrete = with_id(model, "discrete", "id", x);
        let constant = with_id(model, "constants", "id", x);
        let assigned = with_id(model, "initial_assignments", "target", x).map(|a| a.get("math").expect("math").clone());
        let names: Vec<&String> = conds
            .iter()
            .flat_map(|(_, v)| v.iter().filter(|(k, _)| k == x))
            .filter_map(|(_, v)| match v {
                Val::Par(p) => Some(p),
                Val::Num(_) => None,
            })
            .collect();
        let start = state.is_some() || discrete.is_some();
        let needed = start || assigned.is_some() || !names.is_empty();
        if !needed || from_size.contains(x) || (!start && constant.is_none()) {
            if !names.is_empty() {
                return Err(unsupported(&format!("a condition sets {x:?}, which is not a constant of the model, to a parameter"), ""));
            }
            continue;
        }
        let own = state
            .and_then(|s| s.get("initial"))
            .or_else(|| discrete.or(constant).and_then(|c| c.get("value")))
            .filter(|v| !matches!(v, J::Null))
            .cloned()
            .unwrap_or(J::Float(f64::NAN));
        let value = fresh(format!("{x}__cond"));
        let by_start = start || assigned.is_some();
        let set = by_start.then(|| fresh(format!("{x}__cond_set")));
        let mut is: Vec<(String, String)> = vec![];
        for p in names {
            if !is.iter().any(|(q, _)| q == p) {
                is.push((p.clone(), fresh(format!("{x}__cond_is_{p}"))));
            }
        }
        let default = if by_start { J::Float(0.0) } else { own.clone() };
        let add = |model: &mut J, id: &str, v: J| push(model, "constants", J::obj(vec![("id", J::s(id)), ("value", v)]));
        add(model, &value, default);
        if let Some(set) = &set {
            add(model, set, J::Float(0.0));
        }
        for (_, c) in &is {
            add(model, c, J::Float(0.0));
        }
        let mut math = J::s(&value);
        if !is.is_empty() {
            let mut sum = vec![J::s("+"), math];
            sum.extend(is.iter().map(|(p, c)| J::Arr(vec![J::s("*"), J::s(c), J::s(p)])));
            math = J::Arr(sum);
        }
        if let Some(set) = &set {
            let when = J::Arr(vec![J::s("eq"), J::s(set), J::Float(1.0)]);
            let math = J::Arr(vec![J::s("piecewise"), math, when, assigned.unwrap_or(own)]);
            let ia = J::obj(vec![("target", J::s(x)), ("math", math.clone())]);
            let at = list(model, "initial_assignments").position(|a| a.get("target").and_then(|t| t.as_str()) == Some(x));
            match at {
                Some(i) => model.get_mut("initial_assignments").and_then(|c| c.as_arr_mut()).expect("list")[i] = ia,
                None => push(model, "initial_assignments", ia),
            }
        } else {
            model.get_mut("constants").and_then(|c| c.as_arr_mut()).expect("constants").retain(|c| c.get("id").and_then(|i| i.as_str()) != Some(x));
            assignments.push(J::obj(vec![("target", J::s(x)), ("math", math)]));
        }
        new.insert(x, New { value, set, is, start });
    }
    if !assignments.is_empty() {
        // first: they read constants only, and other assignments may read them
        let list = model.get_mut("assignments").and_then(|c| c.as_arr_mut()).expect("assignments");
        list.splice(0..0, assignments);
    }
    let mut started = HashSet::new();
    let out = conds
        .iter()
        .map(|(cid, vals)| {
            let mut v = vec![];
            for (k, val) in vals {
                let Some(n) = new.get(k.as_str()) else {
                    let Val::Num(f) = val else { unreachable!("a parameter value was rewritten or refused") };
                    v.push((k.clone(), *f));
                    continue;
                };
                if n.start {
                    started.insert(cid.clone());
                }
                if let Some(set) = &n.set {
                    v.push((set.clone(), 1.0));
                }
                v.push((n.value.clone(), match val {
                    Val::Num(f) => *f,
                    Val::Par(_) => 0.0,
                }));
                if let Val::Par(p) = val {
                    v.push((n.is.iter().find(|(q, _)| q == p).expect("listed").1.clone(), 1.0));
                }
            }
            (cid.clone(), v)
        })
        .collect();
    Ok((out, started))
}
