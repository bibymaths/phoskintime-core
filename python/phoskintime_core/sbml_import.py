"""SBML -> ``phoskintime-core-model/1`` (plain data, see ``schema/phoskintime-core-model-1.schema.json``).

The core model is always made from an SBML document that PhosKinTime wrote from its plan (``make_plan`` ->
``write_sbml``, or the PEtab export of the fit), so there is one model definition: the plan. This module only
translates; it adds no mathematics. Every SBML construct the format cannot express is refused by name
(``Unsupported``), never approximated.

Expressions are JSON trees: a number, a symbol (a string; ``"time"`` is the model time), or a list
``[op, arg, ...]`` with ``op`` one of ``OPS``. Function definitions are inlined; local parameters are renamed
``<reaction>__<id>``.

The libsbml import is local: the core package itself never needs libsbml (LGPL); the exporter runs where
PhosKinTime (which depends on libsbml) is installed.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

FORMAT = "phoskintime-core-model/1"

#: operators of the expression language: name -> arity (None: variadic, at least the given minimum in ``MIN_ARGS``)
OPS = {
    "+": None, "*": None, "-": 2, "/": 2, "neg": 1, "pow": 2,
    "exp": 1, "ln": 1, "log10": 1, "sqrt": 1, "abs": 1, "floor": 1, "ceil": 1,
    "sin": 1, "cos": 1, "tan": 1, "sinh": 1, "cosh": 1, "tanh": 1,
    "min": None, "max": None, "piecewise": None,
    "lt": 2, "leq": 2, "gt": 2, "geq": 2, "eq": 2, "neq": 2,
    "and": None, "or": None, "xor": None, "not": 1,
}
MIN_ARGS = {"+": 1, "*": 1, "min": 1, "max": 1, "piecewise": 1, "and": 1, "or": 1, "xor": 1}


class Unsupported(ValueError):
    """A construct the format ``phoskintime-core-model/1`` cannot express, named by ``feature``."""

    def __init__(self, feature: str, where: str = ""):
        self.feature, self.where = feature, where
        super().__init__(f"unsupported by {FORMAT}: {feature}" + (f" ({where})" if where else ""))


def _libsbml():
    import libsbml  # noqa: PLC0415 - optional, see the module docstring

    return libsbml


# --------------------------------------------------------------------------------------------------------------
# expressions
# --------------------------------------------------------------------------------------------------------------

def _ast_types(ls) -> dict[int, str]:
    names = {
        "AST_PLUS": "+", "AST_TIMES": "*", "AST_DIVIDE": "/", "AST_POWER": "pow", "AST_FUNCTION_POWER": "pow",
        "AST_FUNCTION_EXP": "exp", "AST_FUNCTION_LN": "ln", "AST_FUNCTION_ABS": "abs",
        "AST_FUNCTION_FLOOR": "floor", "AST_FUNCTION_CEILING": "ceil", "AST_FUNCTION_SIN": "sin",
        "AST_FUNCTION_COS": "cos", "AST_FUNCTION_TAN": "tan", "AST_FUNCTION_SINH": "sinh",
        "AST_FUNCTION_COSH": "cosh", "AST_FUNCTION_TANH": "tanh", "AST_FUNCTION_PIECEWISE": "piecewise",
        "AST_RELATIONAL_LT": "lt", "AST_RELATIONAL_LEQ": "leq", "AST_RELATIONAL_GT": "gt",
        "AST_RELATIONAL_GEQ": "geq", "AST_RELATIONAL_EQ": "eq", "AST_RELATIONAL_NEQ": "neq",
        "AST_LOGICAL_AND": "and", "AST_LOGICAL_OR": "or", "AST_LOGICAL_XOR": "xor", "AST_LOGICAL_NOT": "not",
        "AST_FUNCTION_MAX": "max", "AST_FUNCTION_MIN": "min",
    }
    return {getattr(ls, k): v for k, v in names.items() if hasattr(ls, k)}


def _rel_chain(op: str, args: list) -> Any:
    """SBML relations are n-ary (a < b < c); the format's are binary: a chain becomes an ``and``."""
    if len(args) == 2:
        return [op, args[0], args[1]]
    if len(args) < 2:
        raise Unsupported(f"relation '{op}' with {len(args)} argument(s)")
    return ["and", *[[op, args[i], args[i + 1]] for i in range(len(args) - 1)]]


class Expr:
    """libsbml ASTNode -> expression tree, with the model's function definitions inlined."""

    def __init__(self, functions: dict[str, tuple[list[str], Any]] | None = None):
        self.ls = _libsbml()
        self.types = _ast_types(self.ls)
        # the caller's dict itself (not `or {}`: an empty dict passed in is filled later, by the function
        # definitions, and must be the one this reads)
        self.functions = functions if functions is not None else {}

    def __call__(self, node, where: str, rename: dict[str, str] | None = None) -> Any:
        if node is None:
            raise Unsupported("missing math", where)
        return self._walk(node, where, rename or {})

    def _walk(self, n, where: str, rename: dict[str, str]) -> Any:
        ls, t = self.ls, n.getType()
        kids = [self._walk(n.getChild(i), where, rename) for i in range(n.getNumChildren())] \
            if t != ls.AST_LAMBDA else []
        if t in (ls.AST_INTEGER,):
            return float(n.getInteger())
        if t in (ls.AST_REAL, ls.AST_REAL_E, ls.AST_RATIONAL):
            return float(n.getValue())
        if t == ls.AST_NAME:
            name = n.getName()
            return rename.get(name, name)
        if t == ls.AST_NAME_TIME:
            return "time"
        if t == ls.AST_CONSTANT_PI:
            return 3.141592653589793
        if t == ls.AST_CONSTANT_E:
            return 2.718281828459045
        if t == ls.AST_CONSTANT_TRUE:
            return 1.0
        if t == ls.AST_CONSTANT_FALSE:
            return 0.0
        if t == getattr(ls, "AST_NAME_AVOGADRO", -999):
            raise Unsupported("csymbol avogadro", where)
        if t == ls.AST_FUNCTION_DELAY:
            raise Unsupported("delay()", where)
        if t == getattr(ls, "AST_FUNCTION_RATE_OF", -999):
            raise Unsupported("rateOf()", where)
        if t == ls.AST_MINUS:
            if len(kids) == 1:
                return ["neg", kids[0]]
            if len(kids) == 2:
                return ["-", kids[0], kids[1]]
            raise Unsupported(f"minus with {len(kids)} arguments", where)
        if t == ls.AST_PLUS:
            return 0.0 if not kids else (kids[0] if len(kids) == 1 else _flat("+", kids))
        if t == ls.AST_TIMES:
            return 1.0 if not kids else (kids[0] if len(kids) == 1 else _flat("*", kids))
        if t == ls.AST_FUNCTION_LOG:
            if len(kids) == 1:
                return ["log10", kids[0]]
            base, x = kids
            return ["log10", x] if base == 10.0 else ["/", ["ln", x], ["ln", base]]
        if t == ls.AST_FUNCTION_ROOT:
            if len(kids) == 1:
                return ["sqrt", kids[0]]
            deg, x = kids
            return ["sqrt", x] if deg == 2.0 else ["pow", x, ["/", 1.0, deg]]
        if t == ls.AST_FUNCTION:
            name = n.getName()
            if name not in self.functions:
                raise Unsupported(f"call of unknown function '{name}'", where)
            args, body = self.functions[name]
            if len(args) != len(kids):
                raise Unsupported(f"function '{name}' called with {len(kids)} arguments, needs {len(args)}", where)
            return _substitute(body, dict(zip(args, kids)))
        op = self.types.get(t)
        if op is None:
            raise Unsupported(f"MathML element '{n.getName() or t}' (libsbml AST type {t})", where)
        if op in ("lt", "leq", "gt", "geq", "eq"):
            return _rel_chain(op, kids)
        if op == "neq":
            if len(kids) != 2:
                raise Unsupported("neq with other than 2 arguments", where)
        if op == "pow" and len(kids) != 2:
            raise Unsupported(f"power with {len(kids)} arguments", where)
        if op == "piecewise" and not kids:
            raise Unsupported("empty piecewise", where)
        if op in ("and", "or") and not kids:
            return 1.0 if op == "and" else 0.0
        return [op, *kids]


def _flat(op: str, kids: list) -> list:
    """``op`` over ``kids``, a nested left operand of the same ``op`` merged in: libsbml returns a long sum as a
    left-nested binary tree; ``[op, [op, a, b], c]`` and ``[op, a, b, c]`` evaluate in the same order (left fold)."""
    first = kids[0]
    if isinstance(first, list) and first[0] == op:
        return [op, *first[1:], *kids[1:]]
    return [op, *kids]


def _substitute(expr: Any, env: dict[str, Any]) -> Any:
    if isinstance(expr, str):
        return env.get(expr, expr)
    if isinstance(expr, list):
        return [expr[0], *[_substitute(e, env) for e in expr[1:]]]
    return expr


def symbols(expr: Any, out: set | None = None) -> set[str]:
    """The symbols an expression reads."""
    out = set() if out is None else out
    if isinstance(expr, str):
        out.add(expr)
    elif isinstance(expr, list):
        for e in expr[1:]:
            symbols(e, out)
    return out


def _is_time(e: Any) -> bool:
    return e == "time" or (isinstance(e, list) and e[0] in ("/", "*") and len(e) == 3 and e[1] == "time"
                           and e[2] == 1.0)


def _tau_scale(e: Any, rules: dict, depth: int = 0) -> float | None:
    """``c`` if ``e`` is tau = ln(1 + time/c) with a literal c > 0 (c = 1 for ln(1 + time)), directly or through
    assignment rules (``rules``: target -> math; ``depth`` ends a cycle, which ``validate`` refuses later)."""
    if depth > len(rules):
        return None
    if isinstance(e, str):
        return _tau_scale(rules[e], rules, depth + 1) if e in rules else None
    if not (isinstance(e, list) and len(e) == 2 and e[0] == "ln"):
        return None
    s = e[1]
    if not (isinstance(s, list) and len(s) == 3 and s[0] == "+"):
        return None
    if isinstance(s[1], float) and s[1] == 1.0:
        x = s[2]
    elif isinstance(s[2], float) and s[2] == 1.0:
        x = s[1]
    else:
        return None
    if x == "time":
        return 1.0
    if isinstance(x, list) and len(x) == 3 and x[0] == "/" and x[1] == "time" and isinstance(x[2], float) \
            and 0.0 < x[2] < math.inf:
        return x[2]
    return None


def _tau_time(k: float, c: float) -> float:
    """The time of the knot tau = k: c (exp(k) - 1) rounded to 12 significant digits, as the native import."""
    try:
        t = c * math.expm1(k)
    except OverflowError:
        t = math.inf
    return float(f"{t:.11e}")


def time_breakpoints(expr: Any, out: set | None = None, rules: dict | None = None) -> set[float]:
    """Times ``c`` of the comparisons ``time <op> c`` (or ``c <op> time``) in an expression, and the times of the
    knots of comparisons of tau = ln(1 + time/c) with a literal: where a piecewise input changes its piece, so the
    integrator can stop there. ``rules``: the assignment rules tau may be defined by (target -> math)."""
    out = set() if out is None else out
    rules = {} if rules is None else rules
    if isinstance(expr, list):
        if expr[0] in ("lt", "leq", "gt", "geq", "eq", "neq") and len(expr) == 3:
            a, b = expr[1], expr[2]
            c = b if _is_time(a) and isinstance(b, float) else a if _is_time(b) and isinstance(a, float) else None
            if c is None:
                for g, k in ((a, b), (b, a)):
                    if isinstance(k, float):
                        scale = _tau_scale(g, rules)
                        if scale is not None:
                            c = k if k != k else _tau_time(k, scale)
                            break
            if c is not None:
                if c != c:
                    raise Unsupported("a comparison of the time with NaN")
                out.add(c)
        for e in expr[1:]:
            time_breakpoints(e, out, rules)
    return out


def check_expr(expr: Any, where: str = "") -> None:
    """Raise ``Unsupported`` if ``expr`` is not a well-formed expression of the format."""
    if isinstance(expr, bool) or not isinstance(expr, (int, float, str, list)):
        raise Unsupported(f"expression node of type {type(expr).__name__}", where)
    if isinstance(expr, list):
        if not expr or expr[0] not in OPS:
            raise Unsupported(f"operator {expr[0] if expr else '<empty>'!r}", where)
        arity, n = OPS[expr[0]], len(expr) - 1
        if (arity is not None and n != arity) or (arity is None and n < MIN_ARGS[expr[0]]):
            raise Unsupported(f"operator {expr[0]!r} with {n} argument(s)", where)
        for e in expr[1:]:
            check_expr(e, where)


# --------------------------------------------------------------------------------------------------------------
# the model
# --------------------------------------------------------------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_document(sbml: str | Path):
    """(libsbml document, its text) of an SBML file or text; raises on read errors."""
    ls = _libsbml()
    p = Path(sbml) if not str(sbml).lstrip().startswith("<") else None
    text = p.read_text(encoding="utf-8") if p is not None else str(sbml)
    doc = ls.readSBMLFromString(text)
    errors = [doc.getError(i) for i in range(doc.getNumErrors())
              if doc.getError(i).getSeverity() >= ls.LIBSBML_SEV_ERROR]
    if errors or doc.getModel() is None:
        msg = "; ".join(e.getMessage().strip() for e in errors[:3]) or "no model"
        raise ValueError(f"cannot read the SBML document: {msg}")
    return doc, text


def from_sbml(sbml: str | Path, *, extras: dict | None = None) -> dict:
    """The core model of an SBML document (file path or text). ``extras``: fields the plan adds
    (``state_order``, ``breakpoints``, ``source``), copied as given."""
    ls = _libsbml()
    doc, text = read_document(sbml)
    m = doc.getModel()
    where = m.getId() or "model"

    for i in range(doc.getNumPlugins()):
        pkg = doc.getPlugin(i).getPackageName()
        # l3v2extendedmath: libsbml's own plugin for the MathML that SBML Level 3 Version 2 core adds (max, min,
        # rem, ...), enabled and "required" in every Version 2 document; not an SBML package
        if pkg and doc.isPackageEnabled(pkg) and pkg not in ("core", "l3v2extendedmath"):
            if doc.getPkgRequired(pkg):
                raise Unsupported(f"required SBML package '{pkg}'")
    if m.getNumConstraints():
        pass  # constraints do not change the mathematics; they are not checked by the core (recorded)
    if m.isSetConversionFactor():
        raise Unsupported("model conversionFactor")

    # function definitions (inlined)
    functions: dict[str, tuple[list[str], Any]] = {}
    expr = Expr(functions)
    for i in range(m.getNumFunctionDefinitions()):
        fd = m.getFunctionDefinition(i)
        lam = fd.getMath()
        if lam is None or lam.getType() != ls.AST_LAMBDA:
            raise Unsupported(f"function definition '{fd.getId()}' without lambda")
        nargs = lam.getNumBvars()
        args = [lam.getChild(k).getName() for k in range(nargs)]
        body = Expr(functions)(lam.getChild(lam.getNumChildren() - 1), f"function {fd.getId()}")
        functions[fd.getId()] = (args, body)

    rules_assign, rules_rate = {}, {}
    for i in range(m.getNumRules()):
        r = m.getRule(i)
        if r.isAlgebraic():
            raise Unsupported("algebraic rule", f"rule {i}")
        tgt = r.getVariable()
        e = expr(r.getMath(), f"rule {tgt}")
        (rules_assign if r.isAssignment() else rules_rate)[tgt] = e

    event_targets: set[str] = set()
    events = []
    for i in range(m.getNumEvents()):
        ev = m.getEvent(i)
        eid = ev.getId() or f"event_{i}"
        if ev.isSetDelay():
            raise Unsupported("event delay", eid)
        if ev.isSetPriority():
            raise Unsupported("event priority", eid)
        tr = ev.getTrigger()
        if tr is None or tr.getMath() is None:
            raise Unsupported("event without trigger", eid)
        assigns = []
        for k in range(ev.getNumEventAssignments()):
            ea = ev.getEventAssignment(k)
            event_targets.add(ea.getVariable())
            assigns.append({"target": ea.getVariable(), "math": expr(ea.getMath(), f"event {eid}")})
        events.append({
            "id": eid, "trigger": expr(tr.getMath(), f"event {eid} trigger"),
            "persistent": bool(tr.getPersistent()) if tr.isSetPersistent() else True,
            "initial_value": bool(tr.getInitialValue()) if tr.isSetInitialValue() else True,
            "use_values_from_trigger_time": bool(ev.getUseValuesFromTriggerTime())
            if ev.isSetUseValuesFromTriggerTime() else True,
            "assignments": assigns,
        })

    constants: dict[str, float] = {}
    discrete: dict[str, float] = {}
    states: list[dict] = []
    assignments: dict[str, Any] = {}
    sizes: dict[str, float] = {}

    def value_or_nan(obj, getter="getValue"):
        v = getattr(obj, getter)()
        return float(v)

    for i in range(m.getNumCompartments()):
        c = m.getCompartment(i)
        cid = c.getId()
        if not c.getConstant() and (cid in rules_rate or cid in event_targets):
            raise Unsupported("compartment of changing size", cid)
        size = float(c.getSize()) if c.isSetSize() else float("nan")
        sizes[cid] = size
        if cid in rules_assign:
            raise Unsupported("compartment size set by an assignment rule", cid)
        constants[cid] = size

    for i in range(m.getNumParameters()):
        p = m.getParameter(i)
        pid = p.getId()
        val = float(p.getValue()) if p.isSetValue() else float("nan")
        if pid in rules_assign:
            continue
        if pid in rules_rate:
            states.append({"id": pid, "initial": val, "kind": "parameter"})
        elif pid in event_targets or not p.getConstant():
            discrete[pid] = val
        else:
            constants[pid] = val

    # A compartment whose size an initial assignment sets (an assignment or rate rule and events are refused): the
    # size attribute is not its size, which is the compartment's symbol from the start on. Conversions between
    # amounts and concentrations of its species are written with that symbol.
    ia_symbols = {m.getInitialAssignment(i).getSymbol() for i in range(m.getNumInitialAssignments())}
    from_size: list[dict] = []   # initial assignments for species initial values that need the compartment
    per_size: dict[str, str] = {}   # concentration species of such a compartment -> the compartment

    species_scale: dict[str, float] = {}   # 1 / compartment size of a concentration species' rates, else 1
    for i in range(m.getNumSpecies()):
        s = m.getSpecies(i)
        sid_ = s.getId()
        if s.isSetConversionFactor():
            raise Unsupported("species conversionFactor", sid_)
        comp = s.getCompartment()
        size = sizes.get(comp, float("nan"))
        amount_only = bool(s.getHasOnlySubstanceUnits())
        live = comp in sizes and comp in ia_symbols
        converted = None   # the initial value as an expression of the compartment's symbol
        if s.isSetInitialAmount():
            amount = float(s.getInitialAmount())
            if amount_only:
                init = amount
            elif live:
                init = float("nan")
                converted = ["/", amount, comp] if amount == amount else None
            else:
                init = amount / size
        elif s.isSetInitialConcentration():
            conc = float(s.getInitialConcentration())
            if not amount_only:
                init = conc
            elif live:
                init = float("nan")
                converted = ["*", conc, comp] if conc == conc else None
            else:
                init = conc * size
        else:
            init = float("nan")
        if converted is not None and sid_ not in ia_symbols and sid_ not in rules_assign:
            from_size.append({"target": sid_, "math": converted})
        if amount_only:
            species_scale[sid_] = 1.0
        elif live:
            species_scale[sid_] = 1.0
            per_size[sid_] = comp
        else:
            species_scale[sid_] = 1.0 / size
            if not (size == size):
                raise Unsupported("concentration species in a compartment without size", sid_)
        if sid_ in rules_assign:
            continue
        if sid_ in rules_rate:
            states.append({"id": sid_, "initial": init, "kind": "species"})
        elif s.getBoundaryCondition() or s.getConstant():
            if sid_ in event_targets:
                discrete[sid_] = init
            else:
                constants[sid_] = init
        else:
            states.append({"id": sid_, "initial": init, "kind": "species"})

    state_ids = {s["id"] for s in states}
    reaction_ids = {m.getReaction(i).getId() for i in range(m.getNumReactions())}
    reactions = []
    for i in range(m.getNumReactions()):
        r = m.getReaction(i)
        rid = r.getId()
        if r.isSetFast() and r.getFast():
            raise Unsupported("fast reaction", rid)
        kl = r.getKineticLaw()
        if kl is None or kl.getMath() is None:
            raise Unsupported("reaction without kinetic law", rid)
        rename = {}
        local = [kl.getLocalParameter(k) for k in range(kl.getNumLocalParameters())] + \
                [kl.getParameter(k) for k in range(kl.getNumParameters())]
        for lp in local:
            new = f"{rid}__{lp.getId()}"
            rename[lp.getId()] = new
            constants[new] = float(lp.getValue())
        rate = expr(kl.getMath(), f"reaction {rid}", rename)
        stoich: dict[str, float] = {}
        for refs, sign in ((r.getListOfReactants(), -1.0), (r.getListOfProducts(), 1.0)):
            for k in range(refs.size()):
                sr = refs.get(k)
                if sr.isSetStoichiometryMath() if hasattr(sr, "isSetStoichiometryMath") else False:
                    raise Unsupported("stoichiometryMath", rid)
                if sr.isSetId() and (sr.getId() in rules_assign or sr.getId() in rules_rate
                                     or sr.getId() in event_targets):
                    raise Unsupported("variable stoichiometry", rid)
                st = float(sr.getStoichiometry()) if sr.isSetStoichiometry() else 1.0
                sp = sr.getSpecies()
                stoich[sp] = stoich.get(sp, 0.0) + sign * st
        terms = []
        divided: dict[str, list] = {}   # compartment -> the terms whose rate is divided by it
        for sp, st in stoich.items():
            if st == 0.0:
                continue
            spec = m.getSpecies(sp)
            if spec is None:
                raise Unsupported(f"reaction on unknown species '{sp}'", rid)
            if spec.getBoundaryCondition() or spec.getConstant():
                continue
            if sp in rules_rate or sp in rules_assign:
                raise Unsupported("species changed by a reaction and a rule", sp)
            (divided.setdefault(per_size[sp], []) if sp in per_size else terms).append([sp, st * species_scale[sp]])
        reactions.append({"id": rid, "rate": rate, "stoichiometry": terms})
        for comp, moved in divided.items():
            new = f"{rid}__per_{comp}"
            while new in reaction_ids or new in constants or new in discrete or new in state_ids \
                    or new in rules_assign:
                new += "_"
            reaction_ids.add(new)
            reactions.append({"id": new, "rate": ["/", rate, comp], "stoichiometry": moved})

    for tgt, e in rules_assign.items():
        assignments[tgt] = e

    initial_assignments = []
    for i in range(m.getNumInitialAssignments()):
        ia = m.getInitialAssignment(i)
        tgt = ia.getSymbol()
        e = expr(ia.getMath(), f"initial assignment {tgt}")
        initial_assignments.append({"target": tgt, "math": e})
    initial_assignments.extend(from_size)

    for ev in events:
        for a in ev["assignments"]:
            if a["target"] in assignments:
                raise Unsupported("event assignment to a variable set by an assignment rule", a["target"])

    def clean(v):
        return None if v != v else v  # NaN -> null (allowed only where an initial assignment sets it)

    model = {
        "format": FORMAT,
        "id": m.getId() or "model",
        "source": {"sbml_sha256": sha256_text(text), "sbml_level": doc.getLevel(), "sbml_version": doc.getVersion()},
        "constants": [{"id": k, "value": clean(v)} for k, v in constants.items()],
        "discrete": [{"id": k, "value": clean(v)} for k, v in discrete.items()],
        "states": [{"id": s["id"], "initial": clean(s["initial"])} for s in states],
        "assignments": [{"target": k, "math": v} for k, v in assignments.items()],
        "initial_assignments": initial_assignments,
        "reactions": reactions,
        "rate_rules": [{"target": k, "math": v} for k, v in rules_rate.items()],
        "events": events,
        "observables": [],
        "breakpoints": [],
    }
    found: set[float] = set()
    for a in model["assignments"] + model["rate_rules"]:
        time_breakpoints(a["math"], found, assignments)
    for r in model["reactions"]:
        time_breakpoints(r["rate"], found, assignments)
    model["breakpoints"] = sorted(found)
    if extras:
        for k, v in extras.items():
            if k == "source":
                model["source"].update(v)
            elif k == "breakpoints":
                model["breakpoints"] = sorted(set(model["breakpoints"]) | {float(t) for t in v})
            else:
                model[k] = v
    restore_steady(model, m)
    validate(model)
    return model


#: the namespace of the steady-state start's annotation (docs/SBML_STEADY_STATE.md)
STEADY_NAMESPACE = "urn:phoskintime-core:steady-state:1"


def restore_steady(model: dict, m) -> None:
    """Restore the ``steady_state`` start recorded in the annotation of the libSBML model ``m``, as the Rust reader
    does: the states' ``initial`` values become the recorded guesses, the initial assignments that set states go back
    to their places. Without the annotation nothing changes."""
    ann = m.getAnnotation()
    children = [] if ann is None else [ann.getChild(i) for i in range(ann.getNumChildren())]
    start = next((c for c in children if c.getName() == "steadyState" and c.getURI() == STEADY_NAMESPACE), None)
    if start is None:
        return

    def bad(why: str):
        return ValueError(f"steady-state annotation: {why}")

    def attribute(node, key: str) -> str:
        if not node.hasAttr(key):
            raise bad(f"no attribute '{key}'")
        return node.getAttrValue(key)

    spec = {"t_hold": float(attribute(start, "tHold")), "tol": float(attribute(start, "tol"))}
    guesses: dict[str, float | None] = {}
    assignments = []
    for i in range(start.getNumChildren()):
        c = start.getChild(i)
        if c.isText():
            continue
        if c.getName() == "guess":
            guesses[attribute(c, "symbol")] = float(c.getAttrValue("value")) if c.hasAttr("value") else None
        elif c.getName() == "initialAssignment":
            entry = {"target": attribute(c, "symbol"), "math": json.loads(attribute(c, "math"))}
            assignments.append((int(attribute(c, "index")), entry))
        else:
            raise bad(f"unknown element <{c.getName()}>")
    for s in model["states"]:
        if s["id"] in guesses:
            s["initial"] = guesses.pop(s["id"])
    if guesses:
        raise bad(f"'{next(iter(guesses))}' is no state")
    for index, entry in sorted(assignments, key=lambda a: a[0]):
        model["initial_assignments"].insert(min(index, len(model["initial_assignments"])), entry)
    model["steady_state"] = spec


# --------------------------------------------------------------------------------------------------------------
# checks of the format (beyond the JSON Schema: names resolve, no cycles)
# --------------------------------------------------------------------------------------------------------------

def validate(model: dict) -> None:
    """Raise ``Unsupported`` / ``ValueError`` if the model is not a valid, self-consistent core model."""
    if model.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} document")
    defined: dict[str, str] = {}

    def define(name: str, kind: str):
        if name == "time":
            raise ValueError("'time' is reserved")
        if name in defined:
            raise ValueError(f"'{name}' defined twice ({defined[name]}, {kind})")
        defined[name] = kind

    for c in model["constants"]:
        define(c["id"], "constant")
    for c in model["discrete"]:
        define(c["id"], "discrete")
    for s in model["states"]:
        define(s["id"], "state")
    for a in model["assignments"]:
        define(a["target"], "assignment")

    def reads(e, where):
        check_expr(e, where)
        for s in symbols(e):
            if s != "time" and s not in defined:
                raise ValueError(f"{where}: unknown symbol '{s}'")

    for a in model["assignments"]:
        reads(a["math"], f"assignment {a['target']}")
    for a in model["initial_assignments"]:
        if a["target"] not in defined or defined[a["target"]] == "assignment":
            raise ValueError(f"initial assignment to '{a['target']}', which is no constant, discrete or state")
        reads(a["math"], f"initial assignment {a['target']}")
    for r in model["reactions"]:
        reads(r["rate"], f"reaction {r['id']}")
        for sp, _st in r["stoichiometry"]:
            if defined.get(sp) != "state":
                raise ValueError(f"reaction {r['id']}: '{sp}' is no state")
    for r in model["rate_rules"]:
        if defined.get(r["target"]) != "state":
            raise ValueError(f"rate rule of '{r['target']}', which is no state")
        reads(r["math"], f"rate rule {r['target']}")
    for ev in model["events"]:
        reads(ev["trigger"], f"event {ev['id']}")
        for a in ev["assignments"]:
            if defined.get(a["target"]) not in ("state", "discrete", "constant"):
                raise ValueError(f"event {ev['id']} assigns '{a['target']}', which is no state or variable")
            reads(a["math"], f"event {ev['id']}")
    for o in model.get("observables", []):
        reads(o["math"], f"observable {o['id']}")
        if o.get("noise") is not None:
            reads(o["noise"], f"observable {o['id']} noise")
    with_ia = {a["target"] for a in model["initial_assignments"]}
    for kind, key in (("constants", "value"), ("discrete", "value"), ("states", "initial")):
        for c in model[kind]:
            if c[key] is None and c["id"] not in with_ia:
                raise Unsupported("value not set and no initial assignment", c["id"])
    order = model.get("state_order")
    if order is not None:
        missing = [s for s in order if defined.get(s) != "state"]
        if missing:
            raise ValueError(f"state_order names {len(missing)} non-states, e.g. {missing[:3]}")
    # assignment rules must have no cycle
    deps = {a["target"]: symbols(a["math"]) & {b["target"] for b in model["assignments"]}
            for a in model["assignments"]}
    seen: dict[str, int] = {}

    def visit(n, stack):
        if seen.get(n) == 2:
            return
        if seen.get(n) == 1:
            raise Unsupported("cycle of assignment rules", " -> ".join(stack + [n]))
        seen[n] = 1
        for d in deps[n]:
            visit(d, stack + [n])
        seen[n] = 2

    for n in deps:
        visit(n, [])
