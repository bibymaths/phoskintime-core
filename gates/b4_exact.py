"""Reference of gate B4's residual design-row columns (ACCEPTANCE.md, owner 2026-12-28): the forward-mode derivative
of a ``phoskintime-core-model/1`` document in mpmath, independent of the core. States and their d / d ln θ are
integrated together (adaptive Dormand-Prince 5(4)), stopping at every breakpoint and timed change. Reactions, rate
rules, assignments and initial assignments only: events and rest-state starts are ``Unsupported``.
"""
from __future__ import annotations

import numpy as np
from mpmath import mp, mpf

DIGITS = 30
TOLERANCES = (1e-10, 1e-12)  # the local error bound of the two runs


class Unsupported(Exception):
    pass


def _symbols(e, out):
    if isinstance(e, str):
        out.add(e)
    elif isinstance(e, list):
        for a in e[1:]:
            _symbols(a, out)
    return out


def _ordered(items: dict) -> list:
    """Targets of ``items`` (target -> formula) with every target after those it reads."""
    done, out, busy = set(), [], set()

    def visit(t):
        if t in done:
            return
        if t in busy:
            raise Unsupported(f"algebraic loop at {t}")
        busy.add(t)
        for s in _symbols(items[t], set()):
            if s != t and s in items:
                visit(s)
        done.add(t)
        out.append(t)

    for t in items:
        visit(t)
    return out


class _Code:
    """Python source of formulas over pairs (value ``v[i]``, derivative ``d[i]``)."""

    def __init__(self, index: dict, constants: list):
        self.index, self.constants, self.lines, self.n = index, constants, [], 0

    def constant(self, x: float) -> int:
        self.constants.append(x)
        return len(self.constants) - 1

    def new(self, value: str, deriv: str) -> tuple:
        self.n += 1
        v, d = f"a{self.n}", f"b{self.n}"
        self.lines += [f"{v} = {value}", f"{d} = {deriv}"]
        return v, d

    def emit(self, e) -> tuple:
        if isinstance(e, (int, float)):
            return f"c[{self.constant(float(e))}]", "Z"
        if isinstance(e, str):
            if e == "time":
                return "t", "Z"
            i = self.index[e]
            return f"v[{i}]", f"d[{i}]"
        op, args = e[0], e[1:]
        if op == "piecewise":
            # value, condition pairs and an otherwise; only the taken branch is evaluated
            self.n += 1
            v, d = f"a{self.n}", f"b{self.n}"
            self._branches(list(args), v, d)
            return v, d
        x = [self.emit(a) for a in args]
        if op == "+":
            return self.new(" + ".join(p[0] for p in x), " + ".join(p[1] for p in x))
        if op == "*":
            acc = x[0]
            for q in x[1:]:
                acc = self.new(f"{acc[0]} * {q[0]}", f"{acc[1]} * {q[0]} + {acc[0]} * {q[1]}")
            return acc
        if op == "-" and len(x) == 2:
            return self.new(f"{x[0][0]} - {x[1][0]}", f"{x[0][1]} - {x[1][1]}")
        if op in ("neg", "-"):
            return self.new(f"-{x[0][0]}", f"-{x[0][1]}")
        if op == "/":
            (a, da), (b, db) = x
            v, d = self.new(f"{a} / {b}", "Z")
            self.lines[-1] = f"{d} = ({da} - {v} * {db}) / {b}"
            return v, d
        if op == "pow":
            (a, da), (b, db) = x
            return self.new(f"{a} ** {b}",
                            f"(Z if {da} == 0 else {b} * {a} ** ({b} - 1) * {da})"
                            f" + (Z if {db} == 0 else {a} ** {b} * mp.log({a}) * {db})")
        if op == "abs":
            a, da = x[0]
            return self.new(f"abs({a})", f"(Z if {a} == 0 else {da} if {a} > 0 else -{da})")
        if op == "exp":
            a, da = x[0]
            v, d = self.new(f"mp.exp({a})", "Z")
            self.lines[-1] = f"{d} = {v} * {da}"
            return v, d
        compare = {"lt": "<", "leq": "<=", "gt": ">", "geq": ">="}
        if op in compare:
            # conditions read the time of the segment's middle (``tc``), so a stage at a segment's end stays in it
            a, b = ("tc" if p[0] == "t" else p[0] for p in x)
            return self.new(f"ONE if {a} {compare[op]} {b} else Z", "Z")
        raise Unsupported(f"operator {op}")

    def _branches(self, args, v, d):
        if len(args) < 2:
            if not args:
                raise Unsupported("piecewise without otherwise")
            a, da = self.emit(args[0])
            self.lines += [f"{v} = {a}", f"{d} = {da}"]
            return
        c, _ = self.emit(args[1])
        self.lines.append(f"if {c} != 0:")
        self._indented(args[:1], v, d)
        self.lines.append("else:")
        self._indented(args[2:], v, d)

    def _indented(self, args, v, d):
        start = len(self.lines)
        self._branches(args, v, d)
        self.lines[start:] = ["    " + line for line in self.lines[start:]]


def _compile(code: _Code, outputs: list):
    body = "".join(f"    {line}\n" for line in code.lines)
    src = f"def formulas(t, tc, v, d, c):\n{body}    return [{', '.join(outputs)}]\n"
    env = {"mp": mp, "Z": mpf(0), "ONE": mpf(1)}
    exec(compile(src, "formulas", "exec"), env)  # noqa: S102 - source generated from the model's formulas
    return env["formulas"]


def design_column(model: dict, consts: dict, parameter: str, changes, rows, tol: float, floor: float) -> np.ndarray:
    """d / d ln(``parameter``) of ln(max(y(t) / y(0), floor)) for each ``(state, t)`` of ``rows``."""
    if model.get("events") or model.get("steady_state"):
        raise Unsupported("events or rest-state start")
    with mp.workdps(DIGITS):
        names = [x["id"] for k in ("constants", "discrete", "states") for x in model[k]]
        for a in model["assignments"] + model["initial_assignments"]:
            if a["target"] not in names:
                names.append(a["target"])
        index = {n: i for i, n in enumerate(names)}
        states = [s["id"] for s in model["states"]]
        v = [mpf(0)] * len(names)
        d = [mpf(0)] * len(names)
        for x in model["constants"] + model["discrete"]:
            if x["value"] is not None:
                v[index[x["id"]]] = mpf(x["value"])
        for x in model["states"]:
            if x["initial"] is not None:
                v[index[x["id"]]] = mpf(x["initial"])
        for k, x in consts.items():
            v[index[k]] = mpf(float(x))
        d[index[parameter]] = v[index[parameter]]

        rules = {a["target"]: a["math"] for a in model["assignments"]}
        start = {**rules, **{a["target"]: a["math"] for a in model["initial_assignments"]}}
        constants: list = []
        # one function per target, in order: each is written before the next reads it
        for target in _ordered(start):
            code = _Code(index, constants)
            f = _compile(code, list(code.emit(start[target])))
            i = index[target]
            v[i], d[i] = f(mpf(0), mpf(0), v, d, [mpf(x) for x in constants])

        code = _Code(index, constants)
        for target in _ordered(rules):
            a, da = code.emit(rules[target])
            code.lines += [f"v[{index[target]}] = {a}", f"d[{index[target]}] = {da}"]
        dy = [["Z"] for _ in states]
        ddy = [["Z"] for _ in states]
        where = {s: k for k, s in enumerate(states)}
        for r in model["reactions"]:
            a, da = code.emit(r["rate"])
            for s, coef in r["stoichiometry"]:
                i = code.constant(float(coef))
                dy[where[s]].append(f"c[{i}] * {a}")
                ddy[where[s]].append(f"c[{i}] * {da}")
        for r in model["rate_rules"]:
            a, da = code.emit(r["math"])
            dy[where[r["target"]]].append(a)
            ddy[where[r["target"]]].append(da)
        rhs = _compile(code, [" + ".join(x) for x in dy + ddy])
        c = [mpf(x) for x in constants]
        n = len(states)
        slots = [index[s] for s in states]

        def f(t, tc, z):
            for k, i in enumerate(slots):
                v[i], d[i] = z[k], z[n + k]
            return rhs(t, tc, v, d, c)

        z = [v[i] for i in slots] + [d[i] for i in slots]
        times = {0.0: list(z)}
        last = max(float(t) for _, t in rows)
        stops = {0.0} | {float(t) for _, t in rows} | {float(b) for b in model["breakpoints"]}
        stops = sorted(s for s in stops | {float(t) for t, _ in changes} if 0.0 <= s <= last)
        h = mpf("1e-3")
        for a, b in zip(stops[:-1], stops[1:]):
            for t_change, values in changes:
                if float(t_change) == a:
                    for k, x in values.items():
                        v[index[k]], d[index[k]] = mpf(float(x)), mpf(0)
            z, h = _integrate(f, mpf(a), mpf(b), z, h, mpf(tol))
            times[b] = list(z)

        out = []
        for s, t in rows:
            k = where[s]
            y, y0 = times[float(t)][k], times[0.0][k]
            if y / y0 > floor:
                out.append(float(times[float(t)][n + k] / y - times[0.0][n + k] / y0))
            else:
                out.append(0.0)
        return np.asarray(out)


_A = ((1, 5), (3, 40, 9, 40), (44, 45, -56, 15, 32, 9), (19372, 6561, -25360, 2187, 64448, 6561, -212, 729),
      (9017, 3168, -355, 33, 46732, 5247, 49, 176, -5103, 18656))
_C = ((1, 5), (3, 10), (4, 5), (8, 9), (1, 1))
_B = ((35, 384), (0, 1), (500, 1113), (125, 192), (-2187, 6784), (11, 84))
_E = ((71, 57600), (0, 1), (-71, 16695), (71, 1920), (-17253, 339200), (22, 525), (-1, 40))


def _integrate(f, t, end, z, h, tol):
    """Dormand-Prince 5(4) from t to end with local error ``|e_i| <= tol (1e-6 + |z_i|)``; returns (z, next h)."""
    a = [[mpf(row[i]) / row[i + 1] for i in range(0, len(row), 2)] for row in _A]
    c = [mpf(p) / q for p, q in _C]
    b = [mpf(p) / q for p, q in _B]
    e = [mpf(p) / q for p, q in _E]
    tc = (t + end) / 2
    k1 = f(t, tc, z)
    n = len(z)
    for _ in range(10**6):
        last = t + h >= end
        step = end - t if last else h
        k = [k1]
        for row, ci in zip(a, c):
            k.append(f(t + ci * step, tc, [z[i] + step * mp.fdot(row, [kj[i] for kj in k]) for i in range(n)]))
        new = [z[i] + step * mp.fdot(b, [kj[i] for kj in k]) for i in range(n)]
        k.append(f(t + step, tc, new))
        err = max(abs(step * mp.fdot(e, [kj[i] for kj in k])) / (tol * (mpf("1e-6") + abs(new[i])))
                  for i in range(n))
        factor = min(mpf(5), max(mpf("0.2"), mpf("0.9") * (err + mpf("1e-30")) ** mpf("-0.2")))
        if err <= 1:
            t, z, k1 = t + step, new, k[-1]
            if last:
                return z, max(h, step * factor)
        h = step * factor
    raise Unsupported("too many steps")
