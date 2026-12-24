"""Generate crates/pkt-sim/src/integrate/tableaux.rs: the Butcher tableaux of diffrax's Runge-Kutta solvers and SciPy's RK23,
RK45 and DOP853, read from their source files (published coefficients; diffrax Apache-2.0, SciPy BSD-3-Clause).

diffrax's sources are parsed, never run: module-level numeric assignments and the keyword arguments of each
`ButcherTableau(...)` are evaluated by a small evaluator (numbers, names, + - * / **, np.array, np.sqrt, tuples).

    .ref-env/bin/python -I tools/gen_tableaux.py <diffrax package dir> - > crates/pkt-sim/src/integrate/tableaux.rs

SciPy's tableaux are read from the installed SciPy (the reference environment), diffrax's from its source.
"""
from __future__ import annotations

import ast
import math
import sys
from fractions import Fraction
from pathlib import Path


class Ev:
    def __init__(self):
        self.env: dict[str, object] = {}

    def ev(self, n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.Name):
            return self.env[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -self.ev(n.operand)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd):
            return self.ev(n.operand)
        if isinstance(n, ast.BinOp):
            a, b = self.ev(n.left), self.ev(n.right)
            op = type(n.op)
            if isinstance(a, list) or isinstance(b, list):
                al = a if isinstance(a, list) else None
                bl = b if isinstance(b, list) else None
                ln = len(al or bl)
                aa = al or [a] * ln
                bb = bl or [b] * ln
                return [self._bin(op, x, y) for x, y in zip(aa, bb)]
            return self._bin(op, a, b)
        if isinstance(n, (ast.Tuple, ast.List)):
            return [self.ev(e) for e in n.elts]
        if isinstance(n, ast.Call):
            f = ast.unparse(n.func)
            if f in ("np.array", "np.asarray"):
                v = self.ev(n.args[0])
                return [float(x) if not isinstance(x, list) else x for x in v]
            if f in ("np.sqrt", "math.sqrt"):
                return math.sqrt(self.ev(n.args[0]))
            if f == "float":
                return float(self.ev(n.args[0]))
            if f == "np.zeros":
                return [0.0] * int(self.ev(n.args[0]))
            if f == "poly":  # kvaerno4: np.polyval(args, γ)
                x = self.env["γ"]
                acc = 0.0
                for a in [self.ev(a) for a in n.args]:
                    acc = acc * x + a
                return acc
            raise ValueError(f"call {f}")
        if isinstance(n, ast.Subscript):
            v = self.ev(n.value)
            if isinstance(n.slice, ast.Slice):
                lo = None if n.slice.lower is None else int(self.ev(n.slice.lower))
                hi = None if n.slice.upper is None else int(self.ev(n.slice.upper))
                return v[lo:hi]
            return v[int(self.ev(n.slice))]
        raise ValueError(f"node {ast.dump(n)[:80]}")

    @staticmethod
    def _bin(op, a, b):
        if op is ast.Add:
            return a + b
        if op is ast.Sub:
            return a - b
        if op is ast.Mult:
            return a * b
        if op is ast.Div:
            return a / b
        if op is ast.Pow:
            return a**b
        raise ValueError(op)


def tableaux_of(path: Path) -> dict[str, dict]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    ev = Ev()
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            v = node.value
            if isinstance(v, ast.Call) and ast.unparse(v.func) == "ButcherTableau":
                out[name] = {k.arg: ev.ev(k.value) for k in v.keywords}
                continue
            try:
                ev.env[name] = ev.ev(v)
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                pass
    return out


def scipy_rk(_ivp: Path) -> dict[str, dict]:
    """RK23, RK45 (class attributes C, A, B, E) and DOP853 (dop853_coefficients), from the installed SciPy."""
    from scipy.integrate._ivp import dop853_coefficients as d8
    from scipy.integrate._ivp.rk import RK23, RK45

    out = {k.__name__: {"A": k.A.tolist(), "B": k.B.tolist(), "C": k.C.tolist(), "E": k.E.tolist()} for k in (RK23, RK45)}
    out["DOP853"] = {"N_STAGES": d8.N_STAGES, "A": d8.A.tolist(), "B": d8.B.tolist(), "C": d8.C.tolist(),
                     "E3": d8.E3.tolist(), "E5": d8.E5.tolist()}
    import scipy

    out["version"] = scipy.__version__
    return out


def rs_arr(v):
    return "&[" + ", ".join(repr(float(x)) for x in v) + "]"


def main():
    dfx = Path(sys.argv[1])
    ivp = Path(sys.argv[2])
    solver = dfx / "_solver"
    rows = []
    # one doc line per tableau: diffrax's solver name and what the tableau is
    docs = {
        "heun": "diffrax `Heun`: explicit, order 2.", "midpoint": "diffrax `Midpoint`: explicit, order 2.",
        "ralston": "diffrax `Ralston`: explicit, order 2.", "bosh3": "diffrax `Bosh3`: explicit, order 3(2).",
        "tsit5": "diffrax `Tsit5`: explicit, order 5(4).", "dopri5": "diffrax `Dopri5`: explicit, order 5(4).",
        "dopri8": "diffrax `Dopri8`: explicit, order 8.", "kvaerno3": "diffrax `Kvaerno3`: ESDIRK, order 3(2).",
        "kvaerno4": "diffrax `Kvaerno4`: ESDIRK, order 4(3).", "kvaerno5": "diffrax `Kvaerno5`: ESDIRK, order 5(4).",
        "kencarp3": "diffrax `KenCarp3`: its ESDIRK (implicit) tableau.",
        "kencarp4": "diffrax `KenCarp4`: its ESDIRK (implicit) tableau.",
        "kencarp5": "diffrax `KenCarp5`: its ESDIRK (implicit) tableau.",
        "sil3": "diffrax `Sil3`: its implicit tableau.",
    }
    wanted = {
        "euler": None, "heun": "_heun_tableau", "midpoint": "_midpoint_tableau", "ralston": "_ralston_tableau",
        "bosh3": "_bosh3_tableau", "tsit5": "_tsit5_tableau", "dopri5": "_dopri5_tableau",
        "dopri8": "_dopri8_tableau", "kvaerno3": "_kvaerno3_tableau", "kvaerno4": "_kvaerno4_tableau",
        "kvaerno5": "_kvaerno5_tableau", "kencarp3": "_implicit_tableau", "kencarp4": "_implicit_tableau",
        "kencarp5": "_implicit_tableau", "sil3": "_implicit_tableau",
    }
    print("//! Butcher tableaux, generated by tools/gen_tableaux.py: do not edit.")
    print("//!")
    print(f"//! diffrax {dfx.parent.name if dfx.name == 'diffrax' else dfx} (Apache-2.0) `_solver/*.py` and SciPy "
          "`integrate/_ivp/rk.py`, `dop853_coefficients.py` (BSD-3-Clause): published coefficients.")
    print("//! KenCarp3/4/5 and Sil3: the implicit (ESDIRK/EDIRK) tableau of the IMEX pair.")
    print()
    print("/// The coefficients of one Runge-Kutta method as published; [`crate::rk::Tableau`] is the form the step uses.")
    print("pub struct Tab {")
    print("    /// the method's name")
    print("    pub name: &'static str,")
    print("    /// strictly lower part, row i has i entries (stage i+1)")
    print("    pub a_lower: &'static [&'static [f64]],")
    print("    /// diagonal `a[i][i]` per stage; 0 marks an explicit stage")
    print("    pub a_diag: &'static [f64],")
    print("    /// diffrax's predictor for the Newton start of each implicit stage (rows as a_lower), if any")
    print("    pub a_pred: &'static [&'static [f64]],")
    print("    /// weights of the stage derivatives in the new state")
    print("    pub b: &'static [f64],")
    print("    /// b - b_embedded (empty: no error estimate)")
    print("    pub b_err: &'static [f64],")
    print("    /// stage times as fractions of the step")
    print("    pub c: &'static [f64],")
    print("}")
    print()
    for key, var in wanted.items():
        if var is None:
            continue
        tabs = tableaux_of(solver / f"{key}.py")
        t = tabs[var]
        a_lower = t["a_lower"]
        ns = len(t["b_sol"])
        diag = t.get("a_diagonal") or [0.0] * ns
        pred = t.get("a_predictor") or []
        c = [0.0] + list(t["c"])
        rows.append(key)
        print(f"/// {docs[key]}")
        print(f"pub const {key.upper()}: Tab = Tab {{")
        print(f"    name: {key!r},".replace("'", '"'))
        print("    a_lower: &[" + ", ".join(rs_arr(r) for r in a_lower) + "],")
        print(f"    a_diag: {rs_arr(diag)},")
        print("    a_pred: &[" + ", ".join(rs_arr(r) for r in pred) + "],")
        print(f"    b: {rs_arr(t['b_sol'])},")
        print(f"    b_err: {rs_arr(t.get('b_error') or [])},")
        print(f"    c: {rs_arr(c)},")
        print("};")
        print()
    sp = scipy_rk(ivp)
    for name in ("RK23", "RK45"):
        d = sp[name]
        A, B, E, C = d["A"], d["B"], d["E"], d["C"]
        ns = len(B)
        print(f"/// SciPy {name}: E has one entry more (the FSAL stage f(t+h, y_new)).")
        print(f"pub const SCIPY_{name}: Tab = Tab {{")
        print(f'    name: "scipy_{name.lower()}",')
        print("    a_lower: &[" + ", ".join(rs_arr(A[i][:i]) for i in range(1, ns)) + "],")
        print(f"    a_diag: {rs_arr([0.0] * ns)},")
        print("    a_pred: &[],")
        print(f"    b: {rs_arr(B)},")
        print(f"    b_err: {rs_arr(E)},")
        print(f"    c: {rs_arr(C)},")
        print("};")
        print()
    d = sp["DOP853"]
    ns = int(d["N_STAGES"])
    A, B, C = d["A"], d["B"], d["C"]
    print("/// SciPy DOP853 (12 stages; E3, E5 have 13 entries, the last for the FSAL stage)")
    print("pub const DOP853: Tab = Tab {")
    print('    name: "dop853",')
    print("    a_lower: &[" + ", ".join(rs_arr(A[i][:i]) for i in range(1, ns)) + "],")
    print(f"    a_diag: {rs_arr([0.0] * ns)},")
    print("    a_pred: &[],")
    print(f"    b: {rs_arr(B)},")
    print(f"    b_err: {rs_arr(d['E5'])},")
    print(f"    c: {rs_arr(C[:ns])},")
    print("};")
    print("/// Third-order error weights of SciPy's DOP853 (13 entries, the last for the FSAL stage).")
    print(f"pub const DOP853_E3: &[f64] = {rs_arr(d['E3'])};")


if __name__ == "__main__":
    main()
