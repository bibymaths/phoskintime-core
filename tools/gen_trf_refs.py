"""Reference runs of SciPy's TRF for the tests of crates/pkt-trf (small invented problems, no data).

Run with the pinned reference environment:

    .ref-env-074/bin/python -I tools/gen_trf_refs.py           # tr_solver="exact": tests/fixtures/scipy_trf.json
    .ref-env-074/bin/python -I tools/gen_trf_refs.py --lsmr    # tr_solver="lsmr": tests/fixtures/scipy_trf_lsmr.json
    .ref-env-074/bin/python -I tools/gen_trf_refs.py --loss    # robust losses: tests/fixtures/scipy_trf_loss.json

--loss: every case with every robust loss (soft_l1, huber, cauchy, arctan) and two f_scale values, tr_solver
"exact", with SciPy's gradient at the start (a run with max_nfev=1) and at the solution.

Writes crates/pkt-trf/tests/fixtures/scipy_trf.json: per problem its definition (name, data, x0, bounds,
options) and SciPy's result of least_squares(method="trf", tr_solver="exact", loss="linear") with an analytic
Jacobian: x, cost, status, nfev, njev, optimality, active_mask and the iterates (x, cost, nit, nfev after every
outer iteration, from the callback). Each case is solved twice: as shipped, and with the SVD of the trust-region
model taken on the reversed rows of J_aug (the same decomposition, rounded differently); where SciPy disagrees with
itself, the case's path is decided by rounding (tests/scipy.rs reports such cases separately). The residual functions are written again in Rust in tests/scipy.rs; the names
here and there must agree.
"""

import json
import math
import pathlib
import sys

import numpy as np
import scipy
from scipy.linalg import svd as scipy_svd
from scipy.optimize import least_squares
import scipy.optimize._lsq.trf as scipy_trf

OUT = pathlib.Path(__file__).resolve().parent.parent / "crates/pkt-trf/tests/fixtures/scipy_trf.json"


def lcg_noise(n, seed, amp):
    """Deterministic invented noise (a linear congruential generator), so the data need no RNG library."""
    s = seed
    out = []
    for _ in range(n):
        s = (6364136223846793005 * s + 1442695040888963407) % (1 << 64)
        out.append(amp * ((s >> 11) / float(1 << 53) - 0.5))
    return out


# ------------------------------------------------------------------ problems (keep in step with tests/scipy.rs)

def rosenbrock(x, data):
    f = np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])
    j = np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])
    return f, j


def exp_decay(x, data):
    t = np.asarray(data["t"])
    y = np.asarray(data["y"])
    e = np.exp(-x[1] * t)
    f = x[0] * e + x[2] - y
    j = np.empty((t.size, 3))
    j[:, 0] = e
    j[:, 1] = -x[0] * t * e
    j[:, 2] = 1.0
    return f, j


def rank_deficient(x, data):
    f = np.array([x[0] + x[1] - 1.0, 2.0 * (x[0] + x[1]) - 2.1, x[2] * x[2] - 2.0, x[2] - 1.5])
    j = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 0.0], [0.0, 0.0, 2.0 * x[2]], [0.0, 0.0, 1.0]])
    return f, j


def zero_column(x, data):
    # x[1] reaches no residual: an exact zero column (rank deficient, but every coordinate is determined by x0)
    f = np.array([x[0] - 1.0, x[0] + x[2] - 2.0, x[2] * x[2] - 1.2, 0.5 * x[0] * x[2] - 0.4])
    j = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 2.0 * x[2]], [0.5 * x[2], 0.0, 0.5 * x[0]]])
    return f, j


def powell(x, data):
    s5, s10 = math.sqrt(5.0), math.sqrt(10.0)
    f = np.array([
        x[0] + 10.0 * x[1],
        s5 * (x[2] - x[3]),
        (x[1] - 2.0 * x[2]) ** 2,
        s10 * (x[0] - x[3]) ** 2,
    ])
    a = x[1] - 2.0 * x[2]
    b = x[0] - x[3]
    j = np.array([
        [1.0, 10.0, 0.0, 0.0],
        [0.0, 0.0, s5, -s5],
        [0.0, 2.0 * a, -4.0 * a, 0.0],
        [2.0 * s10 * b, 0.0, 0.0, -2.0 * s10 * b],
    ])
    return f, j


def sinusoid(x, data):
    t = np.asarray(data["t"])
    y = np.asarray(data["y"])
    arg = x[1] * t + x[2]
    s = np.sin(arg)
    c = np.cos(arg)
    f = x[0] * s + x[3] - y
    j = np.empty((t.size, 4))
    j[:, 0] = s
    j[:, 1] = x[0] * t * c
    j[:, 2] = x[0] * c
    j[:, 3] = 1.0
    return f, j


def sqrt_nan(x, data):
    # NaN residuals for x0 < 0 (the Rust version reports a failed evaluation there)
    with np.errstate(invalid="ignore"):
        r0 = np.sqrt(x[0])
    f = np.array([r0 - 0.01, x[0] - x[1] + 0.3, x[1] * x[1] - 0.04])
    with np.errstate(divide="ignore", invalid="ignore"):
        j = np.array([[0.5 / r0, 0.0], [1.0, -1.0], [0.0, 2.0 * x[1]]])
    return f, j


def box_linear(x, data):
    a = np.asarray(data["a"])
    b = np.asarray(data["b"])
    return a @ x - b, a.copy()


def quad_lin(x, data):
    # a linear least-squares problem with a small quadratic term per row: r_i = (A x - b)_i + 0.05 x_{i mod n}^2
    a = np.asarray(data["a"])
    b = np.asarray(data["b"])
    n = a.shape[1]
    idx = np.arange(a.shape[0]) % n
    f = a @ x - b + 0.05 * x[idx] ** 2
    j = a.copy()
    j[np.arange(a.shape[0]), idx] += 0.1 * x[idx]
    return f, j


def underdetermined(x, data):
    f = np.array([x[0] + x[1] ** 2 - 1.0, x[1] + x[2] - 2.0])
    j = np.array([[1.0, 2.0 * x[1], 0.0], [0.0, 1.0, 1.0]])
    return f, j


PROBLEMS = {
    "rosenbrock": rosenbrock,
    "exp_decay": exp_decay,
    "rank_deficient": rank_deficient,
    "powell": powell,
    "zero_column": zero_column,
    "sinusoid": sinusoid,
    "sqrt_nan": sqrt_nan,
    "box_linear": box_linear,
    "underdetermined": underdetermined,
    "quad_lin": quad_lin,
}


def exp_data():
    t = [0.25 * i for i in range(24)]
    noise = lcg_noise(len(t), 7, 0.04)
    # true c = 0: the noise pulls the unbounded optimum below the bound c >= 0
    y = [2.5 * math.exp(-0.7 * ti) - 0.03 + ni for ti, ni in zip(t, noise)]
    return {"t": t, "y": y}


def sin_data():
    t = [0.05 * i for i in range(300)]
    noise = lcg_noise(len(t), 11, 0.2)
    y = [1.3 * math.sin(2.1 * ti + 0.4) + 0.5 + ni for ti, ni in zip(t, noise)]
    return {"t": t, "y": y}


def box_data():
    # a well-conditioned linear problem whose unconstrained minimum lies outside the box
    a = [[1.0, 0.3, -0.2], [0.2, 1.0, 0.4], [-0.1, 0.5, 1.0], [0.6, -0.4, 0.3], [0.3, 0.2, 0.9]]
    xs = [3.0, -2.5, 1.7]
    b = [sum(ai[k] * xs[k] for k in range(3)) for ai in a]
    return {"a": a, "b": b}


def quad_lin_data():
    m, n = 40, 30
    noise = lcg_noise(m * n, 23, 2.0)
    a = [[(1.0 if i == k else 0.0) + 0.3 * noise[i * n + k] for k in range(n)] for i in range(m)]
    xs = [0.5 + 0.1 * k for k in range(n)]
    b = [sum(a[i][k] * xs[k] for k in range(n)) + 0.05 * xs[i % n] ** 2 for i in range(m)]
    return {"a": a, "b": b}


INF = math.inf
CASES = [
    # name, problem, data, x0, lb, ub, options
    ("rosenbrock_bounded", "rosenbrock", {}, [2.0, 2.0], [-INF, 1.5], [INF, INF], {}),
    ("rosenbrock_unbounded", "rosenbrock", {}, [-1.2, 1.0], [-INF, -INF], [INF, INF], {}),
    ("exp_active_bound", "exp_decay", exp_data(), [1.0, 0.3, 0.5], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0], {}),
    ("exp_x0_on_bound", "exp_decay", exp_data(), [1.0, 0.3, 0.0], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0], {}),
    ("exp_tight", "exp_decay", exp_data(), [1.0, 0.3, 0.5], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0],
     {"ftol": 1e-14, "xtol": 1e-14, "gtol": 1e-14}),
    ("exp_loose", "exp_decay", exp_data(), [1.0, 0.3, 0.5], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0],
     {"ftol": 1e-3, "xtol": 1e-3, "gtol": 1e-3}),
    ("exp_x_scale", "exp_decay", exp_data(), [1.0, 0.3, 0.5], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0],
     {"x_scale": [1.0, 0.1, 2.0]}),
    ("rank_deficient", "rank_deficient", {}, [0.0, 0.0, 0.0], [-5.0, -5.0, -5.0], [5.0, 5.0, 5.0], {}),
    ("rank_deficient_unbounded", "rank_deficient", {}, [0.0, 0.0, 0.0], [-INF] * 3, [INF] * 3, {}),
    ("zero_column_bounded", "zero_column", {}, [0.3, 0.2, 0.3], [-2.0, -1.0, -2.0], [2.0, 1.0, 2.0], {}),
    ("zero_column_unbounded", "zero_column", {}, [0.3, 0.2, 0.3], [-INF] * 3, [INF] * 3, {}),
    ("powell_unbounded", "powell", {}, [3.0, -1.0, 0.0, 1.0], [-INF] * 4, [INF] * 4, {}),
    ("powell_bounded", "powell", {}, [3.0, -1.0, 0.0, 1.0], [-10.0] * 4, [10.0] * 4, {}),
    ("sinusoid_m300", "sinusoid", sin_data(), [1.0, 2.0, 0.0, 0.0], [0.0, 0.0, -math.pi, -5.0],
     [5.0, 5.0, math.pi, 5.0], {}),
    ("sqrt_nan_unbounded", "sqrt_nan", {}, [0.05, 0.9], [-INF, -INF], [INF, INF], {}),
    ("sqrt_nan_bounded", "sqrt_nan", {}, [0.05, 0.9], [-1.0, -1.0], [1.0, 1.0], {}),
    ("exp_xtol", "exp_decay", exp_data(), [1.0, 0.3, 0.5], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0],
     {"ftol": 1e-15, "xtol": 1e-4, "gtol": 1e-15}),
    ("exp_ftol_xtol", "exp_decay", exp_data(), [1.0, 0.3, 0.5], [0.0, 0.0, 0.0], [10.0, 5.0, 10.0],
     {"ftol": 1e-4, "xtol": 1e-5, "gtol": 1e-15}),
    ("box_linear_box", "box_linear", box_data(), [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], {}),
    ("box_linear_one_sided", "box_linear", box_data(), [0.5, 0.5, 0.5], [0.0, 0.0, 0.0], [INF, INF, INF], {}),
    ("rosenbrock_max_nfev", "rosenbrock", {}, [-1.9, 0.9], [-2.0, -INF], [2.0, 1.0], {"max_nfev": 8}),
    ("underdetermined", "underdetermined", {}, [2.0, 2.0, 2.0], [-INF] * 3, [INF] * 3, {}),
]

# the LSMR fixture's cases: the above and a larger one whose LSMR solves stop on their tolerances before n steps
LSMR_EXTRA = [
    ("quad_lin_unbounded", "quad_lin", quad_lin_data(), [0.0] * 30, [-INF] * 30, [INF] * 30, {}),
    ("quad_lin_bounded", "quad_lin", quad_lin_data(), [0.0] * 30, [-1.0] * 30, [1.2] * 30, {}),
]
OUT_LSMR = OUT.parent / "scipy_trf_lsmr.json"
OUT_LOSS = OUT.parent / "scipy_trf_loss.json"
LOSSES = ["soft_l1", "huber", "cauchy", "arctan"]
F_SCALES = [0.1, 1.5]


def loss_cases():
    return [(f"{name}/{loss}/{c}", prob, data, x0, lb, ub, {**opts, "loss": loss, "f_scale": c})
            for name, prob, data, x0, lb, ub, opts in CASES for loss in LOSSES for c in F_SCALES]


def with_gradient(case):
    """`run` and SciPy's gradient at the start and at the solution."""
    name, prob, data, x0, lb, ub, opts = case
    out = run(case)
    fn = PROBLEMS[prob]
    kw = {k: v for k, v in opts.items() if k != "x_scale"}
    kw["x_scale"] = opts.get("x_scale", 1.0)
    for key, extra in (("grad0", {"max_nfev": 1}), ("grad", {})):
        res = least_squares(lambda x: fn(x, data)[0], np.array(x0, dtype=float), jac=lambda x: fn(x, data)[1],
                            bounds=(lb, ub), method="trf", tr_solver="exact", **{**kw, **extra})
        out["scipy"][key] = [float(v) for v in res.grad]
        if key == "grad0":
            out["scipy"]["cost0"] = float(res.cost)
    return out


# Rows P with P x unique at the solution, for the problems whose Jacobian has collinear columns: x along the null
# direction is decided by rounding alone (SciPy's own iterates drift there), so the tests compare P x.
IDENTIFIABLE = {"rank_deficient": [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}


def svd_rows_reversed(a, full_matrices=True):
    """SciPy's SVD of `a` with its rows reversed, U's rows reversed back: the same decomposition in exact
    arithmetic, rounded differently."""
    u, s, vt = scipy_svd(a[::-1], full_matrices=full_matrices)
    return u[::-1], s, vt


def solve(case, perturbed, tr_solver="exact"):
    """SciPy's TRF on the case; `perturbed`: its trust-region model's SVD on the reversed rows ("exact"), or the
    residuals in reversed order ("lsmr": the same problem, its sums rounded differently)."""
    name, prob, data, x0, lb, ub, opts = case
    fn = PROBLEMS[prob]
    if perturbed and tr_solver == "lsmr":
        base = fn
        fn = lambda x, data: tuple(v[::-1] for v in base(x, data))
    iterates = []

    def cb(intermediate_result):
        iterates.append({
            "nit": int(intermediate_result.nit),
            "nfev": int(intermediate_result.nfev),
            "cost": float(intermediate_result.cost),
            "x": [float(v) for v in intermediate_result.x],
        })

    kw = dict(method="trf", tr_solver=tr_solver, loss="linear")
    kw.update({k: v for k, v in opts.items() if k != "x_scale"})
    kw["x_scale"] = opts.get("x_scale", 1.0)
    saved = scipy_trf.svd
    if perturbed and tr_solver == "exact":
        scipy_trf.svd = svd_rows_reversed
    try:
        res = least_squares(lambda x: fn(x, data)[0], np.array(x0, dtype=float), jac=lambda x: fn(x, data)[1],
                            bounds=(lb, ub), callback=cb, **kw)
    finally:
        scipy_trf.svd = saved
    return {
        "x": [float(v) for v in res.x],
        "cost": float(res.cost),
        "status": int(res.status),
        "nfev": int(res.nfev),
        "njev": int(res.njev),
        "optimality": float(res.optimality),
        "active_mask": [int(v) for v in res.active_mask],
        "iterates": iterates,
    }


def run(case, tr_solver="exact"):
    name, prob, data, x0, lb, ub, opts = case
    jsn = lambda v: v if math.isfinite(v) else ("inf" if v > 0 else "-inf")
    return {
        "name": name,
        "problem": prob,
        "data": data,
        "x0": x0,
        "lb": [jsn(v) for v in lb],
        "ub": [jsn(v) for v in ub],
        "options": opts,
        "identifiable": IDENTIFIABLE.get(prob),
        # SciPy as shipped, and with its SVD on the reversed rows: where the two disagree, rounding sets the path
        "scipy": solve(case, False, tr_solver),
        "scipy_reversed": solve(case, True, tr_solver),
        **({"tr_solver": tr_solver} if tr_solver != "exact" else {}),
    }


def main():
    lsmr = "--lsmr" in sys.argv[1:]
    loss = "--loss" in sys.argv[1:]
    out = {
        "generator": "tools/gen_trf_refs.py" + (" --lsmr" if lsmr else ""),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "cases": [run(c, "lsmr") for c in CASES + LSMR_EXTRA] if lsmr else
                 [with_gradient(c) for c in loss_cases()] if loss else [run(c) for c in CASES],
    }
    if loss:
        out["generator"] = "tools/gen_trf_refs.py --loss"
    dest = OUT_LSMR if lsmr else OUT_LOSS if loss else OUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    for c in out["cases"]:
        s, t = c["scipy"], c["scipy_reversed"]
        same = (s["status"], s["nfev"], s["njev"], len(s["iterates"])) == (t["status"], t["nfev"], t["njev"], len(t["iterates"]))
        dx = max(abs(a - b) / max(abs(a), abs(b)) if abs(a - b) > 1e-10 else 0.0 for a, b in zip(s["x"], t["x"]))
        print(f"{c['name']:28s} status {s['status']} nfev {s['nfev']:4d} njev {s['njev']:4d} "
              f"cost {s['cost']:.12e} iterations {len(s['iterates']):3d} | reversed rows: same counts {same}, x {dx:.2e}")


if __name__ == "__main__":
    main()
