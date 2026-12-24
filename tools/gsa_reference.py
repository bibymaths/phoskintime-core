"""Write crates/pkt-fit/tests/fixtures/gsa_reference.json: sbmlsim-core's Sobol' sequence, Saltelli design,
Sobol indices and Morris effects on invented inputs (an analytic test function, fixed resamples), the reference of
crates/pkt-fit/tests/gsa.rs.

Run with the reference environment: `.ref-env/bin/python -I tools/gsa_reference.py`.
"""
import json
from pathlib import Path

import numpy as np
from sbmlsim.engine import core_module

s = core_module("sensitivity")
rng = np.random.default_rng(20261224)
out = {}
out["sequence"] = {"d": 7, "n": 40, "skip": 3, "points": s.sobol_sequence(7, 40, seed=None, skip=3).tolist()}
out["saltelli"] = [
    {"d": 3, "n": 8, "second_order": so, "points": s.saltelli(3, 8, seed=None, second_order=so).tolist()}
    for so in (False, True)
]


def ishigami(x):  # on [0, 1]^3 mapped to [-pi, pi]^3, two outputs (the function and a product)
    t = (2.0 * x - 1.0) * np.pi
    f = np.sin(t[:, 0]) + 7.0 * np.sin(t[:, 1]) ** 2 + 0.1 * t[:, 2] ** 4 * np.sin(t[:, 0])
    g = x[:, 0] * x[:, 1] + 0.3 * x[:, 2]
    return np.stack([f, g, np.full_like(f, 2.5)], axis=1)  # the third has no spread


for so in (False, True):
    x = s.saltelli(3, 64, seed=7, second_order=so)
    y = ishigami(x)
    res = rng.integers(0, 64, size=(20, 64))
    idx = s.sobol_indices(y, 3, second_order=so, conf_level=0.95, resamples=res)
    out[f"sobol_{int(so)}"] = {
        "d": 3, "second_order": so, "y": y.tolist(), "resamples": res.tolist(),
        **{k: np.asarray(v).tolist() for k, v in idx.items()},
    }
cube = s.morris_sample(4, 10, levels=4, seed=3)
t = cube * 2.0 - 1.0
y = np.stack([t[:, 0] + 2.0 * t[:, 1] ** 2 + t[:, 2] * t[:, 3], np.exp(t[:, 0])], axis=1)
res = rng.integers(0, 10, size=(4, 15, 10))
eff = s.morris_effects(cube, y, levels=4, conf_level=0.9, resamples=res)
out["morris"] = {"d": 4, "levels": 4, "cube": cube.tolist(), "y": y.tolist(), "resamples": res.tolist(),
                 **{k: np.asarray(v).tolist() for k, v in eff.items()}}
# the sequence at its widest and near its end; a design with a skip
out["sequence_wide"] = {"d": 2048, "n": 1, "skip": 5, "points": s.sobol_sequence(2048, 1, seed=None, skip=5).tolist()}
out["sequence_end"] = {"d": 3, "n": 4, "skip": 2**30 - 4, "points": s.sobol_sequence(3, 4, seed=None, skip=2**30 - 4).tolist()}
out["saltelli_skip"] = {"d": 2, "n": 4, "skip": 8, "second_order": True,
                        "points": s.saltelli(2, 4, seed=None, second_order=True, skip=8).tolist()}
# degenerate values (d = 2, n = 16, first order): A and B constant with AB varying; A and B nearly constant;
# A and B constant but for base point 0, with resamples that miss it
d, n, step = 2, 16, 4
rows = n * step
deg = np.zeros((rows, 3))
for i in range(n):
    for r in range(step):
        ab = r in (1, 2)
        deg[i * step + r, 0] = 2.5 + (0.3 * i if ab else 0.0)
        deg[i * step + r, 1] = 1.0 + (1e-9 * (i % 3) if not ab else 0.5 * r)
        deg[i * step + r, 2] = (2.0 if (i == 0 and not ab) else 1.0) + (0.1 * i * r if ab else 0.0)
res = rng.integers(1, n, size=(12, n))
res[:4, 0] = 0  # four resamples contain point 0
idx = s.sobol_indices(deg, d, second_order=False, conf_level=0.95, resamples=res)
out["sobol_degenerate"] = {"d": d, "y": deg.tolist(), "resamples": res.tolist(),
                           **{k: np.asarray(v).tolist() for k, v in idx.items()}}
# Morris on sbmlsim's centred grid ((k + 0.5) / levels), with a constant element
cube = s.morris_sample(3, 6, levels=6, seed=4)
centred = (np.round(cube * 5) + 0.5) / 6
y = np.stack([centred[:, 0] ** 2 - centred[:, 1] * centred[:, 2], np.full(len(centred), 3.0)], axis=1)
res = rng.integers(0, 6, size=(3, 9, 6))
eff = s.morris_effects(centred, y, levels=6, conf_level=0.95, resamples=res)
out["morris_centred"] = {"d": 3, "levels": 6, "cube": centred.tolist(), "y": y.tolist(), "resamples": res.tolist(),
                         **{k: np.asarray(v).tolist() for k, v in eff.items()}}
path = Path(__file__).resolve().parent.parent / "crates/pkt-fit/tests/fixtures/gsa_reference.json"
path.write_text(json.dumps(out).replace("NaN", "null"))
print(path, path.stat().st_size)
