"""Write crates/pkt-fit/src/sobol_directions.bin: the Sobol' direction numbers SciPy ships
(scipy/stats/_sobol_direction_numbers.npz, BSD-style licence, see docs/LICENCES.md) for the first 2048
dimensions, little-endian u32: per dimension its primitive polynomial, then the 18 initial direction numbers.

Run with an interpreter that has SciPy: `.ref-env/bin/python -I tools/sobol_directions.py`.
"""
import os
import sys
from pathlib import Path

import numpy as np
import scipy.stats._sobol as s

DIMS = 2048
d = np.load(os.path.join(os.path.dirname(s.__file__), "_sobol_direction_numbers.npz"))
poly, vinit = d["poly"][:DIMS], d["vinit"][:DIMS]
assert poly.max() < 2**32 and vinit.max() < 2**32 and vinit.shape[1] == 18
out = np.concatenate([poly[:, None], vinit], axis=1).astype("<u4")
path = Path(__file__).resolve().parent.parent / "crates/pkt-fit/src/sobol_directions.bin"
path.write_bytes(out.tobytes())
print(path, out.nbytes, "bytes", file=sys.stderr)
