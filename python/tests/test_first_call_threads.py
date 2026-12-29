"""The first array call of a process made by many threads at once. The binding looks numpy's objects up on first use,
and that lookup can release the GIL (``numpy.ma`` is imported lazily): a lock held across it deadlocks."""
import json
import subprocess
import sys

from conftest import decay_document

SCRIPT = """
import sys, threading
from concurrent.futures import ThreadPoolExecutor
import phoskintime_core

model = phoskintime_core._core.Model.from_json(sys.stdin.read())
sys.setswitchinterval(1e-6)
start = threading.Barrier(16)

def first(_):
    start.wait()
    return float(model.simulate([1.0])[0, 0])

with ThreadPoolExecutor(16) as pool:
    values = list(pool.map(first, range(16)))
assert len(set(values)) == 1
"""


def test_first_array_call_from_many_threads():
    import phoskintime_core

    where = str(__import__("pathlib").Path(phoskintime_core.__file__).parents[1])
    doc = json.dumps(decay_document()["model"])
    code = f"import sys; sys.path.insert(0, {where!r})\n" + SCRIPT
    for _ in range(3):
        subprocess.run([sys.executable, "-c", code], input=doc, text=True, check=True, timeout=120)
