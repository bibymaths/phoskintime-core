"""A stand-in for GNU ``/usr/bin/time -f "%e %M" -o FILE``: runs a command, then writes its wall time in seconds
and its peak resident set size in KiB (the kernel's ``ru_maxrss`` of the child, from ``wait4``, which is what GNU
time's ``%M`` reports) to FILE, as one line ``<seconds> <KiB>``. Exits with the command's exit code.

    python3 gates/rtime.py -o FILE -- command [args...]
"""
from __future__ import annotations

import os
import sys
import time


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[0] != "-o" or argv[2] != "--":
        print(__doc__, file=sys.stderr)
        return 2
    out, cmd = argv[1], argv[3:]
    t = time.perf_counter()
    pid = os.fork()
    if pid == 0:
        try:
            os.execvp(cmd[0], cmd)
        finally:
            os._exit(127)
    _, status, ru = os.wait4(pid, 0)
    wall = time.perf_counter() - t
    with open(out, "w", encoding="utf-8") as f:
        f.write(f"{wall:.2f} {ru.ru_maxrss}\n")
    return os.waitstatus_to_exitcode(status)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
