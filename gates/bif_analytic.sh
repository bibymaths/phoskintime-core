#!/bin/bash
# Bifurcation gate, analytic suite (ACCEPTANCE.md bifurcation bullets of 2026-12-28; design section 7.2):
#
#   gates/bif_analytic.sh
#
# Runs crates/pkt-bif/tests/analytic (closed forms, each check with a deliberately broken control that must fail)
# and writes gates/results/bif_analytic.json (per check: value, exact, tolerance, fraction = error / tolerance, the
# control's fraction; the checks that cannot run are listed as not run). The verdict is the test's.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
OUT=$ROOT/gates/results/bif_analytic.json
BIF_GATE_OUT=$OUT cargo test --release -p pkt-bif --test analytic -- --nocapture
status=$?
python3 - "$OUT" "$(git rev-parse --short HEAD)" "$(git diff --quiet HEAD && echo clean || echo dirty)" <<'PY'
import json, sys
p, rev, tree = sys.argv[1:4]
d = json.load(open(p))
d["commit"] = rev; d["tree"] = tree
json.dump(d, open(p, "w"), indent=2, ensure_ascii=False); open(p, "a").write("\n")
PY
exit $status
