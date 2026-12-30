# App bundles and the web front end

`pkt-app` (`crates/pkt-app`), `web/` and `phoskintime_core.app`: a model's panels, data and documents as a folder
that a browser opens and simulates on the engine of `pkt-wasm`. Nothing in them knows about PhosKinTime. They
replace what PhosKinTime used of sbmlsim-web's run app (`sim/panels_bundle.py`, `app/static/webapp*.js`).

## Make and open one

```python
from phoskintime_core import app
app.export_app("site", declaration, {"model": model}, pkg_dir="target/pkt-wasm")  # crates/pkt-wasm/build.sh
```

```
node site/serve.mjs site          # or any static host: coi-serviceworker.js supplies COOP/COEP
```

`app.write_bundle` writes the bundle alone, `app.read_bundle` checks one. The page opens the folder it is served
from, `?bundle=<folder>/` on the same origin, or a folder picked in the page. `web/test/example/` is a complete,
invented declaration with its models.

## `pktbundle/1`

`bundle.json` (`schema/pktbundle-1.schema.json`) and `models/<key>.json` (`phoskintime-core-model/1`).

| key | content |
|---|---|
| `models` | `{key: {file, rename}}` |
| `runs` | `{panel: {variant: key}}` |
| `app` | the declaration: `title`, `subtitle`, `variants`, `scenarios`, `draws`, `datasets`, `pages`, `panels`, `figure`, `solver` |

- **Panel:** `curves` (a selection of the model, delivered as `factor * value + offset`), `simulation` (`start >= 0`,
  `end`, `points`, `uncertainty {max_draws, level}`, `derived`), `data` (rows of a dataset selected by `sel`),
  `knobs` (range with optional `steps` and `log`, or choice).
- **Times:** `start + (end - start) * i / (points - 1)`, the last one `end`; the integration starts at 0.
- **Derived targets:** `derived: {constant: formula}` in the model format's expression trees. The writer copies the
  model: the constant becomes an assignment and its own value moves to `<constant>__base` (`rename`), which the
  formula's mention of the constant, scenarios and parameter sets then use. The engine computes the value; the page
  computes nothing.
- **Bands:** the `(1 - level) / 2` and `1 - (1 - level) / 2` quantiles of the stored joint parameter sets
  (`draws`), simulated in the page on the worker pool at the current knobs. A parameter that a knob or the scenario
  sets is taken from it, not from the sets.
- **Scans:** a page's `scan {knob, values, on}` draws one curve per value.
- **Figure:** an SVG whose `data-k` parts select panels. The page rebuilds it from plain shapes and text, so that a
  bundle cannot run code.
- **Limits** (`pkt_app::limits`): shared with sbmlsim-web: 16 curves, 16 knobs, 64 choices, 2000 points, end 1e6,
  256 draws, 16 scan values, 1000 changes, figure 512 KiB.

The writer compiles every document and refuses a curve, knob, derived target, scenario constant or drawn parameter
that names nothing in it, and a data series that selects no row.

## Numbers

The page's requests run with the engine's defaults unless `solver` says otherwise. Shared step control: the cases
of one request (the values of a scan, the parameter sets of a band) are part of each other's result within the
tolerances; a scan curve is not bit for bit the curve of the knob set alone.
`web/test/app.mjs` compares the drawn values with `pktcore run` on the same requests (1e-12, invented model).

## Left out

Compared with sbmlsim-web's run app and `panelbundle/8`; none of these is read or written:

- `panelbundle/8` itself, and a converter from it. PhosKinTime has to build a `pktbundle/1` declaration from its runs
  (`app/panels.py`, `app/figure.py` stay there as content).
- Map panels, live figures, population panels, readouts, scalar bands, histograms and box plots; the spread of the
  quantities over the parameter sets; optional knobs and knob icons; dosing protocols; a steady-state start as a
  panel setting (a model document's own `steady_state` applies); units conversion by expression (`factor`/`offset`
  only); a `log` default scale per curve.
- The reader of the `<study>/.<dataset>.tsv` data layout: datasets are columns and rows in the declaration.
- Distributions in SBML (`distrib`) as the source of draws: the parameter sets are given to the writer.
- A bundle manifest of file hashes (`lineage.json`, `verify`), a zip export from the page, a recipe fingerprint.
- Fitting in the page (`runtime.instantiateProblem` of `web/host` does it; the page has no control for it).
- Themes beyond the light and dark of the system; `<sbmlsim-panel>` compatibility (`pkt-panel` has `drawn()`).
- Partial results: a band appears when all its sets are done; no progress bar and no cancel button.

The page does not use the OPFS store of `web/host`: what it keeps of a run fits in memory (`store.js` remains for
large scans from scripts).

## Tests

```
cargo test -p pkt-app
python -m pytest python/tests/test_app.py
crates/pkt-wasm/build.sh <pkg>; cargo build -p pkt-cli; cargo build -p pkt-app --example write_bundle
(cd web/test && npm ci) && node web/test/app.mjs <pkg> <write_bundle> <pktcore>
```
