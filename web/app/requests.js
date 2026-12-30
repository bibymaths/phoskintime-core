// From a panel's declaration and the knobs to the engine's requests (crates/pkt-wasm/src/engine.rs, scan.rs), and
// from its results to the drawn values. Pure functions: the same in the page and under Node.

/** The output times of a panel: `start + (end - start) * i / (points - 1)`, the last one `end`. */
export function times({ start = 0, end, points }) {
  return Array.from({ length: points }, (_, i) => (i === points - 1 ? end : start + ((end - start) * i) / (points - 1)));
}

export const convert = (curve, v) => (v === null ? null : v * (curve.factor ?? 1) + (curve.offset ?? 0));

const number = (v) => (v === 'INF' ? Infinity : v === '-INF' ? -Infinity : v);

/** Where a scenario or a parameter set writes the constant `name` in a model document. */
const own = (rename, name) => rename?.[name] ?? name;

/** The constants of one run: the scenario's, then the knobs'. */
function constants(scenario, rename, knobs) {
  const out = {};
  for (const [name, v] of Object.entries(scenario?.constants ?? {})) out[own(rename, name)] = v;
  return Object.assign(out, knobs);
}

/** One case per scan value (or one), for `model.simulate`. */
export function simulateRequest({ panel, solver, scenario, rename, knobs, scan }) {
  const t = times(panel.simulation);
  const sets = scan ? scan.values.map((v) => ({ ...knobs, [scan.knob]: v })) : [knobs];
  return {
    ...solver,
    cases: sets.map((set, i) => ({
      name: String(i),
      constants: constants(scenario, rename, set),
      changes: scenario?.changes ?? [],
      times: t,
      selections: panel.curves.map((c) => c.id),
    })),
  };
}

/** `results[case]` -> `[case]{curve id: values}`; a failed case throws. */
export function curveValues(panel, response) {
  const byName = new Map(response.results.map((r) => [r.name, r]));
  return Array.from({ length: byName.size }, (_, i) => {
    const r = byName.get(String(i));
    if (!r.ok) throw new Error(r.error);
    return Object.fromEntries(panel.curves.map((c, s) => [c.id, r.values.map((row) => convert(c, number(row[s])))]));
  });
}

/** The stored parameter sets a band uses: evenly spread, all of them when there are fewer. */
export function pickRows(rows, n) {
  if (rows.length <= n) return rows;
  return Array.from({ length: n }, (_, i) => rows[n === 1 ? 0 : Math.round((i * (rows.length - 1)) / (n - 1))]);
}

/** The request of `model.scan` for a panel's band, or null when knobs and scenario fix every drawn parameter. */
export function bandRequest({ panel, solver, scenario, rename, knobs, draws }) {
  const u = panel.simulation.uncertainty;
  if (!u || !draws) return null;
  const fixed = constants(scenario, rename, knobs);
  const columns = draws.names.map((n, i) => [own(rename, n), i]).filter(([n]) => !(n in fixed));
  if (!columns.length) return null;
  const rows = pickRows(draws.rows, u.max_draws);
  const low = (1 - u.level) / 2;
  return {
    ...solver,
    names: columns.map(([n]) => n),
    samples: Float64Array.from(rows.flatMap((row) => columns.map(([, i]) => row[i]))),
    constants: fixed,
    changes: scenario?.changes ?? [],
    times: times(panel.simulation),
    selections: panel.curves.map((c) => c.id),
    keep_trajectories: false,
    quantiles: [low, 1 - low],
  };
}

/** The scan's quantiles (`[q][time][curve]`, flat) -> `{curve id: {lower, upper}}`, converted. */
export function bands(panel, response) {
  const [nt, nc] = [response.times.length, panel.curves.length];
  const q = response.quantiles;
  return Object.fromEntries(panel.curves.map((c, s) => {
    const at = (k) => Array.from({ length: nt }, (_, t) => convert(c, q[(k * nt + t) * nc + s]));
    const [a, b] = [at(0), at(1)];
    const down = (c.factor ?? 1) < 0;
    return [c.id, { lower: down ? b : a, upper: down ? a : b }];
  }));
}

/** The points of a data series: `{x, y, error}` of the rows its `sel` selects. */
export function seriesPoints(series, dataset) {
  const col = (name) => dataset.columns.indexOf(name);
  const has = (cell, want) => (typeof cell === 'number' ? want.trim() !== '' && cell === Number(want) : cell === want);
  const rows = dataset.rows.filter((r) => Object.entries(series.sel ?? {}).every(([c, v]) => has(r[col(c)], v)));
  return {
    x: rows.map((r) => r[col(series.x)]),
    y: rows.map((r) => r[col(series.y)]),
    error: series.error ? rows.map((r) => r[col(series.error)]) : null,
  };
}
