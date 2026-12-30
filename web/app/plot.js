// A line chart as SVG: curves, bands, data points with error bars, linear or logarithmic y.
const NS = 'http://www.w3.org/2000/svg';
const [W, H, L, R, T, B] = [640, 340, 62, 12, 10, 42];

// Okabe-Ito and Tol's muted colours: 16 that stay apart
export const COLOURS = ['#0072b2', '#d55e00', '#009e73', '#cc79a7', '#e69f00', '#56b4e9', '#8c6d00', '#7f7f7f',
  '#332288', '#882255', '#117733', '#aa4499', '#44aa99', '#999933', '#661100', '#6699cc'];

export function svg(name, attrs = {}, ...kids) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  e.append(...kids);
  return e;
}

function ticks(lo, hi, n = 6) {
  const step0 = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = mag * [1, 2, 2.5, 5, 10].find((m) => m * mag >= step0);
  const out = [];
  for (let k = Math.ceil(lo / step); k * step <= hi + step * 1e-9; k++) out.push(k * step);
  return out;
}

const label = (v) => (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5) ? v.toExponential(1) : String(Number(v.toPrecision(6))));

/**
 * @param {object} o {x, series: [{values, colour, dash}], bands: [{lower, upper, colour}],
 *                    points: [{x, y, error, colour}], xLabel, yLabel, logY}
 * @returns {SVGElement}
 */
export function chart({ x, series, bands = [], points = [], xLabel = '', yLabel = '', logY = false }) {
  const usable = (v) => Number.isFinite(v) && (!logY || v > 0);
  const all = [...series.flatMap((s) => s.values), ...bands.flatMap((b) => [...b.lower, ...b.upper]),
    ...points.flatMap((p) => p.y.flatMap((y, i) => [y - (p.error?.[i] ?? 0), y, y + (p.error?.[i] ?? 0)]))]
    .filter(usable);
  const to = logY ? Math.log10 : (v) => v;
  let [lo, hi] = all.length ? all.reduce(([a, b], v) => [Math.min(a, to(v)), Math.max(b, to(v))], [Infinity, -Infinity]) : [0, 1];
  const pad = (hi - lo) * 0.05 || Math.abs(hi) * 0.05 || 1;
  [lo, hi] = [lo - pad, hi + pad];
  const xs = [x[0], x[x.length - 1], ...points.flatMap((p) => p.x.filter(Number.isFinite))];
  const [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  const px = (t) => L + ((t - x0) / (x1 - x0 || 1)) * (W - L - R);
  const py = (v) => H - B - ((to(v) - lo) / (hi - lo)) * (H - T - B);

  const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'pkt-chart', role: 'img', 'aria-label': `${yLabel} over ${xLabel}` });
  const axis = svg('g', { class: 'pkt-axis' });
  let yt = logY ? ticks(lo, hi).filter(Number.isInteger) : ticks(lo, hi);
  if (yt.length < 2) yt = ticks(lo, hi);
  for (const k of yt) {
    const v = logY ? 10 ** k : k;
    const y = H - B - ((k - lo) / (hi - lo)) * (H - T - B);
    axis.append(svg('line', { x1: L, x2: W - R, y1: y, y2: y, class: 'pkt-gridline' }),
      svg('text', { x: L - 6, y: y + 4, 'text-anchor': 'end' }, label(v)));
  }
  for (const t of ticks(x0, x1)) {
    axis.append(svg('line', { x1: px(t), x2: px(t), y1: H - B, y2: H - B + 4 }),
      svg('text', { x: px(t), y: H - B + 17, 'text-anchor': 'middle' }, label(t)));
  }
  axis.append(svg('line', { x1: L, x2: W - R, y1: H - B, y2: H - B }), svg('line', { x1: L, x2: L, y1: T, y2: H - B }),
    svg('text', { x: (L + W - R) / 2, y: H - 6, 'text-anchor': 'middle' }, xLabel),
    svg('text', { x: 14, y: (T + H - B) / 2, 'text-anchor': 'middle', transform: `rotate(-90 14 ${(T + H - B) / 2})` }, yLabel));
  root.append(axis);

  for (const b of bands) {
    const at = (values) => x.map((t, i) => (usable(values[i]) ? `${px(t)},${py(values[i])}` : null)).filter(Boolean);
    root.append(svg('polygon', { points: [...at(b.upper), ...at(b.lower).reverse()].join(' '), fill: b.colour, class: 'pkt-band' }));
  }
  for (const s of series) {
    // a line breaks where a value is missing
    let run = [];
    const flush = () => {
      if (run.length) {
        root.append(svg('polyline', { points: run.join(' '), stroke: s.colour, class: 'pkt-curve',
          ...(s.dash ? { 'stroke-dasharray': s.dash } : {}) }));
      }
      run = [];
    };
    x.forEach((t, i) => (usable(s.values[i]) ? run.push(`${px(t)},${py(s.values[i])}`) : flush()));
    flush();
  }
  for (const p of points) {
    p.x.forEach((t, i) => {
      const y = p.y[i];
      if (!Number.isFinite(t) || !usable(y)) return;
      const e = p.error?.[i];
      if (Number.isFinite(e)) {
        root.append(svg('line', { x1: px(t), x2: px(t), y1: py(usable(y - e) ? y - e : y), y2: py(y + e), stroke: p.colour }));
      }
      root.append(svg('circle', { cx: px(t), cy: py(y), r: 3.5, fill: p.colour, class: 'pkt-point' }));
    });
  }
  return root;
}
