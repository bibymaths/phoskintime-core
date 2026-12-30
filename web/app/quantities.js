// What a drawn curve does, in one pass over it (no fit, no further simulation).
export function quantities(t, y) {
  const p = [];
  for (let i = 0; i < y.length; i++) if (Number.isFinite(t[i]) && Number.isFinite(y[i])) p.push([t[i], y[i]]);
  if (p.length < 2) return null;
  const start = p[0][1];
  const end = p[p.length - 1][1];
  // a response may be a fall as well as a rise: the value furthest from the start
  let far = p[0];
  for (const q of p) if (Math.abs(q[1] - start) > Math.abs(far[1] - start)) far = q;
  let area = 0;
  for (let i = 1; i < p.length; i++) area += ((p[i][0] - p[i - 1][0]) * (p[i - 1][1] + p[i][1] - 2 * start)) / 2;
  const half = start + (far[1] - start) / 2;
  let tHalf = null;
  for (let i = 1; i < p.length && p[i][0] <= far[0]; i++) {
    const [t0, v0] = p[i - 1];
    const [t1, v1] = p[i];
    if (far[1] !== start && (v0 - half) * (v1 - half) <= 0 && v0 !== v1) {
      tHalf = t0 + ((half - v0) * (t1 - t0)) / (v1 - v0);
      break;
    }
  }
  // settled: from when the curve stays within 5 % of the distance from its extreme to its end
  const room = Math.abs(far[1] - end) * 0.05;
  let tSettle = null;
  for (let i = p.length - 1; room > 0 && i >= 0 && p[i][0] >= far[0] && Math.abs(p[i][1] - end) <= room; i--) tSettle = p[i][0];
  return { start, extreme: far[1], tExtreme: far[0], tHalf, area, end, tSettle };
}

export const COLUMNS = [
  ['start', 'start'], ['extreme', 'extreme'], ['tExtreme', 'time of extreme'], ['tHalf', 'time to half'],
  ['area', 'response area'], ['end', 'end'], ['tSettle', 'settling time'],
];
