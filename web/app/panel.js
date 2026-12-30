// <pkt-panel>: one panel with its knobs. It runs the engine when its knobs, scenario or scan change (the latest
// state wins), draws the curves, then the band. `drawn()` gives what is on the screen.
import { el } from './dom.js';
import { chart, COLOURS } from './plot.js';
import { COLUMNS, quantities } from './quantities.js';
import { bandRequest, bands, curveValues, seriesPoints, simulateRequest, times } from './requests.js';

const show = (v) => (v === null || v === undefined || !Number.isFinite(v) ? '-' : String(Number(v.toPrecision(4))));

export class PktPanel extends HTMLElement {
  /**
   * @param {object} o {panel, app, run: () => Promise<{model, rename}>, scenario, scan: {knob, values}|null,
   *                    values: {knob: value} (kept by the caller between pages)}
   */
  setup(o) {
    Object.assign(this, { o, result: null, running: false, again: false, sequence: 0 });
    return this;
  }

  connectedCallback() {
    const { panel } = this.o;
    this.setAttribute('data-panel', panel.id);
    const logY = el('input', { type: 'checkbox', class: 'pkt-log', onchange: () => this.draw() });
    const band = panel.simulation.uncertainty && el('input', { type: 'checkbox', class: 'pkt-bandon', checked: true, onchange: () => this.update() });
    this.logY = logY;
    this.bandOn = band;
    this.status = el('p', { class: 'pkt-status', role: 'status' });
    this.figure = el('div', { class: 'pkt-plot' });
    this.legend = el('ul', { class: 'pkt-legend' });
    this.table = el('div', { class: 'pkt-table' });
    this.replaceChildren(...[
      el('h2', {}, panel.title),
      panel.subtitle ? el('p', { class: 'pkt-sub' }, panel.subtitle) : null,
      el('div', { class: 'pkt-knobs' }, (panel.knobs ?? []).map((k) => this.control(k))),
      el('div', { class: 'pkt-tools' },
        el('label', {}, logY, ' log y'),
        band ? el('label', {}, band, ` ${Math.round(panel.simulation.uncertainty.level * 100)} % band`) : null,
        panel.knobs?.length ? el('button', { type: 'button', class: 'pkt-reset', onclick: () => this.reset() }, 'Reset') : null,
        el('button', { type: 'button', class: 'pkt-csv', onclick: () => this.download() }, 'CSV')),
      this.status, this.figure, this.legend, this.table].filter(Boolean));
    // runs when it comes into view, so a page of many panels does not queue them all at once
    this.observer = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) {
        this.observer.disconnect();
        this.update();
      }
    }, { rootMargin: '300px' });
    this.observer.observe(this);
  }

  disconnectedCallback() {
    this.observer?.disconnect();
    this.sequence++;
  }

  control(k) {
    const value = this.o.values[k.id] ?? k.default;
    this.o.values[k.id] = value;
    const name = k.unit ? `${k.label} (${k.unit})` : k.label;
    const set = (v) => {
      this.o.values[k.id] = v;
      this.update();
    };
    if (k.kind === 'choice') {
      const select = el('select', { 'data-knob': k.id, onchange: () => set(k.choices[select.selectedIndex].value) },
        k.choices.map((c) => el('option', { selected: c.value === value }, c.label)));
      return el('label', { class: 'pkt-knob' }, name, select);
    }
    const toSlider = (v) => (k.log ? Math.log10(v) : v);
    const [lo, hi] = [toSlider(k.min), toSlider(k.max)];
    const step = k.steps ? (hi - lo) / (k.steps - 1) : 'any';
    const slider = el('input', { type: 'range', min: lo, max: hi, step, value: toSlider(value), 'data-knob': k.id, 'aria-label': name });
    const box = el('input', { type: 'number', min: k.min, max: k.max, step: 'any', value, 'data-knob-value': k.id, 'aria-label': `${name}, value` });
    slider.addEventListener('input', () => {
      // a log slider's ends give the bounds exactly, not 10 ** log10(bound)
      const s = Number(slider.value);
      const v = !k.log ? s : s <= lo ? k.min : s >= hi ? k.max : 10 ** s;
      box.value = v;
      set(v);
    });
    box.addEventListener('change', () => {
      const v = Math.min(k.max, Math.max(k.min, Number(box.value)));
      box.value = v;
      slider.value = toSlider(v);
      set(v);
    });
    return el('label', { class: 'pkt-knob' }, name, slider, box);
  }

  reset() {
    for (const k of this.o.panel.knobs ?? []) delete this.o.values[k.id];
    this.observer?.disconnect();
    this.connectedCallback();
  }

  /** Simulate the current state; a state set while a run is on starts after it. */
  async update() {
    this.sequence++;
    if (this.running) {
      this.again = true;
      return;
    }
    this.running = true;
    do {
      this.again = false;
      await this.once(this.sequence);
    } while (this.again);
    this.running = false;
  }

  async once(sequence) {
    const { panel, app, scenario, scan } = this.o;
    const stale = () => sequence !== this.sequence;
    const knobs = { ...this.o.values };
    this.status.textContent = 'running';
    try {
      const { model, rename } = await this.o.run();
      const args = { panel, solver: app.solver ?? {}, scenario, rename, knobs, scan };
      const values = curveValues(panel, await model.simulate(simulateRequest(args)));
      if (stale()) return;
      this.result = { knobs, scan, x: times(panel.simulation), values, bands: null };
      this.draw();
      const request = !scan && this.bandOn?.checked && bandRequest({ ...args, draws: app.draws });
      if (request) {
        const response = await model.scan(request);
        if (stale()) return;
        const failed = response.failed.filter((f) => f !== null).length;
        this.result = { ...this.result, bands: bands(panel, response), failed };
        this.draw();
      }
      this.status.textContent = this.result.failed ? `${this.result.failed} of the parameter sets failed and are left out of the band` : '';
      this.dispatchEvent(new CustomEvent('pkt-shown', { bubbles: true }));
    } catch (e) {
      // another panel's failure reset the worker pool under this run: once more
      if (e.name === 'AbortError' && this.isConnected) this.again = true;
      else if (!stale()) {
        this.result = null;
        this.figure.replaceChildren();
        this.legend.replaceChildren();
        this.table.replaceChildren();
        this.status.textContent = `not drawn: ${e.message}`;
      }
    }
  }

  /** The curves as they are drawn: `{id, label, colour, values}`, one per curve and scan value. */
  series() {
    const { panel } = this.o;
    const { scan, values } = this.result;
    return values.flatMap((set, j) => panel.curves.map((c, i) => ({
      id: scan ? `${c.id}@${scan.values[j]}` : c.id,
      label: scan ? `${c.label}, ${scan.knob} = ${scan.values[j]}` : c.label,
      colour: COLOURS[(scan && panel.curves.length === 1 ? j : i) % COLOURS.length],
      dash: scan && panel.curves.length > 1 && j ? `${2 + (j % 4) * 2} ${1 + Math.floor(j / 4) * 2}` : null,
      values: set[c.id],
    })));
  }

  points() {
    const { panel, app } = this.o;
    return (panel.data ?? []).map((d) => ({
      label: d.label,
      colour: COLOURS[panel.curves.findIndex((c) => c.id === d.curve) % COLOURS.length],
      ...seriesPoints(d, app.datasets[d.dataset]),
    }));
  }

  draw() {
    if (!this.result) return;
    const { panel } = this.o;
    const series = this.series();
    const points = this.points();
    const band = this.result.bands
      ? panel.curves.map((c, i) => ({ ...this.result.bands[c.id], colour: COLOURS[i % COLOURS.length] }))
      : [];
    this.figure.replaceChildren(chart({
      x: this.result.x, series, bands: band, points, logY: this.logY.checked,
      xLabel: panel.x_label ?? 'time', yLabel: panel.y_label ?? '',
    }));
    const key = (colour, text, mark) => {
      const swatch = el('span', { class: `pkt-swatch ${mark}` });
      swatch.style.background = colour;
      return el('li', {}, swatch, text);
    };
    this.legend.replaceChildren(...series.map((s) => key(s.colour, s.label, 'line')), ...points.map((p) => key(p.colour, p.label, 'dot')));
    const rows = series.map((s) => [s.label, quantities(this.result.x, s.values)]).filter(([, q]) => q);
    this.table.replaceChildren(el('table', {},
      el('thead', {}, el('tr', {}, el('th', {}, 'curve'), COLUMNS.map(([, h]) => el('th', {}, h)))),
      el('tbody', {}, rows.map(([name, q]) => el('tr', {}, el('th', {}, name), COLUMNS.map(([k]) => el('td', {}, show(q[k]))))))));
  }

  /** What is on the screen: `{pending, knobs, x, curves: {id: values}, bands: {id: {lower, upper}} | null}`. */
  drawn() {
    if (!this.result) return { pending: true };
    return {
      pending: this.running,
      knobs: this.result.knobs,
      x: this.result.x,
      curves: Object.fromEntries(this.series().map((s) => [s.id, s.values])),
      bands: this.result.bands,
    };
  }

  download() {
    if (!this.result) return;
    const series = this.series();
    const bandOf = this.result.bands ? Object.entries(this.result.bands) : [];
    const head = ['time', ...series.map((s) => s.id), ...bandOf.flatMap(([id]) => [`${id} lower`, `${id} upper`])];
    const quote = (v) => `"${String(v).replaceAll('"', '""')}"`;
    const rows = this.result.x.map((t, i) => [t, ...series.map((s) => s.values[i]), ...bandOf.flatMap(([, b]) => [b.lower[i], b.upper[i]])]);
    const text = [head.map(quote).join(','), ...rows.map((r) => r.join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([`${text}\n`], { type: 'text/csv' }));
    el('a', { href: url, download: `${this.o.panel.id}.csv` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

customElements.define('pkt-panel', PktPanel);
