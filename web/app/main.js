// The page: open a bundle, choose page, variant and scenario, mount the panels. URL: ?bundle=<folder>/ (default: the
// folder of the page), #page=..&variant=..&scenario=..
import { createRuntime } from '../host/runtime.js';
import { fromFiles, fromUrl } from './bundle.js';
import { el } from './dom.js';
import { figureElement } from './figure.js';
import './panel.js';

const $ = (s) => document.querySelector(s);
const root = new URL('./', location.href);
let runtime = null;
let open = null; // {bundle, app, models: Map(key -> Promise), values: Map(panel -> {knob: value}), state, scanOn: Set}

const state = () => Object.fromEntries(new URLSearchParams(location.hash.slice(1)));

function model(key) {
  let p = open.models.get(key);
  if (!p) {
    p = open.bundle.document(key).then((json) => runtime.instantiate(json));
    open.models.set(key, p);
  }
  return p;
}

const chosen = (list, id) => list.find((x) => x.id === id) ?? list[0];

function select(name, list, current) {
  const node = el('select', { id: `pkt-${name}`, onchange: () => go({ [name]: list[node.selectedIndex].id }) },
    list.map((x) => el('option', { selected: x.id === current?.id }, x.label ?? x.title)));
  return el('label', {}, `${name} `, node);
}

function go(change) {
  open.state = { ...open.state, ...change };
  history.replaceState(null, '', `#${new URLSearchParams(open.state)}`);
  render();
}

function render() {
  const { app } = open;
  const page = chosen(app.pages, open.state.page);
  const variant = chosen(app.variants, open.state.variant);
  const scenarios = [{ id: '', label: '(none)' }, ...(app.scenarios ?? [])];
  const scenario = chosen(scenarios, open.state.scenario);
  const grid = el('div', { class: 'pkt-grid' });
  const panels = new Map(app.panels.map((p) => [p.id, p]));

  const mount = (ids) => grid.replaceChildren(...ids.map((id) => {
    const panel = panels.get(id);
    // knob values are a reader's, kept per panel; a scenario moves the knobs it names
    const keep = `${scenario.id}\n${id}`;
    if (!open.values.has(keep)) {
      const values = {};
      for (const k of panel.knobs ?? []) {
        const v = scenario.constants?.[k.id];
        if (v !== undefined) values[k.id] = v;
      }
      open.values.set(keep, values);
    }
    return document.createElement('pkt-panel').setup({
      panel, app, scenario: scenario.id ? scenario : null, values: open.values.get(keep),
      scan: page.scan && open.scanOn.has(page.id) ? page.scan : null,
      async run() {
        const key = open.bundle.manifest.runs[id][variant.id];
        return { model: await model(key), rename: open.bundle.manifest.models[key].rename };
      },
    });
  }));

  const scan = page.scan && el('input', {
    type: 'checkbox', id: 'pkt-scan', checked: open.scanOn.has(page.id),
    onchange: (ev) => {
      if (ev.target.checked) open.scanOn.add(page.id);
      else open.scanOn.delete(page.id);
      render();
    },
  });
  $('#title').textContent = app.title;
  $('#subtitle').textContent = app.subtitle ?? '';
  document.title = app.title;
  $('#controls').replaceChildren(...[
    select('page', app.pages, page),
    app.variants.length > 1 ? select('variant', app.variants, variant) : null,
    app.scenarios?.length ? select('scenario', scenarios, scenario) : null,
    scan ? el('label', {}, scan, ` scan ${page.scan.knob}`) : null,
    page.figure ? el('button', { type: 'button', onclick: () => render() }, 'All panels of the page') : null,
  ].filter(Boolean));
  $('#figure').replaceChildren(...(page.figure && app.figure ? [figureElement(app.figure, mount)] : []));
  $('#app').replaceChildren(grid);
  mount(page.panels);
}

async function show(load) {
  const message = $('#message');
  message.textContent = 'opening';
  try {
    const bundle = await load();
    const { app } = bundle.manifest;
    runtime?.cancel();
    runtime ??= await createRuntime({ base: root });
    open = { bundle, app, models: new Map(), values: new Map(), state: state(),
      scanOn: new Set(app.pages.filter((p) => p.scan?.on).map((p) => p.id)) };
    render();
    message.textContent = runtime.capabilities.limited
      ? 'Limited mode: this page is not cross-origin isolated or has no private storage, so it simulates in one thread. Serve it with serve.mjs.'
      : '';
    $('#engine').textContent = `${bundle.manifest.generator} | ${runtime.build}, ${runtime.pool.size} workers | nothing leaves this page`;
  } catch (e) {
    message.textContent = `the bundle could not be opened: ${e.message}`;
  }
}

$('#folder').addEventListener('change', (ev) => {
  const files = Array.from(ev.target.files);
  history.replaceState(null, '', location.pathname + location.search);
  show(() => fromFiles(files));
});
const named = new URLSearchParams(location.search).get('bundle');
// only this origin: the page sends nothing anywhere
const from = new URL(named ? `${named.replace(/\/?$/, '/')}` : './', root);
if (from.origin === location.origin) show(() => fromUrl(from));
else $('#message').textContent = 'a bundle is opened from this server or from a folder';
