// Playwright smoke test of the front end (not a gate): an invented bundle in a headless browser, the drawn values
// against the native core (`pktcore run`), with and without the server's isolation headers.
//   node web/test/app.mjs <pkt-wasm-build-dir> <write_bundle example binary> <pktcore binary>
// (cargo build -p pkt-app --example write_bundle -p pkt-cli; crates/pkt-wasm/build.sh)
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { cpSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { serve } from '../serve.mjs';

const [pkg, writer, pktcore] = process.argv.slice(2).map((p) => resolve(p));
const web = fileURLToPath(new URL('..', import.meta.url));
const example = join(web, 'test', 'example');
const tmp = mkdtempSync(join(tmpdir(), 'pkt-app-'));
const site = join(tmp, 'site');

execFileSync(writer, [join(example, 'app.json'), site, `full=${join(example, 'full.json')}`, `no_phos=${join(example, 'no_phos.json')}`]);
for (const f of ['index.html', 'app', 'host', 'coi-serviceworker.js', 'serve.mjs', 'package.json']) cpSync(join(web, f), join(site, f), { recursive: true });
for (const f of ['pkg-simd128', 'pkg-scalar']) cpSync(join(pkg, f), join(site, f), { recursive: true });

const manifest = JSON.parse(readFileSync(join(site, 'bundle.json')));
const app = manifest.app;
const panelOf = (id) => app.panels.find((p) => p.id === id);
let largest = 0;

// ---- the native core's answer to the state of a panel, built here from the bundle alone ----
function native(id, knobs, { variant = 'full', scenario = '', scan = null } = {}) {
  const panel = panelOf(id);
  const file = manifest.models[manifest.runs[id][variant]];
  const { start = 0, end, points } = panel.simulation;
  const times = Array.from({ length: points }, (_, i) => (i === points - 1 ? end : start + ((end - start) * i) / (points - 1)));
  const sc = app.scenarios.find((s) => s.id === scenario);
  const own = (n) => file.rename?.[n] ?? n;
  const fixed = { ...Object.fromEntries(Object.entries(sc?.constants ?? {}).map(([n, v]) => [own(n), v])), ...knobs };
  const run = (sets) => {
    const job = {
      model: join(site, file.file), lanes: 2,
      cases: sets.map((constants, i) => ({ name: String(i), constants, changes: sc?.changes ?? [], times, selections: panel.curves.map((c) => c.id) })),
    };
    const out = JSON.parse(execFileSync(pktcore, ['run'], { input: JSON.stringify(job), maxBuffer: 1 << 26 }));
    return sets.map((_, i) => {
      const r = out.results.find((x) => x.name === String(i));
      assert.ok(r.ok, r.error);
      return panel.curves.map((c, s) => r.values.map((row) => row[s] * (c.factor ?? 1) + (c.offset ?? 0)));
    });
  };
  // a scan is one batched request, as the page sends it (shared step control: the batch is part of the result)
  if (scan) return run(scan.values.map((v) => ({ ...fixed, [scan.knob]: v })));
  const single = run([fixed])[0];
  const curves = Object.fromEntries(panel.curves.map((c, s) => [c.id, single[s]]));
  let bands = null;
  const u = panel.simulation.uncertainty;
  if (u) {
    const { names, rows } = app.draws;
    const n = Math.min(u.max_draws, rows.length);
    const picked = Array.from({ length: n }, (_, i) => rows[n === rows.length ? i : Math.round((i * (rows.length - 1)) / (n - 1))]);
    const results = run(picked.map((row) => ({
      ...Object.fromEntries(names.map((name, k) => [own(name), row[k]]).filter(([name]) => !(name in fixed))), ...fixed,
    })));
    const quantile = (values, q) => {
      const v = values.toSorted((a, b) => a - b);
      const pos = q * (v.length - 1);
      const i = Math.floor(pos);
      return v[i] + (pos - i) * (v[Math.min(i + 1, v.length - 1)] - v[i]);
    };
    bands = Object.fromEntries(panel.curves.map((c, s) => {
      const at = (q) => times.map((_, t) => quantile(results.map((r) => r[s][t]), q));
      return [c.id, { lower: at((1 - u.level) / 2), upper: at(1 - (1 - u.level) / 2) }];
    }));
  }
  return { times, curves, bands };
}

function close(got, want, what) {
  assert.equal(got.length, want.length, what);
  got.forEach((v, i) => {
    const d = Math.abs(v - want[i]) / Math.max(1, Math.abs(want[i]));
    largest = Math.max(largest, d);
    assert.ok(d <= 1e-12, `${what}[${i}]: page ${v}, native ${want[i]}`);
  });
}

// ---- the page ----
const panel = (page, id) => page.locator(`pkt-panel[data-panel="${id}"]`);
/** drawn() once the panel has drawn the state `knobs` (band included where it has one) */
async function drawn(page, id, knobs = {}) {
  await panel(page, id).scrollIntoViewIfNeeded();
  const handle = await page.waitForFunction(([id, knobs, band]) => {
    const d = document.querySelector(`pkt-panel[data-panel="${id}"]`)?.drawn?.();
    return d && !d.pending && Object.entries(knobs).every(([k, v]) => d.knobs[k] === v) && (!band || d.bands) ? d : null;
  }, [id, knobs, !!panelOf(id).simulation.uncertainty], { timeout: 60000 });
  return handle.jsonValue();
}

async function same(page, id, knobs = {}, how = {}) {
  const got = await drawn(page, id, knobs);
  const want = native(id, got.knobs, how);
  close(got.x, want.times, `${id} times`);
  for (const [c, values] of Object.entries(want.curves)) {
    close(got.curves[c], values, `${id} ${c}`);
    if (want.bands) {
      close(got.bands[c].lower, want.bands[c].lower, `${id} ${c} lower`);
      close(got.bands[c].upper, want.bands[c].upper, `${id} ${c} upper`);
    }
  }
  return got;
}

const polyline = (page, id) => panel(page, id).locator('polyline.pkt-curve').first().getAttribute('points');

async function open(browser, origin, errors) {
  const page = await browser.newPage({ viewport: { width: 1300, height: 900 } });
  page.on('pageerror', (e) => errors.push(String(e)));
  page.on('console', (m) => m.type() === 'error' && !/favicon|404/.test(m.text()) && errors.push(m.text()));
  await page.goto(`${origin}/`);
  return page;
}

const browser = await chromium.launch();
const errors = [];
try {
  let server = await serve(site);
  const origin = () => `http://127.0.0.1:${server.address().port}`;
  let page = await open(browser, origin(), errors);

  const first = await same(page, 'mrna');
  assert.equal(await page.evaluate(() => crossOriginIsolated), true);
  const engine = await page.locator('#engine').textContent();
  assert.match(engine, /simd128, \d+ workers/);
  assert.ok(Number(/(\d+) workers/.exec(engine)[1]) > 0, engine);
  assert.equal(await panel(page, 'mrna').locator('polygon.pkt-band').count(), 1);
  assert.ok(!(await panel(page, 'mrna').textContent()).includes('null'));
  assert.equal(await panel(page, 'mrna').locator('circle.pkt-point').count(), 4);
  await same(page, 'protein');
  await same(page, 'phospho');
  console.log('ok: opens, curves and bands equal the native core');

  // a slider moves: the panel draws again, with the native values of the new state
  const before = await polyline(page, 'mrna');
  await panel(page, 'mrna').locator('input[type=range]').evaluate((s) => {
    s.value = '3.75';
    s.dispatchEvent(new Event('input', { bubbles: true }));
  });
  const moved = await same(page, 'mrna', { stim: 3.75 });
  assert.notEqual(await polyline(page, 'mrna'), before);
  assert.notDeepEqual(moved.curves.R, first.curves.R);
  // the log slider and the number box
  await panel(page, 'phospho').locator('input[type=range][data-knob="k_phos"]').evaluate((s) => {
    s.value = '0.25';
    s.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await same(page, 'phospho', { k_phos: 10 ** 0.25 });
  await panel(page, 'phospho').locator('input[data-knob-value="K"]').fill('2.5');
  await panel(page, 'phospho').locator('input[data-knob-value="K"]').dispatchEvent('change');
  await same(page, 'phospho', { K: 2.5, k_phos: 10 ** 0.25 });
  await panel(page, 'phospho').locator('.pkt-reset').click();
  await same(page, 'phospho', { K: 1, k_phos: 0.7 });
  await panel(page, 'phospho').locator('.pkt-log').check();
  assert.ok((await polyline(page, 'phospho')).length > 0);
  console.log('ok: sliders, number box, reset, log y');

  await page.selectOption('#pkt-scenario', { label: 'weak stimulus, later inhibition' });
  await same(page, 'mrna', { stim: 0.5 }, { scenario: 'weak' });
  await same(page, 'protein', {}, { scenario: 'weak' });
  await page.selectOption('#pkt-variant', { label: 'without phosphorylation' });
  await same(page, 'protein', {}, { scenario: 'weak', variant: 'no_phos' });
  console.log('ok: scenarios and variants');

  await page.selectOption('#pkt-scenario', { index: 0 });
  await page.selectOption('#pkt-variant', { index: 0 });
  await page.selectOption('#pkt-page', { label: 'Inhibit' });
  await same(page, 'inhibit', { fraction: 0.25, target: 0 });
  await panel(page, 'inhibit').locator('select[data-knob="target"]').selectOption({ label: 'phosphatase' });
  await same(page, 'inhibit', { target: 1 });
  await page.check('#pkt-scan');
  await page.waitForFunction(() => {
    const d = document.querySelector('pkt-panel').drawn();
    return !d.pending && 'Pp@1' in d.curves;
  });
  const scanned = await page.evaluate(() => document.querySelector('pkt-panel').drawn());
  const sets = native('inhibit', scanned.knobs, { scan: { knob: 'fraction', values: [0, 0.5, 1] } });
  [0, 0.5, 1].forEach((v, i) => close(scanned.curves[`Pp@${v}`], sets[i][0], `scan ${v}`));
  console.log('ok: derived targets, choice knob, scan');

  await page.selectOption('#pkt-page', { label: 'Network' });
  await page.locator('.pkt-figure [data-k="site"]').click();
  await same(page, 'phospho');
  assert.equal(await page.evaluate(() => window.pwned ?? null), null);
  assert.equal(await page.locator('.pkt-figure script, .pkt-figure [onclick]').count(), 0);
  console.log('ok: figure picks panels, its script is not run');

  await page.locator('#folder').setInputFiles(site);
  await page.waitForFunction(() => location.hash === '' && document.querySelector('pkt-panel[data-panel="mrna"]'));
  await same(page, 'mrna', { stim: 2 });
  const [download] = await Promise.all([page.waitForEvent('download'), panel(page, 'mrna').locator('.pkt-csv').click()]);
  assert.match(readFileSync(await download.path(), 'utf8'), /^"time","R","R lower","R upper"\n0,1,/);
  console.log('ok: folder input, CSV');
  await page.close();
  server.close();

  // a static host without COOP/COEP: the service worker reloads the page isolated
  server = await serve(site, { isolation: false });
  page = await open(browser, origin(), errors);
  await page.waitForFunction(() => globalThis.crossOriginIsolated === true, null, { timeout: 30000 });
  await same(page, 'mrna');
  console.log('ok: static host with coi-serviceworker');
  server.close();
  assert.deepEqual(errors, []);
  console.log(`ok: largest difference to the native core ${largest.toExponential(2)}`);
} finally {
  await browser.close();
  rmSync(tmp, { recursive: true, force: true });
}
