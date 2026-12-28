// Test-only (gates/b9_browser.py): one driver process, JSON lines on stdin, one JSON line per spec on stdout.
//   node driver.mjs <site-dir> node|chromium|firefox [--no-isolation] [--coi]
// <site-dir> holds host/, pkg-simd128/, pkg-scalar/, drive.js, index.html, coi.html, coi-serviceworker.js, serve.mjs.
import { createInterface } from 'node:readline';
import { resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const { values, positionals } = parseArgs({ allowPositionals: true,
  options: { 'no-isolation': { type: 'boolean' }, coi: { type: 'boolean' } } });
const [site, kind] = positionals;
const base = pathToFileURL(resolve(site) + sep);
const from = (p) => import(new URL(p, base).href);

let run;
let close = async () => {};
let meta = {};
if (kind === 'node') {
  const { createRuntime } = await from('host/runtime.js');
  const stores = await from('host/store.js');
  const { drive } = await from('drive.js');
  run = (spec) => drive({ createRuntime, stores, base }, spec);
  meta = { version: process.version };
} else {
  const { default: playwright } = await import('playwright');
  const { serve } = await from('serve.mjs');
  const server = await serve(resolve(site), { isolation: !values['no-isolation'] });
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await playwright[kind].launch();
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', (e) => errors.push(String(e)));
  await page.goto(`${origin}/${values.coi ? 'coi.html' : 'index.html'}`);
  if (values.coi) await page.waitForFunction(() => globalThis.crossOriginIsolated === true, null, { timeout: 30000 }).catch(() => {});
  await page.waitForFunction(() => typeof globalThis.drive === 'function', null, { timeout: 30000 });
  run = (spec) => (spec.op === 'page' ? page.evaluate(() => globalThis.pageChecks()) : page.evaluate((s) => globalThis.drive(s), spec));
  close = async () => {
    await browser.close();
    server.close();
  };
  meta = { version: browser.version(), errors };
}

process.stdout.write(`${JSON.stringify({ ready: true, ...meta })}\n`);
for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
  if (!line) continue;
  let reply;
  try {
    reply = { value: await run(JSON.parse(line)) };
  } catch (e) {
    reply = { error: String(e?.stack ?? e) };
  }
  process.stdout.write(`${JSON.stringify(reply)}\n`);
}
await close();
process.exit(0);
