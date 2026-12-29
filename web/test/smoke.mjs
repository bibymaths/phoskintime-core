// Node smoke test of the host and the server (not a gate): node web/test/smoke.mjs <pkg-base-dir>
import assert from 'node:assert/strict';
import { request as http } from 'node:http';
import { resolve, sep, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRuntime } from '../host/runtime.js';
import { MemoryStore } from '../host/store.js';
import { serve } from '../serve.mjs';

const base = pathToFileURL(resolve(process.argv[2]) + sep);
const model = JSON.stringify({ format: 'phoskintime-core-model/1', id: 'prod', source: {},
  constants: [{ id: 'a', value: 1 }, { id: 'k', value: 1 }], discrete: [], states: [{ id: 'y', initial: 0 }],
  assignments: [], initial_assignments: [], reactions: [],
  rate_rules: [{ target: 'y', math: ['-', 'a', ['*', 'k', 'y']] }], events: [], observables: [], breakpoints: [] });
const samples = Array.from({ length: 37 }, (_, i) => [1 + i, 0.5 + 0.05 * i]);
const request = { names: ['a', 'k'], samples, times: [0, 0.5, 2], selections: ['y'],
  reductions: ['max'], pooled: ['l2'], quantiles: [0.1, 0.5] };
const bytes = (a) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('hex');
const same = (r, ref) => {
  for (const [a, b] of [[r.values, ref.values], [r.reduced.max, ref.reduced.max], [r.pooled.l2, ref.pooled.l2],
    [r.quantiles, ref.quantiles]]) assert.equal(bytes(a), bytes(b));
};

// a browser's main thread may not compile or instantiate a module over 8 MB synchronously: the calling thread
// (workers 0) must work with both synchronous constructors refusing
const { Module, Instance } = WebAssembly;
const refuse = (ctor) => new Proxy(ctor, { construct() { throw new Error(`synchronous new WebAssembly.${ctor.name}`); } });
for (const build of ['scalar', 'simd128']) {
  Object.assign(WebAssembly, { Module: refuse(Module), Instance: refuse(Instance) });
  try {
    const rt = await createRuntime({ base, workers: 0, build });
    await (await rt.instantiate(model)).scan(request);
    rt.terminate();
  } finally {
    Object.assign(WebAssembly, { Module, Instance });
  }
  console.log(`ok: ${build}, no synchronous compile in the calling thread`);
}

let reference;
for (const build of ['scalar', 'simd128']) {
  for (const workers of [0, 1, 3]) {
    const rt = await createRuntime({ base, workers, build });
    const m = await rt.instantiate(model);
    assert.deepEqual(m.ids.states, ['y']);
    const progress = [];
    const r = await m.scan(request, { onProgress: (d, t) => progress.push([d, t]) });
    reference ??= r;
    same(r, reference);
    assert.deepEqual(progress.at(-1), [37, 37]);
    assert.ok(progress.every((p, i) => i === 0 || p[0] > progress[i - 1][0]));
    same(await m.scan(request, { chunk: 8 }), reference);

    const store = new MemoryStore();
    const stored = await m.scan(request, { store });
    const parts = [];
    for (const c of stored.chunks) parts.push(...(await store.get(c.key)));
    assert.equal(bytes(Float64Array.from(parts)), bytes(reference.values));
    assert.equal(bytes(stored.quantiles), bytes(reference.quantiles));

    // cancel: from progress, from a signal, and runtime.cancel() while running; then the same bits again
    const abort = { name: 'AbortError' };
    const ac = new AbortController();
    await assert.rejects(m.scan(request, { chunk: 2, signal: ac.signal, onProgress: () => ac.abort() }), abort);
    await assert.rejects(m.scan(request, { chunk: 2, onProgress: () => rt.cancel() }), abort);
    const running = m.scan(request, { chunk: 2 });
    rt.cancel();
    await assert.rejects(running, abort);
    same(await m.scan(request), reference);

    const sim = await m.simulate({ cases: [{ name: 'c', constants: { a: 2 }, times: [1], selections: ['y'] }] });
    assert.ok(Math.abs(sim.results[0].values[0][0] - 2 * (1 - Math.exp(-1))) < 1e-6);
    const rest = await m.steadyState({ constants: { a: 3, k: 2 } });
    assert.equal(rest.accepted, true);
    assert.ok(Math.abs(rest.y[0] - 1.5) < 1e-6);
    await assert.rejects(m.scan({ ...request, names: ['nope', 'k'] }), /unknown constant/);
    await assert.rejects(rt.instantiate('{'));
    rt.terminate();
    console.log(`ok: ${build}, ${workers} workers`);
  }
}

const server = await serve(resolve(dirname(fileURLToPath(import.meta.url)), '..'));
const port = server.address().port;
const get = (path, host = `127.0.0.1:${port}`) =>
  new Promise((ok, fail) => http({ host: '127.0.0.1', port, path, headers: { host } }, (r) => ok(r.resume())).on('error', fail).end());
const page = await get('/host/runtime.js');
assert.equal(page.statusCode, 200);
assert.equal(page.headers['cross-origin-opener-policy'], 'same-origin');
assert.equal(page.headers['cross-origin-embedder-policy'], 'require-corp');
assert.equal((await get('/%2e%2e/Cargo.toml')).statusCode, 404);
assert.equal((await get('/host/runtime.js', 'evil.example')).statusCode, 403);
server.close();
console.log('ok: server headers');
