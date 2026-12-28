// Test-only (gates/b9_browser.py): the same operations on the host in Node and in a headless browser.
// drive(env, spec) -> a JSON-able result; typed arrays go as base64 of their bytes, exact.
// env: {createRuntime, stores: {MemoryStore, OpfsStore}, base}.

export const b64 = (a) => {
  const u = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  if (typeof Buffer === 'function') return Buffer.from(u).toString('base64');
  let s = '';
  for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000));
  return btoa(s);
};
const f64 = (list) => Float64Array.from(list, (v) => (v === null ? NaN : v));

const runtimes = new Map();
async function runtime(env, build, workers) {
  const key = `${build}/${workers}`;
  if (!runtimes.has(key)) runtimes.set(key, await env.createRuntime({ base: env.base, build, workers: workers ?? undefined }));
  return runtimes.get(key);
}

const scanOut = (r) => ({
  values: r.values && b64(r.values),
  reduced: Object.fromEntries(Object.entries(r.reduced).map(([k, v]) => [k, b64(v)])),
  pooled: Object.fromEntries(Object.entries(r.pooled).map(([k, v]) => [k, b64(v)])),
  quantiles: r.quantiles && b64(r.quantiles),
  failed: r.failed.map((f) => f !== null),
});

// E4: progress counts and the three ways to cancel, then the same bits again
async function cancelChecks(rt, model, request, chunk) {
  const out = {};
  const progress = [];
  const reference = scanOut(await model.scan(request, { chunk, onProgress: (d, t) => progress.push([d, t]) }));
  const n = request.samples.length;
  out.progress = progress.length > 1 && progress.every((p, i) => p[1] === n && (i === 0 || p[0] > progress[i - 1][0])) &&
    progress.at(-1)[0] === n;
  const same = async () => JSON.stringify(scanOut(await model.scan(request, { chunk }))) === JSON.stringify(reference);
  const aborted = async (promise) => {
    let delivered = false;
    try {
      await promise;
      delivered = true;
    } catch (e) {
      return e.name === 'AbortError' && !delivered;
    }
    return false;
  };
  const ac = new AbortController();
  out.fromSignal = (await aborted(model.scan(request, { chunk, signal: ac.signal, onProgress: () => ac.abort() }))) && (await same());
  out.fromProgress = (await aborted(model.scan(request, { chunk, onProgress: () => rt.cancel() }))) && (await same());
  const running = model.scan(request, { chunk });
  const check = aborted(running);
  setTimeout(() => rt.cancel(), 1);
  out.whileRunning = (await check) && (await same());
  return out;
}

const fitOut = (r) => r.starts.map((s) => ({
  x: b64(f64(s.x)), costs: b64(f64([s.cost, s.data_cost, s.prior_cost, s.nll])), status: s.status,
  termination: s.termination, converged: s.converged,
  counts: [s.iterations, s.residual_evals, s.jacobian_evals, s.failed_simulations],
}));

// E7: the fit with progress, then a cancel from progress and the same bits again
async function fitChecks(rt, spec) {
  const problem = await rt.instantiateProblem(spec.problem);
  const progress = [];
  const t0 = performance.now();
  const starts = fitOut(await problem.fit(spec.starts, { onProgress: (d, t) => progress.push([d, t]) }));
  const ms = performance.now() - t0;
  const n = spec.starts.length;
  const ok = progress.length === n && progress.every((p, i) => p[0] === i + 1 && p[1] === n);
  let cancelled = null;
  let again = null;
  if (spec.cancel) {
    cancelled = await problem.fit(spec.starts, { onProgress: () => rt.cancel() }).then(
      () => false,
      (e) => e.name === 'AbortError',
    );
    again = JSON.stringify(fitOut(await problem.fit(spec.starts))) === JSON.stringify(starts);
  }
  return { nX: problem.nX, starts, ms, progress: ok, cancelled, again };
}

export async function drive(env, spec) {
  const rt = await runtime(env, spec.build, spec.workers);
  const info = { build: rt.build, poolSize: rt.pool.size, inline: rt.pool.constructor.name === 'InlinePool' };
  if (spec.op === 'info') return { ...info, capabilities: rt.capabilities };
  if (spec.op === 'fit') return { ...info, ...(await fitChecks(rt, spec)) };
  const model = await rt.instantiate(spec.model);
  switch (spec.op) {
    case 'simulate': {
      const r = await model.simulate(spec.request);
      return { ...info, isa: r.isa, results: r.results.map((c) => ({
        name: c.name, ok: c.ok, values: c.ok ? b64(f64(c.values.flat())) : null })) };
    }
    case 'scan': {
      const t0 = performance.now();
      const r = await model.scan(spec.request, spec.options ?? {});
      const ms = performance.now() - t0;
      return { ...info, ms, ...(spec.timeOnly ? {} : scanOut(r)) };
    }
    case 'steady': {
      const r = await model.steadyState(spec.request);
      return { ...info, ...r, y: r.y && b64(f64(r.y)), max_abs_rate: b64(f64([r.max_abs_rate])) };
    }
    case 'cancel':
      return { ...info, ...(await cancelChecks(rt, model, spec.request, spec.chunk)) };
    case 'opfs': {
      const plain = await model.scan(spec.request);
      const store = await env.stores.OpfsStore.open();
      const stored = await model.scan(spec.request, { store, chunk: spec.chunk });
      const parts = [];
      for (const c of stored.chunks) parts.push(...(await store.get(c.key)));
      const equal = b64(Float64Array.from(parts)) === b64(plain.values);
      const n = stored.chunks.length;
      await store.clear();
      return { ...info, equal, chunks: n };
    }
    default:
      throw new Error(`unknown op ${spec.op}`);
  }
}
