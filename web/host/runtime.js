// The browser engine's host: createRuntime() -> instantiate(modelJson) -> simulate / scan / steadyState, or
// instantiateProblem(problemJson) -> fit; cancel().
//
// A scan is cut into chunks of whole lane batches, spread over the workers, so the batches, and with them the
// result's bits, do not depend on the number of workers or the chunk size (with shared step control, the default,
// and per-sample changes the batches depend on the whole sample list, which then runs as one chunk).
import { capabilities, isNode } from './isolation.js';
import { WorkerPool, InlinePool, cancelled } from './pool.js';

const WORKER = new URL('./worker.js', import.meta.url);

async function nodeSpawn() {
  const { Worker } = await import('node:worker_threads');
  return () => {
    const w = new Worker(WORKER);
    return {
      post: (m) => w.postMessage(m),
      listen: (onMessage, onError) => {
        w.on('message', onMessage);
        w.on('error', onError);
      },
      terminate: () => w.terminate(),
    };
  };
}

function webSpawn() {
  const w = new Worker(WORKER, { type: 'module' });
  return {
    post: (m) => w.postMessage(m),
    listen: (onMessage, onError) => {
      w.onmessage = (ev) => onMessage(ev.data);
      w.onerror = (ev) => {
        ev.preventDefault();
        onError(ev);
      };
    },
    terminate: () => w.terminate(),
  };
}

async function loadModule(url) {
  if (url.protocol === 'file:' && isNode) {
    const { readFile } = await import('node:fs/promises');
    return WebAssembly.compile(await readFile(url));
  }
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return WebAssembly.compile(await r.arrayBuffer());
}

/**
 * @param {object} o
 * @param {string|URL} o.base directory (URL, ending in "/") holding pkg-simd128/ and pkg-scalar/ (build.sh)
 * @param {number} [o.workers] worker count (default: hardware threads - 1, at most 16); 0: the calling thread
 * @param {"simd128"|"scalar"} [o.build] default: by what the host validates
 */
export async function createRuntime({ base, workers, build }) {
  const caps = await capabilities();
  const kind = build ?? (caps.simd ? 'simd128' : 'scalar');
  const dir = new URL(`pkg-${kind}/`, base);
  const boot = { type: 'boot', glue: new URL('pkt_wasm.js', dir).href, module: await loadModule(new URL('pkt_wasm_bg.wasm', dir)) };
  const hardware = globalThis.navigator?.hardwareConcurrency ?? 2;
  const size = workers ?? (caps.limited ? 0 : Math.max(1, Math.min(hardware - 1, 16)));
  const pool = size === 0 ? new InlinePool(boot) : new WorkerPool(size, isNode ? await nodeSpawn() : webSpawn, boot);
  return new Runtime(pool, kind, caps);
}

class Runtime {
  constructor(pool, build, caps) {
    Object.assign(this, { pool, build, capabilities: caps });
    this.models = 0;
    this.generation = 0;
  }

  async instantiate(modelJson) {
    const model = new Model(this, ++this.models, modelJson);
    model.ids = await model.job('ids'); // also: the document compiles
    return model;
  }

  // a fit problem (the core's problem document, JSON text)
  async instantiateProblem(problemJson) {
    const problem = new FitProblem(this, ++this.models, problemJson);
    Object.assign(problem, await problem.job('problem'));
    return problem;
  }

  // ends every call in flight with an AbortError; the runtime stays usable
  cancel() {
    this.generation++;
    this.pool.reset();
  }

  terminate() {
    this.cancel();
  }
}

class Model {
  constructor(runtime, key, json) {
    Object.assign(this, { runtime, key, json });
  }

  job(type, payload = {}) {
    return this.runtime.pool.run({ type, model: this.key, modelJson: this.json, ...payload });
  }

  // cancel by signal: the same as runtime.cancel() (workers cannot be interrupted, so they are replaced)
  async guard(signal, body) {
    if (signal?.aborted) throw cancelled();
    const generation = this.runtime.generation;
    const abort = () => this.runtime.cancel();
    signal?.addEventListener('abort', abort, { once: true });
    const check = () => {
      if (generation !== this.runtime.generation) throw cancelled();
    };
    try {
      const value = await body(check);
      check();
      return value;
    } finally {
      signal?.removeEventListener('abort', abort);
    }
  }

  // request: see crates/pkt-wasm/src/engine.rs
  simulate(request, { signal } = {}) {
    return this.guard(signal, () => this.job('simulate', { request: JSON.stringify(request) }));
  }

  steadyState(request = {}, { signal } = {}) {
    return this.guard(signal, () => this.job('steady', { request: JSON.stringify(request) }));
  }

  /**
   * request: crates/pkt-wasm/src/scan.rs, with `samples` (rows, or a flat Float64Array) and `quantiles`.
   * Options: onProgress(done, total) in samples; signal; chunk (samples, a multiple of the lanes); store (store.js):
   * trajectories go there chunk by chunk and the result lists `chunks` instead of `values`.
   * Result: {nSamples, times, selections, keep, values|chunks|null, reduced: {name: Float64Array (samples x
   * selections)}, pooled: {name: Float64Array}, quantiles: Float64Array (q x times x keep)|null, failed: [..]}.
   */
  scan(request, { onProgress, signal, chunk, store } = {}) {
    return this.guard(signal, async (check) => {
      const { samples: given, quantiles = [], ...rest } = request;
      const lanes = rest.lanes ?? 2;
      const width = rest.names.length;
      const flat = given instanceof Float64Array ? given : Float64Array.from(given.flat());
      if (!(given instanceof Float64Array) && given.some((r) => r.length !== width))
        throw new Error('every sample needs one value per name');
      if (width === 0 || flat.length % width !== 0) throw new Error('samples are not rows of names');
      const n = flat.length / width;
      const keep = rest.keep ?? rest.selections;
      const kept = rest.keep_trajectories ?? true;
      const [nt, ns, nk] = [rest.times.length, rest.selections.length, keep.length];
      const reductions = rest.reductions ?? [];
      const pooled = rest.pooled ?? [];
      const workers = this.runtime.pool.size;
      // shared step control (the default) with per-sample changes: the batches depend on the whole sample list
      const whole = rest.step_control !== 'per_lane' && rest.sample_changes;
      const step = whole ? Math.max(n, 1) : (chunk ?? lanes * Math.max(1, Math.ceil(n / lanes / (4 * workers))));
      if (!whole && (!(step > 0) || step % lanes !== 0)) throw new Error('chunk must be a multiple of lanes');

      const needValues = kept || quantiles.length > 0;
      const out = {
        nSamples: n,
        times: rest.times,
        selections: rest.selections,
        keep,
        values: kept && !store ? new Float64Array(n * nt * nk) : null,
        chunks: kept && store ? [] : undefined,
        reduced: Object.fromEntries(reductions.map((r) => [r, new Float64Array(n * ns)])),
        pooled: Object.fromEntries(pooled.map((p) => [p, new Float64Array(n)])),
        quantiles: null,
        failed: new Array(n).fill(null),
      };
      const all = quantiles.length && !(kept && !store) ? new Float64Array(n * nt * nk) : null;
      let done = 0;
      const jobs = [];
      // one empty chunk for no samples, so that the request is still checked
      for (let first = 0; first < n || first === 0; first += step) {
        const count = Math.min(step, n - first);
        const own = rest.sample_changes?.slice(first, first + count);
        const request = JSON.stringify({ ...rest, sample_changes: own, keep_trajectories: needValues });
        const part = flat.slice(first * width, (first + count) * width);
        jobs.push(
          this.job('scan', { request, samples: part }).then(async (r) => {
            check();
            if (out.values) out.values.set(r.values, first * nt * nk);
            if (all) all.set(r.values, first * nt * nk);
            if (out.chunks) {
              const key = `values_${first}`;
              await store.put(key, r.values);
              out.chunks.push({ key, first, count });
            }
            reductions.forEach((name, i) => out.reduced[name].set(r.reduced.subarray(i * count * ns, (i + 1) * count * ns), first * ns));
            pooled.forEach((name, i) => out.pooled[name].set(r.pooled.subarray(i * count, (i + 1) * count), first));
            r.failed.forEach((f, i) => (out.failed[first + i] = f));
            check();
            done += count;
            onProgress?.(done, n);
            check();
          }),
        );
      }
      try {
        await Promise.all(jobs);
      } catch (e) {
        this.runtime.pool.reset(); // no chunk of a failed scan keeps running
        throw e;
      }
      out.chunks?.sort((a, b) => a.first - b.first);
      if (quantiles.length && n > 0) {
        const failed = Uint8Array.from(out.failed, (f) => (f === null ? 0 : 1));
        out.quantiles = await this.job('quantiles', { values: all ?? out.values, failed, nTimes: nt, nKept: nk, qs: Float64Array.from(quantiles) });
      }
      return out;
    });
  }
}

class FitProblem extends Model {
  job(type, payload = {}) {
    return super.job(type, { problem: true, ...payload });
  }

  /**
   * A multistart fit: one job per start over the workers, with the native defaults (ptrf, KenCarp5).
   * starts: rows of nX values on the parameter scales. options: see crates/pkt-wasm/src/fit.rs.
   * onProgress(done, total) in starts; signal; cancel() ends it with an AbortError (a start running in the calling
   * thread, without workers, cannot be interrupted). Resolves to {starts: [...]} in the order of `starts`.
   */
  fit(starts, { options = {}, onProgress, signal } = {}) {
    return this.guard(signal, async (check) => {
      if (!starts.length) throw new Error('no starts');
      const text = JSON.stringify(options);
      const out = new Array(starts.length);
      let done = 0;
      const jobs = starts.map((x0, k) =>
        this.job('fit', { x0: Float64Array.from(x0), options: text }).then((r) => {
          check();
          out[k] = { start: k, x0: Array.from(x0), ...r };
          done += 1;
          onProgress?.(done, starts.length);
          check();
        }),
      );
      try {
        await Promise.all(jobs);
      } catch (e) {
        this.runtime.pool.reset();
        throw e;
      }
      return { starts: out };
    });
  }
}
