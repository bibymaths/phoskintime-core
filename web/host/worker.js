// One wasm instance. Runs as a browser module worker, a Node worker thread, or (handler only) in the calling thread.
// Messages: {type: "boot", glue, module}, then {type: "ids"|"simulate"|"scan"|"steady"|"quantiles"|"problem"|"fit", id, ...}; a job
// that needs a model carries {model: key} and, the first time in this instance, {modelJson}.
// Replies: {id, value} or {id, error}. A trap (not a JS Error of the module) is marked fatal.

export function createHandler() {
  let glue = null;
  const engines = new Map();
  // problem: true: the document is a fit problem, not a model (keys do not clash: one counter in the runtime)
  const engine = (m) => {
    let e = engines.get(m.model);
    if (!e) {
      e = m.problem ? glue.loadProblem(m.modelJson) : glue.instantiate(m.modelJson);
      engines.set(m.model, e);
    }
    return e;
  };
  return {
    async boot(m) {
      glue = await import(m.glue);
      // asynchronous, also in the calling thread (InlinePool): a browser's main thread may not instantiate a module
      // over 8 MB synchronously (initSync; Chromium)
      await glue.default({ module_or_path: m.module });
    },
    handle(m) {
      switch (m.type) {
        case 'ids':
          return JSON.parse(engine(m).ids());
        case 'simulate':
          return JSON.parse(engine(m).simulate(m.request));
        case 'steady':
          return JSON.parse(engine(m).steadyState(m.request));
        case 'scan': {
          const out = engine(m).scan(m.request, m.samples);
          const value = { values: out.values, reduced: out.reduced, pooled: out.pooled, failed: JSON.parse(out.failed) };
          out.free();
          return value;
        }
        case 'problem':
          return { nX: engine(m).nX() };
        case 'fit':
          return JSON.parse(engine(m).fitStart(m.x0, m.options));
        case 'quantiles':
          return glue.quantiles(m.values, m.failed, m.nTimes, m.nKept, m.qs);
        default:
          throw new Error(`unknown message type ${m.type}`);
      }
    },
  };
}

export const isFatal = (e) => e instanceof WebAssembly.RuntimeError;

async function serve(listen, reply) {
  const handler = createHandler();
  let ready = null;
  listen(async (m) => {
    try {
      if (m.type === 'boot') {
        ready = handler.boot(m);
        ready.catch(() => {}); // reported by the first job
        return;
      }
      await ready;
      const value = handler.handle(m);
      reply({ id: m.id, value });
    } catch (e) {
      reply({ id: m.id, error: String(e?.message ?? e), fatal: isFatal(e) });
    }
  });
}

const node = typeof process === 'object' && !!process.versions?.node;
if (node) {
  const { isMainThread, parentPort } = await import('node:worker_threads');
  if (!isMainThread) serve((f) => parentPort.on('message', f), (m) => parentPort.postMessage(m));
} else if (typeof WorkerGlobalScope === 'function' && self instanceof WorkerGlobalScope) {
  serve((f) => (self.onmessage = (ev) => f(ev.data)), (m) => self.postMessage(m));
}
