// Workers, each with its own instance of the module (alignwave's pool): `run` sends one job to a free worker and
// queues when all are busy; `reset` terminates every worker and fails what is pending, so a cancelled call leaves no
// worker behind (new ones start with the next job). InlinePool: the same calls in the calling thread.
import { createHandler, isFatal } from './worker.js';

export const cancelled = () => new DOMException('cancelled', 'AbortError');

export class WorkerPool {
  // spawn(): {post(msg), listen(onMessage, onError), terminate()}; boot: the boot message
  constructor(size, spawn, boot) {
    this.size = Math.max(1, size);
    this.spawn = spawn;
    this.boot = boot;
    this.slots = [];
    this.queue = [];
    this.nextId = 1;
  }

  start() {
    while (this.slots.length < this.size) {
      const worker = this.spawn();
      const slot = { worker, job: null, models: new Set() };
      worker.listen(
        (m) => this.done(slot, m),
        (e) => this.reset(new Error(`a worker failed: ${e?.message ?? e}`)),
      );
      worker.post(this.boot);
      this.slots.push(slot);
    }
  }

  done(slot, m) {
    const job = slot.job;
    if (!job || job.id !== m.id) return;
    slot.job = null;
    if (m.fatal) {
      job.reject(new Error(m.error));
      this.reset(new Error(`a worker trapped: ${m.error}`));
      return;
    }
    if (m.error !== undefined) job.reject(new Error(m.error));
    else job.resolve(m.value);
    this.pump();
  }

  pump() {
    for (const slot of this.slots) {
      if (slot.job) continue;
      const job = this.queue.shift();
      if (!job) return;
      slot.job = job;
      const { modelJson, ...msg } = job.msg;
      if (msg.model !== undefined && !slot.models.has(msg.model)) {
        msg.modelJson = modelJson;
        slot.models.add(msg.model);
      }
      slot.worker.post({ ...msg, id: job.id });
    }
  }

  run(msg) {
    return new Promise((resolve, reject) => {
      this.start();
      this.queue.push({ id: this.nextId++, msg, resolve, reject });
      this.pump();
    });
  }

  reset(reason = cancelled()) {
    const jobs = [...this.slots.map((s) => s.job).filter(Boolean), ...this.queue];
    for (const s of this.slots) s.worker.terminate();
    this.slots = [];
    this.queue = [];
    for (const j of jobs) j.reject(reason);
  }
}

export class InlinePool {
  size = 1;

  constructor(boot) {
    this.boot = boot;
    this.handler = null;
    this.generation = 0;
  }

  async run(msg) {
    const generation = this.generation;
    // a macrotask between jobs, so that a cancel from an event can run
    await new Promise((r) => setTimeout(r, 0));
    if (generation !== this.generation) throw cancelled();
    if (!this.handler) {
      const h = createHandler();
      this.handler = h.boot(this.boot).then(() => h);
    }
    const h = await this.handler;
    if (generation !== this.generation) throw cancelled();
    try {
      return h.handle(msg);
    } catch (e) {
      if (isFatal(e)) this.handler = null;
      throw e instanceof Error ? e : new Error(String(e));
    }
  }

  reset() {
    this.generation++;
  }
}
