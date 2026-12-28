// Where a large scan's trajectories go, chunk by chunk: memory, or the origin private file system.

export class MemoryStore {
  map = new Map();
  async put(key, values) {
    this.map.set(key, values);
  }
  async get(key) {
    const v = this.map.get(key);
    if (!v) throw new Error(`no stored chunk ${key}`);
    return v;
  }
  async clear() {
    this.map.clear();
  }
}

export class OpfsStore {
  static async open(name = `pkt-${crypto.randomUUID()}`) {
    const root = await navigator.storage.getDirectory();
    return new OpfsStore(root, name, await root.getDirectoryHandle(name, { create: true }));
  }
  constructor(root, name, dir) {
    Object.assign(this, { root, name, dir });
  }
  async put(key, values) {
    const f = await this.dir.getFileHandle(key, { create: true });
    const w = await f.createWritable();
    await w.write(values);
    await w.close();
  }
  async get(key) {
    const f = await this.dir.getFileHandle(key);
    return new Float64Array(await (await f.getFile()).arrayBuffer());
  }
  // removes the directory; the store is not usable after
  async clear() {
    await this.root.removeEntry(this.name, { recursive: true });
  }
}
