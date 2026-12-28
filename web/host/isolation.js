// What this host can use (the alignwave pattern): without cross-origin isolation or OPFS (file://, a server without
// COOP/COEP) a browser page runs in limited mode: the calling thread only, results in memory.

// (module (func (result v128) v128.const i32x4 0 0 0 0)): validates only with simd128.
const SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 22, 1, 20, 0, 253, 12, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 11,
]);

export const isNode = typeof process === 'object' && !!process.versions?.node;

export async function capabilities() {
  const simd = WebAssembly.validate(SIMD_PROBE);
  if (isNode) return { simd, workers: true, opfs: false, crossOriginIsolated: false, limited: false };
  let opfs = false;
  try {
    opfs = !!(await navigator.storage?.getDirectory?.());
  } catch {
    /* not available */
  }
  const crossOriginIsolated = !!globalThis.crossOriginIsolated;
  const workers = typeof Worker === 'function';
  return { simd, workers, opfs, crossOriginIsolated, limited: !workers || !crossOriginIsolated || !opfs };
}
