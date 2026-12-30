// Opening a pktbundle/1 folder: from a URL, or from files a reader picked. The core's reader (crates/pkt-app) is the
// authority on what a bundle may hold; here only what the page needs to stay safe and to say what is wrong.
export const CONTRACT = 'pktbundle/1';

function checked(manifest) {
  if (manifest?.contract !== CONTRACT) throw new Error(`bundle.json: contract ${manifest?.contract}, expected ${CONTRACT}`);
  for (const [key, m] of Object.entries(manifest.models ?? {}))
    if (!/^[A-Za-z0-9_-][A-Za-z0-9_.-]*$/.test(key) || m.file !== `models/${key}.json`)
      throw new Error(`bundle.json: model ${key} has no file of its own`);
  return manifest;
}

/** `{manifest, document(key) -> Promise<string>}` of the folder at `url` (ending in "/"). */
export async function fromUrl(url) {
  const text = async (path) => {
    const at = new URL(path, url);
    const r = await fetch(at);
    if (!r.ok) throw new Error(`${at}: HTTP ${r.status}`);
    return r.text();
  };
  const manifest = checked(JSON.parse(await text('bundle.json')));
  return { manifest, document: (key) => text(manifest.models[key].file) };
}

/** The same from the files of a folder input (`webkitRelativePath`). */
export async function fromFiles(files) {
  const list = Array.from(files);
  const top = list
    .filter((f) => f.name === 'bundle.json')
    .sort((a, b) => a.webkitRelativePath.length - b.webkitRelativePath.length)[0];
  if (!top) throw new Error('the folder holds no bundle.json');
  const prefix = top.webkitRelativePath.slice(0, -'bundle.json'.length);
  const byPath = new Map(list.map((f) => [f.webkitRelativePath.slice(prefix.length), f]));
  const manifest = checked(JSON.parse(await top.text()));
  return {
    manifest,
    async document(key) {
      const f = byPath.get(manifest.models[key].file);
      if (!f) throw new Error(`the folder holds no ${manifest.models[key].file}`);
      return f.text();
    },
  };
}
