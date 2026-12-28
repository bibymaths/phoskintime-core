// A static server with the cross-origin isolation headers (COOP, COEP, CORP), on 127.0.0.1 only.
//   node serve.mjs <dir> [--port 8000] [--no-isolation]
import { createServer } from 'node:http';
import { readFile, realpath } from 'node:fs/promises';
import { extname, join, resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.json': 'application/json', '.wasm': 'application/wasm', '.css': 'text/css' };

export async function serve(dir, { port = 0, isolation = true } = {}) {
  const root = await realpath(resolve(dir));
  const server = createServer(async (req, res) => {
    const headers = { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
    if (isolation) {
      headers['Cross-Origin-Opener-Policy'] = 'same-origin';
      headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
      headers['Cross-Origin-Resource-Policy'] = 'same-origin';
    }
    const end = (status, body = '', type = 'text/plain') => {
      res.writeHead(status, { ...headers, 'Content-Type': type });
      res.end(req.method === 'HEAD' ? undefined : body);
    };
    // the exact host: no other name may reach this server (DNS rebinding)
    const own = server.address().port;
    if (![`127.0.0.1:${own}`, `localhost:${own}`].includes(req.headers.host)) return end(403);
    if (req.method !== 'GET' && req.method !== 'HEAD') return end(405);
    try {
      let path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
      if (path.endsWith('/')) path += 'index.html';
      const file = await realpath(join(root, path));
      if (!file.startsWith(root + sep)) return end(404);
      end(200, await readFile(file), TYPES[extname(file)] ?? 'application/octet-stream');
    } catch {
      end(404);
    }
  });
  await new Promise((ok, fail) => server.once('error', fail).listen(port, '127.0.0.1', ok));
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values, positionals } = parseArgs({ allowPositionals: true,
    options: { port: { type: 'string' }, 'no-isolation': { type: 'boolean' } } });
  if (positionals.length !== 1) {
    console.error('usage: node serve.mjs <dir> [--port 8000] [--no-isolation]');
    process.exit(2);
  }
  const server = await serve(positionals[0], { port: Number(values.port ?? 8000), isolation: !values['no-isolation'] });
  console.log(`http://127.0.0.1:${server.address().port}/`);
}
