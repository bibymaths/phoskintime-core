// Run job files (the pktcore-run format) with one wasm build.
//   node run.mjs <pkg-dir> <job.json> [--lanes N] [--portable] [--out result.json]
// --portable: the portable tape kernels at the same width (the request's "portable": true).
// The result JSON goes to --out or stdout; the measured times (ms) go to stderr as one JSON line.
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { lanes: { type: "string" }, portable: { type: "boolean" }, out: { type: "string" } },
});
if (positionals.length !== 2) {
  console.error("usage: node run.mjs <pkg-dir> <job.json> [--lanes N] [--portable] [--out result.json]");
  process.exit(2);
}
const [pkg, jobPath] = positionals;
const t0 = performance.now();
const glue = await import(pathToFileURL(resolve(pkg, "pkt_wasm.js")));
await glue.default({ module_or_path: readFileSync(resolve(pkg, "pkt_wasm_bg.wasm")) });
const { model, ...request } = JSON.parse(readFileSync(jobPath, "utf8"));
if (values.lanes) request.lanes = Number(values.lanes);
if (values.portable) request.portable = true;
const modelText = readFileSync(model, "utf8");
const requestText = JSON.stringify(request);
const t1 = performance.now();
const engine = glue.instantiate(modelText);
const t2 = performance.now();
const result = engine.simulate(requestText);
const t3 = performance.now();
if (values.out) writeFileSync(values.out, result);
else process.stdout.write(result);
console.error(JSON.stringify({ load_ms: t1 - t0, compile_ms: t2 - t1, simulate_ms: t3 - t2 }));
