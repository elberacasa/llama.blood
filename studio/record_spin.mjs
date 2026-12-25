#!/usr/bin/env node
// Records the centrifuge trace: real Qwen2.5-0.5B, in web/llama.wasm, decoding under a JSON Schema.
//
//   node studio/record_spin.mjs models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf web/data/spin.json
//
// Every step stores the token the engine emitted, the number of rows it allowed, and which rows
// they were. The rows come from legal.mjs and the script fails unless the counts match the engine.
import { readFileSync, writeFileSync, openSync, readSync, fstatSync } from 'node:fs';
import { compile, start, feed, legal } from './legal.mjs';
import { readVocab } from './vocab.mjs';

const [model, out] = process.argv.slice(2);
if (!model || !out) throw new Error('usage: record_spin.mjs <qwen2.5-0.5b.gguf> <out.json>');
const schema = {
  type: 'object',
  properties: {
    action: { enum: ['deploy', 'rollback', 'scale', 'inspect'] },
    target: { enum: ['prod-us', 'prod-eu', 'staging'] },
    replicas: { type: 'integer' },
    dry_run: { type: 'boolean' },
    priority: { enum: ['low', 'normal', 'high', 'critical'] },
    verified: { type: 'boolean' },
  },
  required: ['action', 'target', 'replicas', 'dry_run', 'priority', 'verified'],
  additionalProperties: false,
};
const system = 'Return ONLY compact JSON.';
const prompt = 'Scale prod-us to 12 replicas with high priority, not a dry run, already verified.';

const enc = new TextEncoder(), dec = new TextDecoder();
const mod = new WebAssembly.Module(readFileSync(new URL('../web/llama.wasm', import.meta.url)));
const ex = new WebAssembly.Instance(mod, {}).exports;
const buf = (p, n) => new Uint8Array(ex.memory.buffer, p, n);
const lend = (u, fn) => { const p = ex.blood_alloc(u.length, 16) >>> 0; buf(p, u.length).set(u); try { return fn(p, u.length); } finally { ex.blood_free(p, u.length); } };

const fd = openSync(model), size = fstatSync(fd).size, chunk = new Uint8Array(4 << 20);
const h0 = BigInt.asUintN(64, ex.ll_buf_new(size));
for (let off = 0; off < size; ) { const n = readSync(fd, chunk, 0, chunk.length, off); lend(chunk.subarray(0, n), (p, l) => ex.ll_buf_append(h0, p, l)); off += n; }
const h = BigInt.asUintN(64, ex.ll_load_buf(h0, 512, 42n));
if (!h) throw new Error('model failed to load');
const outp = ex.blood_alloc(8192, 16) >>> 0;

const { vocab, stops } = readVocab(model);
const chat = () => { ex.ll_reset(h, 42n); ex.ll_set_sampler(h, 0, 1, 1, 0, 1, 42n); return lend(enc.encode(system), (sp, sl) => lend(enc.encode(prompt), (up, ul) => ex.ll_prefill_chat(h, sp, sl, up, ul))); };
const run = (onStep, max = 96) => {
  let n = 0, text = '', ms = 0; // times ll_step only, never the bookkeeping around it
  for (; n < max; n++) {
    const t0 = performance.now(), r = ex.ll_step(h, outp, 8192);
    ms += performance.now() - t0;
    if (r < 0) break;
    const bytes = buf(outp, r).slice(); text += dec.decode(bytes, { stream: true });
    onStep?.(bytes, Number(ex.ll_sparse_stats(h) & 0xffffffffn));
  }
  return { n, text, tps: (n / ms) * 1000 };
};

chat();
const free = run(null, 40);
lend(enc.encode(JSON.stringify(schema)), (p, l) => { if (ex.ll_set_constraint(h, 1, p, l)) throw new Error('schema rejected'); });
chat();
let state = start(compile(schema));
const steps = [];
const sparse = run((bytes, allowed) => {
  const ids = legal(state, vocab, stops);
  if (ids.length !== allowed) throw new Error(`step ${steps.length}: engine allowed ${allowed}, port says ${ids.length}`);
  const id = ids.find((i) => vocab[i] && Buffer.compare(Buffer.from(vocab[i]), Buffer.from(bytes)) === 0);
  state = feed(state, bytes);
  steps.push({ text: dec.decode(bytes), id, allowed, ids });
});
const packed = BigInt.asUintN(64, ex.ll_sparse_stats(h));
const result = {
  model: 'Qwen2.5-0.5B-Instruct Q4_K_M', rows: vocab.length, prompt, schema,
  output: sparse.text, parsed: JSON.parse(sparse.text), skipPct: Number(packed >> 32n) / 10,
  thisRun: { denseTokPerSec: +free.tps.toFixed(1), sparseTokPerSec: +sparse.tps.toFixed(1), host: 'node ' + process.version },
  steps,
};
// Structural positions repeat the same legal set, so sets are stored once and steps point at them.
const sets = [], seen = new Map();
result.steps = steps.map(({ ids, ...s }) => {
  const key = ids.join();
  if (!seen.has(key)) {
    seen.set(key, sets.length);
    const blank = ids.filter((i) => vocab[i]?.every((b) => b === 32 || b === 9 || b === 10 || b === 13)).length;
    sets.push({ ids, blank, names: ids.length <= 24 ? ids.map((i) => (vocab[i] ? dec.decode(Uint8Array.from(vocab[i])) : '')) : undefined });
  }
  return { ...s, set: seen.get(key) };
});
writeFileSync(out, JSON.stringify({ ...result, sets }));
console.log(steps.map((s) => `${JSON.stringify(s.text)}:${s.allowed}`).join(' '));
console.log(result.output, result.skipPct + '% skipped', result.thisRun, `| all ${steps.length} counts match the engine`);
