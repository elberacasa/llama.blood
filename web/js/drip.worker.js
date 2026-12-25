// The page's own model: stories260K in llama.wasm. This is all the glue there is.

const enc = new TextEncoder(), dec = new TextDecoder();
let ex, handle, out;

const lend = (bytes, fn) => {
  const p = ex.blood_alloc(bytes.length, 16) >>> 0;
  new Uint8Array(ex.memory.buffer, p, bytes.length).set(bytes);
  try { return fn(p, bytes.length); } finally { ex.blood_free(p, bytes.length); }
};

async function boot() {
  const [wasm, gguf] = await Promise.all(['../llama.wasm', '../data/stories260k.gguf'].map(async (u) => {
    const r = await fetch(new URL(u, import.meta.url));
    if (!r.ok) throw new Error(`${u}: HTTP ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  }));
  const t0 = performance.now();
  const mod = await WebAssembly.compile(wasm);
  const imports = WebAssembly.Module.imports(mod).length;
  ex = new WebAssembly.Instance(mod, {}).exports; // {} is the whole host
  const t1 = performance.now();
  handle = BigInt.asUintN(64, lend(gguf, (p, n) => ex.ll_load(p, n, 512, 1n)));
  if (!handle) throw new Error('the page model failed to load');
  out = ex.blood_alloc(8192, 16) >>> 0;
  postMessage({ type: 'ready', imports, wasmBytes: wasm.length, modelBytes: gguf.length, compileMs: t1 - t0, loadMs: performance.now() - t1 });
}

function story({ id, prompt, seed, max = 320 }) {
  ex.ll_reset(handle, BigInt(seed));
  ex.ll_set_sampler(handle, 0.75, 40, 0.9, 0.05, 1.1, BigInt(seed));
  const read = lend(enc.encode(prompt), (p, n) => ex.ll_prefill_text(handle, p, n));
  if (read < 0) return postMessage({ type: 'story', id, tokens: [], ms: 0, grew: 0 });
  const tokens = [], before = ex.memory.buffer.byteLength, t0 = performance.now();
  while (tokens.length < max) {
    const n = ex.ll_step(handle, out, 8192);
    if (n < 0) break;
    tokens.push(dec.decode(new Uint8Array(ex.memory.buffer, out, n)));
  }
  postMessage({ type: 'story', id, tokens, ms: performance.now() - t0, grew: ex.memory.buffer.byteLength - before, memory: before });
}

onmessage = ({ data }) => (data.type === 'boot' ? boot().catch((e) => postMessage({ type: 'fail', message: e.message })) : story(data));
