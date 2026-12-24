#!/usr/bin/env node
// Freestanding WebAssembly verification suite for `web/llama.wasm` in Node/V8.
//
// Verifies:
//   1. Zero host imports (`WebAssembly.Module.imports(mod).length === 0`)
//   2. Complete C ABI export set (including streaming `ll_buf_*` / `ll_load_buf`) and `ll_abi_version() === 1`
//   3. Invalid-handle safety (no traps)
//   4. Live synthetic GGUF v3 loading (`ll_load`) + `ll_model_info` JSON inspection
//   5. Zero-copy chunked streaming GGUF load (`ll_buf_new` -> `ll_buf_append` -> `ll_load_buf`) & `ll_buf_free`
//   6. Live JSON Schema constrained decoding in V8 (`ll_set_constraint` + `ll_prefill_text` + `ll_step`)
//   7. Deterministic replay after `ll_reset` (and parity between `ll_load` and `ll_load_buf`)
//   8. Live Regex constrained decoding (`kind = 2`)
//   9. Chat template prefill (`ll_prefill_chat`), KV pos tracking (`ll_pos`), and `ll_free` lifecycle.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const HERE = dirname(fileURLToPath(import.meta.url));
const WASM_PATH = join(HERE, 'llama.wasm');

const encoder = new TextEncoder();
const decoder = new TextDecoder();

// ── Synthetic GGUF v3 builder (mirrors core/engine_tests.blood::build_json_vocab_gguf) ──────
class ByteWriter {
  constructor() {
    this.chunks = [];
    this.length = 0;
  }
  pushU8(v) {
    const b = new Uint8Array(1);
    b[0] = v & 0xff;
    this.chunks.push(b);
    this.length += 1;
  }
  pushU32(v) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setUint32(0, v >>> 0, true);
    this.chunks.push(b);
    this.length += 4;
  }
  pushF32(v) {
    const b = new Uint8Array(4);
    new DataView(b.buffer).setFloat32(0, v, true);
    this.chunks.push(b);
    this.length += 4;
  }
  pushU64(v) {
    const b = new Uint8Array(8);
    new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
    this.chunks.push(b);
    this.length += 8;
  }
  pushBytes(bytes) {
    this.chunks.push(bytes);
    this.length += bytes.length;
  }
  pushStr(s) {
    const b = encoder.encode(s);
    this.pushU64(b.length);
    this.pushBytes(b);
  }
  pushKvStr(k, v) {
    this.pushStr(k);
    this.pushU32(8); // GGUF_TYPE_STRING
    this.pushStr(v);
  }
  pushKvU32(k, v) {
    this.pushStr(k);
    this.pushU32(4); // GGUF_TYPE_UINT32
    this.pushU32(v);
  }
  pushKvF32(k, v) {
    this.pushStr(k);
    this.pushU32(6); // GGUF_TYPE_FLOAT32
    this.pushF32(v);
  }
  pushKvBool(k, v) {
    this.pushStr(k);
    this.pushU32(7); // GGUF_TYPE_BOOL
    this.pushU8(v ? 1 : 0);
  }
  padTo(align) {
    while (this.length % align !== 0) this.pushU8(0);
  }
  finish() {
    const out = new Uint8Array(this.length);
    let off = 0;
    for (const c of this.chunks) {
      out.set(c, off);
      off += c.length;
    }
    return out;
  }
}

function makeSplitMixRng(seed) {
  let state = BigInt.asUintN(64, BigInt(seed) + 0x9e3779b97f4a7c15n);
  return () => {
    state = BigInt.asUintN(64, state + 0x9e3779b97f4a7c15n);
    let z = state;
    z = BigInt.asUintN(64, (z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n);
    z = BigInt.asUintN(64, (z ^ (z >> 27n)) * 0x94d049bb133111ebn);
    z = BigInt.asUintN(64, z ^ (z >> 31n));
    return Number(z >> 40n) / 16777216.0;
  };
}

function buildSyntheticGguf(nEmbd = 32, nLayers = 1, maxSeq = 64) {
  const tokens = [
    '<|endoftext|>', '{', '}', '"', ':', ',', 'ok', 'true',
    'false', 'age', '42', ' ', 'hello', 'world', 'bad', '!',
  ];
  const nVocab = tokens.length;
  const nHeads = 4;
  const nKvHeads = 2;
  const headDim = nEmbd / nHeads;
  const kvDim = nKvHeads * headDim;
  const nFf = nEmbd * 2;

  const w = new ByteWriter();
  w.pushU32(0x46554747); // "GGUF" LE
  w.pushU32(3);          // version 3

  const tensorCount = 2 + nLayers * 9;
  const kvCount = 15;
  w.pushU64(tensorCount);
  w.pushU64(kvCount);

  w.pushKvStr('general.architecture', 'llama');
  w.pushKvStr('general.name', 'synthetic-wasm-test');
  w.pushKvU32('llama.block_count', nLayers);
  w.pushKvU32('llama.embedding_length', nEmbd);
  w.pushKvU32('llama.attention.head_count', nHeads);
  w.pushKvU32('llama.attention.head_count_kv', nKvHeads);
  w.pushKvU32('llama.feed_forward_length', nFf);
  w.pushKvU32('llama.context_length', maxSeq);
  w.pushKvF32('llama.rope.freq_base', 10000.0);
  w.pushKvF32('llama.attention.layer_norm_rms_epsilon', 1e-5);
  w.pushKvStr('tokenizer.ggml.model', 'gpt2');
  w.pushKvU32('tokenizer.ggml.bos_token_id', 0);
  w.pushKvU32('tokenizer.ggml.eos_token_id', 0);
  w.pushKvBool('tokenizer.ggml.add_bos_token', false);

  // tokenizer.ggml.tokens (Array of Strings)
  w.pushStr('tokenizer.ggml.tokens');
  w.pushU32(9); // Array
  w.pushU32(8); // String
  w.pushU64(nVocab);
  for (const t of tokens) w.pushStr(t);

  const tensors = [
    { name: 'token_embd.weight', d0: nEmbd, d1: nVocab, ndims: 2 },
    { name: 'output_norm.weight', d0: nEmbd, d1: 1, ndims: 1 },
  ];
  for (let l = 0; l < nLayers; l++) {
    tensors.push(
      { name: `blk.${l}.attn_norm.weight`, d0: nEmbd, d1: 1, ndims: 1 },
      { name: `blk.${l}.attn_q.weight`, d0: nEmbd, d1: nEmbd, ndims: 2 },
      { name: `blk.${l}.attn_k.weight`, d0: nEmbd, d1: kvDim, ndims: 2 },
      { name: `blk.${l}.attn_v.weight`, d0: nEmbd, d1: kvDim, ndims: 2 },
      { name: `blk.${l}.attn_output.weight`, d0: nEmbd, d1: nEmbd, ndims: 2 },
      { name: `blk.${l}.ffn_norm.weight`, d0: nEmbd, d1: 1, ndims: 1 },
      { name: `blk.${l}.ffn_gate.weight`, d0: nEmbd, d1: nFf, ndims: 2 },
      { name: `blk.${l}.ffn_up.weight`, d0: nEmbd, d1: nFf, ndims: 2 },
      { name: `blk.${l}.ffn_down.weight`, d0: nFf, d1: nEmbd, ndims: 2 },
    );
  }

  let relOff = 0;
  for (const t of tensors) {
    t.offset = relOff;
    w.pushStr(t.name);
    w.pushU32(t.ndims);
    w.pushU64(t.d0);
    if (t.ndims === 2) w.pushU64(t.d1);
    w.pushU32(0); // GGML_TYPE_F32
    w.pushU64(t.offset);
    const bytes = t.d0 * t.d1 * 4;
    relOff = Math.ceil((relOff + bytes) / 32) * 32;
  }

  w.padTo(32);
  const dataStart = w.length;
  const nextF32 = makeSplitMixRng(1337);
  for (const t of tensors) {
    while (w.length - dataStart < t.offset) w.pushU8(0);
    const elems = t.d0 * t.d1;
    const isNorm = t.ndims === 1;
    for (let i = 0; i < elems; i++) {
      w.pushF32(isNorm ? 1.0 : (nextF32() - 0.5) * 0.2);
    }
  }
  return w.finish();
}

// ── WASM Helper ──────────────────────────────────────────────────────────────────────────────
function createHelper(ex) {
  const alloc = (len, align = 16) => {
    const p = ex.blood_alloc(len, align) >>> 0;
    assert(p > 0, `blood_alloc(${len}, ${align}) failed`);
    return p;
  };
  const free = (ptr, len) => {
    if (ptr > 0 && len > 0) ex.blood_free(ptr, len);
  };
  const withBytes = (bytes, fn) => {
    if (bytes.length === 0) return fn(0, 0);
    const ptr = alloc(bytes.length, 16);
    new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
    try {
      return fn(ptr, bytes.length);
    } finally {
      free(ptr, bytes.length);
    }
  };
  const withStr = (s, fn) => withBytes(encoder.encode(s), fn);
  const readUtf8 = (ptr, len) => decoder.decode(new Uint8Array(ex.memory.buffer, ptr, len));
  return { alloc, free, withBytes, withStr, readUtf8 };
}

// ── Execute Suite ────────────────────────────────────────────────────────────────────────────
const wasmBytes = readFileSync(WASM_PATH);
assert(WebAssembly.validate(wasmBytes), 'WebAssembly.validate failed');

const mod = new WebAssembly.Module(wasmBytes);
const imports = WebAssembly.Module.imports(mod);
assert.equal(imports.length, 0, `Expected 0 host imports, got: ${JSON.stringify(imports)}`);

const exports = WebAssembly.Module.exports(mod);
const exportNames = exports.map((e) => e.name);
const requiredExports = [
  'memory', 'blood_alloc', 'blood_free', 'll_abi_version', 'll_load', 'll_free',
  'll_buf_new', 'll_buf_append', 'll_load_buf', 'll_buf_free',
  'll_model_info', 'll_set_sampler', 'll_set_constraint', 'll_reset',
  'll_prefill_text', 'll_prefill_chat', 'll_step', 'll_pos', 'll_sparse_stats', 'll_root',
];
for (const req of requiredExports) {
  assert(exportNames.includes(req), `Missing required export: ${req}`);
}

const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports;
const w = createHelper(ex);

// 1. ABI version & invalid handle checks
assert.equal(ex.ll_abi_version(), 1);
assert.equal(ex.ll_pos(0n), -4);
assert.equal(BigInt.asUintN(64, ex.ll_sparse_stats(0n)), 0n);
assert.equal(ex.ll_reset(0n, 1n), -4);
assert.equal(ex.ll_buf_append(0n, 0, 0), -4);
assert.equal(BigInt.asUintN(64, ex.ll_load_buf(0n, 64, 42n)), 0n);
ex.ll_buf_free(0n);
ex.ll_free(0n);

// 2. Load synthetic GGUF
const ggufBytes = buildSyntheticGguf(32, 1, 64);
const handle = w.withBytes(ggufBytes, (ptr, len) => BigInt.asUintN(64, ex.ll_load(ptr, len, 64, 42n)));
assert(handle !== 0n, 'll_load returned null handle for valid synthetic GGUF');

// 3. Model info JSON
const outCap = 4096;
const outPtr = w.alloc(outCap, 16);
const infoLen = ex.ll_model_info(handle, outPtr, outCap);
assert(infoLen > 0, `ll_model_info failed: ${infoLen}`);
const info = JSON.parse(w.readUtf8(outPtr, infoLen));
assert.equal(info.name, 'synthetic-wasm-test');
assert.equal(info.arch, 'llama');
assert.equal(info.layers, 1);
assert.equal(info.embd, 32);
assert.equal(info.heads, 4);
assert.equal(info.kv_heads, 2);
assert.equal(info.vocab, 16);
assert.equal(info.ctx, 64);
assert.equal(info.chat_format, 'raw');

// 4. Configure sampler + JSON Schema constraint
assert.equal(ex.ll_set_sampler(handle, 0.8, 16, 1.0, 0.0, 2.0, 7n), 0);
const schema = JSON.stringify({
  type: 'object',
  properties: {
    ok: { type: 'boolean' },
    age: { type: 'integer' },
  },
  required: ['ok', 'age'],
  additionalProperties: false,
});
assert.equal(w.withStr(schema, (p, l) => ex.ll_set_constraint(handle, 1, p, l)), 0);

// 5. Prefill + streaming JSON-Schema constrained generation in V8
function runGeneration(prompt) {
  const nPrompt = w.withStr(prompt, (p, l) => ex.ll_prefill_text(handle, p, l));
  assert(nPrompt > 0, `ll_prefill_text failed: ${nPrompt}`);
  let text = '';
  let stopCode = 0;
  for (let i = 0; i < 64; i++) {
    const n = ex.ll_step(handle, outPtr, outCap);
    if (n < 0) {
      stopCode = n;
      break;
    }
    text += w.readUtf8(outPtr, n);
  }
  return { nPrompt, text, stopCode };
}

const run1 = runGeneration('hello world');
assert.equal(run1.stopCode, -2, `Expected GrammarTerminated (-2), got ${run1.stopCode}`);
const parsed1 = JSON.parse(run1.text);
assert.equal(typeof parsed1.ok, 'boolean');
assert(Number.isInteger(parsed1.age), `Expected integer age, got ${parsed1.age}`);
assert.deepEqual(Object.keys(parsed1).sort(), ['age', 'ok']);
assert(ex.ll_pos(handle) >= run1.nPrompt);
const sparsePacked = BigInt.asUintN(64, ex.ll_sparse_stats(handle));
const sparseSkipPct = Number(sparsePacked >> 32n) / 10;
assert(sparseSkipPct > 0, `Expected sparse lm_head skip% > 0 under JSON Schema, got ${sparseSkipPct}`);

// 6. Deterministic replay after ll_reset
assert.equal(ex.ll_reset(handle, 7n), 0);
assert.equal(ex.ll_pos(handle), 0);
const run2 = runGeneration('hello world');
assert.equal(run2.stopCode, -2);
assert.equal(run2.text, run1.text, 'Deterministic replay diverged!');

// 7. Regex constrained decoding (`kind = 2`)
assert.equal(w.withStr('(true|false)', (p, l) => ex.ll_set_constraint(handle, 2, p, l)), 0);
assert.equal(ex.ll_reset(handle, 99n), 0);
const rxRun = runGeneration('hello');
assert.equal(rxRun.stopCode, -2, `Expected GrammarTerminated (-2) for regex, got ${rxRun.stopCode}`);
assert(/^(true|false)$/.test(rxRun.text), `Regex output mismatch: ${JSON.stringify(rxRun.text)}`);

// 8. Clear constraint + ll_prefill_chat + free steps
assert.equal(ex.ll_set_constraint(handle, 0, 0, 0), 0);
assert.equal(ex.ll_reset(handle, 123n), 0);
const sysBytes = encoder.encode('Be brief.');
const usrBytes = encoder.encode('hello world');
const sysPtr = w.alloc(sysBytes.length, 16);
const usrPtr = w.alloc(usrBytes.length, 16);
new Uint8Array(ex.memory.buffer, sysPtr, sysBytes.length).set(sysBytes);
new Uint8Array(ex.memory.buffer, usrPtr, usrBytes.length).set(usrBytes);
const chatTokens = ex.ll_prefill_chat(handle, sysPtr, sysBytes.length, usrPtr, usrBytes.length);
w.free(sysPtr, sysBytes.length);
w.free(usrPtr, usrBytes.length);
assert(chatTokens > 0, `ll_prefill_chat failed: ${chatTokens}`);
let freeSteps = 0;
for (let i = 0; i < 6; i++) {
  const n = ex.ll_step(handle, outPtr, outCap);
  if (n < 0) break;
  freeSteps += 1;
}
assert(freeSteps > 0, 'Expected at least one unconstrained decode step');

// 8b. ll_prefill_chat with empty system prompt (ptr=0, len=0)
assert.equal(ex.ll_reset(handle, 123n), 0);
const usrPtr2 = w.alloc(usrBytes.length, 16);
new Uint8Array(ex.memory.buffer, usrPtr2, usrBytes.length).set(usrBytes);
const chatTokensNoSys = ex.ll_prefill_chat(handle, 0, 0, usrPtr2, usrBytes.length);
w.free(usrPtr2, usrBytes.length);
assert(chatTokensNoSys > 0, `ll_prefill_chat (no system) failed: ${chatTokensNoSys}`);

// 9. Zero-copy chunked streaming GGUF buffer lifecycle (`ll_buf_new` / `ll_buf_append` / `ll_load_buf` / `ll_buf_free`)
// 9a. Abandoned buffer must drop cleanly and reject stale reuse.
const abandonedBuf = BigInt.asUintN(64, ex.ll_buf_new(512));
assert(abandonedBuf !== 0n, 'll_buf_new returned null handle');
assert.equal(w.withBytes(ggufBytes.subarray(0, 64), (p, l) => ex.ll_buf_append(abandonedBuf, p, l)), 0);
ex.ll_buf_free(abandonedBuf);
assert.equal(ex.ll_buf_append(abandonedBuf, 0, 0), -4, 'Freed buffer handle should return ERR_HANDLE (-4)');
assert.equal(BigInt.asUintN(64, ex.ll_load_buf(abandonedBuf, 64, 42n)), 0n, 'Freed buffer handle should fail ll_load_buf');
ex.ll_buf_free(abandonedBuf); // double-free is a safe no-op

// 9b. Chunked streaming load (pre-reserved capacity + uneven chunks + empty chunk) matches `ll_load` bit-for-bit.
function streamLoadGguf(bytes, initialCap, chunkSize) {
  const bufH = BigInt.asUintN(64, ex.ll_buf_new(initialCap >>> 0));
  assert(bufH !== 0n, 'll_buf_new returned null handle');
  assert.equal(ex.ll_buf_append(bufH, 0, 0), 0, 'Empty chunk append should succeed');
  const scratchPtr = w.alloc(chunkSize, 16);
  try {
    for (let off = 0; off < bytes.length; off += chunkSize) {
      const slice = bytes.subarray(off, Math.min(bytes.length, off + chunkSize));
      new Uint8Array(ex.memory.buffer, scratchPtr, slice.length).set(slice);
      assert.equal(ex.ll_buf_append(bufH, scratchPtr, slice.length), 0);
    }
  } finally {
    w.free(scratchPtr, chunkSize);
  }
  const h = BigInt.asUintN(64, ex.ll_load_buf(bufH, 64, 42n));
  assert(h !== 0n, 'll_load_buf returned null handle for valid streamed GGUF');
  assert.equal(ex.ll_buf_append(bufH, 0, 0), -4, 'Consumed buffer handle should return ERR_HANDLE (-4)');
  return h;
}

const streamHandle = streamLoadGguf(ggufBytes, ggufBytes.length, 777);
const streamInfoLen = ex.ll_model_info(streamHandle, outPtr, outCap);
assert(streamInfoLen > 0, `ll_model_info (streamed) failed: ${streamInfoLen}`);
assert.deepEqual(JSON.parse(w.readUtf8(outPtr, streamInfoLen)), info);
assert.equal(ex.ll_set_sampler(streamHandle, 0.8, 16, 1.0, 0.0, 2.0, 7n), 0);
assert.equal(w.withStr(schema, (p, l) => ex.ll_set_constraint(streamHandle, 1, p, l)), 0);
const streamPromptN = w.withStr('hello world', (p, l) => ex.ll_prefill_text(streamHandle, p, l));
assert.equal(streamPromptN, run1.nPrompt);
let streamText = '';
let streamStop = 0;
for (let i = 0; i < 64; i++) {
  const n = ex.ll_step(streamHandle, outPtr, outCap);
  if (n < 0) {
    streamStop = n;
    break;
  }
  streamText += w.readUtf8(outPtr, n);
}
assert.equal(streamStop, -2);
assert.equal(streamText, run1.text, 'Streamed ll_load_buf output diverged from ll_load!');
ex.ll_free(streamHandle);
assert.equal(ex.ll_pos(streamHandle), -4);

// 9c. Streaming load with cap=0 (unknown Content-Length dynamic growth)
const dynHandle = streamLoadGguf(ggufBytes, 0, 512);
const dynInfoLen = ex.ll_model_info(dynHandle, outPtr, outCap);
assert(dynInfoLen > 0);
assert.deepEqual(JSON.parse(w.readUtf8(outPtr, dynInfoLen)), info);
ex.ll_free(dynHandle);

// 10. Free primary handle + verify stale handle is rejected without trapping
w.free(outPtr, outCap);
ex.ll_free(handle);
assert.equal(ex.ll_pos(handle), -4, 'Freed handle should return ERR_HANDLE (-4)');

const gzBytes = gzipSync(wasmBytes, { level: 9 }).length;
console.log('=== llama.wasm V8 Smoke Test PASSED ===');
console.log(`Raw size:     ${wasmBytes.length.toLocaleString()} bytes`);
console.log(`Gzip size:    ${gzBytes.toLocaleString()} bytes (zlib-9)`);
console.log(`Host imports: ${imports.length}`);
console.log(`Exports (${exportNames.length}): ${exportNames.join(', ')}`);
console.log(`Model info:   ${JSON.stringify(info)}`);
console.log(`JSON Schema:  ${run1.text} (deterministic replay + streamed ll_load_buf matched!)`);
console.log(`Regex output: ${rxRun.text}`);
