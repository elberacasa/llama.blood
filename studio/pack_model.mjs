#!/usr/bin/env node
// Repacks Karpathy's stories260K (MIT, TinyStories) into the GGUF the page runs on load.
//
//   node studio/pack_model.mjs <stories260K.gguf> web/data/stories260k.gguf
//
// Source: huggingface.co/ggml-org/models -> tinyllamas/stories260K.gguf (F32, 1.1 MB).
// Changes: drops the duplicate `output.weight` (tied to `token_embd`), stores 64-wide matrices as
// Q8_0 and the 172-wide ones as F16, and marks <s> as the stop token, which is where llama2.c stops.
import { readFileSync, writeFileSync } from 'node:fs';

const [src, dst] = process.argv.slice(2);
if (!src || !dst) throw new Error('usage: pack_model.mjs <in.gguf> <out.gguf>');
const b = readFileSync(src);
const d = new DataView(b.buffer, b.byteOffset, b.length);
let o = 8;
const u32 = () => ((o += 4), d.getUint32(o - 4, true));
const u64 = () => ((o += 8), Number(d.getBigUint64(o - 8, true)));
const str = () => { const n = u64(); o += n; return b.toString('utf8', o - n, o); };
const scalar = (t) => {
  if (t === 4) return u32();
  if (t === 5) return (o += 4), d.getInt32(o - 4, true);
  if (t === 6) return (o += 4), d.getFloat32(o - 4, true);
  if (t === 8) return str();
  throw new Error(`gguf value type ${t}`);
};
const nTensors = u64(), nKv = u64(), kv = new Map(), tensors = [];
for (let i = 0; i < nKv; i++) {
  const key = str(), t = u32();
  if (t === 9) { const et = u32(), n = u64(); kv.set(key, { t, et, v: Array.from({ length: n }, () => scalar(et)) }); }
  else kv.set(key, { t, v: scalar(t) });
}
for (let i = 0; i < nTensors; i++) {
  const name = str(), dims = Array.from({ length: u32() }, u64), type = u32(), off = u64();
  if (type !== 0) throw new Error(`${name}: expected F32`);
  tensors.push({ name, dims, off });
}
const base = Math.ceil(o / 32) * 32;
const f32 = (t) => new Float32Array(b.buffer.slice(b.byteOffset + base + t.off, b.byteOffset + base + t.off + 4 * t.dims.reduce((x, y) => x * y, 1)));

const half = (x) => { // f32 -> f16, round to nearest
  const f = new Float32Array([x]), i = new Uint32Array(f.buffer)[0];
  const s = (i >>> 16) & 0x8000, e = ((i >>> 23) & 255) - 112, m = i & 0x7fffff;
  if (e <= 0) return e < -10 ? s : s | (((m | 0x800000) + (1 << (13 - e))) >> (14 - e));
  return s | (((e << 10) | (m >> 13)) + ((m >> 12) & 1));
};
const toF16 = (x) => { const u = new Uint16Array(x.length); x.forEach((v, i) => (u[i] = half(v))); return new Uint8Array(u.buffer); };
const toF32 = (x) => new Uint8Array(x.buffer);
const toQ8 = (x) => { // Q8_0: f16 scale + 32 x i8
  const out = new Uint8Array((x.length / 32) * 34), v = new DataView(out.buffer);
  for (let k = 0; k * 32 < x.length; k++) {
    const row = x.subarray(k * 32, k * 32 + 32), scale = Math.max(...row.map(Math.abs)) / 127;
    v.setUint16(k * 34, half(scale), true);
    row.forEach((q, i) => v.setInt8(k * 34 + 2 + i, scale ? Math.round(q / scale) : 0));
  }
  return out;
};

kv.get('general.name').v = 'stories260K';
kv.get('tokenizer.ggml.eos_token_id').v = kv.get('tokenizer.ggml.bos_token_id').v;
for (const k of ['tokenizer.ggml.seperator_token_id', 'tokenizer.ggml.padding_token_id']) kv.delete(k);

const same = (x, y) => x.length === y.length && x.every((v, i) => v === y[i]);
const embd = tensors.find((t) => t.name === 'token_embd.weight'), out = tensors.find((t) => t.name === 'output.weight');
if (!same(f32(embd), f32(out))) throw new Error('output.weight is not tied');
const packed = tensors.filter((t) => t !== out).map((t) => {
  const x = f32(t);
  if (t.dims.length === 1) return { ...t, type: 0, bytes: toF32(x) };
  return t.dims[0] % 32 === 0 ? { ...t, type: 8, bytes: toQ8(x) } : { ...t, type: 1, bytes: toF16(x) };
});

const parts = []; let len = 0;
const put = (u) => { parts.push(u); len += u.length; };
const n = (size, fn) => (v) => { const x = new DataView(new ArrayBuffer(size)); fn(x, v); put(new Uint8Array(x.buffer)); };
const w32 = n(4, (x, v) => x.setUint32(0, v, true)), wi32 = n(4, (x, v) => x.setInt32(0, v, true)), wf32 = n(4, (x, v) => x.setFloat32(0, v, true)), w64 = n(8, (x, v) => x.setBigUint64(0, BigInt(v), true));
const wstr = (s) => { const u = new TextEncoder().encode(s); w64(u.length); put(u); };
const wval = (t, v) => ({ 4: w32, 5: wi32, 6: wf32, 8: wstr })[t](v);
const pad = () => { if (len % 32) put(new Uint8Array(32 - (len % 32))); };
put(new TextEncoder().encode('GGUF')); w32(3); w64(packed.length); w64(kv.size);
for (const [key, e] of kv) { wstr(key); w32(e.t); if (e.t === 9) { w32(e.et); w64(e.v.length); e.v.forEach((v) => wval(e.et, v)); } else wval(e.t, e.v); }
let rel = 0;
for (const t of packed) { wstr(t.name); w32(t.dims.length); t.dims.forEach(w64); w32(t.type); w64(rel); rel = Math.ceil((rel + t.bytes.length) / 32) * 32; }
pad();
for (const t of packed) { put(t.bytes); pad(); }
writeFileSync(dst, Buffer.concat(parts));
console.log(`${dst}: ${len.toLocaleString()} bytes, ${packed.length} tensors`);
