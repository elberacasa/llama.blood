// Reads a byte-level BPE vocabulary (GPT-2 alphabet) out of a GGUF header as raw token bytes.
import { openSync, readSync, fstatSync, closeSync } from 'node:fs';

const alphabet = new Map();
{ let n = 256; for (let b = 0; b < 256; b++) alphabet.set(String.fromCodePoint((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : n++), b); }

export function readVocab(path) {
  const fd = openSync(path), b = Buffer.alloc(Math.min(fstatSync(fd).size, 16 << 20));
  readSync(fd, b, 0, b.length, 0); closeSync(fd);
  let o = 8;
  const u32 = () => b.readUInt32LE((o += 4) - 4), u64 = () => Number(b.readBigUInt64LE((o += 8) - 8));
  const str = () => { const n = u64(); return b.toString('utf8', o, (o += n)); };
  const size = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
  const num = (t) => { const at = o; o += size[t]; return size[t] === 4 ? b.readInt32LE(at) : size[t] === 1 ? b[at] : 0; };
  const read = (t) => (t === 8 ? str() : t === 9 ? (() => { const et = u32(), n = u64(); return Array.from({ length: n }, () => read(et)); })() : num(t));
  u64(); const kv = {};
  for (let i = u64(); i > 0; i--) { const k = str(); kv[k] = read(u32()); }
  const pieces = kv['tokenizer.ggml.tokens'], types = kv['tokenizer.ggml.token_type'] ?? [];
  const vocab = pieces.map((p, i) => ((types[i] ?? 1) !== 1 ? null : Uint8Array.from([...p].flatMap((c) => (alphabet.has(c) ? [alphabet.get(c)] : [...Buffer.from(c)])))));
  const stopNames = new Set(['<|im_end|>', '<|endoftext|>', '<|eot_id|>', '<|end_of_text|>', '</s>']);
  const stops = new Set([kv['tokenizer.ggml.eos_token_id'], ...pieces.flatMap((p, i) => (stopNames.has(p) ? [i] : []))].filter((x) => x !== undefined));
  return { vocab, stops, pieces };
}
