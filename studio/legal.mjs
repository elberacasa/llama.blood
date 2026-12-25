// Which vocabulary rows are legal right now?
//
// The wasm ABI reports only *how many* rows the grammar allowed (`ll_sparse_stats`). To draw *which*
// rows, this ports the byte automaton in core/grammar_json.blood for the subset the page uses
// (closed objects, enums, integers, booleans). It is never trusted alone: record_spin.mjs asserts
// that its count equals the engine's on every decode step.

const ws = (b) => b === 32 || b === 9 || b === 10 || b === 13;
const bytes = (s) => new TextEncoder().encode(s);

export function compile(schema) {
  if (schema.enum) return { kind: 'enum', lits: schema.enum.map((v) => bytes(JSON.stringify(v))) };
  if (schema.type === 'boolean') return { kind: 'enum', lits: [bytes('true'), bytes('false')] };
  if (schema.type === 'integer') return { kind: 'int' };
  if (schema.type === 'object') {
    const keys = Object.keys(schema.properties);
    return {
      kind: 'object',
      keys: keys.map((k) => bytes(JSON.stringify(k))),
      vals: keys.map((k) => compile(schema.properties[k])),
      need: (schema.required ?? []).reduce((m, k) => m | (1 << keys.indexOf(k)), 0),
    };
  }
  throw new Error(`legal.mjs: unsupported schema ${JSON.stringify(schema)}`);
}

export const start = (node) => [{ node, at: 'value' }];
export const finished = (st) => st.length === 0 || (st.length === 1 && canEnd(st[0]));
const canEnd = (f) => (f.at === 'int' && f.sub !== 'sign') || (f.at === 'enum' && f.live.some((l) => l.length === f.pos));

/** Feeds one byte. Returns the next stack, or null if the byte is illegal. */
export function step(st, b) {
  if (st.length === 0) return ws(b) ? st : null;
  const f = st[st.length - 1], rest = st.slice(0, -1), n = f.node;
  const put = (g) => [...rest, { ...f, ...g }];
  switch (f.at) {
    case 'value':
      if (ws(b)) return st;
      if (n.kind === 'object') return b === 123 ? put({ at: 'open', seen: 0 }) : null;
      if (n.kind === 'int') return b === 45 ? put({ at: 'int', sub: 'sign' }) : b === 48 ? put({ at: 'int', sub: 'zero' }) : b >= 49 && b <= 57 ? put({ at: 'int', sub: 'dig' }) : null;
      return literal({ ...f, at: 'enum', live: n.lits, pos: 0 }, rest, b);
    case 'enum': return literal(f, rest, b);
    case 'int':
      if (f.sub === 'sign') return b === 48 ? put({ sub: 'zero' }) : b >= 49 && b <= 57 ? put({ sub: 'dig' }) : null;
      if (f.sub === 'dig' && b >= 48 && b <= 57) return st;
      return step(rest, b);
    case 'open':
    case 'key?':
      if (ws(b)) return st;
      if (b === 125 && f.at === 'open') return (f.seen & n.need) === n.need ? rest : null;
      if (b !== 34) return null;
      { const live = n.keys.map((_, i) => i).filter((i) => !(f.seen & (1 << i))); return live.length ? put({ at: 'key', live, pos: 1 }) : null; }
    case 'key': {
      const live = f.live.filter((i) => n.keys[i][f.pos] === b);
      if (!live.length) return null;
      const hit = live.find((i) => n.keys[i].length === f.pos + 1);
      return hit === undefined ? put({ live, pos: f.pos + 1 }) : put({ at: 'colon', key: hit, seen: f.seen | (1 << hit) });
    }
    case 'colon':
      if (ws(b)) return st;
      return b === 58 ? [...rest, { ...f, at: 'after' }, { node: n.vals[f.key], at: 'value' }] : null;
    case 'after':
      if (ws(b)) return st;
      if (b === 125) return (f.seen & n.need) === n.need ? rest : null;
      return b === 44 && n.keys.some((_, i) => !(f.seen & (1 << i))) ? put({ at: 'key?' }) : null;
  }
  return null;
}

function literal(f, rest, b) {
  const live = f.live.filter((l) => l[f.pos] === b);
  if (!live.length) return f.pos > 0 && f.live.some((l) => l.length === f.pos) ? step(rest, b) : null;
  return live.some((l) => l.length > f.pos + 1) ? [...rest, { ...f, at: 'enum', live, pos: f.pos + 1 }] : rest;
}

export const feed = (st, bs) => { for (const b of bs) { st = step(st, b); if (!st) return null; } return st; };

/** Every legal token id for state `st`. `vocab` is an array of byte arrays (null = special). */
export function legal(st, vocab, stops) {
  const ok = Array.from({ length: 256 }, (_, b) => step(st, b) !== null), out = [];
  for (let id = 0; id < vocab.length; id++) {
    if (stops.has(id)) { if (finished(st)) out.push(id); continue; }
    const t = vocab[id];
    if (t && t.length && ok[t[0]] && (t.length === 1 || feed(st, t))) out.push(id);
  }
  return out;
}
