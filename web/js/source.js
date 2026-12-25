// core/transformer.blood, whole, with a token going round the heart as you read.
import { $, calm, loop, watch } from './lib.js';

// Each organ starts at the line containing its marker and runs to the next one.
const ORGANS = [
  ['///', 'Zero heap allocations, promised in the first line and enforced by a test.', null],
  ['pub enum ForwardMode', 'Three ways to run it. Prompt tokens only need remembering, so they skip the last step.', null],
  ['pub fn forward_token', 'One function, one token in. It asks for Compute and nothing else: no threads, no clock, no files.', null],
  ['// 1. Token embedding', 'A token is a number. Look up its row and unpack it into s.x. That vector is the blood.', 'x'],
  ['let rope_half', 'The angles for this position, worked out once at start-up.', 'x'],
  ['// 2. Transformer blocks', 'Now the heartbeat. Everything below happens once per layer.', 'x'],
  ['// 2a.', 'Normalise, then ask three things in one pass: what am I looking for, what do I hold, what would I say.', 'qkv'],
  ['// Optional per-head', 'Qwen3 wants one more norm here. A few optional fields cover every family it runs.', 'qkv'],
  ['// 2b.', 'Turn each query and key by an angle that depends on its place. This is how word order gets in.', 'rope'],
  ['// 2c.', 'File the key and value away as half-floats. Nobody computes them again.', 'kv'],
  ['// 2d.', 'Every head looks back over the whole conversation in one streaming pass. No score matrix, so nothing to allocate.', 'attn'],
  ['// 2e.', 'Project it back and add it to s.x. That is the first half of the beat.', 'out'],
  ['// 2f.', 'The second half: widen, gate, narrow, add. Then round again.', 'ffn'],
  ['// 3.', 'One last norm, then score the vocabulary. Under a schema it stops a step early and scores only the legal rows.', 'head'],
];
const KEY = /\b(pub|priv|fn|let|mut|for|in|if|is|else|enum|namespace|needs|fails|fail|return|struct|match)\b/;
const esc = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
function ink(line) {
  const cut = line.search(/\/\//);
  const code = cut < 0 ? line : line.slice(0, cut), note = cut < 0 ? '' : line.slice(cut);
  return esc(code).replace(/\bCompute\b|\b(?:pub|priv|fn|let|mut|for|in|if|is|else|enum|namespace|needs|fails|fail|return)\b|\b\d[\d_.]*\b|\b[A-Z]\w*/g, (w) => (w === 'Compute' ? `<span class="e">${w}</span>` : KEY.test(w) ? `<span class="k">${w}</span>` : /^\d/.test(w) ? `<span class="n">${w}</span>` : `<span class="t">${w}</span>`))
    + (note ? `<span class="c">${esc(note)}</span>` : '');
}

export function source() {
  const code = $('code'), section = $('source'), organ = $('organ'), heart = $('heart');
  let rows = [], span = [], cur = -1;

  // A figure of eight, like the real circulation: attention on the left, feed-forward on the right.
  const NODES = { x: [210, 34, 'embed'], qkv: [112, 82, 'norm, qkv'], rope: [42, 138, 'rope'], kv: [42, 206, 'kv cache'], attn: [112, 262, 'attention'], out: [210, 172, 'add'], ffn: [366, 172, 'swiglu'], head: [210, 312, 'lm_head'] };
  const LOOP = 'M210 110C190 70 60 60 42 130C28 200 40 262 112 262C190 262 180 210 210 172C240 120 350 80 366 172C350 262 240 226 210 172';
  heart.innerHTML = `<g fill="none" stroke-linecap="round"><path d="M210 34V312" stroke="#6b0b20" stroke-width="5"/><path d="${LOOP}" stroke="#d8102f" stroke-width="11"/><path id="hp" d="M210 34V110${LOOP.slice(8)}V312" stroke="none"/></g>`
    + Object.entries(NODES).map(([k, [x, y, name]]) => `<g data-k="${k}"><circle cx="${x}" cy="${y}" r="9" fill="#3b0411" stroke="#ffe6e9" stroke-width="2.5"/><text x="${x + ({ ffn: -17, qkv: 0, attn: 0 }[k] ?? 17)}" y="${y + ({ qkv: -17, attn: 30 }[k] ?? 5)}" text-anchor="${{ ffn: 'end', qkv: 'middle', attn: 'middle' }[k] ?? 'start'}">${name}</text></g>`).join('')
    + '<circle id="cell" r="6.5" fill="#fff"/>';
  const path = heart.querySelector('#hp'), cell = heart.querySelector('#cell'), len = path.getTotalLength();

  async function load() {
    if (rows.length) return;
    const lines = (await (await fetch('./data/transformer.blood.txt')).text()).replace(/\n$/, '').split('\n');
    code.innerHTML = lines.map((l, i) => `<span class="l" data-n="${i + 1}">${ink(l) || ' '}</span>`).join('');
    rows = [...code.children];
    span = ORGANS.map(([m]) => lines.findIndex((l) => l.includes(m)));
    follow();
  }
  function follow() {
    if (!rows.length) return;
    const top = code.getBoundingClientRect().top + 14, h = rows[0].offsetHeight, at = Math.min(rows.length - 1, Math.max(0, Math.floor((innerHeight * 0.46 - top) / h)));
    $('read-n').textContent = at + 1;
    let k = 0; span.forEach((s, i) => { if (s <= at) k = i; });
    if (k === cur) return; cur = k;
    const end = span[k + 1] ?? rows.length;
    rows.forEach((el, i) => el.classList.toggle('on', i >= span[k] && i < end && k > 2));
    organ.textContent = ORGANS[k][1];
    for (const g of heart.querySelectorAll('g[data-k]')) g.classList.toggle('lit', g.dataset.k === ORGANS[k][2]);
  }
  watch(section, (on) => { if (on) load(); }, '900px');
  addEventListener('scroll', follow, { passive: true }); addEventListener('resize', follow);
  let s = 0;
  if (calm.matches) { const p = path.getPointAtLength(len * 0.3); cell.setAttribute('cx', p.x); cell.setAttribute('cy', p.y); } else loop(heart, (dt) => { s = (s + dt * 210) % len; const p = path.getPointAtLength(s); cell.setAttribute('cx', p.x); cell.setAttribute('cy', p.y); });
}
