// The playground. All inference goes through web/worker.js, whose message contract is unchanged.
import { $, INK, clamp, fit, loop, paintRange, tabs, watch } from './lib.js';
import { sound } from './sound.js';

const HF = 'https://huggingface.co/';
const BAGS = [
  { id: 'page', name: 'stories 260K', type: 'Q8_0', size: 'came with the page', local: './data/stories260k.gguf', file: 'stories260k.gguf' },
  { id: 's4', name: 'SmolLM2 135M', type: 'Q4_K_M', size: '105 MB, quickest', url: `${HF}bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf` },
  { id: 's8', name: 'SmolLM2 135M', type: 'Q8_0', size: '145 MB', url: `${HF}bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf` },
  { id: 'q2', name: 'Qwen2.5 0.5B', type: 'Q4_K_M', size: '379 MB, best at JSON', url: `${HF}Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf` },
  { id: 'q3', name: 'Qwen3 0.6B', type: 'Q8_0', size: '610 MB, thinks first', url: `${HF}Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf` },
  { id: 'own', name: 'your own', type: '.gguf', size: 'choose or drop a file' },
];
const obj = (properties) => JSON.stringify({ type: 'object', properties, required: Object.keys(properties), additionalProperties: false }, null, 2);
const JSONS = {
  person: { name: 'person', spec: obj({ name: { type: 'string' }, age: { type: 'integer' }, city: { type: 'string' }, occupation: { type: 'string' } }), prompt: 'Ada Lovelace is 36 years old, works as a mathematician, and lives in London.' },
  tool: { name: 'tool call', spec: JSON.stringify({ type: 'object', properties: { tool: { enum: ['get_weather', 'search_docs', 'run_sql'] }, arguments: { type: 'object', properties: { query: { type: 'string' }, limit: { type: 'integer' } }, required: ['query'], additionalProperties: false }, urgent: { type: 'boolean' } }, required: ['tool', 'arguments', 'urgent'], additionalProperties: false }, null, 2), prompt: 'Check the current weather in Tokyo, limit 1 result, not urgent.' },
  sentiment: { name: 'sentiment', spec: obj({ sentiment: { enum: ['positive', 'neutral', 'negative'] }, confidence: { type: 'number' }, summary: { type: 'string' } }), prompt: 'The new release is fast and stable, but the docs are thin.' },
};
const REGEXES = {
  yesno: { name: 'yes or no', spec: '(yes|no)', prompt: 'Is Paris the capital of France? Answer yes or no.' },
  date: { name: 'date', spec: '(19|20)[0-9]{2}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])', prompt: 'What date did Apollo 11 land on the Moon? Reply with YYYY-MM-DD.' },
  semver: { name: 'version', spec: '[0-9]+\\.[0-9]+\\.[0-9]+', prompt: 'Suggest a semantic version number for a first stable release.' },
  // Compact JSON as a pattern. The page model is too small to stop adding legal whitespace.
  card: { name: 'story card', spec: '\\{"hero": "(llama|dog|bird)", "mood": "(happy|sad|brave)", "has_ball": (true|false)\\}', prompt: 'Once upon a time, there was a llama named Rosa. She was very happy.' },
  hex: { name: 'hex colour', spec: '#[0-9a-f]{6}', prompt: 'Give a crimson red CSS hex color code.' },
};
const DIALS = [
  ['temp', 'temperature', 0, 2, 0.05, 0.7, (v) => (v === 0 ? 'greedy' : v.toFixed(2))],
  ['topK', 'top-k', 1, 100, 1, 40, (v) => v.toFixed(0)],
  ['topP', 'top-p', 0.1, 1, 0.05, 0.9, (v) => v.toFixed(2)],
  ['minP', 'min-p', 0, 0.5, 0.01, 0.05, (v) => v.toFixed(2)],
  ['repeatPenalty', 'repeat penalty', 1, 1.5, 0.05, 1.1, (v) => v.toFixed(2)],
  ['maxTokens', 'most tokens', 32, 1024, 32, 256, (v) => v.toFixed(0)],
];
const SYSTEM = $('system').value;
const STARTERS = {
  raw: [['Once upon a time, there was a llama named Rosa.', 'free', '', 'a story'], ['Tim found a red balloon in the park.', 'free', '', 'another story'], [REGEXES.card.prompt, 'regex', 'card', 'as valid JSON']],
  chat: [['Explain how WebAssembly SIMD speeds up quantized matrix multiplication in three concise bullet points.', 'free', '', 'free text'], [JSONS.person.prompt, 'json', 'person', 'as valid JSON'], [JSONS.tool.prompt, 'json', 'tool', 'as a tool call']],
};
const STOPS = { eos: 'finished', grammar: 'grammar complete', stopped: 'stopped', max_tokens: 'reached the token limit', context_full: 'context full', error: 'error' };
const MB = (n) => `${(n / 1048576).toFixed(n < 1e7 ? 1 : 0)} MB`;

export function bedside() {
  const rack = $('rack'), log = $('log'), prompt = $('prompt'), send = $('send'), status = $('bed-status');
  let worker = null, up = false, info = null, bag = null, loading = null, busy = false, mode = 'free', pick = { json: 'person', regex: 'yesno' };
  let last = '', turnId = 0, turns = new Map(), stored = new Set(), beats = [], tapped = false;

  // ── rack ──
  for (const b of BAGS) {
    const el = document.createElement('button'); el.type = 'button'; el.className = `sack${b.id === 'own' ? ' own' : ''}`; el.dataset.id = b.id;
    el.innerHTML = '<span class="sack-body"><span class="sack-tag"><b></b><em></em><small></small></span></span>';
    [el.querySelector('b').textContent, el.querySelector('em').textContent, el.querySelector('small').textContent] = [b.name, b.type, b.size];
    el.addEventListener('click', () => { if (loading === b.id) { worker.postMessage({ type: 'cancel_download' }); return; } b.id === 'own' ? $('file').click() : hang(b); });
    b.el = el; b.note = el.querySelector('small'); rack.append(el);
  }
  const fill = (b, x) => b.el.querySelector('.sack-body').style.setProperty('--fill', x);
  const params = () => ({ maxSeq: +$('ctx').value, seed: Math.max(0, parseInt($('seed').value, 10) || 0) });

  async function hang(b) {
    if (!up || loading || busy) return;
    loading = b.id; tapped = true; paint();
    if (b.local) {
      try { const blob = await (await fetch(b.local)).blob(); worker.postMessage({ type: 'load_file', file: new File([blob], b.file), ...params(), maxSeq: 512 }); } catch (e) { fail(`The page model could not be fetched: ${e.message}`); }
    } else worker.postMessage({ type: 'load_url', url: b.url, label: b.url.split('/').pop(), ...params() });
  }
  function hangFile(file) {
    if (!file || !up || loading || busy) return;
    if (!file.name.toLowerCase().endsWith('.gguf')) { fail(`"${file.name}" is not a .gguf file.`); return; }
    loading = 'own'; tapped = true; BAGS.at(-1).el.querySelector('b').textContent = file.name.replace(/\.gguf$/i, ''); paint();
    worker.postMessage({ type: 'load_file', file, ...params() });
  }
  $('file').addEventListener('change', (e) => { hangFile(e.target.files[0]); e.target.value = ''; });

  // ── drop a file anywhere ──
  let depth = 0; const drop = $('drop-here'), files = (e) => e.dataTransfer?.types?.includes('Files');
  addEventListener('dragenter', (e) => { if (files(e)) { depth++; drop.hidden = false; boot(); } });
  addEventListener('dragover', (e) => { if (files(e)) e.preventDefault(); });
  addEventListener('dragleave', (e) => { if (files(e)) { depth = Math.max(0, depth - 1); drop.hidden = depth === 0; } });
  addEventListener('drop', (e) => { if (!files(e)) return; e.preventDefault(); depth = 0; drop.hidden = true; const f = e.dataTransfer.files[0]; $('bedside').scrollIntoView(); if (up) hangFile(f); else queued = f; });
  let queued = null;

  // ── orders ──
  const dials = {};
  for (const [key, name, min, max, stepBy, def, fmt] of DIALS) {
    const p = document.createElement('p'); p.className = 'dial';
    p.innerHTML = `<label for="d-${key}">${name}</label><output for="d-${key}"></output><input type="range" id="d-${key}" min="${min}" max="${max}" step="${stepBy}" value="${def}">`;
    const el = p.querySelector('input'), out = p.querySelector('output');
    const upd = () => { paintRange(el); out.textContent = fmt(+el.value); if (info && !busy) worker.postMessage({ type: 'set_sampler', sampler: sampler() }); };
    dials[key] = { el, upd, def }; el.addEventListener('input', upd); $('dials').append(p);
  }
  const sampler = () => ({ ...Object.fromEntries(Object.entries(dials).map(([k, d]) => [k, +d.el.value])), seed: params().seed });
  for (const d of Object.values(dials)) d.upd();
  $('seed').addEventListener('input', () => { if (info && !busy) worker.postMessage({ type: 'set_sampler', sampler: sampler() }); });
  $('seed-rand').addEventListener('click', () => { $('seed').value = Math.floor(Math.random() * 1e6); if (info && !busy) worker.postMessage({ type: 'set_sampler', sampler: sampler() }); });
  $('dose-reset').addEventListener('click', () => { for (const d of Object.values(dials)) { d.el.value = d.def; d.upd(); } $('seed').value = 42; $('system').value = SYSTEM; });
  $('cache-clear').addEventListener('click', () => worker?.postMessage({ type: 'clear_cache' }));
  $('unload').addEventListener('click', () => worker?.postMessage({ type: 'unload' }));

  const rule = () => (mode === 'json' ? { kind: 1, spec: $('schema').value.trim() } : mode === 'regex' ? { kind: 2, spec: $('regex').value.trim() } : { kind: 0, spec: '' });
  const system = () => {
    if (info?.chat_format === 'raw') return ''; // base models have no system role
    const base = $('system').value.trim();
    if (mode === 'json') return `${base}\nOutput ONLY a single JSON value strictly matching this JSON Schema:\n${$('schema').value.trim()}`;
    if (mode === 'regex') return `${base}\nOutput ONLY text strictly matching the regular expression: ${$('regex').value.trim()}`;
    return base;
  };
  const say = (el, text, cls = '') => { el.textContent = text; el.className = cls; };
  let later = 0;
  function sync(soon) {
    clearTimeout(later);
    later = setTimeout(() => {
      const c = rule(), out = mode === 'json' ? $('json-status') : $('regex-status');
      if (c.kind === 1) { try { JSON.parse(c.spec); } catch { say(out, 'that is not JSON yet', 'bad'); return; } }
      if (c.kind === 2 && !c.spec) { say(out, 'type a pattern', 'bad'); return; }
      if (info && !busy) worker.postMessage({ type: 'set_constraint', ...c }); else if (c.kind) say(out, 'compiles when a bag is hung');
    }, soon ? 0 : 180);
  }
  const choose = tabs(document.querySelector('.tabs-dark'), (b) => { mode = b.dataset.mode; for (const m of ['free', 'json', 'regex']) $(`order-${m}`).hidden = m !== mode; $('v-sparse').textContent = '0'; paint(); sync(true); });
  function chips(kind, table, field) {
    const box = $(`${kind}-chips`);
    for (const [k, v] of Object.entries(table)) { const b = document.createElement('button'); b.type = 'button'; b.textContent = v.name; b.dataset.k = k; b.addEventListener('click', () => set(k)); box.append(b); }
    const set = (k) => { pick[kind] = k; field.value = table[k].spec; for (const b of box.children) b.setAttribute('aria-pressed', b.dataset.k === k); sync(true); };
    field.addEventListener('input', () => sync());
    $(`${kind}-fill`).addEventListener('click', () => { prompt.value = table[pick[kind]].prompt; grow(); prompt.focus(); });
    set(pick[kind]); return set;
  }
  const setJson = chips('json', JSONS, $('schema')), setRegex = chips('regex', REGEXES, $('regex'));

  // ── conversation ──
  const bottom = () => { log.scrollTop = log.scrollHeight; };
  function starters() {
    log.textContent = '';
    const box = document.createElement('div'); box.className = 'starters';
    const p = document.createElement('p'); p.textContent = info ? (info.chat_format === 'raw' ? 'This one only knows children\'s stories. Give it a first line.' : 'Ask it anything, or start here.') : 'Pick a bag above. The first one is already here.'; box.append(p);
    if (info) for (const [text, m, preset, note] of STARTERS[info.chat_format === 'raw' ? 'raw' : 'chat']) {
      const b = document.createElement('button'); b.type = 'button'; b.append(text, Object.assign(document.createElement('small'), { textContent: note }));
      b.addEventListener('click', () => { if (preset) (m === 'json' ? setJson : setRegex)(preset); choose($(`m-${m}`)); ask(text, true); }); box.append(b);
    }
    log.append(box);
  }
  function turn(cls, text) { log.querySelector('.starters')?.remove(); const el = document.createElement('div'); el.className = `turn ${cls}`; const s = document.createElement('div'); s.className = 'said'; s.textContent = text; el.append(s); log.append(el); bottom(); return el; }
  function fail(text) { turn('turn-err', text); say(status, 'something went wrong'); loading = null; busy = false; paint(); }

  function ask(raw, fresh = false) {
    const text = raw.trim(); if (!text || !info || busy) return;
    last = text; prompt.value = ''; grow(); busy = true;
    const c = rule(), base = info.chat_format === 'raw', id = ++turnId;
    if (!base) turn('turn-user', text);
    const el = turn(`turn-bot${c.kind ? ' ruled' : ''}`, ''), said = el.firstChild;
    if (base) said.append(Object.assign(document.createElement('span'), { className: 'told', textContent: c.kind ? `${text}\n` : text }));
    const live = said.appendChild(new Text()); said.append(Object.assign(document.createElement('i'), { className: 'caret' }));
    const meta = document.createElement('div'); meta.className = 'turn-meta'; meta.textContent = 'reading the prompt'; el.append(meta);
    turns.set(id, { el, said, live, meta, mode, seed: params().seed, read: 0 }); paint();
    worker.postMessage({ type: 'generate', turnId: id, userText: text, systemText: system(), sampler: sampler(), constraint: c, forceReset: fresh || base });
  }
  const grow = () => { prompt.style.height = 'auto'; prompt.style.height = `${Math.min(170, prompt.scrollHeight + 3)}px`; paint(); };
  prompt.addEventListener('input', grow);
  prompt.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) ask(prompt.value); } });
  $('composer').addEventListener('submit', (e) => { e.preventDefault(); busy ? worker.postMessage({ type: 'stop' }) : ask(prompt.value); });
  $('replay').addEventListener('click', () => ask(last, true));
  $('reset').addEventListener('click', () => { worker.postMessage({ type: 'reset', seed: params().seed }); turns.clear(); busy = false; starters(); vital(0, 0); paint(); });

  // ── worker messages ──
  const vital = (d, p) => { $('v-decode').textContent = d >= 100 ? Math.round(d).toLocaleString('en') : (+d).toFixed(d ? 1 : 0); if (p !== undefined) $('v-prefill').textContent = p >= 100 ? Math.round(p).toLocaleString('en') : (+p).toFixed(p ? 1 : 0); };
  const kv = (pos, ctx) => { $('v-kv').textContent = pos; $('v-ctx').textContent = `of ${ctx || 0} tokens`; };
  const sparse = (m) => { if (m.sparseSkipPct > 0) $('v-sparse').textContent = m.sparseSkipPct.toFixed(1); };
  const on = {
    ready(m) { up = true; stored = new Set(m.cachedUrls); say(status, `engine up. ${m.importsCount} host imports, ${(m.wasmGzipBytes / 1024).toFixed(1)} KiB gzipped`); if (queued) { hangFile(queued); queued = null; } else if (!tapped) hang(BAGS[0]); },
    cache_updated(m) { stored = new Set(m.cachedUrls); },
    load_progress(m) {
      const b = BAGS.find((x) => x.id === loading); if (!b) return;
      const x = m.total ? Math.min(1, m.loaded / m.total) : 0; fill(b, 0.04 + x * 0.82);
      const verb = { download: 'filling', cache: 'from storage', read: 'reading', init: 'warming up' }[m.phase];
      b.note.textContent = m.phase === 'init' ? 'warming up' : `${verb} ${m.total ? `${Math.floor(x * 100)}%` : MB(m.loaded)}`;
      say(status, m.phase === 'download' ? `${MB(m.loaded)}${m.total ? ` of ${MB(m.total)}` : ''}${m.speedBps ? ` at ${(m.speedBps / 1048576).toFixed(1)} MB/s` : ''}. Tap the bag to cancel.` : `${verb} ${MB(m.loaded)}`);
    },
    load_cancelled() { const b = BAGS.find((x) => x.id === loading); if (b) fill(b, 0.04); loading = null; say(status, 'download cancelled'); },
    model_loaded(m) {
      info = m.info; bag = loading; loading = null; turns.clear(); vital(0, 0); kv(m.pos, info.ctx); $('v-sparse').textContent = '0';
      for (const b of BAGS) fill(b, b.id === bag ? 0.86 : 0.04);
      say(status, `${info.name || m.label}: ${info.layers} layers, ${info.vocab.toLocaleString('en')} rows, ready in ${m.loadMs.toFixed(m.loadMs < 10 ? 1 : 0)} ms`);
      starters(); sync(true); sound.thunk();
    },
    unloaded() { info = null; const b = BAGS.find((x) => x.id === bag); if (b) fill(b, 0.04); bag = null; kv(0, 0); if (!loading) { say(status, 'no bag hung'); starters(); } },
    constraint_status(m) {
      const out = m.kind === 1 ? $('json-status') : m.kind === 2 ? $('regex-status') : null;
      if (!out) return;
      const hint = m.ok && m.kind === 1 && info?.chat_format === 'raw' ? ' — hang SmolLM2 or Qwen2.5 for chat JSON' : '';
      say(out, m.ok ? `compiled in ${m.compileMs.toFixed(1)} ms${hint}` : m.error || 'did not compile', m.ok ? 'good' : 'bad');
    },
    prefill_done(m) { const t = turns.get(m.turnId); vital(0, m.prefillTokPerSec); kv(m.pos, m.ctx); if (t) { t.read = m.promptTokens; t.meta.textContent = `read ${m.promptTokens} tokens${m.warmKv ? ', remembering the rest' : ''}`; } say(status, 'writing'); },
    token(m) {
      const t = turns.get(m.turnId); vital(m.decodeTokPerSec); kv(m.pos, m.ctx); sparse(m); beats.push(performance.now() / 1000); if (beats.length > 200) beats.shift(); sound.beep();
      if (t) { const near = log.scrollHeight - log.scrollTop - log.clientHeight < 60; t.live.appendData(m.text); if (near) bottom(); }
    },
    done(m) {
      busy = false; const t = turns.get(m.turnId); kv(m.pos, m.ctx); if (m.decodeTokPerSec) vital(m.decodeTokPerSec); sparse(m); say(status, STOPS[m.reason] ?? m.reason);
      if (!t) return;
      t.said.querySelector('.caret')?.remove();
      if (m.errorMessage) { t.el.classList.add('turn-err'); t.live.data = m.errorMessage; }
      const bits = [`${m.generatedTokens} tokens at ${m.decodeTokPerSec.toFixed(1)}/s`]; t.meta.textContent = '';
      if (m.sparseSkipPct > 0) bits.push(`${m.sparseSkipPct.toFixed(1)}% of rows skipped`);
      bits.push(STOPS[m.reason] ?? m.reason, `seed ${t.seed}`);
      if (t.mode === 'json' && m.reason === 'grammar') { try { JSON.parse(t.live.data); t.meta.append(Object.assign(document.createElement('span'), { className: 'pass', textContent: 'valid JSON' })); } catch { /* shown as written */ } }
      if (t.mode === 'regex' && m.reason === 'grammar') t.meta.append(Object.assign(document.createElement('span'), { className: 'pass', textContent: 'matches the pattern' }));
      for (const b of bits) t.meta.append(Object.assign(document.createElement('span'), { textContent: b }));
      if (t.live.data) { const c = document.createElement('button'); c.type = 'button'; c.textContent = 'copy'; c.addEventListener('click', async () => { try { await navigator.clipboard.writeText(t.live.data); c.textContent = 'copied'; } catch { c.textContent = 'copy failed'; } }); t.meta.append(c); }
      bottom();
    },
    reset_done(m) { kv(m.pos ?? 0, m.ctx ?? info?.ctx); },
    error(m) { const b = BAGS.find((x) => x.id === loading); if (b) fill(b, 0.04); fail(/abort/i.test(m.message) ? 'Download cancelled.' : m.message); },
  };
  function paint() {
    for (const b of BAGS) {
      b.el.classList.toggle('on', b.id === bag); b.el.classList.toggle('busy', b.id === loading); b.el.disabled = !up || busy || (!!loading && b.id !== loading);
      if (b.id !== loading) b.note.textContent = b.id === bag ? 'hung' : stored.has(b.url) ? 'stored on this machine' : b.size;
    }
    const can = !!info && !loading; prompt.disabled = !can; send.disabled = busy ? false : !can || !prompt.value.trim(); send.textContent = busy ? 'stop' : 'send';
    prompt.placeholder = !can ? 'Hang a bag to begin' : info.chat_format === 'raw' ? 'Write the first line of a story' : mode === 'free' ? 'Say something' : 'Give it something to turn into data';
    $('replay').disabled = !can || busy || !last; $('reset').disabled = !can; $('unload').disabled = !can || busy;
  }
  function boot() {
    if (worker) return;
    worker = new Worker(new URL('../worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = ({ data }) => { on[data.type]?.(data); paint(); };
    worker.onerror = (e) => fail(e.message || 'The engine could not start.');
    worker.postMessage({ type: 'init' });
  }
  starters(); paint();
  watch($('bedside'), (v) => { if (v) boot(); }, '700px');

  // ── trace ──
  const cv = $('v-trace'), c = cv.getContext('2d'), buf = new Float32Array(2048); let head = 0, carry = 0;
  loop(cv, (dt, now) => {
    const s = fit(cv, c); if (!s) return; carry += dt * 130;
    for (; carry >= 1; carry--) { const t = now - carry / 130; let y = 0; for (const b of beats.slice(-24)) { const a = t - b; if (a > 0 && a < 0.3) y += Math.exp(-(((a - 0.04) / 0.013) ** 2)) - 0.35 * Math.exp(-(((a - 0.08) / 0.014) ** 2)); } buf[head++ % 2048] = clamp(y, -0.4, 1.1); }
    c.fillStyle = INK; c.clearRect(0, 0, s.w, s.h); c.beginPath();
    for (let x = 0; x < s.w; x++) { const i = head - s.w + x, y = s.h * 0.68 - (i < 0 ? 0 : buf[Math.floor(i) % 2048]) * s.h * 0.5; x ? c.lineTo(x, y) : c.moveTo(x, y); }
    c.strokeStyle = '#ff5a70'; c.lineWidth = 2; c.lineJoin = 'round'; c.stroke();
  });
}
