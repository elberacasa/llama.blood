// The live model: runs whole stories at engine speed, then lets the words out through the clamp.
import { $, INK, RED, clamp, fit, loop, paintRange, watch } from './lib.js';

const OPENINGS = [
  'Once upon a time, there was a llama named Rosa.',
  'One day, a little llama went to the doctor.',
  'Tim had a big red ball. It was very old.',
  'Once upon a time, there was a tiny machine who wanted to tell stories.',
  'The llama was brave. She said,',
];

/** Clamp position to tokens a second. Closed at 0, and wide open the engine sets the pace. */
const rateOf = (v) => (v <= 1 ? 0 : v >= 96 ? Infinity : Math.round(2 * 40 ** (v / 96) * 10) / 10);

export function drip(onToken) {
  const worker = new Worker(new URL('./drip.worker.js', import.meta.url), { type: 'module' });
  const live = $('live'), liveSeed = live.querySelector('.live-seed'), liveText = live.querySelector('.live-text').appendChild(new Text());
  const story = $('story'), seedling = story.appendChild(document.createElement('span')), body = story.appendChild(new Text());
  seedling.className = 'seedling';
  const input = $('opening'), clampEl = $('clamp');

  let seed = 1 + Math.floor(Math.random() * 9000), id = 0, mine = false, turn = 0;
  let now = null, nextUp = null, at = 0, owed = 0, rest = 0, speed = 1500, ready = false, heroOn = true, dripOn = false;

  // `asked` is the prompt of the newest request. Older answers are dropped by id.
  let opening = input.value, asked = '', skip = false;
  const ask = () => { nextUp = null; asked = opening; worker.postMessage({ type: 'story', id: ++id, prompt: asked, seed: seed++ }); };

  const begin = (s) => {
    now = s; at = 0; owed = 0; rest = 0;
    seedling.textContent = s.prompt; liveSeed.textContent = s.prompt;
    body.data = ''; liveText.data = ''; story.scrollTop = 0;
    speed = (s.tokens.length / s.ms) * 1000 || speed;
    $('ecg-tps').textContent = Math.round(speed).toLocaleString('en');
    $('ecg-ms').textContent = s.ms.toFixed(0);
    $('ecg-heap').textContent = `+${s.grew} B`;
    note();
    if (!mine) { turn = (turn + 1) % OPENINGS.length; opening = OPENINGS[turn]; }
    if (!mine && document.activeElement !== input) input.value = s.prompt;
    ask();
  };
  const note = () => {
    if (!now) return;
    const r = rateOf(+clampEl.value);
    $('live-foot').textContent = `wrote ${now.tokens.length} tokens in ${now.ms.toFixed(0)} ms. ${r === Infinity ? 'clamp wide open.' : 'dripping them out so you can read.'}`;
  };

  worker.onmessage = ({ data }) => {
    if (data.type === 'fail') { $('live-foot').textContent = `the page model did not start: ${data.message}`; return; }
    if (data.type === 'ready') {
      ready = true;
      $('z-imports').textContent = data.imports;
      $('din-raw').textContent = data.wasmBytes;
      $('boot-line').textContent = `Your browser compiled the engine in ${data.compileMs.toFixed(1)} ms and loaded the model in ${data.loadMs.toFixed(1)} ms.`;
      ask();
      return;
    }
    if (data.id !== id) return; // a newer opening replaced this one
    const s = { ...data, prompt: asked };
    if (!s.tokens.length) return;
    if (!now || skip) { skip = false; begin(s); } else nextUp = s;
  };
  worker.postMessage({ type: 'boot' });

  $('story-form').addEventListener('submit', (e) => {
    e.preventDefault();
    if (!ready || !input.value.trim()) return;
    mine = true; skip = true; opening = input.value.trim(); ask();
  });
  const showRate = () => {
    paintRange(clampEl);
    const r = rateOf(+clampEl.value);
    $('clamp-out').textContent = r === 0 ? 'closed' : r === Infinity ? 'wide open: engine speed' : `${r < 10 ? r.toFixed(1) : Math.round(r)} tokens a second`;
    note();
  };
  clampEl.addEventListener('input', showRate); showRate();
  watch($('top'), (on) => { heroOn = on; });
  watch($('drip'), (on) => { dripOn = on; });

  const beats = []; // when each token landed, for the drop and the trace
  const step = (dt, t) => {
    if (!now || !(heroOn || dripOn)) return;
    if (at >= now.tokens.length) {
      rest += dt;
      if (nextUp && (rest > 2.4 || rateOf(+clampEl.value) === Infinity)) begin(nextUp);
      return;
    }
    const r = rateOf(+clampEl.value);
    owed += dt * (r === Infinity ? speed : r);
    let n = Math.min(Math.floor(owed), now.tokens.length - at), text = '';
    if (!n) return;
    owed -= n;
    while (n--) { const w = now.tokens[at++]; text += w; beats.push(t); onToken(w); }
    if (beats.length > 400) beats.splice(0, beats.length - 400);
    if (dripOn) { body.appendData(text); story.scrollTop = story.scrollHeight; } else body.data += text;
    if (heroOn) { liveText.appendData(text); live.scrollTop = live.scrollHeight; live.classList.toggle('tail', live.scrollTop > 2); } else liveText.data += text;
  };
  // One pacer for both places the text appears. It survives with no animation frames to draw.
  let last = performance.now();
  setInterval(() => { const t = performance.now(); step(Math.min(0.1, (t - last) / 1000), t / 1000); last = t; }, 1000 / 60);

  chamber(beats);
  ecg(beats);
}

// The drip chamber. Ink outline, flat red, one drop per token.
function chamber(beats) {
  const cv = $('chamber'), c = cv.getContext('2d');
  loop(cv, (dt, now) => {
    const s = fit(cv, c); if (!s) return;
    const { w, h } = s, x = w / 2, top = h * 0.2, bot = h * 0.72, half = Math.min(38, w * 0.3), pool = h * 0.55;
    c.clearRect(0, 0, w, h);
    c.lineWidth = 1.5; c.strokeStyle = INK; c.lineJoin = 'round';
    const tube = (a, b) => { c.fillStyle = RED; c.fillRect(x - 5, a, 10, b - a); c.beginPath(); c.moveTo(x - 5, a); c.lineTo(x - 5, b); c.moveTo(x + 5, a); c.lineTo(x + 5, b); c.stroke(); };
    tube(0, top - 16); tube(bot + 14, h);
    const body = () => { c.beginPath(); c.roundRect(x - half, top, half * 2, bot - top, [12, 12, 26, 26]); };
    body(); c.fillStyle = '#fff'; c.fill();
    c.save(); body(); c.clip();
    const recent = beats.filter((b) => now - b < 0.9), stir = recent.reduce((a, b) => a + Math.exp(-(now - b) * 5), 0);
    c.beginPath(); c.moveTo(x - half, h);
    for (let i = -half; i <= half; i += 2) {
      let y = pool;
      for (const b of recent.slice(-6)) { const a = now - b - 0.24; if (a > 0) y += Math.sin(Math.abs(i) * 0.34 - a * 22) * 4.5 * Math.exp(-a * 5) * Math.exp(-Math.abs(i) / 26); }
      c.lineTo(x + i, y);
    }
    c.lineTo(x + half, h); c.fillStyle = RED; c.fill(); c.stroke();
    if (stir > 6) { c.fillRect(x - 2.5, top, 5, pool - top); } // a drip this fast is a stream
    else for (const b of recent) {
      const a = now - b, y = top + 20 + 0.5 * 2600 * a * a * ((pool - top) / 150);
      if (y < pool) { c.beginPath(); c.moveTo(x, y - 11); c.quadraticCurveTo(x + 6.5, y - 1, x + 5, y + 3); c.arc(x, y + 3, 5, 0, Math.PI); c.quadraticCurveTo(x - 6.5, y - 1, x, y - 11); c.fill(); }
    }
    c.restore();
    body(); c.stroke();
    c.fillStyle = '#fff'; c.beginPath(); c.roundRect(x - half - 7, top - 13, half * 2 + 14, 17, 5); c.fill(); c.stroke();
    c.beginPath(); c.roundRect(x - 11, bot - 2, 22, 18, 4); c.fill(); c.stroke();
    c.fillStyle = RED; c.fillRect(x - 3.5, top + 5, 7, 13); c.strokeRect(x - 3.5, top + 5, 7, 13);
  });
}

// Two traces on ECG paper: a beat per token, and memory, which does nothing at all.
function ecg(beats) {
  const cv = $('ecg'), c = cv.getContext('2d'), V = 118, sweep = new Float32Array(4096);
  let head = 0, carry = 0, clock = performance.now() / 1000;
  const beat = (a) => (a < 0 || a > 0.5 ? 0 : 1.15 * Math.exp(-(((a - 0.045) / 0.012) ** 2)) - 0.34 * Math.exp(-(((a - 0.082) / 0.014) ** 2)) - 0.12 * Math.exp(-(((a - 0.015) / 0.01) ** 2)) + 0.17 * Math.exp(-(((a - 0.24) / 0.05) ** 2)));
  loop(cv, (dt, now) => {
    const s = fit(cv, c); if (!s) return;
    const { w, h } = s; carry += dt * V;
    const recent = beats.filter((b) => now - b < 0.6).slice(-60);
    for (; carry >= 1; carry--) { clock = now - carry / V; sweep[head++ % 4096] = clamp(recent.reduce((a, b) => a + beat(clock - b), 0), -0.5, 1.25); }
    c.clearRect(0, 0, w, h);
    for (const [gap, col] of [[9, '#fbdcdc'], [45, '#f3b4b8']]) { c.beginPath(); for (let x = (w % gap) / 2; x < w; x += gap) { c.moveTo(x, 0); c.lineTo(x, h); } for (let y = gap / 2; y < h; y += gap) { c.moveTo(0, y); c.lineTo(w, y); } c.strokeStyle = col; c.lineWidth = 1; c.stroke(); }
    const base = h * 0.52, amp = h * 0.36, flat = h * 0.82;
    c.lineWidth = 2.2; c.lineJoin = 'round';
    c.beginPath(); for (let x = 0; x < w - 14; x++) { const i = head - (w - 14) + x, y = base - (i < 0 ? 0 : sweep[i % 4096]) * amp; x ? c.lineTo(x, y) : c.moveTo(x, y); }
    c.strokeStyle = RED; c.stroke();
    c.beginPath(); c.moveTo(0, flat); c.lineTo(w - 14, flat); c.strokeStyle = INK; c.stroke();
    c.fillStyle = RED; c.beginPath(); c.arc(w - 14, base - (sweep[(head - 1) % 4096] || 0) * amp, 4, 0, 7); c.fill();
    c.fillStyle = INK; c.beginPath(); c.arc(w - 14, flat, 4, 0, 7); c.fill();
    c.font = '700 14px OpenMono, monospace'; c.fillText('memory', 12, flat - 9); c.fillStyle = '#b90c27'; c.fillText('tokens', 12, 20);
  });
}
