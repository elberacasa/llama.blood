// The centrifuge: 151,936 points, one per vocabulary row. Drawn as a halftone herd until the
// grammar spins off everything that is not legal JSON.
import { $, calm, clamp, loop, paintRange, program, watch } from './lib.js';
import { sound } from './sound.js';

const N = 151936;
// Rows are dealt across the field with a fixed stride, so neighbours in the vocabulary do not pile up.
const DEAL = 93901, UNDEAL = (() => { for (let i = 1, x = DEAL; ; i++, x = (x + DEAL) % N) if (x === 1) return i; })();
const spot = (id) => (id * DEAL) % N, PAD = 34;
const VS = `#version 300 es
layout(location=0) in vec2 a; // legal before, legal now
uniform vec2 R; uniform vec3 G; uniform float D,T,S,X,B,Z; uniform int K; uniform sampler2D Y;
out vec4 c; flat out float q; // q: 0 draws a square, for dots too small to be round
float h(float i){return fract(sin(i*12.9898)*43758.5453);}
void main(){
  float i=float(gl_VertexID),cols=G.x,cell=G.y;
  vec2 home=(vec2(mod(i,cols),floor(i/cols))+.5)*cell+vec2(0,G.z);
  vec2 C=R*vec2(.5,.52),v=home-C; float r=h(i+1.);
  float ink=texture(Y,home/R).r, L=mix(a.x,a.y,X), keep=max(a.x,a.y);
  if(Z>.5){ // ghosts: where the skipped rows still are
    gl_Position=vec4(home/R*vec2(2,-2)+vec2(-1,1),0,1); gl_PointSize=cell*.62*D; q=1.; c=vec4(.80,.62,.09,S*S*.85*(1.-L)); return; }
  float s=smoothstep(r*.38,r*.38+.62,S);
  float an=mix(s*s*(3.4+2.6*r)+s*600./(140.+length(v)),sin(s*3.14159)*1.1,keep);
  float mu=mix(1.+s*s*s*(3.2+1.6*r),1.-sin(s*3.14159)*.35,keep);
  vec2 p=C+mat2(cos(an),sin(an),-sin(an),cos(an))*v*mu;
  float shim=.86+.14*sin(home.x*.021+home.y*.017+T*1.7);
  float dense=cell*mix(.62*shim,1.16,ink), big=B*(.55+.45*L)*L;
  float size=mix(dense,mix(dense*(1.-s*.3),max(big,.01),smoothstep(.55,1.,s)),keep);
  if(keep<.5) size=dense*(1.-.35*s)*step(s,.999);
  bool pick=gl_VertexID==K&&S>.98;
  float px=(pick?B*1.5*X:size)*D; q=step(4.5,cell*D);
  if(q<.5&&!pick&&(keep<.5||s<.5)) px=max(1.,cell*D-1.)*mix(.6,1.,ink)*(1.-.35*s)*(keep<.5?step(s,.999):1.); else q=1.;
  gl_PointSize=px;
  gl_Position=vec4(p/R*vec2(2,-2)+vec2(-1,1),pick?-.1:0.,1);
  c=pick?vec4(.07,.04,.047,1):vec4(mix(vec3(.90,.17,.16),vec3(.80,.03,.15),max(ink,keep*s)),1);
}`;
const FS = `#version 300 es
precision mediump float; in vec4 c; flat in float q; out vec4 o;
void main(){if(q<.5){o=vec4(c.rgb,1);return;}float d=length(gl_PointCoord-.5);float w=fwidth(d);float k=1.-smoothstep(.5-w*1.4,.5,d);if(k*c.a<.01)discard;o=vec4(c.rgb,1)*k*c.a;}`;

export function spin() {
  const cv = $('cells'), wall = $('wall'), section = $('spin'), tags = $('cell-tags'), tip = $('cell-tip');
  const play = $('spin-play'), scrub = $('spin-scrub'), pre = $('spin-json'), big = $('spin-n'), of = $('spin-of');
  const gl = cv.getContext('webgl2', { antialias: false, premultipliedAlpha: true, alpha: true });
  let data = null, u = null, geo = { cols: 1, cell: 1, off: 0, w: 1, h: 1 };
  let step = 0, playing = false, wait = 0, s = 0, mix = 1, dot = 10, hold = 0, time = 0, seen = false, vocab = null;
  const legal = new Uint8Array(N * 2);
  let buf, tex;

  if (gl) {
    try {
      const prog = program(gl, VS, FS); gl.useProgram(prog.p); u = prog.u;
      gl.bindVertexArray(gl.createVertexArray());
      buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, legal, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.UNSIGNED_BYTE, false, 0, 0);
      tex = gl.createTexture(); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.clearColor(0, 0, 0, 0);
    } catch (e) { console.warn(e); u = null; }
  }

  /** Paints the herd the dense vocabulary is halftoned from. */
  function herd(w, h) {
    const c = document.createElement('canvas'), k = 0.5; c.width = Math.max(2, w * k); c.height = Math.max(2, h * k);
    const x = c.getContext('2d'), one = new Path2D(document.querySelector('#llama path').getAttribute('d'));
    x.fillStyle = '#000'; x.fillRect(0, 0, c.width, c.height); x.fillStyle = '#fff';
    const each = Math.max(130, w / 6), n = Math.ceil(w / each) + 1;
    for (let i = 0; i < n; i++) {
      const tall = h * (0.62 + 0.27 * Math.abs(Math.sin(i * 2.3 + 0.9))), z = tall / 905;
      x.save(); x.scale(k, k); x.translate((i + 0.42) * each, h + 4); x.scale(i % 4 === 2 ? -z : z, z); x.fill(one, 'evenodd'); x.restore();
    }
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, c);
    for (const [p, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, p, v);
  }
  /** Whole device pixels per dot, or the halftone turns to tartan. The field's height follows. */
  function grid(w, d) {
    const want = clamp(innerHeight * 0.62, 380, 640); let best = null;
    for (let px = 1; px <= 12; px++) { const cell = px / d, cols = Math.floor(w / cell), tall = Math.ceil(N / cols) * cell, miss = Math.abs(Math.log(tall / want)); if (!best || miss < best.miss) best = { cell, cols, tall, miss }; }
    return best;
  }
  function size() {
    const w = cv.clientWidth, d = Math.min(2, devicePixelRatio || 1), h = Math.round(grid(w || 1, d).tall) + PAD * 2;
    if (!w || (w === geo.w && h === geo.h && cv.width === Math.round(w * d))) return d;
    const { cols, cell } = grid(w, d);
    geo = { cols, cell, off: PAD, w, h };
    wall.style.height = `${h}px`; cv.width = Math.round(w * d); cv.height = Math.round(h * d); gl.viewport(0, 0, cv.width, cv.height);
    herd(w, h); label();
    return d;
  }
  const at = (id) => { const p = spot(id); return [((p % geo.cols) + 0.5) * geo.cell, (Math.floor(p / geo.cols) + 0.5) * geo.cell + geo.off]; };
  const show = (t) => t.replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/ /g, '·');

  function label() {
    tags.textContent = '';
    if (!data || !step) return;
    const st = data.steps[step - 1], set = data.sets[st.set], put = [];
    const list = (set.names ? set.ids.map((id, i) => [id, set.names[i]]) : []).filter(([id]) => id !== st.id);
    for (const [id, name] of [[st.id, st.text], ...list]) {
      const [x, y] = at(id), half = show(name).length * 4.7 + 6;
      if (put.some((p) => Math.abs(p[0] - x) < p[2] + half && Math.abs(p[1] - y) < 24)) continue;
      const px = clamp(x, half + 4, geo.w - half - 4), py = y > geo.h - 44 ? y - 44 : y;
      put.push([px, py, half]);
      const el = document.createElement('span');
      el.textContent = show(name); el.style.left = `${px}px`; el.style.top = `${py}px`; if (id === st.id) el.className = 'hit';
      tags.append(el);
    }
  }
  function go(k, from = step) {
    step = k; scrub.value = k; paintRange(scrub);
    for (let i = 0; i < N; i++) legal[i * 2] = legal[i * 2 + 1];
    if (k) {
      const st = data.steps[k - 1], set = data.sets[st.set];
      if (from) for (let i = 0; i < N; i++) legal[i * 2 + 1] = 0; else legal.fill(0);
      for (const id of set.ids) { const p = spot(id) * 2; legal[p + 1] = 1; if (!from) legal[p] = 1; }
      dot = set.ids.length <= 24 ? 26 : 11;
      big.textContent = set.ids.length.toLocaleString('en');
      const cut = ((1 - set.ids.length / N) * 100).toFixed(set.ids.length < 76 ? 2 : 1);
      of.textContent = set.blank > 100 ? `legal rows left. ${set.blank} of them are ways to write a blank.` : `legal rows left. ${cut}% of the work is gone.`;
      mix = calm.matches ? 1 : 0;
    } else { big.textContent = N.toLocaleString('en'); of.textContent = 'rows to score, for every single token'; }
    if (u) { gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, legal); }
    [...pre.children].forEach((el, i) => { el.className = i === k - 1 ? 'now' : i >= k ? 'later' : ''; });
    if (s > 0.98 || !k || calm.matches) label();
    play.textContent = playing ? 'pause' : k >= data.steps.length ? 'spin again' : 'spin';
  }
  const setPlay = (on) => { playing = on; if (data) play.textContent = on ? 'pause' : step >= data.steps.length ? 'spin again' : 'spin'; };

  async function load() {
    if (data) return;
    data = await (await fetch('./data/spin.json')).json();
    scrub.max = data.steps.length;
    data.steps.forEach((st, i) => { const el = document.createElement('span'); el.textContent = st.text; el.className = 'later'; el.addEventListener('click', () => { setPlay(false); go(i + 1); }); pre.append(el); });
    go(0);
    if (calm.matches) go(24);
    debut();
  }
  watch(section, (on) => { if (on) load(); }, '900px');
  // Plays itself once, when the field is in view and the recording has arrived.
  let near = false;
  const debut = () => { if (near && data && !seen && !calm.matches) { seen = true; setTimeout(() => { if (!step) { setPlay(true); wait = 0; } }, 1300); } };
  watch(wall, (on) => { near = on; debut(); }, '-35% 0px');

  play.addEventListener('click', async () => { await load(); if (step >= data.steps.length) { go(0); s = Math.min(s, 1); } setPlay(!playing); wait = 0; });
  scrub.addEventListener('input', () => { if (!data) return; setPlay(false); go(+scrub.value); });

  loop(wall, (dt) => {
    if (!data) return;
    time += dt;
    const target = step ? 1 : 0;
    if (playing) {
      wait -= dt;
      if (wait <= 0) {
        if (step === 0 && s < 0.02) { go(1); sound.whirr(true); wait = 2.5; }
        else if (step === 0) wait = 0.05;
        else if (step < data.steps.length) { go(step + 1); sound.beep(); wait = data.sets[data.steps[step - 1].set].names ? 0.72 : 0.27; }
        else setPlay(false);
      }
    }
    const was = s; s = calm.matches ? target : clamp(s + (target ? dt / 1.9 : -dt / 1.1), 0, 1);
    if (was < 0.98 && s >= 0.98) label();
    if (s < 0.9 && tags.firstChild) tags.textContent = '';
    if (step && s < 1) big.textContent = Math.round(N + (data.sets[data.steps[step - 1].set].ids.length - N) * (1 - (1 - s) ** 3)).toLocaleString('en');
    else if (was < 1 && step) big.textContent = data.sets[data.steps[step - 1].set].ids.length.toLocaleString('en');
    mix = Math.min(1, mix + dt * 6); hold += (dot - hold) * Math.min(1, dt * 14);
    if (!u) return;
    const d = size();
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform2f(u.R, geo.w, geo.h); gl.uniform3f(u.G, geo.cols, geo.cell, geo.off); gl.uniform1f(u.D, d);
    gl.uniform1f(u.T, time); gl.uniform1f(u.S, s); gl.uniform1f(u.X, mix); gl.uniform1f(u.B, hold);
    gl.uniform1i(u.K, step ? spot(data.steps[step - 1].id) : -1);
    if (s > 0) { gl.uniform1f(u.Z, 1); gl.drawArrays(gl.POINTS, 0, N); }
    gl.uniform1f(u.Z, 0); gl.drawArrays(gl.POINTS, 0, N);
    if (step) gl.drawArrays(gl.POINTS, spot(data.steps[step - 1].id), 1); // the chosen row goes on top
  }, '100px');

  // Point at any dot and it says which row it is. The vocabulary loads on first use.
  async function names() {
    if (vocab) return; vocab = [];
    const r = await fetch('./data/qwen-vocab.txt.gz');
    const text = await new Response(r.body.pipeThrough(new DecompressionStream('gzip'))).text();
    vocab = text.split('\n');
  }
  wall.addEventListener('pointermove', (e) => {
    if (!data || !('DecompressionStream' in window)) return;
    names().catch(() => {});
    const r = wall.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const p = Math.floor((y - geo.off) / geo.cell) * geo.cols + Math.floor(x / geo.cell), id = (p * UNDEAL) % N;
    if (p < 0 || p >= N || !vocab.length) { tip.hidden = true; return; }
    let word = vocab[id] ?? ''; try { word = JSON.parse(`"${word}"`); } catch { /* keep the escaped form */ }
    const ok = step ? (legal[p * 2 + 1] ? 'legal here' : 'skipped') : 'scored';
    tip.hidden = false; tip.textContent = `row ${id.toLocaleString('en')}  ${show(word) || '(unused)'}\n${ok}`;
    tip.style.left = `${Math.min(x + 16, geo.w - 230)}px`; tip.style.top = `${clamp(y - 58, 6, geo.h - 60)}px`;
  });
  wall.addEventListener('pointerleave', () => { tip.hidden = true; });
}
