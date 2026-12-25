// Small shared pieces. No dependencies.

export const $ = (id) => document.getElementById(id);
export const calm = matchMedia('(prefers-reduced-motion: reduce)');
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
export const RED = '#d8102f', VEIN = '#8f0a22', INK = '#120a0c';

/** Calls `fn(isVisible)` as `el` enters and leaves the viewport, and once the tab hides. */
export function watch(el, fn, margin = '0px') {
  let near = false;
  const tell = () => fn(near && !document.hidden);
  new IntersectionObserver(([e]) => { near = e.isIntersecting; tell(); }, { rootMargin: margin }).observe(el);
  document.addEventListener('visibilitychange', tell);
}

/** An animation loop that only runs while `el` is on screen. `draw(dtSeconds, nowSeconds)`. */
export function loop(el, draw, margin) {
  let id = 0, last = 0;
  const tick = (t) => { const dt = Math.min(0.05, (t - last) / 1000 || 0.016); last = t; draw(dt, t / 1000); id = requestAnimationFrame(tick); };
  watch(el, (on) => { cancelAnimationFrame(id); if (on) { last = performance.now(); id = requestAnimationFrame(tick); } }, margin);
}

/** Keeps a 2D canvas at device resolution. Returns the size in CSS pixels, or null if hidden. */
export function fit(canvas, ctx, cap = 2) {
  const w = canvas.clientWidth, h = canvas.clientHeight, d = Math.min(cap, devicePixelRatio || 1);
  if (!w || !h) return null;
  if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) { canvas.width = Math.round(w * d); canvas.height = Math.round(h * d); }
  ctx.setTransform(d, 0, 0, d, 0, 0);
  return { w, h, d };
}

export function program(gl, vs, fs) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(p, s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const u = {};
  for (let i = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) { const { name } = gl.getActiveUniform(p, i); u[name.replace('[0]', '')] = gl.getUniformLocation(p, name); }
  return { p, u };
}

/** Paints the filled part of a range input. */
export const paintRange = (el) => el.style.setProperty('--v', `${((el.value - el.min) / (el.max - el.min)) * 100}%`);

/** Arrow-key tabs. Calls `pick(button)` when the selection changes. */
export function tabs(list, pick) {
  const all = [...list.querySelectorAll('[role=tab]')];
  const choose = (b, focus) => {
    for (const x of all) { x.setAttribute('aria-selected', x === b); x.tabIndex = x === b ? 0 : -1; }
    if (focus) b.focus();
    pick(b);
  };
  list.addEventListener('click', (e) => { const b = e.target.closest('[role=tab]'); if (b) choose(b); });
  list.addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) { e.preventDefault(); choose(all[(all.indexOf(document.activeElement) + step + all.length) % all.length], true); }
  });
  return choose;
}

export async function copyText(button, text) {
  const was = button.textContent;
  try { await navigator.clipboard.writeText(text); button.textContent = 'copied'; } catch { button.textContent = 'press ⌘C'; }
  button.classList.add('did');
  setTimeout(() => { button.textContent = was; button.classList.remove('did'); }, 1400);
}

// Code 128, set B. These scan.
const BARS = '212222 222122 222221 121223 121322 131222 122213 122312 132212 221213 221312 231212 112232 122132 122231 113222 123122 123221 223211 221132 221231 213212 223112 312131 311222 321122 321221 312212 322112 322211 212123 212321 232121 111323 131123 131321 112313 132113 132311 211313 231113 231311 112133 112331 132131 113123 113321 133121 313121 211331 231131 213113 213311 213131 311123 311321 331121 312113 312311 332111 314111 221411 431111 111224 111422 121124 121421 141122 141221 112214 112412 122114 122411 142112 142211 241211 221114 413111 241112 134111 111242 121142 121241 114212 124112 124211 411212 421112 421211 212141 214121 412121 111143 111341 131141 114113 114311 411113 411311 113141 114131 311141 411131 211412 211214 211232 2331112'.split(' ');
export function barcode(svg, text) {
  const codes = [104, ...[...text].map((c) => c.charCodeAt(0) - 32)];
  codes.push(codes.reduce((s, c, i) => s + c * Math.max(1, i), 0) % 103, 106);
  let x = 0, d = '';
  for (const c of codes) [...BARS[c]].forEach((w, i) => { if (i % 2 === 0) d += `M${x} 0h${w}v10h-${w}z`; x += +w; });
  svg.setAttribute('viewBox', `0 0 ${x} 10`);
  svg.setAttribute('preserveAspectRatio', 'none');
  svg.style.width = `${x * 2}px`;
  svg.innerHTML = `<path shape-rendering="crispEdges" d="${d}"/>`;
}
