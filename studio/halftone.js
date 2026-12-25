// A flat 2D cousin of web/js/bag.js, for stills and video: same inks, same screen, no GPU needed.
const noise = (x, y) => { const h = (a, b) => { const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453; return s - Math.floor(s); }, i = Math.floor(x), j = Math.floor(y), f = x - i, g = y - j, u = f * f * (3 - 2 * f), v = g * g * (3 - 2 * g); return (h(i, j) * (1 - u) + h(i + 1, j) * u) * (1 - v) + (h(i, j + 1) * (1 - u) + h(i + 1, j + 1) * u) * v; };
const flow = (x, y, t) => { const a = noise(x * 1.7 + t * 0.2, y * 1.1 - t * 0.13), b = noise(x * 2.3 - t * 0.16 + a * 2.4, y * 1.9 + a * 1.7); return noise(x * 1.2 + b * 1.8, y * 0.8 + a * 1.6 + t * 0.1); };

/** Fills `w` by `h` with blood up to `level` pixels from the top. `t` moves it. `gap` is the screen pitch. */
export function halftone(c, w, h, t, level, gap) {
  const top = (x) => level + Math.sin(x * 0.0063 + t * 1.3) * 5 + Math.sin(x * 0.0137 - t * 1.9) * 2.5;
  c.fillStyle = '#d8102f'; c.fillRect(0, 0, w, h);
  const cos = Math.cos(0.42), sin = Math.sin(0.42), R = Math.hypot(w, h);
  const dark = new Path2D(), light = new Path2D(), haze = new Path2D();
  for (let a = -R; a < R; a += gap) for (let b = -R; b < R; b += gap) {
    const x = a * cos - b * sin + w / 2, y = a * sin + b * cos + h / 2;
    if (x < -gap || y < -gap || x > w + gap || y > h + gap) continue;
    if (y < top(x) - 2) { const r = gap * 0.2 * (0.6 + y / level); haze.moveTo(x + r, y); haze.arc(x, y, r, 0, 7); continue; }
    const v = flow(x / 420, y / 420, t), edge = Math.min(x, w - x, h - y) / 130, d = (v - 0.46) * 2.6 + Math.max(0, 1 - edge) * 0.3, l = (0.42 - v) * 2.8;
    if (d > 0.05) { const r = gap * 0.74 * Math.min(1, Math.sqrt(d)); dark.moveTo(x + r, y); dark.arc(x, y, r, 0, 7); }
    else if (l > 0.05) { const r = gap * 0.5 * Math.min(1, Math.sqrt(l)); light.moveTo(x + r, y); light.arc(x, y, r, 0, 7); }
  }
  c.fillStyle = '#8f0a22'; c.fill(dark); c.fillStyle = '#ff6f82'; c.fill(light);
  c.beginPath(); c.moveTo(0, 0); for (let x = 0; x <= w; x += 6) c.lineTo(x, top(x)); c.lineTo(w, 0); c.closePath();
  c.save(); c.clip(); c.fillStyle = '#f9d5da'; c.fillRect(0, 0, w, h); c.fillStyle = '#ef9aa6'; c.fill(haze); c.restore();
  c.beginPath(); for (let x = 0; x <= w; x += 6) x ? c.lineTo(x, top(x)) : c.moveTo(x, top(x)); c.lineWidth = 2; c.strokeStyle = '#120a0c'; c.stroke();
}
