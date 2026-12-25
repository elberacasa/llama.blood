// The reel's sound, synthesised from nothing: a heart, a monitor, a printer, a centrifuge.
// Reads the same timeline as the picture. Returns a 48 kHz stereo WAV.
import { readFileSync } from 'node:fs';
import { BEAT, CUT, LINE_EVERY, ROUND_EVERY, SPIN, STAMP, TOSS, WORDS } from './timeline.js';

const SR = 48000, TAU = Math.PI * 2;
const json = (p) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'));

export function score() {
  const n = Math.round(CUT.end * SR), L = new Float32Array(n), R = new Float32Array(n);
  let seed = 7; const noise = () => { seed = (seed * 16807) % 2147483647; return (seed / 1073741823.5) - 1; };
  /** Adds `f(seconds)` at `t` for `dur`, panned from -1 to 1. */
  const add = (t, dur, vol, f, pan = 0) => { const a = Math.round(t * SR), l = vol * Math.min(1, 1 - pan), r = vol * Math.min(1, 1 + pan); for (let i = 0; i < dur * SR && a + i < n; i++) { if (a + i < 0) continue; const v = f(i / SR); L[a + i] += v * l; R[a + i] += v * r; } };
  const sweep = (from, to, fall) => (s) => Math.sin(TAU * (to * s + ((from - to) / fall) * (1 - Math.exp(-s * fall))));
  const thump = (t, vol = 1, from = 150, to = 44) => { const w = sweep(from, to, 26); add(t, 0.32, vol, (s) => w(s) * Math.exp(-s * 11) * Math.min(1, s * 900)); };
  const heart = (t, vol) => { thump(t, vol, 120, 46); thump(t + 0.155, vol * 0.55, 95, 40); };
  const beep = (t, vol, f = 880, dur = 0.085) => add(t, dur + 0.03, vol, (s) => (Math.sin(TAU * f * s) + 0.2 * Math.sin(TAU * f * 2 * s)) * Math.min(1, s * 500) * Math.min(1, Math.max(0, (dur - s) * 220 + 1) ** 1) * (s < dur ? 1 : Math.exp(-(s - dur) * 200)));
  const hiss = (t, dur, vol, bright, env, pan) => { let lp = 0, prev = 0; add(t, dur, vol, (s) => { const x = noise(); lp += (x - lp) * (typeof bright === 'function' ? bright(s) : bright); const hp = lp - prev * 0.6; prev = lp; return hp * env(s); }, pan); };
  const slam = (t, vol = 1) => { thump(t, vol, 190, 38); hiss(t, 0.14, vol * 0.55, 0.45, (s) => Math.exp(-s * 34)); };
  const plink = (t, f, vol, pan) => { const w = (s) => Math.sin(TAU * (f * s + f * 1.6 * s * s)); add(t, 0.16, vol, (s) => w(s) * Math.exp(-s * 30) * Math.min(1, s * 1500), pan); };
  const pluck = (t, f, vol, dur = 0.22) => { let lp = 0; add(t, dur, vol, (s) => { const saw = 2 * ((f * s) % 1) - 1, sq = (f * s * 0.5) % 1 < 0.5 ? 0.6 : -0.6; lp += (saw * 0.6 + sq - lp) * (0.03 + 0.16 * Math.exp(-s * 18)); return lp * Math.exp(-s * 8) * Math.min(1, s * 400); }); };
  const stab = (t, notes, vol) => notes.forEach((f, i) => { let lp = 0; add(t, 0.7, vol, (s) => { const v = (2 * ((f * s) % 1) - 1) + (2 * ((f * 1.006 * s) % 1) - 1); lp += (v - lp) * (0.02 + 0.2 * Math.exp(-s * 9)); return lp * Math.exp(-s * 5.5) * Math.min(1, s * 300); }, (i - 1) * 0.35); });

  // the pulse runs under everything, and the monitor counts it at the top
  for (let t = 0; t < CUT.end - 0.6; t += BEAT) { const quiet = t >= CUT.spin + SPIN.land - 0.5 && t < CUT.spin + SPIN.land; if (!quiet) heart(t, t < CUT.bag ? 0.85 : 0.6); if (t < CUT.bag || t >= CUT.give + 2) beep(t, 0.1); }
  WORDS.forEach(([t], i) => slam(t, i === 3 ? 1 : 0.7));

  // bass, one root per scene; hats on the off-beat
  const roots = [[CUT.bag, 55], [CUT.receipts, 55], [CUT.spin, 43.65], [CUT.spin + SPIN.done, 49], [CUT.match, 55], [CUT.page, 65.41], [CUT.page + 2, 49], [CUT.give, 55]];
  for (let t = CUT.bag, i = 0; t < CUT.give + 2; t += BEAT / 2, i++) {
    if (t > CUT.spin + SPIN.up && t < CUT.spin + SPIN.land) continue;
    const f = roots.findLast(([a]) => t >= a - 0.001)[1]; pluck(t, f * [1, 1, 2, 1, 1, 1.5, 2, 1][i % 8], 0.34);
    if (i % 2) hiss(t, 0.05, 0.16, 0.9, (s) => Math.exp(-s * 90), 0.3);
  }
  slam(CUT.bag + 0.35, 0.8); stab(CUT.bag + 0.5, [220, 261.63, 329.63], 0.1);
  hiss(CUT.bag - 0.2, 0.9, 0.35, (s) => 0.02 + s * 0.12, (s) => Math.sin(Math.min(1, s / 0.9) * Math.PI) ** 2);

  // printer: a burst per line, a bell on every zero
  readFileSync(new URL('receipts.txt', import.meta.url), 'utf8').trimEnd().split('\n').forEach((l, i) => { const t = CUT.receipts + i * LINE_EVERY; hiss(t, 0.06, 0.3, 0.7, (s) => (Math.sin(TAU * 210 * s) > 0 ? 1 : 0.2) * Math.exp(-s * 26), 0.35); if (/alloc|Verified/.test(l)) beep(t + 0.14, 0.09, 1318.5, 0.05); });

  // centrifuge: wind up, let go, silence, then a tick per token
  { let ph = 0, lp = 0; const d = SPIN.land - SPIN.up; add(CUT.spin + SPIN.up, d, 0.34, (s) => { const k = s / d; ph += (48 + 620 * k * k * k) / SR; const v = 2 * (ph % 1) - 1; lp += (v + noise() * k * 0.9 - lp) * (0.04 + 0.32 * k); return lp * Math.min(1, s * 3) * Math.min(1, (d - s) * 40); }); }
  slam(CUT.spin + SPIN.land, 0.9); beep(CUT.spin + SPIN.land + 0.02, 0.1, 1760, 0.2);
  { const steps = json('../web/data/spin.json').steps.length - 4, d = SPIN.done - SPIN.run; for (let i = 0; i < steps; i++) plink(CUT.spin + SPIN.run + (i / steps) * d, 620 + i * 16, 0.13, Math.sin(i) * 0.5); }
  slam(CUT.spin + SPIN.done, 1); stab(CUT.spin + SPIN.done, [196, 246.94, 293.66], 0.12);

  // cross-match: matches climb, a clump drops
  const scale = [440, 523.25, 587.33, 659.25, 783.99, 880];
  json('../web/data/crossmatch.json').rounds.forEach((r, i) => { const t = CUT.match + i * ROUND_EVERY, whole = r[1] === r[0].length; if (whole) plink(t, scale[i % 6], 0.16, (i / 37) * 1.4 - 0.7); else { thump(t, 0.3, 240, 90); plink(t, 220, 0.1); } });
  slam(CUT.match + STAMP, 1); stab(CUT.match + STAMP, [220, 277.18, 329.63], 0.12);

  // the page: down the tube, a click, and a whole story in a tenth of a second
  hiss(CUT.page + 0.35, 2.1, 0.5, (s) => 0.02 + 0.25 * Math.sin((s / 2.1) * Math.PI) ** 2, (s) => Math.sin((s / 2.1) * Math.PI) ** 2);
  const click = CUT.page + 2.57; hiss(click, 0.02, 0.5, 0.9, (s) => Math.exp(-s * 300)); for (let i = 0; i < 60; i++) plink(click + 0.03 + i * 0.0021, 700 + i * 22, 0.06, Math.sin(i * 2) * 0.7);

  // give
  slam(CUT.give, 1); stab(CUT.give, [220, 261.63, 329.63], 0.13);
  { const w = sweep(300, 720, 5); add(CUT.give + TOSS + 0.1, 0.3, 0.1, (s) => w(s) * Math.sin(Math.min(1, s / 0.3) * Math.PI)); } plink(CUT.give + TOSS + 0.68, 900, 0.4); thump(CUT.give + TOSS + 0.68, 0.5);
  stab(CUT.end - 1, [110, 220, 329.63], 0.1);

  const wav = Buffer.alloc(44 + n * 4), fade = 0.25 * SR;
  wav.write('RIFF', 0); wav.writeUInt32LE(36 + n * 4, 4); wav.write('WAVEfmt ', 8); wav.writeUInt32LE(16, 16); wav.writeUInt16LE(1, 20); wav.writeUInt16LE(2, 22); wav.writeUInt32LE(SR, 24); wav.writeUInt32LE(SR * 4, 28); wav.writeUInt16LE(4, 32); wav.writeUInt16LE(16, 34); wav.write('data', 36); wav.writeUInt32LE(n * 4, 40);
  for (let i = 0; i < n; i++) { const g = Math.min(1, (n - i) / fade) * 0.92; wav.writeInt16LE(Math.round(Math.tanh(L[i] * 1.15) * g * 32000), 44 + i * 4); wav.writeInt16LE(Math.round(Math.tanh(R[i] * 1.15) * g * 32000), 46 + i * 4); }
  return wav;
}
