#!/usr/bin/env node
// Renders studio/reel.html to studio/out/llama-blood-v1.mp4, frame by frame.
//
//   node studio/film.mjs                  film the site (needed once)
//   node studio/render.mjs                full render, 1920x1080 at 60 fps, with sound
//   node studio/render.mjs --at 2.5,13    stills at those seconds, into studio/out/
//   node studio/render.mjs --preview      serve the reel and print its address
import { spawn, spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { open, serve } from './chrome.mjs';
import { CUT, FPS, H, W } from './timeline.js';

const out = fileURLToPath(new URL('out/', import.meta.url)), FFMPEG = process.env.FFMPEG ?? 'ffmpeg', WORKERS = 5;
if (!existsSync(`${out}page/index.json`)) throw new Error('Run node studio/film.mjs first.');
mkdirSync(out, { recursive: true });
const site = await serve(), at = process.argv.indexOf('--at');
const reel = () => open(`${site.url}/studio/reel.html`, { width: W, height: H });

if (process.argv.includes('--preview')) console.log(`${site.url}/studio/reel.html?play`);
else if (at > 0) {
  const page = await reel();
  for (const t of process.argv[at + 1].split(',')) { await page.eval(`draw(${+t})`); writeFileSync(`${out}still-${t}.png`, await page.png()); }
  await page.close(); site.close();
} else {
  const total = Math.round(CUT.end * FPS), each = Math.ceil(total / WORKERS), t0 = performance.now();
  const parts = await Promise.all(Array.from({ length: WORKERS }, async (_, w) => {
    const file = `${out}part-${w}.mp4`, page = await reel();
    const enc = spawn(FFMPEG, ['-v', 'error', '-y', '-f', 'image2pipe', '-framerate', `${FPS}`, '-c:v', 'png', '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '10', '-pix_fmt', 'yuv444p', file], { stdio: ['pipe', 'inherit', 'inherit'] });
    const done = new Promise((ok, no) => enc.on('exit', (code) => (code ? no(new Error(`ffmpeg ${code}`)) : ok())));
    for (let f = w * each; f < Math.min(total, (w + 1) * each); f++) { await page.eval(`draw(${f / FPS})`); if (!enc.stdin.write(await page.png())) await new Promise((r) => enc.stdin.once('drain', r)); }
    enc.stdin.end(); await done; await page.close();
    return file;
  }));
  site.close();
  const { score } = await import('./score.mjs'); writeFileSync(`${out}score.wav`, score());
  writeFileSync(`${out}parts.txt`, parts.map((p) => `file '${p}'\n`).join(''));
  const r = spawnSync(FFMPEG, ['-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', `${out}parts.txt`, '-i', `${out}score.wav`, '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-vf', 'scale=out_color_matrix=bt709', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', '-t', `${CUT.end}`, `${out}llama-blood-v1.mp4`], { stdio: 'inherit' });
  if (r.status) process.exit(r.status);
  for (const p of [...parts, `${out}parts.txt`]) rmSync(p);
  console.log(`studio/out/llama-blood-v1.mp4  ${total} frames in ${((performance.now() - t0) / 1000).toFixed(0)} s`);
}
