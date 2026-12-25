#!/usr/bin/env node
// Films the real site for the reel: from the bag, down the tube, to a live answer at the bedside.
// Real time, nothing sped up. Writes studio/out/page/.
import { mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { open, serve } from './chrome.mjs';

const site = await serve(), dir = new URL('out/page/', import.meta.url);
rmSync(dir, { recursive: true, force: true }); mkdirSync(dir, { recursive: true });
const page = await open(`${site.url}/web/index.html`, { width: 1920, height: 1080, ready: "document.getElementById('live-foot')?.textContent.startsWith('wrote')" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// one slow pass first, so every section has loaded and its recordings have played
await page.eval(`(async () => { document.documentElement.style.scrollBehavior = 'auto'; for (let y = 0; y < document.body.scrollHeight; y += 700) { scrollTo(0, y); await new Promise((r) => setTimeout(r, 110)); } })()`);
await sleep(3500); await page.eval('scrollTo(0, 0)'); await sleep(900);

const frames = [];
const cue = await page.film((jpeg, t) => frames.push({ jpeg, t }), `(async () => {
  const mon = document.querySelector('.monitor'), to = mon.getBoundingClientRect().top + scrollY - 60, t0 = performance.now(), ease = (x) => x < .5 ? 4 * x ** 3 : 1 - (-2 * x + 2) ** 3 / 2;
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  await wait(350);
  await new Promise((done) => { const s = performance.now(), go = (n) => { const k = Math.min(1, (n - s) / 2050); scrollTo(0, to * ease(k)); k < 1 ? requestAnimationFrame(go) : done(); }; requestAnimationFrame(go); });
  await wait(150); document.querySelector('.starters button').click(); const zoom = (performance.now() - t0) / 1000 + 0.3;
  await wait(1500); const r = document.querySelector('.vitals p').getBoundingClientRect();
  return { zoom, focus: [r.left + 60, r.top + 30], rate: document.getElementById('v-decode').textContent, foot: document.getElementById('bed-status').textContent };
})()`);
const t0 = frames[0].t;
writeFileSync(new URL('index.json', dir), JSON.stringify({ ...cue, frames: frames.map((f, i) => { const name = `${String(i).padStart(4, '0')}.jpg`; writeFileSync(new URL(name, dir), f.jpeg); return { t: +(f.t - t0).toFixed(4), name }; }) }));
console.log(`${frames.length} frames over ${(frames.at(-1).t - t0).toFixed(2)} s`, cue);
await page.close(); site.close();
