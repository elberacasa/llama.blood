// The IV line. One path from the bag's port, through the drip chamber, down the gutter to the
// bedside. Blood follows your scroll, and each token sends a bubble down it.
import { $, calm } from './lib.js';

export function line() {
  const svg = $('line'), paths = [...svg.querySelectorAll('path')], blood = svg.querySelector('.line-blood'), drops = svg.querySelector('.line-drops');
  let total = 0, table = [], filled = 0, live = [];
  const box = (el) => { const r = el.getBoundingClientRect(); return { l: r.left + scrollX, t: r.top + scrollY, r: r.right + scrollX, b: r.bottom + scrollY, x: r.left + scrollX + r.width / 2 }; };

  function lay() {
    const bag = box($('top')), ch = box($('chamber')), stand = box(document.querySelector('.stand')), dripEnd = box($('drip')).b, rack = box($('rack'));
    const mid = document.documentElement.clientWidth / 2, gut = parseFloat(getComputedStyle($('spin')).paddingLeft);
    const x = Math.max(9, gut * 0.36), r = Math.min(40, x + 12), y0 = bag.b + 64, bend = bag.b + 118, out = innerWidth <= 860 ? stand.b + 34 : dripEnd - 44; // narrow: leave for the gutter before the text
    const right = ch.x > mid ? 1 : -1;
    const d = `M${mid} ${y0}V${bend - r}q0 ${r} ${r * right} ${r}H${ch.x - r * right}q${r * right} 0 ${r * right} ${r}V${ch.t + 1}`
      + `M${ch.x} ${innerWidth <= 860 ? ch.b : stand.b + 8}V${out - r}q0 ${r} ${-r} ${r}H${x + r}q${-r} 0 ${-r} ${r}V${rack.t - r + 3}q0 ${r} ${r} ${r}H${rack.l + 4}`;
    svg.style.height = `${rack.t + 40}px`;
    for (const p of paths) p.setAttribute('d', d);
    total = blood.getTotalLength(); table = [];
    for (let s = 0; s <= total; s += 24) { const p = blood.getPointAtLength(s); table.push([Math.max(p.y, table.at(-1)?.[0] ?? 0), s]); }
    follow();
  }
  const lengthAt = (y) => { let a = 0, b = table.length - 1; while (a < b) { const m = (a + b + 1) >> 1; table[m][0] <= y ? (a = m) : (b = m - 1); } return table[a]?.[1] ?? 0; };
  function follow() {
    filled = calm.matches ? total : lengthAt(scrollY + innerHeight * 0.72);
    blood.style.strokeDasharray = `${filled} ${total + 10}`;
    svg.classList.toggle('dry', filled < 1);
  }
  addEventListener('scroll', follow, { passive: true });
  new ResizeObserver(lay).observe(document.body);
  document.fonts.ready.then(lay);

  let last = 0, id = 0;
  const run = (t) => {
    const dt = Math.min(0.05, (t - last) / 1000); last = t;
    live = live.filter((o) => {
      o.s += 460 * dt;
      if (o.s > filled - 6) { o.el.remove(); return false; }
      const p = blood.getPointAtLength(o.s); o.el.setAttribute('cx', p.x); o.el.setAttribute('cy', p.y);
      return true;
    });
    id = live.length ? requestAnimationFrame(run) : 0;
  };
  return {
    drop() {
      if (calm.matches || live.length > 12 || !total) return;
      const el = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      el.setAttribute('r', 2.4); drops.append(el);
      live.push({ el, s: lengthAt(scrollY - 40) });
      if (!id) { last = performance.now(); id = requestAnimationFrame(run); }
    },
  };
}
