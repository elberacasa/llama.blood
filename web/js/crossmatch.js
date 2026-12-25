// 37 recorded rounds of draft and verify. Smooth well: accepted. Clumped well: rejected, rewind.
import { $, calm, loop, watch } from './lib.js';
import { sound } from './sound.js';

const SLOW = 6, ALONE = 79.5, DONOR = 97.5; // tok/s, README receipts
const show = (t) => t.replace(/\n/g, '↵').replace(/ /g, '·');

export function crossmatch() {
  const plate = $('plate'), read = $('plate-read'), a = $('lane-a'), b = $('lane-b'), again = $('cross-play');
  let run = null, words = [], t = -1, na = 0, nb = 0, hover = -1, ended = false;

  const verdict = (r, i) => (i < r[1] ? 'ok' : i === r[1] ? 'no' : 'nil');
  function tell(i) {
    const r = run.rounds[i]; if (!r) return;
    read.innerHTML = '<ol></ol><p></p>';
    r[0].forEach((w, k) => {
      const li = document.createElement('li'), c = document.createElement('code'), v = document.createElement('span'), kind = verdict(r, k);
      c.textContent = show(w); v.textContent = { ok: 'match', no: 'reaction', nil: 'thrown away' }[kind]; v.className = kind; li.append(c, v); read.firstChild.append(li);
    });
    const own = r[2].at(-1);
    read.lastChild.append(r[1] === r[0].length ? 'All three match, and the pass yields one more: ' : 'The patient uses its own token: ', Object.assign(document.createElement('code'), { textContent: show(own) }), `. ${r[2].length} from one pass.`);
    plate.querySelector('.on')?.classList.remove('on'); plate.children[i].classList.add('on');
  }
  function start() { t = 0; na = nb = 0; ended = false; a.textContent = b.textContent = ''; for (const el of plate.children) el.classList.remove('done'); counts(); }
  function counts() {
    $('lane-a-n').textContent = `${na} big-model passes${na >= words.length ? ', done' : ''}`;
    $('lane-b-n').textContent = `${nb} big-model passes${nb >= run.rounds.length ? ', done' : ''}`;
  }
  function round(i, quiet) {
    const r = run.rounds[i], el = document.createElement('i'); el.textContent = r[2].join(''); b.append(el);
    plate.children[i].classList.add('done'); if (hover < 0) tell(i);
    if (!quiet) sound.well(r[1] === r[0].length);
  }
  async function load() {
    if (run) return;
    run = await (await fetch('./data/crossmatch.json')).json();
    words = run.rounds.flatMap((r) => r[2]);
    run.rounds.forEach((r, i) => {
      const el = document.createElement('div'); el.className = 'round'; el.setAttribute('role', 'listitem');
      el.setAttribute('aria-label', `Round ${i + 1}: ${r[1]} of ${r[0].length} accepted`);
      el.innerHTML = r[0].map((_, k) => { const v = verdict(r, k); return `<span class="well ${v}">${v === 'no' ? '<svg><use href="#clump"/></svg>' : ''}</span>`; }).join('');
      el.addEventListener('pointerenter', () => { hover = i; tell(i); });
      plate.append(el);
    });
    const lay = () => { const was = a.textContent; a.style.height = 'auto'; a.textContent = words.join(''); const h = a.offsetHeight; a.textContent = was; a.style.height = b.style.height = `${h}px`; };
    lay(); addEventListener('resize', lay);
    plate.addEventListener('pointerleave', () => { hover = -1; });
    if (calm.matches) finish();
  }
  function finish() { start(); a.textContent = words.join(''); na = words.length; run.rounds.forEach((_, i) => round(i, true)); nb = run.rounds.length; t = -1; ended = true; counts(); }

  let near = false;
  const debut = () => { if (near && run && t < 0 && !ended && !calm.matches) start(); };
  watch($('crossmatch'), (on) => { if (on) load().then(debut); }, '700px');
  watch($('crossmatch'), (on) => { near = on; debut(); }, '-45% 0px');
  again.addEventListener('click', async () => { await load(); calm.matches ? finish() : start(); });
  loop($('crossmatch'), (dt) => {
    if (t < 0 || !run) return;
    t += dt;
    const wa = Math.min(words.length, Math.floor((t * ALONE) / SLOW)), per = ((words.length / DONOR) * SLOW) / run.rounds.length, wb = Math.min(run.rounds.length, Math.floor(t / per));
    if (wa === na && wb === nb) return;
    if (wa > na) { a.append(words.slice(na, wa).join('')); na = wa; }
    while (nb < wb) round(nb++);
    a.scrollTop = a.scrollHeight; b.scrollTop = b.scrollHeight; counts();
    if (na >= words.length && nb >= run.rounds.length) { t = -1; ended = true; }
  });
}
