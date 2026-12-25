#!/usr/bin/env node
// Fails if the site has drifted from the engine, the README or the files it needs.
//
//   node studio/check.mjs
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync } from 'node:fs';
import { dirname, join, normalize, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DOT, LETTERS, LLAMA, WORDMARK_BOX, icon, wordmark } from './brand.mjs';

const root = fileURLToPath(new URL('..', import.meta.url)), at = (p) => join(root, p), read = (p) => readFileSync(at(p), 'utf8');
let bad = 0; const check = (ok, what) => { if (!ok) { bad++; console.error(`FAIL  ${what}`); } };
const walk = (d) => readdirSync(at(d), { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(`${d}/${e.name}`) : [`${d}/${e.name}`]));

const html = read('web/index.html'), readme = read('README.md'), js = Object.fromEntries(readdirSync(at('web/js')).map((f) => [f, read(`web/js/${f}`)]));
const vars = { LLAMA, LETTERS, DOT, WORDMARK_BOX };

// generated files match their sources
check(html === read('studio/template.html').replace(/{{(\w+)}}/g, (_, k) => vars[k]), 'web/index.html is stale: run node studio/build_page.mjs');
check(read('web/icon.svg') === icon() && read('web/wordmark.svg') === wordmark(), 'web/*.svg are stale: run node studio/brand.mjs');
check(read('web/data/transformer.blood.txt') === read('core/transformer.blood'), 'web/data/transformer.blood.txt differs from core/transformer.blood: copy it again');
check(html.includes(`of ${read('core/transformer.blood').trimEnd().split('\n').length} lines`), 'the page gives the wrong length for core/transformer.blood');

// numbers match the wasm and the README
const bytes = readFileSync(at('web/llama.wasm')).length;
check(html.includes(`>${bytes}<`), `the bag label should read ${bytes}`);
check(['studio/card.html', 'studio/reel.html'].every((f) => read(f).includes(`${bytes.toLocaleString('en')} bytes`)), `the card and reel should read ${bytes.toLocaleString('en')} bytes`);
const plain = readme.replace(/,(?=\d{3})/g, ''), known = (n) => new RegExp(`(?<![\\d.])${n.replace(/,/g, '').replace('.', '\\.')}(?![\\d])`).test(plain);
const { LAB } = await import(`data:text/javascript,${encodeURIComponent(js['lab.js'].replace(/^import.*$/m, ''))}`);
for (const [name, ...nums] of LAB) for (const n of nums) check(known(n), `lab report: ${name} says ${n}, which is not in README.md`);
for (const n of ['7.1', '10.9', '122.9', '138.5', '79.5', '97.5', '58.0', '34.6', '19.6', '191', '411']) check(html.includes(n) && known(n), `${n} should be in both the page and README.md`);
const match = JSON.parse(read('web/data/crossmatch.json')), spin = JSON.parse(read('web/data/spin.json'));
check(html.includes(`${match.accepted} of ${match.proposed} accepted`) && html.includes(`${match.rounds.length} rounds`), 'the cross-match text differs from its recording');
check(match.rounds.reduce((n, r) => n + r[2].length, 0) === match.tokens, 'the cross-match rounds do not add up to its tokens');
check(html.includes(`all ${spin.steps.length} steps`), 'the centrifuge text differs from its recording');
check(spin.steps.every((s) => s.allowed === spin.sets[s.set].ids.length && spin.sets[s.set].ids.includes(s.id)), 'a centrifuge step chose a row that was not legal');

// everything the page asks for exists, will be committed, and nothing loads from elsewhere
const files = walk('web'), need = new Set();
for (const f of files.filter((p) => /\.(html|css|js)$/.test(p))) {
  const src = read(f), base = f.startsWith('web/js/') && !/worker/.test(f) ? 'web' : dirname(f);
  for (const [, p] of src.matchAll(/(?:href|src)="(\.\/[^"#]+)"/g)) need.add(normalize(join(base, p)));
  for (const [, p] of src.matchAll(/url\((\.\/[^)]+)\)/g)) need.add(normalize(join(base, p)));
  for (const [, p] of src.matchAll(/from '(\.\/[^']+)'/g)) need.add(normalize(join(dirname(f), p)));
  for (const [, p] of src.matchAll(/(?:fetch\(|local: )'(\.\/[^']+)'/g)) need.add(normalize(join('web', p)));
  for (const [, host] of src.matchAll(/https?:\/\/([\w.-]+)/g)) check(['github.com', 'huggingface.co', 'elberacasa.github.io', 'www.w3.org'].includes(host), `${f} mentions an unexpected host: ${host}`);
}
for (const p of need) check(existsSync(at(p)), `missing file: ${p}`);
if (existsSync(at('.git'))) for (const p of need) { let ignored = true; try { execFileSync('git', ['check-ignore', '-q', '--no-index', p], { cwd: root }); } catch { ignored = false; } check(!ignored, `${p} is git-ignored, so the deployed site would not have it`); }
for (const [f, src] of Object.entries(js)) for (const [, id] of src.matchAll(/\$\('([\w-]+)'\)/g)) check(html.includes(`id="${id}"`), `js/${f} looks for #${id}, which is not in the page`);

if (bad) { console.error(`${bad} problem${bad > 1 ? 's' : ''}`); process.exit(1); }
console.log(`ok: site matches core, README and wasm (${need.size} files, ${relative(root, at('web'))}/)`);
