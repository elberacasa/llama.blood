import { $, barcode, copyText, tabs } from './lib.js';
import { bag } from './bag.js';
import { drip } from './drip.js';
import { line } from './line.js';
import { sound, soundSwitch } from './sound.js';
import { spin } from './spin.js';
import { crossmatch } from './crossmatch.js';
import { source } from './source.js';
import { lab } from './lab.js';
import { bedside } from './bedside.js';

const ROUTES = {
  agent: $('route-text').textContent,
  terminal: `git clone https://github.com/elberacasa/llama.blood && cd llama.blood
blood pkg fetch
blood build llama.cli.main --lto thin --opt 3 -o target/llama-blood
./target/llama-blood run model.gguf --chat -p "hello" --stats`,
  tab: 'Nothing to install. The engine is already in this tab, writing\nthe text beside this. Pick a bigger model at the bedside, or\ndrop your own .gguf anywhere on the page.',
};

for (const svg of document.querySelectorAll('.barcode')) barcode(svg, svg.dataset.code);
soundSwitch();

const copy = $('route-copy');
let route = 'agent';
tabs(document.querySelector('.q-route .tabs'), (b) => {
  route = b.dataset.route;
  $('route-text').textContent = ROUTES[route];
  $('p-route').setAttribute('aria-labelledby', b.id);
  copy.textContent = route === 'tab' ? 'go there' : 'copy';
});
copy.addEventListener('click', () => (route === 'tab' ? $('bedside').scrollIntoView() : copyText(copy, ROUTES[route])));
$('give-copy').addEventListener('click', (e) => copyText(e.currentTarget, ROUTES.agent));

const fluid = bag(), tube = line();
drip((word) => { if (/\S/.test(word)) { fluid.drop(); tube.drop(); sound.drip(); } });
spin(); crossmatch(); source(); lab(); bedside();

// Proof, not a promise: every host this page has fetched from.
const hosts = new Set();
new PerformanceObserver((list) => {
  for (const e of list.getEntries()) hosts.add(new URL(e.name).host);
  hosts.delete(location.host); hosts.delete('');
  $('net-proof').textContent = hosts.size ? `Besides its own server, this page has fetched from: ${[...hosts].join(', ')}.` : 'This page has only talked to its own server.';
}).observe({ type: 'resource', buffered: true });
