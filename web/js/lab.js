// Every figure is copied from the receipts in README.md. studio/check.mjs fails if one drifts.
import { $ } from './lib.js';

// name, tg128, llama.cpp tg128, pp128, mmap load ms
export const LAB = [
  ['SmolLM2-135M Q8_0', '418.5', '514.6', '1,515.0', '4.8'],
  ['Qwen2.5-0.5B Q4_K_M', '193.6', '293.6', '685.7', '14.4'],
  ['Qwen3-0.6B Q8_0', '167.0', '238.9', '591.1', '14.6'],
  ['Llama-3.2-1B Q4_K_M', '122.3', '179.7', '371.8', '18.9'],
  ['SmolLM2-1.7B Q4_K_M', '82.3', '101.9', '207.2', '12.1'],
  ['SmolLM2-1.7B with a 135M donor', '114.4', '101.9', '182.4', '17.0'],
];
export function lab() {
  $('lab-decode').innerHTML = LAB.map(([n, r, ref]) => {
    const x = r / ref, high = x > 1;
    return `<tr><th scope="row">${n}</th><td class="num res">${r}</td><td><span class="flag ${high ? 'high' : 'low'}" title="${high ? 'high' : 'low'}">${high ? 'H' : 'L'}</span></td><td class="num">${ref}</td><td class="gauge"><i style="--x:${x.toFixed(3)}"></i></td></tr>`;
  }).join('');
  $('lab-prefill').innerHTML = LAB.map(([n, , , pp, ms]) => `<tr><th scope="row">${n}</th><td class="num">${pp}</td><td class="num">${ms} ms</td><td class="num">0</td></tr>`).join('');
}
