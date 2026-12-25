#!/usr/bin/env node
// The mark. An `l` is already a llama's neck, so the first one gets ears and a snout, and the dot
// is a drop. The other letters are Archivo ExtraCondensed Black outlines (OFL), in letters.txt.
//
//   node studio/brand.mjs      writes web/icon.svg and web/wordmark.svg
import { readFileSync, writeFileSync } from 'node:fs';

export const INK = '#120a0c', RED = '#d8102f';
export const LLAMA = 'M195 0H33V-520C33 -556 14 -572 -22 -572H-96C-138 -572 -160 -598 -160 -636C-160 -678 -134 -702 -92 -709L34 -730C22 -790 34 -862 78 -902C108 -866 118 -800 112 -742H124C122 -800 142 -866 190 -898C212 -846 210 -780 195 -726ZM52 -676A19 19 0 1 0 52 -638A19 19 0 1 0 52 -676Z';
export const LETTERS = readFileSync(new URL('letters.txt', import.meta.url), 'utf8').trim();

/** A drop standing on `base`, `r` wide at the belly and `h` tall. */
export function drop(cx, base, r, h) {
  const cy = base - r, tip = base - h, a = Math.acos(r / (cy - tip));
  const x = (r * Math.sin(a)).toFixed(1), y = (cy - r * Math.cos(a)).toFixed(1);
  return `M${cx} ${tip}L${cx + +x} ${y}A${r} ${r} 0 1 1 ${cx - +x} ${y}Z`;
}
export const DOT = drop(2032, 12, 84, 250);
export const WORDMARK_BOX = '-160 -905 4176 920';

export const wordmark = (ink = INK, red = RED) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="${WORDMARK_BOX}"><title>llama.blood</title><path fill="${ink}" fill-rule="evenodd" d="${LLAMA}${LETTERS}"/><path fill="${red}" d="${DOT}"/></svg>`;
export const icon = (rx = 224) =>
  `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><rect width="1024" height="1024" rx="${rx}" fill="${RED}"/><g fill="#fff"><path fill-rule="evenodd" transform="translate(588 1112) scale(1.2)" d="${LLAMA}"/><path d="${drop(330, 832, 118, 350)}"/></g></svg>`;

if (import.meta.url === `file://${process.argv[1]}`) {
  writeFileSync(new URL('../web/icon.svg', import.meta.url), icon());
  writeFileSync(new URL('../web/wordmark.svg', import.meta.url), wordmark());
}
