#!/usr/bin/env node
// node studio/stills.mjs      writes web/card.png (1200x630) and web/apple-touch-icon.png (180x180)
import { writeFileSync } from 'node:fs';
import { icon } from './brand.mjs';
import { open, serve } from './chrome.mjs';

const site = await serve(), web = new URL('../web/', import.meta.url);
const touch = `data:text/html,${encodeURIComponent(`<title>ready</title><style>*{margin:0}svg{display:block;width:180px}</style>${icon(0)}`)}`;
await Promise.all([[`${site.url}/studio/card.html`, 1200, 630, 'card.png'], [touch, 180, 180, 'apple-touch-icon.png']].map(async ([url, width, height, name]) => {
  const page = await open(url, { width, height });
  writeFileSync(new URL(name, web), await page.png({ optimizeForSpeed: false })); await page.close();
  console.log(`web/${name} ${width}x${height}`);
}));
site.close();
