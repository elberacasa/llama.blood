#!/usr/bin/env node
// Stamps the brand paths into studio/template.html and writes web/index.html. Nothing else is
// generated: web/ has no bundler, and what you read there is what the browser runs.
import { readFileSync, writeFileSync } from 'node:fs';
import { LLAMA, LETTERS, DOT, WORDMARK_BOX } from './brand.mjs';

const vars = { LLAMA, LETTERS, DOT, WORDMARK_BOX };
const html = readFileSync(new URL('template.html', import.meta.url), 'utf8').replace(/{{(\w+)}}/g, (_, k) => vars[k]);
writeFileSync(new URL('../web/index.html', import.meta.url), html);
console.log(`web/index.html ${html.length.toLocaleString()} bytes`);
