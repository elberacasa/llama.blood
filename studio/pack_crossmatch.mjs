#!/usr/bin/env node
// Turns the round log of an instrumented CLI into web/data/crossmatch.json.
//
//   cp -R core cli wasm workspace.blood package.lock /tmp/trace && cd /tmp/trace
//   patch -p1 < studio/crossmatch.patch && blood build llama.cli.main --lto thin --opt 3 -o trace
//   ./trace run SmolLM2-1.7B-Instruct-Q4_K_M.gguf --draft SmolLM2-135M-Instruct-Q8_0.gguf \
//     --draft-tokens 3 --chat --greedy --stats -n 128 -p "<prompt in scripts/demo.sh>" 2> rounds.log
//   node studio/pack_crossmatch.mjs rounds.log web/data/crossmatch.json
//
// The patch only prints; it changes no arithmetic. The repo's own core and cli are never touched.
import { readFileSync, writeFileSync } from 'node:fs';

const [log, out] = process.argv.slice(2);
const lines = readFileSync(log, 'utf8').split('\n');
const rounds = lines.filter((l) => l.startsWith('@@ ')).map((l) => JSON.parse(l.slice(3)));
const sum = (k) => rounds.reduce((n, r) => n + (Array.isArray(r[k]) ? r[k].length : r[k]), 0);
const stats = lines.find((l) => l.startsWith('[stats]'));
const [, accepted, proposed] = stats.match(/\((\d+)\/(\d+),/).map(Number);
if (sum('accepted') !== accepted || sum('proposed') !== proposed) throw new Error('rounds do not add up to [stats]');
writeFileSync(out, JSON.stringify({
  target: 'SmolLM2-1.7B-Instruct Q4_K_M', draft: 'SmolLM2-135M-Instruct Q8_0', k: 3,
  prompt: 'Write a clean Python function to compute the Fibonacci sequence using memoization and explain its time complexity.',
  tokens: sum('emitted'), passes: rounds.length, accepted, proposed,
  rounds: rounds.map((r) => [r.draft, r.accepted, r.emitted]),
}));
console.log(`${rounds.length} rounds, ${sum('emitted')} tokens, ${accepted}/${proposed} accepted`);
