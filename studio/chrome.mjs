// Headless Chrome over the DevTools protocol, with nothing installed: Node's own WebSocket and a
// static server for the repo. Used by stills.mjs and render.mjs.
import { spawn } from 'node:child_process';
import { createServer } from 'node:http';
import { existsSync, mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DOT, LETTERS, LLAMA, WORDMARK_BOX } from './brand.mjs';

const ROOT = fileURLToPath(new URL('..', import.meta.url));
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.wasm': 'application/wasm', '.png': 'image/png', '.txt': 'text/plain; charset=utf-8' };

function chromePath() {
  const cache = join(homedir(), 'Library/Caches/ms-playwright'), found = [process.env.CHROME, '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium'];
  if (existsSync(cache)) for (const d of readdirSync(cache).filter((n) => n.startsWith('chromium-'))) found.unshift(join(cache, d, 'chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing'));
  const hit = found.find((p) => p && existsSync(p));
  if (!hit) throw new Error('No Chrome found. Set CHROME to its path.');
  return hit;
}

/** Serves the repo on a free port. Brand paths replace {{NAME}} in studio pages. */
export async function serve() {
  const vars = { LLAMA, LETTERS, DOT, WORDMARK_BOX };
  const server = createServer(async (req, res) => {
    const path = normalize(decodeURIComponent(new URL(req.url, 'http://x').pathname));
    try {
      let body = await readFile(join(ROOT, path));
      if (path.startsWith('/studio/') && path.endsWith('.html')) body = body.toString().replace(/{{(\w+)}}/g, (_, k) => vars[k]);
      res.writeHead(200, { 'content-type': TYPES[extname(path)] ?? 'application/octet-stream' }); res.end(body);
    } catch { res.writeHead(404); res.end(); }
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  return { url: `http://127.0.0.1:${server.address().port}`, close: () => server.close() };
}

/** Opens one page and waits for `ready` to hold. Returns `eval(js)`, `png(options)`, `film(fn)` and `close()`. */
export async function open(url, { width, height, scale = 1, ready = "document.title === 'ready'" }) {
  const dir = mkdtempSync(join(tmpdir(), 'studio-'));
  const proc = spawn(chromePath(), ['--headless=new', '--remote-debugging-port=0', `--user-data-dir=${dir}`, '--no-first-run', '--hide-scrollbars', `--window-size=${width},${height + 160}`, '--force-color-profile=srgb', '--use-angle=metal', 'about:blank'], { stdio: ['ignore', 'ignore', 'pipe'] });
  const endpoint = await new Promise((ok, no) => { let log = ''; proc.stderr.on('data', (d) => { log += d; const m = log.match(/ws:\/\/\S+/); if (m) ok(m[0]); }); proc.on('exit', () => no(new Error(log))); });
  const list = await (await fetch(`http://${new URL(endpoint).host}/json`)).json();
  const ws = new WebSocket(list.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => { ws.onopen = r; });
  let id = 0, frame = null; const wait = new Map();
  ws.onmessage = ({ data }) => { const m = JSON.parse(data); if (m.method === 'Page.screencastFrame') { send('Page.screencastFrameAck', { sessionId: m.params.sessionId }); frame?.(Buffer.from(m.params.data, 'base64'), m.params.metadata.timestamp); return; } const w = wait.get(m.id); if (!w) { if (m.method === 'Runtime.exceptionThrown') console.error('page error:', m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text); return; } wait.delete(m.id); m.error ? w.no(new Error(m.error.message)) : w.ok(m.result); };
  const send = (method, params = {}) => new Promise((ok, no) => { wait.set(++id, { ok, no }); ws.send(JSON.stringify({ id, method, params })); });
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: scale, mobile: false });
  await send('Page.navigate', { url });
  const run = async (expression) => { const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text); return r.result.value; };
  for (let i = 0; ; i++) { if (await run(ready)) break; if (i > 200) throw new Error(`${url} never became ready`); await new Promise((r) => setTimeout(r, 50)); }
  return {
    eval: run,
    png: async (o = {}) => Buffer.from((await send('Page.captureScreenshot', { format: 'png', optimizeForSpeed: true, ...o })).data, 'base64'),
    /** Films the page in real time while `act` runs. Calls `onFrame(jpeg, seconds)`. */
    film: async (onFrame, act) => { frame = onFrame; await send('Page.startScreencast', { format: 'jpeg', quality: 92, maxWidth: width * scale, maxHeight: height * scale, everyNthFrame: 1 }); try { return await run(act); } finally { await send('Page.stopScreencast'); frame = null; } },
    close: async () => { ws.close(); const gone = new Promise((r) => proc.on('exit', r)); proc.kill(); await gone; rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); },
  };
}
