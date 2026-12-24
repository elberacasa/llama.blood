// Off-main-thread WebAssembly worker for `llama.blood` (`web/llama.wasm`).
// Zero host imports, zero unsafe, zero framework dependencies.

const CACHE_NAME = 'llama-blood-models-v1';
const FALLBACK_GZIP_BYTES = 111361;
const OUT_BUF_CAP = 8192;

const PRESET_URLS = [
  'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf',
  'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf',
];

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let ex = null;
let outPtr = 0;
let handle = 0n;
let modelInfo = null;
let loadedLabel = '';

let generating = false;
let stopRequested = false;
let downloadAbort = null;

// Conversation / KV continuation tracking
let lastSystem = '';
let lastStopReason = null;
let activeConstraint = { kind: 0, spec: '' };

// Active generation state driven via zero-clamping MessageChannel ticks
const stepChannel = new MessageChannel();
let genState = null;

// ── WASM Memory Helpers ──────────────────────────────────────────────────────────────────────
function wasmAlloc(len, align = 16) {
  if (len <= 0) return 0;
  const ptr = ex.blood_alloc(len, align) >>> 0;
  if (ptr === 0) throw new Error(`WASM out of memory allocating ${len.toLocaleString()} bytes`);
  return ptr;
}

function wasmFree(ptr, len) {
  if (ptr > 0 && len > 0) ex.blood_free(ptr, len);
}

function withBytes(bytes, fn) {
  if (!bytes || bytes.length === 0) return fn(0, 0);
  const ptr = wasmAlloc(bytes.length, 16);
  new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
  try {
    return fn(ptr, bytes.length);
  } finally {
    wasmFree(ptr, bytes.length);
  }
}

function withStr(str, fn) {
  return withBytes(encoder.encode(str), fn);
}

function readUtf8(ptr, len) {
  return decoder.decode(new Uint8Array(ex.memory.buffer, ptr, len));
}

function toSeedU64(seed) {
  const n = Number(seed);
  if (!Number.isFinite(n) || n < 0) return 42n;
  return BigInt.asUintN(64, BigInt(Math.floor(n)));
}

async function measureGzipBytes(rawBytes) {
  if (typeof CompressionStream === 'undefined') return FALLBACK_GZIP_BYTES;
  try {
    const cs = new CompressionStream('gzip');
    const writer = cs.writable.getWriter();
    writer.write(rawBytes);
    writer.close();
    const reader = cs.readable.getReader();
    let total = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      total += value.byteLength;
    }
    return total;
  } catch {
    return FALLBACK_GZIP_BYTES;
  }
}

async function listCachedUrls() {
  if (typeof caches === 'undefined') return [];
  try {
    const cache = await caches.open(CACHE_NAME);
    const hits = [];
    for (const url of PRESET_URLS) {
      const match = await cache.match(url);
      if (match) hits.push(url);
    }
    return hits;
  } catch {
    return [];
  }
}

// ── Initialization ───────────────────────────────────────────────────────────────────────────
async function handleInit() {
  const resp = await fetch('./llama.wasm');
  if (!resp.ok) throw new Error(`Failed to fetch llama.wasm (HTTP ${resp.status})`);
  const buf = await resp.arrayBuffer();
  const rawBytes = new Uint8Array(buf);

  const mod = await WebAssembly.compile(rawBytes);
  const imports = WebAssembly.Module.imports(mod);
  if (imports.length !== 0) {
    throw new Error(`Security gate failed: expected 0 host imports, found ${imports.length}`);
  }
  const inst = await WebAssembly.instantiate(mod, {});
  ex = inst.exports;
  outPtr = wasmAlloc(OUT_BUF_CAP, 16);

  const abiVersion = ex.ll_abi_version();
  const [wasmGzipBytes, cachedUrls] = await Promise.all([
    measureGzipBytes(rawBytes),
    listCachedUrls(),
  ]);

  self.postMessage({
    type: 'ready',
    abiVersion,
    importsCount: imports.length,
    wasmRawBytes: rawBytes.byteLength,
    wasmGzipBytes,
    cachedUrls,
  });
}

// ── Model Loading ────────────────────────────────────────────────────────────────────────────
function unloadCurrentModel() {
  stopRequested = true;
  generating = false;
  genState = null;
  if (handle !== 0n && ex) {
    ex.ll_free(handle);
    handle = 0n;
  }
  modelInfo = null;
  loadedLabel = '';
  lastSystem = '';
  lastStopReason = null;
  activeConstraint = { kind: 0, spec: '' };
}

function loadGgufBuffer(bytes, maxSeq, seed, label, fromCache) {
  unloadCurrentModel();
  self.postMessage({
    type: 'load_progress',
    phase: 'init',
    loaded: bytes.byteLength,
    total: bytes.byteLength,
    label,
  });

  const t0 = performance.now();
  const seqCap = Math.max(64, Math.min(8192, Number(maxSeq) || 2048));
  const seed64 = toSeedU64(seed);

  const newHandle = withBytes(bytes, (ptr, len) =>
    BigInt.asUintN(64, ex.ll_load(ptr, len, seqCap, seed64))
  );
  if (newHandle === 0n) {
    throw new Error(
      'Failed to load GGUF model. Supported architectures: Llama 2/3, Qwen2/2.5, SmolLM2, Mistral; quantizations: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K.'
    );
  }
  handle = newHandle;
  loadedLabel = label;

  const infoLen = ex.ll_model_info(handle, outPtr, OUT_BUF_CAP);
  if (infoLen <= 0) {
    unloadCurrentModel();
    throw new Error(`ll_model_info returned error code ${infoLen}`);
  }
  modelInfo = JSON.parse(readUtf8(outPtr, infoLen));
  const loadMs = performance.now() - t0;

  self.postMessage({
    type: 'model_loaded',
    label,
    fromCache,
    sizeBytes: bytes.byteLength,
    loadMs,
    info: modelInfo,
    pos: ex.ll_pos(handle),
  });
}

async function handleLoadUrl(msg) {
  const { url, label, maxSeq, seed } = msg;
  let bytes = null;
  let fromCache = false;

  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        self.postMessage({
          type: 'load_progress',
          phase: 'cache',
          loaded: 0,
          total: Number(cached.headers.get('Content-Length')) || 0,
          label,
        });
        const ab = await cached.arrayBuffer();
        bytes = new Uint8Array(ab);
        fromCache = true;
      }
    } catch {
      // Fall through to network download
    }
  }

  if (!bytes) {
    if (downloadAbort) downloadAbort.abort();
    downloadAbort = new AbortController();
    const { signal } = downloadAbort;

    self.postMessage({
      type: 'load_progress',
      phase: 'download',
      loaded: 0,
      total: 0,
      speedBps: 0,
      label,
    });

    const resp = await fetch(url, { signal });
    if (!resp.ok) throw new Error(`Download failed (HTTP ${resp.status})`);

    const total = Number(resp.headers.get('Content-Length')) || 0;
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;
    const tStart = performance.now();
    let lastEmit = tStart;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      const now = performance.now();
      if (now - lastEmit >= 50) {
        const elapsedSec = Math.max(0.001, (now - tStart) / 1000);
        self.postMessage({
          type: 'load_progress',
          phase: 'download',
          loaded,
          total,
          speedBps: loaded / elapsedSec,
          label,
        });
        lastEmit = now;
      }
    }
    downloadAbort = null;

    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }

    // Persist in Cache API for instant reload on subsequent visits
    if (typeof caches !== 'undefined') {
      try {
        const cache = await caches.open(CACHE_NAME);
        await cache.put(
          url,
          new Response(bytes, {
            headers: {
              'Content-Type': 'application/octet-stream',
              'Content-Length': String(bytes.byteLength),
            },
          })
        );
      } catch {
        // Ignore quota / private browsing cache errors
      }
    }
  }

  loadGgufBuffer(bytes, maxSeq, seed, label, fromCache);
  const cachedUrls = await listCachedUrls();
  self.postMessage({ type: 'cache_updated', cachedUrls });
}

async function handleLoadFile(msg) {
  const { file, maxSeq, seed } = msg;
  self.postMessage({
    type: 'load_progress',
    phase: 'read',
    loaded: 0,
    total: file.size || 0,
    label: file.name,
  });
  const ab = await file.arrayBuffer();
  loadGgufBuffer(new Uint8Array(ab), maxSeq, seed, file.name, false);
}

// ── Sampler & Constraint Controls ────────────────────────────────────────────────────────────
function applySampler(s) {
  if (handle === 0n) return;
  const temp = Number(s.temp ?? 0.7);
  const topK = Math.max(0, Math.floor(Number(s.topK ?? 40)));
  const topP = Number(s.topP ?? 0.9);
  const minP = Number(s.minP ?? 0.05);
  const repeatPenalty = Number(s.repeatPenalty ?? 1.1);
  const seed = toSeedU64(s.seed ?? 42);
  ex.ll_set_sampler(handle, temp, topK, topP, minP, repeatPenalty, seed);
}

function applyConstraint(kind, spec) {
  if (handle === 0n) {
    activeConstraint = { kind, spec };
    return { ok: true, compileMs: 0, rc: 0 };
  }
  const t0 = performance.now();
  const rc =
    kind === 0
      ? ex.ll_set_constraint(handle, 0, 0, 0)
      : withStr(spec, (ptr, len) => ex.ll_set_constraint(handle, kind, ptr, len));
  const compileMs = performance.now() - t0;
  if (rc === 0) {
    activeConstraint = { kind, spec };
    return { ok: true, compileMs, rc };
  }
  const errMsg =
    rc === -7
      ? kind === 1
        ? 'Invalid or unsupported JSON Schema syntax'
        : 'Invalid or unsupported regular expression'
      : rc === -6
      ? 'Invalid UTF-8 or constraint mode'
      : `Constraint compiler error (${rc})`;
  return { ok: false, compileMs, rc, error: errMsg };
}

// ── Chat Continuation Formatter (Warm KV Cache) ──────────────────────────────────────────────
function formatContinuationDelta(chatFormat, userText) {
  switch (chatFormat) {
    case 'chatml':
      return `<|im_end|>\n<|im_start|>user\n${userText}<|im_end|>\n<|im_start|>assistant\n`;
    case 'llama3':
      return `<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n${userText}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n`;
    case 'mistral':
      return `</s>[INST] ${userText} [/INST]`;
    default:
      return `\n${userText}\n`;
  }
}

// ── Streaming Decode Loop (MessageChannel-paced) ─────────────────────────────────────────────
stepChannel.port1.onmessage = () => {
  if (!generating || !genState || handle === 0n) return;

  if (stopRequested) {
    finishGeneration('stopped');
    return;
  }

  if (genState.generatedTokens >= genState.maxTokens) {
    finishGeneration('max_tokens');
    return;
  }

  const n = ex.ll_step(handle, outPtr, OUT_BUF_CAP);
  if (n < 0) {
    const reason =
      n === -1
        ? 'eos'
        : n === -2
        ? 'grammar'
        : n === -3
        ? 'context_full'
        : 'error';
    finishGeneration(reason, n);
    return;
  }

  const chunk = n > 0 ? readUtf8(outPtr, n) : '';
  genState.generatedTokens += 1;
  const elapsedSec = Math.max(0.0001, (performance.now() - genState.decodeStart) / 1000);
  const decodeTokPerSec = genState.generatedTokens / elapsedSec;
  const pos = ex.ll_pos(handle);

  self.postMessage({
    type: 'token',
    turnId: genState.turnId,
    text: chunk,
    generatedTokens: genState.generatedTokens,
    decodeTokPerSec,
    pos,
    ctx: modelInfo ? modelInfo.ctx : 0,
  });

  stepChannel.port2.postMessage(null);
};

function finishGeneration(reason, errorCode = 0) {
  const st = genState;
  generating = false;
  stopRequested = false;
  genState = null;
  lastStopReason = reason;

  if (!st) return;
  const decodeMs = performance.now() - st.decodeStart;
  const decodeTokPerSec =
    st.generatedTokens > 0 ? st.generatedTokens / Math.max(0.0001, decodeMs / 1000) : 0;
  const pos = handle !== 0n ? ex.ll_pos(handle) : 0;

  self.postMessage({
    type: 'done',
    turnId: st.turnId,
    reason,
    errorCode,
    generatedTokens: st.generatedTokens,
    decodeMs,
    decodeTokPerSec,
    pos,
    ctx: modelInfo ? modelInfo.ctx : 0,
  });
}

function handleGenerate(msg) {
  if (handle === 0n) {
    self.postMessage({ type: 'error', message: 'Load a GGUF model first.' });
    return;
  }
  if (generating) return;

  const { turnId, userText, systemText, sampler, constraint, forceReset } = msg;
  const cKind = constraint ? Number(constraint.kind) || 0 : 0;
  const cSpec = constraint ? String(constraint.spec || '') : '';
  const seed64 = toSeedU64(sampler?.seed ?? 42);

  // Compile or clear constraint if changed
  if (cKind !== activeConstraint.kind || cSpec !== activeConstraint.spec) {
    const cres = applyConstraint(cKind, cSpec);
    self.postMessage({
      type: 'constraint_status',
      ok: cres.ok,
      kind: cKind,
      compileMs: cres.compileMs,
      error: cres.error || null,
    });
    if (!cres.ok) {
      self.postMessage({
        type: 'done',
        turnId,
        reason: 'error',
        errorMessage: cres.error,
        generatedTokens: 0,
        decodeMs: 0,
        decodeTokPerSec: 0,
        pos: ex.ll_pos(handle),
        ctx: modelInfo.ctx,
      });
      return;
    }
  }

  applySampler(sampler || {});

  const currentPos = ex.ll_pos(handle);
  const canWarmContinue =
    !forceReset &&
    cKind === 0 &&
    currentPos > 0 &&
    lastStopReason === 'eos' &&
    systemText === lastSystem;

  const tPrefill0 = performance.now();
  let promptTokens = 0;

  if (canWarmContinue) {
    const delta = formatContinuationDelta(modelInfo.chat_format, userText);
    promptTokens = withStr(delta, (ptr, len) => ex.ll_prefill_text(handle, ptr, len));
  } else {
    ex.ll_reset(handle, seed64);
    const sysBytes = encoder.encode(systemText || '');
    const usrBytes = encoder.encode(userText || '');
    const sysPtr = sysBytes.length > 0 ? wasmAlloc(sysBytes.length, 16) : 0;
    const usrPtr = usrBytes.length > 0 ? wasmAlloc(usrBytes.length, 16) : 0;
    if (sysPtr) new Uint8Array(ex.memory.buffer, sysPtr, sysBytes.length).set(sysBytes);
    if (usrPtr) new Uint8Array(ex.memory.buffer, usrPtr, usrBytes.length).set(usrBytes);
    try {
      promptTokens = ex.ll_prefill_chat(handle, sysPtr, sysBytes.length, usrPtr, usrBytes.length);
    } finally {
      wasmFree(sysPtr, sysBytes.length);
      wasmFree(usrPtr, usrBytes.length);
    }
    lastSystem = systemText || '';
  }

  const prefillMs = performance.now() - tPrefill0;
  const posAfterPrefill = ex.ll_pos(handle);

  if (promptTokens < 0) {
    const errMsg =
      promptTokens === -3
        ? `Context window full (${posAfterPrefill} / ${modelInfo.ctx} tokens). Click Reset to start a fresh session.`
        : `Prefill failed with error code ${promptTokens}`;
    self.postMessage({
      type: 'done',
      turnId,
      reason: promptTokens === -3 ? 'context_full' : 'error',
      errorMessage: errMsg,
      generatedTokens: 0,
      decodeMs: 0,
      decodeTokPerSec: 0,
      pos: posAfterPrefill,
      ctx: modelInfo.ctx,
    });
    return;
  }

  const prefillTokPerSec = promptTokens / Math.max(0.0001, prefillMs / 1000);
  self.postMessage({
    type: 'prefill_done',
    turnId,
    promptTokens,
    prefillMs,
    prefillTokPerSec,
    warmKv: canWarmContinue,
    pos: posAfterPrefill,
    ctx: modelInfo.ctx,
  });

  generating = true;
  stopRequested = false;
  genState = {
    turnId,
    decodeStart: performance.now(),
    generatedTokens: 0,
    maxTokens: Math.max(1, Math.min(4096, Math.floor(Number(sampler?.maxTokens ?? 256)))),
  };

  stepChannel.port2.postMessage(null);
}

// ── Message Dispatcher ───────────────────────────────────────────────────────────────────────
self.onmessage = async (event) => {
  const msg = event.data;
  try {
    switch (msg.type) {
      case 'init':
        await handleInit();
        break;
      case 'load_url':
        await handleLoadUrl(msg);
        break;
      case 'load_file':
        await handleLoadFile(msg);
        break;
      case 'cancel_download':
        if (downloadAbort) {
          downloadAbort.abort();
          downloadAbort = null;
        }
        self.postMessage({ type: 'load_cancelled' });
        break;
      case 'clear_cache':
        if (typeof caches !== 'undefined') {
          await caches.delete(CACHE_NAME);
        }
        self.postMessage({ type: 'cache_updated', cachedUrls: [] });
        break;
      case 'set_sampler':
        applySampler(msg.sampler || {});
        break;
      case 'set_constraint': {
        const res = applyConstraint(Number(msg.kind) || 0, String(msg.spec || ''));
        self.postMessage({
          type: 'constraint_status',
          ok: res.ok,
          kind: Number(msg.kind) || 0,
          compileMs: res.compileMs,
          error: res.error || null,
        });
        break;
      }
      case 'reset':
        if (generating) finishGeneration('stopped');
        if (handle !== 0n) {
          ex.ll_reset(handle, toSeedU64(msg.seed ?? 42));
          lastStopReason = null;
        }
        self.postMessage({
          type: 'reset_done',
          pos: handle !== 0n ? ex.ll_pos(handle) : 0,
          ctx: modelInfo ? modelInfo.ctx : 0,
        });
        break;
      case 'generate':
        handleGenerate(msg);
        break;
      case 'stop':
        stopRequested = true;
        break;
      case 'unload':
        unloadCurrentModel();
        self.postMessage({ type: 'unloaded' });
        break;
      default:
        break;
    }
  } catch (err) {
    if (err && err.name === 'AbortError') {
      self.postMessage({ type: 'load_cancelled' });
      return;
    }
    self.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
