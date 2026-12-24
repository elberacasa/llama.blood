# `llama.blood`

**A zero-`unsafe`, zero-allocation-decode GGUF LLM inference engine written in pure Blood — running real Llama, Qwen2.5, SmolLM2, and Mistral models natively with hardware ARM64 `SDOT` SIMD and inside a `110.5 KiB` zero-import WebAssembly binary.**

---

## Why This Exists

`llama.blood` is the Blood-era spiritual successor to Karpathy's `llama2.c` — designed to be read cover-to-cover in one afternoon, yet engineered with mechanical sympathy:

- **Zero `unsafe`, zero C FFI, zero host capabilities in `llama.core` (`caps: []`).** One single dependency (`gguf`). The entire transformer forward pass lives in **132 lines** ([core/transformer.blood](core/transformer.blood)).
- **Compiler-enforced zero heap allocations per token.** `@budget(max_heap_allocs: 0)` traps immediately in tests if `forward_token`, `mask_logits`, `sample`, or `Session.step_id` allocates a single byte on the heap.
- **Safe hardware SIMD (`std.simd.i8x16.sdot` + `f32x4.fma`).** Online `Q8_0` activation quantization feeds 4-row-tiled ARM64 `SDOT` inner loops across **9 GGML formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) — zero `unsafe`, zero inline assembly.
- **Typed effects as hardware abstraction (`service Compute`).** The transformer declares `needs { Compute }` and never mentions threads or OS targets. Native CLI provides `Compute.Parallel` (`std.tasks.par_for_chunks_mut` work-stealing); browser WASM provides `Compute.Serial`.
- **Built-in pure-Blood structured output (`--json-schema`, `--regex`).** A self-contained JSON Schema pushdown automaton and Thompson bitset Regex NFA enforce 100% schema-valid JSON directly inside the zero-alloc decode loop — in both native CLI/HTTP and browser WASM.
- **`110.5 KiB` gzipped freestanding WebAssembly (`0` host imports).** Instantiates with `new WebAssembly.Instance(mod, {})` and runs `SmolLM2-135M-Q8_0` at **42.5 tok/s** inside a browser tab.
- **Rules enforced in code, not prose.** [cli/drift_tests.blood](cli/drift_tests.blood) and [scripts/gate.sh](scripts/gate.sh) enforce zero-alloc budgets, zero lint findings (`{"lexicon": true}`), zero broken links, synced module docs, and a hard `<= 200` LOC cap on `core/transformer.blood`.

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF File (mmap / ArrayBuffer)"] --> CORE["llama.core (caps: [], 0 unsafe, 0 FFI)"]
    CORE -->|"provide { PoolTasks, Compute.Parallel }"| CLI["llama.cli (1.1 MB native binary)"]
    CORE -->|"provide { Compute.Serial }"| WASM["llama.wasm (110.5 KiB gzip, 0 imports)"]
    CLI -->|"run / chat / inspect / bench"| TERM["Streaming Terminal"]
    CLI -->|"serve (pkg/http)"| OAI["OpenAI SSE API (/v1/chat/completions)"]
    WASM -->|"WebWorker + Cache API"| WEB["Browser Playground (web/)"]
```

### Module Map (Drift-Verified in Code)

| File | Role |
|---|---|
| [core/lib.blood](core/lib.blood) | Crate root & version (`llama.core`, `caps: []`, zero FFI) |
| [core/types.blood](core/types.blood) | Domain types, `Error`, 9 GGML `QuantType` descriptors, `TensorSpan`, `ModelConfig`, `ScratchState`, `KvCache` |
| [core/config.blood](core/config.blood) | Zero-copy GGUF hyperparameter loader (Llama 2/3, Qwen2/2.5, SmolLM2, Mistral) |
| [core/weights.blood](core/weights.blood) | Single-pass GGUF tensor resolver with tied-embedding & optional QKV-bias support |
| [core/state.blood](core/state.blood) | Pre-allocated F16 KV cache, `ScratchState`, and RoPE `cos`/`sin` tables (with `rope_freqs.weight`) |
| [core/quant.blood](core/quant.blood) | Safe SIMD kernels (`i8x16.sdot`, `f32x4.fma`, `f16x4`) & 4-row micro-kernels for all 9 GGML formats |
| [core/compute.blood](core/compute.blood) | Typed-effect `service Compute` (`Compute.Serial`, `Compute.Parallel`), RMSNorm, RoPE, softmax, SwiGLU, F16 attention |
| [core/transformer.blood](core/transformer.blood) | 132-line zero-allocation decoder forward pass (`ForwardMode.Prefill` / `ForwardMode.Decode`) |
| [core/tokenizer.blood](core/tokenizer.blood) | Byte-level BPE (Llama 3 / Qwen2 / SmolLM2) + SentencePiece (SPM) + streaming UTF-8 decoder |
| [core/chat_template.blood](core/chat_template.blood) | Auto-detected ChatML, Llama 3, Mistral, and Raw prompt templates |
| [core/sampler.blood](core/sampler.blood) | Deterministic SplitMix64 RNG & zero-alloc top-k / top-p / min-p / repetition-penalty sampler |
| [core/constrained.blood](core/constrained.blood) | Zero-alloc pure-Blood JSON Schema PDA & Thompson bitset Regex NFA logit bitmasking |
| [core/engine.blood](core/engine.blood) | High-level streaming `Session` orchestrating prefill, decode, grammar, and reset |
| [cli/main.blood](cli/main.blood) | Zero-copy `mmap` CLI: `inspect`, `run`, `chat`, `bench`, `serve` |
| [cli/server.blood](cli/server.blood) | OpenAI-compatible HTTP/1.1 + token-by-token SSE server with `response_format` JSON Schema |
| [wasm/exports.blood](wasm/exports.blood) | Freestanding zero-import `wasm32-unknown-unknown` C ABI over `llama.core` |

---

## Code Taste

**Hardware ARM64 `SDOT` in 7 lines of zero-`unsafe` Blood** (`core/quant.blood`):

```blood
let x0 = std.simd.i8x16.load_slice(xqs, xo)
let x1 = std.simd.i8x16.load_slice(xqs, xo + 16)
let a0 = std.simd.i8x16.sdot(zero4, std.simd.i8x16.load(b0, bo + 2), x0)
a0 = std.simd.i8x16.sdot(a0, std.simd.i8x16.load(b0, bo + 18), x1)
s0 = std.f32.fma(f16_to_f32(std.bytes.load_u16_le(b0, bo)) * sx, a0.reduce_add().to_f32(), s0)
```

**Swapping multi-core CPU vs. freestanding WASM in one `provide` line** (`core/compute.blood`):

```blood
// Native CLI: dynamic work-stealing across CPU cores
provide { std.tasks.PoolTasks, llama.core.Compute.Parallel } {
    session.step(mmap.view_of())?
}

// Browser WebAssembly: zero-import single-core SIMD
provide { llama.core.Compute.Serial } {
    session.step(wasm_buf)?
}
```

**Compiler-enforced zero-allocation decode gate** (`core/engine_tests.blood`):

```blood
@budget(max_heap_allocs: 0)
priv fn zero_alloc_step_id(mut sess: Session, data: [u8]) -> DecodeIdOutcome fails { Error } {
    provide { Compute.Serial } { sess.step_id(data)? }
}
```

---

## Benchmarks & Parity Receipts

Measured on **Apple M5 Max** (macOS arm64, Blood `v0.0.22`, `llama.cpp` `1.2.0` CPU-only `-ngl 0`).
Every run passes **32/32 exact greedy token parity** with `llama.cpp` before recording timings (reproduce via [bench/run_bench.sh](bench/run_bench.sh)):

| Model & Quant | Target | `llama.blood` (0 `unsafe`) | `llama.cpp` (CPU `-ngl 0`) | Decode Heap Allocs | Binary Size |
|---|---|---:|---:|---:|---:|
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | Native 1-thread (`tg128`) | **323.8 tok/s** (71.8%) | 451.1 tok/s | **0** | **1.1 MB** |
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | Native 6-thread (`tg128`) | **349.4 tok/s** (62.4%) | 559.9 tok/s | **0** | **1.1 MB** |
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | V8 WebAssembly (`wasm32`) | **42.5 tok/s** | — | **0** | **110.5 KiB gz** (`0` imports) |
| **Qwen2.5-0.5B** (`Q4_K_M`, 379 MiB, 151k vocab) | Native 1-thread (`tg128`) | **63.2 tok/s** (76.6%) | 82.5 tok/s | **0** | **1.1 MB** |
| **Qwen2.5-0.5B** (`Q4_K_M`, 379 MiB, 151k vocab) | Native 6-thread (`tg128`) | **162.2 tok/s** (61.1%) | 265.5 tok/s | **0** | **1.1 MB** |

- **Zero-copy `mmap` load latency:** `4.7 ms` (SmolLM2-135M) / `13.9 ms` (Qwen2.5-0.5B).
- **Constrained JSON Schema decoding:** `Qwen2.5-0.5B` (151,936-token vocab) streams schema-guaranteed JSON at **138.9 tok/s** with `decode_allocs = 0`.
- **Single-thread memory throughput:** `323.8 tok/s` × `138 MiB` ≈ **44.7 GB/s** from one safe Blood CPU thread.

---

## Quickstart

Install [Blood](https://github.com/anomalyco/blood) (`v0.0.22`), then build the native release binary:

```sh
git clone https://github.com/elberacasa/llama.blood && cd llama.blood
blood build llama.cli.main --lto thin --opt 3 -o target/llama-blood
```

### Run, Chat, Inspect, Benchmark, Serve

```sh
# Inspect any GGUF (zero-copy mmap, <5 ms)
./target/llama-blood inspect model.gguf

# Stream generation with telemetry
./target/llama-blood run model.gguf --chat -p "Explain RoPE in two sentences." --stats

# Guaranteed JSON Schema constrained generation (0 decode allocations)
./target/llama-blood run model.gguf --chat --greedy \
  -p "Extract person: Alan Turing, age 41, city Manchester." \
  --json-schema '{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"city":{"type":"string"}},"required":["name","age","city"],"additionalProperties":false}'

# Interactive multi-turn chat (KV cache preserved across turns)
./target/llama-blood chat model.gguf

# Benchmark prefill, decode, and verify 0 decode allocations
BLOOD_THREADS=6 ./target/llama-blood bench model.gguf --prompt-len 64 --gen-len 128

# OpenAI-compatible HTTP/1.1 + SSE streaming server (supports response_format json_schema)
./target/llama-blood serve model.gguf --port 8080
```

### Browser WebAssembly Playground

Serve [web/index.html](web/index.html) locally (one-click `SmolLM2-135M` loader with browser Cache API, drag-and-drop any `.gguf`, live JSON Schema & Regex constrained decoding):

```sh
python3 -m http.server -d web 8000
# Open http://localhost:8000
```

To rebuild `web/llama.wasm` from source (requires LLVM Clang with `wasm32` + `wasm-ld` + `wasm-opt`):

```sh
./scripts/gate.sh --build-wasm
```

---

## Verification & Engineering Practices

See [AGENTS.md](AGENTS.md) for the full code-enforced engineering constitution. Run the full verification gate anytime:

```sh
./scripts/gate.sh
```

This runs `blood check`, `blood lint core/ cli/ wasm/` (`{"lexicon": true}`, 0 findings), `blood lint --dead`, all native unit + `pkg/verify` differential + `@budget(max_heap_allocs: 0)` + doc-drift tests, and the V8 `web/smoke_test.mjs` zero-import WebAssembly harness.

## License

MIT — see [LICENSE](LICENSE).
