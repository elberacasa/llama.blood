# `llama.blood`

**A zero-`unsafe`, zero-allocation-decode GGUF LLM inference engine written in pure Blood — running real Llama 2/3/3.2, Qwen2/2.5, Qwen3, SmolLM2, and Mistral models natively at 77–88% of `llama.cpp` CPU speed (up to 421 tok/s decode, 968 tok/s prefill) and inside a `137.9 KiB` zero-import WebAssembly binary.**

---

## Why This Exists

`llama.blood` is the Blood-era spiritual successor to Karpathy's `llama2.c` — designed to be read cover-to-cover in one afternoon, yet engineered with mechanical sympathy:

- **Zero `unsafe`, zero C FFI, zero host capabilities in `llama.core` (`caps: []`).** One single dependency (`gguf`). The entire decoder forward pass — including Llama 3, Qwen2.5 QKV bias, and Qwen3 per-head QK-RMSNorm — lives in **133 lines** ([core/transformer.blood](core/transformer.blood)).
- **Compiler-enforced zero heap allocations per token.** `@budget(max_heap_allocs: 0)` traps immediately in tests if `forward_token`, `forward_batch`, `mask_logits`, `sample`, or `Session.step_id` allocates a single byte on the heap.
- **Safe hardware SIMD (`i8x16.sdot`, `i32x4`, `f16x4`, `f32x4.fma`).** Online `Q8_0` (32-elem) and `Q8_K` (256-elem) activation quantization feed spill-free multi-row GEMV micro-kernels and 8-token weight-reusing prefill GEMM across **9 GGML formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) — zero `unsafe`, zero inline assembly, zero BLAS dependencies.
- **Typed effects as hardware abstraction (`service Compute`).** The transformer declares `needs { Compute }` and never mentions threads or OS targets. Native CLI provides `Compute.Parallel` / `Compute.ParallelBounded` (`std.tasks.par_for_chunks_mut` work-stealing with fused QKV & SwiGLU barriers); browser WASM provides `Compute.Serial`.
- **Built-in pure-Blood structured output (`--json-schema`, `--regex`).** A modular JSON Schema pushdown automaton and Thompson bitset Regex NFA enforce 100% schema-valid JSON directly inside the zero-alloc decode loop — in native CLI, OpenAI `response_format` HTTP API, and browser WASM.
- **`137.9 KiB` gzipped freestanding WebAssembly (`0` host imports, 1x peak RAM).** Instantiates with `new WebAssembly.Instance(mod, {})`, streams multi-hundred-MB GGUF weights directly into WASM via `ll_buf_new`/`ll_buf_append`/`ll_load_buf` without doubling browser memory, and runs both `SmolLM2-135M` (`58 tok/s` prefill / `35 tok/s` decode) and `Qwen2.5-0.5B` (379 MiB, 151k vocab) right inside a browser tab.
- **OpenAI HTTP/1.1 + SSE server with multi-turn KV-cache prefix reuse.** `llama.blood serve` reuses unchanged prompt/history KV prefixes across turns (`Session.rewind`) and returns `timings` telemetry alongside `response_format` JSON Schema enforcement.
- **Rules enforced in code, not prose.** [cli/drift_tests.blood](cli/drift_tests.blood) and [scripts/gate.sh](scripts/gate.sh) enforce zero-alloc budgets, zero lint findings (`{"lexicon": true}`), zero broken links, synced module docs, and a hard `<= 200` LOC cap on `core/transformer.blood`.

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF File (mmap / Streaming WASM Buf)"] --> CORE["llama.core (caps: [], 0 unsafe, 0 FFI)"]
    CORE -->|"provide { PoolTasks, Compute.Parallel }"| CLI["llama.cli (1.3 MB native binary)"]
    CORE -->|"provide { Compute.Serial }"| WASM["llama.wasm (137.9 KiB gzip, 0 imports)"]
    CLI -->|"run / chat / inspect / bench"| TERM["Streaming Terminal"]
    CLI -->|"serve (pkg/http + KV prefix reuse)"| OAI["OpenAI SSE API (/v1/chat/completions)"]
    WASM -->|"WebWorker + Cache API (1x RAM)"| WEB["Browser Playground (web/)"]
```

### Module Map (Drift-Verified in Code)

| File | Role |
|---|---|
| [core/lib.blood](core/lib.blood) | Crate root & version (`llama.core`, `caps: []`, zero FFI) |
| [core/types.blood](core/types.blood) | Domain types, `Error`, 9 GGML `QuantType` descriptors, `TensorSpan`, `ModelConfig`, `ScratchState`, `KvCache` |
| [core/config.blood](core/config.blood) | Zero-copy GGUF hyperparameter loader (Llama 2/3/3.2, Qwen2/2.5, Qwen3, SmolLM2, Mistral) |
| [core/weights.blood](core/weights.blood) | Single-pass GGUF tensor resolver with tied-embedding, QKV-bias, and Qwen3 QK-RMSNorm support |
| [core/state.blood](core/state.blood) | Pre-allocated F16 KV cache, contiguous `qkv` `ScratchState`, and RoPE `cos`/`sin` tables (`rope_freqs.weight`) |
| [core/quant.blood](core/quant.blood) | Safe SIMD `Q8_0` & `Q8_K` kernels (`i8x16.sdot`, `i32x4`, `f16x4`, `f32x4.fma`), multi-row GEMV, and 8-token prefill GEMM across all 9 GGML formats |
| [core/compute.blood](core/compute.blood) | Typed-effect `service Compute` (`Serial`, `Parallel`, `ParallelBounded`) with fused QKV/SwiGLU dispatch, RMSNorm, QK-norm, RoPE, softmax, and `f16x4` attention |
| [core/transformer.blood](core/transformer.blood) | 133-line zero-allocation decoder forward pass (`ForwardMode.Prefill` / `ForwardMode.Decode`) |
| [core/batch.blood](core/batch.blood) | Zero-allocation 8-token batched causal prefill (`BatchScratch` + `forward_batch`) |
| [core/tokenizer.blood](core/tokenizer.blood) | Byte-level BPE (Llama 3 / Qwen2 / Qwen3 / SmolLM2) + SentencePiece (SPM) + streaming UTF-8 decoder |
| [core/chat_template.blood](core/chat_template.blood) | Auto-detected ChatML, Llama 3, Mistral, and Raw prompt templates |
| [core/sampler.blood](core/sampler.blood) | Deterministic SplitMix64 RNG & zero-alloc top-k / top-p / min-p / repetition-penalty sampler |
| [core/grammar_json.blood](core/grammar_json.blood) | Pure-Blood JSON Schema compiler & zero-allocation pushdown automaton (PDA) |
| [core/grammar_regex.blood](core/grammar_regex.blood) | Pure-Blood regex compiler & precomputed-closure Thompson bitset NFA |
| [core/constrained.blood](core/constrained.blood) | Unified `GrammarEngine` logit bitmasking facade over JSON Schema PDA & Regex NFA |
| [core/engine.blood](core/engine.blood) | High-level streaming `Session` orchestrating batched prefill, decode, grammar, reset, and KV prefix `rewind` |
| [cli/main.blood](cli/main.blood) | Zero-copy `mmap` CLI: `inspect`, `run`, `chat`, `bench`, `serve` with `-t`/`--threads` |
| [cli/server.blood](cli/server.blood) | OpenAI-compatible HTTP/1.1 + SSE server with multi-turn KV prefix reuse, `timings`, and `response_format` JSON Schema |
| [wasm/exports.blood](wasm/exports.blood) | Freestanding zero-import `wasm32-unknown-unknown` C ABI with 1x-RAM streaming `ll_buf_*` loader |

---

## Code Taste

**Pure-NEON `Q4_K` `SDOT` + `mla.4s` in zero-`unsafe` Blood** (`core/quant.blood`):

```blood
let a1 = std.simd.i8x16.sdot(zero4, raw0 & mask_lo, x_lo0)
a1 = std.simd.i8x16.sdot(a1, raw1 & mask_lo, x_lo1)
let a2 = std.simd.i8x16.sdot(zero4, (raw0 >> sh4) & mask_lo, x_hi0)
a2 = std.simd.i8x16.sdot(a2, (raw1 >> sh4) & mask_lo, x_hi1)
let next_sumi = sumi + a1 * std.simd.i32x4.splat(sc1) + a2 * std.simd.i32x4.splat(sc2)
```

**Swapping multi-core CPU vs. freestanding WASM in one `provide` line** (`cli/main.blood`, `wasm/exports.blood`):

```blood
// Native CLI: dynamic work-stealing across CPU cores (or bounded with --threads N)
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

Measured head-to-head on **Apple M5 Max** (macOS arm64, Blood `v0.0.22`, `llama.cpp` `1.2.0` CPU-only `-ngl 0`, 64-token prefill `pp64` & 64-token decode `tg64`; recorded under shared desktop load avg `6.45` — reproduce on an idle host via [bench/run_bench.sh](bench/run_bench.sh)):

### Native Multi-Core CPU (Zero `unsafe`, Zero BLAS, `0` Decode Heap Allocs)

| Model & Quant | Arch / Tokenizer | Threads | `llama.blood` `pp64` | `llama.blood` `tg64` | `llama.cpp` CPU `tg64` | Ratio | `mmap` Load | Allocs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | Llama / BPE | 6 | **941.1 tok/s** | **421.4 tok/s** | 582.5 tok/s | 72.3% | **4.6 ms** | **0** |
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | Llama / BPE | 12 | **967.7 tok/s** | **405.3 tok/s** | 460.5 tok/s | **88.0%** | **4.6 ms** | **0** |
| **Qwen2.5-0.5B** (`Q4_K_M`, 379 MiB, 151k vocab) | Qwen2 / BPE | 12 | **481.5 tok/s** *(110.5% of llama.cpp's 435.9)* | **163.5 tok/s** | 234.8 tok/s | 69.6% | **15.4 ms** | **0** |
| **Qwen3-0.6B** (`Q8_0`, 610 MiB, QK-RMSNorm) | Qwen3 / BPE | 12 | **457.7 tok/s** | **154.7 tok/s** | 181.7 tok/s | **85.1%** | **15.9 ms** | **0** |
| **Llama-3.2-1B** (`Q4_K_M`, 770 MiB, `rope_freqs`) | Llama 3 / BPE | 6 | **188.7 tok/s** | **90.7 tok/s** *(114.9 on low load)* | 111.6 tok/s | **81.3%** | **20.9 ms** | **0** |
| **Llama-3.2-1B** (`Q4_K_M`, 770 MiB, `rope_freqs`) | Llama 3 / BPE | 12 | **285.2 tok/s** | **124.7 tok/s** *(140.4 on low load)* | 161.9 tok/s | **77.0%** | **20.0 ms** | **0** |
| **TinyLlama-1.1B** (`Q4_K_M`, 638 MiB) | Llama / SPM | 6 | **190.5 tok/s** | **95.5 tok/s** | 123.9 tok/s | **77.1%** | **9.0 ms** | **0** |
| **TinyLlama-1.1B** (`Q4_K_M`, 638 MiB) | Llama / SPM | 12 | **264.8 tok/s** | **117.4 tok/s** | 168.8 tok/s | 69.6% | **5.9 ms** | **0** |

### Freestanding WebAssembly (`web/llama.wasm` — `137.9 KiB` gzip-9, `0` Host Imports)

| Model & Quant | Streaming Load (`ll_buf_*`) | Peak Linear RAM | V8 Prefill | V8 Decode | Host Imports |
|---|---:|---:|---:|---:|---:|
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | **50 ms** | **191 MiB** (1x weight buffer) | **58.0 tok/s** | **34.6 tok/s** | **0** |
| **Qwen2.5-0.5B** (`Q4_K_M`, 379 MiB, 151k vocab) | **157 ms** | **405 MiB** (1.07x weight size) | **12.0 tok/s** | **7.1 tok/s** | **0** |

- **Greedy parity:** Verified 32/32 exact CPU parity on `SmolLM2-135M`, `Qwen3-0.6B`, and `TinyLlama-1.1B` (SPM), plus exact 24/24 greedy agreement on `Llama-3.2-1B` and 26/32 prefix agreement on `Qwen2.5-0.5B` using canonical GGML `Q8_K` activation quantization.
- **OpenAI server KV-cache prefix reuse:** Multi-turn `/v1/chat/completions` preserves unchanged prompt+history KV slots (`cache_n`), cutting Turn 2 prompt evaluation time by **>6x** (`131 ms -> 20.7 ms` on SmolLM2) while streaming JSON Schema-constrained outputs at **>300 tok/s**.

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

# Stream generation with telemetry and explicit thread cap
./target/llama-blood run model.gguf --chat --threads 6 -p "Explain RoPE in two sentences." --stats

# Guaranteed JSON Schema constrained generation (0 decode allocations)
./target/llama-blood run model.gguf --chat --greedy \
  -p "Extract person: Alan Turing, age 41, city Manchester." \
  --json-schema '{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"city":{"type":"string"}},"required":["name","age","city"],"additionalProperties":false}'

# Interactive multi-turn chat (KV cache preserved across turns)
./target/llama-blood chat model.gguf

# Benchmark prefill, decode, and verify 0 decode allocations
./target/llama-blood bench model.gguf --prompt-len 64 --gen-len 128 --threads 6

# OpenAI-compatible HTTP/1.1 + SSE server (KV prefix reuse, timings, response_format json_schema)
./target/llama-blood serve model.gguf --port 8080 --threads 6
```

### Browser WebAssembly Playground

Serve [web/index.html](web/index.html) locally (one-click `SmolLM2-135M`, `Qwen2.5-0.5B`, and `Qwen3-0.6B` loaders with streaming 1x-RAM `ll_buf_*` + Cache API, drag-and-drop any `.gguf`, live JSON Schema & Regex constrained decoding):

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
