# `llama.blood`

[![llama.blood, type 0 negative: 0 unsafe, 0 host imports, 0 allocations per token](web/card.png)](https://elberacasa.github.io/llama.blood/)

**A zero-`unsafe`, zero-allocation-decode GGUF LLM inference engine written in pure Blood — running real Llama 2/3/3.2, Qwen2/2.5, Qwen3, SmolLM2, and Mistral models natively up to 1,515 tok/s prefill & 421 tok/s decode (with grammar-guided sparse `lm_head` making JSON Schema *faster* than unconstrained, and lossless `--draft` speculative decoding beating `llama.cpp` CPU) plus a `143.5 KiB` zero-import browser WebAssembly runtime.**

---

## Why This Exists

`llama.blood` is the Blood-era spiritual successor to Karpathy's `llama2.c` — designed to be read cover-to-cover in one afternoon, yet engineered with mechanical sympathy:

- **Zero `unsafe`, zero C FFI, zero host capabilities in `llama.core` (`caps: []`).** One single dependency (`gguf`). The entire decoder forward pass — including Llama 3, Qwen2.5 QKV bias, Qwen3 per-head QK-RMSNorm, and 1-pass multi-core FlashAttention — lives in **128 lines** ([core/transformer.blood](core/transformer.blood)).
- **Compiler-enforced zero heap allocations per token.** `@budget(max_heap_allocs: 0)` traps immediately in tests if `forward_token`, `forward_batch`, `SpeculativeSession.step_round`, `compute_allowed_ids`, `sample`, or `Session.step_id` allocates a single byte on the heap.
- **1-Pass Multi-Core Online FlashAttention + Safe Hardware SIMD (`i8x16.sdot`, `i32x4`, `f16x4`, `f32x4.fma`).** Online streaming attention uses `O(1)` attention memory (no `n_heads x max_seq_len` matrix) and scales across CPU cores alongside SIMD `Q8_0`/`Q8_K` activation quantization, spill-free multi-row GEMV, and fused QKV/SwiGLU 8-token prefill GEMM across **9 GGML formats** (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) — zero `unsafe`, zero inline assembly, zero BLAS.
- **Grammar-Guided Sparse `lm_head` — Structured Output *Faster* Than Unconstrained.** Our pure-Blood JSON Schema PDA and Regex NFA precompute an inverted first-byte bucket index and `O(1)` plain-string flags, then evaluate ONLY grammar-allowed rows of `output.weight` (`Compute.matvec_sparse`) — or skip 100% of `lm_head` on forced single-token transitions — skipping up to **99.8% of vocabulary rows** with **100% bit-for-bit parity** on both native CPU (`Llama-3.2-1B`: `122.9 -> 138.5 tok/s`) and browser WASM (`Qwen2.5-0.5B`: `7.1 -> 10.9 tok/s`).
- **Lossless Draft-Model Speculative Decoding (`--draft`).** Pure-Blood Leviathan et al. (2023) draft-and-verify over `forward_batch_logits` verifies up to 8 positions in one weight-reusing GEMM pass with in-place KV rollback and `0` decode heap allocations — delivering **100% byte-for-byte identical** output up to **+39% faster** (`SmolLM2-1.7B + 135M`: `114.4 tok/s`, beating `llama.cpp` CPU's `101.9 tok/s`).
- **Typed effects as hardware abstraction (`service Compute`).** The transformer declares `needs { Compute }` and never mentions threads or OS targets. Native CLI provides `Compute.Parallel` / `Compute.ParallelBounded`; browser WASM provides `Compute.Serial`.
- **`143.5 KiB` gzipped freestanding WebAssembly (`0` host imports, 1x peak RAM).** Instantiates with `new WebAssembly.Instance(mod, {})`, streams multi-hundred-MB GGUF weights via `ll_buf_*`/`ll_load_buf`, and exposes live `SPARSE LM_HEAD` telemetry (`ll_sparse_stats`) in the browser HUD.
- **OpenAI HTTP/1.1 + SSE server with multi-turn KV-cache prefix reuse.** `llama.blood serve` reuses unchanged prompt/history KV prefixes across turns (`Session.rewind`) and returns `timings` (including `cache_n` and `lm_head_skip_pct`) alongside `response_format` JSON Schema enforcement.
- **Rules enforced in code, not prose.** [cli/drift_tests.blood](cli/drift_tests.blood) and [scripts/gate.sh](scripts/gate.sh) enforce zero-alloc budgets, zero lint findings (`{"lexicon": true}`), zero broken links, synced module docs, and a hard `<= 200` LOC cap on `core/transformer.blood`.

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF File (mmap / Streaming WASM Buf)"] --> CORE["llama.core (caps: [], 0 unsafe, 0 FFI)"]
    CORE -->|"provide { PoolTasks, Compute.Parallel }"| CLI["llama.cli (native binary + --draft)"]
    CORE -->|"provide { Compute.Serial }"| WASM["llama.wasm (143.5 KiB gzip, 0 imports)"]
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
| [core/compute.blood](core/compute.blood) | Typed-effect `service Compute` (`Serial`, `Parallel`, `ParallelBounded`) with fused QKV/SwiGLU GEMV & GEMM, sparse `lm_head`, 1-pass FlashAttention, RMSNorm, QK-norm, and RoPE |
| [core/transformer.blood](core/transformer.blood) | 128-line zero-allocation decoder forward pass (`ForwardMode.Prefill` / `Hidden` / `Decode`) |
| [core/batch.blood](core/batch.blood) | Zero-allocation 8-token batched causal prefill (`forward_batch`) and speculative multi-token logits (`forward_batch_logits`) |
| [core/tokenizer.blood](core/tokenizer.blood) | Byte-level BPE (Llama 3 / Qwen2 / Qwen3 / SmolLM2) + SentencePiece (SPM) + streaming UTF-8 decoder |
| [core/chat_template.blood](core/chat_template.blood) | Auto-detected ChatML, Llama 3, Mistral, and Raw prompt templates |
| [core/sampler.blood](core/sampler.blood) | Deterministic SplitMix64 RNG & zero-alloc top-k / top-p / min-p / repetition-penalty sampler |
| [core/grammar_json.blood](core/grammar_json.blood) | Pure-Blood JSON Schema compiler & zero-allocation pushdown automaton (PDA) |
| [core/grammar_regex.blood](core/grammar_regex.blood) | Pure-Blood regex compiler & precomputed-closure Thompson bitset NFA |
| [core/constrained.blood](core/constrained.blood) | Unified `GrammarEngine` with first-byte inverted bucket index & `O(1)` plain-string flags for sparse `lm_head` masking |
| [core/engine.blood](core/engine.blood) | High-level streaming `Session` orchestrating batched prefill, sparse `lm_head` decode, grammar, reset, and KV prefix `rewind` |
| [core/speculative.blood](core/speculative.blood) | Lossless draft-model speculative decoding (`SpeculativeSession`, Leviathan et al. greedy & rejection sampling, 0 decode allocs) |
| [cli/main.blood](cli/main.blood) | Zero-copy `mmap` CLI: `inspect`, `run`, `chat`, `bench`, `serve` with `-t`/`--threads` and `--draft` speculative decoding |
| [cli/server.blood](cli/server.blood) | OpenAI-compatible HTTP/1.1 + SSE server with multi-turn KV prefix reuse, `timings`, and `response_format` JSON Schema |
| [wasm/exports.blood](wasm/exports.blood) | Freestanding zero-import `wasm32-unknown-unknown` C ABI with 1x-RAM streaming `ll_buf_*` loader and `ll_sparse_stats` |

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

Measured head-to-head on **Apple M5 Max** (macOS arm64, Blood `v0.0.22`, `llama.cpp` CPU-only `-ngl 0`, 128-token prefill `pp128` & 128-token decode `tg128`; reproduce live via [scripts/demo.sh](scripts/demo.sh) and [bench/run_bench.sh](bench/run_bench.sh)):

### Native Multi-Core CPU (Zero `unsafe`, Zero BLAS, `0` Decode Heap Allocs)

| Model & Quant | Arch / Mode | Threads | `llama.blood` `pp128` | `llama.blood` `tg128` | `llama.cpp` CPU `tg128` | `mmap` Load | Allocs |
|---|---|---:|---:|---:|---:|---:|---:|
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | Llama / BPE | 12 | **1,515.0 tok/s** | **418.5 tok/s** | 514.6 tok/s | **4.8 ms** | **0** |
| **Qwen2.5-0.5B** (`Q4_K_M`, 379 MiB, 151k vocab) | Qwen2 / BPE | 12 | **685.7 tok/s** *(96.6% of BLAS AMX)* | **193.6 tok/s** | 293.6 tok/s | **14.4 ms** | **0** |
| **Qwen3-0.6B** (`Q8_0`, 610 MiB, QK-RMSNorm) | Qwen3 / BPE | 12 | **591.1 tok/s** | **167.0 tok/s** | 238.9 tok/s | **14.6 ms** | **0** |
| **Llama-3.2-1B** (`Q4_K_M`, 770 MiB, `rope_freqs`) | Llama 3 / BPE | 12 | **371.8 tok/s** | **122.3 tok/s** | 179.7 tok/s | **18.9 ms** | **0** |
| **Llama-3.2-1B** (`pp512` / `tg64` long-context) | 1-Pass FlashAttention | 12 | **328.9 tok/s** *(+65.5%)* | **116.8 tok/s** *(+24.1%)* | — | **18.4 ms** | **0** |
| **SmolLM2-1.7B** (`Q4_K_M`, 1.0 GiB) | Standalone | 12 | **207.2 tok/s** | **82.3 tok/s** | 101.9 tok/s | **12.1 ms** | **0** |
| **SmolLM2-1.7B + `--draft SmolLM2-135M`** | **Speculative (lossless, `K=7`)** | 12 | **182.4 tok/s** | **114.4 tok/s** *(**112.3%** of llama.cpp!)* | 101.9 tok/s | **17.0 ms** | **0** |

### Grammar-Guided Sparse `lm_head` & Lossless Speculative Speedups

| Feature | Model | Baseline | Accelerated | Improvement | Parity / Allocs |
|---|---|---:|---:|---:|---|
| **Sparse `lm_head` (JSON Schema, native)** | Llama-3.2-1B (128k vocab) | 122.9 tok/s *(unconstrained)* | **138.5 tok/s** (`99.7%` skipped) | **+12.7% faster than unconstrained** | 100% bit-exact · `0` allocs |
| **Sparse `lm_head` (JSON Schema, native)** | Qwen2.5-0.5B (151k vocab) | 185.5 tok/s *(unconstrained)* | **195.7 tok/s** (`99.7%` skipped) | **+5.5% faster than unconstrained** | 100% bit-exact · `0` allocs |
| **Sparse `lm_head` (JSON Schema, WASM)** | Qwen2.5-0.5B (151k vocab, V8) | 7.1 tok/s *(unconstrained)* | **10.9 tok/s** (`99.8%` skipped) | **+53.5% faster in browser WASM** | 100% bit-exact · `0` imports |
| **Speculative `--draft` (Python code gen)** | SmolLM2-1.7B + 135M (`K=3`) | 79.5 tok/s *(standalone)* | **97.5 tok/s** (`81.9%` accept) | **+22.6% faster (`3.4` tok/pass)** | 100% byte-identical · `0` allocs |

### Freestanding WebAssembly (`web/llama.wasm` — `143.5 KiB` gzip-9, `0` Host Imports)

| Model & Quant | Streaming Load (`ll_buf_*`) | Peak Linear RAM | V8 Prefill | V8 Decode | Host Imports |
|---|---:|---:|---:|---:|---:|
| **SmolLM2-135M** (`Q8_0`, 138 MiB) | **50 ms** | **191 MiB** (1x weight buffer) | **58.0 tok/s** | **34.6 tok/s** | **0** |
| **Qwen2.5-0.5B** (`Q4_K_M`, 379 MiB, 151k vocab) | **77 ms** | **411 MiB** (1.08x weight size) | **19.6 tok/s** | **7.1 tok/s** *(**10.9 tok/s** JSON Schema!)* | **0** |

- **OpenAI server KV-cache prefix reuse:** Multi-turn `/v1/chat/completions` preserves unchanged prompt+history KV slots (`cache_n`), cutting Turn 2 prompt evaluation time by **>6x** (`131 ms -> 20.7 ms` on SmolLM2) while streaming JSON Schema-constrained outputs at **>300 tok/s**.

---

## Quickstart

Install [Blood](https://github.com/anomalyco/blood) (`v0.0.22`), fetch locked workspace dependencies, and build the native release binary:

```sh
git clone https://github.com/elberacasa/llama.blood && cd llama.blood
blood pkg fetch
blood build llama.cli.main --lto thin --opt 3 -o target/llama-blood
```

### Run, Chat, Inspect, Benchmark, Serve

```sh
# Inspect any GGUF (zero-copy mmap, <5 ms)
./target/llama-blood inspect model.gguf

# Stream generation with telemetry and explicit thread cap
./target/llama-blood run model.gguf --chat --threads 6 -p "Explain RoPE in two sentences." --stats

# Guaranteed JSON Schema constrained generation (sparse lm_head skips up to 99.8% of vocab rows, 0 allocs)
./target/llama-blood run model.gguf --chat --greedy --stats \
  -p "Extract person: Alan Turing, age 41, city Manchester." \
  --json-schema '{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"city":{"type":"string"}},"required":["name","age","city"],"additionalProperties":false}'

# Lossless draft-model speculative decoding (100% byte-identical output, 0 decode allocs)
./target/llama-blood run target.gguf --draft draft.gguf --draft-tokens 3 --chat --greedy --stats \
  -p "Write a Python Fibonacci function with memoization."

# Run the complete self-contained terminal demo
./scripts/demo.sh

# Interactive multi-turn chat (KV cache preserved across turns)
./target/llama-blood chat model.gguf

# Benchmark prefill, decode, and verify 0 decode allocations
./target/llama-blood bench model.gguf --prompt-len 64 --gen-len 128 --threads 6

# OpenAI-compatible HTTP/1.1 + SSE server (KV prefix reuse, timings, response_format json_schema)
./target/llama-blood serve model.gguf --port 8080 --threads 6
```

### Browser WebAssembly Playground

The site is the playground. It opens with a 344 KB `stories260K` already running in [web/llama.wasm](web/llama.wasm), replays a recorded sparse `lm_head` run and a recorded speculative run, and ends at a full chat: one-click `SmolLM2-135M`, `Qwen2.5-0.5B` and `Qwen3-0.6B`, any `.gguf` you drop on it, and live JSON Schema and regex decoding. Serve [web/index.html](web/index.html) locally:

```sh
python3 -m http.server -d web 8000
# Open http://localhost:8000
```

To rebuild `web/llama.wasm` from source (requires LLVM Clang with `wasm32` + `wasm-ld` + `wasm-opt`):

```sh
./scripts/gate.sh --build-wasm
```

---

## Scope & Transparency

- **Supported today:** Dense decoder transformers (`Llama 2/3/3.2`, `Qwen2/2.5`, `Qwen3`, `SmolLM2`, `Mistral`) across 9 GGML quant formats (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), multi-core CPU SIMD, freestanding zero-import `wasm32`, JSON Schema / Regex constrained decoding, lossless `--draft` speculative decoding, and single-slot local OpenAI HTTP/1.1 + SSE `serve`.
- **Not yet in scope:** GPU backends (Metal/CUDA/WebGPU), MoE / Gemma / Phi / Vision architectures, `Q2_K`/`Q3_K`/`IQ*` quants, and multi-tenant continuous batching. Blood itself is currently pre-alpha (`v0.0.22`).

---

## Verification & Engineering Practices

See [AGENTS.md](AGENTS.md) for the full code-enforced engineering constitution. Run the full verification gate anytime:

```sh
./scripts/gate.sh
```

This runs `blood check`, `blood lint core/ cli/ wasm/` (`{"lexicon": true}`, 0 findings), `blood lint --dead`, all native unit + `pkg/verify` differential + `@budget(max_heap_allocs: 0)` + doc-drift tests, the V8 `web/smoke_test.mjs` zero-import WebAssembly harness, and `node studio/check.mjs` to verify site-to-engine sync.

## License

MIT — see [LICENSE](LICENSE).
