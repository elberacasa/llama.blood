# `llama.blood` — Engineering Constitution

Status: normative

A zero-`unsafe`, zero-allocation-decode GGUF LLM inference engine written in Blood (`v0.0.22`).
**Standard:** Karpathy `llama2.c` clarity + TigerBeetle mechanical sympathy. Every rule below is
enforced in code by `cli/drift_tests.blood`, `@budget` tests, `blood lint`, and `scripts/gate.sh`.

## Live Introspection (Never Guess APIs)

```sh
blood map core/ --docs --sig          # live signatures and doc comments
blood show --docs llama.core.Session  # one symbol's contract
blood profile llama.cli.main --lines  # measure before optimizing
./scripts/gate.sh                     # mandatory pre-commit gate
```

Do not duplicate symbol inventories or `file:line` references in markdown. Keep `AGENTS.md` under
`6 KiB` (enforced by `cli/drift_tests.blood`).

## Package Boundaries

| Package | Path | Capabilities | Role |
|---|---|---|---|
| `llama.core` | [core/package.blood](core/package.blood) | `caps: []`, zero FFI | Pure sans-I/O GGUF inference engine, SIMD kernels, tokenizer, sampler, JSON Schema/Regex PDA. Compiles identically to native & `wasm32`. |
| `llama.cli` | [cli/package.blood](cli/package.blood) | Host I/O, `PoolTasks`, `http` | Native CLI (`inspect`, `run`, `chat`, `bench`, `serve`), zero-copy `mmap`, OpenAI SSE server. |
| `llama.wasm` | [wasm/package.blood](wasm/package.blood) | `caps: []`, 0 host imports | Freestanding `wasm32-unknown-unknown` cdylib feeding [web/index.html](web/index.html). |

## Non-Negotiable Laws (Enforced in Code)

1. **One Core, Two Worlds:** Never add host capabilities (`Fs`, `Net`, `Clock`, `Env`, `Stdio`),
   `std.perf.` timing intrinsics, or FFI to `core/`. Hardware execution strategy swaps through
   `service Compute` (`Compute.Serial` vs `Compute.Parallel`), never `#ifdef` forks.
2. **Zero Heap Allocations on the Hot Path:** Every per-token decode function (`quantize_row_q8_0`,
   `dot_row*`, `forward_token` under both `Compute.Serial` and `Compute.Parallel`, `forward_batch`,
   `SpeculativeSession.step_round`, `GrammarEngine.mask_logits`, `GrammarEngine.accept_token`,
   `Sampler.sample`, `Session.step_id`) MUST pass `@budget(max_heap_allocs: 0)`. Pre-allocate
   scratch buffers once at session init (`ScratchState`, `KvCache`, `Sampler`, `GrammarEngine`).
3. **Every Tuned Kernel Has an Oracle:** Any `core/` file using `std.simd.` MUST begin with Blood's
   3-line `// Kernel:`, `// Reference:`, `// Test:` header pointing to an independent `f64` scalar
   reference and differential `verify.property` test.
4. **Zero `unsafe`, Zero Grime:** No `std.Unsafe`, no `dbg(`, no `TODO`/`FIXME`/`HACK`/`XXX` in
   production `.blood` files. Explicit `pub`/`priv` on every declaration and struct field.
5. **Zero Bloat, Zero Dead Code:** Keep [core/transformer.blood](core/transformer.blood) under 200
   lines. Run `blood lint core/ cli/ wasm/` (`{"lexicon": true}` -> **0 findings**) and audit
   unreachable private helpers with `blood lint --dead`. Delete unused code in the same commit.
6. **Docs & Site Cannot Drift:** Every non-test `.blood` file in `core/`, `cli/`, and `wasm/` must
   appear in [README.md](README.md)'s Module Map, every relative link in `README.md` and `AGENTS.md`
   must resolve on disk, and `node studio/check.mjs` must confirm `web/` matches `core/`, `README.md`,
   and `web/llama.wasm`.
7. **Honest Receipts Only:** Measure before optimizing (`blood profile` / `llama.blood bench`).
   Never update benchmark numbers without verifying greedy byte-for-byte parity against `llama.cpp`
   (`bench/run_bench.sh`) and zero-import V8 execution (`node web/smoke_test.mjs`).

## Pre-Commit Gate

Run before every commit (CI executes the exact same gate):

```sh
./scripts/gate.sh
```
