#!/bin/sh
# Mandatory verification gate for llama.blood.
# Runs type/ownership checks, strict lexicon linting, dead-code audit, native tests
# (including differential proofs, @budget(max_heap_allocs: 0), and repo drift invariants),
# and freestanding V8 WebAssembly zero-import verification.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

BLOOD_BIN=${BLOOD:-blood}
if ! command -v "$BLOOD_BIN" >/dev/null 2>&1; then
    if [ -x "$HOME/.blood/bin/blood" ]; then
        BLOOD_BIN="$HOME/.blood/bin/blood"
    else
        echo "gate: blood binary not found on PATH or ~/.blood/bin/blood" >&2
        exit 1
    fi
fi

if [ "${1:-}" = "--build-wasm" ]; then
    CC_WASM=${BLOOD_CC:-/opt/homebrew/opt/llvm/bin/clang}
    LD_WASM=${BLOOD_WASM_LD:-/opt/homebrew/opt/lld/bin/wasm-ld}
    echo "==> [0/6] Building freestanding wasm32-unknown-unknown -> web/llama.wasm"
    BLOOD_CC="$CC_WASM" BLOOD_WASM_LD="$LD_WASM" "$BLOOD_BIN" \
        build llama.wasm.root --emit cdylib --target wasm32-unknown-unknown --opt z -o web/llama.wasm
    if command -v wasm-opt >/dev/null 2>&1; then
        wasm-opt -Oz --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
            --enable-sign-ext --enable-mutable-globals --enable-multivalue --enable-reference-types \
            web/llama.wasm -o web/llama.opt.wasm
        mv web/llama.opt.wasm web/llama.wasm
    fi
    raw_bytes=$(wc -c < web/llama.wasm | tr -d ' ')
    gz_bytes=$(gzip -9 -n -c web/llama.wasm | wc -c | tr -d ' ')
    echo "    web/llama.wasm: ${raw_bytes} B raw, ${gz_bytes} B gzip-9"
fi

echo "==> [1/6] blood check (core, cli, wasm)"
"$BLOOD_BIN" check

echo "==> [2/6] blood lint core/ cli/ wasm/ (lexicon=true, 0 findings required)"
lint_out=$("$BLOOD_BIN" lint core/ cli/ wasm/ 2>&1)
echo "$lint_out"
case "$lint_out" in
    *"ok: 0 lint findings"*) ;;
    *)
        echo "gate: lint findings detected" >&2
        exit 1
        ;;
esac

echo "==> [3/6] blood lint --dead audit (zero unreachable private helpers)"
dead_priv=$("$BLOOD_BIN" lint --dead --entry llama.cli.main --entry llama.wasm.root core/ cli/ wasm/ 2>&1 \
    | grep -E '^\s+llama\.' \
    | grep -v -E 'llama\.core\.(GrammarEngine\.is_terminated|needs_q8_act|Tokenizer\.(vocab_size|decode))' || true)
if [ -n "$dead_priv" ]; then
    echo "gate: unexpected unreachable definitions in workspace:" >&2
    echo "$dead_priv" >&2
    exit 1
fi
echo "    ok: 0 unexpected dead definitions"

echo "==> [4/6] blood test core/ cli/ --engine native (verify + zero-alloc + drift invariants)"
"$BLOOD_BIN" test core/ cli/ --engine native

echo "==> [5/6] V8 WebAssembly zero-import & constrained-decoding smoke test"
node web/smoke_test.mjs

echo "==> [6/6] Site-to-engine drift check (web/ vs core/ vs README.md vs wasm)"
node studio/check.mjs

echo "ALL GATES PASSED"
