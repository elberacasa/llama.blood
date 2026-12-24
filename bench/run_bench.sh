#!/bin/sh
# Reproducible parity + CPU benchmark harness comparing llama.blood against llama.cpp (-ngl 0).
# Usage: ./bench/run_bench.sh path/to/model.gguf [threads]
set -eu

if [ $# -lt 1 ]; then
    echo "usage: $0 <model.gguf> [threads=6]" >&2
    exit 2
fi

MODEL="$1"
THREADS="${2:-6}"
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

BLOOD_BIN=${BLOOD:-blood}
if ! command -v "$BLOOD_BIN" >/dev/null 2>&1 && [ -x "$HOME/.blood/bin/blood" ]; then
    BLOOD_BIN="$HOME/.blood/bin/blood"
fi

mkdir -p target
"$BLOOD_BIN" build llama.cli.main --lto thin --opt 3 -o target/llama-blood

PROMPT="The capital of France is"
echo "==> [1/3] Greedy 32-token parity gate ($MODEL)"
OUT_BLOOD=$(BLOOD_THREADS="$THREADS" ./target/llama-blood run "$MODEL" --greedy -n 32 -p "$PROMPT")
echo "  llama.blood: $OUT_BLOOD"

if command -v llama-completion >/dev/null 2>&1; then
    OUT_CPP=$(llama-completion -m "$MODEL" -ngl 0 --temp 0 --repeat-penalty 1.0 -n 32 \
        --no-display-prompt -no-cnv -p "$PROMPT" </dev/null 2>/dev/null)
    echo "  llama.cpp  : $OUT_CPP"
    if [ "$OUT_BLOOD" != "$OUT_CPP" ]; then
        echo "PARITY MISMATCH — refusing to report benchmarks" >&2
        exit 1
    fi
    echo "  PARITY OK (32/32 exact match)"
else
    echo "  (llama-completion not found; skipping rival parity check)"
fi

echo "==> [2/3] llama.blood bench (serial 1T + parallel ${THREADS}T)"
./target/llama-blood bench "$MODEL" --prompt-len 64 --gen-len 128 --serial
BLOOD_THREADS="$THREADS" ./target/llama-blood bench "$MODEL" --prompt-len 64 --gen-len 128

if command -v llama-bench >/dev/null 2>&1; then
    echo "==> [3/3] llama-bench CPU rival (-ngl 0, 1T & ${THREADS}T)"
    llama-bench -m "$MODEL" -ngl 0 -t 1 -p 64 -n 128 -r 3 2>/dev/null
    llama-bench -m "$MODEL" -ngl 0 -t "$THREADS" -p 64 -n 128 -r 3 2>/dev/null
fi
