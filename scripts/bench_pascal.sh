#!/usr/bin/env bash
# Reproducible correctness + benchmark script for Pascal (sm_61) PTQ1_0 kernels.
# Usage:
#   ./scripts/bench_pascal.sh /path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf [build_dir]

set -euo pipefail

MODEL="${1:-}"
BUILD_DIR="${2:-build}"

if [[ -z "$MODEL" || ! -f "$MODEL" ]]; then
    echo "Usage: $0 /path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf [build_dir]" >&2
    exit 1
fi

BENCH="$BUILD_DIR/bin/llama-bench"
OPS="$BUILD_DIR/bin/test-backend-ops"

echo "=== 1. Correctness: GATED_DELTA_NET ==="
"$OPS" test -b CUDA0 -o GATED_DELTA_NET | tail -n 5

echo "=== 2. Correctness: MUL_MAT (ptq1_0, default KB8) ==="
"$OPS" test -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0' | tail -n 5

echo "=== 3. Correctness: MUL_MAT (ptq1_0, KB8=0 fallback) ==="
GGML_CUDA_PTQ1_KB8=0 "$OPS" test -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0' | tail -n 5

echo "=== 4. End-to-End llama-bench (All custom Pascal optimizations ON) ==="
"$BENCH" -m "$MODEL" -fa 1 -p 4,8,128,512 -n 128 -r 3

echo "=== 5. Ablation: GGML_CUDA_PTQ1_KB8=0 (coalesced 1..4, generic PT 5..8) ==="
GGML_CUDA_PTQ1_KB8=0 "$BENCH" -m "$MODEL" -fa 1 -p 4,8 -n 128 -r 3

echo "=== 6. Ablation: GGML_CUDA_PTQ1_PASCAL=0 (generic PT MMVQ) ==="
GGML_CUDA_PTQ1_PASCAL=0 "$BENCH" -m "$MODEL" -fa 1 -p 4,8 -n 128 -r 3

echo "=== 7. Ablation: GGML_CUDA_DISABLE_GRAPHS=1 ==="
GGML_CUDA_DISABLE_GRAPHS=1 "$BENCH" -m "$MODEL" -fa 1 -p 4,8 -n 128 -r 3

echo "=== 8. Ablation: GGML_CUDA_FWHT_MMQ=0 ==="
GGML_CUDA_FWHT_MMQ=0 "$BENCH" -m "$MODEL" -fa 1 -p 128,512 -n 0 -r 3
