# Contributing

Contributions, benchmarks on additional Pascal / DP4A GPUs (e.g., GTX 1060, GTX 1070 Ti, GTX 1080, GTX 1080 Ti, Titan Xp, P40, P100), and further kernel optimizations are welcome.

## Before Opening a Pull Request

1. **Keep the patch file in sync** if you modify files inside `llama.cpp/ggml/src/ggml-cuda/` (regenerate `patches/pascal-sm61-ptq1_0.patch` against `PrismML-Eng/llama.cpp` @ `ba8becbe8`).
2. **Verify CUDA correctness** on your GPU:
   ```bash
   ./build/bin/test-backend-ops test -b CUDA0 -o GATED_DELTA_NET
   ./build/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0'
   GGML_CUDA_PTQ1_KB8=0 ./build/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0'
   ```
3. **Include benchmark numbers** (GPU model, CUDA toolkit version, driver version, `llama-bench` command, and before/after `tg128` / `pp4` / `pp8` / `pp512` throughput).

## Reporting Issues

When reporting a bug or regression, please include:
- GPU model and compute capability (`nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv`)
- CUDA toolkit version (`nvcc --version`) and OS/WSL environment
- Repro command and any `GGML_CUDA_*` environment variables set
