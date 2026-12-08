# bonsai-2.5-custom-kernels

Custom NVIDIA Pascal (`sm_61` / DP4A) CUDA kernel improvements for running **Ternary-Bonsai-2.5-27B (`PTQ1_0`, 1.75 bpw ternary, 5.57 GiB)** on PrismML's `llama.cpp` fork (`prism` @ `ba8becbe8`).

## Repository Contents

- [`llama.cpp/`](llama.cpp/) — Full modified PrismML `llama.cpp` source tree (based on `prism-b12303-ba8becb` / `ba8becbe8`), ready to build directly.
- [`patches/pascal-sm61-ptq1_0.patch`](patches/pascal-sm61-ptq1_0.patch) — Clean unified diff of all 14 modified CUDA files for applying directly onto your own `PrismML-Eng/llama.cpp` checkout.
- [`scripts/bench_pascal.sh`](scripts/bench_pascal.sh) — Reproducible correctness (`test-backend-ops`) and `llama-bench` ablation script.
- [`LICENSE`](LICENSE) & [`NOTICE`](NOTICE) — MIT License and upstream / third-party attribution.

## Quick Start

### Option 1: Build directly from this repository

Requires CUDA Toolkit 12.x (tested with CUDA 12.8), CMake, Ninja (or Make), and a Pascal / DP4A NVIDIA GPU (`sm_61`, e.g., GTX 1060 / 1070 / 1080 / 1080 Ti / Titan Xp / P40).

```bash
git clone https://github.com/PatrMo/bonsai-2.5-custom-kernels.git
cd bonsai-2.5-custom-kernels

cmake -S llama.cpp -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=61

cmake --build build --target llama-bench llama-cli llama-server test-backend-ops -j
```

Run correctness tests and benchmarks:

```bash
./scripts/bench_pascal.sh /path/to/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf build
```

### Option 2: Apply only the patch to upstream `PrismML-Eng/llama.cpp`

```bash
git clone https://github.com/PrismML-Eng/llama.cpp.git
cd llama.cpp
git checkout ba8becbe8
git apply /path/to/bonsai-2.5-custom-kernels/patches/pascal-sm61-ptq1_0.patch
```

---

## Overview

Upstream `prism` gated `PTQ1_0` mat-vec (`MMVQ`), `PTQ1_0` tiled mat-mul (`MMQ`), `Q8_1` PT layout, `FWHT` fusions, CUDA graphs, and Gated Delta Net (`l8v`/`l8p`) behind Volta/Turing/Ampere compute capabilities (`>= sm_70` / `sm_75` / `sm_80`).

These changes (**14 files modified in `ggml/src/ggml-cuda/`, +1,195 / -48 lines**) extend those paths down to **`GGML_CUDA_CC_DP4A` (`sm_61`)** and introduce custom Pascal-tuned `PTQ1_0` kernels designed for GP104's memory coalescing, `__ldg` L1 caching, register-file occupancy, and lack of Tensor Cores / `cp.async`.

```mermaid
flowchart TD
    A["Input Activation (F32)"] --> B["FWHT + Q8_1 Quantize (quantize.cu: 32-bit packed stores, d_inv)"]
    B --> C{"Batch Size (ncols_dst)"}
    C -->|"1..8 cols (Decode / MTP Verify)"| D["MMVQ PTQ1_0 (mmvq.cu / mmvq-ptq1_0.cuh)"]
    C -->|"> 8 cols (Prefill)"| E["MMQ PTQ1_0 DP4A (mmq.cu / mmq-vec-dot.cuh)"]
    D -->|"bpr % 8 == 0 & KB8=1"| D1["mul_mat_vec_ptq1_0_pascal_kb8 (32 rows x 8 K-blocks, shared s_y, 0 spills)"]
    D -->|"Fallback & PASCAL=1"| D2["mul_mat_vec_ptq1_0_pascal (coalesced 7x128B warp smem staging)"]
    E --> E1["Single-pass Tile Loader (mmq-load-tiles.cuh)"]
    E1 --> E2["Register-tiled DP4A Vec-Dot (mmq-vec-dot.cuh, hoisted dA)"]
    F["Gated Delta Net (S_v=128)"] --> G["l8v / l8p Kernels (__ldg fallback replacing cp.async)"]
    H["Thin F32 Projections (<= 512 rows)"] --> I["MMVF Fast Path (mmvf.cu)"]
```

---

## Detailed Improvements by Subsystem

### 1. Custom Pascal `PTQ1_0` Mat-Vec (`MMVQ`) Kernels

**Files:** `ggml/src/ggml-cuda/mmvq-ptq1_0.cuh` (`+976`), `ggml/src/ggml-cuda/mmvq.cu` (`+3/-5`), `ggml/src/ggml-cuda/common.cuh` (`+1/-1`)

- **Enabled `PTQ1_0` PT layout and MMVQ on Pascal (`sm_61`):**
  - Lowered `GGML_CUDA_Q8_1_PT` layout selection in `common.cuh` from `GGML_CUDA_CC_TURING` to `GGML_CUDA_CC_DP4A`.
  - Lowered `ggml_cuda_should_use_mmvq` for `GGML_TYPE_PTQ1_0` in `mmvq.cu` from Turing to DP4A, keeping MMVQ active up to `MMVQ_MAX_BATCH_SIZE` (**8 columns**) on Pascal (`cc < GGML_CUDA_CC_VOLTA`), matching Hopper's cutoff since Pascal lacks Tensor Cores.
- **Kernel 1 — Coalesced Warp-Staged Kernel (`mul_mat_vec_ptq1_0_pascal`):**
  - Addresses GP104's uncoalesced global memory penalty on `block_ptq1_0` (28 bytes = 7 `uint32_t`, which causes 7x cache-sector replay when lanes load stride-28B directly without `__ldg`).
  - Each warp cooperatively loads 32 contiguous blocks (`224 uint32_t = 896 B`) via 7 coalesced 128-byte `__ldg` loads into per-warp shared memory (requiring only `__syncwarp`, no `__syncthreads`).
  - Lane `l` reads `warp_smem[l * 7 + k]`: since `gcd(7, 32) = 1`, all 7 shared-memory reads are **bank-conflict-free**.
  - Includes a dual-row block dot (`ptq1_0_pascal_block_dot_dual`) that loads vectorized `int4` activations once and reuses them across fused `gate + up` projections.
  - Replaces serial `bpr` summation in the epilogue with a parallel 8-lane sub-warp `__shfl_xor_sync` reduction.
- **Kernel 2 — Shared-Activation KB8 Kernel (`mul_mat_vec_ptq1_0_pascal_kb8`, primary path):**
  - Launches **256 threads** organized as **32 rows x 8 K-blocks** (`r = tid >> 3`, `kb = tid & 7`), streaming 8 K-blocks per iteration (matches all Bonsai 2.5 shapes where `bpr` is in `{40, 48, 136}`, all exact multiples of 8).
  - Stages an 8-block x `ncols` activation tile into `s_y[ncols][8][37]` (stride 37 avoids shared-memory bank conflicts) **once for all 32 rows** — giving **32x activation reuse** (**64x** with fused `gate + up`), eliminating the L1/L2 activation bandwidth bottleneck for `ncols = 1..8`.
  - Stages weights into `w_smem[32][56]` via coalesced loads with zero bank conflicts on both write and read.
  - Accumulates directly in registers across `K` (**zero partials shared memory**), reducing across the 8 K-block lanes at the end via a 3-shuffle butterfly (`__shfl_xor_sync` at offsets 4, 2, 1).
  - Dispatched first in `mul_mat_vec_ptq1_0_pt_switch` when `bpr % 8 == 0`, `!ggml_cuda_batch_invariant()`, and 4-byte weight alignment holds; otherwise falls back to `mul_mat_vec_ptq1_0_pascal` for `ncols_dst <= 4` (and generic PT for `5..8`, avoiding the coalesced kernel's 5–8 column regression).

---

### 2. Custom Pascal `PTQ1_0` DP4A `MMQ` Path & Single-Pass Tile Loader

**Files:** `ggml/src/ggml-cuda/mmq-vec-dot.cuh` (`+111`), `ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh` (`+14`), `ggml/src/ggml-cuda/mmq-load-tiles.cuh` (`+12/-18`), `ggml/src/ggml-cuda/mmq.cu` (`+2/-1`), `ggml/src/ggml-cuda/mmq.cuh` (`+1/-1`)

- **Enabled `PTQ1_0` MMQ on DP4A GPUs:**
  - Extended `ggml_cuda_should_use_mmq` in `mmq.cu` to allow `GGML_TYPE_PTQ1_0` whenever `ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A`.
  - Added 11 Pascal DP4A tile configurations in `mmq-config-pascal-dp4a.cuh` (`I = 64` fallback for `J in {8, 16, 32, 64}` and `I = 128` for `J in {8, 16, 24, 32, 40, 48, 64}`).
- **Register-Tiled Pascal DP4A Inner Loop (`ggml_cuda_mmq_vec_dot_ptq1_0_q8_1_dp4a`):**
  - Hooked into `ggml_cuda_mmq_get_util_funcs` in `mmq.cuh`, replacing the generic `q8_0_q8_1_dp4a` dot product.
  - Tiles columns in groups of up to `JGRP = 4` to keep live registers `<= 96` (0 stack spills, maintaining 2 blocks/SM occupancy on GTX 1070).
  - Broadcasts 64-bit `LDS.64` (`int2`) loads for `y_qs` (0 bank conflicts across the warp) and streams `x_qs` one word at a time (0 bank conflicts on stride 65), reusing `x_qs` across columns and `y_qs` across rows (4x–5.5x less shared-memory traffic).
  - Hoists the 128-element `PTQ1_0` block scale `dA` out of the 4 `Q8_1` sub-blocks (4x fewer `dA` loads and `FMUL`s).
- **Eliminated Second Global Pass in Tile Loader (`ggml_cuda_mmq_load_tiles_ptq1_0`):**
  - In `mmq-load-tiles.cuh`, `lane == 7` already holds word 6 whose upper 16 bits contain `bxi->d` (fp16 scale). Extracting `__half2float(__ushort_as_half(packed >> 16))` and broadcasting directly to `x_df` removes the separate global-memory pass over `bxi->d` (benefits both DP4A and Turing+ MMA builds).

---

### 3. Gated Delta Net (`l8v` / `l8p`) Backported to Pre-Ampere / Pascal

**Files:** `ggml/src/ggml-cuda/gated_delta_net.cu` (`+4/-4`), `ggml/src/ggml-cuda/gated_delta_net_l8.cuh` (`+8/-2`), `ggml/src/ggml-cuda/gated_delta_net_l8p.cuh` (`+30/-2`)

- Lowered architecture gates for `gdn_cols_per_warp` (4 columns/warp at `S_v == 128`), `l8p`, and `l8v` from `GGML_CUDA_CC_AMPERE` to `GGML_CUDA_CC_DP4A`, and enabled `gdn_l8p_cfg` by default on Pascal (`DP4A <= cc < VOLTA`).
- Replaced Ampere-only `cp.async.ca.shared.global` / `cp.async.commit_group` / `cp.async.wait_group` instructions with `#if __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE` guards and synchronous `__ldg`-based shared-memory staging fallbacks on pre-Ampere GPUs.

---

### 4. FWHT Quantization, Graph Fusion, CUDA Graphs, Thin `MMVF` & Profiling

**Files:** `ggml/src/ggml-cuda/quantize.cu` (`+14/-5`), `ggml/src/ggml-cuda/ggml-cuda.cu` (`+12/-6`), `ggml/src/ggml-cuda/mmvf.cu` (`+5/-5`)

- **`fwht_quantize_q8_1` (`quantize.cu`):**
  - Replaced per-element division `xi / d` with multiplication by precomputed `d_inv = 127.0f / amax`.
  - Packed 4 adjacent `int8_t` quants across lanes via `__shfl_down_sync` into a single aligned 32-bit global store for `SOA_ISUM` (**4x fewer `STG` instructions**).
  - Moved the float `warp_reduce_sum(xi)` inside the non-`SOA_ISUM` / non-`PT` branch so `PT` and `SOA_ISUM` paths skip the redundant reduction.
- **FWHT + MMQ & GLU Fusions (`ggml-cuda.cu`):**
  - Lowered `ggml_cuda_try_glu_fwht_mmq` and `ggml_cuda_try_fwht_q8` minimum architecture from `GGML_CUDA_CC_TURING` to `GGML_CUDA_CC_DP4A`, defaulting `FWHT_MMQ` and `FWHT_MMQ_GLU` to **ON** on Pascal.
- **CUDA Graphs on Pascal (`ggml-cuda.cu`):**
  - Lowered the CUDA graph disable threshold from `cc < GGML_CUDA_CC_VOLTA` to `cc < GGML_CUDA_CC_PASCAL`, enabling graph capture/replay on GTX 10-series GPUs.
- **Thin F32 `MMVF` Fast Path (`mmvf.cu`):**
  - Broadened the `src0_ne[1] <= 512 && ne11 <= MMVF_MAX_BATCH_SIZE` F32 vector-kernel fast path (used by thin projections like the 48-row GDN `ssm_alpha`/`ssm_beta`) from Ampere-only to all NVIDIA GPUs.
- **Configurable Op Timing (`ggml-cuda.cu`):**
  - `GGML_CUDA_OP_TIMING` now accepts an integer reporting cadence (`report_every`, defaulting to `100` when set to `1`).

---

## Verification & Benchmark Results (GTX 1070, `sm_61`)

Measured on an **NVIDIA GeForce GTX 1070 (8 GiB, `sm_61`)** with a Release `CMAKE_CUDA_ARCHITECTURES=61` build against `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (`5.57 GiB`, `26.90 B` params, `-fa 1`).

### Correctness (`test-backend-ops test -b CUDA0`)
- `GATED_DELTA_NET`: **74 / 74 passed**
- `MUL_MAT (type_a=ptq1_0)`: **255 / 255 passed**

### End-to-End `llama-bench` & Ablation Study (`t/s`, `-r 3`)

| Configuration | `tg128` | `pp4` (MTP verify) | `pp8` | `pp128` | `pp512` | `pp2048` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **All custom Pascal ON (default)** | **24.98 ± 0.03** | **59.14 ± 2.47** | **68.88 ± 1.21** | 160.99 ± 1.35 | 173.69 ± 0.13 | **171.08 ± 0.32** |
| `GGML_CUDA_PTQ1_KB8=0` *(coalesced `1..4`, generic PT `5..8`)* | 23.79 ± 0.04 | 39.33 ± 1.08 | **48.30 ± 0.63*** | — | — | — |
| `GGML_CUDA_PTQ1_PASCAL=0` *(generic PT MMVQ)* | 20.98 ± 0.08 | 22.16 ± 0.37 | 50.23 ± 0.68 | — | — | — |
| `GGML_CUDA_DISABLE_GRAPHS=1` *(no CUDA graphs)* | 23.64 ± 0.20 | 58.96 ± 0.30 | 68.66 ± 0.19 | — | — | — |
| `GGML_CUDA_FWHT_MMQ=0` *(no FWHT+MMQ fusion)* | — | — | — | 157.71 ± 0.65 | 169.32 ± 0.18 | — |
| `GGML_CUDA_GDN_L8P=0` *(no GDN L8P)* | — | — | — | **162.82 ± 0.30** | **175.50 ± 0.41** | 170.38 ± 0.14 |

**Measured impact by feature:**
- **KB8 MMVQ (`mul_mat_vec_ptq1_0_pascal_kb8`)**: **`+19.1%`** on `tg128`, **`+166.9%` (2.67x)** on `pp4`, and **`+37.1%`** on `pp8` over generic PT.
- **Fallback cap (`ncols_dst <= 4` on `mul_mat_vec_ptq1_0_pascal`)**: `*` When `KB8` is bypassed (`GGML_CUDA_PTQ1_KB8=0`, `bpr % 8 != 0`, or batch-invariant mode), capping the coalesced fallback at `ncols_dst <= 4` lifted `pp8` from `25.01 ± 0.17 t/s` to **`48.30 ± 0.63 t/s`** (+93%), matching generic PT while retaining the `+77.5%` coalesced win at `pp4` and `+13.4%` at `tg128`.
- **CUDA Graphs on Pascal**: **`+5.7%`** on `tg128` (`24.98` vs `23.64 t/s`).
- **FWHT + MMQ Fusion**: **`+2.1%`** on `pp128` and **`+2.6%`** on `pp512`.
- **Pascal DP4A MMQ (`PTQ1_0`)**: Achieves **`173.7 t/s`** end-to-end `pp512` and **`9.87 TFLOPS`** (`9.24 ms`) on `17408 x 512 x 5120` (on a GPU with 6.5 TFLOPS FP32 peak).

### Isolated Kernel Microbenchmarks (`test-backend-ops perf -b CUDA0`)

#### `MUL_MAT (type_a=ptq1_0, type_b=f32)`
| Shape `(m, n, k)` | `KB8` (default) | Coalesced (`KB8=0`) | Generic PT (`PASCAL=0`) | `KB8` vs Generic PT |
| --- | ---: | ---: | ---: | ---: |
| `17408 x 1 x 5120` | **116.0 us** (1.54 TF) | 118.1 us (1.51 TF) | 118.1 us (1.51 TF) | 1.02x |
| `5120 x 1 x 17408` | 121.9 us (1.46 TF) | 125.3 us (1.42 TF) | **118.0 us** (1.51 TF) | 0.97x |
| `10240 x 1 x 5120` | **70.1 us** (1.50 TF) | 73.1 us (1.43 TF) | 74.3 us (1.41 TF) | 1.06x |
| `17408 x 4 x 5120` | 192.8 us (3.70 TF) | 381.9 us (1.87 TF) | **173.7 us** (4.10 TF) | 0.90x |
| `5120 x 4 x 17408` | **204.0 us** (3.50 TF) | 394.9 us (1.81 TF) | 292.6 us (2.44 TF) | **1.43x** |
| `17408 x 8 x 5120` | **351.6 us** (4.06 TF) | 1141.8 us (1.25 TF) | 454.7 us (3.14 TF) | **1.29x** |
| `5120 x 8 x 17408` | **393.1 us** (3.63 TF) | 1085.1 us (1.31 TF) | 761.3 us (1.87 TF) | **1.94x** |
| `17408 x 512 x 5120` *(MMQ)* | **9.24 ms (9.87 TF)** | 9.34 ms (9.77 TF) | 9.34 ms (9.77 TF) | 1.01x |

#### `GATED_DELTA_NET` (`GDN_L8P=1` vs `0`)
| Shape | `GDN_L8P=1` | `GDN_L8P=0` | Speedup |
| --- | ---: | ---: | ---: |
| `heads=4, S=128, T=256, v_rep=1` | **148.4 us** | 327.6 us | **2.21x** |
| `heads=4, S=128, T=512, v_rep=1` | **290.2 us** | 648.7 us | **2.24x** |
| `heads=4, S=128, T=1024, v_rep=1` | **574.7 us** | 1286.5 us | **2.24x** |
| `heads=16, S=128, T=128, v_rep=3` *(Bonsai 2.5)* | 777.9 us | 781.6 us | 1.00x |
| `heads=16, S=128, T=1024, v_rep=3` *(Bonsai 2.5)* | 6078.2 us | 6059.4 us | 1.00x |

---

## Runtime Environment Knobs

| Env Variable | Default on Pascal (`sm_61`) | Effect |
| --- | --- | --- |
| `GGML_CUDA_PTQ1_PASCAL` | `1` (enabled) | Enables custom Pascal `PTQ1_0` MMVQ kernels (`0` falls back to generic PT). |
| `GGML_CUDA_PTQ1_KB8` | `1` (enabled) | Enables `mul_mat_vec_ptq1_0_pascal_kb8` when `bpr % 8 == 0` (`0` uses `mul_mat_vec_ptq1_0_pascal`). |
| `GGML_CUDA_GDN_L8P` | `1` (enabled) | Controls GDN `l8p` prefill kernel (`0` disables). |
| `GGML_CUDA_FWHT_MMQ` | `1` (enabled) | Controls FWHT + MMQ prefill fusion. |
| `GGML_CUDA_FWHT_MMQ_GLU` | `1` (enabled) | Controls GLU + FWHT + MMQ fusion. |
| `GGML_CUDA_OP_TIMING` | unset (off) | When set to `N > 1`, reports per-op CUDA timings every `N` graphs (default `100`). |

---

## Notes

> [!NOTE]
> **`GDN_L8P` auto-selection on Pascal:** In `gated_delta_net.cu`, `gdn_l8p_cfg` (`auto`) checks shared-memory residency across all SMs (`per_sm * (stage_bytes + 1024) <= smpsm`). On GTX 1070 (15 SMs, 96 KiB/SM), low-head-count GDN shapes (`head_count=4`) fit and gain **2.0x–2.24x**, while Bonsai 2.5's 48 V-heads (`head_count=16, v_repeat=3`) require 26 blocks/SM and cleanly fall through (`c = 0`) to the standard `cols_per_warp = 4` kernel (`1.00x` in isolated perf; the ~1% `pp512` difference in `llama-bench` is run-to-run clock variance).

---

## Upstream Attribution & License

- This repository's custom kernels, patch, scripts, and documentation are licensed under the **MIT License** — see [`LICENSE`](LICENSE).
- Modified `llama.cpp` sources under [`llama.cpp/`](llama.cpp/) are derived from [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp) (`prism` @ `ba8becbe8`), licensed under the **MIT License** (Copyright (c) 2023-2026 The ggml authors). See [`NOTICE`](NOTICE) and `llama.cpp/LICENSE` for full third-party attribution.
- See [`CONTRIBUTING.md`](CONTRIBUTING.md) for guidelines on submitting benchmarks on other Pascal GPUs or further kernel optimizations.
