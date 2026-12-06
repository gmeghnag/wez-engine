# wezgine — High-Speed Qwen4-35B-A3B Engine (RTX 5090 / SM120a)

Built on top of the Apache-2.0 `qwengine` / `pickle-engine` SM120a NVFP4 + DFlash2 architecture, with new Blackwell-native optimizations inspired by Basalt and custom SM120a kernels.

## Key Improvements over `pickle-engine` (`8279d33`)

1. **INT8 Tensor Core (`m16n8k32`) Screened 2-bit Proxy `lm_head`** (`src/model/screened_lm_head.cu`):
   - Packs the 248,320 × 2,048 FP8 `lm_head` (509 MiB) into a tile-16, group-64 2-bit proxy + FP16 scales (143 MiB, 3.56× less HBM traffic) at model load.
   - Stage 1 runs 170 CTAs (1.00 exact wave on RTX 5090) using `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with zero warp shuffles and zero spills (`launch_bounds(256, 3)`), keeping top-2 per CTA (340 candidates).
   - Stage 2 evaluates exact FP8-E4M3 dot products on the 340 candidates + all `drafts[0..T-2]`, fused directly with greedy decode/verify acceptance.
   - Cuts **-202 to -212 µs/step across ALL T=1..8** (`T=1`: 2908 → 2695 µs; `T=8`: 4407 → 4198 µs on stock 13801 MHz).
   - Toggleable via `WEZGINE_SCREEN_LM_HEAD=0|1` (default `1`).

2. **Parallel 16-Candidate DFlash2 Selector + Self-Calibrating Per-Draft Confidence** (`src/kernels/dflash/dflash.cu`, `src/engine/speculation.{h,cpp}`):
   - Replaces 224 serial `__syncthreads()` barriers in `dflash_select_candidates_kernel` with 16 concurrent 16-thread candidate evaluators + 4-step sub-warp shuffles (14 barriers total).
   - Emits per-slot top-1 softmax confidence `mtp_conf[7]` even in greedy mode (`<0.2 µs`).
   - Self-calibrating per-round verify-width controller (`WEZGINE_CONF_GAMMA=1.25`) + re-measured `kBlockStepShape` + tighter `kBlockFullMargin=0.015`.

3. **Gated Blackwell FP8 `A8` Prefill Tensor Cores** (`src/kernels/linear/fp8/fp8_a8.cu`, `src/model/forward.cpp`):
   - Adds missing Qwen4 `K ∈ {256, 512, 2048, 4096, 8192}` quantize instantiations in `fp8_a8.cu`.
   - Activates `Fp8LinearPath::A8` on clean single-stream projections (`K ∈ {512, 2048, 4096}`) above `PICKLE_FAST_PREFILL_MIN` (2048), boosting cold 16k prefill by **+17.2%** (`18,990 → 22,247 tok/s`) with zero impact on short-prompt decode (`WEZGINE_A8_PREFILL=0|1|2`, default `1`).

## Same-Hardware Benchmark (`jarvis-linux`, RTX 5090 @ 575W, Stock 13801 MHz)

Exact `bench/josef_bench.py` prompts (`OpenUncensored` Qwen4-35B-A3B NVFP4 + DFlash2, `temperature=0`, `enable_thinking=False`, median of 3 runs):

| Engine | QA | Code | SVG | CodeGen | LongCode | Chat | Prose | Prefill (16k cold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PickleEngine` (`8279d33`) | 20/20 | 5/5 | 1,135.9 | 925.1 | 909.8 | 587.5 | 547.3 | 18,990 |
| **`wezgine` (`wz05-a8m1`)** | **20/20** | **5/5** | **1,238.3 (+9.0%)** | **1,078.9 (+16.6%)** | **1,022.8 (+12.4%)** | **638.3 (+8.6%)** | **569.2 (+4.0%)** | **22,247 (+17.2%)** |
| **`wezgine` (`wz06-g1.25`)** | **20/20** | **5/5** | **1,225.9 (+7.9%)** | **1,061.6 (+14.8%)** | **1,016.5 (+11.7%)** | **630.5 (+7.3%)** | **567.5 (+3.7%)** | **21,083 (+11.0%)** |
