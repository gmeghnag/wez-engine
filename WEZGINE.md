# wezgine — High-Speed Qwen4-35B-A3B Engine (RTX 5090 / SM120a)

Built on top of the Apache-2.0 `qwengine` / `pickle-engine` SM120a NVFP4 + DFlash2 architecture, with Blackwell-native SM120a kernel, scheduling, and prefill optimizations.

## Key Improvements over `pickle-engine` (`8279d33`)

1. **INT8 Tensor Core (`m16n8k32`) Screened 2-bit Proxy `lm_head` — Greedy & Sampled** (`src/model/screened_lm_head.cu`, `src/model/step_graph.cpp`):
   - Packs the 248,320 × 2,048 FP8 `lm_head` (509 MiB) into a tile-16, group-64 2-bit proxy + FP16 scales (143 MiB, 3.56× less HBM traffic) at model load.
   - Stage 1 runs 170 CTAs (1.00 exact wave on RTX 5090) using `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with zero warp shuffles and zero spills (`launch_bounds(256, 3)`): top-2/CTA (`340` cands) in greedy mode, top-4/CTA (`680` cands) in sampled mode.
   - Stage 2 evaluates exact FP8-E4M3 dot products on the candidate shortlist + `drafts[0..T-2]`:
     - **Greedy mode:** fused directly with greedy decode/verify acceptance (**-202 to -212 µs/step** across all `T=1..8`).
     - **Sampled mode (`T > 0`, `top_k <= 20`):** computes exact FP8 logits + `sampling_adjusted_logit` (with lookback penalty overlay) into 43 partial tiles and reuses the exact `sampling_finalize_sample_kernel` / `speculative_sampling_group_finalize_kernel` (**+2.9% to +15.4%** on real-use `T=0.6` chat, code, SVG, and thinking).
   - Toggleable via `WEZGINE_SCREEN_LM_HEAD=0|1` and `WEZGINE_SCREEN_LM_HEAD_SAMPLED=0|1` (both default `1`).

2. **Fused `gdn_gating` + Hybrid Inline `gdn.ab`** (`src/kernels/gdn/`, `src/model/forward.cpp`):
   - Fuses `gdn_gating` directly into the `gdn.ab` BF16 GEMV epilogue (-30 kernel launches & -30 PDL waits per step, 100% bit-exact).
   - Runs `gdn.ab` inline on the main stream at `T == 1 || T >= 7` to eliminate 60 `aux_stream` event barriers when SMs are saturated (**-20 µs** at `T=8` → **4,164 µs/step**, 240.2 steps/s).

3. **Specialized `C5/C6/C7` Schedules + `MinBlocksPerSm=8` on `gr_up` & `moe_shared`** (`src/kernels/linear/fp8/shapes/`):
   - Adds native `C5/C6/C7` FP8 SIMT schedules to `moe_shared` (`n1024_k2048`, `n2048_k512`) and `gr_up` (`n8192_k256`, 80 launches/step) plus `MinBlocksPerSm=8` on `gr_up` (`T=5` -51 µs, `T=6` -32 µs).

4. **Parallel 16-Candidate DFlash2 Selector + Confidence Controller + Suffix-Lookup Tail Splice** (`src/kernels/dflash/dflash.cu`, `src/engine/speculation.{h,cpp}`, `src/engine/engine.cpp`):
   - Replaces 224 serial `__syncthreads()` barriers in `dflash_select_candidates_kernel` with 16 concurrent 16-thread candidate evaluators (14 barriers total).
   - Emits per-slot top-1 softmax confidence `mtp_conf[7]` even in greedy mode (`<0.2 µs`), drives self-calibrating verify-width control (`WEZGINE_CONF_GAMMA=1.25`), and splices high-confidence suffix-lookup drafts (`>0.72`) when DFlash2 tail confidence drops `<0.40` (`WEZGINE_LOOKUP_SPLICE=1`).

5. **Blackwell FP8 `A8` Prefill Tensor Cores + `kSnapshotInterval=16384`** (`src/kernels/linear/fp8/fp8_a8.cu`, `src/model/forward.cpp`, `src/engine/session.h`):
   - Adds missing Qwen4 `K ∈ {256, 512, 2048, 4096, 8192}` quantize instantiations and defaults `WEZGINE_A8_PREFILL=2` above `PICKLE_FAST_PREFILL_MIN` (2048).
   - Raises mid-prefill snapshot interval `4096 → 16384` (eliminating 3 × 17 ms synchronous mid-prefill D2H snapshots while preserving prompt-end & generation-end snapshots).
   - Boosts cold 16k prefill by **+30.3%** (`18,990 → 24,735 tok/s`, 0.845s → 0.649s) and `LongCode` by **+21.3%** (`909.8 → 1,103.9 tok/s`).

## Same-Hardware Benchmark (`jarvis-linux`, RTX 5090 @ 575W, Stock 13801 MHz)

Exact `bench/josef_bench.py` prompts (Qwen4-35B-A3B NVFP4 + DFlash2, `temperature=0`, `enable_thinking=False`, median of 3 runs):

| Engine | Mem Clock | QA | Code | SVG | CodeGen | LongCode | Chat | Prose | Prefill (16k cold) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PickleEngine` (`8279d33`, same box) | 13,801 MHz (stock) | 20/20 | 5/5 | 1,135.9 | 925.1 | 909.8 | 587.5 | 547.3 | 18,990 (0.845s) |
| `PickleEngine` (Josef desktop, OC) | 15,001 MHz (+1200) | 20/20 | 5/5 | 1,245 | 1,028 | — | 590 | 534 | 19,323 |
| **`wezgine` (`4a43aaa`, same box)** | **13,801 MHz (stock)** | **20/20** | **5/5** | **1,256.1 (+10.6%)** | **1,083.6 (+17.1%)** | **1,103.9 (+21.3%)** | **630.2 (+7.3%)** | **569.1 (+4.0%)** | **24,735 (+30.3%, 0.649s)** |

### Sampled Mode (`temperature=0.6, top_p=0.95, top_k=20`, 3-run median)

| Workload | `wezgine` (Full FP8 head) | `wezgine` (`exp-wz14` Screened Sampled) | Speedup |
|---|---:|---:|---:|
| SVG (`T=0.6`) | 1,003.9 tok/s | **1,079.5 tok/s** | **+7.5%** |
| Think (`T=0.6`, reasoning ON) | 915.6 tok/s | **1,057.0 tok/s** | **+15.4%** |
| Code (`T=0.6`) | 759.6 tok/s | **796.3 tok/s** | **+4.8%** |
| Chat (`T=0.6`) | 528.4 tok/s | **543.5 tok/s** | **+2.9%** |
