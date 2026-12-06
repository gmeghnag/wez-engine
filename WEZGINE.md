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

## Same-Hardware Benchmark (1x RTX 5090 @ 575W, Stock 13801 MHz)

Exact `bench/josef_bench.py` prompts (Qwen4-35B-A3B NVFP4 + DFlash2, `temperature=0`, `enable_thinking=False`, median of 3 runs):

| Engine | Mem Clock | QA | Code | SVG | CodeGen | LongCode | Chat | Prose | Prefill (16k cold) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `PickleEngine` (`8279d33`, same box) | 13,801 MHz (stock) | 20/20 | 5/5 | 1,135.9 | 925.1 | 909.8 | 587.5 | 547.3 | 18,990 (0.845s) |
| `PickleEngine` (Josef desktop, OC) | 15,001 MHz (+1200) | 20/20 | 5/5 | 1,245 | 1,028 | — | 590 | 534 | 19,323 |
| `wezgine` (`4a43aaa`, same box) | 13,801 MHz (stock) | 20/20 | 5/5 | 1,256.1 | 1,083.6 | 1,103.9 | 630.2 | 569.1 | 24,735 (0.649s) |
| **`wez-engine` (`5f6b3d7`, same box)** | **13,801 MHz (stock)** | **20/20** | **5/5** | **1,266.9 (+11.5%)** | **1,091.3 (+18.0%)** | **1,070.0 (+17.6%)** | **632.2 (+7.6%)** | **570.1 (+4.2%)** | **26,810 pp16384 / 26,466 SSE (+41.2%, 0.606s)** |

### Sampled Mode (`temperature=0.6, top_p=0.95, top_k=20`, 3-run median)

| Workload | `wezgine` (Full FP8 head) | `wezgine` (`exp-wz14` Screened Sampled) | Speedup |
|---|---:|---:|---:|
| SVG (`T=0.6`) | 1,003.9 tok/s | **1,079.5 tok/s** | **+7.5%** |
| Think (`T=0.6`, reasoning ON) | 915.6 tok/s | **1,057.0 tok/s** | **+15.4%** |
| Code (`T=0.6`) | 759.6 tok/s | **796.3 tok/s** | **+4.8%** |
| Chat (`T=0.6`) | 528.4 tok/s | **543.5 tok/s** | **+2.9%** |

## Latest Optimizations (`exp-wz17` – `exp-wz24`, `5f6b3d7`)

- **`exp-wz17` (`94f1276`):** Dropped redundant FP16 `hi+lo` split in `qsa_attention_kernel` during `fast_prefill` (`T >= 2048`, FP8 K/V) → `+6.1%` 16k prefill (`24,613 -> 26,104 tok/s`).
- **`exp-wz18` (`3f4044d`):** Token-indexed `a4x` FP4 quantization in `moe_prefill.cu` (quantize `x` once per token instead of `8x`, L2-resident, `-66 MB` workspace VRAM) → `26,331 tok/s` `pp16384`.
- **`exp-wz19` (`6b3077f`):** Overlapped CPU PLE gather during layers `2..39` via `ple_done_evt_` + skipped overwritten non-tail DFlash2 context materializations + removed inter-chunk sync bubbles → `26,700 tok/s` `pp16384` (beats Basalt v0.7.0 `26,639 tok/s`).
- **`exp-wz22` (`fc17347`) + `exp-wz24` (`5f6b3d7`):** Full Blackwell PDL (`pdl_launch`/`pdl_trigger`/`pdl_wait`/`pdl_coherent`) chain across all `dflash.cu` kernels (`dflash_draft_block` + `dflash_capture_tap` + `dflash_rmsnorm_bf16` + `dflash_context_kv_write`) → `+13.9 / +9.8 tok/s` on `coding-chat` (`1,296.6 / 903.8` greedy, `991.5 / 765.4` sampled), `SVG 1,266.9`, `CodeGen 1,091.3`, `Chat 632.2`, `Prose 570.1`.
- **`exp-wz23` (`d8a7078`):** Reciprocal FMUL + vectorized `float2` stores in `qsa/indexer.cu` → **`26,810.4 ± 6.2 tok/s` `pp16384`** (`+110 tok/s`, `+41.2%` vs original `PickleEngine`).

## NVIDIA AIPerf `0.14.0` Streaming Benchmark (1x RTX 5090, Stock 13,801 MHz)

Measured against live `qwengine-serve` (`/v1/chat/completions`, SSE streaming, 5 mixed real coding prompts, `max_tokens=512`, `temperature=0`, `enable_thinking=False`, 3 warmup requests):

| Metric | `c=1` (15 reqs) | `c=4` (24 reqs) |
|---|---:|---:|
| **TTFT** *(p50 / p95 / p99)* | **20.3 / 20.7 / 20.8 ms** | 1,672 / 1,858 / 1,859 ms *(single-slot queue)* |
| **Inter-Token Latency (ITL)** *(p50 / avg / p95)* | **1.02 / 1.06 / 1.36 ms** | **1.02 / 1.07 / 1.37 ms** |
| **Output Throughput / User** *(p50 / avg / p99)* | **982.0 / 963.4 / 1,174.9 tok/s** | **981.2 / 954.0 / 1,174.5 tok/s** |
| **Aggregate Output Throughput** | **906.4 tok/s** (1.77 req/s) | **898.6 tok/s** (1.76 req/s) |
| **End-to-End Request Latency (512 tok)** *(p50 / p99)* | **0.54s / 0.72s** | 2.27s / 2.37s |

## 5-Harness Official SWE-bench Verified 30 (Same `wez-engine` Server, 131k ctx)

Evaluated with official `swebench.harness.run_evaluation` (`SWE-bench/SWE-bench_Verified`) Docker containers on 1x RTX 5090:

| Rank | Harness | Resolved | Precision on Patches |
|---:|---|---:|---:|
| 1 | **`dsh` (`0.2.2-rc.5`)** | **28 / 30 (93.3%)** | 28/28 (100%) |
| 2 | **`OpenCode 2` (`v2.4.5`)** | **27 / 30 (90.0%)** | 27/30 (90%) |
| 3 | **`Pi` (`1.7.0`)** | **26 / 30 (86.7%)** | 26/29 (90%) |
| 4 | **`OpenHands` (`1.66.0`)** | **23 / 30 (76.7%)** | 23/26 (88.5%) |
| 5 | **`Claude Code` (`2.1.319`, bridge)** | **13 / 30 (43.3%)** | 13/13 (100%) |

## Realistic Multi-Turn Growing-Context Coding Session (`T=0.6`, 131k ctx)

Back-and-forth user <-> coding-agent turns filling context from `3.1k` to `124.5k` tokens (`bench_long_session.py`, `temperature=0.6`, `top_p=0.95`, `top_k=20`, streaming SSE):

| Context Depth | Cached Turn TTFT | Sampled Decode | Turn-1 Needle Recall |
|---:|---:|---:|---:|
| `3,145` tok | 22.5 ms | 811.7 tok/s | — |
| `22,741` tok | 25.2 ms | 1,393.8 tok/s | — |
| `36,797` tok | 24.7 ms | 1,435.0 tok/s | — |
| `78,364` tok | 28.9 ms | 1,372.4 tok/s | — |
| `111,195` tok | 31.2 ms | 1,344.8 tok/s | — |
| **`124,524` tok** | **34.2 ms** | **1,337.4 tok/s** | **Pass (Exact)** |

*(Long-context VRAM on 1x RTX 5090 32 GB: `--ctx 131072 --kv k8v8` uses ~22.6 GiB; `--ctx 262144 --kv k8v4` fits cleanly in 23.31 GiB.)*
