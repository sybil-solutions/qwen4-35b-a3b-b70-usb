# Qwen4-35B-A3B (4-bit EXL3) on Single Intel Arc Pro B70 + Mac mini M4 — Speed-Climb Plan & Ledger

## Hardware & Mandatory Configuration
- **Model:** `turboderp/Qwen4-35B-A3B-exl3@4.17bpw_h5_ng8` (SHA `daa9b5fc34816312ed38e4e3602c59fc47a597d7`, 38.28 GiB total)
- **Single GPU:** Intel Arc Pro B70 (32 GB GDDR6, Xe2 BMG-G31, 456 GB/s) over Chestnut ASM2464 USB4
  - **100% of core 4-bit weights + all 10,240 trunk experts + MTP + 256 MTP experts resident in single B70 VRAM (`18.36 GiB`) — ZERO expert offloading!**
  - **Maxed-out 8-bit (`Q8_0`) KV cache** — up to FULL `1,048,576` tokens (`11.26 GiB` KV + FP16 QSA `k_pool`)!
- **Mac mini M4 (16 GiB unified RAM + Apple Fabric NVMe):**
  - **Engram (`ngram_embedding.safetensors`, 19.37 GiB, 128 shards, K=8 `mul1`)**: 4-way set-associative RAM row cache (`4096 MiB` = 31.6M rows) + 8-thread `F_NOCACHE=1` parallel NVMe `pread` (`0.00 MiB` swap!).
  - **Vision (`model.visual.*`, 27-layer ViT)**: Native Apple M4 Metal GPU via `mlx.core` (`ZERO` B70 VRAM tax!) + exact 3D Interleaved MRoPE `[11, 11, 10]` on B70!
- **Speculative Decoding ON:** Built-in 1-layer Hybrid MTP (`mtp4.safetensors`, K=1..5 chained on-GPU in 1 USB call) + `RadixArk/Qwen4-35B-A3B-Dflash2` (7-token parallel drafter) A/B candidate!

## Climb Plan (Continuous Autonomous Loop)
1. **Sprint 1 — Full Bring-Up & 100% Verification Gates:**
   - Build `libb70native.dylib`, `libqwen4.dylib`, `qwen4_manifest.bin` on `seros-mac-mini-1`.
   - Pass `--selftest` (Engram K=8, K=6 embed, EsimdGemvK8 vs EsimdDpasK8MB4, 40L M=1 vs MTP K=4 exact token parity!).
   - Pass ALL server gates: `load`, `chat`, `reasoning`, `tools`, `vision` (`test-1.jpeg`), `context` (8K/32K/128K/512K/~1M needle!), `swap == 0.00 MiB`.
   - Record Sprint 1 Baseline waterfall & metrics in `ledger.jsonl`.
2. **Sprint 2 — Waterfall Profile & Split-K / Barrier / Fusion Climb (M=1 & Verify):**
   - Instrument exact per-sublayer waterfall on B70 (HC, GDN, QSA, Shared, Routed MoE, LM Head, MTP draft, Rollback, Post-verify, Mac Engram).
   - Fuse `moe_k4_combine_apply` + next layer's `gr_rmsnorm_f16` (eliminates 40 barriers & 40 full stream-stack reads!).
   - Merge `rec_ckpt_replay[n_acc] + rec_mtp_post[n_acc] + rec_mtp_draft[K]` into ONE single combined post-verify+draft mega-batch (cuts USB calls/round from 4 -> 2!) AND overlap Mac mini Engram lookup behind MTP draft!
   - Tune `B70_RING_FIFO=1`, `B70_SKIP_D2H_FENCE=1`, split-K `P` across all GEMV/DPAS projections.
3. **Sprint 3 — Speculative Decoding Climb (MTP K=1..5 vs DFlash2 Parallel 7-Token Drafter):**
   - Sweep MTP `K=1..5` across coding, prose, math, and long-context prompts.
   - Implement & A/B test `RadixArk/Qwen4-35B-A3B-Dflash2` (1 single 7-token parallel pass vs sequential MTP) and pick the highest verified tok/s winner!
4. **Sprint 4 — Hyper-Connection & K=8/K=4 Kernel Bandwidth Optimization:**
   - Optimize `hc.down` + `hc.inject` + `hc.up` (`654 MiB` FP16 = ~22% of M=1 traffic!): fused Xe2 ESIMD GR kernels (`EsimdGrDownInject`, `EsimdGrUpMixM1/MB4`), evaluate `Q8_0` HC quantization (`327 MiB`, 2× less traffic) with strict exactness/KL gate!
   - Fused single-pass `EsimdMoeK4GateUp` + 2-tile/4-tile occupancy tuning for `EsimdGemvK8` and `EsimdDpasK8`.
5. **Sprint 5 — Prefill Rocket (>3,000–5,000+ tok/s) & Vision Compilation (<150 ms warm):**
   - Chunk size `C=64..256`, Direct-Folded VNNI `EsimdGemmVnniDirect32x32` for K=8 dense projections, chunked WY/DPAS GDN prefill, pre-compiled MLX Vision encoder (`mx.compile`).
6. **Sprint 6 — Concurrency (C1/C2/C4) + Full 1M 8-bit KV Needle Ladder + Registry PR:**
   - C2/C4 continuous batching with MTP / multi-slot QSA sparse indexer, full context ladder (`8K -> 32K -> 128K -> 256K -> 512K -> 1M` needle exact!), live Canvi dashboard + inline charts + `sybil-solutions/qwen4-35b-a3b-b70-usb` repo + verified `local-ai-registry` `lab.py` recipe PR!
