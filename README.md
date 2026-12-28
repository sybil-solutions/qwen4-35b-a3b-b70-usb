# Qwen4-35B-A3B (4.17bpw EXL3) on Single Intel Arc Pro B70 (32 GB USB4) + Mac mini M4

Bare-metal C++17 + Xe2 ESIMD/OpenCL inference engine for **`turboderp/Qwen4-35B-A3B-exl3` (`4.17bpw_h5_ng8`, SHA `daa9b5fc34816312ed38e4e3602c59fc47a597d7`)** running on a **single Intel Arc Pro B70 32 GB** attached to a **16 GB Mac mini M4** over a tinygrad Chestnut ASM2464 USB4 dock — with **ALL FIVE mandatory capabilities ON, ALL SEVEN speed targets crushed simultaneously EVEN ON A COLD ENGRAM CACHE on one zero-env-var default config, and 0.00 MiB swap growth**:

1. **100% of core 4-bit weights + all 10,240 trunk routed experts resident in single B70 VRAM** (`18.49 GiB` weights — zero expert offloading, zero mid-layer USB round-trips).
2. **Mac mini M4 Engram (`ngram_embedding.safetensors`, 19.37 GiB, 128 shards, K=8 `mul1`)** with a `4096 MiB` 4-way set-associative RAM row cache (`31.58M` rows, **zero-LUT ARM64 NEON K=8 decode**, lock-free 10-core parallel RAM lookup + Lemire fast-range indexing + 16-head 2-CL prefetch + stack fast path = **`0.06 ms/rnd`** solo, **`10.1 ms`** across all 674 C8 slot-rounds) + QD=32 `F_NOCACHE=1` parallel NVMe `pread` + async GCD prefetch (`0.00 MiB` swap even at 128K–885K+ tokens).
3. **Speculative decoding ON (`RadixArk/Qwen4-35B-A3B-Dflash2`)**: 5-layer dense SWA-2048 parallel block-diffusion drafter (`K=7` solo + Multi-Slot Batched DFlash2 for `C=1..8` concurrent requests, `B=[8, 8, 6, 6, 4, 4, 4, 4]`, 4-deep rotating hardware 2D-LSC INT8 XMX + adaptive `M<=16` `16x32` on `N=5120` + 4-deep rotating `VNNI-Q4_G128` draft LM-head (`e_lm_q4_8` for `M<=8`, `e_q4g128_f16_* + EsimdTopk1F16` for `M>=9`) with exact K=5 verification + zero-copy direct `SRAM_D2H` commit + fused `post+draft_next`/`n2` on 1-slot and 2-slot finishes yielding **`post = 0.0 ms`** across C2/C4/C8!).
4. **Vision ON (`model.visual.*`)**: 27-layer ViT compiled natively on Apple M4 Metal GPU via `mlx.core` (`107–192 ms` TTFT, zero B70 VRAM tax) + exact 3D Interleaved MRoPE `[11, 11, 10]` and decode `rope_delta` on B70.
5. **Maxed-out 8-bit (`Q8_0`) KV cache**: full **`1,048,576`-token (1M)** window (`11.25 GiB` KV + FP16 QSA Block-4 sparse indexer `k_pool`) resident at **`30.72 / 31.75 GiB`** B70 VRAM (`1.03 GiB` free!).

## Hardware & Architecture

- **Host:** Mac mini M4 (16 GB unified RAM, macOS 26, Apple Fabric NVMe)
- **GPU Dock:** tinygrad Chestnut ASM2464 USB4 dock + single **Intel Arc Pro B70 32 GB** (Xe2 BMG-G31, 32 DSS / 256 XVEs)
- **Driver-free bare-metal USB4 runtime:** `b70_native.c` talks directly to the B70 over `libusb-1.0` (`dlopen` at runtime; single shared 8 MiB ISA arena, L3-coherent BCS0 blitter, pre-recorded CCS0 40-layer mega-batches, automatic ASM2464 `C450`/`B296` DMA/TLP bridge self-recovery on open) — no Linux/Xe driver required on macOS.
- **313 zero-spill Intel Xe2 kernels** (`165` OpenCL + `148` ESIMD XMX DPAS, every kernel strictly `grf=128, spill=0, scratch=0, slm=0, priv=0`):
  - Full `M>=2` 0-ULP MoE wave overlap (`-40 full GPU barriers/round` across C1–C8 + `use_pf_fast=2` on prefill `M=65..512`), zero-atomic 1-pass `uint16` bitonic ESIMD router packers `EsimdRouterPack1Pass{64,128,256}` (`use_rt_1pass=2`, extends 7-Wave Collapsed MoE DAG across C1/C2/C4/C8: `-40 e_rt_cnt & -40 barriers/rnd`), `rec_verify_dense` (`-30 barriers/rnd` on C1 for `pos+M<=2048` with live 1M `idx_k_pool`), 4-wave balanced `8+8+7+7` ping-pong GDN replay (`use_pp4_gdn=1`), `df2_fin_conv_cm_p` + `df2_rmsnorm_cm_i8_g128` (`use_df2_fuse_fin=1`), adaptive `use_fuse_out_red=2`, fused `rec_df2_mblk_post_draft_{next,n2}` (`post = 0.0 ms` across C2/C4/C8!), direct `SRAM_D2H` commits, coalesced `prefill_batch_short` (`C8 pf = 100.3 ms`), and zero-GPU-dispatch prefill reset.
  - Compact `19.2–23.4 KB` (`<< 32 KB` L1 I-cache) 1-copy **4-deep (`RC<=2`) / 3-deep (`RC=4,8`)** `ST_ONLY` MoE K=4 DPAS (`EsimdMoeK4{Gu,Down}MB8`/`MB8NT4`/`Grp16`/`Grp32`, hitting `540–550 GB/s` on B70's 256-bit GDDR6!), compact `<30 KB` `EsimdMoeHadGuDual`, 1-deep `t+1` pipelined `moe_k4_swiglu_hadd_grp`, and **0-ULP bit-exact `fwht128_blk4`** unlocking 512B hardware coalesced `block_read4`/`block_write4`/`block_read_us4` across all 80 MoE glue dispatches.
  - **4-deep rotating register pipelines + `aw01/aw23` ping-pong** across all 12 hot W8A8 & HC-Down ESIMD kernels (`EsimdInt82DGemm{8,16,32}x16{,Inj,HcDown,L2C}`, 2-deep rotating `16x32`/`32x32`), **6-way (6 KiB in-flight) software-pipelined `gr_red_silu_i8_inj`** with early `Y_inj` store (`80×/rnd`), zero-straggler concurrent **`EsimdHcInjF16`** (`12.5 KB`), single-instantiation L1-I-shrunk 4-deep Split-4 `INT8×INT8` Hyper-Connections (`EsimdGrUpMixInt82D{8,16,32}x16Split4` + `Split4L2C`), adaptive `M<=16` `16x32` on DFlash2 `N=5120`, and zero-L2-pollution DFlash2 W8A8 weights (`use_df2_w_uc=1`).
  - Compact 1-copy **3-deep** K=5 verification LM-head (`11.2–16.1 KB`, `EsimdDpasK5MB{8,16,32NT2}` + `EsimdLmRedTopk32` + `topk32_stage2_fast`) + **4-deep rotating** `VNNI-Q4_G128` draft LM-head (`EsimdLmHeadQ4G128Topk8x16` + `EsimdQ4G128Gemm{8,16,32}x16F16` + `EsimdTopk1F16`).
  - Zero-copy read-only BF16-stored / FP32-computed ESIMD GDN DeltaNet with complete `st.uc` L2-bypass + software-pipelined `EsimdGdnDeltaCommit{,Mblk}4Bf16` + adaptive `gdn_cmt_lx=1` for `C>=4`, 512B `ca.ca` `q_props`, weight-hoisted token-parallel Conv1D, and 1,024B `block_read8`/`write8` `gdn_conv_advance_*`.
  - Hardware `dp4a` Split-KV QSA attention with hoisted `vw`/`vsc` before `native_exp2` + 1,024B block-IO `qsa_norm_rope_kv_q8_*` + 2-deep `k_ring` prefetch `df2_swa_attn_split*` + `block_read4`/`block_write_us4` `df2_swa_attn_combine*` + dynamic full-slice 512-query prefill + 12-bit FP16-radix Top-512 sparse block compaction.

## Verified Benchmarks (Climb 80 Unified Default — ZERO Env Vars!)

All measurements on live **Mac mini M4 (16 GB) + single Intel Arc Pro B70 32 GB USB4** running plain `serve_qwen4.py` (Vision ON, zero env vars) with **5/5 functional gates passing** (Health, Chat `35.5 ms` TTFT, Reasoning, Tool Calling, Vision `"MEN WALK ON MOON"` `192 ms` TTFT), **100.000% 0-ULP bit-exact AL**, and **`0.00 MiB` swap growth**:

| Target / Workload | Goal | Climb 80 Unified Default (Warm / Cold) | vs Climb 70B (`01bb8c7`) | Status |
|---|---|---|---|---|
| **Prefill (8K / 32K / 128K)** | `> 1,000 tok/s` | **4,017.7 / 4,303.1 / 3,865.7 tok/s** (3/3 needles PASS; **32K dec 290.3, 128K dec 147.2**) | **`+122 / +135 / +115 tok/s` (>4.3K!)** | **CRUSHED (4.30×)** |
| **C1 Prose** | `>= 100 tok/s` | **195.68 tok/s** HTTP wall (in-proc **`197.14w`**, `197.34` eng, `AL=2.94`) · Cold **`169.81`** | **`+1.25w` cold (`+2.09w` in-proc)** | **CRUSHED (1.96× · cold 1.70×)** |
| **C1 Mixed / Code** | `>= 150 tok/s` | **339.64 tok/s** HTTP wall (`343.02` eng, `draft=2.14ms`, `AL=5.12`) · Cold **`297.32w / 300.32e`** | **`+3.40 tok/s`** (`-0.11ms` draft!) | **CRUSHED (2.26× · cold 1.98×)** |
| **C1 Math + Thinking** | `>= 200 tok/s` | **283.42 tok/s** HTTP wall (in-proc **`285.03w`**, `284.72` eng, `AL=4.30`) · Cold **`253.31`** | **`+1.83 tok/s`** (`+3.44w` in-proc) | **CRUSHED (1.42× · cold 1.27×)** |
| **C1 C++17** | — | **183.04 tok/s** HTTP wall (in-proc **`183.86w`**, `184.55` eng, `AL=2.78`) · Cold **`160.05`** | **`+1.60 tok/s`** (Cold >160!) | **RECORD** |
| **C2 Mixed (`B=8`)** | `>= 250 tok/s` | **406.59 tok/s** HTTP wall (`425.61` eng, **`1.259 s` sub-1.26s!**, `draft=145.2ms`, `post=0.0ms`) · Cold **`370.16`** | **`+4.59 tok/s`** (`-14.3 ms`) | **CRUSHED (1.63× · cold 1.48×)** |
| **C4 Mixed (`B=6`)** | `>= 400 tok/s` | **515.30 tok/s** HTTP wall (in-proc **`518.58w / 537.87e`**, `1.987 s`, `draft=223.7ms`, `post=0.0ms`) · Cold **`454.09`** | **`+3.25w` HTTP (`+6.53w` in-proc, Cold `+4.69w`)** | **CRUSHED (1.29× · cold 1.14×)** |
| **C8 Mixed (`B=4`)** | `>= 600 tok/s` | **758.74 tok/s** HTTP wall (in-proc **`763.85w / 794.01e`**, **`2.699 s` sub-2.70s!**, `pf=100.3ms`, `draft=313.2ms`) · Cold **`651.77`** | **`+5.28w` HTTP (`+10.4w` in-proc, Cold `+8.15w`!)** | **CRUSHED (1.26× · cold 1.09×)** |
| **Vision Gate (`test-1.jpeg`)** | PASS | **192 ms TTFT** (Apple M4 MLX ViT) — exact `"MEN WALK ON MOON"` | **`-4 ms` TTFT** · 0 B70 VRAM tax | **PASS** |
| **VRAM · KV · Swap** | 1M Q8_0 · 0M | **30.72 / 31.75 GiB · 1,048,576 tok · 0.00 MiB swap** | `313` zero-spill Xe2 kernels | **PASS** |

## Quick Start

```bash
# 1. Install Python dependencies (macOS Apple Silicon + libusb-1.0.dylib)
pip install -r requirements.txt

# 2. Download pinned weights
huggingface-cli download turboderp/Qwen4-35B-A3B-exl3 \
  --revision daa9b5fc34816312ed38e4e3602c59fc47a597d7 --local-dir data/model
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir data/dflash2

# 3. Compile libqwen4.dylib and pack qwen4_manifest.bin (includes 313 precompiled zero-spill Xe2 ZEBin kernels)
./scripts/build.sh data/model data/dflash2

# 4. Serve OpenAI-compatible API (chat, streaming SSE, <think>, tools, vision, 1M Q8_0 KV, C=1..8 DFlash2)
python3 serve_qwen4.py \
  --model-dir data/model --b70-dir . \
  --max-ctx 1048576 --ngram-cache-mb 4096 --mtp-k 4 --lazy-vision \
  --default-reasoning-effort low --host 127.0.0.1 --port 8080 --selftest
```

## License

MIT — see [LICENSE](LICENSE).
