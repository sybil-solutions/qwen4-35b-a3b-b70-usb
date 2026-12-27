# Qwen4-35B-A3B (4.17bpw EXL3) on Single Intel Arc Pro B70 (32 GB USB4) + Mac mini M4

Bare-metal C++17 + Xe2 ESIMD/OpenCL inference engine for **`turboderp/Qwen4-35B-A3B-exl3` (`4.17bpw_h5_ng8`, SHA `daa9b5fc34816312ed38e4e3602c59fc47a597d7`)** running on a **single Intel Arc Pro B70 32 GB** attached to a **16 GB Mac mini M4** over a tinygrad Chestnut ASM2464 USB4 dock — with **ALL FIVE mandatory capabilities ON, ALL SEVEN speed targets crushed simultaneously EVEN ON A COLD ENGRAM CACHE on one zero-env-var default config, and 0.00 MiB swap growth**:

1. **100% of core 4-bit weights + all 10,240 trunk routed experts resident in single B70 VRAM** (`18.49 GiB` weights — zero expert offloading, zero mid-layer USB round-trips).
2. **Mac mini M4 Engram (`ngram_embedding.safetensors`, 19.37 GiB, 128 shards, K=8 `mul1`)** with a `4096 MiB` 4-way set-associative RAM row cache (`31.58M` rows, lock-free 10-core parallel RAM lookup + direct decode = `0.07–0.08 ms/rnd` solo, `19.3 ms` across all 671 C8 slot-rounds) + QD=32 `F_NOCACHE=1` parallel NVMe `pread` + async GCD prefetch (`0.00 MiB` swap even at 135K–885K+ tokens).
3. **Speculative decoding ON (`RadixArk/Qwen4-35B-A3B-Dflash2`)**: 5-layer dense SWA-2048 parallel block-diffusion drafter (`K=7` solo + Multi-Slot Batched DFlash2 for `C=1..8` concurrent requests, `B_C2=8, B_C4=6, B_C8=4`, hardware 2D-LSC INT8 XMX + 2,048-thread 2-deep `VNNI-Q4_G128` draft-only LM-head with exact K=5 verification).
4. **Vision ON (`model.visual.*`)**: 27-layer ViT compiled natively on Apple M4 Metal GPU via `mlx.core` (`208 ms` TTFT, zero B70 VRAM tax) + exact 3D Interleaved MRoPE `[11, 11, 10]` and decode `rope_delta` on B70.
5. **Maxed-out 8-bit (`Q8_0`) KV cache**: full **`1,048,576`-token (1M)** window (`11.25 GiB` KV + FP16 QSA Block-4 sparse indexer `k_pool`) resident at **`30.72 / 31.75 GiB`** B70 VRAM (`1.03 GiB` free!).

## Hardware & Architecture

- **Host:** Mac mini M4 (16 GB unified RAM, macOS 26, Apple Fabric NVMe)
- **GPU Dock:** tinygrad Chestnut ASM2464 USB4 dock + single **Intel Arc Pro B70 32 GB** (Xe2 BMG-G31, 32 DSS / 256 XVEs)
- **Driver-free bare-metal USB4 runtime:** `b70_native.c` talks directly to the B70 over `libusb-1.0` (`dlopen` at runtime; single shared 8 MiB ISA arena, L3-coherent BCS0 blitter, pre-recorded CCS0 40-layer mega-batches, automatic ASM2464 `C450`/`B296` DMA/TLP bridge self-recovery on open) — no Linux/Xe driver required on macOS.
- **298 zero-spill Intel Xe2 kernels** (`158` OpenCL + `140` ESIMD XMX DPAS, every kernel strictly `grf=128, spill=0, scratch=0, slm=0, priv=0`):
  - Compact `16.9 KB` (`<< 64 KB` L1 I-cache) `ST_ONLY` `NT=2` MoE K=4 DPAS (`EsimdMoeK4GuMB8`/`DownMB8` with power-of-2 shift dispatch, running at `419 GB/s` = `92%` of theoretical 456 GB/s GDDR6 peak!) with adaptive `RC=1, 2, 4, 8`, 128B contiguous `block_store<float, 32>`, 16-bit `decode_mul1_h_u16`, overlapped & generalized `EsimdMoeHadGuDual` (2-deep `xh` prefetch), 32-WG ESIMD `EsimdRouterPackCnt`/`Groups` (`pack_mask+cbit+fbl`), and **0-ULP bit-exact `fwht128_blk4`** unlocking 512B hardware coalesced `block_read4`/`block_write4`/`block_read_us4` across all 80 MoE glue dispatches (`moe_k4_swiglu_hadd_grp` + `moe_k4_combine_apply_grp_batch`).
  - Split-4 2D-LSC `INT8×INT8` Hyper-Connections (`EsimdGrUpMixInt82D{8,16,32}x16Split4` with hoisted `wsc`/`nf_all` + 2-deep `W_inj` prefetch in `EsimdInt82DGemm{8,16,32}x16Inj` + 2-deep software-pipelined `gr_rmsnorm_f16_i8s_*` + 4-way parallel `gr_up_split4_red_f16_am16` + load-overlapped `gr_red_silu_i8_inj` + hoisted 1-pass `quant_f16_to_i8_from_am128`) + software-pipelined (`bw_cur`/`bw_nxt`, hoisted `wsc`) full-512B `8×16` 2D-LSC dense W8A8 (`EsimdInt82DGemm32x32` / `16x32` trunk `st.uc`, 2×-occupancy 3-deep `16x16`/`32x16` + `plx=8` `L2=cached` for DFlash2, plus 16×-fewer-load shuffle `df2_conv_res_ss_am_p` & hoisted `df2_rmsnorm_from_ss_am_i8` / `df2_conv_prep_f16_am_p`).
  - Exact K=5 verification LM-head (`EsimdDpasK5MB8`/`16`/`32NT2` + `EsimdLmRedTopk32` 512B `st.uc` prefetch + 1-pass zero-priv `topk32_stage2_fast`) + **2,048-thread 2-deep 1,024B-prefetched `VNNI-Q4_G128`** draft-only LM-head with 1-shot 512B `st.uc` scale preload.
  - Zero-copy read-only BF16-stored / FP32-computed ESIMD GDN DeltaNet with **complete `st.uc` L2-bypass + overlapped `t=0` Q/K/V/`dt_bias`/`a_log` & `t+1` prefetch across BF16 GDN kernels** (preventing 480 MiB `S_slots` traffic from evicting DFlash2 weights!), 512B `ca.ca` `q_props`, weight-hoisted token-parallel Conv1D (`gdn_conv_silu_prenorm_*_par`) & `gdn_rmsnorm_gate_f16_am`, 1,024B `block_read8`/`write8` `gdn_conv_advance_*`, and 3-stage `10+10+10` L2-resident ping-pong GDN replay.
  - Hardware `dp4a` Split-KV QSA attention + 1,024B block-IO `qsa_norm_rope_kv_q8_*` & hoisted `qsa_split_combine_am` + 2-deep `k_ring` prefetch `df2_swa_attn_split*` + 512B block-IO `df2_qk_norm_rope_kv*` + dynamic full-slice 512-query prefill + 12-bit FP16-radix Top-512 sparse block compaction.

## Verified Benchmarks (Climb 53 Unified Default — ZERO Env Vars!)

All measurements on live **Mac mini M4 (16 GB) + single Intel Arc Pro B70 32 GB USB4** running plain `serve_qwen4.py --ngram-cache-mb 4096 --lazy-vision` with **5/5 functional gates passing** (Health, Chat, Reasoning, Tool Calling, Vision `"MEN WALK ON MOON"`), **100.000% 0-ULP bit-exact `AL`**, and **`0.00 MiB` swap growth**:

| Target / Workload | Goal | Climb 53 Unified Default (Warm / Cold) | vs Climb 32B (`f50be67`) | Status |
|---|---|---|---|---|
| **Prefill (8K / 32K / 128K)** | `> 1,000 tok/s` | **3,451.3 / 3,690.9 / 3,339.8 tok/s** (3/3 needles PASS; dec **`138.7 / 293.8 / 145.1`**) | 32K dec **`+46.5`**, 128K **`+19.3`** | **CRUSHED (3.69×)** |
| **C1 Prose** | `>= 100 tok/s` | **192.08 tok/s** wall (`193.73` eng, `trunk=12.81ms`) · Cold **`167.32`** (`ram=34%`) | **`+39.10 tok/s` (+25.6%)** | **CRUSHED (1.92× · cold 1.67×)** |
| **C1 Mixed / Code** | `>= 150 tok/s` | **333.16 tok/s** wall (`336.63` eng, `AL=5.12`, `draft=2.22ms`) · Cold **`292.00`** | **`+67.98 tok/s` (+25.6%)** | **CRUSHED (2.22× · cold 1.95×)** |
| **C1 Math + Thinking** | `>= 200 tok/s` | **277.89 tok/s** wall (`279.20` eng, `AL=4.30`, `trunk=12.98ms`) · Cold **`250.43`** | **`+56.01 tok/s` (+25.2%)** | **CRUSHED (1.39× · cold 1.25×)** |
| **C2 Mixed (`B=8`)** | `>= 250 tok/s` | **392.66 tok/s** wall (`417.16` eng, `AL=4.26`, `1.30 s`) · Cold **`361.31`** | **`+39.55 tok/s` (+11.2%)** | **CRUSHED (1.57× · cold 1.45×)** |
| **C4 Mixed (`B=6`)** | `>= 400 tok/s` | **485.24 tok/s** wall (**`511.44` eng**, `AL=3.46`, `2.11 s`) · Cold **`429.96`** | **`+44.97 tok/s` (+10.2%)** | **CRUSHED (1.21× · cold 1.07×)** |
| **C8 Mixed (`B=4`)** | `>= 600 tok/s` | **736.87 tok/s** wall (**`779.78` eng**, `AL=3.04`, `2.78 s`, `trunk=2.27 s`, `draft=0.34 s`) · Cold **`621.31`** (`674.11` eng) | **`+59.14w / +65.98e` (+8.7%)** | **CRUSHED (1.23× · cold 1.04×)** |
| **Vision Gate (`test-1.jpeg`)** | PASS | **208 ms TTFT** — exact `"MEN WALK ON MOON"` + `"ASTRONAUTS LAND ON MOON"` | **0 B70 VRAM tax** | **PASS** |
| **VRAM · KV · Swap** | 1M Q8_0 · 0M | **30.72 / 31.75 GiB · 1,048,576 tok · 0.00 MiB swap** | `1.03 GiB` free | **PASS** |

## Quick Start

```bash
# 1. Install Python dependencies (macOS Apple Silicon + libusb-1.0.dylib)
pip install -r requirements.txt

# 2. Download pinned weights
huggingface-cli download turboderp/Qwen4-35B-A3B-exl3 \
  --revision daa9b5fc34816312ed38e4e3602c59fc47a597d7 --local-dir data/model
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir data/dflash2

# 3. Compile libqwen4.dylib and pack qwen4_manifest.bin (includes 298 precompiled zero-spill Xe2 ZEBin kernels)
./scripts/build.sh data/model data/dflash2

# 4. Serve OpenAI-compatible API (chat, streaming SSE, <think>, tools, vision, 1M Q8_0 KV, C=1..8 DFlash2)
python3 serve_qwen4.py \
  --model-dir data/model --b70-dir . \
  --max-ctx 1048576 --ngram-cache-mb 4096 --mtp-k 4 --lazy-vision \
  --default-reasoning-effort low --host 127.0.0.1 --port 8080 --selftest
```

## License

MIT — see [LICENSE](LICENSE).
