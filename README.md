# Qwen4-35B-A3B (4.17bpw EXL3) on Single Intel Arc Pro B70 (32 GB USB4) + Mac mini M4

Bare-metal C++17 + Xe2 ESIMD/OpenCL inference engine for **`turboderp/Qwen4-35B-A3B-exl3` (`4.17bpw_h5_ng8`, SHA `daa9b5fc34816312ed38e4e3602c59fc47a597d7`)** running on a **single Intel Arc Pro B70 32 GB** attached to a **16 GB Mac mini M4** over a tinygrad Chestnut ASM2464 USB4 dock — with **all five mandatory capabilities ON and 0.00 MiB swap growth**:

1. **100% of core 4-bit weights + all 10,240 trunk routed experts resident in single B70 VRAM** (`18.57 GiB` weights — zero expert offloading, zero mid-layer USB round-trips).
2. **Mac mini M4 Engram (`ngram_embedding.safetensors`, 19.37 GiB, 128 shards, K=8 `mul1`)** with a `4096 MiB` 4-way set-associative RAM row cache (`31.58M` rows, `0.11 ms/round` warm) + 8-thread `F_NOCACHE=1` parallel NVMe `pread` + double-buffered 4 MiB async GCD prefill (`0.00 MiB` swap even at 271K+ tokens).
3. **Speculative decoding ON (`RadixArk/Qwen4-35B-A3B-Dflash2`)**: 5-layer dense SWA-2048 parallel block-diffusion drafter (`K=7` solo + Climb 5 Multi-Slot Batched DFlash2 for `C=1..4` concurrent requests), with `QW4_SPEC_MODE=mtp` fallback to built-in 1-layer Hybrid MTP.
4. **Vision ON (`model.visual.*`)**: 27-layer ViT compiled natively on Apple M4 Metal GPU via `mlx.core` (`299 ms` TTFT, `1.17 s` total, zero B70 VRAM tax) + exact 3D Interleaved MRoPE `[11, 11, 10]` and decode `rope_delta` on B70.
5. **Maxed-out 8-bit (`Q8_0`) KV cache**: full **`1,048,576`-token (1M)** window (`11.25 GiB` KV + FP16 QSA Block-4 sparse indexer `k_pool`) resident at `31.07 / 31.75 GiB` B70 VRAM!

## Hardware & Architecture

- **Host:** Mac mini M4 (16 GB unified RAM, macOS 26, Apple Fabric NVMe)
- **GPU Dock:** tinygrad Chestnut ASM2464 USB4 dock + single **Intel Arc Pro B70 32 GB** (Xe2 BMG-G31, 32 DSS / 256 XVEs, 456 GB/s GDDR6)
- **Driver-free bare-metal USB4 runtime:** `b70_native.c` talks directly to the B70 over `libusb-1.0` (`dlopen` at runtime; L3-coherent BCS0 blitter + pre-recorded CCS0 command batches) — no Linux/Xe driver required on macOS.
- **122 zero-spill Intel Xe2 kernels** (`76` OpenCL + `46` ESIMD XMX DPAS, every kernel strictly `grf=128, spill=0, scratch=0, slm=0`):
  - Direct-folded EXL3 K=8 -> VNNI (`EsimdDequantK8Vnni`) + 32×32 XMX GEMM (`EsimdGemmVnniDirect32x32`) for `PF_CHUNK=512` prefill
  - `NT=2` dual-B-tile A-reuse `EsimdMoeK4GuGrp32`/`DownGrp32` + `cnt`-adaptive `MB4`/`MB8` MoE DPAS + `O(8)` direct-indexed MoE combine
  - Hardware `dp4a` Split-KV QSA attention (`P_kv=32/16/4`) + dynamic full-slice 512-query prefill + 12-bit FP16-radix Top-512 sparse block compaction
  - Pre-recorded 40-layer mega-batches + fused 2-USB-call/round speculative verify + parallel 2-barrier GDN/PLE rollback + Multi-Slot Batched DFlash2 (`C=1..4`).

## Verified Benchmarks (Climb 5B — Live Single B70 + Mac mini M4)

| Benchmark | Result | Notes |
|---|---|---|
| **C1 Python Code (DFlash2 K=7)** | **140.71 tok/s** (`141.76` eng) | `AL = 5.57` (210/322), trunk `32.25 ms`, draft `4.76 ms` |
| **C1 Math + Thinking (DFlash2 K=7)** | **117.80 tok/s** (`118.40` eng) | `AL = 4.63` (301/581), `reasoning_effort=low` |
| **C1 C++17 Lock-Free (DFlash2 K=7)** | **92.34 tok/s** (`92.96` eng) | `AL = 3.66` (186/490) |
| **C1 Prose 0-ctx (warm / cold)** | **73.23 / 68.59 tok/s** | 100% Engram RAM hit = `0.11 ms/rnd`, `163.5 GB/s` B70 |
| **C2 Aggregate (Multi-Slot DF2 `B=4`)** | **115.36 tok/s** (`124.22` eng) | 2 concurrent slots with 3 parallel drafts/slot |
| **C4 Aggregate (Multi-Slot DF2 `B=2`)** | **159.07 tok/s** (`176.72` eng) | 4 concurrent slots with parallel DFlash2 verification |
| **8K Context (`8,453` tok)** | **1,854.6 tok/s pf / 77.25 tok/s dec** | Exact needle `AMBER-FALCON-8192-7391` PASS |
| **32K Context (`33,918` tok)** | **1,909.3 tok/s pf / 102.92 tok/s dec** | Exact needle `AMBER-FALCON-32768-7391` PASS |
| **128K Context (`135,711` tok)** | **1,782.6 tok/s pf / 76.74 tok/s dec** | Exact needle `AMBER-FALCON-131072-7391` PASS |
| **256K Context (`271,489` tok)** | **1,622.5 tok/s pf / 65.39 tok/s dec** | Exact needle `AMBER-FALCON-262144-7391` PASS |
| **Vision Gate (`test-1.jpeg`)** | **299 ms TTFT / 1,168 ms total** | Exact `"MEN WALK ON MOON"`, compiled Apple M4 MLX ViT |
| **VRAM / Context / Swap** | **31.07 / 31.75 GiB · 1,048,576 tok** | **0.00 MiB swap growth** across full 271K needle sweep |

## Quick Start

```bash
# 1. Install Python dependencies (macOS Apple Silicon + libusb-1.0.dylib)
pip install -r requirements.txt

# 2. Download pinned weights
huggingface-cli download turboderp/Qwen4-35B-A3B-exl3 \
  --revision daa9b5fc34816312ed38e4e3602c59fc47a597d7 --local-dir data/model
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 --local-dir data/dflash2

# 3. Compile libqwen4.dylib and pack qwen4_manifest.bin (includes 122 precompiled Xe2 ZEBin kernels)
./scripts/build.sh data/model data/dflash2

# 4. Serve OpenAI-compatible API (chat, streaming SSE, <think>, tools, vision, 1M Q8_0 KV)
python3 serve_qwen4.py \
  --model-dir data/model --b70-dir . \
  --max-ctx 1048576 --ngram-cache-mb 4096 --mtp-k 4 \
  --default-reasoning-effort low --host 127.0.0.1 --port 8080 --selftest
```

## License

MIT — see [LICENSE](LICENSE).
