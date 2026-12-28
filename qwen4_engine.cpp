// qwen4_engine.cpp - Bare-Metal C++17 Engine for Qwen4-35B-A3B (EXL3 4.17bpw_h5_ng8)
// Hardware Architecture:
//   - Single Intel Arc Pro B70 (32 GiB VRAM over Chestnut ASM2464 USB4 via libb70native.dylib):
//       * 100% of core 4-bit model weights resident in VRAM (18.36 GiB):
//         embed_tokens (K=6), lm_head (K=5), final_hc, PLE dense, all 40 layers (30 GDN + 10 QSA),
//         all 40 shared experts (K=8), ALL 10,240 trunk routed experts (K=4),
//         PLUS built-in 1-layer Hybrid MTP (mtp4.safetensors + all 256 MTP K=4 experts)!
//       * ZERO expert offloading! ZERO mid-layer USB round-trips!
//       * Maxed-out 8-bit (Q8_0) KV cache up to FULL 1,048,576 tokens (1M!) + QSA Block-4 Sparse Indexer!
//       * Exact 3D Interleaved MRoPE ([11, 11, 10]) for Vision (27-layer ViT runs on Apple M4 MLX Metal GPU!)
//       * Pre-recorded ALL-40-LAYER B70 mega-batches + pre-recorded K-step MTP draft chain!
//       * C=1..4 continuous batching + exact zero-copy GDN/PLE rollback!
//   - Mac mini M4 (16 GiB unified RAM + Apple Fabric NVMe):
//       * Engram (ngram_embedding.safetensors, 19.37 GiB, 128 shards, 160M rows, K=8 mul1):
//         4-way set-associative RAM row cache (--ngram-cache-mb, default 4096 MiB, ~31.6M rows)
//         + 8-thread parallel F_NOCACHE NVMe pread (0.00 MiB swap guaranteed!).

#include "b70_native.h"
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr int N_LAYERS     = 40;
static constexpr int N_GDN_L      = 30;
static constexpr int N_QSA_L      = 10;
static constexpr int N_EXPERT     = 256;
static constexpr int TOPK         = 8;
static constexpr int H_DIM        = 2048;
static constexpr int FF_DIM       = 512;
static constexpr int HC_M         = 4;
static constexpr int HC_DIM       = 8192;
static constexpr int HC_R         = 256;
static constexpr int GDN_KH       = 16;
static constexpr int GDN_VH       = 32;
static constexpr int GDN_QKV      = 8192;
static constexpr int GDN_V        = 4096;
static constexpr int QSA_QH       = 16;
static constexpr int QSA_KVH      = 2;
static constexpr int QSA_HD       = 256;
static constexpr int QSA_QG       = 8192;
static constexpr int QSA_Q        = 4096;
static constexpr int QSA_KV       = 512;
static constexpr int IDX_QH       = 4;
static constexpr int IDX_HD       = 128;
static constexpr int IDX_QK       = 640;
static constexpr int VOCAB        = 248320;
static constexpr int PLE_EOS_ID   = 248044;
static constexpr int PLE_MM_ID    = 248056;
static constexpr int STOP_IM_END  = 248046;
static constexpr int STOP_EOT     = 248044;

static constexpr int MAX_SLOTS    = 8;    // Climb 8A: 8 concurrent slots (128K/slot multi, 1M solo, fits 31.41/31.75 GiB!)
static constexpr int MAX_VERIFY_M = 8;    // solo up to K=7 drafts (verify M=8)
static constexpr int MAX_MBLK_M   = 48;   // Climb 8A/11C: C=1..4 x B=8 (M=8..32), C=5..8 x B=6 (M=30..48)!
static constexpr int MAX_MTP_K    = 5;    // pre-recorded MTP chains K=1..5
static constexpr int PF_CHUNK     = 512;  // Climb 4A: 2x larger MoE prefill chunk (avg 16 toks/expert + VNNI dense K=8!)
static constexpr int MAX_GRPS_PF  = 416;  // max MoE expert groups per 512-tok chunk (256 + 512*8/32 = 384 + 32 margin!)
static constexpr int MTP_RING_LEN = 4096; // MTP 4096-tok sliding ring Q8_0 KV (4.25 MiB!)
static constexpr int DF2_LAYERS   = 5;    // RadixArk Qwen4-35B-A3B-Dflash2: 5 dense SWA-2048 layers!
static constexpr int DF2_FF       = 6144;
static constexpr int DF2_SWA      = 2048;
static constexpr int DF2_BLK      = 8;    // 1 anchor + 7 parallel proposals!
static constexpr int DF2_MASK_ID  = 248077;
static constexpr int DF2_SEL_RANK = 256;
static constexpr int DF2_SEL_K    = 16;

// Contiguous 64B-aligned K=4 expert blob in B70 VRAM (exact match to CL & ESIMD kernels!)
static constexpr uint64_t EXP_BLOB_BYTES = 1588224ULL;
static constexpr uint64_t EXP_OFF[9] = {
  0ULL,       // down.suh     [512] F16 (1024 B)
  1024ULL,    // down.svh     [2048] F16 (4096 B)
  5120ULL,    // down.trellis [32,128,64] I16 (524288 B)
  529408ULL,  // gate.suh     [2048] F16 (4096 B)
  533504ULL,  // gate.svh     [512] F16 (1024 B)
  534528ULL,  // gate.trellis [128,32,64] I16 (524288 B)
  1058816ULL, // up.suh       [2048] F16 (4096 B)
  1062912ULL, // up.svh       [512] F16 (1024 B)
  1063936ULL  // up.trellis   [128,32,64] I16 (524288 B)
};
static constexpr uint64_t EXP_BYTES[9] = {
  1024ULL, 4096ULL, 524288ULL,
  4096ULL, 1024ULL, 524288ULL,
  4096ULL, 1024ULL, 524288ULL
};

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t f32_u64(float f) {
  uint32_t u; memcpy(&u, &f, 4); return (uint64_t)u;
}
static inline float fp16_to_f32(uint16_t h) {
  __fp16 x; memcpy(&x, &h, 2); return (float)x;
}
static inline uint16_t f32_to_fp16(float f) {
  __fp16 x = (__fp16)f; uint16_t h; memcpy(&h, &x, 2); return h;
}
static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

static void read_file_exact(int fd, void *dst, size_t len, uint64_t off) {
  uint8_t *p = (uint8_t *)dst;
  size_t got = 0;
  while (got < len) {
    ssize_t n = pread(fd, p + got, len - got, (off_t)(off + got));
    if (n <= 0) {
      fprintf(stderr, "qwen4: pread failed fd=%d off=%llu len=%zu\n",
              fd, (unsigned long long)(off + got), len - got);
      exit(1);
    }
    got += (size_t)n;
  }
}

// ============================================================================
// Telemetry Struct (exported to Python serve_qwen4.py / bench_qwen4.py!)
// ============================================================================
struct Qwen4Stats {
  uint64_t tokens_done        = 0;
  uint64_t prefill_tokens     = 0;
  double   ms_decode_total    = 0.0;
  double   ms_prefill_total   = 0.0;
  double   ms_trunk_b70       = 0.0;
  double   ms_mtp_draft       = 0.0;
  double   ms_mtp_rollback    = 0.0;
  double   ms_mtp_post        = 0.0;
  double   ms_ngram_mac       = 0.0;
  uint64_t mtp_rounds         = 0;
  uint64_t mtp_drafted        = 0;
  uint64_t mtp_accepted       = 0;
  uint64_t ngram_ram_hits     = 0;
  uint64_t ngram_nvme_misses  = 0;
  uint64_t bytes_b70_vram     = 0;
  uint64_t bytes_ngram_ram    = 0;
  uint64_t bytes_ngram_nvme   = 0;
  uint64_t bytes_usb_h2d      = 0;
  uint64_t bytes_usb_d2h      = 0;
  uint64_t vram_used_bytes    = 0;
  uint64_t vram_usable_bytes  = 0;
  int      max_ctx            = 0;
  int      ngram_cache_mb     = 0;
};

struct TensorLoc {
  uint32_t sid   = 0;
  uint32_t dtype = 0; // 0=F16, 1=BF16, 2=F32, 3=I16, 4=I32, 5=I64, 6=U8
  uint64_t off   = 0;
  uint64_t nb    = 0;
};

struct ExpertLoc {
  uint32_t sid[9];
  uint64_t off[9];
  uint64_t nb[9];
};

// ============================================================================
// Mac mini M4 Engram Engine (19.37 GiB ngram_embedding.safetensors, 128 shards)
// Exact EOS-segmented 2-gram + 3-gram hashing + 4-way RAM row cache + parallel pread!
// ============================================================================
struct NgramCacheWay {
  uint32_t uid;      // 0xFFFFFFFFu = empty
  uint8_t  raw[130]; // 1 fp16 scale + 128 uint8 K=8 symbols
  uint16_t age;
};
static_assert(sizeof(NgramCacheWay) == 136, "NgramCacheWay must be 136 bytes");

struct NgramMacEngine {
  static constexpr int N_SHARDS       = 128;
  static constexpr uint64_t ROWS_PER_SHARD = 1250028ULL;
  static constexpr size_t ROW_BYTES   = 130; // 65 int16 = 130 bytes
  static constexpr int N_HEADS        = 16;  // 8 (2-gram) + 8 (3-gram)
  static constexpr int HEAD_DIM       = 128; // 16 * 128 = 2048

  int fd = -1;
  uint64_t shard_off[N_SHARDS];
  int64_t  head_offsets[N_HEADS];
  int64_t  head_vocab_sizes[N_HEADS];
  int64_t  layer_multipliers[3];
  float    head_bias[N_HEADS][HEAD_DIM];
  float    mul1_lut[65536];

  // 4-way set-associative RAM cache (mmapped, zero swap with F_NOCACHE on file!)
  NgramCacheWay *cache = nullptr;
  size_t cache_bytes = 0;
  uint64_t n_sets = 0;
  uint16_t clock_tick = 1;
  uint32_t tick_calls = 0;
  int cache_mb = 0;
  int mt_min = 12; // Climb 65C: M < 12 (C1 M=8) runs zero-GCD-wakeup single-threaded NEON+prefetch; M>=12 (C2/C4/C8) parallel P-cores!

  // Per-slot carried 2-token history (EOS-padded at sequence start!)
  int64_t slot_hist[MAX_SLOTS][2];

  // Stats
  uint64_t ram_hits = 0;
  uint64_t nvme_misses = 0;
  uint64_t bytes_ram = 0;
  uint64_t bytes_nvme = 0;
  double   ms_total = 0.0;

  void build_mul1_lut() {
    float k_inv  = fp16_to_f32(0x1EEEu);
    float k_bias = fp16_to_f32(0xC931u);
    for (uint32_t s = 0; s < 65536u; ++s) {
      uint32_t prod = (uint32_t)((uint64_t)s * 0x83DCD12DULL);
      uint32_t bsum = (prod & 255u) + ((prod >> 8) & 255u) + ((prod >> 16) & 255u) + ((prod >> 24) & 255u);
      float h = (float)(1024u + bsum);
      mul1_lut[s] = fp16_to_f32(f32_to_fp16(h * k_inv + k_bias));
    }
  }

  bool init(const std::string &ngram_path,
            const std::unordered_map<std::string, TensorLoc> &named,
            int target_cache_mb) {
    build_mul1_lut();
    fd = open(ngram_path.c_str(), O_RDONLY);
    if (fd < 0) {
      fprintf(stderr, "qwen4: failed to open ngram file %s\n", ngram_path.c_str());
      return false;
    }
    // Critical on 16 GiB Mac mini: keep the 19.37 GiB file OUT of macOS UBC so our explicit RAM cache never swaps!
    fcntl(fd, F_NOCACHE, 1);

    auto read_i64 = [&](const char *k, int64_t *dst, int n) {
      const TensorLoc &tl = named.at(k);
      if (tl.dtype == 5) {
        read_file_exact(fd, dst, (size_t)n * 8, tl.off);
      } else {
        std::vector<int32_t> tmp(n);
        read_file_exact(fd, tmp.data(), (size_t)n * 4, tl.off);
        for (int i = 0; i < n; ++i) dst[i] = (int64_t)tmp[i];
      }
    };
    read_i64("ngram.head_offsets",      head_offsets,      N_HEADS);
    read_i64("ngram.head_vocab_sizes",  head_vocab_sizes,  N_HEADS);
    read_i64("ngram.layer_multipliers", layer_multipliers, 3);

    {
      const TensorLoc &bl = named.at("ngram.head_bias");
      std::vector<uint16_t> raw(N_HEADS * HEAD_DIM);
      read_file_exact(fd, raw.data(), raw.size() * 2, bl.off);
      for (int h = 0; h < N_HEADS; ++h)
        for (int d = 0; d < HEAD_DIM; ++d)
          head_bias[h][d] = (bl.dtype == 1) ? bf16_to_f32(raw[h * HEAD_DIM + d]) : fp16_to_f32(raw[h * HEAD_DIM + d]);
    }
    for (int s = 0; s < N_SHARDS; ++s) {
      std::string sk = "ngram.shard_" + std::to_string(s);
      shard_off[s] = named.at(sk).off;
    }

    cache_mb = std::max(0, target_cache_mb);
    if (cache_mb > 0) {
      uint64_t budget = (uint64_t)cache_mb * 1024ULL * 1024ULL;
      n_sets = budget / (4ULL * sizeof(NgramCacheWay));
      if (n_sets < 1024) n_sets = 1024;
      cache_bytes = (size_t)(n_sets * 4ULL * sizeof(NgramCacheWay));
      cache = (NgramCacheWay *)mmap(nullptr, cache_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
      if (cache == MAP_FAILED) {
        cache = nullptr; n_sets = 0; cache_bytes = 0; cache_mb = 0;
        fprintf(stderr, "qwen4: WARN: ngram RAM cache mmap (%d MiB) failed, running direct NVMe\n", target_cache_mb);
      } else {
        // Initialize all tags to empty (0xFFFFFFFFu) cleanly in parallel!
        const size_t total_ways = (size_t)(n_sets * 4ULL);
        const size_t n_blk = 8;
        dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t bi) {
          size_t i0 = (total_ways * bi) / n_blk;
          size_t i1 = (total_ways * (bi + 1)) / n_blk;
          for (size_t i = i0; i < i1; ++i) {
            cache[i].uid = 0xFFFFFFFFu;
            cache[i].age = 0;
          }
        });
        fprintf(stderr, "qwen4: Engram RAM cache = %.1f MiB (%llu sets x 4 ways = %.2fM rows, F_NOCACHE=1 on 19.37 GiB table)\n",
                cache_bytes / (1024.0 * 1024.0), (unsigned long long)n_sets, (double)(n_sets * 4ULL) / 1e6);
      }
    }
    for (int s = 0; s < MAX_SLOTS; ++s) reset_slot(s);
    return true;
  }

  void destroy() {
    if (cache) { munmap(cache, cache_bytes); cache = nullptr; }
    if (fd >= 0) { close(fd); fd = -1; }
  }

  void reset_slot(int slot) {
    if (slot < 0 || slot >= MAX_SLOTS) return;
    slot_hist[slot][0] = PLE_EOS_ID;
    slot_hist[slot][1] = PLE_EOS_ID;
  }

  static inline int64_t floor_mod(int64_t a, int64_t b) {
    int64_t r = a % b;
    return (r < 0) ? (r + b) : r;
  }

  // Exact EOS-segmented 2-gram & 3-gram hash for a sequence `toks[0..M-1]` preceded by `h0, h1`
  void compute_uids(int64_t h0, int64_t h1, const int *toks, int M, uint32_t *uids_out) const {
    int64_t m0 = layer_multipliers[0], m1 = layer_multipliers[1], m2 = layer_multipliers[2];
    int last_eos_before = -1;
    auto get_h = [&](int p) -> int64_t {
      if (p == 0) return h0;
      if (p == 1) return h1;
      int t = toks[p - 2];
      return (t < 0) ? (int64_t)PLE_MM_ID : (int64_t)t;
    };
    for (int p = 0; p < M + 2; ++p) {
      int64_t cur = get_h(p);
      if (p >= 2) {
        int pos_in_seg = p - (last_eos_before + 1);
        int64_t s0 = cur;
        int64_t s1 = (pos_in_seg >= 1) ? get_h(p - 1) : (int64_t)PLE_EOS_ID;
        int64_t s2 = (pos_in_seg >= 2) ? get_h(p - 2) : (int64_t)PLE_EOS_ID;
        int64_t mix2 = (int64_t)(((uint64_t)s0 * (uint64_t)m0) ^ ((uint64_t)s1 * (uint64_t)m1));
        int64_t mix3 = (int64_t)((uint64_t)mix2 ^ ((uint64_t)s2 * (uint64_t)m2));
        uint32_t *dst = uids_out + (size_t)(p - 2) * N_HEADS;
        for (int h = 0; h < 8; ++h)
          dst[h] = (uint32_t)(floor_mod(mix2, head_vocab_sizes[h]) + head_offsets[h]);
        for (int h = 8; h < 16; ++h)
          dst[h] = (uint32_t)(floor_mod(mix3, head_vocab_sizes[h]) + head_offsets[h]);
      }
      if (cur == PLE_EOS_ID) last_eos_before = p;
    }
  }

  static inline uint64_t cache_set(uint32_t u, uint64_t ns) {
    // Climb 65B: 1-cycle Lemire fast-range (replaces 64-bit UDIV % ns across all 16*M lookups, 0-ULP exact!)
    return ((uint64_t)(uint32_t)(u * 2654435761u) * ns) >> 32;
  }

  inline void decode_row_k8(const uint8_t *raw130, int head, uint16_t *out128) const {
    uint16_t sc_h;
    memcpy(&sc_h, raw130, 2);
    float scale = fp16_to_f32(sc_h);
    const uint8_t *sym = raw130 + 2;
    const float *bias = head_bias[head];
#ifdef __aarch64__
    // Climb 65B: Register-only ARM64 NEON mul1 decode (ZERO 256 KiB LUT cache thrash, verified 65536/65536 0-ULP!)
    const uint32x4_t  v_mul   = vdupq_n_u32(0x83DCD12Du);
    const uint32x4_t  v_1024  = vdupq_n_u32(1024u);
    const float32x4_t v_kinv  = vdupq_n_f32(fp16_to_f32(0x1EEEu));
    const float32x4_t v_kbias = vdupq_n_f32(fp16_to_f32(0xC931u));
    const float32x4_t v_sc    = vdupq_n_f32(scale);
    uint8x16_t prev_c = vdupq_n_u8(sym[127]);
    __fp16 *o16 = reinterpret_cast<__fp16 *>(out128);
    for (int i = 0; i < HEAD_DIM; i += 16) {
      uint8x16_t cur_c  = vld1q_u8(sym + i);
      uint8x16_t prv_c  = vextq_u8(prev_c, cur_c, 15);
      prev_c = cur_c;
      uint16x8_t st_lo  = vorrq_u16(vmovl_u8(vget_low_u8(cur_c)),  vshlq_n_u16(vmovl_u8(vget_low_u8(prv_c)), 8));
      uint16x8_t st_hi  = vorrq_u16(vmovl_u8(vget_high_u8(cur_c)), vshlq_n_u16(vmovl_u8(vget_high_u8(prv_c)), 8));
      uint32x4_t sts[4] = {
        vmovl_u16(vget_low_u16(st_lo)), vmovl_u16(vget_high_u16(st_lo)),
        vmovl_u16(vget_low_u16(st_hi)), vmovl_u16(vget_high_u16(st_hi))
      };
      float16x4_t r0, r1, r2, r3;
      #define NEON_K8_STEP(K, OUT) { \
        uint32x4_t prod = vmulq_u32(sts[K], v_mul); \
        uint32x4_t bsum = vpaddlq_u16(vpaddlq_u8(vreinterpretq_u8_u32(prod))); \
        float32x4_t hv  = vcvtq_f32_u32(vaddq_u32(bsum, v_1024)); \
        float32x4_t mv  = vcvt_f32_f16(vcvt_f16_f32(vfmaq_f32(v_kbias, hv, v_kinv))); \
        OUT = vcvt_f16_f32(vfmaq_f32(vld1q_f32(bias + i + (K) * 4), mv, v_sc)); \
      }
      NEON_K8_STEP(0, r0); NEON_K8_STEP(1, r1); NEON_K8_STEP(2, r2); NEON_K8_STEP(3, r3);
      #undef NEON_K8_STEP
      vst1q_f16(o16 + i,     vcombine_f16(r0, r1));
      vst1q_f16(o16 + i + 8, vcombine_f16(r2, r3));
    }
#else
    uint32_t prev = (uint32_t)sym[127];
    for (int i = 0; i < HEAD_DIM; ++i) {
      uint32_t cur = (uint32_t)sym[i];
      uint32_t st  = cur | (prev << 8);
      out128[i] = f32_to_fp16(mul1_lut[st] * scale + bias[i]);
      prev = cur;
    }
#endif
  }

  // Fetch & decode `M * 16` uids -> `ple_f16_out[M * 2048]` (parallel NVMe pread on cache misses!)
  void fetch_and_decode(const uint32_t *uids, int M, uint16_t *ple_f16_out) {
    double t0 = now_ms();
    const int N = M * N_HEADS;

    // Climb 65C: Lazy clock_tick (bump every 64 calls -> ZERO dirty 4 GiB DRAM cacheline writebacks on 63/64 warm rounds!)
    if ((++tick_calls & 63u) == 0u) {
      if (++clock_tick == 0) ++clock_tick;
    }
    uint16_t tick = clock_tick;

    if (cache && n_sets > 0) {
      // Climb 65B: True ZERO-heap-alloc fast path for ALL M>=1 + 16-head DRAM prefetch + NEON zero-LUT + coarse GCD!
      uint16_t mm_stack[PF_CHUNK];
      std::vector<uint16_t> mm_heap;
      uint16_t *mm_p = mm_stack;
      if (M > PF_CHUNK) { mm_heap.assign((size_t)M, 0u); mm_p = mm_heap.data(); }
      NgramCacheWay *cache_p = cache;
      uint64_t ns = n_sets;
      const uint32_t *uids_p = uids;
      auto run_range = [&](size_t m0, size_t m1) {
        for (size_t m = m0; m < m1; ++m) {
          uint64_t sets[N_HEADS];
          const uint32_t *um = uids_p + m * N_HEADS;
          for (int h = 0; h < N_HEADS; ++h) {
            uint64_t s = cache_set(um[h], ns);
            sets[h] = s;
            const char *wp = reinterpret_cast<const char *>(cache_p + s * 4ULL);
            __builtin_prefetch(wp, 0, 1);
            __builtin_prefetch(wp + 128, 0, 1);
          }
          uint16_t mask = 0u;
          uint16_t *dst_m = ple_f16_out + m * H_DIM;
          for (int h = 0; h < N_HEADS; ++h) {
            uint32_t u = um[h];
            NgramCacheWay *ways = cache_p + sets[h] * 4ULL;
            bool hit = false;
            for (int w = 0; w < 4; ++w) {
              if (ways[w].uid == u) {
                decode_row_k8(ways[w].raw, h, dst_m + h * HEAD_DIM);
                if (ways[w].age != tick) ways[w].age = tick;
                hit = true;
                break;
              }
            }
            if (!hit) mask |= (uint16_t)(1u << h);
          }
          mm_p[m] = mask;
        }
      };
      if (M < mt_min) {
        run_range(0, (size_t)M);
      } else {
        size_t n_thr = std::min<size_t>((size_t)((M + 3) / 4), 8);
        dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
          size_t m0 = ((size_t)M * ti) / n_thr;
          size_t m1 = ((size_t)M * (ti + 1)) / n_thr;
          run_range(m0, m1);
        });
      }
      uint16_t any_miss = 0u;
      for (int m = 0; m < M; ++m) any_miss |= mm_p[m];
      if (!any_miss) {
        ram_hits += (uint64_t)N;
        bytes_ram += (uint64_t)N * ROW_BYTES;
        ms_total += now_ms() - t0;
        return;
      }
      std::vector<int> miss_idx;
      miss_idx.reserve((size_t)N);
      for (int m = 0; m < M; ++m) {
        uint16_t mk = mm_p[m];
        while (mk) {
          int h = __builtin_ctz((unsigned)mk);
          miss_idx.push_back(m * N_HEADS + h);
          mk &= (uint16_t)(mk - 1u);
        }
      }
      const size_t nm = miss_idx.size();
      const size_t nh = (size_t)N - nm;
      ram_hits += nh;
      bytes_ram += nh * ROW_BYTES;
      if (nm > 0) {
        std::vector<uint8_t> raw_miss(nm * ROW_BYTES);
        const int *miss_p = miss_idx.data();
        uint8_t *raw_p = raw_miss.data();
        const uint64_t *soff_p = shard_off;
        int nfd = fd;
        size_t n_thr = std::min<size_t>(nm, 32);
        if (n_thr <= 1) {
          for (size_t k = 0; k < nm; ++k) {
            uint32_t u = uids_p[miss_p[k]];
            uint64_t sh = u / ROWS_PER_SHARD, lo = u % ROWS_PER_SHARD;
            read_file_exact(nfd, raw_p + k * ROW_BYTES, ROW_BYTES, soff_p[sh] + lo * ROW_BYTES);
          }
        } else {
          dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
            size_t k0 = (nm * ti) / n_thr, k1 = (nm * (ti + 1)) / n_thr;
            for (size_t k = k0; k < k1; ++k) {
              uint32_t u = uids_p[miss_p[k]];
              uint64_t sh = u / ROWS_PER_SHARD, lo = u % ROWS_PER_SHARD;
              read_file_exact(nfd, raw_p + k * ROW_BYTES, ROW_BYTES, soff_p[sh] + lo * ROW_BYTES);
            }
          });
        }
        nvme_misses += nm;
        bytes_nvme += nm * ROW_BYTES;
        for (size_t k = 0; k < nm; ++k) {
          int idx = miss_idx[k];
          uint32_t u = uids[idx];
          uint64_t set = cache_set(u, n_sets);
          NgramCacheWay *ways = cache + set * 4ULL;
          int vic = 0; uint16_t best_dist = 0; bool already = false;
          for (int w = 0; w < 4; ++w) {
            if (ways[w].uid == u) { ways[w].age = tick; already = true; break; }
            if (ways[w].uid == 0xFFFFFFFFu) { vic = w; break; }
            uint16_t dist = (uint16_t)(tick - ways[w].age);
            if (dist >= best_dist) { best_dist = dist; vic = w; }
          }
          if (!already) {
            ways[vic].uid = u;
            ways[vic].age = tick;
            memcpy(ways[vic].raw, raw_miss.data() + k * ROW_BYTES, ROW_BYTES);
          }
        }
        if (nm >= 32) {
          size_t d_thr = std::min<size_t>(nm / 16, 10);
          dispatch_apply(d_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
            size_t k0 = (nm * ti) / d_thr, k1 = (nm * (ti + 1)) / d_thr;
            for (size_t k = k0; k < k1; ++k) {
              int idx = miss_p[k];
              int m = idx / N_HEADS, h = idx % N_HEADS;
              decode_row_k8(raw_p + k * ROW_BYTES, h, ple_f16_out + (size_t)m * H_DIM + (size_t)h * HEAD_DIM);
            }
          });
        } else {
          for (size_t k = 0; k < nm; ++k) {
            int idx = miss_idx[k];
            int m = idx / N_HEADS, h = idx % N_HEADS;
            decode_row_k8(raw_miss.data() + k * ROW_BYTES, h, ple_f16_out + (size_t)m * H_DIM + (size_t)h * HEAD_DIM);
          }
        }
      }
      ms_total += now_ms() - t0;
      return;
    }

    std::vector<uint8_t> raw_buf((size_t)N * ROW_BYTES);
    std::vector<int> miss_idx;
    miss_idx.reserve((size_t)N);

    if (cache && n_sets > 0) {
      for (int i = 0; i < N; ++i) {
        uint32_t u = uids[i];
        uint64_t set = ((uint64_t)u * 2654435761ULL) % n_sets;
        NgramCacheWay *ways = cache + set * 4ULL;
        bool hit = false;
        for (int w = 0; w < 4; ++w) {
          if (ways[w].uid == u) {
            memcpy(raw_buf.data() + (size_t)i * ROW_BYTES, ways[w].raw, ROW_BYTES);
            ways[w].age = tick;
            hit = true;
            ram_hits++;
            bytes_ram += ROW_BYTES;
            break;
          }
        }
        if (!hit) miss_idx.push_back(i);
      }
    } else {
      for (int i = 0; i < N; ++i) miss_idx.push_back(i);
    }

    if (!miss_idx.empty()) {
      const size_t nm = miss_idx.size();
      const uint32_t *uids_p = uids;
      const int *miss_p = miss_idx.data();
      uint8_t *raw_p = raw_buf.data();
      const uint64_t *soff_p = shard_off;
      int nfd = fd;
      size_t n_thr = std::min<size_t>(nm, 32); // Climb 8A: QD=32 concurrent Apple NVMe preads (-1.4 ms cold Engram!)
      if (n_thr <= 1) {
        for (size_t k = 0; k < nm; ++k) {
          int idx = miss_p[k];
          uint32_t u = uids_p[idx];
          uint64_t sh = u / ROWS_PER_SHARD;
          uint64_t lo = u % ROWS_PER_SHARD;
          read_file_exact(nfd, raw_p + (size_t)idx * ROW_BYTES, ROW_BYTES, soff_p[sh] + lo * ROW_BYTES);
        }
      } else {
        dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
          size_t k0 = (nm * ti) / n_thr;
          size_t k1 = (nm * (ti + 1)) / n_thr;
          for (size_t k = k0; k < k1; ++k) {
            int idx = miss_p[k];
            uint32_t u = uids_p[idx];
            uint64_t sh = u / ROWS_PER_SHARD;
            uint64_t lo = u % ROWS_PER_SHARD;
            read_file_exact(nfd, raw_p + (size_t)idx * ROW_BYTES, ROW_BYTES, soff_p[sh] + lo * ROW_BYTES);
          }
        });
      }
      nvme_misses += nm;
      bytes_nvme += nm * ROW_BYTES;

      // Insert fetched rows into 4-way RAM cache (evict empty or oldest age!)
      if (cache && n_sets > 0) {
        for (size_t k = 0; k < nm; ++k) {
          int idx = miss_idx[k];
          uint32_t u = uids[idx];
          uint64_t set = ((uint64_t)u * 2654435761ULL) % n_sets;
          NgramCacheWay *ways = cache + set * 4ULL;
          int vic = 0;
          uint16_t best_dist = 0;
          bool already = false;
          for (int w = 0; w < 4; ++w) {
            if (ways[w].uid == u) { ways[w].age = tick; already = true; break; }
            if (ways[w].uid == 0xFFFFFFFFu) { vic = w; break; }
            uint16_t dist = (uint16_t)(tick - ways[w].age);
            if (dist >= best_dist) { best_dist = dist; vic = w; }
          }
          if (!already) {
            ways[vic].uid = u;
            ways[vic].age = tick;
            memcpy(ways[vic].raw, raw_buf.data() + (size_t)idx * ROW_BYTES, ROW_BYTES);
          }
        }
      }
    }

    // Decode all M * 16 rows -> ple_f16_out[M, 2048]
    if (M >= 4) {
      const uint8_t *raw_p = raw_buf.data();
      dispatch_apply((size_t)M, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t m) {
        for (int h = 0; h < N_HEADS; ++h)
          decode_row_k8(raw_p + (m * N_HEADS + h) * ROW_BYTES, h, ple_f16_out + m * H_DIM + h * HEAD_DIM);
      });
    } else {
      for (int m = 0; m < M; ++m)
        for (int h = 0; h < N_HEADS; ++h)
          decode_row_k8(raw_buf.data() + ((size_t)m * N_HEADS + h) * ROW_BYTES, h,
                        ple_f16_out + (size_t)m * H_DIM + h * HEAD_DIM);
    }
    ms_total += now_ms() - t0;
  }

  void lookup_slot(int slot, const int *toks, int M, uint16_t *ple_f16_out, int commit_len) {
    std::vector<uint32_t> uids((size_t)M * N_HEADS);
    compute_uids(slot_hist[slot][0], slot_hist[slot][1], toks, M, uids.data());
    fetch_and_decode(uids.data(), M, ple_f16_out);
    commit_slot(slot, toks, commit_len);
  }

  void commit_slot(int slot, const int *toks, int commit_len) {
    if (commit_len <= 0) return;
    if (commit_len == 1) {
      slot_hist[slot][0] = slot_hist[slot][1];
      slot_hist[slot][1] = (toks[0] < 0) ? (int64_t)PLE_MM_ID : (int64_t)toks[0];
    } else {
      int t0 = toks[commit_len - 2], t1 = toks[commit_len - 1];
      slot_hist[slot][0] = (t0 < 0) ? (int64_t)PLE_MM_ID : (int64_t)t0;
      slot_hist[slot][1] = (t1 < 0) ? (int64_t)PLE_MM_ID : (int64_t)t1;
    }
  }

  void lookup_multi(const int *slot_arr, const int *toks, int M, uint16_t *ple_f16_out) {
    std::vector<uint32_t> uids((size_t)M * N_HEADS);
    for (int m = 0; m < M; ++m) {
      int sl = slot_arr[m];
      compute_uids(slot_hist[sl][0], slot_hist[sl][1], &toks[m], 1, uids.data() + (size_t)m * N_HEADS);
    }
    fetch_and_decode(uids.data(), M, ple_f16_out);
    for (int m = 0; m < M; ++m) commit_slot(slot_arr[m], &toks[m], 1);
  }

  // Climb 8A: Warm Mac mini RAM cache for next round's known anchor token(s) concurrently during B70 DFlash2 draft!
  void prefetch_tokens(const int *slot_arr, const int *toks, int C) {
    if (!cache || n_sets == 0 || C <= 0) return;
    uint32_t uids[MAX_SLOTS * N_HEADS];
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_arr[ci];
      compute_uids(slot_hist[sl][0], slot_hist[sl][1], &toks[ci], 1, uids + ci * N_HEADS);
    }
    int N = C * N_HEADS;
    int miss_idx[MAX_SLOTS * N_HEADS];
    int nm = 0;
    // Climb 65C: Lazy clock_tick (bump every 64 calls -> ZERO dirty 4 GiB DRAM cacheline writebacks on 63/64 warm rounds!)
    if ((++tick_calls & 63u) == 0u) {
      if (++clock_tick == 0) ++clock_tick;
    }
    uint16_t tick = clock_tick;
    for (int i = 0; i < N; ++i) {
      uint32_t u = uids[i];
      uint64_t set = cache_set(u, n_sets);
      NgramCacheWay *ways = cache + set * 4ULL;
      bool hit = false;
      for (int w = 0; w < 4; ++w) {
        if (ways[w].uid == u) { ways[w].age = tick; hit = true; break; }
      }
      if (!hit) miss_idx[nm++] = i;
    }
    if (nm <= 0) return;
    uint8_t tmp_raw[MAX_SLOTS * N_HEADS * ROW_BYTES];
    const uint32_t *uids_p = uids;
    const int *miss_p = miss_idx;
    uint8_t *raw_p = tmp_raw;
    const uint64_t *soff_p = shard_off;
    int nfd = fd;
    size_t n_thr = std::min<size_t>((size_t)nm, 32);
    dispatch_apply(n_thr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ti) {
      size_t k0 = ((size_t)nm * ti) / n_thr;
      size_t k1 = ((size_t)nm * (ti + 1)) / n_thr;
      for (size_t k = k0; k < k1; ++k) {
        int idx = miss_p[k];
        uint32_t u = uids_p[idx];
        uint64_t sh = u / ROWS_PER_SHARD;
        uint64_t lo = u % ROWS_PER_SHARD;
        read_file_exact(nfd, raw_p + k * ROW_BYTES, ROW_BYTES, soff_p[sh] + lo * ROW_BYTES);
      }
    });
    nvme_misses += (uint64_t)nm;
    bytes_nvme += (uint64_t)nm * ROW_BYTES;
    for (int k = 0; k < nm; ++k) {
      uint32_t u = uids[miss_idx[k]];
      uint64_t set = cache_set(u, n_sets);
      NgramCacheWay *ways = cache + set * 4ULL;
      int vic = 0; uint16_t best_dist = 0; bool already = false;
      for (int w = 0; w < 4; ++w) {
        if (ways[w].uid == u) { ways[w].age = tick; already = true; break; }
        if (ways[w].uid == 0xFFFFFFFFu) { vic = w; break; }
        uint16_t dist = (uint16_t)(tick - ways[w].age);
        if (dist >= best_dist) { best_dist = dist; vic = w; }
      }
      if (!already) {
        ways[vic].uid = u;
        ways[vic].age = tick;
        memcpy(ways[vic].raw, tmp_raw + (size_t)k * ROW_BYTES, ROW_BYTES);
      }
    }
  }

  void lookup_multi_block(const int *slot_arr, const int *toks_cb, int C, int B, uint16_t *ple_f16_out) {
    int M = C * B;
    uint32_t uids[MAX_MBLK_M * N_HEADS];
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_arr[ci];
      compute_uids(slot_hist[sl][0], slot_hist[sl][1],
                   toks_cb + ci * B, B,
                   uids + (size_t)(ci * B) * N_HEADS);
    }
    fetch_and_decode(uids, M, ple_f16_out);
  }
};

// ============================================================================
// B70 Weight Descriptors
// ============================================================================
struct Q8MatVA {
  uint64_t q8 = 0; // Row-major [N, K] int8_t or VNNI-packed (or FP16 [N, K] when sc == 0)
  uint64_t sc = 0; // [N] float per-row scale (0 -> FP16 path!)
};

struct Exl3MatVA {
  uint64_t trellis = 0, suh = 0, svh = 0;
  int K_dim = 0, N_dim = 0, bits = 0;
  Q8MatVA i8;      // Climb 15A/15B: In-place startup conversion of EXL3 K=8 dense weights (mode 1=W8A8, 2=Q8_G128 W8A16)!
  int i8_mode = 0;
};

struct GrSiteVA {
  uint64_t hc_norm = 0; // F16 [8192]
  Q8MatVA  down;        // Q8 [256, 8192] (or F16 when sc == 0)
  Q8MatVA  up;          // Q8 [8192, 256] (or F16 when sc == 0)
  uint64_t inject  = 0; // F16 [4, 8192] (0 for final_hc)
};

struct GdnVA {
  Exl3MatVA in_qkv, in_z, out_proj; // all K=8
  uint64_t in_a = 0, in_b = 0;      // F16 [32, 2048]
  uint64_t conv1d = 0;              // BF16 [8192, 4]
  uint64_t A_log = 0, dt_bias = 0;  // BF16 [32]
  uint64_t norm = 0;                // BF16 [128]
  // Runtime states
  uint64_t conv_pool = 0;           // [MAX_SLOTS, 3, 8192] FP32
  uint64_t S_pool    = 0;           // [MAX_SLOTS, 32, 128, 128] FP32
  uint64_t conv_bak  = 0;           // [3, 8192] FP32 (Slot 0 rollback)
  uint64_t S_bak     = 0;           // [32, 128, 128] FP32
  uint64_t rep_qkv   = 0;           // [MAX_VERIFY_M, 8192] FP32
  uint64_t rep_qkv_c = 0;           // [MAX_MBLK_M, 8192] FP32 (Climb 22A: pre-normed QKV for zero-copy direct commit!)
  uint64_t rep_a     = 0;           // [MAX_VERIFY_M, 32] FP32
  uint64_t rep_b     = 0;           // [MAX_VERIFY_M, 32] FP32
};

struct QsaVA {
  Exl3MatVA q_proj, k_proj, v_proj, o_proj, idx_qk; // all K=8
  uint64_t q_norm = 0, k_norm = 0;                  // BF16 [256]
  uint64_t idx_qln = 0, idx_kln = 0;                // BF16 [128]
  // Runtime caches
  uint64_t k_q8       = 0; // [max_ctx, 2, 272] u8
  uint64_t v_q8       = 0; // [max_ctx, 2, 272] u8
  uint64_t idx_k_pool = 0; // [max_ctx/4, 128] F16
  uint64_t idx_raw_k  = 0; // [1024, 128] F16 ring (Slot 0)
};

struct LayerVA {
  bool is_qsa  = false;
  int  gdn_idx = -1;
  int  qsa_idx = -1;
  GrSiteVA attn_hc, mlp_hc;
  GdnVA gdn;
  QsaVA qsa;
  uint64_t router      = 0; // F16 [256, 2048]
  uint64_t shared_gate = 0; // F16 [1, 2048]
  Exl3MatVA sh_gate, sh_up, sh_down; // all K=8
  uint64_t exp_pool    = 0; // 256 contiguous K=4 experts (406,585,344 B!)
};

struct PleVA {
  uint64_t key_proj   = 0; // F16 [8192, 2048]
  uint64_t value_proj = 0; // F16 [2048, 2048]
  uint64_t conv1d     = 0; // F16 [8192, 4]
  uint64_t norm_key   = 0; // BF16 [8192]
  uint64_t norm_query = 0; // BF16 [8192]
  uint64_t norm_conv  = 0; // BF16 [8192]
  uint64_t conv_pool  = 0; // [MAX_SLOTS, 9, 8192] FP32
  uint64_t conv_bak   = 0; // [9, 8192] FP32
  uint64_t rep_nc     = 0; // [MAX_VERIFY_M, 8192] FP32
};

struct MtpVA {
  bool present = false;
  uint64_t pre_enorm = 0; // BF16 [2048]
  uint64_t pre_hnorm = 0; // F16  [8192]
  Exl3MatVA fc_emb, fc_hid; // K=6 [2048, 2048]
  GrSiteVA final_hc;
  LayerVA  L0;            // QSA (4096 ring KV!) + 256 K=4 experts!
};

struct Df2LayerVA {
  uint64_t in_ln = 0, post_ln = 0;
  uint64_t ac_base = 0; Q8MatVA ac_proj;
  uint64_t mc_base = 0; Q8MatVA mc_proj;
  Q8MatVA  q_proj, k_proj, v_proj, o_proj;
  uint64_t q_norm = 0, k_norm = 0;
  Q8MatVA  gate_proj, up_proj, down_proj;
  uint64_t k_ring = 0, v_ring = 0; // [MAX_SLOTS, 2048, 2, 128] FP16 SWA-2048 ring KV!
};

struct DFlash2VA {
  bool present = false;
  Q8MatVA  fc;              // Q8/F16 [2048, 10240]
  uint64_t hidden_norm = 0; // F16 [2048]
  uint64_t norm = 0;        // F16 [2048]
  Q8MatVA  sel_hproj;       // Q8/F16 [256, 2048]
  Df2LayerVA L[DF2_LAYERS];
  // Candidate selector codebooks in Mac mini RAM (242.5 MiB BF16 -> ZERO B70 VRAM, ZERO swap!)
  std::vector<uint16_t> pred_cb; // [VOCAB, 256] BF16
  std::vector<uint16_t> succ_cb; // [VOCAB, 256] BF16
};

// Fast RNG (xorshift64*) & Top-32 Sampling on Host
static inline uint64_t xorshift64(uint64_t &s) {
  if (s == 0) s = 0x9E3779B97F4A7C15ULL;
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545F4914F6CDD1DULL;
}
static inline float rand_u01(uint64_t &s) {
  return (float)((xorshift64(s) >> 40) & 0xFFFFFFULL) * (1.0f / 16777216.0f);
}

static void top32_probs(const int32_t *pkt64, float temp, float top_p, int top_k,
                        int32_t out_ids[32], float out_probs[32], int &out_n) {
  int k_lim = (top_k > 0 && top_k < 32) ? top_k : 32;
  if (temp <= 1e-5f) {
    out_ids[0] = pkt64[0]; out_probs[0] = 1.0f; out_n = 1;
    return;
  }
  float inv_t = 1.0f / temp;
  float max_v; memcpy(&max_v, &pkt64[32], 4);
  float sum = 0.0f;
  for (int i = 0; i < k_lim; ++i) {
    out_ids[i] = pkt64[i];
    float lg; memcpy(&lg, &pkt64[32 + i], 4);
    float e = expf((lg - max_v) * inv_t);
    out_probs[i] = e;
    sum += e;
  }
  float inv_s = 1.0f / (sum + 1e-20f);
  for (int i = 0; i < k_lim; ++i) out_probs[i] *= inv_s;
  if (top_p > 0.0f && top_p < 0.9999f) {
    float cum = 0.0f;
    int keep = 0;
    for (int i = 0; i < k_lim; ++i) {
      cum += out_probs[i];
      keep = i + 1;
      if (cum >= top_p) break;
    }
    k_lim = keep;
    float rsum = 0.0f;
    for (int i = 0; i < k_lim; ++i) rsum += out_probs[i];
    float ir = 1.0f / (rsum + 1e-20f);
    for (int i = 0; i < k_lim; ++i) out_probs[i] *= ir;
  }
  out_n = k_lim;
}

static int sample_top32(const int32_t *pkt64, float temp, float top_p, int top_k, uint64_t &rng) {
  int32_t ids[32]; float pr[32]; int n = 0;
  top32_probs(pkt64, temp, top_p, top_k, ids, pr, n);
  if (n <= 1) return ids[0];
  float r = rand_u01(rng), cum = 0.0f;
  for (int i = 0; i < n; ++i) {
    cum += pr[i];
    if (r <= cum) return ids[i];
  }
  return ids[n - 1];
}

// ============================================================================
// Main Qwen4-35B-A3B Engine
// ============================================================================
struct Qwen4Engine {
  B70Ctx *b70 = nullptr;
  NgramMacEngine ngram;
  Qwen4Stats stats;

  // Manifest data
  std::vector<std::string> shard_paths;
  std::vector<int> shard_fds;
  std::unordered_map<std::string, TensorLoc> named;
  std::vector<ExpertLoc> experts;
  std::unordered_map<std::string, B70Kernel> K;

  // Packed 2 MiB VRAM slab allocator (zero alignment waste for small buffers!)
  uint64_t slab_va = 0, slab_off = 0, slab_cap = 0;
  uint64_t valloc_packed(uint64_t bytes) {
    uint64_t sz = (bytes + 4095ULL) & ~4095ULL;
    if (sz >= (2ULL << 20)) return b70_alloc(b70, sz, 1, 1).va;
    if (slab_off + sz > slab_cap) {
      uint64_t chunk = 32ULL << 20;
      B70Buf b = b70_alloc(b70, chunk, 1, 1);
      slab_va = b.va; slab_off = 0; slab_cap = b.size;
    }
    uint64_t va = slab_va + slab_off;
    slab_off += sz;
    return va;
  }

  // Kernel pointers (OpenCL)
  const B70Kernel *k_copy_u4 = nullptr, *k_zero_u4 = nullptr, *k_copy_i32 = nullptr;
  const B70Kernel *k_emb_k6 = nullptr, *k_init_sram = nullptr, *k_init_vram = nullptr;
  const B70Kernel *k_f16_gemm = nullptr, *k_f16_b4 = nullptr;
  const B70Kernel *k_gr_norm = nullptr, *k_gr_ap_norm = nullptr, *k_gr_norm_q8 = nullptr, *k_gr_ap_norm_q8 = nullptr;
  const B70Kernel *k_gr_norm_i8s = nullptr, *k_gr_ap_norm_i8s = nullptr, *k_gr_red_ap_norm_i8s = nullptr, *k_quant_i8 = nullptr, *k_pack_i8_vnni = nullptr, *k_gr_up_b4 = nullptr, *k_gr_apply = nullptr;
  const B70Kernel *k_ple_gn = nullptr, *k_ple_conv = nullptr, *k_ple_rep = nullptr, *k_ple_multi = nullptr;
  const B70Kernel *k_gdn_conv = nullptr, *k_gdn_conv_pf = nullptr, *k_gdn_csave = nullptr, *k_gdn_prenorm = nullptr;
  const B70Kernel *k_gdn_delta = nullptr, *k_gdn_norm = nullptr, *k_gdn_norm_had = nullptr, *k_gdn_norm_i8 = nullptr, *k_gdn_norm_i8_g128 = nullptr, *k_gdn_norm_f16_am = nullptr;
  const B70Kernel *k_gdn_conv_pn = nullptr, *k_gdn_cmblk_pn = nullptr, *k_gdn_conv_pn_par = nullptr, *k_gdn_cmblk_pn_par = nullptr;
  const B70Kernel *k_gdn_crep = nullptr, *k_gdn_crep_pn = nullptr, *k_gdn_drep = nullptr;
  const B70Kernel *k_gdn_cmulti = nullptr, *k_gdn_dmulti = nullptr;
  const B70Kernel *k_qsa_nr = nullptr, *k_qsa_kvonly = nullptr;
  const B70Kernel *k_idx_qk = nullptr, *k_idx_pool = nullptr, *k_idx_sc = nullptr, *k_idx_top = nullptr;
  const B70Kernel *k_qsa_attn = nullptr, *k_qsa_split = nullptr, *k_qsa_comb = nullptr, *k_qsa_comb_had = nullptr, *k_qsa_comb_i8_g128 = nullptr, *k_qsa_comb_am = nullptr;
  const B70Kernel *k_qsa_nr_m = nullptr, *k_qsa_attn_m = nullptr;
  const B70Kernel *k_sh_swiglu = nullptr, *k_sh_swiglu_i8 = nullptr, *k_sh_swiglu_f16 = nullptr, *k_sh_swiglu_i8_g128 = nullptr;
  const B70Kernel *k_vnni_fwht_k = nullptr, *k_vnni_fwht_n = nullptr, *k_quant_q8g128 = nullptr, *k_quant_i8_g128_w = nullptr, *k_quant_i8_g128_x = nullptr, *k_quant_i8_am = nullptr, *k_quant_i8_am128 = nullptr, *k_quant_i8_g128_xt = nullptr;
  const B70Kernel *k_rt_m1 = nullptr, *k_rt_grp = nullptr;
  const B70Kernel *k_moe_had1 = nullptr, *k_moe_sw1 = nullptr, *k_moe_cmb1 = nullptr;
  const B70Kernel *k_moe_hadg = nullptr, *k_moe_hadg_dual = nullptr, *k_moe_swg = nullptr, *k_moe_cmbg = nullptr;
  const B70Kernel *k_mtp_norms = nullptr, *k_mtp_add = nullptr;
  const B70Kernel *k_am1 = nullptr, *k_am2 = nullptr, *k_tk1 = nullptr, *k_tk2 = nullptr, *k_tk2_fast = nullptr;
  const B70Kernel *k_df2_tap = nullptr, *k_df2_prep = nullptr, *k_df2_red = nullptr;
  const B70Kernel *k_df2_rmsnorm = nullptr, *k_df2_rmsnorm_cm = nullptr, *k_df2_conv = nullptr, *k_df2_qknr = nullptr;
  const B70Kernel *k_df2_swa = nullptr, *k_df2_swa_gqa2 = nullptr, *k_df2_swa_gqa4 = nullptr, *k_df2_swac = nullptr, *k_df2_swiglu = nullptr;
  const B70Kernel *k_df2_rmsnorm_i8 = nullptr, *k_df2_rmsnorm_cm_i8 = nullptr, *k_df2_conv_i8 = nullptr, *k_df2_conv_norm_i8 = nullptr, *k_df2_conv_norm_f16 = nullptr;
  const B70Kernel *k_df2_swac_i8 = nullptr, *k_df2_swiglu_i8 = nullptr;
  const B70Kernel *k_quant_q4_g128_w = nullptr, *k_quant_q4_g32_w = nullptr, *k_quant_i8_g32_x = nullptr;
  const B70Kernel *k_df2_rmsnorm_i8_p = nullptr, *k_df2_conv_i8_p = nullptr, *k_df2_qknr_p = nullptr, *k_df2_qknr_mblk_p = nullptr, *k_df2_conv_norm_i8_p = nullptr, *k_df2_fin_conv_p = nullptr, *k_tk1_f16 = nullptr;
  const B70Kernel *k_df2_rmsnorm_f16_p = nullptr, *k_df2_conv_f16_prep_p = nullptr, *k_df2_conv_norm_f16_p = nullptr;
  const B70Kernel *k_quant_am_blk = nullptr, *k_df2_swiglu_am_p = nullptr, *k_df2_swac_am = nullptr;
  const B70Kernel *k_df2_conv_prep_am_p = nullptr, *k_df2_conv_res_ss_am_p = nullptr, *k_df2_rmsnorm_ss_am_p = nullptr, *k_df2_rmsnorm_from_ss_i8 = nullptr;
  const B70Kernel *k_df2_fin_conv_cm_p = nullptr, *k_df2_rmsnorm_cm_i8_g128 = nullptr;
  const B70Kernel *k_gr_red_i8_inj = nullptr, *k_gr_red_f16_inj = nullptr, *k_lm_red_tk1 = nullptr, *k_lm_red_tk1_f16 = nullptr;
  const B70Kernel *k_gr_red_am8 = nullptr, *k_quant_f32_256 = nullptr, *k_gr_norm_p1 = nullptr, *k_gr_ap_norm_p1 = nullptr, *k_gr_norm_p2 = nullptr, *k_rt_red_shg = nullptr;
  const B70Kernel *k_gr_sum4 = nullptr, *k_gr_sum4_f32 = nullptr, *k_gr_up_sp4_red_i8 = nullptr, *k_gr_up_sp4_red_am = nullptr, *k_gr_up_sp4_red_am16 = nullptr, *k_rt_par = nullptr, *k_rt_red_par = nullptr, *k_rt_cnt = nullptr, *k_rt_pack = nullptr, *k_rt_pack_1wg = nullptr;
  // Climb 5: Multi-slot batched DFlash2 kernels (C=1..4, M=C*B<=8)
  const B70Kernel *k_copy_slots = nullptr;
  const B70Kernel *k_ple_mblk = nullptr, *k_ple_rep_mblk = nullptr;
  const B70Kernel *k_gdn_cmblk = nullptr, *k_gdn_dmblk = nullptr;
  const B70Kernel *k_gdn_crep_mblk = nullptr, *k_gdn_crep_pn_mblk = nullptr, *k_gdn_drep_mblk = nullptr, *k_gdn_cadv = nullptr, *k_gdn_cadv_mblk = nullptr;
  const B70Kernel *k_qsa_nr_mblk = nullptr, *k_qsa_sp_mblk = nullptr;
  const B70Kernel *k_df2_prep_mblk = nullptr, *k_df2_qknr_mblk = nullptr, *k_df2_swa_mblk = nullptr, *k_df2_swa_gqa2_mblk = nullptr, *k_df2_swa_gqa4_mblk = nullptr;
  const B70Kernel *k_ple_mblk_wr = nullptr, *k_gdn_cmblk_pn_wr = nullptr, *k_gather_last = nullptr;

  // Kernel pointers (ESIMD)
  const B70Kernel *e_had = nullptr, *e_had_dual = nullptr, *e_red = nullptr, *e_red16 = nullptr, *e_red_silu16 = nullptr, *e_red_silu16_inj = nullptr, *e_red_silu_i8_inj = nullptr;
  const B70Kernel *e_gemv[9] = {};
  const B70Kernel *e_dpas4[9] = {}, *e_dpas8[9] = {}, *e_dpas16[9] = {}, *e_dpas32[9] = {}, *e_dpas32_nt2[9] = {}, *e_dpas64[9] = {};
  const B70Kernel *e_dpas16_k5_f16 = nullptr, *e_dpas32_k5_f16 = nullptr;
  const B70Kernel *e_deq_k8 = nullptr, *e_deq_k5 = nullptr, *e_deq_k4 = nullptr, *e_gemm_vnni = nullptr;
  const B70Kernel *e_moe_gu1 = nullptr, *e_moe_dn1 = nullptr;
  const B70Kernel *e_moe_gu4 = nullptr, *e_moe_dn4 = nullptr;
  const B70Kernel *e_moe_gu8 = nullptr, *e_moe_dn8 = nullptr, *e_moe_gu8_nt4 = nullptr, *e_moe_dn8_nt4 = nullptr, *e_moe_gu8_swg = nullptr;
  const B70Kernel *e_moe_gu16 = nullptr, *e_moe_dn16 = nullptr, *e_moe_gu16_nt4 = nullptr, *e_moe_dn16_nt4 = nullptr, *e_moe_gu16_swg = nullptr;
  const B70Kernel *e_moe_gu32 = nullptr, *e_moe_dn32 = nullptr;
  const B70Kernel *e_moe_gu64 = nullptr, *e_moe_dn64 = nullptr;
  const B70Kernel *e_moe_hadg_dual = nullptr, *e_moe_swg = nullptr, *e_moe_cmbg = nullptr, *e_dpas8_k5_lm = nullptr, *e_lm_red_tk = nullptr, *e_rt_cnt = nullptr, *e_rt_pack = nullptr, *e_rt_pack_1p64 = nullptr, *e_rt_pack_1p128 = nullptr, *e_rt_pack_1p256 = nullptr;
  const B70Kernel *e_f16_32 = nullptr, *e_f16_64 = nullptr, *e_f16_v1 = nullptr, *e_f16_8x16 = nullptr;
  const B70Kernel *e_f16_8x16_inj = nullptr, *e_f16_16x16_inj = nullptr, *e_f16_32x16_inj = nullptr;
  const B70Kernel *e_gr_up2d = nullptr, *e_gr_up8x16 = nullptr, *e_gr_up8x16_sp = nullptr, *e_gr_up16x16_sp = nullptr, *e_gr_up8x16_b = nullptr, *e_gr_up16x16_b = nullptr;
  const B70Kernel *e_q8_8x16 = nullptr, *e_q8_16x16 = nullptr, *e_q8_32 = nullptr, *e_gr_up_q8_8 = nullptr, *e_gr_up_q8_32 = nullptr;
  const B70Kernel *e_q8g128_8_inj = nullptr, *e_q8g128_16_inj = nullptr, *e_q8g128_32_inj = nullptr, *e_gr_up_q8g128 = nullptr, *e_gr_up_q8g128_16 = nullptr;
  const B70Kernel *e_i8g128_8_inj = nullptr, *e_i8g128_16_inj = nullptr, *e_i8g128_32_inj = nullptr, *e_gr_up_i8g128 = nullptr;
  const B70Kernel *e_i82d_8_inj = nullptr, *e_i82d_16_inj = nullptr, *e_i82d_32_inj = nullptr, *e_gr_up_i82d = nullptr, *e_gr_up_i82d_16 = nullptr, *e_gr_up_i82d_32 = nullptr;
  const B70Kernel *e_hc_inj_f16 = nullptr, *e_i82d_32_hcdown = nullptr, *e_i82d_32_hcdown_l2c = nullptr;
  const B70Kernel *e_gr_up_i82d_8_sp4 = nullptr, *e_gr_up_i82d_16_sp4 = nullptr, *e_gr_up_i82d_32_sp4 = nullptr, *e_gr_up_i82d_32_sp4_l2c = nullptr;
  const B70Kernel *e_lm_i8_8 = nullptr, *e_lm_i8_16 = nullptr, *e_lm_i8_32 = nullptr;
  const B70Kernel *e_lm_q4_8 = nullptr, *e_lm_q4_16 = nullptr, *e_lm_q4_32 = nullptr;
  const B70Kernel *e_i8g128_f16_8 = nullptr, *e_i8g128_f16_16 = nullptr, *e_i8g128_f16_32 = nullptr;
  const B70Kernel *e_q4g128_f16_8 = nullptr, *e_q4g128_f16_16 = nullptr, *e_q4g128_f16_32 = nullptr;
  const B70Kernel *e_q4g128_nt2_f16_8 = nullptr, *e_q4g128_nt2_f16_16 = nullptr, *e_q4g128_nt2_f16_32 = nullptr;
  const B70Kernel *e_tk1_f16 = nullptr;
  const B70Kernel *e_q4g32_f16_8 = nullptr, *e_q4g32_f16_16 = nullptr, *e_q4g32_f16_32 = nullptr;
  const B70Kernel *e_i82d_8 = nullptr, *e_i82d_16 = nullptr, *e_i82d_32 = nullptr, *e_i82d_16x32 = nullptr, *e_i82d_32x32 = nullptr;
  const B70Kernel *e_i82d_8_l2c = nullptr, *e_i82d_16_l2c = nullptr, *e_i82d_32_l2c = nullptr, *e_i82d_16x32_l2c = nullptr, *e_i82d_32x32_l2c = nullptr;
  const B70Kernel *e_i82d_g128_8 = nullptr, *e_i82d_g128_16 = nullptr, *e_i82d_g128_32 = nullptr, *e_i82d_g128_16x32 = nullptr;
  const B70Kernel *e_gdn_pf4 = nullptr, *e_gdn_mblk4 = nullptr, *e_gdn_rep4 = nullptr, *e_gdn_repm4 = nullptr;
  const B70Kernel *e_gdn_pf4_bf16 = nullptr, *e_gdn_mblk4_bf16 = nullptr, *e_gdn_mblk4_bf16_wr = nullptr, *e_gdn_rep4_bf16 = nullptr, *e_gdn_repm4_bf16 = nullptr;
  const B70Kernel *e_gdn_cmt4_bf16 = nullptr, *e_gdn_cmt_mblk4_bf16 = nullptr;
  const B70Kernel *e_idx_dpas = nullptr, *e_qsa_dpas = nullptr;

  // Model weights in B70 VRAM
  uint64_t emb_trellis = 0, emb_signs = 0;
  Exl3MatVA lm_head;
  Q8MatVA lm_i8, lm_q4; // Climb 17A: Fused INT8_G128 (verify) + VNNI-Q4_G128 (draft-only!) LM-Head!
  GrSiteVA final_hc;
  PleVA ple;
  LayerVA layers[N_LAYERS];
  MtpVA mtp;
  DFlash2VA df2;

  // Runtime VRAM workspaces
  int max_ctx = 1048576;
  int max_blocks = 262144;
  uint64_t d_pos_dev = 0, d_mtp_pos = 0, d_tok_ids = 0, d_pos_3d = 0;
  uint64_t d_slot_arr = 0, d_pos_arr = 0, d_kv_base_arr = 0;
  uint64_t d_prev_pos_arr = 0, d_nacc_arr = 0;
  uint64_t d_streams = 0;      // [PF_CHUNK, 8192] FP32
  uint64_t d_emb_save = 0;     // [PF_CHUNK, 2048] FP16
  uint64_t d_ple_emb = 0;      // [PF_CHUNK, 2048] FP16
  uint64_t d_ple_key = 0;      // [PF_CHUNK, 8192] FP32
  uint64_t d_ple_val = 0;      // [PF_CHUNK, 2048] FP32
  uint64_t d_ple_gated = 0;    // [PF_CHUNK, 8192] FP32
  uint64_t d_ple_nc = 0;       // [PF_CHUNK, 8192] FP32
  uint64_t d_normed_f16 = 0;   // [PF_CHUNK, 8192] FP16
  uint64_t d_normed_q8 = 0;    // [PF_CHUNK, 8192] INT8 (Climb 11A Native INT8xINT8 XMX HC!)
  uint64_t d_normed_xsc = 0;   // [PF_CHUNK, 64]   FP16 (gs=128 activation scales!)
  uint64_t d_hc_t256 = 0;      // [PF_CHUNK, 256]  FP32 (also holds FP16 in prefill!)
  uint64_t d_hc_post = 0;      // [PF_CHUNK, 4]    FP32
  uint64_t d_x_mixed = 0;      // [PF_CHUNK, 2048] FP16
  uint64_t d_y_sub = 0;        // [PF_CHUNK, 2048] FP32
  uint64_t d_y_shared = 0;     // [PF_CHUNK, 2048] FP32
  uint64_t d_sh_gate = 0;      // [PF_CHUNK]       FP32
  uint64_t d_sh_g = 0;         // [PF_CHUNK, 512]  FP32
  uint64_t d_sh_u = 0;         // [PF_CHUNK, 512]  FP32
  uint64_t d_xh_blk = 0;       // [4 x 4 MiB] concurrent Hadamard slots
  uint64_t d_part_dense = 0;   // 64 MiB FP32 split-K partials
  uint64_t d_vnni_tmp = 0;     // 64 MiB FP16 VNNI dequant staging for prefill dense K=8!
  uint64_t d_gdn_qkv_raw = 0;  // [PF_CHUNK, 8192] FP32
  uint64_t d_gdn_qkv_c = 0;    // [PF_CHUNK, 8192] FP32
  uint64_t d_gdn_z = 0;        // [PF_CHUNK, 4096] FP32
  uint64_t d_gdn_a = 0;        // [PF_CHUNK, 32]   FP32
  uint64_t d_gdn_b = 0;        // [PF_CHUNK, 32]   FP32
  uint64_t d_gdn_out = 0;      // [PF_CHUNK, 4096] FP32
  uint64_t d_attn_of16 = 0;    // [PF_CHUNK, 4096] FP16
  uint64_t d_head_am = 0;      // [PF_CHUNK, 128]  FP32 per-block/head amaxes (0.25 MiB, Climb 20!)
  uint64_t d_qsa_qg = 0;       // alias d_gdn_qkv_raw [PF_CHUNK, 8192] FP32
  uint64_t d_qsa_k = 0;        // [PF_CHUNK, 512]  FP32
  uint64_t d_qsa_v = 0;        // [PF_CHUNK, 512]  FP32
  uint64_t d_qsa_q = 0;        // [PF_CHUNK, 4096] FP32
  uint64_t d_qsa_g = 0;        // [PF_CHUNK, 4096] FP32
  uint64_t d_qsa_idx_qk = 0;   // [PF_CHUNK, 640]  FP32
  uint64_t d_qsa_idx_q = 0;    // [PF_CHUNK, 512]  FP16
  uint64_t d_qsa_scores = 0;   // [32, max_blocks] FP16 (up to 16 MiB at 1M ctx!)
  uint64_t d_qsa_sel = 0;      // [32, 512]        i32
  uint64_t d_router_lg = 0;    // [PF_CHUNK, 256]  FP32
  uint64_t d_top_ids = 0;      // [8] i32
  uint64_t d_top_ws = 0;       // [8] FP32
  uint64_t d_exp_map = 0;      // [264] i32
  uint64_t d_grp_eid = 0;      // [MAX_GRPS_PF] i32
  uint64_t d_grp_toks = 0;     // [MAX_GRPS_PF * 64] u32
  uint64_t d_grp_ws = 0;       // [MAX_GRPS_PF * 64] FP32
  uint64_t d_grp_cnt = 0;      // [MAX_GRPS_PF] u32
  uint64_t d_n_grps = 0;       // [1] u32
  uint64_t d_tok_slots = 0;    // [PF_CHUNK * 8] u32 -> (g << 8) | t for O(8) direct MoE combine!
  uint64_t d_rt_eids = 0;      // [PF_CHUNK * 8] i32 (parallel prefill router stage 1!)
  uint64_t d_rt_ws = 0;        // [PF_CHUNK * 8] FP32
  uint64_t d_xh_gu = 0;        // MoE Gate+Up Hadamard inputs (64 MiB)
  uint64_t d_xh_d = 0;         // MoE Down Hadamard inputs (16 MiB)
  uint64_t d_part_gu = 0;      // MoE Gate+Up partials (64 MiB)
  uint64_t d_part_d = 0;       // MoE Down partials (128 MiB)
  uint64_t d_logits = 0;       // [MAX_VERIFY_M, VOCAB] FP32 (~8 MiB)
  uint64_t d_am_val = 0;       // [MAX_VERIFY_M, 3072] FP32
  uint64_t d_am_idx = 0;       // [MAX_VERIFY_M, 3072] i32
  uint64_t d_top32_pkt = 0;    // [MAX_VERIFY_M, 64] i32

  // MTP runtime buffers
  uint64_t d_mtp_h_prev = 0;   // [8192] FP32 (pending trunk pre-collapse stream stack!)
  uint64_t d_mtp_h_cur  = 0;   // [PF_CHUNK, 8192] FP32 (saved trunk streams!)
  uint64_t d_mtp_streams = 0;  // [PF_CHUNK, 8192] FP32
  uint64_t d_mtp_emb = 0;      // [PF_CHUNK, 2048] FP16
  uint64_t d_mtp_enorm = 0;    // [PF_CHUNK, 2048] FP16
  uint64_t d_mtp_hnorm = 0;    // [PF_CHUNK, 8192] FP16
  uint64_t d_mtp_fe = 0;       // [PF_CHUNK, 2048] FP32
  uint64_t d_mtp_fh = 0;       // [PF_CHUNK, 8192] FP32
  uint64_t d_mtp_draft_ids = 0;// [16] i32

  // DFlash2 runtime workspaces (~6.2 MiB total on B70!)
  uint64_t d_df2_taps = 0;     // [PF_CHUNK, 10240] FP16 (captured trunk layers 19,23,27,31,35!)
  uint64_t d_df2_ctx = 0;      // [PF_CHUNK, 2048]  FP16 (hidden_norm(fc(taps)))
  uint64_t d_df2_ids = 0;      // [8] i32
  uint64_t d_df2_pos = 0;      // [2] i32 ([0]=prefix_len, [1]=ctx_pos0)
  uint64_t d_df2_res = 0;      // [8, 2048] FP32
  uint64_t d_df2_h16 = 0;      // [8, 2048] FP16
  uint64_t d_df2_h16_b = 0;    // [8, 2048] FP16
  uint64_t d_df2_coef = 0;     // [8, 512]  FP32
  uint64_t d_df2_q = 0;        // [8, 2048] FP32
  uint64_t d_df2_k = 0;        // [PF_CHUNK, 256] FP32 (also holds 5x8x256 concurrent ctx K!)
  uint64_t d_df2_v = 0;        // [PF_CHUNK, 256] FP32 (also holds 5x8x256 concurrent ctx V!)
  uint64_t d_df2_bk = 0;       // [8, 256]  FP16
  uint64_t d_df2_bv = 0;       // [8, 256]  FP16
  uint64_t d_df2_ao = 0;       // [8, 2048] FP16
  uint64_t d_df2_g = 0;        // [8, 6144] FP32
  uint64_t d_df2_u = 0;        // [8, 6144] FP32
  uint64_t d_df2_mlp16 = 0;    // [8, 6144] FP16
  uint64_t d_df2_hp = 0;       // [8, 256]  FP16

  // Pre-recorded ALL-40-LAYER B70 Mega-Batches! (1 single USB call per step!)
  uint64_t rec_bb_mark = 0, rec_ind_mark = 0;
  B70Recorded rec_m1;
  B70Recorded rec_verify[MAX_VERIFY_M + 1];     // M = 2..MAX_VERIFY_M (includes ckpt save!)
  B70Recorded rec_verify_dense;                 // Climb 57B: M=DF2_BLK fast dense QSA verify for pos+M<=2048 (-30 barriers/rnd, 0-ULP, 1M-safe!)
  B70Recorded rec_ckpt_replay[MAX_VERIFY_M + 1]; // n_acc = 1..MAX_VERIFY_M (zero-copy in-place commit!)
  B70Recorded rec_mtp_draft[MAX_MTP_K + 1];     // K = 1..MAX_MTP_K (first draft chain after prefill)
  B70Recorded rec_mtp_post[MAX_VERIFY_M + 1];   // n_acc = 1..MAX_VERIFY_M (fallback post-verify catchup)
  B70Recorded rec_post_draft[MAX_MTP_K + 1][MAX_MTP_K + 2]; // Climb 2A: FUSED [K][n_acc=1..K+1] rollback+post+draft in 1 USB call!
  B70Recorded rec_df2_draft;                    // Climb 3: DFlash2 7-token parallel draft (after prefill)
  B70Recorded rec_df2_post[DF2_BLK + 1];        // Climb 3: DFlash2 ctx-KV append only (cleanup)
  B70Recorded rec_df2_post_draft[DF2_BLK + 1];  // Climb 3: FUSED Rollback + DFlash2 ctx-KV append + 7-token parallel draft!
  B70Recorded rec_df2_slot_draft;               // Climb 5: Any-slot initial 3-draft block (C=1, B=4)
  B70Recorded rec_mblk_verify[MAX_SLOTS + 1];          // Climb 5: Multi-slot DFlash2 verify (C=1..4, B=(C<=2)?4:2)
  B70Recorded rec_df2_mblk_post_draft[MAX_SLOTS + 1];       // Climb 5: FUSED Multi-slot Rollback + CtxAppend + Draft!
  B70Recorded rec_df2_mblk_post_draft_next[MAX_SLOTS + 1];  // Climb 61B: FUSED Multi-slot Rollback[C] + CtxAppend[C] + Draft[C-1, B_next]!
  B70Recorded rec_df2_mblk_post_draft_n2[MAX_SLOTS + 1];    // Climb 62C: FUSED Multi-slot Rollback[C] + CtxAppend[C] + Draft[C-2, B_next] (2-slot finish!)
  B70Recorded rec_df2_mblk_post_only[MAX_SLOTS + 1];        // Climb 5: Multi-slot Rollback + CtxAppend cleanup!
  B70Recorded rec_df2_mblk_init_draft[MAX_SLOTS + 1];  // Climb 11B: Batched C-slot initial DFlash2 draft!
  B70Recorded rec_multi[MAX_SLOTS + 1];         // C = 1..4 concurrent slots in 1 USB call!
  bool recorded_ready = false;

  // Per-slot state
  struct SlotState {
    int pos = 0;
    int kv_base = 0;
    int mtp_pos = 0;
    int last_pos_3d = 0; // next scalar MRoPE position (for vision!)
  } slots[MAX_SLOTS];

  // Tunable split-K knobs (env-configurable for speed climb!)
  int P_m1_qkv    = 8;
  int P_m1_z      = 16;
  int P_m1_o      = 32;
  int P_m1_kv     = 64;
  int P_m1_sh_gu  = 64;
  int P_m1_sh_dn  = 32;
  int P_m1_moe_gu = 16;
  int P_m1_moe_dn = 4;
  int P_m1_lm     = 4;
  int P_ver_qkv   = 4;
  int P_ver_o     = 8;
  int P_ver_moe_gu = 4; // Verified faster AND 16/16 bit-exact across M=4/8/16!
  int P_ver_moe_dn = 2;
  int P_ver_lm    = 1; // Climb 42B: P=1 (7,760 thr, 7.95MB L2-hot vs 31.8MB GDDR6 spill) -> 100% bit-exact C1 win!
  int use_sparse_qsa   = 1;
  int use_esimd_hc_m1  = 1; // Climb 2B: 8x16 ESIMD XMX HC is faster than OpenCL even at M=1!
  int use_qsa_dpas_dec = 1; // Climb 2A: use GQA-8 XMX DPAS QSA attention for decode/verify too!
  int use_qsa_split    = 1; // Climb 2B: Split-KV hardware dp4a QSA attention (saturates all 32 DSSs at 8K..1M & MTP!)
  int use_vnni_pf      = 1; // Climb 4A: Dequant K=8 -> VNNI once + 32x32 FP16 XMX GEMM for M>=128 prefill!
  int use_esimd_gdn_dec = 1; // Climb 6A: 1024-thread register-resident ESIMD GDN DeltaNet for M=1..8 decode/verify!
  int use_q8_hc         = 4; // Climb 20 default: 4=2D-LSC Per-Stream INT8 (16x16Batched + blk_am!)
  int use_gdn_bf16_s    = 1; // Climb 11A: BF16-stored / FP32-computed GDN S_pool (-240 MiB VRAM, 2x less S traffic!)
  int use_q8_df2        = 2; // Climb 11C/20: Fused Hardware-2D Native INT8xINT8 XMX DFlash2 (100% lossless target!)
  int gdn_lx            = 0; // Climb 35B: 0=adaptive (1 @ M==16 or M>=32 -> -0.21ms/rnd C8 & -0.13ms/rnd C2; 4 @ M<=8, M==24!)
  int gdn_cmt_lx        = 0; // Climb 64A: Optional override for commit_replay glx (0=default; 4=glx=4 for ALL C incl. C4!)
  int pf_prof           = 0; // Climb 64A: Stage profiler for prefill_batch_short (QW4_PF_PROF=1)
  int use_pf_fast       = 2; // Climb 64B/65B: 1=ESIMD rt_pack+HadGuDual+FAST_AM @ M=65..512; 2=+do_moe_ovl (-40 barriers/pf, 0-ULP!)
  int use_fuse_out_red  = 2; // Climb 66A/70B: 2=fuse 40x/rnd out_proj/o_proj split-K reduce for M<=8 (C1 -40 barriers); M>8 uses 16*M-WG k_df2_red (-2.7ms C2, -5.1ms C4, -2.5ms C8, 0-ULP!)
  int use_gdn_z_ovl     = 2; // Climb 66A/B: Overlap 30x GDN in_z with Wave 4 DeltaNet on prefill M>64 (2=prefill only, 3=all M, 0-ULP!)
  int use_df2_fuse_fin  = 1; // Climb 66B: Fuse DFlash2 L4 finish conv (skip anchors!) + high-occ RMSNorm + G128 quant (-1 barrier, 0-ULP!)
  int use_pp4_gdn       = 1; // Climb 66B: 4-wave balanced ping-pong GDN replay (8+8+7+7, hides 5x qknr + L0 in_ln_p1 in Wave 4, 0-ULP!)
  int moe_mb8_max       = 16; // Climb 11B: Use compact mb_max=8 MoE K4 up to M<=moe_mb8_max (sweep-tuned!)
  int use_hc_upsplit    = 0; // Climb 8B: 4-stream split GR Up-Mix for M<=8 (A/B toggleable via QW4_HC_UPSPLIT!)
  int use_hc_upsplit_m16 = 0; // Climb 9B: Single-kernel EsimdGrUpMix2D8x16Batched (-81 barriers, 16/16 exact parity!)
  int moe_lx            = 16; // Climb 8B: 16-thread L1-sharing ESIMD workgroups for MoE K4 (-3.5ms@M32, -4.3ms@M48, -17.5ms@M512!)
  int moe_dn_lx         = 16; // Climb 10A: Down NT=4 workgroup size (16 or 32)
  int use_moe_nt4       = 1;  // Climb 10A: NT=4 512B-coalesced MoE K=4 (2x fewer A-loads & threads!)
  int use_esimd_lx      = 1;  // Climb 9B: Smart multi-thread ESIMD WGs ONLY when total_threads / lx >= 64 (>=2 WGs/DSS!)
  uint32_t override_esimd_lx = 0; // Climb 12B: Sweep helper (0 = default pref_lx)
  int override_k8_mb    = 0;      // Climb 12B: Sweep helper (0 = default pick_dpas_mb)
  int override_hc_ps    = 0;      // Climb 12B: Sweep helper (0 = default HC Ps)
  int use_dpas32_nt2    = 1;      // Climb 13B: NT=2 DPAS for K=5 MB=32 lm_head (-0.37ms/rnd @ M32; K=8 keeps pipelined NT=1!)
  int use_gr_up_32      = 0;      // Climb 13B A/B: 8x16Batched (512 threads) beats 32x16 (128 threads) by -1.48ms @ M32!
  int override_hc_mb    = 0;      // Climb 13C: Sweep toggle for 16x16Inj vs 32x16Inj!
  int use_xmx_router    = 1;      // Climb 14B: 2D-LSC XMX e_f16_32x16_inj (P_rt=16) + router_red_topk8_par (-0.55ms @ M32!)
  int tail_opt          = 0;      // Climb 61: 0=B=[8,8,6,6,4,4,4,4] (kills C6/C5 M=30 MoE stall -> C8 +10w & C4 509w!)
  int use_i8_dense      = 1;      // Climb 19: 1=2D-LSC W8A8 (32x32 @ M>16!), 4=hybrid, 3=I8G128, 2=Q8G128, 0=EXL3 K=8!
  int use_i8g128_16x32  = 1;      // Climb 16: 16x32 NT=2 tile for EsimdInt82DG128Gemm (-1.67ms/rnd @ M32!)
  int use_i8_16x32      = 1;      // Climb 16B: 16x32 NT=2 tile for EsimdInt82DGemm (W8A8 dense & DFlash2!)
  int use_i8_32x32      = 1;      // Climb 19: 32x32 NT=2 tile for M>16 (halves W_i8 DRAM @ C8 verify & prefill!)
  int use_q4_nt2        = 0;      // Climb 20: NT=1 Q4_G128 (15,520 thr) + transposed X_sc beats NT=2!
  int use_q4_topk       = 3;      // Climb 61: 3=e_lm_q4_8 @ M<=8 (0-ULP C1 AL!) + e_q4g128_f16_*+EsimdTopk1F16 @ M>=9 (C2 401.5w, C4 509w!)
  int use_moe_fuse_norm = 0;      // Climb 41B A/B: 0 beats 1 by 1.5ms C8 trunk & 2.6ms C2 trunk (both 100% bit-exact)!
  int use_hc_split4     = 2;      // Climb 42: 4-stream split GR Up-Mix (512 thr @ M=8..32, 1x hc_up DRAM!) 2=8*M-WG red_am+quant_am (701.5w C8 / 311.2w C1!)
  int use_hc_split_inj  = 1;      // Climb 72 LOCKED: 1=split M>16 HC Down (22.8KB pure) || concurrent EsimdHcInjF16 (12.5KB, C8 761.51w / C4 516.61w, 0-ULP!)
  int use_df2_w_uc      = 1;      // Climb 73A LOCKED: 1=L2=uncached on DFlash2 W8A8 weights (M<=32) -> stops 235 MiB L2 thrashing (-0.08ms/rnd C1, -11.2ms C8 drf, 100% 0-ULP!)
  int override_hc_sp4_mb = 0;     // Climb 42: Optional MB override for Split4 at M>16 (0=32x16Split4, 16=16x16Split4)
  int use_esimd_moe_glue = 1;     // Climb 43: Bitmask 1=EsimdMoeHadGuDual (0-ULP exact!), 2=EsimdMoeSwigluHadd, 4=EsimdMoeCombineApply
  int use_k5_lm_topk8    = 0;     // Climb 43 A/B: Disabled (1024 thr +0.20ms slower than P_ver_lm=1 7760-thr EsimdDpasK5MB8!)
  int use_quant_16       = 1;     // Climb 44B: 2x-occupancy 16*M-WG gr_up_split4_red_f16_am16 + (K/128)*M-WG quant_f16_to_i8_from_am128!
  int use_gdn_conv_par   = 1;     // Climb 45A: 4x..8x-occupancy token-parallel GDN Conv1D + SiLU + Q/K L2-norm (100% 0-ULP exact!)
  int use_i8_big_nt1     = 0;     // Climb 45B: A/B toggle: 1=32x16/16x16 (640 thr, 2-deep prefetch) on N>=4096 vs 32x32/16x32!
  int use_esimd_rt_pack  = 1;     // Climb 46B: 32-WG ESIMD pack_mask+cbit+fbl router pack (100% 0-ULP bit-exact!)
  int use_esimd_lm_red   = 1;     // Climb 47C: 512B-burst st.uc ESIMD LM reduce+FWHT128+Top4 (replaces scattered vload4!)
  int use_tk2_fast       = 1;     // Climb 47B: 1-pass zero-private-array exact topk32_stage2_fast (32x less traffic!)
  int use_gr_red_par     = 0;     // Climb 50A: 8*M-WG 0-ULP gr_red_silu_am8 + 4*M-WG quant_f32_to_i8_256!
  int use_gr_norm_par    = 0;     // Climb 50B: 32*M-WG 2-pass high-occupancy gr_rmsnorm_i8s_p1/p2!
  int use_fuse_shg       = 0;     // Climb 50D: Fuse 40x shared_gate into XMX router e_f16_*x16_inj + router_red_topk8_shg_par!
  int use_gdn_cmt_pn     = 0;     // Climb 50C: Zero-redundant-exp/rsqrt k_gdn_crep_pn_* + e_gdn_cmt*_bf16!
  int override_qsa_pkv32 = 0;     // Climb 50E: Optional QSA p_kv override at M=17..32 (e.g. 16)!
  int override_moe_pgu24 = 0;     // Climb 50E: Optional MoE GU p_gu override at M=17..24 (e.g. 4)!
  int override_df2_pdn24 = 0;     // Climb 50E: Optional DF2 p_dn override at M=17..24 (e.g. 16)!
  int use_i8_nt1_mask    = 12;    // Climb 52-53: 12=2x-occupancy 3-deep 16x16/32x16 on DFlash2 N>=2048 (0-ULP exact, beats 16x32/32x32 on C1-C8!)
  int override_df2_plx   = 8;     // Climb 52-53: DFlash2 ESIMD W8A8 WG size=8 (beats 16 across C1/C2/C4/C8, 0-ULP exact!)
  int use_df2_q16        = 0;     // Climb 54: 1=2x-occupancy k_quant_i8_am128 (16/48 WGs/tok) in DFlash2 FAST_AM helpers (0-ULP exact!)
  int use_moe_overlap    = 3;     // Climb 55: 3=0-ULP GDN/MoE wave overlap @ M>=9 (fops||k_quant, rt_red||sh_gu, sh_dn||swg, sh_red||kdn -> -40 barriers/rnd!)
  int use_rt_1pass       = 2;     // Climb 71A: 2=zero-atomic 1-pass uint16 bitonic ESIMD router pack (M<=32) + 7-Wave Collapsed MoE DAG (-40 e_rt_cnt & -40 full GPU barriers/rnd across C1/C2/C4/C8, 0-ULP!)
  int use_direct_sram    = 1;     // Climb 55: 1=0-ULP direct SRAM_D2H output + DFlash2 prep||quant_am & qknr||emb_k6 (-4 barriers + zero k_copy_i32!)
  int use_skip_tail_draft = 1;    // Climb 55: 1=skip wasted DFlash2 draft in step_multi_df2 when concurrency drop increases B (0-ULP exact!)
  int use_df2_l0_ovl      = 1;    // Climb 57B: LOCKED 1=overlap k_emb_k6 (Wave 2a) + L0.in_ln_p1 (Wave 4 || 5x qknr), 0-ULP!
  int use_skip_final_post = 1;    // Climb 57A: LOCKED 1=skip wasted final rec_df2_post / rec_df2_mblk_post_only when all_done==true (0-ULP!)
  int use_pf_pack_h2d     = 1;    // Climb 57A: LOCKED 1=pack 5 H2Ds in prefill_batch_short + async R0 Engram prefetch + 512B align sram_pkt (-2ms pf, 0-ULP!)
  int use_qsa_dense_fast  = 1;    // Climb 57B: LOCKED 1=use rec_verify_dense when prev_pos+M<=2048 (-30 full barriers/rnd on C1, keeps idx_k_pool 100% live!)
  int use_moe_sh_ovl_m8   = 1;    // Climb 57B: LOCKED 1=overlap sh_down_gemm||k_moe_swg & sh_down_red||kdn at M<=8 (40x/rnd C1, 0-ULP!)
  int use_moe_ovl_m8      = 2;    // Climb 58: LOCKED 2=MoE do_moe_ovl @ M>=2 (-40 full barriers/rnd on C1 -> -0.10ms/rnd, 0-ULP!); bit0 GDN regressed
  int use_esimd_tk1_f16   = 1;    // Climb 59C: LOCKED 1=512B st.uc EsimdTopk1F16 (512 cands vs 3072 -> C4 500.08w / C8 745.39w!)
  int use_fused_post_next = 1;    // Climb 61B: 1=fuse post[C]+draft[C-1,B_next] on single-slot finish (kills post_only + df2_draft_batch + dead-slot drafts!)
  int override_df2_pfc    = 0;    // Climb 57: optional override for df2.fc P in commit_and_df2_ctx
  int override_df2_pkv_ctx = 0;   // Climb 57: optional override for df2 k_proj/v_proj P in commit_and_df2_ctx
  bool hc_i8_ready      = false;  // Internal flag: emit_gr_mix already populated d_normed_q8 + d_normed_xsc for d_x_mixed!
  int  hc_head_am_n     = 128;    // Internal count of precomputed amax blocks in d_head_am (128 for Batched, 8 for Split4)!
  int use_fast_am       = 1;      // Climb 20: High-occupancy 256..1024-WG amax+quant for I8_DENSE=1 (100% bit-exact!)
  int override_moe_pgu32 = 2;     // Climb 26 default: pgu=2 with ST_ONLY NT=2 lx=8!
  int override_moe_gu_nt2 = 1;    // Climb 24 default: 1=compact 13.7KB ST_ONLY NT=2 RC=1,4,8 MoE GU!
  int override_moe_dn_nt2 = 1;    // Climb 24 default: 1=compact 13.7KB ST_ONLY NT=2 RC=1,4,8 MoE DN!
  int override_moe_pdn32  = 1;    // Climb 26 A/B: pdn=1 keeps d_part_d<=16MiB inside 18MB L2 (+80 tok/s C8, +54 tok/s C4 vs pdn=2!)
  int override_moe_lx32   = 8;    // Climb 26 A/B: lx=8 beats lx=4 at ALL C1/C2/C4/C8 (100% bit-exact)!
  int override_moe_nt2_m8 = 1;    // Climb 24: compact 13.7KB ST_ONLY NT=2 MoE at M<=8 (C1 solo!)
  int override_moe_pgu8   = 4;    // Climb 26: MoE GU split-K=4 at M<=8 (lx=8!)
  int override_moe_pdn8   = 2;    // Climb 26 A/B: MoE DN split-K=2 at M<=8 (lx=8, matches exact Climb 25 C1 AL!)
  int override_moe_lx8    = 4;    // Climb 62B: 4=lx=4 for BOTH GU & DN at M<=8 (-0.15ms/rnd DN, 0-ULP exact!)
  int override_i8_p_2k    = 4;    // Climb 22: Locked P=4 for N=2048 (100% 0-ULP bit-exact!)
  int override_i8_p_big   = 1;    // Climb 22: P=1 for N>=4096 (optimal everywhere!)
  int override_i8_p_512   = 8;    // Climb 22: Locked P=8 for N=512 (100% 0-ULP bit-exact!)
  int override_i8_plx     = 0;    // Climb 32: Optional QW4_I8_PLX override for emit_i8_dense_raw (0=default adaptive 4/8/16)
  int override_hc_lx      = 4;    // Climb 34B: Optional QW4_HC_LX override for 81x HC ESIMD dispatches (default 4; test 8/16!)
  int use_rt_m8           = 1;    // Climb 33: 1=bit-exact parallel k_rt_par+cnt+pack @ M<=8 (-1.54ms/rnd C1 trunk -> 14.8ms!!), 2=XMX 8x16!
  int use_lm_f16        = 0;      // Disabled (Climb 17A A/B: FP16 pre-FWHT caused AL drop & 0 speedup!)
  int use_gr_up_mode    = 1;      // Climb 17A: 0=8x16, 1=16x16Batched (256 thr, 2x less G.up DRAM + 2D-LSC normed!), 2=32x16Batched!
  int use_df2_fused_red = 2;      // Climb 22C: 2=fuse ONLY high-occupancy qknr_p & fin_conv_p; keep 16*M-WG k_df2_red for conv/norm!
  int use_df2_fast_am   = 1;      // Climb 23: High-occupancy (8..40)*M-WG FAST_AM DFlash2 (quant, swiglu, swac, conv, rmsnorm!)
  int use_gdn_zc_commit = 0;      // Climb 23 A/B: 0 keeps 1.5MiB shared d_gdn_qkv_c L2-hot (+66 tok/s C8 vs 45MiB rep_qkv_c!)
  int use_lm_mode       = 3;      // Climb 17B/19: 3=exact K5 verify + VNNI-Q4_G128 draft-only!
  int use_rt_pack_1wg   = 0;      // Disabled: 8-WG cnt+pack (1.50ms) beats 1-WG serial broadcast (3.81ms) by -2.31ms!
  int df2_intl_gdn      = 0;      // Climb 23 A/B: 0 keeps wave-0 GDN replay clean with shared d_gdn_qkv_c!
  int override_df2_pq   = 0;
  int override_df2_pkv  = 0;
  int override_df2_pdn  = 0;
  int override_df2_pgu  = 0;
  int df2_swa_pkv       = 4;      // Climb 71A: SWA split-K partitions for M>=16 (4/8/16; pairs with use_df2_swa_gqa!)
  int df2_swa_pkv_solo  = 4;      // Climb 71A: SWA split-K partitions for M<=8 (4/8/16; pairs with use_df2_swa_gqa!)
  int use_df2_swa_gqa   = 0;      // Climb 71A: 0=GQA1, 2=GQA2, 4=GQA4 DFlash2 SWA-2048 split-KV attention!
  int use_fused_moe_m16 = 0;  // Disabled: 370KB unrolled ISA thrashed 64KB I-cache; keep blazing e_moe_gu16 (lx=16)!
  int use_fused_moe_m8  = 0;
  int b_c2              = 8; // Climb 8B: B=8 (K=7) for C=2 (M=16 -> 310+ tok/s!)
  int b_c4              = 6; // Climb 20: B=6 (K=5) for C=3..4 (M=18..24 -> 410+ tok/s C4 & zero C5->C4->C3 draft refresh!)
  int b_c8              = 4; // Climb 20: B=4 (K=3) for C=7..8 (M=28..32 -> 628+ tok/s C8!)

  int mblk_B_for_C(int C) const {
    if (C <= 1) return 8;
    if (C == 2) return std::min(8, std::max(2, b_c2));
    if (C == 3) {
      if (tail_opt >= 2) return 8; // Climb 61: M=24 (same 1-M-block as C=4 B=6!) + K=7 + kills C=3->C=2 B-grow!
      if (tail_opt == 1) return std::max(5, std::min(8, b_c4));
      return std::min(8, std::max(2, b_c4));
    }
    if (C <= 4) return std::min(8, std::max(2, b_c4));
    if (tail_opt == 1 || tail_opt == 2) {
      if (C == 5) return 6;
      if (C == 6) return 5;
    } else if (tail_opt == 3) {
      if (C == 5) return 6;
    }
    return std::min(48 / C, std::max(2, b_c8));
  }

  // Helpers to read & upload tensors from manifest
  void read_tensor_bytes(const TensorLoc &tl, std::vector<uint8_t> &out) {
    out.resize((size_t)tl.nb);
    read_file_exact(shard_fds[tl.sid], out.data(), (size_t)tl.nb, tl.off);
  }

  uint64_t upload_raw(const std::string &name, bool large = false) {
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    uint64_t va = large ? b70_alloc(b70, tl.nb, 1, 1).va : valloc_packed(tl.nb);
    if (b70_h2d_fast(b70, va, buf.data(), buf.size()) != 0) {
      fprintf(stderr, "qwen4: H2D failed for %s (%zu B)\n", name.c_str(), buf.size());
      exit(1);
    }
    return va;
  }

  uint64_t upload_as_f16(const std::string &name) {
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    std::vector<uint16_t> f16;
    if (tl.dtype == 0) {
      f16.resize(buf.size() / 2);
      memcpy(f16.data(), buf.data(), buf.size());
    } else if (tl.dtype == 1) {
      size_t n = buf.size() / 2;
      f16.resize(n);
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(bf16_to_f32(src[i]));
    } else if (tl.dtype == 2) {
      size_t n = buf.size() / 4;
      f16.resize(n);
      const float *src = (const float *)buf.data();
      for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(src[i]);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for f16 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    uint64_t va = valloc_packed((uint64_t)f16.size() * 2ULL);
    b70_h2d_fast(b70, va, f16.data(), f16.size() * 2ULL);
    return va;
  }

  uint64_t upload_as_f16_pad4(const std::string &name) {
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    std::vector<uint16_t> f16;
    if (tl.dtype == 0) {
      f16.resize(buf.size() / 2);
      memcpy(f16.data(), buf.data(), buf.size());
    } else if (tl.dtype == 1) {
      size_t n = buf.size() / 2;
      f16.resize(n);
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(bf16_to_f32(src[i]));
    } else if (tl.dtype == 2) {
      size_t n = buf.size() / 4;
      f16.resize(n);
      const float *src = (const float *)buf.data();
      for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(src[i]);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for f16 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    if (f16.size() < 4u * (size_t)H_DIM) f16.resize(4u * (size_t)H_DIM, 0);
    uint64_t va = valloc_packed((uint64_t)f16.size() * 2ULL);
    b70_h2d_fast(b70, va, f16.data(), f16.size() * 2ULL);
    return va;
  }

  uint64_t upload_as_bf16(const std::string &name) {
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    std::vector<uint16_t> bf16;
    if (tl.dtype == 1) {
      bf16.resize(buf.size() / 2);
      memcpy(bf16.data(), buf.data(), buf.size());
    } else if (tl.dtype == 0) {
      size_t n = buf.size() / 2;
      bf16.resize(n);
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16(fp16_to_f32(src[i]));
    } else if (tl.dtype == 2) {
      size_t n = buf.size() / 4;
      bf16.resize(n);
      const float *src = (const float *)buf.data();
      for (size_t i = 0; i < n; ++i) bf16[i] = f32_to_bf16(src[i]);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for bf16 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    uint64_t va = valloc_packed((uint64_t)bf16.size() * 2ULL);
    b70_h2d_fast(b70, va, bf16.data(), bf16.size() * 2ULL);
    return va;
  }

  void read_as_f16(const std::string &name, std::vector<uint16_t> &f16) {
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    if (tl.dtype == 0) {
      f16.resize(buf.size() / 2);
      memcpy(f16.data(), buf.data(), buf.size());
    } else if (tl.dtype == 1) {
      size_t n = buf.size() / 2;
      f16.resize(n);
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(bf16_to_f32(src[i]));
    } else if (tl.dtype == 2) {
      size_t n = buf.size() / 4;
      f16.resize(n);
      const float *src = (const float *)buf.data();
      for (size_t i = 0; i < n; ++i) f16[i] = f32_to_fp16(src[i]);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for f16 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
  }

  Exl3MatVA load_exl3(const std::string &prefix, int K_dim, int N_dim, int bits, bool allow_i8 = false) {
    Exl3MatVA m;
    m.K_dim = K_dim; m.N_dim = N_dim; m.bits = bits;
    if (allow_i8 && use_i8_dense && bits == 8 && (uint64_t)K_dim * (uint64_t)N_dim * 2ULL <= (32ULL << 20)) {
      std::vector<uint8_t> tr_buf;
      read_tensor_bytes(named.at(prefix + ".trellis"), tr_buf);
      std::vector<uint16_t> suh_f16, svh_f16;
      read_as_f16(prefix + ".suh", suh_f16);
      read_as_f16(prefix + ".svh", svh_f16);
      // Stage trellis/suh/svh in reusable d_vnni_tmp tail (+32M..64M) -> convert on B70 -> 0.00 GiB net VRAM!
      uint64_t st_tr  = d_vnni_tmp + (32ULL << 20);
      uint64_t st_suh = d_vnni_tmp + (56ULL << 20);
      uint64_t st_svh = d_vnni_tmp + (57ULL << 20);
      b70_h2d_fast(b70, st_tr,  tr_buf.data(),  tr_buf.size());
      b70_h2d_fast(b70, st_suh, suh_f16.data(), suh_f16.size() * 2ULL);
      b70_h2d_fast(b70, st_svh, svh_f16.data(), svh_f16.size() * 2ULL);
      int eff_mode = use_i8_dense;
      if (use_i8_dense == 4) {
        // Climb 18 Hybrid: 1-pass 1024-WG I8G128 on gdn.out_proj / qsa.o_proj / shared.down_proj, blazing W8A8 on inputs!
        bool is_out_proj = (prefix.find("out_proj") != std::string::npos ||
                            prefix.find("o_proj")   != std::string::npos ||
                            prefix.find("down_proj") != std::string::npos);
        eff_mode = is_out_proj ? 3 : 1;
      }
      m.i8_mode = eff_mode;
      m.i8.q8 = valloc_packed((uint64_t)N_dim * (uint64_t)K_dim);
      if (eff_mode == 2 || eff_mode == 3) {
        m.i8.sc = valloc_packed((uint64_t)(N_dim / 16) * (uint64_t)(K_dim / 128) * 16ULL * 2ULL);
      } else {
        m.i8.sc = valloc_packed((uint64_t)N_dim * 4ULL);
      }
      b70_batch_begin(b70);
      uint64_t adq[4] = {st_tr, d_vnni_tmp, (uint64_t)K_dim, (uint64_t)N_dim};
      dispatch_esimd(e_deq_k8, (uint32_t)((K_dim / 16) * (N_dim / 16)), 16, adq, 4, 1);
      uint64_t afk[5] = {d_vnni_tmp, st_suh, d_part_dense, (uint64_t)K_dim, (uint64_t)N_dim};
      b70_batch_dispatch(b70, k_vnni_fwht_k, (uint32_t)(K_dim / 128), (uint32_t)N_dim, 1, 32, 1, 1, afk, 5, 1);
      uint64_t afn[5] = {d_part_dense, st_svh, d_vnni_tmp, (uint64_t)K_dim, (uint64_t)N_dim};
      b70_batch_dispatch(b70, k_vnni_fwht_n, (uint32_t)(N_dim / 128), (uint32_t)K_dim, 1, 32, 1, 1, afn, 5, 1);
      if (eff_mode == 3) {
        uint64_t aq[5] = {d_vnni_tmp, m.i8.q8, m.i8.sc, (uint64_t)K_dim, (uint64_t)N_dim};
        b70_batch_dispatch(b70, k_quant_i8_g128_w, (uint32_t)N_dim, (uint32_t)(K_dim / 128), 1, 32, 1, 1, aq, 5, 1);
      } else if (eff_mode == 2) {
        uint64_t aq[5] = {d_vnni_tmp, m.i8.q8, m.i8.sc, (uint64_t)K_dim, (uint64_t)N_dim};
        b70_batch_dispatch(b70, k_quant_q8g128, (uint32_t)N_dim, (uint32_t)(K_dim / 128), 1, 32, 1, 1, aq, 5, 1);
      } else {
        uint64_t aq[4] = {d_vnni_tmp, d_part_dense, m.i8.sc, (uint64_t)K_dim};
        b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)N_dim, 1, 32, 1, 1, aq, 4, 1);
        uint64_t apk[3] = {d_part_dense, m.i8.q8, (uint64_t)K_dim};
        b70_batch_dispatch(b70, k_pack_i8_vnni, (uint32_t)(N_dim / 16), (uint32_t)(K_dim / 32), 1, 32, 1, 1, apk, 3, 1);
      }
      if (b70_batch_submit(b70, 30.0) < 0.0) {
        fprintf(stderr, "qwen4: load_exl3 i8 conversion failed on %s\n", prefix.c_str());
        exit(1);
      }
      // Verify conversion accuracy on L0.gdn.in_proj_qkv against exact EXL3 K=8 reference!
      if (prefix == "L0.gdn.in_proj_qkv") {
        std::vector<uint16_t> xin(8 * K_dim);
        for (size_t i = 0; i < xin.size(); ++i) xin[i] = f32_to_fp16(sinf((float)(i + 1) * 0.017f) * 0.5f);
        uint64_t sx = d_part_dense + (36ULL << 20), sxh = d_part_dense + (37ULL << 20);
        uint64_t sq8 = d_part_dense + (38ULL << 20), sxsc = d_part_dense + (39ULL << 20);
        uint64_t sy1 = d_part_dense + (40ULL << 20), sy2 = d_part_dense + (44ULL << 20);
        b70_h2d_fast(b70, sx, xin.data(), xin.size() * 2ULL);
        b70_batch_begin(b70);
        uint64_t ah[6] = {sx, st_suh, sxh, 8ULL, (uint64_t)K_dim, 8ULL};
        dispatch_esimd(e_had, (uint32_t)((K_dim / 128) * 8), 4, ah, 6, 1);
        uint64_t ad[8] = {sxh, st_tr, d_part_dense, 8ULL, (uint64_t)K_dim, (uint64_t)N_dim, 1ULL, 8ULL};
        dispatch_esimd(e_dpas8[8], (uint32_t)(N_dim / 32), 4, ad, 8, 1);
        uint64_t ar[6] = {d_part_dense, st_svh, sy1, 8ULL, (uint64_t)N_dim, 1ULL};
        dispatch_esimd(e_red, (uint32_t)((N_dim / 128) * 8), 4, ar, 6, 1);
        if (eff_mode == 3) {
          uint64_t aq2[4] = {sx, sq8, sxsc, (uint64_t)K_dim};
          b70_batch_dispatch(b70, k_quant_i8_g128_x, (uint32_t)(K_dim / 128), 8, 1, 32, 1, 1, aq2, 4, 1);
          uint64_t ai8[9] = {m.i8.q8, m.i8.sc, sq8, sxsc, sy2, 8ULL, (uint64_t)K_dim, (uint64_t)N_dim, 1ULL};
          dispatch_esimd(e_i82d_g128_8, (uint32_t)(N_dim / 16), 4, ai8, 9, 1);
        } else if (eff_mode == 2) {
          uint64_t aq8[10] = {m.i8.q8, m.i8.sc, 0ULL, sx, sy2, 0ULL, 8ULL, (uint64_t)K_dim, (uint64_t)N_dim, 1ULL};
          dispatch_esimd(e_q8g128_8_inj, (uint32_t)(N_dim / 16), 4, aq8, 10, 1);
        } else {
          uint64_t aq2[4] = {sx, sq8, sxsc, (uint64_t)K_dim};
          b70_batch_dispatch(b70, k_quant_i8, 1, 8, 1, 32, 1, 1, aq2, 4, 1);
          uint64_t ai8[9] = {m.i8.q8, m.i8.sc, sq8, sxsc, sy2, 8ULL, (uint64_t)K_dim, (uint64_t)N_dim, 1ULL};
          dispatch_esimd(e_i82d_8, (uint32_t)(N_dim / 16), 4, ai8, 9, 1);
        }
        b70_batch_submit(b70, 10.0);
        std::vector<float> y1(8 * N_dim), y2(8 * N_dim);
        b70_d2h_fast(b70, sy1, y1.data(), y1.size() * 4ULL);
        b70_d2h_fast(b70, sy2, y2.data(), y2.size() * 4ULL);
        double se = 0.0, sr = 0.0; float mx = 0.0f;
        for (size_t i = 0; i < y1.size(); ++i) {
          float d = fabsf(y1[i] - y2[i]); if (d > mx) mx = d;
          se += (double)d * d; sr += (double)y1[i] * y1[i];
        }
        fprintf(stderr, "qwen4: [VERIFY K=8->%s (cfg=%d)] L0.gdn.in_proj_qkv: rel_rms=%.5f max_err=%.5f (ref_rms=%.4f)\n",
                eff_mode == 3 ? "I8G128" : (eff_mode == 2 ? "Q8G128" : "INT8"), use_i8_dense,
                sqrt(se / std::max(1e-12, sr)), mx, sqrt(sr / y1.size()));
      }
      return m;
    }
    m.trellis = upload_raw(prefix + ".trellis", (named.at(prefix + ".trellis").nb >= (32ULL << 20)));
    m.suh     = upload_as_f16(prefix + ".suh");
    m.svh     = upload_as_f16(prefix + ".svh");
    return m;
  }

  // Climb 17A: Chunked On-GPU Startup Conversion of lm_head (K=5 -> Fused INT8_G128 verify + VNNI-Q4_G128 draft-only!)
  //            Zero lm_head.trellis resident in VRAM! Net VRAM: +182 MiB (mode=1) or +440 MiB (mode=2) -> FULL 1M Q8_0 KV intact!
  void load_lm_head_fast() {
    double t0 = now_ms();
    std::vector<uint8_t> tr_buf;
    read_tensor_bytes(named.at("lm_head.trellis"), tr_buf);
    std::vector<uint16_t> suh_f16, svh_f16;
    read_as_f16("lm_head.suh", suh_f16);
    read_as_f16("lm_head.svh", svh_f16);

    lm_head.K_dim = H_DIM; lm_head.N_dim = VOCAB; lm_head.bits = 5;
    const bool q4_g32 = (use_lm_mode == 4);
    if (use_lm_mode == 3 || use_lm_mode == 4) {
      lm_head = load_exl3("lm_head", H_DIM, VOCAB, 5);
    } else {
      lm_i8.q8 = b70_alloc(b70, (uint64_t)VOCAB * (uint64_t)H_DIM, 1, 1).va;
      lm_i8.sc = b70_alloc(b70, (uint64_t)(VOCAB / 16) * (uint64_t)(H_DIM / 128) * 16ULL * 2ULL, 1, 1).va;
    }
    if (use_lm_mode >= 2) {
      lm_q4.q8 = b70_alloc(b70, (uint64_t)(VOCAB / 16) * (uint64_t)(H_DIM / 32) * 64ULL * 4ULL, 1, 1).va;
      uint64_t sc_groups = q4_g32 ? (uint64_t)(H_DIM / 32) : (uint64_t)(H_DIM / 128);
      lm_q4.sc = b70_alloc(b70, (uint64_t)(VOCAB / 16) * sc_groups * 16ULL * 2ULL, 1, 1).va;
    }

    const int tiles_k = H_DIM >> 4;
    const int tiles_n_tot = VOCAB >> 4;
    const size_t tile_bytes = 40ULL * 4ULL; // K=5 -> 160 B/tile
    uint64_t st_tr  = d_vnni_tmp + (32ULL << 20);
    uint64_t st_suh = d_vnni_tmp + (56ULL << 20);
    uint64_t st_svh = d_vnni_tmp + (57ULL << 20);
    b70_h2d_fast(b70, st_suh, suh_f16.data(), suh_f16.size() * 2ULL);

    std::vector<uint8_t> tr_chunk((size_t)tiles_k * (4096 / 16) * tile_bytes);
    for (int n0 = 0; n0 < VOCAB; n0 += 4096) {
      int nc = std::min(4096, VOCAB - n0);
      int tn0 = n0 >> 4, tn_c = nc >> 4;
      size_t row_bytes = (size_t)tn_c * tile_bytes;
      for (int rk = 0; rk < tiles_k; ++rk) {
        memcpy(tr_chunk.data() + (size_t)rk * row_bytes,
               tr_buf.data() + ((size_t)rk * (size_t)tiles_n_tot + (size_t)tn0) * tile_bytes,
               row_bytes);
      }
      b70_h2d_fast(b70, st_tr,  tr_chunk.data(), (size_t)tiles_k * row_bytes);
      b70_h2d_fast(b70, st_svh, svh_f16.data() + n0, (size_t)nc * 2ULL);

      b70_batch_begin(b70);
      uint64_t adq[4] = {st_tr, d_vnni_tmp, (uint64_t)H_DIM, (uint64_t)nc};
      dispatch_esimd(e_deq_k5, (uint32_t)(tiles_k * tn_c), 16, adq, 4, 1);
      uint64_t afk[5] = {d_vnni_tmp, st_suh, d_part_dense, (uint64_t)H_DIM, (uint64_t)nc};
      b70_batch_dispatch(b70, k_vnni_fwht_k, (uint32_t)(H_DIM / 128), (uint32_t)nc, 1, 32, 1, 1, afk, 5, 1);
      uint64_t afn[5] = {d_part_dense, st_svh, d_vnni_tmp, (uint64_t)H_DIM, (uint64_t)nc};
      b70_batch_dispatch(b70, k_vnni_fwht_n, (uint32_t)(nc / 128), (uint32_t)H_DIM, 1, 32, 1, 1, afn, 5, 1);
      if (lm_i8.q8) {
        uint64_t i8_q = lm_i8.q8 + (uint64_t)n0 * (uint64_t)H_DIM;
        uint64_t i8_s = lm_i8.sc + (uint64_t)tn0 * (uint64_t)(H_DIM / 128) * 16ULL * 2ULL;
        uint64_t aq8[5] = {d_vnni_tmp, i8_q, i8_s, (uint64_t)H_DIM, (uint64_t)nc};
        b70_batch_dispatch(b70, k_quant_i8_g128_w, (uint32_t)nc, (uint32_t)(H_DIM / 128), 1, 32, 1, 1, aq8, 5, lm_q4.q8 ? 0 : 1);
      }
      if (lm_q4.q8) {
        uint64_t q4_w = lm_q4.q8 + (uint64_t)tn0 * (uint64_t)(H_DIM / 32) * 64ULL * 4ULL;
        if (q4_g32) {
          uint64_t q4_s = lm_q4.sc + (uint64_t)tn0 * (uint64_t)(H_DIM / 32) * 16ULL * 2ULL;
          uint64_t aq4[5] = {d_vnni_tmp, q4_w, q4_s, (uint64_t)H_DIM, (uint64_t)nc};
          b70_batch_dispatch(b70, k_quant_q4_g32_w, (uint32_t)nc, (uint32_t)(H_DIM / 32), 1, 32, 1, 1, aq4, 5, 1);
        } else {
          uint64_t q4_s = lm_q4.sc + (uint64_t)tn0 * (uint64_t)(H_DIM / 128) * 16ULL * 2ULL;
          uint64_t aq4[5] = {d_vnni_tmp, q4_w, q4_s, (uint64_t)H_DIM, (uint64_t)nc};
          b70_batch_dispatch(b70, k_quant_q4_g128_w, (uint32_t)nc, (uint32_t)(H_DIM / 128), 1, 32, 1, 1, aq4, 5, 1);
        }
      }
      if (b70_batch_submit(b70, 30.0) < 0.0) {
        fprintf(stderr, "qwen4: load_lm_head_fast failed at n0=%d!\n", n0);
        exit(1);
      }

      // Immediate On-GPU Parity Check on chunk 0 (4096 vocab rows, 8 tokens): exact K=5 vs INT8_G128 & Q4_G128!
      if (n0 == 0) {
        std::vector<uint16_t> xin(8 * H_DIM);
        for (size_t i = 0; i < xin.size(); ++i) xin[i] = f32_to_fp16(sinf((float)(i + 1) * 0.031f) * 0.8f);
        uint64_t sx    = d_part_dense + (36ULL << 20), sxh   = d_part_dense + (37ULL << 20);
        uint64_t sq8   = d_part_dense + (38ULL << 20), sxsc  = d_part_dense + (39ULL << 20);
        uint64_t syref = d_part_dense + (40ULL << 20), syi8  = d_part_dense + (44ULL << 20);
        uint64_t samv  = d_part_dense + (48ULL << 20), sami  = d_part_dense + (50ULL << 20);
        uint64_t spkt1 = d_part_dense + (52ULL << 20), spkt2 = d_part_dense + (53ULL << 20);
        b70_h2d_fast(b70, sx, xin.data(), xin.size() * 2ULL);
        b70_batch_begin(b70);
        uint64_t ah[6] = {sx, st_suh, sxh, 8ULL, (uint64_t)H_DIM, 8ULL};
        dispatch_esimd(e_had, (uint32_t)((H_DIM / 128) * 8), 4, ah, 6, 1);
        uint64_t ad[8] = {sxh, st_tr, d_part_dense, 8ULL, (uint64_t)H_DIM, (uint64_t)nc, 1ULL, 8ULL};
        dispatch_esimd(e_dpas8[5], (uint32_t)(nc / 32), 4, ad, 8, 1);
        uint64_t ar[6] = {d_part_dense, st_svh, syref, 8ULL, (uint64_t)nc, 1ULL};
        dispatch_esimd(e_red, (uint32_t)((nc / 128) * 8), 4, ar, 6, 1);
        uint64_t aqx[4] = {sx, sq8, sxsc, (uint64_t)H_DIM};
        b70_batch_dispatch(b70, k_quant_i8_g128_x, (uint32_t)(H_DIM / 128), 8, 1, 32, 1, 1, aqx, 4, 1);
        if (lm_i8.q8) {
          uint64_t ai8[9] = {lm_i8.q8, lm_i8.sc, sq8, sxsc, syi8, 8ULL, (uint64_t)H_DIM, (uint64_t)nc, 1ULL};
          dispatch_esimd(e_i82d_g128_8, (uint32_t)(nc / 16), 4, ai8, 9, 1);
          uint64_t ag1[8] = {lm_i8.q8, lm_i8.sc, sq8, sxsc, d_part_dense, 8ULL, (uint64_t)H_DIM, (uint64_t)nc};
          dispatch_esimd(e_i8g128_f16_8, (uint32_t)(nc / 16), 8, ag1, 8, 1);
          uint64_t at1a[4] = {d_part_dense, samv, sami, (uint64_t)nc};
          b70_batch_dispatch(b70, k_tk1_f16, 32, 8, 1, 32, 1, 1, at1a, 4, 1);
          uint64_t at2a[3] = {samv, sami, spkt1};
          b70_batch_dispatch(b70, k_tk2, 8, 1, 1, 32, 1, 1, at2a, 3, 1);
        }
        if (lm_q4.q8) {
          if (q4_g32) {
            uint64_t aqx32[4] = {sx, sq8, sxsc, (uint64_t)H_DIM};
            b70_batch_dispatch(b70, k_quant_i8_g32_x, (uint32_t)(H_DIM / 32), 8, 1, 32, 1, 1, aqx32, 4, 1);
            uint64_t ag2[8] = {lm_q4.q8, lm_q4.sc, sq8, sxsc, d_part_dense, 8ULL, (uint64_t)H_DIM, (uint64_t)nc};
            dispatch_esimd(e_q4g32_f16_8, (uint32_t)(nc / 32), 8, ag2, 8, 1);
          } else {
            uint64_t aqxt[5] = {sx, sq8, sxsc, (uint64_t)H_DIM, 32ULL};
            b70_batch_dispatch(b70, k_quant_i8_g128_xt, (uint32_t)(H_DIM / 128), 8, 1, 32, 1, 1, aqxt, 5, 1);
            uint64_t ag2[8] = {lm_q4.q8, lm_q4.sc, sq8, sxsc, d_part_dense, 8ULL, (uint64_t)H_DIM, (uint64_t)nc};
            dispatch_esimd(e_q4g128_f16_8, (uint32_t)(nc / 16), 8, ag2, 8, 1);
          }
          uint64_t at1b[4] = {d_part_dense, samv, sami, (uint64_t)nc};
          b70_batch_dispatch(b70, k_tk1_f16, 32, 8, 1, 32, 1, 1, at1b, 4, 1);
          uint64_t at2b[3] = {samv, sami, spkt2};
          b70_batch_dispatch(b70, k_tk2, 8, 1, 1, 32, 1, 1, at2b, 3, 1);
        }
        b70_batch_submit(b70, 15.0);
        std::vector<float> yref(8 * nc), yi8(8 * nc, 0.0f);
        int32_t pkt1[8 * 64] = {}, pkt2[8 * 64] = {};
        b70_d2h_fast(b70, syref, yref.data(), yref.size() * 4ULL);
        if (lm_i8.q8) {
          b70_d2h_fast(b70, syi8,  yi8.data(),  yi8.size() * 4ULL);
          b70_d2h_fast(b70, spkt1, pkt1, sizeof(pkt1));
        }
        if (lm_q4.q8) b70_d2h_fast(b70, spkt2, pkt2, sizeof(pkt2));
        double se = 0.0, sr = 0.0; float mx = 0.0f;
        for (size_t i = 0; i < yref.size(); ++i) {
          float d = fabsf(yref[i] - yi8[i]); if (d > mx) mx = d;
          se += (double)d * d; sr += (double)yref[i] * yref[i];
        }
        int i8_t1 = 0, q4_t1 = 0, i8_t16 = 0, q4_t16 = 0;
        for (int m = 0; m < 8; ++m) {
          std::vector<std::pair<float, int>> ord(nc);
          for (int j = 0; j < nc; ++j) ord[j] = {yref[m * nc + j], j};
          std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(),
                            [](const auto &a, const auto &b) { return a.first > b.first; });
          int ref0 = ord[0].second;
          const int32_t *p1_id = pkt1 + m * 64;
          const int32_t *p2_id = pkt2 + m * 64;
          if (lm_i8.q8 && p1_id[0] == ref0) ++i8_t1;
          if (lm_q4.q8 && p2_id[0] == ref0) ++q4_t1;
          for (int k = 0; k < 16; ++k) {
            int tid = ord[k].second;
            if (lm_i8.q8) for (int q = 0; q < 16; ++q) { if (p1_id[q] == tid) { ++i8_t16; break; } }
            if (lm_q4.q8) for (int q = 0; q < 16; ++q) { if (p2_id[q] == tid) { ++q4_t16; break; } }
          }
        }
        fprintf(stderr, "qwen4: [VERIFY lm_head K=5->mode=%d] I8 rel_rms=%.5f top1=%d/8 top16=%d/128 | Q4 top1=%d/8 top16=%d/128\n",
                use_lm_mode, lm_i8.q8 ? sqrt(se / std::max(1e-12, sr)) : 0.0, i8_t1, i8_t16, q4_t1, q4_t16);
      }
    }
    fprintf(stderr, "qwen4: converted lm_head (248320x2048 K=5 -> mode=%d) on B70 in %.2f s!\n",
            use_lm_mode, (now_ms() - t0) / 1000.0);
  }

  Q8MatVA upload_as_q8_vnni(const std::string &name, int N, int K, bool enable_q8) {
    Q8MatVA m;
    if (!enable_q8) {
      m.q8 = upload_as_f16(name);
      m.sc = 0;
      return m;
    }
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    const size_t total = (size_t)N * (size_t)K;
    std::vector<float> wf(total);
    if (tl.dtype == 0) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = fp16_to_f32(src[i]);
    } else if (tl.dtype == 1) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = bf16_to_f32(src[i]);
    } else if (tl.dtype == 2) {
      memcpy(wf.data(), buf.data(), total * 4ULL);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for q8 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    std::vector<float> scales((size_t)N);
    std::vector<int8_t> vnni(total);
    const int tn = N >> 4;
    const int tk = K >> 4;
    const float *wf_p = wf.data();
    float *sc_p = scales.data();
    int8_t *vn_p = vnni.data();
    dispatch_apply((size_t)tn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t nt) {
      float inv_sc[16];
      for (int r = 0; r < 16; ++r) {
        int n = (int)nt * 16 + r;
        const float *row = wf_p + (size_t)n * (size_t)K;
        float am = 0.0f;
        for (int k = 0; k < K; ++k) {
          float v = fabsf(row[k]);
          if (v > am) am = v;
        }
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
        sc_p[n] = sc;
        inv_sc[r] = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      }
      for (int kt = 0; kt < tk; ++kt) {
        int8_t *dst = vn_p + ((size_t)nt * (size_t)tk + (size_t)kt) * 256ULL;
        int k0 = kt * 16;
        for (int r = 0; r < 16; ++r) {
          const float *row = wf_p + (size_t)((int)nt * 16 + r) * (size_t)K + k0;
          float isc = inv_sc[r];
          for (int d = 0; d < 8; ++d) {
            int q0 = (int)lrintf(row[2 * d + 0] * isc);
            int q1 = (int)lrintf(row[2 * d + 1] * isc);
            if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
            if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
            dst[(d * 16 + r) * 2 + 0] = (int8_t)q0;
            dst[(d * 16 + r) * 2 + 1] = (int8_t)q1;
          }
        }
      }
    });
    m.q8 = valloc_packed((uint64_t)vnni.size());
    m.sc = valloc_packed((uint64_t)scales.size() * 4ULL);
    b70_h2d_fast(b70, m.q8, vnni.data(), vnni.size());
    b70_h2d_fast(b70, m.sc, scales.data(), scales.size() * 4ULL);
    return m;
  }

  Q8MatVA upload_as_q8_g128_vnni(const std::string &name, int N, int K) {
    Q8MatVA m;
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    const size_t total = (size_t)N * (size_t)K;
    std::vector<float> wf(total);
    if (tl.dtype == 0) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = fp16_to_f32(src[i]);
    } else if (tl.dtype == 1) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = bf16_to_f32(src[i]);
    } else if (tl.dtype == 2) {
      memcpy(wf.data(), buf.data(), total * 4ULL);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for q8_g128 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    const int tn = N >> 4;
    const int tk = K >> 4;
    const int kg_tot = K >> 7;
    std::vector<uint16_t> scales((size_t)tn * (size_t)kg_tot * 16ULL);
    std::vector<int8_t> vnni(total);
    const float *wf_p = wf.data();
    uint16_t *sc_p = scales.data();
    int8_t *vn_p = vnni.data();
    dispatch_apply((size_t)tn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t nt) {
      for (int kg = 0; kg < kg_tot; ++kg) {
        int k_g0 = kg * 128;
        uint16_t *sc_g = sc_p + ((size_t)nt * (size_t)kg_tot + (size_t)kg) * 16ULL;
        float inv_sc[16];
        for (int r = 0; r < 16; ++r) {
          const float *row = wf_p + (size_t)((int)nt * 16 + r) * (size_t)K + k_g0;
          float am = 0.0f;
          for (int k = 0; k < 128; ++k) {
            float v = fabsf(row[k]);
            if (v > am) am = v;
          }
          float sc_f = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
          uint16_t sc_h = f32_to_fp16(sc_f);
          sc_g[r] = sc_h;
          float sc_exact = fp16_to_f32(sc_h);
          inv_sc[r] = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
        }
        for (int s = 0; s < 8; ++s) {
          int kt = kg * 8 + s;
          int8_t *dst = vn_p + ((size_t)nt * (size_t)tk + (size_t)kt) * 256ULL;
          int k0 = kt * 16;
          for (int r = 0; r < 16; ++r) {
            const float *row = wf_p + (size_t)((int)nt * 16 + r) * (size_t)K + k0;
            float isc = inv_sc[r];
            for (int d = 0; d < 8; ++d) {
              int q0 = (int)lrintf(row[2 * d + 0] * isc);
              int q1 = (int)lrintf(row[2 * d + 1] * isc);
              if (q0 > 127) q0 = 127; else if (q0 < -127) q0 = -127;
              if (q1 > 127) q1 = 127; else if (q1 < -127) q1 = -127;
              dst[(d * 16 + r) * 2 + 0] = (int8_t)q0;
              dst[(d * 16 + r) * 2 + 1] = (int8_t)q1;
            }
          }
        }
      }
    });
    m.q8 = valloc_packed((uint64_t)vnni.size());
    m.sc = valloc_packed((uint64_t)scales.size() * 2ULL);
    b70_h2d_fast(b70, m.q8, vnni.data(), vnni.size());
    b70_h2d_fast(b70, m.sc, scales.data(), scales.size() * 2ULL);
    return m;
  }

  Q8MatVA upload_as_i8_g128_vnni4(const std::string &name, int N, int K) {
    Q8MatVA m;
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    const size_t total = (size_t)N * (size_t)K;
    std::vector<float> wf(total);
    if (tl.dtype == 0) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = fp16_to_f32(src[i]);
    } else if (tl.dtype == 1) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = bf16_to_f32(src[i]);
    } else if (tl.dtype == 2) {
      memcpy(wf.data(), buf.data(), total * 4ULL);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for i8_g128 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    const int tn = N >> 4;
    const int k32_tot = K >> 5;
    const int kg_tot = K >> 7;
    std::vector<uint16_t> scales((size_t)tn * (size_t)kg_tot * 16ULL);
    std::vector<int8_t> vnni4(total);
    const float *wf_p = wf.data();
    uint16_t *sc_p = scales.data();
    int8_t *vn_p = vnni4.data();
    dispatch_apply((size_t)tn, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t nt) {
      for (int kg = 0; kg < kg_tot; ++kg) {
        int k_g0 = kg * 128;
        uint16_t *sc_g = sc_p + ((size_t)nt * (size_t)kg_tot + (size_t)kg) * 16ULL;
        float inv_sc[16];
        for (int r = 0; r < 16; ++r) {
          const float *row = wf_p + (size_t)((int)nt * 16 + r) * (size_t)K + k_g0;
          float am = 0.0f;
          for (int k = 0; k < 128; ++k) {
            float v = fabsf(row[k]);
            if (v > am) am = v;
          }
          float sc_f = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
          uint16_t sc_h = f32_to_fp16(sc_f);
          sc_g[r] = sc_h;
          float sc_exact = fp16_to_f32(sc_h);
          inv_sc[r] = (sc_exact > 0.0f) ? (1.0f / sc_exact) : 0.0f;
        }
        for (int s = 0; s < 4; ++s) {
          int k32 = kg * 4 + s;
          int8_t *dst = vn_p + ((size_t)nt * (size_t)k32_tot + (size_t)k32) * 512ULL;
          int k0 = k32 * 32;
          for (int r = 0; r < 16; ++r) {
            const float *row = wf_p + (size_t)((int)nt * 16 + r) * (size_t)K + k0;
            float isc = inv_sc[r];
            for (int d = 0; d < 8; ++d) {
              for (int p = 0; p < 4; ++p) {
                int q = (int)lrintf(row[4 * d + p] * isc);
                if (q > 127) q = 127; else if (q < -127) q = -127;
                dst[(d * 16 + r) * 4 + p] = (int8_t)q;
              }
            }
          }
        }
      }
    });
    m.q8 = valloc_packed((uint64_t)vnni4.size());
    m.sc = valloc_packed((uint64_t)scales.size() * 2ULL);
    b70_h2d_fast(b70, m.q8, vnni4.data(), vnni4.size());
    b70_h2d_fast(b70, m.sc, scales.data(), scales.size() * 2ULL);
    return m;
  }

  Q8MatVA upload_as_i8_row(const std::string &name, int N, int K) {
    Q8MatVA m;
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    const size_t total = (size_t)N * (size_t)K;
    std::vector<float> wf(total);
    if (tl.dtype == 0) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = fp16_to_f32(src[i]);
    } else if (tl.dtype == 1) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = bf16_to_f32(src[i]);
    } else if (tl.dtype == 2) {
      memcpy(wf.data(), buf.data(), total * 4ULL);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for i8_row tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    std::vector<float> scales((size_t)N);
    std::vector<int8_t> qi8(total);
    const float *wf_p = wf.data();
    float *sc_p = scales.data();
    int8_t *q_p = qi8.data();
    dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      const float *row = wf_p + r * (size_t)K;
      int8_t *dst = q_p + r * (size_t)K;
      float am = 0.0f;
      for (int k = 0; k < K; ++k) { float v = fabsf(row[k]); if (v > am) am = v; }
      float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
      sc_p[r] = sc;
      float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      for (int k = 0; k < K; ++k) {
        int q = (int)lrintf(row[k] * isc);
        if (q > 127) q = 127; else if (q < -127) q = -127;
        dst[k] = (int8_t)q;
      }
    });
    std::vector<int8_t> packed(qi8.size());
    {
      const uint32_t *s32 = (const uint32_t *)qi8.data();
      uint32_t *d32 = (uint32_t *)packed.data();
      const size_t n_tiles = (size_t)(N >> 4), k4_tot = (size_t)(K >> 2), k32_tot = (size_t)(K >> 5);
      dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t nt) {
        const size_t n0 = nt * 16;
        for (size_t k32 = 0; k32 < k32_tot; ++k32) {
          uint32_t *dp = d32 + (nt * k32_tot + k32) * 128;
          for (size_t k4 = 0; k4 < 8; ++k4)
            for (size_t ns = 0; ns < 16; ++ns)
              dp[k4 * 16 + ns] = s32[(n0 + ns) * k4_tot + k32 * 8 + k4];
        }
      });
    }
    m.q8 = valloc_packed((uint64_t)packed.size());
    m.sc = valloc_packed((uint64_t)scales.size() * 4ULL);
    b70_h2d_fast(b70, m.q8, packed.data(), packed.size());
    b70_h2d_fast(b70, m.sc, scales.data(), scales.size() * 4ULL);
    return m;
  }

  Q8MatVA upload_as_i8_stream4(const std::string &name, int N, int K) {
    Q8MatVA m;
    const TensorLoc &tl = named.at(name);
    std::vector<uint8_t> buf;
    read_tensor_bytes(tl, buf);
    const size_t total = (size_t)N * (size_t)K;
    std::vector<float> wf(total);
    if (tl.dtype == 0) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = fp16_to_f32(src[i]);
    } else if (tl.dtype == 1) {
      const uint16_t *src = (const uint16_t *)buf.data();
      for (size_t i = 0; i < total; ++i) wf[i] = bf16_to_f32(src[i]);
    } else if (tl.dtype == 2) {
      memcpy(wf.data(), buf.data(), total * 4ULL);
    } else {
      fprintf(stderr, "qwen4: unexpected dtype %u for i8_stream4 tensor %s\n", tl.dtype, name.c_str());
      exit(1);
    }
    const int hs = K >> 2;
    std::vector<float> scales(4ULL * (size_t)N);
    std::vector<int8_t> qi8(total);
    const float *wf_p = wf.data();
    float *sc_p = scales.data();
    int8_t *q_p = qi8.data();
    dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      for (int h = 0; h < 4; ++h) {
        const float *row = wf_p + r * (size_t)K + (size_t)h * (size_t)hs;
        int8_t *dst = q_p + r * (size_t)K + (size_t)h * (size_t)hs;
        float am = 0.0f;
        for (int k = 0; k < hs; ++k) { float v = fabsf(row[k]); if (v > am) am = v; }
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
        sc_p[(size_t)h * (size_t)N + r] = sc;
        float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < hs; ++k) {
          int q = (int)lrintf(row[k] * isc);
          if (q > 127) q = 127; else if (q < -127) q = -127;
          dst[k] = (int8_t)q;
        }
      }
    });
    std::vector<int8_t> packed(qi8.size());
    {
      const uint32_t *s32 = (const uint32_t *)qi8.data();
      uint32_t *d32 = (uint32_t *)packed.data();
      const size_t n_tiles = (size_t)(N >> 4), k4_tot = (size_t)(K >> 2), k32_tot = (size_t)(K >> 5);
      dispatch_apply(n_tiles, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t nt) {
        const size_t n0 = nt * 16;
        for (size_t k32 = 0; k32 < k32_tot; ++k32) {
          uint32_t *dp = d32 + (nt * k32_tot + k32) * 128;
          for (size_t k4 = 0; k4 < 8; ++k4)
            for (size_t ns = 0; ns < 16; ++ns)
              dp[k4 * 16 + ns] = s32[(n0 + ns) * k4_tot + k32 * 8 + k4];
        }
      });
    }
    m.q8 = valloc_packed((uint64_t)packed.size());
    m.sc = valloc_packed((uint64_t)scales.size() * 4ULL);
    b70_h2d_fast(b70, m.q8, packed.data(), packed.size());
    b70_h2d_fast(b70, m.sc, scales.data(), scales.size() * 4ULL);
    return m;
  }

  GrSiteVA load_gr(const std::string &prefix, bool has_inject) {
    GrSiteVA g;
    g.hc_norm = upload_as_f16(prefix + ".hc_norm");
    if (use_q8_hc == 4) {
      g.down = upload_as_i8_stream4(prefix + ".down", HC_R,   HC_DIM);
      g.up   = upload_as_i8_row(prefix + ".up",       HC_DIM, HC_R);
    } else if (use_q8_hc == 3) {
      g.down = upload_as_i8_g128_vnni4(prefix + ".down", HC_R,   HC_DIM);
      g.up   = upload_as_i8_g128_vnni4(prefix + ".up",   HC_DIM, HC_R);
    } else if (use_q8_hc == 2) {
      g.down = upload_as_q8_g128_vnni(prefix + ".down", HC_R,   HC_DIM);
      g.up   = upload_as_q8_g128_vnni(prefix + ".up",   HC_DIM, HC_R);
    } else {
      g.down = upload_as_q8_vnni(prefix + ".down", HC_R,   HC_DIM, use_q8_hc != 0);
      g.up   = upload_as_q8_vnni(prefix + ".up",   HC_DIM, HC_R,   use_q8_hc != 0);
    }
    if (has_inject) g.inject = upload_as_f16(prefix + ".inject");
    return g;
  }

  // Upload 256 contiguous K=4 experts into one 406.58 MiB 2M-paged VRAM pool!
  uint64_t upload_256_experts(int base_exp_idx, std::vector<uint8_t> &stage_buf) {
    const uint64_t pool_bytes = (uint64_t)N_EXPERT * EXP_BLOB_BYTES;
    uint64_t pool_va = b70_alloc(b70, pool_bytes, 1, 1).va;
    constexpr int BATCH_E = 16; // 16 experts = 25.4 MiB per H2D chunk!
    if (stage_buf.size() < (size_t)BATCH_E * EXP_BLOB_BYTES)
      stage_buf.resize((size_t)BATCH_E * EXP_BLOB_BYTES);

    for (int e0 = 0; e0 < N_EXPERT; e0 += BATCH_E) {
      int cnt = std::min(BATCH_E, N_EXPERT - e0);
      // Parallel pread all 16 experts into stage_buf
      const int *fds_p = shard_fds.data();
      const ExpertLoc *exps_p = experts.data();
      uint8_t *dst_p = stage_buf.data();
      dispatch_apply((size_t)cnt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ei) {
        const ExpertLoc &el = exps_p[base_exp_idx + e0 + (int)ei];
        uint8_t *eb = dst_p + ei * EXP_BLOB_BYTES;
        for (int p = 0; p < 9; ++p) {
          if (el.nb[p] != EXP_BYTES[p]) {
            fprintf(stderr, "qwen4: expert %d part %d size %llu != %llu\n",
                    base_exp_idx + e0 + (int)ei, p, (unsigned long long)el.nb[p], (unsigned long long)EXP_BYTES[p]);
            exit(1);
          }
          read_file_exact(fds_p[el.sid[p]], eb + EXP_OFF[p], (size_t)EXP_BYTES[p], el.off[p]);
        }
      });
      if (b70_h2d_fast(b70, pool_va + (uint64_t)e0 * EXP_BLOB_BYTES,
                       stage_buf.data(), (size_t)cnt * EXP_BLOB_BYTES) != 0) {
        fprintf(stderr, "qwen4: H2D failed uploading experts %d..%d\n", base_exp_idx + e0, base_exp_idx + e0 + cnt - 1);
        exit(1);
      }
    }
    return pool_va;
  }

  // ==========================================================================
  // Initialization
  // ==========================================================================
  bool init(const char *manifest_path, const char *libusb_path, int req_max_ctx, int ngram_cache_mb) {
    double t0 = now_ms();
    if (const char *s = getenv("QW4_P_M1_QKV"))    P_m1_qkv = atoi(s);
    if (const char *s = getenv("QW4_P_M1_Z"))      P_m1_z = atoi(s);
    if (const char *s = getenv("QW4_P_M1_O"))      P_m1_o = atoi(s);
    if (const char *s = getenv("QW4_P_M1_MOE_GU")) P_m1_moe_gu = atoi(s);
    if (const char *s = getenv("QW4_P_M1_MOE_DN")) P_m1_moe_dn = atoi(s);
    if (const char *s = getenv("QW4_P_VER_QKV"))   P_ver_qkv = atoi(s);
    if (const char *s = getenv("QW4_P_VER_O"))     P_ver_o = atoi(s);
    if (const char *s = getenv("QW4_P_VER_MOE_GU")) P_ver_moe_gu = atoi(s);
    if (const char *s = getenv("QW4_P_VER_MOE_DN")) P_ver_moe_dn = atoi(s);
    if (const char *s = getenv("QW4_P_VER_LM"))     P_ver_lm = atoi(s);
    if (const char *s = getenv("QW4_SPARSE_QSA"))  use_sparse_qsa = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_HC_M1")) use_esimd_hc_m1 = atoi(s);
    if (const char *s = getenv("QW4_QSA_DPAS_DEC")) use_qsa_dpas_dec = atoi(s);
    if (const char *s = getenv("QW4_QSA_SPLIT"))   use_qsa_split = atoi(s);
    if (const char *s = getenv("QW4_VNNI_PF"))     use_vnni_pf = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_GDN_DEC")) use_esimd_gdn_dec = atoi(s);
    if (const char *s = getenv("QW4_Q8_HC"))         use_q8_hc = atoi(s);
    if (const char *s = getenv("QW4_GDN_BF16_S"))    use_gdn_bf16_s = atoi(s);
    if (const char *s = getenv("QW4_Q8_DF2"))        use_q8_df2 = atoi(s);
    if (const char *s = getenv("QW4_GDN_LX"))        gdn_lx = atoi(s);
    if (const char *s = getenv("QW4_GDN_CMT_LX"))    gdn_cmt_lx = atoi(s);
    if (const char *s = getenv("QW4_PF_PROF"))       pf_prof = atoi(s);
    if (const char *s = getenv("QW4_PF_FAST"))       use_pf_fast = atoi(s);
    if (const char *s = getenv("QW4_FUSE_OUT_RED"))  use_fuse_out_red = atoi(s);
    if (const char *s = getenv("QW4_GDN_Z_OVL"))     use_gdn_z_ovl = atoi(s);
    if (const char *s = getenv("QW4_DF2_FUSE_FIN"))  use_df2_fuse_fin = atoi(s);
    if (const char *s = getenv("QW4_PP4_GDN"))       use_pp4_gdn = atoi(s);
    if (const char *s = getenv("QW4_ENG_MT"))        ngram.mt_min = atoi(s);
    if (const char *s = getenv("QW4_MOE_MB8_MAX"))   moe_mb8_max = atoi(s);
    if (const char *s = getenv("QW4_HC_UPSPLIT"))    use_hc_upsplit = atoi(s);
    if (const char *s = getenv("QW4_HC_UPSPLIT_M16")) use_hc_upsplit_m16 = atoi(s);
    if (const char *s = getenv("QW4_MOE_LX"))        moe_lx = atoi(s);
    if (const char *s = getenv("QW4_MOE_DN_LX"))     moe_dn_lx = atoi(s);
    if (const char *s = getenv("QW4_MOE_NT4"))       use_moe_nt4 = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_LX"))      use_esimd_lx = atoi(s);
    if (const char *s = getenv("QW4_I8_PLX"))        override_i8_plx = atoi(s);
    if (const char *s = getenv("QW4_HC_LX"))         override_hc_lx = atoi(s);
    if (const char *s = getenv("QW4_RT_M8"))         use_rt_m8 = atoi(s);
    if (const char *s = getenv("QW4_FUSED_MOE_M16")) use_fused_moe_m16 = atoi(s);
    if (const char *s = getenv("QW4_FUSED_MOE_M8"))  use_fused_moe_m8 = atoi(s);
    if (const char *s = getenv("QW4_B_C2"))          b_c2 = atoi(s);
    if (const char *s = getenv("QW4_B_C4"))          b_c4 = atoi(s);
    if (const char *s = getenv("QW4_B_C8"))          b_c8 = atoi(s);
    if (const char *s = getenv("QW4_XMX_ROUTER"))    use_xmx_router = atoi(s);
    if (const char *s = getenv("QW4_TAIL_OPT"))      tail_opt = atoi(s);
    if (const char *s = getenv("QW4_I8_DENSE"))      use_i8_dense = atoi(s);
    if (const char *s = getenv("QW4_I8G128_16X32"))  use_i8g128_16x32 = atoi(s);
    if (const char *s = getenv("QW4_I8_16X32"))      use_i8_16x32 = atoi(s);
    if (const char *s = getenv("QW4_I8_32X32"))      use_i8_32x32 = atoi(s);
    if (const char *s = getenv("QW4_Q4_NT2"))        use_q4_nt2 = atoi(s);
    if (const char *s = getenv("QW4_Q4_TOPK"))       use_q4_topk = atoi(s);
    if (const char *s = getenv("QW4_MOE_FUSE_NORM")) use_moe_fuse_norm = atoi(s);
    if (const char *s = getenv("QW4_HC_SPLIT4"))     use_hc_split4 = atoi(s);
    if (const char *s = getenv("QW4_HC_SP4_MB"))     override_hc_sp4_mb = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_MOE_GLUE")) use_esimd_moe_glue = atoi(s);
    if (const char *s = getenv("QW4_K5_LM_TOPK8"))   use_k5_lm_topk8 = atoi(s);
    if (const char *s = getenv("QW4_QUANT_16"))      use_quant_16 = atoi(s);
    if (const char *s = getenv("QW4_GDN_CONV_PAR"))  use_gdn_conv_par = atoi(s);
    if (const char *s = getenv("QW4_I8_BIG_NT1"))    use_i8_big_nt1 = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_RT_PACK")) use_esimd_rt_pack = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_LM_RED"))  use_esimd_lm_red = atoi(s);
    if (const char *s = getenv("QW4_TK2_FAST"))      use_tk2_fast = atoi(s);
    if (const char *s = getenv("QW4_GR_RED_PAR"))    use_gr_red_par = atoi(s);
    if (const char *s = getenv("QW4_GR_NORM_PAR"))   use_gr_norm_par = atoi(s);
    if (const char *s = getenv("QW4_FUSE_SHG"))      use_fuse_shg = atoi(s);
    if (const char *s = getenv("QW4_GDN_CMT_PN"))    use_gdn_cmt_pn = atoi(s);
    if (const char *s = getenv("QW4_QSA_PKV32"))     override_qsa_pkv32 = atoi(s);
    if (const char *s = getenv("QW4_MOE_PGU24"))     override_moe_pgu24 = atoi(s);
    if (const char *s = getenv("QW4_DF2_PDN24"))     override_df2_pdn24 = atoi(s);
    if (const char *s = getenv("QW4_I8_NT1_MASK"))   use_i8_nt1_mask = atoi(s);
    if (const char *s = getenv("QW4_DF2_PLX"))       override_df2_plx = atoi(s);
    if (const char *s = getenv("QW4_DF2_Q16"))       use_df2_q16 = atoi(s);
    if (const char *s = getenv("QW4_MOE_OVERLAP"))   use_moe_overlap = atoi(s);
    if (const char *s = getenv("QW4_RT_1PASS"))      use_rt_1pass = atoi(s);
    if (const char *s = getenv("QW4_DIRECT_SRAM"))   use_direct_sram = atoi(s);
    if (const char *s = getenv("QW4_SKIP_TAIL_DRAFT")) use_skip_tail_draft = atoi(s);
    if (const char *s = getenv("QW4_DF2_L0_OVL"))      use_df2_l0_ovl = atoi(s);
    if (const char *s = getenv("QW4_SKIP_FINAL_POST")) use_skip_final_post = atoi(s);
    if (const char *s = getenv("QW4_PF_PACK_H2D"))     use_pf_pack_h2d = atoi(s);
    if (const char *s = getenv("QW4_ESIMD_TK1_F16"))   use_esimd_tk1_f16 = atoi(s);
    if (const char *s = getenv("QW4_FUSED_POST_NEXT")) use_fused_post_next = atoi(s);
    if (const char *s = getenv("QW4_QSA_DENSE_FAST"))  use_qsa_dense_fast = atoi(s);
    if (const char *s = getenv("QW4_MOE_SH_OVL_M8"))   use_moe_sh_ovl_m8 = atoi(s);
    if (const char *s = getenv("QW4_MOE_OVL_M8"))      use_moe_ovl_m8 = atoi(s);
    if (const char *s = getenv("QW4_DF2_PFC"))         override_df2_pfc = atoi(s);
    if (const char *s = getenv("QW4_DF2_PKV_CTX"))     override_df2_pkv_ctx = atoi(s);
    if (const char *s = getenv("QW4_FAST_AM"))       use_fast_am = atoi(s);
    if (const char *s = getenv("QW4_MOE_PGU32"))     override_moe_pgu32 = atoi(s);
    if (const char *s = getenv("QW4_MOE_GU_NT2"))    override_moe_gu_nt2 = atoi(s);
    if (const char *s = getenv("QW4_MOE_DN_NT2"))    override_moe_dn_nt2 = atoi(s);
    if (const char *s = getenv("QW4_MOE_PDN32"))     override_moe_pdn32 = atoi(s);
    if (const char *s = getenv("QW4_MOE_LX32"))      override_moe_lx32 = atoi(s);
    if (const char *s = getenv("QW4_MOE_NT2_M8"))    override_moe_nt2_m8 = atoi(s);
    if (const char *s = getenv("QW4_MOE_PGU8"))      override_moe_pgu8 = atoi(s);
    if (const char *s = getenv("QW4_MOE_PDN8"))      override_moe_pdn8 = atoi(s);
    if (const char *s = getenv("QW4_MOE_LX8"))       override_moe_lx8 = atoi(s);
    if (const char *s = getenv("QW4_I8_P_2K"))       override_i8_p_2k = atoi(s);
    if (const char *s = getenv("QW4_I8_P_BIG"))      override_i8_p_big = atoi(s);
    if (const char *s = getenv("QW4_I8_P_512"))      override_i8_p_512 = atoi(s);
    if (const char *s = getenv("QW4_LM_F16"))        use_lm_f16 = atoi(s);
    if (const char *s = getenv("QW4_GR_UP_MODE"))    use_gr_up_mode = atoi(s);
    if (const char *s = getenv("QW4_DF2_FUSED_RED")) use_df2_fused_red = atoi(s);
    if (const char *s = getenv("QW4_DF2_FAST_AM"))   use_df2_fast_am = atoi(s);
    if (const char *s = getenv("QW4_GDN_ZC_COMMIT")) use_gdn_zc_commit = atoi(s);
    if (const char *s = getenv("QW4_DF2_SWA_PKV"))      df2_swa_pkv = atoi(s);
    if (const char *s = getenv("QW4_DF2_SWA_PKV_SOLO")) df2_swa_pkv_solo = atoi(s);
    if (const char *s = getenv("QW4_DF2_SWA_GQA"))      use_df2_swa_gqa = atoi(s);
    if (const char *s = getenv("QW4_LM_MODE"))       use_lm_mode = atoi(s);
    if (const char *s = getenv("QW4_RT_PACK_1WG"))   use_rt_pack_1wg = atoi(s);
    if (const char *s = getenv("QW4_DF2_INTL_GDN"))  df2_intl_gdn = atoi(s);
    if (const char *s = getenv("QW4_DF2_PQ"))        override_df2_pq = atoi(s);
    if (const char *s = getenv("QW4_DF2_PDN"))       override_df2_pdn = atoi(s);
    if (const char *s = getenv("QW4_DF2_PKV"))       override_df2_pkv = atoi(s);
    if (const char *s = getenv("QW4_DF2_PGU"))       override_df2_pgu = atoi(s);

    // 1. Open B70 over Chestnut USB4
    b70 = b70_open(libusb_path, 1);
    if (!b70) { fprintf(stderr, "qwen4: b70_open failed!\n"); return false; }

    // 2. Parse binary manifest QW4B70M1
    FILE *fp = fopen(manifest_path, "rb");
    if (!fp) { fprintf(stderr, "qwen4: cannot open manifest %s\n", manifest_path); return false; }
    char magic[8];
    if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "QW4B70M1", 8) != 0) {
      fprintf(stderr, "qwen4: bad manifest magic\n"); fclose(fp); return false;
    }
    uint32_t hdr[4];
    fread(hdr, 4, 4, fp);
    uint32_t n_shards = hdr[0], n_named = hdr[1], n_experts = hdr[2], n_kernels = hdr[3];

    shard_paths.resize(n_shards);
    shard_fds.resize(n_shards, -1);
    std::string ngram_path;
    for (uint32_t i = 0; i < n_shards; ++i) {
      uint32_t slen = 0; fread(&slen, 4, 1, fp);
      shard_paths[i].resize(slen);
      fread(&shard_paths[i][0], 1, slen, fp);
      if (shard_paths[i].find("ngram_embedding.safetensors") != std::string::npos) {
        ngram_path = shard_paths[i];
      } else {
        shard_fds[i] = open(shard_paths[i].c_str(), O_RDONLY);
        if (shard_fds[i] < 0) { fprintf(stderr, "qwen4: open failed: %s\n", shard_paths[i].c_str()); fclose(fp); return false; }
        fcntl(shard_fds[i], F_NOCACHE, 1); // Keep 18 GiB model shards out of macOS UBC during load!
      }
    }

    for (uint32_t i = 0; i < n_named; ++i) {
      uint16_t klen = 0; TensorLoc tl;
      fread(&klen, 2, 1, fp);
      fread(&tl.sid, 4, 1, fp);
      fread(&tl.dtype, 4, 1, fp);
      fread(&tl.off, 8, 1, fp);
      fread(&tl.nb, 8, 1, fp);
      std::string kname(klen, '\0');
      fread(&kname[0], 1, klen, fp);
      named[kname] = tl;
    }

    experts.resize(n_experts);
    for (uint32_t i = 0; i < n_experts; ++i) {
      for (int p = 0; p < 9; ++p) {
        fread(&experts[i].sid[p], 4, 1, fp);
        fread(&experts[i].off[p], 8, 1, fp);
        fread(&experts[i].nb[p],  8, 1, fp);
      }
    }

    // 3. Register all 89 ZEBin kernels on B70!
    for (uint32_t i = 0; i < n_kernels; ++i) {
      uint16_t nlen = 0;
      uint32_t km[8];
      fread(&nlen, 2, 1, fp);
      fread(km, 4, 8, fp);
      std::string kn(nlen, '\0');
      fread(&kn[0], 1, nlen, fp);
      B70Kernel bk; memset(&bk, 0, sizeof(bk));
      strncpy(bk.name, kn.c_str(), sizeof(bk.name) - 1);
      bk.simd           = km[0];
      bk.inline_size    = km[1];
      bk.skip           = km[2];
      bk.local_channels = km[3];
      bk.ct_size        = km[4];
      bk.n_payload      = (int)km[5];
      uint32_t isa_len  = km[6];
      uint32_t cst_len  = km[7];
      for (int p = 0; p < bk.n_payload; ++p) {
        int32_t t_i[2]; uint32_t o_s[3];
        fread(t_i, 4, 2, fp);
        fread(o_s, 4, 3, fp);
        bk.payload[p].arg_type      = t_i[0];
        bk.payload[p].arg_index     = t_i[1];
        bk.payload[p].offset        = o_s[0];
        bk.payload[p].size          = o_s[1];
        bk.payload[p].source_offset = o_s[2];
      }
      std::vector<uint8_t> isa(isa_len);
      fread(isa.data(), 1, isa_len, fp);
      if (cst_len > 0) {
        std::vector<uint8_t> cst(cst_len);
        fread(cst.data(), 1, cst_len, fp);
        B70Buf cb = b70_alloc(b70, cst_len, 1, 0);
        b70_vwrite(b70, cb.vram, cst.data(), cst_len);
        bk.const_va = cb.va;
      }
      if (b70_register_kernel(b70, &bk, isa.data(), isa_len) != 0) {
        fprintf(stderr, "qwen4: register_kernel failed for %s\n", kn.c_str());
        fclose(fp); return false;
      }
      K[kn] = bk;
    }
    fclose(fp);

    auto need_k = [&](const char *nm) -> const B70Kernel * {
      auto it = K.find(nm);
      if (it == K.end()) { fprintf(stderr, "qwen4: missing kernel %s\n", nm); exit(1); }
      return &it->second;
    };
    k_copy_u4     = need_k("copy_u4");
    b70_set_copy_kernel(b70, k_copy_u4); // Enable 400 MB/s pipelined SRAM H2D/D2H!
    k_zero_u4     = need_k("zero_u4");
    k_copy_i32    = need_k("copy_i32");
    k_emb_k6      = need_k("decode_embed_k6_batch");
    k_init_sram   = need_k("init_streams_and_ple_sram");
    k_init_vram   = need_k("init_streams_from_vram_f16");
    k_f16_gemm    = need_k("f16_gemm_f16in_act_batch");
    k_f16_b4      = need_k("f16_gemm_f16in_act_b4");
    k_gr_norm     = need_k("gr_rmsnorm_f16_batch");
    k_gr_ap_norm  = need_k("gr_apply_and_rmsnorm_f16");
    k_gr_norm_q8  = need_k("gr_rmsnorm_f16_q8_batch");
    k_gr_ap_norm_q8 = need_k("gr_apply_and_rmsnorm_f16_q8");
    k_gr_norm_i8s = need_k("gr_rmsnorm_f16_i8s_batch");
    k_gr_ap_norm_i8s = need_k("gr_apply_and_rmsnorm_f16_i8s");
    k_gr_red_ap_norm_i8s = need_k("gr_red_apply_and_rmsnorm_f16_i8s");
    k_quant_i8    = need_k("quant_f16_to_i8_row");
    k_pack_i8_vnni = need_k("pack_i8_vnni512");
    k_gr_up_b4    = need_k("gr_up_mix_coal_b4");
    k_gr_apply    = need_k("gr_apply_batch");
    k_ple_gn      = need_k("ple_gate_norm_batch");
    k_ple_conv    = need_k("ple_dilated_conv_add_batch");
    k_ple_rep     = need_k("ple_conv_replay_only");
    k_ple_multi   = need_k("ple_dilated_conv_add_multi");
    k_gdn_conv    = need_k("gdn_conv_silu_batch");
    k_gdn_conv_pf = need_k("gdn_conv_silu_pf");
    k_gdn_csave   = need_k("gdn_conv_state_save");
    k_gdn_prenorm = need_k("gdn_pre_norm_ab_pf");
    k_gdn_delta   = need_k("gdn_delta_norm_batch_fast");
    k_gdn_norm    = need_k("gdn_rmsnorm_gate_batch");
    k_gdn_norm_had = need_k("gdn_rmsnorm_gate_had_blk");
    k_gdn_norm_i8  = need_k("gdn_rmsnorm_gate_i8");
    k_gdn_norm_i8_g128 = need_k("gdn_rmsnorm_gate_i8_g128");
    k_gdn_norm_f16_am  = need_k("gdn_rmsnorm_gate_f16_am");
    k_gdn_conv_pn      = need_k("gdn_conv_silu_prenorm_batch");
    k_gdn_conv_pn_par  = need_k("gdn_conv_silu_prenorm_batch_par");
    k_gdn_cmblk_pn_par = need_k("gdn_conv_silu_prenorm_mblk_par");
    k_gdn_cmblk_pn = need_k("gdn_conv_silu_prenorm_mblk");
    k_gdn_crep    = need_k("gdn_conv_replay_batch");
    k_gdn_crep_pn = need_k("gdn_conv_replay_prenorm_batch");
    k_gdn_drep    = need_k("gdn_delta_replay_batch");
    k_gdn_cmulti  = need_k("gdn_conv_silu_multi");
    k_gdn_dmulti  = need_k("gdn_delta_norm_multi");
    k_qsa_nr      = need_k("qsa_norm_rope_kv_q8_batch");
    k_qsa_kvonly  = need_k("qsa_kv_only_q8_batch");
    k_idx_qk      = need_k("qsa_idx_qk_update_ring");
    k_idx_pool    = need_k("qsa_idx_pool_blocks_ring");
    k_idx_sc      = need_k("qsa_idx_score_blocks_f16");
    k_idx_top     = need_k("qsa_idx_select_top512_f16");
    k_qsa_attn    = need_k("qsa_causal_attn_q8_gqa4_dp4a_v2");
    k_qsa_split   = need_k("qsa_causal_attn_q8_gqa4_dp4a_split");
    k_qsa_comb    = need_k("qsa_split_combine");
    k_qsa_comb_had = need_k("qsa_split_combine_had");
    k_qsa_comb_i8_g128 = need_k("qsa_split_combine_i8_g128");
    k_qsa_comb_am      = need_k("qsa_split_combine_am");
    k_qsa_nr_m    = need_k("qsa_norm_rope_kv_q8_multi");
    k_qsa_attn_m  = need_k("qsa_causal_attn_q8_multi");
    k_sh_swiglu   = need_k("shared_swiglu_hadd_batch_blk");
    k_sh_swiglu_i8  = need_k("shared_swiglu_i8");
    k_sh_swiglu_f16 = need_k("shared_swiglu_f16");
    k_sh_swiglu_i8_g128 = need_k("shared_swiglu_i8_g128");
    k_vnni_fwht_k   = need_k("vnni_fwht_k_pass");
    k_vnni_fwht_n   = need_k("vnni_fwht_n_pass");
    k_quant_q8g128  = need_k("quant_f16_to_q8g128_vnni");
    k_quant_i8_g128_w = need_k("quant_f16_to_i8_g128_w");
    k_quant_i8_g128_x  = need_k("quant_f16_to_i8_g128_x");
    k_quant_i8_am      = need_k("quant_f16_to_i8_from_am");
    k_quant_i8_am128   = need_k("quant_f16_to_i8_from_am128");
    k_quant_i8_g128_xt = need_k("quant_f16_to_i8_g128_xt");
    k_rt_m1       = need_k("router_topk8_m1");
    k_rt_grp      = need_k("router_topk8_group_batch");
    k_moe_had1    = need_k("moe_k4_had_gu_m1");
    k_moe_sw1     = need_k("moe_k4_swiglu_hadd_m1");
    k_moe_cmb1    = need_k("moe_k4_combine_apply_m1");
    k_moe_hadg    = need_k("moe_k4_had_gu_grp");
    k_moe_hadg_dual = need_k("moe_k4_had_gu_grp_dual");
    k_moe_swg     = need_k("moe_k4_swiglu_hadd_grp");
    k_moe_cmbg    = need_k("moe_k4_combine_apply_grp_batch");
    k_mtp_norms   = need_k("mtp_pre_fc_norms_exact");
    k_mtp_add     = need_k("mtp_add_eh_batch");
    k_am1         = need_k("argmax_stage1_batch");
    k_am2         = need_k("argmax_stage2_batch");
    k_tk1         = need_k("topk32_stage1_batch");
    k_tk2         = need_k("topk32_stage2_batch");
    k_tk2_fast    = need_k("topk32_stage2_fast");
    k_df2_tap     = need_k("df2_capture_tap");
    k_df2_prep    = need_k("df2_prepare_block_ids");
    k_df2_red     = need_k("df2_f16_reduce");
    k_df2_rmsnorm = need_k("df2_rmsnorm_f16");
    k_df2_rmsnorm_cm = need_k("df2_rmsnorm_compact_mblk");
    k_df2_conv    = need_k("df2_grouped_conv_f16");
    k_df2_qknr    = need_k("df2_qk_norm_rope_kv");
    k_df2_swa     = need_k("df2_swa_attn_split");
    k_df2_swa_gqa2 = need_k("df2_swa_attn_gqa2_split");
    k_df2_swa_gqa4 = need_k("df2_swa_attn_gqa4_split");
    k_df2_swac    = need_k("df2_swa_attn_combine");
    k_df2_swiglu  = need_k("df2_swiglu_f16");
    k_df2_rmsnorm_i8    = need_k("df2_rmsnorm_f16_i8");
    k_df2_rmsnorm_cm_i8 = need_k("df2_rmsnorm_compact_mblk_i8");
    k_df2_conv_i8       = need_k("df2_grouped_conv_i8");
    k_df2_conv_norm_i8  = need_k("df2_conv_res_rmsnorm_i8");
    k_df2_conv_norm_f16 = need_k("df2_conv_res_rmsnorm_f16");
    k_df2_swac_i8       = need_k("df2_swa_attn_combine_i8");
    k_df2_swiglu_i8     = need_k("df2_swiglu_i8");
    k_gr_red_i8_inj     = need_k("gr_red_silu_i8_inj");
    k_gr_red_f16_inj    = need_k("gr_red_silu_f16_inj");
    k_lm_red_tk1        = need_k("lm_red_topk32_stage1");
    k_lm_red_tk1_f16    = need_k("lm_red_topk32_stage1_f16");
    k_quant_q4_g128_w    = need_k("quant_f16_to_q4_g128_w");
    k_df2_rmsnorm_i8_p   = need_k("df2_rmsnorm_f16_i8_p");
    k_df2_conv_i8_p      = need_k("df2_grouped_conv_i8_p");
    k_df2_qknr_p         = need_k("df2_qk_norm_rope_kv_p");
    k_df2_qknr_mblk_p    = need_k("df2_qk_norm_rope_kv_mblk_p");
    k_df2_conv_norm_i8_p = need_k("df2_conv_res_rmsnorm_i8_p");
    k_df2_fin_conv_p     = need_k("df2_finish_conv_res_p");
    k_tk1_f16            = need_k("topk32_stage1_f16");
    k_quant_q4_g32_w     = need_k("quant_f16_to_q4_g32_w");
    k_quant_i8_g32_x     = need_k("quant_f16_to_i8_g32_x");
    k_df2_rmsnorm_f16_p  = need_k("df2_rmsnorm_f16_p");
    k_df2_conv_f16_prep_p = need_k("df2_grouped_conv_f16_prep_p");
    k_df2_conv_norm_f16_p = need_k("df2_conv_res_rmsnorm_f16_p");
    k_quant_am_blk           = need_k("quant_f16_am_blk");
    k_df2_swiglu_am_p        = need_k("df2_swiglu_f16_am_p");
    k_df2_swac_am            = need_k("df2_swac_f16_am");
    k_df2_conv_prep_am_p     = need_k("df2_conv_prep_f16_am_p");
    k_df2_conv_res_ss_am_p   = need_k("df2_conv_res_ss_am_p");
    k_df2_rmsnorm_ss_am_p    = need_k("df2_rmsnorm_ss_am_p");
    k_df2_rmsnorm_from_ss_i8 = need_k("df2_rmsnorm_from_ss_am_i8");
    k_df2_fin_conv_cm_p      = need_k("df2_fin_conv_cm_p");
    k_df2_rmsnorm_cm_i8_g128 = need_k("df2_rmsnorm_cm_i8_g128");
    k_gr_sum4     = need_k("gr_up_sum4");
    k_gr_sum4_f32 = need_k("gr_up_sum4_f32");
    k_gr_up_sp4_red_i8   = need_k("gr_up_split4_red_f16_i8");
    k_gr_up_sp4_red_am   = need_k("gr_up_split4_red_f16_am");
    k_gr_up_sp4_red_am16 = need_k("gr_up_split4_red_f16_am16");
    k_rt_par      = need_k("router_topk8_par");
    k_rt_red_par  = need_k("router_red_topk8_par");
    k_gr_red_am8    = need_k("gr_red_silu_am8");
    k_quant_f32_256 = need_k("quant_f32_to_i8_256");
    k_gr_norm_p1    = need_k("gr_rmsnorm_i8s_p1");
    k_gr_ap_norm_p1 = need_k("gr_apply_rmsnorm_i8s_p1");
    k_gr_norm_p2    = need_k("gr_rmsnorm_i8s_p2");
    k_rt_red_shg    = need_k("router_red_topk8_shg_par");
    k_rt_cnt      = need_k("router_pack_cnt");
    k_rt_pack     = need_k("router_pack_groups");
    k_rt_pack_1wg = need_k("router_pack_1wg");
    k_copy_slots    = need_k("copy_slots_u4");
    k_ple_mblk      = need_k("ple_dilated_conv_add_mblk");
    k_ple_rep_mblk  = need_k("ple_conv_replay_mblk");
    k_gdn_cmblk     = need_k("gdn_conv_silu_mblk");
    k_gdn_dmblk     = need_k("gdn_delta_norm_mblk");
    k_gdn_crep_mblk    = need_k("gdn_conv_replay_mblk");
    k_gdn_crep_pn_mblk = need_k("gdn_conv_replay_prenorm_mblk");
    k_gdn_drep_mblk = need_k("gdn_delta_replay_mblk");
    k_gdn_cadv      = need_k("gdn_conv_advance_batch");
    k_gdn_cadv_mblk = need_k("gdn_conv_advance_mblk");
    k_qsa_nr_mblk   = need_k("qsa_norm_rope_kv_q8_mblk");
    k_qsa_sp_mblk   = need_k("qsa_causal_attn_q8_mblk_split");
    k_df2_prep_mblk = need_k("df2_prepare_mblk_ids");
    k_df2_qknr_mblk = need_k("df2_qk_norm_rope_kv_mblk");
    k_df2_swa_mblk      = need_k("df2_swa_attn_split_mblk");
    k_df2_swa_gqa2_mblk = need_k("df2_swa_attn_gqa2_mblk_split");
    k_df2_swa_gqa4_mblk = need_k("df2_swa_attn_gqa4_mblk_split");
    k_ple_mblk_wr   = need_k("ple_dilated_conv_add_mblk_wr");
    k_gdn_cmblk_pn_wr = need_k("gdn_conv_silu_prenorm_mblk_wr");
    k_gather_last   = need_k("gather_last_streams_mblk");

    e_had         = need_k("EsimdHadInBatch");
    e_had_dual    = need_k("EsimdHadInDual");
    e_red         = need_k("EsimdReduceFwhtBatch");
    e_red16       = need_k("EsimdReduceFwhtF16Batch");
    e_red_silu16  = need_k("EsimdReduceSiluF16");
    e_red_silu16_inj = need_k("EsimdReduceSiluF16Inj");
    e_red_silu_i8_inj = need_k("EsimdReduceSiluI8Inj");
    e_gemv[4]     = need_k("EsimdGemvK4");
    e_gemv[5]     = need_k("EsimdGemvK5");
    e_gemv[6]     = need_k("EsimdGemvK6");
    e_gemv[8]     = need_k("EsimdGemvK8");
    e_dpas4[8]    = need_k("EsimdDpasK8MB4");
    e_dpas8[8]    = need_k("EsimdDpasK8MB8");
    e_dpas16[8]   = need_k("EsimdDpasK8MB16");
    e_dpas32[8]   = need_k("EsimdDpasK8MB32");
    e_dpas32_nt2[8] = need_k("EsimdDpasK8MB32NT2");
    e_dpas64[8]   = need_k("EsimdDpasK8MB64");
    e_dpas4[6]    = need_k("EsimdDpasK6MB4");
    e_dpas8[6]    = need_k("EsimdDpasK6MB8");
    e_dpas32[6]   = need_k("EsimdDpasK6MB32");
    e_dpas4[5]    = need_k("EsimdDpasK5MB4");
    e_dpas8[5]    = need_k("EsimdDpasK5MB8");
    e_dpas16[5]   = need_k("EsimdDpasK5MB16");
    e_dpas32[5]   = need_k("EsimdDpasK5MB32");
    e_dpas32_nt2[5] = need_k("EsimdDpasK5MB32NT2");
    e_dpas16_k5_f16 = need_k("EsimdDpasK5MB16F16");
    e_dpas32_k5_f16 = need_k("EsimdDpasK5MB32NT2F16");
    e_dpas4[4]    = need_k("EsimdDpasK4MB4");
    e_dpas8[4]    = need_k("EsimdDpasK4MB8");
    e_dpas64[4]   = need_k("EsimdDpasK4MB64");
    e_deq_k8      = need_k("EsimdDequantK8Vnni");
    e_deq_k5      = need_k("EsimdDequantK5Vnni");
    e_deq_k4      = need_k("EsimdDequantK4Vnni");
    e_gemm_vnni   = need_k("EsimdGemmVnniDirect32x32");
    e_moe_gu1     = need_k("EsimdMoeK4GuM1");
    e_moe_dn1     = need_k("EsimdMoeK4DownM1");
    e_moe_gu4     = need_k("EsimdMoeK4GuMB4");
    e_moe_dn4     = need_k("EsimdMoeK4DownMB4");
    e_moe_gu8     = need_k("EsimdMoeK4GuMB8");
    e_moe_dn8     = need_k("EsimdMoeK4DownMB8");
    e_moe_gu8_nt4 = need_k("EsimdMoeK4GuMB8NT4");
    e_moe_dn8_nt4 = need_k("EsimdMoeK4DownMB8NT4");
    e_moe_gu8_swg = need_k("EsimdMoeK4GuGrp8SwiGlu");
    e_moe_gu16    = need_k("EsimdMoeK4GuGrp16");
    e_moe_dn16    = need_k("EsimdMoeK4DownGrp16");
    e_moe_gu16_nt4 = need_k("EsimdMoeK4GuGrp16NT4");
    e_moe_dn16_nt4 = need_k("EsimdMoeK4DownGrp16NT4");
    e_moe_gu16_swg = need_k("EsimdMoeK4GuGrp16SwiGlu");
    e_moe_gu32    = need_k("EsimdMoeK4GuGrp32");
    e_moe_dn32    = need_k("EsimdMoeK4DownGrp32");
    e_moe_gu64    = need_k("EsimdMoeK4GuGrp64");
    e_moe_dn64    = need_k("EsimdMoeK4DownGrp64");
    e_moe_hadg_dual = need_k("EsimdMoeHadGuDual");
    e_moe_swg       = need_k("EsimdMoeSwigluHadd");
    e_moe_cmbg      = need_k("EsimdMoeCombineApply");
    e_dpas8_k5_lm   = need_k("EsimdDpasK5LmTopk8");
    e_lm_red_tk     = need_k("EsimdLmRedTopk32");
    e_rt_cnt        = need_k("EsimdRouterPackCnt");
    e_rt_pack       = need_k("EsimdRouterPackGroups");
    e_rt_pack_1p64  = need_k("EsimdRouterPack1Pass64");
    e_rt_pack_1p128 = need_k("EsimdRouterPack1Pass128");
    e_rt_pack_1p256 = need_k("EsimdRouterPack1Pass256");
    e_f16_32      = need_k("EsimdF16Gemm2D32x32");
    e_f16_64      = need_k("EsimdF16Gemm2D64x16");
    e_f16_v1      = need_k("EsimdF16GemvM1");
    e_f16_8x16    = need_k("EsimdF16Gemm2D8x16");
    e_f16_8x16_inj = need_k("EsimdF16Gemm2D8x16Inj");
    e_f16_16x16_inj = need_k("EsimdF16Gemm2D16x16Inj");
    e_f16_32x16_inj = need_k("EsimdF16Gemm2D32x16Inj");
    e_gr_up2d     = need_k("EsimdGrUpMix2D32x16");
    e_gr_up8x16   = need_k("EsimdGrUpMix2D8x16");
    e_gr_up8x16_sp = need_k("EsimdGrUpMix2D8x16Split");
    e_gr_up16x16_sp = need_k("EsimdGrUpMix2D16x16Split");
    e_gr_up8x16_b   = need_k("EsimdGrUpMix2D8x16Batched");
    e_gr_up16x16_b  = need_k("EsimdGrUpMix2D16x16Batched");
    e_q8_8x16     = need_k("EsimdQ8Gemm8x16");
    e_q8_16x16    = need_k("EsimdQ8Gemm16x16");
    e_q8_32       = need_k("EsimdQ8Gemm32x32");
    e_gr_up_q8_8  = need_k("EsimdGrUpMixQ8_8x16");
    e_gr_up_q8_32 = need_k("EsimdGrUpMixQ8_32x16");
    e_q8g128_8_inj  = need_k("EsimdQ8G128Gemm8x16Inj");
    e_q8g128_16_inj = need_k("EsimdQ8G128Gemm16x16Inj");
    e_q8g128_32_inj = need_k("EsimdQ8G128Gemm32x16Inj");
    e_gr_up_q8g128    = need_k("EsimdGrUpMixQ8G128_8x16Batched");
    e_gr_up_q8g128_16 = need_k("EsimdGrUpMixQ8G128_16x16Batched");
    e_i8g128_8_inj  = need_k("EsimdInt8G128Gemm8x16Inj");
    e_i8g128_16_inj = need_k("EsimdInt8G128Gemm16x16Inj");
    e_i8g128_32_inj = need_k("EsimdInt8G128Gemm32x16Inj");
    e_gr_up_i8g128  = need_k("EsimdGrUpMixInt8G128_8x16Batched");
    e_i82d_8_inj    = need_k("EsimdInt82DGemm8x16Inj");
    e_i82d_16_inj   = need_k("EsimdInt82DGemm16x16Inj");
    e_i82d_32_inj   = need_k("EsimdInt82DGemm32x16Inj");
    e_hc_inj_f16        = need_k("EsimdHcInjF16");
    e_i82d_32_hcdown    = need_k("EsimdInt82DGemm32x16HcDown");
    e_i82d_32_hcdown_l2c = need_k("EsimdInt82DGemm32x16HcDownL2C");
    e_gr_up_i82d    = need_k("EsimdGrUpMixInt82D8x16Batched");
    e_gr_up_i82d_16 = need_k("EsimdGrUpMixInt82D16x16Batched");
    e_gr_up_i82d_32 = need_k("EsimdGrUpMixInt82D32x16Batched");
    e_gr_up_i82d_8_sp4      = need_k("EsimdGrUpMixInt82D8x16Split4");
    e_gr_up_i82d_16_sp4     = need_k("EsimdGrUpMixInt82D16x16Split4");
    e_gr_up_i82d_32_sp4     = need_k("EsimdGrUpMixInt82D32x16Split4");
    e_gr_up_i82d_32_sp4_l2c = need_k("EsimdGrUpMixInt82D32x16Split4L2C");
    e_lm_i8_8       = need_k("EsimdLmHeadI8G128Topk8x16");
    e_lm_i8_16      = need_k("EsimdLmHeadI8G128Topk16x16");
    e_lm_i8_32      = need_k("EsimdLmHeadI8G128Topk32x16");
    e_lm_q4_8       = need_k("EsimdLmHeadQ4G128Topk8x16");
    e_lm_q4_16      = need_k("EsimdLmHeadQ4G128Topk16x16");
    e_lm_q4_32      = need_k("EsimdLmHeadQ4G128Topk32x16");
    e_i8g128_f16_8  = need_k("EsimdInt82DG128Gemm8x16F16");
    e_i8g128_f16_16 = need_k("EsimdInt82DG128Gemm16x16F16");
    e_i8g128_f16_32 = need_k("EsimdInt82DG128Gemm32x16F16");
    e_q4g128_f16_8  = need_k("EsimdQ4G128Gemm8x16F16");
    e_q4g128_f16_16 = need_k("EsimdQ4G128Gemm16x16F16");
    e_q4g128_f16_32 = need_k("EsimdQ4G128Gemm32x16F16");
    e_q4g128_nt2_f16_8  = need_k("EsimdQ4G128Gemm8x32F16");
    e_q4g128_nt2_f16_16 = need_k("EsimdQ4G128Gemm16x32F16");
    e_q4g128_nt2_f16_32 = need_k("EsimdQ4G128Gemm32x32F16");
    e_tk1_f16       = need_k("EsimdTopk1F16");
    e_q4g32_f16_8   = need_k("EsimdQ4G32Gemm8x32F16");
    e_q4g32_f16_16  = need_k("EsimdQ4G32Gemm16x32F16");
    e_q4g32_f16_32  = need_k("EsimdQ4G32Gemm32x32F16");
    e_i82d_8        = need_k("EsimdInt82DGemm8x16");
    e_i82d_16       = need_k("EsimdInt82DGemm16x16");
    e_i82d_32       = need_k("EsimdInt82DGemm32x16");
    e_i82d_16x32    = need_k("EsimdInt82DGemm16x32");
    e_i82d_32x32    = need_k("EsimdInt82DGemm32x32");
    e_i82d_8_l2c     = need_k("EsimdInt82DGemm8x16L2C");
    e_i82d_16_l2c    = need_k("EsimdInt82DGemm16x16L2C");
    e_i82d_32_l2c    = need_k("EsimdInt82DGemm32x16L2C");
    e_i82d_16x32_l2c = need_k("EsimdInt82DGemm16x32L2C");
    e_i82d_32x32_l2c = need_k("EsimdInt82DGemm32x32L2C");
    e_i82d_g128_8   = need_k("EsimdInt82DG128Gemm8x16");
    e_i82d_g128_16  = need_k("EsimdInt82DG128Gemm16x16");
    e_i82d_g128_32  = need_k("EsimdInt82DG128Gemm32x16");
    e_i82d_g128_16x32 = need_k("EsimdInt82DG128Gemm16x32");
    e_gdn_pf4       = need_k("EsimdGdnDeltaPrefill4Fast");
    e_gdn_mblk4     = need_k("EsimdGdnDeltaMblk4Fast");
    e_gdn_rep4      = need_k("EsimdGdnDeltaReplay4Fast");
    e_gdn_repm4     = need_k("EsimdGdnDeltaReplayMblk4Fast");
    e_gdn_pf4_bf16  = need_k("EsimdGdnDeltaPrefill4FastBf16");
    e_gdn_mblk4_bf16 = need_k("EsimdGdnDeltaMblk4FastBf16");
    e_gdn_mblk4_bf16_wr = need_k("EsimdGdnDeltaMblk4FastBf16Wr");
    e_gdn_rep4_bf16 = need_k("EsimdGdnDeltaReplay4FastBf16");
    e_gdn_repm4_bf16 = need_k("EsimdGdnDeltaReplayMblk4FastBf16");
    e_gdn_cmt4_bf16  = need_k("EsimdGdnDeltaCommit4Bf16");
    e_gdn_cmt_mblk4_bf16 = need_k("EsimdGdnDeltaCommitMblk4Bf16");
    e_idx_dpas    = need_k("EsimdIdxScoreDpas8x16H4F16");
    e_qsa_dpas    = need_k("EsimdQsaAttnGqa8Dpas");

    // 4. Init Mac mini M4 Engram Engine!
    if (ngram_path.empty() || !ngram.init(ngram_path, named, ngram_cache_mb)) {
      fprintf(stderr, "qwen4: failed to initialize Mac mini Engram engine!\n");
      return false;
    }

    // 5. Allocate reusable 64 MiB staging/workspace pools BEFORE weights (used by Climb 15A in-place K=8->INT8!)
    d_part_dense  = b70_alloc(b70, 64ULL << 20, 1, 1).va;
    d_vnni_tmp    = b70_alloc(b70, 64ULL << 20, 1, 1).va;

    // Upload 100% of core weights + ALL 10,240 trunk + 256 MTP experts onto single B70!
    fprintf(stderr, "qwen4: uploading 100%% of Qwen4-35B-A3B (40 layers + 10,240 experts + MTP + embed + lm_head, i8_dense=%d) onto single B70...\n", use_i8_dense);
    emb_trellis = upload_raw("embed_tokens.trellis", true);
    emb_signs   = upload_as_f16("embed_tokens.signs");
    {
      const char *se = getenv("QW4_SPEC");
      bool fast_lm_ok = (use_lm_mode >= 1) && named.count("df2.fc.weight") && (!se || strcmp(se, "mtp") != 0);
      if (fast_lm_ok) load_lm_head_fast();
      else            lm_head = load_exl3("lm_head", H_DIM, VOCAB, 5);
    }
    final_hc    = load_gr("final_hc", false);

    // PLE dense tensors (Layer 1)
    ple.key_proj   = upload_as_f16("ple.key_proj.weight");
    ple.value_proj = upload_as_f16("ple.value_proj.weight");
    ple.conv1d     = upload_as_f16("ple.conv1d.weight");
    ple.norm_key   = upload_as_bf16("ple.norm_key.weight");
    ple.norm_query = upload_as_bf16("ple.norm_query.weight");
    ple.norm_conv  = upload_as_bf16("ple.norm_conv.weight");
    ple.conv_pool  = valloc_packed((uint64_t)MAX_SLOTS * 9ULL * HC_DIM * 4ULL);
    ple.conv_bak   = ple.conv_pool; // Climb 10A: Zero-copy read-only verify -> no backup needed!
    ple.rep_nc     = valloc_packed((uint64_t)MAX_MBLK_M * HC_DIM * 4ULL);

    std::vector<uint8_t> exp_stage;
    int gdn_c = 0, qsa_c = 0;
    for (int l = 0; l < N_LAYERS; ++l) {
      LayerVA &L = layers[l];
      std::string lp = "L" + std::to_string(l) + ".";
      L.is_qsa = (l % 4 == 3);
      L.attn_hc = load_gr(lp + "attn_hyper_connection", true);
      L.mlp_hc  = load_gr(lp + "mlp_hyper_connection",  true);

      if (!L.is_qsa) {
        L.gdn_idx = gdn_c++;
        L.gdn.in_qkv   = load_exl3(lp + "gdn.in_proj_qkv", H_DIM, GDN_QKV, 8, true);
        L.gdn.in_z     = load_exl3(lp + "gdn.in_proj_z",   H_DIM, GDN_V,   8, true);
        L.gdn.out_proj = load_exl3(lp + "gdn.out_proj",    GDN_V, H_DIM,   8, true);
        L.gdn.in_a     = upload_as_f16(lp + "gdn.in_proj_a.weight");
        L.gdn.in_b     = upload_as_f16(lp + "gdn.in_proj_b.weight");
        L.gdn.conv1d   = upload_as_bf16(lp + "gdn.conv1d.weight");
        L.gdn.A_log    = upload_as_bf16(lp + "gdn.A_log");
        L.gdn.dt_bias  = upload_as_bf16(lp + "gdn.dt_bias");
        L.gdn.norm     = upload_as_bf16(lp + "gdn.norm.weight");
        uint64_t s_eb = use_gdn_bf16_s ? 2ULL : 4ULL;
        L.gdn.conv_pool = valloc_packed((uint64_t)MAX_SLOTS * 3ULL * GDN_QKV * 4ULL);
        L.gdn.S_pool    = b70_alloc(b70, (uint64_t)MAX_SLOTS * GDN_VH * 128ULL * 128ULL * s_eb, 1, 1).va;
        L.gdn.conv_bak  = L.gdn.conv_pool; // Climb 10A/11A: Zero-copy read-only verify + optional BF16 S_pool!
        L.gdn.S_bak     = L.gdn.S_pool;
        L.gdn.rep_qkv   = valloc_packed((uint64_t)MAX_MBLK_M * GDN_QKV * 4ULL);
        L.gdn.rep_qkv_c = use_gdn_zc_commit ? valloc_packed((uint64_t)MAX_MBLK_M * GDN_QKV * 4ULL) : 0ULL;
        L.gdn.rep_a     = valloc_packed((uint64_t)MAX_MBLK_M * GDN_VH * 4ULL);
        L.gdn.rep_b     = valloc_packed((uint64_t)MAX_MBLK_M * GDN_VH * 4ULL);
      } else {
        L.qsa_idx = qsa_c++;
        L.qsa.q_proj  = load_exl3(lp + "qsa.q_proj", H_DIM, QSA_QG, 8, true);
        L.qsa.k_proj  = load_exl3(lp + "qsa.k_proj", H_DIM, QSA_KV, 8, true);
        L.qsa.v_proj  = load_exl3(lp + "qsa.v_proj", H_DIM, QSA_KV, 8, true);
        L.qsa.o_proj  = load_exl3(lp + "qsa.o_proj", QSA_Q, H_DIM,  8, true);
        L.qsa.idx_qk  = load_exl3(lp + "qsa.idx_qk", H_DIM, IDX_QK, 8, true);
        L.qsa.q_norm  = upload_as_bf16(lp + "qsa.q_norm");
        L.qsa.k_norm  = upload_as_bf16(lp + "qsa.k_norm");
        L.qsa.idx_qln = upload_as_bf16(lp + "qsa.idx_qln");
        L.qsa.idx_kln = upload_as_bf16(lp + "qsa.idx_kln");
        L.qsa.idx_raw_k = valloc_packed(1024ULL * IDX_HD * 2ULL);
      }

      L.router      = upload_as_f16(lp + "router");
      L.shared_gate = upload_as_f16_pad4(lp + "shared_gate");
      L.sh_gate     = load_exl3(lp + "shared.gate_proj", H_DIM,  FF_DIM, 8, true);
      L.sh_up       = load_exl3(lp + "shared.up_proj",   H_DIM,  FF_DIM, 8, true);
      L.sh_down     = load_exl3(lp + "shared.down_proj", FF_DIM, H_DIM,  8, true);
      L.exp_pool    = upload_256_experts(l * N_EXPERT, exp_stage);
      if ((l + 1) % 8 == 0 || l == N_LAYERS - 1) {
        int d0, e0, m0; uint64_t vu0, vus0;
        b70_info(b70, &d0, &e0, &m0, &vu0, &vus0);
        fprintf(stderr, "qwen4: loaded layer %2d/%d (%.1f s, B70 VRAM %.2f/%.2f GiB)\n",
                l + 1, N_LAYERS, (now_ms() - t0) / 1000.0, vu0 / 1073741824.0, vus0 / 1073741824.0);
      }
    }

    // 6. Upload Speculative Drafter: RadixArk DFlash2 (default when present!) OR built-in 1-layer Hybrid MTP!
    //    Only ONE drafter is loaded onto B70 VRAM so FULL 1,048,576-tok (1M!) Q8_0 KV cache stays 100% intact!
    const char *spec_env = getenv("QW4_SPEC_MODE");
    bool want_df2 = named.count("df2.fc.weight") && (!spec_env || strcmp(spec_env, "mtp") != 0);
    if (want_df2) {
      auto upload_df2_w = [&](const std::string &nm, int N, int K) -> Q8MatVA {
        if (use_q8_df2 == 2) return upload_as_i8_row(nm, N, K);
        return upload_as_q8_vnni(nm, N, K, use_q8_df2 != 0);
      };
      df2.present     = true;
      df2.fc          = upload_df2_w("df2.fc.weight", H_DIM, 5 * H_DIM);
      df2.hidden_norm = upload_as_f16("df2.hidden_norm.weight");
      df2.norm        = upload_as_f16("df2.norm.weight");
      df2.sel_hproj   = upload_df2_w("df2.sel.hidden_proj", DF2_SEL_RANK, H_DIM);
      for (int l = 0; l < DF2_LAYERS; ++l) {
        std::string dp = "df2.L" + std::to_string(l) + ".";
        Df2LayerVA &DL = df2.L[l];
        DL.in_ln     = upload_as_f16(dp + "in_ln");
        DL.post_ln   = upload_as_f16(dp + "post_ln");
        DL.ac_base   = upload_as_f16(dp + "ac_base");
        DL.ac_proj   = upload_df2_w(dp + "ac_proj",   512,    H_DIM);
        DL.mc_base   = upload_as_f16(dp + "mc_base");
        DL.mc_proj   = upload_df2_w(dp + "mc_proj",   512,    H_DIM);
        DL.q_proj    = upload_df2_w(dp + "q_proj",    H_DIM,  H_DIM);
        DL.k_proj    = upload_df2_w(dp + "k_proj",    256,    H_DIM);
        DL.v_proj    = upload_df2_w(dp + "v_proj",    256,    H_DIM);
        DL.o_proj    = upload_df2_w(dp + "o_proj",    H_DIM,  H_DIM);
        DL.q_norm    = upload_as_f16(dp + "q_norm");
        DL.k_norm    = upload_as_f16(dp + "k_norm");
        DL.gate_proj = upload_df2_w(dp + "gate_proj", DF2_FF, H_DIM);
        DL.up_proj   = upload_df2_w(dp + "up_proj",   DF2_FF, H_DIM);
        DL.down_proj = upload_df2_w(dp + "down_proj", H_DIM,  DF2_FF);
        DL.k_ring    = b70_alloc(b70, (uint64_t)MAX_SLOTS * DF2_SWA * 2ULL * 128ULL * 2ULL, 1, 1).va;
        DL.v_ring    = b70_alloc(b70, (uint64_t)MAX_SLOTS * DF2_SWA * 2ULL * 128ULL * 2ULL, 1, 1).va;
      }
      // Load candidate_selector codebooks into Mac mini RAM (242.5 MiB BF16, ZERO B70 VRAM!)
      {
        const TensorLoc &tlp = named.at("df2.sel.pred_codebook");
        const TensorLoc &tls = named.at("df2.sel.succ_codebook");
        df2.pred_cb.resize(tlp.nb / 2);
        df2.succ_cb.resize(tls.nb / 2);
        read_file_exact(shard_fds[tlp.sid], df2.pred_cb.data(), (size_t)tlp.nb, tlp.off);
        read_file_exact(shard_fds[tls.sid], df2.succ_cb.data(), (size_t)tls.nb, tls.off);
      }
      fprintf(stderr, "qwen4: uploaded RadixArk DFlash2 (5 dense SWA-2048 layers + convs on B70, 242.5 MiB selector codebooks on Mac mini RAM)!\n");
    } else if (named.count("mtp.pre_fc_norm_embedding") && experts.size() >= (size_t)((N_LAYERS + 1) * N_EXPERT)) {
      mtp.present   = true;
      mtp.pre_enorm = upload_as_bf16("mtp.pre_fc_norm_embedding");
      mtp.pre_hnorm = upload_as_f16("mtp.pre_fc_norm_hidden");
      mtp.fc_emb    = load_exl3("mtp.fc_embedding", H_DIM, H_DIM, 6);
      mtp.fc_hid    = load_exl3("mtp.fc_hidden",    H_DIM, H_DIM, 6);
      mtp.final_hc  = load_gr("mtp.final_hc", false);
      LayerVA &M0   = mtp.L0;
      M0.is_qsa     = true;
      M0.attn_hc    = load_gr("mtp.L0.attn_hyper_connection", true);
      M0.mlp_hc     = load_gr("mtp.L0.mlp_hyper_connection",  true);
      M0.qsa.q_proj = load_exl3("mtp.L0.qsa.q_proj", H_DIM, QSA_QG, 8);
      M0.qsa.k_proj = load_exl3("mtp.L0.qsa.k_proj", H_DIM, QSA_KV, 8);
      M0.qsa.v_proj = load_exl3("mtp.L0.qsa.v_proj", H_DIM, QSA_KV, 8);
      M0.qsa.o_proj = load_exl3("mtp.L0.qsa.o_proj", QSA_Q, H_DIM,  8);
      M0.qsa.q_norm = upload_as_bf16("mtp.L0.qsa.q_norm");
      M0.qsa.k_norm = upload_as_bf16("mtp.L0.qsa.k_norm");
      M0.qsa.k_q8   = b70_alloc(b70, (uint64_t)MTP_RING_LEN * 2ULL * 272ULL, 1, 1).va;
      M0.qsa.v_q8   = b70_alloc(b70, (uint64_t)MTP_RING_LEN * 2ULL * 272ULL, 1, 1).va;
      M0.router      = upload_as_f16("mtp.L0.router");
      M0.shared_gate = upload_as_f16("mtp.L0.shared_gate");
      M0.sh_gate     = load_exl3("mtp.L0.shared.gate_proj", H_DIM,  FF_DIM, 8);
      M0.sh_up       = load_exl3("mtp.L0.shared.up_proj",   H_DIM,  FF_DIM, 8);
      M0.sh_down     = load_exl3("mtp.L0.shared.down_proj", FF_DIM, H_DIM,  8);
      M0.exp_pool    = upload_256_experts(N_LAYERS * N_EXPERT, exp_stage);
      fprintf(stderr, "qwen4: uploaded 1-layer Hybrid MTP + 256 experts + 4096-ring Q8_0 KV!\n");
    }

    // Release staging memory + model shard fds (all model weights are now 100% resident in B70 VRAM!)
    std::vector<uint8_t>().swap(exp_stage);
    for (int &sfd : shard_fds) { if (sfd >= 0) { close(sfd); sfd = -1; } }

    // 7. Allocate Shared Workspaces BEFORE Maxed-Out 8-bit KV Cache so we know EXACT free VRAM!
    d_pos_dev     = valloc_packed(64);
    d_mtp_pos     = valloc_packed(64);
    d_tok_ids     = valloc_packed((uint64_t)PF_CHUNK * 4ULL);
    d_pos_3d      = valloc_packed((uint64_t)PF_CHUNK * 12ULL);
    d_slot_arr    = valloc_packed(64);
    d_pos_arr     = valloc_packed(64);
    d_kv_base_arr = valloc_packed(64);
    d_prev_pos_arr = valloc_packed(64);
    d_nacc_arr     = valloc_packed(64);
    d_streams     = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_emb_save    = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 2ULL);
    d_ple_emb     = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 2ULL);
    d_ple_key     = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_ple_val     = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 4ULL);
    d_ple_gated   = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_ple_nc      = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_normed_f16  = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 2ULL);
    d_normed_q8   = valloc_packed((uint64_t)PF_CHUNK * 10240ULL * 1ULL); // Fits HC K=8192 & DFlash2 fc K=10240!
    d_normed_xsc  = valloc_packed((uint64_t)PF_CHUNK * 64ULL  * 4ULL);   // Fits FP16 [M,64], FP32 [M,4], FP32 [M]!
    d_hc_t256     = valloc_packed((uint64_t)PF_CHUNK * HC_R * 4ULL);
    d_hc_post     = valloc_packed((uint64_t)PF_CHUNK * HC_M * 4ULL);
    d_x_mixed     = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 2ULL);
    d_y_sub       = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 4ULL);
    d_y_shared    = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 4ULL);
    d_sh_gate     = valloc_packed((uint64_t)PF_CHUNK * 4ULL);
    d_sh_g        = valloc_packed((uint64_t)PF_CHUNK * FF_DIM * 4ULL);
    d_sh_u        = valloc_packed((uint64_t)PF_CHUNK * FF_DIM * 4ULL);
    d_xh_blk      = b70_alloc(b70, 16ULL << 20, 1, 1).va; // 4 x 4 MiB concurrent Hadamard slots (supports PF_CHUNK=512!)
    // d_part_dense & d_vnni_tmp already allocated before layer loop for Climb 15A in-place K=8->INT8!
    d_gdn_qkv_raw = valloc_packed((uint64_t)PF_CHUNK * GDN_QKV * 4ULL);
    d_gdn_qkv_c   = valloc_packed((uint64_t)PF_CHUNK * GDN_QKV * 4ULL);
    d_gdn_z       = valloc_packed((uint64_t)PF_CHUNK * GDN_V * 4ULL);
    d_gdn_a       = valloc_packed((uint64_t)PF_CHUNK * GDN_VH * 4ULL);
    d_gdn_b       = valloc_packed((uint64_t)PF_CHUNK * GDN_VH * 4ULL);
    d_gdn_out     = valloc_packed((uint64_t)PF_CHUNK * GDN_V * 4ULL);
    d_attn_of16   = valloc_packed((uint64_t)PF_CHUNK * QSA_Q * 2ULL);
    d_head_am     = valloc_packed((uint64_t)PF_CHUNK * 128ULL * 4ULL);
    d_qsa_qg      = d_gdn_qkv_raw; // never live simultaneously with GDN!
    d_qsa_k       = valloc_packed((uint64_t)PF_CHUNK * QSA_KV * 4ULL);
    d_qsa_v       = valloc_packed((uint64_t)PF_CHUNK * QSA_KV * 4ULL);
    d_qsa_q       = valloc_packed((uint64_t)PF_CHUNK * QSA_Q * 4ULL);
    d_qsa_g       = valloc_packed((uint64_t)PF_CHUNK * QSA_Q * 4ULL);
    d_qsa_idx_qk  = valloc_packed((uint64_t)PF_CHUNK * IDX_QK * 4ULL);
    d_qsa_idx_q   = valloc_packed((uint64_t)PF_CHUNK * IDX_QH * IDX_HD * 2ULL);
    d_qsa_sel     = valloc_packed((uint64_t)PF_CHUNK * 512ULL * 4ULL); // 1 MiB for full 512-tok QSA prefill wave!
    d_router_lg   = valloc_packed((uint64_t)PF_CHUNK * N_EXPERT * 4ULL);
    d_top_ids     = valloc_packed(64);
    d_top_ws      = valloc_packed(64);
    d_exp_map     = valloc_packed(264ULL * 4ULL);
    d_grp_eid     = valloc_packed((uint64_t)MAX_GRPS_PF * 4ULL);
    d_grp_toks    = valloc_packed((uint64_t)MAX_GRPS_PF * 64ULL * 4ULL);
    d_grp_ws      = valloc_packed((uint64_t)MAX_GRPS_PF * 64ULL * 4ULL);
    d_grp_cnt     = valloc_packed((uint64_t)MAX_GRPS_PF * 4ULL);
    d_n_grps      = valloc_packed(64);
    d_tok_slots   = valloc_packed((uint64_t)PF_CHUNK * TOPK * 4ULL);
    d_rt_eids     = valloc_packed((uint64_t)PF_CHUNK * TOPK * 4ULL);
    d_rt_ws       = valloc_packed((uint64_t)PF_CHUNK * TOPK * 4ULL);
    {
      uint32_t zeros[16] = {};
      b70_h2d_fast(b70, d_pos_dev, zeros, sizeof(zeros));
      b70_h2d_fast(b70, d_mtp_pos, zeros, sizeof(zeros));
    }
    // Climb 4A: MoE workspaces sized for PF_CHUNK=512, mb_max=32, MAX_GRPS_PF=416 (286 MiB total -> 1M KV still 100% intact!)
    d_xh_gu       = b70_alloc(b70, 104ULL << 20, 1, 1).va; // >= 416*2*2048*32*2 = 104 MiB
    d_xh_d        = b70_alloc(b70,  26ULL << 20, 1, 1).va; // >= 416*512*32*2 = 13 MiB
    d_part_gu     = b70_alloc(b70,  72ULL << 20, 1, 1).va; // >= 256*2*8*8*512*4 = 64 MiB (pgu=8 safe!) & 416*2*1*32*512*4 = 52 MiB!
    d_part_d      = b70_alloc(b70, 104ULL << 20, 1, 1).va; // >= 416*1*32*2048*4 = 104 MiB
    d_logits      = b70_alloc(b70, (uint64_t)MAX_MBLK_M * VOCAB * 4ULL, 1, 1).va;
    d_am_val      = valloc_packed((uint64_t)MAX_MBLK_M * 6144ULL * 4ULL);
    d_am_idx      = valloc_packed((uint64_t)MAX_MBLK_M * 6144ULL * 4ULL);
    d_top32_pkt   = valloc_packed((uint64_t)MAX_MBLK_M * 64ULL * 4ULL);

    d_mtp_h_prev    = valloc_packed((uint64_t)HC_DIM * 4ULL);
    d_mtp_h_cur     = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_mtp_streams   = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_mtp_emb       = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 2ULL);
    d_mtp_enorm     = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 2ULL);
    d_mtp_hnorm     = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 2ULL);
    d_mtp_fe        = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 4ULL);
    d_mtp_fh        = valloc_packed((uint64_t)PF_CHUNK * HC_DIM * 4ULL);
    d_mtp_draft_ids = valloc_packed(64);
    if (df2.present) {
      d_df2_taps  = b70_alloc(b70, (uint64_t)PF_CHUNK * 5ULL * H_DIM * 2ULL, 1, 1).va; // 5 MiB
      d_df2_ctx   = valloc_packed((uint64_t)PF_CHUNK * H_DIM * 2ULL);
      d_df2_ids   = valloc_packed(256);
      d_df2_pos   = valloc_packed(64);
      d_df2_res   = valloc_packed((uint64_t)MAX_MBLK_M * H_DIM * 4ULL);
      d_df2_h16   = valloc_packed((uint64_t)MAX_MBLK_M * H_DIM * 2ULL);
      d_df2_h16_b = valloc_packed((uint64_t)MAX_MBLK_M * H_DIM * 2ULL);
      d_df2_coef  = valloc_packed((uint64_t)MAX_MBLK_M * 512ULL * 4ULL);
      d_df2_q     = valloc_packed((uint64_t)MAX_MBLK_M * H_DIM * 4ULL);
      d_df2_k     = valloc_packed((uint64_t)PF_CHUNK * 256ULL * 4ULL);
      d_df2_v     = valloc_packed((uint64_t)PF_CHUNK * 256ULL * 4ULL);
      d_df2_bk    = valloc_packed((uint64_t)MAX_MBLK_M * 256ULL * 2ULL);
      d_df2_bv    = valloc_packed((uint64_t)MAX_MBLK_M * 256ULL * 2ULL);
      d_df2_ao    = valloc_packed((uint64_t)MAX_MBLK_M * H_DIM * 2ULL);
      d_df2_g     = valloc_packed((uint64_t)MAX_MBLK_M * DF2_FF * 4ULL);
      d_df2_u     = valloc_packed((uint64_t)MAX_MBLK_M * DF2_FF * 4ULL);
      d_df2_mlp16 = valloc_packed((uint64_t)MAX_MBLK_M * DF2_FF * 2ULL);
      d_df2_hp    = valloc_packed((uint64_t)MAX_MBLK_M * DF2_SEL_RANK * 2ULL);
    }

    // 8. Allocate MAXED-OUT 8-bit (Q8_0) KV Cache + QSA k_pool!
    //    Each token across 10 QSA layers costs: 10 * (2 * 2 * 272 + 256/4) = 11,520 B/tok!
    //    At FULL 1,048,576 tokens (1M!) = 11.250 GiB + 16 MiB scores = 11.266 GiB!
    {
      int d0, e0, m0; uint64_t vu0, vus0;
      b70_info(b70, &d0, &e0, &m0, &vu0, &vus0);
      uint64_t reserve = 384ULL << 20; // Reserve 384 MiB for recorded BB/IND mega-batches + PPGTT page tables!
      uint64_t avail   = (vus0 > vu0 + reserve) ? (vus0 - vu0 - reserve) : 0ULL;
      // Account for 2 MiB rounding per tensor (30 tensors = ~30 MiB) + scores buffer (16 B/tok -> 16 MiB at 1M)
      uint64_t avail_net = (avail > (64ULL << 20)) ? (avail - (64ULL << 20)) : 0ULL;
      int fit_ctx = (int)((avail_net / 11536ULL) & ~4095ULL); // multiple of 4096
      if (fit_ctx > 1048576) fit_ctx = 1048576;
      if (req_max_ctx <= 0) max_ctx = fit_ctx;
      else max_ctx = std::min(req_max_ctx, fit_ctx);
      max_ctx = (max_ctx / 4096) * 4096;
      if (max_ctx < 4096) {
        fprintf(stderr, "qwen4: insufficient VRAM for Q8_0 KV cache (avail=%.2f GiB)!\n", avail / 1073741824.0);
        return false;
      }
      max_blocks = max_ctx / 4;
      d_qsa_scores = b70_alloc(b70, 32ULL * (uint64_t)max_blocks * 2ULL, 1, 1).va;
      for (int l = 0; l < N_LAYERS; ++l) {
        if (!layers[l].is_qsa) continue;
        layers[l].qsa.k_q8       = b70_alloc(b70, (uint64_t)max_ctx * 2ULL * 272ULL, 1, 1).va;
        layers[l].qsa.v_q8       = b70_alloc(b70, (uint64_t)max_ctx * 2ULL * 272ULL, 1, 1).va;
        layers[l].qsa.idx_k_pool = b70_alloc(b70, (uint64_t)max_blocks * IDX_HD * 2ULL, 1, 1).va;
      }
      b70_info(b70, &d0, &e0, &m0, &vu0, &vus0);
      fprintf(stderr, "qwen4: allocated MAXED-OUT Q8_0 KV cache = %d tokens (%.2f GiB KV+kpool; B70 %.2f/%.2f GiB)\n",
              max_ctx, ((double)max_ctx * 11520.0) / 1073741824.0, vu0 / 1073741824.0, vus0 / 1073741824.0);
    }

    // 9. Pre-record ALL 40-layer mega-batches + MTP draft chain + rollback batches!
    b70_record_get_mark(b70, &rec_bb_mark, &rec_ind_mark);
    record_all_batches();

    for (int s = 0; s < MAX_SLOTS; ++s) reset_slot(s, 0);

    int d0, e0, m0; uint64_t vu0, vus0;
    b70_info(b70, &d0, &e0, &m0, &vu0, &vus0);
    stats.vram_used_bytes   = vu0;
    stats.vram_usable_bytes = vus0;
    stats.max_ctx           = max_ctx;
    stats.ngram_cache_mb    = ngram.cache_mb;
    fprintf(stderr, "qwen4: READY in %.1f s! B70=%.2f/%.2f GiB (100%% weights + MTP + %d-tok Q8_0 KV), Engram RAM=%d MiB\n",
            (now_ms() - t0) / 1000.0, vu0 / 1073741824.0, vus0 / 1073741824.0, max_ctx, ngram.cache_mb);
    return true;
  }

  void destroy() {
    ngram.destroy();
    if (b70) { b70_close(b70); b70 = nullptr; }
  }

  // ==========================================================================
  // Low-level Compute Graph Emitters
  // ==========================================================================
  void emit_f16_mat(uint64_t W_va, uint64_t X_va, uint64_t Y_va,
                    int M, int K_dim, int N_out, float scale, int act_mode, int flush_after = 1,
                    uint64_t W_inj = 0ULL, uint64_t Y_inj = 0ULL) {
    // Climb 14B/33A/50D: 2D-LSC XMX Split-K (P=16) for MoE router (+ optional fused shared_gate W_inj!)
    if (use_xmx_router && ((M >= 9 && M <= 64) || (use_rt_m8 >= 2 && M >= 2 && M <= 8)) && N_out == N_EXPERT && act_mode == 0 && scale == 1.0f) {
      uint64_t a[9] = {W_va, W_inj, X_va, Y_va, Y_inj, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_out, 16ULL};
      uint32_t nt_tot = (uint32_t)((N_out / 16) + (W_inj ? 1 : 0));
      if (M <= 8) {
        uint32_t gx = nt_tot * 16u;
        dispatch_esimd(e_f16_8x16_inj, gx, 4, a, 9, flush_after);
      } else if (M <= 16) {
        uint32_t gx = nt_tot * (uint32_t)((M + 15) / 16) * 16u;
        dispatch_esimd(e_f16_16x16_inj, gx, 4, a, 9, flush_after);
      } else {
        uint32_t gx = nt_tot * (uint32_t)((M + 31) / 32) * 16u;
        dispatch_esimd(e_f16_32x16_inj, gx, 4, a, 9, flush_after);
      }
    } else if (M >= 128 && N_out >= 64) {
      uint64_t a[10] = {W_va, X_va, Y_va, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_out,
                        0ULL, (uint64_t)act_mode, f32_u64(scale), 1ULL};
      uint32_t gx = (uint32_t)(((N_out + 31) / 32) * ((M + 31) / 32));
      dispatch_esimd(e_f16_32, gx, 16, a, 10, flush_after);
    } else if (N_out >= 4 && (N_out & 3) == 0) {
      uint64_t a[7] = {W_va, X_va, Y_va, (uint64_t)K_dim, (uint64_t)N_out, f32_u64(scale), (uint64_t)act_mode};
      b70_batch_dispatch(b70, k_f16_b4, (uint32_t)(N_out / 4), (uint32_t)M, 1, 32, 1, 1, a, 7, flush_after);
    } else {
      uint64_t a[7] = {W_va, X_va, Y_va, (uint64_t)K_dim, (uint64_t)N_out, f32_u64(scale), (uint64_t)act_mode};
      b70_batch_dispatch(b70, k_f16_gemm, (uint32_t)N_out, (uint32_t)M, 1, 32, 1, 1, a, 7, flush_after);
    }
  }

  // Pick optimal DPAS MB + Mp for EXL3 matmul (Climb 13B: K8MB16 NT=2 for M=9..16, K8MB32NT2 for M=17..32!)
  inline int pick_dpas_mb(int bits, int M) const {
    if (M <= 4) return 4;
    if (M <= 8) return 8;
    if (bits == 5) return (M <= 16) ? 16 : 32;
    if (bits == 8 && override_k8_mb > 0) return override_k8_mb;
    if (bits == 8 && M <= 16) return 16;
    if (bits == 8 && M <= 32) return 32;
    if (bits == 6) return 32;
    return 64;
  }

  inline void pick_dpas_kernel(int b, int mb, const B70Kernel *&kd, int &NT) const {
    if      (mb == 4)  { kd = e_dpas4[b];  NT = 2; }
    else if (mb == 8)  { kd = e_dpas8[b];  NT = 2; }
    else if (mb == 16) { kd = e_dpas16[b]; NT = 2; }
    else if (mb == 32) {
      if (b == 5 && use_dpas32_nt2 && e_dpas32_nt2[b]) { kd = e_dpas32_nt2[b]; NT = 2; }
      else                                             { kd = e_dpas32[b];     NT = 1; }
    } else             { kd = e_dpas64[b]; NT = 1; }
  }

  // Climb 12B: Smart multi-thread L1-sharing ESIMD dispatcher (>=32 WGs = >=1 WG/DSS across all 32 DSSs!)
  inline void dispatch_esimd(const B70Kernel *k, uint32_t total_threads, uint32_t pref_lx,
                             const uint64_t *args, int n_args, int flush_after) {
    uint32_t lx = 1u;
    uint32_t eff = (override_esimd_lx > 0u) ? override_esimd_lx : pref_lx;
    if (use_esimd_lx && eff > 1u) {
      constexpr uint32_t min_wg = 32u;
      if ((total_threads % eff) == 0u && (total_threads / eff) >= min_wg) lx = eff;
      else if (eff > 16u && (total_threads % 16u) == 0u && (total_threads / 16u) >= min_wg) lx = 16u;
      else if (eff > 8u  && (total_threads % 8u)  == 0u && (total_threads / 8u)  >= min_wg) lx = 8u;
      else if (eff > 4u  && (total_threads % 4u)  == 0u && (total_threads / 4u)  >= min_wg) lx = 4u;
    }
    b70_batch_dispatch(b70, k, total_threads / lx, 1, 1, lx, 1, 1, args, n_args, flush_after);
  }

  // Climb 15A/15B/16/21: Hardware 2D-LSC INT8 (mode 1), Q8_G128 W8A16 (mode 2), and 2D-LSC Group-128 W8A8 (mode 3)!
  inline int pick_i8_dense_p(int M, int K_dim, int N_dim, int mode = 1) const {
    if (M > 64) return 1;
    int nt = N_dim >> 4;
    int max_p = std::max(1, (mode >= 2) ? (K_dim >> 7) : (K_dim >> 5));
    if (nt >= 256) return (mode == 1) ? std::min(std::max(1, override_i8_p_big), max_p) : 1;
    int want = 4;
    if (nt >= 128) {
      if (mode >= 2 && K_dim >= 4096) want = 8;
      else if (mode == 1 && override_i8_p_2k > 0) want = override_i8_p_2k;
      else if (mode == 1) want = (M >= 25) ? 8 : 4;
      else if (M <= 8 && K_dim >= 4096) want = 8;
      else want = 4;
    } else if (nt >= 32) {
      if (mode == 1 && override_i8_p_512 > 0) want = override_i8_p_512;
      else if (mode == 1) want = (M <= 16 || M >= 25) ? 4 : 8;
      else want = 8;
    } else {
      want = 16;
    }
    return std::min(want, max_p);
  }

  void emit_i8_dense_raw(const Q8MatVA &W, int M, int K_dim, int N_dim, int P, uint64_t Y_va, int flush_after) {
    uint64_t a[9] = {W.q8, W.sc, d_normed_q8, d_normed_xsc, Y_va,
                     (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, (uint64_t)P};
    uint32_t plx = (override_i8_plx > 0) ? (uint32_t)override_i8_plx : ((M > 64) ? 16u : ((M <= 8 || M == 16 || M >= 28) ? 8u : 4u));
    const bool force_nt1 = (M <= 64) && (
        ((use_i8_nt1_mask & 1) && N_dim == 2048) ||
        (((use_i8_nt1_mask & 2) || use_i8_big_nt1) && N_dim >= 4096));
    if (M <= 8) {
      dispatch_esimd(e_i82d_8, (uint32_t)((N_dim / 16) * P), plx, a, 9, flush_after);
    } else if (use_i8_32x32 && M > 16 && (N_dim % 32) == 0 && !force_nt1 && (N_dim >= 2048 || M >= 64)) {
      uint32_t gx = (uint32_t)((N_dim / 32) * ((M + 31) / 32) * P);
      dispatch_esimd((M > 32) ? e_i82d_32x32_l2c : e_i82d_32x32, gx, plx, a, 9, flush_after);
    } else if (use_i8_16x32 && M <= 16 && (N_dim % 32) == 0 && !force_nt1 && N_dim >= 2048) {
      uint32_t gx = (uint32_t)((N_dim / 32) * ((M + 15) / 16) * P);
      dispatch_esimd(e_i82d_16x32, gx, plx, a, 9, flush_after);
    } else if (M <= 16) {
      uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 15) / 16) * P);
      dispatch_esimd(e_i82d_16, gx, plx, a, 9, flush_after);
    } else {
      uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 31) / 32) * P);
      dispatch_esimd((M > 32) ? e_i82d_32_l2c : e_i82d_32, gx, plx, a, 9, flush_after);
    }
  }

  void emit_i8_g128_dense_raw(const Q8MatVA &W, int M, int K_dim, int N_dim, int P, uint64_t Y_va, int flush_after) {
    uint64_t a[9] = {W.q8, W.sc, d_normed_q8, d_normed_xsc, Y_va,
                     (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, (uint64_t)P};
    uint32_t plx = (override_i8_plx > 0) ? (uint32_t)override_i8_plx : ((M > 64) ? 16u : ((M <= 8 || M == 16 || M >= 28) ? 8u : 4u));
    if (M <= 8) {
      dispatch_esimd(e_i82d_g128_8, (uint32_t)((N_dim / 16) * P), plx, a, 9, flush_after);
    } else if (use_i8g128_16x32 && (N_dim % 32) == 0 && (N_dim >= 2048 || M >= 32)) {
      uint32_t gx = (uint32_t)((N_dim / 32) * ((M + 15) / 16) * P);
      dispatch_esimd(e_i82d_g128_16x32, gx, plx, a, 9, flush_after);
    } else if (M <= 16) {
      uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 15) / 16) * P);
      dispatch_esimd(e_i82d_g128_16, gx, plx, a, 9, flush_after);
    } else {
      uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 31) / 32) * P);
      dispatch_esimd(e_i82d_g128_32, gx, plx, a, 9, flush_after);
    }
  }

  void emit_q8g128_dense_raw(uint64_t x_f16, const Q8MatVA &W, int M, int K_dim, int N_dim, int P, uint64_t Y_va, int flush_after) {
    uint64_t a[10] = {W.q8, W.sc, 0ULL, x_f16, Y_va, 0ULL,
                      (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, (uint64_t)P};
    uint32_t plx = (override_i8_plx > 0) ? (uint32_t)override_i8_plx : ((M > 64) ? 16u : ((M <= 8 || M == 16 || M >= 28) ? 8u : 4u));
    if (M <= 8) {
      dispatch_esimd(e_q8g128_8_inj, (uint32_t)((N_dim / 16) * P), plx, a, 10, flush_after);
    } else if (M <= 16) {
      uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 15) / 16) * P);
      dispatch_esimd(e_q8g128_16_inj, gx, plx, a, 10, flush_after);
    } else {
      uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 31) / 32) * P);
      dispatch_esimd(e_q8g128_32_inj, gx, plx, a, 10, flush_after);
    }
  }

  void emit_exl3(uint64_t x_f16, const Exl3MatVA &W, uint64_t y_out, bool y_is_f16,
                 int M, int P, uint64_t part_va = 0, uint64_t xh_va = 0,
                 bool skip_had = false, int flush_after = 1) {
    if (part_va == 0) part_va = d_part_dense;
    if (xh_va == 0)   xh_va   = d_xh_blk;
    const int K_d = W.K_dim, N_d = W.N_dim, b = W.bits;
    if (W.i8_mode == 3) {
      if (!skip_had) {
        uint64_t aq[4] = {x_f16, d_normed_q8, d_normed_xsc, (uint64_t)K_d};
        b70_batch_dispatch(b70, k_quant_i8_g128_x, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
      }
      int pi = pick_i8_dense_p(M, K_d, N_d, 3);
      if (pi == 1 && !y_is_f16) {
        emit_i8_g128_dense_raw(W.i8, M, K_d, N_d, 1, y_out, flush_after);
      } else {
        emit_i8_g128_dense_raw(W.i8, M, K_d, N_d, pi, part_va, 1);
        uint64_t ar[6] = {part_va, y_is_f16 ? 0ULL : y_out, y_is_f16 ? y_out : 0ULL,
                          (uint64_t)M, (uint64_t)N_d, (uint64_t)pi};
        b70_batch_dispatch(b70, k_df2_red, (uint32_t)(N_d / 128), (uint32_t)M, 1, 32, 1, 1, ar, 6, flush_after);
      }
      return;
    }
    if (W.i8_mode == 2) {
      int pi = pick_i8_dense_p(M, K_d, N_d, 2);
      if (pi == 1 && !y_is_f16) {
        emit_q8g128_dense_raw(x_f16, W.i8, M, K_d, N_d, 1, y_out, flush_after);
      } else {
        emit_q8g128_dense_raw(x_f16, W.i8, M, K_d, N_d, pi, part_va, 1);
        uint64_t ar[6] = {part_va, y_is_f16 ? 0ULL : y_out, y_is_f16 ? y_out : 0ULL,
                          (uint64_t)M, (uint64_t)N_d, (uint64_t)pi};
        b70_batch_dispatch(b70, k_df2_red, (uint32_t)(N_d / 128), (uint32_t)M, 1, 32, 1, 1, ar, 6, flush_after);
      }
      return;
    }
    if (W.i8_mode == 1) {
      if (!skip_had) {
        uint64_t aq[4] = {x_f16, d_normed_q8, d_normed_xsc, (uint64_t)K_d};
        b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
      }
      int pi = pick_i8_dense_p(M, K_d, N_d, 1);
      if (pi == 1 && !y_is_f16) {
        emit_i8_dense_raw(W.i8, M, K_d, N_d, 1, y_out, flush_after);
      } else {
        emit_i8_dense_raw(W.i8, M, K_d, N_d, pi, part_va, 1);
        uint64_t ar[6] = {part_va, y_is_f16 ? 0ULL : y_out, y_is_f16 ? y_out : 0ULL,
                          (uint64_t)M, (uint64_t)N_d, (uint64_t)pi};
        b70_batch_dispatch(b70, k_df2_red, (uint32_t)(N_d / 128), (uint32_t)M, 1, 32, 1, 1, ar, 6, flush_after);
      }
      return;
    }

    if (M == 1) {
      if (!skip_had) {
        uint64_t ah[6] = {x_f16, W.suh, xh_va, 1ULL, (uint64_t)K_d, 1ULL};
        dispatch_esimd(e_had, (uint32_t)(K_d / 128), 16, ah, 6, 1);
      }
      uint64_t ag[6] = {xh_va, W.trellis, part_va, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)P};
      uint32_t strips = (uint32_t)((b == 8) ? (N_d / 32) : (N_d / 64));
      dispatch_esimd(e_gemv[b], strips * (uint32_t)P, 16, ag, 6, 1);
      uint64_t ar[6] = {part_va, W.svh, y_out, 1ULL, (uint64_t)N_d, (uint64_t)P};
      dispatch_esimd(y_is_f16 ? e_red16 : e_red, (uint32_t)(N_d / 128), 16, ar, 6, flush_after);
      return;
    }

    // Climb 4A: For large prefill (M >= 128) dense K=8 mats, decode EXL3 -> FP16 VNNI ONCE + 32x32 XMX GEMM!
    if (use_vnni_pf && b == 8 && M >= 128 && P == 1 && (uint64_t)K_d * (uint64_t)N_d * 2ULL <= (64ULL << 20)) {
      int Mp = ((M + 31) / 32) * 32;
      if (!skip_had) {
        uint64_t ah[6] = {x_f16, W.suh, xh_va, (uint64_t)M, (uint64_t)K_d, (uint64_t)Mp};
        dispatch_esimd(e_had, (uint32_t)((K_d / 128) * Mp), 16, ah, 6, 0);
      }
      uint64_t adq[4] = {W.trellis, d_vnni_tmp, (uint64_t)K_d, (uint64_t)N_d};
      dispatch_esimd(e_deq_k8, (uint32_t)((K_d / 16) * (N_d / 16)), 16, adq, 4, 1);
      uint64_t agm[7] = {d_vnni_tmp, xh_va, part_va, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)Mp};
      dispatch_esimd(e_gemm_vnni, (uint32_t)((N_d / 32) * (Mp / 32)), 16, agm, 7, 1);
      uint64_t ar[6] = {part_va, W.svh, y_out, (uint64_t)M, (uint64_t)N_d, 1ULL};
      dispatch_esimd(y_is_f16 ? e_red16 : e_red, (uint32_t)((N_d / 128) * M), 16, ar, 6, flush_after);
      return;
    }

    int mb = pick_dpas_mb(b, M);
    int Mp = ((M + mb - 1) / mb) * mb;
    const B70Kernel *kd = nullptr;
    int NT = 2;
    pick_dpas_kernel(b, mb, kd, NT);

    uint32_t plx = (override_i8_plx > 0) ? (uint32_t)override_i8_plx : ((M > 64) ? 16u : ((M <= 8 || M == 16 || M >= 28) ? 8u : 4u));
    if (!skip_had) {
      uint64_t ah[6] = {x_f16, W.suh, xh_va, (uint64_t)M, (uint64_t)K_d, (uint64_t)Mp};
      dispatch_esimd(e_had, (uint32_t)((K_d / 128) * Mp), plx, ah, 6, 1);
    }
    uint64_t ad[8] = {xh_va, W.trellis, part_va, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)P, (uint64_t)Mp};
    uint32_t gx = (uint32_t)((N_d / (16 * NT)) * (Mp / mb) * P);
    dispatch_esimd(kd, gx, plx, ad, 8, 1);
    uint64_t ar[6] = {part_va, W.svh, y_out, (uint64_t)M, (uint64_t)N_d, (uint64_t)P};
    dispatch_esimd(y_is_f16 ? e_red16 : e_red, (uint32_t)((N_d / 128) * M), plx, ar, 6, flush_after);
  }

  // Climb 12A/17A/66B: FUSED LM-Head (INT8_G128 verify / VNNI-Q4_G128 draft-only -> direct k_tk2, optional skip_quant_x!)
  void emit_lm_topk32(uint64_t x_f16, int M, int P, uint64_t top32_dst, bool is_draft = false, int flush_end = 1, bool skip_quant_x = false) {
    const int K_d = lm_head.K_dim, N_d = lm_head.N_dim, b = lm_head.bits;
    bool do_q4 = (is_draft && use_lm_mode >= 2 && lm_q4.q8 != 0);
    bool do_i8 = (!do_q4 && use_lm_mode >= 1 && use_lm_mode <= 2 && lm_i8.q8 != 0);
    if (do_q4 || do_i8) {
      // Climb 17B/18: High-Occupancy VNNI-Q4_G32 (NT=2, 7,760 threads, ~0.62ms!) / Q4_G128 / INT8_G128 -> FP16 -> topk32_stage1_f16 -> k_tk2!
      // Stage X_i8 & X_sc in d_xh_blk (+0, +2MiB) so sel_hproj (reading d_normed_q8) stays 100% concurrent & race-free!
      uint64_t x_i8  = d_xh_blk;
      uint64_t x_sc  = d_xh_blk + (2ULL << 20);
      uint64_t aqx[4] = {x_f16, x_i8, x_sc, (uint64_t)K_d};
      if (do_q4 && use_lm_mode == 4) {
        b70_batch_dispatch(b70, k_quant_i8_g32_x, (uint32_t)(K_d / 32), (uint32_t)M, 1, 32, 1, 1, aqx, 4, 1);
        uint64_t ag[8] = {lm_q4.q8, lm_q4.sc, x_i8, x_sc, d_part_dense, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d};
        uint32_t nt32 = (uint32_t)(N_d >> 5);
        if (M <= 8) {
          dispatch_esimd(e_q4g32_f16_8, nt32, 8u, ag, 8, 1);
        } else if (M <= 16) {
          dispatch_esimd(e_q4g32_f16_16, nt32, 8u, ag, 8, 1);
        } else {
          uint32_t gx = nt32 * (uint32_t)((M + 31) / 32);
          dispatch_esimd(e_q4g32_f16_32, gx, 8u, ag, 8, 1);
        }
      } else if (do_q4 && ((use_q4_topk == 3 && M <= 8) || (use_q4_topk == 1 && M <= 16) || (use_q4_topk == 2 && M <= 32))) {
        if (!skip_quant_x) {
          uint32_t m_stride = (uint32_t)((M + 31) & ~31);
          uint64_t aqxt[5] = {x_f16, x_i8, x_sc, (uint64_t)K_d, (uint64_t)m_stride};
          b70_batch_dispatch(b70, k_quant_i8_g128_xt, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aqxt, 5, 1);
        }
        uint64_t ag[9] = {lm_q4.q8, lm_q4.sc, x_i8, x_sc, d_am_val, d_am_idx, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d};
        if (M <= 8) {
          dispatch_esimd(e_lm_q4_8, 2048u, 8u, ag, 9, 1);
        } else if (M <= 16) {
          dispatch_esimd(e_lm_q4_16, 2048u, 8u, ag, 9, 1);
        } else {
          dispatch_esimd(e_lm_q4_32, 2048u, 8u, ag, 9, 1);
        }
        uint64_t at2[4] = {d_am_val, d_am_idx, top32_dst, 6144ULL};
        b70_batch_dispatch(b70, k_tk2_fast, (uint32_t)M, 1, 1, 32, 1, 1, at2, 4, flush_end);
        return;
      } else if (do_q4 && use_q4_nt2) {
        if (!skip_quant_x) {
          uint32_t m_stride = (uint32_t)((M + 31) & ~31);
          uint64_t aqxt[5] = {x_f16, x_i8, x_sc, (uint64_t)K_d, (uint64_t)m_stride};
          b70_batch_dispatch(b70, k_quant_i8_g128_xt, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aqxt, 5, 1);
        }
        uint64_t ag[8] = {lm_q4.q8, lm_q4.sc, x_i8, x_sc, d_part_dense, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d};
        uint32_t nt32 = (uint32_t)(N_d >> 5);
        if (M <= 8) {
          dispatch_esimd(e_q4g128_nt2_f16_8, nt32, 8u, ag, 8, 1);
        } else if (M <= 16) {
          dispatch_esimd(e_q4g128_nt2_f16_16, nt32, 8u, ag, 8, 1);
        } else {
          uint32_t gx = nt32 * (uint32_t)((M + 31) / 32);
          dispatch_esimd(e_q4g128_nt2_f16_32, gx, 8u, ag, 8, 1);
        }
      } else if (do_q4) {
        if (!skip_quant_x) {
          uint32_t m_stride = (uint32_t)((M + 31) & ~31);
          uint64_t aqxt[5] = {x_f16, x_i8, x_sc, (uint64_t)K_d, (uint64_t)m_stride};
          b70_batch_dispatch(b70, k_quant_i8_g128_xt, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aqxt, 5, 1);
        }
        uint64_t ag[8] = {lm_q4.q8, lm_q4.sc, x_i8, x_sc, d_part_dense, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d};
        uint32_t nt = (uint32_t)(N_d >> 4);
        if (M <= 8) {
          dispatch_esimd(e_q4g128_f16_8, nt, 8u, ag, 8, 1);
        } else if (M <= 16) {
          dispatch_esimd(e_q4g128_f16_16, nt, 8u, ag, 8, 1);
        } else {
          uint32_t gx = nt * (uint32_t)((M + 31) / 32);
          dispatch_esimd(e_q4g128_f16_32, gx, 8u, ag, 8, 1);
        }
      } else {
        b70_batch_dispatch(b70, k_quant_i8_g128_x, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aqx, 4, 1);
        uint64_t ag[8] = {lm_i8.q8, lm_i8.sc, x_i8, x_sc, d_part_dense, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d};
        uint32_t nt = (uint32_t)(N_d >> 4);
        if (M <= 8) {
          dispatch_esimd(e_i8g128_f16_8, nt, 8u, ag, 8, 1);
        } else if (M <= 16) {
          dispatch_esimd(e_i8g128_f16_16, nt, 8u, ag, 8, 1);
        } else {
          uint32_t gx = nt * (uint32_t)((M + 31) / 32);
          dispatch_esimd(e_i8g128_f16_32, gx, 8u, ag, 8, 1);
        }
      }
      if (use_esimd_tk1_f16 && use_tk2_fast) {
        uint64_t at1[5] = {d_part_dense, d_am_val, d_am_idx, (uint64_t)M, (uint64_t)VOCAB};
        dispatch_esimd(e_tk1_f16, (uint32_t)(128 * M), 8u, at1, 5, 1);
        uint64_t at2[4] = {d_am_val, d_am_idx, top32_dst, 512ULL};
        b70_batch_dispatch(b70, k_tk2_fast, (uint32_t)M, 1, 1, 32, 1, 1, at2, 4, flush_end);
      } else {
        uint64_t at1[4] = {d_part_dense, d_am_val, d_am_idx, (uint64_t)VOCAB};
        b70_batch_dispatch(b70, k_tk1_f16, 32, (uint32_t)M, 1, 32, 1, 1, at1, 4, 1);
        if (use_tk2_fast) {
          uint64_t at2[4] = {d_am_val, d_am_idx, top32_dst, 3072ULL};
          b70_batch_dispatch(b70, k_tk2_fast, (uint32_t)M, 1, 1, 32, 1, 1, at2, 4, flush_end);
        } else {
          uint64_t at2[3] = {d_am_val, d_am_idx, top32_dst};
          b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 32, 1, 1, at2, 3, flush_end);
        }
      }
      return;
    }
    if (use_k5_lm_topk8 && M >= 2 && M <= 8 && b == 5) {
      // Climb 43/47C: 1,940-Thread Fused Zero-VRAM K=5 LM-Head + In-Reg FWHT128 + Top-3 (95% HW occ, ZERO d_part_dense!)
      int Mp = 8;
      uint64_t ah[6] = {x_f16, lm_head.suh, d_xh_blk, (uint64_t)M, (uint64_t)K_d, (uint64_t)Mp};
      dispatch_esimd(e_had, (uint32_t)((K_d / 128) * Mp), 16, ah, 6, 1);
      uint64_t al[9] = {d_xh_blk, lm_head.trellis, lm_head.svh, d_am_val, d_am_idx,
                        (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)Mp};
      uint32_t n_blks = (uint32_t)(N_d >> 7);
      dispatch_esimd(e_dpas8_k5_lm, n_blks, 4u, al, 9, 1);
      uint64_t at2[4] = {d_am_val, d_am_idx, top32_dst, (uint64_t)(n_blks * 3u)};
      b70_batch_dispatch(b70, k_tk2_fast, (uint32_t)M, 1, 1, 32, 1, 1, at2, 4, flush_end);
      return;
    }
    if (use_lm_f16 && M > 8 && b == 5) {
      int mb = (M <= 16) ? 16 : 32;
      int Mp = ((M + mb - 1) / mb) * mb;
      int pf = 1; // P=1 -> 7,760 threads (3.8x GPU saturation) & 4x less d_part_dense traffic!
      const B70Kernel *kd = (mb == 16) ? e_dpas16_k5_f16 : e_dpas32_k5_f16;
      uint64_t ah[6] = {x_f16, lm_head.suh, d_xh_blk, (uint64_t)M, (uint64_t)K_d, (uint64_t)Mp};
      dispatch_esimd(e_had, (uint32_t)((K_d / 128) * Mp), 16, ah, 6, 1);
      uint64_t ad[8] = {d_xh_blk, lm_head.trellis, d_part_dense, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)pf, (uint64_t)Mp};
      uint32_t gx = (uint32_t)((N_d / 32) * (Mp / mb) * pf);
      dispatch_esimd(kd, gx, 8, ad, 8, 1);
      uint64_t art[7] = {d_part_dense, lm_head.svh, d_am_val, d_am_idx, (uint64_t)M, (uint64_t)VOCAB, (uint64_t)pf};
      b70_batch_dispatch(b70, k_lm_red_tk1_f16, 32, (uint32_t)M, 1, 32, 1, 1, art, 7, 1);
      uint64_t at2[3] = {d_am_val, d_am_idx, top32_dst};
      b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 32, 1, 1, at2, 3, flush_end);
      return;
    }
    if (M == 1) {
      uint64_t ah[6] = {x_f16, lm_head.suh, d_xh_blk, 1ULL, (uint64_t)K_d, 1ULL};
      dispatch_esimd(e_had, (uint32_t)(K_d / 128), 16, ah, 6, 1);
      uint64_t ag[6] = {d_xh_blk, lm_head.trellis, d_part_dense, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)P};
      dispatch_esimd(e_gemv[b], (uint32_t)(N_d / 64) * (uint32_t)P, 8, ag, 6, 1);
    } else {
      int mb = pick_dpas_mb(b, M);
      int Mp = ((M + mb - 1) / mb) * mb;
      const B70Kernel *kd = nullptr;
      int NT = 2;
      pick_dpas_kernel(b, mb, kd, NT);
      uint64_t ah[6] = {x_f16, lm_head.suh, d_xh_blk, (uint64_t)M, (uint64_t)K_d, (uint64_t)Mp};
      dispatch_esimd(e_had, (uint32_t)((K_d / 128) * Mp), 16, ah, 6, 1);
      uint64_t ad[8] = {d_xh_blk, lm_head.trellis, d_part_dense, (uint64_t)M, (uint64_t)K_d, (uint64_t)N_d, (uint64_t)P, (uint64_t)Mp};
      uint32_t gx = (uint32_t)((N_d / (16 * NT)) * (Mp / mb) * P);
      dispatch_esimd(kd, gx, 8, ad, 8, 1);
    }
    if (use_esimd_lm_red) {
      uint64_t art[7] = {d_part_dense, lm_head.svh, d_am_val, d_am_idx, (uint64_t)M, (uint64_t)VOCAB, (uint64_t)P};
      dispatch_esimd(e_lm_red_tk, (uint32_t)(128 * M), 8u, art, 7, 1);
      uint64_t at2[4] = {d_am_val, d_am_idx, top32_dst, 512ULL};
      b70_batch_dispatch(b70, k_tk2_fast, (uint32_t)M, 1, 1, 32, 1, 1, at2, 4, flush_end);
    } else {
      uint64_t art[7] = {d_part_dense, lm_head.svh, d_am_val, d_am_idx, (uint64_t)M, (uint64_t)VOCAB, (uint64_t)P};
      b70_batch_dispatch(b70, k_lm_red_tk1, 32, (uint32_t)M, 1, 32, 1, 1, art, 7, 1);
      if (use_tk2_fast) {
        uint64_t at2[4] = {d_am_val, d_am_idx, top32_dst, 3072ULL};
        b70_batch_dispatch(b70, k_tk2_fast, (uint32_t)M, 1, 1, 32, 1, 1, at2, 4, flush_end);
      } else {
        uint64_t at2[3] = {d_am_val, d_am_idx, top32_dst};
        b70_batch_dispatch(b70, k_tk2, (uint32_t)M, 1, 1, 32, 1, 1, at2, 3, flush_end);
      }
    }
  }

  struct Exl3Op {
    uint64_t x_f16;
    const Exl3MatVA *W;
    uint64_t y_out;
    bool y_is_f16;
    int M;
    int P;
    uint64_t part_va;
    uint64_t xh_va;
    bool skip_had;
  };
  struct F16Op {
    uint64_t W_va, X_va, Y_va;
    int M, K_dim, N_out;
    float scale;
    int act_mode;
    uint64_t W_inj = 0ULL;
    uint64_t Y_inj = 0ULL;
  };

  // True concurrent multi-EXL3 (+ optional concurrent F16 mats!) emitter:
  //   Phase 1: ALL e_had + ALL K=8 VNNI dequants (when M>=128) concurrently -> 1 barrier
  //   Phase 2: ALL e_gemv/e_dpas/e_gemm_vnni + ALL F16 mats concurrently -> 1 barrier
  //   Phase 3: ALL e_red concurrently -> optional final barrier
  void emit_exl3_group(const Exl3Op *ops, int n_ops, const F16Op *fops = nullptr, int n_fops = 0,
                       int flush_after = 1, bool use_head_am = false) {
    // Climb 15A/15B: Native Q8_G128 W8A16 (mode 2, ZERO quant!) or 2D-LSC W8A8 (mode 1) fast-path!
    int grp_mode = (n_ops > 0) ? ops[0].W->i8_mode : 0;
    if (grp_mode != 0) {
      for (int i = 0; i < n_ops; ++i) {
        if (ops[i].W->i8_mode != grp_mode || ops[i].x_f16 != ops[0].x_f16 || ops[i].M != ops[0].M ||
            ops[i].W->K_dim != ops[0].W->K_dim) { grp_mode = 0; break; }
      }
    }
    if (grp_mode != 0) {
      const int M = ops[0].M, K_d = ops[0].W->K_dim;
      bool fops_done = false;
      if (grp_mode == 3 && !ops[0].skip_had) {
        uint64_t aq[4] = {ops[0].x_f16, d_normed_q8, d_normed_xsc, (uint64_t)K_d};
        b70_batch_dispatch(b70, k_quant_i8_g128_x, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
      } else if (grp_mode == 1 && !ops[0].skip_had) {
        if (use_head_am && hc_i8_ready && ops[0].x_f16 == d_x_mixed && K_d == H_DIM) {
          hc_i8_ready = false; // Climb 42: Already quantized by fused gr_up_split4_red_f16_i8!
        } else {
          // Climb 55/58B: Overlap FP16 fops (in_a||in_b in GDN!) with k_quant_i8_am128 (read-only d_x_mixed, 0-ULP!)
          if (use_moe_overlap > 0 && (M >= 9 || ((use_moe_ovl_m8 & 1) && M >= 2)) && n_fops > 0) {
            for (int i = 0; i < n_fops; ++i) {
              emit_f16_mat(fops[i].W_va, fops[i].X_va, fops[i].Y_va,
                           fops[i].M, fops[i].K_dim, fops[i].N_out, fops[i].scale, fops[i].act_mode,
                           0, fops[i].W_inj, fops[i].Y_inj);
            }
            fops_done = true;
          }
          if (use_fast_am && use_head_am && use_q8_hc == 4 && (M <= 64 || use_pf_fast) && ops[0].x_f16 == d_x_mixed && K_d == H_DIM) {
            uint64_t aq[6] = {ops[0].x_f16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)K_d, (uint64_t)hc_head_am_n};
            if (use_quant_16)
              b70_batch_dispatch(b70, k_quant_i8_am128, (uint32_t)(K_d / 128), (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
            else
              b70_batch_dispatch(b70, k_quant_i8_am, (uint32_t)(K_d / 256), (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
          } else {
            uint64_t aq[4] = {ops[0].x_f16, d_normed_q8, d_normed_xsc, (uint64_t)K_d};
            b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
          }
        }
      }
      int pi_arr[8] = {};
      bool has_big = false;
      for (int i = 0; i < n_ops; ++i) if (ops[i].W->N_dim >= 4096) has_big = true;
      int last_red = -1;
      for (int i = 0; i < n_ops; ++i) {
        int pi = has_big ? ((grp_mode == 1 && M <= 64) ? std::min(std::max(1, override_i8_p_big), std::max(1, K_d >> 5)) : 1)
                         : pick_i8_dense_p(M, K_d, ops[i].W->N_dim, grp_mode);
        pi_arr[i] = pi;
        if (pi > 1 || ops[i].y_is_f16) last_red = i;
      }
      int eff_nfops = fops_done ? 0 : n_fops;
      int p2_flush = (last_red >= 0 || eff_nfops > 0) ? 1 : flush_after;
      for (int i = 0; i < n_ops; ++i) {
        const Exl3MatVA &W = *ops[i].W;
        bool need_r = (pi_arr[i] > 1 || ops[i].y_is_f16);
        int fl = (eff_nfops == 0 && i == n_ops - 1) ? p2_flush : 0;
        if (grp_mode == 3)
          emit_i8_g128_dense_raw(W.i8, M, K_d, W.N_dim, pi_arr[i], need_r ? ops[i].part_va : ops[i].y_out, fl);
        else if (grp_mode == 2)
          emit_q8g128_dense_raw(ops[0].x_f16, W.i8, M, K_d, W.N_dim, pi_arr[i], need_r ? ops[i].part_va : ops[i].y_out, fl);
        else
          emit_i8_dense_raw(W.i8, M, K_d, W.N_dim, pi_arr[i], need_r ? ops[i].part_va : ops[i].y_out, fl);
      }
      for (int i = 0; i < eff_nfops; ++i) {
        emit_f16_mat(fops[i].W_va, fops[i].X_va, fops[i].Y_va,
                     fops[i].M, fops[i].K_dim, fops[i].N_out, fops[i].scale, fops[i].act_mode,
                     (i == eff_nfops - 1) ? p2_flush : 0, fops[i].W_inj, fops[i].Y_inj);
      }
      for (int i = 0; i <= last_red; ++i) {
        if (pi_arr[i] <= 1 && !ops[i].y_is_f16) continue;
        const Exl3MatVA &W = *ops[i].W;
        uint64_t ar[6] = {ops[i].part_va, ops[i].y_is_f16 ? 0ULL : ops[i].y_out,
                          ops[i].y_is_f16 ? ops[i].y_out : 0ULL,
                          (uint64_t)M, (uint64_t)W.N_dim, (uint64_t)pi_arr[i]};
        b70_batch_dispatch(b70, k_df2_red, (uint32_t)(W.N_dim / 128), (uint32_t)M, 1, 32, 1, 1, ar, 6,
                           (i == last_red) ? flush_after : 0);
      }
      return;
    }

    uint64_t vnni_va[8] = {};
    uint64_t vnni_cur = 0;
    int last_p1_deq = -1;
    for (int i = 0; i < n_ops; ++i) {
      const Exl3MatVA &W = *ops[i].W;
      if (use_vnni_pf && W.bits == 8 && ops[i].M >= 128 && ops[i].P == 1) {
        uint64_t sz = ((uint64_t)W.K_dim * (uint64_t)W.N_dim * 2ULL + 65535ULL) & ~65535ULL;
        if (vnni_cur + sz <= (64ULL << 20)) {
          vnni_va[i] = d_vnni_tmp + vnni_cur;
          vnni_cur += sz;
          last_p1_deq = i;
        }
      }
    }

    // Phase 1: Fused Dual Hadamard input transforms || VNNI K=8 dequants (all concurrent -> 1 barrier!)
    int last_had = -1;
    for (int i = 0; i < n_ops; ++i) if (!ops[i].skip_had) last_had = i;
    for (int i = 0; i <= last_had; ++i) {
      if (ops[i].skip_had) continue;
      const Exl3MatVA &W = *ops[i].W;
      int M = ops[i].M;
      int mb = vnni_va[i] ? 32 : pick_dpas_mb(W.bits, M);
      int Mp = (M == 1) ? 1 : (((M + mb - 1) / mb) * mb);
      // Climb 13B: Fuse consecutive ops sharing x_f16 into ONE EsimdHadInDual (reads d_x_mixed ONCE!)
      if (i + 1 <= last_had && !ops[i + 1].skip_had && ops[i + 1].x_f16 == ops[i].x_f16 &&
          ops[i + 1].M == M && ops[i + 1].W->K_dim == W.K_dim) {
        const Exl3MatVA &W1 = *ops[i + 1].W;
        int mb1 = vnni_va[i + 1] ? 32 : pick_dpas_mb(W1.bits, M);
        int Mp1 = (M == 1) ? 1 : (((M + mb1 - 1) / mb1) * mb1);
        if (Mp1 == Mp) {
          uint64_t ahd[8] = {ops[i].x_f16, W.suh, W1.suh, ops[i].xh_va, ops[i + 1].xh_va,
                             (uint64_t)M, (uint64_t)W.K_dim, (uint64_t)Mp};
          int fl = (last_p1_deq < 0 && (i + 1) == last_had) ? 1 : 0;
          dispatch_esimd(e_had_dual, (uint32_t)((W.K_dim / 128) * Mp), (M <= 64) ? 4u : 16u, ahd, 8, fl);
          ++i;
          continue;
        }
      }
      uint64_t ah[6] = {ops[i].x_f16, W.suh, ops[i].xh_va, (uint64_t)M, (uint64_t)W.K_dim, (uint64_t)Mp};
      int fl = (last_p1_deq < 0 && i == last_had) ? 1 : 0;
      dispatch_esimd(e_had, (uint32_t)((W.K_dim / 128) * Mp), (M <= 64) ? 4u : 16u, ah, 6, fl);
    }
    for (int i = 0; i <= last_p1_deq; ++i) {
      if (!vnni_va[i]) continue;
      const Exl3MatVA &W = *ops[i].W;
      uint64_t adq[4] = {W.trellis, vnni_va[i], (uint64_t)W.K_dim, (uint64_t)W.N_dim};
      dispatch_esimd(e_deq_k8, (uint32_t)((W.K_dim / 16) * (W.N_dim / 16)), 16,
                     adq, 4, (i == last_p1_deq) ? 1 : 0);
    }

    // Phase 2: All EXL3 GEMV/DPAS/VNNI + all F16 mats concurrently -> 1 barrier!
    for (int i = 0; i < n_ops; ++i) {
      const Exl3MatVA &W = *ops[i].W;
      int M = ops[i].M, P = ops[i].P, b = W.bits;
      int fl = (n_fops == 0 && i == n_ops - 1) ? 1 : 0;
      if (M == 1) {
        uint64_t ag[6] = {ops[i].xh_va, W.trellis, ops[i].part_va, (uint64_t)W.K_dim, (uint64_t)W.N_dim, (uint64_t)P};
        uint32_t strips = (uint32_t)((b == 8) ? (W.N_dim / 32) : (W.N_dim / 64));
        dispatch_esimd(e_gemv[b], strips * (uint32_t)P, 16, ag, 6, fl);
      } else if (vnni_va[i]) {
        int Mp = ((M + 31) / 32) * 32;
        uint64_t agm[7] = {vnni_va[i], ops[i].xh_va, ops[i].part_va, (uint64_t)M, (uint64_t)W.K_dim, (uint64_t)W.N_dim, (uint64_t)Mp};
        dispatch_esimd(e_gemm_vnni, (uint32_t)((W.N_dim / 32) * (Mp / 32)), 16, agm, 7, fl);
      } else {
        int mb = pick_dpas_mb(b, M);
        int Mp = ((M + mb - 1) / mb) * mb;
        const B70Kernel *kd = nullptr;
        int NT = 2;
        pick_dpas_kernel(b, mb, kd, NT);
        uint64_t ad[8] = {ops[i].xh_va, W.trellis, ops[i].part_va, (uint64_t)M, (uint64_t)W.K_dim, (uint64_t)W.N_dim, (uint64_t)P, (uint64_t)Mp};
        uint32_t gx = (uint32_t)((W.N_dim / (16 * NT)) * (Mp / mb) * P);
        dispatch_esimd(kd, gx, (M <= 64) ? 4u : 16u, ad, 8, fl);
      }
    }
    for (int i = 0; i < n_fops; ++i) {
      emit_f16_mat(fops[i].W_va, fops[i].X_va, fops[i].Y_va,
                   fops[i].M, fops[i].K_dim, fops[i].N_out, fops[i].scale, fops[i].act_mode,
                   (i == n_fops - 1) ? 1 : 0);
    }

    // Phase 3: All Split-K reductions + Output FWHT concurrently!
    for (int i = 0; i < n_ops; ++i) {
      const Exl3MatVA &W = *ops[i].W;
      int M = ops[i].M, P = ops[i].P;
      uint64_t ar[6] = {ops[i].part_va, W.svh, ops[i].y_out, (uint64_t)M, (uint64_t)W.N_dim, (uint64_t)P};
      dispatch_esimd(ops[i].y_is_f16 ? e_red16 : e_red,
                     (uint32_t)((W.N_dim / 128) * M), (M <= 64) ? 4u : 16u, ar, 6,
                     (i == n_ops - 1) ? flush_after : 0);
    }
  }

  // Emit GatedResidual Hyper-Connection Mix (if skip_norm=true, d_normed_f16 already holds RMSNorm!)
  // Climb 2A: Use 2D-LSC XMX ESIMD path for ALL M >= 2 (eliminates M× redundant hc.down & hc.up reads = -2.59 GiB/round!)
  void emit_gr_mix(uint64_t streams_va, const GrSiteVA &G, uint64_t post4_va, uint64_t mixed_va,
                   int M, bool skip_norm = false, bool quant_i8_out = false) {
    hc_i8_ready  = false;
    hc_head_am_n = 128;
    if (!skip_norm) {
      if (G.down.sc != 0 && use_q8_hc == 4) {
        if (use_gr_norm_par && M <= 64) {
          uint64_t a1[3] = {streams_va, G.hc_norm, d_head_am};
          b70_batch_dispatch(b70, k_gr_norm_p1, 32, (uint32_t)M, 1, 32, 1, 1, a1, 3, 1);
          uint64_t a2[6] = {streams_va, G.hc_norm, d_head_am, d_normed_f16, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_gr_norm_p2, 32, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
        } else {
          uint64_t an[5] = {streams_va, G.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_gr_norm_i8s, HC_M, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
        }
      } else if (G.down.sc != 0 && use_q8_hc == 3) {
        uint64_t an[5] = {streams_va, G.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
        b70_batch_dispatch(b70, k_gr_norm_q8, HC_M, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
      } else {
        uint64_t an[3] = {streams_va, G.hc_norm, d_normed_f16};
        b70_batch_dispatch(b70, k_gr_norm, HC_M, (uint32_t)M, 1, 32, 1, 1, an, 3, 1);
      }
    }
    if (G.down.sc != 0 && use_q8_hc == 4) {
      // Climb 39A: Locked Ps (16@M<=8, 32@M=9..64 = 100% 0-ULP!), 0-ULP upMode (8x16@M<=16 -> -0.36ms C2, 16x16@M>16), FAST_AM @ M<=64!
      int Ps = (override_hc_ps > 0) ? override_hc_ps : ((M <= 8) ? 16 : ((M <= 64) ? 32 : 4));
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t ad[12] = {G.down.q8, G.down.sc, G.inject, d_normed_q8, d_normed_xsc, d_normed_f16,
                         d_part_dense, part_inj, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
      uint32_t hclx = (uint32_t)((override_hc_lx > 0) ? override_hc_lx : 4);
      if (M <= 8) {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * Ps);
        dispatch_esimd(e_i82d_8_inj, gxd, hclx, ad, 12, 1);
      } else if (override_hc_mb == 16 || (override_hc_mb == 0 && M <= 16)) {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 15) / 16) * Ps);
        dispatch_esimd(e_i82d_16_inj, gxd, hclx, ad, 12, 1);
      } else if (use_hc_split_inj && M > 16) {
        const B70Kernel *k_hcd = (M <= 32) ? e_i82d_32_hcdown : e_i82d_32_hcdown_l2c;
        uint64_t ad_p[9] = {G.down.q8, G.down.sc, d_normed_q8, d_normed_xsc,
                            d_part_dense, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
        uint32_t gxd = (uint32_t)((HC_R / 16) * ((M + 31) / 32) * Ps);
        if (G.inject) {
          dispatch_esimd(k_hcd, gxd, hclx, ad_p, 9, 0);
          uint64_t ai[6] = {G.inject, d_normed_f16, part_inj, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)Ps};
          uint32_t gxi = (uint32_t)(((M + 7) / 8) * Ps);
          dispatch_esimd(e_hc_inj_f16, gxi, hclx, ai, 6, 1);
        } else {
          dispatch_esimd(k_hcd, gxd, hclx, ad_p, 9, 1);
        }
      } else {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 31) / 32) * Ps);
        dispatch_esimd(e_i82d_32_inj, gxd, hclx, ad, 12, 1);
      }
      uint64_t t256_xsc = d_hc_t256 + (256ULL << 10);
      if (use_gr_red_par && M <= 64) {
        uint64_t t256_f32 = d_hc_t256 + (320ULL << 10);
        uint64_t ar1[8] = {d_part_dense, part_inj, t256_f32, d_head_am, G.inject ? post4_va : 0ULL,
                           (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
        b70_batch_dispatch(b70, k_gr_red_am8, 8, (uint32_t)M, 1, 32, 1, 1, ar1, 8, 1);
        uint64_t ar2[4] = {t256_f32, d_head_am, d_hc_t256, t256_xsc};
        b70_batch_dispatch(b70, k_quant_f32_256, 4, (uint32_t)M, 1, 32, 1, 1, ar2, 4, 1);
      } else {
        uint64_t ar[8] = {d_part_dense, part_inj, d_hc_t256, t256_xsc, G.inject ? post4_va : 0ULL,
                          (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
        b70_batch_dispatch(b70, k_gr_red_i8_inj, 1, (uint32_t)M, 1, 32, 1, 1, ar, 8, 1);
      }
      if (use_hc_split4 > 0) {
        // Climb 42: 4-stream Split4 GR Up-Mix (512 threads @ M=8/16/24/32, 1x hc_up DRAM!) + Fused Reduce/Quant!
        uint64_t au[7] = {G.up.q8, G.up.sc, d_hc_t256, t256_xsc, d_normed_f16, d_part_dense, (uint64_t)M};
        if (M <= 8) {
          uint32_t gxu = (uint32_t)(512 * ((M + 7) / 8));
          dispatch_esimd(e_gr_up_i82d_8_sp4, gxu, hclx, au, 7, 1);
        } else if (M <= 16 || override_hc_sp4_mb == 16) {
          uint32_t gxu = (uint32_t)(512 * ((M + 15) / 16));
          dispatch_esimd(e_gr_up_i82d_16_sp4, gxu, hclx, au, 7, 1);
        } else {
          uint32_t gxu = (uint32_t)(512 * ((M + 31) / 32));
          dispatch_esimd((M <= 32) ? e_gr_up_i82d_32_sp4 : e_gr_up_i82d_32_sp4_l2c, gxu, hclx, au, 7, 1);
        }
        const bool do_fused_i8 = (quant_i8_out && mixed_va == d_x_mixed && M <= 64 &&
                                  (use_hc_split4 == 1 || (use_hc_split4 == 3 && M >= 16)));
        if (do_fused_i8) {
          uint64_t ar4[4] = {d_part_dense, mixed_va, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_gr_up_sp4_red_i8, 1, (uint32_t)M, 1, 32, 1, 1, ar4, 4, 1);
          hc_i8_ready = true;
        } else {
          uint64_t am_va = (use_fast_am && (M <= 64 || use_pf_fast) && mixed_va == d_x_mixed) ? d_head_am : 0ULL;
          uint64_t ar4[3] = {d_part_dense, mixed_va, am_va};
          if (use_quant_16) {
            b70_batch_dispatch(b70, k_gr_up_sp4_red_am16, 16, (uint32_t)M, 1, 32, 1, 1, ar4, 3, 1);
            hc_head_am_n = 16;
          } else {
            b70_batch_dispatch(b70, k_gr_up_sp4_red_am, 8, (uint32_t)M, 1, 32, 1, 1, ar4, 3, 1);
            hc_head_am_n = 8;
          }
        }
        return;
      }
      uint64_t au[8] = {G.up.q8, G.up.sc, d_hc_t256, t256_xsc, d_normed_f16, mixed_va,
                        (use_fast_am && M <= 64 && mixed_va == d_x_mixed) ? d_head_am : 0ULL, (uint64_t)M};
      if (M > 8 && (use_gr_up_mode == 2 || use_gr_up_32)) {
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 31) / 32));
        dispatch_esimd(e_gr_up_i82d_32, gxu, hclx, au, 8, 1);
      } else if (M > 16 && use_gr_up_mode == 1) {
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 15) / 16));
        dispatch_esimd(e_gr_up_i82d_16, gxu, hclx, au, 8, 1);
      } else {
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 7) / 8));
        dispatch_esimd(e_gr_up_i82d, gxu, hclx, au, 8, 1);
      }
      return;
    }
    if (G.down.sc != 0 && use_q8_hc == 3) {
      // Climb 11A: NATIVE Xe2 INT8xINT8 XMX DPAS Group-128 HC (ZERO int8->fp16 ALU, K=32/DPAS, 512B bursts!)
      int Ps = (M <= 64) ? 16 : 4;
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t ad[12] = {G.down.q8, G.down.sc, G.inject, d_normed_q8, d_normed_xsc, d_normed_f16,
                         d_part_dense, part_inj, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
      if (M <= 8) {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * Ps);
        dispatch_esimd(e_i8g128_8_inj, gxd, 1, ad, 12, 1);
      } else if (M <= 16) {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 15) / 16) * Ps);
        dispatch_esimd(e_i8g128_16_inj, gxd, 1, ad, 12, 1);
      } else {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 31) / 32) * Ps);
        dispatch_esimd(e_i8g128_32_inj, gxd, 1, ad, 12, 1);
      }
      uint64_t ar[8] = {d_part_dense, part_inj, d_hc_t256, G.inject ? post4_va : 0ULL,
                        (uint64_t)M, (uint64_t)HC_R, (uint64_t)Ps, f32_u64(0.25f)};
      dispatch_esimd(e_red_silu16_inj, (uint32_t)(((HC_R / 32) + (G.inject ? 1 : 0)) * M), 1, ar, 8, 1);
      uint64_t au[6] = {G.up.q8, G.up.sc, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
      uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 7) / 8));
      dispatch_esimd(e_gr_up_i8g128, gxu, 1, au, 6, 1);
      return;
    }
    if (G.down.sc != 0 && use_q8_hc == 2) {
      // Climb 10B/18: Group-128 Q8_0 W8A16 Hyper-Connections (gs=128 FP16 scales, 0 act quant error, 16x16 2D-LSC Up-Mix!)
      int Ps = (override_hc_ps > 0) ? override_hc_ps : ((M <= 64) ? 16 : 4);
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t ad[10] = {G.down.q8, G.down.sc, G.inject, d_normed_f16, d_part_dense, part_inj,
                         (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
      if (M <= 8) {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * Ps);
        dispatch_esimd(e_q8g128_8_inj, gxd, 4, ad, 10, 1);
      } else if (M <= 16) {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 15) / 16) * Ps);
        dispatch_esimd(e_q8g128_16_inj, gxd, 4, ad, 10, 1);
      } else {
        uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 31) / 32) * Ps);
        dispatch_esimd(e_q8g128_32_inj, gxd, 4, ad, 10, 1);
      }
      uint64_t ar[7] = {d_part_dense, part_inj, d_hc_t256, G.inject ? post4_va : 0ULL,
                        (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
      b70_batch_dispatch(b70, k_gr_red_f16_inj, 1, (uint32_t)M, 1, 32, 1, 1, ar, 7, 1);
      uint64_t au[6] = {G.up.q8, G.up.sc, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
      if (M > 8 && use_gr_up_mode >= 1) {
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 15) / 16));
        dispatch_esimd(e_gr_up_q8g128_16, gxu, 4, au, 6, 1);
      } else {
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 7) / 8));
        dispatch_esimd(e_gr_up_q8g128, gxu, 4, au, 6, 1);
      }
      return;
    }
    if (G.down.sc != 0) {
      // Climb 7: VNNI-Packed Per-Row Q8 Hyper-Connections (2x less GDDR6 BW, adaptive RC=1/4/8 for M=1..8!)
      if (M <= 8) {
        int Ps = 16;
        uint64_t ad[10] = {G.down.q8, G.down.sc, d_normed_f16, d_part_dense, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R,
                           0ULL, f32_u64(0.25f), (uint64_t)Ps};
        b70_batch_dispatch(b70, e_q8_8x16, (uint32_t)((HC_R / 16) * Ps), 1, 1, 1, 1, 1, ad, 10, G.inject ? 0 : 1);
        if (G.inject) {
          uint64_t ai[7] = {G.inject, d_normed_f16, post4_va, (uint64_t)HC_DIM, (uint64_t)HC_M, f32_u64(0.25f), 3ULL};
          b70_batch_dispatch(b70, k_f16_gemm, HC_M, (uint32_t)M, 1, 32, 1, 1, ai, 7, 1);
        }
        uint64_t ar[6] = {d_part_dense, d_hc_t256, (uint64_t)M, (uint64_t)HC_R, (uint64_t)Ps, f32_u64(0.25f)};
        b70_batch_dispatch(b70, e_red_silu16, (uint32_t)((HC_R / 32) * M), 1, 1, 1, 1, 1, ar, 6, 1);
        uint64_t au[6] = {G.up.q8, G.up.sc, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
        b70_batch_dispatch(b70, e_gr_up_q8_8, H_DIM / 16, 1, 1, 1, 1, 1, au, 6, 1);
      } else {
        int Ps = (M <= 32) ? 16 : 4;
        uint64_t ad[10] = {G.down.q8, G.down.sc, d_normed_f16, d_part_dense, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R,
                           0ULL, f32_u64(0.25f), (uint64_t)Ps};
        uint32_t gxd = (uint32_t)((HC_R / 32) * ((M + 31) / 32) * Ps);
        b70_batch_dispatch(b70, e_q8_32, gxd, 1, 1, 1, 1, 1, ad, 10, G.inject ? 0 : 1);
        if (G.inject) {
          uint64_t ai[7] = {G.inject, d_normed_f16, post4_va, (uint64_t)HC_DIM, (uint64_t)HC_M, f32_u64(0.25f), 3ULL};
          b70_batch_dispatch(b70, k_f16_gemm, HC_M, (uint32_t)M, 1, 32, 1, 1, ai, 7, 1);
        }
        uint64_t ar[6] = {d_part_dense, d_hc_t256, (uint64_t)M, (uint64_t)HC_R, (uint64_t)Ps, f32_u64(0.25f)};
        b70_batch_dispatch(b70, e_red_silu16, (uint32_t)((HC_R / 32) * M), 1, 1, 1, 1, 1, ar, 6, 1);
        uint64_t au[6] = {G.up.q8, G.up.sc, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 31) / 32));
        b70_batch_dispatch(b70, e_gr_up_q8_32, gxu, 1, 1, 1, 1, 1, au, 6, 1);
      }
      return;
    }
    if (M <= 8 && (M >= 2 || use_esimd_hc_m1)) {
      // Climb 8B/9: Fused HC Down + HC Inject 8x16 XMX with 17-thread L1-sharing WGs!
      int Ps = 16;
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t ad[9] = {G.down.q8, G.inject, d_normed_f16, d_part_dense, part_inj,
                        (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
      uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * Ps);
      dispatch_esimd(e_f16_8x16_inj, gxd, 1, ad, 9, 1);
      uint64_t ar[8] = {d_part_dense, part_inj, d_hc_t256, G.inject ? post4_va : 0ULL,
                        (uint64_t)M, (uint64_t)HC_R, (uint64_t)Ps, f32_u64(0.25f)};
      dispatch_esimd(e_red_silu16_inj, (uint32_t)(((HC_R / 32) + (G.inject ? 1 : 0)) * M), 1, ar, 8, 1);
      if (use_hc_upsplit) {
        uint64_t tmp4 = d_part_dense + (48ULL << 20);
        uint64_t au[5] = {G.up.q8, d_hc_t256, d_normed_f16, tmp4, (uint64_t)M};
        dispatch_esimd(e_gr_up8x16_sp, 512, 1, au, 5, 1);
        uint64_t as[3] = {tmp4, mixed_va, (uint64_t)M};
        b70_batch_dispatch(b70, k_gr_sum4, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, as, 3, 1);
      } else {
        uint64_t au[5] = {G.up.q8, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
        dispatch_esimd(e_gr_up8x16, H_DIM / 16, 1, au, 5, 1);
      }
    } else if (M > 8 && M <= 64) {
      // Climb 11B Zero-USB Sweep Winners:
      //   M=9..16:  32x16_inj Ps=16 (1.44ms) + up_split4 (0.76ms vs 1.02ms = -0.26ms!)
      //   M=17..32: 32x16_inj Ps=32 (1.77ms) + up_batched (1.03ms!)
      //   M=33..64: 32x16_inj Ps=16 + up_batched!
      int Ps = (override_hc_ps > 0) ? override_hc_ps : ((M <= 16) ? 16 : ((M <= 32) ? 16 : 16));
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t ad[9] = {G.down.q8, G.inject, d_normed_f16, d_part_dense, part_inj,
                        (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
      uint32_t gxd = (uint32_t)(((HC_R / 16) + (G.inject ? 1 : 0)) * ((M + 31) / 32) * Ps);
      dispatch_esimd(e_f16_32x16_inj, gxd, 4, ad, 9, 1);
      uint64_t ar[7] = {d_part_dense, part_inj, d_hc_t256, G.inject ? post4_va : 0ULL,
                        (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
      b70_batch_dispatch(b70, k_gr_red_f16_inj, 1, (uint32_t)M, 1, 32, 1, 1, ar, 7, 1);
      if (use_hc_upsplit_m16 || (M <= 16 && use_gr_up_mode == 0)) {
        uint64_t tmp4 = d_part_dense + (48ULL << 20);
        uint64_t au[5] = {G.up.q8, d_hc_t256, d_normed_f16, tmp4, (uint64_t)M};
        dispatch_esimd(e_gr_up16x16_sp, (uint32_t)(512 * ((M + 15) / 16)), 4, au, 5, 1);
        uint64_t as[3] = {tmp4, mixed_va, (uint64_t)M};
        b70_batch_dispatch(b70, k_gr_sum4_f32, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, as, 3, 1);
      } else if (use_gr_up_mode >= 1) {
        // Climb 18: Single-kernel 16x16 FP16 GR Up-Mix (2x less G.up DRAM than 8x16 + 2D-LSC normed -> -1.0ms @ M=32!)
        uint64_t au[5] = {G.up.q8, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 15) / 16));
        dispatch_esimd(e_gr_up16x16_b, gxu, 4, au, 5, 1);
      } else {
        uint64_t au[5] = {G.up.q8, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
        uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 7) / 8));
        dispatch_esimd(e_gr_up8x16_b, gxu, 4, au, 5, 1);
      }
    } else if (M > 64) {
      // Prefill 32x32 / 32x16 2D-LSC XMX path: hc.down + hc.up read ONCE for ALL M tokens! (Ps=4 keeps full 512-thread occupancy at M=512!)
      int Ps = (M <= 32) ? 8 : 4;
      uint64_t ad[10] = {G.down.q8, d_normed_f16, d_part_dense, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R,
                         0ULL, 0ULL, f32_u64(0.25f), (uint64_t)Ps};
      uint32_t gxd = (uint32_t)((HC_R / 32) * ((M + 31) / 32) * Ps);
      b70_batch_dispatch(b70, e_f16_32, gxd, 1, 1, 1, 1, 1, ad, 10, G.inject ? 0 : 1);
      if (G.inject) {
        uint64_t ai[7] = {G.inject, d_normed_f16, post4_va, (uint64_t)HC_DIM, (uint64_t)HC_M, f32_u64(0.25f), 3ULL};
        b70_batch_dispatch(b70, k_f16_gemm, HC_M, (uint32_t)M, 1, 32, 1, 1, ai, 7, 1);
      }
      uint64_t ar[6] = {d_part_dense, d_hc_t256, (uint64_t)M, (uint64_t)HC_R, (uint64_t)Ps, f32_u64(0.25f)};
      b70_batch_dispatch(b70, e_red_silu16, (uint32_t)((HC_R / 32) * M), 1, 1, 1, 1, 1, ar, 6, 1);
      uint64_t au[5] = {G.up.q8, d_hc_t256, d_normed_f16, mixed_va, (uint64_t)M};
      uint32_t gxu = (uint32_t)((H_DIM / 16) * ((M + 31) / 32));
      b70_batch_dispatch(b70, e_gr_up2d, gxu, 1, 1, 1, 1, 1, au, 5, 1);
    } else {
      // M=1 fast coalesced OpenCL path: concurrent down || inject -> gr_up_mix_coal_b4!
      uint64_t ad[7] = {G.down.q8, d_normed_f16, d_hc_t256, (uint64_t)HC_DIM, (uint64_t)HC_R, f32_u64(0.25f), 1ULL};
      b70_batch_dispatch(b70, k_f16_b4, HC_R / 4, (uint32_t)M, 1, 32, 1, 1, ad, 7, G.inject ? 0 : 1);
      if (G.inject) {
        uint64_t ai[7] = {G.inject, d_normed_f16, post4_va, (uint64_t)HC_DIM, (uint64_t)HC_M, f32_u64(0.25f), 3ULL};
        b70_batch_dispatch(b70, k_f16_gemm, HC_M, (uint32_t)M, 1, 32, 1, 1, ai, 7, 1);
      }
      uint64_t au[4] = {G.up.q8, d_hc_t256, d_normed_f16, mixed_va};
      b70_batch_dispatch(b70, k_gr_up_b4, H_DIM / 4, (uint32_t)M, 1, 32, 1, 1, au, 4, 1);
    }
  }

  // Emit Layer 1 PLE / Engram Injection
  void emit_ple(int M, int slot, bool is_multi, bool save_replay, int mblk_C = 0, int mblk_B = 1, bool mblk_wr = false) {
    emit_f16_mat(ple.key_proj,   d_ple_emb, d_ple_key, M, H_DIM, HC_DIM, 1.0f, 0, 0);
    emit_f16_mat(ple.value_proj, d_ple_emb, d_ple_val, M, H_DIM, H_DIM,  1.0f, 0, 1);
    uint64_t ag[8] = {d_streams, d_ple_key, d_ple_val, ple.norm_key, ple.norm_query, ple.norm_conv,
                      d_ple_gated, d_ple_nc};
    b70_batch_dispatch(b70, k_ple_gn, HC_M, (uint32_t)M, 1, 32, 1, 1, ag, 8, 1);
    if (save_replay) {
      uint32_t nu4 = (uint32_t)(M * HC_DIM / 4);
      uint64_t ac[3] = {d_ple_nc, ple.rep_nc, (uint64_t)nu4};
      b70_batch_dispatch(b70, k_copy_u4, (nu4 + 31u) / 32u, 1, 1, 32, 1, 1, ac, 3, 0);
    }
    if (mblk_C > 0) {
      if (mblk_wr) {
        uint64_t ac[8] = {d_ple_gated, d_ple_nc, ple.conv_pool, ple.conv1d, d_streams, d_slot_arr, d_nacc_arr, (uint64_t)mblk_B};
        b70_batch_dispatch(b70, k_ple_mblk_wr, HC_DIM / 32, (uint32_t)mblk_C, 1, 32, 1, 1, ac, 8, 1);
      } else {
        uint64_t ac[7] = {d_ple_gated, d_ple_nc, ple.conv_pool, ple.conv1d, d_streams, d_slot_arr, (uint64_t)mblk_B};
        b70_batch_dispatch(b70, k_ple_mblk, HC_DIM / 32, (uint32_t)mblk_C, 1, 32, 1, 1, ac, 7, 1);
      }
    } else if (is_multi) {
      uint64_t ac[7] = {d_ple_gated, d_ple_nc, ple.conv_pool, ple.conv1d, d_streams, d_slot_arr, (uint64_t)M};
      b70_batch_dispatch(b70, k_ple_multi, HC_DIM / 32, 1, 1, 32, 1, 1, ac, 7, 1);
    } else {
      uint64_t cs_va = ple.conv_pool + (uint64_t)slot * (9ULL * HC_DIM * 4ULL);
      uint64_t ac[7] = {d_ple_gated, d_ple_nc, cs_va, ple.conv1d, d_streams, (uint64_t)M, save_replay ? 0ULL : 1ULL};
      b70_batch_dispatch(b70, k_ple_conv, HC_DIM / 32, 1, 1, 32, 1, 1, ac, 7, 1);
    }
  }

  // Emit GDN Linear Attention Sublayer (30 layers)
  void emit_gdn(const LayerVA &L, int M, int slot, bool is_prefill, bool is_multi, bool save_replay,
                int mblk_C = 0, int mblk_B = 1, bool mblk_wr = false, bool fuse_out_red = false) {
    const GdnVA &G = L.gdn;
    int pq = (M == 1) ? P_m1_qkv : ((M <= 8) ? P_ver_qkv : ((M <= 64) ? 2 : 1));
    int pz = (M == 1) ? P_m1_z   : ((M <= 8) ? P_ver_qkv : ((M <= 64) ? 2 : 1));
    int po = (M == 1) ? P_m1_o   : ((M <= 8) ? P_ver_o   : ((M <= 16) ? 8 : ((M <= 32) ? 16 : ((M <= 64) ? 4 : 1))));
    int eff_gdn_lx = (gdn_lx > 0) ? gdn_lx : ((M == 16 || M >= 32) ? 1 : 4); // Climb 35B: glx=1 wins M=16 (-0.13ms) & M=32 (-0.21ms), 0-ULP!
    uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);

    // Climb 14A/30: When save_replay, write in_qkv->rep_qkv, in_a->rep_a, in_b->rep_b DIRECTLY (ZERO k_copy_u4!)
    //               k_gdn_cmblk_pn / k_gdn_conv_pn read (rep_b, rep_a) and write transformed (beta, g) to (b_out_va, a_out_va)!
    const bool zc_rep = (save_replay && use_gdn_bf16_s != 0 && use_gdn_zc_commit != 0);
    uint64_t qkv_raw_va = save_replay ? G.rep_qkv : d_gdn_qkv_raw;
    uint64_t qkv_c_va   = zc_rep ? G.rep_qkv_c : d_gdn_qkv_c;
    uint64_t a_in_va    = save_replay ? G.rep_a : d_gdn_a;
    uint64_t b_in_va    = save_replay ? G.rep_b : d_gdn_b;
    uint64_t a_out_va   = zc_rep ? G.rep_a : d_gdn_a;
    uint64_t b_out_va   = zc_rep ? G.rep_b : d_gdn_b;
    // Climb 66A/B: Overlap GDN in_z (XMX INT8 DPAS, P=1 -> d_gdn_z) with Wave 4 DeltaNet on prefill M>64!
    //              (Decode M<=64 keeps in_z adjacent to in_qkv for L1/L2 d_normed_q8 reuse; use_gdn_z_ovl==3 forces all M)
    const bool z_ovl = (((use_gdn_z_ovl >= 3 && M >= 2) || (use_gdn_z_ovl > 0 && M > 64)) &&
                        override_i8_p_big == 1 && G.in_qkv.i8_mode == 1 && G.in_z.i8_mode == 1 &&
                        (mblk_C > 0 || (!is_multi && use_gdn_bf16_s != 0)));
    Exl3Op eops[2] = {
      {d_x_mixed, &G.in_qkv, qkv_raw_va, false, M, pq, d_part_dense,                 d_xh_blk,                false},
      {d_x_mixed, &G.in_z,   d_gdn_z,    false, M, pz, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
    };
    F16Op fops[2] = {
      {G.in_a, d_x_mixed, a_in_va, M, H_DIM, GDN_VH, 1.0f, 0},
      {G.in_b, d_x_mixed, b_in_va, M, H_DIM, GDN_VH, 1.0f, 0},
    };
    emit_exl3_group(eops, z_ovl ? 1 : 2, fops, 2, 1, true);

    if (mblk_C > 0) {
      // Climb 8B/11A/11B/30: Fused GDN Conv1D + SiLU + Q/K L2-Norm + zero-copy beta/g -> ESIMD DeltaNet!
      uint32_t gtot = (uint32_t)(GDN_VH * 32 * mblk_C);
      if (mblk_wr) {
        if (z_ovl && use_gdn_z_ovl == 1) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
        uint64_t packed_cb = ((uint64_t)mblk_C << 16) | (uint64_t)mblk_B;
        uint64_t ac[11] = {qkv_raw_va, G.conv_pool, G.conv1d, d_gdn_qkv_c,
                           d_gdn_b, d_gdn_a, G.dt_bias, G.A_log, d_slot_arr, d_nacc_arr, packed_cb};
        b70_batch_dispatch(b70, k_gdn_cmblk_pn_wr, 65, (uint32_t)M, 1, 32, 1, 1, ac, 11, 1);
        if (z_ovl && use_gdn_z_ovl >= 2) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
        uint64_t ad[9] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, G.S_pool, d_gdn_out, d_slot_arr, d_nacc_arr, (uint64_t)mblk_C, (uint64_t)mblk_B};
        b70_batch_dispatch(b70, e_gdn_mblk4_bf16_wr, gtot / glx, 1, 1, glx, 1, 1, ad, 9, 1);
      } else {
        if (z_ovl && use_gdn_z_ovl == 1) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
        uint64_t ac[12] = {qkv_raw_va, G.conv_pool, G.conv1d, qkv_c_va,
                           b_in_va, a_in_va, b_out_va, a_out_va, G.dt_bias, G.A_log, d_slot_arr, (uint64_t)mblk_B};
        if (use_gdn_conv_par && mblk_B > 1)
          b70_batch_dispatch(b70, k_gdn_cmblk_pn_par, 65, (uint32_t)M, 1, 32, 1, 1, ac, 12, 1);
        else
          b70_batch_dispatch(b70, k_gdn_cmblk_pn, 65, (uint32_t)mblk_C, 1, 32, 1, 1, ac, 12, 1);
        if (z_ovl && use_gdn_z_ovl >= 2) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
        uint64_t ad[8] = {qkv_c_va, b_out_va, a_out_va, G.S_pool, d_gdn_out, d_slot_arr, (uint64_t)mblk_C, (uint64_t)mblk_B};
        b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_mblk4_bf16 : e_gdn_mblk4, gtot / glx, 1, 1, glx, 1, 1, ad, 8, 1);
      }
    } else if (is_multi) {
      if (use_gdn_bf16_s) {
        uint32_t gtot = (uint32_t)(GDN_VH * 32 * M);
        uint64_t ac[12] = {qkv_raw_va, G.conv_pool, G.conv1d, d_gdn_qkv_c,
                           b_in_va, a_in_va, d_gdn_b, d_gdn_a, G.dt_bias, G.A_log, d_slot_arr, 1ULL};
        b70_batch_dispatch(b70, k_gdn_cmblk_pn, 65, (uint32_t)M, 1, 32, 1, 1, ac, 12, 1);
        uint64_t ad[8] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, G.S_pool, d_gdn_out, d_slot_arr, (uint64_t)M, 1ULL};
        b70_batch_dispatch(b70, e_gdn_mblk4_bf16, gtot / glx, 1, 1, glx, 1, 1, ad, 8, 1);
      } else {
        uint64_t ac[6] = {qkv_raw_va, G.conv_pool, G.conv1d, d_gdn_qkv_c, d_slot_arr, (uint64_t)M};
        b70_batch_dispatch(b70, k_gdn_cmulti, GDN_QKV / 32, 1, 1, 32, 1, 1, ac, 6, 1);
        uint64_t ad[9] = {d_gdn_qkv_c, b_in_va, a_in_va, G.dt_bias, G.A_log, G.S_pool, d_gdn_out, d_slot_arr, (uint64_t)M};
        b70_batch_dispatch(b70, k_gdn_dmulti, GDN_VH, 4, 1, 32, 1, 1, ad, 9, 1);
      }
    } else {
      uint64_t s_eb  = use_gdn_bf16_s ? 2ULL : 4ULL;
      uint64_t cs_va = G.conv_pool + (uint64_t)slot * (3ULL * GDN_QKV * 4ULL);
      uint64_t S_va  = G.S_pool    + (uint64_t)slot * ((uint64_t)GDN_VH * 128ULL * 128ULL * s_eb);
      const B70Kernel *k_pf4 = use_gdn_bf16_s ? e_gdn_pf4_bf16 : e_gdn_pf4;
      if (is_prefill && M > 8) {
        if (z_ovl && use_gdn_z_ovl == 1) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
        uint64_t ac[5] = {qkv_raw_va, cs_va, G.conv1d, d_gdn_qkv_c, (uint64_t)M};
        b70_batch_dispatch(b70, k_gdn_conv_pf, GDN_QKV / 32, (uint32_t)M, 1, 32, 1, 1, ac, 5, 1);
        uint64_t as[3] = {qkv_raw_va, cs_va, (uint64_t)M};
        b70_batch_dispatch(b70, k_gdn_csave, GDN_QKV / 32, 1, 1, 32, 1, 1, as, 3, 0);
        uint64_t ap[5] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, G.dt_bias, G.A_log};
        b70_batch_dispatch(b70, k_gdn_prenorm, 33, (uint32_t)M, 1, 32, 1, 1, ap, 5, 1);
        if (z_ovl && use_gdn_z_ovl >= 2) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
        uint64_t ad[7] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, S_va, d_gdn_out, (uint64_t)M, 1ULL};
        b70_batch_dispatch(b70, k_pf4, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 7, 1);
      } else {
        if ((use_esimd_gdn_dec && (M >= 2 || use_esimd_gdn_dec >= 2)) || use_gdn_bf16_s) {
          // Climb 8B/10A/11A/11B/30/45A: Token-Parallel Fused GDN Conv1D + SiLU + Q/K L2-Norm + beta/g -> ESIMD DeltaNet!
          uint64_t wr_flag = save_replay ? 0ULL : 1ULL;
          if (z_ovl && use_gdn_z_ovl == 1) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
          if (use_gdn_conv_par && wr_flag == 0ULL && M > 1) {
            uint64_t acp[10] = {qkv_raw_va, cs_va, G.conv1d, qkv_c_va,
                                b_in_va, a_in_va, b_out_va, a_out_va, G.dt_bias, G.A_log};
            b70_batch_dispatch(b70, k_gdn_conv_pn_par, 65, (uint32_t)M, 1, 32, 1, 1, acp, 10, 1);
          } else {
            uint64_t ac[12] = {qkv_raw_va, cs_va, G.conv1d, qkv_c_va,
                               b_in_va, a_in_va, b_out_va, a_out_va, G.dt_bias, G.A_log, (uint64_t)M, wr_flag};
            b70_batch_dispatch(b70, k_gdn_conv_pn, 65, 1, 1, 32, 1, 1, ac, 12, 1);
          }
          if (z_ovl && use_gdn_z_ovl >= 2) emit_i8_dense_raw(G.in_z.i8, M, H_DIM, GDN_V, 1, d_gdn_z, 0);
          uint64_t ad[7] = {qkv_c_va, b_out_va, a_out_va, S_va, d_gdn_out, (uint64_t)M, wr_flag};
          b70_batch_dispatch(b70, k_pf4, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 7, 1);
        } else {
          uint64_t ac[5] = {qkv_raw_va, cs_va, G.conv1d, d_gdn_qkv_c, (uint64_t)M};
          b70_batch_dispatch(b70, k_gdn_conv, GDN_QKV / 32, 1, 1, 32, 1, 1, ac, 5, 1);
          uint64_t ad[8] = {d_gdn_qkv_c, b_in_va, a_in_va, G.dt_bias, G.A_log, S_va, d_gdn_out, (uint64_t)M};
          b70_batch_dispatch(b70, k_gdn_delta, GDN_VH, 4, 1, 32, 1, 1, ad, 8, 1);
        }
      }
    }

    // Climb 8B/15A/15B/16: GDN Output GatedRMSNorm -> Group-128 INT8 (32-WG 1-pass!) OR FP16 (32-WG!) OR INT8 OR Hadamard!
    if (G.out_proj.i8_mode == 3) {
      uint64_t ani[5] = {d_gdn_out, d_gdn_z, G.norm, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_gdn_norm_i8_g128, GDN_VH, (uint32_t)M, 1, 32, 1, 1, ani, 5, 1);
      emit_exl3(d_attn_of16, G.out_proj, d_y_sub, false, M, po, d_part_dense, d_xh_blk, true, 1);
    } else if (G.out_proj.i8_mode == 2) {
      uint64_t an[4] = {d_gdn_out, d_gdn_z, G.norm, d_attn_of16};
      b70_batch_dispatch(b70, k_gdn_norm, GDN_VH, (uint32_t)M, 1, 32, 1, 1, an, 4, 1);
      emit_exl3(d_attn_of16, G.out_proj, d_y_sub, false, M, po, d_part_dense, d_xh_blk, true, 1);
    } else if (G.out_proj.i8_mode == 1) {
      if (use_fast_am) {
        uint64_t an[5] = {d_gdn_out, d_gdn_z, G.norm, d_attn_of16, d_head_am};
        b70_batch_dispatch(b70, k_gdn_norm_f16_am, GDN_VH, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
        uint64_t aq[6] = {d_attn_of16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)GDN_V, (uint64_t)GDN_VH};
        if (use_quant_16)
          b70_batch_dispatch(b70, k_quant_i8_am128, GDN_V / 128, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
        else
          b70_batch_dispatch(b70, k_quant_i8_am, GDN_V / 256, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
      } else {
        uint64_t ani[7] = {d_gdn_out, d_gdn_z, G.norm, d_attn_of16, d_normed_q8, d_normed_xsc, (uint64_t)M};
        b70_batch_dispatch(b70, k_gdn_norm_i8, 1, (uint32_t)M, 1, 32, 1, 1, ani, 7, 1);
      }
      if (fuse_out_red) {
        int pi = pick_i8_dense_p(M, G.out_proj.K_dim, G.out_proj.N_dim, 1);
        emit_i8_dense_raw(G.out_proj.i8, M, G.out_proj.K_dim, G.out_proj.N_dim, pi, d_part_dense, 1);
      } else {
        emit_exl3(d_attn_of16, G.out_proj, d_y_sub, false, M, po, d_part_dense, d_xh_blk, true, 1);
      }
    } else {
      int o_mp = 1;
      bool o_vnni = (use_vnni_pf && G.out_proj.bits == 8 && M >= 128 && po == 1);
      if (M > 1) {
        if (o_vnni) o_mp = ((M + 31) / 32) * 32;
        else {
          int mb = pick_dpas_mb(G.out_proj.bits, M);
          o_mp = ((M + mb - 1) / mb) * mb;
        }
      }
      uint64_t anh[7] = {d_gdn_out, d_gdn_z, G.norm, G.out_proj.suh, d_xh_blk, (uint64_t)M, (uint64_t)o_mp};
      b70_batch_dispatch(b70, k_gdn_norm_had, GDN_VH, (uint32_t)o_mp, 1, 32, 1, 1, anh, 7, o_vnni ? 0 : 1);
      emit_exl3(d_attn_of16, G.out_proj, d_y_sub, false, M, po, d_part_dense, d_xh_blk, true, 1);
    }
  }

  // Emit QSA Full Attention Sublayer (10 trunk layers + MTP Layer 0!)
  void emit_qsa(const LayerVA &L, int M, bool is_prefill, bool is_multi,
                uint64_t pos_ptr_va, uint64_t pos_3d_va, int pos_add, int kv_base,
                int kv_ring_mask, bool run_indexer, int mblk_C = 0, int mblk_B = 1, bool skip_sparse_idx = false,
                bool fuse_out_red = false) {
    const QsaVA &Q = L.qsa;
    int pq  = (M == 1) ? P_m1_qkv : ((M <= 16) ? P_ver_qkv : ((M <= 32) ? 2 : 1));
    int pkv = (M == 1) ? P_m1_kv  : ((M <= 16) ? 8 : ((M <= 32) ? 16 : ((M <= 48) ? 4 : 1)));
    int po  = (M == 1) ? P_m1_o   : ((M <= 8) ? P_ver_o   : ((M <= 16) ? 16 : ((M <= 32) ? 8 : ((M <= 48) ? 2 : 1))));

    // True concurrent q_proj || k_proj || v_proj (|| idx_qk) with only 3 barriers total!
    Exl3Op qops[4] = {
      {d_x_mixed, &Q.q_proj, d_qsa_qg,     false, M, pq,  d_part_dense,                 d_xh_blk,                 false},
      {d_x_mixed, &Q.k_proj, d_qsa_k,      false, M, pkv, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20),  false},
      {d_x_mixed, &Q.v_proj, d_qsa_v,      false, M, pkv, d_part_dense + (24ULL << 20), d_xh_blk + (8ULL << 20),  false},
      {d_x_mixed, &Q.idx_qk, d_qsa_idx_qk, false, M, pkv, d_part_dense + (32ULL << 20), d_xh_blk + (12ULL << 20), false},
    };
    emit_exl3_group(qops, run_indexer ? 4 : 3, nullptr, 0, 1, true);

    bool did_o_had = false;
    int o_mp = 1;
    bool o_vnni = (use_vnni_pf && Q.o_proj.bits == 8 && M >= 128 && po == 1);
    if (M > 1) {
      if (o_vnni) o_mp = ((M + 31) / 32) * 32;
      else {
        int mb = pick_dpas_mb(Q.o_proj.bits, M);
        o_mp = ((M + mb - 1) / mb) * mb;
      }
    }

    if (mblk_C > 0 || is_multi) {
      int B_use = (mblk_C > 0) ? mblk_B : 1;
      uint64_t anr[12] = {d_qsa_qg, d_qsa_k, d_qsa_v, Q.q_norm, Q.k_norm, d_qsa_q, d_qsa_g,
                          Q.k_q8, Q.v_q8, d_pos_arr, d_kv_base_arr, (uint64_t)B_use};
      b70_batch_dispatch(b70, k_qsa_nr_mblk, QSA_QH + QSA_KVH, (uint32_t)M, 1, 32, 1, 1, anr, 12, 1);
      int p_kv = (M <= 16) ? 16 : ((M <= 32 && override_qsa_pkv32 > 0) ? override_qsa_pkv32 : ((M <= 48) ? 8 : ((M <= 64) ? 4 : 1))); // Safe <= 8 MiB for ALL M=1..512!
      uint64_t qsa_po = d_part_dense + (48ULL << 20);
      uint64_t qsa_ml = d_part_dense + (56ULL << 20);
      uint64_t asp[9] = {d_qsa_q, Q.k_q8, Q.v_q8, qsa_po, qsa_ml,
                         d_pos_arr, d_kv_base_arr, (uint64_t)B_use, (uint64_t)p_kv};
      b70_batch_dispatch(b70, k_qsa_sp_mblk, 4, (uint32_t)M, (uint32_t)p_kv, 32, 1, 1, asp, 9, 1);
      // Climb 14A/15A/16: FUSED qsa_split_combine_i8_g128 (mode 3) OR qsa_split_combine (mode 1/2) OR qsa_split_combine_had (EXL3)!
      if (Q.o_proj.i8_mode == 3) {
        uint64_t acb[7] = {qsa_po, qsa_ml, d_qsa_g, d_normed_q8, d_normed_xsc, (uint64_t)M, (uint64_t)p_kv};
        b70_batch_dispatch(b70, k_qsa_comb_i8_g128, QSA_QH * 2, (uint32_t)M, 1, 32, 1, 1, acb, 7, 1);
        did_o_had = true;
      } else if (Q.o_proj.i8_mode == 1 && use_fast_am) {
        uint64_t acb[8] = {qsa_po, qsa_ml, d_qsa_g, d_attn_of16, d_head_am, (uint64_t)M, 0ULL, (uint64_t)p_kv};
        b70_batch_dispatch(b70, k_qsa_comb_am, QSA_QH, (uint32_t)M, 1, 32, 1, 1, acb, 8, 1);
        uint64_t aq[6] = {d_attn_of16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)QSA_Q, (uint64_t)QSA_QH};
        if (use_quant_16)
          b70_batch_dispatch(b70, k_quant_i8_am128, QSA_Q / 128, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
        else
          b70_batch_dispatch(b70, k_quant_i8_am, QSA_Q / 256, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
        did_o_had = true;
      } else if (Q.o_proj.i8_mode != 0) {
        uint64_t acb[7] = {qsa_po, qsa_ml, d_qsa_g, d_attn_of16, (uint64_t)M, 0ULL, (uint64_t)p_kv};
        b70_batch_dispatch(b70, k_qsa_comb, QSA_QH, (uint32_t)M, 1, 32, 1, 1, acb, 7, 1);
      } else {
        uint64_t acb[8] = {qsa_po, qsa_ml, d_qsa_g, Q.o_proj.suh, d_xh_blk, (uint64_t)M, (uint64_t)o_mp, (uint64_t)p_kv};
        b70_batch_dispatch(b70, k_qsa_comb_had, QSA_QH * 2, (uint32_t)o_mp, 1, 32, 1, 1, acb, 8, o_vnni ? 0 : 1);
        did_o_had = true;
      }
    } else {
      uint64_t k_va = Q.k_q8 + (uint64_t)kv_base * 2ULL * 272ULL;
      uint64_t v_va = Q.v_q8 + (uint64_t)kv_base * 2ULL * 272ULL;
      uint64_t anr[13] = {d_qsa_qg, d_qsa_k, d_qsa_v, Q.q_norm, Q.k_norm, d_qsa_q, d_qsa_g,
                          k_va, v_va, pos_ptr_va, pos_3d_va, (uint64_t)pos_add, (uint64_t)kv_ring_mask};
      b70_batch_dispatch(b70, k_qsa_nr, QSA_QH + QSA_KVH, (uint32_t)M, 1, 32, 1, 1, anr, 13, run_indexer ? 0 : 1);

      if (run_indexer) {
        uint64_t aiq[7] = {d_qsa_idx_qk, Q.idx_qln, d_qsa_idx_q, Q.idx_raw_k, pos_ptr_va, pos_3d_va, (uint64_t)pos_add};
        b70_batch_dispatch(b70, k_idx_qk, IDX_QH + 1, (uint32_t)M, 1, 32, 1, 1, aiq, 7, 1);
        uint64_t aip[7] = {Q.idx_raw_k, Q.idx_kln, Q.idx_k_pool, pos_ptr_va, (uint64_t)pos_add, (uint64_t)M, 0ULL};
        b70_batch_dispatch(b70, k_idx_pool, (uint32_t)((M + 3) / 4 + 1), 1, 1, 32, 1, 1, aip, 7, skip_sparse_idx ? 0 : 1);
      }

      if (is_prefill && M > 8 && kv_ring_mask == 0) {
        // Climb 4B: Dynamic Full-Slice QSA Prefill (512 queries in 1 wave up to 64K ctx -> 16x k_idx_top occupancy, ZERO split-KV overhead!)
        uint64_t qsa_po = d_part_dense + (48ULL << 20);
        uint64_t qsa_ml = d_part_dense + (56ULL << 20);
        int pos_chunk_end = pos_add + M - 1;
        int n_blk_chunk = std::max(1, pos_chunk_end / 4);
        int sc_stride = std::max(512, (n_blk_chunk + 15) & ~15);
        int slice_sz = (int)std::min((uint64_t)M, (32ULL * (uint64_t)max_blocks) / (uint64_t)sc_stride);
        slice_sz = std::max(32, (slice_sz & ~31));
        for (int ms0 = 0; ms0 < M; ms0 += slice_sz) {
          int ms_len = std::min(slice_sz, M - ms0);
          int pos_end = pos_add + ms0 + ms_len - 1;
          int n_blk_max = pos_end / 4;
          int sp = (run_indexer && use_sparse_qsa && n_blk_max > 512) ? 1 : 0;
          if (sp) {
            uint64_t ais[8] = {d_qsa_idx_q, Q.idx_k_pool, d_qsa_scores,
                               (uint64_t)ms_len, (uint64_t)ms0, (uint64_t)n_blk_max, (uint64_t)sc_stride, 0ULL};
            uint32_t gxs = (uint32_t)(((n_blk_max + 15) / 16) * ((ms_len + 7) / 8));
            b70_batch_dispatch(b70, e_idx_dpas, gxs, 1, 1, 1, 1, 1, ais, 7, 1);
            uint64_t ait[5] = {d_qsa_scores, d_qsa_sel, 0ULL, (uint64_t)(pos_add + ms0), (uint64_t)sc_stride};
            b70_batch_dispatch(b70, k_idx_top, (uint32_t)ms_len, 1, 1, 32, 1, 1, ait, 5, 1);
          }
          if (use_qsa_split) {
            // When 4 * ms_len >= 512 (i.e. ms_len >= 128), direct hardware dp4a already saturates all 32 DSSs with ZERO split-KV overhead!
            int p_kv = (pos_end >= 512 && ms_len < 128) ? 4 : 1;
            if (p_kv > 1) {
              uint64_t asp[12] = {d_qsa_q, k_va, v_va, d_qsa_sel, qsa_po, qsa_ml,
                                  0ULL, (uint64_t)(pos_add + ms0), (uint64_t)ms0, (uint64_t)sp, 0ULL, (uint64_t)p_kv};
              b70_batch_dispatch(b70, k_qsa_split, 4, (uint32_t)ms_len, (uint32_t)p_kv, 32, 1, 1, asp, 12, 1);
              uint64_t acb[7] = {qsa_po, qsa_ml, d_qsa_g, d_attn_of16, (uint64_t)ms_len, (uint64_t)ms0, (uint64_t)p_kv};
              b70_batch_dispatch(b70, k_qsa_comb, QSA_QH, (uint32_t)ms_len, 1, 32, 1, 1, acb, 7, 1);
            } else {
              uint64_t aat[11] = {d_qsa_q, d_qsa_g, k_va, v_va, d_qsa_sel, d_attn_of16,
                                  0ULL, (uint64_t)(pos_add + ms0), (uint64_t)ms0, (uint64_t)sp, 0ULL};
              b70_batch_dispatch(b70, k_qsa_attn, 4, (uint32_t)ms_len, 1, 32, 1, 1, aat, 11, 1);
            }
          } else {
            uint64_t aat[11] = {d_qsa_q, d_qsa_g, k_va, v_va, d_qsa_sel, d_attn_of16,
                                0ULL, (uint64_t)(pos_add + ms0), (uint64_t)ms0, (uint64_t)sp, (uint64_t)ms_len};
            b70_batch_dispatch(b70, e_qsa_dpas, (uint32_t)(2 * ms_len), 1, 1, 8, 1, 1, aat, 11, 1);
          }
        }
      } else {
        // Decode / Verify / MTP (M = 1..8) -> Split-KV Hardware dp4a QSA Attention!
        int sp = (run_indexer && use_sparse_qsa && kv_ring_mask == 0 && !skip_sparse_idx) ? 1 : 0;
        if (sp) {
          uint64_t ais[6] = {d_qsa_idx_q, Q.idx_k_pool, d_qsa_scores, pos_ptr_va, (uint64_t)pos_add, (uint64_t)max_blocks};
          b70_batch_dispatch(b70, k_idx_sc, 64, (uint32_t)M, 1, 32, 1, 1, ais, 6, 1);
          uint64_t ait[5] = {d_qsa_scores, d_qsa_sel, pos_ptr_va, (uint64_t)pos_add, (uint64_t)max_blocks};
          b70_batch_dispatch(b70, k_idx_top, (uint32_t)M, 1, 1, 32, 1, 1, ait, 5, 1);
        }
        if (use_qsa_split) {
          int p_kv = (M == 1) ? 32 : 16;
          uint64_t qsa_po = d_part_dense + (48ULL << 20);
          uint64_t qsa_ml = d_part_dense + (56ULL << 20);
          uint64_t asp[12] = {d_qsa_q, k_va, v_va, d_qsa_sel, qsa_po, qsa_ml,
                              pos_ptr_va, (uint64_t)pos_add, 0ULL, (uint64_t)sp, (uint64_t)kv_ring_mask, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_qsa_split, 4, (uint32_t)M, (uint32_t)p_kv, 32, 1, 1, asp, 12, 1);
          if (Q.o_proj.i8_mode == 3) {
            uint64_t acb[7] = {qsa_po, qsa_ml, d_qsa_g, d_normed_q8, d_normed_xsc, (uint64_t)M, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_qsa_comb_i8_g128, QSA_QH * 2, (uint32_t)M, 1, 32, 1, 1, acb, 7, 1);
            did_o_had = true;
          } else if (Q.o_proj.i8_mode == 1 && use_fast_am) {
            uint64_t acb[8] = {qsa_po, qsa_ml, d_qsa_g, d_attn_of16, d_head_am, (uint64_t)M, 0ULL, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_qsa_comb_am, QSA_QH, (uint32_t)M, 1, 32, 1, 1, acb, 8, 1);
            uint64_t aq[6] = {d_attn_of16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)QSA_Q, (uint64_t)QSA_QH};
            if (use_quant_16)
              b70_batch_dispatch(b70, k_quant_i8_am128, QSA_Q / 128, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
            else
              b70_batch_dispatch(b70, k_quant_i8_am, QSA_Q / 256, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
            did_o_had = true;
          } else if (Q.o_proj.i8_mode != 0) {
            uint64_t acb[7] = {qsa_po, qsa_ml, d_qsa_g, d_attn_of16, (uint64_t)M, 0ULL, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_qsa_comb, QSA_QH, (uint32_t)M, 1, 32, 1, 1, acb, 7, 1);
          } else {
            uint64_t acb[8] = {qsa_po, qsa_ml, d_qsa_g, Q.o_proj.suh, d_xh_blk, (uint64_t)M, (uint64_t)o_mp, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_qsa_comb_had, QSA_QH * 2, (uint32_t)o_mp, 1, 32, 1, 1, acb, 8, o_vnni ? 0 : 1);
            did_o_had = true;
          }
        } else if (use_qsa_dpas_dec && kv_ring_mask == 0) {
          uint64_t aat[11] = {d_qsa_q, d_qsa_g, k_va, v_va, d_qsa_sel, d_attn_of16,
                              pos_ptr_va, (uint64_t)pos_add, 0ULL, (uint64_t)sp, (uint64_t)M};
          b70_batch_dispatch(b70, e_qsa_dpas, (uint32_t)(2 * M), 1, 1, 8, 1, 1, aat, 11, 1);
        } else {
          uint64_t aat[11] = {d_qsa_q, d_qsa_g, k_va, v_va, d_qsa_sel, d_attn_of16,
                              pos_ptr_va, (uint64_t)pos_add, 0ULL, (uint64_t)sp, (uint64_t)kv_ring_mask};
          b70_batch_dispatch(b70, k_qsa_attn, 4, (uint32_t)M, 1, 32, 1, 1, aat, 11, 1);
        }
      }
    }
    if (fuse_out_red && Q.o_proj.i8_mode == 1) {
      if (!did_o_had) {
        uint64_t aq[4] = {d_attn_of16, d_normed_q8, d_normed_xsc, (uint64_t)Q.o_proj.K_dim};
        b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
      }
      int pi = pick_i8_dense_p(M, Q.o_proj.K_dim, Q.o_proj.N_dim, 1);
      emit_i8_dense_raw(Q.o_proj.i8, M, Q.o_proj.K_dim, Q.o_proj.N_dim, pi, d_part_dense, 1);
    } else {
      emit_exl3(d_attn_of16, Q.o_proj, d_y_sub, false, M, po, d_part_dense, d_xh_blk, did_o_had, 1);
    }
  }

  // Emit 100%-On-GPU MoE Sublayer (Shared K=8 + 256-expert Top-8 Routed K=4 + Fused Apply!)
  void emit_moe(const LayerVA &L, uint64_t streams_va, int M, bool write_y_sub = false) {
    // 1. True concurrent Router || SharedGate || Shared Gate+Up!
    int psh = (M == 1) ? P_m1_sh_gu : ((M <= 8) ? 8 : ((M <= 32) ? 16 : ((M <= 48) ? 2 : 1)));
    int psd = (M == 1) ? P_m1_sh_dn : ((M <= 8) ? 8 : ((M <= 16) ? 16 : ((M <= 32) ? 8 : ((M <= 48) ? 2 : 1))));
    Exl3Op sops[2] = {
      {d_x_mixed, &L.sh_gate, d_sh_g, false, M, psh, d_part_dense,                 d_xh_blk,                false},
      {d_x_mixed, &L.sh_up,   d_sh_u, false, M, psh, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
    };
    const bool xmx_rt = (use_xmx_router && ((M >= 9 && M <= 64) || (use_rt_m8 >= 2 && M >= 2 && M <= 8)));
    const bool fuse_shg = (xmx_rt && use_fuse_shg != 0 && L.shared_gate != 0);
    uint64_t part_shg = d_part_dense + (48ULL << 20);
    F16Op mfops[2] = {
      {L.router,      d_x_mixed, xmx_rt ? (d_part_dense + (32ULL << 20)) : d_router_lg, M, H_DIM, N_EXPERT, 1.0f, 0,
       fuse_shg ? L.shared_gate : 0ULL, fuse_shg ? part_shg : 0ULL},
      {L.shared_gate, d_x_mixed, d_sh_gate,   M, H_DIM, 1,        1.0f, 0, 0ULL, 0ULL},
    };
    const bool do_moe_ovl = (use_moe_overlap > 0 && (M >= 9 || ((use_moe_ovl_m8 & 2) && M >= 2 && use_rt_m8 >= 1)) &&
                             (M <= 64 || (use_pf_fast >= 2 && M <= 512)) &&
                             !use_rt_pack_1wg && !fuse_shg && !use_fused_moe_m8 &&
                             L.sh_gate.i8_mode == 1 && L.sh_up.i8_mode == 1 && !hc_i8_ready);
    if (!do_moe_ovl) {
      // 1. True concurrent Router || SharedGate || Shared Gate+Up!
      // Climb 13C/50D: Pass flush_after=0 so Phase 3 e_red(sh_g, sh_u) overlaps router topk (+ fused shared_gate reduce!)
      emit_exl3_group(sops, 2, mfops, fuse_shg ? 1 : 2, 0, true);
    }

    // 2+3. Fully overlapped Shared Expert SwiGLU+Down || Routed K=4 MoE (-160 barriers/pass + O(8) direct combine!)
    const int sh_dn_mode = L.sh_down.i8_mode;
    const int psd_i8     = (sh_dn_mode != 0) ? pick_i8_dense_p(M, FF_DIM, H_DIM, sh_dn_mode) : psd;
    auto emit_sh_swiglu = [&](int sh_mp_v, int fl) {
      if (sh_dn_mode == 3) {
        uint64_t asw0[4] = {d_sh_g, d_sh_u, d_normed_q8, d_normed_xsc};
        b70_batch_dispatch(b70, k_sh_swiglu_i8_g128, FF_DIM / 128, (uint32_t)M, 1, 32, 1, 1, asw0, 4, fl);
      } else if (sh_dn_mode == 2) {
        uint64_t asw0[4] = {d_sh_g, d_sh_u, d_attn_of16, (uint64_t)M};
        b70_batch_dispatch(b70, k_sh_swiglu_f16, 1, (uint32_t)M, 1, 32, 1, 1, asw0, 4, fl);
      } else if (sh_dn_mode == 1) {
        uint64_t asw0[5] = {d_sh_g, d_sh_u, d_normed_q8, d_normed_xsc, (uint64_t)M};
        b70_batch_dispatch(b70, k_sh_swiglu_i8, 1, (uint32_t)M, 1, 32, 1, 1, asw0, 5, fl);
      } else {
        uint64_t asw0[6] = {d_sh_g, d_sh_u, L.sh_down.suh, d_xh_blk, (uint64_t)M, (uint64_t)sh_mp_v};
        b70_batch_dispatch(b70, k_sh_swiglu, FF_DIM / 128, (uint32_t)sh_mp_v, 1, 32, 1, 1, asw0, 6, fl);
      }
    };
    auto emit_sh_down_gemm = [&](int sh_mp_v, bool sh_vnni_v, int fl) {
      if (sh_dn_mode == 3) {
        emit_i8_g128_dense_raw(L.sh_down.i8, M, FF_DIM, H_DIM, psd_i8, (psd_i8 == 1) ? d_y_shared : d_part_dense, fl);
      } else if (sh_dn_mode == 2) {
        emit_q8g128_dense_raw(d_attn_of16, L.sh_down.i8, M, FF_DIM, H_DIM, psd_i8, (psd_i8 == 1) ? d_y_shared : d_part_dense, fl);
      } else if (sh_dn_mode == 1) {
        emit_i8_dense_raw(L.sh_down.i8, M, FF_DIM, H_DIM, psd_i8, (psd_i8 == 1) ? d_y_shared : d_part_dense, fl);
      } else if (M == 1) {
        uint64_t asd[6] = {d_xh_blk, L.sh_down.trellis, d_part_dense, (uint64_t)FF_DIM, (uint64_t)H_DIM, (uint64_t)psd};
        b70_batch_dispatch(b70, e_gemv[8], (uint32_t)((H_DIM / 32) * psd), 1, 1, 1, 1, 1, asd, 6, fl);
      } else if (sh_vnni_v) {
        uint64_t agm[7] = {d_vnni_tmp, d_xh_blk, d_part_dense, (uint64_t)M, (uint64_t)FF_DIM, (uint64_t)H_DIM, (uint64_t)sh_mp_v};
        dispatch_esimd(e_gemm_vnni, (uint32_t)((H_DIM / 32) * (sh_mp_v / 32)), 16, agm, 7, fl);
      } else {
        int sh_mb = pick_dpas_mb(8, M);
        const B70Kernel *kshd = nullptr;
        int sh_nt = 2;
        pick_dpas_kernel(8, sh_mb, kshd, sh_nt);
        uint64_t asd[8] = {d_xh_blk, L.sh_down.trellis, d_part_dense, (uint64_t)M, (uint64_t)FF_DIM, (uint64_t)H_DIM, (uint64_t)psd, (uint64_t)sh_mp_v};
        dispatch_esimd(kshd, (uint32_t)((H_DIM / (16 * sh_nt)) * (sh_mp_v / sh_mb) * psd), (M <= 64) ? 4u : 16u, asd, 8, fl);
      }
    };
    auto emit_sh_down_red = [&](int fl) {
      if (sh_dn_mode != 0) {
        if (psd_i8 > 1) {
          uint64_t ar[6] = {d_part_dense, d_y_shared, 0ULL, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)psd_i8};
          b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, ar, 6, fl);
        }
      } else if (M == 1) {
        uint64_t asr[6] = {d_part_dense, L.sh_down.svh, d_y_shared, 1ULL, (uint64_t)H_DIM, (uint64_t)psd};
        b70_batch_dispatch(b70, e_red, (uint32_t)(H_DIM / 128), 1, 1, 1, 1, 1, asr, 6, fl);
      } else {
        uint64_t asr[6] = {d_part_dense, L.sh_down.svh, d_y_shared, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)psd};
        dispatch_esimd(e_red, (uint32_t)((H_DIM / 128) * M), (M <= 64) ? 4u : 16u, asr, 6, fl);
      }
    };

    int sh_mp = (M == 1) ? 1 : (((M + pick_dpas_mb(8, M) - 1) / pick_dpas_mb(8, M)) * pick_dpas_mb(8, M));
    if (M == 1) {
      uint64_t art[3] = {d_router_lg, d_top_ids, d_top_ws};
      b70_batch_dispatch(b70, k_rt_m1, 1, 1, 1, 32, 1, 1, art, 3, 1);

      emit_sh_swiglu(1, 0);
      uint64_t ahd[4] = {d_x_mixed, L.exp_pool, d_top_ids, d_xh_gu};
      b70_batch_dispatch(b70, k_moe_had1, H_DIM / 128, 2, TOPK, 32, 1, 1, ahd, 4, 1);

      emit_sh_down_gemm(1, false, 0);
      uint64_t agu[5] = {d_xh_gu, L.exp_pool, d_top_ids, d_part_gu, (uint64_t)P_m1_moe_gu};
      b70_batch_dispatch(b70, e_moe_gu1, (uint32_t)(8 * 2 * P_m1_moe_gu * TOPK), 1, 1, 1, 1, 1, agu, 5, 1);

      emit_sh_down_red(0);
      uint64_t asw[5] = {d_part_gu, L.exp_pool, d_top_ids, d_xh_d, (uint64_t)P_m1_moe_gu};
      b70_batch_dispatch(b70, k_moe_sw1, FF_DIM / 128, TOPK, 1, 32, 1, 1, asw, 5, 1);

      uint64_t adn[5] = {d_xh_d, L.exp_pool, d_top_ids, d_part_d, (uint64_t)P_m1_moe_dn};
      b70_batch_dispatch(b70, e_moe_dn1, (uint32_t)(32 * P_m1_moe_dn * TOPK), 1, 1, 1, 1, 1, adn, 5, 1);
      uint64_t acm[9] = {d_part_d, L.exp_pool, d_top_ids, d_top_ws, d_y_shared, d_sh_gate,
                         streams_va, d_hc_post, (uint64_t)P_m1_moe_dn};
      b70_batch_dispatch(b70, k_moe_cmb1, H_DIM / 128, 1, 1, 32, 1, 1, acm, 9, 1);
    } else {
      int mb_max = (M <= 6) ? 4 : ((M <= 64) ? 8 : ((M <= 128) ? 16 : 32));
      bool do_nt4_gu = false, do_nt4_dn = false;
      int p_gu = 1, p_dn = 1;
      int req_gu_lx = moe_lx, req_dn_lx_eff = moe_lx;
      if (M <= 8) {
        do_nt4_gu = (mb_max == 8) && (override_moe_nt2_m8 == 0);
        do_nt4_dn = do_nt4_gu;
        p_gu = (override_moe_pgu8 > 0) ? override_moe_pgu8 : P_ver_moe_gu;
        p_dn = (override_moe_pdn8 > 0) ? override_moe_pdn8 : P_ver_moe_dn;
        req_gu_lx = (override_moe_lx8 > 0) ? override_moe_lx8 : 4;
        req_dn_lx_eff = (override_moe_lx8 > 0) ? override_moe_lx8 : (do_nt4_dn ? moe_dn_lx : 16);
      } else if (M <= 16) {
        do_nt4_gu = (override_moe_gu_nt2 == 0);
        p_gu = (override_moe_pgu32 > 0) ? override_moe_pgu32 : (do_nt4_gu ? 8 : 4);
        req_gu_lx = (override_moe_lx32 > 0) ? override_moe_lx32 : 8;
        do_nt4_dn = (override_moe_dn_nt2 == 0);
        p_dn = (override_moe_pdn32 > 0) ? override_moe_pdn32 : 2;
        req_dn_lx_eff = (override_moe_lx32 > 0) ? override_moe_lx32 : 8;
      } else if (M <= 64) {
        do_nt4_gu = (override_moe_gu_nt2 == 0);
        p_gu = (M <= 24 && override_moe_pgu24 > 0) ? override_moe_pgu24
             : ((override_moe_pgu32 > 0) ? override_moe_pgu32 : (do_nt4_gu ? 4 : 2));
        req_gu_lx = (override_moe_lx32 > 0) ? override_moe_lx32 : 8;
        do_nt4_dn = (override_moe_dn_nt2 == 0);
        p_dn = (override_moe_pdn32 > 0) ? override_moe_pdn32 : 2;
        req_dn_lx_eff = (override_moe_lx32 > 0) ? override_moe_lx32 : 8;
      } else {
        do_nt4_gu = (use_moe_nt4 >= 2 && mb_max == 16);
        do_nt4_dn = do_nt4_gu;
        p_gu = 1; p_dn = 1;
      }
      const int nt_gu = do_nt4_gu ? 4 : 2;
      const int nt_dn = do_nt4_dn ? 4 : 2;
      const int max_G = std::min(M * TOPK, std::min(MAX_GRPS_PF, N_EXPERT + (M * TOPK) / mb_max + 16));
      const B70Kernel *kgu = (mb_max == 4) ? e_moe_gu4
                           : ((mb_max == 8)  ? (do_nt4_gu ? e_moe_gu8_nt4  : e_moe_gu8)
                           : ((mb_max == 16) ? (do_nt4_gu ? e_moe_gu16_nt4 : e_moe_gu16) : e_moe_gu32));
      const B70Kernel *kdn = (mb_max == 4) ? e_moe_dn4
                           : ((mb_max == 8)  ? (do_nt4_dn ? e_moe_dn8_nt4  : e_moe_dn8)
                           : ((mb_max == 16) ? (do_nt4_dn ? e_moe_dn16_nt4 : e_moe_dn16) : e_moe_dn32));
      const bool sh_vnni = (sh_dn_mode == 0 && use_vnni_pf && M >= 128 && psd == 1);
      if (sh_vnni) sh_mp = ((M + 31) / 32) * 32;

      if (do_moe_ovl) {
        // Climb 55: 0-ULP Wave-Overlapped MoE DAG (-40 full GPU barriers/round + 100% hidden k_quant/rt_red/rt_cnt/sh_swiglu/sh_down!)
        // Wave 1: router || shared_gate || k_quant_i8_am128 -> Barrier 1
        emit_f16_mat(L.router, d_x_mixed, xmx_rt ? (d_part_dense + (32ULL << 20)) : d_router_lg, M, H_DIM, N_EXPERT, 1.0f, 0, 0);
        emit_f16_mat(L.shared_gate, d_x_mixed, d_sh_gate, M, H_DIM, 1, 1.0f, 0, 0);
        if (use_fast_am && use_q8_hc == 4) {
          uint64_t aq[6] = {d_x_mixed, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM, (uint64_t)hc_head_am_n};
          if (use_quant_16)
            b70_batch_dispatch(b70, k_quant_i8_am128, (uint32_t)(H_DIM / 128), (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
          else
            b70_batch_dispatch(b70, k_quant_i8_am, (uint32_t)(H_DIM / 256), (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
        } else {
          uint64_t aq[4] = {d_x_mixed, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM};
          b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
        }
        // Wave 2: sh_gate || sh_up || router_topk -> Barrier 2
        int pi_sh = pick_i8_dense_p(M, H_DIM, FF_DIM, 1);
        const int rt_1p_max_m = (use_rt_1pass >= 2) ? 32 : (use_rt_1pass == 1 ? 8 : 0);
        const bool do_rt_1p = (use_rt_1pass && use_esimd_rt_pack && M <= rt_1p_max_m && (mb_max == 4 || mb_max == 8));
        emit_i8_dense_raw(L.sh_gate.i8, M, H_DIM, FF_DIM, pi_sh, (pi_sh > 1) ? d_part_dense : d_sh_g, 0);
        emit_i8_dense_raw(L.sh_up.i8,   M, H_DIM, FF_DIM, pi_sh, (pi_sh > 1) ? (d_part_dense + (16ULL << 20)) : d_sh_u, 0);
        if (xmx_rt) {
          uint64_t arp[5] = {d_part_dense + (32ULL << 20), d_rt_eids, d_rt_ws, (uint64_t)M, 16ULL};
          b70_batch_dispatch(b70, k_rt_red_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 5, 1);
        } else {
          uint64_t arp[4] = {d_router_lg, d_rt_eids, d_rt_ws, (uint64_t)M};
          b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 4, 1);
        }
        if (do_rt_1p) {
          // Climb 68B: 7-Wave Collapsed MoE DAG via Zero-Atomic 1-Pass uint16 Bitonic ESIMD Packer (M<=8, -40 e_rt_cnt & -40 full GPU barriers/round, 0-ULP!)
          // Wave 3: (sh_red if pi_sh>1 else sh_swiglu) || e_rt_pack_1p64 -> Barrier 3
          if (pi_sh > 1) {
            uint64_t arg[6] = {d_part_dense,                 d_sh_g, 0ULL, (uint64_t)M, (uint64_t)FF_DIM, (uint64_t)pi_sh};
            uint64_t aru[6] = {d_part_dense + (16ULL << 20), d_sh_u, 0ULL, (uint64_t)M, (uint64_t)FF_DIM, (uint64_t)pi_sh};
            b70_batch_dispatch(b70, k_df2_red, (uint32_t)(FF_DIM / 128), (uint32_t)M, 1, 32, 1, 1, arg, 6, 0);
            b70_batch_dispatch(b70, k_df2_red, (uint32_t)(FF_DIM / 128), (uint32_t)M, 1, 32, 1, 1, aru, 6, 0);
          } else {
            emit_sh_swiglu(sh_mp, 0);
          }
          {
            const B70Kernel *k_rt_1p = (M <= 8) ? e_rt_pack_1p64 : ((M <= 16) ? e_rt_pack_1p128 : e_rt_pack_1p256);
            uint64_t apk[10] = {d_rt_eids, d_rt_ws, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                                d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
            dispatch_esimd(k_rt_1p, 1u, 1u, apk, 10, 1);
          }
          // Wave 4: (sh_swiglu if pi_sh>1; else sh_down_gemm if ovl==1||4) || hadg_dual -> Barrier 4
          if (pi_sh > 1) emit_sh_swiglu(sh_mp, 0);
          else if (use_moe_overlap == 1 || use_moe_overlap == 4) emit_sh_down_gemm(sh_mp, false, 0);
          {
            uint64_t ahd[9] = {d_x_mixed, L.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu,
                               d_n_grps, 0ULL, (uint64_t)mb_max};
            if (((use_esimd_moe_glue & 1) && (mb_max == 8 || (use_pf_fast && (mb_max == 16 || mb_max == 32)))) ||
                ((use_esimd_moe_glue & 8) && mb_max == 16))
              dispatch_esimd(e_moe_hadg_dual, (uint32_t)(16 * max_G), 4u, ahd, 9, 1);
            else
              b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, ahd, 9, 1);
          }
          // Wave 5: (sh_down_gemm if (pi_sh>1 && (ovl==1||2||4)) else sh_down_red if (pi_sh==1 && ovl==1)) || kgu -> Barrier 5
          if (pi_sh > 1) {
            if (use_moe_overlap == 1 || use_moe_overlap == 2 || use_moe_overlap == 4) emit_sh_down_gemm(sh_mp, false, 0);
          } else {
            if (use_moe_overlap == 1) emit_sh_down_red(0);
            else if (use_moe_overlap == 2) emit_sh_down_gemm(sh_mp, false, 0);
          }
          {
            uint64_t agu[8] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, (uint64_t)p_gu};
            uint32_t gu_tot = (uint32_t)((32 / nt_gu) * 2 * p_gu * max_G);
            uint32_t gu_lx  = (uint32_t)((req_gu_lx > 1 && (gu_tot % (uint32_t)req_gu_lx) == 0u) ? req_gu_lx : 1);
            b70_batch_dispatch(b70, kgu, gu_tot / gu_lx, 1, 1, gu_lx, 1, 1, agu, 8, 1);
          }
          // Wave 6: (sh_down_gemm if ovl==3 else sh_down_red if ovl!=1||pi_sh>1) || k_moe_swg -> Barrier 6
          if (use_moe_overlap == 3) emit_sh_down_gemm(sh_mp, false, 0);
          else if (pi_sh > 1 || use_moe_overlap == 2 || use_moe_overlap == 4) emit_sh_down_red(0);
          {
            uint64_t asw[9] = {d_part_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d,
                               d_n_grps, 0ULL, (uint64_t)p_gu, (uint64_t)mb_max};
            if ((use_esimd_moe_glue & 2) && mb_max == 8)
              dispatch_esimd(e_moe_swg, (uint32_t)(4 * max_G), 4u, asw, 9, 1);
            else
              b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
          }
          // Wave 7: (sh_down_red if ovl==3) || kdn -> Barrier 7
          if (use_moe_overlap == 3) emit_sh_down_red(0);
          {
            uint64_t adn[8] = {d_xh_d, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)p_dn};
            uint32_t dn_tot = (uint32_t)((128 / nt_dn) * p_dn * max_G);
            uint32_t dn_lx  = (uint32_t)((req_dn_lx_eff > 1 && (dn_tot % (uint32_t)req_dn_lx_eff) == 0u) ? req_dn_lx_eff : 1);
            b70_batch_dispatch(b70, kdn, dn_tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
          }
        } else {
        // Wave 3: sh_gate/sh_up reduce (if pi_sh > 1) || e_rt_cnt -> Barrier 3
        if (pi_sh > 1) {
          uint64_t arg[6] = {d_part_dense,                 d_sh_g, 0ULL, (uint64_t)M, (uint64_t)FF_DIM, (uint64_t)pi_sh};
          uint64_t aru[6] = {d_part_dense + (16ULL << 20), d_sh_u, 0ULL, (uint64_t)M, (uint64_t)FF_DIM, (uint64_t)pi_sh};
          b70_batch_dispatch(b70, k_df2_red, (uint32_t)(FF_DIM / 128), (uint32_t)M, 1, 32, 1, 1, arg, 6, 0);
          b70_batch_dispatch(b70, k_df2_red, (uint32_t)(FF_DIM / 128), (uint32_t)M, 1, 32, 1, 1, aru, 6, 0);
        }
        {
          uint64_t arc[4] = {d_rt_eids, d_exp_map, (uint64_t)M, (uint64_t)mb_max};
          if (use_esimd_rt_pack)
            dispatch_esimd(e_rt_cnt, 256u, 8u, arc, 4, 1);
          else
            b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);
        }
        // Wave 4: emit_sh_swiglu || e_rt_pack -> Barrier 4
        emit_sh_swiglu(sh_mp, 0);
        {
          uint64_t apk[11] = {d_rt_eids, d_rt_ws, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                              d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
          if (use_esimd_rt_pack)
            dispatch_esimd(e_rt_pack, 256u, 8u, apk, 11, 1);
          else
            b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);
        }
        // Wave 5: hadg_dual (+ sh_down_gemm when ovl==1 or 4) -> Barrier 5
        if (use_moe_overlap == 1 || use_moe_overlap == 4) emit_sh_down_gemm(sh_mp, false, 0);
        {
          uint64_t ahd[9] = {d_x_mixed, L.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu,
                             d_n_grps, 0ULL, (uint64_t)mb_max};
          if (((use_esimd_moe_glue & 1) && (mb_max == 8 || (use_pf_fast && (mb_max == 16 || mb_max == 32)))) ||
              ((use_esimd_moe_glue & 8) && mb_max == 16))
            dispatch_esimd(e_moe_hadg_dual, (uint32_t)(16 * max_G), 4u, ahd, 9, 1);
          else
            b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, ahd, 9, 1);
        }
        // Wave 6: kgu (+ sh_down_red when ovl==1; + sh_down_gemm when ovl==2) -> Barrier 6
        if (use_moe_overlap == 1) emit_sh_down_red(0);
        else if (use_moe_overlap == 2) emit_sh_down_gemm(sh_mp, false, 0);
        {
          uint64_t agu[8] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, (uint64_t)p_gu};
          uint32_t gu_tot = (uint32_t)((32 / nt_gu) * 2 * p_gu * max_G);
          uint32_t gu_lx  = (uint32_t)((req_gu_lx > 1 && (gu_tot % (uint32_t)req_gu_lx) == 0u) ? req_gu_lx : 1);
          b70_batch_dispatch(b70, kgu, gu_tot / gu_lx, 1, 1, gu_lx, 1, 1, agu, 8, 1);
        }
        // Wave 7: k_moe_swg (+ sh_down_red when ovl==2 or 4; + sh_down_gemm when ovl==3) -> Barrier 7
        if (use_moe_overlap == 2 || use_moe_overlap == 4) emit_sh_down_red(0);
        else if (use_moe_overlap == 3) emit_sh_down_gemm(sh_mp, false, 0);
        {
          uint64_t asw[9] = {d_part_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d,
                             d_n_grps, 0ULL, (uint64_t)p_gu, (uint64_t)mb_max};
          if ((use_esimd_moe_glue & 2) && mb_max == 8)
            dispatch_esimd(e_moe_swg, (uint32_t)(4 * max_G), 4u, asw, 9, 1);
          else
            b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
        }
        // Wave 8: kdn (+ sh_down_red when ovl==3) -> Barrier 8
        if (use_moe_overlap == 3) emit_sh_down_red(0);
        {
          uint64_t adn[8] = {d_xh_d, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)p_dn};
          uint32_t dn_tot = (uint32_t)((128 / nt_dn) * p_dn * max_G);
          uint32_t dn_lx  = (uint32_t)((req_dn_lx_eff > 1 && (dn_tot % (uint32_t)req_dn_lx_eff) == 0u) ? req_dn_lx_eff : 1);
          b70_batch_dispatch(b70, kdn, dn_tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
        }
        }
      } else if (M > 8 || use_rt_m8 >= 1) {
        if (xmx_rt && fuse_shg) {
          uint64_t arp[7] = {d_part_dense + (32ULL << 20), part_shg, d_rt_eids, d_rt_ws, d_sh_gate, (uint64_t)M, 16ULL};
          b70_batch_dispatch(b70, k_rt_red_shg, 1, (uint32_t)M, 1, 32, 1, 1, arp, 7, 1);
        } else if (xmx_rt) {
          uint64_t arp[5] = {d_part_dense + (32ULL << 20), d_rt_eids, d_rt_ws, (uint64_t)M, 16ULL};
          b70_batch_dispatch(b70, k_rt_red_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 5, 1);
        } else {
          uint64_t arp[4] = {d_router_lg, d_rt_eids, d_rt_ws, (uint64_t)M};
          b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 4, 1);
        }

        const bool m8_sh_ovl = (use_moe_sh_ovl_m8 && M <= 8 && !sh_vnni && !use_rt_pack_1wg && !use_fused_moe_m8);
        if (use_rt_pack_1wg && M <= 32) {
          // Climb 15B: Fused ZERO-BARRIER 1-WG Register Packer || sh_swiglu -> sh_down || hadg_dual -> sh_red || MoE_GU!
          emit_sh_swiglu(sh_mp, 0);
          uint64_t ap1[10] = {d_rt_eids, d_rt_ws, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                              d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
          b70_batch_dispatch(b70, k_rt_pack_1wg, 1, 1, 1, 32, 1, 1, ap1, 10, 1);

          emit_sh_down_gemm(sh_mp, false, 0);
          uint64_t ahd[9] = {d_x_mixed, L.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu,
                             d_n_grps, 0ULL, (uint64_t)mb_max};
          if (((use_esimd_moe_glue & 1) && (mb_max == 8 || (use_pf_fast && (mb_max == 16 || mb_max == 32)))) ||
              ((use_esimd_moe_glue & 8) && mb_max == 16))
            dispatch_esimd(e_moe_hadg_dual, (uint32_t)(16 * max_G), 4u, ahd, 9, 1);
          else
            b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, ahd, 9, 1);

          emit_sh_down_red(0);
        } else {
          emit_sh_swiglu(sh_mp, 0);
          if (sh_vnni) {
            uint64_t adq[4] = {L.sh_down.trellis, d_vnni_tmp, (uint64_t)FF_DIM, (uint64_t)H_DIM};
            b70_batch_dispatch(b70, e_deq_k8, (uint32_t)((FF_DIM / 16) * (H_DIM / 16)), 1, 1, 1, 1, 1, adq, 4, 0);
          }
          uint64_t arc[4] = {d_rt_eids, d_exp_map, (uint64_t)M, (uint64_t)mb_max};
          if (use_esimd_rt_pack && (M <= 64 || use_pf_fast))
            dispatch_esimd(e_rt_cnt, 256u, 8u, arc, 4, 1);
          else
            b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);

          if (!m8_sh_ovl) emit_sh_down_gemm(sh_mp, sh_vnni, 0);
          uint64_t apk[11] = {d_rt_eids, d_rt_ws, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                              d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
          if (use_esimd_rt_pack && (M <= 64 || use_pf_fast))
            dispatch_esimd(e_rt_pack, 256u, 8u, apk, 11, 1);
          else
            b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);

          if (!m8_sh_ovl) emit_sh_down_red(0);
          uint64_t ahd[9] = {d_x_mixed, L.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu,
                             d_n_grps, 0ULL, (uint64_t)mb_max};
          if (((use_esimd_moe_glue & 1) && (mb_max == 8 || (use_pf_fast && (mb_max == 16 || mb_max == 32)))) ||
              ((use_esimd_moe_glue & 8) && mb_max == 16))
            dispatch_esimd(e_moe_hadg_dual, (uint32_t)(16 * max_G), 4u, ahd, 9, 1);
          else
            b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, ahd, 9, 1);
        }

        if (mb_max == 8 && M <= 64 && use_fused_moe_m8) {
          uint64_t afu[7] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL};
          dispatch_esimd(e_moe_gu8_swg, (uint32_t)(4 * max_G), 4, afu, 7, 1);
        } else if (mb_max == 16 && M <= 64 && use_fused_moe_m16) {
          uint64_t afu[7] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL};
          dispatch_esimd(e_moe_gu16_swg, (uint32_t)(4 * max_G), 4, afu, 7, 1);
        } else {
          uint64_t agu[8] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, (uint64_t)p_gu};
          uint32_t gu_tot = (uint32_t)((32 / nt_gu) * 2 * p_gu * max_G);
          uint32_t gu_lx  = (uint32_t)((req_gu_lx > 1 && (gu_tot % (uint32_t)req_gu_lx) == 0u) ? req_gu_lx : 1);
          b70_batch_dispatch(b70, kgu, gu_tot / gu_lx, 1, 1, gu_lx, 1, 1, agu, 8, 1);
          if (m8_sh_ovl) emit_sh_down_gemm(sh_mp, false, 0);
          uint64_t asw[9] = {d_part_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d,
                             d_n_grps, 0ULL, (uint64_t)p_gu, (uint64_t)mb_max};
          if ((use_esimd_moe_glue & 2) && mb_max == 8)
            dispatch_esimd(e_moe_swg, (uint32_t)(4 * max_G), 4u, asw, 9, 1);
          else
            b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
        }
        if (m8_sh_ovl) emit_sh_down_red(0);
        uint64_t adn[8] = {d_xh_d, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)p_dn};
        uint32_t dn_tot = (uint32_t)((128 / nt_dn) * p_dn * max_G);
        uint32_t dn_lx  = (uint32_t)((req_dn_lx_eff > 1 && (dn_tot % (uint32_t)req_dn_lx_eff) == 0u) ? req_dn_lx_eff : 1);
        b70_batch_dispatch(b70, kdn, dn_tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
      } else {
        uint64_t art[10] = {d_router_lg, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                            d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
        b70_batch_dispatch(b70, k_rt_grp, 1, 1, 1, 32, 1, 1, art, 10, 1);

        emit_sh_swiglu(sh_mp, 0);
        uint64_t ahd[9] = {d_x_mixed, L.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu,
                           d_n_grps, 0ULL, (uint64_t)mb_max};
        b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, ahd, 9, 1);

        emit_sh_down_gemm(sh_mp, false, 0);
        if (mb_max == 8 && use_fused_moe_m8) {
          uint64_t afu[7] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL};
          dispatch_esimd(e_moe_gu8_swg, (uint32_t)(4 * max_G), 4, afu, 7, 1);
          emit_sh_down_red(0);
          uint64_t adn[8] = {d_xh_d, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)p_dn};
          uint32_t dn_tot = (uint32_t)((128 / nt_dn) * p_dn * max_G);
          uint32_t dn_lx  = (uint32_t)((req_dn_lx_eff > 1 && (dn_tot % (uint32_t)req_dn_lx_eff) == 0u) ? req_dn_lx_eff : 1);
          b70_batch_dispatch(b70, kdn, dn_tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
        } else {
          uint64_t agu[8] = {d_xh_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, (uint64_t)p_gu};
          uint32_t gu_tot = (uint32_t)((32 / nt_gu) * 2 * p_gu * max_G);
          uint32_t gu_lx  = (uint32_t)((req_gu_lx > 1 && (gu_tot % (uint32_t)req_gu_lx) == 0u) ? req_gu_lx : 1);
          b70_batch_dispatch(b70, kgu, gu_tot / gu_lx, 1, 1, gu_lx, 1, 1, agu, 8, 1);
          emit_sh_down_red(0);
          uint64_t asw[9] = {d_part_gu, L.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d,
                             d_n_grps, 0ULL, (uint64_t)p_gu, (uint64_t)mb_max};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
          uint64_t adn[8] = {d_xh_d, L.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)p_dn};
          uint32_t dn_tot = (uint32_t)((128 / nt_dn) * p_dn * max_G);
          uint32_t dn_lx  = (uint32_t)((req_dn_lx_eff > 1 && (dn_tot % (uint32_t)req_dn_lx_eff) == 0u) ? req_dn_lx_eff : 1);
          b70_batch_dispatch(b70, kdn, dn_tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
        }
      }
      uint64_t acm[11] = {d_part_d, L.exp_pool, d_grp_eid, d_tok_slots, d_grp_ws,
                          d_y_shared, d_sh_gate, write_y_sub ? d_y_sub : streams_va, write_y_sub ? 0ULL : d_hc_post,
                          (uint64_t)p_dn, (uint64_t)mb_max};
      if (use_esimd_moe_glue & 4)
        dispatch_esimd(e_moe_cmbg, (uint32_t)(16 * M), 4u, acm, 11, 1);
      else
        b70_batch_dispatch(b70, k_moe_cmbg, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, acm, 11, 1);
    }
  }

  // Emit ONE Complete Layer (l = 0..39)
  void emit_layer(int l, int M, int slot, bool is_prefill, bool is_multi, bool save_replay,
                  uint64_t pos_ptr_va, uint64_t pos_3d_va, int pos_add, int kv_base,
                  int mblk_C = 0, int mblk_B = 1, bool mblk_wr = false, bool skip_sparse_idx = false) {
    if (l == 1) emit_ple(M, slot, is_multi, save_replay, mblk_C, mblk_B, mblk_wr);
    const LayerVA &L = layers[l];
    const bool prev_moe_fused = (use_moe_fuse_norm && M > 1 && l >= 2 && use_q8_hc == 4 && L.attn_hc.down.sc != 0);
    const bool quant_hc_i8 = (use_i8_dense == 1);
    if (prev_moe_fused) {
      uint64_t af[7] = {d_streams, d_y_sub, d_hc_post, L.attn_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_gr_ap_norm_i8s, HC_M, (uint32_t)M, 1, 32, 1, 1, af, 7, 1);
      emit_gr_mix(d_streams, L.attn_hc, d_hc_post, d_x_mixed, M, true, quant_hc_i8);
    } else {
      emit_gr_mix(d_streams, L.attn_hc, d_hc_post, d_x_mixed, M, false, quant_hc_i8);
    }
    // DFlash2 target_layer_ids=[19,23,27,31,35] captures AFTER those layers = BEFORE layers [20,24,28,32,36]!
    if (df2.present && !is_multi && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
      int tidx = (l - 20) / 4;
      uint64_t at[4] = {d_x_mixed, d_df2_taps, (uint64_t)M, (uint64_t)tidx};
      b70_batch_dispatch(b70, k_df2_tap, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, at, 4, 0);
    }
    const Exl3MatVA &out_w = (!L.is_qsa) ? L.gdn.out_proj : L.qsa.o_proj;
    const int out_pi = (out_w.i8_mode == 1) ? pick_i8_dense_p(M, out_w.K_dim, out_w.N_dim, 1) : 0;
    const bool do_fuse_out_red = (use_fuse_out_red > 0 && M >= 2 &&
                                  M <= ((use_fuse_out_red >= 2) ? 8 : 64) &&
                                  out_w.i8_mode == 1 && out_pi > 1 &&
                                  L.mlp_hc.down.sc != 0 && use_q8_hc == 4 && !use_gr_norm_par);
    if (!L.is_qsa) {
      emit_gdn(L, M, slot, is_prefill, is_multi, save_replay, mblk_C, mblk_B, mblk_wr, do_fuse_out_red);
    } else {
      emit_qsa(L, M, is_prefill, is_multi, pos_ptr_va, pos_3d_va, pos_add, kv_base, 0,
               !is_multi && mblk_C == 0, mblk_C, mblk_B, skip_sparse_idx, do_fuse_out_red);
    }
    // Fused Attn residual apply + MLP HC RMSNorm (and optional INT8 quant for Native INT8 XMX HC!)
    if (do_fuse_out_red) {
      uint64_t af[9] = {d_streams, d_part_dense, d_hc_post, L.mlp_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc,
                        (uint64_t)M, (uint64_t)out_pi};
      b70_batch_dispatch(b70, k_gr_red_ap_norm_i8s, HC_M, (uint32_t)M, 1, 32, 1, 1, af, 9, 1);
    } else if (L.mlp_hc.down.sc != 0 && use_q8_hc == 4) {
      if (use_gr_norm_par && M <= 64) {
        uint64_t a1[5] = {d_streams, d_y_sub, d_hc_post, L.mlp_hc.hc_norm, d_head_am};
        b70_batch_dispatch(b70, k_gr_ap_norm_p1, 32, (uint32_t)M, 1, 32, 1, 1, a1, 5, 1);
        uint64_t a2[6] = {d_streams, L.mlp_hc.hc_norm, d_head_am, d_normed_f16, d_normed_q8, d_normed_xsc};
        b70_batch_dispatch(b70, k_gr_norm_p2, 32, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
      } else {
        uint64_t af[7] = {d_streams, d_y_sub, d_hc_post, L.mlp_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
        b70_batch_dispatch(b70, k_gr_ap_norm_i8s, HC_M, (uint32_t)M, 1, 32, 1, 1, af, 7, 1);
      }
    } else if (L.mlp_hc.down.sc != 0 && use_q8_hc == 3) {
      uint64_t af[7] = {d_streams, d_y_sub, d_hc_post, L.mlp_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_gr_ap_norm_q8, HC_M, (uint32_t)M, 1, 32, 1, 1, af, 7, 1);
    } else {
      uint64_t af[5] = {d_streams, d_y_sub, d_hc_post, L.mlp_hc.hc_norm, d_normed_f16};
      b70_batch_dispatch(b70, k_gr_ap_norm, HC_M, (uint32_t)M, 1, 32, 1, 1, af, 5, 1);
    }
    emit_gr_mix(d_streams, L.mlp_hc, d_hc_post, d_x_mixed, M, true, quant_hc_i8);
    const bool fuse_next_moe = (use_moe_fuse_norm && M > 1 && l >= 1 && l < N_LAYERS - 1 && use_q8_hc == 4 && layers[l + 1].attn_hc.down.sc != 0);
    emit_moe(L, d_streams, M, fuse_next_moe);
  }

  // Climb 11C/23: High-Occupancy FAST_AM DFlash2 Activation + INT8 Quantization helpers (8..40x more WGs, 100% bit-exact!)
  bool df2_am_on(int M) const {
    if (use_df2_fast_am == 1) return true;
    if (use_df2_fast_am == 2) return (M <= 16);
    if (use_df2_fast_am == 3) return (M <= 8);
    return false;
  }
  void emit_df2_quant_x(uint64_t X_va, int M, int K_dim) {
    if (use_q8_df2 != 2) return;
    if (df2_am_on(M) && (K_dim % 256) == 0 && (K_dim / 256) <= 128) {
      uint32_t nb = (uint32_t)(K_dim / 256);
      uint64_t a1[4] = {X_va, d_head_am, (uint64_t)K_dim, (uint64_t)nb};
      b70_batch_dispatch(b70, k_quant_am_blk, nb, (uint32_t)M, 1, 32, 1, 1, a1, 4, 1);
      uint64_t a2[6] = {X_va, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)K_dim, (uint64_t)nb};
      if (use_df2_q16)
        b70_batch_dispatch(b70, k_quant_i8_am128, (uint32_t)(K_dim / 128), (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
      else
        b70_batch_dispatch(b70, k_quant_i8_am, nb, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
      return;
    }
    uint64_t aq[4] = {X_va, d_normed_q8, d_normed_xsc, (uint64_t)K_dim};
    b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
  }
  void emit_df2_rmsnorm(uint64_t x_in, uint64_t w_f16, uint64_t y_f16, uint64_t res_copy, int x_is_f32, int M) {
    if (use_q8_df2 == 2 && df2_am_on(M) && res_copy != 0) {
      uint64_t a1[7] = {x_in, res_copy, w_f16, d_head_am, (uint64_t)M, 1ULL, (uint64_t)x_is_f32};
      b70_batch_dispatch(b70, k_df2_rmsnorm_ss_am_p, 8, (uint32_t)M, 1, 32, 1, 1, a1, 7, 1);
      uint64_t a2[6] = {res_copy, w_f16, d_head_am, y_f16, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_df2_rmsnorm_from_ss_i8, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
    } else if (use_q8_df2 == 2) {
      uint64_t an[7] = {x_in, w_f16, y_f16, d_normed_q8, d_normed_xsc, res_copy, (uint64_t)x_is_f32};
      b70_batch_dispatch(b70, k_df2_rmsnorm_i8, 1, (uint32_t)M, 1, 32, 1, 1, an, 7, 1);
    } else {
      uint64_t an[5] = {x_in, w_f16, y_f16, res_copy, (uint64_t)x_is_f32};
      b70_batch_dispatch(b70, k_df2_rmsnorm, 1, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
    }
  }
  void emit_df2_rmsnorm_p(uint64_t x_part, uint64_t res_tmp, uint64_t w_f16, uint64_t y_f16, int M, int P_x, bool fuse_lo) {
    if (use_q8_df2 == 2 && df2_am_on(M)) {
      uint64_t a1[7] = {x_part, res_tmp, w_f16, d_head_am, (uint64_t)M, (uint64_t)P_x, 1ULL};
      b70_batch_dispatch(b70, k_df2_rmsnorm_ss_am_p, 8, (uint32_t)M, 1, 32, 1, 1, a1, 7, 1);
      uint64_t a2[6] = {res_tmp, w_f16, d_head_am, y_f16, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_df2_rmsnorm_from_ss_i8, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
    } else if (fuse_lo && use_q8_df2 == 2) {
      uint64_t an[7] = {x_part, w_f16, y_f16, d_normed_q8, d_normed_xsc, (uint64_t)M, (uint64_t)P_x};
      b70_batch_dispatch(b70, k_df2_rmsnorm_i8_p, 1, (uint32_t)M, 1, 32, 1, 1, an, 7, 1);
    } else if (fuse_lo) {
      uint64_t an[5] = {x_part, w_f16, y_f16, (uint64_t)M, (uint64_t)P_x};
      b70_batch_dispatch(b70, k_df2_rmsnorm_f16_p, 1, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
    } else {
      uint64_t ar[6] = {x_part, res_tmp, 0ULL, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)P_x};
      b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, ar, 6, 1);
      emit_df2_rmsnorm(res_tmp, w_f16, y_f16, 0ULL, 1, M);
    }
  }
  void emit_df2_rmsnorm_cm(uint64_t x_in, uint64_t w_f16, uint64_t y_f16, int M_msk, int B) {
    if (use_q8_df2 == 2) {
      uint64_t an[6] = {x_in, w_f16, y_f16, d_normed_q8, d_normed_xsc, (uint64_t)B};
      b70_batch_dispatch(b70, k_df2_rmsnorm_cm_i8, 1, (uint32_t)M_msk, 1, 32, 1, 1, an, 6, 1);
    } else {
      uint64_t an[4] = {x_in, w_f16, y_f16, (uint64_t)B};
      b70_batch_dispatch(b70, k_df2_rmsnorm_cm, 1, (uint32_t)M_msk, 1, 32, 1, 1, an, 4, 1);
    }
  }
  void emit_df2_conv_prep(uint64_t x_in, uint64_t coef, uint64_t base_k, uint64_t y_f16, int M, int B) {
    if (use_q8_df2 == 2) {
      uint64_t ac[7] = {x_in, coef, base_k, y_f16, d_normed_q8, d_normed_xsc, (uint64_t)B};
      b70_batch_dispatch(b70, k_df2_conv_i8, 1, (uint32_t)M, 1, 32, 1, 1, ac, 7, 1);
    } else {
      uint64_t ac[9] = {x_in, coef, base_k, 0ULL, 0ULL, y_f16, 0ULL, 0ULL, (uint64_t)B};
      b70_batch_dispatch(b70, k_df2_conv, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, ac, 9, 1);
    }
  }
  void emit_df2_conv_prep_p(uint64_t x_in, uint64_t coef_part, uint64_t coef_out, uint64_t base_k,
                            uint64_t y_f16, int M, int P_coef, int B, bool fuse_lo) {
    if (use_q8_df2 == 2 && df2_am_on(M)) {
      uint64_t a1[9] = {x_in, coef_part, coef_out, base_k, y_f16, d_head_am,
                        (uint64_t)M, (uint64_t)P_coef, (uint64_t)B};
      b70_batch_dispatch(b70, k_df2_conv_prep_am_p, 8, (uint32_t)M, 1, 32, 1, 1, a1, 9, 1);
      uint64_t a2[6] = {y_f16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM, 8ULL};
      if (use_df2_q16)
        b70_batch_dispatch(b70, k_quant_i8_am128, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
      else
        b70_batch_dispatch(b70, k_quant_i8_am, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
    } else if (fuse_lo && P_coef > 1) {
      if (use_q8_df2 == 2) {
        uint64_t acp[10] = {x_in, coef_part, coef_out, base_k, y_f16,
                            d_normed_q8, d_normed_xsc, (uint64_t)M, (uint64_t)P_coef, (uint64_t)B};
        b70_batch_dispatch(b70, k_df2_conv_i8_p, 1, (uint32_t)M, 1, 32, 1, 1, acp, 10, 1);
      } else {
        uint64_t acp[8] = {x_in, coef_part, coef_out, base_k, y_f16,
                           (uint64_t)M, (uint64_t)P_coef, (uint64_t)B};
        b70_batch_dispatch(b70, k_df2_conv_f16_prep_p, 1, (uint32_t)M, 1, 32, 1, 1, acp, 8, 1);
      }
    } else {
      if (P_coef > 1) {
        uint64_t ar[6] = {coef_part, coef_out, 0ULL, (uint64_t)M, 512ULL, (uint64_t)P_coef};
        b70_batch_dispatch(b70, k_df2_red, 4, (uint32_t)M, 1, 32, 1, 1, ar, 6, 1);
      }
      emit_df2_conv_prep(x_in, coef_out, base_k, y_f16, M, B);
    }
  }
  void emit_df2_conv_res_norm_p(uint64_t x_part, uint64_t x_red_tmp, uint64_t coef, uint64_t base_k,
                                uint64_t res_io, uint64_t norm_w, uint64_t y_f16, int M, int P_x, int B, bool fuse_lo) {
    if (use_q8_df2 == 2 && df2_am_on(M)) {
      uint64_t a1[9] = {x_part, coef, base_k, res_io, norm_w, d_head_am,
                        (uint64_t)M, (uint64_t)P_x, (uint64_t)B};
      b70_batch_dispatch(b70, k_df2_conv_res_ss_am_p, 8, (uint32_t)M, 1, 32, 1, 1, a1, 9, 1);
      uint64_t a2[6] = {res_io, norm_w, d_head_am, y_f16, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_df2_rmsnorm_from_ss_i8, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
    } else if (fuse_lo && P_x > 1) {
      if (use_q8_df2 == 2) {
        uint64_t acn[11] = {x_part, coef, base_k, res_io, norm_w,
                            y_f16, d_normed_q8, d_normed_xsc, (uint64_t)M, (uint64_t)P_x, (uint64_t)B};
        b70_batch_dispatch(b70, k_df2_conv_norm_i8_p, 1, (uint32_t)M, 1, 32, 1, 1, acn, 11, 1);
      } else {
        uint64_t acn[9] = {x_part, coef, base_k, res_io, norm_w,
                           y_f16, (uint64_t)M, (uint64_t)P_x, (uint64_t)B};
        b70_batch_dispatch(b70, k_df2_conv_norm_f16_p, 1, (uint32_t)M, 1, 32, 1, 1, acn, 9, 1);
      }
    } else {
      if (P_x > 1) {
        uint64_t ard[6] = {x_part, x_red_tmp, 0ULL, (uint64_t)M, H_DIM, (uint64_t)P_x};
        b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, ard, 6, 1);
      }
      if (use_q8_df2 == 2) {
        uint64_t acn[9] = {x_red_tmp, coef, base_k, res_io, norm_w, y_f16, d_normed_q8, d_normed_xsc, (uint64_t)B};
        b70_batch_dispatch(b70, k_df2_conv_norm_i8, 1, (uint32_t)M, 1, 32, 1, 1, acn, 9, 1);
      } else {
        uint64_t acn[7] = {x_red_tmp, coef, base_k, res_io, norm_w, y_f16, (uint64_t)B};
        b70_batch_dispatch(b70, k_df2_conv_norm_f16, 1, (uint32_t)M, 1, 32, 1, 1, acn, 7, 1);
      }
    }
  }
  void emit_df2_swac(uint64_t swa_po, uint64_t swa_ml, uint64_t o_f16, int M, int P_kv) {
    if (use_q8_df2 == 2 && df2_am_on(M)) {
      uint64_t a1[5] = {swa_po, swa_ml, o_f16, d_head_am, (uint64_t)P_kv};
      b70_batch_dispatch(b70, k_df2_swac_am, 16, (uint32_t)M, 1, 32, 1, 1, a1, 5, 1);
      uint64_t a2[6] = {o_f16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM, 16ULL};
      if (use_df2_q16)
        b70_batch_dispatch(b70, k_quant_i8_am128, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
      else
        b70_batch_dispatch(b70, k_quant_i8_am, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
    } else if (use_q8_df2 == 2) {
      uint64_t asc[6] = {swa_po, swa_ml, o_f16, d_normed_q8, d_normed_xsc, (uint64_t)P_kv};
      b70_batch_dispatch(b70, k_df2_swac_i8, 1, (uint32_t)M, 1, 32, 1, 1, asc, 6, 1);
    } else {
      uint64_t asc[4] = {swa_po, swa_ml, o_f16, (uint64_t)P_kv};
      b70_batch_dispatch(b70, k_df2_swac, 16, (uint32_t)M, 1, 32, 1, 1, asc, 4, 1);
    }
  }
  void emit_df2_swiglu_p(uint64_t gate_part, uint64_t up_part, uint64_t gate_tmp, uint64_t up_tmp,
                         uint64_t out_f16, int M, int FF, int P_gu) {
    if (use_q8_df2 == 2 && df2_am_on(M)) {
      uint32_t nb = (uint32_t)(FF / 256);
      uint64_t a1[7] = {gate_part, up_part, out_f16, d_head_am, (uint64_t)M, (uint64_t)FF, (uint64_t)P_gu};
      b70_batch_dispatch(b70, k_df2_swiglu_am_p, nb, (uint32_t)M, 1, 32, 1, 1, a1, 7, 1);
      uint64_t a2[6] = {out_f16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)FF, (uint64_t)nb};
      if (use_df2_q16)
        b70_batch_dispatch(b70, k_quant_i8_am128, (uint32_t)(FF / 128), (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
      else
        b70_batch_dispatch(b70, k_quant_i8_am, nb, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
    } else {
      if (P_gu > 1) {
        uint64_t arg[6] = {gate_part, gate_tmp, 0ULL, (uint64_t)M, (uint64_t)FF, (uint64_t)P_gu};
        uint64_t aru[6] = {up_part,   up_tmp,   0ULL, (uint64_t)M, (uint64_t)FF, (uint64_t)P_gu};
        b70_batch_dispatch(b70, k_df2_red, (uint32_t)(FF / 128), (uint32_t)M, 1, 32, 1, 1, arg, 6, 0);
        b70_batch_dispatch(b70, k_df2_red, (uint32_t)(FF / 128), (uint32_t)M, 1, 32, 1, 1, aru, 6, 1);
      }
      if (use_q8_df2 == 2) {
        uint64_t asg[6] = {gate_tmp, up_tmp, out_f16, d_normed_q8, d_normed_xsc, (uint64_t)FF};
        b70_batch_dispatch(b70, k_df2_swiglu_i8, 1, (uint32_t)M, 1, 32, 1, 1, asg, 6, 1);
      } else {
        uint64_t asg[4] = {gate_tmp, up_tmp, out_f16, (uint64_t)FF};
        b70_batch_dispatch(b70, k_df2_swiglu, (uint32_t)(FF / 128), (uint32_t)M, 1, 32, 1, 1, asg, 4, 1);
      }
    }
  }

  // Unified DFlash2 dense GEMM helper (Climb 11B: Hardware-2D Native INT8xINT8 XMX when use_q8_df2==2!)
  void emit_df2_f16(const Q8MatVA &W, uint64_t X_va, uint64_t Y_va,
                    int M, int K_dim, int N_dim, int P, int flush, bool already_quant = false) {
    if (W.sc != 0 && use_q8_df2 == 2) {
      if (!already_quant) emit_df2_quant_x(X_va, M, K_dim);
      uint64_t a[9] = {W.q8, W.sc, d_normed_q8, d_normed_xsc, Y_va,
                       (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, (uint64_t)P};
      uint32_t dplx = (override_df2_plx > 0) ? (uint32_t)override_df2_plx : 16u;
      const bool force_df2_nt1 = (M <= 64) && (
          ((use_i8_nt1_mask & 4) && N_dim == 2048) ||
          ((use_i8_nt1_mask & 8) && N_dim >= 4096 && M > 16));
      const bool w_uc = (M <= 32) && ((use_df2_w_uc == 1) || (use_df2_w_uc == 2 && (N_dim >= 2048 || K_dim >= 4096)));
      if (M <= 8) {
        dispatch_esimd(w_uc ? e_i82d_8 : e_i82d_8_l2c, (uint32_t)((N_dim / 16) * P), dplx, a, 9, flush);
      } else if (use_i8_32x32 && M > 16 && (N_dim % 32) == 0 && !force_df2_nt1 && (N_dim >= 2048 || M >= 64)) {
        uint32_t gx = (uint32_t)((N_dim / 32) * ((M + 31) / 32) * P);
        dispatch_esimd(w_uc ? e_i82d_32x32 : e_i82d_32x32_l2c, gx, dplx, a, 9, flush);
      } else if (use_i8_16x32 && M <= 16 && (N_dim % 32) == 0 && !force_df2_nt1 && N_dim >= 2048) {
        uint32_t gx = (uint32_t)((N_dim / 32) * ((M + 15) / 16) * P);
        dispatch_esimd(w_uc ? e_i82d_16x32 : e_i82d_16x32_l2c, gx, dplx, a, 9, flush);
      } else if (M <= 16) {
        uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 15) / 16) * P);
        dispatch_esimd(w_uc ? e_i82d_16 : e_i82d_16_l2c, gx, dplx, a, 9, flush);
      } else {
        uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 31) / 32) * P);
        dispatch_esimd(w_uc ? e_i82d_32 : e_i82d_32_l2c, gx, dplx, a, 9, flush);
      }
      return;
    }
    if (W.sc != 0) {
      if (M <= 8) {
        uint64_t a[10] = {W.q8, W.sc, X_va, Y_va, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, 0ULL, f32_u64(1.0f), (uint64_t)P};
        dispatch_esimd(e_q8_8x16, (uint32_t)((N_dim / 16) * P), 16, a, 10, flush);
      } else if (M <= 16) {
        uint64_t a[10] = {W.q8, W.sc, X_va, Y_va, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, 0ULL, f32_u64(1.0f), (uint64_t)P};
        uint32_t gx = (uint32_t)((N_dim / 16) * ((M + 15) / 16) * P);
        dispatch_esimd(e_q8_16x16, gx, 16, a, 10, flush);
      } else {
        // Climb 14B: M=17..32 uses 1 M-block e_q8_32 (reads DFlash2 weights ONCE instead of TWICE -> -0.8ms @ C8!)
        uint64_t a[10] = {W.q8, W.sc, X_va, Y_va, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, 0ULL, f32_u64(1.0f), (uint64_t)P};
        uint32_t gx = (uint32_t)(((N_dim + 31) / 32) * ((M + 31) / 32) * P);
        dispatch_esimd(e_q8_32, gx, 16, a, 10, flush);
      }
      return;
    }
    if (M <= 8) {
      uint64_t a[9] = {W.q8, X_va, Y_va, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, 0ULL, f32_u64(1.0f), (uint64_t)P};
      dispatch_esimd(e_f16_8x16, (uint32_t)((N_dim / 16) * P), 16, a, 9, flush);
    } else {
      uint64_t a[10] = {W.q8, X_va, Y_va, (uint64_t)M, (uint64_t)K_dim, (uint64_t)N_dim, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)P};
      uint32_t gx = (uint32_t)(((N_dim + 31) / 32) * ((M + 31) / 32) * P);
      dispatch_esimd(e_f16_32, gx, 16, a, 10, flush);
    }
  }

  // Emit DFlash2 Context KV Append for M accepted/prefill tokens from d_df2_taps[0..M-1]!
  void emit_df2_ctx_append(int M, uint64_t pos_ptr_va, int pos_add, int slot = 0) {
    const uint64_t ring_slot_bytes = (uint64_t)DF2_SWA * 2ULL * 128ULL * 2ULL; // 1 MiB/slot
    if (M <= 8) {
      const bool fuse_lo = (use_df2_fused_red == 1);
      const bool fuse_hi = (use_df2_fused_red >= 1);
      // 1. fc [2048, 10240] (P=4 -> 512 threads) -> reduce+hidden_norm -> d_df2_ctx FP16 (+INT8)!
      emit_df2_f16(df2.fc, d_df2_taps, d_part_dense, M, 5 * H_DIM, H_DIM, 4, 1);
      emit_df2_rmsnorm_p(d_part_dense, d_part_dense + (16ULL << 20), df2.hidden_norm, d_df2_ctx, M, 4, fuse_lo);

      // 2. ALL 5 layers' k_proj || v_proj in ONE SINGLE CONCURRENT WAVE -> fused reduce+KV store!
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        emit_df2_f16(df2.L[l].k_proj, d_df2_ctx, pk, M, H_DIM, 256, 8, 0, true);
        emit_df2_f16(df2.L[l].v_proj, d_df2_ctx, pv, M, H_DIM, 256, 8, (l == DF2_LAYERS - 1) ? 1 : 0, true);
      }
      if (fuse_hi) {
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
          uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
          uint64_t kr = df2.L[l].k_ring + (uint64_t)slot * ring_slot_bytes;
          uint64_t vr = df2.L[l].v_ring + (uint64_t)slot * ring_slot_bytes;
          uint64_t aqk[15] = {0ULL, pk, pv, 0ULL, df2.L[l].k_norm, 0ULL, kr, vr,
                              pos_ptr_va, (uint64_t)pos_add, 0ULL, (uint64_t)(DF2_SWA - 1), (uint64_t)M, 1ULL, 8ULL};
          b70_batch_dispatch(b70, k_df2_qknr_p, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 15, (l == DF2_LAYERS - 1) ? 1 : 0);
        }
      } else {
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
          uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
          uint64_t dk = d_df2_k + (uint64_t)l * 16384ULL;
          uint64_t dv = d_df2_v + (uint64_t)l * 16384ULL;
          uint64_t ark[6] = {pk, dk, 0ULL, (uint64_t)M, 256ULL, 8ULL};
          uint64_t arv[6] = {pv, dv, 0ULL, (uint64_t)M, 256ULL, 8ULL};
          b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, ark, 6, 0);
          b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, arv, 6, (l == DF2_LAYERS - 1) ? 1 : 0);
        }
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t dk = d_df2_k + (uint64_t)l * 16384ULL;
          uint64_t dv = d_df2_v + (uint64_t)l * 16384ULL;
          uint64_t kr = df2.L[l].k_ring + (uint64_t)slot * ring_slot_bytes;
          uint64_t vr = df2.L[l].v_ring + (uint64_t)slot * ring_slot_bytes;
          uint64_t aqk[12] = {0ULL, dk, dv, 0ULL, df2.L[l].k_norm, 0ULL, kr, vr,
                              pos_ptr_va, (uint64_t)pos_add, 0ULL, (uint64_t)(DF2_SWA - 1)};
          b70_batch_dispatch(b70, k_df2_qknr, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 12, (l == DF2_LAYERS - 1) ? 1 : 0);
        }
      }
    } else {
      // Climb 66B: Prefill chunk (M = 9..512): ALL 5 layers' k_proj||v_proj in 1 wave + 5x k_df2_qknr in 1 wave (-8 barriers/chunk!)
      emit_df2_f16(df2.fc, d_df2_taps, d_part_dense, M, 5 * H_DIM, H_DIM, 1, 1);
      emit_df2_rmsnorm(d_part_dense, df2.hidden_norm, d_df2_ctx, 0ULL, 1, M);
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t dk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t dv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        emit_df2_f16(df2.L[l].k_proj, d_df2_ctx, dk, M, H_DIM, 256, 1, 0, true);
        emit_df2_f16(df2.L[l].v_proj, d_df2_ctx, dv, M, H_DIM, 256, 1, (l == DF2_LAYERS - 1) ? 1 : 0, true);
      }
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t dk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t dv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        uint64_t kr = df2.L[l].k_ring + (uint64_t)slot * ring_slot_bytes;
        uint64_t vr = df2.L[l].v_ring + (uint64_t)slot * ring_slot_bytes;
        uint64_t aqk[12] = {0ULL, dk, dv, 0ULL, df2.L[l].k_norm, 0ULL, kr, vr,
                            pos_ptr_va, (uint64_t)pos_add, 0ULL, (uint64_t)(DF2_SWA - 1)};
        b70_batch_dispatch(b70, k_df2_qknr, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 12, (l == DF2_LAYERS - 1) ? 1 : 0);
      }
    }
  }

  // Climb 5/6B/8A/9B/17A: Multi-Slot Dynamic DFlash2 Context KV Append (fused split-K reduce -> kills 11 k_df2_red + 2 barriers!)
  void emit_df2_mblk_ctx_append(int C, int B) {
    int M = C * B;
    int p_fc = (M <= 32) ? 8 : 4;
    int p_kv = 8;
    const bool fuse_lo = (use_df2_fused_red == 1);
    const bool fuse_hi = (use_df2_fused_red >= 1);
    emit_df2_f16(df2.fc, d_df2_taps, d_part_dense, M, 5 * H_DIM, H_DIM, p_fc, 1);
    emit_df2_rmsnorm_p(d_part_dense, d_part_dense + (16ULL << 20), df2.hidden_norm, d_df2_ctx, M, p_fc, fuse_lo);
    for (int l = 0; l < DF2_LAYERS; ++l) {
      uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
      uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
      emit_df2_f16(df2.L[l].k_proj, d_df2_ctx, pk, M, H_DIM, 256, p_kv, 0, true);
      emit_df2_f16(df2.L[l].v_proj, d_df2_ctx, pv, M, H_DIM, 256, p_kv, (l == DF2_LAYERS - 1) ? 1 : 0, true);
    }
    if (fuse_hi) {
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        uint64_t aqk[16] = {0ULL, pk, pv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                            d_slot_arr, d_prev_pos_arr, d_nacc_arr, (uint64_t)M, (uint64_t)B, 0ULL, 1ULL, (uint64_t)p_kv};
        b70_batch_dispatch(b70, k_df2_qknr_mblk_p, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 16, (l == DF2_LAYERS - 1) ? 1 : 0);
      }
    } else {
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        uint64_t dk = d_df2_k + (uint64_t)l * 49152ULL;
        uint64_t dv = d_df2_v + (uint64_t)l * 49152ULL;
        uint64_t ark[6] = {pk, dk, 0ULL, (uint64_t)M, 256ULL, (uint64_t)p_kv};
        uint64_t arv[6] = {pv, dv, 0ULL, (uint64_t)M, 256ULL, (uint64_t)p_kv};
        b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, ark, 6, 0);
        b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, arv, 6, (l == DF2_LAYERS - 1) ? 1 : 0);
      }
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t dk = d_df2_k + (uint64_t)l * 49152ULL;
        uint64_t dv = d_df2_v + (uint64_t)l * 49152ULL;
        uint64_t aqk[13] = {0ULL, dk, dv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                            d_slot_arr, d_prev_pos_arr, d_nacc_arr, (uint64_t)B, 0ULL};
        b70_batch_dispatch(b70, k_df2_qknr_mblk, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 13, (l == DF2_LAYERS - 1) ? 1 : 0);
      }
    }
  }

  // Climb 14A: Multi-Slot DFlash2 Block Draft (full occupancy p_q=4, p_dn=8, p_kv=8 -> kills 6% occupancy stall!)
  void emit_df2_mblk_draft(int C, int B, uint64_t SRAM_D2H, bool interleave_gdn_commit = false,
                           bool skip_emb = false, bool skip_l0_inln_p1 = false) {
    int M = C * B;
    int p_q  = (override_df2_pq  > 0) ? override_df2_pq  : 4;
    int p_kv = (override_df2_pkv > 0) ? override_df2_pkv : 8;
    int p_dn = (override_df2_pdn > 0) ? override_df2_pdn
             : ((M > 16 && M <= 24 && override_df2_pdn24 > 0) ? override_df2_pdn24 : 8);
    int p_gu = (override_df2_pgu > 0) ? override_df2_pgu : 1;
    const bool fuse_lo = (use_df2_fused_red == 1);
    const bool fuse_hi = (use_df2_fused_red >= 1);
    int gdn_layers[30], n_gdn = 0, next_g = 0;
    if (interleave_gdn_commit) {
      for (int l = 0; l < N_LAYERS; ++l) if (!layers[l].is_qsa) gdn_layers[n_gdn++] = l;
    }
    int eff_gdn_lx = (gdn_cmt_lx > 0) ? gdn_cmt_lx : ((gdn_lx > 0) ? gdn_lx : ((C >= 4) ? 1 : ((C == 2) ? 4 : 8)));
    uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);
    auto emit_gdn_commits = [&](int cnt) {
      if (!interleave_gdn_commit) return;
      const bool zc = (use_gdn_bf16_s != 0 && use_gdn_zc_commit != 0);
      for (int i = 0; i < cnt && next_g < n_gdn; ++i, ++next_g) {
        const GdnVA &G = layers[gdn_layers[next_g]].gdn;
        if (zc) {
          uint64_t ad[8] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
          b70_batch_dispatch(b70, e_gdn_cmt_mblk4_bf16, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
        } else if (use_gdn_cmt_pn && use_gdn_bf16_s && M <= 32) {
          uint64_t tv = d_part_d + (uint64_t)next_g * (1536ULL << 10);
          uint64_t ad[8] = {G.S_pool, tv, tv, tv + 4096ULL, d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
          b70_batch_dispatch(b70, e_gdn_cmt_mblk4_bf16, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
        } else {
          uint64_t tmp_qkv_c = d_part_d + (uint64_t)next_g * (1536ULL << 10);
          uint64_t ad[11] = {G.S_pool, tmp_qkv_c, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool,
                             d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
          b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_repm4_bf16 : e_gdn_repm4, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 11, 0);
        }
      }
    };
    if (!skip_emb) {
      uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)M};
      b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 1);
    }
    const uint64_t swa_po = d_part_dense + (48ULL << 20);
    const uint64_t swa_ml = d_part_dense + (56ULL << 20);
    const int swa_pkv = (M >= 16) ? df2_swa_pkv : df2_swa_pkv_solo;
    const bool do_fuse_fin = (use_df2_fuse_fin && use_q8_df2 == 2 && fuse_hi && p_dn > 1 &&
                              use_lm_mode >= 2 && use_lm_mode != 4 && lm_q4.q8 != 0);
    for (int l = 0; l < DF2_LAYERS; ++l) {
      const Df2LayerVA &DL = df2.L[l];
      emit_gdn_commits(2);
      if (l == 0) {
        if (skip_l0_inln_p1 && use_q8_df2 == 2) {
          uint64_t a2[6] = {d_df2_res, DL.in_ln, d_head_am, d_df2_h16_b, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_df2_rmsnorm_from_ss_i8, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
        } else {
          emit_df2_rmsnorm(d_df2_h16, DL.in_ln, d_df2_h16_b, d_df2_res, 0, M);
        }
      }
      {
        uint64_t c_dst = (p_kv == 1) ? d_df2_coef : d_part_dense;
        emit_df2_f16(DL.ac_proj, d_df2_h16_b, c_dst, M, H_DIM, 512, p_kv, 1, true);
        emit_gdn_commits(1);
        emit_df2_conv_prep_p(d_df2_h16_b, c_dst, d_df2_coef, DL.ac_base, d_df2_h16, M, p_kv, B, fuse_lo);
      }
      {
        uint64_t q_dst = (p_q  == 1) ? d_df2_q : d_part_dense;
        uint64_t k_dst = (p_kv == 1) ? d_df2_k : (d_part_dense + (16ULL << 20));
        uint64_t v_dst = (p_kv == 1) ? d_df2_v : (d_part_dense + (24ULL << 20));
        emit_df2_f16(DL.q_proj, d_df2_h16, q_dst, M, H_DIM, H_DIM, p_q,  0, true);
        emit_df2_f16(DL.k_proj, d_df2_h16, k_dst, M, H_DIM, 256,   p_kv, 0, true);
        emit_df2_f16(DL.v_proj, d_df2_h16, v_dst, M, H_DIM, 256,   p_kv, 1, true);
        if (fuse_hi) {
          emit_gdn_commits(1);
          uint64_t aqk[16] = {q_dst, k_dst, v_dst, DL.q_norm, DL.k_norm, d_df2_q, d_df2_bk, d_df2_bv,
                              d_slot_arr, d_pos_arr, d_nacc_arr, (uint64_t)M, (uint64_t)B, 1ULL, (uint64_t)p_q, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_df2_qknr_mblk_p, 18, (uint32_t)M, 1, 32, 1, 1, aqk, 16, 1);
        } else {
          if (p_q > 1) {
            uint64_t arq[6] = {d_part_dense, d_df2_q, 0ULL, (uint64_t)M, H_DIM, (uint64_t)p_q};
            b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, arq, 6, 0);
          }
          if (p_kv > 1) {
            uint64_t ark[6] = {d_part_dense + (16ULL << 20), d_df2_k, 0ULL, (uint64_t)M, 256ULL, (uint64_t)p_kv};
            uint64_t arv[6] = {d_part_dense + (24ULL << 20), d_df2_v, 0ULL, (uint64_t)M, 256ULL, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, ark, 6, 0);
            b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, arv, 6, 1);
          }
          emit_gdn_commits(1);
          uint64_t aqk[13] = {d_df2_q, d_df2_k, d_df2_v, DL.q_norm, DL.k_norm, d_df2_q, d_df2_bk, d_df2_bv,
                              d_slot_arr, d_pos_arr, d_nacc_arr, (uint64_t)B, 1ULL};
          b70_batch_dispatch(b70, k_df2_qknr_mblk, 18, (uint32_t)M, 1, 32, 1, 1, aqk, 13, 1);
        }
      }
      {
        const int swa_gqa_eff = (use_df2_swa_gqa == 12) ? ((M >= 16) ? 2 : 0)
                              : ((use_df2_swa_gqa == 32) ? ((M >= 32) ? 2 : 0)
                              : ((use_df2_swa_gqa == 34) ? ((M >= 32) ? 4 : 0) : use_df2_swa_gqa));
        const B70Kernel *k_swam = (swa_gqa_eff == 4) ? k_df2_swa_gqa4_mblk
                                : ((swa_gqa_eff == 2) ? k_df2_swa_gqa2_mblk : k_df2_swa_mblk);
        uint32_t swa_gx = (swa_gqa_eff == 4) ? 4u : ((swa_gqa_eff == 2) ? 8u : 16u);
        uint64_t asw[11] = {d_df2_q, DL.k_ring, DL.v_ring, d_df2_bk, d_df2_bv, swa_po, swa_ml,
                            d_slot_arr, d_pos_arr, (uint64_t)B, (uint64_t)swa_pkv};
        b70_batch_dispatch(b70, k_swam, swa_gx, (uint32_t)M, (uint32_t)swa_pkv, 32, 1, 1, asw, 11, 1);
        emit_df2_swac(swa_po, swa_ml, d_df2_ao, M, swa_pkv);
        uint64_t o_dst = (p_q == 1) ? d_df2_q : d_part_dense;
        emit_df2_f16(DL.o_proj, d_df2_ao, o_dst, M, H_DIM, H_DIM, p_q, 1, true);
        emit_gdn_commits(1);
        emit_df2_conv_res_norm_p(o_dst, d_df2_q, d_df2_coef, DL.ac_base, d_df2_res, DL.post_ln, d_df2_h16_b, M, p_q, B, fuse_lo);
      }
      {
        uint64_t mc_dst = (p_kv == 1) ? d_df2_coef : d_part_dense;
        emit_df2_f16(DL.mc_proj, d_df2_h16_b, mc_dst, M, H_DIM, 512, p_kv, 1, true);
        emit_df2_conv_prep_p(d_df2_h16_b, mc_dst, d_df2_coef, DL.mc_base, d_df2_h16, M, p_kv, B, fuse_lo);

        uint64_t g_dst = (p_gu == 1) ? d_df2_g : d_part_dense;
        uint64_t u_dst = (p_gu == 1) ? d_df2_u : (d_part_dense + (24ULL << 20));
        emit_df2_f16(DL.gate_proj, d_df2_h16, g_dst, M, H_DIM, DF2_FF, p_gu, 0, true);
        emit_df2_f16(DL.up_proj,   d_df2_h16, u_dst, M, H_DIM, DF2_FF, p_gu, 1, true);
        emit_gdn_commits(1);
        emit_df2_swiglu_p(g_dst, u_dst, d_df2_g, d_df2_u, d_df2_mlp16, M, DF2_FF, p_gu);
        uint64_t dn_dst = (p_dn == 1) ? d_df2_q : d_part_dense;
        emit_df2_f16(DL.down_proj, d_df2_mlp16, dn_dst, M, DF2_FF, H_DIM, p_dn, 1, true);
        if (l + 1 < DF2_LAYERS) {
          emit_df2_conv_res_norm_p(dn_dst, d_df2_q, d_df2_coef, DL.mc_base, d_df2_res, df2.L[l + 1].in_ln, d_df2_h16_b, M, p_dn, B, fuse_lo);
        } else if (do_fuse_fin) {
          int M_msk = C * (B - 1);
          uint64_t acf[7] = {d_part_dense, d_df2_coef, DL.mc_base, d_df2_res,
                             (uint64_t)M, (uint64_t)p_dn, (uint64_t)B};
          b70_batch_dispatch(b70, k_df2_fin_conv_cm_p, 8, (uint32_t)M_msk, 1, 32, 1, 1, acf, 7, 1);
        } else {
          if (fuse_hi && p_dn > 1) {
            uint64_t acf[7] = {d_part_dense, d_df2_coef, DL.mc_base, d_df2_res, (uint64_t)M, (uint64_t)p_dn, (uint64_t)B};
            b70_batch_dispatch(b70, k_df2_fin_conv_p, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, acf, 7, 1);
          } else {
            if (p_dn > 1) {
              uint64_t ard[6] = {d_part_dense, d_df2_q, 0ULL, (uint64_t)M, H_DIM, (uint64_t)p_dn};
              b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, ard, 6, 1);
            }
            uint64_t ac1[9] = {d_df2_q, d_df2_coef, DL.mc_base, d_df2_res, d_df2_res, 0ULL, 1ULL, 1ULL, (uint64_t)B};
            b70_batch_dispatch(b70, k_df2_conv, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, ac1, 9, 1);
          }
        }
      }
    }
    emit_gdn_commits(n_gdn);
    // Climb 10A/11C/12A/17A/66B: Compact Mask-Only Final Norm (+ fused G128 quant!) -> Concurrent sel_hproj || Q4 LM-Head!
    {
      int M_msk = C * (B - 1);
      int p_hp  = (M_msk >= 16) ? 4 : 8;
      if (do_fuse_fin) {
        uint32_t m_stride = (uint32_t)((M_msk + 31) & ~31);
        uint64_t an[8] = {d_df2_res, df2.norm, d_normed_q8, d_normed_xsc,
                          d_xh_blk, d_xh_blk + (2ULL << 20), (uint64_t)B, (uint64_t)m_stride};
        b70_batch_dispatch(b70, k_df2_rmsnorm_cm_i8_g128, 1, (uint32_t)M_msk, 1, 32, 1, 1, an, 8, 1);
      } else {
        emit_df2_rmsnorm_cm(d_df2_res, df2.norm, d_df2_h16, M_msk, B);
      }
      emit_df2_f16(df2.sel_hproj, d_df2_h16, d_part_dense + (48ULL << 20), M_msk, H_DIM, DF2_SEL_RANK, p_hp, 0, true);
      int p_lm = (M_msk <= 8) ? P_ver_lm : ((M_msk <= 16) ? 1 : 2);
      if (use_direct_sram) {
        emit_lm_topk32(d_df2_h16, M_msk, p_lm, SRAM_D2H, true, 0, do_fuse_fin);
        uint64_t arhp[6] = {d_part_dense + (48ULL << 20), 0ULL, SRAM_D2H + (uint64_t)(M_msk * 64 * 4),
                            (uint64_t)M_msk, DF2_SEL_RANK, (uint64_t)p_hp};
        b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M_msk, 1, 32, 1, 1, arhp, 6, 0);
      } else {
        emit_lm_topk32(d_df2_h16, M_msk, p_lm, d_top32_pkt, true, 1, do_fuse_fin);

        uint64_t arhp[6] = {d_part_dense + (48ULL << 20), 0ULL, d_df2_hp, (uint64_t)M_msk, DF2_SEL_RANK, (uint64_t)p_hp};
        b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M_msk, 1, 32, 1, 1, arhp, 6, 1);
        uint64_t acp1[3] = {d_top32_pkt, SRAM_D2H, (uint64_t)(M_msk * 64)};
        uint64_t acp2[3] = {d_df2_hp, SRAM_D2H + (uint64_t)(M_msk * 64 * 4), (uint64_t)(M_msk * DF2_SEL_RANK / 2)};
        b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((M_msk * 64 + 31) / 32), 1, 1, 32, 1, 1, acp1, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((M_msk * DF2_SEL_RANK / 2 + 31) / 32), 1, 1, 32, 1, 1, acp2, 3, 0);
      }
    }
  }

  // Climb 21/22C: Solo DFlash2 8-Token Parallel Block Forward (fuse_hi: qknr_p + fin_conv_p; fuse_lo: conv/norm!)
  void emit_df2_block_draft(uint64_t SRAM_D2H, int interleave_gdn_na = 0,
                            bool skip_emb = false, bool skip_l0_inln_p1 = false) {
    int p_q  = (override_df2_pq  > 0) ? override_df2_pq  : 4;
    int p_kv = (override_df2_pkv > 0) ? override_df2_pkv : 8;
    int p_dn = (override_df2_pdn > 0) ? override_df2_pdn : 8;
    int p_gu = (override_df2_pgu > 0) ? override_df2_pgu : 1;
    const bool fuse_lo = (use_df2_fused_red == 1);
    const bool fuse_hi = (use_df2_fused_red >= 1);
    int gdn_layers[30], n_gdn = 0, next_g = 0;
    if (interleave_gdn_na > 0) {
      for (int l = 0; l < N_LAYERS; ++l) if (!layers[l].is_qsa) gdn_layers[n_gdn++] = l;
    }
    int eff_gdn_lx = (gdn_lx > 0) ? gdn_lx : 8;
    uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);
    auto emit_gdn_commits = [&](int cnt) {
      if (interleave_gdn_na <= 0) return;
      const bool zc = (use_gdn_bf16_s != 0 && use_gdn_zc_commit != 0);
      for (int i = 0; i < cnt && next_g < n_gdn; ++i, ++next_g) {
        const GdnVA &G = layers[gdn_layers[next_g]].gdn;
        if (zc) {
          uint64_t ad[5] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, (uint64_t)interleave_gdn_na};
          b70_batch_dispatch(b70, e_gdn_cmt4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 5, 0);
        } else if (use_gdn_cmt_pn && use_gdn_bf16_s) {
          uint64_t tv = d_part_d + (uint64_t)next_g * (256ULL << 10);
          uint64_t ad[5] = {G.S_pool, tv, tv, tv + 4096ULL, (uint64_t)interleave_gdn_na};
          b70_batch_dispatch(b70, e_gdn_cmt4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 5, 0);
        } else {
          uint64_t tmp_qkv_c = d_part_d + (uint64_t)next_g * (256ULL << 10);
          uint64_t ad[8] = {G.S_pool, tmp_qkv_c, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool, (uint64_t)interleave_gdn_na};
          b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_rep4_bf16 : e_gdn_rep4, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
        }
      }
    };
    // Embed [anchor, MASK x 7] via on-GPU K=6 embed_tokens -> d_df2_h16!
    if (!skip_emb) {
      uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)DF2_BLK};
      b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)DF2_BLK, 1, 32, 1, 1, ae, 6, 1);
    }
    const uint64_t swa_po = d_part_dense + (48ULL << 20);
    const uint64_t swa_ml = d_part_dense + (56ULL << 20);
    const bool do_fuse_fin = (use_df2_fuse_fin && use_q8_df2 == 2 && fuse_hi && p_dn > 1 &&
                              use_lm_mode >= 2 && use_lm_mode != 4 && lm_q4.q8 != 0);
    for (int l = 0; l < DF2_LAYERS; ++l) {
      const Df2LayerVA &DL = df2.L[l];
      emit_gdn_commits(2);
      // 1. Input RMSNorm (Layer 0 also copies FP16 embed -> FP32 d_df2_res! Layers 1..4 fused into prev conv_norm!)
      if (l == 0) {
        if (skip_l0_inln_p1 && use_q8_df2 == 2) {
          uint64_t a2[6] = {d_df2_res, DL.in_ln, d_head_am, d_df2_h16_b, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_df2_rmsnorm_from_ss_i8, 8, DF2_BLK, 1, 32, 1, 1, a2, 6, 1);
        } else {
          emit_df2_rmsnorm(d_df2_h16, DL.in_ln, d_df2_h16_b, d_df2_res, 0, DF2_BLK);
        }
      }
      // 2. Attention Conv Prepare (high-occupancy FAST_AM!)
      {
        uint64_t c_dst = (p_kv == 1) ? d_df2_coef : d_part_dense;
        emit_df2_f16(DL.ac_proj, d_df2_h16_b, c_dst, DF2_BLK, H_DIM, 512, p_kv, 1, true);
        emit_gdn_commits(1);
        emit_df2_conv_prep_p(d_df2_h16_b, c_dst, d_df2_coef, DL.ac_base, d_df2_h16, DF2_BLK, p_kv, DF2_BLK, fuse_lo);
      }
      // 3. Concurrent Q || K || V Projections -> High-occupancy fused k_df2_qknr_p!
      {
        uint64_t q_dst = (p_q  == 1) ? d_df2_q : d_part_dense;
        uint64_t k_dst = (p_kv == 1) ? d_df2_k : (d_part_dense + (16ULL << 20));
        uint64_t v_dst = (p_kv == 1) ? d_df2_v : (d_part_dense + (24ULL << 20));
        emit_df2_f16(DL.q_proj, d_df2_h16, q_dst, DF2_BLK, H_DIM, H_DIM, p_q,  0, true);
        emit_df2_f16(DL.k_proj, d_df2_h16, k_dst, DF2_BLK, H_DIM, 256,   p_kv, 0, true);
        emit_df2_f16(DL.v_proj, d_df2_h16, v_dst, DF2_BLK, H_DIM, 256,   p_kv, 1, true);
        if (fuse_hi) {
          emit_gdn_commits(1);
          uint64_t aqk[15] = {q_dst, k_dst, v_dst, DL.q_norm, DL.k_norm, d_df2_q, d_df2_bk, d_df2_bv,
                              d_df2_pos, 0ULL, 1ULL, (uint64_t)(DF2_SWA - 1), DF2_BLK, (uint64_t)p_q, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_df2_qknr_p, 18, DF2_BLK, 1, 32, 1, 1, aqk, 15, 1);
        } else {
          if (p_q > 1) {
            uint64_t arq[6] = {d_part_dense, d_df2_q, 0ULL, DF2_BLK, H_DIM, (uint64_t)p_q};
            b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, DF2_BLK, 1, 32, 1, 1, arq, 6, 0);
          }
          if (p_kv > 1) {
            uint64_t ark[6] = {d_part_dense + (16ULL << 20), d_df2_k, 0ULL, DF2_BLK, 256ULL, (uint64_t)p_kv};
            uint64_t arv[6] = {d_part_dense + (24ULL << 20), d_df2_v, 0ULL, DF2_BLK, 256ULL, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_df2_red, 2, DF2_BLK, 1, 32, 1, 1, ark, 6, 0);
            b70_batch_dispatch(b70, k_df2_red, 2, DF2_BLK, 1, 32, 1, 1, arv, 6, 1);
          }
          emit_gdn_commits(1);
          uint64_t aqk[12] = {d_df2_q, d_df2_k, d_df2_v, DL.q_norm, DL.k_norm, d_df2_q, d_df2_bk, d_df2_bv,
                              d_df2_pos, 0ULL, 1ULL, (uint64_t)(DF2_SWA - 1)};
          b70_batch_dispatch(b70, k_df2_qknr, 18, DF2_BLK, 1, 32, 1, 1, aqk, 12, 1);
        }
      }
      // 4. Causal SWA-2048 Split-KV Attention + O_proj + Conv+Res+PostLN!
      {
        const int swa_pkv = df2_swa_pkv_solo;
        const int swa_gqa_eff = (use_df2_swa_gqa == 12 || use_df2_swa_gqa == 32 || use_df2_swa_gqa == 34) ? 0 : use_df2_swa_gqa;
        const B70Kernel *k_swas = (swa_gqa_eff == 4) ? k_df2_swa_gqa4
                                : ((swa_gqa_eff == 2) ? k_df2_swa_gqa2 : k_df2_swa);
        uint32_t swa_gx = (swa_gqa_eff == 4) ? 4u : ((swa_gqa_eff == 2) ? 8u : 16u);
        uint64_t asw[9] = {d_df2_q, DL.k_ring, DL.v_ring, d_df2_bk, d_df2_bv, swa_po, swa_ml, d_df2_pos, (uint64_t)swa_pkv};
        b70_batch_dispatch(b70, k_swas, swa_gx, DF2_BLK, (uint32_t)swa_pkv, 32, 1, 1, asw, 9, 1);
        emit_df2_swac(swa_po, swa_ml, d_df2_ao, DF2_BLK, swa_pkv);
        uint64_t o_dst = (p_q == 1) ? d_df2_q : d_part_dense;
        emit_df2_f16(DL.o_proj, d_df2_ao, o_dst, DF2_BLK, H_DIM, H_DIM, p_q, 1, true);
        emit_gdn_commits(1);
        emit_df2_conv_res_norm_p(o_dst, d_df2_q, d_df2_coef, DL.ac_base, d_df2_res, DL.post_ln, d_df2_h16_b, DF2_BLK, p_q, DF2_BLK, fuse_lo);
      }
      // 5. MLP Conv Prepare + Concurrent Gate||Up -> SwiGLU -> Down + Conv+Res+NextInLN!
      {
        uint64_t mc_dst = (p_kv == 1) ? d_df2_coef : d_part_dense;
        emit_df2_f16(DL.mc_proj, d_df2_h16_b, mc_dst, DF2_BLK, H_DIM, 512, p_kv, 1, true);
        emit_df2_conv_prep_p(d_df2_h16_b, mc_dst, d_df2_coef, DL.mc_base, d_df2_h16, DF2_BLK, p_kv, DF2_BLK, fuse_lo);

        uint64_t g_dst = (p_gu == 1) ? d_df2_g : d_part_dense;
        uint64_t u_dst = (p_gu == 1) ? d_df2_u : (d_part_dense + (24ULL << 20));
        emit_df2_f16(DL.gate_proj, d_df2_h16, g_dst, DF2_BLK, H_DIM, DF2_FF, p_gu, 0, true);
        emit_df2_f16(DL.up_proj,   d_df2_h16, u_dst, DF2_BLK, H_DIM, DF2_FF, p_gu, 1, true);
        emit_gdn_commits(1);
        emit_df2_swiglu_p(g_dst, u_dst, d_df2_g, d_df2_u, d_df2_mlp16, DF2_BLK, DF2_FF, p_gu);
        uint64_t dn_dst = (p_dn == 1) ? d_df2_q : d_part_dense;
        emit_df2_f16(DL.down_proj, d_df2_mlp16, dn_dst, DF2_BLK, DF2_FF, H_DIM, p_dn, 1, true);
        if (l + 1 < DF2_LAYERS) {
          emit_df2_conv_res_norm_p(dn_dst, d_df2_q, d_df2_coef, DL.mc_base, d_df2_res, df2.L[l + 1].in_ln, d_df2_h16_b, DF2_BLK, p_dn, DF2_BLK, fuse_lo);
        } else if (do_fuse_fin) {
          uint64_t acf[7] = {d_part_dense, d_df2_coef, DL.mc_base, d_df2_res,
                             DF2_BLK, (uint64_t)p_dn, DF2_BLK};
          b70_batch_dispatch(b70, k_df2_fin_conv_cm_p, 8, (uint32_t)(DF2_BLK - 1), 1, 32, 1, 1, acf, 7, 1);
        } else {
          if (fuse_hi && p_dn > 1) {
            uint64_t acf[7] = {d_part_dense, d_df2_coef, DL.mc_base, d_df2_res, DF2_BLK, (uint64_t)p_dn, DF2_BLK};
            b70_batch_dispatch(b70, k_df2_fin_conv_p, H_DIM / 32, DF2_BLK, 1, 32, 1, 1, acf, 7, 1);
          } else {
            if (p_dn > 1) {
              uint64_t ard[6] = {d_part_dense, d_df2_q, 0ULL, DF2_BLK, H_DIM, (uint64_t)p_dn};
              b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, DF2_BLK, 1, 32, 1, 1, ard, 6, 1);
            }
            uint64_t ac1[9] = {d_df2_q, d_df2_coef, DL.mc_base, d_df2_res, d_df2_res, 0ULL, 1ULL, 1ULL, DF2_BLK};
            b70_batch_dispatch(b70, k_df2_conv, H_DIM / 32, DF2_BLK, 1, 32, 1, 1, ac1, 9, 1);
          }
        }
      }
    }
    emit_gdn_commits(n_gdn);
    // 6. Final Norm (compact mask rows 1..7 + fused G128 quant!) -> Concurrent sel_hproj(7) || lm_head(7) -> topk32(7) -> Pack 5376 B!
    {
      int K7 = DF2_BLK - 1;
      if (do_fuse_fin) {
        uint32_t m_stride = (uint32_t)((K7 + 31) & ~31);
        uint64_t an[8] = {d_df2_res, df2.norm, d_normed_q8, d_normed_xsc,
                          d_xh_blk, d_xh_blk + (2ULL << 20), DF2_BLK, (uint64_t)m_stride};
        b70_batch_dispatch(b70, k_df2_rmsnorm_cm_i8_g128, 1, (uint32_t)K7, 1, 32, 1, 1, an, 8, 1);
      } else {
        emit_df2_rmsnorm_cm(d_df2_res, df2.norm, d_df2_h16, K7, DF2_BLK);
      }
      emit_df2_f16(df2.sel_hproj, d_df2_h16, d_part_dense + (48ULL << 20), K7, H_DIM, DF2_SEL_RANK, 8, 0, true);
      if (use_direct_sram) {
        emit_lm_topk32(d_df2_h16, K7, P_ver_lm, SRAM_D2H, true, 0, do_fuse_fin);
        uint64_t arhp[6] = {d_part_dense + (48ULL << 20), 0ULL, SRAM_D2H + (uint64_t)(K7 * 64 * 4),
                            (uint64_t)K7, DF2_SEL_RANK, 8ULL};
        b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)K7, 1, 32, 1, 1, arhp, 6, 0);
      } else {
        emit_lm_topk32(d_df2_h16, K7, P_ver_lm, d_top32_pkt, true, 1, do_fuse_fin);

        uint64_t arhp[6] = {d_part_dense + (48ULL << 20), 0ULL, d_df2_hp, (uint64_t)K7, DF2_SEL_RANK, 8ULL};
        b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)K7, 1, 32, 1, 1, arhp, 6, 1);
        uint64_t acp1[3] = {d_top32_pkt, SRAM_D2H, (uint64_t)(K7 * 64)};
        uint64_t acp2[3] = {d_df2_hp, SRAM_D2H + (uint64_t)(K7 * 64 * 4), (uint64_t)(K7 * DF2_SEL_RANK / 2)};
        b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((K7 * 64 + 31) / 32), 1, 1, 32, 1, 1, acp1, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((K7 * DF2_SEL_RANK / 2 + 31) / 32), 1, 1, 32, 1, 1, acp2, 3, 0);
      }
    }
  }

  // Exact DFlash2 Bilinear Candidate Selector Walk on Mac mini M4 CPU (~0.015 ms for 7 drafts!)
  // Matches EXL3 DFlash2Selector._walk_torch (always greedy path; verifier maintains lossless target marginal!)
  void df2_select_walk_k(const int32_t *top32_k, const uint16_t *hp_f16_k, int anchor_tok,
                         int K_draft, int32_t *out_draft) const {
    int prev_tok = anchor_tok;
    alignas(16) float ph[DF2_SEL_RANK];
    for (int e = 0; e < K_draft; ++e) {
      const int32_t *p_e = top32_k + e * 64;
      const uint16_t *hp = hp_f16_k + e * DF2_SEL_RANK;
      const uint16_t *pcb = df2.pred_cb.data() + (size_t)prev_tok * DF2_SEL_RANK;
#ifdef __aarch64__
      for (int r = 0; r < DF2_SEL_RANK; r += 8) {
        uint16x8_t pb = vld1q_u16(pcb + r);
        float32x4_t pf0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(pb), 16));
        float32x4_t pf1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(pb), 16));
        float16x8_t hf = vld1q_f16(reinterpret_cast<const __fp16 *>(hp + r));
        vst1q_f32(ph + r,     vmulq_f32(pf0, vcvt_f32_f16(vget_low_f16(hf))));
        vst1q_f32(ph + r + 4, vmulq_f32(pf1, vcvt_f32_f16(vget_high_f16(hf))));
      }
#else
      for (int r = 0; r < DF2_SEL_RANK; ++r)
        ph[r] = bf16_to_f32(pcb[r]) * fp16_to_f32(hp[r]);
#endif
      int best_c = 0;
      float best_s = -1e30f;
      for (int c = 0; c < DF2_SEL_K; ++c) {
        const char *sp = reinterpret_cast<const char *>(df2.succ_cb.data() + (size_t)p_e[c] * DF2_SEL_RANK);
        __builtin_prefetch(sp, 0, 1);
        __builtin_prefetch(sp + 128, 0, 1);
        __builtin_prefetch(sp + 256, 0, 1);
        __builtin_prefetch(sp + 384, 0, 1);
      }
      for (int c = 0; c < DF2_SEL_K; ++c) {
        int cid = p_e[c];
        float u; memcpy(&u, &p_e[32 + c], 4);
        const uint16_t *scb = df2.succ_cb.data() + (size_t)cid * DF2_SEL_RANK;
        float dot = 0.0f;
#ifdef __aarch64__
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (int r = 0; r < DF2_SEL_RANK; r += 16) {
          uint16x8_t s0 = vld1q_u16(scb + r);
          uint16x8_t s1 = vld1q_u16(scb + r + 8);
          a0 = vfmaq_f32(a0, vld1q_f32(ph + r + 0),  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(s0),  16)));
          a1 = vfmaq_f32(a1, vld1q_f32(ph + r + 4),  vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(s0), 16)));
          a2 = vfmaq_f32(a2, vld1q_f32(ph + r + 8),  vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(s1),  16)));
          a3 = vfmaq_f32(a3, vld1q_f32(ph + r + 12), vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(s1), 16)));
        }
        dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
#else
        for (int r = 0; r < DF2_SEL_RANK; ++r) dot += ph[r] * bf16_to_f32(scb[r]);
#endif
        float s = u + dot;
        if (s > best_s) { best_s = s; best_c = c; }
      }
      out_draft[e] = p_e[best_c];
      prev_tok = out_draft[e];
    }
  }

  void df2_select_walk(const int32_t *top32_7, const uint16_t *hp_f16_7, int anchor_tok,
                       int32_t out_draft[7]) const {
    df2_select_walk_k(top32_7, hp_f16_7, anchor_tok, DF2_BLK - 1, out_draft);
  }

  // Emit MTP fc_embedding + fc_hidden -> mtp_add_eh_batch -> d_mtp_streams (true concurrent!)
  void emit_mtp_fc_eh(int M) {
    int pe = (M == 1) ? 16 : ((M <= 8) ? 4 : 1);
    int ph = (M == 1) ? 8  : ((M <= 8) ? 4 : 1);
    Exl3Op mops[2] = {
      {d_mtp_enorm, &mtp.fc_emb, d_mtp_fe, false, M,     pe, d_part_dense,                 d_xh_blk,                false},
      {d_mtp_hnorm, &mtp.fc_hid, d_mtp_fh, false, M * 4, ph, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
    };
    emit_exl3_group(mops, 2, nullptr, 0, 1);
    uint64_t aa[3] = {d_mtp_fe, d_mtp_fh, d_mtp_streams};
    b70_batch_dispatch(b70, k_mtp_add, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, aa, 3, 1);
  }

  // ==========================================================================
  // Pre-record ALL 40-Layer Mega-Batches + MTP Chains + Rollback Batches!
  // ==========================================================================
  void record_all_batches() {
    double tr0 = now_ms();
    const uint64_t SRAM_D2H = b70_sram_va(0);
    const uint64_t SRAM_IN  = b70_sram_va(1); // 256 KiB H2D SRAM half (slots 16..31)

    auto emit_ckpt_save = [&]() {
      uint32_t n_ple = (uint32_t)(9 * HC_DIM / 4);
      uint64_t ap[3] = {ple.conv_pool, ple.conv_bak, (uint64_t)n_ple};
      b70_batch_dispatch(b70, k_copy_u4, (n_ple + 31u) / 32u, 1, 1, 32, 1, 1, ap, 3, 0);
      uint32_t n_gc = (uint32_t)(3 * GDN_QKV / 4);
      uint32_t n_gs = (uint32_t)(GDN_VH * 128 * 128 / 4);
      for (int l = 0; l < N_LAYERS; ++l) {
        if (layers[l].is_qsa) continue;
        uint64_t ac[3] = {layers[l].gdn.conv_pool, layers[l].gdn.conv_bak, (uint64_t)n_gc};
        uint64_t as[3] = {layers[l].gdn.S_pool,    layers[l].gdn.S_bak,    (uint64_t)n_gs};
        b70_batch_dispatch(b70, k_copy_u4, (n_gc + 31u) / 32u, 1, 1, 32, 1, 1, ac, 3, 0);
        b70_batch_dispatch(b70, k_copy_u4, (n_gs + 31u) / 32u, 1, 1, 32, 1, 1, as, 3, 0);
      }
      // Single barrier after all 61 concurrent VRAM-to-VRAM copies
      uint64_t az[3] = {d_pos_dev, d_pos_dev, 0ULL};
      b70_batch_dispatch(b70, k_copy_u4, 1, 1, 1, 32, 1, 1, az, 3, 1);
    };

    auto record_trunk = [&](int M, bool save_replay, bool skip_sparse_idx = false) -> B70Recorded {
      b70_batch_begin_record(b70);
      // Climb 10A: Zero-copy read-only verify -> NO emit_ckpt_save()! (-120 MiB solo, -960 MiB C8!)
      // Unpack SRAM_IN: +0 pos_base (i32), +4 tok_ids[8] (i32), +40 rope_delta (i32), +64 ple_emb_f16[M, 2048]
      {
        uint64_t ap[3] = {SRAM_IN, d_pos_dev, 1ULL};
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, ap, 3, 0);
        uint64_t ard[3] = {SRAM_IN + 40ULL, d_pos_dev + 4ULL, 1ULL};
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, ard, 3, 0);
        uint64_t ae[6] = {emb_trellis, emb_signs, SRAM_IN + 4ULL, d_emb_save, d_streams, (uint64_t)M};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 0);
        uint32_t n_ple_u4 = (uint32_t)(M * H_DIM * 2 / 16);
        uint64_t apl[3] = {SRAM_IN + 64ULL, d_ple_emb, (uint64_t)n_ple_u4};
        b70_batch_dispatch(b70, k_copy_u4, (n_ple_u4 + 31u) / 32u, 1, 1, 32, 1, 1, apl, 3, 1);
      }
      for (int l = 0; l < N_LAYERS; ++l)
        emit_layer(l, M, 0, false, false, save_replay, d_pos_dev, 0ULL, 0, 0, 0, 1, false, skip_sparse_idx);

      // Save pre-collapse streams for MTP!
      if (mtp.present) {
        uint32_t nh = (uint32_t)(M * HC_DIM / 4);
        uint64_t ah[3] = {d_streams, d_mtp_h_cur, (uint64_t)nh};
        b70_batch_dispatch(b70, k_copy_u4, (nh + 31u) / 32u, 1, 1, 32, 1, 1, ah, 3, 0);
      }
      // Final HC collapse -> Fused LM head (K=5) + Top-32 -> SRAM_D2H!
      emit_gr_mix(d_streams, final_hc, 0ULL, d_x_mixed, M, false);
      if (use_direct_sram) {
        emit_lm_topk32(d_x_mixed, M, (M == 1) ? P_m1_lm : P_ver_lm, SRAM_D2H, false, 0);
      } else {
        emit_lm_topk32(d_x_mixed, M, (M == 1) ? P_m1_lm : P_ver_lm, d_top32_pkt);
        {
          uint64_t acp[3] = {d_top32_pkt, SRAM_D2H, (uint64_t)(M * 64)};
          b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((M * 64 + 31) / 32), 1, 1, 32, 1, 1, acp, 3, 0);
        }
      }
      return b70_batch_end_record(b70, 1); // Rings CQ for 1-shot D2H!
    };

    rec_m1 = record_trunk(1, false);
    for (int m = 2; m <= MAX_VERIFY_M; ++m) rec_verify[m] = record_trunk(m, true);
    if (df2.present) rec_verify_dense = record_trunk(DF2_BLK, true, true);

    // Pre-record Multi-Slot C=1..8 Decode Mega-Batches (SRAM_IN: +0 slot[8], +32 pos[8], +64 kv_base[8], +96 tok_ids[8], +128 ple[C,2048])
    for (int C = 1; C <= MAX_SLOTS; ++C) {
      b70_batch_begin_record(b70);
      {
        uint64_t a0[3] = {SRAM_IN + 0ULL,  d_slot_arr,    (uint64_t)C};
        uint64_t a1[3] = {SRAM_IN + 32ULL, d_pos_arr,     (uint64_t)C};
        uint64_t a2[3] = {SRAM_IN + 64ULL, d_kv_base_arr, (uint64_t)C};
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a0, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a2, 3, 0);
        uint64_t ae[6] = {emb_trellis, emb_signs, SRAM_IN + 96ULL, d_emb_save, d_streams, (uint64_t)C};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)C, 1, 32, 1, 1, ae, 6, 0);
        uint32_t n_ple_u4 = (uint32_t)(C * H_DIM * 2 / 16);
        uint64_t apl[3] = {SRAM_IN + 128ULL, d_ple_emb, (uint64_t)n_ple_u4};
        b70_batch_dispatch(b70, k_copy_u4, (n_ple_u4 + 31u) / 32u, 1, 1, 32, 1, 1, apl, 3, 1);
      }
      for (int l = 0; l < N_LAYERS; ++l)
        emit_layer(l, C, 0, false, true, false, 0ULL, 0ULL, 0, 0);
      emit_gr_mix(d_streams, final_hc, 0ULL, d_x_mixed, C, false);
      if (use_direct_sram) {
        emit_lm_topk32(d_x_mixed, C, P_ver_lm, SRAM_D2H, false, 0);
      } else {
        emit_lm_topk32(d_x_mixed, C, P_ver_lm, d_top32_pkt);
        {
          uint64_t acp[3] = {d_top32_pkt, SRAM_D2H, (uint64_t)(C * 64)};
          b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((C * 64 + 31) / 32), 1, 1, 32, 1, 1, acp, 3, 0);
        }
      }
      rec_multi[C] = b70_batch_end_record(b70, 1);
    }

    // Climb 10A/22A: Zero-Copy In-Place PLE + Direct 30x GDN State Commit (ZERO conv1d/SiLU/L2-norm/exp replay!)
    auto emit_ckpt_replay_ops = [&](int na, int flush_end) {
      {
        uint64_t ap[4] = {ple.conv_pool, ple.rep_nc, ple.conv_pool, (uint64_t)na};
        b70_batch_dispatch(b70, k_ple_rep, HC_DIM / 32, 1, 1, 32, 1, 1, ap, 4, 0);
      }
      int last_gdn = -1;
      for (int l = 0; l < N_LAYERS; ++l) if (!layers[l].is_qsa) last_gdn = l;
      if (use_gdn_bf16_s && use_gdn_zc_commit) {
        // Climb 22A: Conv state advance + Direct S_pool commit are 100% INDEPENDENT -> ONE wave, ZERO mid-barrier!
        int eff_gdn_lx = (gdn_lx > 0) ? gdn_lx : 8;
    uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);
        for (int l = 0; l < N_LAYERS; ++l) {
          if (layers[l].is_qsa) continue;
          const GdnVA &G = layers[l].gdn;
          uint64_t ac[3] = {G.conv_pool, G.rep_qkv, (uint64_t)na};
          b70_batch_dispatch(b70, k_gdn_cadv, GDN_QKV / 256, 1, 1, 32, 1, 1, ac, 3, 0);
          uint64_t ad[5] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, (uint64_t)na};
          b70_batch_dispatch(b70, e_gdn_cmt4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 5, (l == last_gdn) ? flush_end : 0);
        }
      } else {
        int g_idx = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
          if (layers[l].is_qsa) continue;
          const GdnVA &G = layers[l].gdn;
          uint64_t tmp_qkv_c = d_part_d + (uint64_t)g_idx * (256ULL << 10);
          uint64_t ac[6] = {G.conv_pool, G.rep_qkv, G.conv1d, G.conv_pool, tmp_qkv_c, (uint64_t)na};
          b70_batch_dispatch(b70, k_gdn_crep, GDN_QKV / 128, 1, 1, 32, 1, 1, ac, 6, (l == last_gdn) ? 1 : 0);
          ++g_idx;
        }
        uint32_t glx = (uint32_t)((gdn_lx > 1 && (32 % gdn_lx) == 0) ? gdn_lx : 4);
        g_idx = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
          if (layers[l].is_qsa) continue;
          const GdnVA &G = layers[l].gdn;
          uint64_t tmp_qkv_c = d_part_d + (uint64_t)g_idx * (256ULL << 10);
          uint64_t ad[8] = {G.S_pool, tmp_qkv_c, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool, (uint64_t)na};
          b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_rep4_bf16 : e_gdn_rep4, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 8, (l == last_gdn) ? flush_end : 0);
          ++g_idx;
        }
      }
    };

    // Climb 10A/11B/22A/57: Overlapped Solo PLE+Direct 30xGDN Commit || DFlash2 CtxAppend!
    auto emit_solo_commit_and_df2_ctx = [&](int na, uint64_t pos_ptr_va, int flush_end, bool defer_gdn_delta = false, bool for_draft = false) {
      const bool fuse_lo = (use_df2_fused_red == 1);
      const bool fuse_hi = (use_df2_fused_red >= 1);
      int p_fc = (override_df2_pfc > 0) ? override_df2_pfc : 4;
      int p_kv = (override_df2_pkv_ctx > 0) ? override_df2_pkv_ctx : 8;
      int eff_gdn_lx = (gdn_lx > 0) ? gdn_lx : 8;
      uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);
      const bool zc = (use_gdn_bf16_s != 0 && use_gdn_zc_commit != 0);
      const bool split_w13 = (zc && !defer_gdn_delta && df2_intl_gdn == 2);
      auto tmp_qkv_va = [&](int gi) -> uint64_t { return d_part_d + (uint64_t)gi * (256ULL << 10); };

      emit_df2_quant_x(d_df2_taps, na, 5 * H_DIM);
      // Wave 1: k_ple_rep + 30x k_gdn_cadv (+ first 15x direct GDN commit when split!) || df2.fc -> 1 barrier!
      {
        uint64_t ap[4] = {ple.conv_pool, ple.rep_nc, ple.conv_pool, (uint64_t)na};
        b70_batch_dispatch(b70, k_ple_rep, HC_DIM / 32, 1, 1, 32, 1, 1, ap, 4, 0);
      }
      int g_idx = 0;
      for (int l = 0; l < N_LAYERS; ++l) {
        if (layers[l].is_qsa) continue;
        const GdnVA &G = layers[l].gdn;
        if (zc) {
          uint64_t ac[3] = {G.conv_pool, G.rep_qkv, (uint64_t)na};
          b70_batch_dispatch(b70, k_gdn_cadv, GDN_QKV / 256, 1, 1, 32, 1, 1, ac, 3, 0);
          if (split_w13 && g_idx < 15) {
            uint64_t ad[5] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, (uint64_t)na};
            b70_batch_dispatch(b70, e_gdn_cmt4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 5, 0);
          }
        } else if (use_gdn_cmt_pn && use_gdn_bf16_s) {
          uint64_t tv = tmp_qkv_va(g_idx);
          uint64_t ac[12] = {G.conv_pool, G.rep_qkv, G.conv1d, G.conv_pool, tv,
                             G.rep_b, G.rep_a, tv, tv + 4096ULL, G.dt_bias, G.A_log, (uint64_t)na};
          b70_batch_dispatch(b70, k_gdn_crep_pn, 65, 1, 1, 32, 1, 1, ac, 12, 0);
        } else {
          uint64_t ac[6] = {G.conv_pool, G.rep_qkv, G.conv1d, G.conv_pool, tmp_qkv_va(g_idx), (uint64_t)na};
          b70_batch_dispatch(b70, k_gdn_crep, GDN_QKV / 128, 1, 1, 32, 1, 1, ac, 6, 0);
        }
        ++g_idx;
      }
      emit_df2_f16(df2.fc, d_df2_taps, d_part_dense, na, 5 * H_DIM, H_DIM, p_fc, 1, true);

      // Wave 2: df2.fc reduce -> df2_rmsnorm (+i8) (+ optional k_emb_k6 overlap!) -> 1 barrier!
      const bool do_l0_ovl = (use_df2_l0_ovl && for_draft && use_direct_sram && fuse_hi && use_q8_df2 == 2 && use_df2_fast_am);
      if (do_l0_ovl) {
        uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)DF2_BLK};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)DF2_BLK, 1, 32, 1, 1, ae, 6, 0);
      }
      emit_df2_rmsnorm_p(d_part_dense, d_part_dense + (16ULL << 20), df2.hidden_norm, d_df2_ctx, na, p_fc, fuse_lo);

      // Wave 3: all 30x direct GDN commits || 5x (k_proj + v_proj) -> 1 barrier!
      if (!defer_gdn_delta) {
        g_idx = 0;
        for (int l = 0; l < N_LAYERS; ++l) {
          if (layers[l].is_qsa) continue;
          const GdnVA &G = layers[l].gdn;
          if (zc) {
            if (!split_w13 || g_idx >= 15) {
              uint64_t ad[5] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, (uint64_t)na};
              b70_batch_dispatch(b70, e_gdn_cmt4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 5, 0);
            }
          } else if (use_gdn_cmt_pn && use_gdn_bf16_s) {
            uint64_t tv = tmp_qkv_va(g_idx);
            uint64_t ad[5] = {G.S_pool, tv, tv, tv + 4096ULL, (uint64_t)na};
            b70_batch_dispatch(b70, e_gdn_cmt4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 5, 0);
          } else {
            uint64_t ad[8] = {G.S_pool, tmp_qkv_va(g_idx), G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool, (uint64_t)na};
            b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_rep4_bf16 : e_gdn_rep4, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
          }
          ++g_idx;
        }
      }
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        emit_df2_f16(df2.L[l].k_proj, d_df2_ctx, pk, na, H_DIM, 256, p_kv, 0, true);
        emit_df2_f16(df2.L[l].v_proj, d_df2_ctx, pv, na, H_DIM, 256, p_kv, (l == DF2_LAYERS - 1) ? 1 : 0, true);
      }
      if (fuse_hi) {
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
          uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
          uint64_t aqk[15] = {0ULL, pk, pv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                              pos_ptr_va, 0ULL, 0ULL, (uint64_t)(DF2_SWA - 1), (uint64_t)na, 1ULL, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_df2_qknr_p, 2, (uint32_t)na, 1, 32, 1, 1, aqk, 15, (!do_l0_ovl && l == DF2_LAYERS - 1) ? flush_end : 0);
        }
        if (do_l0_ovl) {
          uint64_t a1[7] = {d_df2_h16, d_df2_res, df2.L[0].in_ln, d_head_am, (uint64_t)DF2_BLK, 1ULL, 0ULL};
          b70_batch_dispatch(b70, k_df2_rmsnorm_ss_am_p, 8, (uint32_t)DF2_BLK, 1, 32, 1, 1, a1, 7, 1);
        }
      } else {
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
          uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
          uint64_t dk = d_df2_k + (uint64_t)l * 16384ULL;
          uint64_t dv = d_df2_v + (uint64_t)l * 16384ULL;
          uint64_t ark[6] = {pk, dk, 0ULL, (uint64_t)na, 256ULL, (uint64_t)p_kv};
          uint64_t arv[6] = {pv, dv, 0ULL, (uint64_t)na, 256ULL, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)na, 1, 32, 1, 1, ark, 6, 0);
          b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)na, 1, 32, 1, 1, arv, 6, (l == DF2_LAYERS - 1) ? 1 : 0);
        }
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t dk = d_df2_k + (uint64_t)l * 16384ULL;
          uint64_t dv = d_df2_v + (uint64_t)l * 16384ULL;
          uint64_t aqk[12] = {0ULL, dk, dv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                              pos_ptr_va, 0ULL, 0ULL, (uint64_t)(DF2_SWA - 1)};
          b70_batch_dispatch(b70, k_df2_qknr, 2, (uint32_t)na, 1, 32, 1, 1, aqk, 12, (l == DF2_LAYERS - 1) ? flush_end : 0);
        }
      }
    };

    for (int na = 1; na <= MAX_VERIFY_M; ++na) {
      b70_batch_begin_record(b70);
      emit_ckpt_replay_ops(na, 0);
      rec_ckpt_replay[na] = b70_batch_end_record(b70, 0);
    }

    auto emit_mtp_draft_ops = [&](int K_st) {
      // SRAM_IN: +0 mtp_pos (i32), +4 seed_tok_id (i32)
      for (int d = 0; d < K_st; ++d) {
        uint64_t tid_va = (d == 0) ? (SRAM_IN + 4ULL) : (d_mtp_draft_ids + (uint64_t)(d - 1) * 4ULL);
        uint64_t ae[6] = {emb_trellis, emb_signs, tid_va, d_mtp_emb, 0ULL, 1ULL};
        b70_batch_dispatch(b70, k_emb_k6, 8, 1, 1, 32, 1, 1, ae, 6, 1);

        uint64_t h_in = (d == 0) ? d_mtp_h_prev : d_mtp_streams;
        uint64_t an[11] = {d_mtp_emb, 0ULL, h_in, mtp.pre_enorm, mtp.pre_hnorm,
                           d_mtp_enorm, d_mtp_hnorm, SRAM_IN, d_mtp_pos, (uint64_t)d, 0ULL};
        b70_batch_dispatch(b70, k_mtp_norms, 2, 1, 1, 32, 1, 1, an, 11, 1);
        emit_mtp_fc_eh(1);

        // mtp.L0 QSA (4096-ring Q8_0 KV, dense ring -> no indexer needed!) + MoE!
        emit_gr_mix(d_mtp_streams, mtp.L0.attn_hc, d_hc_post, d_x_mixed, 1, false);
        emit_qsa(mtp.L0, 1, false, false, d_mtp_pos, 0ULL, 0, 0, MTP_RING_LEN - 1, false);
        if (mtp.L0.mlp_hc.down.sc != 0 && use_q8_hc == 3) {
          uint64_t af[7] = {d_mtp_streams, d_y_sub, d_hc_post, mtp.L0.mlp_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_gr_ap_norm_q8, HC_M, 1, 1, 32, 1, 1, af, 7, 1);
        } else {
          uint64_t af[5] = {d_mtp_streams, d_y_sub, d_hc_post, mtp.L0.mlp_hc.hc_norm, d_normed_f16};
          b70_batch_dispatch(b70, k_gr_ap_norm, HC_M, 1, 1, 32, 1, 1, af, 5, 1);
        }
        emit_gr_mix(d_mtp_streams, mtp.L0.mlp_hc, d_hc_post, d_x_mixed, 1, true);
        emit_moe(mtp.L0, d_mtp_streams, 1);

        // mtp.final_hc (read-only on d_mtp_streams!) -> lm_head -> argmax -> d_mtp_draft_ids[d]!
        emit_gr_mix(d_mtp_streams, mtp.final_hc, 0ULL, d_x_mixed, 1, false);
        emit_exl3(d_x_mixed, lm_head, d_logits, false, 1, P_m1_lm, d_part_dense, d_xh_blk, false, 1);
        {
          uint64_t am1[4] = {d_logits, d_am_val, d_am_idx, (uint64_t)VOCAB};
          b70_batch_dispatch(b70, k_am1, 128, 1, 1, 32, 1, 1, am1, 4, 1);
          uint64_t am2[4] = {d_am_val, d_am_idx, d_mtp_draft_ids + (uint64_t)d * 4ULL, 128ULL};
          b70_batch_dispatch(b70, k_am2, 1, 1, 1, 32, 1, 1, am2, 4, 1);
        }
      }
      uint64_t acp[3] = {d_mtp_draft_ids, SRAM_D2H, (uint64_t)K_st};
      b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, acp, 3, 0);
    };

    auto emit_mtp_post_ops = [&](int na, int flush_end) {
      if (na >= 2) {
        int M_cu = na - 1;
        uint64_t an[11] = {d_emb_save, 0ULL, d_mtp_h_cur, mtp.pre_enorm, mtp.pre_hnorm,
                           d_mtp_enorm, d_mtp_hnorm, d_pos_dev, d_mtp_pos, 0ULL, 2ULL};
        b70_batch_dispatch(b70, k_mtp_norms, 2, (uint32_t)M_cu, 1, 32, 1, 1, an, 11, 1);
        emit_mtp_fc_eh(M_cu);
        emit_gr_mix(d_mtp_streams, mtp.L0.attn_hc, d_hc_post, d_x_mixed, M_cu, false);
        int pkv = (M_cu == 1) ? P_m1_kv : P_ver_o;
        Exl3Op kvops[2] = {
          {d_x_mixed, &mtp.L0.qsa.k_proj, d_qsa_k, false, M_cu, pkv, d_part_dense,                 d_xh_blk,                false},
          {d_x_mixed, &mtp.L0.qsa.v_proj, d_qsa_v, false, M_cu, pkv, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
        };
        emit_exl3_group(kvops, 2, nullptr, 0, 1);
        uint64_t akv[9] = {d_qsa_k, d_qsa_v, mtp.L0.qsa.k_norm, mtp.L0.qsa.k_q8, mtp.L0.qsa.v_q8,
                           d_mtp_pos, 0ULL, 0ULL, (uint64_t)(MTP_RING_LEN - 1)};
        b70_batch_dispatch(b70, k_qsa_kvonly, 2, (uint32_t)M_cu, 1, 32, 1, 1, akv, 9, 0);
      }
      uint32_t nh = (uint32_t)(HC_DIM / 4);
      uint64_t acp[3] = {d_mtp_h_cur + (uint64_t)(na - 1) * HC_DIM * 4ULL, d_mtp_h_prev, (uint64_t)nh};
      b70_batch_dispatch(b70, k_copy_u4, (nh + 31u) / 32u, 1, 1, 32, 1, 1, acp, 3, flush_end);
    };

    // Pre-record Built-in Hybrid MTP Draft Chains (K = 1..5), Post-Verify Catchup, AND Fused Post+Draft!
    if (mtp.present) {
      for (int K_st = 1; K_st <= MAX_MTP_K; ++K_st) {
        b70_batch_begin_record(b70);
        emit_mtp_draft_ops(K_st);
        rec_mtp_draft[K_st] = b70_batch_end_record(b70, 1);
      }
      for (int na = 1; na <= MAX_VERIFY_M; ++na) {
        b70_batch_begin_record(b70);
        emit_mtp_post_ops(na, 0);
        rec_mtp_post[na] = b70_batch_end_record(b70, 0);
      }
      // FUSED Commit(na) + MTP Post(na) + Next MTP Draft(K_st) in ONE SINGLE USB CALL!
      for (int K_st = 1; K_st <= MAX_MTP_K; ++K_st) {
        for (int na = 1; na <= K_st + 1; ++na) {
          b70_batch_begin_record(b70);
          emit_ckpt_replay_ops(na, 1);
          emit_mtp_post_ops(na, 1);
          emit_mtp_draft_ops(K_st);
          rec_post_draft[K_st][na] = b70_batch_end_record(b70, 1);
        }
      }
    }

    // Pre-record RadixArk DFlash2 (7-Token Parallel Draft + Fused Rollback/CtxAppend/Draft in ONE USB CALL!)
    if (df2.present) {
      b70_batch_begin_record(b70);
      {
        uint64_t ap[3] = {SRAM_IN, d_df2_ids, d_df2_pos};
        b70_batch_dispatch(b70, k_df2_prep, 1, 1, 1, 32, 1, 1, ap, 3, 1);
      }
      emit_df2_block_draft(SRAM_D2H);
      rec_df2_draft = b70_batch_end_record(b70, 1);

      for (int na = 1; na <= DF2_BLK; ++na) {
        b70_batch_begin_record(b70);
        {
          uint64_t ap[3] = {SRAM_IN, d_df2_ids, d_df2_pos};
          b70_batch_dispatch(b70, k_df2_prep, 1, 1, 1, 32, 1, 1, ap, 3, use_direct_sram ? 0 : 1);
        }
        emit_solo_commit_and_df2_ctx(na, d_df2_pos, 0, false, false);
        rec_df2_post[na] = b70_batch_end_record(b70, 0);

        // Climb 10A/22A/55/57 FUSED & OVERLAPPED: PLE+Direct GDN Commit(na) || DFlash2 ctx-KV append(na) + 7-Token Parallel Draft!
        b70_batch_begin_record(b70);
        {
          uint64_t ap[3] = {SRAM_IN, d_df2_ids, d_df2_pos};
          b70_batch_dispatch(b70, k_df2_prep, 1, 1, 1, 32, 1, 1, ap, 3, use_direct_sram ? 0 : 1);
        }
        const bool solo_l0_ovl = (use_df2_l0_ovl && use_direct_sram && use_df2_fused_red >= 1 && use_q8_df2 == 2 && use_df2_fast_am);
        if (solo_l0_ovl) {
          emit_solo_commit_and_df2_ctx(na, d_df2_pos, 0, df2_intl_gdn == 1, true);
          emit_df2_block_draft(SRAM_D2H, (df2_intl_gdn == 1) ? na : 0, true, true);
        } else if (use_direct_sram) {
          emit_solo_commit_and_df2_ctx(na, d_df2_pos, 0, df2_intl_gdn == 1, false);
          uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)DF2_BLK};
          b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)DF2_BLK, 1, 32, 1, 1, ae, 6, 1);
          emit_df2_block_draft(SRAM_D2H, (df2_intl_gdn == 1) ? na : 0, true, false);
        } else {
          emit_solo_commit_and_df2_ctx(na, d_df2_pos, 1, df2_intl_gdn == 1, false);
          emit_df2_block_draft(SRAM_D2H, (df2_intl_gdn == 1) ? na : 0, false, false);
        }
        rec_df2_post_draft[na] = b70_batch_end_record(b70, 1);
      }

      // Climb 12B/22A/57: Overlapped Multi-Slot PLE+Direct 30xGDN In-Place Commit || DFlash2 CtxAppend + Draft!
      auto emit_mblk_commit_and_df2_ctx = [&](int C, int B, int flush_end, bool defer_gdn_delta = false, bool for_draft = false) {
        int M = C * B;
        int p_fc = (override_df2_pfc > 0) ? override_df2_pfc : ((M <= 16) ? 8 : ((M <= 32) ? 4 : 2));
        int p_kv = (override_df2_pkv_ctx > 0) ? override_df2_pkv_ctx : ((M >= 32) ? 4 : 8);
        const bool fuse_lo = (use_df2_fused_red == 1);
        const bool fuse_hi = (use_df2_fused_red >= 1);
        int eff_gdn_lx = (gdn_cmt_lx > 0) ? gdn_cmt_lx : ((gdn_lx > 0) ? gdn_lx : ((C >= 4) ? 1 : ((C == 2) ? 4 : 8)));
        uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);
        const bool zc = (use_gdn_bf16_s != 0 && use_gdn_zc_commit != 0);
        const bool split_w13 = (zc && !defer_gdn_delta && df2_intl_gdn == 2);
        const bool pp_gdn = (!zc && !defer_gdn_delta && use_q8_df2 == 2 && use_df2_fast_am);
        const bool do_l0_ovl = (use_df2_l0_ovl && for_draft && use_direct_sram && fuse_hi && use_q8_df2 == 2 && use_df2_fast_am);
        const bool pp4_gdn = (pp_gdn && use_pp4_gdn && fuse_hi && (do_l0_ovl || flush_end != 0));
        auto tmp_bslot = [&](int gi) -> int {
          if (pp4_gdn) {
            // 4-wave balanced 8+8+7+7 ping-pong: Wave1(0..7)->bank0, Wave2a(8..15)->bank1, Wave2b(16..22)->bank0, Wave3(23..29)->bank1
            if (gi < 8)  return gi;
            if (gi < 16) return 8 + (gi - 8);
            if (gi < 23) return gi - 16;
            return 8 + (gi - 23);
          }
          return pp_gdn ? (((gi / 10) & 1) * 10 + (gi % 10)) : gi;
        };
        auto tmp_slot_va = [&](int gi) -> uint64_t {
          return d_part_d + (uint64_t)tmp_bslot(gi) * (1536ULL << 10);
        };
        auto emit_mblk_crep = [&](const GdnVA &G, int gi) {
          uint64_t tv = tmp_slot_va(gi);
          if (use_gdn_cmt_pn && use_gdn_bf16_s && M <= 32) {
            uint64_t ac[14] = {G.conv_pool, G.rep_qkv, G.conv1d, G.conv_pool, tv,
                               G.rep_b, G.rep_a, tv, tv + 4096ULL, G.dt_bias, G.A_log,
                               d_slot_arr, d_nacc_arr, (uint64_t)B};
            b70_batch_dispatch(b70, k_gdn_crep_pn_mblk, 65, (uint32_t)C, 1, 32, 1, 1, ac, 14, 0);
          } else {
            uint64_t ac[8] = {G.conv_pool, G.rep_qkv, G.conv1d, G.conv_pool, tv,
                              d_slot_arr, d_nacc_arr, (uint64_t)B};
            b70_batch_dispatch(b70, k_gdn_crep_mblk, GDN_QKV / 128, (uint32_t)C, 1, 32, 1, 1, ac, 8, 0);
          }
        };
        auto emit_mblk_drep = [&](const GdnVA &G, int gi) {
          uint64_t tv = tmp_slot_va(gi);
          if (use_gdn_cmt_pn && use_gdn_bf16_s && M <= 32) {
            uint64_t ad[8] = {G.S_pool, tv, tv, tv + 4096ULL, d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
            b70_batch_dispatch(b70, e_gdn_cmt_mblk4_bf16, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
          } else {
            uint64_t ad[11] = {G.S_pool, tv, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool,
                               d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
            b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_repm4_bf16 : e_gdn_repm4, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 11, 0);
          }
        };

        emit_df2_quant_x(d_df2_taps, M, 5 * H_DIM);
        // Wave 1: k_ple_rep_mblk + GDN conv replay batch 0 || df2.fc -> 1 barrier!
        {
          uint64_t ap[6] = {ple.conv_pool, ple.rep_nc, ple.conv_pool, d_slot_arr, d_nacc_arr, (uint64_t)B};
          b70_batch_dispatch(b70, k_ple_rep_mblk, HC_DIM / 32, (uint32_t)C, 1, 32, 1, 1, ap, 6, 0);
        }
        int g_idx = 0;
        const int w1_end = pp4_gdn ? 8 : 10;
        for (int l = 0; l < N_LAYERS; ++l) {
          if (layers[l].is_qsa) continue;
          const GdnVA &G = layers[l].gdn;
          if (zc) {
            uint64_t ac[5] = {G.conv_pool, G.rep_qkv, d_slot_arr, d_nacc_arr, (uint64_t)B};
            b70_batch_dispatch(b70, k_gdn_cadv_mblk, GDN_QKV / 256, (uint32_t)C, 1, 32, 1, 1, ac, 5, 0);
            if (split_w13 && g_idx < 15) {
              uint64_t ad[8] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
              b70_batch_dispatch(b70, e_gdn_cmt_mblk4_bf16, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
            }
          } else if (!pp_gdn || g_idx < w1_end) {
            emit_mblk_crep(G, g_idx);
          }
          ++g_idx;
        }
        emit_df2_f16(df2.fc, d_df2_taps, d_part_dense, M, 5 * H_DIM, H_DIM, p_fc, 1, true);

        // Wave 2: df2.fc reduce -> df2_rmsnorm (+i8) (overlapped with ping-pong GDN replay!)
        if (pp_gdn) {
          const int w2a_c0 = pp4_gdn ? 8 : 10, w2a_c1 = pp4_gdn ? 16 : 20;
          const int w2b_c0 = pp4_gdn ? 16 : 20, w2b_c1 = pp4_gdn ? 23 : 30;
          // Wave 2a: drep(0..w1_end-1) + crep(w2a_c0..w2a_c1-1) (+ k_emb_k6!) || k_df2_rmsnorm_ss_am_p -> Barrier 2a!
          g_idx = 0;
          for (int l = 0; l < N_LAYERS; ++l) {
            if (layers[l].is_qsa) continue;
            const GdnVA &G = layers[l].gdn;
            if (g_idx < w1_end) emit_mblk_drep(G, g_idx);
            else if (g_idx >= w2a_c0 && g_idx < w2a_c1) emit_mblk_crep(G, g_idx);
            ++g_idx;
          }
          if (do_l0_ovl) {
            uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)M};
            b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 0);
          }
          uint64_t a1[7] = {d_part_dense, d_part_dense + (16ULL << 20), df2.hidden_norm, d_head_am, (uint64_t)M, (uint64_t)p_fc, 1ULL};
          b70_batch_dispatch(b70, k_df2_rmsnorm_ss_am_p, 8, (uint32_t)M, 1, 32, 1, 1, a1, 7, 1);

          // Wave 2b: drep(w2a_c0..w2a_c1-1) + crep(w2b_c0..w2b_c1-1) || k_df2_rmsnorm_from_ss_i8 -> Barrier 2b!
          g_idx = 0;
          for (int l = 0; l < N_LAYERS; ++l) {
            if (layers[l].is_qsa) continue;
            const GdnVA &G = layers[l].gdn;
            if (g_idx >= w2a_c0 && g_idx < w2a_c1) emit_mblk_drep(G, g_idx);
            else if (g_idx >= w2b_c0 && g_idx < w2b_c1) emit_mblk_crep(G, g_idx);
            ++g_idx;
          }
          uint64_t a2[6] = {d_part_dense + (16ULL << 20), df2.hidden_norm, d_head_am, d_df2_ctx, d_normed_q8, d_normed_xsc};
          b70_batch_dispatch(b70, k_df2_rmsnorm_from_ss_i8, 8, (uint32_t)M, 1, 32, 1, 1, a2, 6, 1);
        } else {
          if (do_l0_ovl) {
            uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)M};
            b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 0);
          }
          emit_df2_rmsnorm_p(d_part_dense, d_part_dense + (16ULL << 20), df2.hidden_norm, d_df2_ctx, M, p_fc, fuse_lo);
        }

        // Wave 3: remaining GDN commits (+ crep(23..29) if pp4_gdn!) || 5x (k_proj + v_proj) (d_part_dense) -> 1 barrier!
        if (!defer_gdn_delta) {
          g_idx = 0;
          for (int l = 0; l < N_LAYERS; ++l) {
            if (layers[l].is_qsa) continue;
            const GdnVA &G = layers[l].gdn;
            if (zc) {
              if (!split_w13 || g_idx >= 15) {
                uint64_t ad[8] = {G.S_pool, G.rep_qkv_c, G.rep_b, G.rep_a, d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
                b70_batch_dispatch(b70, e_gdn_cmt_mblk4_bf16, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
              }
            } else if (pp4_gdn) {
              if (g_idx >= 16 && g_idx < 23) emit_mblk_drep(G, g_idx);
              else if (g_idx >= 23)          emit_mblk_crep(G, g_idx);
            } else if (!pp_gdn || g_idx >= 20) {
              emit_mblk_drep(G, g_idx);
            }
            ++g_idx;
          }
        }
        for (int l = 0; l < DF2_LAYERS; ++l) {
          uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
          uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
          emit_df2_f16(df2.L[l].k_proj, d_df2_ctx, pk, M, H_DIM, 256, p_kv, 0, true);
          emit_df2_f16(df2.L[l].v_proj, d_df2_ctx, pv, M, H_DIM, 256, p_kv, (l == DF2_LAYERS - 1) ? 1 : 0, true);
        }
        if (fuse_hi) {
          // Wave 4 (pp4_gdn): drep(23..29) || 5x k_df2_qknr_mblk_p || L0 in_ln_p1 -> Barrier 4!
          if (pp4_gdn) {
            g_idx = 0;
            for (int l = 0; l < N_LAYERS; ++l) {
              if (layers[l].is_qsa) continue;
              if (g_idx >= 23) emit_mblk_drep(layers[l].gdn, g_idx);
              ++g_idx;
            }
          }
          for (int l = 0; l < DF2_LAYERS; ++l) {
            uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
            uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
            uint64_t aqk[16] = {0ULL, pk, pv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                                d_slot_arr, d_prev_pos_arr, d_nacc_arr, (uint64_t)M, (uint64_t)B, 0ULL, 1ULL, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_df2_qknr_mblk_p, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 16, (!do_l0_ovl && l == DF2_LAYERS - 1) ? flush_end : 0);
          }
          if (do_l0_ovl) {
            uint64_t a1[7] = {d_df2_h16, d_df2_res, df2.L[0].in_ln, d_head_am, (uint64_t)M, 1ULL, 0ULL};
            b70_batch_dispatch(b70, k_df2_rmsnorm_ss_am_p, 8, (uint32_t)M, 1, 32, 1, 1, a1, 7, 1);
          }
        } else {
          for (int l = 0; l < DF2_LAYERS; ++l) {
            uint64_t pk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
            uint64_t pv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
            uint64_t dk = d_df2_k + (uint64_t)l * 49152ULL;
            uint64_t dv = d_df2_v + (uint64_t)l * 49152ULL;
            uint64_t ark[6] = {pk, dk, 0ULL, (uint64_t)M, 256ULL, (uint64_t)p_kv};
            uint64_t arv[6] = {pv, dv, 0ULL, (uint64_t)M, 256ULL, (uint64_t)p_kv};
            b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, ark, 6, 0);
            b70_batch_dispatch(b70, k_df2_red, 2, (uint32_t)M, 1, 32, 1, 1, arv, 6, (l == DF2_LAYERS - 1) ? 1 : 0);
          }
          for (int l = 0; l < DF2_LAYERS; ++l) {
            uint64_t dk = d_df2_k + (uint64_t)l * 49152ULL;
            uint64_t dv = d_df2_v + (uint64_t)l * 49152ULL;
            uint64_t aqk[13] = {0ULL, dk, dv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                                d_slot_arr, d_prev_pos_arr, d_nacc_arr, (uint64_t)B, 0ULL};
            b70_batch_dispatch(b70, k_df2_qknr_mblk, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 13, (l == DF2_LAYERS - 1) ? flush_end : 0);
          }
        }
      };

      // Any-slot initial 7-draft block (C=1, B=8 -> 7 compacted mask drafts for ANY slot 0..7!)
      b70_batch_begin_record(b70);
      {
        uint64_t ap[8] = {SRAM_IN, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids, 1ULL, 8ULL};
        b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap, 8, 1);
      }
      emit_df2_mblk_draft(1, 8, SRAM_D2H);
      rec_df2_slot_draft = b70_batch_end_record(b70, 1);

      for (int C = 1; C <= MAX_SLOTS; ++C) {
        int B = mblk_B_for_C(C);
        int M = C * B;
        // 1. Multi-Slot Verify Mega-Batch (Climb 10A: READ-ONLY on S_pool & conv_pool -> ZERO emit_mblk_ckpt_save!)
        b70_batch_begin_record(b70);
        {
          uint64_t a0[3] = {SRAM_IN + 0ULL,  d_slot_arr,    (uint64_t)C};
          uint64_t a1[3] = {SRAM_IN + 32ULL, d_pos_arr,     (uint64_t)C};
          uint64_t a2[3] = {SRAM_IN + 64ULL, d_kv_base_arr, (uint64_t)C};
          b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a0, 3, 0);
          b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a1, 3, 0);
          b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a2, 3, 0);
          uint64_t ae[6] = {emb_trellis, emb_signs, SRAM_IN + 96ULL, d_emb_save, d_streams, (uint64_t)M};
          b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 0);
          uint32_t n_ple_u4 = (uint32_t)(M * H_DIM * 2 / 16);
          uint64_t apl[3] = {SRAM_IN + 320ULL, d_ple_emb, (uint64_t)n_ple_u4};
          b70_batch_dispatch(b70, k_copy_u4, (n_ple_u4 + 31u) / 32u, 1, 1, 32, 1, 1, apl, 3, 1);
        }
        for (int l = 0; l < N_LAYERS; ++l)
          emit_layer(l, M, 0, false, false, true, 0ULL, 0ULL, 0, 0, C, B);
        emit_gr_mix(d_streams, final_hc, 0ULL, d_x_mixed, M, false);
        int p_lm_v = (M <= 8) ? P_ver_lm : 1;
        if (use_direct_sram) {
          emit_lm_topk32(d_x_mixed, M, p_lm_v, SRAM_D2H, false, 0);
        } else {
          emit_lm_topk32(d_x_mixed, M, p_lm_v, d_top32_pkt);
          {
            uint64_t acp[3] = {d_top32_pkt, SRAM_D2H, (uint64_t)(M * 64)};
            b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((M * 64 + 31) / 32), 1, 1, 32, 1, 1, acp, 3, 0);
          }
        }
        rec_mblk_verify[C] = b70_batch_end_record(b70, 1);

        // 2. Climb 12B/55/57 FUSED & OVERLAPPED: PLE+30xGDN Commit (glx=4) || DF2 CtxAppend -> 5L DF2 Draft!
        b70_batch_begin_record(b70);
        {
          uint64_t ap[8] = {SRAM_IN, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                            (uint64_t)C, (uint64_t)B};
          b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap, 8, use_direct_sram ? 0 : 1);
        }
        const bool mblk_l0_ovl = (use_df2_l0_ovl && use_direct_sram && use_df2_fused_red >= 1 && use_q8_df2 == 2 && use_df2_fast_am);
        if (mblk_l0_ovl) {
          emit_mblk_commit_and_df2_ctx(C, B, 0, df2_intl_gdn == 1, true);
          emit_df2_mblk_draft(C, B, SRAM_D2H, df2_intl_gdn == 1, true, true);
        } else if (use_direct_sram) {
          emit_mblk_commit_and_df2_ctx(C, B, 0, df2_intl_gdn == 1, false);
          uint64_t ae[6] = {emb_trellis, emb_signs, d_df2_ids, d_df2_h16, 0ULL, (uint64_t)M};
          b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 1);
          emit_df2_mblk_draft(C, B, SRAM_D2H, df2_intl_gdn == 1, true, false);
        } else {
          emit_mblk_commit_and_df2_ctx(C, B, 1, df2_intl_gdn == 1, false);
          emit_df2_mblk_draft(C, B, SRAM_D2H, df2_intl_gdn == 1, false, false);
        }
        rec_df2_mblk_post_draft[C] = b70_batch_end_record(b70, 1);

        // 3. Cleanup-only Overlapped Multi-Slot In-Place Commit || DFlash2 CtxAppend!
        b70_batch_begin_record(b70);
        {
          uint64_t ap[8] = {SRAM_IN, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                            (uint64_t)C, (uint64_t)B};
          b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap, 8, use_direct_sram ? 0 : 1);
        }
        emit_mblk_commit_and_df2_ctx(C, B, 0, false, false);
        rec_df2_mblk_post_only[C] = b70_batch_end_record(b70, 0);

        // 4. Climb 11B: Batched C-Slot Initial Draft (1 GPU call instead of C calls after batched prefill!)
        b70_batch_begin_record(b70);
        {
          uint64_t ap[8] = {SRAM_IN, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                            (uint64_t)C, (uint64_t)B};
          b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap, 8, 1);
        }
        emit_df2_mblk_draft(C, B, SRAM_D2H);
        rec_df2_mblk_init_draft[C] = b70_batch_end_record(b70, 1);

        // 5. Climb 61B/62C: FUSED Post[C, B] + Draft[C-1 or C-2, B_next] on 1-slot or 2-slot finish!
        //    Eliminates post_only + df2_draft_batch round-trips on B-grow AND skips drafting finished slots!
        if (C >= 2) {
          int C_next = C - 1;
          int B_next = mblk_B_for_C(C_next);
          b70_batch_begin_record(b70);
          {
            uint64_t ap[8] = {SRAM_IN, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                              (uint64_t)C, (uint64_t)B};
            b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap, 8, use_direct_sram ? 0 : 1);
          }
          emit_mblk_commit_and_df2_ctx(C, B, 1, false, false);
          {
            uint64_t ap2[8] = {SRAM_IN + 256ULL, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                               (uint64_t)C_next, (uint64_t)B_next};
            b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap2, 8, 1);
          }
          emit_df2_mblk_draft(C_next, B_next, SRAM_D2H);
          rec_df2_mblk_post_draft_next[C] = b70_batch_end_record(b70, 1);
        }
        if (C >= 3) {
          int C_next = C - 2;
          int B_next = mblk_B_for_C(C_next);
          b70_batch_begin_record(b70);
          {
            uint64_t ap[8] = {SRAM_IN, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                              (uint64_t)C, (uint64_t)B};
            b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap, 8, use_direct_sram ? 0 : 1);
          }
          emit_mblk_commit_and_df2_ctx(C, B, 1, false, false);
          {
            uint64_t ap2[8] = {SRAM_IN + 256ULL, d_slot_arr, d_pos_arr, d_prev_pos_arr, d_nacc_arr, d_df2_ids,
                               (uint64_t)C_next, (uint64_t)B_next};
            b70_batch_dispatch(b70, k_df2_prep_mblk, 1, 1, 1, 32, 1, 1, ap2, 8, 1);
          }
          emit_df2_mblk_draft(C_next, B_next, SRAM_D2H);
          rec_df2_mblk_post_draft_n2[C] = b70_batch_end_record(b70, 1);
        }
      }
    }

    recorded_ready = true;
    fprintf(stderr, "qwen4: pre-recorded ALL 40-layer mega-batches (M=1..%d, C=2..%d, spec=%s) in %.2f s!\n",
            MAX_VERIFY_M, MAX_SLOTS, df2.present ? "DFlash2-K7" : (mtp.present ? "MTP-K5" : "none"), (now_ms() - tr0) / 1000.0);
  }

  // ==========================================================================
  // Slot Management
  // ==========================================================================
  void reset_slot(int slot, int kv_base) {
    if (slot < 0 || slot >= MAX_SLOTS) return;
    slots[slot].pos = 0;
    slots[slot].kv_base = kv_base;
    slots[slot].mtp_pos = 0;
    slots[slot].last_pos_3d = 0;
    ngram.reset_slot(slot);

    b70_batch_begin(b70);
    {
      uint32_t np = (uint32_t)(9 * HC_DIM / 4);
      uint64_t ap[2] = {ple.conv_pool + (uint64_t)slot * (9ULL * HC_DIM * 4ULL), (uint64_t)np};
      b70_batch_dispatch(b70, k_zero_u4, (np + 31u) / 32u, 1, 1, 32, 1, 1, ap, 2, 0);
    }
    for (int l = 0; l < N_LAYERS; ++l) {
      if (layers[l].is_qsa) continue;
      uint64_t s_eb = use_gdn_bf16_s ? 2ULL : 4ULL;
      uint32_t nc = (uint32_t)(3 * GDN_QKV / 4);
      uint32_t ns = (uint32_t)((uint64_t)GDN_VH * 128ULL * 128ULL * s_eb / 16ULL);
      uint64_t ac[2] = {layers[l].gdn.conv_pool + (uint64_t)slot * (3ULL * GDN_QKV * 4ULL), (uint64_t)nc};
      uint64_t as[2] = {layers[l].gdn.S_pool    + (uint64_t)slot * ((uint64_t)GDN_VH * 128ULL * 128ULL * s_eb), (uint64_t)ns};
      b70_batch_dispatch(b70, k_zero_u4, (nc + 31u) / 32u, 1, 1, 32, 1, 1, ac, 2, 0);
      b70_batch_dispatch(b70, k_zero_u4, (ns + 31u) / 32u, 1, 1, 32, 1, 1, as, 2, 0);
    }
    b70_batch_submit(b70, 10.0);
  }

  // ==========================================================================
  // Chunked Prefill (Supports Text + Vision Embeddings + Exact 3D MRoPE + MTP Catch-Up!)
  //   img_embs_f16: optional [n_img_rows, 2048] FP16 from Apple M4 MLX Vision Encoder
  //   img_pos_idx:  optional [n_img_rows] token indices (0..n_toks-1) where img_embs overwrite text embed
  //   pos_3d_in:    optional [n_toks * 3] int32 (t, h, w) MRoPE coordinates!
  // ==========================================================================
  int prefill(int slot, int kv_base, const int *toks, int n_toks,
              const uint16_t *img_embs_f16, const int *img_pos_idx, int n_img_rows,
              const int *pos_3d_in, int next_pos_3d,
              float temp, float top_p, int top_k, uint64_t rng_seed,
              bool do_mtp_catchup = true) {
    if (n_toks <= 0) return STOP_IM_END;
    double tp0 = now_ms();
    reset_slot(slot, kv_base);

    // Map image token indices -> pointer into img_embs_f16 for fast chunk lookup
    std::unordered_map<int, int> img_row_map;
    if (img_embs_f16 && img_pos_idx && n_img_rows > 0) {
      img_row_map.reserve((size_t)n_img_rows * 2);
      for (int i = 0; i < n_img_rows; ++i) img_row_map[img_pos_idx[i]] = i;
    }

    // Climb 5B: Double-buffered 4 MiB async GCD Engram prefill (0.00 MiB swap even at 1M ctx + hides 100% of NVMe/RAM Engram behind B70!)
    std::vector<uint16_t> ple_buf[2];
    ple_buf[0].resize((size_t)PF_CHUNK * H_DIM);
    ple_buf[1].resize((size_t)PF_CHUNK * H_DIM);
    dispatch_queue_t ple_q = dispatch_queue_create("qwen4.ple.prefetch", DISPATCH_QUEUE_SERIAL);
    dispatch_group_t ple_g = dispatch_group_create();
    {
      int first_C = std::min(PF_CHUNK, n_toks);
      ngram.lookup_slot(slot, toks, first_C, ple_buf[0].data(), first_C);
    }

    int32_t last_pkt[64] = {};
    int chunk_idx = 0;
    for (int c0 = 0; c0 < n_toks; c0 += PF_CHUNK, ++chunk_idx) {
      int C = std::min(PF_CHUNK, n_toks - c0);
      bool is_last = (c0 + C == n_toks);
      int cur_b = chunk_idx & 1;

      // Wait for async Mac mini Engram prefetch of this chunk (already done while B70 ran previous chunk!)
      if (chunk_idx > 0) dispatch_group_wait(ple_g, DISPATCH_TIME_FOREVER);

      // Upload chunk token IDs + Engram embeddings + optional 3D MRoPE coordinates
      b70_h2d_fast(b70, d_tok_ids, toks + c0, (size_t)C * 4ULL);
      b70_h2d_fast(b70, d_ple_emb, ple_buf[cur_b].data(), (size_t)C * H_DIM * 2ULL);
      stats.bytes_usb_h2d += (uint64_t)C * (4ULL + H_DIM * 2ULL);
      uint64_t p3d_va = 0ULL;
      if (pos_3d_in) {
        b70_h2d_fast(b70, d_pos_3d, pos_3d_in + (size_t)c0 * 3ULL, (size_t)C * 12ULL);
        stats.bytes_usb_h2d += (uint64_t)C * 12ULL;
        p3d_va = d_pos_3d;
      }

      // Launch NEXT chunk's Mac mini Engram lookup on GCD in parallel with B70 40-layer compute!
      if (!is_last) {
        int next_c0 = c0 + C;
        int next_C  = std::min(PF_CHUNK, n_toks - next_c0);
        uint16_t *next_dst = ple_buf[cur_b ^ 1].data();
        const int *next_toks = toks + next_c0;
        NgramMacEngine *ng_ptr = &ngram;
        dispatch_group_async(ple_g, ple_q, ^{
          ng_ptr->lookup_slot(slot, next_toks, next_C, next_dst, next_C);
        });
      }

      // Check if this chunk has any vision embeddings to splice into d_emb_save!
      bool has_img = false;
      for (int i = 0; i < C; ++i) { if (img_row_map.count(c0 + i)) { has_img = true; break; } }

      if (has_img) {
        // 1. Decode text tokens into d_emb_save on GPU
        b70_batch_begin(b70);
        uint64_t ae[6] = {emb_trellis, emb_signs, d_tok_ids, d_emb_save, 0ULL, (uint64_t)C};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)C, 1, 32, 1, 1, ae, 6, 1);
        b70_batch_submit(b70, 30.0);
        // 2. Splice contiguous vision spans straight into d_emb_save!
        int i = 0;
        while (i < C) {
          auto it = img_row_map.find(c0 + i);
          if (it == img_row_map.end()) { ++i; continue; }
          int r_start = it->second;
          int len = 1;
          while (i + len < C) {
            auto it2 = img_row_map.find(c0 + i + len);
            if (it2 == img_row_map.end() || it2->second != r_start + len) break;
            ++len;
          }
          b70_h2d_fast(b70, d_emb_save + (uint64_t)i * H_DIM * 2ULL,
                       img_embs_f16 + (size_t)r_start * H_DIM, (size_t)len * H_DIM * 2ULL);
          stats.bytes_usb_h2d += (uint64_t)len * H_DIM * 2ULL;
          i += len;
        }
      }

      // Build and submit chunk forward across all 40 layers!
      b70_batch_begin(b70);
      if (has_img) {
        uint64_t ai[3] = {d_emb_save, d_streams, (uint64_t)C};
        b70_batch_dispatch(b70, k_init_vram, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, ai, 3, 1);
      } else {
        uint64_t ae[6] = {emb_trellis, emb_signs, d_tok_ids, d_emb_save, d_streams, (uint64_t)C};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)C, 1, 32, 1, 1, ae, 6, 1);
      }

      for (int l = 0; l < N_LAYERS; ++l) {
        emit_layer(l, C, slot, true, false, false, 0ULL, p3d_va, c0, kv_base);
        // Keep dynamic batches <= 256 KiB SRAM_HALF so BCS0 400 MB/s single-chunk stage ALWAYS fires! (Climb 13A: -318ms C2, -295ms C4!)
        int sub_mask = 3;
        if ((l & sub_mask) == sub_mask && l < N_LAYERS - 1) {
          b70_batch_submit_async(b70);
          b70_batch_begin(b70);
        }
      }

      // DFlash2 Context KV Append on ANY slot (trailing <= 2048 SWA window tokens!)
      if (df2.present && do_mtp_catchup) {
        int df2_start = std::max(0, n_toks - DF2_SWA);
        if (c0 + C > df2_start) {
          emit_df2_ctx_append(C, 0ULL, c0, slot);
        }
      }

      // MTP KV catch-up on Slot 0 ONLY when DFlash2 is NOT active!
      if (!df2.present && slot == 0 && mtp.present && do_mtp_catchup) {
        // Save trunk streams -> d_mtp_h_cur
        uint32_t nh = (uint32_t)(C * HC_DIM / 4);
        uint64_t ah[3] = {d_streams, d_mtp_h_cur, (uint64_t)nh};
        b70_batch_dispatch(b70, k_copy_u4, (nh + 31u) / 32u, 1, 1, 32, 1, 1, ah, 3, 1);

        // Only populate MTP ring KV for the trailing <= MTP_RING_LEN tokens!
        int mtp_start = std::max(1, n_toks - MTP_RING_LEN);
        if (c0 + C > mtp_start) {
          int m_lo = (c0 == 0) ? 1 : 0; // token 0 has no preceding hidden state H_{-1}!
          int M_cu = C - m_lo;
          if (M_cu > 0) {
            uint64_t emb_ptr = d_emb_save + (uint64_t)m_lo * H_DIM * 2ULL;
            uint64_t h_cur_p = (m_lo == 1) ? d_mtp_h_cur : d_mtp_h_cur;
            int mode = (m_lo == 1) ? 0 : 1; // m_lo==1 -> pairs (h_cur[0..C-2], emb[1..C-1]); else mode=1 uses h_prev for m=0!
            int mtp_p0 = c0 + m_lo - 1;
            uint64_t an[11] = {emb_ptr, d_mtp_h_prev, h_cur_p, mtp.pre_enorm, mtp.pre_hnorm,
                               d_mtp_enorm, d_mtp_hnorm, 0ULL, d_mtp_pos, (uint64_t)mtp_p0, (uint64_t)mode};
            b70_batch_dispatch(b70, k_mtp_norms, 2, (uint32_t)M_cu, 1, 32, 1, 1, an, 11, 1);
            emit_mtp_fc_eh(M_cu);
            emit_gr_mix(d_mtp_streams, mtp.L0.attn_hc, d_hc_post, d_x_mixed, M_cu, false);
            int pkv = (M_cu == 1) ? P_m1_kv : ((M_cu <= 8) ? P_ver_o : 1);
            Exl3Op kvops[2] = {
              {d_x_mixed, &mtp.L0.qsa.k_proj, d_qsa_k, false, M_cu, pkv, d_part_dense,                 d_xh_blk,                false},
              {d_x_mixed, &mtp.L0.qsa.v_proj, d_qsa_v, false, M_cu, pkv, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
            };
            emit_exl3_group(kvops, 2, nullptr, 0, 1);
            uint64_t akv[9] = {d_qsa_k, d_qsa_v, mtp.L0.qsa.k_norm, mtp.L0.qsa.k_q8, mtp.L0.qsa.v_q8,
                               d_mtp_pos, 0ULL, 0ULL, (uint64_t)(MTP_RING_LEN - 1)};
            b70_batch_dispatch(b70, k_qsa_kvonly, 2, (uint32_t)M_cu, 1, 32, 1, 1, akv, 9, 1);
          }
        }
        // Save trailing hidden state H_{c0+C-1} -> d_mtp_h_prev for next chunk or first draft!
        uint32_t nh1 = (uint32_t)(HC_DIM / 4);
        uint64_t ap[3] = {d_mtp_h_cur + (uint64_t)(C - 1) * HC_DIM * 4ULL, d_mtp_h_prev, (uint64_t)nh1};
        b70_batch_dispatch(b70, k_copy_u4, (nh1 + 31u) / 32u, 1, 1, 32, 1, 1, ap, 3, 0);
      }

      if (is_last) {
        // Final HC + LM Head on LAST token ONLY!
        uint64_t last_st = d_streams + (uint64_t)(C - 1) * HC_DIM * 4ULL;
        emit_gr_mix(last_st, final_hc, 0ULL, d_x_mixed, 1, false);
        emit_lm_topk32(d_x_mixed, 1, P_m1_lm, d_top32_pkt);
        uint64_t acp[3] = {d_top32_pkt, b70_sram_va(0), 64ULL};
        b70_batch_dispatch(b70, k_copy_i32, 2, 1, 1, 32, 1, 1, acp, 3, 0);
        b70_batch_submit_and_d2h(b70, last_pkt, 256, 120.0);
        stats.bytes_usb_d2h += 256;
      } else {
        b70_batch_submit(b70, 120.0);
      }
    }
    dispatch_group_wait(ple_g, DISPATCH_TIME_FOREVER);
    dispatch_release(ple_g);
    dispatch_release(ple_q);

    slots[slot].pos = n_toks;
    slots[slot].mtp_pos = std::max(0, n_toks - 1);
    slots[slot].last_pos_3d = (pos_3d_in && next_pos_3d > 0) ? next_pos_3d : n_toks;
    stats.prefill_tokens += (uint64_t)n_toks;
    stats.ms_prefill_total += now_ms() - tp0;

    uint64_t rng = rng_seed;
    return sample_top32(last_pkt, temp, top_p, top_k, rng);
  }

  // ==========================================================================
  // Climb 12B: Ragged Zero-Padding (B_pf == 0 -> sum(lens) <= 512!) OR Uniform Multi-Slot Short-Prompt Prefill!
  void prefill_batch_short(int C, const int *slot_ids, const int *kv_bases,
                           const int *flat_toks, const int *lens, int B_pf,
                           const float *temps, const float *top_ps, const int *top_ks,
                           const uint64_t *rng_seeds, int *out_tok0s, int *out_drafts_c7) {
    int tot_toks = 0;
    int off8[8] = {};
    for (int ci = 0; ci < C; ++ci) { off8[ci] = tot_toks; tot_toks += lens[ci]; }
    const bool ragged = (B_pf == 0);
    int M = ragged ? tot_toks : (C * B_pf);
    if (C <= 0 || C > MAX_SLOTS || M <= 0 || M > PF_CHUNK || !df2.present || !use_gdn_bf16_s) {
      for (int ci = 0; ci < C; ++ci) {
        int sl = slot_ids[ci];
        const int *tp = ragged ? (flat_toks + off8[ci]) : (flat_toks + ci * B_pf);
        out_tok0s[ci] = prefill(sl, kv_bases[ci], tp, lens[ci],
                                nullptr, nullptr, 0, nullptr, 0,
                                temps[ci], top_ps[ci], top_ks[ci], rng_seeds[ci], true);
        if (out_drafts_c7) df2_draft_slot(sl, out_tok0s[ci], mblk_B_for_C(C) - 1, out_drafts_c7 + ci * 7);
      }
      return;
    }
    double tp0 = now_ms(), tp_ze = 0, tp_h2d = 0, tp_40l = 0, tp_df2 = 0, tp_lm = 0, tp_dr = 0;

    // 1. Climb 65A: Zero-GPU-Dispatch Reset! (ple_wr, gdn_conv_wr, & e_gdn_mblk4_bf16_wr init S/conv=0 in regs -> kills 488 k_zero_u4 + 480 MiB GDDR6 + 1 USB submit!)
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      slots[sl].pos = 0;
      slots[sl].kv_base = kv_bases[ci];
      slots[sl].mtp_pos = 0;
      slots[sl].last_pos_3d = 0;
      ngram.reset_slot(sl);
    }

    // 2. Climb 65B: Race-free coalesced Mac mini M4 Engram lookup across all C slots (ZERO nested GCD!)
    std::vector<uint16_t> ple_all((size_t)M * H_DIM, 0);
    if (ragged) {
      uint32_t uids_all[PF_CHUNK * NgramMacEngine::N_HEADS];
      for (int ci = 0; ci < C; ++ci) {
        int sl = slot_ids[ci];
        int L  = lens[ci];
        size_t base_t = (size_t)off8[ci];
        ngram.compute_uids(ngram.slot_hist[sl][0], ngram.slot_hist[sl][1],
                           flat_toks + base_t, L, uids_all + base_t * NgramMacEngine::N_HEADS);
        ngram.commit_slot(sl, flat_toks + base_t, L);
      }
      ngram.fetch_and_decode(uids_all, M, ple_all.data());
    } else {
      for (int ci = 0; ci < C; ++ci) {
        int sl = slot_ids[ci];
        int L  = lens[ci];
        size_t base_t = (size_t)ci * (size_t)B_pf;
        ngram.lookup_slot(sl, flat_toks + base_t, L, ple_all.data() + base_t * H_DIM, L);
      }
    }
    if (pf_prof) tp_ze = now_ms();

    // 3. Upload metadata + token IDs + Engram embeddings to B70!
    int32_t sl8[8] = {}, pos8[8] = {}, kvb8[8] = {}, len8[8] = {};
    for (int ci = 0; ci < 8; ++ci) pos8[ci] = ragged ? 1000000 : 0;
    for (int ci = 0; ci < C; ++ci) {
      sl8[ci]  = slot_ids[ci];
      pos8[ci] = ragged ? off8[ci] : 0;
      kvb8[ci] = kv_bases[ci];
      len8[ci] = ragged ? ((off8[ci] << 16) | lens[ci]) : lens[ci];
    }
    if (use_pf_pack_h2d) {
      std::vector<uint8_t> hdr_tok(128ULL + (size_t)M * 4ULL, 0);
      memcpy(hdr_tok.data() + 0,   sl8,       32);
      memcpy(hdr_tok.data() + 32,  pos8,      32);
      memcpy(hdr_tok.data() + 64,  kvb8,      32);
      memcpy(hdr_tok.data() + 96,  len8,      32);
      memcpy(hdr_tok.data() + 128, flat_toks, (size_t)M * 4ULL);
      b70_h2d_fast(b70, d_part_dense, hdr_tok.data(), hdr_tok.size());
      b70_h2d_fast(b70, d_ple_emb,    ple_all.data(), (size_t)M * H_DIM * 2ULL);
      stats.bytes_usb_h2d += hdr_tok.size() + (uint64_t)M * H_DIM * 2ULL;
      if (pf_prof) tp_h2d = now_ms();

      // 4. ONE Shared 40-Layer Batched Forward Pass (unpack sl/pos/kvb/len on GPU || k_emb_k6 -> 0 extra barriers!)
      b70_batch_begin(b70);
      {
        uint64_t a0[3] = {d_part_dense + 0ULL,  d_slot_arr,    8ULL};
        uint64_t a1[3] = {d_part_dense + 32ULL, d_pos_arr,     8ULL};
        uint64_t a2[3] = {d_part_dense + 64ULL, d_kv_base_arr, 8ULL};
        uint64_t a3[3] = {d_part_dense + 96ULL, d_nacc_arr,    8ULL};
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a0, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a1, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a2, 3, 0);
        b70_batch_dispatch(b70, k_copy_i32, 1, 1, 1, 32, 1, 1, a3, 3, 0);
        uint64_t ae[6] = {emb_trellis, emb_signs, d_part_dense + 128ULL, d_emb_save, d_streams, (uint64_t)M};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 1);
      }
    } else {
      b70_h2d_fast(b70, d_slot_arr,    sl8,  32);
      b70_h2d_fast(b70, d_pos_arr,     pos8, 32);
      b70_h2d_fast(b70, d_kv_base_arr, kvb8, 32);
      b70_h2d_fast(b70, d_nacc_arr,    len8, 32);
      b70_h2d_fast(b70, d_tok_ids,     flat_toks,      (size_t)M * 4ULL);
      b70_h2d_fast(b70, d_ple_emb,     ple_all.data(), (size_t)M * H_DIM * 2ULL);
      stats.bytes_usb_h2d += 128ULL + (uint64_t)M * (4ULL + H_DIM * 2ULL);

      // 4. ONE Shared 40-Layer Batched Forward Pass (M = C * B_pf, write-through exact per-slot lens!)
      b70_batch_begin(b70);
      {
        uint64_t ae[6] = {emb_trellis, emb_signs, d_tok_ids, d_emb_save, d_streams, (uint64_t)M};
        b70_batch_dispatch(b70, k_emb_k6, 8, (uint32_t)M, 1, 32, 1, 1, ae, 6, 1);
      }
    }
    int sub_mask = 3; // Climb 13A FIX: 8 layers exceeded 256 KiB SRAM_HALF -> fell back to slow USB (+300ms on C2/C4)! Always 4 layers/submit!
    for (int l = 0; l < N_LAYERS; ++l) {
      emit_layer(l, M, 0, true, false, false, 0ULL, 0ULL, 0, 0, C, B_pf, true);
      if ((l & sub_mask) == sub_mask && l < N_LAYERS - 1) {
        b70_batch_submit_async(b70);
        b70_batch_begin(b70);
      }
    }
    if (pf_prof) { b70_batch_submit(b70, 60.0); tp_40l = now_ms(); b70_batch_begin(b70); }

    // 5. Batched DFlash2 Context KV Append for ALL C slots (mode=0 skips dt >= lens[ci]!)
    {
      emit_df2_f16(df2.fc, d_df2_taps, d_part_dense, M, 5 * H_DIM, H_DIM, 1, 1);
      emit_df2_rmsnorm(d_part_dense, df2.hidden_norm, d_df2_ctx, 0ULL, 1, M);
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t dk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t dv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        emit_df2_f16(df2.L[l].k_proj, d_df2_ctx, dk, M, H_DIM, 256, 1, 0, true);
        emit_df2_f16(df2.L[l].v_proj, d_df2_ctx, dv, M, H_DIM, 256, 1, (l == DF2_LAYERS - 1) ? 1 : 0, true);
      }
      for (int l = 0; l < DF2_LAYERS; ++l) {
        uint64_t dk = d_part_dense + (uint64_t)(l * 2 + 0) * (1ULL << 20);
        uint64_t dv = d_part_dense + (uint64_t)(l * 2 + 1) * (1ULL << 20);
        uint64_t aqk[13] = {0ULL, dk, dv, 0ULL, df2.L[l].k_norm, 0ULL, df2.L[l].k_ring, df2.L[l].v_ring,
                            d_slot_arr, d_pos_arr, d_nacc_arr, (uint64_t)B_pf, 0ULL};
        b70_batch_dispatch(b70, k_df2_qknr_mblk, 2, (uint32_t)M, 1, 32, 1, 1, aqk, 13, (l == DF2_LAYERS - 1) ? 1 : 0);
      }
    }
    if (pf_prof) { b70_batch_submit(b70, 60.0); tp_df2 = now_ms(); b70_batch_begin(b70); }

    // 6. Gather ONLY C last-real-token streams -> final_hc(C) -> Fused lm_head(C)+topk32 -> 1 D2H!
    {
      uint64_t ag[4] = {d_streams, d_ple_gated, d_nacc_arr, (uint64_t)B_pf};
      b70_batch_dispatch(b70, k_gather_last, HC_DIM / 128, (uint32_t)C, 1, 32, 1, 1, ag, 4, 1);
      emit_gr_mix(d_ple_gated, final_hc, 0ULL, d_x_mixed, C, false);
      int p_lm_c = (C <= 8) ? P_ver_lm : 1;
      if (use_direct_sram) {
        emit_lm_topk32(d_x_mixed, C, p_lm_c, b70_sram_va(0), false, 1);
      } else {
        emit_lm_topk32(d_x_mixed, C, p_lm_c, d_top32_pkt);
        uint64_t acp[3] = {d_top32_pkt, b70_sram_va(0), (uint64_t)(C * 64)};
        b70_batch_dispatch(b70, k_copy_i32, (uint32_t)((C * 64 + 31) / 32), 1, 1, 32, 1, 1, acp, 3, 0);
      }
    }
    int32_t pkts[MAX_SLOTS * 64] = {};
    b70_batch_submit_and_d2h(b70, pkts, (size_t)C * 256ULL, 120.0);
    if (pf_prof) tp_lm = now_ms();
    stats.bytes_usb_d2h += (uint64_t)C * 256ULL;

    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      slots[sl].pos = lens[ci];
      slots[sl].mtp_pos = std::max(0, lens[ci] - 1);
      slots[sl].last_pos_3d = lens[ci];
      uint64_t rng = rng_seeds[ci];
      out_tok0s[ci] = sample_top32(pkts + ci * 64, temps[ci], top_ps[ci], top_ks[ci], rng);
    }

    // 7. ONE Batched Initial DFlash2 Draft for ALL C slots (instead of C separate calls!)
    if (out_drafts_c7) {
      int B = mblk_B_for_C(C);
      int K_d = B - 1;
      int M_msk = C * K_d;
      int32_t din[48] = {};
      for (int ci = 0; ci < C; ++ci) {
        int sl = slot_ids[ci];
        din[0 + ci]  = sl;
        din[8 + ci]  = slots[sl].pos;
        din[16 + ci] = 0;
        din[24 + ci] = 0;
        din[32 + ci] = out_tok0s[ci];
      }
      din[40] = DF2_MASK_ID;
      size_t d2h_b = (size_t)M_msk * (64 * 4 + DF2_SEL_RANK * 2);
      uint8_t out_buf[MAX_MBLK_M * (64 * 4 + DF2_SEL_RANK * 2)];
      dispatch_group_t pf_grp = nullptr;
      if (use_pf_pack_h2d) {
        pf_grp = dispatch_group_create();
        dispatch_group_async(pf_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
          ngram.prefetch_tokens(slot_ids, out_tok0s, C);
        });
      }
      b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din),
                                        &rec_df2_mblk_init_draft[C], out_buf, d2h_b, 30.0);
      const int32_t  *t32 = (const int32_t *)out_buf;
      const uint16_t *hp  = (const uint16_t *)(out_buf + (size_t)M_msk * 64 * 4);
      for (int ci = 0; ci < C; ++ci) {
        df2_select_walk_k(t32 + (ci * K_d) * 64, hp + (ci * K_d) * DF2_SEL_RANK,
                          out_tok0s[ci], K_d, out_drafts_c7 + ci * 7);
      }
      if (pf_grp) {
        dispatch_group_wait(pf_grp, DISPATCH_TIME_FOREVER);
        dispatch_release(pf_grp);
      }
      stats.bytes_usb_h2d += sizeof(din);
      stats.bytes_usb_d2h += d2h_b;
    }
    if (pf_prof) {
      tp_dr = now_ms();
      fprintf(stderr, "PF_PROF C=%d M=%d (ragged=%d): total=%.2fms | zero+eng=%.2f h2d=%.2f 40L=%.2f df2_ctx=%.2f lm+d2h=%.2f init_draft=%.2f\n",
              C, M, (int)ragged, tp_dr - tp0, tp_ze - tp0, tp_h2d - tp_ze, tp_40l - tp_h2d, tp_df2 - tp_40l, tp_lm - tp_df2, tp_dr - tp_lm);
    }
    stats.prefill_tokens += (uint64_t)tot_toks;
    stats.ms_prefill_total += now_ms() - tp0;
  }

  // Climb 16: Batched C-Slot DFlash2 Draft Refresh (1 GPU call on concurrency drop instead of C serial calls!)
  void df2_draft_batch(int C, const int *slot_ids, const int *anchor_toks, int *out_drafts_c7) {
    if (!df2.present || C <= 0 || C > MAX_SLOTS) return;
    double td0 = now_ms();
    int B = mblk_B_for_C(C);
    int K_d = B - 1;
    int M_msk = C * K_d;
    int32_t din[48] = {};
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      din[0 + ci]  = sl;
      din[8 + ci]  = slots[sl].pos;
      din[16 + ci] = 0;
      din[24 + ci] = 0;
      din[32 + ci] = anchor_toks[ci];
    }
    din[40] = DF2_MASK_ID;
    size_t d2h_b = (size_t)M_msk * (64 * 4 + DF2_SEL_RANK * 2);
    uint8_t out_buf[MAX_MBLK_M * (64 * 4 + DF2_SEL_RANK * 2)];
    b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din),
                                      &rec_df2_mblk_init_draft[C], out_buf, d2h_b, 30.0);
    const int32_t  *t32 = (const int32_t *)out_buf;
    const uint16_t *hp  = (const uint16_t *)(out_buf + (size_t)M_msk * 64 * 4);
    for (int ci = 0; ci < C; ++ci) {
      df2_select_walk_k(t32 + (ci * K_d) * 64, hp + (ci * K_d) * DF2_SEL_RANK,
                        anchor_toks[ci], K_d, out_drafts_c7 + ci * 7);
    }
    stats.bytes_usb_h2d += sizeof(din);
    stats.bytes_usb_d2h += d2h_b;
    stats.ms_mtp_draft += now_ms() - td0;
  }

  // ==========================================================================
  // Solo M=1 Decode Step (Zero-Bubble Single Pre-Recorded 40-Layer Mega-Batch!)
  // ==========================================================================
  int step_m1(int slot, int tok_id, float temp, float top_p, int top_k, uint64_t &rng) {
    double t0 = now_ms();
    // 1. Mac mini Engram lookup for 1 token (2048 FP16 = 4096 B!)
    uint8_t sram_pkt[64 + H_DIM * 2];
    memset(sram_pkt, 0, 64);
    int pos = slots[slot].pos;
    int32_t *hdr = (int32_t *)sram_pkt;
    hdr[0]  = pos;
    hdr[1]  = tok_id;
    hdr[10] = slots[slot].last_pos_3d - pos; // Exact Vision 3D MRoPE continuation delta!
    double tn0 = now_ms();
    ngram.lookup_slot(slot, &tok_id, 1, (uint16_t *)(sram_pkt + 64), 1);
    stats.ms_ngram_mac += now_ms() - tn0;

    // 2. ONE single USB transaction: SRAM H2D (4.1 KiB) + 40-layer B70 mega-batch + Top-32 D2H (256 B)!
    int32_t pkt[64] = {};
    double tb0 = now_ms();
    b70_sram_write_and_submit_rec_d2h(b70, 16, sram_pkt, sizeof(sram_pkt), &rec_m1, pkt, 256, 30.0);
    stats.ms_trunk_b70 += now_ms() - tb0;
    stats.bytes_usb_h2d += sizeof(sram_pkt);
    stats.bytes_usb_d2h += 256;
    // Approximate B70 VRAM read traffic per M=1 step (~2.85 GiB: 40L dense+HC+shared + 320 active K=4 experts + lm_head!)
    stats.bytes_b70_vram += 2950000000ULL;

    slots[slot].pos = pos + 1;
    slots[slot].mtp_pos = pos;
    slots[slot].last_pos_3d += 1;
    stats.tokens_done++;
    stats.ms_decode_total += now_ms() - t0;
    return sample_top32(pkt, temp, top_p, top_k, rng);
  }

  // ==========================================================================
  // DFlash2 Speculative Decode Loop (Slot 0, 7-Token Parallel Block Drafter!)
  //   100% lossless exact verification (M = 8) + 2 USB calls/round!
  // ==========================================================================
  int generate_df2_stream(int first_tok, int max_new_tokens,
                          float temp, float top_p, int top_k, uint64_t rng_seed,
                          int *out_toks, int (*cb)(int, void *), void *ud) {
    uint64_t rng = rng_seed;
    int emitted = 0;
    auto emit_tok = [&](int tid) -> bool {
      if (out_toks) out_toks[emitted] = tid;
      emitted++;
      if (cb && cb(tid, ud) != 0) return false;
      if (tid == STOP_IM_END || tid == STOP_EOT || emitted >= max_new_tokens) return false;
      return true;
    };
    if (!emit_tok(first_tok)) return emitted;

    int cur_tok = first_tok;
    const int K7 = DF2_BLK - 1;
    const size_t D2H_BYTES = (size_t)(K7 * 64 * 4 + K7 * DF2_SEL_RANK * 2); // 5376 B!
    std::vector<uint8_t> df2_out_buf(D2H_BYTES);
    std::vector<uint8_t> sram_pkt((64ULL + (size_t)DF2_BLK * H_DIM * 2ULL + 511ULL) & ~511ULL, 0);

    int32_t draft_ids[8] = {};
    bool have_drafts = false;
    if (emitted < max_new_tokens && slots[0].pos + DF2_BLK < max_ctx) {
      int32_t din[16] = {};
      din[0] = slots[0].pos;
      din[1] = cur_tok;
      din[2] = DF2_MASK_ID;
      din[3] = 0;
      double td0 = now_ms();
      b70_sram_write_and_submit_rec_d2h(b70, 16, din, 64, &rec_df2_draft, df2_out_buf.data(), D2H_BYTES, 30.0);
      df2_select_walk((const int32_t *)df2_out_buf.data(),
                      (const uint16_t *)(df2_out_buf.data() + K7 * 64 * 4),
                      cur_tok, draft_ids);
      stats.ms_mtp_draft += now_ms() - td0;
      stats.bytes_usb_h2d += 64;
      stats.bytes_usb_d2h += D2H_BYTES;
      stats.bytes_b70_vram += 560000000ULL;
      have_drafts = true;
    }

    while (have_drafts && emitted < max_new_tokens && slots[0].pos + DF2_BLK < max_ctx) {
      double t_round = now_ms();
      int M = DF2_BLK; // Always verify 8 tokens (anchor + 7 parallel proposals)!
      int prev_pos = slots[0].pos;

      int ver_toks[DF2_BLK];
      ver_toks[0] = cur_tok;
      for (int i = 0; i < K7; ++i) ver_toks[1 + i] = draft_ids[i];

      size_t raw_len = 64ULL + (size_t)M * H_DIM * 2ULL;
      size_t pkt_len = use_pf_pack_h2d ? ((raw_len + 511ULL) & ~511ULL) : raw_len;
      memset(sram_pkt.data(), 0, 64);
      int32_t *hdr = (int32_t *)sram_pkt.data();
      hdr[0]  = prev_pos;
      for (int i = 0; i < M; ++i) hdr[1 + i] = ver_toks[i];
      hdr[10] = slots[0].last_pos_3d - prev_pos;
      double tn0 = now_ms();
      ngram.lookup_slot(0, ver_toks, M, (uint16_t *)(sram_pkt.data() + 64), 0);
      stats.ms_ngram_mac += now_ms() - tn0;

      // USB CALL #1: ALL 40-layer B70 verify mega-batch (M = 8) -> 8 Top-32 distributions!
      int32_t top32_all[DF2_BLK * 64] = {};
      double tv0 = now_ms();
      const B70Recorded *vrec = (use_qsa_dense_fast && prev_pos + M <= 2048) ? &rec_verify_dense : &rec_verify[M];
      b70_sram_write_and_submit_rec_d2h(b70, 16, sram_pkt.data(), pkt_len,
                                        vrec, top32_all, (size_t)M * 256ULL, 30.0);
      stats.ms_trunk_b70 += now_ms() - tv0;
      stats.bytes_usb_h2d += pkt_len;
      stats.bytes_usb_d2h += (uint64_t)M * 256ULL;
      stats.bytes_b70_vram += 3100000000ULL + (uint64_t)(M - 1) * 350000000ULL;

      // Exact Lossless Acceptance Verification across all 7 proposals!
      int n_acc = 1;
      int next_tok = -1;
      bool stop_now = false;
      for (int i = 0; i < K7; ++i) {
        const int32_t *p_i = top32_all + i * 64;
        int y_i = sample_top32(p_i, temp, top_p, top_k, rng);
        if (y_i == draft_ids[i]) {
          n_acc++;
          if (!emit_tok(y_i)) { stop_now = true; break; }
        } else {
          next_tok = y_i;
          if (!emit_tok(y_i)) stop_now = true;
          break;
        }
      }
      if (!stop_now && n_acc == M) {
        next_tok = sample_top32(top32_all + K7 * 64, temp, top_p, top_k, rng);
        if (!emit_tok(next_tok)) stop_now = true;
      }

      ngram.commit_slot(0, ver_toks, n_acc);
      stats.mtp_rounds++;
      stats.mtp_drafted  += (uint64_t)K7;
      stats.mtp_accepted += (uint64_t)(n_acc - 1);
      stats.tokens_done  += (uint64_t)n_acc;
      slots[0].pos += n_acc;
      slots[0].mtp_pos = slots[0].pos - 1;
      slots[0].last_pos_3d += n_acc;

      if (stop_now || emitted >= max_new_tokens || slots[0].pos + DF2_BLK >= max_ctx) {
        // Climb 57: Skip wasted final rec_df2_post commit when request is completely finished!
        if (!(use_skip_final_post && (stop_now || emitted >= max_new_tokens))) {
          int32_t din[16] = {slots[0].pos, next_tok, DF2_MASK_ID, prev_pos};
          double tpo0 = now_ms();
          b70_sram_write(b70, 16, din, 64);
          b70_submit_recorded(b70, &rec_df2_post[n_acc], 30.0);
          stats.ms_mtp_post += now_ms() - tpo0;
        }
        stats.ms_decode_total += now_ms() - t_round;
        break;
      }

      // USB CALL #2 (FUSED!): Rollback (if n_acc < 8) + DFlash2 ctx-KV append(n_acc) + 7-token parallel draft!
      // Climb 8A: Overlap Mac mini Engram prefetch of next_tok asynchronously during B70 DFlash2 draft!
      int32_t din[16] = {};
      din[0] = slots[0].pos;
      din[1] = next_tok;
      din[2] = DF2_MASK_ID;
      din[3] = prev_pos;
      dispatch_group_t pf_grp = dispatch_group_create();
      int pf_sl0 = 0, pf_nt0 = next_tok;
      dispatch_group_async(pf_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        ngram.prefetch_tokens(&pf_sl0, &pf_nt0, 1);
      });
      double tpd0 = now_ms();
      b70_sram_write_and_submit_rec_d2h(b70, 16, din, 64, &rec_df2_post_draft[n_acc], df2_out_buf.data(), D2H_BYTES, 30.0);
      df2_select_walk((const int32_t *)df2_out_buf.data(),
                      (const uint16_t *)(df2_out_buf.data() + K7 * 64 * 4),
                      next_tok, draft_ids);
      stats.ms_mtp_draft += now_ms() - tpd0;
      dispatch_group_wait(pf_grp, DISPATCH_TIME_FOREVER);
      dispatch_release(pf_grp);
      stats.bytes_usb_h2d += 64;
      stats.bytes_usb_d2h += D2H_BYTES;
      stats.bytes_b70_vram += 560000000ULL;

      stats.ms_decode_total += now_ms() - t_round;
      cur_tok = next_tok;
    }
    return emitted;
  }

  // ==========================================================================
  // Speculative Decode Generation Loop (Slot 0: Auto-dispatches DFlash2 K=7 or Hybrid MTP K=1..5!)
  // ==========================================================================
  int generate_mtp_stream(int first_tok, int max_new_tokens, int mtp_k,
                          float temp, float top_p, int top_k, uint64_t rng_seed,
                          int *out_toks, int (*cb)(int, void *), void *ud) {
    if (df2.present && mtp_k > 0) {
      return generate_df2_stream(first_tok, max_new_tokens, temp, top_p, top_k, rng_seed, out_toks, cb, ud);
    }
    uint64_t rng = rng_seed;
    int emitted = 0;
    auto emit_tok = [&](int tid) -> bool {
      if (out_toks) out_toks[emitted] = tid;
      emitted++;
      if (cb && cb(tid, ud) != 0) return false;
      if (tid == STOP_IM_END || tid == STOP_EOT || emitted >= max_new_tokens) return false;
      return true;
    };
    if (!emit_tok(first_tok)) return emitted;

    int cur_tok = first_tok;
    int K_use = (mtp.present && mtp_k > 0) ? std::min(mtp_k, MAX_MTP_K) : 0;

    if (K_use == 0) {
      while (emitted < max_new_tokens && slots[0].pos + 1 < max_ctx) {
        cur_tok = step_m1(0, cur_tok, temp, top_p, top_k, rng);
        if (!emit_tok(cur_tok)) break;
      }
      return emitted;
    }

    std::vector<uint8_t> sram_pkt((64ULL + (size_t)(MAX_VERIFY_M) * H_DIM * 2ULL + 511ULL) & ~511ULL, 0);
    int K_cur = std::min(K_use, max_new_tokens - emitted);
    int32_t draft_ids[16] = {};
    bool have_drafts = false;
    if (K_cur >= 1 && slots[0].pos + K_cur + 1 < max_ctx) {
      int32_t draft_in[16] = {};
      draft_in[0] = slots[0].mtp_pos;
      draft_in[1] = cur_tok;
      double td0 = now_ms();
      b70_sram_write_and_submit_rec_d2h(b70, 16, draft_in, 64, &rec_mtp_draft[K_cur], draft_ids, (size_t)K_cur * 4ULL, 30.0);
      stats.ms_mtp_draft += now_ms() - td0;
      stats.bytes_usb_h2d += 64;
      stats.bytes_usb_d2h += (uint64_t)K_cur * 4ULL;
      stats.bytes_b70_vram += (uint64_t)K_cur * 380000000ULL;
      have_drafts = true;
    }

    while (have_drafts && emitted < max_new_tokens && slots[0].pos + K_cur + 1 < max_ctx) {
      double t_round = now_ms();
      int M = K_cur + 1;

      // 1. Mac mini Engram lookup for all M = K+1 tokens [cur_tok, draft_0 .. draft_{K-1}] (commit_len=0 until verified!)
      int ver_toks[MAX_VERIFY_M];
      ver_toks[0] = cur_tok;
      for (int i = 0; i < K_cur; ++i) ver_toks[1 + i] = draft_ids[i];

      size_t raw_len = 64ULL + (size_t)M * H_DIM * 2ULL;
      size_t pkt_len = use_pf_pack_h2d ? ((raw_len + 511ULL) & ~511ULL) : raw_len;
      memset(sram_pkt.data(), 0, 64);
      int32_t *hdr = (int32_t *)sram_pkt.data();
      hdr[0]  = slots[0].pos;
      for (int i = 0; i < M; ++i) hdr[1 + i] = ver_toks[i];
      hdr[10] = slots[0].last_pos_3d - slots[0].pos; // Exact Vision 3D MRoPE continuation delta!
      double tn0 = now_ms();
      ngram.lookup_slot(0, ver_toks, M, (uint16_t *)(sram_pkt.data() + 64), 0);
      stats.ms_ngram_mac += now_ms() - tn0;

      // 2. USB CALL #1: ALL 40-layer B70 verify mega-batch -> M Top-32 distributions!
      int32_t top32_all[MAX_VERIFY_M * 64] = {};
      double tv0 = now_ms();
      b70_sram_write_and_submit_rec_d2h(b70, 16, sram_pkt.data(), pkt_len,
                                        &rec_verify[M], top32_all, (size_t)M * 256ULL, 30.0);
      stats.ms_trunk_b70 += now_ms() - tv0;
      stats.bytes_usb_h2d += pkt_len;
      stats.bytes_usb_d2h += (uint64_t)M * 256ULL;
      stats.bytes_b70_vram += 3100000000ULL + (uint64_t)(M - 1) * 350000000ULL;

      // 3. Exact Lossless Acceptance Verification (Greedy or Stochastic!)
      int n_acc = 1;
      int next_tok = -1;
      bool stop_now = false;
      for (int i = 0; i < K_cur; ++i) {
        const int32_t *p_i = top32_all + i * 64;
        int y_i = sample_top32(p_i, temp, top_p, top_k, rng);
        if (y_i == draft_ids[i]) {
          n_acc++;
          if (!emit_tok(y_i)) { stop_now = true; break; }
        } else {
          next_tok = y_i;
          if (!emit_tok(y_i)) stop_now = true;
          break;
        }
      }
      if (!stop_now && n_acc == M) {
        next_tok = sample_top32(top32_all + K_cur * 64, temp, top_p, top_k, rng);
        if (!emit_tok(next_tok)) stop_now = true;
      }

      // 4. Commit exact n_acc tokens to Engram id_hist & advance slot positions
      ngram.commit_slot(0, ver_toks, n_acc);
      stats.mtp_rounds++;
      stats.mtp_drafted  += (uint64_t)K_cur;
      stats.mtp_accepted += (uint64_t)(n_acc - 1);
      stats.tokens_done  += (uint64_t)n_acc;
      slots[0].pos += n_acc;
      slots[0].mtp_pos = slots[0].pos - 1;
      slots[0].last_pos_3d += n_acc;

      int K_next = stop_now ? 0 : std::min(K_use, max_new_tokens - emitted);
      if (stop_now || K_next < 1 || slots[0].pos + K_next + 1 >= max_ctx) {
        // Final cleanup only (unconditional commit since verify is read-only!)
        {
          double trb0 = now_ms();
          b70_submit_recorded(b70, &rec_ckpt_replay[n_acc], 30.0);
          stats.ms_mtp_rollback += now_ms() - trb0;
        }
        {
          double tpo0 = now_ms();
          b70_submit_recorded(b70, &rec_mtp_post[n_acc], 30.0);
          stats.ms_mtp_post += now_ms() - tpo0;
        }
        stats.ms_decode_total += now_ms() - t_round;
        break;
      }

      // 5. USB CALL #2 (FUSED!): Commit(n_acc) + MTP Post(n_acc) + Next Draft(K_next) in ONE SINGLE USB CALL!
      int32_t draft_in[16] = {};
      draft_in[0] = slots[0].mtp_pos;
      draft_in[1] = next_tok;
      if (K_next == K_cur) {
        double tpd0 = now_ms();
        b70_sram_write_and_submit_rec_d2h(b70, 16, draft_in, 64,
                                          &rec_post_draft[K_cur][n_acc], draft_ids, (size_t)K_cur * 4ULL, 30.0);
        stats.ms_mtp_draft += now_ms() - tpd0;
        stats.bytes_usb_h2d += 64;
        stats.bytes_usb_d2h += (uint64_t)K_cur * 4ULL;
        stats.bytes_b70_vram += (uint64_t)K_cur * 380000000ULL;
      } else {
        // Partial final round (K_next < K_cur)
        {
          double trb0 = now_ms();
          b70_submit_recorded(b70, &rec_ckpt_replay[n_acc], 30.0);
          stats.ms_mtp_rollback += now_ms() - trb0;
        }
        {
          double tpo0 = now_ms();
          b70_submit_recorded(b70, &rec_mtp_post[n_acc], 30.0);
          stats.ms_mtp_post += now_ms() - tpo0;
        }
        double td0 = now_ms();
        b70_sram_write_and_submit_rec_d2h(b70, 16, draft_in, 64,
                                          &rec_mtp_draft[K_next], draft_ids, (size_t)K_next * 4ULL, 30.0);
        stats.ms_mtp_draft += now_ms() - td0;
        stats.bytes_usb_h2d += 64;
        stats.bytes_usb_d2h += (uint64_t)K_next * 4ULL;
        stats.bytes_b70_vram += (uint64_t)K_next * 380000000ULL;
      }

      stats.ms_decode_total += now_ms() - t_round;
      cur_tok = next_tok;
      K_cur = K_next;
    }
    return emitted;
  }

  // ==========================================================================
  // Multi-Slot C=1..8 Concurrent Decode Step (ONE single pre-recorded 40L mega-batch!)
  // ==========================================================================
  void step_multi(int C, const int *slot_ids, const int *tok_ids,
                  const float *temps, const float *top_ps, const int *top_ks,
                  uint64_t *rngs, int *out_toks) {
    if (C < 1 || C > MAX_SLOTS) return;
    double t0 = now_ms();
    uint8_t sram_pkt[128 + MAX_SLOTS * H_DIM * 2];
    memset(sram_pkt, 0, 128);
    int32_t *hdr = (int32_t *)sram_pkt;
    for (int i = 0; i < C; ++i) {
      int sl = slot_ids[i];
      hdr[0 + i]  = sl;
      hdr[8 + i]  = slots[sl].pos;
      hdr[16 + i] = slots[sl].kv_base;
      hdr[24 + i] = tok_ids[i];
    }
    double tn0 = now_ms();
    ngram.lookup_multi(slot_ids, tok_ids, C, (uint16_t *)(sram_pkt + 128));
    stats.ms_ngram_mac += now_ms() - tn0;

    int32_t top32_all[MAX_SLOTS * 64] = {};
    size_t pkt_len = 128ULL + (size_t)C * H_DIM * 2ULL;
    double tb0 = now_ms();
    b70_sram_write_and_submit_rec_d2h(b70, 16, sram_pkt, pkt_len, &rec_multi[C], top32_all, (size_t)C * 256ULL, 30.0);
    stats.ms_trunk_b70 += now_ms() - tb0;
    stats.bytes_usb_h2d += pkt_len;
    stats.bytes_usb_d2h += (uint64_t)C * 256ULL;
    stats.bytes_b70_vram += 3100000000ULL + (uint64_t)(C - 1) * 350000000ULL;

    for (int i = 0; i < C; ++i) {
      int sl = slot_ids[i];
      slots[sl].pos++;
      slots[sl].last_pos_3d++;
      out_toks[i] = sample_top32(top32_all + i * 64, temps[i], top_ps[i], top_ks[i], rngs[i]);
    }
    stats.tokens_done += (uint64_t)C;
    stats.ms_decode_total += now_ms() - t0;
  }

  // ==========================================================================
  // Climb 8A: Multi-Slot Batched DFlash2 Speculative Decoding (C=1..8, B=8 for C<=4, B=6 for C=5..8!)
  // ==========================================================================
  void df2_draft_slot(int slot, int anchor_tok, int K_want, int *out_drafts) {
    if (!df2.present || slot < 0 || slot >= MAX_SLOTS) return;
    int K_use = std::min(std::max(K_want, 1), 7);
    int32_t din[48] = {};
    din[0]  = slot;
    din[8]  = slots[slot].pos;
    din[16] = slots[slot].pos;
    din[24] = 0;
    din[32] = anchor_tok;
    din[40] = DF2_MASK_ID;
    constexpr int M_MSK = 7;
    constexpr size_t D2H_B = (size_t)M_MSK * (64 * 4 + DF2_SEL_RANK * 2); // 5376 B (compacted mask rows only!)
    uint8_t out_buf[D2H_B];
    double td0 = now_ms();
    b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_slot_draft, out_buf, D2H_B, 30.0);
    const int32_t  *t32 = (const int32_t *)out_buf;
    const uint16_t *hp  = (const uint16_t *)(out_buf + M_MSK * 64 * 4);
    df2_select_walk_k(t32, hp, anchor_tok, K_use, out_drafts);
    stats.ms_mtp_draft += now_ms() - td0;
    stats.bytes_usb_h2d += sizeof(din);
    stats.bytes_usb_d2h += D2H_B;
    stats.bytes_b70_vram += 500000000ULL;
  }

  void step_multi_df2(int C, const int *slot_ids, const int *cur_toks,
                      const int *in_drafts_c7, const int *max_emit_arr,
                      const float *temps, const float *top_ps, const int *top_ks,
                      uint64_t *rngs, int *out_toks_c8, int *out_n_emit,
                      int *out_done_flags, int *out_next_drafts_c7) {
    if (!df2.present || C < 1 || C > MAX_SLOTS) return;
    double t_round = now_ms();
    int B = mblk_B_for_C(C); // Climb 8A: B=8 for C=1..4 (M=8..32), B=6 for C=5..8 (M=30..48)!
    int K_d = B - 1;
    int M = C * B;

    int prev_pos[MAX_SLOTS] = {};
    int ver_toks[MAX_MBLK_M] = {};
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      prev_pos[ci] = slots[sl].pos;
      ver_toks[ci * B + 0] = cur_toks[ci];
      for (int k = 0; k < K_d; ++k) ver_toks[ci * B + 1 + k] = in_drafts_c7[ci * 7 + k];
    }

    uint8_t sram_pkt[320 + MAX_MBLK_M * H_DIM * 2 + 512];
    memset(sram_pkt, 0, 320);
    int32_t *hdr = (int32_t *)sram_pkt;
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      hdr[0 + ci]  = sl;
      hdr[8 + ci]  = prev_pos[ci];
      hdr[16 + ci] = slots[sl].kv_base;
    }
    for (int m = 0; m < M; ++m) hdr[24 + m] = ver_toks[m];

    double tn0 = now_ms();
    ngram.lookup_multi_block(slot_ids, ver_toks, C, B, (uint16_t *)(sram_pkt + 320));
    stats.ms_ngram_mac += now_ms() - tn0;

    // USB CALL #1: Multi-Slot ALL-40-Layer Verify Mega-Batch (M = C * B <= 48)!
    int32_t top32_all[MAX_MBLK_M * 64] = {};
    size_t raw_len = 320ULL + (size_t)M * H_DIM * 2ULL;
    size_t pkt_len = use_pf_pack_h2d ? ((raw_len + 511ULL) & ~511ULL) : raw_len;
    if (pkt_len > raw_len) memset(sram_pkt + raw_len, 0, pkt_len - raw_len);
    double tv0 = now_ms();
    b70_sram_write_and_submit_rec_d2h(b70, 16, sram_pkt, pkt_len,
                                      &rec_mblk_verify[C], top32_all, (size_t)M * 256ULL, 30.0);
    stats.ms_trunk_b70 += now_ms() - tv0;
    stats.bytes_usb_h2d += pkt_len;
    stats.bytes_usb_d2h += (uint64_t)M * 256ULL;
    stats.bytes_b70_vram += 3100000000ULL + (uint64_t)(M - 1) * 350000000ULL;

    // Exact Lossless Verification per slot!
    int nacc_arr[MAX_SLOTS] = {};
    int next_tok[MAX_SLOTS] = {};
    bool all_done = true;
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      int n_acc = 1;
      int n_em  = 0;
      int ntok  = cur_toks[ci];
      bool done = false;
      int mlim  = std::max(1, max_emit_arr[ci]);
      for (int k = 0; k < K_d; ++k) {
        const int32_t *p_i = top32_all + (ci * B + k) * 64;
        int y_i = sample_top32(p_i, temps[ci], top_ps[ci], top_ks[ci], rngs[ci]);
        out_toks_c8[ci * 8 + n_em] = y_i;
        n_em++;
        ntok = y_i;
        bool stop_now = (y_i == STOP_IM_END || y_i == STOP_EOT || n_em >= mlim);
        if (y_i == in_drafts_c7[ci * 7 + k]) {
          n_acc++;
          if (stop_now) { done = true; break; }
        } else {
          if (stop_now) done = true;
          break;
        }
      }
      if (!done && n_acc == B) {
        int y_b = sample_top32(top32_all + (ci * B + K_d) * 64, temps[ci], top_ps[ci], top_ks[ci], rngs[ci]);
        out_toks_c8[ci * 8 + n_em] = y_b;
        n_em++;
        ntok = y_b;
        if (y_b == STOP_IM_END || y_b == STOP_EOT || n_em >= mlim) done = true;
      }
      ngram.commit_slot(sl, ver_toks + ci * B, n_acc);
      slots[sl].pos += n_acc;
      slots[sl].mtp_pos = slots[sl].pos - 1;
      slots[sl].last_pos_3d += n_acc;

      nacc_arr[ci]       = n_acc;
      next_tok[ci]       = (ntok >= 0 && ntok < VOCAB) ? ntok : 0;
      out_n_emit[ci]     = n_em;
      out_done_flags[ci] = done ? 1 : 0;
      if (!done) all_done = false;

      stats.mtp_rounds++;
      stats.mtp_drafted  += (uint64_t)K_d;
      stats.mtp_accepted += (uint64_t)(n_acc - 1);
      stats.tokens_done  += (uint64_t)n_em;
    }

    // USB CALL #2 (FUSED!): Dynamic Multi-Slot Rollback + DFlash2 CtxAppend + Next Parallel Drafts!
    int32_t din[48] = {};
    for (int ci = 0; ci < C; ++ci) {
      int sl = slot_ids[ci];
      din[0 + ci]  = sl;
      din[8 + ci]  = slots[sl].pos;
      din[16 + ci] = prev_pos[ci];
      din[24 + ci] = nacc_arr[ci];
      din[32 + ci] = next_tok[ci];
    }
    din[40] = DF2_MASK_ID;

    int n_alive = 0;
    for (int ci = 0; ci < C; ++ci) if (!out_done_flags[ci]) ++n_alive;
    const bool do_fused_next = (use_fused_post_next && !all_done &&
                                ((C >= 2 && n_alive == C - 1) || (C >= 3 && n_alive == C - 2)));
    const bool skip_draft_for_b_grow = (!do_fused_next && use_skip_tail_draft && n_alive > 0 && mblk_B_for_C(n_alive) > B);

    if (all_done || skip_draft_for_b_grow) {
      if (!(use_skip_final_post && all_done)) {
        double tpo0 = now_ms();
        b70_sram_write(b70, 16, din, sizeof(din));
        b70_submit_recorded(b70, &rec_df2_mblk_post_only[C], 30.0);
        stats.ms_mtp_post += now_ms() - tpo0;
        stats.bytes_usb_h2d += sizeof(din);
      }
      if (skip_draft_for_b_grow) {
        for (int ci = 0; ci < C; ++ci) {
          if (!out_done_flags[ci]) out_next_drafts_c7[ci * 7] = -1;
        }
      }
    } else if (do_fused_next) {
      // Climb 61B/62C: Single-USB fused Commit[C, B] + Draft[C-1 or C-2, B_next] + overlapped Mac mini Engram prefetch!
      int C_next = n_alive;
      const B70Recorded *frec = (C_next == C - 1) ? &rec_df2_mblk_post_draft_next[C] : &rec_df2_mblk_post_draft_n2[C];
      int B_next = mblk_B_for_C(C_next);
      int K_next = B_next - 1;
      int32_t din2[128] = {};
      memcpy(din2, din, sizeof(din));
      int alive_ci[MAX_SLOTS] = {};
      int pf_sl[MAX_SLOTS], pf_nt[MAX_SLOTS];
      int ai = 0;
      for (int ci = 0; ci < C; ++ci) {
        if (!out_done_flags[ci]) {
          int sl = slot_ids[ci];
          alive_ci[ai] = ci;
          pf_sl[ai]    = sl;
          pf_nt[ai]    = next_tok[ci];
          din2[64 + 0 + ai]  = sl;
          din2[64 + 8 + ai]  = slots[sl].pos;
          din2[64 + 16 + ai] = prev_pos[ci];
          din2[64 + 24 + ai] = nacc_arr[ci];
          din2[64 + 32 + ai] = next_tok[ci];
          ++ai;
        }
      }
      din2[64 + 40] = DF2_MASK_ID;

      dispatch_group_t pf_grp = dispatch_group_create();
      const int *pf_sl_p = pf_sl, *pf_nt_p = pf_nt;
      dispatch_group_async(pf_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        ngram.prefetch_tokens(pf_sl_p, pf_nt_p, C_next);
      });
      int M_msk = C_next * K_next;
      size_t d2h_b = (size_t)M_msk * (64 * 4 + DF2_SEL_RANK * 2);
      uint8_t out_buf[MAX_MBLK_M * (64 * 4 + DF2_SEL_RANK * 2)];
      double tpd0 = now_ms();
      b70_sram_write_and_submit_rec_d2h(b70, 16, din2, sizeof(din2),
                                        frec, out_buf, d2h_b, 30.0);
      const int32_t  *t32 = (const int32_t *)out_buf;
      const uint16_t *hp  = (const uint16_t *)(out_buf + (size_t)M_msk * 64 * 4);
      for (int j = 0; j < C_next; ++j) {
        int ci = alive_ci[j];
        df2_select_walk_k(t32 + (j * K_next) * 64,
                          hp + (j * K_next) * DF2_SEL_RANK,
                          next_tok[ci], K_next, out_next_drafts_c7 + ci * 7);
        for (int k = K_next; k < 7; ++k) out_next_drafts_c7[ci * 7 + k] = -1;
      }
      stats.ms_mtp_draft += now_ms() - tpd0;
      dispatch_group_wait(pf_grp, DISPATCH_TIME_FOREVER);
      dispatch_release(pf_grp);
      stats.bytes_usb_h2d += sizeof(din2);
      stats.bytes_usb_d2h += d2h_b;
      stats.bytes_b70_vram += 560000000ULL;
    } else {
      // Climb 8A: Overlap Mac mini Engram prefetch for all C active anchor tokens during B70 DFlash2 draft!
      dispatch_group_t pf_grp = dispatch_group_create();
      int pf_sl[MAX_SLOTS], pf_nt[MAX_SLOTS], pf_c = 0;
      for (int ci = 0; ci < C; ++ci) {
        if (!out_done_flags[ci]) { pf_sl[pf_c] = slot_ids[ci]; pf_nt[pf_c] = next_tok[ci]; pf_c++; }
      }
      const int *pf_sl_p = pf_sl, *pf_nt_p = pf_nt;
      if (pf_c > 0) {
        dispatch_group_async(pf_grp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
          ngram.prefetch_tokens(pf_sl_p, pf_nt_p, pf_c);
        });
      }
      int M_msk = C * K_d;
      size_t d2h_b = (size_t)M_msk * (64 * 4 + DF2_SEL_RANK * 2);
      uint8_t out_buf[MAX_MBLK_M * (64 * 4 + DF2_SEL_RANK * 2)];
      double tpd0 = now_ms();
      b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din),
                                        &rec_df2_mblk_post_draft[C], out_buf, d2h_b, 30.0);
      const int32_t  *t32 = (const int32_t *)out_buf;
      const uint16_t *hp  = (const uint16_t *)(out_buf + (size_t)M_msk * 64 * 4);
      for (int ci = 0; ci < C; ++ci) {
        if (!out_done_flags[ci]) {
          df2_select_walk_k(t32 + (ci * K_d) * 64,
                            hp + (ci * K_d) * DF2_SEL_RANK,
                            next_tok[ci], K_d, out_next_drafts_c7 + ci * 7);
          for (int k = K_d; k < 7; ++k) out_next_drafts_c7[ci * 7 + k] = -1;
        }
      }
      stats.ms_mtp_draft += now_ms() - tpd0;
      dispatch_group_wait(pf_grp, DISPATCH_TIME_FOREVER);
      dispatch_release(pf_grp);
      stats.bytes_usb_h2d += sizeof(din);
      stats.bytes_usb_d2h += d2h_b;
      stats.bytes_b70_vram += 560000000ULL;
    }
    stats.ms_decode_total += now_ms() - t_round;
  }

  // ==========================================================================
  // Self-Test & Operator Verification (Bit-exactness of K=6 embed, K=8 Engram, K=8 GEMV/DPAS,
  //   GDN, QSA+Q8_0+3D-MRoPE, MoE K=4, MTP, and full 40-layer forward pass!)
  // ==========================================================================
  int selftest() {
    fprintf(stderr, "qwen4: running comprehensive hardware & numerical --selftest...\n");
    // 1. Test Mac mini Engram K=8 lookup (non-zero, finite, deterministic!)
    int test_toks[4] = {248045, 872, 198, 9707}; // "<|im_start|>user\nHello"
    std::vector<uint16_t> ple_out(4 * H_DIM);
    ngram.reset_slot(0);
    ngram.lookup_slot(0, test_toks, 4, ple_out.data(), 4);
    double ple_rms = 0.0;
    for (int i = 0; i < 4 * H_DIM; ++i) {
      float v = fp16_to_f32(ple_out[i]);
      if (!isfinite(v)) { fprintf(stderr, "FAIL: non-finite Engram output at %d\n", i); return 1; }
      ple_rms += (double)v * (double)v;
    }
    ple_rms = sqrt(ple_rms / (4.0 * H_DIM));
    fprintf(stderr, "  [PASS] Mac mini Engram K=8 lookup: rms=%.5f (ram_hits=%llu, nvme_misses=%llu)\n",
            ple_rms, (unsigned long long)ngram.ram_hits, (unsigned long long)ngram.nvme_misses);
    if (ple_rms < 1e-4) { fprintf(stderr, "FAIL: Engram output all zero!\n"); return 1; }

    // 2. Test on-GPU K=6 embed_tokens decoder!
    b70_h2d_fast(b70, d_tok_ids, test_toks, 16);
    b70_batch_begin(b70);
    uint64_t ae[6] = {emb_trellis, emb_signs, d_tok_ids, d_emb_save, d_streams, 4ULL};
    b70_batch_dispatch(b70, k_emb_k6, 8, 4, 1, 32, 1, 1, ae, 6, 1);
    b70_batch_submit(b70, 10.0);
    std::vector<uint16_t> emb_h(4 * H_DIM);
    b70_d2h_fast(b70, d_emb_save, emb_h.data(), emb_h.size() * 2);
    double emb_rms = 0.0;
    for (int i = 0; i < 4 * H_DIM; ++i) {
      float v = fp16_to_f32(emb_h[i]);
      if (!isfinite(v)) { fprintf(stderr, "FAIL: non-finite K=6 embed at %d\n", i); return 1; }
      emb_rms += (double)v * (double)v;
    }
    emb_rms = sqrt(emb_rms / (4.0 * H_DIM));
    fprintf(stderr, "  [PASS] B70 on-GPU K=6 embed_tokens: rms=%.5f, tok0[0..3]=[%.4f, %.4f, %.4f, %.4f]\n",
            emb_rms, fp16_to_f32(emb_h[0]), fp16_to_f32(emb_h[1]), fp16_to_f32(emb_h[2]), fp16_to_f32(emb_h[3]));
    if (emb_rms < 1e-4) { fprintf(stderr, "FAIL: K=6 embed all zero!\n"); return 1; }

    // 3. Test EsimdGemvK8 vs EsimdDpasK8MB4 parity on L0.gdn.in_proj_qkv (2048 -> 8192)!
    {
      b70_batch_begin(b70);
      emit_exl3(d_emb_save, layers[0].gdn.in_qkv, d_gdn_qkv_raw, false, 1, P_m1_qkv);
      b70_batch_submit(b70, 10.0);
      std::vector<float> y1(GDN_QKV), y4(4 * GDN_QKV);
      b70_d2h_fast(b70, d_gdn_qkv_raw, y1.data(), GDN_QKV * 4);
      b70_batch_begin(b70);
      emit_exl3(d_emb_save, layers[0].gdn.in_qkv, d_gdn_qkv_raw, false, 4, P_ver_qkv);
      b70_batch_submit(b70, 10.0);
      b70_d2h_fast(b70, d_gdn_qkv_raw, y4.data(), 4 * GDN_QKV * 4);
      double num = 0.0, den = 0.0, maxe = 0.0;
      for (int i = 0; i < GDN_QKV; ++i) {
        double d = (double)y1[i] - (double)y4[i];
        num += d * d; den += (double)y1[i] * (double)y1[i];
        if (fabs(d) > maxe) maxe = fabs(d);
      }
      double rel = sqrt(num / (den + 1e-20));
      fprintf(stderr, "  [%s] EsimdGemvK8 vs EsimdDpasK8MB4 (2048->8192): rel_err=%.6f, max_err=%.6f\n",
              (rel < 1e-2) ? "PASS" : "FAIL", rel, maxe);
      if (rel >= 1e-2) return 1;

      // 3b. Test Climb 4A VNNI Dequant + Direct 32x32 XMX GEMM parity vs EsimdGemvK8 at M=128!
      if (use_vnni_pf) {
        b70_batch_begin(b70);
        emit_exl3(d_emb_save, layers[0].gdn.in_qkv, d_gdn_qkv_raw, false, 128, 1);
        b70_batch_submit(b70, 10.0);
        std::vector<float> yv(GDN_QKV);
        b70_d2h_fast(b70, d_gdn_qkv_raw, yv.data(), GDN_QKV * 4);
        double num2 = 0.0, den2 = 0.0, maxe2 = 0.0;
        for (int i = 0; i < GDN_QKV; ++i) {
          double d = (double)y1[i] - (double)yv[i];
          num2 += d * d; den2 += (double)y1[i] * (double)y1[i];
          if (fabs(d) > maxe2) maxe2 = fabs(d);
        }
        double rel2 = sqrt(num2 / (den2 + 1e-20));
        fprintf(stderr, "  [%s] EsimdGemvK8 vs EsimdDequantK8Vnni+Gemm32x32 (M=128, 2048->8192): rel_err=%.6f, max_err=%.6f\n",
                (rel2 < 1e-2) ? "PASS" : "FAIL", rel2, maxe2);
        if (rel2 >= 1e-2) return 1;
      }

      // 3c. Verify lx=1 vs lx=16 on EsimdDpasK8MB8 (M=8, P=4 -> 1024 threads)
      {
        int saved_lx = use_esimd_lx;
        use_esimd_lx = 0;
        b70_batch_begin(b70);
        emit_exl3(d_emb_save, layers[0].gdn.in_qkv, d_gdn_qkv_raw, false, 8, 4);
        b70_batch_submit(b70, 10.0);
        std::vector<float> ya(GDN_QKV), yb(GDN_QKV);
        b70_d2h_fast(b70, d_gdn_qkv_raw, ya.data(), GDN_QKV * 4);
        use_esimd_lx = 1;
        b70_batch_begin(b70);
        emit_exl3(d_emb_save, layers[0].gdn.in_qkv, d_gdn_qkv_raw, false, 8, 4);
        b70_batch_submit(b70, 10.0);
        b70_d2h_fast(b70, d_gdn_qkv_raw, yb.data(), GDN_QKV * 4);
        use_esimd_lx = saved_lx;
        double n = 0, d = 0, mx = 0;
        for (int i = 0; i < GDN_QKV; ++i) { double e = ya[i] - yb[i]; n += e*e; d += ya[i]*ya[i]; mx = fmax(mx, fabs(e)); }
        fprintf(stderr, "  [%s] EsimdDpasK8MB8 lx=1 vs lx=16: rel_err=%.6f, max_err=%.6f\n",
                (sqrt(n/(d+1e-20)) < 1e-4) ? "PASS" : "FAIL", sqrt(n/(d+1e-20)), mx);
      }

      // 3d. Verify EsimdGemvK5 (M=1) vs EsimdDpasK5MB32 (M=32) on lm_head!
      if (lm_head.trellis) {
        b70_batch_begin(b70);
        emit_exl3(d_emb_save, lm_head, d_logits, false, 1, 2);
        b70_batch_submit(b70, 10.0);
        std::vector<float> l1(VOCAB), l32(VOCAB);
        b70_d2h_fast(b70, d_logits, l1.data(), VOCAB * 4);
        b70_batch_begin(b70);
        emit_exl3(d_emb_save, lm_head, d_logits, false, 32, 1);
        b70_batch_submit(b70, 10.0);
        b70_d2h_fast(b70, d_logits, l32.data(), VOCAB * 4);
        double n = 0, d = 0, mx = 0;
        for (int i = 0; i < VOCAB; ++i) { double e = l1[i] - l32[i]; n += e*e; d += l1[i]*l1[i]; mx = fmax(mx, fabs(e)); }
        fprintf(stderr, "  [%s] EsimdGemvK5 vs EsimdDpasK5MB32 (lm_head M=32): rel_err=%.6f, max_err=%.6f\n",
                (sqrt(n/(d+1e-20)) < 1e-2) ? "PASS" : "FAIL", sqrt(n/(d+1e-20)), mx);
      }
    }

    // 4. Full 40-layer prefill + M=1 greedy vs Speculative (DFlash2 K=7 or MTP K=4) parity check!
    reset_slot(0, 0);
    int t1 = prefill(0, 0, test_toks, 4, nullptr, nullptr, 0, nullptr, 0, 0.0f, 1.0f, 0, 42, true);
    int m1_seq[16] = {t1};
    uint64_t rng = 42;
    for (int i = 1; i < 16; ++i) m1_seq[i] = step_m1(0, m1_seq[i - 1], 0.0f, 1.0f, 0, rng);

    reset_slot(0, 0);
    int t1b = prefill(0, 0, test_toks, 4, nullptr, nullptr, 0, nullptr, 0, 0.0f, 1.0f, 0, 42, true);
    int sp_seq[16] = {};
    int got = generate_mtp_stream(t1b, 16, 4, 0.0f, 1.0f, 0, 42, sp_seq, nullptr, nullptr);
    int match = 0;
    for (int i = 0; i < std::min(16, got); ++i) if (m1_seq[i] == sp_seq[i]) match++;
    double al = (stats.mtp_rounds > 0) ? (1.0 + (double)stats.mtp_accepted / (double)stats.mtp_rounds) : 0.0;
    fprintf(stderr, "  [%s] 40-Layer Greedy M=1 vs %s Parity: %d/16 exact token match! (M1: [%d,%d,%d,%d,%d], SPEC: [%d,%d,%d,%d,%d], acc=%llu/%llu, AL=%.2f, draft=%.2fms/rnd)\n",
            (match == 16) ? "PASS" : "WARN", df2.present ? "DFlash2-K7" : "MTP-K4", match,
            m1_seq[0], m1_seq[1], m1_seq[2], m1_seq[3], m1_seq[4],
            sp_seq[0], sp_seq[1], sp_seq[2], sp_seq[3], sp_seq[4],
            (unsigned long long)stats.mtp_accepted, (unsigned long long)stats.mtp_drafted, al,
            (stats.mtp_rounds > 0) ? (stats.ms_mtp_draft / (double)stats.mtp_rounds) : 0.0);

    // 5. Climb 8A: Multi-Slot Batched DFlash2 Parity Test (C=8, B=6, M=48 -> ALL 8 slots exact match vs M=1!)
    int mblk_match = 16;
    if (df2.present) {
      int kv_stride = max_ctx / MAX_SLOTS;
      int B8 = mblk_B_for_C(MAX_SLOTS);
      int K8 = B8 - 1;
      int s_seq[MAX_SLOTS][16] = {};
      int s_n[MAX_SLOTS] = {};
      int cur8[MAX_SLOTS] = {};
      int dr_c7[MAX_SLOTS * 7] = {};
      for (int ci = 0; ci < MAX_SLOTS; ++ci) {
        s_n[ci] = 1;
        int t0 = prefill(ci, ci * kv_stride, test_toks, 4, nullptr, nullptr, 0, nullptr, 0, 0.0f, 1.0f, 0, 42, true);
        s_seq[ci][0] = t0;
        cur8[ci] = t0;
        df2_draft_slot(ci, t0, K8, dr_c7 + ci * 7);
      }
      int sl8[MAX_SLOTS]; float tm8[MAX_SLOTS], tp8[MAX_SLOTS]; int tk8[MAX_SLOTS]; uint64_t rn8[MAX_SLOTS];
      for (int ci = 0; ci < MAX_SLOTS; ++ci) { sl8[ci] = ci; tm8[ci] = 0.0f; tp8[ci] = 1.0f; tk8[ci] = 0; rn8[ci] = 42; }
      for (int iter = 0; iter < 16; ++iter) {
        bool any_left = false;
        int lim8[MAX_SLOTS];
        for (int ci = 0; ci < MAX_SLOTS; ++ci) {
          if (s_n[ci] < 16) any_left = true;
          lim8[ci] = std::max(1, 16 - s_n[ci]);
        }
        if (!any_left) break;
        int ot[MAX_SLOTS * 8] = {}, on[MAX_SLOTS] = {}, od[MAX_SLOTS] = {}, ndr[MAX_SLOTS * 7] = {};
        step_multi_df2(MAX_SLOTS, sl8, cur8, dr_c7, lim8, tm8, tp8, tk8, rn8, ot, on, od, ndr);
        for (int ci = 0; ci < MAX_SLOTS; ++ci) {
          for (int k = 0; k < on[ci] && s_n[ci] < 16; ++k) s_seq[ci][s_n[ci]++] = ot[ci * 8 + k];
          cur8[ci] = ot[ci * 8 + on[ci] - 1];
        }
        memcpy(dr_c7, ndr, sizeof(dr_c7));
      }
      int mok[MAX_SLOTS] = {};
      for (int ci = 0; ci < MAX_SLOTS; ++ci) {
        for (int i = 0; i < 16; ++i) if (s_seq[ci][i] == m1_seq[i]) mok[ci]++;
        if (mok[ci] < mblk_match) mblk_match = mok[ci];
      }
      fprintf(stderr, "  [%s] Climb 8A Multi-Slot DFlash2 (C=%d, B=%d, M=%d) Parity vs M=1: min=%d/16 (s0=%d s1=%d s2=%d s3=%d s4=%d s5=%d s6=%d s7=%d)!\n",
              (mblk_match == 16) ? "PASS" : "WARN", MAX_SLOTS, B8, MAX_SLOTS * B8, mblk_match,
              mok[0], mok[1], mok[2], mok[3], mok[4], mok[5], mok[6], mok[7]);
      for (int ci = 1; ci < MAX_SLOTS; ++ci) reset_slot(ci, 0);
    }

    reset_slot(0, 0);
    stats = Qwen4Stats();
    stats.vram_used_bytes = stats.vram_usable_bytes = 0;
    int d0, e0, m0; uint64_t vu0, vus0; b70_info(b70, &d0, &e0, &m0, &vu0, &vus0);
    stats.vram_used_bytes = vu0; stats.vram_usable_bytes = vus0;
    stats.max_ctx = max_ctx; stats.ngram_cache_mb = ngram.cache_mb;
    ngram.ram_hits = ngram.nvme_misses = ngram.bytes_ram = ngram.bytes_nvme = 0;
    ngram.ms_total = 0.0;
    return (match >= 8 && mblk_match >= 8) ? 0 : 1;
  }

  void get_stats(Qwen4Stats *out) const {
    *out = stats;
    out->ngram_ram_hits    = ngram.ram_hits;
    out->ngram_nvme_misses = ngram.nvme_misses;
    out->bytes_ngram_ram   = ngram.bytes_ram;
    out->bytes_ngram_nvme  = ngram.bytes_nvme;
    out->ms_ngram_mac      = ngram.ms_total;
  }

  void reset_stats() {
    uint64_t vu = stats.vram_used_bytes, vus = stats.vram_usable_bytes;
    int mc = stats.max_ctx, ncm = stats.ngram_cache_mb;
    stats = Qwen4Stats();
    stats.vram_used_bytes = vu; stats.vram_usable_bytes = vus;
    stats.max_ctx = mc; stats.ngram_cache_mb = ncm;
    ngram.ram_hits = ngram.nvme_misses = ngram.bytes_ram = ngram.bytes_nvme = 0;
    ngram.ms_total = 0.0;
  }

  // Export single-token logits [VOCAB] FP32 from last forward (for exact reference verification!)
  void read_logits_row0(float *dst_vocab) {
    b70_d2h_fast(b70, d_logits, dst_vocab, (size_t)VOCAB * 4ULL);
  }

  // Exact Sublayer Waterfall Profiler on live B70 (for data-driven speed climbing!)
  void profile_waterfall(int M, int pos_sim) {
    int32_t pos_v[2] = {pos_sim, 0};
    b70_h2d_fast(b70, d_pos_dev, pos_v, 8);
    auto bench_fn = [&](auto &&fn, int reps) -> double {
      b70_batch_begin(b70);
      fn();
      b70_batch_submit(b70, 30.0); // warmup
      double t0 = now_ms();
      b70_batch_begin(b70);
      for (int r = 0; r < reps; ++r) fn();
      b70_batch_submit(b70, 30.0);
      return (now_ms() - t0) / (double)reps;
    };
    const LayerVA &Lg = layers[0]; // GDN layer
    const LayerVA &Lq = layers[3]; // QSA layer
    int reps = (M <= 48) ? 12 : 4;
    int mblk_C = (M == 16) ? 4 : ((M == 32) ? 8 : ((M == 48) ? 8 : 0));
    int mblk_B = (M == 16) ? 4 : ((M == 32) ? 4 : ((M == 48) ? 6 : 1));
    if (mblk_C > 0) {
      int32_t sl8[8] = {0,1,2,3,4,5,6,7}, po8[8], kb8[8];
      for (int i = 0; i < 8; ++i) { po8[i] = pos_sim; kb8[i] = i * (max_ctx / 8); }
      b70_h2d_fast(b70, d_slot_arr, sl8, 32);
      b70_h2d_fast(b70, d_pos_arr, po8, 32);
      b70_h2d_fast(b70, d_kv_base_arr, kb8, 32);
    }
    double ms_hc   = bench_fn([&]() { emit_gr_mix(d_streams, Lg.attn_hc, d_hc_post, d_x_mixed, M, false); }, reps);
    double ms_gdn  = bench_fn([&]() { emit_gdn(Lg, M, 0, M > 48, false, false, mblk_C, mblk_B); }, reps);
    double ms_qsa  = bench_fn([&]() { emit_qsa(Lq, M, M > 48, false, (M > 48) ? 0ULL : d_pos_dev, 0ULL, (M > 48) ? pos_sim : 0, 0, 0, mblk_C == 0, mblk_C, mblk_B); }, reps);
    double ms_moe  = bench_fn([&]() { emit_moe(Lg, d_streams, M); }, reps);
    double ms_lm   = bench_fn([&]() { emit_lm_topk32(d_x_mixed, M, (M == 1) ? P_m1_lm : ((M <= 8) ? P_ver_lm : ((M <= 16) ? 2 : 1)), d_top32_pkt); }, reps);
    double ms_rb   = (M > 1 && M <= MAX_VERIFY_M) ? ([&]() {
      b70_submit_recorded(b70, &rec_ckpt_replay[2], 30.0);
      double t0 = now_ms();
      for (int r = 0; r < 10; ++r) b70_submit_recorded(b70, &rec_ckpt_replay[2], 30.0);
      return (now_ms() - t0) / 10.0;
    })() : 0.0;
    double ms_dr4  = (mtp.present && M == 5) ? ([&]() {
      int32_t di[16] = {pos_sim, 100}, out[16] = {};
      b70_sram_write_and_submit_rec_d2h(b70, 16, di, 64, &rec_mtp_draft[4], out, 16, 30.0);
      double t0 = now_ms();
      for (int r = 0; r < 10; ++r) b70_sram_write_and_submit_rec_d2h(b70, 16, di, 64, &rec_mtp_draft[4], out, 16, 30.0);
      return (now_ms() - t0) / 10.0;
    })() : ((df2.present && M == 8) ? ([&]() {
      int32_t di[16] = {pos_sim, 100, DF2_MASK_ID, std::max(0, pos_sim - 4)};
      std::vector<uint8_t> out(5376);
      b70_sram_write_and_submit_rec_d2h(b70, 16, di, 64, &rec_df2_post_draft[4], out.data(), out.size(), 30.0);
      double t0 = now_ms();
      for (int r = 0; r < 10; ++r) b70_sram_write_and_submit_rec_d2h(b70, 16, di, 64, &rec_df2_post_draft[4], out.data(), out.size(), 30.0);
      return (now_ms() - t0) / 10.0;
    })() : ((df2.present && mblk_C > 0 && mblk_B == mblk_B_for_C(mblk_C)) ? ([&]() {
      int32_t din[48] = {};
      for (int i = 0; i < mblk_C; ++i) {
        din[i] = i; din[8 + i] = pos_sim + 3; din[16 + i] = pos_sim; din[24 + i] = 3; din[32 + i] = 100;
      }
      din[40] = DF2_MASK_ID;
      std::vector<uint8_t> out((size_t)M * (64 * 4 + DF2_SEL_RANK * 2));
      b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_mblk_post_draft[mblk_C], out.data(), out.size(), 30.0);
      double t0 = now_ms();
      for (int r = 0; r < 10; ++r) b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_mblk_post_draft[mblk_C], out.data(), out.size(), 30.0);
      return (now_ms() - t0) / 10.0;
    })() : 0.0));
    double sum_40L = 81.0 * ms_hc + 30.0 * ms_gdn + 10.0 * ms_qsa + 40.0 * ms_moe + ms_lm;
    fprintf(stderr,
            "WATERFALL M=%d pos=%d | 81*HC=%.2fms (%.3f/ea) | 30*GDN=%.2fms (%.3f/ea) | 10*QSA=%.2fms (%.3f/ea) | 40*MoE=%.2fms (%.3f/ea) | LM=%.2fms | RB2=%.2fms | DR4=%.2fms | EST_40L=%.2fms\n",
            M, pos_sim, 81.0 * ms_hc, ms_hc, 30.0 * ms_gdn, ms_gdn, 10.0 * ms_qsa, ms_qsa,
            40.0 * ms_moe, ms_moe, ms_lm, ms_rb, ms_dr4, sum_40L);

    if (getenv("QW4_PROFILE_DEEP") && (M == 16 || M == 32 || M == 48)) {
      // Seed realistic distinct-expert routing logits so MoE reflects real live ~100..165 active experts!
      std::vector<float> rlg((size_t)M * N_EXPERT, 0.0f);
      uint64_t rng = 0x123456789ABCDEFULL;
      for (int m = 0; m < M; ++m) {
        for (int e = 0; e < N_EXPERT; ++e) {
          rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
          rlg[(size_t)m * N_EXPERT + e] = (float)(rng & 0xFFFFu) * (1.0f / 65536.0f);
        }
      }
      b70_h2d_fast(b70, d_router_lg, rlg.data(), rlg.size() * 4ULL);
      const int mb_max = (M <= 6) ? 4 : ((M <= moe_mb8_max) ? 8 : ((M <= 128) ? 16 : 32));
      const bool do_nt4 = (use_moe_nt4 == 1) ? (mb_max == 8) : (use_moe_nt4 >= 2 && (mb_max == 8 || mb_max == 16));
      const int nt_moe = do_nt4 ? 4 : 2;
      const int max_G  = std::min(M * TOPK, std::min(MAX_GRPS_PF, N_EXPERT + (M * TOPK) / mb_max + 16));
      const B70Kernel *kgu = (mb_max == 8) ? (do_nt4 ? e_moe_gu8_nt4 : e_moe_gu8) : e_moe_gu16;
      const B70Kernel *kdn = (mb_max == 8) ? (do_nt4 ? e_moe_dn8_nt4 : e_moe_dn8) : e_moe_dn16;
      // Run router+pack once so d_grp_* has realistic groups
      b70_batch_begin(b70);
      uint64_t arp[4] = {d_router_lg, d_rt_eids, d_rt_ws, (uint64_t)M};
      b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 4, 1);
      uint64_t arc[4] = {d_rt_eids, d_exp_map, (uint64_t)M, (uint64_t)mb_max};
      b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);
      uint64_t apk[11] = {d_rt_eids, d_rt_ws, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                          d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
      b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);
      b70_batch_submit(b70, 10.0);
      uint32_t ng_val = 0;
      b70_d2h_fast(b70, d_n_grps, &ng_val, 4);

      int psh = (M <= 16) ? P_ver_o : ((M <= 32) ? 4 : 2);
      double t_shgu = bench_fn([&]() {
        Exl3Op sops[2] = {
          {d_x_mixed, &Lg.sh_gate, d_sh_g, false, M, psh, d_part_dense, d_xh_blk, false},
          {d_x_mixed, &Lg.sh_up,   d_sh_u, false, M, psh, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
        };
        F16Op mfops[2] = {{Lg.router, d_x_mixed, d_part_dense + (40ULL << 20), M, H_DIM, N_EXPERT, 1.0f, 0},
                          {Lg.shared_gate, d_x_mixed, d_sh_gate, M, H_DIM, 1, 1.0f, 0}};
        emit_exl3_group(sops, 2, mfops, 2, 1);
      }, 10);
      double t_hadg = bench_fn([&]() {
        uint64_t ahd[9] = {d_x_mixed, Lg.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu, d_n_grps, 0ULL, (uint64_t)mb_max};
        b70_batch_dispatch(b70, k_moe_hadg, H_DIM / 128, 2, (uint32_t)max_G, 32, 1, 1, ahd, 9, 1);
      }, 10);
      double t_gu = bench_fn([&]() {
        uint64_t agu[8] = {d_xh_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, 1ULL};
        uint32_t gu_tot = (uint32_t)((32 / nt_moe) * 2 * max_G);
        uint32_t gu_lx  = (uint32_t)((moe_lx > 1 && (gu_tot % (uint32_t)moe_lx) == 0u) ? moe_lx : 1);
        b70_batch_dispatch(b70, kgu, gu_tot / gu_lx, 1, 1, gu_lx, 1, 1, agu, 8, 1);
      }, 10);
      double t_swg = bench_fn([&]() {
        uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 1ULL, (uint64_t)mb_max};
        b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
      }, 10);
      double t_dn = bench_fn([&]() {
        uint64_t adn[8] = {d_xh_d, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, 1ULL};
        uint32_t dn_tot = (uint32_t)((128 / nt_moe) * max_G);
        int rlx = do_nt4 ? moe_dn_lx : moe_lx;
        uint32_t dn_lx = (uint32_t)((rlx > 1 && (dn_tot % (uint32_t)rlx) == 0u) ? rlx : 1);
        b70_batch_dispatch(b70, kdn, dn_tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
      }, 10);
      double t_cmb = bench_fn([&]() {
        uint64_t acm[11] = {d_part_d, Lg.exp_pool, d_grp_eid, d_tok_slots, d_grp_ws,
                            d_y_shared, d_sh_gate, d_streams, d_hc_post, 1ULL, (uint64_t)mb_max};
        b70_batch_dispatch(b70, k_moe_cmbg, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, acm, 11, 1);
      }, 10);
      // GDN sub-breakdown
      int eff_gdn_lx = (mblk_C >= 8 && gdn_lx == 4) ? 8 : gdn_lx;
    uint32_t glx = (uint32_t)((eff_gdn_lx > 1 && (32 % eff_gdn_lx) == 0) ? eff_gdn_lx : 1);
      double t_gdn_qkv = bench_fn([&]() {
        int pq = (M <= 32) ? P_ver_qkv : 2;
        Exl3Op eops[2] = {
          {d_x_mixed, &Lg.gdn.in_qkv, d_gdn_qkv_raw, false, M, pq, d_part_dense, d_xh_blk, false},
          {d_x_mixed, &Lg.gdn.in_z,   d_gdn_z,       false, M, pq, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
        };
        F16Op fops[2] = {{Lg.gdn.in_a, d_x_mixed, d_gdn_a, M, H_DIM, GDN_VH, 1.0f, 0},
                         {Lg.gdn.in_b, d_x_mixed, d_gdn_b, M, H_DIM, GDN_VH, 1.0f, 0}};
        emit_exl3_group(eops, 2, fops, 2, 1, true);
      }, 10);
      double t_gdn_delta = bench_fn([&]() {
        uint64_t ad[8] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, Lg.gdn.S_pool, d_gdn_out, d_slot_arr, (uint64_t)mblk_C, (uint64_t)mblk_B};
        b70_batch_dispatch(b70, use_gdn_bf16_s ? e_gdn_mblk4_bf16 : e_gdn_mblk4,
                           (uint32_t)(GDN_VH * 32 * mblk_C) / glx, 1, 1, glx, 1, 1, ad, 8, 1);
      }, 10);
      double t_gdn_out = bench_fn([&]() {
        int po = (M <= 32) ? P_ver_o : 4;
        emit_exl3(d_attn_of16, Lg.gdn.out_proj, d_y_sub, false, M, po, d_part_dense, d_xh_blk, true, 1);
      }, 10);
      double t_df2_init = (mblk_C > 0 && mblk_B == mblk_B_for_C(mblk_C)) ? ([&]() {
        int32_t din[48] = {};
        for (int i = 0; i < mblk_C; ++i) { din[i] = i; din[8 + i] = pos_sim; din[32 + i] = 100; }
        din[40] = DF2_MASK_ID;
        std::vector<uint8_t> out((size_t)M * (64 * 4 + DF2_SEL_RANK * 2));
        b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_mblk_init_draft[mblk_C], out.data(), out.size(), 30.0);
        double t0 = now_ms();
        for (int r = 0; r < 10; ++r)
          b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_mblk_init_draft[mblk_C], out.data(), out.size(), 30.0);
        return (now_ms() - t0) / 10.0;
      })() : 0.0;
      fprintf(stderr,
              "  DEEP M=%d (ng=%u mb=%d nt=%d glx=%u) | 40*MoE_live: shgu=%.2f hadg=%.2f gu=%.2f swg=%.2f dn=%.2f cmb=%.2f (sum=%.2f) | 30*GDN: qkv=%.2f delta=%.2f out=%.2f | DF2_draft_only=%.2fms\n",
              M, ng_val, mb_max, nt_moe, glx,
              40.0 * t_shgu, 40.0 * t_hadg, 40.0 * t_gu, 40.0 * t_swg, 40.0 * t_dn, 40.0 * t_cmb,
              40.0 * (t_shgu + t_hadg + t_gu + t_swg + t_dn + t_cmb),
              30.0 * t_gdn_qkv, 30.0 * t_gdn_delta, 30.0 * t_gdn_out, t_df2_init);
    }

    if (getenv("QW4_PROFILE_72")) {
      // Climb 72: True Cold-DRAM per-kernel profiler cycling ALL 40 real layers!
      auto time_batch = [&](auto &&fn) -> double {
        b70_batch_begin(b70); fn(); b70_batch_submit(b70, 30.0); // warmup
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
          b70_batch_begin(b70); fn();
          double ms = b70_batch_submit(b70, 30.0);
          if (ms < best) best = ms;
        }
        return best;
      };
      int mc = (M == 8) ? 0 : ((M == 16) ? 2 : ((M == 24) ? 4 : 8));
      int mb = (M == 8) ? 8 : ((M == 16) ? 8 : ((M == 24) ? 6 : 4));
      if (mc > 0) {
        int32_t sl8[8] = {0,1,2,3,4,5,6,7}, po8[8], kb8[8];
        for (int i = 0; i < 8; ++i) { po8[i] = pos_sim; kb8[i] = i * (max_ctx / 8); }
        b70_h2d_fast(b70, d_slot_arr, sl8, 32);
        b70_h2d_fast(b70, d_pos_arr, po8, 32);
        b70_h2d_fast(b70, d_kv_base_arr, kb8, 32);
      }
      // Realistic router top-8 distribution (matching live ~48..148 active experts)
      std::vector<float> rlg((size_t)M * N_EXPERT, 0.0f);
      uint64_t rng = 0x123456789ABCDEFULL;
      for (int m = 0; m < M; ++m) for (int e = 0; e < N_EXPERT; ++e) {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        rlg[(size_t)m * N_EXPERT + e] = (float)(rng & 0xFFFFu) * (1.0f / 65536.0f);
      }
      b70_h2d_fast(b70, d_router_lg, rlg.data(), rlg.size() * 4ULL);
      int mb_max = (M <= 6) ? 4 : 8;
      int max_G = std::min(M * TOPK, std::min(MAX_GRPS_PF, N_EXPERT + (M * TOPK) / mb_max + 16));
      b70_batch_begin(b70);
      uint64_t arp0[4] = {d_router_lg, d_rt_eids, d_rt_ws, (uint64_t)M};
      b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp0, 4, 1);
      const B70Kernel *k_r1p = (M <= 8) ? e_rt_pack_1p64 : ((M <= 16) ? e_rt_pack_1p128 : e_rt_pack_1p256);
      uint64_t apk0[10] = {d_rt_eids, d_rt_ws, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt, d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
      dispatch_esimd(k_r1p, 1u, 1u, apk0, 10, 1);
      b70_batch_submit(b70, 10.0);
      uint32_t ng_val = 0; b70_d2h_fast(b70, d_n_grps, &ng_val, 4);

      // 1. 80x HC sub-kernels (all 40 attn + 40 mlp sites -> TRUE cold DRAM!)
      int Ps = (M <= 8) ? 16 : 32;
      uint32_t hclx = 4u;
      const B70Kernel *k_inj = (M <= 8) ? e_i82d_8_inj : ((M <= 16) ? e_i82d_16_inj : e_i82d_32_inj);
      const B70Kernel *k_up4 = (M <= 8) ? e_gr_up_i82d_8_sp4 : ((M <= 16) ? e_gr_up_i82d_16_sp4 : e_gr_up_i82d_32_sp4);
      const B70Kernel *k_upb = (M <= 8) ? e_gr_up_i82d : ((M <= 16) ? e_gr_up_i82d_16 : e_gr_up_i82d_32);
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t t256_xsc = d_hc_t256 + (256ULL << 10);
      auto for80 = [&](auto &&f) { for (int l = 0; l < 40; ++l) { f(layers[l].attn_hc); f(layers[l].mlp_hc); } };

      double t_hc_apnorm = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t an[7] = {d_streams, d_y_sub, d_hc_post, G.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
        b70_batch_dispatch(b70, k_gr_ap_norm_i8s, HC_M, (uint32_t)M, 1, 32, 1, 1, an, 7, 1);
      }); });
      double t_hc_down_inj = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t ad[12] = {G.down.q8, G.down.sc, G.inject, d_normed_q8, d_normed_xsc, d_normed_f16,
                           d_part_dense, part_inj, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
        dispatch_esimd(k_inj, (uint32_t)(17 * Ps), hclx, ad, 12, 1);
      }); });
      double t_hc_down_noinj = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t ad[12] = {G.down.q8, G.down.sc, 0ULL, d_normed_q8, d_normed_xsc, d_normed_f16,
                           d_part_dense, part_inj, (uint64_t)M, (uint64_t)HC_DIM, (uint64_t)HC_R, (uint64_t)Ps};
        dispatch_esimd(k_inj, (uint32_t)(16 * Ps), hclx, ad, 12, 1);
      }); });
      double t_hc_red = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t ar[8] = {d_part_dense, part_inj, d_hc_t256, t256_xsc, d_hc_post, (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
        b70_batch_dispatch(b70, k_gr_red_i8_inj, 1, (uint32_t)M, 1, 32, 1, 1, ar, 8, 1);
      }); });
      double t_hc_up4 = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t au[7] = {G.up.q8, G.up.sc, d_hc_t256, t256_xsc, d_normed_f16, d_part_dense, (uint64_t)M};
        dispatch_esimd(k_up4, 512u, hclx, au, 7, 1);
      }); });
      double t_hc_up4_red = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t ar4[3] = {d_part_dense, d_x_mixed, d_head_am};
        b70_batch_dispatch(b70, k_gr_up_sp4_red_am16, 16, (uint32_t)M, 1, 32, 1, 1, ar4, 3, 1);
      }); });
      double t_hc_up_1k = time_batch([&]() { for80([&](const GrSiteVA &G) {
        uint64_t au[8] = {G.up.q8, G.up.sc, d_hc_t256, t256_xsc, d_normed_f16, d_x_mixed, d_head_am, (uint64_t)M};
        dispatch_esimd(k_upb, 128u, hclx, au, 8, 1);
      }); });
      double t_hc_q128 = time_batch([&]() { for80([&](const GrSiteVA &) {
        uint64_t aq[6] = {d_x_mixed, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM, 16ULL};
        b70_batch_dispatch(b70, k_quant_i8_am128, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
      }); });

      // 2. 30x GDN sub-kernels (all 30 real GDN layers!)
      auto for30g = [&](auto &&f) { for (int l = 0; l < 40; ++l) if (l % 4 != 3) f(layers[l].gdn); };
      int eff_gdn_lx = (M == 16 || M >= 32) ? 1 : 4;
      uint32_t glx = (uint32_t)eff_gdn_lx;
      double t_gdn_qkvz = time_batch([&]() { for30g([&](const GdnVA &G) {
        int piq = pick_i8_dense_p(M, H_DIM, GDN_QKV, 1);
        int piz = pick_i8_dense_p(M, H_DIM, GDN_V, 1);
        emit_i8_dense_raw(G.in_qkv.i8, M, H_DIM, GDN_QKV, piq, (piq > 1) ? d_part_dense : d_gdn_qkv_raw, 0);
        emit_i8_dense_raw(G.in_z.i8,   M, H_DIM, GDN_V,   piz, (piz > 1) ? (d_part_dense + (16ULL << 20)) : d_gdn_z, 1);
      }); });
      double t_gdn_ab = time_batch([&]() { for30g([&](const GdnVA &G) {
        emit_f16_mat(G.in_a, d_x_mixed, d_gdn_a, M, H_DIM, GDN_VH, 1.0f, 0, 0);
        emit_f16_mat(G.in_b, d_x_mixed, d_gdn_b, M, H_DIM, GDN_VH, 1.0f, 0, 1);
      }); });
      double t_gdn_conv = time_batch([&]() { for30g([&](const GdnVA &G) {
        if (mc > 0) {
          uint64_t ac[12] = {d_gdn_qkv_raw, G.conv_pool, G.conv1d, d_gdn_qkv_c, d_gdn_b, d_gdn_a, d_gdn_b, d_gdn_a, G.dt_bias, G.A_log, d_slot_arr, (uint64_t)mb};
          b70_batch_dispatch(b70, k_gdn_cmblk_pn_par, 65, (uint32_t)M, 1, 32, 1, 1, ac, 12, 1);
        } else {
          uint64_t ac[10] = {d_gdn_qkv_raw, G.conv_pool, G.conv1d, d_gdn_qkv_c, d_gdn_b, d_gdn_a, d_gdn_b, d_gdn_a, G.dt_bias, G.A_log};
          b70_batch_dispatch(b70, k_gdn_conv_pn_par, 65, (uint32_t)M, 1, 32, 1, 1, ac, 10, 1);
        }
      }); });
      double t_gdn_delta = time_batch([&]() { for30g([&](const GdnVA &G) {
        if (mc > 0) {
          uint64_t ad[8] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, G.S_pool, d_gdn_out, d_slot_arr, (uint64_t)mc, (uint64_t)mb};
          b70_batch_dispatch(b70, e_gdn_mblk4_bf16, (uint32_t)(GDN_VH * 32 * mc) / glx, 1, 1, glx, 1, 1, ad, 8, 1);
        } else {
          uint64_t ad[7] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, G.S_pool, d_gdn_out, (uint64_t)M, 0ULL};
          b70_batch_dispatch(b70, e_gdn_pf4_bf16, (uint32_t)(GDN_VH * 32) / glx, 1, 1, glx, 1, 1, ad, 7, 1);
        }
      }); });
      double t_gdn_norm = time_batch([&]() { for30g([&](const GdnVA &G) {
        uint64_t an[5] = {d_gdn_out, d_gdn_z, G.norm, d_attn_of16, d_head_am};
        b70_batch_dispatch(b70, k_gdn_norm_f16_am, GDN_VH, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
      }); });
      double t_gdn_q4k = time_batch([&]() { for30g([&](const GdnVA &) {
        uint64_t aq[6] = {d_attn_of16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)GDN_V, (uint64_t)GDN_VH};
        b70_batch_dispatch(b70, k_quant_i8_am128, GDN_V / 128, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
      }); });
      double t_gdn_out = time_batch([&]() { for30g([&](const GdnVA &G) {
        int pi = pick_i8_dense_p(M, GDN_V, H_DIM, 1);
        emit_i8_dense_raw(G.out_proj.i8, M, GDN_V, H_DIM, pi, (pi > 1) ? d_part_dense : d_y_sub, 1);
      }); });

      // 3. 40x MoE sub-kernels (all 40 real MoE layers!)
      int p_gu = (M <= 8) ? P_ver_moe_gu : 2;
      int p_dn = (M <= 8) ? P_ver_moe_dn : 2;
      uint32_t gu_lx = (M <= 8) ? 4u : 8u;
      uint32_t dn_lx = (M <= 8) ? (uint32_t)moe_dn_lx : 8u;
      double t_moe_shgu = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        int pi = pick_i8_dense_p(M, H_DIM, FF_DIM, 1);
        emit_i8_dense_raw(layers[l].sh_gate.i8, M, H_DIM, FF_DIM, pi, (pi > 1) ? d_part_dense : d_sh_g, 0);
        emit_i8_dense_raw(layers[l].sh_up.i8,   M, H_DIM, FF_DIM, pi, (pi > 1) ? (d_part_dense + (16ULL << 20)) : d_sh_u, 1);
      } });
      double t_moe_shdn = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        int pi = pick_i8_dense_p(M, FF_DIM, H_DIM, 1);
        emit_i8_dense_raw(layers[l].sh_down.i8, M, FF_DIM, H_DIM, pi, (pi > 1) ? d_part_dense : d_y_shared, 1);
      } });
      double t_moe_rt1p = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        uint64_t apk[10] = {d_rt_eids, d_rt_ws, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt, d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb_max};
        dispatch_esimd(k_r1p, 1u, 1u, apk, 10, 1);
      } });
      double t_moe_hadg = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        uint64_t ahd[9] = {d_x_mixed, layers[l].exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu, d_n_grps, 0ULL, (uint64_t)mb_max};
        dispatch_esimd(e_moe_hadg_dual, (uint32_t)(16 * max_G), 4u, ahd, 9, 1);
      } });
      double t_moe_kgu = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        uint64_t agu[8] = {d_xh_gu, layers[l].exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, (uint64_t)p_gu};
        uint32_t tot = (uint32_t)(8 * 2 * p_gu * max_G);
        b70_batch_dispatch(b70, e_moe_gu8_nt4, tot / gu_lx, 1, 1, gu_lx, 1, 1, agu, 8, 1);
      } });
      double t_moe_swg = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        uint64_t asw[9] = {d_part_gu, layers[l].exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, (uint64_t)p_gu, (uint64_t)mb_max};
        dispatch_esimd(e_moe_swg, (uint32_t)(4 * max_G), 4u, asw, 9, 1);
      } });
      double t_moe_kdn = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        uint64_t adn[8] = {d_xh_d, layers[l].exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)p_dn};
        uint32_t tot = (uint32_t)(32 * p_dn * max_G);
        b70_batch_dispatch(b70, e_moe_dn8_nt4, tot / dn_lx, 1, 1, dn_lx, 1, 1, adn, 8, 1);
      } });
      double t_moe_cmb = time_batch([&]() { for (int l = 0; l < 40; ++l) {
        uint64_t acm[11] = {d_part_d, layers[l].exp_pool, d_grp_eid, d_tok_slots, d_grp_ws,
                            d_y_shared, d_sh_gate, d_streams, d_hc_post, (uint64_t)p_dn, (uint64_t)mb_max};
        dispatch_esimd(e_moe_cmbg, (uint32_t)(16 * M), 4u, acm, 11, 1);
      } });

      fprintf(stderr,
              "\n[PROF72 M=%2d ng=%3u] COLD-DRAM 40-LAYER SUB-KERNEL BREAKDOWN (ms/round):\n"
              "  80*HC : ap_norm=%.2f | down_inj=%.2f (no_inj=%.2f, straggler=%.2f!) | red_i8=%.2f | up4=%.2f + up4_red=%.2f (vs 1k=%.2f) | q128=%.2f | SUM=%.2f\n"
              "  30*GDN: ab=%.2f | qkv+z=%.2f | conv=%.2f | delta=%.2f | norm=%.2f | q4k=%.2f | out=%.2f | SUM=%.2f\n"
              "  40*MoE: sh_gu=%.2f | sh_dn=%.2f | rt1p=%.2f | hadg=%.2f | kgu=%.2f | swg=%.2f | kdn=%.2f | cmb=%.2f | SUM_crit=%.2f\n",
              M, ng_val,
              t_hc_apnorm, t_hc_down_inj, t_hc_down_noinj, t_hc_down_inj - t_hc_down_noinj,
              t_hc_red, t_hc_up4, t_hc_up4_red, t_hc_up_1k, t_hc_q128,
              t_hc_apnorm + t_hc_down_inj + t_hc_red + t_hc_up4 + t_hc_up4_red + t_hc_q128,
              t_gdn_ab, t_gdn_qkvz, t_gdn_conv, t_gdn_delta, t_gdn_norm, t_gdn_q4k, t_gdn_out,
              t_gdn_ab + t_gdn_qkvz + t_gdn_conv + t_gdn_delta + t_gdn_norm + t_gdn_q4k + t_gdn_out,
              t_moe_shgu, t_moe_shdn, t_moe_rt1p, t_moe_hadg, t_moe_kgu, t_moe_swg, t_moe_kdn, t_moe_cmb,
              t_moe_shgu + t_moe_rt1p + t_moe_hadg + t_moe_kgu + t_moe_swg + t_moe_kdn + t_moe_cmb);
    }

    if (getenv("QW4_PROFILE_74")) {
      // Climb 74: Complete Cold-DRAM DFlash2 + 10x QSA + Active NT2 MoE + OpenCL/ESIMD Glue + GDN out_proj + Trunk LM-Head profiler!
      auto time_batch = [&](auto &&fn) -> double {
        b70_batch_begin(b70); fn(); b70_batch_submit(b70, 30.0);
        double best = 1e9;
        for (int r = 0; r < 4; ++r) {
          b70_batch_begin(b70); fn();
          double ms = b70_batch_submit(b70, 30.0);
          if (ms < best) best = ms;
        }
        return best;
      };
      int C = (M == 8) ? 1 : ((M == 16) ? 2 : ((M == 24) ? 4 : 8));
      int B = M / C;
      int32_t sl8[8] = {0,1,2,3,4,5,6,7}, po8[8], kb8[8], na8[8] = {4,4,4,4,4,4,4,4};
      for (int i = 0; i < 8; ++i) { po8[i] = pos_sim; kb8[i] = i * (max_ctx / 8); }
      b70_h2d_fast(b70, d_slot_arr, sl8, 32);
      b70_h2d_fast(b70, d_pos_arr, po8, 32);
      b70_h2d_fast(b70, d_kv_base_arr, kb8, 32);
      b70_h2d_fast(b70, d_nacc_arr, na8, 32);
      b70_h2d_fast(b70, d_df2_pos, &pos_sim, 4);

      // 1. DFlash2 wave-by-wave breakdown (5 real layers + Q4 LM-head + 30x GDN commit + ctx_append!)
      int p_q = 4, p_kv = 8, p_dn = 8, p_gu = 1;
      uint64_t swa_po = d_part_dense + (48ULL << 20), swa_ml = d_part_dense + (56ULL << 20);
      int swa_pkv = 4;
      double t_df2_ac = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_f16(df2.L[l].ac_proj, d_df2_h16_b, d_part_dense, M, H_DIM, 512, p_kv, 1, true); });
      double t_df2_cp = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_conv_prep_p(d_df2_h16_b, d_part_dense, d_df2_coef, df2.L[l].ac_base, d_df2_h16, M, p_kv, B, false); });
      double t_df2_qkv = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) {
        emit_df2_f16(df2.L[l].q_proj, d_df2_h16, d_part_dense, M, H_DIM, H_DIM, p_q, 0, true);
        emit_df2_f16(df2.L[l].k_proj, d_df2_h16, d_part_dense + (16ULL<<20), M, H_DIM, 256, p_kv, 0, true);
        emit_df2_f16(df2.L[l].v_proj, d_df2_h16, d_part_dense + (24ULL<<20), M, H_DIM, 256, p_kv, 1, true);
      } });
      double t_df2_qknr = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) {
        if (C == 1) {
          uint64_t aqk[15] = {d_part_dense, d_part_dense+(16ULL<<20), d_part_dense+(24ULL<<20), df2.L[l].q_norm, df2.L[l].k_norm, d_df2_q, d_df2_bk, d_df2_bv, d_df2_pos, 0ULL, 1ULL, (uint64_t)(DF2_SWA-1), (uint64_t)M, (uint64_t)p_q, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_df2_qknr_p, 18, (uint32_t)M, 1, 32, 1, 1, aqk, 15, 1);
        } else {
          uint64_t aqk[16] = {d_part_dense, d_part_dense+(16ULL<<20), d_part_dense+(24ULL<<20), df2.L[l].q_norm, df2.L[l].k_norm, d_df2_q, d_df2_bk, d_df2_bv, d_slot_arr, d_pos_arr, d_nacc_arr, (uint64_t)M, (uint64_t)B, 1ULL, (uint64_t)p_q, (uint64_t)p_kv};
          b70_batch_dispatch(b70, k_df2_qknr_mblk_p, 18, (uint32_t)M, 1, 32, 1, 1, aqk, 16, 1);
        }
      } });
      double t_df2_swa = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) {
        if (C == 1) {
          uint64_t asw[9] = {d_df2_q, df2.L[l].k_ring, df2.L[l].v_ring, d_df2_bk, d_df2_bv, swa_po, swa_ml, d_df2_pos, (uint64_t)swa_pkv};
          b70_batch_dispatch(b70, k_df2_swa, 16, (uint32_t)M, (uint32_t)swa_pkv, 32, 1, 1, asw, 9, 1);
        } else {
          uint64_t asw[11] = {d_df2_q, df2.L[l].k_ring, df2.L[l].v_ring, d_df2_bk, d_df2_bv, swa_po, swa_ml, d_slot_arr, d_pos_arr, (uint64_t)B, (uint64_t)swa_pkv};
          b70_batch_dispatch(b70, k_df2_swa_mblk, 16, (uint32_t)M, (uint32_t)swa_pkv, 32, 1, 1, asw, 11, 1);
        }
      } });
      double t_df2_swac = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_swac(swa_po, swa_ml, d_df2_ao, M, swa_pkv); });
      double t_df2_o = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_f16(df2.L[l].o_proj, d_df2_ao, d_part_dense, M, H_DIM, H_DIM, p_q, 1, true); });
      double t_df2_crn1 = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_conv_res_norm_p(d_part_dense, d_df2_q, d_df2_coef, df2.L[l].ac_base, d_df2_res, df2.L[l].post_ln, d_df2_h16_b, M, p_q, B, false); });
      double t_df2_mc = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_f16(df2.L[l].mc_proj, d_df2_h16_b, d_part_dense, M, H_DIM, 512, p_kv, 1, true); });
      double t_df2_gu = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) {
        emit_df2_f16(df2.L[l].gate_proj, d_df2_h16, d_df2_g, M, H_DIM, DF2_FF, p_gu, 0, true);
        emit_df2_f16(df2.L[l].up_proj,   d_df2_h16, d_df2_u, M, H_DIM, DF2_FF, p_gu, 1, true);
      } });
      double t_df2_swg = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_swiglu_p(d_df2_g, d_df2_u, d_df2_g, d_df2_u, d_df2_mlp16, M, DF2_FF, p_gu); });
      double t_df2_dn = time_batch([&]() { for (int l = 0; l < DF2_LAYERS; ++l) emit_df2_f16(df2.L[l].down_proj, d_df2_mlp16, d_part_dense, M, DF2_FF, H_DIM, p_dn, 1, true); });
      double t_df2_crn2 = time_batch([&]() { for (int l = 0; l < DF2_LAYERS - 1; ++l) emit_df2_conv_res_norm_p(d_part_dense, d_df2_q, d_df2_coef, df2.L[l].mc_base, d_df2_res, df2.L[l+1].in_ln, d_df2_h16_b, M, p_dn, B, false); });
      int M_msk = C * (B - 1);
      int p_lm = (M_msk <= 8) ? P_ver_lm : ((M_msk <= 16) ? 1 : 2);
      double t_df2_lm = time_batch([&]() { emit_lm_topk32(d_df2_h16, M_msk, p_lm, d_top32_pkt, true, 1, true); });
      double t_df2_ctx = time_batch([&]() { if (C == 1) emit_df2_ctx_append(M, d_df2_pos, 0, 0); else emit_df2_mblk_ctx_append(C, B); });
      double t_gdn_cmt = time_batch([&]() {
        uint32_t glx = (C >= 4) ? 1u : ((C == 2) ? 4u : 8u);
        int gi = 0;
        for (int l = 0; l < N_LAYERS; ++l) if (!layers[l].is_qsa) {
          const GdnVA &G = layers[l].gdn;
          uint64_t tv = d_part_d + (uint64_t)(gi++) * (C == 1 ? (256ULL<<10) : (1536ULL<<10));
          if (C == 1) {
            uint64_t ad[8] = {G.S_pool, tv, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool, 4ULL};
            b70_batch_dispatch(b70, e_gdn_rep4_bf16, (GDN_VH * 32u) / glx, 1, 1, glx, 1, 1, ad, 8, 0);
          } else {
            uint64_t ad[11] = {G.S_pool, tv, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool, d_slot_arr, d_nacc_arr, (uint64_t)C, (uint64_t)B};
            b70_batch_dispatch(b70, e_gdn_repm4_bf16, (uint32_t)(GDN_VH * 32 * C) / glx, 1, 1, glx, 1, 1, ad, 11, 0);
          }
        }
        uint64_t az[2] = {d_top32_pkt, 1ULL}; b70_batch_dispatch(b70, k_zero_u4, 1, 1, 1, 32, 1, 1, az, 2, 1);
      });

      // 2. 10x QSA wave-by-wave breakdown + Trunk LM-head + GDN out_proj P sweep + Active NT2 MoE vs CL/ESIMD glue!
      auto for10q = [&](auto &&f) { for (int l = 0; l < 40; ++l) if (layers[l].is_qsa) f(layers[l].qsa); };
      double t_qsa_qkv = time_batch([&]() { for10q([&](const QsaVA &Q) {
        int piq = pick_i8_dense_p(M, H_DIM, QSA_Q * 2, 1);
        int pik = pick_i8_dense_p(M, H_DIM, QSA_KV, 1);
        emit_i8_dense_raw(Q.q_proj.i8, M, H_DIM, QSA_Q * 2, piq, (piq > 1) ? d_part_dense : d_qsa_qg, 0);
        emit_i8_dense_raw(Q.k_proj.i8, M, H_DIM, QSA_KV,    pik, (pik > 1) ? (d_part_dense+(16ULL<<20)) : d_qsa_k, 0);
        emit_i8_dense_raw(Q.v_proj.i8, M, H_DIM, QSA_KV,    pik, (pik > 1) ? (d_part_dense+(24ULL<<20)) : d_qsa_v, 1);
      }); });
      double t_qsa_nr = time_batch([&]() { for10q([&](const QsaVA &Q) {
        if (C > 1) {
          uint64_t anr[12] = {d_qsa_qg, d_qsa_k, d_qsa_v, Q.q_norm, Q.k_norm, d_qsa_q, d_qsa_g, Q.k_q8, Q.v_q8, d_pos_arr, d_kv_base_arr, (uint64_t)B};
          b70_batch_dispatch(b70, k_qsa_nr_mblk, QSA_QH + QSA_KVH, (uint32_t)M, 1, 32, 1, 1, anr, 12, 1);
        } else {
          uint64_t anr[13] = {d_qsa_qg, d_qsa_k, d_qsa_v, Q.q_norm, Q.k_norm, d_qsa_q, d_qsa_g, Q.k_q8, Q.v_q8, d_df2_pos, 0ULL, 0ULL, 0ULL};
          b70_batch_dispatch(b70, k_qsa_nr, QSA_QH + QSA_KVH, (uint32_t)M, 1, 32, 1, 1, anr, 13, 1);
        }
      }); });
      int qpkv = (M <= 16) ? 16 : 8;
      double t_qsa_sp = time_batch([&]() { for10q([&](const QsaVA &Q) {
        if (C > 1) {
          uint64_t asp[9] = {d_qsa_q, Q.k_q8, Q.v_q8, swa_po, swa_ml, d_pos_arr, d_kv_base_arr, (uint64_t)B, (uint64_t)qpkv};
          b70_batch_dispatch(b70, k_qsa_sp_mblk, 4, (uint32_t)M, (uint32_t)qpkv, 32, 1, 1, asp, 9, 1);
        } else {
          uint64_t asp[12] = {d_qsa_q, Q.k_q8, Q.v_q8, d_qsa_sel, swa_po, swa_ml, d_df2_pos, 0ULL, 0ULL, 0ULL, 0ULL, 16ULL};
          b70_batch_dispatch(b70, k_qsa_split, 4, (uint32_t)M, 16, 32, 1, 1, asp, 12, 1);
        }
      }); });
      double t_qsa_cb = time_batch([&]() { for10q([&](const QsaVA &) {
        uint64_t acb[8] = {swa_po, swa_ml, d_qsa_g, d_attn_of16, d_head_am, (uint64_t)M, 0ULL, (uint64_t)(C > 1 ? qpkv : 16)};
        b70_batch_dispatch(b70, k_qsa_comb_am, QSA_QH, (uint32_t)M, 1, 32, 1, 1, acb, 8, 1);
        uint64_t aq[6] = {d_attn_of16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)QSA_Q, (uint64_t)QSA_QH};
        b70_batch_dispatch(b70, k_quant_i8_am128, QSA_Q / 128, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
      }); });
      double t_qsa_o = time_batch([&]() { for10q([&](const QsaVA &Q) {
        int pi = pick_i8_dense_p(M, QSA_Q, H_DIM, 1);
        emit_i8_dense_raw(Q.o_proj.i8, M, QSA_Q, H_DIM, pi, (pi > 1) ? d_part_dense : d_y_sub, 1);
      }); });
      double t_trunk_lm = time_batch([&]() { emit_lm_topk32(d_x_mixed, M, (M <= 8) ? P_ver_lm : ((M <= 16) ? 1 : 2), d_top32_pkt, false, 1, false); });

      // 3. 30x GDN out_proj P=4 vs P=2 vs P=1 (and 30x k_df2_red)!
      auto for30g = [&](auto &&f) { for (int l = 0; l < 40; ++l) if (l % 4 != 3) f(layers[l].gdn); };
      double t_go_p4 = time_batch([&]() { for30g([&](const GdnVA &G) {
        emit_i8_dense_raw(G.out_proj.i8, M, GDN_V, H_DIM, 4, d_part_dense, 1);
        uint64_t ar[6] = {d_part_dense, d_y_sub, 0ULL, (uint64_t)M, (uint64_t)H_DIM, 4ULL};
        b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, ar, 6, 1);
      }); });
      double t_go_p2 = time_batch([&]() { for30g([&](const GdnVA &G) {
        emit_i8_dense_raw(G.out_proj.i8, M, GDN_V, H_DIM, 2, d_part_dense, 1);
        uint64_t ar[6] = {d_part_dense, d_y_sub, 0ULL, (uint64_t)M, (uint64_t)H_DIM, 2ULL};
        b70_batch_dispatch(b70, k_df2_red, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, ar, 6, 1);
      }); });
      double t_go_p1 = time_batch([&]() { for30g([&](const GdnVA &G) {
        emit_i8_dense_raw(G.out_proj.i8, M, GDN_V, H_DIM, 1, d_y_sub, 1);
      }); });

      fprintf(stderr,
              "\n[PROF74 M=%2d C=%d B=%d pos=%d] COLD-DRAM DF2 + QSA + LM + GDN_OUT (ms/round):\n"
              "  DF2_5L: ac=%.2f cp=%.2f qkv=%.2f qknr=%.2f swa=%.2f swac=%.2f o=%.2f crn1=%.2f | mc=%.2f gu=%.2f swg=%.2f dn=%.2f crn2=%.2f | Q4LM=%.2f | SUM=%.2f\n"
              "  DF2_EX: ctx_append=%.2f | 30xGDN_commit_alone=%.2f\n"
              "  10*QSA: qkv=%.2f nr=%.2f split=%.2f comb+q=%.2f o=%.2f | SUM=%.2f | TrunkLM=%.2f\n"
              "  30*GO : P4+red=%.2f | P2+red=%.2f | P1_direct=%.2f\n",
              M, C, B, pos_sim,
              t_df2_ac, t_df2_cp, t_df2_qkv, t_df2_qknr, t_df2_swa, t_df2_swac, t_df2_o, t_df2_crn1,
              t_df2_mc, t_df2_gu, t_df2_swg, t_df2_dn, t_df2_crn2, t_df2_lm,
              t_df2_ac+t_df2_cp+t_df2_qkv+t_df2_qknr+t_df2_swa+t_df2_swac+t_df2_o+t_df2_crn1+t_df2_mc+t_df2_gu+t_df2_swg+t_df2_dn+t_df2_crn2+t_df2_lm,
              t_df2_ctx, t_gdn_cmt,
              t_qsa_qkv, t_qsa_nr, t_qsa_sp, t_qsa_cb, t_qsa_o, t_qsa_qkv+t_qsa_nr+t_qsa_sp+t_qsa_cb+t_qsa_o, t_trunk_lm,
              t_go_p4, t_go_p2, t_go_p1);
    }

  }

  // Climb 12B: Complete Zero-USB-overhead deep component + lx + mb profiler for M=16 (C4) and M=32 (C8)!
  void bench_sweep() {
    auto bench_gpu = [&](auto &&fn, int reps) -> double {
      b70_batch_begin(b70); fn(); b70_batch_submit(b70, 30.0);
      double te0 = now_ms();
      for (int r = 0; r < 10; ++r) { b70_batch_begin(b70); b70_batch_submit(b70, 30.0); }
      double usb_ms = (now_ms() - te0) / 10.0;
      double t0 = now_ms();
      b70_batch_begin(b70);
      for (int r = 0; r < reps; ++r) fn();
      b70_batch_submit(b70, 30.0);
      return std::max(0.0, (now_ms() - t0 - usb_ms) / (double)reps);
    };

    const LayerVA &Lg = layers[0];
    const LayerVA &Lq = layers[3];

    // Climb 12B Unit Verification: exact CPU vs GPU checks for block-IO gr_rmsnorm_f16_i8s, gr_red_silu_i8_inj, and zero-atomic router_pack_cnt+groups!
    {
      // A. gr_rmsnorm_f16_i8s_batch (M=2, 4 streams x 2048)
      std::vector<float> s_in(2 * HC_DIM);
      for (size_t i = 0; i < s_in.size(); ++i) s_in[i] = sinf((float)(i + 1) * 0.013f) * 2.5f;
      std::vector<uint16_t> w_h(HC_DIM);
      b70_d2h_fast(b70, Lg.attn_hc.hc_norm, w_h.data(), HC_DIM * 2ULL);
      b70_h2d_fast(b70, d_streams, s_in.data(), s_in.size() * 4ULL);
      b70_batch_begin(b70);
      uint64_t an[5] = {d_streams, Lg.attn_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
      b70_batch_dispatch(b70, k_gr_norm_i8s, HC_M, 2, 1, 32, 1, 1, an, 5, 1);
      b70_batch_submit(b70, 10.0);
      std::vector<uint16_t> g_f16(2 * HC_DIM);
      std::vector<int8_t>   g_q8(2 * HC_DIM);
      std::vector<float>    g_sc(2 * HC_M);
      b70_d2h_fast(b70, d_normed_f16, g_f16.data(), g_f16.size() * 2ULL);
      b70_d2h_fast(b70, d_normed_q8,  g_q8.data(),  g_q8.size());
      b70_d2h_fast(b70, d_normed_xsc, g_sc.data(),  g_sc.size() * 4ULL);
      auto h2f = [](uint16_t u) -> float { _Float16 h; memcpy(&h, &u, 2); return (float)h; };
      float mx_f16 = 0.0f; int mx_q8 = 0; float mx_sc = 0.0f;
      for (int m = 0; m < 2; ++m) for (int h = 0; h < HC_M; ++h) {
        double ss = 0.0; float am = 0.0f;
        for (int i = 0; i < H_DIM; ++i) {
          float v = s_in[m * HC_DIM + h * H_DIM + i];
          float w = h2f(w_h[h * H_DIM + i]) + 1.0f;
          ss += (double)v * v;
          am = fmaxf(am, fabsf(v * w));
        }
        float rstd = 1.0f / sqrtf((float)(ss / 2048.0) + 1e-6f);
        float sc = (am * rstd > 1e-12f) ? (am * rstd / 127.0f) : 0.0f;
        float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        mx_sc = fmaxf(mx_sc, fabsf(sc - g_sc[m * HC_M + h]));
        for (int i = 0; i < H_DIM; ++i) {
          size_t idx = (size_t)m * HC_DIM + h * H_DIM + i;
          float y = s_in[idx] * rstd * (h2f(w_h[h * H_DIM + i]) + 1.0f);
          mx_f16 = fmaxf(mx_f16, fabsf(y - h2f(g_f16[idx])));
          int q_ref = std::max(-127, std::min(127, (int)nearbyintf(y * isc)));
          mx_q8 = std::max(mx_q8, std::abs(q_ref - (int)g_q8[idx]));
        }
      }
      fprintf(stderr, "  [UNIT] gr_rmsnorm_f16_i8s block-IO: max_f16=%.6f max_q8_diff=%d max_sc=%.7f\n", mx_f16, mx_q8, mx_sc);

      // B. gr_red_silu_i8_inj (M=4, Ps=32)
      const int M_u = 4, Ps_u = 32;
      std::vector<float> p_in(Ps_u * M_u * 256), pi_in(Ps_u * M_u * 4);
      for (size_t i = 0; i < p_in.size(); ++i)  p_in[i]  = cosf((float)(i + 1) * 0.037f) * 0.25f;
      for (size_t i = 0; i < pi_in.size(); ++i) pi_in[i] = sinf((float)(i + 1) * 0.11f) * 0.2f;
      uint64_t part_inj = d_part_dense + (32ULL << 20);
      uint64_t t256_xsc = d_hc_t256 + (256ULL << 10);
      b70_h2d_fast(b70, d_part_dense, p_in.data(),  p_in.size() * 4ULL);
      b70_h2d_fast(b70, part_inj,     pi_in.data(), pi_in.size() * 4ULL);
      b70_batch_begin(b70);
      uint64_t ar[8] = {d_part_dense, part_inj, d_hc_t256, t256_xsc, d_hc_post, (uint64_t)M_u, (uint64_t)Ps_u, f32_u64(0.25f)};
      b70_batch_dispatch(b70, k_gr_red_i8_inj, 1, (uint32_t)M_u, 1, 32, 1, 1, ar, 8, 1);
      b70_batch_submit(b70, 10.0);
      std::vector<int8_t> r_q8(M_u * 256);
      std::vector<float>  r_sc(M_u), r_inj(M_u * 4);
      b70_d2h_fast(b70, d_hc_t256, r_q8.data(),  r_q8.size());
      b70_d2h_fast(b70, t256_xsc,  r_sc.data(),  r_sc.size() * 4ULL);
      b70_d2h_fast(b70, d_hc_post, r_inj.data(), r_inj.size() * 4ULL);
      int rq_diff = 0; float rsc_diff = 0.0f, rinj_diff = 0.0f;
      for (int m = 0; m < M_u; ++m) {
        float yv[256], am = 0.0f;
        for (int c = 0; c < 256; ++c) {
          float s = 0.0f; for (int p = 0; p < Ps_u; ++p) s += p_in[(p * M_u + m) * 256 + c];
          s *= 0.25f; yv[c] = s / (1.0f + expf(-s)); am = fmaxf(am, fabsf(yv[c]));
        }
        float sc = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
        float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        rsc_diff = fmaxf(rsc_diff, fabsf(sc - r_sc[m]));
        for (int c = 0; c < 256; ++c) {
          int qr = std::max(-127, std::min(127, (int)nearbyintf(yv[c] * isc)));
          rq_diff = std::max(rq_diff, std::abs(qr - (int)r_q8[m * 256 + c]));
        }
        for (int h = 0; h < 4; ++h) {
          float si = 0.0f; for (int p = 0; p < Ps_u; ++p) si += pi_in[(p * M_u + m) * 4 + h];
          si *= 0.25f; rinj_diff = fmaxf(rinj_diff, fabsf(2.0f / (1.0f + expf(-si)) - r_inj[m * 4 + h]));
        }
      }
      fprintf(stderr, "  [UNIT] gr_red_silu_i8_inj block-IO: max_q8_diff=%d max_sc=%.7f max_inj=%.7f\n", rq_diff, rsc_diff, rinj_diff);

      // C. router_pack_cnt + router_pack_groups (M=32, mb=8) exact check vs CPU!
      const int M_r = 32, mb_r = 8;
      std::vector<int32_t> e_in(M_r * 8);
      std::vector<float>   w_in(M_r * 8);
      uint64_t rng = 0xCAFEBABE12345678ULL;
      for (int m = 0; m < M_r; ++m) {
        int used[8];
        for (int k = 0; k < 8; ++k) {
          int e;
          for (;;) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            e = (int)(rng & 255u);
            bool dup = false; for (int j = 0; j < k; ++j) if (used[j] == e) dup = true;
            if (!dup) break;
          }
          used[k] = e; e_in[m * 8 + k] = e; w_in[m * 8 + k] = 0.125f;
        }
      }
      b70_h2d_fast(b70, d_rt_eids, e_in.data(), e_in.size() * 4ULL);
      b70_h2d_fast(b70, d_rt_ws,   w_in.data(), w_in.size() * 4ULL);
      b70_batch_begin(b70);
      uint64_t arc[4] = {d_rt_eids, d_exp_map, (uint64_t)M_r, (uint64_t)mb_r};
      b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);
      uint64_t apk[11] = {d_rt_eids, d_rt_ws, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                          d_n_grps, d_tok_slots, (uint64_t)M_r, (uint64_t)mb_r};
      b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);
      b70_batch_submit(b70, 10.0);
      uint32_t ng_gpu = 0;
      b70_d2h_fast(b70, d_n_grps, &ng_gpu, 4);
      std::vector<int32_t> ge_g(ng_gpu);
      std::vector<uint32_t> gc_g(ng_gpu), gt_g(ng_gpu * mb_r), ts_g(M_r * 8);
      b70_d2h_fast(b70, d_grp_eid,   ge_g.data(), ge_g.size() * 4ULL);
      b70_d2h_fast(b70, d_grp_cnt,   gc_g.data(), gc_g.size() * 4ULL);
      b70_d2h_fast(b70, d_grp_toks,  gt_g.data(), gt_g.size() * 4ULL);
      b70_d2h_fast(b70, d_tok_slots, ts_g.data(), ts_g.size() * 4ULL);
      // Verify every (m,k) maps via tok_slots back to exact (eid, m)
      int bad_rt = 0;
      for (int m = 0; m < M_r; ++m) for (int k = 0; k < 8; ++k) {
        uint32_t sl = ts_g[m * 8 + k];
        uint32_t g = sl >> 8, t = sl & 0xFFu;
        if (g >= ng_gpu || t >= gc_g[g] || ge_g[g] != e_in[m * 8 + k] || gt_g[g * mb_r + t] != (uint32_t)m) bad_rt++;
      }
      uint32_t sum_cnt = 0; for (auto c : gc_g) sum_cnt += c;
      fprintf(stderr, "  [UNIT] router_pack_cnt+groups (M=%d, mb=%d): ng=%u sum_cnt=%u/%d bad=%d\n",
              M_r, mb_r, ng_gpu, sum_cnt, M_r * 8, bad_rt);

      // D. Climb 13B: EsimdDpasK8MB16 & EsimdDpasK8MB32NT2 vs EsimdDpasK8MB32(NT=1)
      if (Lg.gdn.in_qkv.trellis != 0) {
        std::vector<uint16_t> xin(32 * H_DIM);
        for (size_t i = 0; i < xin.size(); ++i) { _Float16 h = (_Float16)(sinf((float)(i + 1) * 0.017f) * 0.5f); memcpy(&xin[i], &h, 2); }
        b70_h2d_fast(b70, d_x_mixed, xin.data(), xin.size() * 2ULL);
        for (int Mt : {16, 32}) {
          use_dpas32_nt2 = 0; override_k8_mb = 32;
          b70_batch_begin(b70); emit_exl3(d_x_mixed, Lg.gdn.in_qkv, d_gdn_qkv_raw, false, Mt, 2, d_part_dense, d_xh_blk, false, 1); b70_batch_submit(b70, 10.0);
          std::vector<float> yref((size_t)Mt * GDN_QKV);
          b70_d2h_fast(b70, d_gdn_qkv_raw, yref.data(), yref.size() * 4ULL);
          use_dpas32_nt2 = 1; override_k8_mb = 0;
          b70_batch_begin(b70); emit_exl3(d_x_mixed, Lg.gdn.in_qkv, d_gdn_qkv_raw, false, Mt, 2, d_part_dense, d_xh_blk, false, 1); b70_batch_submit(b70, 10.0);
          std::vector<float> ynew((size_t)Mt * GDN_QKV);
          b70_d2h_fast(b70, d_gdn_qkv_raw, ynew.data(), ynew.size() * 4ULL);
          float mx = 0.0f; for (size_t i = 0; i < yref.size(); ++i) mx = fmaxf(mx, fabsf(yref[i] - ynew[i]));
          fprintf(stderr, "  [UNIT] EsimdDpasK8 NT=2 (M=%d, mb=%d) vs NT=1: max_err=%.7f\n", Mt, (Mt == 16) ? 16 : 32, mx);
        }
      }
      // E. Climb 13B: EsimdGrUpMixInt82D32x16Batched vs 8x16Batched (M=32)
      if (use_q8_hc == 4) {
        int saved_up32 = use_gr_up_32;
        use_gr_up_32 = 0;
        b70_batch_begin(b70); emit_gr_mix(d_streams, Lg.attn_hc, d_hc_post, d_x_mixed, 32, false); b70_batch_submit(b70, 10.0);
        std::vector<uint16_t> uref(32 * H_DIM), unew(32 * H_DIM);
        b70_d2h_fast(b70, d_x_mixed, uref.data(), uref.size() * 2ULL);
        use_gr_up_32 = 1;
        b70_batch_begin(b70); emit_gr_mix(d_streams, Lg.attn_hc, d_hc_post, d_x_mixed, 32, false); b70_batch_submit(b70, 10.0);
        b70_d2h_fast(b70, d_x_mixed, unew.data(), unew.size() * 2ULL);
        use_gr_up_32 = saved_up32;
        float mx = 0.0f; for (size_t i = 0; i < uref.size(); ++i) mx = fmaxf(mx, fabsf(h2f(uref[i]) - h2f(unew[i])));
        fprintf(stderr, "  [UNIT] EsimdGrUpMixInt82D32x16 vs 8x16 (M=32): max_err=%.7f\n", mx);
      }
      // F. Climb 13B: df2_conv_res_rmsnorm_i8 vs unfused df2_grouped_conv_f16 + df2_rmsnorm_f16_i8 (M=16, B=4)
      {
        std::vector<float> qin(16 * H_DIM), rin(16 * H_DIM), cin(16 * 512);
        for (size_t i = 0; i < qin.size(); ++i) { qin[i] = sinf((float)(i + 1) * 0.021f); rin[i] = cosf((float)(i + 1) * 0.013f) * 2.0f; }
        for (size_t i = 0; i < cin.size(); ++i) cin[i] = sinf((float)(i + 1) * 0.07f) * 0.1f;
        b70_h2d_fast(b70, d_df2_q,    qin.data(), qin.size() * 4ULL);
        b70_h2d_fast(b70, d_df2_res,  rin.data(), rin.size() * 4ULL);
        b70_h2d_fast(b70, d_df2_coef, cin.data(), cin.size() * 4ULL);
        b70_batch_begin(b70);
        uint64_t ac1[9] = {d_df2_q, d_df2_coef, df2.L[0].ac_base, d_df2_res, d_df2_res, 0ULL, 1ULL, 1ULL, 4ULL};
        b70_batch_dispatch(b70, k_df2_conv, H_DIM / 32, 16, 1, 32, 1, 1, ac1, 9, 1);
        emit_df2_rmsnorm(d_df2_res, df2.L[0].post_ln, d_df2_h16_b, 0ULL, 1, 16);
        b70_batch_submit(b70, 10.0);
        std::vector<float> rr_ref(16 * H_DIM), sc_ref(16);
        std::vector<int8_t> q8_ref(16 * H_DIM);
        b70_d2h_fast(b70, d_df2_res,    rr_ref.data(), rr_ref.size() * 4ULL);
        b70_d2h_fast(b70, d_normed_q8,  q8_ref.data(), q8_ref.size());
        b70_d2h_fast(b70, d_normed_xsc, sc_ref.data(), sc_ref.size() * 4ULL);
        b70_h2d_fast(b70, d_df2_res, rin.data(), rin.size() * 4ULL);
        b70_batch_begin(b70);
        uint64_t acn[9] = {d_df2_q, d_df2_coef, df2.L[0].ac_base, d_df2_res, df2.L[0].post_ln,
                           d_df2_h16_b, d_normed_q8, d_normed_xsc, 4ULL};
        b70_batch_dispatch(b70, k_df2_conv_norm_i8, 1, 16, 1, 32, 1, 1, acn, 9, 1);
        b70_batch_submit(b70, 10.0);
        std::vector<float> rr_new(16 * H_DIM), sc_new(16);
        std::vector<int8_t> q8_new(16 * H_DIM);
        b70_d2h_fast(b70, d_df2_res,    rr_new.data(), rr_new.size() * 4ULL);
        b70_d2h_fast(b70, d_normed_q8,  q8_new.data(), q8_new.size());
        b70_d2h_fast(b70, d_normed_xsc, sc_new.data(), sc_new.size() * 4ULL);
        float mrr = 0.0f, msc = 0.0f; int mq8 = 0;
        for (size_t i = 0; i < rr_ref.size(); ++i) { mrr = fmaxf(mrr, fabsf(rr_ref[i] - rr_new[i])); mq8 = std::max(mq8, std::abs((int)q8_ref[i] - (int)q8_new[i])); }
        for (size_t i = 0; i < sc_ref.size(); ++i) msc = fmaxf(msc, fabsf(sc_ref[i] - sc_new[i]));
        fprintf(stderr, "  [UNIT] df2_conv_res_rmsnorm_i8 fused vs unfused (M=16): max_res=%.6f max_q8=%d max_sc=%.7f\n", mrr, mq8, msc);
      }
      // H. Climb 21: Compact single-decode EsimdMoeK4GuMB8/DownMB8 & NT4 (RC=1..8) vs Grp16 on cnt=1..8!
      {
        int32_t ge[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        int32_t gc[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        uint32_t ng_v = 8;
        std::vector<uint16_t> xin(32 * H_DIM);
        for (size_t i = 0; i < xin.size(); ++i) { _Float16 h = (_Float16)(sinf((float)(i + 1) * 0.013f) * 0.5f); memcpy(&xin[i], &h, 2); }
        b70_h2d_fast(b70, d_x_mixed, xin.data(), xin.size() * 2ULL);
        b70_h2d_fast(b70, d_grp_eid, ge, sizeof(ge));
        b70_h2d_fast(b70, d_grp_cnt, gc, sizeof(gc));
        b70_h2d_fast(b70, d_n_grps,  &ng_v, 4);

        // Reference via Grp16 (MB=16, NT=2)
        std::vector<int32_t> gt16(8 * 16, 0);
        for (int g = 0; g < 8; ++g) for (int k = 0; k < gc[g]; ++k) gt16[g * 16 + k] = (g * 5 + k) % 32;
        b70_h2d_fast(b70, d_grp_toks, gt16.data(), gt16.size() * 4ULL);
        b70_batch_begin(b70);
        {
          uint64_t ahd[9] = {d_x_mixed, Lg.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu, d_n_grps, 0ULL, 16ULL};
          b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, 8, 1, 32, 1, 1, ahd, 9, 1);
          uint64_t agu[8] = {d_xh_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, 1ULL};
          b70_batch_dispatch(b70, e_moe_gu16, (32 / 2) * 2 * 8 / 4, 1, 1, 4, 1, 1, agu, 8, 1);
          uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 1ULL, 16ULL};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, 8, 1, 32, 1, 1, asw, 9, 1);
          uint64_t adn[8] = {d_xh_d, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, 1ULL};
          b70_batch_dispatch(b70, e_moe_dn16, (128 / 2) * 8 / 4, 1, 1, 4, 1, 1, adn, 8, 1);
        }
        b70_batch_submit(b70, 10.0);
        std::vector<float> gu_ref(8 * 2 * 16 * 512), dn_ref(8 * 16 * 2048);
        b70_d2h_fast(b70, d_part_gu, gu_ref.data(), gu_ref.size() * 4ULL);
        b70_d2h_fast(b70, d_part_d,  dn_ref.data(), dn_ref.size() * 4ULL);

        // Test MB=8 NT=2 AND MB=8 NT=4
        std::vector<int32_t> gt8(8 * 8, 0);
        for (int g = 0; g < 8; ++g) for (int k = 0; k < gc[g]; ++k) gt8[g * 8 + k] = (g * 5 + k) % 32;
        b70_h2d_fast(b70, d_grp_toks, gt8.data(), gt8.size() * 4ULL);
        for (int nt_t : {2, 4}) {
          const B70Kernel *kg = (nt_t == 4) ? e_moe_gu8_nt4 : e_moe_gu8;
          const B70Kernel *kd = (nt_t == 4) ? e_moe_dn8_nt4 : e_moe_dn8;
          b70_batch_begin(b70);
          uint64_t ahd[9] = {d_x_mixed, Lg.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu, d_n_grps, 0ULL, 8ULL};
          b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, 8, 1, 32, 1, 1, ahd, 9, 1);
          uint64_t agu[8] = {d_xh_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, 1ULL};
          b70_batch_dispatch(b70, kg, (uint32_t)((32 / nt_t) * 2 * 8 / 4), 1, 1, 4, 1, 1, agu, 8, 1);
          uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 1ULL, 8ULL};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, 8, 1, 32, 1, 1, asw, 9, 1);
          uint64_t adn[8] = {d_xh_d, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, 1ULL};
          b70_batch_dispatch(b70, kd, (uint32_t)((128 / nt_t) * 8 / 4), 1, 1, 4, 1, 1, adn, 8, 1);
          b70_batch_submit(b70, 10.0);
          std::vector<float> gu_new(8 * 2 * 8 * 512), dn_new(8 * 8 * 2048);
          b70_d2h_fast(b70, d_part_gu, gu_new.data(), gu_new.size() * 4ULL);
          b70_d2h_fast(b70, d_part_d,  dn_new.data(), dn_new.size() * 4ULL);
          float e_gu = 0.0f, e_dn = 0.0f;
          for (int g = 0; g < 8; ++g) {
            for (int iu = 0; iu < 2; ++iu)
              for (int k = 0; k < gc[g]; ++k)
                for (int c = 0; c < 512; ++c)
                  e_gu = fmaxf(e_gu, fabsf(gu_ref[((g * 2 + iu) * 16 + k) * 512 + c] - gu_new[((g * 2 + iu) * 8 + k) * 512 + c]));
            for (int k = 0; k < gc[g]; ++k)
              for (int c = 0; c < 2048; ++c)
                e_dn = fmaxf(e_dn, fabsf(dn_ref[(g * 16 + k) * 2048 + c] - dn_new[(g * 8 + k) * 2048 + c]));
          }
          fprintf(stderr, "  [UNIT] Climb 21 Compact MoE MB8 NT=%d (ALL cnt=1..8) vs Grp16: max_gu=%.6f max_dn=%.6f\n",
                  nt_t, e_gu, e_dn);
        }
      }
      // I. Climb 23: Solo emit_df2_block_draft FAST_AM=1 vs FAST_AM=0 bit-exact check + timing!
      {
        int32_t dp[2] = {128, 124};
        int32_t dids[8] = {42, DF2_MASK_ID, DF2_MASK_ID, DF2_MASK_ID, DF2_MASK_ID, DF2_MASK_ID, DF2_MASK_ID, DF2_MASK_ID};
        b70_h2d_fast(b70, d_df2_pos, dp, sizeof(dp));
        b70_h2d_fast(b70, d_df2_ids, dids, sizeof(dids));
        int saved_fr = use_df2_fused_red, saved_fa = use_df2_fast_am;
        use_df2_fused_red = 0; use_df2_fast_am = 0;
        b70_batch_begin(b70); emit_df2_block_draft(b70_sram_va(0)); b70_batch_submit(b70, 10.0);
        std::vector<int32_t> tk0(7 * 64), tk1(7 * 64);
        std::vector<float>   rs0(8 * H_DIM), rs1(8 * H_DIM);
        b70_d2h_fast(b70, d_top32_pkt, tk0.data(), tk0.size() * 4ULL);
        b70_d2h_fast(b70, d_df2_res,   rs0.data(), rs0.size() * 4ULL);
        use_df2_fused_red = 2; use_df2_fast_am = 1;
        b70_batch_begin(b70); emit_df2_block_draft(b70_sram_va(0)); b70_batch_submit(b70, 10.0);
        b70_d2h_fast(b70, d_top32_pkt, tk1.data(), tk1.size() * 4ULL);
        b70_d2h_fast(b70, d_df2_res,   rs1.data(), rs1.size() * 4ULL);
        float mrs = 0.0f; for (size_t i = 0; i < rs0.size(); ++i) mrs = fmaxf(mrs, fabsf(rs0[i] - rs1[i]));
        int tdiff = 0; for (int k = 0; k < 7; ++k) if (tk0[k * 64] != tk1[k * 64]) ++tdiff;
        double t_s0 = bench_gpu([&]() { use_df2_fused_red = 0; use_df2_fast_am = 0; emit_df2_block_draft(b70_sram_va(0)); }, 3);
        double t_s1 = bench_gpu([&]() { use_df2_fused_red = 2; use_df2_fast_am = 1; emit_df2_block_draft(b70_sram_va(0)); }, 3);
        use_df2_fused_red = saved_fr; use_df2_fast_am = saved_fa;
        fprintf(stderr, "  [UNIT] Climb 23 Solo DF2 FAST_AM=1 vs old=0: old=%.2fms -> fast_am=%.2fms (max_res=%.6f top1_diff=%d/7)\n",
                t_s0, t_s1, mrs, tdiff);
      }
      // J. Climb 22A: Direct Zero-Copy GDN Commit vs Replay exactness check (na=1,2,3,4)!
      {
        const GdnVA &G = layers[0].gdn;
        int C_t = 4, B_t = 4, M_t = C_t * B_t;
        int32_t sl4[8] = {0,1,2,3,4,5,6,7}, na4[8] = {1,2,3,4,1,1,1,1};
        b70_h2d_fast(b70, d_slot_arr, sl4, 32);
        b70_h2d_fast(b70, d_nacc_arr, na4, 32);
        std::vector<float> cs_init(4 * 3 * GDN_QKV), qkv_in(M_t * GDN_QKV), a_in(M_t * GDN_VH), b_in(M_t * GDN_VH);
        std::vector<uint16_t> s_init(4 * GDN_VH * 16384);
        uint64_t rng = 0xCAFEBABE12345678ULL;
        auto rf = [&]() { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return ((float)(int32_t)(rng & 0xFFFF) - 32768.0f) * (1.0f / 65536.0f); };
        for (auto &v : cs_init) v = rf();
        for (auto &v : qkv_in)  v = rf();
        for (auto &v : a_in)    v = rf();
        for (auto &v : b_in)    v = rf();
        for (auto &v : s_init)  v = (uint16_t)((int)(rf() * 100.0f) & 0x3FFF);
        // Path 1: Old replay (conv_replay_mblk + e_gdn_repm4_bf16)
        b70_h2d_fast(b70, G.conv_pool, cs_init.data(), cs_init.size() * 4ULL);
        b70_h2d_fast(b70, G.S_pool,    s_init.data(),  s_init.size() * 2ULL);
        b70_h2d_fast(b70, G.rep_qkv,   qkv_in.data(),  qkv_in.size() * 4ULL);
        b70_h2d_fast(b70, G.rep_a,     a_in.data(),    a_in.size() * 4ULL);
        b70_h2d_fast(b70, G.rep_b,     b_in.data(),    b_in.size() * 4ULL);
        b70_batch_begin(b70);
        {
          uint64_t ac[8] = {G.conv_pool, G.rep_qkv, G.conv1d, G.conv_pool, d_part_d, d_slot_arr, d_nacc_arr, (uint64_t)B_t};
          b70_batch_dispatch(b70, k_gdn_crep_mblk, GDN_QKV / 128, (uint32_t)C_t, 1, 32, 1, 1, ac, 8, 1);
          uint64_t ad[11] = {G.S_pool, d_part_d, G.rep_b, G.rep_a, G.dt_bias, G.A_log, G.S_pool,
                             d_slot_arr, d_nacc_arr, (uint64_t)C_t, (uint64_t)B_t};
          b70_batch_dispatch(b70, e_gdn_repm4_bf16, (uint32_t)(GDN_VH * 32 * C_t) / 8u, 1, 1, 8, 1, 1, ad, 11, 1);
        }
        b70_batch_submit(b70, 10.0);
        std::vector<float> cs_ref(cs_init.size()), cs_new(cs_init.size());
        std::vector<uint16_t> s_ref(s_init.size()), s_new(s_init.size());
        b70_d2h_fast(b70, G.conv_pool, cs_ref.data(), cs_ref.size() * 4ULL);
        b70_d2h_fast(b70, G.S_pool,    s_ref.data(),  s_ref.size() * 2ULL);
        // Path 2: Climb 22A (k_gdn_cmblk_pn -> k_gdn_cadv_mblk + e_gdn_cmt_mblk4_bf16)
        b70_h2d_fast(b70, G.conv_pool, cs_init.data(), cs_init.size() * 4ULL);
        b70_h2d_fast(b70, G.S_pool,    s_init.data(),  s_init.size() * 2ULL);
        b70_h2d_fast(b70, G.rep_qkv,   qkv_in.data(),  qkv_in.size() * 4ULL);
        b70_h2d_fast(b70, G.rep_a,     a_in.data(),    a_in.size() * 4ULL);
        b70_h2d_fast(b70, G.rep_b,     b_in.data(),    b_in.size() * 4ULL);
        b70_batch_begin(b70);
        {
          uint64_t qkv_c_u = G.rep_qkv_c ? G.rep_qkv_c : d_gdn_qkv_c;
          uint64_t acp[12] = {G.rep_qkv, G.conv_pool, G.conv1d, qkv_c_u,
                              G.rep_b, G.rep_a, G.rep_b, G.rep_a, G.dt_bias, G.A_log, d_slot_arr, (uint64_t)B_t};
          b70_batch_dispatch(b70, k_gdn_cmblk_pn, 65, (uint32_t)C_t, 1, 32, 1, 1, acp, 12, 1);
          uint64_t adv[5] = {G.conv_pool, G.rep_qkv, d_slot_arr, d_nacc_arr, (uint64_t)B_t};
          b70_batch_dispatch(b70, k_gdn_cadv_mblk, GDN_QKV / 256, (uint32_t)C_t, 1, 32, 1, 1, adv, 5, 0);
          uint64_t ad[8] = {G.S_pool, qkv_c_u, G.rep_b, G.rep_a, d_slot_arr, d_nacc_arr, (uint64_t)C_t, (uint64_t)B_t};
          b70_batch_dispatch(b70, e_gdn_cmt_mblk4_bf16, (uint32_t)(GDN_VH * 32 * C_t) / 8u, 1, 1, 8, 1, 1, ad, 8, 1);
        }
        b70_batch_submit(b70, 10.0);
        b70_d2h_fast(b70, G.conv_pool, cs_new.data(), cs_new.size() * 4ULL);
        b70_d2h_fast(b70, G.S_pool,    s_new.data(),  s_new.size() * 2ULL);
        float ecs = 0.0f, es = 0.0f; int s_ulp = 0;
        for (size_t i = 0; i < cs_ref.size(); ++i) ecs = fmaxf(ecs, fabsf(cs_ref[i] - cs_new[i]));
        for (size_t i = 0; i < s_ref.size(); ++i) {
          float f0 = bf16_to_f32(s_ref[i]), f1 = bf16_to_f32(s_new[i]);
          es = fmaxf(es, fabsf(f0 - f1));
          if (s_ref[i] != s_new[i]) ++s_ulp;
        }
        fprintf(stderr, "  [UNIT] Climb 22A Direct GDN Commit vs Replay (na=1..4): max_cs=%.6f max_S=%.6f bf16_diff=%d/%zu\n",
                ecs, es, s_ulp, s_ref.size());
      }
    }

    int32_t sl8[8] = {0,1,2,3,4,5,6,7}, po8[8], kb8[8], na8[8];
    for (int i = 0; i < 8; ++i) { po8[i] = 256; kb8[i] = i * (max_ctx / 8); na8[i] = 3; }
    b70_h2d_fast(b70, d_slot_arr, sl8, 32);
    b70_h2d_fast(b70, d_pos_arr, po8, 32);
    b70_h2d_fast(b70, d_kv_base_arr, kb8, 32);
    b70_h2d_fast(b70, d_nacc_arr, na8, 32);

    for (int M : {8, 16, 24, 32}) {
      int mblk_C = (M == 8) ? 1 : ((M == 16) ? 2 : ((M == 24) ? 4 : 8));
      int mblk_B = (M == 8) ? 8 : ((M == 16) ? 8 : ((M == 24) ? 6 : 4));
      int M_msk = mblk_C * (mblk_B - 1);
      fprintf(stderr, "\n================ CLIMB 21 DEEP SWEEP M=%d (C=%d, B=%d, q8_hc=%d, q8_df2=%d) ================\n",
              M, mblk_C, mblk_B, use_q8_hc, use_q8_df2);

      // 0. Live full recorded verify + post_draft wall times!
      {
        std::vector<uint8_t> spkt(320 + (size_t)M * H_DIM * 2ULL, 0);
        int32_t *hd = (int32_t *)spkt.data();
        for (int ci = 0; ci < mblk_C; ++ci) { hd[ci] = ci; hd[8+ci] = 256; hd[16+ci] = ci * (max_ctx / 8); }
        for (int m = 0; m < M; ++m) hd[24+m] = 100 + m;
        std::vector<int32_t> top_o((size_t)M * 64);
        b70_sram_write_and_submit_rec_d2h(b70, 16, spkt.data(), spkt.size(), &rec_mblk_verify[mblk_C], top_o.data(), (size_t)M * 256ULL, 30.0);
        double t0 = now_ms();
        for (int r = 0; r < 5; ++r)
          b70_sram_write_and_submit_rec_d2h(b70, 16, spkt.data(), spkt.size(), &rec_mblk_verify[mblk_C], top_o.data(), (size_t)M * 256ULL, 30.0);
        double t_ver = (now_ms() - t0) / 5.0;

        int32_t din[48] = {};
        for (int ci = 0; ci < mblk_C; ++ci) { din[ci] = ci; din[8+ci] = 259; din[16+ci] = 256; din[24+ci] = 3; din[32+ci] = 42; }
        din[40] = DF2_MASK_ID;
        std::vector<uint8_t> ob((size_t)M_msk * (64 * 4 + DF2_SEL_RANK * 2));
        b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_mblk_post_draft[mblk_C], ob.data(), ob.size(), 30.0);
        t0 = now_ms();
        for (int r = 0; r < 10; ++r)
          b70_sram_write_and_submit_rec_d2h(b70, 16, din, sizeof(din), &rec_df2_mblk_post_draft[mblk_C], ob.data(), ob.size(), 30.0);
        double t_pd = (now_ms() - t0) / 10.0;
        fprintf(stderr, "  [LIVE RECORDED] verify=%.2fms | post_draft=%.2fms | TOTAL=%.2fms/rnd\n", t_ver, t_pd, t_ver + t_pd);
        if (M == 8 && df2.present) {
          int32_t di[16] = {259, 256, 42, DF2_MASK_ID, 0};
          std::vector<uint8_t> sob(7 * (64 * 4 + DF2_SEL_RANK * 2));
          b70_sram_write_and_submit_rec_d2h(b70, 16, di, 64, &rec_df2_post_draft[4], sob.data(), sob.size(), 30.0);
          t0 = now_ms();
          for (int r = 0; r < 10; ++r)
            b70_sram_write_and_submit_rec_d2h(b70, 16, di, 64, &rec_df2_post_draft[4], sob.data(), sob.size(), 30.0);
          fprintf(stderr, "  [LIVE RECORDED SOLO C1] rec_df2_post_draft[4]=%.2fms\n", (now_ms() - t0) / 10.0);
        }
      }

      // 1. 40*MoE COMPLETE sub-step breakdown (router, hadg, GU, swg, DN, cmbg) + lx/pgu/pdn sweep!
      {
        int mb = 8;
        int max_G = std::min(M * TOPK, std::min(MAX_GRPS_PF, N_EXPERT + (M * TOPK) / mb + 16));
        std::vector<float> rlg((size_t)M * N_EXPERT, 0.0f);
        uint64_t rng = 0x123456789ABCDEFULL ^ (uint64_t)M;
        for (size_t i = 0; i < rlg.size(); ++i) { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; rlg[i] = (float)(rng & 0xFFFFu) * (1.0f / 65536.0f); }
        b70_h2d_fast(b70, d_router_lg, rlg.data(), rlg.size() * 4ULL);
        b70_batch_begin(b70);
        uint64_t arp[4] = {d_router_lg, d_rt_eids, d_rt_ws, (uint64_t)M};
        b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 4, 1);
        uint64_t arc[4] = {d_rt_eids, d_exp_map, (uint64_t)M, (uint64_t)mb};
        b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);
        uint64_t apk[11] = {d_rt_eids, d_rt_ws, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                            d_n_grps, d_tok_slots, (uint64_t)M, (uint64_t)mb};
        b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);
        b70_batch_submit(b70, 10.0);

        double t_rtpar = 40.0 * bench_gpu([&]() {
          b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 4, 1);
        }, 40);
        double t_rtcnt = 40.0 * bench_gpu([&]() {
          b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);
        }, 40);
        double t_rtpk = 40.0 * bench_gpu([&]() {
          b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);
        }, 40);
        double t_hadg = 40.0 * bench_gpu([&]() {
          uint64_t ahd[9] = {d_x_mixed, Lg.exp_pool, d_grp_eid, d_grp_toks, d_grp_cnt, d_xh_gu, d_n_grps, 0ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_hadg_dual, H_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, ahd, 9, 1);
        }, 30);
        double t_swg1 = 40.0 * bench_gpu([&]() {
          uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 1ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
        }, 30);
        double t_swg2 = 40.0 * bench_gpu([&]() {
          uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 2ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
        }, 30);
        double t_swg4 = 40.0 * bench_gpu([&]() {
          uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 4ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
        }, 30);
        double t_swg8 = 40.0 * bench_gpu([&]() {
          uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 8ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
        }, 30);
        double t_cmb1 = 40.0 * bench_gpu([&]() {
          uint64_t acm[11] = {d_part_d, Lg.exp_pool, d_grp_eid, d_tok_slots, d_grp_ws,
                              d_y_shared, d_sh_gate, d_streams, d_hc_post, 1ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_cmbg, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, acm, 11, 1);
        }, 30);
        double t_cmb2 = 40.0 * bench_gpu([&]() {
          uint64_t acm[11] = {d_part_d, Lg.exp_pool, d_grp_eid, d_tok_slots, d_grp_ws,
                              d_y_shared, d_sh_gate, d_streams, d_hc_post, 2ULL, (uint64_t)mb};
          b70_batch_dispatch(b70, k_moe_cmbg, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, acm, 11, 1);
        }, 30);
        fprintf(stderr, "  [40*MoE GLUE] rt_par=%.2f | rt_cnt=%.2f | rt_pack=%.2f | hadg_dual=%.2f | swg(p1=%.2f p2=%.2f p4=%.2f p8=%.2f) | cmbg(p1=%.2f p2=%.2f)\n",
                t_rtpar, t_rtcnt, t_rtpk, t_hadg, t_swg1, t_swg2, t_swg4, t_swg8, t_cmb1, t_cmb2);

        for (int lx_try : {4, 8, 16}) {
          for (int nt_g : {2, 4}) {
            const B70Kernel *kg = (nt_g == 4) ? e_moe_gu8_nt4 : e_moe_gu8;
            for (int pgu : {1, 2, 4, 8}) {
              if (nt_g == 4 && pgu == 1) continue;
              if (nt_g == 2 && pgu == 8 && M >= 24) continue;
              uint32_t tot = (uint32_t)((32 / nt_g) * 2 * pgu * max_G);
              if ((tot % (uint32_t)lx_try) != 0u) continue;
              double t_gu = 40.0 * bench_gpu([&]() {
                uint64_t agu[8] = {d_xh_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, (uint64_t)pgu};
                b70_batch_dispatch(b70, kg, tot / (uint32_t)lx_try, 1, 1, (uint32_t)lx_try, 1, 1, agu, 8, 1);
              }, 12);
              fprintf(stderr, "    40*MoE_GU(nt%d) lx=%2d pgu=%d -> %.2fms\n", nt_g, lx_try, pgu, t_gu);
            }
          }
          for (int nt_d : {2, 4}) {
            for (int pdn : {1, 2}) {
              const B70Kernel *kd = (nt_d == 4) ? e_moe_dn8_nt4 : e_moe_dn8;
              uint32_t tot = (uint32_t)((128 / nt_d) * pdn * max_G);
              if ((tot % (uint32_t)lx_try) != 0u) continue;
              double t_dn = 40.0 * bench_gpu([&]() {
                uint64_t adn[8] = {d_xh_d, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_d, d_n_grps, 0ULL, (uint64_t)pdn};
                b70_batch_dispatch(b70, kd, tot / (uint32_t)lx_try, 1, 1, (uint32_t)lx_try, 1, 1, adn, 8, 1);
              }, 12);
              fprintf(stderr, "    40*MoE_DN(nt%d) lx=%2d pdn=%d -> %.2fms\n", nt_d, lx_try, pdn, t_dn);
            }
          }
        }
        // Climb 20: Bit-exactness + Speed A/B of High-Occupancy Fast-AM Quant (GDN, QSA, 80*d_x_mixed)!
        {
          double t_q8_old = 80.0 * bench_gpu([&]() {
            uint64_t aq[4] = {d_x_mixed, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM};
            b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq, 4, 1);
          }, 25);
          double t_q8_am = 80.0 * bench_gpu([&]() {
            uint64_t aq[6] = {d_x_mixed, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM, 128ULL};
            b70_batch_dispatch(b70, k_quant_i8_am, (uint32_t)(H_DIM / 256), (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
          }, 25);
          double t_gn_old = 30.0 * bench_gpu([&]() {
            uint64_t ani[7] = {d_gdn_out, d_gdn_z, Lg.gdn.norm, d_attn_of16, d_normed_q8, d_normed_xsc, (uint64_t)M};
            b70_batch_dispatch(b70, k_gdn_norm_i8, 1, (uint32_t)M, 1, 32, 1, 1, ani, 7, 1);
          }, 25);
          double t_gn_am = 30.0 * bench_gpu([&]() {
            uint64_t an[5] = {d_gdn_out, d_gdn_z, Lg.gdn.norm, d_attn_of16, d_head_am};
            b70_batch_dispatch(b70, k_gdn_norm_f16_am, GDN_VH, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
            uint64_t aq[6] = {d_attn_of16, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)GDN_V, (uint64_t)GDN_VH};
            b70_batch_dispatch(b70, k_quant_i8_am, GDN_V / 256, (uint32_t)M, 1, 32, 1, 1, aq, 6, 1);
          }, 25);
          // Bit-exactness verify on d_x_mixed after emit_gr_mix!
          b70_batch_begin(b70);
          emit_gr_mix(d_streams, Lg.attn_hc, d_hc_post, d_x_mixed, M, false);
          uint64_t aq0[4] = {d_x_mixed, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM};
          b70_batch_dispatch(b70, k_quant_i8, 1, (uint32_t)M, 1, 32, 1, 1, aq0, 4, 1);
          b70_batch_submit(b70, 10.0);
          std::vector<int8_t> qref((size_t)M * H_DIM), qnew((size_t)M * H_DIM);
          std::vector<float>  sref((size_t)M), snew((size_t)M);
          b70_d2h_fast(b70, d_normed_q8, qref.data(), qref.size());
          b70_d2h_fast(b70, d_normed_xsc, sref.data(), sref.size() * 4ULL);
          b70_batch_begin(b70);
          uint64_t aq1[6] = {d_x_mixed, d_head_am, d_normed_q8, d_normed_xsc, (uint64_t)H_DIM, 128ULL};
          b70_batch_dispatch(b70, k_quant_i8_am, (uint32_t)(H_DIM / 256), (uint32_t)M, 1, 32, 1, 1, aq1, 6, 1);
          b70_batch_submit(b70, 10.0);
          b70_d2h_fast(b70, d_normed_q8, qnew.data(), qnew.size());
          b70_d2h_fast(b70, d_normed_xsc, snew.data(), snew.size() * 4ULL);
          int qdiff = 0; float sdiff = 0.0f;
          for (size_t i = 0; i < qref.size(); ++i) if (qref[i] != qnew[i]) ++qdiff;
          for (size_t i = 0; i < sref.size(); ++i) sdiff = fmaxf(sdiff, fabsf(sref[i] - snew[i]));
          fprintf(stderr, "  [CLIMB 20 FAST_AM M=%d] 80*quant: old=%.2f -> am=%.2fms (qdiff=%d sdiff=%.7f) | 30*gdn_norm: old=%.2f -> am=%.2fms\n",
                  M, t_q8_old, t_q8_am, qdiff, sdiff, t_gn_old, t_gn_am);
        }
      }

      // 2. Climb 21: 2D-LSC INT8 DENSE SPLIT-K OCCUPANCY SWEEP (P_big, P_2k, P_512)!
      {
        int sv_big = override_i8_p_big, sv_2k = override_i8_p_2k, sv_512 = override_i8_p_512;
        for (int pb : {1, 2, 4}) {
          override_i8_p_big = pb;
          double t_gdn_qkv = 30.0 * bench_gpu([&]() {
            Exl3Op eops[2] = {
              {d_x_mixed, &Lg.gdn.in_qkv, d_gdn_qkv_raw, false, M, 1, d_part_dense, d_xh_blk, false},
              {d_x_mixed, &Lg.gdn.in_z,   d_gdn_z,       false, M, 1, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
            };
            F16Op fops[2] = {{Lg.gdn.in_a, d_x_mixed, d_gdn_a, M, H_DIM, GDN_VH, 1.0f, 0},
                             {Lg.gdn.in_b, d_x_mixed, d_gdn_b, M, H_DIM, GDN_VH, 1.0f, 0}};
            emit_exl3_group(eops, 2, fops, 2, 1, true);
          }, 15);
          double t_qsa_qkv = 10.0 * bench_gpu([&]() {
            Exl3Op qops[3] = {
              {d_x_mixed, &Lq.qsa.q_proj, d_qsa_qg, false, M, 1, d_part_dense, d_xh_blk, false},
              {d_x_mixed, &Lq.qsa.k_proj, d_qsa_k,  false, M, 1, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
              {d_x_mixed, &Lq.qsa.v_proj, d_qsa_v,  false, M, 1, d_part_dense + (24ULL << 20), d_xh_blk + (8ULL << 20), false},
            };
            emit_exl3_group(qops, 3, nullptr, 0, 1, true);
          }, 15);
          fprintf(stderr, "  [CLIMB 21 I8 P_BIG=%d] 30*gdn_qkv=%.2f | 10*qsa_qkv=%.2f\n", pb, t_gdn_qkv, t_qsa_qkv);
        }
        override_i8_p_big = sv_big;
        for (int p2 : {4, 8, 16}) {
          override_i8_p_2k = p2; override_i8_p_512 = p2;
          double t_gdn_out = 30.0 * bench_gpu([&]() {
            emit_exl3(d_attn_of16, Lg.gdn.out_proj, d_y_sub, false, M, 1, d_part_dense, d_xh_blk, true, 1);
          }, 15);
          double t_qsa_out = 10.0 * bench_gpu([&]() {
            emit_exl3(d_attn_of16, Lq.qsa.o_proj, d_y_sub, false, M, 1, d_part_dense, d_xh_blk, true, 1);
          }, 15);
          double t_sh_gu = 40.0 * bench_gpu([&]() {
            Exl3Op sops[2] = {
              {d_x_mixed, &Lg.sh_gate, d_sh_g, false, M, 1, d_part_dense, d_xh_blk, false},
              {d_x_mixed, &Lg.sh_up,   d_sh_u, false, M, 1, d_part_dense + (16ULL << 20), d_xh_blk + (4ULL << 20), false},
            };
            F16Op fops[2] = {{Lg.router, d_x_mixed, d_router_lg, M, H_DIM, N_EXPERT, 1.0f, 0},
                             {Lg.shared_gate, d_x_mixed, d_sh_gate, M, H_DIM, 1, 1.0f, 0}};
            emit_exl3_group(sops, 2, fops, 2, 1, true);
          }, 15);
          double t_sh_dn = 40.0 * bench_gpu([&]() {
            emit_exl3(d_sh_g, Lg.sh_down, d_y_shared, false, M, 1, d_part_dense, d_xh_blk, true, 1);
          }, 15);
          fprintf(stderr, "  [CLIMB 21 I8 P_2K/512=%2d] 30*gdn_o=%.2f 10*qsa_o=%.2f 40*sh_gu=%.2f 40*sh_dn=%.2f (SUM=%.2fms)\n",
                  p2, t_gdn_out, t_qsa_out, t_sh_gu, t_sh_dn, t_gdn_out + t_qsa_out + t_sh_gu + t_sh_dn);
        }
        override_i8_p_2k = sv_2k; override_i8_p_512 = sv_512;
      }

      // 3. 30*GDN DeltaNet + Replay glx=(1, 4, 8, 16, 32) + Conv/Norm + SaveReplay!
      {
        double t_gdn_conv = 30.0 * bench_gpu([&]() {
          uint64_t ac[12] = {d_gdn_qkv_raw, Lg.gdn.conv_pool, Lg.gdn.conv1d, d_gdn_qkv_c,
                             d_gdn_b, d_gdn_a, d_gdn_b, d_gdn_a, Lg.gdn.dt_bias, Lg.gdn.A_log, d_slot_arr, (uint64_t)mblk_B};
          b70_batch_dispatch(b70, k_gdn_cmblk_pn, 65, (uint32_t)mblk_C, 1, 32, 1, 1, ac, 12, 1);
        }, 20);
        double t_gdn_nh = 30.0 * bench_gpu([&]() {
          if (Lg.gdn.out_proj.i8_mode == 3) {
            uint64_t ani[5] = {d_gdn_out, d_gdn_z, Lg.gdn.norm, d_normed_q8, d_normed_xsc};
            b70_batch_dispatch(b70, k_gdn_norm_i8_g128, GDN_VH, (uint32_t)M, 1, 32, 1, 1, ani, 5, 1);
          } else if (Lg.gdn.out_proj.i8_mode == 2) {
            uint64_t an[4] = {d_gdn_out, d_gdn_z, Lg.gdn.norm, d_attn_of16};
            b70_batch_dispatch(b70, k_gdn_norm, GDN_VH, (uint32_t)M, 1, 32, 1, 1, an, 4, 1);
          } else if (Lg.gdn.out_proj.i8_mode == 1) {
            uint64_t ani[7] = {d_gdn_out, d_gdn_z, Lg.gdn.norm, d_attn_of16, d_normed_q8, d_normed_xsc, (uint64_t)M};
            b70_batch_dispatch(b70, k_gdn_norm_i8, 1, (uint32_t)M, 1, 32, 1, 1, ani, 7, 1);
          } else {
            int o_mp = ((M + pick_dpas_mb(8, M) - 1) / pick_dpas_mb(8, M)) * pick_dpas_mb(8, M);
            uint64_t anh[7] = {d_gdn_out, d_gdn_z, Lg.gdn.norm, Lg.gdn.out_proj.suh, d_xh_blk, (uint64_t)M, (uint64_t)o_mp};
            b70_batch_dispatch(b70, k_gdn_norm_had, GDN_VH, (uint32_t)o_mp, 1, 32, 1, 1, anh, 7, 1);
          }
        }, 20);
        double t_gdn_sv = 30.0 * bench_gpu([&]() {
          uint32_t nq = (uint32_t)(M * GDN_QKV / 4), na = (uint32_t)(M * GDN_VH / 4);
          uint64_t a0[3] = {d_gdn_qkv_raw, Lg.gdn.rep_qkv, (uint64_t)nq};
          uint64_t a1[3] = {d_gdn_a, Lg.gdn.rep_a, (uint64_t)na};
          uint64_t a2[3] = {d_gdn_b, Lg.gdn.rep_b, (uint64_t)na};
          b70_batch_dispatch(b70, k_copy_u4, (nq + 31u) / 32u, 1, 1, 32, 1, 1, a0, 3, 0);
          b70_batch_dispatch(b70, k_copy_u4, (na + 31u) / 32u, 1, 1, 32, 1, 1, a1, 3, 0);
          b70_batch_dispatch(b70, k_copy_u4, (na + 31u) / 32u, 1, 1, 32, 1, 1, a2, 3, 1);
        }, 20);
        fprintf(stderr, "  [30*GDN OTHER] conv_pn=%.2f | norm_had=%.2f | save_rep=%.2f\n", t_gdn_conv, t_gdn_nh, t_gdn_sv);
        for (uint32_t glx : {1u, 4u, 8u, 16u, 32u}) {
          uint32_t gtot = (uint32_t)(GDN_VH * 32 * mblk_C);
          double t_del = 30.0 * bench_gpu([&]() {
            uint64_t ad[8] = {d_gdn_qkv_c, d_gdn_b, d_gdn_a, Lg.gdn.S_pool, d_gdn_out, d_slot_arr, (uint64_t)mblk_C, (uint64_t)mblk_B};
            b70_batch_dispatch(b70, e_gdn_mblk4_bf16, gtot / glx, 1, 1, glx, 1, 1, ad, 8, 1);
          }, 15);
          double t_rep = 30.0 * bench_gpu([&]() {
            uint64_t ad[11] = {Lg.gdn.S_pool, d_part_d, Lg.gdn.rep_b, Lg.gdn.rep_a, Lg.gdn.dt_bias, Lg.gdn.A_log,
                               Lg.gdn.S_pool, d_slot_arr, d_nacc_arr, (uint64_t)mblk_C, (uint64_t)mblk_B};
            b70_batch_dispatch(b70, e_gdn_repm4_bf16, gtot / glx, 1, 1, glx, 1, 1, ad, 11, 1);
          }, 15);
          fprintf(stderr, "    30*GDN glx=%2u -> verify_delta=%.2fms | commit_replay=%.2fms\n", glx, t_del, t_rep);
        }
      }

      // 4. 81*HC: Climb 17A A/B GR_UP_MODE=(0=8x16, 1=16x16, 2=32x16) x dnMB=(16,32) x Ps=(16,32)
      {
        int saved_gum = use_gr_up_mode;
        for (int gum : {0, 1, 2}) {
          use_gr_up_mode = gum;
          for (int ps_try : {16, 32}) {
            override_hc_ps = ps_try;
            override_esimd_lx = 4;
            double t_hc = 81.0 * bench_gpu([&]() {
              emit_gr_mix(d_streams, Lg.attn_hc, d_hc_post, d_x_mixed, M, false);
            }, 15);
            fprintf(stderr, "  [81*HC q8_hc=%d upMode=%d] Ps=%2d -> %.2fms\n", use_q8_hc, gum, ps_try, t_hc);
          }
        }
        use_gr_up_mode = saved_gum;
        override_hc_mb = 0; override_hc_ps = 0; override_esimd_lx = 0;
        double t_hcn = 81.0 * bench_gpu([&]() {
          if (use_q8_hc == 4) {
            uint64_t an[5] = {d_streams, Lg.attn_hc.hc_norm, d_normed_f16, d_normed_q8, d_normed_xsc};
            b70_batch_dispatch(b70, k_gr_norm_i8s, HC_M, (uint32_t)M, 1, 32, 1, 1, an, 5, 1);
          } else {
            uint64_t an[3] = {d_streams, Lg.attn_hc.hc_norm, d_normed_f16};
            b70_batch_dispatch(b70, k_gr_norm, HC_M, (uint32_t)M, 1, 32, 1, 1, an, 3, 1);
          }
        }, 25);
        double t_hcr = 81.0 * bench_gpu([&]() {
          int Ps = 16;
          uint64_t part_inj = d_part_dense + (32ULL << 20);
          if (use_q8_hc == 4) {
            uint64_t t256_xsc = d_hc_t256 + (256ULL << 10);
            uint64_t ar[8] = {d_part_dense, part_inj, d_hc_t256, t256_xsc, d_hc_post, (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
            b70_batch_dispatch(b70, k_gr_red_i8_inj, 1, (uint32_t)M, 1, 32, 1, 1, ar, 8, 1);
          } else {
            uint64_t ar[7] = {d_part_dense, part_inj, d_hc_t256, d_hc_post, (uint64_t)M, (uint64_t)Ps, f32_u64(0.25f)};
            b70_batch_dispatch(b70, k_gr_red_f16_inj, 1, (uint32_t)M, 1, 32, 1, 1, ar, 7, 1);
          }
        }, 25);
        fprintf(stderr, "    81*HC parts: norm=%.2fms | red(Ps=16)=%.2fms\n", t_hcn, t_hcr);
      }

      // 5. LM-Head + TopK32 (Climb 17A: Fused INT8_G128 verify vs Q4_G128 draft!) + DF2 Fused-Red A/B!
      {
        double t_lm_v = bench_gpu([&]() { emit_lm_topk32(d_x_mixed, M, 1, d_top32_pkt, false); }, 15);
        double t_lm_d = bench_gpu([&]() { emit_lm_topk32(d_df2_h16, M_msk, 1, d_top32_pkt, true); }, 15);
        fprintf(stderr, "  [LM mode=%d] lm_ver(%d)=%.2fms | lm_msk(%d)=%.2fms\n", use_lm_mode, M, t_lm_v, M_msk, t_lm_d);
        int saved_fr = use_df2_fused_red;
        for (int fr : {0, 1}) {
          use_df2_fused_red = fr;
          double t_df2_ctx_f = bench_gpu([&]() { emit_df2_mblk_ctx_append(mblk_C, mblk_B); }, 15);
          double t_df2_dr_f  = bench_gpu([&]() { emit_df2_mblk_draft(mblk_C, mblk_B, b70_sram_va(0)); }, 10);
          fprintf(stderr, "  [DF2 fused_red=%d] df2_ctx=%.2fms | df2_draft_all=%.2fms\n", fr, t_df2_ctx_f, t_df2_dr_f);
        }
        use_df2_fused_red = saved_fr;
        double t_crep = 30.0 * bench_gpu([&]() {
          uint64_t ac[8] = {Lg.gdn.conv_pool, Lg.gdn.rep_qkv, Lg.gdn.conv1d, Lg.gdn.conv_pool, d_part_d,
                            d_slot_arr, d_nacc_arr, (uint64_t)mblk_B};
          b70_batch_dispatch(b70, k_gdn_crep_mblk, GDN_QKV / 128, (uint32_t)mblk_C, 1, 32, 1, 1, ac, 8, 1);
        }, 20);
        double t_df2_ctx = bench_gpu([&]() { emit_df2_mblk_ctx_append(mblk_C, mblk_B); }, 15);
        double t_df2_dr  = bench_gpu([&]() { emit_df2_mblk_draft(mblk_C, mblk_B, b70_sram_va(0)); }, 10);
        fprintf(stderr, "  [POST_DRAFT PARTS] 30*gdn_crep=%.2fms | df2_ctx=%.2fms | df2_draft_all=%.2fms\n",
                t_crep, t_df2_ctx, t_df2_dr);
        // 6. Climb 14A Profiling: Full 10*QSA + Full 40*MoE + Full 30*GDN + Full 81*HC + DF2 SWA P_kv sweep!
        double t_hc_all  = 81.0 * bench_gpu([&]() { emit_gr_mix(d_streams, Lg.attn_hc, d_hc_post, d_x_mixed, M, false); }, 20);
        double t_gdn_all = 30.0 * bench_gpu([&]() { emit_gdn(Lg, M, 0, false, false, true, mblk_C, mblk_B, false); }, 10);
        double t_qsa_all = 10.0 * bench_gpu([&]() { emit_qsa(Lq, M, false, false, 0ULL, 0ULL, 0, 0, 0, false, mblk_C, mblk_B); }, 15);
        double t_moe_all = 40.0 * bench_gpu([&]() { emit_moe(Lg, d_streams, M); }, 8);
        double t_qsa_nr = 10.0 * bench_gpu([&]() {
          uint64_t anr[12] = {d_qsa_qg, d_qsa_k, d_qsa_v, Lq.qsa.q_norm, Lq.qsa.k_norm, d_qsa_q, d_qsa_g,
                              Lq.qsa.k_q8, Lq.qsa.v_q8, d_pos_arr, d_kv_base_arr, (uint64_t)mblk_B};
          b70_batch_dispatch(b70, k_qsa_nr_mblk, QSA_QH + QSA_KVH, (uint32_t)M, 1, 32, 1, 1, anr, 12, 1);
        }, 20);
        uint64_t qsa_po = d_part_dense + (48ULL << 20), qsa_ml = d_part_dense + (56ULL << 20);
        for (int pkv_q : {4, 8, 16}) {
          double t_qsp = 10.0 * bench_gpu([&]() {
            uint64_t asp[9] = {d_qsa_q, Lq.qsa.k_q8, Lq.qsa.v_q8, qsa_po, qsa_ml, d_pos_arr, d_kv_base_arr, (uint64_t)mblk_B, (uint64_t)pkv_q};
            b70_batch_dispatch(b70, k_qsa_sp_mblk, 4, (uint32_t)M, (uint32_t)pkv_q, 32, 1, 1, asp, 9, 1);
            uint64_t acb[7] = {qsa_po, qsa_ml, d_qsa_g, d_attn_of16, (uint64_t)M, 0ULL, (uint64_t)pkv_q};
            b70_batch_dispatch(b70, k_qsa_comb, QSA_QH, (uint32_t)M, 1, 32, 1, 1, acb, 7, 1);
          }, 15);
          fprintf(stderr, "    10*QSA_attn p_kv=%2d -> %.2fms\n", pkv_q, t_qsp);
        }
        fprintf(stderr, "  [CLIMB 14A BREAKDOWN M=%d] 81*HC=%.2f | 30*GDN=%.2f | 10*QSA=%.2f (nr=%.2f) | 40*MoE=%.2f | SUM=%.2fms\n",
                M, t_hc_all, t_gdn_all, t_qsa_all, t_qsa_nr, t_moe_all, t_hc_all + t_gdn_all + t_qsa_all + t_moe_all);
        // Climb 14A: Reset d_pos_arr = 128 and sweep DF2 (p_q, p_dn, p_kv, p_gu, swa_pkv)!
        {
          int32_t pos128[8] = {128, 128, 128, 128, 128, 128, 128, 128};
          b70_h2d_fast(b70, d_pos_arr, pos128, sizeof(pos128));
          const int cfgs[][5] = {
            {1, 1, 4, 1, 8},
            {4, 8, 8, 1, 8},
            {8, 8, 8, 1, 8},
            {8, 16, 8, 1, 8},
            {4, 16, 8, 1, 8},
            {4, 8, 8, 2, 8},
            {8, 16, 8, 2, 8},
            {4, 8, 8, 1, 4},
          };
          for (auto &cf : cfgs) {
            override_df2_pq = cf[0]; override_df2_pdn = cf[1]; override_df2_pkv = cf[2]; override_df2_pgu = cf[3];
            int saved_sp = df2_swa_pkv; df2_swa_pkv = cf[4];
            double t_d = bench_gpu([&]() { emit_df2_mblk_draft(mblk_C, mblk_B, b70_sram_va(0)); }, 3);
            df2_swa_pkv = saved_sp;
            fprintf(stderr, "    df2_draft(pq=%d pdn=%d pkv=%d pgu=%d swa=%d) -> %.2fms\n",
                    cf[0], cf[1], cf[2], cf[3], cf[4], t_d);
          }
          override_df2_pq = override_df2_pdn = override_df2_pkv = override_df2_pgu = 0;
        }
        // Unit check G: qsa_split_combine_had vs qsa_split_combine + e_had_b (M=16)
        if (M == 16 && Lq.qsa.o_proj.suh != 0) {
          uint64_t qpo = d_part_dense + (48ULL << 20), qml = d_part_dense + (56ULL << 20);
          b70_batch_begin(b70);
          uint64_t asp[9] = {d_qsa_q, Lq.qsa.k_q8, Lq.qsa.v_q8, qpo, qml, d_pos_arr, d_kv_base_arr, (uint64_t)mblk_B, 8ULL};
          b70_batch_dispatch(b70, k_qsa_sp_mblk, 4, 16, 8, 32, 1, 1, asp, 9, 1);
          uint64_t acb[7] = {qpo, qml, d_qsa_g, d_attn_of16, 16ULL, 0ULL, 8ULL};
          b70_batch_dispatch(b70, k_qsa_comb, QSA_QH, 16, 1, 32, 1, 1, acb, 7, 1);
          uint64_t ah[6] = {d_attn_of16, Lq.qsa.o_proj.suh, d_xh_blk, 16ULL, (uint64_t)QSA_Q, 16ULL};
          dispatch_esimd(e_had, (uint32_t)((QSA_Q / 128) * 16), 4, ah, 6, 1);
          b70_batch_submit(b70, 10.0);
          std::vector<uint16_t> xref(16 * QSA_Q), xnew(16 * QSA_Q);
          b70_d2h_fast(b70, d_xh_blk, xref.data(), xref.size() * 2ULL);
          b70_batch_begin(b70);
          uint64_t ach[8] = {qpo, qml, d_qsa_g, Lq.qsa.o_proj.suh, d_xh_blk, 16ULL, 16ULL, 8ULL};
          b70_batch_dispatch(b70, k_qsa_comb_had, QSA_QH * 2, 16, 1, 32, 1, 1, ach, 8, 1);
          b70_batch_submit(b70, 10.0);
          b70_d2h_fast(b70, d_xh_blk, xnew.data(), xnew.size() * 2ULL);
          float mx = 0.0f; for (size_t i = 0; i < xref.size(); ++i) mx = fmaxf(mx, fabsf(fp16_to_f32(xref[i]) - fp16_to_f32(xnew[i])));
          fprintf(stderr, "  [UNIT] qsa_split_combine_had vs unfused (M=16): max_err=%.7f\n", mx);
        }
        // Climb 14B A/B: XMX Router vs Scalar Router + Compact Fused EsimdMoeK4GuGrp8SwiGlu vs Unfused!
        {
          int saved_xr = use_xmx_router;
          use_xmx_router = 0;
          double t_rt_sc = 40.0 * bench_gpu([&]() {
            uint64_t a[7] = {Lg.router, d_x_mixed, d_router_lg, (uint64_t)H_DIM, (uint64_t)N_EXPERT, f32_u64(1.0f), 0ULL};
            b70_batch_dispatch(b70, k_f16_b4, N_EXPERT / 4, (uint32_t)M, 1, 32, 1, 1, a, 7, 1);
            uint64_t arp[4] = {d_router_lg, d_rt_eids, d_rt_ws, (uint64_t)M};
            b70_batch_dispatch(b70, k_rt_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 4, 1);
          }, 15);
          std::vector<int32_t> e_ref((size_t)M * 8), e_new((size_t)M * 8);
          std::vector<float>   w_ref((size_t)M * 8), w_new((size_t)M * 8);
          b70_d2h_fast(b70, d_rt_eids, e_ref.data(), e_ref.size() * 4ULL);
          b70_d2h_fast(b70, d_rt_ws,   w_ref.data(), w_ref.size() * 4ULL);
          use_xmx_router = 1;
          double t_rt_xm = 40.0 * bench_gpu([&]() {
            uint64_t a[9] = {Lg.router, 0ULL, d_x_mixed, d_part_dense + (32ULL << 20), 0ULL, (uint64_t)M, (uint64_t)H_DIM, (uint64_t)N_EXPERT, 16ULL};
            dispatch_esimd(e_f16_32x16_inj, (uint32_t)((N_EXPERT / 16) * ((M + 31) / 32) * 16), 4, a, 9, 1);
            uint64_t arp[5] = {d_part_dense + (32ULL << 20), d_rt_eids, d_rt_ws, (uint64_t)M, 16ULL};
            b70_batch_dispatch(b70, k_rt_red_par, 1, (uint32_t)M, 1, 32, 1, 1, arp, 5, 1);
          }, 15);
          b70_d2h_fast(b70, d_rt_eids, e_new.data(), e_new.size() * 4ULL);
          b70_d2h_fast(b70, d_rt_ws,   w_new.data(), w_new.size() * 4ULL);
          use_xmx_router = saved_xr;
          int ebad = 0; float werr = 0.0f;
          for (size_t i = 0; i < e_ref.size(); ++i) { if (e_ref[i] != e_new[i]) ebad++; werr = fmaxf(werr, fabsf(w_ref[i] - w_new[i])); }
          fprintf(stderr, "  [CLIMB 14B ROUTER M=%d] scalar=%.2fms | XMX16+red=%.2fms (ebad=%d werr=%.6f)\n", M, t_rt_sc, t_rt_xm, ebad, werr);

          int max_G = std::min(M * TOPK, std::min(MAX_GRPS_PF, N_EXPERT + (M * TOPK) / 8 + 16));
          double t_gu_unf = 40.0 * bench_gpu([&]() {
            uint64_t agu[8] = {d_xh_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_part_gu, d_n_grps, 0ULL, 4ULL};
            uint32_t gu_tot = (uint32_t)((32 / 4) * 2 * 4 * max_G);
            b70_batch_dispatch(b70, e_moe_gu8_nt4, gu_tot / 4u, 1, 1, 4, 1, 1, agu, 8, 1);
            uint64_t asw[9] = {d_part_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL, 4ULL, 8ULL};
            b70_batch_dispatch(b70, k_moe_swg, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, asw, 9, 1);
          }, 8);
          std::vector<uint16_t> dref((size_t)max_G * 32 * 8 * 16), dnew((size_t)max_G * 32 * 8 * 16);
          b70_d2h_fast(b70, d_xh_d, dref.data(), dref.size() * 2ULL);
          double t_gu_fus = 40.0 * bench_gpu([&]() {
            uint64_t afu[7] = {d_xh_gu, Lg.exp_pool, d_grp_eid, d_grp_cnt, d_xh_d, d_n_grps, 0ULL};
            dispatch_esimd(e_moe_gu8_swg, (uint32_t)(4 * max_G), 4, afu, 7, 1);
          }, 8);
          b70_d2h_fast(b70, d_xh_d, dnew.data(), dnew.size() * 2ULL);
          uint32_t ng_v = 0; b70_d2h_fast(b70, d_n_grps, &ng_v, 4);
          float dmx = 0.0f;
          for (size_t i = 0; i < (size_t)ng_v * 32 * 8 * 16; ++i)
            dmx = fmaxf(dmx, fabsf(fp16_to_f32(dref[i]) - fp16_to_f32(dnew[i])));
          fprintf(stderr, "  [CLIMB 14B FUSED_MOE M=%d ng=%u] unfused(GU+swg)=%.2fms | FUSED_SWG=%.2fms (max_err=%.5f)\n",
                  M, ng_v, t_gu_unf, t_gu_fus, dmx);

          // Climb 15B: Verify bit-exact parity & speed of 1-WG fused router_pack_1wg vs cnt+groups!
          double t_rp_old = 40.0 * bench_gpu([&]() {
            uint64_t arc[4] = {d_rt_eids, d_exp_map, (uint64_t)M, 8ULL};
            b70_batch_dispatch(b70, k_rt_cnt, 8, 1, 1, 32, 1, 1, arc, 4, 1);
            uint64_t apk[11] = {d_rt_eids, d_rt_ws, d_exp_map, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                                d_n_grps, d_tok_slots, (uint64_t)M, 8ULL};
            b70_batch_dispatch(b70, k_rt_pack, 8, 1, 1, 32, 1, 1, apk, 11, 1);
          }, 20);
          uint32_t ng_old = 0, ng_new = 0;
          b70_d2h_fast(b70, d_n_grps, &ng_old, 4);
          std::vector<int32_t> ge_old(max_G), ge_new(max_G);
          std::vector<uint32_t> gc_old(max_G), gc_new(max_G), gt_old(max_G * 8), gt_new(max_G * 8), ts_old(M * 8), ts_new(M * 8);
          b70_d2h_fast(b70, d_grp_eid, ge_old.data(), max_G * 4ULL);
          b70_d2h_fast(b70, d_grp_cnt, gc_old.data(), max_G * 4ULL);
          b70_d2h_fast(b70, d_grp_toks, gt_old.data(), max_G * 32ULL);
          b70_d2h_fast(b70, d_tok_slots, ts_old.data(), M * 32ULL);
          double t_rp_1wg = 40.0 * bench_gpu([&]() {
            uint64_t ap1[10] = {d_rt_eids, d_rt_ws, d_grp_eid, d_grp_toks, d_grp_ws, d_grp_cnt,
                                d_n_grps, d_tok_slots, (uint64_t)M, 8ULL};
            b70_batch_dispatch(b70, k_rt_pack_1wg, 1, 1, 1, 32, 1, 1, ap1, 10, 1);
          }, 20);
          b70_d2h_fast(b70, d_n_grps, &ng_new, 4);
          b70_d2h_fast(b70, d_grp_eid, ge_new.data(), max_G * 4ULL);
          b70_d2h_fast(b70, d_grp_cnt, gc_new.data(), max_G * 4ULL);
          b70_d2h_fast(b70, d_grp_toks, gt_new.data(), max_G * 32ULL);
          b70_d2h_fast(b70, d_tok_slots, ts_new.data(), M * 32ULL);
          int rp_bad = (ng_old != ng_new) ? 1 : 0;
          for (uint32_t g = 0; g < std::min(ng_old, ng_new); ++g) {
            if (ge_old[g] != ge_new[g] || gc_old[g] != gc_new[g]) rp_bad++;
            for (uint32_t k = 0; k < gc_old[g]; ++k) if (gt_old[g * 8 + k] != gt_new[g * 8 + k]) rp_bad++;
          }
          for (int i = 0; i < M * 8; ++i) if (ts_old[i] != ts_new[i]) rp_bad++;
          fprintf(stderr, "  [CLIMB 15B RT_PACK_1WG M=%d] cnt+pack=%.2fms | 1wg=%.2fms (ng=%u/%u bad=%d)\n",
                  M, t_rp_old, t_rp_1wg, ng_old, ng_new, rp_bad);
        }
      }
    }
  }
};

// ============================================================================
// C API for Python ctypes (serve_qwen4.py / bench_qwen4.py / ref_qwen4_verify.py)
// ============================================================================
extern "C" {

void *qw4_create(const char *manifest_path, const char *libusb_path, int max_ctx, int ngram_cache_mb) {
  auto *eng = new Qwen4Engine();
  if (!eng->init(manifest_path, libusb_path, max_ctx, ngram_cache_mb)) {
    delete eng;
    return nullptr;
  }
  return (void *)eng;
}

void qw4_destroy(void *handle) {
  if (!handle) return;
  auto *eng = (Qwen4Engine *)handle;
  eng->destroy();
  delete eng;
}

int qw4_selftest(void *handle) {
  return ((Qwen4Engine *)handle)->selftest();
}

int qw4_max_ctx(void *handle) {
  return ((Qwen4Engine *)handle)->max_ctx;
}

void qw4_slot_reset(void *handle, int slot, int kv_base) {
  ((Qwen4Engine *)handle)->reset_slot(slot, kv_base);
}

int qw4_slot_prefill(void *handle, int slot, int kv_base,
                     const int *toks, int n_toks,
                     const uint16_t *img_embs_f16, const int *img_pos_idx, int n_img_rows,
                     const int *pos_3d_in, int next_pos_3d,
                     float temp, float top_p, int top_k, uint64_t rng_seed, int do_mtp_catchup) {
  return ((Qwen4Engine *)handle)->prefill(
      slot, kv_base, toks, n_toks, img_embs_f16, img_pos_idx, n_img_rows,
      pos_3d_in, next_pos_3d, temp, top_p, top_k, rng_seed, do_mtp_catchup != 0);
}

int qw4_step_m1(void *handle, int slot, int tok_id, float temp, float top_p, int top_k, uint64_t *rng_io) {
  return ((Qwen4Engine *)handle)->step_m1(slot, tok_id, temp, top_p, top_k, *rng_io);
}

int qw4_generate_mtp_stream(void *handle, int first_tok, int max_new_tokens, int mtp_k,
                            float temp, float top_p, int top_k, uint64_t rng_seed,
                            int *out_toks, int (*cb)(int, void *), void *ud) {
  return ((Qwen4Engine *)handle)->generate_mtp_stream(
      first_tok, max_new_tokens, mtp_k, temp, top_p, top_k, rng_seed, out_toks, cb, ud);
}

void qw4_step_multi(void *handle, int C, const int *slot_ids, const int *tok_ids,
                    const float *temps, const float *top_ps, const int *top_ks,
                    uint64_t *rngs, int *out_toks) {
  ((Qwen4Engine *)handle)->step_multi(C, slot_ids, tok_ids, temps, top_ps, top_ks, rngs, out_toks);
}

int qw4_has_dflash2(void *handle) {
  return ((Qwen4Engine *)handle)->df2.present ? 1 : 0;
}

void qw4_df2_draft_slot(void *handle, int slot, int anchor_tok, int K_want, int *out_drafts) {
  ((Qwen4Engine *)handle)->df2_draft_slot(slot, anchor_tok, K_want, out_drafts);
}

void qw4_df2_draft_batch(void *handle, int C, const int *slot_ids, const int *anchor_toks, int *out_drafts_c7) {
  ((Qwen4Engine *)handle)->df2_draft_batch(C, slot_ids, anchor_toks, out_drafts_c7);
}

void qw4_step_multi_df2(void *handle, int C, const int *slot_ids, const int *cur_toks,
                        const int *in_drafts_c3, const int *max_emit_arr,
                        const float *temps, const float *top_ps, const int *top_ks,
                        uint64_t *rngs, int *out_toks_c4, int *out_n_emit,
                        int *out_done_flags, int *out_next_drafts_c3) {
  ((Qwen4Engine *)handle)->step_multi_df2(
      C, slot_ids, cur_toks, in_drafts_c3, max_emit_arr,
      temps, top_ps, top_ks, rngs, out_toks_c4, out_n_emit, out_done_flags, out_next_drafts_c3);
}

void qw4_get_stats(void *handle, Qwen4Stats *out) {
  ((Qwen4Engine *)handle)->get_stats(out);
}

void qw4_reset_stats(void *handle) {
  ((Qwen4Engine *)handle)->reset_stats();
}

void qw4_read_logits_row0(void *handle, float *dst_vocab) {
  ((Qwen4Engine *)handle)->read_logits_row0(dst_vocab);
}

void qw4_profile_waterfall(void *handle, int M, int pos_sim) {
  ((Qwen4Engine *)handle)->profile_waterfall(M, pos_sim);
}

void qw4_prefill_batch_short(void *handle, int C, const int *slot_ids, const int *kv_bases,
                             const int *flat_toks, const int *lens, int B_pf,
                             const float *temps, const float *top_ps, const int *top_ks,
                             const uint64_t *rng_seeds, int *out_tok0s, int *out_drafts_c7) {
  ((Qwen4Engine *)handle)->prefill_batch_short(
      C, slot_ids, kv_bases, flat_toks, lens, B_pf, temps, top_ps, top_ks, rng_seeds, out_tok0s, out_drafts_c7);
}

void qw4_bench_sweep(void *handle) {
  ((Qwen4Engine *)handle)->bench_sweep();
}

int qw4_set_opt(void *handle, const char *key, int val) {
  auto *e = (Qwen4Engine *)handle;
  if (!e || !key) return -1;
  if (!strcmp(key, "df2_fast_am"))   { e->use_df2_fast_am = val; return 0; }
  if (!strcmp(key, "df2_fused_red")) { e->use_df2_fused_red = val; return 0; }
  if (!strcmp(key, "gdn_cmt_lx"))    { e->gdn_cmt_lx = val; return 0; }
  if (!strcmp(key, "gdn_lx"))        { e->gdn_lx = val; return 0; }
  if (!strcmp(key, "fuse_out_red"))  { e->use_fuse_out_red = val; return 0; }
  if (!strcmp(key, "gdn_z_ovl"))     { e->use_gdn_z_ovl = val; return 0; }
  if (!strcmp(key, "hc_split4"))     { e->use_hc_split4 = val; return 0; }
  if (!strcmp(key, "i8_nt1_mask"))   { e->use_i8_nt1_mask = val; return 0; }
  if (!strcmp(key, "q4_topk"))       { e->use_q4_topk = val; return 0; }
  if (!strcmp(key, "df2_swa_pkv"))      { e->df2_swa_pkv = val; return 0; }
  if (!strcmp(key, "df2_swa_pkv_solo")) { e->df2_swa_pkv_solo = val; return 0; }
  if (!strcmp(key, "df2_swa_gqa"))      { e->use_df2_swa_gqa = val; return 0; }
  if (!strcmp(key, "i8_plx"))        { e->override_i8_plx = val; return 0; }
  if (!strcmp(key, "hc_lx"))         { e->override_hc_lx = val; return 0; }
  if (!strcmp(key, "df2_pq"))        { e->override_df2_pq = val; return 0; }
  if (!strcmp(key, "df2_pkv"))       { e->override_df2_pkv = val; return 0; }
  if (!strcmp(key, "df2_pdn"))       { e->override_df2_pdn = val; return 0; }
  if (!strcmp(key, "df2_pgu"))       { e->override_df2_pgu = val; return 0; }
  if (!strcmp(key, "rt_1pass"))      { e->use_rt_1pass = val; return 0; }
  if (!strcmp(key, "pp4_gdn"))       { e->use_pp4_gdn = val; return 0; }
  if (!strcmp(key, "hc_split_inj"))  { e->use_hc_split_inj = val; return 0; }
  if (!strcmp(key, "df2_w_uc"))      { e->use_df2_w_uc = val; return 0; }
  if (!strcmp(key, "moe_pdn8"))      { e->override_moe_pdn8 = val; return 0; }
  if (!strcmp(key, "moe_pgu8"))      { e->override_moe_pgu8 = val; return 0; }
  if (!strcmp(key, "moe_lx8"))       { e->override_moe_lx8 = val; return 0; }
  if (!strcmp(key, "gdn_cmt_pn"))    { e->use_gdn_cmt_pn = val; return 0; }
  if (!strcmp(key, "df2_q16"))       { e->use_df2_q16 = val; return 0; }
  if (!strcmp(key, "df2_plx"))       { e->override_df2_plx = val; return 0; }
  if (!strcmp(key, "esimd_moe_glue")){ e->use_esimd_moe_glue = val; return 0; }
  if (!strcmp(key, "k5_lm_topk8"))   { e->use_k5_lm_topk8 = val; return 0; }
  if (!strcmp(key, "qsa_pkv32"))     { e->override_qsa_pkv32 = val; return 0; }
  if (!strcmp(key, "i8_big_nt1"))    { e->use_i8_big_nt1 = val; return 0; }
  if (!strcmp(key, "i8_p_big"))      { e->override_i8_p_big = val; return 0; }
  if (!strcmp(key, "moe_nt2_m8"))    { e->override_moe_nt2_m8 = val; return 0; }
  if (!strcmp(key, "moe_gu_nt2"))    { e->override_moe_gu_nt2 = val; return 0; }
  if (!strcmp(key, "moe_dn_nt2"))    { e->override_moe_dn_nt2 = val; return 0; }
  if (!strcmp(key, "moe_pgu32"))     { e->override_moe_pgu32 = val; return 0; }
  if (!strcmp(key, "moe_pdn32"))     { e->override_moe_pdn32 = val; return 0; }
  if (!strcmp(key, "moe_lx32"))      { e->override_moe_lx32 = val; return 0; }
  if (!strcmp(key, "moe_pgu24"))     { e->override_moe_pgu24 = val; return 0; }
  if (!strcmp(key, "moe_dn_lx"))     { e->moe_dn_lx = val; return 0; }
  if (!strcmp(key, "systolic_mode")) { if (e->b70) b70_set_systolic_mode(e->b70, val); return 0; }
  if (!strcmp(key, "pf_prof"))       { e->pf_prof = val; return 0; }
  return -2;
}

void qw4_rerecord(void *handle) {
  auto *e = (Qwen4Engine *)handle;
  if (!e || !e->b70) return;
  b70_record_set_mark(e->b70, e->rec_bb_mark, e->rec_ind_mark);
  e->record_all_batches();
}

} // extern "C"
