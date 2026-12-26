// b70_qwen4_esimd.cpp - Complete Intel Xe2 (BMG-G31 / Arc Pro B70) ESIMD XMX DPAS kernel suite
// for Qwen4-35B-A3B (4.17bpw_h5_ng8: K=8 dense/shared, K=4 routed MoE H=2048/FF=512, K=6 MTP fc, K=5 lm_head).
// EVERY kernel strictly verified: grf_count=128, spill_mem_size=0, scratch_mem_size=0, slm_size=0!
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

static constexpr float kRsqrt128 = 0.08838834764831845f;

// Contiguous 64B-aligned K=4 expert blob layout in B70 VRAM (H=2048, FF=512):
//   down_proj: suh[512] (0..1024), svh[2048] (1024..5120), trellis[32,128,64] (5120..529408)
//   gate_proj: suh[2048] (529408..533504), svh[512] (533504..534528), trellis[128,32,64] (534528..1058816)
//   up_proj:   suh[2048] (1058816..1062912), svh[512] (1062912..1063936), trellis[128,32,64] (1063936..1588224)
static constexpr uint64_t EXP_BLOB_BYTES = 1588224ull;
static constexpr uint64_t O_DSUH_B = 0ull;
static constexpr uint64_t O_DTR_B  = 5120ull;
static constexpr uint64_t O_GSVH_B = 533504ull;
static constexpr uint64_t O_GTR_B  = 534528ull;
static constexpr uint64_t O_USVH_B = 1062912ull;
static constexpr uint64_t O_UTR_B  = 1063936ull;

constexpr int cgcd(int a, int b) { return b == 0 ? a : cgcd(b, a % b); }
template <int K> struct Geo {
  static constexpr int g = cgcd(K, 32);
  static constexpr int D = K / g;
  static constexpr int V = 32 / g;
  static constexpr int G = 256 / V;
  static constexpr int WORDS = 8 * K;
};

template <int N>
ESIMD_INLINE simd<fp16, N> decode_mul1_h(simd<uint32_t, N> st) {
  simd<uint16_t, N> s16 = convert<uint16_t>(st);
  simd<uint32_t, N> lo = s16 * simd<uint16_t, N>(0xD12Du);
  simd<uint16_t, N> hi = s16 * simd<uint16_t, N>(0x83DCu);
  simd<uint32_t, N> x = lo + (convert<uint32_t>(hi) << 16);
  simd<uint32_t, N> bs = dp4a<uint32_t, uint32_t, uint32_t, uint32_t, N>(
      simd<uint32_t, N>(0x6400u), x, simd<uint32_t, N>(0x01010101u));
  return bs.template bit_cast_view<fp16>().template select<N, 2>(0) * fp16(0.00676727294921875f)
         + fp16(-10.3828125f);
}

template <int NT, int W>
ESIMD_INLINE void load_words(const uint32_t* p, simd<uint32_t, NT * W>& words,
                             simd<uint32_t, NT * W>& prev) {
  words = block_load<uint32_t, NT * W>(p);
  prev.template select<NT * W - 1, 1>(1) = words.template select<NT * W - 1, 1>(0);
#pragma unroll
  for (int j = 0; j < NT; ++j) prev[j * W] = words[j * W + W - 1];
}

template <int NGRP, int D, int GV>
ESIMD_INLINE void planarize(simd<uint32_t, NGRP * D * GV>& v) {
  simd<uint32_t, NGRP * D * GV> t = v;
#pragma unroll
  for (int jp = 0; jp < NGRP; ++jp)
#pragma unroll
    for (int i = 0; i < D; ++i)
      v.template select<GV, 1>(jp * D * GV + i * GV) = t.template select<GV, D>(jp * D * GV + i);
}

template <int K, int u, int TP, bool PLANAR>
ESIMD_INLINE simd<uint32_t, Geo<K>::G * TP> tile_states(
    simd<uint32_t, TP * Geo<K>::WORDS>& dw, simd<uint32_t, TP * Geo<K>::WORDS>& pw) {
  constexpr int G = Geo<K>::G, D = Geo<K>::D, GV = G * TP;
  constexpr int e  = (u + 1) * K;
  constexpr int i1 = (e - 1) / 32;
  constexpr int b0 = e - 16;
  constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
  constexpr int s  = (i1 + 1) * 32 - e;
  constexpr int VS = PLANAR ? 1 : D;
  constexpr int B1 = PLANAR ? i1 * GV : i1;
  constexpr int B0 = PLANAR ? (i0 >= 0 ? i0 * GV : 0) : (i0 >= 0 ? i0 : 0);
  simd<uint32_t, GV> Bw = dw.template select<GV, VS>(B1);
  if constexpr (i0 == i1) return (Bw >> s) & 0xFFFFu;
  simd<uint32_t, GV> Aw = (i0 >= 0) ? dw.template select<GV, VS>(B0) : pw.template select<GV, VS>(0);
  if constexpr (s == 0) return Bw & 0xFFFFu;
  return ((Aw << (32 - s)) | (Bw >> s)) & 0xFFFFu;
}

ESIMD_INLINE void fwht128(simd<float, 128>& v) {
#define BFLY(H) { \
    auto m = v.template bit_cast_view<float, 128 / (2 * H), 2 * H>(); \
    simd<float, 64> a = m.template select<128 / (2 * H), 1, H, 1>(0, 0).read(); \
    simd<float, 64> b = m.template select<128 / (2 * H), 1, H, 1>(0, H).read(); \
    m.template select<128 / (2 * H), 1, H, 1>(0, 0) = a + b; \
    m.template select<128 / (2 * H), 1, H, 1>(0, H) = a - b; \
  }
  BFLY(1) BFLY(2) BFLY(4) BFLY(8) BFLY(16) BFLY(32) BFLY(64)
#undef BFLY
}

// =========================================================================
// 1. Batched Hadamard Input & Split-K Reduce + Output Hadamard
// =========================================================================
struct EsimdHadInBatch {
  const fp16* x; const fp16* suh; fp16* xh_blk; int M, K_dim, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int kb_n = K_dim >> 7;
    int kb = id % kb_n;
    int m  = id / kb_n;
    if (m >= Mp) return;
    simd<fp16, 128> vh = 0;
    if (m < M) {
      simd<fp16, 128> xi = block_load<fp16, 128>(x + (size_t)m * K_dim + kb * 128);
      simd<fp16, 128> su = block_load<fp16, 128>(suh + kb * 128);
      simd<float, 128> v = convert<float>(xi * su);
      fwht128(v);
      vh = convert<fp16>(v * kRsqrt128);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      block_store<fp16, 16>(xh_blk + ((size_t)(kb * 8 + i) * Mp + m) * 16, vh.template select<16, 1>(i * 16));
  }
};

struct EsimdReduceFwhtBatch {
  const float* part; const fp16* svh; float* y_out; int M, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nb_n = N_dim >> 7;
    int nb = id % nb_n;
    int m  = id / nb_n;
    if (m >= M) return;
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < P; ++p)
      acc += block_load<float, 128>(part + ((size_t)p * M + m) * N_dim + nb * 128);
    fwht128(acc);
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + nb * 128));
    block_store<float, 128>(y_out + (size_t)m * N_dim + nb * 128, acc * kRsqrt128 * sv);
  }
};

struct EsimdReduceFwhtF16Batch {
  const float* part; const fp16* svh; fp16* y_out; int M, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nb_n = N_dim >> 7;
    int nb = id % nb_n;
    int m  = id / nb_n;
    if (m >= M) return;
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < P; ++p)
      acc += block_load<float, 128>(part + ((size_t)p * M + m) * N_dim + nb * 128);
    fwht128(acc);
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + nb * 128));
    block_store<fp16, 128>(y_out + (size_t)m * N_dim + nb * 128, convert<fp16>(acc * kRsqrt128 * sv));
  }
};

struct EsimdReduceSiluF16 {
  const float* part; fp16* Y; int M, N_dim, P_split; float scale;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n32 = N_dim >> 5;
    int nb = id % n32;
    int m  = id / n32;
    if (m >= M) return;
    simd<float, 32> acc = 0.0f;
    for (int p = 0; p < P_split; ++p)
      acc += block_load<float, 32>(part + ((size_t)p * M + m) * N_dim + nb * 32);
    acc *= scale;
    acc = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    block_store<fp16, 32>(Y + (size_t)m * N_dim + nb * 32, convert<fp16>(acc));
  }
};

// Climb 8B: Fused HC Down (SiLU -> FP16) + HC Inject (2*sigmoid -> FP32) Split-K Reduction!
// Grid 1D = ((N_dim/32) + (Y_inj ? 1 : 0)) * M
struct EsimdReduceSiluF16Inj {
  const float* part; const float* part_inj; fp16* Y; float* Y_inj;
  int M, N_dim, P_split; float scale;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n32 = N_dim >> 5;
    int n_tot = n32 + (Y_inj ? 1 : 0);
    int nb = id % n_tot;
    int m  = id / n_tot;
    if (m >= M) return;
    if (nb < n32) {
      simd<float, 32> acc = 0.0f;
      for (int p = 0; p < P_split; ++p)
        acc += block_load<float, 32>(part + ((size_t)p * M + m) * N_dim + nb * 32);
      acc *= scale;
      acc = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
      block_store<fp16, 32>(Y + (size_t)m * N_dim + nb * 32, convert<fp16>(acc));
    } else {
      simd<float, 4> acc = 0.0f;
      for (int p = 0; p < P_split; ++p)
        acc += block_load<float, 4>(part_inj + ((size_t)p * M + m) * 4u);
      acc *= scale;
      acc = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-acc));
      block_store<float, 4>(Y_inj + (size_t)m * 4u, acc);
    }
  }
};

// =========================================================================
// 2. EXL3 M=1 Fast Vector GEMV (K=4, 5, 6 via Exl3GemvCore; K=8 byte-aligned!)
// =========================================================================
template <int K, int NT = 4>
struct Exl3GemvCore {
  static constexpr int G = Geo<K>::G, V = Geo<K>::V, W = Geo<K>::WORDS, D = Geo<K>::D;
  static constexpr bool PLANAR = (D > 1);
  static constexpr int TP = (G >= 32) ? 1 : (32 / G);
  static constexpr int GV = G * TP;
  static constexpr int NP = NT / TP;
  static constexpr int ACC = NP * 2 * GV;

  template <int u>
  static ESIMD_INLINE void step(simd<uint32_t, NT * W>& words, simd<uint32_t, NT * W>& prev,
                                simd<fp16, 16>& xr, simd<fp16, ACC>& hacc) {
    if constexpr (u < V) {
      constexpr int h = (u >> 2) & 1;
      constexpr int P = (V == 8) ? 4 : ((V == 16) ? 2 : 1);
      constexpr int STR = (V == 8) ? 2 : ((V == 16) ? 4 : 1);
      constexpr int R0 = 8 * ((u >> 1) & 1) + 2 * ((u >> 3) & 3) + (u & 1);
#pragma unroll
      for (int jp = 0; jp < NP; ++jp) {
        simd<uint32_t, W * TP> dw = words.template select<W * TP, 1>(jp * W * TP);
        simd<uint32_t, W * TP> pw = prev.template select<W * TP, 1>(jp * W * TP);
        simd<fp16, GV> v = decode_mul1_h<GV>(tile_states<K, u, TP, PLANAR>(dw, pw));
        auto a = hacc.template select<GV, 1>((jp * 2 + h) * GV);
        a += v * xr.template replicate_vs_w_hs<GV / P, 0, P, STR>(R0);
      }
      step<u + 1>(words, prev, xr, hacc);
    }
  }

  static ESIMD_INLINE void run_strip(const fp16* xh, const uint32_t* tr, float* dst,
                                     int tiles_n, int tile_n0, int r0, int r1) {
    simd<float, ACC> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prev;
      load_words<NT, W>(tr + t0 * W, words, prev);
      if constexpr (PLANAR) { planarize<NP, D, GV>(words); planarize<NP, D, GV>(prev); }
      simd<fp16, 16> xr = block_load<fp16, 16>(xh + (size_t)r * 16);
      simd<fp16, ACC> hacc = 0;
      step<0>(words, prev, xr, hacc);
      acc += convert<float>(hacc);
    }
    constexpr int L = 32 / V;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      simd<float, 16> o;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int base = ((j / TP) * 2 + h) * GV + (j % TP) * G;
        simd<float, 8> s = acc.template select<8, L>(base);
#pragma unroll
        for (int l = 1; l < L; ++l) s += acc.template select<8, L>(base + l);
        o.template select<8, 1>(h * 8) = s;
      }
      block_store<float, 16>(dst + j * 16, o);
    }
  }
};

#define DEF_GEMV_KERNEL(NAME, KBITS) \
struct NAME { \
  const fp16* xh; const uint32_t* tr; float* part; int K_dim, N_dim, P; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int tiles_n = N_dim >> 4; \
    int n_strips = tiles_n >> 2; \
    int strip = id % n_strips; \
    int pid = id / n_strips; \
    if (pid >= P) return; \
    int tk = K_dim >> 4; \
    int r0 = (tk * pid) / P; \
    int r1 = (tk * (pid + 1)) / P; \
    Exl3GemvCore<KBITS, 4>::run_strip(xh, tr, part + (size_t)pid * N_dim + strip * 64, tiles_n, strip * 4, r0, r1); \
  } \
};
DEF_GEMV_KERNEL(EsimdGemvK4, 4)
DEF_GEMV_KERNEL(EsimdGemvK5, 5)
DEF_GEMV_KERNEL(EsimdGemvK6, 6)

// Ultra-fast Byte-Aligned EXL3 K=8 M=1 GEMV (NT=2 = 32 output cols/thread, 512B coalesced block_load!)
// Works for ALL Qwen4 K=8 N_dims (512, 640, 2048, 4096, 8192 — all multiples of 32!)
// Grid 1D = (N_dim / 32) * P
struct EsimdGemvK8 {
  const fp16* xh; const uint32_t* tr; float* part; int K_dim, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int tiles_n = N_dim >> 4;
    int n_strips = tiles_n >> 1;
    int strip = id % n_strips;
    int pid   = id / n_strips;
    if (pid >= P) return;
    int tk = K_dim >> 4;
    int r0 = (tk * pid) / P;
    int r1 = (tk * (pid + 1)) / P;
    int tile_n0 = strip * 2;

    simd<float, 32> acc0e = 0.0f, acc0o = 0.0f, acc1e = 0.0f, acc1o = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, 128> words, prev;
      load_words<2, 64>(tr + t0 * 64u, words, prev);
      simd<fp16, 16> xr = block_load<fp16, 16>(xh + (size_t)r * 16u);
      simd<fp16, 32> x0 = xr.template replicate_vs_w_hs<8, 0, 4, 2>(0);
      simd<fp16, 32> x1 = xr.template replicate_vs_w_hs<8, 0, 4, 2>(1);
      simd<fp16, 32> x8 = xr.template replicate_vs_w_hs<8, 0, 4, 2>(8);
      simd<fp16, 32> x9 = xr.template replicate_vs_w_hs<8, 0, 4, 2>(9);

#define ACC_K8_HALF(WOFF, POFF, ACC) do { \
        simd<uint32_t, 32> cw = words.template select<32, 2>(WOFF); \
        simd<uint32_t, 32> pw = prev.template select<32, 2>(POFF); \
        simd<fp16, 32> ha = decode_mul1_h<32>(((pw << 8u) | (cw >> 24u)) & 0xFFFFu) * x0; \
        ha += decode_mul1_h<32>((cw >> 16u) & 0xFFFFu) * x1; \
        ha += decode_mul1_h<32>((cw >> 8u)  & 0xFFFFu) * x8; \
        ha += decode_mul1_h<32>(cw & 0xFFFFu) * x9; \
        (ACC) += convert<float>(ha); \
      } while (0)
      ACC_K8_HALF(0,  0,  acc0e);
      ACC_K8_HALF(1,  1,  acc0o);
      ACC_K8_HALF(64, 64, acc1e);
      ACC_K8_HALF(65, 65, acc1o);
#undef ACC_K8_HALF
    }
    simd<float, 16> o0, o1;
    o0.template select<8, 1>(0) = acc0e.template select<8, 4>(0) + acc0e.template select<8, 4>(1)
                                + acc0e.template select<8, 4>(2) + acc0e.template select<8, 4>(3);
    o0.template select<8, 1>(8) = acc0o.template select<8, 4>(0) + acc0o.template select<8, 4>(1)
                                + acc0o.template select<8, 4>(2) + acc0o.template select<8, 4>(3);
    o1.template select<8, 1>(0) = acc1e.template select<8, 4>(0) + acc1e.template select<8, 4>(1)
                                + acc1e.template select<8, 4>(2) + acc1e.template select<8, 4>(3);
    o1.template select<8, 1>(8) = acc1o.template select<8, 4>(0) + acc1o.template select<8, 4>(1)
                                + acc1o.template select<8, 4>(2) + acc1o.template select<8, 4>(3);
    float* dst = part + (size_t)pid * N_dim + strip * 32;
    block_store<float, 16>(dst, o0);
    block_store<float, 16>(dst + 16, o1);
  }
};

// =========================================================================
// 3. EXL3 XMX DPAS Core (K=4, 5, 6, 8; Streaming 8-row A for MB=4..64!)
// =========================================================================
template <int K, int MB, int NT>
struct EsimdDpasStream {
  static constexpr int G = Geo<K>::G, V = Geo<K>::V, D = Geo<K>::D, W = Geo<K>::WORDS;
  static constexpr int P = (V == 8) ? 4 : ((V == 16) ? 2 : 1);
  static constexpr int MS = 4 / P;
  static constexpr bool PLANAR = (D > 1);
  static constexpr int RVS = PLANAR ? 1 : D;
  static constexpr int RHS = PLANAR ? P : D * P;
  static constexpr int RPS = PLANAR ? G : 1;

  template <int u, class BT>
  static ESIMD_INLINE void build(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev, BT&& Bv) {
    if constexpr (u < V) {
      constexpr int e = (u + 1) * K;
      constexpr int i1 = (e - 1) / 32;
      constexpr int b0 = e - 16;
      constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
      constexpr int s = (i1 + 1) * 32 - e;
      simd<uint32_t, G> Bw = dw.template replicate_vs_w_hs<P, RVS, 8, RHS>(i1 * RPS);
      simd<uint32_t, G> st;
      if constexpr (i0 == i1) {
        st = Bw >> s;
      } else {
        simd<uint32_t, G> Aw;
        if constexpr (i0 >= 0) Aw = dw.template replicate_vs_w_hs<P, RVS, 8, RHS>(i0 * RPS);
        else Aw = dwprev.template replicate_vs_w_hs<P, RVS, 8, RHS>(0);
        if constexpr (s == 0) st = Bw;
        else st = (Aw << (32 - s)) | (Bw >> s);
      }
      simd<fp16, G> v = decode_mul1_h<G>(st & 0xFFFFu);
      constexpr int h = (u >> 2) & 1;
      constexpr int R = 4 * ((u >> 1) & 1) + ((u >> 3) & 3);
      constexpr int C0 = 16 * h + (u & 1);
      auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
      for (int b = 0; b < P; ++b)
        Bm.template select<1, 1, 8, 2>(R + MS * b, C0) = v.template select<8, 1>(8 * b);
      build<u + 1>(dw, dwprev, Bv);
    }
  }

  template <int u>
  static ESIMD_INLINE simd<uint32_t, 8> extract_u8(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev) {
    constexpr int e  = (u + 1) * K;
    constexpr int i1 = (e - 1) / 32;
    constexpr int b0 = e - 16;
    constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
    constexpr int s  = (i1 + 1) * 32 - e;
    simd<uint32_t, 8> Bw = dw.template select<8, 1>(i1 * 8);
    if constexpr (i0 == i1) return Bw >> s;
    simd<uint32_t, 8> Aw = (i0 >= 0) ? dw.template select<8, 1>(i0 * 8) : dwprev.template select<8, 1>(0);
    if constexpr (s == 0) return Bw;
    return (Aw << (32 - s)) | (Bw >> s);
  }

  template <int u, class BT>
  static ESIMD_INLINE void build_v32(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev, BT&& Bv) {
    if constexpr (u < 32) {
      simd<uint32_t, 32> st;
      st.template select<8, 1>(0)  = extract_u8<u + 0>(dw, dwprev);
      st.template select<8, 1>(8)  = extract_u8<u + 1>(dw, dwprev);
      st.template select<8, 1>(16) = extract_u8<u + 2>(dw, dwprev);
      st.template select<8, 1>(24) = extract_u8<u + 3>(dw, dwprev);
      simd<fp16, 32> v = decode_mul1_h<32>(st & 0xFFFFu);
      auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
      constexpr int h0 = (u >> 2) & 1;
      constexpr int R0 = 4 * ((u >> 1) & 1) + ((u >> 3) & 3);
      constexpr int C0 = 16 * h0;
      Bm.template select<1, 1, 8, 2>(R0,     C0)     = v.template select<8, 1>(0);
      Bm.template select<1, 1, 8, 2>(R0,     C0 + 1) = v.template select<8, 1>(8);
      Bm.template select<1, 1, 8, 2>(R0 + 4, C0)     = v.template select<8, 1>(16);
      Bm.template select<1, 1, 8, 2>(R0 + 4, C0 + 1) = v.template select<8, 1>(24);
      build_v32<u + 4>(dw, dwprev, Bv);
    }
  }

  template <class BT>
  static ESIMD_INLINE void build_k4(simd<uint32_t, W>& dw, simd<uint32_t, W>& prev, BT&& Bv) {
    simd<uint32_t, 32> lane(0, 1);
    simd<uint32_t, 32> q0 = lane & 1u, h = lane >> 4;
    simd<uint32_t, W> prev2 = prev << 2u;
#pragma unroll
    for (int q1 = 0; q1 < 2; ++q1) {
      simd<uint32_t, 32> j = q0 + 2u * q1 + 4u * h;
      simd<uint32_t, 32> sr = 28u - 4u * j;
      simd<uint32_t, 32> sl = 2u + 4u * j;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        simd<uint32_t, 32> cw, pw;
        cw.template select<16, 1>(0)  = dw.template replicate_vs_w_hs<8, 4, 2, 0>(m);
        cw.template select<16, 1>(16) = cw.template select<16, 1>(0);
        pw.template select<16, 1>(0)  = prev2.template replicate_vs_w_hs<8, 4, 2, 0>(m);
        pw.template select<16, 1>(16) = pw.template select<16, 1>(0);
        simd<uint32_t, 32> st = ((pw << sl) | (cw >> sr)) & 0xFFFFu;
        Bv.template select<32, 1>(32 * m + 128 * q1) = decode_mul1_h<32>(st);
      }
    }
  }

  // Exact byte-aligned K=8 DPAS B-tile builder (8 calls to decode_mul1_h<32>, ZERO planarize!)
  template <class BT>
  static ESIMD_INLINE void build_k8(simd<uint32_t, 64>& dw, simd<uint32_t, 64>& prev, BT&& Bv) {
    auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      simd<uint32_t, 32> cw = dw.template select<32, 2>(h);
      simd<uint32_t, 32> pw = prev.template select<32, 2>(h);
      simd<fp16, 32> v0 = decode_mul1_h<32>(((pw << 8u) | (cw >> 24u)) & 0xFFFFu);
      simd<fp16, 32> v1 = decode_mul1_h<32>((cw >> 16u) & 0xFFFFu);
      simd<fp16, 32> v2 = decode_mul1_h<32>((cw >> 8u)  & 0xFFFFu);
      simd<fp16, 32> v3 = decode_mul1_h<32>(cw & 0xFFFFu);
#pragma unroll
      for (int tm = 0; tm < 4; ++tm) {
        Bm.template select<1, 1, 8, 2>(tm,     16 * h + 0) = v0.template select<8, 4>(tm);
        Bm.template select<1, 1, 8, 2>(tm,     16 * h + 1) = v1.template select<8, 4>(tm);
        Bm.template select<1, 1, 8, 2>(tm + 4, 16 * h + 0) = v2.template select<8, 4>(tm);
        Bm.template select<1, 1, 8, 2>(tm + 4, 16 * h + 1) = v3.template select<8, 4>(tm);
      }
    }
  }

  static ESIMD_INLINE void decode_tile_b(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev, simd<fp16, 256>& Bv) {
    if constexpr (K == 4)      build_k4(dw, dwprev, Bv);
    else if constexpr (K == 8) build_k8(dw, dwprev, Bv);
    else if constexpr (V == 32) build_v32<0>(dw, dwprev, Bv);
    else                       build<0>(dw, dwprev, Bv);
  }

  static ESIMD_INLINE void run(const fp16* xh_blk, const uint32_t* tr, float* part,
                               int M, int K_dim, int N_dim, int Psplit, int Mp, int id) {
    int tiles_n = N_dim >> 4;
    int n_strips = tiles_n / NT;
    int m_blocks = Mp / MB;
    int strip = id % n_strips;
    int rest  = id / n_strips;
    int mb    = rest % m_blocks;
    int pid   = rest / m_blocks;
    int tk_total = K_dim >> 4;
    int r0 = (tk_total * pid) / Psplit;
    int r1 = (tk_total * (pid + 1)) / Psplit;
    int tile_n0 = strip * NT;
    int m0 = mb * MB;
    int mrows = M - m0; if (mrows > MB) mrows = MB;
    if (mrows <= 0) return;

    simd<float, MB * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      const fp16* xbase = xh_blk + ((size_t)r * Mp + m0) * 16;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
        simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
        simd<fp16, 256> Bv;
        decode_tile_b(dw, dwprev, Bv);
        constexpr int RC = (MB < 8) ? MB : 8;
#pragma unroll
        for (int rb = 0; rb < MB / RC; ++rb) {
          simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16);
          auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
          c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < mrows)
          block_store<float, 16>(part + ((size_t)pid * M + m0 + m) * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }

  template <int RC>
  static ESIMD_INLINE void run_grp_slice_rc(
      const fp16* xh_blk, const uint32_t* tr, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt, int t0_tok = 0) {
    simd<float, RC * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      const fp16* xbase = xh_blk + (size_t)r * (MB * 16u) + (size_t)t0_tok * 16u;
      simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
        simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
        simd<fp16, 256> Bv;
        decode_tile_b(dw, dwprev, Bv);
        auto c = acc.template select<RC * 16, 1>(j * RC * 16);
        c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < RC; ++m)
        if (t0_tok + m < cnt)
          block_store<float, 16>(dst + (size_t)(t0_tok + m) * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * RC + m) * 16));
  }

  static ESIMD_INLINE void run_grp_slice(
      const fp16* xh_blk, const uint32_t* tr, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt) {
    // Climb 10A: NT=4 512B-coalesced bursts (2x fewer A-loads & threads; single 4-way dispatch -> fits L1 I-cache!)
    if constexpr (NT == 4) {
      if constexpr (MB <= 8) {
        if (cnt == 1)      { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1, 0); return; }
        else if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2, 0); return; }
        else if (cnt <= 4) { run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, 0); return; }
        else               { run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, 0); return; }
      } else {
        for (int t0 = 0; t0 < cnt; t0 += 8) {
          int rem = cnt - t0;
          if (rem == 1)      run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
          else if (rem == 2) run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
          else if (rem <= 4) run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
          else               run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
        }
        return;
      }
    }
    // Climb 4: cnt-adaptive DPAS repeat count for MB=4/8/16!
    // At M=8 (~88% of active experts have cnt==1) -> 8x less A-load & 8x fewer DPAS beats!
    if constexpr (MB == 4) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt);
      return;
    } else if constexpr (MB == 8) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      if (cnt <= 4) { run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
      run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt);
      return;
    } else if constexpr (MB == 16) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      if (cnt <= 4) { run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
      if (cnt <= 8) { run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
    }
    simd<float, MB * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      const fp16* xbase = xh_blk + (size_t)r * (MB * 16u);
      constexpr int RC = (MB < 8) ? MB : 8;
      if constexpr (NT == 2) {
        simd<uint32_t, W> dw0 = words.template select<W, 1>(0);
        simd<uint32_t, W> dp0 = prevs.template select<W, 1>(0);
        simd<uint32_t, W> dw1 = words.template select<W, 1>(W);
        simd<uint32_t, W> dp1 = prevs.template select<W, 1>(W);
        simd<fp16, 256> B0, B1;
        decode_tile_b(dw0, dp0, B0);
        decode_tile_b(dw1, dp1, B1);
#pragma unroll
        for (int rb = 0; rb < MB / RC; ++rb) {
          if (rb * RC >= cnt) break;
          simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16);
          auto c0 = acc.template select<RC * 16, 1>((0 * MB + rb * RC) * 16);
          c0 = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c0), B0, A);
          auto c1 = acc.template select<RC * 16, 1>((1 * MB + rb * RC) * 16);
          c1 = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c1), B1, A);
        }
      } else {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
          simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
          simd<fp16, 256> Bv;
          decode_tile_b(dw, dwprev, Bv);
#pragma unroll
          for (int rb = 0; rb < MB / RC; ++rb) {
            if (rb * RC >= cnt) break;
            simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16);
            auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
            c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
          }
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < cnt)
          block_store<float, 16>(dst + (size_t)m * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }
};

#define DEF_DPAS_KERNEL(NAME, KBITS, MBV, NTV) \
struct NAME { \
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    EsimdDpasStream<KBITS, MBV, NTV>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0)); \
  } \
};
DEF_DPAS_KERNEL(EsimdDpasK8MB4,  8,  4, 2)
DEF_DPAS_KERNEL(EsimdDpasK8MB8,  8,  8, 2)
DEF_DPAS_KERNEL(EsimdDpasK8MB32, 8, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK8MB64, 8, 64, 1)
DEF_DPAS_KERNEL(EsimdDpasK6MB4,  6,  4, 2)
DEF_DPAS_KERNEL(EsimdDpasK6MB8,  6,  8, 2)
DEF_DPAS_KERNEL(EsimdDpasK6MB32, 6, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK5MB4,  5,  4, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB8,  5,  8, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB16, 5, 16, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB32, 5, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK4MB4,  4,  4, 2)
DEF_DPAS_KERNEL(EsimdDpasK4MB8,  4,  8, 2)
DEF_DPAS_KERNEL(EsimdDpasK4MB64, 4, 64, 1)

// =========================================================================
// 4. EXL3 Dequant -> FP16 VNNI Tiles + Direct 2D-LSC VNNI GEMM (Prefill rocket!)
// =========================================================================
template <int K>
ESIMD_INLINE void run_dequant_vnni(const uint32_t* tr, fp16* W_vnni, int K_dim, int N_dim, int id) {
  int tiles_n = N_dim >> 4;
  int tiles_k = K_dim >> 4;
  if (id >= tiles_n * tiles_k) return;
  constexpr int W = Geo<K>::WORDS;
  constexpr int D = Geo<K>::D;
  constexpr int G = Geo<K>::G;
  constexpr bool PLANAR = (D > 1);
  simd<uint32_t, W> dw, dwprev;
  load_words<1, W>(tr + (size_t)id * W, dw, dwprev);
  if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
  simd<fp16, 256> Bv;
  EsimdDpasStream<K, 64, 1>::decode_tile_b(dw, dwprev, Bv);
  block_store<fp16, 256>(W_vnni + (size_t)id * 256u, Bv);
}

struct EsimdDequantK8Vnni {
  const uint32_t* tr; fp16* W_vnni; int K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_dequant_vnni<8>(tr, W_vnni, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdDequantK4Vnni {
  const uint32_t* tr; fp16* W_vnni; int K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_dequant_vnni<4>(tr, W_vnni, K_dim, N_dim, it.get_global_id(0));
  }
};

// Direct Blocked-Input VNNI GEMM (W_vnni [K/16, N/16, 256] fp16, X_blk [K/16, Mp, 16] fp16 -> Y [M, N] fp32)
// Reads EsimdHadInBatch output DIRECTLY with zero transpose -> decodes K=8 weights ONCE for M=128..512!
// Grid 1D = (N/32) * ((M+31)/32)
struct EsimdGemmVnniDirect32x32 {
  const fp16* W_vnni; const fp16* X_blk; float* Y; int M, K_dim, N_dim, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
    int m_blks  = (M + 31) >> 5;
    int nt = id % n_tiles;
    int mb = id / n_tiles;
    if (mb >= m_blks) return;
    int n0 = nt * 32;
    int m0 = mb * 32;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    int tn_tot = N_dim >> 4;
    int tk_tot = K_dim >> 4;

    simd<float, 32 * 32> acc = 0.0f;
    for (int rk = 0; rk < tk_tot; ++rk) {
      size_t base = ((size_t)rk * tn_tot + (size_t)(nt * 2)) * 256u;
      simd<fp16, 256> B0 = block_load<fp16, 256>(W_vnni + base);
      simd<fp16, 256> B1 = block_load<fp16, 256>(W_vnni + base + 256u);
      const fp16* xbase = X_blk + ((size_t)rk * (size_t)Mp + (size_t)m0) * 16u;
      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 128> A = block_load<fp16, 128>(xbase + (size_t)rbase * 16u);
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A);
        }
        {
          auto c = acc.template select<128, 1>((32 + rbase) * 16);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B1, A);
        }
      }
    }
    for (int m = 0; m < mrows; ++m) {
      float* yp = Y + (size_t)(m0 + m) * N_dim + n0;
      block_store<float, 16>(yp,      acc.template select<16, 1>(m * 16));
      block_store<float, 16>(yp + 16, acc.template select<16, 1>((32 + m) * 16));
    }
  }
};

// =========================================================================
// 5. Qwen4 100%-On-GPU MoE K=4 ESIMD Kernels (H=2048, FF=512, 256 experts, top-8!)
//    All 256 experts per layer live contiguously at layer_exp_base + e * EXP_BLOB_BYTES!
// =========================================================================
// 5a. M=1 Gate+Up K=4 GEMV: H=2048 (128 K-tiles), FF=512 (32 N-tiles -> 8 strips of NT=4=64 cols!)
//     Grid 1D = 8 * 2 * P * 8 (strips * is_up * P * topk)
struct EsimdMoeK4GuM1 {
  const fp16* xh_gu;       // [8, 2, 2048]
  const uint8_t* exp_base; // layer's contiguous 256-expert pool
  const int* top_ids;      // [8] expert indices 0..255
  float* part_gu;          // [8, 2, P, 512]
  int P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 7;
    int rem   = id >> 3;
    int is_up = rem & 1;
    int rem2  = rem >> 1;
    int pid   = rem2 % P;
    int j     = rem2 / P;
    if (j >= 8) return;
    int eid = top_ids[j];
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        exp_base + (uint64_t)eid * EXP_BLOB_BYTES + (is_up ? O_UTR_B : O_GTR_B));
    const fp16* xh = xh_gu + (size_t)(j * 2 + is_up) * 2048u;
    float* dst = part_gu + ((size_t)(j * 2 + is_up) * P + pid) * 512u + strip * 64;
    int r0 = (128 * pid) / P;
    int r1 = (128 * (pid + 1)) / P;
    Exl3GemvCore<4, 4>::run_strip(xh, tr, dst, 32, strip * 4, r0, r1);
  }
};

// 5b. M=1 Down K=4 GEMV: FF=512 (32 K-tiles), H=2048 (128 N-tiles -> 32 strips of NT=4=64 cols!)
//     Grid 1D = 32 * P * 8
struct EsimdMoeK4DownM1 {
  const fp16* xh_d;        // [8, 512]
  const uint8_t* exp_base;
  const int* top_ids;      // [8]
  float* part_d;           // [8, P, 2048]
  int P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id & 31;
    int rem   = id >> 5;
    int pid   = rem % P;
    int j     = rem / P;
    if (j >= 8) return;
    int eid = top_ids[j];
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(
        exp_base + (uint64_t)eid * EXP_BLOB_BYTES + O_DTR_B);
    const fp16* xh = xh_d + (size_t)j * 512u;
    float* dst = part_d + ((size_t)j * P + pid) * 2048u + strip * 64;
    int r0 = (32 * pid) / P;
    int r1 = (32 * (pid + 1)) / P;
    Exl3GemvCore<4, 4>::run_strip(xh, tr, dst, 128, strip * 4, r0, r1);
  }
};

// Climb 9: FUSED MoE K=4 Gate + Up + svh FWHT + SiLU + down.suh FWHT -> d_xh_d directly!
// Eliminates d_part_gu (-1.48 GiB/pass!), kills k_moe_swg (-40 dispatches, -40 barriers!), 4x fewer A-loads!
// Grid 1D = 4 * max_G (4 x 128-row blocks per expert; dispatch with lx=4 so 1 expert = 1 DSS sharing L1!)
template <int MBV>
struct EsimdMoeK4GuGrpSwiGluImpl {
  template <int RC>
  static ESIMD_INLINE void run_chunk(
      int t0, int cnt, int tile_n0,
      const fp16* xh_g, const fp16* xh_u,
      const uint32_t* tr_g, const uint32_t* tr_u,
      const fp16* gsv_p, const fp16* usv_p, const fp16* dsu_p,
      fp16* dst_base) {
    // 1. Gate pass (8 N-tiles = 128 rows, 1 A-load shared across all 8 tiles!)
    simd<float, RC * 128> acc = 0.0f;
    for (int r = 0; r < 128; ++r) {
      simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xh_g + (size_t)r * (MBV * 16u) + (size_t)t0 * 16u);
      const uint32_t* tr_r = tr_g + ((size_t)r * 32u + (size_t)tile_n0) * 32u;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        simd<uint32_t, 32> dw, prev;
        load_words<1, 32>(tr_r + (size_t)j * 32u, dw, prev);
        simd<fp16, 256> Bv;
        EsimdDpasStream<4, MBV, 1>::build_k4(dw, prev, Bv);
        auto c = acc.template select<RC * 16, 1>(j * RC * 16);
        c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
      }
    }
    simd<float, 128> gsv = convert<float>(block_load<fp16, 128>(gsv_p));
    simd<float, RC * 128> g_act;
#pragma unroll
    for (int m = 0; m < RC; ++m) {
      simd<float, 128> gv;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        gv.template select<16, 1>(j * 16) = acc.template select<16, 1>((j * RC + m) * 16);
      fwht128(gv);
      gv = gv * kRsqrt128 * gsv;
      g_act.template select<128, 1>(m * 128) = gv / (1.0f + sycl::ext::intel::esimd::exp(-gv));
    }

    // 2. Up pass (reuses acc registers!)
    acc = 0.0f;
    for (int r = 0; r < 128; ++r) {
      simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xh_u + (size_t)r * (MBV * 16u) + (size_t)t0 * 16u);
      const uint32_t* tr_r = tr_u + ((size_t)r * 32u + (size_t)tile_n0) * 32u;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        simd<uint32_t, 32> dw, prev;
        load_words<1, 32>(tr_r + (size_t)j * 32u, dw, prev);
        simd<fp16, 256> Bv;
        EsimdDpasStream<4, MBV, 1>::build_k4(dw, prev, Bv);
        auto c = acc.template select<RC * 16, 1>(j * RC * 16);
        c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
      }
    }
    simd<float, 128> usv = convert<float>(block_load<fp16, 128>(usv_p));
    simd<fp16,  128> dsu = block_load<fp16, 128>(dsu_p);
#pragma unroll
    for (int m = 0; m < RC; ++m) {
      if (t0 + m >= cnt) break;
      simd<float, 128> uv;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        uv.template select<16, 1>(j * 16) = acc.template select<16, 1>((j * RC + m) * 16);
      fwht128(uv);
      uv = uv * kRsqrt128 * usv;
      simd<fp16, 128> z = convert<fp16>(g_act.template select<128, 1>(m * 128) * uv);
      simd<float, 128> dh = convert<float>(z * dsu);
      fwht128(dh);
      simd<fp16, 128> outh = convert<fp16>(dh * kRsqrt128);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        block_store<fp16, 16>(dst_base + (size_t)j * (MBV * 16u) + (size_t)(t0 + m) * 16u,
                              outh.template select<16, 1>(j * 16));
    }
  }

  static ESIMD_INLINE void run(
      const fp16* xh_gu_blk, const uint8_t* exp_base, const int* grp_eid, const int* grp_cnt,
      fp16* xh_d_blk, const uint32_t* n_grps_ptr, int n_grps_arg, int id) {
    int blk = id & 3;
    int g   = id >> 2;
    int ng  = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
    if (g >= ng) return;
    int cnt = grp_cnt[g];
    if (cnt <= 0) return;
    int eid = grp_eid[g];
    const uint8_t* blob = exp_base + (uint64_t)eid * EXP_BLOB_BYTES;
    const uint32_t* tr_g = reinterpret_cast<const uint32_t*>(blob + O_GTR_B);
    const uint32_t* tr_u = reinterpret_cast<const uint32_t*>(blob + O_UTR_B);
    const fp16* gsv_p = reinterpret_cast<const fp16*>(blob + O_GSVH_B) + blk * 128;
    const fp16* usv_p = reinterpret_cast<const fp16*>(blob + O_USVH_B) + blk * 128;
    const fp16* dsu_p = reinterpret_cast<const fp16*>(blob + O_DSUH_B) + blk * 128;
    const fp16* xh_g = xh_gu_blk + (size_t)(g * 2 + 0) * (128u * (size_t)MBV * 16u);
    const fp16* xh_u = xh_gu_blk + (size_t)(g * 2 + 1) * (128u * (size_t)MBV * 16u);
    fp16* dst_base = xh_d_blk + (size_t)g * (32u * (size_t)MBV * 16u)
                   + (size_t)(blk * 8) * ((size_t)MBV * 16u);
    int tile_n0 = blk * 8;
    if (cnt == 1) {
      run_chunk<1>(0, 1, tile_n0, xh_g, xh_u, tr_g, tr_u, gsv_p, usv_p, dsu_p, dst_base);
    } else if (cnt == 2) {
      run_chunk<2>(0, 2, tile_n0, xh_g, xh_u, tr_g, tr_u, gsv_p, usv_p, dsu_p, dst_base);
    } else if (cnt <= 4) {
      run_chunk<4>(0, cnt, tile_n0, xh_g, xh_u, tr_g, tr_u, gsv_p, usv_p, dsu_p, dst_base);
    } else {
      for (int t0 = 0; t0 < cnt; t0 += 4)
        run_chunk<4>(t0, cnt, tile_n0, xh_g, xh_u, tr_g, tr_u, gsv_p, usv_p, dsu_p, dst_base);
    }
    int cnt_pad = (cnt <= 1) ? 1 : ((cnt <= 2) ? 2 : ((cnt <= 4) ? 4 : ((cnt <= 8) ? 8 : 16)));
    if (cnt_pad > MBV) cnt_pad = MBV;
    if (cnt < cnt_pad) {
      simd<fp16, 16> z16 = 0;
      for (int t = cnt; t < cnt_pad; ++t) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          block_store<fp16, 16>(dst_base + (size_t)j * (MBV * 16u) + (size_t)t * 16u, z16);
      }
    }
  }
};

struct EsimdMoeK4GuGrp8SwiGlu {
  const fp16* xh_gu_blk; const uint8_t* exp_base; const int* grp_eid; const int* grp_cnt;
  fp16* xh_d_blk; const uint32_t* n_grps_ptr; int n_grps_arg;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdMoeK4GuGrpSwiGluImpl<8>::run(xh_gu_blk, exp_base, grp_eid, grp_cnt, xh_d_blk, n_grps_ptr, n_grps_arg, it.get_global_id(0));
  }
};

struct EsimdMoeK4GuGrp16SwiGlu {
  const fp16* xh_gu_blk; const uint8_t* exp_base; const int* grp_eid; const int* grp_cnt;
  fp16* xh_d_blk; const uint32_t* n_grps_ptr; int n_grps_arg;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdMoeK4GuGrpSwiGluImpl<16>::run(xh_gu_blk, exp_base, grp_eid, grp_cnt, xh_d_blk, n_grps_ptr, n_grps_arg, it.get_global_id(0));
  }
};

// 5c. Grouped Batched MoE K=4 XMX DPAS (MB=4 for M=2..8 verify/C4; MB=16 & MB=64 for prefill!)
#define DEF_MOE4_GU_GRP(NAME, MBV, NTV) \
struct NAME { \
  const fp16* xh_gu_blk; const uint8_t* exp_base; const int* grp_eid; const int* grp_cnt; \
  float* part_gu; const uint32_t* n_grps_ptr; int n_grps_arg, P; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    constexpr int N_STRIPS = 32 / NTV; \
    int id = it.get_global_id(0); \
    int strip = id % N_STRIPS; \
    int rem   = id / N_STRIPS; \
    int is_up = rem & 1; \
    int rem2  = rem >> 1; \
    int pid   = rem2 % P; \
    int g     = rem2 / P; \
    int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0]; \
    if (g >= ng) return; \
    int cnt = grp_cnt[g]; \
    if (cnt <= 0) return; \
    int eid = grp_eid[g]; \
    const uint32_t* tr = reinterpret_cast<const uint32_t*>( \
        exp_base + (uint64_t)eid * EXP_BLOB_BYTES + (is_up ? O_UTR_B : O_GTR_B)); \
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (128u * (size_t)MBV * 16u); \
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * ((size_t)MBV * 512u); \
    int r0 = (128 * pid) / P; \
    int r1 = (128 * (pid + 1)) / P; \
    EsimdDpasStream<4, MBV, NTV>::run_grp_slice(xh, tr, dst, 32, 512, strip * NTV, r0, r1, cnt); \
  } \
};
#define DEF_MOE4_DN_GRP(NAME, MBV, NTV) \
struct NAME { \
  const fp16* xh_d_blk; const uint8_t* exp_base; const int* grp_eid; const int* grp_cnt; \
  float* part_d; const uint32_t* n_grps_ptr; int n_grps_arg, P; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    constexpr int N_STRIPS = 128 / NTV; \
    int id = it.get_global_id(0); \
    int strip = id % N_STRIPS; \
    int rem   = id / N_STRIPS; \
    int pid   = rem % P; \
    int g     = rem / P; \
    int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0]; \
    if (g >= ng) return; \
    int cnt = grp_cnt[g]; \
    if (cnt <= 0) return; \
    int eid = grp_eid[g]; \
    const uint32_t* tr = reinterpret_cast<const uint32_t*>( \
        exp_base + (uint64_t)eid * EXP_BLOB_BYTES + O_DTR_B); \
    const fp16* xh = xh_d_blk + (size_t)g * (32u * (size_t)MBV * 16u); \
    float* dst = part_d + ((size_t)g * P + pid) * ((size_t)MBV * 2048u); \
    int r0 = (32 * pid) / P; \
    int r1 = (32 * (pid + 1)) / P; \
    EsimdDpasStream<4, MBV, NTV>::run_grp_slice(xh, tr, dst, 128, 2048, strip * NTV, r0, r1, cnt); \
  } \
};
DEF_MOE4_GU_GRP(EsimdMoeK4GuMB4,     4, 2)
DEF_MOE4_DN_GRP(EsimdMoeK4DownMB4,   4, 2)
DEF_MOE4_GU_GRP(EsimdMoeK4GuMB8,     8, 2)
DEF_MOE4_DN_GRP(EsimdMoeK4DownMB8,   8, 2)
DEF_MOE4_GU_GRP(EsimdMoeK4GuMB8NT4,  8, 4)
DEF_MOE4_DN_GRP(EsimdMoeK4DownMB8NT4,8, 4)
DEF_MOE4_GU_GRP(EsimdMoeK4GuGrp16,   16, 2)
DEF_MOE4_DN_GRP(EsimdMoeK4DownGrp16, 16, 2)
DEF_MOE4_GU_GRP(EsimdMoeK4GuGrp16NT4,16, 4)
DEF_MOE4_DN_GRP(EsimdMoeK4DownGrp16NT4,16, 4)
DEF_MOE4_GU_GRP(EsimdMoeK4GuGrp32,   32, 2)
DEF_MOE4_DN_GRP(EsimdMoeK4DownGrp32, 32, 2)
DEF_MOE4_GU_GRP(EsimdMoeK4GuGrp64,   64, 1)
DEF_MOE4_DN_GRP(EsimdMoeK4DownGrp64, 64, 1)

// =========================================================================
// 6. Hardware 2D-Block-Load VNNI FP16 Dense GEMM, GEMV, & Fused GR Up-Mix
// =========================================================================
struct EsimdF16Gemm2D32x32 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, x_is_f32, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 31) >> 5;
    int m_blks  = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0 = nt * 32;
    int m0 = mb * 32;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    int ncols = N_dim - n0; if (ncols > 32) ncols = 32;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 32> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b00 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b10 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<uint32_t, 128> b01 = 0, b11 = 0;
      if (ncols > 16) {
        b01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0 + 16);
        b11 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0 + 16);
      }
      simd<fp16, 256> B0_0 = b00.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_0 = b10.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B0_1 = b01.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_1 = b11.template bit_cast_view<fp16>().read();

      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 128> A0, A1;
        if (x_is_f32) {
          const float* xf = reinterpret_cast<const float*>(X);
          A0 = 0; A1 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0));
              A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0 + 16));
            }
          }
        } else {
          const fp16* xh = reinterpret_cast<const fp16*>(X);
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(xh, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
          A0 = A01.template select<128, 1>(0);
          A1 = A01.template select<128, 1>(128);
        }
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
        }
        if (ncols > 16) {
          auto c = acc.template select<128, 1>((32 + rbase) * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_1, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_1, A1);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int nc = ncols - nj * 16;
      if (nc <= 0) break;
      if (nc > 16) nc = 16;
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>((nj * 32 + m) * 16);
        if (P_split == 1) {
          v = v * scale;
          if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
          else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
          else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        }
        if (nc == 16) block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + nj * 16, v);
        else for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + nj * 16 + n] = v[n];
      }
    }
  }
};

struct EsimdF16Gemm2D64x16 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 15) >> 4;
    int m_blks  = (M + 63) >> 6;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0 = nt * 16;
    int m0 = mb * 64;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 64) mrows = 64;
    int nc = N_dim - n0; if (nc > 16) nc = 16;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 64 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      const fp16* xh = reinterpret_cast<const fp16*>(X);
      for (int rb = 0; rb < 8; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(xh, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
        simd<fp16, 128> A0 = A01.template select<128, 1>(0);
        simd<fp16, 128> A1 = A01.template select<128, 1>(128);
        auto c = acc.template select<128, 1>(rbase * 16);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16);
      if (P_split == 1) {
        v = v * scale;
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      if (nc == 16) block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, v);
      else for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + n] = v[n];
    }
  }
};

struct EsimdF16GemvM1 {
  const fp16* W; const void* X; float* Y; int K_dim, N_dim, x_is_f32, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 7) >> 3;
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    int n0  = nt * 8;
    if (n0 >= N_dim || pid >= P_split) return;
    int nc = N_dim - n0; if (nc > 8) nc = 8;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    simd<float, 32> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    simd<float, 32> a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const float* xf = reinterpret_cast<const float*>(X);
    const fp16*  xh = reinterpret_cast<const fp16*>(X);

    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      simd<float, 32> xv = x_is_f32 ? block_load<float, 32>(xf + k0)
                                    : convert<float>(block_load<fp16, 32>(xh + k0));
      const fp16* wp = W + (size_t)n0 * K_dim + k0;
      a0 += xv * convert<float>(block_load<fp16, 32>(wp));
      if (nc > 1) a1 += xv * convert<float>(block_load<fp16, 32>(wp + 1 * K_dim));
      if (nc > 2) a2 += xv * convert<float>(block_load<fp16, 32>(wp + 2 * K_dim));
      if (nc > 3) a3 += xv * convert<float>(block_load<fp16, 32>(wp + 3 * K_dim));
      if (nc > 4) a4 += xv * convert<float>(block_load<fp16, 32>(wp + 4 * K_dim));
      if (nc > 5) a5 += xv * convert<float>(block_load<fp16, 32>(wp + 5 * K_dim));
      if (nc > 6) a6 += xv * convert<float>(block_load<fp16, 32>(wp + 6 * K_dim));
      if (nc > 7) a7 += xv * convert<float>(block_load<fp16, 32>(wp + 7 * K_dim));
    }

    simd<float, 8> out;
    out[0] = reduce<float>(a0, std::plus<>{});
    out[1] = reduce<float>(a1, std::plus<>{});
    out[2] = reduce<float>(a2, std::plus<>{});
    out[3] = reduce<float>(a3, std::plus<>{});
    out[4] = reduce<float>(a4, std::plus<>{});
    out[5] = reduce<float>(a5, std::plus<>{});
    out[6] = reduce<float>(a6, std::plus<>{});
    out[7] = reduce<float>(a7, std::plus<>{});
    if (P_split == 1) {
      out *= scale;
      if (act_mode == 1)      out = out / (1.0f + sycl::ext::intel::esimd::exp(-out));
      else if (act_mode == 2) out = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-out));
      else if (act_mode == 3) out = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-out));
    }
    float* Ydst = Y + (size_t)pid * (size_t)N_dim + n0;
    if (nc == 8) block_store<float, 8>(Ydst, out);
    else for (int j = 0; j < nc; ++j) Ydst[j] = out[j];
  }
};

// Fused Hardware 2D-Block-Load VNNI GatedResidual Up-Mix for Qwen4-35B-A3B (H=2048, HC_R=256, HC_DIM=8192!)
// Grid 1D = (2048/16 = 128) * ((M+31)/32)
struct EsimdGrUpMix2D32x16 {
  const fp16* hc_up;      // [8192, 256] fp16
  const fp16* t256_f16;   // [M, 256] fp16
  const fp16* normed_f16; // [M, 8192] fp16
  fp16* mixed_out;        // [M, 2048] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int d0 = nt * 16;
    int m0 = mb * 32;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned n_rows_m1  = 8192u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 32 * 16> acc = 0.0f;
      int row_w = h * 2048 + d0;
      for (int k0 = 0; k0 < 256; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx,     row_w);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx + 8, row_w);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + rbase);
          simd<fp16, 128> A0 = A01.template select<128, 1>(0);
          simd<fp16, 128> A1 = A01.template select<128, 1>(128);
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
        }
      }
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, convert<fp16>(v));
    }
  }
};

// Climb 2B: Ultra-Low-GRF High-Occupancy 2D-LSC XMX FP16 GEMM for M <= 8 (8x16 output tile -> ONLY 8 GRFs acc!)
// For HC_R=256, K=8192, P_split=16: gx = 16 * 16 = 256 ultra-light threads saturating all 32 DSSs at peak GDDR6!
struct EsimdF16Gemm2D8x16 {
  const fp16* W; const fp16* X; float* Y; int M, K_dim, N_dim, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 15) >> 4;
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    int n0  = nt * 16;
    if (n0 >= N_dim || pid >= P_split) return;
    int nc = N_dim - n0; if (nc > 16) nc = 16;
    int mrows = M; if (mrows > 8) mrows = 8;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 8 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, 0);
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(0).read());
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(128).read());
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16);
      if (P_split == 1) {
        v = v * scale;
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      if (nc == 16) block_store<float, 16>(Ydst + (size_t)m * N_dim + n0, v);
      else for (int n = 0; n < nc; ++n) Ydst[(size_t)m * N_dim + n0 + n] = v[n];
    }
  }
};

// Climb 2B: Ultra-Low-GRF High-Occupancy GR Up-Mix for M <= 8 (ONLY 16 GRFs total -> 4x Xe2 occupancy!)
// Grid 1D = 128 (H_DIM / 16)
struct EsimdGrUpMix2D8x16 {
  const fp16* hc_up;      // [8192, 256] fp16
  const fp16* t256_f16;   // [M, 256] fp16
  const fp16* normed_f16; // [M, 8192] fp16
  fp16* mixed_out;        // [M, 2048] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int nt = it.get_global_id(0);
    if (nt >= 128) return;
    int d0 = nt * 16;
    int mrows = M; if (mrows > 8) mrows = 8;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned n_rows_m1  = 8192u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 8 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 8 * 16> acc = 0.0f;
      int row_w = h * 2048 + d0;
      for (int k0 = 0; k0 < 256; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx,     row_w);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx + 8, row_w);
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, 0);
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(0).read());
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(128).read());
      }
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)m * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)m * 2048u + d0, convert<fp16>(v));
    }
  }
};

// Climb 8B: Fused HC Down [256, 8192] + HC Inject [4, 8192] 8x16 XMX for M <= 8 (ZERO extra VRAM, kills 80 k_f16_gemm stalls!)
// Grid 1D = ((N_dim/16) + (W_inj ? 1 : 0)) * P_split
struct EsimdF16Gemm2D8x16Inj {
  const fp16* W; const fp16* W_inj; const fp16* X; float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = (N_dim + 15) >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    int mrows = M; if (mrows > 8) mrows = 8;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const bool is_inj = (nt >= n_tiles_w);
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(is_inj ? W_inj : W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = is_inj ? 3u : (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    const int n0 = is_inj ? 0 : (nt * 16);

    simd<float, 8 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, 0);
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(0).read());
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(128).read());
    }
    if (!is_inj) {
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)m * N_dim + n0, acc.template select<16, 1>(m * 16));
    } else {
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)m * 4u, acc.template select<4, 1>(m * 16));
    }
  }
};

// Climb 8B: High-Occupancy Fused HC Down + HC Inject 16x16 XMX for M = 9..64 (4.25x-8.5x more threads than 32x32, ONLY 16 GRFs acc!)
// Grid 1D = ((N_dim/16) + (W_inj ? 1 : 0)) * ((M+15)/16) * P_split
struct EsimdF16Gemm2D16x16Inj {
  const fp16* W; const fp16* W_inj; const fp16* X; float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = (N_dim + 15) >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 16;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const bool is_inj = (nt >= n_tiles_w);
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(is_inj ? W_inj : W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = is_inj ? 3u : (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    const int n0 = is_inj ? 0 : (nt * 16);

    simd<float, 16 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0);
        auto c = acc.template select<128, 1>(0);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
      if (mrows > 8) {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + 8);
        auto c = acc.template select<128, 1>(128);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
    }
    if (!is_inj) {
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
    } else {
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    }
  }
};

// Climb 9B: Bandwidth-Optimal Fused HC Down+Inject 32x16 XMX for M = 17..64 (reads hc.down ONCE at M=32, 2x less GDDR6!)
// Grid 1D = ((N_dim/16) + (W_inj ? 1 : 0)) * ((M+31)/32) * P_split
struct EsimdF16Gemm2D32x16Inj {
  const fp16* W; const fp16* W_inj; const fp16* X; float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = (N_dim + 15) >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 32;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    const bool is_inj = (nt >= n_tiles_w);
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(is_inj ? W_inj : W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = is_inj ? 3u : (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    const int n0 = is_inj ? 0 : (nt * 16);

    simd<float, 32 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
        auto c = acc.template select<128, 1>(rbase * 16);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
    }
    if (!is_inj) {
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
    } else {
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    }
  }
};

// Climb 9B: Single-Kernel High-Occupancy FP32-Exact GR Up-Mix (8 rows/thread -> 256/512/768 threads at M=16/32/48,
// ONLY 16 GRFs total, KILLS all 81 gr_up_sum4 dispatches + 81 barriers, restores 16/16 exact parity!)
// Grid 1D = 128 * ((M + 7) / 8)
struct EsimdGrUpMix2D8x16Batched {
  const fp16* hc_up;      // [8192, 256] fp16
  const fp16* t256_f16;   // [M, 256] fp16
  const fp16* normed_f16; // [M, 8192] fp16
  fp16* mixed_out;        // [M, 2048] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > 8) mrows = 8;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned n_rows_m1  = 8192u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 8 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 8 * 16> acc = 0.0f;
      int row_w = h * 2048 + d0;
      for (int k0 = 0; k0 < 256; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx,     row_w);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx + 8, row_w);
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(0).read());
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(128).read());
      }
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, convert<fp16>(v));
    }
  }
};

// Climb 8B/9: High-Occupancy 4-Stream-Parallel GR Up-Mix 16x16 for M = 9..64 (FP32 tmp_4m -> 16/16 exact parity!)
// Grid 1D = 512 * ((M+15)/16)
struct EsimdGrUpMix2D16x16Split {
  const fp16* hc_up;      // [8192, 256] fp16
  const fp16* t256_f16;   // [M, 256] fp16
  const fp16* normed_f16; // [M, 8192] fp16
  float* tmp_4m;          // [4, M, 2048] fp32
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int h  = (id >> 7) & 3;
    int mb = id >> 9;
    int m0 = mb * 16;
    if (m0 >= M) return;
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned n_rows_m1  = 8192u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 16 * 16> acc = 0.0f;
    int row_w = h * 2048 + d0;
    for (int k0 = 0; k0 < 256; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx,     row_w);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx + 8, row_w);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
        auto c = acc.template select<128, 1>(0);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
      if (mrows > 8) {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + 8);
        auto c = acc.template select<128, 1>(128);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
    }
    float* dst_h = tmp_4m + (size_t)h * (size_t)M * 2048u;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16);
      simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
      block_store<float, 16>(dst_h + (size_t)(m0 + m) * 2048u + d0, sig * nf);
    }
  }
};

// Climb 4B: 4-Stream-Parallel High-Occupancy GR Up-Mix for M <= 8 (512 threads = 16/DSS, ONLY 8 GRFs acc!)
// Writes [4, M, 2048] FP16 into L2-hot scratch -> gr_up_sum4 reduces 4 streams x 0.25f in ~2 us!
// Grid 1D = 512 (128 d-tiles x 4 streams)
struct EsimdGrUpMix2D8x16Split {
  const fp16* hc_up;      // [8192, 256] fp16
  const fp16* t256_f16;   // [M, 256] fp16
  const fp16* normed_f16; // [M, 8192] fp16
  fp16* tmp_4m;           // [4, M, 2048] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    if (id >= 512) return;
    int nt = id & 127;
    int h  = id >> 7;
    int d0 = nt * 16;
    int mrows = M; if (mrows > 8) mrows = 8;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned n_rows_m1  = 8192u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 8 * 16> acc = 0.0f;
    int row_w = h * 2048 + d0;
    for (int k0 = 0; k0 < 256; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx,     row_w);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx + 8, row_w);
      simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, 0);
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(0).read());
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1.template bit_cast_view<fp16>().read(), A01.template select<128, 1>(128).read());
    }
    fp16* dst_h = tmp_4m + (size_t)h * (size_t)M * 2048u;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16);
      simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)m * 8192u + (size_t)row_w));
      block_store<fp16, 16>(dst_h + (size_t)m * 2048u + d0, convert<fp16>(sig * nf));
    }
  }
};
//    Grid 1D = 32 * 32 = 1024 threads (only ~56 GRFs -> ZERO spills!)
// =========================================================================
struct EsimdGdnDeltaPrefill4Fast {
  const float* qkv_norm_m; // [M, 8192] (Q[2048] | K[2048] | V[4096], Q/K already L2-normalized!)
  const float* beta_m;     // [M, 32]   (already sigmoid!)
  const float* g_m;        // [M, 32]   (already exp(-softplus(a+dt_b)*exp(a_log))!)
  float* S_all;            // [32, 128, 128]
  float* out_raw_m;        // [M, 4096]
  int M, write_S;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int vh = id >> 5;
    if (vh >= 32) return;
    int kh = vh >> 1;
    int j0 = cb * 4;

    simd<float, 128> S0, S1, S2, S3;
    float* Sp = S_all + (size_t)vh * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> blk = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(
          Sp, s_bytes_m1, 127u, s_bytes_m1, j0, rb * 32);
      S0.select<32, 1>(rb * 32) = blk.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = blk.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = blk.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = blk.select<32, 1>(96);
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 8192u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 32u + vh];
      float g_h    = g_m[(size_t)m * 32u + vh];

      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});

      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      float d0 = (vv[0] - p0 * g_h) * beta_h;
      float d1 = (vv[1] - p1 * g_h) * beta_h;
      float d2 = (vv[2] - p2 * g_h) * beta_h;
      float d3 = (vv[3] - p3 * g_h) * beta_h;

      S0 = S0 * g_h + kv * d0;
      S1 = S1 * g_h + kv * d1;
      S2 = S2 * g_h + kv * d2;
      S3 = S3 * g_h + kv * d3;

      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 4096u + vh * 128u + j0, outv * kRsqrt128);
    }

    if (write_S) {
      float* Sdst = Sp + j0;
      for (int r = 0; r < 128; ++r) {
        simd<float, 4> row;
        row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
        block_store<float, 4>(Sdst + (size_t)r * 128u, row);
      }
    }
  }
};

// Climb 6B/10A: 100% Register-Resident READ-ONLY ESIMD Multi-Slot GDN DeltaNet (-480 MiB DRAM writes at C=8!)
// Grid 1D = 32 * 32 * C = 1024 * C threads (~56 GRFs -> ZERO spills!)
struct EsimdGdnDeltaMblk4Fast {
  const float* qkv_norm_m; // [C*B, 8192] (Q/K already L2-normalized by k_gdn_prenorm!)
  const float* beta_m;     // [C*B, 32]   (already sigmoid!)
  const float* g_m;        // [C*B, 32]   (already exp(-softplus*ea)!)
  float* S_slots;          // [MAX_SLOTS, 32, 128, 128]
  float* out_raw_m;        // [C*B, 4096]
  const int* slot_arr;     // [C]
  int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int rem = id >> 5;
    int vh = rem & 31;
    int ci = rem >> 5;
    if (ci >= C) return;
    int kh = vh >> 1;
    int j0 = cb * 4;
    int sl = slot_arr[ci];

    simd<float, 128> S0, S1, S2, S3;
    float* Sp = S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> blk = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(
          Sp, s_bytes_m1, 127u, s_bytes_m1, j0, rb * 32);
      S0.select<32, 1>(rb * 32) = blk.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = blk.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = blk.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = blk.select<32, 1>(96);
    }

    int m0 = ci * B;
    for (int t = 0; t < B; ++t) {
      int m = m0 + t;
      const float* qkv = qkv_norm_m + (size_t)m * 8192u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 32u + vh];
      float g_h    = g_m[(size_t)m * 32u + vh];

      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});

      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      float d0 = (vv[0] - p0 * g_h) * beta_h;
      float d1 = (vv[1] - p1 * g_h) * beta_h;
      float d2 = (vv[2] - p2 * g_h) * beta_h;
      float d3 = (vv[3] - p3 * g_h) * beta_h;

      S0 = S0 * g_h + kv * d0;
      S1 = S1 * g_h + kv * d1;
      S2 = S2 * g_h + kv * d2;
      S3 = S3 * g_h + kv * d3;

      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 4096u + vh * 128u + j0, outv * kRsqrt128);
    }
  }
};

static ESIMD_INLINE float bf16_u16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  return sycl::bit_cast<float>(u);
}

// Climb 6B: 100% Register-Resident ESIMD Single-Slot GDN Rollback Replay (1R + 1W of S!)
// Grid 1D = 32 * 32 = 1024 threads
struct EsimdGdnDeltaReplay4Fast {
  const float* S_bak;      // [32, 128, 128]
  const float* qkv_m;      // [n_keep, 8192] (raw SiLU'd QKV; K is L2-normalized inside!)
  const float* b_in_m;     // [n_keep, 32]
  const float* a_in_m;     // [n_keep, 32]
  const uint16_t* dt_bias; // [32] BF16
  const uint16_t* a_log;   // [32] BF16
  float* S_all;            // [32, 128, 128]
  int n_keep;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int vh = id >> 5;
    if (vh >= 32) return;
    int kh = vh >> 1;
    int j0 = cb * 4;

    simd<float, 128> S0, S1, S2, S3;
    const float* Sb = S_bak + (size_t)vh * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> blk = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(
          Sb, s_bytes_m1, 127u, s_bytes_m1, j0, rb * 32);
      S0.select<32, 1>(rb * 32) = blk.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = blk.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = blk.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = blk.select<32, 1>(96);
    }

    float dt_b = bf16_u16_to_f32(dt_bias[vh]);
    float ea   = sycl::ext::intel::esimd::exp(bf16_u16_to_f32(a_log[vh]));
    for (int m = 0; m < n_keep; ++m) {
      const float* qkv = qkv_m + (size_t)m * 8192u;
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float kn = reduce<float>(kv * kv, std::plus<>{});
      kv = kv * sycl::ext::intel::esimd::rsqrt(kn + 1e-6f);

      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-b_in_m[(size_t)m * 32u + vh]));
      float av = a_in_m[(size_t)m * 32u + vh] + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * ea);

      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});

      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      float d0 = (vv[0] - p0 * g_h) * beta_h;
      float d1 = (vv[1] - p1 * g_h) * beta_h;
      float d2 = (vv[2] - p2 * g_h) * beta_h;
      float d3 = (vv[3] - p3 * g_h) * beta_h;

      S0 = S0 * g_h + kv * d0;
      S1 = S1 * g_h + kv * d1;
      S2 = S2 * g_h + kv * d2;
      S3 = S3 * g_h + kv * d3;
    }

    float* Sdst = S_all + (size_t)vh * 16384u + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sdst + (size_t)r * 128u, row);
    }
  }
};

// Climb 6B: 100% Register-Resident ESIMD Multi-Slot GDN Rollback Replay (skips slots with nacc >= B!)
// Grid 1D = 32 * 32 * C = 1024 * C threads
struct EsimdGdnDeltaReplayMblk4Fast {
  const float* S_bak_slots; // [MAX_SLOTS, 32, 128, 128]
  const float* qkv_m;       // [C*B, 8192]
  const float* b_in_m;      // [C*B, 32]
  const float* a_in_m;      // [C*B, 32]
  const uint16_t* dt_bias;  // [32] BF16
  const uint16_t* a_log;    // [32] BF16
  float* S_slots;           // [MAX_SLOTS, 32, 128, 128]
  const int* slot_arr;      // [C]
  const int* nacc_arr;      // [C]
  int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int rem = id >> 5;
    int vh = rem & 31;
    int ci = rem >> 5;
    if (ci >= C) return;
    int na = nacc_arr[ci];
    if (na <= 0) return;
    int kh = vh >> 1;
    int j0 = cb * 4;
    int sl = slot_arr[ci];

    simd<float, 128> S0, S1, S2, S3;
    const float* Sb = S_bak_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    const unsigned s_bytes_m1 = 128u * 4u - 1u;
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      simd<float, 128> blk = exp_esimd::lsc_load_2d<float, 4, 32, 1, true, false>(
          Sb, s_bytes_m1, 127u, s_bytes_m1, j0, rb * 32);
      S0.select<32, 1>(rb * 32) = blk.select<32, 1>(0);
      S1.select<32, 1>(rb * 32) = blk.select<32, 1>(32);
      S2.select<32, 1>(rb * 32) = blk.select<32, 1>(64);
      S3.select<32, 1>(rb * 32) = blk.select<32, 1>(96);
    }

    float dt_b = bf16_u16_to_f32(dt_bias[vh]);
    float ea   = sycl::ext::intel::esimd::exp(bf16_u16_to_f32(a_log[vh]));
    int m0 = ci * B;
    for (int t = 0; t < na; ++t) {
      int m = m0 + t;
      const float* qkv = qkv_m + (size_t)m * 8192u;
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float kn = reduce<float>(kv * kv, std::plus<>{});
      kv = kv * sycl::ext::intel::esimd::rsqrt(kn + 1e-6f);

      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-b_in_m[(size_t)m * 32u + vh]));
      float av = a_in_m[(size_t)m * 32u + vh] + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * ea);

      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});

      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      float d0 = (vv[0] - p0 * g_h) * beta_h;
      float d1 = (vv[1] - p1 * g_h) * beta_h;
      float d2 = (vv[2] - p2 * g_h) * beta_h;
      float d3 = (vv[3] - p3 * g_h) * beta_h;

      S0 = S0 * g_h + kv * d0;
      S1 = S1 * g_h + kv * d1;
      S2 = S2 * g_h + kv * d2;
      S3 = S3 * g_h + kv * d3;
    }

    float* Sdst = S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sdst + (size_t)r * 128u, row);
    }
  }
};

// Climb 11A: BF16-Stored / FP32-Computed ESIMD GDN DeltaNet Kernels (2x less S_pool DRAM = -2.5..3.5ms @ C8!)
// Climb 12A: Transposed [vh, v(128), k(128)] BF16 S_pool -> 4x contiguous 256B block_load & block_store
//            (replaces 128 scattered 8-byte scalar stores = 32x fewer write txns, 100% bit-exact RNE BF16!)
static ESIMD_INLINE void load_s4_bf16(const uint16_t* Sp, int j0,
                                      simd<float, 128>& S0, simd<float, 128>& S1,
                                      simd<float, 128>& S2, simd<float, 128>& S3) {
  auto cvt = [](simd<uint16_t, 128> h) -> simd<float, 128> {
    simd<uint32_t, 128> u = convert<uint32_t>(h) << 16;
    return u.template bit_cast_view<float>().read();
  };
  S0 = cvt(block_load<uint16_t, 128>(Sp + (size_t)(j0 + 0) * 128u));
  S1 = cvt(block_load<uint16_t, 128>(Sp + (size_t)(j0 + 1) * 128u));
  S2 = cvt(block_load<uint16_t, 128>(Sp + (size_t)(j0 + 2) * 128u));
  S3 = cvt(block_load<uint16_t, 128>(Sp + (size_t)(j0 + 3) * 128u));
}

static ESIMD_INLINE void store_s4_bf16(uint16_t* Sp, int j0,
                                       const simd<float, 128>& S0, const simd<float, 128>& S1,
                                       const simd<float, 128>& S2, const simd<float, 128>& S3) {
  auto st = [](uint16_t* dst, simd<float, 128> s) {
    simd<uint32_t, 128> u = s.template bit_cast_view<uint32_t>().read();
    u += 0x7FFFu + ((u >> 16) & 1u);
    simd<uint16_t, 128> h = convert<uint16_t>(u >> 16);
    block_store<uint16_t, 128>(dst, h);
  };
  st(Sp + (size_t)(j0 + 0) * 128u, S0);
  st(Sp + (size_t)(j0 + 1) * 128u, S1);
  st(Sp + (size_t)(j0 + 2) * 128u, S2);
  st(Sp + (size_t)(j0 + 3) * 128u, S3);
}

struct EsimdGdnDeltaPrefill4FastBf16 {
  const float* qkv_norm_m; const float* beta_m; const float* g_m;
  uint16_t* S_all; float* out_raw_m; int M, write_S;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int vh = id >> 5;
    if (vh >= 32) return;
    int kh = vh >> 1; int j0 = cb * 4;
    simd<float, 128> S0, S1, S2, S3;
    uint16_t* Sp = S_all + (size_t)vh * 16384u;
    load_s4_bf16(Sp, j0, S0, S1, S2, S3);
    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 8192u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 32u + vh];
      float g_h    = g_m[(size_t)m * 32u + vh];
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 4096u + vh * 128u + j0, outv * kRsqrt128);
    }
    if (write_S) store_s4_bf16(Sp, j0, S0, S1, S2, S3);
  }
};

struct EsimdGdnDeltaMblk4FastBf16 {
  const float* qkv_norm_m; const float* beta_m; const float* g_m;
  const uint16_t* S_slots; float* out_raw_m; const int* slot_arr; int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int rem = id >> 5; int vh = rem & 31; int ci = rem >> 5;
    if (ci >= C) return;
    int kh = vh >> 1; int j0 = cb * 4; int sl = slot_arr[ci];
    simd<float, 128> S0, S1, S2, S3;
    const uint16_t* Sp = S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    load_s4_bf16(Sp, j0, S0, S1, S2, S3);
    int m0 = ci * B;
    for (int t = 0; t < B; ++t) {
      int m = m0 + t;
      const float* qkv = qkv_norm_m + (size_t)m * 8192u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 32u + vh];
      float g_h    = g_m[(size_t)m * 32u + vh];
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 4096u + vh * 128u + j0, outv * kRsqrt128);
    }
  }
};

struct EsimdGdnDeltaReplay4FastBf16 {
  const uint16_t* S_bak; const float* qkv_m; const float* b_in_m; const float* a_in_m;
  const uint16_t* dt_bias; const uint16_t* a_log; uint16_t* S_all; int n_keep;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int vh = id >> 5;
    if (vh >= 32) return;
    int kh = vh >> 1; int j0 = cb * 4;
    simd<float, 128> S0, S1, S2, S3;
    load_s4_bf16(S_bak + (size_t)vh * 16384u, j0, S0, S1, S2, S3);
    float dt_b = bf16_u16_to_f32(dt_bias[vh]);
    float ea   = sycl::ext::intel::esimd::exp(bf16_u16_to_f32(a_log[vh]));
    for (int m = 0; m < n_keep; ++m) {
      const float* qkv = qkv_m + (size_t)m * 8192u;
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      kv = kv * sycl::ext::intel::esimd::rsqrt(reduce<float>(kv * kv, std::plus<>{}) + 1e-6f);
      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-b_in_m[(size_t)m * 32u + vh]));
      float av = a_in_m[(size_t)m * 32u + vh] + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * ea);
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
    }
    store_s4_bf16(S_all + (size_t)vh * 16384u, j0, S0, S1, S2, S3);
  }
};

struct EsimdGdnDeltaReplayMblk4FastBf16 {
  const uint16_t* S_bak_slots; const float* qkv_m; const float* b_in_m; const float* a_in_m;
  const uint16_t* dt_bias; const uint16_t* a_log; uint16_t* S_slots;
  const int* slot_arr; const int* nacc_arr; int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int rem = id >> 5; int vh = rem & 31; int ci = rem >> 5;
    if (ci >= C) return;
    int na = nacc_arr[ci];
    if (na <= 0) return;
    int kh = vh >> 1; int j0 = cb * 4; int sl = slot_arr[ci];
    simd<float, 128> S0, S1, S2, S3;
    load_s4_bf16(S_bak_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u, j0, S0, S1, S2, S3);
    float dt_b = bf16_u16_to_f32(dt_bias[vh]);
    float ea   = sycl::ext::intel::esimd::exp(bf16_u16_to_f32(a_log[vh]));
    int m0 = ci * B;
    for (int t = 0; t < na; ++t) {
      int m = m0 + t;
      const float* qkv = qkv_m + (size_t)m * 8192u;
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      kv = kv * sycl::ext::intel::esimd::rsqrt(reduce<float>(kv * kv, std::plus<>{}) + 1e-6f);
      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-b_in_m[(size_t)m * 32u + vh]));
      float av = a_in_m[(size_t)m * 32u + vh] + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * ea);
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
    }
    store_s4_bf16(S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u, j0, S0, S1, S2, S3);
  }
};

// Climb 11B: Write-through BF16 GDN DeltaNet for Batched Short-Prompt Prefill (exact len_arr[ci]!)
struct EsimdGdnDeltaMblk4FastBf16Wr {
  const float* qkv_norm_m; const float* beta_m; const float* g_m;
  uint16_t* S_slots; float* out_raw_m; const int* slot_arr; const int* len_arr; int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int rem = id >> 5; int vh = rem & 31; int ci = rem >> 5;
    if (ci >= C) return;
    int L = len_arr[ci];
    if (L <= 0) return;
    int kh = vh >> 1; int j0 = cb * 4; int sl = slot_arr[ci];
    simd<float, 128> S0, S1, S2, S3;
    uint16_t* Sp = S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    load_s4_bf16(Sp, j0, S0, S1, S2, S3);
    int m0 = ci * B;
    for (int t = 0; t < L; ++t) {
      int m = m0 + t;
      const float* qkv = qkv_norm_m + (size_t)m * 8192u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 32u + vh];
      float g_h    = g_m[(size_t)m * 32u + vh];
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 4096u + vh * 128u + j0, outv * kRsqrt128);
    }
    store_s4_bf16(Sp, j0, S0, S1, S2, S3);
  }
};

// =========================================================================
// 8. QSA Block-4 Sparse Indexer 4-Head Shared-K XMX DPAS Scorer (FP16 & FP32 out!)
//    Works up to full 1,048,576 tokens (262,144 blocks)!
//    Grid 1D = ((n_blk_max + 15) / 16) * ((M_slice + 7) / 8)
// =========================================================================
struct EsimdIdxScoreDpas8x16H4F16 {
  const fp16* idx_q_m;      // [C, 4, 128] fp16
  const fp16* idx_k_pool;   // [max_blocks, 128] fp16
  fp16* scores_m;           // [M_slice, max_blocks] fp16
  int M_slice, q_off, n_blk_max, max_blocks;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int b_tiles = (n_blk_max + 15) >> 4;
    int bt = id % b_tiles;
    int mb = id / b_tiles;
    int b0 = bt * 16;
    int m0 = mb * 8;
    if (m0 >= M_slice || b0 >= n_blk_max) return;
    int mrows = M_slice - m0; if (mrows > 8) mrows = 8;
    int nb = n_blk_max - b0; if (nb > 16) nb = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_blk_max - 1);

    simd<float, 128> acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k0 = 0; k0 < 128; k0 += 16) {
      simd<uint32_t, 128> bk = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, k0 >> 1, b0);
      simd<fp16, 256> B0 = bk.template bit_cast_view<fp16>().read();
      #define DO_IDX_H(H, ACC) do { \
        simd<fp16, 128> A0 = 0; \
        for (int m = 0; m < 8; ++m) \
          if (m < mrows) A0.template select<16, 1>(m * 16) = block_load<fp16, 16>(idx_q_m + ((size_t)(q_off + m0 + m) * 4u + (size_t)(H)) * 128u + k0); \
        (ACC) = xmx::dpas<8, 8, float, float, fp16, fp16>((ACC), B0, A0); \
      } while (0)
      DO_IDX_H(0, acc0); DO_IDX_H(1, acc1); DO_IDX_H(2, acc2); DO_IDX_H(3, acc3);
      #undef DO_IDX_H
    }
    simd<float, 128> total = (sycl::ext::intel::esimd::max<float>(acc0, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc1, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc2, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc3, 0.0f)) * kRsqrt128;
    total = sycl::ext::intel::esimd::min<float>(total, 65000.0f);
    for (int m = 0; m < mrows; ++m) {
      simd<fp16, 16> vh = convert<fp16>(total.template select<16, 1>(m * 16).read());
      if (nb == 16) block_store<fp16, 16>(scores_m + (size_t)(m0 + m) * (size_t)max_blocks + b0, vh);
      else for (int b = 0; b < nb; ++b) scores_m[(size_t)(m0 + m) * (size_t)max_blocks + b0 + b] = vh[b];
    }
  }
};

// =========================================================================
// 9. Qwen4 GQA-8 Xe2 XMX DPAS Q8_0 Flash-QSA Attention!
//    ALL 8 Q heads per KV head fit in ONE single dpas<8, 8>!!
//    Grid 1D: gx = 2 * M_slice * 8, lx = 8 (8 threads share 1 Xe-core L1$ for same (ms, kvh)!)
// =========================================================================
struct EsimdQsaAttnGqa8Dpas {
  const float*   q_in_m;        // [C, 16, 256] fp32
  const float*   g_in_m;        // [C, 16, 256] fp32
  const uint8_t* k_cache_q8;    // [max_ctx, 2, 272]
  const uint8_t* v_cache_q8;    // [max_ctx, 2, 272]
  const int*     sel_blocks_m;  // [M_slice, 512] or nullptr
  fp16*          o_fp16_m;      // [C, 16, 256] fp16
  const int*     pos_ptr;       // [1] or nullptr
  int pos_add, q_off, use_sparse, M_slice;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id  = it.get_global_id(0);
    int vb  = id & 7;      // 0..7 -> ONE 32-dim Q8 block of V (d0 = vb*32 .. vb*32+31)!
    int wg  = id >> 3;     // 0 .. 2*M_slice - 1
    int kvh = wg & 1;      // 0 or 1
    int ms  = wg >> 1;     // 0 .. M_slice - 1
    if (ms >= M_slice) return;
    int qh0 = kvh * 8;
    int m   = q_off + ms;
    int pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + ms;
    int seq_len = pos + 1;

    constexpr float QSC = 0.0625f * 1.4426950408889634f; // 1/sqrt(256) * log2(e)
    const float* qb = q_in_m + ((size_t)m * 16u + (size_t)qh0) * 256u;

    // ALL 8 Q heads x 32 V-dims = only 16 GRFs!
    simd<float, 128> O0 = 0.0f, O1 = 0.0f;
    simd<float, 8> m_max = -1e30f;
    simd<float, 8> l_sum = 0.0f;

    int is_sp   = (use_sparse && (pos / 4) > 512) ? 1 : 0;
    int tail0   = (pos / 4) * 4;
    int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
    const int* sb = sel_blocks_m + (size_t)ms * 512u;

    for (int si0 = 0; si0 < n_steps; si0 += 16) {
      int n_valid = n_steps - si0;
      if (n_valid > 16) n_valid = 16;
      simd<uint32_t, 16> kv_off;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int si = (j < n_valid) ? (si0 + j) : si0;
        int t  = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
        kv_off[j] = ((uint32_t)t * 2u + (uint32_t)kvh) * 272u;
      }

      // Phase A: Q[8, 256] @ K[16, 256]^T in ONE single dpas<8, 8> per 16-dim K-slice!
      simd<float, 128> S = 0.0f;
      for (int blk = 0; blk < 8; ++blk) {
        simd<uint32_t, 128> B0_32, B1_32;
        for (int j = 0; j < 16; ++j) {
          const uint8_t* kp = k_cache_q8 + (size_t)uint32_t(kv_off[j]);
          fp16 sc = *reinterpret_cast<const fp16*>(kp + 256u + blk * 2);
          simd<int8_t, 32> kq = block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(kp + blk * 32));
          simd<fp16, 32> kf = convert<fp16>(kq) * sc;
          simd<uint32_t, 16> k32 = kf.template bit_cast_view<uint32_t>().read();
          B0_32.template select<8, 16>(j) = k32.template select<8, 1>(0);
          B1_32.template select<8, 16>(j) = k32.template select<8, 1>(8);
        }
        simd<fp16, 256> B0 = B0_32.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = B1_32.template bit_cast_view<fp16>().read();
        simd<fp16, 128> A0, A1;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
          simd<fp16, 32> qf = convert<fp16>(block_load<float, 32>(qb + (size_t)h * 256u + blk * 32) * QSC);
          A0.template select<16, 1>(h * 16) = qf.template select<16, 1>(0);
          A1.template select<16, 1>(h * 16) = qf.template select<16, 1>(16);
        }
        S = xmx::dpas<8, 8, float, float, fp16, fp16>(S, B0, A0);
        S = xmx::dpas<8, 8, float, float, fp16, fp16>(S, B1, A1);
      }

      // Phase B: Online Softmax across 16 KV tokens -> P[8, 16] fp16
      simd_mask<16> valid_m = 1;
      if (n_valid < 16) {
        simd<int, 16> jidx(0, 1);
        valid_m = (jidx < n_valid);
      }
      simd<fp16, 128> P_h = 0;
#pragma unroll
      for (int h = 0; h < 8; ++h) {
        simd<float, 16> s = S.template select<16, 1>(h * 16);
        if (n_valid < 16) s.merge(-1e30f, !valid_m);
        float tmax = hmax<float>(s);
        float mh = m_max[h];
        if (tmax > mh) {
          float al = sycl::ext::intel::esimd::exp2(mh - tmax);
          l_sum[h] = float(l_sum[h]) * al;
          O0.template select<16, 1>(h * 16) *= al;
          O1.template select<16, 1>(h * 16) *= al;
          mh = tmax;
          m_max[h] = mh;
        }
        simd<float, 16> p = sycl::ext::intel::esimd::exp2(s - mh);
        if (n_valid < 16) p.merge(0.0f, !valid_m);
        l_sum[h] = float(l_sum[h]) + reduce<float>(p, std::plus<>{});
        P_h.template select<16, 1>(h * 16) = convert<fp16>(p);
      }

      // Phase C: Load ONLY 1 Q8 V-block (32 dims) ONCE for ALL 8 Q heads -> 2 XMX DPAS calls!
      simd<fp16, 256> BV0, BV1;
#pragma unroll
      for (int kp = 0; kp < 8; ++kp) {
        const uint8_t* vp0 = v_cache_q8 + (size_t)uint32_t(kv_off[kp * 2]);
        const uint8_t* vp1 = v_cache_q8 + (size_t)uint32_t(kv_off[kp * 2 + 1]);
        fp16 sc0 = *reinterpret_cast<const fp16*>(vp0 + 256u + vb * 2);
        fp16 sc1 = *reinterpret_cast<const fp16*>(vp1 + 256u + vb * 2);
        simd<fp16, 32> v0 = convert<fp16>(block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(vp0 + vb * 32))) * sc0;
        simd<fp16, 32> v1 = convert<fp16>(block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(vp1 + vb * 32))) * sc1;
        BV0.template select<16, 2>(kp * 32 + 0) = v0.template select<16, 1>(0);
        BV0.template select<16, 2>(kp * 32 + 1) = v1.template select<16, 1>(0);
        BV1.template select<16, 2>(kp * 32 + 0) = v0.template select<16, 1>(16);
        BV1.template select<16, 2>(kp * 32 + 1) = v1.template select<16, 1>(16);
      }
      O0 = xmx::dpas<8, 8, float, float, fp16, fp16>(O0, BV0, P_h);
      O1 = xmx::dpas<8, 8, float, float, fp16, fp16>(O1, BV1, P_h);
    }

    int d0 = vb * 32;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      float il = 1.0f / float(l_sum[h]);
      const float* gp = g_in_m   + ((size_t)m * 16u + (size_t)(qh0 + h)) * 256u + d0;
      fp16*        op = o_fp16_m + ((size_t)m * 16u + (size_t)(qh0 + h)) * 256u + d0;
      simd<float, 16> g0 = block_load<float, 16>(gp + 0);
      simd<float, 16> g1 = block_load<float, 16>(gp + 16);
      simd<float, 16> o0 = O0.template select<16, 1>(h * 16);
      simd<float, 16> o1 = O1.template select<16, 1>(h * 16);
      block_store<fp16, 16>(op + 0,  convert<fp16>(o0 * il / (1.0f + sycl::ext::intel::esimd::exp(-g0))));
      block_store<fp16, 16>(op + 16, convert<fp16>(o1 * il / (1.0f + sycl::ext::intel::esimd::exp(-g1))));
    }
  }
};

// =========================================================================
// Kernel Registration Entry Points (one per -DK_<NAME> build)
// =========================================================================
#define REGISTER_K(NAME) \
extern "C" void launch_##NAME(sycl::queue& q, const NAME& k) { \
  q.parallel_for<NAME>(sycl::nd_range<1>(1, 1), k); \
}

// =========================================================================
// 9. Climb 7: Contiguous VNNI-Packed Per-Row Q8 (INT8) XMX GEMM & GR Up-Mix
//    Cuts 81x HC (680->340 MB) & 5x DFlash2 (250->125 MB) VRAM & BW in HALF!
//    W_q8 layout: [N/16, K/16, 256] int8_t (exact XMX B-tile VNNI order:
//      idx = (d*16 + r)*2 + p for d=0..7, r=0..15, p=0..1; K % 32 == 0, N % 16 == 0)
//    W_sc layout: [N] float (per-row scale)
// =========================================================================
struct EsimdQ8Gemm8x16 {
  const int8_t* W_q8; const float* W_sc; const fp16* X; float* Y;
  int M, K_dim, N_dim, act_mode; float scale; int P_split;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_q8, const float* W_sc, const fp16* X, float* Y,
      int M, int K_dim, int N_dim, int act_mode, float scale, int P_split,
      int nt, int pid) {
    int n0 = nt * 16;
    int tk_tot = K_dim >> 4;
    int k32_tot = K_dim >> 5;
    int kt0 = ((k32_tot * pid) / P_split) << 1;
    int kt1 = ((k32_tot * (pid + 1)) / P_split) << 1;

    const unsigned k_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    const int8_t* wp_base = W_q8 + (size_t)nt * (size_t)tk_tot * 256u;

    simd<float, RC * 16> acc = 0.0f;
    for (int kt = kt0; kt < kt1; kt += 2) {
      int k0 = kt << 4;
      const int8_t* wp = wp_base + (size_t)kt * 256u;
      simd<int8_t, 256> bi0 = block_load<int8_t, 256>(wp);
      simd<int8_t, 256> bi1 = block_load<int8_t, 256>(wp + 256u);
      simd<fp16, 256> B0 = convert<fp16>(bi0);
      simd<fp16, 256> B1 = convert<fp16>(bi1);
      if constexpr (RC == 1) {
        simd<fp16, 32> A01 = block_load<fp16, 32>(X + k0);
        acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B0, A01.template select<16, 1>(0).read());
        acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B1, A01.template select<16, 1>(16).read());
      } else {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, 0);
        acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B0, A01.template select<RC * 16, 1>(0).read());
        acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B1, A01.template select<RC * 16, 1>(128).read());
      }
    }
    simd<float, 16> sc = block_load<float, 16>(W_sc + n0);
    if (P_split == 1) sc *= scale;
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    int mrows = M; if (mrows > RC) mrows = RC;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16) * sc;
      if (P_split == 1) {
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      block_store<float, 16>(Ydst + (size_t)m * N_dim + n0, v);
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 4;
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    if (M == 1)      run_rc<1>(W_q8, W_sc, X, Y, M, K_dim, N_dim, act_mode, scale, P_split, nt, pid);
    else if (M <= 4) run_rc<4>(W_q8, W_sc, X, Y, M, K_dim, N_dim, act_mode, scale, P_split, nt, pid);
    else             run_rc<8>(W_q8, W_sc, X, Y, M, K_dim, N_dim, act_mode, scale, P_split, nt, pid);
  }
};

struct EsimdQ8Gemm16x16 {
  const int8_t* W_q8; const float* W_sc; const fp16* X; float* Y;
  int M, K_dim, N_dim, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 4;
    int m_blks  = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0  = nt * 16;
    int m0  = mb * 16;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    int tk_tot  = K_dim >> 4;
    int k32_tot = K_dim >> 5;
    int kt0 = ((k32_tot * pid) / P_split) << 1;
    int kt1 = ((k32_tot * (pid + 1)) / P_split) << 1;

    const unsigned k_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    const int8_t* wp_base = W_q8 + (size_t)nt * (size_t)tk_tot * 256u;

    simd<float, 16 * 16> acc = 0.0f;
    for (int kt = kt0; kt < kt1; kt += 2) {
      int k0 = kt << 4;
      const int8_t* wp = wp_base + (size_t)kt * 256u;
      simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp));
      simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp + 256u));
      {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
        auto c = acc.template select<128, 1>(0);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
      if (mrows > 8) {
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + 8);
        auto c = acc.template select<128, 1>(128);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
      }
    }
    simd<float, 16> sc = block_load<float, 16>(W_sc + n0);
    if (P_split == 1) sc *= scale;
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16) * sc;
      if (P_split == 1) {
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, v);
    }
  }
};

struct EsimdQ8Gemm32x32 {
  const int8_t* W_q8; const float* W_sc; const fp16* X; float* Y;
  int M, K_dim, N_dim, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles32 = N_dim >> 5;
    int m_blks = (M + 31) >> 5;
    int nt32 = id % n_tiles32;
    int rem  = id / n_tiles32;
    int mb   = rem % m_blks;
    int pid  = rem / m_blks;
    int n0 = nt32 * 32;
    int m0 = mb * 32;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    int tk_tot = K_dim >> 4;
    int k32_tot = K_dim >> 5;
    int kt0 = ((k32_tot * pid) / P_split) << 1;
    int kt1 = ((k32_tot * (pid + 1)) / P_split) << 1;

    const unsigned k_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    const int8_t* wp0_base = W_q8 + (size_t)(nt32 * 2 + 0) * (size_t)tk_tot * 256u;
    const int8_t* wp1_base = W_q8 + (size_t)(nt32 * 2 + 1) * (size_t)tk_tot * 256u;

    simd<float, 32 * 32> acc = 0.0f;
    for (int kt = kt0; kt < kt1; kt += 2) {
      int k0 = kt << 4;
      simd<fp16, 256> B00 = convert<fp16>(block_load<int8_t, 256>(wp0_base + (size_t)kt * 256u));
      simd<fp16, 256> B10 = convert<fp16>(block_load<int8_t, 256>(wp0_base + (size_t)(kt + 1) * 256u));
      simd<fp16, 256> B01 = convert<fp16>(block_load<int8_t, 256>(wp1_base + (size_t)kt * 256u));
      simd<fp16, 256> B11 = convert<fp16>(block_load<int8_t, 256>(wp1_base + (size_t)(kt + 1) * 256u));
      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + rbase);
        simd<fp16, 128> A0 = A01.template select<128, 1>(0);
        simd<fp16, 128> A1 = A01.template select<128, 1>(128);
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B00, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B10, A1);
        }
        {
          auto c = acc.template select<128, 1>((32 + rbase) * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B01, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B11, A1);
        }
      }
    }
    simd<float, 16> sc0 = block_load<float, 16>(W_sc + n0);
    simd<float, 16> sc1 = block_load<float, 16>(W_sc + n0 + 16);
    if (P_split == 1) { sc0 *= scale; sc1 *= scale; }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v0 = acc.template select<16, 1>(m * 16) * sc0;
      simd<float, 16> v1 = acc.template select<16, 1>((32 + m) * 16) * sc1;
      if (P_split == 1) {
        if (act_mode == 1) {
          v0 = v0 / (1.0f + sycl::ext::intel::esimd::exp(-v0));
          v1 = v1 / (1.0f + sycl::ext::intel::esimd::exp(-v1));
        } else if (act_mode == 2) {
          v0 = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v0));
          v1 = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v1));
        } else if (act_mode == 3) {
          v0 = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v0));
          v1 = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v1));
        }
      }
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,      v0);
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + 16, v1);
    }
  }
};

struct EsimdGrUpMixQ8_8x16 {
  const int8_t* hc_up_q8; // [512, 16, 256] int8_t (8192/16 x 256/16)
  const float*  hc_up_sc; // [8192] float
  const fp16*   t256_f16; // [M, 256] fp16
  const fp16*   normed_f16; // [M, 8192] fp16
  fp16*         mixed_out;  // [M, 2048] fp16
  int M;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* hc_up_q8, const float* hc_up_sc,
      const fp16* t256_f16, const fp16* normed_f16, fp16* mixed_out, int M, int nt) {
    int d0 = nt * 16;
    int mrows = M; if (mrows > RC) mrows = RC;
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, RC * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int row_w = h * 2048 + d0;
      int n_tile = row_w >> 4;
      const int8_t* wp_base = hc_up_q8 + (size_t)n_tile * 16u * 256u;
      simd<float, RC * 16> acc = 0.0f;
      for (int kt = 0; kt < 16; kt += 2) {
        int k0 = kt << 4;
        simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp_base + (size_t)kt * 256u));
        simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp_base + (size_t)(kt + 1) * 256u));
        if constexpr (RC == 1) {
          simd<fp16, 32> A01 = block_load<fp16, 32>(t256_f16 + k0);
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B0, A01.template select<16, 1>(0).read());
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B1, A01.template select<16, 1>(16).read());
        } else {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, 0);
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B0, A01.template select<RC * 16, 1>(0).read());
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B1, A01.template select<RC * 16, 1>(128).read());
        }
      }
      simd<float, 16> sc = block_load<float, 16>(hc_up_sc + row_w);
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16) * sc;
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)m * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)m * 2048u + d0, convert<fp16>(v));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int nt = it.get_global_id(0);
    if (nt >= 128) return;
    if (M == 1)      run_rc<1>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt);
    else if (M <= 4) run_rc<4>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt);
    else             run_rc<8>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt);
  }
};

struct EsimdGrUpMixQ8_32x16 {
  const int8_t* hc_up_q8;   // [512, 16, 256] int8_t
  const float*  hc_up_sc;   // [8192] float
  const fp16*   t256_f16;   // [M, 256] fp16
  const fp16*   normed_f16; // [M, 8192] fp16
  fp16*         mixed_out;  // [M, 2048] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int d0 = nt * 16;
    int m0 = mb * 32;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int row_w = h * 2048 + d0;
      int n_tile = row_w >> 4;
      const int8_t* wp_base = hc_up_q8 + (size_t)n_tile * 16u * 256u;
      simd<float, 32 * 16> acc = 0.0f;
      for (int kt = 0; kt < 16; kt += 2) {
        int k0 = kt << 4;
        simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp_base + (size_t)kt * 256u));
        simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp_base + (size_t)(kt + 1) * 256u));
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + rbase);
          simd<fp16, 128> A0 = A01.template select<128, 1>(0);
          simd<fp16, 128> A1 = A01.template select<128, 1>(128);
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
        }
      }
      simd<float, 16> sc = block_load<float, 16>(hc_up_sc + row_w);
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16) * sc;
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, convert<fp16>(v));
    }
  }
};

// =========================================================================
// 10. Climb 10B: Group-128 Q8_0 Hyper-Connections (gs=128 FP16 scales!)
//     Cuts 81x HC weight traffic in HALF (648 -> 329 MiB, -2.5ms across ALL M=1..512!)
//     with ~0.001 dot-product relative error + frees +319 MiB VRAM!
//     W_q8: [N/16, K/16, 256] int8_t (exact XMX VNNI order)
//     W_sc: [N/16, K/128, 16] fp16   (16 contiguous scales per (nt, kg)!)
// =========================================================================
struct EsimdQ8G128Gemm8x16Inj {
  const int8_t* W_q8; const fp16* W_sc; const fp16* W_inj; const fp16* X;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_q8, const fp16* W_sc, const fp16* W_inj, const fp16* X,
      float* Y, float* Y_inj, int M, int K_dim, int N_dim, int P_split,
      int nt, int pid, int n_tiles_w) {
    const bool is_inj = (nt >= n_tiles_w);
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const unsigned k_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int mrows = M; if (mrows > RC) mrows = RC;

    simd<float, RC * 16> acc = 0.0f;
    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      int k0_s = kg0 << 7;
      int k0_e = kg1 << 7;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, 3u, k_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, 3u, k_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        if constexpr (RC == 1) {
          simd<fp16, 32> A01 = block_load<fp16, 32>(X + k0);
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B0, A01.template select<16, 1>(0).read());
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B1, A01.template select<16, 1>(16).read());
        } else {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, 0);
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B0, A01.template select<RC * 16, 1>(0).read());
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B1, A01.template select<RC * 16, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)m * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const int tk_tot = K_dim >> 4;
      const int8_t* wp_base = W_q8 + (size_t)nt * (size_t)tk_tot * 256u;
      const fp16*   sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<float, RC * 16> gacc = 0.0f;
        int kt_b = kg << 3;
        for (int s = 0; s < 8; s += 2) {
          int kt = kt_b + s;
          int k0 = kt << 4;
          const int8_t* wp = wp_base + (size_t)kt * 256u;
          simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp));
          simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp + 256u));
          if constexpr (RC == 1) {
            simd<fp16, 32> A01 = block_load<fp16, 32>(X + k0);
            gacc = xmx::dpas<8, 1, float, float, fp16, fp16>(gacc, B0, A01.template select<16, 1>(0).read());
            gacc = xmx::dpas<8, 1, float, float, fp16, fp16>(gacc, B1, A01.template select<16, 1>(16).read());
          } else {
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, 0);
            gacc = xmx::dpas<8, RC, float, float, fp16, fp16>(gacc, B0, A01.template select<RC * 16, 1>(0).read());
            gacc = xmx::dpas<8, RC, float, float, fp16, fp16>(gacc, B1, A01.template select<RC * 16, 1>(128).read());
          }
        }
        simd<float, 16> sc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
#pragma unroll
        for (int m = 0; m < RC; ++m) {
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + gacc.template select<16, 1>(m * 16) * sc;
        }
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int n0 = nt * 16;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)m * N_dim + n0, acc.template select<16, 1>(m * 16));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    if (M == 1)      run_rc<1>(W_q8, W_sc, W_inj, X, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
    else if (M <= 4) run_rc<4>(W_q8, W_sc, W_inj, X, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
    else             run_rc<8>(W_q8, W_sc, W_inj, X, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
  }
};

struct EsimdQ8G128Gemm16x16Inj {
  const int8_t* W_q8; const fp16* W_sc; const fp16* W_inj; const fp16* X;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 16;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    const bool is_inj = (nt >= n_tiles_w);
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const unsigned k_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 16 * 16> acc = 0.0f;
    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      for (int k0 = kg0 << 7; k0 < (kg1 << 7); k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, 3u, k_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, 3u, k_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
        if (mrows > 8) {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + 8);
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const int tk_tot = K_dim >> 4;
      const int8_t* wp_base = W_q8 + (size_t)nt * (size_t)tk_tot * 256u;
      const fp16*   sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<float, 16 * 16> gacc = 0.0f;
        int kt_b = kg << 3;
        for (int s = 0; s < 8; s += 2) {
          int kt = kt_b + s;
          int k0 = kt << 4;
          const int8_t* wp = wp_base + (size_t)kt * 256u;
          simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp));
          simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp + 256u));
          {
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
            auto c = gacc.template select<128, 1>(0);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
          }
          if (mrows > 8) {
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + 8);
            auto c = gacc.template select<128, 1>(128);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
          }
        }
        simd<float, 16> sc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + gacc.template select<16, 1>(m * 16) * sc;
        }
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int n0 = nt * 16;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
    }
  }
};

struct EsimdQ8G128Gemm32x16Inj {
  const int8_t* W_q8; const fp16* W_sc; const fp16* W_inj; const fp16* X;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 32;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    const bool is_inj = (nt >= n_tiles_w);
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const unsigned k_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 16> acc = 0.0f;
    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      for (int k0 = kg0 << 7; k0 < (kg1 << 7); k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, 3u, k_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, 3u, k_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + rbase);
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const int tk_tot = K_dim >> 4;
      const int8_t* wp_base = W_q8 + (size_t)nt * (size_t)tk_tot * 256u;
      const fp16*   sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<float, 32 * 16> gacc = 0.0f;
        int kt_b = kg << 3;
        for (int s = 0; s < 8; s += 2) {
          int kt = kt_b + s;
          int k0 = kt << 4;
          const int8_t* wp = wp_base + (size_t)kt * 256u;
          simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp));
          simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp + 256u));
          for (int rb = 0; rb < 4; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + rbase);
            auto c = gacc.template select<128, 1>(rbase * 16);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
          }
        }
        simd<float, 16> sc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + gacc.template select<16, 1>(m * 16) * sc;
        }
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int n0 = nt * 16;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
    }
  }
};

struct EsimdGrUpMixQ8G128_8x16Batched {
  const int8_t* hc_up_q8; // [512, 16, 256] int8_t (VNNI)
  const fp16*   hc_up_sc; // [512, 2, 16] fp16 (gs=128)
  const fp16*   t256_f16; // [M, 256] fp16
  const fp16*   normed_f16; // [M, 8192] fp16
  fp16*         mixed_out;  // [M, 2048] fp16
  int M;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* hc_up_q8, const fp16* hc_up_sc, const fp16* t256_f16,
      const fp16* normed_f16, fp16* mixed_out, int M, int nt, int m0) {
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > RC) mrows = RC;
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, RC * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int nt_w  = h * 128 + nt;
      int row_w = h * 2048 + d0;
      const int8_t* wp_base = hc_up_q8 + (size_t)nt_w * 16u * 256u;
      const fp16*   sc_base = hc_up_sc + (size_t)nt_w * 2u * 16u;
      simd<float, RC * 16> acc = 0.0f;
      for (int kg = 0; kg < 2; ++kg) {
        simd<float, RC * 16> gacc = 0.0f;
        int kt_b = kg << 3;
        for (int s = 0; s < 8; s += 2) {
          int kt = kt_b + s;
          int k0 = kt << 4;
          const int8_t* wp = wp_base + (size_t)kt * 256u;
          simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp));
          simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp + 256u));
          if constexpr (RC == 1) {
            simd<fp16, 32> A01 = block_load<fp16, 32>(t256_f16 + (size_t)m0 * 256u + k0);
            gacc = xmx::dpas<8, 1, float, float, fp16, fp16>(gacc, B0, A01.template select<16, 1>(0).read());
            gacc = xmx::dpas<8, 1, float, float, fp16, fp16>(gacc, B1, A01.template select<16, 1>(16).read());
          } else {
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
            gacc = xmx::dpas<8, RC, float, float, fp16, fp16>(gacc, B0, A01.template select<RC * 16, 1>(0).read());
            gacc = xmx::dpas<8, RC, float, float, fp16, fp16>(gacc, B1, A01.template select<RC * 16, 1>(128).read());
          }
        }
        simd<float, 16> sc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
#pragma unroll
        for (int m = 0; m < RC; ++m) {
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + gacc.template select<16, 1>(m * 16) * sc;
        }
      }
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, convert<fp16>(v));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int mrows = M - m0;
    if (mrows == 1)      run_rc<1>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt, m0);
    else if (mrows <= 4) run_rc<4>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt, m0);
    else                 run_rc<8>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt, m0);
  }
};

// =========================================================================
// 11. Climb 11A: NATIVE Xe2 INT8xINT8 XMX DPAS Group-128 Hyper-Connections!
//     Uses xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t> (K=32 per DPAS,
//     ZERO int8->fp16 ALU conversions, 512B coalesced uint32_t bursts, 2x TOPS!)
//     W_q8: [N/16, K/32, 512] int8_t -> idx = (d*16 + r)*4 + p (d=0..7, r=0..15, p=0..3)
//     W_sc: [N/16, K/128, 16] fp16
//     X_q8: [M, K] int8_t, X_sc: [M, K/128] fp16
// =========================================================================
struct EsimdInt8G128Gemm8x16Inj {
  const int8_t* W_q8; const fp16* W_sc; const fp16* W_inj;
  const int8_t* X_q8; const fp16* X_sc; const fp16* X_f16;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_q8, const fp16* W_sc, const fp16* W_inj,
      const int8_t* X_q8, const fp16* X_sc, const fp16* X_f16,
      float* Y, float* Y_inj, int M, int K_dim, int N_dim, int P_split,
      int nt, int pid, int n_tiles_w) {
    const bool is_inj = (nt >= n_tiles_w);
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    int mrows = M; if (mrows > RC) mrows = RC;

    simd<float, RC * 16> acc = 0.0f;
    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      for (int k0 = kg0 << 7; k0 < (kg1 << 7); k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        if constexpr (RC == 1) {
          simd<fp16, 32> A01 = block_load<fp16, 32>(X_f16 + k0);
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B0, A01.template select<16, 1>(0).read());
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B1, A01.template select<16, 1>(16).read());
        } else {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, 0);
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B0, A01.template select<RC * 16, 1>(0).read());
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B1, A01.template select<RC * 16, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)m * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const int k32_tot = K_dim >> 5;
      const uint32_t* W32_base = reinterpret_cast<const uint32_t*>(W_q8) + (size_t)nt * (size_t)k32_tot * 128u;
      const fp16*     sc_base  = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
      const uint32_t* X32      = reinterpret_cast<const uint32_t*>(X_q8);
      const unsigned  k_q8_bytes_m1 = (unsigned)(K_dim - 1);
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<int32_t, RC * 16> gacc = 0;
        int k32_b = kg << 2;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int k32 = k32_b + s;
          simd<uint32_t, 128> bw = block_load<uint32_t, 128>(W32_base + (size_t)k32 * 128u);
          simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
          if constexpr (RC == 1) {
            simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)k32 * 8u);
            gacc = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
          } else {
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_q8_bytes_m1, m_rows_m1, k_q8_bytes_m1, k32 * 8, 0);
            simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
            gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, B, A.template select<RC * 32, 1>(0).read());
          }
        }
        simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)m * (size_t)kg_tot + (size_t)kg]);
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
        }
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int n0 = nt * 16;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)m * N_dim + n0, acc.template select<16, 1>(m * 16));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    if (M == 1)      run_rc<1>(W_q8, W_sc, W_inj, X_q8, X_sc, X_f16, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
    else if (M <= 4) run_rc<4>(W_q8, W_sc, W_inj, X_q8, X_sc, X_f16, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
    else             run_rc<8>(W_q8, W_sc, W_inj, X_q8, X_sc, X_f16, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
  }
};

struct EsimdInt8G128Gemm16x16Inj {
  const int8_t* W_q8; const fp16* W_sc; const fp16* W_inj;
  const int8_t* X_q8; const fp16* X_sc; const fp16* X_f16;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 16;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    const bool is_inj = (nt >= n_tiles_w);
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    simd<float, 16 * 16> acc = 0.0f;
    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      for (int k0 = kg0 << 7; k0 < (kg1 << 7); k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0);
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
        if (mrows > 8) {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0 + 8);
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const int k32_tot = K_dim >> 5;
      const uint32_t* W32_base = reinterpret_cast<const uint32_t*>(W_q8) + (size_t)nt * (size_t)k32_tot * 128u;
      const fp16*     sc_base  = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
      const uint32_t* X32      = reinterpret_cast<const uint32_t*>(X_q8);
      const unsigned  k_q8_bytes_m1 = (unsigned)(K_dim - 1);
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<int32_t, 16 * 16> gacc = 0;
        int k32_b = kg << 2;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int k32 = k32_b + s;
          simd<uint32_t, 128> bw = block_load<uint32_t, 128>(W32_base + (size_t)k32 * 128u);
          simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
          {
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_q8_bytes_m1, m_rows_m1, k_q8_bytes_m1, k32 * 8, m0);
            auto c = gacc.template select<128, 1>(0);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
          if (mrows > 8) {
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_q8_bytes_m1, m_rows_m1, k_q8_bytes_m1, k32 * 8, m0 + 8);
            auto c = gacc.template select<128, 1>(128);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
        }
        simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
        }
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int n0 = nt * 16;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
    }
  }
};

struct EsimdInt8G128Gemm32x16Inj {
  const int8_t* W_q8; const fp16* W_sc; const fp16* W_inj;
  const int8_t* X_q8; const fp16* X_sc; const fp16* X_f16;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 32;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    const bool is_inj = (nt >= n_tiles_w);
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    simd<float, 32 * 16> acc = 0.0f;
    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      for (int k0 = kg0 << 7; k0 < (kg1 << 7); k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0 + rbase);
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const int k32_tot = K_dim >> 5;
      const uint32_t* W32_base = reinterpret_cast<const uint32_t*>(W_q8) + (size_t)nt * (size_t)k32_tot * 128u;
      const fp16*     sc_base  = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
      const uint32_t* X32      = reinterpret_cast<const uint32_t*>(X_q8);
      const unsigned  k_q8_bytes_m1 = (unsigned)(K_dim - 1);
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<int32_t, 32 * 16> gacc = 0;
        int k32_b = kg << 2;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int k32 = k32_b + s;
          simd<uint32_t, 128> bw = block_load<uint32_t, 128>(W32_base + (size_t)k32 * 128u);
          simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
          for (int rb = 0; rb < 4; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_q8_bytes_m1, m_rows_m1, k_q8_bytes_m1, k32 * 8, m0 + rbase);
            auto c = gacc.template select<128, 1>(rbase * 16);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
        }
        simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
        }
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int n0 = nt * 16;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
    }
  }
};

struct EsimdGrUpMixInt8G128_8x16Batched {
  const int8_t* hc_up_q8;   // [512, 8, 512] int8_t (VNNI-4)
  const fp16*   hc_up_sc;   // [512, 2, 16] fp16 (gs=128)
  const fp16*   t256_f16;   // [M, 256] fp16
  const fp16*   normed_f16; // [M, 8192] fp16
  fp16*         mixed_out;  // [M, 2048] fp16
  int M;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* hc_up_q8, const fp16* hc_up_sc, const fp16* t256_f16,
      const fp16* normed_f16, fp16* mixed_out, int M, int nt, int m0) {
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > RC) mrows = RC;

    // Quantize t256_f16[m0..m0+mrows-1, 0..255] ONCE in registers into 2x128 INT8 groups + reused across all 4 streams!
    simd<int8_t, RC * 32> aq[8];
    simd<float, RC> xsc0 = 0.0f, xsc1 = 0.0f;
    for (int s = 0; s < 8; ++s) aq[s] = 0;
    for (int m = 0; m < mrows; ++m) {
      const fp16* tp = t256_f16 + (size_t)(m0 + m) * 256u;
      simd<float, 128> v0 = convert<float>(block_load<fp16, 128>(tp));
      float am0 = hmax<float>(abs(v0));
      float s0  = (am0 > 1e-12f) ? (am0 * (1.0f / 127.0f)) : 0.0f;
      xsc0[m] = s0;
      float is0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
      simd<float, 128> scaled0 = v0 * is0;
      simd<float, 128> rnd0 = scaled0 + 0.5f;
      rnd0.merge(scaled0 - 0.5f, scaled0 < 0.0f);
      simd<int32_t, 128> q0 = convert<int32_t>(rnd0);
      q0.merge(127, q0 > 127); q0.merge(-127, q0 < -127);
      simd<int8_t, 128> qb0 = convert<int8_t>(q0);
#pragma unroll
      for (int s = 0; s < 4; ++s) aq[s].template select<32, 1>(m * 32) = qb0.template select<32, 1>(s * 32);

      simd<float, 128> v1 = convert<float>(block_load<fp16, 128>(tp + 128u));
      float am1 = hmax<float>(abs(v1));
      float s1  = (am1 > 1e-12f) ? (am1 * (1.0f / 127.0f)) : 0.0f;
      xsc1[m] = s1;
      float is1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
      simd<float, 128> scaled1 = v1 * is1;
      simd<float, 128> rnd1 = scaled1 + 0.5f;
      rnd1.merge(scaled1 - 0.5f, scaled1 < 0.0f);
      simd<int32_t, 128> q1 = convert<int32_t>(rnd1);
      q1.merge(127, q1 > 127); q1.merge(-127, q1 < -127);
      simd<int8_t, 128> qb1 = convert<int8_t>(q1);
#pragma unroll
      for (int s = 0; s < 4; ++s) aq[4 + s].template select<32, 1>(m * 32) = qb1.template select<32, 1>(s * 32);
    }

    const uint32_t* W32_all = reinterpret_cast<const uint32_t*>(hc_up_q8);
    simd<float, RC * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int nt_w  = h * 128 + nt;
      int row_w = h * 2048 + d0;
      const uint32_t* wp_base = W32_all + (size_t)nt_w * 8u * 128u;
      const fp16*     sc_base = hc_up_sc + (size_t)nt_w * 2u * 16u;

      simd<int32_t, RC * 16> g0 = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        simd<uint32_t, 128> bw = block_load<uint32_t, 128>(wp_base + (size_t)s * 128u);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        g0 = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(g0, B, aq[s]);
      }
      simd<float, 16> wsc0 = convert<float>(block_load<fp16, 16>(sc_base));

      simd<int32_t, RC * 16> g1 = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        simd<uint32_t, 128> bw = block_load<uint32_t, 128>(wp_base + (size_t)(4 + s) * 128u);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        g1 = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(g1, B, aq[4 + s]);
      }
      simd<float, 16> wsc1 = convert<float>(block_load<fp16, 16>(sc_base + 16u));

      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = convert<float>(g0.template select<16, 1>(m * 16).read()) * (wsc0 * float(xsc0[m]))
                          + convert<float>(g1.template select<16, 1>(m * 16).read()) * (wsc1 * float(xsc1[m]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, convert<fp16>(v));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int mrows = M - m0;
    if (mrows == 1)      run_rc<1>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt, m0);
    else if (mrows <= 4) run_rc<4>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt, m0);
    else                 run_rc<8>(hc_up_q8, hc_up_sc, t256_f16, normed_f16, mixed_out, M, nt, m0);
  }
};

// =========================================================================
// 12. Climb 11B: HARDWARE 2D-LSC NATIVE Xe2 INT8xINT8 XMX DPAS!
//     Uses lsc_load_2d<uint32_t, 8, 16, 1, true, false> on PLAIN row-major [N, K] int8_t:
//       - ONE single 2D hardware block load produces EXACT Xe2 INT8 VNNI-4 B-tile!
//       - ZERO inner-loop dequantization (pure int32_t DPAS loop, ONE final wsc*xsc)!
//       - HALF DRAM, HALF 2D-loads, HALF DPAS, 2x XMX TOPS vs FP16!
// =========================================================================
struct EsimdReduceSiluI8Inj {
  const float* part; const float* part_inj; int8_t* Y_i8; float* Y_xsc; float* Y_inj;
  int M, P_split; float scale;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int m = it.get_global_id(0);
    if (m >= M) return;
    simd<float, 256> v;
    float am = 0.0f;
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      simd<float, 32> acc = 0.0f;
      for (int p = 0; p < P_split; ++p)
        acc += block_load<float, 32>(part + ((size_t)p * M + m) * 256u + nb * 32);
      acc *= scale;
      acc = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
      v.template select<32, 1>(nb * 32) = acc;
      float lm = hmax<float>(abs(acc));
      if (lm > am) am = lm;
    }
    float sc  = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
    float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    Y_xsc[m] = sc;
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(Y_i8 + (size_t)m * 256u);
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      simd<float, 64> s = v.template select<64, 1>(nb * 64).read() * isc;
      simd<float, 64> r = s + 0.5f;
      r.merge(s - 0.5f, s < 0.0f);
      simd<int32_t, 64> qi = convert<int32_t>(r);
      qi.merge(127, qi > 127); qi.merge(-127, qi < -127);
      simd<int8_t, 64> qb = convert<int8_t>(qi);
      block_store<uint32_t, 16>(dst32 + nb * 16, qb.template bit_cast_view<uint32_t>().read());
    }
    if (Y_inj) {
      simd<float, 4> ai = 0.0f;
      for (int p = 0; p < P_split; ++p)
        ai += block_load<float, 4>(part_inj + ((size_t)p * M + m) * 4u);
      ai *= scale;
      ai = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-ai));
      block_store<float, 4>(Y_inj + (size_t)m * 4u, ai);
    }
  }
};

// 12a. HC Down + Inject Per-Stream Hardware-2D Native INT8xINT8 XMX (P_split % 4 == 0!)
struct EsimdInt82DGemm8x16Inj {
  const int8_t* W_i8; const float* W_sc; const fp16* W_inj;
  const int8_t* X_i8; const float* X_sc; const fp16* X_f16;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_i8, const float* W_sc, const fp16* W_inj,
      const int8_t* X_i8, const float* X_sc, const fp16* X_f16,
      float* Y, float* Y_inj, int M, int K_dim, int N_dim, int P_split,
      int nt, int pid, int n_tiles_w) {
    const bool is_inj = (nt >= n_tiles_w);
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    int mrows = M; if (mrows > RC) mrows = RC;

    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      simd<float, RC * 16> acc = 0.0f;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        if constexpr (RC == 1) {
          simd<fp16, 32> A01 = block_load<fp16, 32>(X_f16 + k0);
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B0, A01.template select<16, 1>(0).read());
          acc = xmx::dpas<8, 1, float, float, fp16, fp16>(acc, B1, A01.template select<16, 1>(16).read());
        } else {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, 0);
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B0, A01.template select<RC * 16, 1>(0).read());
          acc = xmx::dpas<8, RC, float, float, fp16, fp16>(acc, B1, A01.template select<RC * 16, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)m * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
      const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
      const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
      const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
      int n0 = nt * 16;
      simd<int32_t, RC * 16> gacc = 0;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 2;
        simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        if constexpr (RC == 1) {
          simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + kx);
          gacc = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
        } else {
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, 0);
          simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
          gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, B, A.template select<RC * 32, 1>(0).read());
        }
      }
      int h = (pid * 4) / P_split;
      simd<float, 16> wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m) {
        float xs = X_sc[(size_t)m * 4u + (size_t)h];
        block_store<float, 16>(Ydst + (size_t)m * N_dim + n0,
                               convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    if (M == 1)      run_rc<1>(W_i8, W_sc, W_inj, X_i8, X_sc, X_f16, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
    else if (M <= 4) run_rc<4>(W_i8, W_sc, W_inj, X_i8, X_sc, X_f16, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
    else             run_rc<8>(W_i8, W_sc, W_inj, X_i8, X_sc, X_f16, Y, Y_inj, M, K_dim, N_dim, P_split, nt, pid, n_tiles_w);
  }
};

struct EsimdInt82DGemm16x16Inj {
  const int8_t* W_i8; const float* W_sc; const fp16* W_inj;
  const int8_t* X_i8; const float* X_sc; const fp16* X_f16;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 16;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    const bool is_inj = (nt >= n_tiles_w);
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      simd<float, 16 * 16> acc = 0.0f;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0);
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
        if (mrows > 8) {
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0 + 8);
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
      const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
      const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
      const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
      int n0 = nt * 16;
      simd<int32_t, 16 * 16> gacc = 0;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 2;
        simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        {
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
          auto c = gacc.template select<128, 1>(0);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
        }
        if (mrows > 8) {
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + 8);
          auto c = gacc.template select<128, 1>(128);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
        }
      }
      int h = (pid * 4) / P_split;
      simd<float, 16> wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m) {
        float xs = X_sc[(size_t)(m0 + m) * 4u + (size_t)h];
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                               convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
      }
    }
  }
};

struct EsimdInt82DGemm32x16Inj {
  const int8_t* W_i8; const float* W_sc; const fp16* W_inj;
  const int8_t* X_i8; const float* X_sc; const fp16* X_f16;
  float* Y; float* Y_inj;
  int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles_w = N_dim >> 4;
    int n_tiles   = n_tiles_w + (W_inj ? 1 : 0);
    int m_blks    = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 32;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    const bool is_inj = (nt >= n_tiles_w);
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    if (is_inj) {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      simd<float, 32 * 16> acc = 0.0f;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx + 8, 0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0 + rbase);
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
      const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
      const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
      const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
      int n0 = nt * 16;
      simd<int32_t, 32 * 16> gacc = 0;
      for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
        int kx = k0 >> 2;
        simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
          auto c = gacc.template select<128, 1>(rbase * 16);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
        }
      }
      int h = (pid * 4) / P_split;
      simd<float, 16> wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m) {
        float xs = X_sc[(size_t)(m0 + m) * 4u + (size_t)h];
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                               convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
      }
    }
  }
};

// 12b. Hardware-2D Native INT8xINT8 GR Up-Mix (preloads t256_i8 ONCE, 2x less DRAM & DPAS, <20KB ISA!)
struct EsimdGrUpMixInt82D8x16Batched {
  const int8_t* hc_up_i8;   // [8192, 256] plain row-major int8_t
  const float*  hc_up_sc;   // [8192] fp32 per-row scale
  const int8_t* t256_i8;    // [M, 256] int8_t (pre-quantized by EsimdReduceSiluI8Inj!)
  const float*  t256_xsc;   // [M] fp32
  const fp16*   normed_f16; // [M, 8192] fp16
  fp16*         mixed_out;  // [M, 2048] fp16
  int M;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, fp16* mixed_out, int M, int nt, int m0) {
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > RC) mrows = RC;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    simd<int8_t, RC * 32> aq[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if constexpr (RC == 1) {
        simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * 64u + (size_t)(s * 8));
        aq[s] = aw.template bit_cast_view<int8_t>().read();
      } else {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, 255u, m_rows_m1, 255u, s * 8, m0);
        simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
        aq[s] = A.template select<RC * 32, 1>(0).read();
      }
    }
    simd<float, RC> xsc = 0.0f;
    for (int m = 0; m < mrows; ++m) xsc[m] = t256_xsc[m0 + m];

    simd<float, RC * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int row_w = h * 2048 + d0;
      simd<int32_t, RC * 16> gacc = 0;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, 255u, 8191u, 255u, s * 8, row_w);
        gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw.template bit_cast_view<int8_t>().read(), aq[s]);
      }
      simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 8192u + (size_t)row_w));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, convert<fp16>(v));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int mrows = M - m0;
    if (mrows == 1)      run_rc<1>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, M, nt, m0);
    else if (mrows <= 4) run_rc<4>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, M, nt, m0);
    else                 run_rc<8>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, M, nt, m0);
  }
};

// 12c. General Hardware-2D Native INT8xINT8 XMX GEMM (for 100%-Lossless DFlash2 Drafter!)
struct EsimdInt82DGemm8x16 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_i8, const float* W_sc, const int8_t* X_i8, const float* X_sc,
      float* Y, int M, int K_dim, int N_dim, int P_split, int nt, int pid) {
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;
    int mrows = M; if (mrows > RC) mrows = RC;

    simd<int32_t, RC * 16> gacc = 0;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 2;
      simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
      simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
      if constexpr (RC == 1) {
        simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + kx);
        gacc = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
      } else {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, 0);
        simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
        gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, B, A.template select<RC * 32, 1>(0).read());
      }
    }
    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = X_sc[m];
      block_store<float, 16>(Ydst + (size_t)m * N_dim + n0,
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 4;
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    if (M == 1)      run_rc<1>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
    else if (M <= 4) run_rc<4>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
    else             run_rc<8>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
  }
};

struct EsimdInt82DGemm16x16 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 4;
    int m_blks  = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 16;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;

    simd<int32_t, 16 * 16> gacc = 0;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 2;
      simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
      simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
      {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
        auto c = gacc.template select<128, 1>(0);
        c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
      }
      if (mrows > 8) {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + 8);
        auto c = gacc.template select<128, 1>(128);
        c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
      }
    }
    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = X_sc[m0 + m];
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
    }
  }
};

struct EsimdInt82DGemm32x16 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 4;
    int m_blks  = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 32;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;

    simd<int32_t, 32 * 16> gacc = 0;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 2;
      simd<uint32_t, 128> bw = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
      simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
        auto c = gacc.template select<128, 1>(rbase * 16);
        c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
      }
    }
    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = X_sc[m0 + m];
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
    }
  }
};

#ifdef K_EsimdHadInBatch
REGISTER_K(EsimdHadInBatch)
#endif
#ifdef K_EsimdReduceFwhtBatch
REGISTER_K(EsimdReduceFwhtBatch)
#endif
#ifdef K_EsimdReduceFwhtF16Batch
REGISTER_K(EsimdReduceFwhtF16Batch)
#endif
#ifdef K_EsimdReduceSiluF16
REGISTER_K(EsimdReduceSiluF16)
#endif
#ifdef K_EsimdGemvK4
REGISTER_K(EsimdGemvK4)
#endif
#ifdef K_EsimdGemvK5
REGISTER_K(EsimdGemvK5)
#endif
#ifdef K_EsimdGemvK6
REGISTER_K(EsimdGemvK6)
#endif
#ifdef K_EsimdGemvK8
REGISTER_K(EsimdGemvK8)
#endif
#ifdef K_EsimdDpasK8MB4
REGISTER_K(EsimdDpasK8MB4)
#endif
#ifdef K_EsimdDpasK8MB8
REGISTER_K(EsimdDpasK8MB8)
#endif
#ifdef K_EsimdDpasK8MB32
REGISTER_K(EsimdDpasK8MB32)
#endif
#ifdef K_EsimdDpasK8MB64
REGISTER_K(EsimdDpasK8MB64)
#endif
#ifdef K_EsimdDpasK6MB4
REGISTER_K(EsimdDpasK6MB4)
#endif
#ifdef K_EsimdDpasK6MB8
REGISTER_K(EsimdDpasK6MB8)
#endif
#ifdef K_EsimdDpasK6MB32
REGISTER_K(EsimdDpasK6MB32)
#endif
#ifdef K_EsimdDpasK5MB4
REGISTER_K(EsimdDpasK5MB4)
#endif
#ifdef K_EsimdDpasK5MB8
REGISTER_K(EsimdDpasK5MB8)
#endif
#ifdef K_EsimdDpasK5MB16
REGISTER_K(EsimdDpasK5MB16)
#endif
#ifdef K_EsimdDpasK5MB32
REGISTER_K(EsimdDpasK5MB32)
#endif
#ifdef K_EsimdDpasK4MB4
REGISTER_K(EsimdDpasK4MB4)
#endif
#ifdef K_EsimdDpasK4MB8
REGISTER_K(EsimdDpasK4MB8)
#endif
#ifdef K_EsimdDpasK4MB64
REGISTER_K(EsimdDpasK4MB64)
#endif
#ifdef K_EsimdDequantK8Vnni
REGISTER_K(EsimdDequantK8Vnni)
#endif
#ifdef K_EsimdDequantK4Vnni
REGISTER_K(EsimdDequantK4Vnni)
#endif
#ifdef K_EsimdGemmVnniDirect32x32
REGISTER_K(EsimdGemmVnniDirect32x32)
#endif
#ifdef K_EsimdMoeK4GuM1
REGISTER_K(EsimdMoeK4GuM1)
#endif
#ifdef K_EsimdMoeK4DownM1
REGISTER_K(EsimdMoeK4DownM1)
#endif
#ifdef K_EsimdMoeK4GuMB4
REGISTER_K(EsimdMoeK4GuMB4)
#endif
#ifdef K_EsimdMoeK4DownMB4
REGISTER_K(EsimdMoeK4DownMB4)
#endif
#ifdef K_EsimdMoeK4GuMB8
REGISTER_K(EsimdMoeK4GuMB8)
#endif
#ifdef K_EsimdMoeK4DownMB8
REGISTER_K(EsimdMoeK4DownMB8)
#endif
#ifdef K_EsimdMoeK4GuMB8NT4
REGISTER_K(EsimdMoeK4GuMB8NT4)
#endif
#ifdef K_EsimdMoeK4DownMB8NT4
REGISTER_K(EsimdMoeK4DownMB8NT4)
#endif
#ifdef K_EsimdMoeK4GuGrp16
REGISTER_K(EsimdMoeK4GuGrp16)
#endif
#ifdef K_EsimdMoeK4DownGrp16
REGISTER_K(EsimdMoeK4DownGrp16)
#endif
#ifdef K_EsimdMoeK4GuGrp16NT4
REGISTER_K(EsimdMoeK4GuGrp16NT4)
#endif
#ifdef K_EsimdMoeK4DownGrp16NT4
REGISTER_K(EsimdMoeK4DownGrp16NT4)
#endif
#ifdef K_EsimdMoeK4GuGrp32
REGISTER_K(EsimdMoeK4GuGrp32)
#endif
#ifdef K_EsimdMoeK4DownGrp32
REGISTER_K(EsimdMoeK4DownGrp32)
#endif
#ifdef K_EsimdMoeK4GuGrp64
REGISTER_K(EsimdMoeK4GuGrp64)
#endif
#ifdef K_EsimdMoeK4DownGrp64
REGISTER_K(EsimdMoeK4DownGrp64)
#endif
#ifdef K_EsimdF16Gemm2D32x32
REGISTER_K(EsimdF16Gemm2D32x32)
#endif
#ifdef K_EsimdF16Gemm2D64x16
REGISTER_K(EsimdF16Gemm2D64x16)
#endif
#ifdef K_EsimdF16GemvM1
REGISTER_K(EsimdF16GemvM1)
#endif
#ifdef K_EsimdGrUpMix2D32x16
REGISTER_K(EsimdGrUpMix2D32x16)
#endif
#ifdef K_EsimdF16Gemm2D8x16
REGISTER_K(EsimdF16Gemm2D8x16)
#endif
#ifdef K_EsimdGrUpMix2D8x16
REGISTER_K(EsimdGrUpMix2D8x16)
#endif
#ifdef K_EsimdGrUpMix2D8x16Split
REGISTER_K(EsimdGrUpMix2D8x16Split)
#endif
#ifdef K_EsimdGdnDeltaPrefill4Fast
REGISTER_K(EsimdGdnDeltaPrefill4Fast)
#endif
#ifdef K_EsimdGdnDeltaMblk4Fast
REGISTER_K(EsimdGdnDeltaMblk4Fast)
#endif
#ifdef K_EsimdGdnDeltaReplay4Fast
REGISTER_K(EsimdGdnDeltaReplay4Fast)
#endif
#ifdef K_EsimdGdnDeltaReplayMblk4Fast
REGISTER_K(EsimdGdnDeltaReplayMblk4Fast)
#endif
#ifdef K_EsimdIdxScoreDpas8x16H4F16
REGISTER_K(EsimdIdxScoreDpas8x16H4F16)
#endif
#ifdef K_EsimdQsaAttnGqa8Dpas
REGISTER_K(EsimdQsaAttnGqa8Dpas)
#endif
#ifdef K_EsimdQ8Gemm8x16
REGISTER_K(EsimdQ8Gemm8x16)
#endif
#ifdef K_EsimdQ8Gemm16x16
REGISTER_K(EsimdQ8Gemm16x16)
#endif
#ifdef K_EsimdQ8Gemm32x32
REGISTER_K(EsimdQ8Gemm32x32)
#endif
#ifdef K_EsimdGrUpMixQ8_8x16
REGISTER_K(EsimdGrUpMixQ8_8x16)
#endif
#ifdef K_EsimdGrUpMixQ8_32x16
REGISTER_K(EsimdGrUpMixQ8_32x16)
#endif
#ifdef K_EsimdReduceSiluF16Inj
REGISTER_K(EsimdReduceSiluF16Inj)
#endif
#ifdef K_EsimdF16Gemm2D8x16Inj
REGISTER_K(EsimdF16Gemm2D8x16Inj)
#endif
#ifdef K_EsimdF16Gemm2D16x16Inj
REGISTER_K(EsimdF16Gemm2D16x16Inj)
#endif
#ifdef K_EsimdGrUpMix2D16x16Split
REGISTER_K(EsimdGrUpMix2D16x16Split)
#endif
#ifdef K_EsimdMoeK4GuGrp8SwiGlu
REGISTER_K(EsimdMoeK4GuGrp8SwiGlu)
#endif
#ifdef K_EsimdMoeK4GuGrp16SwiGlu
REGISTER_K(EsimdMoeK4GuGrp16SwiGlu)
#endif
#ifdef K_EsimdF16Gemm2D32x16Inj
REGISTER_K(EsimdF16Gemm2D32x16Inj)
#endif
#ifdef K_EsimdGrUpMix2D8x16Batched
REGISTER_K(EsimdGrUpMix2D8x16Batched)
#endif
#ifdef K_EsimdQ8G128Gemm8x16Inj
REGISTER_K(EsimdQ8G128Gemm8x16Inj)
#endif
#ifdef K_EsimdQ8G128Gemm16x16Inj
REGISTER_K(EsimdQ8G128Gemm16x16Inj)
#endif
#ifdef K_EsimdQ8G128Gemm32x16Inj
REGISTER_K(EsimdQ8G128Gemm32x16Inj)
#endif
#ifdef K_EsimdGrUpMixQ8G128_8x16Batched
REGISTER_K(EsimdGrUpMixQ8G128_8x16Batched)
#endif
#ifdef K_EsimdGdnDeltaPrefill4FastBf16
REGISTER_K(EsimdGdnDeltaPrefill4FastBf16)
#endif
#ifdef K_EsimdGdnDeltaMblk4FastBf16
REGISTER_K(EsimdGdnDeltaMblk4FastBf16)
#endif
#ifdef K_EsimdGdnDeltaReplay4FastBf16
REGISTER_K(EsimdGdnDeltaReplay4FastBf16)
#endif
#ifdef K_EsimdGdnDeltaReplayMblk4FastBf16
REGISTER_K(EsimdGdnDeltaReplayMblk4FastBf16)
#endif
#ifdef K_EsimdInt8G128Gemm8x16Inj
REGISTER_K(EsimdInt8G128Gemm8x16Inj)
#endif
#ifdef K_EsimdInt8G128Gemm16x16Inj
REGISTER_K(EsimdInt8G128Gemm16x16Inj)
#endif
#ifdef K_EsimdInt8G128Gemm32x16Inj
REGISTER_K(EsimdInt8G128Gemm32x16Inj)
#endif
#ifdef K_EsimdGrUpMixInt8G128_8x16Batched
REGISTER_K(EsimdGrUpMixInt8G128_8x16Batched)
#endif
#ifdef K_EsimdGdnDeltaMblk4FastBf16Wr
REGISTER_K(EsimdGdnDeltaMblk4FastBf16Wr)
#endif
#ifdef K_EsimdReduceSiluI8Inj
REGISTER_K(EsimdReduceSiluI8Inj)
#endif
#ifdef K_EsimdInt82DGemm8x16Inj
REGISTER_K(EsimdInt82DGemm8x16Inj)
#endif
#ifdef K_EsimdInt82DGemm16x16Inj
REGISTER_K(EsimdInt82DGemm16x16Inj)
#endif
#ifdef K_EsimdInt82DGemm32x16Inj
REGISTER_K(EsimdInt82DGemm32x16Inj)
#endif
#ifdef K_EsimdGrUpMixInt82D8x16Batched
REGISTER_K(EsimdGrUpMixInt82D8x16Batched)
#endif
#ifdef K_EsimdInt82DGemm8x16
REGISTER_K(EsimdInt82DGemm8x16)
#endif
#ifdef K_EsimdInt82DGemm16x16
REGISTER_K(EsimdInt82DGemm16x16)
#endif
#ifdef K_EsimdInt82DGemm32x16
REGISTER_K(EsimdInt82DGemm32x16)
#endif
