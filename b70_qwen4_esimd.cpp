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
static constexpr uint64_t O_DSVH_B = 1024ull;
static constexpr uint64_t O_DTR_B  = 5120ull;
static constexpr uint64_t O_GSUH_B = 529408ull;
static constexpr uint64_t O_GSVH_B = 533504ull;
static constexpr uint64_t O_GTR_B  = 534528ull;
static constexpr uint64_t O_USUH_B = 1058816ull;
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
ESIMD_INLINE simd<fp16, N> decode_mul1_h_u16(simd<uint16_t, N> s16) {
  simd<uint32_t, N> lo = s16 * simd<uint16_t, N>(0xD12Du);
  simd<uint16_t, N> hi = s16 * simd<uint16_t, N>(0x83DCu);
  lo.template bit_cast_view<uint16_t>().template select<N, 2>(1) += hi;
  simd<uint32_t, N> bs = dp4a<uint32_t, uint32_t, uint32_t, uint32_t, N>(
      simd<uint32_t, N>(0x6400u), lo, simd<uint32_t, N>(0x01010101u));
  return bs.template bit_cast_view<fp16>().template select<N, 2>(0) * fp16(0.00676727294921875f)
         + fp16(-10.3828125f);
}

template <int N>
ESIMD_INLINE simd<fp16, N> decode_mul1_h(simd<uint32_t, N> st) {
  return decode_mul1_h_u16<N>(convert<uint16_t>(st));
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

struct EsimdHadInDual {
  const fp16* x; const fp16* suh0; const fp16* suh1;
  fp16* xh_blk0; fp16* xh_blk1; int M, K_dim, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int kb_n = K_dim >> 7;
    int kb = id % kb_n;
    int m  = id / kb_n;
    if (m >= Mp) return;
    simd<fp16, 128> vh0 = 0, vh1 = 0;
    if (m < M) {
      simd<fp16, 128> xi = block_load<fp16, 128>(x + (size_t)m * K_dim + kb * 128);
      {
        simd<fp16, 128> su = block_load<fp16, 128>(suh0 + kb * 128);
        simd<float, 128> v = convert<float>(xi * su);
        fwht128(v);
        vh0 = convert<fp16>(v * kRsqrt128);
      }
      {
        simd<fp16, 128> su = block_load<fp16, 128>(suh1 + kb * 128);
        simd<float, 128> v = convert<float>(xi * su);
        fwht128(v);
        vh1 = convert<fp16>(v * kRsqrt128);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      size_t off = ((size_t)(kb * 8 + i) * Mp + m) * 16;
      block_store<fp16, 16>(xh_blk0 + off, vh0.template select<16, 1>(i * 16));
      block_store<fp16, 16>(xh_blk1 + off, vh1.template select<16, 1>(i * 16));
    }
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

  // Climb 19: Constant-immediate 16-bit K=4 DPAS B-tile builder (100% bit-exact, ~6x fewer bit-extract ops!)
  template <class BT>
  static ESIMD_INLINE void build_k4(simd<uint32_t, W>& dw, simd<uint32_t, W>& prev, BT&& Bv) {
    auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
    simd<uint16_t, 32> dw_lo   = dw.template bit_cast_view<uint16_t>().template select<32, 2>(0).read();
    simd<uint16_t, 32> dw_hi   = dw.template bit_cast_view<uint16_t>().template select<32, 2>(1).read();
    simd<uint16_t, 32> prev_lo = prev.template bit_cast_view<uint16_t>().template select<32, 2>(0).read();
    auto put = [&](int r_off, int c_off, simd<fp16, 32> v) {
#pragma unroll
      for (int m = 0; m < 4; ++m)
        Bm.template select<1, 1, 8, 2>(m + r_off, c_off) = v.template select<8, 4>(m);
    };
    put(0, 0,  decode_mul1_h_u16<32>(convert<uint16_t>((prev_lo << 4u)  | (dw_hi >> 12u))));
    put(0, 1,  decode_mul1_h_u16<32>(convert<uint16_t>((prev_lo << 8u)  | (dw_hi >> 8u))));
    put(4, 0,  decode_mul1_h_u16<32>(convert<uint16_t>((prev_lo << 12u) | (dw_hi >> 4u))));
    put(4, 1,  decode_mul1_h_u16<32>(dw_hi));
    put(0, 16, decode_mul1_h_u16<32>(convert<uint16_t>(dw >> 12u)));
    put(0, 17, decode_mul1_h_u16<32>(convert<uint16_t>(dw >> 8u)));
    put(4, 16, decode_mul1_h_u16<32>(convert<uint16_t>(dw >> 4u)));
    put(4, 17, decode_mul1_h_u16<32>(dw_lo));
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

  template <bool OUT_F16 = false>
  static ESIMD_INLINE void run(const fp16* xh_blk, const uint32_t* tr, void* part_v,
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
    if (r0 < r1) {
      constexpr auto tr_props = properties{
          cache_hint_L1<cache_hint::streaming>,
          cache_hint_L2<(K == 5) ? cache_hint::uncached : cache_hint::cached>};
      constexpr auto xh_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
      auto load_tr_run = [&](int r_i) __attribute__((always_inline)) {
        const uint32_t* p = tr + ((size_t)r_i * tiles_n + tile_n0) * W;
        constexpr int NW = NT * W;
        if constexpr (NW == 32 || NW == 64) {
          return block_load<uint32_t, NW>(p, tr_props);
        } else if constexpr (NW == 40) {
          simd<uint32_t, 40> out;
          out.template select<32, 1>(0)  = block_load<uint32_t, 32>(p, tr_props);
          out.template select<8, 1>(32)  = block_load<uint32_t, 8>(p + 32, tr_props);
          return out;
        } else if constexpr (NW == 80) {
          simd<uint32_t, 80> out;
          out.template select<64, 1>(0)  = block_load<uint32_t, 64>(p, tr_props);
          out.template select<16, 1>(64) = block_load<uint32_t, 16>(p + 64, tr_props);
          return out;
        } else if constexpr (NW == 128) {
          simd<uint32_t, 128> out;
          out.template select<64, 1>(0)  = block_load<uint32_t, 64>(p, tr_props);
          out.template select<64, 1>(64) = block_load<uint32_t, 64>(p + 64, tr_props);
          return out;
        } else {
          return block_load<uint32_t, NW>(p);
        }
      };
      constexpr bool PIPE_W = (K <= 5) || !(MB >= 32 && NT >= 2);
      constexpr bool PIPE_2 = (K == 5 && NT == 2 && (MB == 8 || MB == 16 || MB == 32));
      if constexpr (PIPE_2) {
        // Climb 77: Compact 1-copy 3-deep (MB<=16) / 2-deep (MB=32) K=5 weight pipeline (keeps .text ~16KB L1-I resident, 0-ULP!)
        auto dpas_k5_step = [&](simd<uint32_t, NT * W>& w_cur, int r_pos) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
          const fp16* xbase = xh_blk + ((size_t)r_pos * Mp + m0) * 16;
          if constexpr (MB == 8) {
            simd<fp16, 128> A0 = block_load<fp16, 128>(xbase, xh_props);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              simd<uint32_t, W> dw = w_cur.template select<W, 1>(j * W);
              simd<uint32_t, W> dwprev;
              dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
              dwprev[0] = dw[W - 1];
              if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
              simd<fp16, 256> Bv;
              decode_tile_b(dw, dwprev, Bv);
              auto c0 = acc.template select<128, 1>(j * 8 * 16);
              c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), Bv, A0);
            }
          } else if constexpr (MB == 16) {
            simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase), xh_props);
            simd<fp16, 256> A01 = raw01.template bit_cast_view<fp16>().read();
            simd<fp16, 128> A0  = A01.template select<128, 1>(0).read();
            simd<fp16, 128> A1  = A01.template select<128, 1>(128).read();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              simd<uint32_t, W> dw = w_cur.template select<W, 1>(j * W);
              simd<uint32_t, W> dwprev;
              dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
              dwprev[0] = dw[W - 1];
              if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
              simd<fp16, 256> Bv;
              decode_tile_b(dw, dwprev, Bv);
              auto c0 = acc.template select<128, 1>((j * 16 + 0) * 16);
              c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), Bv, A0);
              if (mrows > 8) {
                auto c1 = acc.template select<128, 1>((j * 16 + 8) * 16);
                c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), Bv, A1);
              }
            }
          } else {
            simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase), xh_props);
            simd<uint64_t, 64> raw23;
            if (mrows > 16)
              raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase + 256), xh_props);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              simd<uint32_t, W> dw = w_cur.template select<W, 1>(j * W);
              simd<uint32_t, W> dwprev;
              dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
              dwprev[0] = dw[W - 1];
              if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
              simd<fp16, 256> Bv;
              decode_tile_b(dw, dwprev, Bv);
              simd<fp16, 256> A01 = raw01.template bit_cast_view<fp16>().read();
              {
                auto c0 = acc.template select<128, 1>((j * 32 + 0) * 16);
                c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), Bv, A01.template select<128, 1>(0).read());
              }
              if (mrows > 8) {
                auto c1 = acc.template select<128, 1>((j * 32 + 8) * 16);
                c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), Bv, A01.template select<128, 1>(128).read());
              }
              if (mrows > 16) {
                simd<fp16, 256> A23 = raw23.template bit_cast_view<fp16>().read();
                {
                  auto c2 = acc.template select<128, 1>((j * 32 + 16) * 16);
                  c2 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c2), Bv, A23.template select<128, 1>(0).read());
                }
                if (mrows > 24) {
                  auto c3 = acc.template select<128, 1>((j * 32 + 24) * 16);
                  c3 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c3), Bv, A23.template select<128, 1>(128).read());
                }
              }
            }
          }
        };
        if constexpr (MB <= 16) {
          simd<uint32_t, NT * W> w0 = load_tr_run(r0), w1, w2;
          if (r0 + 1 < r1) w1 = load_tr_run(r0 + 1);
          if (r0 + 2 < r1) w2 = load_tr_run(r0 + 2);
          for (int r = r0; r < r1; ++r) {
            simd<uint32_t, NT * W> w3;
            if (r + 3 < r1) w3 = load_tr_run(r + 3);
            dpas_k5_step(w0, r);
            w0 = w1; w1 = w2; w2 = w3;
          }
        } else {
          simd<uint32_t, NT * W> w0 = load_tr_run(r0), w1;
          if (r0 + 1 < r1) w1 = load_tr_run(r0 + 1);
          for (int r = r0; r < r1; ++r) {
            simd<uint32_t, NT * W> w2;
            if (r + 2 < r1) w2 = load_tr_run(r + 2);
            dpas_k5_step(w0, r);
            w0 = w1; w1 = w2;
          }
        }
      } else {
      simd<uint32_t, NT * W> words_cur;
      if constexpr (PIPE_W)
        words_cur = load_tr_run(r0);
      for (int r = r0; r < r1; ++r) {
        simd<uint32_t, NT * W> words_nxt;
        if constexpr (PIPE_W) {
          if (r + 1 < r1)
            words_nxt = load_tr_run(r + 1);
        } else {
          words_cur = load_tr_run(r);
        }
        const fp16* xbase = xh_blk + ((size_t)r * Mp + m0) * 16;
        constexpr int RC = (MB < 8) ? MB : 8;
        if constexpr (NT == 2 && MB == 16) {
          // Climb 13B/25/31: Single 512B block_load<uint64_t, 64> (L1/L2 cached!) reused across both NT=2 tiles!
          simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase), xh_props);
          simd<fp16, 256> A01 = raw01.template bit_cast_view<fp16>().read();
          simd<fp16, 128> A0  = A01.template select<128, 1>(0).read();
          simd<fp16, 128> A1  = A01.template select<128, 1>(128).read();
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            simd<uint32_t, W> dw = words_cur.template select<W, 1>(j * W);
            simd<uint32_t, W> dwprev;
            dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
            dwprev[0] = dw[W - 1];
            if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
            simd<fp16, 256> Bv;
            decode_tile_b(dw, dwprev, Bv);
            auto c0 = acc.template select<128, 1>((j * 16 + 0) * 16);
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), Bv, A0);
            if (mrows > 8) {
              auto c1 = acc.template select<128, 1>((j * 16 + 8) * 16);
              c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), Bv, A1);
            }
          }
        } else if constexpr (NT == 2 && MB == 32) {
          // Climb 31/54: Hoist 512B raw01 BEFORE decode_tile_b(B0/B1) + hoist raw23 BEFORE A0/A1 DPAS!
          simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase), xh_props);
          simd<uint32_t, W> dw0 = words_cur.template select<W, 1>(0);
          simd<uint32_t, W> dp0;
          dp0.template select<W - 1, 1>(1) = dw0.template select<W - 1, 1>(0);
          dp0[0] = dw0[W - 1];
          if constexpr (PLANAR) { planarize<1, D, G>(dw0); planarize<1, D, G>(dp0); }
          simd<fp16, 256> B0;
          decode_tile_b(dw0, dp0, B0);

          simd<uint32_t, W> dw1 = words_cur.template select<W, 1>(W);
          simd<uint32_t, W> dp1;
          dp1.template select<W - 1, 1>(1) = dw1.template select<W - 1, 1>(0);
          dp1[0] = dw1[W - 1];
          if constexpr (PLANAR) { planarize<1, D, G>(dw1); planarize<1, D, G>(dp1); }
          simd<fp16, 256> B1;
          decode_tile_b(dw1, dp1, B1);

          simd<fp16, 256> A01 = raw01.template bit_cast_view<fp16>().read();
          simd<uint64_t, 64> raw23;
          if (mrows > 16)
            raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase + 256), xh_props);
          {
            simd<fp16, 128> A0 = A01.template select<128, 1>(0).read();
            auto c00 = acc.template select<128, 1>((0 * 32 + 0) * 16);
            c00 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c00), B0, A0);
            auto c10 = acc.template select<128, 1>((1 * 32 + 0) * 16);
            c10 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c10), B1, A0);
          }
          if (mrows > 8) {
            simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();
            auto c01 = acc.template select<128, 1>((0 * 32 + 8) * 16);
            c01 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c01), B0, A1);
            auto c11 = acc.template select<128, 1>((1 * 32 + 8) * 16);
            c11 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c11), B1, A1);
          }
          if (mrows > 16) {
            simd<fp16, 256> A23 = raw23.template bit_cast_view<fp16>().read();
            {
              simd<fp16, 128> A2 = A23.template select<128, 1>(0).read();
              auto c02 = acc.template select<128, 1>((0 * 32 + 16) * 16);
              c02 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c02), B0, A2);
              auto c12 = acc.template select<128, 1>((1 * 32 + 16) * 16);
              c12 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c12), B1, A2);
            }
            if (mrows > 24) {
              simd<fp16, 128> A3 = A23.template select<128, 1>(128).read();
              auto c03 = acc.template select<128, 1>((0 * 32 + 24) * 16);
              c03 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c03), B0, A3);
              auto c13 = acc.template select<128, 1>((1 * 32 + 24) * 16);
              c13 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c13), B1, A3);
            }
          }
        } else {
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            simd<uint32_t, W> dw = words_cur.template select<W, 1>(j * W);
            simd<uint32_t, W> dwprev;
            dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
            dwprev[0] = dw[W - 1];
            if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
            simd<fp16, 256> Bv;
            decode_tile_b(dw, dwprev, Bv);
#pragma unroll
            for (int rb = 0; rb < MB / RC; ++rb) {
              if (rb * RC >= mrows) break;
              simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16, xh_props);
              auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
              c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
            }
          }
        }
        if constexpr (PIPE_W) words_cur = words_nxt;
      }
      }
    }
    if constexpr (OUT_F16) {
      fp16* part_h = reinterpret_cast<fp16*>(part_v);
      if constexpr (NT == 2) {
#pragma unroll
        for (int m = 0; m < MB; ++m)
          if (m < mrows) {
            simd<fp16, 32> h32;
            h32.template select<16, 1>(0)  = convert<fp16>(acc.template select<16, 1>((0 * MB + m) * 16).read());
            h32.template select<16, 1>(16) = convert<fp16>(acc.template select<16, 1>((1 * MB + m) * 16).read());
            block_store<fp16, 32>(part_h + ((size_t)pid * M + m0 + m) * N_dim + tile_n0 * 16, h32);
          }
      } else {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int m = 0; m < MB; ++m)
            if (m < mrows)
              block_store<fp16, 16>(part_h + ((size_t)pid * M + m0 + m) * N_dim + (tile_n0 + j) * 16,
                                    convert<fp16>(acc.template select<16, 1>((j * MB + m) * 16).read()));
      }
    } else {
      float* part = reinterpret_cast<float*>(part_v);
      if constexpr (NT == 2) {
        constexpr auto st_uc = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
#pragma unroll
        for (int m = 0; m < MB; ++m)
          if (m < mrows) {
            simd<float, 32> o32;
            o32.template select<16, 1>(0)  = acc.template select<16, 1>((0 * MB + m) * 16);
            o32.template select<16, 1>(16) = acc.template select<16, 1>((1 * MB + m) * 16);
            if constexpr (K == 5 && MB == 32)
              block_store<float, 32>(part + ((size_t)pid * M + m0 + m) * N_dim + tile_n0 * 16, o32, st_uc);
            else
              block_store<float, 32>(part + ((size_t)pid * M + m0 + m) * N_dim + tile_n0 * 16, o32);
          }
      } else {
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
          for (int m = 0; m < MB; ++m)
            if (m < mrows)
              block_store<float, 16>(part + ((size_t)pid * M + m0 + m) * N_dim + (tile_n0 + j) * 16,
                                     acc.template select<16, 1>((j * MB + m) * 16));
      }
    }
  }

  template <int RC>
  static ESIMD_INLINE void run_grp_slice_rc(
      const fp16* xh_blk, const uint32_t* tr, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt, int t0_tok = 0) {
    simd<float, RC * 16 * NT> acc = 0.0f;
    if (r0 < r1) {
      // Climb 24 ST_ONLY: L1=streaming, L2=uncached on 1-use K=4 expert weights; L1/L2 cached on reused xh_blk!
      constexpr auto tr_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
      constexpr auto xh_props = properties{cache_hint_L1<cache_hint::cached>,    cache_hint_L2<cache_hint::cached>};
      auto load_tr = [&](int r_i) __attribute__((always_inline)) {
        const uint32_t* p = tr + ((size_t)r_i * tiles_n + tile_n0) * W;
        if constexpr (NT * W <= 64) {
          return block_load<uint32_t, NT * W>(p, tr_props);
        } else if constexpr (NT * W == 128) {
          simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p), tr_props);
          return raw.template bit_cast_view<uint32_t>().read();
        } else {
          return block_load<uint32_t, NT * W>(p);
        }
      };
      auto load_xh = [&](int r_i) __attribute__((always_inline)) {
        const fp16* p = xh_blk + (size_t)r_i * (MB * 16u) + (size_t)t0_tok * 16u;
        if constexpr (RC * 16 <= 128) return block_load<fp16, RC * 16>(p, xh_props);
        else                          return block_load<fp16, RC * 16>(p);
      };
      auto dpas_grp_step = [&](simd<uint32_t, NT * W>& w_cur, simd<fp16, RC * 16>& a_cur) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
#pragma unroll
        for (int j = 0; j < NT; ++j) {
          simd<uint32_t, W> dw = w_cur.template select<W, 1>(j * W);
          simd<uint32_t, W> dwprev;
          dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
          dwprev[0] = dw[W - 1];
          if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
          simd<fp16, 256> Bv;
          decode_tile_b(dw, dwprev, Bv);
          auto c = acc.template select<RC * 16, 1>(j * RC * 16);
          c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, a_cur);
        }
      };
      if constexpr (NT == 2 && RC <= 2) {
        // Climb 77: Compact 1-copy 4-deep software pipeline (1024B in flight/thr, ~19KB L1-I resident, 0-ULP!)
        simd<uint32_t, NT * W> w0 = load_tr(r0), w1, w2, w3;
        simd<fp16, RC * 16>    a0 = load_xh(r0), a1, a2, a3;
        if (r0 + 1 < r1) { w1 = load_tr(r0 + 1); a1 = load_xh(r0 + 1); }
        if (r0 + 2 < r1) { w2 = load_tr(r0 + 2); a2 = load_xh(r0 + 2); }
        if (r0 + 3 < r1) { w3 = load_tr(r0 + 3); a3 = load_xh(r0 + 3); }
        for (int r = r0; r < r1; ++r) {
          simd<uint32_t, NT * W> w4;
          simd<fp16, RC * 16>    a4;
          if (r + 4 < r1) { w4 = load_tr(r + 4); a4 = load_xh(r + 4); }
          dpas_grp_step(w0, a0);
          w0 = w1; a0 = a1;
          w1 = w2; a1 = a2;
          w2 = w3; a2 = a3;
          w3 = w4; a3 = a4;
        }
      } else if constexpr ((NT == 2 && RC > 2) || (NT == 4 && MB <= 8 && RC <= 2)) {
        // Climb 77: Compact 1-copy 3-deep software pipeline (upgrades NT=2 RC=4,8 stragglers from 2-deep -> 3-deep, ~19KB L1-I, 0-ULP!)
        simd<uint32_t, NT * W> w0 = load_tr(r0), w1, w2;
        simd<fp16, RC * 16>    a0 = load_xh(r0), a1, a2;
        if (r0 + 1 < r1) { w1 = load_tr(r0 + 1); a1 = load_xh(r0 + 1); }
        if (r0 + 2 < r1) { w2 = load_tr(r0 + 2); a2 = load_xh(r0 + 2); }
        for (int r = r0; r < r1; ++r) {
          simd<uint32_t, NT * W> w3;
          simd<fp16, RC * 16>    a3;
          if (r + 3 < r1) { w3 = load_tr(r + 3); a3 = load_xh(r + 3); }
          dpas_grp_step(w0, a0);
          w0 = w1; a0 = a1;
          w1 = w2; a1 = a2;
          w2 = w3; a2 = a3;
        }
      } else if constexpr (NT == 4 && MB <= 8) {
        // Climb 75A: 2-deep software pipeline for NT=4 MB<=8 RC=4,8 (512B bursts, zero spill!)
        simd<uint32_t, NT * W> w0 = load_tr(r0), w1;
        simd<fp16, RC * 16>    a0 = load_xh(r0), a1;
        if (r0 + 1 < r1) { w1 = load_tr(r0 + 1); a1 = load_xh(r0 + 1); }
        for (int r = r0; r < r1; ++r) {
          simd<uint32_t, NT * W> w2;
          simd<fp16, RC * 16>    a2;
          if (r + 2 < r1) { w2 = load_tr(r + 2); a2 = load_xh(r + 2); }
          dpas_grp_step(w0, a0);
          w0 = w1; a0 = a1;
          w1 = w2; a1 = a2;
        }
      } else {
        simd<uint32_t, NT * W> words_cur = load_tr(r0);
        simd<fp16, RC * 16> A_cur = load_xh(r0);
        for (int r = r0; r < r1; ++r) {
          simd<uint32_t, NT * W> words_nxt;
          simd<fp16, RC * 16> A_nxt;
          if (r + 1 < r1) {
            words_nxt = load_tr(r + 1);
            A_nxt = load_xh(r + 1);
          }
          // Climb 22B-fix: ALL RC=1,2,4,8 FULLY UNROLLED on j=0..NT-1 (actual .text ~16.9 KB << 64 KB L1 I-cache!)
#pragma unroll
          for (int j = 0; j < NT; ++j) {
            simd<uint32_t, W> dw = words_cur.template select<W, 1>(j * W);
            simd<uint32_t, W> dwprev;
            dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
            dwprev[0] = dw[W - 1];
            if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
            simd<fp16, 256> Bv;
            decode_tile_b(dw, dwprev, Bv);
            auto c = acc.template select<RC * 16, 1>(j * RC * 16);
            c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A_cur);
          }
          words_cur = words_nxt;
          A_cur = A_nxt;
        }
      }
    }
    if constexpr (NT == 2) {
#pragma unroll
      for (int m = 0; m < RC; ++m)
        if (t0_tok + m < cnt) {
          simd<float, 32> o32;
          o32.template select<16, 1>(0)  = acc.template select<16, 1>((0 * RC + m) * 16);
          o32.template select<16, 1>(16) = acc.template select<16, 1>((1 * RC + m) * 16);
          block_store<float, 32>(dst + (size_t)(t0_tok + m) * N_dim + tile_n0 * 16, o32);
        }
    } else if constexpr (NT == 4) {
#pragma unroll
      for (int m = 0; m < RC; ++m)
        if (t0_tok + m < cnt) {
          float* yp = dst + (size_t)(t0_tok + m) * N_dim + tile_n0 * 16;
          simd<float, 64> o64;
          o64.template select<16, 1>(0)  = acc.template select<16, 1>((0 * RC + m) * 16);
          o64.template select<16, 1>(16) = acc.template select<16, 1>((1 * RC + m) * 16);
          o64.template select<16, 1>(32) = acc.template select<16, 1>((2 * RC + m) * 16);
          o64.template select<16, 1>(48) = acc.template select<16, 1>((3 * RC + m) * 16);
          block_store<uint64_t, 32>(reinterpret_cast<uint64_t*>(yp), o64.template bit_cast_view<uint64_t>().read());
        }
    } else {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int m = 0; m < RC; ++m)
          if (t0_tok + m < cnt)
            block_store<float, 16>(dst + (size_t)(t0_tok + m) * N_dim + (tile_n0 + j) * 16,
                                   acc.template select<16, 1>((j * RC + m) * 16));
    }
  }

  // Climb 21: Ultra-compact single-decode_tile_b MoE K=4 slice (< 20 KB L1 I-cache fit!)
  //   - Non-unrolled j=0..NT-1 + unified cnt-adaptive xmx::dpas<8, 1..MB> -> ONE decode_tile_b total!
  //   - Single-pass for ALL cnt=1..MB (even NT=4!) with exact RC=1..8 DPAS repeat counts!
  static ESIMD_INLINE void run_grp_slice_compact(
      const fp16* xh_blk, const uint32_t* tr, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt) {
    simd<float, MB * 16 * NT> acc = 0.0f;
    if (r0 < r1) {
      constexpr bool PIPE_W = (NT <= 2);
      simd<uint32_t, NT * W> words_cur;
      if constexpr (PIPE_W)
        words_cur = block_load<uint32_t, NT * W>(tr + ((size_t)r0 * tiles_n + tile_n0) * W);
      simd<fp16, MB * 16> A_cur = 0;
      auto load_a = [&](int r_idx, simd<fp16, MB * 16>& dst_a) __attribute__((always_inline)) {
        const fp16* p = xh_blk + (size_t)r_idx * (MB * 16u);
        if (cnt == 1)      dst_a.template select<16, 1>(0) = block_load<fp16, 16>(p);
        else if (cnt == 2) dst_a.template select<32, 1>(0) = block_load<fp16, 32>(p);
        else if constexpr (MB == 4) {
          dst_a = block_load<fp16, 64>(p);
        } else {
          if (cnt <= 4)    dst_a.template select<64, 1>(0) = block_load<fp16, 64>(p);
          else             dst_a = block_load<fp16, 128>(p);
        }
      };
      load_a(r0, A_cur);
      for (int r = r0; r < r1; ++r) {
        simd<uint32_t, NT * W> words_nxt;
        simd<fp16, MB * 16> A_nxt;
        if constexpr (!PIPE_W) {
          words_cur = block_load<uint32_t, NT * W>(tr + ((size_t)r * tiles_n + tile_n0) * W);
        }
        if (r + 1 < r1) {
          if constexpr (PIPE_W)
            words_nxt = block_load<uint32_t, NT * W>(tr + ((size_t)(r + 1) * tiles_n + tile_n0) * W);
          load_a(r + 1, A_nxt);
        }
#pragma clang loop unroll(disable)
        for (int j = 0; j < NT; ++j) {
          simd<uint32_t, W> dw;
          if constexpr (NT == 2) {
            dw = (j == 0) ? words_cur.template select<W, 1>(0).read()
                          : words_cur.template select<W, 1>(W).read();
          } else {
            if (j == 0)      dw = words_cur.template select<W, 1>(0).read();
            else if (j == 1) dw = words_cur.template select<W, 1>(W).read();
            else if (j == 2) dw = words_cur.template select<W, 1>(2 * W).read();
            else             dw = words_cur.template select<W, 1>(3 * W).read();
          }
          simd<uint32_t, W> dwprev;
          dwprev.template select<W - 1, 1>(1) = dw.template select<W - 1, 1>(0);
          dwprev[0] = dw[W - 1];
          if constexpr (PLANAR) { planarize<1, D, G>(dw); planarize<1, D, G>(dwprev); }
          simd<fp16, 256> Bv;
          decode_tile_b(dw, dwprev, Bv);
          auto do_dpas = [&](auto c_tile) __attribute__((always_inline)) {
            if constexpr (MB == 4) {
              switch (cnt) {
                case 1: c_tile.template select<16, 1>(0) = xmx::dpas<8, 1, float, float, fp16, fp16>(c_tile.template select<16, 1>(0).read(), Bv, A_cur.template select<16, 1>(0).read()); break;
                case 2: c_tile.template select<32, 1>(0) = xmx::dpas<8, 2, float, float, fp16, fp16>(c_tile.template select<32, 1>(0).read(), Bv, A_cur.template select<32, 1>(0).read()); break;
                case 3: c_tile.template select<48, 1>(0) = xmx::dpas<8, 3, float, float, fp16, fp16>(c_tile.template select<48, 1>(0).read(), Bv, A_cur.template select<48, 1>(0).read()); break;
                default: c_tile = xmx::dpas<8, 4, float, float, fp16, fp16>(c_tile.read(), Bv, A_cur); break;
              }
            } else {
              switch (cnt) {
                case 1: c_tile.template select<16,  1>(0) = xmx::dpas<8, 1, float, float, fp16, fp16>(c_tile.template select<16,  1>(0).read(), Bv, A_cur.template select<16,  1>(0).read()); break;
                case 2: c_tile.template select<32,  1>(0) = xmx::dpas<8, 2, float, float, fp16, fp16>(c_tile.template select<32,  1>(0).read(), Bv, A_cur.template select<32,  1>(0).read()); break;
                case 3: c_tile.template select<48,  1>(0) = xmx::dpas<8, 3, float, float, fp16, fp16>(c_tile.template select<48,  1>(0).read(), Bv, A_cur.template select<48,  1>(0).read()); break;
                case 4: c_tile.template select<64,  1>(0) = xmx::dpas<8, 4, float, float, fp16, fp16>(c_tile.template select<64,  1>(0).read(), Bv, A_cur.template select<64,  1>(0).read()); break;
                case 5: c_tile.template select<80,  1>(0) = xmx::dpas<8, 5, float, float, fp16, fp16>(c_tile.template select<80,  1>(0).read(), Bv, A_cur.template select<80,  1>(0).read()); break;
                case 6: c_tile.template select<96,  1>(0) = xmx::dpas<8, 6, float, float, fp16, fp16>(c_tile.template select<96,  1>(0).read(), Bv, A_cur.template select<96,  1>(0).read()); break;
                case 7: c_tile.template select<112, 1>(0) = xmx::dpas<8, 7, float, float, fp16, fp16>(c_tile.template select<112, 1>(0).read(), Bv, A_cur.template select<112, 1>(0).read()); break;
                default: c_tile = xmx::dpas<8, 8, float, float, fp16, fp16>(c_tile.read(), Bv, A_cur); break;
              }
            }
          };
          if constexpr (NT == 2) {
            if (j == 0) do_dpas(acc.template select<MB * 16, 1>(0));
            else        do_dpas(acc.template select<MB * 16, 1>(MB * 16));
          } else {
            if (j == 0)      do_dpas(acc.template select<MB * 16, 1>(0));
            else if (j == 1) do_dpas(acc.template select<MB * 16, 1>(MB * 16));
            else if (j == 2) do_dpas(acc.template select<MB * 16, 1>(2 * MB * 16));
            else             do_dpas(acc.template select<MB * 16, 1>(3 * MB * 16));
          }
        }
        if constexpr (PIPE_W) words_cur = words_nxt;
        A_cur = A_nxt;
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

  static ESIMD_INLINE void run_grp_slice(
      const fp16* xh_blk, const uint32_t* tr, float* dst,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt) {
    // Climb 22B: NT=2 MB<=8 uses zero-branch RC=1 (unrolled!) + compact non-unrolled-j RC=2,4,8 (ZERO cnt branch in r-loop, <54 KB!)
    if constexpr (MB == 4 && NT == 2) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt);
      return;
    }
    if constexpr (MB == 8 && NT == 2) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      if (cnt <= 4) { run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
      run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt);
      return;
    }
    if constexpr (MB == 8 && NT == 4) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      if (cnt <= 4) { run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
      run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt);
      return;
    }
    if constexpr (MB <= 8 && NT == 4) {
      run_grp_slice_compact(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt);
      return;
    }
    if constexpr (NT == 4) {
      for (int t0 = 0; t0 < cnt; t0 += 8) {
        int rem = cnt - t0;
        if (rem == 1)      run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
        else if (rem == 2) run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
        else if (rem <= 4) run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
        else               run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt, t0);
      }
      return;
    }
    if constexpr (MB == 16 || (MB == 32 && NT == 2)) {
      if (cnt == 1) { run_grp_slice_rc<1>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 1); return; }
      if (cnt == 2) { run_grp_slice_rc<2>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, 2); return; }
      if (cnt <= 4) { run_grp_slice_rc<4>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
      if (cnt <= 8) { run_grp_slice_rc<8>(xh_blk, tr, dst, tiles_n, N_dim, tile_n0, r0, r1, cnt); return; }
    }
    simd<float, MB * 16 * NT> acc = 0.0f;
    // Climb 64B/66B: ST_ONLY (L2=uncached) + 1-deep weight prefetch + parallel B0+B1 decode for MB=16/32 prefill (0-ULP!)
    constexpr auto tr_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto xh_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    if constexpr (NT == 2 && NT * W <= 64 && MB <= 32) {
      if (r0 < r1) {
        simd<uint32_t, NT * W> w_cur = block_load<uint32_t, NT * W>(tr + ((size_t)r0 * tiles_n + tile_n0) * W, tr_props);
        for (int r = r0; r < r1; ++r) {
          simd<uint32_t, NT * W> w_nxt;
          if (r + 1 < r1)
            w_nxt = block_load<uint32_t, NT * W>(tr + ((size_t)(r + 1) * tiles_n + tile_n0) * W, tr_props);
          const fp16* xbase = xh_blk + (size_t)r * (MB * 16u);
          // Climb 66B: 512B coalesced A01 (A0+A1) hoist before B0/B1 decode + A23 hoist before A0/A1 DPAS (0-ULP!)
          simd<uint64_t, 64> raw_a01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase), xh_props);
          simd<uint32_t, W> dw0 = w_cur.template select<W, 1>(0);
          simd<uint32_t, W> dp0;
          dp0.template select<W - 1, 1>(1) = dw0.template select<W - 1, 1>(0);
          dp0[0] = dw0[W - 1];
          if constexpr (PLANAR) { planarize<1, D, G>(dw0); planarize<1, D, G>(dp0); }
          simd<fp16, 256> B0;
          decode_tile_b(dw0, dp0, B0);
          simd<uint32_t, W> dw1 = w_cur.template select<W, 1>(W);
          simd<uint32_t, W> dp1;
          dp1.template select<W - 1, 1>(1) = dw1.template select<W - 1, 1>(0);
          dp1[0] = dw1[W - 1];
          if constexpr (PLANAR) { planarize<1, D, G>(dw1); planarize<1, D, G>(dp1); }
          simd<fp16, 256> B1;
          decode_tile_b(dw1, dp1, B1);
          simd<uint64_t, 64> raw_a23;
          if constexpr (MB == 32) {
            if (cnt > 16)
              raw_a23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(xbase + 256u), xh_props);
          }
          simd<fp16, 256> A01 = raw_a01.template bit_cast_view<fp16>().read();
          {
            simd<fp16, 128> A0 = A01.template select<128, 1>(0).read();
            auto c0 = acc.template select<128, 1>(0);
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), B0, A0);
            auto c1 = acc.template select<128, 1>(MB * 16);
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), B1, A0);
          }
          {
            simd<fp16, 128> A1 = A01.template select<128, 1>(128).read();
            auto c0 = acc.template select<128, 1>((0 * MB + 8) * 16);
            c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), B0, A1);
            auto c1 = acc.template select<128, 1>((1 * MB + 8) * 16);
            c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), B1, A1);
          }
          if constexpr (MB == 32) {
            if (cnt > 16) {
              simd<fp16, 256> A23 = raw_a23.template bit_cast_view<fp16>().read();
              {
                simd<fp16, 128> A2 = A23.template select<128, 1>(0).read();
                auto c0 = acc.template select<128, 1>((0 * MB + 16) * 16);
                c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), B0, A2);
                auto c1 = acc.template select<128, 1>((1 * MB + 16) * 16);
                c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), B1, A2);
              }
              if (cnt > 24) {
                simd<fp16, 128> A3 = A23.template select<128, 1>(128).read();
                auto c0 = acc.template select<128, 1>((0 * MB + 24) * 16);
                c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c0), B0, A3);
                auto c1 = acc.template select<128, 1>((1 * MB + 24) * 16);
                c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c1), B1, A3);
              }
            }
          }
          w_cur = w_nxt;
        }
      }
    } else {
      for (int r = r0; r < r1; ++r) {
        size_t t0 = (size_t)r * tiles_n + tile_n0;
        simd<uint32_t, NT * W> words, prevs;
        if constexpr (NT * W <= 64) {
          words = block_load<uint32_t, NT * W>(tr + t0 * W, tr_props);
          prevs.template select<NT * W - 1, 1>(1) = words.template select<NT * W - 1, 1>(0);
#pragma unroll
          for (int j = 0; j < NT; ++j) prevs[j * W] = words[j * W + W - 1];
        } else {
          load_words<NT, W>(tr + t0 * W, words, prevs);
        }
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
            simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16, xh_props);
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
              simd<fp16, RC * 16> A = block_load<fp16, RC * 16>(xbase + rb * RC * 16, xh_props);
              auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
              c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A);
            }
          }
        }
      }
    }
    if constexpr (NT == 2) {
      for (int m = 0; m < cnt; ++m) {
        simd<float, 32> o32;
        o32.template select<16, 1>(0)  = acc.template select<16, 1>((0 * MB + m) * 16);
        o32.template select<16, 1>(16) = acc.template select<16, 1>((1 * MB + m) * 16);
        block_store<float, 32>(dst + (size_t)m * N_dim + tile_n0 * 16, o32);
      }
    } else {
#pragma unroll
      for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int m = 0; m < MB; ++m)
          if (m < cnt)
            block_store<float, 16>(dst + (size_t)m * N_dim + (tile_n0 + j) * 16,
                                   acc.template select<16, 1>((j * MB + m) * 16));
    }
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
DEF_DPAS_KERNEL(EsimdDpasK8MB16, 8, 16, 2)
DEF_DPAS_KERNEL(EsimdDpasK8MB32, 8, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK8MB32NT2, 8, 32, 2)
DEF_DPAS_KERNEL(EsimdDpasK8MB64, 8, 64, 1)
DEF_DPAS_KERNEL(EsimdDpasK6MB4,  6,  4, 2)
DEF_DPAS_KERNEL(EsimdDpasK6MB8,  6,  8, 2)
DEF_DPAS_KERNEL(EsimdDpasK6MB32, 6, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK5MB4,  5,  4, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB8,  5,  8, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB16, 5, 16, 2)
DEF_DPAS_KERNEL(EsimdDpasK5MB32, 5, 32, 1)
DEF_DPAS_KERNEL(EsimdDpasK5MB32NT2, 5, 32, 2)
#define DEF_DPAS_F16_KERNEL(NAME, K, MB, NT) \
struct NAME { \
  const fp16* xh_blk; const uint32_t* tr; fp16* part; \
  int M, K_dim, N_dim, Psplit, Mp; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    EsimdDpasStream<K, MB, NT>::template run<true>(xh_blk, tr, part, M, K_dim, N_dim, Psplit, Mp, it.get_global_id(0)); \
  } \
};
DEF_DPAS_F16_KERNEL(EsimdDpasK5MB16F16,    5, 16, 2)
DEF_DPAS_F16_KERNEL(EsimdDpasK5MB32NT2F16, 5, 32, 2)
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
struct EsimdDequantK5Vnni {
  const uint32_t* tr; fp16* W_vnni; int K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_dequant_vnni<5>(tr, W_vnni, K_dim, N_dim, it.get_global_id(0));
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

// Climb 14B: COMPACT (<32 KB L1 I-cache!) FUSED MoE K=4 Gate + Up + svh FWHT + SiLU + down.suh FWHT -> d_xh_d!
// 512B coalesced NT=4 bursts + PIPE_W software prefetch + compact 2-step jb=0..1 loop (was 362 KB unrolled!)
// Eliminates d_part_gu (-334 MiB/rnd!) + k_moe_swg (-0.63ms) + 40 barriers!
template <int MBV>
struct EsimdMoeK4GuGrpSwiGluImpl {
  template <int RC>
  static ESIMD_INLINE void gemm8_pass(
      int t0, int tile_n0, const fp16* xh, const uint32_t* tr, simd<float, RC * 128>& acc) {
    acc = 0.0f;
    // Two 512B bursts per K-row (jb=0: tiles 0..3, jb=1: tiles 4..7) with PIPE_W double buffering!
    simd<uint32_t, 128> w_cur = block_load<uint32_t, 128>(tr + (size_t)tile_n0 * 32u);
    simd<fp16, RC * 16> A_cur = block_load<fp16, RC * 16>(xh + (size_t)t0 * 16u);
    for (int r = 0; r < 128; ++r) {
      simd<uint32_t, 128> w_hi = block_load<uint32_t, 128>(tr + ((size_t)r * 32u + (size_t)tile_n0 + 4u) * 32u);
      // Decode & DPAS tiles 0..3 while w_hi is in flight!
      for (int j = 0; j < 4; ++j) {
        simd<uint32_t, 32> dw = w_cur.template select<32, 1>(j * 32);
        simd<uint32_t, 32> prev;
        prev.template select<31, 1>(1) = dw.template select<31, 1>(0);
        prev[0] = dw[31];
        simd<fp16, 256> Bv;
        EsimdDpasStream<4, MBV, 1>::build_k4(dw, prev, Bv);
        auto c = acc.template select<RC * 16, 1>(j * RC * 16);
        c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A_cur);
      }
      simd<uint32_t, 128> w_nxt;
      simd<fp16, RC * 16> A_nxt;
      if (r + 1 < 128) {
        w_nxt = block_load<uint32_t, 128>(tr + ((size_t)(r + 1) * 32u + (size_t)tile_n0) * 32u);
        A_nxt = block_load<fp16, RC * 16>(xh + (size_t)(r + 1) * (MBV * 16u) + (size_t)t0 * 16u);
      }
      // Decode & DPAS tiles 4..7 while w_nxt & A_nxt are in flight!
      for (int j = 0; j < 4; ++j) {
        simd<uint32_t, 32> dw = w_hi.template select<32, 1>(j * 32);
        simd<uint32_t, 32> prev;
        prev.template select<31, 1>(1) = dw.template select<31, 1>(0);
        prev[0] = dw[31];
        simd<fp16, 256> Bv;
        EsimdDpasStream<4, MBV, 1>::build_k4(dw, prev, Bv);
        auto c = acc.template select<RC * 16, 1>((4 + j) * RC * 16);
        c = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(c), Bv, A_cur);
      }
      w_cur = w_nxt;
      A_cur = A_nxt;
    }
  }

  template <int RC>
  static ESIMD_INLINE void run_chunk(
      int t0, int cnt, int tile_n0,
      const fp16* xh_g, const fp16* xh_u,
      const uint32_t* tr_g, const uint32_t* tr_u,
      const fp16* gsv_p, const fp16* usv_p, const fp16* dsu_p,
      fp16* dst_base) {
    simd<float, RC * 128> acc;
    gemm8_pass<RC>(t0, tile_n0, xh_g, tr_g, acc);
    simd<float, 128> gsv = convert<float>(block_load<fp16, 128>(gsv_p));
    simd<fp16, RC * 128> g_act;
    for (int m = 0; m < RC; ++m) {
      if (t0 + m >= cnt) break;
      simd<float, 128> gv;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        gv.template select<16, 1>(j * 16) = acc.template select<16, 1>((j * RC + m) * 16);
      fwht128(gv);
      gv = gv * kRsqrt128 * gsv;
      g_act.template select<128, 1>(m * 128) = convert<fp16>(gv / (1.0f + sycl::ext::intel::esimd::exp(-gv)));
    }
    gemm8_pass<RC>(t0, tile_n0, xh_u, tr_u, acc);
    simd<float, 128> usv = convert<float>(block_load<fp16, 128>(usv_p));
    simd<fp16,  128> dsu = block_load<fp16, 128>(dsu_p);
    for (int m = 0; m < RC; ++m) {
      if (t0 + m >= cnt) break;
      simd<float, 128> uv;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        uv.template select<16, 1>(j * 16) = acc.template select<16, 1>((j * RC + m) * 16);
      fwht128(uv);
      uv = uv * kRsqrt128 * usv;
      simd<fp16, 128> z = convert<fp16>(convert<float>(g_act.template select<128, 1>(m * 128).read()) * uv);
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
    int pid, g, r0, r1; \
    if (P == 1)      { pid = 0;        g = rem2;      r0 = 0;          r1 = 128;              } \
    else if (P == 2) { pid = rem2 & 1; g = rem2 >> 1; r0 = pid << 6;   r1 = (pid + 1) << 6;   } \
    else if (P == 4) { pid = rem2 & 3; g = rem2 >> 2; r0 = pid << 5;   r1 = (pid + 1) << 5;   } \
    else if (P == 8) { pid = rem2 & 7; g = rem2 >> 3; r0 = pid << 4;   r1 = (pid + 1) << 4;   } \
    else             { pid = rem2 % P; g = rem2 / P;  r0 = (128 * pid) / P; r1 = (128 * (pid + 1)) / P; } \
    int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0]; \
    if (g >= ng) return; \
    int cnt = grp_cnt[g]; \
    if (cnt <= 0) return; \
    int eid = grp_eid[g]; \
    const uint32_t* tr = reinterpret_cast<const uint32_t*>( \
        exp_base + (uint64_t)eid * EXP_BLOB_BYTES + (is_up ? O_UTR_B : O_GTR_B)); \
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (128u * (size_t)MBV * 16u); \
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * P + pid) * ((size_t)MBV * 512u); \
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
    int pid, g, r0, r1; \
    if (P == 1)      { pid = 0;       g = rem;      r0 = 0;          r1 = 32;              } \
    else if (P == 2) { pid = rem & 1; g = rem >> 1; r0 = pid << 4;   r1 = (pid + 1) << 4;  } \
    else if (P == 4) { pid = rem & 3; g = rem >> 2; r0 = pid << 3;   r1 = (pid + 1) << 3;  } \
    else if (P == 8) { pid = rem & 7; g = rem >> 3; r0 = pid << 2;   r1 = (pid + 1) << 2;  } \
    else             { pid = rem % P; g = rem / P;  r0 = (32 * pid) / P; r1 = (32 * (pid + 1)) / P; } \
    int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0]; \
    if (g >= ng) return; \
    int cnt = grp_cnt[g]; \
    if (cnt <= 0) return; \
    int eid = grp_eid[g]; \
    const uint32_t* tr = reinterpret_cast<const uint32_t*>( \
        exp_base + (uint64_t)eid * EXP_BLOB_BYTES + O_DTR_B); \
    const fp16* xh = xh_d_blk + (size_t)g * (32u * (size_t)MBV * 16u); \
    float* dst = part_d + ((size_t)g * P + pid) * ((size_t)MBV * 2048u); \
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
    if (k0_s < k0_e) {
      // Climb 67B: Pipeline A01 alongside b0/b1 (kills per-k0 L1/L2 stall in 40x/rnd XMX Router, 0-ULP!)
      int kx = k0_s >> 1;
      simd<uint32_t, 128> b0_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> A_cur = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_s, 0);
      int k0_last = k0_e - 32;
      for (int k0 = k0_s; k0 < k0_last; k0 += 32) {
        int kxn = (k0 + 32) >> 1;
        simd<uint32_t, 128> b0_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn,     n0);
        simd<uint32_t, 128> b1_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn + 8, n0);
        simd<fp16, 256> A_nxt = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0 + 32, 0);
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(0).read());
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(128).read());
        b0_cur = b0_nxt; b1_cur = b1_nxt; A_cur = A_nxt;
      }
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(0).read());
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(128).read());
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
    if (k0_s < k0_e) {
      // Climb 67B: Pipeline A01 alongside b0/b1 (kills per-k0 L1/L2 stall in 40x/rnd XMX Router, 0-ULP!)
      int kx = k0_s >> 1;
      simd<uint32_t, 128> b0_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> A_cur = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_s, 0);
      int k0_last = k0_e - 32;
      for (int k0 = k0_s; k0 < k0_last; k0 += 32) {
        int kxn = (k0 + 32) >> 1;
        simd<uint32_t, 128> b0_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn,     n0);
        simd<uint32_t, 128> b1_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn + 8, n0);
        simd<fp16, 256> A_nxt = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0 + 32, 0);
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(0).read());
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(128).read());
        b0_cur = b0_nxt; b1_cur = b1_nxt; A_cur = A_nxt;
      }
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b0_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(0).read());
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, b1_cur.template bit_cast_view<fp16>().read(), A_cur.template select<128, 1>(128).read());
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
    if (k0_s < k0_e) {
      // Climb 67B: A0/A1 ping-pong across m-halves & k0 (hides ALL A L1/L2 latency in 40x/rnd XMX Router, 0-ULP!)
      int kx = k0_s >> 1;
      simd<uint32_t, 128> b0_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_s, m0);
      int k0_last = k0_e - 32;
      for (int k0 = k0_s; k0 < k0_last; k0 += 32) {
        int kxn = (k0 + 32) >> 1;
        simd<uint32_t, 128> b0_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn,     n0);
        simd<uint32_t, 128> b1_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn + 8, n0);
        simd<fp16, 256> A1;
        if (mrows > 8)
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + 8);
        simd<fp16, 256> B0 = b0_cur.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1_cur.template bit_cast_view<fp16>().read();
        {
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
        }
        A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0 + 32, m0);
        if (mrows > 8) {
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
        }
        b0_cur = b0_nxt; b1_cur = b1_nxt;
      }
      {
        simd<fp16, 256> A1;
        if (mrows > 8)
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_last, m0 + 8);
        simd<fp16, 256> B0 = b0_cur.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1_cur.template bit_cast_view<fp16>().read();
        {
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
        }
        if (mrows > 8) {
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
        }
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
  template <cache_hint WL2>
  static ESIMD_INLINE void run_kloop(
      const uint32_t* W32, const fp16* X,
      unsigned w_bytes_m1, unsigned n_rows_m1, unsigned m_rows_m1,
      int k0_s, int k0_e, int n0, int m0, int mrows,
      simd<float, 32 * 16>& acc) {
    if (k0_s < k0_e) {
      // Climb 67B: A0/A1 ping-pong across all 4 rb=0..3 AND k0 (kills 4 serial L1/L2 stalls/k0 in 40x/rnd XMX Router, 0-ULP!)
      int kx = k0_s >> 1;
      simd<uint32_t, 128> b0_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, WL2>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, WL2>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_s, m0);
      int k0_last = k0_e - 32;
      for (int k0 = k0_s; k0 < k0_last; k0 += 32) {
        int kxn = (k0 + 32) >> 1;
        simd<uint32_t, 128> b0_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, WL2>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn,     n0);
        simd<uint32_t, 128> b1_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, WL2>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kxn + 8, n0);
        simd<fp16, 256> A1;
        if (mrows > 8)
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + 8);
        simd<fp16, 256> B0 = b0_cur.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1_cur.template bit_cast_view<fp16>().read();
        {
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
        }
        if (mrows > 16)
          A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + 16);
        else
          A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0 + 32, m0);
        if (mrows > 8) {
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
        }
        if (mrows > 24)
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + 24);
        if (mrows > 16) {
          auto c = acc.template select<128, 1>(256);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
          A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0 + 32, m0);
        }
        if (mrows > 24) {
          auto c = acc.template select<128, 1>(384);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
        }
        b0_cur = b0_nxt; b1_cur = b1_nxt;
      }
      {
        simd<fp16, 256> A1;
        if (mrows > 8)
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_last, m0 + 8);
        simd<fp16, 256> B0 = b0_cur.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1_cur.template bit_cast_view<fp16>().read();
        {
          auto c = acc.template select<128, 1>(0);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
        }
        if (mrows > 16)
          A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_last, m0 + 16);
        if (mrows > 8) {
          auto c = acc.template select<128, 1>(128);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
        }
        if (mrows > 24)
          A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X, w_bytes_m1, m_rows_m1, w_bytes_m1, k0_last, m0 + 24);
        if (mrows > 16) {
          auto c = acc.template select<128, 1>(256);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
        }
        if (mrows > 24) {
          auto c = acc.template select<128, 1>(384);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
        }
      }
    }
  }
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
    if (m_blks == 1) run_kloop<cache_hint::uncached>(W32, X, w_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, acc);
    else             run_kloop<cache_hint::cached>  (W32, X, w_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, acc);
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

// Climb 18: Single-Kernel High-Occupancy FP16 16x16 GR Up-Mix (256 threads @ M=32 = full occupancy, 2x LESS G.up DRAM than 8x16 + 2D-LSC normed!)
struct EsimdGrUpMix2D16x16Batched {
  const fp16* hc_up;      // [8192, 256] fp16
  const fp16* t256_f16;   // [M, 256] fp16
  const fp16* normed_f16; // [M, 8192] fp16
  fp16* mixed_out;        // [M, 2048] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 16;
    if (m0 >= M) return;
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > 16) mrows = 16;

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned n_rows_m1  = 8192u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 16 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 16 * 16> acc = 0.0f;
      int row_w = h * 2048 + d0;
      for (int k0 = 0; k0 < 256; k0 += 16) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, row_w);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        {
          simd<fp16, 128> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 1, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
          auto c = acc.template select<128, 1>(0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
        }
        if (mrows > 8) {
          simd<fp16, 128> A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 1, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + 8);
          auto c = acc.template select<128, 1>(128);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1);
        }
      }
      {
        simd<uint16_t, 128> nf = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
        int m0_end = (mrows < 8) ? mrows : 8;
        for (int m = 0; m < m0_end; ++m) {
          simd<float, 16> v = acc.template select<16, 1>(m * 16);
          simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
          simd<float, 16> nfv = convert<float>(nf.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
          auto os = out_sum.template select<16, 1>(m * 16);
          os = simd<float, 16>(os) + sig * nfv;
        }
      }
      if (mrows > 8) {
        simd<uint16_t, 128> nf = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false>(N16, 16383u, m_rows_m1, 16383u, row_w, m0 + 8);
        for (int m = 8; m < mrows; ++m) {
          simd<float, 16> v = acc.template select<16, 1>(m * 16);
          simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
          simd<float, 16> nfv = convert<float>(nf.template select<16, 1>((m - 8) * 16).template bit_cast_view<fp16>().read());
          auto os = out_sum.template select<16, 1>(m * 16);
          os = simd<float, 16>(os) + sig * nfv;
        }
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
static ESIMD_INLINE void unpack_s4_bf16(simd<uint64_t, 64>& raw01, simd<uint64_t, 64>& raw23,
                                        simd<float, 128>& S0, simd<float, 128>& S1,
                                        simd<float, 128>& S2, simd<float, 128>& S3) {
  auto cvt = [](simd<uint16_t, 128> h) -> simd<float, 128> {
    simd<uint32_t, 128> u = convert<uint32_t>(h) << 16;
    return u.template bit_cast_view<float>().read();
  };
  simd<uint16_t, 256> h01 = raw01.template bit_cast_view<uint16_t>().read();
  simd<uint16_t, 256> h23 = raw23.template bit_cast_view<uint16_t>().read();
  S0 = cvt(h01.template select<128, 1>(0).read());
  S1 = cvt(h01.template select<128, 1>(128).read());
  S2 = cvt(h23.template select<128, 1>(0).read());
  S3 = cvt(h23.template select<128, 1>(128).read());
}

static ESIMD_INLINE void load_s4_bf16(const uint16_t* Sp, int j0,
                                      simd<float, 128>& S0, simd<float, 128>& S1,
                                      simd<float, 128>& S2, simd<float, 128>& S3) {
  // Climb 46A: L1=streaming, L2=uncached (st.uc) on 30..240 MiB 1-use S_pool -> stops evicting 18MB L2 (DFlash2 & trunk buffers)!
  constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
  simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 0) * 128u), s_props);
  simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 2) * 128u), s_props);
  unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
}

static ESIMD_INLINE void store_s4_bf16(uint16_t* Sp, int j0,
                                       const simd<float, 128>& S0, const simd<float, 128>& S1,
                                       const simd<float, 128>& S2, const simd<float, 128>& S3) {
  // Climb 46A: L1=streaming, L2=uncached on 240 MiB S_pool commit store -> keeps 22MB DFlash2 hot in 18MB L2!
  constexpr auto st_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
  auto pack = [](simd<float, 128> s) -> simd<uint16_t, 128> {
    simd<uint32_t, 128> u = s.template bit_cast_view<uint32_t>().read();
    u += 0x7FFFu + ((u >> 16) & 1u);
    return convert<uint16_t>(u >> 16);
  };
  simd<uint16_t, 256> h01, h23;
  h01.template select<128, 1>(0)   = pack(S0);
  h01.template select<128, 1>(128) = pack(S1);
  h23.template select<128, 1>(0)   = pack(S2);
  h23.template select<128, 1>(128) = pack(S3);
  block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(Sp + (size_t)(j0 + 0) * 128u), h01.template bit_cast_view<uint64_t>().read(), st_props);
  block_store<uint64_t, 64>(reinterpret_cast<uint64_t*>(Sp + (size_t)(j0 + 2) * 128u), h23.template bit_cast_view<uint64_t>().read(), st_props);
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
    constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 0) * 128u), s_props);
    simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 2) * 128u), s_props);
    simd<uint64_t, 64> rq_cur, rk_cur;
    simd<float, 4> vv_cur;
    float beta_cur = 0.0f, g_cur = 0.0f;
    if (M > 0) {
      rq_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_norm_m + kh * 128u), q_props);
      rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_norm_m + 2048u + kh * 128u), q_props);
      vv_cur   = block_load<float, 4>(qkv_norm_m + 4096u + vh * 128u + j0, q_props);
      beta_cur = beta_m[vh];
      g_cur    = g_m[vh];
    }
    unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
    for (int m = 0; m < M; ++m) {
      simd<float, 128> qv = rq_cur.bit_cast_view<float>().read();
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv = vv_cur;
      float beta_h = beta_cur, g_h = g_cur;
      if (m + 1 < M) {
        const float* qkv_n = qkv_norm_m + (size_t)(m + 1) * 8192u;
        rq_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + kh * 128u), q_props);
        rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur   = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        beta_cur = beta_m[(size_t)(m + 1) * 32u + vh];
        g_cur    = g_m[(size_t)(m + 1) * 32u + vh];
      }
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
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
    constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 0) * 128u), s_props);
    simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 2) * 128u), s_props);
    int m0 = ci * B;
    simd<uint64_t, 64> rq_cur, rk_cur;
    simd<float, 4> vv_cur;
    float beta_cur = 0.0f, g_cur = 0.0f;
    if (B > 0) {
      const float* qkv0 = qkv_norm_m + (size_t)m0 * 8192u;
      rq_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv0 + kh * 128u), q_props);
      rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv0 + 2048u + kh * 128u), q_props);
      vv_cur   = block_load<float, 4>(qkv0 + 4096u + vh * 128u + j0, q_props);
      beta_cur = beta_m[(size_t)m0 * 32u + vh];
      g_cur    = g_m[(size_t)m0 * 32u + vh];
    }
    unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
    for (int t = 0; t < B; ++t) {
      int m = m0 + t;
      simd<float, 128> qv = rq_cur.bit_cast_view<float>().read();
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv = vv_cur;
      float beta_h = beta_cur, g_h = g_cur;
      if (t + 1 < B) {
        const float* qkv_n = qkv_norm_m + (size_t)(m + 1) * 8192u;
        rq_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + kh * 128u), q_props);
        rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur   = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        beta_cur = beta_m[(size_t)(m + 1) * 32u + vh];
        g_cur    = g_m[(size_t)(m + 1) * 32u + vh];
      }
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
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
    const uint16_t* Spb = S_bak + (size_t)vh * 16384u;
    constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Spb + (size_t)(j0 + 0) * 128u), s_props);
    simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Spb + (size_t)(j0 + 2) * 128u), s_props);
    float dt_b = bf16_u16_to_f32(dt_bias[vh]);
    float ea   = sycl::ext::intel::esimd::exp(bf16_u16_to_f32(a_log[vh]));
    simd<uint64_t, 64> rk_cur;
    simd<float, 4> vv_cur;
    float b_raw = 0.0f, a_raw = 0.0f;
    if (n_keep > 0) {
      rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_m + 2048u + kh * 128u), q_props);
      vv_cur = block_load<float, 4>(qkv_m + 4096u + vh * 128u + j0, q_props);
      b_raw  = b_in_m[vh];
      a_raw  = a_in_m[vh];
    }
    unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
    for (int m = 0; m < n_keep; ++m) {
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv = vv_cur;
      float br = b_raw, ar = a_raw;
      if (m + 1 < n_keep) {
        const float* qkv_n = qkv_m + (size_t)(m + 1) * 8192u;
        rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        b_raw  = b_in_m[(size_t)(m + 1) * 32u + vh];
        a_raw  = a_in_m[(size_t)(m + 1) * 32u + vh];
      }
      kv = kv * sycl::ext::intel::esimd::rsqrt(reduce<float>(kv * kv, std::plus<>{}) + 1e-6f);
      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-br));
      float av = ar + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * ea);
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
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
    const uint16_t* Spb = S_bak_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Spb + (size_t)(j0 + 0) * 128u), s_props);
    simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Spb + (size_t)(j0 + 2) * 128u), s_props);
    float dt_b = bf16_u16_to_f32(dt_bias[vh]);
    float ea   = sycl::ext::intel::esimd::exp(bf16_u16_to_f32(a_log[vh]));
    int m0 = ci * B;
    const float* qkv0 = qkv_m + (size_t)m0 * 8192u;
    simd<uint64_t, 64> rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv0 + 2048u + kh * 128u), q_props);
    simd<float, 4> vv_cur     = block_load<float, 4>(qkv0 + 4096u + vh * 128u + j0, q_props);
    float b_raw = b_in_m[(size_t)m0 * 32u + vh];
    float a_raw = a_in_m[(size_t)m0 * 32u + vh];
    unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
    for (int t = 0; t < na; ++t) {
      int m = m0 + t;
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv = vv_cur;
      float br = b_raw, ar = a_raw;
      if (t + 1 < na) {
        const float* qkv_n = qkv_m + (size_t)(m + 1) * 8192u;
        rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        b_raw  = b_in_m[(size_t)(m + 1) * 32u + vh];
        a_raw  = a_in_m[(size_t)(m + 1) * 32u + vh];
      }
      kv = kv * sycl::ext::intel::esimd::rsqrt(reduce<float>(kv * kv, std::plus<>{}) + 1e-6f);
      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-br));
      float av = ar + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * ea);
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
    }
    store_s4_bf16(S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u, j0, S0, S1, S2, S3);
  }
};

// Climb 22A/69A: Direct Zero-Copy Pipelined BF16 GDN State Commit (overlapped S+k/v/b/g loads + 1-deep prefetch, 0-ULP!)
struct EsimdGdnDeltaCommit4Bf16 {
  uint16_t* S_all; const float* qkv_norm_m; const float* beta_m; const float* g_m; int n_keep;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int vh = id >> 5;
    if (vh >= 32 || n_keep <= 0) return;
    int kh = vh >> 1; int j0 = cb * 4;
    uint16_t* Sp = S_all + (size_t)vh * 16384u;
    constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 0) * 128u), s_props);
    simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 2) * 128u), s_props);
    simd<uint64_t, 64> rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_norm_m + 2048u + kh * 128u), q_props);
    simd<float, 4> vv_cur     = block_load<float, 4>(qkv_norm_m + 4096u + vh * 128u + j0, q_props);
    float beta_cur = beta_m[vh];
    float g_cur    = g_m[vh];
    simd<float, 128> S0, S1, S2, S3;
    unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
    for (int m = 0; m < n_keep; ++m) {
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv   = vv_cur;
      float beta_h = beta_cur, g_h = g_cur;
      if (m + 1 < n_keep) {
        const float* qkv_n = qkv_norm_m + (size_t)(m + 1) * 8192u;
        rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur   = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        beta_cur = beta_m[(size_t)(m + 1) * 32u + vh];
        g_cur    = g_m[(size_t)(m + 1) * 32u + vh];
      }
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
    }
    store_s4_bf16(Sp, j0, S0, S1, S2, S3);
  }
};

struct EsimdGdnDeltaCommitMblk4Bf16 {
  uint16_t* S_slots; const float* qkv_norm_m; const float* beta_m; const float* g_m;
  const int* slot_arr; const int* nacc_arr; int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int rem = id >> 5; int vh = rem & 31; int ci = rem >> 5;
    if (ci >= C) return;
    int na = nacc_arr[ci];
    if (na <= 0) return;
    int kh = vh >> 1; int j0 = cb * 4; int sl = slot_arr[ci];
    uint16_t* Sp = S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    constexpr auto s_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<uint64_t, 64> raw01 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 0) * 128u), s_props);
    simd<uint64_t, 64> raw23 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(Sp + (size_t)(j0 + 2) * 128u), s_props);
    int m0 = ci * B;
    const float* qkv0 = qkv_norm_m + (size_t)m0 * 8192u;
    simd<uint64_t, 64> rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv0 + 2048u + kh * 128u), q_props);
    simd<float, 4> vv_cur     = block_load<float, 4>(qkv0 + 4096u + vh * 128u + j0, q_props);
    float beta_cur = beta_m[(size_t)m0 * 32u + vh];
    float g_cur    = g_m[(size_t)m0 * 32u + vh];
    simd<float, 128> S0, S1, S2, S3;
    unpack_s4_bf16(raw01, raw23, S0, S1, S2, S3);
    for (int t = 0; t < na; ++t) {
      int m = m0 + t;
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv   = vv_cur;
      float beta_h = beta_cur, g_h = g_cur;
      if (t + 1 < na) {
        const float* qkv_n = qkv_norm_m + (size_t)(m + 1) * 8192u;
        rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur   = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        beta_cur = beta_m[(size_t)(m + 1) * 32u + vh];
        g_cur    = g_m[(size_t)(m + 1) * 32u + vh];
      }
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      S0 = S0 * g_h + kv * ((float(vv[0]) - p0 * g_h) * beta_h);
      S1 = S1 * g_h + kv * ((float(vv[1]) - p1 * g_h) * beta_h);
      S2 = S2 * g_h + kv * ((float(vv[2]) - p2 * g_h) * beta_h);
      S3 = S3 * g_h + kv * ((float(vv[3]) - p3 * g_h) * beta_h);
    }
    store_s4_bf16(Sp, j0, S0, S1, S2, S3);
  }
};

// Climb 11B/65A: Write-through BF16 GDN DeltaNet for Batched Short-Prompt Prefill (pos==0 -> zero S in regs, ZERO 240 MiB read + pipelined q/k/v/b/g!)
struct EsimdGdnDeltaMblk4FastBf16Wr {
  const float* qkv_norm_m; const float* beta_m; const float* g_m;
  uint16_t* S_slots; float* out_raw_m; const int* slot_arr; const int* len_arr; int C, B;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31; int rem = id >> 5; int vh = rem & 31; int ci = rem >> 5;
    if (ci >= C) return;
    int pk = len_arr[ci];
    int m0 = (B > 0) ? (ci * B) : (pk >> 16);
    int L  = (B > 0) ? pk : (pk & 0xFFFF);
    if (L <= 0) return;
    int kh = vh >> 1; int j0 = cb * 4; int sl = slot_arr[ci];
    uint16_t* Sp = S_slots + ((size_t)sl * 32u + (size_t)vh) * 16384u;
    simd<float, 128> S0 = 0.0f, S1 = 0.0f, S2 = 0.0f, S3 = 0.0f;
    constexpr auto q_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    const float* qkv0 = qkv_norm_m + (size_t)m0 * 8192u;
    simd<uint64_t, 64> rq_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv0 + kh * 128u), q_props);
    simd<uint64_t, 64> rk_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv0 + 2048u + kh * 128u), q_props);
    simd<float, 4> vv_cur     = block_load<float, 4>(qkv0 + 4096u + vh * 128u + j0, q_props);
    float beta_cur = beta_m[(size_t)m0 * 32u + vh];
    float g_cur    = g_m[(size_t)m0 * 32u + vh];
    for (int t = 0; t < L; ++t) {
      int m = m0 + t;
      simd<float, 128> qv = rq_cur.bit_cast_view<float>().read();
      simd<float, 128> kv = rk_cur.bit_cast_view<float>().read();
      simd<float, 4> vv   = vv_cur;
      float beta_h = beta_cur, g_h = g_cur;
      if (t + 1 < L) {
        const float* qkv_n = qkv_norm_m + (size_t)(m + 1) * 8192u;
        rq_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + kh * 128u), q_props);
        rk_cur   = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(qkv_n + 2048u + kh * 128u), q_props);
        vv_cur   = block_load<float, 4>(qkv_n + 4096u + vh * 128u + j0, q_props);
        beta_cur = beta_m[(size_t)(m + 1) * 32u + vh];
        g_cur    = g_m[(size_t)(m + 1) * 32u + vh];
      }
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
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

// Climb 18: Q8_G128 W8A16 16x16 GR Up-Mix (2x less G.up DRAM than 8x16, 0 activation quant error + 2D-LSC normed!)
struct EsimdGrUpMixQ8G128_16x16Batched {
  const int8_t* hc_up_q8;
  const fp16*   hc_up_sc;
  const fp16*   t256_f16;
  const fp16*   normed_f16;
  fp16*         mixed_out;
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 16;
    if (m0 >= M) return;
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > 16) mrows = 16;
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned k_bytes_m1 = 256u * 2u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 16 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int nt_w  = h * 128 + nt;
      int row_w = h * 2048 + d0;
      const int8_t* wp_base = hc_up_q8 + (size_t)nt_w * 16u * 256u;
      const fp16*   sc_base = hc_up_sc + (size_t)nt_w * 2u * 16u;
      simd<float, 16 * 16> acc = 0.0f;
      for (int kg = 0; kg < 2; ++kg) {
        simd<float, 16 * 16> gacc = 0.0f;
        int kt_b = kg << 3;
        for (int s = 0; s < 8; s += 2) {
          int kt = kt_b + s;
          int k0 = kt << 4;
          const int8_t* wp = wp_base + (size_t)kt * 256u;
          simd<fp16, 256> B0 = convert<fp16>(block_load<int8_t, 256>(wp));
          simd<fp16, 256> B1 = convert<fp16>(block_load<int8_t, 256>(wp + 256u));
          {
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0);
            auto c = gacc.template select<128, 1>(0);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
          }
          if (mrows > 8) {
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t256_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + 8);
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
      simd<uint16_t, 128> nf0 = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
      simd<uint16_t, 128> nf1;
      if (mrows > 8) nf1 = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false>(N16, 16383u, m_rows_m1, 16383u, row_w, m0 + 8);
      int m0_end = (mrows < 8) ? mrows : 8;
      for (int m = 0; m < m0_end; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(nf0.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
      for (int m = 8; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(nf1.template select<16, 1>((m - 8) * 16).template bit_cast_view<fp16>().read());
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
      const int8_t* W_i8, const float* W_sc,
      const int8_t* X_i8, const float* X_sc,
      float* Y, int M, int K_dim, int N_dim, int P_split,
      int nt, int pid) {
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    int mrows = M; if (mrows > RC) mrows = RC;
    {
      const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W_i8) + (size_t)nt * (size_t)k32_tot * 64u;
      const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
      const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
      int n0 = nt * 16;
      constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
      constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
      simd<int32_t, RC * 16> gacc = 0;
      int h = (pid * 4) / P_split;
      simd<float, 16> wsc;
      simd<float, (RC == 1) ? 1 : RC * 4> xsc_all;
      bool sc_loaded = false;
      if (k0_s < k0_e) {
        int k_rem = (k0_e - k0_s) >> 5;
        auto load_a = [&](int k0_pos) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
          simd<uint32_t, (RC == 1) ? 8 : 64> av;
          if constexpr (RC == 1) av = block_load<uint32_t, 8>(X32 + (k0_pos >> 2), x_props);
          else av = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, 0);
          return av;
        };
        auto dpas_step = [&](simd<uint64_t, 64>& bw, simd<uint32_t, (RC == 1) ? 8 : 64>& aw) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
          simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
          if constexpr (RC == 1) {
            gacc = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
          } else {
            simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
            gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, B, A.template select<RC * 32, 1>(0).read());
          }
        };
        if (k_rem >= 4 && (k_rem & 3) == 0) {
          // Climb 76: 4-deep rotating-register W_i8 prefetch (2048B in flight/thr, zero MOVs, hoisted scales, 0-ULP!)
          int k_idx = k0_s >> 5;
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props);
          simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props);
          simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props);
          simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props);
          auto aw0 = load_a(k0_s);
          int k0_lim = k0_e - 128;
          for (int k0 = k0_s; k0 < k0_lim; k0 += 128) {
            int ki = k0 >> 5;
            auto aw1 = load_a(k0 + 32);
            dpas_step(bw0, aw0);
            bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props);
            aw0 = load_a(k0 + 64);
            dpas_step(bw1, aw1);
            bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props);
            aw1 = load_a(k0 + 96);
            dpas_step(bw2, aw0);
            bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props);
            aw0 = load_a(k0 + 128);
            dpas_step(bw3, aw1);
            bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props);
          }
          wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
          if constexpr (RC > 1) xsc_all = block_load<float, RC * 4>(X_sc, x_props);
          sc_loaded = true;
          auto aw1 = load_a(k0_lim + 32);
          dpas_step(bw0, aw0);
          aw0 = load_a(k0_lim + 64);
          dpas_step(bw1, aw1);
          aw1 = load_a(k0_lim + 96);
          dpas_step(bw2, aw0);
          dpas_step(bw3, aw1);
        } else {
          for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
            simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props);
            auto aw0 = load_a(k0);
            dpas_step(bw0, aw0);
          }
        }
      }
      if (!sc_loaded) {
        wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
        if constexpr (RC > 1) xsc_all = block_load<float, RC * 4>(X_sc, x_props);
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      if constexpr (RC == 1) {
        float xs = X_sc[(size_t)h];
        block_store<float, 16>(Ydst + n0, convert<float>(gacc) * (wsc * xs));
      } else {
        for (int m = 0; m < mrows; ++m) {
          float xs = xsc_all[m * 4 + h];
          block_store<float, 16>(Ydst + (size_t)m * N_dim + n0,
                                 convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
        }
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
    // Climb 72: Single hoisted is_inj path (eliminates 2x duplicate FP16 loops -> shrinks 46.4KB -> ~31KB L1-I resident, 0-ULP!)
    if (nt >= n_tiles_w) {
      const int k32_tot = K_dim >> 5;
      const int k0_s = ((k32_tot * pid) / P_split) << 5;
      const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
      const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
      const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
      const unsigned m_rows_m1 = (unsigned)(M - 1);
      int mrows = M; if (mrows > 8) mrows = 8;
      simd<float, 8 * 16> acc = 0.0f;
      if (k0_s < k0_e) {
        int kx0 = k0_s >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0 + 8, 0);
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint32_t, 128> b0_n, b1_n;
          if (k0 + 32 < k0_e) {
            int kxn = (k0 + 32) >> 1;
            b0_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn,     0);
            b1_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn + 8, 0);
          }
          simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
          simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, 0);
          acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, B0, A01.template select<128, 1>(0).read());
          acc = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, B1, A01.template select<128, 1>(128).read());
          b0 = b0_n; b1 = b1_n;
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)m * 4u, acc.template select<4, 1>(m * 16));
      return;
    }
    if (M == 1)      run_rc<1>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
    else if (M <= 4) run_rc<4>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
    else             run_rc<8>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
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
      if (k0_s < k0_e) {
        int kx0 = k0_s >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0 + 8, 0);
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint32_t, 128> b0_n, b1_n;
          if (k0 + 32 < k0_e) {
            int kxn = (k0 + 32) >> 1;
            b0_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn,     0);
            b1_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn + 8, 0);
          }
          simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
          simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
          simd<fp16, 256> A0 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0);
          simd<fp16, 256> A1;
          if (mrows > 8)
            A1 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0 + 8);
          {
            auto c = acc.template select<128, 1>(0);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A0.template select<128, 1>(128).read());
          }
          if (mrows > 8) {
            auto c = acc.template select<128, 1>(128);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A1.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1.template select<128, 1>(128).read());
          }
          b0 = b0_n; b1 = b1_n;
        }
      }
      float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
      for (int m = 0; m < mrows; ++m)
        block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
    } else {
      const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W_i8) + (size_t)nt * (size_t)k32_tot * 64u;
      const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
      const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
      int n0 = nt * 16;
      constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
      constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
      simd<int32_t, 16 * 16> gacc = 0;
      int h = (pid * 4) / P_split;
      simd<float, 16> wsc;
      simd<float, 64> xsc_all;
      bool sc_loaded = false;
      if (k0_s < k0_e) {
        int k_rem = (k0_e - k0_s) >> 5;
        auto load_a16 = [&](int k0_pos) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
          return exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0);
        };
        auto dpas_step16 = [&](simd<uint64_t, 64>& bw, simd<uint32_t, 128>& aw) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
          simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
          simd<int8_t, 512> A01 = aw.template bit_cast_view<int8_t>().read();
          {
            auto c = gacc.template select<128, 1>(0);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
          }
          if (mrows > 8) {
            auto c = gacc.template select<128, 1>(128);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
          }
        };
        if (k_rem >= 4 && (k_rem & 3) == 0) {
          // Climb 76: 4-deep rotating-register W_i8 prefetch (2048B in flight/thr, zero MOVs, hoisted scales, 0-ULP!)
          int k_idx = k0_s >> 5;
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props);
          simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props);
          simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props);
          simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props);
          simd<uint32_t, 128> aw0 = load_a16(k0_s);
          int k0_lim = k0_e - 128;
          for (int k0 = k0_s; k0 < k0_lim; k0 += 128) {
            int ki = k0 >> 5;
            simd<uint32_t, 128> aw1 = load_a16(k0 + 32);
            dpas_step16(bw0, aw0);
            bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props);
            aw0 = load_a16(k0 + 64);
            dpas_step16(bw1, aw1);
            bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props);
            aw1 = load_a16(k0 + 96);
            dpas_step16(bw2, aw0);
            bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props);
            aw0 = load_a16(k0 + 128);
            dpas_step16(bw3, aw1);
            bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props);
          }
          wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
          xsc_all = block_load<float, 64>(X_sc + (size_t)m0 * 4u, x_props);
          sc_loaded = true;
          simd<uint32_t, 128> aw1 = load_a16(k0_lim + 32);
          dpas_step16(bw0, aw0);
          aw0 = load_a16(k0_lim + 64);
          dpas_step16(bw1, aw1);
          aw1 = load_a16(k0_lim + 96);
          dpas_step16(bw2, aw0);
          dpas_step16(bw3, aw1);
        } else {
          for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
            simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props);
            simd<uint32_t, 128> aw0 = load_a16(k0);
            dpas_step16(bw0, aw0);
          }
        }
      }
      if (!sc_loaded) {
        wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
        xsc_all = block_load<float, 64>(X_sc + (size_t)m0 * 4u, x_props);
      }
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      for (int m = 0; m < mrows; ++m) {
        float xs = xsc_all[m * 4 + h];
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

  template <cache_hint WL2>
  static ESIMD_INLINE void run_i8_loop(
      const uint32_t* W32, const uint32_t* X32,
      unsigned k_bytes_m1, unsigned n_rows_m1, unsigned m_rows_m1,
      int k0_s, int k0_e, int n0, int m0, int mrows,
      simd<int32_t, 32 * 16>& gacc) {
    (void)n_rows_m1;
    if (k0_s < k0_e) {
      const size_t k32_tot = (size_t)(k_bytes_m1 + 1u) >> 5;
      const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W32) + (size_t)(n0 >> 4) * k32_tot * 64u;
      constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
      auto dpas_step32_pp = [&](simd<uint64_t, 64>& bw, simd<uint32_t, 128>& aw01, int k0_pos, int k0_nxt, bool load_nxt) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<uint32_t, 128> aw23;
        if (mrows > 16)
          aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0 + 16);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        {
          simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
          { auto c = gacc.template select<128, 1>(0); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read()); }
          if (mrows > 8) { auto c = gacc.template select<128, 1>(128); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read()); }
        }
        if (load_nxt)
          aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_nxt >> 2, m0);
        if (mrows > 16) {
          simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read();
          { auto c = gacc.template select<128, 1>(256); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(0).read()); }
          if (mrows > 24) { auto c = gacc.template select<128, 1>(384); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(256).read()); }
        }
      };
      int k_rem = (k0_e - k0_s) >> 5;
      if (k_rem >= 4 && (k_rem & 3) == 0) {
        // Climb 77: 4-deep rotating-register W_i8 prefetch (2048B in flight/thr) + zero-extra-GRF aw01/aw23 ping-pong (0-ULP!)
        int k_idx = k0_s >> 5;
        simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props);
        simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props);
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0);
        int k0_lim = k0_e - 128;
        for (int k0 = k0_s; k0 < k0_lim; k0 += 128) {
          int ki = k0 >> 5;
          dpas_step32_pp(bw0, aw01, k0,      k0 + 32,  true); bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props);
          dpas_step32_pp(bw1, aw01, k0 + 32, k0 + 64,  true); bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props);
          dpas_step32_pp(bw2, aw01, k0 + 64, k0 + 96,  true); bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props);
          dpas_step32_pp(bw3, aw01, k0 + 96, k0 + 128, true); bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props);
        }
        dpas_step32_pp(bw0, aw01, k0_lim,      k0_lim + 32, true);
        dpas_step32_pp(bw1, aw01, k0_lim + 32, k0_lim + 64, true);
        dpas_step32_pp(bw2, aw01, k0_lim + 64, k0_lim + 96, true);
        dpas_step32_pp(bw3, aw01, k0_lim + 96, 0,           false);
      } else {
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0);
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props);
          dpas_step32_pp(bw0, aw01, k0, k0 + 32, (k0 + 32) < k0_e);
        }
      }
    }
  }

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
      if (k0_s < k0_e) {
        int kx0 = k0_s >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0,     0);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0 + 8, 0);
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint32_t, 128> b0_n, b1_n;
          if (k0 + 32 < k0_e) {
            int kxn = (k0 + 32) >> 1;
            b0_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn,     0);
            b1_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::uncached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn + 8, 0);
          }
          simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
          simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
          for (int rb = 0; rb < 4; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0, m0 + rbase);
            auto c = acc.template select<128, 1>(rbase * 16);
            simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A01.template select<128, 1>(0).read());
            c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A01.template select<128, 1>(128).read());
          }
          b0 = b0_n; b1 = b1_n;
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
      if (m_blks == 1) run_i8_loop<cache_hint::uncached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc);
      else             run_i8_loop<cache_hint::cached>  (W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc);
      int h = (pid * 4) / P_split;
      constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
      simd<float, 16> wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0);
      simd<float, 64> xsc01 = block_load<float, 64>(X_sc + (size_t)m0 * 4u, x_props);
      simd<float, 64> xsc23;
      if (mrows > 16) xsc23 = block_load<float, 64>(X_sc + (size_t)(m0 + 16) * 4u, x_props);
      float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
      int mr01 = (mrows < 16) ? mrows : 16;
      for (int m = 0; m < mr01; ++m) {
        float xs = xsc01[m * 4 + h];
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                               convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
      }
      for (int m = 16; m < mrows; ++m) {
        float xs = xsc23[(m - 16) * 4 + h];
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                               convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
      }
    }
  }
};

// 12b. Hardware-2D Native INT8xINT8 GR Up-Mix (preloads t256_i8 ONCE, 2x less DRAM & DPAS, + Climb 20 optional blk_am!)
struct EsimdGrUpMixInt82D8x16Batched {
  const int8_t* hc_up_i8;   // [8192, 256] plain row-major int8_t
  const float*  hc_up_sc;   // [8192] fp32 per-row scale
  const int8_t* t256_i8;    // [M, 256] int8_t (pre-quantized by EsimdReduceSiluI8Inj!)
  const float*  t256_xsc;   // [M] fp32
  const fp16*   normed_f16; // [M, 8192] fp16
  fp16*         mixed_out;  // [M, 2048] fp16
  float*        blk_am;     // [M, 128] optional per-16-elem tile amax (nullable!)
  int M;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, fp16* mixed_out, float* blk_am, int M, int nt, int m0) {
    int d0 = nt * 16;
    int mrows = M - m0; if (mrows > RC) mrows = RC;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    simd<int8_t, RC * 32> aq[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if constexpr (RC == 1) {
        simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * 64u + (size_t)(s * 8), properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
        aq[s] = aw.template bit_cast_view<int8_t>().read();
      } else {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0);
        simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
        aq[s] = A.template select<RC * 32, 1>(0).read();
      }
    }
    simd<float, RC> xsc = 0.0f;
    for (int m = 0; m < mrows; ++m) xsc[m] = t256_xsc[m0 + m];

    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(hc_up_i8);
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    simd<float, RC * 16> out_sum = 0.0f;
    simd<uint64_t, 64> bw_cur = block_load<uint64_t, 64>(W64 + (size_t)nt * 8u * 64u, w_props);
    for (int h = 0; h < 4; ++h) {
      int row_w = h * 2048 + d0;
      const uint64_t* wh64 = W64 + (size_t)(h * 128 + nt) * 8u * 64u;
      simd<int32_t, RC * 16> gacc = 0;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        simd<uint64_t, 64> bw_nxt;
        if (s + 1 < 8)
          bw_nxt = block_load<uint64_t, 64>(wh64 + (size_t)(s + 1) * 64u, w_props);
        else if (h + 1 < 4)
          bw_nxt = block_load<uint64_t, 64>(W64 + (size_t)((h + 1) * 128 + nt) * 8u * 64u, w_props);
        gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw_cur.template bit_cast_view<int8_t>().read(), aq[s]);
        bw_cur = bw_nxt;
      }
      simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
      if constexpr (RC == 1) {
        simd<float, 16> v = convert<float>(gacc) * (wsc * float(xsc[0]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)m0 * 8192u + (size_t)row_w, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>}));
        out_sum = out_sum + sig * nf;
      } else {
        simd<uint16_t, 128> nf_all = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
        for (int m = 0; m < mrows; ++m) {
          simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
          simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
          simd<float, 16> nf = convert<float>(nf_all.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
          auto os = out_sum.template select<16, 1>(m * 16);
          os = simd<float, 16>(os) + sig * nf;
        }
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<fp16, 16> vh = convert<fp16>(out_sum.template select<16, 1>(m * 16) * 0.25f);
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, vh);
      if (blk_am) blk_am[(size_t)(m0 + m) * 128u + nt] = hmax<float>(abs(convert<float>(vh)));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int mrows = M - m0;
    if (mrows == 1)      run_rc<1>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0);
    else if (mrows <= 4) run_rc<4>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0);
    else                 run_rc<8>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0);
  }
};

// 12b-1. Climb 17A/20: MB=16 Hardware-2D Native INT8xINT8 GR Up-Mix (+ optional blk_am for 1-pass quant!)
struct EsimdGrUpMixInt82D16x16Batched {
  const int8_t* hc_up_i8;
  const float*  hc_up_sc;
  const int8_t* t256_i8;
  const float*  t256_xsc;
  const fp16*   normed_f16;
  fp16*         mixed_out;
  float*        blk_am;
  int M;

  template <cache_hint WL2>
  static ESIMD_INLINE void run_body(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, fp16* mixed_out, float* blk_am,
      int M, int nt, int m0, int mrows) {
    int d0 = nt * 16;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    simd<float, 16> xsc = 0.0f;
    for (int m = 0; m < mrows; ++m) xsc[m] = t256_xsc[m0 + m];

    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(hc_up_i8);
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
    simd<float, 16 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      int row_w = h * 2048 + d0;
      const uint64_t* wh64 = W64 + (size_t)(h * 128 + nt) * 8u * 64u;
      simd<int32_t, 16 * 16> gacc = 0;
      simd<uint64_t, 64> bw_cur = block_load<uint64_t, 64>(wh64, w_props);
      for (int s = 0; s < 8; ++s) {
        simd<uint64_t, 64> bw_nxt;
        if (s + 1 < 8)
          bw_nxt = block_load<uint64_t, 64>(wh64 + (size_t)(s + 1) * 64u, w_props);
        simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0);
        simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
        {
          auto c = gacc.template select<128, 1>(0);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
        }
        if (mrows > 8) {
          auto c = gacc.template select<128, 1>(128);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
        }
        bw_cur = bw_nxt;
      }
      simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
      simd<uint16_t, 256> nf_all = exp_esimd::lsc_load_2d<uint16_t, 16, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(nf_all.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<fp16, 16> vh = convert<fp16>(out_sum.template select<16, 1>(m * 16) * 0.25f);
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, vh);
      if (blk_am) blk_am[(size_t)(m0 + m) * 128u + nt] = hmax<float>(abs(convert<float>(vh)));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 16;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;
    if (M <= 16) run_body<cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0, mrows);
    else         run_body<cache_hint::cached>  (hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0, mrows);
  }
};

// 12b-2. Climb 13B/17A/20: MB=32 Hardware-2D Native INT8xINT8 GR Up-Mix (+ optional blk_am!)
struct EsimdGrUpMixInt82D32x16Batched {
  const int8_t* hc_up_i8;
  const float*  hc_up_sc;
  const int8_t* t256_i8;
  const float*  t256_xsc;
  const fp16*   normed_f16;
  fp16*         mixed_out;
  float*        blk_am;
  int M;

  template <cache_hint WL2>
  static ESIMD_INLINE void run_body(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, fp16* mixed_out, float* blk_am,
      int M, int nt, int m0, int mrows) {
    int d0 = nt * 16;
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned m_rows_m1 = (unsigned)(M - 1);

    simd<float, 32> xsc = 0.0f;
    for (int m = 0; m < mrows; ++m) xsc[m] = t256_xsc[m0 + m];

    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(hc_up_i8);
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
    simd<float, 32 * 16> out_sum = 0.0f;
    simd<uint64_t, 64> bw_cur = block_load<uint64_t, 64>(W64 + (size_t)nt * 8u * 64u, w_props);
    for (int h = 0; h < 4; ++h) {
      int row_w = h * 2048 + d0;
      const uint64_t* wh64 = W64 + (size_t)(h * 128 + nt) * 8u * 64u;
      simd<int32_t, 32 * 16> gacc = 0;
      for (int s = 0; s < 8; ++s) {
        simd<uint64_t, 64> bw_nxt;
        if (s + 1 < 8)
          bw_nxt = block_load<uint64_t, 64>(wh64 + (size_t)(s + 1) * 64u, w_props);
        else if (h + 1 < 4)
          bw_nxt = block_load<uint64_t, 64>(W64 + (size_t)((h + 1) * 128 + nt) * 8u * 64u, w_props);
        simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0 + rbase);
          auto c = gacc.template select<128, 1>(rbase * 16);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
        }
        bw_cur = bw_nxt;
      }
      simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<uint16_t, 128> nfb = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0 + rbase);
        int rend = mrows - rbase; if (rend > 8) rend = 8;
        for (int r = 0; r < rend; ++r) {
          int m = rbase + r;
          simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
          simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
          simd<float, 16> nf = convert<float>(nfb.template select<16, 1>(r * 16).template bit_cast_view<fp16>().read());
          auto os = out_sum.template select<16, 1>(m * 16);
          os = simd<float, 16>(os) + sig * nf;
        }
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<fp16, 16> vh = convert<fp16>(out_sum.template select<16, 1>(m * 16) * 0.25f);
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2048u + d0, vh);
      if (blk_am) blk_am[(size_t)(m0 + m) * 128u + nt] = hmax<float>(abs(convert<float>(vh)));
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int mb = id >> 7;
    int m0 = mb * 32;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    if (M <= 32) run_body<cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0, mrows);
    else         run_body<cache_hint::cached>  (hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, mixed_out, blk_am, M, nt, m0, mrows);
  }
};

// 12b-3. Climb 42: 4-Stream Split Native INT8xINT8 GR Up-Mix (512 threads @ M=8/16/24/32 = 2x..4x occupancy, 1x hc_up DRAM @ M=24/32!)
//        Grid: 4 * 128 * ceil(M / 8) = 512 threads @ M<=8! Writes [M, 4, 2048] FP32 to d_part_dense (256KB..1MB, L2-hot!).
struct EsimdGrUpMixInt82D8x16Split4 {
  const int8_t* hc_up_i8;
  const float*  hc_up_sc;
  const int8_t* t256_i8;
  const float*  t256_xsc;
  const fp16*   normed_f16;
  float*        part_out;   // [M, 4, 2048] FP32
  int M;

  template <int RC, cache_hint WL2>
  static ESIMD_INLINE void run_rc(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, float* part_out,
      int M, int h, int nt, int m0) {
    const int d0 = nt * 16;
    const int row_w = h * 2048 + d0;
    int mrows = M - m0; if (mrows > RC) mrows = RC;
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(hc_up_i8);
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    const uint64_t* wh64 = W64 + (size_t)(h * 128 + nt) * 8u * 64u;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};

    // Climb 62C: 4-deep weight prefetch (2 KB in flight at cycle 0 while loading t256_i8 from L1/L2, 81x/rnd, 0-ULP!)
    simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(wh64 + 0u * 64u, w_props);
    simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(wh64 + 1u * 64u, w_props);
    simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(wh64 + 2u * 64u, w_props);
    simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(wh64 + 3u * 64u, w_props);

    simd<int8_t, RC * 32> aq[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if constexpr (RC == 1) {
        simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * 64u + (size_t)(s * 8), properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
        aq[s] = aw.template bit_cast_view<int8_t>().read();
      } else {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0);
        simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
        aq[s] = A.template select<RC * 32, 1>(0).read();
      }
    }

    simd<int32_t, RC * 16> gacc = 0;
    gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw0.template bit_cast_view<int8_t>().read(), aq[0]);
    bw0 = block_load<uint64_t, 64>(wh64 + 4u * 64u, w_props);
    gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw1.template bit_cast_view<int8_t>().read(), aq[1]);
    bw1 = block_load<uint64_t, 64>(wh64 + 5u * 64u, w_props);
    gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw2.template bit_cast_view<int8_t>().read(), aq[2]);
    bw2 = block_load<uint64_t, 64>(wh64 + 6u * 64u, w_props);
    gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw3.template bit_cast_view<int8_t>().read(), aq[3]);
    bw3 = block_load<uint64_t, 64>(wh64 + 7u * 64u, w_props);
    simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
    gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw0.template bit_cast_view<int8_t>().read(), aq[4]);
    gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw1.template bit_cast_view<int8_t>().read(), aq[5]);
    if constexpr (RC == 1) {
      float xs = t256_xsc[m0];
      simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)m0 * 8192u + (size_t)row_w, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>}));
      gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw2.template bit_cast_view<int8_t>().read(), aq[6]);
      gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw3.template bit_cast_view<int8_t>().read(), aq[7]);
      simd<float, 16> v = convert<float>(gacc) * (wsc * xs);
      simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      block_store<float, 16>(part_out + ((size_t)m0 * 4u + (size_t)h) * 2048u + (size_t)d0, sig * nf);
    } else {
      simd<uint16_t, 128> nf_all = exp_esimd::lsc_load_2d<uint16_t, 16, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
      simd<float, RC> xsc = block_load<float, RC>(t256_xsc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
      gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw2.template bit_cast_view<int8_t>().read(), aq[6]);
      gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, bw3.template bit_cast_view<int8_t>().read(), aq[7]);
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(nf_all.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
        block_store<float, 16>(part_out + ((size_t)(m0 + m) * 4u + (size_t)h) * 2048u + (size_t)d0, sig * nf);
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int h  = (id >> 7) & 3;
    int mb = id >> 9;
    int m0 = mb * 8;
    if (m0 >= M) return;
    int mrows = M - m0;
    // Climb 72: Single uncached instantiation (only called for M<=8 -> shrinks 51.3KB -> ~25KB L1-I resident, 0-ULP!)
    if (mrows == 1)      run_rc<1, cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, part_out, M, h, nt, m0);
    else if (mrows <= 4) run_rc<4, cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, part_out, M, h, nt, m0);
    else                 run_rc<8, cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, part_out, M, h, nt, m0);
  }
};

// 12b-4. Climb 42: MB=16 4-Stream Split Native INT8xINT8 GR Up-Mix (512 threads @ M=16, 1x hc_up DRAM!)
struct EsimdGrUpMixInt82D16x16Split4 {
  const int8_t* hc_up_i8;
  const float*  hc_up_sc;
  const int8_t* t256_i8;
  const float*  t256_xsc;
  const fp16*   normed_f16;
  float*        part_out;
  int M;

  static ESIMD_INLINE void dpas_step16(
      simd<int32_t, 16 * 16>& gacc, simd<uint64_t, 64>& bw,
      const uint32_t* X32, unsigned m_rows_m1, int s, int m0, int mrows) {
    simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
    simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0);
    simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
    { auto c = gacc.template select<128, 1>(0); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read()); }
    if (mrows > 8) {
      auto c = gacc.template select<128, 1>(128);
      c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
    }
  }

  template <cache_hint WL2>
  static ESIMD_INLINE void run_body(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, float* part_out,
      int M, int h, int nt, int m0, int mrows) {
    const int d0 = nt * 16;
    const int row_w = h * 2048 + d0;
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(hc_up_i8);
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    const uint64_t* wh64 = W64 + (size_t)(h * 128 + nt) * 8u * 64u;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};

    // Climb 62C: 4-deep weight prefetch (2 KB in flight at cycle 0, 81x/rnd, 0-ULP!)
    simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(wh64 + 0u * 64u, w_props);
    simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(wh64 + 1u * 64u, w_props);
    simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(wh64 + 2u * 64u, w_props);
    simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(wh64 + 3u * 64u, w_props);
    simd<int32_t, 16 * 16> gacc = 0;

    dpas_step16(gacc, bw0, X32, m_rows_m1, 0, m0, mrows); bw0 = block_load<uint64_t, 64>(wh64 + 4u * 64u, w_props);
    dpas_step16(gacc, bw1, X32, m_rows_m1, 1, m0, mrows); bw1 = block_load<uint64_t, 64>(wh64 + 5u * 64u, w_props);
    dpas_step16(gacc, bw2, X32, m_rows_m1, 2, m0, mrows); bw2 = block_load<uint64_t, 64>(wh64 + 6u * 64u, w_props);
    dpas_step16(gacc, bw3, X32, m_rows_m1, 3, m0, mrows); bw3 = block_load<uint64_t, 64>(wh64 + 7u * 64u, w_props);
    simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
    simd<float, 16> xsc = block_load<float, 16>(t256_xsc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    simd<uint16_t, 256> nf_all = exp_esimd::lsc_load_2d<uint16_t, 16, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
    dpas_step16(gacc, bw0, X32, m_rows_m1, 4, m0, mrows);
    dpas_step16(gacc, bw1, X32, m_rows_m1, 5, m0, mrows);
    dpas_step16(gacc, bw2, X32, m_rows_m1, 6, m0, mrows);
    dpas_step16(gacc, bw3, X32, m_rows_m1, 7, m0, mrows);

    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
      simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      simd<float, 16> nf = convert<float>(nf_all.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
      block_store<float, 16>(part_out + ((size_t)(m0 + m) * 4u + (size_t)h) * 2048u + (size_t)d0, sig * nf);
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int h  = (id >> 7) & 3;
    int mb = id >> 9;
    int m0 = mb * 16;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;
    // Climb 72: Single uncached instantiation (only called for M<=16 -> shrinks 34.9KB -> ~18KB L1-I resident, 0-ULP!)
    run_body<cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, part_out, M, h, nt, m0, mrows);
  }
};

// 12b-5. Climb 42: MB=32 4-Stream Split Native INT8xINT8 GR Up-Mix (512 threads @ M=24/32 = 2x occupancy + HALVES hc_up DRAM vs 16x16Batched!)
struct EsimdGrUpMixInt82D32x16Split4 {
  const int8_t* hc_up_i8;
  const float*  hc_up_sc;
  const int8_t* t256_i8;
  const float*  t256_xsc;
  const fp16*   normed_f16;
  float*        part_out;
  int M;

  static ESIMD_INLINE void dpas_step32(
      simd<int32_t, 32 * 16>& gacc, simd<uint64_t, 64>& bw,
      const uint32_t* X32, unsigned m_rows_m1, int s, int m0, int mrows) {
    simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
    simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0);
    simd<uint32_t, 128> aw23;
    if (mrows > 16)
      aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, 255u, m_rows_m1, 255u, s * 8, m0 + 16);
    simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
    { auto c = gacc.template select<128, 1>(0); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read()); }
    if (mrows > 8) {
      auto c = gacc.template select<128, 1>(128);
      c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
    }
    if (mrows > 16) {
      simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read();
      { auto c = gacc.template select<128, 1>(256); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(0).read()); }
      if (mrows > 24) {
        auto c = gacc.template select<128, 1>(384);
        c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(256).read());
      }
    }
  }

  template <cache_hint WL2>
  static ESIMD_INLINE void run_body(
      const int8_t* hc_up_i8, const float* hc_up_sc, const int8_t* t256_i8,
      const float* t256_xsc, const fp16* normed_f16, float* part_out,
      int M, int h, int nt, int m0, int mrows) {
    const int d0 = nt * 16;
    const int row_w = h * 2048 + d0;
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(t256_i8);
    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(hc_up_i8);
    const uint16_t* N16 = reinterpret_cast<const uint16_t*>(normed_f16);
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    const uint64_t* wh64 = W64 + (size_t)(h * 128 + nt) * 8u * 64u;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};

    // Climb 62C: 4-deep weight prefetch + overlapped nf01/nf23 hoisting (81x/rnd, 0-ULP!)
    simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(wh64 + 0u * 64u, w_props);
    simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(wh64 + 1u * 64u, w_props);
    simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(wh64 + 2u * 64u, w_props);
    simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(wh64 + 3u * 64u, w_props);
    simd<int32_t, 32 * 16> gacc = 0;

    dpas_step32(gacc, bw0, X32, m_rows_m1, 0, m0, mrows); bw0 = block_load<uint64_t, 64>(wh64 + 4u * 64u, w_props);
    dpas_step32(gacc, bw1, X32, m_rows_m1, 1, m0, mrows); bw1 = block_load<uint64_t, 64>(wh64 + 5u * 64u, w_props);
    dpas_step32(gacc, bw2, X32, m_rows_m1, 2, m0, mrows); bw2 = block_load<uint64_t, 64>(wh64 + 6u * 64u, w_props);
    dpas_step32(gacc, bw3, X32, m_rows_m1, 3, m0, mrows); bw3 = block_load<uint64_t, 64>(wh64 + 7u * 64u, w_props);
    simd<float, 16> wsc = block_load<float, 16>(hc_up_sc + row_w);
    simd<float, 32> xsc = block_load<float, 32>(t256_xsc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    simd<uint16_t, 256> nf01 = exp_esimd::lsc_load_2d<uint16_t, 16, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0);
    dpas_step32(gacc, bw0, X32, m_rows_m1, 4, m0, mrows);
    dpas_step32(gacc, bw1, X32, m_rows_m1, 5, m0, mrows);
    simd<uint16_t, 256> nf23;
    if (mrows > 16)
      nf23 = exp_esimd::lsc_load_2d<uint16_t, 16, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(N16, 16383u, m_rows_m1, 16383u, row_w, m0 + 16);
    dpas_step32(gacc, bw2, X32, m_rows_m1, 6, m0, mrows);
    dpas_step32(gacc, bw3, X32, m_rows_m1, 7, m0, mrows);
    {
      int n0 = (mrows < 16) ? mrows : 16;
      for (int m = 0; m < n0; ++m) {
        simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(nf01.template select<16, 1>(m * 16).template bit_cast_view<fp16>().read());
        block_store<float, 16>(part_out + ((size_t)(m0 + m) * 4u + (size_t)h) * 2048u + (size_t)d0, sig * nf);
      }
    }
    if (mrows > 16) {
      int n1 = mrows - 16;
      for (int r = 0; r < n1; ++r) {
        int m = 16 + r;
        simd<float, 16> v = convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * float(xsc[m]));
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(nf23.template select<16, 1>(r * 16).template bit_cast_view<fp16>().read());
        block_store<float, 16>(part_out + ((size_t)(m0 + m) * 4u + (size_t)h) * 2048u + (size_t)d0, sig * nf);
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int h  = (id >> 7) & 3;
    int mb = id >> 9;
    int m0 = mb * 32;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    // Climb 72: Single uncached instantiation (M>32 prefill uses EsimdGrUpMixInt82D32x16Split4L2C -> shrinks 59.8KB -> ~29KB L1-I resident!)
    run_body<cache_hint::uncached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, part_out, M, h, nt, m0, mrows);
  }
};

struct EsimdGrUpMixInt82D32x16Split4L2C {
  const int8_t* hc_up_i8;
  const float*  hc_up_sc;
  const int8_t* t256_i8;
  const float*  t256_xsc;
  const fp16*   normed_f16;
  float*        part_out;
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id & 127;
    int h  = (id >> 7) & 3;
    int mb = id >> 9;
    int m0 = mb * 32;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    EsimdGrUpMixInt82D32x16Split4::run_body<cache_hint::cached>(hc_up_i8, hc_up_sc, t256_i8, t256_xsc, normed_f16, part_out, M, h, nt, m0, mrows);
  }
};

// 12c. General Hardware-2D Native INT8xINT8 XMX GEMM (for 100%-Lossless DFlash2 Drafter!)
struct EsimdInt82DGemm8x16 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;

  template <int RC, cache_hint WL2 = cache_hint::uncached>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_i8, const float* W_sc, const int8_t* X_i8, const float* X_sc,
      float* Y, int M, int K_dim, int N_dim, int P_split, int nt, int pid) {
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W_i8) + (size_t)nt * (size_t)k32_tot * 64u;
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;
    int mrows = M; if (mrows > RC) mrows = RC;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
    constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    simd<int32_t, RC * 16> gacc = 0;
    simd<float, RC> xsc_v;
    bool xsc_loaded = false;
    if (k0_s < k0_e) {
      int k_rem = (k0_e - k0_s) >> 5;
      auto load_a = [&](int k0_pos) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<uint32_t, (RC == 1) ? 8 : 64> av;
        if constexpr (RC == 1) av = block_load<uint32_t, 8>(X32 + (k0_pos >> 2), x_props);
        else av = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, 0);
        return av;
      };
      auto dpas_step = [&](simd<uint64_t, 64>& bw, simd<uint32_t, (RC == 1) ? 8 : 64>& aw) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        if constexpr (RC == 1) {
          gacc = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
        } else {
          simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
          gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, B, A.template select<RC * 32, 1>(0).read());
        }
      };
      if (k_rem >= 4 && (k_rem & 3) == 0) {
        // Climb 77: 4-deep rotating-register W_i8 prefetch (2048B in flight/thr, zero MOVs, hoisted xsc, 0-ULP!)
        int k_idx = k0_s >> 5;
        simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props);
        simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props);
        auto aw0 = load_a(k0_s);
        int k0_lim = k0_e - 128;
        for (int k0 = k0_s; k0 < k0_lim; k0 += 128) {
          int ki = k0 >> 5;
          auto aw1 = load_a(k0 + 32);
          dpas_step(bw0, aw0);
          bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props);
          aw0 = load_a(k0 + 64);
          dpas_step(bw1, aw1);
          bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props);
          aw1 = load_a(k0 + 96);
          dpas_step(bw2, aw0);
          bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props);
          aw0 = load_a(k0 + 128);
          dpas_step(bw3, aw1);
          bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props);
        }
        if constexpr (RC > 1) { xsc_v = block_load<float, RC>(X_sc, x_props); xsc_loaded = true; }
        auto aw1 = load_a(k0_lim + 32);
        dpas_step(bw0, aw0);
        aw0 = load_a(k0_lim + 64);
        dpas_step(bw1, aw1);
        aw1 = load_a(k0_lim + 96);
        dpas_step(bw2, aw0);
        dpas_step(bw3, aw1);
      } else {
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props);
          auto aw0 = load_a(k0);
          dpas_step(bw0, aw0);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    if constexpr (RC == 1) {
      float xs = X_sc[0];
      block_store<float, 16>(Ydst + n0, convert<float>(gacc) * (wsc * xs));
    } else {
      if (!xsc_loaded) xsc_v = block_load<float, RC>(X_sc, x_props);
      for (int m = 0; m < mrows; ++m) {
        float xs = xsc_v[m];
        block_store<float, 16>(Ydst + (size_t)m * N_dim + n0,
                               convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
      }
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
  template <cache_hint WL2>
  static ESIMD_INLINE void run_16(
      const int8_t* W_i8, const float* W_sc, const int8_t* X_i8, const float* X_sc,
      float* Y, int M, int K_dim, int N_dim, int P_split, int id) {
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
    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W_i8) + (size_t)nt * (size_t)k32_tot * 64u;
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
    constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};

    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    simd<int32_t, 16 * 16> gacc = 0;
    simd<float, 16> xsc_v;
    bool xsc_loaded = false;
    if (k0_s < k0_e) {
      int k_rem = (k0_e - k0_s) >> 5;
      auto load_a16 = [&](int k0_pos) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        return exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0);
      };
      auto dpas_step16 = [&](simd<uint64_t, 64>& bw, simd<uint32_t, 128>& aw) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        simd<int8_t, 512> A01 = aw.template bit_cast_view<int8_t>().read();
        {
          auto c = gacc.template select<128, 1>(0);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
        }
        if (mrows > 8) {
          auto c = gacc.template select<128, 1>(128);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
        }
      };
      if (k_rem >= 4 && (k_rem & 3) == 0) {
        // Climb 77: 4-deep rotating-register W_i8 prefetch (2048B in flight/thr, zero MOVs, hoisted xsc, 0-ULP!)
        int k_idx = k0_s >> 5;
        simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props);
        simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props);
        simd<uint32_t, 128> aw0 = load_a16(k0_s);
        int k0_lim = k0_e - 128;
        for (int k0 = k0_s; k0 < k0_lim; k0 += 128) {
          int ki = k0 >> 5;
          simd<uint32_t, 128> aw1 = load_a16(k0 + 32);
          dpas_step16(bw0, aw0);
          bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props);
          aw0 = load_a16(k0 + 64);
          dpas_step16(bw1, aw1);
          bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props);
          aw1 = load_a16(k0 + 96);
          dpas_step16(bw2, aw0);
          bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props);
          aw0 = load_a16(k0 + 128);
          dpas_step16(bw3, aw1);
          bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props);
        }
        xsc_v = block_load<float, 16>(X_sc + m0, x_props);
        xsc_loaded = true;
        simd<uint32_t, 128> aw1 = load_a16(k0_lim + 32);
        dpas_step16(bw0, aw0);
        aw0 = load_a16(k0_lim + 64);
        dpas_step16(bw1, aw1);
        aw1 = load_a16(k0_lim + 96);
        dpas_step16(bw2, aw0);
        dpas_step16(bw3, aw1);
      } else {
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props);
          simd<uint32_t, 128> aw0 = load_a16(k0);
          dpas_step16(bw0, aw0);
        }
      }
    }
    if (!xsc_loaded) xsc_v = block_load<float, 16>(X_sc + m0, x_props);
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
    }
  }
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_16<cache_hint::uncached>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, it.get_global_id(0));
  }
};

struct EsimdInt82DGemm32x16 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;

  template <cache_hint WL2>
  static ESIMD_INLINE void run_kloop(
      const uint32_t* W32, const uint32_t* X32,
      unsigned k_bytes_m1, unsigned n_rows_m1, unsigned m_rows_m1,
      int k0_s, int k0_e, int n0, int m0, int mrows,
      simd<int32_t, 32 * 16>& gacc) {
    (void)n_rows_m1;
    if (k0_s < k0_e) {
      const size_t k32_tot = (size_t)(k_bytes_m1 + 1u) >> 5;
      const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W32) + (size_t)(n0 >> 4) * k32_tot * 64u;
      constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
      auto dpas_step32_pp = [&](simd<uint64_t, 64>& bw, simd<uint32_t, 128>& aw01, int k0_pos, int k0_nxt, bool load_nxt) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<uint32_t, 128> aw23;
        if (mrows > 16)
          aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0 + 16);
        simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read();
        {
          simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
          { auto c = gacc.template select<128, 1>(0); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read()); }
          if (mrows > 8) { auto c = gacc.template select<128, 1>(128); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read()); }
        }
        if (load_nxt)
          aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_nxt >> 2, m0);
        if (mrows > 16) {
          simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read();
          { auto c = gacc.template select<128, 1>(256); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(0).read()); }
          if (mrows > 24) { auto c = gacc.template select<128, 1>(384); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(256).read()); }
        }
      };
      int k_rem = (k0_e - k0_s) >> 5;
      if (k_rem >= 4 && (k_rem & 3) == 0) {
        // Climb 77: 4-deep rotating-register W_i8 prefetch (2048B in flight/thr) + zero-extra-GRF aw01/aw23 ping-pong (0-ULP!)
        int k_idx = k0_s >> 5;
        simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props);
        simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props);
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0);
        int k0_lim = k0_e - 128;
        for (int k0 = k0_s; k0 < k0_lim; k0 += 128) {
          int ki = k0 >> 5;
          dpas_step32_pp(bw0, aw01, k0,      k0 + 32,  true); bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props);
          dpas_step32_pp(bw1, aw01, k0 + 32, k0 + 64,  true); bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props);
          dpas_step32_pp(bw2, aw01, k0 + 64, k0 + 96,  true); bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props);
          dpas_step32_pp(bw3, aw01, k0 + 96, k0 + 128, true); bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props);
        }
        dpas_step32_pp(bw0, aw01, k0_lim,      k0_lim + 32, true);
        dpas_step32_pp(bw1, aw01, k0_lim + 32, k0_lim + 64, true);
        dpas_step32_pp(bw2, aw01, k0_lim + 64, k0_lim + 96, true);
        dpas_step32_pp(bw3, aw01, k0_lim + 96, 0,           false);
      } else {
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0);
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props);
          dpas_step32_pp(bw0, aw01, k0, k0 + 32, (k0 + 32) < k0_e);
        }
      }
    }
  }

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
    run_kloop<cache_hint::uncached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc);
    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    simd<float, 32> xsc_v = block_load<float, 32>(X_sc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
    }
  }
};

// 12d. Climb 16: Hardware 2D-LSC Pipelined Group-128 Native INT8xINT8 XMX GEMM!
//      Combines 2D-LSC INT8 speed (~5.3ms@M32) with Group-128 lossless precision (zero activation outlier collapse!)
//      W_i8: [N, K] row-major int8, W_sc: [N/16, K/128, 16] fp16
//      X_i8: [M, K] row-major int8, X_sc: [M, K/128] fp16
struct EsimdInt82DG128Gemm8x16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;

  template <int RC>
  static ESIMD_INLINE void run_rc(
      const int8_t* W_i8, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
      float* Y, int M, int K_dim, int N_dim, int P_split, int nt, int pid) {
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const fp16* sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;
    int mrows = M; if (mrows > RC) mrows = RC;

    simd<float, RC * 16> acc = 0.0f;
    int k0_s = kg0 << 7, k0_e = kg1 << 7;
    if (k0_s < k0_e) {
      simd<uint32_t, 128> bw_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, k0_s >> 2, n0);
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<int32_t, RC * 16> gacc = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int k0 = (kg << 7) + (s << 5);
          simd<uint32_t, 128> bw_nxt;
          if (k0 + 32 < k0_e)
            bw_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, (k0 + 32) >> 2, n0);
          int kx = k0 >> 2;
          simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
          if constexpr (RC == 1) {
            simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + kx);
            gacc = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
          } else {
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, 0);
            simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
            gacc = xmx::dpas<8, RC, int32_t, int32_t, int8_t, int8_t>(gacc, B, A.template select<RC * 32, 1>(0).read());
          }
          bw_cur = bw_nxt;
        }
        simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)m * (size_t)kg_tot + (size_t)kg]);
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m)
      block_store<float, 16>(Ydst + (size_t)m * N_dim + n0, acc.template select<16, 1>(m * 16));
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

struct EsimdInt82DG128Gemm16x16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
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
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const fp16* sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;

    simd<float, 16 * 16> acc = 0.0f;
    int k0_s = kg0 << 7, k0_e = kg1 << 7;
    if (k0_s < k0_e) {
      simd<uint32_t, 128> bw_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, k0_s >> 2, n0);
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<int32_t, 16 * 16> gacc = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int k0 = (kg << 7) + (s << 5);
          simd<uint32_t, 128> bw_nxt;
          if (k0 + 32 < k0_e)
            bw_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, (k0 + 32) >> 2, n0);
          int kx = k0 >> 2;
          simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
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
          bw_cur = bw_nxt;
        }
        simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m)
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
  }
};

struct EsimdInt82DG128Gemm32x16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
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
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const fp16* sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 16;

    simd<float, 32 * 16> acc = 0.0f;
    int k0_s = kg0 << 7, k0_e = kg1 << 7;
    if (k0_s < k0_e) {
      simd<uint32_t, 128> bw_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, k0_s >> 2, n0);
      for (int kg = kg0; kg < kg1; ++kg) {
        simd<int32_t, 32 * 16> gacc = 0;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          int k0 = (kg << 7) + (s << 5);
          simd<uint32_t, 128> bw_nxt;
          if (k0 + 32 < k0_e)
            bw_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, (k0 + 32) >> 2, n0);
          int kx = k0 >> 2;
          simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
          for (int rb = 0; rb < 4; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
            auto c = gacc.template select<128, 1>(rbase * 16);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
          bw_cur = bw_nxt;
        }
        simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
          auto c = acc.template select<16, 1>(m * 16);
          c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m)
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, acc.template select<16, 1>(m * 16));
  }
};

struct EsimdInt82DG128Gemm16x32 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
    int m_blks  = (M + 15) >> 4;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int m0  = mb * 16;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;
    const int kg_tot = K_dim >> 7;
    const int kg0 = (kg_tot * pid) / P_split;
    const int kg1 = (kg_tot * (pid + 1)) / P_split;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
    const fp16* sc0_base = W_sc + (size_t)(nt * 2 + 0) * (size_t)kg_tot * 16u;
    const fp16* sc1_base = W_sc + (size_t)(nt * 2 + 1) * (size_t)kg_tot * 16u;
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);
    int n0 = nt * 32;

    simd<float, 16 * 16> acc0 = 0.0f, acc1 = 0.0f;
    for (int kg = kg0; kg < kg1; ++kg) {
      simd<int32_t, 16 * 16> gacc0 = 0, gacc1 = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        int kx = ((kg << 7) + (s << 5)) >> 2;
        simd<uint32_t, 128> bw0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0);
        simd<uint32_t, 128> bw1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx, n0 + 16);
        simd<int8_t, 512> B0 = bw0.template bit_cast_view<int8_t>().read();
        simd<int8_t, 512> B1 = bw1.template bit_cast_view<int8_t>().read();
        {
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
          simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
          auto c0 = gacc0.template select<128, 1>(0);
          c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
          auto c1 = gacc1.template select<128, 1>(0);
          c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
        }
        if (mrows > 8) {
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + 8);
          simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
          auto c0 = gacc0.template select<128, 1>(128);
          c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
          auto c1 = gacc1.template select<128, 1>(128);
          c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
        }
      }
      simd<float, 16> wsc0 = convert<float>(block_load<fp16, 16>(sc0_base + (size_t)kg * 16u));
      simd<float, 16> wsc1 = convert<float>(block_load<fp16, 16>(sc1_base + (size_t)kg * 16u));
      for (int m = 0; m < mrows; ++m) {
        float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
        auto c0 = acc0.template select<16, 1>(m * 16);
        c0 = simd<float, 16>(c0) + convert<float>(gacc0.template select<16, 1>(m * 16).read()) * (wsc0 * xs);
        auto c1 = acc1.template select<16, 1>(m * 16);
        c1 = simd<float, 16>(c1) + convert<float>(gacc1.template select<16, 1>(m * 16).read()) * (wsc1 * xs);
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,      acc0.template select<16, 1>(m * 16));
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + 16, acc1.template select<16, 1>(m * 16));
    }
  }
};

// Climb 16B: Hardware 2D-LSC Per-Row NT=2 16x32 Native INT8xINT8 XMX GEMM (2x fewer X_i8 loads for DFlash2 & W8A8!)
struct EsimdInt82DGemm16x32 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;

  template <cache_hint WL2>
  static ESIMD_INLINE void run_kloop(
      const uint32_t* W32, const uint32_t* X32,
      unsigned k_bytes_m1, unsigned n_rows_m1, unsigned m_rows_m1,
      int k0_s, int k0_e, int n0, int m0, int mrows,
      simd<int32_t, 16 * 16>& gacc0, simd<int32_t, 16 * 16>& gacc1) {
    (void)n_rows_m1;
    if (k0_s < k0_e) {
      const size_t k32_tot = (size_t)(k_bytes_m1 + 1u) >> 5;
      const uint64_t* w0_64 = reinterpret_cast<const uint64_t*>(W32) + (size_t)(n0 >> 4) * k32_tot * 64u;
      const uint64_t* w1_64 = w0_64 + k32_tot * 64u;
      constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
      auto load_a16 = [&](int k0_pos) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        return exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0);
      };
      auto dpas_step16x32 = [&](simd<uint64_t, 64>& bw0, simd<uint64_t, 64>& bw1, simd<uint32_t, 128>& aw) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<int8_t, 512> B0 = bw0.template bit_cast_view<int8_t>().read();
        simd<int8_t, 512> B1 = bw1.template bit_cast_view<int8_t>().read();
        simd<int8_t, 512> A01 = aw.template bit_cast_view<int8_t>().read();
        {
          simd<int8_t, 256> A = A01.template select<256, 1>(0).read();
          auto c0 = gacc0.template select<128, 1>(0);
          c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
          auto c1 = gacc1.template select<128, 1>(0);
          c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
        }
        if (mrows > 8) {
          simd<int8_t, 256> A = A01.template select<256, 1>(256).read();
          auto c0 = gacc0.template select<128, 1>(128);
          c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
          auto c1 = gacc1.template select<128, 1>(128);
          c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
        }
      };
      int k_rem = (k0_e - k0_s) >> 5;
      if (k_rem >= 2 && (k_rem & 1) == 0) {
        // Climb 77: 2-deep rotating-register W_i8 prefetch (2048B in flight/thr, zero MOVs, pipelined aw01, 80 GRFs, 0-ULP!)
        int k_idx = k0_s >> 5;
        simd<uint64_t, 64> bw0_0 = block_load<uint64_t, 64>(w0_64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw1_0 = block_load<uint64_t, 64>(w1_64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw0_1 = block_load<uint64_t, 64>(w0_64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint64_t, 64> bw1_1 = block_load<uint64_t, 64>(w1_64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint32_t, 128> aw0 = load_a16(k0_s);
        int k0_lim = k0_e - 64;
        for (int k0 = k0_s; k0 < k0_lim; k0 += 64) {
          int ki = k0 >> 5;
          simd<uint32_t, 128> aw1 = load_a16(k0 + 32);
          dpas_step16x32(bw0_0, bw1_0, aw0);
          bw0_0 = block_load<uint64_t, 64>(w0_64 + (size_t)(ki + 2) * 64u, w_props);
          bw1_0 = block_load<uint64_t, 64>(w1_64 + (size_t)(ki + 2) * 64u, w_props);
          aw0 = load_a16(k0 + 64);
          dpas_step16x32(bw0_1, bw1_1, aw1);
          bw0_1 = block_load<uint64_t, 64>(w0_64 + (size_t)(ki + 3) * 64u, w_props);
          bw1_1 = block_load<uint64_t, 64>(w1_64 + (size_t)(ki + 3) * 64u, w_props);
        }
        simd<uint32_t, 128> aw1 = load_a16(k0_lim + 32);
        dpas_step16x32(bw0_0, bw1_0, aw0);
        dpas_step16x32(bw0_1, bw1_1, aw1);
      } else {
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(w0_64 + (size_t)(k0 >> 5) * 64u, w_props);
          simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(w1_64 + (size_t)(k0 >> 5) * 64u, w_props);
          simd<uint32_t, 128> aw0 = load_a16(k0);
          dpas_step16x32(bw0, bw1, aw0);
        }
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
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
    int n0 = nt * 32;

    simd<float, 32> wsc = block_load<float, 32>(W_sc + n0);
    simd<int32_t, 16 * 16> gacc0 = 0, gacc1 = 0;
    run_kloop<cache_hint::uncached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc0, gacc1);
    simd<float, 16> xsc_v = block_load<float, 16>(X_sc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      simd<float, 32> o32;
      o32.template select<16, 1>(0)  = convert<float>(gacc0.template select<16, 1>(m * 16).read());
      o32.template select<16, 1>(16) = convert<float>(gacc1.template select<16, 1>(m * 16).read());
      block_store<float, 32>(Ydst + (size_t)(m0 + m) * N_dim + n0, o32 * (wsc * xs));
    }
  }
};

// Climb 19/27: Pipelined Hardware 2D-LSC Per-Row 32x32 Native INT8xINT8 XMX GEMM (halves W_i8 DRAM at M=32 C8 verify & prefill!)
struct EsimdInt82DGemm32x32 {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;

  template <cache_hint WL2>
  static ESIMD_INLINE void run_kloop(
      const uint32_t* W32, const uint32_t* X32,
      unsigned k_bytes_m1, unsigned n_rows_m1, unsigned m_rows_m1,
      int k0_s, int k0_e, int n0, int m0, int mrows,
      simd<int32_t, 32 * 16>& gacc0, simd<int32_t, 32 * 16>& gacc1) {
    (void)n_rows_m1;
    if (k0_s < k0_e) {
      const size_t k32_tot = (size_t)(k_bytes_m1 + 1u) >> 5;
      const uint64_t* w0_64 = reinterpret_cast<const uint64_t*>(W32) + (size_t)(n0 >> 4) * k32_tot * 64u;
      const uint64_t* w1_64 = w0_64 + k32_tot * 64u;
      constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>};
      auto dpas_step32x32_pp = [&](simd<uint64_t, 64>& bw0, simd<uint64_t, 64>& bw1, simd<uint32_t, 128>& aw01,
                                   int k0_pos, int k0_nxt, bool load_nxt) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
        simd<uint32_t, 128> aw23;
        if (mrows > 16)
          aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0 + 16);
        simd<int8_t, 512> B0 = bw0.template bit_cast_view<int8_t>().read();
        simd<int8_t, 512> B1 = bw1.template bit_cast_view<int8_t>().read();
        {
          simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
          {
            simd<int8_t, 256> A = A01.template select<256, 1>(0).read();
            auto c0 = gacc0.template select<128, 1>(0);
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
            auto c1 = gacc1.template select<128, 1>(0);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
          }
          if (mrows > 8) {
            simd<int8_t, 256> A = A01.template select<256, 1>(256).read();
            auto c0 = gacc0.template select<128, 1>(128);
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
            auto c1 = gacc1.template select<128, 1>(128);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
          }
        }
        if (load_nxt)
          aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_nxt >> 2, m0);
        if (mrows > 16) {
          simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read();
          {
            simd<int8_t, 256> A = A23.template select<256, 1>(0).read();
            auto c0 = gacc0.template select<128, 1>(256);
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
            auto c1 = gacc1.template select<128, 1>(256);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
          }
          if (mrows > 24) {
            simd<int8_t, 256> A = A23.template select<256, 1>(256).read();
            auto c0 = gacc0.template select<128, 1>(384);
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A);
            auto c1 = gacc1.template select<128, 1>(384);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A);
          }
        }
      };
      int k_rem = (k0_e - k0_s) >> 5;
      if (k_rem >= 2 && (k_rem & 1) == 0) {
        // Climb 78: 2-step rotating-register W_i8 prefetch (2048B in flight/thr, ZERO 16-GRF MOVs/iter, aw01/aw23 ping-pong, 112 GRFs, 0-ULP!)
        int k_idx = k0_s >> 5;
        simd<uint64_t, 64> bw0_0 = block_load<uint64_t, 64>(w0_64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw1_0 = block_load<uint64_t, 64>(w1_64 + (size_t)(k_idx + 0) * 64u, w_props);
        simd<uint64_t, 64> bw0_1 = block_load<uint64_t, 64>(w0_64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint64_t, 64> bw1_1 = block_load<uint64_t, 64>(w1_64 + (size_t)(k_idx + 1) * 64u, w_props);
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0);
        int k0_lim = k0_e - 64;
        for (int k0 = k0_s; k0 < k0_lim; k0 += 64) {
          int ki = k0 >> 5;
          dpas_step32x32_pp(bw0_0, bw1_0, aw01, k0,      k0 + 32, true);
          bw0_0 = block_load<uint64_t, 64>(w0_64 + (size_t)(ki + 2) * 64u, w_props);
          bw1_0 = block_load<uint64_t, 64>(w1_64 + (size_t)(ki + 2) * 64u, w_props);
          dpas_step32x32_pp(bw0_1, bw1_1, aw01, k0 + 32, k0 + 64, true);
          bw0_1 = block_load<uint64_t, 64>(w0_64 + (size_t)(ki + 3) * 64u, w_props);
          bw1_1 = block_load<uint64_t, 64>(w1_64 + (size_t)(ki + 3) * 64u, w_props);
        }
        dpas_step32x32_pp(bw0_0, bw1_0, aw01, k0_lim,      k0_lim + 32, true);
        dpas_step32x32_pp(bw0_1, bw1_1, aw01, k0_lim + 32, 0,           false);
      } else {
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0);
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(w0_64 + (size_t)(k0 >> 5) * 64u, w_props);
          simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(w1_64 + (size_t)(k0 >> 5) * 64u, w_props);
          dpas_step32x32_pp(bw0, bw1, aw01, k0, k0 + 32, (k0 + 32) < k0_e);
        }
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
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
    int n0 = nt * 32;

    simd<int32_t, 32 * 16> gacc0 = 0, gacc1 = 0;
    run_kloop<cache_hint::uncached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc0, gacc1);
    simd<float, 32> wsc = block_load<float, 32>(W_sc + n0);
    simd<float, 32> xsc_v = block_load<float, 32>(X_sc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      simd<float, 32> o32;
      o32.template select<16, 1>(0)  = convert<float>(gacc0.template select<16, 1>(m * 16).read());
      o32.template select<16, 1>(16) = convert<float>(gacc1.template select<16, 1>(m * 16).read());
      block_store<float, 32>(Ydst + (size_t)(m0 + m) * N_dim + n0, o32 * (wsc * xs));
    }
  }
};

// Climb 36B: Dedicated L2-Cached (l1st/l3ca) 2D-LSC INT8 GEMMs for DFlash2 (~22MB drafter stays hot in 18MB L2 -> -9.4ms C8, -0.12ms/rnd C1!)
struct EsimdInt82DGemm8x16L2C {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 4;
    int nt  = id % n_tiles;
    int pid = id / n_tiles;
    if (pid >= P_split) return;
    if (M == 1)      EsimdInt82DGemm8x16::run_rc<1, cache_hint::cached>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
    else if (M <= 4) EsimdInt82DGemm8x16::run_rc<4, cache_hint::cached>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
    else             EsimdInt82DGemm8x16::run_rc<8, cache_hint::cached>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, nt, pid);
  }
};
struct EsimdInt82DGemm16x16L2C {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdInt82DGemm16x16::run_16<cache_hint::cached>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, P_split, it.get_global_id(0));
  }
};
struct EsimdInt82DGemm32x16L2C {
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
    EsimdInt82DGemm32x16::run_kloop<cache_hint::cached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc);
    simd<float, 16> wsc = block_load<float, 16>(W_sc + n0);
    simd<float, 32> xsc_v = block_load<float, 32>(X_sc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0,
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs));
    }
  }
};
struct EsimdInt82DGemm16x32L2C {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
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
    int n0 = nt * 32;
    simd<float, 32> wsc = block_load<float, 32>(W_sc + n0);
    simd<int32_t, 16 * 16> gacc0 = 0, gacc1 = 0;
    EsimdInt82DGemm16x32::run_kloop<cache_hint::cached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc0, gacc1);
    simd<float, 16> xsc_v = block_load<float, 16>(X_sc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      simd<float, 32> o32;
      o32.template select<16, 1>(0)  = convert<float>(gacc0.template select<16, 1>(m * 16).read());
      o32.template select<16, 1>(16) = convert<float>(gacc1.template select<16, 1>(m * 16).read());
      block_store<float, 32>(Ydst + (size_t)(m0 + m) * N_dim + n0, o32 * (wsc * xs));
    }
  }
};
struct EsimdInt82DGemm32x32L2C {
  const int8_t* W_i8; const float* W_sc; const int8_t* X_i8; const float* X_sc;
  float* Y; int M, K_dim, N_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = N_dim >> 5;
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
    int n0 = nt * 32;
    simd<int32_t, 32 * 16> gacc0 = 0, gacc1 = 0;
    EsimdInt82DGemm32x32::run_kloop<cache_hint::cached>(W32, X32, k_bytes_m1, n_rows_m1, m_rows_m1, k0_s, k0_e, n0, m0, mrows, gacc0, gacc1);
    simd<float, 32> wsc = block_load<float, 32>(W_sc + n0);
    simd<float, 32> xsc_v = block_load<float, 32>(X_sc + m0, properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>});
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      float xs = xsc_v[m];
      simd<float, 32> o32;
      o32.template select<16, 1>(0)  = convert<float>(gacc0.template select<16, 1>(m * 16).read());
      o32.template select<16, 1>(16) = convert<float>(gacc1.template select<16, 1>(m * 16).read());
      block_store<float, 32>(Ydst + (size_t)(m0 + m) * N_dim + n0, o32 * (wsc * xs));
    }
  }
};

// Climb 17A: FUSED INT8_G128 LM-Head + Pipelined 2D-LSC + hmax Fast-Path Top-3 (1024 threads/M-blk -> feeds k_tk2!)
template <int MB>
ESIMD_INLINE void run_lm_i8g128_topk(
    const int8_t* W_i8, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
    float* cand_val, int32_t* cand_idx, int M, int K_dim, int N_dim, int id) {
  int gid = id & 1023;
  int mb  = id >> 10;
  int m0  = mb * MB;
  if (m0 >= M) return;
  int mrows = M - m0; if (mrows > MB) mrows = MB;
  const int n_tiles = N_dim >> 4;
  const int kg_tot  = K_dim >> 7;
  const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
  const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
  const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
  const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
  const unsigned m_rows_m1  = (unsigned)(M - 1);

  simd<float, MB>   v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
  simd<int32_t, MB> i0 = 0,      i1 = 0,      i2 = 0;

  for (int nt = gid; nt < n_tiles; nt += 1024) {
    int n0 = nt * 16;
    const fp16* sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
    simd<float, MB * 16> acc = 0.0f;
    simd<uint32_t, 128> bw_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, 0, n0);
    for (int kg = 0; kg < kg_tot; ++kg) {
      simd<int32_t, MB * 16> gacc = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        int k0 = (kg << 7) + (s << 5);
        simd<uint32_t, 128> bw_nxt;
        if (k0 + 32 < K_dim)
          bw_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, (k0 + 32) >> 2, n0);
        int kx = k0 >> 2;
        simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
        if constexpr (MB == 8) {
          if (mrows == 1) {
            simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * (K_dim >> 2) + kx);
            auto c = gacc.template select<16, 1>(0);
            c = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(c), B, aw.template bit_cast_view<int8_t>().read());
          } else {
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
            gacc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
          }
        } else {
          for (int rb = 0; rb < MB / 8; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
            auto c = gacc.template select<128, 1>(rbase * 16);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
        }
        bw_cur = bw_nxt;
      }
      simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
      for (int m = 0; m < mrows; ++m) {
        float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
        auto c = acc.template select<16, 1>(m * 16);
        c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
      }
    }
#pragma unroll
    for (int m = 0; m < MB; ++m) {
      if (m < mrows) {
        simd<float, 16> row = acc.template select<16, 1>(m * 16);
        float rmax = sycl::ext::intel::esimd::hmax<float>(row);
        float tv2 = v2[m];
        if (rmax > tv2) {
          float tv0 = v0[m], tv1 = v1[m];
          int32_t ti0 = i0[m], ti1 = i1[m], ti2 = i2[m];
          for (int col_i = 0; col_i < 16; ++col_i) {
            float v = row[col_i];
            if (v > tv2) {
              int32_t tok_id = n0 + col_i;
              if (v > tv0)      { tv2 = tv1; ti2 = ti1; tv1 = tv0; ti1 = ti0; tv0 = v; ti0 = tok_id; }
              else if (v > tv1) { tv2 = tv1; ti2 = ti1; tv1 = v;   ti1 = tok_id; }
              else              { tv2 = v;   ti2 = tok_id; }
            }
          }
          v0[m] = tv0; v1[m] = tv1; v2[m] = tv2;
          i0[m] = ti0; i1[m] = ti1; i2[m] = ti2;
        }
      }
    }
  }
  for (int m = 0; m < mrows; ++m) {
    size_t base = (size_t)(m0 + m) * 3072u + (size_t)gid * 3u;
    cand_val[base + 0] = v0[m]; cand_idx[base + 0] = i0[m];
    cand_val[base + 1] = v1[m]; cand_idx[base + 1] = i1[m];
    cand_val[base + 2] = v2[m]; cand_idx[base + 2] = i2[m];
  }
}

struct EsimdLmHeadI8G128Topk8x16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* cand_val; int32_t* cand_idx; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_lm_i8g128_topk<8>(W_i8, W_sc, X_i8, X_sc, cand_val, cand_idx, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdLmHeadI8G128Topk16x16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* cand_val; int32_t* cand_idx; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_lm_i8g128_topk<16>(W_i8, W_sc, X_i8, X_sc, cand_val, cand_idx, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdLmHeadI8G128Topk32x16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* cand_val; int32_t* cand_idx; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_lm_i8g128_topk<32>(W_i8, W_sc, X_i8, X_sc, cand_val, cand_idx, M, K_dim, N_dim, it.get_global_id(0));
  }
};

// Climb 40/47B: 2,048-Thread FUSED ZERO-VRAM VNNI-Q4_G128 Draft LM-Head + Running Top-3
//               100% HW thread saturation (2,048 thr!), 2-deep 1,024B st.uc W_q4 prefetch,
//               1-shot 512B st.uc W_sc preload (ZERO L2 thrashing of DFlash2!), exact FP16 round!
template <int MB>
ESIMD_INLINE void run_lm_q4g128_topk(
    const uint32_t* W_q4, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
    float* cand_val, int32_t* cand_idx, int M, int K_dim, int N_dim, int id) {
  int gid = id & 2047;
  int mb  = id >> 11;
  int m0  = mb * MB;
  if (m0 >= M) return;
  int mrows = M - m0; if (mrows > MB) mrows = MB;
  const int n_tiles  = N_dim >> 4;
  const int k32_tot  = K_dim >> 5;
  const int kg_tot   = K_dim >> 7;
  const int m_stride = (M + 31) & ~31;
  const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
  const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
  const unsigned m_rows_m1  = (unsigned)(M - 1);

  constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
  constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>,    cache_hint_L2<cache_hint::cached>};

  simd<float, MB>   v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
  simd<int32_t, MB> i0 = 0,      i1 = 0,      i2 = 0;

  for (int nt = gid; nt < n_tiles; nt += 2048) {
    int n0 = nt * 16;
    const uint64_t* w_64 = reinterpret_cast<const uint64_t*>(W_q4 + (size_t)nt * (size_t)k32_tot * 64u);
    const fp16* sc_base  = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
    simd<float, MB * 16> acc = 0.0f;

    // Climb 78: 4-deep 2,048B st.uc prefetch (raw0..raw3, 2 full kg ahead!) for MB<=16 (C1/C2 Q4 draft LM head, 0-ULP!)
    simd<uint64_t, 64> raw0 = block_load<uint64_t, 64>(w_64 + 0u * 64u, w_props);
    simd<uint64_t, 64> raw1 = block_load<uint64_t, 64>(w_64 + 1u * 64u, w_props);
    simd<uint64_t, 64> raw2, raw3;
    if constexpr (MB <= 16) {
      if (kg_tot >= 2) {
        raw2 = block_load<uint64_t, 64>(w_64 + 2u * 64u, w_props);
        raw3 = block_load<uint64_t, 64>(w_64 + 3u * 64u, w_props);
      }
    }
    simd<fp16, (MB <= 16) ? 256 : 32> wsc_buf;
    if constexpr (MB <= 16) {
      if (kg_tot == 16) {
        simd<uint64_t, 64> wsr = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(sc_base), w_props);
        wsc_buf = wsr.template bit_cast_view<fp16>().read();
      }
    }

    auto run_kg_topk = [&](int kg, simd<uint64_t, 64>& r_a, simd<uint64_t, 64>& r_b, int kg_pf) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
      simd<fp16, MB> xsc_h = block_load<fp16, MB>(X_sc + (size_t)kg * (size_t)m_stride + m0, x_props);
      simd<int32_t, MB * 16> gacc = 0;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        int kx_pair = ((kg << 2) + pair * 2) << 3;
        simd<uint32_t, (MB == 8) ? 128 : ((MB == 16) ? 256 : 1)> aw01_pair;
        if constexpr (MB == 8) {
          if (mrows > 1)
            aw01_pair = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx_pair, m0);
        } else if constexpr (MB == 16) {
          aw01_pair = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 2, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx_pair, m0);
        }
        simd<int8_t, 512> r8 = (pair == 0) ? r_a.template bit_cast_view<int8_t>().read()
                                           : r_b.template bit_cast_view<int8_t>().read();
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          int k32 = (kg << 2) + pair * 2 + sub;
          int kx = k32 << 3;
          if constexpr (MB == 8) {
            if (mrows == 1) {
              simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * (K_dim >> 2) + kx, x_props);
              simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
              simd<int8_t, 256> lo8 = p8 << 4;
              simd<int8_t, 512> B;
              B.template select<256, 1>(0)   = lo8 >> 4;
              B.template select<256, 1>(256) = p8 >> 4;
              auto c = gacc.template select<16, 1>(0);
              c = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(c), B, aw.template bit_cast_view<int8_t>().read());
            } else {
              simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
              simd<int8_t, 256> lo8 = p8 << 4;
              simd<int8_t, 512> B;
              B.template select<256, 1>(0)   = lo8 >> 4;
              B.template select<256, 1>(256) = p8 >> 4;
              simd<uint32_t, 64> aw = aw01_pair.template select<64, 1>(sub * 64).read();
              gacc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
            }
          } else if constexpr (MB == 16) {
            simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
            simd<int8_t, 256> lo8 = p8 << 4;
            simd<int8_t, 512> B;
            B.template select<256, 1>(0)   = lo8 >> 4;
            B.template select<256, 1>(256) = p8 >> 4;
            simd<uint32_t, 128> aw01 = aw01_pair.template select<128, 1>(sub * 128).read();
            simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
            {
              auto c = gacc.template select<128, 1>(0);
              c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
            }
            if (mrows > 8) {
              auto c = gacc.template select<128, 1>(128);
              c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
            }
          } else {
            simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
            simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
            simd<int8_t, 256> lo8 = p8 << 4;
            simd<int8_t, 512> B;
            B.template select<256, 1>(0)   = lo8 >> 4;
            B.template select<256, 1>(256) = p8 >> 4;
            {
              simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
              {
                auto c = gacc.template select<128, 1>(0);
                c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
              }
              if (mrows > 8) {
                auto c = gacc.template select<128, 1>(128);
                c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
              }
            }
            if (mrows > 16) {
              simd<uint32_t, 128> aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + 16);
              simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read();
              {
                auto c = gacc.template select<128, 1>(256);
                c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(0).read());
              }
              if (mrows > 24) {
                auto c = gacc.template select<128, 1>(384);
                c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(256).read());
              }
            }
          }
        }
        if (kg_pf < kg_tot) {
          if (pair == 0) r_a = block_load<uint64_t, 64>(w_64 + (size_t)(kg_pf * 2 + 0) * 64u, w_props);
          else           r_b = block_load<uint64_t, 64>(w_64 + (size_t)(kg_pf * 2 + 1) * 64u, w_props);
        }
      }
      simd<float, 16> wsc;
      if constexpr (MB <= 16) {
        if (kg_tot == 16) wsc = convert<float>(wsc_buf.template select<16, 1>(kg * 16).read());
        else              wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u, w_props));
      } else {
        if ((kg & 1) == 0) {
          wsc_buf = block_load<fp16, 32>(sc_base + (size_t)kg * 16u, w_props);
          wsc = convert<float>(wsc_buf.template select<16, 1>(0).read());
        } else {
          wsc = convert<float>(wsc_buf.template select<16, 1>(16).read());
        }
      }
      simd<float, MB> xsc_v = convert<float>(xsc_h);
      for (int m = 0; m < mrows; ++m) {
        float xs = float(xsc_v[m]);
        auto c = acc.template select<16, 1>(m * 16);
        c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
      }
    };
    if constexpr (MB <= 16) {
      if ((kg_tot & 1) == 0) {
        for (int kg = 0; kg < kg_tot; kg += 2) {
          run_kg_topk(kg,     raw0, raw1, kg + 2);
          run_kg_topk(kg + 1, raw2, raw3, kg + 3);
        }
      } else {
        for (int kg = 0; kg < kg_tot; ++kg) run_kg_topk(kg, raw0, raw1, kg + 1);
      }
    } else {
      for (int kg = 0; kg < kg_tot; ++kg) run_kg_topk(kg, raw0, raw1, kg + 1);
    }
    for (int m = 0; m < mrows; ++m) {
      // Exact FP16 round matches EsimdQ4G128Gemm*F16 + topk32_stage1_f16 bit-for-bit!
      simd<float, 16> row = convert<float>(convert<fp16>(acc.template select<16, 1>(m * 16).read()));
      float tv2 = v2[m];
      float r0 = sycl::ext::intel::esimd::hmax<float>(row);
      if (r0 > tv2) {
        float tv0 = v0[m], tv1 = v1[m];
        int32_t ti0 = i0[m], ti1 = i1[m], ti2 = i2[m];
        for (int pass = 0; pass < 3; ++pass) {
          float rm = (pass == 0) ? r0 : sycl::ext::intel::esimd::hmax<float>(row);
          if (rm <= tv2) break;
          int32_t best_c = 15;
#pragma unroll
          for (int c = 15; c >= 0; --c) {
            if (float(row[c]) == rm) best_c = c;
          }
          row[best_c] = -1e30f;
          int32_t tok_id = n0 + best_c;
          bool gt0 = (rm > tv0);
          bool gt1 = (!gt0) && (rm > tv1);
          tv2 = gt0 ? tv1 : (gt1 ? tv1 : rm);
          ti2 = gt0 ? ti1 : (gt1 ? ti1 : tok_id);
          tv1 = gt0 ? tv0 : (gt1 ? rm  : tv1);
          ti1 = gt0 ? ti0 : (gt1 ? tok_id : ti1);
          tv0 = gt0 ? rm  : tv0;
          ti0 = gt0 ? tok_id : ti0;
        }
        v0[m] = tv0; v1[m] = tv1; v2[m] = tv2;
        i0[m] = ti0; i1[m] = ti1; i2[m] = ti2;
      }
    }
  }
  for (int m = 0; m < mrows; ++m) {
    size_t base = (size_t)(m0 + m) * 6144u + (size_t)gid * 3u;
    cand_val[base + 0] = v0[m]; cand_idx[base + 0] = i0[m];
    cand_val[base + 1] = v1[m]; cand_idx[base + 1] = i1[m];
    cand_val[base + 2] = v2[m]; cand_idx[base + 2] = i2[m];
  }
}

struct EsimdLmHeadQ4G128Topk8x16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* cand_val; int32_t* cand_idx; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_lm_q4g128_topk<8>(W_q4, W_sc, X_i8, X_sc, cand_val, cand_idx, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdLmHeadQ4G128Topk16x16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* cand_val; int32_t* cand_idx; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_lm_q4g128_topk<16>(W_q4, W_sc, X_i8, X_sc, cand_val, cand_idx, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdLmHeadQ4G128Topk32x16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc;
  float* cand_val; int32_t* cand_idx; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_lm_q4g128_topk<32>(W_q4, W_sc, X_i8, X_sc, cand_val, cand_idx, M, K_dim, N_dim, it.get_global_id(0));
  }
};

// Climb 17B: 15,520-Thread High-Occupancy INT8_G128 & VNNI-Q4_G128 LM-Head GEMM -> FP16 Logits!
//            15x more threads than 1024-thread fused topk -> full GDDR6 bandwidth (~0.62ms Q4, ~1.15ms I8!)
template <int MB>
ESIMD_INLINE void run_i8g128_gemm_f16(
    const int8_t* W_i8, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
    fp16* Y_f16, int M, int K_dim, int N_dim, int id) {
  int n_tiles = N_dim >> 4;
  int nt = id % n_tiles;
  int mb = id / n_tiles;
  int m0 = mb * MB;
  if (m0 >= M) return;
  int mrows = M - m0; if (mrows > MB) mrows = MB;
  int n0 = nt * 16;
  const int kg_tot = K_dim >> 7;
  const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_i8);
  const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8);
  const fp16* sc_base = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
  const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
  const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
  const unsigned m_rows_m1  = (unsigned)(M - 1);

  simd<float, MB * 16> acc = 0.0f;
  simd<uint32_t, 128> bw_cur = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, 0, n0);
  for (int kg = 0; kg < kg_tot; ++kg) {
    simd<int32_t, MB * 16> gacc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      int k0 = (kg << 7) + (s << 5);
      simd<uint32_t, 128> bw_nxt;
      if (k0 + 32 < K_dim)
        bw_nxt = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, (k0 + 32) >> 2, n0);
      int kx = k0 >> 2;
      simd<int8_t, 512> B = bw_cur.template bit_cast_view<int8_t>().read();
      if constexpr (MB == 8) {
        if (mrows == 1) {
          simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * (K_dim >> 2) + kx);
          auto c = gacc.template select<16, 1>(0);
          c = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(c), B, aw.template bit_cast_view<int8_t>().read());
        } else {
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
          gacc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
        }
      } else {
        for (int rb = 0; rb < MB / 8; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
          auto c = gacc.template select<128, 1>(rbase * 16);
          c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
        }
      }
      bw_cur = bw_nxt;
    }
    simd<float, 16> wsc = convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u));
    for (int m = 0; m < mrows; ++m) {
      float xs = float(X_sc[(size_t)(m0 + m) * (size_t)kg_tot + (size_t)kg]);
      auto c = acc.template select<16, 1>(m * 16);
      c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
    }
  }
  for (int m = 0; m < mrows; ++m)
    block_store<fp16, 16>(Y_f16 + (size_t)(m0 + m) * N_dim + n0, convert<fp16>(acc.template select<16, 1>(m * 16).read()));
}

struct EsimdInt82DG128Gemm8x16F16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_i8g128_gemm_f16<8>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdInt82DG128Gemm16x16F16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_i8g128_gemm_f16<16>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdInt82DG128Gemm32x16F16 {
  const int8_t* W_i8; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_i8g128_gemm_f16<32>(W_i8, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};

template <int MB>
ESIMD_INLINE void run_q4g128_gemm_f16(
    const uint32_t* W_q4, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
    fp16* Y_f16, int M, int K_dim, int N_dim, int id) {
  int n_tiles = N_dim >> 4;
  int nt = id % n_tiles;
  int mb = id / n_tiles;
  int m0 = mb * MB;
  if (m0 >= M) return;
  int mrows = M - m0; if (mrows > MB) mrows = MB;
  int n0 = nt * 16;
  const int k32_tot = K_dim >> 5;
  const int kg_tot  = K_dim >> 7;
  const uint32_t* X32    = reinterpret_cast<const uint32_t*>(X_i8);
  const uint32_t* w_base = W_q4 + (size_t)nt * (size_t)k32_tot * 64u;
  const fp16* sc_base    = W_sc + (size_t)nt * (size_t)kg_tot * 16u;
  const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
  const unsigned m_rows_m1  = (unsigned)(M - 1);

  constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
  constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>,    cache_hint_L2<cache_hint::cached>};
  const uint64_t* w_64 = reinterpret_cast<const uint64_t*>(w_base);
  const int m_stride = (M + 31) & ~31;
  simd<float, MB * 16> acc = 0.0f;
  // Climb 78: 4-deep 2,048B st.uc prefetch (raw0..raw3, 2 full kg ahead!) for MB<=16 + aw01/aw23 ping-pong for MB=32 (0-ULP!)
  simd<uint64_t, 64> raw0 = block_load<uint64_t, 64>(w_64 + 0u * 64u, w_props);
  simd<uint64_t, 64> raw1 = block_load<uint64_t, 64>(w_64 + 1u * 64u, w_props);
  simd<uint64_t, 64> raw2, raw3;
  if constexpr (MB <= 16) {
    if (kg_tot >= 2) {
      raw2 = block_load<uint64_t, 64>(w_64 + 2u * 64u, w_props);
      raw3 = block_load<uint64_t, 64>(w_64 + 3u * 64u, w_props);
    }
  }
  simd<fp16, 256> wsc_all;
  if (kg_tot == 16) {
    simd<uint64_t, 64> wsr = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(sc_base), w_props);
    wsc_all = wsr.template bit_cast_view<fp16>().read();
  }
  auto run_kg_f16 = [&](int kg, simd<uint64_t, 64>& r_a, simd<uint64_t, 64>& r_b, int kg_pf) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) {
    simd<fp16, MB> xsc_h = block_load<fp16, MB>(X_sc + (size_t)kg * (size_t)m_stride + m0, x_props);
    simd<int32_t, MB * 16> gacc = 0;
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
      int kx_pair = ((kg << 2) + pair * 2) << 3;
      simd<uint32_t, (MB == 8) ? 128 : ((MB == 16) ? 256 : 128)> aw01_pair;
      if constexpr (MB == 8) {
        if (mrows > 1)
          aw01_pair = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx_pair, m0);
      } else if constexpr (MB == 16) {
        aw01_pair = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 2, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx_pair, m0);
      } else {
        aw01_pair = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx_pair, m0);
      }
      simd<int8_t, 512> r8 = (pair == 0) ? r_a.template bit_cast_view<int8_t>().read()
                                         : r_b.template bit_cast_view<int8_t>().read();
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        int k32 = (kg << 2) + pair * 2 + sub;
        int kx = k32 << 3;
        if constexpr (MB == 8) {
          if (mrows == 1) {
            simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * (K_dim >> 2) + kx, x_props);
            simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
            simd<int8_t, 256> lo8 = p8 << 4;
            simd<int8_t, 512> B;
            B.template select<256, 1>(0)   = lo8 >> 4;
            B.template select<256, 1>(256) = p8 >> 4;
            auto c = gacc.template select<16, 1>(0);
            c = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(c), B, aw.template bit_cast_view<int8_t>().read());
          } else {
            simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
            simd<int8_t, 256> lo8 = p8 << 4;
            simd<int8_t, 512> B;
            B.template select<256, 1>(0)   = lo8 >> 4;
            B.template select<256, 1>(256) = p8 >> 4;
            simd<uint32_t, 64> aw = aw01_pair.template select<64, 1>(sub * 64).read();
            gacc = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(gacc, B, aw.template bit_cast_view<int8_t>().read());
          }
        } else if constexpr (MB == 16) {
          simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
          simd<int8_t, 256> lo8 = p8 << 4;
          simd<int8_t, 512> B;
          B.template select<256, 1>(0)   = lo8 >> 4;
          B.template select<256, 1>(256) = p8 >> 4;
          simd<uint32_t, 128> aw01 = aw01_pair.template select<128, 1>(sub * 128).read();
          simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
          {
            auto c = gacc.template select<128, 1>(0);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
          }
          if (mrows > 8) {
            auto c = gacc.template select<128, 1>(128);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
          }
        } else {
          simd<uint32_t, 128> aw23;
          if (mrows > 16)
            aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + 16);
          simd<int8_t, 256> p8  = r8.template select<256, 1>(sub * 256).read();
          simd<int8_t, 256> lo8 = p8 << 4;
          simd<int8_t, 512> B;
          B.template select<256, 1>(0)   = lo8 >> 4;
          B.template select<256, 1>(256) = p8 >> 4;
          {
            simd<int8_t, 512> A01 = aw01_pair.template bit_cast_view<int8_t>().read();
            {
              auto c = gacc.template select<128, 1>(0);
              c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read());
            }
            if (mrows > 8) {
              auto c = gacc.template select<128, 1>(128);
              c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read());
            }
          }
          if (sub == 0)
            aw01_pair = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx + 8, m0);
          if (mrows > 16) {
            simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read();
            {
              auto c = gacc.template select<128, 1>(256);
              c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(0).read());
            }
            if (mrows > 24) {
              auto c = gacc.template select<128, 1>(384);
              c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(256).read());
            }
          }
        }
      }
      if (kg_pf < kg_tot) {
        if (pair == 0) r_a = block_load<uint64_t, 64>(w_64 + (size_t)(kg_pf * 2 + 0) * 64u, w_props);
        else           r_b = block_load<uint64_t, 64>(w_64 + (size_t)(kg_pf * 2 + 1) * 64u, w_props);
      }
    }
    simd<float, 16> wsc = (kg_tot == 16)
        ? convert<float>(wsc_all.template select<16, 1>(kg * 16).read())
        : convert<float>(block_load<fp16, 16>(sc_base + (size_t)kg * 16u, w_props));
    simd<float, MB> xsc_v = convert<float>(xsc_h);
    for (int m = 0; m < mrows; ++m) {
      float xs = float(xsc_v[m]);
      auto c = acc.template select<16, 1>(m * 16);
      c = simd<float, 16>(c) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs);
    }
  };
  if constexpr (MB <= 16) {
    if ((kg_tot & 1) == 0) {
      for (int kg = 0; kg < kg_tot; kg += 2) {
        run_kg_f16(kg,     raw0, raw1, kg + 2);
        run_kg_f16(kg + 1, raw2, raw3, kg + 3);
      }
    } else {
      for (int kg = 0; kg < kg_tot; ++kg) run_kg_f16(kg, raw0, raw1, kg + 1);
    }
  } else {
    for (int kg = 0; kg < kg_tot; ++kg) run_kg_f16(kg, raw0, raw1, kg + 1);
  }
  for (int m = 0; m < mrows; ++m)
    block_store<fp16, 16>(Y_f16 + (size_t)(m0 + m) * N_dim + n0, convert<fp16>(acc.template select<16, 1>(m * 16).read()));
}

struct EsimdQ4G128Gemm8x16F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g128_gemm_f16<8>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdQ4G128Gemm16x16F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g128_gemm_f16<16>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdQ4G128Gemm32x16F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g128_gemm_f16<32>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};

// Climb 18: 7,760-Thread NT=2 Group-32 (Q4_0-grade!) VNNI-Q4 Draft-Only LM-Head GEMM -> FP16 Logits!
//           4x finer gs=32 scales (zero AL loss!), 2x fewer X_i8 loads (NT=2), ~0.62ms @ M=24!
template <int MB>
ESIMD_INLINE void run_q4g32_gemm_nt2_f16(
    const uint32_t* W_q4, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
    fp16* Y_f16, int M, int K_dim, int N_dim, int id) {
  int n_tiles32 = N_dim >> 5;
  int nt32 = id % n_tiles32;
  int mb   = id / n_tiles32;
  int m0   = mb * MB;
  if (m0 >= M) return;
  int mrows = M - m0; if (mrows > MB) mrows = MB;
  int nt0 = nt32 * 2, nt1 = nt32 * 2 + 1;
  int n0  = nt32 * 32;
  const int k32_tot = K_dim >> 5;
  const uint32_t* X32     = reinterpret_cast<const uint32_t*>(X_i8);
  const uint32_t* w0_base = W_q4 + (size_t)nt0 * (size_t)k32_tot * 64u;
  const uint32_t* w1_base = W_q4 + (size_t)nt1 * (size_t)k32_tot * 64u;
  const fp16*     s0_base = W_sc + (size_t)nt0 * (size_t)k32_tot * 16u;
  const fp16*     s1_base = W_sc + (size_t)nt1 * (size_t)k32_tot * 16u;
  const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
  const unsigned m_rows_m1  = (unsigned)(M - 1);

  simd<float, MB * 16> acc0 = 0.0f, acc1 = 0.0f;
  for (int k32 = 0; k32 < k32_tot; ++k32) {
    simd<uint32_t, 64> pk0 = block_load<uint32_t, 64>(w0_base + (size_t)k32 * 64u);
    simd<uint32_t, 64> pk1 = block_load<uint32_t, 64>(w1_base + (size_t)k32 * 64u);
    simd<float, 16> wsc0 = convert<float>(block_load<fp16, 16>(s0_base + (size_t)k32 * 16u));
    simd<float, 16> wsc1 = convert<float>(block_load<fp16, 16>(s1_base + (size_t)k32 * 16u));
    simd<int8_t, 256> p8_0 = pk0.template bit_cast_view<int8_t>().read();
    simd<int8_t, 256> lo_0 = p8_0 << 4;
    simd<int8_t, 512> B0;
    B0.template select<256, 1>(0)   = lo_0 >> 4;
    B0.template select<256, 1>(256) = p8_0 >> 4;
    simd<int8_t, 256> p8_1 = pk1.template bit_cast_view<int8_t>().read();
    simd<int8_t, 256> lo_1 = p8_1 << 4;
    simd<int8_t, 512> B1;
    B1.template select<256, 1>(0)   = lo_1 >> 4;
    B1.template select<256, 1>(256) = p8_1 >> 4;
    int kx = k32 << 3;
    if constexpr (MB == 8) {
      if (mrows == 1) {
        simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * (K_dim >> 2) + kx);
        simd<int8_t, 32> A = aw.template bit_cast_view<int8_t>().read();
        float xs = float(X_sc[(size_t)m0 * (size_t)k32_tot + (size_t)k32]);
        simd<int32_t, 16> g0 = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(0), B0, A);
        auto c0 = acc0.template select<16, 1>(0);
        c0 = simd<float, 16>(c0) + convert<float>(g0) * (wsc0 * xs);
        simd<int32_t, 16> g1 = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(0), B1, A);
        auto c1 = acc1.template select<16, 1>(0);
        c1 = simd<float, 16>(c1) + convert<float>(g1) * (wsc1 * xs);
      } else {
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
        simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
        simd<int32_t, 128> g0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), B0, A);
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)(m0 + m) * (size_t)k32_tot + (size_t)k32]);
          auto c0 = acc0.template select<16, 1>(m * 16);
          c0 = simd<float, 16>(c0) + convert<float>(g0.template select<16, 1>(m * 16).read()) * (wsc0 * xs);
        }
        simd<int32_t, 128> g1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), B1, A);
        for (int m = 0; m < mrows; ++m) {
          float xs = float(X_sc[(size_t)(m0 + m) * (size_t)k32_tot + (size_t)k32]);
          auto c1 = acc1.template select<16, 1>(m * 16);
          c1 = simd<float, 16>(c1) + convert<float>(g1.template select<16, 1>(m * 16).read()) * (wsc1 * xs);
        }
      }
    } else {
      for (int rb = 0; rb < MB / 8; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
        simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
        int rend = mrows - rbase; if (rend > 8) rend = 8;
        {
          simd<int32_t, 128> g0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), B0, A);
          for (int r = 0; r < rend; ++r) {
            int m = rbase + r;
            float xs = float(X_sc[(size_t)(m0 + m) * (size_t)k32_tot + (size_t)k32]);
            auto c0 = acc0.template select<16, 1>(m * 16);
            c0 = simd<float, 16>(c0) + convert<float>(g0.template select<16, 1>(r * 16).read()) * (wsc0 * xs);
          }
        }
        {
          simd<int32_t, 128> g1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(0), B1, A);
          for (int r = 0; r < rend; ++r) {
            int m = rbase + r;
            float xs = float(X_sc[(size_t)(m0 + m) * (size_t)k32_tot + (size_t)k32]);
            auto c1 = acc1.template select<16, 1>(m * 16);
            c1 = simd<float, 16>(c1) + convert<float>(g1.template select<16, 1>(r * 16).read()) * (wsc1 * xs);
          }
        }
      }
    }
  }
  for (int m = 0; m < mrows; ++m) {
    block_store<fp16, 16>(Y_f16 + (size_t)(m0 + m) * N_dim + n0,      convert<fp16>(acc0.template select<16, 1>(m * 16).read()));
    block_store<fp16, 16>(Y_f16 + (size_t)(m0 + m) * N_dim + n0 + 16, convert<fp16>(acc1.template select<16, 1>(m * 16).read()));
  }
}

struct EsimdQ4G32Gemm8x32F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g32_gemm_nt2_f16<8>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdQ4G32Gemm16x32F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g32_gemm_nt2_f16<16>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdQ4G32Gemm32x32F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g32_gemm_nt2_f16<32>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};

// Climb 19/37: 7,760-Thread NT=2 Group-128 VNNI-Q4 Draft-Only LM-Head GEMM -> FP16 Logits!
//              512B block_load<uint64_t, 64> (L1=streaming, L2=uncached -> ZERO L2 thrashing of DFlash2!),
//              double-buffered weight prefetching, 16-row lsc_load_2d<8,16>, and 64B block_store<fp16, 32> (0-ULP exact!)
template <int MB>
ESIMD_INLINE void run_q4g128_gemm_nt2_f16(
    const uint32_t* W_q4, const fp16* W_sc, const int8_t* X_i8, const fp16* X_sc,
    fp16* Y_f16, int M, int K_dim, int N_dim, int id) {
  int n_tiles32 = N_dim >> 5;
  int nt32 = id % n_tiles32;
  int mb   = id / n_tiles32;
  int m0   = mb * MB;
  if (m0 >= M) return;
  int mrows = M - m0; if (mrows > MB) mrows = MB;
  int nt0 = nt32 * 2, nt1 = nt32 * 2 + 1;
  int n0  = nt32 * 32;
  const int k32_tot = K_dim >> 5;
  const int kg_tot  = K_dim >> 7;
  const uint32_t* X32     = reinterpret_cast<const uint32_t*>(X_i8);
  const uint64_t* w0_64   = reinterpret_cast<const uint64_t*>(W_q4 + (size_t)nt0 * (size_t)k32_tot * 64u);
  const uint64_t* w1_64   = reinterpret_cast<const uint64_t*>(W_q4 + (size_t)nt1 * (size_t)k32_tot * 64u);
  const fp16*     s0_base = W_sc + (size_t)nt0 * (size_t)kg_tot * 16u;
  const fp16*     s1_base = W_sc + (size_t)nt1 * (size_t)kg_tot * 16u;
  const unsigned k_bytes_m1 = (unsigned)(K_dim - 1);
  const unsigned m_rows_m1  = (unsigned)(M - 1);
  const int m_stride = (M + 31) & ~31;

  constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
  constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>,    cache_hint_L2<cache_hint::cached>};

  simd<float, MB * 16> acc0 = 0.0f, acc1 = 0.0f;
  if constexpr (MB == 32) {
    // 96 GRFs for acc0+acc1+gacc -> keep loop non-unrolled + 256B st.uc loads + cached X/W_sc + 64B store (0 spill!)
    const uint32_t* w0_base = W_q4 + (size_t)nt0 * (size_t)k32_tot * 64u;
    const uint32_t* w1_base = W_q4 + (size_t)nt1 * (size_t)k32_tot * 64u;
    for (int kg = 0; kg < kg_tot; ++kg) {
      simd<float, 32> xsc_v = convert<float>(block_load<fp16, 32>(X_sc + (size_t)kg * (size_t)m_stride + m0, x_props));
      {
        simd<int32_t, 32 * 16> gacc = 0;
        for (int s = 0; s < 4; ++s) {
          int k32 = (kg << 2) + s;
          simd<uint32_t, 64> pk = block_load<uint32_t, 64>(w0_base + (size_t)k32 * 64u, w_props);
          simd<int8_t, 256> p8 = pk.template bit_cast_view<int8_t>().read();
          simd<int8_t, 256> lo = p8 << 4;
          simd<int8_t, 512> B;
          B.template select<256, 1>(0)   = lo >> 4;
          B.template select<256, 1>(256) = p8 >> 4;
          int kx = k32 << 3;
          for (int rb = 0; rb < 4; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
            auto c = gacc.template select<128, 1>(rbase * 16);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
        }
        simd<float, 16> wsc0 = convert<float>(block_load<fp16, 16>(s0_base + (size_t)kg * 16u, x_props));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(xsc_v[m]);
          auto c0 = acc0.template select<16, 1>(m * 16);
          c0 = simd<float, 16>(c0) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc0 * xs);
        }
      }
      {
        simd<int32_t, 32 * 16> gacc = 0;
        for (int s = 0; s < 4; ++s) {
          int k32 = (kg << 2) + s;
          simd<uint32_t, 64> pk = block_load<uint32_t, 64>(w1_base + (size_t)k32 * 64u, w_props);
          simd<int8_t, 256> p8 = pk.template bit_cast_view<int8_t>().read();
          simd<int8_t, 256> lo = p8 << 4;
          simd<int8_t, 512> B;
          B.template select<256, 1>(0)   = lo >> 4;
          B.template select<256, 1>(256) = p8 >> 4;
          int kx = k32 << 3;
          for (int rb = 0; rb < 4; ++rb) {
            int rbase = rb * 8;
            if (rbase >= mrows) break;
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0 + rbase);
            auto c = gacc.template select<128, 1>(rbase * 16);
            c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, aw.template bit_cast_view<int8_t>().read());
          }
        }
        simd<float, 16> wsc1 = convert<float>(block_load<fp16, 16>(s1_base + (size_t)kg * 16u, x_props));
        for (int m = 0; m < mrows; ++m) {
          float xs = float(xsc_v[m]);
          auto c1 = acc1.template select<16, 1>(m * 16);
          c1 = simd<float, 16>(c1) + convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc1 * xs);
        }
      }
    }
  } else if constexpr (MB == 16) {
    // MB == 16: simultaneous dual-tile NT=2 with pipelined 256B st.uc bursts + 16-row aw01 + 64B store (0 spill!)
    const uint32_t* w0_base = W_q4 + (size_t)nt0 * (size_t)k32_tot * 64u;
    const uint32_t* w1_base = W_q4 + (size_t)nt1 * (size_t)k32_tot * 64u;
    simd<uint32_t, 64> pk0_cur = block_load<uint32_t, 64>(w0_base, w_props);
    simd<uint32_t, 64> pk1_cur = block_load<uint32_t, 64>(w1_base, w_props);
    for (int kg = 0; kg < kg_tot; ++kg) {
      simd<int32_t, 16 * 16> gacc0 = 0, gacc1 = 0;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        int k32 = (kg << 2) + s;
        simd<uint32_t, 64> pk0_nxt, pk1_nxt;
        if (k32 + 1 < k32_tot) {
          pk0_nxt = block_load<uint32_t, 64>(w0_base + (size_t)(k32 + 1) * 64u, w_props);
          pk1_nxt = block_load<uint32_t, 64>(w1_base + (size_t)(k32 + 1) * 64u, w_props);
        }
        int kx = k32 << 3;
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
        simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read();
        {
          simd<int8_t, 256> p8_0 = pk0_cur.template bit_cast_view<int8_t>().read();
          simd<int8_t, 256> lo_0 = p8_0 << 4;
          simd<int8_t, 512> B0;
          B0.template select<256, 1>(0)   = lo_0 >> 4;
          B0.template select<256, 1>(256) = p8_0 >> 4;
          {
            auto c0 = gacc0.template select<128, 1>(0);
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A01.template select<256, 1>(0).read());
          }
          if (mrows > 8) {
            auto c0 = gacc0.template select<128, 1>(128);
            c0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c0), B0, A01.template select<256, 1>(256).read());
          }
        }
        {
          simd<int8_t, 256> p8_1 = pk1_cur.template bit_cast_view<int8_t>().read();
          simd<int8_t, 256> lo_1 = p8_1 << 4;
          simd<int8_t, 512> B1;
          B1.template select<256, 1>(0)   = lo_1 >> 4;
          B1.template select<256, 1>(256) = p8_1 >> 4;
          {
            auto c1 = gacc1.template select<128, 1>(0);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A01.template select<256, 1>(0).read());
          }
          if (mrows > 8) {
            auto c1 = gacc1.template select<128, 1>(128);
            c1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c1), B1, A01.template select<256, 1>(256).read());
          }
        }
        pk0_cur = pk0_nxt;
        pk1_cur = pk1_nxt;
      }
      simd<float, 16> wsc0 = convert<float>(block_load<fp16, 16>(s0_base + (size_t)kg * 16u, x_props));
      simd<float, 16> wsc1 = convert<float>(block_load<fp16, 16>(s1_base + (size_t)kg * 16u, x_props));
      simd<float, 16> xsc_v = convert<float>(block_load<fp16, 16>(X_sc + (size_t)kg * (size_t)m_stride + m0, x_props));
      for (int m = 0; m < mrows; ++m) {
        float xs = float(xsc_v[m]);
        auto c0 = acc0.template select<16, 1>(m * 16);
        c0 = simd<float, 16>(c0) + convert<float>(gacc0.template select<16, 1>(m * 16).read()) * (wsc0 * xs);
        auto c1 = acc1.template select<16, 1>(m * 16);
        c1 = simd<float, 16>(c1) + convert<float>(gacc1.template select<16, 1>(m * 16).read()) * (wsc1 * xs);
      }
    }
  } else {
    // MB == 8: simultaneous dual-tile NT=2 with FULL 512B st.uc bursts & double-buffering (0 spill!)
    simd<uint64_t, 64> raw0_cur = block_load<uint64_t, 64>(w0_64, w_props);
    simd<uint64_t, 64> raw1_cur = block_load<uint64_t, 64>(w1_64, w_props);
    for (int kg = 0; kg < kg_tot; ++kg) {
      simd<int32_t, MB * 16> gacc0 = 0, gacc1 = 0;
#pragma unroll
      for (int pair = 0; pair < 2; ++pair) {
        int next_p = kg * 2 + pair + 1;
        simd<uint64_t, 64> raw0_nxt, raw1_nxt;
        if (next_p < kg_tot * 2) {
          raw0_nxt = block_load<uint64_t, 64>(w0_64 + (size_t)next_p * 64u, w_props);
          raw1_nxt = block_load<uint64_t, 64>(w1_64 + (size_t)next_p * 64u, w_props);
        }
        simd<int8_t, 512> r0_8 = raw0_cur.template bit_cast_view<int8_t>().read();
        simd<int8_t, 512> r1_8 = raw1_cur.template bit_cast_view<int8_t>().read();
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          int k32 = (kg << 2) + pair * 2 + sub;
          simd<int8_t, 256> p8_0 = r0_8.template select<256, 1>(sub * 256).read();
          simd<int8_t, 256> lo_0 = p8_0 << 4;
          simd<int8_t, 512> B0;
          B0.template select<256, 1>(0)   = lo_0 >> 4;
          B0.template select<256, 1>(256) = p8_0 >> 4;
          simd<int8_t, 256> p8_1 = r1_8.template select<256, 1>(sub * 256).read();
          simd<int8_t, 256> lo_1 = p8_1 << 4;
          simd<int8_t, 512> B1;
          B1.template select<256, 1>(0)   = lo_1 >> 4;
          B1.template select<256, 1>(256) = p8_1 >> 4;
          int kx = k32 << 3;
          if (mrows == 1) {
            simd<uint32_t, 8> aw = block_load<uint32_t, 8>(X32 + (size_t)m0 * (K_dim >> 2) + kx, x_props);
            simd<int8_t, 32> A = aw.template bit_cast_view<int8_t>().read();
            auto c0 = gacc0.template select<16, 1>(0);
            c0 = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(c0), B0, A);
            auto c1 = gacc1.template select<16, 1>(0);
            c1 = xmx::dpas<8, 1, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 16>(c1), B1, A);
          } else {
            simd<uint32_t, 64> aw = exp_esimd::lsc_load_2d<uint32_t, 8, 8, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, kx, m0);
            simd<int8_t, 256> A = aw.template bit_cast_view<int8_t>().read();
            gacc0 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(gacc0, B0, A);
            gacc1 = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(gacc1, B1, A);
          }
        }
        raw0_cur = raw0_nxt;
        raw1_cur = raw1_nxt;
      }
      simd<float, 16> wsc0 = convert<float>(block_load<fp16, 16>(s0_base + (size_t)kg * 16u, x_props));
      simd<float, 16> wsc1 = convert<float>(block_load<fp16, 16>(s1_base + (size_t)kg * 16u, x_props));
      simd<float, MB> xsc_v = convert<float>(block_load<fp16, MB>(X_sc + (size_t)kg * (size_t)m_stride + m0, x_props));
      for (int m = 0; m < mrows; ++m) {
        float xs = float(xsc_v[m]);
        auto c0 = acc0.template select<16, 1>(m * 16);
        c0 = simd<float, 16>(c0) + convert<float>(gacc0.template select<16, 1>(m * 16).read()) * (wsc0 * xs);
        auto c1 = acc1.template select<16, 1>(m * 16);
        c1 = simd<float, 16>(c1) + convert<float>(gacc1.template select<16, 1>(m * 16).read()) * (wsc1 * xs);
      }
    }
  }
  for (int m = 0; m < mrows; ++m) {
    simd<fp16, 32> o32;
    o32.template select<16, 1>(0)  = convert<fp16>(acc0.template select<16, 1>(m * 16).read());
    o32.template select<16, 1>(16) = convert<fp16>(acc1.template select<16, 1>(m * 16).read());
    block_store<fp16, 32>(Y_f16 + (size_t)(m0 + m) * N_dim + n0, o32);
  }
}

struct EsimdQ4G128Gemm8x32F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g128_gemm_nt2_f16<8>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdQ4G128Gemm16x32F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g128_gemm_nt2_f16<16>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
  }
};
struct EsimdQ4G128Gemm32x32F16 {
  const uint32_t* W_q4; const fp16* W_sc; const int8_t* X_i8; const fp16* X_sc; fp16* Y; int M, K_dim, N_dim;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_q4g128_gemm_nt2_f16<32>(W_q4, W_sc, X_i8, X_sc, Y, M, K_dim, N_dim, it.get_global_id(0));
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
#ifdef K_EsimdGdnDeltaCommit4Bf16
REGISTER_K(EsimdGdnDeltaCommit4Bf16)
#endif
#ifdef K_EsimdGdnDeltaCommitMblk4Bf16
REGISTER_K(EsimdGdnDeltaCommitMblk4Bf16)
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
#ifdef K_EsimdHadInDual
REGISTER_K(EsimdHadInDual)
#endif
#ifdef K_EsimdDpasK8MB16
REGISTER_K(EsimdDpasK8MB16)
#endif
#ifdef K_EsimdDpasK8MB32NT2
REGISTER_K(EsimdDpasK8MB32NT2)
#endif
#ifdef K_EsimdDpasK5MB32NT2
REGISTER_K(EsimdDpasK5MB32NT2)
#endif
#ifdef K_EsimdGrUpMixInt82D32x16Batched
REGISTER_K(EsimdGrUpMixInt82D32x16Batched)
#endif
#ifdef K_EsimdInt82DG128Gemm8x16
REGISTER_K(EsimdInt82DG128Gemm8x16)
#endif
#ifdef K_EsimdInt82DG128Gemm16x16
REGISTER_K(EsimdInt82DG128Gemm16x16)
#endif
#ifdef K_EsimdInt82DG128Gemm32x16
REGISTER_K(EsimdInt82DG128Gemm32x16)
#endif
#ifdef K_EsimdInt82DG128Gemm16x32
REGISTER_K(EsimdInt82DG128Gemm16x32)
#endif
#ifdef K_EsimdInt82DGemm16x32
REGISTER_K(EsimdInt82DGemm16x32)
#endif
#ifdef K_EsimdDpasK5MB16F16
REGISTER_K(EsimdDpasK5MB16F16)
#endif
#ifdef K_EsimdDpasK5MB32NT2F16
REGISTER_K(EsimdDpasK5MB32NT2F16)
#endif
#ifdef K_EsimdDequantK5Vnni
REGISTER_K(EsimdDequantK5Vnni)
#endif
#ifdef K_EsimdGrUpMixInt82D16x16Batched
REGISTER_K(EsimdGrUpMixInt82D16x16Batched)
#endif
#ifdef K_EsimdLmHeadI8G128Topk8x16
REGISTER_K(EsimdLmHeadI8G128Topk8x16)
#endif
#ifdef K_EsimdLmHeadI8G128Topk16x16
REGISTER_K(EsimdLmHeadI8G128Topk16x16)
#endif
#ifdef K_EsimdLmHeadI8G128Topk32x16
REGISTER_K(EsimdLmHeadI8G128Topk32x16)
#endif
#ifdef K_EsimdLmHeadQ4G128Topk8x16
REGISTER_K(EsimdLmHeadQ4G128Topk8x16)
#endif
#ifdef K_EsimdLmHeadQ4G128Topk16x16
REGISTER_K(EsimdLmHeadQ4G128Topk16x16)
#endif
#ifdef K_EsimdLmHeadQ4G128Topk32x16
REGISTER_K(EsimdLmHeadQ4G128Topk32x16)
#endif
#ifdef K_EsimdInt82DG128Gemm8x16F16
REGISTER_K(EsimdInt82DG128Gemm8x16F16)
#endif
#ifdef K_EsimdInt82DG128Gemm16x16F16
REGISTER_K(EsimdInt82DG128Gemm16x16F16)
#endif
#ifdef K_EsimdInt82DG128Gemm32x16F16
REGISTER_K(EsimdInt82DG128Gemm32x16F16)
#endif
#ifdef K_EsimdQ4G128Gemm8x16F16
REGISTER_K(EsimdQ4G128Gemm8x16F16)
#endif
#ifdef K_EsimdQ4G128Gemm16x16F16
REGISTER_K(EsimdQ4G128Gemm16x16F16)
#endif
#ifdef K_EsimdQ4G128Gemm32x16F16
REGISTER_K(EsimdQ4G128Gemm32x16F16)
#endif
#ifdef K_EsimdGrUpMix2D16x16Batched
REGISTER_K(EsimdGrUpMix2D16x16Batched)
#endif
#ifdef K_EsimdGrUpMixQ8G128_16x16Batched
REGISTER_K(EsimdGrUpMixQ8G128_16x16Batched)
#endif
#ifdef K_EsimdQ4G32Gemm8x32F16
REGISTER_K(EsimdQ4G32Gemm8x32F16)
#endif
#ifdef K_EsimdQ4G32Gemm16x32F16
REGISTER_K(EsimdQ4G32Gemm16x32F16)
#endif
#ifdef K_EsimdQ4G32Gemm32x32F16
REGISTER_K(EsimdQ4G32Gemm32x32F16)
#endif
#ifdef K_EsimdInt82DGemm32x32
REGISTER_K(EsimdInt82DGemm32x32)
#endif
#ifdef K_EsimdQ4G128Gemm8x32F16
REGISTER_K(EsimdQ4G128Gemm8x32F16)
#endif
#ifdef K_EsimdQ4G128Gemm16x32F16
REGISTER_K(EsimdQ4G128Gemm16x32F16)
#endif
#ifdef K_EsimdQ4G128Gemm32x32F16
REGISTER_K(EsimdQ4G128Gemm32x32F16)
#endif
#ifdef K_EsimdInt82DGemm8x16L2C
REGISTER_K(EsimdInt82DGemm8x16L2C)
#endif
#ifdef K_EsimdInt82DGemm16x16L2C
REGISTER_K(EsimdInt82DGemm16x16L2C)
#endif
#ifdef K_EsimdInt82DGemm32x16L2C
REGISTER_K(EsimdInt82DGemm32x16L2C)
#endif
#ifdef K_EsimdInt82DGemm16x32L2C
REGISTER_K(EsimdInt82DGemm16x32L2C)
#endif
#ifdef K_EsimdInt82DGemm32x32L2C
REGISTER_K(EsimdInt82DGemm32x32L2C)
#endif
#ifdef K_EsimdGrUpMixInt82D8x16Split4
REGISTER_K(EsimdGrUpMixInt82D8x16Split4)
#endif
#ifdef K_EsimdGrUpMixInt82D16x16Split4
REGISTER_K(EsimdGrUpMixInt82D16x16Split4)
#endif
#ifdef K_EsimdGrUpMixInt82D32x16Split4
REGISTER_K(EsimdGrUpMixInt82D32x16Split4)
#endif

// =========================================================================
// 19. Climb 43: Contiguous 256B/512B Burst ESIMD MoE Glue (40x/round!) + Fused Zero-VRAM K=5 LM-Head TopK8!
// =========================================================================

// 19a. EsimdMoeHadGuDual: Compact 1-loop + 4-way store (~26KB L1-I resident!) Replaces 40x OpenCL moe_k4_had_gu_grp_dual for mb_max==8!
//      100% 0-ULP bit-exact! Grid: 16 * max_G ESIMD threads (blk = id & 15, g = id >> 4)
struct EsimdMoeHadGuDual {
  const fp16*     x_in_m;
  const uint8_t*  exp_base;
  const int32_t*  grp_eid;
  const uint32_t* grp_toks;
  const uint32_t* grp_cnt;
  fp16*           xh_gu_blk;
  const uint32_t* n_grps_ptr;
  int n_grps_arg, mb_max;

  template <int RC>
  static ESIMD_INLINE void store_rc(
      simd<fp16, 8 * 128>& og_all, simd<fp16, 8 * 128>& ou_all,
      fp16* base_g, fp16* base_u, size_t tk_stride) {
#pragma unroll
    for (int tk = 0; tk < 8; ++tk) {
      simd<fp16, RC * 16> pg, pu;
#pragma unroll
      for (int t = 0; t < RC; ++t) {
        pg.template select<16, 1>(t * 16) = og_all.template select<16, 1>(t * 128 + tk * 16);
        pu.template select<16, 1>(t * 16) = ou_all.template select<16, 1>(t * 128 + tk * 16);
      }
      block_store<fp16, RC * 16>(base_g + (size_t)tk * tk_stride, pg);
      block_store<fp16, RC * 16>(base_u + (size_t)tk * tk_stride, pu);
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id  = it.get_global_id(0);
    int blk = id & 15;
    int g   = id >> 4;
    int ng  = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
    if (g >= ng) return;
    int eid = grp_eid[g];
    int cnt = (int)grp_cnt[g];
    if (cnt <= 0) return;
    const uint8_t* blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    simd<fp16, 128> gsh = block_load<fp16, 128>(reinterpret_cast<const fp16*>(blob + O_GSUH_B) + blk * 128, w_props);
    simd<fp16, 128> ush = block_load<fp16, 128>(reinterpret_cast<const fp16*>(blob + O_USUH_B) + blk * 128, w_props);
    const size_t mb_u = (size_t)mb_max;
    const size_t tk_stride = mb_u * 16u;
    const size_t g_stride  = 128u * tk_stride;
    fp16* base_g = xh_gu_blk + (size_t)(g * 2u + 0u) * g_stride + (size_t)(blk * 8) * tk_stride;
    fp16* base_u = base_g + g_stride;
    const uint32_t* gtoks = grp_toks + (size_t)g * mb_u;

    // Climb 59C: Fast cnt==1 path (~85% of groups on C1, ~60% on C2!) skips 64-GRF og_all/ou_all zeroing & transpose!
    if (cnt == 1) {
      uint32_t tok0 = gtoks[0];
      simd<fp16, 128> xh = block_load<fp16, 128>(x_in_m + (size_t)tok0 * 2048u + blk * 128, x_props);
      simd<float, 128> vg = convert<float>(xh * gsh);
      fwht128(vg);
      simd<fp16, 128> og = convert<fp16>(vg * kRsqrt128);
      simd<float, 128> vu = convert<float>(xh * ush);
      fwht128(vu);
      simd<fp16, 128> ou = convert<fp16>(vu * kRsqrt128);
#pragma unroll
      for (int tk = 0; tk < 8; ++tk) {
        block_store<fp16, 16>(base_g + (size_t)tk * tk_stride, og.template select<16, 1>(tk * 16));
        block_store<fp16, 16>(base_u + (size_t)tk * tk_stride, ou.template select<16, 1>(tk * 16));
      }
      return;
    }

    // Climb 59C: Collapsed c_off loop (half the .text size!) + tail-only zeroing (0-ULP bit-exact!)
    simd<fp16, 8 * 128> og_all;
    simd<fp16, 8 * 128> ou_all;
    for (int c_off = 0; c_off < cnt; c_off += 8) {
      int c0 = cnt - c_off; if (c0 > 8) c0 = 8;
      int pad = (c_off == 0 && cnt <= 8) ? ((cnt <= 2) ? 2 : ((cnt <= 4) ? 4 : 8)) : 8;
      simd<uint32_t, 8> toks = block_load<uint32_t, 8>(gtoks + c_off, x_props);
      simd<fp16, 128> xh_cur = block_load<fp16, 128>(x_in_m + (size_t)uint32_t(toks[0]) * 2048u + blk * 128, x_props);
      for (int t = 0; t < c0; ++t) {
        simd<fp16, 128> xh = xh_cur;
        if (t + 1 < c0)
          xh_cur = block_load<fp16, 128>(x_in_m + (size_t)uint32_t(toks[t + 1]) * 2048u + blk * 128, x_props);
        simd<float, 128> vg = convert<float>(xh * gsh);
        fwht128(vg);
        og_all.template select<128, 1>(t * 128) = convert<fp16>(vg * kRsqrt128);
        simd<float, 128> vu = convert<float>(xh * ush);
        fwht128(vu);
        ou_all.template select<128, 1>(t * 128) = convert<fp16>(vu * kRsqrt128);
      }
      for (int t = c0; t < pad; ++t) {
        og_all.template select<128, 1>(t * 128) = 0;
        ou_all.template select<128, 1>(t * 128) = 0;
      }
      fp16* bg = base_g + (size_t)c_off * 16u;
      fp16* bu = base_u + (size_t)c_off * 16u;
      if (pad == 2)      store_rc<2>(og_all, ou_all, bg, bu, tk_stride);
      else if (pad == 4) store_rc<4>(og_all, ou_all, bg, bu, tk_stride);
      else               store_rc<8>(og_all, ou_all, bg, bu, tk_stride);
    }
  }
};

// 19b. EsimdMoeSwigluHadd: Compact 1-loop + 4-way store (~32KB L1-I resident!) + exact div_ieee + exp2(log2e)!
//      Replaces 40x OpenCL moe_k4_swiglu_hadd_grp for mb_max==8! Grid: 4 * max_G ESIMD threads (blk = id & 3, g = id >> 2)
struct EsimdMoeSwigluHadd {
  const float*    part_gu;
  const uint8_t*  exp_base;
  const int32_t*  grp_eid;
  const uint32_t* grp_cnt;
  fp16*           xh_d_blk;
  const uint32_t* n_grps_ptr;
  int n_grps_arg, P, mb_max;

  template <int RC>
  static ESIMD_INLINE void store_rc(simd<fp16, 8 * 128>& out_all, fp16* base_d) {
#pragma unroll
    for (int tk = 0; tk < 8; ++tk) {
      simd<fp16, RC * 16> pd;
#pragma unroll
      for (int t = 0; t < RC; ++t)
        pd.template select<16, 1>(t * 16) = out_all.template select<16, 1>(t * 128 + tk * 16);
      block_store<fp16, RC * 16>(base_d + (size_t)tk * (8u * 16u), pd);
    }
  }

  static ESIMD_INLINE simd<fp16, 128> eval_tok(
      const float* part_gu, const simd<fp16, 128>& gsv_h, const simd<fp16, 128>& usv_h, const simd<fp16, 128>& dsh,
      int g, int t, int blk, int P) {
    constexpr size_t ST = 8u * 512u;
    size_t g0 = ((size_t)(g * 2u + 0u) * (size_t)P * 8u + (size_t)t) * 512u + (size_t)blk * 128u;
    size_t u0 = ((size_t)(g * 2u + 1u) * (size_t)P * 8u + (size_t)t) * 512u + (size_t)blk * 128u;
    simd<float, 128> ga = block_load<float, 128>(part_gu + g0);
    simd<float, 128> ua = block_load<float, 128>(part_gu + u0);
    if (P == 2) {
      ga += block_load<float, 128>(part_gu + g0 + ST);
      ua += block_load<float, 128>(part_gu + u0 + ST);
    } else if (P == 4) {
      ga += block_load<float, 128>(part_gu + g0 + 1u * ST);
      ga += block_load<float, 128>(part_gu + g0 + 2u * ST) + block_load<float, 128>(part_gu + g0 + 3u * ST);
      ua += block_load<float, 128>(part_gu + u0 + 1u * ST);
      ua += block_load<float, 128>(part_gu + u0 + 2u * ST) + block_load<float, 128>(part_gu + u0 + 3u * ST);
    } else {
      for (int p = 1; p < P; ++p) {
        ga += block_load<float, 128>(part_gu + g0 + (size_t)p * ST);
        ua += block_load<float, 128>(part_gu + u0 + (size_t)p * ST);
      }
    }
    fwht128(ga);
    simd<float, 128> gv = (ga * kRsqrt128) * convert<float>(gsv_h);
    fwht128(ua);
    simd<float, 128> uv = (ua * kRsqrt128) * convert<float>(usv_h);
    // Climb 75C: Exact math.exp2(-gv*log2e) + FMA-exact IEEE-754 divide matches OpenCL moe_k4_swiglu_hadd_grp (0-ULP!)
    simd<float, 128> gv_clamped = sycl::ext::intel::esimd::max(gv, simd<float, 128>(-55.0f));
    simd<float, 128> d_sw = 1.0f + sycl::ext::intel::esimd::exp2(-gv_clamped * 1.4426950408889634f);
    simd<float, 128> r_sw = 1.0f / d_sw;
    r_sw = exp_esimd::fma(exp_esimd::fma(-d_sw, r_sw, simd<float, 128>(1.0f)), r_sw, r_sw);
    simd<float, 128> q_sw = gv * r_sw;
    q_sw = exp_esimd::fma(exp_esimd::fma(-q_sw, d_sw, gv), r_sw, q_sw);
    simd<fp16, 128> z = convert<fp16>(q_sw * uv);
    simd<float, 128> dh = convert<float>(z * dsh);
    fwht128(dh);
    return convert<fp16>(dh * kRsqrt128);
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id  = it.get_global_id(0);
    int blk = id & 3;
    int g   = id >> 2;
    int ng  = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
    if (g >= ng) return;
    int eid = grp_eid[g];
    int cnt = (int)grp_cnt[g];
    if (cnt <= 0) return;
    const uint8_t* blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    simd<fp16, 128> gsv_h = block_load<fp16, 128>(reinterpret_cast<const fp16*>(blob + O_GSVH_B) + blk * 128, w_props);
    simd<fp16, 128> usv_h = block_load<fp16, 128>(reinterpret_cast<const fp16*>(blob + O_USVH_B) + blk * 128, w_props);
    simd<fp16, 128> dsh   = block_load<fp16, 128>(reinterpret_cast<const fp16*>(blob + O_DSUH_B) + blk * 128, w_props);
    fp16* base_d = xh_d_blk + (size_t)g * (32u * 8u * 16u) + (size_t)(blk * 8) * (8u * 16u);

    // Climb 59C: Single eval_tok body (<24KB L1-I!) + fast cnt==1 zero-32-GRF direct store + tail-only zeroing!
    simd<fp16, 8 * 128> out_all;
    for (int t = 0; t < cnt; ++t) {
      simd<fp16, 128> z_out = eval_tok(part_gu, gsv_h, usv_h, dsh, g, t, blk, P);
      if (cnt == 1) {
#pragma unroll
        for (int tk = 0; tk < 8; ++tk)
          block_store<fp16, 16>(base_d + (size_t)tk * (8u * 16u), z_out.template select<16, 1>(tk * 16));
        return;
      }
      out_all.template select<128, 1>(t * 128) = z_out;
    }
    int pad = (cnt <= 2) ? 2 : ((cnt <= 4) ? 4 : 8);
    for (int t = cnt; t < pad; ++t)
      out_all.template select<128, 1>(t * 128) = 0;
    if (pad == 2)      store_rc<2>(out_all, base_d);
    else if (pad == 4) store_rc<4>(out_all, base_d);
    else               store_rc<8>(out_all, base_d);
  }
};

// 19c. EsimdMoeCombineApply: Replaces 40x OpenCL moe_k4_combine_apply_grp_batch!
//      512B block_load/store bursts + 1-deep k+1 prefetch on part_d & dsvh + in-reg fwht128!
//      Grid: 16 * M ESIMD threads (blk = id & 15, m = id >> 4)
struct EsimdMoeCombineApply {
  const float*    part_d;
  const uint8_t*  exp_base;
  const int32_t*  grp_eid;
  const uint32_t* tok_slots;
  const float*    grp_ws;
  const float*    y_shared_m;
  const float*    sh_gate_raw_m;
  float*          streams_m;
  const float*    post4_m;
  int P, mb_max;

  static ESIMD_INLINE void load_exp_k(
      const float* part_d, const uint8_t* exp_base, const int32_t* grp_eid,
      const float* grp_ws, uint32_t sl, int blk, int P, int mb_max,
      simd<float, 128>& acc, simd<fp16, 128>& sv, float& wk) {
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    uint32_t g = sl >> 8, t = sl & 0xFFu;
    size_t fl = (size_t)g * (size_t)mb_max + (size_t)t;
    const uint8_t* blob = exp_base + (size_t)grp_eid[g] * EXP_BLOB_BYTES;
    if (P == 1) {
      acc = block_load<float, 128>(part_d + fl * 2048u + (size_t)blk * 128u);
    } else if (P == 2) {
      size_t p0 = ((size_t)g * 2u * (size_t)mb_max + (size_t)t) * 2048u + (size_t)blk * 128u;
      acc = block_load<float, 128>(part_d + p0) + block_load<float, 128>(part_d + p0 + (size_t)mb_max * 2048u);
    } else {
      acc = 0.0f;
      for (int p = 0; p < P; ++p) {
        size_t pp = (((size_t)g * (size_t)P + (size_t)p) * (size_t)mb_max + (size_t)t) * 2048u + (size_t)blk * 128u;
        acc += block_load<float, 128>(part_d + pp);
      }
    }
    sv = block_load<fp16, 128>(reinterpret_cast<const fp16*>(blob + O_DSVH_B) + blk * 128, w_props);
    wk = grp_ws[fl];
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id  = it.get_global_id(0);
    int blk = id & 15;
    int m   = id >> 4;
    float x_sh = sh_gate_raw_m[m] * -1.4426950408889634f;
    if (x_sh > 80.0f) x_sh = 80.0f;
    float d_sh = 1.0f + sycl::ext::intel::esimd::exp2(simd<float, 1>(x_sh))[0];
    float r_sh = 1.0f / d_sh;
    float sh_g = r_sh + r_sh * (1.0f - d_sh * r_sh);
    simd<float, 128> total = block_load<float, 128>(y_shared_m + (size_t)m * 2048u + (size_t)blk * 128u) * sh_g;
    simd<uint32_t, 8> sl_a = block_load<uint32_t, 8>(tok_slots + (size_t)m * 8u);

    simd<float, 128> acc_cur, acc_nxt;
    simd<fp16, 128>  sv_cur, sv_nxt;
    float w_cur = 0.0f, w_nxt = 0.0f;
    load_exp_k(part_d, exp_base, grp_eid, grp_ws, uint32_t(sl_a[0]), blk, P, mb_max, acc_cur, sv_cur, w_cur);
    for (int k = 0; k < 7; ++k) {
      load_exp_k(part_d, exp_base, grp_eid, grp_ws, uint32_t(sl_a[k + 1]), blk, P, mb_max, acc_nxt, sv_nxt, w_nxt);
      fwht128(acc_cur);
      total = total + ((acc_cur * kRsqrt128) * convert<float>(sv_cur)) * w_cur;
      acc_cur = acc_nxt; sv_cur = sv_nxt; w_cur = w_nxt;
    }
    fwht128(acc_cur);
    total = total + ((acc_cur * kRsqrt128) * convert<float>(sv_cur)) * w_cur;

    if (!post4_m) {
      block_store<float, 128>(streams_m + (size_t)m * 2048u + (size_t)blk * 128u, total);
      return;
    }
    simd<float, 4> pp = block_load<float, 4>(post4_m + (size_t)m * 4u);
    // Climb 59C: 4-way overlapped streams_m loads (4x MLP before 4x block_store, 0-ULP bit-exact!)
    float* sp0 = streams_m + ((size_t)m * 4u + 0u) * 2048u + (size_t)blk * 128u;
    float* sp1 = sp0 + 2048u;
    float* sp2 = sp0 + 4096u;
    float* sp3 = sp0 + 6144u;
    simd<float, 128> sv0 = block_load<float, 128>(sp0);
    simd<float, 128> sv1 = block_load<float, 128>(sp1);
    simd<float, 128> sv2 = block_load<float, 128>(sp2);
    simd<float, 128> sv3 = block_load<float, 128>(sp3);
    block_store<float, 128>(sp0, sv0 + float(pp[0]) * total);
    block_store<float, 128>(sp1, sv1 + float(pp[1]) * total);
    block_store<float, 128>(sp2, sv2 + float(pp[2]) * total);
    block_store<float, 128>(sp3, sv3 + float(pp[3]) * total);
  }
};

// 19d. Climb 43/47C/74C: 1,940-Thread Fused Zero-VRAM K=5 LM-Head + In-Reg FWHT128 + Top-3 for M<=8 (C1)!
//      r-outer contiguous 1,280B (512+512+256B) rolling burst + 1x A load (ZERO d_part_dense, grf=128 spill=0, 0-ULP!)
//      Grid: n_blks (1940) ESIMD threads -> writes cand_val[m, n_blks * 3] directly for topk32_stage2_fast!
struct EsimdDpasK5LmTopk8 {
  const fp16*     xh_blk;
  const uint32_t* tr;
  const fp16*     svh;
  float*          cand_val;
  int32_t*        cand_idx;
  int M, K_dim, N_dim, Mp;

  static ESIMD_INLINE void decode_dpas_tile(
      const simd<uint32_t, 40>& dw_in, const simd<fp16, 128>& A, simd<float, 8 * 8 * 16>& blk128, int t) {
    using D5 = EsimdDpasStream<5, 8, 2>;
    simd<uint32_t, 40> dw = dw_in;
    simd<uint32_t, 40> dwprev;
    dwprev.template select<39, 1>(1) = dw.template select<39, 1>(0);
    dwprev[0] = dw[39];
    if constexpr (D5::PLANAR) { planarize<1, D5::D, D5::G>(dw); planarize<1, D5::D, D5::G>(dwprev); }
    simd<fp16, 256> Bv;
    D5::decode_tile_b(dw, dwprev, Bv);
    auto c = blk128.template select<128, 1>(t * 128);
    c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), Bv, A);
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    const int blk    = it.get_global_id(0);
    const int n_blks = N_dim >> 7;
    if (blk >= n_blks) return;
    const int mrows  = (M < 8) ? M : 8;
    const int tiles_n = N_dim >> 4;
    const int tk_tot  = K_dim >> 4;
    const int tile_n0 = blk * 8;

    constexpr auto tr_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    constexpr auto xh_props = properties{cache_hint_L1<cache_hint::cached>,    cache_hint_L2<cache_hint::cached>};

    // 8 tiles x [8 rows, 16 cols] = 64 GRFs + 20 GRFs rolling 1280B (512+512+256B) trellis burst + 4 GRFs A!
    simd<float, 8 * 8 * 16> blk128 = 0.0f;
    const uint32_t* p0 = tr + (size_t)tile_n0 * 40u;
    simd<uint64_t, 64> raw0 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p0 + 0u),   tr_props);
    simd<uint64_t, 64> raw1 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(p0 + 128u), tr_props);
    simd<uint64_t, 32> raw2 = block_load<uint64_t, 32>(reinterpret_cast<const uint64_t*>(p0 + 256u), tr_props);

    for (int r = 0; r < tk_tot; ++r) {
      simd<fp16, 128> A = block_load<fp16, 128>(xh_blk + (size_t)r * (size_t)Mp * 16u, xh_props);
      const uint32_t* pn = tr + ((size_t)(r + 1) * tiles_n + tile_n0) * 40u;

      simd<uint32_t, 128> u0 = raw0.template bit_cast_view<uint32_t>().read();
      simd<uint32_t, 8>   t3_lo = u0.template select<8, 1>(120).read();
      decode_dpas_tile(u0.template select<40, 1>(0).read(),  A, blk128, 0);
      decode_dpas_tile(u0.template select<40, 1>(40).read(), A, blk128, 1);
      decode_dpas_tile(u0.template select<40, 1>(80).read(), A, blk128, 2);
      if (r + 1 < tk_tot)
        raw0 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(pn + 0u), tr_props);

      simd<uint32_t, 128> u1 = raw1.template bit_cast_view<uint32_t>().read();
      simd<uint32_t, 40> dw3;
      dw3.template select<8, 1>(0)  = t3_lo;
      dw3.template select<32, 1>(8) = u1.template select<32, 1>(0).read();
      simd<uint32_t, 16> t6_lo = u1.template select<16, 1>(112).read();
      decode_dpas_tile(dw3,                                  A, blk128, 3);
      decode_dpas_tile(u1.template select<40, 1>(32).read(), A, blk128, 4);
      decode_dpas_tile(u1.template select<40, 1>(72).read(), A, blk128, 5);
      if (r + 1 < tk_tot)
        raw1 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(pn + 128u), tr_props);

      simd<uint32_t, 64> u2 = raw2.template bit_cast_view<uint32_t>().read();
      simd<uint32_t, 40> dw6;
      dw6.template select<16, 1>(0)  = t6_lo;
      dw6.template select<24, 1>(16) = u2.template select<24, 1>(0).read();
      decode_dpas_tile(dw6,                                  A, blk128, 6);
      decode_dpas_tile(u2.template select<40, 1>(24).read(), A, blk128, 7);
      if (r + 1 < tk_tot)
        raw2 = block_load<uint64_t, 32>(reinterpret_cast<const uint64_t*>(pn + 256u), tr_props);
    }
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + (size_t)blk * 128u, xh_props));
    const simd<int32_t, 128> idx128(0, 1);
    const size_t stride = (size_t)n_blks * 3u;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 128> row;
#pragma unroll
      for (int t = 0; t < 8; ++t)
        row.template select<16, 1>(t * 16) = blk128.template select<16, 1>(t * 128 + m * 16);
      fwht128(row);
      row = (row * kRsqrt128) * sv;
      size_t base = (size_t)m * stride + (size_t)blk * 3u;
#pragma unroll
      for (int pass = 0; pass < 3; ++pass) {
        float rm = sycl::ext::intel::esimd::hmax<float>(row);
        simd<int32_t, 128> cands = merge(idx128, simd<int32_t, 128>(128), row == rm);
        int32_t best_c = sycl::ext::intel::esimd::hmin<int32_t>(cands);
        row[best_c] = -1e30f;
        cand_val[base + (size_t)pass] = rm;
        cand_idx[base + (size_t)pass] = blk * 128 + best_c;
      }
    }
  }
};

// 19e. Climb 47C: 512B-Burst st.uc ESIMD LM-Head Reduce + FWHT128 + Branchless Top-4 (Replaces scattered vload4 OpenCL!)
//      Grid: 128 * M ESIMD threads (grp = id & 127, m = id >> 7) -> writes 512 cands/tok for topk32_stage2_fast!
struct EsimdLmRedTopk32 {
  const float* part;     // [P_split, M, vocab]
  const fp16*  svh;      // [vocab]
  float*       cand_val; // [M, 512]
  int32_t*     cand_idx; // [M, 512]
  int M, vocab, P_split;

  static ESIMD_INLINE void proc_blk(
      const fp16* svh, int blk, simd<float, 128>& acc, const simd<int32_t, 128>& idx128,
      float& v0, float& v1, float& v2, float& v3,
      int32_t& i0, int32_t& i1, int32_t& i2, int32_t& i3) {
    constexpr auto sv_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    uint32_t off = (uint32_t)blk * 128u;
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + off, sv_props));
    fwht128(acc);
    simd<float, 128> row = (acc * kRsqrt128) * sv;
    float r0 = sycl::ext::intel::esimd::hmax<float>(row);
    if (r0 > v3) {
      for (int pass = 0; pass < 4; ++pass) {
        float rm = (pass == 0) ? r0 : sycl::ext::intel::esimd::hmax<float>(row);
        if (rm <= v3) break;
        simd<int32_t, 128> cands = merge(idx128, simd<int32_t, 128>(128), row == rm);
        int32_t best_c = sycl::ext::intel::esimd::hmin<int32_t>(cands);
        row[best_c] = -1e30f;
        int32_t tok_id = (int32_t)off + best_c;
        bool gt0 = (rm > v0) || (rm == v0 && tok_id < i0);
        bool gt1 = (!gt0) && ((rm > v1) || (rm == v1 && tok_id < i1));
        bool gt2 = (!gt0 && !gt1) && ((rm > v2) || (rm == v2 && tok_id < i2));
        v3 = gt0 ? v2 : (gt1 ? v2 : (gt2 ? v2 : rm));
        i3 = gt0 ? i2 : (gt1 ? i2 : (gt2 ? i2 : tok_id));
        v2 = gt0 ? v1 : (gt1 ? v1 : (gt2 ? rm : v2));
        i2 = gt0 ? i1 : (gt1 ? i1 : (gt2 ? tok_id : i2));
        v1 = gt0 ? v0 : (gt1 ? rm : v1);
        i1 = gt0 ? i0 : (gt1 ? tok_id : i1);
        v0 = gt0 ? rm : v0;
        i0 = gt0 ? tok_id : i0;
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id  = it.get_global_id(0);
    int grp = id & 127;
    int m   = id >> 7;
    if (m >= M) return;
    int n_blks = vocab >> 7;
    constexpr auto st_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};

    float   v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = 0,      i1 = 0,      i2 = 0,      i3 = 0;
    const simd<int32_t, 128> idx128(0, 1);
    const size_t row_off = (size_t)m * (size_t)vocab;

    if (P_split == 1 && grp < n_blks) {
      const float* pbase = part + row_off;
      simd<uint64_t, 64> raw_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(pbase + (size_t)grp * 128u), st_props);
      for (int blk = grp; blk < n_blks; blk += 128) {
        simd<uint64_t, 64> raw_nxt;
        if (blk + 128 < n_blks)
          raw_nxt = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(pbase + (size_t)(blk + 128) * 128u), st_props);
        simd<float, 128> acc = raw_cur.bit_cast_view<float>().read();
        proc_blk(svh, blk, acc, idx128, v0, v1, v2, v3, i0, i1, i2, i3);
        raw_cur = raw_nxt;
      }
    } else {
      for (int blk = grp; blk < n_blks; blk += 128) {
        uint32_t off = (uint32_t)blk * 128u;
        simd<float, 128> acc = 0.0f;
        for (int p = 0; p < P_split; ++p) {
          const float* pp = part + ((size_t)p * (size_t)M + (size_t)m) * (size_t)vocab + off;
          simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(pp), st_props);
          acc += raw.bit_cast_view<float>().read();
        }
        proc_blk(svh, blk, acc, idx128, v0, v1, v2, v3, i0, i1, i2, i3);
      }
    }
    simd<float, 4> ov; ov[0] = v0; ov[1] = v1; ov[2] = v2; ov[3] = v3;
    simd<int32_t, 4> oi; oi[0] = i0; oi[1] = i1; oi[2] = i2; oi[3] = i3;
    size_t base = (size_t)m * 512u + (size_t)grp * 4u;
    block_store<float, 4>(cand_val + base, ov);
    block_store<int32_t, 4>(cand_idx + base, oi);
  }
};

#ifdef K_EsimdLmRedTopk32
REGISTER_K(EsimdLmRedTopk32)
#endif

#ifdef K_EsimdMoeHadGuDual
REGISTER_K(EsimdMoeHadGuDual)
#endif
#ifdef K_EsimdMoeSwigluHadd
REGISTER_K(EsimdMoeSwigluHadd)
#endif
#ifdef K_EsimdMoeCombineApply
REGISTER_K(EsimdMoeCombineApply)
#endif
#ifdef K_EsimdDpasK5LmTopk8
REGISTER_K(EsimdDpasK5LmTopk8)
#endif

// =========================================================================
// 20. Climb 46B: 32-WG Hardware pack_mask + cbit + fbl ESIMD Router Pack (40x/round!)
//     Replaces 8-WG OpenCL 256-shuffle serial loops with 256-thread (32-WG, ALL 32 Xe-cores!)
//     vectorized bitmask scan! 100.000% deterministic & 0-ULP bit-exact!
// =========================================================================
struct EsimdRouterPackCnt {
  const int32_t* in_eids;
  uint32_t*      exp_map;
  int M, mb_max;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int eid = it.get_global_id(0);
    if (eid >= 256) return;
    constexpr auto c_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    int N = M * 8;
    uint32_t cnt = 0u;
    int base = 0;
    for (; base + 128 <= N; base += 128) {
      simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(in_eids + base), c_props);
      simd<int32_t, 128> ev = raw.bit_cast_view<int32_t>().read();
#pragma unroll
      for (int q = 0; q < 4; ++q)
        cnt += sycl::ext::intel::esimd::cbit(sycl::ext::intel::esimd::pack_mask(ev.template select<32, 1>(q * 32) == eid));
    }
    for (; base < N; base += 32) {
      simd<int32_t, 32> ev = block_load<int32_t, 32>(in_eids + base, c_props);
      simd_mask<32> mk = (ev == eid);
      if (base + 32 > N) mk &= (simd<int32_t, 32>(base, 1) < N);
      cnt += sycl::ext::intel::esimd::cbit(sycl::ext::intel::esimd::pack_mask(mk));
    }
    uint32_t ng = (cnt > 0u) ? ((cnt + (uint32_t)mb_max - 1u) / (uint32_t)mb_max) : 0u;
    exp_map[eid] = (cnt << 16) | ng;
  }
};

struct EsimdRouterPackGroups {
  const int32_t* in_eids;
  const float*   in_ws;
  const uint32_t* exp_map;
  int32_t*       grp_eid;
  uint32_t*      grp_toks;
  float*         grp_ws;
  uint32_t*      grp_cnt;
  uint32_t*      out_n_grps;
  uint32_t*      tok_slots;
  int M, mb_max;

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int eid = it.get_global_id(0);
    if (eid >= 256) return;
    constexpr auto c_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
    uint32_t my_em = exp_map[eid];
    uint32_t cnt   = my_em >> 16;
    uint32_t my_ng = my_em & 0xFFFFu;
    if (cnt == 0u && eid != 0) return;

    simd<uint64_t, 64> re0 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(exp_map), c_props);
    simd<uint64_t, 64> re1 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(exp_map + 128), c_props);
    int N = M * 8;
    // Climb 66B: Hoist first 512B in_eids load concurrently with exp_map prefix-sum (40x/rnd, 0-ULP!)
    simd<uint64_t, 64> raw_e0;
    if (cnt > 0u && N >= 128)
      raw_e0 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(in_eids), c_props);
    simd<uint32_t, 128> em0 = re0.bit_cast_view<uint32_t>().read() & 0xFFFFu;
    simd<uint32_t, 128> em1 = re1.bit_cast_view<uint32_t>().read() & 0xFFFFu;
    if (eid == 0) {
      uint32_t tot = reduce<uint32_t>(em0, std::plus<>{}) + reduce<uint32_t>(em1, std::plus<>{});
      out_n_grps[0] = tot;
    }
    if (cnt == 0u) return;

    simd<int32_t, 128> idx128(0, 1);
    simd<uint32_t, 128> z0 = 0u;
    uint32_t g0 = reduce<uint32_t>(merge(em0, z0, idx128 < eid), std::plus<>{});
    if (eid > 128)
      g0 += reduce<uint32_t>(merge(em1, z0, (idx128 + 128) < eid), std::plus<>{});

    for (uint32_t kg = 0u; kg < my_ng; ++kg) {
      int rem = (int)cnt - (int)kg * mb_max;
      grp_eid[g0 + kg] = eid;
      grp_cnt[g0 + kg] = (uint32_t)((rem < mb_max) ? rem : mb_max);
    }

    uint32_t kg = 0u, t = 0u, found = 0u;
    int base = 0;
    for (; base + 128 <= N && found < cnt; base += 128) {
      simd<uint64_t, 64> raw = (base == 0) ? raw_e0
                                           : block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(in_eids + base), c_props);
      simd<int32_t, 128> ev128 = raw.bit_cast_view<int32_t>().read();
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        int qbase = base + q * 32;
        uint32_t bits = sycl::ext::intel::esimd::pack_mask(ev128.template select<32, 1>(q * 32) == eid);
        if (bits != 0u) {
          simd<float, 32> wv = block_load<float, 32>(in_ws + qbase, c_props);
          while (bits != 0u) {
            uint32_t u = sycl::ext::intel::esimd::fbl(bits);
            bits &= (bits - 1u);
            uint32_t fl = (uint32_t)qbase + u;
            uint32_t g  = g0 + kg;
            uint32_t flat_out = g * (uint32_t)mb_max + t;
            grp_toks[flat_out] = fl >> 3;
            grp_ws[flat_out]   = float(wv[u]);
            tok_slots[fl]      = (g << 8) | t;
            ++found;
            if (++t == (uint32_t)mb_max) { t = 0u; ++kg; }
          }
          if (found >= cnt) return;
        }
      }
    }
    for (; base < N && found < cnt; base += 32) {
      simd<int32_t, 32> ev = block_load<int32_t, 32>(in_eids + base, c_props);
      simd_mask<32> mk = (ev == eid);
      if (base + 32 > N) mk &= (simd<int32_t, 32>(base, 1) < N);
      uint32_t bits = sycl::ext::intel::esimd::pack_mask(mk);
      if (bits != 0u) {
        simd<float, 32> wv = block_load<float, 32>(in_ws + base, c_props);
        while (bits != 0u) {
          uint32_t u = sycl::ext::intel::esimd::fbl(bits);
          bits &= (bits - 1u);
          uint32_t fl = (uint32_t)base + u;
          uint32_t g  = g0 + kg;
          uint32_t flat_out = g * (uint32_t)mb_max + t;
          grp_toks[flat_out] = fl >> 3;
          grp_ws[flat_out]   = float(wv[u]);
          tok_slots[fl]      = (g << 8) | t;
          ++found;
          if (++t == (uint32_t)mb_max) { t = 0u; ++kg; }
        }
        if (found >= cnt) return;
      }
    }
  }
};

// Climb 68B: Zero-Atomic, Zero-Barrier 1-Pass Vectorized uint16 Bitonic Router Packer!
// Kills 40x EsimdRouterPackCnt dispatches + 40x full GPU barriers/round on ALL decode/verify batches (M <= 32, 100.000% 0-ULP!)
template <int N, int K, int J>
ESIMD_INLINE void bitonic_cmp_swap_u16(simd<uint16_t, N>& v) {
  constexpr int ROWS = N / (2 * J);
  if constexpr (ROWS == 1) {
    simd<uint16_t, N / 2> a = v.template select<N / 2, 1>(0);
    simd<uint16_t, N / 2> c = v.template select<N / 2, 1>(N / 2);
    v.template select<N / 2, 1>(0)     = sycl::ext::intel::esimd::min<uint16_t>(a, c);
    v.template select<N / 2, 1>(N / 2) = sycl::ext::intel::esimd::max<uint16_t>(a, c);
  } else {
    auto m = v.template bit_cast_view<uint16_t, ROWS, 2 * J>();
    simd<uint16_t, N / 2> a = m.template select<ROWS, 1, J, 1>(0, 0).template bit_cast_view<uint16_t>().read();
    simd<uint16_t, N / 2> c = m.template select<ROWS, 1, J, 1>(0, J).template bit_cast_view<uint16_t>().read();
    simd<uint16_t, N / 2> lo = sycl::ext::intel::esimd::min<uint16_t>(a, c);
    simd<uint16_t, N / 2> hi = sycl::ext::intel::esimd::max<uint16_t>(a, c);
    if constexpr (K == N) {
      m.template select<ROWS, 1, J, 1>(0, 0) = lo.template bit_cast_view<uint16_t, ROWS, J>();
      m.template select<ROWS, 1, J, 1>(0, J) = hi.template bit_cast_view<uint16_t, ROWS, J>();
    } else {
      constexpr uint16_t bit_r = (uint16_t)(K / (2 * J));
      simd<uint16_t, N / 2> p(0, 1);
      simd<uint16_t, N / 2> r = p / (uint16_t)J;
      simd_mask<N / 2> desc = ((r & bit_r) != (uint16_t)0u);
      simd<uint16_t, N / 2> ol = sycl::ext::intel::esimd::merge(hi, lo, desc);
      simd<uint16_t, N / 2> oh = sycl::ext::intel::esimd::merge(lo, hi, desc);
      m.template select<ROWS, 1, J, 1>(0, 0) = ol.template bit_cast_view<uint16_t, ROWS, J>();
      m.template select<ROWS, 1, J, 1>(0, J) = oh.template bit_cast_view<uint16_t, ROWS, J>();
    }
  }
}

template <int N, int K, int J>
ESIMD_INLINE void bitonic_merge_stage_u16(simd<uint16_t, N>& v) {
  bitonic_cmp_swap_u16<N, K, J>(v);
  if constexpr (J > 1) bitonic_merge_stage_u16<N, K, J / 2>(v);
}

template <int N, int K>
ESIMD_INLINE void bitonic_sort_stages_u16(simd<uint16_t, N>& v) {
  bitonic_merge_stage_u16<N, K, K / 2>(v);
  if constexpr (K < N) bitonic_sort_stages_u16<N, K * 2>(v);
}

template <int N, int D>
ESIMD_INLINE void scan_max_inclusive_u16(simd<uint16_t, N>& v) {
  simd<uint16_t, N> sh = (uint16_t)0u;
  sh.template select<N - D, 1>(D) = v.template select<N - D, 1>(0);
  v = sycl::ext::intel::esimd::max<uint16_t>(v, sh);
  if constexpr (D * 2 < N) scan_max_inclusive_u16<N, D * 2>(v);
}

template <int N, int D>
ESIMD_INLINE void scan_add_inclusive_u16(simd<uint16_t, N>& v) {
  simd<uint16_t, N> sh = (uint16_t)0u;
  sh.template select<N - D, 1>(D) = v.template select<N - D, 1>(0);
  v += sh;
  if constexpr (D * 2 < N) scan_add_inclusive_u16<N, D * 2>(v);
}

template <int N_PAD>
ESIMD_INLINE void run_router_pack_1pass(
    const int32_t* in_eids, const float* in_ws,
    int32_t* grp_eid, uint32_t* grp_toks, float* grp_ws,
    uint32_t* grp_cnt, uint32_t* out_n_grps, uint32_t* tok_slots,
    int M, int mb_max)
{
  constexpr auto c_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>};
  const int N = M * 8;
  simd<uint16_t, N_PAD> ev16;
  if constexpr (N_PAD == 64) {
    simd<uint32_t, 64> ev32 = block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(in_eids), c_props);
    ev16 = convert<uint16_t>(ev32);
  } else if constexpr (N_PAD == 128) {
    simd<uint64_t, 64> raw = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(in_eids), c_props);
    ev16 = convert<uint16_t>(raw.bit_cast_view<uint32_t>().read());
  } else {
    simd<uint64_t, 64> raw0 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(in_eids), c_props);
    simd<uint64_t, 64> raw1 = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(in_eids + 128), c_props);
    ev16.template select<128, 1>(0)   = convert<uint16_t>(raw0.bit_cast_view<uint32_t>().read());
    ev16.template select<128, 1>(128) = convert<uint16_t>(raw1.bit_cast_view<uint32_t>().read());
  }
  simd<uint16_t, N_PAD> idx(0, 1);
  simd_mask<N_PAD> valid = (idx < (uint16_t)N);
  // Key fits in uint16_t: when N == 256 valid is all-true (no sentinel); when N < 256 max valid key is 0xFFFE < 0xFFFF!
  simd<uint16_t, N_PAD> k_val = (ev16 << 8) | idx;
  simd<uint16_t, N_PAD> keys  = sycl::ext::intel::esimd::merge(k_val, simd<uint16_t, N_PAD>(0xFFFFu), valid);

  bitonic_sort_stages_u16<N_PAD, 2>(keys);

  simd<uint16_t, N_PAD> eids_s = keys >> 8;
  simd<uint16_t, N_PAD> fl_s   = keys & 0xFFu;

  simd<uint16_t, N_PAD> eids_prev = (uint16_t)0xFFFEu;
  eids_prev.template select<N_PAD - 1, 1>(1) = eids_s.template select<N_PAD - 1, 1>(0);
  simd_mask<N_PAD> is_new_e = valid & (eids_s != eids_prev);

  // Hillis-Steele inclusive max scan for expert run_start -> run_idx
  simd<uint16_t, N_PAD> rs = sycl::ext::intel::esimd::merge(idx, simd<uint16_t, N_PAD>(0u), is_new_e);
  scan_max_inclusive_u16<N_PAD, 1>(rs);
  simd<uint16_t, N_PAD> run_idx = idx - rs;

  uint16_t mb_mask = (uint16_t)(mb_max - 1);
  simd_mask<N_PAD> is_new_g = valid & ((run_idx & mb_mask) == 0);
  simd<uint16_t, N_PAD> t   = run_idx & mb_mask;

  // Hillis-Steele inclusive sum scan of is_new_g -> gid = scan - 1
  simd<uint16_t, N_PAD> ng_u = sycl::ext::intel::esimd::merge(simd<uint16_t, N_PAD>(1u), simd<uint16_t, N_PAD>(0u), is_new_g);
  uint32_t total_g = reduce<uint32_t>(ng_u, std::plus<>{});
  simd<uint16_t, N_PAD> gid = ng_u;
  scan_add_inclusive_u16<N_PAD, 1>(gid);
  gid -= (uint16_t)1u;

  simd<uint16_t, N_PAD> nxt_ng = (uint16_t)1u;
  nxt_ng.template select<N_PAD - 1, 1>(0) = ng_u.template select<N_PAD - 1, 1>(1);
  simd_mask<N_PAD> is_last_g = valid & ((idx == (uint16_t)(N - 1)) | (nxt_ng != (uint16_t)0u));

  for (int c = 0; c < N_PAD; c += 32) {
    if (c >= N) break;
    simd_mask<32> vm = valid.template select<32, 1>(c);
    simd<uint32_t, 32> fl   = convert<uint32_t>(fl_s.template select<32, 1>(c).read());
    simd<uint32_t, 32> g    = convert<uint32_t>(gid.template select<32, 1>(c).read());
    simd<uint32_t, 32> tv   = convert<uint32_t>(t.template select<32, 1>(c).read());
    simd<uint32_t, 32> evc  = convert<uint32_t>(eids_s.template select<32, 1>(c).read());
    simd<uint32_t, 32> fout = g * (uint32_t)mb_max + tv;
    simd<float, 32>    wv   = gather<float, 32>(in_ws, fl * 4u, vm);
    scatter<uint32_t, 32>(tok_slots, fl * 4u, (g << 8u) | tv, vm);
    scatter<uint32_t, 32>(grp_toks,  fout * 4u, fl >> 3u, vm);
    scatter<float, 32>(grp_ws,       fout * 4u, wv, vm);
    simd_mask<32> ngm = is_new_g.template select<32, 1>(c);
    scatter<int32_t, 32>(grp_eid,    g * 4u, convert<int32_t>(evc), ngm);
    simd_mask<32> lgm = is_last_g.template select<32, 1>(c);
    scatter<uint32_t, 32>(grp_cnt,   g * 4u, tv + 1u, lgm);
  }
  out_n_grps[0] = total_g;
}

struct EsimdRouterPack1Pass64 {
  const int32_t* in_eids; const float* in_ws;
  int32_t* grp_eid; uint32_t* grp_toks; float* grp_ws;
  uint32_t* grp_cnt; uint32_t* out_n_grps; uint32_t* tok_slots;
  int M, mb_max;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    if (it.get_global_id(0) != 0) return;
    run_router_pack_1pass<64>(in_eids, in_ws, grp_eid, grp_toks, grp_ws, grp_cnt, out_n_grps, tok_slots, M, mb_max);
  }
};

struct EsimdRouterPack1Pass128 {
  const int32_t* in_eids; const float* in_ws;
  int32_t* grp_eid; uint32_t* grp_toks; float* grp_ws;
  uint32_t* grp_cnt; uint32_t* out_n_grps; uint32_t* tok_slots;
  int M, mb_max;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    if (it.get_global_id(0) != 0) return;
    run_router_pack_1pass<128>(in_eids, in_ws, grp_eid, grp_toks, grp_ws, grp_cnt, out_n_grps, tok_slots, M, mb_max);
  }
};

struct EsimdRouterPack1Pass256 {
  const int32_t* in_eids; const float* in_ws;
  int32_t* grp_eid; uint32_t* grp_toks; float* grp_ws;
  uint32_t* grp_cnt; uint32_t* out_n_grps; uint32_t* tok_slots;
  int M, mb_max;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    if (it.get_global_id(0) != 0) return;
    run_router_pack_1pass<256>(in_eids, in_ws, grp_eid, grp_toks, grp_ws, grp_cnt, out_n_grps, tok_slots, M, mb_max);
  }
};

#ifdef K_EsimdRouterPackCnt
REGISTER_K(EsimdRouterPackCnt)
#endif
#ifdef K_EsimdRouterPackGroups
REGISTER_K(EsimdRouterPackGroups)
#endif
#ifdef K_EsimdRouterPack1Pass64
REGISTER_K(EsimdRouterPack1Pass64)
#endif
#ifdef K_EsimdRouterPack1Pass128
REGISTER_K(EsimdRouterPack1Pass128)
#endif
#ifdef K_EsimdRouterPack1Pass256
REGISTER_K(EsimdRouterPack1Pass256)
#endif

// =========================================================================
// 21. Climb 59C: 512B-Burst st.uc ESIMD FP16 TopK Stage-1 (Replaces OpenCL topk32_stage1_f16 -> 512 cands vs 3072!)
//      Grid: 128 * M ESIMD threads (grp = id & 127, m = id >> 7) -> feeds topk32_stage2_fast(..., 512)!
// =========================================================================
struct EsimdTopk1F16 {
  const fp16* logits_h; // [M, vocab]
  float*      cand_val; // [M, 512]
  int32_t*    cand_idx; // [M, 512]
  int M, vocab;

  static ESIMD_INLINE void proc_128(
      simd<float, 128> row, uint32_t off, const simd<int32_t, 128>& idx128,
      float& v0, float& v1, float& v2, float& v3,
      int32_t& i0, int32_t& i1, int32_t& i2, int32_t& i3) {
    float r0 = sycl::ext::intel::esimd::hmax<float>(row);
    if (r0 > v3) {
      for (int pass = 0; pass < 4; ++pass) {
        float rm = (pass == 0) ? r0 : sycl::ext::intel::esimd::hmax<float>(row);
        if (rm <= v3) break;
        simd<int32_t, 128> cands = merge(idx128, simd<int32_t, 128>(128), row == rm);
        int32_t best_c = sycl::ext::intel::esimd::hmin<int32_t>(cands);
        row[best_c] = -1e30f;
        int32_t tok_id = (int32_t)off + best_c;
        bool gt0 = (rm > v0) || (rm == v0 && tok_id < i0);
        bool gt1 = (!gt0) && ((rm > v1) || (rm == v1 && tok_id < i1));
        bool gt2 = (!gt0 && !gt1) && ((rm > v2) || (rm == v2 && tok_id < i2));
        v3 = gt0 ? v2 : (gt1 ? v2 : (gt2 ? v2 : rm));
        i3 = gt0 ? i2 : (gt1 ? i2 : (gt2 ? i2 : tok_id));
        v2 = gt0 ? v1 : (gt1 ? v1 : (gt2 ? rm : v2));
        i2 = gt0 ? i1 : (gt1 ? i1 : (gt2 ? tok_id : i2));
        v1 = gt0 ? v0 : (gt1 ? rm : v1);
        i1 = gt0 ? i0 : (gt1 ? tok_id : i1);
        v0 = gt0 ? rm : v0;
        i0 = gt0 ? tok_id : i0;
      }
    }
  }

  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id  = it.get_global_id(0);
    int grp = id & 127;
    int m   = id >> 7;
    if (m >= M) return;
    int n_blks256 = vocab >> 8;
    constexpr auto st_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<cache_hint::uncached>};
    float   v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = 0,      i1 = 0,      i2 = 0,      i3 = 0;
    const simd<int32_t, 128> idx128(0, 1);
    const fp16* rbase = logits_h + (size_t)m * (size_t)vocab;

    if (grp < n_blks256) {
      simd<uint64_t, 64> raw_cur = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(rbase + (size_t)grp * 256u), st_props);
      for (int blk = grp; blk < n_blks256; blk += 128) {
        simd<uint64_t, 64> raw_nxt;
        if (blk + 128 < n_blks256)
          raw_nxt = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t*>(rbase + (size_t)(blk + 128) * 256u), st_props);
        simd<fp16, 256> vh = raw_cur.bit_cast_view<fp16>().read();
        uint32_t off = (uint32_t)blk * 256u;
        proc_128(convert<float>(vh.template select<128, 1>(0).read()),   off,        idx128, v0, v1, v2, v3, i0, i1, i2, i3);
        proc_128(convert<float>(vh.template select<128, 1>(128).read()), off + 128u, idx128, v0, v1, v2, v3, i0, i1, i2, i3);
        raw_cur = raw_nxt;
      }
    }
    if ((vocab & 255) == 128 && grp == 0) {
      uint32_t off = (uint32_t)n_blks256 * 256u;
      simd<fp16, 128> vh = block_load<fp16, 128>(rbase + off, st_props);
      proc_128(convert<float>(vh), off, idx128, v0, v1, v2, v3, i0, i1, i2, i3);
    }
    simd<float, 4> ov; ov[0] = v0; ov[1] = v1; ov[2] = v2; ov[3] = v3;
    simd<int32_t, 4> oi; oi[0] = i0; oi[1] = i1; oi[2] = i2; oi[3] = i3;
    size_t base = (size_t)m * 512u + (size_t)grp * 4u;
    block_store<float, 4>(cand_val + base, ov);
    block_store<int32_t, 4>(cand_idx + base, oi);
  }
};

#ifdef K_EsimdTopk1F16
REGISTER_K(EsimdTopk1F16)
#endif

// =========================================================================
// 22. Climb 72: Zero-Straggler Concurrent HC Inject + Pure L1-I-Shrunk HcDown32 + 8x512B ESIMD GrRedSiluI8Inj!
// =========================================================================
struct EsimdHcInjF16 {
  const fp16* W_inj; const fp16* X_f16; float* Y_inj;
  int M, K_dim, P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int m_blks = (M + 7) >> 3;
    int mb  = id % m_blks;
    int pid = id / m_blks;
    int m0  = mb * 8;
    if (m0 >= M || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 8) mrows = 8;
    const int k32_tot = K_dim >> 5;
    const int k0_s = ((k32_tot * pid) / P_split) << 5;
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;
    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W_inj);
    const unsigned k_f16_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned m_rows_m1 = (unsigned)(M - 1);
    simd<float, 8 * 16> acc = 0.0f;
    if (k0_s < k0_e) {
      int kx0 = k0_s >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::cached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0, 0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::cached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kx0 + 8, 0);
      simd<fp16, 256> a01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0_s, m0);
      int k0_last = k0_e - 32;
      for (int k0 = k0_s; k0 < k0_last; k0 += 32) {
        int kxn = (k0 + 32) >> 1;
        simd<uint32_t, 128> b0_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::cached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn, 0);
        simd<uint32_t, 128> b1_n = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false, cache_hint::streaming, cache_hint::cached>(W32, k_f16_bytes_m1, 3u, k_f16_bytes_m1, kxn + 8, 0);
        simd<fp16, 256> a01_n = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false, cache_hint::cached, cache_hint::cached>(X_f16, k_f16_bytes_m1, m_rows_m1, k_f16_bytes_m1, k0 + 32, m0);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, B0, a01.template select<128, 1>(0).read());
        acc = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, a01.template select<128, 1>(128).read());
        b0 = b0_n; b1 = b1_n; a01 = a01_n;
      }
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(acc, B0, a01.template select<128, 1>(0).read());
      acc = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, a01.template select<128, 1>(128).read());
    }
    float* Ydst = Y_inj + (size_t)pid * (size_t)M * 4u;
    for (int m = 0; m < mrows; ++m)
      block_store<float, 4>(Ydst + (size_t)(m0 + m) * 4u, acc.template select<4, 1>(m * 16));
  }
};

#define DEF_HC_DOWN32(NAME, WL2) \
struct NAME { \
  const int8_t* W_i8; const float* W_sc; \
  const int8_t* X_i8; const float* X_sc; \
  float* Y; int M, K_dim, N_dim, P_split; \
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { \
    int id = it.get_global_id(0); \
    int n_tiles = N_dim >> 4; \
    int m_blks  = (M + 31) >> 5; \
    int nt  = id % n_tiles; \
    int rem = id / n_tiles; \
    int mb  = rem % m_blks; \
    int pid = rem / m_blks; \
    int m0  = mb * 32; \
    if (m0 >= M || pid >= P_split) return; \
    int mrows = M - m0; if (mrows > 32) mrows = 32; \
    const int k32_tot = K_dim >> 5; \
    const int k0_s = ((k32_tot * pid) / P_split) << 5; \
    const int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5; \
    const unsigned m_rows_m1 = (unsigned)(M - 1); \
    const unsigned k_bytes_m1 = (unsigned)(K_dim - 1); \
    const uint64_t* W64 = reinterpret_cast<const uint64_t*>(W_i8) + (size_t)nt * (size_t)k32_tot * 64u; \
    const uint32_t* X32 = reinterpret_cast<const uint32_t*>(X_i8); \
    int n0 = nt * 16; \
    constexpr auto w_props = properties{cache_hint_L1<cache_hint::streaming>, cache_hint_L2<WL2>}; \
    constexpr auto x_props = properties{cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>}; \
    simd<int32_t, 32 * 16> gacc = 0; \
    int h = (pid * 4) / P_split; \
    simd<float, 16> wsc; \
    simd<float, 64> xsc01; \
    simd<float, 64> xsc23; \
    bool sc_loaded = false; \
    auto dpas_step32_pp = [&](simd<uint64_t, 64>& bw, simd<uint32_t, 128>& aw01, int k0_pos, int k0_nxt, bool load_nxt) SYCL_ESIMD_FUNCTION __attribute__((always_inline)) { \
      simd<uint32_t, 128> aw23; \
      if (mrows > 16) aw23 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_pos >> 2, m0 + 16); \
      simd<int8_t, 512> B = bw.template bit_cast_view<int8_t>().read(); \
      { \
        simd<int8_t, 512> A01 = aw01.template bit_cast_view<int8_t>().read(); \
        { auto c = gacc.template select<128, 1>(0); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(0).read()); } \
        if (mrows > 8) { auto c = gacc.template select<128, 1>(128); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A01.template select<256, 1>(256).read()); } \
      } \
      if (load_nxt) aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_nxt >> 2, m0); \
      if (mrows > 16) { \
        simd<int8_t, 512> A23 = aw23.template bit_cast_view<int8_t>().read(); \
        { auto c = gacc.template select<128, 1>(256); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(0).read()); } \
        if (mrows > 24) { auto c = gacc.template select<128, 1>(384); c = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(simd<int32_t, 128>(c), B, A23.template select<256, 1>(256).read()); } \
      } \
    }; \
    if (k0_s < k0_e) { \
      int k_rem = (k0_e - k0_s) >> 5; \
      if (k_rem >= 4 && (k_rem & 3) == 0) { \
        /* Climb 77: 4-deep rotating-register W_i8 prefetch + aw01/aw23 ping-pong + hoisted scales (0-ULP!) */ \
        int k_idx = k0_s >> 5; \
        simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 0) * 64u, w_props); \
        simd<uint64_t, 64> bw1 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 1) * 64u, w_props); \
        simd<uint64_t, 64> bw2 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 2) * 64u, w_props); \
        simd<uint64_t, 64> bw3 = block_load<uint64_t, 64>(W64 + (size_t)(k_idx + 3) * 64u, w_props); \
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0); \
        int k0_lim = k0_e - 128; \
        for (int k0 = k0_s; k0 < k0_lim; k0 += 128) { \
          int ki = k0 >> 5; \
          dpas_step32_pp(bw0, aw01, k0,      k0 + 32,  true); bw0 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 4) * 64u, w_props); \
          dpas_step32_pp(bw1, aw01, k0 + 32, k0 + 64,  true); bw1 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 5) * 64u, w_props); \
          dpas_step32_pp(bw2, aw01, k0 + 64, k0 + 96,  true); bw2 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 6) * 64u, w_props); \
          dpas_step32_pp(bw3, aw01, k0 + 96, k0 + 128, true); bw3 = block_load<uint64_t, 64>(W64 + (size_t)(ki + 7) * 64u, w_props); \
        } \
        wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0); \
        xsc01 = block_load<float, 64>(X_sc + (size_t)m0 * 4u, x_props); \
        if (mrows > 16) xsc23 = block_load<float, 64>(X_sc + (size_t)(m0 + 16) * 4u, x_props); \
        sc_loaded = true; \
        dpas_step32_pp(bw0, aw01, k0_lim,      k0_lim + 32, true); \
        dpas_step32_pp(bw1, aw01, k0_lim + 32, k0_lim + 64, true); \
        dpas_step32_pp(bw2, aw01, k0_lim + 64, k0_lim + 96, true); \
        dpas_step32_pp(bw3, aw01, k0_lim + 96, 0,           false); \
      } else { \
        simd<uint32_t, 128> aw01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, false, false, cache_hint::cached, cache_hint::cached>(X32, k_bytes_m1, m_rows_m1, k_bytes_m1, k0_s >> 2, m0); \
        for (int k0 = k0_s; k0 < k0_e; k0 += 32) { \
          simd<uint64_t, 64> bw0 = block_load<uint64_t, 64>(W64 + (size_t)(k0 >> 5) * 64u, w_props); \
          dpas_step32_pp(bw0, aw01, k0, k0 + 32, (k0 + 32) < k0_e); \
        } \
      } \
    } \
    if (!sc_loaded) { \
      wsc = block_load<float, 16>(W_sc + (size_t)h * (size_t)N_dim + n0); \
      xsc01 = block_load<float, 64>(X_sc + (size_t)m0 * 4u, x_props); \
      if (mrows > 16) xsc23 = block_load<float, 64>(X_sc + (size_t)(m0 + 16) * 4u, x_props); \
    } \
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim; \
    int mr01 = (mrows < 16) ? mrows : 16; \
    for (int m = 0; m < mr01; ++m) { \
      float xs = xsc01[m * 4 + h]; \
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, \
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs)); \
    } \
    for (int m = 16; m < mrows; ++m) { \
      float xs = xsc23[(m - 16) * 4 + h]; \
      block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, \
                             convert<float>(gacc.template select<16, 1>(m * 16).read()) * (wsc * xs)); \
    } \
  } \
};
DEF_HC_DOWN32(EsimdInt82DGemm32x16HcDown,    cache_hint::uncached)
DEF_HC_DOWN32(EsimdInt82DGemm32x16HcDownL2C, cache_hint::cached)

#ifdef K_EsimdGrUpMixInt82D32x16Split4L2C
REGISTER_K(EsimdGrUpMixInt82D32x16Split4L2C)
#endif
#ifdef K_EsimdHcInjF16
REGISTER_K(EsimdHcInjF16)
#endif
#ifdef K_EsimdInt82DGemm32x16HcDown
REGISTER_K(EsimdInt82DGemm32x16HcDown)
#endif
#ifdef K_EsimdInt82DGemm32x16HcDownL2C
REGISTER_K(EsimdInt82DGemm32x16HcDownL2C)
#endif
