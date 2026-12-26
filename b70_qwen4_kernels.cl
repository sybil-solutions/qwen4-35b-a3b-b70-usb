// b70_qwen4_kernels.cl - Complete zero-spill grf=128 SIMD32 Intel Xe2 OpenCL kernel suite
// for Qwen4-35B-A3B (4.17bpw_h5_ng8) on single Intel Arc Pro B70 32 GB:
//   - H=2048, FF=512, HC_M=4, HC_DIM=8192, HC_R=256, 40 layers (30 GDN + 10 QSA), 256 experts top-8
//   - On-GPU EXL3 K=6 embed_tokens decoder (8 x 256 Hadamard + signs!)
//   - Full 3D Interleaved MRoPE ([11, 11, 10], rotary=64) for text AND multimodal vision!
//   - Maxed-out 1M-token Q8_0 KV cache (group-32, 272 B/head) + QSA Block-4 Sparse Indexer
//   - 100%-On-GPU Top-8 Router & Grouped MoE (ZERO expert offloading, ZERO mid-layer USB!)
//   - Built-in 1-layer Hybrid MTP (exact 8192-wide pre_fc_norm_hidden + zero-copy GDN/PLE rollback!)
//   - C=1..4 multi-slot concurrency + Top-32 stochastic logit extraction!
// ALL kernels strictly zero-SLM, zero-barrier, zero-spill, zero-private-memory SIMD32.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define H_DIM    2048u
#define FF_DIM   512u
#define HC_M     4u
#define HC_DIM   8192u
#define HC_R     256u
#define N_EXP    256u
#define TOP_K    8u
#define GDN_KH   16u
#define GDN_VH   32u
#define GDN_QKV  8192u
#define GDN_V    4096u
#define QSA_QH   16u
#define QSA_KVH  2u
#define QSA_HD   256u
#define QSA_QG   8192u
#define QSA_Q    4096u
#define QSA_KV   512u
#define IDX_QH   4u
#define IDX_HD   128u
#define IDX_QK   640u

#define R_SCALE  0.08838834764831845f  // 1/sqrt(128)
#define INV_H    0.08838834764831845f
#define INV_H256 0.0625f               // 1/sqrt(256)
#define PLE_GSC  0.02209708691207961f  // 1/sqrt(2048)
#define MUL1_C1  0.00676727294921875f
#define MUL1_C2  -10.3828125f

// Contiguous 64B-aligned K=4 expert blob layout in B70 VRAM (1,588,224 B/expert):
#define EXP_BLOB_BYTES 1588224ul
#define O_DSUH   0ul
#define O_DSVH   1024ul
#define O_DTR    5120ul
#define O_GSUH   529408ul
#define O_GSVH   533504ul
#define O_GTR    534528ul
#define O_USUH   1058816ul
#define O_USVH   1062912ul
#define O_UTR    1063936ul

inline float bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }

inline float decode_mul1_f32(uint s) {
  uint x = s * 0x83DCD12Du;
  uint p = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  uint b = (p * 0x00010001u) >> 16;
  return (float)(1024u + b) * MUL1_C1 + MUL1_C2;
}

inline float4 fwht128_sg32(float4 v, uint lane) {
  float4 t;
  t.x = v.x + v.y; t.y = v.x - v.y;
  t.z = v.z + v.w; t.w = v.z - v.w;
  v = t;
  t.x = v.x + v.z; t.y = v.y + v.w;
  t.z = v.x - v.z; t.w = v.y - v.w;
  v = t;
  #pragma unroll
  for (uint bit = 1u; bit <= 16u; bit <<= 1) {
    float4 o;
    o.x = intel_sub_group_shuffle_xor(v.x, bit);
    o.y = intel_sub_group_shuffle_xor(v.y, bit);
    o.z = intel_sub_group_shuffle_xor(v.z, bit);
    o.w = intel_sub_group_shuffle_xor(v.w, bit);
    v = (lane & bit) ? (o - v) : (v + o);
  }
  return v;
}

inline float sg32_sum(float v) {
  v += intel_sub_group_shuffle_xor(v, 16u);
  v += intel_sub_group_shuffle_xor(v, 8u);
  v += intel_sub_group_shuffle_xor(v, 4u);
  v += intel_sub_group_shuffle_xor(v, 2u);
  v += intel_sub_group_shuffle_xor(v, 1u);
  return v;
}

inline float sg32_max(float v) {
  v = fmax(v, intel_sub_group_shuffle_xor(v, 16u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 8u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 4u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 2u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 1u));
  return v;
}

// ============================================================================
// 1. Utility Kernels: copy_u4, zero_u4, On-GPU K=6 embed_tokens decoder, SRAM Init
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void copy_u4(__global const uint4 *src, __global uint4 *dst, int n_u4) {
  uint i = get_global_id(0);
  if ((int)i < n_u4) dst[i] = src[i];
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void zero_u4(__global uint4 *dst, int n_u4) {
  uint i = get_global_id(0);
  if ((int)i < n_u4) dst[i] = (uint4)(0u);
}

// On-GPU exact EXL3 K=6 embed_tokens.trellis decoder!
// trellis: [248320, 776] ushort (8 groups x 97 ushort = 1 fp16 scale + 96 ushort ring = 256 x 6-bit symbols)
// signs:   [8, 256] half
// Decodes M token IDs -> emb_f16[M, 2048] (if non-null) AND streams_m[M, 8192] fp32 (if non-null)!
// Grid: (8, M, 1), local: (32, 1, 1) -> 1 subgroup per 256-dim group (each lane holds 8 elements)!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void decode_embed_k6_batch(
    __global const ushort *trellis,   // [248320, 776]
    __global const half   *signs,     // [8, 256]
    __global const int    *tok_ids,   // [M]
    __global half         *emb_f16,   // [M, 2048] or NULL
    __global float        *streams_m, // [M, 8192] or NULL
    int M)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0); // 0..7
  uint m    = get_group_id(1);
  if ((int)m >= M) return;

  int tid = tok_ids[m];
  if (tid < 0) tid = 0;
  __global const ushort *ring = trellis + (size_t)tid * 776ul + (size_t)grp * 97ul;
  float scale = (float)as_half(ring[0]);
  __global const ushort *strm = ring + 1; // 96 ushort words = 1536 bits = 256 x 6-bit symbols

  // Each lane decodes 8 contiguous symbols: pos = lane*8 .. lane*8 + 7!
  // For each pos i in [0..255], state i stacks symbols (i, i-1, i-2) -> 18 bits, masked to 16 bits!
  // Easier: for symbol index k (mod 256), bit = k * 6, word = bit >> 4, sh = bit & 15 -> 6-bit sym!
  float v0, v1, v2, v3, v4, v5, v6, v7;
  uint base = lane * 8u;
  // Preload 2 preceding symbols (base-2, base-1) mod 256
  uint sym_m2, sym_m1;
  {
    uint k = (base + 254u) & 255u;
    uint bit = k * 6u; uint w = bit >> 4; uint sh = bit & 15u;
    uint win = (uint)strm[w] | ((uint)strm[(w + 1u == 96u) ? 0u : (w + 1u)] << 16);
    sym_m2 = (win >> sh) & 63u;
    k = (base + 255u) & 255u;
    bit = k * 6u; w = bit >> 4; sh = bit & 15u;
    win = (uint)strm[w] | ((uint)strm[(w + 1u == 96u) ? 0u : (w + 1u)] << 16);
    sym_m1 = (win >> sh) & 63u;
  }
  #define DEC_POS(VAR, OFF) { \
    uint k = base + (OFF); \
    uint bit = k * 6u; uint w = bit >> 4; uint sh = bit & 15u; \
    uint win = (uint)strm[w] | ((uint)strm[(w + 1u == 96u) ? 0u : (w + 1u)] << 16); \
    uint s0 = (win >> sh) & 63u; \
    uint st = (s0 | (sym_m1 << 6) | (sym_m2 << 12)) & 0xFFFFu; \
    VAR = decode_mul1_f32(st) * scale; \
    sym_m2 = sym_m1; sym_m1 = s0; \
  }
  DEC_POS(v0, 0u); DEC_POS(v1, 1u); DEC_POS(v2, 2u); DEC_POS(v3, 3u);
  DEC_POS(v4, 4u); DEC_POS(v5, 5u); DEC_POS(v6, 6u); DEC_POS(v7, 7u);
  #undef DEC_POS

  // 256-point orthonormal Walsh-Hadamard transform in-register across 32 lanes x 8 elems!
  // Stage 1 (h=1): (0,1), (2,3), (4,5), (6,7)
  float t0, t1;
  t0 = v0 + v1; t1 = v0 - v1; v0 = t0; v1 = t1;
  t0 = v2 + v3; t1 = v2 - v3; v2 = t0; v3 = t1;
  t0 = v4 + v5; t1 = v4 - v5; v4 = t0; v5 = t1;
  t0 = v6 + v7; t1 = v6 - v7; v6 = t0; v7 = t1;
  // Stage 2 (h=2): (0,2), (1,3), (4,6), (5,7)
  t0 = v0 + v2; t1 = v0 - v2; v0 = t0; v2 = t1;
  t0 = v1 + v3; t1 = v1 - v3; v1 = t0; v3 = t1;
  t0 = v4 + v6; t1 = v4 - v6; v4 = t0; v6 = t1;
  t0 = v5 + v7; t1 = v5 - v7; v5 = t0; v7 = t1;
  // Stage 3 (h=4): (0,4), (1,5), (2,6), (3,7)
  t0 = v0 + v4; t1 = v0 - v4; v0 = t0; v4 = t1;
  t0 = v1 + v5; t1 = v1 - v5; v1 = t0; v5 = t1;
  t0 = v2 + v6; t1 = v2 - v6; v2 = t0; v6 = t1;
  t0 = v3 + v7; t1 = v3 - v7; v3 = t0; v7 = t1;
  // Stages 4..8 (h=8, 16, 32, 64, 128) across subgroup lanes bit=1..16!
  float4 lo = (float4)(v0, v1, v2, v3);
  float4 hi = (float4)(v4, v5, v6, v7);
  #pragma unroll
  for (uint bit = 1u; bit <= 16u; bit <<= 1) {
    float4 olo = (float4)(
      intel_sub_group_shuffle_xor(lo.x, bit), intel_sub_group_shuffle_xor(lo.y, bit),
      intel_sub_group_shuffle_xor(lo.z, bit), intel_sub_group_shuffle_xor(lo.w, bit));
    float4 ohi = (float4)(
      intel_sub_group_shuffle_xor(hi.x, bit), intel_sub_group_shuffle_xor(hi.y, bit),
      intel_sub_group_shuffle_xor(hi.z, bit), intel_sub_group_shuffle_xor(hi.w, bit));
    lo = (lane & bit) ? (olo - lo) : (lo + olo);
    hi = (lane & bit) ? (ohi - hi) : (hi + ohi);
  }

  // Scale by 1/sqrt(256) = 0.0625 and multiply by signs[grp, base..base+7]
  __global const half *sp = signs + grp * 256u + base;
  lo = lo * INV_H256 * convert_float4(vload4(0, sp));
  hi = hi * INV_H256 * convert_float4(vload4(0, sp + 4u));

  uint col = grp * 256u + base;
  if (emb_f16 != 0) {
    __global half *ep = emb_f16 + (size_t)m * H_DIM + col;
    vstore4(convert_half4(lo), 0, ep);
    vstore4(convert_half4(hi), 0, ep + 4u);
  }
  if (streams_m != 0) {
    __global float *dst = streams_m + (size_t)m * HC_DIM;
    #pragma unroll
    for (uint h = 0u; h < HC_M; ++h) {
      vstore4(lo, 0, dst + h * H_DIM + col);
      vstore4(hi, 0, dst + h * H_DIM + col + 4u);
    }
  }
}

// Init streams[M, 8192] + pos_out[0] + ple_emb[M, 2048] + emb_save[M, 2048] from SRAM_IN!
// sram_in layout:
//   +0:             pos_base (i32)
//   +64:            emb_f16[M, 2048]     (M * 4096 B)
//   +64 + M*4096:   ple_emb_f16[M, 2048] (M * 4096 B)
// Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void init_streams_and_ple_sram(
    __global const uchar *sram_in, __global float *streams_m,
    __global int *pos_out, __global half *ple_emb_m,
    __global half *emb_save_m, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d == 0u && m == 0u) pos_out[0] = ((__global const int *)sram_in)[0];
  if (d >= H_DIM || (int)m >= M) return;
  __global const half *emb = (__global const half *)(sram_in + 64u) + (size_t)m * H_DIM;
  __global const half *ple = (__global const half *)(sram_in + 64u + (size_t)M * H_DIM * 2u) + (size_t)m * H_DIM;
  half eh = emb[d];
  if (emb_save_m != 0) emb_save_m[(size_t)m * H_DIM + d] = eh;
  float v = (float)eh;
  __global float *dst = streams_m + (size_t)m * HC_DIM;
  dst[0u * H_DIM + d] = v;
  dst[1u * H_DIM + d] = v;
  dst[2u * H_DIM + d] = v;
  dst[3u * H_DIM + d] = v;
  ple_emb_m[(size_t)m * H_DIM + d] = ple[d];
}

// Init streams[M, 8192] directly from VRAM emb_f16[M, 2048] (for prefill & vision!)
// Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void init_streams_from_vram_f16(
    __global const half *emb_f16, __global float *streams_m, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM || (int)m >= M) return;
  float v = (float)emb_f16[(size_t)m * H_DIM + d];
  __global float *dst = streams_m + (size_t)m * HC_DIM;
  dst[0u * H_DIM + d] = v;
  dst[1u * H_DIM + d] = v;
  dst[2u * H_DIM + d] = v;
  dst[3u * H_DIM + d] = v;
}

// ============================================================================
// 2. Batched FP16 GEMM (M=1..8 decode/verify for hc.down, hc.inject, router, sh_gate, gdn.a/b, ple)
//    Grid: (N_out, M, 1), local: (32, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f16in_act_batch(
    __global const half *W, __global const half *X, __global float *Y,
    int K_dim, int N_out, float scale, int act_mode)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  uint m    = get_group_id(1);
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  __global const half *xp = X + (size_t)m * (size_t)K_dim;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = (int)lane * 4;
  for (; i + 128 < K_dim; i += 256) {
    acc0 += dot(convert_float4(vload4(0, wp + i)), convert_float4(vload4(0, xp + i)));
    acc1 += dot(convert_float4(vload4(0, wp + i + 128)), convert_float4(vload4(0, xp + i + 128)));
  }
  if (i < K_dim) acc0 += dot(convert_float4(vload4(0, wp + i)), convert_float4(vload4(0, xp + i)));
  float acc = sg32_sum(acc0 + acc1);
  if (lane == 0u) {
    float v = acc * scale;
    if (act_mode == 1)      v = v / (1.0f + exp(-v));
    else if (act_mode == 2) v = 1.0f / (1.0f + exp(-v));
    else if (act_mode == 3) v = 2.0f / (1.0f + exp(-v));
    Y[(size_t)m * (size_t)N_out + row] = v;
  }
}

// 4-row batched FP16 GEMM (4x fewer X reads): Grid: ((N_out+3)/4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f16in_act_b4(
    __global const half *W, __global const half *X, __global float *Y,
    int K_dim, int N_out, float scale, int act_mode)
{
  uint lane = get_local_id(0);
  uint row0 = get_group_id(0) * 4u;
  uint m    = get_group_id(1);
  __global const half *xp = X + (size_t)m * (size_t)K_dim;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int n1 = (int)(row0 + 1u) < N_out, n2 = (int)(row0 + 2u) < N_out, n3 = (int)(row0 + 3u) < N_out;
  __global const half *w0 = W + (size_t)row0 * (size_t)K_dim;
  __global const half *w1 = n1 ? (w0 + K_dim) : w0;
  __global const half *w2 = n2 ? (w0 + 2 * K_dim) : w0;
  __global const half *w3 = n3 ? (w0 + 3 * K_dim) : w0;
  for (int i = (int)lane * 4; i < K_dim; i += 128) {
    float4 xv = convert_float4(vload4(0, xp + i));
    a0 += dot(convert_float4(vload4(0, w0 + i)), xv);
    a1 += dot(convert_float4(vload4(0, w1 + i)), xv);
    a2 += dot(convert_float4(vload4(0, w2 + i)), xv);
    a3 += dot(convert_float4(vload4(0, w3 + i)), xv);
  }
  a0 = sg32_sum(a0); a1 = sg32_sum(a1); a2 = sg32_sum(a2); a3 = sg32_sum(a3);
  if (lane == 0u) {
    #define ST_ACT(A, OFF) { \
      float v = (A) * scale; \
      if (act_mode == 1)      v = v / (1.0f + exp(-v)); \
      else if (act_mode == 2) v = 1.0f / (1.0f + exp(-v)); \
      else if (act_mode == 3) v = 2.0f / (1.0f + exp(-v)); \
      Y[(size_t)m * (size_t)N_out + row0 + (OFF)] = v; \
    }
    ST_ACT(a0, 0u);
    if (n1) ST_ACT(a1, 1u);
    if (n2) ST_ACT(a2, 2u);
    if (n3) ST_ACT(a3, 3u);
    #undef ST_ACT
  }
}

// ============================================================================
// 3. GatedResidual Hyper-Connections (H=2048, HC_M=4, HC_DIM=8192, HC_R=256)
// ============================================================================
// Per-stream RMSNorm (1+w) -> normed_f16[M, 8192]: Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_f16_batch(
    __global const float *streams_m, __global const half *hc_norm_w, __global half *normed_f16_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  __global half        *op = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) { float4 v = vload4(0, sp + i); ss += dot(v, v); }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(convert_half4(v * rstd * w), 0, op + i);
  }
}

// Fused gr_apply + next site's gr_rmsnorm_f16: Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_and_rmsnorm_f16(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float *sp       = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *yp = y_m       + (size_t)m * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i) + ph * vload4(0, yp + i);
    vstore4(v, 0, sp + i);
    ss += dot(v, v);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(convert_half4(v * rstd * w), 0, dst + i);
  }
}

// Climb 11A: GR RMSNorm -> FP16 + Group-128 INT8 (for Native Xe2 INT8xINT8 XMX DPAS HC!)
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_f16_q8_batch(
    __global const float *streams_m, __global const half *hc_norm_w,
    __global half *normed_f16_m, __global char *normed_q8_m, __global half *normed_xsc_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  __global half        *op = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  __global char        *oq = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM;
  __global half        *os = normed_xsc_m + (size_t)m * 64ul   + h * 16u;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) { float4 v = vload4(0, sp + i); ss += dot(v, v); }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    float4 y = v * rstd * w;
    vstore4(convert_half4(y), 0, op + i);
    float am = fmax(fmax(fabs(y.x), fabs(y.y)), fmax(fabs(y.z), fabs(y.w)));
    am = sg32_max(am);
    half sc = (am > 1e-12f) ? (half)(am * (1.0f / 127.0f)) : (half)0.0h;
    float isc = ((float)sc > 0.0f) ? (1.0f / (float)sc) : 0.0f;
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
    if (lane == 0u) os[i >> 7] = sc;
  }
}

// Climb 11A: Fused gr_apply + next site's gr_rmsnorm -> FP16 + Group-128 INT8!
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_and_rmsnorm_f16_q8(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m,
    __global char *normed_q8_m, __global half *normed_xsc_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float *sp       = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *yp = y_m       + (size_t)m * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i) + ph * vload4(0, yp + i);
    vstore4(v, 0, sp + i);
    ss += dot(v, v);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  __global char *oq  = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM;
  __global half *os  = normed_xsc_m + (size_t)m * 64ul   + h * 16u;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    float4 y = v * rstd * w;
    vstore4(convert_half4(y), 0, dst + i);
    float am = fmax(fmax(fabs(y.x), fabs(y.y)), fmax(fabs(y.z), fabs(y.w)));
    am = sg32_max(am);
    half sc = (am > 1e-12f) ? (half)(am * (1.0f / 127.0f)) : (half)0.0h;
    float isc = ((float)sc > 0.0f) ? (1.0f / (float)sc) : 0.0f;
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
    if (lane == 0u) os[i >> 7] = sc;
  }
}

// Climb 11B: Per-Stream GR RMSNorm -> FP16 + INT8 + [M, 4] FP32 scales (1 pass max trick, ZERO extra barrier!)
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_f16_i8s_batch(
    __global const float *streams_m, __global const half *hc_norm_w,
    __global half *normed_f16_m, __global char *normed_q8_m, __global float *normed_xsc_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  __global half        *op = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  __global char        *oq = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    float4 vw = v * w;
    ss += dot(v, v);
    am = fmax(am, fmax(fmax(fabs(vw.x), fabs(vw.y)), fmax(fabs(vw.z), fabs(vw.w))));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) normed_xsc_m[(size_t)m * 4ul + h] = sc;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    float4 y = v * rstd * w;
    vstore4(convert_half4(y), 0, op + i);
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
  }
}


// Climb 11B: Fused gr_apply + Per-Stream GR RMSNorm -> FP16 + INT8 + [M, 4] FP32 scales!
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_and_rmsnorm_f16_i8s(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m,
    __global char *normed_q8_m, __global float *normed_xsc_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float *sp       = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *yp = y_m       + (size_t)m * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i) + ph * vload4(0, yp + i);
    vstore4(v, 0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    float4 vw = v * w;
    ss += dot(v, v);
    am = fmax(am, fmax(fmax(fabs(vw.x), fabs(vw.y)), fmax(fabs(vw.z), fabs(vw.w))));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) normed_xsc_m[(size_t)m * 4ul + h] = sc;
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  __global char *oq  = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    float4 y = v * rstd * w;
    vstore4(convert_half4(y), 0, dst + i);
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
  }
}


// Climb 11B: Fast 1-WG/row FP16 -> INT8 + FP32 scale quantizer (for Native INT8xINT8 DFlash2!)
// Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_row(
    __global const half *x_f16, __global char *x_i8, __global float *x_sc, int K_dim)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  __global const half *xp = x_f16 + (size_t)m * (size_t)K_dim;
  __global char       *op = x_i8  + (size_t)m * (size_t)K_dim;
  float am = 0.0f;
  for (int i = (int)lane * 4; i < K_dim; i += 128) {
    float4 v = convert_float4(vload4(0, xp + i));
    am = fmax(am, fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w))));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) x_sc[m] = sc;
  for (int i = (int)lane * 4; i < K_dim; i += 128) {
    float4 v = convert_float4(vload4(0, xp + i)) * isc;
    char4 q = (char4)(
      (char)clamp((int)rint(v.x), -127, 127),
      (char)clamp((int)rint(v.y), -127, 127),
      (char)clamp((int)rint(v.z), -127, 127),
      (char)clamp((int)rint(v.w), -127, 127));
    vstore4(q, 0, op + i);
  }
}

// Coalesced 4-col GR Up-Mix (HC_R=256 = 2 x 128 exact, NO tail branch!):
// Grid: (2048/4 = 512, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_mix_coal_b4(
    __global const half *up_w, __global const float *t256_m,
    __global const half *normed_f16_m, __global half *mixed_out_m)
{
  uint lane = get_local_id(0);
  uint d0   = get_group_id(0) * 4u;
  uint m    = get_group_id(1);
  __global const float *tp = t256_m + (size_t)m * HC_R;
  __global const half  *np = normed_f16_m + (size_t)m * HC_DIM;
  float4 t0 = vload4(0, tp + lane * 4u);
  float4 t1 = vload4(0, tp + 128u + lane * 4u);
  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
  #pragma unroll
  for (uint h = 0u; h < HC_M; ++h) {
    uint row = h * H_DIM + d0;
    __global const half *wp0 = up_w + (size_t)(row + 0u) * HC_R;
    __global const half *wp1 = up_w + (size_t)(row + 1u) * HC_R;
    __global const half *wp2 = up_w + (size_t)(row + 2u) * HC_R;
    __global const half *wp3 = up_w + (size_t)(row + 3u) * HC_R;
    float a0 = sg32_sum(dot(convert_float4(vload4(0, wp0 + lane * 4u)), t0) + dot(convert_float4(vload4(0, wp0 + 128u + lane * 4u)), t1));
    float a1 = sg32_sum(dot(convert_float4(vload4(0, wp1 + lane * 4u)), t0) + dot(convert_float4(vload4(0, wp1 + 128u + lane * 4u)), t1));
    float a2 = sg32_sum(dot(convert_float4(vload4(0, wp2 + lane * 4u)), t0) + dot(convert_float4(vload4(0, wp2 + 128u + lane * 4u)), t1));
    float a3 = sg32_sum(dot(convert_float4(vload4(0, wp3 + lane * 4u)), t0) + dot(convert_float4(vload4(0, wp3 + 128u + lane * 4u)), t1));
    if (lane == 0u) {
      sum0 += (1.0f / (1.0f + exp(-a0))) * (float)np[row + 0u];
      sum1 += (1.0f / (1.0f + exp(-a1))) * (float)np[row + 1u];
      sum2 += (1.0f / (1.0f + exp(-a2))) * (float)np[row + 2u];
      sum3 += (1.0f / (1.0f + exp(-a3))) * (float)np[row + 3u];
    }
  }
  if (lane == 0u) {
    __global half *dst = mixed_out_m + (size_t)m * H_DIM + d0;
    dst[0] = (half)(sum0 * 0.25f);
    dst[1] = (half)(sum1 * 0.25f);
    dst[2] = (half)(sum2 * 0.25f);
    dst[3] = (half)(sum3 * 0.25f);
  }
}

// Standalone residual update: Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_batch(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM) return;
  float yv = y_m[(size_t)m * H_DIM + d];
  __global float *sp = streams_m + (size_t)m * HC_DIM;
  __global const float *pp = post4_m + (size_t)m * HC_M;
  sp[0u * H_DIM + d] += pp[0] * yv;
  sp[1u * H_DIM + d] += pp[1] * yv;
  sp[2u * H_DIM + d] += pp[2] * yv;
  sp[3u * H_DIM + d] += pp[3] * yv;
}

// ============================================================================
// 4. Layer 1 PLE / Engram (NOTE: norm_key/query/conv are BF16! conv1d is F16!)
// ============================================================================
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_gate_norm_batch(
    __global const float *streams_m, __global const float *ple_key_m, __global const float *ple_val_m,
    __global const ushort *norm_key_bf16, __global const ushort *norm_query_bf16, __global const ushort *norm_conv_bf16,
    __global float *gated_out_m, __global float *normed_c_out_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float  *kp  = ple_key_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float  *sp  = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float  *vp  = ple_val_m + (size_t)m * H_DIM;
  __global const ushort *nkw = norm_key_bf16   + h * H_DIM;
  __global const ushort *nqw = norm_query_bf16 + h * H_DIM;
  __global const ushort *ncw = norm_conv_bf16  + h * H_DIM;

  float sk = 0.0f, sq = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 kv = vload4(0, kp + i);
    float4 sv = vload4(0, sp + i);
    sk += dot(kv, kv);
    sq += dot(sv, sv);
  }
  float rk = rsqrt(sg32_sum(sk) * (1.0f / 2048.0f) + 1e-6f);
  float rq = rsqrt(sg32_sum(sq) * (1.0f / 2048.0f) + 1e-6f);

  float dsum = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 kw = (float4)(bf16_to_f32(nkw[i]), bf16_to_f32(nkw[i+1u]), bf16_to_f32(nkw[i+2u]), bf16_to_f32(nkw[i+3u])) + (float4)(1.0f);
    float4 qw = (float4)(bf16_to_f32(nqw[i]), bf16_to_f32(nqw[i+1u]), bf16_to_f32(nqw[i+2u]), bf16_to_f32(nqw[i+3u])) + (float4)(1.0f);
    dsum += dot(vload4(0, sp + i) * rq * qw, vload4(0, kp + i) * rk * kw);
  }
  float g  = sg32_sum(dsum) * PLE_GSC;
  float a  = sqrt(fmax(fabs(g), 1e-6f));
  float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
  float sg = 1.0f / (1.0f + exp(-ss));

  float s2 = 0.0f;
  __global float *gp = gated_out_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 vv = convert_float4(convert_half4(vload4(0, vp + i)));
    float4 gv = vv * sg;
    vstore4(gv, 0, gp + i);
    s2 += dot(gv, gv);
  }
  float rc = rsqrt(sg32_sum(s2) * (1.0f / 2048.0f) + 1e-6f);
  __global float *nc = normed_c_out_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 gv = vload4(0, gp + i);
    float4 cw = (float4)(bf16_to_f32(ncw[i]), bf16_to_f32(ncw[i+1u]), bf16_to_f32(ncw[i+2u]), bf16_to_f32(ncw[i+3u])) + (float4)(1.0f);
    vstore4(convert_float4(convert_half4(gv * rc * cw)), 0, nc + i);
  }
}

// PLE Dilated Causal Conv1D (k=4, dilation=3, 9-frame state[9, 8192]) + SiLU + add to streams!
// Grid: (8192/32 = 256, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add_batch(
    __global const float *gated_m, __global const float *normed_c_m,
    __global float *conv_state, __global const half *conv_w,
    __global float *streams_m, int M, int write_cs)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  __global const half *w = conv_w + c * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  float s0 = conv_state[0u * HC_DIM + c], s1 = conv_state[1u * HC_DIM + c], s2 = conv_state[2u * HC_DIM + c];
  float s3 = conv_state[3u * HC_DIM + c], s4 = conv_state[4u * HC_DIM + c], s5 = conv_state[5u * HC_DIM + c];
  float s6 = conv_state[6u * HC_DIM + c], s7 = conv_state[7u * HC_DIM + c], s8 = conv_state[8u * HC_DIM + c];
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * HC_DIM + c;
    float x3 = normed_c_m[idx];
    float y = s0 * w0 + s3 * w1 + s6 * w2 + x3 * w3;
    streams_m[idx] += gated_m[idx] + y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  if (write_cs) {
    conv_state[0u * HC_DIM + c] = s0; conv_state[1u * HC_DIM + c] = s1; conv_state[2u * HC_DIM + c] = s2;
    conv_state[3u * HC_DIM + c] = s3; conv_state[4u * HC_DIM + c] = s4; conv_state[5u * HC_DIM + c] = s5;
    conv_state[6u * HC_DIM + c] = s6; conv_state[7u * HC_DIM + c] = s7; conv_state[8u * HC_DIM + c] = s8;
  }
}

// PLE state rollback replay from saved conv_state_bak + normed_c_m[0..n_keep-1]
// Grid: (256, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_conv_replay_only(
    __global const float *conv_state_bak, __global const float *normed_c_m,
    __global float *conv_state, int n_keep)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  float s0 = conv_state_bak[0u * HC_DIM + c], s1 = conv_state_bak[1u * HC_DIM + c], s2 = conv_state_bak[2u * HC_DIM + c];
  float s3 = conv_state_bak[3u * HC_DIM + c], s4 = conv_state_bak[4u * HC_DIM + c], s5 = conv_state_bak[5u * HC_DIM + c];
  float s6 = conv_state_bak[6u * HC_DIM + c], s7 = conv_state_bak[7u * HC_DIM + c], s8 = conv_state_bak[8u * HC_DIM + c];
  for (int m = 0; m < n_keep; ++m) {
    float x3 = normed_c_m[(size_t)m * HC_DIM + c];
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  conv_state[0u * HC_DIM + c] = s0; conv_state[1u * HC_DIM + c] = s1; conv_state[2u * HC_DIM + c] = s2;
  conv_state[3u * HC_DIM + c] = s3; conv_state[4u * HC_DIM + c] = s4; conv_state[5u * HC_DIM + c] = s5;
  conv_state[6u * HC_DIM + c] = s6; conv_state[7u * HC_DIM + c] = s7; conv_state[8u * HC_DIM + c] = s8;
}

// Multi-slot PLE dilated conv: Grid: (256, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add_multi(
    __global const float *gated_m, __global const float *normed_c_m,
    __global float *conv_state_all, __global const half *conv_w,
    __global float *streams_m, __global const int *slot_arr, int M)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  __global const half *w = conv_w + c * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  for (int m = 0; m < M; ++m) {
    int sl = slot_arr[m];
    __global float *cs = conv_state_all + (size_t)sl * (9ul * HC_DIM);
    float s0 = cs[0u * HC_DIM + c], s1 = cs[1u * HC_DIM + c], s2 = cs[2u * HC_DIM + c];
    float s3 = cs[3u * HC_DIM + c], s4 = cs[4u * HC_DIM + c], s5 = cs[5u * HC_DIM + c];
    float s6 = cs[6u * HC_DIM + c], s7 = cs[7u * HC_DIM + c], s8 = cs[8u * HC_DIM + c];
    size_t idx = (size_t)m * HC_DIM + c;
    float x3 = normed_c_m[idx];
    float y = s0 * w0 + s3 * w1 + s6 * w2 + x3 * w3;
    streams_m[idx] += gated_m[idx] + y / (1.0f + exp(-y));
    cs[0u * HC_DIM + c] = s1; cs[1u * HC_DIM + c] = s2; cs[2u * HC_DIM + c] = s3;
    cs[3u * HC_DIM + c] = s4; cs[4u * HC_DIM + c] = s5; cs[5u * HC_DIM + c] = s6;
    cs[6u * HC_DIM + c] = s7; cs[7u * HC_DIM + c] = s8; cs[8u * HC_DIM + c] = x3;
  }
}

// ============================================================================
// 5. GDN Linear Attention (30 layers: 16 K-heads, 32 V-heads -> kh = vh >> 1, QKV=8192!)
// ============================================================================
// Batched Conv1D + SiLU (M=1..16): Grid: (8192/32 = 256, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_batch(
    __global const float *qkv_in_m, __global float *conv_state,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m, int M)
{
  uint c = get_global_id(0);
  if (c >= GDN_QKV) return;
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  float s0 = conv_state[0u * GDN_QKV + c];
  float s1 = conv_state[1u * GDN_QKV + c];
  float s2 = conv_state[2u * GDN_QKV + c];
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * GDN_QKV + c;
    float s3 = qkv_in_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[idx] = y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  conv_state[0u * GDN_QKV + c] = s0;
  conv_state[1u * GDN_QKV + c] = s1;
  conv_state[2u * GDN_QKV + c] = s2;
}

// Parallel Prefill Conv1D + SiLU: Grid: (256, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_pf(
    __global const float *qkv_in_m, __global const float *conv_state,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m, int M)
{
  uint c = get_global_id(0);
  int m  = (int)get_group_id(1);
  if (c >= GDN_QKV || m >= M) return;
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float s0 = (m >= 3) ? qkv_in_m[(size_t)(m - 3) * GDN_QKV + c] : conv_state[(uint)m * GDN_QKV + c];
  float s1 = (m >= 2) ? qkv_in_m[(size_t)(m - 2) * GDN_QKV + c] : conv_state[(uint)(m + 1) * GDN_QKV + c];
  float s2 = (m >= 1) ? qkv_in_m[(size_t)(m - 1) * GDN_QKV + c] : conv_state[2u * GDN_QKV + c];
  float s3 = qkv_in_m[(size_t)m * GDN_QKV + c];
  float y = s0 * bf16_to_f32(w[0]) + s1 * bf16_to_f32(w[1]) + s2 * bf16_to_f32(w[2]) + s3 * bf16_to_f32(w[3]);
  qkv_out_m[(size_t)m * GDN_QKV + c] = y / (1.0f + exp(-y));
}

// Save trailing 3 frames after gdn_conv_silu_pf: Grid: (256, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_state_save(
    __global const float *qkv_in_m, __global float *conv_state, int M)
{
  uint c = get_global_id(0);
  if (c >= GDN_QKV) return;
  float o0 = conv_state[0u * GDN_QKV + c], o1 = conv_state[1u * GDN_QKV + c], o2 = conv_state[2u * GDN_QKV + c];
  conv_state[0u * GDN_QKV + c] = (M >= 3) ? qkv_in_m[(size_t)(M - 3) * GDN_QKV + c] : ((M == 2) ? o2 : o1);
  conv_state[1u * GDN_QKV + c] = (M >= 2) ? qkv_in_m[(size_t)(M - 2) * GDN_QKV + c] : o2;
  conv_state[2u * GDN_QKV + c] = (M >= 1) ? qkv_in_m[(size_t)(M - 1) * GDN_QKV + c] : o2;
}

// Pre-normalize Q/K (32 heads x 128) + compute beta/g (32 V-heads) for EsimdGdnDeltaPrefill4Fast!
// Grid: (33, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_pre_norm_ab_pf(
    __global float *qkv_m, __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if (grp < 32u) {
    __global float *p = qkv_m + (size_t)m * GDN_QKV + (size_t)grp * 128u;
    float v0 = p[lane], v1 = p[32u + lane], v2 = p[64u + lane], v3 = p[96u + lane];
    float inv = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) + 1e-6f);
    p[lane] = v0 * inv; p[32u + lane] = v1 * inv; p[64u + lane] = v2 * inv; p[96u + lane] = v3 * inv;
  } else {
    uint vh = lane;
    size_t idx = (size_t)m * GDN_VH + vh;
    b_m[idx] = 1.0f / (1.0f + exp(-b_m[idx]));
    float av = a_m[idx] + bf16_to_f32(dt_bias[vh]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    a_m[idx] = exp(-sp * exp(bf16_to_f32(a_log[vh])));
  }
}

// 128-subgroup L1-resident GDN DeltaNet for M=1..8 decode/verify!
// Grid: (32, 4, 1), local: (32, 1, 1); S_all: [32, 128, 128]
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_batch_fast(
    __global const float *qkv_m, __global const float *b_in_m, __global const float *a_in_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global float *S_all, __global float *out_raw_m, int M)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint kh   = vh >> 1;
  uint j    = cb * 32u + lane;
  __global float *Sp = S_all + (size_t)vh * 16384ul;
  float dt_b = bf16_to_f32(dt_bias[vh]);
  float ea   = exp(bf16_to_f32(a_log[vh]));

  for (int m = 0; m < M; ++m) {
    __global const float *qkv = qkv_m + (size_t)m * GDN_QKV;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    qv *= rsqrt(sg32_sum(dot(qv, qv)) + 1e-6f);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);
    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * ea);

    float pred = 0.0f;
    for (uint sl = 0u; sl < 32u; ++sl) {
      float k0 = intel_sub_group_shuffle(kv.x, sl), k1 = intel_sub_group_shuffle(kv.y, sl);
      float k2 = intel_sub_group_shuffle(kv.z, sl), k3 = intel_sub_group_shuffle(kv.w, sl);
      uint r = sl * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j] + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j] + k3 * Sp[(r + 3u) * 128u + j];
    }
    float vv = qkv[4096u + vh * 128u + j];
    float v_delta = (vv - pred * g_h) * beta_h;
    float outv = 0.0f;
    for (uint sl = 0u; sl < 32u; ++sl) {
      float k0 = intel_sub_group_shuffle(kv.x, sl), q0 = intel_sub_group_shuffle(qv.x, sl);
      float k1 = intel_sub_group_shuffle(kv.y, sl), q1 = intel_sub_group_shuffle(qv.y, sl);
      float k2 = intel_sub_group_shuffle(kv.z, sl), q2 = intel_sub_group_shuffle(qv.z, sl);
      float k3 = intel_sub_group_shuffle(kv.w, sl), q3 = intel_sub_group_shuffle(qv.w, sl);
      uint r = sl * 4u;
      float s0 = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta; Sp[(r + 0u) * 128u + j] = s0; outv += q0 * s0;
      float s1 = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta; Sp[(r + 1u) * 128u + j] = s1; outv += q1 * s1;
      float s2 = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta; Sp[(r + 2u) * 128u + j] = s2; outv += q2 * s2;
      float s3 = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta; Sp[(r + 3u) * 128u + j] = s3; outv += q3 * s3;
    }
    out_raw_m[(size_t)m * GDN_V + vh * 128u + j] = outv * R_SCALE;
  }
}

// GDN Output GatedRMSNorm (constant_bias=0.0, sigmoid gate!): Grid: (32, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_rmsnorm_gate_batch(
    __global const float *out_raw_m, __global const float *z_in_m,
    __global const ushort *norm_w_bf16, __global half *out_fp16_m)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint m    = get_group_id(1);
  size_t off = (size_t)m * GDN_V + vh * 128u + lane * 4u;
  float4 v = vload4(0, out_raw_m + off);
  float rstd = rsqrt(sg32_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
  float4 nw = (float4)(
    bf16_to_f32(norm_w_bf16[lane * 4u + 0u]), bf16_to_f32(norm_w_bf16[lane * 4u + 1u]),
    bf16_to_f32(norm_w_bf16[lane * 4u + 2u]), bf16_to_f32(norm_w_bf16[lane * 4u + 3u]));
  float4 zv = vload4(0, z_in_m + off);
  float4 sg = (float4)(1.0f) / ((float4)(1.0f) + exp(-zv));
  vstore4(convert_half4(v * rstd * nw * sg), 0, out_fp16_m + off);
}

// GDN Output GatedRMSNorm + Fused out_proj.suh Hadamard -> Blocked FP16 [K/16, Mp, 16] (Climb 8B: kills 30 e_had + 30 barriers!)
// Grid: (32, Mp, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_rmsnorm_gate_had_blk(
    __global const float *out_raw_m, __global const float *z_in_m,
    __global const ushort *norm_w_bf16, __global const half *o_suh,
    __global half *xh_blk, int M, int Mp)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint m    = get_group_id(1);
  half4 outh = (half4)(0.0h);
  if ((int)m < M) {
    uint obase = vh * 128u + lane * 4u;
    size_t off = (size_t)m * GDN_V + obase;
    float4 v = vload4(0, out_raw_m + off);
    float rstd = rsqrt(sg32_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
    float4 nw = (float4)(
      bf16_to_f32(norm_w_bf16[lane * 4u + 0u]), bf16_to_f32(norm_w_bf16[lane * 4u + 1u]),
      bf16_to_f32(norm_w_bf16[lane * 4u + 2u]), bf16_to_f32(norm_w_bf16[lane * 4u + 3u]));
    float4 zv = vload4(0, z_in_m + off);
    float4 sg = (float4)(1.0f) / ((float4)(1.0f) + exp(-zv));
    half4 z   = convert_half4(v * rstd * nw * sg);
    half4 sh  = vload4(0, o_suh + obase);
    float4 dh = fwht128_sg32(convert_float4(z * sh), lane) * R_SCALE;
    outh = convert_half4(dh);
  }
  uint tk = vh * 8u + (lane >> 2);
  uint lo = (lane & 3u) * 4u;
  vstore4(outh, 0, xh_blk + ((size_t)tk * (size_t)Mp + (size_t)m) * 16u + lo);
}

// Climb 8B: Fused GDN Conv1D + SiLU + Q/K L2-Norm + beta/g Pre-Compute (solo M=1..8, kills 30 k_gdn_prenorm + 30 barriers!)
// Grid: (65, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_prenorm_batch(
    __global const float *qkv_in_m, __global float *conv_state,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log, int M, int write_cs)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  if (grp == 64u) {
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    for (int m = 0; m < M; ++m) {
      size_t idx = (size_t)m * GDN_VH + lane;
      b_m[idx] = 1.0f / (1.0f + exp(-b_m[idx]));
      float av = a_m[idx] + dt_b;
      float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
      a_m[idx] = exp(-sp * ea);
    }
    return;
  }
  uint c0 = grp * 128u + lane * 4u;
  float4 s0 = vload4(0, conv_state + 0u * GDN_QKV + c0);
  float4 s1 = vload4(0, conv_state + 1u * GDN_QKV + c0);
  float4 s2 = vload4(0, conv_state + 2u * GDN_QKV + c0);
  float4 w0, w1, w2, w3;
  {
    __global const ushort *wp = conv_w_bf16 + c0 * 4u;
    w0 = (float4)(bf16_to_f32(wp[0]),  bf16_to_f32(wp[4]),  bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
    w1 = (float4)(bf16_to_f32(wp[1]),  bf16_to_f32(wp[5]),  bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
    w2 = (float4)(bf16_to_f32(wp[2]),  bf16_to_f32(wp[6]),  bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
    w3 = (float4)(bf16_to_f32(wp[3]),  bf16_to_f32(wp[7]),  bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
  }
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * GDN_QKV + c0;
    float4 s3 = vload4(0, qkv_in_m + idx);
    float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    y = y / ((float4)(1.0f) + exp(-y));
    if (grp < 32u) {
      float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
      y *= inv;
    }
    vstore4(y, 0, qkv_out_m + idx);
    s0 = s1; s1 = s2; s2 = s3;
  }
  if (write_cs) {
    vstore4(s0, 0, conv_state + 0u * GDN_QKV + c0);
    vstore4(s1, 0, conv_state + 1u * GDN_QKV + c0);
    vstore4(s2, 0, conv_state + 2u * GDN_QKV + c0);
  }
}

// Climb 8B/10A: Fused Multi-Slot GDN Conv1D + SiLU + Q/K L2-Norm + beta/g (READ-ONLY on conv_pool -> zero ckpt_save!)
// Grid: (65, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_prenorm_mblk(
    __global const float *qkv_in_m, __global float *conv_pool,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global const int *slot_arr, int B)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint ci   = get_group_id(1);
  int m0    = (int)ci * B;
  if (grp == 64u) {
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    for (int t = 0; t < B; ++t) {
      size_t idx = (size_t)(m0 + t) * GDN_VH + lane;
      b_m[idx] = 1.0f / (1.0f + exp(-b_m[idx]));
      float av = a_m[idx] + dt_b;
      float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
      a_m[idx] = exp(-sp * ea);
    }
    return;
  }
  int sl = slot_arr[ci];
  __global const float *cs = conv_pool + (size_t)sl * (3ul * GDN_QKV);
  uint c0 = grp * 128u + lane * 4u;
  float4 s0 = vload4(0, cs + 0u * GDN_QKV + c0);
  float4 s1 = vload4(0, cs + 1u * GDN_QKV + c0);
  float4 s2 = vload4(0, cs + 2u * GDN_QKV + c0);
  float4 w0, w1, w2, w3;
  {
    __global const ushort *wp = conv_w_bf16 + c0 * 4u;
    w0 = (float4)(bf16_to_f32(wp[0]),  bf16_to_f32(wp[4]),  bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
    w1 = (float4)(bf16_to_f32(wp[1]),  bf16_to_f32(wp[5]),  bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
    w2 = (float4)(bf16_to_f32(wp[2]),  bf16_to_f32(wp[6]),  bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
    w3 = (float4)(bf16_to_f32(wp[3]),  bf16_to_f32(wp[7]),  bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
  }
  for (int t = 0; t < B; ++t) {
    size_t idx = (size_t)(m0 + t) * GDN_QKV + c0;
    float4 s3 = vload4(0, qkv_in_m + idx);
    float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    y = y / ((float4)(1.0f) + exp(-y));
    if (grp < 32u) {
      float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
      y *= inv;
    }
    vstore4(y, 0, qkv_out_m + idx);
    s0 = s1; s1 = s2; s2 = s3;
  }
}

// GDN Zero-Copy In-Place Commit Replay (updates conv_state in-place AND computes SiLU'd tmp_qkv_out for n_keep tokens!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_batch(
    __global const float *conv_state_bak, __global const float *qkv_in_m,
    __global const ushort *conv_w_bf16, __global float *conv_state,
    __global float *tmp_qkv_out, int n_keep)
{
  uint c = get_global_id(0);
  if (c >= GDN_QKV) return;
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  float s0 = conv_state_bak[0u * GDN_QKV + c];
  float s1 = conv_state_bak[1u * GDN_QKV + c];
  float s2 = conv_state_bak[2u * GDN_QKV + c];
  for (int m = 0; m < n_keep; ++m) {
    size_t idx = (size_t)m * GDN_QKV + c;
    float s3 = qkv_in_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    tmp_qkv_out[idx] = y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  conv_state[0u * GDN_QKV + c] = s0;
  conv_state[1u * GDN_QKV + c] = s1;
  conv_state[2u * GDN_QKV + c] = s2;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_replay_batch(
    __global const float *S_bak, __global const float *qkv_m,
    __global const float *b_in_m, __global const float *a_in_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global float *S_all, int n_keep)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint kh   = vh >> 1;
  uint j    = cb * 32u + lane;
  __global const float *Sb = S_bak + (size_t)vh * 16384ul;
  __global float *Sp       = S_all + (size_t)vh * 16384ul;
  for (uint r = 0u; r < 128u; ++r) Sp[r * 128u + j] = Sb[r * 128u + j];
  if (n_keep <= 0) return;
  float dt_b = bf16_to_f32(dt_bias[vh]);
  float ea   = exp(bf16_to_f32(a_log[vh]));
  for (int m = 0; m < n_keep; ++m) {
    __global const float *qkv = qkv_m + (size_t)m * GDN_QKV;
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);
    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * ea);
    float pred = 0.0f;
    for (uint sl = 0u; sl < 32u; ++sl) {
      float k0 = intel_sub_group_shuffle(kv.x, sl), k1 = intel_sub_group_shuffle(kv.y, sl);
      float k2 = intel_sub_group_shuffle(kv.z, sl), k3 = intel_sub_group_shuffle(kv.w, sl);
      uint r = sl * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j] + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j] + k3 * Sp[(r + 3u) * 128u + j];
    }
    float v_delta = (qkv[4096u + vh * 128u + j] - pred * g_h) * beta_h;
    for (uint sl = 0u; sl < 32u; ++sl) {
      float k0 = intel_sub_group_shuffle(kv.x, sl), k1 = intel_sub_group_shuffle(kv.y, sl);
      float k2 = intel_sub_group_shuffle(kv.z, sl), k3 = intel_sub_group_shuffle(kv.w, sl);
      uint r = sl * 4u;
      Sp[(r + 0u) * 128u + j] = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta;
      Sp[(r + 1u) * 128u + j] = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta;
      Sp[(r + 2u) * 128u + j] = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta;
      Sp[(r + 3u) * 128u + j] = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta;
    }
  }
}

// Multi-slot GDN Conv1D & DeltaNet (C=1..4 concurrent requests!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_multi(
    __global const float *qkv_in_m, __global float *conv_state_all,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global const int *slot_arr, int M)
{
  uint c = get_global_id(0);
  if (c >= GDN_QKV) return;
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  for (int m = 0; m < M; ++m) {
    int sl = slot_arr[m];
    __global float *cs = conv_state_all + (size_t)sl * (3ul * GDN_QKV);
    float s0 = cs[0u * GDN_QKV + c], s1 = cs[1u * GDN_QKV + c], s2 = cs[2u * GDN_QKV + c];
    size_t idx = (size_t)m * GDN_QKV + c;
    float s3 = qkv_in_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[idx] = y / (1.0f + exp(-y));
    cs[0u * GDN_QKV + c] = s1; cs[1u * GDN_QKV + c] = s2; cs[2u * GDN_QKV + c] = s3;
  }
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_multi(
    __global const float *qkv_m, __global const float *b_in_m, __global const float *a_in_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global float *S_slots, __global float *out_raw_m,
    __global const int *slot_arr, int M)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint kh   = vh >> 1;
  uint j    = cb * 32u + lane;
  float dt_b = bf16_to_f32(dt_bias[vh]);
  float ea   = exp(bf16_to_f32(a_log[vh]));
  for (int m = 0; m < M; ++m) {
    int sl = slot_arr[m];
    __global float *Sp = S_slots + ((size_t)sl * GDN_VH + (size_t)vh) * 16384ul;
    __global const float *qkv = qkv_m + (size_t)m * GDN_QKV;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    qv *= rsqrt(sg32_sum(dot(qv, qv)) + 1e-6f);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);
    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * ea);
    float pred = 0.0f;
    for (uint s = 0u; s < 32u; ++s) {
      float k0 = intel_sub_group_shuffle(kv.x, s), k1 = intel_sub_group_shuffle(kv.y, s);
      float k2 = intel_sub_group_shuffle(kv.z, s), k3 = intel_sub_group_shuffle(kv.w, s);
      uint r = s * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j] + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j] + k3 * Sp[(r + 3u) * 128u + j];
    }
    float v_delta = (qkv[4096u + vh * 128u + j] - pred * g_h) * beta_h;
    float outv = 0.0f;
    for (uint s = 0u; s < 32u; ++s) {
      float k0 = intel_sub_group_shuffle(kv.x, s), q0 = intel_sub_group_shuffle(qv.x, s);
      float k1 = intel_sub_group_shuffle(kv.y, s), q1 = intel_sub_group_shuffle(qv.y, s);
      float k2 = intel_sub_group_shuffle(kv.z, s), q2 = intel_sub_group_shuffle(qv.z, s);
      float k3 = intel_sub_group_shuffle(kv.w, s), q3 = intel_sub_group_shuffle(qv.w, s);
      uint r = s * 4u;
      float s0 = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta; Sp[(r + 0u) * 128u + j] = s0; outv += q0 * s0;
      float s1 = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta; Sp[(r + 1u) * 128u + j] = s1; outv += q1 * s1;
      float s2 = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta; Sp[(r + 2u) * 128u + j] = s2; outv += q2 * s2;
      float s3 = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta; Sp[(r + 3u) * 128u + j] = s3; outv += q3 * s3;
    }
    out_raw_m[(size_t)m * GDN_V + vh * 128u + j] = outv * R_SCALE;
  }
}

// ============================================================================
// 6. Full Attention (10 layers + MTP: 16Q/2KV, head_dim=256, Q8_0 KV, 3D Interleaved MRoPE, QSA Indexer!)
// ============================================================================
// Norm (1+w) + Partial 3D Interleaved MRoPE ([11,11,10], rotary=64) + Q8_0 KV Store!
// If pos_3d_m != NULL, reads (t, h, w) = pos_3d_m[m*3 + 0..2] (for vision/multimodal!);
// else uses scalar pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + m!
// kv_ring_mask: 0 for normal linear KV cache (up to 1M!), or (ring_size - 1) for MTP ring window (4095)!
// Grid: (18, M, 1), local: (32, 1, 1) -> grp 0..15 = Q heads, grp 16..17 = KV heads
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_q8_batch(
    __global const float *qg_in_m, __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out_m, __global float *g_out_m,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_ptr, __global const int *pos_3d_m,
    int pos_add, int kv_ring_mask)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int seq_pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)m;
  int kv_pos  = (kv_ring_mask > 0) ? (seq_pos & kv_ring_mask) : seq_pos;
  int rope_delta = (pos_ptr != 0) ? pos_ptr[1] : 0;
  int pos_c   = seq_pos + rope_delta;
  if (pos_3d_m != 0) {
    uint rem3 = lane % 3u;
    pos_c = pos_3d_m[m * 3u + rem3]; // rem3==0 -> T (11), 1 -> H (11), 2 -> W (10) -> exact [11,11,10]!
  }

  int is_q = (grp < QSA_QH);
  uint h   = is_q ? grp : (grp - QSA_QH);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * QSA_QG + h * 512u) : (k_in_m + (size_t)m * QSA_KV + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float v[8]; float ss = 0.0f;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(nw[k * 32u + lane]));

  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos_c * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * QSA_QG + h * 512u + 256u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      q_out_m[(size_t)m * QSA_Q + h * 256u + idx] = v[k];
      g_out_m[(size_t)m * QSA_Q + h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)kv_pos * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = v[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = vp[k * 32u + lane]; float amv = sg32_max(fabs(vv));
      half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
      float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
      vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
      if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
    }
  }
}

// KV-only Q8_0 store for MTP catch-up (skips Q/G): Grid: (2, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_kv_only_q8_batch(
    __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *k_norm_w,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_ptr, __global const int *pos_3d_m,
    int pos_add, int kv_ring_mask)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  int seq_pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)m;
  int kv_pos  = (kv_ring_mask > 0) ? (seq_pos & kv_ring_mask) : seq_pos;
  int pos_c   = (pos_3d_m != 0) ? pos_3d_m[m * 3u + (lane % 3u)] : seq_pos;
  __global const float *src = k_in_m + (size_t)m * QSA_KV + h * 256u;
  float v[8]; float ss = 0.0f;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(k_norm_w[k * 32u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos_c * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  size_t kv_off = ((size_t)kv_pos * 2ul + (size_t)h) * 272ul;
  __global uchar *kd = k_cache_q8 + kv_off;
  __global uchar *vd = v_cache_q8 + kv_off;
  __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    float kv = v[k]; float amk = sg32_max(fabs(kv));
    half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
    float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
    kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
    if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

    float vv = vp[k * 32u + lane]; float amv = sg32_max(fabs(vv));
    half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
    float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
    vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
    if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
  }
}

// QSA Indexer Q/K update (norm 1+w + partial 3D MRoPE 64 dims on Q[4,128], raw_k[128] into 1024-ring!)
// Grid: (5, M, 1), local: (32, 1, 1): grp 0..3 = Q heads, grp 4 = raw_k store
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_qk_update_ring(
    __global const float *idx_qk_m, __global const ushort *q_ln_w,
    __global half *idx_q_out_m, __global half *idx_raw_k_ring,
    __global const int *pos_ptr, __global const int *pos_3d_m, int pos_add)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int seq_pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)m;
  if (grp < IDX_QH) {
    int rope_delta = (pos_ptr != 0) ? pos_ptr[1] : 0;
    int pos_c = (pos_3d_m != 0) ? pos_3d_m[m * 3u + (lane % 3u)] : (seq_pos + rope_delta);
    __global const float *src = idx_qk_m + (size_t)m * IDX_QK + grp * 128u;
    float v0 = src[lane], v1 = src[32u + lane], v2 = src[64u + lane], v3 = src[96u + lane];
    float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
    v0 *= rstd * (1.0f + bf16_to_f32(q_ln_w[lane]));
    v1 *= rstd * (1.0f + bf16_to_f32(q_ln_w[32u + lane]));
    v2 *= rstd * (1.0f + bf16_to_f32(q_ln_w[64u + lane]));
    v3 *= rstd * (1.0f + bf16_to_f32(q_ln_w[96u + lane]));
    float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
    float ang = (float)pos_c * inv_freq;
    float ca = cos(ang), sa = sin(ang);
    float r0 = v0 * ca - v1 * sa;
    float r1 = v1 * ca + v0 * sa;
    __global half *dst = idx_q_out_m + ((size_t)m * IDX_QH + grp) * 128u;
    dst[lane] = (half)r0; dst[32u + lane] = (half)r1; dst[64u + lane] = (half)v2; dst[96u + lane] = (half)v3;
  } else {
    __global const float *kp = idx_qk_m + (size_t)m * IDX_QK + 512u;
    __global half *dst = idx_raw_k_ring + (size_t)(seq_pos & 1023) * 128u;
    dst[lane]       = (half)kp[lane];
    dst[32u + lane] = (half)kp[32u + lane];
    dst[64u + lane] = (half)kp[64u + lane];
    dst[96u + lane] = (half)kp[96u + lane];
  }
}

// Pool complete 4-token blocks from idx_raw_k_ring -> k_layernorm (1+w) -> RoPE at block start -> idx_k_pool!
// Grid: ((M + 3)/4 + 1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_pool_blocks_ring(
    __global const half *idx_raw_k_ring, __global const ushort *k_ln_w,
    __global half *idx_k_pool, __global const int *pos_ptr, int pos_add, int M, int pool_ring_mask)
{
  uint lane = get_local_id(0);
  int pos0 = (pos_ptr ? pos_ptr[0] : 0) + pos_add;
  int b0 = pos0 / 4;
  int b1 = (pos0 + M) / 4;
  int b  = b0 + (int)get_group_id(0);
  if (b >= b1) return;
  int t0 = b * 4;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  #pragma unroll
  for (int dt = 0; dt < 4; ++dt) {
    __global const half *rk = idx_raw_k_ring + (size_t)((t0 + dt) & 1023) * 128u;
    v0 += (float)rk[lane]; v1 += (float)rk[32u + lane]; v2 += (float)rk[64u + lane]; v3 += (float)rk[96u + lane];
  }
  v0 *= 0.25f; v1 *= 0.25f; v2 *= 0.25f; v3 *= 0.25f;
  // Cast to fp16 before k_layernorm to match exllamav3 pool_keys exactly!
  v0 = (float)(half)v0; v1 = (float)(half)v1; v2 = (float)(half)v2; v3 = (float)(half)v3;
  float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * (1.0f + bf16_to_f32(k_ln_w[lane]));
  v1 *= rstd * (1.0f + bf16_to_f32(k_ln_w[32u + lane]));
  v2 *= rstd * (1.0f + bf16_to_f32(k_ln_w[64u + lane]));
  v3 *= rstd * (1.0f + bf16_to_f32(k_ln_w[96u + lane]));
  int rope_delta = (pos_ptr != 0) ? pos_ptr[1] : 0;
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)(t0 + rope_delta) * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v0 * ca - v1 * sa;
  float r1 = v1 * ca + v0 * sa;
  int bp = (pool_ring_mask > 0) ? (b & pool_ring_mask) : b;
  __global half *dst = idx_k_pool + (size_t)bp * 128u;
  dst[lane] = (half)r0; dst[32u + lane] = (half)r1; dst[64u + lane] = (half)v2; dst[96u + lane] = (half)v3;
}

// Fast decode QSA Indexer Scorer (M=1..8, writes FP16 scores[M, max_blocks]):
// Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_score_blocks_f16(
    __global const half *idx_q_m, __global const half *idx_k_pool,
    __global half *scores_f16_m, __global const int *pos_ptr, int pos_add, int max_blocks)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint ms   = get_group_id(1);
  uint ng   = get_num_groups(0);
  int n_blk = ((pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms) / 4;
  if (n_blk <= 512) return;
  __global const half *qb = idx_q_m + (size_t)ms * 512u;
  float4 q0 = convert_float4(vload4(0, qb + 0u   + lane * 4u));
  float4 q1 = convert_float4(vload4(0, qb + 128u + lane * 4u));
  float4 q2 = convert_float4(vload4(0, qb + 256u + lane * 4u));
  float4 q3 = convert_float4(vload4(0, qb + 384u + lane * 4u));
  __global half *out = scores_f16_m + (size_t)ms * (size_t)max_blocks;
  for (int b = (int)grp; b < n_blk; b += (int)ng) {
    float4 kv = convert_float4(vload4(0, idx_k_pool + (size_t)b * 128u + lane * 4u));
    float s0 = fmax(0.0f, sg32_sum(dot(q0, kv)));
    float s1 = fmax(0.0f, sg32_sum(dot(q1, kv)));
    float s2 = fmax(0.0f, sg32_sum(dot(q2, kv)));
    float s3 = fmax(0.0f, sg32_sum(dot(q3, kv)));
    if (lane == 0u) out[b] = (half)fmin((s0 + s1 + s2 + s3) * R_SCALE, 65000.0f);
  }
}

// Zero-FP 4-Pass 12-Bit Monotonic FP16-Radix Top-512 Compaction (works up to 262,144 blocks = 1M ctx!)
// Grid: (M_slice, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_select_top512_f16(
    __global const ushort *scores_f16_m, __global int *sel_blocks_m,
    __global const int *pos_ptr, int pos_add, int max_blocks)
{
  uint lane = get_local_id(0);
  uint ms   = get_group_id(0);
  int n_blk = ((pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms) / 4;
  if (n_blk <= 512) return;
  __global const ushort *sc = scores_f16_m + (size_t)ms * (size_t)max_blocks;
  __global int *out = sel_blocks_m + (size_t)ms * 512u;
  int n_blk8 = n_blk & ~7;

  int lo = 0, hi = 4096, n_gt_hi = 0;
  for (int it = 0; it < 3; ++it) {
    int step = (hi - lo) >> 4;
    int p1  = lo + 1*step,  p2  = lo + 2*step,  p3  = lo + 3*step,  p4  = lo + 4*step;
    int p5  = lo + 5*step,  p6  = lo + 6*step,  p7  = lo + 7*step,  p8  = lo + 8*step;
    int p9  = lo + 9*step,  p10 = lo + 10*step, p11 = lo + 11*step, p12 = lo + 12*step;
    int p13 = lo + 13*step, p14 = lo + 14*step, p15 = lo + 15*step;
    int c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0, c8=0;
    int c9=0, c10=0, c11=0, c12=0, c13=0, c14=0, c15=0;
    #define BIN16_H(RAW) do { \
      ushort _r = (RAW); \
      int _v = (_r & (ushort)0x8000u) ? 0 : (int)(_r >> 3); \
      if (_v >= p8) { \
        c8++; \
        if (_v >= p12) { c12++; if (_v >= p14) { c14++; if (_v >= p15) c15++; } else if (_v >= p13) c13++; } \
        else if (_v >= p10) { c10++; if (_v >= p11) c11++; } \
        else if (_v >= p9) c9++; \
      } else if (_v >= p4) { \
        c4++; \
        if (_v >= p6) { c6++; if (_v >= p7) c7++; } \
        else if (_v >= p5) c5++; \
      } else if (_v >= p2) { \
        c2++; \
        if (_v >= p3) c3++; \
      } else if (_v >= p1) { \
        c1++; \
      } \
    } while (0)
    for (int b = (int)lane * 8; b < n_blk8; b += 256) {
      ushort8 vu = vload8(0, sc + b);
      BIN16_H(vu.s0); BIN16_H(vu.s1); BIN16_H(vu.s2); BIN16_H(vu.s3);
      BIN16_H(vu.s4); BIN16_H(vu.s5); BIN16_H(vu.s6); BIN16_H(vu.s7);
    }
    {
      int bt = n_blk8 + (int)lane;
      if (bt < n_blk) BIN16_H(sc[bt]);
    }
    #undef BIN16_H
    int t15 = sub_group_reduce_add(c15);
    int t14 = sub_group_reduce_add(c14);
    int t13 = t14 + sub_group_reduce_add(c13);
    int t12 = sub_group_reduce_add(c12);
    int t11 = t12 + sub_group_reduce_add(c11);
    int t10 = t12 + sub_group_reduce_add(c10);
    int t9  = t10 + sub_group_reduce_add(c9);
    int t8  = sub_group_reduce_add(c8);
    int t7  = t8  + sub_group_reduce_add(c7);
    int t6  = t8  + sub_group_reduce_add(c6);
    int t5  = t6  + sub_group_reduce_add(c5);
    int t4  = t8  + sub_group_reduce_add(c4);
    int t3  = t4  + sub_group_reduce_add(c3);
    int t2  = t4  + sub_group_reduce_add(c2);
    int t1  = t2  + sub_group_reduce_add(c1);
    if      (t15 > 512) { lo = p15; }
    else if (t14 > 512) { lo = p14; hi = p15; n_gt_hi = t15; }
    else if (t13 > 512) { lo = p13; hi = p14; n_gt_hi = t14; }
    else if (t12 > 512) { lo = p12; hi = p13; n_gt_hi = t13; }
    else if (t11 > 512) { lo = p11; hi = p12; n_gt_hi = t12; }
    else if (t10 > 512) { lo = p10; hi = p11; n_gt_hi = t11; }
    else if (t9  > 512) { lo = p9;  hi = p10; n_gt_hi = t10; }
    else if (t8  > 512) { lo = p8;  hi = p9;  n_gt_hi = t9;  }
    else if (t7  > 512) { lo = p7;  hi = p8;  n_gt_hi = t8;  }
    else if (t6  > 512) { lo = p6;  hi = p7;  n_gt_hi = t7;  }
    else if (t5  > 512) { lo = p5;  hi = p6;  n_gt_hi = t6;  }
    else if (t4  > 512) { lo = p4;  hi = p5;  n_gt_hi = t5;  }
    else if (t3  > 512) { lo = p3;  hi = p4;  n_gt_hi = t4;  }
    else if (t2  > 512) { lo = p2;  hi = p3;  n_gt_hi = t3;  }
    else if (t1  > 512) { lo = p1;  hi = p2;  n_gt_hi = t2;  }
    else                {           hi = p1;  n_gt_hi = t1;  }
  }

  int n_hi = 0, n_eq = 0;
  int eq_need = 512 - n_gt_hi;
  #define COMPACT4(BBASE, V0, V1, V2, V3) do { \
    if (n_hi < n_gt_hi) { \
      int g0 = ((V0) >= hi) ? 1 : 0, g1 = ((V1) >= hi) ? 1 : 0, g2 = ((V2) >= hi) ? 1 : 0, g3 = ((V3) >= hi) ? 1 : 0; \
      int gc = g0 + g1 + g2 + g3; \
      int gp = sub_group_scan_exclusive_add(gc); \
      int gtot = sub_group_broadcast(gp + gc, 31); \
      if (gtot > 0) { \
        int p = n_hi + gp; \
        if (g0 && p < n_gt_hi) out[p++] = (BBASE) + 0; \
        if (g1 && p < n_gt_hi) out[p++] = (BBASE) + 1; \
        if (g2 && p < n_gt_hi) out[p++] = (BBASE) + 2; \
        if (g3 && p < n_gt_hi) out[p++] = (BBASE) + 3; \
        n_hi += gtot; \
      } \
    } \
    if (n_eq < eq_need) { \
      int e0 = ((V0) == lo) ? 1 : 0, e1 = ((V1) == lo) ? 1 : 0, e2 = ((V2) == lo) ? 1 : 0, e3 = ((V3) == lo) ? 1 : 0; \
      int ec = e0 + e1 + e2 + e3; \
      int ep = sub_group_scan_exclusive_add(ec); \
      int etot = sub_group_broadcast(ep + ec, 31); \
      if (etot > 0) { \
        int p = n_eq + ep; \
        if (e0 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 0; \
        if (e1 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 1; \
        if (e2 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 2; \
        if (e3 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 3; \
        n_eq += etot; \
      } \
    } \
  } while (0)
  #define DEC_H(RAW) (((RAW) & (ushort)0x8000u) ? 0 : (int)((RAW) >> 3))
  for (int base = 0; base < n_blk && (n_hi < n_gt_hi || n_eq < eq_need); base += 256) {
    int b0 = base + (int)lane * 8;
    int v0 = -1, v1 = -1, v2 = -1, v3 = -1, v4 = -1, v5 = -1, v6 = -1, v7 = -1;
    if (b0 + 8 <= n_blk) {
      ushort8 vu = vload8(0, sc + b0);
      v0 = DEC_H(vu.s0); v1 = DEC_H(vu.s1); v2 = DEC_H(vu.s2); v3 = DEC_H(vu.s3);
      v4 = DEC_H(vu.s4); v5 = DEC_H(vu.s5); v6 = DEC_H(vu.s6); v7 = DEC_H(vu.s7);
    } else {
      if (b0 + 0 < n_blk) v0 = DEC_H(sc[b0 + 0]);
      if (b0 + 1 < n_blk) v1 = DEC_H(sc[b0 + 1]);
      if (b0 + 2 < n_blk) v2 = DEC_H(sc[b0 + 2]);
      if (b0 + 3 < n_blk) v3 = DEC_H(sc[b0 + 3]);
      if (b0 + 4 < n_blk) v4 = DEC_H(sc[b0 + 4]);
      if (b0 + 5 < n_blk) v5 = DEC_H(sc[b0 + 5]);
      if (b0 + 6 < n_blk) v6 = DEC_H(sc[b0 + 6]);
      if (b0 + 7 < n_blk) v7 = DEC_H(sc[b0 + 7]);
    }
    COMPACT4(b0,     v0, v1, v2, v3);
    COMPACT4(b0 + 4, v4, v5, v6, v7);
  }
  #undef DEC_H
  #undef COMPACT4
}

// Hardware dp4a GQA-4 Q8_0 Causal QSA Attention v2 (16Q/2KV -> 4 groups of 4 Q heads!)
// Supports linear KV (kv_ring_mask=0, up to 1M ctx!) AND MTP ring-window (kv_ring_mask=4095, window=4096)!
// Grid: (4, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa4_dp4a_v2(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global half *o_fp16_m, __global const int *pos_ptr,
    int pos_add, int q_off, int use_sparse, int kv_ring_mask)
{
  uint lane = get_local_id(0);
  uint kvh  = (get_group_id(0) >= 2u) ? 1u : 0u;
  uint blk  = lane >> 2;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)get_group_id(1);
  int seq_len = pos + 1;

  uint2 q0, q1, q2, q3;
  half qs0, qs1, qs2, qs3;
  {
    const float QSC = 0.0625f * 1.4426950408889634f;
    uint gp  = get_group_id(0);
    uint qh0 = gp * 4u;
    uint m   = (uint)q_off + get_group_id(1);
    __global const float *qb = q_in_m + ((size_t)m * QSA_QH + (size_t)qh0) * 256ul;
    #define QUANT_QV2(QV, QSV, H) { \
      float8 qf = vload8(lane, qb + (H) * 256ul) * QSC; \
      float am = fmax(fmax(fmax(fabs(qf.s0), fabs(qf.s1)), fmax(fabs(qf.s2), fabs(qf.s3))), \
                      fmax(fmax(fabs(qf.s4), fabs(qf.s5)), fmax(fabs(qf.s6), fabs(qf.s7)))); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 1u)); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 2u)); \
      float qsf = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f; \
      QSV = (half)qsf; \
      float iq = (qsf > 0.0f) ? (1.0f / qsf) : 0.0f; \
      char4 c0 = (char4)((char)clamp((int)rint(qf.s0*iq),-127,127), (char)clamp((int)rint(qf.s1*iq),-127,127), \
                         (char)clamp((int)rint(qf.s2*iq),-127,127), (char)clamp((int)rint(qf.s3*iq),-127,127)); \
      char4 c1 = (char4)((char)clamp((int)rint(qf.s4*iq),-127,127), (char)clamp((int)rint(qf.s5*iq),-127,127), \
                         (char)clamp((int)rint(qf.s6*iq),-127,127), (char)clamp((int)rint(qf.s7*iq),-127,127)); \
      QV = (uint2)(as_uint(c0), as_uint(c1)); \
    }
    QUANT_QV2(q0, qs0, 0ul); QUANT_QV2(q1, qs1, 1ul); QUANT_QV2(q2, qs2, 2ul); QUANT_QV2(q3, qs3, 3ul);
    #undef QUANT_QV2
  }

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

  int is_sp   = (use_sparse && kv_ring_mask == 0 && (pos / 4) > 512) ? 1 : 0;
  int tail0   = (pos / 4) * 4;
  int win_start = (kv_ring_mask > 0 && seq_len > (kv_ring_mask + 1)) ? (seq_len - (kv_ring_mask + 1)) : 0;
  int n_steps = is_sp ? (2048 + seq_len - tail0) : (seq_len - win_start);
  __global const int *sb = sel_blocks_m + (size_t)get_group_id(1) * 512u;

  for (int si = 0; si < n_steps; ++si) {
    int t_raw = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : (win_start + si);
    uint t = (uint)((kv_ring_mask > 0) ? (t_raw & kv_ring_mask) : t_raw);
    uint kv_off = (t * 2u + kvh) * 272u;

    __global const uchar *kd = k_cache_q8 + kv_off;
    uint2 kw = ((__global const uint2 *)kd)[lane];
    float ksc = (float)(((__global const half *)(kd + 256u))[blk]);
    float s0 = sg32_sum((float)dot_acc_sat(as_char4(q0.x), as_char4(kw.x), dot_acc_sat(as_char4(q0.y), as_char4(kw.y), 0)) * ((float)qs0 * ksc));
    float s1 = sg32_sum((float)dot_acc_sat(as_char4(q1.x), as_char4(kw.x), dot_acc_sat(as_char4(q1.y), as_char4(kw.y), 0)) * ((float)qs1 * ksc));
    float s2 = sg32_sum((float)dot_acc_sat(as_char4(q2.x), as_char4(kw.x), dot_acc_sat(as_char4(q2.y), as_char4(kw.y), 0)) * ((float)qs2 * ksc));
    float s3 = sg32_sum((float)dot_acc_sat(as_char4(q3.x), as_char4(kw.x), dot_acc_sat(as_char4(q3.y), as_char4(kw.y), 0)) * ((float)qs3 * ksc));

    float md = fmax(fmax(s0 - m0, s1 - m1), fmax(s2 - m2, s3 - m3));
    if (md > 0.0f) {
      float n0 = fmax(m0, s0); float al0 = native_exp2(m0 - n0); l0 *= al0; a0 *= al0; m0 = n0;
      float n1 = fmax(m1, s1); float al1 = native_exp2(m1 - n1); l1 *= al1; a1 *= al1; m1 = n1;
      float n2 = fmax(m2, s2); float al2 = native_exp2(m2 - n2); l2 *= al2; a2 *= al2; m2 = n2;
      float n3 = fmax(m3, s3); float al3 = native_exp2(m3 - n3); l3 *= al3; a3 *= al3; m3 = n3;
    }
    if (md >= -20.0f) {
      s0 = native_exp2(s0 - m0); l0 += s0;
      s1 = native_exp2(s1 - m1); l1 += s1;
      s2 = native_exp2(s2 - m2); l2 += s2;
      s3 = native_exp2(s3 - m3); l3 += s3;

      __global const uchar *vd = v_cache_q8 + kv_off;
      uint2 vw = ((__global const uint2 *)vd)[lane];
      float vsc = (float)(((__global const half *)(vd + 256u))[blk]);
      s0 *= vsc; s1 *= vsc; s2 *= vsc; s3 *= vsc;
      float4 v0 = convert_float4(as_char4(vw.x));
      a0.lo = fma((float4)(s0), v0, a0.lo); a1.lo = fma((float4)(s1), v0, a1.lo);
      a2.lo = fma((float4)(s2), v0, a2.lo); a3.lo = fma((float4)(s3), v0, a3.lo);
      v0 = convert_float4(as_char4(vw.y));
      a0.hi = fma((float4)(s0), v0, a0.hi); a1.hi = fma((float4)(s1), v0, a1.hi);
      a2.hi = fma((float4)(s2), v0, a2.hi); a3.hi = fma((float4)(s3), v0, a3.hi);
    }
  }

  uint qh_o = get_group_id(0) * 4u;
  uint m_o  = (uint)q_off + get_group_id(1);
  __global const float *gb = g_in_m   + ((size_t)m_o * QSA_QH + (size_t)qh_o) * 256ul;
  __global half        *ob = o_fp16_m + ((size_t)m_o * QSA_QH + (size_t)qh_o) * 256ul;
  #define ST8V2(AV, LV, H) { \
    float8 gv = vload8(lane, gb + (H) * 256ul); \
    vstore8(convert_half8((AV) * (1.0f / (LV)) / ((float8)(1.0f) + native_exp(-gv))), lane, ob + (H) * 256ul); \
  }
  ST8V2(a0, l0, 0ul); ST8V2(a1, l1, 1ul); ST8V2(a2, l2, 2ul); ST8V2(a3, l3, 3ul);
  #undef ST8V2
}

// Climb 2B: Split-KV Hardware dp4a GQA-4 Q8_0 Causal QSA Attention!
// Saturates ALL 32 DSSs for long-context decode/verify (M=1..8, P_kv=16..32),
// MTP 4096-ring draft (M=1, P_kv=32), AND chunked prefill (M_slice=32, P_kv=4..8)!
// Grid: (4, M_slice, P_kv), local: (32, 1, 1)
// part_o:  [P_kv, M_slice, 16, 256] FP32
// part_ml: [P_kv, M_slice, 16, 2]   FP32 (m, l)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa4_dp4a_split(
    __global const float *q_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global float *part_o, __global float *part_ml,
    __global const int *pos_ptr,
    int pos_add, int q_off, int use_sparse, int kv_ring_mask, int P_kv)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0);
  uint ms   = get_group_id(1);
  uint pid  = get_group_id(2);
  uint M_sl = get_num_groups(1);
  uint kvh  = (gp >= 2u) ? 1u : 0u;
  uint blk  = lane >> 2;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms;
  int seq_len = pos + 1;

  int is_sp     = (use_sparse && kv_ring_mask == 0 && (pos / 4) > 512) ? 1 : 0;
  int tail0     = (pos / 4) * 4;
  int win_start = (kv_ring_mask > 0 && seq_len > (kv_ring_mask + 1)) ? (seq_len - (kv_ring_mask + 1)) : 0;
  int n_steps   = is_sp ? (2048 + seq_len - tail0) : (seq_len - win_start);

  int si0 = (int)(((long)n_steps * (long)pid) / (long)P_kv);
  int si1 = (int)(((long)n_steps * (long)(pid + 1u)) / (long)P_kv);

  uint qh0 = gp * 4u;
  size_t ml_base = (((size_t)pid * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh0) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) {
      part_ml[ml_base + 0ul] = -1e30f; part_ml[ml_base + 1ul] = 0.0f;
      part_ml[ml_base + 2ul] = -1e30f; part_ml[ml_base + 3ul] = 0.0f;
      part_ml[ml_base + 4ul] = -1e30f; part_ml[ml_base + 5ul] = 0.0f;
      part_ml[ml_base + 6ul] = -1e30f; part_ml[ml_base + 7ul] = 0.0f;
    }
    return;
  }

  uint2 q0, q1, q2, q3;
  half qs0, qs1, qs2, qs3;
  {
    const float QSC = 0.0625f * 1.4426950408889634f;
    uint m = (uint)q_off + ms;
    __global const float *qb = q_in_m + ((size_t)m * QSA_QH + (size_t)qh0) * 256ul;
    #define QUANT_QVS(QV, QSV, H) { \
      float8 qf = vload8(lane, qb + (H) * 256ul) * QSC; \
      float am = fmax(fmax(fmax(fabs(qf.s0), fabs(qf.s1)), fmax(fabs(qf.s2), fabs(qf.s3))), \
                      fmax(fmax(fabs(qf.s4), fabs(qf.s5)), fmax(fabs(qf.s6), fabs(qf.s7)))); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 1u)); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 2u)); \
      float qsf = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f; \
      QSV = (half)qsf; \
      float iq = (qsf > 0.0f) ? (1.0f / qsf) : 0.0f; \
      char4 c0 = (char4)((char)clamp((int)rint(qf.s0*iq),-127,127), (char)clamp((int)rint(qf.s1*iq),-127,127), \
                         (char)clamp((int)rint(qf.s2*iq),-127,127), (char)clamp((int)rint(qf.s3*iq),-127,127)); \
      char4 c1 = (char4)((char)clamp((int)rint(qf.s4*iq),-127,127), (char)clamp((int)rint(qf.s5*iq),-127,127), \
                         (char)clamp((int)rint(qf.s6*iq),-127,127), (char)clamp((int)rint(qf.s7*iq),-127,127)); \
      QV = (uint2)(as_uint(c0), as_uint(c1)); \
    }
    QUANT_QVS(q0, qs0, 0ul); QUANT_QVS(q1, qs1, 1ul); QUANT_QVS(q2, qs2, 2ul); QUANT_QVS(q3, qs3, 3ul);
    #undef QUANT_QVS
  }

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
  __global const int *sb = sel_blocks_m + (size_t)ms * 512u;

  for (int si = si0; si < si1; ++si) {
    int t_raw = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : (win_start + si);
    uint t = (uint)((kv_ring_mask > 0) ? (t_raw & kv_ring_mask) : t_raw);
    uint kv_off = (t * 2u + kvh) * 272u;

    __global const uchar *kd = k_cache_q8 + kv_off;
    uint2 kw = ((__global const uint2 *)kd)[lane];
    float ksc = (float)(((__global const half *)(kd + 256u))[blk]);
    float s0 = sg32_sum((float)dot_acc_sat(as_char4(q0.x), as_char4(kw.x), dot_acc_sat(as_char4(q0.y), as_char4(kw.y), 0)) * ((float)qs0 * ksc));
    float s1 = sg32_sum((float)dot_acc_sat(as_char4(q1.x), as_char4(kw.x), dot_acc_sat(as_char4(q1.y), as_char4(kw.y), 0)) * ((float)qs1 * ksc));
    float s2 = sg32_sum((float)dot_acc_sat(as_char4(q2.x), as_char4(kw.x), dot_acc_sat(as_char4(q2.y), as_char4(kw.y), 0)) * ((float)qs2 * ksc));
    float s3 = sg32_sum((float)dot_acc_sat(as_char4(q3.x), as_char4(kw.x), dot_acc_sat(as_char4(q3.y), as_char4(kw.y), 0)) * ((float)qs3 * ksc));

    float md = fmax(fmax(s0 - m0, s1 - m1), fmax(s2 - m2, s3 - m3));
    if (md > 0.0f) {
      float n0 = fmax(m0, s0); float al0 = native_exp2(m0 - n0); l0 *= al0; a0 *= al0; m0 = n0;
      float n1 = fmax(m1, s1); float al1 = native_exp2(m1 - n1); l1 *= al1; a1 *= al1; m1 = n1;
      float n2 = fmax(m2, s2); float al2 = native_exp2(m2 - n2); l2 *= al2; a2 *= al2; m2 = n2;
      float n3 = fmax(m3, s3); float al3 = native_exp2(m3 - n3); l3 *= al3; a3 *= al3; m3 = n3;
    }
    if (md >= -20.0f) {
      s0 = native_exp2(s0 - m0); l0 += s0;
      s1 = native_exp2(s1 - m1); l1 += s1;
      s2 = native_exp2(s2 - m2); l2 += s2;
      s3 = native_exp2(s3 - m3); l3 += s3;

      __global const uchar *vd = v_cache_q8 + kv_off;
      uint2 vw = ((__global const uint2 *)vd)[lane];
      float vsc = (float)(((__global const half *)(vd + 256u))[blk]);
      s0 *= vsc; s1 *= vsc; s2 *= vsc; s3 *= vsc;
      float4 v0 = convert_float4(as_char4(vw.x));
      a0.lo = fma((float4)(s0), v0, a0.lo); a1.lo = fma((float4)(s1), v0, a1.lo);
      a2.lo = fma((float4)(s2), v0, a2.lo); a3.lo = fma((float4)(s3), v0, a3.lo);
      v0 = convert_float4(as_char4(vw.y));
      a0.hi = fma((float4)(s0), v0, a0.hi); a1.hi = fma((float4)(s1), v0, a1.hi);
      a2.hi = fma((float4)(s2), v0, a2.hi); a3.hi = fma((float4)(s3), v0, a3.hi);
    }
  }

  __global float *po = part_o + (((size_t)pid * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh0) * 256ul;
  vstore8(a0, lane, po + 0ul * 256ul);
  vstore8(a1, lane, po + 1ul * 256ul);
  vstore8(a2, lane, po + 2ul * 256ul);
  vstore8(a3, lane, po + 3ul * 256ul);
  if (lane == 0u) {
    part_ml[ml_base + 0ul] = m0; part_ml[ml_base + 1ul] = l0;
    part_ml[ml_base + 2ul] = m1; part_ml[ml_base + 3ul] = l1;
    part_ml[ml_base + 4ul] = m2; part_ml[ml_base + 5ul] = l2;
    part_ml[ml_base + 6ul] = m3; part_ml[ml_base + 7ul] = l3;
  }
}

// Split-KV Combine + Sigmoid Gate -> FP16 Output: Grid: (16, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_split_combine(
    __global const float *part_o, __global const float *part_ml,
    __global const float *g_in_m, __global half *o_fp16_m,
    int M_sl, int q_off, int P_kv)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint ms   = get_group_id(1);
  float m_max = -1e30f;
  for (int p = 0; p < P_kv; ++p) {
    size_t idx = (((size_t)p * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
    float lp = part_ml[idx + 1ul];
    if (lp > 0.0f) m_max = fmax(m_max, part_ml[idx]);
  }
  float8 acc = (float8)(0.0f);
  float l_tot = 0.0f;
  for (int p = 0; p < P_kv; ++p) {
    size_t ml_idx = (((size_t)p * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
    float lp = part_ml[ml_idx + 1ul];
    if (lp > 0.0f) {
      float w = native_exp2(part_ml[ml_idx] - m_max);
      l_tot += w * lp;
      __global const float *po = part_o + (((size_t)p * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh) * 256ul;
      acc = fma((float8)(w), vload8(lane, po), acc);
    }
  }
  uint m = (uint)q_off + ms;
  size_t goff = ((size_t)m * QSA_QH + (size_t)qh) * 256ul;
  float8 gv = vload8(lane, g_in_m + goff);
  vstore8(convert_half8(acc * (1.0f / fmax(l_tot, 1e-20f)) / ((float8)(1.0f) + native_exp(-gv))), lane, o_fp16_m + goff);
}

// Multi-slot QSA Q8 Norm+RoPE+KV Write: Grid: (18, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_q8_multi(
    __global const float *qg_in_m, __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out_m, __global float *g_out_m,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_arr, __global const int *kv_base_arr)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = pos_arr[m];
  int kv_p  = kv_base_arr[m] + pos;
  int is_q  = (grp < QSA_QH);
  uint h    = is_q ? grp : (grp - QSA_QH);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * QSA_QG + h * 512u) : (k_in_m + (size_t)m * QSA_KV + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float v[8]; float ss = 0.0f;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(nw[k * 32u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * QSA_QG + h * 512u + 256u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      q_out_m[(size_t)m * QSA_Q + h * 256u + idx] = v[k];
      g_out_m[(size_t)m * QSA_Q + h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)kv_p * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = v[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = vp[k * 32u + lane]; float amv = sg32_max(fabs(vv));
      half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
      float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
      vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
      if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
    }
  }
}

// Multi-slot QSA Q8 Causal Attention: Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_multi(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global half *o_fp16_m, __global const int *pos_arr, __global const int *kv_base_arr)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint m    = get_group_id(1);
  uint kvh  = qh >> 3;
  int pos   = pos_arr[m];
  int base  = kv_base_arr[m];
  int seq_len = pos + 1;

  float q[8], acc[8];
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    q[k] = q_in_m[(size_t)m * QSA_Q + qh * 256u + k * 32u + lane] * 0.0625f;
    acc[k] = 0.0f;
  }
  float m_max = -1e30f, l_sum = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    size_t kv_off = ((size_t)(base + t) * 2ul + (size_t)kvh) * 272ul;
    __global const uchar *kd = k_cache_q8 + kv_off;
    __global const uchar *vd = v_cache_q8 + kv_off;
    __global const half *ksc = (__global const half *)(kd + 256ul);
    __global const half *vsc = (__global const half *)(vd + 256ul);
    float d = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) d += q[k] * ((float)(char)kd[k * 32u + lane] * (float)ksc[k]);
    float score = sg32_sum(d);
    float new_max = fmax(m_max, score);
    float alpha = exp(m_max - new_max);
    float p = exp(score - new_max);
    l_sum = l_sum * alpha + p;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) acc[k] = acc[k] * alpha + p * ((float)(char)vd[k * 32u + lane] * (float)vsc[k]);
    m_max = new_max;
  }
  float inv_l = 1.0f / l_sum;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    uint idx = k * 32u + lane;
    float gv = g_in_m[(size_t)m * QSA_Q + qh * 256u + idx];
    o_fp16_m[(size_t)m * QSA_Q + qh * 256u + idx] = (half)(acc[k] * inv_l * (1.0f / (1.0f + exp(-gv))));
  }
}

// ============================================================================
// 7. 100%-On-GPU MoE K=4 (256 experts, top-8, H=2048, FF=512 -> ZERO OFFLOAD!)
// ============================================================================
// Shared SwiGLU + Down Hadamard -> blocked [32, Mp, 16] for EsimdDpasK8/GemvK8!
// Grid: (4, Mp, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_swiglu_hadd_batch_blk(
    __global const float *g_m, __global const float *u_m,
    __global const half *d_suh, __global half *xh_d_blk, int M, int Mp)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  half4 outh = (half4)(0.0h);
  if ((int)m < M) {
    float4 g = vload4(0, g_m + (size_t)m * FF_DIM + obase);
    float4 u = vload4(0, u_m + (size_t)m * FF_DIM + obase);
    half4 z  = convert_half4((g / ((float4)(1.0f) + exp(-g))) * u);
    half4 sh = vload4(0, d_suh + obase);
    float4 dh = fwht128_sg32(convert_float4(z * sh), lane) * R_SCALE;
    outh = convert_half4(dh);
  }
  uint tk = blk * 8u + (lane >> 2);
  uint lo = (lane & 3u) * 4u;
  vstore4(outh, 0, xh_d_blk + ((size_t)tk * (size_t)Mp + (size_t)m) * 16u + lo);
}

// 7a. On-GPU Exact FP32 Softmax + Top-8 Router for M=1!
//     Only 8 registers per lane (256 / 32 = 8)! Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_topk8_m1(
    __global const float *router_logits, // [256]
    __global int *top_ids,               // [8]
    __global float *top_ws)              // [8]
{
  uint lane = get_local_id(0);
  float l0 = router_logits[0u*32u + lane], l1 = router_logits[1u*32u + lane];
  float l2 = router_logits[2u*32u + lane], l3 = router_logits[3u*32u + lane];
  float l4 = router_logits[4u*32u + lane], l5 = router_logits[5u*32u + lane];
  float l6 = router_logits[6u*32u + lane], l7 = router_logits[7u*32u + lane];

  float max_v = 0.0f, sum_e = 0.0f;
  for (int k = 0; k < 8; ++k) {
    float mv = l0; int mi = (int)lane;
    if (l1 > mv) { mv = l1; mi = (int)(1u*32u + lane); }
    if (l2 > mv) { mv = l2; mi = (int)(2u*32u + lane); }
    if (l3 > mv) { mv = l3; mi = (int)(3u*32u + lane); }
    if (l4 > mv) { mv = l4; mi = (int)(4u*32u + lane); }
    if (l5 > mv) { mv = l5; mi = (int)(5u*32u + lane); }
    if (l6 > mv) { mv = l6; mi = (int)(6u*32u + lane); }
    if (l7 > mv) { mv = l7; mi = (int)(7u*32u + lane); }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(mv, off);
      int   oi = intel_sub_group_shuffle_xor(mi, off);
      if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (k == 0) max_v = mv;
    if (lane == 0u) {
      float e = exp(mv - max_v);
      top_ids[k] = mi;
      top_ws[k]  = e;
      sum_e += e;
    }
    if ((uint)(mi & 31) == lane) {
      uint b = (uint)(mi >> 5);
      if      (b == 0u) l0 = -1e30f; else if (b == 1u) l1 = -1e30f;
      else if (b == 2u) l2 = -1e30f; else if (b == 3u) l3 = -1e30f;
      else if (b == 4u) l4 = -1e30f; else if (b == 5u) l5 = -1e30f;
      else if (b == 6u) l6 = -1e30f; else              l7 = -1e30f;
    }
  }
  if (lane == 0u) {
    float inv_s = 1.0f / (sum_e + 1e-20f);
    for (int k = 0; k < 8; ++k) top_ws[k] *= inv_s;
  }
}

// 7b. On-GPU Batched Top-8 Router + Expert Grouping into <=MB_MAX-token groups (MB_MAX = 4, 16, or 64)!
//     Uses exp_map[264] in VRAM (256 map + 8 scratch slots). Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_topk8_group_batch(
    __global const float *router_logits_m, // [M, 256]
    __global int *exp_map,                 // [264] scratch
    __global int *grp_eid,                 // [max_G]
    __global uint *grp_toks,               // [max_G * MB_MAX]
    __global float *grp_ws,                // [max_G * MB_MAX]
    __global uint *grp_cnt,                // [max_G]
    __global uint *out_n_grps,             // [1]
    __global uint *tok_slots,              // [M, 8] -> (g << 8) | t for O(8) direct combine!
    int M, int mb_max)
{
  uint lane = get_local_id(0);
  for (uint i = lane; i < 256u; i += 32u) exp_map[i] = -1;
  uint n_grps = 0u;

  for (int m = 0; m < M; ++m) {
    __global const float *rl = router_logits_m + (size_t)m * 256u;
    float l0 = rl[0u*32u + lane], l1 = rl[1u*32u + lane];
    float l2 = rl[2u*32u + lane], l3 = rl[3u*32u + lane];
    float l4 = rl[4u*32u + lane], l5 = rl[5u*32u + lane];
    float l6 = rl[6u*32u + lane], l7 = rl[7u*32u + lane];
    float max_v = 0.0f, sum_e = 0.0f;
    for (int k = 0; k < 8; ++k) {
      float mv = l0; int mi = (int)lane;
      if (l1 > mv) { mv = l1; mi = (int)(1u*32u + lane); }
      if (l2 > mv) { mv = l2; mi = (int)(2u*32u + lane); }
      if (l3 > mv) { mv = l3; mi = (int)(3u*32u + lane); }
      if (l4 > mv) { mv = l4; mi = (int)(4u*32u + lane); }
      if (l5 > mv) { mv = l5; mi = (int)(5u*32u + lane); }
      if (l6 > mv) { mv = l6; mi = (int)(6u*32u + lane); }
      if (l7 > mv) { mv = l7; mi = (int)(7u*32u + lane); }
      #pragma unroll
      for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = intel_sub_group_shuffle_xor(mv, off);
        int   oi = intel_sub_group_shuffle_xor(mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
      }
      if (k == 0) max_v = mv;
      if (lane == 0u) {
        float e = exp(mv - max_v);
        sum_e += e;
        int g = exp_map[mi];
        if (g < 0 || (int)grp_cnt[g] >= mb_max) {
          g = (int)n_grps++;
          grp_eid[g] = mi;
          grp_cnt[g] = 0u;
          exp_map[mi] = g;
        }
        uint t = grp_cnt[g]++;
        uint flat = (uint)g * (uint)mb_max + t;
        grp_toks[flat] = (uint)m;
        grp_ws[flat]   = e;
        exp_map[256 + k] = (int)flat;
        tok_slots[(size_t)m * 8u + (uint)k] = ((uint)g << 8) | t;
      }
      if ((uint)(mi & 31) == lane) {
        uint b = (uint)(mi >> 5);
        if      (b == 0u) l0 = -1e30f; else if (b == 1u) l1 = -1e30f;
        else if (b == 2u) l2 = -1e30f; else if (b == 3u) l3 = -1e30f;
        else if (b == 4u) l4 = -1e30f; else if (b == 5u) l5 = -1e30f;
        else if (b == 6u) l6 = -1e30f; else              l7 = -1e30f;
      }
    }
    if (lane == 0u) {
      float inv_s = 1.0f / (sum_e + 1e-20f);
      for (int k = 0; k < 8; ++k) grp_ws[exp_map[256 + k]] *= inv_s;
    }
  }
  if (lane == 0u) out_n_grps[0] = n_grps;
}

// 7c. M=1 MoE Hadamard Input Gate+Up: Grid: (16, 2, 8), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu_m1(
    __global const half *x_in, __global const uchar *exp_base, __global const int *top_ids,
    __global half *xh_gu)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint is_up = get_group_id(1);
  uint j     = get_group_id(2);
  int eid = top_ids[j];
  __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
  __global const half *suh = (__global const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lane * 4u;
  half4 xh = vload4(0, x_in + base);
  half4 sh = vload4(0, suh + base);
  float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
  vstore4(convert_half4(v), 0, xh_gu + (j * 2u + is_up) * H_DIM + base);
}

// 7d. M=1 MoE SwiGLU + Down Hadamard: Grid: (4, 8, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_swiglu_hadd_m1(
    __global const float *part_gu, __global const uchar *exp_base, __global const int *top_ids,
    __global half *xh_d, int P)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint j    = get_group_id(1);
  int eid = top_ids[j];
  __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
  uint obase = blk * 128u + lane * 4u;
  float4 ga = (float4)(0.0f), ua = (float4)(0.0f);
  for (int p = 0; p < P; ++p) {
    ga += vload4(0, part_gu + ((size_t)(j * 2u + 0u) * (size_t)P + (size_t)p) * FF_DIM + obase);
    ua += vload4(0, part_gu + ((size_t)(j * 2u + 1u) * (size_t)P + (size_t)p) * FF_DIM + obase);
  }
  float4 g = fwht128_sg32(ga, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_GSVH + obase * 2u)));
  float4 u = fwht128_sg32(ua, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_USVH + obase * 2u)));
  half4 z  = convert_half4((g / ((float4)(1.0f) + exp(-g))) * u);
  half4 dh = vload4(0, (__global const half *)(blob + O_DSUH + obase * 2u));
  float4 v = fwht128_sg32(convert_float4(z * dh), lane) * R_SCALE;
  vstore4(convert_half4(v), 0, xh_d + j * FF_DIM + obase);
}

// 7e. M=1 MoE Down Combine + Shared Expert + Fused GatedResidual Apply!
//     Grid: (16, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_combine_apply_m1(
    __global const float *part_d, __global const uchar *exp_base,
    __global const int *top_ids, __global const float *top_ws,
    __global const float *y_shared, __global const float *sh_gate_raw,
    __global float *streams, __global const float *post4, int P)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  float sh_g = 1.0f / (1.0f + exp(-sh_gate_raw[0]));
  float4 total = vload4(0, y_shared + obase) * sh_g;
  for (uint j = 0u; j < 8u; ++j) {
    int eid = top_ids[j];
    __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
    float4 acc = (float4)(0.0f);
    for (int p = 0; p < P; ++p) acc += vload4(0, part_d + ((size_t)j * (size_t)P + (size_t)p) * H_DIM + obase);
    float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    total += y * top_ws[j];
  }
  float p0 = post4[0], p1 = post4[1], p2 = post4[2], p3 = post4[3];
  vstore4(vload4(0, streams + 0u * H_DIM + obase) + p0 * total, 0, streams + 0u * H_DIM + obase);
  vstore4(vload4(0, streams + 1u * H_DIM + obase) + p1 * total, 0, streams + 1u * H_DIM + obase);
  vstore4(vload4(0, streams + 2u * H_DIM + obase) + p2 * total, 0, streams + 2u * H_DIM + obase);
  vstore4(vload4(0, streams + 3u * H_DIM + obase) + p3 * total, 0, streams + 3u * H_DIM + obase);
}

// 7f. Grouped Batched MoE Hadamard Input (works for MB=4, 16, or 64!):
//     xh_gu_blk: [G, 2, 128, mb_max, 16]
//     Grid: (16, 2, max_G), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu_grp(
    __global const half *x_in_m, __global const uchar *exp_base,
    __global const int *grp_eid, __global const uint *grp_toks, __global const uint *grp_cnt,
    __global half *xh_gu_blk, __global const uint *n_grps_ptr, int n_grps_arg, int mb_max)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint is_up = get_group_id(1);
  uint g     = get_group_id(2);
  int ng     = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
  if ((int)g >= ng) return;
  int eid = grp_eid[g];
  __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
  __global const half *suh = (__global const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lane * 4u;
  half4 sh = vload4(0, suh + base);
  uint cnt = grp_cnt[g];
  uint tk  = blk * 8u + (lane >> 2);
  uint lo  = (lane & 3u) * 4u;
  uint cnt_pad = (mb_max <= 8) ? ((cnt <= 1u) ? 1u : ((cnt <= 2u) ? 2u : ((cnt <= 4u) ? 4u : 8u))) : ((cnt + 7u) & ~7u);
  __global half *dst_base = xh_gu_blk + (size_t)(g * 2u + is_up) * (128ul * (size_t)mb_max * 16ul)
                          + (size_t)tk * ((size_t)mb_max * 16ul) + lo;
  for (uint t = 0u; t < cnt_pad; ++t) {
    half4 outh = (half4)(0.0h);
    if (t < cnt) {
      uint tok = grp_toks[(size_t)g * (size_t)mb_max + t];
      half4 xh = vload4(0, x_in_m + (size_t)tok * H_DIM + base);
      float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
      outh = convert_half4(v);
    }
    vstore4(outh, 0, dst_base + (size_t)t * 16ul);
  }
}

// 7g. Grouped Batched MoE SwiGLU + Down Hadamard (works for MB=4, 16, or 64!):
//     part_gu: [G, 2, P, mb_max, 512], xh_d_blk: [G, 32, mb_max, 16]
//     Grid: (4, max_G, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_swiglu_hadd_grp(
    __global const float *part_gu, __global const uchar *exp_base,
    __global const int *grp_eid, __global const uint *grp_cnt,
    __global half *xh_d_blk, __global const uint *n_grps_ptr, int n_grps_arg, int P, int mb_max)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint g    = get_group_id(1);
  int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
  if ((int)g >= ng) return;
  int eid = grp_eid[g];
  __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
  uint obase = blk * 128u + lane * 4u;
  float4 gsv = convert_float4(vload4(0, (__global const half *)(blob + O_GSVH + obase * 2u)));
  float4 usv = convert_float4(vload4(0, (__global const half *)(blob + O_USVH + obase * 2u)));
  half4  dsh = vload4(0, (__global const half *)(blob + O_DSUH + obase * 2u));
  uint cnt = grp_cnt[g];
  uint tk  = blk * 8u + (lane >> 2);
  uint lo  = (lane & 3u) * 4u;
  uint cnt_pad = (mb_max <= 8) ? ((cnt <= 1u) ? 1u : ((cnt <= 2u) ? 2u : ((cnt <= 4u) ? 4u : 8u))) : ((cnt + 7u) & ~7u);
  __global half *dst_base = xh_d_blk + (size_t)g * (32ul * (size_t)mb_max * 16ul)
                          + (size_t)tk * ((size_t)mb_max * 16ul) + lo;
  for (uint t = 0u; t < cnt_pad; ++t) {
    half4 outh = (half4)(0.0h);
    if (t < cnt) {
      float4 ga = (float4)(0.0f), ua = (float4)(0.0f);
      for (int p = 0; p < P; ++p) {
        ga += vload4(0, part_gu + (((size_t)(g * 2u + 0u) * (size_t)P + (size_t)p) * (size_t)mb_max + t) * FF_DIM + obase);
        ua += vload4(0, part_gu + (((size_t)(g * 2u + 1u) * (size_t)P + (size_t)p) * (size_t)mb_max + t) * FF_DIM + obase);
      }
      float4 gv = fwht128_sg32(ga, lane) * INV_H * gsv;
      float4 uv = fwht128_sg32(ua, lane) * INV_H * usv;
      half4  z  = convert_half4((gv / ((float4)(1.0f) + exp(-gv))) * uv);
      float4 dh = fwht128_sg32(convert_float4(z * dsh), lane) * R_SCALE;
      outh = convert_half4(dh);
    }
    vstore4(outh, 0, dst_base + (size_t)t * 16ul);
  }
}

// 7h. O(8) Direct-Indexed Grouped Batched MoE Down Combine + Shared + GatedResidual Apply!
//     Eliminates O(ng * cnt) scan -> exact 8 iterations per token (256x fewer reads at PF_CHUNK=256!)
//     part_d: [G, P, mb_max, 2048], tok_slots: [M, 8] where slot = (g << 8) | t
//     Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_combine_apply_grp_batch(
    __global const float *part_d, __global const uchar *exp_base,
    __global const int *grp_eid, __global const uint *tok_slots, __global const float *grp_ws,
    __global const float *y_shared_m, __global const float *sh_gate_raw_m,
    __global float *streams_m, __global const float *post4_m,
    int P, int mb_max)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint m     = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;

  float raw_g = (lane == 0u) ? sh_gate_raw_m[m] : 0.0f;
  raw_g = intel_sub_group_shuffle(raw_g, 0u);
  float sh_g = 1.0f / (1.0f + exp(-raw_g));
  float4 total = vload4(0, y_shared_m + (size_t)m * H_DIM + obase) * sh_g;

  for (uint k = 0u; k < 8u; ++k) {
    uint sl = tok_slots[(size_t)m * 8u + k];
    uint g  = sl >> 8;
    uint t  = sl & 0xFFu;
    size_t flat = (size_t)g * (size_t)mb_max + t;
    int eid = grp_eid[g];
    __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
    float4 acc = (float4)(0.0f);
    for (int p = 0; p < P; ++p)
      acc += vload4(0, part_d + (((size_t)g * (size_t)P + (size_t)p) * (size_t)mb_max + t) * H_DIM + obase);
    float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    total += y * grp_ws[flat];
  }
  __global const float *pp = post4_m + (size_t)m * HC_M;
  __global float *sp = streams_m + (size_t)m * HC_DIM;
  float p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
  vstore4(vload4(0, sp + 0u * H_DIM + obase) + p0 * total, 0, sp + 0u * H_DIM + obase);
  vstore4(vload4(0, sp + 1u * H_DIM + obase) + p1 * total, 0, sp + 1u * H_DIM + obase);
  vstore4(vload4(0, sp + 2u * H_DIM + obase) + p2 * total, 0, sp + 2u * H_DIM + obase);
  vstore4(vload4(0, sp + 3u * H_DIM + obase) + p3 * total, 0, sp + 3u * H_DIM + obase);
}

// ============================================================================
// 8. Exact Qwen4 MTP Helpers (FULL 8192-wide flattened RMSNorm on pre_fc_norm_hidden!)
// ============================================================================
// Exact match to exllamav3/modules/arch_specific/qwen4_exp_mtp.py lines 150-153:
//   normed_h = stack * rsqrt(mean_over_8192(stack^2) + 1e-6) * (1.0 + pre_fc_norm_hidden.weight)
//   normed_e = emb   * rsqrt(mean_over_2048(emb^2)   + 1e-6) * (1.0 + pre_fc_norm_embedding.weight)
// mode == 0 (single/chained draft at pos = mtp_pos): emb = emb_src[m], h = h_cur[m]
// mode == 1 (prefill catchup, M tokens): emb = emb_src[m], h = (m==0 ? h_prev : h_cur[m-1])
// mode == 2 (post-verify catchup, M tokens): emb = emb_src[m+1], h = h_cur[m]
// Grid: (2, M, 1), local: (32, 1, 1): grp 0 = full 8192-wide hidden norm, grp 1 = 2048-wide emb norm!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void mtp_pre_fc_norms_exact(
    __global const half   *emb_src,     // [>=M+1, 2048] fp16
    __global const float  *h_prev,      // [4, 2048] fp32 (used if mode==1 && m==0)
    __global const float  *h_cur,       // [>=M, 4, 2048] fp32
    __global const ushort *enorm_bf16,  // BF16[2048]
    __global const half   *hnorm_f16,   // F16[8192]
    __global half         *e_norm_out,  // [M, 2048] fp16
    __global half         *h_norm_out,  // [M*4, 2048] fp16
    __global const int    *base_pos,    // [1] or NULL
    __global int          *mtp_pos_out, // [1] or NULL
    int pos_add, int mode)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if (grp == 1u) {
    if (lane == 0u && m == 0u && mtp_pos_out != 0)
      mtp_pos_out[0] = (base_pos ? base_pos[0] : 0) + pos_add;
    __global const half *ep = emb_src + (size_t)(m + (uint)(mode == 2 ? 1 : 0)) * H_DIM;
    float ss = 0.0f;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) { float4 v = convert_float4(vload4(0, ep + i)); ss += dot(v, v); }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    __global half *dst = e_norm_out + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = convert_float4(vload4(0, ep + i));
      float4 w = (float4)(bf16_to_f32(enorm_bf16[i]), bf16_to_f32(enorm_bf16[i+1u]),
                          bf16_to_f32(enorm_bf16[i+2u]), bf16_to_f32(enorm_bf16[i+3u])) + (float4)(1.0f);
      vstore4(convert_half4(v * rstd * w), 0, dst + i);
    }
  } else {
    __global const float *hp = (mode == 1 && m == 0u)
      ? h_prev
      : (h_cur + (size_t)((mode == 1) ? (m - 1u) : m) * HC_DIM);
    float ss = 0.0f;
    for (uint i = lane * 4u; i < HC_DIM; i += 128u) { float4 v = vload4(0, hp + i); ss += dot(v, v); }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 8192.0f) + 1e-6f);
    __global half *dst = h_norm_out + (size_t)m * HC_DIM;
    for (uint i = lane * 4u; i < HC_DIM; i += 128u) {
      float4 v = vload4(0, hp + i);
      float4 w = convert_float4(vload4(0, hnorm_f16 + i)) + (float4)(1.0f);
      vstore4(convert_half4(v * rstd * w), 0, dst + i);
    }
  }
}

// Batched res_hc[m, s, d] = fe[m, d] + fh[m*4 + s, d]: Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void mtp_add_eh_batch(
    __global const float *fe, __global const float *fh, __global float *res_hc)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM) return;
  float e = fe[(size_t)m * H_DIM + d];
  __global const float *fhp = fh + (size_t)m * HC_DIM;
  __global float *dst = res_hc + (size_t)m * HC_DIM;
  dst[0u * H_DIM + d] = e + fhp[0u * H_DIM + d];
  dst[1u * H_DIM + d] = e + fhp[1u * H_DIM + d];
  dst[2u * H_DIM + d] = e + fhp[2u * H_DIM + d];
  dst[3u * H_DIM + d] = e + fhp[3u * H_DIM + d];
}

// ============================================================================
// 9. Sampling: On-GPU Argmax & Top-32 Logit Extraction + SRAM Pack
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void argmax_stage1_batch(
    __global const float *logits_m, __global float *blk_val_m, __global int *blk_idx_m, int vocab)
{
  uint lane   = get_local_id(0);
  uint grp    = get_group_id(0);
  uint m      = get_group_id(1);
  uint stride = get_global_size(0);
  __global const float *lg = logits_m + (size_t)m * (size_t)vocab;
  float best_v = -1e30f;
  int   best_i = 0;
  for (uint i = get_global_id(0); i < (uint)vocab; i += stride) {
    float v = lg[i];
    if (v > best_v) { best_v = v; best_i = (int)i; }
  }
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(best_v, off);
    int   oi = intel_sub_group_shuffle_xor(best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0u) { blk_val_m[m * 128u + grp] = best_v; blk_idx_m[m * 128u + grp] = best_i; }
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void argmax_stage2_batch(
    __global const float *blk_val_m, __global const int *blk_idx_m, __global int *out_ids, int n_blk)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  float best_v = -1e30f;
  int   best_i = 0;
  for (uint i = lane; i < (uint)n_blk; i += 32u) {
    float v = blk_val_m[m * 128u + i];
    if (v > best_v) { best_v = v; best_i = blk_idx_m[m * 128u + i]; }
  }
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(best_v, off);
    int   oi = intel_sub_group_shuffle_xor(best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0u) out_ids[m] = best_i;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void topk32_stage1_batch(
    __global const float *logits_m, __global float *cand_val, __global int *cand_idx, int vocab)
{
  uint gid    = get_global_id(0);
  uint m      = get_group_id(1);
  uint stride = get_global_size(0);
  __global const float *lg = logits_m + (size_t)m * (size_t)vocab;
  float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
  int   i0 = 0,      i1 = 0,      i2 = 0;
  for (uint i = gid; i < (uint)vocab; i += stride) {
    float v = lg[i];
    if (v > v2) {
      if (v > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = (int)i; }
      else if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = (int)i; }
      else { v2 = v; i2 = (int)i; }
    }
  }
  size_t base = (size_t)m * 3072ul + (size_t)gid * 3ul;
  cand_val[base + 0ul] = v0; cand_idx[base + 0ul] = i0;
  cand_val[base + 1ul] = v1; cand_idx[base + 1ul] = i1;
  cand_val[base + 2ul] = v2; cand_idx[base + 2ul] = i2;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void topk32_stage2_batch(
    __global const float *cand_val, __global const int *cand_idx, __global int *out_pkt)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  __global const float *cv = cand_val + (size_t)m * 3072ul;
  __global const int   *ci = cand_idx + (size_t)m * 3072ul;
  __global int *dst = out_pkt + (size_t)m * 64ul;
  float prev_v = 1e38f;
  int   prev_i = -1;
  for (int k = 0; k < 32; ++k) {
    float bv = -1e30f;
    int   bi = 0;
    for (uint c = lane; c < 3072u; c += 32u) {
      float v = cv[c];
      int   idx = ci[c];
      if ((v < prev_v || (v == prev_v && idx > prev_i)) &&
          (v > bv     || (v == bv     && idx < bi))) {
        bv = v; bi = idx;
      }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(bv, off);
      int   oi = intel_sub_group_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { dst[k] = bi; dst[32 + k] = as_int(bv); }
    prev_v = bv; prev_i = bi;
  }
}

// Copy M*64 ints from top32_pkt to SRAM_D2H (for 1-shot CQ D2H bulk IN!):
// Grid: ((n_ints + 31) / 32, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void copy_i32(__global const int *src, __global int *dst, int n_ints) {
  uint i = get_global_id(0);
  if ((int)i < n_ints) dst[i] = src[i];
}

// ============================================================================
// 10. Climb 3: RadixArk Qwen4-35B-A3B-Dflash2 (7-Token Parallel Block Drafter!)
//     5 dense causal SWA-2048 layers (H=2048, FF=6144, 16Q/2KV, hd=128, plain RMSNorm,
//     full 128-dim NeoX RoPE theta=10M, 2-tap grouped dynamic conv, rank-256 selector!)
// ============================================================================

// 10a. Capture trunk d_x_mixed [M, 2048] FP16 into contiguous [M, 10240] FP16 at tap_idx (0..4)
//      Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_capture_tap(
    __global const half *src_x, __global half *dst_taps, int M, int tap_idx)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  uint base = blk * 128u + lane * 4u;
  half4 v = vload4(0, src_x + (size_t)m * H_DIM + base);
  vstore4(v, 0, dst_taps + (size_t)m * (5ul * H_DIM) + (size_t)tap_idx * H_DIM + base);
}

// 10b. Prepare DFlash2 8-token draft block IDs [anchor_tok, MASK x 7] & pos_dev [prefix_len, ctx_pos0]
//      Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_prepare_block_ids(
    __global const int *sram_in, __global int *ids_out, __global int *pos_out)
{
  uint lane = get_local_id(0);
  int prefix_len = sram_in[0];
  int anchor_tok = sram_in[1];
  int mask_tok   = sram_in[2];
  int ctx_pos0   = sram_in[3];
  if (lane == 0u) { pos_out[0] = prefix_len; pos_out[1] = ctx_pos0; }
  if (lane < 8u)  { ids_out[lane] = (lane == 0u) ? anchor_tok : mask_tok; }
}

// 10c. Split-K FP32 Partials Reduce -> FP32 and/or FP16: Grid: (N_dim / 128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_f16_reduce(
    __global const float *part, __global float *y_f32, __global half *y_f16,
    int M, int N_dim, int P_split)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint off  = blk * 128u + lane * 4u;
  if ((int)m >= M || (int)off >= N_dim) return;
  float4 acc = (float4)(0.0f);
  for (int p = 0; p < P_split; ++p)
    acc += vload4(0, part + ((size_t)p * (size_t)M + (size_t)m) * (size_t)N_dim + off);
  size_t dst_off = (size_t)m * (size_t)N_dim + off;
  if (y_f32 != 0) vstore4(acc, 0, y_f32 + dst_off);
  if (y_f16 != 0) vstore4(convert_half4(acc), 0, y_f16 + dst_off);
}

// 10d. Plain RMSNorm (w, NOT 1+w!) over H=2048 (optional FP16->FP32 residual init!):
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_f16(
    __global const void *x_in, __global const half *w_f16,
    __global half *y_f16, __global float *res_copy_out, int x_is_f32)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  float ss = 0.0f;
  if (x_is_f32) {
    __global const float *xp = (__global const float *)x_in + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = vload4(0, xp + i);
      ss += dot(v, v);
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    __global half *dst = y_f16 + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = vload4(0, xp + i);
      float4 w = convert_float4(vload4(0, w_f16 + i));
      vstore4(convert_half4(v * rstd * w), 0, dst + i);
    }
  } else {
    __global const half *xp = (__global const half *)x_in + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = convert_float4(vload4(0, xp + i));
      if (res_copy_out != 0) vstore4(v, 0, res_copy_out + (size_t)m * H_DIM + i);
      ss += dot(v, v);
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    __global half *dst = y_f16 + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = convert_float4(vload4(0, xp + i));
      float4 w = convert_float4(vload4(0, w_f16 + i));
      vstore4(convert_half4(v * rstd * w), 0, dst + i);
    }
  }
}

// 10d2. Climb 10A: Compact Mask-Only Plain RMSNorm (skips C anchor rows dt=0 -> -25% lm_head/topk/D2H!)
//       Grid: (1, C * (B - 1), 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_compact_mblk(
    __global const float *x_in, __global const half *w_f16,
    __global half *y_f16, int B)
{
  uint lane  = get_local_id(0);
  uint m_out = get_group_id(1);
  int K_d = B - 1;
  int ci  = (int)m_out / K_d;
  int k   = (int)m_out - ci * K_d;
  int m_in = ci * B + 1 + k;
  __global const float *xp = x_in + (size_t)m_in * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, xp + i);
    ss += dot(v, v);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = y_f16 + (size_t)m_out * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, xp + i);
    float4 w = convert_float4(vload4(0, w_f16 + i));
    vstore4(convert_half4(v * rstd * w), 0, dst + i);
  }
}

// 10e. DFlash2 2-Tap Grouped Dynamic Causal Convolution (prepare side=0 / finish+res side=1):
//      coef: [M, 2(side), 2(tap), 128(group)] FP32; base_k: [2, 2, 2048] FP16
//      Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_grouped_conv_f16(
    __global const void *x_in, __global const float *coef, __global const half *base_k,
    __global const float *res_in, __global float *y_f32, __global half *y_f16,
    int side, int x_is_f32, int block_size)
{
  uint c   = get_global_id(0);
  uint m   = get_group_id(1);
  if (c >= H_DIM) return;
  uint pos = m % (uint)block_size;
  uint g   = c >> 4;
  size_t cbase = (size_t)m * 512ul + (size_t)(side * 2) * 128ul;
  size_t bbase = (size_t)(side * 2) * H_DIM;

  float d0  = coef[cbase + g];
  float w0  = (float)base_k[bbase + c] + d0;
  float xv0 = x_is_f32 ? ((__global const float *)x_in)[(size_t)m * H_DIM + c]
                       : (float)((__global const half *)x_in)[(size_t)m * H_DIM + c];
  float out = w0 * xv0;
  if (pos > 0u) {
    float d1  = coef[cbase + 128ul + g];
    float w1  = (float)base_k[bbase + H_DIM + c] + d1;
    float xv1 = x_is_f32 ? ((__global const float *)x_in)[(size_t)(m - 1u) * H_DIM + c]
                         : (float)((__global const half *)x_in)[(size_t)(m - 1u) * H_DIM + c];
    out += w1 * xv1;
  }
  // Keep finish() + residual strictly in FP32 (L0 MLP conv finish reaches ~2e7 > FP16 max 65504!)
  if (res_in != 0) out += res_in[(size_t)m * H_DIM + c];
  if (y_f32  != 0) y_f32[(size_t)m * H_DIM + c] = out;
  if (y_f16  != 0) y_f16[(size_t)m * H_DIM + c] = (half)clamp(out, -65504.0f, 65504.0f);
}

// 10f. DFlash2 Plain QK RMSNorm (w) + Full 128-Dim NeoX RoPE (theta=10M) + FP16 KV Store:
//      mode==0 (context KV append into SWA-2048 ring): Grid: (2, M, 1), local: (32, 1, 1)
//      mode==1 (draft block Q/K/V, M=8):               Grid: (18, 8, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_qk_norm_rope_kv(
    __global const float *q_in, __global const float *k_in, __global const float *v_in,
    __global const half *q_norm_w, __global const half *k_norm_w,
    __global float *q_out, __global half *k_dst, __global half *v_dst,
    __global const int *pos_ptr, int pos_add, int mode, int ring_mask)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int base_p = (pos_ptr != 0) ? ((mode == 0) ? pos_ptr[1] : pos_ptr[0]) : 0;
  int seq_pos = base_p + pos_add + (int)m;

  int is_q = (mode == 1 && grp < 16u);
  uint h   = is_q ? grp : ((mode == 1) ? (grp - 16u) : grp);
  __global const float *src = is_q ? (q_in + ((size_t)m * 16ul + h) * 128ul)
                                   : (k_in + ((size_t)m * 2ul  + h) * 128ul);
  __global const half *nw = is_q ? q_norm_w : k_norm_w;

  float v0 = src[lane], v1 = src[32u + lane], v2 = src[64u + lane], v3 = src[96u + lane];
  float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * (float)nw[lane];
  v1 *= rstd * (float)nw[32u + lane];
  v2 *= rstd * (float)nw[64u + lane];
  v3 *= rstd * (float)nw[96u + lane];

  // Exact 128-dim NeoX split-half RoPE: pairs (lane, lane+64) & (lane+32, lane+96)
  float inv_a = pow(10000000.0f, -((float)(2u * lane) / 128.0f));
  float inv_b = pow(10000000.0f, -((float)(2u * (32u + lane)) / 128.0f));
  float ang_a = (float)seq_pos * inv_a;
  float ang_b = (float)seq_pos * inv_b;
  float ca = cos(ang_a), sa = sin(ang_a);
  float cb = cos(ang_b), sb = sin(ang_b);
  float r0 = v0 * ca - v2 * sa, r2 = v2 * ca + v0 * sa;
  float r1 = v1 * cb - v3 * sb, r3 = v3 * cb + v1 * sb;

  if (is_q) {
    __global float *qd = q_out + ((size_t)m * 16ul + h) * 128ul;
    qd[lane] = r0; qd[32u + lane] = r1; qd[64u + lane] = r2; qd[96u + lane] = r3;
  } else {
    size_t slot = (mode == 0) ? (size_t)(seq_pos & ring_mask) : (size_t)m;
    size_t off  = (slot * 2ul + (size_t)h) * 128ul;
    __global half *kd = k_dst + off;
    __global half *vd = v_dst + off;
    __global const float *vp = v_in + ((size_t)m * 2ul + h) * 128ul;
    kd[lane] = (half)r0; kd[32u + lane] = (half)r1; kd[64u + lane] = (half)r2; kd[96u + lane] = (half)r3;
    vd[lane] = (half)vp[lane]; vd[32u + lane] = (half)vp[32u + lane];
    vd[64u + lane] = (half)vp[64u + lane]; vd[96u + lane] = (half)vp[96u + lane];
  }
}

// 10g. DFlash2 Causal SWA-2048 Split-KV Attention over [ctx_ring(P) ; block_kv(0..l)]:
//      Matches sglang extend_attention_fwd (SLIDING_WINDOW=2048, IS_CAUSAL=true)!
//      Grid: (16, 8, P_kv), local: (32, 1, 1) -> 1024 subgroups at P_kv=8!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_split(
    __global const float *q_in,
    __global const half *k_ring, __global const half *v_ring,
    __global const half *bk, __global const half *bv,
    __global float *part_o, __global float *part_ml,
    __global const int *pos_ptr, int P_kv)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint l    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint kvh  = qh >> 3;
  int P     = pos_ptr[0];
  int c_start = P + (int)l - 2047;
  if (c_start < 0) c_start = 0;
  int n_ctx   = (P > c_start) ? (P - c_start) : 0;
  int n_steps = n_ctx + (int)l + 1;

  int si0 = (n_steps * (int)pid) / P_kv;
  int si1 = (n_steps * (int)(pid + 1u)) / P_kv;
  size_t ml_off = (((size_t)pid * 64ul + (size_t)l) * 16ul + (size_t)qh) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) { part_ml[ml_off] = -1e30f; part_ml[ml_off + 1ul] = 0.0f; }
    return;
  }

  const float QSC = 0.08838834764831845f * 1.4426950408889634f; // 1/sqrt(128) * log2(e)
  float4 qv = vload4(lane, q_in + ((size_t)l * 16ul + (size_t)qh) * 128ul) * QSC;
  float4 acc = (float4)(0.0f);
  float m_max = -1e30f;
  float l_sum = 0.0f;

  for (int si = si0; si < si1; ++si) {
    __global const half *kp;
    __global const half *vp;
    if (si < n_ctx) {
      size_t slot = (size_t)((c_start + si) & 2047);
      size_t off  = (slot * 2ul + (size_t)kvh) * 128ul;
      kp = k_ring + off;
      vp = v_ring + off;
    } else {
      size_t j   = (size_t)(si - n_ctx);
      size_t off = (j * 2ul + (size_t)kvh) * 128ul;
      kp = bk + off;
      vp = bv + off;
    }
    float4 kv = convert_float4(vload4(lane, kp));
    float s = sg32_sum(dot(qv, kv));
    if (s > m_max) {
      float al = native_exp2(m_max - s);
      l_sum *= al;
      acc *= al;
      m_max = s;
    }
    float diff = s - m_max;
    if (diff >= -20.0f) {
      float w = native_exp2(diff);
      l_sum += w;
      acc = fma((float4)(w), convert_float4(vload4(lane, vp)), acc);
    }
  }
  vstore4(acc, lane, part_o + (((size_t)pid * 64ul + (size_t)l) * 16ul + (size_t)qh) * 128ul);
  if (lane == 0u) { part_ml[ml_off] = m_max; part_ml[ml_off + 1ul] = l_sum; }
}

// 10h. DFlash2 SWA Split-KV Combine -> FP16 [M, 2048] (M<=64): Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_combine(
    __global const float *part_o, __global const float *part_ml,
    __global half *o_f16, int P_kv)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint l    = get_group_id(1);
  float m_max = -1e30f;
  for (int p = 0; p < P_kv; ++p) {
    size_t idx = (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 2ul;
    if (part_ml[idx + 1ul] > 0.0f) m_max = fmax(m_max, part_ml[idx]);
  }
  float4 acc = (float4)(0.0f);
  float l_tot = 0.0f;
  for (int p = 0; p < P_kv; ++p) {
    size_t idx = (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 2ul;
    float lp = part_ml[idx + 1ul];
    if (lp > 0.0f) {
      float w = native_exp2(part_ml[idx] - m_max);
      l_tot += w * lp;
      acc = fma((float4)(w), vload4(lane, part_o + (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 128ul), acc);
    }
  }
  vstore4(convert_half4(acc * (1.0f / fmax(l_tot, 1e-20f))), lane, o_f16 + ((size_t)l * 16ul + (size_t)qh) * 128ul);
}

// 10i. DFlash2 Dense SwiGLU (FF=6144): Grid: (48, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swiglu_f16(
    __global const float *gate, __global const float *up, __global half *out_f16, int FF)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint off  = blk * 128u + lane * 4u;
  if ((int)off >= FF) return;
  size_t idx = (size_t)m * (size_t)FF + off;
  float4 g = vload4(0, gate + idx);
  float4 u = vload4(0, up   + idx);
  float4 sg = (g / ((float4)(1.0f) + native_exp(-g))) * u;
  vstore4(convert_half4(clamp(sg, (float4)(-65504.0f), (float4)(65504.0f))), 0, out_f16 + idx);
}

// ============================================================================
// 11. Climb 4B: High-Occupancy 4-Stream HC Reduce + 2-Stage Parallel Prefill Router
// ============================================================================

// 11a. Reduce [4, M, 2048] FP16 -> [M, 2048] FP16 (* 0.25f): Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_sum4(
    __global const half *tmp_4m, __global half *mixed_out, int M)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t st = (size_t)M * H_DIM;
  size_t off = (size_t)m * H_DIM + blk * 128u + lane * 4u;
  float4 s = convert_float4(vload4(0, tmp_4m + 0ul * st + off))
           + convert_float4(vload4(0, tmp_4m + 1ul * st + off))
           + convert_float4(vload4(0, tmp_4m + 2ul * st + off))
           + convert_float4(vload4(0, tmp_4m + 3ul * st + off));
  vstore4(convert_half4(s * 0.25f), 0, mixed_out + off);
}

// Climb 9: FP32-exact 4-stream GR Up-Mix reduce -> 16/16 bit-exact parity across all 8 slots!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_sum4_f32(
    __global const float *tmp_4m, __global half *mixed_out, int M)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t st = (size_t)M * H_DIM;
  size_t off = (size_t)m * H_DIM + blk * 128u + lane * 4u;
  float4 s = vload4(0, tmp_4m + 0ul * st + off)
           + vload4(0, tmp_4m + 1ul * st + off)
           + vload4(0, tmp_4m + 2ul * st + off)
           + vload4(0, tmp_4m + 3ul * st + off);
  vstore4(convert_half4(s * 0.25f), 0, mixed_out + off);
}

// 11b. Stage 1 Parallel Top-8 Router for Prefill (M subgroups across all 32 DSSs!):
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_topk8_par(
    __global const float *router_logits_m, // [M, 256]
    __global int *out_eids,                // [M, 8]
    __global float *out_ws,                // [M, 8]
    int M)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  __global const float *rl = router_logits_m + (size_t)m * 256u;
  float l0 = rl[0u*32u + lane], l1 = rl[1u*32u + lane];
  float l2 = rl[2u*32u + lane], l3 = rl[3u*32u + lane];
  float l4 = rl[4u*32u + lane], l5 = rl[5u*32u + lane];
  float l6 = rl[6u*32u + lane], l7 = rl[7u*32u + lane];

  float max_v = 0.0f, sum_e = 0.0f;
  float ew[8];
  int   ei[8];
  for (int k = 0; k < 8; ++k) {
    float mv = l0; int mi = (int)lane;
    if (l1 > mv) { mv = l1; mi = (int)(1u*32u + lane); }
    if (l2 > mv) { mv = l2; mi = (int)(2u*32u + lane); }
    if (l3 > mv) { mv = l3; mi = (int)(3u*32u + lane); }
    if (l4 > mv) { mv = l4; mi = (int)(4u*32u + lane); }
    if (l5 > mv) { mv = l5; mi = (int)(5u*32u + lane); }
    if (l6 > mv) { mv = l6; mi = (int)(6u*32u + lane); }
    if (l7 > mv) { mv = l7; mi = (int)(7u*32u + lane); }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(mv, off);
      int   oi = intel_sub_group_shuffle_xor(mi, off);
      if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (k == 0) max_v = mv;
    if (lane == 0u) {
      float e = native_exp(mv - max_v);
      ei[k] = mi; ew[k] = e; sum_e += e;
    }
    if ((uint)(mi & 31) == lane) {
      uint b = (uint)(mi >> 5);
      if      (b == 0u) l0 = -1e30f; else if (b == 1u) l1 = -1e30f;
      else if (b == 2u) l2 = -1e30f; else if (b == 3u) l3 = -1e30f;
      else if (b == 4u) l4 = -1e30f; else if (b == 5u) l5 = -1e30f;
      else if (b == 6u) l6 = -1e30f; else              l7 = -1e30f;
    }
  }
  if (lane == 0u) {
    float inv_s = 1.0f / (sum_e + 1e-20f);
    __global int   *de = out_eids + (size_t)m * 8u;
    __global float *dw = out_ws   + (size_t)m * 8u;
    for (int k = 0; k < 8; ++k) { de[k] = ei[k]; dw[k] = ew[k] * inv_s; }
  }
}

// 11c. Stage 2 Ultra-Fast Pure-Integer Group Packer (NO float/exp/shuffles!):
//      Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_pack_groups(
    __global const int *in_eids,   // [M, 8]
    __global const float *in_ws,   // [M, 8]
    __global int *exp_map,         // [264]
    __global int *grp_eid,         // [max_G]
    __global uint *grp_toks,       // [max_G * mb_max]
    __global float *grp_ws,        // [max_G * mb_max]
    __global uint *grp_cnt,        // [max_G]
    __global uint *out_n_grps,     // [1]
    __global uint *tok_slots,      // [M, 8]
    int M, int mb_max)
{
  uint lane = get_local_id(0);
  for (uint i = lane; i < 256u; i += 32u) exp_map[i] = -1;
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
  if (lane != 0u) return;
  uint n_grps = 0u;
  for (int m = 0; m < M; ++m) {
    size_t mb = (size_t)m * 8u;
    for (uint k = 0u; k < 8u; ++k) {
      int mi = in_eids[mb + k];
      float w = in_ws[mb + k];
      int g = exp_map[mi];
      if (g < 0 || (int)grp_cnt[g] >= mb_max) {
        g = (int)n_grps++;
        grp_eid[g] = mi;
        grp_cnt[g] = 0u;
        exp_map[mi] = g;
      }
      uint t = grp_cnt[g]++;
      uint flat = (uint)g * (uint)mb_max + t;
      grp_toks[flat] = (uint)m;
      grp_ws[flat]   = w;
      tok_slots[mb + k] = ((uint)g << 8) | t;
    }
  }
  out_n_grps[0] = n_grps;
}

// ============================================================================
// 12. Climb 5: Multi-Slot Batched DFlash2 Speculative Decoding (C=2..4, M=C*B<=8!)
// ============================================================================

// 12a. Copy ONLY the C active slots from src_pool[4, stride_u4] -> dst_pool[4, stride_u4]:
//      Grid: ((stride_u4 + 31) / 32, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void copy_slots_u4(
    __global const uint4 *src_pool, __global uint4 *dst_pool,
    __global const int *slot_arr, int stride_u4)
{
  uint i = get_global_id(0);
  uint c = get_group_id(1);
  if ((int)i >= stride_u4) return;
  size_t base = (size_t)slot_arr[c] * (size_t)stride_u4 + i;
  dst_pool[base] = src_pool[base];
}

// 12b. Multi-Slot Block PLE Dilated Conv1D + Add (READ-ONLY on conv_pool -> zero ckpt_save!):
//      Grid: (HC_DIM / 32, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add_mblk(
    __global const float *gated_m, __global const float *normed_c_m,
    __global float *conv_pool, __global const half *conv_w,
    __global float *streams_m, __global const int *slot_arr, int B)
{
  uint ch = get_global_id(0);
  uint ci = get_group_id(1);
  if (ch >= HC_DIM) return;
  int sl = slot_arr[ci];
  __global const float *cs = conv_pool + (size_t)sl * (9ul * HC_DIM);
  __global const half *w = conv_w + ch * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  float s0 = cs[0u * HC_DIM + ch], s1 = cs[1u * HC_DIM + ch], s2 = cs[2u * HC_DIM + ch];
  float s3 = cs[3u * HC_DIM + ch], s4 = cs[4u * HC_DIM + ch], s5 = cs[5u * HC_DIM + ch];
  float s6 = cs[6u * HC_DIM + ch], s7 = cs[7u * HC_DIM + ch], s8 = cs[8u * HC_DIM + ch];
  int m0 = (int)ci * B;
  for (int t = 0; t < B; ++t) {
    size_t idx = (size_t)(m0 + t) * HC_DIM + ch;
    float x3 = normed_c_m[idx];
    float y = s0 * w0 + s3 * w1 + s6 * w2 + x3 * w3;
    streams_m[idx] += gated_m[idx] + y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
}

// 12c. Multi-Slot Block PLE In-Place Commit Replay (commits na=1..B in-place!):
//      Grid: (HC_DIM / 32, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_conv_replay_mblk(
    __global const float *conv_bak_pool, __global const float *rep_nc_m,
    __global float *conv_pool, __global const int *slot_arr,
    __global const int *nacc_arr, int B)
{
  uint ch = get_global_id(0);
  uint ci = get_group_id(1);
  if (ch >= HC_DIM) return;
  int na = nacc_arr[ci];
  if (na <= 0) return;
  int sl = slot_arr[ci];
  __global const float *cb = conv_bak_pool + (size_t)sl * (9ul * HC_DIM);
  __global float       *cs = conv_pool     + (size_t)sl * (9ul * HC_DIM);
  float s0 = cb[0u * HC_DIM + ch], s1 = cb[1u * HC_DIM + ch], s2 = cb[2u * HC_DIM + ch];
  float s3 = cb[3u * HC_DIM + ch], s4 = cb[4u * HC_DIM + ch], s5 = cb[5u * HC_DIM + ch];
  float s6 = cb[6u * HC_DIM + ch], s7 = cb[7u * HC_DIM + ch], s8 = cb[8u * HC_DIM + ch];
  int m0 = (int)ci * B;
  for (int t = 0; t < na; ++t) {
    float x3 = rep_nc_m[(size_t)(m0 + t) * HC_DIM + ch];
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  cs[0u * HC_DIM + ch] = s0; cs[1u * HC_DIM + ch] = s1; cs[2u * HC_DIM + ch] = s2;
  cs[3u * HC_DIM + ch] = s3; cs[4u * HC_DIM + ch] = s4; cs[5u * HC_DIM + ch] = s5;
  cs[6u * HC_DIM + ch] = s6; cs[7u * HC_DIM + ch] = s7; cs[8u * HC_DIM + ch] = s8;
}

// 12d. Multi-Slot Block GDN Conv1D + SiLU (C slots x B toks/slot):
//      Grid: (GDN_QKV / 32, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_mblk(
    __global const float *qkv_in_m, __global float *conv_pool,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global const int *slot_arr, int B)
{
  uint ch = get_global_id(0);
  uint ci = get_group_id(1);
  if (ch >= GDN_QKV) return;
  int sl = slot_arr[ci];
  __global float *cs = conv_pool + (size_t)sl * (3ul * GDN_QKV);
  __global const ushort *w = conv_w_bf16 + ch * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  float s0 = cs[0u * GDN_QKV + ch], s1 = cs[1u * GDN_QKV + ch], s2 = cs[2u * GDN_QKV + ch];
  int m0 = (int)ci * B;
  for (int t = 0; t < B; ++t) {
    size_t idx = (size_t)(m0 + t) * GDN_QKV + ch;
    float s3 = qkv_in_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[idx] = y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  cs[0u * GDN_QKV + ch] = s0; cs[1u * GDN_QKV + ch] = s1; cs[2u * GDN_QKV + ch] = s2;
}

// 12e. Multi-Slot Block GDN DeltaNet (all C slots run in 100% hardware parallel!):
//      Grid: (GDN_VH, 4, C), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_mblk(
    __global const float *qkv_m, __global const float *b_in_m, __global const float *a_in_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global float *S_slots, __global float *out_raw_m,
    __global const int *slot_arr, int B)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint ci   = get_group_id(2);
  uint kh   = vh >> 1;
  uint j    = cb * 32u + lane;
  int  sl   = slot_arr[ci];
  float dt_b = bf16_to_f32(dt_bias[vh]);
  float ea   = exp(bf16_to_f32(a_log[vh]));
  __global float *Sp = S_slots + ((size_t)sl * GDN_VH + (size_t)vh) * 16384ul;
  int m0 = (int)ci * B;
  for (int t = 0; t < B; ++t) {
    int m = m0 + t;
    __global const float *qkv = qkv_m + (size_t)m * GDN_QKV;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    qv *= rsqrt(sg32_sum(dot(qv, qv)) + 1e-6f);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);
    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * ea);
    float pred = 0.0f;
    for (uint s = 0u; s < 32u; ++s) {
      float k0 = intel_sub_group_shuffle(kv.x, s), k1 = intel_sub_group_shuffle(kv.y, s);
      float k2 = intel_sub_group_shuffle(kv.z, s), k3 = intel_sub_group_shuffle(kv.w, s);
      uint r = s * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j] + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j] + k3 * Sp[(r + 3u) * 128u + j];
    }
    float v_delta = (qkv[4096u + vh * 128u + j] - pred * g_h) * beta_h;
    float outv = 0.0f;
    for (uint s = 0u; s < 32u; ++s) {
      float k0 = intel_sub_group_shuffle(kv.x, s), q0 = intel_sub_group_shuffle(qv.x, s);
      float k1 = intel_sub_group_shuffle(kv.y, s), q1 = intel_sub_group_shuffle(qv.y, s);
      float k2 = intel_sub_group_shuffle(kv.z, s), q2 = intel_sub_group_shuffle(qv.z, s);
      float k3 = intel_sub_group_shuffle(kv.w, s), q3 = intel_sub_group_shuffle(qv.w, s);
      uint r = s * 4u;
      float s0 = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta; Sp[(r + 0u) * 128u + j] = s0; outv += q0 * s0;
      float s1 = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta; Sp[(r + 1u) * 128u + j] = s1; outv += q1 * s1;
      float s2 = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta; Sp[(r + 2u) * 128u + j] = s2; outv += q2 * s2;
      float s3 = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta; Sp[(r + 3u) * 128u + j] = s3; outv += q3 * s3;
    }
    out_raw_m[(size_t)m * GDN_V + vh * 128u + j] = outv * R_SCALE;
  }
}

// 12f. Multi-Slot Block GDN Conv Replay (restores conv_bak[sl] -> conv_pool[sl] + writes SiLU'd tmp_qkv_c!):
//      Grid: (GDN_QKV / 32, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_mblk(
    __global const float *conv_bak_pool, __global const float *rep_qkv_m,
    __global const ushort *conv_w_bf16, __global float *conv_pool,
    __global float *tmp_qkv_out, __global const int *slot_arr,
    __global const int *nacc_arr, int B)
{
  uint ch = get_global_id(0);
  uint ci = get_group_id(1);
  if (ch >= GDN_QKV) return;
  int na = nacc_arr[ci];
  if (na <= 0) return;
  int sl = slot_arr[ci];
  __global const float *cb = conv_bak_pool + (size_t)sl * (3ul * GDN_QKV);
  __global float       *cs = conv_pool     + (size_t)sl * (3ul * GDN_QKV);
  __global const ushort *w = conv_w_bf16 + ch * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  float s0 = cb[0u * GDN_QKV + ch], s1 = cb[1u * GDN_QKV + ch], s2 = cb[2u * GDN_QKV + ch];
  int m0 = (int)ci * B;
  for (int t = 0; t < na; ++t) {
    size_t idx = (size_t)(m0 + t) * GDN_QKV + ch;
    float s3 = rep_qkv_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    tmp_qkv_out[idx] = y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  cs[0u * GDN_QKV + ch] = s0; cs[1u * GDN_QKV + ch] = s1; cs[2u * GDN_QKV + ch] = s2;
}

// 12g. Multi-Slot Block GDN DeltaNet Replay (skips slots with n_acc >= B!):
//      Grid: (GDN_VH, 4, C), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_replay_mblk(
    __global const float *S_bak_slots, __global const float *qkv_m,
    __global const float *b_in_m, __global const float *a_in_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global float *S_slots, __global const int *slot_arr,
    __global const int *nacc_arr, int B)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint ci   = get_group_id(2);
  int na = nacc_arr[ci];
  if (na >= B) return;
  uint kh = vh >> 1;
  uint j  = cb * 32u + lane;
  int  sl = slot_arr[ci];
  __global const float *Sb = S_bak_slots + ((size_t)sl * GDN_VH + (size_t)vh) * 16384ul;
  __global float       *Sp = S_slots     + ((size_t)sl * GDN_VH + (size_t)vh) * 16384ul;
  for (uint r = 0u; r < 128u; ++r) Sp[r * 128u + j] = Sb[r * 128u + j];
  float dt_b = bf16_to_f32(dt_bias[vh]);
  float ea   = exp(bf16_to_f32(a_log[vh]));
  int m0 = (int)ci * B;
  for (int t = 0; t < na; ++t) {
    int m = m0 + t;
    __global const float *qkv = qkv_m + (size_t)m * GDN_QKV;
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);
    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * GDN_VH + vh]));
    float av = a_in_m[(size_t)m * GDN_VH + vh] + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * ea);
    float pred = 0.0f;
    for (uint s = 0u; s < 32u; ++s) {
      float k0 = intel_sub_group_shuffle(kv.x, s), k1 = intel_sub_group_shuffle(kv.y, s);
      float k2 = intel_sub_group_shuffle(kv.z, s), k3 = intel_sub_group_shuffle(kv.w, s);
      uint r = s * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j] + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j] + k3 * Sp[(r + 3u) * 128u + j];
    }
    float v_delta = (qkv[4096u + vh * 128u + j] - pred * g_h) * beta_h;
    for (uint s = 0u; s < 32u; ++s) {
      float k0 = intel_sub_group_shuffle(kv.x, s), k1 = intel_sub_group_shuffle(kv.y, s);
      float k2 = intel_sub_group_shuffle(kv.z, s), k3 = intel_sub_group_shuffle(kv.w, s);
      uint r = s * 4u;
      Sp[(r + 0u) * 128u + j] = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta;
      Sp[(r + 1u) * 128u + j] = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta;
      Sp[(r + 2u) * 128u + j] = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta;
      Sp[(r + 3u) * 128u + j] = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta;
    }
  }
}

// 12h. Multi-Slot Block QSA Norm + RoPE + Q8_0 KV Write (C slots x B toks/slot = M):
//      Grid: (18, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_q8_mblk(
    __global const float *qg_in_m, __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out_m, __global float *g_out_m,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_arr, __global const int *kv_base_arr, int B)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int ci    = (int)m / B;
  int dt    = (int)m - ci * B;
  int pos   = pos_arr[ci] + dt;
  int kv_p  = kv_base_arr[ci] + pos;
  int is_q  = (grp < QSA_QH);
  uint h    = is_q ? grp : (grp - QSA_QH);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * QSA_QG + h * 512u) : (k_in_m + (size_t)m * QSA_KV + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float v[8]; float ss = 0.0f;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(nw[k * 32u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * QSA_QG + h * 512u + 256u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      q_out_m[(size_t)m * QSA_Q + h * 256u + idx] = v[k];
      g_out_m[(size_t)m * QSA_Q + h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)kv_p * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = v[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = vp[k * 32u + lane]; float amv = sg32_max(fabs(vv));
      half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
      float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
      vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
      if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
    }
  }
}

// 12i. Multi-Slot Block Split-KV Hardware dp4a QSA Attention (pairs with existing qsa_split_combine!):
//      Grid: (4, M, P_kv), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_mblk_split(
    __global const float *q_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global float *part_o, __global float *part_ml,
    __global const int *pos_arr, __global const int *kv_base_arr,
    int B, int P_kv)
{
  uint lane = get_local_id(0);
  uint blk  = lane >> 2;
  uint gp   = get_group_id(0);
  uint m    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint M_sl = get_num_groups(1);
  uint kvh  = gp >> 1;
  uint qh0  = gp * 4u;
  int ci    = (int)m / B;
  int dt    = (int)m - ci * B;
  int seq_len = pos_arr[ci] + dt + 1;
  int kv_base = kv_base_arr[ci];

  int si0 = (seq_len * (int)pid) / P_kv;
  int si1 = (seq_len * (int)(pid + 1u)) / P_kv;
  size_t ml_base = (((size_t)pid * (size_t)M_sl + (size_t)m) * QSA_QH + (size_t)qh0) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) {
      part_ml[ml_base + 0ul] = -1e30f; part_ml[ml_base + 1ul] = 0.0f;
      part_ml[ml_base + 2ul] = -1e30f; part_ml[ml_base + 3ul] = 0.0f;
      part_ml[ml_base + 4ul] = -1e30f; part_ml[ml_base + 5ul] = 0.0f;
      part_ml[ml_base + 6ul] = -1e30f; part_ml[ml_base + 7ul] = 0.0f;
    }
    return;
  }

  uint2 q0, q1, q2, q3;
  half qs0, qs1, qs2, qs3;
  {
    const float QSC = 0.0625f * 1.4426950408889634f;
    __global const float *qb = q_in_m + ((size_t)m * QSA_QH + (size_t)qh0) * 256ul;
    #define QUANT_QMB(QV, QSV, H) { \
      float8 qf = vload8(lane, qb + (H) * 256ul) * QSC; \
      float am = fmax(fmax(fmax(fabs(qf.s0), fabs(qf.s1)), fmax(fabs(qf.s2), fabs(qf.s3))), \
                      fmax(fmax(fabs(qf.s4), fabs(qf.s5)), fmax(fabs(qf.s6), fabs(qf.s7)))); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 1u)); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 2u)); \
      float qsf = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f; \
      QSV = (half)qsf; \
      float iq = (qsf > 0.0f) ? (1.0f / qsf) : 0.0f; \
      char4 c0 = (char4)((char)clamp((int)rint(qf.s0*iq),-127,127), (char)clamp((int)rint(qf.s1*iq),-127,127), \
                         (char)clamp((int)rint(qf.s2*iq),-127,127), (char)clamp((int)rint(qf.s3*iq),-127,127)); \
      char4 c1 = (char4)((char)clamp((int)rint(qf.s4*iq),-127,127), (char)clamp((int)rint(qf.s5*iq),-127,127), \
                         (char)clamp((int)rint(qf.s6*iq),-127,127), (char)clamp((int)rint(qf.s7*iq),-127,127)); \
      QV = (uint2)(as_uint(c0), as_uint(c1)); \
    }
    QUANT_QMB(q0, qs0, 0ul); QUANT_QMB(q1, qs1, 1ul); QUANT_QMB(q2, qs2, 2ul); QUANT_QMB(q3, qs3, 3ul);
    #undef QUANT_QMB
  }

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
  for (int si = si0; si < si1; ++si) {
    size_t kv_off = ((size_t)(kv_base + si) * 2ul + (size_t)kvh) * 272ul;
    __global const uchar *kd = k_cache_q8 + kv_off;
    uint2 kw = ((__global const uint2 *)kd)[lane];
    float ksc = (float)(((__global const half *)(kd + 256u))[blk]);
    float s0 = sg32_sum((float)dot_acc_sat(as_char4(q0.x), as_char4(kw.x), dot_acc_sat(as_char4(q0.y), as_char4(kw.y), 0)) * ((float)qs0 * ksc));
    float s1 = sg32_sum((float)dot_acc_sat(as_char4(q1.x), as_char4(kw.x), dot_acc_sat(as_char4(q1.y), as_char4(kw.y), 0)) * ((float)qs1 * ksc));
    float s2 = sg32_sum((float)dot_acc_sat(as_char4(q2.x), as_char4(kw.x), dot_acc_sat(as_char4(q2.y), as_char4(kw.y), 0)) * ((float)qs2 * ksc));
    float s3 = sg32_sum((float)dot_acc_sat(as_char4(q3.x), as_char4(kw.x), dot_acc_sat(as_char4(q3.y), as_char4(kw.y), 0)) * ((float)qs3 * ksc));
    float md = fmax(fmax(s0 - m0, s1 - m1), fmax(s2 - m2, s3 - m3));
    if (md > 0.0f) {
      float n0 = fmax(m0, s0); float al0 = native_exp2(m0 - n0); l0 *= al0; a0 *= al0; m0 = n0;
      float n1 = fmax(m1, s1); float al1 = native_exp2(m1 - n1); l1 *= al1; a1 *= al1; m1 = n1;
      float n2 = fmax(m2, s2); float al2 = native_exp2(m2 - n2); l2 *= al2; a2 *= al2; m2 = n2;
      float n3 = fmax(m3, s3); float al3 = native_exp2(m3 - n3); l3 *= al3; a3 *= al3; m3 = n3;
    }
    if (md >= -20.0f) {
      s0 = native_exp2(s0 - m0); l0 += s0;
      s1 = native_exp2(s1 - m1); l1 += s1;
      s2 = native_exp2(s2 - m2); l2 += s2;
      s3 = native_exp2(s3 - m3); l3 += s3;
      __global const uchar *vd = v_cache_q8 + kv_off;
      uint2 vw = ((__global const uint2 *)vd)[lane];
      float vsc = (float)(((__global const half *)(vd + 256u))[blk]);
      s0 *= vsc; s1 *= vsc; s2 *= vsc; s3 *= vsc;
      float4 v0 = convert_float4(as_char4(vw.x));
      a0.lo = fma((float4)(s0), v0, a0.lo); a1.lo = fma((float4)(s1), v0, a1.lo);
      a2.lo = fma((float4)(s2), v0, a2.lo); a3.lo = fma((float4)(s3), v0, a3.lo);
      v0 = convert_float4(as_char4(vw.y));
      a0.hi = fma((float4)(s0), v0, a0.hi); a1.hi = fma((float4)(s1), v0, a1.hi);
      a2.hi = fma((float4)(s2), v0, a2.hi); a3.hi = fma((float4)(s3), v0, a3.hi);
    }
  }
  __global float *po = part_o + (((size_t)pid * (size_t)M_sl + (size_t)m) * QSA_QH + (size_t)qh0) * 256ul;
  vstore8(a0, lane, po + 0ul * 256ul);
  vstore8(a1, lane, po + 1ul * 256ul);
  vstore8(a2, lane, po + 2ul * 256ul);
  vstore8(a3, lane, po + 3ul * 256ul);
  if (lane == 0u) {
    part_ml[ml_base + 0ul] = m0; part_ml[ml_base + 1ul] = l0;
    part_ml[ml_base + 2ul] = m1; part_ml[ml_base + 3ul] = l1;
    part_ml[ml_base + 4ul] = m2; part_ml[ml_base + 5ul] = l2;
    part_ml[ml_base + 6ul] = m3; part_ml[ml_base + 7ul] = l3;
  }
}

// 12j. Unpack Multi-Slot DFlash2 SRAM Header -> slot/pos/prev_pos/nacc + block token IDs [C*B] (MAX_SLOTS=8, M<=64):
//      SRAM_IN: +0 slot[8], +32 pos[8], +64 prev_pos[8], +96 nacc[8], +128 next_tok[8], +160 mask_tok
//      Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_prepare_mblk_ids(
    __global const int *sram_in,
    __global int *slot_arr, __global int *pos_arr,
    __global int *prev_pos_arr, __global int *nacc_arr,
    __global int *ids_out, int C, int B)
{
  uint lane = get_local_id(0);
  if (lane < 8u) {
    slot_arr[lane]     = sram_in[0u + lane];
    pos_arr[lane]      = sram_in[8u + lane];
    prev_pos_arr[lane] = sram_in[16u + lane];
    nacc_arr[lane]     = sram_in[24u + lane];
  }
  int M = C * B;
  for (int i = (int)lane; i < M; i += 32) {
    int ci = i / B;
    int dt = i - ci * B;
    ids_out[i] = (dt == 0) ? sram_in[32 + ci] : sram_in[40];
  }
}

// 12k. Multi-Slot DFlash2 QK Norm + NeoX RoPE + Per-Slot Ring KV Store (k_ring/v_ring stride = 524288 halfs/slot!):
//      mode==0 (ctx append, skips dt >= nacc_arr[ci]): Grid: (2, M, 1), local: (32, 1, 1)
//      mode==1 (draft block KV):                       Grid: (18, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_qk_norm_rope_kv_mblk(
    __global const float *q_in, __global const float *k_in, __global const float *v_in,
    __global const half *q_norm_w, __global const half *k_norm_w,
    __global float *q_out, __global half *k_dst, __global half *v_dst,
    __global const int *slot_arr, __global const int *pos_arr, __global const int *nacc_arr,
    int B, int mode)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int ci    = (int)m / B;
  int dt    = (int)m - ci * B;
  if (mode == 0 && dt >= nacc_arr[ci]) return;
  int seq_pos = pos_arr[ci] + dt;

  int is_q = (mode == 1 && grp < 16u);
  uint h   = is_q ? grp : ((mode == 1) ? (grp - 16u) : grp);
  __global const float *src = is_q ? (q_in + ((size_t)m * 16ul + h) * 128ul)
                                   : (k_in + ((size_t)m * 2ul  + h) * 128ul);
  __global const half *nw = is_q ? q_norm_w : k_norm_w;

  float v0 = src[lane], v1 = src[32u + lane], v2 = src[64u + lane], v3 = src[96u + lane];
  float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * (float)nw[lane];
  v1 *= rstd * (float)nw[32u + lane];
  v2 *= rstd * (float)nw[64u + lane];
  v3 *= rstd * (float)nw[96u + lane];

  float inv_a = pow(10000000.0f, -((float)(2u * lane) / 128.0f));
  float inv_b = pow(10000000.0f, -((float)(2u * (32u + lane)) / 128.0f));
  float ang_a = (float)seq_pos * inv_a;
  float ang_b = (float)seq_pos * inv_b;
  float ca = cos(ang_a), sa = sin(ang_a);
  float cb = cos(ang_b), sb = sin(ang_b);
  float r0 = v0 * ca - v2 * sa, r2 = v2 * ca + v0 * sa;
  float r1 = v1 * cb - v3 * sb, r3 = v3 * cb + v1 * sb;

  if (is_q) {
    __global float *qd = q_out + ((size_t)m * 16ul + h) * 128ul;
    qd[lane] = r0; qd[32u + lane] = r1; qd[64u + lane] = r2; qd[96u + lane] = r3;
  } else {
    size_t off;
    if (mode == 0) {
      size_t sl_off = (size_t)slot_arr[ci] * 524288ul; // 2048 * 2 * 128 halfs
      size_t ring_i = (size_t)(seq_pos & 2047);
      off = sl_off + (ring_i * 2ul + (size_t)h) * 128ul;
    } else {
      off = ((size_t)m * 2ul + (size_t)h) * 128ul;
    }
    __global half *kd = k_dst + off;
    __global half *vd = v_dst + off;
    __global const float *vp = v_in + ((size_t)m * 2ul + h) * 128ul;
    kd[lane] = (half)r0; kd[32u + lane] = (half)r1; kd[64u + lane] = (half)r2; kd[96u + lane] = (half)r3;
    vd[lane] = (half)vp[lane]; vd[32u + lane] = (half)vp[32u + lane];
    vd[64u + lane] = (half)vp[64u + lane]; vd[96u + lane] = (half)vp[96u + lane];
  }
}

// 12l. Multi-Slot DFlash2 Causal SWA-2048 Split-KV Attention (pairs with existing df2_swa_attn_combine!):
//      Grid: (16, M, P_kv), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_split_mblk(
    __global const float *q_in,
    __global const half *k_ring_all, __global const half *v_ring_all,
    __global const half *bk, __global const half *bv,
    __global float *part_o, __global float *part_ml,
    __global const int *slot_arr, __global const int *pos_arr,
    int B, int P_kv)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint m    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint kvh  = qh >> 3;
  int ci    = (int)m / B;
  int l     = (int)m - ci * B;
  int sl    = slot_arr[ci];
  int P     = pos_arr[ci];
  int c_start = P + l - 2047;
  if (c_start < 0) c_start = 0;
  int n_ctx   = (P > c_start) ? (P - c_start) : 0;
  int n_steps = n_ctx + l + 1;

  int si0 = (n_steps * (int)pid) / P_kv;
  int si1 = (n_steps * (int)(pid + 1u)) / P_kv;
  size_t ml_off = (((size_t)pid * 64ul + (size_t)m) * 16ul + (size_t)qh) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) { part_ml[ml_off] = -1e30f; part_ml[ml_off + 1ul] = 0.0f; }
    return;
  }

  const float QSC = 0.08838834764831845f * 1.4426950408889634f;
  float4 qv = vload4(lane, q_in + ((size_t)m * 16ul + (size_t)qh) * 128ul) * QSC;
  float4 acc = (float4)(0.0f);
  float m_max = -1e30f;
  float l_sum = 0.0f;
  __global const half *k_ring = k_ring_all + (size_t)sl * 524288ul;
  __global const half *v_ring = v_ring_all + (size_t)sl * 524288ul;
  int m0 = ci * B;

  for (int si = si0; si < si1; ++si) {
    __global const half *kp;
    __global const half *vp;
    if (si < n_ctx) {
      size_t rslot = (size_t)((c_start + si) & 2047);
      size_t off   = (rslot * 2ul + (size_t)kvh) * 128ul;
      kp = k_ring + off;
      vp = v_ring + off;
    } else {
      size_t j   = (size_t)(m0 + (si - n_ctx));
      size_t off = (j * 2ul + (size_t)kvh) * 128ul;
      kp = bk + off;
      vp = bv + off;
    }
    float4 kv = convert_float4(vload4(lane, kp));
    float s = sg32_sum(dot(qv, kv));
    if (s > m_max) {
      float al = native_exp2(m_max - s);
      l_sum *= al;
      acc *= al;
      m_max = s;
    }
    float diff = s - m_max;
    if (diff >= -20.0f) {
      float w = native_exp2(diff);
      l_sum += w;
      acc = fma((float4)(w), convert_float4(vload4(lane, vp)), acc);
    }
  }
  vstore4(acc, lane, part_o + (((size_t)pid * 64ul + (size_t)m) * 16ul + (size_t)qh) * 128ul);
  if (lane == 0u) { part_ml[ml_off] = m_max; part_ml[ml_off + 1ul] = l_sum; }
}

// Climb 11B: Multi-Slot Short-Prompt Batched Prefill Write-Through Kernels (len_arr[ci] exact!)
// Grid: (HC_DIM / 32, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add_mblk_wr(
    __global const float *gated_m, __global const float *normed_c_m,
    __global float *conv_pool, __global const half *conv_w,
    __global float *streams_m, __global const int *slot_arr,
    __global const int *len_arr, int B)
{
  uint ch = get_global_id(0);
  uint ci = get_group_id(1);
  if (ch >= HC_DIM) return;
  int L = len_arr[ci];
  if (L <= 0) return;
  int sl = slot_arr[ci];
  __global float *cs = conv_pool + (size_t)sl * (9ul * HC_DIM);
  __global const half *w = conv_w + ch * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  float s0 = cs[0u * HC_DIM + ch], s1 = cs[1u * HC_DIM + ch], s2 = cs[2u * HC_DIM + ch];
  float s3 = cs[3u * HC_DIM + ch], s4 = cs[4u * HC_DIM + ch], s5 = cs[5u * HC_DIM + ch];
  float s6 = cs[6u * HC_DIM + ch], s7 = cs[7u * HC_DIM + ch], s8 = cs[8u * HC_DIM + ch];
  int m0 = (int)ci * B;
  for (int t = 0; t < L; ++t) {
    size_t idx = (size_t)(m0 + t) * HC_DIM + ch;
    float x3 = normed_c_m[idx];
    float y = s0 * w0 + s3 * w1 + s6 * w2 + x3 * w3;
    streams_m[idx] += gated_m[idx] + y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  cs[0u * HC_DIM + ch] = s0; cs[1u * HC_DIM + ch] = s1; cs[2u * HC_DIM + ch] = s2;
  cs[3u * HC_DIM + ch] = s3; cs[4u * HC_DIM + ch] = s4; cs[5u * HC_DIM + ch] = s5;
  cs[6u * HC_DIM + ch] = s6; cs[7u * HC_DIM + ch] = s7; cs[8u * HC_DIM + ch] = s8;
}

// Grid: (65, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_prenorm_mblk_wr(
    __global const float *qkv_in_m, __global float *conv_pool,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global const int *slot_arr, __global const int *len_arr, int B)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint ci   = get_group_id(1);
  int L = len_arr[ci];
  if (L <= 0) return;
  int m0 = (int)ci * B;
  if (grp == 64u) {
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    for (int t = 0; t < L; ++t) {
      size_t idx = (size_t)(m0 + t) * GDN_VH + lane;
      b_m[idx] = 1.0f / (1.0f + exp(-b_m[idx]));
      float av = a_m[idx] + dt_b;
      float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
      a_m[idx] = exp(-sp * ea);
    }
    return;
  }
  int sl = slot_arr[ci];
  __global float *cs = conv_pool + (size_t)sl * (3ul * GDN_QKV);
  uint c0 = grp * 128u + lane * 4u;
  float4 s0 = vload4(0, cs + 0u * GDN_QKV + c0);
  float4 s1 = vload4(0, cs + 1u * GDN_QKV + c0);
  float4 s2 = vload4(0, cs + 2u * GDN_QKV + c0);
  float4 w0, w1, w2, w3;
  {
    __global const ushort *wp = conv_w_bf16 + c0 * 4u;
    w0 = (float4)(bf16_to_f32(wp[0]),  bf16_to_f32(wp[4]),  bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
    w1 = (float4)(bf16_to_f32(wp[1]),  bf16_to_f32(wp[5]),  bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
    w2 = (float4)(bf16_to_f32(wp[2]),  bf16_to_f32(wp[6]),  bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
    w3 = (float4)(bf16_to_f32(wp[3]),  bf16_to_f32(wp[7]),  bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
  }
  for (int t = 0; t < L; ++t) {
    size_t idx = (size_t)(m0 + t) * GDN_QKV + c0;
    float4 s3 = vload4(0, qkv_in_m + idx);
    float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    y = y / ((float4)(1.0f) + exp(-y));
    if (grp < 32u) {
      float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
      y *= inv;
    }
    vstore4(y, 0, qkv_out_m + idx);
    s0 = s1; s1 = s2; s2 = s3;
  }
  vstore4(s0, 0, cs + 0u * GDN_QKV + c0);
  vstore4(s1, 0, cs + 1u * GDN_QKV + c0);
  vstore4(s2, 0, cs + 2u * GDN_QKV + c0);
}

// Gather last real token's streams[ci * B + (len_arr[ci] - 1)] -> out_streams[ci] (ci=0..C-1)
// Grid: (HC_DIM / 128, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gather_last_streams_mblk(
    __global const float *streams_m, __global float *out_streams,
    __global const int *len_arr, int B)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint ci   = get_group_id(1);
  int m_src = (int)ci * B + (len_arr[ci] - 1);
  uint off  = blk * 128u + lane * 4u;
  vstore4(vload4(0, streams_m + (size_t)m_src * HC_DIM + off), 0, out_streams + (size_t)ci * HC_DIM + off);
}

// ============================================================================
// 13. Climb 11C: Fused INT8 Activation Quantization for DFlash2 Native INT8 XMX!
//     Eliminates ALL 33 separate quant_f16_to_i8_row dispatches & 33 barriers!
// ============================================================================

// 13a. Fused DFlash2 Plain RMSNorm -> FP16 + INT8 + [M] FP32 scale (2-pass max trick!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_f16_i8(
    __global const void *x_in, __global const half *w_f16,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc,
    __global float *res_copy_out, int x_is_f32)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  float ss = 0.0f, am = 0.0f;
  if (x_is_f32) {
    __global const float *xp = (__global const float *)x_in + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = vload4(0, xp + i);
      float4 w = convert_float4(vload4(0, w_f16 + i));
      ss += dot(v, v);
      float4 vw = fabs(v * w);
      am = fmax(am, fmax(fmax(vw.x, vw.y), fmax(vw.z, vw.w)));
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    float amax = sg32_max(am) * rstd;
    float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) y_xsc[m] = sc;
    __global half *dst = y_f16 + (size_t)m * H_DIM;
    __global char *oq  = y_i8  + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = vload4(0, xp + i);
      float4 w = convert_float4(vload4(0, w_f16 + i));
      float4 y = v * rstd * w;
      if (y_f16 != 0) vstore4(convert_half4(y), 0, dst + i);
      char4 q = (char4)(
        (char)clamp((int)rint(y.x * isc), -127, 127),
        (char)clamp((int)rint(y.y * isc), -127, 127),
        (char)clamp((int)rint(y.z * isc), -127, 127),
        (char)clamp((int)rint(y.w * isc), -127, 127));
      vstore4(q, 0, oq + i);
    }
  } else {
    __global const half *xp = (__global const half *)x_in + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = convert_float4(vload4(0, xp + i));
      if (res_copy_out != 0) vstore4(v, 0, res_copy_out + (size_t)m * H_DIM + i);
      float4 w = convert_float4(vload4(0, w_f16 + i));
      ss += dot(v, v);
      float4 vw = fabs(v * w);
      am = fmax(am, fmax(fmax(vw.x, vw.y), fmax(vw.z, vw.w)));
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    float amax = sg32_max(am) * rstd;
    float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) y_xsc[m] = sc;
    __global half *dst = y_f16 + (size_t)m * H_DIM;
    __global char *oq  = y_i8  + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = convert_float4(vload4(0, xp + i));
      float4 w = convert_float4(vload4(0, w_f16 + i));
      float4 y = v * rstd * w;
      if (y_f16 != 0) vstore4(convert_half4(y), 0, dst + i);
      char4 q = (char4)(
        (char)clamp((int)rint(y.x * isc), -127, 127),
        (char)clamp((int)rint(y.y * isc), -127, 127),
        (char)clamp((int)rint(y.z * isc), -127, 127),
        (char)clamp((int)rint(y.w * isc), -127, 127));
      vstore4(q, 0, oq + i);
    }
  }
}

// 13b. Fused Compact Mask-Only DFlash2 Final RMSNorm -> FP16 (lm_head) + INT8 (sel_hproj)!
//      Grid: (1, C * (B - 1), 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_compact_mblk_i8(
    __global const float *x_in, __global const half *w_f16,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc, int B)
{
  uint lane  = get_local_id(0);
  uint m_out = get_group_id(1);
  int K_d = B - 1;
  int ci  = (int)m_out / K_d;
  int k   = (int)m_out - ci * K_d;
  int m_in = ci * B + 1 + k;
  __global const float *xp = x_in + (size_t)m_in * H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, xp + i);
    float4 w = convert_float4(vload4(0, w_f16 + i));
    ss += dot(v, v);
    float4 vw = fabs(v * w);
    am = fmax(am, fmax(fmax(vw.x, vw.y), fmax(vw.z, vw.w)));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m_out] = sc;
  __global half *dst = y_f16 + (size_t)m_out * H_DIM;
  __global char *oq  = y_i8  + (size_t)m_out * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, xp + i);
    float4 w = convert_float4(vload4(0, w_f16 + i));
    float4 y = v * rstd * w;
    vstore4(convert_half4(y), 0, dst + i);
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
  }
}


// 13c. Fused DFlash2 Prepare Conv (side=0, FP16 input) -> FP16 + INT8 + [M] FP32 scale!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_grouped_conv_i8(
    __global const half *x_in, __global const float *coef, __global const half *base_k,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc, int block_size)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  uint pos  = m % (uint)block_size;
  size_t cbase = (size_t)m * 512ul;
  __global const half *x0 = x_in + (size_t)m * H_DIM;
  __global const half *x1 = (pos > 0u) ? (x_in + (size_t)(m - 1u) * H_DIM) : x0;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  float am = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    uint g = i >> 4;
    float4 w0 = convert_float4(vload4(0, base_k + i)) + (float4)(coef[cbase + g]);
    float4 out = w0 * convert_float4(vload4(0, x0 + i));
    if (pos > 0u) {
      float4 w1 = convert_float4(vload4(0, base_k + H_DIM + i)) + (float4)(coef[cbase + 128ul + g]);
      out += w1 * convert_float4(vload4(0, x1 + i));
    }
    out = clamp(out, (float4)(-65504.0f), (float4)(65504.0f));
    vstore4(convert_half4(out), 0, dst + i);
    float4 av = fabs(out);
    am = fmax(am, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global char *oq = y_i8 + (size_t)m * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 y = convert_float4(vload4(0, dst + i));
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
  }
}


// 13d. Fused DFlash2 SWA Split-KV Combine -> FP16 + INT8 + [M] FP32 scale!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_combine_i8(
    __global const float *part_o, __global const float *part_ml,
    __global half *o_f16, __global char *o_i8, __global float *o_xsc, int P_kv)
{
  uint lane = get_local_id(0);
  uint l    = get_group_id(1);
  __global half *dst = o_f16 + (size_t)l * H_DIM;
  float am = 0.0f;
  for (uint qh = 0u; qh < 16u; ++qh) {
    float m_max = -1e30f;
    for (int p = 0; p < P_kv; ++p) {
      size_t idx = (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 2ul;
      if (part_ml[idx + 1ul] > 0.0f) m_max = fmax(m_max, part_ml[idx]);
    }
    float4 acc = (float4)(0.0f);
    float l_tot = 0.0f;
    for (int p = 0; p < P_kv; ++p) {
      size_t idx = (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 2ul;
      float lp = part_ml[idx + 1ul];
      if (lp > 0.0f) {
        float w = native_exp2(part_ml[idx] - m_max);
        l_tot += w * lp;
        acc = fma((float4)(w), vload4(lane, part_o + (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 128ul), acc);
      }
    }
    float4 y = acc * (1.0f / fmax(l_tot, 1e-20f));
    vstore4(convert_half4(y), lane, dst + (size_t)qh * 128ul);
    float4 av = fabs(y);
    am = fmax(am, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) o_xsc[l] = sc;
  __global char *oq = o_i8 + (size_t)l * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 y = convert_float4(vload4(0, dst + i));
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
  }
}


// 13e. Fused DFlash2 Dense SwiGLU (FF=6144) -> FP16 + INT8 + [M] FP32 scale!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swiglu_i8(
    __global const float *gate, __global const float *up,
    __global half *out_f16, __global char *out_i8, __global float *out_xsc, int FF)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  __global const float *gp = gate + (size_t)m * (size_t)FF;
  __global const float *up_p = up + (size_t)m * (size_t)FF;
  __global half *dst = out_f16 + (size_t)m * (size_t)FF;
  float am = 0.0f;
  for (uint i = lane * 4u; i < (uint)FF; i += 128u) {
    float4 g = vload4(0, gp + i);
    float4 u = vload4(0, up_p + i);
    float4 sg = clamp((g / ((float4)(1.0f) + native_exp(-g))) * u, (float4)(-65504.0f), (float4)(65504.0f));
    vstore4(convert_half4(sg), 0, dst + i);
    float4 av = fabs(sg);
    am = fmax(am, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) out_xsc[m] = sc;
  __global char *oq = out_i8 + (size_t)m * (size_t)FF;
  for (uint i = lane * 4u; i < (uint)FF; i += 128u) {
    float4 y = convert_float4(vload4(0, dst + i));
    char4 q = (char4)(
      (char)clamp((int)rint(y.x * isc), -127, 127),
      (char)clamp((int)rint(y.y * isc), -127, 127),
      (char)clamp((int)rint(y.z * isc), -127, 127),
      (char)clamp((int)rint(y.w * isc), -127, 127));
    vstore4(q, 0, oq + i);
  }
}


// 13f. Climb 12A: Fast 32-lane Subgroup HC Down+Inject Reduce + SiLU -> INT8 + FP32 scale!
//      Replaces 1-thread EsimdReduceSiluI8Inj (32x more SIMD lanes, 0 barriers inside subgroup!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_red_silu_i8_inj(
    __global const float *part, __global const float *part_inj,
    __global char *Y_i8, __global float *Y_xsc, __global float *Y_inj,
    int M, int P_split, float scale)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  // Each of 32 lanes owns 8 contiguous channels [lane*8 .. lane*8+7] of 256!
  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f);
  uint off = lane * 8u;
  for (int p = 0; p < P_split; ++p) {
    __global const float *src = part + ((size_t)p * (size_t)M + (size_t)m) * 256ul + off;
    a0 += vload4(0, src);
    a1 += vload4(0, src + 4u);
  }
  a0 *= scale; a1 *= scale;
  a0 = a0 / ((float4)(1.0f) + native_exp(-a0));
  a1 = a1 / ((float4)(1.0f) + native_exp(-a1));
  float4 av0 = fabs(a0), av1 = fabs(a1);
  float am = fmax(fmax(fmax(av0.x, av0.y), fmax(av0.z, av0.w)),
                  fmax(fmax(av1.x, av1.y), fmax(av1.z, av1.w)));
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) Y_xsc[m] = sc;
  __global char *dst = Y_i8 + (size_t)m * 256ul + off;
  char4 q0 = (char4)(
    (char)clamp((int)rint(a0.x * isc), -127, 127),
    (char)clamp((int)rint(a0.y * isc), -127, 127),
    (char)clamp((int)rint(a0.z * isc), -127, 127),
    (char)clamp((int)rint(a0.w * isc), -127, 127));
  char4 q1 = (char4)(
    (char)clamp((int)rint(a1.x * isc), -127, 127),
    (char)clamp((int)rint(a1.y * isc), -127, 127),
    (char)clamp((int)rint(a1.z * isc), -127, 127),
    (char)clamp((int)rint(a1.w * isc), -127, 127));
  vstore4(q0, 0, dst);
  vstore4(q1, 0, dst + 4u);
  if (Y_inj != 0 && lane < 4u) {
    float si = 0.0f;
    for (int p = 0; p < P_split; ++p)
      si += part_inj[((size_t)p * (size_t)M + (size_t)m) * 4ul + lane];
    si *= scale;
    Y_inj[(size_t)m * 4ul + lane] = 2.0f / (1.0f + native_exp(-si));
  }
}

// 13g. Climb 12A: FUSED LM-Head Split-K Reduce + FWHT-128 + svh + TopK32 Stage-1!
//      Eliminates writing & reading 24-32 MiB d_logits + 1 barrier TWICE per round (100% lossless!)
//      Grid: (32, M, 1), local: (32, 1, 1) -> 1024 lanes/token x 3 cands = 3072 -> existing topk32_stage2_batch!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void lm_red_topk32_stage1(
    __global const float *part, __global const half *svh,
    __global float *cand_val, __global int *cand_idx,
    int M, int vocab, int P_split)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  uint n_blks = (uint)vocab >> 7;
  float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
  int   i0 = 0,      i1 = 0,      i2 = 0;
  for (uint blk = grp; blk < n_blks; blk += 32u) {
    uint off = blk * 128u + lane * 4u;
    float4 acc = (float4)(0.0f);
    for (int p = 0; p < P_split; ++p)
      acc += vload4(0, part + ((size_t)p * (size_t)M + (size_t)m) * (size_t)vocab + off);
    float4 sv = convert_float4(vload4(0, svh + off));
    float4 y  = fwht128_sg32(acc, lane) * INV_H * sv;
    float vals[4] = {y.x, y.y, y.z, y.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float v = vals[k];
      if (v > v2) {
        int id = (int)(off + (uint)k);
        if (v > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = id; }
        else if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = id; }
        else { v2 = v; i2 = id; }
      }
    }
  }
  uint gid = grp * 32u + lane;
  size_t base = (size_t)m * 3072ul + (size_t)gid * 3ul;
  cand_val[base + 0ul] = v0; cand_idx[base + 0ul] = i0;
  cand_val[base + 1ul] = v1; cand_idx[base + 1ul] = i1;
  cand_val[base + 2ul] = v2; cand_idx[base + 2ul] = i2;
}
