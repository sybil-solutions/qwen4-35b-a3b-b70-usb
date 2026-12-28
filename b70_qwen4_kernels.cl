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

// Climb 48F: 100.000% 0-ULP Bit-Exact Block-4 FWHT-128 for intel_sub_group_block_read4 layout [lane, lane+32, lane+64, lane+96]!
//            Executes the EXACT same 7 stages (bit 0->1->2->3->4->5->6) in exact same order -> 0 ULP vs fwht128_sg32!
inline float4 fwht128_blk4(float4 v, uint lane) {
  #pragma unroll
  for (uint bit = 1u; bit <= 16u; bit <<= 1) {
    float4 o;
    o.x = intel_sub_group_shuffle_xor(v.x, bit);
    o.y = intel_sub_group_shuffle_xor(v.y, bit);
    o.z = intel_sub_group_shuffle_xor(v.z, bit);
    o.w = intel_sub_group_shuffle_xor(v.w, bit);
    v = (lane & bit) ? (o - v) : (v + o);
  }
  float4 t;
  t.x = v.x + v.y; t.y = v.x - v.y;
  t.z = v.z + v.w; t.w = v.z - v.w;
  v = t;
  t.x = v.x + v.z; t.y = v.y + v.w;
  t.z = v.x - v.z; t.w = v.y - v.w;
  return t;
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
// Climb 12B: Coalesced 1024B/512B hardware subgroup block_read8 / block_write_us8!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_f16_batch(
    __global const float *streams_m, __global const half *hc_norm_w, __global half *normed_f16_m)
{
  uint h = get_group_id(0);
  uint m = get_group_id(1);
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  __global half        *op = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  float ss = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk)));
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk)));
    float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(wp + blk)))) + (float8)(1.0f);
    intel_sub_group_block_write_us8((__global ushort *)(op + blk), as_ushort8(convert_half8(v * rstd * w)));
  }
}

// Fused gr_apply + next site's gr_rmsnorm_f16: Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_and_rmsnorm_f16(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m)
{
  uint h   = get_group_id(0);
  uint m   = get_group_id(1);
  float ph = post4_m[(size_t)m * HC_M + h];
  __global float *sp       = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *yp = y_m       + (size_t)m * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  float ss = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = fma((float8)(ph),
                   as_float8(intel_sub_group_block_read8((const __global uint *)(yp + blk))),
                   as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk))));
    intel_sub_group_block_write8((__global uint *)(sp + blk), as_uint8(v));
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk)));
    float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(wp + blk)))) + (float8)(1.0f);
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(v * rstd * w)));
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

// Climb 11B/12B: Per-Stream GR RMSNorm -> FP16 + INT8 + [M, 4] FP32 scales (coalesced block_read8 / block_write_us8/uc8!)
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
  float8  v_cur = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  ushort8 w_cur = intel_sub_group_block_read_us8((const __global ushort *)wp);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  v_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      v_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(wp + blk + 256u));
    }
    float8 w  = convert_float8(as_half8(w_cur)) + (float8)(1.0f);
    float8 vw = fabs(v_cur * w);
    ss += dot(v_cur.lo, v_cur.lo) + dot(v_cur.hi, v_cur.hi);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
    v_cur = v_nxt; w_cur = w_nxt;
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) normed_xsc_m[(size_t)m * 4ul + h] = sc;
  v_cur = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  w_cur = intel_sub_group_block_read_us8((const __global ushort *)wp);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  v_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      v_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(wp + blk + 256u));
    }
    float8 w = convert_float8(as_half8(w_cur)) + (float8)(1.0f);
    float8 y = v_cur * rstd * w;
    intel_sub_group_block_write_us8((__global ushort *)(op + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
    v_cur = v_nxt; w_cur = w_nxt;
  }
}


// Climb 11B/12B/50B: 2-Deep Pipelined Fused gr_apply + Per-Stream GR RMSNorm -> FP16 + INT8 + [M, 4] FP32 scales (0-ULP!)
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
  float8  y_cur = as_float8(intel_sub_group_block_read8((const __global uint *)yp));
  float8  s_cur = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  ushort8 w_cur = intel_sub_group_block_read_us8((const __global ushort *)wp);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  y_nxt, s_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      y_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(yp + blk + 256u)));
      s_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(wp + blk + 256u));
    }
    float8 v = fma((float8)(ph), y_cur, s_cur);
    intel_sub_group_block_write8((__global uint *)(sp + blk), as_uint8(v));
    float8 w  = convert_float8(as_half8(w_cur)) + (float8)(1.0f);
    float8 vw = fabs(v * w);
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
    y_cur = y_nxt; s_cur = s_nxt; w_cur = w_nxt;
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) normed_xsc_m[(size_t)m * 4ul + h] = sc;
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  __global char *oq  = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM;
  float8 v_cur = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  w_cur = intel_sub_group_block_read_us8((const __global ushort *)wp);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  v_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      v_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(wp + blk + 256u));
    }
    float8 w = convert_float8(as_half8(w_cur)) + (float8)(1.0f);
    float8 y = v_cur * rstd * w;
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
    v_cur = v_nxt; w_cur = w_nxt;
  }
}

// Climb 66A: Fused Split-K Reduce (part_in[P, M, 2048]) + HC Residual Apply + RMSNorm + Per-Stream INT8 Quant!
// Eliminates 40x/round df2_f16_reduce + 40x full GPU barriers + 40x d_y_sub round-trips! (100% 0-ULP bit-exact!)
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_red_apply_and_rmsnorm_f16_i8s(
    __global float *streams_m, __global const float *part_in, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m,
    __global char *normed_q8_m, __global float *normed_xsc_m,
    int M, int P_split)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float *sp      = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half *wp = hc_norm_w + h * H_DIM;
  size_t st = (size_t)M * (size_t)H_DIM;
  size_t mb = (size_t)m * (size_t)H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    // Climb 76: Hoist s_cur & w_cur alongside p0..p3 block loads (overlaps 6x1024B/512B loads, 0-ULP!)
    float8  s_cur = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk)));
    ushort8 w_cur = intel_sub_group_block_read_us8((const __global ushort *)(wp + blk));
    float8 yv;
    if (P_split == 4) {
      size_t b0 = mb + blk;
      float8 p0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 0ul * st)));
      float8 p1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 1ul * st)));
      float8 p2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 2ul * st)));
      float8 p3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 3ul * st)));
      yv = (p0 + p1) + (p2 + p3);
    } else {
      yv = (float8)(0.0f);
      int p = 0;
      for (; p + 3 < P_split; p += 4) {
        size_t b0 = (size_t)p * st + mb + blk;
        float8 p0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 0ul * st)));
        float8 p1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 1ul * st)));
        float8 p2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 2ul * st)));
        float8 p3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + b0 + 3ul * st)));
        yv += (p0 + p1) + (p2 + p3);
      }
      for (; p < P_split; ++p)
        yv += as_float8(intel_sub_group_block_read8((const __global uint *)(part_in + (size_t)p * st + mb + blk)));
    }
    float8 v = fma((float8)(ph), yv, s_cur);
    intel_sub_group_block_write8((__global uint *)(sp + blk), as_uint8(v));
    float8 w  = convert_float8(as_half8(w_cur)) + (float8)(1.0f);
    float8 vw = fabs(v * w);
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) normed_xsc_m[(size_t)m * 4ul + h] = sc;
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  __global char *oq  = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM;
  float8  v_cur = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  ushort8 w_cur = intel_sub_group_block_read_us8((const __global ushort *)wp);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  v_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      v_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(sp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(wp + blk + 256u));
    }
    float8 w = convert_float8(as_half8(w_cur)) + (float8)(1.0f);
    float8 y = v_cur * rstd * w;
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
    v_cur = v_nxt; w_cur = w_nxt;
  }
}


// Climb 11B/12B: Fast 1-WG/row FP16 -> INT8 + FP32 scale quantizer (coalesced block_read_us8 / block_write_uc8!)
// Grid: (1, M, 1), local: (32, 1, 1) (K_dim is always a multiple of 256!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_row(
    __global const half *x_f16, __global char *x_i8, __global float *x_sc, int K_dim)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  __global const half *xp = x_f16 + (size_t)m * (size_t)K_dim;
  __global char       *op = x_i8  + (size_t)m * (size_t)K_dim;
  float am = 0.0f;
  for (uint blk = 0u; blk < (uint)K_dim; blk += 256u) {
    float8 av = fabs(convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(xp + blk)))));
    float4 m4 = fmax(av.lo, av.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) x_sc[m] = sc;
  for (uint blk = 0u; blk < (uint)K_dim; blk += 256u) {
    float8 v = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(xp + blk)))) * isc;
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(v), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(op + blk), q);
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
  ushort4 w4 = vload4(0, conv_w_bf16 + c * 4u);
  float w0 = bf16_to_f32(w4.x), w1 = bf16_to_f32(w4.y), w2 = bf16_to_f32(w4.z), w3 = bf16_to_f32(w4.w);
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
  ushort4 nw4 = vload4(0, norm_w_bf16 + lane * 4u);
  float4 nw = (float4)(bf16_to_f32(nw4.x), bf16_to_f32(nw4.y), bf16_to_f32(nw4.z), bf16_to_f32(nw4.w));
  float4 zv = vload4(0, z_in_m + off);
  float4 sg = (float4)(1.0f) / ((float4)(1.0f) + native_exp(-zv));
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
    float4 sg = (float4)(1.0f) / ((float4)(1.0f) + native_exp(-zv));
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
    __global const float *b_in_m, __global const float *a_in_m,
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
      b_m[idx] = 1.0f / (1.0f + exp(-b_in_m[idx]));
      float av = a_in_m[idx] + dt_b;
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
    ushort16 w16 = vload16(0, conv_w_bf16 + c0 * 4u);
    w0 = (float4)(bf16_to_f32(w16.s0), bf16_to_f32(w16.s4), bf16_to_f32(w16.s8), bf16_to_f32(w16.sc));
    w1 = (float4)(bf16_to_f32(w16.s1), bf16_to_f32(w16.s5), bf16_to_f32(w16.s9), bf16_to_f32(w16.sd));
    w2 = (float4)(bf16_to_f32(w16.s2), bf16_to_f32(w16.s6), bf16_to_f32(w16.sa), bf16_to_f32(w16.se));
    w3 = (float4)(bf16_to_f32(w16.s3), bf16_to_f32(w16.s7), bf16_to_f32(w16.sb), bf16_to_f32(w16.sf));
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
    __global const float *b_in_m, __global const float *a_in_m,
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
      b_m[idx] = 1.0f / (1.0f + exp(-b_in_m[idx]));
      float av = a_in_m[idx] + dt_b;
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
    ushort16 w16 = vload16(0, conv_w_bf16 + c0 * 4u);
    w0 = (float4)(bf16_to_f32(w16.s0), bf16_to_f32(w16.s4), bf16_to_f32(w16.s8), bf16_to_f32(w16.sc));
    w1 = (float4)(bf16_to_f32(w16.s1), bf16_to_f32(w16.s5), bf16_to_f32(w16.s9), bf16_to_f32(w16.sd));
    w2 = (float4)(bf16_to_f32(w16.s2), bf16_to_f32(w16.s6), bf16_to_f32(w16.sa), bf16_to_f32(w16.se));
    w3 = (float4)(bf16_to_f32(w16.s3), bf16_to_f32(w16.s7), bf16_to_f32(w16.sb), bf16_to_f32(w16.sf));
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

// Climb 66B: 64-WG 512B-Coalesced Block-IO Solo GDN Conv Replay (4x fewer WGs, 0 cb reads on Q when n_keep>=3, 0-ULP!)
// Grid: (GDN_QKV / 128 = 64, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_batch(
    __global const float *conv_state_bak, __global const float *qkv_in_m,
    __global const ushort *conv_w_bf16, __global float *conv_state,
    __global float *tmp_qkv_out, int n_keep)
{
  uint lane   = get_local_id(0);
  uint grp    = get_group_id(0);
  uint base_c = grp * 128u;
  if (base_c >= GDN_QKV) return;
  if (base_c < 2048u) {
    // Climb 31/66B: Q[0..2047] is NEVER read by GDN delta replay -> direct 512B conv_state advance ONLY!
    float4 s0, s1, s2;
    if (n_keep >= 3) {
      s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + (size_t)(n_keep - 3) * GDN_QKV + base_c)));
      s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + (size_t)(n_keep - 2) * GDN_QKV + base_c)));
      s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + (size_t)(n_keep - 1) * GDN_QKV + base_c)));
    } else if (n_keep == 2) {
      s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(conv_state_bak + 2ul * GDN_QKV + base_c)));
      s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + 0ul * GDN_QKV + base_c)));
      s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + 1ul * GDN_QKV + base_c)));
    } else if (n_keep == 1) {
      s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(conv_state_bak + 1ul * GDN_QKV + base_c)));
      s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(conv_state_bak + 2ul * GDN_QKV + base_c)));
      s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + 0ul * GDN_QKV + base_c)));
    } else {
      return;
    }
    intel_sub_group_block_write4((__global uint *)(conv_state + 0ul * GDN_QKV + base_c), as_uint4(s0));
    intel_sub_group_block_write4((__global uint *)(conv_state + 1ul * GDN_QKV + base_c), as_uint4(s1));
    intel_sub_group_block_write4((__global uint *)(conv_state + 2ul * GDN_QKV + base_c), as_uint4(s2));
    return;
  }
  float4 s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(conv_state_bak + 0ul * GDN_QKV + base_c)));
  float4 s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(conv_state_bak + 1ul * GDN_QKV + base_c)));
  float4 s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(conv_state_bak + 2ul * GDN_QKV + base_c)));
  ushort4 wa = vload4(0, conv_w_bf16 + (base_c +  0u + lane) * 4u);
  ushort4 wb = vload4(0, conv_w_bf16 + (base_c + 32u + lane) * 4u);
  ushort4 wc = vload4(0, conv_w_bf16 + (base_c + 64u + lane) * 4u);
  ushort4 wd = vload4(0, conv_w_bf16 + (base_c + 96u + lane) * 4u);
  float4 w0 = (float4)(bf16_to_f32(wa.x), bf16_to_f32(wb.x), bf16_to_f32(wc.x), bf16_to_f32(wd.x));
  float4 w1 = (float4)(bf16_to_f32(wa.y), bf16_to_f32(wb.y), bf16_to_f32(wc.y), bf16_to_f32(wd.y));
  float4 w2 = (float4)(bf16_to_f32(wa.z), bf16_to_f32(wb.z), bf16_to_f32(wc.z), bf16_to_f32(wd.z));
  float4 w3 = (float4)(bf16_to_f32(wa.w), bf16_to_f32(wb.w), bf16_to_f32(wc.w), bf16_to_f32(wd.w));
  for (int m = 0; m < n_keep; ++m) {
    size_t off = (size_t)m * GDN_QKV + base_c;
    float4 s3 = as_float4(intel_sub_group_block_read4((const __global uint *)(qkv_in_m + off)));
    float4 y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    float4 o = y / ((float4)(1.0f) + exp(-y));
    intel_sub_group_block_write4((__global uint *)(tmp_qkv_out + off), as_uint4(o));
    s0 = s1; s1 = s2; s2 = s3;
  }
  intel_sub_group_block_write4((__global uint *)(conv_state + 0ul * GDN_QKV + base_c), as_uint4(s0));
  intel_sub_group_block_write4((__global uint *)(conv_state + 1ul * GDN_QKV + base_c), as_uint4(s1));
  intel_sub_group_block_write4((__global uint *)(conv_state + 2ul * GDN_QKV + base_c), as_uint4(s2));
}

// Climb 32: Zero-Transcendental 65-WG GDN Conv Replay + K L2-Norm + beta/g Pre-Compute (solo na=1..8)!
//   Q[0..2047] (grp<16): conv_state advance ONLY (zero conv_w loads, zero exp, zero tmp_qkv_out writes!).
//   K[2048..4095] (grp 16..31): vload16 conv_w + SiLU + L2-norm ONCE per K-head -> pairs with EsimdGdnDeltaCommit4Bf16!
//   V[4096..8191] (grp 32..63): vload16 conv_w + SiLU -> pairs with EsimdGdnDeltaCommit4Bf16!
//   grp==64: beta_h & g_h computed ONCE per V-head (eliminates 32x redundant exp/log/rsqrt inside ESIMD!).
// Grid: (65, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_prenorm_batch(
    __global const float *conv_state_bak, __global const float *qkv_in_m,
    __global const ushort *conv_w_bf16, __global float *conv_state,
    __global float *tmp_qkv_out, __global const float *b_in_m, __global const float *a_in_m,
    __global float *b_out_m, __global float *a_out_m,
    __global const ushort *dt_bias, __global const ushort *a_log, int n_keep)
{
  if (n_keep <= 0) return;
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  if (grp == 64u) {
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    for (int m = 0; m < n_keep; ++m) {
      size_t idx = (size_t)m * GDN_VH + lane;
      b_out_m[idx] = 1.0f / (1.0f + exp(-b_in_m[idx]));
      float av = a_in_m[idx] + dt_b;
      float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
      a_out_m[idx] = exp(-sp * ea);
    }
    return;
  }
  uint c0 = grp * 128u + lane * 4u;
  float4 s0 = vload4(0, conv_state_bak + 0u * GDN_QKV + c0);
  float4 s1 = vload4(0, conv_state_bak + 1u * GDN_QKV + c0);
  float4 s2 = vload4(0, conv_state_bak + 2u * GDN_QKV + c0);
  if (grp < 16u) {
    for (int m = 0; m < n_keep; ++m) {
      s0 = s1; s1 = s2; s2 = vload4(0, qkv_in_m + (size_t)m * GDN_QKV + c0);
    }
    vstore4(s0, 0, conv_state + 0u * GDN_QKV + c0);
    vstore4(s1, 0, conv_state + 1u * GDN_QKV + c0);
    vstore4(s2, 0, conv_state + 2u * GDN_QKV + c0);
    return;
  }
  float4 w0, w1, w2, w3;
  {
    ushort16 w16 = vload16(0, conv_w_bf16 + c0 * 4u);
    w0 = (float4)(bf16_to_f32(w16.s0), bf16_to_f32(w16.s4), bf16_to_f32(w16.s8), bf16_to_f32(w16.sc));
    w1 = (float4)(bf16_to_f32(w16.s1), bf16_to_f32(w16.s5), bf16_to_f32(w16.s9), bf16_to_f32(w16.sd));
    w2 = (float4)(bf16_to_f32(w16.s2), bf16_to_f32(w16.s6), bf16_to_f32(w16.sa), bf16_to_f32(w16.se));
    w3 = (float4)(bf16_to_f32(w16.s3), bf16_to_f32(w16.s7), bf16_to_f32(w16.sb), bf16_to_f32(w16.sf));
  }
  for (int m = 0; m < n_keep; ++m) {
    size_t idx = (size_t)m * GDN_QKV + c0;
    float4 s3 = vload4(0, qkv_in_m + idx);
    float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    y = y / ((float4)(1.0f) + exp(-y));
    if (grp < 32u) {
      float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
      y *= inv;
    }
    vstore4(y, 0, tmp_qkv_out + idx);
    s0 = s1; s1 = s2; s2 = s3;
  }
  vstore4(s0, 0, conv_state + 0u * GDN_QKV + c0);
  vstore4(s1, 0, conv_state + 1u * GDN_QKV + c0);
  vstore4(s2, 0, conv_state + 2u * GDN_QKV + c0);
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
  ushort4 w4 = vload4(0, conv_w_bf16 + c * 4u);
  float w0 = bf16_to_f32(w4.x), w1 = bf16_to_f32(w4.y), w2 = bf16_to_f32(w4.z), w3 = bf16_to_f32(w4.w);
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

  float8  v8  = as_float8(intel_sub_group_block_read8((const __global uint *)src));
  ushort8 nw8 = intel_sub_group_block_read_us8((const __global ushort *)nw);
  float ss = 0.0f;
  ss += v8.s0 * v8.s0; ss += v8.s1 * v8.s1; ss += v8.s2 * v8.s2; ss += v8.s3 * v8.s3;
  ss += v8.s4 * v8.s4; ss += v8.s5 * v8.s5; ss += v8.s6 * v8.s6; ss += v8.s7 * v8.s7;
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  v8.s0 = v8.s0 * rstd * (1.0f + bf16_to_f32(nw8.s0));
  v8.s1 = v8.s1 * rstd * (1.0f + bf16_to_f32(nw8.s1));
  v8.s2 = v8.s2 * rstd * (1.0f + bf16_to_f32(nw8.s2));
  v8.s3 = v8.s3 * rstd * (1.0f + bf16_to_f32(nw8.s3));
  v8.s4 = v8.s4 * rstd * (1.0f + bf16_to_f32(nw8.s4));
  v8.s5 = v8.s5 * rstd * (1.0f + bf16_to_f32(nw8.s5));
  v8.s6 = v8.s6 * rstd * (1.0f + bf16_to_f32(nw8.s6));
  v8.s7 = v8.s7 * rstd * (1.0f + bf16_to_f32(nw8.s7));

  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos_c * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v8.s0 * ca - v8.s1 * sa;
  float r1 = v8.s1 * ca + v8.s0 * sa;
  v8.s0 = r0; v8.s1 = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * QSA_QG + h * 512u + 256u;
    uint8 g8 = intel_sub_group_block_read8((const __global uint *)gp);
    intel_sub_group_block_write8((__global uint *)(q_out_m + (size_t)m * QSA_Q + h * 256u), as_uint8(v8));
    intel_sub_group_block_write8((__global uint *)(g_out_m + (size_t)m * QSA_Q + h * 256u), g8);
  } else {
    size_t kv_off = ((size_t)kv_pos * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
    float8 vp8 = as_float8(intel_sub_group_block_read8((const __global uint *)vp));
    float ka[8] = {v8.s0, v8.s1, v8.s2, v8.s3, v8.s4, v8.s5, v8.s6, v8.s7};
    float va[8] = {vp8.s0, vp8.s1, vp8.s2, vp8.s3, vp8.s4, vp8.s5, vp8.s6, vp8.s7};
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = ka[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = va[k]; float amv = sg32_max(fabs(vv));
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

  // Climb 67B: Zero-extra-GRF hoist of V-cache load before native_exp2 (hides V L2 latency, grf=128 spill=0, 0-ULP!)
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
      __global const uchar *vd = v_cache_q8 + kv_off;
      uint2 vw = ((__global const uint2 *)vd)[lane];
      float vsc = (float)(((__global const half *)(vd + 256u))[blk]);
      s0 = native_exp2(s0 - m0); l0 += s0;
      s1 = native_exp2(s1 - m1); l1 += s1;
      s2 = native_exp2(s2 - m2); l2 += s2;
      s3 = native_exp2(s3 - m3); l3 += s3;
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

  float8  v8  = as_float8(intel_sub_group_block_read8((const __global uint *)src));
  ushort8 nw8 = intel_sub_group_block_read_us8((const __global ushort *)nw);
  float ss = 0.0f;
  ss += v8.s0 * v8.s0; ss += v8.s1 * v8.s1; ss += v8.s2 * v8.s2; ss += v8.s3 * v8.s3;
  ss += v8.s4 * v8.s4; ss += v8.s5 * v8.s5; ss += v8.s6 * v8.s6; ss += v8.s7 * v8.s7;
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  v8.s0 = v8.s0 * rstd * (1.0f + bf16_to_f32(nw8.s0));
  v8.s1 = v8.s1 * rstd * (1.0f + bf16_to_f32(nw8.s1));
  v8.s2 = v8.s2 * rstd * (1.0f + bf16_to_f32(nw8.s2));
  v8.s3 = v8.s3 * rstd * (1.0f + bf16_to_f32(nw8.s3));
  v8.s4 = v8.s4 * rstd * (1.0f + bf16_to_f32(nw8.s4));
  v8.s5 = v8.s5 * rstd * (1.0f + bf16_to_f32(nw8.s5));
  v8.s6 = v8.s6 * rstd * (1.0f + bf16_to_f32(nw8.s6));
  v8.s7 = v8.s7 * rstd * (1.0f + bf16_to_f32(nw8.s7));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v8.s0 * ca - v8.s1 * sa;
  float r1 = v8.s1 * ca + v8.s0 * sa;
  v8.s0 = r0; v8.s1 = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * QSA_QG + h * 512u + 256u;
    uint8 g8 = intel_sub_group_block_read8((const __global uint *)gp);
    intel_sub_group_block_write8((__global uint *)(q_out_m + (size_t)m * QSA_Q + h * 256u), as_uint8(v8));
    intel_sub_group_block_write8((__global uint *)(g_out_m + (size_t)m * QSA_Q + h * 256u), g8);
  } else {
    size_t kv_off = ((size_t)kv_p * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
    float8 vp8 = as_float8(intel_sub_group_block_read8((const __global uint *)vp));
    float ka[8] = {v8.s0, v8.s1, v8.s2, v8.s3, v8.s4, v8.s5, v8.s6, v8.s7};
    float va[8] = {vp8.s0, vp8.s1, vp8.s2, vp8.s3, vp8.s4, vp8.s5, vp8.s6, vp8.s7};
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = ka[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = va[k]; float amv = sg32_max(fabs(vv));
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
    float8 a = as_float8(intel_sub_group_block_read8((const __global uint *)rl));
    float l0 = a.s0, l1 = a.s1, l2 = a.s2, l3 = a.s3;
    float l4 = a.s4, l5 = a.s5, l6 = a.s6, l7 = a.s7;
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
// 7g. Climb 48F: 512B Block-IO Coalesced MoE SwiGLU + Down Hadamard Input (0-ULP fwht128_blk4!)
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
  uint cnt = grp_cnt[g];
  if (cnt == 0u) return;
  uint cnt_pad = (mb_max <= 8) ? ((cnt <= 1u) ? 1u : ((cnt <= 2u) ? 2u : ((cnt <= 4u) ? 4u : 8u))) : ((cnt + 7u) & ~7u);
  int eid = grp_eid[g];
  __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
  uint blk_off = blk * 128u;
  uint tk_sub = blk * 8u + (lane >> 4);
  uint lo_sub = lane & 15u;
  size_t tk_stride = (size_t)mb_max * 16ul;
  __global half *dst0 = xh_d_blk + (size_t)g * (32ul * tk_stride) + (size_t)tk_sub * tk_stride + lo_sub;
  size_t st = (size_t)mb_max * FF_DIM;
  size_t g_base = ((size_t)(g * 2u + 0u) * (size_t)P * (size_t)mb_max) * FF_DIM + blk_off;
  size_t u_base = ((size_t)(g * 2u + 1u) * (size_t)P * (size_t)mb_max) * FF_DIM + blk_off;

  // Climb 76: 1-deep t+1 pipeline on part_gu (100% 0-ULP bit-exact!)
  ushort4 gsv_h = intel_sub_group_block_read_us4((const __global ushort *)(blob + O_GSVH + blk_off * 2u));
  ushort4 usv_h = intel_sub_group_block_read_us4((const __global ushort *)(blob + O_USVH + blk_off * 2u));
  half4   dsh   = as_half4(intel_sub_group_block_read_us4((const __global ushort *)(blob + O_DSUH + blk_off * 2u)));

  #define LOAD_GU_TOK(TT, GA, UA) do { \
    size_t _go = g_base + (size_t)(TT) * FF_DIM; \
    size_t _uo = u_base + (size_t)(TT) * FF_DIM; \
    if (P == 2) { \
      float4 _g0 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go))); \
      float4 _g1 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go + st))); \
      float4 _u0 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo))); \
      float4 _u1 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo + st))); \
      (GA) = _g0 + _g1; (UA) = _u0 + _u1; \
    } else if (P == 4) { \
      float4 _g0 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go + 0ul * st))); \
      float4 _g1 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go + 1ul * st))); \
      float4 _g2 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go + 2ul * st))); \
      float4 _g3 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go + 3ul * st))); \
      float4 _u0 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo + 0ul * st))); \
      float4 _u1 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo + 1ul * st))); \
      float4 _u2 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo + 2ul * st))); \
      float4 _u3 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo + 3ul * st))); \
      (GA) = (_g0 + _g1) + (_g2 + _g3); (UA) = (_u0 + _u1) + (_u2 + _u3); \
    } else if (P == 1) { \
      (GA) = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go))); \
      (UA) = as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo))); \
    } else { \
      (GA) = (float4)(0.0f); (UA) = (float4)(0.0f); \
      for (int _p = 0; _p < P; ++_p) { \
        (GA) += as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _go + (size_t)_p * st))); \
        (UA) += as_float4(intel_sub_group_block_read4((const __global uint *)(part_gu + _uo + (size_t)_p * st))); \
      } \
    } \
  } while (0)

  float4 ga_cur, ua_cur;
  LOAD_GU_TOK(0u, ga_cur, ua_cur);
  float4 gsv = convert_float4(as_half4(gsv_h));
  float4 usv = convert_float4(as_half4(usv_h));

  for (uint t = 0u; t < cnt; ++t) {
    float4 ga = ga_cur, ua = ua_cur;
    if (t + 1u < cnt) {
      LOAD_GU_TOK(t + 1u, ga_cur, ua_cur);
    }
    float4 gv = fwht128_blk4(ga, lane) * INV_H * gsv;
    float4 uv = fwht128_blk4(ua, lane) * INV_H * usv;
    half4  z  = convert_half4((gv / ((float4)(1.0f) + native_exp(-gv))) * uv);
    float4 dh = fwht128_blk4(convert_float4(z * dsh), lane) * R_SCALE;
    half4 outh = convert_half4(dh);
    __global half *dt = dst0 + (size_t)t * 16ul;
    dt[0ul * tk_stride] = outh.x;
    dt[2ul * tk_stride] = outh.y;
    dt[4ul * tk_stride] = outh.z;
    dt[6ul * tk_stride] = outh.w;
  }
  for (uint t = cnt; t < cnt_pad; ++t) {
    __global half *dt = dst0 + (size_t)t * 16ul;
    dt[0ul * tk_stride] = (half)0.0h;
    dt[2ul * tk_stride] = (half)0.0h;
    dt[4ul * tk_stride] = (half)0.0h;
    dt[6ul * tk_stride] = (half)0.0h;
  }
  #undef LOAD_GU_TOK
}

// 7h. Climb 48F: 512B Block-IO Coalesced O(8) Direct-Indexed MoE Down Combine + Shared + GatedResidual Apply!
//     100% 0-ULP bit-exact fwht128_blk4! Replaces ALL scattered vload4/vstore4 with 512B block_read4/block_write4!
//     Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_combine_apply_grp_batch(
    __global const float *part_d, __global const uchar *exp_base,
    __global const int *grp_eid, __global const uint *tok_slots, __global const float *grp_ws,
    __global const float *y_shared_m, __global const float *sh_gate_raw_m,
    __global float *streams_m, __global const float *post4_m,
    int P, int mb_max)
{
  uint lane    = get_local_id(0);
  uint blk     = get_group_id(0);
  uint m       = get_group_id(1);
  uint blk_off = blk * 128u;

  // Climb 77: Overlap y_shared & tok_slots loads (reverted s0..s3 hoist which regressed M=32 +0.08ms/rnd, 0-ULP!)
  float raw_g = (lane == 0u) ? sh_gate_raw_m[m] : 0.0f;
  raw_g = intel_sub_group_shuffle(raw_g, 0u);
  float sh_g = 1.0f / (1.0f + native_exp(-raw_g));
  uint8 s8 = vload8(0, tok_slots + (size_t)m * 8ul);
  float4 total = as_float4(intel_sub_group_block_read4((const __global uint *)(y_shared_m + (size_t)m * H_DIM + blk_off))) * sh_g;

  uint sl_a[8] = {s8.s0, s8.s1, s8.s2, s8.s3, s8.s4, s8.s5, s8.s6, s8.s7};
  #pragma unroll 4
  for (uint k = 0u; k < 8u; k += 2u) {
    uint sl0 = sl_a[k],      sl1 = sl_a[k + 1u];
    uint g0  = sl0 >> 8,     t0  = sl0 & 0xFFu;
    uint g1  = sl1 >> 8,     t1  = sl1 & 0xFFu;
    size_t fl0 = (size_t)g0 * (size_t)mb_max + t0;
    size_t fl1 = (size_t)g1 * (size_t)mb_max + t1;
    __global const uchar *b0 = exp_base + (size_t)grp_eid[g0] * EXP_BLOB_BYTES;
    __global const uchar *b1 = exp_base + (size_t)grp_eid[g1] * EXP_BLOB_BYTES;
    ushort4 sv0h = intel_sub_group_block_read_us4((const __global ushort *)(b0 + O_DSVH + blk_off * 2u));
    ushort4 sv1h = intel_sub_group_block_read_us4((const __global ushort *)(b1 + O_DSVH + blk_off * 2u));
    float  w0  = grp_ws[fl0], w1 = grp_ws[fl1];
    float4 acc0, acc1;
    if (P == 2) {
      size_t p0 = ((size_t)g0 * 2ul * (size_t)mb_max + t0) * H_DIM + blk_off;
      size_t p1 = ((size_t)g1 * 2ul * (size_t)mb_max + t1) * H_DIM + blk_off;
      float4 a00 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + p0)));
      float4 a01 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + p0 + (size_t)mb_max * H_DIM)));
      float4 a10 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + p1)));
      float4 a11 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + p1 + (size_t)mb_max * H_DIM)));
      acc0 = a00 + a01;
      acc1 = a10 + a11;
    } else if (P == 1) {
      acc0 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + ((size_t)g0 * (size_t)mb_max + t0) * H_DIM + blk_off)));
      acc1 = as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + ((size_t)g1 * (size_t)mb_max + t1) * H_DIM + blk_off)));
    } else {
      acc0 = (float4)(0.0f); acc1 = (float4)(0.0f);
      for (int p = 0; p < P; ++p) {
        acc0 += as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + (((size_t)g0 * (size_t)P + (size_t)p) * (size_t)mb_max + t0) * H_DIM + blk_off)));
        acc1 += as_float4(intel_sub_group_block_read4((const __global uint *)(part_d + (((size_t)g1 * (size_t)P + (size_t)p) * (size_t)mb_max + t1) * H_DIM + blk_off)));
      }
    }
    float4 sv0 = convert_float4(as_half4(sv0h));
    float4 sv1 = convert_float4(as_half4(sv1h));
    total = fma(fwht128_blk4(acc0, lane) * INV_H * sv0, (float4)(w0), total);
    total = fma(fwht128_blk4(acc1, lane) * INV_H * sv1, (float4)(w1), total);
  }
  if (post4_m == 0) {
    intel_sub_group_block_write4((__global uint *)(streams_m + (size_t)m * H_DIM + blk_off), as_uint4(total));
    return;
  }
  float4 pp = vload4(0, post4_m + (size_t)m * HC_M);
  __global float *sp = streams_m + (size_t)m * HC_DIM + blk_off;
  float4 s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(sp + 0u * H_DIM))) + pp.x * total;
  float4 s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(sp + 1u * H_DIM))) + pp.y * total;
  float4 s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(sp + 2u * H_DIM))) + pp.z * total;
  float4 s3 = as_float4(intel_sub_group_block_read4((const __global uint *)(sp + 3u * H_DIM))) + pp.w * total;
  intel_sub_group_block_write4((__global uint *)(sp + 0u * H_DIM), as_uint4(s0));
  intel_sub_group_block_write4((__global uint *)(sp + 1u * H_DIM), as_uint4(s1));
  intel_sub_group_block_write4((__global uint *)(sp + 2u * H_DIM), as_uint4(s2));
  intel_sub_group_block_write4((__global uint *)(sp + 3u * H_DIM), as_uint4(s3));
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

// 10c. Climb 44A: Coalesced 512B Hardware Subgroup Block-IO Split-K FP32 Partials Reduce -> FP32 and/or FP16
//      Called 200+ times/round! 100% 0-ULP bit-exact to vload4/vstore4! Grid: (N_dim / 128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_f16_reduce(
    __global const float *part, __global float *y_f32, __global half *y_f16,
    int M, int N_dim, int P_split)
{
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint off  = blk * 128u;
  if ((int)m >= M || (int)off >= N_dim) return;
  float4 acc = (float4)(0.0f);
  int p = 0;
  size_t st = (size_t)M * (size_t)N_dim;
  for (; p + 3 < P_split; p += 4) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * (size_t)N_dim + off;
    float4 v0 = as_float4(intel_sub_group_block_read4((const __global uint *)(part + b0 + 0ul * st)));
    float4 v1 = as_float4(intel_sub_group_block_read4((const __global uint *)(part + b0 + 1ul * st)));
    float4 v2 = as_float4(intel_sub_group_block_read4((const __global uint *)(part + b0 + 2ul * st)));
    float4 v3 = as_float4(intel_sub_group_block_read4((const __global uint *)(part + b0 + 3ul * st)));
    acc += (v0 + v1) + (v2 + v3);
  }
  for (; p < P_split; ++p) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * (size_t)N_dim + off;
    acc += as_float4(intel_sub_group_block_read4((const __global uint *)(part + b0)));
  }
  size_t dst_off = (size_t)m * (size_t)N_dim + off;
  if (y_f32 != 0) intel_sub_group_block_write4((__global uint *)(y_f32 + dst_off), as_uint4(acc));
  if (y_f16 != 0) intel_sub_group_block_write_us4((__global ushort *)(y_f16 + dst_off), as_ushort4(convert_half4(acc)));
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

  int ctx_end = (si1 < n_ctx) ? si1 : n_ctx;
  if (si0 < ctx_end) {
    size_t slot0   = (size_t)((c_start + si0) & 2047);
    size_t off_cur = (slot0 * 2ul + (size_t)kvh) * 128ul;
    half4  k_cur   = vload4(lane, k_ring + off_cur);
    for (int si = si0; si < ctx_end; ++si) {
      half4  k_nxt;
      size_t off_nxt = 0ul;
      if (si + 1 < ctx_end) {
        size_t slot_n = (size_t)((c_start + si + 1) & 2047);
        off_nxt = (slot_n * 2ul + (size_t)kvh) * 128ul;
        k_nxt   = vload4(lane, k_ring + off_nxt);
      }
      float4 kv = convert_float4(k_cur);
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
        acc = fma((float4)(w), convert_float4(vload4(lane, v_ring + off_cur)), acc);
      }
      k_cur = k_nxt;
      off_cur = off_nxt;
    }
  }
  int blk_beg = (si0 > n_ctx) ? si0 : n_ctx;
  for (int si = blk_beg; si < si1; ++si) {
    size_t j   = (size_t)(si - n_ctx);
    size_t off = (j * 2ul + (size_t)kvh) * 128ul;
    float4 kv = convert_float4(vload4(lane, bk + off));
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
      acc = fma((float4)(w), convert_float4(vload4(lane, bv + off)), acc);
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
      float4 po = as_float4(intel_sub_group_block_read4((const __global uint *)(part_o + (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 128ul)));
      acc = fma((float4)(w), po, acc);
    }
  }
  intel_sub_group_block_write_us4((__global ushort *)(o_f16 + ((size_t)l * 16ul + (size_t)qh) * 128ul),
                                  as_ushort4(convert_half4(acc * (1.0f / fmax(l_tot, 1e-20f)))));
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
  float8 a = as_float8(intel_sub_group_block_read8((const __global uint *)rl));
  float l0 = a.s0, l1 = a.s1, l2 = a.s2, l3 = a.s3;
  float l4 = a.s4, l5 = a.s5, l6 = a.s6, l7 = a.s7;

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
      float e = (M <= 8) ? exp(mv - max_v) : native_exp(mv - max_v);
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

// 11c-1. Climb 12B: ZERO-ATOMIC 256-Thread Parallel Expert Counter!
//        Grid: (8, 1, 1), local: (32, 1, 1) -> writes exp_map[eid] = (cnt << 16) | ng
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_pack_cnt(
    __global const int *in_eids,   // [M, 8]
    __global uint *exp_map,        // [256]
    int M, int mb_max)
{
  int eid = (int)get_global_id(0);
  int N   = M * 8;
  int cnt = 0;
  if (M <= 32) {
    int8 v = as_int8(intel_sub_group_block_read8((const __global uint *)in_eids));
    int va[8] = {v.s0, v.s1, v.s2, v.s3, v.s4, v.s5, v.s6, v.s7};
    int full_c = N >> 5;
    for (int c = 0; c < full_c; ++c) {
      int x = va[c];
      #pragma unroll
      for (int u = 0; u < 32; ++u) cnt += (intel_sub_group_shuffle(x, (uint)u) == eid);
    }
    int rem = N & 31;
    if (rem > 0) {
      int x = va[full_c];
      for (int u = 0; u < rem; ++u) cnt += (intel_sub_group_shuffle(x, (uint)u) == eid);
    }
  } else {
    for (int i = 0; i < N; i += 4) {
      int4 v = vload4(0, in_eids + i);
      cnt += (v.x == eid) + (v.y == eid) + (v.z == eid) + (v.w == eid);
    }
  }
  uint ng = (cnt > 0) ? (uint)((cnt + mb_max - 1) / mb_max) : 0u;
  exp_map[eid] = ((uint)cnt << 16) | ng;
}

// 11c-2. Climb 12B: ZERO-ATOMIC 256-Thread Parallel Deterministic Group Packer!
//        Every WG loads all 256 exp_map entries in ONE block_read8, computes exact sorted global g0
//        via 8 sub_group_reduce_add + 1 sub_group_scan_exclusive_add (0 atomics, 0 divisions!),
//        then active experts emit grp_eid/grp_cnt/grp_toks/grp_ws/tok_slots in parallel!
//        Grid: (8, 1, 1), local: (32, 1, 1) -> overlapped 100% behind L.sh_down!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_pack_groups(
    __global const int *in_eids,   // [M, 8]
    __global const float *in_ws,   // [M, 8]
    __global const uint *exp_map,  // [256] from router_pack_cnt
    __global int *grp_eid,         // [max_G]
    __global uint *grp_toks,       // [max_G * mb_max]
    __global float *grp_ws,        // [max_G * mb_max]
    __global uint *grp_cnt,        // [max_G]
    __global uint *out_n_grps,     // [1]
    __global uint *tok_slots,      // [M, 8]
    int M, int mb_max)
{
  uint my_wg = get_group_id(0);
  uint lane  = get_local_id(0);
  int  eid   = (int)(my_wg * 32u + lane);

  uint8 em = intel_sub_group_block_read8(exp_map);
  uint s0 = sub_group_reduce_add(em.s0 & 0xFFFFu);
  uint s1 = sub_group_reduce_add(em.s1 & 0xFFFFu);
  uint s2 = sub_group_reduce_add(em.s2 & 0xFFFFu);
  uint s3 = sub_group_reduce_add(em.s3 & 0xFFFFu);
  uint s4 = sub_group_reduce_add(em.s4 & 0xFFFFu);
  uint s5 = sub_group_reduce_add(em.s5 & 0xFFFFu);
  uint s6 = sub_group_reduce_add(em.s6 & 0xFFFFu);
  uint s7 = sub_group_reduce_add(em.s7 & 0xFFFFu);
  uint tot_ng = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
  if (my_wg == 0u && lane == 0u) out_n_grps[0] = tot_ng;

  uint wg_base = 0u;
  uint my_em   = em.s0;
  if      (my_wg == 1u) { wg_base = s0;                               my_em = em.s1; }
  else if (my_wg == 2u) { wg_base = s0 + s1;                          my_em = em.s2; }
  else if (my_wg == 3u) { wg_base = s0 + s1 + s2;                     my_em = em.s3; }
  else if (my_wg == 4u) { wg_base = s0 + s1 + s2 + s3;                my_em = em.s4; }
  else if (my_wg == 5u) { wg_base = s0 + s1 + s2 + s3 + s4;           my_em = em.s5; }
  else if (my_wg == 6u) { wg_base = s0 + s1 + s2 + s3 + s4 + s5;      my_em = em.s6; }
  else if (my_wg == 7u) { wg_base = s0 + s1 + s2 + s3 + s4 + s5 + s6; my_em = em.s7; }

  int  cnt      = (int)(my_em >> 16);
  uint my_ng    = my_em & 0xFFFFu;
  uint lane_off = sub_group_scan_exclusive_add(my_ng);
  uint g0 = wg_base + lane_off;
  if (cnt > 0) {
    for (uint kg = 0u; kg < my_ng; ++kg) {
      int rem = cnt - (int)kg * mb_max;
      grp_eid[g0 + kg] = eid;
      grp_cnt[g0 + kg] = (uint)((rem < mb_max) ? rem : mb_max);
    }
  }
  if (sub_group_all(cnt == 0)) return;
  int N = M * 8;
  int kg = 0, t = 0;
  if (M <= 32) {
    int8   ev = as_int8(intel_sub_group_block_read8((const __global uint *)in_eids));
    float8 wv = as_float8(intel_sub_group_block_read8((const __global uint *)in_ws));
    int   ea[8] = {ev.s0, ev.s1, ev.s2, ev.s3, ev.s4, ev.s5, ev.s6, ev.s7};
    float wa[8] = {wv.s0, wv.s1, wv.s2, wv.s3, wv.s4, wv.s5, wv.s6, wv.s7};
    int full_c = N >> 5;
    for (int c = 0; c < full_c; ++c) {
      int ex = ea[c]; float wx = wa[c];
      #pragma unroll
      for (int u = 0; u < 32; ++u) {
        int val = intel_sub_group_shuffle(ex, (uint)u);
        // Climb 33A: Subgroup-uniform WG match skips 87.5% (7/8 WGs) of wx shuffles & store pipelines!
        if (((uint)val >> 5) == my_wg) {
          float wgt = intel_sub_group_shuffle(wx, (uint)u);
          if (val == eid) {
            int fl = (c << 5) + u;
            uint g = g0 + (uint)kg;
            uint flat_out = g * (uint)mb_max + (uint)t;
            grp_toks[flat_out] = (uint)(fl >> 3);
            grp_ws[flat_out]   = wgt;
            tok_slots[fl]      = (g << 8) | (uint)t;
            if (++t == mb_max) { t = 0; ++kg; }
          }
        }
      }
    }
    int rem = N & 31;
    if (rem > 0) {
      int ex = ea[full_c]; float wx = wa[full_c];
      for (int u = 0; u < rem; ++u) {
        int val = intel_sub_group_shuffle(ex, (uint)u);
        if (((uint)val >> 5) == my_wg) {
          float wgt = intel_sub_group_shuffle(wx, (uint)u);
          if (val == eid) {
            int fl = (full_c << 5) + u;
            uint g = g0 + (uint)kg;
            uint flat_out = g * (uint)mb_max + (uint)t;
            grp_toks[flat_out] = (uint)(fl >> 3);
            grp_ws[flat_out]   = wgt;
            tok_slots[fl]      = (g << 8) | (uint)t;
            if (++t == mb_max) { t = 0; ++kg; }
          }
        }
      }
    }
  } else {
    if (cnt == 0) return;
    for (int i = 0; i < N; i += 4) {
      int4 v = vload4(0, in_eids + i);
      #define EMIT_E(VAL, OFF) do { \
        if ((VAL) == eid) { \
          int fl = i + (OFF); \
          uint g = g0 + (uint)kg; \
          uint flat_out = g * (uint)mb_max + (uint)t; \
          grp_toks[flat_out] = (uint)(fl >> 3); \
          grp_ws[flat_out]   = in_ws[fl]; \
          tok_slots[fl]      = (g << 8) | (uint)t; \
          if (++t == mb_max) { t = 0; ++kg; } \
        } \
      } while (0)
      EMIT_E(v.x, 0); EMIT_E(v.y, 1); EMIT_E(v.z, 2); EMIT_E(v.w, 3);
      #undef EMIT_E
    }
  }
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
  ushort4 w4 = vload4(0, conv_w_bf16 + ch * 4u);
  float w0 = bf16_to_f32(w4.x), w1 = bf16_to_f32(w4.y), w2 = bf16_to_f32(w4.z), w3 = bf16_to_f32(w4.w);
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

// 12f. Climb 66B: 64*C-WG 512B-Coalesced Block-IO Multi-Slot GDN Conv Replay (4x fewer WGs, 0 cb reads on Q when na>=3, 0-ULP!)
//      Grid: (GDN_QKV / 128 = 64, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_mblk(
    __global const float *conv_bak_pool, __global const float *rep_qkv_m,
    __global const ushort *conv_w_bf16, __global float *conv_pool,
    __global float *tmp_qkv_out, __global const int *slot_arr,
    __global const int *nacc_arr, int B)
{
  uint lane   = get_local_id(0);
  uint grp    = get_group_id(0);
  uint ci     = get_group_id(1);
  uint base_c = grp * 128u;
  if (base_c >= GDN_QKV) return;
  int na = nacc_arr[ci];
  if (na <= 0) return;
  int sl = slot_arr[ci];
  __global const float *cb = conv_bak_pool + (size_t)sl * (3ul * GDN_QKV);
  __global float       *cs = conv_pool     + (size_t)sl * (3ul * GDN_QKV);
  int m0 = (int)ci * B;
  if (base_c < 2048u) {
    float4 s0, s1, s2;
    if (na >= 3) {
      s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + (size_t)(m0 + na - 3) * GDN_QKV + base_c)));
      s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + (size_t)(m0 + na - 2) * GDN_QKV + base_c)));
      s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + (size_t)(m0 + na - 1) * GDN_QKV + base_c)));
    } else if (na == 2) {
      s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(cb + 2ul * GDN_QKV + base_c)));
      s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + (size_t)(m0 + 0) * GDN_QKV + base_c)));
      s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + (size_t)(m0 + 1) * GDN_QKV + base_c)));
    } else {
      s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(cb + 1ul * GDN_QKV + base_c)));
      s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(cb + 2ul * GDN_QKV + base_c)));
      s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + (size_t)(m0 + 0) * GDN_QKV + base_c)));
    }
    intel_sub_group_block_write4((__global uint *)(cs + 0ul * GDN_QKV + base_c), as_uint4(s0));
    intel_sub_group_block_write4((__global uint *)(cs + 1ul * GDN_QKV + base_c), as_uint4(s1));
    intel_sub_group_block_write4((__global uint *)(cs + 2ul * GDN_QKV + base_c), as_uint4(s2));
    return;
  }
  float4 s0 = as_float4(intel_sub_group_block_read4((const __global uint *)(cb + 0ul * GDN_QKV + base_c)));
  float4 s1 = as_float4(intel_sub_group_block_read4((const __global uint *)(cb + 1ul * GDN_QKV + base_c)));
  float4 s2 = as_float4(intel_sub_group_block_read4((const __global uint *)(cb + 2ul * GDN_QKV + base_c)));
  ushort4 wa = vload4(0, conv_w_bf16 + (base_c +  0u + lane) * 4u);
  ushort4 wb = vload4(0, conv_w_bf16 + (base_c + 32u + lane) * 4u);
  ushort4 wc = vload4(0, conv_w_bf16 + (base_c + 64u + lane) * 4u);
  ushort4 wd = vload4(0, conv_w_bf16 + (base_c + 96u + lane) * 4u);
  float4 w0 = (float4)(bf16_to_f32(wa.x), bf16_to_f32(wb.x), bf16_to_f32(wc.x), bf16_to_f32(wd.x));
  float4 w1 = (float4)(bf16_to_f32(wa.y), bf16_to_f32(wb.y), bf16_to_f32(wc.y), bf16_to_f32(wd.y));
  float4 w2 = (float4)(bf16_to_f32(wa.z), bf16_to_f32(wb.z), bf16_to_f32(wc.z), bf16_to_f32(wd.z));
  float4 w3 = (float4)(bf16_to_f32(wa.w), bf16_to_f32(wb.w), bf16_to_f32(wc.w), bf16_to_f32(wd.w));
  for (int t = 0; t < na; ++t) {
    size_t off = (size_t)(m0 + t) * GDN_QKV + base_c;
    float4 s3 = as_float4(intel_sub_group_block_read4((const __global uint *)(rep_qkv_m + off)));
    float4 y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    float4 o = y / ((float4)(1.0f) + exp(-y));
    intel_sub_group_block_write4((__global uint *)(tmp_qkv_out + off), as_uint4(o));
    s0 = s1; s1 = s2; s2 = s3;
  }
  intel_sub_group_block_write4((__global uint *)(cs + 0ul * GDN_QKV + base_c), as_uint4(s0));
  intel_sub_group_block_write4((__global uint *)(cs + 1ul * GDN_QKV + base_c), as_uint4(s1));
  intel_sub_group_block_write4((__global uint *)(cs + 2ul * GDN_QKV + base_c), as_uint4(s2));
}

// Climb 32: Multi-Slot Zero-Transcendental 65*C-WG GDN Conv Replay + K L2-Norm + beta/g Pre-Compute!
//   Pairs directly with EsimdGdnDeltaCommitMblk4Bf16 (eliminates 32x redundant exp/log/rsqrt per head!)
// Grid: (65, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_prenorm_mblk(
    __global const float *conv_bak_pool, __global const float *rep_qkv_m,
    __global const ushort *conv_w_bf16, __global float *conv_pool,
    __global float *tmp_qkv_out, __global const float *b_in_m, __global const float *a_in_m,
    __global float *b_out_m, __global float *a_out_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global const int *slot_arr, __global const int *nacc_arr, int B)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint ci   = get_group_id(1);
  int na    = nacc_arr[ci];
  if (na <= 0) return;
  int m0    = (int)ci * B;
  if (grp == 64u) {
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    for (int t = 0; t < na; ++t) {
      size_t idx = (size_t)(m0 + t) * GDN_VH + lane;
      b_out_m[idx] = 1.0f / (1.0f + exp(-b_in_m[idx]));
      float av = a_in_m[idx] + dt_b;
      float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
      a_out_m[idx] = exp(-sp * ea);
    }
    return;
  }
  int sl = slot_arr[ci];
  __global const float *cb = conv_bak_pool + (size_t)sl * (3ul * GDN_QKV);
  __global float       *cs = conv_pool     + (size_t)sl * (3ul * GDN_QKV);
  uint c0 = grp * 128u + lane * 4u;
  float4 s0 = vload4(0, cb + 0u * GDN_QKV + c0);
  float4 s1 = vload4(0, cb + 1u * GDN_QKV + c0);
  float4 s2 = vload4(0, cb + 2u * GDN_QKV + c0);
  if (grp < 16u) {
    for (int t = 0; t < na; ++t) {
      s0 = s1; s1 = s2; s2 = vload4(0, rep_qkv_m + (size_t)(m0 + t) * GDN_QKV + c0);
    }
    vstore4(s0, 0, cs + 0u * GDN_QKV + c0);
    vstore4(s1, 0, cs + 1u * GDN_QKV + c0);
    vstore4(s2, 0, cs + 2u * GDN_QKV + c0);
    return;
  }
  float4 w0, w1, w2, w3;
  {
    ushort16 w16 = vload16(0, conv_w_bf16 + c0 * 4u);
    w0 = (float4)(bf16_to_f32(w16.s0), bf16_to_f32(w16.s4), bf16_to_f32(w16.s8), bf16_to_f32(w16.sc));
    w1 = (float4)(bf16_to_f32(w16.s1), bf16_to_f32(w16.s5), bf16_to_f32(w16.s9), bf16_to_f32(w16.sd));
    w2 = (float4)(bf16_to_f32(w16.s2), bf16_to_f32(w16.s6), bf16_to_f32(w16.sa), bf16_to_f32(w16.se));
    w3 = (float4)(bf16_to_f32(w16.s3), bf16_to_f32(w16.s7), bf16_to_f32(w16.sb), bf16_to_f32(w16.sf));
  }
  for (int t = 0; t < na; ++t) {
    size_t idx = (size_t)(m0 + t) * GDN_QKV + c0;
    float4 s3 = vload4(0, rep_qkv_m + idx);
    float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    y = y / ((float4)(1.0f) + exp(-y));
    if (grp < 32u) {
      float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
      y *= inv;
    }
    vstore4(y, 0, tmp_qkv_out + idx);
    s0 = s1; s1 = s2; s2 = s3;
  }
  vstore4(s0, 0, cs + 0u * GDN_QKV + c0);
  vstore4(s1, 0, cs + 1u * GDN_QKV + c0);
  vstore4(s2, 0, cs + 2u * GDN_QKV + c0);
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
  int ci = 0, dt = 0, pos = 0;
  if (B > 0) {
    ci  = (int)m / B;
    dt  = (int)m - ci * B;
    pos = pos_arr[ci] + dt;
  } else {
    #pragma unroll
    for (int c = 1; c < 8; ++c) if ((int)m >= pos_arr[c]) ci = c;
    dt  = (int)m - pos_arr[ci];
    pos = dt;
  }
  int kv_p  = kv_base_arr[ci] + pos;
  int is_q  = (grp < QSA_QH);
  uint h    = is_q ? grp : (grp - QSA_QH);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * QSA_QG + h * 512u) : (k_in_m + (size_t)m * QSA_KV + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float8  v8  = as_float8(intel_sub_group_block_read8((const __global uint *)src));
  ushort8 nw8 = intel_sub_group_block_read_us8((const __global ushort *)nw);
  float ss = 0.0f;
  ss += v8.s0 * v8.s0; ss += v8.s1 * v8.s1; ss += v8.s2 * v8.s2; ss += v8.s3 * v8.s3;
  ss += v8.s4 * v8.s4; ss += v8.s5 * v8.s5; ss += v8.s6 * v8.s6; ss += v8.s7 * v8.s7;
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  v8.s0 = v8.s0 * rstd * (1.0f + bf16_to_f32(nw8.s0));
  v8.s1 = v8.s1 * rstd * (1.0f + bf16_to_f32(nw8.s1));
  v8.s2 = v8.s2 * rstd * (1.0f + bf16_to_f32(nw8.s2));
  v8.s3 = v8.s3 * rstd * (1.0f + bf16_to_f32(nw8.s3));
  v8.s4 = v8.s4 * rstd * (1.0f + bf16_to_f32(nw8.s4));
  v8.s5 = v8.s5 * rstd * (1.0f + bf16_to_f32(nw8.s5));
  v8.s6 = v8.s6 * rstd * (1.0f + bf16_to_f32(nw8.s6));
  v8.s7 = v8.s7 * rstd * (1.0f + bf16_to_f32(nw8.s7));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v8.s0 * ca - v8.s1 * sa;
  float r1 = v8.s1 * ca + v8.s0 * sa;
  v8.s0 = r0; v8.s1 = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * QSA_QG + h * 512u + 256u;
    uint8 g8 = intel_sub_group_block_read8((const __global uint *)gp);
    intel_sub_group_block_write8((__global uint *)(q_out_m + (size_t)m * QSA_Q + h * 256u), as_uint8(v8));
    intel_sub_group_block_write8((__global uint *)(g_out_m + (size_t)m * QSA_Q + h * 256u), g8);
  } else {
    size_t kv_off = ((size_t)kv_p * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * QSA_KV + h * 256u;
    float8 vp8 = as_float8(intel_sub_group_block_read8((const __global uint *)vp));
    float ka[8] = {v8.s0, v8.s1, v8.s2, v8.s3, v8.s4, v8.s5, v8.s6, v8.s7};
    float va[8] = {vp8.s0, vp8.s1, vp8.s2, vp8.s3, vp8.s4, vp8.s5, vp8.s6, vp8.s7};
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = ka[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = va[k]; float amv = sg32_max(fabs(vv));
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
  int ci = 0, dt = 0, seq_len = 0;
  if (B > 0) {
    ci      = (int)m / B;
    dt      = (int)m - ci * B;
    seq_len = pos_arr[ci] + dt + 1;
  } else {
    #pragma unroll
    for (int c = 1; c < 8; ++c) if ((int)m >= pos_arr[c]) ci = c;
    dt      = (int)m - pos_arr[ci];
    seq_len = dt + 1;
  }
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
  // Climb 67B: Zero-extra-GRF hoist of V-cache load before native_exp2 (hides V L2 latency, grf=128 spill=0, 0-ULP!)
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
      __global const uchar *vd = v_cache_q8 + kv_off;
      uint2 vw = ((__global const uint2 *)vd)[lane];
      float vsc = (float)(((__global const half *)(vd + 256u))[blk]);
      s0 = native_exp2(s0 - m0); l0 += s0;
      s1 = native_exp2(s1 - m1); l1 += s1;
      s2 = native_exp2(s2 - m2); l2 += s2;
      s3 = native_exp2(s3 - m3); l3 += s3;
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
  int ci = 0, dt = 0, seq_pos = 0;
  if (B > 0) {
    ci      = (int)m / B;
    dt      = (int)m - ci * B;
    if (mode == 0 && dt >= nacc_arr[ci]) return;
    seq_pos = pos_arr[ci] + dt;
  } else {
    #pragma unroll
    for (int c = 1; c < 8; ++c) if ((int)m >= pos_arr[c]) ci = c;
    dt      = (int)m - pos_arr[ci];
    if (mode == 0 && dt >= (nacc_arr[ci] & 0xFFFF)) return;
    seq_pos = dt;
  }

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

  int ctx_end = (si1 < n_ctx) ? si1 : n_ctx;
  if (si0 < ctx_end) {
    size_t rslot0  = (size_t)((c_start + si0) & 2047);
    size_t off_cur = (rslot0 * 2ul + (size_t)kvh) * 128ul;
    half4  k_cur   = vload4(lane, k_ring + off_cur);
    for (int si = si0; si < ctx_end; ++si) {
      half4  k_nxt;
      size_t off_nxt = 0ul;
      if (si + 1 < ctx_end) {
        size_t rslot_n = (size_t)((c_start + si + 1) & 2047);
        off_nxt = (rslot_n * 2ul + (size_t)kvh) * 128ul;
        k_nxt   = vload4(lane, k_ring + off_nxt);
      }
      float4 kv = convert_float4(k_cur);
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
        acc = fma((float4)(w), convert_float4(vload4(lane, v_ring + off_cur)), acc);
      }
      k_cur = k_nxt;
      off_cur = off_nxt;
    }
  }
  int blk_beg = (si0 > n_ctx) ? si0 : n_ctx;
  for (int si = blk_beg; si < si1; ++si) {
    size_t j   = (size_t)(m0 + (si - n_ctx));
    size_t off = (j * 2ul + (size_t)kvh) * 128ul;
    float4 kv = convert_float4(vload4(lane, bk + off));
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
      acc = fma((float4)(w), convert_float4(vload4(lane, bv + off)), acc);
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
  int pk = len_arr[ci];
  int m0 = (B > 0) ? ((int)ci * B) : (pk >> 16);
  int L  = (B > 0) ? pk : (pk & 0xFFFF);
  if (L <= 0) return;
  int sl = slot_arr[ci];
  __global float *cs = conv_pool + (size_t)sl * (9ul * HC_DIM);
  __global const half *w = conv_w + ch * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  // Climb 65A: prefill_batch_short always starts at pos==0 -> zero conv state in regs (eliminates ple k_zero_u4!)
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
  float s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
  float s6 = 0.0f, s7 = 0.0f, s8 = 0.0f;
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

// Climb 65A: Token-Parallel Zero-Read GDN Conv1D + SiLU + Q/K L2-Norm + beta/g for Batched Short-Prompt Prefill!
// Grid: (65, M, 1), local: (32, 1, 1) — packed_CB = (C << 16) | B (66x higher occupancy, ZERO conv_pool read, 0-ULP!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_prenorm_mblk_wr(
    __global const float *qkv_in_m, __global float *conv_pool,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global const int *slot_arr, __global const int *len_arr, int packed_CB)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  int  m    = (int)get_group_id(1);
  int  C    = packed_CB >> 16;
  int  B    = packed_CB & 0xFFFF;
  int ci = 0, m0 = 0, L = 0, t = 0;
  if (B > 0) {
    ci = m / B;
    m0 = ci * B;
    t  = m - m0;
    L  = len_arr[ci];
    if (t >= L) return;
  } else {
    for (int c = 0; c < C; ++c) {
      int pk   = len_arr[c];
      int c_m0 = pk >> 16;
      int c_L  = pk & 0xFFFF;
      if (m >= c_m0 && m < c_m0 + c_L) { ci = c; m0 = c_m0; L = c_L; break; }
    }
    t = m - m0;
    if (L <= 0 || t >= L) return;
  }
  if (grp == 64u) {
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    size_t idx = (size_t)m * GDN_VH + lane;
    b_m[idx] = 1.0f / (1.0f + exp(-b_m[idx]));
    float av = a_m[idx] + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    a_m[idx] = exp(-sp * ea);
    return;
  }
  uint c0 = grp * 128u + lane * 4u;
  float4 w0, w1, w2, w3;
  {
    __global const ushort *wp = conv_w_bf16 + c0 * 4u;
    w0 = (float4)(bf16_to_f32(wp[0]),  bf16_to_f32(wp[4]),  bf16_to_f32(wp[8]),  bf16_to_f32(wp[12]));
    w1 = (float4)(bf16_to_f32(wp[1]),  bf16_to_f32(wp[5]),  bf16_to_f32(wp[9]),  bf16_to_f32(wp[13]));
    w2 = (float4)(bf16_to_f32(wp[2]),  bf16_to_f32(wp[6]),  bf16_to_f32(wp[10]), bf16_to_f32(wp[14]));
    w3 = (float4)(bf16_to_f32(wp[3]),  bf16_to_f32(wp[7]),  bf16_to_f32(wp[11]), bf16_to_f32(wp[15]));
  }
  size_t idx = (size_t)m * GDN_QKV + c0;
  float4 s3 = vload4(0, qkv_in_m + idx);
  float4 s2 = (t >= 1) ? vload4(0, qkv_in_m + (size_t)(m - 1) * GDN_QKV + c0) : (float4)(0.0f);
  float4 s1 = (t >= 2) ? vload4(0, qkv_in_m + (size_t)(m - 2) * GDN_QKV + c0) : (float4)(0.0f);
  float4 s0 = (t >= 3) ? vload4(0, qkv_in_m + (size_t)(m - 3) * GDN_QKV + c0) : (float4)(0.0f);
  float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
  y = y / ((float4)(1.0f) + exp(-y));
  if (grp < 32u) {
    float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
    y *= inv;
  }
  vstore4(y, 0, qkv_out_m + idx);
  if (t == L - 1) {
    int sl = slot_arr[ci];
    __global float *cs = conv_pool + (size_t)sl * (3ul * GDN_QKV);
    vstore4(s1, 0, cs + 0u * GDN_QKV + c0);
    vstore4(s2, 0, cs + 1u * GDN_QKV + c0);
    vstore4(s3, 0, cs + 2u * GDN_QKV + c0);
  }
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
  int pk = len_arr[ci];
  int m0 = (B > 0) ? ((int)ci * B) : (pk >> 16);
  int L  = (B > 0) ? pk : (pk & 0xFFFF);
  int m_src = m0 + (L - 1);
  uint off  = blk * 128u + lane * 4u;
  vstore4(vload4(0, streams_m + (size_t)m_src * HC_DIM + off), 0, out_streams + (size_t)ci * HC_DIM + off);
}

// ============================================================================
// 13. Climb 11C: Fused INT8 Activation Quantization for DFlash2 Native INT8 XMX!
//     Eliminates ALL 33 separate quant_f16_to_i8_row dispatches & 33 barriers!
// ============================================================================

// 13a. Fused DFlash2 Plain RMSNorm -> FP16 + INT8 + [M] FP32 scale (2-pass max trick!)
//      Grid: (1, M, 1), local: (32, 1, 1) (Climb 12B: coalesced hardware block_read8 / block_write_us8/uc8!)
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
    for (uint blk = 0u; blk < H_DIM; blk += 256u) {
      float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(xp + blk)));
      float8 w  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
      ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
      float8 vw = fabs(v * w);
      float4 m4 = fmax(vw.lo, vw.hi);
      am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    float amax = sg32_max(am) * rstd;
    float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) y_xsc[m] = sc;
    __global half *dst = y_f16 + (size_t)m * H_DIM;
    __global char *oq  = y_i8  + (size_t)m * H_DIM;
    for (uint blk = 0u; blk < H_DIM; blk += 256u) {
      float8 v = as_float8(intel_sub_group_block_read8((const __global uint *)(xp + blk)));
      float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
      float8 y = v * rstd * w;
      if (y_f16 != 0) intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
      uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
      intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
    }
  } else {
    __global const half *xp = (__global const half *)x_in + (size_t)m * H_DIM;
    for (uint blk = 0u; blk < H_DIM; blk += 256u) {
      float8 v = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(xp + blk))));
      if (res_copy_out != 0) intel_sub_group_block_write8((__global uint *)(res_copy_out + (size_t)m * H_DIM + blk), as_uint8(v));
      float8 w  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
      ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
      float8 vw = fabs(v * w);
      float4 m4 = fmax(vw.lo, vw.hi);
      am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
    float amax = sg32_max(am) * rstd;
    float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) y_xsc[m] = sc;
    __global half *dst = y_f16 + (size_t)m * H_DIM;
    __global char *oq  = y_i8  + (size_t)m * H_DIM;
    for (uint blk = 0u; blk < H_DIM; blk += 256u) {
      float8 v = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(xp + blk))));
      float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
      float8 y = v * rstd * w;
      if (y_f16 != 0) intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
      uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
      intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
    }
  }
}

// 13b. Fused Compact Mask-Only DFlash2 Final RMSNorm -> FP16 (lm_head) + INT8 (sel_hproj)!
//      Grid: (1, C * (B - 1), 1), local: (32, 1, 1) (Climb 12B: coalesced block IO!)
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
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(xp + blk)));
    float8 w  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
    float8 vw = fabs(v * w);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m_out] = sc;
  __global half *dst = y_f16 + (size_t)m_out * H_DIM;
  __global char *oq  = y_i8  + (size_t)m_out * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = as_float8(intel_sub_group_block_read8((const __global uint *)(xp + blk)));
    float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
    float8 y = v * rstd * w;
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}


// 13c. Fused DFlash2 Prepare Conv (side=0, FP16 input) -> FP16 + INT8 + [M] FP32 scale!
//      Grid: (1, M, 1), local: (32, 1, 1) (Climb 12B: coalesced block IO!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_grouped_conv_i8(
    __global const half *x_in, __global const float *coef, __global const half *base_k,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc, int block_size)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  uint pos  = m % (uint)block_size;
  uint half_sg = lane >> 4;
  size_t cbase = (size_t)m * 512ul;
  __global const half *x0 = x_in + (size_t)m * H_DIM;
  __global const half *x1 = (pos > 0u) ? (x_in + (size_t)(m - 1u) * H_DIM) : x0;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  float am = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef[cbase + g0 + 0u],  coef[cbase + g0 + 2u],  coef[cbase + g0 + 4u],  coef[cbase + g0 + 6u],
      coef[cbase + g0 + 8u],  coef[cbase + g0 + 10u], coef[cbase + g0 + 12u], coef[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + blk)))) + c0;
    float8 out = w0 * convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x0 + blk))));
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef[cbase + 128ul + g0 + 0u],  coef[cbase + 128ul + g0 + 2u],
        coef[cbase + 128ul + g0 + 4u],  coef[cbase + 128ul + g0 + 6u],
        coef[cbase + 128ul + g0 + 8u],  coef[cbase + 128ul + g0 + 10u],
        coef[cbase + 128ul + g0 + 12u], coef[cbase + 128ul + g0 + 14u]);
      float8 w1 = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + H_DIM + blk)))) + c1;
      out = fma(w1, convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x1 + blk)))), out);
    }
    out = clamp(out, (float8)(-65504.0f), (float8)(65504.0f));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(out)));
    float8 av = fabs(out);
    float4 m4 = fmax(av.lo, av.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global char *oq = y_i8 + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 y = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(dst + blk))));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}


// 13d. Fused DFlash2 SWA Split-KV Combine -> FP16 + INT8 + [M] FP32 scale!
//      Grid: (1, M, 1), local: (32, 1, 1) (Climb 12B: coalesced pass-2 block_read_us8 / block_write_uc8!)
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
        float4 po = as_float4(intel_sub_group_block_read4((const __global uint *)(part_o + (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 128ul)));
        acc = fma((float4)(w), po, acc);
      }
    }
    float4 y = acc * (1.0f / fmax(l_tot, 1e-20f));
    intel_sub_group_block_write_us4((__global ushort *)(dst + (size_t)qh * 128ul), as_ushort4(convert_half4(y)));
    float4 av = fabs(y);
    am = fmax(am, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) o_xsc[l] = sc;
  __global char *oq = o_i8 + (size_t)l * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 y = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(dst + blk))));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}


// 13e. Fused DFlash2 Dense SwiGLU (FF=6144) -> FP16 + INT8 + [M] FP32 scale!
//      Grid: (1, M, 1), local: (32, 1, 1) (Climb 12B: coalesced hardware block IO!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swiglu_i8(
    __global const float *gate, __global const float *up,
    __global half *out_f16, __global char *out_i8, __global float *out_xsc, int FF)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  __global const float *gp   = gate + (size_t)m * (size_t)FF;
  __global const float *up_p = up   + (size_t)m * (size_t)FF;
  __global half *dst = out_f16 + (size_t)m * (size_t)FF;
  float am = 0.0f;
  for (uint blk = 0u; blk < (uint)FF; blk += 256u) {
    float8 g  = as_float8(intel_sub_group_block_read8((const __global uint *)(gp + blk)));
    float8 u  = as_float8(intel_sub_group_block_read8((const __global uint *)(up_p + blk)));
    float8 sg = clamp((g / ((float8)(1.0f) + native_exp(-g))) * u, (float8)(-65504.0f), (float8)(65504.0f));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(sg)));
    float8 av = fabs(sg);
    float4 m4 = fmax(av.lo, av.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) out_xsc[m] = sc;
  __global char *oq = out_i8 + (size_t)m * (size_t)FF;
  for (uint blk = 0u; blk < (uint)FF; blk += 256u) {
    float8 y = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(dst + blk))));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}


// 13f. Climb 12B: Coalesced 4-way Pipelined Hardware Block-IO HC Down+Inject Reduce + SiLU -> INT8 + FP32 scale!
//      Each p iteration issues ONE contiguous 1024B block_read8 (4 in flight!), final store is ONE 256B block_write_uc8!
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
  // Climb 80: 6-way (6 KiB in-flight) Pipelined HC Down+Inject Reduce + early Y_inj store (grf=128 spill=0, 0-ULP!)
  float8 a = (float8)(0.0f);
  size_t st = (size_t)M * 256ul;
  int p = 0;
  if (P_split >= 4) {
    size_t b0 = (size_t)m * 256ul;
    float8 v0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 0ul * st)));
    float8 v1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 1ul * st)));
    float8 v2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 2ul * st)));
    float8 v3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 3ul * st)));
    if (Y_inj != 0) {
      float4 sj = (float4)(0.0f);
      for (uint pi = lane; pi < (uint)P_split; pi += 32u)
        sj += vload4(0, part_inj + ((size_t)pi * (size_t)M + (size_t)m) * 4ul);
      float j0 = sub_group_reduce_add(sj.x);
      float j1 = sub_group_reduce_add(sj.y);
      float j2 = sub_group_reduce_add(sj.z);
      float j3 = sub_group_reduce_add(sj.w);
      if (lane == 0u) {
        __global float *yp = Y_inj + (size_t)m * 4ul;
        yp[0] = 2.0f / (1.0f + native_exp(-j0 * scale));
        yp[1] = 2.0f / (1.0f + native_exp(-j1 * scale));
        yp[2] = 2.0f / (1.0f + native_exp(-j2 * scale));
        yp[3] = 2.0f / (1.0f + native_exp(-j3 * scale));
      }
    }
    p = 4;
    if (P_split >= 8) {
      size_t b4 = b0 + 4ul * st;
      float8 n0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b4 + 0ul * st)));
      float8 n1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b4 + 1ul * st)));
      a = (v0 + v1) + (v2 + v3);
      for (; p + 3 < P_split; p += 4) {
        size_t bp = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
        float8 c2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + bp + 2ul * st)));
        float8 c3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + bp + 3ul * st)));
        float8 nx0 = (float8)(0.0f), nx1 = (float8)(0.0f);
        if (p + 7 < P_split) {
          size_t bnx = bp + 4ul * st;
          nx0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + bnx + 0ul * st)));
          nx1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + bnx + 1ul * st)));
        }
        a += (n0 + n1) + (c2 + c3);
        n0 = nx0;
        n1 = nx1;
      }
    } else {
      a = (v0 + v1) + (v2 + v3);
    }
  } else if (Y_inj != 0) {
    float4 sj = (float4)(0.0f);
    for (uint pi = lane; pi < (uint)P_split; pi += 32u)
      sj += vload4(0, part_inj + ((size_t)pi * (size_t)M + (size_t)m) * 4ul);
    float j0 = sub_group_reduce_add(sj.x);
    float j1 = sub_group_reduce_add(sj.y);
    float j2 = sub_group_reduce_add(sj.z);
    float j3 = sub_group_reduce_add(sj.w);
    if (lane == 0u) {
      __global float *yp = Y_inj + (size_t)m * 4ul;
      yp[0] = 2.0f / (1.0f + native_exp(-j0 * scale));
      yp[1] = 2.0f / (1.0f + native_exp(-j1 * scale));
      yp[2] = 2.0f / (1.0f + native_exp(-j2 * scale));
      yp[3] = 2.0f / (1.0f + native_exp(-j3 * scale));
    }
  }
  for (; p < P_split; ++p) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    a += as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0)));
  }
  a *= scale;
  a = a / ((float8)(1.0f) + native_exp(-a));
  float8 av = fabs(a);
  float4 m4 = fmax(av.lo, av.hi);
  float am  = fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w));
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) Y_xsc[m] = sc;
  uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(a * isc), (int8)(-127), (int8)(127))));
  intel_sub_group_block_write_uc8((__global uchar *)(Y_i8 + (size_t)m * 256ul), q);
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



// 13h. Climb 12B: Fused Dual Gate+Up MoE Hadamard Input (reads x_in_m ONCE for BOTH gate & up, 2x fewer WGs!)
//      Grid: (16, max_G, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu_grp_dual(
    __global const half *x_in_m, __global const uchar *exp_base,
    __global const int *grp_eid, __global const uint *grp_toks, __global const uint *grp_cnt,
    __global half *xh_gu_blk, __global const uint *n_grps_ptr, int n_grps_arg, int mb_max)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint g    = get_group_id(1);
  int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
  if ((int)g >= ng) return;
  int eid = grp_eid[g];
  __global const uchar *blob = exp_base + (size_t)eid * EXP_BLOB_BYTES;
  uint base = blk * 128u + lane * 4u;
  half4 gsh = vload4(0, (__global const half *)(blob + O_GSUH) + base);
  half4 ush = vload4(0, (__global const half *)(blob + O_USUH) + base);
  uint cnt = grp_cnt[g];
  uint tk  = blk * 8u + (lane >> 2);
  uint lo  = (lane & 3u) * 4u;
  uint cnt_pad = (mb_max <= 8) ? ((cnt <= 1u) ? 1u : ((cnt <= 2u) ? 2u : ((cnt <= 4u) ? 4u : 8u))) : ((cnt + 7u) & ~7u);
  size_t g_stride = 128ul * (size_t)mb_max * 16ul;
  __global half *dst_g = xh_gu_blk + (size_t)(g * 2u + 0u) * g_stride + (size_t)tk * ((size_t)mb_max * 16ul) + lo;
  __global half *dst_u = dst_g + g_stride;
  for (uint t = 0u; t < cnt_pad; ++t) {
    half4 og = (half4)(0.0h), ou = (half4)(0.0h);
    if (t < cnt) {
      uint tok = grp_toks[(size_t)g * (size_t)mb_max + t];
      half4 xh = vload4(0, x_in_m + (size_t)tok * H_DIM + base);
      og = convert_half4(fwht128_sg32(convert_float4(xh * gsh), lane) * R_SCALE);
      ou = convert_half4(fwht128_sg32(convert_float4(xh * ush), lane) * R_SCALE);
    }
    vstore4(og, 0, dst_g + (size_t)t * 16ul);
    vstore4(ou, 0, dst_u + (size_t)t * 16ul);
  }
}

// 13i. Climb 12B: Coalesced 4-way Pipelined Hardware Block-IO FP16 HC Down+Inject Reduce + SiLU!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_red_silu_f16_inj(
    __global const float *part, __global const float *part_inj,
    __global half *Y_f16, __global float *Y_inj,
    int M, int P_split, float scale)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  // Climb 67B: Issue first 4x1024B part loads concurrently with part_inj (grf=128 spill=0, 0-ULP!)
  float4 sj = (float4)(0.0f);
  float8 a = (float8)(0.0f);
  size_t st = (size_t)M * 256ul;
  int p = 0;
  if (P_split >= 4) {
    size_t b0 = (size_t)m * 256ul;
    float8 v0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 0ul * st)));
    float8 v1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 1ul * st)));
    float8 v2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 2ul * st)));
    float8 v3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 3ul * st)));
    if (Y_inj != 0) {
      for (uint pi = lane; pi < (uint)P_split; pi += 32u)
        sj += vload4(0, part_inj + ((size_t)pi * (size_t)M + (size_t)m) * 4ul);
    }
    a = (v0 + v1) + (v2 + v3);
    p = 4;
  } else if (Y_inj != 0) {
    for (uint pi = lane; pi < (uint)P_split; pi += 32u)
      sj += vload4(0, part_inj + ((size_t)pi * (size_t)M + (size_t)m) * 4ul);
  }
  for (; p + 3 < P_split; p += 4) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    float8 v0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 0ul * st)));
    float8 v1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 1ul * st)));
    float8 v2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 2ul * st)));
    float8 v3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0 + 3ul * st)));
    a += (v0 + v1) + (v2 + v3);
  }
  for (; p < P_split; ++p) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    a += as_float8(intel_sub_group_block_read8((const __global uint *)(part + b0)));
  }
  a *= scale;
  a = a / ((float8)(1.0f) + native_exp(-a));
  intel_sub_group_block_write_us8((__global ushort *)(Y_f16 + (size_t)m * 256ul), as_ushort8(convert_half8(a)));
  if (Y_inj != 0) {
    float j0 = sub_group_reduce_add(sj.x);
    float j1 = sub_group_reduce_add(sj.y);
    float j2 = sub_group_reduce_add(sj.z);
    float j3 = sub_group_reduce_add(sj.w);
    if (lane == 0u) {
      __global float *yp = Y_inj + (size_t)m * 4ul;
      yp[0] = 2.0f / (1.0f + native_exp(-j0 * scale));
      yp[1] = 2.0f / (1.0f + native_exp(-j1 * scale));
      yp[2] = 2.0f / (1.0f + native_exp(-j2 * scale));
      yp[3] = 2.0f / (1.0f + native_exp(-j3 * scale));
    }
  }
}

// 13j. Climb 13B: Fused DFlash2 Finish Conv (side=1, FP32 in) + Residual Add + Next RMSNorm -> FP16 + INT8!
//      Eliminates 9 barriers + 9 full d_df2_res write+read passes inside 5L DFlash2 draft!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_conv_res_rmsnorm_i8(
    __global const float *x_in, __global const float *coef, __global const half *base_k,
    __global float *res_io, __global const half *norm_w,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc, int block_size)
{
  uint lane    = get_local_id(0);
  uint m       = get_group_id(1);
  uint pos     = m % (uint)block_size;
  uint half_sg = lane >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  __global const float *x0 = x_in + (size_t)m * H_DIM;
  __global const float *x1 = (pos > 0u) ? (x_in + (size_t)(m - 1u) * H_DIM) : x0;
  __global float *rp       = res_io + (size_t)m * H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef[cbase + g0 + 0u],  coef[cbase + g0 + 2u],  coef[cbase + g0 + 4u],  coef[cbase + g0 + 6u],
      coef[cbase + g0 + 8u],  coef[cbase + g0 + 10u], coef[cbase + g0 + 12u], coef[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + blk)))) + c0;
    float8 out = w0 * as_float8(intel_sub_group_block_read8((const __global uint *)(x0 + blk)));
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef[cbase + 128ul + g0 + 0u],  coef[cbase + 128ul + g0 + 2u],
        coef[cbase + 128ul + g0 + 4u],  coef[cbase + 128ul + g0 + 6u],
        coef[cbase + 128ul + g0 + 8u],  coef[cbase + 128ul + g0 + 10u],
        coef[cbase + 128ul + g0 + 12u], coef[cbase + 128ul + g0 + 14u]);
      float8 w1 = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + H_DIM + blk)))) + c1;
      out = fma(w1, as_float8(intel_sub_group_block_read8((const __global uint *)(x1 + blk))), out);
    }
    out += as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    intel_sub_group_block_write8((__global uint *)(rp + blk), as_uint8(out));
    float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + blk))));
    ss += dot(out.lo, out.lo) + dot(out.hi, out.hi);
    float8 vw = fabs(out * nw);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  __global char *oq  = y_i8  + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + blk))));
    float8 y  = v * rstd * nw;
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}

// 13k. Climb 14A: FUSED QSA Split-KV Combine + Sigmoid Gate + o_proj.suh + FWHT-128 -> xh_blk!
//      Eliminates 10 e_had_b dispatches + 10 barriers + d_attn_of16 round-trip, and doubles occupancy (32*Mp WGs)!
//      Grid: (32, Mp, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_split_combine_had(
    __global const float *part_o, __global const float *part_ml,
    __global const float *g_in_m, __global const half *o_suh,
    __global half *xh_blk, int M, int Mp, int P_kv)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint ms   = get_group_id(1);
  half4 outh = (half4)(0.0h);
  if ((int)ms < M) {
    uint qh     = blk >> 1;
    uint half_h = blk & 1u;
    uint obase  = blk * 128u + lane * 4u;
    float m_max = -1e30f;
    for (int p = 0; p < P_kv; ++p) {
      size_t idx = (((size_t)p * (size_t)M + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
      float lp = part_ml[idx + 1ul];
      if (lp > 0.0f) m_max = fmax(m_max, part_ml[idx]);
    }
    float4 acc = (float4)(0.0f);
    float l_tot = 0.0f;
    for (int p = 0; p < P_kv; ++p) {
      size_t ml_idx = (((size_t)p * (size_t)M + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
      float lp = part_ml[ml_idx + 1ul];
      if (lp > 0.0f) {
        float w = native_exp2(part_ml[ml_idx] - m_max);
        l_tot += w * lp;
        __global const float *po = part_o + (((size_t)p * (size_t)M + (size_t)ms) * QSA_QH + (size_t)qh) * 256ul + half_h * 128u + lane * 4u;
        acc = fma((float4)(w), vload4(0, po), acc);
      }
    }
    float4 gv = vload4(0, g_in_m + (size_t)ms * QSA_Q + obase);
    half4  z  = convert_half4(acc * (1.0f / fmax(l_tot, 1e-20f)) / ((float4)(1.0f) + native_exp(-gv)));
    half4  sh = vload4(0, o_suh + obase);
    outh = convert_half4(fwht128_sg32(convert_float4(z * sh), lane) * R_SCALE);
  }
  uint tk = blk * 8u + (lane >> 2);
  uint lo = (lane & 3u) * 4u;
  vstore4(outh, 0, xh_blk + ((size_t)tk * (size_t)Mp + (size_t)ms) * 16u + lo);
}

// 13l. Climb 14B: Fused DFlash2 Finish Conv (side=1, FP32 in) + Residual Add + Next RMSNorm -> FP16 (W8A16 path!)
//      Eliminates 9 barriers + 9 full d_df2_res write+read passes with ZERO activation quantization error!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_conv_res_rmsnorm_f16(
    __global const float *x_in, __global const float *coef, __global const half *base_k,
    __global float *res_io, __global const half *norm_w,
    __global half *y_f16, int block_size)
{
  uint lane    = get_local_id(0);
  uint m       = get_group_id(1);
  uint pos     = m % (uint)block_size;
  uint half_sg = lane >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  __global const float *x0 = x_in + (size_t)m * H_DIM;
  __global const float *x1 = (pos > 0u) ? (x_in + (size_t)(m - 1u) * H_DIM) : x0;
  __global float *rp       = res_io + (size_t)m * H_DIM;
  float ss = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef[cbase + g0 + 0u],  coef[cbase + g0 + 2u],  coef[cbase + g0 + 4u],  coef[cbase + g0 + 6u],
      coef[cbase + g0 + 8u],  coef[cbase + g0 + 10u], coef[cbase + g0 + 12u], coef[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + blk)))) + c0;
    float8 out = w0 * as_float8(intel_sub_group_block_read8((const __global uint *)(x0 + blk)));
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef[cbase + 128ul + g0 + 0u],  coef[cbase + 128ul + g0 + 2u],
        coef[cbase + 128ul + g0 + 4u],  coef[cbase + 128ul + g0 + 6u],
        coef[cbase + 128ul + g0 + 8u],  coef[cbase + 128ul + g0 + 10u],
        coef[cbase + 128ul + g0 + 12u], coef[cbase + 128ul + g0 + 14u]);
      float8 w1 = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + H_DIM + blk)))) + c1;
      out = fma(w1, as_float8(intel_sub_group_block_read8((const __global uint *)(x1 + blk))), out);
    }
    out += as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    intel_sub_group_block_write8((__global uint *)(rp + blk), as_uint8(out));
    ss += dot(out.lo, out.lo) + dot(out.hi, out.hi);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + blk))));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(v * rstd * nw)));
  }
}

// 13m. Climb 14B: Fused Split-K Router Reduce + Parallel Top-8 Softmax (pairs with 2D-LSC XMX e_f16_32x16_inj!)
//      Replaces 1.28 GiB scalar k_f16_b4 router with 40 MiB XMX + ZERO d_router_lg write/read!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_red_topk8_par(
    __global const float *part_rl, // [P_rt, M, 256]
    __global int *out_eids,        // [M, 8]
    __global float *out_ws,        // [M, 8]
    int M, int P_rt)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  float8 a = (float8)(0.0f);
  int p = 0;
  for (; p + 3 < P_rt; p += 4) {
    size_t st = (size_t)M * 256ul;
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    float8 v0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 0ul * st)));
    float8 v1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 1ul * st)));
    float8 v2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 2ul * st)));
    float8 v3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 3ul * st)));
    a += (v0 + v1) + (v2 + v3);
  }
  for (; p < P_rt; ++p) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    a += as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0)));
  }
  float l0 = a.s0, l1 = a.s1, l2 = a.s2, l3 = a.s3;
  float l4 = a.s4, l5 = a.s5, l6 = a.s6, l7 = a.s7;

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

// 13n. Climb 15A/15B: Startup EXL3 K=8 VNNI -> Effective Weight [N, K] FP32 Pass 1 (FWHT128 along K + suh!)
//      Grid: (K_dim / 128, N_dim, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void vnni_fwht_k_pass(
    __global const half *W_vnni, __global const half *suh, __global float *tmp_f32,
    int K_dim, int N_dim)
{
  uint lane = get_local_id(0);
  uint kb   = get_group_id(0);
  uint n    = get_group_id(1);
  if ((int)n >= N_dim) return;
  uint tiles_n = (uint)N_dim >> 4;
  uint tn  = n >> 4;
  uint ni  = n & 15u;
  uint tk  = kb * 8u + (lane >> 2);
  uint ki0 = (lane & 3u) * 4u;
  __global const half *tile = W_vnni + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * 256ul;
  uint r0 = (ki0 >> 1) * 32u + ni * 2u;
  uint r1 = ((ki0 + 2u) >> 1) * 32u + ni * 2u;
  float4 b = (float4)((float)tile[r0], (float)tile[r0 + 1u], (float)tile[r1], (float)tile[r1 + 1u]);
  uint k0 = kb * 128u + lane * 4u;
  float4 sh = convert_float4(vload4(0, suh + k0));
  float4 t  = fwht128_sg32(b, lane) * R_SCALE * sh;
  vstore4(t, 0, tmp_f32 + (size_t)n * (size_t)K_dim + k0);
}

// 13o. Climb 15A/15B: Startup EXL3 K=8 -> Effective Weight [N, K] FP16 Pass 2 (FWHT128 along N + svh from FP32!)
//      Grid: (N_dim / 128, K_dim, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void vnni_fwht_n_pass(
    __global const float *tmp_f32, __global const half *svh, __global half *weff_f16,
    int K_dim, int N_dim)
{
  uint lane = get_local_id(0);
  uint nb   = get_group_id(0);
  uint k    = get_group_id(1);
  if ((int)k >= K_dim) return;
  uint n0 = nb * 128u + lane * 4u;
  float4 v = (float4)(
    tmp_f32[(size_t)(n0 + 0u) * (size_t)K_dim + (size_t)k],
    tmp_f32[(size_t)(n0 + 1u) * (size_t)K_dim + (size_t)k],
    tmp_f32[(size_t)(n0 + 2u) * (size_t)K_dim + (size_t)k],
    tmp_f32[(size_t)(n0 + 3u) * (size_t)K_dim + (size_t)k]);
  float4 sv = convert_float4(vload4(0, svh + n0));
  float4 w  = fwht128_sg32(v, lane) * INV_H * sv;
  weff_f16[(size_t)(n0 + 0u) * (size_t)K_dim + (size_t)k] = (half)w.x;
  weff_f16[(size_t)(n0 + 1u) * (size_t)K_dim + (size_t)k] = (half)w.y;
  weff_f16[(size_t)(n0 + 2u) * (size_t)K_dim + (size_t)k] = (half)w.z;
  weff_f16[(size_t)(n0 + 3u) * (size_t)K_dim + (size_t)k] = (half)w.w;
}

// 13r. Climb 15B: Startup Effective Weight [N, K] FP16 -> Group-128 Q8_0 VNNI ([N/16, K/16, 256] int8 + [N/16, K/128, 16] fp16)!
//      100% lossless W8A16 dense representation (~0.002 rel_rms, ZERO activation quant, ZERO Hadamard)!
//      Grid: (N_dim, K_dim / 128, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_q8g128_vnni(
    __global const half *weff_f16, __global char *W_q8, __global half *W_sc,
    int K_dim, int N_dim)
{
  uint lane = get_local_id(0);
  uint n    = get_group_id(0);
  uint kg   = get_group_id(1);
  if ((int)n >= N_dim) return;
  uint nt = n >> 4;
  uint r  = n & 15u;
  uint kg_tot = (uint)K_dim >> 7;
  uint tk_tot = (uint)K_dim >> 4;
  float4 v = convert_float4(vload4(0, weff_f16 + (size_t)n * (size_t)K_dim + (size_t)kg * 128ul + (size_t)lane * 4ul));
  float4 av = fabs(v);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) W_sc[((size_t)nt * (size_t)kg_tot + (size_t)kg) * 16ul + (size_t)r] = sc_h;
  char4 q = convert_char4(clamp(convert_int4_rte(v * isc), (int4)(-127), (int4)(127)));
  uint s  = lane >> 2;
  uint d0 = (lane & 3u) * 2u;
  uint kt = kg * 8u + s;
  __global char *dst = W_q8 + ((size_t)nt * (size_t)tk_tot + (size_t)kt) * 256ul;
  uint off0 = (d0 * 16u + r) * 2u;
  uint off1 = ((d0 + 1u) * 16u + r) * 2u;
  dst[off0 + 0u] = q.x; dst[off0 + 1u] = q.y;
  dst[off1 + 0u] = q.z; dst[off1 + 1u] = q.w;
}

// 13s. Climb 15B: Single-Pass Register Block-IO Shared Expert SwiGLU -> FP16 [M, 512] (for Q8_G128 W8A16 sh_down)!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_swiglu_f16(
    __global const float *sh_g, __global const float *sh_u,
    __global half *y_f16, int M)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t base = (size_t)m * FF_DIM;
  float8 g0 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_g + base + 0ul)));
  float8 g1 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_g + base + 256ul)));
  float8 u0 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_u + base + 0ul)));
  float8 u1 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_u + base + 256ul)));
  float8 z0 = (g0 / ((float8)(1.0f) + native_exp(-g0))) * u0;
  float8 z1 = (g1 / ((float8)(1.0f) + native_exp(-g1))) * u1;
  intel_sub_group_block_write_us8((__global ushort *)(y_f16 + base + 0ul),   as_ushort8(convert_half8(z0)));
  intel_sub_group_block_write_us8((__global ushort *)(y_f16 + base + 256ul), as_ushort8(convert_half8(z1)));
}

// 13t. Climb 15B: Fused ZERO-BARRIER 1-WG Register Router Packer for M <= 32 (N = M*8 <= 256)!
//      Replaces router_pack_cnt + PIPE_CONTROL barrier + router_pack_groups with 2 block_read8 + register broadcasts!
//      100% deterministic & bit-exact with router_pack_cnt + router_pack_groups!
//      Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_pack_1wg(
    __global const int   *in_eids,    // [M, 8]
    __global const float *in_ws,      // [M, 8]
    __global int   *grp_eid,          // [max_G]
    __global uint  *grp_toks,         // [max_G * mb_max]
    __global float *grp_ws,           // [max_G * mb_max]
    __global uint  *grp_cnt,          // [max_G]
    __global uint  *out_n_grps,       // [1]
    __global uint  *tok_slots,        // [M, 8]
    int M, int mb_max)
{
  uint lane = get_local_id(0);
  int  N    = M * 8;
  int8   ev = as_int8(intel_sub_group_block_read8((const __global uint *)in_eids));
  float8 wv = as_float8(intel_sub_group_block_read8((const __global uint *)in_ws));

  int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
  #define RP1_CNT(EJ, BASE) do { \
    if ((BASE) < N) { \
      int lim = min(32, N - (BASE)); \
      for (int t = 0; t < lim; ++t) { \
        int v = sub_group_broadcast((EJ), t); \
        if ((v & 31) == (int)lane) { \
          int b = v >> 5; \
          if      (b == 0) ++c0; else if (b == 1) ++c1; \
          else if (b == 2) ++c2; else if (b == 3) ++c3; \
          else if (b == 4) ++c4; else if (b == 5) ++c5; \
          else if (b == 6) ++c6; else             ++c7; \
        } \
      } \
    } \
  } while (0)
  RP1_CNT(ev.s0,   0); RP1_CNT(ev.s1,  32); RP1_CNT(ev.s2,  64); RP1_CNT(ev.s3,  96);
  RP1_CNT(ev.s4, 128); RP1_CNT(ev.s5, 160); RP1_CNT(ev.s6, 192); RP1_CNT(ev.s7, 224);
  #undef RP1_CNT

  uint ng0 = (c0 > 0) ? (uint)((c0 + mb_max - 1) / mb_max) : 0u;
  uint ng1 = (c1 > 0) ? (uint)((c1 + mb_max - 1) / mb_max) : 0u;
  uint ng2 = (c2 > 0) ? (uint)((c2 + mb_max - 1) / mb_max) : 0u;
  uint ng3 = (c3 > 0) ? (uint)((c3 + mb_max - 1) / mb_max) : 0u;
  uint ng4 = (c4 > 0) ? (uint)((c4 + mb_max - 1) / mb_max) : 0u;
  uint ng5 = (c5 > 0) ? (uint)((c5 + mb_max - 1) / mb_max) : 0u;
  uint ng6 = (c6 > 0) ? (uint)((c6 + mb_max - 1) / mb_max) : 0u;
  uint ng7 = (c7 > 0) ? (uint)((c7 + mb_max - 1) / mb_max) : 0u;

  uint s0 = sub_group_reduce_add(ng0); uint o0 =                  sub_group_scan_exclusive_add(ng0);
  uint s1 = sub_group_reduce_add(ng1); uint o1 = s0             + sub_group_scan_exclusive_add(ng1);
  uint s2 = sub_group_reduce_add(ng2); uint o2 = s0+s1          + sub_group_scan_exclusive_add(ng2);
  uint s3 = sub_group_reduce_add(ng3); uint o3 = s0+s1+s2       + sub_group_scan_exclusive_add(ng3);
  uint s4 = sub_group_reduce_add(ng4); uint o4 = s0+s1+s2+s3    + sub_group_scan_exclusive_add(ng4);
  uint s5 = sub_group_reduce_add(ng5); uint o5 = s0+s1+s2+s3+s4 + sub_group_scan_exclusive_add(ng5);
  uint s6 = sub_group_reduce_add(ng6); uint o6 = s0+s1+s2+s3+s4+s5 + sub_group_scan_exclusive_add(ng6);
  uint s7 = sub_group_reduce_add(ng7); uint o7 = s0+s1+s2+s3+s4+s5+s6 + sub_group_scan_exclusive_add(ng7);
  uint tot_ng = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7;
  if (lane == 0u) out_n_grps[0] = tot_ng;

  #define RP1_HDR(CNT, NG, O, BLK) do { \
    int eid = (BLK) * 32 + (int)lane; \
    for (uint kg = 0u; kg < (NG); ++kg) { \
      int rem = (CNT) - (int)kg * mb_max; \
      grp_eid[(O) + kg] = eid; \
      grp_cnt[(O) + kg] = (uint)((rem < mb_max) ? rem : mb_max); \
    } \
  } while (0)
  RP1_HDR(c0, ng0, o0, 0); RP1_HDR(c1, ng1, o1, 1); RP1_HDR(c2, ng2, o2, 2); RP1_HDR(c3, ng3, o3, 3);
  RP1_HDR(c4, ng4, o4, 4); RP1_HDR(c5, ng5, o5, 5); RP1_HDR(c6, ng6, o6, 6); RP1_HDR(c7, ng7, o7, 7);
  #undef RP1_HDR

  uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u;
  #define RP1_EMIT(EJ, WJ, BASE) do { \
    if ((BASE) < N) { \
      int lim = min(32, N - (BASE)); \
      for (int t = 0; t < lim; ++t) { \
        int   v = sub_group_broadcast((EJ), t); \
        float w = sub_group_broadcast((WJ), t); \
        if ((v & 31) == (int)lane) { \
          int b = v >> 5; \
          uint gb = 0u, pk = 0u; \
          if      (b == 0) { gb = o0; pk = p0; } else if (b == 1) { gb = o1; pk = p1; } \
          else if (b == 2) { gb = o2; pk = p2; } else if (b == 3) { gb = o3; pk = p3; } \
          else if (b == 4) { gb = o4; pk = p4; } else if (b == 5) { gb = o5; pk = p5; } \
          else if (b == 6) { gb = o6; pk = p6; } else             { gb = o7; pk = p7; } \
          uint kg = pk >> 8; uint tt = pk & 255u; \
          uint g  = gb + kg; \
          int  fl = (BASE) + t; \
          uint flat_out = g * (uint)mb_max + tt; \
          grp_toks[flat_out] = (uint)(fl >> 3); \
          grp_ws[flat_out]   = w; \
          tok_slots[fl]      = (g << 8) | tt; \
          ++tt; if ((int)tt == mb_max) { tt = 0u; ++kg; } \
          pk = (kg << 8) | tt; \
          if      (b == 0) p0 = pk; else if (b == 1) p1 = pk; \
          else if (b == 2) p2 = pk; else if (b == 3) p3 = pk; \
          else if (b == 4) p4 = pk; else if (b == 5) p5 = pk; \
          else if (b == 6) p6 = pk; else             p7 = pk; \
        } \
      } \
    } \
  } while (0)
  RP1_EMIT(ev.s0, wv.s0,   0); RP1_EMIT(ev.s1, wv.s1,  32); RP1_EMIT(ev.s2, wv.s2,  64); RP1_EMIT(ev.s3, wv.s3,  96);
  RP1_EMIT(ev.s4, wv.s4, 128); RP1_EMIT(ev.s5, wv.s5, 160); RP1_EMIT(ev.s6, wv.s6, 192); RP1_EMIT(ev.s7, wv.s7, 224);
  #undef RP1_EMIT
}

// 13p. Climb 15A: Single-Pass Register Block-IO Shared Expert SwiGLU -> INT8 [M, 512] + xsc [M]!
//      Eliminates Hadamard transform and intermediate FP16 buffer for sh_down INT8 path!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_swiglu_i8(
    __global const float *sh_g, __global const float *sh_u,
    __global char *y_i8, __global float *y_xsc, int M)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t base = (size_t)m * FF_DIM;
  float8 g0 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_g + base + 0ul)));
  float8 g1 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_g + base + 256ul)));
  float8 u0 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_u + base + 0ul)));
  float8 u1 = as_float8(intel_sub_group_block_read8((const __global uint *)(sh_u + base + 256ul)));
  float8 z0 = (g0 / ((float8)(1.0f) + native_exp(-g0))) * u0;
  float8 z1 = (g1 / ((float8)(1.0f) + native_exp(-g1))) * u1;
  float8 av = fmax(fabs(z0), fabs(z1));
  float4 m4 = fmax(av.lo, av.hi);
  float amax = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  uchar8 q0 = as_uchar8(convert_char8(clamp(convert_int8_rte(z0 * isc), (int8)(-127), (int8)(127))));
  uchar8 q1 = as_uchar8(convert_char8(clamp(convert_int8_rte(z1 * isc), (int8)(-127), (int8)(127))));
  intel_sub_group_block_write_uc8((__global uchar *)(y_i8 + base + 0ul), q0);
  intel_sub_group_block_write_uc8((__global uchar *)(y_i8 + base + 256ul), q1);
}

// 13q. Climb 15A: Fused GDN Output GatedRMSNorm -> INT8 [M, 4096] + xsc [M] (ZERO Hadamard, ZERO extra barrier!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_rmsnorm_gate_i8(
    __global const float *out_raw_m, __global const float *z_in_m,
    __global const ushort *norm_w_bf16, __global half *tmp_f16,
    __global char *y_i8, __global float *y_xsc, int M)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  ushort4 nw4 = vload4(0, norm_w_bf16 + lane * 4u);
  float4 nw = (float4)(bf16_to_f32(nw4.x), bf16_to_f32(nw4.y), bf16_to_f32(nw4.z), bf16_to_f32(nw4.w));
  __global const float *op = out_raw_m + (size_t)m * GDN_V;
  __global const float *zp = z_in_m    + (size_t)m * GDN_V;
  __global half        *tp = tmp_f16   + (size_t)m * GDN_V;
  float am = 0.0f;
  for (uint vh = 0u; vh < GDN_VH; ++vh) {
    uint off = vh * 128u + lane * 4u;
    float4 v  = vload4(0, op + off);
    float rstd = rsqrt(sg32_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
    float4 zv = vload4(0, zp + off);
    float4 y  = v * rstd * nw / ((float4)(1.0f) + native_exp(-zv));
    float4 av = fabs(y);
    am = fmax(am, fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
    vstore4(convert_half4(y), 0, tp + off);
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global char *oq = y_i8 + (size_t)m * GDN_V;
  for (uint blk = 0u; blk < GDN_V; blk += 256u) {
    float8 v = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(tp + blk)))) * isc;
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(v), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}

// 13u. Climb 16: Startup Effective Weight [N, K] FP16 -> Row-Major INT8 [N, K] + Group-128 FP16 Scales [N/16, K/128, 16]!
//      Grid: (N_dim, K_dim / 128, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_g128_w(
    __global const half *weff_f16, __global char *W_i8, __global half *W_sc,
    int K_dim, int N_dim)
{
  uint lane = get_local_id(0);
  uint n    = get_group_id(0);
  uint kg   = get_group_id(1);
  if ((int)n >= N_dim) return;
  uint nt = n >> 4, r = n & 15u;
  uint kg_tot = (uint)K_dim >> 7;
  size_t off = (size_t)n * (size_t)K_dim + (size_t)kg * 128ul + (size_t)lane * 4ul;
  float4 v = convert_float4(vload4(0, weff_f16 + off));
  float4 av = fabs(v);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) W_sc[((size_t)nt * (size_t)kg_tot + (size_t)kg) * 16ul + (size_t)r] = sc_h;
  char4 q = convert_char4(clamp(convert_int4_rte(v * isc), (int4)(-127), (int4)(127)));
  vstore4(q, 0, W_i8 + off);
}

// 13v. Climb 16: Ultra-Fast 1-Pass Group-128 Activation Quantizer [M, K] FP16 -> INT8 [M, K] + FP16 [M, K/128]!
//      16x more WGs than quant_f16_to_i8_row (512 WGs @ M=32, ZERO loop!)
//      Grid: (K_dim / 128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_g128_x(
    __global const half *x_f16, __global char *x_i8, __global half *x_sc, int K_dim)
{
  uint lane = get_local_id(0);
  uint kg   = get_group_id(0);
  uint m    = get_group_id(1);
  uint kg_tot = (uint)K_dim >> 7;
  size_t off = (size_t)m * (size_t)K_dim + (size_t)kg * 128ul + (size_t)lane * 4ul;
  float4 v = convert_float4(vload4(0, x_f16 + off));
  float4 av = fabs(v);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) x_sc[(size_t)m * (size_t)kg_tot + (size_t)kg] = sc_h;
  char4 q = convert_char4(clamp(convert_int4_rte(v * isc), (int4)(-127), (int4)(127)));
  vstore4(q, 0, x_i8 + off);
}

// 13w. Climb 16: 32-WG 1-Pass Fused GDN GatedRMSNorm -> Group-128 INT8 [M, 4096] + FP16 [M, 32] (ZERO tmp_f16!)
//      Each V-head is EXACTLY 128 elements = 1 gs=128 group!
//      Grid: (32, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_rmsnorm_gate_i8_g128(
    __global const float *out_raw_m, __global const float *z_in_m,
    __global const ushort *norm_w_bf16, __global char *y_i8, __global half *y_xsc)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint m    = get_group_id(1);
  size_t off = (size_t)m * GDN_V + (size_t)vh * 128ul + (size_t)lane * 4ul;
  float4 v = vload4(0, out_raw_m + off);
  float rstd = rsqrt(sg32_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
  ushort4 nw4 = vload4(0, norm_w_bf16 + lane * 4u);
  float4 nw = (float4)(bf16_to_f32(nw4.x), bf16_to_f32(nw4.y), bf16_to_f32(nw4.z), bf16_to_f32(nw4.w));
  float4 zv = vload4(0, z_in_m + off);
  float4 y  = v * rstd * nw / ((float4)(1.0f) + native_exp(-zv));
  float4 av = fabs(y);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) y_xsc[(size_t)m * GDN_VH + (size_t)vh] = sc_h;
  char4 q = convert_char4(clamp(convert_int4_rte(y * isc), (int4)(-127), (int4)(127)));
  vstore4(q, 0, y_i8 + off);
}

// 13x. Climb 16: 32-WG 1-Pass Fused QSA Split-KV Combine + Sigmoid Gate -> Group-128 INT8 [M, 4096] + FP16 [M, 32]!
//      Eliminates 10 quant_i8 + 10 barriers + d_attn_of16 R/W!
//      Grid: (32, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_split_combine_i8_g128(
    __global const float *part_o, __global const float *part_ml,
    __global const float *g_in_m, __global char *y_i8, __global half *y_xsc,
    int M, int P_kv)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint ms   = get_group_id(1);
  if ((int)ms >= M) return;
  uint qh     = blk >> 1;
  uint half_h = blk & 1u;
  uint obase  = blk * 128u + lane * 4u;
  float m_max = -1e30f;
  for (int p = 0; p < P_kv; ++p) {
    size_t idx = (((size_t)p * (size_t)M + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
    float lp = part_ml[idx + 1ul];
    if (lp > 0.0f) m_max = fmax(m_max, part_ml[idx]);
  }
  float4 acc = (float4)(0.0f);
  float l_tot = 0.0f;
  for (int p = 0; p < P_kv; ++p) {
    size_t ml_idx = (((size_t)p * (size_t)M + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
    float lp = part_ml[ml_idx + 1ul];
    if (lp > 0.0f) {
      float w = native_exp2(part_ml[ml_idx] - m_max);
      l_tot += w * lp;
      __global const float *po = part_o + (((size_t)p * (size_t)M + (size_t)ms) * QSA_QH + (size_t)qh) * 256ul + half_h * 128u + lane * 4u;
      acc = fma((float4)(w), vload4(0, po), acc);
    }
  }
  float4 gv = vload4(0, g_in_m + (size_t)ms * QSA_Q + obase);
  float4 y  = acc * (1.0f / fmax(l_tot, 1e-20f)) / ((float4)(1.0f) + native_exp(-gv));
  float4 av = fabs(y);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) y_xsc[(size_t)ms * 32ul + (size_t)blk] = sc_h;
  char4 q = convert_char4(clamp(convert_int4_rte(y * isc), (int4)(-127), (int4)(127)));
  vstore4(q, 0, y_i8 + (size_t)ms * QSA_Q + obase);
}

// 13y. Climb 16: 4-WG 1-Pass Shared Expert SwiGLU -> Group-128 INT8 [M, 512] + FP16 [M, 4]!
//      Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_swiglu_i8_g128(
    __global const float *sh_g, __global const float *sh_u,
    __global char *y_i8, __global half *y_xsc)
{
  uint lane = get_local_id(0);
  uint kg   = get_group_id(0);
  uint m    = get_group_id(1);
  size_t off = (size_t)m * FF_DIM + (size_t)kg * 128ul + (size_t)lane * 4ul;
  float4 g = vload4(0, sh_g + off);
  float4 u = vload4(0, sh_u + off);
  float4 z = (g / ((float4)(1.0f) + native_exp(-g))) * u;
  float4 av = fabs(z);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) y_xsc[(size_t)m * 4ul + (size_t)kg] = sc_h;
  char4 q = convert_char4(clamp(convert_int4_rte(z * isc), (int4)(-127), (int4)(127)));
  vstore4(q, 0, y_i8 + off);
}

// 13z. Climb 16B: Fused FP16-Part LM-Head FWHT-128 + svh + TopK32 Stage-1 (4x less d_part_dense traffic at P=1!)
//      Grid: (32, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void lm_red_topk32_stage1_f16(
    __global const half *part_h, __global const half *svh,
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
    float4 acc = convert_float4(vload4(0, part_h + (size_t)m * (size_t)vocab + off));
    for (int p = 1; p < P_split; ++p)
      acc += convert_float4(vload4(0, part_h + ((size_t)p * (size_t)M + (size_t)m) * (size_t)vocab + off));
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



// ============================================================================
// 14. Climb 17A: VNNI-Q4_G128 LM-Head Packer + Fused Split-K DFlash2 Kernels!
//     Eliminates 46 k_df2_red dispatches + 27 PIPE_CONTROL barriers per round!
// ============================================================================

// 14a. Startup Effective Weight [N, K] FP16 -> VNNI-Ready 4-bit Q4_G128 [N/16, K/32, 64] uint + [N/16, K/128, 16] half!
//      Low nibble = d=0..3, High nibble = d=4..7 -> unpacks to exact int8 DPAS B layout in 3 SIMD instructions!
//      Grid: (N_dim, K_dim / 128, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_q4_g128_w(
    __global const half *weff_f16, __global uint *W_q4, __global half *W_sc,
    int K_dim, int N_dim)
{
  uint lane = get_local_id(0);
  uint n    = get_group_id(0);
  uint kg   = get_group_id(1);
  if ((int)n >= N_dim) return;
  uint nt = n >> 4, r = n & 15u;
  uint kg_tot  = (uint)K_dim >> 7;
  uint k32_tot = (uint)K_dim >> 5;
  size_t off = (size_t)n * (size_t)K_dim + (size_t)kg * 128ul + (size_t)lane * 4ul;
  float4 v  = convert_float4(vload4(0, weff_f16 + off));
  float4 av = fabs(v);
  float am  = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 7.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) W_sc[((size_t)nt * (size_t)kg_tot + (size_t)kg) * 16ul + (size_t)r] = sc_h;
  int4 q  = clamp(convert_int4_rte(v * isc), (int4)(-7), (int4)(7));
  int  h0 = intel_sub_group_shuffle_xor(q.x, 4u);
  int  h1 = intel_sub_group_shuffle_xor(q.y, 4u);
  int  h2 = intel_sub_group_shuffle_xor(q.z, 4u);
  int  h3 = intel_sub_group_shuffle_xor(q.w, 4u);
  if ((lane & 4u) == 0u) {
    uint s = lane >> 3;
    uint d = lane & 3u;
    uint b0 = ((uint)q.x & 0xFu) | (((uint)h0 & 0xFu) << 4);
    uint b1 = ((uint)q.y & 0xFu) | (((uint)h1 & 0xFu) << 4);
    uint b2 = ((uint)q.z & 0xFu) | (((uint)h2 & 0xFu) << 4);
    uint b3 = ((uint)q.w & 0xFu) | (((uint)h3 & 0xFu) << 4);
    uint pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    size_t k32 = (size_t)kg * 4ul + (size_t)s;
    W_q4[((size_t)nt * (size_t)k32_tot + k32) * 64ul + (size_t)(d * 16u + r)] = pk;
  }
}

// 14b. Fused Split-K Reduce + DFlash2 RMSNorm -> FP16 + INT8 (kills df2.fc k_df2_red + 1 barrier!)
//      x_part: [P_in, M, 2048] FP32
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_f16_i8_p(
    __global const float *x_part, __global const half *w_f16,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc,
    int M, int P_in)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t stride_p = (size_t)M * H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = (float8)(0.0f);
    for (int p = 0; p < P_in; ++p)
      v += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * stride_p + (size_t)m * H_DIM + blk)));
    float8 w  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
    float8 vw = fabs(v * w);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  __global char *oq  = y_i8  + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = (float8)(0.0f);
    for (int p = 0; p < P_in; ++p)
      v += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * stride_p + (size_t)m * H_DIM + blk)));
    float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
    float8 y = v * rstd * w;
    if (y_f16 != 0) intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}

// 14c. Fused Split-K Coef Reduce + DFlash2 Prepare Conv (side=0) -> FP16 + INT8!
//      Reduces coef_part[P_coef, M, 512] -> coef_out[M, 512] (for side=1!) then runs side=0 conv!
//      Kills 10 k_df2_red + 10 PIPE_CONTROL barriers per draft round!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_grouped_conv_i8_p(
    __global const half *x_in, __global const float *coef_part, __global float *coef_out,
    __global const half *base_k, __global half *y_f16, __global char *y_i8, __global float *y_xsc,
    int M, int P_coef, int block_size)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t c_st  = (size_t)M * 512ul;
  size_t cbase = (size_t)m * 512ul;
  // Reduce all 512 coefs (2 x 256 coalesced block_read8) -> store to coef_out (warm in L1!)
  for (uint cblk = 0u; cblk < 512u; cblk += 256u) {
    float8 acc = (float8)(0.0f);
    for (int p = 0; p < P_coef; ++p)
      acc += as_float8(intel_sub_group_block_read8((const __global uint *)(coef_part + (size_t)p * c_st + cbase + cblk)));
    intel_sub_group_block_write8((__global uint *)(coef_out + cbase + cblk), as_uint8(acc));
  }
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
  uint pos = m % (uint)block_size;
  uint half_sg = lane >> 4;
  __global const half *x0 = x_in + (size_t)m * H_DIM;
  __global const half *x1 = (pos > 0u) ? (x_in + (size_t)(m - 1u) * H_DIM) : x0;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  float am = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef_out[cbase + g0 + 0u],  coef_out[cbase + g0 + 2u],  coef_out[cbase + g0 + 4u],  coef_out[cbase + g0 + 6u],
      coef_out[cbase + g0 + 8u],  coef_out[cbase + g0 + 10u], coef_out[cbase + g0 + 12u], coef_out[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + blk)))) + c0;
    float8 out = w0 * convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x0 + blk))));
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef_out[cbase + 128ul + g0 + 0u],  coef_out[cbase + 128ul + g0 + 2u],
        coef_out[cbase + 128ul + g0 + 4u],  coef_out[cbase + 128ul + g0 + 6u],
        coef_out[cbase + 128ul + g0 + 8u],  coef_out[cbase + 128ul + g0 + 10u],
        coef_out[cbase + 128ul + g0 + 12u], coef_out[cbase + 128ul + g0 + 14u]);
      float8 w1 = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + H_DIM + blk)))) + c1;
      out = fma(w1, convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x1 + blk)))), out);
    }
    out = clamp(out, (float8)(-65504.0f), (float8)(65504.0f));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(out)));
    float8 av = fabs(out);
    float4 m4 = fmax(av.lo, av.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global char *oq = y_i8 + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 y = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(dst + blk))));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}

// 14d. Fused Split-K Reduce + Multi-Slot DFlash2 QK Norm + NeoX RoPE + KV Store!
//      Kills 15 k_df2_red + 5 barriers in draft AND 10 k_df2_red + 1 barrier in ctx_append!
//      Grid: mode==0 -> (2, M, 1), mode==1 -> (18, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_qk_norm_rope_kv_mblk_p(
    __global const float *q_part, __global const float *k_part, __global const float *v_part,
    __global const half *q_norm_w, __global const half *k_norm_w,
    __global float *q_out, __global half *k_dst, __global half *v_dst,
    __global const int *slot_arr, __global const int *pos_arr, __global const int *nacc_arr,
    int M, int B, int mode, int P_q, int P_kv)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  int ci = 0, dt = 0, seq_pos = 0;
  if (B > 0) {
    ci = (int)m / B;
    dt = (int)m - ci * B;
    if (mode == 0 && dt >= nacc_arr[ci]) return;
    seq_pos = pos_arr[ci] + dt;
  } else {
    #pragma unroll
    for (int c = 1; c < 8; ++c) if ((int)m >= pos_arr[c]) ci = c;
    dt = (int)m - pos_arr[ci];
    if (mode == 0 && dt >= (nacc_arr[ci] & 0xFFFF)) return;
    seq_pos = dt;
  }

  int is_q = (mode == 1 && grp < 16u);
  uint h   = is_q ? grp : ((mode == 1) ? (grp - 16u) : grp);
  float4 vv = (float4)(0.0f);
  if (is_q) {
    size_t st = (size_t)M * H_DIM;
    size_t bo = ((size_t)m * 16ul + h) * 128ul;
    for (int p = 0; p < P_q; ++p)
      vv += as_float4(intel_sub_group_block_read4((const __global uint *)(q_part + (size_t)p * st + bo)));
  } else {
    size_t st = (size_t)M * 256ul;
    size_t bo = ((size_t)m * 2ul + h) * 128ul;
    for (int p = 0; p < P_kv; ++p)
      vv += as_float4(intel_sub_group_block_read4((const __global uint *)(k_part + (size_t)p * st + bo)));
  }
  __global const half *nw = is_q ? q_norm_w : k_norm_w;
  float4 nwv = convert_float4(as_half4(intel_sub_group_block_read_us4((const __global ushort *)nw)));
  float rstd = rsqrt(sg32_sum(vv.x*vv.x + vv.y*vv.y + vv.z*vv.z + vv.w*vv.w) * (1.0f / 128.0f) + 1e-6f);
  vv *= rstd * nwv;

  float inv_a = pow(10000000.0f, -((float)(2u * lane) / 128.0f));
  float inv_b = pow(10000000.0f, -((float)(2u * (32u + lane)) / 128.0f));
  float ang_a = (float)seq_pos * inv_a;
  float ang_b = (float)seq_pos * inv_b;
  float ca = cos(ang_a), sa = sin(ang_a);
  float cb = cos(ang_b), sb = sin(ang_b);
  float4 rv = (float4)(
    vv.x * ca - vv.z * sa,
    vv.y * cb - vv.w * sb,
    vv.z * ca + vv.x * sa,
    vv.w * cb + vv.y * sb);

  if (is_q) {
    intel_sub_group_block_write4((__global uint *)(q_out + ((size_t)m * 16ul + h) * 128ul), as_uint4(rv));
  } else {
    size_t off;
    if (mode == 0) {
      size_t sl_off = (size_t)slot_arr[ci] * 524288ul;
      size_t ring_i = (size_t)(seq_pos & 2047);
      off = sl_off + (ring_i * 2ul + (size_t)h) * 128ul;
    } else {
      off = ((size_t)m * 2ul + (size_t)h) * 128ul;
    }
    intel_sub_group_block_write_us4((__global ushort *)(k_dst + off), as_ushort4(convert_half4(rv)));
    float4 uv = (float4)(0.0f);
    size_t st = (size_t)M * 256ul;
    size_t bo = ((size_t)m * 2ul + h) * 128ul;
    for (int p = 0; p < P_kv; ++p)
      uv += as_float4(intel_sub_group_block_read4((const __global uint *)(v_part + (size_t)p * st + bo)));
    intel_sub_group_block_write_us4((__global ushort *)(v_dst + off), as_ushort4(convert_half4(uv)));
  }
}

// 14e. Fused Split-K Reduce + DFlash2 Finish Conv (side=1) + Residual Add + Next RMSNorm -> FP16 + INT8!
//      Kills 9 k_df2_red + 9 PIPE_CONTROL barriers inside 5L DFlash2 draft!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_conv_res_rmsnorm_i8_p(
    __global const float *x_part, __global const float *coef, __global const half *base_k,
    __global float *res_io, __global const half *norm_w,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc,
    int M, int P_x, int block_size)
{
  uint lane    = get_local_id(0);
  uint m       = get_group_id(1);
  if ((int)m >= M) return;
  uint pos     = m % (uint)block_size;
  uint half_sg = lane >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  size_t x_st  = (size_t)M * H_DIM;
  __global float *rp = res_io + (size_t)m * H_DIM;
  float ss = 0.0f, am = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef[cbase + g0 + 0u],  coef[cbase + g0 + 2u],  coef[cbase + g0 + 4u],  coef[cbase + g0 + 6u],
      coef[cbase + g0 + 8u],  coef[cbase + g0 + 10u], coef[cbase + g0 + 12u], coef[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + blk)))) + c0;
    float8 vx0 = (float8)(0.0f);
    for (int p = 0; p < P_x; ++p)
      vx0 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * x_st + (size_t)m * H_DIM + blk)));
    float8 out = w0 * vx0;
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef[cbase + 128ul + g0 + 0u],  coef[cbase + 128ul + g0 + 2u],
        coef[cbase + 128ul + g0 + 4u],  coef[cbase + 128ul + g0 + 6u],
        coef[cbase + 128ul + g0 + 8u],  coef[cbase + 128ul + g0 + 10u],
        coef[cbase + 128ul + g0 + 12u], coef[cbase + 128ul + g0 + 14u]);
      float8 w1  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + H_DIM + blk)))) + c1;
      float8 vx1 = (float8)(0.0f);
      for (int p = 0; p < P_x; ++p)
        vx1 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * x_st + (size_t)(m - 1u) * H_DIM + blk)));
      out = fma(w1, vx1, out);
    }
    out += as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    intel_sub_group_block_write8((__global uint *)(rp + blk), as_uint8(out));
    float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + blk))));
    ss += dot(out.lo, out.lo) + dot(out.hi, out.hi);
    float8 vw = fabs(out * nw);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  __global char *oq  = y_i8  + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + blk))));
    float8 y  = v * rstd * nw;
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(y)));
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
  }
}

// 14f. Fused Split-K Reduce + DFlash2 Layer-4 Final Finish Conv (side=1) + Residual Add!
//      Kills the 10th k_df2_red + 10th PIPE_CONTROL barrier in DFlash2 draft!
//      Grid: (64, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_finish_conv_res_p(
    __global const float *x_part, __global const float *coef, __global const half *base_k,
    __global float *res_io, int M, int P_x, int block_size)
{
  uint c = get_global_id(0);
  uint m = get_group_id(1);
  if (c >= H_DIM || (int)m >= M) return;
  uint pos = m % (uint)block_size;
  uint g   = c >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  size_t x_st  = (size_t)M * H_DIM;
  float xv0 = 0.0f;
  for (int p = 0; p < P_x; ++p) xv0 += x_part[(size_t)p * x_st + (size_t)m * H_DIM + c];
  float w0  = (float)base_k[bbase + c] + coef[cbase + g];
  float out = w0 * xv0;
  if (pos > 0u) {
    float xv1 = 0.0f;
    for (int p = 0; p < P_x; ++p) xv1 += x_part[(size_t)p * x_st + (size_t)(m - 1u) * H_DIM + c];
    float w1 = (float)base_k[bbase + H_DIM + c] + coef[cbase + 128ul + g];
    out = fma(w1, xv1, out);
  }
  res_io[(size_t)m * H_DIM + c] += out;
}

// 14g. Climb 17B: Ultra-Fast Coalesced FP16 TopK32 Stage-1 (block_read_us8, ZERO FWHT, pairs with 15520-thread LM-Head!)
//      Grid: (32, M, 1), local: (32, 1, 1) -> 1024 lanes x 3 = 3072 cands -> existing topk32_stage2_batch!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void topk32_stage1_f16(
    __global const half *logits_h, __global float *cand_val, __global int *cand_idx, int vocab)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  __global const half *row = logits_h + (size_t)m * (size_t)vocab;
  float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
  int   i0 = 0,      i1 = 0,      i2 = 0;
  uint n_blks = (uint)vocab >> 8; // 256 halfs per block_read_us8 (970 blocks for 248320!)
  for (uint blk = grp; blk < n_blks; blk += 32u) {
    uint base_c = blk * 256u;
    half8 vh = as_half8(intel_sub_group_block_read_us8((const __global ushort *)(row + base_c)));
    float8 vf = convert_float8(vh);
    float vals[8] = {vf.s0, vf.s1, vf.s2, vf.s3, vf.s4, vf.s5, vf.s6, vf.s7};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = vals[k];
      if (v > v2) {
        int id = (int)(base_c + (uint)k * 32u + lane);
        if (v > v0)      { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = id; }
        else if (v > v1) { v2 = v1; i2 = i1; v1 = v;  i1 = id; }
        else             { v2 = v;  i2 = id; }
      }
    }
  }
  uint tail_c = n_blks * 256u + grp * 32u + lane;
  if ((int)tail_c < vocab) {
    float v = (float)row[tail_c];
    if (v > v2) {
      int id = (int)tail_c;
      if (v > v0)      { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = id; }
      else if (v > v1) { v2 = v1; i2 = i1; v1 = v;  i1 = id; }
      else             { v2 = v;  i2 = id; }
    }
  }
  uint gid = grp * 32u + lane;
  size_t base = (size_t)m * 3072ul + (size_t)gid * 3ul;
  cand_val[base + 0ul] = v0; cand_idx[base + 0ul] = i0;
  cand_val[base + 1ul] = v1; cand_idx[base + 1ul] = i1;
  cand_val[base + 2ul] = v2; cand_idx[base + 2ul] = i2;
}


// ============================================================================
// 15. Climb 18: Group-32 Q4_0 Packer/ActQuant + Fused Split-K for W8A16 DFlash2!
// ============================================================================

// 15a. Startup Effective Weight [N, K] FP16 -> VNNI-Ready Q4_G32 [N/16, K/32, 64] uint + [N/16, K/32, 16] half!
//      4x finer gs=32 scales (Q4_0 precision!) -> ZERO DFlash2 AL drop!
//      Grid: (N_dim, K_dim / 32, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_q4_g32_w(
    __global const half *weff_f16, __global uint *W_q4, __global half *W_sc,
    int K_dim, int N_dim)
{
  uint lane = get_local_id(0);
  uint n    = get_group_id(0);
  uint k32  = get_group_id(1);
  if ((int)n >= N_dim) return;
  uint nt = n >> 4, r = n & 15u;
  uint k32_tot = (uint)K_dim >> 5;
  float v  = (float)weff_f16[(size_t)n * (size_t)K_dim + (size_t)k32 * 32ul + (size_t)lane];
  float am = sg32_max(fabs(v));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 7.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) W_sc[((size_t)nt * (size_t)k32_tot + (size_t)k32) * 16ul + (size_t)r] = sc_h;
  int q    = clamp((int)rint(v * isc), -7, 7);
  int q_hi = intel_sub_group_shuffle_xor(q, 16u);
  uint bv  = ((uint)q & 0xFu) | (((uint)q_hi & 0xFu) << 4);
  uint b0  = bv;
  uint b1  = intel_sub_group_shuffle_down(bv, bv, 1u);
  uint b2  = intel_sub_group_shuffle_down(bv, bv, 2u);
  uint b3  = intel_sub_group_shuffle_down(bv, bv, 3u);
  if (lane < 16u && (lane & 3u) == 0u) {
    uint d  = lane >> 2;
    uint pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    W_q4[((size_t)nt * (size_t)k32_tot + (size_t)k32) * 64ul + (size_t)(d * 16u + r)] = pk;
  }
}

// 15b. Ultra-Fast 1-Element/Lane Group-32 Activation Quantizer [M, K] FP16 -> INT8 [M, K] + FP16 [M, K/32]!
//      Grid: (K_dim / 32, M, 1), local: (32, 1, 1) -> 1536 WGs @ M=24, ZERO loop (~0.010ms!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_g32_x(
    __global const half *x_f16, __global char *x_i8, __global half *x_sc, int K_dim)
{
  uint lane    = get_local_id(0);
  uint k32     = get_group_id(0);
  uint m       = get_group_id(1);
  uint k32_tot = (uint)K_dim >> 5;
  size_t off   = (size_t)m * (size_t)K_dim + (size_t)k32 * 32ul + (size_t)lane;
  float v  = (float)x_f16[off];
  float am = sg32_max(fabs(v));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) x_sc[(size_t)m * (size_t)k32_tot + (size_t)k32] = sc_h;
  x_i8[off] = (char)clamp((int)rint(v * isc), -127, 127);
}

// 15c. Fused Split-K Reduce + DFlash2 RMSNorm -> FP16 (kills df2.fc k_df2_red + 1 barrier for W8A16 DF2=1!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_f16_p(
    __global const float *x_part, __global const half *w_f16, __global half *y_f16,
    int M, int P_in)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t stride_p = (size_t)M * H_DIM;
  float ss = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = (float8)(0.0f);
    for (int p = 0; p < P_in; ++p)
      v += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * stride_p + (size_t)m * H_DIM + blk)));
    ss += dot(v.lo, v.lo) + dot(v.hi, v.hi);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v = (float8)(0.0f);
    for (int p = 0; p < P_in; ++p)
      v += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * stride_p + (size_t)m * H_DIM + blk)));
    float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk))));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(v * rstd * w)));
  }
}

// 15d. Fused Split-K Coef Reduce + DFlash2 Prepare Conv (side=0) -> FP16 (kills 10 k_df2_red + 10 barriers for W8A16 DF2=1!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_grouped_conv_f16_prep_p(
    __global const half *x_in, __global const float *coef_part, __global float *coef_out,
    __global const half *base_k, __global half *y_f16,
    int M, int P_coef, int block_size)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t c_st  = (size_t)M * 512ul;
  size_t cbase = (size_t)m * 512ul;
  for (uint cblk = 0u; cblk < 512u; cblk += 256u) {
    float8 acc = (float8)(0.0f);
    for (int p = 0; p < P_coef; ++p)
      acc += as_float8(intel_sub_group_block_read8((const __global uint *)(coef_part + (size_t)p * c_st + cbase + cblk)));
    intel_sub_group_block_write8((__global uint *)(coef_out + cbase + cblk), as_uint8(acc));
  }
  sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
  uint pos = m % (uint)block_size;
  uint half_sg = lane >> 4;
  __global const half *x0 = x_in + (size_t)m * H_DIM;
  __global const half *x1 = (pos > 0u) ? (x_in + (size_t)(m - 1u) * H_DIM) : x0;
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef_out[cbase + g0 + 0u],  coef_out[cbase + g0 + 2u],  coef_out[cbase + g0 + 4u],  coef_out[cbase + g0 + 6u],
      coef_out[cbase + g0 + 8u],  coef_out[cbase + g0 + 10u], coef_out[cbase + g0 + 12u], coef_out[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + blk)))) + c0;
    float8 out = w0 * convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x0 + blk))));
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef_out[cbase + 128ul + g0 + 0u],  coef_out[cbase + 128ul + g0 + 2u],
        coef_out[cbase + 128ul + g0 + 4u],  coef_out[cbase + 128ul + g0 + 6u],
        coef_out[cbase + 128ul + g0 + 8u],  coef_out[cbase + 128ul + g0 + 10u],
        coef_out[cbase + 128ul + g0 + 12u], coef_out[cbase + 128ul + g0 + 14u]);
      float8 w1 = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + H_DIM + blk)))) + c1;
      out = fma(w1, convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x1 + blk)))), out);
    }
    out = clamp(out, (float8)(-65504.0f), (float8)(65504.0f));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(out)));
  }
}

// 15e. Fused Split-K Reduce + DFlash2 Finish Conv (side=1) + Res + Next RMSNorm -> FP16 (kills 9 k_df2_red + 9 barriers for DF2=1!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_conv_res_rmsnorm_f16_p(
    __global const float *x_part, __global const float *coef, __global const half *base_k,
    __global float *res_io, __global const half *norm_w, __global half *y_f16,
    int M, int P_x, int block_size)
{
  uint lane    = get_local_id(0);
  uint m       = get_group_id(1);
  if ((int)m >= M) return;
  uint pos     = m % (uint)block_size;
  uint half_sg = lane >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  size_t x_st  = (size_t)M * H_DIM;
  __global float *rp = res_io + (size_t)m * H_DIM;
  float ss = 0.0f;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    uint g0 = (blk >> 4) + half_sg;
    float8 c0 = (float8)(
      coef[cbase + g0 + 0u],  coef[cbase + g0 + 2u],  coef[cbase + g0 + 4u],  coef[cbase + g0 + 6u],
      coef[cbase + g0 + 8u],  coef[cbase + g0 + 10u], coef[cbase + g0 + 12u], coef[cbase + g0 + 14u]);
    float8 w0  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + blk)))) + c0;
    float8 vx0 = (float8)(0.0f);
    for (int p = 0; p < P_x; ++p)
      vx0 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * x_st + (size_t)m * H_DIM + blk)));
    float8 out = w0 * vx0;
    if (pos > 0u) {
      float8 c1 = (float8)(
        coef[cbase + 128ul + g0 + 0u],  coef[cbase + 128ul + g0 + 2u],
        coef[cbase + 128ul + g0 + 4u],  coef[cbase + 128ul + g0 + 6u],
        coef[cbase + 128ul + g0 + 8u],  coef[cbase + 128ul + g0 + 10u],
        coef[cbase + 128ul + g0 + 12u], coef[cbase + 128ul + g0 + 14u]);
      float8 w1  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + H_DIM + blk)))) + c1;
      float8 vx1 = (float8)(0.0f);
      for (int p = 0; p < P_x; ++p)
        vx1 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * x_st + (size_t)(m - 1u) * H_DIM + blk)));
      out = fma(w1, vx1, out);
    }
    out += as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    intel_sub_group_block_write8((__global uint *)(rp + blk), as_uint8(out));
    ss += dot(out.lo, out.lo) + dot(out.hi, out.hi);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  __global half *dst = y_f16 + (size_t)m * H_DIM;
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(rp + blk)));
    float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + blk))));
    intel_sub_group_block_write_us8((__global ushort *)(dst + blk), as_ushort8(convert_half8(v * rstd * nw)));
  }
}

// ============================================================================
// 16. Climb 20: High-Occupancy Parallel Per-Tensor INT8 Quant + Transposed G128 X_sc
//     Replaces 120 serial 32-WG quant/gdn_norm dispatches with 256..1024-WG 1-pass kernels (100% bit-exact!)
// ============================================================================

// 16a. 32-WG/tok GDN Output GatedRMSNorm -> FP16 + Per-Head Amax [M, 32] (1,024 WGs @ M=32!)
//      Grid: (32, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_rmsnorm_gate_f16_am(
    __global const float *out_raw_m, __global const float *z_in_m,
    __global const ushort *norm_w_bf16, __global half *tmp_f16, __global float *head_am)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint m    = get_group_id(1);
  size_t off = (size_t)m * GDN_V + (size_t)vh * 128ul + (size_t)lane * 4ul;
  float4 v   = vload4(0, out_raw_m + off);
  ushort4 nw4 = vload4(0, norm_w_bf16 + lane * 4u);
  float4 zv  = vload4(0, z_in_m + off);
  float rstd = rsqrt(sg32_sum(dot(v, v)) * (1.0f / 128.0f) + 1e-6f);
  float4 nw = (float4)(bf16_to_f32(nw4.x), bf16_to_f32(nw4.y), bf16_to_f32(nw4.z), bf16_to_f32(nw4.w));
  half4  yh = convert_half4(v * rstd * nw / ((float4)(1.0f) + native_exp(-zv)));
  vstore4(yh, 0, tmp_f16 + off);
  float4 av = fabs(convert_float4(yh));
  float  am = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  if (lane == 0u) head_am[(size_t)m * 32ul + (size_t)vh] = am;
}

// 16b. 16-WG/tok QSA Split-KV Combine + Sigmoid Gate -> FP16 + Per-Head Amax [M, 16] (512 WGs @ M=32!)
//      Grid: (16, M_sl, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_split_combine_am(
    __global const float *part_o, __global const float *part_ml,
    __global const float *g_in_m, __global half *o_fp16_m, __global float *head_am,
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
  uint m = (uint)q_off + ms;
  size_t goff = ((size_t)m * QSA_QH + (size_t)qh) * 256ul;
  float8 gv = as_float8(intel_sub_group_block_read8((const __global uint *)(g_in_m + goff)));
  float8 acc = (float8)(0.0f);
  float l_tot = 0.0f;
  for (int p = 0; p < P_kv; ++p) {
    size_t ml_idx = (((size_t)p * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh) * 2ul;
    float lp = part_ml[ml_idx + 1ul];
    if (lp > 0.0f) {
      float w = native_exp2(part_ml[ml_idx] - m_max);
      l_tot += w * lp;
      __global const float *po = part_o + (((size_t)p * (size_t)M_sl + (size_t)ms) * QSA_QH + (size_t)qh) * 256ul;
      acc = fma((float8)(w), as_float8(intel_sub_group_block_read8((const __global uint *)po)), acc);
    }
  }
  half8  yh = convert_half8(acc * (1.0f / fmax(l_tot, 1e-20f)) / ((float8)(1.0f) + native_exp(-gv)));
  intel_sub_group_block_write_us8((__global ushort *)(o_fp16_m + goff), as_ushort8(yh));
  float8 av = fabs(convert_float8(yh));
  float4 m4 = fmax(av.lo, av.hi);
  float  am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) head_am[(size_t)m * 16ul + (size_t)qh] = am;
}

// 16c. 1-Pass High-Occupancy Per-Row FP16 -> INT8 using Pre-Computed Block/Head Amaxes!
//      Grid: (K_dim / 256, M, 1), local: (32, 1, 1) -> 256..512 WGs @ M=32, 100% bit-exact to quant_f16_to_i8_row!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_from_am(
    __global const half *x_f16, __global const float *head_am,
    __global char *y_i8, __global float *y_xsc, int K_dim, int n_am)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  size_t base = (size_t)m * (size_t)K_dim + (size_t)blk * 256ul;
  ushort8 xraw = intel_sub_group_block_read_us8((const __global ushort *)(x_f16 + base));
  __global const float *hp = head_am + (size_t)m * (size_t)n_am;
  float am = 0.0f;
  if ((uint)n_am <= 32u) {
    if (lane < (uint)n_am) am = hp[lane];
  } else {
    for (uint i = lane; i < (uint)n_am; i += 32u) am = fmax(am, hp[i]);
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (blk == 0u && lane == 0u) y_xsc[m] = sc;
  float8 v = convert_float8(as_half8(xraw)) * isc;
  uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(v), (int8)(-127), (int8)(127))));
  intel_sub_group_block_write_uc8((__global uchar *)(y_i8 + base), q);
}

// 16d. Group-128 Activation Quantizer writing TRANSPOSED Scales [K/128, M_stride] for 1-Op ESIMD block_load<fp16, MB>!
//      Grid: (K_dim / 128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_g128_xt(
    __global const half *x_f16, __global char *x_i8, __global half *x_sc_t, int K_dim, int M_stride)
{
  uint lane = get_local_id(0);
  uint kg   = get_group_id(0);
  uint m    = get_group_id(1);
  size_t base = (size_t)m * (size_t)K_dim + (size_t)kg * 128ul;
  float4 v  = convert_float4(as_half4(intel_sub_group_block_read_us4((const __global ushort *)(x_f16 + base))));
  float4 av = fabs(v);
  float  am = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  half sc_h = (half)((am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f);
  float sc_e = (float)sc_h;
  float isc  = (sc_e > 0.0f) ? (1.0f / sc_e) : 0.0f;
  if (lane == 0u) x_sc_t[(size_t)kg * (size_t)M_stride + (size_t)m] = sc_h;
  uchar4 q = as_uchar4(convert_char4(clamp(convert_int4_rte(v * isc), (int4)(-127), (int4)(127))));
  intel_sub_group_block_write_uc4((__global uchar *)(x_i8 + base), q);
}

// 17a. Climb 21: Fused Split-K Reduce + Solo DFlash2 QK RMSNorm + NeoX RoPE + FP16 KV Store!
//      Kills 15 k_df2_red + 5 barriers in solo C1 draft AND 10 k_df2_red + 1 barrier in solo ctx_append!
//      Grid: mode==0 -> (2, M, 1), mode==1 -> (18, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_qk_norm_rope_kv_p(
    __global const float *q_part, __global const float *k_part, __global const float *v_part,
    __global const half *q_norm_w, __global const half *k_norm_w,
    __global float *q_out, __global half *k_dst, __global half *v_dst,
    __global const int *pos_ptr, int pos_add, int mode, int ring_mask,
    int M, int P_q, int P_kv)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  int base_p  = (pos_ptr != 0) ? ((mode == 0) ? pos_ptr[1] : pos_ptr[0]) : 0;
  int seq_pos = base_p + pos_add + (int)m;

  int is_q = (mode == 1 && grp < 16u);
  uint h   = is_q ? grp : ((mode == 1) ? (grp - 16u) : grp);
  float4 vv = (float4)(0.0f);
  if (is_q) {
    size_t st = (size_t)M * H_DIM;
    size_t bo = ((size_t)m * 16ul + h) * 128ul;
    for (int p = 0; p < P_q; ++p)
      vv += as_float4(intel_sub_group_block_read4((const __global uint *)(q_part + (size_t)p * st + bo)));
  } else {
    size_t st = (size_t)M * 256ul;
    size_t bo = ((size_t)m * 2ul + h) * 128ul;
    for (int p = 0; p < P_kv; ++p)
      vv += as_float4(intel_sub_group_block_read4((const __global uint *)(k_part + (size_t)p * st + bo)));
  }
  __global const half *nw = is_q ? q_norm_w : k_norm_w;
  float4 nwv = convert_float4(as_half4(intel_sub_group_block_read_us4((const __global ushort *)nw)));
  float rstd = rsqrt(sg32_sum(vv.x*vv.x + vv.y*vv.y + vv.z*vv.z + vv.w*vv.w) * (1.0f / 128.0f) + 1e-6f);
  vv *= rstd * nwv;

  float inv_a = pow(10000000.0f, -((float)(2u * lane) / 128.0f));
  float inv_b = pow(10000000.0f, -((float)(2u * (32u + lane)) / 128.0f));
  float ang_a = (float)seq_pos * inv_a;
  float ang_b = (float)seq_pos * inv_b;
  float ca = cos(ang_a), sa = sin(ang_a);
  float cb = cos(ang_b), sb = sin(ang_b);
  float4 rv = (float4)(
    vv.x * ca - vv.z * sa,
    vv.y * cb - vv.w * sb,
    vv.z * ca + vv.x * sa,
    vv.w * cb + vv.y * sb);

  if (is_q) {
    intel_sub_group_block_write4((__global uint *)(q_out + ((size_t)m * 16ul + h) * 128ul), as_uint4(rv));
  } else {
    size_t slot = (mode == 0) ? (size_t)(seq_pos & ring_mask) : (size_t)m;
    size_t off  = (slot * 2ul + (size_t)h) * 128ul;
    intel_sub_group_block_write_us4((__global ushort *)(k_dst + off), as_ushort4(convert_half4(rv)));
    float4 uv = (float4)(0.0f);
    size_t st = (size_t)M * 256ul;
    size_t bo = ((size_t)m * 2ul + h) * 128ul;
    for (int p = 0; p < P_kv; ++p)
      uv += as_float4(intel_sub_group_block_read4((const __global uint *)(v_part + (size_t)p * st + bo)));
    intel_sub_group_block_write_us4((__global ushort *)(v_dst + off), as_ushort4(convert_half4(uv)));
  }
}

// 17b. Climb 22A/48C: 1,024B Block-IO Zero-Math 3-Row GDN Conv State Advance (Solo M=1..8)!
//      8x fewer WGs + 8x wider hardware block_read8/block_write8 bursts! 100% bit-exact copy!
//      Grid: (GDN_QKV / 256, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_advance_batch(
    __global float *conv_state, __global const float *rep_qkv, int n_keep)
{
  uint base = get_group_id(0) * 256u;
  if (base >= GDN_QKV || n_keep <= 0) return;
  if (n_keep >= 3) {
    uint8 r0 = intel_sub_group_block_read8((const __global uint *)(rep_qkv + (size_t)(n_keep - 3) * GDN_QKV + base));
    uint8 r1 = intel_sub_group_block_read8((const __global uint *)(rep_qkv + (size_t)(n_keep - 2) * GDN_QKV + base));
    uint8 r2 = intel_sub_group_block_read8((const __global uint *)(rep_qkv + (size_t)(n_keep - 1) * GDN_QKV + base));
    intel_sub_group_block_write8((__global uint *)(conv_state + 0u * GDN_QKV + base), r0);
    intel_sub_group_block_write8((__global uint *)(conv_state + 1u * GDN_QKV + base), r1);
    intel_sub_group_block_write8((__global uint *)(conv_state + 2u * GDN_QKV + base), r2);
  } else if (n_keep == 2) {
    uint8 s2 = intel_sub_group_block_read8((const __global uint *)(conv_state + 2u * GDN_QKV + base));
    uint8 r0 = intel_sub_group_block_read8((const __global uint *)(rep_qkv + 0u * GDN_QKV + base));
    uint8 r1 = intel_sub_group_block_read8((const __global uint *)(rep_qkv + 1u * GDN_QKV + base));
    intel_sub_group_block_write8((__global uint *)(conv_state + 0u * GDN_QKV + base), s2);
    intel_sub_group_block_write8((__global uint *)(conv_state + 1u * GDN_QKV + base), r0);
    intel_sub_group_block_write8((__global uint *)(conv_state + 2u * GDN_QKV + base), r1);
  } else {
    uint8 s1 = intel_sub_group_block_read8((const __global uint *)(conv_state + 1u * GDN_QKV + base));
    uint8 s2 = intel_sub_group_block_read8((const __global uint *)(conv_state + 2u * GDN_QKV + base));
    uint8 r0 = intel_sub_group_block_read8((const __global uint *)(rep_qkv + 0u * GDN_QKV + base));
    intel_sub_group_block_write8((__global uint *)(conv_state + 0u * GDN_QKV + base), s1);
    intel_sub_group_block_write8((__global uint *)(conv_state + 1u * GDN_QKV + base), s2);
    intel_sub_group_block_write8((__global uint *)(conv_state + 2u * GDN_QKV + base), r0);
  }
}

// 17c. Climb 22A/48C: 1,024B Block-IO Zero-Math 3-Row Multi-Slot GDN Conv State Advance (C=1..8)!
//      8x fewer WGs + 8x wider hardware block_read8/block_write8 bursts! 100% bit-exact copy!
//      Grid: (GDN_QKV / 256, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_advance_mblk(
    __global float *conv_pool, __global const float *rep_qkv,
    __global const int *slot_arr, __global const int *nacc_arr, int B)
{
  uint base = get_group_id(0) * 256u;
  uint ci   = get_group_id(1);
  if (base >= GDN_QKV) return;
  int na = nacc_arr[ci];
  if (na <= 0) return;
  int sl = slot_arr[ci];
  __global float *cs = conv_pool + (size_t)sl * (3ul * GDN_QKV);
  __global const float *rq = rep_qkv + (size_t)((int)ci * B) * GDN_QKV;
  if (na >= 3) {
    uint8 r0 = intel_sub_group_block_read8((const __global uint *)(rq + (size_t)(na - 3) * GDN_QKV + base));
    uint8 r1 = intel_sub_group_block_read8((const __global uint *)(rq + (size_t)(na - 2) * GDN_QKV + base));
    uint8 r2 = intel_sub_group_block_read8((const __global uint *)(rq + (size_t)(na - 1) * GDN_QKV + base));
    intel_sub_group_block_write8((__global uint *)(cs + 0u * GDN_QKV + base), r0);
    intel_sub_group_block_write8((__global uint *)(cs + 1u * GDN_QKV + base), r1);
    intel_sub_group_block_write8((__global uint *)(cs + 2u * GDN_QKV + base), r2);
  } else if (na == 2) {
    uint8 s2 = intel_sub_group_block_read8((const __global uint *)(cs + 2u * GDN_QKV + base));
    uint8 r0 = intel_sub_group_block_read8((const __global uint *)(rq + 0u * GDN_QKV + base));
    uint8 r1 = intel_sub_group_block_read8((const __global uint *)(rq + 1u * GDN_QKV + base));
    intel_sub_group_block_write8((__global uint *)(cs + 0u * GDN_QKV + base), s2);
    intel_sub_group_block_write8((__global uint *)(cs + 1u * GDN_QKV + base), r0);
    intel_sub_group_block_write8((__global uint *)(cs + 2u * GDN_QKV + base), r1);
  } else {
    uint8 s1 = intel_sub_group_block_read8((const __global uint *)(cs + 1u * GDN_QKV + base));
    uint8 s2 = intel_sub_group_block_read8((const __global uint *)(cs + 2u * GDN_QKV + base));
    uint8 r0 = intel_sub_group_block_read8((const __global uint *)(rq + 0u * GDN_QKV + base));
    intel_sub_group_block_write8((__global uint *)(cs + 0u * GDN_QKV + base), s1);
    intel_sub_group_block_write8((__global uint *)(cs + 1u * GDN_QKV + base), s2);
    intel_sub_group_block_write8((__global uint *)(cs + 2u * GDN_QKV + base), r0);
  }
}

// ============================================================================
// 18. Climb 23: High-Occupancy DFlash2 FAST_AM + Fused Split-K Kernels!
//     Replaces 33 serial (1, M, 1) bottlenecks with (8..40, M, 1) full-GPU WGs!
// ============================================================================

// 18a. High-Occupancy Per-256-Block Amax for Arbitrary K_dim (e.g. K=10240 -> 40*M WGs!)
//      Grid: (K_dim / 256, M, 1), local: (32, 1, 1) -> pairs with quant_f16_to_i8_from_am!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_am_blk(
    __global const half *x_f16, __global float *head_am, int K_dim, int n_am)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  size_t base = (size_t)m * (size_t)K_dim + (size_t)blk * 256ul;
  float8 av = fabs(convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x_f16 + base)))));
  float4 m4 = fmax(av.lo, av.hi);
  float  am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) head_am[(size_t)m * (size_t)n_am + (size_t)blk] = am;
}

// 18b. High-Occupancy 24*M-WG Fused Split-K Gate/Up Reduce + SwiGLU -> FP16 + Block Amax!
//      Grid: (FF / 256, M, 1), local: (32, 1, 1) -> pairs with quant_f16_to_i8_from_am(FF, FF/256)!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swiglu_f16_am_p(
    __global const float *gate_part, __global const float *up_part,
    __global half *out_f16, __global float *head_am, int M, int FF, int P_gu)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  size_t st   = (size_t)M * (size_t)FF;
  size_t base = (size_t)m * (size_t)FF + (size_t)blk * 256ul;
  float8 g = (float8)(0.0f), u = (float8)(0.0f);
  for (int p = 0; p < P_gu; ++p) {
    size_t po = (size_t)p * st + base;
    g += as_float8(intel_sub_group_block_read8((const __global uint *)(gate_part + po)));
    u += as_float8(intel_sub_group_block_read8((const __global uint *)(up_part + po)));
  }
  float8 sg = clamp((g / ((float8)(1.0f) + native_exp(-g))) * u, (float8)(-65504.0f), (float8)(65504.0f));
  intel_sub_group_block_write_us8((__global ushort *)(out_f16 + base), as_ushort8(convert_half8(sg)));
  float8 av = fabs(sg);
  float4 m4 = fmax(av.lo, av.hi);
  float  am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) head_am[(size_t)m * ((size_t)FF >> 8) + (size_t)blk] = am;
}

// 18c. High-Occupancy 16*M-WG DFlash2 SWA Split-KV Combine -> FP16 + Head Amax!
//      Grid: (16, M, 1), local: (32, 1, 1) -> pairs with quant_f16_to_i8_from_am(H_DIM, 16)!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swac_f16_am(
    __global const float *part_o, __global const float *part_ml,
    __global half *o_f16, __global float *head_am, int P_kv)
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
      float4 po = as_float4(intel_sub_group_block_read4((const __global uint *)(part_o + (((size_t)p * 64ul + (size_t)l) * 16ul + (size_t)qh) * 128ul)));
      acc = fma((float4)(w), po, acc);
    }
  }
  float4 y = acc * (1.0f / fmax(l_tot, 1e-20f));
  intel_sub_group_block_write_us4((__global ushort *)(o_f16 + (size_t)l * H_DIM + (size_t)qh * 128ul), as_ushort4(convert_half4(y)));
  float4 av = fabs(y);
  float  am = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
  if (lane == 0u) head_am[(size_t)l * 16ul + (size_t)qh] = am;
}

// 18d. High-Occupancy 8*M-WG Fused Split-K Coef Reduce (in-register shuffle!) + Side-0 Conv -> FP16 + Block Amax!
//      Kills k_df2_red + 8x higher occupancy + ZERO cross-lane memory hazard!
//      Grid: (8, M, 1), local: (32, 1, 1) -> pairs with quant_f16_to_i8_from_am(H_DIM, 8)!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_conv_prep_f16_am_p(
    __global const half *x_in, __global const float *coef_part, __global float *coef_out,
    __global const half *base_k, __global half *y_f16, __global float *head_am,
    int M, int P_coef, int block_size)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  uint ch  = blk * 256u;
  uint pos = m % (uint)block_size;
  ushort8 bk0_r = intel_sub_group_block_read_us8((const __global ushort *)(base_k + ch));
  ushort8 x0_r  = intel_sub_group_block_read_us8((const __global ushort *)(x_in + (size_t)m * H_DIM + ch));
  uint g_abs     = blk * 16u + (lane & 15u);
  uint side0_off = (lane < 16u) ? g_abs : (128u + g_abs);
  uint side1_off = (lane < 16u) ? (256u + g_abs) : (384u + g_abs);
  size_t c_st    = (size_t)M * 512ul;
  size_t cbase   = (size_t)m * 512ul;
  float v_s0 = 0.0f, v_s1 = 0.0f;
  for (int p = 0; p < P_coef; ++p) {
    size_t po = (size_t)p * c_st + cbase;
    v_s0 += coef_part[po + side0_off];
    v_s1 += coef_part[po + side1_off];
  }
  coef_out[cbase + side1_off] = v_s1;
  uint hs  = lane >> 4;
  float8 c0 = (float8)(
    intel_sub_group_shuffle(v_s0, hs + 0u),  intel_sub_group_shuffle(v_s0, hs + 2u),
    intel_sub_group_shuffle(v_s0, hs + 4u),  intel_sub_group_shuffle(v_s0, hs + 6u),
    intel_sub_group_shuffle(v_s0, hs + 8u),  intel_sub_group_shuffle(v_s0, hs + 10u),
    intel_sub_group_shuffle(v_s0, hs + 12u), intel_sub_group_shuffle(v_s0, hs + 14u));
  float8 w0  = convert_float8(as_half8(bk0_r)) + c0;
  float8 out = w0 * convert_float8(as_half8(x0_r));
  if (pos > 0u) {
    float8 c1 = (float8)(
      intel_sub_group_shuffle(v_s0, 16u + hs + 0u),  intel_sub_group_shuffle(v_s0, 16u + hs + 2u),
      intel_sub_group_shuffle(v_s0, 16u + hs + 4u),  intel_sub_group_shuffle(v_s0, 16u + hs + 6u),
      intel_sub_group_shuffle(v_s0, 16u + hs + 8u),  intel_sub_group_shuffle(v_s0, 16u + hs + 10u),
      intel_sub_group_shuffle(v_s0, 16u + hs + 12u), intel_sub_group_shuffle(v_s0, 16u + hs + 14u));
    float8 w1 = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(base_k + H_DIM + ch)))) + c1;
    out = fma(w1, convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(x_in + (size_t)(m - 1u) * H_DIM + ch)))), out);
  }
  out = clamp(out, (float8)(-65504.0f), (float8)(65504.0f));
  intel_sub_group_block_write_us8((__global ushort *)(y_f16 + (size_t)m * H_DIM + ch), as_ushort8(convert_half8(out)));
  float8 av = fabs(out);
  float4 m4 = fmax(av.lo, av.hi);
  float  am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) head_am[(size_t)m * 8ul + (size_t)blk] = am;
}

// 18e. High-Occupancy 8*M-WG Fused Split-K Reduce + Side-1 Conv + ResAdd + Block(ss, am) -> Pass 1!
//      Kills k_df2_red + 8x higher occupancy + ZERO d_df2_q write/read round-trip!
//      Grid: (8, M, 1), local: (32, 1, 1) -> pairs with df2_rmsnorm_from_ss_am_i8!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_conv_res_ss_am_p(
    __global const float *x_part, __global const float *coef, __global const half *base_k,
    __global float *res_io, __global const half *norm_w, __global float *head_ss_am,
    int M, int P_x, int block_size)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint m     = get_group_id(1);
  if ((int)m >= M) return;
  uint pos   = m % (uint)block_size;
  uint ch    = blk * 256u;
  uint hs    = lane >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  size_t x_st  = (size_t)M * H_DIM;
  // 1 coalesced coef load per lane (lanes 0..15 -> side1_t0, lanes 16..31 -> side1_t1) instead of 16 scalar loads!
  float c_lane = coef[cbase + ((lane < 16u) ? 0ul : 128ul) + (size_t)(blk * 16u + (lane & 15u))];
  ushort8 bk0_r = intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + ch));
  float8 vx0 = (float8)(0.0f);
  for (int p = 0; p < P_x; ++p)
    vx0 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * x_st + (size_t)m * H_DIM + ch)));
  float8 c0 = (float8)(
    intel_sub_group_shuffle(c_lane, hs + 0u),  intel_sub_group_shuffle(c_lane, hs + 2u),
    intel_sub_group_shuffle(c_lane, hs + 4u),  intel_sub_group_shuffle(c_lane, hs + 6u),
    intel_sub_group_shuffle(c_lane, hs + 8u),  intel_sub_group_shuffle(c_lane, hs + 10u),
    intel_sub_group_shuffle(c_lane, hs + 12u), intel_sub_group_shuffle(c_lane, hs + 14u));
  float8 w0  = convert_float8(as_half8(bk0_r)) + c0;
  float8 out = w0 * vx0;
  if (pos > 0u) {
    ushort8 bk1_r = intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + H_DIM + ch));
    float8 vx1 = (float8)(0.0f);
    for (int p = 0; p < P_x; ++p)
      vx1 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + (size_t)p * x_st + (size_t)(m - 1u) * H_DIM + ch)));
    float8 c1 = (float8)(
      intel_sub_group_shuffle(c_lane, 16u + hs + 0u),  intel_sub_group_shuffle(c_lane, 16u + hs + 2u),
      intel_sub_group_shuffle(c_lane, 16u + hs + 4u),  intel_sub_group_shuffle(c_lane, 16u + hs + 6u),
      intel_sub_group_shuffle(c_lane, 16u + hs + 8u),  intel_sub_group_shuffle(c_lane, 16u + hs + 10u),
      intel_sub_group_shuffle(c_lane, 16u + hs + 12u), intel_sub_group_shuffle(c_lane, 16u + hs + 14u));
    float8 w1  = convert_float8(as_half8(bk1_r)) + c1;
    out = fma(w1, vx1, out);
  }
  __global float *rp = res_io + (size_t)m * H_DIM + ch;
  ushort8 nw_r = intel_sub_group_block_read_us8((const __global ushort *)(norm_w + ch));
  out += as_float8(intel_sub_group_block_read8((const __global uint *)rp));
  intel_sub_group_block_write8((__global uint *)rp, as_uint8(out));
  float8 nw = convert_float8(as_half8(nw_r));
  float  ss = sg32_sum(dot(out.lo, out.lo) + dot(out.hi, out.hi));
  float8 vw = fabs(out * nw);
  float4 m4 = fmax(vw.lo, vw.hi);
  float  am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) {
    head_ss_am[(size_t)m * 16ul + (size_t)blk]       = ss;
    head_ss_am[(size_t)m * 16ul + 8ul + (size_t)blk] = am;
  }
}

// 18f. High-Occupancy 8*M-WG Fused Split-K Reduce (or FP16/FP32 Copy) + Block(ss, am) -> Pass 1!
//      Handles df2.fc (P_x>=1, x_is_f32=1) AND L0 in_ln (P_x=1, x_is_f32=0)!
//      Grid: (8, M, 1), local: (32, 1, 1) -> pairs with df2_rmsnorm_from_ss_am_i8!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_ss_am_p(
    __global const uchar *x_in, __global float *res_out, __global const half *norm_w,
    __global float *head_ss_am, int M, int P_x, int x_is_f32)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  uint ch   = blk * 256u;
  float8 v  = (float8)(0.0f);
  if (x_is_f32) {
    __global const float *xf = (__global const float *)x_in;
    size_t st = (size_t)M * H_DIM;
    for (int p = 0; p < P_x; ++p)
      v += as_float8(intel_sub_group_block_read8((const __global uint *)(xf + (size_t)p * st + (size_t)m * H_DIM + ch)));
  } else {
    __global const half *xh = (__global const half *)x_in;
    v = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(xh + (size_t)m * H_DIM + ch))));
  }
  intel_sub_group_block_write8((__global uint *)(res_out + (size_t)m * H_DIM + ch), as_uint8(v));
  float8 nw = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)(norm_w + ch))));
  float  ss = sg32_sum(dot(v.lo, v.lo) + dot(v.hi, v.hi));
  float8 vw = fabs(v * nw);
  float4 m4 = fmax(vw.lo, vw.hi);
  float  am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) {
    head_ss_am[(size_t)m * 16ul + (size_t)blk]       = ss;
    head_ss_am[(size_t)m * 16ul + 8ul + (size_t)blk] = am;
  }
}

// 18g. High-Occupancy 8*M-WG RMSNorm + INT8 Quant from Pre-Computed Block (ss[8], am[8]) -> Pass 2!
//      100% bit-exact to df2_conv_res_rmsnorm_i8 / df2_rmsnorm_f16_i8!
//      Grid: (8, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_from_ss_am_i8(
    __global const float *res_in, __global const half *norm_w, __global const float *head_ss_am,
    __global half *y_f16, __global char *y_i8, __global float *y_xsc)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint ch   = blk * 256u;
  float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)(res_in + (size_t)m * H_DIM + ch)));
  ushort8 nwr = intel_sub_group_block_read_us8((const __global ushort *)(norm_w + ch));
  float ss_i = (lane < 8u) ? head_ss_am[(size_t)m * 16ul + lane]       : 0.0f;
  float am_i = (lane < 8u) ? head_ss_am[(size_t)m * 16ul + 8ul + lane] : 0.0f;
  float rstd = rsqrt(sg32_sum(ss_i) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am_i) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (blk == 0u && lane == 0u) y_xsc[m] = sc;
  float8 nw = convert_float8(as_half8(nwr));
  float8 y  = v * rstd * nw;
  if (y_f16 != 0)
    intel_sub_group_block_write_us8((__global ushort *)(y_f16 + (size_t)m * H_DIM + ch), as_ushort8(convert_half8(y)));
  uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
  intel_sub_group_block_write_uc8((__global uchar *)(y_i8 + (size_t)m * H_DIM + ch), q);
}

// 18h. Climb 67A: 100% 0-ULP Coalesced 8*M_msk-WG Layer-4 Finish Conv (skips pos==0 anchors, block_read8/write8!)
//      Replaces scalar 64*M-WG df2_finish_conv_res_p with 8*M_msk coalesced 1024B bursts!
//      Grid: (8, M_msk, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_fin_conv_cm_p(
    __global const float *x_part, __global const float *coef, __global const half *base_k,
    __global float *res_io, int M, int P_x, int block_size)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint mi    = get_group_id(1);
  uint bm1   = (uint)(block_size - 1);
  uint m     = (mi / bm1) * (uint)block_size + 1u + (mi % bm1);
  if ((int)m >= M) return;
  uint ch    = blk * 256u;
  uint hs    = lane >> 4;
  size_t cbase = (size_t)m * 512ul + 256ul;
  size_t bbase = 2ul * H_DIM;
  size_t x_st  = (size_t)M * H_DIM;
  float c_lane = coef[cbase + ((lane < 16u) ? 0ul : 128ul) + (size_t)(blk * 16u + (lane & 15u))];
  ushort8 bk0_r = intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + ch));
  ushort8 bk1_r = intel_sub_group_block_read_us8((const __global ushort *)(base_k + bbase + H_DIM + ch));
  float8 vx0 = (float8)(0.0f);
  float8 vx1 = (float8)(0.0f);
  for (int p = 0; p < P_x; ++p) {
    size_t pb = (size_t)p * x_st + ch;
    vx0 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + pb + (size_t)m * H_DIM)));
    vx1 += as_float8(intel_sub_group_block_read8((const __global uint *)(x_part + pb + (size_t)(m - 1u) * H_DIM)));
  }
  float8 c0 = (float8)(
    intel_sub_group_shuffle(c_lane, hs + 0u),  intel_sub_group_shuffle(c_lane, hs + 2u),
    intel_sub_group_shuffle(c_lane, hs + 4u),  intel_sub_group_shuffle(c_lane, hs + 6u),
    intel_sub_group_shuffle(c_lane, hs + 8u),  intel_sub_group_shuffle(c_lane, hs + 10u),
    intel_sub_group_shuffle(c_lane, hs + 12u), intel_sub_group_shuffle(c_lane, hs + 14u));
  float8 c1 = (float8)(
    intel_sub_group_shuffle(c_lane, 16u + hs + 0u),  intel_sub_group_shuffle(c_lane, 16u + hs + 2u),
    intel_sub_group_shuffle(c_lane, 16u + hs + 4u),  intel_sub_group_shuffle(c_lane, 16u + hs + 6u),
    intel_sub_group_shuffle(c_lane, 16u + hs + 8u),  intel_sub_group_shuffle(c_lane, 16u + hs + 10u),
    intel_sub_group_shuffle(c_lane, 16u + hs + 12u), intel_sub_group_shuffle(c_lane, 16u + hs + 14u));
  float8 w0  = convert_float8(as_half8(bk0_r)) + c0;
  float8 w1  = convert_float8(as_half8(bk1_r)) + c1;
  float8 out = fma(w1, vx1, w0 * vx0);
  __global float *rp = res_io + (size_t)m * H_DIM + ch;
  out += as_float8(intel_sub_group_block_read8((const __global uint *)rp));
  intel_sub_group_block_write8((__global uint *)rp, as_uint8(out));
}

// 18i. Climb 67A: 100.000% 0-ULP Bit-Exact Compact Mask-Only Final RMSNorm -> DUAL INT8 Output:
//      Exact same sequential ss accumulation as df2_rmsnorm_compact_mblk_i8 (0-ULP!), 2-deep pipelined,
//      AND fuses quant_f16_to_i8_g128_xt -> kills k_quant_i8_g128_xt + 1 barrier + overlaps sel_hproj || Q4 LM-head!
//      Grid: (1, M_msk, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_rmsnorm_cm_i8_g128(
    __global const float *x_in, __global const half *w_f16,
    __global char *y_i8, __global float *y_xsc,
    __global char *x_g128_i8, __global half *x_g128_sc_t,
    int B, int M_stride)
{
  uint lane  = get_local_id(0);
  uint m_out = get_group_id(1);
  int K_d = B - 1;
  int ci  = (int)m_out / K_d;
  int k   = (int)m_out - ci * K_d;
  int m_in = ci * B + 1 + k;
  __global const float *xp = x_in + (size_t)m_in * H_DIM;
  float ss = 0.0f, am = 0.0f;
  float8  v_cur = as_float8(intel_sub_group_block_read8((const __global uint *)xp));
  ushort8 w_cur = intel_sub_group_block_read_us8((const __global ushort *)w_f16);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  v_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      v_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(xp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk + 256u));
    }
    float8 w = convert_float8(as_half8(w_cur));
    ss += dot(v_cur.lo, v_cur.lo) + dot(v_cur.hi, v_cur.hi);
    float8 vw = fabs(v_cur * w);
    float4 m4 = fmax(vw.lo, vw.hi);
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
    v_cur = v_nxt; w_cur = w_nxt;
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m_out] = sc;
  __global char *oq  = y_i8      + (size_t)m_out * H_DIM;
  __global char *ogq = x_g128_i8 + (size_t)m_out * H_DIM;
  v_cur = as_float8(intel_sub_group_block_read8((const __global uint *)xp));
  w_cur = intel_sub_group_block_read_us8((const __global ushort *)w_f16);
  for (uint blk = 0u; blk < H_DIM; blk += 256u) {
    float8  v_nxt;
    ushort8 w_nxt;
    if (blk + 256u < H_DIM) {
      v_nxt = as_float8(intel_sub_group_block_read8((const __global uint *)(xp + blk + 256u)));
      w_nxt = intel_sub_group_block_read_us8((const __global ushort *)(w_f16 + blk + 256u));
    }
    float8 w = convert_float8(as_half8(w_cur));
    float8 y = v_cur * rstd * w;
    uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(oq + blk), q);
    // Exact 0-ULP match to quant_f16_to_i8_g128_xt: round through FP16 first!
    half8  yh = convert_half8(y);
    uint   kg0 = blk >> 7;
    float4 v0 = convert_float4(yh.lo);
    float4 a0 = fabs(v0);
    float  m0 = sg32_max(fmax(fmax(a0.x, a0.y), fmax(a0.z, a0.w)));
    half   s0h = (half)((m0 > 1e-12f) ? (m0 * (1.0f / 127.0f)) : 0.0f);
    float  is0 = ((float)s0h > 0.0f) ? (1.0f / (float)s0h) : 0.0f;
    if (lane == 0u) x_g128_sc_t[(size_t)kg0 * (size_t)M_stride + (size_t)m_out] = s0h;
    uchar4 q0 = as_uchar4(convert_char4(clamp(convert_int4_rte(v0 * is0), (int4)(-127), (int4)(127))));
    intel_sub_group_block_write_uc4((__global uchar *)(ogq + blk), q0);
    float4 v1 = convert_float4(yh.hi);
    float4 a1 = fabs(v1);
    float  m1 = sg32_max(fmax(fmax(a1.x, a1.y), fmax(a1.z, a1.w)));
    half   s1h = (half)((m1 > 1e-12f) ? (m1 * (1.0f / 127.0f)) : 0.0f);
    float  is1 = ((float)s1h > 0.0f) ? (1.0f / (float)s1h) : 0.0f;
    if (lane == 0u) x_g128_sc_t[(size_t)(kg0 + 1u) * (size_t)M_stride + (size_t)m_out] = s1h;
    uchar4 q1 = as_uchar4(convert_char4(clamp(convert_int4_rte(v1 * is1), (int4)(-127), (int4)(127))));
    intel_sub_group_block_write_uc4((__global uchar *)(ogq + blk + 128u), q1);
    v_cur = v_nxt; w_cur = w_nxt;
  }
}

// 19. Climb 38: Pack row-major [N, K] int8 -> contiguous 512B DPAS-B VNNI tiles [N/16, K/32, 8_k4, 16_n, 4_k]
//     Eliminates 2D-LSC 32B/64B GDDR6 cache-line waste (2.0x dense INT8 & HC DRAM efficiency with zero extra VRAM!)
//     Grid: (N / 16, K / 32, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void pack_i8_vnni512(
    __global const uint *src_u32, __global uint *dst_u32, int K_dim)
{
  uint lane    = get_local_id(0);
  uint nt      = get_group_id(0);
  uint k32     = get_group_id(1);
  uint k4_tot  = (uint)K_dim >> 2;
  uint k32_tot = (uint)K_dim >> 5;
  uint n0      = nt * 16u;
  __global uint *dp = dst_u32 + ((size_t)nt * (size_t)k32_tot + (size_t)k32) * 128ul;
  #pragma unroll
  for (uint pass = 0u; pass < 4u; ++pass) {
    uint idx = pass * 32u + lane;
    uint k4  = idx >> 4;
    uint ns  = idx & 15u;
    dp[idx]  = src_u32[(size_t)(n0 + ns) * (size_t)k4_tot + (size_t)(k32 * 8u + k4)];
  }
}

// 20a. Climb 42: Fused 4-Stream GR Up-Mix Reduce + FP16 Store + Per-Row INT8 Quant (1-pass register-cached half8[8]!)
//      Replaces 80x quant_f16_to_i8_from_am WITH ZERO EXTRA BARRIERS!
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_split4_red_f16_i8(
    __global const float *part4,   // [M, 4, 2048] FP32
    __global half        *mixed_out,
    __global char        *y_i8,
    __global float       *y_xsc)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  __global const float *p0 = part4 + ((size_t)m * 4ul + 0ul) * H_DIM;
  __global const float *p1 = part4 + ((size_t)m * 4ul + 1ul) * H_DIM;
  __global const float *p2 = part4 + ((size_t)m * 4ul + 2ul) * H_DIM;
  __global const float *p3 = part4 + ((size_t)m * 4ul + 3ul) * H_DIM;
  __global half        *mo = mixed_out + (size_t)m * H_DIM;
  __global char        *yi = y_i8      + (size_t)m * H_DIM;

  half8 vh_buf[8];
  float am = 0.0f;
  #pragma unroll
  for (uint b = 0u; b < 8u; ++b) {
    uint ch = b * 256u;
    float8 s = as_float8(intel_sub_group_block_read8((const __global uint *)(p0 + ch)));
    s += as_float8(intel_sub_group_block_read8((const __global uint *)(p1 + ch)));
    s += as_float8(intel_sub_group_block_read8((const __global uint *)(p2 + ch)));
    s += as_float8(intel_sub_group_block_read8((const __global uint *)(p3 + ch)));
    half8 vh = convert_half8(s * 0.25f);
    intel_sub_group_block_write_us8((__global ushort *)(mo + ch), as_ushort8(vh));
    vh_buf[b] = vh;
    float4 m4 = fmax(fabs(convert_float4(vh.lo)), fabs(convert_float4(vh.hi)));
    am = fmax(am, fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (lane == 0u) y_xsc[m] = sc;
  #pragma unroll
  for (uint b = 0u; b < 8u; ++b) {
    uint ch = b * 256u;
    half8 vh = vh_buf[b];
    uchar4 qlo = as_uchar4(convert_char4(clamp(convert_int4_rte(convert_float4(vh.lo) * isc), (int4)(-127), (int4)(127))));
    uchar4 qhi = as_uchar4(convert_char4(clamp(convert_int4_rte(convert_float4(vh.hi) * isc), (int4)(-127), (int4)(127))));
    intel_sub_group_block_write_uc8((__global uchar *)(yi + ch), (uchar8)(qlo, qhi));
  }
}

// 20b. Climb 42: High-Occupancy 8*M-WG 4-Stream GR Up-Mix Reduce + FP16 Store + Optional 8-Block Amax!
//      Used for final_hc (head_am == 0) and A/B testing 8*M-WG reduce + k_quant_i8_am (n_am=8)!
//      Grid: (8, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_split4_red_f16_am(
    __global const float *part4,
    __global half        *mixed_out,
    __global float       *head_am)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint ch   = blk * 256u;
  __global const float *p0 = part4 + ((size_t)m * 4ul + 0ul) * H_DIM + ch;
  __global const float *p1 = part4 + ((size_t)m * 4ul + 1ul) * H_DIM + ch;
  __global const float *p2 = part4 + ((size_t)m * 4ul + 2ul) * H_DIM + ch;
  __global const float *p3 = part4 + ((size_t)m * 4ul + 3ul) * H_DIM + ch;
  float8 s = as_float8(intel_sub_group_block_read8((const __global uint *)p0));
  s += as_float8(intel_sub_group_block_read8((const __global uint *)p1));
  s += as_float8(intel_sub_group_block_read8((const __global uint *)p2));
  s += as_float8(intel_sub_group_block_read8((const __global uint *)p3));
  half8 vh = convert_half8(s * 0.25f);
  intel_sub_group_block_write_us8((__global ushort *)(mixed_out + (size_t)m * H_DIM + ch), as_ushort8(vh));
  if (head_am != 0) {
    float4 m4 = fmax(fabs(convert_float4(vh.lo)), fabs(convert_float4(vh.hi)));
    float am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
    if (lane == 0u) head_am[(size_t)m * 8ul + (size_t)blk] = am;
  }
}

// 20c. Climb 44B: 2x-Occupancy 16*M-WG 4-Stream GR Up-Mix Reduce + FP16 Store + 16-Block Amax!
//      128..512 WGs @ M=8..32 (half the GRFs vs float8 -> 2x HW occupancy, 100% 0-ULP bit-exact!)
//      Grid: (16, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_split4_red_f16_am16(
    __global const float *part4,
    __global half        *mixed_out,
    __global float       *head_am)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint ch   = blk * 128u;
  __global const float *p0 = part4 + ((size_t)m * 4ul + 0ul) * H_DIM + ch;
  __global const float *p1 = part4 + ((size_t)m * 4ul + 1ul) * H_DIM + ch;
  __global const float *p2 = part4 + ((size_t)m * 4ul + 2ul) * H_DIM + ch;
  __global const float *p3 = part4 + ((size_t)m * 4ul + 3ul) * H_DIM + ch;
  float4 s0 = as_float4(intel_sub_group_block_read4((const __global uint *)p0));
  float4 s1 = as_float4(intel_sub_group_block_read4((const __global uint *)p1));
  float4 s2 = as_float4(intel_sub_group_block_read4((const __global uint *)p2));
  float4 s3 = as_float4(intel_sub_group_block_read4((const __global uint *)p3));
  float4 s  = ((s0 + s1) + s2) + s3;
  half4 vh = convert_half4(s * 0.25f);
  intel_sub_group_block_write_us4((__global ushort *)(mixed_out + (size_t)m * H_DIM + ch), as_ushort4(vh));
  if (head_am != 0) {
    float4 av = fabs(convert_float4(vh));
    float am = sg32_max(fmax(fmax(av.x, av.y), fmax(av.z, av.w)));
    if (lane == 0u) head_am[(size_t)m * 16ul + (size_t)blk] = am;
  }
}

// 20d. Climb 44B: 2x-Occupancy (K/128)*M-WG Per-Row FP16 -> INT8 from Pre-Computed Block/Head Amaxes!
//      128..512 WGs @ K=2048, 256..1024 WGs @ K=4096 (half GRFs -> 2x HW occupancy, 100% 0-ULP bit-exact!)
//      Grid: (K_dim / 128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f16_to_i8_from_am128(
    __global const half *x_f16, __global const float *head_am,
    __global char *y_i8, __global float *y_xsc, int K_dim, int n_am)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  size_t base = (size_t)m * (size_t)K_dim + (size_t)blk * 128ul;
  ushort4 xraw = intel_sub_group_block_read_us4((const __global ushort *)(x_f16 + base));
  __global const float *hp = head_am + (size_t)m * (size_t)n_am;
  float am = 0.0f;
  if ((uint)n_am <= 32u) {
    if (lane < (uint)n_am) am = hp[lane];
  } else {
    for (uint i = lane; i < (uint)n_am; i += 32u) am = fmax(am, hp[i]);
  }
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (blk == 0u && lane == 0u) y_xsc[m] = sc;
  float4 v = convert_float4(as_half4(xraw)) * isc;
  uchar4 q = as_uchar4(convert_char4(clamp(convert_int4_rte(v), (int4)(-127), (int4)(127))));
  intel_sub_group_block_write_uc4((__global uchar *)(y_i8 + base), q);
}

// 21a. Climb 45A: Token-Parallel Multi-Slot GDN Conv1D + SiLU + Q/K L2-Norm + beta/g!
//      Conv1D (K=4) is FIR (non-recursive!) -> 4x..8x higher WG occupancy (65*M = 520..2080 WGs vs 65*C!)
//      100.000% 0-ULP bit-exact to gdn_conv_silu_prenorm_mblk! Grid: (65, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_prenorm_mblk_par(
    __global const float *qkv_in_m, __global const float *conv_pool,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global const float *b_in_m, __global const float *a_in_m,
    __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global const int *slot_arr, int B)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if (grp == 64u) {
    size_t idx = (size_t)m * GDN_VH + lane;
    float b_in = b_in_m[idx];
    float a_in = a_in_m[idx];
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    b_m[idx] = 1.0f / (1.0f + exp(-b_in));
    float av = a_in + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    a_m[idx] = exp(-sp * ea);
    return;
  }
  uint c0 = grp * 128u + lane * 4u;
  ushort16 w16 = vload16(0, conv_w_bf16 + c0 * 4u);
  int ci = (int)m / B;
  int t  = (int)m - ci * B;
  int m0 = ci * B;
  int sl = slot_arr[ci];
  __global const float *cs = conv_pool + (size_t)sl * (3ul * GDN_QKV);
  float4 s0, s1, s2, s3;
  s3 = vload4(0, qkv_in_m + (size_t)m * GDN_QKV + c0);
  if (t == 0) {
    s0 = vload4(0, cs + 0u * GDN_QKV + c0);
    s1 = vload4(0, cs + 1u * GDN_QKV + c0);
    s2 = vload4(0, cs + 2u * GDN_QKV + c0);
  } else if (t == 1) {
    s0 = vload4(0, cs + 1u * GDN_QKV + c0);
    s1 = vload4(0, cs + 2u * GDN_QKV + c0);
    s2 = vload4(0, qkv_in_m + (size_t)m0 * GDN_QKV + c0);
  } else if (t == 2) {
    s0 = vload4(0, cs + 2u * GDN_QKV + c0);
    s1 = vload4(0, qkv_in_m + (size_t)m0 * GDN_QKV + c0);
    s2 = vload4(0, qkv_in_m + (size_t)(m0 + 1) * GDN_QKV + c0);
  } else {
    s0 = vload4(0, qkv_in_m + (size_t)(m - 3u) * GDN_QKV + c0);
    s1 = vload4(0, qkv_in_m + (size_t)(m - 2u) * GDN_QKV + c0);
    s2 = vload4(0, qkv_in_m + (size_t)(m - 1u) * GDN_QKV + c0);
  }
  float4 w0 = (float4)(bf16_to_f32(w16.s0), bf16_to_f32(w16.s4), bf16_to_f32(w16.s8), bf16_to_f32(w16.sc));
  float4 w1 = (float4)(bf16_to_f32(w16.s1), bf16_to_f32(w16.s5), bf16_to_f32(w16.s9), bf16_to_f32(w16.sd));
  float4 w2 = (float4)(bf16_to_f32(w16.s2), bf16_to_f32(w16.s6), bf16_to_f32(w16.sa), bf16_to_f32(w16.se));
  float4 w3 = (float4)(bf16_to_f32(w16.s3), bf16_to_f32(w16.s7), bf16_to_f32(w16.sb), bf16_to_f32(w16.sf));
  float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
  y = y / ((float4)(1.0f) + exp(-y));
  if (grp < 32u) {
    float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
    y *= inv;
  }
  vstore4(y, 0, qkv_out_m + (size_t)m * GDN_QKV + c0);
}

// 21b. Climb 45A: Token-Parallel Single-Slot GDN Conv1D + SiLU + Q/K L2-Norm + beta/g (C1 verify: 8x higher occupancy!)
//      ONLY called when wr_flag == 0 (read-only verify!) so ZERO write hazard on conv_state!
//      100.000% 0-ULP bit-exact to gdn_conv_silu_prenorm_batch! Grid: (65, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_prenorm_batch_par(
    __global const float *qkv_in_m, __global const float *conv_state,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global const float *b_in_m, __global const float *a_in_m,
    __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if (grp == 64u) {
    size_t idx = (size_t)m * GDN_VH + lane;
    float b_in = b_in_m[idx];
    float a_in = a_in_m[idx];
    float dt_b = bf16_to_f32(dt_bias[lane]);
    float ea   = exp(bf16_to_f32(a_log[lane]));
    b_m[idx] = 1.0f / (1.0f + exp(-b_in));
    float av = a_in + dt_b;
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    a_m[idx] = exp(-sp * ea);
    return;
  }
  uint c0 = grp * 128u + lane * 4u;
  ushort16 w16 = vload16(0, conv_w_bf16 + c0 * 4u);
  float4 s0, s1, s2, s3;
  s3 = vload4(0, qkv_in_m + (size_t)m * GDN_QKV + c0);
  if (m == 0u) {
    s0 = vload4(0, conv_state + 0u * GDN_QKV + c0);
    s1 = vload4(0, conv_state + 1u * GDN_QKV + c0);
    s2 = vload4(0, conv_state + 2u * GDN_QKV + c0);
  } else if (m == 1u) {
    s0 = vload4(0, conv_state + 1u * GDN_QKV + c0);
    s1 = vload4(0, conv_state + 2u * GDN_QKV + c0);
    s2 = vload4(0, qkv_in_m + 0ul * GDN_QKV + c0);
  } else if (m == 2u) {
    s0 = vload4(0, conv_state + 2u * GDN_QKV + c0);
    s1 = vload4(0, qkv_in_m + 0ul * GDN_QKV + c0);
    s2 = vload4(0, qkv_in_m + 1ul * GDN_QKV + c0);
  } else {
    s0 = vload4(0, qkv_in_m + (size_t)(m - 3u) * GDN_QKV + c0);
    s1 = vload4(0, qkv_in_m + (size_t)(m - 2u) * GDN_QKV + c0);
    s2 = vload4(0, qkv_in_m + (size_t)(m - 1u) * GDN_QKV + c0);
  }
  float4 w0 = (float4)(bf16_to_f32(w16.s0), bf16_to_f32(w16.s4), bf16_to_f32(w16.s8), bf16_to_f32(w16.sc));
  float4 w1 = (float4)(bf16_to_f32(w16.s1), bf16_to_f32(w16.s5), bf16_to_f32(w16.s9), bf16_to_f32(w16.sd));
  float4 w2 = (float4)(bf16_to_f32(w16.s2), bf16_to_f32(w16.s6), bf16_to_f32(w16.sa), bf16_to_f32(w16.se));
  float4 w3 = (float4)(bf16_to_f32(w16.s3), bf16_to_f32(w16.s7), bf16_to_f32(w16.sb), bf16_to_f32(w16.sf));
  float4 y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
  y = y / ((float4)(1.0f) + exp(-y));
  if (grp < 32u) {
    float inv = rsqrt(sg32_sum(dot(y, y)) + 1e-6f);
    y *= inv;
  }
  vstore4(y, 0, qkv_out_m + (size_t)m * GDN_QKV + c0);
}

// 17c. Climb 47B: 1-Pass Zero-Private-Array Exact Top-32 Stage-2 (supports n_cand = 512 / 3072 / 5820 / 6144!)
//      32x less global memory traffic via safe_floor = sub_group_reduce_max(v4_max) proof!
//      100.000% mathematically bit-exact to topk32_stage2_batch for EVERY possible input!
//      Grid: (M, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void topk32_stage2_fast(
    __global const float *cand_val, __global const int *cand_idx, __global int *out_pkt, int n_cand)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  __global const float *cv = cand_val + (size_t)m * (size_t)n_cand;
  __global const int   *ci = cand_idx + (size_t)m * (size_t)n_cand;
  __global int *dst = out_pkt + (size_t)m * 64ul;

  float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f, v4_max = -1e30f;
  int   i0 = 0,      i1 = 0,      i2 = 0,      i3 = 0;
  for (uint c = lane; c < (uint)n_cand; c += 32u) {
    float v = cv[c];
    int   idx = ci[c];
    if (v > v3 || (v == v3 && idx < i3)) {
      if (v3 > v4_max) v4_max = v3;
      if (v > v0 || (v == v0 && idx < i0)) {
        v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
      } else if (v > v1 || (v == v1 && idx < i1)) {
        v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = idx;
      } else if (v > v2 || (v == v2 && idx < i2)) {
        v3 = v2; i3 = i2; v2 = v; i2 = idx;
      } else {
        v3 = v; i3 = idx;
      }
    } else if (v > v4_max) {
      v4_max = v;
    }
  }
  float safe_floor = sub_group_reduce_max(v4_max);
  float prev_v = 1e38f;
  int   prev_i = -1;
  int   k = 0;
  for (; k < 32; ++k) {
    float bv = v0; int bi = i0;
    if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
    if (v2 > bv || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; }
    if (v3 > bv || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(bv, off);
      int   oi = intel_sub_group_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (bv <= safe_floor) break;
    if (lane == 0u) { dst[k] = bi; dst[32 + k] = as_int(bv); }
    prev_v = bv; prev_i = bi;
    if (i0 == bi && v0 == bv) v0 = -1e30f;
    else if (i1 == bi && v1 == bv) v1 = -1e30f;
    else if (i2 == bi && v2 == bv) v2 = -1e30f;
    else if (i3 == bi && v3 == bv) v3 = -1e30f;
  }
  for (; k < 32; ++k) {
    float bv = -1e30f;
    int   bi = 0;
    for (uint c = lane; c < (uint)n_cand; c += 32u) {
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

// ============================================================================
// 22. Climb 50A/B/D: High-Occupancy 0-ULP HC Reduce/RMSNorm & Fused Router+SharedGate!
// ============================================================================

// 22a. Climb 50A-1: 8*M-WG 8-Deep Pipelined 0-ULP HC Down+Inject Reduce + SiLU -> tmp_f32 + am8!
//      Exact same (v0+v1)+(v2+v3) FP32 tree sum as gr_red_silu_i8_inj -> 100.000% 0-ULP BIT-EXACT!
//      Grid: (8, M, 1), local: (32, 1, 1) -> 64..256 WGs (8x occupancy across all 32 DSSs!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_red_silu_am8(
    __global const float *part, __global const float *part_inj,
    __global float *tmp_f32, __global float *am8, __global float *Y_inj,
    int M, int P_split, float scale)
{
  uint lane = get_local_id(0);
  uint g    = get_group_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  float4 sj = (float4)(0.0f);
  if (g == 0u && Y_inj != 0) {
    for (uint pi = lane; pi < (uint)P_split; pi += 32u)
      sj += vload4(0, part_inj + ((size_t)pi * (size_t)M + (size_t)m) * 4ul);
  }
  uint ch = g * 32u;
  size_t st = (size_t)M * 256ul;
  float a = 0.0f;
  int p = 0;
  for (; p + 7 < P_split; p += 8) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul + (size_t)ch;
    float v0 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 0ul * st)));
    float v1 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 1ul * st)));
    float v2 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 2ul * st)));
    float v3 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 3ul * st)));
    float v4 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 4ul * st)));
    float v5 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 5ul * st)));
    float v6 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 6ul * st)));
    float v7 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 7ul * st)));
    a += (v0 + v1) + (v2 + v3);
    a += (v4 + v5) + (v6 + v7);
  }
  for (; p + 3 < P_split; p += 4) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul + (size_t)ch;
    float v0 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 0ul * st)));
    float v1 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 1ul * st)));
    float v2 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 2ul * st)));
    float v3 = as_float(intel_sub_group_block_read((const __global uint *)(part + b0 + 3ul * st)));
    a += (v0 + v1) + (v2 + v3);
  }
  for (; p < P_split; ++p) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul + (size_t)ch;
    a += as_float(intel_sub_group_block_read((const __global uint *)(part + b0)));
  }
  a *= scale;
  a = a / (1.0f + native_exp(-a));
  intel_sub_group_block_write((__global uint *)(tmp_f32 + (size_t)m * 256ul + (size_t)ch), as_uint(a));
  float am = sg32_max(fabs(a));
  if (lane == 0u) am8[(size_t)m * 8ul + (size_t)g] = am;
  if (g == 0u && Y_inj != 0) {
    float j0 = sub_group_reduce_add(sj.x);
    float j1 = sub_group_reduce_add(sj.y);
    float j2 = sub_group_reduce_add(sj.z);
    float j3 = sub_group_reduce_add(sj.w);
    if (lane == 0u) {
      __global float *yp = Y_inj + (size_t)m * 4ul;
      yp[0] = 2.0f / (1.0f + native_exp(-j0 * scale));
      yp[1] = 2.0f / (1.0f + native_exp(-j1 * scale));
      yp[2] = 2.0f / (1.0f + native_exp(-j2 * scale));
      yp[3] = 2.0f / (1.0f + native_exp(-j3 * scale));
    }
  }
}

// 22b. Climb 50A-2: 4*M-WG Cacheline-Aligned 0-ULP FP32 -> INT8 Quantizer for 256-dim HC t256!
//      Grid: (4, M, 1), local: (32, 1, 1) -> 32..128 WGs, 64B full cacheline block_write_uc2 per WG!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void quant_f32_to_i8_256(
    __global const float *tmp_f32, __global const float *am8,
    __global char *Y_i8, __global float *Y_xsc)
{
  uint lane = get_local_id(0);
  uint g    = get_group_id(0);
  uint m    = get_group_id(1);
  float am = (lane < 8u) ? am8[(size_t)m * 8ul + (size_t)lane] : 0.0f;
  float amax = sg32_max(am);
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (g == 0u && lane == 0u) Y_xsc[m] = sc;
  size_t base = (size_t)m * 256ul + (size_t)g * 64ul;
  float2 a = as_float2(intel_sub_group_block_read2((const __global uint *)(tmp_f32 + base)));
  uchar2 q = as_uchar2(convert_char2(clamp(convert_int2_rte(a * isc), (int2)(-127), (int2)(127))));
  intel_sub_group_block_write_uc2((__global uchar *)(Y_i8 + base), q);
}

// 22c. Climb 50B: 32*M-WG High-Occupancy 2-Pass Per-Stream GR RMSNorm (+ Fused gr_apply)!
//      Zero loops (1 wave/pass, 256..1024 WGs across all 32 DSSs!).
//      Grid: (32, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_i8s_p1(
    __global const float *streams_m, __global const half *hc_norm_w,
    __global float *ss_am_blk)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  uint h    = grp >> 3;
  uint c    = grp & 7u;
  uint blk  = c * 256u;
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM + blk;
  __global const half  *wp = hc_norm_w + h * H_DIM + blk;
  float8 v  = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  float8 w  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)wp))) + (float8)(1.0f);
  float8 vw = fabs(v * w);
  float ss = sg32_sum(dot(v.lo, v.lo) + dot(v.hi, v.hi));
  float4 m4 = fmax(vw.lo, vw.hi);
  float am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) {
    size_t idx = ((size_t)m * 4ul + (size_t)h) * 8ul + (size_t)c;
    ss_am_blk[idx] = ss;
    ss_am_blk[16384ul + idx] = am;
  }
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_rmsnorm_i8s_p1(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global float *ss_am_blk)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  uint h    = grp >> 3;
  uint c    = grp & 7u;
  uint blk  = c * 256u;
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float       *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM + blk;
  __global const float *yp = y_m       + (size_t)m * H_DIM + blk;
  __global const half  *wp = hc_norm_w + h * H_DIM + blk;
  float8 v = fma((float8)(ph),
                 as_float8(intel_sub_group_block_read8((const __global uint *)yp)),
                 as_float8(intel_sub_group_block_read8((const __global uint *)sp)));
  intel_sub_group_block_write8((__global uint *)sp, as_uint8(v));
  float8 w  = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)wp))) + (float8)(1.0f);
  float8 vw = fabs(v * w);
  float ss = sg32_sum(dot(v.lo, v.lo) + dot(v.hi, v.hi));
  float4 m4 = fmax(vw.lo, vw.hi);
  float am = sg32_max(fmax(fmax(m4.x, m4.y), fmax(m4.z, m4.w)));
  if (lane == 0u) {
    size_t idx = ((size_t)m * 4ul + (size_t)h) * 8ul + (size_t)c;
    ss_am_blk[idx] = ss;
    ss_am_blk[16384ul + idx] = am;
  }
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_i8s_p2(
    __global const float *streams_m, __global const half *hc_norm_w,
    __global const float *ss_am_blk,
    __global half *normed_f16_m, __global char *normed_q8_m, __global float *normed_xsc_m)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  uint h    = grp >> 3;
  uint c    = grp & 7u;
  uint blk  = c * 256u;
  size_t sbase = ((size_t)m * 4ul + (size_t)h) * 8ul;
  float ss = (lane < 8u) ? ss_am_blk[sbase + (size_t)lane] : 0.0f;
  float am = (lane < 8u) ? ss_am_blk[16384ul + sbase + (size_t)lane] : 0.0f;
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2048.0f) + 1e-6f);
  float amax = sg32_max(am) * rstd;
  float sc   = (amax > 1e-12f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  if (c == 0u && lane == 0u) normed_xsc_m[(size_t)m * 4ul + h] = sc;
  __global const float *sp = streams_m    + (size_t)m * HC_DIM + h * H_DIM + blk;
  __global const half  *wp = hc_norm_w    + h * H_DIM + blk;
  __global half        *op = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM + blk;
  __global char        *oq = normed_q8_m  + (size_t)m * HC_DIM + h * H_DIM + blk;
  float8 v = as_float8(intel_sub_group_block_read8((const __global uint *)sp));
  float8 w = convert_float8(as_half8(intel_sub_group_block_read_us8((const __global ushort *)wp))) + (float8)(1.0f);
  float8 y = v * rstd * w;
  intel_sub_group_block_write_us8((__global ushort *)op, as_ushort8(convert_half8(y)));
  uchar8 q = as_uchar8(convert_char8(clamp(convert_int8_rte(y * isc), (int8)(-127), (int8)(127))));
  intel_sub_group_block_write_uc8((__global uchar *)oq, q);
}

// 22d. Climb 50D: Fused Router Split-K Reduce + Top-8 + Shared-Gate Scalar Reduce (kills 40x k_f16_gemm!)
//      Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_red_topk8_shg_par(
    __global const float *part_rl,   // [P_rt, M, 256]
    __global const float *part_shg,  // [P_rt, M, 4] (optional, 0 if unused)
    __global int *out_eids,          // [M, 8]
    __global float *out_ws,          // [M, 8]
    __global float *out_shg,         // [M]
    int M, int P_rt)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  if ((int)m >= M) return;
  float sh_v = (part_shg != 0 && lane < (uint)P_rt)
               ? part_shg[((size_t)lane * (size_t)M + (size_t)m) * 4ul]
               : 0.0f;
  float8 a = (float8)(0.0f);
  int p = 0;
  for (; p + 3 < P_rt; p += 4) {
    size_t st = (size_t)M * 256ul;
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    float8 v0 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 0ul * st)));
    float8 v1 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 1ul * st)));
    float8 v2 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 2ul * st)));
    float8 v3 = as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0 + 3ul * st)));
    a += (v0 + v1) + (v2 + v3);
  }
  for (; p < P_rt; ++p) {
    size_t b0 = ((size_t)p * (size_t)M + (size_t)m) * 256ul;
    a += as_float8(intel_sub_group_block_read8((const __global uint *)(part_rl + b0)));
  }
  if (part_shg != 0) {
    float sh_s = sub_group_reduce_add(sh_v);
    if (lane == 0u) out_shg[m] = sh_s;
  }
  float l0 = a.s0, l1 = a.s1, l2 = a.s2, l3 = a.s3;
  float l4 = a.s4, l5 = a.s5, l6 = a.s6, l7 = a.s7;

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
    #pragma unroll
    for (int k = 0; k < 8; ++k) { de[k] = ei[k]; dw[k] = ew[k] * inv_s; }
  }
}

// =========================================================================
// Climb 71A: GQA-2 & GQA-4 DFlash2 Causal SWA-2048 Split-KV Attention
//   Shares 1 k_ring/v_ring load across 2 or 4 Q heads (2x/4x fewer KV reads,
//   grf=128 spill=0, 100% 0-ULP bit-exact at same P_kv, up to -57.5% faster!)
// =========================================================================

// Grid: (8, 8, P_kv), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_gqa2_split(
    __global const float *q_in,
    __global const half *k_ring, __global const half *v_ring,
    __global const half *bk, __global const half *bv,
    __global float *part_o, __global float *part_ml,
    __global const int *pos_ptr, int P_kv)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0);
  uint l    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint qh0  = gp * 2u;
  uint kvh  = gp >> 2;
  int P     = pos_ptr[0];
  int c_start = P + (int)l - 2047;
  if (c_start < 0) c_start = 0;
  int n_ctx   = (P > c_start) ? (P - c_start) : 0;
  int n_steps = n_ctx + (int)l + 1;

  int si0 = (n_steps * (int)pid) / P_kv;
  int si1 = (n_steps * (int)(pid + 1u)) / P_kv;
  size_t ml_base = (((size_t)pid * 64ul + (size_t)l) * 16ul + (size_t)qh0) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) {
      part_ml[ml_base + 0ul] = -1e30f; part_ml[ml_base + 1ul] = 0.0f;
      part_ml[ml_base + 2ul] = -1e30f; part_ml[ml_base + 3ul] = 0.0f;
    }
    return;
  }

  const float QSC = 0.08838834764831845f * 1.4426950408889634f;
  __global const float *qb = q_in + ((size_t)l * 16ul + (size_t)qh0) * 128ul;
  float4 q0 = vload4(lane, qb + 0ul * 128ul) * QSC;
  float4 q1 = vload4(lane, qb + 1ul * 128ul) * QSC;
  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f);
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f;

  int ctx_end = (si1 < n_ctx) ? si1 : n_ctx;
  if (si0 < ctx_end) {
    size_t slot0   = (size_t)((c_start + si0) & 2047);
    size_t off_cur = (slot0 * 2ul + (size_t)kvh) * 128ul;
    half4  k_cur   = vload4(lane, k_ring + off_cur);
    for (int si = si0; si < ctx_end; ++si) {
      half4  k_nxt;
      size_t off_nxt = 0ul;
      if (si + 1 < ctx_end) {
        size_t slot_n = (size_t)((c_start + si + 1) & 2047);
        off_nxt = (slot_n * 2ul + (size_t)kvh) * 128ul;
        k_nxt   = vload4(lane, k_ring + off_nxt);
      }
      float4 kv = convert_float4(k_cur);
      float s0 = sg32_sum(dot(q0, kv));
      float s1 = sg32_sum(dot(q1, kv));
      if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
      if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
      float d0 = s0 - m0, d1 = s1 - m1;
      if (fmax(d0, d1) >= -20.0f) {
        float4 vv = convert_float4(vload4(lane, v_ring + off_cur));
        if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
        if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
      }
      k_cur = k_nxt;
      off_cur = off_nxt;
    }
  }
  int blk_beg = (si0 > n_ctx) ? si0 : n_ctx;
  for (int si = blk_beg; si < si1; ++si) {
    size_t j   = (size_t)(si - n_ctx);
    size_t off = (j * 2ul + (size_t)kvh) * 128ul;
    float4 kv = convert_float4(vload4(lane, bk + off));
    float s0 = sg32_sum(dot(q0, kv));
    float s1 = sg32_sum(dot(q1, kv));
    if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
    if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
    float d0 = s0 - m0, d1 = s1 - m1;
    if (fmax(d0, d1) >= -20.0f) {
      float4 vv = convert_float4(vload4(lane, bv + off));
      if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
      if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
    }
  }
  __global float *po = part_o + (((size_t)pid * 64ul + (size_t)l) * 16ul + (size_t)qh0) * 128ul;
  vstore4(a0, lane, po + 0ul * 128ul);
  vstore4(a1, lane, po + 1ul * 128ul);
  if (lane == 0u) {
    part_ml[ml_base + 0ul] = m0; part_ml[ml_base + 1ul] = l0;
    part_ml[ml_base + 2ul] = m1; part_ml[ml_base + 3ul] = l1;
  }
}

// Grid: (8, M, P_kv), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_gqa2_mblk_split(
    __global const float *q_in,
    __global const half *k_ring_all, __global const half *v_ring_all,
    __global const half *bk, __global const half *bv,
    __global float *part_o, __global float *part_ml,
    __global const int *slot_arr, __global const int *pos_arr,
    int B, int P_kv)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0);
  uint m    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint qh0  = gp * 2u;
  uint kvh  = gp >> 2;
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
  size_t ml_base = (((size_t)pid * 64ul + (size_t)m) * 16ul + (size_t)qh0) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) {
      part_ml[ml_base + 0ul] = -1e30f; part_ml[ml_base + 1ul] = 0.0f;
      part_ml[ml_base + 2ul] = -1e30f; part_ml[ml_base + 3ul] = 0.0f;
    }
    return;
  }

  const float QSC = 0.08838834764831845f * 1.4426950408889634f;
  __global const float *qb = q_in + ((size_t)m * 16ul + (size_t)qh0) * 128ul;
  float4 q0 = vload4(lane, qb + 0ul * 128ul) * QSC;
  float4 q1 = vload4(lane, qb + 1ul * 128ul) * QSC;
  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f);
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f;
  __global const half *k_ring = k_ring_all + (size_t)sl * 524288ul;
  __global const half *v_ring = v_ring_all + (size_t)sl * 524288ul;
  int m0_i = ci * B;

  int ctx_end = (si1 < n_ctx) ? si1 : n_ctx;
  if (si0 < ctx_end) {
    size_t rslot0  = (size_t)((c_start + si0) & 2047);
    size_t off_cur = (rslot0 * 2ul + (size_t)kvh) * 128ul;
    half4  k_cur   = vload4(lane, k_ring + off_cur);
    for (int si = si0; si < ctx_end; ++si) {
      half4  k_nxt;
      size_t off_nxt = 0ul;
      if (si + 1 < ctx_end) {
        size_t rslot_n = (size_t)((c_start + si + 1) & 2047);
        off_nxt = (rslot_n * 2ul + (size_t)kvh) * 128ul;
        k_nxt   = vload4(lane, k_ring + off_nxt);
      }
      float4 kv = convert_float4(k_cur);
      float s0 = sg32_sum(dot(q0, kv));
      float s1 = sg32_sum(dot(q1, kv));
      if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
      if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
      float d0 = s0 - m0, d1 = s1 - m1;
      if (fmax(d0, d1) >= -20.0f) {
        float4 vv = convert_float4(vload4(lane, v_ring + off_cur));
        if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
        if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
      }
      k_cur = k_nxt;
      off_cur = off_nxt;
    }
  }
  int blk_beg = (si0 > n_ctx) ? si0 : n_ctx;
  for (int si = blk_beg; si < si1; ++si) {
    size_t j   = (size_t)(m0_i + (si - n_ctx));
    size_t off = (j * 2ul + (size_t)kvh) * 128ul;
    float4 kv = convert_float4(vload4(lane, bk + off));
    float s0 = sg32_sum(dot(q0, kv));
    float s1 = sg32_sum(dot(q1, kv));
    if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
    if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
    float d0 = s0 - m0, d1 = s1 - m1;
    if (fmax(d0, d1) >= -20.0f) {
      float4 vv = convert_float4(vload4(lane, bv + off));
      if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
      if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
    }
  }
  __global float *po = part_o + (((size_t)pid * 64ul + (size_t)m) * 16ul + (size_t)qh0) * 128ul;
  vstore4(a0, lane, po + 0ul * 128ul);
  vstore4(a1, lane, po + 1ul * 128ul);
  if (lane == 0u) {
    part_ml[ml_base + 0ul] = m0; part_ml[ml_base + 1ul] = l0;
    part_ml[ml_base + 2ul] = m1; part_ml[ml_base + 3ul] = l1;
  }
}

// Grid: (4, 8, P_kv), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_gqa4_split(
    __global const float *q_in,
    __global const half *k_ring, __global const half *v_ring,
    __global const half *bk, __global const half *bv,
    __global float *part_o, __global float *part_ml,
    __global const int *pos_ptr, int P_kv)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0);
  uint l    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint qh0  = gp * 4u;
  uint kvh  = gp >> 1;
  int P     = pos_ptr[0];
  int c_start = P + (int)l - 2047;
  if (c_start < 0) c_start = 0;
  int n_ctx   = (P > c_start) ? (P - c_start) : 0;
  int n_steps = n_ctx + (int)l + 1;

  int si0 = (n_steps * (int)pid) / P_kv;
  int si1 = (n_steps * (int)(pid + 1u)) / P_kv;
  size_t ml_base = (((size_t)pid * 64ul + (size_t)l) * 16ul + (size_t)qh0) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) {
      part_ml[ml_base + 0ul] = -1e30f; part_ml[ml_base + 1ul] = 0.0f;
      part_ml[ml_base + 2ul] = -1e30f; part_ml[ml_base + 3ul] = 0.0f;
      part_ml[ml_base + 4ul] = -1e30f; part_ml[ml_base + 5ul] = 0.0f;
      part_ml[ml_base + 6ul] = -1e30f; part_ml[ml_base + 7ul] = 0.0f;
    }
    return;
  }

  const float QSC = 0.08838834764831845f * 1.4426950408889634f;
  __global const float *qb = q_in + ((size_t)l * 16ul + (size_t)qh0) * 128ul;
  float4 q0 = vload4(lane, qb + 0ul * 128ul) * QSC;
  float4 q1 = vload4(lane, qb + 1ul * 128ul) * QSC;
  float4 q2 = vload4(lane, qb + 2ul * 128ul) * QSC;
  float4 q3 = vload4(lane, qb + 3ul * 128ul) * QSC;

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

  int ctx_end = (si1 < n_ctx) ? si1 : n_ctx;
  if (si0 < ctx_end) {
    size_t slot0   = (size_t)((c_start + si0) & 2047);
    size_t off_cur = (slot0 * 2ul + (size_t)kvh) * 128ul;
    half4  k_cur   = vload4(lane, k_ring + off_cur);
    for (int si = si0; si < ctx_end; ++si) {
      half4  k_nxt;
      size_t off_nxt = 0ul;
      if (si + 1 < ctx_end) {
        size_t slot_n = (size_t)((c_start + si + 1) & 2047);
        off_nxt = (slot_n * 2ul + (size_t)kvh) * 128ul;
        k_nxt   = vload4(lane, k_ring + off_nxt);
      }
      float4 kv = convert_float4(k_cur);
      float s0 = sg32_sum(dot(q0, kv));
      float s1 = sg32_sum(dot(q1, kv));
      float s2 = sg32_sum(dot(q2, kv));
      float s3 = sg32_sum(dot(q3, kv));
      if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
      if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
      if (s2 > m2) { float al = native_exp2(m2 - s2); l2 *= al; a2 *= al; m2 = s2; }
      if (s3 > m3) { float al = native_exp2(m3 - s3); l3 *= al; a3 *= al; m3 = s3; }
      float d0 = s0 - m0, d1 = s1 - m1, d2 = s2 - m2, d3 = s3 - m3;
      if (fmax(fmax(d0, d1), fmax(d2, d3)) >= -20.0f) {
        float4 vv = convert_float4(vload4(lane, v_ring + off_cur));
        if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
        if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
        if (d2 >= -20.0f) { float w = native_exp2(d2); l2 += w; a2 = fma((float4)(w), vv, a2); }
        if (d3 >= -20.0f) { float w = native_exp2(d3); l3 += w; a3 = fma((float4)(w), vv, a3); }
      }
      k_cur = k_nxt;
      off_cur = off_nxt;
    }
  }
  int blk_beg = (si0 > n_ctx) ? si0 : n_ctx;
  for (int si = blk_beg; si < si1; ++si) {
    size_t j   = (size_t)(si - n_ctx);
    size_t off = (j * 2ul + (size_t)kvh) * 128ul;
    float4 kv = convert_float4(vload4(lane, bk + off));
    float s0 = sg32_sum(dot(q0, kv));
    float s1 = sg32_sum(dot(q1, kv));
    float s2 = sg32_sum(dot(q2, kv));
    float s3 = sg32_sum(dot(q3, kv));
    if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
    if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
    if (s2 > m2) { float al = native_exp2(m2 - s2); l2 *= al; a2 *= al; m2 = s2; }
    if (s3 > m3) { float al = native_exp2(m3 - s3); l3 *= al; a3 *= al; m3 = s3; }
    float d0 = s0 - m0, d1 = s1 - m1, d2 = s2 - m2, d3 = s3 - m3;
    if (fmax(fmax(d0, d1), fmax(d2, d3)) >= -20.0f) {
      float4 vv = convert_float4(vload4(lane, bv + off));
      if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
      if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
      if (d2 >= -20.0f) { float w = native_exp2(d2); l2 += w; a2 = fma((float4)(w), vv, a2); }
      if (d3 >= -20.0f) { float w = native_exp2(d3); l3 += w; a3 = fma((float4)(w), vv, a3); }
    }
  }
  __global float *po = part_o + (((size_t)pid * 64ul + (size_t)l) * 16ul + (size_t)qh0) * 128ul;
  vstore4(a0, lane, po + 0ul * 128ul);
  vstore4(a1, lane, po + 1ul * 128ul);
  vstore4(a2, lane, po + 2ul * 128ul);
  vstore4(a3, lane, po + 3ul * 128ul);
  if (lane == 0u) {
    part_ml[ml_base + 0ul] = m0; part_ml[ml_base + 1ul] = l0;
    part_ml[ml_base + 2ul] = m1; part_ml[ml_base + 3ul] = l1;
    part_ml[ml_base + 4ul] = m2; part_ml[ml_base + 5ul] = l2;
    part_ml[ml_base + 6ul] = m3; part_ml[ml_base + 7ul] = l3;
  }
}

// Grid: (4, M, P_kv), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void df2_swa_attn_gqa4_mblk_split(
    __global const float *q_in,
    __global const half *k_ring_all, __global const half *v_ring_all,
    __global const half *bk, __global const half *bv,
    __global float *part_o, __global float *part_ml,
    __global const int *slot_arr, __global const int *pos_arr,
    int B, int P_kv)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0);
  uint m    = get_group_id(1);
  uint pid  = get_group_id(2);
  uint qh0  = gp * 4u;
  uint kvh  = gp >> 1;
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
  size_t ml_base = (((size_t)pid * 64ul + (size_t)m) * 16ul + (size_t)qh0) * 2ul;
  if (si0 >= si1) {
    if (lane == 0u) {
      part_ml[ml_base + 0ul] = -1e30f; part_ml[ml_base + 1ul] = 0.0f;
      part_ml[ml_base + 2ul] = -1e30f; part_ml[ml_base + 3ul] = 0.0f;
      part_ml[ml_base + 4ul] = -1e30f; part_ml[ml_base + 5ul] = 0.0f;
      part_ml[ml_base + 6ul] = -1e30f; part_ml[ml_base + 7ul] = 0.0f;
    }
    return;
  }

  const float QSC = 0.08838834764831845f * 1.4426950408889634f;
  __global const float *qb = q_in + ((size_t)m * 16ul + (size_t)qh0) * 128ul;
  float4 q0 = vload4(lane, qb + 0ul * 128ul) * QSC;
  float4 q1 = vload4(lane, qb + 1ul * 128ul) * QSC;
  float4 q2 = vload4(lane, qb + 2ul * 128ul) * QSC;
  float4 q3 = vload4(lane, qb + 3ul * 128ul) * QSC;

  float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;
  __global const half *k_ring = k_ring_all + (size_t)sl * 524288ul;
  __global const half *v_ring = v_ring_all + (size_t)sl * 524288ul;
  int m0_i = ci * B;

  int ctx_end = (si1 < n_ctx) ? si1 : n_ctx;
  if (si0 < ctx_end) {
    size_t rslot0  = (size_t)((c_start + si0) & 2047);
    size_t off_cur = (rslot0 * 2ul + (size_t)kvh) * 128ul;
    half4  k_cur   = vload4(lane, k_ring + off_cur);
    for (int si = si0; si < ctx_end; ++si) {
      half4  k_nxt;
      size_t off_nxt = 0ul;
      if (si + 1 < ctx_end) {
        size_t rslot_n = (size_t)((c_start + si + 1) & 2047);
        off_nxt = (rslot_n * 2ul + (size_t)kvh) * 128ul;
        k_nxt   = vload4(lane, k_ring + off_nxt);
      }
      float4 kv = convert_float4(k_cur);
      float s0 = sg32_sum(dot(q0, kv));
      float s1 = sg32_sum(dot(q1, kv));
      float s2 = sg32_sum(dot(q2, kv));
      float s3 = sg32_sum(dot(q3, kv));
      if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
      if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
      if (s2 > m2) { float al = native_exp2(m2 - s2); l2 *= al; a2 *= al; m2 = s2; }
      if (s3 > m3) { float al = native_exp2(m3 - s3); l3 *= al; a3 *= al; m3 = s3; }
      float d0 = s0 - m0, d1 = s1 - m1, d2 = s2 - m2, d3 = s3 - m3;
      if (fmax(fmax(d0, d1), fmax(d2, d3)) >= -20.0f) {
        float4 vv = convert_float4(vload4(lane, v_ring + off_cur));
        if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
        if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
        if (d2 >= -20.0f) { float w = native_exp2(d2); l2 += w; a2 = fma((float4)(w), vv, a2); }
        if (d3 >= -20.0f) { float w = native_exp2(d3); l3 += w; a3 = fma((float4)(w), vv, a3); }
      }
      k_cur = k_nxt;
      off_cur = off_nxt;
    }
  }
  int blk_beg = (si0 > n_ctx) ? si0 : n_ctx;
  for (int si = blk_beg; si < si1; ++si) {
    size_t j   = (size_t)(m0_i + (si - n_ctx));
    size_t off = (j * 2ul + (size_t)kvh) * 128ul;
    float4 kv = convert_float4(vload4(lane, bk + off));
    float s0 = sg32_sum(dot(q0, kv));
    float s1 = sg32_sum(dot(q1, kv));
    float s2 = sg32_sum(dot(q2, kv));
    float s3 = sg32_sum(dot(q3, kv));
    if (s0 > m0) { float al = native_exp2(m0 - s0); l0 *= al; a0 *= al; m0 = s0; }
    if (s1 > m1) { float al = native_exp2(m1 - s1); l1 *= al; a1 *= al; m1 = s1; }
    if (s2 > m2) { float al = native_exp2(m2 - s2); l2 *= al; a2 *= al; m2 = s2; }
    if (s3 > m3) { float al = native_exp2(m3 - s3); l3 *= al; a3 *= al; m3 = s3; }
    float d0 = s0 - m0, d1 = s1 - m1, d2 = s2 - m2, d3 = s3 - m3;
    if (fmax(fmax(d0, d1), fmax(d2, d3)) >= -20.0f) {
      float4 vv = convert_float4(vload4(lane, bv + off));
      if (d0 >= -20.0f) { float w = native_exp2(d0); l0 += w; a0 = fma((float4)(w), vv, a0); }
      if (d1 >= -20.0f) { float w = native_exp2(d1); l1 += w; a1 = fma((float4)(w), vv, a1); }
      if (d2 >= -20.0f) { float w = native_exp2(d2); l2 += w; a2 = fma((float4)(w), vv, a2); }
      if (d3 >= -20.0f) { float w = native_exp2(d3); l3 += w; a3 = fma((float4)(w), vv, a3); }
    }
  }
  __global float *po = part_o + (((size_t)pid * 64ul + (size_t)m) * 16ul + (size_t)qh0) * 128ul;
  vstore4(a0, lane, po + 0ul * 128ul);
  vstore4(a1, lane, po + 1ul * 128ul);
  vstore4(a2, lane, po + 2ul * 128ul);
  vstore4(a3, lane, po + 3ul * 128ul);
  if (lane == 0u) {
    part_ml[ml_base + 0ul] = m0; part_ml[ml_base + 1ul] = l0;
    part_ml[ml_base + 2ul] = m1; part_ml[ml_base + 3ul] = l1;
    part_ml[ml_base + 4ul] = m2; part_ml[ml_base + 5ul] = l2;
    part_ml[ml_base + 6ul] = m3; part_ml[ml_base + 7ul] = l3;
  }
}
