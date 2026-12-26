// Kernels of the CosyVoice3 flow-matching DiT on packed (token-major) variable-length batches.
//
// Layout.  Every matrix is stored in 16 x 16 tiles whose inner order is the tensor core's operand order: 32 lanes x 4 words x 2
// elements, where element (r, c) belongs to lane (r % 8) * 4 + (c % 8) / 2, word (r / 8) + 2 * (c / 8).  In this layout a lane
//   * loads its fragment of a left operand (rows of the tile = rows of the product) with one 16-byte access,
//   * finds the fragments of two right operands (columns of the product = rows r and r + 8 of the tile) in the same 16 bytes,
//   * and holds exactly its 16 bytes of the result tile after the products,
// so data flows from one matrix product to the next without ever being rearranged.  f32 matrices use the same element order.
//
// A `unit` is 16 tokens (one row of tiles), a `cell` 32 tokens.  Sequences start at cell boundaries; the conditional and the
// unconditional branch of an utterance are two sequences.  The residual stream is f32, operands of matrix products are f16.
//
// AdaLN shifts never touch the f16 operands: W(s*n + shift) + b = W(s*n) + (W shift + b), so the shift is folded into
// per-step f32 bias tables.  This matters because nine blocks of the checkpoint have keys with a huge constant offset
// (|k| ~ 1000, varying by ~10 between tokens), which would otherwise eat all f16 (and most f32) precision.
#include "common.h"

#define DIM 1024
#define TILES (DIM / 16)
#define HEADS 16
struct Seq { int start, len, frame, cond; };   // first token, length, first row in x_t and `static`, conditional branch?
struct Batch {                                 // filled by the host, see FlowDecoder._load
  int cells, frames;                           // in use
  int cell_seq[320];                           // sequence that owns a cell
  Seq seq[65];
  int token[2][5120];                          // conditional / unconditional token of a frame
  int attention[2][513];                       // first (head, unit) item of every block of flow_attention / flow_attention_split
};

DEV float wsum(float v) {
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}
DEV float gelu_tanh(float x) { return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
DEV float mish(float x) { return x * tanhf(x > 20.f ? x : log1pf(expf(x))); }
DEV void drain(float* f, const uint2& d) { f[0] += lo2f(d.x); f[1] += hi2f(d.x); f[2] += lo2f(d.y); f[3] += hi2f(d.y); }
DEV uint4 pack8(const float* g) { return make_uint4(pack2(g[0], g[1]), pack2(g[2], g[3]), pack2(g[4], g[5]), pack2(g[6], g[7])); }

// ---- matrix products -----------------------------------------------------------------------------------------------------------
// out[token][channel] = post(sum_k y[token][k] W[channel][k] + bias[channel])
//
// One warp computes TM x TP tiles.  A block is a GM x GP grid of such warps that move through k in step: a patch whose operands
// are fetched from L2 once and shared through L1.  L2 bandwidth is as scarce as tensor throughput here, so the shape of the patch
// decides the speed (FlowDecoder._plan).  Products accumulate in f16 over 64 terms and are then added to f32 sums.
enum Post { LINEAR, GELU, QKV, QKV_SPLIT };
struct Extra { const float2* bias; const float2* rope; uint4* key_offset; const Batch* batch; };

DEV void rotate(float& a, float& b, const float2 r) { const float u = a * r.x - b * r.y; b = b * r.x + a * r.y; a = u; }
DEV void rotate_tile(float* g, const float2* rope, int position, int channel) {   // tokens r, r + 8; channels 2p, 2p+1, 2p+8, 2p+9
  const float2 *r0 = rope + position * 32 + channel / 2, *r1 = r0 + 8 * 32;
  rotate(g[0], g[1], r0[0]); rotate(g[4], g[5], r0[4]);
  rotate(g[2], g[3], r1[0]); rotate(g[6], g[7], r1[4]);
}

template <int POST>
DEV void store(uint4* out, float* g, int unit, int tile, int P, int lane, const Extra& e) {
  const int r = lane >> 2, p = lane & 3;
  out += ((size_t)unit * P + tile) * 32;
  if (POST == LINEAR) { out[lane] = pack8(g); return; }
  const float2 b0 = e.bias[tile * 8 + p], b1 = e.bias[tile * 8 + p + 4];
  const float b[8] = {b0.x, b0.y, b0.x, b0.y, b1.x, b1.y, b1.x, b1.y};
  if (POST == GELU) {
#pragma unroll
    for (int i = 0; i < 8; i++) g[i] = gelu_tanh(g[i] + b[i]);
    out[lane] = pack8(g);
    return;
  }
  const int part = tile / TILES, c = tile % TILES;                                // query, key, value
  if (part == 2) {
    // Values are the right operand of the attention product with *tokens* as inner dimension: store the tile transposed.
    // Lanes r and r ^ 1 trade elements so that each ends up with one channel of two neighbouring tokens.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const u32 w = pack2(g[2 * i] + b[2 * i], g[2 * i + 1] + b[2 * i + 1]), v = __shfl_xor_sync(0xffffffffu, w, 4);
      const int channel = 2 * p + (i >> 1) * 8 + (r & 1), token = (r & 6) + (i & 1) * 8;
      ((u32*)(out + (channel & 7) * 4 + ((token & 7) >> 1)))[(channel >> 3) + 2 * (token >> 3)] = r & 1 ? (v >> 16) | (w & 0xffff0000u) : (w & 0xffffu) | (v << 16);
    }
    return;
  }
  // Upstream applies the rotary embedding before splitting heads, so only head 0 carries positions; the checkpoint was trained
  // that way and it must be reproduced.
  const bool head0 = c < 4;
  const int position = unit * 16 + r - e.batch->seq[e.batch->cell_seq[unit >> 1]].start;
  if (POST == QKV_SPLIT && head0 && part == 1) {
    // The constant offset of the keys does not matter to a softmax unless it is rotated by the position.  Here it is large, and
    // the token dependent part would drown in f16 rounding, so it is kept as a second operand: k = offset + rest.
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = b[i];
    rotate_tile(g, e.rope, position, c * 16 + 2 * p);
    rotate_tile(o, e.rope, position, c * 16 + 2 * p);
    const uint4 q = pack8(o);
    e.key_offset[(unit * 4 + c) * 32 + lane] = q;
    const float h[8] = {lo2f(q.x), hi2f(q.x), lo2f(q.y), hi2f(q.y), lo2f(q.z), hi2f(q.z), lo2f(q.w), hi2f(q.w)};
#pragma unroll
    for (int i = 0; i < 8; i++) g[i] += o[i] - h[i];
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++) g[i] += b[i];
    if (head0) rotate_tile(g, e.rope, position, c * 16 + 2 * p);
  }
  out[lane] = pack8(g);
}

template <int POST, int TM, int TP>
DEV void product(const uint4* Y, const uint4* W, uint4* out, int M, int P, int KT, int GM, int GP, const Extra& e) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int pm = GM * TM, pp = GP * TP, rows = (M + pm - 1) / pm, cols = (P + pp - 1) / pp;
  for (int i = blockIdx.x; i < rows * cols; i += gridDim.x) {
    if (i != (int)blockIdx.x) __syncthreads();                                    // keeps the warps in step: they share L1 lines
    const int m0 = i % rows * pm + warp / GP * TM, p0 = i / rows * pp + warp % GP * TP;
    if (m0 >= M || p0 >= P) continue;
    const uint4 *y[TM], *w[TP];
#pragma unroll
    for (int a = 0; a < TM; a++) y[a] = Y + (size_t)(m0 + a < M ? m0 + a : M - 1) * KT * 32 + lane;
#pragma unroll
    for (int b = 0; b < TP; b++) w[b] = W + (size_t)(p0 + b < P ? p0 + b : P - 1) * KT * 32 + lane;
    float f[TM][TP][8] = {};
    uint4 u[2][2][TM], v[2][2][TP];                                               // two operand buffers of 2 x 16 terms
    auto load = [&](int buf, int k) {
#pragma unroll
      for (int c = 0; c < 2; c++) {
#pragma unroll
        for (int a = 0; a < TM; a++) u[buf][c][a] = y[a][(k + c) * 32];
#pragma unroll
        for (int b = 0; b < TP; b++) v[buf][c][b] = w[b][(k + c) * 32];
      }
    };
    load(0, 0);
    for (int k = 0; k < KT; k += 4) {
      uint2 d[TM][2 * TP] = {};
      auto multiply = [&](int buf) {
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
          for (int a = 0; a < TM; a++)
#pragma unroll
            for (int b = 0; b < TP; b++) {
              mma16(d[a][2 * b], u[buf][c][a], v[buf][c][b].x, v[buf][c][b].z);
              mma16(d[a][2 * b + 1], u[buf][c][a], v[buf][c][b].y, v[buf][c][b].w);
            }
      };
      load(1, k + 2);
      multiply(0);
      if (k + 4 < KT) load(0, k + 4);
      multiply(1);
#pragma unroll
      for (int a = 0; a < TM; a++)
#pragma unroll
        for (int b = 0; b < TP; b++) { drain(f[a][b], d[a][2 * b]); drain(f[a][b] + 4, d[a][2 * b + 1]); }
    }
#pragma unroll
    for (int a = 0; a < TM; a++)
#pragma unroll
      for (int b = 0; b < TP; b++)
        if (m0 + a < M && p0 + b < P) store<POST>(out, f[a][b], m0 + a, p0 + b, P, lane, e);
  }
}
#define PRODUCT(name, POST, m, p) \
  extern "C" __global__ void flow_##name##_##m##x##p(const uint4* Y, const uint4* W, uint4* out, int M, int P, int KT, int GM, int GP, Extra e) { \
    product<POST, m, p>(Y, W, out, M, P, KT, GM, GP, e); \
  }
#define SHAPES(name, POST) PRODUCT(name, POST, 2, 2) PRODUCT(name, POST, 3, 2) PRODUCT(name, POST, 4, 2)
SHAPES(linear, LINEAR) SHAPES(gelu, GELU) SHAPES(qkv, QKV) SHAPES(qkv_split, QKV_SPLIT)

// ---- attention -----------------------------------------------------------------------------------------------------------------
// One warp computes one head for the 16 queries of a unit against all keys of the sequence, 64 keys at a time, normalising on the
// fly (the running maximum keeps the weights in f16 range).  Items are ordered by head, so that the warps of a block mostly share
// keys and values; the host distributes them over the blocks by cost.
#define LOG2E_8 0.18033688011112042f            // log2(e) / sqrt(64)
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }

template <bool SPLIT>
DEV void attend(const uint4* qkv, const uint4* key_offset, uint4* out, const Batch* batch, int head, int unit) {
  const int lane = threadIdx.x & 31, p = lane & 3, stride = 3 * TILES * 32;
  const Seq s = batch->seq[batch->cell_seq[unit >> 1]];
  const uint4 *own = qkv + ((size_t)unit * 3 * TILES + head * 4) * 32 + lane, *keys = qkv + ((size_t)(s.start >> 4) * 3 * TILES + TILES + head * 4) * 32 + lane;
  const uint4 *values = keys + TILES * 32, *offsets = key_offset + (s.start >> 4) * 4 * 32 + lane;
  const int units = (s.len + 15) >> 4;
  uint4 q[4];
#pragma unroll
  for (int d = 0; d < 4; d++) q[d] = own[d * 32];
  float4 o[8] = {};
  float2 top = {-INF_F, -INF_F}, sum = {0.f, 0.f};                              // rows r and r + 8
  for (int j = 0; j < units; j += 4) {
    const uint4 *k = keys + (size_t)j * stride, *l = values + (size_t)j * stride;
    if (j + 4 < units) {                                                        // L1 lines of the next round
#pragma unroll
      for (int e = 0; e < 4; e++) {
        u32 a, b;
        const size_t at = (4 + e) * stride + lane * 3;                          // 4 tiles of 512 bytes in steps of 64 bytes
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(a) : "l"(k + at));
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(b) : "l"(l + at));
      }
    }
    float4 v[4][2];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      const float4 none = {-INF_F, -INF_F, -INF_F, -INF_F}, zero = {0.f, 0.f, 0.f, 0.f};
      const int first = (j + e) * 16;
      v[e][0] = v[e][1] = first < s.len ? zero : none;
      if (first >= s.len) continue;
#pragma unroll
      for (int d = 0; d < 4; d++) {
        const uint4 b = k[e * stride + d * 32];
        mma(v[e][0], q[d], make_uint2(b.x, b.z));
        mma(v[e][1], q[d], make_uint2(b.y, b.w));
      }
      if (SPLIT) {
#pragma unroll
        for (int d = 0; d < 4; d++) {
          const uint4 b = offsets[((j + e) * 4 + d) * 32];
          mma(v[e][0], q[d], make_uint2(b.x, b.z));
          mma(v[e][1], q[d], make_uint2(b.y, b.w));
        }
      }
      if (first + 16 > s.len) {                                                 // keys past the end
#pragma unroll
        for (int n = 0; n < 2; n++) {
          const int t = first + n * 8 + 2 * p;
          if (t >= s.len) v[e][n].x = v[e][n].z = -INF_F;
          if (t + 1 >= s.len) v[e][n].y = v[e][n].w = -INF_F;
        }
      }
    }
    float2 m = top;
#pragma unroll
    for (int i = 0; i < 8; i++) { const float4 x = v[i >> 1][i & 1]; m.x = fmaxf(m.x, fmaxf(x.x, x.y)); m.y = fmaxf(m.y, fmaxf(x.z, x.w)); }
#pragma unroll
    for (int d = 1; d < 4; d <<= 1) { m.x = fmaxf(m.x, __shfl_xor_sync(0xffffffffu, m.x, d)); m.y = fmaxf(m.y, __shfl_xor_sync(0xffffffffu, m.y, d)); }
    const float2 f = {ex2((top.x - m.x) * LOG2E_8), ex2((top.y - m.y) * LOG2E_8)};
    top = m;
    sum.x *= f.x; sum.y *= f.y;
#pragma unroll
    for (int i = 0; i < 8; i++) { o[i].x *= f.x; o[i].y *= f.x; o[i].z *= f.y; o[i].w *= f.y; }
    uint4 w[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      float4 x[2];
#pragma unroll
      for (int n = 0; n < 2; n++) {
        const float4 z = v[e][n];
        x[n] = make_float4(ex2((z.x - m.x) * LOG2E_8), ex2((z.y - m.x) * LOG2E_8), ex2((z.z - m.y) * LOG2E_8), ex2((z.w - m.y) * LOG2E_8));
        sum.x += x[n].x + x[n].y; sum.y += x[n].z + x[n].w;
      }
      w[e] = make_uint4(pack2(x[0].x, x[0].y), pack2(x[0].z, x[0].w), pack2(x[1].x, x[1].y), pack2(x[1].z, x[1].w));
    }
    uint2 d[8] = {};
#pragma unroll
    for (int e = 0; e < 4; e++) {
      if (j + e >= units) continue;
#pragma unroll
      for (int c = 0; c < 4; c++) {
        const uint4 b = l[e * stride + c * 32];
        mma16(d[2 * c], w[e], b.x, b.z);
        mma16(d[2 * c + 1], w[e], b.y, b.w);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; i++) drain(&o[i].x, d[i]);
  }
#pragma unroll
  for (int d = 1; d < 4; d <<= 1) { sum.x += __shfl_xor_sync(0xffffffffu, sum.x, d); sum.y += __shfl_xor_sync(0xffffffffu, sum.y, d); }
  const float2 n = {1.f / sum.x, 1.f / sum.y};
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const float4 a = o[2 * c], b = o[2 * c + 1];
    out[((size_t)unit * TILES + head * 4 + c) * 32 + lane] =
        make_uint4(pack2(a.x * n.x, a.y * n.x), pack2(a.z * n.y, a.w * n.y), pack2(b.x * n.x, b.y * n.x), pack2(b.z * n.y, b.w * n.y));
  }
}

template <bool SPLIT>
DEV void attention(const uint4* qkv, const uint4* key_offset, uint4* out, const Batch* batch) {
  const int lane = threadIdx.x & 31, last = batch->attention[SPLIT][blockIdx.x + 1], U = batch->cells * 2;
  __shared__ int claimed;
  if (threadIdx.x == 0) claimed = batch->attention[SPLIT][blockIdx.x];
  __syncthreads();
  for (;;) {
    int item = 0;
    if (lane == 0) item = atomicAdd(&claimed, 1);
    item = __shfl_sync(0xffffffffu, item, 0);
    if (item >= last) break;
    if (SPLIT && item < U) attend<true>(qkv, key_offset, out, batch, 0, item);
    else attend<false>(qkv, key_offset, out, batch, item / U, item % U);
  }
}
extern "C" __global__ void flow_attention(const uint4* qkv, const uint4* key_offset, uint4* out, const Batch* batch) { attention<false>(qkv, key_offset, out, batch); }
extern "C" __global__ void flow_attention_split(const uint4* qkv, const uint4* key_offset, uint4* out, const Batch* batch) { attention<true>(qkv, key_offset, out, batch); }

// ---- element-wise ----------------------------------------------------------------------------------------------------------------
// x += gate * (o + bias);  y = LayerNorm(x) * scale.   One warp handles tokens r and r + 8 of a unit.
extern "C" __global__ void flow_norm(float4* x, const uint4* o, uint4* y, const float2* bias, const float2* gate, const float2* scale, int M) {
  const int lane = threadIdx.x & 31, pair = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), unit = pair >> 3, p = lane & 3;
  if (unit >= M) return;
  const size_t at = ((size_t)unit * TILES + (lane >> 2)) * 32 + (pair & 7) * 4 + p;   // tiles (lane >> 2) + 8 j
  const int ch = (lane >> 2) * 8 + p;                                                 // channel / 2
  float4 v[8][2];
  float m0 = 0.f, m1 = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const size_t a = at + j * 256;
#pragma unroll
    for (int h = 0; h < 2; h++) v[j][h] = x[2 * a + h];
    if (o) {
      const uint4 q = o[a];
      const u32 w[2][2] = {{q.x, q.y}, {q.z, q.w}};
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const float2 g = gate[ch + j * 64 + h * 4], b = bias[ch + j * 64 + h * 4];
        v[j][h].x += g.x * (lo2f(w[h][0]) + b.x); v[j][h].y += g.y * (hi2f(w[h][0]) + b.y);
        v[j][h].z += g.x * (lo2f(w[h][1]) + b.x); v[j][h].w += g.y * (hi2f(w[h][1]) + b.y);
        x[2 * a + h] = v[j][h];
      }
    }
#pragma unroll
    for (int h = 0; h < 2; h++) { m0 += v[j][h].x + v[j][h].y; m1 += v[j][h].z + v[j][h].w; }
  }
  m0 = wsum(m0) * (1.f / DIM); m1 = wsum(m1) * (1.f / DIM);
  float e0 = 0.f, e1 = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    float4& z = v[i >> 1][i & 1];
    z.x -= m0; z.y -= m0; z.z -= m1; z.w -= m1;
    e0 += z.x * z.x + z.y * z.y; e1 += z.z * z.z + z.w * z.w;
  }
  e0 = rsqrtf(wsum(e0) * (1.f / DIM) + 1e-6f); e1 = rsqrtf(wsum(e1) * (1.f / DIM) + 1e-6f);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float2 s0 = scale[ch + j * 64], s1 = scale[ch + j * 64 + 4];
    const float4 a = v[j][0], b = v[j][1];
    y[at + j * 256] = make_uint4(pack2(a.x * e0 * s0.x, a.y * e0 * s0.y), pack2(a.z * e1 * s0.x, a.w * e1 * s0.y),
                                 pack2(b.x * e0 * s1.x, b.y * e0 * s1.y), pack2(b.z * e1 * s1.x, b.w * e1 * s1.y));
  }
}

// ---- input: projection of the state and convolutional position embedding -------------------------------------------------------------
// h = x_t[frame] Wx + (static[frame] or, for the unconditional branch, the bias alone), also as f16.  One warp: 16 tokens x 64 channels.
extern "C" __global__ void flow_embed(const float4* xt, const float4* wx, const float2* fixed, const float2* bias, float4* h, uint4* h16, const Batch* batch, int M) {
  const int lane = threadIdx.x & 31, i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), unit = i >> 4, tile = (i & 15) * 4, r = lane >> 2, p = lane & 3;
  if (unit >= M) return;
  const Seq s = batch->seq[batch->cell_seq[unit >> 1]];
  const int at[2] = {unit * 16 + r - s.start, unit * 16 + r + 8 - s.start};
  float4 f[2][4] = {};
  if (at[0] < s.len) {
    const float4 *x0 = xt + (s.frame + at[0]) * 20, *x1 = xt + (s.frame + (at[1] < s.len ? at[1] : at[0])) * 20;
#pragma unroll 2
    for (int k = 0; k < 20; k++) {
      const float4 a = x0[k], b = x1[k];
      const float u[2][4] = {{a.x, a.y, a.z, a.w}, {b.x, b.y, b.z, b.w}};
#pragma unroll
      for (int c = 0; c < 4; c++)
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const float4 w = wx[((tile + c) * 80 + k * 4 + e) * 4 + p];
#pragma unroll
          for (int t = 0; t < 2; t++) { f[t][c].x += u[t][e] * w.x; f[t][c].y += u[t][e] * w.y; f[t][c].z += u[t][e] * w.z; f[t][c].w += u[t][e] * w.w; }
        }
    }
  }
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const int ch = (tile + c) * 8 + p;
#pragma unroll
    for (int t = 0; t < 2; t++) {
      if (at[t] < s.len) {
        const float2* a = s.cond ? fixed + (size_t)(s.frame + at[t]) * (DIM / 2) : bias;
        const float2 u = a[ch], v = a[ch + 4];
        f[t][c].x += u.x; f[t][c].y += u.y; f[t][c].z += v.x; f[t][c].w += v.y;
      } else {
        f[t][c] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    const float4 a = f[0][c], b = f[1][c];
    const size_t to = ((size_t)unit * TILES + tile + c) * 32 + lane;
    h[2 * to] = make_float4(a.x, a.y, b.x, b.y);
    h[2 * to + 1] = make_float4(a.z, a.w, b.z, b.w);
    h16[to] = make_uint4(pack2(a.x, a.y), pack2(b.x, b.y), pack2(a.z, a.w), pack2(b.z, b.w));
  }
}

// Causal convolution with 31 taps in 16 groups of 64 channels: out = mish(conv(in) + bias), f16, or h + mish(...), f32.
// One warp: 16 tokens of one group.  W: [1024 outputs][31 taps x 64 inputs].  Tokens before the start of the sequence count as zero.
template <bool LAST>
DEV void conv(const uint4* in, const uint4* W, const float2* bias, const float4* h, void* out, const Batch* batch, int M) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, p = lane & 3, items = M * 16;
  const int last = (long long)items * (blockIdx.x + 1) / gridDim.x;
  for (int i = (long long)items * blockIdx.x / gridDim.x + warp; i < last; i += blockDim.x >> 5) {
    const int unit = i % M, tile = i / M * 4, start = batch->seq[batch->cell_seq[unit >> 1]].start;
    float f[4][8] = {};
    uint4 a[2][4], b[2][4][4];                                                    // operands of this tap and the next: input, weights
    auto load = [&](int buf, int t) {
      const int n0 = unit * 16 + r - 30 + t, n1 = n0 + 8;
      const uint4* a0 = in + ((size_t)(n0 >= start ? n0 >> 4 : 0) * TILES + tile) * 32 + (n0 & 7) * 4 + p;
      const uint4* a1 = in + ((size_t)(n1 >= start ? n1 >> 4 : 0) * TILES + tile) * 32 + (n1 & 7) * 4 + p;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const uint4 u = a0[k * 32], v = a1[k * 32];
        a[buf][k].x = n0 < start ? 0 : n0 & 8 ? u.y : u.x; a[buf][k].z = n0 < start ? 0 : n0 & 8 ? u.w : u.z;
        a[buf][k].y = n1 < start ? 0 : n1 & 8 ? v.y : v.x; a[buf][k].w = n1 < start ? 0 : n1 & 8 ? v.w : v.z;
#pragma unroll
        for (int c = 0; c < 4; c++) b[buf][k][c] = W[((size_t)(tile + c) * 124 + t * 4 + k) * 32 + lane];
      }
    };
    auto multiply = [&](int buf) {
      uint2 d[8] = {};
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int c = 0; c < 4; c++) { mma16(d[2 * c], a[buf][k], b[buf][k][c].x, b[buf][k][c].z); mma16(d[2 * c + 1], a[buf][k], b[buf][k][c].y, b[buf][k][c].w); }
#pragma unroll
      for (int c = 0; c < 4; c++) { drain(f[c], d[2 * c]); drain(f[c] + 4, d[2 * c + 1]); }
    };
    load(0, 0);
    for (int t = 0; t < 32; t += 2) {
      if (t < 30) load(1, t + 1);
      multiply(0);
      if (t == 30) break;
      load(0, t + 2);
      multiply(1);
    }
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const float2 b0 = bias[(tile + c) * 8 + p], b1 = bias[(tile + c) * 8 + p + 4];
      float* g = f[c];
      g[0] = mish(g[0] + b0.x); g[1] = mish(g[1] + b0.y); g[2] = mish(g[2] + b0.x); g[3] = mish(g[3] + b0.y);
      g[4] = mish(g[4] + b1.x); g[5] = mish(g[5] + b1.y); g[6] = mish(g[6] + b1.x); g[7] = mish(g[7] + b1.y);
      const size_t to = ((size_t)unit * TILES + tile + c) * 32 + lane;
      if (LAST) {
        const float4 u = h[2 * to], v = h[2 * to + 1];
        ((float4*)out)[2 * to] = make_float4(u.x + g[0], u.y + g[1], u.z + g[2], u.w + g[3]);
        ((float4*)out)[2 * to + 1] = make_float4(v.x + g[4], v.y + g[5], v.z + g[6], v.w + g[7]);
      } else {
        ((uint4*)out)[to] = pack8(g);
      }
    }
  }
}
extern "C" __global__ void flow_conv1(const uint4* in, const uint4* W, const float2* bias, const float4* h, void* out, const Batch* batch, int M) { conv<false>(in, W, bias, h, out, batch, M); }
extern "C" __global__ void flow_conv2(const uint4* in, const uint4* W, const float2* bias, const float4* h, void* out, const Batch* batch, int M) { conv<true>(in, W, bias, h, out, batch, M); }

// ---- output ------------------------------------------------------------------------------------------------------------------------
// Last residual update, v = LayerNorm(x) * scale @ W + shift for both branches, classifier-free guidance and Euler step.  One warp per
// frame.  Guidance is applied before the projection, which is linear.
extern "C" __global__ void flow_euler(float* xt, const float4* x, const uint4* o, const float2* bias, const float2* gate, const float2* scale, const float4* W,
                                      const float* shift, const Batch* batch, float dt) {
  const int lane = threadIdx.x & 31, f = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), p = lane & 3, ch = (lane >> 2) * 8 + p;
  if (f >= batch->frames) return;
  float4 z[8] = {};
#pragma unroll
  for (int branch = 0; branch < 2; branch++) {
    const int n = batch->token[branch][f], half = n >> 3 & 1;
    const size_t at = ((size_t)(n >> 4) * TILES + (lane >> 2)) * 32 + (n & 7) * 4 + p;
    float4 v[8];
    float m = 0.f, e = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const size_t a = at + j * 256;
      const float4 u0 = x[2 * a], u1 = x[2 * a + 1];
      const uint4 q = o[a];
      const u32 w0 = half ? q.y : q.x, w1 = half ? q.w : q.z;
      const float2 g0 = gate[ch + j * 64], g1 = gate[ch + j * 64 + 4], b0 = bias[ch + j * 64], b1 = bias[ch + j * 64 + 4];
      v[j].x = (half ? u0.z : u0.x) + g0.x * (lo2f(w0) + b0.x); v[j].y = (half ? u0.w : u0.y) + g0.y * (hi2f(w0) + b0.y);
      v[j].z = (half ? u1.z : u1.x) + g1.x * (lo2f(w1) + b1.x); v[j].w = (half ? u1.w : u1.y) + g1.y * (hi2f(w1) + b1.y);
      m += v[j].x + v[j].y + v[j].z + v[j].w;
    }
    m = wsum(m) * (1.f / DIM);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      v[j].x -= m; v[j].y -= m; v[j].z -= m; v[j].w -= m;
      e += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
    }
    e = rsqrtf(wsum(e) * (1.f / DIM) + 1e-6f) * (branch == 0 ? 1.f + 0.7f : -0.7f);
#pragma unroll
    for (int j = 0; j < 8; j++) { z[j].x += e * v[j].x; z[j].y += e * v[j].y; z[j].z += e * v[j].z; z[j].w += e * v[j].w; }
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float2 s0 = scale[ch + j * 64], s1 = scale[ch + j * 64 + 4];
    z[j].x *= s0.x; z[j].y *= s0.y; z[j].z *= s1.x; z[j].w *= s1.y;
  }
  for (int c = 0; c < 80; c++) {
    float v = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) { const float4 w = W[(c * 8 + j) * 32 + lane]; v += z[j].x * w.x + z[j].y * w.y + z[j].z * w.z + z[j].w * w.w; }
    v = wsum(v);
    if ((c & 31) == lane) xt[f * 80 + c] += dt * (v + shift[c]);
  }
}
