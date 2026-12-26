// CosyVoice3 speech LM (Qwen2, 24 x 896) -- one CUDA kernel per dependent stage, captured into CUDA graphs.
//
// A "row" is one token position being processed: a decode row carries the last sampled token of a sequence, a prefill row
// carries one prompt token.  Rows are independent columns of every matrix product, all summation orders are fixed, and
// residuals stay in fp32, so the result for a row is bitwise independent of what else is in the batch.
//
// Weights are block-scaled integers: 64-column groups share one fp16 scale per output row.  Integers up to 11 bits are
// exact in fp16, products run on tensor cores with fp32 accumulation, and the scale is applied in fp32.
//
// A decode step is a chain of ~120 kernels (~150 with the draft network) that last one to a few microseconds each, so
// latency is everything: a memory round trip costs as much as the arithmetic of a whole stage.  Every kernel therefore
// requests all of its operands up front and has exactly one dependent phase after its block-wide reduction.
//
// Speculation.  The weights streaming from DRAM set the pace, so a few more rows take hardly longer.  A small draft network therefore
// guesses the next K tokens, and a pass computes the last token and the guesses as K + 1 rows of the same sequence.  The token that
// sampling picks is a function of seed, position and probabilities, so a guess is right if and only if it equals the pick of the row
// before it, and the sequence that comes out is bit for bit the one that K = 0 produces.
#include "common.h"

#define D 896          // hidden size
#define DT 56          // hidden size in tiles of 16
#define NKV 2          // key/value heads (7 query heads each)
#define V 6761         // speech vocabulary: 6561 codes + 200 control ids
#define VPAD 6768
#define SPEECH 6561    // ids >= SPEECH are stop tokens
#define TOPK 25
#define TOPP 0.8f
#define RAS_WIN 10
#define EPS 1e-6f
#define MAX_ROWS 64
#define GUESSES 7      // at most
#define TAPS 3         // layers whose output the draft network sees

struct Mat { const uint2* w; const u32* lo; const u16* s; };   // high plane, optional low-bit plane, scales

struct Row {             // mirrored by ROW in lm.py
  int slot, pos;         // cache slot (-1: idle row), position being computed
  int tok;               // input token (speech vocabulary), or -1 to read `upload`
  int n;                 // tokens generated so far
  int min_len, max_len;
  u32 seed_lo, seed_hi;
  int recent[RAS_WIN];   // the last generated tokens, as a ring indexed by n
  int from;              // row of the last pass that made `tok`, for the draft network (-1: there is none)
  int pad;
};


// ---- matrix products --------------------------------------------------------------------------------------------------------
#if WBITS == 8
DEV uint4 unpack(uint2 w, u32) {  // bytes hold v + 128; 0x6400 | u is exactly 1024 + u in fp16
  const u32 m = 0x00FF00FFu, e = 0x64006400u, off = 0xE480E480u;  // -1152.0
  uint4 a;
  a.x = hadd2((w.x & m) | e, off);
  a.y = hadd2(((w.x >> 8) & m) | e, off);
  a.z = hadd2((w.y & m) | e, off);
  a.w = hadd2(((w.y >> 8) & m) | e, off);
  return a;
}
#elif WBITS == 10
DEV uint4 unpack(uint2 w, u32 l) {  // 10-bit unsigned u = v + 512: 8 high bits in w, 2 low bits in l
  const u32 m = 0x03FC03FCu, n = 0x00030003u, e = 0x64006400u, off = 0xE600E600u;  // -1536.0
  l = (l | (l << 8)) & 0x00FF00FFu;  // even pairs in the low half, odd pairs in the high half
  uint4 a;
  a.x = hadd2(((w.x << 2) & m) | (l & n) | e, off);
  a.y = hadd2(((w.x >> 6) & m) | ((l >> 2) & n) | e, off);
  a.z = hadd2(((w.y << 2) & m) | ((l >> 4) & n) | e, off);
  a.w = hadd2(((w.y >> 6) & m) | ((l >> 6) & n) | e, off);
  return a;
}
#endif

// The operands one warp needs to multiply a 16 x 64 weight group with NBT * 8 rows.  X says how many of the four input
// tiles are requested together with the weights; the remaining ones are fetched when needed, to save registers.
template <int NBT, int X>
struct Group {
  uint2 w[4], x[X][NBT];
  u32 lo[4];
  u16 s0, s1;
  const uint2* px;

  DEV void load(const Mat& M, int rt, int G, int g, const uint2* in) {
    const int lane = threadIdx.x & 31, r = frag_row(lane);
    const size_t k = (size_t)rt * G + g;
    px = in + g * 4 * NBT * 32 + lane;
#pragma unroll
    for (int t = 0; t < 4; t++) {
      w[t] = M.w[k * 128 + t * 32 + lane];
#if WBITS == 10
      lo[t] = ((const u16*)M.lo)[k * 128 + t * 32 + lane];
#else
      lo[t] = 0;
#endif
    }
#pragma unroll
    for (int t = 0; t < X; t++) load_x(t);
    s0 = M.s[k * 16 + r];
    s1 = M.s[k * 16 + r + 8];
  }
  DEV void load_x(int t) {
#pragma unroll
    for (int bt = 0; bt < NBT; bt++) x[t % X][bt] = px[(t * NBT + bt) * 32];
  }
  DEV void add_product(float4 (&acc)[NBT]) {
    float4 c[NBT];
#pragma unroll
    for (int bt = 0; bt < NBT; bt++) c[bt] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int t = 0; t < 4; t++) {
      const uint4 a = unpack(w[t], lo[t]);
#pragma unroll
      for (int bt = 0; bt < NBT; bt++) mma(c[bt], a, x[t % X][bt]);
      if (t + X < 4) load_x(t + X);
    }
    const float f0 = h2f(s0), f1 = h2f(s1);
#pragma unroll
    for (int bt = 0; bt < NBT; bt++) {
      acc[bt].x += c[bt].x * f0; acc[bt].y += c[bt].y * f0;
      acc[bt].z += c[bt].z * f1; acc[bt].w += c[bt].w * f1;
    }
  }
};

// Partial sums live in dynamic shared memory: [CH][NBT][32], up to 76 KB for the widest batches.
extern __shared__ float4 shm[];
#define PARTIALS float4 (*part)[NBT][32] = (float4 (*)[NBT][32])shm

// Row tile `rt` times the whole batch, as CH partial sums over GC column groups each; to be followed by __syncthreads().
// The summation tree depends on CH and GC only -- not on the number of warps, which varies with the batch bucket -- so
// results do not depend on the bucket.  DEPTH column groups are in flight at a time.
template <int NBT, int CH, int GC, int DEPTH = 1>
DEV void partials(const Mat& M, int rt, const uint2* in) {
  PARTIALS;
  constexpr int X = NBT <= 2 ? 4 : NBT == 4 ? 2 : 1;
  const int lane = threadIdx.x & 31;
  for (int ch = threadIdx.x >> 5; ch < CH; ch += blockDim.x >> 5) {
    float4 acc[NBT];
#pragma unroll
    for (int bt = 0; bt < NBT; bt++) acc[bt] = make_float4(0.f, 0.f, 0.f, 0.f);
    Group<NBT, X> g[DEPTH];
#pragma unroll
    for (int i = 0; i < DEPTH; i++) g[i].load(M, rt, CH * GC, ch * GC + i, in);
#pragma unroll
    for (int i = 0; i < GC; i++) {
      g[i % DEPTH].add_product(acc);
      if (i + DEPTH < GC) g[i % DEPTH].load(M, rt, CH * GC, ch * GC + i + DEPTH, in);
    }
#pragma unroll
    for (int bt = 0; bt < NBT; bt++) part[ch][bt][lane] = acc[bt];
  }
}
template <int NBT, int CH>
DEV float4 total(int bt) {
  PARTIALS;
  const int lane = threadIdx.x & 31;
  float4 v = part[0][bt][lane];
#pragma unroll
  for (int ch = 1; ch < CH; ch++) {
    const float4 p = part[ch][bt][lane];
    v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
  }
  return v;
}

// ---- RMS norm ------------------------------------------------------------------------------------------------------------
// The stage that writes a residual leaves the sum of squares of each 16-element tile in pn[56][rows].  Consumers fetch them
// along with their weights, fold them over W warps, and only scale the *result* of their product by the inverse norm.
template <int NBT, int W>
struct Norm {
  static constexpr int R = DT / (4 * W);
  float v[R][NBT];
  DEV void load(const float* pn) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < R; i++)
#pragma unroll
      for (int bt = 0; bt < NBT; bt++) v[i][bt] = pn[(((i * W + warp) * 4 + (lane >> 3)) * NBT + bt) * 8 + (lane & 7)];
  }
  DEV void fold(float (*s)[NBT][8]) {                                // before the barrier
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int bt = 0; bt < NBT; bt++) {
      float a = v[0][bt];
#pragma unroll
      for (int i = 1; i < R; i++) a += v[i][bt];
      a += __shfl_xor_sync(0xffffffffu, a, 8);
      a += __shfl_xor_sync(0xffffffffu, a, 16);
      if (lane < 8) s[warp][bt][lane] = a;
    }
  }
  DEV static float inverse(const float (*s)[NBT][8], int b) {        // after the barrier
    float a = s[0][b >> 3][b & 7];
#pragma unroll
    for (int w = 1; w < W; w++) a += s[w][b >> 3][b & 7];
    return rsqrtf(a * (1.f / D) + EPS);
  }
};

DEV void put_x(u16* x, int NBT, int kt, int k, int b, float v) {
  x[(kt * NBT + (b >> 3)) * 128 + b_half(k, b & 7)] = f2h(v);
}

// ---- stage 0: input embedding of a row ---------------------------------------------------------------------------------
struct Inputs { uint2* x; float* xr; float* pn; float2* rr; };      // residual (fp16 operand tiles, fp32), norms, rotary factors

// Called by a whole block of 256 or 512 threads.  value(d): element d of the row
template <class F>
DEV void load_row(const Inputs& in, int NBT, int b, F value) {
  const int lane = threadIdx.x & 31;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = value(d);
    in.xr[b * D + d] = v;
    put_x((u16*)in.x, NBT, d >> 4, d & 15, b, v);
    float s = v * v;
#pragma unroll
    for (int k = 1; k < 16; k <<= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if ((lane & 15) == 0) in.pn[(d >> 4) * NBT * 8 + b] = s;
  }
}
DEV void load_embedding(const Inputs& in, int NBT, int b, const float* e, const float2* rope) {
  if (threadIdx.x < 32) in.rr[b * 32 + threadIdx.x] = rope[threadIdx.x];
  load_row(in, NBT, b, [&](int d) { return e[d]; });
}
// 1 / rms of a row, for all threads of a block; ends with a barrier, so `pn` may be overwritten afterwards.
DEV float inverse_norm(const float* pn, int NBT, int b) {
  __shared__ float part[2];
  const int t = threadIdx.x, lane = t & 31;
  if (t < 64) {
    float s = t < DT ? pn[t * NBT * 8 + b] : 0.f;
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    if (lane == 0) part[t >> 5] = s;
  }
  __syncthreads();
  const float inv = rsqrtf((part[0] + part[1]) * (1.f / D) + EPS);
  __syncthreads();
  return inv;
}
template <int NBT>
DEV void embed(const Inputs& in, const Row* row, const float* emb, const float* upload, const float2* rope) {
  const int b = blockIdx.x, slot = row[b].slot, t = row[b].tok, pos = row[b].pos;
  if (slot >= 0) load_embedding(in, NBT, b, t >= 0 ? emb + t * D : upload + b * D, rope + pos * 32);
}

// ---- stage 1: norm + q,k,v projections + rotary + cache write ------------------------------------------------------------
// kv points at this layer's cache: [slot][NKV][k, v][tiles][4][32]
template <int NBT>
DEV void qkv(const Mat& M, const float* bias, const Inputs& in, const Row* row, uint2* xq, uint4* kv, int tiles) {
  __shared__ float ns[14][NBT][8];
  const int rt = blockIdx.x, bt = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane), p = rt & 3;
  const bool last = bt < NBT;                                         // these warps finish the job; blocks have at least NBT warps
  float2 bi = make_float2(0.f, 0.f), cs[2];
  int2 at[2];
  if (last) {
    bi.x = bias[rt * 16 + r]; bi.y = bias[rt * 16 + r + 8];
#pragma unroll
    for (int j = 0; j < 2; j++) {
      at[j] = *(const int2*)(row + bt * 8 + col + j);
      cs[j] = in.rr[(bt * 8 + col + j) * 32 + p * 8 + r];
    }
  }
  Norm<NBT, 14> norm;
  norm.load(in.pn);
  partials<NBT, 14, 1>(M, rt, in.x);
  norm.fold(ns);
  __syncthreads();
  if (!last) return;
  const float4 v = total<NBT, 14>(bt);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int b = bt * 8 + col + j, slot = at[j].x, pos = at[j].y, pr = pos & 15;
    if (slot < 0) continue;
    const float inv = Norm<NBT, 14>::inverse(ns, b);
    float lo = (j ? v.y : v.x) * inv + bi.x, hi = (j ? v.w : v.z) * inv + bi.y;
    if (rt < 64) {
      const float a = lo * cs[j].x - hi * cs[j].y;
      hi = hi * cs[j].x + lo * cs[j].y;
      lo = a;
    }
    if (rt < 56) {
      const int h = rt >> 2;
      u16* q = (u16*)(xq + ((b * NKV + h / 7) * 4 + p) * 32);
      q[b_half(r, h % 7)] = f2h(lo * 0.125f);                        // 1/sqrt(64) folded into the query (exact)
      q[b_half(r + 8, h % 7)] = f2h(hi * 0.125f);
      if (h % 7 == 0) { q[b_half(r, 7)] = 0; q[b_half(r + 8, 7)] = 0; }  // unused 8th column
    } else {
      const int kvh = (rt >> 2) & 1, is_v = rt >= 64;
      u16* k = (u16*)(kv + ((((size_t)slot * NKV + kvh) * 2 + is_v) * tiles + (pos >> 4)) * 128 + p * 32);
      if (is_v) { k[a_half(r, pr)] = f2h(lo); k[a_half(r + 8, pr)] = f2h(hi); }
      else      { k[a_half(pr, r)] = f2h(lo); k[a_half(pr, r + 8)] = f2h(hi); }
    }
  }
}

// ---- stage 2: attention of 7 query heads over one key/value head ----------------------------------------------------------
struct KV { uint4 k[4], v[4]; };
DEV void load_kv(KV& t, const uint4* K, int tiles, int pt) {
#pragma unroll
  for (int p = 0; p < 4; p++) t.k[p] = K[(pt * 4 + p) * 32];
#pragma unroll
  for (int p = 0; p < 4; p++) t.v[p] = K[((tiles + pt) * 4 + p) * 32];
}
template <int NBT>
DEV void attn(const uint2* xq, const uint4* kv, const Row* row, uint2* xo, int tiles) {
  constexpr int W = 16;
  __shared__ float4 so[W][4][32];
  __shared__ float2 sm[W][4], sl[W][4];
  __shared__ u32 sp[W][32][2];
  const int b = blockIdx.x >> 1, kvh = blockIdx.x & 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), kp = lane & 3;
  uint2 q[4];
#pragma unroll
  for (int p = 0; p < 4; p++) q[p] = xq[((b * NKV + kvh) * 4 + p) * 32 + lane];
  const int2 at = *(const int2*)(row + b);
  if (at.x < 0) return;
  const int T = at.y + 1, npt = (T + 15) >> 4, nw = npt < W ? npt : W;
  const uint4* K = kv + ((size_t)at.x * NKV + kvh) * 2 * tiles * 128 + lane;
  float4 o[4];
#pragma unroll
  for (int p = 0; p < 4; p++) o[p] = make_float4(0.f, 0.f, 0.f, 0.f);
  float m0 = -INF_F, m1 = -INF_F, l0 = 0.f, l1 = 0.f;
  if (warp < npt) {
    KV cur;
    load_kv(cur, K, tiles, warp);
    for (int pt = warp; pt < npt; pt += W) {
      KV next;
      if (pt + W < npt) load_kv(next, K, tiles, pt + W);
      float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int p = 0; p < 4; p++) mma(s, cur.k[p], q[p]);
      if (pt * 16 + r >= T) s.x = s.y = -INF_F;
      if (pt * 16 + r + 8 >= T) s.z = s.w = -INF_F;
      const float n0 = fmaxf(m0, max_rows(fmaxf(s.x, s.z))), n1 = fmaxf(m1, max_rows(fmaxf(s.y, s.w)));
      const float f0 = expf(m0 - n0), f1 = expf(m1 - n1);
      m0 = n0; m1 = n1;
      const float px = expf(s.x - n0), py = expf(s.y - n1), pz = expf(s.z - n0), pw = expf(s.w - n1);
      l0 = l0 * f0 + (px + pz);
      l1 = l1 * f1 + (py + pw);
#pragma unroll
      for (int p = 0; p < 4; p++) { o[p].x *= f0; o[p].y *= f1; o[p].z *= f0; o[p].w *= f1; }
      u16* t = (u16*)sp[warp];                                       // transpose (position, head) -> tensor-core B layout
      t[b_half(r, kp * 2)] = f2h(px); t[b_half(r, kp * 2 + 1)] = f2h(py);
      t[b_half(r + 8, kp * 2)] = f2h(pz); t[b_half(r + 8, kp * 2 + 1)] = f2h(pw);
      __syncwarp();
      const uint2 pb = make_uint2(sp[warp][lane][0], sp[warp][lane][1]);
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 4; p++) mma(o[p], cur.v[p], pb);
      cur = next;
    }
    l0 = sum_rows(l0); l1 = sum_rows(l1);
    if (r == 0) sm[warp][kp] = make_float2(m0, m1);
  }
  __syncthreads();
  if (warp < nw) {                                                   // bring all warps to the common maximum
    float M0 = m0, M1 = m1;
#pragma unroll 4
    for (int w = 0; w < nw; w++) { const float2 m = sm[w][kp]; M0 = fmaxf(M0, m.x); M1 = fmaxf(M1, m.y); }
    const float f0 = expf(m0 - M0), f1 = expf(m1 - M1);
#pragma unroll
    for (int p = 0; p < 4; p++) so[warp][p][lane] = make_float4(o[p].x * f0, o[p].y * f1, o[p].z * f0, o[p].w * f1);
    if (r == 0) sl[warp][kp] = make_float2(l0 * f0, l1 * f1);
  }
  __syncthreads();
  if (warp >= 4) return;
  const int p = warp, h = kvh * 7 + kp * 2;
  float2 l = make_float2(0.f, 0.f);
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
  for (int w = 0; w < nw; w++) {
    const float4 u = so[w][p][lane];
    const float2 e = sl[w][kp];
    l.x += e.x; l.y += e.y;
    a.x += u.x; a.y += u.y; a.z += u.z; a.w += u.w;
  }
  l.x = 1.f / l.x; l.y = 1.f / l.y;
  put_x((u16*)xo, NBT, h * 4 + p, r, b, a.x * l.x);
  put_x((u16*)xo, NBT, h * 4 + p, r + 8, b, a.z * l.x);
  if (kp < 3) {
    put_x((u16*)xo, NBT, h * 4 + 4 + p, r, b, a.y * l.y);
    put_x((u16*)xo, NBT, h * 4 + 4 + p, r + 8, b, a.w * l.y);
  }
}

// ---- stages 3 and 5: projection back to the residual stream ------------------------------------------------------------------
// The result is added to the residual, or replaces it (ADD = false), and is copied to `tap` [rows][D] unless that is null.
template <int NBT, int CH, int GC, int DEPTH, bool ADD = true>
DEV void project(const Mat& M, const uint2* src, const Inputs& in, float* tap = nullptr) {
  const int rt = blockIdx.x, bt = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  const bool last = bt < NBT;                                         // blocks have at least NBT warps
  const int at = (bt * 8 + col) * D + rt * 16 + r;
  float* xr = in.xr + at;
  float4 old = make_float4(0.f, 0.f, 0.f, 0.f);
  if (last && ADD) old = make_float4(xr[0], xr[D], xr[8], xr[D + 8]);
  partials<NBT, CH, GC, DEPTH>(M, rt, src);
  __syncthreads();
  if (!last) return;
  const float4 v = total<NBT, CH>(bt);
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int b = bt * 8 + col + j;
    const float lo = j ? old.y + v.y : old.x + v.x, hi = j ? old.w + v.w : old.z + v.z;
    xr[j * D] = lo; xr[j * D + 8] = hi;
    if (tap) { tap[at + j * D] = lo; tap[at + j * D + 8] = hi; }
    put_x((u16*)in.x, NBT, rt, r, b, lo);
    put_x((u16*)in.x, NBT, rt, r + 8, b, hi);
    const float s = sum_rows(lo * lo + hi * hi);
    if (r == 0) in.pn[rt * NBT * 8 + b] = s;
  }
}

// ---- stage 4: norm + gate/up projections + SiLU gating ------------------------------------------------------------------------
template <int NBT>
DEV void gate_up(const Mat& M, const Inputs& in, uint2* xm) {
  __shared__ float ns[7][NBT][8];
  const int rt = blockIdx.x, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  Norm<NBT, 7> norm;
  norm.load(in.pn);
  partials<NBT, 7, 2>(M, rt, in.x);
  norm.fold(ns);
  __syncthreads();
  for (int bt = threadIdx.x >> 5; bt < NBT; bt += blockDim.x >> 5) {
    const float4 v = total<NBT, 7>(bt);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int b = bt * 8 + col + j;
      const float inv = Norm<NBT, 7>::inverse(ns, b), g = (j ? v.y : v.x) * inv, u = (j ? v.w : v.z) * inv;
      put_x((u16*)xm, NBT, rt >> 1, (rt & 1) * 8 + r, b, g / (1.f + expf(-g)) * u);
    }
  }
}

// ---- stage 6: final norm + speech head -----------------------------------------------------------------------------------------
template <int NBT>
DEV void head(const Mat& M, const Inputs& in, float* logits) {
  __shared__ float ns[7][NBT][8];
  const int rt = blockIdx.x, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  Norm<NBT, 7> norm;
  norm.load(in.pn);
  partials<NBT, 7, 2>(M, rt, in.x);
  norm.fold(ns);
  __syncthreads();
  for (int bt = threadIdx.x >> 5; bt < NBT; bt += blockDim.x >> 5) {
    const float4 v = total<NBT, 7>(bt);
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int b = bt * 8 + col + j;
      const float inv = Norm<NBT, 7>::inverse(ns, b);
      logits[b * VPAD + rt * 16 + r] = (j ? v.y : v.x) * inv;
      logits[b * VPAD + rt * 16 + r + 8] = (j ? v.w : v.z) * inv;
    }
  }
}

// ---- stage 7: repetition-aware sampling ------------------------------------------------------------------------------------------
DEV u32 mulhi(u32 a, u32 b) { return (u32)(((u64)a * b) >> 32); }
DEV void philox(u32 k0, u32 k1, u32 (&x)[4]) {                // Philox4x32-10
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const u32 h0 = mulhi(0xD2511F53u, x[0]), l0 = 0xD2511F53u * x[0], h1 = mulhi(0xCD9E8D57u, x[2]), l1 = 0xCD9E8D57u * x[2];
    x[0] = h1 ^ x[1] ^ k0; x[1] = l1; x[2] = h0 ^ x[3] ^ k1; x[3] = l0;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
}
// Exponential race: of all tokens the one with the smallest E / p wins, with probability proportional to p.  The noise E ~ Exp(1) of a
// token depends on nothing but seed, position n, draw and token id.  This is what makes tokens reproducible, and what lets a draft
// network with roughly the right probabilities p arrive at the same winner.
DEV float race(u32 k0, u32 k1, int n, int draw, int id, float p) {
  u32 x[4] = {(u32)n, 0x43563321u, (u32)id, 0u};
  philox(k0, k1, x);
  return -log1pf(-fminf(((float)x[draw] + 0.5f) * 2.3283064e-10f, 0.99999994f)) / p;
}

struct Best { float v; int i; };                                          // orders by value descending, then index ascending
DEV bool ahead_of(Best a, Best b) { return a.v > b.v || (a.v == b.v && a.i < b.i); }

// The next token of row b, for all threads.  512 threads; thread t owns candidates t, t + 512, ...
DEV int draw(const float* logits, const Row* row, int b, float top_p) {
  constexpr int W = 16, N = 512, K = 14, CAP = 64;                        // 512 x 14 >= 6761
  __shared__ float sv[W], tl[N], cv[CAP], pv[32];
  __shared__ int ci[CAP], rk[2][CAP], id[32], found, gi, again;
  __shared__ u32 enough[2];
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const uint4 r0 = ((const uint4*)(row + b))[0], r1 = ((const uint4*)(row + b))[1];
  const int seen = t < RAS_WIN ? row[b].recent[t] : -1;
  float e[K];
#pragma unroll
  for (int k = 0; k < K; k++) e[k] = t + k * N < V ? logits[b * VPAD + t + k * N] : -INF_F;
  const int n = (int)r0.w;
  if (n < (int)r1.x) {                                                    // no stop token before min_len
#pragma unroll
    for (int k = 0; k < K; k++) if (t + k * N >= SPEECH) e[k] = -INF_F;
  }
  // softmax without the final division: e = exp(l - max), z = sum
  float m = e[0];
#pragma unroll
  for (int k = 1; k < K; k++) m = fmaxf(m, e[k]);
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
  if (lane == 0) sv[warp] = m;
  __syncthreads();
#pragma unroll
  for (int w = 0; w < W; w++) m = fmaxf(m, sv[w]);
  __syncthreads();
  float z = 0.f;
#pragma unroll
  for (int k = 0; k < K; k++) { e[k] = e[k] <= -INF_F ? 0.f : expf(e[k] - m); z += e[k]; }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) z += __shfl_xor_sync(0xffffffffu, z, d);
  if (lane == 0) sv[warp] = z;
  __syncthreads();
  z = 0.f;
#pragma unroll
  for (int w = 0; w < W; w++) z += sv[w];
  __syncthreads();

  // Nucleus: tokens in (probability descending, id ascending) order while the mass before them is below top_p, at most top_k.
  // Only the top_k best tokens matter.  If top_k threads own a value >= th, no token below th can be among them, and because
  // ids are dealt out round robin hardly any other token passes.  The threshold is found in two rounds of 16 candidates.
  float peak = 0.f;
#pragma unroll
  for (int k = 0; k < K; k++) peak = fmaxf(peak, e[k]);
  tl[t] = peak;
  if (t == 0) { enough[0] = enough[1] = 0; found = 0; }
  __syncthreads();
  constexpr float STEP = 0.75f;                                           // log2; the coarse round spans 12 = a factor of 4096
  float coarse = 0.f, th = 0.f;
  int m2 = 0;                                                             // sorted candidates
  bool ok = true, few = false;
#pragma unroll
  for (int round = 0; round < 2; round++) {
    const float x = coarse - (round ? STEP / W : STEP) * (warp + 1), y = exp2f(x);
    int c = 0;
#pragma unroll
    for (int j = 0; j < W; j++) c += tl[j * 32 + lane] >= y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) c += __shfl_xor_sync(0xffffffffu, c, d);
    if (c >= TOPK && lane == 0) atomicOr(&enough[round], 1u << warp);
    __syncthreads();
    const int w = __ffs(enough[round]) - 1;
    if (w < 0) { few = true; coarse = -STEP * W; break; }                 // sharply peaked: fewer tokens than that matter
    coarse -= round ? STEP / W * (w + 1) : STEP * w;
  }
  th = exp2f(coarse);
  if (few) {                                                              // ... provided they hold the nucleus mass
    float c = 0.f;
#pragma unroll
    for (int k = 0; k < K; k++) c += e[k] >= th ? e[k] : 0.f;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) c += __shfl_xor_sync(0xffffffffu, c, d);
    if (lane == 0) sv[warp] = c;
    __syncthreads();
    c = 0.f;
#pragma unroll
    for (int w = 0; w < W; w++) c += sv[w];
    ok = c > top_p * 1.0001f * z;
  }
  if (ok) {
#pragma unroll
    for (int k = 0; k < K; k++) if (e[k] >= th) { const int j = atomicAdd(&found, 1); if (j < CAP) { cv[j] = e[k]; ci[j] = t + k * N; } }
    __syncthreads();
    ok = found <= CAP;
  }
  if (ok) {
    const int have = found, i = t & (CAP - 1), half = t / CAP;
    if (half < 2) {                                                       // rank = number of candidates that come first
      int r = 0;
      if (i < have) {
        const Best me = {cv[i], ci[i]};
#pragma unroll 8
        for (int j = half * CAP / 2; j < (half + 1) * CAP / 2; j++) r += j < have && ahead_of(Best{cv[j], ci[j]}, me);
      }
      rk[half][i] = r;
    }
    __syncthreads();
    if (t < have) {
      const int r = rk[0][t] + rk[1][t];
      if (r < 32) { pv[r] = cv[t]; id[r] = ci[t]; }
    }
    m2 = have < TOPK ? have : TOPK;
  } else {                                                                // degenerate distributions: extract one by one
    u32 used = 0;
    __syncthreads();
    for (; m2 < TOPK; m2++) {
      Best g = {-1.f, 0x7fffffff};
#pragma unroll
      for (int k = 0; k < K; k++) { const Best x = {(used >> k) & 1u ? -1.f : e[k], t + k * N}; if (ahead_of(x, g)) g = x; }
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const Best x = {__shfl_xor_sync(0xffffffffu, g.v, d), __shfl_xor_sync(0xffffffffu, g.i, d)};
        if (ahead_of(x, g)) g = x;
      }
      if (lane == 0) { cv[warp] = g.v; ci[warp] = g.i; }
      __syncthreads();
#pragma unroll
      for (int w = 0; w < W; w++) { const Best x = {cv[w], ci[w]}; if (ahead_of(x, g)) g = x; }
      __syncthreads();
      if (g.v <= 0.f) break;
      if ((g.i & (N - 1)) == t) used |= 1u << (g.i / N);
      if (t == 0) { pv[m2] = g.v; id[m2] = g.i; }
    }
  }
  __syncthreads();

  // First draw, from the nucleus; warp 0 decides, everyone learns the token and whether it repeats a recent one.
  if (warp == 0) {
    const float v = lane < m2 ? pv[lane] : 0.f;
    float c = v;                                                          // inclusive prefix sum
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const float u = __shfl_up_sync(0xffffffffu, c, d); if (lane >= d) c += u; }
    float before = __shfl_up_sync(0xffffffffu, c, 1);
    if (lane == 0) before = 0.f;
    const bool in = lane < m2 && before < top_p * z;
    Best g = {in ? -race(r1.z, r1.w, n, 0, id[lane], v) : -INF_F, lane};  // the winner has the largest value here
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const Best x = {__shfl_xor_sync(0xffffffffu, g.v, d), __shfl_xor_sync(0xffffffffu, g.i, d)};
      if (ahead_of(x, g)) g = x;
    }
    const int tok = id[g.i];
    const u32 rep = __ballot_sync(0xffffffffu, lane < RAS_WIN && lane < n && seen == tok);
    if (lane == 0) { gi = tok; again = rep != 0; }
  }
  __syncthreads();
  const int tok = gi;
  if (!again) return tok;
  const int none = 0x7fffffff;
  Best g = {-INF_F, none};                                                 // redraw from the full softmax without `tok`
#pragma unroll
  for (int k = 0; k < K; k++) {
    const int i = t + k * N;
    if (e[k] > 0.f && i != tok) { const Best x = {-race(r1.z, r1.w, n, 1, i, e[k]), i}; if (ahead_of(x, g)) g = x; }
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const Best x = {__shfl_xor_sync(0xffffffffu, g.v, d), __shfl_xor_sync(0xffffffffu, g.i, d)};
    if (ahead_of(x, g)) g = x;
  }
  if (lane == 0) { cv[warp] = g.v; ci[warp] = g.i; }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < W; w++) { const Best x = {cv[w], ci[w]}; if (ahead_of(x, g)) g = x; }
  return g.i == none ? tok : g.i;                                         // everything else has probability zero in fp32
}

// ---- end of a pass ------------------------------------------------------------------------------------------------------------------
struct Event { int slot, n, flags, count, tok[GUESSES + 1]; };             // what a pass did to a sequence, for lm_notify
struct Sequences { Row* row; int* out; int max_new; Event* ev; };

// Accepts the picks of sequence s up to and including the first that differs from the guess behind it.  Its rows are s (K + 1) and
// the K that follow; next(tok, pos) prepares the next pass if the sequence goes on.  Called by a whole block.
template <class F>
DEV void commit(const Sequences& q, int s, int K, const Row* rows, const int* picks, F next) {
  const int first = s * (K + 1);
  const Row r = q.row[s];
  if (r.slot < 0) { if (threadIdx.x == 0) q.ev[s].slot = -1; return; }
  int m = 0, tok = picks[first];
  while (m < K && tok < SPEECH && r.n + m + 1 < r.max_len && rows[first + m + 1].tok == tok) tok = picks[first + ++m];
  const bool stop = tok >= SPEECH;
  const int count = m + !stop, n = r.n + count, flags = stop ? 1 : n >= r.max_len ? 2 : 0;
  __syncthreads();                                                        // every thread has read what follows overwrites
  if (threadIdx.x < count) {
    const int i = threadIdx.x, v = i < m ? rows[first + i + 1].tok : tok;
    q.out[r.slot * q.max_new + r.n + i] = v;
    q.row[s].recent[(r.n + i) % RAS_WIN] = v;
    q.ev[s].tok[i] = v;
  }
  if (threadIdx.x == 0) {
    Row* w = q.row + s;
    if (flags) w->slot = -1;
    w->pos = r.pos + m + 1; w->tok = tok; w->n = n; w->from = K ? first + m : -1;
    Event* e = q.ev + s;
    e->slot = r.slot; e->n = n; e->flags = flags; e->count = count;
  }
  if (!flags) next(tok, r.pos + m + 1);
}

// Without speculation: rows are sequences, and the block that draws a token also prepares the next step.
template <int NBT>
DEV void sample_and_commit(const float* logits, const Sequences& q, int* picks, const Inputs& in, const float* emb, const float2* rope) {
  const int b = blockIdx.x;
  if (q.row[b].slot >= 0) {
    const int tok = draw(logits, q.row, b, TOPP);
    if (threadIdx.x == 0) picks[b] = tok;
    __syncthreads();
  }
  commit(q, b, 0, q.row, picks, [&](int tok, int pos) { load_embedding(in, NBT, b, emb + tok * D, rope + pos * 32); });
}
DEV void sample(const float* logits, const Row* rows, int* picks) {
  const int b = blockIdx.x;
  if (rows[b].slot < 0) return;
  const int tok = draw(logits, rows, b, TOPP);
  if (threadIdx.x == 0) picks[b] = tok;
}

// ---- speculation ----------------------------------------------------------------------------------------------------------------------
// Draft network.  Its first state is a linear map of what the language model had computed at the last accepted position: the residual
// after TAPS of the layers, each normalised.  For every guess: state += embedding(last token) after normalisation, then one MLP block of
// the language model's shape, head and sampler.  Matrix products use the kernels of the language model with an `Inputs` of its own.
extern "C" __global__ void lm_draft_first(const float* taps, const Row* row, Row* draft, uint2* xf, int NBT) {  // 448 threads per sequence
  __shared__ float part[TAPS][14];
  const int s = blockIdx.x, t = threadIdx.x, lane = t & 31;
  Row r = row[s];
  r.min_len = 0x7fffffff;                                                 // the network never guesses the end
  if (t == 0) draft[s] = r;
  if (r.slot < 0) return;
  float v[TAPS][2];
#pragma unroll
  for (int f = 0; f < TAPS; f++) {
#pragma unroll
    for (int k = 0; k < 2; k++) v[f][k] = r.from < 0 ? 0.f : taps[((size_t)f * MAX_ROWS + r.from) * D + k * 448 + t];
    float a = v[f][0] * v[f][0] + v[f][1] * v[f][1];
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
    if (lane == 0) part[f][t >> 5] = a;
  }
  __syncthreads();
#pragma unroll
  for (int f = 0; f < TAPS; f++) {
    float a = part[f][0];
#pragma unroll
    for (int w = 1; w < 14; w++) a += part[f][w];
    const float inv = rsqrtf(a * (1.f / D) + EPS);
#pragma unroll
    for (int k = 0; k < 2; k++) { const int d = f * D + k * 448 + t; put_x((u16*)xf, NBT, d >> 4, d & 15, s, v[f][k] * inv); }
  }
}
extern "C" __global__ void lm_draft_in(Inputs in, const Row* draft, const float* emb, int NBT) {
  const int s = blockIdx.x;
  if (draft[s].slot < 0) return;
  const float* e = emb + draft[s].tok * D;
  const float inv = inverse_norm(in.pn, NBT, s);
  load_row(in, NBT, s, [&](int d) { return in.xr[s * D + d] * inv + e[d]; });
}
extern "C" __global__ void lm_draft_sample(const float* logits, Row* draft, int* guess, int j, float top_p) {
  const int s = blockIdx.x;
  if (draft[s].slot < 0) return;
  const int tok = draw(logits, draft, s, top_p);
  __syncthreads();
  if (threadIdx.x) return;
  Row* r = draft + s;
  guess[s * GUESSES + j] = r->tok = tok;
  r->recent[r->n++ % RAS_WIN] = tok;
}
// The rows of a pass: the last token of each of the S sequences and the guesses that follow it.
template <int NBT>
DEV void expand(const Inputs& in, const Row* row, const int* guess, int S, int K, Row* rows, const float* emb, const float2* rope) {
  const int b = blockIdx.x, s = b / (K + 1), j = b % (K + 1);
  Row r = row[s < S ? s : 0];
  if (s >= S) r.slot = -1;
  if (r.slot >= 0) {
    for (int i = 0; i < j; i++) r.recent[r.n++ % RAS_WIN] = r.tok = guess[s * GUESSES + i];
    r.pos += j;
    if (r.n >= r.max_len) r.slot = -1;                                    // nothing beyond the end: this also bounds the cache position
  }
  if (threadIdx.x == 0) rows[b] = r;
  if (r.slot >= 0) load_embedding(in, NBT, b, emb + r.tok * D, rope + r.pos * 32);
}
extern "C" __global__ void lm_judge(Sequences q, int K, const Row* rows, const int* picks) { commit(q, blockIdx.x, K, rows, picks, [](int, int) {}); }

// Tells the host what a pass produced.  One thread per sequence.
extern "C" __global__ void lm_notify(const Event* ev, int* h_out, int max_new, volatile u32* h_state, u64* passes, volatile u64* h_passes) {
  const Event* e = ev + threadIdx.x;
  const int slot = e->slot, n = e->n, count = e->count;
  if (slot >= 0) {
    for (int i = 0; i < count; i++) h_out[slot * max_new + n - count + i] = e->tok[i];
    __threadfence_system();
    h_state[slot] = (u32)n | (u32)e->flags << 24;
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) *h_passes = ++*passes;
}

// Host -> GPU row updates travel as kernel arguments, so there is no staging memory whose lifetime has to be managed.
struct Rows { int count, index[32]; int pad; Row row[32]; };
extern "C" __global__ void lm_set_rows(Rows u, Row* row) {
  if (threadIdx.x < u.count) row[u.index[threadIdx.x]] = u.row[threadIdx.x];
}
struct Moves { int count, dst[64], src[64]; };
extern "C" __global__ void lm_move_rows(Moves u, Row* row) {                // sources and destinations are disjoint
  if (threadIdx.x < u.count) { row[u.dst[threadIdx.x]] = row[u.src[threadIdx.x]]; row[u.src[threadIdx.x]].slot = -1; }
}

// ---- entry points ----------------------------------------------------------------------------------------------------------------------
#define KERNELS(N)                                                                                                                \
  extern "C" __global__ void lm_embed_##N(Inputs in, const Row* row, const float* emb, const float* upload, const float2* rope) { \
    embed<N>(in, row, emb, upload, rope); }                                                                                       \
  extern "C" __global__ void lm_qkv_##N(Mat m, const float* bias, Inputs in, const Row* row, uint2* xq, uint4* kv, int tiles) {   \
    qkv<N>(m, bias, in, row, xq, kv, tiles); }                                                                                    \
  extern "C" __global__ void lm_attn_##N(const uint2* xq, const uint4* kv, const Row* row, uint2* xo, int tiles) {                \
    attn<N>(xq, kv, row, xo, tiles); }                                                                                            \
  extern "C" __global__ void lm_out_##N(Mat m, const uint2* xo, Inputs in) { project<N, 14, 1, 1>(m, xo, in); }                   \
  extern "C" __global__ void lm_gate_##N(Mat m, Inputs in, uint2* xm) { gate_up<N>(m, in, xm); }                                  \
  extern "C" __global__ void lm_down_##N(Mat m, const uint2* xm, Inputs in, float* tap) {                                         \
    project<N, 19, 4, (N == 1 ? 2 : 1)>(m, xm, in, tap); }                                                                        \
  extern "C" __global__ void lm_fuse_##N(Mat m, const uint2* xf, Inputs in) { project<N, 14, TAPS, 1, false>(m, xf, in); }        \
  extern "C" __global__ void lm_head_##N(Mat m, Inputs in, float* logits) { head<N>(m, in, logits); }                             \
  extern "C" __global__ void lm_step_##N(const float* logits, Sequences q, int* picks, Inputs in, const float* emb,               \
      const float2* rope) {                                                                                                       \
    sample_and_commit<N>(logits, q, picks, in, emb, rope); }                                                                      \
  extern "C" __global__ void lm_expand_##N(Inputs in, const Row* row, const int* guess, int S, int K, Row* rows,                  \
      const float* emb, const float2* rope) {                                                                                     \
    expand<N>(in, row, guess, S, K, rows, emb, rope); }
extern "C" __global__ void lm_sample(const float* logits, const Row* rows, int* picks) { sample(logits, rows, picks); }
KERNELS(1)
KERNELS(2)
KERNELS(4)
KERNELS(8)
