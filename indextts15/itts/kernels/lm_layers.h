// Matrix products, norms and attention.
#pragma once
#include "lm_stream.h"

DEV void add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
#define ZERO4 make_float4(0.f, 0.f, 0.f, 0.f)
// Every sum over the inputs of a matrix consists of 10 partial sums, one per warp, added up as (((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7))) + (8 + 9).
// A warp has two of 20 columns (of 64 inputs) or one of 10.  The weights come in the order in which the warps need them: first the first columns of all
// warps, then the second ones; of a column all row tiles, one after the other (lm.py, _columns).  An SM computes at most 3 row tiles at a time, and what it
// has to do beyond that afterwards: S5 has 3 + 2, the head 2 + 2.  Only if there are few rows, all at once: there is enough shared memory for the sums and
// the ring then.
template <int TILES> constexpr int MOST = TILES > 2 ? 3 : 5;
template <int TILES> DEV void inputs(uint2 (&x)[4][TILES], const uint2* in, int column) {
  each<0, 4>([&](auto t) { each<0, TILES>([&](auto b) { x[t.v][b.v] = get2(in + ((column * 4 + t.v) * TILES + b.v) * 32); }); });
}
// The products of a chunk are accumulated in fp16, which the tensor cores do at twice the rate.  The rounding (2^-11 of the sum) is far below the error of
// the weights themselves (2^-8 of the largest one, or more).  The weights are scaled to [-1, 1) so that nothing overflows.
DEV void scaled(float4& sum, const uint2& s, float f0, float f1) { sum.x += lo2f(s.x) * f0; sum.y += hi2f(s.x) * f0; sum.z += lo2f(s.y) * f1; sum.w += hi2f(s.y) * f1; }
// Chunk n (one row tile, one column) times the inputs of the column
template <int TILES> DEV void times(const Ring& ring, int n, int slot, const uint2 (&x)[4][TILES], float4 (&sum)[TILES]) {
  wait_for(ring, n, slot);
  Chunk c;
  copy(c, ring, slot);
  __syncwarp(); fence_block();
  if (lane0()) ring.used[slot] = n + 1;               // its place in the ring is free again
  uint2 s[TILES];
  each<0, TILES>([&](auto b) { s[b.v] = make_uint2(0u, 0u); });
  each<0, 4>([&](auto t) {
    const uint4 a = unpack(c, t.v);
    each<0, TILES>([&](auto b) { mma16(s[b.v], a, x[t.v][b.v].x, x[t.v][b.v].y); });
  });
  const float f0 = lo2f(c.s) * UNIT, f1 = hi2f(c.s) * UNIT;
  each<0, TILES>([&](auto b) { scaled(sum[b.v], s[b.v], f0, f1); });
}
// Adds up pairs of partial sums and leaves them in part [WARPS / 2][rows][TILES][32]
template <int TILES> DEV void gather(const float4 (&sum)[MOST<TILES>][TILES], float4* part, int rows) {
  constexpr int M = MOST<TILES>;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float4* mine = part + (warp >> 1) * rows * TILES * 32 + lane;
  const bool odd = same(warp & 1);
  if (odd) each<0, M>([&](auto i) { if (same(i.v < rows)) each<0, TILES>([&](auto b) { mine[(i.v * TILES + b.v) * 32] = sum[i.v][b.v]; }); });
  meet();
  if (!odd) each<0, M>([&](auto i) { if (same(i.v < rows)) each<0, TILES>([&](auto b) { float4 v = mine[(i.v * TILES + b.v) * 32]; add(v, sum[i.v][b.v]); mine[(i.v * TILES + b.v) * 32] = v; }); });
}
template <int TILES> DEV float4 total(const float4* part, int rows, int i, int b) {
  const float4* p = part + (i * TILES + b) * 32 + (threadIdx.x & 31);
  const int step = rows * TILES * 32;
  float4 v[WARPS / 2];
  each<0, WARPS / 2>([&](auto k) { v[k.v] = p[k.v * step]; });
  add(v[0], v[1]); add(v[2], v[3]); add(v[0], v[2]); add(v[0], v[4]);
  return v[0];
}
// Norms: every owner of a part of the residual leaves the sums of its 16 elements and of their squares, pn [DT][rows].  Every warp fetches 8 of the 80
// parts, adds them up and leaves ns [1 + warp][rows].  One warp makes [rows] (1 / standard deviation, mean) of that.
template <int TILES> struct Sums { float2 v[TILES][2]; };
template <int TILES> DEV void ask_sums(Sums<TILES>& s, const float2* pn) {
  const int lane = threadIdx.x & 31, k = (threadIdx.x >> 5) * 8 + (lane >> 3);
  each<0, TILES>([&](auto b) { each<0, 2>([&](auto i) { s.v[b.v][i.v] = getf2(pn + ((i.v * 4 + k) * TILES + b.v) * 8 + (lane & 7)); }); });
}
template <int TILES> DEV void put_sums(const Sums<TILES>& s, float2* ns) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  each<0, TILES>([&](auto b) {
    float x = s.v[b.v][0].x + s.v[b.v][1].x, y = s.v[b.v][0].y + s.v[b.v][1].y;
    x += __shfl_xor_sync(~0u, x, 8); y += __shfl_xor_sync(~0u, y, 8); x += __shfl_xor_sync(~0u, x, 16); y += __shfl_xor_sync(~0u, y, 16);
    if (lane < 8) ns[((warp + 1) * TILES + b.v) * 8 + lane] = make_float2(x, y);
  });
}
DEV float over_warps(const float (&v)[WARPS]) { return (((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]))) + (v[8] + v[9]); }
// One warp, behind a meeting; the result is at the beginning of ns.  rms: (1 / root mean square, 0) instead
template <int TILES> DEV void finish_sums(float2* ns, bool rms = false) {
  const int i = threadIdx.x & 31;
  if (i >= TILES * 8) return;
  float a[WARPS], b[WARPS];
  each<0, WARPS>([&](auto w) { const float2 e = ns[(w.v + 1) * TILES * 8 + i]; a[w.v] = e.x; b[w.v] = e.y; });
  const float x = over_warps(a) * (1.f / D), y = over_warps(b) * (1.f / D);
  ns[i] = rms ? make_float2(rsqrtf(y + 1e-6f), 0.f) : make_float2(rsqrtf(y - x * x + EPS), x);
}
// The products of a stage with the matrix whose weights are the chunks from `chunk` on: `rows` row tiles, 20 or 10 columns, inputs in [column * 4 +
// (0 .. 3)][TILES][32].  Leaves the sums in part [WARPS / 2][rows][TILES][32] (see total), and the norms if there is a pn.  All warps have to meet before
// anybody reads that.
// All stages share this function, and it is not a part of them: the instructions of a layer have to stay in the caches, 64 KB for an SM and 128 KB for
// what all SMs of a cluster execute.  Beyond that, an instruction takes six clocks instead of one.
template <int TILES> __device__ __noinline__ void products(const uint2* in, const float2* pn, int chunk, int rows, int columns) {
  const View view(TILES);
  const Ring ring(*view.launch);
  const int warp = threadIdx.x >> 5, turns = columns == 20 ? 2 : 1;
  in += threadIdx.x & 31;
  constexpr int M = MOST<TILES>;
  float4 sum[M][TILES];
  each<0, M>([&](auto i) { each<0, TILES>([&](auto b) { sum[i.v][b.v] = ZERO4; }); });
  uint2 x[4][TILES];
  Sums<TILES> sums;
  const bool norms = same(pn != nullptr);
  inputs(x, in, warp * turns);
  if (norms) ask_sums(sums, pn);
  // What has no use is set to zero all the same.  A variable that is set on some paths only counts as alive through the whole loop around it (its value might
  // be the one of the round before), and then the registers do not suffice and everything moves to local memory.
  else each<0, TILES>([&](auto b) { each<0, 2>([&](auto i) { sums.v[b.v][i.v] = make_float2(0.f, 0.f); }); });
  const int few = rows <= 3 ? rows : (rows + 1) >> 1;                                         // 5: 3 + 2, 4: 2 + 2
  int n = chunk + warp * few, more = chunk + turns * WARPS * few + warp * (rows - few);       // the chunks of the first row tiles, and of the others
#pragma unroll 1
  for (int k = 0;;) {
    int at = n, slot = ring.place(at);
    each<0, M>([&](auto i) {
      if (same(i.v >= rows)) return;
      if (i.v == 2 || i.v == 3) if (same(few == i.v)) { at = more; slot = ring.place(at); }
      times(ring, at, slot, x, sum[i.v]); at++; slot = ring.next(slot);
    });
    if (same(++k >= turns)) break;
    inputs(x, in, warp * turns + k);
    n += WARPS * few; more += WARPS * (rows - few);
  }
  if (norms) put_sums(sums, view.ns);
  gather<TILES>(sum, view.area, rows);
  if (norms && warp == 1) finish_sums<TILES>(view.ns);                   // (this warp has only to write in gather)
}
DEV float rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }        // 1 / x, off by one unit in the last place at most
DEV float gelu(float x) {                               // the tanh approximation, without cancellation for negative arguments
  const float t = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return x * rcp(1.f + expf(-2.f * t));                 // (1 + tanh t) / 2 = 1 / (1 + exp(-2 t))
}

// ---- norms ------------------------------------------------------------------------------------------------------------------------
DEV void put_b(uint2* tile, int k, int n, float v) { ((u16*)tile)[b_half(k, n)] = f2h(v); }

// 16 elements of a vector for 8 rows: times w (or not) as inputs of the next matrix, u [N][DT][tiles][32], and their sums for its norm, pn [N][DT][tiles * 8]
template <int N> DEV void publish(uint2* u, float2* pn, const float4& v, const float* w, int rt, int tile, int tiles) {
  const int lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  const float w0 = w ? w[r] : 1.f, w1 = w ? w[r + 8] : 1.f;
  each<0, 2>([&](auto j) {
    const float lo = j.v ? v.y : v.x, hi = j.v ? v.w : v.z;
    const float2 n = make_float2(sum_rows(lo + hi), sum_rows(lo * lo + hi * hi));
    const u16 h0 = f2h(lo * w0), h1 = f2h(hi * w1);
    each<0, N>([&](auto y) {
      const int at = (y.v * DT + rt) * tiles + tile;
      u16* d = (u16*)(u + at * 32);
      d[b_half(r, col + j.v)] = h0; d[b_half(r + 8, col + j.v)] = h1;
      if (r == 0) pn[at * 8 + col + j.v] = n;
    });
  });
}
// The same for the head, which sits behind two norms.  The 513th row tile of the head would have two tokens only, and the SM that computes it would keep all
// others waiting: their products with this part of the vector travel with the sums for the norms.  ke [2][16]: the weights
DEV void publish_last(const Ctx& c, const float4& v, const Constants& k, const float* ke, int rt, int tile, int tiles) {
  const int lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  const float w0 = k.ln1[r], w1 = k.ln1[r + 8];
  const float2 f0 = k.cf[r], f1 = k.cf[r + 8];                         // w_f, b_f
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float x = j ? v.y : v.x, y = j ? v.w : v.z;
#pragma unroll
    for (int i = 0; i < COPIES; i++) {
      uint2* u = c.u + ((i * DT + rt) * tiles + tile) * 32;
      put_b(u, r, col + j, x * w0); put_b(u, r + 8, col + j, y * w1);
    }
    c.xr[(tile * 8 + col + j) * D + rt * 16 + r] = x;
    c.xr[(tile * 8 + col + j) * D + rt * 16 + r + 8] = y;
    const float a = x * f0.x, b = y * f1.x;
    const float s0 = sum_rows(x + y), s1 = sum_rows(x * x + y * y), s2 = sum_rows(a + b), s3 = sum_rows(a * a + b * b), s4 = sum_rows(a * f0.x + b * f1.x),
                s5 = sum_rows(a * f0.y + b * f1.y), s6 = sum_rows(x * ke[r] + y * ke[r + 8]), s7 = sum_rows(x * ke[r + 16] + y * ke[r + 24]);
    if (r == 0) {
      float4* p = c.pf + ((rt * tiles + tile) * 8 + col + j) * 2;
      p[0] = make_float4(s0, s1, s2, s3); p[1] = make_float4(s4, s5, s6, s7);
    }
  }
}

// ---- attention of one head for a job: 8 rows of a sequence, or all R if it has fewer ---------------------------------------------------------
//
// A sequence must get the same tokens however many rows it has in a pass.  So the result for a row must be the same, bit by bit, no matter which of the
// positions before it are computed in this pass and which are in the cache already.  Let p be the position of the row.  Those before
// edge = 16 floor((p - 8) / 16) are in the cache in any case, because no guess is more than 8 positions ahead of what is certain.  The tensor cores add up
// their values, in an order that depends on the positions only.  The other 9 to 24 are added one by one: every product (of values below 1, see V_SCALE) is
// rounded down to a multiple of 2^-19, so the sum is exact and its order does not matter.  Neither does it for the sum of the weights, in units of 2^-21.
#define V_SCALE 0x1p-6f        // largest value in real sentences: 12
#ifndef KEY_TILES
#define KEY_TILES 3            // position tiles of keys that a warp has in registers
#endif
#ifndef VALUE_TILES
#define VALUE_TILES 2          // of values, two times
#endif
#define GRID 0x1p-19f                                    // spacing of the numbers from 16 to 32
DEV int edge_of(int limit, u32 now) { const int p = limit + __popc(now) - 1; return p < 8 ? 0 : (p - 8) & ~15; }

// waiting: this SM still has to leave the barrier behind S1.  Keys and values that are in the cache already are asked for before that
template <int TILES> DEV void attend(const Ctx& c, Gate& g, const View& view, int layer, int head, int job, int R, bool waiting) {
  constexpr int W = WARPS, E = KEY_TILES, F = VALUE_TILES, G = (TILES + 1) >> 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), kp = lane & 3, part = warp & 3;
  const int count = R < 8 ? R : 8, from = job * count, tile = from >> 3, first = from / R * R;       // rows of the pass
  const int y0 = tile * 8 + kp * 2, y1 = y0 + 1;                                                     // those of the two columns of this lane
  const bool b0 = y0 >= from && y0 < from + count, b1 = y1 >= from && y1 < from + count;             // whether they belong to this job
  const int slot = view.row[from].slot, limit = view.row[from].limit;                                // (the same for all rows of a sequence)
  if (same(slot < 0)) { if (same(waiting)) leave(g); return; }

  float4 *so = view.area, *ss = so + W / 2 * 4 * 32 + W * (2 + 16 + 2) + 8 * 32 + 4 * 32;     // partial sums [W / 2][4][32], scores [position tiles][32]
  float2* sm = (float2*)(so + W / 2 * 4 * 32);                                        // largest score [W][4]
  u32* sp = (u32*)(sm + W * 4) + warp * 64;                                       // for the transposition of the weights
  uint2* sl = (uint2*)(sm + W * 4) + W * 32;                                      // sums of the weights [W][4]
  int4* si = (int4*)(sl + W * 4);                                                 // sums of what is added one by one [8][32]
  float* sw = (float*)(si + 8 * 32);                                              // its weights [4 tiles][16 positions][8 rows]
  // Position tiles: 0 .. npt - 1 are in the cache, behind them come those of this pass (one, two if a sequence has more than 16 rows).  Tensor cores add the
  // values of the tiles below nt; those of the tiles from zt on are added one by one.  (Some tiles have positions of both kinds.)
  const int npt = (limit + 15) >> 4, n = npt + (R > 16 ? 2 : 1), nt = limit >> 4, zt = (limit < 8 ? 0 : limit - 8) >> 4, m = n - zt;
  const u32 now0 = b0 && view.row[y0].slot >= 0 ? view.row[y0].now : 0u, now1 = b1 && view.row[y1].slot >= 0 ? view.row[y1].now : 0u;      // 0: no row
  const int l0 = now0 ? limit : 0, l1 = now1 ? limit : 0, e0 = edge_of(l0, now0), e1 = edge_of(l1, now1);
  const u32 v0 = now0 << (first & 15), v1 = now1 << (first & 15);                 // which rows of the new tiles
  const size_t place = kv_tile(c, layer, slot, head);
  const int fresh = head * G + (first >> 4) - npt;
  const auto data = [&](int z) { return (z < npt ? c.kv + (place + z) * KV_TILE : c.fresh + (fresh + z) * KV_TILE) + lane * 16; };
  const auto scales = [&](int z) { return z < npt ? c.ks + (place + z) * KS_TILE : c.fresh_s + (fresh + z) * KS_TILE; };
  const uint4 none = make_uint4(0u, 0u, 0u, 0u);                                  // (see products)
  const auto ask_keys = [&](Keys& x, int z) { const u8* t = data(z); x.a = get4(t); x.b = get4(t + 512); x.s = get2(scales(z) + r * 8); };
  const auto ask_values = [&](Values& x, int z) { const u8* t = data(z) + 1024; x.a = get4(t); x.b = get4(t + 512); x.s = get4(scales(z) + 64 + kp * 16); };
  Keys k[E];
  Values u0[F];                                                                   // values for the tensor cores, ...
  uint2 one[2]; u32 one_s[2];                                                     // ... and those that are added one by one: 16 channels
  const auto keys = [&](int i, int end) { each<0, E>([&](auto e) { if (same(i + e.v * W < end)) ask_keys(k[e.v], i + e.v * W); else { k[e.v].a = k[e.v].b = none; k[e.v].s = make_uint2(0u, 0u); } }); };
  const auto values = [&](Values (&x)[F], int i) { each<0, F>([&](auto e) { if (same(i + e.v * W < nt)) ask_values(x[e.v], i + e.v * W); else x[e.v].a = x[e.v].b = x[e.v].s = none; }); };
  const auto ones = [&](bool old) {                                               // the tiles zt + warp / 4 and zt + warp / 4 + 2
    each<0, 2>([&](auto i) {
      const int z = zt + (warp >> 2) + 2 * i.v;
      if (same(warp < 8 && z < n && (z < npt) == old)) { one[i.v] = get2(data(z) + 1024 + (part >> 1) * 512 + (part & 1) * 8); one_s[i.v] = get1(scales(z) + 64 + kp * 16 + part * 4); }
    });
  };
  each<0, 2>([&](auto i) { one[i.v] = make_uint2(0u, 0u); one_s[i.v] = 0u; });
  keys(warp, npt); ones(true); values(u0, warp);
  if (same(waiting)) leave(g);
  // ---- scores of all positions
  uint2 q[4];
  each<0, 4>([&](auto p) { q[p.v] = get2(c.q + ((head * 4 + p.v) * TILES + tile) * 32 + lane); });
  each<0, E>([&](auto e) { const int z = warp + e.v * W; if (same(z >= npt && z < n)) ask_keys(k[e.v], z); });
  ones(false);
  float m0 = -INF_F, m1 = -INF_F;
#pragma unroll 1
  for (int i = warp; same(i < n); i += E * W) {
    each<0, E>([&](auto e) {
      const int z = i + e.v * W;
      if (same(z >= n)) return;
      float4 s = ZERO4;
      each<0, 4>([&](auto p) { mma(s, wide<p.v>(k[e.v]), q[p.v]); });
      const int f = z * 16 + r, bit = (z - npt) * 16 + r;
      const bool old = z < npt;
      if (!(old ? f < l0 : v0 >> (bit & 31) & 1)) s.x = -INF_F;
      if (!(old ? f < l1 : v1 >> (bit & 31) & 1)) s.y = -INF_F;
      if (!(old ? f + 8 < l0 : v0 >> (bit + 8 & 31) & 1)) s.z = -INF_F;
      if (!(old ? f + 8 < l1 : v1 >> (bit + 8 & 31) & 1)) s.w = -INF_F;
      ss[z * 32 + lane] = s;
      m0 = fmaxf(m0, fmaxf(s.x, s.z)); m1 = fmaxf(m1, fmaxf(s.y, s.w));
    });
    keys(i + E * W, n);
  }
  Values u1[F];                                                                   // (in the place of the keys)
  values(u1, warp + F * W);
  m0 = max_rows(m0); m1 = max_rows(m1);
  if (r == 0) sm[warp * 4 + kp] = make_float2(m0, m1);
  // ---- weights
  meet();
  each<0, W>([&](auto w) { const float2 a = sm[w.v * 4 + kp]; m0 = fmaxf(m0, a.x); m1 = fmaxf(m1, a.y); });
  const auto weight = [&](float s, float top) { float x; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(x) : "f"((s - top) * 1.4426950408889634f)); return x; };
  const auto count_in = [&](float x) { return (u32)(x * 0x1p21f + 0.5f); };
  u32 a0 = 0, a1 = 0;
  if (same(warp < m)) {                                                           // of the positions that are added one by one
    const int z = zt + warp, f = z * 16 + r;
    const bool old = z < npt;
    const float4 s = ss[z * 32 + lane];
    const float x = old && f < e0 ? 0.f : weight(s.x, m0), y = old && f < e1 ? 0.f : weight(s.y, m1);
    const float t = old && f + 8 < e0 ? 0.f : weight(s.z, m0), v = old && f + 8 < e1 ? 0.f : weight(s.w, m1);
    float* d = sw + (warp * 16 + r) * 8 + kp * 2;
    d[0] = x; d[1] = y; d[64] = t; d[65] = v;
    a0 += count_in(x) + count_in(t); a1 += count_in(y) + count_in(v);
  }
  // ---- values: first those for the tensor cores
  float4 o[4];
  each<0, 4>([&](auto p) { o[p.v] = ZERO4; });
  const auto weighted = [&](const Values (&x)[F], int i) {
    each<0, F>([&](auto e) {
      const int z = i + e.v * W, f = z * 16 + r;
      if (same(z >= nt)) return;
      const float4 s = ss[z * 32 + lane];
      const float x0 = f < e0 ? weight(s.x, m0) : 0.f, y = f < e1 ? weight(s.y, m1) : 0.f, t = f + 8 < e0 ? weight(s.z, m0) : 0.f, v = f + 8 < e1 ? weight(s.w, m1) : 0.f;
      a0 += count_in(x0) + count_in(t); a1 += count_in(y) + count_in(v);
      u16* d = (u16*)sp;                               // transposed (position, row) -> operand layout
      d[b_half(r, kp * 2)] = f2h(x0); d[b_half(r, kp * 2 + 1)] = f2h(y);
      d[b_half(r + 8, kp * 2)] = f2h(t); d[b_half(r + 8, kp * 2 + 1)] = f2h(v);
      __syncwarp();
      const uint2 w = make_uint2(sp[lane * 2], sp[lane * 2 + 1]);
      __syncwarp();
      each<0, 4>([&](auto p) { mma(o[p.v], wide<p.v>(x[e.v]), w); });
    });
  };
#pragma unroll 1
  for (int i = warp; same(i < nt); i += 2 * F * W) {
    weighted(u0, i); values(u0, i + 2 * F * W);
    if (same(i + F * W < nt)) weighted(u1, i + F * W);
    values(u1, i + 3 * F * W);
  }
  if (same(warp & 1)) each<0, 4>([&](auto p) { so[((warp >> 1) * 4 + p.v) * 32 + lane] = o[p.v]; });
  each<0, 3>([&](auto d) { a0 += __shfl_xor_sync(~0u, a0, 4 << d.v); a1 += __shfl_xor_sync(~0u, a1, 4 << d.v); });
  if (r == 0) sl[warp * 4 + kp] = make_uint2(a0, a1);
  meet();
  if (same(!(warp & 1))) each<0, 4>([&](auto p) { float4* mine = so + ((warp >> 1) * 4 + p.v) * 32 + lane; float4 v = *mine; add(v, o[p.v]); *mine = v; });
  // ---- then one by one.  The warps w and w + 4 have the channels 16 (w % 4) + ..., a lane two of them at 4 positions of a tile, for all rows
  float t[2][8];
  each<0, 8>([&](auto y) { t[0][y.v] = t[1][y.v] = 24.f; });
  each<0, 2>([&](auto i) {
    const int y = (warp >> 2) + 2 * i.v;
    if (same(warp >= 8 || y >= m)) return;
    const uint4 v = wide_values(one[i.v].x, one[i.v].y, one_s[i.v]);
    const auto small = [](float x) { return fminf(fmaxf(x * V_SCALE, -0.33f), 0.33f); };                 // (24 of them stay below 8)
    const float a[4] = {small(lo2f(v.x)), small(hi2f(v.x)), small(lo2f(v.z)), small(hi2f(v.z))}, b[4] = {small(lo2f(v.y)), small(hi2f(v.y)), small(lo2f(v.w)), small(hi2f(v.w))};
    // channels r and r + 8
    each<0, 4>([&](auto j) {
      const float4* w = (const float4*)(sw + (y * 16 + kp * 2 + (j.v & 1) + (j.v >> 1) * 8) * 8);
      const float4 w0 = w[0], w1 = w[1];
      const float x[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      each<0, 8>([&](auto y) { t[0][y.v] = __fmaf_rd(x[y.v], a[j.v], t[0][y.v]); t[1][y.v] = __fmaf_rd(x[y.v], b[j.v], t[1][y.v]); });
    });
  });
  int d[2][2];                                                                    // sums over the 4 lanes with the same channels: each keeps its own two rows
  each<0, 2>([&](auto h) {
    int x[8], y[4];
    each<0, 8>([&](auto i) { x[i.v] = __float_as_int(t[h.v][i.v]) - 0x41C00000; });      // in units of GRID, without the 24
    each<0, 4>([&](auto i) { y[i.v] = (kp & 2 ? x[4 + i.v] : x[i.v]) + __shfl_xor_sync(~0u, kp & 2 ? x[i.v] : x[4 + i.v], 2); });
    each<0, 2>([&](auto i) { d[h.v][i.v] = (kp & 1 ? y[2 + i.v] : y[i.v]) + __shfl_xor_sync(~0u, kp & 1 ? y[i.v] : y[2 + i.v], 1); });
  });
  if (same(warp < 8)) si[warp * 32 + lane] = make_int4(d[0][0], d[0][1], d[1][0], d[1][1]);
  meet();
  if (same(warp < 4)) {
    uint2 l = sl[kp];
    float4 a = so[warp * 32 + lane];
    each<1, W / 2>([&](auto w) { add(a, so[(w.v * 4 + warp) * 32 + lane]); });
    each<1, W>([&](auto w) { const uint2 e = sl[w.v * 4 + kp]; l.x += e.x; l.y += e.y; });
    const int4 x = si[warp * 32 + lane], y = si[(warp + 4) * 32 + lane];
    const float h0 = 0.5f * (l0 - e0 + __popc(now0)), h1 = 0.5f * (l1 - e1 + __popc(now1));          // what rounding down has cost on average
    const float f0 = now0 ? rcp((float)l.x * 0x1p-21f) : 0.f, f1 = now1 ? rcp((float)l.y * 0x1p-21f) : 0.f;
    constexpr float unit = GRID / V_SCALE;
    a.x = (a.x + ((float)(x.x + y.x) + h0) * unit) * f0; a.y = (a.y + ((float)(x.y + y.y) + h1) * unit) * f1;
    a.z = (a.z + ((float)(x.z + y.z) + h0) * unit) * f0; a.w = (a.w + ((float)(x.w + y.w) + h1) * unit) * f1;
    const u16 h_[4] = {f2h(a.x), f2h(a.z), f2h(a.y), f2h(a.w)};
    each<0, COPIES>([&](auto y) {
      u16* d = (u16*)(c.o + ((y.v * DT + head * 4 + part) * TILES + tile) * 32);
      if (b0) { d[b_half(r, kp * 2)] = h_[0]; d[b_half(r + 8, kp * 2)] = h_[1]; }
      if (b1) { d[b_half(r, kp * 2 + 1)] = h_[2]; d[b_half(r + 8, kp * 2 + 1)] = h_[3]; }
    });
  }
  meet();
}
