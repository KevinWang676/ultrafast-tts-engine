// The language model for many rows at once: prompts, and the latent vectors of finished sentences.  No drawing of tokens, no logits.
//
// One persistent kernel, a block per SM, stages separated by barriers as in lm.cu.  But there every SM computes its part of the outputs for all rows, and
// for hundreds of rows reading all their inputs in every SM would take longer than the products.  Here an SM computes a rectangle: some tiles of 16 outputs for
// some tiles of 8 rows.  The host picks the shape (rows.py).  The warps read weights and inputs through the L1 cache, which they share.
//
// Weights have 10 bits (lm_stream.h), whose error is about that of the rounding to fp16.  [layers][LAYER chunks], in the order of use:
//   S1 [240 row tiles][20 columns]   S3 [80][20]   S4 [320][20]   S5 [80][80]
// Every sum over inputs runs in the same order whatever the rectangles are: the result for a row does not depend on what else is computed.
#include "lm_layers.h"
#define CREW 11                                        // warps that compute; one more brings the weights
#define NT 4                                           // tiles of 8 rows that a warp works on at a time
#ifndef LEAD
#define LEAD 24000                                     // KB of weights that may wait in the L2 cache
#endif
#define FIRST1 0
#define FIRST3 (240 * 20)
#define FIRST4 (320 * 20)
#define FIRST5 (640 * 20)
#define LAYER (640 * 20 + 80 * 80)
#define PARTS 8                                        // of the inputs of S5

struct Grid { int rows, outs; };                       // number of groups into which row tiles and output tiles are divided
struct Batch { int number, tiles, layers, decoder; Grid s1, s3, s4, s5; };      // decoder: keys and values go to the cache of the decoder as well
struct Extra {                                         // what Ctx has no place for
  float4* x;                                           // [DT][tiles][32] residual
  const float *ln2;                                    // [LAYERS][D]
  const float2 *c1, *c4, *c35;                         // [LAYERS][3 D] and [4 D] (M w, bias), [D] (biases of S3 and S6)
  const float *text, *tpos;                            // [12001][D], [602][D] embeddings of the tokens of the text and of their positions
  const float *w1, *b1, *w2, *b2;                      // [D] the two norms behind the last layer
  float* latent;                                       // [..][D]
  uint4* full;                                         // [LAYERS][slots][HEADS][PT][8][32] keys (4 tiles) and values (4 tiles) of 16 positions in fp16.  The vocoder
                                                       // makes much of small errors of the latent vectors, so these do not come from the rounded cache
};
__constant__ Extra ex;
struct Span { int from, count; };
DEV Span share(int total, int groups, int i) { const int a = total * i / groups; return {a, total * (i + 1) / groups - a}; }
DEV void meet_crew() { asm volatile("bar.sync 2, 352;" ::: "memory"); }


struct Space { float4* area; const Row* row; float2* ns; volatile int* stage; };         // shared memory; ns [tiles of this SM][8] (1 / standard deviation, mean)

DEV void sync_crew(Gate& g) {
  g.goal += SMS;
  meet_crew();
  if (threadIdx.x == 0) {
    fence_gpu();
    atomicAdd((u32*)g.c, 1u);
    for (u32 i = 0; (int)(*g.c - g.goal) < 0; i++) if (i > PATIENCE) { *g.error = 1; break; }
    fence_gpu();
  }
  meet_crew();
}
DEV void fetch_shared(Chunk& c, const u8* p) {         // through the L1 cache
  const int lane = threadIdx.x & 31;
  c.a = *(const uint4*)(p + lane * 16); c.b = *(const uint4*)(p + 512 + lane * 16);
  c.lo = *(const uint2*)(p + 1024 + lane * 8);
  c.s = *(const u32*)(p + CHUNK - 32 + (lane >> 2) * 4);
}
// One row tile of a matrix times `count` columns (of 64 inputs, an even number) for the row tiles b ... b + NT - 1 of `tiles`
DEV void multiply(float4 (&sum)[NT], const u8* w, const uint2* in, int b, int tiles, int count) {
  struct Step { Chunk c; uint2 x[4][NT]; } s[2];
  in += b * 32 + (threadIdx.x & 31);
  int k = 0;
  auto load = [&](auto i) {
    fetch_shared(s[i.v].c, w);
    each<0, 4>([&](auto t) { each<0, NT>([&](auto n) { s[i.v].x[t.v][n.v] = in[(t.v * tiles + (b + n.v < tiles ? n.v : 0)) * 32]; }); });
    k++;
    const bool more = k < count;                       // (behind the end it loads the last ones again: every variable gets a value on every path)
    w += more ? CHUNK : 0; in += more ? 4 * tiles * 32 : 0;
  };
  auto use = [&](auto i) {
    uint2 part[NT];
    each<0, NT>([&](auto n) { part[n.v] = make_uint2(0u, 0u); });
    each<0, 4>([&](auto t) {
      const uint4 a = unpack(s[i.v].c, t.v);
      each<0, NT>([&](auto n) { mma16(part[n.v], a, s[i.v].x[t.v][n.v].x, s[i.v].x[t.v][n.v].y); });
    });
    const float f0 = lo2f(s[i.v].c.s) * UNIT, f1 = hi2f(s[i.v].c.s) * UNIT;
    each<0, NT>([&](auto n) { scaled(sum[n.v], part[n.v], f0, f1); });
  };
  each<0, NT>([&](auto n) { sum[n.v] = ZERO4; });
  each<0, 2>(load);
  for (int left = count; left > 0; left -= 2) each<0, 2>([&](auto i) { use(i); load(i); });
}
// The units of a stage: for this warp, one after the other, one output tile and NT row tiles each.  f(output tile, first row tile)
template <class F> DEV void units(const Span& outs, const Span& rows, const F& f) {
  const int across = (rows.count + NT - 1) / NT;
  for (int u = threadIdx.x >> 5; same(u < outs.count * across); u += CREW) f(outs.from + u / across, rows.from + u % across * NT);
}
// The norms of the rows of this SM, from the sums over 16 elements each; tile b of all: ns + (b - first) * 8
DEV void norms(const Ctx& c, const Space& s, const Span& rows, int tiles) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int b = rows.from + warp; same(b < rows.from + rows.count); b += CREW) {
    float2 v[20];
    each<0, 20>([&](auto i) { v[i.v] = getf2(c.pn + ((i.v * 4 + (lane >> 3)) * tiles + b) * 8 + (lane & 7)); });
    float x = 0.f, y = 0.f;
    each<0, 20>([&](auto i) { x += v[i.v].x; y += v[i.v].y; });
    x += __shfl_xor_sync(~0u, x, 8); y += __shfl_xor_sync(~0u, y, 8); x += __shfl_xor_sync(~0u, x, 16); y += __shfl_xor_sync(~0u, y, 16);
    const float m = x * (1.f / D);
    if (lane < 8) s.ns[(b - rows.from) * 8 + lane] = make_float2(rsqrtf(y * (1.f / D) - m * m + EPS), m);
  }
  meet_crew();
}
DEV void pump_rows(const Ctx& c, const Batch& a, const Space& s) {
  const int total = (int)((long long)LAYER * CHUNK * a.layers / 1024);                       // KB
  volatile u32* front = c.counter + 64 + (a.number & 63);
  u32 x[4], mine = take(front, 4);
  each<0, 4>([&](auto i) { x[i.v] = 0u; });
  for (;;) {
    const int first = __shfl_sync(~0u, mine, 0);
    if (first >= total) break;
    mine = take(front, 4);
    while (first > (long long)__shfl_sync(~0u, *s.stage, 0) * CHUNK / 1024 + LEAD) nap();
    const u8* p = c.w + (size_t)first * 1024 + (threadIdx.x & 31) * 32;
    each<0, 4>([&](auto i) { if (first + i.v < total) bring(x[i.v], p + i.v * 1024); });
  }
  u32 any = 0;
  each<0, 4>([&](auto i) { any |= x[i.v]; });
  if (any & c.nothing) *c.error = 2;                   // (never: this waits for the last answers)
}

// Attention of one head for 8 rows of one sequence.  A row sees the positions below its `limit`; the keys and values of all of them are in the cache
DEV void attention(const Ctx& c, const Space& view, int layer, int head, int tile, int tiles) {
  constexpr int W = WARPS, E = 2;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), kp = lane & 3;
  float4* so = view.area;                              // [W][4][32]
  float2* sm = (float2*)(so + W * 4 * 32);             // [W][4]
  u32* sp = (u32*)(sm + W * 4) + warp * 64;            // [W][32][2]
  float4* ss = so + W * (4 * 32 + 2 + 16);             // [position tiles][32]
  const Row* row = view.row + tile * 8;
  const int slot = row[0].slot, l0_ = row[kp * 2].limit, l1_ = row[kp * 2 + 1].limit;
  if (same(slot < 0)) return;
  int most = 0;
  for (int i = 0; i < 8; i++) { const int l = row[i].limit; most = l > most ? l : most; }
  const int n = (most + 15) >> 4;
  const uint4* K = ex.full + kv_tile(c, layer, slot, head) * 8 * 32 + lane;
  // scores of all positions.  A warp has the position tiles warp, warp + W, ...; E at a time are on their way
  uint2 q[4];
  uint4 k[E][4];
  each<0, 4>([&](auto p) { q[p.v] = get2(c.q + ((head * 4 + p.v) * tiles + tile) * 32 + lane); });
  const auto round = [&](int i, int values) {
    each<0, E>([&](auto e) {
      const uint4* t = K + ((i + e.v * W) * 8 + values * 4) * 32;
      if (same(i + e.v * W < n)) each<0, 4>([&](auto p) { k[e.v][p.v] = get4(t + p.v * 32); });
      else each<0, 4>([&](auto p) { k[e.v][p.v] = make_uint4(0u, 0u, 0u, 0u); });                    // (see products_)
    });
  };
  float m0 = -INF_F, m1 = -INF_F;
  for (int i = warp; same(i < n); i += E * W) {
    round(i, 0);
    each<0, E>([&](auto e) {
      const int z = i + e.v * W, f = z * 16 + r;
      if (same(z >= n)) return;
      float4 s = ZERO4;
      each<0, 4>([&](auto p) { mma(s, k[e.v][p.v], q[p.v]); });
      if (f >= l0_) s.x = -INF_F;
      if (f >= l1_) s.y = -INF_F;
      if (f + 8 >= l0_) s.z = -INF_F;
      if (f + 8 >= l1_) s.w = -INF_F;
      ss[z * 32 + lane] = s;
      m0 = fmaxf(m0, fmaxf(s.x, s.z)); m1 = fmaxf(m1, fmaxf(s.y, s.w));
    });
  }
  m0 = max_rows(m0); m1 = max_rows(m1);
  if (r == 0) sm[warp * 4 + kp] = make_float2(m0, m1);
  // values, weighted with the softmax of the scores
  round(warp, 1);
  meet();
  each<0, W>([&](auto w) { const float2 m = sm[w.v * 4 + kp]; m0 = fmaxf(m0, m.x); m1 = fmaxf(m1, m.y); });
  float4 o[4];
  each<0, 4>([&](auto p) { o[p.v] = ZERO4; });
  float l0 = 0.f, l1 = 0.f;
  for (int i = warp; same(i < n); i += E * W) {
    each<0, E>([&](auto e) {
      const int z = i + e.v * W;
      if (same(z >= n)) return;
      const float4 s = ss[z * 32 + lane];
      const float px = expf(s.x - m0), py = expf(s.y - m1), pz = expf(s.z - m0), pw = expf(s.w - m1);
      l0 += px + pz; l1 += py + pw;
      u16* d = (u16*)sp;                               // transpose (position, row) -> operand layout
      d[b_half(r, kp * 2)] = f2h(px); d[b_half(r, kp * 2 + 1)] = f2h(py);
      d[b_half(r + 8, kp * 2)] = f2h(pz); d[b_half(r + 8, kp * 2 + 1)] = f2h(pw);
      __syncwarp();
      const uint2 w = make_uint2(sp[lane * 2], sp[lane * 2 + 1]);
      __syncwarp();
      each<0, 4>([&](auto p) { mma(o[p.v], k[e.v][p.v], w); });
    });
    round(i + E * W, 1);
  }
  l0 = sum_rows(l0); l1 = sum_rows(l1);
  each<0, 4>([&](auto p) { so[(warp * 4 + p.v) * 32 + lane] = o[p.v]; });
  float2* sl = (float2*)(sm + W * 4) + warp * 32;      // the place of sp
  if (r == 0) sl[kp] = make_float2(l0, l1);
  meet();
  if (same(warp < 4)) {
    const float2* s0 = (float2*)(sm + W * 4);
    float2 l = s0[kp];
    float4 a = so[warp * 32 + lane];
    each<1, W>([&](auto w) { add(a, so[(w.v * 4 + warp) * 32 + lane]); const float2 e = s0[w.v * 32 + kp]; l.x += e.x; l.y += e.y; });
    l.x = rcp(l.x); l.y = rcp(l.y);
    uint2* d = c.o + ((head * 4 + warp) * tiles + tile) * 32;
    put_b(d, r, kp * 2, a.x * l.x); put_b(d, r + 8, kp * 2, a.z * l.x); put_b(d, r, kp * 2 + 1, a.y * l.y); put_b(d, r + 8, kp * 2 + 1, a.w * l.y);
  }
  meet();
}

extern "C" __global__ void lm_rows(Batch a) {
  const Ctx& c = cx;
  const int sm = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane), N = a.tiles;
  Space s;
  s.stage = (volatile int*)shm; s.ns = (float2*)(shm + 1); s.row = (const Row*)(s.ns + N * 8); s.area = (float4*)(s.row + N * 8);
  for (int i = threadIdx.x; i < N * 16; i += blockDim.x) ((uint4*)s.row)[i] = get4((const uint4*)c.row + i);
  if (threadIdx.x == 0) *s.stage = 0;
  __syncthreads();
  if (same(warp == CREW)) { pump_rows(c, a, s); return; }
  Gate g; g.c = c.counter + (a.number & 63); g.goal = 0u; g.error = c.error; g.on = true;
  if (sm == 0 && threadIdx.x == 0) c.counter[(a.number + 32) & 63] = c.counter[64 + ((a.number + 32) & 63)] = 0;
  const int mine = sm * CREW + warp;                   // for what all warps of the GPU share evenly
  auto pass_on = [&](int dt, int b, const float4& y, const float* w) { ex.x[(dt * N + b) * 32 + lane] = y; publish<1>(c.u, c.pn, y, w, dt, b, N); };
  auto stage = [&](int layer, int first) { if (threadIdx.x == 0) *s.stage = layer * LAYER + first; };

  for (int z = mine; same(z < DT * N); z += SMS * CREW) {       // embedding
    const int dt = z / N, b = z % N, at = dt * 16 + r;
    const Row* row = s.row + b * 8 + col;
    float4 v;
    each<0, 2>([&](auto j) {
      const int slot = row[j.v].slot, tok = row[j.v].tok;
      float lo = 0.f, hi = 0.f;
      if (slot >= 0) {
        const float* e = (tok < 0 ? c.upload + (-1 - tok) * D : tok < V ? c.emb + tok * D : ex.text + (tok - V) * D) + at;       // (a finished vector, a token of speech or of the text)
        lo = e[0]; hi = e[8];
        if (tok >= 0) { const float* p = (tok < V ? c.pos : ex.tpos) + row[j.v].pos * D + at; lo += p[0]; hi += p[8]; }
      }
      if (j.v) { v.y = lo; v.w = hi; } else { v.x = lo; v.z = hi; }
    });
    pass_on(dt, b, v, c.ln1 + dt * 16);
  }
  sync_crew(g);
  for (int layer = 0; layer < a.layers; layer++) {
    const u8* w = c.w + (size_t)layer * LAYER * CHUNK;
    // ---- S1: queries, keys and values
    stage(layer, FIRST1);
    if (sm < a.s1.rows * a.s1.outs) {
      const Span rows = share(N, a.s1.rows, sm % a.s1.rows), outs = share(3 * DT, a.s1.outs, sm / a.s1.rows);
      norms(c, s, rows, N);
      units(outs, rows, [&](int o, int b0) {
        const float2* k = ex.c1 + (layer * 3 * DT + o) * 16 + r;
        const float2 e0 = k[0], e1 = k[8];
        float4 sum[NT];
        multiply(sum, w + (size_t)(FIRST1 + o * 20) * CHUNK, c.u, b0, N, 20);
        const int kind = o / DT, h = o % DT >> 2, p = o & 3;
        each<0, NT>([&](auto n) {
          const int b = b0 + n.v;
          if (b >= rows.from + rows.count) return;
          const float4 v = sum[n.v];
          each<0, 2>([&](auto j) {
            const float2 q = s.ns[(b - rows.from) * 8 + col + j.v];
            const float lo = q.x * ((j.v ? v.y : v.x) - q.y * e0.x) + e0.y, hi = q.x * ((j.v ? v.w : v.z) - q.y * e1.x) + e1.y;
            if (kind == 0) {
              uint2* d = c.q + (o * N + b) * 32;
              put_b(d, r, col + j.v, lo * 0.125f); put_b(d, r + 8, col + j.v, hi * 0.125f);
            } else {
              const Row* row = s.row + b * 8 + col + j.v;
              const int slot = row->slot, at = row->at;
              const float most = a.decoder ? max_rows(fmaxf(fabsf(lo), fabsf(hi))) : 0.f;
              if (slot >= 0) {
                const size_t t = kv_tile(c, layer, slot, h) + (at >> 4);
                u16* d = (u16*)(ex.full + (t * 8 + (kind - 1) * 4 + p) * 32);
                if (kind == 1) { d[a_half(at & 15, r)] = f2h(lo); d[a_half(at & 15, r + 8)] = f2h(hi); }
                else           { d[a_half(r, at & 15)] = f2h(lo); d[a_half(r + 8, at & 15)] = f2h(hi); }
                if (a.decoder) {
                  const Coder x = coder(most);
                  c.kv[t * KV_TILE + kv_byte(kind == 2, p, at & 15, r)] = code_of(x, lo); c.kv[t * KV_TILE + kv_byte(kind == 2, p, at & 15, r + 8)] = code_of(x, hi);
                  if (r == 0) c.ks[t * KS_TILE + ks_byte(kind == 2, p, at & 15)] = x.scale;
                }
              }
            }
          });
        });
      });
    }
    sync_crew(g);
    // ---- S2
    stage(layer, FIRST3);
    if (same(warp < WARPS)) for (int t = sm; t < HEADS * N; t += SMS) attention(c, s, layer, t % HEADS, t / HEADS, N);
    sync_crew(g);
    // ---- S3
    if (sm < a.s3.rows * a.s3.outs) {
      const Span rows = share(N, a.s3.rows, sm % a.s3.rows), outs = share(DT, a.s3.outs, sm / a.s3.rows);
      units(outs, rows, [&](int o, int b0) {
        const float b1 = ex.c35[(layer * DT + o) * 16 + r].x, b2 = ex.c35[(layer * DT + o) * 16 + r + 8].x;
        float4 old[NT], sum[NT];
        each<0, NT>([&](auto n) { old[n.v] = getf4(ex.x + (o * N + (b0 + n.v < N ? b0 + n.v : b0)) * 32 + lane); });
        multiply(sum, w + (size_t)(FIRST3 + o * 20) * CHUNK, c.o, b0, N, 20);
        each<0, NT>([&](auto n) {
          if (same(b0 + n.v >= rows.from + rows.count)) return;
          float4 y = sum[n.v]; const float4 x = old[n.v];
          y.x = x.x + (y.x + b1); y.y = x.y + (y.y + b1); y.z = x.z + (y.z + b2); y.w = x.w + (y.w + b2);
          pass_on(o, b0 + n.v, y, ex.ln2 + (layer * DT + o) * 16);
        });
      });
    }
    sync_crew(g);
    // ---- S4
    stage(layer, FIRST4);
    if (sm < a.s4.rows * a.s4.outs) {
      const Span rows = share(N, a.s4.rows, sm % a.s4.rows), outs = share(4 * DT, a.s4.outs, sm / a.s4.rows);
      norms(c, s, rows, N);
      units(outs, rows, [&](int o, int b0) {
        const float2* k = ex.c4 + (layer * 4 * DT + o) * 16 + r;
        const float2 e0 = k[0], e1 = k[8];
        float4 sum[NT];
        multiply(sum, w + (size_t)(FIRST4 + o * 20) * CHUNK, c.u, b0, N, 20);
        each<0, NT>([&](auto n) {
          const int b = b0 + n.v;
          if (b >= rows.from + rows.count) return;
          const float4 v = sum[n.v];
          uint2* d = c.h + (o * N + b) * 32;
          each<0, 2>([&](auto j) {
            const float2 q = s.ns[(b - rows.from) * 8 + col + j.v];
            put_b(d, r, col + j.v, gelu(q.x * ((j.v ? v.y : v.x) - q.y * e0.x) + e0.y));
            put_b(d, r + 8, col + j.v, gelu(q.x * ((j.v ? v.w : v.z) - q.y * e1.x) + e1.y));
          });
        });
      });
    }
    sync_crew(g);
    // ---- S5: every SM has an eighth of the inputs
    stage(layer, FIRST5);
    if (sm < PARTS * a.s5.rows * a.s5.outs) {
      const int part = sm % PARTS, z = sm / PARTS;
      const Span rows = share(N, a.s5.rows, z % a.s5.rows), outs = share(DT, a.s5.outs, z / a.s5.rows);
      units(outs, rows, [&](int o, int b0) {
        float4 sum[NT];
        multiply(sum, w + (size_t)(FIRST5 + o * 80 + part * 10) * CHUNK, c.h + part * 40 * N * 32, b0, N, 10);
        each<0, NT>([&](auto n) { if (b0 + n.v < rows.from + rows.count) c.part[((part * DT + o) * N + b0 + n.v) * 32 + lane] = sum[n.v]; });
      });
    }
    sync_crew(g);
    // ---- S6
    stage(layer + 1, 0);
    const bool last = layer + 1 == LAYERS;
    for (int z = mine; same(z < DT * N); z += SMS * CREW) {
      const int dt = z / N, b = z % N;
      float4 v[PARTS], o = getf4(ex.x + (dt * N + b) * 32 + lane), y;
      const float b1 = ex.c35[(layer * DT + dt) * 16 + r].y, b2 = ex.c35[(layer * DT + dt) * 16 + r + 8].y;
      each<0, PARTS>([&](auto i) { v[i.v] = getf4(c.part + ((i.v * DT + dt) * N + b) * 32 + lane); });
      each<1, PARTS>([&](auto i) { add(v[0], v[i.v]); });
      y.x = o.x + (v[0].x + b1); y.y = o.y + (v[0].y + b1); y.z = o.z + (v[0].z + b2); y.w = o.w + (v[0].w + b2);
      if (layer + 1 < a.layers) pass_on(dt, b, y, c.ln1 + ((last ? 0 : layer + 1) * DT + dt) * 16);
      else {
        float* d = c.xr + (b * 8 + col) * D + dt * 16 + r;
        d[0] = y.x; d[D] = y.y; d[8] = y.z; d[D + 8] = y.w;
      }
    }
    sync_crew(g);
  }
}

// The two norms behind the last layer: a block per row, from row `from` on, to latent[to ...]
extern "C" __global__ void lm_norms(int from, int to) {
  const float* x = cx.xr + (size_t)(from + blockIdx.x) * D;
  float* y = ex.latent + (size_t)(to + blockIdx.x) * D;
  float* sum = (float*)shm;                            // [8][8]
  float v[5];                                          // 256 threads with 5 elements each
  each<0, 5>([&](auto i) { v[i.v] = x[i.v * 256 + threadIdx.x]; });
  const auto total = [&](float a) {
    each<0, 5>([&](auto d) { a += __shfl_xor_sync(~0u, a, 1 << d.v); });
    if ((threadIdx.x & 31) == 0) sum[threadIdx.x >> 5] = a;
    __syncthreads();
    a = 0.f;
    each<0, 8>([&](auto i) { a += sum[i.v]; });
    __syncthreads();
    return a;
  };
  const auto norm = [&](const float* w, const float* b) {
    float a = 0.f, q = 0.f;
    each<0, 5>([&](auto i) { a += v[i.v]; });
    const float m = total(a) * (1.f / D);
    each<0, 5>([&](auto i) { v[i.v] -= m; q = fmaf(v[i.v], v[i.v], q); });
    const float s = rsqrtf(total(q) * (1.f / D) + EPS);
    each<0, 5>([&](auto i) { const int e = i.v * 256 + threadIdx.x; v[i.v] = fmaf(v[i.v] * s, w[e], b[e]); });
  };
  norm(ex.w1, ex.b1);
  norm(ex.w2, ex.b2);
  each<0, 5>([&](auto i) { y[i.v * 256 + threadIdx.x] = v[i.v]; });
}
