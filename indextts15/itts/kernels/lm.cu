// IndexTTS 1.5 speech LM (GPT-2, 24 x 1280, 20 heads) as one persistent kernel: 128 blocks, one per SM, run all stages of a pass.
//
// Reading the weights from DRAM sets the pace of a pass, so DRAM must never be idle.  But it must not be flooded either: 6 KB on their way
// per SM saturate it, and with much more than that every other access waits in the queues of the L2 cache.  So each block
// has two warps that do nothing but copy the weights, chunk by chunk and in the order in which the SM needs them, into a ring in shared
// memory, and 10 warps for all the rest.  What waits in the ring bridges the time in which the SMs wait for each other.
//
// Stages are separated by barriers: an atomic counter in the L2 cache that thread 0 of every block increments and then polls.
//
// A "row" is one token position being processed.  Rows are columns of every matrix product, all sums are taken in the same order whatever the
// number of rows is, and residuals stay in fp32, so the result for a row is bitwise independent of what else is in the batch.  It does not depend on
// which of the positions before it are computed in the same pass either (attend).
//
// One layer, u = residual * weights of the norm (fp16):
//   S1  q, k, v = a (M u - mean M w) + c                 2 of 240 row tiles per SM (16 SMs: 1)
//   S2  attention, one SM per (head, tile of 8 rows)
//   S3  output projection, new residual                  SMs 0 .. 79 own 16 of its 1280 elements each
//   S4  hidden = gelu(...)                               2 or 3 of 320 row tiles
//   S5  second MLP matrix in 16 x 8 parts                5 row tiles, 640 of 5120 inputs
//   S6  sum of the 8 parts, new residual                 SMs 0 .. 79
// The row tiles are dealt out such that every SM reads the same amount per layer: a chunk of constants and 150 chunks of weights.
// Decoding: the rows of a sequence are a tree of guesses.  Behind the head every row draws a token (lm_sample.h), the guesses that agree with what
// was drawn are kept, a small network makes the next tree (lm_draft.h), and the next pass begins, without the host.
#include "lm_draft.h"

// What the draft network needs of the residual behind layer `layer`
template <int TILES> DEV void keep_state(const Ctx& c, const float4& y, int layer, int b) {
  const int rt = blockIdx.x, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
#pragma unroll
  for (int k = 0; k < TAPS; k++) {
    if (c.tap_layer[k] != layer) continue;
    uint2* d = c.tap + ((k * DT + rt) * TILES + b) * 32;
    put_b(d, r, col, y.x); put_b(d, r + 8, col, y.z); put_b(d, r, col + 1, y.y); put_b(d, r + 8, col + 1, y.w);
  }
}
DEV void load_rows(const Ctx& c, const View& view, const Launch& a, const Origin& p, int tiles) {
  const int i = threadIdx.x, n = i >> 1, half = i & 1;                // struct Row is two times 16 bytes
  if (n >= tiles * 8) return;
  const int s = a.S ? n / a.R : 0, r = a.S ? n % a.R : n, from = !a.S ? 0 : s < a.S ? p.from[s] : -1;
  uint4 v = half ? make_uint4(0u, 0u, 0u, ~0u) : make_uint4(~0u, ~0u, 0u, 0u);                                   // idle
  if (from >= PLACES) {
    const Start& q = p.start[from - PLACES];
    if (r == 0) v = half ? make_uint4(q.len, 1u, 0u, 0u) : make_uint4(q.slot, START, 0u, q.len);                  // limit, now; slot, tok, pos, at
  } else if (from >= 0 && (!a.S || r < a.before)) v = get4((const uint4*)(c.row + (a.S ? from * a.before + r : n)) + half);
  ((uint4*)view.row)[i] = v;
}
DEV void load_sequences(const Ctx& c, const View& view, const Launch& a, const Origin& p) {
  const int i = threadIdx.x, s = i >> 2, part = i & 3;                // struct Seq is four times 16 bytes
  if (s < a.S) {
    const int from = p.from[s];
    uint4 v = part ? make_uint4(0u, 0u, 0u, 0u) : make_uint4(~0u, 0u, 0u, 0u);
    if (from >= PLACES) {
      const Start& q = p.start[from - PLACES];
      if (part == 0) v = make_uint4(q.slot, 0u, 0u, q.most);          // slot, state, n, most
      if (part == 1) v = make_uint4(q.seed[0], q.seed[1], q.len, 0u); // seed, len, last
      if (part == 2) v = make_uint4(0u, q.first, START, 0u);          // -, first, tok, from
    } else if (from >= 0) v = get4((const uint4*)(c.seq + from) + part);
    ((uint4*)view.seq)[i] = v;
  }
  if (blockIdx.x < a.S && p.from[blockIdx.x] >= PLACES) {             // tokens that count as seen
    const Start& q = p.start[p.from[blockIdx.x] - PLACES];
    const int whole = q.punished >> 5;
    for (int k = i; k < SEEN; k += blockDim.x) c.seen[q.slot * SEEN + k] = k < whole ? ~0u : k == whole ? (1u << (q.punished & 31)) - 1u : 0u;
  }
}
// 1 / root mean square of the residual in front of `layer` for all rows, from the sums for its first norm.  One warp, before the meeting that follows
template <int TILES> DEV void keep_rms(const Ctx& c, const View& view, int layer) {
  const int i = threadIdx.x & 31;
  if (i >= TILES * 8) return;
#pragma unroll
  for (int k = 0; k < TAPS; k++) {
    if (c.tap_layer[k] != layer) continue;
    float y = 0.f;
#pragma unroll
    for (int w = 1; w <= WARPS; w++) y += view.ns[w * TILES * 8 + i].y;
    view.ti[k * 32 + i] = rsqrtf(y * (1.f / D) + 1e-6f);
  }
}

// The keys and values of the rows that were right in the last pass move from the scratch places to the end of the cache.  (Those of the first row are
// there.)  The next pass does that, for each layer while the layer before is being computed, on the SMs that own no part of the residual and have nothing
// to do in S3.  First a list of the rows, by one warp:
DEV void list_moves(const View& view, int S) {
  const int i = threadIdx.x & 31;
  int k = i, at = -1, all = 0;
  u32 bits = 0;
#pragma unroll 1
  for (int s = 0; s < S; s++) {
    const Seq& q = view.seq[s];
    const u32 b = going(q) ? q.last & ~1u : 0u;
    const int n = __popc(b);
    if (at < 0) { if (k < n) { at = s; bits = b; } else k -= n; }
    all += n;
  }
  if (at >= 0) {
    const Seq& q = view.seq[at];
    const int to = q.len - __popc(bits) + k;
#pragma unroll 1
    for (; k > 0; k--) bits &= bits - 1;
    Move m; m.slot = q.slot; m.from = (short)(__ffs(bits) - 1); m.to = (short)to;
    view.move[1 + i] = m;
  }
  if (i == 0) view.move[0].slot = all;
}
// Then 16 channels of a key or value for every half of a warp, all SMs from DT on
DEV void settle(const Ctx& c, const View& view, int layer) {
  constexpr int UNITS = HEADS * 8, ALL = (SMS - DT) * WARPS * 2, N = 2;               // tiles of 16 channels; items that are done at a time; and by each
  const int lane = threadIdx.x & 31, e = lane & 15, end = view.move[0].slot * UNITS;
#pragma unroll 1
  for (int first = ((blockIdx.x - DT) * WARPS + (threadIdx.x >> 5)) * 2; same(first < end); first += N * ALL) {
    u8 v[N], s[N]; u8 *to[N], *to_s[N];
    each<0, N>([&](auto n) {
      const int item = first + (lane >> 4) + n.v * ALL, unit = item % UNITS, part = unit & 3;
      const bool on = item < end, value = unit & 4;
      const Move m = view.move[on ? 1 + item / UNITS : 1];
      const size_t old = kv_tile(c, layer, m.slot, unit >> 3) + c.PT - SCRATCH + (m.from >> 4), now = kv_tile(c, layer, m.slot, unit >> 3) + (m.to >> 4);
      to[n.v] = on ? c.kv + now * KV_TILE + kv_byte(value, part, m.to & 15, e) : nullptr;
      to_s[n.v] = on && e == 0 ? c.ks + now * KS_TILE + ks_byte(value, part, m.to & 15) : nullptr;       // one lane moves the scale
      v[n.v] = on ? getb(c.kv + old * KV_TILE + kv_byte(value, part, m.from & 15, e)) : (u8)0;
      s[n.v] = on && e == 0 ? getb(c.ks + old * KS_TILE + ks_byte(value, part, m.from & 15)) : (u8)0;
    });
    each<0, N>([&](auto n) { if (to[n.v]) putb(to[n.v], v[n.v]); if (to_s[n.v]) putb(to_s[n.v], s[n.v]); });
  }
}

// One pass.  A function of its own, as is what follows it (lm_draft.h): code that needs many registers at one place makes the compiler move values to
// local memory everywhere in the same function, and every barrier empties the cache that this lives in.
template <int TILES>
__device__ __noinline__ Gate layers(Gate g, const int pass) {
  const Ctx& c = cx;
  const View view(TILES);
  const Launch a = *view.launch;
  const Ring ring(a);
  const int sm = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  float4 *xs = view.xs, *area = view.area;
  float2* ns = view.ns;
  const Constants& k = *view.k;
  const bool owner = sm < DT;
  const int rows1 = tiles_s1(sm), rows4 = tiles_s4(sm), R = a.R, jobs = R < 8 ? TILES * 8 / R : TILES;
  constexpr int G = (TILES + 1) >> 1;                                              // tiles of 16 rows, for the new keys and values
  int chunk = pass * ((a.last - a.first) * LAYER_CHUNKS + (a.head ? HEAD_CHUNKS : 0));        // number of the first chunk of the next stage
  {
    const int first_layer = a.first, last_layer = a.last;
    // ---- embedding: every owner computes its 16 elements for all rows
    if (owner) {
      for (int b = warp; same(b < TILES); b += WARPS) {
        const Row* row = view.row + b * 8 + col;
        float4 v;
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int slot = row[j].slot, tok = row[j].tok, at = sm * 16 + r;
          float lo = 0.f, hi = 0.f;
          if (slot >= 0) {
            if (tok >= 0) { const float* e = c.emb + tok * D + at; const float* p = c.pos + row[j].pos * D + at; lo = e[0] + p[0]; hi = e[8] + p[8]; }
            else { const float* e = c.upload + (b * 8 + col + j) * D + at; lo = e[0]; hi = e[8]; }
          }
          if (j) { v.y = lo; v.w = hi; } else { v.x = lo; v.z = hi; }
        }
        xs[b * 32 + lane] = v;
        publish<COPIES>(c.u, c.pn, v, c.ln1 + first_layer * D + sm * 16, sm, b, TILES);
      }
    } else if (a.S) {
      if (same(warp == 0)) list_moves(view, a.S);
      meet();
      settle(c, view, first_layer);
    }
    sync_all(g);
    const uint2* u = c.u + COPY * DT * TILES * 32;
    const float2* pn = c.pn + COPY * DT * TILES * 8;
    for (int layer = first_layer; layer < last_layer; layer++) {
      // ---- S1
      if (same(warp == 7)) constants(ring, chunk, LAYER_K, view.k);            // (before the products: the ring may be too small for the chunks behind these)
      products<TILES>(u, pn, chunk + LAYER_K, rows1, 20);
      if (a.S && same(warp == 1)) keep_rms<TILES>(c, view, layer);
      chunk += LAYER_K + 20 * rows1;
      meet();
      for (int z = warp; same(z < rows1 * TILES); z += WARPS) {
        const int i = z / TILES, tile = z % TILES, rt = tile_s1(sm, i), kind = rt / DT, h = (rt % DT) >> 2, p = rt & 3;
        const float4 v = total<TILES>(area, rows1, i, tile);
        const float2 e0 = k.c1[i][r], e1 = k.c1[i][r + 8];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const float2 n = ns[tile * 8 + col + j];
          const float lo = n.x * ((j ? v.y : v.x) - n.y * e0.x) + e0.y, hi = n.x * ((j ? v.w : v.z) - n.y * e1.x) + e1.y;
          if (kind == 0) {
            uint2* d = c.q + (rt * TILES + tile) * 32;
            put_b(d, r, col + j, lo * 0.125f); put_b(d, r + 8, col + j, hi * 0.125f);      // 1 / sqrt(64) goes into the query
          } else {
            const int y = tile * 8 + col + j, slot = view.row[y].slot, at = view.row[y].at;
            const bool on = slot >= 0, value = kind == 2;
            const Coder x = coder(max_rows(on ? fmaxf(fabsf(lo), fabsf(hi)) : 0.f));
            const u8 b0 = on ? code_of(x, lo) : (u8)128, b1 = on ? code_of(x, hi) : (u8)128;
            u8* d = c.fresh + (h * G + (y >> 4)) * KV_TILE;              // for the rows of this pass
            putb(d + kv_byte(value, p, y & 15, r), b0); putb(d + kv_byte(value, p, y & 15, r + 8), b1);
            if (r == 0) putb(c.fresh_s + (h * G + (y >> 4)) * KS_TILE + ks_byte(value, p, y & 15), x.scale);
            if (on) {                                                    // for those that follow.  (Attention may read other parts of the same tile at this time)
              const size_t t = kv_tile(c, layer, slot, h) + (at >> 4);
              d = c.kv + t * KV_TILE;
              putb(d + kv_byte(value, p, at & 15, r), b0); putb(d + kv_byte(value, p, at & 15, r + 8), b1);
              if (r == 0) putb(c.ks + t * KS_TILE + ks_byte(value, p, at & 15), x.scale);
            }
          }
        }
      }
      arrive(g);
      // ---- S2.  Not on the SMs that own a part of the residual, as far as there are others
      bool waiting = true;
      for (int t = SMS - 1 - sm; t < HEADS * jobs; t += SMS) { attend<TILES>(c, g, view, layer, t % HEADS, t / HEADS, R, waiting); waiting = false; }
      if (same(waiting)) leave(g);
      sync_all(g);
      // ---- S3
      if (owner) {
        products<TILES>(c.o + COPY * DT * TILES * 32, nullptr, chunk, 1, 20);
        chunk += 20;
        meet();
        const float b0 = k.c35[r].x, b1 = k.c35[r + 8].x;
        for (int tile = warp; same(tile < TILES); tile += WARPS) {
          float4 v = total<TILES>(area, 1, 0, tile);
          const float4 o = xs[tile * 32 + lane];
          v.x = o.x + (v.x + b0); v.y = o.y + (v.y + b0); v.z = o.z + (v.z + b1); v.w = o.w + (v.w + b1);
          xs[tile * 32 + lane] = v;
          publish<COPIES>(c.u, c.pn, v, k.ln2, sm, tile, TILES);
        }
      } else if (a.S && layer + 1 < last_layer) settle(c, view, layer + 1);
      sync_all(g);
      // ---- S4
      products<TILES>(u, pn, chunk, rows4, 20);
      chunk += 20 * rows4;
      meet();
      for (int z = warp; same(z < rows4 * TILES); z += WARPS) {
        const int i = z / TILES, tile = z % TILES, rt = tile_s4(sm, i);
        const float4 v = total<TILES>(area, rows4, i, tile);
        const float2 e0 = k.c4[i][r], e1 = k.c4[i][r + 8];
        uint2* d = c.h + (rt * TILES + tile) * 32;
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const float2 n = ns[tile * 8 + col + j];
          put_b(d, r, col + j, gelu(n.x * ((j ? v.y : v.x) - n.y * e0.x) + e0.y));
          put_b(d, r + 8, col + j, gelu(n.x * ((j ? v.w : v.z) - n.y * e1.x) + e1.y));
        }
      }
      sync_all(g);
      // ---- S5.  Row tiles sm / 8 * 5 + (0 .. 4), inputs from (sm % 8) * 640 on
      for (int first = 0, rows = MOST<TILES>; first < 5; first += rows, rows = 5 - first) {
        products<TILES>(c.h + (sm & 7) * 40 * TILES * 32, nullptr, chunk, rows, 10);
        chunk += 10 * rows;
        meet();
        for (int z = warp; same(z < rows * TILES); z += WARPS)
          c.part[(((sm & 7) * DT + (sm >> 3) * 5 + first + z / TILES) * TILES + z % TILES) * 32 + lane] = total<TILES>(area, rows, z / TILES, z % TILES);
        if (MOST<TILES> < 5) meet();                                       // (the next sums go to the same place)
      }
      sync_all(g);
      // ---- S6
      if (owner) {
        for (int b = warp; same(b < TILES); b += WARPS) {
          const float4* p = c.part + (sm * TILES + b) * 32 + lane;
          float4 v[8];
          each<0, 8>([&](auto i) { v[i.v] = getf4(p + i.v * DT * TILES * 32); });
          each<1, 8>([&](auto i) { add(v[0], v[i.v]); });
          const float b0 = k.c35[r].y, b1 = k.c35[r + 8].y;
          const float4 o = xs[b * 32 + lane];
          float4 y;
          y.x = o.x + (v[0].x + b0); y.y = o.y + (v[0].y + b0); y.z = o.z + (v[0].z + b1); y.w = o.w + (v[0].w + b1);
          xs[b * 32 + lane] = y;
          if (a.S) keep_state<TILES>(c, y, layer + 1, b);
          if (layer + 1 < LAYERS) publish<COPIES>(c.u, c.pn, y, k.ln1, sm, b, TILES);
          else publish_last(c, y, k, view.ke, sm, b, TILES);
        }
      }
      sync_all(g);
    }
    if (!a.head) return g;
    // ---- head: row tiles sm + 128 i of 512.  First the two norms: (1 / standard deviation, mean) of each, for every row
    constexpr int PART = TILES > 2 ? 2 : 4;                 // row tiles at a time
    float4* norms = (float4*)ns;                            // [TILES * 8]
    float2* ends = ns + 2 * TILES * 8;                      // [TILES * 8] the last two tokens' products with the residual
    u32 *keys = (u32*)(area + 5 * PART * TILES * 32), *hit = keys + 80 * TILES * 8;             // logits of this SM with the penalty (key_of), and whom that hits
    u32 seen[5];
    if (a.S && same(warp == 4)) ask_seen(seen, c, view, TILES * 8);
    for (int b = 0; b < TILES; b++) {
      float4 s0 = ZERO4, s1 = ZERO4;
      for (int t = warp * 4 + (lane >> 3); t < DT; t += WARPS * 4) {
        const float4* pf = c.pf + ((t * TILES + b) * 8 + (lane & 7)) * 2;
        add(s0, getf4(pf)); add(s1, getf4(pf + 1));
      }
#pragma unroll
      for (int s = 8; s < 32; s <<= 1) {
        s0.x += __shfl_xor_sync(~0u, s0.x, s); s0.y += __shfl_xor_sync(~0u, s0.y, s); s0.z += __shfl_xor_sync(~0u, s0.z, s); s0.w += __shfl_xor_sync(~0u, s0.w, s);
        s1.x += __shfl_xor_sync(~0u, s1.x, s); s1.y += __shfl_xor_sync(~0u, s1.y, s); s1.z += __shfl_xor_sync(~0u, s1.z, s); s1.w += __shfl_xor_sync(~0u, s1.w, s);
      }
      if (lane < 8) { area[(warp * TILES + b) * 16 + lane] = s0; area[(warp * TILES + b) * 16 + 8 + lane] = s1; }
    }
    meet();
    if (threadIdx.x < TILES * 8) {
      const int b = threadIdx.x >> 3, i = threadIdx.x & 7;
      float4 X = area[b * 16 + i], Y = area[b * 16 + 8 + i];
#pragma unroll
      for (int z = 1; z < WARPS; z++) { add(X, area[(z * TILES + b) * 16 + i]); add(Y, area[(z * TILES + b) * 16 + 8 + i]); }
      const float s = 1.f / D, m = X.x * s, n = rsqrtf(X.y * s - m * m + EPS);               // first norm: y = n (x - m) w_f + b_f
      const float m1 = n * (X.z * s - m * c.means[0]) + c.means[1];                          // mean of y
      const float e2 = n * n * (X.w * s - 2.f * m * Y.x * s + m * m * c.means[2]) + 2.f * n * (Y.y * s - m * 0.5f * c.means[3]) + c.means[4];     // mean of y^2
      norms[threadIdx.x] = make_float4(n, m, rsqrtf(e2 - m1 * m1 + EPS), m1);
      ends[threadIdx.x] = make_float2(Y.z, Y.w);
#pragma unroll
      for (int z = 0; z < TAPS; z++) if (a.S && c.tap_layer[z] == last_layer) view.ti[z * 32 + threadIdx.x] = rsqrtf(X.y * s + 1e-6f);
    }
    if (a.S && same(warp == 4)) put_seen(seen, view, hit, TILES * 8, R);
    if (same(warp == WARPS - 1)) constants(ring, chunk, LAYER_K, view.k);
    chunk += LAYER_K;
    meet();
    const float4* kh = (const float4*)view.k;                                                // [4][16] constants of the head
    const auto logit = [](const float4& n, const float4& k, float v) { return n.z * (n.x * (v - n.y * k.x) + k.y - n.w * k.z) + k.w; };
    const auto leave_it = [&](int row, int id, int place, float x, bool seen) {
      c.logits[row * 16 * VT + id] = x;
      if (a.S) keys[place * TILES * 8 + row] = key_of(punished(x, seen), id);
    };
#pragma unroll 1
    for (int start = 0; start < 4; start += PART) {
      products<TILES>(u, nullptr, chunk, PART, 20);
      chunk += 20 * PART;
      meet();
      if (same(warp < PART * TILES)) {
        const int i = start + warp / TILES, tile = warp % TILES, id = (sm + i * SMS) * 16 + r;
        const float4 v = total<TILES>(area, PART, i - start, tile);
        const float4 g0 = kh[i * 16 + r], g1 = kh[i * 16 + r + 8];
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int row = tile * 8 + col + j;
          const float4 n = norms[row];
          const u32 bits = a.S ? hit[i * 32 + row] >> r : 0u;
          leave_it(row, id, i * 16 + r, logit(n, g0, j ? v.y : v.x), bits & 1);
          leave_it(row, id + 8, i * 16 + r + 8, logit(n, g1, j ? v.w : v.z), bits >> 8 & 1);
        }
      } else if (same(sm == 0 && start == 0 && warp == WARPS - 1) && lane < TILES * 8) {     // the last two tokens
        const float2 v = ends[lane];
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const float* z = c.ends_k[e];
          leave_it(lane, VS * 16 + e, 64 + e, logit(norms[lane], make_float4(z[0], z[1], z[2], z[3]), e ? v.y : v.x), a.S && (hit[4 * 32 + lane] >> e & 1));
        }
      }
      meet();
    }
    if (!a.S) return g;
    best_keys<TILES>(c, keys);
  }
  return g;
}

template <int TILES>
DEV void run(const Launch& a, const Origin& p) {
  const Ctx& c = cx;
  const View view(TILES);
  {
    const Ring ring(a);
    for (int i = threadIdx.x; i < ring.size; i += blockDim.x) { ring.full[i] = 0; ring.used[i] = i - ring.size + 1; }
    load_rows(c, view, a, p, TILES);
    load_sequences(c, view, a, p);
    if (a.S && threadIdx.x < 64) view.kd[threadIdx.x] = c.db[blockIdx.x * 64 + threadIdx.x];
    if (a.head && blockIdx.x < DT && threadIdx.x < 32) view.ke[threadIdx.x] = c.ends[(threadIdx.x >> 4) * D + blockIdx.x * 16 + (threadIdx.x & 15)];
    if (threadIdx.x == 0) { view.feed->fed = 0; view.feed->stop = 0; }
    if (threadIdx.x == 0) *view.launch = a;
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    if (same(warp >= WARPS)) {
      Route r;
      r.w = c.w + (size_t)a.first * LAYER_CHUNKS * (SMS * CHUNK); r.layers = a.last - a.first; r.first_layer = a.first; r.passes = a.passes;
      r.rows = r.layers * LAYER_CHUNKS + (a.head ? HEAD_CHUNKS : 0); r.front = c.counter + 64 + (a.number & 63);
      const size_t end = (size_t)r.rows * (SMS * CHUNK) + (a.S && a.R > 1 ? (size_t)c.dw_units * 1024 : 0);
      r.windows = (int)((end + 8191) / 8192);
      if (same(warp == WARPS)) feeder(ring, *view.feed, r);
      else pump(c, view, r, TILES * 8);
      return;
    }
  }
  Gate g; g.c = c.counter + (a.number & 63); g.goal = 0u; g.error = c.error; g.on = !a.S || any_going(view, a.S);
  if (blockIdx.x == 0 && threadIdx.x == 0) c.counter[(a.number + 32) & 63] = c.counter[64 + ((a.number + 32) & 63)] = 0;
#ifndef NO_DECODE
  if (same(!g.on)) { sync_all(g); store(c, view, a.S, a.R); }               // all of its sequences have ended, but the next launch finds them in this order
#endif
  for (int pass = 0; pass < a.passes && same(g.on); pass++) {
    g = layers<TILES>(g, pass);
#ifndef NO_DECODE
    if (a.S) g = a.S * a.C <= 8 || a.R == 1 ? between<TILES, 1>(g, pass + 1 == a.passes) : between<TILES, 2>(g, pass + 1 == a.passes);
#endif
  }
  if (threadIdx.x == 0) view.feed->stop = 1;
}
#if !defined(ONLY) || ONLY == 1
extern "C" __global__ void lm_pass_1(Launch a, Origin p) { run<1>(a, p); }
#endif
#if !defined(ONLY) || ONLY == 2
extern "C" __global__ void lm_pass_2(Launch a, Origin p) { run<2>(a, p); }
#endif
#if !defined(ONLY) || ONLY == 4
extern "C" __global__ void lm_pass_4(Launch a, Origin p) { run<4>(a, p); }
#endif
