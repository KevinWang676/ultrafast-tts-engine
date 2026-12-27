// What happens between two passes: every row draws, the guesses that were right are kept, and the draft network guesses a tree of tokens for the next
// pass.  Its state is a vector of D elements:
//   a_0 = sum of W_k h_k / rms(h_k)                          h_k: residual behind layer tap_layer[k] of the row that led to the last token
//   y_j = a_(j-1) + E[token] + P[position]                   of a node of level j - 1 (the root is level 0)
//   y'_j = y_j + W2 gelu(W1 y_j / rms(y_j) + b1) + b2,  a_j = y'_j / rms(y'_j),  scores of the tokens of level j: W3 a_j
// (a_0 is not normalised.)  What the language model draws depends on fixed random numbers, so the network adds the same ones to its scores.
//
// Everything here is short, so what counts are the barriers and the way to the L2 cache and back.  Sequences, trees and rows are kept by every SM for
// itself (all compute the same from the same numbers), and weights are asked for before the barrier in front of the stage that needs them.
#pragma once
#include "lm_sample.h"

#define NODES 192             // of all trees, at most: S (1 + C depth), rounded up to multiples of 4 for each
#define GUESSES 512           // in the lists from which the nodes of a level are taken
#define FUSE_SMS 40           // SMs that share the first matrix of a tap, with 2 of its 80 row tiles each
#define AT_FC 40              // chunks of an SM in front of W1, W2, W3
#define AT_PR (AT_FC + 60)
#define AT_HD (AT_PR + 50)
#define HEAD_ROWS 4           // row tiles of W3 per SM: tokens 0 .. 8191, the ones that begin and end a sequence are never guessed

// The trees of all sequences.  Sequence s has the nodes from s * stride(a) on, level by level, the first one is the root; parents are counted from there
struct Tree {
  float p[NODES]; int tok[NODES], parent[NODES], level[NODES], place[NODES];       // p: how likely the node and all before it are right (0: no node)
  int count[PLACES], first[PLACES], more[PLACES], guesses[PLACES];                 // nodes; the first one of the last level; whether it still grows; entries of its list
};
DEV int stride(const Launch& a) { return (1 + a.C * a.depth + 3) & ~3; }

DEV bool going(const Seq& q) { return q.slot >= 0 && q.state == 0; }
DEV bool any_going(const View& view, int S) {
  bool any = false;
  for (int s = 0; s < S; s++) any = any || going(view.seq[s]);
  return any;
}
// Row `at` of sequence q's coming pass
DEV Row row_of(const Ctx& c, const Seq& q, int tok, int level, int at, u32 now) {
  Row r;
  r.slot = q.slot; r.tok = tok; r.pos = q.first + q.n - 1 + level; if (r.pos > 802) r.pos = 802;
  r.at = at ? (c.PT - SCRATCH) * 16 + at : q.len; r.limit = q.len; r.now = now; r._[0] = r._[1] = 0;      // the first row is certain: straight to its place
  return r;
}
DEV void plant_roots(const View& view, Tree& t, const Launch& a, int columns) {
  const int i = threadIdx.x, S = a.S, C = a.C, N = stride(a);
  if (i < S * N) {
    const int s = i / N;
    const bool root = i == s * N;
    t.p[i] = root ? 1.f : 0.f;
    if (root) { t.tok[i] = view.seq[s].tok; t.parent[i] = t.level[i] = 0; t.count[s] = 1; t.first[s] = t.guesses[s] = 0; t.more[s] = going(view.seq[s]); }
  }
  if (i < columns) {
    const int s = i / C;
    view.col[i].tok = s < S && i % C == 0 && going(view.seq[s]) ? view.seq[s].tok : -1; view.col[i].parent = i;
  }
}
// A guess of the last pass that was wrong has drawn a token all the same.  If a node of the new tree stands at the same position, the language model draws
// the token behind it with the same random numbers, and it is often the same one: the more so the more of the last tokens agree.  One warp; -> the token that the
// best such row has drawn (-1: none) and how much that counts against the network
struct Vote { int tok; float share; };
DEV Vote vote(const Ctx& c, const View& view, const Tree& t, const Launch& a, int s, int node, int level) {
  const int lane = threadIdx.x & 31, R = a.R, N = s * stride(a);
  const Seq& q = view.seq[s];
  const Row* rows = view.row + s * R;
  int row = lane < R ? lane : 0, agree = 0;
  const bool here = lane < R && rows[row].slot >= 0 && !(q.last >> row & 1) && rows[row].pos == q.first + q.n - 2 + level;
  bool equal = here;
#pragma unroll 1
  for (int back = 0; back < 2; back++) {
    equal = equal && rows[row].tok == t.tok[N + node];
    agree += equal;
    if (same(node == 0)) break;
    node = t.parent[N + node];
    const u32 above = rows[row].now & ~(1u << row);
    if (above) row = 31 - __clz(above); else equal = false;
  }
  int best = here ? agree * 32 + 31 - lane : -1;                              // (the rows are in the order of their chances)
  each<0, 5>([&](auto d) { const int o = __shfl_xor_sync(~0u, best, 1 << d.v); best = o > best ? o : best; });
  Vote v; v.tok = -1; v.share = 0.f;
  if (same(best >= 0)) { const int tok = view.win[s * R + 31 - (best & 31)]; if (tok < START) { v.tok = tok; v.share = c.trust[best >> 5]; } }
  return v;
}
// Adds the best guesses of this level to the trees.  Leaves the columns for the next level.  A tree stops when deeper guesses would not make it into
// the next pass any more.  False: all have stopped
template <int T> DEV bool grow(const Ctx& c, const View& view, Tree& t, const Launch& a, int level) {
  const int i = threadIdx.x, warp = i >> 5, lane = i & 31, S = a.S, C = a.C, R = a.R, N = stride(a);
  // The guesses that are likely enough to matter, of every column.  Those of all columns of a tree exclude each other, so there are at most 1 / least
  const int room = S < 4 ? 160 : GUESSES / S & ~1;
  const float least = S < 4 ? 0x1p-7f : 1.06f / GUESSES * S;
  u64* list = (u64*)view.area;                                               // [S][room] (p, column << 16 | token), all bits of the latter turned around
  if (same(warp < 8)) {
    uint4 x[T][4];
    each<0, T>([&](auto b) { const float4* from = (const float4*)(c.cand + (size_t)(b.v * 8 + warp) * SMS * 2) + lane; each<0, 4>([&](auto j) { x[b.v][j.v] = get4(from + j.v * 32); }); });
    each<0, T>([&](auto b) {
      const int k = b.v * 8 + warp, s = k / C;
      if (same(view.col[k].tok < 0)) return;
      float v[8]; int id[8];
      each<0, 4>([&](auto j) { const uint4& y = x[b.v][j.v]; v[j.v * 2] = __uint_as_float(y.x); id[j.v * 2] = y.y; v[j.v * 2 + 1] = __uint_as_float(y.z); id[j.v * 2 + 1] = y.w; });
      float top = v[0], all = 0.f;
      each<1, 8>([&](auto j) { top = fmaxf(top, v[j.v]); });
      each<0, 5>([&](auto d) { top = fmaxf(top, __shfl_xor_sync(~0u, top, 1 << d.v)); });
      each<0, 8>([&](auto j) { v[j.v] = expf((v[j.v] - top) * c.tau); all += v[j.v]; });
      each<0, 5>([&](auto d) { all += __shfl_xor_sync(~0u, all, 1 << d.v); });
      const int node = t.first[s] + k % C;
      const Vote w = vote(c, view, t, a, s, node, level);
      const float chance = t.p[s * N + node], share = chance * w.share, scale = chance * (1.f - w.share) * c.reach / all;
      u32 in[8]; int n = 0;
      bool found = w.tok < 0;
      each<0, 8>([&](auto j) {
        v[j.v] *= scale;
        if (id[j.v] == w.tok) { v[j.v] += share; found = true; }
        in[j.v] = __ballot_sync(~0u, v[j.v] >= least); n += __popc(in[j.v]);
      });
      const bool more = !same(found) && share >= least;                      // the network has not thought of it
      n += more;
      if (same(n == 0)) return;
      int at = lane == 0 ? atomicAdd(&t.guesses[s], n) : 0;
      at = s * room + __shfl_sync(~0u, at, 0);
      each<0, 8>([&](auto j) {
        if (in[j.v] >> lane & 1) list[at + __popc(in[j.v] & ((1u << lane) - 1))] = (u64)(u32)__float_as_int(v[j.v]) << 32 | ~(u32)((k % C) << 16 | id[j.v]);
        at += __popc(in[j.v]);
      });
      if (more && lane == 0) list[at] = (u64)(u32)__float_as_int(share) << 32 | ~(u32)((k % C) << 16 | w.tok);
    });
  }
  meet();
  // the C best ones of a tree become nodes
#pragma unroll 1
  for (int e = i; e < S * room; e += WARPS * 32) {
    const int s = e / room, j = e % room, n = t.guesses[s];
    if (j >= n) continue;
    const u64 own = list[e];
    int r = 0;
#pragma unroll 2
    for (int o = 0; o < n; o += 2) { const ulonglong2 v = *(const ulonglong2*)(list + s * room + o); r += (v.x > own) + (o + 1 < n && v.y > own); }
    if (r < C) {
      const int at = s * N + t.count[s] + r; const u32 id = ~(u32)own;
      t.p[at] = __int_as_float((int)(own >> 32)); t.tok[at] = id & 0xFFFF; t.parent[at] = t.first[s] + (id >> 16); t.level[at] = level;
    }
  }
  meet();
  // nodes that beat whatever may follow
#pragma unroll 1
  for (int s = warp; same(s < S); s += WARPS) {
    if (same(!t.more[s])) continue;
    const int count = t.count[s] + C; const float* p = t.p + s * N; const float next = p[count - C] * 0.6f;
    int better = 0;
#pragma unroll 1
    for (int b = 0; same(b < count); b += 32) better += __popc(__ballot_sync(~0u, b + lane > 0 && b + lane < count && p[b + lane < count ? b + lane : 0] >= next));
    if (lane == 0) { t.more[s] = better < R - 1 && level < a.depth && next > 0.f; t.first[s] = count - C; t.count[s] = count; t.guesses[s] = 0; }
  }
  meet();
  Column x;
  if (i < T * 8) {
    const int s = i / C, n = s < S ? s * N + t.first[s] + i % C : 0, tok = t.tok[n];
    const bool on = s < S && t.more[s] && t.p[n] > 0.f;
    x.tok = on ? tok : -1; x.parent = on ? s * C + t.parent[n] - (level == 1 ? 0 : t.first[s] - C) : i;
    const Column& up = view.col[x.parent];
    each<0, 4>([&](auto k) { x.seen[k.v] = up.seen[k.v] | (on && tok >> 4 == blockIdx.x + k.v * SMS ? 1u << (tok & 15) : 0u); });
  }
  bool any = false;
#pragma unroll 1
  for (int s = 0; s < S; s++) any = any || t.more[s];
  meet();
  if (i < T * 8) view.col[i] = x;
  meet();
  return any;
}
// The nodes with the best chances become the rows of the next pass, the best one first.  An ancestor has better chances than its descendants and a smaller
// number, so it comes before them.
DEV void plant(const Ctx& c, const View& view, Tree& t, const Launch& a) {
  const int i = threadIdx.x, S = a.S, R = a.R, N = stride(a), s = i / N, j = i % N;
  const bool mine = i < S * N;
  if (mine) {
    const float* p = t.p + s * N; const float own = p[j];
    const int n = t.count[s];
    int r = 0;
    if (own > 0.f)
#pragma unroll 2
      for (int o = 0; o < n; o += 4) {
        const float4 q = *(const float4*)(p + o);
        r += (q.x > own || (q.x == own && o < j)) + (q.y > own || (q.y == own && o + 1 < j)) + (q.z > own || (q.z == own && o + 2 < j)) + (q.w > own || (q.w == own && o + 3 < j));
      }
    t.place[i] = own > 0.f && r < R ? r : -1;
  }
  if (i < S * R) view.row[i].slot = -1;
  meet();
  if (mine && t.place[i] >= 0 && going(view.seq[s])) {
    u32 now = 0;
#pragma unroll 1
    for (int x = j;; x = t.parent[s * N + x]) { now |= 1u << t.place[s * N + x]; if (x == 0) break; }
    view.row[s * R + t.place[i]] = row_of(c, view.seq[s], t.tok[i], t.level[i], t.place[i], now);
  }
  meet();
}
// The next launch goes on from here
DEV void store(const Ctx& c, const View& view, int S, int R) {
  const int sm = blockIdx.x, i = threadIdx.x;
  meet();
  if (sm >= S) return;
  if (i < sizeof(Seq) / 16) ((uint4*)(c.seq + sm))[i] = ((const uint4*)(view.seq + sm))[i];
  if (i < R * (sizeof(Row) / 16)) ((uint4*)(c.row + sm * R))[i] = ((const uint4*)(view.row + sm * R))[i];
}

// ---- the stages of the network.  T: tiles of 8 columns
// The products of a stage: as `products` does it, but with weights that are in the L2 cache already.  Every warp asks for all of its chunks before the
// barrier in front of the stage (if there is one), so that they arrive while it waits.  Then for its inputs, in + (64 inputs * 4 + t) * step + off for each
// tile of columns, TURNS columns of inputs per warp.  Leaves the sums in `part`, and with NORMS the 1 / root mean square of the inputs in ns.
template <int T, int ROWS, int TURNS, bool NORMS, bool WAIT>
DEV void stage(Gate& g, const u8* w, const uint2* in, int step, int2 off, const float2* pn, float2* ns, float4* part) {
  const int warp = threadIdx.x >> 5;
  Thin a[TURNS][ROWS];
  each<0, TURNS>([&](auto k) { each<0, ROWS>([&](auto i) { fetch(a[k.v][i.v], w + (size_t)((k.v * WARPS + warp) * ROWS + i.v) * (SMS * THIN)); }); });
  if (WAIT) sync_all(g);
  uint2 x[TURNS][4][T];
  const uint2* p = in + warp * TURNS * 4 * step;
  each<0, TURNS>([&](auto k) { each<0, 4>([&](auto t) { each<0, T>([&](auto b) { x[k.v][t.v][b.v] = get2(p + (k.v * 4 + t.v) * step + (b.v ? off.y : off.x)); }); }); });
  Sums<T> sums;
  if (NORMS) ask_sums(sums, pn);
  float4 sum[MOST<T>][T];
  each<0, MOST<T>>([&](auto i) { each<0, T>([&](auto b) { sum[i.v][b.v] = ZERO4; }); });
#pragma unroll 1
  for (int k = 0;;) {                                                     // (a loop: most of the time that a pass spends here goes into fetching instructions)
    each<0, ROWS>([&](auto i) {
      uint2 s[T];
      each<0, T>([&](auto b) { s[b.v] = make_uint2(0u, 0u); });
      each<0, 4>([&](auto t) {
        const uint4 tile = unpack(a[0][i.v], t.v);
        each<0, T>([&](auto b) { mma16(s[b.v], tile, x[0][t.v][b.v].x, x[0][t.v][b.v].y); });
      });
      const float f0 = lo2f(a[0][i.v].s) * 8.f, f1 = hi2f(a[0][i.v].s) * 8.f;
      each<0, T>([&](auto b) {
        float4& u = sum[i.v][b.v]; const uint2& v = s[b.v];
        u.x += lo2f(v.x) * f0; u.y += hi2f(v.x) * f0; u.z += lo2f(v.y) * f1; u.w += hi2f(v.y) * f1;
      });
    });
    if (same(++k >= TURNS)) break;
    each<0, ROWS>([&](auto i) { a[0][i.v] = a[TURNS - 1][i.v]; });
    each<0, 4>([&](auto t) { each<0, T>([&](auto b) { x[0][t.v][b.v] = x[TURNS - 1][t.v][b.v]; }); });
  }
  if (NORMS) put_sums(sums, ns);
  gather<T>(sum, part, ROWS);
  if (NORMS && warp == 1) finish_sums<T>(ns, true);                       // (it has nothing to add in gather)
  meet();
}
// The hidden layer
template <int T, int ROWS> DEV void hidden(const Ctx& c, Gate& g, const View& view, const u8* w, const uint2* u, int2 across, const float2* pn) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  stage<T, ROWS, 2, true, true>(g, w, u, T * 32, across, pn, view.ns, view.area);
  if (same(warp >= ROWS * T)) return;
  const int i = warp / T, b = warp % T;
  const float4 v = total<T>(view.area, ROWS, i, b);
  const float b0 = view.kd[i * 16 + r], b1 = view.kd[i * 16 + r + 8];
  uint2* d = c.h + (tile_s4(blockIdx.x, i) * T + b) * 32;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const float inv = view.ns[b * 8 + col + j].x;
    put_b(d, r, col + j, gelu(inv * (j ? v.y : v.x) + b0)); put_b(d, r + 8, col + j, gelu(inv * (j ? v.w : v.z) + b1));
  }
}
// The state of a column tile for all SMs: as inputs of the next matrix, u [COPIES][DT][T][32], with the sums for its norm, pn [COPIES][DT][T * 8]
template <int T> DEV void spread(const Ctx& c, const float4& v, int tile) {
  const int lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane);
  const float2 n0 = make_float2(sum_rows(v.x + v.z), sum_rows(v.x * v.x + v.z * v.z)), n1 = make_float2(sum_rows(v.y + v.w), sum_rows(v.y * v.y + v.w * v.w));
  const u16 h[4] = {f2h(v.x), f2h(v.z), f2h(v.y), f2h(v.w)};
#pragma unroll 1
  for (int y = 0; y < COPIES; y++) {
    const int at = (y * DT + blockIdx.x) * T + tile;
    u16* d = (u16*)(c.u + at * 32);
    d[b_half(r, col)] = h[0]; d[b_half(r + 8, col)] = h[1]; d[b_half(r, col + 1)] = h[2]; d[b_half(r + 8, col + 1)] = h[3];
    if (r == 0) *(float4*)(c.pn + at * 8 + col) = make_float4(n0.x, n0.y, n1.x, n1.y);
  }
}
// The two best tokens of this SM's part of the vocabulary for every column
template <int T> DEV void candidates(const Ctx& c, const float* score /* [16 HEAD_ROWS][T * 8] */) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (same(warp >= 8)) return;
  each<0, T>([&](auto b) {
    const int k = b.v * 8 + warp;
    float v0 = score[lane * T * 8 + k], v1 = score[(lane + 32) * T * 8 + k];
    float2 best[2];
    each<0, 2>([&](auto m) {
      const bool second = v1 > v0; const float own = second ? v1 : v0; const int e = second ? lane + 32 : lane, id = (blockIdx.x + (e >> 4) * SMS) * 16 + (e & 15);
      float g = own;
      each<0, 5>([&](auto d) { g = fmaxf(g, __shfl_xor_sync(~0u, g, 1 << d.v)); });
      const int who = __ffs(__ballot_sync(~0u, own == g)) - 1;
      best[m.v] = make_float2(g, __int_as_float(__shfl_sync(~0u, id, who)));
      if (lane == who) { if (second) v1 = -INF_F; else v0 = -INF_F; }
    });
    if (lane == 0) *(float4*)(c.cand + (k * SMS + blockIdx.x) * 2) = make_float4(best[0].x, best[0].y, best[1].x, best[1].y);
  });
}

template <int TILES, int T>
__device__ __noinline__ Gate between(Gate g, const bool last) {
  const Ctx& c = cx;
  const View view(TILES);
  const Launch a = *view.launch;
  const int sm = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = frag_row(lane), col = frag_col(lane), S = a.S, R = a.R, C = a.C;
  const bool owner = sm < DT;
  const u8* w = c.dw + sm * THIN;
  float4* area = view.area;
  float* score = (float*)(area + 5 * HEAD_ROWS * T * 32);                     // [16 HEAD_ROWS][T * 8] behind the sums of the last stage
  float* gum = (float*)(area + 5 * 5 * T * 32);                               // [PLACES][16 HEAD_ROWS] -log of the random numbers of a level
  Tree& tree = *(Tree*)(gum + PLACES * 16 * HEAD_ROWS);
  const int2 across = make_int2(lane, 32 + lane);
  sync_all(g);
  // ---- what every row draws
  if (sm < S * R) pick(c, view, sm, R);
  sync_all(g);
  // ---- which guesses were right
#pragma unroll 1
  for (int s = warp; same(s < S); s += WARPS) judge(c, view, s, R);
  meet();
  g.on = any_going(view, S);
  if (same(R == 1 || !g.on)) {
    if (R == 1 && threadIdx.x < S && going(view.seq[threadIdx.x])) view.row[threadIdx.x] = row_of(c, view.seq[threadIdx.x], view.seq[threadIdx.x].tok, 0, 0, 1u);
    if (same(last || !g.on)) store(c, view, S, R);
    meet();
    return g;
  }
  // ---- first state of the network, from the row of every sequence that has drawn the last token: SMs i + 40 k have row tiles 2 i and 2 i + 1 of W_k
  plant_roots(view, tree, a, T * 8);
  if (sm < TAPS * FUSE_SMS) {
    const int tap = sm / FUSE_SMS, first = sm % FUSE_SMS * 2;
    const auto from = [&](int b) { const int s = (b * 8 + (lane >> 2)) / C, row = s < S ? s * R + view.seq[s].from : 0; return (row >> 3) * 32 + ((row & 7) << 2 | (lane & 3)); };       // column -> sequence
    stage<T, 2, 2, false, false>(g, w, c.tap + tap * DT * TILES * 32, TILES * 32, make_int2(from(0), T > 1 ? from(1) : 0), nullptr, nullptr, area);
#pragma unroll 1
    for (int z = warp; same(z < 2 * T); z += WARPS) {
      const int i = z / T, b = z % T, s0 = (b * 8 + col) / C, s1 = (b * 8 + col + 1) / C;
      const float i0 = s0 < S ? view.seq[s0].inv[tap] : 0.f, i1 = s1 < S ? view.seq[s1].inv[tap] : 0.f;
      const float4 v = total<T>(area, 2, i, b);
      c.part[((tap * DT + first + i) * T + b) * 32 + lane] = make_float4(v.x * i0, v.y * i1, v.z * i0, v.w * i1);
    }
  }
  sync_all(g);
  if (same(warp >= WARPS - 2) && threadIdx.x - (WARPS - 2) * 32 < S * 4) {    // tokens that the penalty hits
    const int i = threadIdx.x - (WARPS - 2) * 32, s = i >> 2, slot = view.seq[s].slot;
    view.col[s * C].seen[i & 3] = slot < 0 ? 0u : get1(c.seen + slot * SEEN + (sm >> 1) + (i & 3) * (SMS / 2)) >> (sm & 1) * 16 & 0xFFFFu;
  }
  for (int level = 1;; level++) {
    // ---- y = state + embeddings of the token and its position
    if (owner) {
      const int b = warp;
      const bool busy = same(b < T);
      float4 y = ZERO4;
      if (busy) {
        if (same(level == 1)) each<0, TAPS>([&](auto k) { add(y, getf4(c.part + ((k.v * DT + sm) * T + b) * 32 + lane)); });
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int n = b * 8 + col + j, tok = view.col[n].tok;
          float lo = 0.f, hi = 0.f;
          if (tok >= 0) {
            if (level == 1) { lo = j ? y.y : y.x; hi = j ? y.w : y.z; }
            else {
              const int pc = view.col[n].parent; const float4 o = view.ys[(pc >> 3) * 32 + r * 4 + ((pc & 7) >> 1)]; const float inv = view.ns[pc].x;
              lo = (pc & 1 ? o.y : o.x) * inv; hi = (pc & 1 ? o.w : o.z) * inv;
            }
            const Seq& q = view.seq[n / C];
            int pos = q.first + q.n - 2 + level; if (pos > 802) pos = 802;
            const float *e = c.demb + tok * D + sm * 16 + r, *p = c.dpos + pos * D + sm * 16 + r;
            lo += e[0] + p[0]; hi += e[8] + p[8];
          }
          if (j) { y.y = lo; y.w = hi; } else { y.x = lo; y.z = hi; }
        }
      }
      meet();
      if (busy) { view.ys[b * 32 + lane] = y; spread<T>(c, y, b); }
    }
    // ---- hidden layer
    const uint2* u = c.u + COPY * DT * T * 32;
    const float2* pn = c.pn + COPY * DT * T * 8;
    if (tiles_s4(sm) == 3) hidden<T, 3>(c, g, view, w + (size_t)AT_FC * (SMS * THIN), u, across, pn);
    else hidden<T, 2>(c, g, view, w + (size_t)AT_FC * (SMS * THIN), u, across, pn);
    stage<T, 5, 1, false, true>(g, w + (size_t)AT_PR * (SMS * THIN), c.h + (sm & 7) * 40 * T * 32, T * 32, across, nullptr, nullptr, area);
    if (same(warp < 5 * T)) c.part[(((sm & 7) * DT + (sm >> 3) * 5 + warp / T) * T + warp % T) * 32 + lane] = total<T>(area, 5, warp / T, warp % T);
    sync_all(g);
    if (owner && same(warp < T)) {
      const float4* p = c.part + (sm * T + warp) * 32 + lane;
      float4 v[8];
      each<0, 8>([&](auto i) { v[i.v] = getf4(p + i.v * DT * T * 32); });
      each<1, 8>([&](auto i) { add(v[0], v[i.v]); });
      const float b0 = view.kd[48 + r], b1 = view.kd[48 + r + 8];
      float4 y = view.ys[warp * 32 + lane];
      y.x += v[0].x + b0; y.y += v[0].y + b0; y.z += v[0].z + b1; y.w += v[0].w + b1;
      view.ys[warp * 32 + lane] = y;
      spread<T>(c, y, warp);
    }
    // ---- scores of all tokens
#pragma unroll 1
    for (int i = threadIdx.x; i < S * 16 * HEAD_ROWS; i += WARPS * 32) {
      const int s = i / (16 * HEAD_ROWS), e = i % (16 * HEAD_ROWS); const Seq& q = view.seq[s];
      gum[i] = -logf(noise(q.seed[0], q.seed[1], q.n + level - 1, (sm + (e >> 4) * SMS) * 16 + (e & 15)));
    }
    stage<T, HEAD_ROWS, 2, true, true>(g, w + (size_t)AT_HD * (SMS * THIN), u, T * 32, across, pn, view.ns, area);
    if (same(warp < HEAD_ROWS * T)) {
      const int i = warp / T, b = warp % T;
      const float4 v = total<T>(area, HEAD_ROWS, i, b);
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const int n = b * 8 + col + j, s = n / C;
        const u32 bits = view.col[n].seen[i] >> r;
        const bool on = view.col[n].tok >= 0;
        const float inv = view.ns[n].x, *q = gum + s * 16 * HEAD_ROWS + i * 16 + r;
        score[(i * 16 + r) * T * 8 + n] = on && !(bits & 1) ? inv * (j ? v.y : v.x) + q[0] : -INF_F;
        score[(i * 16 + r + 8) * T * 8 + n] = on && !(bits >> 8 & 1) ? inv * (j ? v.w : v.z) + q[8] : -INF_F;
      }
    }
    meet();
    candidates<T>(c, score);
    sync_all(g);
    if (same(!grow<T>(c, view, tree, a, level))) break;
    // (the state of the parents' columns stays in ys and ns until the next round has read it)
  }
  plant(c, view, tree, a);
  if (same(last)) store(c, view, S, R);
  return g;
}
