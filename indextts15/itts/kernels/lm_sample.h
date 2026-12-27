// Drawing tokens, exactly as vLLM does it for IndexTTS, and finding out which guesses were right.
#pragma once
#include "lm_layers.h"

DEV u32 mulhi(u32 a, u32 b) { return (u32)(((u64)a * b) >> 32); }
// PyTorch's exponential_() on the GPU with a generator that has made `step` draws before: element i is -log of a uniform number that is the
// first output of Philox4x32-10 for the key `seed` and the counter (step, 0, i, 0).  The same bits, because PyTorch takes the fast logarithm, too.
DEV float noise(u32 k0, u32 k1, u32 step, u32 i) {
  u32 a = step, b = 0, c = i, d = 0;
#pragma unroll
  for (int r = 0; r < 10; r++) {
    const u32 h0 = mulhi(0xD2511F53u, a), l0 = 0xD2511F53u * a, h1 = mulhi(0xCD9E8D57u, c), l1 = 0xCD9E8D57u * c;
    a = h1 ^ b ^ k0; b = l1; c = h0 ^ d ^ k1; d = l0;
    k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
  }
  const float u = (float)a * 2.3283064e-10f + 1.1641532e-10f;
  return u >= 0.99999994f ? 5.9604645e-8f : -__logf(u);
}

// ---- in the stage of the head: logits with the penalty, and the best ones of this SM's part of the vocabulary for every row
// Upstream rounds the logits to fp16, and once more after the penalty.
DEV u16 punished(float x, bool seen) {
  const u16 h = f2h(x);
  if (!seen) return h;
  const float y = h2f(h);
  return f2h(y > 0.f ? y * 0.0999755859375f : y * 10.f);
}
// Value and token in one number: a larger one has the larger logit; of equal logits, the one of the larger token (vLLM sorts upwards, so of equal ones
// it drops the first).  0: nothing
DEV u32 key_of(u16 h, int id) {
  if (h == 0x8000u) h = 0;                              // -0 is 0
  return (u32)(h & 0x8000u ? 0xFFFFu ^ h : 0x8000u | h) << 16 | id;
}
DEV float value_of(u32 key) { const u32 k = key >> 16; return key ? h2f((u16)(k & 0x8000u ? k & 0x7FFFu : 0xFFFFu ^ k)) : -INF_F; }
// Which of this SM's tokens are to be punished: those before the tree and those of the tree up to the row.  One warp, lane = row; bit t of hit[k]: token
// 16 (sm + 128 k) + t
DEV void ask_seen(u32 (&hit)[5], const Ctx& c, const View& view, int rows) {
  const int sm = blockIdx.x, i = threadIdx.x & 31;
#pragma unroll
  for (int k = 0; k < 5; k++) hit[k] = 0;
  if (i >= rows || view.row[i].slot < 0) return;
  const u32* s = c.seen + view.row[i].slot * SEEN + (sm >> 1);
#pragma unroll
  for (int k = 0; k < 4; k++) hit[k] = get1(s + k * (SMS / 2)) >> (sm & 1) * 16;
  if (sm == 0) hit[4] = get1(s + 256);
}
DEV void put_seen(u32 (&hit)[5], const View& view, u32* to /* [5][32] */, int rows, int R) {
  const int sm = blockIdx.x, i = threadIdx.x & 31;
  if (i < rows && view.row[i].slot >= 0)
    for (u32 m = view.row[i].now & ~1u; m; m &= m - 1) {
      const int tok = view.row[i / R * R + __ffs(m) - 1].tok;
      if ((tok >> 4 & (SMS - 1)) == sm) each<0, 5>([&](auto k) { if (k.v == tok >> 11) hit[k.v] |= 1u << (tok & 15); });
    }
#pragma unroll
  for (int k = 0; k < 5; k++) to[k * 32 + i] = hit[k];
}
template <int TILES> DEV void best_keys(const Ctx& c, const u32* keys /* [64, on SM 0 two more][TILES * 8] */) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  u32 v[TILES][3], best[TILES][KEYS];
  each<0, TILES>([&](auto b) { each<0, 3>([&](auto j) {
    const int e = lane + 32 * j.v;
    v[b.v][j.v] = warp < 8 && (e < 64 || (blockIdx.x == 0 && e < 66)) ? keys[e * TILES * 8 + b.v * 8 + warp] : 0u;
  }); });
  each<0, KEYS>([&](auto m) {
    u32 g[TILES];
    each<0, TILES>([&](auto b) { g[b.v] = v[b.v][0] > v[b.v][1] ? v[b.v][0] : v[b.v][1]; g[b.v] = g[b.v] > v[b.v][2] ? g[b.v] : v[b.v][2]; });
    each<0, 5>([&](auto d) { each<0, TILES>([&](auto b) { const u32 o = __shfl_xor_sync(~0u, g[b.v], 1 << d.v); g[b.v] = o > g[b.v] ? o : g[b.v]; }); });
    each<0, TILES>([&](auto b) { best[b.v][m.v] = g[b.v]; each<0, 3>([&](auto j) { if (v[b.v][j.v] == g[b.v]) v[b.v][j.v] = 0u; }); });
  });
  if (lane == 0 && warp < 8)
    each<0, TILES>([&](auto b) {
      uint4* t = c.top + ((b.v * 8 + warp) * SMS + blockIdx.x) * 2; const u32* k = best[b.v];
      t[0] = make_uint4(k[0], k[1], k[2], k[3]); t[1] = make_uint4(k[4], k[5], k[6], k[7]);
    });
}

// ---- drawing
// The next token of a row: of the 30 best logits those that make up 0.8 of the probability, of these one at random.
#define TOP_K 30
#define TOP_P 0.7998046875f   // 0.8 in fp16
#define CAP 256
#define ROUNDS 4
struct Pick {
  u32 k[CAP], s[CAP];         // the keys that may be among the best 30, as they come; sorted, the largest first
  float x[CAP];               // e^(logit - largest one) of the latter, 0 behind the best 30
  u32 first[SMS];             // the best key of every SM
  float best[WARPS]; int which[WARPS];
  u32 edge, most; int found, all;
  float top[WARPS]; int count[ROUNDS][16];                                 // (only for pick_all)
};
// The keys in p.k, `found` of them, contain the best 30.  False: they do not, because a list that ends with `listed` was too short, or there are too many
DEV bool draw(const Ctx& c, Pick& p, u32 listed, int b, const Seq& q, int step) {
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int found = p.found < CAP ? p.found : CAP;
  if (t < found) {                                                           // sort: every key counts the larger ones.  (Behind the last one there are zeros)
    const u32 own = p.k[t];
    int r = 0;
#pragma unroll 2
    for (int j = 0; j < found; j += 4) { const uint4 o = *(const uint4*)(p.k + j); r += (o.x > own) + (o.y > own) + (o.z > own) + (o.w > own); }
    p.s[r] = own;
  }
  meet();
  const u32 last = p.s[TOP_K - 1] & 0xFFFF0000u;                             // (what is as large as the 30th one counts, too)
  const float top = value_of(p.s[0]);
  const u32 own = t < found ? p.s[t] : 0u;
  const float x = own && own >= last ? expf(value_of(own) - top) : 0.f;
  if (t < CAP) p.x[t] = x;
  if (listed && listed >= last) p.all = 1;
  meet();
  float g = -1.f; int id = 0;
  if (x > 0.f) {
    float before = 0.f, all = 0.f;
#pragma unroll 2
    for (int j = 0; j < found; j += 4) {
      const float4 o = *(const float4*)(p.x + j); const float v[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
      for (int i = 0; i < 4; i++) { if (j + i < t) before += v[i]; all += v[i]; }
    }
    id = own & 0xFFFFu;
    if (t == 0 || before < TOP_P * all) g = x / noise(q.seed[0], q.seed[1], step, id);
  }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const float o = __shfl_xor_sync(~0u, g, d); const int oi = __shfl_xor_sync(~0u, id, d);
    if (o > g || (o == g && oi < id)) { g = o; id = oi; }
  }
  if (lane == 0) { p.best[warp] = g; p.which[warp] = id; }
  meet();
  if (same(p.all || p.found > CAP)) return false;
  if (t == 0) {
#pragma unroll
    for (int w = 1; w < WARPS; w++) if (p.best[w] > g) { g = p.best[w]; id = p.which[w]; }
    c.win[b] = id;
  }
  return true;
}
// Appends the keys from `edge` on to the list
template <int N> DEV void collect(Pick& p, const u32 (&key)[N], u32 edge) {
  const int lane = threadIdx.x & 31;
  u32 in[N]; int n = 0;
#pragma unroll
  for (int k = 0; k < N; k++) { in[k] = __ballot_sync(~0u, key[k] && key[k] >= edge); n += __popc(in[k]); }
  if (same(n == 0)) return;
  int at = lane == 0 ? atomicAdd(&p.found, n) : 0;
  at = __shfl_sync(~0u, at, 0);
#pragma unroll
  for (int k = 0; k < N; k++) {
    if (in[k] >> lane & 1) { const int j = at + __popc(in[k] & ((1u << lane) - 1)); if (j < CAP) p.k[j] = key[k]; }
    at += __popc(in[k]);
  }
}
DEV void clear(Pick& p) {
  const int t = threadIdx.x;
  if (t < CAP) p.k[t] = p.s[t] = 0u;
  if (t == 0) p.found = p.all = 0;
}
// From all logits; thread t < 256 has the tokens 32 t .. 32 t + 31.  Hardly ever needed.  Finds a distance from the largest logit within which there are at
// least 30, and hardly more: the first of 16 that suffices, then the first of 16 steps up to it, and so on until there is room for all that are within.
__device__ __noinline__ void pick_all(float4* area, const Row* rows, const Seq* seqs, int b, int R) {
  constexpr int N = 33;
  const Ctx& c = cx;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  Pick& p = *(Pick*)area;
  const Row row = rows[b];
  const int first = b / R * R;
  const bool on = t < 256;
  u32 seen = on ? get1(c.seen + row.slot * SEEN + t) : 0, extra = t < 2 ? get1(c.seen + row.slot * SEEN + 256) >> t & 1 : 0;
  int depth = 0;
  for (u32 m = row.now & ~1u; m; m &= m - 1) {
    const int tok = rows[first + __ffs(m) - 1].tok;
    if (tok >> 5 == t) seen |= 1u << (tok & 31);
    if (t < 2 && tok == 8192 + t) extra = 1;
    depth++;
  }
  u32 key[N];
  const float* l = c.logits + (size_t)b * 16 * VT;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const float4 v = getf4(l + (on ? t : 0) * 32 + k * 4); const float e[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; j++) key[k * 4 + j] = on ? key_of(punished(e[j], seen >> (k * 4 + j) & 1), t * 32 + k * 4 + j) : 0u;
  }
  key[32] = 0;
  if (t < 2) { const float2 v = getf2(l + 8192); key[32] = key_of(punished(t ? v.y : v.x, extra), 8192 + t); }
  float e[N], m = -INF_F;
#pragma unroll
  for (int k = 0; k < N; k++) { e[k] = value_of(key[k]); m = fmaxf(m, e[k]); }
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, d));
  meet();                                                                     // (p.all and p.found have sent everybody here: not before the last one has read them)
  clear(p);
  if (lane == 0) p.top[warp] = m;
  if (t < ROUNDS * 16) p.count[t >> 4][t & 15] = 0;
  meet();
#pragma unroll
  for (int w = 0; w < WARPS; w++) m = fmaxf(m, p.top[w]);
  float lo = 0.f, hi = 0.f;
#pragma unroll 1
  for (int round = 0; round < ROUNDS; round++) {
    const float step = (hi - lo) * 0.0625f;
#define DISTANCE(i) (round ? ((i) == 15 ? hi : lo + step * ((i) + 1)) : (i) < 8 ? 0.75f * ((i) + 1) : (i) == 15 ? 1e4f : 6.f * exp2f(((i) - 7) * 0.5f))
#pragma unroll 1
    for (int i = 0; i < 16; i++) {
      const float edge = m - DISTANCE(i);
      int n = 0;
#pragma unroll
      for (int k = 0; k < N; k++) n += __popc(__ballot_sync(~0u, e[k] >= edge));
      if (lane == 0) atomicAdd(&p.count[round][i], n);
    }
    meet();
    int i = 0;
    while (i < 15 && p.count[round][i] < TOP_K) i++;
    const float below = i ? DISTANCE(i - 1) : lo;
    hi = DISTANCE(i); lo = below;
    if (same(p.count[round][i] <= (round ? CAP : 64))) break;
#undef DISTANCE
  }
#pragma unroll
  for (int k = 0; k < N; k++) if (e[k] < m - hi) key[k] = 0;
  collect(p, key, 1u);
  meet();
  const Seq q = seqs[b / R];
  if (p.found > CAP) { meet(); if (t == 0) p.found = CAP; meet(); }              // (more than 200 equal logits)
  draw(c, p, 0u, b, q, q.n + depth);
}
#ifndef LISTED
#define LISTED KEYS           // fewer for tests of pick_all
#endif
// From the best 8 of every SM.  The 30th of the best ones of all SMs is a lower bound for the 30th of all tokens, and a close one: as a rule fewer than 40
// tokens are not below it, and 240 at most (if none are equal).  All computing warps of a block
DEV void pick(const Ctx& c, const View& view, int b, int R) {
  const int t = threadIdx.x;
  const Row& row = view.row[b];
  if (same(row.slot < 0)) return;
  Pick& p = *(Pick*)view.area;
  uint4 k = make_uint4(0u, 0u, 0u, 0u);
  if (t < SMS * 2) k = get4(c.top + b * SMS * 2 + t);
  u32 key[4] = {k.x, k.y, k.z, k.w}, listed = 0;                             // of each SM: places 0 .. 3 or 4 .. 7
#pragma unroll
  for (int i = 0; i < 4; i++) { const int place = (t & 1) * 4 + i; if (place == LISTED - 1) listed = key[i]; if (place >= LISTED) key[i] = 0; }
  if (t < SMS * 2 && !(t & 1)) p.first[t >> 1] = key[0];
  clear(p);
  meet();
  if (t < SMS) {
    const u32 own = p.first[t];
    int r = 0;
#pragma unroll 4
    for (int j = 0; j < SMS; j += 4) { const uint4 o = *(const uint4*)(p.first + j); r += (o.x > own) + (o.y > own) + (o.z > own) + (o.w > own); }
    if (r == TOP_K - 1) p.edge = own & 0xFFFF0000u;
  }
  meet();
  collect(p, key, p.edge);
  meet();
  const Seq& q = view.seq[b / R];
  if (same(!draw(c, p, listed, b, q, q.n + __popc(row.now & ~1u)))) pick_all(view.area, view.row, view.seq, b, R);
}

// ---- the guesses that were right
// Follows the tree of sequence s as long as the guesses are what the rows before them have drawn.  One warp of every SM; SM s keeps the books.
DEV void judge(const Ctx& c, const View& view, int s, int R) {
  const int lane = threadIdx.x & 31;
  Seq q = view.seq[s];
  if (same(q.slot < 0 || q.state)) return;
  const Row* row = view.row + s * R;
  const bool books = blockIdx.x == s && lane == 0;
  const int i = lane < R ? lane : 0, tok = row[i].tok, w = (int)get1(c.win + s * R + i);
  const u32 now = row[i].now;
  const bool real = lane < R && row[i].slot >= 0;
  if (lane < R) view.win[s * R + lane] = w;
  int cur = 0, t = __shfl_sync(~0u, w, cur);
  u32 path = 0;
  for (;;) {
    path |= 1u << cur;
    if (books) {
      c.out[q.slot * OUT + q.n] = t; c.h_out[q.slot * OUT + q.n] = t + 1;               // (the host waits until there is something)
      atomicOr(c.seen + q.slot * SEEN + (t >> 5), 1u << (t & 31));
    }
    q.n++;
    if (same(t == STOP)) { q.state = 1; break; }
    if (same(q.n >= q.most)) { q.state = 2; break; }
    const u32 above = __shfl_sync(~0u, now, cur), hit = __ballot_sync(~0u, real && lane != cur && tok == t && (now & ~(1u << lane)) == above);
    if (same(!hit)) break;
    cur = __ffs(hit) - 1; t = __shfl_sync(~0u, w, cur);
  }
  q.last = path; q.len += __popc(path); q.tok = t; q.from = cur;
#pragma unroll
  for (int k = 0; k < TAPS; k++) q.inv[k] = view.ti[k * 32 + s * R + cur];
  __syncwarp();
  if (lane == 0) view.seq[s] = q;
  if (q.state && lane < R) view.row[s * R + lane].slot = -1;
  if (books) c.h_state[q.slot] = (u32)q.n | (u32)q.state << 24;
}
