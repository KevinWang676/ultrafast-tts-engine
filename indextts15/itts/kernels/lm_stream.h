// Weights: from DRAM to the L2 cache, to a ring in shared memory, to registers.
#pragma once
#include "lm_base.h"

// Four 16 x 16 tiles: 16 outputs, 64 inputs.  A lane has 8 weights of each, with 8 bits these are two words
#if WBITS == 10
struct Chunk { uint4 a, b; uint2 lo; u32 s; };         // lo: the lowest two bits of the weights
#define UNIT 1.f                                       // unpack() gives multiples of 1 / UNIT
#else
struct Chunk { uint4 a, b; u32 s; };
#define UNIT 128.f
#endif
DEV void fetch(Chunk& c, const u8* p) {
  const int lane = threadIdx.x & 31;
  const u8* e = p + lane * 16;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c.a.x), "=r"(c.a.y), "=r"(c.a.z), "=r"(c.a.w) : "l"(e));
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4+512];" : "=r"(c.b.x), "=r"(c.b.y), "=r"(c.b.z), "=r"(c.b.w) : "l"(e));
#if WBITS == 10
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2+1024];" : "=r"(c.lo.x), "=r"(c.lo.y) : "l"(p + lane * 8));
#endif
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(c.s) : "l"(p + CHUNK - 32 + (lane >> 2) * 4));   // scales of the rows r and r + 8
}
DEV uint4 unpack(const Chunk& c, int t) {          // tile t in fp16
  const u32 x = t == 0 ? c.a.x : t == 1 ? c.a.z : t == 2 ? c.b.x : c.b.z, y = t == 0 ? c.a.y : t == 1 ? c.a.w : t == 2 ? c.b.y : c.b.w;
  uint4 a;
#if WBITS == 10                                      // sign, 2 bits of exponent, 7 of mantissa: becomes fp16 by moving bits (denormals included)
  const u32 l = (t & 1) ? (t < 2 ? c.lo.x : c.lo.y) >> 16 : (t < 2 ? c.lo.x : c.lo.y) & 0xFFFFu, m = (l | (l << 8)) & 0x00FF00FFu;
  a.x = ((x << 8) & 0x80008000u) | ((x << 5) & 0x0FE00FE0u) | ((m << 3) & 0x00180018u);
  a.y = (x & 0x80008000u) | ((x >> 3) & 0x0FE00FE0u) | ((m << 1) & 0x00180018u);
  a.z = ((y << 8) & 0x80008000u) | ((y << 5) & 0x0FE00FE0u) | ((m >> 1) & 0x00180018u);
  a.w = (y & 0x80008000u) | ((y >> 3) & 0x0FE00FE0u) | ((m >> 3) & 0x00180018u);
#else                                                // u = v + 128: 8 + u / 128 - 9 = v / 128
  const u32 e = 0x48004800u, off = 0xC880C880u;
  a.x = hadd2((x & 0x00FF00FFu) | e, off); a.y = hadd2(((x >> 8) & 0x00FF00FFu) | e, off);
  a.z = hadd2((y & 0x00FF00FFu) | e, off); a.w = hadd2(((y >> 8) & 0x00FF00FFu) | e, off);
#endif
  return a;
}
// Weights of the draft network have 4 bits: half the bytes and half the registers
#define THIN 544              // bytes of such a chunk
struct Thin { uint4 a; u32 s; };
DEV void fetch(Thin& c, const u8* p) {
  const int lane = threadIdx.x & 31;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(c.a.x), "=r"(c.a.y), "=r"(c.a.z), "=r"(c.a.w) : "l"(p + lane * 16));
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(c.s) : "l"(p + 512 + (lane >> 2) * 4));
}
DEV uint4 unpack(const Thin& c, int t) {
  const u32 x = t == 0 ? c.a.x : t == 1 ? c.a.y : t == 2 ? c.a.z : c.a.w, m = 0x00F000F0u, e = 0x48004800u, off = 0xC880C880u;       // 8 + u / 8 - 9 = v / 8
  return make_uint4(hadd2((x << 4 & m) | e, off), hadd2((x & m) | e, off), hadd2((x >> 4 & m) | e, off), hadd2((x >> 8 & m) | e, off));
}
struct Ring {
  u8* data;                                        // [size][CHUNK]
  volatile u32* full;                              // [size]: number of the chunk + 1 once it is there
  volatile u32* used;                              // [size]: the same when it is not needed any more
  int size;
  DEV Ring(const Launch& a) { const int k = SMS - 1 - blockIdx.x < a.attending ? 0 : 1; size = a.ring[k]; data = (u8*)shm + a.area[k]; full = (volatile u32*)(data + size * CHUNK); used = full + size; }
  DEV int place(int n) const { return (u32)n % (u32)size; }             // of chunk n
  DEV int next(int slot) const { return slot + 1 < size ? slot + 1 : 0; }
};
DEV void fence_block() { asm volatile("fence.acq_rel.cta;" ::: "memory"); }
#ifndef NAP
#define NAP 30
#endif
DEV void nap() { asm volatile("nanosleep.u32 %0;" :: "n"(NAP)); }

DEV void wait_for(const Ring& ring, int n, int slot) {
  while (!__all_sync(~0u, ring.full[slot] == (u32)n + 1)) {}
  fence_block();
}
DEV void copy(Chunk& c, const Ring& ring, int slot) {            // to registers
  const int lane = threadIdx.x & 31;
  const u8* d = ring.data + slot * CHUNK;
  c.a = *(const uint4*)(d + lane * 16);
  c.b = *(const uint4*)(d + 512 + lane * 16);
  c.s = *(const u32*)(d + CHUNK - 32 + (lane >> 2) * 4);
}
DEV void constants(const Ring& ring, int n, int count, Constants* k) {          // one warp moves `count` chunks out of the ring
  const int lane = threadIdx.x & 31;
  int slot = ring.place(n);
  for (int i = 0; i < count; i++, slot = ring.next(slot)) {
    wait_for(ring, n + i, slot);
    const uint4* s = (const uint4*)(ring.data + slot * CHUNK) + lane; uint4* d = (uint4*)k + lane;
    each<0, 2>([&](auto h) { d[(i * 2 + h.v) * 32] = s[h.v * 32]; });
    __syncwarp(); fence_block();
    if (lane == 0) ring.used[slot] = n + i + 1;
  }
}

// What a pass reads is one piece of memory: the chunks of the layers and of the head, [rows][SMS][CHUNK], and the weights of the draft network.  One warp of every SM pumps: it brings that from DRAM to the L2 cache, before it is needed, and with it the keys and values of the layer, so
// that these are on their way at an even pace, too.  All SMs share the cache, so nobody fetches just for itself: the windows of 8 KB are a common queue,
// from which each pump takes the next one.  (The memory system does not treat all SMs alike.  With a queue of its own, the slowest one sets the pace for
// all.)  One window per SM is on its way, this decides how full the queues of the memory are.
// Another warp feeds: it copies what this SM needs from the L2 cache to the ring.  What has not arrived yet arrives a little later.
#define PAGES(chunks) ((chunks) * (CHUNK / 32))         // of 4 KB, in so many rows of chunks
#ifndef AHEAD
#define AHEAD 160                                      // rows of chunks
#endif
#define KV_LEAD 110                                    // keys and values are fetched this many rows before the weights of the same layer
#define HEAD_CHUNKS (LAYER_K + 80)
struct Route {
  const u8* w;                                         // of the first layer and SM 0
  int layers, first_layer, passes;
  int rows;                                            // of chunks in a pass
  int windows;                                         // of a pass
  volatile u32* front;                                 // of the queue
};
// The keys and values that a layer needs, in units of 8 KB (and 512 bytes of scales): four heads of a position tile.  The rows may be those of the pass before: a guess that is
// good enough.  Other warps may even be replacing them, so all lanes go by what the first one reads.
DEV int look(const Ctx& c, const View& view, int rows, Feed& f) {
  const int room = c.PT - SCRATCH;
  int count = 0, sequences = 0, before = -1;
  for (int i = 0; i < rows; i++) {
    const int s = __shfl_sync(~0u, ((volatile Row*)view.row)[i].slot, 0), l = __shfl_sync(~0u, ((volatile Row*)view.row)[i].limit, 0);
    if (same(s < 0 || s >= c.slots || s == before || sequences == PLACES)) continue;
    before = s;
    int n = (l + 23) >> 4; n = n < 1 ? 1 : n > room ? room : n;
    f.slot[sequences] = s; f.tiles[sequences++] = n; count += n * (HEADS / 4);
  }
  return count;
}
DEV u32 take(volatile u32* front, int n = 1) {
  u32 x = 0;
  if (lane0()) asm volatile("atom.global.add.u32 %0, [%1], %2;" : "=r"(x) : "l"(front), "r"(n));
  return x;
}
// 1 KB from DRAM to the L2 cache, once the request before, which was for x, has been answered.  One sector (32 bytes) of four is loaded, which tells when
// the data has arrived, the others are prefetched: what is loaded travels on to the SM and takes a share of its connection to the L2 cache.
// To wait for x, the address has to depend on it, but not on its value: any word can be among the weights, the keys and the values.
DEV void bring(u32& x, const u8* p) {                  // p: with the 32 bytes per lane
  p += x & cx.nothing;
  if ((threadIdx.x & 3) == 3) asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(x) : "l"(p));     // (a plain load without use would be dropped)
  else asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
DEV void pump(const Ctx& ctx, const View& view, const Route& r, int rows) {
  Feed& feed = *view.feed;
  const int lane = threadIdx.x & 31;
  u32 x[8], y[8], z = 0u;
  each<0, 8>([&](auto i) { x[i.v] = y[i.v] = 0u; });
  int pass = 0, start = 0, looked = -1, count = 0;                              // start: first window of the pass; count: of keys and values
  u32 mine = take(r.front);
  for (;;) {
    const int first = __shfl_sync(~0u, mine, 0);
    while (first - start >= r.windows) { start += r.windows; pass++; }
    if (pass >= r.passes) break;
    mine = take(r.front);                                                       // is on its way while these are being fetched
    const int window = first - start;
    for (;;) {                                                                  // not too far ahead of what this SM has in its ring
      if (first * 2 - __shfl_sync(~0u, feed.fed, 0) <= PAGES(AHEAD)) break;
      nap();
      if (__shfl_sync(~0u, feed.stop, 0)) return;
    }
    const u8* p = r.w + (size_t)window * 8192 + lane * 32;
    each<0, 8>([&](auto i) { bring(x[i.v], p + i.v * 1024); });
    const int layer = (window * 2 + PAGES(KV_LEAD)) / PAGES(LAYER_CHUNKS);
    if (layer >= r.layers) continue;
    if (looked != pass) { looked = pass; count = look(ctx, view, rows, feed); }
    for (int k = window - (layer * PAGES(LAYER_CHUNKS) - PAGES(KV_LEAD) + 1) / 2; k < count; k += PAGES(LAYER_CHUNKS) / 2) {
      if (k < 0) continue;                                                      // (the first layers: what they need comes with the end of the pass before)
      int u = k, s = 0;
      while (u >= feed.tiles[s] * (HEADS / 4)) { u -= feed.tiles[s] * (HEADS / 4); s++; }
      const size_t at = kv_tile(ctx, r.first_layer + layer, feed.slot[s], u % (HEADS / 4) * 4) + u / (HEADS / 4);
      each<0, 8>([&](auto i) { bring(y[i.v], ctx.kv + (at + (i.v >> 1) * ctx.PT) * KV_TILE + (i.v & 1) * 1024 + lane * 32); });
      if (lane < 16) bring(z, ctx.ks + (at + (lane >> 2) * ctx.PT) * KS_TILE + (lane & 3) * 32);
    }
  }
  u32 any = z;
  each<0, 8>([&](auto i) { any |= x[i.v] | y[i.v]; });
  if (any & ctx.nothing) *ctx.error = 2;                                        // (never: this waits for the last answers)
}
#ifndef BATCH
#define BATCH 3                                        // chunks in a group; the size of the ring is a multiple of it
#endif
#ifndef GROUPS
#define GROUPS 4                                       // on their way at a time
#endif
DEV int wrap(int x, int size) { return x >= size ? x - size : x; }
DEV void put(const Chunk& c, u8* d) {
  const int lane = threadIdx.x & 31;
  *(uint4*)(d + lane * 16) = c.a;
  *(uint4*)(d + 512 + lane * 16) = c.b;
  if ((lane & 3) == 0) *(u32*)(d + CHUNK - 32 + lane) = c.s;
}
// It goes on into the next pass by itself, and behind the last one to the chunks with which the next launch begins, until all others have finished.
// A group is asked for as soon as there are registers for it, and waits in them until there are places in the ring: that makes the ring longer.
DEV void feeder(const Ring& ring, Feed& feed, const Route& r) {
  constexpr int LATE = GROUPS * BATCH;
  const int lane = threadIdx.x & 31, size = ring.size, i = lane < BATCH ? lane : 0;
  const u8* w = r.w + blockIdx.x * CHUNK;
  int n = 0, slot = 0, in_pass = 0, page = 0;                                         // of the next group and its place; page: beginning of the pass
  Chunk c[GROUPS][BATCH];
  for (bool on = true; same(on);)
    each<0, GROUPS>([&](auto g) {
      if (same(!on)) return;
      if (same(n >= LATE)) {                                                          // the oldest one to the ring
        const int s = slot >= LATE ? slot - LATE : slot - LATE + size;
        while (!__all_sync(~0u, ring.used[s + i] == (u32)(n - LATE + i - size + 1))) {
          if (same(feed.stop)) { on = false; return; }
          nap();
        }
        __syncwarp(); fence_block();                                                    // (a lane has looked at one place, but writes to all)
        u8* d = ring.data + s * CHUNK;
        each<0, BATCH>([&](auto j) { put(c[g.v][j.v], d + j.v * CHUNK); });
        __syncwarp();
        fence_block();
        if (lane < BATCH) ring.full[s + lane] = n - LATE + lane + 1;
      }
      each<0, BATCH>([&](auto j) { fetch(c[g.v][j.v], w + (size_t)wrap(in_pass + j.v, r.rows) * (SMS * CHUNK)); });
      n += BATCH; slot = slot + BATCH < size ? slot + BATCH : 0; in_pass += BATCH;
      if (in_pass >= r.rows) { in_pass -= r.rows; page += r.windows * 2; }
      if (lane == 0) feed.fed = page + PAGES(in_pass);
    });
}
