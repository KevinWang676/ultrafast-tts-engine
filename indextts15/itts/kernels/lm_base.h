// Constants, data structures and synchronisation of the language model kernel.
#pragma once
#include "common.h"

#define D 1280
#define DT 80                 // D in tiles of 16
#define HEADS 20
#define LAYERS 24
#define V 8194
#define VT 513                // row tiles of the logits
#define VS 512                // those that the tensor cores compute: the last two tokens, START and STOP, are done by hand (publish_last)
#define START 8192
#define STOP 8193
#define SMS 128
#ifndef WARPS
#define WARPS 10              // that compute: 10 or 20 columns of 64 inputs are one or two for each.  Two more move the weights
#endif
#define LOADERS 2
#define EPS 1e-5f
#define SCRATCH 2             // the last position tiles of a slot are for the rows of a pass of which nobody knows yet whether they are right
#define PLACES 16             // sequences in a pass
#define TAPS 3                // layers whose output the draft network sees

#if WBITS == 10               // lm_rows.cu
#define CHUNK 1312            // bytes: 1024 weights, 16 scales
#else                         // 8: lm.cu
#define CHUNK 1056
#endif
#define LAYER_K 1                                      // chunks with constants in front of the weights of a layer, or of the head: 1024 bytes
#define LAYER_CHUNKS (LAYER_K + 150)
#ifndef COPIES
#define COPIES 4              // of what all SMs read at the same time: spreads the load over the slices of the L2 cache
#endif
#define COPY (blockIdx.x & (COPIES - 1))
#define CONSTANTS 1024        // bytes in shared memory for the constants of a layer (or of the head)
__device__ __forceinline__ int tiles_s1(int sm) { return sm >= 64 && sm < 80 ? 1 : 2; }
__device__ __forceinline__ int tile_s1(int sm, int i) { return i == 0 ? sm : sm < 64 ? 128 + sm : 112 + sm; }
__device__ __forceinline__ int tiles_s4(int sm) { return sm < 64 ? 2 : 3; }
__device__ __forceinline__ int tile_s4(int sm, int i) { return i < 2 ? sm + i * SMS : 192 + sm; }

struct Row {                  // one position to be computed; mirrored in lm.py
  int slot;                   // KV cache (-1: idle)
  int tok;                    // speech token, or -1: embedding in `upload`
  int pos;                    // index of its position embedding
  int at;                     // position in the cache where its key and value go
  int limit;                  // it sees the cache positions 0 .. limit - 1, as do all rows of its sequence, ...
  u32 now;                    // ... and these rows of its sequence, itself and at most 8 others: bit 0 is the first row of the sequence
  int _[2];
};
struct Seq {
  int slot;                   // KV cache (-1: no sequence)
  int state;                  // 0: goes on, 1: has drawn the stop token, 2: has reached its limit
  int n, most;                // tokens drawn so far, and at most
  u32 seed[2];
  int len;                    // positions in the cache, those of `last` included
  u32 last;                   // rows of the last pass that have turned out to be right
  int _;
  int first;                  // position embedding of the first token
  int tok;                    // the last token
  int from;                   // the row that led to it
  int __;
  float inv[TAPS];            // 1 / root mean square of the states of row `from`
};
struct Column { int tok, parent; u32 seen[4]; };  // a node that the draft network works on: its token (-1: none), the column before, and which of this SM's
                                                 // tokens (4 row tiles) the penalty hits behind it
struct Move { int slot; short from, to; };        // a row of the last pass that was right: its key and value go from the scratch place `from` to a position
struct Constants {            // what an SM needs in a layer besides the weights; travels with them
  float2 c1[2][16];           // (M w, bias) of S1
  float2 c4[3][16];           // of S4
  float2 c35[16];             // biases of S3 and S6
  float ln2[16], ln1[16];     // weights of the second norm, and of the first one of the next layer (the last layer: of the two norms of the head)
  float2 cf[16];              // last layer: weight and bias of the first norm of the head
};
struct Ctx {                  // addresses, filled in by the host
  const u8* w;                // weights [number of the chunk][SMS][CHUNK], the head behind the layers, and dw
  const float* ln1;           // [LAYERS][D] weights of the first norm of a layer
  const float* emb;           // [V][D] token embedding
  const float* pos;           // [803][D]
  const float* upload;        // [rows][D]
  Row* row;                   // [rows]
  uint2* u;                   // [COPIES][DT][tiles][32]  input of S1, S4 and the head
  float2* pn;                 // [COPIES][DT][rows]       (sum, sum of squares) of 16 elements of the residual
  float4* pf;                 // [DT][rows][2]    sums for the last norm
  uint2* q;                   // [DT][tiles][32]
  uint2* o;                   // [COPIES][DT][tiles][32]
  uint2* h;                   // [4 DT][tiles][32]
  float4* part;               // [8][DT][tiles][32]
  u8* kv;                     // [LAYERS][slots][HEADS][PT][KV_TILE] keys and values, see below
  u8* ks;                     // [LAYERS][slots][HEADS][PT][KS_TILE] and their scales
  u8* fresh;                  // [HEADS][tiles / 2][KV_TILE] the same of the rows of this pass, for the layer that is being computed
  u8* fresh_s;                // [HEADS][tiles / 2][KS_TILE]
  float* logits;              // [rows][16 VT]
  float* xr;                  // [rows][D] residual after the last layer (for latents)
  u32* counter;               // [2][64] one per launch: of the barriers, and front of the queue of chunks
  u32* error;                 // in the memory of the host: set if a barrier was not reached in time.  Then the results are worth nothing
  // decoding
  Seq* seq;                   // [PLACES]
  u32* seen;                  // [slots][260] tokens that the repetition penalty hits, as bits
  int* out;                   // [slots][OUT] tokens drawn
  int* h_out;                 // the same in the memory of the host, ...
  volatile u32* h_state;      // [slots] ... which finds the number of tokens and the state << 24 here
  int* win;                   // [rows] what each row draws
  // draft network (it uses u, h, pn and part as well)
  const u8* dw;               // weights [number of the chunk][SMS][THIN], see lm_draft.h
  const float* db;            // [SMS][4][16] biases
  const float* demb;          // [V][D]
  const float* dpos;          // [803][D]
  uint2* tap;                 // [TAPS][DT][tiles][32]
  uint4* top;                 // [rows][SMS][2] the KEYS best tokens of every SM's part of the vocabulary, for each row (see key_of)
  float2* cand;               // [columns][SMS][2] (score, token)
  const float* ends;          // [2][D] weights of the head for the last two tokens, times those of the two norms
  int dw_units;               // KB of dw
  int slots;                  // KV caches
  int PT;                     // position tiles of each, scratch included
  int tap_layer[TAPS];
  float means[5];             // of w_f, b_f, w_f^2, 2 w_f b_f, b_f^2
  float tau, reach;           // of the draft network's estimate of how likely a guess is right
  float ends_k[2][4];         // what the constants of the head are for the other tokens
  float trust[3];             // how much a wrong guess's next token counts, if 0, 1 or more of the last tokens agree (lm_draft.h, vote)
  u32 nothing;                // 0, but the compiler does not know that (lm_stream.h, bring)
};
struct Start { int slot, len, most, first, punished; u32 seed[2]; };      // a new sequence: its prompt but for the last position, START, is in the cache.
                                                                         // The tokens 0 .. punished - 1 count as seen from the start
struct Launch {
  int number, first, last, head, passes, S, R, C, depth;      // S sequences with R rows each, C columns of the draft network for each
  int attending;              // so many SMs compute attention: the last ones
  int area[2], ring[2];       // where the ring begins in shared memory, and its size: in these SMs, and in the others, which need less for other things
  int before;                 // rows of a sequence in the launch before
};
struct Origin {
  signed char from[PLACES];   // which sequence comes to a place: that of this place in the launch before, start[i - PLACES], or none (-1)
  Start start[PLACES];
};
__constant__ Ctx cx;          // set once by the host
#define SEEN 260
#define OUT 820
#define KEYS 8

// ---- synchronisation ---------------------------------------------------------------------------------------------------------
// The writer's stores, a release fence and the atomic, then the reader's spinning load, an acquire fence and its loads: the pattern
// that the memory model of PTX asks for.  bar.sync extends both to all threads of a block.
DEV bool lane0() { return (threadIdx.x & 31) == 0; }
// A condition that is the same for all lanes of a warp, although the compiler cannot see that.  Told so, it leaves the warp together: otherwise it
// turns every shuffle behind the condition into a function call and moves registers to memory for it.
DEV bool same(bool x) { return __any_sync(~0u, x); }
DEV void meet() { asm volatile("bar.sync 1, %0;" :: "n"(WARPS * 32) : "memory"); }          // the computing warps of a block
DEV void fence_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
#ifndef PATIENCE
#define PATIENCE (1u << 26)                          // looks at the counter: far more than any barrier takes.  Without an end, the GPU would hang
#endif
struct Gate {
  volatile u32* c; u32 goal; u32* error;
  bool on;                                         // whether there is still something to do
};
// A barrier for the computing warps of all blocks has two halves.  Loads of what the stage before has not touched may be sent in between: they are on
// their way while this block waits for the others.
DEV void arrive(Gate& g) {
  g.goal += SMS;
  meet();
  if (threadIdx.x == 0) { fence_gpu(); atomicAdd((u32*)g.c, 1u); }
}
DEV void leave(Gate& g) {
  if (threadIdx.x == 0) {
    u32 v, i = 0;
    do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(g.c)); if (++i > PATIENCE) { *g.error = 1; break; } } while ((int)(v - g.goal) < 0);
  }
  meet();
}
DEV void sync_all(Gate& g) { arrive(g); leave(g); }

// Loads and stores of what other SMs write and read: they go to the L2 cache, the only one that all SMs share
DEV u16 geth(const void* p) { u16 v; asm volatile("ld.relaxed.gpu.global.u16 %0, [%1];" : "=h"(v) : "l"(p)); return v; }
DEV u32 get1(const void* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)); return v; }
DEV uint2 get2(const void* p) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p)); return v; }
DEV uint4 get4(const void* p) { uint4 v; asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV float2 getf2(const void* p) { float2 v; asm volatile("ld.relaxed.gpu.global.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(p)); return v; }
DEV float4 getf4(const void* p) { float4 v; asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p)); return v; }
DEV void puth(void* p, u16 v) { asm volatile("st.relaxed.gpu.global.u16 [%0], %1;" :: "l"(p), "h"(v)); }
DEV void put2(void* p, const uint2& v) { asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};" :: "l"(p), "r"(v.x), "r"(v.y)); }
DEV void put4(void* p, const uint4& v) { asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)); }

// ---- keys and values ------------------------------------------------------------------------------------------------------------
// They have 8 bits in the cache, and 16 channels of a position share a scale: an fp16 number with two bits of mantissa, of which the upper byte is stored.
// What they stand for, (code - 128) / 128 * scale, is an fp16 number, too: nothing is rounded a second time.
#define KV_TILE 2048          // bytes of 16 positions of a head: [keys, values][channels from 0 and 16, from 32 and 48][32 lanes][2][8]
#define KS_TILE 128           // of their scales: keys [8][16 channels][2 positions], values [4][16 channels][4 positions]: what a lane needs lies together
DEV size_t kv_tile(const Ctx& c, int layer, int slot, int head) { return (((size_t)layer * c.slots + slot) * HEADS + head) * c.PT; }
DEV int kv_byte(bool value, int part, int at, int e) {                 // element e of the part-th 16 channels of the position `at` in its tile
  const int i = value ? a_half(e, at) : a_half(at, e);
  return (value ? 1024 : 0) + (part >> 1) * 512 + (i >> 3) * 16 + (part & 1) * 8 + ((i & 4) | (i & 1) << 1 | (i >> 1 & 1));
}
DEV int ks_byte(bool value, int part, int at) { return value ? 64 + ((at & 7) >> 1) * 16 + part * 4 + ((at >> 3) * 2 | (at & 1)) : (at & 7) * 8 + part * 2 + (at >> 3); }
struct Coder { float f; u8 scale; };
DEV Coder coder(float most) {                          // for 16 numbers, `most` is the largest magnitude
  u32 b = ((u32)__float_as_int(most * 1.007875f) + 0x1FFFFFu) >> 21;                                // times 128 / 127, up to the next number with two bits of mantissa
  b = b < 113u << 2 ? 113u << 2 : b;                                                                // (the smallest normal fp16 number)
  Coder c; c.scale = (u8)(b - (112u << 2)); c.f = 128.f / __int_as_float((int)(b << 21)); return c;
}
DEV u8 code_of(const Coder& c, float x) { return (u8)((int)rintf(x * c.f) + 128); }
DEV void putb(void* p, u8 v) { asm volatile("st.relaxed.gpu.global.u8 [%0], %1;" :: "l"(p), "r"((u32)v)); }
DEV u8 getb(const void* p) { u32 v; asm volatile("ld.relaxed.gpu.global.u8 %0, [%1];" : "=r"(v) : "l"(p)); return (u8)v; }
// The 16 x 16 numbers of a tile for the tensor cores, from a lane's 8 bytes and its scales: of the rows r and r + 8 for keys (every row is a position), of
// the columns 2 p, 2 p + 1 and those + 8 for values.  A byte becomes 8 + code / 128, minus 9 makes (code - 128) / 128
template <bool VALUE> DEV uint4 wide(u32 x, u32 y, u32 p, u32 q) {
  const u32 e = 0x48u, cp = hmul2(p, 0xC880C880u), cq = hmul2(q, 0xC880C880u);
  return make_uint4(hfma2(bytes<0x4240>(x, e), p, cp), VALUE ? hfma2(bytes<0x4341>(x, e), p, cp) : hfma2(bytes<0x4341>(x, e), q, cq),
                    VALUE ? hfma2(bytes<0x4240>(y, e), q, cq) : hfma2(bytes<0x4240>(y, e), p, cp), hfma2(bytes<0x4341>(y, e), q, cq));
}
struct Keys { uint4 a, b; uint2 s; };                  // what a lane has of 16 positions
struct Values { uint4 a, b, s; };
template <int P> DEV uint4 wide(const Keys& k) {
  const uint4& d = P < 2 ? k.a : k.b;
  const u32 s = P < 2 ? k.s.x : k.s.y;
  return wide<false>(P & 1 ? d.z : d.x, P & 1 ? d.w : d.y, bytes<P & 1 ? 0x2424 : 0x0404>(s, 0u), bytes<P & 1 ? 0x3434 : 0x1414>(s, 0u));
}
DEV uint4 wide_values(u32 x, u32 y, u32 s) { return wide<true>(x, y, bytes<0x1404>(s, 0u), bytes<0x3424>(s, 0u)); }
template <int P> DEV uint4 wide(const Values& v) {
  const uint4& d = P < 2 ? v.a : v.b;
  return wide_values(P & 1 ? d.z : d.x, P & 1 ? d.w : d.y, P == 0 ? v.s.x : P == 1 ? v.s.y : P == 2 ? v.s.z : v.s.w);
}

// Shared memory: the residual of an owner, constants, rows, sums for the norms, ..., partial sums or what attention needs, the ring.
extern __shared__ float4 shm[];
struct Feed { volatile int fed, stop, pad[2], slot[PLACES], tiles[PLACES]; };      // pages below `fed` are in the ring or on their way; sequences: see look
struct View {
  Launch* launch;             // the parameters of the kernel
  float4* xs;                 // [tiles][32]
  Constants* k;
  Row* row;                   // [tiles * 8]
  float2* ns;                 // [1 + WARPS][at least 2 tiles * 8]
  Feed* feed;
  Seq* seq;                   // [PLACES]
  Column* col;                // [16]
  Move* move;                 // [32], behind the first one, whose slot is their number
  float4* ys;                 // [2][32] state of the draft network
  float* kd;                  // [4][16] its biases
  float* ke;                  // [2][16] this owner's part of `ends`
  float* ti;                  // [TAPS][32] 1 / root mean square of the residual behind the layers that it sees, for every row
  int* win;                   // [32] what every row has drawn
  float4* area;
  DEV View(int tiles) {
    launch = (Launch*)shm; xs = shm + 4; k = (Constants*)(xs + tiles * 32); row = (Row*)((u8*)k + CONSTANTS); ns = (float2*)(row + tiles * 8);
    feed = (Feed*)(ns + (1 + WARPS) * (tiles > 2 ? tiles : 2) * 8); seq = (Seq*)(feed + 1); col = (Column*)(seq + PLACES); move = (Move*)(col + 16);
    ys = (float4*)(move + 34); kd = (float*)(ys + 64); ke = kd + 64; ti = ke + 32; win = (int*)(ti + TAPS * 32); area = (float4*)(win + 32);
  }
};
