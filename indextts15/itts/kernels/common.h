// Shared helpers for the kernels of the engine.  Compiled at start-up with NVRTC, so nothing here may depend on
// toolkit headers: half precision and tensor-core instructions are reached through their (documented) PTX forms.
#pragma once
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#define DEV __device__ __forceinline__
#define INF_F 1e30f
// each<0, N>([&](auto i) { ... i.v ... }): a loop that is unrolled before anything else happens.  Arrays that are indexed only like this end up in
// registers; with `#pragma unroll` the compiler may leave them in (slow) local memory.
template <int I> struct Int { static constexpr int v = I; };
template <int A, int B, class F> DEV void each(const F& f) { if constexpr (A < B) { f(Int<A>()); each<A + 1, B>(f); } }

DEV float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
DEV u16 f2h(float f) { u16 h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
DEV u32 hadd2(u32 a, u32 b) { u32 r; asm("add.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV u32 hmul2(u32 a, u32 b) { u32 r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV u32 hfma2(u32 a, u32 b, u32 c) { u32 r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
// Four bytes of a (0 .. 3) and b (4 .. 7), one hexadecimal digit of S for each, the lowest one first
template <int S> DEV u32 bytes(u32 a, u32 b) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "n"(S)); return r; }
DEV float lo2f(u32 w) { return h2f((u16)w); }
DEV float hi2f(u32 w) { return h2f((u16)(w >> 16)); }
DEV u32 pack2(float a, float b) { return (u32)f2h(a) | ((u32)f2h(b) << 16); }

// D(16x8, f32) += A(16x16, f16) * B(16x8, f16).  Fragment of lane i, with r = i / 4 and p = i % 4:
//   A.x = A[r][2p,2p+1]   A.y = A[r+8][2p,2p+1]   A.z = A[r][2p+8,2p+9]   A.w = A[r+8][2p+8,2p+9]
//   B.x = B[2p,2p+1][r]   B.y = B[2p+8,2p+9][r]
//   D.x = D[r][2p]  D.y = D[r][2p+1]  D.z = D[r+8][2p]  D.w = D[r+8][2p+1]
DEV void mma(float4& d, const uint4& a, const uint2& b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
// The same with f16 accumulation, D.x = D[r][2p,2p+1]  D.y = D[r+8][2p,2p+1].  GeForce cards execute it at twice the rate, but every
// addition rounds to f16, so only short chains may be accumulated this way before they are added to an f32 sum.
DEV void mma16(uint2& d, const uint4& a, u32 bx, u32 by) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d.x), "+r"(d.y)
               : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(bx), "r"(by));
}

DEV int frag_row(int lane) { return lane >> 2; }         // result rows of a lane: r and r + 8
DEV int frag_col(int lane) { return (lane & 3) * 2; }    // result columns of a lane: 2p and 2p + 1

// Address of element (k, n) of a 16x8 B-operand tile stored as [32 lanes][2 words][2 halves] (in halves).
DEV int b_half(int k, int n) { return (((n * 4 + ((k & 7) >> 1)) * 2) + (k >> 3)) * 2 + (k & 1); }
// Address of element (r, c) of a 16x16 A-operand tile stored as [32 lanes][4 words][2 halves] (in halves).
DEV int a_half(int r, int c) { return ((((r & 7) * 4 + ((c & 7) >> 1)) * 4) + (c >> 3) * 2 + (r >> 3)) * 2 + (c & 1); }

// Reductions over the 8 lanes that share a column pair.
DEV float sum_rows(float v) {
#pragma unroll
  for (int d = 4; d < 32; d <<= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}
DEV float max_rows(float v) {
#pragma unroll
  for (int d = 4; d < 32; d <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
  return v;
}
