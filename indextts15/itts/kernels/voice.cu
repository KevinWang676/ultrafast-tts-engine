// The analysis of a recording: its spectrum, and what the networks consist of.  Those are matrix products in fp32, each with everything that can be done
// along the way (norms, activations, sums), attention, and a few steps that need whole rows or columns.
//
// Values are [frames][channels].  Nothing behind the last frame is read or written.  The launches are short, so that waiting for memory is most of what
// they do: a thread always asks for everything it needs next before it waits, and the lanes of a warp ask for neighbours.
#include "common.h"

DEV float4 load4(const float* p) {                 // does not wait for the data
  float4 v;
  asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEV float4 fresh4(const float* p) {                // the same past the L1 cache, for what other SMs have just written
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
DEV float load1(const float* p) { float v; asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p)); return v; }
DEV void fence() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEV float4 all4(float x) { return make_float4(x, x, x, x); }
DEV float4 operator+(const float4& a, const float4& b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
DEV float4 operator-(const float4& a, const float4& b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
DEV float4 operator*(const float4& a, const float4& b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
DEV float4 mad4(const float4& a, const float4& b, const float4& c) { return make_float4(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z), fmaf(a.w, b.w, c.w)); }
DEV float dot4(const float4& a, const float4& b, float c) { return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, c)))); }
DEV float sum4(const float4& a) { return a.x + a.y + a.z + a.w; }
DEV float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
DEV float lanes(float v) {                         // sum over the 32 lanes of a warp
  each<0, 5>([&](auto i) { v += __shfl_xor_sync(~0u, v, 1 << i.v); });
  return v;
}

// ---- samples -> logarithms of a mel spectrum --------------------------------------------------------------------------------------------------------
// A block computes a frame: 1024 samples around sample 256 t, with the ends of the recording mirrored.  Their Fourier transform is one of 32 x 32: 32
// short ones over every 32nd sample, a twist, and 32 short ones again.
struct Mel {
  const float *x, *window;                         // [samples], [1024]
  const float2* turn;                              // [1024], exp(-2 pi i n / 1024)
  const float* bank;                               // [100][32]: weights of the frequencies `from`, `from` + 1, ...
  const int* from;                                 // [100]
  float* y;                                        // [frames][100]
  int samples;
};
extern "C" __global__ void mel(Mel a) {
  __shared__ float x[32][32], size[544];
  __shared__ float2 z[17][32], turn[32];
  const int tid = threadIdx.x, t = blockIdx.x;
  float u[8], w[8];
  each<0, 8>([&](auto j) {
    const int k = tid + j.v * 128, n = abs(t * 256 + k - 512);
    u[j.v] = load1(a.x + min(n, 2 * (a.samples - 1) - n)); w[j.v] = load1(a.window + k);
  });
  each<0, 8>([&](auto j) { const int k = tid + j.v * 128; x[k >> 5][k & 31] = u[j.v] * w[j.v]; });
  if (tid < 32) turn[tid] = a.turn[tid * 32];
  __syncthreads();
  auto times = [](const float2& a, const float2& b) { return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); };
  for (int e = tid; e < 17 * 32; e += 128) {                                          // frequencies c + 32 d from c = 0 to 16: the others mirror them
    const int c = e >> 5, b = e & 31;
    float2 s = make_float2(0.f, 0.f);
#pragma unroll 4
    for (int i = 0; i < 32; i++) { const float2 w = turn[i * c & 31]; const float v = x[i][b]; s.x = fmaf(v, w.x, s.x); s.y = fmaf(v, w.y, s.y); }
    z[c][b] = times(s, a.turn[b * c]);
  }
  __syncthreads();
  for (int f = tid; f < 544; f += 128) {
    int c = f & 31, d = f >> 5;
    if (c > 16) { c = 32 - c; d = 31 - d; }                                           // as large as the one of 1024 - f
    float2 s = make_float2(0.f, 0.f);
#pragma unroll 4
    for (int b = 0; b < 32; b++) { const float2 v = times(z[c][b], turn[b * d & 31]); s.x += v.x; s.y += v.y; }
    size[f] = f <= 512 ? sqrtf(fmaf(s.x, s.x, s.y * s.y)) : 0.f;
  }
  __syncthreads();
  if (tid >= 100) return;
  const float* own = size + a.from[tid];
  float s = 0.f;
#pragma unroll 8
  for (int i = 0; i < 32; i++) s = fmaf(own[i], a.bank[tid * 32 + i], s);
  a.y[t * 100 + tid] = logf(fmaxf(s, 1e-7f));
}

// ---- y = finish(x w) ------------------------------------------------------------------------------------------------------------------------------
// A block computes a tile.  With fewer tiles than SMs, each is divided along the inputs into `parts`; the block that is done last adds them up.
#define ROWS 64                                    // frames of a tile
#define COLUMNS 128                                // and its outputs
#define DEPTH 32                                   // inputs that are in shared memory at a time
#define RECORD (ROWS * COLUMNS + ROWS * 2)         // what a part of a sum leaves behind
struct Product {
  const float* x;                                  // [rows][x_stride]
  const float* more;                               // MORE: is added to x.  SPECTRUM: [10][512], weights and bias of a convolution
  const float* w;                                  // [inputs, rounded up to DEPTH][outputs, rounded up to COLUMNS]
  const float4* c;                                 // of every output: see `product`
  const float* table;                              // TABLE: [rows][TABLED], is added to the first outputs
  float* y;                                        // [rows][y_stride]
  float* part;                                     // [blocks][RECORD]
  u32* arrived;                                    // [tiles], 0 between the launches
  int rows, inputs, outputs, x_stride, y_stride, parts;
  int channels, taps, dilation;                    // TAPS: the inputs are `channels` of the frames t + (i - taps / 2) dilation, mirrored at the ends
  int skip;                                        // so many columns of y between the first 64 outputs and the others
};
enum { NORM = 1, TAPS = 2, MORE = 4, TABLE = 8, SPECTRUM = 16 };
enum { PLAIN, ADD, SILU, GLU, GEGLU, TDNN, TANH };
#define TABLED 640

// Where the input i of row r is; 0 for one that only fills up the last DEPTH
template <int HOW> DEV const float* place(const Product& a, int r, int i) {
  if (i >= a.inputs) return 0;
  r = min(r, a.rows - 1);
  if constexpr ((HOW & TAPS) != 0) {
    const int tap = i / a.channels;
    i -= tap * a.channels;
    r = abs(r + (tap - a.taps / 2) * a.dilation);
    r = min(r, 2 * (a.rows - 1) - r);
  }
  return a.x + (size_t)r * a.x_stride + i;
}

// The constants of an output are (n, b, scale, shift).  NORM: x goes through a layer norm first, whose gain is part of w: with the mean m and the
// deviation 1 / s of a row, the output is s (x w - m n) + b.  TDNN: relu(x w + b) scale + shift
template <int HOW, int KIND> DEV void product(const Product& a) {
  constexpr bool normed = (HOW & NORM) != 0, spectrum = (HOW & SPECTRUM) != 0, tabled = (HOW & TABLE) != 0;
  __shared__ float4 X[8][DEPTH / 4][8];                                               // of row 8 g + i at [i][ ][g]: what a warp reads lies side by side
  __shared__ float4 W[DEPTH][COLUMNS / 4];
  __shared__ float2 stat[normed ? ROWS : 1][16];
  __shared__ float4 taps[spectrum ? 10 : 1][128];
  __shared__ float near[spectrum ? 9 : 1][8][8];
  __shared__ u32 last;
  const int tid = threadIdx.x, g = tid & 7, columns = tid >> 3;                       // a thread has the rows 8 g + i and the outputs 8 columns + j of the tile
  const int across = (a.outputs + COLUMNS - 1) / COLUMNS, tile = blockIdx.x / a.parts, part = blockIdx.x % a.parts;
  const int t0 = tile / across * ROWS, o0 = tile % across * COLUMNS, chunks = (a.inputs + DEPTH - 1) / DEPTH;
  const int first = chunks * part / a.parts, end = chunks * (part + 1) / a.parts;

  float sum[8][8], one[8], two[8];                                                    // one, two: sums of x and of its squares
  each<0, 8>([&](auto i) { one[i.v] = two[i.v] = 0.f; each<0, 8>([&](auto j) { sum[i.v][j.v] = 0.f; }); });
  float4 x[4], y[4], w[8];                                                            // of the next chunk
  const int xi = (tid >> 5) * 2, xq = tid >> 3 & 3;                                   // a thread brings the rows xi, xi + 1 and the inputs 4 xq, 4 (xq + 4)
  auto ask = [&](int k) {
    if constexpr (!spectrum) each<0, 4>([&](auto j) {
      const float* p = place<HOW>(a, t0 + g * 8 + xi + j.v % 2, k * DEPTH + (xq + j.v / 2 * 4) * 4);
      x[j.v] = p ? load4(p) : all4(0.f);
      if constexpr ((HOW & MORE) != 0) y[j.v] = p ? load4(a.more + (p - a.x)) : all4(0.f);
    });
    const float* from = a.w + (size_t)k * DEPTH * across * COLUMNS + o0 + (tid & 31) * 4;
    each<0, 8>([&](auto j) { w[j.v] = load4(from + (size_t)(j.v * 4 + (tid >> 5)) * across * COLUMNS); });
  };
  auto store = [&](int k) {
    if constexpr (spectrum) {                                                         // 512 channels of each of 49 pairs of frequencies
      if (k == first || k % 16 == 0) {
        float v[5];
        each<0, 5>([&](auto j) {
          const int e = tid + j.v * 128, n = e >> 6;
          if (n < 9) v[j.v] = load1(a.x + (size_t)(2 * min(t0 + (e & 7) * 8 + (e >> 3 & 7), a.rows - 1) + n / 3) * a.x_stride + 2 * (k / 16) + n % 3);
        });
        each<0, 5>([&](auto j) { const int e = tid + j.v * 128; if (e < 576) near[e >> 6][e >> 3 & 7][e & 7] = v[j.v]; });
        __syncthreads();
      }
      each<0, 4>([&](auto j) {
        const int i = xi + j.v % 2, q = xq + j.v / 2 * 4, c = k % 16 * (DEPTH / 4) + q;
        float4 v = taps[9][c];
        each<0, 9>([&](auto n) { v = mad4(all4(near[n.v][i][g]), taps[n.v][c], v); });
        X[i][q][g] = make_float4(fmaxf(v.x, 0.f), fmaxf(v.y, 0.f), fmaxf(v.z, 0.f), fmaxf(v.w, 0.f));
      });
    } else each<0, 4>([&](auto j) { X[xi + j.v % 2][xq + j.v / 2 * 4][g] = (HOW & MORE) ? x[j.v] + y[j.v] : x[j.v]; });
    each<0, 8>([&](auto j) { W[j.v * 4 + (tid >> 5)][tid & 31] = w[j.v]; });
  };
  ask(first);
  if constexpr (spectrum) {
    float4 v[10];
    each<0, 10>([&](auto n) { v[n.v] = load4(a.more + n.v * 512 + tid * 4); });
    each<0, 10>([&](auto n) { taps[n.v][tid] = v[n.v]; });
    __syncthreads();
  }
  for (int chunk = first; chunk < end;) {
    store(chunk);
    if (++chunk < end) ask(chunk);
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < DEPTH / 4; q++) {
      float4 l[8], u[4], v[4];
      each<0, 8>([&](auto i) { l[i.v] = X[i.v][q][g]; });
      each<0, 4>([&](auto k) { u[k.v] = W[q * 4 + k.v][columns * 2]; v[k.v] = W[q * 4 + k.v][columns * 2 + 1]; });
      each<0, 8>([&](auto i) {
        const float in[4] = {l[i.v].x, l[i.v].y, l[i.v].z, l[i.v].w};
        float(&s)[8] = sum[i.v];
        each<0, 4>([&](auto k) {
          s[0] = fmaf(in[k.v], u[k.v].x, s[0]); s[1] = fmaf(in[k.v], u[k.v].y, s[1]); s[2] = fmaf(in[k.v], u[k.v].z, s[2]); s[3] = fmaf(in[k.v], u[k.v].w, s[3]);
          s[4] = fmaf(in[k.v], v[k.v].x, s[4]); s[5] = fmaf(in[k.v], v[k.v].y, s[5]); s[6] = fmaf(in[k.v], v[k.v].z, s[6]); s[7] = fmaf(in[k.v], v[k.v].w, s[7]);
        });
      });
      if constexpr (normed) if (q == columns >> 1) each<0, 8>([&](auto i) {           // the threads with the same rows share the inputs
        const float p = columns & 1 ? l[i.v].z : l[i.v].x, r = columns & 1 ? l[i.v].w : l[i.v].y;
        one[i.v] += p + r; two[i.v] = fmaf(p, p, fmaf(r, r, two[i.v]));
      });
    }
    __syncthreads();
  }
  if constexpr (normed) {
    each<0, 8>([&](auto i) { stat[g * 8 + i.v][columns] = make_float2(one[i.v], two[i.v]); });
    __syncthreads();
    if (columns == 0) each<0, 8>([&](auto i) {
      one[i.v] = two[i.v] = 0.f;
      each<0, 16>([&](auto j) { const float2 s = stat[g * 8 + i.v][j.v]; one[i.v] += s.x; two[i.v] += s.y; });
    });
  }
  if (a.parts > 1) {
    float4* mine = (float4*)(a.part + (size_t)blockIdx.x * RECORD);
    each<0, 16>([&](auto n) { const float* s = &sum[n.v / 2][n.v % 2 * 4]; mine[tid + n.v * 128] = make_float4(s[0], s[1], s[2], s[3]); });
    if (normed && columns == 0) each<0, 4>([&](auto i) { mine[ROWS * COLUMNS / 4 + g + i.v * 8] = make_float4(one[2 * i.v], two[2 * i.v], one[2 * i.v + 1], two[2 * i.v + 1]); });
    __syncthreads();
    if (tid == 0) {
      fence();
      u32 before;
      asm volatile("atom.global.add.u32 %0, [%1], 1;" : "=r"(before) : "l"(a.arrived + tile));
      last = before + 1 == (u32)a.parts;
      if (last) a.arrived[tile] = 0;
      fence();
    }
    __syncthreads();
    if (!last) return;
    each<0, 8>([&](auto i) { one[i.v] = two[i.v] = 0.f; each<0, 8>([&](auto j) { sum[i.v][j.v] = 0.f; }); });
    for (int p = 0; p < a.parts; p += 2) {                                            // always in the same order: the result does not depend on who is last
      const float* s = a.part + (size_t)(tile * a.parts + p) * RECORD;
      const bool two_more = p + 1 < a.parts;
      float4 u[16], v[16], e[4], f[4];
      each<0, 16>([&](auto n) { u[n.v] = fresh4(s + (tid + n.v * 128) * 4); });
      each<0, 16>([&](auto n) { v[n.v] = two_more ? fresh4(s + RECORD + (tid + n.v * 128) * 4) : all4(0.f); });
      if constexpr (normed) each<0, 4>([&](auto i) {
        const float* at = s + ROWS * COLUMNS + (g + i.v * 8) * 4;
        e[i.v] = columns == 0 ? fresh4(at) : all4(0.f); f[i.v] = columns == 0 && two_more ? fresh4(at + RECORD) : all4(0.f);
      });
      each<0, 16>([&](auto n) {
        float* d = &sum[n.v / 2][n.v % 2 * 4];
        const float4 t = u[n.v] + v[n.v];
        d[0] += t.x; d[1] += t.y; d[2] += t.z; d[3] += t.w;
      });
      if constexpr (normed) each<0, 4>([&](auto i) {
        const float4 t = e[i.v] + f[i.v];
        one[2 * i.v] += t.x; two[2 * i.v] += t.y; one[2 * i.v + 1] += t.z; two[2 * i.v + 1] += t.w;
      });
    }
  }
  int o = o0 + columns * 8, outputs = a.outputs;                                      // the first of the eight outputs, and how many there are
  float4 c[8], more[16];
  each<0, 8>([&](auto j) { c[j.v] = load4((const float*)(a.c + o + j.v)); });
  if constexpr (KIND == ADD || tabled) each<0, 16>([&](auto n) {
    const int t = t0 + g * 8 + n.v / 2;
    const float* p = tabled ? a.table + (size_t)t * TABLED : a.y + (size_t)t * a.y_stride;
    more[n.v] = t < a.rows && o < (tabled ? TABLED : outputs) ? load4(p + o + n.v % 2 * 4) : all4(0.f);
  });
  if constexpr (normed) {                                                             // mean and 1 / deviation
    if (columns == 0) each<0, 8>([&](auto i) {
      const float m = one[i.v] / a.inputs;
      stat[g * 8 + i.v][0] = make_float2(m, 1.f / sqrtf(fmaf(-m, m, two[i.v] / a.inputs) + 1e-5f));
    });
    __syncthreads();
    each<0, 8>([&](auto i) { const float2 s = stat[g * 8 + i.v][0]; one[i.v] = s.x; two[i.v] = s.y; });
  }
  each<0, 8>([&](auto i) { each<0, 8>([&](auto j) {
    float& v = sum[i.v][j.v];
    const float4 k = c[j.v];
    v = normed ? fmaf(two[i.v], fmaf(-one[i.v], k.x, v), k.y) : v + k.y;
    if constexpr (KIND == ADD || tabled) { const float4 e = more[i.v * 2 + j.v / 4]; v += j.v % 4 == 0 ? e.x : j.v % 4 == 1 ? e.y : j.v % 4 == 2 ? e.z : e.w; }
    if constexpr (KIND == SILU) v = v * sigmoid(v);
    if constexpr (KIND == TDNN || KIND == TANH) v = fmaf(fmaxf(v, 0.f), k.z, k.w);
    if constexpr (KIND == TANH) v = tanhf(v);
  }); });
  if constexpr (KIND == GLU || KIND == GEGLU) {                                       // the second half of a tile is the gate of the first
    float4(*gate)[16][8] = (float4(*)[16][8])W;
    if (columns >= 8) each<0, 16>([&](auto n) {
      const float* s = &sum[n.v / 2][n.v % 2 * 4];
      gate[n.v / 2][(columns - 8) * 2 + n.v % 2][g] = make_float4(s[0], s[1], s[2], s[3]);
    });
    __syncthreads();
    if (columns >= 8) return;
    auto open = [](float g) { return KIND == GLU ? sigmoid(g) : g * normcdff(g); };
    each<0, 16>([&](auto n) {
      const float4 v = gate[n.v / 2][columns * 2 + n.v % 2][g];
      float* s = &sum[n.v / 2][n.v % 2 * 4];
      s[0] *= open(v.x); s[1] *= open(v.y); s[2] *= open(v.z); s[3] *= open(v.w);
    });
    o = o0 / 2 + columns * 8; outputs /= 2;
  }
  if (o >= outputs) return;                                                           // these only fill up the last COLUMNS
  o += o >= 64 ? a.skip : 0;
  each<0, 16>([&](auto n) {
    const int t = t0 + g * 8 + n.v / 2;
    const float* s = &sum[n.v / 2][n.v % 2 * 4];
    if (t < a.rows) *(float4*)(a.y + (size_t)t * a.y_stride + o + n.v % 2 * 4) = make_float4(s[0], s[1], s[2], s[3]);
  });
}
#define PRODUCT(name, how, kind) extern "C" __global__ void name(Product a) { product<how, kind>(a); }
PRODUCT(embed, SPECTRUM, PLAIN)
PRODUCT(query, NORM | TABLE, PLAIN)
PRODUCT(gate, NORM, GLU)
PRODUCT(widen, NORM, SILU)
PRODUCT(project, NORM, PLAIN)
PRODUCT(plain, 0, PLAIN)
PRODUCT(add, 0, ADD)
PRODUCT(gated, 0, GEGLU)
PRODUCT(tdnn, 0, TDNN)
PRODUCT(tdnn_taps, TAPS, TDNN)
PRODUCT(tdnn_more, TAPS | MORE, TDNN)
PRODUCT(tdnn_tanh, 0, TANH)

// ---- attention with 8 heads of 64 channels: softmax((q k + b) / 8) v ------------------------------------------------------------------------------
// A block computes one head for 32 queries.  Keys come 64 at a time; the greatest score so far, `top`, scales the sums, so that one passage is enough.
struct Attention {
  const float *q, *k, *v, *b;                      // [queries][q_stride], [keys][kv_stride] twice, [keys][b_stride]
  float* y;                                        // [queries][512]
  int queries, keys, q_stride, kv_stride, b_stride;
};
extern "C" __global__ void attend(Attention a) {
  __shared__ float4 Q[4][16][8], P[4][16][8];                                         // of query 4 g + i at [i][ ][g]
  __shared__ float4 K[4][16][16];                                                     // of key 4 columns + j at [j][ ][columns]; and after that the values
  __shared__ float4 best[4][8][4];
  float4(*V)[16] = (float4(*)[16])K;
  const int tid = threadIdx.x, g = tid & 7, columns = tid >> 3, head = blockIdx.x & 7, t0 = (blockIdx.x >> 3) * 32;
  float4 k[8], v[8];
  float b[4], sum[4][4], all[4], top[4];
  auto ask = [&](int s0) {
    each<0, 8>([&](auto n) {
      const int s = s0 + (g + n.v % 2 * 8) * 4 + n.v / 2, e = tid + n.v * 128;
      k[n.v] = s < a.keys ? load4(a.k + (size_t)s * a.kv_stride + head * 64 + columns * 4) : all4(0.f);
      v[n.v] = s0 + (e >> 4) < a.keys ? load4(a.v + (size_t)(s0 + (e >> 4)) * a.kv_stride + head * 64 + (e & 15) * 4) : all4(0.f);
    });
    each<0, 4>([&](auto j) { const int s = s0 + columns * 4 + j.v; b[j.v] = s < a.keys ? load1(a.b + (size_t)s * a.b_stride + head) : -INF_F; });
  };
  float4 mine[4];
  each<0, 4>([&](auto i) { mine[i.v] = load4(a.q + (size_t)min(t0 + g * 4 + i.v, a.queries - 1) * a.q_stride + head * 64 + columns * 4); });
  ask(0);
  each<0, 4>([&](auto i) { Q[i.v][columns][g] = mine[i.v]; all[i.v] = 0.f; top[i.v] = -INF_F; each<0, 4>([&](auto j) { sum[i.v][j.v] = 0.f; }); });
  for (int now = 0; now < a.keys; now += 64) {
    each<0, 8>([&](auto n) { K[n.v / 2][columns][g + n.v % 2 * 8] = k[n.v]; });
    __syncthreads();
    float score[4][4], more[4][4], total[4];                                          // more, total: the sums of these keys
    each<0, 4>([&](auto i) { total[i.v] = 0.f; each<0, 4>([&](auto j) { score[i.v][j.v] = more[i.v][j.v] = 0.f; }); });
#pragma unroll 1
    for (int d = 0; d < 16; d++) {
      float4 q[4], p[4];
      each<0, 4>([&](auto i) { q[i.v] = Q[i.v][d][g]; p[i.v] = K[i.v][d][columns]; });
      each<0, 4>([&](auto i) { each<0, 4>([&](auto j) {
        float& s = score[i.v][j.v];
        s = fmaf(q[i.v].x, p[j.v].x, s); s = fmaf(q[i.v].y, p[j.v].y, s); s = fmaf(q[i.v].z, p[j.v].z, s); s = fmaf(q[i.v].w, p[j.v].w, s);
      }); });
    }
    each<0, 4>([&](auto i) {
      each<0, 4>([&](auto j) { score[i.v][j.v] = (score[i.v][j.v] + b[j.v]) * 0.125f; });
      ((float*)best[i.v][g])[columns] = fmaxf(fmaxf(score[i.v][0], score[i.v][1]), fmaxf(score[i.v][2], score[i.v][3]));
    });
    __syncthreads();
    each<0, 8>([&](auto n) { V[(tid >> 4) + n.v * 8][tid & 15] = v[n.v]; });
    if (now + 64 < a.keys) ask(now + 64);
    each<0, 4>([&](auto i) {
      float most = top[i.v];
      each<0, 4>([&](auto j) { const float4 s = best[i.v][g][j.v]; most = fmaxf(most, fmaxf(fmaxf(s.x, s.y), fmaxf(s.z, s.w))); });
      const float scale = expf(top[i.v] - most);
      top[i.v] = most; all[i.v] *= scale;
      each<0, 4>([&](auto j) { sum[i.v][j.v] *= scale; });
      P[i.v][columns][g] = make_float4(expf(score[i.v][0] - most), expf(score[i.v][1] - most), expf(score[i.v][2] - most), expf(score[i.v][3] - most));
    });
    __syncthreads();
#pragma unroll 1
    for (int s = 0; s < 16; s++) {
      float4 p[4], u[4];
      each<0, 4>([&](auto i) { p[i.v] = P[i.v][s][g]; u[i.v] = V[s * 4 + i.v][columns]; });
      each<0, 4>([&](auto i) {
        const float in[4] = {p[i.v].x, p[i.v].y, p[i.v].z, p[i.v].w};
        each<0, 4>([&](auto n) {
          total[i.v] += in[n.v];
          more[i.v][0] = fmaf(in[n.v], u[n.v].x, more[i.v][0]); more[i.v][1] = fmaf(in[n.v], u[n.v].y, more[i.v][1]);
          more[i.v][2] = fmaf(in[n.v], u[n.v].z, more[i.v][2]); more[i.v][3] = fmaf(in[n.v], u[n.v].w, more[i.v][3]);
        });
      });
    }
    each<0, 4>([&](auto i) { all[i.v] += total[i.v]; each<0, 4>([&](auto j) { sum[i.v][j.v] += more[i.v][j.v]; }); });
    __syncthreads();
  }
  each<0, 4>([&](auto i) {
    const int t = t0 + g * 4 + i.v;
    const float s = 1.f / all[i.v];
    if (t < a.queries) *(float4*)(a.y + (size_t)t * 512 + head * 64 + columns * 4) = make_float4(sum[i.v][0] * s, sum[i.v][1] * s, sum[i.v][2] * s, sum[i.v][3] * s);
  });
}

// ---- what needs whole rows ------------------------------------------------------------------------------------------------------------------------
// A layer norm over 512 channels.  CONVOLVE: of the sum of 15 frames, each channel with its own weights, and with a SiLU behind it.  A block has 8
// frames, a thread 4 channels of them.
struct Norm {
  const float* x;                                  // [rows][512]
  const float* w;                                  // [15][512]
  const float4* c;                                 // of every channel: gain, bias, and what is added to the sum of the 15
  float* y;
  int rows;
};
template <bool CONVOLVE> DEV void norm(const Norm& a) {
  __shared__ float4 part[8];
  const int tid = threadIdx.x, t0 = blockIdx.x * 8;
  const float* x = a.x + tid * 4;
  float4 v[8], c[4];
  each<0, 4>([&](auto i) { c[i.v] = load4((const float*)(a.c + tid * 4 + i.v)); });
  if constexpr (CONVOLVE) {
    float4 u[22], w[15];
    each<0, 22>([&](auto i) { const int t = t0 + i.v - 7; u[i.v] = t >= 0 && t < a.rows ? load4(x + (size_t)t * 512) : all4(0.f); });
    each<0, 15>([&](auto i) { w[i.v] = load4(a.w + i.v * 512 + tid * 4); });
    each<0, 8>([&](auto f) {
      v[f.v] = make_float4(c[0].z, c[1].z, c[2].z, c[3].z);
      each<0, 15>([&](auto i) { v[f.v] = mad4(u[f.v + i.v], w[i.v], v[f.v]); });
    });
  } else each<0, 8>([&](auto f) { v[f.v] = t0 + f.v < a.rows ? load4(x + (size_t)(t0 + f.v) * 512) : all4(0.f); });
  auto mean = [&](float (&s)[8]) {                                                    // over the channels of each frame
    each<0, 8>([&](auto f) { s[f.v] = lanes(s[f.v]); });
    if ((tid & 31) == 0) each<0, 8>([&](auto f) { ((float*)&part[f.v])[tid >> 5] = s[f.v]; });
    __syncthreads();
    each<0, 8>([&](auto f) { s[f.v] = sum4(part[f.v]) * (1.f / 512); });
    __syncthreads();
  };
  float m[8], s[8];
  each<0, 8>([&](auto f) { m[f.v] = sum4(v[f.v]); });
  mean(m);
  each<0, 8>([&](auto f) { v[f.v] = v[f.v] - all4(m[f.v]); s[f.v] = dot4(v[f.v], v[f.v], 0.f); });
  mean(s);
  const float4 gain = make_float4(c[0].x, c[1].x, c[2].x, c[3].x), bias = make_float4(c[0].y, c[1].y, c[2].y, c[3].y);
  each<0, 8>([&](auto f) {
    float4 y = mad4(v[f.v] * all4(1.f / sqrtf(s[f.v] + 1e-5f)), gain, bias);
    if constexpr (CONVOLVE) y = y * make_float4(sigmoid(y.x), sigmoid(y.y), sigmoid(y.z), sigmoid(y.w));
    if (t0 + f.v < a.rows) *(float4*)(a.y + (size_t)(t0 + f.v) * 512 + tid * 4) = y;
  });
}
extern "C" __global__ void normalize(Norm a) { norm<false>(a); }
extern "C" __global__ void convolve(Norm a) { norm<true>(a); }

// Every row of x [blocks][width] gets the same length: y = x / |x| gain
struct Lengths { const float *x, *gain; float* y; int width; };
extern "C" __global__ void lengths(Lengths a) {
  __shared__ float part[256];
  const int tid = threadIdx.x, n = blockDim.x;
  const float* x = a.x + (size_t)blockIdx.x * a.width;
  float s = 0.f;
  for (int i = tid; i < a.width; i += n) s = fmaf(x[i], x[i], s);
  part[tid] = s;
  __syncthreads();
  s = 0.f;
  for (int i = 0; i < n; i++) s += part[i];
  s = 1.f / fmaxf(sqrtf(s), 1e-12f);
  for (int i = tid; i < a.width; i += n) a.y[(size_t)blockIdx.x * a.width + i] = x[i] * s * a.gain[i];
}

// ---- what needs whole columns ---------------------------------------------------------------------------------------------------------------------
// Mean and deviation of every channel over time; WEIGHTED: with the softmax of `scores` over time as weights.  A block has 32 channels, a thread 4 of
// them and every 32nd frame
struct Pool { const float *x, *scores; float *mean, *deviation; int rows, width; };
template <bool WEIGHTED, bool DEVIATION> DEV void pool(const Pool& a) {
  __shared__ float4 part[32][8];
  const int tid = threadIdx.x, own = tid & 7, o = blockIdx.x * 32 + own * 4, first = tid >> 3;
  auto most = [](const float4& a, const float4& b) { return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w)); };
  auto plus = [](const float4& a, const float4& b) { return a + b; };
  auto together = [&](float4 v, const auto& f) {                                      // of all threads with the same channels
    part[first][own] = v;
    __syncthreads();
    v = part[0][own];
    each<1, 32>([&](auto i) { v = f(v, part[i.v][own]); });
    __syncthreads();
    return v;
  };
  auto frames = [&](const auto& f) {                                                  // f(x, score) for the frames of this thread, eight at a time
    for (int t = first; t < a.rows; t += 256) {
      float4 u[8], v[8];
      each<0, 8>([&](auto i) {
        const size_t at = (size_t)min(t + i.v * 32, a.rows - 1) * a.width + o;
        u[i.v] = load4(a.x + at);
        if constexpr (WEIGHTED) v[i.v] = load4(a.scores + at);
      });
      each<0, 8>([&](auto i) { if (t + i.v * 32 < a.rows) f(u[i.v], v[i.v]); });
    }
  };
  float4 top = all4(-INF_F), all = all4(0.f), m = all, s = all;
  if constexpr (WEIGHTED) {
    frames([&](const float4&, const float4& v) { top = most(top, v); });
    top = together(top, most);
  }
  auto weight = [&](const float4& v) {
    if constexpr (WEIGHTED) return make_float4(expf(v.x - top.x), expf(v.y - top.y), expf(v.z - top.z), expf(v.w - top.w));
    else return all4(1.f);
  };
  frames([&](const float4& v, const float4& score) { const float4 p = weight(score); all = all + p; m = mad4(p, v, m); });
  all = together(all, plus); m = together(m, plus);
  m = make_float4(m.x / all.x, m.y / all.y, m.z / all.z, m.w / all.w);
  if (first == 0) *(float4*)(a.mean + o) = m;
  if constexpr (DEVIATION) {
    frames([&](const float4& v, const float4& score) { const float4 d = v - m; s = mad4(weight(score), d * d, s); });
    s = together(s, plus);
    auto root = [](float v, float n) { return sqrtf(fmaxf(v / n, 1e-12f)); };
    if (first == 0) *(float4*)(a.deviation + o) = make_float4(root(s.x, all.x), root(s.y, all.y), root(s.z, all.z), root(s.w, all.w));
  }
}
extern "C" __global__ void average(Pool a) { pool<false, false>(a); }
extern "C" __global__ void statistics(Pool a) { pool<false, true>(a); }
extern "C" __global__ void attentive(Pool a) { pool<true, true>(a); }

// y[o step] = finish(x w[o] + b[o]) for a single row x.  A block has 8 outputs, one for each warp
struct Dense { const float *x, *w, *b; float* y; int inputs, step; };              // w [outputs][inputs], a multiple of 128
template <int KIND> DEV void dense(const Dense& a) {
  const int tid = threadIdx.x, lane = tid & 31, o = blockIdx.x * 8 + (tid >> 5), n = a.inputs / 128;
  const float *x = a.x + lane * 4, *w = a.w + (size_t)o * a.inputs + lane * 4;
  float s = 0.f;
  for (int i = 0; i < n; i += 8) {
    float4 u[8], v[8];
    each<0, 8>([&](auto j) { const bool in = i + j.v < n; u[j.v] = in ? load4(x + (i + j.v) * 128) : all4(0.f); v[j.v] = in ? load4(w + (i + j.v) * 128) : all4(0.f); });
    each<0, 8>([&](auto j) { s = dot4(u[j.v], v[j.v], s); });
  }
  s = lanes(s) + a.b[o];
  if (lane == 0) a.y[o * a.step] = KIND == 1 ? fmaxf(s, 0.f) : KIND == 2 ? sigmoid(s) : s;
}
extern "C" __global__ void dense_plain(Dense a) { dense<0>(a); }
extern "C" __global__ void dense_relu(Dense a) { dense<1>(a); }
extern "C" __global__ void dense_sigmoid(Dense a) { dense<2>(a); }

// y = rest + x gate, with 512 channels.  A block has 8 frames, a thread 4 channels of them
struct Excite { const float *x, *rest, *gate; float* y; int rows, x_stride, rest_stride, y_stride; };
extern "C" __global__ void excite(Excite a) {
  const int o = threadIdx.x * 4, t0 = blockIdx.x * 8;
  const float4 g = load4(a.gate + o);
  float4 x[8], r[8];
  each<0, 8>([&](auto f) {
    const size_t t = min(t0 + f.v, a.rows - 1);
    x[f.v] = load4(a.x + t * a.x_stride + o); r[f.v] = load4(a.rest + t * a.rest_stride + o);
  });
  each<0, 8>([&](auto f) { if (t0 + f.v < a.rows) *(float4*)(a.y + (size_t)(t0 + f.v) * a.y_stride + o) = mad4(x[f.v], g, r[f.v]); });
}
