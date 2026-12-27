// BigVGAN vocoder: convolutions on the tensor cores and alias-free activations.
//
// Signals are stored as [channels / 16][positions][16 channels], in fp32 or, as input of a convolution, in fp16.  Several sequences lie behind each
// other on the position axis: sequence s has the positions GAP (s + 1) + rate a[s] ... + rate (a[s + 1] - a[s]), where a[] counts tokens.  Signals in fp16
// hold zeros between the sequences, and so provide the zero padding of the convolutions.
//
// Products are computed in fp16 and summed in fp16 over CHAIN steps, then in fp32.  Upstream's convolutions, which cuDNN runs with TF32 inputs, have the
// same precision: 10 bits behind the point.  Where the rounding of the inputs matters, they come as two halves (`lo` in `merge`), which gives 21 bits.
#include "common.h"
#define GAP 32
typedef long long s64;
#ifndef STEPS
#define STEPS 6                                    // steps in flight
#endif
#ifndef CHAIN
#define CHAIN 3                                    // steps summed in fp16, a divisor of STEPS
#endif

struct Sig { u64 at; int stride, _; };             // address of (group 0, position 0, channel 0)
DEV float* f32(const Sig& s, int group, int t, int c) { return (float*)s.at + ((s64)group * s.stride + t) * 16 + c; }
DEV u16* f16(const Sig& s, int group, int t, int c) { return (u16*)s.at + ((s64)group * s.stride + t) * 16 + c; }

struct Batch { const int* a; int count, rate; };   // sequences, samples per token
DEV int seq_first(const Batch& b, int s) { return GAP * (s + 1) + b.rate * b.a[s]; }
DEV int seq_end(const Batch& b, int s) { return GAP * (s + 1) + b.rate * b.a[s + 1]; }

// ---- convolutions ---------------------------------------------------------------------------------------------------------------------------------
// out[t] = bias + res[t] + sum_k w[k] y[t + lead + k d].  A block computes 16 MT channels x SPAN positions; every warp has its own 8 NT positions.
// Weights: [output tiles][steps][MT][32 lanes][4 words], a step being 16 input channels at one tap, all taps of the first 16 channels first.
struct Conv { Sig y, res, out; const uint4* w; const float* bias; int groups, K, d, lead, first, count, steps, blocks; };
struct Convs { Conv c[3]; };
#ifndef WARPS
#define WARPS 4
#endif
#ifndef CONVS
#define CONVS CONV(2, 4) CONV(3, 4)
#endif

template <int MT, int NT>
struct Step {
  uint4 a[MT];
  uint2 b[NT];
  DEV void load(const uint4* w, const char* y) {
    each<0, MT>([&](auto m) { a[m.v] = w[m.v * 32]; });
    each<0, NT>([&](auto n) { b[n.v] = *(const uint2*)(y + n.v * 256); });
  }
};

// The first `real` of the steps count.  sum[m][n][0..3]: channels r, r + 8 of tile m x positions 2 p, 2 p + 1 of tile n, in the order [r][2p] [r][2p+1] [r+8][2p] [r+8][2p+1]
template <int MT, int NT>
DEV void products(float (&sum)[MT][NT][4], const uint4* w, const char* y, int K, int near, int far, int real, int steps) {
  Step<MT, NT> s[STEPS];
  int k = 0;
  auto load = [&](auto u) {
    s[u.v].load(w, y);
    w += 32 * MT; k++; real--;
    const bool wrap = k == K;
    y += real <= 0 ? 0 : wrap ? far : near; k = wrap ? 0 : k;          // steps that were added have the weight 0, but may not meet a NaN
  };
  uint2 part[MT][NT];
  auto use = [&](auto u) {
    constexpr int U = decltype(u)::v;
    each<0, MT>([&](auto m) { each<0, NT>([&](auto n) {
      if constexpr (U % CHAIN == 0) part[m.v][n.v] = make_uint2(0, 0);
      mma16(part[m.v][n.v], s[U].a[m.v], s[U].b[n.v].x, s[U].b[n.v].y);
    }); });
  };
  auto add = [&](auto u) {
    if constexpr (decltype(u)::v % CHAIN == CHAIN - 1)
      each<0, MT>([&](auto m) { each<0, NT>([&](auto n) {
        const uint2 v = part[m.v][n.v];
        float(&d)[4] = sum[m.v][n.v];
        d[0] += lo2f(v.x); d[1] += hi2f(v.x); d[2] += lo2f(v.y); d[3] += hi2f(v.y);
      }); });
  };
  each<0, STEPS>(load);
  for (int left = steps / STEPS - 1; left > 0; left--) each<0, STEPS>([&](auto u) { use(u); load(u); add(u); });
  each<0, STEPS>([&](auto u) { use(u); add(u); });
}

template <int MT, int NT, bool RES>
DEV void conv(const Conv& c, int block) {
  constexpr int SPAN = WARPS * NT * 8;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, p = lane & 3;
  const int per = (c.count + SPAN - 1) / SPAN, tile = block / per * MT, end = c.first + c.count;
  const int t0 = c.first + block % per * SPAN + warp * NT * 8;
  if (t0 >= end) return;
  float sum[MT][NT][4];
  each<0, MT>([&](auto m) {
    const float b0 = c.bias[(tile + m.v) * 16 + r], b1 = c.bias[(tile + m.v) * 16 + r + 8];
    each<0, NT>([&](auto n) {
      each<0, 4>([&](auto i) {
        const float v = i.v < 2 ? b0 : b1;
        sum[m.v][n.v][i.v] = RES ? v + *f32(c.res, tile + m.v, t0 + n.v * 8 + 2 * p + (i.v & 1), r + 8 * (i.v >> 1)) : v;
      });
    });
  });
  products<MT, NT>(sum, c.w + (s64)(tile / MT) * c.steps * MT * 32 + lane, (const char*)f16(c.y, 0, t0 + c.lead + r, 4 * p), c.K, c.d * 32, (c.y.stride - (c.K - 1) * c.d) * 32, c.groups * c.K, c.steps);
  each<0, MT>([&](auto m) { each<0, NT>([&](auto n) { each<0, 4>([&](auto i) {
    const int t = t0 + n.v * 8 + 2 * p + (i.v & 1);
    if (t < end) *f32(c.out, tile + m.v, t, r + 8 * (i.v >> 1)) = sum[m.v][n.v][i.v];
  }); }); });
}
// Three convolutions at once, one of each residual block; the one with the longest kernel first.
template <int MT, int NT, bool RES>
DEV void three(const Convs& a) {
  int b = blockIdx.x, i = 0;
  while (i < 2 && b >= a.c[i].blocks) b -= a.c[i++].blocks;
  conv<MT, NT, RES>(a.c[i], b);
}
#define CONV(MT, NT) \
  extern "C" __global__ void bv_conv_##MT##_##NT(Convs a) { three<MT, NT, false>(a); } \
  extern "C" __global__ void bv_conv_##MT##_##NT##_res(Convs a) { three<MT, NT, true>(a); }
CONVS

// Transposed convolution with stride `up` (1: an ordinary convolution): output sample up n + j is a convolution of its own, with K taps, whose weights
// follow those of j - 1.  Taps start at n + lead for j < up / 2, and one later for the others if `lates`.  `bias` [sequences][bias_stride]
struct Up { Conv c; Batch in; int up, channels, lates, bias_stride, lo, hi; };     // outputs outside lo ... hi - 1 have no room
extern "C" __global__ void bv_up(Up a) {
  constexpr int MT = 2, NT = 4, SPAN = WARPS * NT * 8;
  const Conv& c = a.c;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, r = lane >> 2, p = lane & 3;
  const int per = (c.count + SPAN - 1) / SPAN, tile = blockIdx.x / per * MT, tiles = (a.channels + 16 * MT - 1) / (16 * MT) * MT, phase = tile / tiles, to = tile % tiles;
  const int end = c.first + c.count, t0 = c.first + blockIdx.x % per * SPAN + warp * NT * 8;
  if (t0 >= end) return;
  float sum[MT][NT][4];
  each<0, MT>([&](auto m) { each<0, NT>([&](auto n) { each<0, 4>([&](auto i) { sum[m.v][n.v][i.v] = 0.f; }); }); });
  const int lead = c.lead + (a.lates && phase >= a.up / 2);
  products<MT, NT>(sum, c.w + (s64)(tile / MT) * c.steps * MT * 32 + lane, (const char*)f16(c.y, 0, t0 + lead + r, 4 * p), c.K, 32, (c.y.stride - (c.K - 1)) * 32, c.groups * c.K, c.steps);
  each<0, NT>([&](auto n) { each<0, 2>([&](auto j) {
    const int t = t0 + n.v * 8 + 2 * p + j.v;
    int s = 0;
    while (s + 1 < a.in.count && t >= seq_first(a.in, s + 1)) s++;
    if (t >= seq_first(a.in, s) && t < seq_end(a.in, s)) {
      const int q = a.up * t + phase - (a.up - 1) * GAP * (s + 1);
      if (q < a.lo || q >= a.hi) return;
      const float* bias = c.bias + (s64)s * a.bias_stride;
      each<0, MT>([&](auto m) { each<0, 2>([&](auto h) {
        const int ch = (to + m.v) * 16 + r + 8 * h.v;
        if ((to + m.v) * 16 < a.channels) *f32(c.out, to + m.v, q, r + 8 * h.v) = ch < a.channels ? sum[m.v][n.v][2 * h.v + j.v] + bias[ch] : 0.f;
      }); });
    }
  }); });
}

// ---- alias-free activation ------------------------------------------------------------------------------------------------------------------------
// The signal is upsampled by two, goes through v + sin(a v)^2 / b, and is downsampled again; both filters have 12 taps (UPF, DNF).  With the pair n of
// upsampled values computed from x[n - 3 .. n + 3], output i needs the pairs i - 3 .. i + 3.  Beyond its ends a sequence is continued by 5 samples
// of the same value and then by zeros: this is what upstream's CUDA kernel does.
struct Act { Sig x, y; const float *a, *b; int groups, first, count, blocks; };
struct Acts { Act c[3]; Batch seq; };
static __constant__ const float upf[12] = {UPF}, dnf[12] = {DNF};
#ifndef RUN
#define RUN 56                                     // positions per lane, a multiple of 7
#endif

struct One { Sig x; DEV float operator()(int g, int t, int c) const { return *f32(x, g, t, c); } };
struct Mean { Sig x[3]; DEV float operator()(int g, int t, int c) const { return (*f32(x[0], g, t, c) + *f32(x[1], g, t, c) + *f32(x[2], g, t, c)) / 3.f; } };

template <bool EDGE, class X>
DEV void run(const X& x, const Sig& y, int g, int ch, float a, float b, int from, int to, int first, int end) {
  auto at = [&](int t) {
    if (!EDGE) return x(g, t, ch);
    const float v = x(g, max(first, min(t, end - 1)), ch);
    return t < first - 5 || t >= end + 5 ? 0.f : v;
  };
  auto snake = [&](float v) { const float s = __sinf(v * a); return fmaf(s * s, b, v); };
  float v[7], even[7], odd[7], next[7];                                // rings: v[(j + q) % 7] = x[i + q], even / odd[(j + q) % 7] = pair i - 3 + q
  // Written as a chain of fmaf(), because the compiler would fuse a sum of products differently from place to place.
  auto pair = [&](auto slot, float x0, float x1, float x2, float x3, float x4, float x5, float x6) {
    even[slot.v] = snake(2.f * fmaf(x5, upf[1], fmaf(x4, upf[3], fmaf(x3, upf[5], fmaf(x2, upf[7], fmaf(x1, upf[9], x0 * upf[11]))))));
    odd[slot.v] = snake(2.f * fmaf(x6, upf[0], fmaf(x5, upf[2], fmaf(x4, upf[4], fmaf(x3, upf[6], fmaf(x2, upf[8], x1 * upf[10]))))));
  };
  float w[12];
  each<0, 12>([&](auto q) { w[q.v] = at(from - 6 + q.v); });
  each<0, 7>([&](auto j) { next[j.v] = at(from + 6 + j.v); });
  each<0, 6>([&](auto q) { pair(q, w[q.v], w[q.v + 1], w[q.v + 2], w[q.v + 3], w[q.v + 4], w[q.v + 5], w[q.v + 6]); });
  each<0, 6>([&](auto q) { v[q.v] = w[q.v + 6]; });
  even[6] = odd[6] = v[6] = 0.f;
  for (int i = from; i < to; i += 7) {
    float later[7];
    each<0, 7>([&](auto j) { later[j.v] = at(i + 13 + j.v); });
    each<0, 7>([&](auto j) {
      constexpr int J = decltype(j)::v;
      v[(J + 6) % 7] = next[J];
      pair(Int<(J + 6) % 7>(), v[J % 7], v[(J + 1) % 7], v[(J + 2) % 7], v[(J + 3) % 7], v[(J + 4) % 7], v[(J + 5) % 7], v[(J + 6) % 7]);
      float o = 0.f;
      each<0, 6>([&](auto q) { o = fmaf(dnf[2 * q.v], odd[(J + q.v) % 7], o); o = fmaf(dnf[2 * q.v + 1], even[(J + q.v + 1) % 7], o); });
      if (i + J < to) *f16(y, g, i + J, ch) = f2h(o);
    });
    each<0, 7>([&](auto j) { next[j.v] = later[j.v]; });
  }
}
template <class X>
DEV void act(const X& x, const Act& c, const Batch& seq, int block) {
  const int lanes = blockDim.x, half = threadIdx.x >> 4, ch = threadIdx.x & 15;                   // 16 lanes share a stretch, one channel each
  const int span = (lanes >> 4) * RUN, per = (c.count + span - 1) / span, g = block / per;
  const int from = c.first + block % per * span + half * RUN, to = min(from + RUN, c.first + c.count);
  if (from >= to) return;
  const float a = c.a[g * 16 + ch], b = c.b[g * 16 + ch];
  int t = from;
  for (int s = 0; s < seq.count; s++) {
    const int first = seq_first(seq, s), end = seq_end(seq, s), lo = max(from, first), hi = min(to, end);
    if (lo >= hi) continue;
    for (; t < lo; t++) *f16(c.y, g, t, ch) = 0;
    if (lo - 6 >= first && hi + 6 <= end) run<false>(x, c.y, g, ch, a, b, lo, hi, first, end);
    else run<true>(x, c.y, g, ch, a, b, lo, hi, first, end);
    t = hi;
  }
  for (; t < to; t++) *f16(c.y, g, t, ch) = 0;
}
extern "C" __global__ void bv_act(Acts a) {
  int b = blockIdx.x, i = 0;
  while (i < 2 && b >= a.c[i].blocks) b -= a.c[i++].blocks;
  act(One{a.c[i].x}, a.c[i], a.seq, b);
}
// The last activation works on the mean of the three residual blocks (c[0].x, c[1].x, c[2].x).
extern "C" __global__ void bv_act_mean(Acts a) { act(Mean{{a.c[0].x, a.c[1].x, a.c[2].x}}, a.c[0], a.seq, blockIdx.x); }

// ---- the rest -------------------------------------------------------------------------------------------------------------------------------------
// Input of an upsampling step: the mean of `parts` signals in fp16, zeros between the sequences.  With `lo` the rounding errors follow as further groups.
struct Merge { Sig x[3], y; Batch seq; int parts, groups, first, count, lo; };
extern "C" __global__ void bv_merge(Merge a) {
  const int row = threadIdx.x >> 4, ch = threadIdx.x & 15, span = (blockDim.x >> 4) * 8, per = (a.count + span - 1) / span, g = blockIdx.x / per;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int t = a.first + blockIdx.x % per * span + j * (blockDim.x >> 4) + row;
    if (t >= a.first + a.count) break;
    int s = 0;
    while (s + 1 < a.seq.count && t >= seq_first(a.seq, s + 1)) s++;
    float v = 0.f;
    if (t >= seq_first(a.seq, s) && t < seq_end(a.seq, s)) {
      v = *f32(a.x[0], g, t, ch);
      if (a.parts == 3) v = (v + *f32(a.x[1], g, t, ch) + *f32(a.x[2], g, t, ch)) / 3.f;
    }
    const u16 h = f2h(v);
    *f16(a.y, g, t, ch) = h;
    if (a.lo) *f16(a.y, g + a.groups, t, ch) = f2h(v - h2f(h));
  }
}
// Latent vectors x [tokens][16 groups] -> two halves, as above
struct Load { const float* x; Sig y; Batch seq; int groups, count; };
extern "C" __global__ void bv_load(Load a) {
  const int t = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4), ch = threadIdx.x & 15;
  if (t >= a.count) return;
  int s = 0;
  while (s + 1 < a.seq.count && t >= seq_first(a.seq, s + 1)) s++;
  const bool in = t >= seq_first(a.seq, s) && t < seq_end(a.seq, s);
  for (int g = 0; g < a.groups; g++) {
    const float v = in ? a.x[((s64)(t - GAP * (s + 1)) * a.groups + g) * 16 + ch] : 0.f;
    const u16 h = f2h(v);
    *f16(a.y, g, t, ch) = h;
    *f16(a.y, g + a.groups, t, ch) = f2h(v - h2f(h));
  }
}
// wave = tanh(bias + conv(y)) with 7 taps, 24 channels -> 1.  w [7][32]; the sequences follow each other without gaps.
// Into fp32 and 16 bit integers, the latter as upstream does it: 32767 times that, without the fraction.
struct Post { Sig y; const float* w; float* wave; short* pcm; float bias; Batch seq; int first, count; };
extern "C" __global__ void bv_post(Post a) {
  constexpr int T = 16;
  const int from = a.first + (blockIdx.x * blockDim.x + threadIdx.x) * T, to = min(from + T, a.first + a.count);
  if (from >= to) return;
  float sum[7];
  each<0, 7>([&](auto k) { sum[k.v] = a.bias; });
  int s = 0;
  while (s + 1 < a.seq.count && from >= seq_first(a.seq, s + 1)) s++;
  // the row at t + 3 is the last one that output t needs; sum[k]: output t + k
  for (int t = from - 6; t < to; t++) {
    const uint4 u = *(const uint4*)f16(a.y, 0, t + 3, 0), v = *(const uint4*)f16(a.y, 0, t + 3, 8);
    const uint4 z = *(const uint4*)f16(a.y, 1, t + 3, 0);
    float x[24];
    each<0, 4>([&](auto i) {
      const u32 p = (&u.x)[i.v], q = (&v.x)[i.v], r = (&z.x)[i.v];
      x[2 * i.v] = lo2f(p); x[2 * i.v + 1] = hi2f(p); x[8 + 2 * i.v] = lo2f(q); x[9 + 2 * i.v] = hi2f(q); x[16 + 2 * i.v] = lo2f(r); x[17 + 2 * i.v] = hi2f(r);
    });
    each<0, 7>([&](auto k) { each<0, 24>([&](auto c) { sum[k.v] = fmaf(a.w[(6 - k.v) * 32 + c.v], x[c.v], sum[k.v]); }); });
    if (t >= from) {
      while (s + 1 < a.seq.count && t >= seq_first(a.seq, s + 1)) s++;
      if (t >= seq_first(a.seq, s) && t < seq_end(a.seq, s)) {
        const float v = tanhf(sum[0]);
        a.wave[t - GAP * (s + 1)] = v;
        a.pcm[t - GAP * (s + 1)] = (short)(int)max(-32767.f, min(32767.f, 32767.f * v));
      }
    }
    each<0, 6>([&](auto k) { sum[k.v] = sum[k.v + 1]; });
    sum[6] = a.bias;
  }
}
