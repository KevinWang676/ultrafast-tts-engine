// Fused activation kernels for the HiFT vocoder.  Tensors are [batch * channels][length] in fp32.
#include "common.h"

// Activated signals are stored as [batch * channels][PAD + length].  Causal convolutions read up to (K - 1) d <= 50 samples of the
// past; for the first ones that is the PAD, which holds zeros.
#define PAD 64

// y = snake(x)
extern "C" __global__ void hift_snake(const float* x, float* y, const float* alpha, int C, int L, int rows) {
  const int seg = blockDim.x * 8, per = (L + seg - 1) / seg;           // each block handles one stretch of one channel row
  const int row = blockIdx.x / per, s0 = (blockIdx.x % per) * seg;
  if (row >= rows) return;
  const float* px = x + (size_t)row * L;
  float* py = y + (size_t)row * (PAD + L);
  const float a = alpha[row % C], inv = 1.f / (a + 1e-9f);
  if (s0 == 0) for (int t = threadIdx.x; t < PAD; t += blockDim.x) py[t] = 0.f;
  py += PAD;
#pragma unroll 4
  for (int j = 0; j < 8; j++) {
    const int t = s0 + threadIdx.x + j * blockDim.x;
    if (t < L) {
      const float v = px[t], s = sinf(v * a);
      py[t] = v + inv * (s * s);
    }
  }
}

// y = leaky_relu((a + b + c) / 3, slope) behind `pad` zero columns: closes the three parallel residual blocks.
extern "C" __global__ void hift_merge(const float* a, const float* b, const float* c, float* y, float slope, int L, int pad, int rows) {
  const int seg = blockDim.x * 8, per = (L + seg - 1) / seg;
  const int row = blockIdx.x / per, s0 = (blockIdx.x % per) * seg;
  if (row >= rows) return;
  const size_t o = (size_t)row * L;
  float* py = y + (size_t)row * (L + pad);
  if (s0 == 0) for (int t = threadIdx.x; t < pad; t += blockDim.x) py[t] = 0.f;
  py += pad;
#pragma unroll 4
  for (int j = 0; j < 8; j++) {
    const int t = s0 + threadIdx.x + j * blockDim.x;
    if (t < L) {
      const float v = (a[o + t] + b[o + t] + c[o + t]) / 3.f;
      py[t] = v > 0.f ? v : v * slope;
    }
  }
}

// ---- convolutions of the residual blocks --------------------------------------------------------------------------------------------------
// v = bias + conv(x), K taps, dilation d; if res: v += res, out = v; if y: y = snake(v).
//
// A block computes 32 channels x 8 NT samples.  Its P warps share the input channels among them; a lane accumulates 8 channels of NT
// samples that lie 8 apart, so neighbouring lanes hold neighbouring samples.  At the end the warps add up their results by recursive
// halving: partners exchange halves of their channels, until each warp is left with the final values of 8 / P channels.
// Weights are stored as [channels / 32][channels][K][32].  Reads go up to 8 NT - 1 samples past the end of a row of x.
struct Conv { const float *x, *w, *bias, *res; float *out, *y; const float* alpha; int C, L, K, d; };
extern __shared__ float shm[];                                         // [P][4][NT][32]

// Operands of one step: the weights of a lane's channels for one input channel and tap, and the input samples.
template <int NT>
struct Step {
  float4 v, w;
  float x[NT];
  DEV void load(const float* pw, const float* px) {
    v = ((const float4*)pw)[0];
    w = ((const float4*)pw)[1];
#pragma unroll
    for (int j = 0; j < NT; j++) x[j] = px[8 * j];
  }
  DEV void add_product(float (&a)[8][NT]) const {
#pragma unroll
    for (int j = 0; j < NT; j++) {
      a[0][j] += v.x * x[j]; a[1][j] += v.y * x[j]; a[2][j] += v.z * x[j]; a[3][j] += v.w * x[j];
      a[4][j] += w.x * x[j]; a[5][j] += w.y * x[j]; a[6][j] += w.z * x[j]; a[7][j] += w.w * x[j];
    }
  }
};
// One round of halving between warps that are HALF apart; the upper partner keeps channels N .. 2 N - 1, the other one 0 .. N - 1.
template <int N, int HALF, int NT, class T>
DEV int halve(T (&a)[8][NT]) {
  T(*sh)[4][NT][32] = (T(*)[4][NT][32])shm;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool upper = warp & HALF;
#pragma unroll
  for (int m = 0; m < N; m++)
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const T lo = a[m][j], hi = a[m + N][j];
      sh[warp][m][j][lane] = upper ? lo : hi;
      a[m][j] = upper ? hi : lo;
    }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < N; m++)
#pragma unroll
    for (int j = 0; j < NT; j++) a[m][j] += sh[warp ^ HALF][m][j][lane];
  if (HALF > 1) __syncthreads();
  return upper ? N : 0;
}
template <int P, int NT>
DEV void conv(const Conv& c) {
  constexpr int M = 8 / P;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 7;
  const int groups = c.C >> 5, per = (c.L + 8 * NT - 1) / (8 * NT);
  const int stretch = blockIdx.x % per, group = blockIdx.x / per % groups, batch = blockIdx.x / per / groups;
  const int t0 = stretch * 8 * NT + q, share = c.C / P, stride = PAD + c.L, steps = share * c.K;
  const float* w = c.w + ((size_t)(group * c.C + warp * share) * c.K) * 32 + (lane >> 3) * 8;
  const float* x = c.x + (size_t)(batch * c.C + warp * share) * stride + PAD - (c.K - 1) * c.d + t0;
  float a[8][NT];
#pragma unroll
  for (int m = 0; m < 8; m++)
#pragma unroll
    for (int j = 0; j < NT; j++) a[m][j] = 0.f;
  int k = 0;
  const int next_row = stride - (c.K - 1) * c.d;
  auto advance = [&] { w += 32; k++; const bool wrap = k == c.K; x += wrap ? next_row : c.d; k = wrap ? 0 : k; };
  Step<NT> s0, s1;                                                     // two in flight; the number of steps is even
  s0.load(w, x); advance();
  s1.load(w, x); advance();
  for (int s = 2;; s += 2) {
    s0.add_product(a);
    if (s >= steps) break;
    s0.load(w, x); advance();
    s1.add_product(a);
    s1.load(w, x); advance();
  }
  s1.add_product(a);

  int o = group * 32 + (lane >> 3) * 8;
  if (P >= 8) o += halve<4, (P >= 8 ? P / 2 : 1), NT>(a);
  if (P >= 4) o += halve<(P >= 8 ? 2 : 4), (P >= 4 ? 2 : 1), NT>(a);
  o += halve<M, 1, NT>(a);
#pragma unroll
  for (int m = 0; m < M; m++) {
    const size_t row = (size_t)batch * c.C + o + m;
    const float bias = c.bias[o + m], alpha = c.y ? c.alpha[o + m] : 1.f, inv = 1.f / (alpha + 1e-9f);
    float* y = c.y + row * stride + PAD;
    if (c.y && stretch == 0) for (int i = q - PAD; i < 0; i += 8) y[i] = 0.f;
    float r[NT];
#pragma unroll
    for (int j = 0; j < NT; j++) r[j] = c.res && t0 + 8 * j < c.L ? c.res[row * c.L + t0 + 8 * j] : 0.f;
#pragma unroll
    for (int j = 0; j < NT; j++) {
      const int t = t0 + 8 * j;
      if (t >= c.L) break;
      const float v = a[m][j] + bias + r[j];
      if (c.res) c.out[row * c.L + t] = v;
      if (c.y) { const float s = sinf(v * alpha); y[t] = v + inv * (s * s); }
    }
  }
}
#define CONV(C, P, NT) extern "C" __global__ void hift_conv_##C##_##NT(Conv c) { conv<P, NT>(c); }
CONV(256, 8, 8) CONV(256, 8, 10) CONV(256, 8, 12)
CONV(128, 4, 12)
CONV(64, 2, 12)

// ---- f0 predictor --------------------------------------------------------------------------------------------------------------------------
// y = elu(bias + conv(x)) with the accuracy of fp64, which this GPU computes at 1/64 of the speed of fp32: numbers are stored as unevaluated
// sums of two floats, and a multiply-add recovers what the addition before it lost (Ogita, Rump, Oishi: Accurate sum and dot product, 2005).
// x and y: [2][batch][channels][8 + T + 8]; w: [2][512 / 32][channels][K][32]; the first tap reads the frame at t + first.
// A block computes 32 channels x 32 frames; its 8 warps share the input channels.
extern "C" __global__ void hift_f0_conv(const float* x, const float* w, const double* bias, float* y, int C, int K, int first, int T, int rows, int weights) {
  constexpr int NT = 4;
  constexpr float BIG = 6144.f;                                        // keeps `hi` far larger than a product, for which `hi - s` below is exact; near
                                                                       // -BIG, which loud speech passes, a few bits of the correction are lost
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, q = lane & 7, stride = 8 + T + 8;
  const int per = (T + 8 * NT - 1) / (8 * NT), stretch = blockIdx.x % per, group = blockIdx.x / per % 16, batch = blockIdx.x / per / 16;
  const int t0 = stretch * 8 * NT + q, share = C / 8;
  float hi[8][NT], lo[8][NT];
#pragma unroll
  for (int m = 0; m < 8; m++)
#pragma unroll
    for (int j = 0; j < NT; j++) { hi[m][j] = BIG; lo[m][j] = 0.f; }
  for (int c = warp * share; c < (warp + 1) * share; c++)
    for (int k = 0; k < K; k++) {
      const float* px = x + (size_t)(batch * C + c) * stride + 8 + first + k + t0;
      const float4* pw = (const float4*)(w + ((size_t)(group * C + c) * K + k) * 32 + (lane >> 3) * 8);
      const float4 h[2] = {pw[0], pw[1]}, l[2] = {((const float4*)((const float*)pw + weights))[0], ((const float4*)((const float*)pw + weights))[1]};
#pragma unroll
      for (int j = 0; j < NT; j++) {
        const float xh = px[8 * j], xl = px[8 * j + (size_t)rows * stride];
#pragma unroll
        for (int m = 0; m < 8; m++) {
          const float wh = (&h[m >> 2].x)[m & 3], wl = (&l[m >> 2].x)[m & 3];
          const float s = fmaf(wh, xh, hi[m][j]);
          lo[m][j] += fmaf(wh, xh, hi[m][j] - s);
          lo[m][j] = fmaf(wl, xh, fmaf(wh, xl, lo[m][j]));
          hi[m][j] = s;
        }
      }
    }
  double a[8][NT];
#pragma unroll
  for (int m = 0; m < 8; m++)
#pragma unroll
    for (int j = 0; j < NT; j++) a[m][j] = (double)(hi[m][j] - BIG) + lo[m][j];
  int o = group * 32 + (lane >> 3) * 8;
  o += halve<4, 4, NT>(a);
  o += halve<2, 2, NT>(a);
  o += halve<1, 1, NT>(a);
  float* py = y + (size_t)(batch * 512 + o) * stride + 8;
  const size_t plane = (size_t)(rows / C) * 512 * stride;
  if (stretch == 0) py[q - 8] = py[q - 8 + plane] = 0.f;
#pragma unroll
  for (int j = 0; j < NT; j++) {
    const int t = t0 + 8 * j;
    if (t >= T) break;
    const double v = a[0][j] + bias[o], e = v > 0. ? v : expm1(v);
    py[t] = (float)e;
    py[t + plane] = (float)(e - (float)e);
  }
}
