// Ground truth for the operand layouts the kernels rely on (tests/test_kernels.py).
#include "common.h"

// One tensor-core product on raw fragments: a [32][4] u32, b [32][2] u32, d [32][4] f32.
extern "C" __global__ void selftest_mma(const uint4* a, const uint2* b, float4* d) {
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  mma(v, a[threadIdx.x], b[threadIdx.x]);
  d[threadIdx.x] = v;
}
