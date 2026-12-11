// Fused "decode + dot" kernels for the routed experts of one MoE layer, one token.
//
// Weights stay in their IQ blocks in VRAM and are decoded in registers as they are multiplied: nothing is written
// back, so the memory traffic of a matrix-vector product is exactly the compressed size of the matrix.
// One warp owns one output row. For gate/up, a row is 8 super-blocks of 256 weights; for down, 2.

#include <cuda_fp16.h>
#include <stdint.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#define ggml_cuda_cast static_cast
#include "iq_decode.cuh"   // ggml's super-block decoders, extracted by tools/extract_decoders.sh

#define EXPERTS 8

// dot(row of an IQ matrix, x): every lane decodes 8 of each super-block's 256 weights.
template <void (*decode)(const void *, const int64_t, float *, const int)>
static __device__ __forceinline__ float row_dot(const uint8_t * row, const float * x, int cols, int lane) {
    float y[8];     // this lane's 8 values of the current super-block (see tools/extract_decoders.sh)
    float sum = 0.0f;
    const int off = 32 * (lane % 8) + 8 * (lane / 8);
    for (int sb = 0; sb < cols / 256; ++sb) {
        decode(row, sb, y, lane);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sum += y[j] * x[sb * 256 + off + j];
        }
    }
    return sum;
}

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, m);
    }
    return v;
}

// out[e * rows + r] = dot(W[e][r], x) for the gate or up matrices of the 8 routed experts.
template <void (*decode)(const void *, const int64_t, float *, const int)>
static __device__ void matvec_in(const uint64_t * weights, const float * __restrict__ x, float * __restrict__ out,
                                 int cols, int rows, size_t row_bytes) {
    const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (warp >= EXPERTS * rows) return;
    const uint8_t * row = (const uint8_t *) weights[warp / rows] + (size_t) (warp % rows) * row_bytes;
    const float v = warp_sum(row_dot<decode>(row, x, cols, threadIdx.x % 32));
    if (threadIdx.x % 32 == 0) out[warp] = v;
}

// out[r] = sum_e score[e] * dot(W_down[e][r], h[e]).
template <void (*decode)(const void *, const int64_t, float *, const int)>
static __device__ void matvec_down(const uint64_t * weights, const float * __restrict__ h, const float * __restrict__ score,
                                   float * __restrict__ out, int inner, int rows, size_t row_bytes) {
    const int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;
    float acc = 0.0f;
    #pragma unroll
    for (int e = 0; e < EXPERTS; ++e) {
        const uint8_t * row = (const uint8_t *) weights[e] + (size_t) r * row_bytes;
        acc += score[e] * row_dot<decode>(row, h + (size_t) e * inner, inner, threadIdx.x % 32);
    }
    const float v = warp_sum(acc);
    if (threadIdx.x % 32 == 0) out[r] = v;
}

#define KERNELS(name)                                                                                              \
    extern "C" __global__ void in_##name(const uint64_t * w, const float * x, float * out, int cols, int rows,    \
                                         size_t row_bytes) {                                                       \
        matvec_in<dequantize_##name<float>>(w, x, out, cols, rows, row_bytes);                                     \
    }                                                                                                              \
    extern "C" __global__ void down_##name(const uint64_t * w, const float * h, const float * s, float * out,     \
                                           int inner, int rows, size_t row_bytes) {                                \
        matvec_down<dequantize_##name<float>>(w, h, s, out, inner, rows, row_bytes);                               \
    }

KERNELS(iq3_s)
KERNELS(iq3_xxs)
KERNELS(iq2_s)
KERNELS(iq2_xs)
KERNELS(iq2_xxs)
KERNELS(iq1_m)

// h = silu(gate) * up
extern "C" __global__ void silu_mul(const float * g, const float * u, float * h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
}

#include "packed.cuh"
#include "dense.cuh"
#include "ops.cuh"
#include "repack.cuh"
#include "batch.cuh"

// ------------------------------------------------------------------------------------------------ hardware probes

extern "C" __global__ void probe_read(const float4 * src, float * sink, size_t n) {
    float4 acc = make_float4(0, 0, 0, 0);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = src[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x + acc.y + acc.z + acc.w == 1.2345f) sink[0] = 1.0f;
}

extern "C" __global__ void probe_fma(float * sink, int iterations) {
    float a = threadIdx.x * 1e-6f, b = 1.000001f, c = blockIdx.x * 1e-7f, d = 0.5f;
    for (int i = 0; i < iterations; ++i) {
        a = fmaf(a, b, 1e-7f); c = fmaf(c, b, 1e-7f); d = fmaf(d, b, 1e-7f); b = fmaf(b, 0.9999999f, 1e-7f);
    }
    if (a + b + c + d == 1.2345f) sink[0] = 1.0f;
}
