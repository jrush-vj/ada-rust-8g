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

static __device__ __forceinline__ unsigned pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const unsigned *) &h;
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
#include "raw.cuh"
#include "dense.cuh"
#include "ops.cuh"
#include "draft.cuh"
#include "dp4a.cuh"
#include "select.cuh"
#include "repack.cuh"
#include "batch.cuh"
#include "qsa.cuh"
#include "qsa_attn.cuh"
#include "kv.cuh"
#include "kv_pages.cuh"
#include "vision.cuh"
#include "hybrid.cuh"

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

// ------------------------------------------------------------------------------------------------ routing on the GPU
//
// The CPU no longer stops at every layer to choose experts. route_gpu picks them and fills a table per matrix (gate, up,
// down) of 8 entries each: packed words, packed scales (both 0 if the expert is not cached) and the address of its
// original blocks in page-locked host memory, which the GPU reads over PCIe when it is not cached.

#define PACKED_WORDS_BYTES (4096 * 128)

// xt: 3 matrices x [words 8 | scales 8 | raw 8]; raw_info: 120 bases then 120 sizes (per expert) per (layer, matrix).
// An uncached expert takes one of the layer's 8 spare slots (set aside by the CPU before the token): the table points at
// it from now on, `targets` tells the repacker where to put it, and `took` tells the CPU afterwards. With no spare left,
// it is computed from its staged original blocks.
extern "C" __global__ void route_gpu(const float * __restrict__ logits, int layer, uint64_t * __restrict__ table,
                                     const uint64_t * __restrict__ raw_info, uint64_t * __restrict__ xt, float * __restrict__ scores,
                                     int * __restrict__ ids_log, const uint64_t * __restrict__ spares, uint64_t * __restrict__ targets,
                                     int * __restrict__ took, int * __restrict__ missing) {
    __shared__ float l[256];
    __shared__ int sel[8];
    __shared__ float val[8];
    __shared__ int next_spare;
    const int t = threadIdx.x;
    const float v = logits[t];
    l[t] = v;
    if (t == 0) next_spare = 0;
    __syncthreads();
    // rank by (score descending, index ascending)
    int rank = 0;
    for (int j = 0; j < 256; ++j) rank += (l[j] > v) || (l[j] == v && j < t);
    if (rank < 8) {
        sel[rank] = t;
        val[rank] = v;
    }
    __syncthreads();
    if (t < 8) {
        const float top = val[0];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) sum += expf(val[k] - top);
        scores[t] = expf(val[t] - top) / sum;
        ids_log[layer * 8 + t] = sel[t];
    }
    if (t < 24) {
        const int m = t / 8, k = t % 8, e = sel[k], lm = layer * 3 + m;
        uint64_t p = table[(size_t) lm * 256 + e];
        uint64_t target = 0;
        if (!p) {
            const int j = atomicAdd(&next_spare, 1);
            if (j < 8 && spares[layer * 8 + j]) {
                p = target = spares[layer * 8 + j];
                table[(size_t) lm * 256 + e] = p;
                took[layer * 8 + j] = m * 256 + e;
            }
        }
        missing[t] = p == 0 || target != 0;
        targets[t] = target;
        xt[m * 24 + k] = p;
        xt[m * 24 + 8 + k] = p ? p + PACKED_WORDS_BYTES : 0;
        xt[m * 24 + 16 + k] = raw_info[lm] + (uint64_t) e * raw_info[120 + lm];
    }
    __syncthreads();
    if (t == 0) took[320 + layer] = min(next_spare, 8);
}

// h[e * 512 + r] = silu(gate_e[r] . x) * (up_e[r] . x), each expert from its packed slot or else its original blocks.
template <class Dec, void (*RAW)(const void *, const int64_t, float *, const int)>
static __device__ void gateup_mixed(const uint64_t * xt, int blk, const float * __restrict__ x, float * __restrict__ h) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float xs[2048];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    for (int i = threadIdx.x; i < 512; i += blockDim.x) ((float4 *) xs)[i] = ((const float4 *) x)[i];
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < EXPERTS * 512; row += stride) {
        const int e = row / 512, r = row % 512;
        float g, u;
        if (xt[e]) {
            g = packed_row<Dec>((const uint32_t *) xt[e] + (size_t) r * 8 * 32, (const float *) xt[8 + e] + (size_t) r * 8, xs, grid, 8, lane);
        } else {
            g = row_dot<RAW>((const uint8_t *) xt[16 + e] + (size_t) r * 8 * blk, xs, 2048, lane);
        }
        if (xt[24 + e]) {
            u = packed_row<Dec>((const uint32_t *) xt[24 + e] + (size_t) r * 8 * 32, (const float *) xt[32 + e] + (size_t) r * 8, xs, grid, 8, lane);
        } else {
            u = row_dot<RAW>((const uint8_t *) xt[40 + e] + (size_t) r * 8 * blk, xs, 2048, lane);
        }
        g = warp_sum(g);
        u = warp_sum(u);
        if (lane == 0) h[row] = g / (1.0f + expf(-g)) * u;
    }
}

// out[r] = sum_e score[e] * down_e[r] . h[e]; xt points at the down matrix's 24 entries.
template <class Dec, void (*RAW)(const void *, const int64_t, float *, const int)>
static __device__ void down_mixed(const uint64_t * xt, int blk, const float * __restrict__ h, const float * __restrict__ score,
                                  float * __restrict__ out) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float hs[EXPERTS * 512];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    for (int i = threadIdx.x; i < EXPERTS * 128; i += blockDim.x) ((float4 *) hs)[i] = ((const float4 *) h)[i];
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < 2048; r += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < EXPERTS; ++e) {
            const float d = xt[e] ? packed_row<Dec>((const uint32_t *) xt[e] + (size_t) r * 2 * 32, (const float *) xt[8 + e] + (size_t) r * 2, hs + e * 512, grid, 2, lane)
                                  : row_dot<RAW>((const uint8_t *) xt[16 + e] + (size_t) r * 2 * blk, hs + e * 512, 512, lane);
            acc += score[e] * d;
        }
        const float v = warp_sum(acc);
        if (lane == 0) out[r] = v;
    }
}

#define MIXED(name, Dec)                                                                                           \
    extern "C" __global__ void gu_mix_##name(const uint64_t * xt, int blk, const float * x, float * h) {        \
        gateup_mixed<Dec, dequantize_##name<float>>(xt, blk, x, h);                                                \
    }                                                                                                              \
    extern "C" __global__ void down_mix_##name(const uint64_t * xt, int blk, const float * h, const float * s, float * out) { \
        down_mixed<Dec, dequantize_##name<float>>(xt, blk, h, s, out);                                             \
    }

MIXED(iq3_s, Iq3<false>)
MIXED(iq3_xxs, Iq3<true>)
MIXED(iq2_xxs, Iq2<0>)
MIXED(iq2_xs, Iq2<1>)
MIXED(iq2_s, Iq2<2>)
MIXED(iq1_m, Iq1m)

// Copies the original blocks of every expert route_gpu found uncached from host memory into staging in VRAM, with
// wide contiguous reads (PCIe moves those efficiently), and points the table at the copy. Block b copies chunk b % chunks
// of entry b / chunks (24 entries: 3 matrices x 8); entries not missing return at once.
extern "C" __global__ void fetch_missing(uint64_t * xt, const uint64_t * __restrict__ raw_info, int layer, const int * __restrict__ ids,
                                         uint8_t * staging, int stage_bytes, int chunks, const int * __restrict__ missing) {
    const int entry = blockIdx.x / chunks, chunk = blockIdx.x % chunks, m = entry / 8, k = entry % 8;
    if (!missing[entry]) return;
    const uint64_t bytes = raw_info[120 + layer * 3 + m];
    const int4 * src = (const int4 *) (raw_info[layer * 3 + m] + (uint64_t) ids[layer * 8 + k] * bytes);
    int4 * dst = (int4 *) (staging + (size_t) entry * stage_bytes);
    const uint64_t per = (bytes / 16 + chunks - 1) / chunks;
    const uint64_t from = chunk * per, to = min(bytes / 16, from + per);
    for (uint64_t i = from + threadIdx.x; i < to; i += blockDim.x) dst[i] = src[i];
    if (chunk == 0 && threadIdx.x == 0) xt[m * 24 + 16 + k] = (uint64_t) dst;
}

// ------------------------------------------------------------------------------------------------ tensor-core experts
//
// Prompt processing, grouped by expert as `grouped` is, but each block decodes a 64-row strip of the expert's weights
// once into shared memory as FP16 and multiplies it against up to 64 tokens on the tensor cores (FP32 accumulation).
// Grid: x = job (an expert and up to 64 of its token pairs), y = 64-row tile. The inputs are rounded to FP16.

#include <mma.h>

#define TC_ROWS 64
#define TC_TOK 64
#define TC_K 64           // a quarter of a 256-wide slice at a time, so that three blocks fit on each SM
#define TC_LD (TC_K + 8)  // padded rows, against bank conflicts

template <class Dec, bool DOWN>
static __device__ __forceinline__ void tc_grouped(const uint64_t * words, const uint64_t * scales, const int * __restrict__ starts,
                                  const int * __restrict__ pairs, const float * __restrict__ x, float * __restrict__ out,
                                  const float * __restrict__ score, int cols, int rows) {
    using namespace nvcuda;
    if (starts[blockIdx.x + 1] <= starts[blockIdx.x]) return;          // an empty job (jobs grouped on the GPU)
    extern __shared__ __align__(16) unsigned char smem[];
    __half * A = (__half *) smem;                                      // TC_ROWS x TC_LD
    __half * B = A + TC_ROWS * TC_LD;                                  // TC_TOK x TC_LD
    float * C = (float *) smem;                                        // TC_ROWS x TC_TOK, over A and B at the end
    typename Dec::grid_t * grid = (typename Dec::grid_t *) (B + TC_TOK * TC_LD);
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);

    const int job = blockIdx.x, r0 = blockIdx.y * TC_ROWS, warp = threadIdx.x / 32;
    const int from = starts[job], n = min(TC_TOK, starts[job + 1] - from), nsb = cols / 256;
    const uint32_t * w = (const uint32_t *) words[job];
    const float * sc = (const float *) scales[job];
    __shared__ int pair[TC_TOK];
    if (threadIdx.x < TC_TOK) pair[threadIdx.x] = threadIdx.x < n ? pairs[from + threadIdx.x] : -1;

    // 8 warps share a 64 x 64 output: warp w owns rows 16 * (w / 2), tokens 32 * (w % 2) .. +32 (two 16 x 16 tiles)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);
    const int wr = 16 * (warp / 2), wt = 32 * (warp % 2);

    for (int ks = 0; ks < cols / TC_K; ++ks) {
        const int sb = ks / (256 / TC_K), part = ks % (256 / TC_K);
        __syncthreads();
        // weights: 64 rows x TC_K / 8 words (8 weights each) of this piece
        for (int i = threadIdx.x; i < TC_ROWS * (TC_K / 8); i += blockDim.x) {
            const int row = i / (TC_K / 8), lw = i % (TC_K / 8), r = r0 + row;
            float v[8];
            const float s = ExpertRead<Dec>::load(w, sc, r*nsb + sb, part*(TC_K/8) + lw, grid, v);
            __half2 * a = (__half2 *) (A + row * TC_LD + lw * 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) a[j] = __floats2half2_rn(v[2 * j] * s, v[2 * j + 1] * s);
        }
        // inputs: up to 64 tokens (pairs) x TC_K, zero past n
        for (int i = threadIdx.x; i < TC_TOK * (TC_K / 4); i += blockDim.x) {
            const int t = i / (TC_K / 4), q = i % (TC_K / 4), p = pair[t];
            float4 v = make_float4(0, 0, 0, 0);
            if (p >= 0) v = ((const float4 *) (x + (size_t) (DOWN ? p : p / 8) * cols + ks * TC_K))[q];
            __half2 * b = (__half2 *) (B + t * TC_LD + q * 4);
            b[0] = __floats2half2_rn(v.x, v.y);
            b[1] = __floats2half2_rn(v.z, v.w);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TC_K; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::load_matrix_sync(a, A + wr * TC_LD + k, TC_LD);
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, B + (wt + 16 * f) * TC_LD + k, TC_LD);
                wmma::mma_sync(acc[f], a, b, acc[f]);
            }
        }
    }
    __syncthreads();
    // C[row][token] (over A and B), then out[pair * rows + r]
    wmma::store_matrix_sync(C + wr * TC_TOK + wt, acc[0], TC_TOK, wmma::mem_row_major);
    wmma::store_matrix_sync(C + wr * TC_TOK + wt + 16, acc[1], TC_TOK, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < TC_ROWS * n; i += blockDim.x) {
        const int t = i / TC_ROWS, row = i % TC_ROWS, p = pair[t];
        const float v = C[row * TC_TOK + t];
        out[(size_t) p * rows + r0 + row] = DOWN ? v * score[p] : v;
    }
}

#define TC_KERNELS(name, Dec)                                                                                      \
    extern "C" __global__ void __launch_bounds__(256, 3) tc_in_##name(const uint64_t * w, const uint64_t * sc, const int * starts, const int * pairs, \
                                            const float * x, float * out) {                                         \
        tc_grouped<Dec, false>(w, sc, starts, pairs, x, out, nullptr, 2048, 512);                                  \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, 3) tc_down_##name(const uint64_t * w, const uint64_t * sc, const int * starts, const int * pairs, \
                                              const float * h, float * out, const float * score) {                 \
        tc_grouped<Dec, true>(w, sc, starts, pairs, h, out, score, 512, 2048);                                     \
    }

TC_KERNELS(iq3_s, Iq3<false>)
TC_KERNELS(iq3_xxs, Iq3<true>)
TC_KERNELS(iq2_xxs, Iq2<0>)
TC_KERNELS(iq2_xs, Iq2<1>)
TC_KERNELS(iq2_s, Iq2<2>)
TC_KERNELS(iq1_m, Iq1m)
TC_KERNELS(iq4_xs, NativeExpert<23>)
TC_KERNELS(q4_k, NativeExpert<12>)
TC_KERNELS(q5_k, NativeExpert<13>)
TC_KERNELS(q6_k, NativeExpert<14>)


// ------------------------------------------------------------------------------------------------ tensor-core experts, v2
//
// As tc_grouped, pipelined: inputs arrive in FP16 (converted once per layer), and while one 32-wide slice is decoded and
// multiplied the next slice's packed weights, scales and inputs are already being copied into shared memory (cp.async).
// Gate and up share one kernel (same inputs) and write silu(gate) * up in FP16, which the down kernel reads directly.
// Grid: x = job, y = 64-row tile; 256 threads.

#define T2_K 32
#define T2_LD (T2_K + 8)

__device__ __forceinline__ void t2_cp16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(gmem));
}
__device__ __forceinline__ void t2_cp4(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(a), "l"(gmem));
}

template <class Dec, int NMAT, bool DOWN, int TOK, int ROWS>
static __device__ __forceinline__ void tc2_grouped(const uint64_t * w0, const uint64_t * s0, const uint64_t * w1, const uint64_t * s1,
                                                   const int * __restrict__ starts, const int * __restrict__ pairs,
                                                   const __half * __restrict__ x, void * out, const float * __restrict__ score,
                                                   int cols, int rows) {
    using namespace nvcuda;
    constexpr int TPW = TOK / 2;                                       // tokens per warp
    constexpr int NF = TPW / 16;                                       // 16-token tiles per warp
    constexpr int RPW = ROWS / 4;                                      // rows per warp
    constexpr int RF = RPW / 16;                                       // 16-row tiles per warp
    if (starts[blockIdx.x + 1] <= starts[blockIdx.x]) return;
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t * raw = (uint32_t *) smem;                                // [2][NMAT][ROWS][4]
    float * scl = (float *) (raw + 2 * NMAT * ROWS * 4);               // [2][NMAT][ROWS]
    __half * A = (__half *) (scl + 2 * NMAT * ROWS);                   // [NMAT][ROWS][T2_LD]
    __half * B = A + NMAT * ROWS * T2_LD;                              // [2][TOK][T2_LD]
    typename Dec::grid_t * grid = (typename Dec::grid_t *) (B + 2 * TOK * T2_LD);
    float * C = (float *) A;                                           // [TOK tokens][ROWS rows], at the end
    __shared__ int pair[TOK];
    const int tid = threadIdx.x, job = blockIdx.x, r0 = blockIdx.y * ROWS, warp = tid / 32;
    const int from = starts[job], n = min(TOK, starts[job + 1] - from), nsb = cols / 256, nk = cols / T2_K;
    for (int i = tid; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    if (tid < TOK) pair[tid] = pairs[from + min(tid, n - 1)];
    const uint32_t * wm[2] = {(const uint32_t *) w0[job], NMAT == 2 ? (const uint32_t *) w1[job] : nullptr};
    const float * sm[2] = {(const float *) s0[job], NMAT == 2 ? (const float *) s1[job] : nullptr};
    __syncthreads();

    auto issue = [&](int ks) {
        const int st = ks % 2, sb = (ks * T2_K) / 256, part = ((ks * T2_K) % 256) / 8;   // part: first word of the slice
        for (int i = tid; i < NMAT * 2 * ROWS + TOK * 4; i += blockDim.x) {
            if (i < NMAT * ROWS) {
                const int m = i / ROWS, row = i % ROWS;
                t2_cp16(raw + ((st * NMAT + m) * ROWS + row) * 4, wm[m] + ((size_t) (r0 + row) * nsb + sb) * 32 + part);
            } else if (i < NMAT * 2 * ROWS) {
                const int k = i - NMAT * ROWS, m = k / ROWS, row = k % ROWS;
                t2_cp4(scl + (st * NMAT + m) * ROWS + row, sm[m] + (size_t) (r0 + row) * nsb + sb);
            } else {
                const int k = i - NMAT * 2 * ROWS, t = k / 4, q = k % 4, p = pair[t];
                t2_cp16(B + (st * TOK + t) * T2_LD + q * 8, x + (size_t) (DOWN ? p : p / 8) * cols + ks * T2_K + q * 8);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NMAT][RF][NF];
    #pragma unroll
    for (int m = 0; m < NMAT; ++m)
        #pragma unroll
        for (int r = 0; r < RF; ++r)
            #pragma unroll
            for (int f = 0; f < NF; ++f) wmma::fill_fragment(acc[m][r][f], 0.0f);
    const int wr = RPW * (warp / 2), wt = TPW * (warp % 2);

    issue(0);
    for (int ks = 0; ks < nk; ++ks) {
        const int st = ks % 2;
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (ks + 1 < nk) issue(ks + 1);
        // decode: NMAT x ROWS rows x 4 words
        for (int i = tid; i < NMAT * ROWS * 4; i += blockDim.x) {
            const int m = i / (ROWS * 4), row = (i / 4) % ROWS, lw = i % 4;
            float v[8];
            Dec::decode(raw[((st * NMAT + m) * ROWS + row) * 4 + lw], grid, v);
            const float sc = scl[(st * NMAT + m) * ROWS + row];
            uint4 o;
            o.x = pack_half2(v[0] * sc, v[1] * sc); o.y = pack_half2(v[2] * sc, v[3] * sc);
            o.z = pack_half2(v[4] * sc, v[5] * sc); o.w = pack_half2(v[6] * sc, v[7] * sc);
            *(uint4 *) (A + (m * ROWS + row) * T2_LD + lw * 8) = o;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T2_K; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[NMAT][RF];
            #pragma unroll
            for (int m = 0; m < NMAT; ++m)
                #pragma unroll
                for (int r = 0; r < RF; ++r) wmma::load_matrix_sync(a[m][r], A + (m * ROWS + wr + 16 * r) * T2_LD + k, T2_LD);
            #pragma unroll
            for (int f = 0; f < NF; ++f) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, B + (st * TOK + wt + 16 * f) * T2_LD + k, T2_LD);
                #pragma unroll
                for (int m = 0; m < NMAT; ++m)
                    #pragma unroll
                    for (int r = 0; r < RF; ++r) wmma::mma_sync(acc[m][r][f], a[m][r], b, acc[m][r][f]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < RF; ++r)
        #pragma unroll
        for (int f = 0; f < NF; ++f) {
            if (NMAT == 2) {
                #pragma unroll
                for (int i = 0; i < acc[0][r][f].num_elements; ++i) {
                    const float g = acc[0][r][f].x[i];
                    acc[0][r][f].x[i] = g / (1.0f + __expf(-g)) * acc[NMAT - 1][r][f].x[i];
                }
            }
            // C[token][row]
            wmma::store_matrix_sync(C + (wt + 16 * f) * ROWS + wr + 16 * r, acc[0][r][f], ROWS, wmma::mem_col_major);
        }
    __syncthreads();
    for (int i = tid; i < ROWS * n; i += blockDim.x) {
        const int t = i / ROWS, row = i % ROWS, p = pair[t];
        const float v = C[t * ROWS + row];
        if (DOWN) ((float *) out)[(size_t) p * rows + r0 + row] = v * score[p];
        else ((__half *) out)[(size_t) p * rows + r0 + row] = __float2half(v);
    }
}

#define TC2_ONE(prefix, name, Dec, TOK, ROWS)                                                                    \
    extern "C" __global__ void __launch_bounds__(256) prefix##_gu_##name(const uint64_t * w0, const uint64_t * s0, const uint64_t * w1, \
            const uint64_t * s1, const int * starts, const int * pairs, const __half * x, __half * out) {          \
        tc2_grouped<Dec, 2, false, TOK, ROWS>(w0, s0, w1, s1, starts, pairs, x, out, nullptr, 2048, 512);         \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) prefix##_down_##name(const uint64_t * w0, const uint64_t * s0, \
            const int * starts, const int * pairs, const __half * h, float * out, const float * score) {           \
        tc2_grouped<Dec, 1, true, TOK, ROWS>(w0, s0, nullptr, nullptr, starts, pairs, h, out, score, 512, 2048);   \
    }
#define TC2_KERNELS(name, Dec) TC2_ONE(tc2, name, Dec, 64, 64) TC2_ONE(tc3, name, Dec, 128, 64) TC2_ONE(tc4, name, Dec, 64, 128)

TC2_KERNELS(iq3_s, Iq3<false>)
TC2_KERNELS(iq3_xxs, Iq3<true>)
TC2_KERNELS(iq2_xxs, Iq2<0>)
TC2_KERNELS(iq2_xs, Iq2<1>)
TC2_KERNELS(iq2_s, Iq2<2>)
TC2_KERNELS(iq1_m, Iq1m)

// ------------------------------------------------------------------------------------------------ tensor-core experts, native
//
// tc2_grouped for the experts of UD-IQ4_XS and UD-Q4_K_XL, which stay in their GGUF blocks (IQ4_XS, Q4_K, Q5_K, Q6_K:
// a scale, and a minimum for the K formats, every 32 weights; Q6_K blocks are 210 bytes, so not even word aligned).
// The same tall tiles, fused gate/up and FP16 inputs streamed with cp.async; only the weights differ: each 32-wide
// slice is decoded straight from the block (the GGUF decoders of ExpertRead<NativeExpert<F>>, which read the block's
// bytes through L1), with no staging of packed words.

// Decode a 32-weight GGUF sub-block, or one aligned half of it for the down projection.
// Adjacent lanes take consecutive halves so their quant loads can share cache lines.
template <int F, int CNT>
static __device__ __forceinline__ void decode32(const uint8_t * __restrict__ b, int sub, int lo, const int * grid, float * v) {
    static_assert(CNT == 16 || CNT == 32);
    auto f16 = [](const uint8_t * p) { return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short *>(p))); };
    if constexpr (F == 23) {                                           // IQ4_XS: d, scales_h, scales_l[4], qs[128]
        // byte j of the sub-block holds weight j (low nibble) and weight j + 16 (high nibble)
        const int hi = b[2] | (int(b[3]) << 8);
        const int ls = ((b[4 + sub / 2] >> (4 * (sub % 2))) & 15) | (((hi >> (2 * sub)) & 3) << 4);
        const float d = f16(b) * (ls - 32);
        const uint2 q0 = *reinterpret_cast<const uint2 *>(b + 8 + 16 * sub);
        const uint2 q1 = *reinterpret_cast<const uint2 *>(b + 16 + 16 * sub);
        const uint32_t w[4] = {q0.x, q0.y, q1.x, q1.y};
        #pragma unroll
        for (int l = 0; l < CNT; ++l) {
            const uint32_t byte = (w[(l % 16) / 4] >> (8 * (l % 4))) & 255;
            v[l] = d * grid[l + lo < 16 ? byte & 15 : byte >> 4];
        }
    } else if constexpr (F == 12 || F == 13) {                         // Q4_K / Q5_K: d, dmin, scales[12], (qh[32]), qs[128]
        const uint8_t * s = b + 4;
        const int sc = sub < 4 ? s[sub] & 63 : (s[sub + 4] & 15) | ((s[sub - 4] >> 6) << 4);
        const int mn = sub < 4 ? s[sub + 4] & 63 : (s[sub + 4] >> 4) | ((s[sub] >> 6) << 4);
        const float d = f16(b) * sc, m = f16(b + 2) * mn;
        const uint8_t * qs = b + (F == 13 ? 48 : 16) + 32 * (sub / 2);
        uint32_t w[CNT / 4], h[CNT / 4];
        #pragma unroll
        for (int k = 0; k < CNT / 16; ++k) {
            const uint4 a = *reinterpret_cast<const uint4 *>(qs + lo + 16 * k);
            w[4 * k] = a.x; w[4 * k + 1] = a.y; w[4 * k + 2] = a.z; w[4 * k + 3] = a.w;
            if constexpr (F == 13) {
                const uint4 c = *reinterpret_cast<const uint4 *>(b + 16 + lo + 16 * k);
                h[4 * k] = c.x; h[4 * k + 1] = c.y; h[4 * k + 2] = c.z; h[4 * k + 3] = c.w;
            }
        }
        #pragma unroll
        for (int l = 0; l < CNT; ++l) {
            int q = (((w[l / 4] >> (8 * (l % 4))) & 255) >> (4 * (sub % 2))) & 15;
            if constexpr (F == 13) q |= ((((h[l / 4] >> (8 * (l % 4))) & 255) >> sub) & 1) << 4;
            v[l] = d * q - m;
        }
    } else {                                                           // Q6_K: ql[128], qh[64], scales[16], d
        static_assert(F == 14);
        const int n = sub / 4, part = sub % 4;
        // A block is 210 bytes, so only 2-byte aligned: each run of CNT bytes is read as aligned 8-byte words and
        // shifted into place (12 loads for a whole sub-block instead of 34 two-byte ones). The words read past a run
        // stay inside the block (ql ends by byte 136 of it, qh by 200).
        auto load = [](const uint8_t * p, uint32_t (&out)[CNT / 4]) {
            constexpr int W = CNT / 8 + 1;
            const uint64_t * a = reinterpret_cast<const uint64_t *>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(7));
            const int r = 8 * int(reinterpret_cast<uintptr_t>(p) & 7);
            uint64_t w[W];
            #pragma unroll
            for (int i = 0; i < W; ++i) w[i] = a[i];
            #pragma unroll
            for (int j = 0; j < W - 1; ++j) {
                const uint64_t s = r ? (w[j] >> r) | (w[j + 1] << (64 - r)) : w[j];
                out[2 * j] = uint32_t(s);
                out[2 * j + 1] = uint32_t(s >> 32);
            }
        };
        uint32_t lw[CNT / 4], hw[CNT / 4];
        load(b + 64 * n + 32 * (part % 2) + lo, lw);
        load(b + 128 + 32 * n + lo, hw);
        const unsigned short s2 = *reinterpret_cast<const unsigned short *>(b + 192 + 8 * n + 2 * part);
        const float d = f16(b + 208), d0 = d * int8_t(s2 & 255), d1 = d * int8_t(s2 >> 8);
        #pragma unroll
        for (int l = 0; l < CNT; ++l) {
            const int lb = (lw[l / 4] >> (8 * (l % 4))) & 255, hb = (hw[l / 4] >> (8 * (l % 4))) & 255;
            const int nibble = part < 2 ? lb & 15 : lb >> 4;
            const int q = (nibble | (((hb >> (2 * part)) & 3) << 4)) - 32;
            v[l] = (l + lo < 16 ? d0 : d1) * q;
        }
    }
}

template <int F, int NMAT, bool DOWN, int TOK, int ROWS>
static __device__ __forceinline__ void tc2n_grouped(const uint64_t * w0, const uint64_t * w1, const int * __restrict__ starts,
                                                    const int * __restrict__ pairs, const __half * __restrict__ x, void * out,
                                                    const float * __restrict__ score, int cols, int rows) {
    using namespace nvcuda;
    using Read = ExpertRead<NativeExpert<F>>;
    constexpr int TPW = TOK / 2, NF = TPW / 16, RPW = ROWS / 4, RF = RPW / 16;
    if (starts[blockIdx.x + 1] <= starts[blockIdx.x]) return;
    extern __shared__ __align__(16) unsigned char smem[];
    __half * A = (__half *) smem;                                      // [NMAT][ROWS][T2_LD]
    __half * B = A + NMAT * ROWS * T2_LD;                              // [2][TOK][T2_LD]
    int * grid = (int *) (B + 2 * TOK * T2_LD);                        // the IQ4 levels
    float * C = (float *) A;                                           // [TOK][ROWS], at the end
    __shared__ int pair[TOK];
    const int tid = threadIdx.x, job = blockIdx.x, r0 = blockIdx.y * ROWS, warp = tid / 32;
    const int from = starts[job], n = min(TOK, starts[job + 1] - from), nsb = cols / 256, nk = cols / T2_K;
    for (int i = tid; i < NativeExpert<F>::GRID; i += blockDim.x) grid[i] = NativeExpert<F>::entry(i);
    if (tid < TOK) pair[tid] = pairs[from + min(tid, n - 1)];
    const uint32_t * wm[2] = {(const uint32_t *) w0[job], NMAT == 2 ? (const uint32_t *) w1[job] : nullptr};
    __syncthreads();

    auto issue = [&](int ks) {
        const int st = ks % 2;
        for (int i = tid; i < TOK * 4; i += blockDim.x) {
            const int t = i / 4, q = i % 4, p = pair[t];
            t2_cp16(B + (st * TOK + t) * T2_LD + q * 8, x + (size_t) (DOWN ? p : p / 8) * cols + ks * T2_K + q * 8);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NMAT][RF][NF];
    #pragma unroll
    for (int m = 0; m < NMAT; ++m)
        #pragma unroll
        for (int r = 0; r < RF; ++r)
            #pragma unroll
            for (int f = 0; f < NF; ++f) wmma::fill_fragment(acc[m][r][f], 0.0f);
    const int wr = RPW * (warp / 2), wt = TPW * (warp % 2);

    issue(0);
    for (int ks = 0; ks < nk; ++ks) {
        const int st = ks % 2, sb = (ks * T2_K) / 256;
        // A tall gate/up tile already uses all 256 threads. Down has half as many rows.
        constexpr int LANES = DOWN ? 2 : 1, CNT = T2_K / LANES;
        static_assert(NMAT * ROWS * LANES <= 256);
        const int idx = tid / LANES, lo = (tid % LANES) * CNT;
        // Decode into registers while the input tile is in flight. The first barrier protects
        // the previous iteration's readers of A, so only publish these weights after it.
        float v[CNT];
        if (idx < NMAT * ROWS) {
            const int m = idx / ROWS, row = idx % ROWS;
            const uint8_t * blk = reinterpret_cast<const uint8_t *>(wm[m]) + ((size_t) (r0 + row) * nsb + sb) * Read::BYTES;
            decode32<F, CNT>(blk, ks % (256 / T2_K), lo, grid, v);
        }
        asm volatile("cp.async.wait_group 0;\n" ::);
        __syncthreads();
        if (ks + 1 < nk) issue(ks + 1);
        if (idx < NMAT * ROWS) {
            uint4 * dst = (uint4 *) (A + idx * T2_LD + lo);
            #pragma unroll
            for (int q = 0; q < CNT / 8; ++q) {
                uint4 o;
                o.x = pack_half2(v[8 * q], v[8 * q + 1]); o.y = pack_half2(v[8 * q + 2], v[8 * q + 3]);
                o.z = pack_half2(v[8 * q + 4], v[8 * q + 5]); o.w = pack_half2(v[8 * q + 6], v[8 * q + 7]);
                dst[q] = o;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < T2_K; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[NMAT][RF];
            #pragma unroll
            for (int m = 0; m < NMAT; ++m)
                #pragma unroll
                for (int r = 0; r < RF; ++r) wmma::load_matrix_sync(a[m][r], A + (m * ROWS + wr + 16 * r) * T2_LD + k, T2_LD);
            #pragma unroll
            for (int f = 0; f < NF; ++f) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(b, B + (st * TOK + wt + 16 * f) * T2_LD + k, T2_LD);
                #pragma unroll
                for (int m = 0; m < NMAT; ++m)
                    #pragma unroll
                    for (int r = 0; r < RF; ++r) wmma::mma_sync(acc[m][r][f], a[m][r], b, acc[m][r][f]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < RF; ++r)
        #pragma unroll
        for (int f = 0; f < NF; ++f) {
            if (NMAT == 2) {
                #pragma unroll
                for (int i = 0; i < acc[0][r][f].num_elements; ++i) {
                    const float g = acc[0][r][f].x[i];
                    acc[0][r][f].x[i] = g / (1.0f + __expf(-g)) * acc[NMAT - 1][r][f].x[i];
                }
            }
            wmma::store_matrix_sync(C + (wt + 16 * f) * ROWS + wr + 16 * r, acc[0][r][f], ROWS, wmma::mem_col_major);
        }
    __syncthreads();
    for (int i = tid; i < ROWS * n; i += blockDim.x) {
        const int t = i / ROWS, row = i % ROWS, p = pair[t];
        const float v = C[t * ROWS + row];
        if (DOWN) ((float *) out)[(size_t) p * rows + r0 + row] = v * score[p];
        else ((__half *) out)[(size_t) p * rows + r0 + row] = __float2half(v);
    }
}

// The same signatures as the packed kernels (the scale tables are passed and unused), so the prompt path launches both.
#define TC2N_ONE(prefix, name, F, TOK, ROWS)                                                                     \
    extern "C" __global__ void __launch_bounds__(256) prefix##_gu_##name(const uint64_t * w0, const uint64_t * s0, const uint64_t * w1, \
            const uint64_t * s1, const int * starts, const int * pairs, const __half * x, __half * out) {          \
        tc2n_grouped<F, 2, false, TOK, ROWS>(w0, w1, starts, pairs, x, out, nullptr, 2048, 512);                   \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(256) prefix##_down_##name(const uint64_t * w0, const uint64_t * s0, \
            const int * starts, const int * pairs, const __half * h, float * out, const float * score) {           \
        tc2n_grouped<F, 1, true, TOK, ROWS>(w0, nullptr, starts, pairs, h, out, score, 512, 2048);                 \
    }
#define TC2N_KERNELS(name, F) TC2N_ONE(tc2, name, F, 64, 64) TC2N_ONE(tc3, name, F, 128, 64) TC2N_ONE(tc4, name, F, 64, 128)

TC2N_KERNELS(iq4_xs, 23)
TC2N_KERNELS(q4_k, 12)
TC2N_KERNELS(q5_k, 13)
TC2N_KERNELS(q6_k, 14)
