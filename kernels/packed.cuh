#include "native_expert.cuh"
// The engine's own expert layout, made from IQ blocks at load time without loss.
//
// Per output row: one 32-bit word for every 8 weights, ordered so that the 32 lanes of a warp read the 32 words of a
// 256-weight super-block as one aligned 128-byte access, and one f32 scale per super-block.
// A word holds codebook indices, sign bits and the block's 4-bit scale. Codebooks sit in shared memory.

// out[e * rows + r] = dot(W[e][r], x)
template <class Dec>
static __device__ __forceinline__ float packed_row(const uint32_t * __restrict__ words, const float * __restrict__ scales,
                                                   const float * __restrict__ x, const typename Dec::grid_t * grid,
                                                   int superblocks, int lane) {
    const float * xl = x + 8 * lane;
    float sum = 0.0f;
    #pragma unroll 8
    for (int sb = 0; sb < superblocks; ++sb) {
        sum += ExpertRead<Dec>::dot(words, scales, sb, lane, grid, xl + 256 * sb);
    }
    return sum;
}

static __device__ __forceinline__ float flip(float v, uint32_t bit) {
    return __int_as_float(__float_as_int(v) ^ (int) (bit << 31));
}

// The four magnitudes packed in one codebook word, signed and multiplied into x.
static __device__ __forceinline__ float dot4(uint32_t m, uint32_t signs, const float * x) {
    const float4 u = *(const float4 *) x;
    return flip((float) (m & 255), signs & 1) * u.x + flip((float) ((m >> 8) & 255), (signs >> 1) & 1) * u.y
         + flip((float) ((m >> 16) & 255), (signs >> 2) & 1) * u.z + flip((float) (m >> 24), (signs >> 3) & 1) * u.w;
}

// IQ3: word = grid1 (9 bits) | grid2 (9) | signs (8) | scale (4); each grid entry gives four magnitudes.
template <bool XXS>
struct Iq3 {
    typedef uint32_t grid_t;
    static const int GRID = XXS ? 256 : 512;
    static __device__ __forceinline__ grid_t entry(int i) { return XXS ? iq3xxs_grid[i] : iq3s_grid[i]; }
    static __device__ __forceinline__ float dot(uint32_t w, const grid_t * grid, const float * x) {
        const float s = dot4(grid[w & 511], w >> 18, x) + dot4(grid[(w >> 9) & 511], w >> 22, x + 4);
        const uint32_t k = w >> 26;
        return s * (XXS ? (0.5f + k) * 0.5f : (float) (1 + 2 * k));
    }
    // The 8 weights of a word, scale included.
    static __device__ __forceinline__ void decode(uint32_t w, const grid_t * grid, float * v) {
        const uint32_t a = grid[w & 511], b = grid[(w >> 9) & 511], k = w >> 26;
        const float f = XXS ? (0.5f + k) * 0.5f : (float) (1 + 2 * k);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = flip(f * (float) ((a >> (8 * j)) & 255), (w >> (18 + j)) & 1);
            v[j + 4] = flip(f * (float) ((b >> (8 * j)) & 255), (w >> (22 + j)) & 1);
        }
    }
};

// IQ2: word = grid (10 bits) | signs (8) | scale (4); each grid entry gives eight magnitudes.
template <int TABLE>
struct Iq2 {
    typedef uint2 grid_t;
    static const int GRID = TABLE == 0 ? 256 : TABLE == 1 ? 512 : 1024;
    static __device__ __forceinline__ grid_t entry(int i) {
        const uint64_t v = TABLE == 0 ? iq2xxs_grid[i] : TABLE == 1 ? iq2xs_grid[i] : iq2s_grid[i];
        return make_uint2((uint32_t) v, (uint32_t) (v >> 32));
    }
    static __device__ __forceinline__ float dot(uint32_t w, const grid_t * grid, const float * x) {
        const uint2 g = grid[w & 1023];
        const float s = dot4(g.x, w >> 10, x) + dot4(g.y, w >> 14, x + 4);
        return s * ((0.5f + ((w >> 18) & 15)) * 0.25f);
    }
    static __device__ __forceinline__ void decode(uint32_t w, const grid_t * grid, float * v) {
        const uint2 g = grid[w & 1023];
        const float f = (0.5f + ((w >> 18) & 15)) * 0.25f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = flip(f * (float) ((g.x >> (8 * j)) & 255), (w >> (10 + j)) & 1);
            v[j + 4] = flip(f * (float) ((g.y >> (8 * j)) & 255), (w >> (14 + j)) & 1);
        }
    }
};

// IQ1_M: word = grid (11 bits) | shift sign (1) | scale (3); the entry holds eight signed 4-bit values.
struct Iq1m {
    typedef uint32_t grid_t;
    static const int GRID = 2048;
    static __device__ __forceinline__ grid_t entry(int i) { return iq1s_grid_gpu[i]; }
    static __device__ __forceinline__ float dot(uint32_t w, const grid_t * grid, const float * x) {
        const uint32_t g = grid[w & 2047];
        const uint32_t lo = g & 0x0f0f0f0fu, hi = (g >> 4) & 0x0f0f0f0fu;
        const float delta = (w & 2048) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            s += ((float) (int8_t) (lo >> (8 * j)) + delta) * x[j];
            s += ((float) (int8_t) (hi >> (8 * j)) + delta) * x[j + 4];
        }
        return s * (float) (2 * ((w >> 12) & 7) + 1);
    }
    static __device__ __forceinline__ void decode(uint32_t w, const grid_t * grid, float * v) {
        const uint32_t g = grid[w & 2047];
        const uint32_t lo = g & 0x0f0f0f0fu, hi = (g >> 4) & 0x0f0f0f0fu;
        const float delta = (w & 2048) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA, f = (float) (2 * ((w >> 12) & 7) + 1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = f * ((float) (int8_t) (lo >> (8 * j)) + delta);
            v[j + 4] = f * ((float) (int8_t) (hi >> (8 * j)) + delta);
        }
    }
};

#define EXPERTS 8

// Copies `n` floats into shared memory, cooperatively. Every row of a matrix multiplies the same input, so a block
// reads it once and its warps then stream the weights past it.
static __device__ __forceinline__ void share(float * dst, const float * __restrict__ src, int n) {
    for (int i = threadIdx.x; i < n / 4; i += blockDim.x) ((float4 *) dst)[i] = ((const float4 *) src)[i];
}

template <class Dec>
static __device__ void packed_in(const uint64_t * words, const uint64_t * scales, const float * __restrict__ x,
                                 float * __restrict__ out, int cols, int rows) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float xs[2048];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    share(xs, x, cols);
    __syncthreads();
    const int nsb = cols / 256, lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < EXPERTS * rows; row += stride) {
        const int e = row / rows, r = row % rows;
        const float v = warp_sum(packed_row<Dec>((const uint32_t *) words[e] + expert_offset<Dec>(r, nsb),
                                                 (const float *) scales[e] + (size_t) r * nsb, xs, grid, nsb, lane));
        if (lane == 0) out[row] = v;
    }
}

// Gate and up of the 8 experts in one pass: h[e * 512 + r] = silu(gate_e[r] . x) * (up_e[r] . x). Gate and up have the same
// type in every layer of this model; a warp does one row of both.
template <class Dec, bool Ordered = false>
static __device__ void packed_gateup(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw, const uint64_t * us,
                                     const float * __restrict__ x, float * __restrict__ h, int n = EXPERTS, unsigned order = 0) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float xs[2048];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    share(xs, x, 2048);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < n * 512; row += stride) {
        const int rank = row / 512, r = row % 512;
        const int e = Ordered ? int((order >> (rank * 3)) & 7u) : rank;
        const float g = warp_sum(packed_row<Dec>((const uint32_t *) gw[e] + expert_offset<Dec>(r, 8), (const float *) gs[e] + (size_t) r * 8, xs, grid, 8, lane));
        const float u = warp_sum(packed_row<Dec>((const uint32_t *) uw[e] + expert_offset<Dec>(r, 8), (const float *) us[e] + (size_t) r * 8, xs, grid, 8, lane));
        if (lane == 0) h[e * 512 + r] = g / (1.0f + expf(-g)) * u;
    }
}

// out[r] = sum_e score[e] * dot(W_down[e][r], h[e])
template <class Dec>
static __device__ void packed_down(const uint64_t * words, const uint64_t * scales, const float * __restrict__ h,
                                   const float * __restrict__ u, const float * __restrict__ score, float * __restrict__ out, int inner, int rows,
                                   int n = EXPERTS) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float hs[EXPERTS * 512];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    // With u, h holds the gate outputs and the input is silu(h) * u, formed here.
    if (u) {
        for (int i = threadIdx.x; i < EXPERTS * inner; i += blockDim.x) hs[i] = h[i] / (1.0f + expf(-h[i])) * u[i];
    } else {
        share(hs, h, n * inner);
    }
    __syncthreads();
    const int nsb = inner / 256, lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < EXPERTS; ++e) {
            if (e >= n) break;
            acc += score[e] * packed_row<Dec>((const uint32_t *) words[e] + expert_offset<Dec>(r, nsb),
                                              (const float *) scales[e] + (size_t) r * nsb, hs + e * inner, grid, nsb, lane);
        }
        const float v = warp_sum(acc);
        if (lane == 0) out[r] = v;
    }
}

// The down projection of n experts, each on its own: out[rank * rows + r] = score[m] * dot(W_down[m][r], h[m]), where
// rank is the expert's router rank (3 bits of `order` per entry m). Decoding computes the cached experts and the ones
// still being copied in separate launches; with every expert in its own row, the sum (combine_moe_parts, in rank order)
// is the same whichever were cached.
template <class Dec>
static __device__ void packed_down_parts(const uint64_t * words, const uint64_t * scales, const float * __restrict__ h,
                                         const float * __restrict__ u, const float * __restrict__ score, float * __restrict__ out,
                                         int inner, int rows, int n, unsigned order) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float hs[EXPERTS * 512];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    if (u) {
        for (int i = threadIdx.x; i < n * inner; i += blockDim.x) hs[i] = h[i] / (1.0f + expf(-h[i])) * u[i];
    } else {
        share(hs, h, n * inner);
    }
    __syncthreads();
    const int nsb = inner / 256, lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        // each lane's partial dot product per router rank (0 for ranks not in this launch)
        float a[EXPERTS];
        #pragma unroll
        for (int k = 0; k < EXPERTS; ++k) a[k] = 0.0f;
        #pragma unroll
        for (int m = 0; m < EXPERTS; ++m) {
            if (m >= n) break;
            const float p = packed_row<Dec>((const uint32_t *) words[m] + expert_offset<Dec>(r, nsb),
                                            (const float *) scales[m] + (size_t) r * nsb, hs + m * inner, grid, nsb, lane);
            const unsigned rk = (order >> (3 * m)) & 7u;
            #pragma unroll
            for (int k = 0; k < EXPERTS; ++k) {
                if (rk == (unsigned) k) a[k] = p;
            }
        }
        // All 8 ranks reduced across the warp at once (9 shuffles instead of 5 per expert): halves of the ranks move
        // to halves of the lanes (16, then 8, then 4 apart), and each group of 4 lanes adds up its one rank. Each rank's
        // tree is the same whichever experts are in this launch, so the sum does not depend on what was cached.
        float b[4], c[2];
        const bool lo16 = (lane & 16) == 0, lo8 = (lane & 8) == 0, lo4 = (lane & 4) == 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) b[j] = (lo16 ? a[j] : a[j + 4]) + __shfl_xor_sync(0xffffffff, lo16 ? a[j + 4] : a[j], 16);
        #pragma unroll
        for (int j = 0; j < 2; ++j) c[j] = (lo8 ? b[j] : b[j + 2]) + __shfl_xor_sync(0xffffffff, lo8 ? b[j + 2] : b[j], 8);
        float d = (lo4 ? c[0] : c[1]) + __shfl_xor_sync(0xffffffff, lo4 ? c[1] : c[0], 4);
        d += __shfl_xor_sync(0xffffffff, d, 2);
        d += __shfl_xor_sync(0xffffffff, d, 1);
        // lanes 4k .. 4k+3 now hold rank k = (lane >> 4) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1)
        const int k = lane >> 2;
        float s = 0.0f;
        bool here = false;
        #pragma unroll
        for (int m = 0; m < EXPERTS; ++m) {
            if (m < n && ((order >> (3 * m)) & 7u) == (unsigned) k) {
                here = true;
                s = score[m];
            }
        }
        if ((lane & 3) == 0 && here) out[k * rows + r] = s * d;
    }
}

// A block of tokens: the words/scales tables hold 8 entries per token.
template <class Dec>
static __device__ void packed_in_b(const uint64_t * words, const uint64_t * scales, const float * __restrict__ x,
                                   float * __restrict__ out, int count) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < count * EXPERTS * 512; w += stride) {
        const int t = w / (EXPERTS * 512), e = (w / 512) % EXPERTS, r = w % 512;
        const float v = warp_sum(packed_row<Dec>((const uint32_t *) words[t * EXPERTS + e] + expert_offset<Dec>(r, 8),
                                                 (const float *) scales[t * EXPERTS + e] + (size_t) r * 8,
                                                 x + (size_t) t * 2048, grid, 8, lane));
        if (lane == 0) out[w] = v;
    }
}

template <class Dec>
static __device__ void packed_down_b(const uint64_t * words, const uint64_t * scales, const float * __restrict__ h,
                                     const float * __restrict__ score, float * __restrict__ out, int count) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < count * 2048; w += stride) {
        const int t = w / 2048, r = w % 2048;
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < EXPERTS; ++e) {
            acc += score[t * EXPERTS + e] * packed_row<Dec>((const uint32_t *) words[t * EXPERTS + e] + expert_offset<Dec>(r, 2),
                                                            (const float *) scales[t * EXPERTS + e] + (size_t) r * 2,
                                                            h + ((size_t) t * EXPERTS + e) * 512, grid, 2, lane);
        }
        const float v = warp_sum(acc);
        if (lane == 0) out[w] = v;
    }
}

#define PACKED_KERNELS(name, Dec)                                                                                  \
    extern "C" __global__ void downp_##name(const uint64_t * w, const uint64_t * sc, const float * h, const float * u, \
            const float * s, float * out, int inner, int rows, int n, unsigned order) {                          \
        packed_down_parts<Dec>(w, sc, h, u, s, out, inner, rows, n, order);                                       \
    }                                                                                                             \
    extern "C" __global__ void ordered_##name(const uint64_t *gw, const uint64_t *gs, const uint64_t *uw,         \
            const uint64_t *us, const float *x, float *h, int n, unsigned order) {                               \
        packed_gateup<Dec, true>(gw, gs, uw, us, x, h, n, order);                                                 \
    }                                                                                                             \
    extern "C" __global__ void gu_##name(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw,           \
                                         const uint64_t * us, const float * x, float * h) {                       \
        packed_gateup<Dec>(gw, gs, uw, us, x, h);                                                                 \
    }                                                                                                             \
    extern "C" __global__ void inb_##name(const uint64_t * w, const uint64_t * sc, const float * x, float * out,  \
                                          int count) {                                                            \
        packed_in_b<Dec>(w, sc, x, out, count);                                                                   \
    }                                                                                                             \
    extern "C" __global__ void downb_##name(const uint64_t * w, const uint64_t * sc, const float * h,             \
                                            const float * s, float * out, int count) {                            \
        packed_down_b<Dec>(w, sc, h, s, out, count);                                                              \
    }                                                                                                             \
    extern "C" __global__ void in_##name(const uint64_t * w, const uint64_t * sc, const float * x, float * out,   \
                                         int cols, int rows) {                                                     \
        packed_in<Dec>(w, sc, x, out, cols, rows);                                                                 \
    }                                                                                                              \
    extern "C" __global__ void down_##name(const uint64_t * w, const uint64_t * sc, const float * h,              \
                                           const float * u, const float * s, float * out, int inner, int rows) {                    \
        packed_down<Dec>(w, sc, h, u, s, out, inner, rows);                                                           \
    }                                                                                                              \
    /* the same for the first n entries only */                                                                    \
    extern "C" __global__ void gun_##name(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw,          \
                                          const uint64_t * us, const float * x, float * h, int n) {               \
        packed_gateup<Dec>(gw, gs, uw, us, x, h, n);                                                              \
    }                                                                                                              \
    extern "C" __global__ void downn_##name(const uint64_t * w, const uint64_t * sc, const float * h,             \
                                            const float * u, const float * s, float * out, int inner, int rows, int n) { \
        packed_down<Dec>(w, sc, h, u, s, out, inner, rows, n);                                                     \
    }

PACKED_KERNELS(ada_iq3_s, Iq3<false>)
PACKED_KERNELS(ada_iq3_xxs, Iq3<true>)
PACKED_KERNELS(ada_iq2_xxs, Iq2<0>)
PACKED_KERNELS(ada_iq2_xs, Iq2<1>)
PACKED_KERNELS(ada_iq2_s, Iq2<2>)
PACKED_KERNELS(ada_iq1_m, Iq1m)

// ---------------------------------------------------------------------------------------- experts grouped by token

// Prompt processing: one block per expert (job), multiplying its matrix by every token routed to it, so the weights are
// read once per block of tokens instead of once per token. A pair is token * 8 + slot.
//   gate/up: x[t] = input of token t (2048), out[pair] (512 values)
//   down:    x = h[pair] (512), out[pair] (2048 values) scaled by score[pair]; `sum8` then adds a token's 8 slots.
#define GROUP_TILE 4

template <class Dec>
static __device__ void grouped(const uint64_t * words, const uint64_t * scales, const int * __restrict__ starts,
                               const int * __restrict__ pairs, const float * __restrict__ x, int by_pair,
                               float * __restrict__ out, const float * __restrict__ score, int cols, int rows) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float xs[GROUP_TILE * 2048];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    // Each job's rows are split over `tiles` blocks: block x is tile (x % tiles) of job (x / tiles).
    const int tiles = gridDim.y, job = blockIdx.x, tile = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32, nsb = cols / 256;
    const int per = rows / tiles, r0 = tile * per, r1 = r0 + per;
    const uint32_t * w = (const uint32_t *) words[job];
    const float * sc = (const float *) scales[job];
    for (int from = starts[job]; from < starts[job + 1]; from += GROUP_TILE) {
        const int n = min(GROUP_TILE, starts[job + 1] - from);
        __syncthreads();
        for (int i = threadIdx.x; i < n * cols / 4; i += blockDim.x) {
            const int k = i / (cols / 4), p = pairs[from + k];
            const float * src = x + (size_t) (by_pair ? p : p / 8) * cols;
            ((float4 *) xs)[i] = ((const float4 *) src)[i % (cols / 4)];
        }
        __syncthreads();
        for (int r = r0 + warp; r < r1; r += blockDim.x / 32) {
            float acc[GROUP_TILE] = {0, 0, 0, 0};
            for (int sb = 0; sb < nsb; ++sb) {
                float v[8];
                const float s = ExpertRead<Dec>::load(w, sc, r*nsb + sb, lane, grid, v);
                #pragma unroll
                for (int k = 0; k < GROUP_TILE; ++k) {
                    if (k < n) {
                        const float4 * x4 = (const float4 *) (xs + k * cols + 256 * sb + 8 * lane);
                        const float4 a = x4[0], b = x4[1];
                        acc[k] += s * (v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w);
                    }
                }
            }
            #pragma unroll
            for (int k = 0; k < GROUP_TILE; ++k) {
                const float v = warp_sum(acc[k]);
                if (k < n && lane == 0) {
                    const int p = pairs[from + k];
                    out[(size_t) p * rows + r] = score ? v * score[p] : v;
                }
            }
        }
    }
}

#define GROUPED(name, Dec)                                                                                         \
    extern "C" __global__ void grp_##name(const uint64_t * w, const uint64_t * sc, const int * starts, const int * pairs, \
                                          const float * x, int by_pair, float * out, const float * score, int cols, int rows) { \
        grouped<Dec>(w, sc, starts, pairs, x, by_pair, out, score, cols, rows);                                    \
    }

GROUPED(iq3_s, Iq3<false>)
GROUPED(iq3_xxs, Iq3<true>)
GROUPED(iq2_xxs, Iq2<0>)
GROUPED(iq2_xs, Iq2<1>)
GROUPED(iq2_s, Iq2<2>)
GROUPED(iq1_m, Iq1m)

// out[t] = sum of the 8 slots of token t
extern "C" __global__ void sum8(const float * __restrict__ parts, float * __restrict__ out, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * 2048; i += gridDim.x * blockDim.x) {
        const int t = i / 2048, r = i % 2048;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += parts[((size_t) t * 8 + k) * 2048 + r];
        out[i] = s;
    }
}

// ------------------------------------------------------------------------------------------------ a few tokens (MTP checks)
// The union of up to 4 tokens' experts, each read once: entry e's weight for token t is wt[e * 4 + t] (0: not chosen).
#define FEW 4

template <class Dec>
static __device__ __forceinline__ void packed_row4(const uint32_t * __restrict__ words, const float * __restrict__ scales,
                                                   const float * x, int xstride, int nt, const typename Dec::grid_t * grid,
                                                   int superblocks, int lane, float * out) {
    #pragma unroll
    for (int t = 0; t < FEW; ++t) out[t] = 0.0f;
    #pragma unroll 2
    for (int sb = 0; sb < superblocks; ++sb) {
        // packed: this lane's word and the super-block's scale; native GGUF blocks: decoded and scaled (sc = 1)
        float v[8];
        const float sc = ExpertRead<Dec>::load(words, scales, sb, lane, grid, v);
        #pragma unroll
        for (int t = 0; t < FEW; ++t) {
            if (t < nt) {
                const float * a = x + (size_t) t * xstride + 256 * sb + 8 * lane;
                const float4 a0 = *(const float4 *) a, a1 = *(const float4 *) (a + 4);
                out[t] += sc * (v[0] * a0.x + v[1] * a0.y + v[2] * a0.z + v[3] * a0.w + v[4] * a1.x + v[5] * a1.y + v[6] * a1.z + v[7] * a1.w);
            }
        }
    }
}

// h[(e * 4 + t) * 512 + r] = silu(gate_e[r] . x_t) * (up_e[r] . x_t) for the n entries and nt tokens (x: nt x 2048).
template <class Dec, int Capacity = FEW>
static __device__ __forceinline__ void packed_gateup4(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw, const uint64_t * us,
                                      const float * __restrict__ x, float * __restrict__ h, int n, int nt,
                                      const uint64_t *order) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float xs[Capacity * 2048];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    share(xs, x, nt * 2048);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < n * 512; row += stride) {
        const int e = order ? (int)order[row / 512] : row / 512, r = row % 512;
        float g[FEW], u[FEW];
        packed_row4<Dec>((const uint32_t *) gw[e] + expert_offset<Dec>(r, 8), (const float *) gs[e] + (size_t) r * 8, xs, 2048, nt, grid, 8, lane, g);
        packed_row4<Dec>((const uint32_t *) uw[e] + expert_offset<Dec>(r, 8), (const float *) us[e] + (size_t) r * 8, xs, 2048, nt, grid, 8, lane, u);
        #pragma unroll
        for (int t = 0; t < FEW; ++t) {
            if (t < nt) {
                const float gt = warp_sum(g[t]), ut = warp_sum(u[t]);
                if (lane == 0) h[(size_t) (e * FEW + t) * 512 + r] = gt / (1.0f + expf(-gt)) * ut;
            }
        }
    }
}

// out[t * 2048 + r] = sum_e wt[e * 4 + t] * dot(W_down[e][r], h[e][t])
template <class Dec>
static __device__ __forceinline__ void packed_down4(const uint64_t * words, const uint64_t * scales, const float * __restrict__ h,
                                    const float * __restrict__ wt, float * __restrict__ out, int n, int nt) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < 2048; r += stride) {
        float acc[FEW] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int e = 0; e < n; ++e) {
            float d[FEW];
            packed_row4<Dec>((const uint32_t *) words[e] + expert_offset<Dec>(r, 2), (const float *) scales[e] + (size_t) r * 2,
                             h + (size_t) (e * FEW) * 512, 512, nt, grid, 2, lane, d);
            #pragma unroll
            for (int t = 0; t < FEW; ++t) acc[t] += wt[e * FEW + t] * d[t];
        }
        #pragma unroll
        for (int t = 0; t < FEW; ++t) {
            if (t < nt) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) out[(size_t) t * 2048 + r] = v;
            }
        }
    }
}

// ---- register-blocked union kernels for exactly NT tokens (2-4): a warp takes RB rows (gate and up of each), and the
// tokens' inputs for its lane are read once per super-block for all of them (the 4-wide kernels above read them once
// per matrix row, and shared memory, not the weights, set their pace). Each output sums in the same order as
// packed_gateup4 / packed_down4, so the results are bit-identical to them.
template <class Dec, int NT, int RB>
static __device__ __forceinline__ void union_gateup(const uint64_t * gw, const uint64_t * uw, const float * __restrict__ x,
                                                    float * __restrict__ h, int n, const uint64_t * order) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    __shared__ __align__(16) float xs[NT * 2048];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    share(xs, x, NT * 2048);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; unit < n * (512 / RB); unit += stride) {
        const int row0 = unit * RB, e = order ? (int) order[row0 / 512] : row0 / 512, r0 = row0 % 512;
        const uint32_t * gb = (const uint32_t *) gw[e];
        const uint32_t * ub = (const uint32_t *) uw[e];
        float g[RB][NT], u[RB][NT];
        #pragma unroll
        for (int rr = 0; rr < RB; ++rr)
            #pragma unroll
            for (int t = 0; t < NT; ++t) { g[rr][t] = 0.0f; u[rr][t] = 0.0f; }
        #pragma unroll 2
        for (int sb = 0; sb < 8; ++sb) {
            float4 a0[NT], a1[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float * a = xs + t * 2048 + 256 * sb + 8 * lane;
                a0[t] = *(const float4 *) a;
                a1[t] = *(const float4 *) (a + 4);
            }
            #pragma unroll
            for (int rr = 0; rr < RB; ++rr) {
                float v[8];
                float sc = ExpertRead<Dec>::load(gb + expert_offset<Dec>(r0 + rr, 8), (const float *) nullptr + 0, sb, lane, grid, v);
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                    g[rr][t] += sc * (v[0] * a0[t].x + v[1] * a0[t].y + v[2] * a0[t].z + v[3] * a0[t].w + v[4] * a1[t].x + v[5] * a1[t].y + v[6] * a1[t].z + v[7] * a1[t].w);
                sc = ExpertRead<Dec>::load(ub + expert_offset<Dec>(r0 + rr, 8), (const float *) nullptr + 0, sb, lane, grid, v);
                #pragma unroll
                for (int t = 0; t < NT; ++t)
                    u[rr][t] += sc * (v[0] * a0[t].x + v[1] * a0[t].y + v[2] * a0[t].z + v[3] * a0[t].w + v[4] * a1[t].x + v[5] * a1[t].y + v[6] * a1[t].z + v[7] * a1[t].w);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < RB; ++rr)
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float gt = warp_sum(g[rr][t]), ut = warp_sum(u[rr][t]);
                if (lane == 0) h[(size_t) (e * FEW + t) * 512 + r0 + rr] = gt / (1.0f + expf(-gt)) * ut;
            }
    }
}

template <class Dec, int NT, int RB>
static __device__ __forceinline__ void union_down(const uint64_t * words, const float * __restrict__ h,
                                                  const float * __restrict__ wt, float * __restrict__ out, int n) {
    __shared__ typename Dec::grid_t grid[Dec::GRID];
    for (int i = threadIdx.x; i < Dec::GRID; i += blockDim.x) grid[i] = Dec::entry(i);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; unit < 2048 / RB; unit += stride) {
        const int r0 = unit * RB;
        float acc[RB][NT];
        #pragma unroll
        for (int rr = 0; rr < RB; ++rr)
            #pragma unroll
            for (int t = 0; t < NT; ++t) acc[rr][t] = 0.0f;
        for (int e = 0; e < n; ++e) {
            const uint32_t * wb = (const uint32_t *) words[e];
            float d[RB][NT];
            #pragma unroll
            for (int rr = 0; rr < RB; ++rr)
                #pragma unroll
                for (int t = 0; t < NT; ++t) d[rr][t] = 0.0f;
            #pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                float4 a0[NT], a1[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float * a = h + (size_t) (e * FEW + t) * 512 + 256 * sb + 8 * lane;
                    a0[t] = __ldg((const float4 *) a);
                    a1[t] = __ldg((const float4 *) (a + 4));
                }
                #pragma unroll
                for (int rr = 0; rr < RB; ++rr) {
                    float v[8];
                    const float sc = ExpertRead<Dec>::load(wb + expert_offset<Dec>(r0 + rr, 2), (const float *) nullptr + 0, sb, lane, grid, v);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t)
                        d[rr][t] += sc * (v[0] * a0[t].x + v[1] * a0[t].y + v[2] * a0[t].z + v[3] * a0[t].w + v[4] * a1[t].x + v[5] * a1[t].y + v[6] * a1[t].z + v[7] * a1[t].w);
                }
            }
            #pragma unroll
            for (int rr = 0; rr < RB; ++rr)
                #pragma unroll
                for (int t = 0; t < NT; ++t) acc[rr][t] += wt[e * FEW + t] * d[rr][t];
        }
        #pragma unroll
        for (int rr = 0; rr < RB; ++rr)
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = warp_sum(acc[rr][t]);
                if (lane == 0) out[(size_t) t * 2048 + r0 + rr] = v;
            }
    }
}

// Eliminate unused dot products and reserve only the shared input rows
// the check needs. All shapes retain the same four-wide hidden layout.
#define FIXED_UNION(N, name, Dec)                                                                                    \
    extern "C" __global__ void guf##N##_##name(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw,          \
                                          const uint64_t * us, const float * x, float * h, int n, int nt,        \
                                          const uint64_t *order) {                                               \
        packed_gateup4<Dec, N>(gw, gs, uw, us, x, h, n, N, order);                                                         \
    }                                                                                                             \
    extern "C" __global__ void downf##N##_##name(const uint64_t * w, const uint64_t * sc, const float * h,            \
                                            const float * wt, float * out, int n, int nt) {                       \
        packed_down4<Dec>(w, sc, h, wt, out, n, N);                                                              \
    }

#define FEW_KERNELS(name, Dec)                                                                                    \
    FIXED_UNION(2, name, Dec) \
    FIXED_UNION(3, name, Dec) \
    FIXED_UNION(4, name, Dec) \
    extern "C" __global__ void gu4_##name(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw,          \
                                          const uint64_t * us, const float * x, float * h, int n, int nt,        \
                                          const uint64_t *order) {                                               \
        packed_gateup4<Dec>(gw, gs, uw, us, x, h, n, nt, order);                                                         \
    }                                                                                                             \
    extern "C" __global__ void down4_##name(const uint64_t * w, const uint64_t * sc, const float * h,            \
                                            const float * wt, float * out, int n, int nt) {                       \
        packed_down4<Dec>(w, sc, h, wt, out, n, nt);                                                              \
    }
FEW_KERNELS(ada_iq3_s, Iq3<false>)
FEW_KERNELS(ada_iq3_xxs, Iq3<true>)
FEW_KERNELS(ada_iq2_xxs, Iq2<0>)
FEW_KERNELS(ada_iq2_xs, Iq2<1>)
FEW_KERNELS(ada_iq2_s, Iq2<2>)
FEW_KERNELS(ada_iq1_m, Iq1m)

// gux<NT>/downx<NT>: 2 rows a warp; guy/downy: 4 rows a warp. Same arguments as gu4/down4.
#define UNION_RB(NT, P, RB, name, Dec)                                                                            \
    extern "C" __global__ void gu##P##NT##_##name(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw,   \
                                          const uint64_t * us, const float * x, float * h, int n, int nt,        \
                                          const uint64_t *order) {                                               \
        union_gateup<Dec, NT, RB>(gw, uw, x, h, n, order);                                                       \
    }                                                                                                             \
    extern "C" __global__ void down##P##NT##_##name(const uint64_t * w, const uint64_t * sc, const float * h,        \
                                            const float * wt, float * out, int n, int nt) {                       \
        union_down<Dec, NT, RB>(w, h, wt, out, n);                                                               \
    }
#define UNION_ALL(name, Dec) \
    UNION_RB(1, x, 2, name, Dec) UNION_RB(1, y, 4, name, Dec) UNION_RB(2, x, 2, name, Dec) UNION_RB(3, x, 2, name, Dec) UNION_RB(4, x, 2, name, Dec) \
    UNION_RB(2, y, 4, name, Dec) UNION_RB(3, y, 4, name, Dec) UNION_RB(4, y, 4, name, Dec)

// MTP checks on native GGUF blocks: the union of up to 4 tokens' experts, each read once.
#define NATIVE_FEW(name, Dec)                                                                                     \
    UNION_ALL(name, Dec)                                                                                          \
    extern "C" __global__ void gu4_##name(const uint64_t * gw, const uint64_t * gs, const uint64_t * uw,          \
                                          const uint64_t * us, const float * x, float * h, int n, int nt,        \
                                          const uint64_t *order) {                                               \
        packed_gateup4<Dec>(gw, gs, uw, us, x, h, n, nt, order);                                                 \
    }                                                                                                             \
    extern "C" __global__ void down4_##name(const uint64_t * w, const uint64_t * sc, const float * h,            \
                                            const float * wt, float * out, int n, int nt) {                       \
        packed_down4<Dec>(w, sc, h, wt, out, n, nt);                                                              \
    }

#define NATIVE_KERNELS(name, F) \
    PACKED_KERNELS(ada_##name, NativeExpert<F>) \
    GROUPED(name, NativeExpert<F>) \
    NATIVE_FEW(ada_##name, NativeExpert<F>)
NATIVE_KERNELS(iq4_xs, 23)
NATIVE_KERNELS(q4_k, 12)
NATIVE_KERNELS(q5_k, 13)
NATIVE_KERNELS(q6_k, 14)
