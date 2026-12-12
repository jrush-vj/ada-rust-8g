// Expert matrices read in the file's own IQ blocks (no repacking): 2.1 to 3.4 bits per weight in VRAM instead of the
// packed layout's 4.1, so the cache holds more experts and a product reads fewer bytes.
//
// As with the packed layout, lane j of a warp takes weights 8j .. 8j+7 of each 256-weight super-block, so the input it
// multiplies is contiguous; it decodes them from the few bytes of the block that hold them (the block is a single
// cache line or two, read by the whole warp). Codebooks sit in shared memory.

static __device__ __forceinline__ uint32_t ksigns7(uint32_t i) {
    return i | ((__popc(i) & 1) << 7);
}

static __device__ __forceinline__ uint32_t u16_at(const uint8_t * p) {
    return *(const uint16_t *) p;
}

// two aligned halves (the blocks are only 2-byte aligned)
static __device__ __forceinline__ uint32_t u32_at(const uint8_t * p) {
    return u16_at(p) | (u16_at(p + 2) << 16);
}

static __device__ __forceinline__ float half_at(const uint8_t * p) {
    return __half2float(*(const __half *) p);
}

// Four magnitudes already as floats, signed by 4 bits, times x.
static __device__ __forceinline__ float dotf4(float4 m, uint32_t s, const float * x) {
    const float4 u = *(const float4 *) x;
    return flip(m.x, s & 1) * u.x + flip(m.y, (s >> 1) & 1) * u.y + flip(m.z, (s >> 2) & 1) * u.z + flip(m.w, (s >> 3) & 1) * u.w;
}

static __device__ __forceinline__ float4 floats4(uint32_t m) {
    return make_float4((float) (m & 255), (float) ((m >> 8) & 255), (float) ((m >> 16) & 255), (float) (m >> 24));
}

// Eight magnitudes from two 4-magnitude words (IQ3) or one 8-magnitude entry (IQ2), signed by 8 bits, times x.
static __device__ __forceinline__ float dot8(uint32_t a, uint32_t b, uint32_t signs, const float * x) {
    return dot4(a, signs, x) + dot4(b, signs >> 4, x + 4);
}

struct RawIq3s {
    static const int BYTES = 110;
    typedef uint32_t grid_t;
    static const int GRID = 512;
    static __device__ __forceinline__ grid_t entry(int i) { return iq3s_grid[i]; }
    static __device__ __forceinline__ float scale(const uint8_t * b) { return half_at(b); }
    static __device__ __forceinline__ float dot(const uint8_t * b, int j, const grid_t * grid, const float * x) {
        const int g = j >> 2, l = j & 3;
        const uint32_t q = u16_at(b + 2 + 2 * j), hi = b[66 + g];
        const uint32_t i1 = (q & 255) | ((hi << (8 - 2 * l)) & 256), i2 = (q >> 8) | ((hi << (7 - 2 * l)) & 256);
        const uint32_t s = (b[106 + (g >> 1)] >> (4 * (g & 1))) & 15;
        return (float) (1 + 2 * s) * dot8(grid[i1], grid[i2], b[74 + j], x);
    }
};

struct RawIq3xxs {
    static const int BYTES = 98;
    typedef uint32_t grid_t;
    static const int GRID = 256;
    static __device__ __forceinline__ grid_t entry(int i) { return iq3xxs_grid[i]; }
    static __device__ __forceinline__ float scale(const uint8_t * b) { return half_at(b); }
    static __device__ __forceinline__ float dot(const uint8_t * b, int j, const grid_t * grid, const float * x) {
        const int g = j >> 2, l = j & 3;
        const uint32_t q = u16_at(b + 2 + 2 * j), aux = u32_at(b + 66 + 4 * g);
        return ((0.5f + (aux >> 28)) * 0.5f) * dot8(grid[q & 255], grid[q >> 8], ksigns7((aux >> (7 * l)) & 127), x);
    }
};

struct RawIq2xxs {
    static const int BYTES = 66;
    typedef uint2 grid_t;
    static const int GRID = 256;
    static __device__ __forceinline__ grid_t entry(int i) { const uint64_t v = iq2xxs_grid[i]; return make_uint2((uint32_t) v, (uint32_t) (v >> 32)); }
    static __device__ __forceinline__ float scale(const uint8_t * b) { return half_at(b); }
    static __device__ __forceinline__ float dot(const uint8_t * b, int j, const grid_t * grid, const float * x) {
        const int g = j >> 2, l = j & 3;
        const uint32_t aux = u32_at(b + 6 + 8 * g);
        const uint2 e = grid[b[2 + 8 * g + l]];
        return ((0.5f + (aux >> 28)) * 0.25f) * dot8(e.x, e.y, ksigns7((aux >> (7 * l)) & 127), x);
    }
};

struct RawIq2xs {
    static const int BYTES = 74;
    typedef uint2 grid_t;
    static const int GRID = 512;
    static __device__ __forceinline__ grid_t entry(int i) { const uint64_t v = iq2xs_grid[i]; return make_uint2((uint32_t) v, (uint32_t) (v >> 32)); }
    static __device__ __forceinline__ float scale(const uint8_t * b) { return half_at(b); }
    static __device__ __forceinline__ float dot(const uint8_t * b, int j, const grid_t * grid, const float * x) {
        const int g = j >> 2, l = j & 3;
        const uint32_t q = u16_at(b + 2 + 2 * j), s = (b[66 + g] >> (4 * (l >> 1))) & 15;
        const uint2 e = grid[q & 511];
        return ((0.5f + s) * 0.25f) * dot8(e.x, e.y, ksigns7(q >> 9), x);
    }
};

struct RawIq2s {
    static const int BYTES = 82;
    typedef uint2 grid_t;
    static const int GRID = 1024;
    static __device__ __forceinline__ grid_t entry(int i) { const uint64_t v = iq2s_grid[i]; return make_uint2((uint32_t) v, (uint32_t) (v >> 32)); }
    static __device__ __forceinline__ float scale(const uint8_t * b) { return half_at(b); }
    static __device__ __forceinline__ float dot(const uint8_t * b, int j, const grid_t * grid, const float * x) {
        const int g = j >> 2, l = j & 3;
        const uint32_t idx = b[2 + j] | ((b[66 + g] << (8 - 2 * l)) & 0x300), s = (b[74 + g] >> (4 * (l >> 1))) & 15;
        const uint2 e = grid[idx];
        return ((0.5f + s) * 0.25f) * dot8(e.x, e.y, b[34 + j], x);
    }
};

struct RawIq1m {
    static const int BYTES = 56;
    typedef uint32_t grid_t;
    static const int GRID = 2048;
    static __device__ __forceinline__ grid_t entry(int i) { return iq1s_grid_gpu[i]; }
    static __device__ __forceinline__ float scale(const uint8_t * b) {
        const uint32_t s0 = u16_at(b + 48), s1 = u16_at(b + 50), s2 = u16_at(b + 52), s3 = u16_at(b + 54);
        const uint16_t h = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
        return __half2float(__ushort_as_half(h));
    }
    static __device__ __forceinline__ float dot(const uint8_t * b, int j, const grid_t * grid, const float * x) {
        const int ib = j >> 2, l = j & 3;
        const uint32_t h = b[32 + 2 * ib + (l >> 1)] >> (4 * (l & 1));
        const uint32_t g = grid[b[4 * ib + l] | ((h & 7) << 8)];
        const uint32_t sc = u16_at(b + 48 + 2 * (ib >> 1)) >> (6 * (ib & 1) + 3 * (l >> 1));
        const uint32_t lo = g & 0x0f0f0f0fu, hi4 = (g >> 4) & 0x0f0f0f0fu;
        const float delta = (h & 8) ? -1.0f - IQ1M_DELTA : -1.0f + IQ1M_DELTA;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            s += ((float) (int8_t) (lo >> (8 * k)) + delta) * x[k];
            s += ((float) (int8_t) (hi4 >> (8 * k)) + delta) * x[k + 4];
        }
        return (float) (2 * (sc & 7) + 1) * s;
    }
};

// dot(row, x) over `superblocks` blocks of 256, lane j taking weights 8j .. 8j+7 of each.
template <class R>
static __device__ __forceinline__ float raw_row(const uint8_t * __restrict__ row, const float * __restrict__ x,
                                                const typename R::grid_t * grid, int superblocks, int lane) {
    const float * xl = x + 8 * lane;
    float sum = 0.0f;
    #pragma unroll 8
    for (int sb = 0; sb < superblocks; ++sb) {
        const uint8_t * b = row + sb * R::BYTES;
        sum += R::scale(b) * R::dot(b, lane, grid, xl + 256 * sb);
    }
    return sum;
}

// out[e * rows + r] = dot(W[e][r], x) for 8 experts' gate or up (cols 2048).
template <class R>
static __device__ void raw_in(const uint64_t * w, const float * __restrict__ x, float * __restrict__ out, int cols, int rows) {
    __shared__ typename R::grid_t grid[R::GRID];
    __shared__ __align__(16) float xs[2048];
    for (int i = threadIdx.x; i < R::GRID; i += blockDim.x) grid[i] = R::entry(i);
    share(xs, x, cols);
    __syncthreads();
    const int nsb = cols / 256, lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < EXPERTS * rows; row += stride) {
        const int e = row / rows, r = row % rows;
        const float v = warp_sum(raw_row<R>((const uint8_t *) w[e] + (size_t) r * nsb * R::BYTES, xs, grid, nsb, lane));
        if (lane == 0) out[row] = v;
    }
}

// h[e * 512 + r] = silu(gate_e[r] . x) * (up_e[r] . x) for the first n experts of the table.
template <class R>
static __device__ void raw_gateup(const uint64_t * gw, const uint64_t * uw, const float * __restrict__ x, float * __restrict__ h, int n) {
    __shared__ typename R::grid_t grid[R::GRID];
    __shared__ __align__(16) float xs[2048];
    for (int i = threadIdx.x; i < R::GRID; i += blockDim.x) grid[i] = R::entry(i);
    share(xs, x, 2048);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; row < n * 512; row += stride) {
        const int e = row / 512, r = row % 512;
        const float g = warp_sum(raw_row<R>((const uint8_t *) gw[e] + (size_t) r * 8 * R::BYTES, xs, grid, 8, lane));
        const float u = warp_sum(raw_row<R>((const uint8_t *) uw[e] + (size_t) r * 8 * R::BYTES, xs, grid, 8, lane));
        if (lane == 0) h[row] = g / (1.0f + expf(-g)) * u;
    }
}

// out[r] = sum over the first n experts of score[e] * dot(W_down[e][r], h[e]) (inner 512, rows 2048).
template <class R>
static __device__ void raw_down(const uint64_t * w, const float * __restrict__ h, const float * __restrict__ score,
                                float * __restrict__ out, int inner, int rows, int n) {
    __shared__ typename R::grid_t grid[R::GRID];
    __shared__ __align__(16) float hs[EXPERTS * 512];
    for (int i = threadIdx.x; i < R::GRID; i += blockDim.x) grid[i] = R::entry(i);
    share(hs, h, n * inner);
    __syncthreads();
    const int nsb = inner / 256, lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        float acc = 0.0f;
        #pragma unroll
        for (int e = 0; e < EXPERTS; ++e) {
            if (e >= n) break;
            acc += score[e] * raw_row<R>((const uint8_t *) w[e] + (size_t) r * nsb * R::BYTES, hs + e * inner, grid, nsb, lane);
        }
        const float v = warp_sum(acc);
        if (lane == 0) out[r] = v;
    }
}

#define RAW_KERNELS(name, R)                                                                                       \
    /* the ggml-layout kernels' arguments, for `ada profile` and `ada verify` (row_bytes unused) */                 \
    extern "C" __global__ void in_raw_##name(const uint64_t * w, const float * x, float * out, int cols, int rows, \
                                             size_t row_bytes) {                                                    \
        raw_in<R>(w, x, out, cols, rows);                                                                          \
    }                                                                                                              \
    extern "C" __global__ void down_raw_##name(const uint64_t * w, const float * h, const float * s, float * out,  \
                                               int inner, int rows, size_t row_bytes) {                            \
        raw_down<R>(w, h, s, out, inner, rows, EXPERTS);                                                           \
    }                                                                                                              \
    extern "C" __global__ void gur_##name(const uint64_t * gw, const uint64_t * uw, const float * x, float * h, int n) { \
        raw_gateup<R>(gw, uw, x, h, n);                                                                            \
    }                                                                                                              \
    extern "C" __global__ void downr_##name(const uint64_t * w, const float * h, const float * s, float * out, int n) { \
        raw_down<R>(w, h, s, out, 512, 2048, n);                                                                   \
    }

RAW_KERNELS(iq3_s, RawIq3s)
RAW_KERNELS(iq3_xxs, RawIq3xxs)
RAW_KERNELS(iq2_xxs, RawIq2xxs)
RAW_KERNELS(iq2_xs, RawIq2xs)
RAW_KERNELS(iq2_s, RawIq2s)
RAW_KERNELS(iq1_m, RawIq1m)
