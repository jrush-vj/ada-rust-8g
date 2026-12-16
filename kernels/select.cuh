// Sort by Rust f32::total_cmp, then by increasing id (max_by takes
// the last equal value). Bit operations also preserve signed zero and NaNs.
using Winner = unsigned long long;
static __device__ __forceinline__ Winner winner_max(Winner x) {
    for (int i=16; i; i>>=1) {
        Winner y = __shfl_down_sync(0xffffffff, x, i);
        if (y > x) x = y;
    }
    return x;
}

template<bool Final>
static __device__ __forceinline__ void select_row(const unsigned *bits, const Winner *partial,
                                                  Winner *out, unsigned *ids, int n) {
    __shared__ Winner best[8];
    int row = blockIdx.y, lane = threadIdx.x & 31;
    Winner w = 0;
    for (int i = blockIdx.x*256 + threadIdx.x; i < n; i += gridDim.x*256) {
        Winner k;
        if constexpr (Final) k = partial[row*n+i];
        else {
            unsigned v = bits[row*n+i];
            unsigned key = (v & 0x80000000u) ? ~v : v ^ 0x80000000u;
            k = (Winner(key)<<32) | unsigned(i);
        }
        if (k > w) w = k;
    }
    w = winner_max(w);
    if (!lane) best[threadIdx.x/32] = w;
    __syncthreads();
    if (threadIdx.x < 32) {
        w = winner_max(lane < 8 ? best[lane] : 0);
        if (!lane) {
            if constexpr (Final) ids[row] = unsigned(w);
            else out[row*gridDim.x + blockIdx.x] = w;
        }
    }
}
// `count` (the sampling candidates' counter) is reset here, for free, ahead of select_candidates.
extern "C" __global__ void select_tiles(const unsigned *bits, Winner *out, int n, unsigned *count) {
    if (count && !blockIdx.x && !blockIdx.y && !threadIdx.x) *count = 0;
    select_row<false>(bits, nullptr, out, nullptr, n);
}
extern "C" __global__ void select_ids(const Winner *in, unsigned *ids, int n) {
    select_row<true>(nullptr, in, nullptr, ids, n);
}

// Sampling candidates: every logit above logits[best[0]] - range (the host sampler ignores the rest), as (id, bits)
// pairs compacted with an atomic counter. More than `cap` are counted but not written; the caller then reads all logits.
// The order is arbitrary: the host sorts by id before using them, so the result does not depend on it.
extern "C" __global__ void select_candidates(const float * __restrict__ logits, const unsigned * __restrict__ best, float range,
                                             unsigned * __restrict__ count, uint2 * __restrict__ out, int n, int cap) {
    if (!blockIdx.x && !threadIdx.x) count[1] = best[0];  // beside the count: one read gives both
    const float cut = logits[best[0]] - range;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float l = logits[i];
        if (l > cut) {
            const unsigned k = atomicAdd(count, 1u);
            if (k < (unsigned) cap) out[k] = make_uint2((unsigned) i, __float_as_uint(l));
        }
    }
}

// The probability of the argmax (best[0]) among the first n logits: 1 / sum_j exp(l_j - l_best), into out[0]. One block
// (a draft's confidence, read once per draft: small).
extern "C" __global__ void select_top_prob(const float * __restrict__ logits, const unsigned * __restrict__ best, int n,
                                           float * __restrict__ out) {
    __shared__ float part[32];
    const float top = logits[best[0]];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(logits[i] - top);
    for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < (int) (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        if (threadIdx.x == 0) out[0] = 1.0f / s;
    }
}
