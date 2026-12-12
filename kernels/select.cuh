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
extern "C" __global__ void select_tiles(const unsigned *bits, Winner *out, int n) {
    select_row<false>(bits, nullptr, out, nullptr, n);
}
extern "C" __global__ void select_ids(const Winner *in, unsigned *ids, int n) {
    select_row<true>(nullptr, in, nullptr, ids, n);
}
