// Dense matrix times one vector: the router (F32) and the shared experts (Q8_0, split into bytes and scales).
// One warp per output row; the input sits in shared memory, read once per block.

// out[r] = dot(W[r], x), W as f32
extern "C" __global__ void mv_f32(const float * __restrict__ w, const float * __restrict__ x, float * __restrict__ out,
                                  int cols, int rows) {
    extern __shared__ __align__(16) float xs[];   // sized to the matrix's columns at launch
    share(xs, x, cols);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const float4 * row = (const float4 *) (w + (size_t) r * cols);
        float sum = 0.0f;
        for (int i = lane; i < cols / 4; i += 32) {
            const float4 a = row[i], b = ((const float4 *) xs)[i];
            sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

// out[r] = sum over blocks b of scale[r][b] * dot(q[r][32b..32b+32], x[32b..32b+32]); q is signed bytes.
// Each lane takes 4 consecutive weights, so a warp covers 4 blocks per step.
extern "C" __global__ void mv_q8(const int * __restrict__ q, const float * __restrict__ scales, const float * __restrict__ x,
                                 float * __restrict__ out, int cols, int rows) {
    extern __shared__ __align__(16) float xs[];   // sized to the matrix's columns at launch
    share(xs, x, cols);
    __syncthreads();
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const int * row = q + (size_t) r * (cols / 4);
        const float * s = scales + (size_t) r * (cols / 32);
        float sum = 0.0f;
        for (int i = lane; i < cols / 4; i += 32) {
            const int a = row[i];
            const float4 b = ((const float4 *) xs)[i];
            sum += ((float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y + (float) (int8_t) (a >> 16) * b.z
                    + (float) (a >> 24) * b.w) * s[i / 8];
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}
