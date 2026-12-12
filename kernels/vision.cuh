// The image encoder (Qwen3-VL style, the mmproj file): a 27-layer ViT of width 1152 over 16 x 16 patches, then a merger
// of each 2 x 2 group of patches into one 2048-wide token for the language model. Matrix products run on cuBLAS (FP16
// weights, FP32 sums); these kernels are the steps in between. Rows are patches in merge order.

#define VIS_EPS 1e-6f

// LayerNorm of each `cols`-wide row, times w plus b, written as FP16 (the next matrix product's input). A block per row.
extern "C" __global__ void vis_layernorm(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ b,
                                         __half * __restrict__ out_h, float * __restrict__ out_f, int cols) {
    __shared__ float partial[32];
    const float * r = x + (size_t) blockIdx.x * cols;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += r[i];
    s = warp_sum(s);
    if (lane == 0) partial[warp] = s;
    __syncthreads();
    float mean = 0.0f;
    for (int i = 0; i < warps; ++i) mean += partial[i];
    mean /= cols;
    __syncthreads();
    float v = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) { const float d = r[i] - mean; v += d * d; }
    v = warp_sum(v);
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    float var = 0.0f;
    for (int i = 0; i < warps; ++i) var += partial[i];
    const float k = rsqrtf(var / cols + VIS_EPS);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        const float y = (r[i] - mean) * k * w[i] + b[i];
        if (out_h) out_h[(size_t) blockIdx.x * cols + i] = __float2half(y);
        if (out_f) out_f[(size_t) blockIdx.x * cols + i] = y;
    }
}

// x[r][c] += b[c] (and + add[r][c] when given)
extern "C" __global__ void vis_bias(float * __restrict__ x, const float * __restrict__ b, const float * __restrict__ add, int cols, int n) {
    GRID_1D(n) x[i] += b[i % cols] + (add ? add[i] : 0.0f);
}

// res[i] += y[i] + b[i % cols]: a projection's output with its bias, added into the residual
extern "C" __global__ void vis_residual(float * __restrict__ res, const float * __restrict__ y, const float * __restrict__ b, int cols, int n) {
    GRID_1D(n) res[i] += y[i] + b[i % cols];
}

// out = gelu(x + b[i % cols]) as FP16 (tanh form, as ggml_gelu)
extern "C" __global__ void vis_gelu(const float * __restrict__ x, const float * __restrict__ b, __half * __restrict__ out, int cols, int n) {
    GRID_1D(n) {
        const float v = x[i] + b[i % cols];
        out[i] = __float2half(0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))));
    }
}

// 2-D rotary positions on q and k of every head (qkv rows: q | k | v, 16 heads of 72 each): dimension pairs (i, i + 36),
// i < 18 rotated by the patch's row, 18 <= i < 36 by its column, frequency base^(-2 (i mod 18) / 36).
extern "C" __global__ void vis_rope(float * __restrict__ qkv, const int * __restrict__ pos_y, const int * __restrict__ pos_x,
                                    int n, int heads, int d, float base) {
    const int half = d / 2, quarter = d / 4;
    GRID_1D(n * 2 * heads * half) {
        const int pair = i % half, hh = (i / half) % (2 * heads), p = i / (half * 2 * heads);
        const int which = hh / heads, h = hh % heads;
        float * v = qkv + (size_t) p * 3 * heads * d + which * heads * d + h * d;
        const int j = pair % quarter;
        const float position = (float) (pair < quarter ? pos_y[p] : pos_x[p]);
        const float theta = position * powf(base, -2.0f * j / half);
        float s, c;
        sincosf(theta, &s, &c);
        const float a = v[pair], b = v[pair + half];
        v[pair] = a * c - b * s;
        v[pair + half] = a * s + b * c;
    }
}

// Rotary positions for a prompt block with per-token M-RoPE positions (t, h, w) at pos3[3 * t ..]: Qwen4's interleaved
// sections (11, 11, 10): pair i of the first 64 dimensions uses h when i % 3 == 1, w when i % 3 == 2 and i < 30, else t.
// For text t = h = w and this is rope_b. hpt heads per token.
extern "C" __global__ void rope_mb(float * __restrict__ x, int heads, int stride, int hpt, const int * __restrict__ pos3, float base) {
    GRID_1D(heads * 32) {
        const int h = i / 32, p = i % 32, t = h / hpt;
        const int which = (p % 3 == 1) ? 1 : (p % 3 == 2 && p < 30) ? 2 : 0;
        const float theta = (float) pos3[3 * t + which] * powf(base, -2.0f * p / 64);
        float s, c;
        sincosf(theta, &s, &c);
        float * v = x + (size_t) h * stride;
        const float a = v[p], b = v[p + 32];
        v[p] = a * c - b * s;
        v[p + 32] = a * s + b * c;
    }
}
