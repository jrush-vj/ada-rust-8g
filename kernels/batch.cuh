// The same layer operations for a block of tokens at once (prompt processing). Vectors are laid out token by token.

// Turns a bytes-form matrix back into f32 for a matrix-matrix multiply.
extern "C" __global__ void dequant(const int8_t * __restrict__ q, const float * __restrict__ s, const float * __restrict__ o,
                                   float * __restrict__ out, int n, int bs) {
    GRID_1D(n) out[i] = s[i / bs] * q[i] + (o ? o[i / bs] : 0.0f);
}

// each token's 260 down outputs: silu on the first 256, the last 4 are the scatter weights
extern "C" __global__ void hc_lo_b(float * __restrict__ li, int count) {
    GRID_1D(count * 260) {
        const float v = li[i] / 4.0f;
        li[i] = i % 260 < 256 ? v / (1.0f + expf(-v)) : v;
    }
}

extern "C" __global__ void hc_mixed_b(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ out, int count) {
    GRID_1D(count * 2048) {
        const int t = i / 2048, j = i % 2048;
        float sum = 0.0f;
        for (int s = 0; s < 4; ++s) {
            const int at = t * 8192 + s * 2048 + j;
            sum += xn[at] / (1.0f + expf(-gate[at]));
        }
        out[i] = sum * 0.25f;
    }
}

extern "C" __global__ void hc_combine_b(float * __restrict__ res, const float * __restrict__ block, const float * __restrict__ lo, int count) {
    GRID_1D(count * 8192) {
        const int t = i / 8192, j = i % 8192;
        res[i] += block[t * 2048 + j % 2048] * 2.0f / (1.0f + expf(-lo[t * 260 + 256 + j / 2048]));
    }
}

extern "C" __global__ void add_gated_b(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ gate,
                                       float * __restrict__ out, int count) {
    GRID_1D(count * 2048) out[i] = a[i] + b[i] / (1.0f + expf(-gate[i / 2048]));
}

extern "C" __global__ void gate_mul_b(float * __restrict__ x, const float * __restrict__ z, int zstride, int width, int count) {
    GRID_1D(count * width) x[i] /= 1.0f + expf(-z[(size_t) (i / width) * zstride + i % width]);
}

extern "C" __global__ void copy_rows(const float * __restrict__ src, int sstride, float * __restrict__ dst, int width, int count) {
    GRID_1D(count * width) dst[i] = src[(size_t) (i / width) * sstride + i % width];
}

extern "C" __global__ void delta_gates_b(const float * __restrict__ ba, const float * __restrict__ dt, const float * __restrict__ a,
                                         float * __restrict__ gates, int count) {
    GRID_1D(count * 32) {
        const int t = i / 32, h = i % 32;
        gates[t * 64 + h] = 1.0f / (1.0f + expf(-ba[t * 64 + h]));
        const float z = ba[t * 64 + 32 + h] + dt[h];
        const float softplus = z > 20.0f ? z : log1pf(expf(z));
        gates[t * 64 + 32 + h] = expf(softplus * a[h]);
    }
}

// hist holds 3 earlier inputs followed by this block's: out[t] uses hist[t .. t+3].
extern "C" __global__ void conv_b(const float * __restrict__ hist, const float * __restrict__ w, float * __restrict__ out, int count) {
    GRID_1D(count * 8192) {
        const int j = i % 8192;
        const float4 k = ((const float4 *) w)[j];
        const float v = hist[i] * k.x + hist[i + 8192] * k.y + hist[i + 16384] * k.z + hist[i + 24576] * k.w;
        out[i] = v / (1.0f + expf(-v));
    }
}

// q and k heads: the first 32 runs of 128 of every token's 8192 values.
extern "C" __global__ void l2norm_b(float * __restrict__ x, int count, float eps) {
    const int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (w >= count * 32) return;
    float * g = x + (size_t) (w / 32) * 8192 + (w % 32) * 128;
    float sum = 0.0f;
    for (int i = lane; i < 128; i += 32) sum += g[i] * g[i];
    const float k = rsqrtf(warp_sum(sum) + eps);
    for (int i = lane; i < 128; i += 32) g[i] *= k;
}

// The delta rule over all tokens of the block: a warp keeps its state row in registers and walks the tokens.
extern "C" __global__ void delta_step_b(float * __restrict__ state, const float * __restrict__ qkv, const float * __restrict__ gates,
                                        float * __restrict__ out, int count) {
    const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= 32 * 128) return;
    const int h = warp / 128, j = warp % 128, kh = h % 16;
    float4 * row = (float4 *) (state + ((size_t) h * 128 + j) * 128);
    float4 s = row[lane];
    for (int t = 0; t < count; ++t) {
        const float * x = qkv + (size_t) t * 8192;
        const float4 qv = ((const float4 *) (x + kh * 128))[lane], kv = ((const float4 *) (x + 2048 + kh * 128))[lane];
        const float beta = gates[t * 64 + h], g = gates[t * 64 + 32 + h];
        s.x *= g; s.y *= g; s.z *= g; s.w *= g;
        const float sk = warp_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
        const float d = (x[4096 + h * 128 + j] - sk) * beta;
        s.x += d * kv.x; s.y += d * kv.y; s.z += d * kv.z; s.w += d * kv.w;
        const float o = warp_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) out[(size_t) t * 4096 + h * 128 + j] = o * rsqrtf(128.0f);
    }
    row[lane] = s;
}

// As `rope`, for consecutive positions: heads [t * hpt, (t+1) * hpt) are at position pos + t.
extern "C" __global__ void rope_b(float * __restrict__ x, int heads, int stride, int hpt, int pos, float base) {
    GRID_1D(heads * 32) {
        const int h = i / 32, p = i % 32;
        const float theta = (float) (pos + h / hpt) * powf(base, -2.0f * p / 64);
        float s, c;
        sincosf(theta, &s, &c);
        float * v = x + (size_t) h * stride;
        const float a = v[p], b = v[p + 32];
        v[p] = a * c - b * s;
        v[p + 32] = a * s + b * c;
    }
}

// Attention for a block: query token t sees cached positions 0 ..= pos + t.
// scores[t][h][.] for 16 query heads (stride 512 in q) against 2 key heads of 256.
extern "C" __global__ void attn_scores_old(const float * __restrict__ q, const float * __restrict__ k, float * __restrict__ scores,
                                         int pos, int cap, int count) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), n = pos + count;
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < count * 16 * n; w += stride) {
        const int t = w / (16 * n), h = (w / n) % 16, c = w % n;
        if (c > pos + t) continue;
        const float4 * a = (const float4 *) (q + (size_t) t * 8192 + h * 512);
        const float4 * b = (const float4 *) (k + ((size_t) c * 2 + h / 8) * 256);
        float sum = 0.0f;
        for (int i = lane; i < 64; i += 32) {
            const float4 u = a[i], v = b[i];
            sum += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w;
        }
        sum = warp_sum(sum);
        if (lane == 0) scores[((size_t) t * 16 + h) * cap + c] = sum * 0.0625f;
    }
}

extern "C" __global__ void attn_softmax_b(float * __restrict__ scores, int pos, int cap, int limit) {
    __shared__ float partial[32];
    const int n = pos + blockIdx.x / 16 + 1;
    float * s = scores + (size_t) blockIdx.x * cap;
    const int lane = threadIdx.x % 32, warps = blockDim.x / 32, warp = threadIdx.x / 32;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, s[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) partial[warp] = m;
    __syncthreads();
    float top = -INFINITY;
    for (int i = 0; i < warps; ++i) top = fmaxf(top, partial[i]);
    __syncthreads();
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float e = expf(s[i] - top); s[i] = e; sum += e; }
    sum = warp_sum(sum);
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < warps; ++i) total += partial[i];
    for (int i = threadIdx.x; i < n; i += blockDim.x) s[i] /= total;
    // Positions after the query's own were scored too (they are later tokens of the block): they get no weight.
    for (int i = n + threadIdx.x; i < limit; i += blockDim.x) s[i] = 0.0f;
}

extern "C" __global__ void attn_apply_old(const float * __restrict__ p, const float * __restrict__ v, float * __restrict__ out,
                                        int pos, int cap, int count) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < count * 16 * 64; w += stride) {
        const int t = w / (16 * 64), h = (w / 64) % 16, c = w % 64, n = pos + t + 1;
        const float * prob = p + ((size_t) t * 16 + h) * cap;
        float4 acc = make_float4(0, 0, 0, 0);
        for (int i = lane; i < n; i += 32) {
            const float4 x = ((const float4 *) (v + ((size_t) i * 2 + h / 8) * 256))[c];
            const float a = prob[i];
            acc.x += a * x.x; acc.y += a * x.y; acc.z += a * x.z; acc.w += a * x.w;
        }
        acc.x = warp_sum(acc.x); acc.y = warp_sum(acc.y); acc.z = warp_sum(acc.z); acc.w = warp_sum(acc.w);
        if (lane == 0) ((float4 *) (out + (size_t) t * 4096 + h * 256))[c] = acc;
    }
}

// Per-layer embeddings for a block: block b is stream b % 4 of token b / 4 (value has one row per token).
extern "C" __global__ void ple_gate_b(const float * __restrict__ key, const float * __restrict__ query,
                                      const float * __restrict__ value, float * __restrict__ gated, int dim) {
    __shared__ float partial[32];
    const size_t base = (size_t) blockIdx.x * dim;
    const float * v = value + (size_t) (blockIdx.x / 4) * dim;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += key[base + i] * query[base + i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) s += partial[i];
    s *= rsqrtf((float) dim);
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float signed_mag = s > 0.0f ? mag : (s < 0.0f ? -mag : 0.0f);
    const float g = 1.0f / (1.0f + expf(-signed_mag));
    for (int i = threadIdx.x; i < dim; i += blockDim.x) gated[base + i] = v[i] * g;
}

// Dilated causal convolution over a block: hist holds 9 earlier rows then the block's; out[t] = silu(sum of rows
// t, t+3, t+6, t+9 with the 4 taps).
extern "C" __global__ void conv_dil_b(const float * __restrict__ hist, const float * __restrict__ w, float * __restrict__ out,
                                      int width, int count) {
    GRID_1D(count * width) {
        const int j = i % width;
        const float4 k = ((const float4 *) w)[j];
        const float v = hist[i] * k.x + hist[i + 3 * width] * k.y + hist[i + 6 * width] * k.z + hist[i + 9 * width] * k.w;
        out[i] = v / (1.0f + expf(-v));
    }
}
