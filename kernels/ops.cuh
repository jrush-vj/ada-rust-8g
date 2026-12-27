// Everything in a Qwen4 layer that is not a routed expert, for one token. Vectors stay on the GPU.

#define GRID_1D(n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += gridDim.x * blockDim.x)

// Quantised matrix times vector. Weights are signed bytes with one scale (and, for K-quants with a minimum, one
// offset) per `bs` of them: w = scale * q + offset. out[r] = dot(W[r], x).
extern "C" __global__ void mv_q(const int * __restrict__ q, const float * __restrict__ scales, const float * __restrict__ offsets,
                                const float * __restrict__ x, float * __restrict__ out, int cols, int rows, int bs) {
    // the input straight from L1/L2: copying it into shared memory first cost as much as the weights for short matrices
    const float * __restrict__ xs = x;
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), per_row = cols / bs, shift = bs == 16 ? 2 : 3;
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const int * row = q + (size_t) r * (cols / 4);
        const float * s = scales + (size_t) r * per_row;
        float sum = 0.0f;
        if (offsets) {
            const float * o = offsets + (size_t) r * per_row;
            #pragma unroll 4
            for (int i = lane; i < cols / 4; i += 32) {
                const int a = row[i];
                const float4 b = ((const float4 *) xs)[i];
                const float dot = (float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y + (float) (int8_t) (a >> 16) * b.z
                                  + (float) (a >> 24) * b.w;
                sum += s[i >> shift] * dot + o[i >> shift] * (b.x + b.y + b.z + b.w);
            }
        } else {
            #pragma unroll 4
            for (int i = lane; i < cols / 4; i += 32) {
                const int a = row[i];
                const float4 b = ((const float4 *) xs)[i];
                sum += s[i >> shift] * ((float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y
                                        + (float) (int8_t) (a >> 16) * b.z + (float) (a >> 24) * b.w);
            }
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

// Grouped RMS norm with a weight: each run of `group` values is scaled to unit RMS, then multiplied by w[i % wlen].
// One block per group.
extern "C" __global__ void rms_w(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                                 int group, int wlen, float eps) {
    __shared__ float partial[32];
    const float * g = x + (size_t) blockIdx.x * group;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) sum += g[i] * g[i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) total += partial[i];
    const float k = rsqrtf(total / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const size_t at = (size_t) blockIdx.x * group + i;
        out[at] = g[i] * k * w[at % wlen];
    }
}

// rms_w followed by gate_mul_b in one kernel (bit-identical to the two): out = norm(x) * w / (1 + exp(-z)), z of token
// t (blocks blockIdx.x / per) at z + t * zstride, `width` values a token.
extern "C" __global__ void rms_gate_b(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                                      int group, int wlen, float eps, const float * __restrict__ z, int zstride, int width) {
    __shared__ float partial[32];
    const float * g = x + (size_t) blockIdx.x * group;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) sum += g[i] * g[i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) total += partial[i];
    const float k = rsqrtf(total / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const size_t at = (size_t) blockIdx.x * group + i;
        const float v = g[i] * k * w[at % wlen];
        out[at] = v / (1.0f + expf(-z[(at / width) * zstride + at % width]));
    }
}

// Qwen3.5/3.6 gated norm for prompt blocks: out = norm(x) * w * silu(z), z of token t at z + t * zstride.
extern "C" __global__ void rms_silu_b(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                                      int group, int wlen, float eps, const float * __restrict__ z, int zstride, int width) {
    __shared__ float partial[32];
    const float * g = x + (size_t) blockIdx.x * group;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) sum += g[i] * g[i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) total += partial[i];
    const float k = rsqrtf(total / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const size_t at = (size_t) blockIdx.x * group + i;
        const float v = g[i] * k * w[at % wlen];
        const float zz = z[(at / width) * zstride + at % width];
        out[at] = v * zz / (1.0f + expf(-zz));
    }
}

// DeltaNet's query/key norm: x / sqrt(sum x^2 + eps), per head. One warp per head of `n` values.

extern "C" __global__ void l2norm(float * __restrict__ x, int n, int heads, float eps) {
    const int h = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (h >= heads) return;
    float * g = x + (size_t) h * n;
    float sum = 0.0f;
    for (int i = lane; i < n; i += 32) sum += g[i] * g[i];
    const float k = rsqrtf(warp_sum(sum) + eps);
    for (int i = lane; i < n; i += 32) g[i] *= k;
}

// ---------------------------------------------------------------------------------------- hyper-connections

// The first 256 rows of the down matrix, squashed; the last `hc` rows are the streams' scatter weights.
extern "C" __global__ void hc_lo(float * __restrict__ li, int n_lo, int hc, float * __restrict__ inject) {
    GRID_1D(n_lo + hc) {
        const float v = li[i] / hc;
        if (i < n_lo) li[i] = v / (1.0f + expf(-v));
        else inject[i - n_lo] = v;
    }
}

// mixed = mean over streams of (normed stream * sigmoid(gate))
extern "C" __global__ void hc_mixed(const float * __restrict__ xn, const float * __restrict__ gate, float * __restrict__ out,
                                    int dim, int hc) {
    GRID_1D(dim) {
        float sum = 0.0f;
        for (int s = 0; s < hc; ++s) sum += xn[s * dim + i] / (1.0f + expf(-gate[s * dim + i]));
        out[i] = sum / hc;
    }
}

// residual[s] += block output * 2 sigmoid(inject[s])
extern "C" __global__ void hc_combine(float * __restrict__ res, const float * __restrict__ block, const float * __restrict__ inject,
                                      int dim, int hc) {
    GRID_1D(dim * hc) res[i] += block[i % dim] * 2.0f / (1.0f + expf(-inject[i / dim]));
}

// ---------------------------------------------------------------------------------------- shared expert, gates

// out = a + b * sigmoid(gate[0])
extern "C" __global__ void add_gated(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ gate,
                                     float * __restrict__ out, int n) {
    GRID_1D(n) out[i] = a[i] + b[i] / (1.0f + expf(-gate[0]));
}

// x[i] *= sigmoid(z[i])
extern "C" __global__ void gate_mul(float * __restrict__ x, const float * __restrict__ z, int n) {
    GRID_1D(n) x[i] /= 1.0f + expf(-z[i]);
}

// ---------------------------------------------------------------------------------------- gated DeltaNet

// Depthwise causal convolution over the last 4 inputs (older first), then silu.
extern "C" __global__ void conv4(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ c,
                                 const float * __restrict__ d, const float * __restrict__ w, float * __restrict__ out, int n) {
    GRID_1D(n) {
        const float4 k = ((const float4 *) w)[i];
        const float v = a[i] * k.x + b[i] * k.y + c[i] * k.z + d[i] * k.w;
        out[i] = v / (1.0f + expf(-v));
    }
}

// Per value head: write gate beta = sigmoid(.), decay = exp(softplus(alpha + dt) * a).
extern "C" __global__ void delta_gates(const float * __restrict__ ba, const float * __restrict__ dt, const float * __restrict__ a,
                                       float * __restrict__ beta, float * __restrict__ decay, int heads) {
    GRID_1D(heads) {
        beta[i] = 1.0f / (1.0f + expf(-ba[i]));
        const float z = ba[heads + i] + dt[i];
        const float softplus = z > 20.0f ? z : log1pf(expf(z));
        decay[i] = expf(softplus * a[i]);
    }
}

// One token of the delta rule, one warp per row j of one head's state S (d x d, d = 128):
//   S <- decay S;  S[j] += beta (v[j] - S[j].k) k;  out[j] = S[j].q / sqrt(d)
extern "C" __global__ void delta_step(float * __restrict__ state, const float * __restrict__ q, const float * __restrict__ k,
                                      const float * __restrict__ v, const float * __restrict__ beta,
                                      const float * __restrict__ decay, float * __restrict__ out, int heads, int kheads) {
    const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= heads * 128) return;
    const int h = warp / 128, j = warp % 128, kh = h % kheads;
    float4 * row = (float4 *) (state + ((size_t) h * 128 + j) * 128);
    const float4 kv = ((const float4 *) (k + kh * 128))[lane], qv = ((const float4 *) (q + kh * 128))[lane];
    float4 s = row[lane];
    const float g = decay[h];
    s.x *= g; s.y *= g; s.z *= g; s.w *= g;
    const float sk = warp_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
    const float d = (v[h * 128 + j] - sk) * beta[h];
    s.x += d * kv.x; s.y += d * kv.y; s.z += d * kv.z; s.w += d * kv.w;
    row[lane] = s;
    const float o = warp_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
    if (lane == 0) out[h * 128 + j] = o * rsqrtf(128.0f);
}

// ---------------------------------------------------------------------------------------- attention

// Rotary position embedding on the first `dims` values of each head (pairs i, i + dims/2).
extern "C" __global__ void rope(float * __restrict__ x, int heads, int stride, int dims, int pos, float base) {
    GRID_1D(heads * dims / 2) {
        const int h = i / (dims / 2), p = i % (dims / 2);
        const float theta = (float) pos * powf(base, -2.0f * p / dims);
        float s, c;
        sincosf(theta, &s, &c);
        float * v = x + (size_t) h * stride;
        const float a = v[p], b = v[p + dims / 2];
        v[p] = a * c - b * s;
        v[p + dims / 2] = a * s + b * c;
    }
}

// scores[h][t] = q[h].k[t][h / group] / sqrt(d) for the t cached tokens. q heads are `qstride` apart. One warp per (h, t).
extern "C" __global__ void attn_scores(const float * __restrict__ q, const float * __restrict__ k, float * __restrict__ scores,
                                       int heads, int group, int d, int qstride, int n, int cap) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), kheads = heads / group;
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < heads * n; w += stride) {
        const int h = w / n, t = w % n;
        const float * a = q + (size_t) h * qstride;
        const float * b = k + ((size_t) t * kheads + h / group) * d;
        float sum = 0.0f;
        for (int i = lane; i < d / 4; i += 32) {
            const float4 u = ((const float4 *) a)[i], v = ((const float4 *) b)[i];
            sum += u.x * v.x + u.y * v.y + u.z * v.z + u.w * v.w;
        }
        sum = warp_sum(sum);
        if (lane == 0) scores[(size_t) h * cap + t] = sum * rsqrtf((float) d);
    }
}

// Softmax over each head's n scores, in place. One block per head.
extern "C" __global__ void attn_softmax(float * __restrict__ scores, int n, int cap) {
    __shared__ float partial[32];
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
}

// out[h] = sum_t p[h][t] v[t][h / group]. One warp per (h, 4 values of the head dimension): lanes split the tokens.
extern "C" __global__ void attn_apply(const float * __restrict__ p, const float * __restrict__ v, float * __restrict__ out,
                                      int heads, int group, int d, int n, int cap) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), kheads = heads / group, quads = d / 4;
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < heads * quads; w += stride) {
        const int h = w / quads, c = w % quads;
        const float * prob = p + (size_t) h * cap;
        float4 acc = make_float4(0, 0, 0, 0);
        for (int t = lane; t < n; t += 32) {
            const float4 x = ((const float4 *) (v + ((size_t) t * kheads + h / group) * d))[c];
            const float a = prob[t];
            acc.x += a * x.x; acc.y += a * x.y; acc.z += a * x.z; acc.w += a * x.w;
        }
        acc.x = warp_sum(acc.x); acc.y = warp_sum(acc.y); acc.z = warp_sum(acc.z); acc.w = warp_sum(acc.w);
        if (lane == 0) ((float4 *) (out + (size_t) h * d))[c] = acc;
    }
}

extern "C" __global__ void copy_f32(const float * __restrict__ src, float * __restrict__ dst, int n) {
    GRID_1D(n) dst[i] = src[i];
}

// The q and gate halves of the q projection: q (heads x d) stays in place, gate (heads x d) is gathered.
extern "C" __global__ void split_gate(const float * __restrict__ qg, float * __restrict__ gate, int heads, int d) {
    GRID_1D(heads * d) gate[i] = qg[(size_t) (i / d) * 2 * d + d + i % d];
}

// ---------------------------------------------------------------------------------------- per-layer embeddings

// gate[s] = sigmoid(signed sqrt of key[s].query[s] / sqrt(dim)); gated[s] = value * gate[s]. One block per stream.
extern "C" __global__ void ple_gate(const float * __restrict__ key, const float * __restrict__ query,
                                    const float * __restrict__ value, float * __restrict__ gated, int dim) {
    __shared__ float partial[32];
    const size_t base = (size_t) blockIdx.x * dim;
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
    for (int i = threadIdx.x; i < dim; i += blockDim.x) gated[base + i] = value[i] * g;
}

// hidden += gated + conv
extern "C" __global__ void add2(float * __restrict__ x, const float * __restrict__ a, const float * __restrict__ b, int n) {
    GRID_1D(n) x[i] += a[i] + b[i];
}

// ---------------------------------------------------------------------------------------- 4- and 5-bit dense

// IQ4's 16 non-linear levels.
static __device__ __constant__ float IQ4_LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// An integer 0..31 as a float without the slow integer-to-float conversion: 2^23 + v is exact.
static __device__ __forceinline__ float small_float(unsigned v) {
    return __uint_as_float(0x4B000000u | v) - 8388608.0f;
}

// One 32-bit word holds 8 weights, 4 bits each; with `hi`, a byte of fifth bits per 8 weights. w = scale * value + offset,
// where the value is the integer (Q4_K, Q5_K) or, with iq4, the level it indexes. Scale and offset are per 32 weights.
template <bool IQ4>
static __device__ __forceinline__ float nib_dot(unsigned w, unsigned high, const float * levels, float4 a, float4 b) {
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned n = (w >> (4 * j)) & 15u;
        v[j] = IQ4 ? levels[n] : small_float(n | (((high >> j) & 1u) << 4));
    }
    return v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
}

template <bool IQ4>
static __device__ void mv_nib_impl(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const float * __restrict__ scales,
                                   const float * __restrict__ offsets, const float * xs, const float * levels, float * __restrict__ out,
                                   int cols, int rows) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const unsigned * row = q + (size_t) r * (cols / 8);
        const unsigned char * high = hi ? hi + (size_t) r * (cols / 8) : nullptr;
        const float * s = scales + (size_t) r * (cols / 32);
        const float * o = offsets ? offsets + (size_t) r * (cols / 32) : nullptr;
        float sum = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < cols / 8; i += 32) {
            const unsigned w = row[i], h = high ? high[i] : 0u;
            const float4 a = ((const float4 *) xs)[2 * i], b = ((const float4 *) xs)[2 * i + 1];
            sum += s[i >> 2] * nib_dot<IQ4>(w, h, levels, a, b);
            if (o) sum += o[i >> 2] * (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w);
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

extern "C" __global__ void mv_nib(const unsigned * q, const unsigned char * hi, const float * scales, const float * offsets,
                                  const float * x, float * out, int cols, int rows, int iq4) {
    const float * __restrict__ xs = x;
    __shared__ float levels[16];
    if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];
    __syncthreads();
    if (iq4) mv_nib_impl<true>(q, hi, scales, offsets, xs, levels, out, cols, rows);
    else mv_nib_impl<false>(q, hi, scales, offsets, xs, levels, out, cols, rows);
}

extern "C" __global__ void dequant_nib(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const float * __restrict__ scales,
                                       const float * __restrict__ offsets, float * __restrict__ out, int n, int iq4) {
    GRID_1D(n) {
        const int word = i / 8, j = i % 8;
        const unsigned w = q[word], h = hi ? hi[word] : 0u;
        const unsigned nib = (w >> (4 * j)) & 15u;
        const float v = iq4 ? IQ4_LEVELS[nib] : small_float(nib | (((h >> j) & 1u) << 4));
        out[i] = scales[i / 32] * v + (offsets ? offsets[i / 32] : 0.0f);
    }
}

// ---------------------------------------------------------------------------------------- a few tokens at once

// The same matrices times up to 8 inputs (`stride` floats apart), reading each weight once. out[t * rows + r].
// Inputs are read from L2 rather than shared memory: 8 of them would not fit.
#define MANY 8




// ---------------------------------------------------------------------------------------- 6-bit dense (Q6_K)

// One word holds the low 4 bits of 8 weights; a 16-bit half-word their top 2 bits. w = scale * (value - 32), one scale per
// 16 weights (two per word pair).
static __device__ __forceinline__ void six_values(unsigned w, unsigned h, float s, float * v) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = s * (small_float(((w >> (4 * j)) & 15u) | (((h >> (2 * j)) & 3u) << 4)) - 32.0f);
}

// 256 Q6_K weights per warp iteration. Recreate the same FP32 scale as the loader.
struct CompactSix {
    float d;
    signed char sub[16];
};
static_assert(sizeof(CompactSix) == 20, "Q6 scale layout");
static __device__ __forceinline__ float six_scale(const float * s, size_t i) { return s[i]; }
static __device__ __forceinline__ float six_scale(const CompactSix * s, size_t i) {
    const CompactSix & b = s[i >> 4];
    return b.d * float(b.sub[i & 15]);
}

template <typename S>
static __device__ __forceinline__ void mv_six_impl(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const S * __restrict__ scales,
                                  const float * __restrict__ x, float * __restrict__ out, int cols, int rows) {
    // the input straight from L1/L2: copying it into shared memory first cost as much as the weights for short matrices
    const float * __restrict__ xs = x;
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const size_t words = (size_t) r * (cols / 8);
        float sum = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < cols / 8; i += 32) {
            float v[8];
            six_values(q[words + i], hi[words + i], six_scale(scales, (size_t) r * (cols / 16) + (i >> 1)), v);
            const float4 a = ((const float4 *) xs)[2 * i], b = ((const float4 *) xs)[2 * i + 1];
            sum += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}
extern "C" __global__ void mv_six(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const float * __restrict__ scales,
                                  const float * __restrict__ x, float * __restrict__ out, int cols, int rows) {
    mv_six_impl(q, hi, scales, x, out, cols, rows);
}
extern "C" __global__ void mv_compact(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const CompactSix * __restrict__ scales,
                                  const float * __restrict__ x, float * __restrict__ out, int cols, int rows) {
    mv_six_impl(q, hi, scales, x, out, cols, rows);
}


template <typename S>
static __device__ __forceinline__ void dequant_six_impl(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const S * __restrict__ scales,
                                       float * __restrict__ out, int n) {
    GRID_1D(n) {
        const int word = i / 8, j = i % 8;
        const unsigned v = ((q[word] >> (4 * j)) & 15u) | (((hi[word] >> (2 * j)) & 3u) << 4);
        out[i] = six_scale(scales, i / 16) * (small_float(v) - 32.0f);
    }
}
extern "C" __global__ void dequant_six(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const float * __restrict__ scales,
                                       float * __restrict__ out, int n) {
    dequant_six_impl(q, hi, scales, out, n);
}
extern "C" __global__ void dequant_compact(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const CompactSix * __restrict__ scales,
                                       float * __restrict__ out, int n) {
    dequant_six_impl(q, hi, scales, out, n);
}

// ---------------------------------------------------------------------------------------- fused steps (one token)

// DeltaNet convolution: writes this token's input into its history slot and convolves it with the 3 before (oldest first).
extern "C" __global__ void conv4_in(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ c,
                                    const float * __restrict__ cur, float * __restrict__ slot, const float * __restrict__ w,
                                    float * __restrict__ out, int n) {
    GRID_1D(n) {
        const float4 k = ((const float4 *) w)[i];
        const float x = cur[i];
        slot[i] = x;
        const float v = a[i] * k.x + b[i] * k.y + c[i] * k.z + x * k.w;
        out[i] = v / (1.0f + expf(-v));
    }
}

// The delta rule for one token with its gates and the q/k normalisation folded in. One warp per state row.
//   qkv: q (16 heads), k (16 heads), v (32 heads), 128 each; ba: 32 beta logits then 32 alpha logits.
extern "C" __global__ void delta_fused(float * __restrict__ state, const float * __restrict__ qkv, const float * __restrict__ ba,
                                       const float * __restrict__ dt, const float * __restrict__ a, float * __restrict__ out, float eps) {
    const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= 32 * 128) return;
    const int h = warp / 128, j = warp % 128, kh = h % 16;
    float4 qv = ((const float4 *) (qkv + kh * 128))[lane], kv = ((const float4 *) (qkv + 2048 + kh * 128))[lane];
    const float qn = rsqrtf(warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + eps);
    const float kn = rsqrtf(warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + eps);
    qv.x *= qn; qv.y *= qn; qv.z *= qn; qv.w *= qn;
    kv.x *= kn; kv.y *= kn; kv.z *= kn; kv.w *= kn;
    const float beta = 1.0f / (1.0f + expf(-ba[h]));
    const float z = ba[32 + h] + dt[h];
    const float g = expf((z > 20.0f ? z : log1pf(expf(z))) * a[h]);
    float4 * row = (float4 *) (state + ((size_t) h * 128 + j) * 128);
    float4 s = row[lane];
    s.x *= g; s.y *= g; s.z *= g; s.w *= g;
    const float sk = warp_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
    const float d = (qkv[4096 + h * 128 + j] - sk) * beta;
    s.x += d * kv.x; s.y += d * kv.y; s.z += d * kv.z; s.w += d * kv.w;
    row[lane] = s;
    const float o = warp_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
    if (lane == 0) out[h * 128 + j] = o * rsqrtf(128.0f);
}

// RMS norm per run of `group` values with a weight, then times sigmoid(z). One block per group.
extern "C" __global__ void rms_gate(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
                                    float * __restrict__ out, int group, int wlen, float eps) {
    __shared__ float partial[32];
    const float * g = x + (size_t) blockIdx.x * group;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) sum += g[i] * g[i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) total += partial[i];
    const float k = rsqrtf(total / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const size_t at = (size_t) blockIdx.x * group + i;
        out[at] = g[i] * k * w[at % wlen] / (1.0f + expf(-z[at]));
    }
}

// RMS norm per run of `group` values with a weight, then times silu(z) (Qwen3.5/3.6 attention gate). One block per group.
extern "C" __global__ void rms_silu(const float * __restrict__ x, const float * __restrict__ w, const float * __restrict__ z,
                                    float * __restrict__ out, int group, int wlen, float eps) {
    __shared__ float partial[32];
    const float * g = x + (size_t) blockIdx.x * group;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) sum += g[i] * g[i];
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) total += partial[i];
    const float k = rsqrtf(total / group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const size_t at = (size_t) blockIdx.x * group + i;
        const float zz = z[at];
        out[at] = g[i] * k * w[at % wlen] * zz / (1.0f + expf(-zz));
    }
}

// Standard residual add for Qwen3.5/3.6: res[i] += block[i], over n*2048 values.
extern "C" __global__ void add_res(float * __restrict__ res, const float * __restrict__ block, int n) {
    GRID_1D(n) res[i] += block[i];
}

// Qwen3.5/3.6 expert half end: block = routed + shared * sigmoid(pick), added once to the residual.
extern "C" __global__ void combine_plain(float * __restrict__ res, const float * __restrict__ routed, const float * __restrict__ shared,
                                         const float * __restrict__ pick, float * __restrict__ block,
                                         const float * __restrict__ routed2, const float * __restrict__ routed3) {
    GRID_1D(2048) {
        const float v = routed[i] + (routed2 ? routed2[i] : 0.0f) + (routed3 ? routed3[i] : 0.0f) + shared[i] / (1.0f + expf(-pick[0]));
        res[i] += v;
        block[i] = v;
    }
}

extern "C" __global__ void combine_plain_parts(float * __restrict__ res, const float * __restrict__ parts, const float * __restrict__ shared,
                                               const float * __restrict__ pick, float * __restrict__ block, unsigned present) {
    GRID_1D(2048) {
        float routed = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            if ((present >> e) & 1u) routed += parts[e * 2048 + i];
        const float v = routed + shared[i] / (1.0f + expf(-pick[0]));
        res[i] += v;
        block[i] = v;
    }
}

// The expert half's end: block = routed + shared * sigmoid(pick), added into every stream with its weight.
extern "C" __global__ void combine_moe(float * __restrict__ res, const float * __restrict__ routed, const float * __restrict__ shared,
                                       const float * __restrict__ pick, const float * __restrict__ inject, float * __restrict__ block,
                                       const float * __restrict__ routed2, const float * __restrict__ routed3) {
    GRID_1D(8192) {
        const int j = i % 2048;
        const float v = routed[j] + (routed2 ? routed2[j] : 0.0f) + (routed3 ? routed3[j] : 0.0f) + shared[j] / (1.0f + expf(-pick[0]));
        res[i] += v * 2.0f / (1.0f + expf(-inject[i / 2048]));
        if (i < 2048) block[i] = v;
    }
}

// As combine_moe, with the routed experts as 8 rows of `parts` (one per router rank), added in rank order: the same
// sum whichever experts were cached when they were computed.
extern "C" __global__ void combine_moe_parts(float * __restrict__ res, const float * __restrict__ parts, const float * __restrict__ shared,
                                             const float * __restrict__ pick, const float * __restrict__ inject, float * __restrict__ block,
                                             unsigned present) {
    GRID_1D(8192) {
        const int j = i % 2048;
        float routed = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e)
            if ((present >> e) & 1u) routed += parts[e * 2048 + j];   // (a rank left out by tail skip has no row)
        const float v = routed + shared[j] / (1.0f + expf(-pick[0]));
        res[i] += v * 2.0f / (1.0f + expf(-inject[i / 2048]));
        if (i < 2048) block[i] = v;
    }
}

// ---------------------------------------------------------------------------------------- fused hyper-connection mixer

// Mixer, first half. The down matrix (260 x 8192, 8-bit, a scale per 32) is split by stream: block (g, s) normalises
// stream s of the residual (RMS over its 2048 values, times w) and multiplies rows 8g .. 8g+7 by that quarter of the
// columns, one warp per row. lo_part[s * 260 + r] gets the partial sums; mix_up adds the 4 quarters. Blocks (0, s) keep
// the normalised stream in xn_out.
extern "C" __global__ void mix_down(const float * __restrict__ res, const float * __restrict__ w, const int * __restrict__ q,
                                    const float * __restrict__ scales, float * __restrict__ xn_out, float * __restrict__ lo_part,
                                    int rows, float eps) {
    __shared__ __align__(16) float xm[2048];
    __shared__ float sums[8];
    const int s = blockIdx.x % 4, group = blockIdx.x / 4, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float part = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        const float v = res[s * 2048 + i];
        xm[i] = v;
        part += v * v;
    }
    part = warp_sum(part);
    if (lane == 0) sums[warp] = part;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < (int) blockDim.x / 32; ++i) t += sums[i];
    const float k = rsqrtf(t / 2048.0f + eps);
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        const float v = xm[i] * k * w[s * 2048 + i];
        xm[i] = v;
        if (group == 0) xn_out[s * 2048 + i] = v;
    }
    __syncthreads();
    const int r = group * (blockDim.x / 32) + warp;
    if (r >= rows) return;
    const int * row = q + (size_t) r * 2048 + s * 512;
    const float * sc = scales + (size_t) r * 256 + s * 64;
    float sum = 0.0f;
    #pragma unroll
    for (int i = lane; i < 512; i += 32) {
        const int a = row[i];
        const float4 b = ((const float4 *) xm)[i];
        sum += sc[i >> 3] * ((float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y + (float) (int8_t) (a >> 16) * b.z + (float) (a >> 24) * b.w);
    }
    sum = warp_sum(sum);
    if (lane == 0) lo_part[s * rows + r] = sum;
}

// Mixer, second half: silu(lo / 4) for the first 256 down outputs (the last 4, / 4, are the streams' scatter weights), the
// 8-bit up matrix (8192 x 256), and the streams' mean of xn * sigmoid(gate). One warp per column j of the 2048: it computes
// rows j, 2048 + j, 4096 + j and 6144 + j, so the mean needs no second pass.
extern "C" __global__ void mix_up(const float * __restrict__ lo, const int * __restrict__ q, const float * __restrict__ scales,
                                  const float * __restrict__ xn, float * __restrict__ mixed, float * __restrict__ inject) {
    __shared__ __align__(16) float ls[256];
    // lo arrives as 4 partial sums of 260 (one per stream's quarter of the columns).
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const float v = (lo[i] + lo[260 + i] + lo[520 + i] + lo[780 + i]) * 0.25f;
        ls[i] = v / (1.0f + expf(-v));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        const int i = 256 + threadIdx.x;
        inject[threadIdx.x] = (lo[i] + lo[260 + i] + lo[520 + i] + lo[780 + i]) * 0.25f;
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; j < 2048; j += step) {
        float g[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t r = (size_t) s * 2048 + j;
            const int * row = q + r * 64;
            const float * sc = scales + r * 8;
            float sum = 0.0f;
            #pragma unroll
            for (int i = lane; i < 64; i += 32) {
                const int a = row[i];
                const float4 b = ((const float4 *) ls)[i];
                sum += sc[i >> 3] * ((float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y + (float) (int8_t) (a >> 16) * b.z + (float) (a >> 24) * b.w);
            }
            g[s] = warp_sum(sum);
        }
        if (lane == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) m += xn[s * 2048 + j] / (1.0f + expf(-g[s]));
            mixed[j] = m * 0.25f;
        }
    }
}

// mix_up for an up matrix in Q6_K (UD-IQ4_XS keeps its mixers' up projections in Q6_K): the same as mix_up, each lane
// decoding one word (8 weights) of the row's 32. S is float (a scale per 16) or CompactSix (the file's block scales).
template <typename S>
static __device__ void mix_up_six_impl(const float * __restrict__ lo, const unsigned * __restrict__ q, const unsigned short * __restrict__ hi,
                                       const S * __restrict__ scales, const float * __restrict__ xn, float * __restrict__ mixed,
                                       float * __restrict__ inject) {
    __shared__ __align__(16) float ls[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const float v = (lo[i] + lo[260 + i] + lo[520 + i] + lo[780 + i]) * 0.25f;
        ls[i] = v / (1.0f + expf(-v));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        const int i = 256 + threadIdx.x;
        inject[threadIdx.x] = (lo[i] + lo[260 + i] + lo[520 + i] + lo[780 + i]) * 0.25f;
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    const float4 a = ((const float4 *) ls)[2 * lane], b = ((const float4 *) ls)[2 * lane + 1];
    for (int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; j < 2048; j += step) {
        float g[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t r = (size_t) s * 2048 + j;
            float v[8];
            six_values(q[r * 32 + lane], hi[r * 32 + lane], six_scale(scales, r * 16 + (lane >> 1)), v);
            g[s] = warp_sum(v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w);
        }
        if (lane == 0) {
            float m = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) m += xn[s * 2048 + j] / (1.0f + expf(-g[s]));
            mixed[j] = m * 0.25f;
        }
    }
}

extern "C" __global__ void mix_up_six(const float * lo, const unsigned * q, const unsigned short * hi, const float * scales,
                                      const float * xn, float * mixed, float * inject) {
    mix_up_six_impl(lo, q, hi, scales, xn, mixed, inject);
}

extern "C" __global__ void mix_up_compact(const float * lo, const unsigned * q, const unsigned short * hi, const CompactSix * scales,
                                          const float * xn, float * mixed, float * inject) {
    mix_up_six_impl(lo, q, hi, scales, xn, mixed, inject);
}

// The shared expert's input half: h = silu(gate . x) * (up . x) for its 512 rows (8-bit, a scale per 32), and the gate
// weight pick . x (f32). One warp per row; the last warp task is the pick.
extern "C" __global__ void shared_in(const float * __restrict__ x, const int * __restrict__ gq, const float * __restrict__ gs,
                                     const int * __restrict__ uq, const float * __restrict__ us, const float * __restrict__ pick,
                                     float * __restrict__ h, float * __restrict__ pick_out) {
    __shared__ __align__(16) float xp[2048];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) ((float4 *) xp)[i] = ((const float4 *) x)[i];
    __syncthreads();
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r <= 512; r += step) {
        if (r == 512) {
            float sum = 0.0f;
            for (int i = lane; i < 512; i += 32) {
                const float4 a = ((const float4 *) pick)[i], b = ((const float4 *) xp)[i];
                sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
            sum = warp_sum(sum);
            if (lane == 0) pick_out[0] = sum;
            continue;
        }
        float g = 0.0f, u = 0.0f;
        for (int i = lane; i < 512; i += 32) {
            const float4 b = ((const float4 *) xp)[i];
            const int a = gq[(size_t) r * 512 + i], c = uq[(size_t) r * 512 + i];
            g += gs[(size_t) r * 64 + (i >> 3)] * ((float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y + (float) (int8_t) (a >> 16) * b.z + (float) (a >> 24) * b.w);
            u += us[(size_t) r * 64 + (i >> 3)] * ((float) (int8_t) c * b.x + (float) (int8_t) (c >> 8) * b.y + (float) (int8_t) (c >> 16) * b.z + (float) (c >> 24) * b.w);
        }
        g = warp_sum(g);
        u = warp_sum(u);
        if (lane == 0) h[r] = g / (1.0f + expf(-g)) * u;
    }
}

// shared_in for n tokens (1-4, MTP checks): x rows 2048 apart, h[t * 512 + r], pick_out[t]; each weight read once for
// all the tokens. Grid: 65 blocks of 256 (513 warp tasks).
extern "C" __global__ void shared_in_n(const float * __restrict__ x, const int * __restrict__ gq, const float * __restrict__ gs,
                                       const int * __restrict__ uq, const float * __restrict__ us, const float * __restrict__ pick,
                                       float * __restrict__ h, float * __restrict__ pick_out, int n) {
    __shared__ __align__(16) float xp[4][2048];
    for (int i = threadIdx.x; i < n * 512; i += blockDim.x) ((float4 *) xp[i / 512])[i % 512] = ((const float4 *) (x + (size_t) (i / 512) * 2048))[i % 512];
    __syncthreads();
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r <= 512; r += step) {
        if (r == 512) {
            float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int i = lane; i < 512; i += 32) {
                const float4 a = ((const float4 *) pick)[i];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (t < n) {
                        const float4 b = ((const float4 *) xp[t])[i];
                        sum[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n) {
                    const float v = warp_sum(sum[t]);
                    if (lane == 0) pick_out[t] = v;
                }
            }
            continue;
        }
        float g[4] = {0.0f, 0.0f, 0.0f, 0.0f}, u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = lane; i < 512; i += 32) {
            const int a = gq[(size_t) r * 512 + i], c = uq[(size_t) r * 512 + i];
            const float sg = gs[(size_t) r * 64 + (i >> 3)], su = us[(size_t) r * 64 + (i >> 3)];
            const float a0 = (float) (int8_t) a, a1 = (float) (int8_t) (a >> 8), a2 = (float) (int8_t) (a >> 16), a3 = (float) (a >> 24);
            const float c0 = (float) (int8_t) c, c1 = (float) (int8_t) (c >> 8), c2 = (float) (int8_t) (c >> 16), c3 = (float) (c >> 24);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < n) {
                    const float4 b = ((const float4 *) xp[t])[i];
                    g[t] += sg * (a0 * b.x + a1 * b.y + a2 * b.z + a3 * b.w);
                    u[t] += su * (c0 * b.x + c1 * b.y + c2 * b.z + c3 * b.w);
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n) {
                const float gt = warp_sum(g[t]), ut = warp_sum(u[t]);
                if (lane == 0) h[(size_t) t * 512 + r] = gt / (1.0f + expf(-gt)) * ut;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------- BF16 dense

static __device__ __forceinline__ float bf(unsigned short v) { return __uint_as_float((unsigned) v << 16); }

extern "C" __global__ void mv_bf16(const uint2 * __restrict__ w, const float * __restrict__ x, float * __restrict__ out, int cols, int rows) {
    // the input straight from L1/L2: copying it into shared memory first cost as much as the weights for short matrices
    const float * __restrict__ xs = x;
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const uint2 * row = w + (size_t) r * (cols / 4);
        float sum = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < cols / 4; i += 32) {
            const uint2 a = row[i];
            const float4 b = ((const float4 *) xs)[i];
            sum += bf(a.x & 0xffff) * b.x + bf(a.x >> 16) * b.y + bf(a.y & 0xffff) * b.z + bf(a.y >> 16) * b.w;
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}


extern "C" __global__ void dequant_bf16(const unsigned short * __restrict__ w, float * __restrict__ out, int n) {
    GRID_1D(n) out[i] = bf(w[i]);
}


// ---------------------------------------------------------------------------------------- a few tokens at once (v2)

// The same matrices times N inputs (N = 1..4), each weight decoded once and used N times. The inputs sit in dynamic
// shared memory, N rows of `cols`; out[k * rows + r].
template <int N>
static __device__ __forceinline__ void stage_n(float * xs, const float * __restrict__ x, int stride, int cols) {
    for (int k = 0; k < N; ++k)
        for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) ((float4 *) xs)[k * (cols / 4) + i] = ((const float4 *) (x + (size_t) k * stride))[i];
    __syncthreads();
}

template <int N>
static __device__ __forceinline__ void finish_n(float * acc, float * __restrict__ out, int rows, int r, int lane) {
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const float v = warp_sum(acc[k]);
        if (lane == 0) out[(size_t) k * rows + r] = v;
    }
}

template <int N>
static __device__ void mvn_q(const int * __restrict__ q, const float * __restrict__ scales, const float * __restrict__ offsets,
                             const float * xs, float * __restrict__ out, int cols, int rows, int bs) {
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32), per_row = cols / bs, shift = bs == 16 ? 2 : 3;
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += step) {
        const int * row = q + (size_t) r * (cols / 4);
        float acc[N] = {};
        for (int i = lane; i < cols / 4; i += 32) {
            const int a = row[i];
            const float s = scales[(size_t) r * per_row + (i >> shift)];
            const float o = offsets ? offsets[(size_t) r * per_row + (i >> shift)] : 0.0f;
            const float w0 = (float) (int8_t) a, w1 = (float) (int8_t) (a >> 8), w2 = (float) (int8_t) (a >> 16), w3 = (float) (a >> 24);
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float4 b = ((const float4 *) xs)[k * (cols / 4) + i];
                acc[k] += s * (w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w) + (offsets ? o * (b.x + b.y + b.z + b.w) : 0.0f);
            }
        }
        finish_n<N>(acc, out, rows, r, lane);
    }
}

template <int N, bool IQ4>
static __device__ void mvn_nib(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const float * __restrict__ scales,
                               const float * __restrict__ offsets, const float * xs, const float * levels, float * __restrict__ out,
                               int cols, int rows) {
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += step) {
        const unsigned * row = q + (size_t) r * (cols / 8);
        const unsigned char * high = hi ? hi + (size_t) r * (cols / 8) : nullptr;
        float acc[N] = {};
        #pragma unroll 4
        for (int i = lane; i < cols / 8; i += 32) {
            const unsigned w = row[i], h = high ? high[i] : 0u;
            const float s = scales[(size_t) r * (cols / 32) + (i >> 2)];
            const float o = offsets ? offsets[(size_t) r * (cols / 32) + (i >> 2)] : 0.0f;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned n = (w >> (4 * j)) & 15u;
                v[j] = IQ4 ? levels[n] : small_float(n | (((h >> j) & 1u) << 4));
            }
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float4 a = ((const float4 *) xs)[k * (cols / 4) + 2 * i], b = ((const float4 *) xs)[k * (cols / 4) + 2 * i + 1];
                const float dot = v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
                acc[k] += s * dot + (offsets ? o * (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w) : 0.0f);
            }
        }
        finish_n<N>(acc, out, rows, r, lane);
    }
}

// Q4_K/Q5_K only. Keep the two activation halves in separate contiguous
// warp stripes. The offset correction reuses the same eight-lane sum across
// all output rows. Preserve the distinct serial and batched FMA orders.
template<int N, bool Single, bool Five>
static __device__ __forceinline__ void staged_nib(const unsigned *q, const unsigned char *hi,
        const float *scales, const float *offsets, const float *x, int stride, float *out, int cols, int rows) {
    extern __shared__ __align__(16) float shared_x[];
    float4 *v = reinterpret_cast<float4 *>(shared_x);
    float *sums = shared_x + N * cols;
    const int words = cols / 8; // groups per vector
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const float4 *in = reinterpret_cast<const float4 *>(x + k * stride);
        for (int i = threadIdx.x; i < words; i += blockDim.x) {
            const float4 a = in[2*i], b = in[2*i+1];
            v[k * words + i] = a;
            v[(k+N) * words + i] = b;
            sums[k * words + i] = a.x+a.y+a.z+a.w+b.x+b.y+b.z+b.w;
        }
    }
    __syncthreads();
    const int lane = threadIdx.x % 32;
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
         r < rows; r += gridDim.x * (blockDim.x / 32)) {
        float acc[N] = {};
        #pragma unroll 2
        for (int i = lane; i < words; i += 32) {
            const size_t p = (size_t)r * words + i;
            const unsigned w = q[p], h = Five ? hi[p] : 0u;
            const float scale = scales[p >> 2], offset = offsets[p >> 2];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float dot = nib_dot<false>(w, h, nullptr, v[k*words+i], v[(k+N)*words+i]);
                if (Single) {
                    acc[k] += scale * dot;
                    acc[k] += offset * sums[k*words+i];
                } else {
                    acc[k] += __fmaf_rn(scale, dot, __fmul_rn(offset, sums[k*words+i]));
                }
            }
        }
        finish_n<N>(acc, out, rows, r, lane);
    }
}

#define STAGE_Q45(N,S) \
    if (hi) staged_nib<N,S,true>(q,hi,scales,offsets,x,stride,out,cols,rows); \
    else staged_nib<N,S,false>(q,hi,scales,offsets,x,stride,out,cols,rows)
extern "C" __global__ void mv_stage45(const unsigned *q, const unsigned char *hi, const float *scales,
        const float *offsets, const float *x, float *out, int cols, int rows, int) {
    const int stride = cols;
    STAGE_Q45(1,true);
}
#define STAGE_MANY(N) \
extern "C" __global__ void mv_stage45_n##N(const unsigned *q, const unsigned char *hi, const float *scales, \
        const float *offsets, const float *x, int stride, float *out, int cols, int rows, int) { \
    STAGE_Q45(N,false); \
}
STAGE_MANY(1)
STAGE_MANY(2)
STAGE_MANY(3)
STAGE_MANY(4)
#undef STAGE_MANY
#undef STAGE_Q45

template <int N, typename S>
static __device__ void mvn_six(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const S * __restrict__ scales,
                               const float * xs, float * __restrict__ out, int cols, int rows) {
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += step) {
        const size_t words = (size_t) r * (cols / 8);
        float acc[N] = {};
        #pragma unroll 4
        for (int i = lane; i < cols / 8; i += 32) {
            float v[8];
            six_values(q[words + i], hi[words + i], six_scale(scales, (size_t) r * (cols / 16) + (i >> 1)), v);
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float4 a = ((const float4 *) xs)[k * (cols / 4) + 2 * i], b = ((const float4 *) xs)[k * (cols / 4) + 2 * i + 1];
                acc[k] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
            }
        }
        finish_n<N>(acc, out, rows, r, lane);
    }
}

template <int N, bool HALF>
static __device__ void mvn_wide(const void * __restrict__ w, const float * xs, float * __restrict__ out, int cols, int rows) {
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += step) {
        float acc[N] = {};
        for (int i = lane; i < cols / 4; i += 32) {
            float4 a;
            if (HALF) {
                const uint2 h = ((const uint2 *) w)[(size_t) r * (cols / 4) + i];
                a = make_float4(bf(h.x & 0xffff), bf(h.x >> 16), bf(h.y & 0xffff), bf(h.y >> 16));
            } else {
                a = ((const float4 *) w)[(size_t) r * (cols / 4) + i];
            }
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float4 b = ((const float4 *) xs)[k * (cols / 4) + i];
                acc[k] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
        finish_n<N>(acc, out, rows, r, lane);
    }
}

// ---- register-blocked versions for 2-4 inputs (MTP checks): a warp takes RB rows at once and keeps each input's
// values for its lane in registers across them, so the inputs are read from shared memory once per RB rows instead of
// once per row. (One row per warp made 4 inputs cost 2-3.6x one; shared memory, not the weights, was the limit.)
#define RB 4

template <int N, int R = RB>
static __device__ void mvn_q_rb(const int * __restrict__ q, const float * __restrict__ scales, const float * __restrict__ offsets,
                                const float * xs, float * __restrict__ out, int cols, int rows, int bs, int xst) {
    const int lane = threadIdx.x % 32, warps = gridDim.x * (blockDim.x / 32), per_row = cols / bs, shift = bs == 16 ? 2 : 3;
    for (int r0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R; r0 < rows; r0 += warps * R) {
        float acc[R][N] = {};
        for (int i = lane; i < cols / 4; i += 32) {
            float4 x[N];
            float xsum[N];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                x[k] = ((const float4 *) (xs + (size_t) k * xst))[i];
                xsum[k] = x[k].x + x[k].y + x[k].z + x[k].w;
            }
            #pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const int r = r0 + rr;
                if (r >= rows) break;
                const int a = q[(size_t) r * (cols / 4) + i];
                const float s = scales[(size_t) r * per_row + (i >> shift)];
                const float o = offsets ? offsets[(size_t) r * per_row + (i >> shift)] : 0.0f;
                const float w0 = (float) (int8_t) a, w1 = (float) (int8_t) (a >> 8), w2 = (float) (int8_t) (a >> 16), w3 = (float) (a >> 24);
                #pragma unroll
                for (int k = 0; k < N; ++k)
                    acc[rr][k] += s * (w0 * x[k].x + w1 * x[k].y + w2 * x[k].z + w3 * x[k].w) + (offsets ? o * xsum[k] : 0.0f);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (r0 + rr >= rows) break;
            finish_n<N>(acc[rr], out, rows, r0 + rr, lane);
        }
    }
}

template <int N, typename S, int R = RB>
static __device__ void mvn_six_rb(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const S * __restrict__ scales,
                                  const float * xs, float * __restrict__ out, int cols, int rows, int xst) {
    const int lane = threadIdx.x % 32, warps = gridDim.x * (blockDim.x / 32), words = cols / 8;
    for (int r0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R; r0 < rows; r0 += warps * R) {
        float acc[R][N] = {};
        for (int i = lane; i < words; i += 32) {
            float4 xa[N], xb[N];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                xa[k] = ((const float4 *) (xs + (size_t) k * xst))[2 * i];
                xb[k] = ((const float4 *) (xs + (size_t) k * xst))[2 * i + 1];
            }
            #pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const int r = r0 + rr;
                if (r >= rows) break;
                const size_t p = (size_t) r * words + i;
                float v[8];
                six_values(q[p], hi[p], six_scale(scales, (size_t) r * (cols / 16) + (i >> 1)), v);
                #pragma unroll
                for (int k = 0; k < N; ++k)
                    acc[rr][k] += v[0] * xa[k].x + v[1] * xa[k].y + v[2] * xa[k].z + v[3] * xa[k].w
                                + v[4] * xb[k].x + v[5] * xb[k].y + v[6] * xb[k].z + v[7] * xb[k].w;
            }
        }
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (r0 + rr >= rows) break;
            finish_n<N>(acc[rr], out, rows, r0 + rr, lane);
        }
    }
}

#define MANY_KERNELS(N)                                                                                            \
    extern "C" __global__ void mv_q_n##N(const int * q, const float * scales, const float * offsets, const float * x, int stride, \
                                         float * out, int cols, int rows, int bs) {                                \
        extern __shared__ __align__(16) float xs[];                                                                \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        if (N > 1 && rows >= 2048) mvn_q_rb<N>(q, scales, offsets, xs, out, cols, rows, bs, cols);                                    \
        else mvn_q<N>(q, scales, offsets, xs, out, cols, rows, bs);                                                \
    }                                                                                                              \
    extern "C" __global__ void mv_nib_n##N(const unsigned * q, const unsigned char * hi, const float * scales,    \
                                           const float * offsets, const float * x, int stride, float * out, int cols, int rows, int iq4) { \
        extern __shared__ __align__(16) float xs[];                                                                \
        __shared__ float levels[16];                                                                               \
        if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];                                       \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        if (iq4) mvn_nib<N, true>(q, hi, scales, offsets, xs, levels, out, cols, rows);                            \
        else mvn_nib<N, false>(q, hi, scales, offsets, xs, levels, out, cols, rows);                               \
    }                                                                                                              \
    extern "C" __global__ void mv_six_n##N(const unsigned * q, const unsigned short * hi, const float * scales, const float * x, \
                                           int stride, float * out, int cols, int rows) {                          \
        extern __shared__ __align__(16) float xs[];                                                                \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        if (N > 1 && rows >= 2048) mvn_six_rb<N>(q, hi, scales, xs, out, cols, rows, cols);                                           \
        else mvn_six<N>(q, hi, scales, xs, out, cols, rows);                                                       \
    }                                                                                                              \
    extern "C" __global__ void mv_compact_n##N(const unsigned * q, const unsigned short * hi, const CompactSix * scales, const float * x, \
                                           int stride, float * out, int cols, int rows) {                          \
        extern __shared__ __align__(16) float xs[];                                                                \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        if (N > 1 && rows >= 2048) mvn_six_rb<N>(q, hi, scales, xs, out, cols, rows, cols);                                           \
        else mvn_six<N>(q, hi, scales, xs, out, cols, rows);                                                       \
    }                                                                                                              \
    extern "C" __global__ void mv_bf16_n##N(const uint2 * w, const float * x, int stride, float * out, int cols, int rows) { \
        extern __shared__ __align__(16) float xs[];                                                                \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        mvn_wide<N, true>(w, xs, out, cols, rows);                                                                 \
    }                                                                                                              \
    extern "C" __global__ void mv_f32_n##N(const float * w, const float * x, int stride, float * out, int cols, int rows) { \
        extern __shared__ __align__(16) float xs[];                                                                \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        mvn_wide<N, false>(w, xs, out, cols, rows);                                                                \
    }

MANY_KERNELS(1)
MANY_KERNELS(2)
MANY_KERNELS(3)
MANY_KERNELS(4)

// ---------------------------------------------------------------------------------------- weights straight to FP16
// The dequant kernels above, writing FP16 for the tensor cores (no f32 copy, no separate conversion).

extern "C" __global__ void dequant_h(const int8_t * __restrict__ q, const float * __restrict__ s, const float * __restrict__ o,
                                     __half * __restrict__ out, int n, int bs) {
    GRID_1D(n) out[i] = __float2half(s[i / bs] * q[i] + (o ? o[i / bs] : 0.0f));
}

extern "C" __global__ void dequant_nib_h(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const float * __restrict__ scales,
                                         const float * __restrict__ offsets, __half * __restrict__ out, int n, int iq4) {
    // 8 weights (one word) per thread, written as 16 bytes
    GRID_1D(n / 8) {
        const unsigned w = q[i], h = hi ? hi[i] : 0u;
        const float sc = scales[i / 4], of = offsets ? offsets[i / 4] : 0.0f;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned nib = (w >> (4 * j)) & 15u;
            v[j] = sc * (iq4 ? IQ4_LEVELS[nib] : small_float(nib | (((h >> j) & 1u) << 4))) + of;
        }
        uint4 o;
        o.x = pack_half2(v[0], v[1]); o.y = pack_half2(v[2], v[3]); o.z = pack_half2(v[4], v[5]); o.w = pack_half2(v[6], v[7]);
        ((uint4 *) out)[i] = o;
    }
}

// ---------------------------------------------------------------------------------------- compact 4- and 5-bit dense
// The nibble kernels above with the file's own block scales instead of an f32 scale (and offset) per 32 weights.
// Per 256 weights (32 words): Q4_K / Q5_K keep {d, dmin, 8 scale bytes, 8 min bytes} (24 bytes), IQ4_XS {d, 8 signed
// scales} (12 bytes). scale = d * sc and offset = -(dmin * m) are formed as the loader formed them, the sums in the
// same order, so every result is bit for bit the expanded kernels' (check-compact-dense compares them).
static __device__ __forceinline__ void nibc_scale(const unsigned char * __restrict__ p, size_t word, bool iq4, float & s, float & o) {
    const size_t sb = word >> 5;
    const int sub = (int) (word >> 2) & 7;
    if (iq4) {
        const unsigned char * b = p + sb * 12;
        s = *(const float *) b * (float) (int) (signed char) b[4 + sub];
        o = 0.0f;
    } else {
        const unsigned char * b = p + sb * 24;
        const float2 dm = *(const float2 *) b;
        s = dm.x * (float) b[8 + sub];
        o = -(dm.y * (float) b[16 + sub]);
    }
}

template <bool IQ4>
static __device__ void mv_nibc_impl(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const unsigned char * __restrict__ scales,
                                    const float * xs, const float * levels, float * __restrict__ out, int cols, int rows) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const unsigned * row = q + (size_t) r * (cols / 8);
        const unsigned char * high = hi ? hi + (size_t) r * (cols / 8) : nullptr;
        float sum = 0.0f;
        #pragma unroll 4
        for (int i = lane; i < cols / 8; i += 32) {
            const unsigned w = row[i], h = high ? high[i] : 0u;
            const float4 a = ((const float4 *) xs)[2 * i], b = ((const float4 *) xs)[2 * i + 1];
            float s, o;
            nibc_scale(scales, (size_t) r * (cols / 8) + i, IQ4, s, o);
            sum += s * nib_dot<IQ4>(w, h, levels, a, b);
            if (!IQ4) sum += o * (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w);
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

extern "C" __global__ void mv_nibc(const unsigned * q, const unsigned char * hi, const unsigned char * scales, const float * offsets,
                                   const float * x, float * out, int cols, int rows, int iq4) {
    const float * __restrict__ xs = x;
    __shared__ float levels[16];
    if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];
    __syncthreads();
    if (iq4) mv_nibc_impl<true>(q, hi, scales, xs, levels, out, cols, rows);
    else mv_nibc_impl<false>(q, hi, scales, xs, levels, out, cols, rows);
}

template <int N, bool IQ4>
static __device__ void mvn_nibc(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const unsigned char * __restrict__ scales,
                                const float * xs, const float * levels, float * __restrict__ out, int cols, int rows) {
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += step) {
        const unsigned * row = q + (size_t) r * (cols / 8);
        const unsigned char * high = hi ? hi + (size_t) r * (cols / 8) : nullptr;
        float acc[N] = {};
        #pragma unroll 4
        for (int i = lane; i < cols / 8; i += 32) {
            const unsigned w = row[i], h = high ? high[i] : 0u;
            float s, o;
            nibc_scale(scales, (size_t) r * (cols / 8) + i, IQ4, s, o);
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned n = (w >> (4 * j)) & 15u;
                v[j] = IQ4 ? levels[n] : small_float(n | (((h >> j) & 1u) << 4));
            }
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                const float4 a = ((const float4 *) xs)[k * (cols / 4) + 2 * i], b = ((const float4 *) xs)[k * (cols / 4) + 2 * i + 1];
                const float dot = v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
                acc[k] += s * dot + (!IQ4 ? o * (a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w) : 0.0f);
            }
        }
        finish_n<N>(acc, out, rows, r, lane);
    }
}

// mvn_nibc for 2-4 inputs, register-blocked like mvn_q_rb: RB rows per warp share each input's values in registers.
template <int N, bool IQ4, int R = RB>
static __device__ void mvn_nibc_rb(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const unsigned char * __restrict__ scales,
                                   const float * xs, const float * levels, float * __restrict__ out, int cols, int rows, int xst) {
    const int lane = threadIdx.x % 32, warps = gridDim.x * (blockDim.x / 32), words = cols / 8;
    for (int r0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R; r0 < rows; r0 += warps * R) {
        float acc[R][N] = {};
        for (int i = lane; i < words; i += 32) {
            float4 xa[N], xb[N];
            float xsum[N];
            #pragma unroll
            for (int k = 0; k < N; ++k) {
                xa[k] = ((const float4 *) (xs + (size_t) k * xst))[2 * i];
                xb[k] = ((const float4 *) (xs + (size_t) k * xst))[2 * i + 1];
                xsum[k] = xa[k].x + xa[k].y + xa[k].z + xa[k].w + xb[k].x + xb[k].y + xb[k].z + xb[k].w;
            }
            #pragma unroll
            for (int rr = 0; rr < R; ++rr) {
                const int r = r0 + rr;
                if (r >= rows) break;
                const size_t p = (size_t) r * words + i;
                const unsigned w = q[p], h = hi ? hi[p] : 0u;
                float s, o;
                nibc_scale(scales, p, IQ4, s, o);
                float v[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned n = (w >> (4 * j)) & 15u;
                    v[j] = IQ4 ? levels[n] : small_float(n | (((h >> j) & 1u) << 4));
                }
                #pragma unroll
                for (int k = 0; k < N; ++k) {
                    const float dot = v[0] * xa[k].x + v[1] * xa[k].y + v[2] * xa[k].z + v[3] * xa[k].w
                                    + v[4] * xb[k].x + v[5] * xb[k].y + v[6] * xb[k].z + v[7] * xb[k].w;
                    acc[rr][k] += s * dot + (!IQ4 ? o * xsum[k] : 0.0f);
                }
            }
        }
        #pragma unroll
        for (int rr = 0; rr < R; ++rr) {
            if (r0 + rr >= rows) break;
            finish_n<N>(acc[rr], out, rows, r0 + rr, lane);
        }
    }
}

#define NIBC_MANY(N)                                                                                               \
    extern "C" __global__ void mv_nibc_n##N(const unsigned * q, const unsigned char * hi, const unsigned char * scales, \
                                            const float * offsets, const float * x, int stride, float * out, int cols, int rows, int iq4) { \
        extern __shared__ __align__(16) float xs[];                                                                \
        __shared__ float levels[16];                                                                               \
        if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];                                       \
        stage_n<N>(xs, x, stride, cols);                                                                           \
        if (N > 1 && rows >= 2048 && iq4) mvn_nibc_rb<N, true>(q, hi, scales, xs, levels, out, cols, rows, cols);                        \
        else if (N > 1 && rows >= 2048) mvn_nibc_rb<N, false>(q, hi, scales, xs, levels, out, cols, rows, cols);                         \
        else if (iq4) mvn_nibc<N, true>(q, hi, scales, xs, levels, out, cols, rows);                               \
        else mvn_nibc<N, false>(q, hi, scales, xs, levels, out, cols, rows);                                       \
    }
NIBC_MANY(1)
NIBC_MANY(2)
NIBC_MANY(3)
NIBC_MANY(4)
#undef NIBC_MANY

// ---- the same products with the inputs read through L1 instead of staged in shared memory (no input copy per block,
// no shared-memory limit on occupancy or on how many inputs fit). Each output's arithmetic is that of the kernels above
// (bit-identical); R = 1 row a warp (measured fastest from DRAM, 2026-12-18), 2 for the tall Q6_K output head.
#define L1_KERNELS(N)                                                                                              \
    extern "C" __global__ void mv_q_l##N(const int * q, const float * scales, const float * offsets, const float * x, int stride, \
                                         float * out, int cols, int rows, int bs) {                                \
        mvn_q_rb<N, 1>(q, scales, offsets, x, out, cols, rows, bs, stride);                                        \
    }                                                                                                              \
    extern "C" __global__ void mv_compact_l##N(const unsigned * q, const unsigned short * hi, const CompactSix * scales, const float * x, \
                                               int stride, float * out, int cols, int rows) {                      \
        if (rows >= 1024) mvn_six_rb<N, CompactSix, 2>(q, hi, scales, x, out, cols, rows, stride);                 \
        else mvn_six_rb<N, CompactSix, 1>(q, hi, scales, x, out, cols, rows, stride);                              \
    }                                                                                                              \
    extern "C" __global__ void mv_nibc_l##N(const unsigned * q, const unsigned char * hi, const unsigned char * scales, \
                                            const float * offsets, const float * x, int stride, float * out, int cols, int rows, int iq4) { \
        __shared__ float levels[16];                                                                               \
        if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];                                       \
        __syncthreads();                                                                                           \
        if (iq4) mvn_nibc_rb<N, true, 1>(q, hi, scales, x, levels, out, cols, rows, stride);                       \
        else mvn_nibc_rb<N, false, 1>(q, hi, scales, x, levels, out, cols, rows, stride);                          \
    }
L1_KERNELS(1)
L1_KERNELS(2)
L1_KERNELS(3)
L1_KERNELS(4)
#undef L1_KERNELS

// Experiments: the L1 kernels with RR rows a warp whatever the height (suffix r<RR>).
#define L1_RR(N, RR)                                                                                               \
    extern "C" __global__ void mv_q_r##RR##_##N(const int * q, const float * scales, const float * offsets, const float * x, int stride, \
                                         float * out, int cols, int rows, int bs) {                                \
        mvn_q_rb<N, RR>(q, scales, offsets, x, out, cols, rows, bs, stride);                                       \
    }                                                                                                              \
    extern "C" __global__ void mv_compact_r##RR##_##N(const unsigned * q, const unsigned short * hi, const CompactSix * scales, const float * x, \
                                               int stride, float * out, int cols, int rows) {                      \
        mvn_six_rb<N, CompactSix, RR>(q, hi, scales, x, out, cols, rows, stride);                                  \
    }                                                                                                              \
    extern "C" __global__ void mv_nibc_r##RR##_##N(const unsigned * q, const unsigned char * hi, const unsigned char * scales, \
                                            const float * offsets, const float * x, int stride, float * out, int cols, int rows, int iq4) { \
        __shared__ float levels[16];                                                                               \
        if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];                                       \
        __syncthreads();                                                                                           \
        if (iq4) mvn_nibc_rb<N, true, RR>(q, hi, scales, x, levels, out, cols, rows, stride);                      \
        else mvn_nibc_rb<N, false, RR>(q, hi, scales, x, levels, out, cols, rows, stride);                         \
    }
#define L1_RR_ALL(RR) L1_RR(1, RR) L1_RR(2, RR) L1_RR(3, RR) L1_RR(4, RR)
L1_RR_ALL(1)
L1_RR_ALL(2)
L1_RR_ALL(8)
#undef L1_RR_ALL
#undef L1_RR

extern "C" __global__ void dequant_nibc(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const unsigned char * __restrict__ scales,
                                        const float * __restrict__ offsets, float * __restrict__ out, int n, int iq4) {
    GRID_1D(n) {
        const int word = i / 8, j = i % 8;
        const unsigned w = q[word], h = hi ? hi[word] : 0u;
        const unsigned nib = (w >> (4 * j)) & 15u;
        const float v = iq4 ? IQ4_LEVELS[nib] : small_float(nib | (((h >> j) & 1u) << 4));
        float s, o;
        nibc_scale(scales, word, iq4, s, o);
        out[i] = s * v + (!iq4 ? o : 0.0f);
    }
}

extern "C" __global__ void dequant_nibc_h(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const unsigned char * __restrict__ scales,
                                          const float * __restrict__ offsets, __half * __restrict__ out, int n, int iq4) {
    GRID_1D(n / 8) {
        const unsigned w = q[i], h = hi ? hi[i] : 0u;
        float sc, of;
        nibc_scale(scales, i, iq4, sc, of);
        if (iq4) of = 0.0f;
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned nib = (w >> (4 * j)) & 15u;
            v[j] = sc * (iq4 ? IQ4_LEVELS[nib] : small_float(nib | (((h >> j) & 1u) << 4))) + of;
        }
        uint4 o;
        o.x = pack_half2(v[0], v[1]); o.y = pack_half2(v[2], v[3]); o.z = pack_half2(v[4], v[5]); o.w = pack_half2(v[6], v[7]);
        ((uint4 *) out)[i] = o;
    }
}

template <typename S>
static __device__ __forceinline__ void dequant_six_h_impl(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const S * __restrict__ scales,
                                         __half * __restrict__ out, int n) {
    GRID_1D(n / 8) {
        const unsigned w = q[i], h = hi[i];
        const float sc = six_scale(scales, i / 2);
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = sc * (small_float(((w >> (4 * j)) & 15u) | (((h >> (2 * j)) & 3u) << 4)) - 32.0f);
        uint4 o;
        o.x = pack_half2(v[0], v[1]); o.y = pack_half2(v[2], v[3]); o.z = pack_half2(v[4], v[5]); o.w = pack_half2(v[6], v[7]);
        ((uint4 *) out)[i] = o;
    }
}
extern "C" __global__ void dequant_six_h(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const float * __restrict__ scales,
                                         __half * __restrict__ out, int n) {
    dequant_six_h_impl(q, hi, scales, out, n);
}
extern "C" __global__ void dequant_compact_h(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const CompactSix * __restrict__ scales,
                                         __half * __restrict__ out, int n) {
    dequant_six_h_impl(q, hi, scales, out, n);
}

extern "C" __global__ void dequant_bf16_h(const unsigned short * __restrict__ w, __half * __restrict__ out, int n) {
    GRID_1D(n) out[i] = __float2half(bf(w[i]));
}

// ---------------------------------------------------------------------------------------- one token, 16-byte loads
// The mv kernels above with each lane reading 4 words (16 bytes) at a time: twice to four times the bytes in flight per
// load instruction, the same sums per row (in a different order).

template <bool IQ4>
static __device__ void mv_nib_v_impl(const unsigned * __restrict__ q, const unsigned char * __restrict__ hi, const float * __restrict__ scales,
                                     const float * __restrict__ offsets, const float * xs, const float * levels, float * __restrict__ out,
                                     int cols, int rows) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), vec = cols / 32;
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const uint4 * row = (const uint4 *) (q + (size_t) r * (cols / 8));
        const unsigned * high = hi ? (const unsigned *) (hi + (size_t) r * (cols / 8)) : nullptr;
        const float * s = scales + (size_t) r * vec;
        const float * o = offsets ? offsets + (size_t) r * vec : nullptr;
        float sum = 0.0f;
        #pragma unroll 2
        for (int i = lane; i < vec; i += 32) {
            const uint4 w = row[i];
            const unsigned h = high ? high[i] : 0u;
            const float4 * xv = (const float4 *) xs + 8 * i;
            const unsigned ws[4] = {w.x, w.y, w.z, w.w};
            float d = 0.0f, t = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 a = xv[2 * k], b = xv[2 * k + 1];
                d += nib_dot<IQ4>(ws[k], (h >> (8 * k)) & 255u, levels, a, b);
                if (o) t += a.x + a.y + a.z + a.w + b.x + b.y + b.z + b.w;
            }
            sum += s[i] * d + (o ? o[i] * t : 0.0f);
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

extern "C" __global__ void mv_nib_v(const unsigned * q, const unsigned char * hi, const float * scales, const float * offsets,
                                    const float * x, float * out, int cols, int rows, int iq4) {
    __shared__ float levels[16];
    if (threadIdx.x < 16) levels[threadIdx.x] = IQ4_LEVELS[threadIdx.x];
    __syncthreads();
    if (iq4) mv_nib_v_impl<true>(q, hi, scales, offsets, x, levels, out, cols, rows);
    else mv_nib_v_impl<false>(q, hi, scales, offsets, x, levels, out, cols, rows);
}

extern "C" __global__ void mv_six_v(const unsigned * __restrict__ q, const unsigned short * __restrict__ hi, const float * __restrict__ scales,
                                    const float * __restrict__ x, float * __restrict__ out, int cols, int rows) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), vec = cols / 32;
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const uint4 * row = (const uint4 *) (q + (size_t) r * (cols / 8));
        const uint2 * high = (const uint2 *) (hi + (size_t) r * (cols / 8));
        const float2 * sc = (const float2 *) (scales + (size_t) r * (cols / 16));
        float sum = 0.0f;
        #pragma unroll 2
        for (int i = lane; i < vec; i += 32) {
            const uint4 w = row[i];
            const uint2 h = high[i];
            const float2 s = sc[i];
            const float4 * xv = (const float4 *) x + 8 * i;
            const unsigned ws[4] = {w.x, w.y, w.z, w.w}, hs[4] = {h.x & 0xffffu, h.x >> 16, h.y & 0xffffu, h.y >> 16};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v[8];
                six_values(ws[k], hs[k], k < 2 ? s.x : s.y, v);
                const float4 a = xv[2 * k], b = xv[2 * k + 1];
                sum += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
            }
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

extern "C" __global__ void mv_q_v(const int * __restrict__ q, const float * __restrict__ scales, const float * __restrict__ offsets,
                                  const float * __restrict__ x, float * __restrict__ out, int cols, int rows, int bs) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), per_row = cols / bs, shift = bs == 16 ? 2 : 3, vec = cols / 16;
    for (int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; r < rows; r += stride) {
        const int4 * row = (const int4 *) (q + (size_t) r * (cols / 4));
        const float * s = scales + (size_t) r * per_row;
        const float * o = offsets ? offsets + (size_t) r * per_row : nullptr;
        float sum = 0.0f;
        #pragma unroll 2
        for (int i = lane; i < vec; i += 32) {
            const int4 w = row[i];
            const int ws[4] = {w.x, w.y, w.z, w.w};
            const float4 * xv = (const float4 *) x + 4 * i;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int a = ws[k], j = 4 * i + k;
                const float4 b = xv[k];
                sum += s[j >> shift] * ((float) (int8_t) a * b.x + (float) (int8_t) (a >> 8) * b.y + (float) (int8_t) (a >> 16) * b.z + (float) (a >> 24) * b.w);
                if (o) sum += o[j >> shift] * (b.x + b.y + b.z + b.w);
            }
        }
        const float v = warp_sum(sum);
        if (lane == 0) out[r] = v;
    }
}

// Pulls `bytes` of weights into L2 ahead of use (decoding: the next layer's first matrices, while the GPU would
// otherwise wait for the CPU to choose this layer's experts). mode 0: prefetch hints; 1: loads that wait for the data.
extern "C" __global__ void l2_prefetch(const char * __restrict__ p, unsigned long long bytes, int mode, int * __restrict__ sink) {
    const unsigned long long lines = bytes / 128, stride = (unsigned long long) gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (unsigned long long i = (unsigned long long) blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += stride) {
        const char * a = p + i * 128;
        if (mode == 0) {
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(a));
        } else {
            unsigned v;
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(a));
            acc ^= v;
        }
    }
    if (acc == 0x9e3779b9u && sink) *sink = (int) acc;
}

// ---------------------------------------------------------------------------------------- mixers for a few tokens
// mix_down / mix_up for n tokens (1 to 4) at once, each weight read once: MTP's checks. res and xn rows are 8192 apart;
// lo_part[(t * 4 + s) * rows + r] the partial sums; lo[t * 260 + 256 + s] the streams' scatter weights (as the block
// path keeps them), mixed[t * 2048 + j].
#define MIXN 4
extern "C" __global__ void mix_down_n(const float * __restrict__ res, const float * __restrict__ w, const int * __restrict__ q,
                                      const float * __restrict__ scales, float * __restrict__ xn_out, float * __restrict__ lo_part,
                                      int rows, float eps, int n) {
    __shared__ __align__(16) float xm[MIXN][2048];
    __shared__ float sums[MIXN][8];
    const int s = blockIdx.x % 4, group = blockIdx.x / 4, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int t = 0; t < n; ++t) {
        float part = 0.0f;
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const float v = res[(size_t) t * 8192 + s * 2048 + i];
            xm[t][i] = v;
            part += v * v;
        }
        part = warp_sum(part);
        if (lane == 0) sums[t][warp] = part;
    }
    __syncthreads();
    for (int t = 0; t < n; ++t) {
        float tot = 0.0f;
        for (int i = 0; i < (int) blockDim.x / 32; ++i) tot += sums[t][i];
        const float k = rsqrtf(tot / 2048.0f + eps);
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const float v = xm[t][i] * k * w[s * 2048 + i];
            xm[t][i] = v;
            if (group == 0) xn_out[(size_t) t * 8192 + s * 2048 + i] = v;
        }
    }
    __syncthreads();
    const int r = group * (blockDim.x / 32) + warp;
    if (r >= rows) return;
    const int * row = q + (size_t) r * 2048 + s * 512;
    const float * sc = scales + (size_t) r * 256 + s * 64;
    float sum[MIXN] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 4
    for (int i = lane; i < 512; i += 32) {
        const int a = row[i];
        const float c = sc[i >> 3];
        const float w0 = (float) (int8_t) a * c, w1 = (float) (int8_t) (a >> 8) * c, w2 = (float) (int8_t) (a >> 16) * c, w3 = (float) (a >> 24) * c;
        #pragma unroll
        for (int t = 0; t < MIXN; ++t) {
            if (t < n) {
                const float4 b = ((const float4 *) xm[t])[i];
                sum[t] += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MIXN; ++t) {
        if (t < n) {
            const float v = warp_sum(sum[t]);
            if (lane == 0) lo_part[((size_t) t * 4 + s) * rows + r] = v;
        }
    }
}

// mix_down_n with 2 rows a warp (16 a block: half as many blocks normalise the same inputs) and the inputs of a lane
// kept in registers for both rows. Each row's sums are mix_down_n's (bit-identical). Grid: 4 * ceil(rows / 16).
extern "C" __global__ void mix_down_n2(const float * __restrict__ res, const float * __restrict__ w, const int * __restrict__ q,
                                       const float * __restrict__ scales, float * __restrict__ xn_out, float * __restrict__ lo_part,
                                       int rows, float eps, int n) {
    __shared__ __align__(16) float xm[MIXN][2048];
    __shared__ float sums[MIXN][8];
    const int s = blockIdx.x % 4, group = blockIdx.x / 4, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int t = 0; t < n; ++t) {
        float part = 0.0f;
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const float v = res[(size_t) t * 8192 + s * 2048 + i];
            xm[t][i] = v;
            part += v * v;
        }
        part = warp_sum(part);
        if (lane == 0) sums[t][warp] = part;
    }
    __syncthreads();
    for (int t = 0; t < n; ++t) {
        float tot = 0.0f;
        for (int i = 0; i < (int) blockDim.x / 32; ++i) tot += sums[t][i];
        const float k = rsqrtf(tot / 2048.0f + eps);
        for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
            const float v = xm[t][i] * k * w[s * 2048 + i];
            xm[t][i] = v;
            if (group == 0) xn_out[(size_t) t * 8192 + s * 2048 + i] = v;
        }
    }
    __syncthreads();
    const int r0 = (group * (blockDim.x / 32) + warp) * 2;
    if (r0 >= rows) return;
    const bool two = r0 + 1 < rows;
    const int * row0 = q + (size_t) r0 * 2048 + s * 512, * row1 = row0 + (two ? 2048 : 0);
    const float * sc0 = scales + (size_t) r0 * 256 + s * 64, * sc1 = sc0 + (two ? 256 : 0);
    float sum0[MIXN] = {0.0f, 0.0f, 0.0f, 0.0f}, sum1[MIXN] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 4
    for (int i = lane; i < 512; i += 32) {
        const int a = row0[i], a1 = row1[i];
        const float c = sc0[i >> 3], c1 = sc1[i >> 3];
        const float w0 = (float) (int8_t) a * c, w1 = (float) (int8_t) (a >> 8) * c, w2 = (float) (int8_t) (a >> 16) * c, w3 = (float) (a >> 24) * c;
        const float u0 = (float) (int8_t) a1 * c1, u1 = (float) (int8_t) (a1 >> 8) * c1, u2 = (float) (int8_t) (a1 >> 16) * c1, u3 = (float) (a1 >> 24) * c1;
        #pragma unroll
        for (int t = 0; t < MIXN; ++t) {
            if (t < n) {
                const float4 b = ((const float4 *) xm[t])[i];
                sum0[t] += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
                sum1[t] += u0 * b.x + u1 * b.y + u2 * b.z + u3 * b.w;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MIXN; ++t) {
        if (t < n) {
            const float v0 = warp_sum(sum0[t]), v1 = warp_sum(sum1[t]);
            if (lane == 0) {
                lo_part[((size_t) t * 4 + s) * rows + r0] = v0;
                if (two) lo_part[((size_t) t * 4 + s) * rows + r0 + 1] = v1;
            }
        }
    }
}

// mix_up for n tokens with a Q6_K up matrix, a lane per matrix row: lanes 4i .. 4i+3 take output column j = 8 * warp + i
// of the 4 streams, each lane the whole 256-long dot product of its row for every token (no shuffles in the products;
// the 4 streams' terms meet by 2 shuffles). The inputs are broadcast from shared memory. Grid: 2048 / 8 warps.
template <typename S>
static __device__ void mix_up_six_lanes_impl(const float * __restrict__ lo_part, const unsigned * __restrict__ q, const unsigned short * __restrict__ hi,
                                             const S * __restrict__ scales, const float * __restrict__ xn, float * __restrict__ mixed,
                                             float * __restrict__ lo, int n) {
    __shared__ __align__(16) float ls[MIXN][256];
    for (int i = threadIdx.x; i < n * 256; i += blockDim.x) {
        const int t = i / 256, k = i % 256;
        const float * p = lo_part + (size_t) t * 4 * 260;
        const float v = (p[k] + p[260 + k] + p[520 + k] + p[780 + k]) * 0.25f;
        ls[t][k] = v / (1.0f + expf(-v));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4 * n) {
        const int t = threadIdx.x / 4, k = 256 + threadIdx.x % 4;
        const float * p = lo_part + (size_t) t * 4 * 260;
        lo[t * 260 + k] = (p[k] + p[260 + k] + p[520 + k] + p[780 + k]) * 0.25f;
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, s = lane & 3;
    const int j = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8 + lane / 4;
    if (j >= 2048) return;
    const size_t r = (size_t) s * 2048 + j;
    const unsigned * qr = q + r * 32;
    const unsigned short * hr = hi + r * 32;
    float g[MIXN] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 2
    for (int w4 = 0; w4 < 8; ++w4) {
        const uint4 qq = ((const uint4 *) qr)[w4];
        const uint2 hh = ((const uint2 *) hr)[w4];
        const unsigned qw[4] = {qq.x, qq.y, qq.z, qq.w};
        const unsigned hw[4] = {hh.x & 0xffffu, hh.x >> 16, hh.y & 0xffffu, hh.y >> 16};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int w = 4 * w4 + k;
            float v[8];
            six_values(qw[k], hw[k], six_scale(scales, r * 16 + (w >> 1)), v);
            #pragma unroll
            for (int t = 0; t < MIXN; ++t) {
                if (t < n) {
                    const float4 a = ((const float4 *) ls[t])[2 * w], b = ((const float4 *) ls[t])[2 * w + 1];
                    g[t] += v[0] * a.x + v[1] * a.y + v[2] * a.z + v[3] * a.w + v[4] * b.x + v[5] * b.y + v[6] * b.z + v[7] * b.w;
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MIXN; ++t) {
        if (t < n) {
            float m = xn[(size_t) t * 8192 + s * 2048 + j] / (1.0f + expf(-g[t]));
            m += __shfl_xor_sync(0xffffffff, m, 1);
            m += __shfl_xor_sync(0xffffffff, m, 2);
            if (s == 0) mixed[(size_t) t * 2048 + j] = m * 0.25f;
        }
    }
}

extern "C" __global__ void mix_up_compact_lanes(const float * lo_part, const unsigned * q, const unsigned short * hi, const CompactSix * scales,
                                                const float * xn, float * mixed, float * lo, int n) {
    mix_up_six_lanes_impl(lo_part, q, hi, scales, xn, mixed, lo, n);
}
extern "C" __global__ void mix_up_six_lanes(const float * lo_part, const unsigned * q, const unsigned short * hi, const float * scales,
                                            const float * xn, float * mixed, float * lo, int n) {
    mix_up_six_lanes_impl(lo_part, q, hi, scales, xn, mixed, lo, n);
}

// mix_up_n for a Q6_K up matrix (UD-IQ4_XS), as mix_up_six for each token: every weight decoded once for the n tokens.
template <typename S>
static __device__ void mix_up_six_n_impl(const float * __restrict__ lo_part, const unsigned * __restrict__ q, const unsigned short * __restrict__ hi,
                                         const S * __restrict__ scales, const float * __restrict__ xn, float * __restrict__ mixed,
                                         float * __restrict__ lo, int n) {
    __shared__ __align__(16) float ls[MIXN][256];
    for (int i = threadIdx.x; i < n * 256; i += blockDim.x) {
        const int t = i / 256, k = i % 256;
        const float * p = lo_part + (size_t) t * 4 * 260;
        const float v = (p[k] + p[260 + k] + p[520 + k] + p[780 + k]) * 0.25f;
        ls[t][k] = v / (1.0f + expf(-v));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4 * n) {
        const int t = threadIdx.x / 4, k = 256 + threadIdx.x % 4;
        const float * p = lo_part + (size_t) t * 4 * 260;
        lo[t * 260 + k] = (p[k] + p[260 + k] + p[520 + k] + p[780 + k]) * 0.25f;
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    float4 a[MIXN], b[MIXN];
    #pragma unroll
    for (int t = 0; t < MIXN; ++t) {
        if (t < n) { a[t] = ((const float4 *) ls[t])[2 * lane]; b[t] = ((const float4 *) ls[t])[2 * lane + 1]; }
        else { a[t] = make_float4(0, 0, 0, 0); b[t] = a[t]; }
    }
    for (int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; j < 2048; j += step) {
        float g[MIXN][4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t r = (size_t) s * 2048 + j;
            float v[8];
            six_values(q[r * 32 + lane], hi[r * 32 + lane], six_scale(scales, r * 16 + (lane >> 1)), v);
            #pragma unroll
            for (int t = 0; t < MIXN; ++t)
                g[t][s] = t < n ? warp_sum(v[0] * a[t].x + v[1] * a[t].y + v[2] * a[t].z + v[3] * a[t].w + v[4] * b[t].x + v[5] * b[t].y + v[6] * b[t].z + v[7] * b[t].w) : 0.0f;
        }
        if (lane < n) {
            float m = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float gv = g[0][s];
                #pragma unroll
                for (int t = 1; t < MIXN; ++t) if (lane == t) gv = g[t][s];
                m += xn[(size_t) lane * 8192 + s * 2048 + j] / (1.0f + expf(-gv));
            }
            mixed[(size_t) lane * 2048 + j] = m * 0.25f;
        }
    }
}

extern "C" __global__ void mix_up_compact_n(const float * lo_part, const unsigned * q, const unsigned short * hi, const CompactSix * scales,
                                            const float * xn, float * mixed, float * lo, int n) {
    mix_up_six_n_impl(lo_part, q, hi, scales, xn, mixed, lo, n);
}
extern "C" __global__ void mix_up_six_n(const float * lo_part, const unsigned * q, const unsigned short * hi, const float * scales,
                                        const float * xn, float * mixed, float * lo, int n) {
    mix_up_six_n_impl(lo_part, q, hi, scales, xn, mixed, lo, n);
}

extern "C" __global__ void mix_up_n(const float * __restrict__ lo_part, const int * __restrict__ q, const float * __restrict__ scales,
                                    const float * __restrict__ xn, float * __restrict__ mixed, float * __restrict__ lo, int n) {
    __shared__ __align__(16) float ls[MIXN][256];
    for (int i = threadIdx.x; i < n * 256; i += blockDim.x) {
        const int t = i / 256, k = i % 256;
        const float * p = lo_part + (size_t) t * 4 * 260;
        const float v = (p[k] + p[260 + k] + p[520 + k] + p[780 + k]) * 0.25f;
        ls[t][k] = v / (1.0f + expf(-v));
    }
    if (blockIdx.x == 0 && threadIdx.x < 4 * n) {
        const int t = threadIdx.x / 4, k = 256 + threadIdx.x % 4;
        const float * p = lo_part + (size_t) t * 4 * 260;
        lo[t * 260 + k] = (p[k] + p[260 + k] + p[520 + k] + p[780 + k]) * 0.25f;
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, step = gridDim.x * (blockDim.x / 32);
    for (int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; j < 2048; j += step) {
        float g[MIXN][4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t r = (size_t) s * 2048 + j;
            const int * row = q + r * 64;
            const float * sc = scales + r * 8;
            float sum[MIXN] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int i = lane; i < 64; i += 32) {
                const int a = row[i];
                const float c = sc[i >> 3];
                const float w0 = (float) (int8_t) a * c, w1 = (float) (int8_t) (a >> 8) * c, w2 = (float) (int8_t) (a >> 16) * c, w3 = (float) (a >> 24) * c;
                #pragma unroll
                for (int t = 0; t < MIXN; ++t) {
                    if (t < n) {
                        const float4 b = ((const float4 *) ls[t])[i];
                        sum[t] += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < MIXN; ++t) g[t][s] = t < n ? warp_sum(sum[t]) : 0.0f;
        }
        if (lane < n) {
            float m = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                float gv = g[0][s];
                #pragma unroll
                for (int t = 1; t < MIXN; ++t) if (lane == t) gv = g[t][s];
                m += xn[(size_t) lane * 8192 + s * 2048 + j] / (1.0f + expf(-gv));
            }
            mixed[(size_t) lane * 2048 + j] = m * 0.25f;
        }
    }
}

// The verifier stores one contiguous checkpoint per accepted prefix.
// Each state has a whole number of 256-thread blocks of 16-byte vectors.
// A CTA cannot straddle two layers. Integer copies preserve all float bits.
extern "C" __global__ void restore_delta_slab(const uint4 * __restrict__ src,
                                              uint4 *const * __restrict__ dst, int vectors) {
    const int first = blockIdx.x * blockDim.x;
    const int layer = first / vectors;
    dst[layer][first - layer * vectors + threadIdx.x] = src[first + threadIdx.x];
}

