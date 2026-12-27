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

// The mixers' norm for prompt blocks: each row of `group` values (one stream of one token) RMS-normed and times w,
// written in FP16 for the down product, and the row's scale kept in rstd. One block of 256 threads per row.
extern "C" __global__ void rms_h(const float * __restrict__ x, const float * __restrict__ w, __half * __restrict__ out,
                                 float * __restrict__ rstd, int group, int wlen, float eps) {
    __shared__ float partial[8];
    const float * g = x + (size_t) blockIdx.x * group;
    float sum = 0.0f;
    for (int i = threadIdx.x * 4; i < group; i += blockDim.x * 4) {
        const float4 v = *(const float4 *) (g + i);
        sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i];
    const float k = rsqrtf(total / group + eps);
    if (threadIdx.x == 0) rstd[blockIdx.x] = k;
    const size_t base = (size_t) blockIdx.x * group;
    for (int i = threadIdx.x * 4; i < group; i += blockDim.x * 4) {
        const float4 v = *(const float4 *) (g + i);
        const float4 m = *(const float4 *) (w + (base + i) % wlen);
        uint2 o;
        o.x = pack_half2(v.x * k * m.x, v.y * k * m.y);
        o.y = pack_half2(v.z * k * m.z, v.w * k * m.w);
        *(uint2 *) (out + base + i) = o;
    }
}

// Keep both float4s per thread live through the same reduction as rms_h.
// This removes one full-width FP32 read at the mixer boundary. The scatter
// coefficient is shared by all 2048 features of one stream.
extern "C" __global__ void hc_combine_rms(float * __restrict__ res, const float * __restrict__ block,
        const float * __restrict__ lo, const float * __restrict__ w, __half * __restrict__ out,
        float * __restrict__ rstd, float eps) {
    __shared__ float partial[8];
    const int t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int base = blockIdx.x * 2048;
    const float den = 1.0f + expf(-lo[t*260 + 256+s]);
    float4 v[2];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = threadIdx.x*4 + i*1024;
        const float4 u = *(const float4 *)(block + t*2048 + j);
        float4 a = *(const float4 *)(res + base + j);
        a.x += u.x * 2.0f / den;
        a.y += u.y * 2.0f / den;
        a.z += u.z * 2.0f / den;
        a.w += u.w * 2.0f / den;
        v[i] = a;
        *(float4 *)(res + base + j) = a;
        sum += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
    }
    sum = warp_sum(sum);
    if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i];
    const float k = rsqrtf(total / 2048.0f + eps);
    if (threadIdx.x == 0) rstd[blockIdx.x] = k;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = threadIdx.x*4 + i*1024;
        const float4 m = *(const float4 *)(w + s*2048 + j);
        uint2 a;
        a.x = pack_half2(v[i].x*k*m.x, v[i].y*k*m.y);
        a.y = pack_half2(v[i].z*k*m.z, v[i].w*k*m.w);
        *(uint2 *)(out + base + j) = a;
    }
}

// hc_mixed_b from the residual and rms_h's scales instead of the normed copy.
extern "C" __global__ void hc_mixed_r(const float * __restrict__ res, const float * __restrict__ rstd, const float * __restrict__ w,
                                      const float * __restrict__ gate, float * __restrict__ out, int count) {
    GRID_1D(count * 2048) {
        const int t = i / 2048, j = i % 2048;
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int at = t * 8192 + s * 2048 + j;
            sum += res[at] * rstd[t * 4 + s] * w[s * 2048 + j] / (1.0f + expf(-gate[at]));
        }
        out[i] = sum * 0.25f;
    }
}

// A block's embeddings ([t][2048]) as the residual's 4 streams.
extern "C" __global__ void hc_spread(const float * __restrict__ src, float * __restrict__ res, int count) {
    GRID_1D(count * 8192) res[i] = src[(size_t) (i / 8192) * 2048 + i % 2048];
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

// Qwen3.5/3.6 gates from separate beta and alpha projections (each 32 values a token).
extern "C" __global__ void delta_gates35_b(const float * __restrict__ beta, const float * __restrict__ alpha,
                                           const float * __restrict__ dt, const float * __restrict__ a,
                                           float * __restrict__ gates, int count) {
    GRID_1D(count * 32) {
        const int t = i / 32, h = i % 32;
        gates[t * 64 + h] = 1.0f / (1.0f + expf(-beta[t * 32 + h]));
        const float z = alpha[t * 32 + h] + dt[h];
        const float softplus = z > 20.0f ? z : log1pf(expf(z));
        gates[t * 64 + 32 + h] = expf(softplus * a[h]);
    }
}

// The same delta rule with a state row held by a pair of threads (64 columns each, in registers): one shuffle per sum
// instead of five, 8192 threads in 64 blocks of 128 (a block: 64 rows of one head). The step is bound by memory
// latency, not arithmetic, so each block copies the inputs of the next DELTA_AHEAD tokens into shared memory
// (cp.async) while it works on this one. Sums are in a different order from the one-token kernel's.
#define DELTA_AHEAD 8
__device__ __forceinline__ void cp_async16(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void * smem, const void * gmem) {
    const unsigned a = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(a), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// With `save` set, the state after each token t < save_n is also written to save + t * save_stride (MTP: what to go
// back to when the drafts after token t are rejected).
extern "C" __global__ void __launch_bounds__(128) delta_rows_b(float * __restrict__ state, const float * __restrict__ qkv,
                                                              const float * __restrict__ gates, float * __restrict__ out, int count,
                                                              float * __restrict__ save, int save_n, long long save_stride) {
    // per token: k (32 float4), q (32), this block's 64 values (16), beta and g
    __shared__ __align__(16) float4 buf[DELTA_AHEAD][81];
    const int tid = threadIdx.x, gt = blockIdx.x * blockDim.x + tid;
    const int row = gt / 2, half = gt % 2, h = row / 128, kh = h % 16, r0 = (blockIdx.x * blockDim.x) / 2;
    auto issue = [&](int t) {
        if (t < count) {
            const float * x = qkv + (size_t) t * 8192;
            float4 * slot = buf[t % DELTA_AHEAD];
            if (tid < 32) cp_async16(slot + tid, x + 2048 + kh * 128 + 4 * tid);
            else if (tid < 64) cp_async16(slot + tid, x + kh * 128 + 4 * (tid - 32));
            else if (tid < 80) cp_async16(slot + tid, x + 4096 + r0 + 4 * (tid - 64));
            else if (tid == 80) cp_async4(&slot[80].x, gates + t * 64 + h);
            else if (tid == 81) cp_async4(&slot[80].y, gates + t * 64 + 32 + h);
        }
        cp_commit();
    };
    float4 s[16];
    float * srow = state + (size_t) row * 128 + half * 64;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = ((const float4 *) srow)[i];
    const float inv = rsqrtf(128.0f);
    #pragma unroll
    for (int t = 0; t < DELTA_AHEAD - 1; ++t) issue(t);
    for (int t = 0; t < count; ++t) {
        cp_wait<DELTA_AHEAD - 2>();
        __syncthreads();
        issue(t + DELTA_AHEAD - 1);
        const float4 * slot = buf[t % DELTA_AHEAD];
        const float4 * k4 = slot + half * 16, * q4 = slot + 32 + half * 16;
        const float v = ((const float *) (slot + 64))[row - r0], beta = slot[80].x, g = slot[80].y;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 k = k4[i];
            a0 = fmaf(s[i].x, k.x, a0); a1 = fmaf(s[i].y, k.y, a1); a2 = fmaf(s[i].z, k.z, a2); a3 = fmaf(s[i].w, k.w, a3);
        }
        float sk = (a0 + a1) + (a2 + a3);
        sk += __shfl_xor_sync(0xffffffffu, sk, 1);
        const float d = (v - g * sk) * beta;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 k = k4[i], q = q4[i];
            s[i].x = fmaf(s[i].x, g, d * k.x); s[i].y = fmaf(s[i].y, g, d * k.y);
            s[i].z = fmaf(s[i].z, g, d * k.z); s[i].w = fmaf(s[i].w, g, d * k.w);
            o0 = fmaf(s[i].x, q.x, o0); o1 = fmaf(s[i].y, q.y, o1); o2 = fmaf(s[i].z, q.z, o2); o3 = fmaf(s[i].w, q.w, o3);
        }
        float o = (o0 + o1) + (o2 + o3);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        if (half == 0) out[(size_t) t * 4096 + row] = o * inv;
        if (save && t < save_n) {
            float * sv = save + t * save_stride + (size_t) row * 128 + half * 64;
            #pragma unroll
            for (int i = 0; i < 16; ++i) ((float4 *) sv)[i] = s[i];
        }
    }
    cp_wait<0>();
    #pragma unroll
    for (int i = 0; i < 16; ++i) ((float4 *) srow)[i] = s[i];
}

// delta_rows_b for MTP checks (count <= 4): a state row held by 4 threads (32 columns each), twice the threads of
// delta_rows_b for more loads in flight; all the tokens' inputs copied to shared memory first. 128 threads = 32 rows
// of one head; 128 blocks. Sums in a different order from delta_rows_b's.
extern "C" __global__ void __launch_bounds__(128) delta_rows_c(float * __restrict__ state, const float * __restrict__ qkv,
                                                              const float * __restrict__ gates, float * __restrict__ out, int count,
                                                              float * __restrict__ save, int save_n, long long save_stride) {
    __shared__ __align__(16) float4 kq[4][64];
    __shared__ float vs[4][32], bg[4][2];
    const int tid = threadIdx.x, r0 = blockIdx.x * 32, row = r0 + tid / 4, part = tid % 4, h = r0 / 128, kh = h % 16;
    for (int i = tid; i < count * 64; i += blockDim.x) {
        const int t = i / 64, j = i % 64;
        const float * x = qkv + (size_t) t * 8192;
        kq[t][j] = j < 32 ? ((const float4 *) (x + 2048 + kh * 128))[j] : ((const float4 *) (x + kh * 128))[j - 32];
    }
    for (int i = tid; i < count * 32; i += blockDim.x) vs[i / 32][i % 32] = qkv[(size_t) (i / 32) * 8192 + 4096 + r0 + i % 32];
    if (tid < count) { bg[tid][0] = gates[tid * 64 + h]; bg[tid][1] = gates[tid * 64 + 32 + h]; }
    float4 s[8];
    float * srow = state + (size_t) row * 128 + part * 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = ((const float4 *) srow)[i];
    __syncthreads();
    const float inv = rsqrtf(128.0f);
    for (int t = 0; t < count; ++t) {
        const float4 * k4 = kq[t] + part * 8, * q4 = kq[t] + 32 + part * 8;
        const float v = vs[t][row - r0], beta = bg[t][0], g = bg[t][1];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 k = k4[i];
            a0 = fmaf(s[i].x, k.x, a0); a1 = fmaf(s[i].y, k.y, a1); a2 = fmaf(s[i].z, k.z, a2); a3 = fmaf(s[i].w, k.w, a3);
        }
        float sk = (a0 + a1) + (a2 + a3);
        sk += __shfl_xor_sync(0xffffffffu, sk, 1);
        sk += __shfl_xor_sync(0xffffffffu, sk, 2);
        const float d = (v - g * sk) * beta;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 k = k4[i], q = q4[i];
            s[i].x = fmaf(s[i].x, g, d * k.x); s[i].y = fmaf(s[i].y, g, d * k.y);
            s[i].z = fmaf(s[i].z, g, d * k.z); s[i].w = fmaf(s[i].w, g, d * k.w);
            o0 = fmaf(s[i].x, q.x, o0); o1 = fmaf(s[i].y, q.y, o1); o2 = fmaf(s[i].z, q.z, o2); o3 = fmaf(s[i].w, q.w, o3);
        }
        float o = (o0 + o1) + (o2 + o3);
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        if (part == 0) out[(size_t) t * 4096 + row] = o * inv;
        if (save && t < save_n) {
            float * sv = save + t * save_stride + (size_t) row * 128 + part * 32;
            #pragma unroll
            for (int i = 0; i < 8; ++i) ((float4 *) sv)[i] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) ((float4 *) srow)[i] = s[i];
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

// The current block already contains four-tap convolution inputs at
// stride 12288. Negative positions read the previous block's ring.
// The ring is updated separately after all readers are finished.
extern "C" __global__ void conv_strided(const float * __restrict__ x, const float * __restrict__ ring,
        const float * __restrict__ w, float * __restrict__ out, int pos, int slots, int count) {
    GRID_1D(count * 8192) {
        const int t = i / 8192, j = i % 8192;
        const float4 k = ((const float4 *) w)[j];
        float a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int s = t + r - 3;
            a[r] = s >= 0 ? x[s * 12288 + j] : ring[((pos + s + slots) % slots) * 8192 + j];
        }
        const float v = a[0] * k.x + a[1] * k.y + a[2] * k.z + a[3] * k.w;
        out[i] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void conv_save(const float * __restrict__ x, float * __restrict__ ring,
                                     int pos, int slots, int count) {
    GRID_1D(min(count, 4) * 8192) {
        const int t = count - 1 - i / 8192, j = i % 8192;
        ring[((pos + t) % slots) * 8192 + j] = x[t * 12288 + j];
    }
}

// conv_strided, conv_save and l2norm_b in one kernel (bit-identical to the three): a warp per run of 128 of a token's
// 8192 values (lane l takes l, l + 32, l + 64, l + 96, the order l2norm_b sums in); the q and k runs (the first 32) are
// normalised. Grid: count * 64 warps.
extern "C" __global__ void conv_l2_b(const float * __restrict__ x, float * __restrict__ ring, const float * __restrict__ w,
                                     float * __restrict__ out, int pos, int slots, int count, float eps) {
    const int wid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (wid >= count * 64) return;
    const int t = wid / 64, run = wid % 64;
    float v[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int j = run * 128 + lane + 32 * m;
        const float4 k = ((const float4 *) w)[j];
        float a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int s = t + r - 3;
            a[r] = s >= 0 ? x[s * 12288 + j] : ring[((pos + s + slots) % slots) * 8192 + j];
        }
        const float c = a[0] * k.x + a[1] * k.y + a[2] * k.z + a[3] * k.w;
        v[m] = c / (1.0f + expf(-c));
    }
    if (run < 32) {
        float sum = 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) sum += v[m] * v[m];
        const float k = rsqrtf(warp_sum(sum) + eps);
        #pragma unroll
        for (int m = 0; m < 4; ++m) v[m] *= k;
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) out[(size_t) t * 8192 + run * 128 + lane + 32 * m] = v[m];
    // the newest (up to 4) inputs into the ring, after every read of it in this grid: the slots differ (the ring holds
    // twice the 3 a token reads back), so no read here sees a write
    if (t >= count - 4) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int j = run * 128 + lane + 32 * m;
            ring[((pos + t) % slots) * 8192 + j] = x[t * 12288 + j];
        }
    }
}

// Qwen3.5/3.6 variant: the convolution inputs are contiguous at 8192 a token (the gate z lives elsewhere).
extern "C" __global__ void conv_l2_35(const float * __restrict__ x, float * __restrict__ ring, const float * __restrict__ w,
                                      float * __restrict__ out, int pos, int slots, int count, float eps) {
    const int wid = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (wid >= count * 64) return;
    const int t = wid / 64, run = wid % 64;
    float v[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int j = run * 128 + lane + 32 * m;
        const float4 k = ((const float4 *) w)[j];
        float a[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int s = t + r - 3;
            a[r] = s >= 0 ? x[s * 8192 + j] : ring[((pos + s + slots) % slots) * 8192 + j];
        }
        const float c = a[0] * k.x + a[1] * k.y + a[2] * k.z + a[3] * k.w;
        v[m] = c / (1.0f + expf(-c));
    }
    if (run < 32) {
        float sum = 0.0f;
        #pragma unroll
        for (int m = 0; m < 4; ++m) sum += v[m] * v[m];
        const float k = rsqrtf(warp_sum(sum) + eps);
        #pragma unroll
        for (int m = 0; m < 4; ++m) v[m] *= k;
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) out[(size_t) t * 8192 + run * 128 + lane + 32 * m] = v[m];
    if (t >= count - 4) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int j = run * 128 + lane + 32 * m;
            ring[((pos + t) % slots) * 8192 + j] = x[t * 8192 + j];
        }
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

// The delta rule over all tokens of the block: a warp keeps DELTA_ROWS state rows in registers and walks the tokens,
// loading the next token's inputs while it works on this one. Each row's sums are formed in the same order as the
// one-token kernel's.
#define DELTA_ROWS 4
extern "C" __global__ void delta_step_b(float * __restrict__ state, const float * __restrict__ qkv, const float * __restrict__ gates,
                                        float * __restrict__ out, int count) {
    const int warp = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    constexpr int R = DELTA_ROWS, PER_HEAD = 128 / R;
    if (warp >= 32 * PER_HEAD) return;
    const int h = warp / PER_HEAD, j0 = (warp % PER_HEAD) * R, kh = h % 16;
    float4 s[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) s[r] = ((const float4 *) (state + ((size_t) h * 128 + j0 + r) * 128))[lane];
    float4 qv, kv;
    float v[R], beta, g;
    auto load = [&](int t, float4 & q_, float4 & k_, float * v_, float & b_, float & g_) {
        const float * x = qkv + (size_t) t * 8192;
        q_ = ((const float4 *) (x + kh * 128))[lane];
        k_ = ((const float4 *) (x + 2048 + kh * 128))[lane];
        #pragma unroll
        for (int r = 0; r < R; ++r) v_[r] = x[4096 + h * 128 + j0 + r];
        b_ = gates[t * 64 + h];
        g_ = gates[t * 64 + 32 + h];
    };
    if (count > 0) load(0, qv, kv, v, beta, g);
    for (int t = 0; t < count; ++t) {
        float4 qn = qv, kn = kv;
        float vn[R], bn = beta, gn = g;
        #pragma unroll
        for (int r = 0; r < R; ++r) vn[r] = v[r];
        if (t + 1 < count) load(t + 1, qn, kn, vn, bn, gn);
        float sk[R], o[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            s[r].x *= g; s[r].y *= g; s[r].z *= g; s[r].w *= g;
            sk[r] = s[r].x * kv.x + s[r].y * kv.y + s[r].z * kv.z + s[r].w * kv.w;
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r) sk[r] += __shfl_xor_sync(0xffffffffu, sk[r], m);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float d = (v[r] - sk[r]) * beta;
            s[r].x += d * kv.x; s[r].y += d * kv.y; s[r].z += d * kv.z; s[r].w += d * kv.w;
            o[r] = s[r].x * qv.x + s[r].y * qv.y + s[r].z * qv.z + s[r].w * qv.w;
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            #pragma unroll
            for (int r = 0; r < R; ++r) o[r] += __shfl_xor_sync(0xffffffffu, o[r], m);
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (lane == r) out[(size_t) t * 4096 + h * 128 + j0 + r] = o[r] * rsqrtf(128.0f);
        }
        qv = qn; kv = kn; beta = bn; g = gn;
        #pragma unroll
        for (int r = 0; r < R; ++r) v[r] = vn[r];
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) ((float4 *) (state + ((size_t) h * 128 + j0 + r) * 128))[lane] = s[r];
}

// out[t][r] = sum over `splits` partial products P[s][t][r] (rows_p apart), for r < rows.
extern "C" __global__ void sum_splits(const float * __restrict__ parts, int splits, int rows_p, int rows, float * __restrict__ out, int count) {
    GRID_1D(count * rows) {
        const int t = i / rows, r = i % rows;
        float sum = 0.0f;
        for (int s = 0; s < splits; ++s) sum += parts[((size_t) s * count + t) * rows_p + r];
        out[i] = sum;
    }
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

// FP16 copies for the tensor-core matrix products of prompt processing, padded with zeros to sizes the tensor cores
// take (multiples of 8): a rows x cols matrix into rows_p x cols_p.
extern "C" __global__ void to_half(const float * __restrict__ x, int rows, int cols, __half * __restrict__ out, int rows_p, int cols_p) {
    GRID_1D(rows_p * cols_p) {
        const int r = i / cols_p, c = i % cols_p;
        out[i] = __float2half(r < rows && c < cols ? x[(size_t) r * cols + c] : 0.0f);
    }
}

// count rows of `cols` floats, `stride` apart, into a packed FP16 [count][cols_p]
extern "C" __global__ void rows_to_half(const float * __restrict__ x, int stride, int cols, __half * __restrict__ out, int count, int cols_p) {
    GRID_1D(count * cols_p) {
        const int t = i / cols_p, c = i % cols_p;
        out[i] = __float2half(c < cols ? x[(size_t) t * stride + c] : 0.0f);
    }
}

// Routing of a prompt block on the GPU: one warp per token picks the 8 largest of its 256 router scores (ties to the
// lower expert) and their softmax weights, renormalised over the eight, in the order of the CPU's `moe::route`.
extern "C" __global__ void route_topk_b(const float * __restrict__ logits, int * __restrict__ ids, float * __restrict__ scores, int count) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (warp >= count) return;
    const float * l = logits + (size_t) warp * 256;
    float v[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = l[lane + 32 * i];
    float top[8];
    int idx[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best = -INFINITY;
        int bi = 1 << 30;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best) { best = v[i]; bi = lane + 32 * i; }
        }
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        top[k] = best;
        idx[k] = bi;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (lane + 32 * i == bi) v[i] = -INFINITY;
        }
    }
    if (lane == 0) {
        float e[8], sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { e[k] = expf(top[k] - top[0]); sum += e[k]; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ids[warp * 8 + k] = idx[k];
            scores[warp * 8 + k] = e[k] / sum;
        }
    }
}

// Groups a block's (token, slot) pairs by expert into jobs of at most 64 pairs, as the CPU does for smaller blocks:
// job tables (gate words, gate scales, up words, up scales, down words, down scales; jmax apart), job starts
// (jmax + 1, empty jobs at the end) and the pairs in job order. experts: per expert, its three slot addresses.
// One block of 1024 threads.
extern "C" __global__ void group_b(const int * __restrict__ ids, int pairs_n, const unsigned long long * __restrict__ experts,
                                   unsigned long long words_bytes, unsigned long long * __restrict__ tables, int jmax,
                                   int * __restrict__ starts, int * __restrict__ pairs, int per) {
    __shared__ int count[256], first_pair[256], first_job[256], fill[256], jobs;
    for (int e = threadIdx.x; e < 256; e += blockDim.x) { count[e] = 0; fill[e] = 0; }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs_n; p += blockDim.x) atomicAdd(&count[ids[p]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int pp = 0, jj = 0;
        for (int e = 0; e < 256; ++e) {
            first_pair[e] = pp;
            first_job[e] = jj;
            pp += count[e];
            jj += (count[e] + per - 1) / per;
        }
        jobs = jj;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < pairs_n; p += blockDim.x) {
        const int e = ids[p];
        pairs[first_pair[e] + atomicAdd(&fill[e], 1)] = p;
    }
    for (int e = threadIdx.x; e < 256; e += blockDim.x) {
        const int chunks = (count[e] + per - 1) / per;
        for (int q = 0; q < chunks; ++q) {
            const int job = first_job[e] + q;
            starts[job] = first_pair[e] + per * q;
            #pragma unroll
            for (int m = 0; m < 3; ++m) {
                tables[(2 * m) * jmax + job] = experts[e * 3 + m];
                tables[(2 * m + 1) * jmax + job] = experts[e * 3 + m] + words_bytes;
            }
        }
    }
    for (int job = jobs + threadIdx.x; job <= jmax; job += blockDim.x) starts[job] = pairs_n;
}


// MTP: each token's draft-layer input per stream, [e_norm (2048), h_norm of that stream (2048)]: out[(t * 4 + s) * 4096 + j].
extern "C" __global__ void mtp_concat(const float * __restrict__ e, const float * __restrict__ h, float * __restrict__ out, int count) {
    GRID_1D(count * 4 * 4096) {
        const int j = i % 4096, ts = i / 4096, t = ts / 4, st = ts % 4;
        out[i] = j < 2048 ? e[(size_t) t * 2048 + j] : h[(size_t) t * 8192 + st * 2048 + (j - 2048)];
    }
}

// MTP: out[j] = sum_k w[k] * parts[k * n + j] for the k experts.
extern "C" __global__ void mtp_wsum(const float * __restrict__ parts, const float * __restrict__ w, float * __restrict__ out, int k, int n) {
    GRID_1D(n) {
        float v = 0.0f;
        for (int e = 0; e < k; ++e) v += w[e] * parts[(size_t) e * n + i];
        out[i] = v;
    }
}
