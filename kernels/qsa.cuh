// Long contexts: the key/value cache in FP16, and Qwen4's sparse attention (QSA) in its full-attention layers.
//
// QSA, as llama.cpp's qwen4exp runs it: the earlier tokens form blocks of 4; each complete block gets one indexer key
// (the mean of its members' raw indexer keys, RMS-normed, rotated to the position of its first member). A query scores
// every block it can see (blocks that end at or before it) with a 4-head "lightning indexer": the sum over heads of
// relu(q_h . k_block) / sqrt(128). It attends to the 512 best blocks (2048 tokens) and to its own unfinished block.
// While a query sees at most 512 blocks, that is every earlier token: plain attention.

#define QSA_DIM 128
#define QSA_HEADS 4
#define QSA_POOL 4
#define QSA_RING 8      // ring slots for raw keys (position q at q % QSA_RING); see engine.rs
#define QSA_TOP 512

extern "C" __global__ void f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    GRID_1D(n) dst[i] = __float2half(src[i]);
}

extern "C" __global__ void f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n) {
    GRID_1D(n) dst[i] = __half2float(src[i]);
}

// As attn_scores, with FP16 keys and the t-th attended token at cell cells[t] (cells null: cell t).
extern "C" __global__ void attn_scores_h(const float * __restrict__ q, const __half * __restrict__ k, const int * __restrict__ cells,
                                         float * __restrict__ scores, int heads, int group, int d, int qstride, int n, int cap) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), kheads = heads / group;
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < heads * n; w += stride) {
        const int h = w / n, t = w % n, cell = cells ? cells[t] : t;
        const float * a = q + (size_t) h * qstride;
        const uint2 * b = (const uint2 *) (k + ((size_t) cell * kheads + h / group) * d);
        float sum = 0.0f;
        for (int i = lane; i < d / 4; i += 32) {
            const float4 u = ((const float4 *) a)[i];
            const uint2 raw = b[i];
            const float2 v0 = __half22float2(*(const __half2 *) &raw.x), v1 = __half22float2(*(const __half2 *) &raw.y);
            sum += u.x * v0.x + u.y * v0.y + u.z * v1.x + u.w * v1.y;
        }
        sum = warp_sum(sum);
        if (lane == 0) scores[(size_t) h * cap + t] = sum * rsqrtf((float) d);
    }
}

// As attn_apply, with FP16 values and the same cell list.
extern "C" __global__ void attn_apply_h(const float * __restrict__ p, const __half * __restrict__ v, const int * __restrict__ cells,
                                        float * __restrict__ out, int heads, int group, int d, int n, int cap) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), kheads = heads / group, quads = d / 4;
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < heads * quads; w += stride) {
        const int h = w / quads, c = w % quads;
        const float * prob = p + (size_t) h * cap;
        float4 acc = make_float4(0, 0, 0, 0);
        for (int t = lane; t < n; t += 32) {
            const int cell = cells ? cells[t] : t;
            const uint2 raw = ((const uint2 *) (v + ((size_t) cell * kheads + h / group) * d))[c];
            const float2 x0 = __half22float2(*(const __half2 *) &raw.x), x1 = __half22float2(*(const __half2 *) &raw.y);
            const float a = prob[t];
            acc.x += a * x0.x; acc.y += a * x0.y; acc.z += a * x1.x; acc.w += a * x1.y;
        }
        acc.x = warp_sum(acc.x); acc.y = warp_sum(acc.y); acc.z = warp_sum(acc.z); acc.w = warp_sum(acc.w);
        if (lane == 0) ((float4 *) (out + (size_t) h * d))[c] = acc;
    }
}

// The indexer keys of the blocks completed by positions start .. end-1. raw[q - start] holds the raw key of position
// q in that range; earlier members come from the ring (position q at q % 4). One block of 128 threads per new block:
// mean of the 4 members, RMS norm times w, rotation of the first 64 dimensions to the first member's position.
extern "C" __global__ void qsa_pool(const float * __restrict__ raw, const float * __restrict__ ring, int start, int end,
                                    const float * __restrict__ w, __half * __restrict__ pooled, float eps, float base,
                                    const int * __restrict__ pos3) {
    __shared__ float v[QSA_DIM];
    __shared__ float partial[QSA_DIM / 32];
    // blocks j with 4j + 3 in [start, end): j from start / 4 to end / 4 - 1, one CUDA block each
    const int j = start / QSA_POOL + blockIdx.x;
    const int last = QSA_POOL * j + QSA_POOL - 1;
    if (last < start || last >= end) return;
    const int d = threadIdx.x;
    float s = 0.0f;
    #pragma unroll
    for (int m = 0; m < QSA_POOL; ++m) {
        const int q = QSA_POOL * j + m;
        s += q >= start ? raw[(size_t) (q - start) * QSA_DIM + d] : ring[(q % QSA_RING) * QSA_DIM + d];
    }
    s *= 1.0f / QSA_POOL;
    const float sq = warp_sum(s * s);
    if (d % 32 == 0) partial[d / 32] = sq;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < QSA_DIM / 32; ++i) tot += partial[i];
    v[d] = s * rsqrtf(tot / QSA_DIM + eps) * w[d];
    __syncthreads();
    float o = v[d];
    if (d < 64) {
        // the M-RoPE position (t, h, w) of the block's first member, sections as rope_mb
        const int p = d % 32, which = (p % 3 == 1) ? 1 : (p % 3 == 2 && p < 30) ? 2 : 0;
        const float theta = (float) pos3[3 * QSA_POOL * j + which] * powf(base, -2.0f * p / 64);
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float a = v[p], b = v[p + 32];
        o = d < 32 ? a * cs - b * sn : a * sn + b * cs;
    }
    pooled[(size_t) j * QSA_DIM + d] = __float2half(o);
}

// The ring keeps the raw keys of the last (up to 3) positions of an unfinished block: positions max(start, end-4) .. end-1.
extern "C" __global__ void qsa_ring(const float * __restrict__ raw, float * __restrict__ ring, int start, int end) {
    const int from = max(start, end - QSA_POOL);
    GRID_1D((end - from) * QSA_DIM) {
        const int q = from + i / QSA_DIM, d = i % QSA_DIM;
        ring[(q % QSA_RING) * QSA_DIM + d] = raw[(size_t) (q - start) * QSA_DIM + d];
    }
}

// One query's block scores: score[b] = sum_h relu(q_h . pooled[b]) / sqrt(128) for the nv visible blocks (FP16 keys).
// A warp per block: lane l holds dimensions 4l .. 4l + 3.
extern "C" __global__ void qsa_scores(const float * __restrict__ q, const __half * __restrict__ pooled, float * __restrict__ score, int nv) {
    // One grid row per query. The selector limits each row to its causal prefix.
    q += (size_t) blockIdx.y * QSA_HEADS * QSA_DIM;
    score += (size_t) blockIdx.y * nv;
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    float4 a[QSA_HEADS];
    #pragma unroll
    for (int h = 0; h < QSA_HEADS; ++h) a[h] = ((const float4 *) (q + h * QSA_DIM))[lane];
    for (int b = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; b < nv; b += stride) {
        const uint2 raw = ((const uint2 *) (pooled + (size_t) b * QSA_DIM))[lane];
        const float2 k0 = __half22float2(*(const __half2 *) &raw.x), k1 = __half22float2(*(const __half2 *) &raw.y);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < QSA_HEADS; ++h) total += fmaxf(warp_sum(a[h].x * k0.x + a[h].y * k0.y + a[h].z * k1.x + a[h].w * k1.y), 0.0f);
        if (lane == 0) score[b] = total * rsqrtf((float) QSA_DIM);
    }
}

// Many queries at once, from per-head dots computed by a matrix product: dots[(t * 4 + h) * stride + b]. Query t sits at
// position pos + t and sees (pos + t + 1) / 4 blocks; the others get -inf.
extern "C" __global__ void qsa_relu_sum(const float * __restrict__ dots, int stride, float * __restrict__ score, int count, int pos, int nb) {
    GRID_1D(count * nb) {
        const int t = i / nb, b = i % nb;
        const int nv = (pos + t + 1) / QSA_POOL;
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < QSA_HEADS; ++h) total += fmaxf(dots[((size_t) t * QSA_HEADS + h) * stride + b], 0.0f);
        score[(size_t) t * nb + b] = b < nv ? total * rsqrtf((float) QSA_DIM) : -INFINITY;
    }
}

static __device__ __forceinline__ unsigned qsa_scan(unsigned x, int lane) {
    #pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        unsigned lower = __shfl_up_sync(0xffffffffu, x, delta);
        if (lane >= delta) x += lower;
    }
    return x;
}

// Marks the QSA_TOP best visible blocks of each query (ties to the lower block): flags[t * nb + b] = 1. One thread block
// per query (any multiple of 32 threads up to 1024); nv = (pos + t + 1) / 4. Scores are sums of rectified values, so
// their bits order like the values. With `list` set, the kept blocks of query t are also written in order to
// list[t * QSA_TOP ..] when it sees more than QSA_TOP; flags may then be null.
template<bool Parallel>
static __device__ __forceinline__ void select_blocks(const float * __restrict__ score, unsigned char * __restrict__ flags, int nb, int pos,
                                      int * __restrict__ list) {
    __shared__ unsigned int hist[2048];
    __shared__ unsigned int sh_prefix, sh_need;
    __shared__ int w_gt[32], w_eq[32], w_ties[32], w_kept[32];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid % 32, wid = tid / 32, nw = blockDim.x / 32;
    const int nv = (pos + t + 1) / QSA_POOL;
    const unsigned int * s = (const unsigned int *) (score + (size_t) t * nb);
    unsigned char * f = flags ? flags + (size_t) t * nb : nullptr;
    if (nv <= QSA_TOP) {
        if (f) for (int b = tid; b < nb; b += blockDim.x) f[b] = b < nv;
        return;
    }
    // radix select: the value of the QSA_TOP-th largest, 11 + 11 + 10 bits from the top (bit 31 is always 0); lanes
    // with the same digit add their count with one atomic. Four loads are issued before they are used.
    unsigned int prefix = 0, mask = 0, need = QSA_TOP;
    #pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0, bits = pass == 2 ? 10 : 11, bins = 1 << bits;
        for (int i = tid; i < bins; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int base = tid - lane; base < nv; base += 4 * blockDim.x) {
            unsigned int v[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int b = base + k * blockDim.x + lane;
                v[k] = b < nv ? __ldg(s + b) : 0xffffffffu;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const bool m = v[k] != 0xffffffffu && (v[k] & mask) == prefix;
                const unsigned int active = __ballot_sync(0xffffffffu, m);
                if (m) {
                    const unsigned int d = (v[k] >> shift) & (bins - 1), same = __match_any_sync(active, d);
                    if (lane == __ffs(same) - 1) atomicAdd(&hist[d], __popc(same));
                }
            }
        }
        __syncthreads();
        if (Parallel) {
            // Sum 32 ranges concurrently, then locate the rank inside its
            // winning range with a second scan. Counts are exact integers.
            const int per = bins / 32;
            for (int group = wid; group < 32; group += nw) {
                int d = bins - 1 - group * per - lane;
                unsigned count = hist[d] + (per == 64 ? hist[d - 32] : 0);
                unsigned sum = __reduce_add_sync(0xffffffffu, count);
                if (lane == 0) w_gt[group] = sum;
            }
            __syncthreads();
            if (wid == 0) {
                unsigned end = qsa_scan(w_gt[lane], lane);
                int group = __ffs(__ballot_sync(0xffffffffu, end >= need)) - 1;
                unsigned above = __shfl_sync(0xffffffffu, end - w_gt[lane], group);
                int d = bins - 1 - group * per - lane * (per / 32);
                unsigned first = hist[d];
                unsigned count = first + (per == 64 ? hist[d - 1] : 0);
                unsigned before = above + qsa_scan(count, lane) - count;
                if (before < need && before + count >= need) {
                    bool second = before + first < need;
                    sh_prefix = prefix | ((unsigned)(d - int(second)) << shift);
                    sh_need = need - before - (second ? first : 0);
                }
            }
        } else if (tid < 32) {
            // lane l holds the l-th group of bins / 32 digits counted from the top
            const int per = bins / 32, top = bins - 1 - per * tid;
            unsigned int mine = 0;
            for (int k = 0; k < per; ++k) mine += hist[top - k];
            unsigned int above = mine;
            #pragma unroll
            for (int o = 1; o < 32; o *= 2) {
                const unsigned int y = __shfl_up_sync(0xffffffffu, above, o);
                if (tid >= o) above += y;
            }
            above -= mine;
            if (above < need && above + mine >= need) {
                unsigned int acc = above;
                int digit = top;
                for (int k = 0; k < per - 1; ++k, --digit) {
                    if (acc + hist[digit] >= need) break;
                    acc += hist[digit];
                }
                sh_prefix = prefix | ((unsigned int) digit << shift);
                sh_need = need - acc;
            }
        }
        __syncthreads();
        prefix = sh_prefix;
        need = sh_need;
        mask |= (unsigned int) (bins - 1) << shift;
        __syncthreads();
    }
    // Above the threshold: kept; at it: the first `need` in block order. Each warp takes a contiguous run of blocks and
    // walks it 32 at a time; first the counts per warp, then the ranks and positions.
    const int seg = (nv + 32 * nw - 1) / (32 * nw) * 32, b0 = min(nv, wid * seg), b1 = min(nv, b0 + seg);
    int gt = 0, eq = 0;
    for (int base = b0; base < b1; base += 128) {
        unsigned int v[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = base + 32 * k + lane;
            v[k] = b < b1 ? __ldg(s + b) : 0u;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const bool in = base + 32 * k + lane < b1;
            gt += __popc(__ballot_sync(0xffffffffu, in && v[k] > prefix));
            eq += __popc(__ballot_sync(0xffffffffu, in && v[k] == prefix));
        }
    }
    if (lane == 0) { w_gt[wid] = gt; w_eq[wid] = eq; }
    __syncthreads();
    if (Parallel && wid == 0) {
        int g = lane < nw ? w_gt[lane] : 0;
        int e = lane < nw ? w_eq[lane] : 0;
        int ties = qsa_scan(e, lane) - e;
        w_ties[lane] = ties;
        w_kept[lane] = qsa_scan(g, lane) - g + min(ties, (int)need);
    } else if (!Parallel && tid == 0) {
        int ties = 0, kept = 0;
        for (int w = 0; w < nw; ++w) {
            w_ties[w] = ties;
            w_kept[w] = kept;
            kept += w_gt[w] + max(0, min((int) need - ties, w_eq[w]));
            ties += w_eq[w];
        }
    }
    __syncthreads();
    int rank = w_ties[wid], at = w_kept[wid];
    int * out = list ? list + (size_t) t * QSA_TOP : nullptr;
    const unsigned int below = (1u << lane) - 1;
    for (int base = b0; base < b1; base += 32) {
        const int b = base + lane;
        const unsigned int v = b < b1 ? __ldg(s + b) : 0u;
        const bool is_eq = b < b1 && v == prefix;
        const unsigned int eqs = __ballot_sync(0xffffffffu, is_eq);
        const bool keep = b < b1 && (v > prefix || (is_eq && rank + __popc(eqs & below) < (int) need));
        const unsigned int keeps = __ballot_sync(0xffffffffu, keep);
        if (keep && out) out[at + __popc(keeps & below)] = b;
        if (f && b < b1) f[b] = keep;
        rank += __popc(eqs);
        at += __popc(keeps);
    }
    if (f) for (int b = nv + tid; b < nb; b += blockDim.x) f[b] = 0;
}

extern "C" __global__ void qsa_select(const float *score, unsigned char *flags, int nb, int pos, int *list) {
    select_blocks<false>(score, flags, nb, pos, list);
}

extern "C" __global__ void qsa_scan_select(const float *score, unsigned char *flags, int nb, int pos, int *list) {
    select_blocks<true>(score, flags, nb, pos, list);
}

// One query (at position pos) after qsa_select: its attended cells in order, the 4 cells of each kept block, then its own
// unfinished block. One block of 256 threads.
extern "C" __global__ void qsa_cells(const unsigned char * __restrict__ flags, int pos, int * __restrict__ cells) {
    __shared__ int counts[256];
    const int tid = threadIdx.x, nv = (pos + 1) / QSA_POOL;
    const int chunk = (nv + blockDim.x - 1) / blockDim.x, b0 = tid * chunk, b1 = min(nv, b0 + chunk);
    int mine = 0;
    for (int b = b0; b < b1; ++b) mine += flags[b];
    counts[tid] = mine;
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int i = 0; i < (int) blockDim.x; ++i) {
            const int c = counts[i];
            counts[i] = acc;
            acc += c;
        }
    }
    __syncthreads();
    int at = counts[tid] * QSA_POOL;
    for (int b = b0; b < b1; ++b) {
        if (flags[b]) {
            #pragma unroll
            for (int m = 0; m < QSA_POOL; ++m) cells[at + m] = QSA_POOL * b + m;
            at += QSA_POOL;
        }
    }
    if (tid == 0) {
        const int kept = min(nv, QSA_TOP) * QSA_POOL;
        for (int c = QSA_POOL * nv, k = 0; c <= pos; ++c, ++k) cells[kept + k] = c;
    }
}

// Prompt blocks: scores[(t * 16 + h) * cap + c] of query slice rows t (queries from + t of the block) to -inf where cell c
// lies in a visible block the query did not keep. flags rows are per block query.
extern "C" __global__ void qsa_mask(float * __restrict__ scores, const unsigned char * __restrict__ flags, int nb, int from, int pos,
                                    int cap, int count, int seen) {
    GRID_1D(count * 16 * seen) {
        const int c = i % seen, row = i / seen, t = row / 16;
        const int q = from + t, nv = (pos + q + 1) / QSA_POOL;
        if (nv > QSA_TOP && c < QSA_POOL * nv && !flags[(size_t) q * nb + c / QSA_POOL]) scores[(size_t) row * cap + c] = -INFINITY;
    }
}
