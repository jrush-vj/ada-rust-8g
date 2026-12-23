// Long contexts beyond the GPU window: the key/value cache in two tiers.
//
// The GPU keeps the last W positions in FP16 (a ring: position c at slot c % W). Every position is also written to
// page-locked host memory, 8 bits per value (q8_0: blocks of 32 with an FP16 scale), which the GPU reads over PCIe:
//   - decoding gathers the cells a token attends to (QSA keeps 2048 of them) into a small FP16 buffer;
//   - a prompt block stages every earlier position of a layer in FP16 before its attention.
// Host row per (cell, key head): 256 int8 then 8 FP16 scales, KV_ROW bytes.

#ifdef ADA_HOST_BITS
#include "kv_compact.cuh"
#else
#define KV_ROW 272

// One warp: 256 floats -> one q8 row.
__device__ __forceinline__ void host_put(const float * __restrict__ x, unsigned char * __restrict__ row, int lane, int /*isv*/) {
    const float4 a = ((const float4 *) x)[2 * lane], b = ((const float4 *) x)[2 * lane + 1];
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                    fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const __half dh = __float2half(m / 127.0f);
    const float d = __half2float(dh), inv = d > 0.0f ? 1.0f / d : 0.0f;
    auto q = [&](float v) -> unsigned { return (unsigned) (unsigned char) (signed char) __float2int_rn(fminf(fmaxf(v * inv, -127.0f), 127.0f)); };
    uint2 out;
    out.x = q(a.x) | (q(a.y) << 8) | (q(a.z) << 16) | (q(a.w) << 24);
    out.y = q(b.x) | (q(b.y) << 8) | (q(b.z) << 16) | (q(b.w) << 24);
    ((uint2 *) row)[lane] = out;
    if (lane % 4 == 0) ((__half *) (row + 256))[lane / 4] = dh;
}

// One warp: one q8 row -> 256 halves.
__device__ __forceinline__ void host_get(const unsigned char * __restrict__ row, __half * __restrict__ out, int lane, int /*isv*/) {
    const uint2 v = ((const uint2 *) row)[lane];
    const float d = __half2float(((const __half *) (row + 256))[lane / 4]);
    auto h = [&](unsigned w, int k) -> float { return (float) (signed char) ((w >> (8 * k)) & 255) * d; };
    uint4 o;
    o.x = pack_half2(h(v.x, 0), h(v.x, 1));
    o.y = pack_half2(h(v.x, 2), h(v.x, 3));
    o.z = pack_half2(h(v.y, 0), h(v.y, 1));
    o.w = pack_half2(h(v.y, 2), h(v.y, 3));
    ((uint4 *) out)[lane] = o;
}

#endif

// New keys and values of positions pos .. pos + n - 1 (f32, [t][2][256]) into the GPU ring (FP16) and, when host_k is
// set, into the host tier. One warp per (token, head, key or value).
extern "C" __global__ void kv_put(const float * __restrict__ k, const float * __restrict__ v, __half * __restrict__ ring_k,
                                  __half * __restrict__ ring_v, int window, unsigned char * __restrict__ host_k,
                                  unsigned char * __restrict__ host_v, int pos, int n, int round8) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n * 4; w += stride) {
        const int t = w / 4, head = (w / 2) % 2, isv = w % 2, cell = pos + t;
        const float * src = (isv ? v : k) + ((size_t) t * 2 + head) * 256;
        __half * dst = (isv ? ring_v : ring_k) + ((size_t) (cell % window) * 2 + head) * 256;
        float4 a = ((const float4 *) src)[2 * lane], b = ((const float4 *) src)[2 * lane + 1];
        if (round8) {
            // ADA_KV_ROUND8=1 (diagnosis): the ring holds what the host tier would give back, q8 rounding included
            float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                            fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float d = __half2float(__float2half(m / 127.0f)), inv = d > 0.0f ? 1.0f / d : 0.0f;
            auto r = [&](float x) { return (float) __float2int_rn(fminf(fmaxf(x * inv, -127.0f), 127.0f)) * d; };
            a = make_float4(r(a.x), r(a.y), r(a.z), r(a.w));
            b = make_float4(r(b.x), r(b.y), r(b.z), r(b.w));
        }
        uint4 o;
        o.x = pack_half2(a.x, a.y); o.y = pack_half2(a.z, a.w); o.z = pack_half2(b.x, b.y); o.w = pack_half2(b.z, b.w);
        ((uint4 *) dst)[lane] = o;
        if (host_k) host_put(src, (isv ? host_v : host_k) + ((size_t) cell * 2 + head) * KV_ROW, lane, isv);
    }
}

// The host tier rewritten from the GPU ring for positions 0 .. n - 1 (n <= window), after a snapshot is restored.
extern "C" __global__ void kv_ring_to_host(const __half * __restrict__ ring_k, const __half * __restrict__ ring_v,
                                           unsigned char * __restrict__ host_k, unsigned char * __restrict__ host_v, int n) {
    __shared__ float row[4][256];
    const int lane = threadIdx.x % 32, wi = threadIdx.x / 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + wi; w < n * 4; w += stride) {
        const int cell = w / 4, head = (w / 2) % 2, isv = w % 2;
        const __half * src = (isv ? ring_v : ring_k) + ((size_t) cell * 2 + head) * 256;
        for (int i = lane; i < 256; i += 32) row[wi][i] = __half2float(src[i]);
        __syncwarp();
        host_put(row[wi], (isv ? host_v : host_k) + ((size_t) cell * 2 + head) * KV_ROW, lane, isv);
        __syncwarp();
    }
}

// The i-th cell a query at position p attends to: the cells of kept blocks (list, or every block when list is null),
// then its own unfinished block.
__device__ __forceinline__ int attended_cell(const int * __restrict__ list, int p, int i) {
    const int nv = (p + 1) / QSA_POOL, kept = list ? min(nv, QSA_TOP) : nv;
    if (i < kept * QSA_POOL) return (list ? list[i / QSA_POOL] : i / QSA_POOL) * QSA_POOL + i % QSA_POOL;
    return QSA_POOL * nv + (i - kept * QSA_POOL);
}

// Decoding keeps the old blocks it reads (outside the ring) in a direct-mapped GPU cache, `far`: block b may sit in
// slot b % slots, holding its 4 cells' keys and values for both heads in FP16 (8 KB); tags[slot] = b + 1 when it does.
// Consecutive tokens keep many of the same blocks, so most old reads stay on the GPU.
#define FAR_RING 0
#define FAR_HIT 1
#define FAR_FILL 2
#define FAR_HOST 3

// One token at position p: for each of its QSA_TOP kept blocks, where its cells come from: the ring, a cache hit, the
// host while filling the slot, or the host alone (another kept block of this token holds or fills the slot). claim[slot]
// marks the slots this token uses. One block of QSA_TOP threads.
extern "C" __global__ void far_plan(const int * __restrict__ list, int p, int window, int slots, int * __restrict__ tags,
                                    int * __restrict__ claim, int * __restrict__ plan) {
    const int i = threadIdx.x, b = list[i], slot = b % slots;
    const bool old = QSA_POOL * b <= p - window;
    int code = FAR_RING;
    if (old && tags[slot] == b + 1) {
        code = FAR_HIT;
        atomicExch(&claim[slot], p);
    }
    __syncthreads();
    if (old && code != FAR_HIT) {
        if (atomicExch(&claim[slot], p) != p) {
            code = FAR_FILL;
            tags[slot] = b + 1;
        } else {
            code = FAR_HOST;
        }
    }
    plan[i] = code << 28 | slot;
}

// Decoding at position p: the n attended cells, in order, into contiguous FP16 buffers out_k / out_v ([i][2][256]),
// from the ring when recent, else from the far cache or the host tier as `plan` says (plan null: the host). One warp per
// (cell, head, key or value).
extern "C" __global__ void kv_gather(const int * __restrict__ list, int p, int n, const __half * __restrict__ ring_k,
                                     const __half * __restrict__ ring_v, int window, const unsigned char * __restrict__ host_k,
                                     const unsigned char * __restrict__ host_v, __half * __restrict__ out_k, __half * __restrict__ out_v,
                                     const int * __restrict__ plan, __half * __restrict__ far) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < n * 4; w += stride) {
        const int i = w / 4, head = (w / 2) % 2, isv = w % 2;
        const int cell = attended_cell(list, p, i);
        __half * dst = (isv ? out_v : out_k) + ((size_t) i * 2 + head) * 256;
        const bool kept = list && i < QSA_TOP * QSA_POOL;
        const int code = plan && kept ? plan[i / QSA_POOL] : (cell > p - window ? -1 : -2);
        const int kind = code < 0 ? (code == -1 ? FAR_RING : FAR_HOST) : code >> 28, slot = code & 0x0fffffff;
        __half * slot_row = far + ((((size_t) slot * QSA_POOL + i % QSA_POOL) * 2 + head) * 2 + isv) * 256;
        if (kind == FAR_RING) {
            const __half * src = (isv ? ring_v : ring_k) + ((size_t) (cell % window) * 2 + head) * 256;
            ((uint4 *) dst)[lane] = ((const uint4 *) src)[lane];
        } else if (kind == FAR_HIT) {
            ((uint4 *) dst)[lane] = ((const uint4 *) slot_row)[lane];
        } else {
            host_get((isv ? host_v : host_k) + ((size_t) cell * 2 + head) * KV_ROW, dst, lane, isv);
            if (kind == FAR_FILL) ((uint4 *) slot_row)[lane] = ((const uint4 *) dst)[lane];
        }
    }
}

// A prompt block ending at `end`: positions 0 .. end - 1 of one layer into FP16 stage buffers ([c][2][256]); the last
// `window` from the ring, older ones from the host tier. One warp per (cell, head, key or value).
// Only mark host blocks. The unfinished block for every query lies in the
// live ring because the prompt block is never larger than the ring.
extern "C" __global__ void kv_mark(const int *list, unsigned *mask, int past, int n) {
    GRID_1D(n) {
        const unsigned j = (unsigned)list[i];
        if (j < (unsigned)past) atomicOr(mask + (j >> 5), 1u << (j & 31));
    }
}

extern "C" __global__ void kv_stage(const __half * __restrict__ ring_k, const __half * __restrict__ ring_v, int window,
                                    const unsigned char * __restrict__ host_k, const unsigned char * __restrict__ host_v,
                                    __half * __restrict__ stage_k, __half * __restrict__ stage_v, int end, const unsigned *mask) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32);
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < end * 4; w += stride) {
        const int cell = w / 4, head = (w / 2) % 2, isv = w % 2;
        __half * dst = (isv ? stage_v : stage_k) + ((size_t) cell * 2 + head) * 256;
        if (cell >= end - window) {
            const __half * src = (isv ? ring_v : ring_k) + ((size_t) (cell % window) * 2 + head) * 256;
            ((uint4 *) dst)[lane] = ((const uint4 *) src)[lane];
        } else {
            const unsigned j = cell / QSA_POOL;
            if (!mask || (mask[j >> 5] & (1u << (j & 31))))
                host_get((isv ? host_v : host_k) + ((size_t) cell * 2 + head) * KV_ROW, dst, lane, isv);
        }
    }
}

// Decoding without the host tier: the attended cells as a list (qsa_select's kept blocks, then the unfinished block).
extern "C" __global__ void qsa_cells_list(const int * __restrict__ list, int p, int n, int * __restrict__ cells) {
    GRID_1D(n) cells[i] = attended_cell(list, p, i);
}
