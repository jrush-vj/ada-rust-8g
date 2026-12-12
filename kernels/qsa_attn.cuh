// Prompt attention on the tensor cores, reading the FP16 cache directly and only the cells each query attends to.
//
// One warp per (query, key head): the 8 query heads that share a key head. Per 16 cells:
//   S^T (16 cells x 8 heads) = K (16 x 256) . Q^T (256 x 8)        16 mma.m16n8k16
//   online softmax per head (column), P^T to the B layout with movmatrix
//   O^T (256 x 8) += V^T (256 x 16) . P^T (16 x 8)                 16 mma.m16n8k16
// The 256 dimensions are visited in a permuted order, the same for Q and K, so that every thread reads 16 contiguous
// bytes of a key; for V, thread (g, q) owns dimensions 32g .. 32g + 31 of the output (m-tile i, row g -> 32g + i,
// row g + 8 -> 32g + 16 + i).

__device__ __forceinline__ void mma16816(float c[4], const unsigned a0, const unsigned a1, const unsigned a2, const unsigned a3,
                                         const unsigned b0, const unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned movtrans(unsigned x) {
    unsigned y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
    return y;
}


// Query t of the block sits at position p = pos + t and sees nv = (p + 1) / 4 complete blocks. It attends to the 4 cells
// of each block it keeps: blocks[t * top + i] for i < top when blocks is set and nv > top, else every block 0 .. nv-1;
// then to its own unfinished block, cells 4 nv .. p. q[t][h][d] at q + t * 8192 + h * 512 + d (scaled here by `scale`);
// out[t][h][d] at out + t * 4096 + h * 256 + d. Caches: [cell][2][256] halves. 4 warps per block of 128 threads.
extern "C" __global__ void __launch_bounds__(128) qsa_attn(const float * __restrict__ q, const __half * __restrict__ keys,
                                                           const __half * __restrict__ values, const int * __restrict__ blocks,
                                                           int top, float * __restrict__ out, int pos, int n, float scale) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = warp / 2, grp = warp % 2;
    if (t >= n) return;
    const int g = lane / 4, qd = lane % 4;
    const int p = pos + t, nv = (p + 1) / QSA_POOL;
    const bool sel = blocks != nullptr && nv > top;
    const int kept = sel ? top : nv;
    const int total = kept * QSA_POOL + (p + 1 - QSA_POOL * nv);
    const int * list = blocks + (size_t) t * top;
    auto cell_of = [&](int i) -> int {
        i = min(i, total - 1);
        if (i < kept * QSA_POOL) {
            const int b = sel ? __ldg(list + i / QSA_POOL) : i / QSA_POOL;
            return b * QSA_POOL + (i % QSA_POOL);
        }
        return QSA_POOL * nv + (i - kept * QSA_POOL);
    };

    // Q as B fragments: head grp * 8 + g, dimensions 32s + 8qd .. +7, pre-scaled for exp2
    unsigned qf[8][4];
    {
        const float * qh = q + (size_t) t * 8192 + (grp * 8 + g) * 512;
        const float sl = scale * 1.4426950408889634f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float4 a = *(const float4 *) (qh + 32 * s + 8 * qd), b = *(const float4 *) (qh + 32 * s + 8 * qd + 4);
            qf[s][0] = pack_half2(a.x * sl, a.y * sl);
            qf[s][1] = pack_half2(a.z * sl, a.w * sl);
            qf[s][2] = pack_half2(b.x * sl, b.y * sl);
            qf[s][3] = pack_half2(b.z * sl, b.w * sl);
        }
    }
    const __half * K = keys + grp * 256;
    const __half * V = values + grp * 256;
    float o[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int c0 = 0; c0 < total; c0 += 16) {
        // scores: rows are cells c0 + g and c0 + g + 8, columns heads 2qd and 2qd + 1
        const uint4 * kr = (const uint4 *) (K + (size_t) cell_of(c0 + g) * 512);
        const uint4 * kr8 = (const uint4 *) (K + (size_t) cell_of(c0 + g + 8) * 512);
        // values: cells c0 + 2qd, +1, +8, +9, dimensions 32g .. 32g + 31
        const int k0 = c0 + 2 * qd;
        const uint4 * va = (const uint4 *) (V + (size_t) cell_of(k0) * 512 + 32 * g);
        const uint4 * vb = (const uint4 *) (V + (size_t) cell_of(k0 + 1) * 512 + 32 * g);
        const uint4 * vc = (const uint4 *) (V + (size_t) cell_of(k0 + 8) * 512 + 32 * g);
        const uint4 * vd = (const uint4 *) (V + (size_t) cell_of(k0 + 9) * 512 + 32 * g);
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int sg = 0; sg < 8; ++sg) {
            const uint4 a = __ldg(kr + sg * 4 + qd), b = __ldg(kr8 + sg * 4 + qd);
            mma16816(s, a.x, b.x, a.y, b.y, qf[sg][0], qf[sg][1]);
            mma16816(s, a.z, b.z, a.w, b.w, qf[sg][2], qf[sg][3]);
        }
        uint4 wa[4], wb[4], wc[4], wd[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wa[j] = __ldg(va + j); wb[j] = __ldg(vb + j); wc[j] = __ldg(vc + j); wd[j] = __ldg(vd + j);
        }
        if (c0 + g >= total) s[0] = s[1] = -INFINITY;
        if (c0 + g + 8 >= total) s[2] = s[3] = -INFINITY;
        float x0 = fmaxf(s[0], s[2]), x1 = fmaxf(s[1], s[3]);
        #pragma unroll
        for (int off = 4; off < 32; off *= 2) {
            x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, off));
            x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, off));
        }
        const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
        const float al0 = exp2f(m0 - n0), al1 = exp2f(m1 - n1);
        m0 = n0; m1 = n1;
        const float p0 = exp2f(s[0] - n0), p1 = exp2f(s[1] - n1), p2 = exp2f(s[2] - n0), p3 = exp2f(s[3] - n1);
        l0 = l0 * al0 + p0 + p2;
        l1 = l1 * al1 + p1 + p3;
        const unsigned b0 = movtrans(pack_half2(p0, p1)), b1 = movtrans(pack_half2(p2, p3));
        const unsigned * ua = (const unsigned *) wa, * ub = (const unsigned *) wb, * uc = (const unsigned *) wc, * ud = (const unsigned *) wd;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned sel_ = (i & 1) ? 0x7632 : 0x5410;
            const int w = i / 2, w16 = 8 + i / 2;
            o[i][0] *= al0; o[i][1] *= al1; o[i][2] *= al0; o[i][3] *= al1;
            mma16816(o[i], __byte_perm(ua[w], ub[w], sel_), __byte_perm(ua[w16], ub[w16], sel_),
                     __byte_perm(uc[w], ud[w], sel_), __byte_perm(uc[w16], ud[w16], sel_), b0, b1);
        }
    }
    #pragma unroll
    for (int off = 4; off < 32; off *= 2) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, off);
        l1 += __shfl_xor_sync(0xffffffffu, l1, off);
    }
    const float r0 = 1.0f / l0, r1 = 1.0f / l1;
    float * o0 = out + (size_t) t * 4096 + (grp * 8 + 2 * qd) * 256 + 32 * g;
    float * o1 = o0 + 256;
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        *(float4 *) (o0 + i) = make_float4(o[i][0] * r0, o[i + 1][0] * r0, o[i + 2][0] * r0, o[i + 3][0] * r0);
        *(float4 *) (o0 + 16 + i) = make_float4(o[i][2] * r0, o[i + 1][2] * r0, o[i + 2][2] * r0, o[i + 3][2] * r0);
        *(float4 *) (o1 + i) = make_float4(o[i][1] * r1, o[i + 1][1] * r1, o[i + 2][1] * r1, o[i + 3][1] * r1);
        *(float4 *) (o1 + 16 + i) = make_float4(o[i][3] * r1, o[i + 1][3] * r1, o[i + 2][3] * r1, o[i + 3][3] * r1);
    }
}

// Decoding attention for one token, split over its cells. 16 query heads (head h at q + h * qstride), 2 key heads, n
// attended cells (cell i at cells[i], or i when cells is null) of FP16 caches [cell][2][256]. Block (c, g) takes cells
// c * per .. min(n, (c + 1) * per) - 1 for key head g and leaves, for each of the group's 8 heads, its running max, its
// sum of exponentials and its unnormalised output in part[(c * 16 + h) * DEC_PART ..]; attn_combine joins them.
#define DEC_SUB 64
#define DEC_PART 264
extern "C" __global__ void __launch_bounds__(256) attn_decode(const float * __restrict__ q, int qstride, const __half * __restrict__ K,
                                                              const __half * __restrict__ V, const int * __restrict__ cells, int n,
                                                              int per, float scale, float * __restrict__ part) {
    __shared__ __align__(16) float qs[8][256];
    __shared__ float sc[8][DEC_SUB];
    __shared__ float sm[8], sl[8], salpha[8];
    const int c = blockIdx.x, g = blockIdx.y, tid = threadIdx.x, lane = tid % 32, w = tid / 32;
    const int i0 = c * per, i1 = min(n, i0 + per);
    for (int k = tid; k < 8 * 256; k += 256) qs[k / 256][k % 256] = q[(size_t) (g * 8 + k / 256) * qstride + k % 256] * scale;
    if (tid < 8) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    float acc[8];
    #pragma unroll
    for (int h = 0; h < 8; ++h) acc[h] = 0.0f;
    __syncthreads();
    for (int s0 = i0; s0 < i1; s0 += DEC_SUB) {
        const int cnt = min(DEC_SUB, i1 - s0);
        // scores: warp w takes cells s0 + w, s0 + w + 8, ...; lane l holds dimensions 8l .. 8l + 7
        for (int j = w; j < cnt; j += 8) {
            const int cell = cells ? cells[s0 + j] : s0 + j;
            const uint4 raw = ((const uint4 *) (K + ((size_t) cell * 2 + g) * 256))[lane];
            const float2 k0 = __half22float2(*(const __half2 *) &raw.x), k1 = __half22float2(*(const __half2 *) &raw.y);
            const float2 k2 = __half22float2(*(const __half2 *) &raw.z), k3 = __half22float2(*(const __half2 *) &raw.w);
            float d[8];
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const float4 a = *(const float4 *) &qs[h][8 * lane], b = *(const float4 *) &qs[h][8 * lane + 4];
                d[h] = a.x * k0.x + a.y * k0.y + a.z * k1.x + a.w * k1.y + b.x * k2.x + b.y * k2.y + b.z * k3.x + b.w * k3.y;
            }
            #pragma unroll
            for (int h = 0; h < 8; ++h) d[h] = warp_sum(d[h]);
            if (lane < 8) {
                float v = d[0];
                #pragma unroll
                for (int h = 1; h < 8; ++h) if (lane == h) v = d[h];
                sc[lane][j] = v;
            }
        }
        __syncthreads();
        {
            // warp w: head w of the group
            float m = -INFINITY;
            for (int j = lane; j < cnt; j += 32) m = fmaxf(m, sc[w][j]);
            #pragma unroll
            for (int o = 16; o > 0; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float mo = sm[w], mn = fmaxf(mo, m);
            float l = 0.0f;
            for (int j = lane; j < cnt; j += 32) {
                const float p = __expf(sc[w][j] - mn);
                sc[w][j] = p;
                l += p;
            }
            l = warp_sum(l);
            if (lane == 0) {
                const float al = __expf(mo - mn);
                salpha[w] = al;
                sl[w] = sl[w] * al + l;
                sm[w] = mn;
            }
        }
        __syncthreads();
        // values: thread tid holds dimension tid of the 8 heads
        #pragma unroll
        for (int h = 0; h < 8; ++h) acc[h] *= salpha[h];
        for (int j = 0; j < cnt; ++j) {
            const int cell = cells ? cells[s0 + j] : s0 + j;
            const float v = __half2float(V[((size_t) cell * 2 + g) * 256 + tid]);
            #pragma unroll
            for (int h = 0; h < 8; ++h) acc[h] += sc[h][j] * v;
        }
        __syncthreads();
    }
    float * p = part + ((size_t) c * 16 + g * 8) * DEC_PART;
    #pragma unroll
    for (int h = 0; h < 8; ++h) p[h * DEC_PART + 8 + tid] = acc[h];
    if (tid < 8) {
        p[tid * DEC_PART] = sm[tid];
        p[tid * DEC_PART + 1] = sl[tid];
    }
}

// out[h * 256 + d] from the `chunks` parts of attn_decode. One thread per (head, dimension).
extern "C" __global__ void attn_combine(const float * __restrict__ part, int chunks, float * __restrict__ out) {
    GRID_1D(16 * 256) {
        const int h = i / 256, d = i % 256;
        float m = -INFINITY;
        for (int c = 0; c < chunks; ++c) m = fmaxf(m, part[((size_t) c * 16 + h) * DEC_PART]);
        float l = 0.0f, o = 0.0f;
        for (int c = 0; c < chunks; ++c) {
            const float * p = part + ((size_t) c * 16 + h) * DEC_PART;
            const float e = __expf(p[0] - m);
            l += e * p[1];
            o += e * p[8 + d];
        }
        out[i] = o / l;
    }
}
