// Experimental dense GEMV. Input groups of 32 share an FP32 scale. A lane
// consumes eight contiguous weights in ADA's existing layout. No model repack.
struct alignas(8) AdaQ8 { int2 q[4]; float d; int pad; };

extern "C" __global__ void ada_quant8(const float *x, AdaQ8 *y, int cols, int stride, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * cols) return; // cols is a multiple of 256
    float v = x[(i / cols) * stride + i % cols];
    float a = fabsf(v);
    #pragma unroll
    for (int j = 16; j; j >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffff, a, j));
    float d = a / 127.f;
    int q = d > 0 ? __float2int_rn(v / d) : 0;
    unsigned b = unsigned(max(-127, min(127, q))) & 255u;
    b |= __shfl_down_sync(0xffffffff, b, 1) << 8;
    b |= __shfl_down_sync(0xffffffff, b, 2) << 16;
    unsigned next = __shfl_down_sync(0xffffffff, b, 4);
    if (!(i & 7)) y[i / 32].q[(i / 8) & 3] = make_int2(b, next);
    if (!(i & 31)) y[i / 32].d = d;
}

// Low and high nibbles are even and odd weights. Interleave back into
// contiguous signed byte quads. Q6 is biased by 32, removed in the dot.
template<int F>
static __device__ __forceinline__ int2 ada_unpack(const unsigned *q, const void *hi, int i,
                                                 const int *levels) {
    if constexpr (F == 8) return reinterpret_cast<const int2 *>(q)[i];
    unsigned w = q[i], a = w & 0x0f0f0f0f, b = (w >> 4) & 0x0f0f0f0f;
    if constexpr (F == 5 || F == 6) {
        unsigned h = F == 5 ? ((const unsigned char *)hi)[i] : ((const unsigned short *)hi)[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            constexpr int bits = F - 4, mask = (1 << bits) - 1;
            a |= ((h >> (2*j*bits)) & mask) << (8*j+4);
            b |= ((h >> ((2*j+1)*bits)) & mask) << (8*j+4);
        }
    }
    if constexpr (F == 14) {
        a = b = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a |= (unsigned(levels[(w >> (8*j)) & 15]) & 255u) << (8*j);
            b |= (unsigned(levels[(w >> (8*j+4)) & 15]) & 255u) << (8*j);
        }
    }
    return make_int2(__byte_perm(a,b,0x5140), __byte_perm(a,b,0x7362));
}

template<int F, int N>
static __device__ __forceinline__ void ada_dot(const unsigned *q, const void *hi, const float *sc,
        const float *off, const AdaQ8 *x, float *out, int cols, int rows) {
    __shared__ int levels[16];
    if constexpr (F == 14) {
        if (threadIdx.x < 16) levels[threadIdx.x] = int(IQ4_LEVELS[threadIdx.x]);
        __syncthreads();
    }
    int lane = threadIdx.x & 31;
    for (int r = blockIdx.x*8 + threadIdx.x/32; r < rows; r += gridDim.x*8) {
        float acc[N] = {};
        for (int j = lane; j < cols/8; j += 32) {
            int i = r*(cols/8) + j;
            int2 w = ada_unpack<F>(q, hi, i, levels);
            float scale = sc[i / (F == 6 ? 2 : 4)];
            float bias = 0;
            if constexpr (F == 4 || F == 5) bias = off[i / 4];
            #pragma unroll
            for (int t = 0; t < N; ++t) {
                const AdaQ8 &v = x[t*(cols/32) + j/4];
                int2 z = v.q[j & 3];
                int dot = __dp4a(w.y, z.y, __dp4a(w.x, z.x, 0));
                int sum = 0;
                if constexpr (F == 4 || F == 5 || F == 6)
                    sum = __dp4a(0x01010101, z.y, __dp4a(0x01010101, z.x, 0));
                if constexpr (F == 6) dot -= 32 * sum;
                acc[t] += v.d * (scale * dot + bias * sum);
            }
        }
        #pragma unroll
        for (int t = 0; t < N; ++t) {
            float s = warp_sum(acc[t]);
            if (!lane) out[t*rows+r] = s;
        }
    }
}
#define ADA_DOT(F,N) extern "C" __global__ void ada_dp##F##_##N(const unsigned *q, const void *hi, \
 const float *sc, const float *off, const AdaQ8 *x, float *out, int cols, int rows) { \
 ada_dot<F,N>(q,hi,sc,off,x,out,cols,rows); }
#define ADA_FORMAT(F) ADA_DOT(F,1) ADA_DOT(F,2) ADA_DOT(F,3) ADA_DOT(F,4)
ADA_FORMAT(4)
ADA_FORMAT(5)
ADA_FORMAT(6)
ADA_FORMAT(8)
ADA_FORMAT(14)
#undef ADA_FORMAT
#undef ADA_DOT
