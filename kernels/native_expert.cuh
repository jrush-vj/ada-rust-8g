// Native GGUF expert slots for the larger Qwen4 variants. A warp decodes one
// 256-element block. Every lane reads eight consecutive logical weights.
template<int Format> struct NativeExpert {
    using grid_t = int;
    static constexpr int GRID = Format == 23 ? 16 : 1;
    static constexpr int BYTES = Format == 23 ? 136 : Format == 12 ? 144 : Format == 13 ? 176 : 210;
    static __device__ __forceinline__ int entry(int i) { return Format == 23 ? kvalues_iq4nl[i] : 0; }
};

template<class Dec> struct ExpertRead {
    static constexpr int BYTES = 128;
    static __device__ __forceinline__ float load(const uint32_t *w, const float *sc, int sb, int lane,
                                                const typename Dec::grid_t *grid, float *v) {
        Dec::decode(w[32*sb+lane], grid, v);
        return sc[sb];
    }
    static __device__ __forceinline__ float dot(const uint32_t *w, const float *sc, int sb, int lane,
                                               const typename Dec::grid_t *grid, const float *x) {
        return Dec::dot(w[32*sb+lane], grid, x) * sc[sb];
    }
};

template<int F> struct ExpertRead<NativeExpert<F>> {
    static constexpr int BYTES = NativeExpert<F>::BYTES;
    static __device__ __forceinline__ float fp16(const uint8_t *p) {
        return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short *>(p)));
    }
    static __device__ __forceinline__ float load(const uint32_t *w, const float *, int sb, int lane,
                                                const int *grid, float *v) {
        const uint8_t *b = reinterpret_cast<const uint8_t *>(w) + sb*BYTES;
        const int sub = lane / 4, off = (lane % 4)*8;
        if constexpr (F == 23) {
            const int hi = b[2] | (int(b[3]) << 8);
            const int ls = ((b[4+sub/2] >> (4*(sub%2))) & 15) | (((hi >> (2*sub)) & 3) << 4);
            const float scale = fp16(b) * (ls-32);
            const uint8_t *q = b + 8 + sub*16 + off%16;
            #pragma unroll
            for (int j=0; j<8; ++j) v[j] = scale * grid[(q[j] >> (4*(off/16))) & 15];
        } else if constexpr (F == 14) {
            const int h = sub/4, part = sub%4;
            const float d = fp16(b+208) * int(reinterpret_cast<const int8_t *>(b+192)[lane/2]);
            const uint8_t *lo = b + h*64 + (part%2)*32 + off, *hi = b + 128 + h*32 + off;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int a = (lo[j] >> (4*(part/2))) & 15;
                int c = (hi[j] >> (2*part)) & 3;
                v[j] = d * ((a | (c << 4)) - 32);
            }
        } else {
            static_assert(F == 12 || F == 13);
            const uint8_t *s = b+4;
            const int scale = sub<4 ? s[sub]&63 : (s[sub+4]&15) | ((s[sub-4]>>6)<<4);
            const int minval = sub<4 ? s[sub+4]&63 : (s[sub+4]>>4) | ((s[sub]>>6)<<4);
            const float d = fp16(b)*scale, m = fp16(b+2)*minval;
            const uint8_t *q = b + (F==13 ? 48 : 16) + (sub/2)*32 + off;
            #pragma unroll
            for (int j=0; j<8; ++j) {
                int a = (q[j] >> (4*(sub%2))) & 15;
                if constexpr (F==13) a |= ((b[16+off+j] >> sub) & 1) << 4;
                v[j] = d*a - m;
            }
        }
        return 1.0f;
    }
    static __device__ __forceinline__ float dot(const uint32_t *w, const float *sc, int sb, int lane,
                                               const int *grid, const float *x) {
        float v[8], sum=0;
        load(w,sc,sb,lane,grid,v);
        #pragma unroll
        for (int j=0; j<8; ++j) sum += v[j]*x[j];
        return sum;
    }
};

// A 512- or 2048-wide row always has an even block count, including Q6_K
// (210 bytes per block). One row therefore occupies an integral number of words.
template<class Dec>
static __device__ __forceinline__ size_t expert_offset(int r, int nsb) {
    return size_t(r) * nsb * ExpertRead<Dec>::BYTES / sizeof(uint32_t);
}
