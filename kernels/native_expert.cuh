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

// Byte k (0..7) of an 8-byte word.
static __device__ __forceinline__ int byte8(uint2 h, int k) {
    return int(((k < 4 ? h.x : h.y) >> (8 * (k & 3))) & 255u);
}

// The IQ4_NL levels of 4 index pairs at once (llama.cpp's get_int_from_table_16): byte j of q4 holds two 4-bit
// indices; .x gets the levels of the low ones, .y of the high ones, as int8 bytes. kvalues_iq4nl packed little-endian.
static __device__ __forceinline__ int2 iq4_levels(uint32_t q4) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t lo = __byte_perm(t0, t1, q4 >> shift), hi = __byte_perm(t2, t3, q4 >> shift);
        tmp[i] = __byte_perm(lo, hi, sel >> shift);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

// ADA_NATIVE_VEC (compile-time default on): IQ4_XS and Q4_K blocks read with 8-byte loads and the IQ4 levels from
// registers. The same values and the same arithmetic as the byte-by-byte decode (bit-identical results).
#ifndef ADA_NATIVE_BYTES
#define ADA_NATIVE_VEC 1
#endif

template<int F> struct ExpertRead<NativeExpert<F>> {
    static constexpr int BYTES = NativeExpert<F>::BYTES;
    static __device__ __forceinline__ float fp16(const uint8_t *p) {
        return __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short *>(p)));
    }
    static __device__ __forceinline__ float load(const uint32_t *w, const float *, int sb, int lane,
                                                const int *grid, float *v) {
        const uint8_t *b = reinterpret_cast<const uint8_t *>(w) + sb*BYTES;
        const int sub = lane / 4, off = (lane % 4)*8;
#ifdef ADA_NATIVE_VEC
        if constexpr (F == 23) {
            // 136-byte blocks: 8-byte aligned. Header: d (fp16), scales_h (16 bits), scales_l (4 bytes).
            const uint2 hd = *reinterpret_cast<const uint2 *>(b);
            const int hi = int(hd.x >> 16);
            const int ls = ((byte8(hd, 4 + sub/2) >> (4*(sub%2))) & 15) | (((hi >> (2*sub)) & 3) << 4);
            const float scale = __half2float(__ushort_as_half((unsigned short) (hd.x & 0xffffu))) * (ls-32);
            const uint2 q = *reinterpret_cast<const uint2 *>(b + 8 + sub*16 + off%16);
            const int sh = 4*(off/16);
            const uint32_t idx = ((q.x >> sh) & 0x0F0F0F0Fu) | (((q.y >> sh) & 0x0F0F0F0Fu) << 4);
            const int2 lv = iq4_levels(idx);
            #pragma unroll
            for (int j=0; j<4; ++j) {
                v[j] = scale * (int) (int8_t) (lv.x >> (8*j));
                v[j+4] = scale * (int) (int8_t) (lv.y >> (8*j));
            }
            return 1.0f;
        } else if constexpr (F == 12) {
            // 144-byte blocks (8-byte aligned): d, dmin (fp16), 12 scale bytes, then 128 bytes of nibbles.
            const uint2 h0 = *reinterpret_cast<const uint2 *>(b), h1 = *reinterpret_cast<const uint2 *>(b + 8);
            // s[i] = byte 4 + i of the 16-byte header
            auto s = [&](int i) { const int k = 4 + i; return k < 8 ? byte8(h0, k) : byte8(h1, k - 8); };
            const int scale = sub<4 ? s(sub)&63 : (s(sub+4)&15) | ((s(sub-4)>>6)<<4);
            const int minval = sub<4 ? s(sub+4)&63 : (s(sub+4)>>4) | ((s(sub)>>6)<<4);
            const float d = __half2float(__ushort_as_half((unsigned short) (h0.x & 0xffffu)))*scale;
            const float m = __half2float(__ushort_as_half((unsigned short) (h0.x >> 16)))*minval;
            const uint2 q = *reinterpret_cast<const uint2 *>(b + 16 + (sub/2)*32 + off);
            const int sh = 4*(sub%2);
            #pragma unroll
            for (int j=0; j<4; ++j) {
                v[j] = d*int((q.x >> (8*j + sh)) & 15u) - m;
                v[j+4] = d*int((q.y >> (8*j + sh)) & 15u) - m;
            }
            return 1.0f;
        } else if constexpr (F == 13) {
            // 176-byte blocks (8-byte aligned): d, dmin, 12 scale bytes, 32 bytes of fifth bits, 128 bytes of nibbles.
            const uint2 h0 = *reinterpret_cast<const uint2 *>(b), h1 = *reinterpret_cast<const uint2 *>(b + 8);
            auto s = [&](int i) { const int k = 4 + i; return k < 8 ? byte8(h0, k) : byte8(h1, k - 8); };
            const int scale = sub<4 ? s(sub)&63 : (s(sub+4)&15) | ((s(sub-4)>>6)<<4);
            const int minval = sub<4 ? s(sub+4)&63 : (s(sub+4)>>4) | ((s(sub)>>6)<<4);
            const float d = __half2float(__ushort_as_half((unsigned short) (h0.x & 0xffffu)))*scale;
            const float m = __half2float(__ushort_as_half((unsigned short) (h0.x >> 16)))*minval;
            const uint2 q = *reinterpret_cast<const uint2 *>(b + 48 + (sub/2)*32 + off);
            const uint2 qh = *reinterpret_cast<const uint2 *>(b + 16 + off);
            const int sh = 4*(sub%2);
            #pragma unroll
            for (int j=0; j<4; ++j) {
                v[j] = d*int(((q.x >> (8*j + sh)) & 15u) | (((qh.x >> (8*j + sub)) & 1u) << 4)) - m;
                v[j+4] = d*int(((q.y >> (8*j + sh)) & 15u) | (((qh.y >> (8*j + sub)) & 1u) << 4)) - m;
            }
            return 1.0f;
        } else if constexpr (F == 14) {
            // 210-byte blocks are only 2-byte aligned: 16-bit loads.
            const int h = sub/4, part = sub%4;
            const float d = fp16(b+208) * int(reinterpret_cast<const int8_t *>(b+192)[lane/2]);
            const unsigned short *lo = reinterpret_cast<const unsigned short *>(b + h*64 + (part%2)*32 + off);
            const unsigned short *hi = reinterpret_cast<const unsigned short *>(b + 128 + h*32 + off);
            const uint32_t l0 = lo[0] | (uint32_t(lo[1]) << 16), l1 = lo[2] | (uint32_t(lo[3]) << 16);
            const uint32_t c0 = hi[0] | (uint32_t(hi[1]) << 16), c1 = hi[2] | (uint32_t(hi[3]) << 16);
            const int ls = 4*(part/2), hs = 2*part;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                v[j] = d * (int(((l0 >> (8*j + ls)) & 15u) | (((c0 >> (8*j + hs)) & 3u) << 4)) - 32);
                v[j+4] = d * (int(((l1 >> (8*j + ls)) & 15u) | (((c1 >> (8*j + hs)) & 3u) << 4)) - 32);
            }
            return 1.0f;
        }
#endif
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
