// src/pack.rs on the GPU: turns the IQ blocks of cache misses into packed slots, one warp per 256-weight block.
// A slot is 4096 x 32 words followed by 4096 scales.

#define LE16(p) ((uint32_t) (p)[0] | ((uint32_t) (p)[1] << 8))

static __device__ __forceinline__ uint32_t signs7(uint32_t i) { return i | ((__popc(i) & 1) << 7); }

template <int KIND, int SIZE>
static __device__ void repack(const uint8_t * __restrict__ src, const uint64_t * __restrict__ slots, int src_stride, int count) {
    const int blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (blk >= count * 4096) return;
    const int miss = blk / 4096, n = blk % 4096;
    const uint8_t * b = src + (size_t) miss * src_stride + (size_t) n * SIZE;
    uint32_t * words = (uint32_t *) slots[miss];
    if (!words) return;   // no slot for this one (routing on the GPU leaves gaps)
    const int il = lane % 4, ib = lane / 4;
    uint32_t w = 0;
    if (KIND == 16) {
        const int q = 2 + 8 * ib;
        const uint32_t aux = LE16(b + q + 4) | (LE16(b + q + 6) << 16);
        w = b[q + il] | (signs7((aux >> (7 * il)) & 127) << 10) | ((aux >> 28) << 18);
    } else if (KIND == 17) {
        const uint32_t q = LE16(b + 2 + 8 * ib + 2 * il);
        const uint32_t scale = (b[66 + ib] >> (4 * (il / 2))) & 0xf;
        w = (q & 511) | (signs7(q >> 9) << 10) | (scale << 18);
    } else if (KIND == 18) {
        const uint8_t * qs = b + 2;
        const int gas = 2 + 64 + 4 * ib;
        const uint32_t aux = LE16(b + gas) | (LE16(b + gas + 2) << 16);
        w = qs[8 * ib + 2 * il] | ((uint32_t) qs[8 * ib + 2 * il + 1] << 9) | (signs7((aux >> (7 * il)) & 127) << 18) | ((aux >> 28) << 26);
    } else if (KIND == 21) {
        const uint8_t * qs = b + 2, * qh = b + 66, * signs = b + 74, * sc = b + 106;
        const uint32_t hi = qh[ib];
        const uint32_t g1 = qs[8 * ib + 2 * il] | ((hi << (8 - 2 * il)) & 256);
        const uint32_t g2 = qs[8 * ib + 2 * il + 1] | ((hi << (7 - 2 * il)) & 256);
        const uint32_t scale = (sc[ib / 2] >> (4 * (ib % 2))) & 0xf;
        w = g1 | (g2 << 9) | ((uint32_t) signs[4 * ib + il] << 18) | (scale << 26);
    } else if (KIND == 22) {
        const uint8_t * qs = b + 2, * qh = b + 66, * sc = b + 74;
        const uint32_t g = qs[4 * ib + il] | (((uint32_t) qh[ib] << (8 - 2 * il)) & 0x300);
        const uint32_t scale = (sc[ib] >> (4 * (il / 2))) & 0xf;
        w = g | ((uint32_t) qs[32 + 4 * ib + il] << 10) | (scale << 18);
    } else {
        const uint8_t * qs = b, * qh = b + 32;
        const uint32_t h = qh[2 * ib + il / 2];
        const uint32_t index = qs[4 * ib + il] | (((h >> (4 * (il % 2))) & 7) << 8);
        const uint32_t minus = (h & (0x08 << (4 * (il % 2)))) != 0;
        const int ib16 = 2 * ib + il / 2;
        const uint32_t scale = (LE16(b + 48 + 2 * (ib16 / 4)) >> (3 * (ib16 % 4))) & 7;
        w = index | (minus << 11) | (scale << 12);
    }
    words[(size_t) n * 32 + lane] = w;
    if (lane == 0) {
        uint32_t half = LE16(b);
        if (KIND == 29) {
            half = (LE16(b + 48) >> 12) | ((LE16(b + 50) >> 8) & 0x00f0) | ((LE16(b + 52) >> 4) & 0x0f00) | (LE16(b + 54) & 0xf000);
        }
        ((float *) (words + 4096 * 32))[n] = __half2float(__ushort_as_half((unsigned short) half));
    }
}

#define REPACK(name, kind, size)                                                                                   \
    extern "C" __global__ void repack_##name(const uint8_t * src, const uint64_t * slots, int stride, int count) { \
        repack<kind, size>(src, slots, stride, count);                                                             \
    }

REPACK(iq2_xxs, 16, 66)
REPACK(iq2_xs, 17, 74)
REPACK(iq3_xxs, 18, 98)
REPACK(iq3_s, 21, 110)
REPACK(iq2_s, 22, 82)
REPACK(iq1_m, 29, 56)
