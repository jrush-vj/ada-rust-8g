// Decoding beyond the GPU window with a GPU-resident page table (ADA_KV_PAGES, src/engine/kv_pages.rs).
//
// The FP16 ring buffers of a layer get `slots` extra pages behind the window: page s holds the 4 cells of one old block
// at cells window + 4 s .. window + 4 s + 3, in the ring's own [cell][2][256] layout. So every cell a token attends to
// is somewhere in the ring buffers, and attention reads it in place through a cell list: no gather copy.
//   tags[s]  = b + 1 when page s holds block b (0: empty); the source of truth.
//   where[b] = s + 1 when block b was last put in page s (checked against tags, so clearing tags forgets everything).
//   claim[s] = the position that last used page s; a page used by the current token is never evicted.
// The table is fully associative (any block in any page), so the ~400 old blocks a token keeps never evict each other;
// misses take free pages in clock order and are dequantized from the host tier's q8 rows into them.

// One token at position p: for each of the QSA_TOP kept blocks (list), the cells it reads (`cells`, the order of
// attended_cell: kept blocks then the unfinished block, n in all) and, for blocks not yet resident, a page to fill:
// fills[0] = count, fills[1 + 2 r] = block, fills[2 + 2 r] = page. stats (optional): old blocks, hits, misses, calls.
// One block of QSA_TOP threads; slots >= 2 * QSA_TOP.
extern "C" __global__ void __launch_bounds__(QSA_TOP) kvp_plan(const int * __restrict__ list, int p, int n, int window, int slots,
        int * __restrict__ tags, int * __restrict__ where, int * __restrict__ claim, int * __restrict__ hand,
        int * __restrict__ fills, int * __restrict__ cells, unsigned long long * __restrict__ stats) {
    __shared__ int warp_count[QSA_TOP / 32], victim[QSA_TOP];
    __shared__ int s_miss, s_base, s_found, s_last;
    const int i = threadIdx.x, lane = i % 32, wid = i / 32;
    const int b = list[i];
    const bool old = QSA_POOL * b <= p - window;
    int page = -1;
    if (old) {
        const int s = where[b] - 1;
        if (s >= 0 && s < slots && tags[s] == b + 1) {
            page = s;
            claim[s] = p;
        }
    }
    const bool miss = old && page < 0;
    // rank of this miss among the token's misses
    const unsigned misses = __ballot_sync(0xffffffffu, miss);
    if (lane == 0) warp_count[wid] = __popc(misses);
    if (i == 0) s_base = *hand;
    __syncthreads();
    int rank = __popc(misses & ((1u << lane) - 1));
    for (int w = 0; w < wid; ++w) rank += warp_count[w];
    if (i == QSA_TOP - 1) s_miss = rank + (miss ? 1 : 0);
    if (i == 0) { s_found = 0; s_last = -1; }
    __syncthreads();
    const int nmiss = s_miss, base = s_base;
    // free pages (not used by this token) in clock order from the hand, one chunk of QSA_TOP candidates at a time
    for (int chunk = 0; chunk * QSA_TOP < slots && s_found < nmiss; chunk += 1) {
        const int j = chunk * QSA_TOP + i;
        const int s = (base + j) % slots;
        const bool free = j < slots && claim[s] != p;
        const unsigned f = __ballot_sync(0xffffffffu, free);
        __syncthreads();
        if (lane == 0) warp_count[wid] = __popc(f);
        __syncthreads();
        int r = s_found + __popc(f & ((1u << lane) - 1));
        for (int w = 0; w < wid; ++w) r += warp_count[w];
        if (free && r < nmiss) {
            victim[r] = s;
            if (r == nmiss - 1) s_last = j;
        }
        __syncthreads();
        if (i == 0) {
            int total = 0;
            for (int w = 0; w < QSA_TOP / 32; ++w) total += warp_count[w];
            s_found += total;
        }
        __syncthreads();
    }
    if (miss) {
        const int s = victim[rank];
        tags[s] = b + 1;
        where[b] = s + 1;
        claim[s] = p;
        page = s;
        fills[1 + 2 * rank] = b;
        fills[2 + 2 * rank] = s;
    }
    if (i == 0) {
        fills[0] = nmiss;
        if (s_last >= 0) *hand = (base + s_last + 1) % slots;
    }
    #pragma unroll
    for (int m = 0; m < QSA_POOL; ++m)
        cells[QSA_POOL * i + m] = page >= 0 ? window + QSA_POOL * page + m : (QSA_POOL * b + m) % window;
    // the token's own unfinished block, always in the ring
    const int nv = (p + 1) / QSA_POOL;
    if (i < n - QSA_TOP * QSA_POOL) cells[QSA_TOP * QSA_POOL + i] = (QSA_POOL * nv + i) % window;
    if (stats) {
        const unsigned o = __ballot_sync(0xffffffffu, old), h = __ballot_sync(0xffffffffu, old && !miss);
        if (lane == 0) {
            atomicAdd(&stats[0], (unsigned long long) __popc(o));
            atomicAdd(&stats[1], (unsigned long long) __popc(h));
            atomicAdd(&stats[2], (unsigned long long) __popc(misses));
        }
        if (i == 0) atomicAdd(&stats[3], 1ull);
    }
}

// The pages kvp_plan chose to fill: the block's 4 cells, both heads, keys and values, from the host tier's q8 rows into
// the ring buffers at window + 4 page + m. One warp per (fill, cell, head, key or value).
extern "C" __global__ void kvp_fill(const int * __restrict__ fills, int window, const unsigned char * __restrict__ host_k,
                                    const unsigned char * __restrict__ host_v, __half * __restrict__ ring_k, __half * __restrict__ ring_v) {
    const int lane = threadIdx.x % 32, stride = gridDim.x * (blockDim.x / 32), count = fills[0];
    for (int w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32; w < count * QSA_POOL * 4; w += stride) {
        const int r = w / (QSA_POOL * 4), m = (w / 4) % QSA_POOL, head = (w / 2) % 2, isv = w % 2;
        const int b = fills[1 + 2 * r], s = fills[2 + 2 * r], cell = QSA_POOL * b + m;
        host_get((isv ? host_v : host_k) + ((size_t) cell * 2 + head) * KV_ROW,
                   (isv ? ring_v : ring_k) + ((size_t) (window + QSA_POOL * s + m) * 2 + head) * 256, lane, isv);
    }
}
