// MTP checks with experts on the CPU (src/engine/hybrid.rs): the CPU's weighted sum is read from page-locked host
// memory over PCIe and added to the GPU's.

// x += a (a may be mapped host memory)
extern "C" __global__ void add_f32(float * __restrict__ x, const float * a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] += a[i];
}

// One thread waits until the host has raised a mapped counter flag[0] to `target` (the CPU experts of a layer are
// done). After 2 s it gives up and records `target` in flag[1], which the host turns into an error, rather than hang.
extern "C" __global__ void wait_flag(volatile unsigned int * flag, unsigned int target) {
    if (threadIdx.x == 0) {
        unsigned long long start, now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
        while ((int) (flag[0] - target) < 0) {
            __nanosleep(128);
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - start > 2000000000ull) { flag[1] = target; break; }
        }
    }
    __threadfence_system();
}

// Doorbell (ADA_DOORBELL): the router's scores (na floats) and the experts' input (nb floats, may be 0) written straight
// to mapped host memory, then flag[0] = seq once both are visible to the CPU, which spins on it (no copy-engine copy,
// no event). One block.
extern "C" __global__ void to_host_flag(const float * __restrict__ a, int na, float * da, const float * __restrict__ b, int nb,
                                        float * db, volatile unsigned int * flag, unsigned int seq) {
    for (int i = threadIdx.x; i < na / 4; i += blockDim.x) ((float4 *) da)[i] = ((const float4 *) a)[i];
    for (int i = threadIdx.x; i < nb / 4; i += blockDim.x) ((float4 *) db)[i] = ((const float4 *) b)[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) flag[0] = seq;
}
