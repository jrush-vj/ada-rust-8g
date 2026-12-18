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
