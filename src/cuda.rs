//! The few CUDA driver API calls the engine needs. No CUDA runtime, no wrappers around wrappers.

use std::ffi::{c_char, c_int, c_uint, c_void, CString};

type Handle = *mut c_void;
/// A device pointer.
pub type Ptr = u64;

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> c_int;
    fn cuDeviceGet(dev: *mut c_int, ordinal: c_int) -> c_int;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Handle, dev: c_int) -> c_int;
    fn cuCtxSetCurrent(ctx: Handle) -> c_int;
    fn cuCtxSynchronize() -> c_int;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int;
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> c_int;
    fn cuModuleGetFunction(f: *mut Handle, module: Handle, name: *const c_char) -> c_int;
    fn cuMemAlloc_v2(p: *mut Ptr, bytes: usize) -> c_int;
    fn cuMemFree_v2(p: Ptr) -> c_int;
    fn cuMemsetD8_v2(p: Ptr, value: u8, bytes: usize) -> c_int;
    fn cuMemAllocHost_v2(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn cuMemFreeHost(p: *mut c_void) -> c_int;
    fn cuMemcpyHtoD_v2(dst: Ptr, src: *const c_void, bytes: usize) -> c_int;
    fn cuMemcpyHtoDAsync_v2(dst: Ptr, src: *const c_void, bytes: usize, stream: Handle) -> c_int;
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: Ptr, bytes: usize, stream: Handle) -> c_int;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: Ptr, bytes: usize) -> c_int;
    fn cuLaunchKernel(
        f: Handle, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint,
        stream: Handle, params: *mut *mut c_void, extra: *mut *mut c_void,
    ) -> c_int;
    fn cuGetErrorString(code: c_int, s: *mut *const c_char) -> c_int;
}

pub type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn check(code: c_int, what: &str) -> Res<()> {
    if code == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    // SAFETY: cuGetErrorString writes a pointer to a static string.
    let text = unsafe {
        cuGetErrorString(code, &mut s);
        if s.is_null() { String::new() } else { std::ffi::CStr::from_ptr(s).to_string_lossy().into_owned() }
    };
    Err(format!("{what}: CUDA error {code} {text}").into())
}

static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));

pub struct Gpu {
    ctx: Handle,
    module: Handle,
}

// SAFETY: CUDA contexts and modules are process-wide handles; a thread makes the context current with `bind`.
unsafe impl Sync for Gpu {}

impl Gpu {
    pub fn new() -> Res<Gpu> {
        let (mut dev, mut ctx, mut module) = (0, std::ptr::null_mut(), std::ptr::null_mut());
        // SAFETY: plain driver initialisation with out-parameters we own.
        unsafe {
            check(cuInit(0), "cuInit")?;
            check(cuDeviceGet(&mut dev, 0), "cuDeviceGet")?;
            check(cuDevicePrimaryCtxRetain(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check(cuCtxSetCurrent(ctx), "cuCtxSetCurrent")?;
            check(cuModuleLoadData(&mut module, FATBIN.as_ptr().cast()), "cuModuleLoadData")?;
        }
        Ok(Gpu { ctx, module })
    }

    /// Makes the GPU usable from the calling thread.
    pub fn bind(&self) -> Res<()> {
        // SAFETY: ctx is the retained primary context.
        check(unsafe { cuCtxSetCurrent(self.ctx) }, "cuCtxSetCurrent")
    }

    pub fn kernel(&self, name: &str) -> Res<Kernel> {
        let c = CString::new(name)?;
        let mut f = std::ptr::null_mut();
        // SAFETY: module is loaded and the name is NUL-terminated.
        check(unsafe { cuModuleGetFunction(&mut f, self.module, c.as_ptr()) }, name)?;
        Ok(Kernel(f))
    }

    /// Unallocated VRAM in bytes.
    pub fn free_memory(&self) -> Res<usize> {
        let (mut free, mut total) = (0, 0);
        // SAFETY: two out-parameters.
        check(unsafe { cuMemGetInfo_v2(&mut free, &mut total) }, "cuMemGetInfo")?;
        Ok(free)
    }

    pub fn sync(&self) -> Res<()> {
        // SAFETY: no arguments.
        check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")
    }
}

fn copy_pool() -> &'static rayon::ThreadPool {
    static POOL: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().num_threads(copy_threads()).build().expect("thread pool"))
}

fn copy_threads() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("ADA_COPY_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(6).clamp(1, 16))
}

/// Page-locked memory written in turn, for copies to the GPU that do not make the CPU wait.
pub struct Ring {
    host: Pinned,
    at: usize,
}

impl Ring {
    pub fn new(bytes: usize) -> Res<Ring> {
        Ok(Ring { host: Pinned::new(bytes)?, at: 0 })
    }

    /// Queues one copy of several pieces, laid end to end, to `dst`.
    pub fn send_all(&mut self, gpu: &Gpu, dst: Ptr, parts: &[&[u8]]) -> Res<()> {
        let n: usize = parts.iter().map(|p| p.len()).sum();
        assert!(n <= self.host.len, "larger than the ring");
        if self.at + n > self.host.len {
            gpu.sync()?;
            self.at = 0;
        }
        let at = self.at;
        // SAFETY: `at + n` is inside the allocation, and nothing queued still reads this stretch (see `send`).
        unsafe {
            // Copied out of the page cache by several cores in 128 KiB pieces: one core cannot keep PCIe busy.
            let base = self.host.ptr.cast::<u8>().add(at) as usize;
            let mut pieces = Vec::new();
            let mut o = 0;
            for p in parts {
                for c in p.chunks(128 << 10) {
                    pieces.push((c, o));
                    o += c.len();
                }
            }
            if pieces.len() > 1 && copy_threads() > 1 && n > (4 << 20) {
                use rayon::prelude::*;
                // SAFETY (inside): every piece goes to its own stretch of the ring.
                copy_pool().install(|| pieces.par_iter().for_each(|&(c, o)| std::ptr::copy_nonoverlapping(c.as_ptr(), (base + o) as *mut u8, c.len())));
            } else {
                for &(c, o) in &pieces {
                    std::ptr::copy_nonoverlapping(c.as_ptr(), (base + o) as *mut u8, c.len());
                }
            }
            check(cuMemcpyHtoDAsync_v2(dst, self.host.ptr.cast::<u8>().add(at).cast(), n, std::ptr::null_mut()), "cuMemcpyHtoDAsync")?;
        }
        self.at = (at + n).next_multiple_of(64);
        Ok(())
    }

    /// Queues a copy of `data` to the device, behind the work already queued. Waits only when the ring wraps.
    pub fn send<T: Copy>(&mut self, gpu: &Gpu, dst: Ptr, data: &[T]) -> Res<()> {
        let n = std::mem::size_of_val(data);
        assert!(n <= self.host.len, "larger than the ring");
        if self.at + n > self.host.len {
            gpu.sync()?;
            self.at = 0;
        }
        let at = self.at;
        // SAFETY: `at + n` is inside the allocation, and nothing queued still reads this stretch (see above).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), self.host.ptr.cast::<u8>().add(at), n);
            check(cuMemcpyHtoDAsync_v2(dst, self.host.ptr.cast::<u8>().add(at).cast(), n, std::ptr::null_mut()), "cuMemcpyHtoDAsync")?;
        }
        self.at = (at + n).next_multiple_of(64);
        Ok(())
    }
}

/// A device allocation, freed on drop.
pub struct Mem {
    pub ptr: Ptr,
    pub bytes: usize,
}

impl Mem {
    pub fn new(bytes: usize) -> Res<Mem> {
        let mut ptr = 0;
        // SAFETY: out-parameter.
        check(unsafe { cuMemAlloc_v2(&mut ptr, bytes.max(4)) }, "cuMemAlloc")?;
        Ok(Mem { ptr, bytes })
    }
    pub fn write<T: Copy>(&self, offset: usize, data: &[T]) -> Res<()> {
        let n = std::mem::size_of_val(data);
        assert!(offset + n <= self.bytes);
        // SAFETY: bounds checked above.
        check(unsafe { cuMemcpyHtoD_v2(self.ptr + offset as u64, data.as_ptr().cast(), n) }, "cuMemcpyHtoD")
    }
    /// Fills the allocation with zero bytes.
    pub fn clear(&self) -> Res<()> {
        // SAFETY: the whole of an allocation we own.
        check(unsafe { cuMemsetD8_v2(self.ptr, 0, self.bytes) }, "cuMemsetD8")
    }
    /// Reads into page-locked memory and waits: quicker than a read into ordinary memory, which is staged.
    pub fn read_pinned(&self, host: &mut Pinned, bytes: usize) -> Res<()> {
        assert!(bytes <= host.len && bytes <= self.bytes);
        // SAFETY: bounds checked above; the copy is complete when the context synchronises.
        check(unsafe { cuMemcpyDtoHAsync_v2(host.ptr, self.ptr, bytes, std::ptr::null_mut()) }, "cuMemcpyDtoHAsync")?;
        // SAFETY: no arguments.
        check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")
    }

    pub fn read<T: Copy>(&self, data: &mut [T]) -> Res<()> {
        self.read_at(0, data)
    }
    pub fn read_at<T: Copy>(&self, offset: usize, data: &mut [T]) -> Res<()> {
        let n = std::mem::size_of_val(data);
        assert!(offset + n <= self.bytes);
        // SAFETY: bounds checked above.
        check(unsafe { cuMemcpyDtoH_v2(data.as_mut_ptr().cast(), self.ptr + offset as u64, n) }, "cuMemcpyDtoH")
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: ptr came from cuMemAlloc and is freed once.
        unsafe { cuMemFree_v2(self.ptr) };
    }
}

/// Page-locked host memory: what the GPU can read at full PCIe speed.
pub struct Pinned {
    ptr: *mut c_void,
    len: usize,
}

impl Pinned {
    pub fn new(len: usize) -> Res<Pinned> {
        let mut ptr = std::ptr::null_mut();
        // SAFETY: out-parameter.
        check(unsafe { cuMemAllocHost_v2(&mut ptr, len) }, "cuMemAllocHost")?;
        Ok(Pinned { ptr, len })
    }
    pub fn floats(&self, n: usize) -> &[f32] {
        assert!(n * 4 <= self.len);
        // SAFETY: the allocation holds at least n floats and is only written by `read_pinned`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast(), n) }
    }

    pub fn slice(&mut self) -> &mut [u8] {
        // SAFETY: the allocation is len bytes and exclusively borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast(), self.len) }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: ptr came from cuMemAllocHost and is freed once.
        unsafe { cuMemFreeHost(self.ptr) };
    }
}

#[derive(Clone, Copy)]
pub struct Kernel(Handle);

/// One kernel argument, passed by value.
#[derive(Clone, Copy)]
pub enum Arg {
    Ptr(Ptr),
    I32(i32),
    Size(usize),
    F32(f32),
}

/// Launches made, and the CPU time spent in them (nanoseconds).
pub static LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LAUNCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Kernel {
    pub fn launch(&self, blocks: u32, threads: u32, args: &[Arg]) -> Res<()> {
        self.launch_2d(blocks, 1, threads, args)
    }

    /// A grid of `x` by `y` blocks.
    pub fn launch_2d(&self, x: u32, y: u32, threads: u32, args: &[Arg]) -> Res<()> {
        let started = std::time::Instant::now();
        let r = self.launch_inner(x, y, threads, args);
        LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LAUNCH_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        r
    }

    fn launch_inner(&self, blocks: u32, y: u32, threads: u32, args: &[Arg]) -> Res<()> {
        assert!(args.len() <= 16, "too many kernel arguments");
        let mut values = [0u64; 16];
        for (v, a) in values.iter_mut().zip(args) {
            *v = match *a {
                Arg::Ptr(p) => p,
                Arg::I32(v) => v as u32 as u64,
                Arg::Size(v) => v as u64,
                Arg::F32(v) => v.to_bits() as u64,
            };
        }
        // Little-endian: a pointer to the u64 is also a valid pointer to its low 32 bits.
        let mut params = [std::ptr::null_mut::<c_void>(); 16];
        for (p, v) in params.iter_mut().zip(values.iter_mut()).take(args.len()) {
            *p = (v as *mut u64).cast();
        }
        // SAFETY: params holds one pointer per kernel parameter, all alive for the call.
        check(
            unsafe {
                cuLaunchKernel(self.0, blocks, y, 1, threads, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
            },
            "cuLaunchKernel",
        )
    }
}
