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
    fn cuDevicePrimaryCtxSetFlags_v2(dev: c_int, flags: c_uint) -> c_int;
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
    fn cuStreamCreate(stream: *mut Handle, flags: c_uint) -> c_int;
    fn cuEventCreate(event: *mut Handle, flags: c_uint) -> c_int;
    fn cuEventRecord(event: Handle, stream: Handle) -> c_int;
    fn cuStreamWaitEvent(stream: Handle, event: Handle, flags: c_uint) -> c_int;
    fn cuEventElapsedTime(ms: *mut f32, start: Handle, end: Handle) -> c_int;
    fn cuEventDestroy_v2(event: Handle) -> c_int;
    fn cuEventSynchronize(event: Handle) -> c_int;
    fn cuFuncSetAttribute(f: Handle, attribute: c_int, value: c_int) -> c_int;
    fn cuMemHostGetDevicePointer_v2(dptr: *mut Ptr, p: *mut c_void, flags: c_uint) -> c_int;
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
            // ADA_SPIN=1: the CPU spins instead of yielding while it waits for the GPU (CU_CTX_SCHED_SPIN)
            if std::env::var_os("ADA_SPIN").is_some() {
                check(cuDevicePrimaryCtxSetFlags_v2(dev, 1), "cuDevicePrimaryCtxSetFlags")?;
            }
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
        Ok(Kernel(f, Box::leak(name.to_string().into_boxed_str())))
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

/// Queues a copy from registered (or page-locked) host memory; the CPU does not touch the bytes.
///
/// # Safety
/// `src..src + len` must be page-locked host memory that stays allocated until the copy has run.
pub unsafe fn copy_direct(dst: Ptr, src: *const u8, len: usize, stream: &Stream) -> Res<()> {
    // SAFETY: as the caller promises.
    check(unsafe { cuMemcpyHtoDAsync_v2(dst, src.cast(), len, stream.0) }, "cuMemcpyHtoDAsync")
}

/// A queue of GPU work. `main()` is the legacy default stream, which everything uses unless told otherwise.
pub struct Stream(Handle);

impl Stream {
    pub fn main() -> Stream {
        Stream(std::ptr::null_mut())
    }

    /// A second queue that runs beside the main one without waiting for it.
    pub fn side() -> Res<Stream> {
        let mut h = std::ptr::null_mut();
        // SAFETY: out-parameter; 1 is CU_STREAM_NON_BLOCKING.
        check(unsafe { cuStreamCreate(&mut h, 1) }, "cuStreamCreate")?;
        Ok(Stream(h))
    }
}

/// ADA_GAPS=1 (diagnosis): timed events on the main stream at tagged points; `gap_report` gives the GPU time between
/// each mark and the one before it, summed by the later mark's tag (idle time shows up in the segment it ends).
pub static GAPS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static GAP_MARKS: std::sync::Mutex<Vec<(u8, usize)>> = std::sync::Mutex::new(Vec::new());

pub fn gap_mark(tag: u8) {
    timeline_mark(tag, &Stream::main());
    if !GAPS.load(std::sync::atomic::Ordering::Relaxed) { return; }
    let mut e = std::ptr::null_mut();
    // SAFETY: out-parameter; a timed event on the default stream.
    unsafe {
        cuEventCreate(&mut e, 0);
        cuEventRecord(e, std::ptr::null_mut());
    }
    GAP_MARKS.lock().unwrap().push((tag, e as usize));
}

/// (tag, total ms) for the segments ending at each tag since the last report; segments across a report are dropped.
pub fn gap_report() -> Res<Vec<(u8, f64)>> {
    // SAFETY: no arguments.
    check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")?;
    let marks: Vec<(u8, usize)> = GAP_MARKS.lock().unwrap().drain(..).collect();
    let mut by = [0f64; 256];
    for w in marks.windows(2) {
        let mut ms = 0f32;
        // SAFETY: both events were recorded and have completed.
        unsafe { cuEventElapsedTime(&mut ms, w[0].1 as Handle, w[1].1 as Handle) };
        by[w[1].0 as usize] += ms as f64;
    }
    for (_, e) in &marks {
        // SAFETY: created above, not used again.
        unsafe { cuEventDestroy_v2(*e as Handle) };
    }
    Ok(by.iter().enumerate().filter(|(_, v)| **v > 0.0).map(|(t, v)| (t as u8, *v)).collect())
}

/// A point in a stream that another stream can wait for.
pub struct Event(Handle);

impl Event {
    pub fn new() -> Res<Event> {
        let mut h = std::ptr::null_mut();
        // SAFETY: out-parameter; 2 is CU_EVENT_DISABLE_TIMING.
        check(unsafe { cuEventCreate(&mut h, 2) }, "cuEventCreate")?;
        Ok(Event(h))
    }

    /// Marks the end of what `stream` has queued so far.
    pub fn record(&self, stream: &Stream) -> Res<()> {
        // SAFETY: valid handles.
        check(unsafe { cuEventRecord(self.0, stream.0) }, "cuEventRecord")
    }

    /// Makes the CPU wait for the last `record`.
    pub fn synchronize(&self) -> Res<()> {
        // SAFETY: a valid event.
        check(unsafe { cuEventSynchronize(self.0) }, "cuEventSynchronize")
    }

    /// Makes later work on `stream` wait for the last `record`.
    pub fn wait_in(&self, stream: &Stream) -> Res<()> {
        // SAFETY: valid handles.
        check(unsafe { cuStreamWaitEvent(stream.0, self.0, 0) }, "cuStreamWaitEvent")
    }
}

/// Page-locked memory written in turn, for copies to the GPU that do not make the CPU wait.
pub struct Ring {
    host: Pinned,
    at: usize,
    /// The stream its copies are queued on.
    stream: Handle,
}

impl Ring {
    pub fn new(bytes: usize) -> Res<Ring> {
        Ok(Ring { host: Pinned::new(bytes)?, at: 0, stream: std::ptr::null_mut() })
    }

    /// A ring whose copies go on `stream`.
    pub fn on(bytes: usize, stream: &Stream) -> Res<Ring> {
        Ok(Ring { host: Pinned::new(bytes)?, at: 0, stream: stream.0 })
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
            check(cuMemcpyHtoDAsync_v2(dst, self.host.ptr.cast::<u8>().add(at).cast(), n, self.stream), "cuMemcpyHtoDAsync")?;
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
            check(cuMemcpyHtoDAsync_v2(dst, self.host.ptr.cast::<u8>().add(at).cast(), n, self.stream), "cuMemcpyHtoDAsync")?;
        }
        self.at = (at + n).next_multiple_of(64);
        Ok(())
    }
}

/// A device allocation, freed on drop.
pub struct Mem {
    pub ptr: Ptr,
    pub bytes: usize,
    /// False for a view into memory owned elsewhere, which is not freed with it.
    owned: bool,
}

impl Mem {
    pub fn new(bytes: usize) -> Res<Mem> {
        let mut ptr = 0;
        // SAFETY: out-parameter.
        check(unsafe { cuMemAlloc_v2(&mut ptr, bytes.max(4)) }, "cuMemAlloc")?;
        Ok(Mem { ptr, bytes, owned: true })
    }

    /// A view of `bytes` at `ptr`, inside an allocation that outlives it.
    pub fn view(ptr: Ptr, bytes: usize) -> Mem {
        Mem { ptr, bytes, owned: false }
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
    /// Queues a read of `bytes` into page-locked memory on `stream`, without waiting.
    pub fn read_async(&self, host: &mut Pinned, bytes: usize, stream: &Stream) -> Res<()> {
        assert!(bytes <= host.len && bytes <= self.bytes);
        // SAFETY: bounds checked; host stays allocated and unread until the caller waits for the stream.
        check(unsafe { cuMemcpyDtoHAsync_v2(host.ptr, self.ptr, bytes, stream.0) }, "cuMemcpyDtoHAsync")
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
        if self.owned {
            // SAFETY: ptr came from cuMemAlloc and is freed once.
            unsafe { cuMemFree_v2(self.ptr) };
        }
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
    /// The address the GPU uses to read this memory directly (over PCIe).
    pub fn device_ptr(&self) -> Res<Ptr> {
        let mut p = 0;
        // SAFETY: memory from cuMemAllocHost, which is mapped for the device.
        check(unsafe { cuMemHostGetDevicePointer_v2(&mut p, self.ptr, 0) }, "cuMemHostGetDevicePointer")?;
        Ok(p)
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.cast()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Sets every byte to zero.
    pub fn zero(&self) {
        // SAFETY: len bytes from cuMemAllocHost, owned by self.
        unsafe { std::ptr::write_bytes(self.ptr.cast::<u8>(), 0, self.len) }
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.cast()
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
pub struct Kernel(Handle, &'static str);

/// GPU time per kernel, measured with events around every launch on the main stream while `KERNEL_TIMING` is set.
pub static KERNEL_TIMING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// A label for the next timed launch (a matrix's shape), set by the caller.
    pub static TAG: std::cell::Cell<Option<&'static str>> = const { std::cell::Cell::new(None) };
    /// Dynamic shared memory for the next launch on this thread.
    static SHARED: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
static TIMED: std::sync::Mutex<Vec<(&'static str, usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Turns the events recorded so far into (kernel, launches, total ms), largest first, and the GPU-busy total.
pub fn kernel_times() -> Res<(Vec<(&'static str, usize, f64)>, f64)> {
    // SAFETY: no arguments.
    check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")?;
    let mut by: std::collections::HashMap<&'static str, (usize, f64)> = std::collections::HashMap::new();
    let mut busy = 0.0;
    for (name, a, b) in TIMED.lock().unwrap().drain(..) {
        let mut ms = 0f32;
        // SAFETY: both events were recorded and have completed (the context was synchronised).
        unsafe {
            cuEventElapsedTime(&mut ms, a as Handle, b as Handle);
            cuEventDestroy_v2(a as Handle);
            cuEventDestroy_v2(b as Handle);
        }
        let e = by.entry(name).or_default();
        e.0 += 1;
        e.1 += ms as f64;
        busy += ms as f64;
    }
    let mut v: Vec<_> = by.into_iter().map(|(n, (c, t))| (n, c, t)).collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    Ok((v, busy))
}

/// Times `work` (launched on the main stream, e.g. a cuBLAS call) under `name` while `KERNEL_TIMING` is set.
pub fn timed<R>(name: &str, work: impl FnOnce() -> R) -> R {
    if std::env::var_os("ADA_SYNC_DEBUG").is_some() {
        let r = work();
        // SAFETY: no arguments.
        let e = unsafe { cuCtxSynchronize() };
        if e != 0 {
            eprintln!("ADA_SYNC_DEBUG: {name} failed with CUDA error {e}");
            std::process::abort();
        }
        return r;
    }
    if !KERNEL_TIMING.load(std::sync::atomic::Ordering::Relaxed) {
        return work();
    }
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    let name: &'static str = {
        let mut names = NAMES.lock().unwrap();
        match names.iter().find(|n| **n == name) {
            Some(n) => n,
            None => {
                let n: &'static str = Box::leak(name.to_string().into_boxed_str());
                names.push(n);
                n
            }
        }
    };
    let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
    // SAFETY: out-parameters; events on the default stream.
    unsafe {
        cuEventCreate(&mut a, 0);
        cuEventCreate(&mut b, 0);
        cuEventRecord(a, std::ptr::null_mut());
    }
    let r = work();
    // SAFETY: a valid event.
    unsafe { cuEventRecord(b, std::ptr::null_mut()) };
    TIMED.lock().unwrap().push((name, a as usize, b as usize));
    r
}

/// One kernel argument, passed by value.
#[derive(Clone, Copy)]
pub enum Arg {
    Ptr(Ptr),
    I32(i32),
    Size(usize),
    F32(f32),
}

/// Two CPU-side timers for the expert handoff: waiting for the router's scores, and choosing + launching the experts.
pub static TIMES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

pub fn add_time(i: usize, ns: u64) {
    TIMES[i].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
}

/// Launches made, and the CPU time spent in them (nanoseconds).
pub static LAUNCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static LAUNCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Kernel {
    /// The kernel's name.
    pub fn name(&self) -> &'static str {
        self.1
    }

    pub fn launch(&self, blocks: u32, threads: u32, args: &[Arg]) -> Res<()> {
        self.launch_2d(blocks, 1, threads, args)
    }

    /// A grid of `x` by `y` blocks.
    pub fn launch_2d(&self, x: u32, y: u32, threads: u32, args: &[Arg]) -> Res<()> {
        self.launch_on(&Stream::main(), x, y, threads, args)
    }

    /// Lets launches use up to `bytes` of dynamic shared memory (above 48 KB needs asking).
    pub fn allow_shared(&self, bytes: u32) -> Res<()> {
        // Kernels also have a little static shared memory, so ask a little before the 48 KB default runs out.
        if bytes <= 40 << 10 {
            return Ok(());
        }
        // SAFETY: a valid function; 8 is CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES.
        check(unsafe { cuFuncSetAttribute(self.0, 8, (bytes + 1024) as c_int) }, "cuFuncSetAttribute")
    }

    /// With `shared` bytes of dynamic shared memory.
    pub fn launch_shared(&self, blocks: u32, threads: u32, shared: u32, args: &[Arg]) -> Res<()> {
        SHARED.with(|s| s.set(shared));
        self.launch_on(&Stream::main(), blocks, 1, threads, args)
    }

    /// A 2-D grid with `shared` bytes of dynamic shared memory.
    pub fn launch_2d_shared(&self, x: u32, y: u32, threads: u32, shared: u32, args: &[Arg]) -> Res<()> {
        self.allow_shared(shared)?;
        SHARED.with(|s| s.set(shared));
        self.launch_on(&Stream::main(), x, y, threads, args)
    }

    pub fn launch_on(&self, stream: &Stream, x: u32, y: u32, threads: u32, args: &[Arg]) -> Res<()> {
        let started = std::time::Instant::now();
        let timed = stream.0.is_null() && KERNEL_TIMING.load(std::sync::atomic::Ordering::Relaxed);
        let events = if timed {
            let (mut a, mut b) = (std::ptr::null_mut(), std::ptr::null_mut());
            // SAFETY: out-parameters; flags 0 keep timing.
            unsafe {
                cuEventCreate(&mut a, 0);
                cuEventCreate(&mut b, 0);
                cuEventRecord(a, stream.0);
            }
            Some((a, b))
        } else {
            None
        };
        let r = self.launch_inner(stream.0, x, y, threads, args);
        if let Some((a, b)) = events {
            // SAFETY: a valid event on the stream just used.
            unsafe { cuEventRecord(b, stream.0) };
            let name = TAG.with(|t| t.take()).unwrap_or(self.1);
            TIMED.lock().unwrap().push((name, a as usize, b as usize));
        }
        LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        LAUNCH_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // ADA_SYNC_DEBUG=1: wait for every kernel and name the one that fails
        static DEBUG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *DEBUG.get_or_init(|| std::env::var_os("ADA_SYNC_DEBUG").is_some()) {
            // SAFETY: no arguments.
            check(unsafe { cuCtxSynchronize() }, &format!("kernel {} ({x} x {y} blocks of {threads})", self.1))?;
        }
        r
    }

    fn launch_inner(&self, stream: Handle, blocks: u32, y: u32, threads: u32, args: &[Arg]) -> Res<()> {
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
                cuLaunchKernel(self.0, blocks, y, 1, threads, 1, 1, SHARED.with(|s| s.replace(0)), stream, params.as_mut_ptr(), std::ptr::null_mut())
            },
            "cuLaunchKernel",
        )
    }
}

// Opt-in verifier timeline. Sample once every 32 checks after warmup.
// GPU offsets are relative to the first main-stream event. Host offsets
// measure enqueue time independently; neither series is additive across lanes.
struct TimedEvent(Handle);

impl Drop for TimedEvent {
    fn drop(&mut self) {
        // SAFETY: this is the sole owner, including on partial recording errors.
        unsafe { cuEventDestroy_v2(self.0) };
    }
}

struct Sample {
    start: std::time::Instant,
    events: Vec<(u8, u64, TimedEvent)>,
}

thread_local! {
    static SAMPLE: std::cell::RefCell<Option<Sample>> = const { std::cell::RefCell::new(None) };
    static CHECK_INDEX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub struct Timeline(usize);

pub fn timeline_start(width: usize) -> Option<Timeline> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::flags::is("ADA_VERIFY_TRACE", "1")) { return None; }
    let i = CHECK_INDEX.with(|v| { let i = v.get(); v.set(i.wrapping_add(1)); i });
    if i % 32 != 8 { return None; }
    SAMPLE.with(|s| s.replace(Some(Sample { start: std::time::Instant::now(), events: Vec::with_capacity(400) })));
    timeline_mark(0, &Stream::main());
    Some(Timeline(width))
}

#[inline]
pub fn timeline_mark(tag: u8, stream: &Stream) {
    SAMPLE.with(|s| {
        let mut slot = s.borrow_mut();
        let Some(sample) = slot.as_mut() else { return };
        let host = sample.start.elapsed().as_micros() as u64;
        let mut handle = std::ptr::null_mut();
        // SAFETY: current engine context; TimedEvent owns the timed handle.
        if unsafe { cuEventCreate(&mut handle, 0) } != 0 { *slot = None; return; }
        let event = TimedEvent(handle);
        // SAFETY: stream and event belong to the same current context.
        if unsafe { cuEventRecord(handle, stream.0) } != 0 { *slot = None; return; }
        sample.events.push((tag, host, event));
    });
}

impl Drop for Timeline {
    fn drop(&mut self) {
        timeline_mark(15, &Stream::main());
        let Some(sample) = SAMPLE.with(|s| s.take()) else { return };
        // SAFETY: all events remain live through this single diagnostic fence.
        if unsafe { cuCtxSynchronize() } != 0 { return; }
        let mut rows = Vec::with_capacity(sample.events.len());
        for (tag, host, event) in &sample.events {
            let mut ms = 0f32;
            // SAFETY: both events were recorded on this context and completed.
            if unsafe { cuEventElapsedTime(&mut ms, sample.events[0].2.0, event.0) } != 0 { return; }
            rows.push((*tag, *host, (ms * 1000.).round() as i64));
        }
        eprintln!("ADA_TIMELINE {} {:?}", self.0, rows);
    }
}
