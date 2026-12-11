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
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> c_int;
    fn cuModuleGetFunction(f: *mut Handle, module: Handle, name: *const c_char) -> c_int;
    fn cuMemAlloc_v2(p: *mut Ptr, bytes: usize) -> c_int;
    fn cuMemFree_v2(p: Ptr) -> c_int;
    fn cuMemAllocHost_v2(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn cuMemFreeHost(p: *mut c_void) -> c_int;
    fn cuMemcpyHtoD_v2(dst: Ptr, src: *const c_void, bytes: usize) -> c_int;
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

    pub fn sync(&self) -> Res<()> {
        // SAFETY: no arguments.
        check(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize")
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
}

impl Kernel {
    pub fn launch(&self, blocks: u32, threads: u32, args: &[Arg]) -> Res<()> {
        let mut values: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::Ptr(p) => p,
                Arg::I32(v) => v as u32 as u64,
                Arg::Size(v) => v as u64,
            })
            .collect();
        // Little-endian: a pointer to the u64 is also a valid pointer to its low 32 bits.
        let mut params: Vec<*mut c_void> = values.iter_mut().map(|v| (v as *mut u64).cast()).collect();
        // SAFETY: params holds one pointer per kernel parameter, all alive for the call.
        check(
            unsafe {
                cuLaunchKernel(self.0, blocks, 1, 1, threads, 1, 1, 0, std::ptr::null_mut(), params.as_mut_ptr(), std::ptr::null_mut())
            },
            "cuLaunchKernel",
        )
    }
}
