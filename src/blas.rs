//! cuBLAS, for the matrix-matrix multiplies of prompt processing.

use crate::cuda::{Ptr, Res};
use std::ffi::{c_int, c_void};

type Handle = *mut c_void;

#[link(name = "cublas")]
extern "C" {
    fn cublasCreate_v2(handle: *mut Handle) -> c_int;
    fn cublasDestroy_v2(handle: Handle) -> c_int;
    fn cublasSetMathMode(handle: Handle, mode: c_int) -> c_int;
    fn cublasSgemm_v2(
        handle: Handle, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int, alpha: *const f32, a: Ptr, lda: c_int,
        b: Ptr, ldb: c_int, beta: *const f32, c: Ptr, ldc: c_int,
    ) -> c_int;
}

pub struct Blas(Handle);

impl Blas {
    pub fn new() -> Res<Blas> {
        let mut h = std::ptr::null_mut();
        // SAFETY: out-parameter; a CUDA context is current.
        match unsafe { cublasCreate_v2(&mut h) } {
            0 => {
                // TF32 tensor cores only when asked (ADA_TF32): about 6% faster, but next-token scores move by up to 0.2.
                if std::env::var_os("ADA_TF32").is_some() {
                    // SAFETY: a valid handle; 3 is CUBLAS_TF32_TENSOR_OP_MATH.
                    unsafe { cublasSetMathMode(h, 3) };
                }
                Ok(Blas(h))
            }
            e => Err(format!("cublasCreate failed ({e})").into()),
        }
    }

    /// out[t][r] = dot(W[r], x[t]) for a row-major `rows x cols` W and `count` inputs `stride` floats apart.
    pub fn mul(&self, w: Ptr, rows: usize, cols: usize, x: Ptr, stride: usize, out: Ptr, count: usize) -> Res<()> {
        const NONE: c_int = 0;
        const TRANSPOSE: c_int = 1;
        let (one, zero) = (1f32, 0f32);
        // SAFETY: the caller's device buffers hold the shapes given; alpha and beta are host pointers (the default).
        let e = unsafe {
            cublasSgemm_v2(self.0, TRANSPOSE, NONE, rows as c_int, count as c_int, cols as c_int, &one, w, cols as c_int, x, stride as c_int, &zero, out, rows as c_int)
        };
        if e != 0 {
            return Err(format!("cublasSgemm failed ({e})").into());
        }
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        // SAFETY: created once, destroyed once.
        unsafe { cublasDestroy_v2(self.0) };
    }
}
