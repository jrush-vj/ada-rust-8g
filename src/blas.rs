//! cuBLAS, for the matrix-matrix multiplies of prompt processing.

use crate::cuda::{Ptr, Res};
use std::ffi::{c_int, c_void};

type Handle = *mut c_void;

#[link(name = "cublas")]
extern "C" {
    fn cublasCreate_v2(handle: *mut Handle) -> c_int;
    fn cublasDestroy_v2(handle: Handle) -> c_int;
    fn cublasSetMathMode(handle: Handle, mode: c_int) -> c_int;
    fn cublasSgemmStridedBatched(
        handle: Handle, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int, alpha: *const f32, a: Ptr, lda: c_int, stride_a: i64,
        b: Ptr, ldb: c_int, stride_b: i64, beta: *const f32, c: Ptr, ldc: c_int, stride_c: i64, batch: c_int,
    ) -> c_int;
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
                // SAFETY: a valid handle. 3 is CUBLAS_TF32_TENSOR_OP_MATH; 2 is CUBLAS_PEDANTIC_MATH, plain FP32 with nothing
                // reduced, which is the default here because results must match the one-token path.
                let mode = if std::env::var_os("ADA_TF32").is_some() { 3 } else { 2 };
                unsafe { cublasSetMathMode(h, mode) };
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

/// One matrix operand of `Blas::batched`, column-major as cuBLAS sees it.
pub struct Operand {
    pub ptr: Ptr,
    pub transpose: bool,
    pub ld: usize,
    /// Distance between the matrices of consecutive batch entries, in floats.
    pub stride: usize,
}

impl Blas {
    /// For each of `batch` entries: C (m x n) = alpha op(A) op(B), with k the shared dimension.
    pub fn batched(&self, m: usize, n: usize, k: usize, alpha: f32, a: &Operand, b: &Operand, c: &Operand, batch: usize) -> Res<()> {
        let zero = 0f32;
        // SAFETY: the caller's operands describe device buffers of the given shapes.
        let e = unsafe {
            cublasSgemmStridedBatched(
                self.0, c_int::from(a.transpose), c_int::from(b.transpose), m as c_int, n as c_int, k as c_int, &alpha,
                a.ptr, a.ld as c_int, a.stride as i64, b.ptr, b.ld as c_int, b.stride as i64, &zero, c.ptr, c.ld as c_int, c.stride as i64, batch as c_int,
            )
        };
        if e != 0 {
            return Err(format!("cublasSgemmStridedBatched failed ({e})").into());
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
