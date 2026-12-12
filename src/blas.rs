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
    fn cublasGemmEx(
        handle: Handle, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int, alpha: *const c_void, a: Ptr, a_type: c_int, lda: c_int,
        b: Ptr, b_type: c_int, ldb: c_int, beta: *const c_void, c: Ptr, c_type: c_int, ldc: c_int, compute: c_int, algo: c_int,
    ) -> c_int;
    fn cublasGemmStridedBatchedEx(
        handle: Handle, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int, alpha: *const c_void, a: Ptr, a_type: c_int, lda: c_int,
        stride_a: i64, b: Ptr, b_type: c_int, ldb: c_int, stride_b: i64, beta: *const c_void, c: Ptr, c_type: c_int, ldc: c_int,
        stride_c: i64, batch: c_int, compute: c_int, algo: c_int,
    ) -> c_int;
    fn cublasSgemm_v2(
        handle: Handle, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int, alpha: *const f32, a: Ptr, lda: c_int,
        b: Ptr, ldb: c_int, beta: *const f32, c: Ptr, ldc: c_int,
    ) -> c_int;
}

/// The exact handle (pedantic FP32), and one that may use the tensor cores (FP16 products).
pub struct Blas(Handle, Handle);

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
                let mut fast = std::ptr::null_mut();
                // SAFETY: as above; the default math mode allows tensor cores.
                match unsafe { cublasCreate_v2(&mut fast) } {
                    0 => Ok(Blas(h, fast)),
                    e => Err(format!("cublasCreate failed ({e})").into()),
                }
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
        let e = crate::cuda::timed(&format!("sgemm {rows}x{cols}"), || unsafe {
            cublasSgemm_v2(self.0, TRANSPOSE, NONE, rows as c_int, count as c_int, cols as c_int, &one, w, cols as c_int, x, stride as c_int, &zero, out, rows as c_int)
        });
        if e != 0 {
            return Err(format!("cublasSgemm failed ({e})").into());
        }
        Ok(())
    }
}

impl Blas {
    /// The same with FP16 `w` (row-major `rows x cols`) and FP16 inputs packed `cols` apart, on the tensor cores with
    /// FP32 sums and FP32 output.
    pub fn mul_half(&self, w: Ptr, rows: usize, cols: usize, x: Ptr, out: Ptr, count: usize) -> Res<()> {
        const NONE: c_int = 0;
        const TRANSPOSE: c_int = 1;
        const R16F: c_int = 2;
        const R32F: c_int = 0;
        const COMPUTE_32F: c_int = 68;
        const DEFAULT_TENSOR_OP: c_int = 99;
        let (one, zero) = (1f32, 0f32);
        // SAFETY: the caller's device buffers hold the shapes given; alpha and beta are host f32s (compute type 32F).
        let e = crate::cuda::timed(&format!("hgemm {rows}x{cols}"), || unsafe {
            cublasGemmEx(
                self.1, TRANSPOSE, NONE, rows as c_int, count as c_int, cols as c_int, (&one as *const f32).cast(), w, R16F, cols as c_int,
                x, R16F, cols as c_int, (&zero as *const f32).cast(), out, R32F, rows as c_int, COMPUTE_32F, DEFAULT_TENSOR_OP,
            )
        });
        if e != 0 {
            return Err(format!("cublasGemmEx failed ({e})").into());
        }
        Ok(())
    }
}

impl Blas {
    /// As `mul_half` with FP16 sums and an FP16 result (twice the tensor-core rate on GeForce cards), into `out`.
    pub fn mul_half16(&self, w: Ptr, rows: usize, cols: usize, x: Ptr, out: Ptr, count: usize) -> Res<()> {
        let (one, zero) = (0x3C00u16, 0u16);
        // SAFETY: as mul_half; alpha and beta are host halves (compute type 16F).
        let e = crate::cuda::timed(&format!("hgemm16 {rows}x{cols}"), || unsafe {
            cublasGemmEx(
                self.1, 1, 0, rows as c_int, count as c_int, cols as c_int, (&one as *const u16).cast(), w, 2, cols as c_int,
                x, 2, cols as c_int, (&zero as *const u16).cast(), out, 2, rows as c_int, 64, 99,
            )
        });
        if e != 0 {
            return Err(format!("cublasGemmEx (16F) failed ({e})").into());
        }
        Ok(())
    }

    /// As `mul_half` with the shared dimension cut into `splits` equal parts: part s of the result goes to
    /// out + s * count * rows floats.
    pub fn mul_half_split(&self, w: Ptr, rows: usize, cols: usize, x: Ptr, out: Ptr, count: usize, splits: usize) -> Res<()> {
        let (one, zero) = (1f32, 0f32);
        let k = cols / splits;
        // SAFETY: as mul_half; part s reads columns s * k .. (s + 1) * k of W and of the inputs.
        let e = crate::cuda::timed(&format!("hgemm {rows}x{cols} split"), || unsafe {
            cublasGemmStridedBatchedEx(
                self.1, 1, 0, rows as c_int, count as c_int, k as c_int, (&one as *const f32).cast(), w, 2, cols as c_int, k as i64,
                x, 2, cols as c_int, k as i64, (&zero as *const f32).cast(), out, 0, rows as c_int, (rows * count) as i64, splits as c_int, 68, 99,
            )
        });
        if e != 0 {
            return Err(format!("cublasGemmStridedBatchedEx failed ({e})").into());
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
        let e = crate::cuda::timed("sgemm attention", || unsafe {
            cublasSgemmStridedBatched(
                self.0, c_int::from(a.transpose), c_int::from(b.transpose), m as c_int, n as c_int, k as c_int, &alpha,
                a.ptr, a.ld as c_int, a.stride as i64, b.ptr, b.ld as c_int, b.stride as i64, &zero, c.ptr, c.ld as c_int, c.stride as i64, batch as c_int,
            )
        });
        if e != 0 {
            return Err(format!("cublasSgemmStridedBatched failed ({e})").into());
        }
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        // SAFETY: created once, destroyed once.
        unsafe {
            cublasDestroy_v2(self.0);
            cublasDestroy_v2(self.1);
        }
    }
}
