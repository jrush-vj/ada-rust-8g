//! Experts on the CPU: matrix-vector products straight from the file's IQ blocks with AVX2 integer arithmetic, for
//! experts the GPU's cache does not hold (reading them from RAM is about four times faster than sending them over
//! PCIe).
//!
//! The input is rounded to 8 bits per 256 values (ggml's q8_K); each group of 32 weights becomes 32 unsigned codebook
//! magnitudes and a sign mask, multiplied with `maddubs` as ggml's x86 dot products do (ggml, MIT).

use crate::quant::Kind;
use std::arch::x86_64::*;

#[allow(non_upper_case_globals, dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/tables.rs"));
}
use tables::{iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid, iq3xxs_grid};

/// The input rounded to 8 bits: a scale per 256 values.
pub struct Q8 {
    pub d: Vec<f32>,
    pub q: Vec<i8>,
    /// The values as given, for formats without an integer path.
    pub x: Vec<f32>,
}

pub fn quantize(x: &[f32]) -> Q8 {
    assert_eq!(x.len() % 256, 0);
    let mut d = Vec::with_capacity(x.len() / 256);
    let mut q = vec![0i8; x.len()];
    for (xs, qs) in x.chunks_exact(256).zip(q.chunks_exact_mut(256)) {
        let amax = xs.iter().fold(0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 {
            d.push(0.0);
            continue;
        }
        let inv = 127.0 / amax;
        for (o, &v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
        d.push(amax / 127.0);
    }
    Q8 { d, q, x: x.to_vec() }
}

static KSIGNS: [u8; 128] = {
    let mut t = [0u8; 128];
    let mut i = 0;
    while i < 128 {
        t[i] = (i as u32 | ((i as u32).count_ones() & 1) << 7) as u8;
        i += 1;
    }
    t
};

#[inline(always)]
unsafe fn u16_at(b: *const u8, i: usize) -> u32 {
    (b.add(i) as *const u16).read_unaligned() as u32
}

#[inline(always)]
unsafe fn u32_at(b: *const u8, i: usize) -> u32 {
    (b.add(i) as *const u32).read_unaligned()
}

#[inline(always)]
unsafe fn half(b: *const u8) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16_at(b, 0) as i32)))
}

#[inline(always)]
unsafe fn at<T: Copy>(t: &[T], i: usize) -> T {
    *t.get_unchecked(i)
}

/// 32 sign bits (bit j of byte l: weight 8 l + j is negative) to a mask of 0xff bytes.
#[inline(always)]
unsafe fn sign_mask(signs: u32) -> __m256i {
    let pick = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let bits = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
    let v = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(signs as i32), pick), bits);
    _mm256_cmpeq_epi8(v, bits)
}

/// magnitudes (u8) times the signed 8-bit inputs, in pairs of 16-bit sums.
#[inline(always)]
unsafe fn signed_dot(mags: __m256i, signs: u32, q8: *const i8) -> __m256i {
    let x = _mm256_loadu_si256(q8 as *const __m256i);
    let s = sign_mask(signs);
    let xs = _mm256_sub_epi8(_mm256_xor_si256(x, s), s);
    _mm256_maddubs_epi16(mags, xs)
}

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

/// Two 16-weight scales for a group of 32 (first half, second half).
#[inline(always)]
unsafe fn halves(lo: i32, hi: i32) -> __m256i {
    _mm256_setr_m128i(_mm_set1_epi16(lo as i16), _mm_set1_epi16(hi as i16))
}

#[inline(always)]
unsafe fn ksigns7(aux: u32) -> u32 {
    u32::from_le_bytes([at(&KSIGNS, (aux & 127) as usize), at(&KSIGNS, ((aux >> 7) & 127) as usize), at(&KSIGNS, ((aux >> 14) & 127) as usize), at(&KSIGNS, ((aux >> 21) & 127) as usize)])
}

/// One block's dot product with 256 rounded inputs, before the inputs' scale: (integer sums, their scale).
#[inline(always)]
unsafe fn block_dot(kind: Kind, b: *const u8, q8: *const i8) -> (__m256i, f32) {
    let mut sum = _mm256_setzero_si256();
    match kind {
        Kind::Iq2Xxs => {
            for ib in 0..8 {
                let q = 2 + 8 * ib;
                let aux = u32_at(b, q + 4);
                let g = |l: usize| at(&iq2xxs_grid, *b.add(q + l) as usize) as i64;
                let mags = _mm256_setr_epi64x(g(0), g(1), g(2), g(3));
                let dot = signed_dot(mags, ksigns7(aux), q8.add(32 * ib));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(dot, _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16)));
            }
            (sum, half(b) * 0.125)
        }
        Kind::Iq2Xs => {
            for ib in 0..8 {
                let q = |l: usize| u16_at(b, 2 + 8 * ib + 2 * l);
                let (q0, q1, q2, q3) = (q(0), q(1), q(2), q(3));
                let g = |v: u32| at(&iq2xs_grid, (v & 511) as usize) as i64;
                let mags = _mm256_setr_epi64x(g(q0), g(q1), g(q2), g(q3));
                let k = |v: u32| at(&KSIGNS, (v >> 9) as usize);
                let signs = u32::from_le_bytes([k(q0), k(q1), k(q2), k(q3)]);
                let dot = signed_dot(mags, signs, q8.add(32 * ib));
                let s = *b.add(66 + ib) as i32;
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(dot, halves(2 * (s & 15) + 1, 2 * (s >> 4) + 1)));
            }
            (sum, half(b) * 0.125)
        }
        Kind::Iq2S => {
            let (qs, qh, scales) = (b.add(2), b.add(66), b.add(74));
            for ib in 0..8 {
                let h = *qh.add(ib) as usize;
                let g = |l: usize| at(&iq2s_grid, *qs.add(4 * ib + l) as usize | ((h << (8 - 2 * l)) & 0x300)) as i64;
                let mags = _mm256_setr_epi64x(g(0), g(1), g(2), g(3));
                let dot = signed_dot(mags, u32_at(qs, 32 + 4 * ib), q8.add(32 * ib));
                let s = *scales.add(ib) as i32;
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(dot, halves(2 * (s & 15) + 1, 2 * (s >> 4) + 1)));
            }
            (sum, half(b) * 0.125)
        }
        Kind::Iq3Xxs => {
            let qs = b.add(2);
            for ib in 0..8 {
                let aux = u32_at(b, 66 + 4 * ib);
                let g = |i: usize| at(&iq3xxs_grid, *qs.add(8 * ib + i) as usize) as i32;
                let mags = _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                let dot = signed_dot(mags, ksigns7(aux), q8.add(32 * ib));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(dot, _mm256_set1_epi16((2 * (aux >> 28) + 1) as i16)));
            }
            (sum, half(b) * 0.25)
        }
        Kind::Iq3S => {
            let (qs, qh, sg, scales) = (b.add(2), b.add(66), b.add(74), b.add(106));
            for ib in 0..8 {
                let hi = *qh.add(ib) as usize;
                let g = |i: usize| at(&iq3s_grid, *qs.add(8 * ib + i) as usize | ((hi << (8 - i)) & 256)) as i32;
                let mags = _mm256_setr_epi32(g(0), g(1), g(2), g(3), g(4), g(5), g(6), g(7));
                let dot = signed_dot(mags, u32_at(sg, 4 * ib), q8.add(32 * ib));
                let s = ((*scales.add(ib / 2) >> (4 * (ib % 2))) & 0xf) as i16;
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(dot, _mm256_set1_epi16(1 + 2 * s)));
            }
            (sum, half(b))
        }
        _ => unreachable!("no integer path for {kind:?}"),
    }
}

#[inline(always)]
unsafe fn row_dot(kind: Kind, row: *const u8, bytes: usize, nb: usize, x: &Q8) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for k in 0..nb {
        let (sum, d) = block_dot(kind, row.add(k * bytes), x.q.as_ptr().add(256 * k));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d * at(&x.d, k)), _mm256_cvtepi32_ps(sum), acc);
    }
    hsum(acc)
}

/// The row loop with the format fixed at compile time.
unsafe fn rows_of(kind: Kind, data: &[u8], cols: usize, x: &Q8, first: usize, out: &mut [f32]) {
    let (_, bytes) = kind.block();
    let nb = cols / 256;
    let row_bytes = nb * bytes;
    assert!((first + out.len()) * row_bytes <= data.len() && x.q.len() >= cols);
    let base = data.as_ptr().add(first * row_bytes);
    for (i, o) in out.iter_mut().enumerate() {
        *o = row_dot(kind, base.add(i * row_bytes), bytes, nb, x);
    }
}

/// Whether `kind` has an integer path (else the block is decoded to f32).
pub fn integer(kind: Kind) -> bool {
    matches!(kind, Kind::Iq2Xxs | Kind::Iq2Xs | Kind::Iq2S | Kind::Iq3Xxs | Kind::Iq3S)
}

/// out[r] = row r of the matrix (rows of `cols` weights, in `kind` blocks) times the input, for rows `first..`.
pub fn rows(kind: Kind, data: &[u8], cols: usize, x: &Q8, first: usize, out: &mut [f32]) {
    let row_bytes = cols / 256 * kind.block().1;
    if integer(kind) {
        // SAFETY: the build targets this CPU (AVX2, F16C); rows_of checks the sizes.
        unsafe {
            match kind {
                Kind::Iq2Xxs => rows_of(Kind::Iq2Xxs, data, cols, x, first, out),
                Kind::Iq2Xs => rows_of(Kind::Iq2Xs, data, cols, x, first, out),
                Kind::Iq2S => rows_of(Kind::Iq2S, data, cols, x, first, out),
                Kind::Iq3Xxs => rows_of(Kind::Iq3Xxs, data, cols, x, first, out),
                _ => rows_of(Kind::Iq3S, data, cols, x, first, out),
            }
        }
    } else {
        let mut w = vec![0f32; cols];
        for (i, o) in out.iter_mut().enumerate() {
            crate::quant::decode(kind, &data[(first + i) * row_bytes..][..row_bytes], &mut w);
            *o = w.iter().zip(&x.x).map(|(a, b)| a * b).sum();
        }
    }
}

/// One expert on `threads` threads: out = down(silu(gate x) * up x), as the GPU computes it.
pub fn expert(pool: &rayon::ThreadPool, mats: [(Kind, &[u8]); 3], x: &Q8, out: &mut [f32]) {
    let (ffn, dim) = (512usize, out.len());
    let mut g = vec![0f32; ffn];
    let mut u = vec![0f32; ffn];
    let chunk = 32;
    pool.install(|| {
        use rayon::prelude::*;
        g.par_chunks_mut(chunk).chain(u.par_chunks_mut(chunk)).enumerate().for_each(|(i, o)| {
            let (m, first) = if i * chunk < ffn { (0, i * chunk) } else { (1, i * chunk - ffn) };
            rows(mats[m].0, mats[m].1, dim, x, first, o);
        });
    });
    let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
    let hq = quantize(&h);
    pool.install(|| {
        use rayon::prelude::*;
        out.par_chunks_mut(128).enumerate().for_each(|(i, o)| rows(mats[2].0, mats[2].1, ffn, &hq, i * 128, o));
    });
}
