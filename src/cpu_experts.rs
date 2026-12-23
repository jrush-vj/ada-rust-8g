//! Routed experts on the CPU for MTP checks (ADA_HYBRID=1, see engine/hybrid.rs), after Strata's hybrid expert
//! path (MIT; src/core/expert_source.cpp expert_pool_dispatch_multi, src/kernels/cpu/pool.cpp run_split_multi_native).
//!
//! A check reads up to 4 tokens. Each expert the VRAM cache does not hold is computed here straight from the
//! page-locked copy of the GGUF blocks: every weight is decoded once and applied to all the tokens that chose the
//! expert. The work is split by rows, not by experts, over pinned spinning workers in two phases: gate and up rows of
//! every expert (each row pair gives h = silu(gate . x) * (up . x)), then the down rows, each worker owning a stretch
//! of output rows summed over all the experts (no atomics, a fixed order).
//!
//! The arithmetic follows the GPU's union kernels (kernels/packed.cuh, native_expert.cuh) in FP32: weights decoded as
//! scale * level (IQ4_XS) and d * q - m (Q4_K), products with the unrounded input; only the summation order differs.

use crate::quant::{self, Kind};
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Model width, expert width and the most tokens of a check.
pub const D: usize = 2048;
pub const FF: usize = 512;
pub const MAX_T: usize = 4;

/// Gate/up rows per phase-1 unit and down rows per phase-2 unit.
const ROWS1: usize = 16;
const ROWS2: usize = 32;

const KVALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// One expert of a check: its three matrices (raw GGUF blocks of this expert) and each token's router weight
/// (0 = the token did not choose it).
#[derive(Clone, Copy)]
pub struct ExpertJob {
    pub mats: [(Kind, *const u8); 3],
    pub w: [f32; MAX_T],
}

// SAFETY: the pointers are into page-locked or mapped expert memory that lives as long as the engine.
unsafe impl Send for ExpertJob {}
unsafe impl Sync for ExpertJob {}

#[inline(always)]
unsafe fn f16(b: *const u8) -> f32 {
    quant::f16_to_f32((b as *const u16).read_unaligned())
}

#[inline(always)]
unsafe fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

/// Rows of `nb` IQ4_XS blocks times N inputs: out[t] = row . xs[t].
#[inline(always)]
unsafe fn iq4xs_dot<const N: usize>(row: *const u8, nb: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    let table = _mm_loadu_si128(KVALUES.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0f);
    let mut a = [_mm256_setzero_ps(); N];
    let mut c = [_mm256_setzero_ps(); N];
    let f = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v));
    for k in 0..nb {
        let b = row.add(136 * k);
        let d = f16(b);
        let sh = (b.add(2) as *const u16).read_unaligned() as u32;
        for ib in 0..8 {
            let ls = ((*b.add(4 + ib / 2) as u32 >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            // as the GPU: scale = d * (ls - 32), weight = scale * level
            let s = _mm256_set1_ps(d * (ls as i32 - 32) as f32);
            let q = _mm_loadu_si128(b.add(8 + 16 * ib) as *const __m128i);
            let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, m4));
            let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), m4));
            let w0 = _mm256_mul_ps(s, f(lo));
            let w1 = _mm256_mul_ps(s, f(_mm_srli_si128::<8>(lo)));
            let w2 = _mm256_mul_ps(s, f(hi));
            let w3 = _mm256_mul_ps(s, f(_mm_srli_si128::<8>(hi)));
            let off = 256 * k + 32 * ib;
            for t in 0..N {
                let x = xs[t].add(off);
                a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), a[t]);
                c[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(8)), c[t]);
                a[t] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x.add(16)), a[t]);
                c[t] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x.add(24)), c[t]);
            }
        }
    }
    for t in 0..N {
        out[t] = hsum(_mm256_add_ps(a[t], c[t]));
    }
}

#[inline(always)]
fn k4_scale_min(j: usize, q: &[u8; 12]) -> (u32, u32) {
    if j < 4 {
        ((q[j] & 63) as u32, (q[j + 4] & 63) as u32)
    } else {
        (((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4)) as u32, ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as u32)
    }
}

/// The same for Q4_K blocks: weight = (d * scale) * q - dmin * min, as one fused multiply-add like the GPU's.
#[inline(always)]
unsafe fn q4k_dot<const N: usize>(row: *const u8, nb: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    let m4 = _mm256_set1_epi8(0x0f);
    let mut a = [_mm256_setzero_ps(); N];
    let mut c = [_mm256_setzero_ps(); N];
    let f = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
    for k in 0..nb {
        let b = row.add(144 * k);
        let (d, dmin) = (f16(b), f16(b.add(2)));
        let sc: [u8; 12] = (b.add(4) as *const [u8; 12]).read_unaligned();
        for g in 0..4 {
            let q = _mm256_loadu_si256(b.add(16 + 32 * g) as *const __m256i);
            for high in 0..2 {
                let j = 2 * g + high;
                let (s, m) = k4_scale_min(j, &sc);
                let dv = _mm256_set1_ps(d * s as f32);
                let mv = _mm256_set1_ps(-(dmin * m as f32));
                let nib = if high == 0 { _mm256_and_si256(q, m4) } else { _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4) };
                let (l, h) = (_mm256_castsi256_si128(nib), _mm256_extracti128_si256::<1>(nib));
                let w0 = _mm256_fmadd_ps(dv, f(l), mv);
                let w1 = _mm256_fmadd_ps(dv, f(_mm_srli_si128::<8>(l)), mv);
                let w2 = _mm256_fmadd_ps(dv, f(h), mv);
                let w3 = _mm256_fmadd_ps(dv, f(_mm_srli_si128::<8>(h)), mv);
                let off = 256 * k + 32 * j;
                for t in 0..N {
                    let x = xs[t].add(off);
                    a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), a[t]);
                    c[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(8)), c[t]);
                    a[t] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x.add(16)), a[t]);
                    c[t] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x.add(24)), c[t]);
                }
            }
        }
    }
    for t in 0..N {
        out[t] = hsum(_mm256_add_ps(a[t], c[t]));
    }
}

/// 32 weights (unsigned codes in `q`) times N inputs at `off`: w = dv * q + mv, the first 16 with (dv0, mv0), the last
/// 16 with (dv1, mv1).
#[inline(always)]
unsafe fn acc32<const N: usize>(q: __m256i, dv0: __m256, mv0: __m256, dv1: __m256, mv1: __m256, off: usize,
                                xs: &[*const f32; MAX_T], a: &mut [__m256; N], c: &mut [__m256; N]) {
    let f = |v: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v));
    let (l, h) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
    let w0 = _mm256_fmadd_ps(dv0, f(l), mv0);
    let w1 = _mm256_fmadd_ps(dv0, f(_mm_srli_si128::<8>(l)), mv0);
    let w2 = _mm256_fmadd_ps(dv1, f(h), mv1);
    let w3 = _mm256_fmadd_ps(dv1, f(_mm_srli_si128::<8>(h)), mv1);
    for t in 0..N {
        let x = xs[t].add(off);
        a[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x), a[t]);
        c[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(8)), c[t]);
        a[t] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(x.add(16)), a[t]);
        c[t] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(x.add(24)), c[t]);
    }
}

/// Rows of `nb` Q5_K blocks times N inputs (the Q4_K layout plus a fifth bit per weight in qh).
#[inline(always)]
unsafe fn q5k_dot<const N: usize>(row: *const u8, nb: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    let m4 = _mm256_set1_epi8(0x0f);
    let one = _mm256_set1_epi8(1);
    let mut a = [_mm256_setzero_ps(); N];
    let mut c = [_mm256_setzero_ps(); N];
    for k in 0..nb {
        let b = row.add(176 * k);
        let (d, dmin) = (f16(b), f16(b.add(2)));
        let sc: [u8; 12] = (b.add(4) as *const [u8; 12]).read_unaligned();
        let qh = _mm256_loadu_si256(b.add(16) as *const __m256i);
        for g in 0..4 {
            let q = _mm256_loadu_si256(b.add(48 + 32 * g) as *const __m256i);
            for high in 0..2 {
                let j = 2 * g + high;
                let (s, m) = k4_scale_min(j, &sc);
                let dv = _mm256_set1_ps(d * s as f32);
                let mv = _mm256_set1_ps(-(dmin * m as f32));
                let nib = if high == 0 { _mm256_and_si256(q, m4) } else { _mm256_and_si256(_mm256_srli_epi16::<4>(q), m4) };
                let bit = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(j as i32)), one);
                let q5 = _mm256_or_si256(nib, _mm256_slli_epi16::<4>(bit));
                acc32::<N>(q5, dv, mv, dv, mv, 256 * k + 32 * j, xs, &mut a, &mut c);
            }
        }
    }
    for t in 0..N {
        out[t] = hsum(_mm256_add_ps(a[t], c[t]));
    }
}

/// Rows of `nb` Q6_K blocks times N inputs (ql: 4 low bits, qh: 2 high bits, int8 scale per 16 weights, offset 32).
#[inline(always)]
unsafe fn q6k_dot<const N: usize>(row: *const u8, nb: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    let m4 = _mm256_set1_epi8(0x0f);
    let m3 = _mm256_set1_epi8(3);
    let mut a = [_mm256_setzero_ps(); N];
    let mut c = [_mm256_setzero_ps(); N];
    for k in 0..nb {
        let b = row.add(210 * k);
        let d = f16(b.add(208));
        let scales = b.add(192) as *const i8;
        for half in 0..2 {
            let ql = b.add(64 * half);
            let qh = _mm256_loadu_si256(b.add(128 + 32 * half) as *const __m256i);
            let la = _mm256_loadu_si256(ql as *const __m256i);
            let lb = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let hi = |shift: i32| _mm256_slli_epi16::<4>(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(shift)), m3));
            let parts = [
                _mm256_or_si256(_mm256_and_si256(la, m4), hi(0)),
                _mm256_or_si256(_mm256_and_si256(lb, m4), hi(2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(la), m4), hi(4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(lb), m4), hi(6)),
            ];
            for (p, q) in parts.into_iter().enumerate() {
                let s0 = d * *scales.add(8 * half + 2 * p) as f32;
                let s1 = d * *scales.add(8 * half + 2 * p + 1) as f32;
                let (dv0, dv1) = (_mm256_set1_ps(s0), _mm256_set1_ps(s1));
                let (mv0, mv1) = (_mm256_set1_ps(-32.0 * s0), _mm256_set1_ps(-32.0 * s1));
                acc32::<N>(q, dv0, mv0, dv1, mv1, 256 * k + 128 * half + 32 * p, xs, &mut a, &mut c);
            }
        }
    }
    for t in 0..N {
        out[t] = hsum(_mm256_add_ps(a[t], c[t]));
    }
}

thread_local! {
    static ROW: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Any other format: the row decoded to FP32, then plain dot products (slow, for completeness).
unsafe fn generic_dot(kind: Kind, row: *const u8, cols: usize, n: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    let bytes = cols / kind.block().0 * kind.block().1;
    ROW.with(|r| {
        let mut w = r.borrow_mut();
        w.resize(cols, 0.0);
        quant::decode(kind, std::slice::from_raw_parts(row, bytes), &mut w);
        for t in 0..n {
            let (mut a, mut c) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut i = 0;
            while i + 16 <= cols {
                a = _mm256_fmadd_ps(_mm256_loadu_ps(w.as_ptr().add(i)), _mm256_loadu_ps(xs[t].add(i)), a);
                c = _mm256_fmadd_ps(_mm256_loadu_ps(w.as_ptr().add(i + 8)), _mm256_loadu_ps(xs[t].add(i + 8)), c);
                i += 16;
            }
            let mut sum = hsum(_mm256_add_ps(a, c));
            while i < cols { sum += w[i] * *xs[t].add(i); i += 1; }
            out[t] = sum;
        }
    });
}

/// ADA_HYBRID_I16=1 (changes the output slightly): gate and up rows of IQ4_XS take the input rounded to 16 bits per
/// 256 values (relative error about 2e-5 of the block's largest value) and multiply in integers (pmaddwd), half the
/// floating-point work of the exact path.
pub fn i16_input() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::flags::is("ADA_HYBRID_I16", "1"))
}

/// x rounded to 16 bits with one scale per 256 values.
fn quantize16(x: &[f32], q: &mut [i16], s: &mut [f32]) {
    for ((xs, qs), d) in x.chunks_exact(256).zip(q.chunks_exact_mut(256)).zip(s.iter_mut()) {
        let amax = xs.iter().fold(0f32, |m, &v| m.max(v.abs()));
        *d = amax / 32767.0;
        let inv = if amax > 0.0 { 32767.0 / amax } else { 0.0 };
        for (o, &v) in qs.iter_mut().zip(xs) {
            *o = (v * inv).round().clamp(-32767.0, 32767.0) as i16;
        }
    }
}

/// As iq4xs_dot with 16-bit inputs (xq) and their scales per 256 (xd).
#[inline(always)]
unsafe fn iq4xs_dot16<const N: usize>(row: *const u8, nb: usize, xq: &[*const i16; MAX_T], xd: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    let table = _mm_loadu_si128(KVALUES.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0f);
    let mut acc = [_mm256_setzero_ps(); N];
    for k in 0..nb {
        let b = row.add(136 * k);
        let d = f16(b);
        let sh = (b.add(2) as *const u16).read_unaligned() as u32;
        let mut blk = [_mm256_setzero_ps(); N];
        for ib in 0..8 {
            let ls = ((*b.add(4 + ib / 2) as u32 >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
            let s = _mm256_set1_ps(d * (ls as i32 - 32) as f32);
            let q = _mm_loadu_si128(b.add(8 + 16 * ib) as *const __m128i);
            let lo = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(table, _mm_and_si128(q, m4)));
            let hi = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), m4)));
            let off = 256 * k + 32 * ib;
            for t in 0..N {
                let x = xq[t].add(off);
                let p = _mm256_add_epi32(_mm256_madd_epi16(lo, _mm256_loadu_si256(x as *const __m256i)),
                                         _mm256_madd_epi16(hi, _mm256_loadu_si256(x.add(16) as *const __m256i)));
                blk[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), s, blk[t]);
            }
        }
        for t in 0..N {
            acc[t] = _mm256_fmadd_ps(blk[t], _mm256_set1_ps(*xd[t].add(k)), acc[t]);
        }
    }
    for t in 0..N {
        out[t] = hsum(acc[t]);
    }
}

#[inline(always)]
unsafe fn dot16(row: *const u8, nb: usize, n: usize, xq: &[*const i16; MAX_T], xd: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    match n {
        0 => {}
        1 => iq4xs_dot16::<1>(row, nb, xq, xd, out),
        2 => iq4xs_dot16::<2>(row, nb, xq, xd, out),
        3 => iq4xs_dot16::<3>(row, nb, xq, xd, out),
        _ => iq4xs_dot16::<4>(row, nb, xq, xd, out),
    }
}

#[inline(always)]
unsafe fn dot_n<const N: usize>(kind: Kind, row: *const u8, cols: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    match kind {
        Kind::Iq4Xs => iq4xs_dot::<N>(row, cols / 256, xs, out),
        Kind::Q4K => q4k_dot::<N>(row, cols / 256, xs, out),
        Kind::Q5K => q5k_dot::<N>(row, cols / 256, xs, out),
        Kind::Q6K => q6k_dot::<N>(row, cols / 256, xs, out),
        _ => generic_dot(kind, row, cols, N, xs, out),
    }
}

/// out[t] = row . xs[t] for the first n inputs (rows of `cols` weights).
#[inline(always)]
unsafe fn dot(kind: Kind, row: *const u8, cols: usize, n: usize, xs: &[*const f32; MAX_T], out: &mut [f32; MAX_T]) {
    match n {
        0 => {}
        1 => dot_n::<1>(kind, row, cols, xs, out),
        2 => dot_n::<2>(kind, row, cols, xs, out),
        3 => dot_n::<3>(kind, row, cols, xs, out),
        _ => dot_n::<4>(kind, row, cols, xs, out),
    }
}

fn row_bytes(kind: Kind, cols: usize) -> usize {
    cols / kind.block().0 * kind.block().1
}

#[repr(align(64))]
struct Counter(AtomicUsize);

/// One layer's CPU experts for a check of n tokens: x (n x D) -> out (n x D), the experts' outputs weighted and summed.
pub struct Job {
    n: usize,
    x: *const f32,
    out: *mut f32,
    experts: Vec<ExpertJob>,
    /// The tokens of each expert (indices of nonzero weights) and how many.
    active: Vec<([usize; MAX_T], usize)>,
    /// h per (expert, token): MAX_T x FF floats per expert.
    _h: Vec<f32>,
    hp: *mut f32,
    /// ADA_HYBRID_I16: x rounded to 16 bits and its scales per 256 (empty otherwise).
    xq: Vec<i16>,
    xd: Vec<f32>,
    total1: usize,
    total2: usize,
    next1: Counter,
    done1: Counter,
    next2: Counter,
    done2: Counter,
    /// When set: a counter in page-locked memory raised to `signal.1` once every output row is written (the GPU
    /// waits on it, see kernels/hybrid.cuh wait_flag).
    signal: Option<(*mut u32, u32)>,
}

// SAFETY: workers write disjoint rows of h and out (each unit owns its rows); x is read only.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// # Safety
    /// `x` must hold n x D floats and `out` room for n x D, both valid until the job completes (including the scoped join on error).
    pub unsafe fn new(n: usize, x: *const f32, out: *mut f32, experts: Vec<ExpertJob>) -> Job {
        assert!((1..=MAX_T).contains(&n));
        let active = experts.iter().map(|e| {
            let mut ts = [0usize; MAX_T];
            let mut c = 0;
            for t in 0..n {
                if e.w[t] != 0.0 {
                    ts[c] = t;
                    c += 1;
                }
            }
            (ts, c)
        }).collect();
        let total1 = experts.len() * FF.div_ceil(ROWS1);
        let mut h = vec![0f32; experts.len() * MAX_T * FF];
        let hp = h.as_mut_ptr();
        let (mut xq, mut xd) = (Vec::new(), Vec::new());
        if i16_input() {
            xq = vec![0i16; n * D];
            xd = vec![0f32; n * D / 256];
            quantize16(std::slice::from_raw_parts(x, n * D), &mut xq, &mut xd);
        }
        Job {
            n, x, out, experts, active, _h: h, hp, xq, xd, total1, total2: D.div_ceil(ROWS2),
            next1: Counter(AtomicUsize::new(0)), done1: Counter(AtomicUsize::new(0)),
            next2: Counter(AtomicUsize::new(0)), done2: Counter(AtomicUsize::new(0)),
            signal: None,
        }
    }

    /// # Safety
    /// `flag` must stay valid (page-locked) memory; it is written once with `value` when the job is done.
    pub unsafe fn signal(mut self, flag: *mut u32, value: u32) -> Job {
        self.signal = Some((flag, value));
        self
    }

    /// Gate and up rows r0.. of expert `ei`, into h.
    unsafe fn unit1(&self, ei: usize, r0: usize) {
        let e = &self.experts[ei];
        let (ts, cnt) = self.active[ei];
        if cnt == 0 {
            return;
        }
        let mut xs = [std::ptr::null::<f32>(); MAX_T];
        for i in 0..cnt {
            xs[i] = self.x.add(ts[i] * D);
        }
        let (gk, gp) = e.mats[0];
        let (uk, up) = e.mats[1];
        let (gb, ub) = (row_bytes(gk, D), row_bytes(uk, D));
        let h = self.hp;
        let (mut g, mut u) = ([0f32; MAX_T], [0f32; MAX_T]);
        let int = !self.xq.is_empty() && gk == Kind::Iq4Xs && uk == Kind::Iq4Xs;
        let (mut xq, mut xd) = ([std::ptr::null::<i16>(); MAX_T], [std::ptr::null::<f32>(); MAX_T]);
        if int {
            for i in 0..cnt {
                xq[i] = self.xq.as_ptr().add(ts[i] * D);
                xd[i] = self.xd.as_ptr().add(ts[i] * D / 256);
            }
        }
        for r in r0..(r0 + ROWS1).min(FF) {
            if int {
                dot16(gp.add(r * gb), D / 256, cnt, &xq, &xd, &mut g);
                dot16(up.add(r * ub), D / 256, cnt, &xq, &xd, &mut u);
            } else {
                dot(gk, gp.add(r * gb), D, cnt, &xs, &mut g);
                dot(uk, up.add(r * ub), D, cnt, &xs, &mut u);
            }
            for i in 0..cnt {
                *h.add((ei * MAX_T + ts[i]) * FF + r) = g[i] / (1.0 + (-g[i]).exp()) * u[i];
            }
        }
    }

    /// Down rows r0.. of every expert, weighted and summed per token, into out.
    unsafe fn unit2(&self, r0: usize) {
        let r1 = (r0 + ROWS2).min(D);
        let mut acc = [[0f32; MAX_T]; ROWS2];
        let h = self.hp as *const f32;
        let mut d = [0f32; MAX_T];
        for (ei, e) in self.experts.iter().enumerate() {
            let (ts, cnt) = self.active[ei];
            if cnt == 0 {
                continue;
            }
            let mut hs = [std::ptr::null::<f32>(); MAX_T];
            for i in 0..cnt {
                hs[i] = h.add((ei * MAX_T + ts[i]) * FF);
            }
            let (dk, dp) = e.mats[2];
            let db = row_bytes(dk, FF);
            for r in r0..r1 {
                dot(dk, dp.add(r * db), FF, cnt, &hs, &mut d);
                let a = &mut acc[r - r0];
                for i in 0..cnt {
                    a[ts[i]] = e.w[ts[i]].mul_add(d[i], a[ts[i]]);
                }
            }
        }
        for t in 0..self.n {
            for r in r0..r1 {
                *self.out.add(t * D + r) = acc[r - r0][t];
            }
        }
    }

    /// Takes units until there are none left (any number of threads at once).
    fn work(&self) {
        let per = FF.div_ceil(ROWS1);
        loop {
            let u = self.next1.0.fetch_add(1, Relaxed);
            if u >= self.total1 {
                break;
            }
            // SAFETY: unit u owns rows (u % per) * ROWS1.. of expert u / per in h.
            unsafe { self.unit1(u / per, (u % per) * ROWS1) };
            self.done1.0.fetch_add(1, Release);
        }
        while self.done1.0.load(Acquire) < self.total1 {
            std::hint::spin_loop();
        }
        loop {
            let u = self.next2.0.fetch_add(1, Relaxed);
            if u >= self.total2 {
                break;
            }
            // SAFETY: unit u owns output rows u * ROWS2.. of every token.
            unsafe { self.unit2(u * ROWS2) };
            if self.done2.0.fetch_add(1, AcqRel) + 1 == self.total2 {
                if let Some((flag, value)) = self.signal {
                    // every row is written (the other units' AcqRel increments happened before this one)
                    std::sync::atomic::fence(SeqCst);
                    // SAFETY: as promised to `signal`.
                    unsafe { (*(flag as *const std::sync::atomic::AtomicU32)).store(value, SeqCst) };
                }
            }
        }
    }

    fn finished(&self) -> bool {
        self.done2.0.load(Acquire) >= self.total2
    }
}

struct Shared {
    epoch: AtomicUsize,
    job: Mutex<Option<Arc<Job>>>,
    sleeping: Vec<AtomicBool>,
    threads: Mutex<Vec<std::thread::Thread>>,
    spin: Duration,
}

/// Worker threads pinned one to a CPU, spinning between jobs for a while, then parked.
pub struct Pool {
    shared: Arc<Shared>,
    pub workers: usize,
}

fn pin_to(cpu: usize) {
    // SAFETY: a zeroed cpu_set_t is a valid empty set; the call only affects this thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

impl Pool {
    /// One worker per CPU in `cpus`; they spin `spin` after each job before parking.
    pub fn new(cpus: &[usize], spin: Duration) -> Pool {
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            job: Mutex::new(None),
            sleeping: cpus.iter().map(|_| AtomicBool::new(false)).collect(),
            threads: Mutex::new(Vec::new()),
            spin,
        });
        for (i, &cpu) in cpus.iter().enumerate() {
            let sh = shared.clone();
            let handle = std::thread::Builder::new()
                .name(format!("ada-cpu-expert-{i}"))
                .spawn(move || worker(i, cpu, sh))
                .expect("spawn CPU expert worker");
            shared.threads.lock().unwrap().push(handle.thread().clone());
        }
        Pool { shared, workers: cpus.len() }
    }

    /// Join on scope exit, including GPU launch errors before the normal join.
    pub(crate) fn start_scoped(&self, job: Arc<Job>) -> Pending {
        let pending = Pending(job);
        self.submit_any(pending.0.clone());
        pending
    }

    /// Hands `job` to the workers and returns at once (it must signal its end, see `Job::signal`).
    pub fn submit(&self, job: Arc<Job>) {
        assert!(self.workers > 0, "an asynchronous job needs workers");
        self.submit_any(job);
    }

    fn submit_any(&self, job: Arc<Job>) {
        *self.shared.job.lock().unwrap() = Some(job);
        self.shared.epoch.fetch_add(1, SeqCst);
        for (i, s) in self.shared.sleeping.iter().enumerate() {
            if s.load(SeqCst) {
                self.shared.threads.lock().unwrap()[i].unpark();
            }
        }
    }

    /// Runs `job` on the workers and the calling thread; returns when every output row is written.
    pub fn run(&self, job: Arc<Job>) {
        self.submit_any(job.clone());
        job.work();
        while !job.finished() {
            std::hint::spin_loop();
        }
    }
}

fn worker(i: usize, cpu: usize, sh: Arc<Shared>) {
    pin_to(cpu);
    let mut seen = sh.epoch.load(SeqCst);
    loop {
        let mut since = Instant::now();
        let mut spins = 0u32;
        loop {
            let e = sh.epoch.load(Acquire);
            if e != seen {
                seen = e;
                break;
            }
            spins += 1;
            if spins % 256 == 0 && since.elapsed() > sh.spin {
                sh.sleeping[i].store(true, SeqCst);
                if sh.epoch.load(SeqCst) == seen {
                    std::thread::park();
                }
                sh.sleeping[i].store(false, SeqCst);
                since = Instant::now();
            } else {
                std::hint::spin_loop();
            }
        }
        let job = sh.job.lock().unwrap().clone();
        if let Some(job) = job {
            job.work();
        }
    }
}

/// ADA_HYBRID_CPUS: the CPUs of the workers (default 2,4,6,8,10,12,13,14,15: one thread on each P-core but the
/// first, and one E-core cluster, as Strata's 9 workers; the calling thread works too).
pub fn worker_cpus() -> Vec<usize> {
    // default: one thread on each P-core but the first and every E-core (13; 2026-12-18 both E-core clusters measured
    // 0.6-1 ms faster per check than one, the P-cores' second threads slower)
    let s = crate::flags::var("ADA_HYBRID_CPUS").unwrap_or("2,4,6,8,10,12,13,14,15,16,17,18,19");
    s.split(',').filter_map(|v| v.trim().parse().ok()).collect()
}

/// ADA_HYBRID_SPIN_US: how long idle workers spin before parking (default 3000 us).
pub fn spin_time() -> Duration {
    Duration::from_micros(crate::flags::var("ADA_HYBRID_SPIN_US").and_then(|v| v.parse().ok()).unwrap_or(3000))
}

/// `ada cpu-experts MODEL`: the CPU expert kernels against an f64 reference, and their speed for 1 to 4 tokens with
/// the worker pool (experts copied to ordinary memory first, more than the L3 cache holds).
pub fn bench(path: &str) -> crate::cuda::Res<()> {
    let model = crate::gguf::Model::open(path)?;
    let mut seed = 12345u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    // 6 experts of each of 40 layers (about 400 MB)
    let per_layer = 6;
    let mut store: Vec<Vec<u8>> = Vec::new();
    let mut experts: Vec<[(Kind, usize); 3]> = Vec::new();
    for layer in 0..40 {
        let t: Vec<&crate::gguf::Tensor> = ["gate", "up", "down"].iter().map(|m| model.tensor(&format!("blk.{layer}.ffn_{m}_exps.weight"))).collect::<crate::cuda::Res<_>>()?;
        for j in 0..per_layer {
            let e = (j * 41 + layer * 7) % 256;
            let mut ids = [(Kind::F32, 0usize); 3];
            for m in 0..3 {
                let size = t[m].bytes / t[m].shape[2];
                store.push(model.data(t[m])[e * size..][..size].to_vec());
                ids[m] = (t[m].kind, store.len() - 1);
            }
            experts.push(ids);
        }
    }
    println!("types: gate {:?}, up {:?}, down {:?}", experts[0][0].0, experts[0][1].0, experts[0][2].0);
    let x: Vec<f32> = (0..MAX_T * D).map(|_| rand()).collect();
    let mut out = vec![0f32; MAX_T * D];
    let job_of = |layer: usize, n: usize, mask: &dyn Fn(usize, usize) -> bool, w: &mut dyn FnMut() -> f32| -> Vec<ExpertJob> {
        (0..per_layer).map(|j| {
            let ids = experts[layer * per_layer + j];
            let mut wt = [0f32; MAX_T];
            for (t, v) in wt.iter_mut().enumerate().take(n) {
                if mask(j, t) { *v = w().abs() + 0.01; }
            }
            ExpertJob { mats: std::array::from_fn(|m| (ids[m].0, store[ids[m].1].as_ptr())), w: wt }
        }).collect()
    };
    // accuracy: the first layer of each format mix, 3 tokens, every expert chosen by every token but token 1 skips expert 2
    let mut mixes = Vec::new();
    for layer in 0..40 {
        let k = experts[layer * per_layer].map(|m| m.0);
        if mixes.contains(&k) { continue; }
        mixes.push(k);
        let n = 3;
        let mut wr = || 0.3f32;
        let jobs = job_of(layer, n, &|j, t| !(j == 2 && t == 1), &mut wr);
        let pool = Pool::new(&[], Duration::from_micros(10));
        // SAFETY: x and out outlive the run.
        pool.run(Arc::new(unsafe { Job::new(n, x.as_ptr(), out.as_mut_ptr(), jobs.clone()) }));
        let dec = |k: Kind, p: *const u8, rows: usize, cols: usize| {
            let mut w = vec![0f32; rows * cols];
            // SAFETY: p points at a whole matrix of this expert.
            quant::decode(k, unsafe { std::slice::from_raw_parts(p, row_bytes(k, cols) * rows) }, &mut w);
            w
        };
        let mut worst = 0f64;
        for t in 0..n {
            let xv: Vec<f64> = x[t * D..(t + 1) * D].iter().map(|&v| v as f64).collect();
            let mut want = vec![0f64; D];
            for e in &jobs {
                if e.w[t] == 0.0 { continue; }
                let mv = |w: &[f32], v: &[f64], cols: usize| -> Vec<f64> { w.chunks_exact(cols).map(|r| r.iter().zip(v).map(|(&a, &b)| a as f64 * b).sum()).collect() };
                let g = mv(&dec(e.mats[0].0, e.mats[0].1, FF, D), &xv, D);
                let u = mv(&dec(e.mats[1].0, e.mats[1].1, FF, D), &xv, D);
                let h: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
                let y = mv(&dec(e.mats[2].0, e.mats[2].1, D, FF), &h, FF);
                want.iter_mut().zip(&y).for_each(|(a, b)| *a += e.w[t] as f64 * b);
            }
            let (mut diff, mut norm) = (0f64, 0f64);
            for (a, b) in out[t * D..(t + 1) * D].iter().zip(&want) {
                diff += (*a as f64 - b).powi(2);
                norm += b * b;
            }
            worst = worst.max((diff / norm).sqrt());
        }
        println!("layer {layer} ({:?}/{:?}/{:?}), 3 tokens x 6 experts: relative error vs f64 {worst:.2e}", k[0], k[1], k[2]);
    }
    // speed
    let all = worker_cpus();
    for workers in [0usize, 4, 9, all.len()] {
        let pool = Pool::new(&all[..workers.min(all.len())], spin_time());
        for n in 1..=MAX_T {
            let reps = 3;
            let start = Instant::now();
            for _ in 0..reps {
                for layer in 0..40 {
                    let mut wr = || 0.2f32;
                    let jobs = job_of(layer, n, &|_, _| true, &mut wr);
                    // SAFETY: x and out outlive the run.
                    pool.run(Arc::new(unsafe { Job::new(n, x.as_ptr(), out.as_mut_ptr(), jobs) }));
                }
            }
            let s = start.elapsed().as_secs_f64() / (reps * 40) as f64;
            let bytes: usize = (0..per_layer).map(|j| experts[j].iter().map(|&(_, i)| store[i].len()).sum::<usize>()).sum();
            println!("{:2} workers + caller, {n} token(s), {per_layer} experts: {:.0} us per layer, {:.1} GB/s of expert bytes",
                pool.workers, s * 1e6, bytes as f64 / s / 1e9);
        }
    }
    Ok(())
}

#[must_use]
pub(crate) struct Pending(Arc<Job>);

impl Drop for Pending {
    fn drop(&mut self) {
        self.0.work();
        while !self.0.finished() { std::hint::spin_loop(); }
    }
}

#[test]
fn early_return_finishes_pending_output() {
    fn fail_after_submit(job: Arc<Job>) -> Result<(), ()> {
        let _pending = Pending(job);
        Err(())?;
        Ok(())
    }
    let x = vec![0.; D];
    let mut y = vec![f32::NAN; D];
    // SAFETY: both vectors outlive the join. No experts means an all-zero sum.
    let job = Arc::new(unsafe { Job::new(1, x.as_ptr(), y.as_mut_ptr(), vec![]) });
    assert!(fail_after_submit(job.clone()).is_err());
    assert!(job.finished());
    assert!(y.iter().all(|&v| v == 0.));
}
