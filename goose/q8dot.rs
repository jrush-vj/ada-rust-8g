//! The Rust twin of q8dot.goose: plain safe loops, and the AVX2 the engine would really use.
use std::hint::black_box;
use std::time::Instant;

fn plain(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], out: &mut [f32]) {
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = 0f32;
        for b in 0..64 {
            let a = &w[r * 2048 + b * 32..][..32];
            let v = &x[b * 32..][..32];
            let s: i32 = a.iter().zip(v).map(|(&a, &v)| a as i32 * v as i32).sum();
            acc += s as f32 * ws[r * 64 + b] * xs[b];
        }
        *o = acc;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2(w: &[i8], ws: &[f32], x: &[i8], xs: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    assert!(w.len() >= out.len() * 2048 && ws.len() >= out.len() * 64 && x.len() >= 2048 && xs.len() >= 64);
    let ones = _mm256_set1_epi16(1);
    for (r, o) in out.iter_mut().enumerate() {
        let mut acc = _mm256_setzero_ps();
        // eight blocks of 32 at a time, one lane of the result each
        for g in 0..8 {
            let mut s = [_mm256_setzero_si256(); 8];
            for (k, sk) in s.iter_mut().enumerate() {
                let b = g * 8 + k;
                let a = _mm256_loadu_si256(w.as_ptr().add(r * 2048 + b * 32).cast());
                let v = _mm256_loadu_si256(x.as_ptr().add(b * 32).cast());
                let products = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(v, a));
                *sk = _mm256_madd_epi16(products, ones);
            }
            let ab = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
            let cd = _mm256_hadd_epi32(_mm256_hadd_epi32(s[4], s[5]), _mm256_hadd_epi32(s[6], s[7]));
            let sums = _mm256_add_epi32(_mm256_permute2x128_si256(ab, cd, 0x20), _mm256_permute2x128_si256(ab, cd, 0x31));
            let scale = _mm256_mul_ps(_mm256_loadu_ps(ws.as_ptr().add(r * 64 + g * 8)), _mm256_loadu_ps(xs.as_ptr().add(g * 8)));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), scale, acc);
        }
        let mut lanes = [0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        *o = lanes.iter().sum();
    }
}

fn main() {
    let w: Vec<i8> = (0..512 * 2048).map(|i: i64| ((i * 37 + 11) % 255 - 127) as i8).collect();
    let ws: Vec<f32> = (0..512 * 64).map(|i| (i % 13 + 1) as f32 / 1000.0).collect();
    let x: Vec<i8> = (0..2048).map(|i: i64| ((i * 91 + 5) % 255 - 127) as i8).collect();
    let xs: Vec<f32> = (0..64).map(|i| (i % 7 + 1) as f32 / 100.0).collect();
    let mut out = vec![0f32; 512];
    let kernels: [(&str, unsafe fn(&[i8], &[f32], &[i8], &[f32], &mut [f32])); 2] = [("rust plain", plain), ("rust AVX2", avx2)];
    for (name, f) in kernels {
        let (mut sum, mut best) = (0f64, f64::MAX);
        for _ in 0..5 {
            let t = Instant::now();
            for rep in 0..400 {
                // SAFETY: this CPU has AVX2 and the slices have the sizes the kernel asserts.
                unsafe { f(black_box(&w), &ws, black_box(&x), &xs, &mut out) };
                sum += out[rep % 512] as f64;
            }
            best = best.min(t.elapsed().as_secs_f64() / 400.0);
        }
        println!("{name:12} {:8.2} us   checksum {sum}", best * 1e6);
    }
}
