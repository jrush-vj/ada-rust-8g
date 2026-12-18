//! Every tensor format the Qwen GGUFs on this machine use, decoded to f32 in Rust.
//!
//! The block layouts and arithmetic follow ggml's reference decoders (MIT); the codebooks are generated at build
//! time from ggml-common.h. `ada check-quant` compares the output with ggml bit for bit.

#[allow(non_upper_case_globals, dead_code)]
mod tables {
    include!(concat!(env!("OUT_DIR"), "/tables.rs"));
}
use tables::{iq1s_grid, iq2s_grid, iq2xs_grid, iq2xxs_grid, iq3s_grid, iq3xxs_grid, kvalues_iq4nl};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
}

impl Kind {
    /// From the ggml type number stored in the file.
    pub fn from_id(id: u32) -> Option<Kind> {
        use Kind::*;
        Some(match id {
            0 => F32,
            1 => F16,
            2 => Q4_0,
            8 => Q8_0,
            12 => Q4K,
            13 => Q5K,
            14 => Q6K,
            16 => Iq2Xxs,
            17 => Iq2Xs,
            18 => Iq3Xxs,
            20 => Iq4Nl,
            21 => Iq3S,
            22 => Iq2S,
            23 => Iq4Xs,
            29 => Iq1M,
            30 => Bf16,
            _ => return None,
        })
    }

    pub fn id(self) -> u32 {
        use Kind::*;
        match self {
            F32 => 0,
            F16 => 1,
            Q4_0 => 2,
            Q8_0 => 8,
            Q4K => 12,
            Q5K => 13,
            Q6K => 14,
            Iq2Xxs => 16,
            Iq2Xs => 17,
            Iq3Xxs => 18,
            Iq4Nl => 20,
            Iq3S => 21,
            Iq2S => 22,
            Iq4Xs => 23,
            Iq1M => 29,
            Bf16 => 30,
        }
    }

    /// (values per block, bytes per block)
    pub fn block(self) -> (usize, usize) {
        use Kind::*;
        match self {
            F32 => (1, 4),
            F16 | Bf16 => (1, 2),
            Q4_0 => (32, 18),
            Q8_0 => (32, 34),
            Iq4Nl => (32, 18),
            Q4K => (256, 144),
            Q5K => (256, 176),
            Q6K => (256, 210),
            Iq2Xxs => (256, 66),
            Iq2Xs => (256, 74),
            Iq2S => (256, 82),
            Iq3Xxs => (256, 98),
            Iq3S => (256, 110),
            Iq4Xs => (256, 136),
            Iq1M => (256, 56),
        }
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h as u32 >> 15) << 31;
    let exp = (h as u32 >> 10) & 0x1f;
    let frac = h as u32 & 0x3ff;
    match exp {
        0 => {
            let v = frac as f32 / (1 << 24) as f32;
            if sign == 0 { v } else { -v }
        }
        31 => f32::from_bits(sign | 0x7f80_0000 | (frac << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

#[inline]
pub fn u16_at(b: &[u8], i: usize) -> u32 {
    u16::from_le_bytes([b[i], b[i + 1]]) as u32
}

#[inline]
fn half(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16_at(b, i) as u16)
}

/// ggml's `ksigns_iq2xs`: seven stored sign bits, the eighth makes the parity even.
#[inline]
pub fn signs7(i: u32) -> u32 {
    i | ((i.count_ones() & 1) << 7)
}

/// Eight codebook magnitudes with their sign bits, times a scale.
#[inline(always)]
fn signed8(out: &mut [f32], magnitudes: [u8; 8], signs: u32, d: f32) {
    #[cfg(target_feature = "avx2")]
    {
        use std::arch::x86_64::*;
        assert!(out.len() >= 8);
        // SAFETY: AVX2 is enabled for this build; out has 8 values.
        unsafe {
            let m = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(magnitudes))));
            let bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(signs as i32), bit), bit);
            let sign = _mm256_castsi256_ps(_mm256_slli_epi32::<31>(_mm256_srli_epi32::<31>(neg)));
            _mm256_storeu_ps(out.as_mut_ptr(), _mm256_xor_ps(_mm256_mul_ps(m, _mm256_set1_ps(d)), sign));
        }
    }
    #[cfg(not(target_feature = "avx2"))]
    for j in 0..8 {
        let v = d * magnitudes[j] as f32;
        out[j] = if signs & (1 << j) != 0 { -v } else { v };
    }
}

/// Two four-value codebook entries side by side.
#[inline]
fn pair(a: u32, b: u32) -> [u8; 8] {
    let (a, b) = (a.to_le_bytes(), b.to_le_bytes());
    [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
}

/// The two 6-bit (scale, minimum) of sub-block `j` of a K-quant.
#[inline]
fn k4_scale_min(j: usize, q: &[u8]) -> (f32, f32) {
    let (d, m) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    };
    (d as f32, m as f32)
}

/// Decodes one block (`b`) into one block of values (`y`).
fn block(kind: Kind, b: &[u8], y: &mut [f32]) {
    match kind {
        Kind::F32 => y[0] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        Kind::F16 => y[0] = half(b, 0),
        Kind::Bf16 => y[0] = f32::from_bits(u16_at(b, 0) << 16),
        Kind::Q8_0 => {
            let d = half(b, 0);
            for (o, &q) in y.iter_mut().zip(&b[2..34]) {
                *o = (q as i8) as f32 * d;
            }
        }
        Kind::Q4_0 => {
            let d = half(b, 0);
            for j in 0..16 {
                let q = b[2 + j];
                y[j] = d * ((q & 0xf) as i32 - 8) as f32;
                y[j + 16] = d * ((q >> 4) as i32 - 8) as f32;
            }
        }
        Kind::Iq4Nl => {
            let d = half(b, 0);
            for j in 0..16 {
                let q = b[2 + j];
                y[j] = d * kvalues_iq4nl[(q & 0xf) as usize] as f32;
                y[j + 16] = d * kvalues_iq4nl[(q >> 4) as usize] as f32;
            }
        }
        Kind::Q4K => {
            let (d, min) = (half(b, 0), half(b, 2));
            let (scales, qs) = (&b[4..16], &b[16..144]);
            for (g, out) in y.chunks_exact_mut(64).enumerate() {
                let q = &qs[g * 32..][..32];
                for (high, out) in out.chunks_exact_mut(32).enumerate() {
                    let (sc, m) = k4_scale_min(2 * g + high, scales);
                    let (d, m) = (d * sc, min * m);
                    for (o, &q) in out.iter_mut().zip(q) {
                        *o = d * ((q >> (4 * high)) & 0xf) as f32 - m;
                    }
                }
            }
        }
        Kind::Q5K => {
            let (d, min) = (half(b, 0), half(b, 2));
            let (scales, qh, qs) = (&b[4..16], &b[16..48], &b[48..176]);
            for (g, out) in y.chunks_exact_mut(64).enumerate() {
                let q = &qs[g * 32..][..32];
                for (high, out) in out.chunks_exact_mut(32).enumerate() {
                    let n = 2 * g + high;
                    let (sc, m) = k4_scale_min(n, scales);
                    let (d, m) = (d * sc, min * m);
                    for (l, o) in out.iter_mut().enumerate() {
                        let v = ((q[l] >> (4 * high)) & 0xf) + if qh[l] & (1 << n) != 0 { 16 } else { 0 };
                        *o = d * v as f32 - m;
                    }
                }
            }
        }
        Kind::Q6K => {
            let (ql, qh, sc, d) = (&b[0..128], &b[128..192], &b[192..208], half(b, 208));
            for (n, out) in y.chunks_exact_mut(128).enumerate() {
                let (ql, qh, sc) = (&ql[n * 64..][..64], &qh[n * 32..][..32], &sc[n * 8..][..8]);
                for l in 0..32 {
                    let s = l / 16;
                    for part in 0..4 {
                        let low = (ql[l + 32 * (part % 2)] >> (4 * (part / 2))) & 0xf;
                        let q = (low | (((qh[l] >> (2 * part)) & 3) << 4)) as i32 - 32;
                        out[l + 32 * part] = d * (sc[s + 2 * part] as i8) as f32 * q as f32;
                    }
                }
            }
        }
        Kind::Iq4Xs => {
            let (d, scales_h) = (half(b, 0), u16_at(b, 2));
            let (scales_l, qs) = (&b[4..8], &b[8..136]);
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                let s = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((scales_h >> (2 * ib)) & 3) << 4);
                let dl = d * (s as i32 - 32) as f32;
                for j in 0..16 {
                    let q = qs[ib * 16 + j];
                    out[j] = dl * kvalues_iq4nl[(q & 0xf) as usize] as f32;
                    out[j + 16] = dl * kvalues_iq4nl[(q >> 4) as usize] as f32;
                }
            }
        }
        Kind::Iq2Xxs => {
            let d = half(b, 0);
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                let q = 2 + 8 * ib;
                let aux = u16_at(b, q + 4) | (u16_at(b, q + 6) << 16);
                let d = d * (0.5 + (aux >> 28) as f32) * 0.25;
                for (l, out) in out.chunks_exact_mut(8).enumerate() {
                    signed8(out, iq2xxs_grid[b[q + l] as usize].to_le_bytes(), signs7((aux >> (7 * l)) & 127), d);
                }
            }
        }
        Kind::Iq2Xs => {
            let d = half(b, 0);
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                for (l, out) in out.chunks_exact_mut(8).enumerate() {
                    let q = u16_at(b, 2 + 8 * ib + 2 * l);
                    let s = (b[66 + ib] >> (4 * (l / 2))) & 0xf;
                    signed8(out, iq2xs_grid[(q & 511) as usize].to_le_bytes(), signs7(q >> 9), d * (0.5 + s as f32) * 0.25);
                }
            }
        }
        Kind::Iq2S => {
            let d = half(b, 0);
            let (qs, qh, scales) = (&b[2..66], &b[66..74], &b[74..82]);
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                for (l, out) in out.chunks_exact_mut(8).enumerate() {
                    let g = qs[4 * ib + l] as u32 | (((qh[ib] as u32) << (8 - 2 * l)) & 0x300);
                    let s = (scales[ib] >> (4 * (l / 2))) & 0xf;
                    signed8(out, iq2s_grid[g as usize].to_le_bytes(), qs[32 + 4 * ib + l] as u32, d * (0.5 + s as f32) * 0.25);
                }
            }
        }
        Kind::Iq3Xxs => {
            let d = half(b, 0);
            let qs = &b[2..98];
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                let gas = 2 + 64 + 4 * ib;
                let aux = u16_at(b, gas) | (u16_at(b, gas + 2) << 16);
                let d = d * (0.5 + (aux >> 28) as f32) * 0.5;
                for (l, out) in out.chunks_exact_mut(8).enumerate() {
                    let m = pair(iq3xxs_grid[qs[8 * ib + 2 * l] as usize], iq3xxs_grid[qs[8 * ib + 2 * l + 1] as usize]);
                    signed8(out, m, signs7((aux >> (7 * l)) & 127), d);
                }
            }
        }
        Kind::Iq3S => {
            let d = half(b, 0);
            let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                let d = d * (1 + 2 * ((scales[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32) as f32;
                let hi = qh[ib] as u32;
                for (l, out) in out.chunks_exact_mut(8).enumerate() {
                    let g1 = qs[8 * ib + 2 * l] as u32 | ((hi << (8 - 2 * l)) & 256);
                    let g2 = qs[8 * ib + 2 * l + 1] as u32 | ((hi << (7 - 2 * l)) & 256);
                    let m = pair(iq3s_grid[g1 as usize], iq3s_grid[g2 as usize]);
                    signed8(out, m, signs[4 * ib + l] as u32, d);
                }
            }
        }
        Kind::Iq1M => {
            let sc = |i: usize| u16_at(b, 48 + 2 * i);
            let d = f16_to_f32(((sc(0) >> 12) | ((sc(1) >> 8) & 0x00f0) | ((sc(2) >> 4) & 0x0f00) | (sc(3) & 0xf000)) as u16);
            let (qs, qh) = (&b[0..32], &b[32..48]);
            for (ib, out) in y.chunks_exact_mut(32).enumerate() {
                let scales = [d * (2 * ((sc(ib / 2) >> (6 * (ib % 2))) & 7) + 1) as f32, d * (2 * ((sc(ib / 2) >> (6 * (ib % 2) + 3)) & 7) + 1) as f32];
                for (l, out) in out.chunks_exact_mut(8).enumerate() {
                    let h = qh[2 * ib + l / 2] as u32;
                    let index = qs[4 * ib + l] as u32 | (((h >> (4 * (l % 2))) & 7) << 8);
                    let delta = if h & (0x08 << (4 * (l % 2))) != 0 { -0.125 } else { 0.125 };
                    for (o, &g) in out.iter_mut().zip(&iq1s_grid[index as usize].to_le_bytes()) {
                        *o = scales[l / 2] * ((g as i8) as f32 + delta);
                    }
                }
            }
        }
    }
}

/// Decodes whole blocks into `out` (one thread).
pub fn decode(kind: Kind, data: &[u8], out: &mut [f32]) {
    let (values, bytes) = kind.block();
    assert_eq!(data.len() / bytes * values, out.len(), "data and output sizes disagree");
    for (b, y) in data.chunks_exact(bytes).zip(out.chunks_exact_mut(values)) {
        block(kind, b, y);
    }
}

/// Decodes on `threads` threads.
pub fn decode_parallel(kind: Kind, data: &[u8], out: &mut [f32], threads: usize) {
    let (values, bytes) = kind.block();
    // Starting threads costs more than decoding a small tensor.
    if out.len() < 1 << 18 || threads < 2 {
        return decode(kind, data, out);
    }
    let blocks = (out.len() / values).div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        for (d, o) in data.chunks(blocks * bytes).zip(out.chunks_mut(blocks * values)) {
            s.spawn(move || decode(kind, d, o));
        }
    });
}
