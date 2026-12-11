//! Repacks IQ blocks into the engine's layout (see kernels/packed.cuh). Lossless: only indices move.
//!
//! Per 256-weight block: 32 words and one f32 scale. Word `n` holds weights `8n..8n+8`, so that a warp's 32 lanes
//! read the input vector as one contiguous kilobyte.

fn f16_to_f32(h: u16) -> f32 {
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

fn u16_at(b: &[u8], i: usize) -> u32 {
    u16::from_le_bytes([b[i], b[i + 1]]) as u32
}

/// ggml's `ksigns_iq2xs`: seven stored sign bits, the eighth makes the parity even.
fn signs7(i: u32) -> u32 {
    i | ((i.count_ones() & 1) << 7)
}

/// ggml types that have a packed form, with their block size in bytes.
pub fn block_bytes(kind: i32) -> Option<usize> {
    Some(match kind {
        16 => 66,  // IQ2_XXS
        17 => 74,  // IQ2_XS
        18 => 98,  // IQ3_XXS
        21 => 110, // IQ3_S
        22 => 82,  // IQ2_S
        29 => 56,  // IQ1_M
        _ => return None,
    })
}

/// `blocks` are whole blocks of `kind` in row order. Appends 32 words and one scale per block.
pub fn pack(kind: i32, blocks: &[u8], words: &mut Vec<u32>, scales: &mut Vec<f32>) {
    let size = block_bytes(kind).expect("type has no packed form");
    for b in blocks.chunks_exact(size) {
        scales.push(match kind {
            // IQ1_M hides its f16 block scale in the top nibbles of the four 16-bit scale words.
            29 => {
                let s = |i: usize| u16_at(b, 48 + 2 * i);
                f16_to_f32(((s(0) >> 12) | ((s(1) >> 8) & 0x00f0) | ((s(2) >> 4) & 0x0f00) | (s(3) & 0xf000)) as u16)
            }
            _ => f16_to_f32(u16_at(b, 0) as u16),
        });
        for lane in 0..32usize {
            // ggml's position of these 8 weights is 32*ib + 8*il.
            let (il, ib) = (lane % 4, lane / 4);
            words.push(match kind {
                16 => {
                    let q = 2 + 8 * ib; // u16 qs[4]
                    let aux = u16_at(b, q + 4) | (u16_at(b, q + 6) << 16);
                    b[q + il] as u32 | (signs7((aux >> (7 * il)) & 127) << 10) | ((aux >> 28) << 18)
                }
                17 => {
                    let q = u16_at(b, 2 + 8 * ib + 2 * il);
                    let scale = (b[66 + ib] as u32 >> (4 * (il / 2))) & 0xf;
                    (q & 511) | (signs7(q >> 9) << 10) | (scale << 18)
                }
                18 => {
                    let (qs, gas) = (&b[2..98], 2 + 64 + 4 * ib);
                    let aux = u16_at(b, gas) | (u16_at(b, gas + 2) << 16);
                    let (g1, g2) = (qs[8 * ib + 2 * il] as u32, qs[8 * ib + 2 * il + 1] as u32);
                    g1 | (g2 << 9) | (signs7((aux >> (7 * il)) & 127) << 18) | ((aux >> 28) << 26)
                }
                21 => {
                    let (qs, qh, signs, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                    let hi = qh[ib] as u32;
                    let g1 = qs[8 * ib + 2 * il] as u32 | ((hi << (8 - 2 * il)) & 256);
                    let g2 = qs[8 * ib + 2 * il + 1] as u32 | ((hi << (7 - 2 * il)) & 256);
                    let scale = (sc[ib / 2] >> (4 * (ib % 2))) as u32 & 0xf;
                    g1 | (g2 << 9) | ((signs[4 * ib + il] as u32) << 18) | (scale << 26)
                }
                22 => {
                    let (qs, qh, sc) = (&b[2..66], &b[66..74], &b[74..82]);
                    let g = qs[4 * ib + il] as u32 | (((qh[ib] as u32) << (8 - 2 * il)) & 0x300);
                    let scale = (sc[ib] as u32 >> (4 * (il / 2))) & 0xf;
                    g | ((qs[32 + 4 * ib + il] as u32) << 10) | (scale << 18)
                }
                29 => {
                    let (qs, qh) = (&b[0..32], &b[32..48]);
                    let h = qh[2 * ib + il / 2] as u32;
                    let index = qs[4 * ib + il] as u32 | (((h >> (4 * (il % 2))) & 7) << 8);
                    let minus = u32::from(h & (0x08 << (4 * (il % 2))) != 0);
                    let ib16 = 2 * ib + il / 2;
                    let scale = (u16_at(b, 48 + 2 * (ib16 / 4)) >> (3 * (ib16 % 4))) & 7;
                    index | (minus << 11) | (scale << 12)
                }
                _ => unreachable!(),
            });
        }
    }
}
