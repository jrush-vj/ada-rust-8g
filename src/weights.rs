//! Dense matrices in VRAM. Every quantised format is turned, without loss, into signed bytes with a scale (and
//! offset) per block; full-precision formats become f32.

use crate::cuda::{Arg, Gpu, Kernel, Mem, Res};
use crate::gguf::{Model, Tensor};
use crate::quant::{self, f16_to_f32, u16_at, Kind};

/// Weights as `scale * q + offset`, one scale and offset per `bs` weights.
struct Bytes {
    q: Vec<i8>,
    scales: Vec<f32>,
    offsets: Vec<f32>,
    bs: usize,
}

fn half(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16_at(b, i) as u16)
}

fn k4_scale_min(j: usize, q: &[u8]) -> (f32, f32) {
    let (d, m) = if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    };
    (d as f32, m as f32)
}

/// None for formats that are not "small integer times scale".
fn bytes_form(kind: Kind) -> Option<usize> {
    match kind {
        Kind::Q8_0 | Kind::Q4K | Kind::Q5K | Kind::Iq4Xs => Some(32),
        Kind::Q6K => Some(16),
        _ => None,
    }
}

/// Converts whole blocks of one row range.
fn convert(kind: Kind, data: &[u8], q: &mut [i8], scales: &mut [f32], offsets: &mut [f32]) {
    let (values, size) = kind.block();
    let per = values / bytes_form(kind).expect("checked by the caller");
    for (n, b) in data.chunks_exact(size).enumerate() {
        let q = &mut q[n * values..][..values];
        let s = &mut scales[n * per..][..per];
        match kind {
            Kind::Q8_0 => {
                s[0] = half(b, 0);
                q.iter_mut().zip(&b[2..34]).for_each(|(o, &v)| *o = v as i8);
            }
            Kind::Q4K | Kind::Q5K => {
                let (d, min) = (half(b, 0), half(b, 2));
                let five = kind == Kind::Q5K;
                let sc = &b[4..16];
                let (qh, qs) = if five { (&b[16..48], &b[48..176]) } else { (&b[0..0], &b[16..144]) };
                for sub in 0..8 {
                    let (g, high) = (sub / 2, sub % 2);
                    let (a, m) = k4_scale_min(sub, sc);
                    s[sub] = d * a;
                    offsets[n * per + sub] = -(min * m);
                    for l in 0..32 {
                        let mut v = (qs[g * 32 + l] >> (4 * high)) & 0xf;
                        if five && qh[l] & (1 << sub) != 0 {
                            v += 16;
                        }
                        q[sub * 32 + l] = v as i8;
                    }
                }
            }
            Kind::Iq4Xs => {
                let (d, high) = (half(b, 0), u16_at(b, 2));
                let (low, qs) = (&b[4..8], &b[8..136]);
                const KV: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
                for ib in 0..8 {
                    let ls = ((low[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((high >> (2 * ib)) & 3) << 4);
                    s[ib] = d * (ls as i32 - 32) as f32;
                    for j in 0..16 {
                        let v = qs[ib * 16 + j];
                        q[ib * 32 + j] = KV[(v & 0xf) as usize];
                        q[ib * 32 + j + 16] = KV[(v >> 4) as usize];
                    }
                }
            }
            Kind::Q6K => {
                let (ql, qh, sc, d) = (&b[0..128], &b[128..192], &b[192..208], half(b, 208));
                s.iter_mut().zip(sc).for_each(|(o, &v)| *o = d * (v as i8) as f32);
                for half_n in 0..2 {
                    let (ql, qh) = (&ql[half_n * 64..][..64], &qh[half_n * 32..][..32]);
                    for l in 0..32 {
                        for part in 0..4 {
                            let lo = (ql[l + 32 * (part % 2)] >> (4 * (part / 2))) & 0xf;
                            let v = (lo | (((qh[l] >> (2 * part)) & 3) << 4)) as i32 - 32;
                            q[half_n * 128 + l + 32 * part] = v as i8;
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

fn to_bytes(kind: Kind, data: &[u8], rows: usize, cols: usize) -> Bytes {
    let bs = bytes_form(kind).expect("checked by the caller");
    let (values, size) = kind.block();
    let has_offsets = matches!(kind, Kind::Q4K | Kind::Q5K);
    let mut out = Bytes {
        q: vec![0; rows * cols],
        scales: vec![0.0; rows * cols / bs],
        offsets: vec![0.0; if has_offsets { rows * cols / bs } else { 0 }],
        bs,
    };
    let threads = 16;
    let blocks = rows * cols / values;
    let step = blocks.div_ceil(threads).max(1);
    let mut empty = [0f32; 0];
    std::thread::scope(|s| {
        let mut q = out.q.as_mut_slice();
        let mut scales = out.scales.as_mut_slice();
        let mut offsets: &mut [f32] = if has_offsets { &mut out.offsets } else { &mut empty };
        for part in data.chunks(step * size) {
            let n = part.len() / size;
            let (qa, qb) = q.split_at_mut(n * values);
            let (sa, sb) = scales.split_at_mut(n * values / bs);
            let (oa, ob) = offsets.split_at_mut(if has_offsets { n * values / bs } else { 0 });
            (q, scales, offsets) = (qb, sb, ob);
            s.spawn(move || convert(kind, part, qa, sa, oa));
        }
    });
    out
}

fn upload<T: Copy>(data: &[T]) -> Res<Mem> {
    let m = Mem::new(std::mem::size_of_val(data))?;
    m.write(0, data)?;
    Ok(m)
}

enum Data {
    Quant { q: Mem, scales: Mem, offsets: Option<Mem>, bs: usize },
    Full(Mem),
}

pub struct Matrix {
    data: Data,
    pub cols: usize,
    pub rows: usize,
    run: Kernel,
}

impl Matrix {
    pub fn load(gpu: &Gpu, model: &Model, t: &Tensor) -> Res<Matrix> {
        let cols = t.shape[0];
        let rows = t.elements() / cols;
        let data = model.data(t);
        Ok(if bytes_form(t.kind).is_some() && cols % 128 == 0 {
            let b = to_bytes(t.kind, data, rows, cols);
            let offsets = if b.offsets.is_empty() { None } else { Some(upload(&b.offsets)?) };
            Matrix { data: Data::Quant { q: upload(&b.q)?, scales: upload(&b.scales)?, offsets, bs: b.bs }, cols, rows, run: gpu.kernel("mv_q")? }
        } else {
            let mut values = vec![0f32; rows * cols];
            quant::decode_parallel(t.kind, data, &mut values, 12);
            Matrix { data: Data::Full(upload(&values)?), cols, rows, run: gpu.kernel("mv_f32")? }
        })
    }

    /// The f32 weights, if the matrix is held that way.
    pub fn full(&self) -> Option<u64> {
        match &self.data {
            Data::Full(w) => Some(w.ptr),
            Data::Quant { .. } => None,
        }
    }

    /// (bytes, scales, offsets or null, weights per scale) of a quantised matrix.
    pub fn parts(&self) -> Option<(u64, u64, u64, usize)> {
        match &self.data {
            Data::Quant { q, scales, offsets, bs } => Some((q.ptr, scales.ptr, offsets.as_ref().map_or(0, |o| o.ptr), *bs)),
            Data::Full(_) => None,
        }
    }

    /// out = W x, queued.
    pub fn mul(&self, x: u64, out: u64) -> Res<()> {
        let blocks = self.rows.div_ceil(8).min(192) as u32;
        let (cols, rows) = (Arg::I32(self.cols as i32), Arg::I32(self.rows as i32));
        match &self.data {
            Data::Quant { q, scales, offsets, bs } => self.run.launch(
                blocks,
                256,
                &[
                    Arg::Ptr(q.ptr),
                    Arg::Ptr(scales.ptr),
                    Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    cols,
                    rows,
                    Arg::I32(*bs as i32),
                ],
            ),
            Data::Full(w) => self.run.launch(blocks, 256, &[Arg::Ptr(w.ptr), Arg::Ptr(x), Arg::Ptr(out), cols, rows]),
        }
    }
}
