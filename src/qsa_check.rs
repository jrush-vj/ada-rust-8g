//! Long-context attention against float64 references on synthetic data: `ada check-qsa` runs the rope, QSA pooling,
//! scoring, selection and both attention kernels at positions up to 131,071 and prints the largest errors; the unit
//! tests below hold the references themselves (and the float32 rope angle) to float64.

use crate::cuda::{Arg, Gpu, Mem, Res};
use crate::quant::f16_to_f32;

const BASE: f64 = 1e7;
const POOL: usize = 4;
const TOP: usize = 512;

/// The exact angle of pair p (of 32) of the 64 rotated dimensions at `pos`.
pub fn angle(pos: i64, p: usize) -> f64 {
    pos as f64 * BASE.powf(-2.0 * p as f64 / 64.0)
}

/// Rotates the first 64 values of `x` (pairs p, p + 32) to `pos` in float64.
pub fn rope_ref(x: &mut [f64], pos: i64) {
    for p in 0..32 {
        let (s, c) = angle(pos, p).sin_cos();
        let (a, b) = (x[p], x[p + 32]);
        x[p] = a * c - b * s;
        x[p + 32] = a * s + b * c;
    }
}

/// A block's indexer key: the mean of its 4 raw keys, RMS-normed times w, rotated to `first`.
pub fn pool_ref(raw: &[[f64; 128]; 4], w: &[f64], first: i64, eps: f64) -> Vec<f64> {
    let mean: Vec<f64> = (0..128).map(|d| raw.iter().map(|r| r[d]).sum::<f64>() / 4.0).collect();
    let rms = (mean.iter().map(|v| v * v).sum::<f64>() / 128.0 + eps).sqrt();
    let mut out: Vec<f64> = (0..128).map(|d| mean[d] / rms * w[d]).collect();
    rope_ref(&mut out, first);
    out
}

/// score[b] = sum over the 4 heads of relu(q_h . key_b) / sqrt(128).
pub fn score_ref(q: &[f64], keys: &[f64], nv: usize) -> Vec<f64> {
    (0..nv)
        .map(|b| (0..4).map(|h| (0..128).map(|d| q[h * 128 + d] * keys[b * 128 + d]).sum::<f64>().max(0.0)).sum::<f64>() / 128f64.sqrt())
        .collect()
}

/// The TOP best of `score` (ties to the lower block), in block order.
pub fn select_ref<T: PartialOrd + Copy>(score: &[T]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(TOP);
    idx.sort();
    idx
}

/// Softmax attention of one head: q (256), keys/values [cell][256] for the listed cells.
pub fn attend_ref(q: &[f64], keys: &dyn Fn(usize) -> Vec<f64>, values: &dyn Fn(usize) -> Vec<f64>, cells: &[usize], scale: f64) -> Vec<f64> {
    let s: Vec<f64> = cells.iter().map(|&c| keys(c).iter().zip(q).map(|(k, q)| k * q).sum::<f64>() * scale).collect();
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
    let total: f64 = e.iter().sum();
    let mut out = vec![0.0; 256];
    for (i, &c) in cells.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(values(c)) {
            *o += e[i] / total * v;
        }
    }
    out
}

/// xorshift64*: reproducible synthetic data.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Roughly normal (sum of 4 uniforms, unit variance).
    fn normal(&mut self) -> f64 {
        ((0..4).map(|_| self.next()).sum::<f64>() - 2.0) * 3f64.sqrt()
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize % n
    }
}

fn upload(v: &[f64]) -> Res<Mem> {
    let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let m = Mem::new(f.len() * 4)?;
    m.write(0, &f)?;
    Ok(m)
}

fn download(m: &Mem, n: usize) -> Res<Vec<f64>> {
    let mut f = vec![0f32; n];
    m.read(&mut f)?;
    Ok(f.into_iter().map(f64::from).collect())
}

/// f32 -> FP16 bits, round to nearest even (finite inputs).
pub fn to_half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = b & 0x7fff_ffff;
    if a >= 0x477f_f000 {
        return sign | 0x7c00;
    }
    if a < 0x3880_0000 {
        // below 2^-14: a multiple of 2^-24
        let v = f32::from_bits(a) as f64 * (1u64 << 24) as f64;
        let f = v.floor();
        let r = if v - f > 0.5 || (v - f == 0.5 && f as u32 % 2 == 1) { f + 1.0 } else { f };
        return sign | r as u16;
    }
    let mut h = (((a >> 23) - 112) << 10) | ((a & 0x7f_ffff) >> 13);
    let rest = a & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    sign | h as u16
}

/// FP16 copy of `v` on the GPU, and the rounded values (the references use what the kernels read).
fn upload_half(v: &[f64]) -> Res<(Mem, Vec<f64>)> {
    let bits: Vec<u16> = v.iter().map(|&x| to_half(x as f32)).collect();
    let h = Mem::new(v.len() * 2)?;
    h.write(0, &bits)?;
    Ok((h, bits.into_iter().map(|b| f16_to_f32(b) as f64).collect()))
}

fn max_err(a: &[f64], b: &[f64]) -> (f64, f64) {
    let e = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-30);
    (e, e / scale)
}

/// The rope kernels (one token, a prompt block's M-RoPE form) at large positions.
fn check_rope(gpu: &Gpu, rng: &mut Rng) -> Res<()> {
    println!("rope: largest |kernel - float64| over 16 heads x 64 rotated values (inputs ~N(0,1)), and the implied angle error");
    for pos in [0i64, 4095, 15000, 32767, 65535, 90000, 120137, 131071] {
        let x: Vec<f64> = (0..16 * 512).map(|_| rng.normal()).collect();
        let m = upload(&x)?;
        gpu.kernel("rope")?.launch(2, 256, &[Arg::Ptr(m.ptr), Arg::I32(16), Arg::I32(512), Arg::I32(64), Arg::I32(pos as i32), Arg::F32(BASE as f32)])?;
        let got = download(&m, x.len())?;
        // the same rows through rope_mb (text: t = h = w), as a prompt block of one token
        let mb = upload(&x)?;
        let pos3 = Mem::new(12)?;
        pos3.write(0, &[pos as i32; 3])?;
        gpu.kernel("rope_mb")?.launch(2, 256, &[Arg::Ptr(mb.ptr), Arg::I32(16), Arg::I32(512), Arg::I32(16), Arg::Ptr(pos3.ptr), Arg::F32(BASE as f32)])?;
        let got_mb = download(&mb, x.len())?;
        let (mut worst, mut worst_mb, mut angle_err) = (0f64, 0f64, 0f64);
        for h in 0..16 {
            let mut r = x[h * 512..h * 512 + 64].to_vec();
            rope_ref(&mut r, pos);
            for p in 0..32 {
                let i = h * 512 + p;
                worst = worst.max((got[i] - r[p]).abs()).max((got[i + 32] - r[p + 32]).abs());
                worst_mb = worst_mb.max((got_mb[i] - r[p]).abs()).max((got_mb[i + 32] - r[p + 32]).abs());
                // the angle the kernel applied, from the rotated pair and the input pair
                let a = (got[i + 32].atan2(got[i]) - x[i + 32].atan2(x[i]) - angle(pos, p)).rem_euclid(std::f64::consts::TAU);
                angle_err = angle_err.max(a.min(std::f64::consts::TAU - a));
            }
        }
        println!("  pos {pos:6}: rope {worst:.2e}  rope_mb {worst_mb:.2e}  angle {angle_err:.2e} rad");
    }
    Ok(())
}

/// qsa_pool for one block whose first member sits at `first`.
fn check_pool(gpu: &Gpu, rng: &mut Rng) -> Res<()> {
    println!("qsa_pool: largest |FP16 pooled key - float64| (keys ~N(0,1) * 4, w ~ 1)");
    for first in [0i64, 15000, 65532, 120132, 131068] {
        let raw: Vec<f64> = (0..4 * 128).map(|_| rng.normal() * 4.0).collect();
        let w: Vec<f64> = (0..128).map(|_| 0.5 + rng.next()).collect();
        let (raw_m, w_m) = (upload(&raw)?, upload(&w)?);
        let ring = Mem::new(8 * 128 * 4)?;
        let blocks = first as usize / POOL + 1;
        let pooled = Mem::new(blocks * 128 * 2)?;
        let mpos: Vec<i32> = (0..blocks * POOL).flat_map(|p| [p as i32; 3]).collect();
        let mpos_m = Mem::new(mpos.len() * 4)?;
        mpos_m.write(0, &mpos)?;
        gpu.kernel("qsa_pool")?.launch(1, 128, &[Arg::Ptr(raw_m.ptr), Arg::Ptr(ring.ptr), Arg::I32(first as i32), Arg::I32(first as i32 + 4), Arg::Ptr(w_m.ptr), Arg::Ptr(pooled.ptr), Arg::F32(1e-6), Arg::F32(BASE as f32), Arg::Ptr(mpos_m.ptr)])?;
        let mut bits = vec![0u16; 128];
        pooled.read_at((blocks - 1) * 256, &mut bits)?;
        let got: Vec<f64> = bits.iter().map(|&b| f16_to_f32(b) as f64).collect();
        let r: [[f64; 128]; 4] = std::array::from_fn(|m| std::array::from_fn(|d| raw[m * 128 + d] as f32 as f64));
        let want = pool_ref(&r, &w.iter().map(|&v| v as f32 as f64).collect::<Vec<_>>(), first, 1e-6);
        let (e, rel) = max_err(&got, &want);
        println!("  first member {first:6}: {e:.2e} ({rel:.2e} of the largest value)");
    }
    Ok(())
}

/// qsa_scores + both selection kernels for one query that sees `nv` blocks.
fn check_select(gpu: &Gpu, rng: &mut Rng) -> Res<()> {
    println!("qsa_scores / qsa_select / qsa_scan_select (one query): score error and kept-set differences");
    for nv in [600usize, 3750, 16384, 30034, 32768] {
        let keys: Vec<f64> = (0..nv * 128).map(|_| rng.normal() * 0.3).collect();
        let q: Vec<f64> = (0..512).map(|_| rng.normal()).collect();
        let (keys_m, keys_h) = upload_half(&keys)?;
        let q_m = upload(&q)?;
        let score = Mem::new(nv * 4)?;
        gpu.kernel("qsa_scores")?.launch(nv.div_ceil(8) as u32, 256, &[Arg::Ptr(q_m.ptr), Arg::Ptr(keys_m.ptr), Arg::Ptr(score.ptr), Arg::I32(nv as i32)])?;
        let mut got = vec![0f32; nv];
        score.read(&mut got)?;
        let q32: Vec<f64> = q.iter().map(|&v| v as f32 as f64).collect();
        let want = score_ref(&q32, &keys_h, nv);
        let (e, rel) = max_err(&got.iter().map(|&v| v as f64).collect::<Vec<_>>(), &want);
        // ties: a run of equal scores across the threshold
        let mut tied = got.clone();
        for v in tied.iter_mut().skip(nv / 3).take(40) {
            *v = 1.25;
        }
        let pos = nv * POOL + 2;
        let mut line = format!("  nv {nv:5}: score {e:.2e} ({rel:.1e} rel)");
        for (name, s) in [("own", &got), ("tied", &tied)] {
            let sm = Mem::new(nv * 4)?;
            sm.write(0, s)?;
            let reference = select_ref(s);
            // decoding launches 1024 threads, prompt blocks 256
            for (kernel, threads) in [("qsa_select", 1024), ("qsa_select", 256), ("qsa_scan_select", 1024), ("qsa_scan_select", 256)] {
                let list = Mem::new(TOP * 4)?;
                let flags = Mem::new(nv)?;
                gpu.kernel(kernel)?.launch(1, threads, &[Arg::Ptr(sm.ptr), Arg::Ptr(flags.ptr), Arg::I32(nv as i32), Arg::I32(pos as i32), Arg::Ptr(list.ptr)])?;
                let mut kept = vec![0i32; TOP];
                list.read(&mut kept)?;
                let mut fl = vec![0u8; nv];
                flags.read(&mut fl)?;
                let kept: Vec<usize> = kept.iter().map(|&b| b as usize).collect();
                let from_flags: Vec<usize> = (0..nv).filter(|&b| fl[b] != 0).collect();
                let ok = if nv > TOP { kept == reference && from_flags == reference } else { from_flags.len() == nv };
                line += &format!("  {name}/{kernel}/{threads} {}", if ok { "ok" } else { "DIFFERENT" });
            }
        }
        // how many kept blocks the FP16 keys and float32 scores change against float64 scores of the same query
        let exact = select_ref(&score_ref(&q32, &keys.iter().map(|&v| v as f32 as f64).collect::<Vec<_>>(), nv));
        let gpu_set = select_ref(&got);
        let common = gpu_set.iter().filter(|b| exact.binary_search(b).is_ok()).count();
        line += &format!("  | vs float64 keys: {}/{} kept blocks differ", gpu_set.len() - common, gpu_set.len());
        println!("{line}");
    }
    Ok(())
}

/// Decoding attention (attn_decode + attn_combine) and prompt attention (qsa_attn) over a cache of `cells` cells,
/// with one strongly matching key per head group so that the weights are as peaked as a copy.
fn check_attention(gpu: &Gpu, rng: &mut Rng) -> Res<()> {
    println!("attention: largest |kernel - float64| of the outputs (values ~N(0,1)); peak = the matching key's weight");
    for pos in [4100usize, 65600, 120137] {
        let cells = pos + 64;
        let n = 16; // prompt queries at pos .. pos + n - 1
        let target = pos / 7;
        // per query: TOP kept blocks (always the target's) in block order
        let mut lists = vec![0i32; n * TOP];
        for t in 0..n {
            let nv = (pos + t + 1) / POOL;
            let mut set = std::collections::BTreeSet::new();
            set.insert(target / POOL);
            set.insert(nv - 1);
            while set.len() < TOP {
                set.insert(rng.below(nv));
            }
            for (i, b) in set.into_iter().enumerate() {
                lists[t * TOP + i] = b as i32;
            }
        }
        let list_m = Mem::new(lists.len() * 4)?;
        list_m.write(0, &lists)?;
        let attended = |t: usize| -> Vec<usize> {
            let p = pos + t;
            let nv = (p + 1) / POOL;
            let mut c: Vec<usize> = lists[t * TOP..(t + 1) * TOP].iter().flat_map(|&b| (0..POOL).map(move |m| b as usize * POOL + m)).collect();
            c.extend(POOL * nv..=p);
            c
        };
        // FP16 caches [cell][2][256], written only where some query looks
        let (k_m, v_m) = (Mem::new(cells * 1024)?, Mem::new(cells * 1024)?);
        let mut k_h = std::collections::HashMap::new();
        let mut v_h = std::collections::HashMap::new();
        let mut used: Vec<usize> = (0..n).flat_map(|t| attended(t)).collect();
        used.sort();
        used.dedup();
        for &c in &used {
            let kv: Vec<f64> = (0..512).map(|_| rng.normal()).collect();
            let vv: Vec<f64> = (0..512).map(|_| rng.normal()).collect();
            let (kb, vb): (Vec<u16>, Vec<u16>) = (kv.iter().map(|&x| to_half(x as f32)).collect(), vv.iter().map(|&x| to_half(x as f32)).collect());
            Mem::view(k_m.ptr + (c * 1024) as u64, 1024).write(0, &kb)?;
            Mem::view(v_m.ptr + (c * 1024) as u64, 1024).write(0, &vb)?;
            k_h.insert(c, kb.iter().map(|&b| f16_to_f32(b) as f64).collect::<Vec<f64>>());
            v_h.insert(c, vb.iter().map(|&b| f16_to_f32(b) as f64).collect::<Vec<f64>>());
        }
        let key = |c: usize, g: usize| k_h[&c][g * 256..(g + 1) * 256].to_vec();
        let value = |c: usize, g: usize| v_h[&c][g * 256..(g + 1) * 256].to_vec();
        // queries: noise plus a multiple of the target key of their group (a "copy" from far back)
        let mut q = vec![0f64; n * 8192];
        for t in 0..n {
            for h in 0..16 {
                let tk = key(target, h / 8);
                for d in 0..256 {
                    q[t * 8192 + h * 512 + d] = rng.normal() * 0.5 + tk[d] * (1.0 + h as f64 * 0.05) * 0.9;
                }
            }
        }
        let q_m = upload(&q)?;
        let q32: Vec<f64> = q.iter().map(|&v| v as f32 as f64).collect();
        // prompt attention
        let out = Mem::new(n * 4096 * 4)?;
        gpu.kernel("qsa_attn")?.launch((2 * n).div_ceil(4) as u32, 128, &[Arg::Ptr(q_m.ptr), Arg::Ptr(k_m.ptr), Arg::Ptr(v_m.ptr), Arg::Ptr(list_m.ptr), Arg::I32(TOP as i32), Arg::Ptr(out.ptr), Arg::I32(pos as i32), Arg::I32(n as i32), Arg::F32(0.0625)])?;
        let got = download(&out, n * 4096)?;
        // decoding attention for query 0 with the gathered cell list
        let cells0 = attended(0);
        let cl: Vec<i32> = cells0.iter().map(|&c| c as i32).collect();
        let cl_m = Mem::new(cl.len() * 4)?;
        cl_m.write(0, &cl)?;
        let m = cl.len();
        let per = m.div_ceil(64).next_multiple_of(64).max(64);
        let chunks = m.div_ceil(per);
        let part = Mem::new(chunks * 16 * 264 * 4)?;
        let dec = Mem::new(4096 * 4)?;
        gpu.kernel("attn_decode")?.launch_2d(chunks as u32, 2, 256, &[Arg::Ptr(q_m.ptr), Arg::I32(512), Arg::Ptr(k_m.ptr), Arg::Ptr(v_m.ptr), Arg::Ptr(cl_m.ptr), Arg::I32(m as i32), Arg::I32(per as i32), Arg::F32(0.0625), Arg::Ptr(part.ptr)])?;
        gpu.kernel("attn_combine")?.launch(16, 256, &[Arg::Ptr(part.ptr), Arg::I32(chunks as i32), Arg::Ptr(dec.ptr)])?;
        let got_dec = download(&dec, 4096)?;
        let (mut e_p, mut e_d, mut peak) = (0f64, 0f64, 0f64);
        for t in 0..n {
            let c = attended(t);
            for h in 0..16 {
                let g = h / 8;
                let qh = &q32[t * 8192 + h * 512..t * 8192 + h * 512 + 256];
                let want = attend_ref(qh, &|x| key(x, g), &|x| value(x, g), &c, 0.0625);
                let o = &got[t * 4096 + h * 256..t * 4096 + (h + 1) * 256];
                e_p = e_p.max(max_err(o, &want).0);
                if t == 0 {
                    e_d = e_d.max(max_err(&got_dec[h * 256..(h + 1) * 256], &want).0);
                    let s: Vec<f64> = c.iter().map(|&x| key(x, g).iter().zip(qh).map(|(k, q)| k * q).sum::<f64>() * 0.0625).collect();
                    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let z: f64 = s.iter().map(|v| (v - mx).exp()).sum();
                    peak = peak.max(1.0 / z);
                }
            }
        }
        println!("  pos {pos:6}: qsa_attn {e_p:.2e}  attn_decode {e_d:.2e}  (peak weight {peak:.3})");
    }
    Ok(())
}

pub fn run() -> Res<()> {
    let gpu = Gpu::new()?;
    let mut rng = Rng(0x9E3779B97F4A7C15);
    check_rope(&gpu, &mut rng)?;
    check_pool(&gpu, &mut rng)?;
    check_select(&gpu, &mut rng)?;
    check_attention(&gpu, &mut rng)?;
    gpu.sync()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// q . k after rotating both depends only on the distance: the property the attention relies on.
    #[test]
    fn rope_ref_is_relative() {
        let mut rng = Rng(7);
        let q: Vec<f64> = (0..64).map(|_| rng.normal()).collect();
        let k: Vec<f64> = (0..64).map(|_| rng.normal()).collect();
        let dot = |a: i64, b: i64| {
            let (mut x, mut y) = (q.clone(), k.clone());
            rope_ref(&mut x, a);
            rope_ref(&mut y, b);
            x.iter().zip(&y).map(|(u, v)| u * v).sum::<f64>()
        };
        for (a, b) in [(120_137, 120_130), (131_071, 6_000), (90_001, 89_997)] {
            let near = dot(a - b + 10, 10);
            assert!((dot(a, b) - near).abs() < 1e-9, "{a} {b}");
        }
    }

    /// The float32 angle (position times a float32 frequency) at 120K is off by up to ~4e-3 rad on the fastest pairs.
    #[test]
    fn float32_angle_error_at_large_positions() {
        let mut worst = 0f64;
        for pos in (98_304..131_072).step_by(13) {
            for p in 0..32 {
                let f32_angle = (pos as f32 * (BASE as f32).powf(-2.0 * p as f32 / 64.0)) as f64;
                let e = (f32_angle - angle(pos, p)).abs();
                worst = worst.max(e);
            }
        }
        assert!(worst < 0.01, "{worst}");
    }

    #[test]
    fn pool_ref_normalizes_then_rotates() {
        let raw = [[1.0; 128], [3.0; 128], [-1.0; 128], [1.0; 128]];
        let out = pool_ref(&raw, &[1.0; 128], 0, 0.0);
        assert!(out.iter().all(|v| (v - 1.0).abs() < 1e-12));
        let rotated = pool_ref(&raw, &[1.0; 128], 120_132, 0.0);
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>();
        assert!((norm(&rotated) - 128.0).abs() < 1e-9);
        assert!(rotated[64..].iter().all(|v| (v - 1.0).abs() < 1e-12));
    }

    #[test]
    fn select_ref_ties_go_to_the_lower_block() {
        let mut s = vec![0f32; 2000];
        for (i, v) in s.iter_mut().enumerate() {
            *v = (i % 7) as f32;
        }
        let kept = select_ref(&s);
        assert_eq!(kept.len(), TOP);
        // 2000 / 7: 285 blocks score 6, so 227 of the 286 that score 5 are kept, the lowest ones
        let fives: Vec<usize> = kept.iter().copied().filter(|&b| b % 7 == 5).collect();
        assert_eq!(fives.len(), TOP - (0..2000).filter(|i| i % 7 == 6).count());
        assert_eq!(*fives.last().unwrap(), 5 + 7 * (fives.len() - 1));
    }
}
