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
        Kind::Q4_0 | Kind::Q8_0 | Kind::Q4K | Kind::Q5K | Kind::Iq4Xs => Some(32),
        Kind::Q6K => Some(16),
        _ => None,
    }
}

/// Bitwise comparison of both Q6 head layouts, including partial rows and padded inputs.
pub fn check_compact(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let t = model.tensor("output.weight")?;
    if t.kind != Kind::Q6K || t.shape[0] % 256 != 0 { return Err("expected Q6_K output".into()); }
    let mut a = Matrix::load_with_head(&gpu, &model, t, false)?;
    let mut b = Matrix::load_with_head(&gpu, &model, t, true)?;
    let size = |m: &Matrix| m.ranges().iter().map(|v| v.1).sum::<usize>();
    if size(&b) + t.elements() / 256 * 44 != size(&a) {
        return Err("compact layout inactive, unset ADA_DP4A and ADA_MV_V".into());
    }
    let stride = a.cols + 16;
    let input = Mem::new(4 * stride * 4)?;
    let x: Vec<f32> = (0..4*stride).map(|i| (i as f32 * 0.173).sin()).collect();
    input.write(0, &x)?;
    let rows = a.rows.min(257);
    let out = Mem::new(4 * (a.rows * 4).max(a.cols * rows))?;
    let compare = |l: &Matrix, r: &Matrix, bytes: usize, f: &dyn Fn(&Matrix) -> Res<()>| -> Res<()> {
        let mut first = vec![0u8; bytes];
        let mut second = vec![0u8; bytes];
        f(l)?;
        out.read(&mut first)?;
        second.fill(0xff);
        out.write(0, &second)?;
        f(r)?;
        out.read(&mut second)?;
        if first != second { return Err("compact head output mismatch".into()); }
        Ok(())
    };
    compare(&a, &b, a.rows * 4, &|m| m.mul(input.ptr, out.ptr))?;
    compare(&a, &b, rows * 4, &|m| m.mul_part(input.ptr, out.ptr, m.rows - rows, rows))?;
    for n in 1..=4 {
        compare(&a, &b, a.rows * n * 4, &|m| m.mul_many(input.ptr, stride, out.ptr, n))?;
    }
    println!("head bytes {} -> {}, single, partial and batches 1..4 identical", size(&a), size(&b));
    // Restrict expansion to the first rows to bound scratch and host memory.
    a.rows = rows;
    b.rows = rows;
    compare(&a, &b, a.cols * rows * 4, &|m| m.expanded(out.ptr).map(|_| ()))?;
    compare(&a, &b, a.cols * rows * 2, &|m| m.expanded_half(out.ptr))?;
    println!("FP32 and FP16 expansion identical on {rows} rows");
    Ok(())
}

/// Compare both launch families on real weights with nonuniform inputs and a padded stride.
pub fn check_stage45(path: &str) -> Res<()> {
    if std::env::var("ADA_NIB_STAGE").as_deref() != Ok("1") {
        return Err("set ADA_NIB_STAGE=1".into());
    }
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let mut shapes = Vec::new();
    let mut failed = false;
    for t in model.order.iter().map(|k| &model.tensors[k]) {
        if !matches!(t.kind, Kind::Q4K | Kind::Q5K) || t.shape.len() != 2 ||
            !staged_nib(t.shape[0], true) || t.shape[1] > 32768 { continue; }
        let key = (t.kind, t.shape[0], t.shape[1]);
        if shapes.contains(&key) { continue; }
        shapes.push(key);
        let mut m = Matrix::load(&gpu, &model, t)?;
        if m.integer.is_some() { return Err("unset ADA_DP4A".into()); }
        let stride = m.cols + 16;
        let input = Mem::new(4 * stride * 4)?;
        let out = Mem::new(4 * m.rows * 4)?;
        let raw: Vec<f32> = (0..4*stride).map(|i| ((i as f32 * 0.7081).sin() * 23.).cos()).collect();
        input.write(0, &raw)?;
        let run = |w: &Matrix| -> Res<Vec<Vec<f32>>> {
            let mut all = Vec::new();
            for n in 0..=4 {
                if n == 0 { w.mul(input.ptr, out.ptr)?; }
                else { w.mul_many(input.ptr, stride, out.ptr, n)?; }
                let mut v = vec![0f32; n.max(1) * w.rows];
                out.read(&mut v)?;
                all.push(v);
            }
            Ok(all)
        };
        let staged = run(&m)?;
        m.run = gpu.kernel("mv_nib")?;
        m.run_many = many(&gpu, "mv_nib_n")?;
        let reference = run(&m)?;
        let diffs: Vec<_> = staged.iter().zip(&reference).map(|(a,b)|
            a.iter().zip(b).filter(|(x,y)| x.to_bits() != y.to_bits()).count()).collect();
        println!("{key:?}: changed rows [single, n1..n4] {diffs:?}");
        failed |= diffs.iter().any(|&n| n > 0);
    }
    if failed || shapes.is_empty() { return Err("staged dense comparison failed".into()); }
    Ok(())
}

/// Compare each specialization to the original kernels with both raw and
/// reconstructed Q8 inputs. Include a padded stride, all-zero block and tails.
pub fn check_dp4a(path: &str) -> Res<()> {
    if std::env::var("ADA_DP4A").as_deref() != Ok("1") { return Err("set ADA_DP4A=1".into()); }
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    for kind in [Kind::Q4K, Kind::Q5K, Kind::Q6K, Kind::Q8_0, Kind::Iq4Xs] {
        let t = model.order.iter().map(|k| &model.tensors[k]).find(|t|
            t.kind == kind && t.shape.len() == 2 && t.shape[0] % 256 == 0 && t.shape[0] <= 4096 && t.shape[1] >= 256
        ).ok_or_else(|| format!("missing {kind:?} matrix"))?;
        let mut m = Matrix::load(&gpu, &model, t)?;
        let dp = m.integer.take().ok_or("not a DP4A matrix")?;
        let stride = m.cols + 16;
        let input = Mem::new(4 * stride * 4)?;
        let output = Mem::new(4 * m.rows * 4)?;
        let mut raw: Vec<f32> = (0..4*stride).map(|i| ((i as f32 * 0.7081).sin() * 23.).cos()).collect();
        raw[..32].fill(0.);
        let mut rounded = raw.clone();
        for row in rounded.chunks_exact_mut(stride) {
            for block in row[..m.cols].chunks_exact_mut(32) {
                // Fixed peak makes scale exact, so a fast reciprocal cannot
                // shift near-halfway cases across the rounding threshold.
                if block.iter().all(|x| *x == 0.) { continue; }
                block[0] = 127. / 128.;
                for x in block { *x = (*x * 128.).round_ties_even().clamp(-127.,127.) / 128.; }
            }
        }
        for (src, dst) in rounded.chunks_exact(stride).zip(raw.chunks_exact_mut(stride)) {
            for (q, v) in src[..m.cols].chunks_exact(32).zip(dst[..m.cols].chunks_exact_mut(32)) {
                v[0] = q[0];
                for a in &mut v[1..] { *a = a.clamp(-127./128.,127./128.); }
            }
        }
        for n in 1..=4 {
            let run = |values: &[f32], integer: bool| -> Res<Vec<f32>> {
                input.write(0, values)?;
                if integer { m.integer_mul(&dp, input.ptr, stride, output.ptr, n)?; }
                else { m.mul_many(input.ptr, stride, output.ptr, n)?; }
                let mut out = vec![0.; m.rows*n];
                output.read(&mut out)?;
                Ok(out)
            };
            let result = run(&raw, true)?;
            let err = |reference: &[f32]| {
                let sq = |v:f32| (v as f64).powi(2);
                (result.iter().zip(reference).map(|(&a,&b)| sq(a-b)).sum::<f64>() /
                    reference.iter().map(|&v| sq(v)).sum::<f64>().max(1e-30)).sqrt()
            };
            let arithmetic = err(&run(&rounded, false)?);
            let drift = err(&run(&raw, false)?);
            println!("{}", serde_json::json!({"matrix":t.name,"kind":format!("{kind:?}"),"n":n,
                "relative_error_rounded":arithmetic,"relative_error_raw":drift}));
            if !arithmetic.is_finite() || arithmetic > 1e-4 || !drift.is_finite() {
                return Err(format!("DP4A mismatch {kind:?} n={n}").into());
            }
        }
    }
    Ok(())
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
            // Q4_0 (d * (q - 8)) is exactly the 8-bit form with values q - 8.
            Kind::Q4_0 => {
                s[0] = half(b, 0);
                for j in 0..16 {
                    q[j] = (b[2 + j] & 0xf) as i8 - 8;
                    q[j + 16] = (b[2 + j] >> 4) as i8 - 8;
                }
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
                for ib in 0..8 {
                    let ls = ((low[ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((high >> (2 * ib)) & 3) << 4);
                    s[ib] = d * (ls as i32 - 32) as f32;
                    for j in 0..16 {
                        let v = qs[ib * 16 + j];
                        q[ib * 32 + j] = (v & 0xf) as i8;
                        q[ib * 32 + j + 16] = (v >> 4) as i8;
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
    /// 4 bits a weight (5 with `hi`): Q4_K, Q5_K, and IQ4_XS where the value is an index into 16 levels.
    Nibbles { q: Mem, hi: Option<Mem>, scales: Mem, offsets: Option<Mem>, iq4: bool },
    /// Q6_K: low 4 bits per weight in words, the top 2 in a 16-bit half-word per 8 weights, a scale per 16.
    Six { q: Mem, hi: Mem, scales: Mem },
    /// BF16 kept at 16 bits.
    Half(Mem),
    Full(Mem),
}

/// Blocks per single-vector product (ADA_MV_BLOCKS).
/// The one-token kernel for a format. ADA_MV_V=1: the 16-byte-load versions, measured slower (each lane then reads
/// 32 consecutive inputs, so one load touches 32 cache lines instead of 8).
fn mv_name(base: &str) -> String {
    if std::env::var_os("ADA_MV_V").is_some() { format!("{base}_v") } else { base.to_string() }
}

fn staged_nib(cols: usize, multi: bool) -> bool {
    static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("ADA_NIB_STAGE").unwrap_or_default());
    cols <= 4096 && cols % 256 == 0 &&
        (mode == "1" || mode == if multi { "many" } else { "single" })
}

/// On by default (ADA_COMPACT=0 turns it off): every Q4_K, Q5_K, IQ4_XS and Q6_K matrix keeps the file's block scales
/// (see `compact_nib_scales`). check-compact-dense finds every shape of all three Qwen4 files bit for bit identical.
fn compact_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    match COMPACT_FORCE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => *ON.get_or_init(|| std::env::var("ADA_COMPACT").as_deref() != Ok("0")),
    }
}

/// check-compact-dense loads each matrix both ways: 0 follows ADA_COMPACT, 1 expanded, 2 compact.
static COMPACT_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Every Q4_K, Q5_K, IQ4_XS and Q6_K shape of the model, expanded and compact: single, partial, 1 to 4 inputs, and both
/// expansions must agree bit for bit.
pub fn check_compact_dense(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let mut seen = Vec::new();
    let (mut checked, mut saved) = (0, 0usize);
    for t in model.order.iter().map(|k| &model.tensors[k]) {
        if !matches!(t.kind, Kind::Q4K | Kind::Q5K | Kind::Iq4Xs | Kind::Q6K) || t.shape.len() != 2 || t.shape[0] % 256 != 0 {
            continue;
        }
        let key = (t.kind, t.shape[0], t.shape[1]);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let load = |mode: u8| -> Res<Matrix> {
            COMPACT_FORCE.store(mode, std::sync::atomic::Ordering::Relaxed);
            let m = Matrix::load_with_head(&gpu, &model, t, false);
            COMPACT_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
            m
        };
        let (mut a, mut b) = (load(1)?, load(2)?);
        if a.integer.is_some() || b.integer.is_some() {
            return Err("unset ADA_DP4A".into());
        }
        let size = |m: &Matrix| m.ranges().iter().map(|v| v.1).sum::<usize>();
        if size(&b) >= size(&a) {
            return Err(format!("{}: compact layout inactive (ADA_MV_V or ADA_NIB_STAGE set?)", t.name).into());
        }
        saved += size(&a) - size(&b);
        let stride = a.cols + 16;
        let input = Mem::new(4 * stride * 4)?;
        let x: Vec<f32> = (0..4 * stride).map(|i| ((i as f32 * 0.7081).sin() * 23.).cos()).collect();
        input.write(0, &x)?;
        let part = a.rows.min(257);
        let out = Mem::new(4 * (a.rows * 4).max(a.cols * part))?;
        let compare = |what: &str, bytes: usize, l: &Matrix, r: &Matrix, f: &dyn Fn(&Matrix) -> Res<()>| -> Res<()> {
            let (mut first, mut second) = (vec![0u8; bytes], vec![0xffu8; bytes]);
            f(l)?;
            out.read(&mut first)?;
            out.write(0, &second)?;
            f(r)?;
            out.read(&mut second)?;
            if first != second {
                return Err(format!("{} {what}: compact output differs", t.name).into());
            }
            Ok(())
        };
        compare("single", a.rows * 4, &a, &b, &|m| m.mul(input.ptr, out.ptr))?;
        compare("partial", part * 4, &a, &b, &|m| m.mul_part(input.ptr, out.ptr, m.rows - part, part))?;
        for n in 1..=4 {
            compare(&format!("n={n}"), a.rows * n * 4, &a, &b, &|m| m.mul_many(input.ptr, stride, out.ptr, n))?;
        }
        a.rows = part;
        b.rows = part;
        compare("f32 expansion", a.cols * part * 4, &a, &b, &|m| m.expanded(out.ptr).map(|_| ()))?;
        compare("f16 expansion", a.cols * part * 2, &a, &b, &|m| m.expanded_half(out.ptr))?;
        println!("{:?} {}x{} ({}): identical, {} -> {} bytes", t.kind, t.shape[1], t.shape[0], t.name, size(&a), size(&b));
        checked += 1;
    }
    println!("{checked} shapes identical; {:.1} MB saved on those matrices", saved as f64 / 1e6);
    Ok(())
}

/// Per 256-weight block: Q4_K / Q5_K {d, dmin: f32, 8 scale bytes, 8 min bytes}, IQ4_XS {d: f32, 8 signed scales}.
fn compact_nib_scales(kind: Kind, data: &[u8]) -> Vec<u8> {
    let (_, size) = kind.block();
    let mut out = Vec::with_capacity(data.len() / size * 24);
    for b in data.chunks_exact(size) {
        out.extend_from_slice(&half(b, 0).to_le_bytes());
        if kind == Kind::Iq4Xs {
            let high = u16_at(b, 2);
            for ib in 0..8 {
                let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as u32 | (((high >> (2 * ib)) & 3) << 4);
                out.push((ls as i32 - 32) as i8 as u8);
            }
        } else {
            out.extend_from_slice(&half(b, 2).to_le_bytes());
            let (sc, mn): (Vec<u8>, Vec<u8>) = (0..8).map(|j| { let (a, m) = k4_scale_min(j, &b[4..16]); (a as u8, m as u8) }).unzip();
            out.extend_from_slice(&sc);
            out.extend_from_slice(&mn);
        }
    }
    out
}

/// ADA_MV_L1 (default on; 0 = off): the few-input products of Q8_0, compact Q4_K/Q5_K/IQ4_XS and compact Q6_K matrices
/// (MTP checks) read their inputs through L1 instead of staging them in shared memory per block (bit-identical results).
fn mv_l1() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::flags::is("ADA_MV_L1", "0"))
}

/// The L1 kernels `base`1..4 when ADA_MV_L1 is on, used from `from` inputs on (measured per format, 2026-12-18:
/// Q8_0 and compact Q4_K/Q5_K/IQ4_XS from 1, compact Q6_K (the output head) from 3; ADA_MV_L1=all: every format from 1).
fn l1_kernels(gpu: &Gpu, base: &str, from: usize) -> Res<Option<([Kernel; 4], usize)>> {
    if let Some(rr) = mv_rr() {
        return Ok(Some((many(gpu, &base.replace("_l", &format!("_r{rr}_")))?, 1)));
    }
    if !mv_l1() || from > 4 { return Ok(None); }
    Ok(Some((many(gpu, base)?, from)))
}

/// ADA_MV_RR=1|2|8 (experiment): every L1 product from 1 input on, RR rows a warp whatever the height.
fn mv_rr() -> Option<usize> {
    static RR: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *RR.get_or_init(|| crate::flags::var("ADA_MV_RR").and_then(|v| v.parse().ok()).filter(|v| [1, 2, 8].contains(v)))
}

fn mv_blocks() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("ADA_MV_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(384))
}

fn many(gpu: &Gpu, base: &str) -> Res<[Kernel; 4]> {
    Ok([gpu.kernel(&format!("{base}1"))?, gpu.kernel(&format!("{base}2"))?, gpu.kernel(&format!("{base}3"))?, gpu.kernel(&format!("{base}4"))?])
}

struct Integer {
    quant: Kernel,
    run: [Kernel; 4],
    scratch: Mem,
}

pub struct Matrix {
    integer: Option<Integer>,
    data: Data,
    pub cols: usize,
    pub rows: usize,
    run: Kernel,
    /// The same for 1 to 4 inputs at once (index n - 1).
    run_many: [Kernel; 4],
    /// The same reading the inputs through L1 (mv_*_l: no shared memory, 4 inputs a launch), used from this many inputs on.
    l1: Option<([Kernel; 4], usize)>,
    expand: Kernel,
    /// The same writing FP16.
    expand_half: Kernel,
}

impl Matrix {
    pub fn load(gpu: &Gpu, model: &Model, t: &Tensor) -> Res<Matrix> {
        Self::load_with_head(gpu, model, t, std::env::var("ADA_COMPACT_HEAD").as_deref() == Ok("1"))
    }

    fn load_with_head(gpu: &Gpu, model: &Model, t: &Tensor, compact_head: bool) -> Res<Matrix> {
        let cols = t.shape[0];
        let rows = t.elements() / cols;
        let data = model.data(t);
        let format = match t.kind {
            Kind::Q4K => 4, Kind::Q5K => 5, Kind::Q6K => 6,
            Kind::Q8_0 => 8, Kind::Iq4Xs => 14, _ => 0,
        };
        let enabled = match std::env::var("ADA_DP4A").as_deref() {
            Ok("1") => true,
            Ok("head") => t.name == "output.weight",
            Ok("dense") => t.name != "output.weight" && rows >= 512,
            _ => false,
        };
        let integer = if enabled && format != 0 && cols % 256 == 0 {
            Some(Integer {
                quant: gpu.kernel("ada_quant8")?,
                run: many(gpu, &format!("ada_dp{format}_"))?,
                scratch: Mem::new(4 * (cols / 32) * 40)?,
            })
        } else { None };
        Ok(if bytes_form(t.kind).is_some() && cols % 256 == 0 {
            let b = to_bytes(t.kind, data, rows, cols);
            let offsets = if b.offsets.is_empty() { None } else { Some(upload(&b.offsets)?) };
            if t.kind == Kind::Q6K {
                // Values were stored as v - 32; back to 0..63.
                let words: Vec<u32> = b.q.chunks_exact(8).map(|c| c.iter().enumerate().fold(0u32, |w, (j, &v)| w | ((((v as i32 + 32) as u32) & 15) << (4 * j)))).collect();
                let hi: Vec<u16> = b.q.chunks_exact(8).map(|c| c.iter().enumerate().fold(0u16, |h, (j, &v)| h | (((((v as i32 + 32) as u16) >> 4) & 3) << (2 * j)))).collect();
                // Preserve the native signed subscales and the exact FP32 block multiplier.
                // The packed integer and vector-load experiments expect expanded scales.
                let compact = (t.name == "output.weight" && compact_head || compact_dense()) && integer.is_none()
                    && std::env::var_os("ADA_MV_V").is_none();
                let scales = if compact {
                    let mut packed = Vec::with_capacity(rows * cols / 256 * 20);
                    for block in data.chunks_exact(210) {
                        packed.extend_from_slice(&half(block, 208).to_le_bytes());
                        packed.extend_from_slice(&block[192..208]);
                    }
                    assert_eq!(packed.len(), rows * cols / 256 * 20);
                    upload(&packed)?
                } else {
                    upload(&b.scales)?
                };
                let (mv, batch, expand, expand_half) = if compact {
                    ("mv_compact".to_owned(), "mv_compact_n", "dequant_compact", "dequant_compact_h")
                } else {
                    (mv_name("mv_six"), "mv_six_n", "dequant_six", "dequant_six_h")
                };
                Matrix {
                    integer, data: Data::Six { q: upload(&words)?, hi: upload(&hi)?, scales }, cols, rows,
                    run: gpu.kernel(&mv)?, run_many: many(gpu, batch)?, l1: if compact { l1_kernels(gpu, "mv_compact_l", if crate::flags::is("ADA_MV_L1", "all") { 1 } else { 3 })? } else { None },
                    expand: gpu.kernel(expand)?, expand_half: gpu.kernel(expand_half)?,
                }
            } else if matches!(t.kind, Kind::Q4K | Kind::Q5K | Kind::Iq4Xs) {
                // Eight weights to a word.
                let words: Vec<u32> = b.q.chunks_exact(8).map(|c| c.iter().enumerate().fold(0u32, |w, (j, &v)| w | (((v as u32) & 15) << (4 * j)))).collect();
                let hi: Option<Vec<u8>> = (t.kind == Kind::Q5K).then(|| b.q.chunks_exact(8).map(|c| c.iter().enumerate().fold(0u8, |h, (j, &v)| h | ((((v as u8) >> 4) & 1) << j))).collect());
                let hi = match hi {
                    Some(h) => Some(upload(&h)?),
                    None => None,
                };
                let affine = t.kind != Kind::Iq4Xs && offsets.is_some();
                // ADA_COMPACT=1: the file's own block scales (24 or 12 bytes per 256 weights instead of 64 or 32);
                // the kernels form each scale and offset exactly as `convert` does.
                if compact_dense() && integer.is_none() && std::env::var_os("ADA_MV_V").is_none() && !(affine && staged_nib(cols, false)) {
                    let scales = upload(&compact_nib_scales(t.kind, data))?;
                    return Ok(Matrix {
                        integer,
                        data: Data::Nibbles { q: upload(&words)?, hi, scales, offsets: None, iq4: t.kind == Kind::Iq4Xs },
                        cols,
                        rows,
                        run: gpu.kernel("mv_nibc")?,
                        run_many: many(gpu, "mv_nibc_n")?, l1: l1_kernels(gpu, "mv_nibc_l", if crate::flags::is("ADA_MV_L1", "all") { 1 } else { 1 })?,
                        expand: gpu.kernel("dequant_nibc")?, expand_half: gpu.kernel("dequant_nibc_h")?,
                    });
                }
                Matrix {
                    integer,
                    data: Data::Nibbles { q: upload(&words)?, hi, scales: upload(&b.scales)?, offsets, iq4: t.kind == Kind::Iq4Xs },
                    cols,
                    rows,
                    run: if affine && staged_nib(cols, false) { gpu.kernel("mv_stage45")? }
                         else { gpu.kernel(&mv_name("mv_nib"))? },
                    run_many: many(gpu, if affine && staged_nib(cols, true) { "mv_stage45_n" } else { "mv_nib_n" })?, l1: None,
                    expand: gpu.kernel("dequant_nib")?, expand_half: gpu.kernel("dequant_nib_h")?,
                }
            } else {
                Matrix { integer, data: Data::Quant { q: upload(&b.q)?, scales: upload(&b.scales)?, offsets, bs: b.bs }, cols, rows, run: gpu.kernel(&mv_name("mv_q"))?, run_many: many(gpu, "mv_q_n")?, l1: l1_kernels(gpu, "mv_q_l", 1)?, expand: gpu.kernel("dequant")?, expand_half: gpu.kernel("dequant_h")? }
            }
        } else if t.kind == Kind::Bf16 && cols % 4 == 0 && std::env::var_os("ADA_BF16_AS_F32").is_none() {
            let w = Mem::new(data.len())?;
            w.write(0, data)?;
            Matrix { integer, data: Data::Half(w), cols, rows, run: gpu.kernel("mv_bf16")?, run_many: many(gpu, "mv_bf16_n")?, l1: None, expand: gpu.kernel("dequant_bf16")?, expand_half: gpu.kernel("dequant_bf16_h")? }
        } else {
            let mut values = vec![0f32; rows * cols];
            quant::decode_parallel(t.kind, data, &mut values, 12);
            Matrix { integer, data: Data::Full(upload(&values)?), cols, rows, run: gpu.kernel("mv_f32")?, run_many: many(gpu, "mv_f32_n")?, l1: None, expand: gpu.kernel("copy_f32")?, expand_half: gpu.kernel("f32_to_f16")? }
        })
    }

    /// The weights as f32 for a matrix-matrix multiply: the matrix's own memory if it is held that way, else `scratch`.
    pub fn expanded(&self, scratch: u64) -> Res<u64> {
        let n = self.rows * self.cols;
        let blocks = n.div_ceil(256) as u32;
        match &self.data {
            Data::Full(w) => return Ok(w.ptr),
            Data::Half(w) => self.expand.launch(blocks, 256, &[Arg::Ptr(w.ptr), Arg::Ptr(scratch), Arg::I32(n as i32)])?,
            Data::Six { q, hi, scales } => self.expand.launch(blocks, 256, &[Arg::Ptr(q.ptr), Arg::Ptr(hi.ptr), Arg::Ptr(scales.ptr), Arg::Ptr(scratch), Arg::I32(n as i32)])?,
            Data::Quant { q, scales, offsets, bs } => self.expand.launch(
                blocks,
                256,
                &[Arg::Ptr(q.ptr), Arg::Ptr(scales.ptr), Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)), Arg::Ptr(scratch), Arg::I32(n as i32), Arg::I32(*bs as i32)],
            )?,
            Data::Nibbles { q, hi, scales, offsets, iq4 } => self.expand.launch(
                blocks,
                256,
                &[
                    Arg::Ptr(q.ptr),
                    Arg::Ptr(hi.as_ref().map_or(0, |h| h.ptr)),
                    Arg::Ptr(scales.ptr),
                    Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)),
                    Arg::Ptr(scratch),
                    Arg::I32(n as i32),
                    Arg::I32(i32::from(*iq4)),
                ],
            )?,
        }
        Ok(scratch)
    }

    /// The weights as FP16 into `out` (rows x cols, no padding), for the tensor cores.
    pub fn expanded_half(&self, out: u64) -> Res<()> {
        let n = self.rows * self.cols;
        let (each, words) = (n.div_ceil(256) as u32, (n / 8).div_ceil(256) as u32);
        match &self.data {
            Data::Full(w) => self.expand_half.launch(each, 256, &[Arg::Ptr(w.ptr), Arg::Ptr(out), Arg::I32(n as i32)]),
            Data::Half(w) => self.expand_half.launch(each, 256, &[Arg::Ptr(w.ptr), Arg::Ptr(out), Arg::I32(n as i32)]),
            Data::Six { q, hi, scales } => self.expand_half.launch(words, 256, &[Arg::Ptr(q.ptr), Arg::Ptr(hi.ptr), Arg::Ptr(scales.ptr), Arg::Ptr(out), Arg::I32(n as i32)]),
            Data::Quant { q, scales, offsets, bs } => self.expand_half.launch(
                each,
                256,
                &[Arg::Ptr(q.ptr), Arg::Ptr(scales.ptr), Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)), Arg::Ptr(out), Arg::I32(n as i32), Arg::I32(*bs as i32)],
            ),
            Data::Nibbles { q, hi, scales, offsets, iq4 } => self.expand_half.launch(
                words,
                256,
                &[Arg::Ptr(q.ptr), Arg::Ptr(hi.as_ref().map_or(0, |h| h.ptr)), Arg::Ptr(scales.ptr), Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)), Arg::Ptr(out), Arg::I32(n as i32), Arg::I32(i32::from(*iq4))],
            ),
        }
    }

    /// The device memory the weights occupy, as (address, bytes) pieces.
    pub fn ranges(&self) -> Vec<(u64, usize)> {
        let m = |x: &Mem| (x.ptr, x.bytes);
        match &self.data {
            Data::Quant { q, scales, offsets, .. } => [Some(m(q)), Some(m(scales)), offsets.as_ref().map(m)].into_iter().flatten().collect(),
            Data::Nibbles { q, hi, scales, offsets, .. } => [Some(m(q)), hi.as_ref().map(m), Some(m(scales)), offsets.as_ref().map(m)].into_iter().flatten().collect(),
            Data::Six { q, hi, scales } => vec![m(q), m(hi), m(scales)],
            Data::Half(w) | Data::Full(w) => vec![m(w)],
        }
    }

    /// The f32 weights of a matrix held at full precision.
    pub fn f32(&self) -> Option<u64> {
        match &self.data {
            Data::Full(w) => Some(w.ptr),
            _ => None,
        }
    }

    /// (low words, high bits, scales, compact) of a Q6_K matrix, for the fused kernels. `compact`: the scales are the
    /// file's block records (CompactSix), else an f32 per 16 weights.
    pub fn six(&self) -> Option<(u64, u64, u64, bool)> {
        match &self.data {
            Data::Six { q, hi, scales } => Some((q.ptr, hi.ptr, scales.ptr, scales.bytes == self.rows * self.cols / 256 * 20)),
            _ => None,
        }
    }

    /// (bytes, scales) of an 8-bit matrix with a scale per 32 weights and no offsets, for the fused kernels.
    pub fn q8(&self) -> Option<(u64, u64)> {
        match &self.data {
            Data::Quant { q, scales, offsets: None, bs: 32 } => Some((q.ptr, scales.ptr)),
            _ => None,
        }
    }

    // Only full matrix products use the experimental path. Stacked draft
    // expert slices keep the reference kernel and its row offsets.
    fn integer_mul(&self, dp: &Integer, x: u64, stride: usize, out: u64, n: usize) -> Res<()> {
        let cols = self.cols as i32;
        dp.quant.launch((n * self.cols / 256) as u32, 256, &[
            Arg::Ptr(x), Arg::Ptr(dp.scratch.ptr), Arg::I32(cols), Arg::I32(stride as i32), Arg::I32(n as i32),
        ])?;
        self.integer_dot(dp, dp.scratch.ptr, out, n)
    }

    // Quantization is valid only for this pair of launches on the main stream.
    // Pointer identity is insufficient to cache it across layers.
    pub fn integer_pair(&self, other: &Self, x: u64, y: u64, z: u64, n: usize) -> Res<bool> {
        let (Some(a), Some(b)) = (&self.integer, &other.integer) else { return Ok(false) };
        if n > 4 || self.cols != other.cols { return Ok(false); }
        self.integer_mul(a, x, self.cols, y, n)?;
        other.integer_dot(b, a.scratch.ptr, z, n)?;
        Ok(true)
    }

    fn integer_dot(&self, dp: &Integer, packed: u64, out: u64, n: usize) -> Res<()> {
        let (q, hi, scales, offsets) = match &self.data {
            Data::Six { q, hi, scales } => (q.ptr, hi.ptr, scales.ptr, 0),
            Data::Quant { q, scales, .. } => (q.ptr, 0, scales.ptr, 0),
            Data::Nibbles { q, hi, scales, offsets, .. } =>
                (q.ptr, hi.as_ref().map_or(0, |m| m.ptr), scales.ptr, offsets.as_ref().map_or(0, |m| m.ptr)),
            _ => unreachable!(),
        };
        let cols = self.cols as i32;
        dp.run[n-1].launch(self.rows.div_ceil(8).min(mv_blocks()) as u32, 256, &[
            Arg::Ptr(q), Arg::Ptr(hi), Arg::Ptr(scales), Arg::Ptr(offsets), Arg::Ptr(packed),
            Arg::Ptr(out), Arg::I32(cols), Arg::I32(self.rows as i32),
        ])
    }

    fn mv_shared(&self, n: usize, multi: bool) -> u32 {
        let bytes = n * self.cols * 4;
        let stage = matches!(&self.data, Data::Nibbles { offsets: Some(_), iq4: false, .. })
            && staged_nib(self.cols, multi);
        (bytes + if stage { bytes / 8 } else { 0 }) as u32
    }

    /// out[t] = W x[t] for up to 8 inputs `stride` floats apart, each weight read once per launch of up to 4.
    pub fn mul_many(&self, x: u64, stride: usize, out: u64, n: usize) -> Res<()> {
        assert!((1..=8).contains(&n));
        // Up to 4 inputs a launch, as many as fit in 64 KB of shared memory.
        let l1 = self.l1.as_ref().is_some_and(|(_, from)| n.min(4) >= *from);
        let per = if self.integer.is_some() || l1 { 4 } else { (4).min((64 << 10) / (self.cols * 4)).max(1) };
        let mut done = 0;
        while done < n {
            let k = per.min(n - done);
            self.mul_chunk(x + (done * stride * 4) as u64, stride, out + (done * self.rows * 4) as u64, k, l1)?;
            done += k;
        }
        Ok(())
    }

    fn mul_chunk(&self, x: u64, stride: usize, out: u64, n: usize, l1: bool) -> Res<()> {
        if let Some(dp) = &self.integer {
            return self.integer_mul(dp, x, stride, out, n);
        }
        let (blocks, shared, run) = match &self.l1 {
            Some((kernels, _)) if l1 => {
                // a warp per row, per 2 rows of the output head (the kernels' choice)
                let per_warp = mv_rr().unwrap_or(if matches!(self.data, Data::Six { .. }) && self.rows >= 1024 { 2 } else { 1 });
                (self.rows.div_ceil(8 * per_warp).min(1024) as u32, 0, &kernels[n - 1])
            }
            _ => (self.rows.div_ceil(8).min(mv_blocks()) as u32, self.mv_shared(n, true), &self.run_many[n - 1]),
        };
        run.allow_shared(shared)?;
        let (cols, rows, s) = (Arg::I32(self.cols as i32), Arg::I32(self.rows as i32), Arg::I32(stride as i32));
        match &self.data {
            Data::Quant { q, scales, offsets, bs } => run.launch_shared(
                blocks,
                256,
                shared,
                &[Arg::Ptr(q.ptr), Arg::Ptr(scales.ptr), Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)), Arg::Ptr(x), s, Arg::Ptr(out), cols, rows, Arg::I32(*bs as i32)],
            ),
            Data::Nibbles { q, hi, scales, offsets, iq4 } => run.launch_shared(
                blocks,
                256,
                shared,
                &[
                    Arg::Ptr(q.ptr),
                    Arg::Ptr(hi.as_ref().map_or(0, |h| h.ptr)),
                    Arg::Ptr(scales.ptr),
                    Arg::Ptr(offsets.as_ref().map_or(0, |o| o.ptr)),
                    Arg::Ptr(x),
                    s,
                    Arg::Ptr(out),
                    cols,
                    rows,
                    Arg::I32(i32::from(*iq4)),
                ],
            ),
            Data::Six { q, hi, scales } => run.launch_shared(blocks, 256, shared, &[Arg::Ptr(q.ptr), Arg::Ptr(hi.ptr), Arg::Ptr(scales.ptr), Arg::Ptr(x), s, Arg::Ptr(out), cols, rows]),
            Data::Half(w) | Data::Full(w) => run.launch_shared(blocks, 256, shared, &[Arg::Ptr(w.ptr), Arg::Ptr(x), s, Arg::Ptr(out), cols, rows]),
        }
    }

    /// out = W x, queued.
    pub fn mul(&self, x: u64, out: u64) -> Res<()> {
        if let Some(dp) = &self.integer {
            return self.integer_mul(dp, x, self.cols, out, 1);
        }
        if crate::cuda::KERNEL_TIMING.load(std::sync::atomic::Ordering::Relaxed) {
            let kind = match &self.data {
                Data::Quant { .. } => "q8",
                Data::Nibbles { hi: Some(_), .. } => "q5",
                Data::Nibbles { iq4: true, .. } => "iq4",
                Data::Nibbles { .. } => "q4",
                Data::Six { .. } => "q6",
                Data::Half(_) => "bf16",
                Data::Full(_) => "f32",
            };
            // Intern only the finite set of shapes, not a string per launch.
            thread_local! {
                static LABELS: std::cell::RefCell<std::collections::HashMap<(&'static str,usize,usize), &'static str>>
                    = std::cell::RefCell::new(std::collections::HashMap::new());
            }
            let tag = LABELS.with(|labels| *labels.borrow_mut().entry((kind, self.rows, self.cols))
                .or_insert_with(|| Box::leak(format!("{kind} {}x{}", self.rows, self.cols).into_boxed_str())));
            crate::cuda::TAG.with(|t| t.set(Some(tag)));
        }
        self.mul_part(x, out, 0, self.rows)
    }

    /// out[0 .. nrows] = W[0 .. nrows] x: the first rows only (all of them for the integer path, which has no part).
    pub fn mul_first(&self, x: u64, out: u64, nrows: usize) -> Res<()> {
        if self.integer.is_some() || nrows >= self.rows {
            return self.mul(x, out);
        }
        self.mul_part(x, out, 0, nrows)
    }

    /// out[0 .. rows] = W[row0 .. row0 + rows] x: a stretch of rows (one expert of a stacked expert tensor).
    pub fn mul_part(&self, x: u64, out: u64, row0: usize, nrows: usize) -> Res<()> {
        assert!(row0 + nrows <= self.rows);
        let c = self.cols;
        let blocks = nrows.div_ceil(8).min(mv_blocks()) as u32;
        let shared = self.mv_shared(1, false);
        let (cols, rows) = (Arg::I32(self.cols as i32), Arg::I32(nrows as i32));
        let off = |m: &Mem, bytes_per_row: usize| m.ptr + (row0 * bytes_per_row) as u64;
        match &self.data {
            Data::Quant { q, scales, offsets, bs } => self.run.launch_shared(
                blocks,
                256,
                shared,
                &[
                    Arg::Ptr(off(q, c)),
                    Arg::Ptr(off(scales, c / bs * 4)),
                    Arg::Ptr(offsets.as_ref().map_or(0, |o| off(o, c / bs * 4))),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    cols,
                    rows,
                    Arg::I32(*bs as i32),
                ],
            ),
            Data::Nibbles { q, hi, scales, offsets, iq4 } => self.run.launch_shared(
                blocks,
                256,
                shared,
                &[
                    Arg::Ptr(off(q, c / 2)),
                    Arg::Ptr(hi.as_ref().map_or(0, |h| off(h, c / 8))),
                    // c / 32 * 4 bytes a row, or a compact block record per 256 weights
                    Arg::Ptr(off(scales, scales.bytes / self.rows)),
                    Arg::Ptr(offsets.as_ref().map_or(0, |o| off(o, c / 32 * 4))),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    cols,
                    rows,
                    Arg::I32(i32::from(*iq4)),
                ],
            ),
            Data::Six { q, hi, scales } => self.run.launch_shared(blocks, 256, shared, &[Arg::Ptr(off(q, c / 2)), Arg::Ptr(off(hi, c / 4)), Arg::Ptr(off(scales, scales.bytes / self.rows)), Arg::Ptr(x), Arg::Ptr(out), cols, rows]),
            Data::Half(w) => self.run.launch_shared(blocks, 256, shared, &[Arg::Ptr(off(w, c * 2)), Arg::Ptr(x), Arg::Ptr(out), cols, rows]),
            Data::Full(w) => self.run.launch_shared(blocks, 256, shared, &[Arg::Ptr(off(w, c * 4)), Arg::Ptr(x), Arg::Ptr(out), cols, rows]),
        }
    }
}
