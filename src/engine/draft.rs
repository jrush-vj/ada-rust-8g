//! Experimental Qwen4 block drafter. Only proposes tokens. Ada's regular
//! target verification owns the emitted sequence and all target rollback.
use super::*;
use std::cell::Cell;
use Arg::{Ptr as P, I32 as I};

struct Packed {
    mem: Mem,
    fmt: u32,
    cols: usize,
    rows: usize,
}
pub(super) struct Draft {
    weights: HashMap<String, Mem>,
    packed: HashMap<String, Packed>,
    taps: Vec<i64>,
    feat: Mem,
    cache: Mem,
    scratch: Vec<Mem>,
    logits: Mem,
    converted: Mem,
    mask: u32,
    valid_from: Cell<usize>,
    injected: Cell<usize>,
}
impl Draft {
    pub(super) fn load(path: &str, k: &HashMap<&'static str, Kernel>, vocab: usize) -> Res<Self> {
        if vocab != 248320 {
            return Err("DFlash requires 248320 target tokens".into());
        }
        let model = Model::open(path)?;
        crate::dflash::validate(&model)?;
        if model.tensors.len() != 81 || model.int("tokenizer.ggml.mask_token_id")? != 248077 {
            return Err("unsupported DFlash layout".into());
        }
        let taps = model.ints("dflash.target_layers")?;
        if taps != [20, 24, 28, 32, 36] {
            return Err("expected Qwen4 layer-input tap convention [20,24,28,32,36]".into());
        }
        let mut weights = HashMap::new();
        let mut packed = HashMap::new();
        let pack = crate::flags::is("ADA_DFLASH_PACKED", "1");
        let tmp = Mem::new(4 << 20)?;
        for t in model.tensors.values() {
            if pack && t.shape.len() == 2 && matches!(t.kind, crate::quant::Kind::Q4K | crate::quant::Kind::Q6K)
                && t.name != "selector_predecessor.weight" && t.name != "selector_successor.weight"
            {
                let (cols, rows) = (t.shape[0], t.shape[1]);
                let block = if t.kind == crate::quant::Kind::Q4K { 144 } else { 210 };
                if cols % 256 != 0 || t.bytes != rows * (cols / 256) * block {
                    return Err(format!("unsupported packed DFlash shape for {}", t.name).into());
                }
                let dev = Mem::new(t.bytes)?;
                dev.write(0, model.data(t))?;
                packed.insert(t.name.clone(), Packed { mem: dev, fmt: if block == 144 { 12 } else { 14 }, cols, rows });
                continue;
            }
            let fp32 = t.shape.len() != 2;
            let dev = Mem::new(t.elements() * if fp32 { 4 } else { 2 })?;
            let (n, bytes) = t.kind.block();
            let chunk = (1 << 20) / n;
            for (i, b) in model.data(t).chunks(chunk * bytes).enumerate() {
                let len = b.len() / bytes * n;
                let mut data = vec![0f32; len];
                quant::decode_parallel(t.kind, b, &mut data, 4);
                if fp32 {
                    dev.write(i * chunk * n * 4, &data)?;
                } else {
                    tmp.write(0, &data)?;
                    k["f32_to_f16"].launch(
                        len.div_ceil(256) as u32,
                        256,
                        &[
                            P(tmp.ptr),
                            P(dev.ptr + (i * chunk * n * 2) as u64),
                            I(len as i32),
                        ],
                    )?;
                }
            }
            weights.insert(t.name.clone(), dev);
        }
        Ok(Self {
            weights,
            packed,
            taps,
            mask: 248077,
            feat: Mem::new(2052 * 10240 * 2)?,
            cache: Mem::new(10 * 2048 * 256 * 4)?,
            scratch: (0..11)
                .map(|i| {
                    Mem::new(if i == 1 || i == 2 {
                        64 * D * 4
                    } else {
                        4 * 6144 * 4
                    })
                })
                .collect::<Res<Vec<_>>>()?,
            logits: Mem::new(4 * vocab * 4)?,
            converted: Mem::new(64 * D * 2)?,
            valid_from: Cell::new(usize::MAX),
            injected: Cell::new(0),
        })
    }
    fn w(&self, name: &str) -> u64 {
        self.weights[name].ptr
    }
    fn s(&self, i: usize) -> u64 {
        self.scratch[i].ptr
    }
    fn matmul(&self, name: &str, x: u64, y: u64, cols: usize, rows: usize, b: usize, x_half: bool, eng: &Engine) -> Res<()> {
        if let Some(p) = self.packed.get(name) {
            if p.cols != cols || p.rows != rows || cols % 256 != 0 {
                return Err(format!("packed DFlash shape mismatch for {name}").into());
            }
            let blocks = rows.div_ceil(4) * b.div_ceil(4);
            eng.run("df_gemv_packed", blocks, 128, &[
                P(p.mem.ptr), P(x), P(y), I(cols as i32), I(rows as i32), I(b as i32), I(p.fmt as i32), I(i32::from(x_half)),
            ])
        } else if x_half {
            eng.blas.mul_half(self.w(name), rows, cols, x, y, b)
        } else {
            eng.each("f32_to_f16", cols * b, &[P(x), P(self.converted.ptr), I((cols * b) as i32)])?;
            eng.blas.mul_half(self.w(name), rows, cols, self.converted.ptr, y, b)
        }
    }
    fn invalidate(&self) {
        self.valid_from.set(usize::MAX);
        self.injected.set(0);
    }
}
impl Engine<'_> {
    pub(crate) fn df_reset(&self) {
        if let Some(d) = &self.draft {
            d.invalidate()
        }
    }
    pub(crate) fn df_capture(&self, il: usize, pos: usize, n: usize, x: u64) -> Res<()> {
        let Some(d) = &self.draft else { return Ok(()) };
        let Some(i) = d.taps.iter().position(|&v| v == il as i64) else {
            return Ok(());
        };
        let skip = n.saturating_sub(2052);
        let len = n - skip;
        if i == 0 {
            d.valid_from.set(
                d.valid_from
                    .get()
                    .min(pos)
                    .max((pos + n).saturating_sub(2052)),
            );
            d.injected.set(d.injected.get().min(pos));
        }
        self.each(
            "df_capture",
            len * D,
            &[
                P(x + (skip * WIDE * 4) as u64),
                P(d.feat.ptr),
                I((pos + skip) as i32),
                I(len as i32),
                I(i as i32),
            ],
        )
    }
    pub(super) fn df_propose(&mut self, token: u32, count: usize) -> Res<Option<Vec<u32>>> {
        let Some(d) = &self.draft else {
            return Ok(None);
        };
        let stats = crate::flags::is("ADA_DFLASH_STATS", "1");
        let pos = self.tokens.len();
        let reason = if count == 0 || count > 3 { Some("count") }
            else if pos == 0 { Some("pos0") }
            else if d.valid_from.get() > pos.saturating_sub(2048) { Some("feature_history") }
            else if !self.images.is_empty() { Some("images") } else { None };
        if let Some(reason) = reason {
            if stats { eprintln!("DF_FALLBACK asked={count} reason={reason}"); }
            return Ok(None);
        }
        let n = count + 1;
        let input = d.s(0);
        let mask = d.mask;
        for i in 0..n {
            self.embedding_to(
                if i == 0 { token } else { mask },
                input + (i * D * 4) as u64,
            )?;
        }
        let d = self.draft.as_ref().unwrap();
        let mul = |name: &str, x: u64, y: u64, cols: usize, rows: usize, b: usize| -> Res<()> {
            d.matmul(name, x, y, cols, rows, b, false, self)
        };
        let rope = |x: u64, p: usize, h: usize, b: usize| {
            self.each(
                "df_rope",
                b * h * 64,
                &[P(x), I(p as i32), I(h as i32), I(b as i32)],
            )
        };
        let cache = |l: usize, v: usize| d.cache.ptr + ((l * 2 + v) * 2048 * 256 * 4) as u64;
        let mut at = d.injected.get().max(pos.saturating_sub(2048));
        while at < pos {
            let b = (pos - at)
                .min(64)
                .min(2048 - at % 2048)
                .min(2052 - at % 2052);
            d.matmul(
                "fc.weight",
                d.feat.ptr + ((at % 2052) * 10240 * 2) as u64,
                d.s(1),
                10240,
                D,
                b,
                true,
                self,
            )?;
            self.norm(d.s(1), d.w("enc.output_norm.weight"), d.s(2), b * D, D, D)?;
            for l in 0..5 {
                let dest = cache(l, 0) + ((at % 2048) * 256 * 4) as u64;
                mul(&format!("blk.{l}.attn_k.weight"), d.s(2), d.s(3), D, 256, b)?;
                self.norm(
                    d.s(3),
                    d.w(&format!("blk.{l}.attn_k_norm.weight")),
                    dest,
                    b * 256,
                    128,
                    128,
                )?;
                rope(dest, at, 2, b)?;
                mul(
                    &format!("blk.{l}.attn_v.weight"),
                    d.s(2),
                    cache(l, 1) + ((at % 2048) * 256 * 4) as u64,
                    D,
                    256,
                    b,
                )?;
            }
            at += b;
        }
        d.injected.set(pos);
        for l in 0..5 {
            let w = |s: &str| format!("blk.{l}.{s}.weight");
            for side in ["attn", "ffn"] {
                self.norm(input, d.w(&w(&format!("{side}_norm"))), d.s(1), n * D, D, D)?;
                mul(&w(&format!("{side}_conv_proj")), d.s(1), d.s(2), D, 512, n)?;
                let conv = |a: u64, b: u64, j| {
                    self.each(
                        "df_conv",
                        n * D,
                        &[
                            P(a),
                            P(d.s(2)),
                            P(d.w(&format!("blk.{l}.{side}_conv_base"))),
                            P(b),
                            I(j),
                            I(n as i32),
                        ],
                    )
                };
                conv(d.s(1), d.s(3), 0)?;
                if side == "attn" {
                    for (key, h, i) in [("q", 16, 5), ("k", 2, 6)] {
                        mul(&w(&format!("attn_{key}")), d.s(3), d.s(4), D, h * 128, n)?;
                        self.norm(
                            d.s(4),
                            d.w(&w(&format!("attn_{key}_norm"))),
                            d.s(i),
                            n * h * 128,
                            128,
                            128,
                        )?;
                        rope(d.s(i), pos, h, n)?;
                    }
                    mul(&w("attn_v"), d.s(3), d.s(7), D, 256, n)?;
                    self.run(
                        "df_attention",
                        n * 16,
                        128,
                        &[
                            P(d.s(5)),
                            P(cache(l, 0)),
                            P(cache(l, 1)),
                            P(d.s(6)),
                            P(d.s(7)),
                            P(d.s(8)),
                            I(pos as i32),
                            I(pos.min(2048) as i32),
                            I(n as i32),
                        ],
                    )?;
                    mul(&w("attn_output"), d.s(8), d.s(9), D, D, n)?;
                } else {
                    mul(&w("ffn_gate"), d.s(3), d.s(4), D, 6144, n)?;
                    mul(&w("ffn_up"), d.s(3), d.s(5), D, 6144, n)?;
                    self.each(
                        "silu_mul",
                        n * 6144,
                        &[P(d.s(4)), P(d.s(5)), P(d.s(6)), I((n * 6144) as i32)],
                    )?;
                    mul(&w("ffn_down"), d.s(6), d.s(9), 6144, D, n)?;
                }
                conv(d.s(9), d.s(10), 1)?;
                self.each("df_add", n * D, &[P(input), P(d.s(10)), I((n * D) as i32)])?;
            }
        }
        self.norm(input, d.w("output_norm.weight"), d.s(1), n * D, D, D)?;
        // The anchor is given. Do not run the 248K output head on it.
        self.output.mul_many(
            d.s(1) + (D * 4) as u64,
            D,
            d.logits.ptr + (self.vocab * 4) as u64,
            count,
        )?;
        let mut width = self.vocab;
        let mut ids_ptr = 0;
        let mut dest = d.s(4);
        loop {
            let tiles = width.div_ceil(1024);
            self.k["df_top"].launch_2d(
                tiles as u32,
                count as u32,
                256,
                &[
                    P(d.logits.ptr),
                    P(ids_ptr),
                    P(dest),
                    I(width as i32),
                    I(self.vocab as i32),
                ],
            )?;
            ids_ptr = dest;
            if tiles == 1 {
                break;
            }
            width = tiles * 16;
            dest = if dest == d.s(4) { d.s(5) } else { d.s(4) };
        }
        mul("selector_hidden.weight", d.s(1), d.s(2), D, 256, n)?;
        self.run(
            "df_select",
            1,
            256,
            &[
                P(d.logits.ptr),
                P(ids_ptr),
                P(d.s(2)),
                P(d.w("selector_predecessor.weight")),
                P(d.w("selector_successor.weight")),
                P(d.s(3)),
                I(token as i32),
                I(self.vocab as i32),
                I(n as i32),
            ],
        )?;
        let mut ids = vec![0u32; count];
        d.scratch[3].read(&mut ids)?;
        let mut eos = false;
        if let Some(i) = ids.iter().position(|&id| id == self.eos) {
            ids.truncate(i + 1);
            eos = true;
        }
        if stats { eprintln!("DF_PROPOSE asked={count} proposed={} anchor={token} eos_truncated={eos}", ids.len()); }
        Ok(Some(ids))
    }
}

#[test]
#[ignore = "requires an idle CUDA device and the installed Gufo draft"]
fn packed_real_shapes_smoke() -> Res<()> {
    use std::io::Write;
    let path = std::env::var("ADA_DFLASH_TEST_GGUF").expect("set ADA_DFLASH_TEST_GGUF to the test draft GGUF");
    let model = Model::open(&path)?;
    let gpu = Gpu::new()?;
    let k = gpu.kernel("df_gemv_packed")?;
    let fc = model.tensor("fc.weight")?;
    let (cols, rows, b) = (fc.shape[0], fc.shape[1], 64usize);
    let wm = Mem::new(fc.bytes)?;
    wm.write(0, model.data(fc))?;
    let xm = Mem::new(b * cols * 2)?;
    xm.write(0, &vec![0x3c00u16; b * cols])?;
    let ym = Mem::new(b * rows * 4)?;
    eprintln!("packed smoke fc xhalf b=64 cols={cols} rows={rows}"); let _ = std::io::stderr().flush();
    k.launch((rows.div_ceil(4) * b.div_ceil(4)) as u32, 128, &[P(wm.ptr), P(xm.ptr), P(ym.ptr), I(cols as i32), I(rows as i32), I(b as i32), I(12), I(1)])?;
    gpu.sync()?;
    let mut out = vec![0f32; rows];
    ym.read(&mut out)?;
    eprintln!("fc xhalf ok first={} last={}", out[0], out[rows - 1]);
    for t in model.tensors.values() {
        if t.shape.len() != 2 || matches!(t.kind, crate::quant::Kind::Q4K | crate::quant::Kind::Q6K) == false
            || t.name == "selector_predecessor.weight" || t.name == "selector_successor.weight" { continue; }
        let (cols, rows) = (t.shape[0], t.shape[1]);
        let fmt = if t.kind == crate::quant::Kind::Q4K { 12 } else { 14 };
        let bt = 4usize;
        let w = Mem::new(t.bytes)?; w.write(0, model.data(t))?;
        let x = Mem::new(bt * cols * 4)?; x.write(0, &vec![0.01f32; bt * cols])?;
        let y = Mem::new(bt * rows * 4)?;
        eprintln!("packed smoke {} fmt={fmt} cols={cols} rows={rows}", t.name); let _ = std::io::stderr().flush();
        k.launch((rows.div_ceil(4) * bt.div_ceil(4)) as u32, 128, &[P(w.ptr), P(x.ptr), P(y.ptr), I(cols as i32), I(rows as i32), I(bt as i32), I(fmt), I(0)])?;
        gpu.sync()?;
    }
    eprintln!("packed real shapes smoke PASS");
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device and the installed Gufo draft"]
fn packed_q4k_q6k_gemv_matches_cpu_reference() -> Res<()> {
    let path = std::env::var("ADA_DFLASH_TEST_GGUF").expect("set ADA_DFLASH_TEST_GGUF to the test draft GGUF");
    if !std::path::Path::new(&path).exists() {
        eprintln!("skipped: {path} missing");
        return Ok(());
    }
    fn half(bits: u16) -> f32 {
        let s = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let e = ((bits >> 10) & 0x1f) as i32;
        let m = (bits & 0x3ff) as f32 / 1024.0;
        match e {
            0 => s * m * 2f32.powi(-14),
            31 => if m == 0.0 { s * f32::INFINITY } else { f32::NAN },
            _ => s * (1.0 + m) * 2f32.powi(e - 15),
        }
    }
    fn h2(b: &[u8]) -> f32 { half(u16::from_le_bytes([b[0], b[1]])) }
    fn ref_q4k(b: &[u8], out: &mut [f32]) {
        let (d, dmin, q, qs) = (h2(&b[0..2]), h2(&b[2..4]), &b[4..16], &b[16..144]);
        for sub in 0..8 {
            let (sc, mn) = if sub < 4 { ((q[sub] & 63) as f32, (q[sub + 4] & 63) as f32) } else {
                ((((q[sub + 4] & 0xF) | ((q[sub - 4] >> 6) << 4)) as f32), (((q[sub + 4] >> 4) | ((q[sub] >> 6) << 4)) as f32))
            };
            for j in 0..32 {
                let wi = sub * 32 + j;
                let (pair, idx) = (wi / 64, wi % 64);
                let by = qs[pair * 32 + (idx % 32)];
                let qv = if idx < 32 { by & 0xF } else { by >> 4 };
                out[wi] = d * sc * qv as f32 - dmin * mn;
            }
        }
    }
    fn ref_q6k(b: &[u8], out: &mut [f32]) {
        let d = h2(&b[208..210]);
        let (ql, qh, sc) = (&b[0..128], &b[128..192], &b[192..208]);
        for wi in 0..256 {
            let (half, h) = (wi / 128, wi % 128);
            let (l, q) = (h % 32, h / 32);
            let qlid = half * 64 + if q % 2 == 1 { l + 32 } else { l };
            let by = ql[qlid];
            let nib = if q >= 2 { by >> 4 } else { by & 0xF };
            let hi = (qh[half * 32 + l] >> (2 * q)) & 3;
            let val = (nib | (hi << 4)) as i32 - 32;
            let scale = sc[half * 8 + q * 2 + l / 16] as i8 as f32;
            out[wi] = d * scale * val as f32;
        }
    }
    let model = Model::open(&path)?;
    let gpu = Gpu::new()?;
    let k = gpu.kernel("df_gemv_packed")?;
    let b = 5usize;
    let mut max_rel = 0f32;
    for (want, fmt, bs, rf) in [(crate::quant::Kind::Q4K, 12i32, 144usize, ref_q4k as fn(&[u8], &mut [f32])), (crate::quant::Kind::Q6K, 14, 210, ref_q6k)] {
        let t = model.tensors.values().find(|t| t.kind == want && t.shape.len() == 2).ok_or("draft lacks format")?;
        let raw0 = &model.data(t)[..bs];
        let mut w = vec![0f32; 256];
        rf(raw0, &mut w);
        let raw: Vec<u8> = (0..5).flat_map(|_| raw0.iter().copied()).collect();
        let wm = Mem::new(raw.len())?;
        wm.write(0, &raw)?;
        let x: Vec<f32> = (0..b * 256).map(|i| ((i * 13 % 101) as f32 - 50.0) / 50.0).collect();
        let xm = Mem::new(x.len() * 4)?;
        xm.write(0, &x)?;
        let ym = Mem::new(b * 5 * 4)?;
        k.launch(5usize.div_ceil(4) as u32 * b.div_ceil(4) as u32, 128, &[
            P(wm.ptr), P(xm.ptr), P(ym.ptr), I(256), I(5), I(b as i32), I(fmt), I(0),
        ])?;
        let mut y = vec![0f32; b * 5];
        ym.read(&mut y)?;
        let mut worst = 0f32;
        for ti in 0..b {
            for r in 0..5 {
                let want: f32 = (0..256).map(|c| w[c] * x[ti * 256 + c]).sum();
                let diff = (y[ti * 5 + r] - want).abs();
                let rel = diff / want.abs().max(1e-3);
                if rel > worst { worst = rel; }
                assert!(diff <= 2e-3 * want.abs().max(1.0), "format {fmt} row {r} token {ti}: {} vs {want}", y[ti * 5 + r]);
            }
        }
        max_rel = max_rel.max(worst);
        eprintln!("packed fmt {fmt} tensor {} rows-tail5 tokens-tail5 worst_rel {worst:.6}", t.name);
    }
    eprintln!("packed Q4_K/Q6_K reference check PASS max_rel {max_rel:.6}");
    Ok(())
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn tiled_top16_matches_stable_full_sort() -> Res<()> {
    let gpu = Gpu::new()?;
    let top = gpu.kernel("df_top")?;
    for vocab in [16usize, 1025, 248320] {
        let mut scores = vec![0f32; 4 * vocab];
        for j in 0..vocab {
            scores[vocab + j] = ((j * 71) % 997) as f32;
            scores[2 * vocab + j] = -(j as f32);
            scores[3 * vocab + j] = 0.;
        }
        scores[2 * vocab - 1] = 10000.;
        let input = Mem::new(scores.len() * 4)?;
        input.write(0, &scores)?;
        let a = Mem::new(3 * vocab.div_ceil(1024) * 16 * 4)?;
        let b = Mem::new(a.bytes)?;
        let mut width = vocab;
        let mut src = 0;
        let mut dst = &a;
        loop {
            let tiles = width.div_ceil(1024);
            top.launch_2d(
                tiles as u32,
                3,
                256,
                &[
                    P(input.ptr),
                    P(src),
                    P(dst.ptr),
                    I(width as i32),
                    I(vocab as i32),
                ],
            )?;
            if tiles == 1 {
                break;
            }
            width = tiles * 16;
            src = dst.ptr;
            dst = if src == a.ptr { &b } else { &a };
        }
        let mut ids = [0i32; 48];
        dst.read(&mut ids)?;
        for r in 0..3 {
            let mut order: Vec<_> = (0..vocab as i32).collect();
            let row = &scores[(r + 1) * vocab..];
            order.sort_by(|&i, &j| row[j as usize].total_cmp(&row[i as usize]));
            assert_eq!(ids[r * 16..r * 16 + 16], order[..16]);
        }
    }
    Ok(())
}
