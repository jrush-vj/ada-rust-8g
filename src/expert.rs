//! The routed experts of one layer on the GPU: load, run, verify against ggml, and time.

use crate::cuda::{Arg, Gpu, Kernel, Mem, Res};
use crate::gguf::{Model, Tensor};
use crate::quant::{self, Kind};
use std::time::Instant;

pub const EXPERTS: usize = 8;

fn kernel_suffix(kind: Kind) -> Res<&'static str> {
    Ok(match kind {
        Kind::Iq2Xxs => "iq2_xxs",
        Kind::Iq2Xs => "iq2_xs",
        Kind::Iq3Xxs => "iq3_xxs",
        Kind::Iq3S => "iq3_s",
        Kind::Iq2S => "iq2_s",
        Kind::Iq1M => "iq1_m",
        Kind::Iq4Xs => "iq4_xs",
        Kind::Q4K => "q4_k",
        Kind::Q5K => "q5_k",
        Kind::Q6K => "q6_k",
        _ => return Err(format!("no GPU decoder for {kind:?} experts yet").into()),
    })
}

thread_local! {
    /// Blocks per launch of the packed kernels (ADA_BLOCKS overrides, for tuning).
    static BLOCKS: std::cell::Cell<usize> = std::cell::Cell::new(
        std::env::var("ADA_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(768));
}

fn row_bytes(t: &Tensor) -> usize {
    let (values, bytes) = t.kind.block();
    t.shape[0] / values * bytes
}

/// One of gate / up / down: the 8 routed experts' slices, resident in VRAM.
struct Matrix {
    mem: Mem,
    table: Mem,
    /// Present for the engine's own layout: per-expert pointers to the block scales.
    scales: Option<(Mem, Mem)>,
    cols: usize,
    rows: usize,
    row_bytes: usize,
    native: bool,
    run: Kernel,
}

impl Matrix {
    fn load(gpu: &Gpu, model: &Model, name: &str, ids: &[usize; EXPERTS], prefix: &str, packed: bool) -> Res<Matrix> {
        let t = model.tensor(name)?;
        let (cols, rows) = (t.shape[0], t.shape[1]);
        let native = matches!(t.kind, Kind::Iq4Xs | Kind::Q4K | Kind::Q5K | Kind::Q6K);
        let rb = row_bytes(t);
        let slice = rb * rows;
        let data = model.data(t);
        let packed = packed && crate::pack::block_bytes(t.kind.id()).is_some();
        let table = Mem::new(8 * EXPERTS)?;
        let mut pointers = [0u64; EXPERTS];
        let (mem, scales, kernel) = if packed {
            let (mut words, mut scales) = (Vec::new(), Vec::new());
            for &e in ids {
                crate::pack::pack(t.kind.id(), &data[e * slice..(e + 1) * slice], &mut words, &mut scales);
            }
            let mem = Mem::new(words.len() * 4)?;
            mem.write(0, &words)?;
            let sm = Mem::new(scales.len() * 4)?;
            sm.write(0, &scales)?;
            let st = Mem::new(8 * EXPERTS)?;
            let mut sp = [0u64; EXPERTS];
            for i in 0..EXPERTS {
                pointers[i] = mem.ptr + (i * words.len() / EXPERTS * 4) as u64;
                sp[i] = sm.ptr + (i * scales.len() / EXPERTS * 4) as u64;
            }
            st.write(0, &sp)?;
            (mem, Some((sm, st)), format!("{prefix}_ada_{}", kernel_suffix(t.kind)?))
        } else {
            let mem = Mem::new(slice * EXPERTS)?;
            for (i, &e) in ids.iter().enumerate() {
                mem.write(i * slice, &data[e * slice..(e + 1) * slice])?;
                pointers[i] = mem.ptr + (i * slice) as u64;
            }
            // ADA_RAW2: the engine's own kernels for the file's blocks (kernels/raw.cuh) instead of ggml's decoders
            let raw = if native { "ada_" } else if std::env::var_os("ADA_RAW2").is_some() { "raw_" } else { "" };
            (mem, None, format!("{prefix}_{raw}{}", kernel_suffix(t.kind)?))
        };
        table.write(0, &pointers)?;
        let run = gpu.kernel(&kernel)?;
        Ok(Matrix { native, mem, table, scales, cols, rows, row_bytes: rb, run })
    }

    fn bytes(&self) -> usize {
        self.mem.bytes + self.scales.as_ref().map_or(0, |(s, _)| s.bytes)
    }

    /// Launches over `blocks` blocks with the matrix's arguments followed by `rest`.
    fn launch(&self, blocks: usize, threads: u32, rest: &[Arg]) -> Res<()> {
        let mut args = vec![Arg::Ptr(self.table.ptr)];
        if self.native {
            // The native layout embeds all subscales, the second table is unused.
            args.push(Arg::Ptr(self.table.ptr));
        } else if let Some((_, st)) = &self.scales {
            args.push(Arg::Ptr(st.ptr));
        }
        args.extend_from_slice(rest);
        args.extend_from_slice(&[Arg::I32(self.cols as i32), Arg::I32(self.rows as i32)]);
        if !self.native && self.scales.is_none() {
            args.push(Arg::Size(self.row_bytes));
        }
        // The engine's own kernels keep their blocks alive and walk the rows, so the grid is the GPU's size, not the
        // matrix's.
        let blocks = if self.scales.is_some() { blocks.min(BLOCKS.with(|b| b.get())) } else { blocks };
        self.run.launch(blocks as u32, threads, &args)
    }
}

pub struct Layer {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    g: Mem,
    u: Mem,
    h: Mem,
    silu: Kernel,
}

impl Layer {
    pub fn load(gpu: &Gpu, model: &Model, layer: usize, ids: &[usize; EXPERTS], packed: bool) -> Res<Layer> {
        let name = |m: &str| format!("blk.{layer}.ffn_{m}_exps.weight");
        let gate = Matrix::load(gpu, model, &name("gate"), ids, "in", packed)?;
        let up = Matrix::load(gpu, model, &name("up"), ids, "in", packed)?;
        let down = Matrix::load(gpu, model, &name("down"), ids, "down", packed)?;
        let n = EXPERTS * gate.rows * 4;
        Ok(Layer { gate, up, down, g: Mem::new(n)?, u: Mem::new(n)?, h: Mem::new(n)?, silu: gpu.kernel("silu_mul")? })
    }

    pub fn bytes(&self) -> usize {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }

    /// out = sum_e score[e] * Wdown_e (silu(Wgate_e x) * Wup_e x), queued on the GPU.
    pub fn run(&self, x: &Mem, score: &Mem, out: &Mem) -> Res<()> {
        const WARPS: usize = 8;
        let threads = (WARPS * 32) as u32;
        for (m, dst) in [(&self.gate, &self.g), (&self.up, &self.u)] {
            m.launch((EXPERTS * m.rows).div_ceil(WARPS), threads, &[Arg::Ptr(x.ptr), Arg::Ptr(dst.ptr)])?;
        }
        let n = EXPERTS * self.gate.rows;
        self.silu.launch(n.div_ceil(256) as u32, 256, &[Arg::Ptr(self.g.ptr), Arg::Ptr(self.u.ptr), Arg::Ptr(self.h.ptr), Arg::I32(n as i32)])?;
        let d = &self.down;
        if d.native || d.scales.is_some() {
            d.launch(d.rows.div_ceil(WARPS), threads, &[Arg::Ptr(self.h.ptr), Arg::Ptr(0), Arg::Ptr(score.ptr), Arg::Ptr(out.ptr)])
        } else {
            d.launch(d.rows.div_ceil(WARPS), threads, &[Arg::Ptr(self.h.ptr), Arg::Ptr(score.ptr), Arg::Ptr(out.ptr)])
        }
    }
}

/// Each kernel of one layer on its own, so a slow one cannot hide behind the others.
pub fn profile(gpu: &Gpu, model: &Model, layer: usize, packed: bool) -> Res<()> {
    const WARPS: usize = 8;
    let l = Layer::load(gpu, model, layer, &pick_experts(layer), packed)?;
    let (x, s, o) = (Mem::new(2048 * 4)?, Mem::new(EXPERTS * 4)?, Mem::new(2048 * 4)?);
    x.write(0, &noise(7, 2048))?;
    s.write(0, &[0.125f32; EXPERTS])?;
    let time = |label: &str, f: &dyn Fn() -> Res<()>| -> Res<()> {
        // Warm the GPU's clocks first, then keep the best of five: short bursts otherwise measure the ramp.
        let warm = Instant::now();
        while warm.elapsed().as_millis() < 300 {
            f()?;
            gpu.sync()?;
        }
        let mut best = f64::MAX;
        for _ in 0..5 {
            let start = Instant::now();
            for _ in 0..300 {
                f()?;
            }
            gpu.sync()?;
            best = best.min(start.elapsed().as_secs_f64() / 300.0);
        }
        println!("  {label:5} {:7.1} us", best * 1e6);
        Ok(())
    };
    time("gate", &|| l.gate.launch((EXPERTS * l.gate.rows).div_ceil(WARPS), 256, &[Arg::Ptr(x.ptr), Arg::Ptr(l.g.ptr)]))?;
    time("down", &|| if l.down.native || l.down.scales.is_some() { l.down.launch(l.down.rows.div_ceil(WARPS), 256, &[Arg::Ptr(l.h.ptr), Arg::Ptr(0), Arg::Ptr(s.ptr), Arg::Ptr(o.ptr)]) } else { l.down.launch(l.down.rows.div_ceil(WARPS), 256, &[Arg::Ptr(l.h.ptr), Arg::Ptr(s.ptr), Arg::Ptr(o.ptr)]) })?;
    println!("  (8.4M multiply-adds each; layer {layer})");
    Ok(())
}

/// Deterministic test input in [-1, 1).
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

pub fn pick_experts(layer: usize) -> [usize; EXPERTS] {
    std::array::from_fn(|i| (layer * 31 + i * 29 + 5) % 256)
}

/// Dense f32 rows of one expert (the Rust decoders are checked against ggml by `ada check-quant`).
fn reference_rows(model: &Model, name: &str, expert: usize) -> Res<(Vec<f32>, usize)> {
    let t = model.tensor(name)?;
    let (cols, rows) = (t.shape[0], t.shape[1]);
    let slice = row_bytes(t) * rows;
    let src = &model.data(t)[expert * slice..(expert + 1) * slice];
    let mut out = vec![0f32; cols * rows];
    quant::decode(t.kind, src, &mut out);
    Ok((out, cols))
}

fn dots(m: &[f32], cols: usize, x: &[f32]) -> Vec<f64> {
    m.chunks_exact(cols).map(|row| row.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum()).collect()
}

fn reference(model: &Model, layer: usize, ids: &[usize; EXPERTS], x: &[f32], score: &[f32]) -> Res<Vec<f64>> {
    let name = |m: &str| format!("blk.{layer}.ffn_{m}_exps.weight");
    let mut out = vec![0f64; x.len()];
    for (i, &e) in ids.iter().enumerate() {
        let (w, cols) = reference_rows(model, &name("gate"), e)?;
        let g = dots(&w, cols, x);
        let (w, cols) = reference_rows(model, &name("up"), e)?;
        let u = dots(&w, cols, x);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| (g / (1.0 + (-g).exp()) * u) as f32).collect();
        let (w, cols) = reference_rows(model, &name("down"), e)?;
        for (o, v) in out.iter_mut().zip(dots(&w, cols, &h)) {
            *o += score[i] as f64 * v;
        }
    }
    Ok(out)
}

/// Compares every layer's GPU result with ggml's decoder. Returns the number of layers that failed.
pub fn verify(gpu: &Gpu, model: &Model, layers: usize, packed: bool) -> Res<usize> {
    let mut failed = 0;
    for layer in 0..layers {
        let ids = pick_experts(layer);
        let l = match Layer::load(gpu, model, layer, &ids, packed) {
            Ok(l) => l,
            Err(e) => {
                println!("layer {layer:2}: skipped ({e})");
                continue;
            }
        };
        let (x, score) = (noise(layer as u64 + 1, 2048), vec![0.125f32; EXPERTS]);
        let (mx, ms, mo) = (Mem::new(2048 * 4)?, Mem::new(EXPERTS * 4)?, Mem::new(2048 * 4)?);
        mx.write(0, &x)?;
        ms.write(0, &score)?;
        l.run(&mx, &ms, &mo)?;
        let mut got = vec![0f32; 2048];
        mo.read(&mut got)?;
        let want = reference(model, layer, &ids, &x, &score)?;
        let scale = want.iter().fold(0f64, |a, &v| a.max(v.abs()));
        let worst = got.iter().zip(&want).fold(0f64, |a, (&g, &w)| a.max((g as f64 - w).abs())) / scale;
        let ok = worst < 1e-4;
        failed += usize::from(!ok);
        println!("layer {layer:2}: max error {worst:.1e} of the output's range {}", if ok { "ok" } else { "FAIL" });
    }
    Ok(failed)
}

/// Time for the expert part of one decoded token: every layer's 8 experts, weights already in VRAM.
pub fn bench(gpu: &Gpu, model: &Model, layers: usize, tokens: usize, packed: bool) -> Res<()> {
    let loaded = (0..layers).filter_map(|i| Layer::load(gpu, model, i, &pick_experts(i), packed).ok()).collect::<Vec<_>>();
    let bytes: usize = loaded.iter().map(Layer::bytes).sum();
    let (x, s, o) = (Mem::new(2048 * 4)?, Mem::new(EXPERTS * 4)?, Mem::new(2048 * 4)?);
    x.write(0, &noise(7, 2048))?;
    s.write(0, &[0.125f32; EXPERTS])?;
    for l in &loaded {
        l.run(&x, &s, &o)?; // warm-up
    }
    gpu.sync()?;
    let start = Instant::now();
    for _ in 0..tokens {
        for l in &loaded {
            l.run(&x, &s, &o)?;
        }
        gpu.sync()?;
    }
    let per_token = start.elapsed().as_secs_f64() / tokens as f64;
    println!(
        "{} layers, {:.0} MB of expert weights per token: {:.2} ms per token, {:.0} GB/s of compressed weights",
        loaded.len(),
        bytes as f64 / 1e6,
        per_token * 1e3,
        bytes as f64 / per_token / 1e9
    );
    Ok(())
}
