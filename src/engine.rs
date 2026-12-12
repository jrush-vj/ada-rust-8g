//! Qwen4 (qwen4exp), one token at a time: per-layer embeddings, hyper-connections, gated DeltaNet and attention
//! layers, and the mixture of experts. The structure follows llama.cpp's qwen4exp graph.

use crate::cache::{Cache, WORDS_BYTES};
use crate::prefill::Batch;
use crate::cuda::{Arg, Gpu, Kernel, Mem, Pinned, Res, Ring};
use crate::gguf::{Model, Tensor};
use crate::quant::{self, Kind};
use crate::weights::Matrix;
use std::collections::HashMap;

pub(crate) const D: usize = 2048;
pub(crate) const HC: usize = 4;
pub(crate) const WIDE: usize = D * HC;
pub(crate) const EPS: f32 = 1e-6;
pub(crate) const ROPE_BASE: f32 = 1e7;
const ROPE_DIMS: i32 = 64;
pub(crate) const LAYERS: usize = 40;

/// One hyper-connection mixer: norm weight, down (+ inject) and up matrices.
pub(crate) struct Mixer {
    pub norm: Mem,
    pub down: Matrix,
    pub up: Matrix,
}

pub(crate) enum Mix {
    /// Gated DeltaNet with its convolution history and state.
    Delta { qkvz: Matrix, beta_alpha: Matrix, dt: Mem, a: Mem, conv: Mem, norm: Mem, out: Matrix, history: Mem, state: Mem },
    /// Full attention with its key/value cache.
    Attention { q: Matrix, k: Matrix, v: Matrix, q_norm: Mem, k_norm: Mem, out: Matrix, keys: Mem, values: Mem },
}

pub(crate) struct Ple {
    key: Matrix,
    value: Matrix,
    norm_key: Mem,
    norm_query: Mem,
    norm_conv: Mem,
    conv: Mem,
    /// The last 10 normalised gated values (the convolution has 4 taps, 3 tokens apart).
    history: Mem,
}

pub(crate) struct Layer {
    pub attn_mixer: Mixer,
    pub mix: Mix,
    pub ple: Option<Ple>,
    pub ffn_mixer: Mixer,
    pub router: Matrix,
    pub shared_pick: Matrix,
    pub shared_gate: Matrix,
    pub shared_up: Matrix,
    pub shared_down: Matrix,
    pub experts: [Tensor; 3],
    pub expert_run: [Kernel; 3],
    pub expert_run_block: [Kernel; 3],
    pub expert_grouped: [Kernel; 3],
}

/// Working vectors of the token in flight.
struct Scratch {
    /// The hc-wide residual stream.
    res: Mem,
    xn: Mem,
    lo: Mem,
    inject: Mem,
    gate: Mem,
    mixed: Mem,
    block: Mem,
    a: Mem,
    b: Mem,
    c: Mem,
    d: Mem,
    big: Mem,
    big2: Mem,
    logits8: Mem,
    experts_g: Mem,
    experts_u: Mem,
    experts_h: Mem,
    scores: Mem,
    tables: Mem,
    attn: Mem,
    logits: Mem,
}

pub struct Engine<'g> {
    pub(crate) gpu: &'g Gpu,
    pub model: &'g Model,
    pub(crate) layers: Vec<Layer>,
    pub(crate) batch: Option<Batch>,
    head: Mixer,
    output: Matrix,
    s: Scratch,
    ring: Ring,
    pinned: Pinned,
    k: HashMap<&'static str, Kernel>,
    pub cache: Cache,
    pub context: usize,
    pub vocab: usize,
    /// The experts the last expert half used.
    pub chosen: [usize; 8],
    /// Tokens already in the state.
    pub tokens: Vec<u32>,
    eos: u32,
    ple_hash: PleHash,
}

struct PleHash {
    multipliers: Vec<u64>,
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    ngram: usize,
    heads_per_gram: usize,
    eos: u32,
}

impl PleHash {
    /// The rows of the per-layer embedding table this token reads, from itself and the tokens before it.
    fn rows(&self, history: &[u32]) -> Vec<usize> {
        let n = history.len();
        let mut window = vec![history[n - 1] as u64];
        let mut cut = false;
        for s in 1..self.ngram {
            let t = if cut { None } else { (n > s).then(|| history[n - 1 - s]) };
            cut |= t.is_none_or(|t| t == self.eos);
            window.push(if cut { self.eos as u64 } else { t.unwrap_or(self.eos) as u64 });
        }
        let mut rows = Vec::new();
        for gram in 2..=self.ngram {
            let mixed = (0..gram).fold(0u64, |m, j| m ^ window[j].wrapping_mul(self.multipliers[j]));
            for g in 0..self.heads_per_gram {
                let h = (gram - 2) * self.heads_per_gram + g;
                rows.push((mixed % self.sizes[h] + self.offsets[h]) as usize);
            }
        }
        rows
    }
}

fn vector(model: &Model, name: &str) -> Res<Mem> {
    let t = model.tensor(name)?;
    let mut v = vec![0f32; t.elements()];
    quant::decode(t.kind, model.data(t), &mut v);
    let m = Mem::new(v.len() * 4)?;
    m.write(0, &v)?;
    Ok(m)
}

fn zeroed(floats: usize) -> Res<Mem> {
    let m = Mem::new(floats * 4)?;
    m.clear()?;
    Ok(m)
}

fn suffix(kind: Kind) -> Res<&'static str> {
    Ok(match kind {
        Kind::Iq2Xxs => "iq2_xxs",
        Kind::Iq2Xs => "iq2_xs",
        Kind::Iq3Xxs => "iq3_xxs",
        Kind::Iq3S => "iq3_s",
        Kind::Iq2S => "iq2_s",
        Kind::Iq1M => "iq1_m",
        _ => return Err(format!("no GPU decoder for {kind:?} experts").into()),
    })
}

const KERNELS: [&str; 34] = [
    "dequant", "hc_lo_b", "hc_mixed_b", "hc_combine_b", "add_gated_b", "gate_mul_b", "copy_rows", "delta_gates_b", "conv_b", "l2norm_b", "delta_step_b", "rope_b", "attn_scores_b", "attn_softmax_b", "attn_apply_b",
    "rms_w", "l2norm", "hc_lo", "hc_mixed", "hc_combine", "add_gated", "gate_mul", "conv4", "delta_gates", "delta_step",
    "rope", "attn_scores", "attn_softmax", "attn_apply", "copy_f32", "split_gate", "ple_gate", "add2", "sum8",
];

impl<'g> Engine<'g> {
    pub fn load(gpu: &'g Gpu, model: &'g Model, context: usize, expert_cache: usize) -> Res<Engine<'g>> {
        let arch = model.str("general.architecture")?;
        if arch != "qwen4exp" {
            return Err(format!("this engine runs qwen4exp models, not {arch}").into());
        }
        let matrix = |name: &str| -> Res<Matrix> { Matrix::load(gpu, model, model.tensor(name)?) };
        let mixer = |prefix: &str, down: &str| -> Res<Mixer> {
            Ok(Mixer { norm: vector(model, &format!("{prefix}_norm.weight"))?, down: matrix(&format!("{prefix}_{down}.weight"))?, up: matrix(&format!("{prefix}_up.weight"))? })
        };
        let mut layers = Vec::new();
        for il in 0..LAYERS {
            let n = |m: &str| format!("blk.{il}.{m}");
            let mix = if il % 4 == 3 {
                Mix::Attention {
                    q: matrix(&n("attn_q.weight"))?,
                    k: matrix(&n("attn_k.weight"))?,
                    v: matrix(&n("attn_v.weight"))?,
                    q_norm: vector(model, &n("attn_q_norm.weight"))?,
                    k_norm: vector(model, &n("attn_k_norm.weight"))?,
                    out: matrix(&n("attn_output.weight"))?,
                    keys: zeroed(context * 2 * 256)?,
                    values: zeroed(context * 2 * 256)?,
                }
            } else {
                Mix::Delta {
                    qkvz: matrix(&n("attn_qkv_gate.weight"))?,
                    beta_alpha: matrix(&n("ssm_beta_alpha.weight"))?,
                    dt: vector(model, &n("ssm_dt.bias"))?,
                    a: vector(model, &n("ssm_a"))?,
                    conv: vector(model, &n("ssm_conv1d.weight"))?,
                    norm: vector(model, &n("ssm_norm.weight"))?,
                    out: matrix(&n("ssm_out.weight"))?,
                    history: zeroed(4 * 8192)?,
                    state: zeroed(32 * 128 * 128)?,
                }
            };
            let ple = if model.tensors.contains_key(&n("ple_key.weight")) {
                Some(Ple {
                    key: matrix(&n("ple_key.weight"))?,
                    value: matrix(&n("ple_value.weight"))?,
                    norm_key: vector(model, &n("ple_norm_key.weight"))?,
                    norm_query: vector(model, &n("ple_norm_query.weight"))?,
                    norm_conv: vector(model, &n("ple_norm_conv.weight"))?,
                    conv: vector(model, &n("ple_conv1d.weight"))?,
                    history: zeroed(10 * WIDE)?,
                })
            } else {
                None
            };
            let experts = ["gate", "up", "down"].map(|m| model.tensor(&n(&format!("ffn_{m}_exps.weight"))).cloned());
            let [g, u, d] = experts;
            let experts = [g?, u?, d?];
            let expert_run = [
                gpu.kernel(&format!("in_ada_{}", suffix(experts[0].kind)?))?,
                gpu.kernel(&format!("in_ada_{}", suffix(experts[1].kind)?))?,
                gpu.kernel(&format!("down_ada_{}", suffix(experts[2].kind)?))?,
            ];
            layers.push(Layer {
                attn_mixer: mixer(&n("hc_attn"), "down_inject")?,
                mix,
                ple,
                ffn_mixer: mixer(&n("hc_ffn"), "down_inject")?,
                router: matrix(&n("ffn_gate_inp.weight"))?,
                shared_pick: matrix(&n("ffn_gate_inp_shexp.weight"))?,
                shared_gate: matrix(&n("ffn_gate_shexp.weight"))?,
                shared_up: matrix(&n("ffn_up_shexp.weight"))?,
                shared_down: matrix(&n("ffn_down_shexp.weight"))?,
                expert_grouped: [
                    gpu.kernel(&format!("grp_{}", suffix(experts[0].kind)?))?,
                    gpu.kernel(&format!("grp_{}", suffix(experts[1].kind)?))?,
                    gpu.kernel(&format!("grp_{}", suffix(experts[2].kind)?))?,
                ],
                expert_run_block: [
                    gpu.kernel(&format!("inb_ada_{}", suffix(experts[0].kind)?))?,
                    gpu.kernel(&format!("inb_ada_{}", suffix(experts[1].kind)?))?,
                    gpu.kernel(&format!("downb_ada_{}", suffix(experts[2].kind)?))?,
                ],
                experts,
                expert_run,
            });
        }
        let head = mixer("output_hc", "down")?;
        let output = matrix("output.weight")?;
        let vocab = output.rows;
        let f = |floats: usize| zeroed(floats);
        let s = Scratch {
            res: f(WIDE)?,
            xn: f(WIDE)?,
            lo: f(512)?,
            inject: f(8)?,
            gate: f(WIDE)?,
            mixed: f(D)?,
            block: f(D)?,
            a: f(D)?,
            b: f(D)?,
            c: f(D)?,
            d: f(64)?,
            big: f(12288)?,
            big2: f(8192)?,
            logits8: f(256)?,
            experts_g: f(8 * 512)?,
            experts_u: f(8 * 512)?,
            experts_h: f(8 * 512)?,
            scores: f(8)?,
            tables: Mem::new(6 * 64)?,
            attn: f(16 * context)?,
            logits: f(vocab)?,
        };
        let mut k = HashMap::new();
        for name in KERNELS.into_iter().chain(["silu_mul"]) {
            k.insert(name, gpu.kernel(name)?);
        }
        let eos = model.int("tokenizer.ggml.eos_token_id")? as u32;
        let list = |key: &str| -> Res<Vec<u64>> { Ok(model.ints(key)?.into_iter().map(|v| v as u64).collect()) };
        let ple_hash = PleHash {
            multipliers: list("qwen4exp.ple.layer_multipliers")?,
            sizes: list("qwen4exp.ple.head_vocab_sizes")?,
            offsets: list("qwen4exp.ple.head_offsets")?,
            ngram: model.int("qwen4exp.ple.ngram_size")? as usize,
            heads_per_gram: model.int("qwen4exp.ple.heads_per_ngram")? as usize,
            eos: model.int("qwen4exp.ple.eos_token_id")? as u32,
        };
        let batch = Some(Batch::new(context)?);
        // The expert cache takes what VRAM is left, less a margin, unless a size was asked for.
        let free = gpu.free_memory()?;
        let cache = Cache::new(gpu, if expert_cache == 0 { free.saturating_sub(350 << 20) } else { expert_cache })?;
        for l in &layers {
            l.experts.iter().for_each(|t| model.prefetch(t));
        }
        gpu.sync()?;
        Ok(Engine { gpu, model, layers, batch, head, output, s, ring: Ring::new(1 << 16)?, pinned: Pinned::new(1 << 12)?, k, cache, context, vocab, tokens: Vec::new(), chosen: [0; 8], eos, ple_hash })
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// Forgets the conversation.
    pub fn reset(&mut self) -> Res<()> {
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { history, state, .. } => {
                    history.clear()?;
                    state.clear()?;
                }
                // The attention cache is only read below the current position.
                Mix::Attention { .. } => {}
            }
            if let Some(p) = &l.ple {
                p.history.clear()?;
            }
        }
        self.tokens.clear();
        Ok(())
    }

    pub(crate) fn mark(&self, section: &'static str) -> Res<()> {
        if crate::profile::on() {
            self.gpu.sync()?;
            crate::profile::mark(section);
        }
        Ok(())
    }

    pub(crate) fn run(&self, name: &str, blocks: usize, threads: u32, args: &[Arg]) -> Res<()> {
        self.k[name].launch(blocks as u32, threads, args)
    }

    /// An element-wise kernel over `n` items.
    pub(crate) fn each(&self, name: &str, n: usize, args: &[Arg]) -> Res<()> {
        self.run(name, n.div_ceil(256), 256, args)
    }

    pub(crate) fn norm(&self, x: u64, w: u64, out: u64, n: usize, group: usize, wlen: usize) -> Res<()> {
        self.run("rms_w", n / group, group.min(256) as u32, &[Arg::Ptr(x), Arg::Ptr(w), Arg::Ptr(out), Arg::I32(group as i32), Arg::I32(wlen as i32), Arg::F32(EPS)])
    }

    /// res (hc-wide) -> mixed (one stream) and the scatter weights in `inject`.
    fn mix(&self, m: &Mixer) -> Res<()> {
        let s = &self.s;
        self.norm(s.res.ptr, m.norm.ptr, s.xn.ptr, WIDE, D, WIDE)?;
        m.down.mul(s.xn.ptr, s.lo.ptr)?;
        self.run("hc_lo", 1, 288, &[Arg::Ptr(s.lo.ptr), Arg::I32(256), Arg::I32(HC as i32), Arg::Ptr(s.inject.ptr)])?;
        m.up.mul(s.lo.ptr, s.gate.ptr)?;
        self.each("hc_mixed", D, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(s.gate.ptr), Arg::Ptr(s.mixed.ptr), Arg::I32(D as i32), Arg::I32(HC as i32)])
    }

    fn combine(&self) -> Res<()> {
        let s = &self.s;
        self.each("hc_combine", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(s.inject.ptr), Arg::I32(D as i32), Arg::I32(HC as i32)])
    }

    /// Starts a token: the residual becomes four copies of its embedding.
    pub fn embed(&mut self, token: u32) -> Res<()> {
        let t = self.model.tensor("token_embd.weight")?;
        let (_, bytes) = t.kind.block();
        let row = D / t.kind.block().0 * bytes;
        let at = token as usize * row;
        let mut e = vec![0f32; D];
        quant::decode(t.kind, self.model.data(t).get(at..at + row).ok_or("token out of range")?, &mut e);
        for stream in 0..HC {
            self.s.res.write(stream * D * 4, &e)?;
        }
        self.tokens.push(token);
        Ok(())
    }

    pub fn set_residual(&self, v: &[f32]) -> Res<()> {
        self.s.res.write(0, v)
    }

    pub(crate) fn per_layer_embedding(&self, p: &Ple) -> Res<()> {
        let table = self.model.tensor("per_layer_token_embd.weight")?;
        let (values, bytes) = table.kind.block();
        let (dim, row) = (table.shape[0], table.shape[0] / values * bytes);
        let rows = self.ple_hash.rows(&self.tokens);
        let mut emb = vec![0f32; rows.len() * dim];
        for (out, &r) in emb.chunks_exact_mut(dim).zip(&rows) {
            quant::decode(table.kind, &self.model.data(table)[r * row..(r + 1) * row], out);
        }
        let s = &self.s;
        s.a.write(0, &emb)?;
        p.key.mul(s.a.ptr, s.big2.ptr)?;
        p.value.mul(s.a.ptr, s.b.ptr)?;
        self.norm(s.big2.ptr, p.norm_key.ptr, s.xn.ptr, WIDE, D, WIDE)?;
        self.norm(s.res.ptr, p.norm_query.ptr, s.gate.ptr, WIDE, D, WIDE)?;
        self.run("ple_gate", HC, 256, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(s.gate.ptr), Arg::Ptr(s.b.ptr), Arg::Ptr(s.big.ptr), Arg::I32(D as i32)])?;
        let pos = self.tokens.len() - 1;
        let slot = |back: usize| p.history.ptr + (((pos + 10 - back) % 10) * WIDE * 4) as u64;
        self.norm(s.big.ptr, p.norm_conv.ptr, slot(0), WIDE, D, WIDE)?;
        self.each("conv4", WIDE, &[Arg::Ptr(slot(9)), Arg::Ptr(slot(6)), Arg::Ptr(slot(3)), Arg::Ptr(slot(0)), Arg::Ptr(p.conv.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(WIDE as i32)])?;
        self.each("add2", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.big.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(WIDE as i32)])
    }

    /// The layer's DeltaNet or attention: mixed -> block.
    fn sequence_mix(&self, l: &Layer) -> Res<()> {
        let s = &self.s;
        let pos = self.tokens.len() - 1;
        let at = |m: &Mem, floats: usize| m.ptr + (floats * 4) as u64;
        match &l.mix {
            Mix::Delta { qkvz, beta_alpha, dt, a, conv, norm, out, history, state } => {
                qkvz.mul(s.mixed.ptr, s.big.ptr)?;
                beta_alpha.mul(s.mixed.ptr, s.c.ptr)?;
                self.run("delta_gates", 1, 32, &[Arg::Ptr(s.c.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(a.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(at(&s.d, 32)), Arg::I32(32)])?;
                let slot = |back: usize| at(history, ((pos + 4 - back) % 4) * 8192);
                self.each("copy_f32", 8192, &[Arg::Ptr(s.big.ptr), Arg::Ptr(slot(0)), Arg::I32(8192)])?;
                self.each("conv4", 8192, &[Arg::Ptr(slot(3)), Arg::Ptr(slot(2)), Arg::Ptr(slot(1)), Arg::Ptr(slot(0)), Arg::Ptr(conv.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(8192)])?;
                // q (16 heads) then k (16 heads), 128 values each
                self.run("l2norm", 4, 256, &[Arg::Ptr(s.big2.ptr), Arg::I32(128), Arg::I32(32), Arg::F32(EPS)])?;
                self.run(
                    "delta_step",
                    512,
                    256,
                    &[Arg::Ptr(state.ptr), Arg::Ptr(s.big2.ptr), Arg::Ptr(at(&s.big2, 2048)), Arg::Ptr(at(&s.big2, 4096)), Arg::Ptr(s.d.ptr), Arg::Ptr(at(&s.d, 32)), Arg::Ptr(s.xn.ptr), Arg::I32(32), Arg::I32(16)],
                )?;
                self.norm(s.xn.ptr, norm.ptr, s.gate.ptr, 4096, 128, 128)?;
                self.each("gate_mul", 4096, &[Arg::Ptr(s.gate.ptr), Arg::Ptr(at(&s.big, 8192)), Arg::I32(4096)])?;
                out.mul(s.gate.ptr, s.block.ptr)
            }
            Mix::Attention { q, k, v, q_norm, k_norm, out, keys, values } => {
                if pos >= self.context {
                    return Err("the context is full".into());
                }
                q.mul(s.mixed.ptr, s.big.ptr)?;
                self.each("split_gate", 4096, &[Arg::Ptr(s.big.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(16), Arg::I32(256)])?;
                self.norm(s.big.ptr, q_norm.ptr, s.xn.ptr, 8192, 256, 256)?;
                k.mul(s.mixed.ptr, s.a.ptr)?;
                let key_at = at(keys, pos * 512);
                self.norm(s.a.ptr, k_norm.ptr, s.b.ptr, 512, 256, 256)?;
                v.mul(s.mixed.ptr, at(values, pos * 512))?;
                self.each("rope", 16 * 32, &[Arg::Ptr(s.xn.ptr), Arg::I32(16), Arg::I32(512), Arg::I32(ROPE_DIMS), Arg::I32(pos as i32), Arg::F32(ROPE_BASE)])?;
                self.each("rope", 2 * 32, &[Arg::Ptr(s.b.ptr), Arg::I32(2), Arg::I32(256), Arg::I32(ROPE_DIMS), Arg::I32(pos as i32), Arg::F32(ROPE_BASE)])?;
                self.each("copy_f32", 512, &[Arg::Ptr(s.b.ptr), Arg::Ptr(key_at), Arg::I32(512)])?;
                let n = pos + 1;
                let cap = self.context as i32;
                self.run(
                    "attn_scores",
                    (16 * n).div_ceil(8).min(192),
                    256,
                    &[Arg::Ptr(s.xn.ptr), Arg::Ptr(keys.ptr), Arg::Ptr(s.attn.ptr), Arg::I32(16), Arg::I32(8), Arg::I32(256), Arg::I32(512), Arg::I32(n as i32), Arg::I32(cap)],
                )?;
                self.run("attn_softmax", 16, 256, &[Arg::Ptr(s.attn.ptr), Arg::I32(n as i32), Arg::I32(cap)])?;
                self.run(
                    "attn_apply",
                    (16 * 64usize).div_ceil(8),
                    256,
                    &[Arg::Ptr(s.attn.ptr), Arg::Ptr(values.ptr), Arg::Ptr(s.gate.ptr), Arg::I32(16), Arg::I32(8), Arg::I32(256), Arg::I32(n as i32), Arg::I32(cap)],
                )?;
                self.each("gate_mul", 4096, &[Arg::Ptr(s.gate.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(4096)])?;
                out.mul(s.gate.ptr, s.block.ptr)
            }
        }
    }

    /// The mixture of experts: mixed -> block. Waits for the router, because the CPU chooses the experts.
    fn experts(&mut self, il: usize) -> Res<()> {
        let l = &self.layers[il];
        let s = &self.s;
        l.router.mul(s.mixed.ptr, s.logits8.ptr)?;
        s.logits8.read_pinned(&mut self.pinned, 256 * 4)?;
        let mut logits = [0f32; 256];
        logits.copy_from_slice(self.pinned.floats(256));
        self.mark("router")?;
        let (ids, scores) = crate::moe::route(&logits);
        self.chosen = ids;
        let mut tables = [0u64; 48];
        self.cache.begin();
        let slots = self.cache.get_layer(self.gpu, self.model, il, [&l.experts[0], &l.experts[1], &l.experts[2]], &ids)?;
        for (m, row) in slots.iter().enumerate() {
            for (i, &p) in row.iter().enumerate() {
                tables[m * 16 + i] = p;
                tables[m * 16 + 8 + i] = p + WORDS_BYTES as u64;
            }
        }
        self.mark("expert fetch")?;
        let s = &self.s;
        self.ring.send(self.gpu, s.tables.ptr, &tables)?;
        self.ring.send(self.gpu, s.scores.ptr, &scores)?;
        let table = |i: usize| Arg::Ptr(s.tables.ptr + (i * 64) as u64);
        for (m, out) in [(0usize, &s.experts_g), (1, &s.experts_u)] {
            l.expert_run[m].launch(512, 256, &[table(2 * m), table(2 * m + 1), Arg::Ptr(s.mixed.ptr), Arg::Ptr(out.ptr), Arg::I32(D as i32), Arg::I32(512)])?;
        }
        self.each("silu_mul", 8 * 512, &[Arg::Ptr(s.experts_g.ptr), Arg::Ptr(s.experts_u.ptr), Arg::Ptr(s.experts_h.ptr), Arg::I32(8 * 512)])?;
        l.expert_run[2].launch(256, 256, &[table(4), table(5), Arg::Ptr(s.experts_h.ptr), Arg::Ptr(s.scores.ptr), Arg::Ptr(s.a.ptr), Arg::I32(512), Arg::I32(D as i32)])?;
        self.mark("expert maths")?;
        let (l, s) = (&self.layers[il], &self.s);
        l.shared_gate.mul(s.mixed.ptr, s.b.ptr)?;
        l.shared_up.mul(s.mixed.ptr, s.c.ptr)?;
        self.each("silu_mul", 512, &[Arg::Ptr(s.b.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.b.ptr), Arg::I32(512)])?;
        l.shared_down.mul(s.b.ptr, s.c.ptr)?;
        l.shared_pick.mul(s.mixed.ptr, s.d.ptr)?;
        self.each("add_gated", D, &[Arg::Ptr(s.a.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.block.ptr), Arg::I32(D as i32)])
    }

    /// The first half of a layer: per-layer embedding, mixer, DeltaNet or attention.
    pub fn sequence_half(&mut self, il: usize) -> Res<()> {
        let l = &self.layers[il];
        self.mark("other")?;
        if let Some(p) = &l.ple {
            self.per_layer_embedding(p)?;
            self.mark("ple")?;
        }
        self.mix(&l.attn_mixer)?;
        self.mark("mixers")?;
        self.sequence_mix(l)?;
        self.mark(if il % 4 == 3 { "attention" } else { "deltanet" })?;
        self.combine()
    }

    /// The second half: mixer and experts.
    pub fn expert_half(&mut self, il: usize) -> Res<()> {
        self.mix(&self.layers[il].ffn_mixer)?;
        self.mark("mixers")?;
        self.experts(il)?;
        self.combine()
    }

    /// What the last half added, before the hyper-connection weights.
    pub fn block(&self, out: &mut [f32]) -> Res<()> {
        self.s.block.read(out)
    }

    /// Runs layer `il` on the residual. `ffn` can be false for the last layer of a prompt token that needs no output.
    pub fn layer(&mut self, il: usize, ffn: bool) -> Res<()> {
        self.sequence_half(il)?;
        if ffn {
            self.expert_half(il)?;
        }
        Ok(())
    }

    /// The final mixer and output matrix: scores for the next token.
    pub fn logits(&self, out: &mut [f32]) -> Res<()> {
        self.mark("other")?;
        self.mix(&self.head)?;
        self.output.mul(self.s.mixed.ptr, self.s.logits.ptr)?;
        self.s.logits.read(out)?;
        self.mark("output head")
    }

    /// The single-token residual buffer.
    pub(crate) fn residual_ptr(&self) -> u64 {
        self.s.res.ptr
    }

    /// Feeds one token; fills `out` with the next token's scores if given.
    pub fn step(&mut self, token: u32, out: Option<&mut [f32]>) -> Res<()> {
        self.embed(token)?;
        for il in 0..LAYERS {
            self.layer(il, il + 1 < LAYERS || out.is_some())?;
        }
        match out {
            Some(out) => self.logits(out),
            None => self.gpu.sync(),
        }
    }
}
