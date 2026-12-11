//! Prompt processing: a block of tokens goes through each layer together, so that every weight is read once per
//! block rather than once per token. Leaves the same state behind as feeding the tokens one at a time.

use crate::blas::Blas;
use crate::cache::WORDS_BYTES;
use crate::cuda::{Arg, Mem, Res};
use crate::engine::{Engine, Layer, Mix, Mixer, D, EPS, HC, LAYERS, ROPE_BASE, WIDE};
use crate::quant;
use crate::weights::Matrix;

/// Tokens per block. Bigger blocks share each fetched expert among more tokens; ADA_BLOCK overrides.
pub fn block_size() -> usize {
    static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| std::env::var("ADA_BLOCK").ok().and_then(|v| v.parse().ok()).map_or(512, |v: usize| v.clamp(4, 1024)))
}

/// Per-token working vectors, one block's worth of each.
pub struct Batch {
    blas: Blas,
    /// A decoded copy of the matrix being multiplied.
    weights: Mem,
    res: Mem,
    xn: Mem,
    lo: Mem,
    gate: Mem,
    mixed: Mem,
    block: Mem,
    wide: Mem,
    big: Mem,
    history: Mem,
    four: Mem,
    norm: Mem,
    gates: Mem,
    keys: Mem,
    attn: Mem,
    logits: Mem,
    g: Mem,
    u: Mem,
    h: Mem,
    moe: Mem,
    sg: Mem,
    su: Mem,
    sd: Mem,
    pick: Mem,
    scores: Mem,
    tables: Mem,
}

impl Batch {
    pub fn new(context: usize) -> Res<Batch> {
        let block = block_size();
        let f = |per_token: usize| Mem::new(block * per_token * 4);
        Ok(Batch {
            blas: Blas::new()?,
            weights: Mem::new(2048 * 12288 * 4)?,
            res: f(WIDE)?,
            xn: f(WIDE)?,
            lo: f(260)?,
            gate: f(WIDE)?,
            mixed: f(D)?,
            block: f(D)?,
            wide: f(WIDE)?,
            big: f(12288)?,
            history: Mem::new((block + 3) * 8192 * 4)?,
            four: f(4096)?,
            norm: f(4096)?,
            gates: f(64)?,
            keys: f(512)?,
            attn: f(16 * context)?,
            logits: f(256)?,
            g: f(8 * 512)?,
            u: f(8 * 512)?,
            h: f(8 * 512)?,
            moe: f(D)?,
            sg: f(512)?,
            su: f(512)?,
            sd: f(D)?,
            pick: f(1)?,
            scores: f(8)?,
            tables: Mem::new(block * 48 * 8)?,
        })
    }
}

fn at(m: &Mem, floats: usize) -> u64 {
    m.ptr + (floats * 4) as u64
}

impl Engine<'_> {
    /// out[t] = W x[t] for `n` tokens, inputs `stride` floats apart.
    fn mm(&self, b: &Batch, w: &Matrix, x: u64, stride: usize, out: u64, n: usize) -> Res<()> {
        let weights = match w.full() {
            Some(ptr) => ptr,
            None => {
                let (q, scales, offsets, bs) = w.parts().ok_or("a matrix is neither full nor quantised")?;
                let len = w.rows * w.cols;
                assert!(len * 4 <= b.weights.bytes, "matrix larger than the scratch space");
                self.each("dequant", len, &[Arg::Ptr(q), Arg::Ptr(scales), Arg::Ptr(offsets), Arg::Ptr(b.weights.ptr), Arg::I32(len as i32), Arg::I32(bs as i32)])?;
                b.weights.ptr
            }
        };
        b.blas.mul(weights, w.rows, w.cols, x, stride, out, n)
    }

    /// b.res -> b.mixed, leaving the scatter weights at the end of each token's b.lo.
    fn mix_block(&self, b: &Batch, m: &Mixer, n: usize) -> Res<()> {
        self.norm(b.res.ptr, m.norm.ptr, b.xn.ptr, n * WIDE, D, WIDE)?;
        self.mm(b, &m.down, b.xn.ptr, WIDE, b.lo.ptr, n)?;
        self.each("hc_lo_b", n * 260, &[Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)])?;
        self.mm(b, &m.up, b.lo.ptr, 260, b.gate.ptr, n)?;
        self.each("hc_mixed_b", n * D, &[Arg::Ptr(b.xn.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(b.mixed.ptr), Arg::I32(n as i32)])
    }

    fn combine_block(&self, b: &Batch, n: usize) -> Res<()> {
        self.each("hc_combine_b", n * WIDE, &[Arg::Ptr(b.res.ptr), Arg::Ptr(b.block.ptr), Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)])
    }

    /// b.mixed -> b.block for tokens at positions `pos..pos + n`.
    fn sequence_block(&self, b: &Batch, l: &Layer, pos: usize, n: usize) -> Res<()> {
        let count = Arg::I32(n as i32);
        match &l.mix {
            Mix::Delta { qkvz, beta_alpha, dt, a, conv, norm, out, history, state } => {
                self.mm(b, qkvz, b.mixed.ptr, D, b.big.ptr, n)?;
                self.mm(b, beta_alpha, b.mixed.ptr, D, b.four.ptr, n)?;
                self.each("delta_gates_b", n * 32, &[Arg::Ptr(b.four.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(a.ptr), Arg::Ptr(b.gates.ptr), count])?;
                // The convolution reads the 3 inputs before the block, then the block's own.
                for k in 0..3 {
                    let slot = (pos + 1 + k) % 4;
                    self.each("copy_f32", 8192, &[Arg::Ptr(at(history, slot * 8192)), Arg::Ptr(at(&b.history, k * 8192)), Arg::I32(8192)])?;
                }
                self.each("copy_rows", n * 8192, &[Arg::Ptr(b.big.ptr), Arg::I32(12288), Arg::Ptr(at(&b.history, 3 * 8192)), Arg::I32(8192), count])?;
                self.each("conv_b", n * 8192, &[Arg::Ptr(b.history.ptr), Arg::Ptr(conv.ptr), Arg::Ptr(b.wide.ptr), count])?;
                for t in n.saturating_sub(4)..n {
                    let slot = (pos + t) % 4;
                    self.each("copy_f32", 8192, &[Arg::Ptr(at(&b.history, (3 + t) * 8192)), Arg::Ptr(at(history, slot * 8192)), Arg::I32(8192)])?;
                }
                self.run("l2norm_b", (n * 32).div_ceil(8), 256, &[Arg::Ptr(b.wide.ptr), count, Arg::F32(EPS)])?;
                self.run("delta_step_b", 512, 256, &[Arg::Ptr(state.ptr), Arg::Ptr(b.wide.ptr), Arg::Ptr(b.gates.ptr), Arg::Ptr(b.four.ptr), count])?;
                self.norm(b.four.ptr, norm.ptr, b.norm.ptr, n * 4096, 128, 128)?;
                self.each("gate_mul_b", n * 4096, &[Arg::Ptr(b.norm.ptr), Arg::Ptr(at(&b.big, 8192)), Arg::I32(12288), Arg::I32(4096), count])?;
                self.mm(b, out, b.norm.ptr, 4096, b.block.ptr, n)
            }
            Mix::Attention { q, k, v, q_norm, k_norm, out, keys, values } => {
                if pos + n > self.context {
                    return Err("the context is full".into());
                }
                self.mm(b, q, b.mixed.ptr, D, b.big.ptr, n)?;
                self.each("split_gate", n * 4096, &[Arg::Ptr(b.big.ptr), Arg::Ptr(b.four.ptr), Arg::I32(16 * n as i32), Arg::I32(256)])?;
                self.norm(b.big.ptr, q_norm.ptr, b.wide.ptr, n * 8192, 256, 256)?;
                self.mm(b, k, b.mixed.ptr, D, b.keys.ptr, n)?;
                self.norm(b.keys.ptr, k_norm.ptr, at(keys, pos * 512), n * 512, 256, 256)?;
                self.mm(b, v, b.mixed.ptr, D, at(values, pos * 512), n)?;
                self.each("rope_b", n * 16 * 32, &[Arg::Ptr(b.wide.ptr), Arg::I32(16 * n as i32), Arg::I32(512), Arg::I32(16), Arg::I32(pos as i32), Arg::F32(ROPE_BASE)])?;
                self.each("rope_b", n * 2 * 32, &[Arg::Ptr(at(keys, pos * 512)), Arg::I32(2 * n as i32), Arg::I32(256), Arg::I32(2), Arg::I32(pos as i32), Arg::F32(ROPE_BASE)])?;
                let (p, cap) = (Arg::I32(pos as i32), Arg::I32(self.context as i32));
                self.run("attn_scores_b", (n * 16 * (pos + n)).div_ceil(8).min(768), 256, &[Arg::Ptr(b.wide.ptr), Arg::Ptr(keys.ptr), Arg::Ptr(b.attn.ptr), p, cap, count])?;
                self.run("attn_softmax_b", n * 16, 256, &[Arg::Ptr(b.attn.ptr), p, cap])?;
                self.run("attn_apply_b", (n * 16 * 64).div_ceil(8).min(768), 256, &[Arg::Ptr(b.attn.ptr), Arg::Ptr(values.ptr), Arg::Ptr(b.norm.ptr), p, cap, count])?;
                self.each("gate_mul_b", n * 4096, &[Arg::Ptr(b.norm.ptr), Arg::Ptr(b.four.ptr), Arg::I32(4096), Arg::I32(4096), count])?;
                self.mm(b, out, b.norm.ptr, 4096, b.block.ptr, n)
            }
        }
    }

    fn expert_block(&mut self, b: &Batch, il: usize, n: usize) -> Res<()> {
        self.mm(b, &self.layers[il].router, b.mixed.ptr, D, b.logits.ptr, n)?;
        let mut logits = vec![0f32; n * 256];
        b.logits.read(&mut logits)?;
        self.mark("b router")?;
        let block = block_size();
        let mut tables = vec![0u64; block * 48];
        let mut scores = vec![0f32; n * 8];
        // Nothing handed out for this block may be evicted before its kernels have run.
        self.cache.begin();
        for (t, row) in logits.chunks_exact(256).enumerate() {
            let (ids, s) = crate::moe::route(row);
            scores[t * 8..][..8].copy_from_slice(&s);
            for (m, tensor) in self.layers[il].experts.iter().enumerate() {
                let slots = self.cache.get(self.gpu, self.model, tensor, il, m as u32, &ids)?;
                for (i, p) in slots.into_iter().enumerate() {
                    // six tables of block x 8: words then scales of gate, up, down
                    tables[(2 * m) * block * 8 + t * 8 + i] = p;
                    tables[(2 * m + 1) * block * 8 + t * 8 + i] = p + WORDS_BYTES as u64;
                }
            }
        }
        self.mark("b expert fetch")?;
        b.tables.write(0, &tables)?;
        b.scores.write(0, &scores)?;
        let l = &self.layers[il];
        let table = |i: usize| Arg::Ptr(b.tables.ptr + (i * block * 8 * 8) as u64);
        let count = Arg::I32(n as i32);
        for (m, out) in [(0usize, &b.g), (1, &b.u)] {
            l.expert_run_block[m].launch(768, 256, &[table(2 * m), table(2 * m + 1), Arg::Ptr(b.mixed.ptr), Arg::Ptr(out.ptr), count])?;
        }
        self.each("silu_mul", n * 4096, &[Arg::Ptr(b.g.ptr), Arg::Ptr(b.u.ptr), Arg::Ptr(b.h.ptr), Arg::I32((n * 4096) as i32)])?;
        l.expert_run_block[2].launch(768, 256, &[table(4), table(5), Arg::Ptr(b.h.ptr), Arg::Ptr(b.scores.ptr), Arg::Ptr(b.moe.ptr), count])?;
        self.mark("b expert maths")?;
        let l = &self.layers[il];
        self.mm(b, &l.shared_gate, b.mixed.ptr, D, b.sg.ptr, n)?;
        self.mm(b, &l.shared_up, b.mixed.ptr, D, b.su.ptr, n)?;
        self.each("silu_mul", n * 512, &[Arg::Ptr(b.sg.ptr), Arg::Ptr(b.su.ptr), Arg::Ptr(b.sg.ptr), Arg::I32((n * 512) as i32)])?;
        self.mm(b, &l.shared_down, b.sg.ptr, 512, b.sd.ptr, n)?;
        self.mm(b, &l.shared_pick, b.mixed.ptr, D, b.pick.ptr, n)?;
        self.each("add_gated_b", n * D, &[Arg::Ptr(b.moe.ptr), Arg::Ptr(b.sd.ptr), Arg::Ptr(b.pick.ptr), Arg::Ptr(b.block.ptr), count])
    }

    /// Feeds up to `block_size()` tokens at once. With `out`, also produces the scores that follow the last one.
    pub fn prefill_block(&mut self, tokens: &[u32], out: Option<&mut [f32]>) -> Res<()> {
        let n = tokens.len();
        assert!((1..=block_size()).contains(&n));
        let b = self.batch.take().ok_or("batch buffers missing")?;
        let done = self.run_block(&b, tokens, out.is_some()).and_then(|()| match out {
            Some(out) => {
                // The head works on one token: hand it the last one's residual.
                self.each("copy_f32", WIDE, &[Arg::Ptr(at(&b.res, (n - 1) * WIDE)), Arg::Ptr(self.residual_ptr()), Arg::I32(WIDE as i32)])?;
                self.logits(out)
            }
            None => self.gpu.sync(),
        });
        self.batch = Some(b);
        done
    }

    fn run_block(&mut self, b: &Batch, tokens: &[u32], need_last: bool) -> Res<()> {
        let n = tokens.len();
        let pos = self.tokens.len();
        let table = self.model.tensor("token_embd.weight")?;
        let row = D / table.kind.block().0 * table.kind.block().1;
        let mut wide = vec![0f32; n * WIDE];
        for (t, &token) in tokens.iter().enumerate() {
            let start = token as usize * row;
            let bytes = self.model.data(table).get(start..start + row).ok_or("token out of range")?;
            quant::decode(table.kind, bytes, &mut wide[t * WIDE..][..D]);
            for s in 1..HC {
                wide.copy_within(t * WIDE..t * WIDE + D, t * WIDE + s * D);
            }
        }
        b.res.write(0, &wide)?;
        self.tokens.extend_from_slice(tokens);
        for il in 0..LAYERS {
            if self.layers[il].ple.is_some() {
                self.ple_block(b, il, pos, n)?;
            }
            self.mark("b other")?;
            self.mix_block(b, &self.layers[il].attn_mixer, n)?;
            self.mark("b mixers")?;
            self.sequence_block(b, &self.layers[il], pos, n)?;
            self.mark(if il % 4 == 3 { "b attention" } else { "b deltanet" })?;
            self.combine_block(b, n)?;
            // The last layer's experts only matter for the token whose scores are wanted.
            if il + 1 < LAYERS || need_last {
                self.mix_block(b, &self.layers[il].ffn_mixer, n)?;
                self.mark("b mixers")?;
                self.expert_block(b, il, n)?;
                self.combine_block(b, n)?;
            }
        }
        Ok(())
    }

    /// Per-layer embeddings depend on the tokens before each one: done token by token (one layer has them).
    fn ple_block(&mut self, b: &Batch, il: usize, pos: usize, n: usize) -> Res<()> {
        let all = std::mem::take(&mut self.tokens);
        let mut done = Ok(());
        for t in 0..n {
            self.tokens = all[..pos + t + 1].to_vec();
            done = self
                .each("copy_f32", WIDE, &[Arg::Ptr(at(&b.res, t * WIDE)), Arg::Ptr(self.residual_ptr()), Arg::I32(WIDE as i32)])
                .and_then(|()| self.per_layer_embedding(self.layers[il].ple.as_ref().expect("checked by the caller")))
                .and_then(|()| self.each("copy_f32", WIDE, &[Arg::Ptr(self.residual_ptr()), Arg::Ptr(at(&b.res, t * WIDE)), Arg::I32(WIDE as i32)]));
            if done.is_err() {
                break;
            }
        }
        self.tokens = all;
        done
    }
}
