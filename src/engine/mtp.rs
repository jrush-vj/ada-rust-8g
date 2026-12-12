//! MTP: the model's own draft layer (blk.40, "nextn"), as llama.cpp's qwen4exp `graph_mtp` runs it.
//!
//! The draft for position q + 1 reads the main model's hc-wide residual after its last layer at position q (h_q) and
//! the embedding of token q + 1: both RMS-normed (h per stream), joined per stream as [e ; h_s] and projected back to
//! 2048 by `eh_proj`; then one full layer (attention with its own cache and QSA, experts), the draft head mixer and the
//! shared output head. Its attention cache holds, at position q, what that layer saw for (h_{q-1}, token q).
//!
//! Decoding with it (run.rs): draft d for the next position, run the main model on [token, d] in one pass, keep d when
//! the main model's own choice is d (the output is exactly what plain decoding gives), else go back one position. Only
//! the DeltaNet states need restoring; everything else is indexed by position and is rewritten.

use super::*;

pub(crate) struct Mtp {
    pub eh_proj: Matrix,
    pub enorm: Mem,
    pub hnorm: Mem,
    pub head: Mixer,
    pub attn_mixer: Mixer,
    pub mix: Mix,
    pub ffn_mixer: Mixer,
    pub router: Matrix,
    pub shared_pick: Matrix,
    pub shared_gate: Matrix,
    pub shared_up: Matrix,
    pub shared_down: Matrix,
    /// The 256 experts of gate, up and down, each one stacked matrix (Q4_K), read a stretch of rows at a time.
    pub experts: [Matrix; 3],
    /// h of the last position the main model has finished (hc-wide).
    pub h_prev: Mem,
    /// Both positions' h after a check.
    pub h2: Mem,
    /// Decoding: eh_proj inputs (4 x 4096), the experts' outputs (8 x 2048) and weights, head inputs and logits of a
    /// check (2 x D, 2 x vocab).
    pub x: Mem,
    pub outs: Mem,
    pub weights: Mem,
    pub mixed2: Mem,
    pub logits2: Mem,
    /// The DeltaNet states after a check's first token (30 layers).
    pub states: Mem,
    pub drafted: u64,
    pub accepted: u64,
}

impl Mtp {
    pub fn load(gpu: &Gpu, model: &Model, context: usize, vocab: usize) -> Res<Mtp> {
        let n = |m: &str| format!("blk.{LAYERS}.{m}");
        let matrix = |name: &str| -> Res<Matrix> { Matrix::load(gpu, model, model.tensor(name)?) };
        let mixer = |prefix: &str, down: &str| -> Res<Mixer> {
            Ok(Mixer { norm: vector(model, &format!("{prefix}_norm.weight"))?, down: matrix(&format!("{prefix}_{down}.weight"))?, up: matrix(&format!("{prefix}_up.weight"))? })
        };
        let mix = Mix::Attention {
            q: matrix(&n("attn_q.weight"))?,
            k: matrix(&n("attn_k.weight"))?,
            v: matrix(&n("attn_v.weight"))?,
            q_norm: vector(model, &n("attn_q_norm.weight"))?,
            k_norm: vector(model, &n("attn_k_norm.weight"))?,
            out: matrix(&n("attn_output.weight"))?,
            keys: zeroed(context * 2 * 256 / 2)?,
            values: zeroed(context * 2 * 256 / 2)?,
            host: None,
            qsa: Some(Qsa {
                q: matrix(&n("indexer.q_proj.weight"))?,
                k: matrix(&n("indexer.k_proj.weight"))?,
                q_norm: vector(model, &n("indexer.q_norm.weight"))?,
                k_norm: vector(model, &n("indexer.k_norm.weight"))?,
                ring: zeroed(QSA_POOL * 128)?,
                pooled: zeroed(context / QSA_POOL * 128 / 2)?,
            }),
        };
        let deltas = (0..LAYERS).filter(|il| il % 4 != 3).count();
        Ok(Mtp {
            eh_proj: matrix(&n("nextn.eh_proj.weight"))?,
            enorm: vector(model, &n("nextn.enorm.weight"))?,
            hnorm: vector(model, &n("nextn.hnorm.weight"))?,
            head: mixer(&n("nextn.hc_head"), "down")?,
            attn_mixer: mixer(&n("hc_attn"), "down_inject")?,
            mix,
            ffn_mixer: mixer(&n("hc_ffn"), "down_inject")?,
            router: matrix(&n("ffn_gate_inp.weight"))?,
            shared_pick: matrix(&n("ffn_gate_inp_shexp.weight"))?,
            shared_gate: matrix(&n("ffn_gate_shexp.weight"))?,
            shared_up: matrix(&n("ffn_up_shexp.weight"))?,
            shared_down: matrix(&n("ffn_down_shexp.weight"))?,
            experts: [matrix(&n("ffn_gate_exps.weight"))?, matrix(&n("ffn_up_exps.weight"))?, matrix(&n("ffn_down_exps.weight"))?],
            h_prev: zeroed(WIDE)?,
            h2: zeroed(2 * WIDE)?,
            x: zeroed(4 * 4096)?,
            outs: zeroed(8 * D)?,
            weights: zeroed(8)?,
            mixed2: zeroed(2 * D)?,
            logits2: zeroed(2 * vocab)?,
            states: zeroed(deltas * 32 * 128 * 128)?,
            drafted: 0,
            accepted: 0,
        })
    }
}

impl Engine<'_> {
    /// Token `token`'s embedding row into `dst` (D floats), queued behind earlier work.
    fn embedding_to(&mut self, token: u32, dst: u64) -> Res<()> {
        let t = self.model.tensor("token_embd.weight")?;
        let row = D / t.kind.block().0 * t.kind.block().1;
        let at = token as usize * row;
        let mut e = vec![0f32; D];
        quant::decode(t.kind, self.model.data(t).get(at..at + row).ok_or("token out of range")?, &mut e);
        self.ring.send(self.gpu, dst, &e)
    }

    /// The draft layer's residual for one position into s.res: eh_proj([enorm(e) ; hnorm(h)_s]) for each stream s.
    /// The embedding is in s.big2.
    fn mtp_input(&self, m: &Mtp, h: u64) -> Res<()> {
        let s = &self.s;
        self.norm(h, m.hnorm.ptr, s.xn.ptr, WIDE, D, WIDE)?;
        self.norm(s.big2.ptr, m.enorm.ptr, s.a.ptr, D, D, D)?;
        self.each("mtp_concat", 4 * 4096, &[Arg::Ptr(s.a.ptr), Arg::Ptr(s.xn.ptr), Arg::Ptr(m.x.ptr), Arg::I32(1)])?;
        m.eh_proj.mul_many(m.x.ptr, 4096, s.res.ptr, 4)
    }

    /// The draft layer's experts on s.mixed (shared expert included), added into s.res.
    fn mtp_moe(&self, m: &Mtp) -> Res<()> {
        let s = &self.s;
        m.router.mul(s.mixed.ptr, s.logits8.ptr)?;
        let mut logits = [0f32; 256];
        s.logits8.read(&mut logits)?;
        let (ids, scores) = crate::moe::route(&logits);
        // shared expert: c = down(silu(gate x) * up x), d = pick . x
        m.shared_gate.mul(s.mixed.ptr, s.b.ptr)?;
        m.shared_up.mul(s.mixed.ptr, s.c.ptr)?;
        self.each("silu_mul", 512, &[Arg::Ptr(s.b.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.b.ptr), Arg::I32(512)])?;
        m.shared_down.mul(s.b.ptr, s.c.ptr)?;
        m.shared_pick.mul(s.mixed.ptr, s.d.ptr)?;
        // the 8 routed experts, from their rows of the stacked tensors
        for (k, &e) in ids.iter().enumerate() {
            m.experts[0].mul_part(s.mixed.ptr, s.experts_g.ptr + (k * 512 * 4) as u64, e * 512, 512)?;
            m.experts[1].mul_part(s.mixed.ptr, s.experts_u.ptr + (k * 512 * 4) as u64, e * 512, 512)?;
        }
        self.each("silu_mul", 8 * 512, &[Arg::Ptr(s.experts_g.ptr), Arg::Ptr(s.experts_u.ptr), Arg::Ptr(s.experts_g.ptr), Arg::I32(8 * 512)])?;
        for (k, &e) in ids.iter().enumerate() {
            m.experts[2].mul_part(s.experts_g.ptr + (k * 512 * 4) as u64, m.outs.ptr + (k * D * 4) as u64, e * D, D)?;
        }
        m.weights.write(0, &scores)?;
        self.each("mtp_wsum", D, &[Arg::Ptr(m.outs.ptr), Arg::Ptr(m.weights.ptr), Arg::Ptr(s.a.ptr), Arg::I32(8), Arg::I32(D as i32)])?;
        self.each("combine_moe", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.a.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.inject.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(0), Arg::Ptr(0)])
    }

    /// The draft for the position after `token` (which the main model has not read yet; it goes at position
    /// tokens.len()). Also fills the draft layer's cache at that position.
    pub fn mtp_draft(&mut self, token: u32) -> Res<u32> {
        let p = self.tokens.len();
        let pos_next = self.pos_next;
        self.assign_positions(p, 1)?;
        let s_big2 = self.s.big2.ptr;
        self.embedding_to(token, s_big2)?;
        let m = self.mtp.as_ref().ok_or("MTP is off")?;
        self.mtp_input(m, m.h_prev.ptr)?;
        self.mix(&m.attn_mixer)?;
        self.sequence_mix(&m.mix, LAYERS, p)?;
        self.combine()?;
        self.mix(&m.ffn_mixer)?;
        self.mtp_moe(m)?;
        self.mix(&m.head)?;
        self.output.mul(self.s.mixed.ptr, self.s.logits.ptr)?;
        let mut logits = vec![0f32; self.vocab];
        self.s.logits.read(&mut logits)?;
        // the main model assigns this position itself when it reads the token
        self.mpos_host.truncate(p);
        self.pos_next = pos_next;
        let best = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap_or(0);
        if let Some(m) = self.mtp.as_mut() {
            m.drafted += 1;
        }
        Ok(best as u32)
    }

    /// The draft layer's cache at position `pos` (token `token`, already read by the main model) from h at `h`.
    pub fn mtp_fill(&mut self, token: u32, h: u64, pos: usize) -> Res<()> {
        let s_big2 = self.s.big2.ptr;
        self.embedding_to(token, s_big2)?;
        let m = self.mtp.as_ref().ok_or("MTP is off")?;
        self.mtp_input(m, h)?;
        self.mix(&m.attn_mixer)?;
        self.sequence_mix(&m.mix, LAYERS, pos)
    }

    /// The main model on [token, draft] in one pass. Returns both positions' next-token scores; keeps both positions'
    /// h in mtp.h2 and the DeltaNet states after `token` in mtp.states.
    pub fn mtp_check(&mut self, token: u32, draft: u32, out: &mut [Vec<f32>; 2]) -> Res<()> {
        let states = self.mtp.as_ref().ok_or("MTP is off")?.states.ptr;
        self.save_states.set(states);
        self.mtp_check = true;
        let done = self.prefill_block(&[token, draft], None);
        self.save_states.set(0);
        self.mtp_check = false;
        done?;
        let m = self.mtp.as_ref().expect("checked above");
        for t in 0..2 {
            self.each("copy_f32", WIDE, &[Arg::Ptr(m.h2.ptr + (t * WIDE * 4) as u64), Arg::Ptr(self.s.res.ptr), Arg::I32(WIDE as i32)])?;
            self.mix(&self.head)?;
            self.each("copy_f32", D, &[Arg::Ptr(self.s.mixed.ptr), Arg::Ptr(m.mixed2.ptr + (t * D * 4) as u64), Arg::I32(D as i32)])?;
        }
        self.output.mul_many(m.mixed2.ptr, D, m.logits2.ptr, 2)?;
        for (t, o) in out.iter_mut().enumerate() {
            o.resize(self.vocab, 0.0);
            m.logits2.read_at(t * self.vocab * 4, o)?;
        }
        Ok(())
    }

    /// Back to the state before the last token of a check (its draft was rejected).
    pub fn mtp_reject(&mut self) -> Res<()> {
        let states = self.mtp.as_ref().ok_or("MTP is off")?.states.ptr;
        let mut k = 0;
        for il in 0..LAYERS {
            if let Mix::Delta { state, .. } = &self.layers[il].mix {
                let floats = 32 * 128 * 128;
                self.each("copy_f32", floats, &[Arg::Ptr(states + (k * floats * 4) as u64), Arg::Ptr(state.ptr), Arg::I32(floats as i32)])?;
                k += 1;
            }
        }
        let last = self.tokens.len() - 1;
        self.tokens.truncate(last);
        self.mpos_host.truncate(last);
        self.pos_next -= 1;
        Ok(())
    }
}

impl Engine<'_> {
    /// The h the next draft reads: WIDE floats at `h`.
    pub fn mtp_set_h(&self, h: u64) -> Res<()> {
        let m = self.mtp.as_ref().ok_or("MTP is off")?;
        self.each("copy_f32", WIDE, &[Arg::Ptr(h), Arg::Ptr(m.h_prev.ptr), Arg::I32(WIDE as i32)])
    }
}

impl Engine<'_> {
    /// One token's 8 routed experts (cache slots `slots`, weights `scores`) on decoding's kernels: x (D floats) -> out,
    /// their weighted sum. For prompt blocks of a few tokens (MTP checks); `part` picks one of two table areas.
    pub(crate) fn experts_one(&mut self, il: usize, x: u64, out: u64, slots: &[[u64; 8]; 3], scores: &[f32], part: usize) -> Res<()> {
        let mut tables = [0u64; 48];
        for i in 0..8 {
            for m in 0..3 {
                tables[m * 16 + i] = slots[m][i];
                tables[m * 16 + 8 + i] = slots[m][i] + WORDS_BYTES as u64;
            }
        }
        let (tables_at, scores_at) = (self.s.tables.ptr + (part * 6 * 64) as u64, self.s.scores.ptr + (part * 32) as u64);
        self.ring.send(self.gpu, tables_at, &tables)?;
        self.ring.send(self.gpu, scores_at, &scores[..8])?;
        let (s, l) = (&self.s, &self.layers[il]);
        let table = |i: usize| Arg::Ptr(tables_at + (i * 64) as u64);
        match &l.expert_gateup {
            Some(k) => {
                k.launch(expert_blocks().0, 256, &[table(0), table(1), table(2), table(3), Arg::Ptr(x), Arg::Ptr(s.experts_g.ptr)])?;
                l.expert_run[2].launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(s.experts_g.ptr), Arg::Ptr(0), Arg::Ptr(scores_at), Arg::Ptr(out), Arg::I32(512), Arg::I32(D as i32)])
            }
            None => {
                for (m, o) in [(0usize, &s.experts_g), (1, &s.experts_u)] {
                    l.expert_run[m].launch(expert_blocks().0, 256, &[table(2 * m), table(2 * m + 1), Arg::Ptr(x), Arg::Ptr(o.ptr), Arg::I32(D as i32), Arg::I32(512)])?;
                }
                l.expert_run[2].launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(s.experts_g.ptr), Arg::Ptr(s.experts_u.ptr), Arg::Ptr(scores_at), Arg::Ptr(out), Arg::I32(512), Arg::I32(D as i32)])
            }
        }
    }
}
