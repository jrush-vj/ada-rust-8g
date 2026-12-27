//! MTP: the model's own draft layer (blk.40, "nextn"), as llama.cpp's qwen4exp `graph_mtp` runs it.
//!
//! The draft for position q + 1 reads the main model's hc-wide residual after its last layer at position q (h_q) and
//! the embedding of token q + 1: both RMS-normed (h per stream), joined per stream as [e ; h_s] and projected back to
//! 2048 by `eh_proj`; then one full layer (attention with its own cache and QSA, experts), the draft head mixer and the
//! shared output head. Its attention cache holds, at position q, what that layer saw for (h_{q-1}, token q).
//!
//! Decoding with it (run.rs): draft d for the next position, run the main model on [token, d] in one pass, keep d when
//! the main model's own choice is d (batched arithmetic may round differently from serial decoding), else go back one position. Restore
//! DeltaNet checkpoints and any overwritten hot KV rows before reusing rejected positions.

use super::*;

/// Tokens a check reads at most: the chosen token and up to 3 drafts.
pub(crate) const CHECK: usize = 4;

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
    /// h of the last position the main model has finished (hc-wide), and the draft layer's own output residual, which
    /// the next draft of a chain reads as its h.
    pub h_prev: Mem,
    pub h_chain: Mem,
    /// Decoding: eh_proj inputs (4 x 4096), the experts' outputs (8 x 2048) and weights, head inputs and logits of a
    /// check (2 x D, 2 x vocab).
    pub x: Mem,
    pub outs: Mem,
    pub weights: Mem,
    // False after plain decoding with the layer loaded. Before the next
    // speculative request, restore a complete snapshot or replay its prompt.
    pub valid: bool,
    pub drafted: u64,
    pub accepted: u64,
}

/// Target-only scratch. Lookup proposals need no draft weights, attention or refill.
pub(crate) struct Verifier {
    pub hk: Mem,
    pub logitsk: Mem,
    mixedk: Mem,
    pub(crate) states: Option<Mem>,
    undo: Option<Mem>,
    delta_rows: Option<Mem>,
}

impl Verifier {
    pub(crate) const STATE_BYTES: usize = (CHECK - 1) * (LAYERS - LAYERS / 4) * 32 * 128 * 128 * 4;

    pub fn new(context: usize, window: usize, vocab: usize, draft: bool, layers: &[Layer]) -> Res<Self> {
        // P28: tiered MTP borrows the 180 MiB rollback checkpoints from the tail of the expert cache during checks
        // (prompt prefill gets the VRAM back, decode keeps effectively the same usable slots). Short-context MTP keeps
        // dedicated checkpoints. ADA_LEND_CHECK=1/0 overrides.
        let borrow = match std::env::var("ADA_LEND_CHECK").as_deref() {
            Ok("1") => true,
            Ok(_) => false,
            Err(_) => draft && window < context,
        };
        Ok(Self {
            // Fixed device allocations, in the same order as the checkpoint writer.
            delta_rows: if crate::flags::is("ADA_SLAB_RESTORE", "1") {
                let mut rows = Vec::new();
                for layer in layers {
                    if let Mix::Delta { state, .. } = &layer.mix {
                        if state.bytes < 32 * 128 * 128 * 4 || state.ptr % 16 != 0 {
                            return Err("unexpected DeltaNet state layout".into());
                        }
                        rows.push(state.ptr);
                    }
                }
                if rows.len() != LAYERS - LAYERS / 4 { return Err("unexpected DeltaNet count".into()); }
                let table = Mem::new(rows.len() * 8)?;
                table.write(0, &rows)?;
                Some(table)
            } else { None },
            hk: zeroed(CHECK * WIDE)?,
            logitsk: zeroed(CHECK * vocab)?,
            mixedk: zeroed(CHECK * D)?,
            states: if borrow { None } else { Some(zeroed(Self::STATE_BYTES / 4)?) },
            undo: if window < context {
                Some(Mem::new((LAYERS / 4 + usize::from(draft)) * CHECK * 2048)?)
            } else { None },
        })
    }
}

impl Mtp {
    pub fn load(gpu: &Gpu, model: &Model, context: usize, window: usize) -> Res<Mtp> {
        let n = |m: &str| format!("blk.{LAYERS}.{m}");
        let matrix = |name: &str| -> Res<Matrix> { Matrix::load(gpu, model, model.tensor(name)?) };
        let mixer = |prefix: &str, down: &str| -> Res<Mixer> {
            Ok(Mixer { norm: vector(model, &format!("{prefix}_norm.weight"))?, down: Some(matrix(&format!("{prefix}_{down}.weight"))?), up: Some(matrix(&format!("{prefix}_up.weight"))?) })
        };
        let (keys, values, host) = kv_pages::kv_buffers(window, context, window * 256)?;
        // prompt blocks far from the end may skip filling it (Engine::mtp_fill_needed)
        if let Some(h) = &host { h.zero(); }
        let mix = Mix::Attention {
            q: matrix(&n("attn_q.weight"))?,
            k: matrix(&n("attn_k.weight"))?,
            v: matrix(&n("attn_v.weight"))?,
            q_norm: vector(model, &n("attn_q_norm.weight"))?,
            k_norm: vector(model, &n("attn_k_norm.weight"))?,
            out: matrix(&n("attn_output.weight"))?,
            keys, values, host,
            qsa: Some(Qsa {
                q: matrix(&n("indexer.q_proj.weight"))?,
                k: matrix(&n("indexer.k_proj.weight"))?,
                q_norm: vector(model, &n("indexer.q_norm.weight"))?,
                k_norm: vector(model, &n("indexer.k_norm.weight"))?,
                ring: zeroed(QSA_RING * 128)?,
                pooled: zeroed(context / QSA_POOL * 128 / 2)?,
            }),
        };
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
            h_chain: zeroed(WIDE)?,
            x: zeroed(4 * 4096)?,
            outs: zeroed(8 * D)?,
            weights: zeroed(8)?,
            valid: true,
            drafted: 0,
            accepted: 0,
        })
    }
}

impl Engine<'_> {
    /// Token `token`'s embedding row into `dst` (D floats), queued behind earlier work.
    pub(super) fn embedding_to(&mut self, token: u32, dst: u64) -> Res<()> {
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
        if !m.shared_gate.integer_pair(&m.shared_up, s.mixed.ptr, s.b.ptr, s.c.ptr, 1)? {
            m.shared_gate.mul(s.mixed.ptr, s.b.ptr)?;
            m.shared_up.mul(s.mixed.ptr, s.c.ptr)?;
        }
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

    /// Up to `k` chained drafts after `token` (which the main model has not read yet; it goes at position
    /// tokens.len()): the first from the main model's h, each next one from the draft layer's own output residual and
    /// the previous draft. Fills the draft layer's cache at those positions (rewritten from the main model's h for the
    /// drafts that are kept). Stops early at the end token.
    pub fn mtp_drafts(&mut self, token: u32, k: usize, greedy: bool) -> Res<Vec<u32>> {
        self.mtp_drafts_mode(token, k, greedy, None)
    }

    /// P115: greedy drafts within the configured min-p window, returning each draft's top
    /// probability for the confidence-calibrated controller. Falls back to probability 1.0 when
    /// the draft path cannot report probabilities (dflash).
    pub fn mtp_drafts_conf(&mut self, token: u32, k: usize) -> Res<(Vec<u32>, Vec<f32>)> {
        let mut probs = Vec::with_capacity(k);
        let drafts = self.mtp_drafts_inner(token, k, true, None, Some(&mut probs))?;
        if probs.len() != drafts.len() { probs.resize(drafts.len(), 1.0); }
        Ok((drafts, probs))
    }

    /// Diagnostic entry point for replay tests: `min_p_override` None uses the configured default,
    /// Some(None) disables confidence gating, Some(Some(p)) forces threshold p. Production calls use mtp_drafts.
    pub(crate) fn mtp_drafts_mode(&mut self, token: u32, k: usize, greedy: bool, min_p_override: Option<Option<f32>>) -> Res<Vec<u32>> {
        self.mtp_drafts_inner(token, k, greedy, min_p_override, None)
    }

    fn mtp_drafts_inner(&mut self, token: u32, k: usize, greedy: bool, min_p_override: Option<Option<f32>>, mut probs: Option<&mut Vec<f32>>) -> Res<Vec<u32>> {
        let p = self.tokens.len();
        if greedy && self.draft.is_some() {
            if let Some(ids)=self.df_propose(token,k)? {
                if let Some(pr) = probs.as_deref_mut() { pr.extend(std::iter::repeat(1.0f32).take(ids.len())); }
                if let Some(m)=self.mtp.as_mut(){m.drafted+=ids.len() as u64;}
                return Ok(ids);
            }
        } else if self.draft.is_some() && crate::flags::is("ADA_DFLASH_STATS", "1") {
            eprintln!("DF_FALLBACK asked={k} reason=non_greedy");
        }
        let pos_next = self.pos_next;
        self.assign_positions(p, k)?;
        let mut drafts = Vec::with_capacity(k);
        let mut logits = if greedy { Vec::new() } else { vec![0f32; self.vocab] };
        let mut tok = token;
        for i in 0..k {
            let s_big2 = self.s.big2.ptr;
            self.embedding_to(tok, s_big2)?;
            let m = self.mtp.as_ref().ok_or("MTP is off")?;
            self.mtp_input(m, if i == 0 { m.h_prev.ptr } else { m.h_chain.ptr })?;
            self.mix(&m.attn_mixer)?;
            self.sequence_mix(&m.mix, LAYERS, p + i)?;
            self.combine()?;
            self.mix(&m.ffn_mixer)?;
            self.mtp_moe(m)?;
            if i + 1 < k {
                self.each("copy_f32", WIDE, &[Arg::Ptr(self.s.res.ptr), Arg::Ptr(m.h_chain.ptr), Arg::I32(WIDE as i32)])?;
            }
            self.mix(&m.head)?;
            // ADA_DRAFT_VOCAB=n: draft among the first n words only (the tokenizer numbers words by merge order, so the
            // common ones come first); a fraction of the output matrix to read per draft. The check still scores all.
            let words = draft_vocab(self.vocab);
            self.output.mul_first(self.s.mixed.ptr, self.s.logits.ptr, words)?;
            // ADA_DRAFT_MIN_P=p (Strata's --spec-min-p): a draft after the first is kept only while the drafter gives its
            // pick at least p; the window stops growing at the first unsure one. Greedy: the pick and its probability
            // are queued together and read after one wait.
            let min_p = if i > 0 && greedy { min_p_override.unwrap_or_else(draft_min_p) } else { None };
            let best = if greedy {
                if let Some(pr) = probs.as_deref_mut() {
                    let (best, prob) = self.argmax_prob_first(self.s.logits.ptr, words)?;
                    // Same min-p window as the default drafter, so confidence collection adds
                    // no extra draft cost; the calibrated controller chooses within this window.
                    if i > 0 {
                        if let Some(min_p) = draft_min_p() {
                            if prob < min_p { break; }
                        }
                    }
                    pr.push(prob);
                    best
                } else {
                    match min_p {
                        Some(min_p) => {
                            let (best, prob) = self.argmax_prob_first(self.s.logits.ptr, words)?;
                            if prob < min_p { break; }
                            best
                        }
                        None => self.argmax_first(self.s.logits.ptr, words)?,
                    }
                }
            } else {
                self.s.logits.read(&mut logits)?;
                crate::select::best(&logits[..words]) as u32
            };
            drafts.push(best);
            if best == self.eos {
                break;
            }
            tok = best;
        }
        // the main model assigns these positions itself when it reads the tokens
        self.mpos_host.truncate(p);
        self.pos_next = pos_next;
        if let Some(m) = self.mtp.as_mut() {
            m.drafted += drafts.len() as u64;
        }
        Ok(drafts)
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

    /// The main model on `tokens` (the chosen token and its drafts, at most CHECK) in one pass. Returns every
    /// position's next-token scores; keeps every position's h in verifier.hk and the DeltaNet states after each token but
    /// the last in verifier.states.
    pub fn mtp_check(&mut self, tokens: &[u32], out: &mut Vec<f32>, ids: Option<&mut [u32; CHECK]>) -> Res<()> {
        let n = tokens.len();
        assert!((1..=CHECK).contains(&n));
        if self.verifier.is_none() { return Err("verification is off".into()); }
        let _timeline = crate::cuda::timeline_start(n);
        self.mtp_check = true;
        self.check_n = n;
        let done = self.prefill_block(tokens, None);
        self.mtp_check = false;
        done?;
        // the trailing drafts the check dropped get no scores
        let n = self.check_rows.clamp(1, n);
        let m = self.verifier.as_ref().expect("checked above");
        let direct = crate::flags::is("ADA_VERIFY_DIRECT_HEAD", "1");
        for t in 0..n {
            if direct {
                // The verifier already owns both rows until selection completes.
                self.mix_into(&self.head, m.hk.ptr + (t * WIDE * 4) as u64,
                    m.mixedk.ptr + (t * D * 4) as u64)?;
                continue;
            }
            self.each("copy_f32", WIDE, &[Arg::Ptr(m.hk.ptr + (t * WIDE * 4) as u64), Arg::Ptr(self.s.res.ptr), Arg::I32(WIDE as i32)])?;
            self.mix(&self.head)?;
            self.each("copy_f32", D, &[Arg::Ptr(self.s.mixed.ptr), Arg::Ptr(m.mixedk.ptr + (t * D * 4) as u64), Arg::I32(D as i32)])?;
        }
        crate::cuda::gap_mark(13);
        self.output.mul_many(m.mixedk.ptr, D, m.logitsk.ptr, n)?;
        crate::cuda::gap_mark(14);
        if let Some(ids) = ids {
            return self.argmax(m.logitsk.ptr, &mut ids[..n]);
        }
        out.resize(n * self.vocab, 0.0);
        m.logitsk.read(out)
    }

    /// Save before drafting. Restore the exact bits of rejected positions,
    /// never a q8 reconstruction. Host rows and pooled keys above the committed
    /// prefix cannot be selected before they are rewritten. The far cache only
    /// holds historical blocks, at least a window behind the new positions.
    pub fn mtp_ring(&self, start: usize, first: usize, n: usize, restore: bool) -> Res<()> {
        let m = self.verifier.as_ref().ok_or("verification is off")?;
        let Some(undo) = &m.undo else { return Ok(()) };
        if start + n <= self.window { return Ok(()); }
        assert!(first <= n && n <= CHECK);
        let attn = self.layers.iter().map(|l| &l.mix).chain(self.mtp.iter().map(|d| &d.mix));
        let mut layer = 0;
        for mix in attn {
            if let Mix::Attention { keys, values, .. } = mix {
                for t in first..n {
                    if start + t < self.window { continue; }
                    let slot = (start + t) % self.window;
                    for (which, buf) in [keys, values].iter().enumerate() {
                        let live = buf.ptr + (slot * 1024) as u64;
                        let saved = undo.ptr + (((layer * CHECK + t) * 2 + which) * 1024) as u64;
                        let (src, dst) = if restore { (saved, live) } else { (live, saved) };
                        self.each("copy_f32", 256, &[Arg::Ptr(src), Arg::Ptr(dst), Arg::I32(256)])?;
                    }
                }
                layer += 1;
            }
        }
        Ok(())
    }

    /// After a check of n tokens, keep only the first `kept` (at least 1): the DeltaNet states go back to those after
    /// token kept - 1, and the positions after it are dropped.
    pub fn mtp_back(&mut self, kept: usize, n: usize) -> Res<()> {
        if kept >= n {
            return Ok(());
        }
        let states = self.batch.as_ref().and_then(|b| b.checkpoints)
            .ok_or("rollback outside a verification batch")?;
        self.mtp_ring(self.tokens.len() - n, kept, n, true)?;
        let one = 32 * 128 * 128;
        let slab = (0..LAYERS).filter(|l| l % 4 != 3).count() * one;
        if let Some(rows) = self.verifier.as_ref().and_then(|v| v.delta_rows.as_ref()) {
            let src = states + ((kept - 1) * slab * 4) as u64;
            debug_assert_eq!(src % 16, 0);
            self.run("restore_delta_slab", slab / (4 * 256), 256, &[
                Arg::Ptr(src), Arg::Ptr(rows.ptr), Arg::I32((one / 4) as i32)])?;
        } else {
            let mut k = 0;
            for il in 0..LAYERS {
                if let Mix::Delta { state, .. } = &self.layers[il].mix {
                    let from = states + (((kept - 1) * slab + k * one) * 4) as u64;
                    self.each("copy_f32", one, &[Arg::Ptr(from), Arg::Ptr(state.ptr), Arg::I32(one as i32)])?;
                    k += 1;
                }
            }
        }
        let keep = self.tokens.len() - (n - kept);
        self.tokens.truncate(keep);
        self.mpos_host.truncate(keep);
        self.pos_next -= (n - kept) as i32;
        Ok(())
    }
}

impl Engine<'_> {
    /// Conventional decoding and lookup skip drafting. Fill the missing
    /// draft attention row and preserve the target residual across mtp_fill.
    pub fn mtp_advance(&mut self, token: u32) -> Res<()> {
        let m = self.mtp.as_ref().ok_or("MTP is off")?;
        let (prev, tmp) = (m.h_prev.ptr, self.verifier.as_ref().ok_or("verification is off")?.hk.ptr);
        self.each("copy_f32", WIDE, &[Arg::Ptr(self.s.res.ptr), Arg::Ptr(tmp), Arg::I32(WIDE as i32)])?;
        self.mtp_fill(token, prev, self.tokens.len() - 1)?;
        self.mtp_set_h(tmp)
    }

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

/// How many of the first words a draft chooses among (ADA_DRAFT_VOCAB; default 131,072, which kept every reply of the GSQ
/// tests identical and cut drafting from 7 to under 5 ms a step; 0 = all of them).
fn draft_vocab(vocab: usize) -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let n = *N.get_or_init(|| crate::flags::var("ADA_DRAFT_VOCAB").and_then(|v| v.parse().ok()).unwrap_or(131_072));
    if n == 0 { vocab } else { n.clamp(1, vocab) }
}

/// ADA_DRAFT_MIN_P: the least probability the drafter must give a draft after the first. Default 0.5, Strata's
/// --spec-min-p (with ADA_SPEC=cost it measured 44.3/38.4/43.7 tok/s against 43.9/38.4/42.5 without, 2026-12-16);
/// 0 turns it off.
fn draft_min_p() -> Option<f32> {
    static P: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *P.get_or_init(|| {
        let p = match crate::flags::var("ADA_DRAFT_MIN_P") { Some(v) => v.parse().ok(), None => Some(0.5) };
        p.filter(|p: &f32| *p > 0.0 && *p < 1.0)
    })
}

#[test]
#[ignore = "requires an idle CUDA device"]
fn delta_slab_matches_individual_copies() -> Res<()> {
    let gpu = Gpu::new()?;
    let kernel = gpu.kernel("restore_delta_slab")?;
    let one = 32 * 128 * 128;
    let layers = LAYERS - LAYERS / 4;
    let src = Mem::new(layers * one * 4)?;
    let outputs = (0..layers).map(|_| Mem::new(one * 4)).collect::<Res<Vec<_>>>()?;
    let ptrs = Mem::new(layers * 8)?;
    ptrs.write(0, &outputs.iter().map(|x| x.ptr).collect::<Vec<_>>())?;
    let pattern = |i: usize| (i as u32).wrapping_mul(0x9e3779b9);
    let data: Vec<_> = (0..layers * one).map(pattern).collect();
    src.write(0, &data)?;
    kernel.launch((layers * one / 1024) as u32, 256, &[
        Arg::Ptr(src.ptr), Arg::Ptr(ptrs.ptr), Arg::I32((one / 4) as i32)])?;
    let mut actual = vec![0u32; one];
    for (i, output) in outputs.iter().enumerate() {
        output.read(&mut actual)?;
        assert!(actual == data[i*one..(i+1)*one], "bad state at layer index {i}");
    }
    Ok(())
}
