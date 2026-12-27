//! Generating text, and checking the whole model against llama.cpp layer by layer.

use crate::cuda::{Gpu, Res};
use crate::engine::{Engine, ImageSpan};
use crate::gguf::Model;
use crate::tokenizer::Tokenizer;
use std::io::Write;
use std::time::Instant;

/// Tokens of context (ADA_CONTEXT, default 32768). The key/value cache takes 20 KB per token in FP16.
pub fn context() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::flags::var("ADA_CONTEXT").and_then(|v| v.parse().ok()).map_or(32768, |v: usize| v.clamp(256, 262144).next_multiple_of(4)))
}

pub fn cache_bytes() -> usize {
    crate::flags::var("ADA_CACHE_MB").and_then(|v| v.parse().ok()).unwrap_or(0usize) << 20
}

pub struct Options {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// Draft with MTP (when the engine loaded it).
    pub mtp: bool,
}

/// Greedy at temperature 0, else nucleus sampling.
pub struct Sampler {
    seed: u64,
    /// Reused per token: the tokens worth sorting, as (id, logit) and then (id, weight). No allocation per token.
    cands: Vec<(usize, f32)>,
}

impl Sampler {
    pub fn new() -> Sampler {
        Sampler {
            seed: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64) | 1,
            cands: Vec::with_capacity(crate::engine::CANDIDATES),
        }
    }

    /// The logits a pick can use: anything 20 temperatures below the best has no chance worth sorting.
    pub fn range(o: &Options) -> f32 {
        20.0 * o.temperature
    }

    pub fn pick(&mut self, logits: &[f32], o: &Options) -> u32 {
        let best = crate::select::best(logits);
        if o.temperature <= 0.0 {
            return best as u32;
        }
        let top = logits[best];
        let mut p = std::mem::take(&mut self.cands);
        p.clear();
        p.extend(logits.iter().enumerate().filter(|(_, &l)| l > top - Self::range(o)).map(|(i, &l)| (i, l)));
        let t = self.pick_from(best, top, &mut p, o);
        self.cands = p;
        t
    }

    /// As `pick`, from the GPU's short list (`Engine::candidates`): the same tokens in any order, as (id, logit).
    /// Sorted by id first, so the result is exactly what `pick` gives on the full logits.
    pub fn pick_candidates(&mut self, best: usize, o: &Options) -> u32 {
        let mut p = std::mem::take(&mut self.cands);
        p.sort_unstable_by_key(|c| c.0);
        let top = p.iter().find(|c| c.0 == best).map_or(f32::NAN, |c| c.1);
        let t = if top.is_nan() { best as u32 } else { self.pick_from(best, top, &mut p, o) };
        self.cands = p;
        t
    }

    /// The candidates buffer `Engine::candidates` fills.
    pub fn candidates_buf(&mut self) -> &mut Vec<(usize, f32)> {
        &mut self.cands
    }

    fn pick_from(&mut self, best: usize, top: f32, p: &mut Vec<(usize, f32)>, o: &Options) -> u32 {
        for v in p.iter_mut() {
            v.1 = ((v.1 - top) / o.temperature).exp();
        }
        p.sort_by(|a, b| b.1.total_cmp(&a.1));
        let total: f32 = p.iter().map(|v| v.1).sum();
        let mut kept = 0.0;
        let n = p.iter().position(|v| {
            kept += v.1;
            kept >= o.top_p * total
        });
        p.truncate(n.map_or(p.len(), |n| n + 1));
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        let mut r = (self.seed >> 40) as f32 / (1u64 << 24) as f32 * p.iter().map(|v| v.1).sum::<f32>();
        for &(i, v) in p.iter() {
            r -= v;
            if r <= 0.0 {
                return i as u32;
            }
        }
        best as u32
    }
}

#[derive(Default, Debug)]
pub struct Stats {
    pub prompt: usize,
    pub generated: usize,
    pub eos: bool,
    pub prompt_seconds: f64,
    pub seconds: f64,
}

/// Runs `prompt` (already templated) and streams the reply's bytes to `emit` until the end token or the limit.
/// A message's content: text and pictures (file bytes), in order.
pub enum Part {
    Text(String),
    Image(Vec<u8>),
}

fn hash(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// The chat prompt as tokens, with each picture encoded and standing in its place as image tokens between
/// <|vision_start|> and <|vision_end|> (as llama.cpp's mtmd lays out Qwen3-VL pictures). Text only gives exactly
/// `tokenizer.encode(&chat_prompt(..))`.
pub fn chat_tokens(engine: &mut Engine, vision: Option<&crate::vision::Vision>, tokenizer: &Tokenizer, messages: &[(String, Vec<Part>)]) -> Res<(Vec<u32>, Vec<ImageSpan>)> {
    let image_id = engine.model.int("qwen4exp.ple.image_token_id").ok().map(|v| v as u32);
    let thinking = engine.plain && !crate::flags::is("ADA_THINKING", "0");
    let (mut ids, mut spans) = (Vec::new(), Vec::new());
    let mut text = if thinking { String::new() } else { String::from(EFFORT_OFF) };
    for (role, parts) in messages {
        let (head, tail) = turn(role);
        text += &head;
        let last_text = parts.iter().rposition(|p| matches!(p, Part::Text(_)));
        for (i, part) in parts.iter().enumerate() {
            match part {
                Part::Text(t) => {
                    // a reply's text is trimmed at its ends, as the template does
                    let t = if role == "assistant" {
                        let t = if i == 0 { t.trim_start() } else { t.as_str() };
                        if Some(i) == last_text { t.trim_end() } else { t }
                    } else {
                        t.as_str()
                    };
                    text += t
                }
                Part::Image(bytes) => {
                    let image_id = image_id.ok_or("this model reads text only")?;
                    let v = vision.ok_or("this server reads text only: start it with ADA_MMPROJ set to the mmproj file")?;
                    text += "<|vision_start|>";
                    ids.extend(tokenizer.encode(&text)?);
                    text.clear();
                    let (rgb, w, h) = v.prepare(bytes)?;
                    let pic = engine.encode_image(v, &rgb, w, h)?;
                    let start = ids.len();
                    ids.extend(std::iter::repeat_n(image_id, pic.nx * pic.ny));
                    spans.push(ImageSpan { start, nx: pic.nx, ny: pic.ny, hash: hash(bytes), embd: pic.embd, pos0: 0 });
                    text += "<|vision_end|>";
                }
            }
        }
        text += tail;
    }
    text += if thinking { REPLY_THINK } else { REPLY };
    ids.extend(tokenizer.encode(&text)?);
    Ok((ids, spans))
}

/// Runs two short chats (greedy and sampled) before serving, so the first real request does not pay the one-time
/// costs: kernels loaded on first use, first transfers and allocations. A saved system-prompt state is restored once
/// too. The engine is left empty with its saved state kept. ADA_NO_WARMUP=1 skips this.
pub fn warm_up(engine: &mut Engine, tokenizer: &Tokenizer) -> Res<()> {
    if crate::flags::has("ADA_NO_WARMUP") {
        return Ok(());
    }
    let started = Instant::now();
    let prompt = tokenizer.encode(&chat_prompt(&[("user".into(), "Say hello.".into())]))?;
    for temperature in [0.0, 0.7] {
        let o = Options { max_tokens: 3, temperature, top_p: 0.8, mtp: false };
        engine.reset()?;
        // Synthetic requests must not decay or retrain the on-disk expert profile.
        generate_inner(engine, tokenizer, &prompt, Vec::new(), &o, &mut |_| true, false)?;
    }
    if let Some(s) = engine.saved.take() {
        let restored = engine.restore(&s);
        engine.saved = Some(s);
        restored?;
    }
    engine.reset()?;
    eprintln!("warmed up in {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
    Ok(())
}

/// As `generate`, for a prompt with pictures (see `chat_tokens`).
pub fn generate_with(engine: &mut Engine, tokenizer: &Tokenizer, prompt: &[u32], images: Vec<ImageSpan>, o: &Options, emit: &mut dyn FnMut(&str) -> bool) -> Res<Stats> {
    generate_inner(engine, tokenizer, prompt, images, o, emit, !crate::flags::is("ADA_FREEZE_PROFILE", "1"))
}

fn generate_inner(engine: &mut Engine, tokenizer: &Tokenizer, prompt: &[u32], images: Vec<ImageSpan>, o: &Options,
                  emit: &mut dyn FnMut(&str) -> bool, save_profile: bool) -> Res<Stats> {
    // Reuse the state if the new prompt continues the conversation already in it, pictures included.
    // The previous check lent a stage-free batch. A follow-up prompt may
    // need a full staging buffer even when it contains only a few tokens.
    engine.end_prompt();
    let draft_valid = engine.mtp.as_ref().is_none_or(|m| m.valid);
    let mut keep = engine.tokens.len();
    let snapshots = !crate::flags::has("ADA_NO_SNAPSHOT");
    let fed = |list: &[ImageSpan]| -> Vec<(usize, u64)> { list.iter().filter(|s| s.start < keep).map(|s| (s.start, s.hash)).collect() };
    let same_pictures = fed(&engine.images) == fed(&images);
    let mut images = images;
    // P24/P112: a saved prompt prefix (exact repeat or extension) beats conversation and system-prompt restoration.
    let mut prefix_match = if snapshots && images.is_empty() { engine.prefix_match(prompt) } else { None };
    let mut prefix_logits = None;
    if let Some(m) = prefix_match {
        match engine.restore_prefix() {
            Ok(l) => {
                prefix_logits = Some(l);
                eprintln!("prefix reuse: {m} prompt tokens restored");
            }
            Err(e) => {
                // Incompatible state: fall back to a full prefill from a clean engine.
                eprintln!("prefix reuse rejected ({e}); full prefill");
                prefix_match = None;
                engine.reset()?;
                keep = 0;
            }
        }
    }
    if prefix_match.is_none() {
        // How much of the prompt the saved system-prompt state already holds: when it holds more than the engine (an
        // empty engine after a start or a reset continues every prompt), restoring it beats continuing.
        let saved_len = engine.saved.as_ref()
            .filter(|s| snapshots && s.tokens.len() < prompt.len() && prompt.starts_with(&s.tokens))
            .map_or(0, |s| s.tokens.len());
        if draft_valid && keep >= saved_len && keep < prompt.len() && prompt.starts_with(&engine.tokens) && same_pictures {
            // the pictures already fed keep their positions
            for s in images.iter_mut() {
                if let Some(old) = engine.images.iter().find(|o| o.start == s.start && o.hash == s.hash) {
                    s.pos0 = old.pos0;
                }
            }
            engine.images = images;
        } else {
            // a new conversation: from the saved state after its system prompt if it is the same one, else from nothing
            match engine.saved.take() {
                Some(s) if snapshots && s.tokens.len() < prompt.len() && prompt.starts_with(&s.tokens) => {
                    engine.restore(&s)?;
                    engine.saved = Some(s);
                }
                saved => {
                    engine.saved = saved;
                    engine.reset()?;
                }
            }
            engine.images = images;
        }
    }
    let from = engine.tokens.len();
    let mut logits = vec![0f32; engine.vocab];
    let mut sampler = Sampler::new();
    live(|m| {
        m.total = prompt.len() - from;
        m.show(format!("prefill  0/{} tokens  |  {} cached  |  context {}", m.total, from, engine.context));
    });
    let mut stats = Stats { prompt: prompt.len() - from, ..Stats::default() };
    let start = Instant::now();
    // ADA_KPROF_PROMPT=1: kernel times of the prompt, per token
    let prompt_timing = crate::flags::has("ADA_KPROF_PROMPT");
    crate::cuda::KERNEL_TIMING.store(prompt_timing, std::sync::atomic::Ordering::Relaxed);
    if from < prompt.len() {
        // The start of the first user turn: the state there (the system prompts) is saved for the next conversation. Only
        // worth it for a real system prompt (b >= 64 below): the template's own effort line is about 10 tokens.
        let user = tokenizer.encode("<|im_start|>user")?;
        let boundary = if engine.images.is_empty() { prompt.windows(user.len()).position(|w| w == &user[..]) } else { None };
        match boundary {
            Some(b) if snapshots && b > from && b >= 64 && b <= engine.window && b < prompt.len() && engine.saved.as_ref().is_none_or(|s| s.tokens[..] != prompt[..b]) => {
                feed(engine, &prompt[from..b], &mut logits)?;
                let s = engine.snapshot()?;
                engine.save_snapshot(&s);
                engine.saved = Some(s);
                feed(engine, &prompt[b..], &mut logits)?;
            }
            _ => feed(engine, &prompt[from..], &mut logits)?,
        }
    } else if let Some(l) = prefix_logits {
        logits = l;
    }
    if let Some(m) = &mut engine.mtp { m.valid = o.mtp; }
    stats.prompt_seconds = start.elapsed().as_secs_f64();
    engine.save_prefix(&logits);
    if prompt_timing {
        crate::cuda::KERNEL_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
        let (times, busy) = crate::cuda::kernel_times()?;
        let n = stats.prompt.max(1) as f64;
        eprintln!("prompt: {:.1} us per token, of which GPU kernels {:.1} us", stats.prompt_seconds * 1e6 / n, busy * 1e3 / n);
        let laps: Vec<String> = crate::prefill::CPU_NS.iter().map(|c| format!("{:.1}", c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e3 / n)).collect();
        eprintln!("  CPU per token (us): wait for the last layer, cache lookups, prefetch, tables: {}", laps.join(" / "));
        {
            use std::sync::atomic::Ordering::Relaxed;
            let s: Vec<u64> = crate::cache::SSD_NS.iter().map(|c| c.swap(0, Relaxed)).collect();
            eprintln!("  expert tiers per token: waiting for a stage half {:.0} us, parallel reads {:.0} us, queueing copies {:.0} us; {:.0} KB read from files, {:.0} KB copied from pinned RAM", s[0] as f64 / 1e3 / n, s[1] as f64 / 1e3 / n, s[2] as f64 / 1e3 / n, s[3] as f64 / 1e3 / n, s[4] as f64 / 1e3 / n);
        }
        {
            use std::sync::atomic::Ordering::Relaxed;
            let mb = crate::ple_io::READ_BYTES.swap(0, Relaxed) as f64 / 1e6;
            eprintln!("  per-layer embeddings: {mb:.1} MB read directly ({:.1} KB per token)", mb * 1e3 / n);
        }
        for (name, count, ms) in times.iter().take(30) {
            eprintln!("  {name:24} {:8.0} launches {:7.2} us per token", *count as f64, ms * 1e3 / n);
        }
    }
    let start = Instant::now();
    let timing = crate::flags::has("ADA_KPROF");
    crate::cuda::KERNEL_TIMING.store(timing, std::sync::atomic::Ordering::Relaxed);
    let mut pending = Vec::new();
    // A character can span tokens: only whole ones are passed on.
    let trace = crate::flags::has("ADA_MTP_STATS");
    let mut token_us = Vec::new();
    let mut say = |t: u32, pending: &mut Vec<u8>| -> bool {
        if trace { token_us.push(start.elapsed().as_micros() as u64); }
        pending.extend(tokenizer.decode(&[t]));
        let whole = match std::str::from_utf8(pending) {
            Ok(_) => pending.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => pending.len(),
        };
        if whole > 0 {
            let text = String::from_utf8_lossy(&pending[..whole]).into_owned();
            pending.drain(..whole);
            return emit(&text);
        }
        true
    };
    let counters = |e: &Engine| {
        let c = &e.cache;
        [c.hits, c.misses, c.evictions, c.transfer_bytes, c.union_experts, c.unions,
         c.decode_splits, c.decode_cpu, c.decode_cpu_ns,
         c.pf_requested, c.pf_transferred, c.pf_used, c.pf_wasted, c.pf_bytes, c.pf_budget_cut]
    };
    let initial = counters(engine);
    let greedy = o.temperature <= 0.0 && crate::flags::is("ADA_GPU_GREEDY", "1");
    // Even if a check accepts every remaining draft, the following target
    // prediction must never consume a token beyond the context limit.
    let max_tokens = o.max_tokens.min(engine.context.saturating_sub(prompt.len()));
    let copy = engine.verifier.is_some() && engine.mtp.is_none() && o.temperature <= 0.;
    let use_mtp = (engine.mtp.is_some() || copy) && o.mtp;
    live(|m| {
        m.last = Instant::now();
        m.show(format!("prefill  {} tokens  {:.1} tok/s  |  decode  {}", stats.prompt,
            stats.prompt as f64 / stats.prompt_seconds.max(1e-9), if use_mtp { "speculative" } else { "plain" }));
    });
    if use_mtp {
        // MTP: draft up to ADA_MTP_DRAFTS (default 3) tokens after `next`, read them all with it in one pass of the
        // main model, keep the drafts the main model itself picks, and carry on from its own choice after the last kept
        // one (see engine/mtp.rs). The text is what plain decoding gives.
        // ADA_MTP_DRAFTS fixes how many; by default it follows how often drafts have been kept lately (1 to 3)
        let fixed: Option<usize> = crate::flags::var("ADA_MTP_DRAFTS").and_then(|v| v.parse().ok()).map(|v: usize| v.clamp(1, 3));
        // ADA_SPEC: how many drafts to make. Default "cost" (learns which draft count pays, measured best on
        // 2026-12-16: 43.9/38.4/42.5 tok/s against 39.7/33.3/36.4 for "rate"); "rate" follows the recent keep rate;
        // "lookup" and "hybrid" add copies from the prompt.
        let spec = std::env::var("ADA_SPEC").unwrap_or_else(|_| "cost".into());
        // P115: opt-in confidence-calibrated controller ("cal"), greedy only.
        let conf = greedy && fixed.is_none() && spec == "cal";
        let cost = fixed.is_none() && matches!(spec.as_str(), "cost" | "hybrid" | "cal");
        let lookup = copy || (fixed.is_none() && matches!(spec.as_str(), "lookup" | "hybrid"));
        let mut controller = crate::spec::Controller::default();
        // Use only the committed context and the request limit. Arm zero
        // keeps MTP history valid for subsequent turns and cache reuse.
        let dispatch = crate::flags::is("ADA_TIERED_POLICY", "1")
            && engine.tokens.len() > engine.window && !crate::flags::has("ADA_SPEC_MIN");
        let budget = greedy && cost && !lookup && !copy && !conf && !crate::flags::has("ADA_EXPERIMENTAL_DFLASH")
            && (dispatch || crate::flags::is("ADA_VERIFY_BUDGET", "1"));
        // P15: verified prompt continuations for long greedy MTP requests.
        // Preserve the normal depth controller for all other steps.
        let mut prompt_draft = (greedy && !copy && cost && !lookup && !conf && engine.tokens.len() > engine.window
            && match crate::flags::var("ADA_PROMPT_DRAFT") {
                // Short answers over large documents can reuse prompt spans.
                // Keep open-ended generation on the cost controller.
                Some("auto") => max_tokens <= 256 && engine.tokens.len() >= 65536,
                Some("1") => true,
                _ => false,
            }).then(|| crate::spec::PromptDraft::new(&engine.tokens));
        let (mut prompt_steps, mut prompt_sent, mut prompt_kept) = (0usize, 0usize, 0usize);
        let mut index = crate::spec::Lookup::default();
        let mut suffix = crate::spec::Suffix::default();
        // A short suffix often ends right before a new number or identifier.
        // Only speculate if there is enough evidence for a long copied span.
        let minimum = crate::flags::var("ADA_COPY_MIN")
            .and_then(|s| s.parse::<usize>().ok()).unwrap_or(12).clamp(4, 32);
        let smart = copy && crate::flags::is("ADA_COPY_MATCH", "1");
        let mut rate = 0.7f64;
        let mut scores = Vec::new();
        let mut times = [0f64; 3];
        let mut positions = [[0usize; 2]; 3];
        let mut depths = [0usize; 4];
        let mut rollback_ms = 0.0;
        let mut refill_ms = 0.0;
        let mut drafted = 0usize;
        let mut cal_last = 3usize;
        let (mut steps, mut kept_total, loop_start) = (0usize, 0usize, Instant::now());
        let mut next = sampler.pick(&logits, o);
        'gen: while stats.generated < max_tokens {
        live(|m| m.decode(stats.generated, start));
            stats.generated += 1;
            if next == engine.eos() {
                stats.eos = true;
                // This EOS is fed without the draft layer or final expert.
                if let Some(m) = &mut engine.mtp { m.valid = false; }
                engine.step(next, None)?;
                break;
            }
            if !say(next, &mut pending) || stats.generated >= max_tokens || engine.tokens.len() + 1 >= engine.context {
                break;
            }
            let want = fixed.unwrap_or(if rate > 0.85 { 3 } else if rate > 0.7 { 2 } else { 1 });
            let t0 = Instant::now();
            let before = engine.cache.misses;
            let pos = engine.tokens.len();
            let room = (max_tokens - stats.generated).min(engine.context - pos - 1);
            let candidates = if let Some(d) = &mut prompt_draft { d.predict(&engine.tokens, next, room, engine.eos()) }
                else if smart { suffix.predict(&engine.tokens, next, room, engine.eos(), minimum) }
                else if lookup { index.predict(&engine.tokens, next, room, engine.eos()) }
                else { vec![] };
            let from_prompt = prompt_draft.is_some() && !candidates.is_empty();
            let mut cal_probs: Vec<f32> = Vec::new();
            let mut cal_drafts: Vec<u32> = Vec::new();
            let mut cal_arm: Option<usize> = None;
            if conf && !from_prompt {
                // Draft only as many as the controller's last choice unless probing, so the
                // extra drafting for confidence collection is not paid on every step.
                let wantk = if controller.probing() { 3 } else { cal_last.clamp(1, 3) };
                let maxk = wantk.min(room);
                if maxk == 0 {
                    cal_arm = Some(0);
                } else {
                    engine.mtp_ring(pos, 0, maxk + 1, false)?;
                    let (mut d, mut p) = engine.mtp_drafts_conf(next, maxk)?;
                    let arm = controller.choose_conf(&p, false);
                    d.truncate(arm);
                    p.truncate(arm);
                    if arm > 0 { cal_last = arm; }
                    cal_drafts = d;
                    cal_probs = p;
                    cal_arm = Some(arm);
                }
            }
            let arm = if let Some(a) = cal_arm { a }
                else if from_prompt { crate::spec::LOOKUP }
                else if budget && dispatch && max_tokens <= 256 { 0 }
                else if budget { controller.budget(dispatch) }
                else if cost { controller.choose(!candidates.is_empty()) }
                else if lookup { if candidates.is_empty() { 0 } else { crate::spec::LOOKUP } }
                else { want };
            if arm == 0 {
                // ADA_PLAIN_CHECK (default on): a plain step of MTP decoding runs as a 1-token check (the check's kernels,
                // its missed experts on the CPU), then fills the draft layer's row as a lookup step does
                let choice = if greedy && !copy && plain_check() {
                    let mut ids = [0u32; 4];
                    engine.mtp_check(&[next], &mut scores, Some(&mut ids))?;
                    let prev = engine.mtp.as_ref().expect("MTP on").h_prev.ptr;
                    engine.mtp_fill(next, prev, pos)?;
                    engine.mtp_set_h(engine.verifier.as_ref().expect("verification on").hk.ptr)?;
                    ids[0]
                } else {
                    let c = if greedy { engine.greedy_step(next)? } else {
                        engine.sample_step(next, &mut sampler, o, &mut logits)?
                    };
                    if !copy { engine.mtp_advance(next)?; }
                    c
                };
                if !copy {
                    engine.gpu.sync()?;
                    controller.observe(0, 0, t0.elapsed().as_secs_f64()*1000., engine.cache.misses-before, pos);
                }
                steps += 1;
                depths[0] += 1;
                next = choice;
                continue;
            }
            let from_lookup = arm == crate::spec::LOOKUP;
            let proposed = if from_lookup { candidates.len() } else { arm.min(room) };
            if cal_arm.is_none() {
                engine.mtp_ring(pos, 0, proposed + 1, false)?;
            }
            let drafts = if cal_arm.is_some() { cal_drafts }
                else if from_lookup { candidates }
                else { engine.mtp_drafts(next, arm.min(room), greedy)? };
            let t1 = Instant::now();
            let tokens: Vec<u32> = std::iter::once(next).chain(drafts.iter().copied()).collect();
            let mut ids = [0u32; 4];
            engine.mtp_check(&tokens, &mut scores, greedy.then_some(&mut ids))?;
            let t2 = Instant::now();
            times[0] += (t1 - t0).as_secs_f64();
            times[1] += (t2 - t1).as_secs_f64();
            steps += 1;
            let p = engine.tokens.len() - tokens.len();
            // drafts kept while the main model picks them; then its own choice
            let mut a = 0;
            let mut pick = |i: usize| if greedy { ids[i] } else { sampler.pick(&scores[i*engine.vocab..(i+1)*engine.vocab], o) };
            let mut choice = pick(0);
            // (a check may have dropped trailing drafts: only those with scores can be kept)
            let usable = drafts.len().min(engine.check_rows.clamp(1, tokens.len()) - 1);
            while a < usable && choice == drafts[a] && drafts[a] != engine.eos() {
                a += 1;
                choice = pick(a);
            }
            drafted += drafts.len();
            depths[drafts.len()] += 1;
            for (i, p) in positions.iter_mut().enumerate().take(drafts.len()) {
                p[0] += 1;
                p[1] += usize::from(a > i);
            }
            let rollback = Instant::now();
            engine.mtp_back(a + 1, tokens.len())?;
            if trace { engine.gpu.sync()?; }
            rollback_ms += rollback.elapsed().as_secs_f64() * 1000.0;
            let refill = Instant::now();
            if !copy {
                let hk = engine.verifier.as_ref().expect("verification enabled").hk.ptr;
                if from_lookup {
                    let prev = engine.mtp.as_ref().expect("on").h_prev.ptr;
                    engine.mtp_fill(next, prev, p)?;
                }
                // the draft layer's cache at the kept drafts' positions, from the main model's h before each
                for i in 0..a {
                    engine.mtp_fill(drafts[i], hk + (i * 8192 * 4) as u64, p + 1 + i)?;
                }
                engine.mtp_set_h(hk + (a * 8192 * 4) as u64)?;
            }
            if trace || cost { engine.gpu.sync()?; }
            if from_prompt {
                prompt_steps += 1;
                prompt_sent += drafts.len();
                prompt_kept += a;
                if let Some(d) = &mut prompt_draft { d.observe(a); }
            } else if cost && (from_lookup || arm <= room) {
                if conf {
                    controller.observe_conf(arm, a, t0.elapsed().as_secs_f64()*1000., engine.cache.misses-before, pos, &cal_probs);
                } else {
                    controller.observe(arm, a, t0.elapsed().as_secs_f64()*1000., engine.cache.misses-before, pos);
                }
            }
            refill_ms += refill.elapsed().as_secs_f64() * 1000.0;
            kept_total += a;
            // a kept draft counts 1, the first rejected one 0
            for i in 0..usable.min(a + 1) {
                rate = 0.9 * rate + 0.1 * if i < a { 1.0 } else { 0.0 };
            }
            if let Some(m) = engine.mtp.as_mut() {
                m.accepted += a as u64;
            }
            times[2] += t2.elapsed().as_secs_f64();
            for &d in &drafts[..a] {
                stats.generated += 1;
                if !say(d, &mut pending) || stats.generated >= max_tokens {
                    break 'gen;
                }
            }
            next = choice;
        }
        if trace {
            eprintln!("ADA_STEP {}", serde_json::json!({
                "prompt_steps":prompt_steps, "prompt_sent":prompt_sent, "prompt_kept":prompt_kept,
                "prefix_attempted_kept":positions, "depths":depths, "steps":steps,
                "accepted":kept_total, "drafts":drafted, "draft_ms":times[0]*1000.,
                "verify_ms":times[1]*1000., "rollback_ms":rollback_ms, "refill_ms":refill_ms,
                "elapsed_ms":loop_start.elapsed().as_secs_f64()*1000., "generated":stats.generated
            }));
            {
                let n = steps.max(1) as f64;
                eprintln!("MTP: {} drafts, {} kept ({:.0}%); this reply {steps} steps, {:.2} tokens a step", drafted, kept_total, 100.0 * kept_total as f64 / drafted.max(1) as f64, 1.0 + kept_total as f64 / n);
                eprintln!("MTP per step (ms): {:.2} in all, drafts {:.2}, check {:.2}, keep and refill {:.2}", loop_start.elapsed().as_secs_f64() * 1e3 / n, times[0] * 1e3 / n, times[1] * 1e3 / n, times[2] * 1e3 / n);
                use std::sync::atomic::Ordering::Relaxed;
                let laps: Vec<String> = crate::prefill::CPU_NS.iter().map(|c| format!("{:.2}", c.swap(0, Relaxed) as f64 / 1e6 / n)).collect();
                let (mi, hi) = (crate::prefill::SMALL_MISSES.swap(0, Relaxed), crate::prefill::SMALL_HITS.swap(0, Relaxed));
                let skipped = crate::prefill::TAIL_SKIPPED.swap(0, Relaxed);
                if let Some(line) = crate::engine::hybrid::report(n) {
                    eprintln!("  {line}");
                }
                eprintln!("  check CPU per step (ms): wait for router, route, cache lookups (incl. sending misses), launch: {}; expert matrices missed {:.1} of {:.1} per step; ADA_TAIL_SKIP left out {:.1} experts per step", laps[..4].join(" / "), mi as f64 / n, (mi + hi) as f64 / n, skipped as f64 / n);
            }
        }
    }
    let mut selected = None;
    while !use_mtp && stats.generated < max_tokens {
        live(|m| m.decode(stats.generated, start));
        let t = selected.take().unwrap_or_else(|| sampler.pick(&logits, o));
        stats.generated += 1;
        if t == engine.eos() {
            stats.eos = true;
            engine.step(t, None)?;
            break;
        }
        if !say(t, &mut pending) { break; }
        if stats.generated < max_tokens && engine.tokens.len() + 1 < engine.context {
            selected = Some(if greedy { engine.greedy_step(t)? } else { engine.sample_step(t, &mut sampler, o, &mut logits)? });
        } else {
            break;
        }
    }
    stats.seconds = start.elapsed().as_secs_f64();
    live(|m| {
        m.show(format!("done  |  prefill {} @ {:.1} tok/s  |  decode {} @ {:.1} tok/s  |  {:.2}s",
            stats.prompt, stats.prompt as f64 / stats.prompt_seconds.max(1e-9),
            stats.generated, stats.generated as f64 / stats.seconds.max(1e-9), m.start.elapsed().as_secs_f64()));
        m.complete = true;
    });
    if trace {
        eprintln!("ADA_TOKENS {}", serde_json::json!({"offset_us":token_us}));
        let mut delta = counters(engine);
        for (d, before) in delta.iter_mut().zip(initial) { *d -= before; }
        eprintln!("ADA_CACHE {}", serde_json::json!({
            "hits":delta[0], "misses":delta[1], "evictions":delta[2],
            "expert_h2d_bytes":delta[3], "union_experts":delta[4], "unions":delta[5],
            "slots":engine.cache.slots(), "extra":engine.cache.extra(), "usable":engine.cache.usable(),
            "pipelined_layers":delta[6], "cpu_ranks":delta[7], "cpu_rank_ns":delta[8],
            "cpu_ema_ns":engine.cache.sched_cpu_ema_ns, "layer_ema_ns":engine.cache.sched_layer_ema_ns,
            "cpu_samples":engine.cache.sched_cpu_samples, "layer_samples":engine.cache.sched_layer_samples,
            "pf_requested":delta[9], "pf_transferred":delta[10], "pf_used":delta[11], "pf_wasted":delta[12],
            "pf_bytes":delta[13], "pf_budget_cut":delta[14], "pf_pending":engine.cache.pending_prefetch()
        }));
    }
    if timing {
        crate::cuda::KERNEL_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
        let (times, busy) = crate::cuda::kernel_times()?;
        let n = stats.generated.max(1) as f64;
        eprintln!("decode: {:.2} ms per token, of which GPU kernels {:.2} ms", stats.seconds * 1e3 / n, busy / n);
        for (name, count, ms) in times.iter().take(30) {
            eprintln!("  {name:24} {:6.1} launches {:6.3} ms per token", *count as f64 / n, ms / n);
        }
    }
    if engine.guess_slots > 0 && crate::flags::has("ADA_GUESS") {
        eprintln!("fetched ahead: {}", engine.cache.prefetched);
        eprintln!("next-layer guess: {:.1}% of experts in the top 8, {:.1}% in the top 12", 100.0 * engine.guess_right as f64 / engine.guess_slots as f64, 100.0 * engine.guess_right12 as f64 / engine.guess_slots as f64);
    }
    // Expert usage, for warming the cache at the next start; failing to save it changes nothing else.
    if save_profile {
        if let Err(e) = engine.save_profile() {
            eprintln!("could not save the expert profile: {e}");
        }
    }
    if crate::flags::has("ADA_LAUNCHES") {
        use std::sync::atomic::Ordering::Relaxed;
        let (n, ns) = (crate::cuda::LAUNCHES.load(Relaxed), crate::cuda::LAUNCH_NS.load(Relaxed));
        let tokens = (stats.prompt + stats.generated) as f64;
        eprintln!("{:.0} launches per token, {:.2} ms of CPU time in them per token", n as f64 / tokens, ns as f64 / 1e6 / tokens);
        eprintln!("expert handoff per token: waiting for router scores {:.2} ms, choosing and launching {:.2} ms", crate::cuda::TIMES[0].load(Relaxed) as f64 / 1e6 / tokens, crate::cuda::TIMES[1].load(Relaxed) as f64 / 1e6 / tokens);
    }
    if crate::profile::on() {
        crate::profile::report(stats.prompt + stats.generated);
    }
    Ok(stats)
}

/// Qwen's chat format with thinking switched off.
pub fn chat_prompt(messages: &[(String, String)]) -> String {
    chat_prompt_for(false, messages)
}

pub fn chat_prompt_for(thinking: bool, messages: &[(String, String)]) -> String {
    let mut p = if thinking { String::new() } else { String::from(EFFORT_OFF) };
    for (role, content) in messages {
        let (head, tail) = turn(role);
        p += &head;
        p += if role == "assistant" { content.trim() } else { content };
        p += tail;
    }
    p + if thinking { REPLY_THINK } else { REPLY }
}

/// The model's own template (tokenizer.chat_template) with thinking off begins with this system line ...
const EFFORT_OFF: &str = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
/// ... and ends with the reply's header, its think block already closed.
const REPLY: &str = "<|im_start|>assistant\n<think></think>";

/// Qwen3.6 thinking-on reply header: the model writes its reasoning before closing the block.
const REPLY_THINK: &str = "<|im_start|>assistant\n\x3cthink\x3e\n";

/// The text before and after a message's content in that template.
fn turn(role: &str) -> (String, &'static str) {
    match role {
        "assistant" => ("<|im_start|>assistant\n<think></think>".to_string(), "<|im_end|>\n"),
        "tool" => ("<|im_start|>tool\n".to_string(), "\n<|im_end|>\n"),
        "developer" => ("<|im_start|>system\n".to_string(), "<|im_end|>\n"),
        r => (format!("<|im_start|>{r}\n"), "<|im_end|>\n"),
    }
}

pub fn run_prompt(path: &str, prompt: &str, o: &Options, raw: bool, pictures: &[String]) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let tokenizer = Tokenizer::load(&model)?;
    let start = Instant::now();
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    eprintln!("model loaded in {:.1} s; expert cache {} slots", start.elapsed().as_secs_f64(), engine.cache.slots());
    let (ids, spans) = if pictures.is_empty() {
        let thinking = engine.plain && !crate::flags::is("ADA_THINKING", "0");
        let text = if raw { prompt.to_string() } else { chat_prompt_for(thinking, &[("user".into(), prompt.into())]) };
        (tokenizer.encode(&text)?, Vec::new())
    } else {
        let path = crate::vision::Vision::path().ok_or("set ADA_MMPROJ to the mmproj file to read pictures")?;
        let vision = crate::vision::Vision::open(&path)?;
        let mut parts: Vec<Part> = pictures.iter().map(|p| std::fs::read(p).map(Part::Image)).collect::<std::io::Result<_>>()?;
        parts.push(Part::Text(prompt.to_string()));
        let started = Instant::now();
        let built = chat_tokens(&mut engine, Some(&vision), &tokenizer, &[("user".into(), parts)])?;
        eprintln!("{} picture(s), {} image tokens, encoded in {:.2} s", built.1.len(), built.1.iter().map(ImageSpan::len).sum::<usize>(), started.elapsed().as_secs_f64());
        built
    };
    let stats = generate_with(&mut engine, &tokenizer, &ids, spans, o, &mut |t| {
        print!("{t}");
        std::io::stdout().flush().is_ok()
    })?;
    println!();
    eprintln!(
        "prompt {} tokens, {:.1} tok/s; generated {} tokens, {:.1} tok/s; expert cache hits {:.1}%",
        stats.prompt,
        stats.prompt as f64 / stats.prompt_seconds,
        stats.generated,
        stats.generated as f64 / stats.seconds,
        100.0 * engine.cache.hits as f64 / (engine.cache.hits + engine.cache.misses).max(1) as f64
    );
    Ok(())
}

/// ADA_PLAIN_CHECK (default on; 0 = off): plain steps of greedy MTP decoding run as 1-token checks (see the decode loop).
fn plain_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::flags::is("ADA_PLAIN_CHECK", "0")) && crate::engine::hybrid::on()
}

/// Prompt pieces shorter than this go one token at a time (ADA_STEP_BELOW).
fn step_below() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::flags::var("ADA_STEP_BELOW").and_then(|v| v.parse().ok()).unwrap_or(4))
}

/// Feeds a prompt, in blocks where there is enough of it, and leaves the scores after its last token in `logits`.
fn feed(engine: &mut Engine, prompt: &[u32], logits: &mut [f32]) -> Res<()> {
    engine.prompt_end = engine.tokens.len() + prompt.len();
    engine.feeding = [&engine.tokens[..], prompt].concat();
    engine.feed_block = engine.prompt_block(engine.prompt_end);
    if crate::flags::has("ADA_P26_TRACE") {
        eprintln!("P26_TRACE feed tokens={} prompt={} feed_block={} prompt_end={} cache_slots={} lendable_mib={}",
            engine.tokens.len(), prompt.len(), engine.feed_block, engine.prompt_end, engine.cache.slots(), engine.cache.lendable() >> 20);
    }
    let done = feed_blocks(engine, prompt, logits);
    engine.feeding.clear();
    done?;
    if crate::flags::has("ADA_AUDIT") {
        let layers = &engine.layers;
        let (checked, bad) = engine.cache.audit(engine.gpu, engine.model, |il, m| &layers[il].experts[m])?;
        eprintln!("audit after the prompt: {bad} of {checked} cached expert matrices differ from their source");
    }
    crate::lcdump::next_file();
    // the reply decodes with the attention ring's unused rows lent to the expert cache
    engine.kv_lend()
}

fn feed_blocks(engine: &mut Engine, prompt: &[u32], logits: &mut [f32]) -> Res<()> {
    let mut blocks = prompt.chunks(engine.feed_block).peekable();
    while let Some(block) = blocks.next() {
        let last = blocks.peek().is_none();
        if crate::flags::has("ADA_P26_TRACE") {
            eprintln!("P26_TRACE block pos={} len={} last={} feed_block={}", engine.tokens.len(), block.len(), last, engine.feed_block);
        }
        // A handful of tokens are quicker one at a time: a block fetches nearly every expert of every layer. Pictures
        // always go through blocks (their positions are 3-D).
        let at = engine.tokens.len();
        let picture = (at..at + block.len()).any(|k| engine.image_at(k).is_some());
        if block.len() < step_below() && !picture && engine.mtp.is_none() {
            for (i, &t) in block.iter().enumerate() {
                engine.step(t, (last && i + 1 == block.len()).then_some(&mut logits[..]))?;
            }
        } else {
            engine.prefill_block(block, last.then_some(&mut logits[..]))?;
        }
        live(|m| {
            m.done += block.len();
            if m.due() {
                m.show(format!("prefill  {}/{} tokens  {:.1} tok/s", m.done, m.total,
                    m.done as f64 / m.start.elapsed().as_secs_f64()));
            }
        });
    }
    engine.end_prompt();
    Ok(())
}

/// Teacher-force a fixed sequence, comparing the same positions even after
/// a greedy choice would diverge. Create a baseline only on explicit request.
pub fn check_scores(path: &str, dir: &str, file: &str) -> Res<()> {
    use std::io::Read;
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let mut e = Engine::load(&gpu, &model, context(), cache_bytes())?;
    let tokens: Vec<u32> = floats(&format!("{dir}/tokens.bin"))?.iter().map(|v| v.to_bits()).collect();
    let llama = floats(&format!("{dir}/39-result_output.bin"))?;
    let new = crate::flags::is("ADA_RECORD_SCORES", "1");
    let mut fp = if new {
        std::fs::File::create_new(file)?
    } else { std::fs::File::open(file)? };
    let mut raw = vec![0u8; e.vocab*4];
    let mut scores = vec![0f32; e.vocab];
    let batch = if e.verifier.is_some() { 4 } else { 1 };
    let mut pos = 0;
    for block in tokens.chunks(batch) {
        if batch > 1 && block.len() > 1 {
            e.mtp_check(block, &mut scores, None)?;
        } else {
            scores.resize(e.vocab, 0.);
            e.step(block[0], Some(&mut scores))?;
        }
        for row in scores.chunks_exact(e.vocab) {
            if new {
                for (v, b) in row.iter().zip(raw.chunks_exact_mut(4)) {
                    b.copy_from_slice(&v.to_le_bytes());
                }
                fp.write_all(&raw)?;
            } else {
                fp.read_exact(&mut raw)?;
                let r: Vec<_> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                println!("SCORE {pos} {}", crate::head_check::compare(&r, row));
            }
            pos += 1;
            if pos == tokens.len() {
                println!("LLAMA {}", crate::head_check::compare(&llama[llama.len()-e.vocab..], row));
            }
        }
    }
    if pos != tokens.len() { return Err("incomplete score sequence".into()); }
    Ok(())
}

type ReplayEntry = (usize, Vec<f32>, Vec<u32>);

fn replay_pass(engine: &mut Engine<'_>, snapshot: &crate::engine::Snapshot, greedy: bool, min_p: Option<Option<f32>>, suffix_shift: u32) -> Res<Vec<ReplayEntry>> {
    let n = engine.vocab;
    engine.restore(snapshot)?;
    let mut out = Vec::new();
    let mut scores = Vec::new();
    for (i, kept) in [1usize, 2, 3, 1, 3, 1, 2, 1, 1, 1].into_iter().enumerate() {
        let pos = engine.tokens.len();
        engine.mtp_ring(pos, 0, 4, false)?;
        let mut tokens = [512 + i as u32, 123, 456, 789];
        let drafts = if engine.mtp.is_some() { engine.mtp_drafts_mode(tokens[0], 3, greedy, min_p)? } else { vec![] };
        if suffix_shift != 0 {
            for t in &mut tokens[kept..] { *t += suffix_shift; }
        }
        engine.mtp_check(&tokens, &mut scores, None)?;
        let prefix = scores[..kept * n].to_vec();
        if !prefix.iter().all(|v| v.is_finite()) {
            return Err("nonfinite verification scores".into());
        }
        out.push((kept, prefix, drafts.clone()));
        engine.mtp_back(kept, 4)?;
        if engine.mtp.is_none() { continue; }
        let hk = engine.verifier.as_ref().unwrap().hk.ptr;
        for (j, &t) in tokens[1..kept].iter().enumerate() {
            engine.mtp_fill(t, hk + (j * 8192 * 4) as u64, pos + 1 + j)?;
        }
        engine.mtp_set_h(hk + ((kept - 1) * 8192 * 4) as u64)?;
    }
    Ok(out)
}

fn compare_replay(reference: &[ReplayEntry], other: &[ReplayEntry], label: &str) -> Res<()> {
    if reference.len() != other.len() {
        return Err(format!("{label}: pass length differs {} vs {}", reference.len(), other.len()).into());
    }
    for (i, ((kept, expected, expected_drafts), (kept2, got, got_drafts))) in reference.iter().zip(other).enumerate() {
        if kept != kept2 || expected.len() != got.len() {
            return Err(format!("{label}: shape differs at step {i}").into());
        }
        let errors = expected.iter().zip(got).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        if errors == 0 {
            println!("  {label} step {i} pos-kept {kept}: logits changed 0/{}; drafts {got_drafts:?} vs expected {expected_drafts:?}", expected.len());
        } else {
            let (mut max_abs, mut sum_abs, mut nonfinite) = (0f32, 0f64, 0usize);
            for (a, b) in expected.iter().zip(got) {
                if !a.is_finite() || !b.is_finite() { nonfinite += 1; }
                let d = (a - b).abs();
                if d.is_finite() { max_abs = max_abs.max(d); sum_abs += d as f64; }
            }
            let top = |v: &[f32]| -> Vec<usize> {
                let mut ix: Vec<usize> = (0..v.len()).collect();
                ix.sort_by(|&a, &b| v[b].total_cmp(&v[a]).then(a.cmp(&b)));
                ix.truncate(5);
                ix
            };
            let (te, tg) = (top(expected), top(got));
            let overlap = te.iter().filter(|x| tg.contains(x)).count();
            let margin = |v: &[f32], t: &[usize]| -> Option<(usize, f32, f32)> {
                if t.len() >= 2 { Some((t[0], v[t[0]], v[t[0]] - v[t[1]])) } else { None }
            };
            println!("  {label} step {i} pos-kept {kept}: logits changed {errors}/{} max_abs {max_abs:.6e} mean_abs {:.6e} nonfinite {nonfinite} top1_equal {} top5_overlap {overlap}/5 top1/margin expected {:?} got {:?}; drafts {got_drafts:?} vs expected {expected_drafts:?}",
                expected.len(), sum_abs / expected.len() as f64, te.first() == tg.first(), margin(expected, &te), margin(got, &tg));
        }
        if errors != 0 {
            return Err(format!("{label}: replay differed at kept {kept} ({errors} logits)").into());
        }
        if got_drafts != expected_drafts {
            return Err(format!("{label}: drafts differed at kept {kept} ({got_drafts:?} vs {expected_drafts:?})").into());
        }
    }
    Ok(())
}

/// Run two continuations with identical committed tokens and different rejected
/// suffixes. Keep kernel shapes fixed so any change in logits is observable.
/// Test policies are always matched on both sides; production confidence gating is
/// tested explicitly (strict early stop, ungated GPU vs host argmax, greedy/non-greedy).
pub fn check_replay(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    let m = engine.verifier.as_ref().ok_or("enable verification and ADA_TIERED_MTP=1")?;
    let n = engine.vocab;
    let mut ties = vec![f32::NEG_INFINITY; 4*n];
    ties[n+3] = 0.;
    ties[2*n-1] = -0.;
    ties[2*n+256] = f32::NAN;
    ties[3*n-1] = f32::NAN;
    ties[3*n+1] = 8.;
    ties[4*n-2] = 8.;
    m.logitsk.write(0, &ties)?;
    let mut ids = [0u32; 4];
    engine.argmax(m.logitsk.ptr, &mut ids)?;
    for (row, &id) in ties.chunks_exact(n).zip(&ids) {
        if crate::select::reference(row) != id as usize {
            return Err(format!("GPU argmax order mismatch: {ids:?}").into());
        }
    }
    println!("GPU tie, signed zero, NaN and infinity cases passed: {ids:?}");
    println!("replay flags: ADA_DRAFT_MIN_P={} ADA_HYBRID={} ADA_HYBRID_PCIE={} ADA_HYBRID_STABLE={} ADA_LEND_CHECK={}",
        crate::flags::var("ADA_DRAFT_MIN_P").unwrap_or("default(0.5)"),
        crate::flags::var("ADA_HYBRID").unwrap_or("default(on)"),
        crate::flags::var("ADA_HYBRID_PCIE").unwrap_or("default(0.15)"),
        crate::flags::var("ADA_HYBRID_STABLE").unwrap_or("default(0)"),
        crate::flags::var("ADA_LEND_CHECK").unwrap_or("default"));
    let start = engine.window - 2;
    if start + 32 > context() {
        return Err("use ADA_CONTEXT=8192 ADA_BLOCK=1024 ADA_WINDOW=2560".into());
    }
    let tokenizer = Tokenizer::load(&model)?;
    let mut prompt = tokenizer.encode(&" river stone garden".repeat(start))?;
    prompt.truncate(start);
    let mut logits = vec![0.; n];
    feed(&mut engine, &prompt, &mut logits)?;
    let snapshot = engine.snapshot()?;
    if engine.mtp.is_some() {
        engine.restore(&snapshot)?;
        let gpu_args = engine.mtp_drafts_mode(512, 3, true, Some(None))?;
        engine.restore(&snapshot)?;
        let host_args = engine.mtp_drafts_mode(512, 3, false, None)?;
        println!("argmax control (gating off both sides): greedy GPU {gpu_args:?}, host select {host_args:?}");
        if gpu_args != host_args {
            return Err(format!("GPU/host draft argmax mismatch: {gpu_args:?} vs {host_args:?}").into());
        }
        engine.restore(&snapshot)?;
        let ungated = engine.mtp_drafts_mode(512, 3, true, Some(None))?;
        engine.restore(&snapshot)?;
        let strict = engine.mtp_drafts_mode(512, 3, true, Some(Some(0.9999)))?;
        println!("confidence gating control: ungated {ungated:?}, strict(0.9999) {strict:?}");
        if strict.len() > 1 || !ungated.starts_with(&strict) {
            return Err(format!("confidence gating did not stop after first draft/prefix: ungated {ungated:?}, strict {strict:?}").into());
        }
    }
    let cases: [(&str, bool, Option<Option<f32>>); 3] = [
        ("greedy_configured", true, None),
        ("greedy_ungated", true, Some(None)),
        ("non_greedy", false, None),
    ];
    for (name, greedy, min_p) in cases {
        println!("case {name}:");
        let r1 = replay_pass(&mut engine, &snapshot, greedy, min_p, 0)?;
        let r2 = replay_pass(&mut engine, &snapshot, greedy, min_p, 0)?;
        compare_replay(&r1, &r2, &format!("{name}/same-suffix-repeat"))?;
        let r3 = replay_pass(&mut engine, &snapshot, greedy, min_p, 2000)?;
        compare_replay(&r1, &r3, &format!("{name}/changed-rejected-suffix"))?;
        if let Some((_, _, drafts)) = r1.iter().find(|(k, _, _)| *k == 3) {
            println!("  {name} full-acceptance kept3 control passed; drafts {drafts:?}");
        } else {
            return Err(format!("{name}: full-acceptance kept3 control missing").into());
        }
    }
    println!("replay controls passed (matched policies, rollback, argmax, gating, full acceptance)");
    Ok(())
}

/// The block path must leave the same state and give the same scores as one token at a time.
pub fn check_prefill(path: &str, text: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let tokenizer = Tokenizer::load(&model)?;
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    let ids = tokenizer.encode(&chat_prompt(&[("user".into(), text.into())]))?;
    let (mut one, mut block) = (vec![0f32; engine.vocab], vec![0f32; engine.vocab]);
    let start = Instant::now();
    for (i, &t) in ids.iter().enumerate() {
        engine.step(t, (i + 1 == ids.len()).then_some(&mut one[..]))?;
    }
    let slow = start.elapsed().as_secs_f64();
    let probe = ids[ids.len() - 1];
    let mut one_after = vec![0f32; engine.vocab];
    engine.step(probe, Some(&mut one_after))?;
    engine.reset()?;
    // Two calls, so the second starts from state the first left behind.
    let cut = ids.len() / 2 + 3;
    let timing = crate::flags::has("ADA_KPROF");
    crate::cuda::KERNEL_TIMING.store(timing, std::sync::atomic::Ordering::Relaxed);
    let (misses0, ahead0) = (engine.cache.misses, engine.cache.prefetched);
    let start = Instant::now();
    let mut unused = vec![0f32; engine.vocab];
    feed(&mut engine, &ids[..cut], &mut unused)?;
    feed(&mut engine, &ids[cut..], &mut block)?;
    let fast = start.elapsed().as_secs_f64();
    println!("expert matrices sent to the GPU for the blocks: {} on demand, {} ahead (of 30720)", engine.cache.misses - misses0, engine.cache.prefetched - ahead0);
    if timing {
        crate::cuda::KERNEL_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
        let (times, busy) = crate::cuda::kernel_times()?;
        let n = ids.len() as f64;
        println!("blocks: {:.3} ms per token, GPU kernels {:.3}", fast * 1e3 / n, busy / n);
        for (name, count, ms) in times.iter().take(30) {
            println!("  {name:24} {:8.1} launches {:6.3} ms per token", *count as f64, ms / n);
        }
        let cpu: Vec<String> = crate::prefill::CPU_NS.iter().map(|c| format!("{:.3}", c.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6 / n)).collect();
        println!("CPU ms per token: wait/router wait {}, lookups/routing {}, prefetch/lookups {}, -/prefetch {}, per-layer embedding {}", cpu[0], cpu[1], cpu[2], cpu[3], cpu[4]);
    }
    if crate::profile::on() {
        crate::profile::report(ids.len());
    }
    let mut block_after = vec![0f32; engine.vocab];
    engine.step(probe, Some(&mut block_after))?;
    let top = |l: &[f32]| {
        let mut i: Vec<usize> = (0..l.len()).collect();
        i.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        i.truncate(5);
        i
    };
    println!("{} tokens: one at a time {slow:.2} s, in blocks {fast:.2} s ({:.0} tok/s)", ids.len(), ids.len() as f64 / fast);
    for (label, a, b) in [("after the prompt", &one, &block), ("one token later", &one_after, &block_after)] {
        let bytes: Vec<_> = b.iter().flat_map(|v| v.to_le_bytes()).collect();
        println!("{label} block logits hash: {:016x}", hash(&bytes));
        let norm = a.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        println!("{label}: scores differ by {:.1e}; top five {:?} and {:?}", distance(a, b) / norm, top(a), top(b));
    }
    Ok(())
}

/// Cost of one pass over n tokens through the block path, against single tokens, after a warm prompt.
pub fn pass_cost(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let tokenizer = Tokenizer::load(&model)?;
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    let ids = tokenizer.encode(&chat_prompt(&[("user".into(), "Write a detailed story about a lighthouse keeper.".into())]))?;
    let mut logits = vec![0f32; engine.vocab];
    feed(&mut engine, &ids, &mut logits)?;
    // generate a little so the cache reflects decoding
    let mut sampler = Sampler::new();
    let o = Options { max_tokens: 1, temperature: 0.0, top_p: 1.0, mtp: false };
    let mut next = sampler.pick(&logits, &o);
    for _ in 0..64 {
        engine.step(next, Some(&mut logits))?;
        next = sampler.pick(&logits, &o);
    }
    let reps = 24;
    let start = Instant::now();
    for _ in 0..reps {
        engine.step(next, Some(&mut logits))?;
        next = sampler.pick(&logits, &o);
    }
    let single = start.elapsed().as_secs_f64() / reps as f64;
    println!("single token: {:.2} ms", single * 1e3);
    let timing = crate::flags::has("ADA_KPROF");
    for n in 2..=4 {
        crate::cuda::KERNEL_TIMING.store(timing && n == 2, std::sync::atomic::Ordering::Relaxed);
        let start = Instant::now();
        for _ in 0..reps / 2 {
            let block: Vec<u32> = (0..n).map(|_| next).collect();
            engine.prefill_block(&block, Some(&mut logits))?;
            next = sampler.pick(&logits, &o);
        }
        engine.end_prompt();
        let t = start.elapsed().as_secs_f64() / (reps / 2) as f64;
        println!("pass over {n} tokens: {:.2} ms = {:.2} single tokens", t * 1e3, t / single);
        if timing && n == 2 {
            crate::cuda::KERNEL_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
            let (times, busy) = crate::cuda::kernel_times()?;
            let passes = (reps / 2) as f64;
            println!("  GPU kernels {:.2} ms per pass", busy / passes);
            for (name, count, ms) in times.iter().take(22) {
                println!("  {name:24} {:6.1} launches {:6.3} ms per pass", *count as f64 / passes, ms / passes);
            }
        }
    }
    Ok(())
}

/// Cost of real MTP checks of 1 to 4 tokens (drafts from the draft layer, accepted as in decoding) against a plain
/// greedy step, after a warm prompt and some decoding; with ADA_KPROF the kernels of each width.
pub fn check_cost(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let tokenizer = Tokenizer::load(&model)?;
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    if engine.verifier.is_none() || engine.mtp.is_none() { return Err("needs ADA_MTP=1".into()); }
    // ADA_COST_PROMPT_FILE: a long prompt from a file (then a story request after it)
    let text = match std::env::var("ADA_COST_PROMPT_FILE") {
        Ok(f) => format!("{}\n\nNow write a detailed story about a lighthouse keeper.", std::fs::read_to_string(f)?),
        Err(_) => std::env::var("ADA_COST_PROMPT").unwrap_or_else(|_| "Write a detailed story about a lighthouse keeper.".into()),
    };
    let ids = tokenizer.encode(&chat_prompt(&[("user".into(), text)]))?;
    let mut logits = vec![0f32; engine.vocab];
    feed(&mut engine, &ids, &mut logits)?;
    let mut sampler = Sampler::new();
    let o = Options { max_tokens: 1, temperature: 0.0, top_p: 1.0, mtp: true };
    let mut next = sampler.pick(&logits, &o);
    let plain = |engine: &mut Engine, next: &mut u32, reps: usize| -> Res<f64> {
        engine.gpu.sync()?;
        let start = Instant::now();
        for _ in 0..reps {
            let c = engine.greedy_step(*next)?;
            engine.mtp_advance(*next)?;
            *next = c;
        }
        engine.gpu.sync()?;
        Ok(start.elapsed().as_secs_f64() * 1e3 / reps as f64)
    };
    plain(&mut engine, &mut next, 48)?;
    let reps: usize = crate::flags::var("ADA_COST_REPS").and_then(|v| v.parse().ok()).unwrap_or(32);
    let timing = crate::flags::has("ADA_KPROF");
    let single = plain(&mut engine, &mut next, reps)?;
    println!("plain step (greedy + draft-layer fill): {single:.2} ms");
    let mut scores = Vec::new();
    for round in 0..2 {
        for n in 1..=4usize {
            let (mut check_ms, mut draft_ms, mut kept, mut width) = (0.0, 0.0, 0usize, 0usize);
            let _ = crate::engine::hybrid::report(1.0);
            crate::cuda::GAPS.store(round == 1 && crate::flags::has("ADA_GAPS"), std::sync::atomic::Ordering::Relaxed);
            let _ = crate::cuda::gap_report();
            if timing && round == 1 { let _ = crate::cuda::kernel_times(); crate::cuda::KERNEL_TIMING.store(true, std::sync::atomic::Ordering::Relaxed); }
            for _ in 0..reps {
                let pos = engine.tokens.len();
                engine.mtp_ring(pos, 0, n, false)?;
                let t0 = Instant::now();
                let drafts = if n > 1 { engine.mtp_drafts(next, n - 1, true)? } else { vec![] };
                engine.gpu.sync()?;
                let t1 = Instant::now();
                let tokens: Vec<u32> = std::iter::once(next).chain(drafts.iter().copied()).collect();
                let mut ids4 = [0u32; 4];
                engine.mtp_check(&tokens, &mut scores, Some(&mut ids4))?;
                engine.gpu.sync()?;
                draft_ms += (t1 - t0).as_secs_f64() * 1e3;
                check_ms += t1.elapsed().as_secs_f64() * 1e3;
                width += tokens.len();
                let mut a = 0;
                let mut choice = ids4[0];
                while a < drafts.len() && choice == drafts[a] { a += 1; choice = ids4[a]; }
                kept += a + 1;
                engine.mtp_back(a + 1, tokens.len())?;
                let hk = engine.verifier.as_ref().unwrap().hk.ptr;
                for (i, &d) in drafts[..a].iter().enumerate() {
                    engine.mtp_fill(d, hk + (i * 8192 * 4) as u64, pos + 1 + i)?;
                }
                engine.mtp_set_h(hk + (a * 8192 * 4) as u64)?;
                next = choice;
            }
            let r = reps as f64;
            if round == 1 {
                println!("check width {n} (mean {:.2} tokens): check {:.2} ms = {:.2} plain steps, drafts {:.2} ms, {:.2} tokens kept a step",
                    width as f64 / r, check_ms / r, check_ms / r / single, draft_ms / r, kept as f64 / r);
                if let Some(line) = crate::engine::hybrid::report(r) { println!("  {line}"); }
                if crate::flags::has("ADA_GAPS") {
                    let names = ["", "add+combine", "mix/attn/router/shared", "host round trip", "hit experts", "wait CPU", "", "", "", "between checks", "check tail"];
                    let parts: Vec<String> = crate::cuda::gap_report()?.iter().map(|(t, ms)| format!("{} {:.2}", names.get(*t as usize).unwrap_or(&"?"), ms / r)).collect();
                    println!("  GPU ms per step ending at: {}", parts.join(", "));
                }
            }
            if timing && round == 1 {
                crate::cuda::KERNEL_TIMING.store(false, std::sync::atomic::Ordering::Relaxed);
                let (times, busy) = crate::cuda::kernel_times()?;
                println!("  main-stream GPU kernels {:.2} ms per step (drafts included)", busy / r);
                for (name, count, ms) in times.iter().take(28) {
                    println!("  {name:24} {:6.1} launches {:6.3} ms per step", *count as f64 / r, ms / r);
                }
            }
        }
    }
    Ok(())
}

/// One matrix of each format, timed single-token and for n tokens.
pub fn mv_bench(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    // "{l}" stands for every layer that has the tensor: they run one after another, so the weights come from DRAM as in
    // decoding (one matrix alone would sit in the 32 MB L2).
    let default = "blk.{l}.attn_qkv_gate.weight,blk.{l}.ssm_beta_alpha.weight,blk.{l}.ssm_out.weight,blk.{l}.attn_q.weight,blk.{l}.attn_k.weight,blk.{l}.attn_output.weight,blk.{l}.indexer.q_proj.weight,blk.{l}.ffn_gate_inp.weight,blk.{l}.ffn_gate_shexp.weight,blk.{l}.ffn_down_shexp.weight,blk.{l}.ffn_gate_inp_shexp.weight,blk.{l}.hc_attn_down_inject.weight,blk.{l}.hc_attn_up.weight,output.weight";
    let list = std::env::var("ADA_MV_NAMES").unwrap_or_else(|_| default.into());
    let x = crate::cuda::Mem::new(8 * 12288 * 4)?;
    let xs: Vec<f32> = (0..8 * 12288).map(|i| ((i * 7919 % 1000) as f32 - 500.0) * 1e-4).collect();
    x.write(0, &xs)?;
    let out = crate::cuda::Mem::new(8 * 248320 * 4)?;
    for pattern in list.split(',') {
        let names: Vec<String> = if pattern.contains("{l}") {
            (0..crate::engine::LAYERS).map(|l| pattern.replace("{l}", &l.to_string())).filter(|n| model.tensors.contains_key(n)).take(30).collect()
        } else if model.tensors.contains_key(pattern) { vec![pattern.to_string()] } else { vec![] };
        if names.is_empty() { continue; }
        let mats: Vec<crate::weights::Matrix> = names.iter().map(|n| crate::weights::Matrix::load(&gpu, &model, model.tensor(n)?)).collect::<Res<_>>()?;
        let t = model.tensor(&names[0])?;
        let k = mats.len() as f64;
        let reps = (200.0 / k).ceil() as usize;
        let time = |f: &dyn Fn(&crate::weights::Matrix) -> Res<()>| -> Res<f64> {
            for m in &mats { f(m)?; }
            gpu.sync()?;
            let start = Instant::now();
            for _ in 0..reps { for m in &mats { f(m)?; } }
            gpu.sync()?;
            Ok(start.elapsed().as_secs_f64() / (reps as f64 * k) * 1e6)
        };
        let single = time(&|m| m.mul(x.ptr, out.ptr))?;
        let many: Vec<f64> = [1, 2, 3, 4].iter().map(|&n| time(&|m| m.mul_many(x.ptr, m.cols, out.ptr, n))).collect::<Res<_>>()?;
        let gbs = model.data(t).len() as f64 / single / 1e3;
        // a checksum of the 4-input result, to compare kernel variants
        mats[0].mul_many(x.ptr, mats[0].cols, out.ptr, 4)?;
        let mut o = vec![0f32; 4 * mats[0].rows];
        out.read(&mut o)?;
        let bits: Vec<u8> = o.iter().flat_map(|v| v.to_le_bytes()).collect();
        println!("{:36} x{:<2} {:?} {}x{}: single {single:7.1} us ({gbs:4.0} GB/s), n=1 {:7.1}, n=2 {:7.1}, n=3 {:7.1}, n=4 {:7.1}  [{:016x}]",
            pattern, mats.len(), t.kind, mats[0].rows, mats[0].cols, many[0], many[1], many[2], many[3], hash(&bits));
    }
    Ok(())
}

/// The next-token distribution after a captured prompt, against llama.cpp's (tools/refdump.cpp): KL divergence and the
/// top choices, for the prompt fed one token at a time and in blocks.
pub fn check_llama(path: &str, dir: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    let tokens: Vec<u32> = floats(&format!("{dir}/tokens.bin"))?.iter().map(|f| f.to_bits()).collect();
    let theirs = floats(&format!("{dir}/39-result_output.bin"))?;
    let theirs = &theirs[theirs.len() - engine.vocab..];
    let soft = |l: &[f32]| -> Vec<f64> {
        let top = l.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
        let e: Vec<f64> = l.iter().map(|&v| (v as f64 - top).exp()).collect();
        let s: f64 = e.iter().sum();
        e.into_iter().map(|v| v / s).collect()
    };
    let top = |l: &[f32]| {
        let mut i: Vec<usize> = (0..l.len()).collect();
        i.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        i.truncate(5);
        i
    };
    let p = soft(theirs);
    let mut logits = vec![0f32; engine.vocab];
    for way in ["one token at a time", "in blocks"] {
        engine.reset()?;
        if way == "in blocks" {
            feed(&mut engine, &tokens, &mut logits)?;
        } else {
            for (i, &t) in tokens.iter().enumerate() {
                engine.step(t, (i + 1 == tokens.len()).then_some(&mut logits[..]))?;
            }
        }
        let q = soft(&logits);
        let kl: f64 = p.iter().zip(&q).filter(|(a, _)| **a > 0.0).map(|(a, b)| a * (a / b.max(1e-30)).ln()).sum();
        println!("{} tokens {way}: KL(llama.cpp || ada) {kl:.4}; top five {:?}, llama.cpp {:?}", tokens.len(), top(&logits), top(theirs));
    }
    Ok(())
}

fn floats(path: &str) -> Res<Vec<f32>> {
    let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn distance(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>().sqrt()
}

/// Gives every layer llama.cpp's input for each token and compares what each half of the layer computes.
pub fn verify(path: &str, dir: &str) -> Res<()> {
    const WIDE: usize = 8192;
    let gpu = Gpu::new()?;
    let model = Model::open(path)?;
    let mut engine = Engine::load(&gpu, &model, context(), cache_bytes())?;
    // the comparison filters on the experts each token chose, which only the CPU-routed path reports
    engine.gpu_route = false;
    let tokens: Vec<u32> = floats(&format!("{dir}/tokens.bin"))?.iter().map(|f| f.to_bits()).collect();
    let n = tokens.len();
    let want: Vec<Vec<f32>> = (0..40).map(|il| floats(&format!("{dir}/{il}-l_last.bin"))).collect::<Res<_>>()?;
    let chosen: Vec<Vec<u8>> = (0..40).map(|il| std::fs::read(format!("{dir}/{il}-ffn_moe_topk.bin"))).collect::<Result<_, _>>()?;
    let (mut slots, mut flipped) = (0usize, 0usize);
    let mut halves = vec![[0f64; 2]; 40];
    let mut block = vec![0f32; 2048];
    let blocks: Vec<[Vec<f32>; 2]> = (0..40)
        .map(|il| {
            let first = if il % 4 == 3 { "attn_output" } else { "linear_attn_out" };
            Ok([floats(&format!("{dir}/{il}-{first}.bin"))?, floats(&format!("{dir}/{il}-ffn_out.bin"))?])
        })
        .collect::<Res<_>>()?;
    let mut logits = vec![0f32; engine.vocab];
    for (t, &token) in tokens.iter().enumerate() {
        engine.embed(token)?;
        for il in 0..40 {
            if il > 0 {
                engine.set_residual(&want[il - 1][t * WIDE..][..WIDE])?;
            }
            for half in 0..2 {
                if half == 0 {
                    engine.sequence_half(il)?;
                } else {
                    engine.expert_half(il)?;
                }
                let theirs = &blocks[il][half];
                let here = theirs.len() / 2048;
                if t + here < n {
                    continue;
                }
                let row = t + here - n;
                // Where the router's near-ties fell the other way, the two sides ran different experts.
                if half == 1 {
                    let agree = chosen[il][row * 32..][..32]
                        .chunks_exact(4)
                        .filter(|b| engine.chosen.contains(&(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)))
                        .count();
                    slots += 8;
                    flipped += 8 - agree;
                    if agree < 8 {
                        continue;
                    }
                }
                engine.block(&mut block)?;
                let target = &theirs[row * 2048..][..2048];
                halves[il][half] = halves[il][half].max(distance(&block, target) / distance(target, &[0.0; 2048]).max(1e-9));
            }
        }
    }
    engine.logits(&mut logits)?;
    let mut bad = false;
    for (il, [sequence, experts]) in halves.iter().enumerate() {
        let kind = if il % 4 == 3 { "attention" } else { "deltanet" };
        let ok = *sequence < 0.1 && *experts < 0.1;
        bad |= !ok;
        println!("layer {il:2} {kind:9}: sequence half off {sequence:.1e}, expert half off {experts:.1e} {}", if ok { "ok" } else { "FAIL" });
    }
    println!("router: {} of {slots} expert slots matched llama.cpp ({flipped} near-ties fell the other way)", slots - flipped);
    let theirs = floats(&format!("{dir}/39-result_output.bin"))?;
    let theirs = &theirs[theirs.len() - engine.vocab..];
    let top = |l: &[f32]| {
        let mut i: Vec<usize> = (0..l.len()).collect();
        i.sort_by(|&a, &b| l[b].total_cmp(&l[a]));
        i.truncate(5);
        i
    };
    println!("next-token scores: ada top five {:?}, llama.cpp {:?}", top(&logits), top(theirs));
    if bad {
        return Err("some layers differ from llama.cpp".into());
    }
    Ok(())
}

/// Speed and accuracy of experts computed on the CPU (src/cpu.rs) for a few layers.
pub fn cpu_bench(path: &str) -> Res<()> {
    let model = Model::open(path)?;
    let mut seed = 12345u64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..2048).map(|_| rand()).collect();
    let q = crate::cpu::quantize(&x);
    // each format alone, against f64 sums over the rounded input itself: only the kernel's own error remains
    let xr: Vec<f64> = (0..2048).map(|i| q.q[i] as f64 * q.d[i / 256] as f64).collect();
    let mut seen = std::collections::HashSet::new();
    for layer in 0..40 {
        for m in ["gate", "up", "down"] {
            let t = model.tensor(&format!("blk.{layer}.ffn_{m}_exps.weight"))?;
            if t.shape[0] != 2048 || !seen.insert(t.kind) || !crate::cpu::integer(t.kind) {
                continue;
            }
            let size = t.bytes / t.shape[2];
            let data = &model.data(t)[size..][..size];
            let mut out = vec![0f32; t.shape[1]];
            let start = Instant::now();
            crate::cpu::rows(t.kind, data, 2048, &q, 0, &mut out);
            let took = start.elapsed().as_secs_f64();
            let mut w = vec![0f32; t.shape[1] * 2048];
            crate::quant::decode(t.kind, data, &mut w);
            let (mut diff, mut norm) = (0f64, 0f64);
            for (r, o) in w.chunks_exact(2048).zip(&out) {
                let want: f64 = r.iter().zip(&xr).map(|(&a, &b)| a as f64 * b).sum();
                diff += (*o as f64 - want).powi(2);
                norm += want * want;
            }
            println!("{:?} (layer {layer} {m}): error {:.1e}, one thread {:.2} GB/s", t.kind, (diff / norm).sqrt(), size as f64 / took / 1e9);
        }
    }
    for threads in [1usize, 4, 6, 8, 12] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        let (mut total, mut bytes, mut count) = (0f64, 0usize, 0usize);
        let mut worst = 0f64;
        for layer in [0usize, 5, 10, 20, 30, 39] {
            let t: Vec<&crate::gguf::Tensor> = ["gate", "up", "down"].iter().map(|m| model.tensor(&format!("blk.{layer}.ffn_{m}_exps.weight"))).collect::<Res<_>>()?;
            for e in [3usize, 77, 200] {
                let slice = |t: &crate::gguf::Tensor| {
                    let size = t.bytes / t.shape[2];
                    &model.data(t)[e * size..][..size]
                };
                let mats = [(t[0].kind, slice(t[0])), (t[1].kind, slice(t[1])), (t[2].kind, slice(t[2]))];
                let mut out = vec![0f32; 2048];
                crate::cpu::expert(&pool, mats, &q, &mut out);
                let start = Instant::now();
                for _ in 0..5 {
                    crate::cpu::expert(&pool, mats, &q, &mut out);
                }
                total += start.elapsed().as_secs_f64() / 5.0;
                bytes += mats.iter().map(|m| m.1.len()).sum::<usize>();
                count += 1;
                if threads == 1 {
                    // f64 reference from decoded weights and the unrounded input
                    let dec = |(k, d): (crate::quant::Kind, &[u8]), n: usize| {
                        let mut w = vec![0f32; n];
                        crate::quant::decode(k, d, &mut w);
                        w
                    };
                    let (gw, uw, dw) = (dec(mats[0], 512 * 2048), dec(mats[1], 512 * 2048), dec(mats[2], 2048 * 512));
                    let mv = |w: &[f32], v: &[f64], cols: usize| -> Vec<f64> { w.chunks_exact(cols).map(|r| r.iter().zip(v).map(|(&a, &b)| a as f64 * b).sum()).collect() };
                    let xv: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                    let (g, u) = (mv(&gw, &xv, 2048), mv(&uw, &xv, 2048));
                    let h: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
                    let want = mv(&dw, &h, 512);
                    let (mut diff, mut norm) = (0f64, 0f64);
                    for (a, b) in out.iter().zip(&want) {
                        diff += (*a as f64 - b).powi(2);
                        norm += b * b;
                    }
                    worst = worst.max((diff / norm).sqrt());
                    if layer == 0 && e == 3 {
                        println!("types: gate {:?}, up {:?}, down {:?}", mats[0].0, mats[1].0, mats[2].0);
                    }
                }
            }
        }
        println!(
            "{threads:2} threads: {:.1} us per expert ({:.1} GB/s){}",
            total / count as f64 * 1e6,
            bytes as f64 / total / 1e9,
            if threads == 1 { format!(", worst relative error vs exact {worst:.1e}") } else { String::new() }
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The GPU's short list (any order) gives exactly the token the full logits give, for the same seed.
    #[test]
    fn candidates_pick_like_full_logits() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut rand = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32
        };
        for case in 0..200 {
            let n = 1000 + case * 37;
            let logits: Vec<f32> = (0..n).map(|i| rand() * 30.0 - 10.0 + if i % 97 == 0 { 8.0 } else { 0.0 }).collect();
            let o = Options { max_tokens: 1, temperature: [0.3, 0.7, 1.0, 1.5][case % 4], top_p: [1.0, 0.95, 0.8, 0.5][case % 4], mtp: false };
            let seed = 12345 + case as u64 * 2;
            let mut full = Sampler { seed, cands: Vec::new() };
            let want = full.pick(&logits, &o);
            let best = crate::select::best(&logits);
            let cut = logits[best] - Sampler::range(&o);
            let mut short = Sampler { seed, cands: Vec::new() };
            // as the GPU writes them: filtered, in an arbitrary order
            let buf = short.candidates_buf();
            buf.extend(logits.iter().enumerate().filter(|(_, &l)| l > cut).map(|(i, &l)| (i, l)).rev());
            let len = buf.len();
            buf.rotate_left(len / 3);
            assert_eq!(short.pick_candidates(best, &o), want, "case {case}");
            assert_eq!(short.seed, full.seed);
        }
    }

    #[test]
    fn replay_compare_requires_exact_logits_and_drafts() {
        let base: Vec<ReplayEntry> = vec![(1, vec![1.0, -0.0, 3.5], vec![9, 10, 11]), (3, vec![0.5; 6], vec![7])];
        assert!(compare_replay(&base, &base.clone(), "same").is_ok());
        let mut logits = base.clone();
        logits[0].1[1] = 0.0; // +0.0 vs -0.0 differs by bits
        assert!(compare_replay(&base, &logits, "signed-zero").is_err());
        let mut drafts = base.clone();
        drafts[0].2.truncate(2); // strict: never truncate to the shorter list
        assert!(compare_replay(&base, &drafts, "short-drafts").is_err());
        let mut extra = base.clone();
        extra[1].2.push(8);
        assert!(compare_replay(&base, &extra, "extra-draft").is_err());
    }
}

// Per-request telemetry. Only the HTTP handler installs a scope, never CLI runs or warm-up.
thread_local! {
    static LIVE: std::cell::RefCell<Option<Meter>> = const { std::cell::RefCell::new(None) };
}
pub(crate) struct Serving;
struct Meter {
    start: Instant, last: Instant, total: usize, done: usize, tty: bool, complete: bool,
}
fn live(f: impl FnOnce(&mut Meter)) {
    LIVE.with(|s| { if let Some(m) = s.borrow_mut().as_mut() { f(m); } });
}
impl Serving {
    pub(crate) fn begin() -> Self {
        use std::io::IsTerminal;
        if !crate::flags::is("ADA_LIVE_STATS", "0") {
            let now = Instant::now();
            LIVE.with(|s| s.replace(Some(Meter {
                start: now, last: now, total: 0, done: 0, tty: std::io::stderr().is_terminal(), complete: false,
            })));
        }
        Self
    }
}
impl Drop for Serving {
    fn drop(&mut self) {
        if let Some(m) = LIVE.with(|s| s.take()) {
            if m.tty { eprintln!(); }
            if !m.complete { eprintln!("ada | request interrupted"); }
        }
    }
}
impl Meter {
    fn due(&mut self) -> bool {
        if self.last.elapsed().as_millis() < if self.tty { 500 } else { 1000 } { return false; }
        self.last = Instant::now();
        true
    }
    fn show(&self, text: String) {
        if self.tty { eprint!("\r\x1b[2Kada | {text}"); } else { eprintln!("ada | {text}"); }
    }
    fn decode(&mut self, n: usize, start: Instant) {
        if n > 0 && self.due() {
            self.show(format!("decode  {n} tokens  {:.1} tok/s  |  {:.1}s",
                n as f64 / start.elapsed().as_secs_f64(), start.elapsed().as_secs_f64()));
        }
    }
}
