//! Prompt processing: a block of tokens goes through each layer together, so that every weight is read once per
//! block rather than once per token. Leaves the same state behind as feeding the tokens one at a time.

use crate::cache::WORDS_BYTES;
use crate::cuda::{Arg, Event, Mem, Pinned, Res, Stream};
use crate::engine::{Engine, Layer, Mix, Mixer, CONV_RING, D, EPS, HC, LAYERS, PLE_RING, QSA_POOL, QSA_TOP, ROPE_BASE, WIDE};
use crate::quant;
use crate::weights::Matrix;

/// Queries whose QSA block scores are formed at once: their per-head dots and scores (5 floats per block) in about
/// 64 MB, 16 to 256.
fn qsa_chunk(context: usize) -> usize {
    ((64usize << 20) / (5 * 4 * (context / QSA_POOL).max(1))).clamp(16, 256) / 16 * 16
}

/// Experts of a prompt on the tensor cores (FP16 inputs and weights, FP32 sums), unless ADA_TC=0.
fn tensor_cores() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::flags::var("ADA_TC").map_or(true, |v| v != "0"))
}

/// Dense matrices of a prompt on the tensor cores too (FP16), unless ADA_TC=0 or ADA_DENSE32=1.
fn half_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| tensor_cores() && !crate::flags::has("ADA_DENSE32"))
}

/// Prompts at least this long put the expert cache back as it was when they end (`Engine::end_prompt`).
const REFILL_AFTER: usize = 8192;

/// ADA_REFILL_AFTER: prompts at least this long put back, at their end, the experts their buffers and passage evicted
/// (default REFILL_AFTER).
fn refill_after() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::flags::var("ADA_REFILL_AFTER").and_then(|v| v.parse().ok()).unwrap_or(REFILL_AFTER))
}

fn hgemm16() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::flags::has("ADA_HGEMM16"))
}

/// The largest prompt block (ADA_BLOCK, default 8192); `Engine::prompt_block` picks what fits.
pub fn block_size() -> usize {
    static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| crate::flags::var("ADA_BLOCK").and_then(|v| v.parse().ok()).map_or(8192, |v: usize| v.clamp(4, 8192)))
}

/// Per-token working vectors, one block's worth of each.
pub struct Batch {
    /// A decoded copy of the matrix being multiplied.
    weights: Mem,
    /// The same and the inputs in FP16, for the tensor cores.
    weights_half: Mem,
    inputs_half: Mem,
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
    jobs: Mem,
    /// Each token's 8 expert outputs before they are added up.
    parts: Mem,
    /// QSA: raw indexer keys (block x 128), indexer queries (block x 512), per-head dots and scores for a chunk of
    /// queries, and each query's kept blocks (block x QSA_TOP).
    qsa: Mem,
    /// Each (token, stream)'s RMS scale in the mixers.
    rstd: Mem,
    /// Past the GPU window: one layer's keys and values of every position up to the prompt's end, in FP16, staged from
    /// both tiers before its attention (empty otherwise).
    stage: Mem,
    /// Valid only between the verification launch and end_prompt. Either
    /// points into the verifier or borrows slots past the end of this batch.
    pub(crate) checkpoints: Option<u64>,
    /// Tokens the buffers hold.
    cap: usize,
    /// Positions the attention buffers reach (the prompt's end, rounded up), at most the context.
    ctx: usize,
}

fn prompt_arena(block: usize, stage: usize) -> (usize, usize) {
    let parts = block * 8 * 2048 * 4;
    let history = (block + 9) * WIDE * 4;
    ((parts + history).max(stage * 2048), parts)
}

#[test]
fn prompt_arena_covers_history_and_tiered_attention() {
    for block in [256, 2048, 4096, 8192] {
        for stage in [0, 65536, 131072, 262144] {
            let (size, offset) = prompt_arena(block, stage);
            assert_eq!(offset % 256, 0);
            assert!(offset >= block * 16384 * 4);
            assert!(size >= offset + (block + 9) * 8192 * 4);
            assert!(size >= stage * 2048);
            // Every compact view (parts, gate, history, h, stage) must fit and stay 256-byte aligned.
            assert_eq!(size % 256, 0);
            for (name, start, end) in [
                ("parts", 0usize, offset),
                ("gate", offset, offset + block * WIDE * 4),
                ("history", offset, offset + (block + 9) * WIDE * 4),
                ("h", offset, offset + block * 4096 * 4),
                ("stage", 0usize, stage * 2048),
            ] {
                assert_eq!(start % 256, 0, "{name} start alignment block {block} stage {stage}");
                assert!(start <= end && end <= size, "{name} outside compact batch: {start}..{end} > {size}");
            }
        }
    }
}

impl Batch {
    /// Bytes the buffers take for a given context.
    pub fn size(context: usize, block: usize, stage: usize) -> usize {
        let mut total = 0;
        Batch::build(context, block, stage, &mut |bytes| {
            total += bytes.next_multiple_of(256);
            Ok(Mem::view(0, bytes))
        })
        .expect("counting cannot fail");
        total
    }

    /// The buffers laid out from `base`, which must hold `size(context)` bytes.
    pub fn carve(context: usize, base: u64, block: usize, stage: usize) -> Batch {
        let mut at = base;
        Batch::build(context, block, stage, &mut |bytes| {
            let m = Mem::view(at, bytes);
            at += bytes.next_multiple_of(256) as u64;
            Ok(m)
        })
        .expect("carving cannot fail")
    }

    fn build(context: usize, block: usize, stage: usize, alloc: &mut dyn FnMut(usize) -> Res<Mem>) -> Res<Batch> {
        // Each token's 8 expert outputs. Never live at the same time as the experts' gate and up outputs (the fallback
        // kernels'), nor as a mixer's normed copy (the one-token-at-a-time path and the per-layer embeddings), which
        // therefore share its memory.
        // Prompt-only arena. Attention staging ends before either mixer
        // scratch or expert outputs are needed. The mixer gate is consumed
        // before convolution history or expert activations are written.
        // Keep verifier batches and their asynchronous CPU path separate.
        let compact = block >= 256 && crate::flags::is("ADA_PROMPT_ARENA", "1");
        let layout = prompt_arena(block, stage);
        let parts = alloc(if compact { layout.0 } else { block * 8 * 2048 * 4 })?;
        let scratch = parts.ptr + layout.1 as u64;
        let stage_base = parts.ptr;
        let parts = if compact { Mem::view(parts.ptr, layout.1) } else { parts };
        let half = (block * 4096 * 4) as u64;
        // a few tokens never expand a matrix (`mm` reads each weight once for all of them)
        let big = if block > 8 { 1 } else { 0 };
        Ok(Batch {
            weights: alloc(big * 2048 * 12288 * 4)?,
            weights_half: alloc(big * 2048 * 12288 * 2)?,
            inputs_half: alloc(block * 8192 * 2)?,
            res: alloc(block * (WIDE) * 4)?,
            xn: Mem::view(parts.ptr, block * WIDE * 4),
            lo: alloc(block * (260) * 4)?,
            gate: if compact { Mem::view(scratch, block * WIDE * 4) } else { alloc(block * WIDE * 4)? },
            mixed: alloc(block * (D) * 4)?,
            block: alloc(block * (D) * 4)?,
            wide: alloc(block * (WIDE) * 4)?,
            big: alloc(block * (12288) * 4)?,
            // the convolutions' history: 3 earlier rows for DeltaNet, 9 for the per-layer embeddings
            history: if compact { Mem::view(scratch, (block + 9) * WIDE * 4) } else { alloc((block + 9) * WIDE * 4)? },
            four: alloc(block * (4096) * 4)?,
            norm: alloc(block * (4096) * 4)?,
            gates: alloc(block * (64) * 4)?,
            keys: alloc(block * (512) * 4)?,
            logits: alloc(block * (256) * 4)?,
            g: Mem::view(parts.ptr, block * (8 * 512) * 4),
            u: Mem::view(parts.ptr + half, block * (8 * 512) * 4),
            // (at least the few-token expert union's 32 entries x 4 tokens)
            h: if compact { Mem::view(scratch, block * 4096 * 4) } else { alloc((block * 4096).max(32 * 4 * 512) * 4)? },
            moe: alloc(block * (D) * 4)?,
            sg: alloc(block * (512) * 4)?,
            su: alloc(block * (512) * 4)?,
            sd: alloc(block * (D) * 4)?,
            pick: alloc(block * (1) * 4)?,
            scores: alloc((block * 8).max(32 * 4) * 4)?,
            // job tables (at most 256 jobs), starts, and a pair per token and slot
            tables: alloc(7 * (256 + block * 8) * 8 + block * 8 * 4 + 64)?,
            // grouping on the GPU: ids, the layer's expert slots, job tables, starts and pairs (see `Jobs`)
            jobs: alloc(Jobs::new(block).bytes)?,
            parts,
            qsa: alloc(Qsa::new(block, context).bytes)?,
            stage: if compact { Mem::view(stage_base, stage * 2048) } else { alloc(stage * 2048)? },
            rstd: alloc(block * HC * 4)?,
            checkpoints: None,
            cap: block,
            ctx: context,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{balance, prompt_capacity};

    #[test]
    fn explicit_prompt_block_can_fit_between_default_sizes() {
        // A 16K prompt needs four passes at 5120, but only three at 5632.
        let default = prompt_capacity(8192, |n| n <= 5800);
        let requested = prompt_capacity(5632, |n| n <= 5800);
        assert_eq!(default, 5120);
        assert_eq!(requested, 5632);
        assert_eq!(16384usize.div_ceil(requested), 3);
        assert_eq!(prompt_capacity(5632, |n| n <= 5200), 5120);
        assert_eq!(prompt_capacity(5632, |n| n <= 4096), 4096);
        assert_eq!(prompt_capacity(8192, |_| true), 8192);
        assert_eq!(prompt_capacity(4, |_| true), 4);
    }

    #[test]
    fn capacities_and_pass_counts() {
        for cap in [4usize, 256, 512, 1024, 2048, 4096, 6144, 8192] {
            for n in 1..=262144 {
                let b = balance(n, cap);
                assert!(b > 0 && b <= cap);
                assert_eq!(n.div_ceil(b), n.div_ceil(cap));
            }
        }
        assert_eq!(balance(8193,8192),4352);
    }
}

/// Expert lookups of small blocks (MTP checks) that missed / hit the cache.
pub static SMALL_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Experts left out by ADA_TAIL_SKIP in MTP checks.
pub static TAIL_SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// ADA_TAIL_SKIP=R: the rank (1 to 7) from which a missed expert that every token of a check routes that low is skipped.
fn tail_skip() -> Option<usize> {
    static R: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *R.get_or_init(|| crate::flags::var("ADA_TAIL_SKIP").and_then(|v| v.parse().ok()).filter(|r| (1..8).contains(r)))
}
pub static SMALL_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// ADA_CHECK_AHEAD=M: experts of the next layer fetched ahead per layer of an MTP check (0 = off, the default).
fn check_ahead() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| crate::flags::var("ADA_CHECK_AHEAD").and_then(|v| v.parse().ok()).unwrap_or(0).min(32))
}

thread_local! {
    /// Page-locked room for an MTP check's next-layer router guesses (4 tokens x 256).
    static GUESS: std::cell::RefCell<Option<crate::cuda::Pinned>> = const { std::cell::RefCell::new(None) };
}

/// CPU time in the expert hand-off of prompt blocks (ns): router wait, routing, cache lookups, prefetch, tables.
pub static CPU_NS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn lap(i: usize, t: &mut std::time::Instant) {
    let now = std::time::Instant::now();
    CPU_NS[i].fetch_add((now - *t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *t = now;
}

/// Where `group_b` and its inputs live inside `Batch::jobs` for a block of n tokens.
struct Jobs {
    jmax: usize,
    ids: usize,
    experts: usize,
    tables: usize,
    starts: usize,
    pairs: usize,
    bytes: usize,
}

impl Jobs {
    fn new(n: usize) -> Jobs {
        // every expert's last job may be partly empty: at most 256 more jobs than full ones
        let jmax = 256 + (n * 8).div_ceil(64);
        let ids = 0;
        let experts = ids + (n * 8 * 4).next_multiple_of(256);
        let tables = experts + 256 * 3 * 8;
        let starts = tables + 6 * jmax * 8;
        let pairs = starts + ((jmax + 1) * 4).next_multiple_of(256);
        let bytes = pairs + n * 8 * 4;
        Jobs { jmax, ids, experts, tables, starts, pairs, bytes }
    }
}

/// Experts of large blocks grouped on the GPU (no wait for the router each layer), unless ADA_CPU_GROUP is set.
fn group_on_gpu(n: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    n >= 256 && *ON.get_or_init(|| tensor_cores() && !crate::flags::has("ADA_CPU_GROUP"))
}

thread_local! {
    /// Page-locked copies of each layer's expert slot table, and per layer the end of its expert kernels.
    static GROUPING: std::cell::RefCell<Option<(Pinned, Vec<Event>)>> = const { std::cell::RefCell::new(None) };
}

/// Where QSA's working arrays live inside `Batch::qsa`.
struct Qsa {
    raw: usize,
    qi: usize,
    dots: usize,
    scores: usize,
    list: usize,
    chunk: usize,
    bytes: usize,
}

impl Qsa {
    fn new(block: usize, context: usize) -> Qsa {
        let (nb, chunk) = (context / QSA_POOL, qsa_chunk(context).min(block.next_multiple_of(16)));
        let raw = 0;
        let qi = raw + block * 128 * 4;
        let dots = qi + block * 512 * 4;
        let scores = dots + chunk * 4 * nb * 4;
        let list = scores + chunk * nb * 4;
        let bytes = list + block * QSA_TOP * 4;
        Qsa { raw, qi, dots, scores, list, chunk, bytes }
    }
}

fn at(m: &Mem, floats: usize) -> u64 {
    m.ptr + (floats * 4) as u64
}

// Try an explicitly requested, 256-aligned block before rounding down to the
// standard capacities. Batch allocation rounds to 256 tokens. Keep automatic
// sizing on the existing ladder since different block boundaries can change logits.
fn prompt_capacity(limit: usize, fits: impl Fn(usize) -> bool) -> usize {
    std::iter::once(limit)
        .filter(|n| n.is_multiple_of(256))
        .chain([7168, 6144, 5120, 4096, 3072, 2048, 1024, 512, 256].into_iter().filter(|&n| n < limit))
        .find(|&n| fits(n))
        .unwrap_or(256.min(limit))
}

// Preserve the number of passes while avoiding a tiny final block. The
// caller has already bounded capacity using the cache's lendable VRAM.
fn balance(tokens: usize, cap: usize) -> usize {
    if tokens <= cap || tokens % cap == 0 { return cap; }
    tokens.div_ceil(tokens.div_ceil(cap)).next_multiple_of(256).min(cap)
}

impl Engine<'_> {
    // Only generated text and text-only micro-prompts have scalar RoPE positions.
    fn sparse_rows(&self, n: usize) -> bool {
        self.window < self.context && (self.mtp_check ||
            (n <= 4 && self.images.is_empty() && crate::flags::is("ADA_SPARSE_TAIL", "1")
             && self.layers.iter().all(|l| !matches!(l.mix, Mix::Attention { qsa: None, .. }))))
    }

    /// out[t] = W x[t] for `n` tokens, inputs `stride` floats apart.
    fn mm(&self, b: &Batch, w: &Matrix, x: u64, stride: usize, out: u64, n: usize) -> Res<()> {
        self.mm_from(b, w, x, stride, out, n, false)
    }

    /// As `mm`; with `converted`, the inputs already sit in FP16 in b.inputs_half (left there by the previous product
    /// on the same inputs, or by rms_h).
    fn mm_from(&self, b: &Batch, w: &Matrix, x: u64, stride: usize, out: u64, n: usize, converted: bool) -> Res<()> {
        // A few tokens: read each weight once and skip expanding the matrix.
        if n <= 8 && !crate::flags::has("ADA_NO_MANY") {
            return w.mul_many(x, stride, out, n);
        }
        assert!(w.rows * w.cols * 4 <= b.weights.bytes, "matrix larger than the scratch space");
        if half_dense() {
            // Sizes padded to multiples of 8 (the mixers' 260), else cuBLAS leaves the tensor cores out.
            let (rows, cols) = (w.rows.next_multiple_of(8), w.cols.next_multiple_of(8));
            assert!(rows * cols * 2 <= b.weights_half.bytes && n * cols * 2 <= b.inputs_half.bytes, "larger than the scratch space");
            if rows == w.rows && cols == w.cols && !crate::flags::has("ADA_HALF_VIA_F32") {
                // decoded straight to FP16
                w.expanded_half(b.weights_half.ptr)?;
            } else {
                let weights = w.expanded(b.weights.ptr)?;
                let half = [Arg::Ptr(weights), Arg::I32(w.rows as i32), Arg::I32(w.cols as i32), Arg::Ptr(b.weights_half.ptr), Arg::I32(rows as i32), Arg::I32(cols as i32)];
                self.each("to_half", rows * cols, &half)?;
            }
            if !converted {
                let inputs = [Arg::Ptr(x), Arg::I32(stride as i32), Arg::I32(w.cols as i32), Arg::Ptr(b.inputs_half.ptr), Arg::I32(n as i32), Arg::I32(cols as i32)];
                self.each("rows_to_half", n * cols, &inputs)?;
            }
            // Few output rows and a long shared dimension (the mixers' 260 x 8192) leave most of the GPU idle: split the
            // shared dimension, then add the parts up.
            if rows <= 512 && cols >= 4096 && cols % 2048 == 0 && n >= 64 {
                let splits = cols / 2048;
                assert!(splits * n * rows * 4 <= b.weights.bytes, "parts larger than the scratch space");
                self.blas.mul_half_split(b.weights_half.ptr, rows, cols, b.inputs_half.ptr, b.weights.ptr, n, splits)?;
                return self.each("sum_splits", n * w.rows, &[Arg::Ptr(b.weights.ptr), Arg::I32(splits as i32), Arg::I32(rows as i32), Arg::I32(w.rows as i32), Arg::Ptr(out), Arg::I32(n as i32)]);
            }
            if rows == w.rows {
                // ADA_HGEMM16=1: FP16 sums, then the result widened to f32
                if hgemm16() && n * rows * 2 <= b.weights.bytes {
                    self.blas.mul_half16(b.weights_half.ptr, rows, cols, b.inputs_half.ptr, b.weights.ptr, n)?;
                    return self.each("f16_to_f32", n * rows, &[Arg::Ptr(b.weights.ptr), Arg::Ptr(out), Arg::I32((n * rows) as i32)]);
                }
                return self.blas.mul_half(b.weights_half.ptr, rows, cols, b.inputs_half.ptr, out, n);
            }
            // the f32 scratch is free again: the padded result goes there, then loses its padding
            self.blas.mul_half(b.weights_half.ptr, rows, cols, b.inputs_half.ptr, b.weights.ptr, n)?;
            return self.each("copy_rows", n * w.rows, &[Arg::Ptr(b.weights.ptr), Arg::I32(rows as i32), Arg::Ptr(out), Arg::I32(w.rows as i32), Arg::I32(n as i32)]);
        }
        let weights = w.expanded(b.weights.ptr)?;
        self.blas.mul(weights, w.rows, w.cols, x, stride, out, n)
    }

    /// b.res -> b.mixed, leaving the scatter weights at the end of each token's b.lo.
    fn mix_block(&self, b: &Batch, m: &Mixer, n: usize, combine: bool) -> Res<()> {
        if m.down.is_none() {
            return self.norm(b.res.ptr, m.norm.ptr, b.mixed.ptr, n * D, D, D);
        }
        let (Some(down), Some(up)) = (&m.down, &m.up) else {
            return Err("mixer has a down matrix but no up matrix".into());
        };
        // A few tokens (MTP checks): decoding's fused mixers for up to 4 tokens, each weight read once
        if let (Some((dq, ds)), Some((uq, us)), true) = (down.q8(), up.q8(), n <= 4 && down.rows == 260 && down.cols == WIDE && up.cols == 256) {
            if !crate::flags::has("ADA_MIXN_OFF") {
                self.run("mix_down_n", 4 * 33, 256, &[Arg::Ptr(b.res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(dq), Arg::Ptr(ds), Arg::Ptr(b.xn.ptr), Arg::Ptr(b.gate.ptr), Arg::I32(260), Arg::F32(EPS), Arg::I32(n as i32)])?;
                return self.run("mix_up_n", 256, 256, &[Arg::Ptr(b.gate.ptr), Arg::Ptr(uq), Arg::Ptr(us), Arg::Ptr(b.xn.ptr), Arg::Ptr(b.mixed.ptr), Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)]);
            }
        }
        // the same with a Q6_K up matrix (UD-IQ4_XS); ADA_MIXN6=0 keeps the unfused path
        if let (Some((dq, ds)), Some((uq, uh, us, compact)), true) = (down.q8(), up.six(), n <= 4 && down.rows == 260 && down.cols == WIDE && up.cols == 256) {
            if !crate::flags::has("ADA_MIXN_OFF") && !crate::flags::is("ADA_MIXN6", "0") {
                // ADA_MIXN_V2=0: the first versions (a row a warp, a warp per output column)
                let v2 = !crate::flags::is("ADA_MIXN_V2", "0");
                let (down, blocks) = if v2 { ("mix_down_n2", 4 * 17) } else { ("mix_down_n", 4 * 33) };
                self.run(down, blocks, 256, &[Arg::Ptr(b.res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(dq), Arg::Ptr(ds), Arg::Ptr(b.xn.ptr), Arg::Ptr(b.gate.ptr), Arg::I32(260), Arg::F32(EPS), Arg::I32(n as i32)])?;
                let (up, blocks) = match (compact, v2) {
                    (true, true) => ("mix_up_compact_lanes", 32),
                    (false, true) => ("mix_up_six_lanes", 32),
                    (true, false) => ("mix_up_compact_n", 256),
                    (false, false) => ("mix_up_six_n", 256),
                };
                return self.run(up, blocks, 256, &[Arg::Ptr(b.gate.ptr), Arg::Ptr(uq), Arg::Ptr(uh), Arg::Ptr(us), Arg::Ptr(b.xn.ptr), Arg::Ptr(b.mixed.ptr), Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)]);
            }
        }
        if half_dense() && n > 8 && !crate::flags::has("ADA_MIX_OLD") {
            // the norm writes the FP16 inputs of the down product and each row's scale; the mixing recomputes the normed
            // values from the residual
            if combine {
                self.run("hc_combine_rms", n * HC, 256, &[Arg::Ptr(b.res.ptr), Arg::Ptr(b.block.ptr),
                    Arg::Ptr(b.lo.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(b.inputs_half.ptr), Arg::Ptr(b.rstd.ptr), Arg::F32(EPS)])?;
            } else {
                self.run("rms_h", n * HC, 256, &[Arg::Ptr(b.res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(b.inputs_half.ptr), Arg::Ptr(b.rstd.ptr), Arg::I32(D as i32), Arg::I32(WIDE as i32), Arg::F32(EPS)])?;
            }
            self.mm_from(b, down, 0, WIDE, b.lo.ptr, n, true)?;
            self.each("hc_lo_b", n * 260, &[Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)])?;
            self.mm(b, up, b.lo.ptr, 260, b.gate.ptr, n)?;
            return self.each("hc_mixed_r", n * D, &[Arg::Ptr(b.res.ptr), Arg::Ptr(b.rstd.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(b.mixed.ptr), Arg::I32(n as i32)]);
        }
        self.norm(b.res.ptr, m.norm.ptr, b.xn.ptr, n * WIDE, D, WIDE)?;
        self.mm(b, down, b.xn.ptr, WIDE, b.lo.ptr, n)?;
        self.each("hc_lo_b", n * 260, &[Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)])?;
        self.mm(b, up, b.lo.ptr, 260, b.gate.ptr, n)?;
        self.each("hc_mixed_b", n * D, &[Arg::Ptr(b.xn.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(b.mixed.ptr), Arg::I32(n as i32)])
    }

    fn combine_block(&self, b: &Batch, n: usize) -> Res<()> {
        if self.plain {
            return self.each("add_res", n * D, &[Arg::Ptr(b.res.ptr), Arg::Ptr(b.block.ptr), Arg::I32((n * D) as i32)]);
        }
        self.each("hc_combine_b", n * WIDE, &[Arg::Ptr(b.res.ptr), Arg::Ptr(b.block.ptr), Arg::Ptr(b.lo.ptr), Arg::I32(n as i32)])
    }

    /// b.mixed -> b.block for tokens at positions `pos..pos + n`.
    fn sequence_block(&self, b: &Batch, mix: &Mix, il: usize, pos: usize, n: usize) -> Res<()> {
        let sparse = matches!(mix, Mix::Attention { .. }) && self.sparse_rows(n);
        // P14: share weight reads across verifier rows once every row uses
        // sparse selection. Diagnostic dumps and single rows keep the scalar path.
        let verify_many = sparse && self.mtp_check && (2..=4).contains(&n)
            && (pos + 1) / QSA_POOL > QSA_TOP
            && !crate::flags::is("ADA_VERIFY_BATCH", "0")
            && !crate::flags::has("ADA_QSA_DUMP") && !crate::lcdump::on()
            && !crate::engine::qsa_off() && matches!(mix, Mix::Attention { qsa: Some(_), .. });
        if sparse && !verify_many {
            return self.sparse_check(mix, il, pos, n, b.mixed.ptr, b.block.ptr);
        }
        let count = Arg::I32(n as i32);
        match mix {
            Mix::Delta { qkvz, beta_alpha, dt, a, conv, norm, out, history, state, z, alpha } => {
                if let (Some(zm), Some(am)) = (z, alpha) {
                    self.mm(b, qkvz, b.mixed.ptr, D, b.big.ptr, n)?;
                    let zpos = at(&b.big, n * 8192);
                    self.mm(b, zm, b.mixed.ptr, D, zpos, n)?;
                    self.mm(b, beta_alpha, b.mixed.ptr, D, b.norm.ptr, n)?;
                    let apos = at(&b.norm, n * 32);
                    self.mm(b, am, b.mixed.ptr, D, apos, n)?;
                    self.each("delta_gates35_b", n * 32, &[Arg::Ptr(b.norm.ptr), Arg::Ptr(apos), Arg::Ptr(dt.ptr), Arg::Ptr(a.ptr), Arg::Ptr(b.gates.ptr), count])?;
                    self.run("conv_l2_35", n * 8, 256, &[Arg::Ptr(b.big.ptr), Arg::Ptr(history.ptr), Arg::Ptr(conv.ptr), Arg::Ptr(b.wide.ptr),
                        Arg::I32(pos as i32), Arg::I32(CONV_RING as i32), count, Arg::F32(EPS)])?;
                    if !self.mtp_check && crate::flags::has("ADA_DELTA_WARP") {
                        self.run("delta_step_b", 128, 256, &[Arg::Ptr(state.ptr), Arg::Ptr(b.wide.ptr), Arg::Ptr(b.gates.ptr), Arg::Ptr(b.four.ptr), count])?;
                    } else {
                        let one = 32 * 128 * 128;
                        let slab = (0..LAYERS).filter(|l| l % 4 != 3).count() * one;
                        let save = match self.save_states.get() {
                            0 => 0,
                            base => base + ((il - il / 4) * one * 4) as u64,
                        };
                        let keep = if save == 0 { 0 } else { self.check_n as i32 - 1 };
                        let (kernel, blocks) = if self.mtp_check && n <= 4 && crate::flags::is("ADA_DELTA_C", "1") { ("delta_rows_c", 128) } else { ("delta_rows_b", 64) };
                        self.run(kernel, blocks, 128, &[Arg::Ptr(state.ptr), Arg::Ptr(b.wide.ptr), Arg::Ptr(b.gates.ptr), Arg::Ptr(b.four.ptr), count, Arg::Ptr(save), Arg::I32(keep), Arg::Size(slab)])?;
                    }
                    self.run("rms_silu_b", n * 32, 128, &[Arg::Ptr(b.four.ptr), Arg::Ptr(norm.ptr), Arg::Ptr(b.norm.ptr), Arg::I32(128), Arg::I32(128),
                        Arg::F32(EPS), Arg::Ptr(zpos), Arg::I32(4096), Arg::I32(4096)])?;
                    return self.mm(b, out, b.norm.ptr, 4096, b.block.ptr, n);
                }
                self.mm(b, qkvz, b.mixed.ptr, D, b.big.ptr, n)?;
                self.mm_from(b, beta_alpha, b.mixed.ptr, D, b.four.ptr, n, true)?;
                self.each("delta_gates_b", n * 32, &[Arg::Ptr(b.four.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(a.ptr), Arg::Ptr(b.gates.ptr), count])?;
                // The convolution reads the 3 inputs before the block, then the block's own.
                // a few tokens (checks): convolution, ring and q/k norms in one kernel (bit-identical; ADA_CONV_L2=0: three)
                let fused = n <= 4 && crate::flags::is("ADA_DIRECT_CONV", "1") && !crate::flags::is("ADA_CONV_L2", "0");
                if fused {
                    self.run("conv_l2_b", n * 8, 256, &[Arg::Ptr(b.big.ptr), Arg::Ptr(history.ptr), Arg::Ptr(conv.ptr), Arg::Ptr(b.wide.ptr),
                        Arg::I32(pos as i32), Arg::I32(CONV_RING as i32), count, Arg::F32(EPS)])?;
                } else if crate::flags::is("ADA_DIRECT_CONV", "1") {
                    let (at, slots) = (Arg::I32(pos as i32), Arg::I32(CONV_RING as i32));
                    self.each("conv_strided", n * 8192, &[Arg::Ptr(b.big.ptr), Arg::Ptr(history.ptr),
                        Arg::Ptr(conv.ptr), Arg::Ptr(b.wide.ptr), at, slots, count])?;
                    self.each("conv_save", n.min(4) * 8192, &[Arg::Ptr(b.big.ptr), Arg::Ptr(history.ptr), at, slots, count])?;
                } else {
                    for k in 0..3 {
                        let slot = (pos + CONV_RING - 3 + k) % CONV_RING;
                        self.each("copy_f32", 8192, &[Arg::Ptr(at(history, slot * 8192)), Arg::Ptr(at(&b.history, k * 8192)), Arg::I32(8192)])?;
                    }
                    self.each("copy_rows", n * 8192, &[Arg::Ptr(b.big.ptr), Arg::I32(12288), Arg::Ptr(at(&b.history, 3 * 8192)), Arg::I32(8192), count])?;
                    self.each("conv_b", n * 8192, &[Arg::Ptr(b.history.ptr), Arg::Ptr(conv.ptr), Arg::Ptr(b.wide.ptr), count])?;
                    for t in n.saturating_sub(4)..n {
                        let slot = (pos + t) % CONV_RING;
                        self.each("copy_f32", 8192, &[Arg::Ptr(at(&b.history, (3 + t) * 8192)), Arg::Ptr(at(history, slot * 8192)), Arg::I32(8192)])?;
                    }
                }
                if !fused {
                    self.run("l2norm_b", (n * 32).div_ceil(8), 256, &[Arg::Ptr(b.wide.ptr), count, Arg::F32(EPS)])?;
                }
                // 4096 state rows, a pair of threads each (ADA_DELTA_WARP=1: 4 to a warp)
                if !self.mtp_check && crate::flags::has("ADA_DELTA_WARP") {
                    self.run("delta_step_b", 128, 256, &[Arg::Ptr(state.ptr), Arg::Ptr(b.wide.ptr), Arg::Ptr(b.gates.ptr), Arg::Ptr(b.four.ptr), count])?;
                } else {
                    // MTP checks keep the state after each token but the last: slab t, then layer il - il / 4 among the
                    // DeltaNet layers
                    let one = 32 * 128 * 128;
                    let slab = (0..LAYERS).filter(|l| l % 4 != 3).count() * one;
                    let save = match self.save_states.get() {
                        0 => 0,
                        base => base + ((il - il / 4) * one * 4) as u64,
                    };
                    let keep = if save == 0 { 0 } else { self.check_n as i32 - 1 };
                    // ADA_DELTA_C=1: MTP checks with 4 threads a state row (measured no faster: the state traffic sets the pace)
                    let (kernel, blocks) = if self.mtp_check && n <= 4 && crate::flags::is("ADA_DELTA_C", "1") { ("delta_rows_c", 128) } else { ("delta_rows_b", 64) };
                    self.run(kernel, blocks, 128, &[Arg::Ptr(state.ptr), Arg::Ptr(b.wide.ptr), Arg::Ptr(b.gates.ptr), Arg::Ptr(b.four.ptr), count, Arg::Ptr(save), Arg::I32(keep), Arg::Size(slab)])?;
                }
                // the output norm and its gate in one kernel (bit-identical to rms_w then gate_mul_b; ADA_RMS_GATE=0: two)
                if crate::flags::is("ADA_RMS_GATE", "0") {
                    self.norm(b.four.ptr, norm.ptr, b.norm.ptr, n * 4096, 128, 128)?;
                    self.each("gate_mul_b", n * 4096, &[Arg::Ptr(b.norm.ptr), Arg::Ptr(at(&b.big, 8192)), Arg::I32(12288), Arg::I32(4096), count])?;
                } else {
                    self.run("rms_gate_b", n * 32, 128, &[Arg::Ptr(b.four.ptr), Arg::Ptr(norm.ptr), Arg::Ptr(b.norm.ptr), Arg::I32(128), Arg::I32(128),
                        Arg::F32(EPS), Arg::Ptr(at(&b.big, 8192)), Arg::I32(12288), Arg::I32(4096)])?;
                }
                self.mm(b, out, b.norm.ptr, 4096, b.block.ptr, n)
            }
            Mix::Attention { q, k, v, q_norm, k_norm, out, keys, values, host, qsa } => {
                if pos + n > self.context {
                    return Err("the context is full".into());
                }
                self.mm(b, q, b.mixed.ptr, D, b.big.ptr, n)?;
                self.each("split_gate", n * 4096, &[Arg::Ptr(b.big.ptr), Arg::Ptr(b.four.ptr), Arg::I32(16 * n as i32), Arg::I32(256)])?;
                self.norm(b.big.ptr, q_norm.ptr, b.wide.ptr, n * 8192, 256, 256)?;
                self.mm_from(b, k, b.mixed.ptr, D, b.keys.ptr, n, true)?;
                self.norm(b.keys.ptr, k_norm.ptr, b.sg.ptr, n * 512, 256, 256)?;
                self.mm_from(b, v, b.mixed.ptr, D, b.su.ptr, n, true)?;
                // each token rotated to its M-RoPE position (t, h, w)
                let pos3 = Arg::Ptr(self.mpos.ptr + (pos * 12) as u64);
                self.each("rope_mb", n * 16 * 32, &[Arg::Ptr(b.wide.ptr), Arg::I32(16 * n as i32), Arg::I32(512), Arg::I32(16), pos3, Arg::F32(ROPE_BASE)])?;
                self.each("rope_mb", n * 2 * 32, &[Arg::Ptr(b.sg.ptr), Arg::I32(2 * n as i32), Arg::I32(256), Arg::I32(2), pos3, Arg::F32(ROPE_BASE)])?;
                // the block's keys and values into the cache: the GPU ring (FP16) and the host tier (8 bits)
                let end = pos + n;
                let (hk, hv) = host.as_ref().map_or((0, 0), |h| (h.k, h.v));
                if !verify_many {
                    self.run("kv_put", n, 128, &[Arg::Ptr(b.sg.ptr), Arg::Ptr(b.su.ptr), Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::I32(self.window as i32), Arg::Ptr(hk), Arg::Ptr(hv), Arg::I32(pos as i32), count, Arg::I32(crate::engine::kv_round8())])?;
                }
                // QSA: blocks completed in this block of tokens get their indexer keys; queries that see more than
                // QSA_TOP blocks list the ones they keep.
                let nb = end / QSA_POOL;
                let qs = Qsa::new(b.cap, b.ctx);
                let list = b.qsa.ptr + qs.list as u64;
                let selecting = qsa.is_some() && nb > QSA_TOP && !crate::engine::qsa_off();
                if let Some(x) = qsa {
                    let raw = b.qsa.ptr + qs.raw as u64;
                    self.mm_from(b, &x.k, b.mixed.ptr, D, raw, n, true)?;
                    let new_blocks = end / QSA_POOL - pos / QSA_POOL;
                    if new_blocks > 0 {
                        self.run("qsa_pool", new_blocks, 128, &[Arg::Ptr(raw), Arg::Ptr(x.ring.ptr), Arg::I32(pos as i32), Arg::I32(end as i32), Arg::Ptr(x.k_norm.ptr), Arg::Ptr(x.pooled.ptr), Arg::F32(EPS), Arg::F32(ROPE_BASE), Arg::Ptr(self.mpos.ptr)])?;
                    }
                    self.each("qsa_ring", QSA_POOL * 128, &[Arg::Ptr(raw), Arg::Ptr(x.ring.ptr), Arg::I32(pos as i32), Arg::I32(end as i32)])?;
                    if selecting {
                        let qi = b.qsa.ptr + qs.qi as u64;
                        self.mm_from(b, &x.q, b.mixed.ptr, D, qi, n, true)?;
                        self.norm(qi, x.q_norm.ptr, qi, n * 512, 128, 128)?;
                        self.each("rope_mb", n * 4 * 32, &[Arg::Ptr(qi), Arg::I32(4 * n as i32), Arg::I32(128), Arg::I32(4), pos3, Arg::F32(ROPE_BASE)])?;
                        let (dots, scores) = (b.qsa.ptr + qs.dots as u64, b.qsa.ptr + qs.scores as u64);
                        if verify_many {
                            // Preserve decode's FP32 query scoring. Each selector
                            // sees only the blocks completed by its own position.
                            self.score_queries(qi, x.pooled.ptr, scores, nb, n)?;
                            self.run(Self::qsa_kernel(None), n, 1024, &[Arg::Ptr(scores), Arg::Ptr(0),
                                Arg::I32(nb as i32), Arg::I32(pos as i32), Arg::Ptr(list)])?;
                            // Do not overwrite a ring slot or far-cache entry until
                            // the preceding query has consumed the previous row.
                            for t in 0..n {
                                let p = pos + t;
                                self.run("kv_put", 1, 128, &[Arg::Ptr(at(&b.sg, t * 512)), Arg::Ptr(at(&b.su, t * 512)),
                                    Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::I32(self.window as i32), Arg::Ptr(hk), Arg::Ptr(hv),
                                    Arg::I32(p as i32), Arg::I32(1), Arg::I32(crate::engine::kv_round8())])?;
                                self.attend_row(keys, values, host.as_ref(), p, list + (t * QSA_TOP * 4) as u64,
                                    QSA_TOP * QSA_POOL + (p + 1) % QSA_POOL, at(&b.wide, t * 8192), at(&b.norm, t * 4096))?;
                            }
                            self.each("gate_mul_b", n * 4096, &[Arg::Ptr(b.norm.ptr), Arg::Ptr(b.four.ptr),
                                Arg::I32(4096), Arg::I32(4096), count])?;
                            return self.mm(b, out, b.norm.ptr, 4096, b.block.ptr, n);
                        }
                        // only queries that see more than QSA_TOP blocks need scores
                        let first = (QSA_TOP * QSA_POOL + QSA_POOL - 1).saturating_sub(pos).min(n);
                        for c0 in (first..n).step_by(qs.chunk) {
                            let cn = qs.chunk.min(n - c0);
                            // dots[(t * 4 + h) * nb + j] = q[t][h] . pooled[j]
                            // in FP16 on the tensor cores: the queries are converted into the free input scratch
                            self.each("f32_to_f16", cn * 512, &[Arg::Ptr(qi + (c0 * 512 * 4) as u64), Arg::Ptr(b.inputs_half.ptr), Arg::I32((cn * 512) as i32)])?;
                            self.blas.mul_half(x.pooled.ptr, nb, 128, b.inputs_half.ptr, dots, cn * 4)?;
                            self.each("qsa_relu_sum", cn * nb, &[Arg::Ptr(dots), Arg::I32(nb as i32), Arg::Ptr(scores), Arg::I32(cn as i32), Arg::I32((pos + c0) as i32), Arg::I32(nb as i32)])?;
                            self.run(Self::qsa_kernel(Some(nb)), cn, 256, &[Arg::Ptr(scores), Arg::Ptr(0), Arg::I32(nb as i32), Arg::I32((pos + c0) as i32), Arg::Ptr(list + (c0 * QSA_TOP * 4) as u64)])?;
                        }
                    }
                }
                // Past the window, every earlier position of this layer is staged in FP16: the last `window` from the ring,
                // the rest from the host tier. Otherwise the ring holds them all with slot = position.
                let (keys, values) = match host {
                    Some(h) if end > self.window => {
                        let (sk, sv) = (b.stage.ptr, b.stage.ptr + (b.ctx * 512 * 2) as u64);
                        let historical = end - self.window;
                        let mut mask = 0;
                        // Scores are dead once all per-query selection lists exist.
                        // Never read the list for queries that saw <= TOP blocks.
                        if selecting && (pos + 1) / QSA_POOL > QSA_TOP && n <= self.window
                            && crate::flags::is("ADA_KV_UNION", "1") {
                            let blocks = historical.div_ceil(QSA_POOL);
                            let words = blocks.div_ceil(32);
                            mask = b.qsa.ptr + qs.scores as u64;
                            let bitmap = Mem::view(mask, words * 4);
                            bitmap.clear()?;
                            self.each("kv_mark", n * QSA_TOP, &[Arg::Ptr(list), Arg::Ptr(mask),
                                Arg::I32(blocks as i32), Arg::I32((n * QSA_TOP) as i32)])?;
                            if crate::cuda::KERNEL_TIMING.load(std::sync::atomic::Ordering::Relaxed) {
                                let mut bits = vec![0u32; words];
                                bitmap.read(&mut bits)?;
                                let kept: u32 = bits.iter().map(|v| v.count_ones()).sum();
                                eprintln!("KV union {kept}/{blocks} historical blocks for {n} queries");
                            }
                        }
                        self.run("kv_stage", end, 128, &[Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::I32(self.window as i32), Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::Ptr(sk), Arg::Ptr(sv), Arg::I32(end as i32), Arg::Ptr(mask)])?;
                        (sk, sv)
                    }
                    _ => (keys.ptr, values.ptr),
                };
                // each query against the cells it attends to, on the tensor cores (kernels/qsa_attn.cuh)
                let blocks = if selecting { list } else { 0 };
                self.run(
                    "qsa_attn",
                    (2 * n).div_ceil(4),
                    128,
                    &[Arg::Ptr(b.wide.ptr), Arg::Ptr(keys), Arg::Ptr(values), Arg::Ptr(blocks), Arg::I32(QSA_TOP as i32), Arg::Ptr(b.norm.ptr), Arg::I32(pos as i32), count, Arg::F32(0.0625)],
                )?;
                self.each("gate_mul_b", n * 4096, &[Arg::Ptr(b.norm.ptr), Arg::Ptr(b.four.ptr), Arg::I32(4096), Arg::I32(4096), count])?;
                self.mm(b, out, b.norm.ptr, 4096, b.block.ptr, n)
            }
        }
    }

    /// A layer's routed experts on the tensor cores: b.mixed -> b.parts (each pair's output times its weight).
    fn tc_experts(&self, b: &Batch, l: &Layer, j: usize, n: usize, table: &dyn Fn(usize) -> Arg, starts: Arg, pairs: Arg, wide: bool) -> Res<()> {
        match &l.expert_tc2 {
            Some(k) if !crate::flags::has("ADA_TC1") => {
                // 64-token jobs: 128-row tiles unless ADA_TALL=0 (each staged input then serves twice the rows)
                let threshold = crate::flags::var("ADA_TALL_FROM").and_then(|v| v.parse().ok()).unwrap_or(0);
                let tall = !wide && n >= threshold && crate::flags::var("ADA_TALL").map_or(true, |v| v != "0");
                let ((gu, gu_shared), (down, down_shared)) = if tall { (&k.tall[0], &k.tall[1]) } else { (&k.gu[usize::from(wide)], &k.down[usize::from(wide)]) };
                let rows = if tall { 128 } else { 64 };
                // inputs in FP16 once; silu(gate) * up in FP16 into b.h's room
                // The router converted exactly this matrix. Grouping uses
                // jobs and scores, leaving the converted rows intact.
                if n <= 8 || !half_dense() || !crate::flags::is("ADA_REUSE_HALF", "1") {
                    self.each("rows_to_half", n * D, &[Arg::Ptr(b.mixed.ptr), Arg::I32(D as i32), Arg::I32(D as i32), Arg::Ptr(b.inputs_half.ptr), Arg::I32(n as i32), Arg::I32(D as i32)])?;
                }
                gu.launch_2d_shared(j as u32, (512 / rows) as u32, 256, *gu_shared, &[table(0), table(1), table(2), table(3), starts, pairs, Arg::Ptr(b.inputs_half.ptr), Arg::Ptr(b.h.ptr)])?;
                down.launch_2d_shared(j as u32, (2048 / rows) as u32, 256, *down_shared, &[table(4), table(5), starts, pairs, Arg::Ptr(b.h.ptr), Arg::Ptr(b.parts.ptr), Arg::Ptr(b.scores.ptr)])
            }
            _ => {
                // A 64 x 72 + B 64 x 72 halves, C 64 x 64 floats over them, and the largest codebook (IQ1_M: 2048 words)
                let shared = ((2 * 64 * 72 * 2).max(64 * 64 * 4) + 2048 * 4) as u32;
                for (m, out) in [(0usize, &b.g), (1, &b.u)] {
                    l.expert_tc[m].launch_2d_shared(j as u32, 512 / 64, 256, shared, &[table(2 * m), table(2 * m + 1), starts, pairs, Arg::Ptr(b.mixed.ptr), Arg::Ptr(out.ptr)])?;
                }
                self.each("silu_mul", n * 4096, &[Arg::Ptr(b.g.ptr), Arg::Ptr(b.u.ptr), Arg::Ptr(b.h.ptr), Arg::I32((n * 4096) as i32)])?;
                l.expert_tc[2].launch_2d_shared(j as u32, 2048 / 64, 256, shared, &[table(4), table(5), starts, pairs, Arg::Ptr(b.h.ptr), Arg::Ptr(b.parts.ptr), Arg::Ptr(b.scores.ptr)])
            }
        }
    }

    /// Routing and grouping on the GPU for a large block. The CPU only makes sure the layer's experts are in the cache,
    /// waiting first for the previous layer's expert kernels so that no slot they read is reused under them.
    fn experts_grouped_on_gpu(&mut self, b: &Batch, il: usize, n: usize) -> Res<()> {
        let jobs = Jobs::new(n);
        let base = b.jobs.ptr;
        self.run("route_topk_b", (n * 32).div_ceil(256), 256, &[Arg::Ptr(b.logits.ptr), Arg::Ptr(base + jobs.ids as u64), Arg::Ptr(b.scores.ptr), Arg::I32(n as i32)])?;
        GROUPING.with(|g| -> Res<()> {
            let mut g = g.borrow_mut();
            if g.is_none() {
                *g = Some((Pinned::new(LAYERS * 256 * 3 * 8)?, (0..LAYERS).map(|_| Event::new()).collect::<Res<Vec<_>>>()?));
            }
            let (host, done) = g.as_mut().expect("just made");
            let mut clock = std::time::Instant::now();
            if il > 0 {
                done[il - 1].synchronize()?;
            } else {
                // A block's first layer: the previous block's last expert layers may still be running (no block ends with
                // a synchronisation, and an intermediate block skips layer 39's experts, so nothing waited for layer
                // 38's). Their slots stop being protected at the `begin` below, and the copies of this layer and the
                // next one's fetch-ahead (a side stream) overwrote them under the running kernels: layer 39's keys and
                // values of whole prompt blocks came out different from run to run (2026-12-18, ADA_LC_DUMP).
                done[LAYERS - 2].synchronize()?;
                done[LAYERS - 1].synchronize()?;
            }
            lap(0, &mut clock);
            self.cache.begin();
            let l = &self.layers[il];
            let slots = self.cache.get_all(self.gpu, self.model, il, [&l.experts[0], &l.experts[1], &l.experts[2]])?;
            lap(1, &mut clock);
            let table: Vec<u64> = slots.iter().flatten().copied().collect();
            let at_host = il * 256 * 3 * 8;
            host.slice()[at_host..at_host + table.len() * 8].copy_from_slice(unsafe { std::slice::from_raw_parts(table.as_ptr().cast::<u8>(), table.len() * 8) });
            // SAFETY: this layer's stretch of the page-locked buffer is rewritten only after this layer's kernels of the next
            // block, which follow this copy in the same stream.
            unsafe { crate::cuda::copy_direct(base + jobs.experts as u64, host.as_ptr().add(at_host), table.len() * 8, &Stream::main())? };
            Ok(())
        })?;
        let j = jobs.jmax;
        // ADA_TOK128=1: 128 tokens to a job (each expert's weights decoded half as often, but fewer blocks run: slower)
        let per = if self.layers[il].expert_tc2.is_some() && !crate::flags::has("ADA_TC1") && crate::flags::has("ADA_TOK128") { 128 } else { 64 };
        self.run(
            "group_b",
            1,
            1024,
            &[
                Arg::Ptr(base + jobs.ids as u64),
                Arg::I32((n * 8) as i32),
                Arg::Ptr(base + jobs.experts as u64),
                Arg::Size(WORDS_BYTES),
                Arg::Ptr(base + jobs.tables as u64),
                Arg::I32(j as i32),
                Arg::Ptr(base + jobs.starts as u64),
                Arg::Ptr(base + jobs.pairs as u64),
                Arg::I32(per as i32),
            ],
        )?;
        self.mark("b expert fetch")?;
        let l = &self.layers[il];
        let table = |i: usize| Arg::Ptr(base + (jobs.tables + i * j * 8) as u64);
        let (starts, pairs) = (Arg::Ptr(base + jobs.starts as u64), Arg::Ptr(base + jobs.pairs as u64));
        self.tc_experts(b, l, j, n, &table, starts, pairs, per == 128)?;
        GROUPING.with(|g| g.borrow().as_ref().expect("made above").1[il].record(&Stream::main()))?;
        // The next layer's experts, on the copy engine, once this layer's kernels are queued: the SSD tier's reads block
        // this thread, and before the launches they left the GPU idle. This layer's slots stay protected until the next
        // `begin`, so nothing they hold is evicted.
        self.layer_ahead(il)
    }

    /// Starts bringing all of layer `il + 1`'s experts in on the side stream (none past the last layer).
    fn layer_ahead(&mut self, il: usize) -> Res<()> {
        // (also the last layer's on a block that skips its experts: skipping that changed 128K IQ4_XS answers on
        // 2026-12-14 although every cached expert stayed byte-identical; see docs/2026-12-14.md)
        if il + 1 < LAYERS {
            let mut clock = std::time::Instant::now();
            let all: Vec<usize> = (0..256).collect();
            let next = &self.layers[il + 1];
            self.cache.prefetch(self.gpu, self.model, il + 1, [&next.experts[0], &next.experts[1], &next.experts[2]], &all)?;
            lap(2, &mut clock);
        }
        Ok(())
    }

    /// The block's experts; returns how many tokens go on (fewer only in an MTP check that dropped trailing drafts).
    fn expert_block(&mut self, b: &Batch, il: usize, n: usize) -> Res<usize> {
        self.mm(b, &self.layers[il].router, b.mixed.ptr, D, b.logits.ptr, n)?;
        if group_on_gpu(n) {
            self.experts_grouped_on_gpu(b, il, n)?;
            return self.expert_tail(b, il, n).map(|()| n);
        }
        if n <= 4 && !crate::flags::has("ADA_SMALL_TC") {
            return self.expert_block_small(b, il, n);
        }
        let mut logits = vec![0f32; n * 256];
        let mut clock = std::time::Instant::now();
        b.logits.read(&mut logits)?;
        lap(0, &mut clock);
        self.mark("b router")?;
        // Tokens grouped by expert: each expert used in the block becomes one job.
        let mut job_of = [usize::MAX; 256];
        let mut jobs: Vec<([u64; 3], Vec<i32>)> = Vec::new();
        let mut scores = vec![0f32; n * 8];
        // Nothing handed out for this block may be evicted before its kernels have run.
        self.cache.begin();
        let mut routes = Vec::with_capacity(n);
        for (t, row) in logits.chunks_exact(256).enumerate() {
            let (ids, s) = crate::moe::route(row);
            scores[t * 8..][..8].copy_from_slice(&s);
            routes.push(ids);
        }
        lap(1, &mut clock);
        let l = &self.layers[il];
        let slots = self.cache.get_block(self.gpu, self.model, il, [&l.experts[0], &l.experts[1], &l.experts[2]], &routes)?;
        // A large block uses nearly every expert of every layer: bring the next layer's in on the copy engine while this
        // layer computes. The next layer's lookups then wait only for what has not landed yet (see Cache::begin).
        lap(2, &mut clock);
        let ahead = n >= 256 && !crate::flags::has("ADA_NO_LAYER_AHEAD");
        lap(3, &mut clock);
        for (t, (ids, slots)) in routes.iter().zip(&slots).enumerate() {
            for (k, &e) in ids.iter().enumerate() {
                if job_of[e] == usize::MAX {
                    job_of[e] = jobs.len();
                    jobs.push(([slots[0][k], slots[1][k], slots[2][k]], Vec::new()));
                }
                jobs[job_of[e]].1.push((t * 8 + k) as i32);
            }
        }
        self.mark("b expert fetch")?;
        // A popular expert's tokens are split into chunks, so that no single block of the GPU gets most of the work.
        let chunk = crate::flags::var("ADA_CHUNK").and_then(|v| v.parse().ok()).unwrap_or(if tensor_cores() { 64 } else { 8usize });
        let jobs: Vec<([u64; 3], Vec<i32>)> = jobs.into_iter().flat_map(|(p, list)| list.chunks(chunk).map(|c| (p, c.to_vec())).collect::<Vec<_>>()).collect();
        // Tables: words and scales of each matrix (3 x 2 x J), job starts (J + 1), then the pairs.
        let j = jobs.len();
        let mut tables = vec![0u64; 6 * j];
        let mut starts = vec![0i32; j + 1];
        let mut pairs = Vec::with_capacity(n * 8);
        for (i, (ptrs, list)) in jobs.iter().enumerate() {
            for m in 0..3 {
                tables[2 * m * j + i] = ptrs[m];
                tables[(2 * m + 1) * j + i] = ptrs[m] + WORDS_BYTES as u64;
            }
            pairs.extend_from_slice(list);
            starts[i + 1] = pairs.len() as i32;
        }
        b.tables.write(0, &tables)?;
        let starts_at = b.tables.ptr + (6 * j * 8) as u64;
        b.tables.write(6 * j * 8, &starts)?;
        let pairs_at = starts_at + ((j + 1) * 4).next_multiple_of(16) as u64;
        b.tables.write((pairs_at - b.tables.ptr) as usize, &pairs)?;
        b.scores.write(0, &scores)?;
        lap(4, &mut clock);
        let l = &self.layers[il];
        let table = |i: usize| Arg::Ptr(b.tables.ptr + (i * j * 8) as u64);
        let (starts, pairs) = (Arg::Ptr(starts_at), Arg::Ptr(pairs_at));
        if tensor_cores() {
            self.tc_experts(b, l, j, n, &table, starts, pairs, false)?;
        } else {
            for (m, out) in [(0usize, &b.g), (1, &b.u)] {
                l.expert_grouped[m].launch_2d(j as u32, 8, 256, &[table(2 * m), table(2 * m + 1), starts, pairs, Arg::Ptr(b.mixed.ptr), Arg::I32(0), Arg::Ptr(out.ptr), Arg::Ptr(0), Arg::I32(2048), Arg::I32(512)])?;
            }
            self.each("silu_mul", n * 4096, &[Arg::Ptr(b.g.ptr), Arg::Ptr(b.u.ptr), Arg::Ptr(b.h.ptr), Arg::I32((n * 4096) as i32)])?;
            l.expert_grouped[2].launch_2d(j as u32, 32, 256, &[table(4), table(5), starts, pairs, Arg::Ptr(b.h.ptr), Arg::I32(1), Arg::Ptr(b.parts.ptr), Arg::Ptr(b.scores.ptr), Arg::I32(512), Arg::I32(2048)])?;
        }
        // the next layer's experts once this layer's kernels are queued (see experts_grouped_on_gpu)
        if ahead {
            self.layer_ahead(il)?;
        }
        self.expert_tail(b, il, n).map(|()| n)
    }

    /// The routed experts' parts added up, and the shared expert.
    /// A few tokens (MTP checks), as decoding does it: the router's scores go back to the CPU on a side stream while the
    /// shared expert computes; then each token's 8 experts on decoding's kernels, summed straight into b.moe.
    fn expert_block_small(&mut self, b: &Batch, il: usize, n: usize) -> Res<usize> {
        let main = Stream::main();
        // ADA_CHECK_AHEAD=M: in an MTP check, the next layer's router on this layer's input guesses its experts; up to M
        // uncached ones are fetched behind this layer's misses, while the link would otherwise idle (b.keys is free here).
        let ahead = if self.mtp_check && il + 1 < LAYERS { check_ahead() } else { 0 };
        if ahead > 0 {
            self.mm(b, &self.layers[il + 1].router, b.mixed.ptr, D, b.keys.ptr, n)?;
        }
        // ADA_HYBRID=1: missed experts of a check run on the CPU, which needs the input too (engine/hybrid.rs)
        // (a 1-token check too when the union kernels have a 1-token shape: plain steps of MTP decoding, ADA_PLAIN_CHECK)
        let hybrid = self.mtp_check && self.layers[il].expert_two.as_ref().is_some_and(|s| (2..=4).contains(&n) || (n == 1 && s.len() == 4))
            && !crate::flags::has("ADA_TWO_OFF") && crate::engine::hybrid::on()
            && !crate::flags::is("ADA_HYBRID_CONTROLLED", "1");
        // the doorbell (engine/hybrid.rs doorbell) in place of the copier's reads
        let bell = hybrid && ahead == 0 && crate::engine::hybrid::doorbell();
        if bell {
            self.doorbell_ring(b.logits.ptr, b.mixed.ptr, n)?;
        } else {
            self.routed.record(&main)?;
            self.routed.wait_in(&self.copier)?;
            b.logits.read_async(&mut self.pinned, n * 256 * 4, &self.copier)?;
            if hybrid {
                self.hybrid_read_x(&b.mixed, n)?;
            }
        }
        if ahead > 0 {
            GUESS.with(|g| -> Res<()> {
                let mut g = g.borrow_mut();
                if g.is_none() { *g = Some(crate::cuda::Pinned::new(4 * 256 * 4)?); }
                b.keys.read_async(g.as_mut().expect("just made"), n * 256 * 4, &self.copier)
            })?;
        }
        self.landed.record(&self.copier)?;
        let l = &self.layers[il];
        // ADA_SHARED_N (default on; 0 = off): gate, up, silu and the pick in one kernel, as decoding's shared_in
        let fused = match (l.shared_gate.q8(), l.shared_up.q8(), l.shared_pick.f32()) {
            (Some((gq, gs)), Some((uq, us)), Some(pick)) if n <= 4 && l.shared_gate.rows == 512 && l.shared_gate.cols == D
                && !crate::flags::is("ADA_SHARED_N", "0") => {
                self.run("shared_in_n", 65, 256, &[Arg::Ptr(b.mixed.ptr), Arg::Ptr(gq), Arg::Ptr(gs), Arg::Ptr(uq), Arg::Ptr(us), Arg::Ptr(pick),
                    Arg::Ptr(b.sg.ptr), Arg::Ptr(b.pick.ptr), Arg::I32(n as i32)])?;
                true
            }
            _ => false,
        };
        if !fused {
            if !l.shared_gate.integer_pair(&l.shared_up, b.mixed.ptr, b.sg.ptr, b.su.ptr, n)? {
                self.mm(b, &l.shared_gate, b.mixed.ptr, D, b.sg.ptr, n)?;
                self.mm(b, &l.shared_up, b.mixed.ptr, D, b.su.ptr, n)?;
            }
            self.mm(b, &l.shared_pick, b.mixed.ptr, D, b.pick.ptr, n)?;
            self.each("silu_mul", n * 512, &[Arg::Ptr(b.sg.ptr), Arg::Ptr(b.su.ptr), Arg::Ptr(b.sg.ptr), Arg::I32((n * 512) as i32)])?;
        }
        self.mm(b, &l.shared_down, b.sg.ptr, 512, b.sd.ptr, n)?;
        let mut clock = std::time::Instant::now();
        crate::cuda::gap_mark(2);
        let rung;
        let logits: &[f32] = if bell {
            rung = self.doorbell_wait(n)?;
            &rung
        } else {
            self.landed.synchronize()?;
            self.pinned.floats(n * 256)
        };
        lap(0, &mut clock);
        let mut scores = vec![0f32; n * 8];
        let mut routes = Vec::with_capacity(n);
        for (t, row) in logits.chunks_exact(256).enumerate() {
            let (ids, s) = crate::moe::route(row);
            scores[t * 8..][..8].copy_from_slice(&s);
            routes.push(ids);
        }
        // ADA_MTP_MISS=N: an MTP check drops its trailing drafts from here on once they would bring more than N experts
        // over PCIe in this layer (the tokens before them stay exact). Measured slower at 0, 3 and 8 (fewer tokens a
        // step, same overhead), so off by default.
        let mut n = n;
        let budget: Option<usize> = crate::flags::var("ADA_MTP_MISS").and_then(|v| v.parse().ok());
        if let (true, Some(budget)) = (self.mtp_check && n > 1, budget) {
            let mut needed: Vec<usize> = routes[0].to_vec();
            let mut extra = 0;
            for (t, ids) in routes.iter().enumerate().skip(1) {
                let new: Vec<usize> = ids.iter().copied().filter(|e| !needed.contains(e)).collect();
                let cost = new.iter().filter(|&&e| !self.cache.is_cached(il, e)).count();
                if extra + cost > budget {
                    n = t;
                    break;
                }
                extra += cost;
                needed.extend(new);
            }
            routes.truncate(n);
            scores.truncate(n * 8);
        }
        // ADA_TAIL_SKIP=R (like Vibed's STRATA_ROUTE_TAIL_SKIP; changes the output): in an MTP check, an expert that is not in
        // VRAM and that every token of the window routes at rank R or lower (0 = the best) is neither copied nor computed.
        // It stands in as the token's best expert at weight 0, which the union below counts once.
        if let (true, Some(from)) = (self.mtp_check && n > 1, tail_skip()) {
            let mut best = std::collections::HashMap::<usize, usize>::new();
            for ids in &routes {
                for (k, &e) in ids.iter().enumerate() {
                    let r = best.entry(e).or_insert(k);
                    *r = (*r).min(k);
                }
            }
            let mut skipped = 0u64;
            for (t, ids) in routes.iter_mut().enumerate() {
                for k in 1..8 {
                    let e = ids[k];
                    if best[&e] >= from && !self.cache.is_cached(il, e) {
                        ids[k] = ids[0];
                        scores[t * 8 + k] = 0.0;
                        skipped += 1;
                    }
                }
            }
            TAIL_SKIPPED.fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
        }
        lap(1, &mut clock);
        if hybrid {
            let bufs = crate::engine::hybrid::Bufs { mixed: b.mixed.ptr, moe: b.moe.ptr, h: b.h.ptr, tables: b.tables.ptr };
            self.hybrid_union(il, n, &routes, &scores, bufs, ahead)?;
            lap(3, &mut clock);
            self.each("add_gated_b", n * D, &[Arg::Ptr(b.moe.ptr), Arg::Ptr(b.sd.ptr), Arg::Ptr(b.pick.ptr), Arg::Ptr(b.block.ptr), Arg::I32(n as i32)])?;
            return Ok(n);
        }
        self.cache.begin();
        let l = &self.layers[il];
        let (h0, m0) = (self.cache.hits, self.cache.misses);
        let few = l.expert_two.is_some() && (2..=4).contains(&n) && !crate::flags::has("ADA_TWO_OFF");
        let mut pending = Vec::new();
        let tensors = [&l.experts[0], &l.experts[1], &l.experts[2]];
        // ADA_CHECK_DEFER=1 (opt-in, not yet GPU-checked): the misses' copies are queued after the cached experts' first
        // kernel instead of before it, so the GPU starts on them while the CPU queues copies
        let defer = few && self.mtp_check && !crate::flags::is("ADA_UNION_SPLIT", "0") && crate::flags::is("ADA_CHECK_DEFER", "1");
        let slots = if defer {
            self.cache.get_union_deferred(self.model, il, tensors, &routes, &mut pending)?
        } else if few && self.mtp_check && !crate::flags::is("ADA_UNION_SPLIT", "0") {
            self.cache.get_union_split(self.gpu, self.model, il, tensors, &routes, &mut pending)?
        } else {
            self.cache.get_block(self.gpu, self.model, il, tensors, &routes)?
        };
        lap(2, &mut clock);
        SMALL_MISSES.fetch_add(self.cache.misses - m0, std::sync::atomic::Ordering::Relaxed);
        SMALL_HITS.fetch_add(self.cache.hits - h0, std::sync::atomic::Ordering::Relaxed);
        if few {
            // the union of the tokens' experts, each read once (at most 32 entries)
            let mut entries: Vec<([u64; 3], [f32; 4])> = Vec::with_capacity(32);
            for t in 0..n {
                for k in 0..8 {
                    let slot = [slots[t][0][k], slots[t][1][k], slots[t][2][k]];
                    match entries.iter_mut().find(|e| e.0 == slot) {
                        // (a skipped expert stands in as the token's best one at weight 0: add, do not replace)
                        Some(e) => e.1[t] += scores[t * 8 + k],
                        None => {
                            let mut w = [0f32; 4];
                            w[t] = scores[t * 8 + k];
                            entries.push((slot, w));
                        }
                    }
                }
            }
            let e = entries.len();
            self.cache.union_experts += e as u64;
            self.cache.unions += 1;
            let mut tables = [0u64; 7 * 32];
            let mut weights = [0f32; 32 * 4];
            for (i, (slot, w)) in entries.iter().enumerate() {
                for m in 0..3 {
                    tables[2 * m * 32 + i] = slot[m];
                    tables[(2 * m + 1) * 32 + i] = slot[m] + WORDS_BYTES as u64;
                }
                weights[4 * i..4 * i + 4].copy_from_slice(w);
            }
            let (tab, wt) = (b.tables.ptr, b.scores.ptr);
            // Reorder only the gate/up jobs. Their destination slots and the
            // order of the down reduction stay identical to the control.
            let mut ready = 0;
            if !pending.is_empty() {
                let order = &mut tables[6*32..];
                let mut tail = e;
                for (i, (slot, _)) in entries.iter().enumerate() {
                    if pending.contains(&slot[0]) || pending.contains(&slot[1]) {
                        tail -= 1;
                        order[tail] = i as u64;
                    } else {
                        order[ready] = i as u64;
                        ready += 1;
                    }
                }
            }
            let len = if pending.is_empty() { 6*32 } else { 6*32+e };
            self.ring.send(self.gpu, tab, &tables[..len])?;
            self.ring.send(self.gpu, wt, &weights)?;
            let table = |i: usize| Arg::Ptr(tab + (i * 32 * 8) as u64);
            let shapes = self.layers[il].expert_two.as_ref().expect("checked");
            let (gu, down) = &shapes[match shapes.len() { 1 => 0, 3 => n - 2, _ => n - 1 }];
            let gate = |count: usize, order: u64| -> Res<()> {
                if count == 0 { return Ok(()); }
                gu.launch(crate::engine::union_blocks(gu, count).0, 256, &[table(0), table(1), table(2), table(3),
                    Arg::Ptr(b.mixed.ptr), Arg::Ptr(b.h.ptr), Arg::I32(count as i32), Arg::I32(n as i32), Arg::Ptr(order)])
            };
            if pending.is_empty() {
                gate(e, 0)?;
            } else {
                let order = tab + 6*32*8;
                gate(ready, order)?;
                if defer {
                    self.cache.send_deferred(self.gpu)?;
                }
                self.cache.wait_misses()?;
                gate(e-ready, order + (ready*8) as u64)?;
            }
            down.launch(crate::engine::union_blocks(gu, e).1, 256, &[table(4), table(5), Arg::Ptr(b.h.ptr), Arg::Ptr(wt), Arg::Ptr(b.moe.ptr), Arg::I32(e as i32), Arg::I32(n as i32)])?;
        } else {
            for (t, sl) in slots.iter().enumerate() {
                self.experts_one(il, at(&b.mixed, t * D), at(&b.moe, t * D), sl, &scores[t * 8..t * 8 + 8], t % 2)?;
            }
        }
        lap(3, &mut clock);
        self.each("add_gated_b", n * D, &[Arg::Ptr(b.moe.ptr), Arg::Ptr(b.sd.ptr), Arg::Ptr(b.pick.ptr), Arg::Ptr(b.block.ptr), Arg::I32(n as i32)])?;
        self.check_prefetch(il, n, ahead)?;
        Ok(n)
    }

    /// ADA_CHECK_AHEAD: up to `ahead` uncached experts of the next layer that its router, applied to this layer's input,
    /// ranks best, fetched behind this layer's misses (the next layer's `begin` waits for them).
    pub(crate) fn check_prefetch(&mut self, il: usize, n: usize, ahead: usize) -> Res<()> {
        if ahead > 0 {
            if n == 0 || n > 4 {
                return Err("check_prefetch supports 1 to 4 rows".into());
            }
            // the guesses in rank order across the tokens (best ranks first), uncached ones only
            let mut tops = [[0; 8]; 4];
            GUESS.with(|g| {
                let pinned = g.borrow();
                let rows = pinned.as_ref().expect("router copy queued").floats(n * 256);
                for (top, row) in tops.iter_mut().zip(rows.chunks_exact(256)) {
                    *top = crate::moe::route(row).0;
                }
            });
            let (ids, len) = check_candidates(&tops[..n], ahead,
                crate::flags::is("ADA_CHECK_CONSENSUS", "1"), |e| self.cache.is_cached(il + 1, e));
            let want = &ids[..len];
            if !want.is_empty() {
                let next = &self.layers[il + 1];
                let budget = crate::flags::var("ADA_PF_BUDGET_KB").and_then(|v| v.parse::<u64>().ok()).map(|kb| kb << 10);
                self.cache.prefetch_after_misses(self.gpu, self.model, il + 1, [&next.experts[0], &next.experts[1], &next.experts[2]], want, budget)?;
            }
        }
        Ok(())
    }

    fn expert_tail(&mut self, b: &Batch, il: usize, n: usize) -> Res<()> {
        self.expert_tail_summed(b, il, n, false)
    }

    /// As expert_tail; with `summed`, b.moe already holds each token's routed sum.
    fn expert_tail_summed(&mut self, b: &Batch, il: usize, n: usize, summed: bool) -> Res<()> {
        if !summed {
            self.each("sum8", n * 2048, &[Arg::Ptr(b.parts.ptr), Arg::Ptr(b.moe.ptr), Arg::I32(n as i32)])?;
        }
        self.mark("b expert maths")?;
        let l = &self.layers[il];
        // b.inputs_half still holds b.mixed in FP16 (the router's product, then the routed experts' conversion)
        self.mm_from(b, &l.shared_gate, b.mixed.ptr, D, b.sg.ptr, n, true)?;
        self.mm_from(b, &l.shared_up, b.mixed.ptr, D, b.su.ptr, n, true)?;
        self.mm_from(b, &l.shared_pick, b.mixed.ptr, D, b.pick.ptr, n, true)?;
        self.each("silu_mul", n * 512, &[Arg::Ptr(b.sg.ptr), Arg::Ptr(b.su.ptr), Arg::Ptr(b.sg.ptr), Arg::I32((n * 512) as i32)])?;
        self.mm(b, &l.shared_down, b.sg.ptr, 512, b.sd.ptr, n)?;
        self.each("add_gated_b", n * D, &[Arg::Ptr(b.moe.ptr), Arg::Ptr(b.sd.ptr), Arg::Ptr(b.pick.ptr), Arg::Ptr(b.block.ptr), Arg::I32(n as i32)])
    }

    /// Feeds up to `block_size()` tokens at once. With `out`, also produces the scores that follow the last one.
    pub fn prefill_block(&mut self, tokens: &[u32], out: Option<&mut [f32]>) -> Res<()> {
        let n = tokens.len();
        assert!((1..=block_size()).contains(&n));
        // The buffers borrow expert-cache slots while a prompt is read (see `end_prompt`), sized to the block: a short
        // prompt borrows little and so keeps more experts cached.
        // Attention buffers reach the prompt's end (set by the caller in `prompt_end`), not the whole context.
        let end = self.tokens.len() + n;
        self.kv_need(end)?;
        let sparse = self.sparse_rows(n);
        if self.batch.as_ref().is_some_and(|b| b.checkpoints.is_some() != self.mtp_check || b.cap < n || b.ctx < end ||
            (!sparse && end > self.window && b.stage.bytes == 0)) {
            self.end_prompt();
        }
        if self.batch.is_none() {
            let cap = if crate::flags::has("ADA_FULL_BUFFERS") { block_size() } else { n.next_multiple_of(256).min(block_size()) };
            let ctx = self.prompt_end.max(end).next_multiple_of(256).min(self.context);
            // MTP checks: buffers for 4 tokens reaching the whole context, lent once for the whole reply
            let (cap, ctx) = if self.mtp_check { (4, self.context) } else { (cap, ctx) };
            // A long prompt flushes the cache; what it held (mostly what decoding uses) comes back at the end.
            // A zero threshold also matches verifier batches after prompt_end.
            // Keep the original A/B switch and allow prompt-only refill separately.
            if self.before_prompt.is_none() && self.prompt_end.saturating_sub(self.tokens.len()) >= refill_after()
                && !(self.mtp_check && crate::flags::is("ADA_REFILL_PROMPT_ONLY", "1")) {
                let long_prompt = !self.mtp_check && self.prompt_end.saturating_sub(self.tokens.len()) >= REFILL_AFTER;
                self.before_prompt = Some(self.cache.holding(long_prompt));
            }
            let stage = if ctx > self.window && !sparse { ctx } else { 0 };
            let bytes = Batch::size(ctx, cap, stage);
            let verifier = self.verifier.as_ref().filter(|_| self.mtp_check);
            let extra = if verifier.is_some_and(|v| v.states.is_none()) {
                crate::engine::mtp::Verifier::STATE_BYTES
            } else { 0 };
            let base = self.cache.lend(bytes + extra)?;
            if crate::flags::has("ADA_P26_TRACE") {
                eprintln!("P26_TRACE batch cap={} ctx={} stage={} bytes_mib={} extra_mib={} endless_slots={}",
                    cap, ctx, stage, bytes >> 20, extra >> 20, self.cache.slots() - self.cache.extra());
            }
            let mut batch = Batch::carve(ctx, base, cap, stage);
            batch.checkpoints = verifier.map(|v| v.states.as_ref().map_or(base + bytes as u64, |s| s.ptr));
            self.batch = Some(batch);
            // room for three layers' experts to stream through (this layer's, the next one's, and a margin)
            self.cache.protect_for_prompt(3 * 768);
        }
        let b = self.batch.take().ok_or("batch buffers missing")?;
        let pos = self.tokens.len();
        self.save_states.set(b.checkpoints.unwrap_or(0));
        let result = self.run_block(&b, tokens, out.is_some());
        self.save_states.set(0);
        let done = result.and_then(|()| match out {
            Some(out) => {
                // The head works on one token: hand it the last one's residual.
                let width = if self.plain { D } else { WIDE };
                self.each("copy_f32", width, &[Arg::Ptr(at(&b.res, (n - 1) * width)), Arg::Ptr(self.residual_ptr()), Arg::I32(width as i32)])?;
                self.logits(out)
            }
            // the next block queues behind this one (ADA_BLOCK_SYNC=1: wait for it)
            None if crate::flags::has("ADA_BLOCK_SYNC") => self.gpu.sync(),
            None => Ok(()),
        });
        // MTP: a check keeps both tokens' hidden states; a prompt block fills the draft layer's cache
        let done = done.and_then(|()| match &self.verifier {
            Some(m) if self.mtp_check => self.each("copy_f32", self.check_rows * WIDE, &[Arg::Ptr(b.res.ptr), Arg::Ptr(m.hk.ptr), Arg::I32((self.check_rows * WIDE) as i32)]),
            _ if self.mtp.is_some() && self.mtp_fill_needed(pos, n) => self.mtp_fill_block(&b, pos, n),
            _ => Ok(()),
        });
        self.batch = Some(b);
        done
    }

    /// Whether a prompt block at `pos..pos + n` fills the draft layer's cache. Above the FP16 window (tiered MTP) only
    /// the blocks within a window (and one block) of the prompt's end do: the draft layer then attends to the recent
    /// text and zeros (its host tier starts zeroed) for the rest. Drafts are only proposals that the main model checks,
    /// so the reply is the same; this saves the draft layer and the last layer's experts on the older blocks.
    /// ADA_MTP_FILL_ALL=1: every block, as before.
    pub(crate) fn mtp_fill_needed(&self, pos: usize, n: usize) -> bool {
        if crate::flags::is("ADA_MTP_FILL", "0") { return false; }
        if self.window >= self.context || self.feeding.is_empty() || crate::flags::is("ADA_MTP_FILL_ALL", "1") {
            return true;
        }
        pos + n + self.window + self.feed_block > self.feeding.len()
    }

    /// The draft layer over a prompt block: its input for position q is the main model's hidden state at q - 1 (the
    /// previous block's last, then this block's) with the embedding of token q; only its attention cache is kept.
    fn mtp_fill_block(&self, b: &Batch, pos: usize, n: usize) -> Res<()> {
        let m = self.mtp.as_ref().expect("checked by the caller");
        // h: rows q - 1 into b.wide, and this block's last as the next h_prev
        self.each("copy_f32", WIDE, &[Arg::Ptr(m.h_prev.ptr), Arg::Ptr(b.wide.ptr), Arg::I32(WIDE as i32)])?;
        if n > 1 {
            self.each("copy_f32", (n - 1) * WIDE, &[Arg::Ptr(b.res.ptr), Arg::Ptr(at(&b.wide, WIDE)), Arg::I32(((n - 1) * WIDE) as i32)])?;
        }
        self.each("copy_f32", WIDE, &[Arg::Ptr(at(&b.res, (n - 1) * WIDE)), Arg::Ptr(m.h_prev.ptr), Arg::I32(WIDE as i32)])?;
        // the block's token embeddings, still in page-locked memory from run_block
        let pinned = self.embd_pinned.as_ref().ok_or("no embeddings for the draft layer")?;
        // SAFETY: the buffer holds this block's n x D embeddings and is rewritten only by the next block.
        unsafe { crate::cuda::copy_direct(b.block.ptr, pinned.as_ptr(), n * D * 4, &crate::cuda::Stream::main())? };
        self.norm(b.wide.ptr, m.hnorm.ptr, b.gate.ptr, n * WIDE, D, WIDE)?;
        self.norm(b.block.ptr, m.enorm.ptr, b.mixed.ptr, n * D, D, D)?;
        self.each("mtp_concat", n * 4 * 4096, &[Arg::Ptr(b.mixed.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(b.parts.ptr), Arg::I32(n as i32)])?;
        // eh_proj on 4 rows per token, in pieces that fit the FP16 input scratch
        let rows = 4 * n;
        let per = (b.inputs_half.bytes / (4096 * 2)).min(rows).max(1);
        for r0 in (0..rows).step_by(per) {
            let k = per.min(rows - r0);
            self.mm(b, &m.eh_proj, at(&b.parts, r0 * 4096), 4096, at(&b.res, r0 * D), k)?;
        }
        self.mix_block(b, &m.attn_mixer, n, false)?;
        // Only the draft layer's caches outlive a prompt block (its attention output is never read), so by default only
        // what fills them runs: keys, values and the indexer's keys. ADA_MTP_FILL_FULL=1: the whole layer, as before.
        if crate::flags::has("ADA_MTP_FILL_FULL") {
            return self.sequence_block(b, &m.mix, LAYERS, pos, n);
        }
        self.attention_cache_block(b, &m.mix, pos, n)
    }

    /// An attention layer's cache writes for tokens `pos..pos + n` without its output: the keys and values (normed,
    /// rotated, into the GPU ring and the host tier) and the QSA indexer's keys (its ring and pooled blocks). Matches
    /// what `sequence_block` writes to the caches, op for op.
    fn attention_cache_block(&self, b: &Batch, mix: &Mix, pos: usize, n: usize) -> Res<()> {
        let Mix::Attention { k, v, k_norm, keys, values, host, qsa, .. } = mix else {
            return Err("the draft layer is not an attention layer".into());
        };
        if pos + n > self.context {
            return Err("the context is full".into());
        }
        let count = Arg::I32(n as i32);
        self.mm_from(b, k, b.mixed.ptr, D, b.keys.ptr, n, true)?;
        self.norm(b.keys.ptr, k_norm.ptr, b.sg.ptr, n * 512, 256, 256)?;
        self.mm_from(b, v, b.mixed.ptr, D, b.su.ptr, n, true)?;
        let pos3 = Arg::Ptr(self.mpos.ptr + (pos * 12) as u64);
        self.each("rope_mb", n * 2 * 32, &[Arg::Ptr(b.sg.ptr), Arg::I32(2 * n as i32), Arg::I32(256), Arg::I32(2), pos3, Arg::F32(ROPE_BASE)])?;
        let end = pos + n;
        let (hk, hv) = host.as_ref().map_or((0, 0), |h| (h.k, h.v));
        self.run("kv_put", n, 128, &[Arg::Ptr(b.sg.ptr), Arg::Ptr(b.su.ptr), Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::I32(self.window as i32), Arg::Ptr(hk), Arg::Ptr(hv), Arg::I32(pos as i32), count, Arg::I32(crate::engine::kv_round8())])?;
        if let Some(x) = qsa {
            let qs = Qsa::new(b.cap, b.ctx);
            let raw = b.qsa.ptr + qs.raw as u64;
            self.mm_from(b, &x.k, b.mixed.ptr, D, raw, n, true)?;
            let new_blocks = end / QSA_POOL - pos / QSA_POOL;
            if new_blocks > 0 {
                self.run("qsa_pool", new_blocks, 128, &[Arg::Ptr(raw), Arg::Ptr(x.ring.ptr), Arg::I32(pos as i32), Arg::I32(end as i32), Arg::Ptr(x.k_norm.ptr), Arg::Ptr(x.pooled.ptr), Arg::F32(EPS), Arg::F32(ROPE_BASE), Arg::Ptr(self.mpos.ptr)])?;
            }
            self.each("qsa_ring", QSA_POOL * 128, &[Arg::Ptr(raw), Arg::Ptr(x.ring.ptr), Arg::I32(pos as i32), Arg::I32(end as i32)])?;
        }
        Ok(())
    }

    fn run_block(&mut self, b: &Batch, tokens: &[u32], need_last: bool) -> Res<()> {
        crate::cuda::gap_mark(9);
        let n = tokens.len();
        let pos = self.tokens.len();
        // this block's per-layer embeddings, unless the previous block started them: read from the file while the
        // embeddings and layer 0 are prepared and computed
        if self.layers.iter().any(|l| l.ple.is_some()) && self.ple_ahead.lock().unwrap().as_ref().is_none_or(|a| a.0 != pos || a.1 != n) {
            let history: Vec<u32> = [&self.tokens[..], tokens].concat();
            self.start_ple(&history, pos, n)?;
        }
        let table = self.model.tensor("token_embd.weight")?;
        let row = D / table.kind.block().0 * table.kind.block().1;
        let mut embd = vec![0f32; n * D];
        for (t, &token) in tokens.iter().enumerate() {
            // a picture's token takes its encoder output in place of a token embedding
            if let Some(s) = self.image_at(pos + t) {
                embd[t * D..][..D].copy_from_slice(&s.embd[(pos + t - s.start) * D..][..D]);
            } else {
                let start = token as usize * row;
                let bytes = self.model.data(table).get(start..start + row).ok_or("token out of range")?;
                quant::decode(table.kind, bytes, &mut embd[t * D..][..D]);
            }
        }
        // sent from page-locked memory behind the previous block's work (which ended long before this buffer is
        // rewritten: the CPU never runs more than a layer ahead), then spread over the 4 streams
        if self.embd_pinned.as_ref().is_none_or(|p| p.len() < embd.len() * 4) {
            self.embd_pinned = Some(crate::cuda::Pinned::new(block_size() * D * 4)?);
        }
        let pinned = self.embd_pinned.as_mut().expect("just made");
        pinned.slice()[..embd.len() * 4].copy_from_slice(unsafe { std::slice::from_raw_parts(embd.as_ptr().cast::<u8>(), embd.len() * 4) });
        // SAFETY: see above.
        if self.plain {
            unsafe { crate::cuda::copy_direct(b.res.ptr, pinned.as_ptr(), embd.len() * 4, &crate::cuda::Stream::main())? };
        } else {
            unsafe { crate::cuda::copy_direct(b.block.ptr, pinned.as_ptr(), embd.len() * 4, &crate::cuda::Stream::main())? };
            self.each("hc_spread", n * WIDE, &[Arg::Ptr(b.block.ptr), Arg::Ptr(b.res.ptr), Arg::I32(n as i32)])?;
        }
        self.tokens.extend_from_slice(tokens);
        self.assign_positions(pos, n)?;
        // the first layer's experts start coming in while the layers before them compute
        if group_on_gpu(n) {
            let all: Vec<usize> = (0..256).collect();
            let first = &self.layers[0];
            self.cache.prefetch(self.gpu, self.model, 0, [&first.experts[0], &first.experts[1], &first.experts[2]], &all)?;
        }
        // An intermediate block skips the last layer's experts: its prefetch must not fetch them either.
        self.last_experts = need_last || self.mtp_check || (self.mtp.is_some() && self.mtp_fill_needed(pos, n));
        let mut n = n;
        let fuse = !self.plain && n > 8 && half_dense() && !crate::flags::has("ADA_MIX_OLD")
            && crate::flags::is("ADA_COMBINE_RMS", "1");
        let mut pending = false;
        for il in 0..LAYERS {
            self.df_capture(il,pos,n,b.res.ptr)?;
            crate::cuda::gap_mark(1);
            if self.layers[il].ple.is_some() {
                self.ple_block(b, il, pos, n)?;
            }
            self.mark("b other")?;
            self.mix_block(b, &self.layers[il].attn_mixer, n, pending)?;
            self.mark("b mixers")?;
            self.sequence_block(b, &self.layers[il].mix, il, pos, n)?;
            self.mark(if il % 4 == 3 { "b attention" } else { "b deltanet" })?;
            let experts = il + 1 < LAYERS || self.last_experts;
            if !fuse || !experts { self.combine_block(b, n)?; }
            // The last layer's experts only matter for the token whose scores are wanted.
            // (MTP needs every token's last hidden state)
            if experts {
                self.mix_block(b, &self.layers[il].ffn_mixer, n, fuse)?;
                self.mark("b mixers")?;
                n = self.expert_block(b, il, n)?;
                // PLE needs the completed residual before the next mixer.
                pending = fuse && il+1 < LAYERS && self.layers[il+1].ple.is_none();
                if !pending { self.combine_block(b, n)?; }
            }
        }
        crate::cuda::gap_mark(10);
        self.check_rows = n;
        Ok(())
    }

    /// Per-layer embeddings depend on the tokens before each one: done token by token (one layer has them).
    fn ple_block(&mut self, b: &Batch, il: usize, pos: usize, n: usize) -> Res<()> {
        if crate::flags::has("ADA_PLE_ONE_BY_ONE") {
            return self.ple_tokens(b, il, pos, n);
        }
        // each token's embedding rows (hashed from it and the tokens before), read from the file in parallel and decoded:
        // started during the previous block when this one was known, else now
        let mut clock = std::time::Instant::now();
        let ahead = self.ple_ahead.lock().unwrap().take();
        let (rows, emb) = match ahead {
            Some((p, k, rows, rx)) if p == pos && k == n => (rows, rx.recv().map_err(|_| "per-layer embedding job failed")?),
            _ => {
                let rows: Vec<usize> = (0..n).flat_map(|t| self.ple_rows(&self.tokens[..pos + t + 1])).collect();
                let emb = self.ple_job(rows.clone())?();
                (rows, emb)
            }
        };
        if let Some(dir) = crate::flags::var("ADA_PLE_DUMP") {
            self.dump_ple(dir, &rows, &emb, pos, n);
        }
        lap(4, &mut clock);
        assert_eq!(emb.len(), n * D, "per-layer embedding width");
        // the next block's, in the background
        let next = pos + n;
        if self.feeding.len() > next && self.feeding[..next] == self.tokens[..next] {
            let k = (self.feeding.len() - next).min(self.feed_block);
            let history = self.feeding.clone();
            self.start_ple(&history, next, k)?;
        }
        // sent from page-locked memory without waiting for the GPU (the previous block has finished with it)
        if self.ple_pinned.as_ref().is_none_or(|p| p.len() < emb.len() * 4) {
            self.ple_pinned = Some(crate::cuda::Pinned::new(block_size() * D * 4)?);
        }
        let pinned = self.ple_pinned.as_mut().expect("just made");
        pinned.slice()[..emb.len() * 4].copy_from_slice(unsafe { std::slice::from_raw_parts(emb.as_ptr().cast::<u8>(), emb.len() * 4) });
        // SAFETY: the buffer is rewritten only by the next block's call, after this block's work has finished (the
        // block ends with a synchronisation).
        unsafe { crate::cuda::copy_direct(b.mixed.ptr, pinned.as_ptr(), emb.len() * 4, &crate::cuda::Stream::main())? };
        if crate::flags::has("ADA_SYNC_DEBUG") {
            self.gpu.sync().map_err(|e| format!("ple copy: {e}"))?;
        }
        let p = self.layers[il].ple.as_ref().expect("checked by the caller");
        self.mm(b, &p.key, b.mixed.ptr, D, b.wide.ptr, n)?;
        self.mm(b, &p.value, b.mixed.ptr, D, b.block.ptr, n)?;
        self.norm(b.wide.ptr, p.norm_key.ptr, b.xn.ptr, n * WIDE, D, WIDE)?;
        self.norm(b.res.ptr, p.norm_query.ptr, b.gate.ptr, n * WIDE, D, WIDE)?;
        self.run("ple_gate_b", n * HC, 256, &[Arg::Ptr(b.xn.ptr), Arg::Ptr(b.gate.ptr), Arg::Ptr(b.block.ptr), Arg::Ptr(b.big.ptr), Arg::I32(D as i32)])?;
        // history: the 9 positions before the block from the ring (position q lives in slot q % 10), then the block
        for k in 0..9 {
            let slot = (pos + PLE_RING - 9 + k) % PLE_RING;
            self.each("copy_f32", WIDE, &[Arg::Ptr(at(&p.history, slot * WIDE)), Arg::Ptr(at(&b.history, k * WIDE)), Arg::I32(WIDE as i32)])?;
        }
        self.norm(b.big.ptr, p.norm_conv.ptr, at(&b.history, 9 * WIDE), n * WIDE, D, WIDE)?;
        self.each("conv_dil_b", n * WIDE, &[Arg::Ptr(b.history.ptr), Arg::Ptr(p.conv.ptr), Arg::Ptr(b.wide.ptr), Arg::I32(WIDE as i32), Arg::I32(n as i32)])?;
        for t in n.saturating_sub(10)..n {
            let slot = (pos + t) % PLE_RING;
            self.each("copy_f32", WIDE, &[Arg::Ptr(at(&b.history, (9 + t) * WIDE)), Arg::Ptr(at(&p.history, slot * WIDE)), Arg::I32(WIDE as i32)])?;
        }
        self.each("add2", n * WIDE, &[Arg::Ptr(b.res.ptr), Arg::Ptr(b.big.ptr), Arg::Ptr(b.wide.ptr), Arg::I32((n * WIDE) as i32)])
    }

    /// The same one token at a time (ADA_PLE_ONE_BY_ONE), for comparison.
    fn ple_tokens(&mut self, b: &Batch, il: usize, pos: usize, n: usize) -> Res<()> {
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

    /// Starts reading the per-layer embeddings of positions pos .. pos + n (history holds at least those tokens).
    fn start_ple(&self, history: &[u32], pos: usize, n: usize) -> Res<()> {
        let rows: Vec<usize> = (0..n).flat_map(|t| self.ple_rows(&history[..pos + t + 1])).collect();
        let job = self.ple_job(rows.clone())?;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(job());
        });
        *self.ple_ahead.lock().unwrap() = Some((pos, n, rows, rx));
        Ok(())
    }

    /// Largest preferred prompt block whose buffers fit in the expert cache at `end`.
    pub fn prompt_block(&self, end: usize) -> usize {
        let ctx = end.next_multiple_of(256).min(self.context);
        let stage = if ctx > self.window { ctx } else { 0 };
        let fits = |size: usize| Batch::size(ctx, size, stage) <= self.cache.lendable();
        let cap = prompt_capacity(block_size(), fits);
        if crate::flags::is("ADA_BALANCE", "1") {
            balance(end.saturating_sub(self.tokens.len()), cap)
        } else { cap }
    }

    /// Gives the prompt buffers' memory back to the expert cache.
    pub fn end_prompt(&mut self) {
        if self.batch.take().is_some() {
            self.cache.give_back();
        }
        if let Some(keys) = self.before_prompt.take() {
            let started = std::time::Instant::now();
            let layers = &self.layers;
            match self.cache.refill(self.gpu, self.model, &keys, |il, m| &layers[il].experts[m]) {
                Ok(n) if crate::flags::has("ADA_PROFILE") => eprintln!("refilled {n} expert matrices in {:.0} ms", started.elapsed().as_secs_f64() * 1e3),
                Ok(_) => {}
                Err(e) => eprintln!("could not refill the expert cache: {e}"),
            }
        }
    }
}

// Preserve rank interleaving. Consensus spends bandwidth only on experts
// predicted by multiple rows. Neither mode changes actual router choices.
fn check_candidates(tops: &[[usize; 8]], budget: usize, consensus: bool,
                    mut cached: impl FnMut(usize) -> bool) -> ([usize; 32], usize) {
    let mut out = [0; 32];
    let mut len = 0;
    let mut votes = [0u8; 256];
    if consensus {
        for &id in tops.iter().flatten() { votes[id] += 1; }
    }
    for rank in 0..8 {
        for row in tops {
            if len == budget.min(out.len()) { return (out, len); }
            let id = row[rank];
            if (!consensus || votes[id] >= 2) && !out[..len].contains(&id) && !cached(id) {
                out[len] = id;
                len += 1;
            }
        }
    }
    (out, len)
}

#[test]
fn prefetch_order_and_consensus() {
    let rows = [[9, 1, 2, 3, 4, 5, 6, 7], [8, 2, 1, 3, 10, 11, 12, 13]];
    let (ids, n) = check_candidates(&rows, 4, false, |id| id == 1);
    assert_eq!(&ids[..n], &[9, 8, 2, 3]);
    let (ids, n) = check_candidates(&rows, 4, true, |id| id == 1);
    assert_eq!(&ids[..n], &[2, 3]);
    assert_eq!(check_candidates(&rows, 0, true, |_| false).1, 0);
}
