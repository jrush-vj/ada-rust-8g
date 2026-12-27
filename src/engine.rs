//! Qwen4 (qwen4exp), one token at a time: per-layer embeddings, hyper-connections, gated DeltaNet and attention
//! layers, and the mixture of experts. The structure follows llama.cpp's qwen4exp graph.

use crate::cache::{Cache, WORDS_BYTES};
use crate::prefill::Batch;
use crate::cuda::{Arg, Gpu, Kernel, Mem, Pinned, Res, Ring};
use crate::gguf::{Model, Tensor};
use crate::quant::{self, Kind};
use crate::weights::Matrix;
use std::collections::HashMap;

mod draft;
pub(crate) mod mtp;
pub(crate) mod kv_pages;
pub(crate) mod hybrid;

pub(crate) const D: usize = 2048;
pub(crate) const HC: usize = 4;
pub(crate) const WIDE: usize = D * HC;
pub(crate) const EPS: f32 = 1e-6;
pub(crate) const ROPE_BASE: f32 = 1e7;
const ROPE_DIMS: i32 = 64;
pub(crate) const LAYERS: usize = 40;

/// One mixer: norm weight, and for Qwen4's hyper-connections a down (+ inject) and up matrix.
pub(crate) struct Mixer {
    pub norm: Mem,
    pub down: Option<Matrix>,
    pub up: Option<Matrix>,
}

pub(crate) enum Mix {
    /// Gated DeltaNet with its convolution history and state. Qwen3.5/3.6 adds separate gate and alpha projections.
    Delta { qkvz: Matrix, beta_alpha: Matrix, dt: Mem, a: Mem, conv: Mem, norm: Mem, out: Matrix, history: Mem, state: Mem,
            z: Option<Matrix>, alpha: Option<Matrix> },
    /// Full attention with its key/value cache.
    /// Keys and values in FP16, the last `window` positions (a ring; see kernels/kv.cuh), and every position in 8 bits in
    /// `host` when the context is longer than the window; `qsa` when the layer selects blocks of earlier tokens (see
    /// kernels/qsa.cuh).
    Attention { q: Matrix, k: Matrix, v: Matrix, q_norm: Mem, k_norm: Mem, out: Matrix, keys: Mem, values: Mem, host: Option<HostKv>, qsa: Option<Qsa> },
}

/// The host tier of one layer's cache: keys and values of every position, q8 rows of KV_ROW bytes per (position, key
/// head), page-locked and read by the GPU over PCIe; `k`/`v` are the addresses the GPU uses.
pub(crate) struct HostKv {
    _keys: Pinned,
    _values: Pinned,
    pub k: u64,
    pub v: u64,
    /// Decoding's GPU cache of old blocks (kernels/kv.cuh, far_plan): `slots` blocks of 8 KB, their tags and claims.
    pub far: Mem,
    pub tags: Mem,
    pub claim: Mem,
    pub slots: usize,
    /// ADA_KV_PAGES=1: the page table that replaces `far` (engine/kv_pages.rs); tags and claim are its pages'.
    pub pages: Option<kv_pages::Pages>,
}

impl HostKv {
    /// Zero keys and values (q8 rows with zero scales): positions never written read as empty.
    pub(crate) fn zero(&self) {
        self._keys.zero();
        self._values.zero();
    }
}

fn host_tier(window: usize, context: usize) -> Res<Option<HostKv>> {
    host_tier_with(window, context, far_slots(), None)
}

pub(crate) fn host_tier_with(window: usize, context: usize, slots: usize, pages: Option<kv_pages::Pages>) -> Res<Option<HostKv>> {
    if window >= context { return Ok(None); }
    let (keys, values) = (Pinned::new(context * 2 * KV_ROW)?, Pinned::new(context * 2 * KV_ROW)?);
    Ok(Some(HostKv {
        k: keys.device_ptr()?, v: values.device_ptr()?, _keys: keys, _values: values,
        far: Mem::new(if pages.is_some() { 4 } else { slots * 8192 })?, tags: zeroed(slots)?, claim: zeroed(slots)?, slots, pages,
    }))
}

/// Old blocks per layer that decoding keeps on the GPU: ADA_FAR (default 2048, 16 MB per layer; 0: none, every old
/// block is read from the host tier).
fn far_slots() -> usize {
    crate::flags::var("ADA_FAR").and_then(|v| v.parse().ok()).unwrap_or(2048usize)
}

/// ADA_KV_ROUND8=1 (diagnosis): the GPU ring holds keys and values rounded as the q8 host tier stores them.
pub(crate) fn kv_round8() -> i32 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    i32::from(*ON.get_or_init(|| crate::flags::has("ADA_KV_ROUND8")))
}

/// ADA_UNION_RB: rows a warp takes in the native union kernels of MTP checks (kernels/packed.cuh union_gateup/down,
/// one kernel per token count, bit-identical to the 4-wide ones): 2 (default) or 4; 0 = the old 4-wide kernels.
pub(crate) fn union_rb() -> usize {
    static RB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *RB.get_or_init(|| match crate::flags::var("ADA_UNION_RB").as_deref() { Some("0") => 0, Some("4") => 4, _ => 2 })
}

/// Blocks for the union kernel `gu` of `count` entries: (gate/up, down).
pub(crate) fn union_blocks(gu: &crate::cuda::Kernel, count: usize) -> (u32, u32) {
    let rb = match gu.name().as_bytes().get(2) { Some(b'x') => 2, Some(b'y') => 4, _ => 0 };
    if rb == 0 { return (((count * 64) as u32).min(512), 256); }
    (((count * 512 / rb).div_ceil(8) as u32).clamp(1, 96), (2048 / rb).div_ceil(8) as u32)
}

/// Packed bytes per head. If both experimental features are selected, kv3 takes precedence.
pub(crate) const KV_ROW: usize = if cfg!(feature="kv3") {128} else if cfg!(feature="kv4") {160} else {272};

/// Positions kept on the GPU in FP16 when the context is longer: ADA_WINDOW (default 32768; at least a prompt block, and
/// more than the 2051 positions a query sees before QSA starts selecting).
pub(crate) fn window_for(context: usize) -> usize {
    let w = crate::flags::var("ADA_WINDOW").and_then(|v| v.parse().ok()).unwrap_or(32768usize).max(crate::prefill::block_size().max(2560));
    if qsa_off() { context } else { w.min(context) }
}

/// Qwen4's block selection for a full-attention layer: the indexer's projections and norms, the raw keys of the
/// unfinished block (4 x 128) and one pooled key per complete block (context / 4 x 128).
pub(crate) struct Qsa {
    pub q: Matrix,
    pub k: Matrix,
    pub q_norm: Mem,
    pub k_norm: Mem,
    pub ring: Mem,
    pub pooled: Mem,
}

/// ADA_NO_QSA=1: every earlier token, as before QSA was implemented (for comparison).
pub(crate) fn qsa_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| crate::flags::has("ADA_NO_QSA"))
}

/// Blocks a query attends to at most (2048 tokens), and tokens per block.
pub(crate) const QSA_TOP: usize = 512;
pub(crate) const QSA_POOL: usize = 4;

/// Ring sizes for state kept by position: QSA's raw indexer keys (an unfinished block needs 3), DeltaNet's convolution
/// inputs (3 earlier ones) and the per-layer embeddings' (9). Twice what is needed, so that an MTP check can write up
/// to 4 positions and go back without losing any position still needed.
pub(crate) const QSA_RING: usize = 8;
pub(crate) const CONV_RING: usize = 8;
pub(crate) const PLE_RING: usize = 16;

pub(crate) struct Ple {
    pub key: Matrix,
    pub value: Matrix,
    pub norm_key: Mem,
    pub norm_query: Mem,
    pub norm_conv: Mem,
    pub conv: Mem,
    /// The last 10 normalised gated values (the convolution has 4 taps, 3 tokens apart).
    pub history: Mem,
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
    /// Gate and up together, when they have the same type.
    pub expert_gateup: Option<Kernel>,
    ordered_gateup: Option<Kernel>,
    /// The down projection with each expert in the row of its router rank (decoding's exact, cache-independent sum).
    expert_parts: Kernel,
    /// The same two for the first n of the 8 entries (gate+up when they share a type, else None; down).
    pub expert_few: (Option<Kernel>, Kernel),
    /// For routing on the GPU: gate+up and down kernels that read uncached experts from host memory, and the bytes of
    /// one 256-weight block of each (gate/up, down).
    pub expert_mixed: Option<(Kernel, Kernel, usize, usize)>,
    pub expert_grouped: [Kernel; 3],
    /// The same on the tensor cores (gate, up, down).
    pub expert_tc: [Kernel; 3],
    /// Pipelined prompt kernels (kernels/expert.cu, tc2): gate and up together when they share a type, and down; with
    /// the shared memory each needs.
    pub expert_tc2: Option<Tc2>,
    /// Up to 4 tokens' experts at once, each expert read once (MTP checks): gate/up and down.
    pub expert_two: Option<Vec<(Kernel, Kernel)>>,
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
    /// The routed experts that were not cached, when they run apart from the others.
    a2: Mem,
    /// The routed experts computed on the CPU.
    a3: Mem,
    /// The 8 routed experts' outputs, each in the row of its router rank (summed in that order by combine_moe_parts).
    parts8: Mem,
    b: Mem,
    c: Mem,
    d: Mem,
    big: Mem,
    big2: Mem,
    logits8: Mem,
    experts_g: Mem,
    experts_u: Mem,
    scores: Mem,
    tables: Mem,
    /// Routing on the GPU: the expert table it fills per layer, and the experts each layer chose this token.
    xt: Mem,
    ids: Mem,
    /// Room for the original blocks of up to 24 uncached experts (3 matrices x 8) of one layer.
    staging: Mem,
    /// Per layer: slots the GPU filled (keys, then counts at 320), and per entry its repack target and whether it missed.
    took: Mem,
    targets: Mem,
    missing: Mem,
    /// QSA in decoding: raw indexer key (128), indexer query (512), block scores and flags (context / 4 each), cells.
    qsa: Mem,
    attn: Mem,
    logits: Mem,
    winners: Mem,
    selected: Mem,
    /// Sampling candidates: a count, then up to CANDIDATES (id, logit bits) pairs.
    candidates: Mem,
}

pub struct Engine<'g> {
    pub(crate) gpu: &'g Gpu,
    pub model: &'g Model,
    /// Standard residual stream (Qwen3.5/3.6) instead of Qwen4's hyper-connections.
    pub(crate) plain: bool,
    pub(crate) layers: Vec<Layer>,
    pub(crate) batch: Option<Batch>,
    pub(crate) blas: crate::blas::Blas,
    head: Mixer,
    output: Matrix,
    s: Scratch,
    pub(crate) ring: Ring,
    pub(crate) pinned: Pinned,
    /// The experts' input, for experts computed on the CPU; and the threads that compute them.
    pinned_x: Pinned,
    cpu_pool: Option<rayon::ThreadPool>,
    pub(crate) copier: crate::cuda::Stream,
    /// Where `prefetch_next` pulls weights into L2.
    l2_stream: crate::cuda::Stream,
    pub(crate) routed: crate::cuda::Event,
    pub(crate) landed: crate::cuda::Event,
    k: HashMap<&'static str, Kernel>,
    pub cache: Cache,
    pub context: usize,
    /// Positions whose keys and values the GPU holds in FP16 (the whole context unless it is longer than ADA_WINDOW).
    pub window: usize,
    pub vocab: usize,
    /// The next layer's experts, guessed from this layer's input, and how often such guesses were right.
    pub guess: Option<[usize; 12]>,
    pub guess_slots: usize,
    pub guess_right: usize,
    pub guess_right12: usize,
    /// The experts the last expert half used.
    pub chosen: [usize; 8],
    /// Experts chosen on the GPU, with no per-layer stop (off for `verify-model`, which compares choices).
    pub gpu_route: bool,
    /// Tokens already in the state.
    pub tokens: Vec<u32>,
    eos: u32,
    ple_hash: PleHash,
    /// Direct reads of the per-layer embedding rows with a row cache (None: through the file mapping)
    ple_io: Option<std::sync::Arc<crate::ple_io::PleReader>>,
    /// The next token's per-layer embedding rows, read from the file on another thread while layer 0 computes.
    ple_next: std::sync::Mutex<Option<(usize, Vec<usize>, std::sync::mpsc::Receiver<Vec<f32>>)>>,
    /// The state after a system prompt, kept to start later conversations that begin with it.
    pub saved: Option<Snapshot>,
    /// P24: the state after the last long prompt (at most one snapshot, bounded by the GPU window) and its next-token
    /// logits, for reusing a repeated or extended prompt without reprocessing it.
    prefix: Option<(Snapshot, Vec<f32>)>,
    /// Where the prompt being fed ends, so prompt buffers need not reach the whole context.
    pub(crate) prompt_end: usize,
    /// What the expert cache held before a long prompt streamed every expert through it, put back when it ends.
    pub(crate) before_prompt: Option<Vec<(u32, u32, u32)>>,
    /// The whole token sequence the prompt being fed will leave (set by `feed`), so that the next block's per-layer
    /// embeddings can be read from the file while this block computes; the job reading them, for (position, count);
    /// and page-locked room to send a block's embeddings without stopping the GPU.
    pub(crate) feeding: Vec<u32>,
    /// The block size `feed` cuts the prompt into.
    pub(crate) feed_block: usize,
    /// Attention ring rows from here on are lent to the expert cache (`window` when none are).
    kv_lent_from: usize,
    pub(crate) ple_ahead: std::sync::Mutex<Option<(usize, usize, Vec<usize>, std::sync::mpsc::Receiver<Vec<f32>>)>>,
    pub(crate) ple_pinned: Option<Pinned>,
    pub(crate) embd_pinned: Option<Pinned>,
    /// MTP drafting (ADA_MTP=1), and while one of its checks runs: where the DeltaNet states after its first token go,
    /// and that prompt blocks keep both hidden states instead of filling the draft layer's cache.
    draft: Option<draft::Draft>,
    pub(crate) mtp: Option<mtp::Mtp>,
    pub(crate) verifier: Option<mtp::Verifier>,
    pub(crate) save_states: std::cell::Cell<u64>,
    pub(crate) mtp_check: bool,
    /// During a check: how many tokens it started with, and how many are still computed (trailing drafts are dropped,
    /// layer by layer, when their experts would mostly have to come over PCIe).
    pub(crate) check_n: usize,
    pub(crate) check_rows: usize,
    /// Whether the block being fed runs the last layer's experts (only the block with the wanted scores, MTP and checks).
    pub(crate) last_experts: bool,
    /// Each token's M-RoPE position (t, h, w) on the host and the GPU; text has t = h = w. `pos_next` is the next text
    /// position: after a picture it jumps by the larger side of its grid, not by its token count.
    pub(crate) mpos_host: Vec<[i32; 3]>,
    pub(crate) mpos: Mem,
    pub(crate) pos_next: i32,
    /// The pictures of the conversation: where their tokens start, and their embeddings.
    pub images: Vec<ImageSpan>,
}

/// A picture's place in the token sequence (its tokens are the image token id, for the per-layer embeddings) and its
/// encoder output, a row of 2048 values per token.
pub struct ImageSpan {
    pub start: usize,
    pub nx: usize,
    pub ny: usize,
    pub hash: u64,
    pub embd: Vec<f32>,
    /// The text position of its first token, once fed.
    pub pos0: i32,
}

impl ImageSpan {
    pub fn len(&self) -> usize {
        self.nx * self.ny
    }
}

/// Everything a prompt leaves on the GPU, copied to host memory: DeltaNet states and convolution histories, the
/// attention keys and values so far, and the per-layer embedding history.
pub struct Snapshot {
    pub tokens: Vec<u32>,
    /// Every part back to back in one buffer, at `ranges`: read straight from the GPU into place, or a saved file's
    /// buffer exactly as read from disk (loading copies nothing).
    data: std::sync::Arc<Vec<u8>>,
    ranges: Vec<(usize, usize)>,
    /// P112: host KV tier slices (keys, values per attention layer, in layer order) when the snapshot is longer than
    /// the GPU window. Empty for window-bounded snapshots, which rebuild the tier from the ring on restore.
    host: Vec<(usize, usize)>,
    /// P112: a snapshot longer than the GPU window is streamed to this file instead of kept in RAM (`ranges` and
    /// `host` are offsets in it), then read back part by part on restore.
    file: Option<(std::path::PathBuf, usize)>,
    mpos: Vec<[i32; 3]>,
    pos_next: i32,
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

/// Experts fetched ahead per layer (ADA_AHEAD; off by default: it raised the hit rate 4 points but not the speed).
fn guess_size() -> usize {
    static K: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *K.get_or_init(|| crate::flags::var("ADA_AHEAD").and_then(|v| v.parse().ok()).map_or(0, |k: usize| k.min(12)))
}

/// Cached experts computed while the uncached ones come in, unless ADA_NO_SPLIT is set.
fn split_misses() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::flags::has("ADA_NO_SPLIT"))
}

/// Threads for experts computed on the CPU (ADA_CPU_EXPERTS=n; 0 = off). Off by default until measured.
fn cpu_threads() -> Option<usize> {
    crate::flags::var("ADA_CPU_EXPERTS").and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0)
}

/// Blocks for the experts' input and down products (ADA_EXPERT_BLOCKS=in,down).
fn expert_blocks() -> (u32, u32) {
    static B: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let v = std::env::var("ADA_EXPERT_BLOCKS").unwrap_or_default();
        let mut p = v.split(',').map(|x| x.trim().parse().ok());
        (p.next().flatten().unwrap_or(512), p.next().flatten().unwrap_or(256))
    })
}

/// ADA_DECODE_TAIL_SKIP=R (1 to 7): missed experts at router rank R or lower are skipped in decoding (Strata's route tail skip).
pub(crate) fn decode_tail_skip() -> Option<usize> {
    static R: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *R.get_or_init(|| crate::flags::var("ADA_DECODE_TAIL_SKIP").and_then(|v| v.parse().ok()).filter(|r: &usize| (1..8).contains(r)))
}

/// Decoding's routed experts summed in router rank order whatever is cached (ADA_EXACT_SUM=0: the old cached-first sums).
fn exact_sum() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::flags::is("ADA_EXACT_SUM", "0"))
}

/// ADA_DEBUG_SKIP_MISSES, read once (the per-layer path used to read the environment every layer of every token).
fn debug_skip_misses() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::flags::has("ADA_DEBUG_SKIP_MISSES"))
}

/// The fused mixer kernels, unless ADA_FUSED_MIX=0.
fn fused_mixers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::flags::var("ADA_FUSED_MIX").map_or(true, |v| v != "0"))
}

/// MemAvailable from /proc/meminfo, in bytes (0 if unknown).
fn available_ram() -> usize {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok()))
        .map_or(0, |kb| kb * 1024)
}

/// RAM left unpinned when the experts are pinned by what is available (ADA_PIN_RESERVE_MB overrides it). The budget is
/// measured after the host KV tier is page-locked (it is allocated with the layers, so it is already out of
/// MemAvailable) and before anything else of size is allocated, so the reserve covers only what comes later:
/// - 1 GiB for the OS, the services and the kernel's free-page watermarks;
/// - a prompt block's host buffers (embeddings and per-layer embeddings: page-locked copies and the decoded rows,
///   about 0.5 GiB at 8,192 tokens) and the SSD staging buffer (256 MiB);
/// - the file-backed memory that remains: per-layer embedding rows read through the mapping (peaks of ~1.1 GiB of page
///   cache during a 120K prompt, reclaimed as it goes), or the row cache of ADA_PLE_IO=direct. This part scales with the
///   configured context: short coding contexts (<=32K) need much less than the 1 GiB long-prompt estimate, and the
///   reclaimed RAM keeps more expert matrices pinned on models that do not fit in RAM (UD-Q4_K_XL).
/// Experts are read from the file with direct I/O, so their page cache needs no room. Until 2026-12-17 this was a flat
/// 5 GB, which left ~4.3 GiB unused during a 120K prompt and 1.7 GB of experts in the file (read again from the SSD by
/// every prompt block: ~36 GiB per 120K prompt).
fn pin_reserve(context: usize) -> usize {
    if let Some(mb) = crate::flags::var("ADA_PIN_RESERVE_MB").and_then(|v| v.parse::<usize>().ok()) {
        return mb << 20;
    }
    let block = crate::prefill::block_size() * D * 4;
    let prompt = if context <= 32768 { 512 << 20 } else { 4 * block + (256 << 20) + (256 << 20) };
    let ple = if crate::flags::var("ADA_PLE_IO") == Some("direct") {
        crate::flags::var("ADA_PLE_CACHE_MB").and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20
    } else {
        ((1usize << 30) * context.min(131072) / 131072).max(256 << 20)
    };
    (1 << 30) + prompt + ple
}

/// ~/.cache/ada/<first model file>.experts
fn profile_path(model: &Model) -> std::path::PathBuf {
    saved_path(model, "experts")
}

/// ~/.cache/ada/<first model file>.<what>
fn saved_path(model: &Model, what: &str) -> std::path::PathBuf {
    let home = std::env::var_os("HOME").map_or_else(|| ".".into(), std::path::PathBuf::from);
    let name = model.paths[0].file_name().map_or_else(|| "model".into(), |n| n.to_string_lossy().into_owned());
    home.join(".cache/ada").join(format!("{name}.{what}"))
}

/// Explicit isolated file for one persisted in-memory prompt prefix (ADA_PREFIX_FILE). Off unless set; never a shared
/// server cache. Disabled together with the other snapshot/prefix switches.
fn prefix_path() -> Option<std::path::PathBuf> {
    if crate::flags::has("ADA_NO_SNAPSHOT") || crate::flags::has("ADA_NO_SNAPSHOT_FILE") || crate::flags::is("ADA_PREFIX_REUSE", "0") {
        return None;
    }
    let p = std::env::var_os("ADA_PREFIX_FILE")?;
    if p.is_empty() {
        return None;
    }
    Some(std::path::PathBuf::from(p))
}

const SNAPSHOT_MAGIC: &[u8; 8] = b"ADASNAP\0";
const PREFIX_MAGIC: &[u8; 8] = b"ADAPREF\0";

fn vector(model: &Model, name: &str) -> Res<Mem> {
    let t = model.tensor(name)?;
    let mut v = vec![0f32; t.elements()];
    quant::decode(t.kind, model.data(t), &mut v);
    let m = Mem::new(v.len() * 4)?;
    m.write(0, &v)?;
    Ok(m)
}

pub(crate) fn zeroed(floats: usize) -> Res<Mem> {
    let m = Mem::new(floats * 4)?;
    m.clear()?;
    Ok(m)
}

/// Dynamic shared memory of a tc2 kernel with `mats` matrices: packed words and scales (2 stages), the decoded slice(s)
/// and inputs (2 stages) of 40-half rows, the codebook; the 64 x 64 result reuses the space from the decoded slices on.
fn tc2_shared(mats: usize, kind: Kind, tok: usize, rows: usize) -> u32 {
    let grid = match kind {
        Kind::Iq3Xxs => 256 * 4,
        Kind::Iq3S => 512 * 4,
        Kind::Iq2Xxs => 256 * 8,
        Kind::Iq2Xs => 512 * 8,
        _ => 2048 * 4,
    };
    let (raw, tiles) = (2 * mats * rows * 4 * 4 + 2 * mats * rows * 4, (mats * rows + 2 * tok) * 40 * 2);
    (raw + (tiles + grid).max(tok * rows * 4)) as u32
}

/// Shared memory of tc2n_grouped (native GGUF experts): the FP16 weight and input tiles and the 16 IQ4 levels, or the
/// output tile that reuses them at the end, whichever is larger.
fn tc2n_shared(mats: usize, tok: usize, rows: usize) -> u32 {
    (((mats * rows + 2 * tok) * 40 * 2 + 16 * 4).max(tok * rows * 4)) as u32
}

/// The pipelined prompt expert kernels of a layer and their shared memory: [64-token jobs, 128-token jobs].
pub(crate) struct Tc2 {
    pub gu: [(Kernel, u32); 2],
    pub down: [(Kernel, u32); 2],
    /// 128-row tiles with 64-token jobs: gate/up and down.
    pub tall: [(Kernel, u32); 2],
}

fn native_expert(kind: Kind) -> bool {
    matches!(kind, Kind::Iq4Xs | Kind::Q4K | Kind::Q5K | Kind::Q6K)
}

fn suffix(kind: Kind) -> Res<&'static str> {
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
        _ => return Err(format!("no GPU decoder for {kind:?} experts").into()),
    })
}

/// Bytes per staged expert matrix: the largest original form here (IQ3_S, 4096 blocks of 110 bytes).
const STAGE_BYTES: usize = 4096 * 110;
/// The most sampling candidates read back from the GPU; with more, the whole logits are read.
pub const CANDIDATES: usize = 4096;

const KERNELS: &[&str] = &[
    "df_capture", "df_gemv_packed", "df_rope", "df_attention", "df_add", "df_conv", "df_top", "df_select",
    "restore_delta_slab", "select_tiles", "select_ids", "select_candidates", "select_top_prob",
    "vis_layernorm", "vis_bias", "vis_residual", "vis_gelu", "vis_rope", "rope_mb",
    "f32_to_f16", "f16_to_f32", "attn_scores_h", "attn_apply_h", "qsa_pool", "qsa_ring", "qsa_scores", "qsa_relu_sum", "qsa_select", "qsa_scan_select", "qsa_cells", "qsa_mask", "qsa_attn", "kv_put", "kv_ring_to_host", "kv_gather", "kv_mark", "kv_stage", "qsa_cells_list", "attn_decode", "attn_combine", "far_plan", "kvp_plan", "kvp_fill", "delta_rows_b", "rms_h", "hc_mixed_r", "hc_spread", "l2_prefetch", "mtp_concat", "mtp_wsum", "mix_down_n", "mix_up_n", "mix_up_compact_n", "mix_up_six_n", "mix_down_n2", "delta_rows_c", "shared_in_n", "rms_gate_b", "conv_l2_b", "mix_up_compact_lanes", "mix_up_six_lanes",
    "route_topk_b", "group_b",
    "sum_splits",
    "to_half", "rows_to_half",
    "ple_gate_b", "conv_dil_b",
    "fetch_missing",
    "route_gpu",
    "shared_in",
    "mix_down", "mix_up", "mix_up_six", "mix_up_compact",
    "attn_scores_old", "attn_apply_old",
    "conv4_in", "delta_fused", "rms_gate", "rms_silu", "add_res", "combine_plain", "combine_plain_parts", "combine_moe", "combine_moe_parts",
    "rms_silu_b", "delta_gates35_b", "conv_l2_35",
    "dequant", "hc_lo_b", "hc_mixed_b", "hc_combine_b", "hc_combine_rms", "add_gated_b", "gate_mul_b", "copy_rows", "delta_gates_b", "conv_b", "conv_strided", "conv_save", "l2norm_b", "delta_step_b", "rope_b", "attn_softmax_b",
    "rms_w", "l2norm", "hc_lo", "hc_mixed", "hc_combine", "add_gated", "gate_mul", "conv4", "delta_gates", "delta_step",
    "rope", "attn_scores", "attn_softmax", "attn_apply", "copy_f32", "split_gate", "ple_gate", "add2", "sum8",
];

impl<'g> Engine<'g> {
    pub fn load(gpu: &'g Gpu, model: &'g Model, context: usize, expert_cache: usize) -> Res<Engine<'g>> {
        let arch = model.str("general.architecture")?;
        if arch != "qwen4exp" && arch != "qwen35moe" {
            return Err(format!("this engine runs qwen4exp and qwen35moe models, not {arch}").into());
        }
        let plain = arch == "qwen35moe";
        let native = native_expert(model.tensor("blk.0.ffn_gate_exps.weight")?.kind);
        if native && !crate::flags::is("ADA_NATIVE_EXPERTS", "1") {
            return Err("set ADA_NATIVE_EXPERTS=1 for experimental IQ4_XS and K-quant experts".into());
        }
        let mut largest = 0;
        let window = if model.tensors.contains_key("blk.3.indexer.q_proj.weight") { window_for(context) } else { context };
        if window < context && KV_ROW != 272 { eprintln!("experimental lossy host KV enabled ({KV_ROW} bytes per head)"); }
        if window < context {
            eprintln!("context {context}: the last {window} positions on the GPU in FP16, all of them in {KV_ROW} bytes/head in page-locked RAM ({:.1} GB)", (context * 2 * KV_ROW * 2 * LAYERS / 4) as f64 / 1e9);
        }
        let matrix = |name: &str| -> Res<Matrix> { Matrix::load(gpu, model, model.tensor(name)?) };
        let mixer = |prefix: &str, down: &str| -> Res<Mixer> {
            Ok(Mixer { norm: vector(model, &format!("{prefix}_norm.weight"))?, down: Some(matrix(&format!("{prefix}_{down}.weight"))?), up: Some(matrix(&format!("{prefix}_up.weight"))?) })
        };
        if crate::flags::has("ADA_P26_TRACE") {
            eprintln!("P26_TRACE init free_vram_mib={} avail_ram_mib={}", gpu.free_memory()? >> 20, available_ram() >> 20);
        }
        // A missing table would silently bypass the trained n-gram branch.
        if !plain && !model.tensors.contains_key("per_layer_token_embd.weight")
            && model.tensors.keys().any(|key| key.ends_with(".ple_key.weight"))
        {
            return Err("model has PLE layers but lacks per_layer_token_embd.weight: this model was published without its \
                per-layer embedding table; pass the standalone table with --ple Qwen4-35B-A3B-PLE-Q8_0.gguf (or ADA_PLE)"
                .into());
        }
        let mut layers = Vec::new();
        for il in 0..LAYERS {
            let n = |m: &str| format!("blk.{il}.{m}");
            let mix = if il % 4 == 3 {
                let (keys, values, host) = kv_pages::kv_buffers(window, context, window * 2 * 256 / 2)?;
                Mix::Attention {
                    q: matrix(&n("attn_q.weight"))?,
                    k: matrix(&n("attn_k.weight"))?,
                    v: matrix(&n("attn_v.weight"))?,
                    q_norm: vector(model, &n("attn_q_norm.weight"))?,
                    k_norm: vector(model, &n("attn_k_norm.weight"))?,
                    out: matrix(&n("attn_output.weight"))?,
                    // FP16: half the floats' room
                    keys, values, host,
                    qsa: if model.tensors.contains_key(&n("indexer.q_proj.weight")) {
                        Some(Qsa {
                            q: matrix(&n("indexer.q_proj.weight"))?,
                            k: matrix(&n("indexer.k_proj.weight"))?,
                            q_norm: vector(model, &n("indexer.q_norm.weight"))?,
                            k_norm: vector(model, &n("indexer.k_norm.weight"))?,
                            ring: zeroed(QSA_RING * 128)?,
                            // FP16: half the floats' room
                            pooled: zeroed(context / QSA_POOL * 128 / 2)?,
                        })
                    } else {
                        None
                    },
                }
            } else if plain {
                Mix::Delta {
                    qkvz: matrix(&n("attn_qkv.weight"))?,
                    beta_alpha: matrix(&n("ssm_beta.weight"))?,
                    dt: vector(model, &n("ssm_dt.bias"))?,
                    a: vector(model, &n("ssm_a"))?,
                    conv: vector(model, &n("ssm_conv1d.weight"))?,
                    norm: vector(model, &n("ssm_norm.weight"))?,
                    out: matrix(&n("ssm_out.weight"))?,
                    history: zeroed(CONV_RING * 8192)?,
                    state: zeroed(32 * 128 * 128)?,
                    z: Some(matrix(&n("attn_gate.weight"))?),
                    alpha: Some(matrix(&n("ssm_alpha.weight"))?),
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
                    history: zeroed(CONV_RING * 8192)?,
                    state: zeroed(32 * 128 * 128)?,
                    z: None,
                    alpha: None,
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
                    history: zeroed(PLE_RING * WIDE)?,
                })
            } else {
                None
            };
            let experts = ["gate", "up", "down"].map(|m| model.tensor(&n(&format!("ffn_{m}_exps.weight"))).cloned());
            let [g, u, d] = experts;
            let experts = [g?, u?, d?];
            for t in &experts {
                if native != native_expert(t.kind) || t.shape.len() != 3 || t.shape[2] != 256
                    || t.shape[0] * t.shape[1] != 2048 * 512 {
                    return Err(format!("incompatible expert layout in {}", t.name).into());
                }
                largest = largest.max(t.bytes / 256);
                hybrid::note_format(t.kind);
            }
            let expert_run = [
                gpu.kernel(&format!("in_ada_{}", suffix(experts[0].kind)?))?,
                gpu.kernel(&format!("in_ada_{}", suffix(experts[1].kind)?))?,
                gpu.kernel(&format!("down_ada_{}", suffix(experts[2].kind)?))?,
            ];
            let (attn_mixer, ffn_mixer) = if plain {
                (Mixer { norm: vector(model, &n("attn_norm.weight"))?, down: None, up: None },
                 Mixer { norm: vector(model, &n("post_attention_norm.weight"))?, down: None, up: None })
            } else {
                (mixer(&n("hc_attn"), "down_inject")?, mixer(&n("hc_ffn"), "down_inject")?)
            };
            layers.push(Layer {
                attn_mixer,
                mix,
                ple,
                ffn_mixer,
                router: matrix(&n("ffn_gate_inp.weight"))?,
                shared_pick: matrix(&n("ffn_gate_inp_shexp.weight"))?,
                shared_gate: matrix(&n("ffn_gate_shexp.weight"))?,
                shared_up: matrix(&n("ffn_up_shexp.weight"))?,
                shared_down: matrix(&n("ffn_down_shexp.weight"))?,
                expert_mixed: if !native && experts[0].kind == experts[1].kind {
                    Some((
                        gpu.kernel(&format!("gu_mix_{}", suffix(experts[0].kind)?))?,
                        gpu.kernel(&format!("down_mix_{}", suffix(experts[2].kind)?))?,
                        experts[0].kind.block().1,
                        experts[2].kind.block().1,
                    ))
                } else {
                    None
                },
                expert_few: (
                    if experts[0].kind == experts[1].kind { Some(gpu.kernel(&format!("gun_ada_{}", suffix(experts[0].kind)?))?) } else { None },
                    gpu.kernel(&format!("downn_ada_{}", suffix(experts[2].kind)?))?,
                ),
                expert_parts: gpu.kernel(&format!("downp_ada_{}", suffix(experts[2].kind)?))?,
                ordered_gateup: if experts[0].kind == experts[1].kind && crate::flags::is("ADA_ORDERED", "1") {
                    Some(gpu.kernel(&format!("ordered_ada_{}", suffix(experts[0].kind)?))?)
                } else { None },
                expert_gateup: if experts[0].kind == experts[1].kind { Some(gpu.kernel(&format!("gu_ada_{}", suffix(experts[0].kind)?))?) } else { None },
                // MTP checks: the union of the window's experts, each read once. Native GGUF experts (IQ4_XS, Q4_K_XL)
                // have the 4-wide shape only, on by default (ADA_NATIVE_UNION=0 turns them and ADA_HYBRID off); else each token's
                // experts run on decoding's kernels.
                expert_two: if experts[0].kind == experts[1].kind && (!native || !crate::flags::is("ADA_NATIVE_UNION", "0")) {
                    let (g, d) = (suffix(experts[0].kind)?, suffix(experts[2].kind)?);
                    let shapes: &[&str] = if !native && crate::flags::is("ADA_FIXED_UNION", "1") {
                        &["f2", "f3", "f4"]
                    } else if native && union_rb() == 2 {
                        &["x1", "x2", "x3", "x4"]
                    } else if native && union_rb() == 4 {
                        &["y1", "y2", "y3", "y4"]
                    } else { &["4"] };
                    let mut kernels = Vec::with_capacity(shapes.len());
                    for shape in shapes {
                        kernels.push((gpu.kernel(&format!("gu{shape}_ada_{g}"))?,
                                      gpu.kernel(&format!("down{shape}_ada_{d}"))?));
                    }
                    Some(kernels)
                } else {
                    None
                },
                // Native GGUF experts (UD-IQ4_XS, UD-Q4_K_XL) have their own pipelined kernels (tc2n_grouped);
                // ADA_NATIVE_TC2=0 keeps them on the older unpipelined ones.
                expert_tc2: if experts[0].kind == experts[1].kind && (!native || crate::flags::var("ADA_NATIVE_TC2").map_or(true, |v| v != "0")) {
                    let (a, b) = (suffix(experts[0].kind)?, suffix(experts[2].kind)?);
                    let sh = |mats: usize, kind: Kind, tok: usize, rows: usize| if native { tc2n_shared(mats, tok, rows) } else { tc2_shared(mats, kind, tok, rows) };
                    Some(Tc2 {
                        gu: [(gpu.kernel(&format!("tc2_gu_{a}"))?, sh(2, experts[0].kind, 64, 64)), (gpu.kernel(&format!("tc3_gu_{a}"))?, sh(2, experts[0].kind, 128, 64))],
                        down: [(gpu.kernel(&format!("tc2_down_{b}"))?, sh(1, experts[2].kind, 64, 64)), (gpu.kernel(&format!("tc3_down_{b}"))?, sh(1, experts[2].kind, 128, 64))],
                        tall: [(gpu.kernel(&format!("tc4_gu_{a}"))?, sh(2, experts[0].kind, 64, 128)), (gpu.kernel(&format!("tc4_down_{b}"))?, sh(1, experts[2].kind, 64, 128))],
                    })
                } else {
                    None
                },
                expert_tc: [
                    gpu.kernel(&format!("tc_in_{}", suffix(experts[0].kind)?))?,
                    gpu.kernel(&format!("tc_in_{}", suffix(experts[1].kind)?))?,
                    gpu.kernel(&format!("tc_down_{}", suffix(experts[2].kind)?))?,
                ],
                expert_grouped: [
                    gpu.kernel(&format!("grp_{}", suffix(experts[0].kind)?))?,
                    gpu.kernel(&format!("grp_{}", suffix(experts[1].kind)?))?,
                    gpu.kernel(&format!("grp_{}", suffix(experts[2].kind)?))?,
                ],
                experts,
                expert_run,
            });
        }
        let head = if plain {
            Mixer { norm: vector(model, "output_norm.weight")?, down: None, up: None }
        } else {
            mixer("output_hc", "down")?
        };
        let output = matrix("output.weight")?;
        let vocab = output.rows;
        // the draft layer before the expert cache takes what VRAM is left
        let experts_bytes: usize = layers.iter().flat_map(|l| l.experts.iter().map(|t| t.bytes)).sum();
        // P27: low-overhead load-time break-even policy (evaluated once before allocation; no per-token cost).
        // Expected completion comes from ADA_EXPECT_TOKENS (conservative default 1024); latency primitives default to
        // measured baselines (1500 prefill / 45 decode tok/s, 4% tiered prefill penalty, 15% decode gain, 0.6 s draft
        // reload) and can be overridden. Break-even = incremental first-token time / seconds saved per output token.
        let pnum = |k: &str, d: f64| crate::flags::var(k).and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(d);
        let expect_tokens = pnum("ADA_EXPECT_TOKENS", 1024.0);
        let prompt_est = pnum("ADA_EXPECT_PROMPT_TOKENS", (context / 2).max(1024) as f64);
        let prefill_tps = pnum("ADA_POLICY_PREFILL_TPS", 1500.0);
        let decode_tps = pnum("ADA_POLICY_DECODE_TPS", 45.0);
        let penalty = pnum("ADA_POLICY_PREFILL_PENALTY", 0.04).min(0.5);
        let gain = pnum("ADA_POLICY_DECODE_GAIN", 0.15).min(1.0);
        let reload_s = crate::flags::var("ADA_POLICY_RELOAD_COST_S").and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.6);
        let delta_ttft = (prompt_est / prefill_tps) * (penalty / (1.0 - penalty)) + reload_s;
        let save_per_token = (1.0 / decode_tps) * (gain / (1.0 + gain));
        let breakeven = delta_ttft / save_per_token.max(1e-9);
        let has_draft = !plain && model.tensors.contains_key(&format!("blk.{LAYERS}.nextn.eh_proj.weight"));
        if plain && model.tensors.contains_key(&format!("blk.{LAYERS}.nextn.eh_proj.weight")) {
            eprintln!("MTP draft layer not yet supported for {arch}: disabled");
        }
        let support = window < context && context <= 131072
            && layers.iter().all(|l| l.experts.iter().all(|t| native_expert(t.kind)))
            && available_ram() >= experts_bytes.saturating_add(pin_reserve(context));
        let auto_tiered = support && expect_tokens >= breakeven;
        if window < context && has_draft && crate::flags::var("ADA_TIERED_MTP").is_none() {
            eprintln!("P27 policy: support={support} expected_tokens={expect_tokens:.0} breakeven_tokens={breakeven:.0} delta_ttft={delta_ttft:.2}s saving_us_per_token={:.0} -> auto_tiered={auto_tiered}",
                save_per_token * 1e6);
        }
        let tiered = match crate::flags::var("ADA_TIERED_MTP").as_deref() {
            Some("1") => true,
            Some(_) => false,
            None => auto_tiered,
        };
        if crate::flags::has("ADA_P26_TRACE") {
            eprintln!("P26_TRACE mtp_decision auto_tiered={auto_tiered} tiered={tiered} has_draft={has_draft} avail_ram_mib={} free_vram_mib={} experts_gb={:.2}",
                available_ram() >> 20, gpu.free_memory()? >> 20, experts_bytes as f64 / 1e9);
        }
        let mut mtp = if std::env::var_os("ADA_MTP").is_some_and(|v| v != "0") && has_draft {
            if window < context && (!tiered ||
                layers.iter().any(|l| matches!(l.mix, Mix::Attention { qsa: None, .. }))) {
                eprintln!("MTP with a host KV tier requires QSA and ADA_TIERED_MTP=1: off");
                None
            } else {
                let started = std::time::Instant::now();
                if window < context && tiered && crate::flags::var("ADA_TIERED_MTP").is_none() {
                    eprintln!("tiered MTP auto-enabled for model with RAM-resident experts (context {context})");
                }
                // ADA_MTP_FILE: the draft layer from a standalone GGUF (e.g. unsloth's updated mtp-*.gguf) instead of
                // the model's own blk.40
                let m = match std::env::var("ADA_MTP_FILE") {
                    Ok(path) => mtp::Mtp::load(gpu, &Model::open(&path)?, context, window)?,
                    Err(_) => mtp::Mtp::load(gpu, model, context, window)?,
                };
                eprintln!("MTP draft layer loaded in {:.1} s", started.elapsed().as_secs_f64());
                Some(m)
            }
        } else {
            None
        };
        let copy = crate::flags::is("ADA_SPEC", "copy");
        if copy && mtp.is_some() {
            return Err("ADA_SPEC=copy requires ADA_MTP=0".into());
        }
        if copy && window < context && (!tiered ||
            layers.iter().any(|l| matches!(l.mix, Mix::Attention { qsa: None, .. }))) {
            return Err("tiered lookup requires QSA and ADA_TIERED_MTP=1".into());
        }
        if crate::flags::has("ADA_P26_TRACE") {
            eprintln!("P26_TRACE after_mtp mtp={} free_vram_mib={} avail_ram_mib={}", mtp.is_some(), gpu.free_memory()? >> 20, available_ram() >> 20);
        }
        let mut verifier = if copy || mtp.is_some() {
            Some(mtp::Verifier::new(context, window, vocab, mtp.is_some(), &layers)?)
        } else { None };
        if crate::flags::has("ADA_P26_TRACE") {
            eprintln!("P26_TRACE after_verifier verifier={} free_vram_mib={} avail_ram_mib={}", verifier.is_some(), gpu.free_memory()? >> 20, available_ram() >> 20);
        }
        let f = |floats: usize| zeroed(floats);
        let s = Scratch {
            res: f(WIDE)?,
            xn: f(WIDE)?,
            lo: f(4 * 260)?,
            inject: f(8)?,
            gate: f(WIDE)?,
            mixed: f(D)?,
            block: f(D)?,
            a: f(D)?,
            a2: f(D)?,
            a3: f(D)?,
            parts8: f(if exact_sum() { 8 * D } else { 1 })?,
            b: f(D)?,
            c: f(D)?,
            d: f(64)?,
            big: f(12288)?,
            big2: f(8192)?,
            logits8: f(512)?,
            experts_g: f(8 * 512)?,
            experts_u: f(8 * 512)?,
            scores: f(16)?,
            tables: Mem::new(2 * 6 * 64)?,
            xt: Mem::new(72 * 8)?,
            ids: Mem::new(LAYERS * 8 * 4)?,
            staging: Mem::new(24 * STAGE_BYTES)?,
            took: Mem::new((320 + 40) * 4)?,
            targets: Mem::new(24 * 8)?,
            missing: Mem::new(24 * 4)?,
            // raw key, query, scores, flags, cells, the kept blocks' list, and the gathered keys and values (FP16)
            qsa: Mem::new((128 + 512) * 4 + context / QSA_POOL * 4 + context / QSA_POOL + 64 + (QSA_TOP * QSA_POOL + QSA_POOL) * 4 + QSA_TOP * 4 + 256 + 2 * (QSA_TOP * QSA_POOL + QSA_POOL) * 1024 + QSA_TOP * 4 + 256)?,
            // scores of the one-token kernels, or the parts of attn_decode (at most 64 chunks)
            attn: f((16 * context).max(64 * 16 * 264))?,
            logits: f(vocab)?,
            winners: Mem::new(4 * 256 * 8)?,
            selected: Mem::new(4 * 4)?,
            candidates: Mem::new(8 * (CANDIDATES + 1))?,
        };
        let mut k = HashMap::new();
        for name in KERNELS.iter().copied().chain(["silu_mul"]) {
            k.insert(name, gpu.kernel(name)?);
        }
        let eos = model.int("tokenizer.ggml.eos_token_id")? as u32;
        let list = |key: &str| -> Res<Vec<u64>> { Ok(model.ints(key)?.into_iter().map(|v| v as u64).collect()) };
        let mut ple_io = None;
        if !plain {
            if let Ok(t) = model.tensor("per_layer_token_embd.weight") {
                model.advise_random(t);
                let (values, bytes) = t.kind.block();
                ple_io = crate::ple_io::PleReader::open(&model.paths[t.file], t.offset, t.shape[0] / values * bytes).map(std::sync::Arc::new);
            }
        }
        let ple_hash = if plain {
            PleHash { multipliers: Vec::new(), sizes: Vec::new(), offsets: Vec::new(), ngram: 0, heads_per_gram: 0, eos }
        } else {
            PleHash {
                multipliers: list("qwen4exp.ple.layer_multipliers")?,
                sizes: list("qwen4exp.ple.head_vocab_sizes")?,
                offsets: list("qwen4exp.ple.head_offsets")?,
                ngram: model.int("qwen4exp.ple.ngram_size")? as usize,
                heads_per_gram: model.int("qwen4exp.ple.heads_per_ngram")? as usize,
                eos: model.int("qwen4exp.ple.eos_token_id")? as u32,
            }
        };
        // The per-layer embedding table, embedded or attached with --ple, must match this model's branches and hash.
        if !plain {
            let grams = ple_hash.ngram.saturating_sub(1) * ple_hash.heads_per_gram;
            if ple_hash.sizes.len() != grams || ple_hash.offsets.len() != grams || ple_hash.multipliers.len() < ple_hash.ngram {
                return Err("per-layer embedding metadata arrays disagree with ngram_size/heads_per_ngram".into());
            }
            let layer = list("qwen4exp.ple.layers").ok().and_then(|v| v.first().copied()).unwrap_or(1) as usize;
            let key = model.tensor(&format!("blk.{layer}.ple_key.weight"))?;
            let need = ple_hash.sizes.iter().zip(&ple_hash.offsets).map(|(&s, &o)| (s + o) as usize).max().unwrap_or(0);
            model.check_ple_table(grams, key.shape[0], need)?;
            if let (Some(t), Some(source)) = (model.tensors.get("per_layer_token_embd.weight"), &model.external_ple) {
                eprintln!(
                    "per-layer embeddings: {} attached ({} rows of {} values, {:?}, {:.2} GB)",
                    source.display(), t.shape[1], t.shape[0], t.kind, t.bytes as f64 / 1e9
                );
            }
        }
        let blas = crate::blas::Blas::new()?;
        let draft = if let Some(path) = crate::flags::var("ADA_EXPERIMENTAL_DFLASH") {
            if context > window || mtp.is_none() || verifier.is_none() || crate::flags::is("ADA_COMBINE_RMS","1") {
                return Err("experimental DFlash requires resident KV, MTP verifier and unfused residuals".into());
            }
            if gpu.free_memory()? < 2400 << 20 {return Err("insufficient DFlash headroom".into());}
            eprintln!("experimental DFlash proposals, greedy only, maximum 3 drafts");
            Some(draft::Draft::load(path,&k,vocab)?)
        } else { None };
        // ADA_VRAM_MARGIN_MIB: the VRAM left out of the cache for what is allocated after it (default 350)
        let margin = crate::flags::var("ADA_VRAM_MARGIN_MIB").and_then(|v| v.parse::<usize>().ok()).unwrap_or(350) << 20;
        // P26: an automatic tiered-MTP draft is only useful if the remaining VRAM still fits a sane prompt block.
        // Unbound's larger dense weights leave only 1.3 GiB lendable with draft+verifier, dropping the prefill block
        // from 6144 to 2048 tokens and tripling passes; fall back to plain MTP-off (or no tiered draft) in that case.
        if window < context && auto_tiered && crate::flags::var("ADA_TIERED_MTP").is_none() && native && largest > 0 {
            let free_with = gpu.free_memory()?;
            let approx_slots = (free_with.saturating_sub(margin) / largest).max(64);
            let lend_slots = approx_slots - 2048.min(approx_slots / 2);
            let lend_bytes = lend_slots.saturating_mul(largest);
            let need = crate::prefill::Batch::size(context, 4096, context);
            if lend_bytes < need {
                eprintln!("tiered MTP auto-disabled: projected cache lendable {} MiB < prompt staging {} MiB at block 4096 (context {context}); using plain decode",
                    lend_bytes >> 20, need >> 20);
                mtp = None;
                verifier = None;
                gpu.sync()?;
            }
        }
        // The expert cache takes what VRAM is left, less a margin, unless a size was asked for.
        let free = gpu.free_memory()?;
        let mut cache = Cache::new(gpu, if expert_cache == 0 { free.saturating_sub(margin) } else { expert_cache }, native.then_some(largest))?;
        if crate::flags::has("ADA_P26_TRACE") {
            eprintln!("P26_TRACE cache_created free_before_margin_mib={} margin_mib={} slots={} slot_bytes={} lendable_mib={} free_after_mib={}",
                free >> 20, margin >> 20, cache.slots(), cache.slot_bytes(), cache.lendable() >> 20, gpu.free_memory()? >> 20);
        }
        if !crate::flags::is("ADA_DIRECT_PIN", "1") {
            for l in &layers {
                l.experts.iter().for_each(|t| model.prefetch(t));
            }
        }
        gpu.sync()?;
        let profile = profile_path(model);
        // The VRAM cache is warmed after the experts are pinned, so the warm copies come from page-locked RAM (or
        // direct reads) instead of faulting ~3.6 GB of experts in through the mapping: those pages were the ~4 GiB of
        // file-backed memory seen at the start of a long prompt. ADA_WARM_FIRST=1 restores the old order.
        let warm_first = crate::flags::is("ADA_WARM_FIRST", "1");
        let warm = |cache: &mut Cache| -> Res<()> {
            let started = std::time::Instant::now();
            let warmed = cache.warm(gpu, model, &profile, |il, m| &layers[il].experts[m])?;
            if warmed > 0 {
                eprintln!("expert cache warmed with {warmed} matrices from {} in {:.1} s", profile.display(), started.elapsed().as_secs_f64());
            }
            Ok(())
        };
        if warm_first {
            warm(&mut cache)?;
        }
        // Every expert in page-locked RAM (about 12 GB, locked), so misses are copied by the GPU without the CPU: done
        // when RAM allows it, unless ADA_PIN=0.
        // The larger quantizations pin what free RAM allows, less `pin_reserve()`; ADA_PIN_GB fixes it.
        let budget = match crate::flags::var("ADA_PIN_GB").and_then(|v| v.parse::<usize>().ok()) {
            Some(gb) => gb << 30,
            None if native => {
                let (avail, reserve) = (available_ram(), pin_reserve(context));
                eprintln!("pinning budget: {:.2} GiB available less {:.2} GiB reserve", avail as f64 / (1u64 << 30) as f64, reserve as f64 / (1u64 << 30) as f64);
                avail.saturating_sub(reserve)
            }
            None => usize::MAX,
        };
        let pin = match std::env::var("ADA_PIN").as_deref() {
            Ok("0") => false,
            Ok(_) => true,
            Err(_) if native => budget >= 4 << 30,
            Err(_) => available_ram() > experts_bytes + (5 << 30),
        };
        if pin {
            let started = std::time::Instant::now();
            let bytes = cache.hold_in_ram(model, |il, m| &layers[il].experts[m], budget, &profile)?;
            eprintln!("{:.1} GB of experts held in page-locked RAM in {:.1} s", bytes as f64 / 1e9, started.elapsed().as_secs_f64());
            if crate::flags::has("ADA_P26_TRACE") {
                eprintln!("P26_TRACE after_pinning pinned_gb={:.2} avail_ram_mib={} free_vram_mib={}", bytes as f64 / 1e9, available_ram() >> 20, gpu.free_memory()? >> 20);
            }
        }
        if !warm_first {
            warm(&mut cache)?;
        }
        // The dense weights now live in VRAM: unmap their pages (~0.8 GiB of file-backed memory that stayed mapped for
        // the engine's life). Only the experts (pinned, or read with direct I/O), the per-layer embedding table and the
        // token embedding are read from the mapping after this. Opt-in with ADA_RELEASE_DENSE=1: not yet GPU-checked.
        if crate::flags::is("ADA_RELEASE_DENSE", "1") {
            for t in model.tensors.values() {
                if !t.name.contains("_exps.") && t.name != "per_layer_token_embd.weight" && t.name != "token_embd.weight" {
                    model.release(t);
                }
            }
        }
        let gpu_route = !plain && cache.routing_tables().is_some() && layers.iter().all(|l| l.expert_mixed.is_some()) && crate::flags::has("ADA_GPU_ROUTE");
        Ok(Engine { gpu, model, plain, layers, batch: None, blas, head, output, s, ring: Ring::new(1 << 20)?, pinned: Pinned::new(1 << 12)?, pinned_x: Pinned::new(D * 4)?, cpu_pool: cpu_threads().map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build()).transpose()?, copier: crate::cuda::Stream::side()?, l2_stream: crate::cuda::Stream::side()?, routed: crate::cuda::Event::new()?, landed: crate::cuda::Event::new()?, k, cache, context, window, vocab, tokens: Vec::new(), chosen: [0; 8], gpu_route, guess: None, guess_slots: 0, guess_right: 0, guess_right12: 0, eos, ple_hash, ple_io, ple_next: std::sync::Mutex::new(None), saved: None, prefix: None, prompt_end: 0, before_prompt: None, feeding: Vec::new(), feed_block: crate::prefill::block_size(), ple_ahead: std::sync::Mutex::new(None), ple_pinned: None, embd_pinned: None, draft, mtp, verifier, save_states: std::cell::Cell::new(0), mtp_check: false, check_n: 0, check_rows: 0, last_experts: true, mpos_host: Vec::new(), mpos: Mem::new(context * 3 * 4)?, pos_next: 0, images: Vec::new(), kv_lent_from: window })
    }

    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// Saves the expert usage counts, for the next start.
    pub fn save_profile(&self) -> Res<()> {
        self.cache.save_profile(&profile_path(self.model))
    }

    /// Before attention rows up to position `end` (exclusive) are written: takes back lent rows it would reach.
    pub(crate) fn kv_need(&mut self, end: usize) -> Res<()> {
        if end.min(self.window) > self.kv_lent_from {
            self.cache.drop_extra(self.gpu)?;
            self.kv_lent_from = self.window;
        }
        Ok(())
    }

    /// After a prompt: the attention ring's rows from the conversation's end plus a margin (ADA_KV_MARGIN, default
    /// 4096 positions) are lent to the expert cache until a later token needs them. ADA_KV_LEND=0 turns it off.
    pub fn kv_lend(&mut self) -> Res<()> {
        static ON: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
        let (on, margin) = *ON.get_or_init(|| (!crate::flags::is("ADA_KV_LEND", "0"),
            crate::flags::var("ADA_KV_MARGIN").and_then(|v| v.parse().ok()).unwrap_or(4096)));
        if !on || self.cache.extra() > 0 {
            return Ok(());
        }
        // 1 KB a position in each FP16 key and value ring
        let from = (self.tokens.len() + margin).next_multiple_of(1024);
        let rows = self.cache.slot_bytes().div_ceil(1024);
        if from + rows > self.window {
            return Ok(());
        }
        let mut addrs = Vec::new();
        for l in &self.layers {
            if let Mix::Attention { keys, values, .. } = &l.mix {
                for m in [keys, values] {
                    let mut row = from;
                    while row + rows <= self.window {
                        addrs.push(m.ptr + (row * 1024) as u64);
                        row += rows;
                    }
                }
            }
        }
        self.cache.add_extra(&addrs);
        self.kv_lent_from = from;
        Ok(())
    }

    /// Forgets the conversation.
    pub fn reset(&mut self) -> Res<()> {
        self.df_reset();
        self.end_prompt();
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { history, state, .. } => {
                    history.clear()?;
                    state.clear()?;
                }
                // The attention cache is only read below the current position; the far cache keys on block numbers.
                Mix::Attention { host, .. } => {
                    if let Some(h) = host {
                        h.tags.clear()?;
                    }
                }
            }
            if let Some(p) = &l.ple {
                p.history.clear()?;
            }
        }
        if let Some(m) = &mut self.mtp {
            m.valid = true;
            m.h_prev.clear()?;
            if let Mix::Attention { host: Some(h), .. } = &m.mix {
                h.tags.clear()?;
                h.claim.clear()?;
            }
        }
        self.tokens.clear();
        self.mpos_host.clear();
        self.pos_next = 0;
        self.images.clear();
        Ok(())
    }

    /// The state now, for `restore`.
    /// P112: ADA_LONG_PREFIX=1 allows prompt-prefix snapshots longer than the GPU window. They also hold the host KV
    /// tier (q8 rows for every position), so restore can continue an exact extended prompt without a full prefill.
    fn long_prefix() -> bool {
        crate::flags::has("ADA_LONG_PREFIX")
    }

    /// Host KV tier buffers a long snapshot at `pos` holds, in restore order (keys, values per attention layer, main
    /// layers then the draft layer when it has the indexer). Fails for configurations whose host tier is a paged cache.
    fn host_tier_sources(&self, pos: usize) -> Res<Vec<(*const u8, usize)>> {
        let mut out = Vec::new();
        if pos <= self.window { return Ok(out); }
        if pos > self.context { return Err("snapshot exceeds the context".into()); }
        let mut push = |h: &HostKv| -> Res<()> {
            if h.pages.is_some() { return Err("long snapshots need the far cache (ADA_KV_PAGES off)".into()); }
            out.push((h._keys.as_ptr(), h._keys.len()));
            out.push((h._values.as_ptr(), h._values.len()));
            Ok(())
        };
        for l in &self.layers {
            if let Mix::Attention { host: Some(h), .. } = &l.mix { push(h)?; }
        }
        if let Some(m) = &self.mtp {
            if let Mix::Attention { host: Some(h), qsa: Some(_), .. } = &m.mix { push(h)?; }
        }
        Ok(out)
    }

    pub fn snapshot(&self) -> Res<Snapshot> {
        self.gpu.sync()?;
        let pos = self.tokens.len();
        if pos > self.context {
            return Err("snapshot exceeds the context".into());
        }
        if pos > self.window && !Self::long_prefix() {
            return Err("a snapshot holds at most the GPU window of positions".into());
        }
        let parts = self.snapshot_parts(pos);
        let sources = self.host_tier_sources(pos)?;
        if pos > self.window {
            use std::io::Write;
            let path = saved_path(self.model, "longprefix");
            let f = std::fs::File::create(&path).map_err(|e| format!("long prefix file: {e}"))?;
            let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
            let mut buf = vec![0u8; 8 << 20];
            let mut ranges = Vec::with_capacity(parts.len());
            let mut at = 0;
            for (m, n) in parts {
                ranges.push((at, n));
                let mut done = 0;
                while done < n {
                    let c = (n - done).min(buf.len());
                    m.read_at(done, &mut buf[..c])?;
                    w.write_all(&buf[..c]).map_err(|e| format!("long prefix file: {e}"))?;
                    done += c;
                }
                at += n;
            }
            let mut host = Vec::with_capacity(sources.len());
            for (src, n) in sources {
                host.push((at, n));
                let mut done = 0;
                while done < n {
                    let c = (n - done).min(buf.len());
                    // SAFETY: the pinned host tier buffers live for the engine's lifetime and were filled before `gpu.sync()`.
                    let s = unsafe { std::slice::from_raw_parts(src.add(done), c) };
                    w.write_all(s).map_err(|e| format!("long prefix file: {e}"))?;
                    done += c;
                }
                at += n;
            }
            w.flush().map_err(|e| format!("long prefix file: {e}"))?;
            eprintln!("saved long prefix snapshot ({pos} tokens, {} MB) in {}", at >> 20, path.display());
            return Ok(Snapshot { tokens: self.tokens.clone(), data: std::sync::Arc::new(Vec::new()), ranges, host, file: Some((path, at)), mpos: self.mpos_host.clone(), pos_next: self.pos_next });
        }
        // one buffer for all of it, each GPU buffer read straight into its place
        let gpu_bytes: usize = parts.iter().map(|p| p.1).sum();
        let host_bytes: usize = sources.iter().map(|p| p.1).sum();
        let mut data = vec![0u8; gpu_bytes + host_bytes];
        let mut ranges = Vec::with_capacity(parts.len());
        let mut at = 0;
        for (m, n) in parts {
            m.read_at(0, &mut data[at..at + n])?;
            ranges.push((at, n));
            at += n;
        }
        let mut host = Vec::with_capacity(sources.len());
        for (src, n) in sources {
            // SAFETY: the pinned host tier buffers live for the engine's lifetime and were filled before `gpu.sync()`.
            unsafe { std::ptr::copy_nonoverlapping(src, data[at..at + n].as_mut_ptr(), n); }
            host.push((at, n));
            at += n;
        }
        Ok(Snapshot { tokens: self.tokens.clone(), data: std::sync::Arc::new(data), ranges, host, file: None, mpos: self.mpos_host.clone(), pos_next: self.pos_next })
    }

    /// What a snapshot at `pos` positions holds, in order: each GPU buffer and how many of its bytes.
    fn snapshot_parts(&self, pos: usize) -> Vec<(&Mem, usize)> {
        let mut parts: Vec<(&Mem, usize)> = Vec::new();
        // A long snapshot copies the whole KV ring (all `window` rows); shorter ones only the rows in use.
        let kv = |m: &Mem| if pos <= self.window { pos * 1024 } else { m.bytes };
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { history, state, .. } => {
                    parts.push((history, history.bytes));
                    parts.push((state, state.bytes));
                }
                Mix::Attention { keys, values, qsa, .. } => {
                    parts.push((keys, kv(keys)));
                    parts.push((values, kv(values)));
                    if let Some(x) = qsa {
                        parts.push((&x.ring, x.ring.bytes));
                        parts.push((&x.pooled, pos / QSA_POOL * 128 * 2));
                    }
                }
            }
            if let Some(p) = &l.ple {
                parts.push((&p.history, p.history.bytes));
            }
        }
        if let Some(m) = &self.mtp {
            parts.push((&m.h_prev, m.h_prev.bytes));
            if let Mix::Attention { keys, values, qsa: Some(x), .. } = &m.mix {
                parts.push((keys, kv(keys)));
                parts.push((values, kv(values)));
                parts.push((&x.ring, x.ring.bytes));
                parts.push((&x.pooled, pos / QSA_POOL * 256));
            }
        }
        parts
    }

    /// Writes a snapshot to ~/.cache/ada/<model>.snapshot in the background (one file: header, then the state as it
    /// lies in memory, then checksums), so the next start can begin from it. ADA_NO_SNAPSHOT_FILE=1 turns it off.
    pub fn save_snapshot(&self, s: &Snapshot) {
        if crate::flags::has("ADA_NO_SNAPSHOT_FILE") {
            return;
        }
        let path = saved_path(self.model, "snapshot");
        let id = crate::saved::identity(&self.model.paths);
        let words = [s.tokens.len() as u64, s.pos_next as i64 as u64, s.mpos.len() as u64];
        let tokens: Vec<u8> = s.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mpos: Vec<u8> = s.mpos.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let (data, ranges) = (s.data.clone(), s.ranges.clone());
        std::thread::spawn(move || {
            let started = std::time::Instant::now();
            let mut parts: Vec<&[u8]> = vec![&tokens, &mpos];
            parts.extend(ranges.iter().map(|&(o, n)| &data[o..o + n]));
            match crate::saved::write(&path, SNAPSHOT_MAGIC, id, &words, &parts) {
                Ok(()) => eprintln!("saved the system-prompt state ({} tokens, {} MB) in {:.0} ms", words[0], data.len() >> 20, started.elapsed().as_secs_f64() * 1e3),
                Err(e) => eprintln!("could not save the system-prompt state: {e}"),
            }
        });
    }

    /// Takes the snapshot an earlier run saved, if it was written by this same model, binary and settings and every
    /// check passes; it is used as any snapshot is, for a conversation that starts with the same tokens.
    pub fn load_snapshot(&mut self) -> bool {
        if crate::flags::has("ADA_NO_SNAPSHOT") || crate::flags::has("ADA_NO_SNAPSHOT_FILE") {
            return false;
        }
        let started = std::time::Instant::now();
        let path = saved_path(self.model, "snapshot");
        let Some(l) = crate::saved::read(&path, SNAPSHOT_MAGIC, crate::saved::identity(&self.model.paths)) else { return false };
        let &[n, pos_next, m] = &l.words[..] else { return false };
        let (n, m) = (n as usize, m as usize);
        if n == 0 || n > self.window || l.parts.len() < 2 || l.parts[0].1 != 4 * n || l.parts[1].1 != 12 * m {
            return false;
        }
        let want: Vec<usize> = self.snapshot_parts(n).iter().map(|p| p.1).collect();
        if l.parts[2..].iter().map(|p| p.1).ne(want.iter().copied()) {
            return false;
        }
        let at = |(o, len): (usize, usize)| &l.bytes[o..o + len];
        let tokens: Vec<u32> = at(l.parts[0]).chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let flat: Vec<i32> = at(l.parts[1]).chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        let mpos: Vec<[i32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let ranges = l.parts[2..].to_vec();
        let mb = l.bytes.len() >> 20;
        self.saved = Some(Snapshot { tokens, data: std::sync::Arc::new(l.bytes), ranges, host: Vec::new(), file: None, mpos, pos_next: pos_next as i64 as i32 });
        eprintln!("loaded the saved system-prompt state ({n} tokens, {mb} MB) in {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
        true
    }

    /// Largest valid prefix file for this engine at the largest prefix length the in-memory cache accepts.
    fn prefix_max_bytes(&self) -> Option<usize> {
        let snap = self.snapshot_parts(self.window);
        let parts = snap.len().checked_add(4)?;
        let snap_bytes = snap.iter().try_fold(0usize, |a, p| a.checked_add(p.1))?;
        let header = 40usize.checked_add(8usize.checked_mul(parts.checked_add(4)?)?)?;
        let data = 4usize.checked_mul(self.window)?
            .checked_add(12usize.checked_mul(self.context)?)?
            .checked_add(4usize.checked_mul(self.vocab)?)?
            .checked_add(snap_bytes)?;
        header.checked_add(data)?.checked_add(8usize.checked_mul(parts.checked_add(2)?)?)
    }

    /// P77: load one explicitly configured, owner-only persisted prefix into the in-memory one-slot cache. Nothing is
    /// restored until the first exact/extending prompt matches every token; any miss or rejection leaves normal
    /// prompt handling untouched.
    pub fn load_persisted_prefix(&mut self) -> bool {
        let Some(path) = prefix_path() else { return false };
        let Some(max) = self.prefix_max_bytes() else { return false };
        let id = crate::saved::identity(&self.model.paths);
        let Some(l) = crate::saved::read_private_bounded(&path, PREFIX_MAGIC, id, max) else {
            if path.is_file() {
                eprintln!("persisted prefix file ignored (identity, version, permissions, length or checksum mismatch)");
            }
            return false;
        };
        let &[n, pos_next, m, logits_len] = &l.words[..] else { return false };
        let (Ok(n), Ok(m), Ok(logits_len)) = (usize::try_from(n), usize::try_from(m), usize::try_from(logits_len)) else { return false };
        let Ok(pos_next) = i32::try_from(pos_next as i64) else { return false };
        if n == 0 || n > self.window || m != n || pos_next < 0 || pos_next > self.context as i32 || logits_len != self.vocab || l.parts.len() < 4 {
            return false;
        }
        let Some(tok_len) = 4usize.checked_mul(n) else { return false };
        let Some(mpos_len) = 12usize.checked_mul(m) else { return false };
        let Some(logit_len) = 4usize.checked_mul(logits_len) else { return false };
        if l.parts[0].1 != tok_len || l.parts[1].1 != mpos_len || l.parts[2].1 != logit_len {
            return false;
        }
        let want: Vec<usize> = self.snapshot_parts(n).iter().map(|p| p.1).collect();
        if l.parts[3..].iter().map(|p| p.1).ne(want.iter().copied()) {
            return false;
        }
        let bytes = &l.bytes;
        let at = |(o, len): (usize, usize)| bytes.get(o..o.checked_add(len)?);
        let Some(tok) = at(l.parts[0]) else { return false };
        let Some(mp) = at(l.parts[1]) else { return false };
        let Some(lg) = at(l.parts[2]) else { return false };
        let tokens: Vec<u32> = tok.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        let flat: Vec<i32> = mp.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        let mpos: Vec<[i32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let logits: Vec<f32> = lg.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let ranges = l.parts[3..].to_vec();
        let mb = l.bytes.len() >> 20;
        self.prefix = Some((Snapshot { tokens, data: std::sync::Arc::new(l.bytes), ranges, host: Vec::new(), file: None, mpos, pos_next }, logits));
        eprintln!("loaded persisted prefix ({n} tokens, {mb} MB)");
        true
    }

    /// P77: write the one in-memory prefix (state and next-token logits) to the explicitly configured private file.
    fn save_persisted_prefix(&self, s: &Snapshot, logits: &[f32]) {
        let Some(path) = prefix_path() else { return };
        if s.file.is_some() { return; }
        let id = crate::saved::identity(&self.model.paths);
        let words = [s.tokens.len() as u64, s.pos_next as i64 as u64, s.mpos.len() as u64, logits.len() as u64];
        let tokens: Vec<u8> = s.tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        let mpos: Vec<u8> = s.mpos.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let logit_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut parts: Vec<&[u8]> = vec![&tokens, &mpos, &logit_bytes];
        parts.extend(s.ranges.iter().map(|&(o, n)| &s.data[o..o + n]));
        match crate::saved::write_private(&path, PREFIX_MAGIC, id, &words, &parts) {
            Ok(()) => eprintln!("saved persisted prefix ({} tokens, {} MB)", words[0], s.data.len() >> 20),
            Err(e) => eprintln!("could not save persisted prefix: {e}"),
        }
    }

    /// P24: save the prompt-end state for repeated or extended prompts. Bounded to one snapshot within the GPU
    /// window; skipped when RAM headroom is small or for short prompts where snapshotting costs more than it saves.
    pub fn save_prefix(&mut self, logits: &[f32]) {
        if crate::flags::is("ADA_PREFIX_REUSE", "0") || !self.images.is_empty() { return; }
        let n = self.tokens.len();
        if n < 1024 || n > self.context { return; }
        if n > self.window && !Self::long_prefix() { return; }
        if let Some((s, _)) = &self.prefix {
            if s.tokens == self.tokens { return; }
        }
        let mut bytes: usize = self.snapshot_parts(n).iter().map(|p| p.1).sum();
        if n > self.window {
            match self.host_tier_sources(n) {
                Ok(v) => bytes = bytes.saturating_add(v.iter().map(|p| p.1).sum()),
                Err(_) => return,
            }
        }
        if n <= self.window && available_ram() < bytes.saturating_add(768 << 20) { return; }
        if let Ok(s) = self.snapshot() {
            self.save_persisted_prefix(&s, logits);
            self.prefix = Some((s, logits.to_vec()));
        }
    }

    /// P24: length of the saved prefix when `prompt` starts with it (exact repeat or extension).
    pub fn prefix_match(&self, prompt: &[u32]) -> Option<usize> {
        let (s, _) = self.prefix.as_ref()?;
        (prompt.len() >= s.tokens.len() && prompt.starts_with(&s.tokens)).then_some(s.tokens.len())
    }

    /// P24: restore the saved prefix state and return its next-token logits.
    pub fn restore_prefix(&mut self) -> Res<Vec<f32>> {
        let Some((s, l)) = self.prefix.take() else { return Err("no saved prefix".into()); };
        match self.restore(&s) {
            Ok(()) => {
                self.prefix = Some((s, l.clone()));
                Ok(l)
            }
            Err(e) => {
                // Incompatible state: drop the prefix; the caller resets and does a full prefill.
                self.prefix = None;
                Err(e)
            }
        }
    }

    /// Puts back the state of a `snapshot`.
    pub fn restore(&mut self, s: &Snapshot) -> Res<()> {
        self.df_reset();
        self.end_prompt();
        let n = s.tokens.len();
        if n > self.context {
            return Err("snapshot exceeds the context".into());
        }
        let with_host = !s.host.is_empty();
        if n > self.window && (!with_host || s.host.len() != self.host_tier_sources(n)?.len()) {
            return Err("snapshot does not hold the host KV tier".into());
        }
        if with_host {
            // The host tier is written from the CPU: wait for the previous request's kernels to finish first.
            self.gpu.sync()?;
        }
        if let Some((path, _)) = &s.file {
            return self.restore_file(s, path);
        }
        self.kv_need(n)?;
        self.forget_far()?;
        let mut parts = s.ranges.iter().map(|&(o, len)| &s.data[o..o + len]);
        let mut host_parts = s.host.iter().map(|&(o, len)| &s.data[o..o + len]);
        let mut next = || parts.next().ok_or("snapshot does not fit this engine");
        let mut next_host = || -> Res<&[u8]> {
            if !with_host { return Err("snapshot does not hold the host KV tier".into()); }
            host_parts.next().ok_or("snapshot does not hold the host KV tier".into())
        };
        let write_host = |dst: &Pinned, src: &[u8]| -> Res<()> {
            if src.len() != dst.len() { return Err("host KV tier slice does not fit this engine".into()); }
            // SAFETY: source and pinned destination do not overlap; the GPU is idle between requests here.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr() as *mut u8, src.len()); }
            Ok(())
        };
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { history, state, .. } => {
                    history.write(0, next()?)?;
                    state.write(0, next()?)?;
                }
                Mix::Attention { keys, values, host, qsa, .. } => {
                    keys.write(0, next()?)?;
                    values.write(0, next()?)?;
                    if let Some(h) = host {
                        if with_host {
                            write_host(&h._keys, next_host()?)?;
                            write_host(&h._values, next_host()?)?;
                        } else {
                            self.run("kv_ring_to_host", (n * 4).div_ceil(4).max(1), 128, &[Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::I32(n as i32)])?;
                        }
                    }
                    if let Some(x) = qsa {
                        x.ring.write(0, next()?)?;
                        x.pooled.write(0, next()?)?;
                    }
                }
            }
            if let Some(p) = &l.ple {
                p.history.write(0, next()?)?;
            }
        }
        if let Some(m) = &self.mtp {
            m.h_prev.write(0, next()?)?;
            if let Mix::Attention { keys, values, host, qsa: Some(x), .. } = &m.mix {
                keys.write(0, next()?)?;
                values.write(0, next()?)?;
                x.ring.write(0, next()?)?;
                x.pooled.write(0, next()?)?;
                if let Some(h) = host {
                    h.tags.clear()?;
                    h.claim.clear()?;
                    if with_host {
                        write_host(&h._keys, next_host()?)?;
                        write_host(&h._values, next_host()?)?;
                    } else {
                        self.run("kv_ring_to_host", n.max(1), 128, &[Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr),
                            Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::I32(n as i32)])?;
                    }
                }
            }
        }
        if with_host && (parts.next().is_some() || host_parts.next().is_some()) {
            return Err("snapshot does not fit this engine".into());
        }
        self.tokens = s.tokens.clone();
        self.images.clear();
        self.mpos_host = s.mpos.clone();
        self.pos_next = s.pos_next;
        let flat: Vec<i32> = self.mpos_host.iter().flatten().copied().collect();
        self.mpos.write(0, &flat)
    }

    /// P112: restore a long snapshot from its streamed file, part by part into the GPU buffers and the pinned host
    /// KV tier, so no snapshot-sized allocation is needed in RAM.
    fn restore_file(&mut self, s: &Snapshot, path: &std::path::Path) -> Res<()> {
        use std::os::unix::fs::FileExt;
        self.gpu.sync()?;
        let n = s.tokens.len();
        self.kv_need(n)?;
        self.forget_far()?;
        let f = std::fs::File::open(path).map_err(|e| format!("long prefix file: {e}"))?;
        let mut buf = vec![0u8; 8 << 20];
        let read_gpu = |(off, len): (usize, usize), m: &Mem, buf: &mut [u8]| -> Res<()> {
            let mut done = 0;
            while done < len {
                let c = (len - done).min(buf.len());
                f.read_exact_at(&mut buf[..c], (off + done) as u64).map_err(|e| format!("long prefix file: {e}"))?;
                m.write(done, &buf[..c])?;
                done += c;
            }
            Ok(())
        };
        let read_host = |(off, len): (usize, usize), dst: &Pinned, buf: &mut [u8]| -> Res<()> {
            if len != dst.len() { return Err("host KV tier slice does not fit this engine".into()); }
            let dst = dst.as_ptr() as *mut u8;
            let mut done = 0;
            while done < len {
                let c = (len - done).min(buf.len());
                f.read_exact_at(&mut buf[..c], (off + done) as u64).map_err(|e| format!("long prefix file: {e}"))?;
                // SAFETY: `done + c <= dst.len()` and the source is a separate buffer.
                unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), dst.add(done), c); }
                done += c;
            }
            Ok(())
        };
        let (mut gi, mut hi) = (0usize, 0usize);
        macro_rules! gpu_part {
            ($m:expr) => {{
                let r = *s.ranges.get(gi).ok_or("snapshot does not fit this engine")?;
                gi += 1;
                read_gpu(r, $m, &mut buf)?;
            }};
        }
        macro_rules! host_part {
            ($m:expr) => {{
                let r = *s.host.get(hi).ok_or("snapshot does not hold the host KV tier")?;
                hi += 1;
                read_host(r, $m, &mut buf)?;
            }};
        }
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { history, state, .. } => {
                    gpu_part!(history);
                    gpu_part!(state);
                }
                Mix::Attention { keys, values, host, qsa, .. } => {
                    gpu_part!(keys);
                    gpu_part!(values);
                    if let Some(h) = host {
                        host_part!(&h._keys);
                        host_part!(&h._values);
                    }
                    if let Some(x) = qsa {
                        gpu_part!(&x.ring);
                        gpu_part!(&x.pooled);
                    }
                }
            }
            if let Some(p) = &l.ple {
                gpu_part!(&p.history);
            }
        }
        if let Some(m) = &self.mtp {
            gpu_part!(&m.h_prev);
            if let Mix::Attention { keys, values, host, qsa: Some(x), .. } = &m.mix {
                gpu_part!(keys);
                gpu_part!(values);
                gpu_part!(&x.ring);
                gpu_part!(&x.pooled);
                if let Some(h) = host {
                    h.tags.clear()?;
                    h.claim.clear()?;
                    host_part!(&h._keys);
                    host_part!(&h._values);
                }
            }
        }
        if gi != s.ranges.len() || hi != s.host.len() {
            return Err("snapshot does not fit this engine".into());
        }
        self.tokens = s.tokens.clone();
        self.images.clear();
        self.mpos_host = s.mpos.clone();
        self.pos_next = s.pos_next;
        let flat: Vec<i32> = self.mpos_host.iter().flatten().copied().collect();
        self.mpos.write(0, &flat)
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
        self.mix_into(m, self.s.res.ptr, self.s.mixed.ptr)
    }

    fn mix_into(&self, m: &Mixer, residual: u64, mixed: u64) -> Res<()> {
        let s = &self.s;
        if m.down.is_none() {
            return self.norm(residual, m.norm.ptr, mixed, D, D, D);
        }
        let (Some(down), Some(up)) = (&m.down, &m.up) else {
            return Err("mixer has a down matrix but no up matrix".into());
        };
        // The layers' mixers (8-bit, 260 x 8192 down with inject rows, 8192 x 256 up) in two fused kernels.
        if let (Some((dq, ds)), Some((uq, us)), true) = (down.q8(), up.q8(), down.rows == 260 && down.cols == WIDE && up.cols == 256 && fused_mixers()) {
            self.run("mix_down", 4 * 33, 256, &[Arg::Ptr(residual), Arg::Ptr(m.norm.ptr), Arg::Ptr(dq), Arg::Ptr(ds), Arg::Ptr(s.xn.ptr), Arg::Ptr(s.lo.ptr), Arg::I32(260), Arg::F32(EPS)])?;
            return self.run("mix_up", 256, 256, &[Arg::Ptr(s.lo.ptr), Arg::Ptr(uq), Arg::Ptr(us), Arg::Ptr(s.xn.ptr), Arg::Ptr(mixed), Arg::Ptr(s.inject.ptr)]);
        }
        // UD-IQ4_XS: an 8-bit down matrix and a Q6_K up matrix, still in two fused kernels.
        if let (Some((dq, ds)), Some((uq, uh, us, compact)), true) = (down.q8(), up.six(), down.rows == 260 && down.cols == WIDE && up.cols == 256 && fused_mixers()) {
            self.run("mix_down", 4 * 33, 256, &[Arg::Ptr(residual), Arg::Ptr(m.norm.ptr), Arg::Ptr(dq), Arg::Ptr(ds), Arg::Ptr(s.xn.ptr), Arg::Ptr(s.lo.ptr), Arg::I32(260), Arg::F32(EPS)])?;
            let up = if compact { "mix_up_compact" } else { "mix_up_six" };
            return self.run(up, 256, 256, &[Arg::Ptr(s.lo.ptr), Arg::Ptr(uq), Arg::Ptr(uh), Arg::Ptr(us), Arg::Ptr(s.xn.ptr), Arg::Ptr(mixed), Arg::Ptr(s.inject.ptr)]);
        }
        self.norm(residual, m.norm.ptr, s.xn.ptr, WIDE, D, WIDE)?;
        down.mul(s.xn.ptr, s.lo.ptr)?;
        self.run("hc_lo", 1, 288, &[Arg::Ptr(s.lo.ptr), Arg::I32(256), Arg::I32(HC as i32), Arg::Ptr(s.inject.ptr)])?;
        up.mul(s.lo.ptr, s.gate.ptr)?;
        self.each("hc_mixed", D, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(s.gate.ptr), Arg::Ptr(mixed), Arg::I32(D as i32), Arg::I32(HC as i32)])
    }

    fn combine(&self) -> Res<()> {
        let s = &self.s;
        if self.plain {
            return self.each("add_res", D, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.block.ptr), Arg::I32(D as i32)]);
        }
        self.each("hc_combine", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(s.inject.ptr), Arg::I32(D as i32), Arg::I32(HC as i32)])
    }

    /// The picture whose tokens include token index k, if any.
    pub(crate) fn image_at(&self, k: usize) -> Option<&ImageSpan> {
        self.images.iter().find(|s| k >= s.start && k < s.start + s.len())
    }

    /// Gives tokens from..from+n (already in `tokens`) their M-RoPE positions, on the host and the GPU.
    pub(crate) fn assign_positions(&mut self, from: usize, n: usize) -> Res<()> {
        self.mpos_host.truncate(from);
        for k in from..from + n {
            let pos = match self.images.iter_mut().find(|s| k >= s.start && k < s.start + s.nx * s.ny) {
                Some(s) => {
                    let off = k - s.start;
                    if off == 0 {
                        s.pos0 = self.pos_next;
                    }
                    let (row, col) = ((off / s.nx) as i32, (off % s.nx) as i32);
                    if off + 1 == s.nx * s.ny {
                        self.pos_next = s.pos0 + s.nx.max(s.ny) as i32;
                    }
                    [s.pos0, s.pos0 + row, s.pos0 + col]
                }
                None => {
                    self.pos_next += 1;
                    [self.pos_next - 1; 3]
                }
            };
            self.mpos_host.push(pos);
        }
        let flat: Vec<i32> = self.mpos_host[from..from + n].iter().flatten().copied().collect();
        // queued behind the work before it, so the GPU is not left without work
        self.ring.send(self.gpu, self.mpos.ptr + (from * 12) as u64, &flat)
    }

    /// Starts a token: the residual becomes four copies of its embedding.
    pub fn embed(&mut self, token: u32) -> Res<()> {
        self.kv_need(self.tokens.len() + 1)?;
        if self.gpu_route {
            self.cache.prepare_token(self.gpu)?;
            self.s.took.clear()?;
        }
        let t = self.model.tensor("token_embd.weight")?;
        let (_, bytes) = t.kind.block();
        let row = D / t.kind.block().0 * bytes;
        let at = token as usize * row;
        let mut e = vec![0f32; D];
        quant::decode(t.kind, self.model.data(t).get(at..at + row).ok_or("token out of range")?, &mut e);
        if self.plain {
            self.s.res.write(0, &e)?;
        } else {
            for stream in 0..HC {
                self.s.res.write(stream * D * 4, &e)?;
            }
        }
        self.tokens.push(token);
        let k = self.tokens.len() - 1;
        self.assign_positions(k, 1)?;
        if let Some(s) = self.image_at(k) {
            // a picture's token fed alone (normally pictures go through prompt blocks)
            let row = s.embd[(k - s.start) * D..][..D].to_vec();
            if self.plain {
                self.s.res.write(0, &row)?;
            } else {
                for stream in 0..HC {
                    self.s.res.write(stream * D * 4, &row)?;
                }
            }
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            let rows = self.ple_hash.rows(&self.tokens);
            let (tx, rx) = std::sync::mpsc::channel();
            let job = self.ple_job(rows.clone())?;
            rayon::spawn(move || {
                let _ = tx.send(job());
            });
            *self.ple_next.lock().unwrap() = Some((self.tokens.len(), rows, rx));
        }
        Ok(())
    }

    /// A job decoding the given rows of the per-layer embedding table, each row's page faults on its own thread.
    pub(crate) fn ple_job(&self, rows: Vec<usize>) -> Res<impl FnOnce() -> Vec<f32> + Send + 'static> {
        let table = self.model.tensor("per_layer_token_embd.weight")?;
        let (values, bytes) = table.kind.block();
        let (dim, row, kind) = (table.shape[0], table.shape[0] / values * bytes, table.kind);
        let data = self.model.data(table);
        // SAFETY: the model's mapping lives as long as the engine, and every job is waited for within the step or block
        // that made it.
        let (ptr, len) = (data.as_ptr() as usize, data.len());
        let io = self.ple_io.clone();
        Ok(move || {
            let data: &[u8] = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
            let mut emb = vec![0f32; rows.len() * dim];
            use rayon::prelude::*;
            match &io {
                // direct reads into the row cache; a row whose read fails comes through the mapping
                Some(io) => emb.par_chunks_mut(dim).zip(rows.par_iter()).with_min_len(1).for_each_init(
                    || vec![0u8; row],
                    |raw, (out, &r)| {
                        let bytes = if io.get(r, raw).is_ok() { &raw[..] } else { &data[r * row..(r + 1) * row] };
                        quant::decode(kind, bytes, out)
                    }),
                None => emb.par_chunks_mut(dim).zip(rows.par_iter()).with_min_len(1).for_each(|(out, &r)| quant::decode(kind, &data[r * row..(r + 1) * row], out)),
            }
            emb
        })
    }

    pub fn set_residual(&self, v: &[f32]) -> Res<()> {
        self.s.res.write(0, v)
    }

    /// The embedding-table rows a token reads, from itself and the tokens before it.
    pub(crate) fn ple_rows(&self, history: &[u32]) -> Vec<usize> {
        self.ple_hash.rows(history)
    }

    pub(crate) fn per_layer_embedding(&self, p: &Ple) -> Res<()> {
        let started = std::time::Instant::now();
        // read ahead by `embed` for this token, or now
        let pending = self.ple_next.lock().unwrap().take();
        let (rows, emb) = match pending {
            Some((at, rows, rx)) if at == self.tokens.len() => (rows, rx.recv().map_err(|_| "per-layer embedding job failed")?),
            _ => {
                let rows = self.ple_hash.rows(&self.tokens);
                let emb = self.ple_job(rows.clone())?();
                (rows, emb)
            }
        };
        if let Some(dir) = crate::flags::var("ADA_PLE_DUMP") {
            self.dump_ple(dir, &rows, &emb, self.tokens.len() - 1, 1);
        }
        if crate::flags::has("ADA_PLE_TIME") {
            eprintln!("ple rows: waited {:.0} us", started.elapsed().as_secs_f64() * 1e6);
        }
        let s = &self.s;
        s.a.write(0, &emb)?;
        p.key.mul(s.a.ptr, s.big2.ptr)?;
        p.value.mul(s.a.ptr, s.b.ptr)?;
        self.norm(s.big2.ptr, p.norm_key.ptr, s.xn.ptr, WIDE, D, WIDE)?;
        self.norm(s.res.ptr, p.norm_query.ptr, s.gate.ptr, WIDE, D, WIDE)?;
        self.run("ple_gate", HC, 256, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(s.gate.ptr), Arg::Ptr(s.b.ptr), Arg::Ptr(s.big.ptr), Arg::I32(D as i32)])?;
        let pos = self.tokens.len() - 1;
        let slot = |back: usize| p.history.ptr + (((pos + PLE_RING - back) % PLE_RING) * WIDE * 4) as u64;
        self.norm(s.big.ptr, p.norm_conv.ptr, slot(0), WIDE, D, WIDE)?;
        self.each("conv4", WIDE, &[Arg::Ptr(slot(9)), Arg::Ptr(slot(6)), Arg::Ptr(slot(3)), Arg::Ptr(slot(0)), Arg::Ptr(p.conv.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(WIDE as i32)])?;
        self.each("add2", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.big.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(WIDE as i32)])
    }

    /// ADA_PLE_DUMP=DIR (P43): the first ADA_PLE_DUMP_MAX (default 3) per-layer embedding lookups of a process,
    /// with the token history they were computed from and the values read, as JSON lines in DIR/ple_dump.jsonl.
    /// A check reads the same rows again from the GGUF with an independent decoder. `pos..pos+n` are the positions
    /// of the `n` tokens in `rows`/`emb` (16 rows and D values each), with `self.tokens` holding the history.
    pub(crate) fn dump_ple(&self, dir: &str, rows: &[usize], emb: &[f32], pos: usize, n: usize) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let max: usize = crate::flags::var("ADA_PLE_DUMP_MAX").and_then(|v| v.parse().ok()).unwrap_or(3);
        let first = COUNT.fetch_add(n, Ordering::Relaxed);
        if n == 0 || rows.is_empty() || first >= max {
            return;
        }
        let (per, dim) = (rows.len() / n, emb.len() / rows.len());
        let mut out = String::new();
        for t in 0..n {
            let k = first + t;
            if k >= max || pos + t + 1 > self.tokens.len() || (t + 1) * per > rows.len() || (t + 1) * per * dim > emb.len() {
                continue;
            }
            let hist = &self.tokens[..pos + t + 1];
            let tail = &hist[hist.len().saturating_sub(16)..];
            let record = serde_json::json!({
                "n": k,
                "history_len": hist.len(),
                "history": tail,
                "rows": &rows[t * per..(t + 1) * per],
                "emb": emb[t * per * dim..(t + 1) * per * dim].iter().map(|v| format!("{:08x}", v.to_bits())).collect::<Vec<_>>(),
            });
            out.push_str(&record.to_string());
            out.push('\n');
        }
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(std::path::Path::new(dir).join("ple_dump.jsonl")) {
            use std::io::Write;
            let _ = f.write_all(out.as_bytes());
        }
    }

    /// The layer's DeltaNet or attention: mixed -> block.
    /// One token's DeltaNet or attention (`mix`) at position `pos`: mixed -> block.
    fn sequence_mix(&self, mix: &Mix, il: usize, pos: usize) -> Res<()> {
        let s = &self.s;
        let at = |m: &Mem, floats: usize| m.ptr + (floats * 4) as u64;
        match mix {
            Mix::Delta { qkvz, beta_alpha, dt, a, conv, norm, out, history, state, z, alpha } => {
                let qwen35 = z.is_some();
                if let (Some(zm), Some(am)) = (z, alpha) {
                    qkvz.mul(s.mixed.ptr, s.big.ptr)?;
                    zm.mul(s.mixed.ptr, at(&s.big, 8192))?;
                    beta_alpha.mul(s.mixed.ptr, s.c.ptr)?;
                    am.mul(s.mixed.ptr, at(&s.c, 32))?;
                } else {
                    qkvz.mul(s.mixed.ptr, s.big.ptr)?;
                    beta_alpha.mul(s.mixed.ptr, s.c.ptr)?;
                }
                let slot = |back: usize| at(history, ((pos + CONV_RING - back) % CONV_RING) * 8192);
                self.each("conv4_in", 8192, &[Arg::Ptr(slot(3)), Arg::Ptr(slot(2)), Arg::Ptr(slot(1)), Arg::Ptr(s.big.ptr), Arg::Ptr(slot(0)), Arg::Ptr(conv.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(8192)])?;
                // gates, q/k normalisation and the delta rule in one step
                self.run("delta_fused", 512, 256, &[Arg::Ptr(state.ptr), Arg::Ptr(s.big2.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(a.ptr), Arg::Ptr(s.xn.ptr), Arg::F32(EPS)])?;
                if qwen35 {
                    self.run("rms_silu", 32, 128, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(norm.ptr), Arg::Ptr(at(&s.big, 8192)), Arg::Ptr(s.gate.ptr), Arg::I32(128), Arg::I32(128), Arg::F32(EPS)])?;
                } else {
                    self.run("rms_gate", 32, 128, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(norm.ptr), Arg::Ptr(at(&s.big, 8192)), Arg::Ptr(s.gate.ptr), Arg::I32(128), Arg::I32(128), Arg::F32(EPS)])?;
                }
                out.mul(s.gate.ptr, s.block.ptr)
            }
            Mix::Attention { q, k, v, q_norm, k_norm, out, keys, values, host, qsa } => {
                if pos >= self.context {
                    return Err("the context is full".into());
                }
                q.mul(s.mixed.ptr, s.big.ptr)?;
                self.each("split_gate", 4096, &[Arg::Ptr(s.big.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(16), Arg::I32(256)])?;
                self.norm(s.big.ptr, q_norm.ptr, s.xn.ptr, 8192, 256, 256)?;
                k.mul(s.mixed.ptr, s.a.ptr)?;
                self.norm(s.a.ptr, k_norm.ptr, s.b.ptr, 512, 256, 256)?;
                v.mul(s.mixed.ptr, s.c.ptr)?;
                // rotated to the token's M-RoPE position (one token at a time is text: t = h = w)
                let rp = self.mpos_host.get(pos).map_or(pos as i32, |p| p[0]);
                self.each("rope", 16 * 32, &[Arg::Ptr(s.xn.ptr), Arg::I32(16), Arg::I32(512), Arg::I32(ROPE_DIMS), Arg::I32(rp), Arg::F32(ROPE_BASE)])?;
                self.each("rope", 2 * 32, &[Arg::Ptr(s.b.ptr), Arg::I32(2), Arg::I32(256), Arg::I32(ROPE_DIMS), Arg::I32(rp), Arg::F32(ROPE_BASE)])?;
                // this token's key and value into the cache: the GPU ring and the host tier
                let (hk, hv) = host.as_ref().map_or((0, 0), |h| (h.k, h.v));
                self.run("kv_put", 1, 128, &[Arg::Ptr(s.b.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::I32(self.window as i32), Arg::Ptr(hk), Arg::Ptr(hv), Arg::I32(pos as i32), Arg::I32(1), Arg::I32(kv_round8())])?;
                let dump = self.dump_pos();
                if let Some(p) = dump {
                    crate::lcdump::put_mem("mixed", p, il, s.mixed.ptr, D * 4)?;
                }
                let (list, n) = match qsa {
                    Some(x) => self.qsa_step(x, pos, il)?,
                    None => (0, pos + 1),
                };
                if let (Some(p), true) = (dump, list != 0) {
                    crate::lcdump::put_mem("list", p, il, list, QSA_TOP * 4)?;
                }
                self.attend_row(keys, values, host.as_ref(), pos, list, n, s.xn.ptr, s.gate.ptr)?;
                if let Some(p) = dump {
                    crate::lcdump::put_mem("attn", p, il, s.gate.ptr, 4096 * 4)?;
                }
                self.each("gate_mul", 4096, &[Arg::Ptr(s.gate.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(4096)])?;
                out.mul(s.gate.ptr, s.block.ptr)
            }
        }
    }

    pub(crate) fn score_queries(&self, qi: u64, pooled: u64, scores: u64, nb: usize, n: usize) -> Res<()> {
        self.k["qsa_scores"].launch_2d(nb.div_ceil(8) as u32, n as u32, 256,
            &[Arg::Ptr(qi), Arg::Ptr(pooled), Arg::Ptr(scores), Arg::I32(nb as i32)])
    }

    /// One query, using the same gather, far-cache policy and reduction for
    /// plain decode and multi-row verification. The caller serializes KV writes.
    pub(crate) fn attend_row(&self, keys: &Mem, values: &Mem, host: Option<&HostKv>,
                             pos: usize, list: u64, n: usize, query: u64, output: u64) -> Res<()> {
        let s = &self.s;
        // Every cell up to pos (then pos < window, so slot = cell), or the kept ones: gathered from both tiers
        // when the host holds some, else listed.
        let (keys, values, cells) = match (list, host) {
            (0, _) => (keys.ptr, values.ptr, 0),
            (_, Some(h)) if h.pages.is_some() => {
                let p = h.pages.as_ref().expect("matched");
                (keys.ptr, values.ptr, self.pages_step(h, p, list, pos, n, keys.ptr, values.ptr)?)
            }
            (_, Some(h)) => {
                let (gk, gv) = self.gathered();
                let plan = if h.slots == 0 { 0 } else { self.far_plan_at() };
                if plan != 0 {
                    self.run("far_plan", 1, QSA_TOP as u32, &[Arg::Ptr(list), Arg::I32(pos as i32), Arg::I32(self.window as i32), Arg::I32(h.slots as i32), Arg::Ptr(h.tags.ptr), Arg::Ptr(h.claim.ptr), Arg::Ptr(plan)])?;
                }
                self.run("kv_gather", n.div_ceil(2), 256, &[Arg::Ptr(list), Arg::I32(pos as i32), Arg::I32(n as i32), Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::I32(self.window as i32), Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::Ptr(gk), Arg::Ptr(gv), Arg::Ptr(plan), Arg::Ptr(h.far.ptr)])?;
                (gk, gv, 0)
            }
            (_, None) => {
                let cells = self.qsa_cells_at();
                self.each("qsa_cells_list", n, &[Arg::Ptr(list), Arg::I32(pos as i32), Arg::I32(n as i32), Arg::Ptr(cells)])?;
                (keys.ptr, values.ptr, cells)
            }
        };
        // split over the cells (at most 64 parts), then joined (kernels/qsa_attn.cuh)
        let per = n.div_ceil(64).next_multiple_of(64).max(64);
        let chunks = n.div_ceil(per);
        self.k["attn_decode"].launch_2d(
            chunks as u32,
            2,
            256,
            &[Arg::Ptr(query), Arg::I32(512), Arg::Ptr(keys), Arg::Ptr(values), Arg::Ptr(cells), Arg::I32(n as i32), Arg::I32(per as i32), Arg::F32(0.0625), Arg::Ptr(s.attn.ptr)],
        )?;
        self.each("attn_combine", 16 * 256, &[Arg::Ptr(s.attn.ptr), Arg::I32(chunks as i32), Arg::Ptr(output)])
    }

    // Causal microbatch: write the next KV row only after the preceding
    // query has gathered its full window. The far cache is shared by rows.
    pub(crate) fn sparse_check(&self, mix: &Mix, il: usize, pos: usize, n: usize, x: u64, out: u64) -> Res<()> {
        for t in 0..n {
            let offset = (t * D * 4) as u64;
            self.each("copy_f32", D, &[Arg::Ptr(x + offset), Arg::Ptr(self.s.mixed.ptr), Arg::I32(D as i32)])?;
            self.sequence_mix(mix, il, pos + t)?;
            self.each("copy_f32", D, &[Arg::Ptr(self.s.block.ptr), Arg::Ptr(out + offset), Arg::I32(D as i32)])?;
        }
        Ok(())
    }

    /// ADA_L2=MB (default 0 = off): the next layer's first matrices pulled into L2 on a side stream while this layer's
    /// experts are chosen (ADA_L2_MODE=1: loads instead of prefetch hints).
    fn prefetch_next(&self, il: usize) -> Res<()> {
        static BUDGET: std::sync::OnceLock<(usize, i32)> = std::sync::OnceLock::new();
        let (budget, mode) = *BUDGET.get_or_init(|| {
            (crate::flags::var("ADA_L2").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) << 20, crate::flags::var("ADA_L2_MODE").and_then(|v| v.parse().ok()).unwrap_or(0))
        });
        if budget == 0 || il + 1 >= LAYERS {
            return Ok(());
        }
        let l = &self.layers[il + 1];
        let mut list: Vec<&Matrix> = Vec::new();
        for mix in [&l.attn_mixer, &l.ffn_mixer] {
            if let Some(d) = &mix.down { list.push(d); }
            if let Some(u) = &mix.up { list.push(u); }
        }
        match &l.mix {
            Mix::Delta { qkvz, beta_alpha, out, z, alpha, .. } => {
                list.extend([qkvz, beta_alpha, out]);
                list.extend(z.iter());
                list.extend(alpha.iter());
            }
            Mix::Attention { q, k, v, out, .. } => list.extend([q, k, v, out]),
        }
        list.push(&l.router);
        let mut left = budget;
        for m in list {
            for (ptr, bytes) in m.ranges() {
                let n = bytes.min(left);
                if n < 128 {
                    return Ok(());
                }
                self.k["l2_prefetch"].launch_on(&self.l2_stream, 48, 1, 256, &[Arg::Ptr(ptr), Arg::Size(n), Arg::I32(mode), Arg::Ptr(0)])?;
                left -= n;
            }
        }
        Ok(())
    }

    /// The mixture of experts: mixed -> block. Waits for the router, because the CPU chooses the experts.
    fn experts(&mut self, il: usize) -> Res<()> {
        if self.gpu_route {
            return self.experts_on_gpu(il);
        }
        let l = &self.layers[il];
        let s = &self.s;
        // The experimental paths are for native, single-token, rank-ordered decode.
        let eligible = split_misses() && exact_sum() && self.cpu_pool.is_none()
            && !debug_skip_misses() && decode_tail_skip().is_none()
            && l.expert_few.0.is_some() && l.experts.iter().all(|t| native_expert(t.kind));
        static PIPE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        static CPU_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        static SCHED_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let pipeline = eligible && *PIPE.get_or_init(|| crate::flags::is("ADA_DECODE_PIPE", "1"));
        // P19: 0 = GPU-only, 1 = P13 threshold heuristic (`ADA_DECODE_CPU_MIN`), 2 = adaptive cost-based scheduler.
        let mode = *MODE.get_or_init(|| {
            if crate::flags::is("ADA_DECODE_SCHED", "0") || crate::flags::var("ADA_DECODE_CPU_MIN") == Some("0") { return 0; }
            if crate::flags::is("ADA_DECODE_SCHED", "p13") || crate::flags::var("ADA_DECODE_CPU_MIN").is_some() { return 1; }
            if crate::flags::is("ADA_DECODE_SCHED", "1") || crate::flags::var("ADA_DECODE_SCHED").is_none() { return 2; }
            0
        });
        let cpu_min = *CPU_MIN.get_or_init(|| crate::flags::var("ADA_DECODE_CPU_MIN")
            .and_then(|v| v.parse().ok()).filter(|n| (4..=24).contains(n)).unwrap_or(0));
        let sched_min = *SCHED_MIN.get_or_init(|| crate::flags::var("ADA_DECODE_SCHED_MIN")
            .and_then(|v| v.parse().ok()).filter(|n| (3..=24).contains(n)).unwrap_or(3));
        let schedule = eligible && mode != 0 && (mode != 1 || cpu_min != 0) && !crate::cpu_experts::i16_input();
        l.router.mul(s.mixed.ptr, s.logits8.ptr)?;
        // The next layer's router on this layer's input: a guess at which experts it will want.
        // Only worth a second router pass when fetching ahead is on (or its accuracy is being measured).
        let guessing = il + 1 < LAYERS && (guess_size() > 0 || crate::flags::has("ADA_GUESS"));
        if guessing {
            self.layers[il + 1].router.mul(s.mixed.ptr, s.logits8.ptr + 256 * 4)?;
        }
        // The router's scores go back to the CPU on a side stream while the main stream computes the shared expert, so
        // the GPU has work while the CPU picks the experts.
        self.routed.record(&crate::cuda::Stream::main())?;
        self.routed.wait_in(&self.copier)?;
        self.prefetch_next(il)?;
        s.logits8.read_async(&mut self.pinned, 512 * 4, &self.copier)?;
        if self.cpu_pool.is_some() || schedule {
            s.mixed.read_async(&mut self.pinned_x, D * 4, &self.copier)?;
        }
        self.landed.record(&self.copier)?;
        self.shared_expert(il)?;
        let waited = std::time::Instant::now();
        self.landed.synchronize()?;
        let landed = std::time::Instant::now();
        crate::cuda::add_time(0, (landed - waited).as_nanos() as u64);
        let mut logits = [0f32; 256];
        logits.copy_from_slice(&self.pinned.floats(512)[..256]);
        let mut next = [0f32; 256];
        next.copy_from_slice(&self.pinned.floats(512)[256..]);
        self.mark("router")?;
        let (ids, scores) = crate::moe::route(&logits);
        if let Some(guess) = self.guess.take() {
            self.guess_slots += 8;
            self.guess_right += ids.iter().filter(|e| guess[..8].contains(e)).count();
            self.guess_right12 += ids.iter().filter(|e| guess.contains(e)).count();
        }
        if guessing {
            let mut order: Vec<usize> = (0..256).collect();
            order.select_nth_unstable_by(11, |&a, &b| next[b].total_cmp(&next[a]));
            order[..12].sort_by(|&a, &b| next[b].total_cmp(&next[a]));
            self.guess = Some(std::array::from_fn(|i| order[i]));
        }
        let l = &self.layers[il];
        self.chosen = ids;
        self.cache.begin();
        if schedule { self.cache.sample_landing(std::time::Instant::now()); }
        let tensors = [&l.experts[0], &l.experts[1], &l.experts[2]];
        // Uncached experts come in beside the main stream, which meanwhile works on the cached ones; then on those.
        // With two or more experts uncached, the CPU takes the one with the smallest weight while PCIe brings the others.
        let mut on_cpu = 0u8;
        if schedule {
            on_cpu = if mode == 1 {
                self.cache.cpu_candidate(il, &ids, cpu_min)
            } else {
                self.cache.adaptive_candidates(il, &ids, sched_min)
            };
            for i in 0..8 {
                if on_cpu & (1 << i) != 0 { self.cache.note_elsewhere(il, ids[i]); }
            }
            self.cache.note_offloaded(on_cpu != 0);
        } else if eligible {
            self.cache.note_offloaded(false);
        }
        if !schedule && split_misses() && self.cpu_pool.is_some() {
            let missing: Vec<usize> = (0..8).filter(|&i| !self.cache.is_cached(il, ids[i])).collect();
            if missing.len() >= 2 {
                let pick = *missing.iter().min_by(|&&a, &&b| scores[a].total_cmp(&scores[b])).expect("not empty");
                on_cpu = 1 << pick;
            }
        }
        // ADA_DECODE_TAIL_SKIP=R (Strata's STRATA_ROUTE_TAIL_SKIP, changes the output): an expert at router rank R or lower
        // (0 = the best) that is not in VRAM is neither copied nor computed; its weight is dropped, not given to the others.
        let mut skipped = 0u8;
        if let Some(from) = decode_tail_skip() {
            for k in from..8 {
                if on_cpu & (1 << k) == 0 && !self.cache.is_cached(il, ids[k]) {
                    skipped |= 1 << k;
                }
            }
            crate::prefill::TAIL_SKIPPED.fetch_add(u64::from(skipped.count_ones()), std::sync::atomic::Ordering::Relaxed);
        }
        let (slots, missed) = if split_misses() {
            self.cache.get_layer_split(self.gpu, self.model, il, tensors, &ids, on_cpu | skipped, pipeline)?
        } else {
            (self.cache.get_layer(self.gpu, self.model, il, tensors, &ids)?, 0)
        };
        self.mark("expert fetch")?;
        let hits = !missed & !on_cpu & !skipped;
        // One launch per group, the cached experts first; the uncached ones once their transfers have landed.
        // (at most two groups: a fixed array, no allocation on this per-layer path)
        let mut group_list = [(0u8, false); 2];
        let mut ngroups = 0;
        if hits != 0 {
            group_list[ngroups] = (hits, false);
            ngroups += 1;
        }
        if missed != 0 && !debug_skip_misses() {
            group_list[ngroups] = (missed, true);
            ngroups += 1;
        }
        // Exact sums (the default, ADA_EXACT_SUM=0 restores the old ones): every expert's down projection goes to its own
        // row and the rows are added in router rank order, so the result does not depend on which experts happened to be
        // cached. The adaptive CPU path supplies its own rank row too.
        let parts = exact_sum() && (on_cpu == 0 || schedule) && !debug_skip_misses();
        // CUDA reductions over two partial sums depend on which matrices
        // happened to be cached. Scatter the gate/up products to router
        // rank instead, and run the ordinary eight-expert down kernel once.
        if ngroups == 2 && on_cpu == 0 && !parts && skipped == 0 {
            let (s, l) = (&self.s, &self.layers[il]);
            if let Some(gu) = &l.ordered_gateup {
                let mut tables = [0u64; 48];
                for m in 0..3 {
                    for i in 0..8 {
                        tables[16*m+i] = slots[m][i];
                        tables[16*m+8+i] = slots[m][i] + WORDS_BYTES as u64;
                    }
                }
                self.ring.send(self.gpu, s.tables.ptr, &tables)?;
                self.ring.send(self.gpu, s.scores.ptr, &scores)?;
                let table = |i: u64| Arg::Ptr(s.tables.ptr + i*64);
                for &(mask, late) in &group_list[..ngroups] {
                    if late { self.cache.wait_misses()?; }
                    let count = mask.count_ones();
                    let mut order = 0i32;
                    for i in (0..8).rev() {
                        if mask & (1 << i) != 0 { order = (order << 3) | i; }
                    }
                    gu.launch((expert_blocks().0 * count).div_ceil(8).max(36), 256, &[
                        table(0), table(1), table(2), table(3), Arg::Ptr(s.mixed.ptr), Arg::Ptr(s.experts_g.ptr),
                        Arg::I32(count as i32), Arg::I32(order)])?;
                }
                l.expert_run[2].launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(s.experts_g.ptr),
                    Arg::Ptr(0), Arg::Ptr(s.scores.ptr), Arg::Ptr(s.a.ptr), Arg::I32(512), Arg::I32(D as i32)])?;
                ngroups = 0;
            }
        }
        let mut cpu_done = on_cpu == 0 || schedule;
        for (part, &(group, late)) in group_list[..ngroups].iter().enumerate() {
            if late && !pipeline {
                if !cpu_done {
                    self.cpu_expert(il, &ids, &scores, on_cpu)?;
                    cpu_done = true;
                }
                self.cache.wait_misses()?;
            }
            // the group's entries first; a kernel for n entries reads no others
            let mut members = [0usize; 8];
            let mut count = 0;
            for i in 0..8 {
                if group & (1 << i) != 0 {
                    members[count] = i;
                    count += 1;
                }
            }
            let mut tables = [0u64; 48];
            let mut weights = [0f32; 8];
            for i in 0..8 {
                let from = members[i.min(count - 1)];
                weights[i] = if i < count { scores[from] } else { 0.0 };
                for m in 0..3 {
                    tables[m * 16 + i] = slots[m][from];
                    tables[m * 16 + 8 + i] = slots[m][from] + WORDS_BYTES as u64;
                }
            }
            let (s, l) = (&self.s, &self.layers[il]);
            let out = if part == 0 { &s.a } else { &s.a2 };
            let (tables_at, scores_at) = if pipeline && missed != 0 {
                // Don't queue tiny H2D table transfers behind the bulk expert copies.
                // Each group has a separate host slice. The next layer's router
                // read fences both copies. Main-stream order allows reusing s.tables.
                let offset = 2048 + part * 512;
                // SAFETY: the upper 2 KiB of the 4 KiB router buffer are unused.
                // Each group writes 384 bytes of addresses and 32 bytes of weights.
                unsafe {
                    let p = self.pinned.as_mut_ptr().add(offset);
                    std::ptr::copy_nonoverlapping(tables.as_ptr().cast::<u8>(), p, 384);
                    std::ptr::copy_nonoverlapping(weights.as_ptr().cast::<u8>(), p.add(384), 32);
                }
                let src = self.pinned.device_ptr()? + offset as u64;
                self.each("copy_f32", 104, &[Arg::Ptr(src), Arg::Ptr(s.tables.ptr), Arg::I32(104)])?;
                if late { self.cache.wait_gate()?; }
                (s.tables.ptr, s.tables.ptr + 384)
            } else {
                let t = s.tables.ptr + (part * 6 * 64) as u64;
                let w = s.scores.ptr + (part * 32) as u64;
                self.ring.send(self.gpu, t, &tables)?;
                self.ring.send(self.gpu, w, &weights)?;
                (t, w)
            };
            let table = |i: usize| Arg::Ptr(tables_at + (i * 64) as u64);
            // exact: each member's down projection into the row of its router rank (the routes are in rank order)
            let order = (0..count).fold(0i32, |o, i| o | ((members[i] as i32) << (3 * i)));
            let down_parts = |h: u64, u: u64| {
                if pipeline && late { self.cache.wait_misses()?; }
                l.expert_parts.launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(h), Arg::Ptr(u),
                    Arg::Ptr(scores_at), Arg::Ptr(s.parts8.ptr), Arg::I32(512), Arg::I32(D as i32), Arg::I32(count as i32), Arg::I32(order)])
            };
            match (&l.expert_gateup, &l.expert_few.0) {
                // fewer than 8: only those read (blocks in proportion)
                (_, Some(gu)) if count < 8 => {
                    let blocks = |b: u32| (b * count as u32).div_ceil(8).max(36);
                    gu.launch(blocks(expert_blocks().0), 256, &[table(0), table(1), table(2), table(3), Arg::Ptr(s.mixed.ptr), Arg::Ptr(s.experts_g.ptr), Arg::I32(count as i32)])?;
                    if parts {
                        down_parts(s.experts_g.ptr, 0)?;
                    } else {
                        l.expert_few.1.launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(s.experts_g.ptr), Arg::Ptr(0), Arg::Ptr(scores_at), Arg::Ptr(out.ptr), Arg::I32(512), Arg::I32(D as i32), Arg::I32(count as i32)])?;
                    }
                }
                // h = silu(gate) * up straight from one kernel; down reads it as is.
                (Some(k), _) => {
                    k.launch(expert_blocks().0, 256, &[table(0), table(1), table(2), table(3), Arg::Ptr(s.mixed.ptr), Arg::Ptr(s.experts_g.ptr)])?;
                    if parts {
                        down_parts(s.experts_g.ptr, 0)?;
                    } else {
                        l.expert_run[2].launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(s.experts_g.ptr), Arg::Ptr(0), Arg::Ptr(scores_at), Arg::Ptr(out.ptr), Arg::I32(512), Arg::I32(D as i32)])?;
                    }
                }
                (None, _) => {
                    for (m, o) in [(0usize, &s.experts_g), (1, &s.experts_u)] {
                        l.expert_run[m].launch(expert_blocks().0, 256, &[table(2 * m), table(2 * m + 1), Arg::Ptr(s.mixed.ptr), Arg::Ptr(o.ptr), Arg::I32(D as i32), Arg::I32(512)])?;
                    }
                    if parts {
                        down_parts(s.experts_g.ptr, s.experts_u.ptr)?;
                    } else {
                        l.expert_run[2].launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(s.experts_g.ptr), Arg::Ptr(s.experts_u.ptr), Arg::Ptr(scores_at), Arg::Ptr(out.ptr), Arg::I32(512), Arg::I32(D as i32)])?;
                    }
                }
            }
        }
        if schedule && on_cpu != 0 {
            // Both GPU groups are queued. CPU computation now overlaps the
            // remaining transfers and math. Join before the rank-ordered sum.
            for rank in 0..8 {
                if on_cpu & (1 << rank) != 0 {
                    self.decode_cpu_rank(il, ids[rank], rank, scores[rank])?;
                }
            }
        } else if !cpu_done {
            self.cpu_expert(il, &ids, &scores, on_cpu)?;
        }
        self.mark("expert maths")?;
        let s = &self.s;
        crate::cuda::add_time(1, landed.elapsed().as_nanos() as u64);
        if parts {
            // the 8 rows added in rank order: the same sum whichever experts were cached
            if self.plain {
                return self.each("combine_plain_parts", D, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.parts8.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.block.ptr), Arg::I32(i32::from(!skipped))]);
            }
            return self.each("combine_moe_parts", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.parts8.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.inject.ptr), Arg::Ptr(s.block.ptr), Arg::I32(i32::from(!skipped))]);
        }
        let second = if ngroups > 1 { s.a2.ptr } else { 0 };
        let third = if on_cpu != 0 { s.a3.ptr } else { 0 };
        // routed + gated shared expert, added into the residual streams (and kept in `block` for verification)
        if self.plain {
            return self.each("combine_plain", D, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.a.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(second), Arg::Ptr(third)]);
        }
        self.each("combine_moe", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.a.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.inject.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(second), Arg::Ptr(third)])
    }

    /// Where decoding's QSA arrays live in `s.qsa`: raw key, query, scores, flags, cells, kept blocks, gathered K and V.
    fn qsa_layout(&self) -> [u64; 8] {
        let base = self.s.qsa.ptr;
        let (raw, qi) = (base, base + 128 * 4);
        let scores = qi + 512 * 4;
        let flags = scores + (self.context / QSA_POOL * 4) as u64;
        let cells = (flags + (self.context / QSA_POOL) as u64).next_multiple_of(64);
        let list = (cells + ((QSA_TOP * QSA_POOL + QSA_POOL) * 4) as u64).next_multiple_of(64);
        let gk = (list + (QSA_TOP * 4) as u64).next_multiple_of(256);
        let gv = gk + ((QSA_TOP * QSA_POOL + QSA_POOL) * 1024) as u64;
        [raw, qi, scores, flags, cells, list, gk, gv]
    }

    /// Where far_plan leaves each kept block's source.
    fn far_plan_at(&self) -> u64 {
        (self.qsa_layout()[7] + ((QSA_TOP * QSA_POOL + QSA_POOL) * 1024) as u64).next_multiple_of(256)
    }

    /// Forgets the far caches' blocks (their positions are about to hold other tokens).
    fn forget_far(&self) -> Res<()> {
        for l in &self.layers {
            if let Mix::Attention { host: Some(h), .. } = &l.mix {
                h.tags.clear()?;
            }
        }
        Ok(())
    }

    pub(crate) fn qsa_kernel(prompt_blocks: Option<usize>) -> &'static str {
        static SELECT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let mode = SELECT.get_or_init(|| std::env::var("ADA_QSA_SCAN").unwrap_or_default());
        // Parallel scans help the single-query launch. For large prompt
        // histograms the extra work lost to the original selector at 32K
        // and 64K blocks. Keep the old path above the measured win range.
        let batch = prompt_blocks.is_some();
        if prompt_blocks.unwrap_or(0) <= 8192
            && (mode == "1" || mode == if batch { "prompt" } else { "decode" }) {
            "qsa_scan_select"
        } else {
            "qsa_select"
        }
    }

    fn qsa_cells_at(&self) -> u64 {
        self.qsa_layout()[4]
    }

    /// Room for the gathered keys and values of one token's attended cells.
    fn gathered(&self) -> (u64, u64) {
        let l = self.qsa_layout();
        (l[6], l[7])
    }

    /// The block selection for the token at `pos`: its indexer key joins the blocks, and once it can see more than
    /// QSA_TOP blocks it keeps the best. Returns the list of kept blocks (0 for every cell up to pos) and the number of
    /// cells to attend to.
    fn qsa_step(&self, x: &Qsa, pos: usize, il: usize) -> Res<(u64, usize)> {
        let [raw, qi, scores, flags, _, list, _, _] = self.qsa_layout();
        x.k.mul(self.s.mixed.ptr, raw)?;
        if (pos + 1) % QSA_POOL == 0 {
            self.run("qsa_pool", 1, 128, &[Arg::Ptr(raw), Arg::Ptr(x.ring.ptr), Arg::I32(pos as i32), Arg::I32(pos as i32 + 1), Arg::Ptr(x.k_norm.ptr), Arg::Ptr(x.pooled.ptr), Arg::F32(EPS), Arg::F32(ROPE_BASE), Arg::Ptr(self.mpos.ptr)])?;
        }
        self.run("qsa_ring", 1, 128, &[Arg::Ptr(raw), Arg::Ptr(x.ring.ptr), Arg::I32(pos as i32), Arg::I32(pos as i32 + 1)])?;
        let nv = (pos + 1) / QSA_POOL;
        if nv <= QSA_TOP || qsa_off() {
            return Ok((0, pos + 1));
        }
        x.q.mul(self.s.mixed.ptr, qi)?;
        self.norm(qi, x.q_norm.ptr, qi, 512, 128, 128)?;
        let rp = self.mpos_host.get(pos).map_or(pos as i32, |p| p[0]);
        self.each("rope", 4 * 32, &[Arg::Ptr(qi), Arg::I32(4), Arg::I32(128), Arg::I32(ROPE_DIMS), Arg::I32(rp), Arg::F32(ROPE_BASE)])?;
        self.score_queries(qi, x.pooled.ptr, scores, nv, 1)?;
        let dump = crate::flags::var("ADA_QSA_DUMP");
        self.run(Self::qsa_kernel(None), 1, 1024, &[Arg::Ptr(scores), Arg::Ptr(if dump.is_some() { flags } else { 0 }), Arg::I32(nv as i32), Arg::I32(pos as i32), Arg::Ptr(list)])?;
        // ADA_QSA_DUMP=dir: this layer's block scores and picks, overwritten each token (the last one stays)
        if let Some(dir) = dump {
            let (mut sc, mut fl) = (vec![0f32; nv], vec![0u8; nv]);
            Mem::view(scores, nv * 4).read(&mut sc)?;
            Mem::view(flags, nv).read(&mut fl)?;
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join(format!("ada-{il}-score.bin")), sc.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
            std::fs::write(dir.join(format!("ada-{il}-flags.bin")), &fl)?;
        }
        Ok((list, QSA_TOP * QSA_POOL + (pos + 1) % QSA_POOL))
    }

    /// The routed expert(s) in `which` computed on the CPU from the page-locked copy, weighted, sent to `a3`.
    fn cpu_expert(&mut self, il: usize, ids: &[usize; 8], scores: &[f32; 8], which: u8) -> Res<()> {
        let started = std::time::Instant::now();
        let x = crate::cpu::quantize(self.pinned_x.floats(D));
        let mut total = vec![0f32; D];
        let l = &self.layers[il];
        for i in (0..8).filter(|&i| which & (1 << i) != 0) {
            let tensors = [&l.experts[0], &l.experts[1], &l.experts[2]];
            let mats: [(quant::Kind, &[u8]); 3] = std::array::from_fn(|m| {
                let (p, n) = self.cache.raw(self.model, tensors[m], il, m, ids[i]);
                // SAFETY: the page-locked copy (or the mapped file) outlives this call.
                (tensors[m].kind, unsafe { std::slice::from_raw_parts(p, n) })
            });
            let mut out = vec![0f32; D];
            crate::cpu::expert(self.cpu_pool.as_ref().expect("checked by the caller"), mats, &x, &mut out);
            total.iter_mut().zip(&out).for_each(|(t, o)| *t += scores[i] * o);
        }
        if crate::flags::has("ADA_CPU_TIME") {
            eprintln!("cpu expert: {:.0} us", started.elapsed().as_secs_f64() * 1e6);
        }
        self.ring.send(self.gpu, self.s.a3.ptr, &total)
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
        self.sequence_mix(&l.mix, il, self.tokens.len() - 1)?;
        self.mark(if il % 4 == 3 { "attention" } else { "deltanet" })?;
        self.combine()
    }

    /// The second half: mixer and experts.
    pub fn expert_half(&mut self, il: usize) -> Res<()> {
        self.mix(&self.layers[il].ffn_mixer)?;
        self.mark("mixers")?;
        self.experts(il)
    }

    /// What the last half added, before the hyper-connection weights.
    pub fn block(&self, out: &mut [f32]) -> Res<()> {
        self.s.block.read(out)
    }

    /// The mixture of experts with no stop for the CPU: router, shared expert, choice and lookup on the GPU, and the
    /// experts from their slots or, when not cached, from host memory.
    fn experts_on_gpu(&mut self, il: usize) -> Res<()> {
        let (l, s) = (&self.layers[il], &self.s);
        let (table, raw) = self.cache.routing_tables().ok_or("routing tables missing")?;
        let (gu, down, blk, blk_down) = l.expert_mixed.as_ref().ok_or("no mixed expert kernels")?;
        l.router.mul(s.mixed.ptr, s.logits8.ptr)?;
        self.shared_expert(il)?;
        self.run(
            "route_gpu",
            1,
            256,
            &[
                Arg::Ptr(s.logits8.ptr),
                Arg::I32(il as i32),
                Arg::Ptr(table),
                Arg::Ptr(raw),
                Arg::Ptr(s.xt.ptr),
                Arg::Ptr(s.scores.ptr),
                Arg::Ptr(s.ids.ptr),
                Arg::Ptr(self.cache.spares_ptr()),
                Arg::Ptr(s.targets.ptr),
                Arg::Ptr(s.took.ptr),
                Arg::Ptr(s.missing.ptr),
            ],
        )?;
        const CHUNKS: usize = 32;
        self.run("fetch_missing", 24 * CHUNKS, 256, &[Arg::Ptr(s.xt.ptr), Arg::Ptr(raw), Arg::I32(il as i32), Arg::Ptr(s.ids.ptr), Arg::Ptr(s.staging.ptr), Arg::I32(STAGE_BYTES as i32), Arg::I32(CHUNKS as i32), Arg::Ptr(s.missing.ptr)])?;
        // misses that got a spare slot: repacked into it now, so this token and the next ones use the fast layout
        for (kind, first, count) in [(l.experts[0].kind, 0usize, 16usize), (l.experts[2].kind, 16, 8)] {
            self.cache.repacker(kind)?.launch(
                (count * 4096 / 8) as u32,
                256,
                &[Arg::Ptr(s.staging.ptr + (first * STAGE_BYTES) as u64), Arg::Ptr(s.targets.ptr + (first * 8) as u64), Arg::I32(STAGE_BYTES as i32), Arg::I32(count as i32)],
            )?;
        }
        gu.launch(expert_blocks().0, 256, &[Arg::Ptr(s.xt.ptr), Arg::I32(*blk as i32), Arg::Ptr(s.mixed.ptr), Arg::Ptr(s.experts_g.ptr)])?;
        down.launch(expert_blocks().1, 256, &[Arg::Ptr(s.xt.ptr + 48 * 8), Arg::I32(*blk_down as i32), Arg::Ptr(s.experts_g.ptr), Arg::Ptr(s.scores.ptr), Arg::Ptr(s.a.ptr)])?;
        if self.plain {
            return self.each("combine_plain", D, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.a.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(0), Arg::Ptr(0)]);
        }
        self.each("combine_moe", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.a.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.inject.ptr), Arg::Ptr(s.block.ptr), Arg::Ptr(0), Arg::Ptr(0)])
    }

    /// After a token routed on the GPU (the GPU has finished it): the cache learns what was used and loads what was missing.
    fn after_token(&mut self) -> Res<()> {
        if !self.gpu_route {
            return Ok(());
        }
        let (mut ids, mut took) = ([0i32; LAYERS * 8], [0i32; 360]);
        self.s.ids.read(&mut ids)?;
        self.s.took.read(&mut took)?;
        self.cache.record_token(&ids, &took);
        Ok(())
    }

    /// The shared expert into `c`, its gate weight's logit into `d`.
    fn shared_expert(&self, il: usize) -> Res<()> {
        let (l, s) = (&self.layers[il], &self.s);
        match (l.shared_gate.q8(), l.shared_up.q8(), l.shared_pick.f32()) {
            (Some((gq, gs)), Some((uq, us)), Some(pick)) if l.shared_gate.rows == 512 && l.shared_gate.cols == D => {
                self.run("shared_in", 65, 256, &[Arg::Ptr(s.mixed.ptr), Arg::Ptr(gq), Arg::Ptr(gs), Arg::Ptr(uq), Arg::Ptr(us), Arg::Ptr(pick), Arg::Ptr(s.b.ptr), Arg::Ptr(s.d.ptr)])?;
            }
            _ => {
                l.shared_gate.mul(s.mixed.ptr, s.b.ptr)?;
                l.shared_up.mul(s.mixed.ptr, s.c.ptr)?;
                self.each("silu_mul", 512, &[Arg::Ptr(s.b.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.b.ptr), Arg::I32(512)])?;
                l.shared_pick.mul(s.mixed.ptr, s.d.ptr)?;
            }
        }
        l.shared_down.mul(s.b.ptr, s.c.ptr)
    }

    /// Runs layer `il` on the residual. `ffn` can be false for the last layer of a prompt token that needs no output.
    pub fn layer(&mut self, il: usize, ffn: bool) -> Res<()> {
        if self.draft.is_some() { self.df_capture(il,self.tokens.len().saturating_sub(1),1,self.s.res.ptr)?; }
        let dump = self.dump_pos();
        if dump == Some(self.prompt_end) {
            self.dump_state(il, self.prompt_end)?;
        }
        self.sequence_half(il)?;
        if ffn {
            // While the GPU works on the first half, fetch the experts guessed for the second.
            let k = guess_size();
            if let (Some(g), true) = (self.guess, k > 0) {
                let l = &self.layers[il];
                self.cache.prefetch(self.gpu, self.model, il, [&l.experts[0], &l.experts[1], &l.experts[2]], &g[..k])?;
            }
            self.expert_half(il)?;
        }
        if let Some(pos) = dump {
            crate::lcdump::put_mem("res", pos, il, self.s.res.ptr, WIDE * 4)?;
        }
        Ok(())
    }

    /// ADA_LC_DUMP: the position of the token in flight when it is one of the first decoding tokens to dump.
    pub(crate) fn dump_pos(&self) -> Option<usize> {
        if !crate::lcdump::on() || self.tokens.is_empty() {
            return None;
        }
        let pos = self.tokens.len() - 1;
        (pos >= self.prompt_end && pos < self.prompt_end + crate::lcdump::tokens()).then_some(pos)
    }

    /// ADA_LC_DUMP: hashes of layer `il`'s cache state as the prompt left it (see src/lcdump.rs).
    fn dump_state(&self, il: usize, pos: usize) -> Res<()> {
        use crate::lcdump::{put_hashes, put_mem_hashes};
        self.gpu.sync()?;
        match &self.layers[il].mix {
            Mix::Delta { history, state, .. } => {
                put_mem_hashes("dstate", pos, il, state.ptr, state.bytes, state.bytes)?;
                put_mem_hashes("dhist", pos, il, history.ptr, history.bytes, history.bytes)?;
            }
            Mix::Attention { keys, values, host, qsa, .. } => {
                let ring = pos.min(self.window);
                put_mem_hashes("keys", pos, il, keys.ptr, ring * 1024, 1024 * 1024)?;
                put_mem_hashes("values", pos, il, values.ptr, ring * 1024, 1024 * 1024)?;
                if let Some(h) = host {
                    // SAFETY: page-locked host rows written by the GPU, which has finished (synced above).
                    let k = unsafe { std::slice::from_raw_parts(h._keys.as_ptr(), pos * 2 * KV_ROW) };
                    let v = unsafe { std::slice::from_raw_parts(h._values.as_ptr(), pos * 2 * KV_ROW) };
                    put_hashes("hostk", pos, il, k, 1024 * 2 * KV_ROW);
                    put_hashes("hostv", pos, il, v, 1024 * 2 * KV_ROW);
                }
                if let Some(x) = qsa {
                    put_mem_hashes("pooled", pos, il, x.pooled.ptr, pos / QSA_POOL * x.pooled.bytes / (self.context / QSA_POOL), 256 * x.pooled.bytes / (self.context / QSA_POOL))?;
                    put_mem_hashes("qring", pos, il, x.ring.ptr, x.ring.bytes, x.ring.bytes)?;
                }
            }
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

    pub(crate) fn argmax(&self, ptr: u64, ids: &mut [u32]) -> Res<()> {
        assert!((1..=4).contains(&ids.len()));
        let n = ids.len() as u32;
        self.select(ptr, n, self.vocab)?;
        self.s.selected.read(ids)
    }

    /// The argmax of the first `cols` logits of one row (a draft over the first, most common, words).
    pub(crate) fn argmax_first(&self, ptr: u64, cols: usize) -> Res<u32> {
        self.select(ptr, 1, cols.min(self.vocab))?;
        let mut id = [0u32];
        self.s.selected.read(&mut id)?;
        Ok(id[0])
    }

    /// argmax_first and top_prob with a single wait: both kernels queued, then both results read.
    pub(crate) fn argmax_prob_first(&self, ptr: u64, cols: usize) -> Res<(u32, f32)> {
        let cols = cols.min(self.vocab);
        self.select(ptr, 1, cols)?;
        let out = self.s.candidates.ptr + 8;
        self.k["select_top_prob"].launch(1, 1024, &[Arg::Ptr(ptr), Arg::Ptr(self.s.selected.ptr), Arg::I32(cols as i32), Arg::Ptr(out)])?;
        let mut p = [0f32];
        Mem::view(out, 4).read(&mut p)?;
        let mut id = [0u32];
        self.s.selected.read(&mut id)?;
        Ok((id[0], p[0]))
    }

    /// Queues the argmax of `n` rows of `cols` logits into `selected` (and resets the candidates' count).
    fn select(&self, ptr: u64, n: u32, cols: usize) -> Res<()> {
        self.k["select_tiles"].launch_2d(256, n, 256, &[
            Arg::Ptr(ptr), Arg::Ptr(self.s.winners.ptr), Arg::I32(cols as i32), Arg::Ptr(self.s.candidates.ptr)])?;
        self.k["select_ids"].launch_2d(1, n, 256, &[
            Arg::Ptr(self.s.winners.ptr), Arg::Ptr(self.s.selected.ptr), Arg::I32(256)])
    }

    /// Feeds one token and samples the next from a short list built on the GPU: the best token and every logit
    /// within `Sampler::range` of it, instead of copying all the logits to the host. The pick is exactly what
    /// `step` + `Sampler::pick` give; past CANDIDATES tokens the whole logits are read as before.
    pub fn sample_step(&mut self, token: u32, sampler: &mut crate::run::Sampler, o: &crate::run::Options, logits: &mut [f32]) -> Res<u32> {
        self.embed(token)?;
        for il in 0..LAYERS { self.layer(il, true)?; }
        self.mark("other")?;
        self.mix(&self.head)?;
        self.output.mul(self.s.mixed.ptr, self.s.logits.ptr)?;
        let picked = self.sample_from_head(sampler, o, logits)?;
        self.mark("output head")?;
        self.after_token()?;
        Ok(picked)
    }

    fn sample_from_head(&mut self, sampler: &mut crate::run::Sampler, o: &crate::run::Options, logits: &mut [f32]) -> Res<u32> {
        if o.temperature <= 0.0 {
            let mut id = [0];
            self.argmax(self.s.logits.ptr, &mut id)?;
            return Ok(id[0]);
        }
        self.select(self.s.logits.ptr, 1, self.vocab)?;
        self.k["select_candidates"].launch(64, 256, &[Arg::Ptr(self.s.logits.ptr), Arg::Ptr(self.s.selected.ptr),
            Arg::F32(crate::run::Sampler::range(o)), Arg::Ptr(self.s.candidates.ptr), Arg::Ptr(self.s.candidates.ptr + 8),
            Arg::I32(self.vocab as i32), Arg::I32(CANDIDATES as i32)])?;
        // two small reads: the count with the best id beside it, then just the list
        let mut head = [0u32; 2];
        self.s.candidates.read_at(0, &mut head)?;
        let (count, best) = (head[0] as usize, head[1] as usize);
        if count > CANDIDATES {
            self.s.logits.read(logits)?;
            return Ok(sampler.pick(logits, o));
        }
        let buf = sampler.candidates_buf();
        buf.clear();
        let mut raw = [[0u32; 2]; CANDIDATES];
        self.s.candidates.read_at(8, &mut raw[..count])?;
        buf.extend(raw[..count].iter().map(|r| (r[0] as usize, f32::from_bits(r[1]))));
        Ok(sampler.pick_candidates(best, o))
    }

    pub fn greedy_step(&mut self, token: u32) -> Res<u32> {
        self.embed(token)?;
        for il in 0..LAYERS { self.layer(il, true)?; }
        self.mix(&self.head)?;
        self.output.mul(self.s.mixed.ptr, self.s.logits.ptr)?;
        let mut id = [0];
        self.argmax(self.s.logits.ptr, &mut id)?;
        self.after_token()?;
        Ok(id[0])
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
            Some(out) => self.logits(out)?,
            None => self.gpu.sync()?,
        }
        self.after_token()
    }
}

#[cfg(test)]
mod tests {
    use super::PleHash;

    /// n-gram hash rows as the reference (llama.cpp qwen4exp) computes them: each longer gram XORs one more
    /// multiplier, heads of a gram share its mixed value, and EOS or a missing predecessor resets the window.
    fn hash(ngram: usize, per: usize) -> PleHash {
        let sizes: Vec<u64> = (0..(ngram - 1) * per).map(|h| 1_000_003 + 7 * h as u64).collect();
        let offsets: Vec<u64> = (0..(ngram - 1) * per).map(|h| 5_000_000 + 11 * h as u64).collect();
        PleHash { multipliers: (0..ngram).map(|j| 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(j as u64 + 1)).collect(), sizes, offsets,
            ngram, heads_per_gram: per, eos: 248_044 }
    }

    #[test]
    fn ple_rows_follow_the_reference_hash() {
        let h = hash(3, 8);
        let mixed = |window: &[u64]| window.iter().enumerate().fold(0u64, |m, (j, t)| m ^ t.wrapping_mul(h.multipliers[j]));
        let expect = |window: &[u64]| -> Vec<usize> {
            let mut out = Vec::new();
            for gram in 2..=3 {
                let m = mixed(&window[..gram]);
                for g in 0..8 {
                    let i = (gram - 2) * 8 + g;
                    out.push((m % h.sizes[i] + h.offsets[i]) as usize);
                }
            }
            out
        };
        let eos = 248_044u64;
        assert_eq!(h.rows(&[42]), expect(&[42, eos, eos]));
        assert_eq!(h.rows(&[7, 42]), expect(&[42, 7, eos]));
        assert_eq!(h.rows(&[9, 7, 42]), expect(&[42, 7, 9]));
        assert_eq!(h.rows(&[9, 7, 42, 100]), expect(&[100, 42, 7]));
        // an EOS two back cuts the 3-gram but the 2-gram still sees the EOS as predecessor
        assert_eq!(h.rows(&[9, 248_044, 42]), expect(&[42, eos, eos]));
        // an EOS just before the token is only a predecessor value
        assert_eq!(h.rows(&[9, 248_044]), expect(&[248_044, 9, eos]));
        // the token itself being EOS still looks back
        assert_eq!(h.rows(&[9, 7, 248_044]), expect(&[248_044, 7, 9]));
        // every row lies in its head range
        for (i, &r) in h.rows(&[9, 7, 42]).iter().enumerate() {
            assert!(r as u64 >= h.offsets[i] && (r as u64) < h.offsets[i] + h.sizes[i]);
        }
    }
}
