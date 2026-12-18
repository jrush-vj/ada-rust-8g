//! Qwen4 (qwen4exp), one token at a time: per-layer embeddings, hyper-connections, gated DeltaNet and attention
//! layers, and the mixture of experts. The structure follows llama.cpp's qwen4exp graph.

use crate::cache::{Cache, WORDS_BYTES};
use crate::prefill::Batch;
use crate::cuda::{Arg, Gpu, Kernel, Mem, Pinned, Res, Ring};
use crate::gguf::{Model, Tensor};
use crate::quant::{self, Kind};
use crate::weights::Matrix;
use std::collections::HashMap;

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

/// Bytes per (position, key head) in the host tier: 256 int8 and 8 FP16 scales.
pub(crate) const KV_ROW: usize = 272;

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
    ple_next: std::sync::Mutex<Option<(usize, std::sync::mpsc::Receiver<Vec<f32>>)>>,
    /// The state after a system prompt, kept to start later conversations that begin with it.
    pub saved: Option<Snapshot>,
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
    pub(crate) ple_ahead: std::sync::Mutex<Option<(usize, usize, std::sync::mpsc::Receiver<Vec<f32>>)>>,
    pub(crate) ple_pinned: Option<Pinned>,
    pub(crate) embd_pinned: Option<Pinned>,
    /// MTP drafting (ADA_MTP=1), and while one of its checks runs: where the DeltaNet states after its first token go,
    /// and that prompt blocks keep both hidden states instead of filling the draft layer's cache.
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
///   cache during a 120K prompt, reclaimed as it goes), or the row cache of ADA_PLE_IO=direct.
/// Experts are read from the file with direct I/O, so their page cache needs no room. Until 2026-12-17 this was a flat
/// 5 GB, which left ~4.3 GiB unused during a 120K prompt and 1.7 GB of experts in the file (read again from the SSD by
/// every prompt block: ~36 GiB per 120K prompt).
fn pin_reserve() -> usize {
    if let Some(mb) = crate::flags::var("ADA_PIN_RESERVE_MB").and_then(|v| v.parse::<usize>().ok()) {
        return mb << 20;
    }
    let block = crate::prefill::block_size() * D * 4;
    let prompt = 4 * block + (256 << 20) + (256 << 20);
    let ple = if crate::flags::var("ADA_PLE_IO") == Some("direct") {
        crate::flags::var("ADA_PLE_CACHE_MB").and_then(|v| v.parse::<usize>().ok()).unwrap_or(256) << 20
    } else { 1 << 30 };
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

const SNAPSHOT_MAGIC: &[u8; 8] = b"ADASNAP\0";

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
    "select_tiles", "select_ids", "select_candidates", "select_top_prob",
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
    "conv4_in", "delta_fused", "rms_gate", "combine_moe", "combine_moe_parts",
    "dequant", "hc_lo_b", "hc_mixed_b", "hc_combine_b", "hc_combine_rms", "add_gated_b", "gate_mul_b", "copy_rows", "delta_gates_b", "conv_b", "conv_strided", "conv_save", "l2norm_b", "delta_step_b", "rope_b", "attn_softmax_b",
    "rms_w", "l2norm", "hc_lo", "hc_mixed", "hc_combine", "add_gated", "gate_mul", "conv4", "delta_gates", "delta_step",
    "rope", "attn_scores", "attn_softmax", "attn_apply", "copy_f32", "split_gate", "ple_gate", "add2", "sum8",
];

impl<'g> Engine<'g> {
    pub fn load(gpu: &'g Gpu, model: &'g Model, context: usize, expert_cache: usize) -> Res<Engine<'g>> {
        let arch = model.str("general.architecture")?;
        if arch != "qwen4exp" {
            return Err(format!("this engine runs qwen4exp models, not {arch}").into());
        }
        let native = native_expert(model.tensor("blk.0.ffn_gate_exps.weight")?.kind);
        if native && !crate::flags::is("ADA_NATIVE_EXPERTS", "1") {
            return Err("set ADA_NATIVE_EXPERTS=1 for experimental IQ4_XS and K-quant experts".into());
        }
        let mut largest = 0;
        let window = if model.tensors.contains_key("blk.3.indexer.q_proj.weight") { window_for(context) } else { context };
        if window < context {
            eprintln!("context {context}: the last {window} positions on the GPU in FP16, all of them in 8 bits in page-locked RAM ({:.1} GB)", (context * 2 * KV_ROW * 2 * LAYERS / 4) as f64 / 1e9);
        }
        let matrix = |name: &str| -> Res<Matrix> { Matrix::load(gpu, model, model.tensor(name)?) };
        let mixer = |prefix: &str, down: &str| -> Res<Mixer> {
            Ok(Mixer { norm: vector(model, &format!("{prefix}_norm.weight"))?, down: matrix(&format!("{prefix}_{down}.weight"))?, up: matrix(&format!("{prefix}_up.weight"))? })
        };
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
        let head = mixer("output_hc", "down")?;
        let output = matrix("output.weight")?;
        let vocab = output.rows;
        // the draft layer before the expert cache takes what VRAM is left
        let mtp = if std::env::var_os("ADA_MTP").is_some_and(|v| v != "0") && model.tensors.contains_key(&format!("blk.{LAYERS}.nextn.eh_proj.weight")) {
            if window < context && (!crate::flags::is("ADA_TIERED_MTP", "1") ||
                layers.iter().any(|l| matches!(l.mix, Mix::Attention { qsa: None, .. }))) {
                eprintln!("MTP with a host KV tier requires QSA and ADA_TIERED_MTP=1: off");
                None
            } else {
                let started = std::time::Instant::now();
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
        if copy && window < context && (!crate::flags::is("ADA_TIERED_MTP", "1") ||
            layers.iter().any(|l| matches!(l.mix, Mix::Attention { qsa: None, .. }))) {
            return Err("tiered lookup requires QSA and ADA_TIERED_MTP=1".into());
        }
        let verifier = if copy || mtp.is_some() {
            Some(mtp::Verifier::new(context, window, vocab, mtp.is_some())?)
        } else { None };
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
        if let Ok(t) = model.tensor("per_layer_token_embd.weight") {
            model.advise_random(t);
            let (values, bytes) = t.kind.block();
            ple_io = crate::ple_io::PleReader::open(&model.paths[t.file], t.offset, t.shape[0] / values * bytes).map(std::sync::Arc::new);
        }
        let ple_hash = PleHash {
            multipliers: list("qwen4exp.ple.layer_multipliers")?,
            sizes: list("qwen4exp.ple.head_vocab_sizes")?,
            offsets: list("qwen4exp.ple.head_offsets")?,
            ngram: model.int("qwen4exp.ple.ngram_size")? as usize,
            heads_per_gram: model.int("qwen4exp.ple.heads_per_ngram")? as usize,
            eos: model.int("qwen4exp.ple.eos_token_id")? as u32,
        };
        let blas = crate::blas::Blas::new()?;
        // The expert cache takes what VRAM is left, less a margin, unless a size was asked for.
        let free = gpu.free_memory()?;
        // ADA_VRAM_MARGIN_MIB: the VRAM left out of the cache for what is allocated after it (default 350)
        let margin = crate::flags::var("ADA_VRAM_MARGIN_MIB").and_then(|v| v.parse::<usize>().ok()).unwrap_or(350) << 20;
        let mut cache = Cache::new(gpu, if expert_cache == 0 { free.saturating_sub(margin) } else { expert_cache }, native.then_some(largest))?;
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
        let experts_bytes: usize = layers.iter().flat_map(|l| l.experts.iter().map(|t| t.bytes)).sum();
        // The larger quantizations pin what free RAM allows, less `pin_reserve()`; ADA_PIN_GB fixes it.
        let budget = match crate::flags::var("ADA_PIN_GB").and_then(|v| v.parse::<usize>().ok()) {
            Some(gb) => gb << 30,
            None if native => {
                let (avail, reserve) = (available_ram(), pin_reserve());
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
        let gpu_route = cache.routing_tables().is_some() && layers.iter().all(|l| l.expert_mixed.is_some()) && crate::flags::has("ADA_GPU_ROUTE");
        Ok(Engine { gpu, model, layers, batch: None, blas, head, output, s, ring: Ring::new(1 << 20)?, pinned: Pinned::new(1 << 12)?, pinned_x: Pinned::new(D * 4)?, cpu_pool: cpu_threads().map(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build()).transpose()?, copier: crate::cuda::Stream::side()?, l2_stream: crate::cuda::Stream::side()?, routed: crate::cuda::Event::new()?, landed: crate::cuda::Event::new()?, k, cache, context, window, vocab, tokens: Vec::new(), chosen: [0; 8], gpu_route, guess: None, guess_slots: 0, guess_right: 0, guess_right12: 0, eos, ple_hash, ple_io, ple_next: std::sync::Mutex::new(None), saved: None, prompt_end: 0, before_prompt: None, feeding: Vec::new(), feed_block: crate::prefill::block_size(), ple_ahead: std::sync::Mutex::new(None), ple_pinned: None, embd_pinned: None, mtp, verifier, save_states: std::cell::Cell::new(0), mtp_check: false, check_n: 0, check_rows: 0, last_experts: true, mpos_host: Vec::new(), mpos: Mem::new(context * 3 * 4)?, pos_next: 0, images: Vec::new(), kv_lent_from: window })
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
    pub fn snapshot(&self) -> Res<Snapshot> {
        self.gpu.sync()?;
        let pos = self.tokens.len();
        if pos > self.window {
            return Err("a snapshot holds at most the GPU window of positions".into());
        }
        let parts = self.snapshot_parts(pos);
        // one buffer for all of it, each GPU buffer read straight into its place
        let mut data = vec![0u8; parts.iter().map(|p| p.1).sum()];
        let mut ranges = Vec::with_capacity(parts.len());
        let mut at = 0;
        for (m, n) in parts {
            m.read_at(0, &mut data[at..at + n])?;
            ranges.push((at, n));
            at += n;
        }
        Ok(Snapshot { tokens: self.tokens.clone(), data: std::sync::Arc::new(data), ranges, mpos: self.mpos_host.clone(), pos_next: self.pos_next })
    }

    /// What a snapshot at `pos` positions holds, in order: each GPU buffer and how many of its bytes.
    fn snapshot_parts(&self, pos: usize) -> Vec<(&Mem, usize)> {
        let mut parts: Vec<(&Mem, usize)> = Vec::new();
        for l in &self.layers {
            match &l.mix {
                Mix::Delta { history, state, .. } => {
                    parts.push((history, history.bytes));
                    parts.push((state, state.bytes));
                }
                Mix::Attention { keys, values, qsa, .. } => {
                    parts.push((keys, pos * 512 * 2));
                    parts.push((values, pos * 512 * 2));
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
                parts.push((keys, pos * 1024));
                parts.push((values, pos * 1024));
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
        self.saved = Some(Snapshot { tokens, data: std::sync::Arc::new(l.bytes), ranges, mpos, pos_next: pos_next as i64 as i32 });
        eprintln!("loaded the saved system-prompt state ({n} tokens, {mb} MB) in {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
        true
    }

    /// Puts back the state of a `snapshot`.
    pub fn restore(&mut self, s: &Snapshot) -> Res<()> {
        self.end_prompt();
        self.kv_need(s.tokens.len())?;
        self.forget_far()?;
        let mut parts = s.ranges.iter().map(|&(o, n)| &s.data[o..o + n]);
        let mut next = || parts.next().ok_or("snapshot does not fit this engine");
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
                        let n = s.tokens.len();
                        self.run("kv_ring_to_host", (n * 4).div_ceil(4).max(1), 128, &[Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr), Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::I32(n as i32)])?;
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
                    let n = s.tokens.len();
                    self.run("kv_ring_to_host", n.max(1), 128, &[Arg::Ptr(keys.ptr), Arg::Ptr(values.ptr),
                        Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::I32(n as i32)])?;
                }
            }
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
        let s = &self.s;
        // The layers' mixers (8-bit, 260 x 8192 down with inject rows, 8192 x 256 up) in two fused kernels.
        if let (Some((dq, ds)), Some((uq, us)), true) = (m.down.q8(), m.up.q8(), m.down.rows == 260 && m.down.cols == WIDE && m.up.cols == 256 && fused_mixers()) {
            self.run("mix_down", 4 * 33, 256, &[Arg::Ptr(s.res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(dq), Arg::Ptr(ds), Arg::Ptr(s.xn.ptr), Arg::Ptr(s.lo.ptr), Arg::I32(260), Arg::F32(EPS)])?;
            return self.run("mix_up", 256, 256, &[Arg::Ptr(s.lo.ptr), Arg::Ptr(uq), Arg::Ptr(us), Arg::Ptr(s.xn.ptr), Arg::Ptr(s.mixed.ptr), Arg::Ptr(s.inject.ptr)]);
        }
        // UD-IQ4_XS: an 8-bit down matrix and a Q6_K up matrix, still in two fused kernels.
        if let (Some((dq, ds)), Some((uq, uh, us, compact)), true) = (m.down.q8(), m.up.six(), m.down.rows == 260 && m.down.cols == WIDE && m.up.cols == 256 && fused_mixers()) {
            self.run("mix_down", 4 * 33, 256, &[Arg::Ptr(s.res.ptr), Arg::Ptr(m.norm.ptr), Arg::Ptr(dq), Arg::Ptr(ds), Arg::Ptr(s.xn.ptr), Arg::Ptr(s.lo.ptr), Arg::I32(260), Arg::F32(EPS)])?;
            let up = if compact { "mix_up_compact" } else { "mix_up_six" };
            return self.run(up, 256, 256, &[Arg::Ptr(s.lo.ptr), Arg::Ptr(uq), Arg::Ptr(uh), Arg::Ptr(us), Arg::Ptr(s.xn.ptr), Arg::Ptr(s.mixed.ptr), Arg::Ptr(s.inject.ptr)]);
        }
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
        for stream in 0..HC {
            self.s.res.write(stream * D * 4, &e)?;
        }
        self.tokens.push(token);
        let k = self.tokens.len() - 1;
        self.assign_positions(k, 1)?;
        if let Some(s) = self.image_at(k) {
            // a picture's token fed alone (normally pictures go through prompt blocks)
            let row = s.embd[(k - s.start) * D..][..D].to_vec();
            for stream in 0..HC {
                self.s.res.write(stream * D * 4, &row)?;
            }
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            let rows = self.ple_hash.rows(&self.tokens);
            let (tx, rx) = std::sync::mpsc::channel();
            let job = self.ple_job(rows)?;
            rayon::spawn(move || {
                let _ = tx.send(job());
            });
            *self.ple_next.lock().unwrap() = Some((self.tokens.len(), rx));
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
        let emb = match pending {
            Some((at, rx)) if at == self.tokens.len() => rx.recv().map_err(|_| "per-layer embedding job failed")?,
            _ => self.ple_job(self.ple_hash.rows(&self.tokens))?(),
        };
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

    /// The layer's DeltaNet or attention: mixed -> block.
    /// One token's DeltaNet or attention (`mix`) at position `pos`: mixed -> block.
    fn sequence_mix(&self, mix: &Mix, il: usize, pos: usize) -> Res<()> {
        let s = &self.s;
        let at = |m: &Mem, floats: usize| m.ptr + (floats * 4) as u64;
        match mix {
            Mix::Delta { qkvz, beta_alpha, dt, a, conv, norm, out, history, state } => {
                qkvz.mul(s.mixed.ptr, s.big.ptr)?;
                beta_alpha.mul(s.mixed.ptr, s.c.ptr)?;
                let slot = |back: usize| at(history, ((pos + CONV_RING - back) % CONV_RING) * 8192);
                self.each("conv4_in", 8192, &[Arg::Ptr(slot(3)), Arg::Ptr(slot(2)), Arg::Ptr(slot(1)), Arg::Ptr(s.big.ptr), Arg::Ptr(slot(0)), Arg::Ptr(conv.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(8192)])?;
                // gates, q/k normalisation and the delta rule in one step
                self.run("delta_fused", 512, 256, &[Arg::Ptr(state.ptr), Arg::Ptr(s.big2.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(dt.ptr), Arg::Ptr(a.ptr), Arg::Ptr(s.xn.ptr), Arg::F32(EPS)])?;
                self.run("rms_gate", 32, 128, &[Arg::Ptr(s.xn.ptr), Arg::Ptr(norm.ptr), Arg::Ptr(at(&s.big, 8192)), Arg::Ptr(s.gate.ptr), Arg::I32(128), Arg::I32(128), Arg::F32(EPS)])?;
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
                    &[Arg::Ptr(s.xn.ptr), Arg::I32(512), Arg::Ptr(keys), Arg::Ptr(values), Arg::Ptr(cells), Arg::I32(n as i32), Arg::I32(per as i32), Arg::F32(0.0625), Arg::Ptr(s.attn.ptr)],
                )?;
                self.each("attn_combine", 16 * 256, &[Arg::Ptr(s.attn.ptr), Arg::I32(chunks as i32), Arg::Ptr(s.gate.ptr)])?;
                if let Some(p) = dump {
                    crate::lcdump::put_mem("attn", p, il, s.gate.ptr, 4096 * 4)?;
                }
                self.each("gate_mul", 4096, &[Arg::Ptr(s.gate.ptr), Arg::Ptr(s.big2.ptr), Arg::I32(4096)])?;
                out.mul(s.gate.ptr, s.block.ptr)
            }
        }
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
        let mut list: Vec<&Matrix> = vec![&l.attn_mixer.down, &l.attn_mixer.up];
        match &l.mix {
            Mix::Delta { qkvz, beta_alpha, out, .. } => list.extend([qkvz, beta_alpha, out]),
            Mix::Attention { q, k, v, out, .. } => list.extend([q, k, v, out]),
        }
        list.extend([&l.ffn_mixer.down, &l.ffn_mixer.up, &l.router]);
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
        if self.cpu_pool.is_some() {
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
        let tensors = [&l.experts[0], &l.experts[1], &l.experts[2]];
        // Uncached experts come in beside the main stream, which meanwhile works on the cached ones; then on those.
        // With two or more experts uncached, the CPU takes the one with the smallest weight while PCIe brings the others.
        let mut on_cpu = 0u8;
        if split_misses() && self.cpu_pool.is_some() {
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
            self.cache.get_layer_split(self.gpu, self.model, il, tensors, &ids, on_cpu | skipped)?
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
        // cached, while the cached ones still compute as the others come in. (Not with experts computed on the CPU.)
        let parts = exact_sum() && on_cpu == 0 && !debug_skip_misses();
        // CUDA reductions over two partial sums depend on which matrices
        // happened to be cached. Scatter the gate/up products to router
        // rank instead, and run the ordinary eight-expert down kernel once.
        if ngroups == 2 && on_cpu == 0 && !parts {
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
        let mut cpu_done = on_cpu == 0;
        for (part, &(group, late)) in group_list[..ngroups].iter().enumerate() {
            if late {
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
            let (tables_at, scores_at, out) = (s.tables.ptr + (part * 6 * 64) as u64, s.scores.ptr + (part * 32) as u64, if part == 0 { &s.a } else { &s.a2 });
            self.ring.send(self.gpu, tables_at, &tables)?;
            self.ring.send(self.gpu, scores_at, &weights)?;
            let table = |i: usize| Arg::Ptr(tables_at + (i * 64) as u64);
            // exact: each member's down projection into the row of its router rank (the routes are in rank order)
            let order = (0..count).fold(0i32, |o, i| o | ((members[i] as i32) << (3 * i)));
            let down_parts = |h: u64, u: u64| l.expert_parts.launch(expert_blocks().1, 256, &[table(4), table(5), Arg::Ptr(h), Arg::Ptr(u),
                Arg::Ptr(scores_at), Arg::Ptr(s.parts8.ptr), Arg::I32(512), Arg::I32(D as i32), Arg::I32(count as i32), Arg::I32(order)]);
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
        if !cpu_done {
            self.cpu_expert(il, &ids, &scores, on_cpu)?;
        }
        self.mark("expert maths")?;
        let s = &self.s;
        crate::cuda::add_time(1, landed.elapsed().as_nanos() as u64);
        if parts {
            // the 8 rows added in rank order: the same sum whichever experts were cached
            return self.each("combine_moe_parts", WIDE, &[Arg::Ptr(s.res.ptr), Arg::Ptr(s.parts8.ptr), Arg::Ptr(s.c.ptr), Arg::Ptr(s.d.ptr), Arg::Ptr(s.inject.ptr), Arg::Ptr(s.block.ptr), Arg::I32(i32::from(!skipped))]);
        }
        let second = if ngroups > 1 { s.a2.ptr } else { 0 };
        let third = if on_cpu != 0 { s.a3.ptr } else { 0 };
        // routed + gated shared expert, added into the residual streams (and kept in `block` for verification)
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
        self.run("qsa_scores", nv.div_ceil(8), 256, &[Arg::Ptr(qi), Arg::Ptr(x.pooled.ptr), Arg::Ptr(scores), Arg::I32(nv as i32)])?;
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

    /// The probability the softmax of the first `cols` logits gives its argmax (call right after `argmax_first`).
    pub(crate) fn top_prob(&self, ptr: u64, cols: usize) -> Res<f32> {
        // (the candidates buffer is free between samples: its third word holds the result)
        let out = self.s.candidates.ptr + 8;
        self.k["select_top_prob"].launch(1, 1024, &[Arg::Ptr(ptr), Arg::Ptr(self.s.selected.ptr), Arg::I32(cols.min(self.vocab) as i32), Arg::Ptr(out)])?;
        let mut p = [0f32];
        Mem::view(out, 4).read(&mut p)?;
        Ok(p[0])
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
