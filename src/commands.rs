//! The command line: every claim in the README can be re-run from here.

use crate::cuda::{Gpu, Res};
use crate::gguf::{Model, Tensor};
#[cfg(feature = "ggml-check")]
use crate::quant::{self, Kind};
use crate::{expert, loader, moe, probe, run, tokenizer::Tokenizer};
use std::collections::BTreeMap;
use std::io::Read;
use std::time::Instant;

const USAGE: &str = "ada run MODEL \"prompt\" [-n N] [--temp T] [--raw] [--ple FILE]   generate text
ada tui MODEL                interactive server manager\nada tune MODEL               compare local inference profiles (--help for options)\nada serve MODEL [ADDRESS] [--ple FILE]   OpenAI-compatible server (default 127.0.0.1:8096)\n--ple FILE (or ADA_PLE=FILE) pairs a model published without its per-layer embedding table with the standalone\nPLE GGUF (Qwen4-35B-A3B-PLE-Q8_0.gguf); a model that already carries the table rejects it. Applies to every command.\nada check-replay MODEL       force MTP rejections around the KV ring boundary\nada check-prefill MODEL TEXT  block prompt processing against one token at a time\nada verify-model MODEL DIR     every layer against llama.cpp (captured from llama.cpp)
ada doctor MODEL.gguf           the hardware found and the settings ada will use
ada inspect-draft DRAFT.gguf    check Qwen4 DFlash 2 tensor shapes and memory requirements
ada inspect MODEL.gguf          what is in a model (give the first file of a split one)
ada check-quant MODEL.gguf     decode every tensor and compare with ggml, bit for bit
ada load MODEL.gguf            time loading the weights from disk into GPU memory
ada tokenize MODEL.gguf        read text on stdin, print token ids
ada probe [FILE]               hardware limits (FILE is read for the disk test)
ada verify[-packed] MODEL      check the expert kernels against ggml, layer by layer
ada verify-moe MODEL DIR       run the whole MoE block on inputs captured from llama.cpp (captured from llama.cpp)
ada profile MODEL              time single expert kernels
ada bench[-packed] MODEL       time the expert part of one decoded token";

/// The positional arguments after the command and model, skipping `--ple FILE`.
fn positionals(args: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut i = 2;
    while i < args.len() {
        if args[i] == "--ple" {
            i += 2;
            continue;
        }
        out.push(args[i].as_str());
        i += 1;
    }
    out
}

#[cfg(feature = "ggml-check")]
extern "C" {
    fn ggml_quantize_init(kind: u32);
    fn ggml_get_type_traits(kind: u32) -> *const Traits;
}

/// The start of ggml's `struct ggml_type_traits`.
#[cfg(feature = "ggml-check")]
#[repr(C)]
struct Traits {
    name: *const u8,
    block_size: i64,
    block_size_interleave: i64,
    type_size: usize,
    is_quantized: bool,
    to_float: Option<unsafe extern "C" fn(*const u8, *mut f32, i64)>,
}

fn inspect(path: &str) -> Res<()> {
    let start = Instant::now();
    let m = Model::open(path)?;
    let opened = start.elapsed();
    println!("{} file(s), {} tensors, {} metadata keys, opened in {:.1} ms", m.paths.len(), m.tensors.len(), m.meta.len(), opened.as_secs_f64() * 1e3);
    let arch = m.str("general.architecture").unwrap_or("?");
    println!("architecture {arch}, name {}", m.str("general.name").unwrap_or("?"));
    for key in ["block_count", "context_length", "embedding_length", "attention.head_count", "expert_count", "expert_used_count"] {
        if let Ok(v) = m.int(&format!("{arch}.{key}")) {
            println!("  {key:22} {v}");
        }
    }
    let mut by_kind: BTreeMap<String, (usize, usize, usize)> = BTreeMap::new();
    for t in m.tensors.values() {
        let e = by_kind.entry(format!("{:?}", t.kind)).or_default();
        *e = (e.0 + 1, e.1 + t.elements(), e.2 + t.bytes);
    }
    for (kind, (count, elements, bytes)) in &by_kind {
        println!("  {kind:8} {count:4} tensors {:8.2} GB {:6.2} bits/weight", *bytes as f64 / 1e9, *bytes as f64 * 8.0 / *elements as f64);
    }
    println!("  total {:.2} GB", by_kind.values().map(|v| v.2).sum::<usize>() as f64 / 1e9);
    Ok(())
}

#[cfg(not(feature = "ggml-check"))]
fn check_quant(_: &str) -> Res<()> {
    Err("check-quant compares with ggml: build with --features ggml-check (needs GGML_LIB, the directory of libggml-base)".into())
}

/// Compares this engine's decoders with ggml's on real tensor data (at most `LIMIT` values of each tensor).
#[cfg(feature = "ggml-check")]
fn check_quant(path: &str) -> Res<()> {
    const LIMIT: usize = 4 << 20;
    let m = Model::open(path)?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let mut seen: BTreeMap<String, (usize, usize, usize, f64, f64)> = BTreeMap::new();
    for name in &m.order {
        let t: &Tensor = &m.tensors[name];
        let (per_block, bytes) = t.kind.block();
        let blocks = (t.elements() / per_block).min(LIMIT / per_block).max(1);
        // The middle of the tensor: rows near the start are not always representative.
        let from = (t.elements() / per_block - blocks) / 2;
        let data = &m.data(t)[from * bytes..(from + blocks) * bytes];
        let n = blocks * per_block;
        let (mut ours, mut theirs) = (vec![0f32; n], vec![0f32; n]);
        let start = Instant::now();
        quant::decode_parallel(t.kind, data, &mut ours, threads);
        let mine = start.elapsed().as_secs_f64();
        let start = Instant::now();
        if t.kind == Kind::F32 {
            quant::decode(Kind::F32, data, &mut theirs);
        } else {
            // SAFETY: ggml's table entry for a type id from the file; data holds the blocks for n values.
            unsafe {
                ggml_quantize_init(t.kind.id());
                let f = (*ggml_get_type_traits(t.kind.id())).to_float.ok_or("ggml has no decoder")?;
                f(data.as_ptr(), theirs.as_mut_ptr(), n as i64);
            }
        }
        let reference = start.elapsed().as_secs_f64();
        let differ = ours.iter().zip(&theirs).filter(|(a, b)| a.to_bits() != b.to_bits() && **a != **b).count();
        let e = seen.entry(format!("{:?}", t.kind)).or_default();
        *e = (e.0 + 1, e.1 + n, e.2 + differ, e.3 + mine, e.4 + reference);
    }
    let mut bad = 0;
    for (kind, (tensors, values, differ, mine, reference)) in &seen {
        bad += differ;
        println!(
            "  {kind:8} {tensors:4} tensors {:7.1} M values  {} differ   ada {:6.2} G/s ({threads} threads)  ggml {:5.2} G/s (1 thread)",
            *values as f64 / 1e6,
            differ,
            *values as f64 / mine / 1e9,
            *values as f64 / reference / 1e9
        );
    }
    if bad > 0 {
        return Err(format!("{bad} values differ from ggml").into());
    }
    println!("all values identical to ggml");
    Ok(())
}

fn load(path: &str) -> Res<()> {
    let gpu = Gpu::new()?;
    let m = Model::open(path)?;
    // As much of the model, in file order, as fits comfortably in VRAM.
    let mut tensors = Vec::new();
    let mut total = 0;
    for name in &m.order {
        let t = &m.tensors[name];
        if total + t.bytes <= 5 << 30 {
            total += t.bytes;
            tensors.push(t);
        }
    }
    println!("{} tensors, {:.2} GB, page cache dropped before each run", tensors.len(), total as f64 / 1e9);
    let report = |label: &str, seconds: f64| println!("  {label:34} {:6.2} s  {:5.2} GB/s", seconds, total as f64 / seconds / 1e9);
    {
        loader::forget(&m)?;
        let fresh = Model::open(path)?;
        let t: Vec<&Tensor> = tensors.iter().map(|t| &fresh.tensors[&t.name]).collect();
        let start = Instant::now();
        let mem = loader::to_gpu_mapped(&fresh, &t)?;
        gpu.sync()?;
        report("memory map, one thread", start.elapsed().as_secs_f64());
        drop(mem);
    }
    for threads in [1, 4, 8, 12] {
        loader::forget(&m)?;
        let start = Instant::now();
        let loaded = loader::to_gpu(&gpu, &m, &tensors, threads)?;
        gpu.sync()?;
        report(&format!("direct reads, {threads} thread(s)"), start.elapsed().as_secs_f64());
        // The bytes in VRAM must be the bytes in the file.
        if threads == 8 {
            for (t, &at) in tensors.iter().zip(&loaded.offsets).step_by(37) {
                let mut back = vec![0u8; t.bytes];
                loaded.mem.read_at(at, &mut back)?;
                if back != m.data(t) {
                    return Err(format!("{}: VRAM differs from the file", t.name).into());
                }
            }
            println!("    contents checked against the file");
        }
    }
    Ok(())
}

fn tokenize(path: &str) -> Res<()> {
    let start = Instant::now();
    let t = Tokenizer::load(&Model::open(path)?)?;
    let loaded = start.elapsed().as_secs_f64();
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text)?;
    let start = Instant::now();
    let ids = t.encode(&text)?;
    let seconds = start.elapsed().as_secs_f64();
    println!("[{}]", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(", "));
    let back = t.decode(&ids);
    eprintln!(
        "vocabulary loaded in {:.0} ms; {} tokens in {:.1} ms ({:.0} k tokens/s); decodes back {}",
        loaded * 1e3,
        ids.len(),
        seconds * 1e3,
        ids.len() as f64 / seconds / 1e3,
        if back == text.as_bytes() { "exactly" } else { "DIFFERENTLY" }
    );
    Ok(())
}

pub fn run(args: Vec<String>) -> Res<()> {
    let Some(command) = args.first().map(String::as_str) else {
        println!("{USAGE}");
        return Ok(());
    };
    let path = args.get(1).map(String::as_str);
    let need = || path.ok_or("give a model file");
    match command {
        "run" => {
            let flag = |name: &str, default: f32| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok()).unwrap_or(default);
            let o = run::Options { max_tokens: flag("-n", 200.0) as usize, temperature: flag("--temp", 0.0), top_p: flag("--top-p", 0.95), mtp: true };
            let pictures: Vec<String> = args.windows(2).filter(|w| w[0] == "--image").map(|w| w[1].clone()).collect();
            let prompt = positionals(&args).into_iter().next().ok_or("give a prompt")?;
            run::run_prompt(need()?, prompt, &o, args.iter().any(|a| a == "--raw"), &pictures)
        }
        "serve" => {
            let gpu = Gpu::new()?;
            let model = Model::open(need()?)?;
            crate::auto::report(&model, run::context());
            let tokenizer = Tokenizer::load(&model)?;
            let mut engine = crate::engine::Engine::load(&gpu, &model, run::context(), run::cache_bytes())?;
            // the system-prompt state an earlier run saved, if it still fits this model, binary and settings
            engine.load_snapshot();
            // P77: opt-in, explicitly isolated single-user persisted prefix; no disk cache unless ADA_PREFIX_FILE is set
            engine.load_persisted_prefix();
            // the first request's one-time costs, paid before the server answers (ADA_NO_WARMUP=1 skips)
            // P9/P10 measured the mixed IQ4_XS/Q4_K model with a host KV tier and no drafter.
            // Keep short-context, tiered MTP and other formats opt-in.
            let isolate = crate::flags::var("ADA_WARMUP_ISOLATE");
            let policy_only = isolate == Some("policy");
            let automatic = engine.context > engine.window && engine.mtp.is_none()
                && engine.layers.iter().all(|l| {
                    use crate::quant::Kind;
                    l.experts[0].kind == Kind::Iq4Xs && l.experts[1].kind == Kind::Iq4Xs
                        && l.experts[2].kind == Kind::Q4K
                });
            let preserve = !crate::flags::has("ADA_NO_WARMUP")
                && (isolate == Some("1") || policy_only || (isolate.is_none() && automatic));
            let startup = preserve.then(|| engine.cache.startup_cache());
            if let Err(e) = run::warm_up(&mut engine, &tokenizer) {
                if preserve { return Err(e); }
                eprintln!("warm-up failed: {e}");
            }
            if let Some(saved) = startup {
                let start = std::time::Instant::now();
                engine.kv_need(run::context())?;
                if policy_only {
                    engine.cache.restore_policy(&gpu, saved)?;
                    eprintln!("warm-up eviction policy restored, resident experts unchanged");
                } else {
                    let layers = &engine.layers;
                    let n = engine.cache.restore_startup(&gpu, &model, saved, |l, m| &layers[l].experts[m])?;
                    eprintln!("warm-up isolated, restored {n} expert matrices in {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
                }
            }
            // ADA_MAIN_CPU=4,6 or 4-7: the serving thread (it routes every layer of every token) on those CPUs. Set after
            // loading, so the worker pools made during loading keep every CPU; threads started later inherit this set.
            if let Some(list) = crate::flags::var("ADA_MAIN_CPU") {
                pin_main(list);
            }
            // pictures when ADA_MMPROJ names the mmproj file
            let vision = match crate::vision::Vision::path() {
                Some(p) => Some(crate::vision::Vision::open(&p)?),
                None => None,
            };
            crate::server::serve(&mut engine, vision.as_ref(), &tokenizer, positionals(&args).first().copied().unwrap_or("127.0.0.1:8096"))
        }
        "check-stage45" => crate::weights::check_stage45(need()?),
        "check-compact" => crate::weights::check_compact(need()?),
        "check-compact-dense" => crate::weights::check_compact_dense(need()?),
        "check-dp4a" => crate::weights::check_dp4a(need()?),
        "check-head" => crate::head_check::run(need()?, args.get(2).ok_or("give the capture directory")?),
        "mv-bench" => run::mv_bench(need()?),
        "check-llama" => run::check_llama(need()?, args.get(2).ok_or("give the capture directory")?),
        "cpu-bench" => run::cpu_bench(need()?),
        "cpu-experts" => crate::cpu_experts::bench(need()?),
        "pass-cost" => run::pass_cost(need()?),
        "check-cost" => run::check_cost(need()?),
        "check-scores" => run::check_scores(need()?, args.get(2).ok_or("give the reference directory")?, args.get(3).ok_or("give a new baseline file or an existing file to compare")?),
        "check-replay" => run::check_replay(need()?),
        "check-prefill" => run::check_prefill(need()?, args.get(2).ok_or("give a prompt")?),
        "verify-model" => run::verify(need()?, args.get(2).ok_or("give the capture directory")?),
        "inspect-draft" => crate::dflash::inspect(need()?),
        "inspect" => inspect(need()?),
        "doctor" => {
            crate::auto::report(&Model::open(need()?)?, run::context());
            Ok(())
        }
        "check-quant" => check_quant(need()?),
        "load" => load(need()?),
        "tokenize" => tokenize(need()?),
        "probe" => probe::run(&Gpu::new()?, path),
        "check-qsa" => crate::qsa_check::run(),
        "verify" | "verify-packed" => {
            let failed = expert::verify(&Gpu::new()?, &Model::open(need()?)?, 40, command.ends_with("packed"))?;
            if failed > 0 {
                return Err(format!("{failed} layers differ from the reference").into());
            }
            Ok(())
        }
        "verify-moe" => moe::verify(&Gpu::new()?, &Model::open(need()?)?, args.get(2).ok_or("give the capture directory")?),
        "profile" => {
            let (gpu, model) = (Gpu::new()?, Model::open(need()?)?);
            for packed in [false, true] {
                println!("{} layout:", if packed { "packed" } else { "ggml" });
                expert::profile(&gpu, &model, std::env::var("ADA_PROFILE_LAYER").ok().and_then(|v| v.parse().ok()).unwrap_or(7), packed)?;
            }
            Ok(())
        }
        "bench" | "bench-packed" => expert::bench(&Gpu::new()?, &Model::open(need()?)?, 40, 100, command.ends_with("packed")),
        _ => {
            println!("{USAGE}");
            Ok(())
        }
    }
}

/// Pins the calling thread to the CPUs in `list` ("4,6", "0-11" or a mix).
fn pin_main(list: &str) {
    let mut cpus = Vec::new();
    for part in list.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    cpus.extend(a..=b);
                }
            }
            None => cpus.extend(part.parse::<usize>().ok()),
        }
    }
    // SAFETY: CPU_SET on a zeroed set, applied to the calling thread.
    let ok = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in &cpus {
            libc::CPU_SET(c, &mut set);
        }
        !cpus.is_empty() && libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) == 0
    };
    eprintln!("serving thread on CPUs {cpus:?}{}", if ok { "" } else { " (could not set)" });
}
