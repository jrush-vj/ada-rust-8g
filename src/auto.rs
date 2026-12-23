//! Best settings without configuration: the measured defaults, and a report of what this machine has.
//!
//! The engine sizes itself at load: the expert cache takes the VRAM that is free, experts are pinned in RAM by usage
//! up to what is available, and the CPU expert workers use the cores that are present. This module only supplies
//! the defaults those paths start from and tells the user what was found.

use std::ffi::OsStr;
use std::process::Command;

/// Settings for the opt-in deterministic test mode: plain GPU-only decode. It is intentionally not a default.
const DETERMINISTIC: &[(&str, &str)] = &[
    ("ADA_DECODE_SCHED", "0"),
    ("ADA_CPU_EXPERTS", "0"),
    ("ADA_MTP", "0"),
    ("ADA_HYBRID", "0"),
];

fn deterministic_flag(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

/// The settings every published measurement used. An ADA_* variable set in the environment wins.
const DEFAULTS: &[(&str, &str)] = &[
    ("ADA_NATIVE_EXPERTS", "1"), // IQ4_XS and K-quant experts in their own block format
    ("ADA_MTP", "1"),            // speculative decoding with the model's own draft layer (when the file has one)
    ("ADA_DIRECT_PIN", "1"),     // pin experts in RAM by usage, read with direct I/O
    ("ADA_GPU_GREEDY", "1"),     // greedy picks on the GPU
    ("ADA_COMPACT_HEAD", "1"),   // output head in its compact Q6_K form
    ("ADA_COMBINE_RMS", "1"),    // fused mixer combine + norm
    ("ADA_DIRECT_CONV", "1"),    // direct convolution history
    ("ADA_REUSE_HALF", "1"),     // FP16 prompt buffers reused across layers
];

/// Fills in the defaults. Call first thing in main, before any thread starts or any setting is read.
pub fn apply_defaults() {
    // P64: opt-in reproducible plain baseline. Overrides only in this explicit test mode; defaults stay unchanged.
    if deterministic_flag(std::env::var_os("ADA_DETERMINISTIC").as_deref()) {
        for (k, v) in DETERMINISTIC {
            std::env::set_var(k, v);
        }
        eprintln!("deterministic test mode: GPU-only plain decode (MTP and CPU expert offload disabled)");
    }
    // DFlash reads each layer input before the mixer. A deferred residual would be stale.
    if std::env::var_os("ADA_EXPERIMENTAL_DFLASH").is_some() && std::env::var_os("ADA_COMBINE_RMS").is_none() {
        std::env::set_var("ADA_COMBINE_RMS","0");
    }
    for (k, v) in DEFAULTS {
        if std::env::var_os(k).is_none() {
            std::env::set_var(k, v);
        }
    }
}

fn meminfo(key: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with(key))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb << 10)
}

fn cpu() -> (String, usize, bool) {
    let text = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let name = text.lines().find(|l| l.starts_with("model name")).and_then(|l| l.split(':').nth(1)).unwrap_or("?").trim().to_string();
    let avx2 = text.lines().find(|l| l.starts_with("flags")).is_some_and(|l| l.split_whitespace().any(|f| f == "avx2"));
    (name, std::thread::available_parallelism().map_or(1, |n| n.get()), avx2)
}

fn gpu() -> Option<(String, u64, String)> {
    let out = Command::new("nvidia-smi").args(["--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"]).output().ok()?;
    let line = String::from_utf8_lossy(&out.stdout).lines().next()?.to_string();
    let mut parts = line.split(',').map(str::trim);
    Some((parts.next()?.to_string(), parts.next()?.parse::<u64>().ok()? << 20, parts.next()?.to_string()))
}

/// The routed experts' bytes in the model (what wants to stay in RAM).
fn expert_bytes(model: &crate::gguf::Model) -> u64 {
    model.tensors.values().filter(|t| t.name.contains("_exps.")).map(|t| t.bytes as u64).sum()
}

/// One block of lines on stderr: the hardware found, what the engine will do with it, and hints.
pub fn report(model: &crate::gguf::Model, context: usize) {
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let (cpu_name, threads, avx2) = cpu();
    eprintln!("ada-rust-8g: hardware");
    match gpu() {
        Some((name, vram, cap)) => eprintln!("  GPU   {name}, {:.1} GiB VRAM, compute {cap}", gib(vram)),
        None => eprintln!("  GPU   (nvidia-smi not found)"),
    }
    eprintln!("  CPU   {cpu_name}, {threads} threads, AVX2 {}", if avx2 { "yes" } else { "NO (CPU experts need AVX2)" });
    let (total, avail) = (meminfo("MemTotal:").unwrap_or(0), meminfo("MemAvailable:").unwrap_or(0));
    eprintln!("  RAM   {:.1} GiB total, {:.1} GiB available", gib(total), gib(avail));
    let experts = expert_bytes(model);
    let fit = if avail > experts + (3 << 30) { "all of them fit in RAM" } else { "not all fit in RAM: the rest stream from disk (slower)" };
    eprintln!("  model {:.1} GiB of experts: {fit}", gib(experts));
    let settings: Vec<String> = DEFAULTS.iter().filter_map(|(k, _)| crate::flags::var(k).map(|v| format!("{}={v}", &k[4..]))).collect();
    eprintln!("  settings {} · context {context}", settings.join(" "));
    if context <= 32768 {
        eprintln!("  (for long prompts: ADA_CONTEXT=131072 or 262144; above 32K tiered MTP is selected automatically when eligible)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_flag_is_explicit() {
        assert!(deterministic_flag(Some(OsStr::new("1"))));
        assert!(!deterministic_flag(Some(OsStr::new("0"))));
        assert!(!deterministic_flag(Some(OsStr::new("true"))));
        assert!(!deterministic_flag(None));
    }
}
