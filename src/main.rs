mod auto;
mod blas;
mod cache;
mod commands;
mod cpu;
mod cpu_experts;
mod cuda;
mod dense;
mod dflash;
mod engine;
mod expert;
mod flags;
mod saved;
mod gguf;
mod lcdump;
#[cfg(test)]
mod kv_codec;
mod head_check;
mod loader;
mod moe;
mod pack;
mod ple_io;
mod prefill;
mod probe;
mod profile;
mod qsa_check;
mod quant;
mod run;
mod select;
mod server;
mod spec;
mod tokenizer;
mod vision;
mod weights;

fn main() -> cuda::Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("tui" | "tune")) {
        use std::os::unix::process::CommandExt;
        let err = std::process::Command::new("python3")
            .args(["-I", "-c", include_str!("terminal.py")])
            .arg(std::env::current_exe()?).args(&args).exec();
        return Err(format!("cannot launch python3 for terminal tools: {err}").into());
    }
    auto::apply_defaults();
    // --ple FILE (explicit, wins) or ADA_PLE=FILE: the standalone table for a model published without one.
    if let Some(i) = args.iter().position(|a| a == "--ple") {
        match args.get(i + 1) {
            Some(p) if !p.is_empty() && !p.starts_with("--") => gguf::request_ple(Some(p.into())),
            _ => return Err("give the per-layer embedding table file after --ple".into()),
        }
    } else if let Some(p) = flags::var("ADA_PLE") {
        gguf::request_ple(Some(p.into()));
    }
    commands::run(args)
}
