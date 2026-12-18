mod auto;
mod blas;
mod cache;
mod commands;
mod cpu;
mod cpu_experts;
mod cuda;
mod dense;
mod engine;
mod expert;
mod flags;
mod saved;
mod gguf;
mod lcdump;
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
    auto::apply_defaults();
    commands::run(std::env::args().skip(1).collect())
}
