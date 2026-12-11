mod commands;
mod cuda;
mod dense;
mod expert;
mod gguf;
mod loader;
mod moe;
mod pack;
mod probe;
mod quant;
mod tokenizer;

fn main() -> cuda::Res<()> {
    commands::run(std::env::args().skip(1).collect())
}
