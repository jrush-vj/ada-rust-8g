mod cuda;
mod expert;
mod gguf;
mod pack;
mod probe;

use cuda::{Gpu, Res};

const USAGE: &str = "ada probe [FILE]          hardware limits (FILE is read for the disk test)
ada verify MODEL.gguf...   check the expert kernels against ggml, layer by layer
ada bench MODEL.gguf...    time the expert part of one decoded token";

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = args.split_first() else {
        println!("{USAGE}");
        return Ok(());
    };
    let gpu = Gpu::new()?;
    match command.as_str() {
        "probe" => probe::run(&gpu, rest.first().map(String::as_str))?,
        "verify" | "verify-packed" => {
            let failed = expert::verify(&gpu, &gguf::Model::open(rest)?, 40, command.ends_with("packed"))?;
            if failed > 0 {
                return Err(format!("{failed} layers differ from the reference").into());
            }
        }
        "profile" => {
            let model = gguf::Model::open(rest)?;
            for packed in [false, true] {
                println!("{} layout:", if packed { "packed" } else { "ggml" });
                expert::profile(&gpu, &model, 7, packed)?;
            }
        }
        "bench" | "bench-packed" => expert::bench(&gpu, &gguf::Model::open(rest)?, 40, 100, command.ends_with("packed"))?,
        _ => println!("{USAGE}"),
    }
    Ok(())
}
