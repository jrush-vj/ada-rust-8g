use std::{env, path::PathBuf, process::Command};

fn run(cmd: &mut Command) {
    assert!(cmd.status().expect("failed to start tool").success(), "command failed: {cmd:?}");
}

/// Turns ggml-common.h's codebooks into Rust statics.
fn tables(header: &str) -> String {
    let wanted = ["iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq3s_grid", "kvalues_iq4nl", "iq1s_grid"];
    let mut out = String::new();
    let mut lines = header.lines();
    while let Some(line) = lines.next() {
        let Some(args) = line.strip_prefix("GGML_TABLE_BEGIN(") else { continue };
        let mut parts = args.trim_end_matches(')').split(',').map(str::trim);
        let (Some(ty), Some(name)) = (parts.next(), parts.next()) else { continue };
        if !wanted.contains(&name) {
            continue;
        }
        let ty = match ty {
            "uint64_t" => "u64",
            "uint32_t" => "u32",
            "uint8_t" => "u8",
            "int8_t" => "i8",
            other => panic!("table {name} has unexpected type {other}"),
        };
        let body: String = lines
            .by_ref()
            .take_while(|l| !l.starts_with("GGML_TABLE_END"))
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect();
        let values: Vec<&str> = body.split(',').map(str::trim).filter(|v| !v.is_empty()).collect();
        out += &format!("pub static {name}: [{ty}; {}] = [{}];\n", values.len(), values.join(","));
    }
    for name in wanted {
        assert!(out.contains(&format!("static {name}:")), "table {name} not found in ggml-common.h");
    }
    out
}

/// The CUDA toolkit: CUDA_PATH, else the directory above `nvcc` on PATH, else the usual install places.
fn cuda_root() -> String {
    if let Ok(p) = env::var("CUDA_PATH") {
        return p;
    }
    if let Ok(out) = Command::new("sh").args(["-c", "command -v nvcc"]).output() {
        let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if let Some(root) = PathBuf::from(&p).parent().and_then(|b| b.parent()) {
            if !p.is_empty() {
                return root.display().to_string();
            }
        }
    }
    for p in ["/usr/local/cuda", "/opt/cuda"] {
        if PathBuf::from(p).join("bin/nvcc").exists() {
            return p.into();
        }
    }
    panic!("CUDA toolkit not found: install it or set CUDA_PATH");
}

/// The GPU architecture to compile for: ADA_CUDA_ARCH (e.g. sm_89), else the installed GPU's (nvidia-smi), else sm_89.
fn cuda_arch() -> String {
    if let Ok(a) = env::var("ADA_CUDA_ARCH") {
        return a;
    }
    let cap = Command::new("nvidia-smi").args(["--query-gpu=compute_cap", "--format=csv,noheader"]).output().ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim().replace('.', ""))
        .filter(|c| !c.is_empty() && c.chars().all(|ch| ch.is_ascii_digit()));
    match cap {
        Some(c) if c.parse::<u32>().unwrap_or(0) >= 80 => format!("sm_{c}"),
        Some(c) => panic!("GPU compute capability {c} is below 8.0: ada needs an RTX 30 series or newer"),
        None => "sm_89".into(),
    }
}

#[path="src/kv_codec.rs"]
mod codec;

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = cuda_root();
    let arch = cuda_arch();

    // GPU kernels, built for this machine's GPU and loaded at run time through the driver API.
    println!("cargo:rerun-if-changed=src/kv_codec.rs");
    let mut nvcc=Command::new(format!("{cuda}/bin/nvcc"));
    let kv3=env::var_os("CARGO_FEATURE_KV3").is_some();
    let kv4=env::var_os("CARGO_FEATURE_KV4").is_some();
    if kv3 || kv4 {
        let bits=if kv3 {3} else {4};
        let (keys,vals):(&[f32],&[f32])=if kv3 {(&codec::C2,&codec::C3)}else{(&codec::C3,&codec::C4)};
        let mut tables=format!("#define KV_SIGNS {}u\n",codec::MASK);
        let projection=codec::projection();
        for (name,data) in [("keys",keys),("vals",vals),("proj",projection.as_slice())] {
            let init=data.iter().map(|v| format!("{v:e}f")).collect::<Vec<_>>().join(",");
            tables.push_str(&format!("static __device__ const float kv_{name}[] = {{{init}}};\n"));
        }
        std::fs::write(out.join("kv_tables.cuh"),tables).unwrap();
        nvcc.arg(format!("-DADA_HOST_BITS={bits}")).arg("-I").arg(&out);
    }
    run(nvcc
        .args(["-O3", "--use_fast_math", "-fatbin", "-I", "kernels"])
        .arg(format!("-arch={arch}"))
        .arg("kernels/expert.cu")
        .arg("-o")
        .arg(out.join("kernels.fatbin")));

    // ggml's codebooks (kernels/ggml-common.h, MIT) as Rust statics.
    let header = std::fs::read_to_string("kernels/ggml-common.h").expect("kernels/ggml-common.h");
    std::fs::write(out.join("tables.rs"), tables(&header)).unwrap();

    // Optional: `ada check-quant` compares every decoder with ggml's own (libggml-base from GGML_LIB).
    if env::var_os("CARGO_FEATURE_GGML_CHECK").is_some() {
        let ggml = env::var("GGML_LIB").expect("--features ggml-check needs GGML_LIB, the directory of libggml-base");
        println!("cargo:rustc-link-search=native={ggml}");
        println!("cargo:rustc-link-lib=ggml-base");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{ggml}");
    }
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-search=native={cuda}/targets/x86_64-linux/lib");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=ADA_CUDA_ARCH");
}
