use std::{env, path::PathBuf, process::Command};

fn run(cmd: &mut Command) {
    assert!(cmd.status().expect("failed to start tool").success(), "command failed: {cmd:?}");
}

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/opt/cuda".into());
    let ggml = env::var("GGML_LIB").unwrap_or_else(|_| format!("{}/llama-builds/qwen4/lib", env::var("HOME").unwrap()));
    let ggml_src = env::var("GGML_SRC").unwrap_or_else(|_| format!("{}/src/llama-qwen4/ggml", env::var("HOME").unwrap()));

    // GPU kernels: Ada only (sm_89), loaded at run time through the driver API.
    run(Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-arch=sm_89", "-O3", "--use_fast_math", "-fatbin", "-I", "kernels", "-I"])
        .arg(format!("{ggml_src}/src"))
        .arg("-I")
        .arg(format!("{ggml_src}/include"))
        .arg("kernels/expert.cu")
        .arg("-o")
        .arg(out.join("kernels.fatbin")));

    // The reference decoder: ggml's own CPU dequantisation, used only for verification.
    run(Command::new("g++")
        .args(["-O2", "-c", "-fPIC", "-I"])
        .arg(format!("{ggml_src}/include"))
        .arg("shim/reference.cpp")
        .arg("-o")
        .arg(out.join("reference.o")));
    run(Command::new("ar").arg("rcs").arg(out.join("libreference.a")).arg(out.join("reference.o")));

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=reference");
    println!("cargo:rustc-link-search=native={ggml}");
    println!("cargo:rustc-link-lib=ggml-base");
    println!("cargo:rustc-link-lib=stdc++");
    println!("cargo:rustc-link-search=native=/usr/lib");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{ggml}");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=shim");
}
