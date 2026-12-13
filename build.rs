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

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/opt/cuda".into());
    let ggml = env::var("GGML_LIB").unwrap_or_else(|_| format!("{}/llama-builds/qwen4/lib", env::var("HOME").unwrap()));
    let ggml_src = env::var("GGML_SRC").unwrap_or_else(|_| format!("{}/src/llama-qwen4/ggml", env::var("HOME").unwrap()));

    // Optional, CLI-only tracing. Normal builds do not require CUPTI.
    if env::var_os("CARGO_FEATURE_ACTIVITY").is_some() {
        let obj = out.join("activity.o");
        run(Command::new("g++").args(["-std=c++17", "-O2", "-fPIC", "-c", "tools/activity.cpp", "-I"])
            .arg(format!("{cuda}/include")).arg("-o").arg(&obj));
        run(Command::new("ar").arg("rcs").arg(out.join("libactivity.a")).arg(obj));
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=activity");
        println!("cargo:rustc-link-lib=cupti");
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rerun-if-changed=tools/activity.cpp");
    }

    // GPU kernels: Ada only (sm_89), loaded at run time through the driver API.
    run(Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-arch=sm_89", "-O3", "--use_fast_math", "-fatbin", "-I", "kernels", "-I"])
        .arg(format!("{ggml_src}/src"))
        .arg("-I")
        .arg(format!("{ggml_src}/include"))
        .arg("kernels/expert.cu")
        .arg("-o")
        .arg(out.join("kernels.fatbin")));

    let header = std::fs::read_to_string(format!("{ggml_src}/src/ggml-common.h")).expect("ggml-common.h");
    std::fs::write(out.join("tables.rs"), tables(&header)).unwrap();

    // libggml-base is the reference the decoders are checked against; the engine itself does not decode with it.
    println!("cargo:rustc-link-search=native={ggml}");
    println!("cargo:rustc-link-lib=ggml-base");
    println!("cargo:rustc-link-search=native=/usr/lib");
    println!("cargo:rustc-link-lib=cuda");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda}/lib64");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{ggml}");
    println!("cargo:rerun-if-changed=kernels");
}
