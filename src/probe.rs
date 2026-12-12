//! What this laptop can actually move and compute: the ceilings any engine on it works under.

use crate::cuda::{Arg, Gpu, Mem, Pinned, Res};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::time::Instant;

fn pin(cpu: usize) {
    // SAFETY: CPU_SET on a zeroed set, applied to the calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set);
    }
}

/// Sequential read bandwidth of main memory with one thread on each of `cpus`.
fn ram(cpus: &[usize]) -> f64 {
    const WORDS: usize = 1 << 25; // 256 MB per thread
    const PASSES: usize = 4;
    let barrier = std::sync::Barrier::new(cpus.len() + 1);
    let seconds = std::thread::scope(|s| {
        let handles: Vec<_> = cpus
            .iter()
            .map(|&cpu| {
                let barrier = &barrier;
                s.spawn(move || {
                    pin(cpu);
                    let data = vec![1u64; WORDS];
                    barrier.wait();
                    let mut acc = [0u64; 8];
                    for _ in 0..PASSES {
                        for c in data.chunks_exact(8) {
                            for i in 0..8 {
                                acc[i] = acc[i].wrapping_add(c[i]);
                            }
                        }
                        std::hint::black_box(&acc);
                    }
                })
            })
            .collect();
        barrier.wait();
        let start = Instant::now();
        handles.into_iter().for_each(|h| h.join().unwrap());
        start.elapsed().as_secs_f64()
    });
    (cpus.len() * WORDS * 8 * PASSES) as f64 / seconds / 1e9
}

/// Random 1 MB reads (about one expert) from a file, bypassing the page cache, `depth` at a time.
fn disk(path: &str, depth: usize) -> Res<f64> {
    const BLOCK: usize = 1 << 20;
    let file = std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path)?;
    let blocks = file.metadata()?.len() as usize / BLOCK;
    let per_thread = 512 / depth;
    let start = Instant::now();
    std::thread::scope(|s| {
        for t in 0..depth {
            let file = &file;
            s.spawn(move || {
                let mut raw = vec![0u8; BLOCK + 4096];
                let skew = raw.as_ptr().align_offset(4096);
                let buf = &mut raw[skew..skew + BLOCK];
                let mut x = t as u64 * 7919 + 13;
                for _ in 0..per_thread {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let at = ((x >> 20) as usize % blocks) * BLOCK;
                    file.read_exact_at(buf, at as u64).expect("read failed");
                }
            });
        }
    });
    Ok((per_thread * depth * BLOCK) as f64 / start.elapsed().as_secs_f64() / 1e9)
}

fn gpu_limits(gpu: &Gpu) -> Res<()> {
    const MB: usize = 1 << 20;
    // Host to device, from page-locked memory
    let mut host = Pinned::new(256 * MB)?;
    host.slice().fill(1);
    let device = Mem::new(256 * MB)?;
    for size in [MB, 16 * MB, 256 * MB] {
        let reps = (1024 * MB / size).min(512);
        gpu.sync()?;
        let start = Instant::now();
        for _ in 0..reps {
            device.write(0, &host.slice()[..size])?;
        }
        gpu.sync()?;
        println!("  PCIe host->GPU, {:3} MB pieces: {:6.1} GB/s", size / MB, (reps * size) as f64 / start.elapsed().as_secs_f64() / 1e9);
    }
    // VRAM read bandwidth
    let (src, sink) = (Mem::new(1024 * MB)?, Mem::new(16)?);
    let read = gpu.kernel("probe_read")?;
    let args = [Arg::Ptr(src.ptr), Arg::Ptr(sink.ptr), Arg::Size(src.bytes / 16)];
    read.launch(3072, 256, &args)?;
    gpu.sync()?;
    let start = Instant::now();
    for _ in 0..16 {
        read.launch(3072, 256, &args)?;
    }
    gpu.sync()?;
    println!("  VRAM read: {:6.0} GB/s", (16 * src.bytes) as f64 / start.elapsed().as_secs_f64() / 1e9);
    // Peak FP32
    let fma = gpu.kernel("probe_fma")?;
    let (blocks, threads, iters) = (6144u32, 256u32, 20000i32);
    let args = [Arg::Ptr(sink.ptr), Arg::I32(iters)];
    fma.launch(blocks, threads, &args)?;
    gpu.sync()?;
    let start = Instant::now();
    fma.launch(blocks, threads, &args)?;
    gpu.sync()?;
    let flops = 8.0 * blocks as f64 * threads as f64 * iters as f64;
    println!("  FP32 peak: {:6.1} TFLOP/s", flops / start.elapsed().as_secs_f64() / 1e12);
    // Kernel launch + wait round trip: the floor under every GPU<->CPU hand-off
    let silu = gpu.kernel("silu_mul")?;
    let tiny = [Arg::Ptr(sink.ptr), Arg::Ptr(sink.ptr), Arg::Ptr(sink.ptr), Arg::I32(1)];
    let start = Instant::now();
    for _ in 0..2000 {
        silu.launch(1, 32, &tiny)?;
        gpu.sync()?;
    }
    println!("  launch + synchronise: {:5.1} us", start.elapsed().as_secs_f64() / 2000.0 * 1e6);
    // Queued back to back with no waiting: the GPU-side cost of one more small dependent kernel.
    gpu.sync()?;
    let start = Instant::now();
    for _ in 0..5000 {
        silu.launch(1, 32, &tiny)?;
    }
    gpu.sync()?;
    println!("  queued tiny kernel: {:5.2} us each", start.elapsed().as_secs_f64() / 5000.0 * 1e6);
    Ok(())
}

pub fn run(gpu: &Gpu, file: Option<&str>) -> Res<()> {
    println!("memory (sequential read):");
    let p_threads: Vec<usize> = (0..12).collect();
    let p_cores: Vec<usize> = (0..12).step_by(2).collect();
    let e_cores: Vec<usize> = (12..20).collect();
    let all_cores: Vec<usize> = p_cores.iter().chain(&e_cores).copied().collect();
    let everything: Vec<usize> = (0..20).collect();
    for (label, cpus) in [
        ("1 P-core", vec![0]),
        ("2 P-cores", vec![0, 2]),
        ("4 P-cores", vec![0, 2, 4, 6]),
        ("6 P-cores", p_cores.clone()),
        ("12 P-threads", p_threads),
        ("8 E-cores", e_cores),
        ("6 P + 8 E", all_cores),
        ("all 20 threads", everything),
    ] {
        println!("  {label:15} {:6.1} GB/s", ram(&cpus));
    }
    println!("GPU:");
    gpu_limits(gpu)?;
    if let Some(path) = file {
        println!("NVMe (1 MB random reads, no page cache):");
        for depth in [1, 4, 8, 16] {
            println!("  queue depth {depth:2}: {:5.2} GB/s", disk(path, depth)?);
        }
    }
    Ok(())
}
