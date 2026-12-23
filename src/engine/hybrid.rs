//! MTP checks with the routed experts split between the GPU and the CPU (ADA_HYBRID=1), after Strata's
//! expert_pool_dispatch_multi (MIT): per layer the union of the check's experts is planned as
//! - VRAM hits: the GPU's union kernels, launched first so the GPU starts while the CPU works;
//! - a share of the misses (ADA_HYBRID_PCIE, default 0.15) copied over PCIe into the cache and run with the hits;
//! - the other misses computed on the CPU (cpu_experts.rs) from the page-locked expert copy, each weight decoded once
//!   for all the tokens; their weighted sum (n x 2048 floats) is added to the GPU's from mapped host memory.
//! A missed byte is then served by RAM bandwidth and PCIe at once instead of PCIe alone.

use super::*;
use crate::cpu_experts::{ExpertJob, Job, Pool};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use crate::quant::Kind;
use std::sync::Arc;

/// ADA_HYBRID (default on; ADA_HYBRID=0 turns it off): MTP checks compute missed experts on the CPU (needs the union kernels,
/// on by default; ADA_NATIVE_UNION=0 turns them off).
/// Fast for IQ4_XS gate/up and Q4_K down (the UD-IQ4_XS model); other formats work but are decoded row by row.
/// Default since 2026-12-18: MTP 49.6/55.1/55.5 against plain 46.6/40.9/45.1 tok/s; replies match plain decoding as often
/// as the GPU-only union does (prompt 7 of token_match has
/// near-ties that either path flips now and then; mean KL 6.8e-5 against plain).
/// By default only when every routed expert's format has a vector CPU kernel (IQ4_XS, Q4_K, Q5_K, Q6_K): the other
/// formats decode row by row on the CPU, slower than plain decoding (GSQ IQ3/IQ2: a 2-token check cost 2.6 plain steps,
/// 2026-12-18). ADA_HYBRID=1 forces it on for any format.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::flags::is("ADA_HYBRID", "0") && !crate::flags::is("ADA_NATIVE_UNION", "0"))
        && (crate::flags::is("ADA_HYBRID", "1") || !SLOW_FORMAT.load(Relaxed))
}

static SLOW_FORMAT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Called for each routed expert tensor at load (before the first check).
pub(crate) fn note_format(kind: Kind) {
    if !matches!(kind, Kind::Iq4Xs | Kind::Q4K | Kind::Q5K | Kind::Q6K) {
        SLOW_FORMAT.store(true, Relaxed);
    }
}

/// ADA_HYBRID_PCIE: the fraction of a layer's misses sent over PCIe instead (Strata starts at 0.15).
fn pcie_share() -> f32 {
    static S: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *S.get_or_init(|| crate::flags::var("ADA_HYBRID_PCIE").and_then(|v| v.parse().ok()).unwrap_or(0.15f32).clamp(0.0, 1.0))
}

/// Per check layer: experts on the CPU, over PCIe, VRAM hits; ns the main thread spent computing CPU experts, ns
/// planning and launching; layers.
pub static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

struct Hybrid {
    pool: Pool,
    /// The experts' input of the check, read back with the router scores (4 x D floats).
    x: Pinned,
    /// The CPU experts' weighted sum, which the GPU reads directly (4 x D floats), and its device address.
    out: Pinned,
    out_dev: u64,
    add: Kernel,
    /// ADA_HYBRID_ASYNC=1: a page-locked counter the workers raise when a layer's CPU experts are done ([1]: set by the
    /// GPU if it gave up waiting), its device address, the last value handed out, and the GPU's wait kernel.
    flag: Pinned,
    flag_dev: u64,
    seq: u32,
    wait: Kernel,
    /// Doorbell: the router scores (4 x 256 floats) then a counter, written by the GPU (to_host_flag); its device
    /// address, the last value rung, and the kernel.
    bell: Pinned,
    bell_dev: u64,
    bell_seq: u32,
    to_host: Kernel,
    /// A layer's expert tables and weights, read by a copy kernel over PCIe (not the copy engine, which may be busy
    /// with a 1.7 MB expert for many microseconds), and its device address.
    stage: Pinned,
    stage_dev: u64,
}

/// ADA_DOORBELL (default on; 0 = off): a check's router scores and expert input reach the CPU through a kernel writing
/// mapped host memory and a counter the CPU spins on, instead of a copy on the copier stream and an event.
pub(crate) fn doorbell() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !crate::flags::is("ADA_DOORBELL", "0"))
}

/// ADA_HYBRID_ASYNC=1: the CPU experts run on the workers alone while this thread queues the GPU's next work, which
/// waits for them on the GPU (a spin kernel on a mapped counter) instead of the CPU waiting and then launching.
fn async_mode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::flags::is("ADA_HYBRID_ASYNC", "1"))
}

thread_local! {
    static HYBRID: std::cell::RefCell<Option<Hybrid>> = const { std::cell::RefCell::new(None) };
}

fn with<R>(gpu: &Gpu, f: impl FnOnce(&mut Hybrid) -> Res<R>) -> Res<R> {
    HYBRID.with(|h| {
        let mut h = h.borrow_mut();
        if h.is_none() {
            let cpus = crate::cpu_experts::worker_cpus();
            eprintln!("CPU experts for MTP checks: {} workers on CPUs {cpus:?}, PCIe share {:.2}", cpus.len(), pcie_share());
            let out = Pinned::new(crate::cpu_experts::MAX_T * D * 4)?;
            let out_dev = out.device_ptr()?;
            let mut flag = Pinned::new(64)?;
            flag.slice().fill(0);
            let flag_dev = flag.device_ptr()?;
            let mut bell = Pinned::new(crate::cpu_experts::MAX_T * 256 * 4 + 64)?;
            bell.slice().fill(0);
            let bell_dev = bell.device_ptr()?;
            let stage = Pinned::new(4096)?;
            let stage_dev = stage.device_ptr()?;
            *h = Some(Hybrid {
                stage,
                stage_dev,
                bell,
                bell_dev,
                bell_seq: 0,
                to_host: gpu.kernel("to_host_flag")?,
                pool: Pool::new(&cpus, crate::cpu_experts::spin_time()),
                x: Pinned::new(crate::cpu_experts::MAX_T * D * 4)?,
                out,
                out_dev,
                add: gpu.kernel("add_f32")?,
                flag,
                flag_dev,
                seq: 0,
                wait: gpu.kernel("wait_flag")?,
            });
        }
        f(h.as_mut().expect("just made"))
    })
}

/// Device buffers of the check's batch the hybrid union uses.
pub(crate) struct Bufs {
    pub mixed: u64,
    pub moe: u64,
    pub h: u64,
    pub tables: u64,
}

impl Engine<'_> {
    /// Queues the read of the experts' input (n x D floats at `mixed`) on the copier, beside the router scores.
    pub(crate) fn hybrid_read_x(&self, mixed: &Mem, n: usize) -> Res<()> {
        with(self.gpu, |h| mixed.read_async(&mut h.x, n * D * 4, &self.copier))
    }

    /// Doorbell: queues the copy of the router scores (n x 256 at `logits`) and the experts' input (n x D at `mixed`)
    /// to page-locked memory on the main stream, followed by the counter.
    pub(crate) fn doorbell_ring(&self, logits: u64, mixed: u64, n: usize) -> Res<()> {
        with(self.gpu, |h| {
            h.bell_seq = h.bell_seq.wrapping_add(1).max(1);
            let flag = h.bell_dev + (crate::cpu_experts::MAX_T * 256 * 4) as u64;
            let x_dev = h.x.device_ptr()?;
            h.to_host.launch(1, 512, &[Arg::Ptr(logits), Arg::I32((n * 256) as i32), Arg::Ptr(h.bell_dev),
                Arg::Ptr(mixed), Arg::I32((n * D) as i32), Arg::Ptr(x_dev), Arg::Ptr(flag), Arg::I32(h.bell_seq as i32)])
        })
    }

    /// Waits (spinning) for the last `doorbell_ring` and returns the n x 256 router scores.
    pub(crate) fn doorbell_wait(&self, n: usize) -> Res<Vec<f32>> {
        with(self.gpu, |h| {
            // SAFETY: the counter lies in page-locked memory owned by `h`, written by the GPU.
            let flag = unsafe { &*(h.bell.as_ptr().add(crate::cpu_experts::MAX_T * 256 * 4) as *const std::sync::atomic::AtomicU32) };
            let started = std::time::Instant::now();
            let mut spins = 0u32;
            while flag.load(std::sync::atomic::Ordering::Acquire) != h.bell_seq {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(5) {
                    return Err("the GPU did not ring the doorbell".into());
                }
            }
            Ok(h.bell.floats(n * 256).to_vec())
        })
    }

    /// The routed experts of a check of n tokens (routes and scores per token) into b.moe, split as above. The router
    /// read (scores and input) has landed.
    pub(crate) fn hybrid_union(&mut self, il: usize, n: usize, routes: &[[usize; 8]], scores: &[f32], b: Bufs, ahead: usize) -> Res<()> {
        let started = std::time::Instant::now();
        if async_mode() {
            let gave_up = with(self.gpu, |h| Ok(h.flag.floats(2)[1].to_bits()))?;
            if gave_up != 0 {
                return Err(format!("the GPU stopped waiting for the CPU experts (value {gave_up})").into());
            }
        }
        // the union of the tokens' experts in routing order, each token's weight (0: not chosen)
        let (stack, heap);
        let (ids, w): (&[usize], &[[f32; 4]]) = if crate::flags::is("ADA_STACK_UNION", "1") {
            stack = stack_union(n, routes, scores);
            (&stack.0[..stack.2], &stack.1[..stack.2])
        } else {
            let mut ids: Vec<usize> = Vec::with_capacity(32);
            let mut w: Vec<[f32; 4]> = Vec::with_capacity(32);
            for (t, r) in routes.iter().enumerate().take(n) {
                for (k, &e) in r.iter().enumerate() {
                    match ids.iter().position(|&x| x == e) {
                        // (a tail-skipped expert stands in as the token's best one at weight 0: add, do not replace)
                        Some(i) => w[i][t] += scores[t * 8 + k],
                        None => {
                            let mut v = [0f32; 4];
                            v[t] = scores[t * 8 + k];
                            ids.push(e);
                            w.push(v);
                        }
                    }
                }
            }
            heap = (ids, w);
            (&heap.0, &heap.1)
        };
        self.cache.begin();
        let l = &self.layers[il];
        let tensors = [&l.experts[0], &l.experts[1], &l.experts[2]];
        let mut gpu: Vec<([u64; 3], [f32; 4])> = Vec::with_capacity(ids.len());
        let mut missed: Vec<usize> = Vec::new();
        for (i, &e) in ids.iter().enumerate() {
            match self.cache.hit_expert(il, e) {
                Some(s) => gpu.push((s, w[i])),
                None => missed.push(i),
            }
        }
        let hits = gpu.len();
        // the last misses in routing order (the lowest ranks) go over PCIe
        let share = ((pcie_share() * missed.len() as f32).round() as usize).min(missed.len());
        // ADA_HYBRID_POPULAR=1: the most popular misses instead (they stay in VRAM, so the cache follows the reply)
        if crate::flags::is("ADA_HYBRID_POPULAR", "1") && share > 0 {
            let mut order = missed.clone();
            order.sort_by_key(|&i| std::cmp::Reverse(self.cache.popularity(il, ids[i])));
            let top: Vec<usize> = order[..share].to_vec();
            missed.retain(|i| !top.contains(i));
            missed.extend(top);
        }
        // ADA_HYBRID_STABLE=1 (diagnostic): assign CPU vs PCIe per (layer, expert) independently of
        // which other tokens are in the union, so a rejected suffix cannot move a retained token between
        // arithmetic paths. The default keeps the measured routing-order split.
        let stable = crate::flags::is("ADA_HYBRID_STABLE", "1");
        let mut stable_cpu = Vec::new();
        let mut stable_pcie = Vec::new();
        if stable {
            let frac = pcie_share() as f64;
            for &i in &missed {
                let h = (ids[i] as u32).wrapping_mul(2654435761) ^ (il as u32).wrapping_mul(2246822519);
                let h = h.wrapping_mul(668265263) >> 8;
                if (h as f64) / ((1u32 << 24) as f64) < frac { stable_pcie.push(i); } else { stable_cpu.push(i); }
            }
        }
        let (cpu, pcie): (&[usize], &[usize]) = if stable { (&stable_cpu, &stable_pcie) } else { missed.split_at(missed.len() - share) };
        // their slots now, their copies after the hits' first kernel is queued (the host's copy calls stay off the GPU's path)
        let mut copies = Vec::new();
        if !pcie.is_empty() {
            let pids: Vec<usize> = pcie.iter().map(|&i| ids[i]).collect();
            let (slots, misses) = self.cache.assign_split(self.model, il, tensors, &pids)?;
            copies = misses;
            gpu.extend(slots.into_iter().zip(pcie.iter().map(|&i| w[i])));
        }
        let mut jobs: Vec<ExpertJob> = Vec::with_capacity(cpu.len());
        for &i in cpu {
            let mats = std::array::from_fn(|m| (tensors[m].kind, self.cache.raw(self.model, tensors[m], il, m, ids[i]).0));
            jobs.push(ExpertJob { mats, w: w[i] });
        }
        for &i in cpu {
            self.cache.note_elsewhere(il, ids[i]);
        }
        STATS[0].fetch_add(jobs.len() as u64, Relaxed);
        STATS[1].fetch_add(pcie.len() as u64, Relaxed);
        STATS[2].fetch_add(hits as u64, Relaxed);
        STATS[5].fetch_add(1, Relaxed);
        crate::prefill::SMALL_MISSES.fetch_add(3 * missed.len() as u64, Relaxed);
        crate::prefill::SMALL_HITS.fetch_add(3 * hits as u64, Relaxed);
        // ADA_HYBRID_EARLY_SUBMIT=1 (opt-in): start CPU experts as soon as the routed input has landed, before launching
        // the GPU tables/gate/down work, so workers overlap host launch time; the main thread still joins before add.
        let early_job = if crate::flags::is("ADA_HYBRID_EARLY_SUBMIT", "1") && !async_mode() && !jobs.is_empty() {
            Some(with(self.gpu, |h| {
                // SAFETY: x and out live in the thread-local Hybrid state for the whole check; input is landed.
                let job = Arc::new(unsafe { Job::new(n, h.x.as_ptr() as *const f32, h.out.as_mut_ptr() as *mut f32, std::mem::take(&mut jobs)) });
                Ok((h.out_dev, h.add, h.pool.start_scoped(job)))
            })?)
        } else { None };
        // the GPU's part: hits first, then (after their copies) the PCIe share; down over all of them into b.moe
        let e = gpu.len();
        if e > 0 {
            let mut tables = [0u64; 7 * 32];
            let mut weights = [0f32; 32 * 4];
            for (i, (slot, wt)) in gpu.iter().enumerate() {
                for m in 0..3 {
                    tables[2 * m * 32 + i] = slot[m];
                    tables[(2 * m + 1) * 32 + i] = slot[m] + WORDS_BYTES as u64;
                }
                weights[4 * i..4 * i + 4].copy_from_slice(wt);
                tables[6 * 32 + i] = i as u64;
            }
            // tables and weights in one copy: the weights right after the 7 tables
            let wt_at = b.tables + (7 * 32 * 8) as u64;
            // SAFETY: plain f32 values viewed as bytes.
            let wbytes = unsafe { std::slice::from_raw_parts(weights.as_ptr().cast::<u8>(), weights.len() * 4) };
            // SAFETY: plain u64 values viewed as bytes.
            let tbytes = unsafe { std::slice::from_raw_parts(tables.as_ptr().cast::<u8>(), tables.len() * 8) };
            if crate::flags::is("ADA_TABLE_DMA", "1") {
                self.ring.send_all(self.gpu, b.tables, &[tbytes, wbytes])?;
            } else {
                // SAFETY: the previous layer's copy kernel ran before this layer's router read landed (stream order), so
                // nothing still reads the stage.
                let src = with(self.gpu, |h| {
                    let s = h.stage.slice();
                    s[..tbytes.len()].copy_from_slice(tbytes);
                    s[tbytes.len()..tbytes.len() + wbytes.len()].copy_from_slice(wbytes);
                    Ok(h.stage_dev)
                })?;
                let words = (tbytes.len() + wbytes.len()) / 4;
                self.each("copy_f32", words, &[Arg::Ptr(src), Arg::Ptr(b.tables), Arg::I32(words as i32)])?;
            }
            let table = |i: usize| Arg::Ptr(b.tables + (i * 32 * 8) as u64);
            let shapes = self.layers[il].expert_two.as_ref().ok_or("ADA_HYBRID needs the union kernels")?;
            let (gu, down) = &shapes[match shapes.len() { 1 => 0, 3 => n - 2, _ => n - 1 }];
            let order = b.tables + (6 * 32 * 8) as u64;
            let gate = |first: usize, count: usize| -> Res<()> {
                if count == 0 { return Ok(()); }
                gu.launch(crate::engine::union_blocks(gu, count).0, 256, &[table(0), table(1), table(2), table(3),
                    Arg::Ptr(b.mixed), Arg::Ptr(b.h), Arg::I32(count as i32), Arg::I32(n as i32), Arg::Ptr(order + (first * 8) as u64)])
            };
            crate::cuda::gap_mark(3);
            gate(0, hits)?;
            if e > hits {
                self.cache.send_split(self.gpu, std::mem::take(&mut copies))?;
                self.cache.wait_misses()?;
                gate(hits, e - hits)?;
            }
            down.launch(crate::engine::union_blocks(gu, e).1, 256, &[table(4), table(5), Arg::Ptr(b.h), Arg::Ptr(wt_at), Arg::Ptr(b.moe), Arg::I32(e as i32), Arg::I32(n as i32)])?;
            crate::cuda::gap_mark(4);
        }
        // next-layer guesses (ADA_CHECK_AHEAD) go on the link now, while the CPU works
        self.check_prefetch(il, n, ahead)?;
        STATS[4].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        if jobs.is_empty() && early_job.is_none() {
            return Ok(());
        }
        // the CPU's part, with this thread working too; then added to the GPU's (or taking its place)
        let cpu_start = std::time::Instant::now();
        let gpu_ref = self.gpu;
        if async_mode() {
            let (out_dev, add, wait, flag_dev, seq) = with(gpu_ref, |h| {
                h.seq = h.seq.wrapping_add(1).max(1);
                let flag = h.flag.as_mut_ptr() as *mut u32;
                // SAFETY: as below; the flag is page-locked memory owned by the engine's thread state.
                let job = unsafe { Job::new(n, h.x.as_ptr() as *const f32, h.out.as_mut_ptr() as *mut f32, jobs).signal(flag, h.seq) };
                h.pool.submit(Arc::new(job));
                Ok((h.out_dev, h.add, h.wait, h.flag_dev, h.seq))
            })?;
            STATS[3].fetch_add(cpu_start.elapsed().as_nanos() as u64, Relaxed);
            wait.launch(1, 32, &[Arg::Ptr(flag_dev), Arg::I32(seq as i32)])?;
            return if e > 0 {
                add.launch(((n * D) as u32).div_ceil(256), 256, &[Arg::Ptr(b.moe), Arg::Ptr(out_dev), Arg::I32((n * D) as i32)])
            } else {
                self.each("copy_f32", n * D, &[Arg::Ptr(out_dev), Arg::Ptr(b.moe), Arg::I32((n * D) as i32)])
            };
        }
        let (out_dev, add) = if let Some((out_dev, add, job)) = early_job {
            drop(job); // join before the GPU consumes the pinned output
            (out_dev, add)
        } else {
            with(gpu_ref, |h| {
                // SAFETY: x holds this check's n input rows (landed before routing), out has room for n rows; both outlive
                // the job, and the pool join below waits for every output row.
                let job = unsafe { Job::new(n, h.x.as_ptr() as *const f32, h.out.as_mut_ptr() as *mut f32, jobs) };
                h.pool.run(Arc::new(job));
                Ok((h.out_dev, h.add))
            })?
        };
        STATS[3].fetch_add(cpu_start.elapsed().as_nanos() as u64, Relaxed);
        crate::cuda::gap_mark(5);
        if e > 0 {
            add.launch(((n * D) as u32).div_ceil(256), 256, &[Arg::Ptr(b.moe), Arg::Ptr(out_dev), Arg::I32((n * D) as i32)])
        } else {
            self.each("copy_f32", n * D, &[Arg::Ptr(out_dev), Arg::Ptr(b.moe), Arg::I32((n * D) as i32)])
        }
    }
}

impl Engine<'_> {
    /// One single-token expert on the existing floating-point worker pool.
    /// Only pinned matrices are selected. CPU dot reductions can round differently.
    pub(super) fn decode_cpu_rank(&mut self, il: usize, e: usize, rank: usize, weight: f32) -> Res<()> {
        // Make sure the lazy hybrid state and worker pool exist before timing the CPU expert.
        with(self.gpu, |_| Ok(()))?;
        let start = std::time::Instant::now();
        let mats = std::array::from_fn(|m| {
            let t = &self.layers[il].experts[m];
            (t.kind, self.cache.raw(self.model, t, il, m, e).0)
        });
        let dst = self.s.parts8.ptr + (rank * D * 4) as u64;
        let src = with(self.gpu, |h| {
            let jobs = vec![ExpertJob { mats, w: [weight, 0.0, 0.0, 0.0] }];
            // SAFETY: landed synchronized the D-float input. The pinned expert
            // storage and output live through run(). The next router read fences
            // the main-stream output copy before any worker reuses h.out.
            let job = unsafe { Job::new(1, self.pinned_x.as_ptr().cast(), h.out.as_mut_ptr().cast(), jobs) };
            h.pool.run(Arc::new(job));
            Ok(h.out_dev)
        })?;
        self.cache.decode_cpu += 1;
        let ns = start.elapsed().as_nanos() as u64;
        self.cache.decode_cpu_ns += ns;
        self.cache.sample_cpu(ns);
        self.each("copy_f32", D, &[Arg::Ptr(src), Arg::Ptr(dst), Arg::I32(D as i32)])
    }
}

/// Per check step: a line for ADA_MTP_STATS (and resets the counters).
pub(crate) fn report(steps: f64) -> Option<String> {
    let v: Vec<f64> = STATS.iter().map(|c| c.swap(0, Relaxed) as f64).collect();
    if v[5] == 0.0 {
        return None;
    }
    Some(
    format!("CPU experts per step: {:.1} on the CPU, {:.1} over PCIe, {:.1} VRAM hits; main thread {:.2} ms computing, {:.2} ms planning+launching ({:.0} layers)",
        v[0] / steps, v[1] / steps, v[2] / steps, v[3] / 1e6 / steps, v[4] / 1e6 / steps, v[5] / steps))
}

// CHECK <= 4, eight selections per row, 256 possible expert IDs.
fn stack_union(n: usize, routes: &[[usize; 8]], scores: &[f32]) -> ([usize; 32], [[f32; 4]; 32], usize) {
    let mut index = [u8::MAX; 256];
    let mut ids = [0; 32];
    let mut weights = [[0.0; 4]; 32];
    let mut len = 0;
    for (t, row) in routes.iter().take(n).enumerate() {
        for (k, &e) in row.iter().enumerate() {
            let i = index[e];
            if i == u8::MAX {
                index[e] = len as u8;
                ids[len] = e;
                weights[len][t] = scores[t * 8 + k];
                len += 1;
            } else {
                weights[i as usize][t] += scores[t * 8 + k];
            }
        }
    }
    (ids, weights, len)
}

#[test]
fn stack_union_order_and_duplicates() {
    let rows = std::array::from_fn::<_, 4, _>(|t| std::array::from_fn(|k| 255 - t * 8 - k));
    let (ids, w, len) = stack_union(4, &rows, &[1.; 32]);
    assert_eq!(len, 32);
    assert_eq!(ids, std::array::from_fn(|i| 255 - i));
    assert_eq!(w[31], [0., 0., 0., 1.]);
    let (ids, w, len) = stack_union(2, &[[255; 8], [0, 255, 0, 0, 0, 0, 0, 0]], &[1.; 16]);
    assert_eq!(len, 2);
    assert_eq!(&ids[..2], &[255, 0]);
    assert_eq!(w[0], [8., 1., 0., 0.]);
    assert_eq!(w[1], [0., 7., 0., 0.]);
}
