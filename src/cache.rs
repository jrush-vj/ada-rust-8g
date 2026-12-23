//! The routed experts in VRAM: a pool of equal slots, one per expert matrix, evicted least recently used.
//!
//! Every packed expert matrix is the same size, so a miss never has to look for room of a particular shape. A miss
//! sends the file's own (small) blocks to the GPU, which repacks them into the slot.

use crate::cuda::{Arg, Event, Gpu, Kernel, Mem, Pinned, Res, Ring, Stream};
use crate::gguf::{Model, Tensor};
use crate::quant::Kind;
use std::collections::HashMap;

/// An empty entry of the flat `held` table.
const NONE: u32 = u32::MAX;

/// The flat index of (layer, matrix, expert): the same numbering as the device table and the usage counts.
fn key_index(k: (u32, u32, u32)) -> usize {
    ((k.0 * 3 + k.1) * 256 + k.2) as usize
}

/// One 2048 x 512 expert matrix: 4096 blocks of 32 words, then one scale each.
pub const WORDS_BYTES: usize = 4096 * 128;
const SLOT: usize = WORDS_BYTES + 4096 * 4;
/// The largest packed-from format: IQ3_S, 4096 blocks of 110 bytes.
const RAW_MAX: usize = 4096 * 110;
/// Misses sent in one transfer.
const STAGED: usize = 64;
/// The SSD tier, in ns and bytes since the last report (ADA_KPROF_PROMPT): waiting for a stage half to be free, the parallel
/// reads, queueing the copies out of the stage, the bytes read from files, and the pinned experts copied straight.
pub static SSD_NS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
/// The lanes transfers go through.
const MAIN: u8 = 0;
const AHEAD: u8 = 1;
const MISS: u8 = 2;

/// Where one stream's transfers go through: room for the raw blocks of the misses, and the table of their slots.
struct Lane {
    staging: Vec<Mem>,
    targets: Vec<Mem>,
    ring: Ring,
    stream: Stream,
    /// With two buffers: repacks run on their own stream, so the copy engine fills one buffer while the other is
    /// repacked. (stream, buffer copied, buffer repacked)
    double: Option<(Stream, [Event; 2], [Event; 2])>,
    turn: usize,
}

impl Lane {
    fn new(stream: Stream) -> Res<Lane> {
        Ok(Lane { staging: vec![Mem::new(STAGED * RAW_MAX)?], targets: vec![Mem::new(STAGED * 8)?], ring: Ring::on(64 << 20, &stream)?, stream, double: None, turn: 0 })
    }

    fn double(stream: Stream) -> Res<Lane> {
        let mut lane = Lane::new(stream)?;
        lane.staging.push(Mem::new(STAGED * RAW_MAX)?);
        lane.targets.push(Mem::new(STAGED * 8)?);
        lane.double = Some((Stream::side()?, [Event::new()?, Event::new()?], [Event::new()?, Event::new()?]));
        Ok(lane)
    }
}

/// Host metadata only. Startup runs before any request has borrowed slots.
pub(crate) struct StartupCache {
    owner: Vec<Option<(u32, u32, u32)>>,
    used: Vec<u64>,
    often: Vec<u32>,
    clock: u64,
    rng: u64,
}

pub struct Cache {
    mem: Mem,
    slots: usize,
    slot_bytes: usize,
    offsets: Vec<usize>,
    native: bool,
    /// Transfers in the main stream, and fetches ahead of need in a side stream.
    main: Lane,
    ahead: Lane,
    ahead_done: Event,
    /// One token's misses of a layer, beside the main stream while it works on the experts that were cached.
    miss: Lane,
    miss_done: Event,
    gate_ready: Event,
    pub decode_splits: u64,
    pub decode_cpu: u64,
    pub decode_cpu_ns: u64,
    pub sched_cpu_ema_ns: u64,
    pub sched_cpu_samples: u32,
    pub sched_layer_ema_ns: u64,
    pub sched_layer_samples: u32,
    sched_last_land: Option<std::time::Instant>,
    sched_prev_cpu: bool,
    sched_offload: bool,
    sched_two: bool,
    sched_probe: u32,
    pub prefetched: u64,
    /// Matrix-level prefetch accounting: requested guesses, actually queued copies, hits in the intended layer, evicted unused.
    pub pf_requested: u64,
    pub pf_transferred: u64,
    pub pf_used: u64,
    pub pf_wasted: u64,
    pub pf_bytes: u64,
    pub pf_budget_cut: u64,
    pf_pending: Vec<(u32, u32, u32)>,
    /// A page-locked copy of every expert tensor, and where each (layer, matrix) starts in it: misses are copied by
    /// the GPU alone.
    source: Option<(Pinned, Vec<usize>)>,
    /// When experts are pinned one by one: each (layer, matrix, expert)'s offset in the page-locked copy, u64::MAX for
    /// one left in the file. Empty when whole tensors are pinned.
    pin_at: Vec<u64>,
    /// The SSD tier for experts left in the file: the files opened for direct I/O, where each is mapped (to turn a
    /// pointer back into a file offset), and a page-locked staging buffer with the event of its last copies out.
    files: Vec<Option<std::fs::File>>,
    file_maps: Vec<(usize, usize)>,
    /// The SSD tier's page-locked stage (two halves), the events of the copies out of each, and their stream.
    file_stage: Option<(Pinned, [Event; 2], Stream)>,
    file_half: usize,
    pub file_bytes: u64,
    /// Reused per-layer lists: the misses of a lookup and the SSD reads among them (no allocation per layer).
    miss_buf: Vec<(Kind, usize, usize, u64)>,
    file_buf: Vec<(usize, usize, usize, u64)>,
    repack: HashMap<Kind, Kernel>,
    /// (layer, matrix, expert) -> slot
    /// Flat: index (layer * 3 + matrix) * 256 + expert, NONE when not cached (one array index per lookup, no hashing).
    held: Vec<u32>,
    owner: Vec<Option<(u32, u32, u32)>>,
    /// The key number (see `id`) of what each slot holds, for the popularity lookup.
    owner_id: Vec<u32>,
    rng: u64,
    used: Vec<u64>,
    /// How often each (layer, matrix, expert) has been asked for, remembered after eviction and halved now and then.
    often: Vec<u32>,
    /// What one past use is worth, in lookups-groups of recency.
    bonus: u64,
    /// Optional immutable decode working set from the profile, before server warm-up.
    long_refill: Vec<(u32, u32, u32)>,
    clock: u64,
    pub evictions: u64,
    pub transfer_bytes: u64,
    pub union_experts: u64,
    pub unions: u64,
    pub hits: u64,
    pub misses: u64,
    /// Slots at the end of the pool lent out as other buffers.
    lent: usize,
    /// While a prompt is read: slots kept whatever happens (the most valuable experts), so that the prompt's pass over
    /// every expert of every layer streams through the rest instead of flushing the cache.
    protected: Vec<bool>,
    protecting: bool,
    /// For routing on the GPU: the packed-slot address of every (layer, matrix, expert), 0 when not cached, mirrored
    /// on the device; and, per (layer, matrix), the device address of its original blocks in the page-locked copy and
    /// the bytes per expert.
    table: Vec<u64>,
    table_mem: Mem,
    dirty: bool,
    raw_info: Option<Mem>,
    /// 8 empty slots per layer set aside for the GPU to fill during a token (0 = none), mirrored on the device.
    spares: Vec<u64>,
    spares_mem: Mem,
    /// Borrowed slots after the pool's own (index `slots + i` is at `extra[i]`): room the attention cache does not use
    /// yet, given back with `drop_extra` before it is written.
    extra: Vec<u64>,
}

impl Cache {
    pub fn new(gpu: &Gpu, bytes: usize, native_bytes: Option<usize>) -> Res<Cache> {
        let slot_bytes = native_bytes.unwrap_or(SLOT);
        let slots = (bytes / slot_bytes).max(64);
        if native_bytes.is_some() && slots < 2 * 768 {
            return Err("native expert cache cannot fit two complete layers".into());
        }
        let mut repack = HashMap::new();
        for (kind, name) in [(Kind::Iq2Xxs, "iq2_xxs"), (Kind::Iq2Xs, "iq2_xs"), (Kind::Iq3Xxs, "iq3_xxs"), (Kind::Iq3S, "iq3_s"), (Kind::Iq2S, "iq2_s"), (Kind::Iq1M, "iq1_m")] {
            repack.insert(kind, gpu.kernel(&format!("repack_{name}"))?);
        }
        Ok(Cache {
            mem: Mem::new(slots * slot_bytes)?,
            slot_bytes,
            offsets: Vec::new(),
            native: native_bytes.is_some(),
            slots,
            main: if crate::flags::has("ADA_SINGLE_BUFFER") { Lane::new(Stream::main())? } else { Lane::double(Stream::main())? },
            ahead: if crate::flags::has("ADA_SINGLE_BUFFER") { Lane::new(Stream::side()?)? } else { Lane::double(Stream::side()?)? },
            ahead_done: Event::new()?,
            miss: Lane::new(Stream::side()?)?,
            miss_done: Event::new()?,
            gate_ready: Event::new()?,
            decode_splits: 0,
            decode_cpu: 0,
            decode_cpu_ns: 0,
            sched_cpu_ema_ns: 0,
            sched_cpu_samples: 0,
            sched_layer_ema_ns: 0,
            sched_layer_samples: 0,
            sched_last_land: None,
            sched_prev_cpu: false,
            sched_offload: false,
            sched_two: false,
            sched_probe: 0,
            prefetched: 0,
            pf_requested: 0,
            pf_transferred: 0,
            pf_used: 0,
            pf_wasted: 0,
            pf_bytes: 0,
            pf_budget_cut: 0,
            pf_pending: Vec::new(),
            source: None,
            pin_at: Vec::new(),
            files: Vec::new(),
            file_maps: Vec::new(),
            file_stage: None,
            file_half: 0,
            file_bytes: 0,
            miss_buf: Vec::with_capacity(64),
            file_buf: Vec::with_capacity(64),
            repack,
            held: vec![NONE; 40 * 3 * 256],
            owner: vec![None; slots],
            used: vec![0; slots],
            often: vec![0; 40 * 3 * 256],
            owner_id: vec![0; slots],
            long_refill: Vec::new(),
            rng: 0x9E37_79B9_7F4A_7C15,
            bonus: crate::flags::var("ADA_BONUS").and_then(|v| v.parse().ok()).unwrap_or(640),
            clock: 0,
            evictions: 0,
            transfer_bytes: 0,
            union_experts: 0,
            unions: 0,
            hits: 0,
            misses: 0,
            lent: 0,
            protected: vec![false; slots],
            protecting: false,
            table: vec![0; 40 * 3 * 256],
            table_mem: Mem::new(40 * 3 * 256 * 8)?,
            dirty: true,
            raw_info: None,
            spares: vec![0; 40 * 8],
            spares_mem: Mem::new(40 * 8 * 8)?,
            extra: Vec::new(),
        })
    }

    /// The slot holding (layer, matrix, expert), if it is cached.
    fn slot_of(&self, key: (u32, u32, u32)) -> Option<usize> {
        let s = self.held[key_index(key)];
        (s != NONE).then_some(s as usize)
    }

    /// The device address of a slot.
    fn addr(&self, slot: usize) -> u64 {
        if slot < self.slots { self.mem.ptr + self.offset(slot) as u64 } else { self.extra[slot - self.slots] }
    }

    fn offset(&self, s: usize) -> usize {
        self.offsets.get(s).copied().unwrap_or(s * self.slot_bytes)
    }

    fn capacity(&self, s: usize) -> usize {
        if self.offsets.is_empty() || s >= self.slots { self.slot_bytes }
        else { self.offsets[s+1] - self.offsets[s] }
    }

    /// The slot at a device address `addr` returned.
    fn slot_at(&self, at: u64) -> usize {
        let end = self.mem.ptr + self.mem.bytes as u64;
        if (self.mem.ptr..end).contains(&at) {
            { let off = (at-self.mem.ptr) as usize; if self.offsets.is_empty() { off / self.slot_bytes } else { self.offsets.binary_search(&off).expect("slot address") } }
        } else {
            self.slots + self.extra.iter().position(|&a| a == at).expect("a borrowed slot")
        }
    }

    /// Own slots and borrowed ones.
    fn total(&self) -> usize {
        self.slots + self.extra.len()
    }

    /// The size of one slot.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Takes `addrs` (each `slot_bytes` of device memory, unused until `drop_extra`) as extra, empty slots.
    pub fn add_extra(&mut self, addrs: &[u64]) {
        assert!(self.extra.is_empty());
        self.extra.extend_from_slice(addrs);
        let n = self.total();
        self.owner.resize(n, None);
        self.owner_id.resize(n, 0);
        self.used.resize(n, 0);
        self.protected.resize(n, false);
    }

    /// Empties the borrowed slots and gives them back, once nothing on the GPU can still use them.
    pub fn drop_extra(&mut self, gpu: &Gpu) -> Res<()> {
        if self.extra.is_empty() {
            return Ok(());
        }
        gpu.sync()?;
        self.release_spares();
        for s in self.slots..self.total() {
            self.detach(s);
        }
        self.extra.clear();
        let n = self.slots;
        self.owner.truncate(n);
        self.owner_id.truncate(n);
        self.used.truncate(n);
        self.protected.truncate(n);
        Ok(())
    }

    /// Own slots not lent to prompt buffers.
    pub fn usable(&self) -> usize {
        self.slots - self.lent
    }

    /// How many slots are borrowed.
    pub fn extra(&self) -> usize {
        self.extra.len()
    }

    /// Lends the last slots of the pool, emptied, as `bytes` of plain memory until `give_back`.
    pub fn lend(&mut self, bytes: usize) -> Res<u64> {
        self.give_back();
        self.release_spares();
        if bytes > self.lendable() { return Err("prompt exceeds lendable expert memory".into()); }
        let k = if self.offsets.is_empty() { bytes.div_ceil(self.slot_bytes) } else {
            self.slots + 1 - self.offsets.partition_point(|&off| off <= self.mem.bytes - bytes)
        };
        if k > self.lendable_slots() {
            return Err("the expert cache is too small to lend the prompt buffers".into());
        }
        for s in self.slots - k..self.slots {
            self.detach(s);
            // Never chosen while lent: only slots used before the current lookup group are.
            self.used[s] = u64::MAX;
        }
        self.lent = k;
        Ok(self.mem.ptr + self.offset(self.slots-k) as u64)
    }

    pub(crate) fn startup_cache(&self) -> StartupCache {
        debug_assert!(self.extra.is_empty() && self.lent == 0 && self.spares.iter().all(|&p| p == 0));
        StartupCache {
            owner: self.owner.clone(), used: self.used.clone(), often: self.often.clone(),
            clock: self.clock, rng: self.rng,
        }
    }

    /// Control for full isolation. Keep the actual slot contents and all address
    /// mappings, but reset eviction history to the startup state (all ages zero).
    pub(crate) fn restore_policy(&mut self, gpu: &Gpu, saved: StartupCache) -> Res<()> {
        if self.lent != 0 || !self.extra.is_empty() || saved.owner.len() != self.slots {
            return Err("expert cache still borrowed after startup".into());
        }
        gpu.sync()?;
        self.release_spares();
        self.restore_history(saved);
        Ok(())
    }

    fn restore_history(&mut self, saved: StartupCache) {
        for (key, id) in self.owner.iter().zip(&mut self.owner_id) {
            if key.is_none() { *id = 0; }
        }
        self.used = saved.used;
        self.often = saved.often;
        self.clock = saved.clock;
        self.rng = saved.rng;
    }

    /// Discard synthetic warm-up traffic without reloading unchanged expert matrices.
    /// The caller has returned KV loans and prompt scratch. Restore the physical
    /// slot order too, since eviction samples slot numbers with a seeded RNG.
    pub(crate) fn restore_startup<'m>(&mut self, gpu: &Gpu, model: &'m Model, saved: StartupCache,
        tensor: impl Fn(usize, usize) -> &'m Tensor) -> Res<usize> {
        if self.lent != 0 || !self.extra.is_empty() || saved.owner.len() != self.slots {
            return Err("expert cache still borrowed after startup".into());
        }
        gpu.sync()?;
        self.release_spares();
        let mut copies = Vec::new();
        // Detach every displaced key before reattaching any (slots may have swapped).
        for (slot, &key) in saved.owner.iter().enumerate() {
            if self.owner[slot] == key { continue; }
            self.detach(slot);
            if let Some((il, m, e)) = key {
                let (l, j) = (il as usize, m as usize);
                let t = tensor(l, j);
                let (p, n) = self.raw(model, t, l, j, e as usize);
                copies.push((t.kind, p as usize, n, self.addr(slot)));
            }
        }
        let count = copies.len();
        if count > 0 {
            self.transfer(gpu, MAIN, &mut copies)?;
            gpu.sync()?;
        }
        for (slot, &key) in saved.owner.iter().enumerate() {
            if let Some(k) = key {
                if self.owner[slot].is_none() { self.attach(k, slot); }
            }
        }
        self.restore_history(saved);
        Ok(count)
    }

    /// Long prompts already pay for a refill. Target the saved decode profile
    /// directly, avoiding a separate restoration after synthetic warm-up.
    pub fn holding(&self, long_prompt: bool) -> Vec<(u32, u32, u32)> {
        if long_prompt && !self.long_refill.is_empty() {
            return self.long_refill.clone();
        }
        self.owner[..self.slots - self.lent].iter().chain(&self.owner[self.slots..]).flatten().copied().collect()
    }

    /// Brings back those of `keys` that are no longer cached, into empty slots first and then the least recently used
    /// ones that hold none of them. Waits for the copies.
    pub fn refill<'m>(&mut self, gpu: &Gpu, model: &'m Model, keys: &[(u32, u32, u32)], tensor: impl Fn(usize, usize) -> &'m Tensor) -> Res<usize> {
        let want: std::collections::HashSet<_> = keys.iter().copied().collect();
        let mut victims: Vec<usize> = (0..self.slots - self.lent).chain(self.slots..self.total()).filter(|&s| self.owner[s].is_none_or(|o| !want.contains(&o))).collect();
        victims.sort_by_key(|&s| (self.owner[s].is_some(), self.used[s]));
        let lost: Vec<(u32, u32, u32)> = keys.iter().filter(|k| self.slot_of(**k).is_none()).copied().collect();
        let mut misses = Vec::new();
        let mut pools = std::collections::BTreeMap::<usize,Vec<usize>>::new();
        for slot in victims.into_iter().rev() { pools.entry(self.capacity(slot)).or_default().push(slot); }
        for key in lost {
            let size = if self.native { tensor(key.0 as usize,key.1 as usize).bytes / 256 } else { self.slot_bytes };
            let Some(slot) = pools.range_mut(size..).find_map(|(_,pool)| pool.pop()) else { continue };
            self.detach(slot);
            self.attach(key, slot);
            self.used[slot] = self.clock;
            let (layer, m, e) = (key.0 as usize, key.1 as usize, key.2 as usize);
            let t = tensor(layer, m);
            let (p, n) = self.raw(model, t, layer, m, e);
            misses.push((t.kind, p as usize, n, self.addr(slot)));
        }
        let n = misses.len();
        self.transfer(gpu, MAIN, &mut misses)?;
        gpu.sync()?;
        Ok(n)
    }

    /// Slots that may be lent: all but what two layers' experts need to stream through (2048), or half the cache if
    /// it is small.
    fn lendable_slots(&self) -> usize {
        let reserve = crate::flags::var("ADA_LEND_RESERVE").and_then(|v| v.parse::<usize>().ok()).unwrap_or(2048).clamp(256, 2048);
        self.slots - reserve.min((self.mem.bytes / self.slot_bytes) / 2)
    }

    /// Bytes `lend` would give.
    pub fn lendable(&self) -> usize {
        self.mem.bytes - self.offset(self.slots - self.lendable_slots())
    }

    pub fn give_back(&mut self) {
        for s in self.slots - self.lent..self.slots {
            self.used[s] = 0;
        }
        self.lent = 0;
        self.protected.fill(false);
        self.protecting = false;
    }

    /// (ADA_PROTECT=1; measured no gain: eviction already favours popular experts.) For the rest of the prompt: protects the most valuable cached matrices, leaving at least `stream` slots (empty
    /// or least valuable) for the prompt to pass the other experts through. Ends with `give_back`.
    pub fn protect_for_prompt(&mut self, stream: usize) {
        if self.protecting || !crate::flags::has("ADA_PROTECT") {
            return;
        }
        self.protecting = true;
        let usable = self.slots - self.lent;
        if usable <= stream + 256 {
            return;
        }
        let mut held: Vec<(u64, usize)> = (0..usable)
            .filter(|&s| self.owner[s].is_some())
            .map(|s| (self.used[s] + self.bonus * u64::from(self.often[self.owner_id[s] as usize].min(64)), s))
            .collect();
        let free_needed = stream.saturating_sub(usable - held.len());
        held.sort_unstable_by_key(|h| h.0);
        for &(_, s) in held.iter().skip(free_needed) {
            self.protected[s] = true;
        }
    }

    /// How often each expert matrix has been used, for `warm` in a later run.
    pub fn save_profile(&self, path: &std::path::Path) -> Res<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        // merged with the saved profile (less an eighth), so that a short session does not wipe out what longer ones learnt
        let old: Vec<u32> = std::fs::read(path).ok().filter(|b| b.len() == self.often.len() * 4).map_or_else(Vec::new, |b| b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        let merged: Vec<u32> = self.often.iter().enumerate().map(|(i, &v)| v.saturating_add(old.get(i).map_or(0, |o| o - o / 8))).collect();
        let bytes: Vec<u8> = merged.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    /// Fills the empty cache with the most used expert matrices of an earlier run. `tensor(layer, matrix)` gives the
    /// expert tensor. Returns how many were loaded.
    pub fn warm<'m>(&mut self, gpu: &Gpu, model: &'m Model, path: &std::path::Path, tensor: impl Fn(usize, usize) -> &'m Tensor) -> Res<usize> {
        let Ok(bytes) = std::fs::read(path) else { return Ok(0) };
        if bytes.len() != self.often.len() * 4 {
            return Ok(0);
        }
        for (o, b) in self.often.iter_mut().zip(bytes.chunks_exact(4)) {
            *o = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        }
        let mut order: Vec<usize> = (0..self.often.len()).filter(|&i| self.often[i] > 0).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.often[i]));
        // "warm" reproduces the original warm list. "full" spends the
        // remaining tenth on complete gate/up/down groups instead of retaining
        // whichever matrices happened to be in the final prompt layers.
        let mut warm_count = self.slots * 9 / 10;
        if self.native && self.slot_bytes == 860160 && crate::flags::is("ADA_XL_SLOTS", "1")
            && !crate::flags::has("ADA_GPU_ROUTE") && self.slots >= 2304 && order.len() >= self.slots {
            // Prompt scratch borrows the tail. Keep the first 2048 slots large
            // enough for any layer, including two overlapping transfer stages.
            let mut offsets = vec![0];
            let mut end = 0;
            for (s,&id) in order.iter().enumerate() {
                let bytes = if s < 2048 { self.slot_bytes } else { tensor(id/768,id/256%3).bytes / 256 };
                if end + bytes > self.mem.bytes * 9 / 10 { break; }
                end += bytes;
                offsets.push(end);
            }
            warm_count = offsets.len()-1;
            while end + self.slot_bytes <= self.mem.bytes { end += self.slot_bytes; offsets.push(end); }
            *offsets.last_mut().unwrap() = self.mem.bytes;
            self.slots = offsets.len()-1;
            self.offsets = offsets;
            self.owner.resize(self.slots,None);
            self.owner_id.resize(self.slots,0);
            self.used.resize(self.slots,0);
            self.protected.resize(self.slots,false);
            eprintln!("XL mixed-size slots: {} slots, {warm_count} warm matrices",self.slots);
        }
        match crate::flags::var("ADA_LONG_REFILL") {
            Some("warm") => {
                self.long_refill = order.iter().take(warm_count).map(|&i| {
                    ((i / 768) as u32, ((i / 256) % 3) as u32, (i % 256) as u32)
                }).collect();
            }
            Some("full") => {
                let mut groups = Vec::new();
                for (layer, uses) in self.often.chunks_exact(768).enumerate() {
                    for e in 0..256 {
                        let count = uses[e].min(uses[e + 256]).min(uses[e + 512]);
                        if count > 0 { groups.push((std::cmp::Reverse(count), layer as u32, e as u32)); }
                    }
                }
                groups.sort_unstable();
                if groups.len() * 3 >= warm_count {
                    self.long_refill = groups.into_iter().take(self.slots / 3)
                        .flat_map(|(_, l, e)| [(l, 0, e), (l, 1, e), (l, 2, e)]).collect();
                }
            }
            _ => {}
        }
        if !self.long_refill.is_empty() {
            eprintln!("long prompt refill profile has {} expert matrices", self.long_refill.len());
        }
        // The counts choose what to load; as live popularity they would pin these experts against the new conversation.
        self.often.iter_mut().for_each(|v| *v = 0);
        // Leave a tenth of the cache for what the conversation brings.
        order.truncate(warm_count);
        let mut misses = Vec::new();
        for (slot, &id) in order.iter().enumerate() {
            let (layer, m, e) = (id / 768, (id / 256) % 3, id % 256);
            let t = tensor(layer, m);
            self.attach((layer as u32, m as u32, e as u32), slot);
            let (p, n) = self.raw(model, t, layer, m, e);
            misses.push((t.kind, p as usize, n, self.addr(slot)));
        }
        let n = misses.len();
        self.transfer(gpu, MAIN, &mut misses)?;
        gpu.sync()?;
        Ok(n)
    }

    /// Puts `key` into `slot` (which must be free), keeping the device table in step.
    fn attach(&mut self, key: (u32, u32, u32), slot: usize) {
        let id = ((key.0 * 3 + key.1) * 256 + key.2) as usize;
        self.held[key_index(key)] = slot as u32;
        self.owner[slot] = Some(key);
        self.owner_id[slot] = id as u32;
        self.table[id] = self.addr(slot);
        self.dirty = true;
    }

    fn mark_pf_hit(&mut self, slot: usize) {
        if self.pf_pending.is_empty() { return; }
        let Some(key) = self.owner.get(slot).copied().flatten() else { return };
        if let Some(i) = self.pf_pending.iter().position(|&k| k == key) {
            self.pf_pending.swap_remove(i);
            self.pf_used += 1;
        }
    }

    /// Empties `slot`.
    fn detach(&mut self, slot: usize) {
        if let Some(old) = self.owner[slot].take() {
            if let Some(i) = self.pf_pending.iter().position(|&k| k == old) {
                self.pf_pending.swap_remove(i);
                self.pf_wasted += 1;
            }
            self.evictions += 1;
            self.held[key_index(old)] = NONE;
            self.table[((old.0 * 3 + old.1) * 256 + old.2) as usize] = 0;
            self.dirty = true;
        }
    }

    /// (device table of packed slots, device table of original blocks), once every expert is in page-locked RAM.
    pub fn routing_tables(&self) -> Option<(u64, u64)> {
        self.raw_info.as_ref().map(|r| (self.table_mem.ptr, r.ptr))
    }

    /// Sends the slot table to the device if it changed (queued on the main stream, ahead of later work).
    pub fn upload_table(&mut self, gpu: &Gpu) -> Res<()> {
        if self.dirty {
            let table = std::mem::take(&mut self.table);
            let r = self.main.ring.send(gpu, self.table_mem.ptr, &table);
            self.table = table;
            r?;
            self.dirty = false;
        }
        Ok(())
    }

    /// Before a token routed on the GPU: every layer gets 8 empty spare slots, and the device gets the tables.
    pub fn prepare_token(&mut self, gpu: &Gpu) -> Res<()> {
        self.clock += 1;
        for i in 0..self.spares.len() {
            if self.spares[i] != 0 {
                continue;
            }
            let Some(slot) = self.victim() else { break };
            self.detach(slot);
            // reserved: never picked again until filled
            self.used[slot] = u64::MAX;
            self.spares[i] = self.addr(slot);
        }
        let spares = std::mem::take(&mut self.spares);
        let r = self.main.ring.send(gpu, self.spares_mem.ptr, &spares);
        self.spares = spares;
        r?;
        self.upload_table(gpu)
    }

    pub fn repacker(&self, kind: Kind) -> Res<&Kernel> {
        self.repack.get(&kind).ok_or_else(|| format!("no repacker for {kind:?}").into())
    }

    pub fn spares_ptr(&self) -> u64 {
        self.spares_mem.ptr
    }

    /// Drops the spare slots (before slots are lent out).
    pub fn release_spares(&mut self) {
        for i in 0..self.spares.len() {
            if self.spares[i] != 0 {
                let slot = self.slot_at(self.spares[i]);
                self.used[slot] = 0;
                self.spares[i] = 0;
            }
        }
    }

    /// After a token routed on the GPU: `ids` holds each layer's 8 experts, `took` the spare slots the GPU filled (per
    /// layer 8 keys as m * 256 + e, then at 320 the count per layer). Only bookkeeping: the GPU already moved the data.
    pub fn record_token(&mut self, ids: &[i32], took: &[i32]) {
        self.clock += 1;
        for (il, layer) in ids.chunks_exact(8).enumerate() {
            let filled = took[320 + il].clamp(0, 8) as usize;
            for j in 0..filled {
                let code = took[il * 8 + j] as u32;
                let key = (il as u32, code / 256, code % 256);
                let slot = self.slot_at(self.spares[il * 8 + j]);
                self.spares[il * 8 + j] = 0;
                // the device table already points here
                let id = (il * 3) as usize * 256 + code as usize;
                self.held[key_index(key)] = slot as u32;
                self.owner[slot] = Some(key);
                self.owner_id[slot] = id as u32;
                self.table[id] = self.addr(slot);
                self.misses += 1;
            }
            // a spare taken leaves the later spares of the layer in place: move them to the front
            let rest: Vec<u64> = self.spares[il * 8..il * 8 + 8].iter().copied().filter(|&p| p != 0).collect();
            for j in 0..8 {
                self.spares[il * 8 + j] = rest.get(j).copied().unwrap_or(0);
            }
            for m in 0..3 {
                for &e in layer {
                    let e = e as usize;
                    self.often[(il * 3 + m) * 256 + e] += 1;
                    if let Some(slot) = self.slot_of((il as u32, m as u32, e as u32)) {
                        self.used[slot] = self.clock;
                        self.hits += 1;
                    }
                }
            }
        }
        // hits above also counted the experts filled this token: take them back out
        let filled: u64 = (0..40).map(|il| took[320 + il].clamp(0, 8) as u64).sum();
        self.hits -= filled;
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// A slot to reuse: the least valuable of a random sample, skipping slots in use since `begin`.
    fn victim(&mut self) -> Option<usize> { self.victim_for(self.slot_bytes) }

    fn victim_for(&mut self, need: usize) -> Option<usize> {
        let mut best: Option<(u64, usize)> = None;
        for _ in 0..48 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            let s = (self.rng >> 11) as usize % self.total();
            if self.used[s] >= self.clock || self.protected[s] || self.capacity(s) < need {
                continue;
            }
            let value = self.used[s] + self.bonus * u64::from(self.often[self.owner_id[s] as usize].min(64));
            if best.is_none_or(|b| value < b.0) {
                best = Some((value, s));
            }
        }
        // Nearly everything sampled was in use: fall back to a full scan for any free slot.
        best.map(|b| b.1).or_else(|| (0..self.total()).find(|&s| self.used[s] < self.clock && !self.protected[s] && self.capacity(s) >= need))
    }

    /// Starts a group of lookups: no slot returned from here on is evicted until the next call to this.
    pub fn begin(&mut self) {
        // Nothing in the main stream may read or overwrite a slot before its fetch-ahead has landed.
        let _ = self.ahead_done.wait_in(&Stream::main());
        self.clock += 1;
        // Old popularity fades, so the cache follows the conversation.
        if decay_every() > 0 && self.clock % decay_every() == 0 {
            self.often.iter_mut().for_each(|v| *v /= 2);
        }
    }

    /// Device addresses of the slots holding `ids` of the layer's three expert tensors (gate, up, down), loading what is
    /// missing. Nothing handed out since the last `begin` is evicted.
    pub fn get_layer(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize; 8]) -> Res<[[u64; 8]; 3]> {
        // the per-layer miss list reuses one buffer (no allocation per layer of every token)
        let mut misses = std::mem::take(&mut self.miss_buf);
        misses.clear();
        let out = self.lookup(model, layer, tensors, ids, &mut misses);
        let sent = out.is_ok().then(|| self.transfer(gpu, MAIN, &mut misses));
        self.miss_buf = misses;
        if let Some(r) = sent { r?; }
        out
    }

    /// As `get_layer`, but what is missing comes in beside the main stream: returns the slots and a mask of the
    /// entries (of 8) with a matrix still on its way. The main stream must `wait_misses` before reading those.
    /// Entries in `skip` are left out (computed elsewhere): no lookup, no transfer, not in the mask.
    pub fn get_layer_split(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize; 8], skip: u8, pipeline: bool) -> Res<([[u64; 8]; 3], u8)> {
        let mut misses = std::mem::take(&mut self.miss_buf);
        misses.clear();
        let r = self.layer_split(gpu, model, layer, tensors, ids, skip, pipeline, &mut misses);
        self.miss_buf = misses;
        r
    }

    fn layer_split(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize; 8], skip: u8, pipeline: bool,
                   misses: &mut Vec<(Kind, usize, usize, u64)>) -> Res<([[u64; 8]; 3], u8)> {
        let mut out = [[0; 8]; 3];
        let mut mask = 0u8;
        let mut gate_end = 0;
        for m in 0..3 {
            if m == 2 { gate_end = misses.len(); }
            for (i, &id) in ids.iter().enumerate() {
                if skip & (1 << i) != 0 { continue; }
                let before = misses.len();
                out[m][i] = self.lookup_key(model, layer, m, tensors[m], id, misses)?;
                if misses.len() != before { mask |= 1 << i; }
            }
        }
        if misses.is_empty() {
            return Ok((out, 0));
        }
        if pipeline {
            // A hit in the gate/up pair needs no transfer, even if its down matrix missed.
            let (gu, down) = misses.split_at_mut(gate_end);
            if !gu.is_empty() { self.transfer(gpu, MISS, gu)?; }
            self.gate_ready.record(&self.miss.stream)?;
            if !down.is_empty() { self.transfer(gpu, MISS, down)?; }
            self.decode_splits += 1;
        } else {
            self.transfer(gpu, MISS, misses)?;
        }
        self.miss_done.record(&self.miss.stream)?;
        Ok((out, mask))
    }

    pub fn wait_gate(&self) -> Res<()> {
        self.gate_ready.wait_in(&Stream::main())
    }

    fn cold_absent(&self, layer: usize, ids: &[usize; 8]) -> ([usize; 8], usize, usize) {
        let mut list = [0usize; 8];
        let mut count = 0;
        let mut missing = 0;
        let Some((_, starts)) = &self.source else { return (list, 0, 0) };
        for (i, &e) in ids.iter().enumerate() {
            let absent = (0..3).filter(|&m| self.slot_of((layer as u32, m as u32, e as u32)).is_none()).count();
            missing += absent;
            if absent != 3 { continue; }
            let pinned = (0..3).all(|m| {
                let t = layer * 3 + m;
                t < starts.len() || self.pin_at.get(t * 256 + e).is_some_and(|&p| p != u64::MAX)
            });
            if pinned {
                list[count] = i;
                count += 1;
            }
        }
        list[..count].sort_by_key(|&i| (self.popularity(layer, ids[i]), std::cmp::Reverse(i)));
        (list, count, missing)
    }

    /// Offload a cold, entirely absent expert only when enough other transfers
    /// remain to overlap CPU work. Keep partial hits and frequent experts on GPU.
    pub fn cpu_candidate(&self, layer: usize, ids: &[usize; 8], min_matrices: usize) -> u8 {
        let (list, count, missing) = self.cold_absent(layer, ids);
        if count == 0 || missing < min_matrices { return 0; }
        1 << list[0]
    }

    /// P19: bounded online cost model for selecting one or two cold experts for CPU offload during single-token
    /// decode. CPU and GPU-only layer times are smoothed separately and the number of offloaded experts follows
    /// the predicted max(overlapped CPU, GPU) completion time with hysteresis.
    pub fn adaptive_candidates(&mut self, layer: usize, ids: &[usize; 8], min_matrices: usize) -> u8 {
        let (list, count, missing) = self.cold_absent(layer, ids);
        if count == 0 || missing < min_matrices {
            self.sched_two = false;
            return 0;
        }
        let warm = self.sched_layer_samples >= 4 && self.sched_cpu_samples >= 2 && self.sched_layer_ema_ns > 0;
        if !warm {
            self.sched_offload = true;
            return 1 << list[0];
        }
        let cpu = self.sched_cpu_ema_ns as u128;
        let gpu = self.sched_layer_ema_ns as u128;
        // Hysteresis: start offloading below 45% of a GPU-only layer, stop above 60%.
        if self.sched_offload {
            if cpu * 100 > gpu * 60 { self.sched_offload = false; }
        } else if cpu * 100 <= gpu * 45 {
            self.sched_offload = true;
        }
        if !self.sched_offload {
            self.sched_two = false;
            // Bounded exploration: if the CPU was too slow earlier, retry one offload every 32 candidate layers
            // so a faster CPU state (or a stale warm-up sample) can re-enable the scheduler.
            self.sched_probe = self.sched_probe.wrapping_add(1);
            if self.sched_probe >= 32 {
                self.sched_probe = 0;
                return 1 << list[0];
            }
            return 0;
        }
        self.sched_probe = 0;
        // A second expert is added below 40% for two CPU jobs, dropped above 52%, if allowed.
        static TWO_UP: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
        static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let two_up = *TWO_UP.get_or_init(|| crate::flags::var("ADA_DECODE_SCHED_TWO").and_then(|v| v.parse().ok()).filter(|n: &u128| (20..=55).contains(n)).unwrap_or(40));
        let max = *MAX.get_or_init(|| crate::flags::var("ADA_DECODE_SCHED_MAX").and_then(|v| v.parse().ok()).filter(|n: &usize| (1..=2).contains(n)).unwrap_or(2));
        let two_on = max >= 2 && count >= 2 && cpu * 200 <= gpu * two_up;
        let two_off = max < 2 || count < 2 || cpu * 200 > gpu * (two_up + 12);
        if two_on { self.sched_two = true; } else if two_off { self.sched_two = false; }
        let mut mask = 1 << list[0];
        if self.sched_two { mask |= 1 << list[1]; }
        mask
    }

    /// P19: one decode layer's landing time; intervals from layers that did not offload update the GPU-only EMA.
    pub fn sample_landing(&mut self, now: std::time::Instant) {
        if let Some(prev) = self.sched_last_land {
            let dt = now.duration_since(prev).as_nanos() as u64;
            if !self.sched_prev_cpu && (50_000..=5_000_000).contains(&dt) {
                let s = dt.clamp(100_000, 3_000_000);
                self.sched_layer_ema_ns = if self.sched_layer_samples == 0 { s } else { (self.sched_layer_ema_ns * 7 + s) / 8 };
                self.sched_layer_samples = self.sched_layer_samples.saturating_add(1).min(1024);
            }
        }
        self.sched_last_land = Some(now);
    }

    /// P19: one offloaded expert's measured CPU wall time. Limit one-sample upward outliers to twice the current
    /// estimate (a preemption or a cold cache fault must not switch the scheduler off); recover downward quickly when
    /// an estimate was stale or the CPU becomes free.
    pub fn sample_cpu(&mut self, ns: u64) {
        let s = ns.clamp(5_000, 3_000_000);
        let old = self.sched_cpu_ema_ns;
        self.sched_cpu_ema_ns = if self.sched_cpu_samples == 0 {
            s
        } else if self.sched_cpu_samples == 1 {
            old.min(s)
        } else if s * 2 < old {
            (old + 3 * s) / 4
        } else {
            let limited = s.min(old.saturating_mul(2).max(20_000)).max(old / 2).max(5_000);
            (old * 7 + limited) / 8
        };
        self.sched_cpu_samples = self.sched_cpu_samples.saturating_add(1).min(1024);
    }

    pub fn note_offloaded(&mut self, used: bool) {
        self.sched_prev_cpu = used;
    }

    /// MTP checks with CPU experts (engine/hybrid.rs): the slots of expert `e`'s three matrices when all are in VRAM,
    /// counted as hits and kept until the next `begin`; None (nothing changed) when any is missing.
    pub fn hit_expert(&mut self, layer: usize, e: usize) -> Option<[u64; 3]> {
        let mut slots = [0usize; 3];
        for (m, s) in slots.iter_mut().enumerate() {
            *s = self.slot_of((layer as u32, m as u32, e as u32))?;
        }
        let mut out = [0u64; 3];
        for m in 0..3 {
            self.used[slots[m]] = self.clock;
            self.often[(layer * 3 + m) * 256 + e] += 1;
            out[m] = self.addr(slots[m]);
        }
        for s in slots { self.mark_pf_hit(s); }
        self.hits += 3;
        Some(out)
    }

    /// An expert computed outside the GPU: counted as used (popularity) and as three misses.
    pub fn note_elsewhere(&mut self, layer: usize, e: usize) {
        for m in 0..3 {
            self.often[(layer * 3 + m) * 256 + e] += 1;
        }
        self.misses += 3;
    }

    /// Slots for `ids` (all three matrices each), what is missing assigned but not sent yet (`send_split` sends it on
    /// the miss lane beside the main stream; join with `wait_misses`). As `get_union_split`: the caller has waited for
    /// the layer's router read.
    pub fn assign_split(&mut self, model: &Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize]) -> Res<(Vec<[u64; 3]>, Vec<(Kind, usize, usize, u64)>)> {
        let mut misses = Vec::new();
        let mut out = Vec::with_capacity(ids.len());
        for &e in ids {
            let mut s = [0u64; 3];
            for (m, t) in tensors.iter().enumerate() {
                s[m] = self.lookup_key(model, layer, m, t, e, &mut misses)?;
            }
            out.push(s);
        }
        Ok((out, misses))
    }

    /// The copies of what `assign_split` found missing, on the miss lane (join with `wait_misses`).
    pub fn send_split(&mut self, gpu: &Gpu, mut misses: Vec<(Kind, usize, usize, u64)>) -> Res<()> {
        if !misses.is_empty() {
            self.ahead_done.wait_in(&self.miss.stream)?;
            crate::cuda::timeline_mark(11, &self.miss.stream);
            self.transfer(gpu, MISS, &mut misses)?;
            crate::cuda::timeline_mark(12, &self.miss.stream);
            self.miss_done.record(&self.miss.stream)?;
        }
        Ok(())
    }

    /// How often expert `e` of a layer has been asked for lately (its gate matrix's count).
    pub fn popularity(&self, layer: usize, e: usize) -> u32 {
        self.often[layer * 3 * 256 + e]
    }

    /// Whether all three matrices of expert `e` of a layer are in VRAM.
    pub fn is_cached(&self, layer: usize, e: usize) -> bool {
        (0..3).all(|m| self.slot_of((layer as u32, m as u32, e as u32)).is_some())
    }

    /// Makes the main stream wait for the last `get_layer_split`'s transfers.
    pub fn wait_misses(&self) -> Res<()> {
        self.miss_done.wait_in(&Stream::main())
    }

    /// The same for many tokens at once (prompt processing): every miss of the layer is fetched in a few large transfers.
    pub fn get_block(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], routes: &[[usize; 8]]) -> Res<Vec<[[u64; 8]; 3]>> {
        let mut misses = Vec::new();
        let out = routes.iter().map(|ids| self.lookup(model, layer, tensors, ids, &mut misses)).collect::<Res<Vec<_>>>()?;
        self.transfer(gpu, MAIN, &mut misses)?;
        Ok(out)
    }

    /// For speculative batches, start transfers on the decode miss lane.
    /// The caller has synchronized the router read, so all earlier uses of
    /// these slots on the main stream are complete. Join before using misses.
    pub fn get_union_split(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3],
                           routes: &[[usize; 8]], pending: &mut Vec<u64>) -> Res<Vec<[[u64; 8]; 3]>> {
        let mut misses = Vec::new();
        let out = routes.iter().map(|ids| self.lookup(model, layer, tensors, ids, &mut misses)).collect::<Res<Vec<_>>>()?;
        if !misses.is_empty() {
            pending.extend(misses.iter().map(|m| m.3));
            self.ahead_done.wait_in(&self.miss.stream)?;
            self.transfer(gpu, MISS, &mut misses)?;
            self.miss_done.record(&self.miss.stream)?;
        }
        Ok(out)
    }

    /// As `get_union_split` in two halves, so the caller can launch the cached experts' work before the CPU spends
    /// time queueing copies: the lookups (misses remembered, their slots in `pending`), then `send_deferred`, which
    /// must follow before the next lookup of any kind.
    pub fn get_union_deferred(&mut self, model: &Model, layer: usize, tensors: [&Tensor; 3],
                              routes: &[[usize; 8]], pending: &mut Vec<u64>) -> Res<Vec<[[u64; 8]; 3]>> {
        let mut misses = std::mem::take(&mut self.miss_buf);
        misses.clear();
        let out = routes.iter().map(|ids| self.lookup(model, layer, tensors, ids, &mut misses)).collect::<Res<Vec<_>>>();
        pending.extend(misses.iter().map(|m| m.3));
        self.miss_buf = misses;
        out
    }

    /// The copies `get_union_deferred` left, on the miss lane (join with `wait_misses`).
    pub fn send_deferred(&mut self, gpu: &Gpu) -> Res<()> {
        let mut misses = std::mem::take(&mut self.miss_buf);
        let r = if misses.is_empty() { Ok(()) } else {
            self.ahead_done.wait_in(&self.miss.stream)
                .and_then(|()| self.transfer(gpu, MISS, &mut misses))
                .and_then(|()| self.miss_done.record(&self.miss.stream))
        };
        misses.clear();
        self.miss_buf = misses;
        r
    }

    /// Slots of all 256 experts of a layer's three tensors, for prompt blocks large enough to use nearly all of them,
    /// loading what is missing; popularity is left alone. Per expert: gate, up and down.
    pub fn get_all(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3]) -> Res<Vec<[u64; 3]>> {
        let mut misses = Vec::new();
        let mut out = Vec::with_capacity(256);
        for first in (0..256).step_by(8) {
            let ids: [usize; 8] = std::array::from_fn(|i| first + i);
            let s = self.lookup(model, layer, tensors, &ids, &mut misses)?;
            out.extend((0..8).map(|i| [s[0][i], s[1][i], s[2][i]]));
        }
        for m in 0..3 {
            for e in 0..256 {
                self.often[(layer * 3 + m) * 256 + e] -= 1;
            }
        }
        self.transfer(gpu, MAIN, &mut misses)?;
        Ok(out)
    }

    /// Copies the expert tensors into page-locked memory, in parallel: all of them when they fit in `budget` bytes
    /// (GSQ, about 12 GB), else the experts most used per byte by the saved `profile`, one by one.
    pub fn hold_in_ram<'m>(&mut self, model: &'m Model, tensor: impl Fn(usize, usize) -> &'m Tensor, budget: usize,
                           profile: &std::path::Path) -> Res<usize> {
        let mut tensors: Vec<&Tensor> = (0..120).map(|i| tensor(i / 3, i % 3)).collect();
        let whole: usize = tensors.iter().map(|t| (t.offset % 4096 + t.bytes).next_multiple_of(4096)).sum();
        if whole > budget && !crate::flags::is("ADA_PIN_BY", "file") {
            let uses: Option<Vec<u32>> = std::fs::read(profile).ok().filter(|b| b.len() == 120 * 256 * 4)
                .map(|b| b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            if let Some(uses) = uses {
                return self.hold_experts_in_ram(model, &tensors, budget, &uses);
            }
            eprintln!("no expert profile yet at {}: pinning whole expert tensors in file order", profile.display());
        }
        let direct = crate::flags::is("ADA_DIRECT_PIN", "1");
        let mut starts = Vec::with_capacity(120);
        let mut total = 0;
        for t in &tensors {
            // Preserve alignment of the GGUF payload within its first page.
            let head = if direct { t.offset % 4096 } else { 0 };
            if total + (head + t.bytes).next_multiple_of(4096) > budget { break; }
            starts.push(total + head);
            total += (head + t.bytes).next_multiple_of(4096);
        }
        tensors.truncate(starts.len());
        let mut host = Pinned::new(total)?;
        let base = host.as_mut_ptr() as usize;
        use rayon::prelude::*;
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        let files = if direct && base.is_multiple_of(4096) {
            model.paths.iter().map(|p| std::fs::OpenOptions::new().read(true)
                .custom_flags(libc::O_DIRECT).open(p).ok()).collect::<Vec<_>>()
        } else { vec![] };
        let loaded = std::sync::atomic::AtomicUsize::new(0);
        (0..tensors.len()).into_par_iter().for_each(|i| {
            let t = tensors[i];
            if let Some(Some(f)) = files.get(t.file) {
                let head = t.offset % 4096;
                let padded = (head + t.bytes).next_multiple_of(4096);
                let mut done = 0;
                while done < head + t.bytes {
                    let to = base + starts[i] - head + done;
                    let from = t.offset - head + done;
                    let bytes = (padded - done).min(8 << 20);
                    // SAFETY: each worker owns a disjoint, page-rounded part
                    // of host. No device reads occur before this loop joins.
                    let got = unsafe { libc::pread(f.as_raw_fd(), to as *mut libc::c_void, bytes, from as libc::off_t) };
                    if got <= 0 { break; }
                    done += got as usize;
                }
                if done >= head + t.bytes {
                    loaded.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return;
                }
            }
            // Filesystems and drivers can refuse direct I/O into pinned pages.
            // Overwrite even a partially read tensor in that case.
            let d = model.data(t);
            for (k, c) in d.chunks(16 << 20).enumerate() {
                // SAFETY: each tensor has its own stretch of the allocation.
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (base + starts[i] + k * (16 << 20)) as *mut u8, c.len()) };
            }
        });
        if direct {
            eprintln!("direct expert reads: {} of {} pinned tensors", loaded.into_inner(), tensors.len());
        }
        // per (layer, matrix): device address of the original blocks, then bytes per expert
        let dev = host.device_ptr()?;
        let mut info = vec![0u64; 240];
        for (i, t) in tensors.iter().enumerate() {
            info[i] = dev + starts[i] as u64;
            info[120 + i] = (t.bytes / t.shape[2]) as u64;
        }
        let m = Mem::new(240 * 8)?;
        m.write(0, &info)?;
        if tensors.len() == 120 { self.raw_info = Some(m); }
        self.source = Some((host, starts));
        Ok(total)
    }

    /// For a model whose experts do not all fit in `budget`: the experts most used per byte (by `uses`, the saved
    /// profile), one by one, into page-locked memory. The rest stay in the mapped file (page cache or SSD). Reads use
    /// direct I/O through an aligned buffer per worker, so the page cache stays free for the experts left in the file.
    fn hold_experts_in_ram(&mut self, model: &Model, all: &[&Tensor], budget: usize, uses: &[u32]) -> Res<usize> {
        let size = |i: usize| all[i / 256].bytes / all[i / 256].shape[2];
        let mut order: Vec<usize> = (0..120 * 256).collect();
        order.sort_by(|&a, &b| (uses[b] as f64 / size(b) as f64).total_cmp(&(uses[a] as f64 / size(a) as f64)));
        let mut chosen = Vec::new();
        let mut total = 0usize;
        for &i in &order {
            let s = size(i).next_multiple_of(4096);
            if total + s <= budget {
                chosen.push((i, total));
                total += s;
            }
        }
        let mut host = Pinned::new(total)?;
        let base = host.as_mut_ptr() as usize;
        use rayon::prelude::*;
        use std::os::{fd::AsRawFd, unix::fs::OpenOptionsExt};
        let files: Vec<Option<std::fs::File>> = model.paths.iter()
            .map(|p| std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p).ok()).collect();
        let largest = (0..120).map(|t| all[t].bytes / all[t].shape[2]).max().unwrap_or(0);
        let direct = std::sync::atomic::AtomicUsize::new(0);
        chosen.par_chunks(32).for_each(|part| {
            // an aligned bounce buffer: the expert's file offset need not be page aligned
            let mut bounce = vec![0u8; largest + 3 * 4096];
            let buf = (bounce.as_mut_ptr() as usize).next_multiple_of(4096) as *mut u8;
            for &(i, at) in part {
                let (t, e, s) = (all[i / 256], i % 256, size(i));
                // SAFETY: each expert owns its own stretch of `host`; nothing on the device reads it before this joins.
                let dst = (base + at) as *mut u8;
                let from = t.offset + e * s;
                let (start, head) = (from & !4095, from & 4095);
                let len = (head + s).next_multiple_of(4096);
                let mut done = 0usize;
                if let Some(Some(f)) = files.get(t.file) {
                    while done < len {
                        // SAFETY: `buf` has room for `len` bytes (largest expert plus two pages of slack).
                        let got = unsafe { libc::pread(f.as_raw_fd(), buf.add(done) as *mut libc::c_void, len - done, (start + done) as libc::off_t) };
                        if got <= 0 { break; }
                        done += got as usize;
                    }
                }
                if done >= head + s {
                    // SAFETY: both ranges hold `s` bytes and do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(buf.add(head), dst, s) };
                    direct.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    let d = &model.data(t)[e * s..(e + 1) * s];
                    // SAFETY: as above.
                    unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), dst, s) };
                }
            }
        });
        let mut pin_at = vec![u64::MAX; 120 * 256];
        let mut covered = 0u64;
        for &(i, at) in &chosen {
            pin_at[i] = at as u64;
            covered += uses[i] as u64;
        }
        let all_uses: u64 = uses.iter().map(|&u| u as u64).sum();
        let all_bytes: usize = (0..120).map(|t| all[t].bytes).sum();
        eprintln!("pinned {} of {} expert matrices by usage ({:.1} of {:.1} GB; {:.1}% of the profiled uses; {} read directly)",
            chosen.len(), 120 * 256, total as f64 / 1e9, all_bytes as f64 / 1e9,
            100.0 * covered as f64 / all_uses.max(1) as f64, direct.into_inner());
        self.pin_at = pin_at;
        self.source = Some((host, Vec::new()));
        // the rest is read from the files by `read_from_files`
        self.files = files;
        self.file_maps = model.map_ranges();
        Ok(total)
    }

    /// The SSD tier: experts left in the file, as (file, offset, bytes, device address), read with parallel direct
    /// I/O into a page-locked staging buffer and copied from there on `which`'s stream. A part of the list that does
    /// not fit the buffer waits for the previous part's copies to finish. A read that direct I/O refuses falls back
    /// to the mapping.
    fn read_from_files(&mut self, which: u8, list: &[(usize, usize, usize, u64)]) -> Res<()> {
        // Two halves: the reads into one overlap the copies out of the other. The copies run on a stream of their own,
        // so a half is free again as soon as its own copies are done (not after the pinned experts' copies queued
        // before them on the lane), and the lane's stream waits for the last of them at the end.
        const STAGE: usize = 128 << 20;
        if list.is_empty() {
            return Ok(());
        }
        if self.file_stage.is_none() {
            self.file_stage = Some((Pinned::new(2 * STAGE)?, [Event::new()?, Event::new()?], Stream::side()?));
        }
        let (files, maps) = (&self.files, &self.file_maps);
        let (stage, halves, copies) = self.file_stage.as_ref().expect("made above");
        let stream = match which {
            MAIN => &self.main.stream,
            AHEAD => &self.ahead.stream,
            _ => &self.miss.stream,
        };
        let mut half = self.file_half;
        let mut bytes = 0u64;
        use rayon::prelude::*;
        use std::os::fd::AsRawFd;
        let mut i = 0;
        while i < list.len() {
            let base = stage.as_ptr() as usize + half * STAGE;
            let done = &halves[half];
            // (file, aligned start, head, bytes, device address, offset in the stage, aligned span)
            let mut part = Vec::new();
            let mut used = 0usize;
            while i < list.len() {
                let (f, off, len, dst) = list[i];
                let start = off & !4095;
                let head = off - start;
                let span = (head + len).next_multiple_of(4096);
                if used + span > STAGE && !part.is_empty() {
                    break;
                }
                if span > STAGE {
                    return Err("an expert is larger than the SSD staging buffer".into());
                }
                part.push((f, start, head, len, dst, used, span));
                used += span;
                i += 1;
            }
            // this half is free once the copies out of it (two parts ago) have finished
            let t0 = std::time::Instant::now();
            done.synchronize()?;
            let t1 = std::time::Instant::now();
            part.par_iter().for_each(|&(f, start, head, len, _, at, span)| {
                let to = (base + at) as *mut u8;
                let mut got = 0usize;
                if let Some(Some(file)) = files.get(f) {
                    while got < span {
                        // SAFETY: each entry owns [at, at + span) of the stage; the stage is idle (synchronized above).
                        let n = unsafe { libc::pread(file.as_raw_fd(), to.add(got) as *mut libc::c_void, span - got, (start + got) as libc::off_t) };
                        if n <= 0 { break; }
                        got += n as usize;
                    }
                }
                if got < head + len {
                    // SAFETY: the mapping covers the expert (it came from it); the stage range is this entry's.
                    unsafe { std::ptr::copy_nonoverlapping((maps[f].0 + start + head) as *const u8, to.add(head), len) };
                }
            });
            let t2 = std::time::Instant::now();
            for &(_, _, head, len, dst, at, _) in &part {
                // SAFETY: the half stays untouched until `done` passes, after these copies.
                unsafe { crate::cuda::copy_direct(dst, (base + at + head) as *const u8, len, copies)? };
            }
            done.record(copies)?;
            bytes += part.iter().map(|p| p.3 as u64).sum::<u64>();
            use std::sync::atomic::Ordering::Relaxed;
            SSD_NS[0].fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
            SSD_NS[1].fetch_add((t2 - t1).as_nanos() as u64, Relaxed);
            SSD_NS[2].fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            SSD_NS[3].fetch_add(part.iter().map(|p| p.3 as u64).sum::<u64>(), Relaxed);
            half ^= 1;
        }
        // the copy stream runs in order: waiting for its last copies covers all of them
        halves[half ^ 1].wait_in(stream)?;
        self.file_half = half;
        self.file_bytes += bytes;
        Ok(())
    }

    /// The file and offset of a pointer into a mapped model file, when the SSD tier is set up.
    fn locate(&self, p: usize) -> Option<(usize, usize)> {
        if self.files.is_empty() {
            return None;
        }
        self.file_maps.iter().position(|&(b, l)| (b..b + l).contains(&p)).map(|f| (f, p - self.file_maps[f].0))
    }

    /// The raw bytes of expert `e` of a tensor.
    pub(crate) fn raw<'m>(&self, model: &'m Model, t: &Tensor, layer: usize, m: usize, e: usize) -> (*const u8, usize) {
        let size = t.bytes / t.shape[2];
        // pinned one by one (hold_experts_in_ram)
        if let (Some((host, _)), Some(&at)) = (&self.source, self.pin_at.get((layer * 3 + m) * 256 + e)) {
            if at != u64::MAX {
                // SAFETY: inside the allocation made by `hold_experts_in_ram`.
                return (unsafe { (host.as_ptr() as *const u8).add(at as usize) }, size);
            }
        }
        match &self.source {
            // SAFETY: inside the allocation made by `hold_in_ram`.
            Some((host, starts)) if layer * 3 + m < starts.len() => (unsafe { (host.as_ptr() as *const u8).add(starts[layer * 3 + m] + e * size) }, size),
            _ => (model.data(t)[e * size..].as_ptr(), size),
        }
    }

    /// Starts fetching a guessed set of experts in the side stream. The next `begin` makes the main stream wait for it.
    pub fn prefetch(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], guess: &[usize]) -> Res<()> {
        self.prefetch_budget(gpu, model, layer, tensors, guess, None)
    }

    fn prefetch_budget(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], guess: &[usize], budget: Option<u64>) -> Res<()> {
        let mut misses = Vec::new();
        let mut queued_bytes = 0u64;
        self.pf_requested += (guess.len() * 3) as u64;
        if let Some(budget) = budget {
            // Whole predicted experts only: a partial gate/up/down set cannot serve the next layer.
            'budget_guess: for &e in guess {
                let mut todo: Vec<(usize, &Tensor, (u32, u32, u32), u64)> = Vec::with_capacity(3);
                let mut need = 0u64;
                for (m, t) in tensors.iter().enumerate() {
                    let key = (layer as u32, m as u32, e as u32);
                    if self.slot_of(key).is_some() { continue; }
                    let bytes = (t.bytes / t.shape[2]) as u64;
                    todo.push((m, t, key, bytes));
                    need += bytes;
                }
                if need == 0 { continue; }
                if queued_bytes + need > budget {
                    self.pf_budget_cut += 1;
                    break;
                }
                for (m, t, key, bytes) in todo {
                    let Some(slot) = self.victim_for(if self.native { t.bytes / 256 } else { self.slot_bytes }) else { break 'budget_guess; };
                    self.detach(slot);
                    self.attach(key, slot);
                    if !self.pf_pending.contains(&key) { self.pf_pending.push(key); }
                    self.used[slot] = self.clock;
                    let (p, n) = self.raw(model, t, layer, m, e);
                    misses.push((t.kind, p as usize, n, self.addr(slot)));
                    queued_bytes += bytes;
                }
            }
        } else {
            'all: for (m, t) in tensors.iter().enumerate() {
                for &e in guess {
                    let key = (layer as u32, m as u32, e as u32);
                    if self.slot_of(key).is_some() {
                        continue;
                    }
                    // Out of room: stop here, but still send what was given slots (they are marked as holding it).
                    let Some(slot) = self.victim_for(if self.native { t.bytes / 256 } else { self.slot_bytes }) else { break 'all };
                    self.detach(slot);
                    self.attach(key, slot);
                    if !self.pf_pending.contains(&key) { self.pf_pending.push(key); }
                    // Recent enough to survive until the layer it was fetched for.
                    self.used[slot] = self.clock;
                    let (p, n) = self.raw(model, t, layer, m, e);
                    misses.push((t.kind, p as usize, n, self.addr(slot)));
                    queued_bytes += (t.bytes / t.shape[2]) as u64;
                }
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        self.prefetched += misses.len() as u64;
        self.pf_transferred += misses.len() as u64;
        self.pf_bytes += queued_bytes;
        self.transfer(gpu, AHEAD, &mut misses)?;
        self.ahead_done.record(&self.ahead.stream)
    }

    /// As `prefetch`, queued behind the last `get_union_split` / `get_layer_split` misses, so those keep the link first.
    /// `budget`: optional bytes cap for this layer's predictions (ADA_PF_BUDGET_KB in check_prefetch).
    pub fn prefetch_after_misses(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], guess: &[usize], budget: Option<u64>) -> Res<()> {
        self.miss_done.wait_in(&self.ahead.stream)?;
        self.prefetch_budget(gpu, model, layer, tensors, guess, budget)
    }

    pub fn pending_prefetch(&self) -> u64 { self.pf_pending.len() as u64 }

    /// Finds or assigns slots; a newly assigned slot is added to `misses` as (matrix, data in the file, slot address).
    fn lookup<'m>(&mut self, model: &'m Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize; 8], misses: &mut Vec<(Kind, usize, usize, u64)>) -> Res<[[u64; 8]; 3]> {
        let mut out = [[0u64; 8]; 3];
        for (m, t) in tensors.iter().enumerate() {
            for (i, &e) in ids.iter().enumerate() {
                out[m][i] = self.lookup_key(model, layer, m, t, e, misses)?;
            }
        }
        Ok(out)
    }

    /// One matrix of `lookup`.
    fn lookup_key(&mut self, model: &Model, layer: usize, m: usize, t: &Tensor, e: usize, misses: &mut Vec<(Kind, usize, usize, u64)>) -> Res<u64> {
        let key = (layer as u32, m as u32, e as u32);
        let id = (layer * 3 + m) * 256 + e;
        self.often[id] += 1;
        if let Some(slot) = self.slot_of(key) {
            self.used[slot] = self.clock;
            self.mark_pf_hit(slot);
            self.hits += 1;
            return Ok(self.addr(slot));
        }
        self.misses += 1;
        // Not one handed out since `begin`; among a random sample the stalest, with credit for being popular.
        let slot = self.victim_for(if self.native { t.bytes / 256 } else { self.slot_bytes }).ok_or("the expert cache is too small for one block")?;
        self.detach(slot);
        self.attach(key, slot);
        self.used[slot] = self.clock;
        let at = self.addr(slot);
        let (p, n) = self.raw(model, t, layer, m, e);
        misses.push((t.kind, p as usize, n, at));
        Ok(at)
    }

    /// Sends the raw blocks of `misses` to the GPU and repacks them into their slots, `STAGED` at a time.
    fn transfer(&mut self, gpu: &Gpu, which: u8, misses: &mut [(Kind, usize, usize, u64)]) -> Res<()> {
        self.transfer_bytes += misses.iter().map(|m| m.2 as u64).sum::<u64>();
        // The wider GGUF formats are already in kernel layout: pinned experts are copied straight from page-locked RAM,
        // the rest come from the SSD tier (parallel direct reads) when it is set up, else through the ring.
        if self.native && !self.files.is_empty() {
            let pinned = self.source.as_ref().map(|(h, _)| {
                let base = h.as_ptr() as usize;
                base..base + h.len()
            });
            let mut from_files = std::mem::take(&mut self.file_buf);
            from_files.clear();
            {
                let stream = match which {
                    MAIN => &self.main.stream,
                    AHEAD => &self.ahead.stream,
                    _ => &self.miss.stream,
                };
                for &(_, p, len, dst) in misses.iter() {
                    if len > self.slot_bytes { return Err("expert exceeds slot".into()); }
                    if pinned.as_ref().is_some_and(|r| r.contains(&p) && len <= r.end - p) {
                        // SAFETY: the cache owns the entire allocation until GPU work is complete.
                        unsafe { crate::cuda::copy_direct(dst, p as *const u8, len, stream)?; }
                        SSD_NS[4].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
                    } else if let Some((f, off)) = self.locate(p) {
                        from_files.push((f, off, len, dst));
                    } else {
                        return Err("an expert is neither pinned nor in a mapped model file".into());
                    }
                }
            }
            let r = self.read_from_files(which, &from_files);
            self.file_buf = from_files;
            return r;
        }
        let lane = match which {
            MAIN => &mut self.main,
            AHEAD => &mut self.ahead,
            _ => &mut self.miss,
        };
        // The wider GGUF formats are already in kernel layout. A partial
        // pin keeps the first layers resident. Stage pageable tails via the ring.
        if self.native {
            let pinned = self.source.as_ref().map(|(h, _)| {
                let base = h.as_ptr() as usize;
                base..base + h.len()
            });
            for &(_, p, len, dst) in misses.iter() {
                if len > self.slot_bytes { return Err("expert exceeds slot".into()); }
                if pinned.as_ref().is_some_and(|r| r.contains(&p) && len <= r.end-p) {
                    // SAFETY: the cache owns the entire allocation until GPU work is complete.
                    unsafe { crate::cuda::copy_direct(dst, p as *const u8, len, &lane.stream)?; }
                } else {
                    // SAFETY: raw() obtained this range from the mapped GGUF tensor.
                    let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, len) };
                    lane.ring.send(gpu, dst, bytes)?;
                }
            }
            return Ok(());
        }
        // Grouped by type and size, so that each group is one launch of its repacker.
        misses.sort_by_key(|m| (m.0.id(), m.2));
        let buffers = lane.staging.len();
        for part in misses.chunks(STAGED) {
            let b = lane.turn % buffers;
            lane.turn += 1;
            let (staging, targets_mem) = (lane.staging[b].ptr, lane.targets[b].ptr);
            if let Some((_, _, repacked)) = &lane.double {
                // the buffer's previous repack must be done before it is filled again
                repacked[b].wait_in(&lane.stream)?;
            }
            if self.source.is_some() {
                let mut at = staging;
                for m in part {
                    // SAFETY: the pinned copy lives as long as the cache.
                    unsafe { crate::cuda::copy_direct(at, m.1 as *const u8, m.2, &lane.stream)? };
                    at += m.2 as u64;
                }
            } else {
                // SAFETY: pointers into the mapped model, which outlives the cache's use of them.
                let pieces: Vec<&[u8]> = part.iter().map(|m| unsafe { std::slice::from_raw_parts(m.1 as *const u8, m.2) }).collect();
                lane.ring.send_all(gpu, staging, &pieces)?;
            }
            let targets: Vec<u64> = part.iter().map(|m| m.3).collect();
            lane.ring.send(gpu, targets_mem, &targets)?;
            let repack_stream = match &lane.double {
                Some((s, copied, _)) => {
                    copied[b].record(&lane.stream)?;
                    copied[b].wait_in(s)?;
                    s
                }
                None => &lane.stream,
            };
            let (mut from, mut offset) = (0, 0usize);
            while from < part.len() {
                let (kind, size) = (part[from].0, part[from].2);
                let n = part[from..].iter().take_while(|x| x.0 == kind && x.2 == size).count();
                let kernel = self.repack.get(&kind).ok_or_else(|| format!("no repacker for {kind:?}"))?;
                kernel.launch_on(
                    repack_stream,
                    (n * 4096 / 8) as u32,
                    1,
                    256,
                    &[Arg::Ptr(staging + offset as u64), Arg::Ptr(targets_mem + (from * 8) as u64), Arg::I32(size as i32), Arg::I32(n as i32)],
                )?;
                offset += n * size;
                from += n;
            }
            if let Some((s, _, repacked)) = &lane.double {
                repacked[b].record(s)?;
            }
        }
        // the lane's stream ends when every repack has
        if let Some((_, _, repacked)) = &lane.double {
            for e in repacked {
                e.wait_in(&lane.stream)?;
            }
        }
        Ok(())
    }
}

impl Cache {
    /// (ADA_AUDIT=1) Compares every cached native expert's bytes in VRAM with its source (page-locked copy or the
    /// file): (checked, differing). Prints the first few that differ. Packed slots are repacked, so not compared.
    pub fn audit<'m>(&self, gpu: &Gpu, model: &'m Model, tensor: impl Fn(usize, usize) -> &'m Tensor) -> Res<(usize, usize)> {
        if !self.native {
            return Ok((0, 0));
        }
        gpu.sync()?;
        let (mut checked, mut bad) = (0, 0);
        let mut buf = vec![0u8; self.slot_bytes];
        for s in 0..self.total() {
            if s < self.slots && s >= self.slots - self.lent {
                continue;
            }
            let Some(key) = self.owner[s] else { continue };
            let (l, m, e) = (key.0 as usize, key.1 as usize, key.2 as usize);
            let (p, n) = self.raw(model, tensor(l, m), l, m, e);
            Mem::view(self.addr(s), n).read_at(0, &mut buf[..n])?;
            // SAFETY: `raw` points at n readable bytes of the expert (page-locked copy or the mapped file).
            let src = unsafe { std::slice::from_raw_parts(p, n) };
            checked += 1;
            if buf[..n] != *src {
                bad += 1;
                if bad <= 8 {
                    let first = buf[..n].iter().zip(src).position(|(a, b)| a != b).unwrap_or(0);
                    eprintln!("audit: slot {s}{} holds layer {l} matrix {m} expert {e}: differs from byte {first} of {n}",
                        if s >= self.slots { " (borrowed)" } else { "" });
                }
            }
        }
        Ok((checked, bad))
    }
}

/// ADA_OFTEN_DECAY: lookups between halvings of the experts' popularity (default 4096; 0 = never).
fn decay_every() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| crate::flags::var("ADA_OFTEN_DECAY").and_then(|v| v.parse().ok()).unwrap_or(4096))
}
