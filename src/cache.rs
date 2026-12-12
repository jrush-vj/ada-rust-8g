//! The routed experts in VRAM: a pool of equal slots, one per expert matrix, evicted least recently used.
//!
//! Every packed expert matrix is the same size, so a miss never has to look for room of a particular shape. A miss
//! sends the file's own (small) blocks to the GPU, which repacks them into the slot.

use crate::cuda::{Arg, Gpu, Kernel, Mem, Res, Ring};
use crate::gguf::{Model, Tensor};
use crate::quant::Kind;
use std::collections::HashMap;

/// One 2048 x 512 expert matrix: 4096 blocks of 32 words, then one scale each.
pub const WORDS_BYTES: usize = 4096 * 128;
const SLOT: usize = WORDS_BYTES + 4096 * 4;
/// The largest packed-from format: IQ3_S, 4096 blocks of 110 bytes.
const RAW_MAX: usize = 4096 * 110;
/// Misses sent in one transfer.
const STAGED: usize = 64;

pub struct Cache {
    mem: Mem,
    slots: usize,
    /// Room for the raw blocks of one call's misses, and the table of their destinations.
    staging: Mem,
    targets: Mem,
    ring: Ring,
    repack: HashMap<Kind, Kernel>,
    /// (layer, matrix, expert) -> slot
    held: HashMap<(u32, u32, u32), usize>,
    owner: Vec<Option<(u32, u32, u32)>>,
    /// The key number (see `id`) of what each slot holds, for the popularity lookup.
    owner_id: Vec<u32>,
    rng: u64,
    used: Vec<u64>,
    /// How often each (layer, matrix, expert) has been asked for, remembered after eviction and halved now and then.
    often: Vec<u32>,
    /// What one past use is worth, in lookups-groups of recency.
    bonus: u64,
    clock: u64,
    pub hits: u64,
    pub misses: u64,
}

impl Cache {
    pub fn new(gpu: &Gpu, bytes: usize) -> Res<Cache> {
        let slots = (bytes / SLOT).max(64);
        let mut repack = HashMap::new();
        for (kind, name) in [(Kind::Iq2Xxs, "iq2_xxs"), (Kind::Iq2Xs, "iq2_xs"), (Kind::Iq3Xxs, "iq3_xxs"), (Kind::Iq3S, "iq3_s"), (Kind::Iq2S, "iq2_s"), (Kind::Iq1M, "iq1_m")] {
            repack.insert(kind, gpu.kernel(&format!("repack_{name}"))?);
        }
        Ok(Cache {
            mem: Mem::new(slots * SLOT)?,
            slots,
            staging: Mem::new(STAGED * RAW_MAX)?,
            targets: Mem::new(STAGED * 8)?,
            ring: Ring::new(64 << 20)?,
            repack,
            held: HashMap::new(),
            owner: vec![None; slots],
            used: vec![0; slots],
            often: vec![0; 40 * 3 * 256],
            owner_id: vec![0; slots],
            rng: 0x9E37_79B9_7F4A_7C15,
            bonus: std::env::var("ADA_BONUS").ok().and_then(|v| v.parse().ok()).unwrap_or(640),
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// A slot to reuse: the least valuable of a random sample, skipping slots in use since `begin`.
    fn victim(&mut self) -> Option<usize> {
        let mut best: Option<(u64, usize)> = None;
        for _ in 0..48 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            let s = (self.rng >> 11) as usize % self.slots;
            if self.used[s] >= self.clock {
                continue;
            }
            let value = self.used[s] + self.bonus * u64::from(self.often[self.owner_id[s] as usize].min(64));
            if best.is_none_or(|b| value < b.0) {
                best = Some((value, s));
            }
        }
        // Nearly everything sampled was in use: fall back to a full scan for any free slot.
        best.map(|b| b.1).or_else(|| (0..self.slots).find(|&s| self.used[s] < self.clock))
    }

    /// Starts a group of lookups: no slot returned from here on is evicted until the next call to this.
    pub fn begin(&mut self) {
        self.clock += 1;
        // Old popularity fades, so the cache follows the conversation.
        if self.clock % 4096 == 0 {
            self.often.iter_mut().for_each(|v| *v /= 2);
        }
    }

    /// Device addresses of the slots holding `ids` of the layer's three expert tensors (gate, up, down), loading what is
    /// missing. Nothing handed out since the last `begin` is evicted.
    pub fn get_layer(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize; 8]) -> Res<[[u64; 8]; 3]> {
        let mut misses = Vec::new();
        let out = self.lookup(model, layer, tensors, ids, &mut misses)?;
        self.transfer(gpu, tensors, misses)?;
        Ok(out)
    }

    /// The same for many tokens at once (prompt processing): every miss of the layer is fetched in a few large transfers.
    pub fn get_block(&mut self, gpu: &Gpu, model: &Model, layer: usize, tensors: [&Tensor; 3], routes: &[[usize; 8]]) -> Res<Vec<[[u64; 8]; 3]>> {
        let mut misses = Vec::new();
        let out = routes.iter().map(|ids| self.lookup(model, layer, tensors, ids, &mut misses)).collect::<Res<Vec<_>>>()?;
        self.transfer(gpu, tensors, misses)?;
        Ok(out)
    }

    /// Finds or assigns slots; a newly assigned slot is added to `misses` as (matrix, data in the file, slot address).
    fn lookup<'m>(&mut self, model: &'m Model, layer: usize, tensors: [&Tensor; 3], ids: &[usize; 8], misses: &mut Vec<(usize, &'m [u8], u64)>) -> Res<[[u64; 8]; 3]> {
        let mut out = [[0u64; 8]; 3];
        for (m, t) in tensors.iter().enumerate() {
            let data = model.data(t);
            let size = data.len() / t.shape[2];
            for (i, &e) in ids.iter().enumerate() {
                let key = (layer as u32, m as u32, e as u32);
                let id = (layer * 3 + m) * 256 + e;
                self.often[id] += 1;
                if let Some(&slot) = self.held.get(&key) {
                    self.used[slot] = self.clock;
                    out[m][i] = self.mem.ptr + (slot * SLOT) as u64;
                    self.hits += 1;
                    continue;
                }
                self.misses += 1;
                // Not one handed out since `begin`; among a random sample the stalest, with credit for being popular.
                let slot = self.victim().ok_or("the expert cache is too small for one block")?;
                if let Some(old) = self.owner[slot].take() {
                    self.held.remove(&old);
                }
                self.held.insert(key, slot);
                self.owner[slot] = Some(key);
                self.owner_id[slot] = id as u32;
                self.used[slot] = self.clock;
                out[m][i] = self.mem.ptr + (slot * SLOT) as u64;
                misses.push((m, &data[e * size..(e + 1) * size], out[m][i]));
            }
        }
        Ok(out)
    }

    /// Sends the raw blocks of `misses` to the GPU and repacks them into their slots, `STAGED` at a time.
    fn transfer(&mut self, gpu: &Gpu, tensors: [&Tensor; 3], mut misses: Vec<(usize, &[u8], u64)>) -> Res<()> {
        // Grouped by matrix, so that each group is one launch of its repacker.
        misses.sort_by_key(|m| m.0);
        for part in misses.chunks(STAGED) {
            let pieces: Vec<&[u8]> = part.iter().map(|m| m.1).collect();
            self.ring.send_all(gpu, self.staging.ptr, &pieces)?;
            let targets: Vec<u64> = part.iter().map(|m| m.2).collect();
            self.ring.send(gpu, self.targets.ptr, &targets)?;
            let (mut from, mut offset) = (0, 0usize);
            while from < part.len() {
                let m = part[from].0;
                let n = part[from..].iter().take_while(|x| x.0 == m).count();
                let size = part[from].1.len();
                let kernel = self.repack.get(&tensors[m].kind).ok_or_else(|| format!("no repacker for {:?}", tensors[m].kind))?;
                kernel.launch(
                    (n * 4096 / 8) as u32,
                    256,
                    &[Arg::Ptr(self.staging.ptr + offset as u64), Arg::Ptr(self.targets.ptr + (from * 8) as u64), Arg::I32(size as i32), Arg::I32(n as i32)],
                )?;
                offset += n * size;
                from += n;
            }
        }
        Ok(())
    }
}
