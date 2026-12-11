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
    used: Vec<u64>,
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
            staging: Mem::new(8 * RAW_MAX)?,
            targets: Mem::new(8 * 8)?,
            ring: Ring::new(64 << 20)?,
            repack,
            held: HashMap::new(),
            owner: vec![None; slots],
            used: vec![0; slots],
            clock: 0,
            hits: 0,
            misses: 0,
        })
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Starts a group of lookups: no slot returned from here on is evicted until the next call to this.
    pub fn begin(&mut self) {
        self.clock += 1;
    }

    /// Device addresses of the slots holding `ids` of one expert tensor, loading what is missing. The same slots are
    /// never evicted within one call.
    pub fn get(&mut self, gpu: &Gpu, model: &Model, t: &Tensor, layer: usize, matrix: u32, ids: &[usize; 8]) -> Res<[u64; 8]> {
        let mut out = [0u64; 8];
        let mut wanted = Vec::new();
        for (i, &e) in ids.iter().enumerate() {
            let key = (layer as u32, matrix, e as u32);
            match self.held.get(&key) {
                Some(&slot) => {
                    self.used[slot] = self.clock;
                    out[i] = self.mem.ptr + (slot * SLOT) as u64;
                    self.hits += 1;
                }
                None => wanted.push((i, e, key)),
            }
        }
        if wanted.is_empty() {
            return Ok(out);
        }
        self.misses += wanted.len() as u64;
        let data = model.data(t);
        let size = data.len() / t.shape[2];
        let mut targets = [0u64; 8];
        // The raw blocks are packed side by side, so one call is one copy per miss with no gaps to move.
        for (n, (i, e, key)) in wanted.iter().copied().enumerate() {
            let slot = (0..self.slots).min_by_key(|&s| self.used[s]).expect("the cache has slots");
            if let Some(old) = self.owner[slot].take() {
                self.held.remove(&old);
            }
            self.held.insert(key, slot);
            self.owner[slot] = Some(key);
            self.used[slot] = self.clock;
            out[i] = self.mem.ptr + (slot * SLOT) as u64;
            targets[n] = out[i];
            self.ring.send(gpu, self.staging.ptr + (n * size) as u64, &data[e * size..(e + 1) * size])?;
        }
        self.ring.send(gpu, self.targets.ptr, &targets)?;
        let kernel = self.repack.get(&t.kind).ok_or_else(|| format!("no repacker for {:?}", t.kind))?;
        // One warp per 256-weight block.
        let blocks = (wanted.len() * 4096 / 8) as u32;
        kernel.launch(blocks, 256, &[Arg::Ptr(self.staging.ptr), Arg::Ptr(self.targets.ptr), Arg::I32(size as i32), Arg::I32(wanted.len() as i32)])?;
        Ok(out)
    }
}
