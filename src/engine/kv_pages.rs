//! A GPU-resident page table for decoding beyond the FP16 window (kernels/kv_pages.cuh), on by ADA_KV_PAGES=1.
//!
//! Without it, each token's kept blocks are gathered into a contiguous FP16 buffer (kv_gather): recent ones copied from
//! the ring, old ones from a direct-mapped cache of 8 KB slots or, on a miss or a slot conflict, dequantized from the
//! host tier over PCIe. With it, the ring buffers get `slots` pages behind the window, a fully associative table says
//! which old block each page holds, only missing blocks are dequantized (into free pages), and attention reads every
//! cell in place through a cell list. The values read are the same bits either way (FP16 ring cells, q8 host rows
//! dequantized the same way), in the same order, so the text is unchanged.

use super::*;

/// Whether decoding uses the page table: ADA_KV_PAGES=1.
pub(crate) fn pages_on() -> bool {
    crate::flags::is("ADA_KV_PAGES", "1")
}

/// Pages per layer: ADA_FAR (default 2048, 8 MB of keys and values per 1024 pages), at least 2 * QSA_TOP.
fn page_slots() -> usize {
    crate::flags::var("ADA_FAR").and_then(|v| v.parse().ok()).unwrap_or(2048usize).max(2 * QSA_TOP)
}

/// The page table of one layer's cache.
pub(crate) struct Pages {
    /// Ring and pages together: window + 4 * slots cells of [2][256] halves; the layer's `keys`/`values` view the ring.
    _keys: Mem,
    _values: Mem,
    /// Per block (context / 4): page + 1 where it was last put.
    pub where_: Mem,
    /// [0] the clock hand; [1 ..] the fills of the current token (count, then block and page pairs).
    pub scratch: Mem,
    /// Old blocks, hits, misses and calls (u64 each), counted when ADA_KVP_STATS is set.
    pub stats: Option<Mem>,
}

/// One attention layer's cache: the FP16 ring (`floats` 4-byte words, as `zeroed` counts) and, beyond the window, the
/// host tier, with the page table when ADA_KV_PAGES=1.
pub(crate) fn kv_buffers(window: usize, context: usize, floats: usize) -> Res<(Mem, Mem, Option<HostKv>)> {
    if window >= context || !pages_on() {
        return Ok((zeroed(floats)?, zeroed(floats)?, host_tier(window, context)?));
    }
    let slots = page_slots();
    let cell_floats = floats / window;
    let (keys, values) = (zeroed((window + QSA_POOL * slots) * cell_floats)?, zeroed((window + QSA_POOL * slots) * cell_floats)?);
    let ring = |m: &Mem| Mem::view(m.ptr, floats * 4);
    let (k, v) = (ring(&keys), ring(&values));
    let stats = if crate::flags::has("ADA_KVP_STATS") { Some(zeroed(2 * 4)?) } else { None };
    let pages = Pages { _keys: keys, _values: values, where_: zeroed(context / QSA_POOL)?, scratch: zeroed(1 + 1 + 2 * QSA_TOP)?, stats };
    let host = host_tier_with(window, context, slots, Some(pages))?;
    Ok((k, v, host))
}

impl<'g> Engine<'g> {
    /// Token `pos` keeps the blocks in `list`: plan where each lives, fill the missing pages from the host tier, and
    /// return the cell list attention reads from the ring buffers (n cells).
    pub(crate) fn pages_step(&self, h: &HostKv, p: &Pages, list: u64, pos: usize, n: usize, keys: u64, values: u64) -> Res<u64> {
        let cells = self.qsa_cells_at();
        let (hand, fills) = (p.scratch.ptr, p.scratch.ptr + 4);
        let stats = p.stats.as_ref().map_or(0, |s| s.ptr);
        self.run("kvp_plan", 1, QSA_TOP as u32, &[Arg::Ptr(list), Arg::I32(pos as i32), Arg::I32(n as i32), Arg::I32(self.window as i32),
            Arg::I32(h.slots as i32), Arg::Ptr(h.tags.ptr), Arg::Ptr(p.where_.ptr), Arg::Ptr(h.claim.ptr), Arg::Ptr(hand), Arg::Ptr(fills),
            Arg::Ptr(cells), Arg::Ptr(stats)])?;
        self.run("kvp_fill", 32, 256, &[Arg::Ptr(fills), Arg::I32(self.window as i32), Arg::Ptr(h.k), Arg::Ptr(h.v), Arg::Ptr(keys), Arg::Ptr(values)])?;
        if let Some(s) = &p.stats {
            // every 256 positions of the first attention layer with a table: totals so far
            if pos % 256 == 0 {
                let mut c = [0u64; 4];
                s.read(&mut c)?;
                let calls = c[3].max(1) as f64;
                eprintln!("kv pages at {pos}: per token and layer {:.1} old blocks kept, {:.1} resident, {:.1} filled",
                    c[0] as f64 / calls, c[1] as f64 / calls, c[2] as f64 / calls);
            }
        }
        Ok(cells)
    }
}
