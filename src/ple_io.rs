//! Per-layer embedding rows read with direct I/O into a bounded row cache (Strata's `--ple-io direct` with
//! `--ple-row-cache`), instead of faulting them in through the file mapping.
//!
//! Each token reads a few dozen small rows scattered over an 11.5 GB table. Through the mapping every row costs a page of
//! page cache mapped into the engine: up to ~1.3 GiB during a 120K prompt, reclaimed as it goes. (The ~4 GiB of
//! file-backed memory once blamed on it was the expert cache being warmed through the mapping, plus the dense weights;
//! the ~36 GiB of SSD reads per 120K prompt were the experts left unpinned, read again with direct I/O by every prompt
//! block. See `pin_reserve` in engine.rs.) Here a row costs one aligned 4 KiB read (two when it crosses a block) and
//! its bytes in a fixed-size cache; the page cache is not touched.
//!
//! ADA_PLE_IO=direct turns it on (off by default: no gain measured, see `open`). ADA_PLE_CACHE_MB: the row cache's
//! size (default 256).

use std::fs::{File, OpenOptions};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use crate::cuda::Res;

const ALIGN: usize = 4096;
const SHARDS: usize = 64;

struct Shard {
    /// row + 1 per slot (0 = empty)
    keys: Vec<u64>,
    data: Vec<u8>,
}

pub struct PleReader {
    file: File,
    /// The table's first byte in the file
    base: usize,
    row: usize,
    per_shard: usize,
    shards: Vec<Mutex<Shard>>,
    pub hits: AtomicU64,
    pub reads: AtomicU64,
}

pub static READ_BYTES: AtomicU64 = AtomicU64::new(0);

impl PleReader {
    /// A reader of the table at byte `base` of `path`, rows of `row` bytes, or None when the old path is asked for or
    /// direct I/O cannot be used on this file.
    pub fn open(path: &std::path::Path, base: usize, row: usize) -> Option<PleReader> {
        // opt-in: measured on 2026-12-16 (120K IQ4_XS) it read as much from the SSD as the mapping did (36.9 against
        // 35.8-37.6 GiB) and left the file-backed memory at ~4 GiB, so the PLE pages were not what crowded the experts out
        if crate::flags::var("ADA_PLE_IO") != Some("direct") || row == 0 || row > ALIGN {
            return None;
        }
        let file = OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(path).ok()?;
        let mb: usize = crate::flags::var("ADA_PLE_CACHE_MB").and_then(|v| v.parse().ok()).unwrap_or(256);
        let per_shard = ((mb << 20) / row / SHARDS).max(1);
        let shards = (0..SHARDS).map(|_| Mutex::new(Shard { keys: vec![0; per_shard], data: vec![0; per_shard * row] })).collect();
        let reader = PleReader { file, base, row, per_shard, shards, hits: AtomicU64::new(0), reads: AtomicU64::new(0) };
        // one read to check that the file system takes direct reads at all
        let mut probe = vec![0u8; row];
        reader.read_row(0, &mut probe).ok()?;
        eprintln!("per-layer embeddings: direct reads, {} MB row cache ({} rows)", (SHARDS * per_shard * row) >> 20, SHARDS * per_shard);
        Some(reader)
    }

    /// Row `r`'s bytes into `out` (`row` bytes), from the cache or the file.
    pub fn get(&self, r: usize, out: &mut [u8]) -> Res<()> {
        let (shard, slot) = (r % SHARDS, (r / SHARDS) % self.per_shard);
        {
            let s = self.shards[shard].lock().unwrap();
            if s.keys[slot] == r as u64 + 1 {
                out.copy_from_slice(&s.data[slot * self.row..][..self.row]);
                self.hits.fetch_add(1, Relaxed);
                return Ok(());
            }
        }
        self.read_row(r, out)?;
        self.reads.fetch_add(1, Relaxed);
        let mut s = self.shards[shard].lock().unwrap();
        s.keys[slot] = r as u64 + 1;
        s.data[slot * self.row..][..self.row].copy_from_slice(out);
        Ok(())
    }

    fn read_row(&self, r: usize, out: &mut [u8]) -> Res<()> {
        let start = self.base + r * self.row;
        let from = start / ALIGN * ALIGN;
        let span = (start + self.row).next_multiple_of(ALIGN) - from;
        let layout = std::alloc::Layout::from_size_align(span, ALIGN).map_err(|e| e.to_string())?;
        // SAFETY: a non-zero, aligned layout; freed below on every path.
        let buf = unsafe { std::alloc::alloc(layout) };
        if buf.is_null() {
            return Err("out of memory for a row read".into());
        }
        let mut got = 0;
        let result = loop {
            if got >= span {
                break Ok(());
            }
            // SAFETY: `buf` holds `span` bytes; the offset and length stay multiples of the block size.
            let n = unsafe { libc::pread(self.file.as_raw_fd(), buf.add(got).cast(), span - got, (from + got) as libc::off_t) };
            if n <= 0 {
                break Err(format!("per-layer embedding read at {}: {}", from + got, std::io::Error::last_os_error()));
            }
            got += n as usize;
        };
        if result.is_ok() {
            // SAFETY: the row lies inside the bytes just read.
            out.copy_from_slice(unsafe { std::slice::from_raw_parts(buf.add(start - from), self.row) });
            READ_BYTES.fetch_add(span as u64, Relaxed);
        }
        // SAFETY: allocated above with this layout.
        unsafe { std::alloc::dealloc(buf, layout) };
        result.map_err(Into::into)
    }
}
