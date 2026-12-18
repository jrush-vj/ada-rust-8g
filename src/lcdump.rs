//! ADA_LC_DUMP=dir (diagnosis): what the first decoding tokens computed, so two runs can be diffed with
//! bench/lc_diff.py. Records go to dir/dump-<pid>-<n>.bin, one file per request (n counts prompts); each record is a
//! tag (8 bytes), position, layer and byte count (u32 each), then the bytes. ADA_LC_DUMP_TOKENS (default 4) decoding
//! tokens are dumped: per layer the residual after it, per attention layer its input, the kept blocks and the attention
//! output; at the first of them, 64-bit hashes of every layer's cache state in chunks (keys and values per 1024
//! cells, pooled indexer keys per 256 blocks, DeltaNet state).

use crate::cuda::{Mem, Res};
use std::io::Write;
use std::sync::Mutex;

struct Out {
    dir: std::path::PathBuf,
    file: Option<std::fs::File>,
    count: usize,
}

static OUT: Mutex<Option<Out>> = Mutex::new(None);

pub(crate) fn on() -> bool {
    crate::flags::has("ADA_LC_DUMP")
}

pub(crate) fn tokens() -> usize {
    crate::flags::var("ADA_LC_DUMP_TOKENS").and_then(|v| v.parse().ok()).unwrap_or(4)
}

/// Starts a new file (called when a prompt has been fed).
pub(crate) fn next_file() {
    let Some(dir) = crate::flags::var("ADA_LC_DUMP") else { return };
    let mut g = OUT.lock().unwrap();
    let o = g.get_or_insert_with(|| Out { dir: dir.into(), file: None, count: 0 });
    let _ = std::fs::create_dir_all(&o.dir);
    o.file = std::fs::File::create(o.dir.join(format!("dump-{}-{}.bin", std::process::id(), o.count))).ok();
    o.count += 1;
}

pub(crate) fn put(tag: &str, pos: usize, il: usize, bytes: &[u8]) {
    let mut g = OUT.lock().unwrap();
    let Some(f) = g.as_mut().and_then(|o| o.file.as_mut()) else { return };
    let mut t = [b' '; 8];
    t[..tag.len().min(8)].copy_from_slice(&tag.as_bytes()[..tag.len().min(8)]);
    let _ = f.write_all(&t);
    for v in [pos as u32, il as u32, bytes.len() as u32] {
        let _ = f.write_all(&v.to_le_bytes());
    }
    let _ = f.write_all(bytes);
}

/// Reads `bytes` of device memory at `ptr` and records them.
pub(crate) fn put_mem(tag: &str, pos: usize, il: usize, ptr: u64, bytes: usize) -> Res<()> {
    let mut v = vec![0u8; bytes];
    Mem::view(ptr, bytes).read(&mut v)?;
    put(tag, pos, il, &v);
    Ok(())
}

pub(crate) fn hash(b: &[u8]) -> u64 {
    // FNV-1a over 8-byte words (fast enough for a few hundred MB once)
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut it = b.chunks_exact(8);
    for c in &mut it {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x100_0000_01b3);
    }
    for &x in it.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Hashes `data` in chunks of `chunk` bytes and records the list.
pub(crate) fn put_hashes(tag: &str, pos: usize, il: usize, data: &[u8], chunk: usize) {
    let hs: Vec<u8> = data.chunks(chunk.max(1)).flat_map(|c| hash(c).to_le_bytes()).collect();
    put(tag, pos, il, &hs);
}

/// As `put_hashes`, for device memory.
pub(crate) fn put_mem_hashes(tag: &str, pos: usize, il: usize, ptr: u64, bytes: usize, chunk: usize) -> Res<()> {
    let mut v = vec![0u8; bytes];
    if bytes > 0 {
        Mem::view(ptr, bytes).read(&mut v)?;
    }
    put_hashes(tag, pos, il, &v, chunk);
    Ok(())
}
