//! Saved files that load with one read and a check: a fixed header, the data back to back at offsets relative to the
//! file's start (nothing in them points anywhere), and checksums at the end. Loading reads the whole file into one
//! buffer, checks the header and the checksums, and then uses the data where it lies: nothing is parsed or copied
//! piece by piece.
//!
//! Layout: magic (8 bytes), version, identity of what wrote it (model files, engine binary and its settings: a file
//! from anything else is ignored), word count W, part count P, then W caller-defined u64 words and P part lengths;
//! the parts back to back; then P + 1 checksums (the header's, then each part's) and one checksum of those.

use std::io::Write;
use std::path::Path;

const VERSION: u64 = 1;

/// A fast 64-bit checksum: four independent multiply-rotate lanes over 8-byte words, then the tail.
pub fn checksum(bytes: &[u8]) -> u64 {
    const K: [u64; 4] = [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9, 0x85eb_ca77_c2b2_ae63];
    let mut h = K;
    let mut blocks = bytes.chunks_exact(32);
    for b in &mut blocks {
        for (i, w) in b.chunks_exact(8).enumerate() {
            let w = u64::from_le_bytes(w.try_into().unwrap());
            h[i] = (h[i] ^ w).wrapping_mul(K[(i + 1) % 4]).rotate_left(29);
        }
    }
    let mut out = (bytes.len() as u64).wrapping_mul(K[0]);
    for v in h {
        out = (out ^ v).wrapping_mul(K[1]).rotate_left(31);
    }
    for &b in blocks.remainder() {
        out = (out ^ b as u64).wrapping_mul(K[2]);
    }
    out ^ (out >> 29)
}

fn sum_of(sums: &[u64]) -> u64 {
    checksum(&sums.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>())
}

/// What wrote a file: the model files (path, size, time), the engine binary (size, time) and every ADA_* setting.
pub fn identity(model_paths: &[std::path::PathBuf]) -> u64 {
    let mut text = String::new();
    let mut stamp = |p: &Path| {
        let m = std::fs::metadata(p).ok();
        let time = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
        text += &format!("{}|{}|{}\n", p.display(), m.map_or(0, |m| m.len()), time);
    };
    model_paths.iter().for_each(|p| stamp(p));
    if let Ok(exe) = std::env::current_exe() {
        stamp(&exe);
    }
    for (k, v) in crate::flags::ada_settings() {
        text += &format!("{k}={v}\n");
    }
    checksum(text.as_bytes())
}

/// Writes the header, `parts` back to back and the checksums: to a temporary name first, then renamed over `path`,
/// so a reader never sees half a file.
pub fn write(path: &Path, magic: &[u8; 8], id: u64, words: &[u64], parts: &[&[u8]]) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut head = Vec::with_capacity(40 + 8 * (words.len() + parts.len()));
    head.extend_from_slice(magic);
    for v in [VERSION, id, words.len() as u64, parts.len() as u64].into_iter().chain(words.iter().copied()).chain(parts.iter().map(|p| p.len() as u64)) {
        head.extend_from_slice(&v.to_le_bytes());
    }
    let sums: Vec<u64> = std::iter::once(checksum(&head)).chain(parts.iter().map(|p| checksum(p))).collect();
    // a name of its own, so two writers never share a temporary file
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let tmp = path.with_extension(format!("tmp{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
    f.write_all(&head)?;
    for p in parts {
        f.write_all(p)?;
    }
    for s in sums.iter().chain([sum_of(&sums)].iter()) {
        f.write_all(&s.to_le_bytes())?;
    }
    f.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    std::fs::rename(tmp, path)
}

/// A file read back whole: its words, and where each part lies in `bytes`.
pub struct Loaded {
    pub bytes: Vec<u8>,
    pub words: Vec<u64>,
    /// (offset in `bytes`, length) of each part.
    pub parts: Vec<(usize, usize)>,
}

/// Reads `path` in one read. None unless the magic, version and identity match, the size is what the header says,
/// and every checksum (header, each part, all of them) is right.
pub fn read(path: &Path, magic: &[u8; 8], id: u64) -> Option<Loaded> {
    let bytes = std::fs::read(path).ok()?;
    let word = |at: usize| bytes.get(at..at.checked_add(8)?).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    if bytes.get(..8)? != magic || word(8)? != VERSION || word(16)? != id {
        return None;
    }
    let (nw, np) = (usize::try_from(word(24)?).ok()?, usize::try_from(word(32)?).ok()?);
    let head = 40usize.checked_add(nw.checked_add(np)?.checked_mul(8)?)?;
    let words: Vec<u64> = (0..nw).map(|i| word(40 + 8 * i)).collect::<Option<_>>()?;
    let mut parts = Vec::with_capacity(np);
    let mut at = head;
    for i in 0..np {
        let len = usize::try_from(word(40 + 8 * (nw + i))?).ok()?;
        parts.push((at, len));
        at = at.checked_add(len)?;
    }
    if bytes.len() != at.checked_add(8 * (np + 2))? {
        return None;
    }
    let sums: Vec<u64> = (0..=np).map(|i| word(at + 8 * i)).collect::<Option<_>>()?;
    let ok = word(at + 8 * (np + 1))? == sum_of(&sums)
        && checksum(&bytes[..head]) == sums[0]
        && parts.iter().zip(&sums[1..]).all(|(&(o, n), &s)| checksum(&bytes[o..o + n]) == s);
    ok.then_some(Loaded { bytes, words, parts })
}

#[cfg(test)]
mod tests {
    #[test]
    fn round_trip_and_damage() {
        let dir = std::env::temp_dir().join(format!("ada-saved-test-{}", std::process::id()));
        let path = dir.join("x.bin");
        let a: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let b = vec![3u8; 77];
        super::write(&path, b"ADATEST\0", 42, &[5, 6], &[&a, &b, &[]]).unwrap();
        let l = super::read(&path, b"ADATEST\0", 42).unwrap();
        assert_eq!(l.words, [5, 6]);
        assert_eq!(&l.bytes[l.parts[0].0..][..l.parts[0].1], &a[..]);
        assert_eq!(&l.bytes[l.parts[1].0..][..l.parts[1].1], &b[..]);
        assert_eq!(l.parts[2].1, 0);
        assert!(super::read(&path, b"ADATEST\0", 43).is_none(), "another identity");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[200] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(super::read(&path, b"ADATEST\0", 42).is_none(), "a damaged part");
        std::fs::remove_dir_all(dir).unwrap();
    }
}
