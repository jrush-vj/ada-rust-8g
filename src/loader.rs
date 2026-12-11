//! Gets tensor data from the NVMe drive into GPU memory.
//!
//! Page-faulting through a memory map reads the disk a few pages at a time on one thread. Here several threads each
//! issue large direct reads into their own page-locked buffer and copy it to the GPU, so the drive stays busy and the
//! page cache is not filled with weights that now live in VRAM.

use crate::cuda::{Gpu, Mem, Pinned, Res};
use crate::gguf::{Model, Tensor};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicUsize, Ordering};

const ALIGN: usize = 4096;
const CHUNK: usize = 8 << 20;

struct Piece {
    file: usize,
    from: usize,
    len: usize,
    to: usize,
}

/// The tensors laid out one after another (4 KiB aligned) in one device allocation.
pub struct Loaded {
    pub mem: Mem,
    /// Offset of each requested tensor, in request order.
    pub offsets: Vec<usize>,
}

pub fn to_gpu(gpu: &Gpu, model: &Model, tensors: &[&Tensor], threads: usize) -> Res<Loaded> {
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut pieces = Vec::new();
    let mut total = 0usize;
    for t in tensors {
        offsets.push(total);
        let mut done = 0;
        while done < t.bytes {
            let len = CHUNK.min(t.bytes - done);
            pieces.push(Piece { file: t.file, from: t.offset + done, len, to: total + done });
            done += len;
        }
        total += t.bytes.next_multiple_of(ALIGN);
    }
    let mem = Mem::new(total)?;
    let files: Vec<File> = model
        .paths
        .iter()
        .map(|p| OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p).map_err(|e| format!("{}: {e}", p.display())))
        .collect::<Result<_, _>>()?;
    let next = AtomicUsize::new(0);
    let errors: Vec<String> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.max(1))
            .map(|_| {
                let (pieces, files, next, mem) = (&pieces, &files, &next, &mem);
                s.spawn(move || -> Result<(), String> {
                    gpu.bind().map_err(|e| e.to_string())?;
                    // Room for the chunk plus the unaligned head and tail that direct I/O forces us to read.
                    let mut buffer = Pinned::new(CHUNK + 2 * ALIGN).map_err(|e| e.to_string())?;
                    while let Some(p) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let start = p.from / ALIGN * ALIGN;
                        let head = p.from - start;
                        let want = (head + p.len).next_multiple_of(ALIGN);
                        let buf = &mut buffer.slice()[..want];
                        let mut got = 0;
                        while got < head + p.len {
                            let n = files[p.file].read_at(&mut buf[got..], (start + got) as u64).map_err(|e| e.to_string())?;
                            if n == 0 {
                                return Err("file ended early".into());
                            }
                            got += n;
                        }
                        mem.write(p.to, &buf[head..head + p.len]).map_err(|e| e.to_string())?;
                    }
                    Ok(())
                })
            })
            .collect();
        workers.into_iter().filter_map(|w| w.join().unwrap_or_else(|_| Err("loader thread crashed".into())).err()).collect()
    });
    match errors.first() {
        Some(e) => Err(e.clone().into()),
        None => Ok(Loaded { mem, offsets }),
    }
}

/// The obvious way, for comparison: copy straight out of the memory map.
pub fn to_gpu_mapped(model: &Model, tensors: &[&Tensor]) -> Res<Mem> {
    let total = tensors.iter().map(|t| t.bytes.next_multiple_of(ALIGN)).sum();
    let mem = Mem::new(total)?;
    let mut at = 0;
    for t in tensors {
        mem.write(at, model.data(t))?;
        at += t.bytes.next_multiple_of(ALIGN);
    }
    Ok(mem)
}

/// Drops a model's files from the page cache, so the next read really comes from the drive.
pub fn forget(model: &Model) -> Res<()> {
    for p in &model.paths {
        let f = File::open(p)?;
        // SAFETY: advice on an open descriptor; it changes caching only.
        unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    Ok(())
}
