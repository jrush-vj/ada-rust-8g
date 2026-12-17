//! GGUF v3: metadata, tensor directory and zero-copy tensor data, for single files and split models.

use crate::cuda::Res;
use crate::quant::Kind;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
#[allow(dead_code)] // every GGUF value is read and kept, whether or not the engine uses it yet
pub enum Value {
    U(u64),
    I(i64),
    F(f64),
    Bool(bool),
    Str(String),
    /// Element type and the raw bytes: big arrays (a 248k-entry vocabulary) are only decoded when asked for.
    Array { kind: u32, len: usize, file: usize, start: usize, end: usize },
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    /// ne0 (row length) first, as ggml counts.
    pub shape: Vec<usize>,
    pub kind: Kind,
    pub file: usize,
    /// Absolute position in the file.
    pub offset: usize,
    pub bytes: usize,
}

impl Tensor {
    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct Model {
    pub paths: Vec<PathBuf>,
    maps: Vec<Mmap>,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, Tensor>,
    /// Names in file order, which is the order that reads the disk sequentially.
    pub order: Vec<String>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.data.len()).ok_or("truncated GGUF")?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn array<const N: usize>(&mut self) -> Res<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    fn str(&mut self) -> Res<&'a str> {
        let n = usize::try_from(self.u64()?)?;
        Ok(std::str::from_utf8(self.take(n)?)?)
    }
    fn scalar(&mut self, kind: u32) -> Res<Value> {
        Ok(match kind {
            0 => Value::U(self.array::<1>()?[0] as u64),
            1 => Value::I(self.array::<1>()?[0] as i8 as i64),
            2 => Value::U(u16::from_le_bytes(self.array()?) as u64),
            3 => Value::I(i16::from_le_bytes(self.array()?) as i64),
            4 => Value::U(self.u32()? as u64),
            5 => Value::I(i32::from_le_bytes(self.array()?) as i64),
            6 => Value::F(f32::from_le_bytes(self.array()?) as f64),
            7 => Value::Bool(self.array::<1>()?[0] != 0),
            8 => Value::Str(self.str()?.to_string()),
            10 => Value::U(self.u64()?),
            11 => Value::I(i64::from_le_bytes(self.array()?)),
            12 => Value::F(f64::from_le_bytes(self.array()?)),
            _ => return Err(format!("unknown GGUF value type {kind}").into()),
        })
    }
    /// Bytes of one fixed-size array element.
    fn width(kind: u32) -> Option<usize> {
        match kind {
            0 | 1 | 7 => Some(1),
            2 | 3 => Some(2),
            4..=6 => Some(4),
            10..=12 => Some(8),
            _ => None,
        }
    }
}

/// `name-00001-of-00003.gguf` stands for all three files.
fn shards(first: &Path) -> Vec<PathBuf> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let Some(stem) = name.strip_suffix(".gguf") else { return vec![first.into()] };
    let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
    match parts.as_slice() {
        [total, "of", index, base] if *index == "00001" && total.len() == 5 => {
            let n: usize = total.parse().unwrap_or(1);
            (1..=n).map(|i| first.with_file_name(format!("{base}-{i:05}-of-{total}.gguf"))).collect()
        }
        _ => vec![first.into()],
    }
}

impl Model {
    /// Opens a model from its first file; the other shards of a split model are found by name.
    pub fn open(first: impl AsRef<Path>) -> Res<Model> {
        let mut model = Model { paths: shards(first.as_ref()), maps: Vec::new(), meta: HashMap::new(), tensors: HashMap::new(), order: Vec::new() };
        for file in 0..model.paths.len() {
            let path = model.paths[file].clone();
            // SAFETY: model files are not modified while the engine runs.
            let map = unsafe { Mmap::map(&File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?)? };
            model.parse(file, &map).map_err(|e| format!("{}: {e}", path.display()))?;
            model.maps.push(map);
        }
        Ok(model)
    }

    fn parse(&mut self, file: usize, map: &[u8]) -> Res<()> {
        let mut r = Reader { data: map, pos: 0 };
        if r.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(format!("GGUF version {version} is not supported").into());
        }
        let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
        for _ in 0..n_kv {
            let key = r.str()?.to_string();
            let kind = r.u32()?;
            let value = if kind == 9 {
                let inner = r.u32()?;
                let len = usize::try_from(r.u64()?)?;
                let start = r.pos;
                match Reader::width(inner) {
                    Some(w) => drop(r.take(len.checked_mul(w).ok_or("array too large")?)?),
                    None if inner == 8 => {
                        for _ in 0..len {
                            r.str()?;
                        }
                    }
                    None => return Err("nested arrays are not supported".into()),
                }
                Value::Array { kind: inner, len, file, start, end: r.pos }
            } else {
                r.scalar(kind)?
            };
            // The first shard's metadata is the model's.
            self.meta.entry(key).or_insert(value);
        }
        let alignment = match self.meta.get("general.alignment") {
            Some(Value::U(a)) if a.is_power_of_two() => *a as usize,
            _ => 32,
        };
        let mut found = Vec::new();
        for _ in 0..n_tensors {
            let name = r.str()?.to_string();
            let dims = r.u32()? as usize;
            if dims == 0 || dims > 4 {
                return Err(format!("{name}: {dims} dimensions").into());
            }
            let shape = (0..dims).map(|_| Ok(usize::try_from(r.u64()?)?)).collect::<Res<Vec<_>>>()?;
            let id = r.u32()?;
            let offset = usize::try_from(r.u64()?)?;
            found.push((name, shape, id, offset));
        }
        let start = r.pos.div_ceil(alignment) * alignment;
        for (name, shape, id, offset) in found {
            let kind = Kind::from_id(id).ok_or_else(|| format!("{name}: unsupported tensor type {id}"))?;
            let (block, size) = kind.block();
            if shape[0] % block != 0 {
                return Err(format!("{name}: row of {} is not a multiple of {block}", shape[0]).into());
            }
            let bytes = shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or("tensor too large")? / block * size;
            let offset = start.checked_add(offset).ok_or("bad offset")?;
            if offset.checked_add(bytes).is_none_or(|end| end > map.len()) {
                return Err(format!("{name}: data runs past the end of the file").into());
            }
            self.order.push(name.clone());
            if self.tensors.insert(name.clone(), Tensor { name: name.clone(), shape, kind, file, offset, bytes }).is_some() {
                return Err(format!("{name}: listed twice").into());
            }
        }
        Ok(())
    }

    pub fn tensor(&self, name: &str) -> Res<&Tensor> {
        self.tensors.get(name).ok_or_else(|| format!("tensor {name} not found").into())
    }

    pub fn data(&self, t: &Tensor) -> &[u8] {
        &self.maps[t.file][t.offset..t.offset + t.bytes]
    }

    /// Where each file is mapped: (address, length), in file order. A pointer into a mapping gives back its file
    /// offset, so a reader can fetch the same bytes with direct I/O instead of a page fault.
    pub fn map_ranges(&self) -> Vec<(usize, usize)> {
        self.maps.iter().map(|m| (m.as_ptr() as usize, m.len())).collect()
    }

    /// Asks the kernel to bring a tensor into the page cache in the background.
    pub fn prefetch(&self, t: &Tensor) {
        // Advice only: a failure changes nothing but speed.
        let _ = self.maps[t.file].advise_range(memmap2::Advice::WillNeed, t.offset, t.bytes);
    }

    /// Unmaps a tensor's pages from this process, for weights that were copied to the GPU and are not read from the
    /// file again. The pages stay in the page cache, unmapped and so cheap to reclaim; a later read faults them in again.
    pub fn release(&self, t: &Tensor) {
        // Only whole pages inside the tensor: neighbours that share a page keep it.
        let (start, end) = (t.offset.next_multiple_of(4096), (t.offset + t.bytes) & !4095);
        if end <= start {
            return;
        }
        // SAFETY: a read-only file mapping; MADV_DONTNEED only drops its pages, which refault unchanged from the file.
        let _ = unsafe { self.maps[t.file].unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, start, end - start) };
    }

    /// Read-ahead off for a tensor read in small random pieces (each page fault then reads one page, not 128 KiB).
    pub fn advise_random(&self, t: &Tensor) {
        let _ = self.maps[t.file].advise_range(memmap2::Advice::Random, t.offset, t.bytes);
    }

    pub fn str(&self, key: &str) -> Res<&str> {
        match self.meta.get(key) {
            Some(Value::Str(s)) => Ok(s),
            _ => Err(format!("metadata {key} (string) missing").into()),
        }
    }

    pub fn int(&self, key: &str) -> Res<u64> {
        match self.meta.get(key) {
            Some(Value::U(v)) => Ok(*v),
            Some(Value::I(v)) => Ok(u64::try_from(*v)?),
            _ => Err(format!("metadata {key} (integer) missing").into()),
        }
    }

    /// A string array, borrowed from the mapped file.
    pub fn strings(&self, key: &str) -> Res<Vec<&str>> {
        match self.meta.get(key) {
            Some(&Value::Array { kind: 8, len, file, start, end }) => {
                let mut r = Reader { data: &self.maps[file][start..end], pos: 0 };
                (0..len).map(|_| r.str()).collect()
            }
            _ => Err(format!("metadata {key} (string array) missing").into()),
        }
    }

    pub fn ints(&self, key: &str) -> Res<Vec<i64>> {
        match self.meta.get(key) {
            Some(&Value::Array { kind, len, file, start, end }) if kind != 8 => {
                let mut r = Reader { data: &self.maps[file][start..end], pos: 0 };
                (0..len)
                    .map(|_| match r.scalar(kind)? {
                        Value::U(v) => Ok(v as i64),
                        Value::I(v) => Ok(v),
                        Value::Bool(b) => Ok(b as i64),
                        _ => Err(format!("{key} is not an integer array").into()),
                    })
                    .collect()
            }
            _ => Err(format!("metadata {key} (integer array) missing").into()),
        }
    }
}
