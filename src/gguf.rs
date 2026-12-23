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
    /// The file `per_layer_token_embd.weight` was attached from, for a model published without one (`--ple`).
    pub external_ple: Option<PathBuf>,
}

/// The per-layer embedding table requested for models that were published without one: `--ple FILE`, or `ADA_PLE`.
/// A model that carries its own table rejects the request instead of silently ignoring it.
static PLE_REQUEST: std::sync::RwLock<Option<PathBuf>> = std::sync::RwLock::new(None);

/// Names the standalone per-layer embedding GGUF that every model opened after this should load its table from.
pub fn request_ple(path: Option<PathBuf>) {
    *PLE_REQUEST.write().unwrap() = path;
}

fn requested_ple() -> Option<PathBuf> {
    PLE_REQUEST.read().unwrap().clone()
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
        let mut model = Model {
            paths: shards(first.as_ref()),
            maps: Vec::new(),
            meta: HashMap::new(),
            tensors: HashMap::new(),
            order: Vec::new(),
            external_ple: None,
        };
        for file in 0..model.paths.len() {
            let path = model.paths[file].clone();
            // SAFETY: model files are not modified while the engine runs.
            let map = unsafe { Mmap::map(&File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?)? };
            model.parse(file, &map).map_err(|e| format!("{}: {e}", path.display()))?;
            model.maps.push(map);
        }
        if let Some(ple) = requested_ple() {
            if model.tensors.contains_key("per_layer_token_embd.weight") {
                return Err(format!(
                    "{} already contains per_layer_token_embd.weight (an embedded per-layer embedding table); drop --ple",
                    model.paths[0].display()
                )
                .into());
            }
            if model.tensors.keys().any(|key| key.ends_with(".ple_key.weight")) {
                model.attach_ple(&ple)?;
            }
        }
        Ok(model)
    }

    /// Checks that `per_layer_token_embd.weight`, embedded or attached, fits the model's per-layer hash and branches:
    /// each token reads `heads` rows of `width` values (`heads * width` = the first PLE branch's input width), and the
    /// largest row the hash can name (`need_rows`) must exist.
    pub fn check_ple_table(&self, heads: usize, branch_in: usize, need_rows: usize) -> Res<()> {
        let Some(t) = self.tensors.get("per_layer_token_embd.weight") else { return Ok(()) };
        let (values, _) = t.kind.block();
        if t.shape.len() != 2 || t.shape[0] % values != 0 {
            return Err(format!("per-layer embedding table has shape {:?}; expected one width by many rows", t.shape).into());
        }
        if t.shape[0].checked_mul(heads) != Some(branch_in) {
            return Err(format!(
                "per-layer embedding table has {} values per row but this model's {heads} per-layer hash heads need {branch_in} per token",
                t.shape[0]
            )
            .into());
        }
        if need_rows > t.shape[1] {
            return Err(format!("per-layer embedding table has {} rows, this model's hash reaches row {need_rows}", t.shape[1]).into());
        }
        Ok(())
    }

    /// Loads `per_layer_token_embd.weight` from its own GGUF file, for a model whose publisher omitted the 21.8 GB
    /// table (Fable-5). The table keeps its own mapping and file index, so reads, direct I/O and identity checks work
    /// exactly as for an embedded table; nothing is copied, merged or rewritten.
    pub fn attach_ple(&mut self, path: &Path) -> Res<()> {
        if self.tensors.contains_key("per_layer_token_embd.weight") {
            return Err(format!(
                "{} already contains its per-layer embedding table; an external table is only for models published without one",
                self.paths[0].display()
            )
            .into());
        }
        if !self.tensors.keys().any(|key| key.ends_with(".ple_key.weight")) {
            return Err(format!("{} has no per-layer embedding layers; --ple does not apply", self.paths[0].display()).into());
        }
        let file = self.maps.len();
        // SAFETY: the table file is not modified while the engine runs.
        let map = unsafe { Mmap::map(&File::open(path).map_err(|e| format!("{}: {e}", path.display()))?)? };
        // Parse into a scratch model first, so a bad file leaves this one untouched.
        let mut scratch = Model {
            paths: vec![path.to_path_buf()],
            maps: Vec::new(),
            meta: HashMap::new(),
            tensors: HashMap::new(),
            order: Vec::new(),
            external_ple: None,
        };
        scratch.parse(0, &map).map_err(|e| format!("{}: {e}", path.display()))?;
        let Some(mut t) = scratch.tensors.remove("per_layer_token_embd.weight") else {
            return Err(format!(
                "{}: no per_layer_token_embd.weight tensor (pass the publisher's standalone PLE GGUF, not a model file)",
                path.display()
            )
            .into());
        };
        if t.shape.len() != 2 {
            return Err(format!("{}: per_layer_token_embd.weight has {} dimensions, expected 2", path.display(), t.shape.len()).into());
        }
        if let Some((other, _)) = scratch.tensors.iter().next() {
            return Err(format!("{}: is not a standalone PLE table (it also holds {other})", path.display()).into());
        }
        // The table is read row by row; it is not part of the model's weight loading order.
        t.file = file;
        self.tensors.insert("per_layer_token_embd.weight".into(), t);
        self.paths.push(path.to_path_buf());
        self.maps.push(map);
        self.external_ple = Some(path.to_path_buf());
        Ok(())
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
        // Each file states its own alignment: an attached table need not share the model's.
        let mut alignment = None;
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
            if key == "general.alignment" {
                if let Value::U(a) = &value {
                    if a.is_power_of_two() {
                        alignment = Some(*a as usize);
                    }
                }
            }
            // The first shard's metadata is the model's.
            self.meta.entry(key).or_insert(value);
        }
        let alignment = alignment.unwrap_or(32);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// PLE_REQUEST is process-wide; the tests that open models take turns.
    static TURN: Mutex<()> = Mutex::new(());

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// A minimal GGUF v3 file: string metadata and tensors of raw bytes (type id, shape, payload). Tensor payloads
    /// are 32-byte aligned, as the reader expects.
    fn gguf_file(meta: &[(&str, &str)], tensors: &[(&str, &[usize], u32, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            string(&mut out, k);
            out.extend_from_slice(&8u32.to_le_bytes());
            string(&mut out, v);
        }
        let mut offset = 0usize;
        for (name, shape, id, data) in tensors {
            string(&mut out, name);
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for d in *shape {
                out.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            out.extend_from_slice(&id.to_le_bytes());
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            offset = (offset + data.len()).next_multiple_of(32);
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, _, data) in tensors {
            let at = out.len();
            out.extend_from_slice(data);
            while out.len() - at < data.len().next_multiple_of(32) {
                out.push(0);
            }
        }
        out
    }

    struct Dir(PathBuf);
    impl Dir {
        fn new(name: &str) -> Dir {
            let p = std::env::temp_dir().join(format!("ada-ple-test-{}-{name}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Dir(p)
        }
        fn put(&self, n: &str, b: &[u8]) -> PathBuf {
            let p = self.0.join(n);
            std::fs::write(&p, b).unwrap();
            p
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// `rows` Q8_0 rows of 32 values; row r has scale 1.0 and byte values r, r+1, ... (as i8).
    fn q8_rows(rows: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for r in 0..rows {
            out.extend_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
            for j in 0..32u32 {
                out.push((r as u32 + j) as u8);
            }
        }
        out
    }

    fn model_file(meta: &[(&str, &str)], with_table: bool) -> Vec<u8> {
        let f32s = vec![0u8; 128];
        let table = q8_rows(4);
        let mut ts: Vec<(&str, &[usize], u32, &[u8])> = vec![("blk.1.ple_key.weight", &[32], 0, &f32s)];
        if with_table {
            ts.push(("per_layer_token_embd.weight", &[32, 4], 8, &table));
        }
        gguf_file(meta, &ts)
    }

    #[test]
    fn external_table_matches_embedded_bytes_and_rows() {
        let _g = TURN.lock().unwrap_or_else(|e| e.into_inner());
        request_ple(None);
        let dir = Dir::new("external");
        let meta = [("general.architecture", "qwen4exp"), ("general.name", "test-model")];
        let model = dir.put("model.gguf", &model_file(&meta, false));
        let table_bytes = q8_rows(4);
        let table = dir.put("ple.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 8, &table_bytes)]));
        let embedded = dir.put("merged.gguf", &model_file(&meta, true));

        let mut m = Model::open(&model).unwrap();
        assert!(m.external_ple.is_none() && !m.tensors.contains_key("per_layer_token_embd.weight"));
        m.attach_ple(&table).unwrap();
        assert_eq!(m.external_ple.as_deref(), Some(table.as_path()));
        assert_eq!(m.paths.len(), 2);
        let t = m.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!((t.shape.clone(), t.kind, t.bytes), (vec![32, 4], Kind::Q8_0, 4 * 34));
        assert_eq!(m.data(t), &table_bytes[..], "attached bytes are the file's bytes");
        assert!(!m.order.iter().any(|n| n == "per_layer_token_embd.weight"), "not part of weight loading order");
        for row in [0usize, 1, 3] {
            let mut out = [0f32; 32];
            crate::quant::decode(t.kind, &m.data(t)[row * 34..(row + 1) * 34], &mut out);
            for (j, v) in out.iter().enumerate() {
                assert_eq!(*v, (row as i32 + j as i32 - if row as i32 + j as i32 > 127 { 256 } else { 0 }) as f32);
            }
        }
        m.check_ple_table(2, 64, 4).unwrap();
        assert!(m.check_ple_table(2, 32, 4).is_err(), "wrong branch width");
        assert!(m.check_ple_table(2, 64, 5).is_err(), "hash reaches past the rows");
        assert!(m.attach_ple(&table).is_err(), "already attached");
        drop(m);

        // Same bytes through the embedded path: identical tensor bytes and decoded rows.
        let e = Model::open(&embedded).unwrap();
        let te = e.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(e.data(te), &table_bytes[..]);
        assert!(e.external_ple.is_none());
        assert_eq!(te.offset % 32, 0);
    }

    #[test]
    fn request_is_applied_on_open_and_conflicts_are_rejected() {
        let _g = TURN.lock().unwrap_or_else(|e| e.into_inner());
        let dir = Dir::new("request");
        let meta = [("general.architecture", "qwen4exp")];
        let model = dir.put("model.gguf", &model_file(&meta, false));
        let table = dir.put("ple.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 8, &q8_rows(4))]));
        let embedded = dir.put("merged.gguf", &model_file(&meta, true));
        let plain = dir.put("plain.gguf", &gguf_file(&meta, &[("blk.0.attn_norm.weight", &[32], 0, &[0u8; 128])]));

        request_ple(None);
        assert!(Model::open(&model).unwrap().external_ple.is_none());
        request_ple(Some(table.clone()));
        let attached = Model::open(&model).unwrap();
        assert_eq!(attached.external_ple.as_deref(), Some(table.as_path()));
        let err = Model::open(&embedded).err().unwrap().to_string();
        assert!(err.contains("drop --ple"), "{err}");
        // A model with no per-layer embedding layers ignores the request.
        let p = Model::open(&plain).unwrap();
        assert!(p.external_ple.is_none() && !p.tensors.contains_key("per_layer_token_embd.weight"));
        request_ple(None);
    }

    #[test]
    fn wrong_truncated_and_missing_tables_are_rejected() {
        let _g = TURN.lock().unwrap_or_else(|e| e.into_inner());
        request_ple(None);
        let dir = Dir::new("reject");
        let meta = [("general.architecture", "qwen4exp")];
        let model = dir.put("model.gguf", &model_file(&meta, false));
        let mut m = Model::open(&model).unwrap();

        let missing = dir.0.join("nope.gguf");
        assert!(m.attach_ple(&missing).is_err(), "missing file");

        let wrong = dir.put("wrong.gguf", &gguf_file(&[], &[("token_embd.weight", &[32], 0, &[0u8; 128])]));
        let err = m.attach_ple(&wrong).unwrap_err().to_string();
        assert!(err.contains("no per_layer_token_embd.weight"), "{err}");

        let full = gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 8, &q8_rows(4))]);
        let truncated = dir.put("truncated.gguf", &full[..full.len() - 100]);
        assert!(m.attach_ple(&truncated).is_err(), "truncated table");

        let short = dir.put("short.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 40], 8, &q8_rows(4))]));
        let err = m.attach_ple(&short).unwrap_err().to_string();
        assert!(err.contains("runs past the end"), "{err}");

        let badid = dir.put("badid.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 99, &q8_rows(4))]));
        let err = m.attach_ple(&badid).unwrap_err().to_string();
        assert!(err.contains("unsupported tensor type"), "{err}");

        let misaligned = dir.put("rows.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[30, 4], 8, &q8_rows(4))]));
        let err = m.attach_ple(&misaligned).unwrap_err().to_string();
        assert!(err.contains("not a multiple of 32"), "{err}");

        let one_d = dir.put("oned.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32], 8, &q8_rows(1))]));
        let err = m.attach_ple(&one_d).unwrap_err().to_string();
        assert!(err.contains("expected 2"), "{err}");

        let dup = gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 8, &q8_rows(4)), ("per_layer_token_embd.weight", &[32, 4], 8, &q8_rows(4))]);
        let dup_path = dir.put("dup.gguf", &dup);
        let err = m.attach_ple(&dup_path).unwrap_err().to_string();
        assert!(err.contains("listed twice"), "{err}");

        // Nothing above left a partial tensor or mapping behind that a later valid attach trips over.
        assert!(m.external_ple.is_none() || m.tensors.contains_key("per_layer_token_embd.weight"));
        let no_ple_model = dir.put("plain.gguf", &gguf_file(&meta, &[("blk.0.attn_norm.weight", &[32], 0, &[0u8; 128])]));
        let mut p = Model::open(&no_ple_model).unwrap();
        let good = dir.put("good.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 8, &q8_rows(4))]));
        let err = p.attach_ple(&good).unwrap_err().to_string();
        assert!(err.contains("no per-layer embedding layers"), "{err}");
    }

    #[test]
    fn split_model_reads_embedded_table_from_second_shard() {
        let _g = TURN.lock().unwrap_or_else(|e| e.into_inner());
        request_ple(None);
        let dir = Dir::new("split");
        let meta = [("general.architecture", "qwen4exp")];
        let f32s = vec![0u8; 128];
        let table_bytes = q8_rows(4);
        let first = gguf_file(&meta, &[("blk.1.ple_key.weight", &[32], 0, &f32s)]);
        // A dummy tensor first, so the table sits at a nonzero offset inside shard 2.
        let second = gguf_file(&[], &[("blk.0.dummy.weight", &[32], 0, &f32s), ("per_layer_token_embd.weight", &[32, 4], 8, &table_bytes)]);
        dir.put("m-00001-of-00002.gguf", &first);
        dir.put("m-00002-of-00002.gguf", &second);
        let m = Model::open(dir.0.join("m-00001-of-00002.gguf")).unwrap();
        let t = m.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(t.file, 1);
        assert!(t.offset > 0 && t.offset % 32 == 0);
        assert_eq!(m.data(t), &table_bytes[..]);
        // An attached external table over the same model bytes decodes the same rows.
        let bare = dir.put("bare.gguf", &model_file(&meta, false));
        let mut x = Model::open(&bare).unwrap();
        let table = dir.put("ple.gguf", &gguf_file(&[], &[("per_layer_token_embd.weight", &[32, 4], 8, &table_bytes)]));
        x.attach_ple(&table).unwrap();
        assert_eq!(x.data(x.tensor("per_layer_token_embd.weight").unwrap()), m.data(t));
        assert!(Model::open(dir.0.join("m-00001-of-00002.gguf")).unwrap().attach_ple(&table).is_err(), "embedded plus external is rejected");
    }

    /// Q8_0 rows with chosen f16 scales and signed bytes, two blocks per row.
    fn q8_rows_scaled(rows: &[(u16, [i8; 32], [i8; 32])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (scale, a, b) in rows {
            for q in [a, b] {
                out.extend_from_slice(&scale.to_le_bytes());
                out.extend(q.iter().map(|&v| v as u8));
            }
        }
        out
    }

    #[test]
    fn known_q8_0_blocks_decode_at_first_last_and_offsets() {
        let _g = TURN.lock().unwrap_or_else(|e| e.into_inner());
        request_ple(None);
        let dir = Dir::new("q8");
        let meta = [("general.architecture", "qwen4exp")];
        let model = dir.put("model.gguf", &model_file(&meta, false));
        let n = 128usize;
        let rows: Vec<(u16, [i8; 32], [i8; 32])> = (0..n)
            .map(|r| {
                let s = if r % 2 == 0 { 0x3800u16 } else { 0xb400 }; // f16 0.5 / -0.25
                let a = std::array::from_fn(|j| (r as i32 - 64 + j as i32) as i8);
                let b = std::array::from_fn(|j| (127 - (r as i32 % 7) - j as i32) as i8);
                (s, a, b)
            })
            .collect();
        let table_bytes = q8_rows_scaled(&rows);
        // Metadata shifts the table's data start away from the header end, as in the real files.
        let table = dir.put("ple.gguf", &gguf_file(&[("general.name", "a longer standalone table name")], &[("per_layer_token_embd.weight", &[64, n], 8, &table_bytes)]));
        let mut m = Model::open(&model).unwrap();
        m.attach_ple(&table).unwrap();
        let t = m.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!((t.shape.clone(), t.kind, t.bytes), (vec![64, n], Kind::Q8_0, n * 68));
        assert!(t.offset > 0 && t.offset % 32 == 0);
        assert_eq!(m.data(t), &table_bytes[..]);
        for row in [0usize, 1, 31, 63, 64, 100, n - 1] {
            let mut out = [0f32; 64];
            crate::quant::decode(Kind::Q8_0, &m.data(t)[row * 68..(row + 1) * 68], &mut out);
            let (scale, a, b) = &rows[row];
            let s = if *scale == 0x3800 { 0.5f32 } else { -0.25f32 };
            for j in 0..32 {
                assert_eq!(out[j], s * a[j] as f32, "row {row} block 0 value {j}");
                assert_eq!(out[32 + j], s * b[j] as f32, "row {row} block 1 value {j}");
            }
        }
        // The last row is inside the file and one row past the end is not addressable.
        assert!(t.offset + t.bytes <= std::fs::metadata(&table).unwrap().len() as usize);
        assert!(m.check_ple_table(16, 1024, n).is_ok());
        assert!(m.check_ple_table(16, 1024, n + 1).is_err(), "hash reaches one row past the end");
    }
}
