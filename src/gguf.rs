//! Reads GGUF v3 files (including split models) and maps their tensor data without copying it.

use crate::cuda::Res;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;

#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    /// ne0 first, as ggml counts.
    pub shape: Vec<usize>,
    /// ggml_type id.
    pub kind: i32,
    file: usize,
    offset: usize,
}

pub struct Model {
    maps: Vec<Mmap>,
    pub tensors: HashMap<String, Tensor>,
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
    fn u32(&mut self) -> Res<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Res<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Res<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn skip_value(&mut self, kind: u32) -> Res<()> {
        match kind {
            0 | 1 | 7 => self.take(1).map(drop),
            2 | 3 => self.take(2).map(drop),
            4..=6 => self.take(4).map(drop),
            10..=12 => self.take(8).map(drop),
            8 => self.string().map(drop),
            9 => {
                let (inner, n) = (self.u32()?, self.u64()?);
                for _ in 0..n {
                    self.skip_value(inner)?;
                }
                Ok(())
            }
            _ => Err(format!("unknown GGUF value type {kind}").into()),
        }
    }
}

extern "C" {
    fn ada_row_size(kind: i32, n: i64) -> usize;
}

pub fn row_bytes(kind: i32, n: usize) -> usize {
    // SAFETY: pure function over a type id taken from the file header.
    unsafe { ada_row_size(kind, n as i64) }
}

impl Model {
    pub fn open(paths: &[String]) -> Res<Model> {
        let (mut maps, mut tensors) = (Vec::new(), HashMap::new());
        for (file, path) in paths.iter().enumerate() {
            // SAFETY: model files are not modified while the engine runs.
            let map = unsafe { Mmap::map(&File::open(path).map_err(|e| format!("{path}: {e}"))?)? };
            let mut r = Reader { data: &map, pos: 0 };
            if r.take(4)? != b"GGUF" || r.u32()? != 3 {
                return Err(format!("{path}: not a GGUF v3 file").into());
            }
            let (n_tensors, n_kv) = (r.u64()?, r.u64()?);
            let mut alignment = 32usize;
            for _ in 0..n_kv {
                let key = r.string()?;
                let kind = r.u32()?;
                if key == "general.alignment" && kind == 4 {
                    alignment = r.u32()? as usize;
                } else {
                    r.skip_value(kind)?;
                }
            }
            let mut found = Vec::new();
            for _ in 0..n_tensors {
                let name = r.string()?;
                let dims = r.u32()?;
                let shape = (0..dims).map(|_| r.u64().map(|v| v as usize)).collect::<Res<Vec<_>>>()?;
                let kind = r.u32()? as i32;
                found.push(Tensor { name, shape, kind, file, offset: r.u64()? as usize });
            }
            let start = r.pos.div_ceil(alignment) * alignment;
            for mut t in found {
                t.offset += start;
                tensors.insert(t.name.clone(), t);
            }
            maps.push(map);
        }
        Ok(Model { maps, tensors })
    }

    pub fn tensor(&self, name: &str) -> Res<&Tensor> {
        self.tensors.get(name).ok_or_else(|| format!("tensor {name} not found").into())
    }

    pub fn data(&self, t: &Tensor) -> &[u8] {
        let rows: usize = t.shape[1..].iter().product();
        &self.maps[t.file][t.offset..t.offset + row_bytes(t.kind, t.shape[0]) * rows]
    }
}
