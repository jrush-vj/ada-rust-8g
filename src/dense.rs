//! A dense matrix resident in VRAM, multiplied by one vector.

use crate::cuda::{Arg, Gpu, Kernel, Mem, Res};
use crate::gguf::{Model, Tensor};
use crate::quant::{self, f16_to_f32, u16_at, Kind};

pub struct Dense {
    weights: Mem,
    scales: Option<Mem>,
    pub cols: usize,
    pub rows: usize,
    run: Kernel,
}

impl Dense {
    /// Q8_0 stays 8-bit; every other format is decoded to f32.
    pub fn load(gpu: &Gpu, model: &Model, t: &Tensor) -> Res<Dense> {
        let cols = t.shape[0];
        let rows = t.elements() / cols;
        let data = model.data(t);
        if t.kind == Kind::Q8_0 {
            let mut bytes = Vec::with_capacity(rows * cols);
            let mut scales = Vec::with_capacity(rows * cols / 32);
            for block in data.chunks_exact(34) {
                scales.push(f16_to_f32(u16_at(block, 0) as u16));
                bytes.extend_from_slice(&block[2..]);
            }
            let (w, s) = (Mem::new(bytes.len())?, Mem::new(scales.len() * 4)?);
            w.write(0, &bytes)?;
            s.write(0, &scales)?;
            Ok(Dense { weights: w, scales: Some(s), cols, rows, run: gpu.kernel("mv_q8")? })
        } else {
            let mut values = vec![0f32; rows * cols];
            quant::decode_parallel(t.kind, data, &mut values, 12);
            let w = Mem::new(values.len() * 4)?;
            w.write(0, &values)?;
            Ok(Dense { weights: w, scales: None, cols, rows, run: gpu.kernel("mv_f32")? })
        }
    }

    pub fn run(&self, x: &Mem, out: &Mem) -> Res<()> {
        let mut args = vec![Arg::Ptr(self.weights.ptr)];
        if let Some(s) = &self.scales {
            args.push(Arg::Ptr(s.ptr));
        }
        args.extend_from_slice(&[Arg::Ptr(x.ptr), Arg::Ptr(out.ptr), Arg::I32(self.cols as i32), Arg::I32(self.rows as i32)]);
        self.run.launch_shared(self.rows.div_ceil(8).min(192) as u32, 256, (self.cols * 4) as u32, &args)
    }
}
